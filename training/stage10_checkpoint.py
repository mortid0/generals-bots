"""Atomic exact-resume envelope for Stage 10 population training.

The existing :mod:`training.checkpoint` format remains the canonical learner
checkpoint and is embedded byte-for-byte as one uncompressed member.  Stage
10-only state lives in this outer versioned container: opponent population
metadata, the fixed homogeneous group plan, masked-PPO provenance, and the two
optional hard-state snapshot sidecars.

Archived opponent checkpoints remain external.  Loading requires an explicit
``archive_root`` and fully validates every external checkpoint through
``training.opponent_population`` before returning.  Actor parameters loaded by
that validation are intentionally ephemeral and are not retained in the
returned dataclass.
"""
from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import json
import os
import re
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, ContextManager

import numpy as np

from training import checkpoint as K
from training import collector as R
from training import collector_persistence as CP
from training import hard_state_reservoir as HS
from training import learner as L
from training import opponent_population as OP
from training import population_collector as PC


FORMAT_NAME = "generals-bots.stage10-checkpoint"
FORMAT_VERSION = 2
STAGE10_TRAINING_VERSION = 2
BASE_METADATA_FORMAT = "generals-bots.stage10-base-binding"
BASE_METADATA_VERSION = 2

_MANIFEST_MEMBER = "manifest.json"
_MANIFEST_DIGEST_MEMBER = "manifest.sha256"
_BASE_MEMBER = "base.checkpoint"
_HARD_SEED_MEMBER = "hard_seed.snapshot"
_FAILURE_MEMBER = "failure_continuation.snapshot"
_SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")


class Stage10CheckpointError(ValueError):
    """The Stage 10 envelope is malformed, corrupt, or incompatible."""


@dataclass(frozen=True)
class Stage10CheckpointBundle:
    """Complete update-boundary state for exact Stage 10 continuation."""

    base: K.CheckpointBundle
    archive_manifest: OP.OpponentArchiveManifest
    mixture_config: OP.OpponentMixtureConfig
    group_plan: OP.OpponentGroupPlan
    scripted_opponents: tuple[str, ...]
    matchup_stats: tuple[OP.MatchupStats, ...]
    hard_config: HS.HardStateConfig
    hard_seed: HS.HardSeedReservoir
    failure: HS.FailureContinuationReservoir
    pending_matchup_stats: tuple[OP.MatchupStats, ...] = ()
    pfsp_replan_interval_updates: int = 10
    last_pfsp_replan_update: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.base, K.CheckpointBundle):
            raise TypeError("base must be a training.checkpoint.CheckpointBundle")
        if not isinstance(self.archive_manifest, OP.OpponentArchiveManifest):
            raise TypeError("archive_manifest must be an OpponentArchiveManifest")
        if not isinstance(self.mixture_config, OP.OpponentMixtureConfig):
            raise TypeError("mixture_config must be an OpponentMixtureConfig")
        if not isinstance(self.group_plan, OP.OpponentGroupPlan):
            raise TypeError("group_plan must be an OpponentGroupPlan")
        scripts = _normalize_scripts(self.scripted_opponents)
        stats = _normalize_matchup_stats(self.matchup_stats, self.archive_manifest)
        pending_stats = _normalize_matchup_stats(
            self.pending_matchup_stats, self.archive_manifest
        )
        object.__setattr__(self, "scripted_opponents", scripts)
        object.__setattr__(self, "matchup_stats", stats)
        object.__setattr__(self, "pending_matchup_stats", pending_stats)
        if (
            type(self.pfsp_replan_interval_updates) is not int
            or self.pfsp_replan_interval_updates <= 0
        ):
            raise ValueError("pfsp_replan_interval_updates must be positive")
        if self.last_pfsp_replan_update is None:
            update_step = np.asarray(self.base.learner_state.update_step)
            if update_step.shape != ():
                raise ValueError("learner update_step must be scalar")
            object.__setattr__(self, "last_pfsp_replan_update", int(update_step))
        elif (
            type(self.last_pfsp_replan_update) is not int
            or self.last_pfsp_replan_update < 0
        ):
            raise ValueError("last_pfsp_replan_update must be nonnegative")
        if not isinstance(self.hard_config, HS.HardStateConfig):
            raise TypeError("hard_config must be a HardStateConfig")
        if type(self.hard_seed) is not HS.HardSeedReservoir:
            raise TypeError("hard_seed must be a HardSeedReservoir")
        if type(self.failure) is not HS.FailureContinuationReservoir:
            raise TypeError("failure must be a FailureContinuationReservoir")
        _validate_bundle_relationships(self)


def _canonical_json(value: Any) -> bytes:
    try:
        return json.dumps(
            value,
            allow_nan=False,
            ensure_ascii=True,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
    except (TypeError, ValueError) as error:
        raise Stage10CheckpointError(
            "Stage 10 metadata is not strict JSON"
        ) from error


def _reject_nonfinite_json(token: str):
    raise Stage10CheckpointError(
        f"Stage 10 manifest contains invalid JSON value {token}"
    )


def _reject_duplicate_json_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise Stage10CheckpointError(
                f"Stage 10 manifest contains duplicate key {key!r}"
            )
        result[key] = value
    return result


def _require_exact_keys(value: Any, expected, context: str) -> dict[str, Any]:
    if type(value) is not dict:
        raise Stage10CheckpointError(f"{context} must be an object")
    expected = set(expected)
    actual = set(value)
    if actual != expected:
        raise Stage10CheckpointError(
            f"{context} fields mismatch: missing={sorted(expected - actual)}, "
            f"extra={sorted(actual - expected)}"
        )
    return value


def _require_int(value: Any, context: str, *, minimum: int = 0) -> int:
    if type(value) is not int:
        raise Stage10CheckpointError(f"{context} must be an integer")
    if value < minimum:
        raise Stage10CheckpointError(f"{context} must be at least {minimum}")
    return value


def _require_sha256(value: Any, context: str) -> str:
    if type(value) is not str or _SHA256_RE.fullmatch(value) is None:
        raise Stage10CheckpointError(
            f"{context} must be a lowercase SHA-256 digest"
        )
    return value


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _normalize_scripts(values) -> tuple[str, ...]:
    if type(values) not in (tuple, list):
        raise TypeError("scripted_opponents must be a tuple or array")
    scripts = tuple(values)
    if not scripts:
        raise ValueError("scripted_opponents must not be empty")
    for index, value in enumerate(scripts):
        if type(value) is not str or value not in PC.SCRIPT_NAMES:
            raise ValueError(
                f"scripted_opponents[{index}] must be one of "
                f"{sorted(PC.SCRIPT_NAMES)}"
            )
    if scripts != tuple(sorted(set(scripts))):
        raise ValueError("scripted_opponents must be sorted and unique")
    return scripts


def _normalize_matchup_stats(
    values,
    archive_manifest: OP.OpponentArchiveManifest,
) -> tuple[OP.MatchupStats, ...]:
    if type(values) not in (tuple, list):
        raise TypeError("matchup_stats must be a tuple or array")
    stats = tuple(values)
    if any(not isinstance(value, OP.MatchupStats) for value in stats):
        raise TypeError("matchup_stats must contain MatchupStats values")
    ids = tuple(value.checkpoint_id for value in stats)
    if ids != tuple(sorted(set(ids))):
        raise ValueError("matchup_stats must be sorted and unique")
    known = {entry.checkpoint_id for entry in archive_manifest.entries}
    unknown = sorted(set(ids) - known)
    if unknown:
        raise ValueError(f"matchup_stats contain unknown checkpoint IDs {unknown}")
    return stats


def _matchup_stats_metadata(stats: tuple[OP.MatchupStats, ...]) -> list[dict]:
    return [value.to_dict() for value in stats]


def _matchup_stats_from_metadata(
    value: Any,
    archive_manifest: OP.OpponentArchiveManifest,
) -> tuple[OP.MatchupStats, ...]:
    if type(value) is not list:
        raise Stage10CheckpointError("matchup_stats must be an array")
    result = []
    for index, raw in enumerate(value):
        descriptor = _require_exact_keys(
            raw,
            {"checkpoint_id", "wins", "losses", "draws"},
            f"matchup_stats[{index}]",
        )
        try:
            result.append(OP.MatchupStats(**descriptor))
        except (TypeError, ValueError) as error:
            raise Stage10CheckpointError(str(error)) from error
    try:
        return _normalize_matchup_stats(tuple(result), archive_manifest)
    except (TypeError, ValueError) as error:
        raise Stage10CheckpointError(str(error)) from error


def _versions() -> dict[str, int]:
    return {
        "stage10_training_version": STAGE10_TRAINING_VERSION,
        "base_checkpoint_format_version": K.FORMAT_VERSION,
        "opponent_population_version": OP.OPPONENT_POPULATION_VERSION,
        "opponent_archive_format_version": OP.ARCHIVE_FORMAT_VERSION,
        "population_collector_version": PC.POPULATION_COLLECTOR_VERSION,
        "script_policy_version": PC.SCRIPT_POLICY_VERSION,
        "collector_state_version": R.COLLECTOR_STATE_VERSION,
        "collector_snapshot_version": R.SNAPSHOT_VERSION,
        "collector_persistence_format_version": CP.FORMAT_VERSION,
        "hard_state_curriculum_version": HS.HARD_STATE_CURRICULUM_VERSION,
        "hard_state_reservoir_version": HS.HARD_STATE_RESERVOIR_VERSION,
        "population_ppo_objective_version": L.POPULATION_PPO_OBJECTIVE_VERSION,
    }


def _validate_versions(value: Any) -> None:
    expected = _versions()
    descriptor = _require_exact_keys(value, expected, "Stage 10 versions")
    for name, expected_value in expected.items():
        actual = _require_int(descriptor[name], f"version {name}", minimum=1)
        if actual != expected_value:
            raise Stage10CheckpointError(
                f"version {name} mismatch: got {actual}, expected {expected_value}"
            )


def _group_plan_metadata(plan: OP.OpponentGroupPlan) -> dict[str, Any]:
    return {
        "version": plan.version,
        "batch_size": plan.batch_size,
        "groups": [dataclasses.asdict(group) for group in plan.groups],
        "trainable_mask": plan.trainable_mask.tolist(),
        "sha256": plan.sha256,
    }


def _strict_bool_pair(value: Any, context: str) -> tuple[bool, bool]:
    if type(value) not in (tuple, list) or len(value) != 2:
        raise Stage10CheckpointError(f"{context} must contain two booleans")
    if any(type(item) is not bool for item in value):
        raise Stage10CheckpointError(f"{context} must contain booleans")
    return tuple(value)


def _strict_string_pair(value: Any, context: str) -> tuple[str, str]:
    if type(value) not in (tuple, list) or len(value) != 2:
        raise Stage10CheckpointError(f"{context} must contain two strings")
    if any(type(item) is not str or not item for item in value):
        raise Stage10CheckpointError(f"{context} must contain nonempty strings")
    return tuple(value)


def _group_plan_from_metadata(value: Any) -> OP.OpponentGroupPlan:
    descriptor = _require_exact_keys(
        value,
        {"version", "batch_size", "groups", "trainable_mask", "sha256"},
        "opponent group plan",
    )
    groups_value = descriptor["groups"]
    if type(groups_value) is not list or not groups_value:
        raise Stage10CheckpointError("opponent group plan groups must be an array")
    field_names = {field.name for field in dataclasses.fields(OP.OpponentGroup)}
    groups = []
    for index, raw in enumerate(groups_value):
        group = _require_exact_keys(raw, field_names, f"opponent group {index}")
        normalized = dict(group)
        normalized["seat_actor_ids"] = _strict_string_pair(
            group["seat_actor_ids"], f"opponent group {index}.seat_actor_ids"
        )
        normalized["trainable_seats"] = _strict_bool_pair(
            group["trainable_seats"], f"opponent group {index}.trainable_seats"
        )
        try:
            groups.append(OP.OpponentGroup(**normalized))
        except (TypeError, ValueError) as error:
            raise Stage10CheckpointError(str(error)) from error
    batch_size = _require_int(descriptor["batch_size"], "plan batch_size", minimum=1)
    mask_value = descriptor["trainable_mask"]
    if type(mask_value) is not list or len(mask_value) != batch_size:
        raise Stage10CheckpointError(
            f"trainable_mask must contain {batch_size} rows"
        )
    mask = np.asarray(
        [
            _strict_bool_pair(row, f"trainable_mask[{index}]")
            for index, row in enumerate(mask_value)
        ],
        dtype=np.bool_,
    )
    try:
        plan = OP.OpponentGroupPlan(
            batch_size=batch_size,
            groups=tuple(groups),
            trainable_mask=mask,
            version=descriptor["version"],
        )
    except (TypeError, ValueError) as error:
        raise Stage10CheckpointError(str(error)) from error
    recorded = _require_sha256(descriptor["sha256"], "group plan sha256")
    if plan.sha256 != recorded:
        raise Stage10CheckpointError("opponent group plan SHA-256 mismatch")
    return plan


def _known_opponent_ids(bundle: Stage10CheckpointBundle) -> tuple[str, ...]:
    return tuple(
        [OP.LATEST_ACTOR_ID]
        + [entry.checkpoint_id for entry in bundle.archive_manifest.entries]
        + list(bundle.scripted_opponents)
    )


def _validate_reservoir_relationships(
    bundle: Stage10CheckpointBundle,
) -> None:
    known = set(_known_opponent_ids(bundle))
    reservoirs = (
        (
            bundle.hard_seed,
            bundle.hard_config.hard_seed_capacity,
            "hard-seed reservoir",
        ),
        (
            bundle.failure,
            bundle.hard_config.failure_capacity,
            "failure-continuation reservoir",
        ),
    )
    for reservoir, capacity, label in reservoirs:
        if reservoir.size > capacity:
            raise ValueError(f"{label} exceeds configured capacity")
        unknown = sorted(set(reservoir.source_opponent_ids) - known)
        if unknown:
            raise ValueError(f"{label} references unknown opponents: {unknown}")
        if reservoir.size < capacity and reservoir.eligible_seen != reservoir.size:
            raise ValueError(
                f"a {label} below capacity must contain every eligible lane seen"
            )


def _validate_bundle_relationships(bundle: Stage10CheckpointBundle) -> None:
    batch_size = R._validate_collector_state(bundle.base.collector_state)
    if bundle.group_plan.batch_size != batch_size:
        raise ValueError(
            "opponent group plan batch size must match the base collector"
        )
    if len(bundle.archive_manifest.entries) > bundle.mixture_config.archive_capacity:
        raise ValueError("archive manifest exceeds mixture config capacity")
    for entry in bundle.archive_manifest.entries:
        relative = Path(entry.path)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(
                "Stage 10 archive entry paths must be relative and remain "
                "inside archive_root"
            )
    expected_plan = OP.plan_opponent_groups(
        batch_size,
        bundle.archive_manifest,
        bundle.scripted_opponents,
        matchup_stats=bundle.matchup_stats,
        config=bundle.mixture_config,
    )
    if expected_plan.sha256 != bundle.group_plan.sha256:
        raise ValueError(
            "opponent group plan does not match the bound archive/config/stats"
        )
    update_step_array = np.asarray(bundle.base.learner_state.update_step)
    if update_step_array.shape != ():
        raise ValueError("learner update_step must be scalar")
    current_update = int(update_step_array)
    if bundle.last_pfsp_replan_update > current_update:
        raise ValueError("last PFSP replan update is ahead of learner update_step")
    elapsed = current_update - bundle.last_pfsp_replan_update
    if elapsed >= bundle.pfsp_replan_interval_updates:
        raise ValueError("Stage 10 checkpoint has an overdue PFSP replan")
    _validate_reservoir_relationships(bundle)


def validate_bundle(bundle: Stage10CheckpointBundle) -> None:
    """Fully validate a bundle at an external trust or persistence boundary.

    Construction performs the cheap relationship checks needed by each update.
    Full snapshot replay and failure-eligibility checks intentionally live here
    so ``dataclasses.replace`` does not resume both reservoirs twice per update.
    """
    if not isinstance(bundle, Stage10CheckpointBundle):
        raise TypeError("bundle must be a Stage10CheckpointBundle")
    _validate_bundle_relationships(bundle)
    HS.validate_reservoirs(
        bundle.hard_seed,
        bundle.failure,
        bundle.hard_config,
        bundle.base.pool,
        bundle.base.env,
        known_opponent_ids=_known_opponent_ids(bundle),
    )


def base_metadata(bundle: Stage10CheckpointBundle) -> dict[str, Any]:
    """Return the exact Stage 10 binding stored in the base checkpoint."""
    if not isinstance(bundle, Stage10CheckpointBundle):
        raise TypeError("bundle must be a Stage10CheckpointBundle")
    return {
        "format": BASE_METADATA_FORMAT,
        "version": BASE_METADATA_VERSION,
        "versions": _versions(),
        "archive_manifest_sha256": OP.manifest_sha256(bundle.archive_manifest),
        "mixture_config": bundle.mixture_config.to_dict(),
        "group_plan_sha256": bundle.group_plan.sha256,
        "scripted_opponents": list(bundle.scripted_opponents),
        "matchup_stats": _matchup_stats_metadata(bundle.matchup_stats),
        "pending_matchup_stats": _matchup_stats_metadata(
            bundle.pending_matchup_stats
        ),
        "pfsp_replan": {
            "interval_updates": bundle.pfsp_replan_interval_updates,
            "last_update": bundle.last_pfsp_replan_update,
        },
        "hard_state_config": HS.config_metadata(bundle.hard_config),
        "hard_state_reservoirs": HS.reservoirs_metadata(
            bundle.hard_seed, bundle.failure
        ),
    }


def bind_base_metadata(bundle: Stage10CheckpointBundle) -> Stage10CheckpointBundle:
    """Return a session whose in-memory base carries its exact outer binding."""
    if not isinstance(bundle, Stage10CheckpointBundle):
        raise TypeError("bundle must be a Stage10CheckpointBundle")
    base = dataclasses.replace(
        bundle.base,
        opponent_archive_metadata=base_metadata(bundle),
    )
    return dataclasses.replace(bundle, base=base)


def _require_bound_base(bundle: Stage10CheckpointBundle) -> None:
    expected = base_metadata(bundle)
    if bundle.base.opponent_archive_metadata != expected:
        raise ValueError(
            "base opponent_archive_metadata is not bound to this Stage 10 state; "
            "call bind_base_metadata(bundle) before saving"
        )


def _member_descriptor(name: str, payload: bytes) -> dict[str, Any]:
    return {"name": name, "nbytes": len(payload), "sha256": _sha256(payload)}


def _validate_member_descriptor(
    value: Any, expected_name: str, context: str
) -> dict[str, Any]:
    descriptor = _require_exact_keys(
        value, {"name", "nbytes", "sha256"}, context
    )
    if descriptor["name"] != expected_name:
        raise Stage10CheckpointError(
            f"{context} name must equal {expected_name!r}"
        )
    _require_int(descriptor["nbytes"], f"{context} nbytes")
    _require_sha256(descriptor["sha256"], f"{context} sha256")
    return descriptor


def _save_base(
    path: Path,
    base: K.CheckpointBundle,
    *,
    replacement_guard: Callable[[Path], ContextManager[Any]] | None = None,
) -> None:
    K.save_checkpoint(
        path,
        base.learner_state,
        base.collector_state,
        base.pool,
        base.env,
        base.config,
        base.run_provenance,
        base.curriculum_state,
        base.opponent_archive_metadata,
        build_reservoir=base.build_reservoir,
        deathtouch_reservoir=base.deathtouch_reservoir,
        replacement_guard=replacement_guard,
    )


def _snapshot_payload(path: Path, snapshot: R.CollectorSnapshot | None) -> bytes | None:
    if snapshot is None:
        return None
    CP.save_snapshot(path, snapshot)
    return path.read_bytes()


def _manifest_for(
    bundle: Stage10CheckpointBundle,
    base_payload: bytes,
    hard_payload: bytes | None,
    failure_payload: bytes | None,
) -> dict[str, Any]:
    archive_metadata = bundle.archive_manifest.to_dict()
    return {
        "format": FORMAT_NAME,
        "format_version": FORMAT_VERSION,
        "versions": _versions(),
        "mixture_config": bundle.mixture_config.to_dict(),
        "group_plan": _group_plan_metadata(bundle.group_plan),
        "scripted_opponents": list(bundle.scripted_opponents),
        "archive": {
            "manifest": archive_metadata,
            "sha256": OP.manifest_sha256(bundle.archive_manifest),
        },
        "matchup_stats": _matchup_stats_metadata(bundle.matchup_stats),
        "pending_matchup_stats": _matchup_stats_metadata(
            bundle.pending_matchup_stats
        ),
        "pfsp_replan": {
            "interval_updates": bundle.pfsp_replan_interval_updates,
            "last_update": bundle.last_pfsp_replan_update,
        },
        "hard_state": {
            "config": HS.config_metadata(bundle.hard_config),
            "reservoirs": HS.reservoirs_metadata(
                bundle.hard_seed, bundle.failure
            ),
        },
        "members": {
            "base": _member_descriptor(_BASE_MEMBER, base_payload),
            "hard_seed": (
                None
                if hard_payload is None
                else _member_descriptor(_HARD_SEED_MEMBER, hard_payload)
            ),
            "failure": (
                None
                if failure_payload is None
                else _member_descriptor(_FAILURE_MEMBER, failure_payload)
            ),
        },
    }


def _zip_info(name: str) -> zipfile.ZipInfo:
    info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
    info.compress_type = zipfile.ZIP_STORED
    info.create_system = 3
    info.external_attr = 0o100600 << 16
    return info


def _write_member(archive: zipfile.ZipFile, name: str, payload: bytes) -> None:
    archive.writestr(_zip_info(name), payload)


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def export_base_checkpoint(
    path: str | os.PathLike,
    bundle: Stage10CheckpointBundle,
    *,
    replacement_guard: Callable[[Path], ContextManager[Any]] | None = None,
) -> None:
    """Atomically export the canonical embedded base learner checkpoint.

    The Stage 10 envelope remains the exact-resume artifact.  This bridge
    emits its already-bound :class:`training.checkpoint.CheckpointBundle` in
    the canonical base format accepted by the immutable opponent archive.
    No learner, collector, curriculum, reservoir, counter, or actor state is
    reconstructed while exporting.
    """
    if not isinstance(bundle, Stage10CheckpointBundle):
        raise TypeError("bundle must be a Stage10CheckpointBundle")
    validate_bundle(bundle)
    _require_bound_base(bundle)
    destination = Path(path)
    if destination.name in ("", ".", ".."):
        raise ValueError("export checkpoint path must name a file")
    if destination.is_symlink():
        raise ValueError("export checkpoint destination must not be a symlink")
    _save_base(
        destination,
        bundle.base,
        replacement_guard=replacement_guard,
    )


def save_checkpoint(
    path: str | os.PathLike,
    bundle: Stage10CheckpointBundle,
    *,
    replacement_guard: Callable[[Path], ContextManager[Any]] | None = None,
    overwrite: bool = True,
) -> None:
    """Atomically save one exact, already-bound Stage 10 update boundary."""
    if not isinstance(bundle, Stage10CheckpointBundle):
        raise TypeError("bundle must be a Stage10CheckpointBundle")
    if type(overwrite) is not bool:
        raise TypeError("overwrite must be a bool")
    validate_bundle(bundle)
    _require_bound_base(bundle)
    destination = Path(path)
    if destination.name in ("", ".", ".."):
        raise ValueError("Stage 10 checkpoint path must name a file")
    if destination.is_symlink():
        raise ValueError("Stage 10 checkpoint destination must not be a symlink")
    destination.parent.mkdir(parents=True, exist_ok=True)

    temporary: Path | None = None
    with tempfile.TemporaryDirectory(
        prefix=f".{destination.name}.parts.", dir=destination.parent
    ) as parts_directory:
        parts = Path(parts_directory)
        base_path = parts / _BASE_MEMBER
        _save_base(base_path, bundle.base)
        base_payload = base_path.read_bytes()
        hard_payload = _snapshot_payload(
            parts / _HARD_SEED_MEMBER, bundle.hard_seed.snapshot
        )
        failure_payload = _snapshot_payload(
            parts / _FAILURE_MEMBER, bundle.failure.snapshot
        )
        manifest_payload = _canonical_json(
            _manifest_for(bundle, base_payload, hard_payload, failure_payload)
        )
        manifest_digest = _sha256(manifest_payload).encode("ascii")
        try:
            with tempfile.NamedTemporaryFile(
                mode="w+b",
                prefix=f".{destination.name}.",
                suffix=".tmp",
                dir=destination.parent,
                delete=False,
            ) as handle:
                temporary = Path(handle.name)
                with zipfile.ZipFile(
                    handle,
                    mode="w",
                    compression=zipfile.ZIP_STORED,
                    allowZip64=True,
                ) as archive:
                    _write_member(archive, _MANIFEST_MEMBER, manifest_payload)
                    _write_member(
                        archive, _MANIFEST_DIGEST_MEMBER, manifest_digest
                    )
                    _write_member(archive, _BASE_MEMBER, base_payload)
                    if hard_payload is not None:
                        _write_member(archive, _HARD_SEED_MEMBER, hard_payload)
                    if failure_payload is not None:
                        _write_member(archive, _FAILURE_MEMBER, failure_payload)
                handle.flush()
                os.fsync(handle.fileno())
            guard = (
                contextlib.nullcontext()
                if replacement_guard is None
                else replacement_guard(temporary)
            )
            with guard:
                if overwrite:
                    os.replace(temporary, destination)
                else:
                    # The temporary lives beside the destination, so link is
                    # an atomic no-replace publication on the same filesystem.
                    # It closes the path-appearance race after CLI policy checks.
                    os.link(temporary, destination)
                    temporary.unlink()
            temporary = None
            _fsync_directory(destination.parent)
        finally:
            if temporary is not None:
                try:
                    temporary.unlink()
                except FileNotFoundError:
                    pass


def _read_manifest(archive: zipfile.ZipFile) -> tuple[dict[str, Any], bytes]:
    try:
        payload = archive.read(_MANIFEST_MEMBER)
        recorded_digest = archive.read(_MANIFEST_DIGEST_MEMBER)
    except KeyError as error:
        raise Stage10CheckpointError("Stage 10 manifest member is missing") from error
    if len(recorded_digest) != 64:
        raise Stage10CheckpointError("Stage 10 manifest digest has wrong length")
    try:
        digest_text = recorded_digest.decode("ascii")
    except UnicodeDecodeError as error:
        raise Stage10CheckpointError("Stage 10 manifest digest is not ASCII") from error
    _require_sha256(digest_text, "manifest digest")
    if _sha256(payload) != digest_text:
        raise Stage10CheckpointError("Stage 10 manifest SHA-256 mismatch")
    try:
        value = json.loads(
            payload,
            parse_constant=_reject_nonfinite_json,
            object_pairs_hook=_reject_duplicate_json_keys,
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise Stage10CheckpointError("Stage 10 manifest is not valid JSON") from error
    if _canonical_json(value) != payload:
        raise Stage10CheckpointError("Stage 10 manifest is not canonical JSON")
    return value, payload


def _validate_manifest(value: Any) -> dict[str, Any]:
    manifest = _require_exact_keys(
        value,
        {
            "format",
            "format_version",
            "versions",
            "mixture_config",
            "group_plan",
            "scripted_opponents",
            "archive",
            "matchup_stats",
            "pending_matchup_stats",
            "pfsp_replan",
            "hard_state",
            "members",
        },
        "Stage 10 manifest",
    )
    if manifest["format"] != FORMAT_NAME:
        raise Stage10CheckpointError(
            f"unknown Stage 10 checkpoint format {manifest['format']!r}"
        )
    if manifest["format_version"] != FORMAT_VERSION:
        raise Stage10CheckpointError(
            "Stage 10 checkpoint format version mismatch"
        )
    _validate_versions(manifest["versions"])
    return manifest


def inspect_archive_manifest(
    path: str | os.PathLike,
) -> OP.OpponentArchiveManifest:
    """Read only the authenticated archive binding from an outer checkpoint.

    This is intended for dependency discovery before run locks are acquired.
    It authenticates and schema-validates the canonical outer manifest and ZIP
    layout, but deliberately does not deserialize the learner, snapshots, or
    external archived actors.  :func:`load_checkpoint` remains mandatory at
    the actual trust boundary.
    """
    source = Path(path)
    try:
        with zipfile.ZipFile(source, mode="r") as archive:
            raw_manifest, _ = _read_manifest(archive)
            manifest = _validate_manifest(raw_manifest)
            descriptors = _member_descriptors(manifest)
            infos = _validate_archive_members(archive, descriptors)
            for descriptor in descriptors.values():
                if descriptor is not None:
                    name = descriptor["name"]
                    if infos[name].file_size != descriptor["nbytes"]:
                        raise Stage10CheckpointError(
                            f"Stage 10 member {name!r} size mismatch"
                        )
    except Stage10CheckpointError:
        raise
    except (OSError, zipfile.BadZipFile, RuntimeError) as error:
        raise Stage10CheckpointError(
            "Stage 10 checkpoint is not a valid ZIP container"
        ) from error
    archive_descriptor = _require_exact_keys(
        manifest["archive"], {"manifest", "sha256"}, "archive binding"
    )
    return _parse_archive_manifest(
        archive_descriptor["manifest"], archive_descriptor["sha256"]
    )


def _member_descriptors(manifest: dict[str, Any]) -> dict[str, dict | None]:
    members = _require_exact_keys(
        manifest["members"], {"base", "hard_seed", "failure"}, "members"
    )
    result = {
        "base": _validate_member_descriptor(members["base"], _BASE_MEMBER, "base member"),
        "hard_seed": None,
        "failure": None,
    }
    if members["hard_seed"] is not None:
        result["hard_seed"] = _validate_member_descriptor(
            members["hard_seed"], _HARD_SEED_MEMBER, "hard-seed member"
        )
    if members["failure"] is not None:
        result["failure"] = _validate_member_descriptor(
            members["failure"], _FAILURE_MEMBER, "failure member"
        )
    return result


def _validate_archive_members(
    archive: zipfile.ZipFile,
    descriptors: dict[str, dict | None],
) -> dict[str, zipfile.ZipInfo]:
    infos = archive.infolist()
    names = [info.filename for info in infos]
    if len(names) != len(set(names)):
        raise Stage10CheckpointError("Stage 10 checkpoint has duplicate members")
    expected = {_MANIFEST_MEMBER, _MANIFEST_DIGEST_MEMBER, _BASE_MEMBER}
    if descriptors["hard_seed"] is not None:
        expected.add(_HARD_SEED_MEMBER)
    if descriptors["failure"] is not None:
        expected.add(_FAILURE_MEMBER)
    actual = set(names)
    if actual != expected:
        raise Stage10CheckpointError(
            "Stage 10 checkpoint members mismatch: "
            f"missing={sorted(expected - actual)}, extra={sorted(actual - expected)}"
        )
    if archive.comment:
        raise Stage10CheckpointError("Stage 10 checkpoint ZIP comment must be empty")
    by_name = {info.filename: info for info in infos}
    for info in infos:
        if info.is_dir():
            raise Stage10CheckpointError("Stage 10 checkpoint cannot contain directories")
        if info.compress_type != zipfile.ZIP_STORED:
            raise Stage10CheckpointError(
                f"Stage 10 member {info.filename!r} must be uncompressed"
            )
        if info.flag_bits & 0x1:
            raise Stage10CheckpointError(
                f"Stage 10 member {info.filename!r} must not be encrypted"
            )
    return by_name


def _read_payload(
    archive: zipfile.ZipFile,
    infos: dict[str, zipfile.ZipInfo],
    descriptor: dict[str, Any],
) -> bytes:
    name = descriptor["name"]
    info = infos[name]
    if info.file_size != descriptor["nbytes"]:
        raise Stage10CheckpointError(f"Stage 10 member {name!r} size mismatch")
    try:
        payload = archive.read(name)
    except (OSError, zipfile.BadZipFile, RuntimeError) as error:
        raise Stage10CheckpointError(
            f"Stage 10 member {name!r} is corrupt"
        ) from error
    if len(payload) != descriptor["nbytes"]:
        raise Stage10CheckpointError(f"Stage 10 member {name!r} byte count mismatch")
    if _sha256(payload) != descriptor["sha256"]:
        raise Stage10CheckpointError(f"Stage 10 member {name!r} SHA-256 mismatch")
    return payload


def _write_bytes(path: Path, payload: bytes) -> None:
    with path.open("xb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())


def _parse_archive_manifest(value: Any, recorded_sha256: Any):
    try:
        manifest = OP.OpponentArchiveManifest.from_dict(value)
    except (TypeError, ValueError) as error:
        raise Stage10CheckpointError(str(error)) from error
    digest = _require_sha256(recorded_sha256, "archive manifest sha256")
    if OP.manifest_sha256(manifest) != digest:
        raise Stage10CheckpointError("opponent archive manifest SHA-256 mismatch")
    return manifest


def _validate_external_archive(
    manifest: OP.OpponentArchiveManifest,
    archive_root: str | os.PathLike,
) -> None:
    # One shared resolver owns containment, symlink, full-checkpoint, actor,
    # ABI, counter, and recorded-digest validation for every archive consumer.
    OP.validate_archive_root(manifest, archive_root)


def load_checkpoint(
    path: str | os.PathLike,
    *,
    archive_root: str | os.PathLike,
) -> Stage10CheckpointBundle:
    """Load and fully validate one Stage 10 exact continuation."""
    source = Path(path)
    try:
        with zipfile.ZipFile(source, mode="r") as archive:
            raw_manifest, _ = _read_manifest(archive)
            manifest = _validate_manifest(raw_manifest)
            descriptors = _member_descriptors(manifest)
            infos = _validate_archive_members(archive, descriptors)
            base_payload = _read_payload(
                archive, infos, descriptors["base"]
            )
            hard_payload = (
                None
                if descriptors["hard_seed"] is None
                else _read_payload(archive, infos, descriptors["hard_seed"])
            )
            failure_payload = (
                None
                if descriptors["failure"] is None
                else _read_payload(archive, infos, descriptors["failure"])
            )
    except Stage10CheckpointError:
        raise
    except (OSError, zipfile.BadZipFile, RuntimeError) as error:
        raise Stage10CheckpointError(
            "Stage 10 checkpoint is not a valid ZIP container"
        ) from error

    archive_descriptor = _require_exact_keys(
        manifest["archive"], {"manifest", "sha256"}, "archive binding"
    )
    archive_manifest = _parse_archive_manifest(
        archive_descriptor["manifest"], archive_descriptor["sha256"]
    )
    try:
        mixture_config = OP.OpponentMixtureConfig.from_dict(
            manifest["mixture_config"]
        )
        group_plan = _group_plan_from_metadata(manifest["group_plan"])
        scripted_opponents = _normalize_scripts(manifest["scripted_opponents"])
        matchup_stats = _matchup_stats_from_metadata(
            manifest["matchup_stats"], archive_manifest
        )
        pending_matchup_stats = _matchup_stats_from_metadata(
            manifest["pending_matchup_stats"], archive_manifest
        )
        replan_descriptor = _require_exact_keys(
            manifest["pfsp_replan"],
            {"interval_updates", "last_update"},
            "PFSP replan state",
        )
        pfsp_replan_interval_updates = _require_int(
            replan_descriptor["interval_updates"],
            "PFSP replan interval_updates",
            minimum=1,
        )
        last_pfsp_replan_update = _require_int(
            replan_descriptor["last_update"],
            "PFSP replan last_update",
        )
    except Stage10CheckpointError:
        raise
    except (TypeError, ValueError) as error:
        raise Stage10CheckpointError(str(error)) from error
    hard_descriptor = _require_exact_keys(
        manifest["hard_state"], {"config", "reservoirs"}, "hard_state"
    )
    try:
        hard_config = HS.config_from_metadata(hard_descriptor["config"])
    except (TypeError, ValueError) as error:
        raise Stage10CheckpointError(str(error)) from error

    with tempfile.TemporaryDirectory(prefix="stage10-checkpoint-load.") as directory:
        temporary = Path(directory)
        base_path = temporary / _BASE_MEMBER
        _write_bytes(base_path, base_payload)
        try:
            base = K.load_checkpoint(base_path)
        except (TypeError, ValueError, OSError) as error:
            raise Stage10CheckpointError(
                "embedded base learner checkpoint is invalid"
            ) from error
        hard_snapshot = None
        if hard_payload is not None:
            hard_path = temporary / _HARD_SEED_MEMBER
            _write_bytes(hard_path, hard_payload)
            try:
                hard_snapshot = CP.load_snapshot(hard_path)
            except (TypeError, ValueError, OSError) as error:
                raise Stage10CheckpointError(
                    "embedded hard-seed snapshot is invalid"
                ) from error
        failure_snapshot = None
        if failure_payload is not None:
            failure_path = temporary / _FAILURE_MEMBER
            _write_bytes(failure_path, failure_payload)
            try:
                failure_snapshot = CP.load_snapshot(failure_path)
            except (TypeError, ValueError, OSError) as error:
                raise Stage10CheckpointError(
                    "embedded failure snapshot is invalid"
                ) from error
    try:
        hard_seed, failure = HS.reservoirs_from_metadata(
            hard_descriptor["reservoirs"],
            hard_seed_snapshot=hard_snapshot,
            failure_snapshot=failure_snapshot,
        )
        bundle = Stage10CheckpointBundle(
            base=base,
            archive_manifest=archive_manifest,
            mixture_config=mixture_config,
            group_plan=group_plan,
            scripted_opponents=scripted_opponents,
            matchup_stats=matchup_stats,
            hard_config=hard_config,
            hard_seed=hard_seed,
            failure=failure,
            pending_matchup_stats=pending_matchup_stats,
            pfsp_replan_interval_updates=pfsp_replan_interval_updates,
            last_pfsp_replan_update=last_pfsp_replan_update,
        )
    except (TypeError, ValueError) as error:
        raise Stage10CheckpointError(str(error)) from error
    expected_base_metadata = base_metadata(bundle)
    if base.opponent_archive_metadata != expected_base_metadata:
        raise Stage10CheckpointError(
            "embedded base opponent_archive_metadata binding mismatch"
        )
    try:
        validate_bundle(bundle)
    except (TypeError, ValueError) as error:
        raise Stage10CheckpointError(str(error)) from error
    _validate_external_archive(archive_manifest, archive_root)
    return bundle
