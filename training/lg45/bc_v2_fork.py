"""Fail-closed lineage and checkpoint primitives for LG-45 BC-v2 forks.

The immutable bootstrap checkpoint owns the global optimizer/update clock.
Forks inherit parameters, Adam moments, RNG, step, and examples exactly.  A
different epoch-plan length may re-express only sampler epoch/cursor.  Later
updates use an offset lineage equation because their batch size may differ
from the parent's batch size.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from training.lg45 import bc as BC
from training.lg45 import bc_v2 as V2
from training.lg45 import checkpoint as K
from training.lg45 import materialized as Z
from training.lg45 import network as N
from training.lg45.spec import DEFAULT_SPEC, LG45Spec
from training.run4 import learner as L


PARENT_FORMAT = "generals-bots.lg45-bc-v2-parent"
PARENT_VERSION = 1
PAIR_FORMAT = "generals-bots.lg45-bc-v2-matched-pair"
PAIR_VERSION = 1
LATEST_FORMAT = "generals-bots.lg45-bc-v2-fork-latest"
LATEST_VERSION = 1
CACHE_CLAIM_FORMAT = "generals-bots.lg45-bc-v2-cache-build-claim"
CACHE_CLAIM_VERSION = 1
ARM_COEFFICIENTS = {"control": 0.0, "treatment": 0.1}
PAIR_ID_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}\Z")
SHA256_PATTERN = re.compile(r"[0-9a-f]{64}\Z")
SHARED_CACHE_FIELDS = {
    "mode",
    "path",
    "manifest_sha256",
    "contract_sha256",
    "payload_sha256",
    "epoch",
    "plan_sha256",
    "samples",
    "shard_size",
    "materializer_source_sha256",
    "writes_allowed",
}


class ForkContractError(ValueError):
    """A BC-v2 fork input, lineage, or pointer violated its contract."""


def canonical_json(value: Any) -> bytes:
    return json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


def identity_sha256(value: Any) -> str:
    return hashlib.sha256(canonical_json(value)).hexdigest()


def _write_exclusive_json(path: Path, value: Mapping[str, Any]) -> None:
    payload = canonical_json(dict(value)) + b"\n"
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(descriptor, "wb", closefd=True) as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
    except BaseException:
        try:
            os.close(descriptor)
        except OSError:
            pass
        raise
    directory_fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)


def claim_fresh_cache_build(
    target: str | os.PathLike[str], owner: Mapping[str, Any]
) -> dict[str, Any]:
    """Atomically own a fresh cache target; stale claims are never stolen."""

    destination = Path(target)
    if not isinstance(owner, Mapping):
        raise TypeError("cache build owner must be a mapping")
    clean_owner = json.loads(canonical_json(dict(owner)))
    if os.path.lexists(os.fspath(destination)):
        raise FileExistsError("cache build target is not fresh")
    parent = destination.parent
    if parent.is_symlink() or not parent.is_dir():
        raise ForkContractError("cache build target parent is missing or unsafe")
    lock = parent / f".{destination.name}.build-lock-v1"
    try:
        os.mkdir(lock, 0o700)
    except FileExistsError as error:
        raise ForkContractError(
            "cache build target already has an exclusive or stale claim"
        ) from error
    if os.path.lexists(os.fspath(destination)):
        raise ForkContractError(
            "cache build target appeared after the exclusive claim"
        )
    claim = {
        "format": CACHE_CLAIM_FORMAT,
        "version": CACHE_CLAIM_VERSION,
        "target": os.fspath(destination.resolve(strict=False)),
        "lock_path": os.fspath(lock.resolve()),
        "owner": clean_owner,
        "automatic_stale_claim_recovery": False,
    }
    claim["claim_sha256"] = identity_sha256(claim)
    _write_exclusive_json(lock / "owner.json", claim)
    return claim


def complete_cache_build_claim(
    claim: Mapping[str, Any], cache_identity: Mapping[str, Any]
) -> dict[str, Any]:
    """Seal one successful claim without deleting its ownership evidence."""

    if not isinstance(claim, Mapping) or not isinstance(cache_identity, Mapping):
        raise TypeError("cache claim and identity must be mappings")
    clean_claim = json.loads(canonical_json(dict(claim)))
    declared = clean_claim.pop("claim_sha256", None)
    if (
        clean_claim.get("format") != CACHE_CLAIM_FORMAT
        or clean_claim.get("version") != CACHE_CLAIM_VERSION
        or declared != identity_sha256(clean_claim)
    ):
        raise ForkContractError("cache build claim identity mismatch")
    lock = Path(clean_claim["lock_path"])
    target = Path(clean_claim["target"])
    owner_path = lock / "owner.json"
    if (
        not target.is_absolute()
        or lock != target.parent / f".{target.name}.build-lock-v1"
        or lock.is_symlink()
        or not lock.is_dir()
        or owner_path.is_symlink()
        or not owner_path.is_file()
        or json.loads(owner_path.read_bytes()) != dict(claim)
    ):
        raise ForkContractError("cache build claim evidence changed")
    clean_cache = json.loads(canonical_json(dict(cache_identity)))
    if clean_cache.get("path") != os.fspath(target):
        raise ForkContractError("completed cache differs from claimed target")
    revalidate_shared_materialization_manifest(clean_cache)
    completion = {
        "format": CACHE_CLAIM_FORMAT,
        "version": CACHE_CLAIM_VERSION,
        "event": "complete",
        "claim_sha256": declared,
        "cache": clean_cache,
    }
    completion["completion_sha256"] = identity_sha256(completion)
    _write_exclusive_json(lock / "complete.json", completion)
    return completion


def _require_sha256(value: Any, name: str) -> str:
    if type(value) is not str or SHA256_PATTERN.fullmatch(value) is None:
        raise ForkContractError(f"{name} must be a lowercase SHA-256")
    return value


@dataclass(frozen=True)
class ParentIdentity:
    checkpoint_sha256: str
    run_contract_sha256: str
    config_sha256: str
    source_sha256: str
    data_sha256: str
    step: int
    examples_seen: int
    sampler_epoch: int
    sampler_cursor: int
    optimizer_step: int
    batch_size: int
    plan_samples: int

    def __post_init__(self) -> None:
        for name in (
            "checkpoint_sha256",
            "run_contract_sha256",
            "config_sha256",
            "source_sha256",
            "data_sha256",
        ):
            _require_sha256(getattr(self, name), name)
        for name in (
            "step",
            "examples_seen",
            "sampler_epoch",
            "sampler_cursor",
            "optimizer_step",
            "batch_size",
            "plan_samples",
        ):
            if type(getattr(self, name)) is not int:
                raise ForkContractError(f"parent {name} must be a Python integer")
        if min(
            self.step,
            self.examples_seen,
            self.sampler_epoch,
            self.sampler_cursor,
            self.optimizer_step,
        ) < 0:
            raise ForkContractError("parent counters must be nonnegative")
        if self.batch_size <= 0 or self.plan_samples <= 0:
            raise ForkContractError("parent batch/plan sizes must be positive")
        if self.plan_samples % self.batch_size:
            raise ForkContractError("parent plan must be batch divisible")
        if self.optimizer_step != self.step:
            raise ForkContractError("parent optimizer/update clocks disagree")
        expected_examples = self.step * self.batch_size
        if (
            expected_examples <= np.iinfo(np.uint32).max
            and self.examples_seen != expected_examples
        ):
            raise ForkContractError("parent update/example clocks disagree")
        if (
            self.sampler_cursor >= self.plan_samples
            or self.sampler_cursor % self.batch_size
            or self.sampler_epoch * self.plan_samples + self.sampler_cursor
            != self.examples_seen
        ):
            raise ForkContractError("parent sampler/example clocks disagree")

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": PARENT_FORMAT,
            "version": PARENT_VERSION,
            **asdict(self),
        }


def matched_config(
    parent: BC.BCConfig,
    *,
    arm: str,
    batch_size: int,
    plan_samples: int | None = None,
) -> V2.BCV2Config:
    """Derive one locked arm; only the declared arm coefficient may differ."""

    if type(parent) is not BC.BCConfig:
        raise TypeError("parent config must be the frozen BCConfig")
    if arm not in ARM_COEFFICIENTS:
        raise ValueError(f"arm must be one of {sorted(ARM_COEFFICIENTS)}")
    target_plan = parent.plan_samples if plan_samples is None else plan_samples
    return V2.BCV2Config(
        full_blocks=parent.full_blocks,
        active_depth=parent.active_depth,
        batch_size=batch_size,
        plan_samples=target_plan,
        learning_rate=parent.learning_rate,
        gradient_clip=parent.gradient_clip,
        type_coefficient=parent.type_coefficient,
        move_coefficient=parent.move_coefficient,
        build_coefficient=parent.build_coefficient,
        value_coefficient=parent.value_coefficient,
        value_sigma=parent.value_sigma,
        build_fraction=parent.build_fraction,
        augment_d4=parent.augment_d4,
        seed=parent.seed,
        teacher_weight=parent.teacher_weight,
        build_decision_coefficient=0.25,
        build_positive_weight=32.0,
        paired_d4_coefficient=ARM_COEFFICIENTS[arm],
        consistency_type_coefficient=1.0,
        consistency_move_coefficient=1.0,
        consistency_build_coefficient=1.0,
        consistency_value_coefficient=0.25,
        paired_supervision=True,
        paired_nonidentity=True,
    )


def bind_pair_identity(
    *,
    pair_id: str,
    parent: ParentIdentity,
    config: V2.BCV2Config,
    data_sha256: str,
    source_sha256: str,
    materialization: Mapping[str, Any],
) -> dict[str, Any]:
    """Build the arm-independent identity shared by control and treatment."""

    if type(pair_id) is not str or PAIR_ID_PATTERN.fullmatch(pair_id) is None:
        raise ForkContractError("pair_id must be 1-64 safe identifier characters")
    _require_sha256(data_sha256, "fork data SHA-256")
    _require_sha256(source_sha256, "fork source SHA-256")
    if not isinstance(materialization, Mapping):
        raise TypeError("materialization identity must be a mapping")
    clean_materialization = json.loads(canonical_json(dict(materialization)))
    common_config = config.to_dict()
    common_config.pop("paired_d4_coefficient")
    value = {
        "format": PAIR_FORMAT,
        "version": PAIR_VERSION,
        "pair_id": pair_id,
        "parent": parent.to_dict(),
        "common_config": common_config,
        "arm_coefficients": dict(ARM_COEFFICIENTS),
        "data_sha256": data_sha256,
        "source_sha256": source_sha256,
        "materialization": clean_materialization,
        "state_inheritance": [
            "params",
            "optimizer",
            "rng_key",
            "step",
            "examples_seen",
        ],
        "sampler_rebase": "epoch-and-cursor-only-if-plan-size-changes",
    }
    value["pair_sha256"] = identity_sha256(value)
    return value


def rebase_parent_state(
    state: BC.BCTrainState,
    parent_config: BC.BCConfig,
    fork_config: V2.BCV2Config,
) -> BC.BCTrainState:
    """Re-express only the sampler position when the plan length changes."""

    if not isinstance(state, BC.BCTrainState):
        raise TypeError("parent state must be BCTrainState")
    examples = _host_int(state.examples_seen, "parent examples_seen")
    parent_epoch = _host_int(state.sampler_epoch, "parent sampler_epoch")
    parent_cursor = _host_int(state.sampler_cursor, "parent sampler_cursor")
    if (
        parent_cursor >= parent_config.plan_samples
        or parent_cursor % parent_config.batch_size
        or parent_epoch * parent_config.plan_samples + parent_cursor != examples
    ):
        raise ForkContractError("parent sampler state does not match parent config")
    if fork_config.plan_samples == parent_config.plan_samples:
        if parent_cursor % fork_config.batch_size:
            raise ForkContractError("parent cursor is not a fork batch boundary")
        return state
    epoch, cursor = divmod(examples, fork_config.plan_samples)
    if cursor % fork_config.batch_size:
        raise ForkContractError("rebased cursor is not a fork batch boundary")
    return state._replace(
        sampler_epoch=jnp.asarray(epoch, dtype=state.sampler_epoch.dtype),
        sampler_cursor=jnp.asarray(cursor, dtype=state.sampler_cursor.dtype),
    )


def open_shared_materialization_cache(
    path: str | os.PathLike[str],
    dataset,
    plan,
    *,
    materializer_source_sha256: str,
    shard_size: int,
) -> tuple[Z.MaterializedEpoch, dict[str, Any]]:
    """Open, fully authenticate, and identify one arm-independent cache."""

    _require_sha256(
        materializer_source_sha256, "materializer source SHA-256"
    )
    root = Path(path)
    expected = Z.cache_contract(
        dataset,
        plan,
        source_sha256=materializer_source_sha256,
        shard_size=shard_size,
    )
    cache = Z.MaterializedEpoch.open(
        root, expected_contract_sha256=expected["contract_sha256"]
    )
    identity = {
        "mode": "shared-read-only",
        "path": os.fspath(root.resolve()),
        "manifest_sha256": K.file_sha256(root / "manifest.json"),
        "contract_sha256": cache.manifest["contract"]["contract_sha256"],
        "payload_sha256": cache.manifest["payload_sha256"],
        "epoch": int(plan.epoch),
        "plan_sha256": plan.sha256,
        "samples": len(plan),
        "shard_size": shard_size,
        "materializer_source_sha256": materializer_source_sha256,
        "writes_allowed": False,
    }
    revalidate_shared_materialization_manifest(identity)
    return cache, identity


def revalidate_shared_materialization_manifest(identity: Mapping[str, Any]) -> None:
    """Cheaply recheck the sealed manifest between full shard validations."""

    if not isinstance(identity, Mapping) or set(identity) != SHARED_CACHE_FIELDS:
        raise ForkContractError("shared materialization identity fields mismatch")
    if identity.get("mode") != "shared-read-only" or identity.get(
        "writes_allowed"
    ) is not False:
        raise ForkContractError("shared materialization mode is not read-only")
    for name in (
        "manifest_sha256",
        "contract_sha256",
        "payload_sha256",
        "plan_sha256",
        "materializer_source_sha256",
    ):
        _require_sha256(identity.get(name), f"shared cache {name}")
    if (
        type(identity.get("path")) is not str
        or not Path(identity["path"]).is_absolute()
        or type(identity.get("epoch")) is not int
        or identity["epoch"] < 0
        or type(identity.get("samples")) is not int
        or identity["samples"] <= 0
        or type(identity.get("shard_size")) is not int
        or identity["shard_size"] <= 0
    ):
        raise ForkContractError("shared materialization scalar identity mismatch")
    root = Path(identity["path"])
    manifest = root / "manifest.json"
    if (
        root.is_symlink()
        or not root.is_dir()
        or manifest.is_symlink()
        or not manifest.is_file()
        or K.file_sha256(manifest) != identity["manifest_sha256"]
    ):
        raise ForkContractError("shared materialization cache manifest changed")


def validate_lineage_counters(
    *,
    step: int,
    examples_seen: int,
    sampler_epoch: int,
    sampler_cursor: int,
    optimizer_step: int,
    config: V2.BCV2Config,
    parent: ParentIdentity,
) -> None:
    """Validate global clocks using the fork's parent-relative batch offset."""

    values = (step, examples_seen, sampler_epoch, sampler_cursor, optimizer_step)
    if any(type(value) is not int or value < 0 for value in values):
        raise ForkContractError("fork counters must be nonnegative Python integers")
    if step < parent.step or optimizer_step != step:
        raise ForkContractError("fork optimizer/update clocks disagree")
    expected_examples = parent.examples_seen + (
        step - parent.step
    ) * config.batch_size
    if examples_seen != expected_examples:
        raise ForkContractError("fork update/example lineage offset disagrees")
    if (
        sampler_cursor >= config.plan_samples
        or sampler_cursor % config.batch_size
        or sampler_epoch * config.plan_samples + sampler_cursor != examples_seen
    ):
        raise ForkContractError("fork sampler/global-example clocks disagree")


def _host_int(value: Any, name: str) -> int:
    array = np.asarray(jax.device_get(value))
    if array.shape != () or array.dtype.kind not in "iu":
        raise ForkContractError(f"{name} must be an integer scalar")
    return int(array)


def validate_fork_state(
    state: BC.BCTrainState,
    config: V2.BCV2Config,
    parent: ParentIdentity,
    *,
    spec: LG45Spec = DEFAULT_SPEC,
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, int]:
    """Validate full-tree ABI plus parent-relative exact-resume clocks."""

    if not isinstance(state, BC.BCTrainState):
        raise TypeError("fork checkpoint state must be BCTrainState")
    if not isinstance(state.optimizer, L.AdamState):
        raise TypeError("fork checkpoint optimizer must be AdamState")
    count = N.parameter_count(state.params)
    if count != spec.parameter_count() or config.full_blocks != spec.global_blocks:
        raise ForkContractError("fork checkpoint is not the complete LG-45 tree")
    structure = jax.tree.structure(state.params)
    if structure != jax.tree.structure(
        state.optimizer.first_moment
    ) or structure != jax.tree.structure(state.optimizer.second_moment):
        raise ForkContractError("fork Adam moments do not match parameters")
    step = _host_int(state.step, "step")
    examples = _host_int(state.examples_seen, "examples_seen")
    epoch = _host_int(state.sampler_epoch, "sampler_epoch")
    cursor = _host_int(state.sampler_cursor, "sampler_cursor")
    optimizer_step = _host_int(state.optimizer.count, "optimizer.count")
    validate_lineage_counters(
        step=step,
        examples_seen=examples,
        sampler_epoch=epoch,
        sampler_cursor=cursor,
        optimizer_step=optimizer_step,
        config=config,
        parent=parent,
    )
    rng = np.asarray(jax.device_get(state.rng_key))
    if rng.shape != (2,) or rng.dtype != np.dtype("uint32"):
        raise ForkContractError("fork RNG key must be raw uint32[2]")
    if metadata is not None and (
        metadata.get("step") != step
        or metadata.get("sampler_epoch") != epoch
        or metadata.get("sampler_cursor") != cursor
    ):
        raise ForkContractError("fork checkpoint metadata clocks disagree")
    return {
        "step": step,
        "examples_seen": examples,
        "sampler_epoch": epoch,
        "sampler_cursor": cursor,
        "optimizer_step": optimizer_step,
        "parent_step": parent.step,
        "parent_examples_seen": parent.examples_seen,
        "fork_updates": step - parent.step,
        "fork_examples_seen": examples - parent.examples_seen,
        "parameter_count": count,
    }


class ForkRollingCheckpoint(NamedTuple):
    path: Path
    sha256: str
    step: int
    slot: int
    generation: int


def save_generation_checkpoint(
    directory: str | os.PathLike[str],
    state: Any,
    run_contract: Mapping[str, Any],
    *,
    step: int,
    generation: int,
    metadata: Mapping[str, Any],
) -> ForkRollingCheckpoint:
    """Commit alternating slots by authenticated save generation, not step."""

    if type(step) is not int or step < 0:
        raise ValueError("fork checkpoint step must be nonnegative")
    if type(generation) is not int or generation < 0:
        raise ValueError("fork save generation must be nonnegative")
    root = Path(directory)
    if root.exists() and root.is_symlink():
        raise ValueError("fork checkpoint directory must not be a symlink")
    root.mkdir(parents=True, exist_ok=True)
    slot = generation % 2
    member = f"rolling-{slot}.checkpoint"
    destination = root / member
    digest = K.save(
        destination,
        state,
        run_contract,
        metadata={
            **dict(metadata),
            "step": step,
            "rolling_slot": slot,
            "save_generation": generation,
        },
    )
    pointer = {
        "format": LATEST_FORMAT,
        "version": LATEST_VERSION,
        "member": member,
        "checkpoint_sha256": digest,
        "contract_sha256": run_contract["contract_sha256"],
        "step": step,
        "slot": slot,
        "save_generation": generation,
    }
    pointer["payload_sha256"] = identity_sha256(pointer)
    K.write_json_atomic(root / "latest.json", pointer)
    return ForkRollingCheckpoint(destination, digest, step, slot, generation)


def _strict_json_object(payload: bytes) -> dict[str, Any]:
    def object_pairs(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ForkContractError("fork latest pointer has duplicate keys")
            result[key] = value
        return result

    try:
        value = json.loads(payload, object_pairs_hook=object_pairs)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ForkContractError("fork latest pointer is unreadable") from error
    if type(value) is not dict:
        raise ForkContractError("fork latest pointer must be an object")
    return value


def load_generation_checkpoint(
    directory: str | os.PathLike[str],
    *,
    expected_contract_sha256: str,
    registry: Mapping[str, type] | None = None,
) -> tuple[Any, dict[str, Any], dict[str, Any], ForkRollingCheckpoint]:
    root = Path(directory)
    if root.is_symlink() or not root.is_dir():
        raise ForkContractError("fork checkpoint directory is missing or unsafe")
    pointer_path = root / "latest.json"
    if pointer_path.is_symlink() or not pointer_path.is_file():
        raise ForkContractError("fork latest pointer is missing or unsafe")
    value = _strict_json_object(pointer_path.read_bytes())
    expected_fields = {
        "format",
        "version",
        "member",
        "checkpoint_sha256",
        "contract_sha256",
        "step",
        "slot",
        "save_generation",
        "payload_sha256",
    }
    if set(value) != expected_fields:
        raise ForkContractError("fork latest pointer fields mismatch")
    declared = value["payload_sha256"]
    body = dict(value)
    body.pop("payload_sha256")
    if declared != identity_sha256(body):
        raise ForkContractError("fork latest pointer digest mismatch")
    generation = value["save_generation"]
    step = value["step"]
    slot = value["slot"]
    checkpoint_sha256 = value["checkpoint_sha256"]
    if (
        value["format"] != LATEST_FORMAT
        or value["version"] != LATEST_VERSION
        or type(generation) is not int
        or generation < 0
        or type(step) is not int
        or step < 0
        or type(slot) is not int
        or slot != generation % 2
        or value["member"] != f"rolling-{slot}.checkpoint"
        or value["contract_sha256"] != expected_contract_sha256
        or type(checkpoint_sha256) is not str
        or SHA256_PATTERN.fullmatch(checkpoint_sha256) is None
    ):
        raise ForkContractError("fork latest pointer contract mismatch")
    state, contract, metadata = K.load(
        root / value["member"],
        expected_sha256=checkpoint_sha256,
        expected_contract_sha256=expected_contract_sha256,
        registry=registry,
    )
    if (
        metadata.get("step") != step
        or metadata.get("rolling_slot") != slot
        or metadata.get("save_generation") != generation
    ):
        raise ForkContractError("fork checkpoint generation metadata mismatch")
    rolling = ForkRollingCheckpoint(
        root / value["member"],
        checkpoint_sha256,
        step,
        slot,
        generation,
    )
    return state, contract, metadata, rolling


def _finite_float(value: Any, name: str) -> float:
    array = np.asarray(value)
    if array.shape != ():
        raise ForkContractError(f"{name} must be scalar")
    result = float(array)
    if not math.isfinite(result):
        raise FloatingPointError(f"{name} is non-finite")
    return result


def _scalar_int(value: Any, name: str) -> int:
    array = np.asarray(value)
    if array.shape != () or array.dtype.kind not in "iub":
        raise ForkContractError(f"{name} must be an integer scalar")
    return int(array)


def diagnostics_metrics(
    diagnostics: V2.TrainDiagnostics,
    config: V2.BCV2Config,
) -> dict[str, float | int]:
    """Flatten every BC-v2 loss/count/accuracy component for health logs."""

    host = jax.device_get(diagnostics)
    loss = host.loss
    result: dict[str, float | int] = {
        "loss_total": _finite_float(loss.total, "loss_total"),
        "loss_supervised": _finite_float(loss.supervised, "loss_supervised"),
        "loss_build_decision": _finite_float(
            loss.build_decision, "loss_build_decision"
        ),
        "build_decision_count": _scalar_int(
            loss.build_decision_count, "build_decision_count"
        ),
        "loss_consistency_total": _finite_float(
            loss.consistency.total, "loss_consistency_total"
        ),
        "loss_consistency_type": _finite_float(
            loss.consistency.type, "loss_consistency_type"
        ),
        "loss_consistency_move": _finite_float(
            loss.consistency.move, "loss_consistency_move"
        ),
        "loss_consistency_build": _finite_float(
            loss.consistency.build, "loss_consistency_build"
        ),
        "loss_consistency_value": _finite_float(
            loss.consistency.value, "loss_consistency_value"
        ),
        "consistency_move_count": _scalar_int(
            loss.consistency.move_count, "consistency_move_count"
        ),
        "consistency_build_count": _scalar_int(
            loss.consistency.build_count, "consistency_build_count"
        ),
        "weighted_build_decision": _finite_float(
            config.build_decision_coefficient * loss.build_decision,
            "weighted_build_decision",
        ),
        "weighted_consistency": _finite_float(
            config.paired_d4_coefficient * loss.consistency.total,
            "weighted_consistency",
        ),
        "gradient_norm": _finite_float(
            host.gradient_norm, "gradient_norm"
        ),
        "clipped_gradient_norm": _finite_float(
            host.clipped_gradient_norm, "clipped_gradient_norm"
        ),
        "learning_rate": _finite_float(host.learning_rate, "learning_rate"),
    }
    for prefix, branch in (("base", loss.base), ("paired", loss.paired)):
        for name in ("total", "type", "move", "build", "value"):
            result[f"{prefix}_loss_{name}"] = _finite_float(
                getattr(branch, name), f"{prefix}_loss_{name}"
            )
        for name in ("type_accuracy", "move_accuracy", "build_accuracy"):
            result[f"{prefix}_{name}"] = _finite_float(
                getattr(branch, name), f"{prefix}_{name}"
            )
        for name in ("move_count", "build_count", "pass_count", "illegal_count"):
            result[f"{prefix}_{name}"] = _scalar_int(
                getattr(branch, name), f"{prefix}_{name}"
            )
    return result


__all__ = [
    "ARM_COEFFICIENTS",
    "CACHE_CLAIM_FORMAT",
    "CACHE_CLAIM_VERSION",
    "ForkContractError",
    "ForkRollingCheckpoint",
    "LATEST_FORMAT",
    "LATEST_VERSION",
    "PAIR_FORMAT",
    "PAIR_VERSION",
    "PARENT_FORMAT",
    "PARENT_VERSION",
    "ParentIdentity",
    "SHARED_CACHE_FIELDS",
    "bind_pair_identity",
    "claim_fresh_cache_build",
    "canonical_json",
    "diagnostics_metrics",
    "complete_cache_build_claim",
    "identity_sha256",
    "load_generation_checkpoint",
    "matched_config",
    "open_shared_materialization_cache",
    "rebase_parent_state",
    "revalidate_shared_materialization_manifest",
    "save_generation_checkpoint",
    "validate_fork_state",
    "validate_lineage_counters",
]
