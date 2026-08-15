"""Authenticated 5M pilot board catalog and complete-episode raw writer.

The module is deliberately a storage boundary.  It builds the frozen all-shape
schedule, materializes its train-only boards, and packs verified engine traces;
it never prepares policy runtimes or starts rollout work.  Every durable raw
shard is one atomic board-matched, seat-swapped group and is written through
``EpisodeMajorWriter``.  The pilot is never represented as production-admitted.
"""

from __future__ import annotations

from dataclasses import dataclass
import copy
import fcntl
from pathlib import Path
import tempfile
from types import MappingProxyType
from typing import Any, Mapping, Sequence

import jax
import numpy as np

from generals.core.game import GameState
from training import wire as W
from training.lg45 import corpus_format as CF
from training.lg45 import corpus_pipeline as CP
from training.lg45 import corpus_v2_episode_compactor as E
from training.lg45 import corpus_v2_production_sampler as P
from training.lg45 import corpus_v2_strata as G
from training.lg45 import production_rollout_allshape as AS
from training.lg45 import production_rollout_orchestrator as O


FORMAT = "lg45-production-corpus-pilot-plan"
VERSION = 1
BOARD_FORMAT = "lg45-production-corpus-pilot-board-catalog"
BOARD_VERSION = 1
RAW_SCHEMA_PROFILE = E.SCHEMA_PROFILE
TARGET_ACTOR_TURNS = P.FIRST_TRANCHE_ACTOR_TURNS
EXPECTED_GROUPS = 1_150
EXPECTED_EPISODES = 2_300
EXPECTED_WAVES = 294
RUN_FILE = "run.json"
PROGRESS_FILE = "progress.json"
MANIFEST_FILE = "manifest.json"
BOARD_ATTESTATION_FILE = "boards.json"
BOARD_PUBLIC_FILE = "boards-public.npz"
BOARD_PRIVILEGED_FILE = "boards-privileged.npz"
ROOT_DIRECTORY = "roots"
LOCK_FILE = ".pilot-board-catalog.lock"
DEFAULT_HELDOUT_ROOTS = (
    "artifacts/lg45_v2_real_strata_gate_fullatlas_contactv2_routesv4_development_20260814",
    "artifacts/lg45_v2_real_strata_gate_fullatlas_contactv2_routesv4_final_20260814",
)
EPISODE_ID_DOMAIN = b"generals-bots-lg45-production-pilot-episode-v1\0"


class ProductionCorpusPilotError(RuntimeError):
    """A pilot plan, board catalog, verified trace, or resume fence failed."""


def _sha(value: Any) -> str:
    return CF.sha256_bytes(CF.canonical_json(value))


def _require_sha(value: Any, name: str) -> str:
    if not isinstance(value, str) or CF.SHA256_RE.fullmatch(value) is None:
        raise ProductionCorpusPilotError(f"{name} must be a lowercase SHA-256")
    return value


def _json_copy(value: Any) -> Any:
    try:
        return copy.deepcopy(__import__("json").loads(CF.canonical_json(value)))
    except (TypeError, ValueError, UnicodeError) as error:
        raise ProductionCorpusPilotError("value is not canonical JSON") from error


def _regular(path: Path, label: str) -> Path:
    if path.is_symlink() or not path.is_file():
        raise ProductionCorpusPilotError(f"{label} is absent or unsafe: {path}")
    return path


def _root_label(repository: Path, root: Path) -> str:
    try:
        return root.relative_to(repository).as_posix()
    except ValueError:
        return str(root)


def _heldout_exclusions(
    repository: Path, heldout_roots: Sequence[str | Path]
) -> dict[str, Any]:
    digests: set[str] = set()
    sources = []
    for raw in heldout_roots:
        requested = Path(raw)
        root = (repository / requested).resolve() if not requested.is_absolute() else requested.resolve()
        if root.is_symlink() or not root.is_dir():
            raise ProductionCorpusPilotError(f"heldout board root is absent/unsafe: {root}")
        attestation_path = _regular(root / BOARD_ATTESTATION_FILE, "heldout attestation")
        attestation = CF.load_json(attestation_path)
        if not isinstance(attestation, dict) or set(attestation) != {
            "board_count", "board_digest_root", "pair_sha256", "privileged", "public"
        }:
            raise ProductionCorpusPilotError("heldout board attestation fields mismatch")
        public_attestation = attestation["public"]
        if (
            not isinstance(public_attestation, dict)
            or set(public_attestation) != {"bytes", "path", "payload_sha256", "sha256"}
            or public_attestation["path"] != BOARD_PUBLIC_FILE
        ):
            raise ProductionCorpusPilotError("heldout public-board attestation changed")
        public_path = _regular(root / BOARD_PUBLIC_FILE, "heldout public boards")
        if public_path.stat().st_size != public_attestation["bytes"]:
            raise ProductionCorpusPilotError("heldout public-board byte count changed")
        public = CF.load_archive(public_path, expected_sha256=public_attestation["sha256"])
        if CF.array_payload_sha256(public) != public_attestation["payload_sha256"]:
            raise ProductionCorpusPilotError("heldout public-board payload changed")
        try:
            values = tuple(item.decode("ascii") for item in np.asarray(public["board_sha256"]))
        except (KeyError, AttributeError, UnicodeError) as error:
            raise ProductionCorpusPilotError("heldout public-board digest ABI changed") from error
        if (
            len(values) != attestation["board_count"]
            or len(values) != len(set(values))
            or any(CF.SHA256_RE.fullmatch(value) is None for value in values)
            or CF.board_digest_root(values) != attestation["board_digest_root"]
            or digests.intersection(values)
        ):
            raise ProductionCorpusPilotError("heldout board digest inventory changed")
        digests.update(values)
        sources.append(
            {
                "attestation_file_sha256": CF.file_sha256(attestation_path),
                "board_count": len(values),
                "board_digest_root": attestation["board_digest_root"],
                "path": _root_label(repository, root),
                "public_archive": dict(public_attestation),
            }
        )
    ordered = tuple(sorted(digests))
    payload = {
        "board_count": len(ordered),
        "board_digest_root": CF.board_digest_root(ordered),
        "board_digests": list(ordered),
        "sources": sources,
    }
    return {**payload, "binding_sha256": _sha(payload)}


def _policy_registry(manifest: Mapping[str, Any]) -> dict[str, Any]:
    policies = sorted(
        {
            policy_id
            for group in manifest["groups"]
            for member in group["members"]
            for policy_id in member["policies_by_seat"]
        }
    )
    frozen = {
        row["policy_id"]: row for row in manifest["policy_bindings"]["frozen"]
    }
    script_aliases = {
        row["policy_id"]: row["route"]
        for row in manifest["policy_bindings"]["scripts"]
    }
    native_routes = {
        name: len(O.CR.SCRIPT_ROUTES) + index
        for index, name in enumerate(sorted(frozen), 1)
    }
    entries = []
    for dense_id, policy_id in enumerate(policies, 1):
        route = script_aliases.get(policy_id)
        if route is None and policy_id.startswith("script:"):
            route = policy_id.removeprefix("script:")
        if route is not None:
            if route not in O.CR.SCRIPT_ROUTES:
                raise ProductionCorpusPilotError("manifest names an unknown script route")
            route_id = O.CR.SCRIPT_ROUTES[route]
            runtime_kind = "public-script-transition-v1"
        else:
            binding = frozen.get(policy_id)
            if binding is None:
                raise ProductionCorpusPilotError("manifest names an unbound actual policy")
            route = f"actual-policy:{policy_id}"
            route_id = native_routes[policy_id]
            runtime_kind = binding["runtime_kind"]
        entries.append(
            {
                "behavior_policy_id": dense_id,
                "runtime_route_id": route_id,
                "policy_id": policy_id,
                "route": route,
                "runtime_kind": runtime_kind,
            }
        )
    if [row["behavior_policy_id"] for row in entries] != list(range(1, len(entries) + 1)):
        raise AssertionError("dense policy registry construction changed")
    payload = {"entries": entries, "policy_count": len(entries)}
    return {**payload, "registry_sha256": _sha(payload)}


def _execution_group_records(
    manifest: Mapping[str, Any], allshape: Mapping[str, Any]
) -> list[dict[str, Any]]:
    records = []
    seen: set[int] = set()
    for wave in allshape["waves"]:
        for offset, group_index in enumerate(wave["assignment_group_indices"]):
            if group_index in seen:
                raise ProductionCorpusPilotError("all-shape plan duplicates a group")
            seen.add(group_index)
            group = manifest["groups"][group_index]
            records.append(
                {
                    "assignment_group_index": group_index,
                    "board_slot": group["board_slot"],
                    "global_group_ordinal": group["global_group_ordinal"],
                    "grid_dims": list(
                        AS._group_grid_dims_validated(manifest, group_index)
                    ),
                    "root_id": group["root_id"],
                    "root_index": group["root_index"],
                    "sequence": len(records),
                    "sticky_identity_sha256": group["sticky_identity_sha256"],
                    "wave_group_offset": offset,
                    "wave_ordinal": wave["wave_ordinal"],
                    "wave_sha256": wave["wave_sha256"],
                }
            )
    if len(records) != len(manifest["groups"]) or seen != set(range(len(records))):
        raise ProductionCorpusPilotError("all-shape plan does not cover exact groups")
    return records


def build_pilot_plan(
    repository: str | Path,
    heldout_roots: Sequence[str | Path] = DEFAULT_HELDOUT_ROOTS,
) -> dict[str, Any]:
    """Build the authenticated, non-launching 5M storage/execution map."""

    root = Path(repository).resolve()
    manifest = O.build_production_rollout_manifest(TARGET_ACTOR_TURNS)
    allshape = AS.build_allshape_plan(root, TARGET_ACTOR_TURNS, representative=False)
    if allshape["assignment_manifest_sha256"] != manifest["manifest_sha256"]:
        raise ProductionCorpusPilotError("all-shape and production manifests differ")
    execution_groups = _execution_group_records(manifest, allshape)
    if (
        len(manifest["groups"]) != EXPECTED_GROUPS
        or len(allshape["waves"]) != EXPECTED_WAVES
        or len(execution_groups) != EXPECTED_GROUPS
        or len(manifest["roots"]) != 3
    ):
        raise ProductionCorpusPilotError("frozen 5M group/wave/root cardinality changed")
    group_order_sha256 = _sha(execution_groups)
    descriptor = {
        "allshape_plan_sha256": allshape["plan_sha256"],
        "bulk_output_performed": False,
        "episode_count": EXPECTED_EPISODES,
        "execution_groups": execution_groups,
        "format": FORMAT,
        "generation_split": "train",
        "go_for_bulk_generation": False,
        "group_count": EXPECTED_GROUPS,
        "group_order": "allshape-wave-then-wave-group-offset",
        "group_order_sha256": group_order_sha256,
        "heldout_exclusions": _heldout_exclusions(root, heldout_roots),
        "one_atomic_matched_group_per_shard": True,
        "policy_registry": _policy_registry(manifest),
        "production_admissible": False,
        "production_manifest_sha256": manifest["manifest_sha256"],
        "production_ready": False,
        "root_count": len(manifest["roots"]),
        "roots": copy.deepcopy(manifest["roots"]),
        "target_actor_turns": TARGET_ACTOR_TURNS,
        "version": VERSION,
        "wave_count": EXPECTED_WAVES,
        "waves": copy.deepcopy(allshape["waves"]),
    }
    plan = {**descriptor, "plan_sha256": _sha(descriptor)}
    validate_pilot_plan(plan, repository=root, _allshape_plan=allshape)
    return plan


def validate_pilot_plan(
    plan: Mapping[str, Any], *, repository: str | Path,
    _allshape_plan: Mapping[str, Any] | None = None,
) -> None:
    if not isinstance(plan, Mapping):
        raise ProductionCorpusPilotError("pilot plan must be a mapping")
    value = _json_copy(plan)
    claimed = value.pop("plan_sha256", None)
    if claimed != _sha(value):
        raise ProductionCorpusPilotError("pilot plan digest mismatch")
    if (
        value.get("format") != FORMAT
        or value.get("version") != VERSION
        or value.get("target_actor_turns") != TARGET_ACTOR_TURNS
        or value.get("group_count") != EXPECTED_GROUPS
        or value.get("episode_count") != EXPECTED_EPISODES
        or value.get("wave_count") != EXPECTED_WAVES
        or not isinstance(value.get("waves"), list)
        or len(value["waves"]) != EXPECTED_WAVES
        or value.get("root_count") != 3
        or value.get("production_admissible") is not False
        or value.get("production_ready") is not False
        or value.get("go_for_bulk_generation") is not False
        or value.get("bulk_output_performed") is not False
    ):
        raise ProductionCorpusPilotError("pilot plan identity/readiness changed")
    manifest = O.build_production_rollout_manifest(TARGET_ACTOR_TURNS)
    root = Path(repository).resolve()
    allshape = (
        AS.build_allshape_plan(root, TARGET_ACTOR_TURNS, representative=False)
        if _allshape_plan is None
        else _allshape_plan
    )
    expected_execution = _execution_group_records(manifest, allshape)
    if (
        value["production_manifest_sha256"] != manifest["manifest_sha256"]
        or value["allshape_plan_sha256"] != allshape["plan_sha256"]
        or value["roots"] != _json_copy(manifest["roots"])
        or value["waves"] != _json_copy(allshape["waves"])
        or value["execution_groups"] != expected_execution
    ):
        raise ProductionCorpusPilotError("pilot production manifest binding changed")
    records = value.get("execution_groups")
    if (
        not isinstance(records, list)
        or len(records) != EXPECTED_GROUPS
        or [row.get("sequence") for row in records] != list(range(EXPECTED_GROUPS))
        or len({row.get("assignment_group_index") for row in records}) != EXPECTED_GROUPS
        or value.get("group_order_sha256") != _sha(records)
    ):
        raise ProductionCorpusPilotError("pilot group execution order changed")
    registry = value.get("policy_registry")
    if registry != _policy_registry(manifest):
        raise ProductionCorpusPilotError("pilot actual-policy registry changed")
    heldout = value.get("heldout_exclusions")
    if (
        not isinstance(heldout, dict)
        or heldout.get("binding_sha256")
        != _sha({name: item for name, item in heldout.items() if name != "binding_sha256"})
    ):
        raise ProductionCorpusPilotError("pilot heldout binding changed")
    expected_heldout = _heldout_exclusions(
        root, [item["path"] for item in heldout["sources"]]
    )
    if heldout != expected_heldout:
        raise ProductionCorpusPilotError("pilot heldout source bytes changed")


def _board_contract(plan: Mapping[str, Any]) -> dict[str, Any]:
    descriptor = {
        "format": BOARD_FORMAT,
        "generation_split": "train",
        "group_count": plan["group_count"],
        "group_order_sha256": plan["group_order_sha256"],
        "heldout_binding_sha256": plan["heldout_exclusions"]["binding_sha256"],
        "pilot_plan_sha256": plan["plan_sha256"],
        "production_admissible": False,
        "root_count": plan["root_count"],
        "version": BOARD_VERSION,
    }
    return {**descriptor, "contract_sha256": _sha(descriptor)}


def _root_config(
    root: Mapping[str, Any], exclusions: Sequence[str], sources: Sequence[Mapping[str, Any]]
) -> CP.CorpusConfig:
    producer = O.CR.ProducerSpec()
    return CP.CorpusConfig(
        seed=root["seed"],
        split="train",
        target_actor_turns=1,
        pool_size=root["pool_size"],
        producer=O.CR.ProducerSpec(
            num_envs=min(producer.num_envs, root["pool_size"]),
            rollout_length=producer.rollout_length,
            episode_horizon=producer.episode_horizon,
        ),
        topology=CP.ResourceTopology(
            reserved_logical_cpus=0,
            worker_processes=1,
            queue_depth=1,
            producer_devices=1,
        ),
        excluded_board_digests=tuple(sorted(exclusions)),
        exclusion_sources=tuple(dict(item) for item in sources),
        requested_platform="cpu",
    )


def _root_archive_name(index: int) -> str:
    return f"root-{index:02d}.npz"


def _root_arrays(
    root: Mapping[str, Any], config: CP.CorpusConfig, states: GameState,
    digests: Sequence[str], candidates: np.ndarray, dimensions: np.ndarray,
) -> dict[str, np.ndarray]:
    metadata = {
        "config_contract_sha256": config.contract_sha256,
        "format": BOARD_FORMAT,
        "root_id": root["root_id"],
        "version": BOARD_VERSION,
    }
    return {
        "metadata_json": CF.metadata_array(metadata),
        "board_sha256": np.asarray(digests, dtype="S64"),
        "candidate_index": np.asarray(candidates, dtype=np.uint64),
        "grid_dims": np.asarray(dimensions, dtype=np.uint8),
        **CP._game_state_arrays(states),
    }


def _load_root_archive(
    path: Path, attestation: Mapping[str, Any], root: Mapping[str, Any],
    config: CP.CorpusConfig,
) -> tuple[GameState, tuple[str, ...], np.ndarray, np.ndarray]:
    arrays = CF.load_archive(path, expected_sha256=attestation["sha256"])
    if CF.array_payload_sha256(arrays) != attestation["payload_sha256"]:
        raise ProductionCorpusPilotError("root board archive payload changed")
    meta = CF.decode_metadata(arrays["metadata_json"])
    if meta != {
        "config_contract_sha256": config.contract_sha256,
        "format": BOARD_FORMAT,
        "root_id": root["root_id"],
        "version": BOARD_VERSION,
    }:
        raise ProductionCorpusPilotError("root board archive metadata changed")
    states = CP._game_state_from_arrays(arrays)
    digests = tuple(item.decode("ascii") for item in arrays["board_sha256"])
    candidates = np.asarray(arrays["candidate_index"], dtype=np.uint64)
    dimensions = np.asarray(arrays["grid_dims"], dtype=np.uint8)
    if (
        len(digests) != root["pool_size"]
        or len(set(digests)) != len(digests)
        or candidates.shape != (len(digests),)
        or dimensions.shape != (len(digests), 2)
        or any(CF.split_for_board(item) != "train" for item in digests)
    ):
        raise ProductionCorpusPilotError("root board archive inventory changed")
    for index, digest in enumerate(digests):
        if CP._board_digest(CP._state_at(states, index)) != digest:
            raise ProductionCorpusPilotError("root privileged board digest changed")
    return states, digests, candidates, dimensions


def _write_or_adopt(path: Path, arrays: Mapping[str, np.ndarray]) -> dict[str, Any]:
    payload = CF.array_payload_sha256(arrays)
    if path.exists() or path.is_symlink():
        if path.is_symlink() or not path.is_file():
            raise ProductionCorpusPilotError("board archive collision is unsafe")
        existing = CF.load_archive(path)
        if CF.array_payload_sha256(existing) != payload:
            raise ProductionCorpusPilotError("board archive payload collision")
        return {
            "bytes": path.stat().st_size,
            "path": path.name,
            "payload_sha256": payload,
            "sha256": CF.file_sha256(path),
        }
    return CF.write_archive_atomic(path, arrays, compress=False)


@dataclass(frozen=True)
class BoardCatalog:
    root: Path
    contract: Mapping[str, Any]
    manifest: Mapping[str, Any]
    records: tuple[Mapping[str, Any], ...]
    states: GameState
    digests: tuple[str, ...]
    candidate_indices: np.ndarray
    grid_dims: np.ndarray

    @property
    def manifest_sha256(self) -> str:
        return self.manifest["manifest_sha256"]

    def state_for_sequence(self, sequence: int) -> GameState:
        if type(sequence) is not int or not 0 <= sequence < len(self.records):
            raise ProductionCorpusPilotError("board sequence is outside the catalog")
        return CP._state_at(self.states, sequence)

    def production_context_inputs(
        self,
    ) -> tuple[Mapping[int, GameState], Mapping[int, Mapping[str, Any]]]:
        """Return the dense assignment-index ABI required by all-shape execution."""

        states: dict[int, GameState] = {}
        records: dict[int, Mapping[str, Any]] = {}
        for group_index, catalog_record in enumerate(self.records):
            state = self.state_for_sequence(group_index)
            if group_index in states:
                raise ProductionCorpusPilotError(
                    "board catalog duplicates an assignment group"
                )
            states[group_index] = state
            records[group_index] = MappingProxyType(
                {
                    "assignment_group_index": group_index,
                    "assignment_manifest_sha256": self.manifest[
                        "production_manifest_sha256"
                    ],
                    "board_candidate_index": catalog_record["candidate_index"],
                    "board_canonical_sha256": catalog_record["board_sha256"],
                    "board_namespace": catalog_record["board_namespace"],
                    "board_slot": catalog_record["board_slot"],
                    "board_source": "frozen-production-board-pool",
                    "board_state_sha256": AS.R.game_state_sha256(state),
                    "global_pool_slot": group_index,
                    "grid_dims": list(catalog_record["grid_dims"]),
                    "root_id": catalog_record["root_id"],
                    "root_index": catalog_record["root_index"],
                    "split": "train",
                    "sticky_identity_sha256": catalog_record[
                        "sticky_identity_sha256"
                    ],
                }
            )
        expected = set(range(EXPECTED_GROUPS))
        if set(states) != expected or set(records) != expected:
            raise ProductionCorpusPilotError(
                "board catalog does not cover the dense production assignment"
            )
        return MappingProxyType(states), MappingProxyType(records)


def _catalog_from_disk(root: Path, plan: Mapping[str, Any]) -> BoardCatalog:
    contract = CF.load_json(root / RUN_FILE)
    if contract != _board_contract(plan):
        raise ProductionCorpusPilotError("board catalog contract differs from plan")
    progress = CF.load_json(root / PROGRESS_FILE)
    if (
        progress.get("complete") is not True
        or progress.get("contract_sha256") != contract["contract_sha256"]
    ):
        raise ProductionCorpusPilotError("board catalog is incomplete")
    manifest = CF.load_json(root / MANIFEST_FILE)
    claimed = manifest.get("manifest_sha256")
    if claimed != _sha({name: item for name, item in manifest.items() if name != "manifest_sha256"}):
        raise ProductionCorpusPilotError("board catalog manifest digest mismatch")
    if progress.get("manifest_sha256") != claimed:
        raise ProductionCorpusPilotError("board progress/manifest binding changed")
    if (
        manifest.get("production_admissible") is not False
        or manifest.get("production_ready") is not False
        or manifest.get("group_count") != EXPECTED_GROUPS
        or manifest.get("pilot_plan_sha256") != plan["plan_sha256"]
        or manifest.get("contract_sha256") != contract["contract_sha256"]
    ):
        raise ProductionCorpusPilotError("board catalog identity/readiness changed")
    attestation = CF.load_json(root / BOARD_ATTESTATION_FILE)
    if attestation != manifest["board_attestation"]:
        raise ProductionCorpusPilotError("board catalog attestation/manifest differ")
    if (
        not isinstance(attestation, dict)
        or set(attestation) != {
            "board_count", "board_digest_root", "pair_sha256", "privileged", "public"
        }
        or attestation["board_count"] != EXPECTED_GROUPS
    ):
        raise ProductionCorpusPilotError("board catalog attestation fields changed")
    for kind, filename in (
        ("public", BOARD_PUBLIC_FILE), ("privileged", BOARD_PRIVILEGED_FILE)
    ):
        item = attestation[kind]
        path = root / filename
        if (
            not isinstance(item, dict)
            or set(item) != {"bytes", "path", "payload_sha256", "sha256"}
            or item["path"] != filename
            or path.is_symlink()
            or not path.is_file()
            or path.stat().st_size != item["bytes"]
        ):
            raise ProductionCorpusPilotError("board archive attestation changed")
    public = CF.load_archive(root / BOARD_PUBLIC_FILE, expected_sha256=attestation["public"]["sha256"])
    privileged = CF.load_archive(
        root / BOARD_PRIVILEGED_FILE, expected_sha256=attestation["privileged"]["sha256"]
    )
    if (
        CF.array_payload_sha256(public) != attestation["public"]["payload_sha256"]
        or CF.array_payload_sha256(privileged) != attestation["privileged"]["payload_sha256"]
    ):
        raise ProductionCorpusPilotError("board catalog archive payload changed")
    public_meta = CF.decode_metadata(public["metadata_json"])
    privileged_meta = CF.decode_metadata(privileged["metadata_json"])
    common = {
        "contract_sha256": contract["contract_sha256"],
        "format": CF.BOARD_FORMAT,
        "pair_sha256": attestation["pair_sha256"],
        "version": CF.BOARD_FORMAT_VERSION,
    }
    if public_meta != {**common, "kind": "public"} or privileged_meta != {
        **common, "kind": "privileged"
    }:
        raise ProductionCorpusPilotError("board public/privileged metadata changed")
    states = CP._game_state_from_arrays(privileged)
    digests = tuple(item.decode("ascii") for item in public["board_sha256"])
    candidates = np.asarray(public["candidate_index"], dtype=np.uint64)
    dimensions = np.asarray(public["grid_dims"], dtype=np.uint8)
    records = tuple(MappingProxyType(dict(item)) for item in manifest["records"])
    if (
        len(records) != EXPECTED_GROUPS
        or len(digests) != EXPECTED_GROUPS
        or tuple(item["pool_slot"] for item in records) != tuple(range(EXPECTED_GROUPS))
        or tuple(item["assignment_group_index"] for item in records)
        != tuple(range(EXPECTED_GROUPS))
        or CF.board_digest_root(digests) != attestation["board_digest_root"]
        or candidates.shape != (EXPECTED_GROUPS,)
        or dimensions.shape != (EXPECTED_GROUPS, 2)
        or len(set(digests)) != EXPECTED_GROUPS
        or any(CF.split_for_board(item) != "train" for item in digests)
    ):
        raise ProductionCorpusPilotError("board catalog record order changed")
    heldout = set(plan["heldout_exclusions"]["board_digests"])
    if heldout.intersection(digests):
        raise ProductionCorpusPilotError("board catalog intersects heldout boards")
    execution_sequence = {
        row["assignment_group_index"]: row["sequence"]
        for row in plan["execution_groups"]
    }
    for group_index, (record, digest) in enumerate(zip(records, digests, strict=True)):
        expected_execution = plan["execution_groups"][execution_sequence[group_index]]
        if (
            record["board_sha256"] != digest
            or record["sequence"] != execution_sequence[group_index]
            or record["candidate_index"] != int(candidates[group_index])
            or any(record[name] != expected_execution[name] for name in expected_execution)
            or tuple(record["grid_dims"])
            != tuple(int(x) for x in dimensions[group_index])
            or CP._board_digest(CP._state_at(states, group_index)) != digest
        ):
            raise ProductionCorpusPilotError("board catalog public/privileged record changed")
    return BoardCatalog(
        root=root,
        contract=MappingProxyType(contract),
        manifest=MappingProxyType(manifest),
        records=records,
        states=states,
        digests=digests,
        candidate_indices=candidates,
        grid_dims=dimensions,
    )


def materialize_or_load_boards(
    output_root: str | Path,
    plan: Mapping[str, Any],
    *,
    resume: bool,
    cpu_device: Any,
) -> BoardCatalog:
    """Materialize or exactly resume all three split-filtered board roots."""

    repository = Path(__file__).resolve().parents[2]
    validate_pilot_plan(plan, repository=repository)
    if getattr(cpu_device, "platform", None) != "cpu":
        raise ProductionCorpusPilotError("board materialization requires an explicit CPU device")
    root = Path(output_root).absolute()
    contract = _board_contract(plan)
    if resume:
        if root.is_symlink() or not root.is_dir():
            raise ProductionCorpusPilotError("resume board root is absent/unsafe")
    else:
        if root.exists() or root.is_symlink():
            raise ProductionCorpusPilotError("fresh board root already exists")
        root.mkdir(parents=True)
        (root / ROOT_DIRECTORY).mkdir()
        CF.write_json_atomic(root / RUN_FILE, contract, replace=False)
        CF.write_json_atomic(
            root / PROGRESS_FILE,
            {"complete": False, "contract_sha256": contract["contract_sha256"], "roots": []},
            replace=False,
        )
    lock = open(root / LOCK_FILE, "a+b")
    try:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as error:
        lock.close()
        raise ProductionCorpusPilotError("board catalog root is already locked") from error
    try:
        if CF.load_json(root / RUN_FILE) != contract:
            raise ProductionCorpusPilotError("resume board contract mismatch")
        progress = CF.load_json(root / PROGRESS_FILE)
        if progress.get("complete") is True:
            return _catalog_from_disk(root, plan)
        entries = list(progress.get("roots", ()))
        if len(entries) > len(plan["roots"]):
            raise ProductionCorpusPilotError("board progress contains excess roots")
        excluded = list(plan["heldout_exclusions"]["board_digests"])
        exclusion_sources = list(plan["heldout_exclusions"]["sources"])
        loaded_roots = []
        for root_index, root_record in enumerate(plan["roots"]):
            expected_predecessors = [item["root_id"] for item in plan["roots"][:root_index]]
            if root_record["board_exclusion_predecessors"] != expected_predecessors:
                raise ProductionCorpusPilotError("root predecessor exclusion order changed")
            config = _root_config(root_record, excluded, exclusion_sources)
            archive_path = root / ROOT_DIRECTORY / _root_archive_name(root_index)
            if root_index < len(entries):
                entry = entries[root_index]
                if entry.get("root_index") != root_index or entry.get("root_id") != root_record["root_id"]:
                    raise ProductionCorpusPilotError("board root progress order changed")
                states, digests, candidates, dimensions = _load_root_archive(
                    archive_path, entry["archive"], root_record, config
                )
            else:
                with jax.default_device(cpu_device):
                    _, states, digests, candidates, dimensions = CP.build_board_pool(config)
                    jax.block_until_ready(states.armies)
                arrays = _root_arrays(root_record, config, states, digests, candidates, dimensions)
                archive = _write_or_adopt(archive_path, arrays)
                entry_payload = {
                    "archive": archive,
                    "board_count": len(digests),
                    "board_digest_root": CF.board_digest_root(digests),
                    "config_contract_sha256": config.contract_sha256,
                    "excluded_board_count": len(excluded),
                    "excluded_board_root": CF.board_digest_root(tuple(sorted(excluded))),
                    "root_id": root_record["root_id"],
                    "root_index": root_index,
                }
                entry = {**entry_payload, "entry_sha256": _sha(entry_payload)}
                entries.append(entry)
                progress = {**progress, "roots": entries}
                CF.write_json_atomic(root / PROGRESS_FILE, progress)
            if set(digests).intersection(excluded):
                raise ProductionCorpusPilotError("generated root violated board exclusions")
            loaded_roots.append((states, digests, candidates, dimensions))
            excluded.extend(digests)
            exclusion_sources.append(
                {"board_digest_root": CF.board_digest_root(digests), "root_id": root_record["root_id"]}
            )
        manifest = O.build_production_rollout_manifest(TARGET_ACTOR_TURNS)
        selected_states = []
        selected_digests = []
        selected_candidates = []
        selected_dimensions = []
        records = []
        execution_by_group = {
            row["assignment_group_index"]: row for row in plan["execution_groups"]
        }
        for group_index, group in enumerate(manifest["groups"]):
            execution = execution_by_group[group_index]
            group = manifest["groups"][group_index]
            states, digests, candidates, dimensions = loaded_roots[group["root_index"]]
            slot = group["board_slot"]
            selected_states.append(CP._state_at(states, slot))
            selected_digests.append(digests[slot])
            selected_candidates.append(int(candidates[slot]))
            selected_dimensions.append([int(x) for x in dimensions[slot]])
            records.append(
                {
                    **copy.deepcopy(execution),
                    "board_namespace": group["board_namespace"],
                    "board_sha256": digests[slot],
                    "candidate_index": int(candidates[slot]),
                    "pool_slot": group_index,
                }
            )
        stacked = CP._stack_states(selected_states)
        digest_root = CF.board_digest_root(selected_digests)
        pair_payload = {"contract_sha256": contract["contract_sha256"], "digest_root": digest_root}
        pair_sha256 = _sha(pair_payload)
        common = {
            "contract_sha256": contract["contract_sha256"],
            "format": CF.BOARD_FORMAT,
            "pair_sha256": pair_sha256,
            "version": CF.BOARD_FORMAT_VERSION,
        }
        public = {
            "metadata_json": CF.metadata_array({**common, "kind": "public"}),
            "pool_slot": np.arange(EXPECTED_GROUPS, dtype=np.uint32),
            "board_sha256": np.asarray(selected_digests, dtype="S64"),
            "candidate_index": np.asarray(selected_candidates, dtype=np.uint64),
            "grid_dims": np.asarray(selected_dimensions, dtype=np.uint8),
        }
        privileged = {
            "metadata_json": CF.metadata_array({**common, "kind": "privileged"}),
            **CP._game_state_arrays(stacked),
        }
        public_attestation = _write_or_adopt(root / BOARD_PUBLIC_FILE, public)
        privileged_attestation = _write_or_adopt(root / BOARD_PRIVILEGED_FILE, privileged)
        board_attestation = {
            "board_count": EXPECTED_GROUPS,
            "board_digest_root": digest_root,
            "pair_sha256": pair_sha256,
            "privileged": privileged_attestation,
            "public": public_attestation,
        }
        if (root / BOARD_ATTESTATION_FILE).exists():
            if CF.load_json(root / BOARD_ATTESTATION_FILE) != board_attestation:
                raise ProductionCorpusPilotError("board attestation collision")
        else:
            CF.write_json_atomic(root / BOARD_ATTESTATION_FILE, board_attestation, replace=False)
        manifest_payload = {
            "board_attestation": board_attestation,
            "complete": True,
            "contract_sha256": contract["contract_sha256"],
            "format": BOARD_FORMAT,
            "generation_split": "train",
            "group_count": EXPECTED_GROUPS,
            "group_order_sha256": plan["group_order_sha256"],
            "heldout_binding_sha256": plan["heldout_exclusions"]["binding_sha256"],
            "pilot_plan_sha256": plan["plan_sha256"],
            "production_admissible": False,
            "production_manifest_sha256": plan["production_manifest_sha256"],
            "production_ready": False,
            "records": records,
            "root_entries": entries,
            "version": BOARD_VERSION,
        }
        catalog_manifest = {**manifest_payload, "manifest_sha256": _sha(manifest_payload)}
        if (root / MANIFEST_FILE).exists():
            if CF.load_json(root / MANIFEST_FILE) != catalog_manifest:
                raise ProductionCorpusPilotError("board manifest collision")
        else:
            CF.write_json_atomic(root / MANIFEST_FILE, catalog_manifest, replace=False)
        CF.write_json_atomic(
            root / PROGRESS_FILE,
            {
                "complete": True,
                "contract_sha256": contract["contract_sha256"],
                "manifest_sha256": catalog_manifest["manifest_sha256"],
                "roots": entries,
            },
        )
        return _catalog_from_disk(root, plan)
    finally:
        fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
        lock.close()


RAW_DTYPES: Mapping[str, Any] = MappingProxyType(
    {
        "actions": np.int16,
        "behavior_log_probability": np.float32,
        "behavior_policy_id": np.uint16,
        "behavior_route_id": np.uint16,
        "behavior_value": np.float32,
        "behavior_value_valid": np.uint8,
        "build_eligible": np.uint8,
        "episode_lane": np.uint16,
        "episode_reset": np.uint8,
        "episode_sequence": np.uint32,
        "episode_step": np.uint16,
        "generation_focal_seat": np.uint8,
        "generation_matched_group_id": np.uint64,
        "generation_matched_member": np.uint8,
        "generation_provenance_id": np.uint8,
        "generation_stratum_id": np.uint16,
        "legal_build_count": np.uint16,
        "next_armies": np.int32,
        "next_castles": np.bool_,
        "next_ownership": np.bool_,
        "next_time": np.int32,
        "next_winner": np.int32,
        "pool_slot": np.uint32,
        "state_armies": np.int32,
        "state_castles": np.bool_,
        "state_general_positions": np.int16,
        "state_grid_dims": np.int16,
        "state_ownership": np.bool_,
        "state_time": np.uint16,
        "state_winner": np.int8,
        "terminated": np.uint8,
        "truncated": np.uint8,
        "winner": np.int8,
        "wire_army": np.int32,
        "wire_my_army": np.int32,
        "wire_my_land": np.uint16,
        "wire_opp_army": np.int32,
        "wire_opp_land": np.uint16,
        "wire_owner": np.uint8,
        "wire_turn": np.uint16,
        "wire_type": np.uint8,
    }
)

RAW_TAIL_SHAPES: Mapping[str, tuple[int, ...]] = MappingProxyType(
    {
        "actions": (2, 5),
        "behavior_log_probability": (2,),
        "behavior_policy_id": (2,),
        "behavior_route_id": (2,),
        "behavior_value": (2,),
        "behavior_value_valid": (2,),
        "build_eligible": (2,),
        "episode_lane": (),
        "episode_reset": (),
        "episode_sequence": (),
        "episode_step": (),
        "generation_focal_seat": (),
        "generation_matched_group_id": (),
        "generation_matched_member": (),
        "generation_provenance_id": (),
        "generation_stratum_id": (2,),
        "legal_build_count": (2,),
        "next_armies": (21, 21),
        "next_castles": (21, 21),
        "next_ownership": (2, 21, 21),
        "next_time": (),
        "next_winner": (),
        "pool_slot": (),
        "state_armies": (21, 21),
        "state_castles": (21, 21),
        "state_general_positions": (2, 2),
        "state_grid_dims": (2,),
        "state_ownership": (2, 21, 21),
        "state_time": (),
        "state_winner": (),
        "terminated": (),
        "truncated": (),
        "winner": (),
        "wire_army": (2, 21, 21),
        "wire_my_army": (2,),
        "wire_my_land": (2,),
        "wire_opp_army": (2,),
        "wire_opp_land": (2,),
        "wire_owner": (2, 21, 21),
        "wire_turn": (2,),
        "wire_type": (2, 21, 21),
    }
)


def raw_schema_manifest() -> dict[str, Any]:
    return {
        "transition_schema": {
            name: {
                "dtype": np.dtype(dtype).newbyteorder("<").str,
                "tail_shape": list(RAW_TAIL_SHAPES[name]),
            }
            for name, dtype in RAW_DTYPES.items()
        },
        "episode_axis": "flat chronological transitions",
        "format": E.FORMAT,
        "no_episode_splitting": True,
        "no_padding_rows": True,
        "schema_profile": RAW_SCHEMA_PROFILE,
        "seat_axis": 2,
        "version": E.VERSION,
    }


def build_raw_contract(
    plan: Mapping[str, Any], catalog: BoardCatalog, *, episode_horizon: int = P.EPISODE_HORIZON
) -> dict[str, Any]:
    if not isinstance(catalog, BoardCatalog) or catalog.manifest["pilot_plan_sha256"] != plan["plan_sha256"]:
        raise ProductionCorpusPilotError("raw contract board catalog differs from plan")
    if type(episode_horizon) is not int or not 1 <= episode_horizon <= P.EPISODE_HORIZON:
        raise ProductionCorpusPilotError("raw contract episode horizon is invalid")
    snapshot_payload = {
        "allshape_plan_sha256": plan["allshape_plan_sha256"],
        "board_catalog_manifest_sha256": catalog.manifest_sha256,
        "generation_split": "train",
        "group_order_sha256": plan["group_order_sha256"],
        "pilot_plan_sha256": plan["plan_sha256"],
        "production_manifest_sha256": plan["production_manifest_sha256"],
        "stratum_registry_sha256": G.registry_sha256(),
    }
    snapshot = {**snapshot_payload, "snapshot_sha256": _sha(snapshot_payload)}
    descriptor = {
        "behavior_statistics": {
            "deterministic_action_log_probability": 0.0,
            "unavailable_value": 0.0,
            "value_valid": False,
        },
        "episode_count": EXPECTED_EPISODES,
        "episode_order": E.ORDER,
        "episode_horizon": episode_horizon,
        "format": E.FORMAT,
        "generation_split": "train",
        "group_count": EXPECTED_GROUPS,
        "group_order": plan["group_order"],
        "group_order_sha256": plan["group_order_sha256"],
        "no_episode_splitting": True,
        "no_padding": True,
        "one_atomic_matched_group_per_shard": True,
        "pilot_plan_sha256": plan["plan_sha256"],
        "policy_registry": copy.deepcopy(plan["policy_registry"]),
        "production_admissible": False,
        "production_ready": False,
        "raw_schema": raw_schema_manifest(),
        "schema_profile": RAW_SCHEMA_PROFILE,
        "source_snapshot": snapshot,
        "target_actor_turns": TARGET_ACTOR_TURNS,
        "transition_schema": raw_schema_manifest()["transition_schema"],
        "version": E.VERSION,
        "wave_count": EXPECTED_WAVES,
    }
    return {**descriptor, "contract_sha256": _sha(descriptor)}


def _policy_id_map(contract: Mapping[str, Any]) -> dict[str, int]:
    entries = contract["policy_registry"]["entries"]
    return {row["policy_id"]: row["behavior_policy_id"] for row in entries}


def _host(value: Any) -> np.ndarray:
    return np.asarray(jax.device_get(value))


def _cast(value: Any, dtype: Any, name: str) -> np.ndarray:
    array = _host(value)
    target = np.dtype(dtype)
    if array.dtype.kind in "iu" and target.kind in "iu":
        info = np.iinfo(target)
        if np.any((array < info.min) | (array > info.max)):
            raise ProductionCorpusPilotError(f"{name} exceeds {target}")
    return np.ascontiguousarray(array.astype(target, copy=False))


def _index_wave_trace(
    transition_trace: Sequence[Any], expected_group_indices: set[int]
) -> Mapping[int, Mapping[int, tuple[Any, ...]]]:
    indexed: dict[int, dict[int, list[Any]]] = {
        index: {0: [], 1: []} for index in expected_group_indices
    }
    for record in transition_trace:
        checked = AS.validate_engine_transition_trace(record)
        group_index = checked.lane.assignment_group_index
        if group_index not in indexed:
            raise ProductionCorpusPilotError(
                "verified wave trace contains a foreign production group"
            )
        indexed[group_index][checked.lane.matched_member].append(checked)
    return MappingProxyType(
        {
            group_index: MappingProxyType(
                {
                    member: tuple(records)
                    for member, records in members.items()
                }
            )
            for group_index, members in indexed.items()
        }
    )


def _trace_records_for_group(
    trace_index: Mapping[int, Mapping[int, Sequence[Any]]], group_index: int,
    *, expected_lanes: Mapping[int, AS.EpisodeLaneIdentity],
    grid_dims: tuple[int, int], initial_state: GameState,
) -> tuple[tuple[Any, ...], tuple[Any, ...]]:
    lanes = trace_index[group_index]
    result = []
    for member in (0, 1):
        records = tuple(sorted(lanes[member], key=lambda item: item.turn))
        if not records or [item.turn for item in records] != list(range(1, len(records) + 1)):
            raise ProductionCorpusPilotError("verified trace episode turns are incomplete")
        if any(
            item.lane != expected_lanes[member] or item.grid_dims != grid_dims
            for item in records
        ):
            raise ProductionCorpusPilotError("verified trace left its production lane")
        if records[0].outcome["pre_state_sha256"] != AS.R.game_state_sha256(initial_state):
            raise ProductionCorpusPilotError("verified trace starts from a different catalog board")
        if any(
            left.outcome["next_state_sha256"]
            != right.outcome["pre_state_sha256"]
            for left, right in zip(records, records[1:])
        ):
            raise ProductionCorpusPilotError("verified trace state chain was spliced")
        result.append(records)
    return result[0], result[1]


def _wire_arrays_from_records(records: Sequence[Any]) -> dict[str, np.ndarray]:
    """Vectorize the exact padded-state observation/wire formulas in NumPy."""

    armies = np.asarray([_host(item.pre_state.armies) for item in records])
    ownership = np.asarray([_host(item.pre_state.ownership) for item in records], dtype=bool)
    generals = np.asarray([_host(item.pre_state.generals) for item in records], dtype=bool)
    castles = np.asarray([_host(item.pre_state.castles) for item in records], dtype=bool)
    mountains = np.asarray([_host(item.pre_state.mountains) for item in records], dtype=bool)
    time_values = np.asarray([_host(item.pre_state.time) for item in records])
    if (
        armies.shape[1:] != (21, 21)
        or ownership.shape[1:] != (2, 21, 21)
        or any(value.shape[1:] != (21, 21) for value in (generals, castles, mountains))
    ):
        raise ProductionCorpusPilotError("verified padded state wire ABI changed")
    padded = np.pad(ownership, ((0, 0), (0, 0), (1, 1), (1, 1)))
    visible = np.zeros_like(ownership)
    for row_offset in range(3):
        for column_offset in range(3):
            visible |= padded[
                :, :, row_offset : row_offset + 21,
                column_offset : column_offset + 21,
            ]
    structures = mountains | castles
    invisible = ~visible
    type_grid = np.full(visible.shape, W.TYPE_PLAIN, dtype=np.int32)
    type_grid = np.where(invisible & ~structures[:, None], W.TYPE_FOG, type_grid)
    type_grid = np.where(
        invisible & structures[:, None], W.TYPE_STRUCTURE_IN_FOG, type_grid
    )
    type_grid = np.where(visible & mountains[:, None], W.TYPE_MOUNTAIN, type_grid)
    type_grid = np.where(visible & castles[:, None], W.TYPE_CASTLE, type_grid)
    type_grid = np.where(visible & generals[:, None], W.TYPE_GENERAL, type_grid)
    owner_grid = np.full(visible.shape, W.OWNER_NEUTRAL, dtype=np.int32)
    owner_grid = np.where(ownership, W.OWNER_ME, owner_grid)
    owner_grid = np.where(ownership[:, ::-1] & visible, W.OWNER_OPP, owner_grid)
    army_grid = armies[:, None] * visible
    land = np.sum(ownership, axis=(-2, -1), dtype=np.int64)
    army = np.sum(armies[:, None] * ownership, axis=(-2, -1), dtype=np.int64)
    wire = {
        "wire_type": _cast(type_grid, np.uint8, "wire_type"),
        "wire_owner": _cast(owner_grid, np.uint8, "wire_owner"),
        "wire_army": _cast(army_grid, np.int32, "wire_army"),
        "wire_turn": _cast(np.broadcast_to(time_values[:, None], land.shape), np.uint16, "wire_turn"),
        "wire_my_land": _cast(land, np.uint16, "wire_my_land"),
        "wire_my_army": _cast(army, np.int32, "wire_my_army"),
        "wire_opp_land": _cast(land[:, ::-1], np.uint16, "wire_opp_land"),
        "wire_opp_army": _cast(army[:, ::-1], np.int32, "wire_opp_army"),
    }
    height, width = records[0].grid_dims
    for tick, item in enumerate(records):
        for seat in (0, 1):
            native = item.public_frames[seat]
            for raw_name, frame_name in (
                ("wire_type", "type_grid"),
                ("wire_owner", "owner_grid"),
                ("wire_army", "army_grid"),
            ):
                if not np.array_equal(
                    wire[raw_name][tick, seat, :height, :width],
                    _host(getattr(native, frame_name)),
                ):
                    raise ProductionCorpusPilotError(
                        "verified native grid differs from padded-state observation"
                    )
            for raw_name, frame_name in (
                ("wire_turn", "turn"),
                ("wire_my_land", "my_land"),
                ("wire_my_army", "my_army"),
                ("wire_opp_land", "opp_land"),
                ("wire_opp_army", "opp_army"),
            ):
                if int(wire[raw_name][tick, seat]) != int(_host(getattr(native, frame_name))):
                    raise ProductionCorpusPilotError(
                        "verified native scalar differs from padded-state observation"
                    )
    return wire


def _episode_arrays(
    records: Sequence[Any], *, group: Mapping[str, Any], member: int,
    pool_slot: int, contract: Mapping[str, Any], policy_ids: Mapping[str, int],
) -> dict[str, np.ndarray]:
    policies = tuple(group["members"][member]["policies_by_seat"])
    member_record = group["members"][member]
    if (
        member_record["matched_member"] != member
        or member_record["focal_seat"] != member
    ):
        raise ProductionCorpusPilotError("matched member/focal-seat binding changed")
    stratum = G.BY_ID[group["stratum_id"]]
    adapter_route_ids = [
        G.ROUTE_IDS[stratum.focal_route], G.ROUTE_IDS[stratum.opponent_route]
    ]
    if member == 1:
        adapter_route_ids.reverse()
    count = len(records)
    last = records[-1]
    decisive = bool(last.outcome["is_done"]) and int(last.outcome["winner"]) in (0, 1)
    if not bool(last.outcome["is_done"]) and last.turn != contract["episode_horizon"]:
        raise ProductionCorpusPilotError("nonterminal verified trace stops before bound horizon")
    if any(bool(item.outcome["is_done"]) for item in records[:-1]):
        raise ProductionCorpusPilotError("verified trace continues after terminal transition")
    actions = np.asarray([item.actions for item in records])
    wire = _wire_arrays_from_records(records)
    def states(name: str, successor: bool = False) -> np.ndarray:
        attr = "next_state" if successor else "pre_state"
        return np.asarray([_host(getattr(getattr(item, attr), name)) for item in records])
    winner = np.asarray([int(item.outcome["winner"]) for item in records], dtype=np.int8)
    terminated = np.zeros(count, dtype=np.uint8)
    truncated = np.zeros(count, dtype=np.uint8)
    (terminated if decisive else truncated)[-1] = 1
    result: dict[str, np.ndarray] = {
        "actions": _cast(actions, np.int16, "actions"),
        "behavior_log_probability": np.zeros((count, 2), dtype=np.float32),
        "behavior_policy_id": np.broadcast_to(
            np.asarray([policy_ids[item] for item in policies], dtype=np.uint16), (count, 2)
        ).copy(),
        "behavior_route_id": np.broadcast_to(
            np.asarray(adapter_route_ids, dtype=np.uint16), (count, 2)
        ).copy(),
        "behavior_value": np.zeros((count, 2), dtype=np.float32),
        "behavior_value_valid": np.zeros((count, 2), dtype=np.uint8),
        "build_eligible": np.asarray([item.build_eligible for item in records], dtype=np.uint8),
        "episode_lane": np.full(count, member, dtype=np.uint16),
        "episode_reset": np.asarray([1, *([0] * (count - 1))], dtype=np.uint8),
        "episode_sequence": np.full(count, group["episode_sequence"], dtype=np.uint32),
        "episode_step": np.arange(count, dtype=np.uint16),
        "generation_focal_seat": np.full(
            count, member_record["focal_seat"], dtype=np.uint8
        ),
        "generation_matched_group_id": np.full(count, group["global_group_ordinal"], dtype=np.uint64),
        "generation_matched_member": np.full(
            count, member_record["matched_member"], dtype=np.uint8
        ),
        "generation_provenance_id": np.full(count, group["provenance_id"], dtype=np.uint8),
        "generation_stratum_id": np.full((count, 2), group["stratum_id"], dtype=np.uint16),
        "legal_build_count": np.asarray([item.legal_build_counts for item in records], dtype=np.uint16),
        "next_armies": _cast(states("armies", True), np.int32, "next_armies"),
        "next_castles": _cast(states("castles", True), np.bool_, "next_castles"),
        "next_ownership": _cast(states("ownership", True), np.bool_, "next_ownership"),
        "next_time": _cast(states("time", True), np.int32, "next_time"),
        "next_winner": _cast(states("winner", True), np.int32, "next_winner"),
        "pool_slot": np.full(count, pool_slot, dtype=np.uint32),
        "state_armies": _cast(states("armies"), np.int32, "state_armies"),
        "state_castles": _cast(states("castles"), np.bool_, "state_castles"),
        "state_general_positions": _cast(states("general_positions"), np.int16, "state_general_positions"),
        "state_grid_dims": _cast(states("grid_dims"), np.int16, "state_grid_dims"),
        "state_ownership": _cast(states("ownership"), np.bool_, "state_ownership"),
        "state_time": _cast(states("time"), np.uint16, "state_time"),
        "state_winner": _cast(states("winner"), np.int8, "state_winner"),
        "terminated": terminated,
        "truncated": truncated,
        "winner": winner,
        **wire,
    }
    for name, dtype in RAW_DTYPES.items():
        if (
            name not in result
            or result[name].dtype != np.dtype(dtype)
            or result[name].shape != (count, *RAW_TAIL_SHAPES[name])
        ):
            raise ProductionCorpusPilotError(f"raw episode field {name} violates schema")
    return result


def _episode_id(
    contract_sha256: str, execution: Mapping[str, Any], member: int, records: Sequence[Any]
) -> str:
    payload = {
        "contract_sha256": contract_sha256,
        "matched_member": member,
        "sequence": execution["sequence"],
        "sticky_identity_sha256": execution["sticky_identity_sha256"],
        "transition_sha256": [item.transition_sha256 for item in records],
    }
    return CF.sha256_bytes(EPISODE_ID_DOMAIN + CF.canonical_json(payload))


def _pack_group(
    plan: Mapping[str, Any], catalog: BoardCatalog, contract: Mapping[str, Any],
    execution: Mapping[str, Any],
    trace_index: Mapping[int, Mapping[int, Sequence[Any]]],
    previous_entry_sha256: str | None,
) -> dict[str, np.ndarray]:
    manifest = O.build_production_rollout_manifest(TARGET_ACTOR_TURNS)
    group_index = execution["assignment_group_index"]
    group = manifest["groups"][group_index]
    catalog_record = catalog.records[group_index]
    if (
        catalog_record["assignment_group_index"] != group_index
        or catalog_record["sticky_identity_sha256"] != group["sticky_identity_sha256"]
    ):
        raise ProductionCorpusPilotError("trace group differs from board catalog")
    expected_wave_lanes = AS.lane_identities_for_wave(
        manifest, plan["waves"][execution["wave_ordinal"] - 1]
    )
    expected_lanes = {
        lane.matched_member: lane
        for lane in expected_wave_lanes
        if lane.assignment_group_index == group_index
    }
    if set(expected_lanes) != {0, 1}:
        raise ProductionCorpusPilotError("pilot wave omits an expected matched lane")
    lane_records = _trace_records_for_group(
        trace_index,
        group_index,
        expected_lanes=expected_lanes,
        grid_dims=tuple(execution["grid_dims"]),
        initial_state=catalog.state_for_sequence(group_index),
    )
    policy_ids = _policy_id_map(contract)
    episodes = [
        _episode_arrays(
            lane_records[member], group=group, member=member,
            pool_slot=group_index, contract=contract,
            policy_ids=policy_ids,
        )
        for member in (0, 1)
    ]
    offsets = [0]
    descriptors = []
    for member, (arrays, records) in enumerate(zip(episodes, lane_records, strict=True)):
        count = len(records)
        start = offsets[-1]
        offsets.append(start + count)
        episode_id = _episode_id(contract["contract_sha256"], execution, member, records)
        policies = group["members"][member]["policies_by_seat"]
        stratum = G.BY_ID[group["stratum_id"]]
        adapter_route_ids = [
            G.ROUTE_IDS[stratum.focal_route],
            G.ROUTE_IDS[stratum.opponent_route],
        ]
        if member == 1:
            adapter_route_ids.reverse()
        source = {
            "actor_turns": 2 * count,
            "behavior_policy_id": [policy_ids[item] for item in policies],
            "behavior_route_id": adapter_route_ids,
            "end_sequence": execution["sequence"],
            "end_tick": count - 1,
            "episode_sequence": group["episode_sequence"],
            "generation_focal_seat": group["members"][member]["focal_seat"],
            "generation_matched_group_id": group["global_group_ordinal"],
            "generation_matched_member": group["members"][member]["matched_member"],
            "generation_provenance_id": group["provenance_id"],
            "generation_stratum_id": [group["stratum_id"], group["stratum_id"]],
            "lane": member,
            "pool_slot": group_index,
            "start_sequence": execution["sequence"],
            "start_tick": 0,
            "terminal_kind": (
                "terminated"
                if bool(records[-1].outcome["is_done"])
                and int(records[-1].outcome["winner"]) in (0, 1)
                else "truncated"
            ),
            "winner": int(records[-1].outcome["winner"]),
        }
        E._validate_episode_descriptor(
            source,
            end_sequence=execution["sequence"],
            chunk_steps=P.EPISODE_HORIZON,
            lanes=2,
            max_episode_steps=contract["episode_horizon"],
        )
        descriptors.append(
            {
                "episode_id": episode_id,
                "ordinal": 2 * execution["sequence"] + member,
                "source": source,
                "transition_payload_sha256": CF.array_payload_sha256(arrays),
                "transition_start": start,
                "transition_stop": offsets[-1],
            }
        )
        episode_ref = E.EpisodeRef(
            ordinal=2 * execution["sequence"] + member,
            episode_id=episode_id,
            lane=member,
            episode_sequence=group["episode_sequence"],
            pool_slot=group_index,
            start_sequence=execution["sequence"],
            start_tick=0,
            end_sequence=execution["sequence"],
            end_tick=count - 1,
            transitions=count,
            terminal_kind=source["terminal_kind"],
            winner=source["winner"],
            descriptor=source,
        )
        E._validate_episode_arrays(arrays, episode_ref)
    packed = {
        name: np.ascontiguousarray(np.concatenate([episode[name] for episode in episodes], axis=0))
        for name in RAW_DTYPES
    }
    transitions = offsets[-1]
    metadata = {
        "actor_turns": 2 * transitions,
        "contract_sha256": contract["contract_sha256"],
        "episode_count": 2,
        "episode_order": E.ORDER,
        "format": E.FORMAT,
        "no_padding": True,
        "previous_entry_sha256": previous_entry_sha256,
        "schema_profile": RAW_SCHEMA_PROFILE,
        "sequence": execution["sequence"],
        "source_snapshot_sha256": contract["source_snapshot"]["snapshot_sha256"],
        "transitions": transitions,
        "version": E.VERSION,
    }
    return {
        **packed,
        E.OFFSETS_MEMBER: np.asarray(offsets, dtype=np.uint32),
        E.EPISODES_MEMBER: CF.metadata_array({"episodes": descriptors}),
        E.METADATA_MEMBER: CF.metadata_array(metadata),
    }


def _predicted_entry_sha256(
    sequence: int, arrays: Mapping[str, np.ndarray]
) -> str:
    """Predict the deterministic EpisodeMajorWriter entry without committing it."""

    with tempfile.TemporaryDirectory(prefix="lg45-pilot-pack-") as temporary:
        path = Path(temporary) / E.shard_name(sequence)
        attestation = CF.write_archive_atomic(path, arrays, compress=False)
        return E._entry_descriptor(arrays, attestation)["entry_sha256"]


def pack_wave_trace(
    plan: Mapping[str, Any], catalog: BoardCatalog, contract: Mapping[str, Any],
    *, wave_ordinal: int, transition_trace: Sequence[Any],
    previous_entry_sha256: str | None,
) -> tuple[tuple[int, dict[str, np.ndarray]], ...]:
    """Pack one complete verified wave into consecutive matched-group shards."""

    if type(wave_ordinal) is not int or not 1 <= wave_ordinal <= EXPECTED_WAVES:
        raise ProductionCorpusPilotError("wave ordinal is outside the frozen plan")
    expected_contract = build_raw_contract(plan, catalog, episode_horizon=contract.get("episode_horizon"))
    if dict(contract) != expected_contract:
        raise ProductionCorpusPilotError("raw writer contract changed")
    executions = [row for row in plan["execution_groups"] if row["wave_ordinal"] == wave_ordinal]
    if not executions:
        raise ProductionCorpusPilotError("wave has no mapped groups")
    expected_group_indices = {row["assignment_group_index"] for row in executions}
    trace_index = _index_wave_trace(transition_trace, expected_group_indices)
    result = []
    prior = previous_entry_sha256
    for execution in executions:
        arrays = _pack_group(plan, catalog, contract, execution, trace_index, prior)
        result.append((execution["sequence"], arrays))
        prior = _predicted_entry_sha256(execution["sequence"], arrays)
    return tuple(result)


class PilotRawWriter:
    """Context-managed exact-resume bridge over ``EpisodeMajorWriter``."""

    def __init__(
        self, output_root: str | Path, plan: Mapping[str, Any], catalog: BoardCatalog,
        *, resume: bool, episode_horizon: int = P.EPISODE_HORIZON,
    ) -> None:
        self.plan = _json_copy(plan)
        self.catalog = catalog
        self.contract = build_raw_contract(plan, catalog, episode_horizon=episode_horizon)
        self._writer = E.EpisodeMajorWriter(output_root, self.contract, resume=resume)
        if self._writer.next_sequence > EXPECTED_GROUPS:
            self.close()
            raise ProductionCorpusPilotError("raw writer progress exceeds plan")

    def close(self) -> None:
        if getattr(self, "_writer", None) is not None:
            self._writer.close()

    def __enter__(self) -> "PilotRawWriter":
        return self

    def __exit__(self, *_args: Any) -> None:
        self.close()

    @property
    def next_sequence(self) -> int:
        return self._writer.next_sequence

    @property
    def complete_flag(self) -> bool:
        return bool(self._writer.progress["complete"])

    @property
    def next_wave_ordinal(self) -> int | None:
        if self.next_sequence == EXPECTED_GROUPS:
            return None
        return self.plan["execution_groups"][self.next_sequence]["wave_ordinal"]

    @property
    def partial_group_prefix(self) -> int:
        if self.next_sequence == EXPECTED_GROUPS:
            return 0
        record = self.plan["execution_groups"][self.next_sequence]
        return record["wave_group_offset"]

    def status(self) -> dict[str, Any]:
        return {
            "complete": self.complete_flag,
            "group_count": EXPECTED_GROUPS,
            "next_sequence": self.next_sequence,
            "next_wave_ordinal": self.next_wave_ordinal,
            "partial_group_prefix": self.partial_group_prefix,
            "pilot_plan_sha256": self.plan["plan_sha256"],
            "production_admissible": False,
            "raw_contract_sha256": self.contract["contract_sha256"],
            "wave_count": EXPECTED_WAVES,
        }

    def append_wave(
        self, wave_ordinal: int, transition_trace: Sequence[Any]
    ) -> tuple[Mapping[str, Any], ...]:
        if self.complete_flag:
            raise ProductionCorpusPilotError("raw writer is already complete")
        if self.next_wave_ordinal != wave_ordinal:
            raise ProductionCorpusPilotError("wave append is out of frozen resume order")
        executions = [row for row in self.plan["execution_groups"] if row["wave_ordinal"] == wave_ordinal]
        trace_index = _index_wave_trace(
            transition_trace,
            {row["assignment_group_index"] for row in executions},
        )
        entries = []
        for execution in executions:
            sequence = execution["sequence"]
            previous = (
                self._writer.progress["entries"][sequence]["previous_entry_sha256"]
                if sequence < self.next_sequence
                else self._writer.last_entry_sha256
            )
            arrays = _pack_group(
                self.plan, self.catalog, self.contract, execution,
                trace_index, previous,
            )
            if sequence < self.next_sequence:
                existing = CF.load_archive(
                    self._writer.root / E.SHARD_DIRECTORY / E.shard_name(sequence)
                )
                if CF.array_payload_sha256(existing) != CF.array_payload_sha256(arrays):
                    raise ProductionCorpusPilotError("partial-wave resume payload changed")
                continue
            if sequence != self.next_sequence:
                raise ProductionCorpusPilotError("wave append would skip a raw group")
            entries.append(self._writer.append(sequence, arrays))
        return tuple(entries)

    def complete(self) -> dict[str, Any]:
        return self._writer.complete(plan_count=EXPECTED_GROUPS)


def open_raw_writer(
    output_root: str | Path, plan: Mapping[str, Any], catalog: BoardCatalog,
    *, resume: bool, episode_horizon: int = P.EPISODE_HORIZON,
) -> PilotRawWriter:
    """Open the context-managed raw writer; opening never runs a workload."""

    return PilotRawWriter(
        output_root, plan, catalog, resume=resume, episode_horizon=episode_horizon
    )


def read_raw_status(
    output_root: str | Path,
    plan: Mapping[str, Any],
    catalog: BoardCatalog | None = None,
    *,
    episode_horizon: int = P.EPISODE_HORIZON,
) -> dict[str, Any]:
    """Read and authenticate the raw progress header without a lock or workload.

    This verifies the plan/run digests, entry hash chain, archive inventory and
    manifest header.  It intentionally does not rehash every large archive;
    opening ``PilotRawWriter(..., resume=True)`` performs that deep check before
    any append.
    """

    plan_value = _json_copy(plan)
    claimed_plan = plan_value.pop("plan_sha256", None)
    if (
        claimed_plan != _sha(plan_value)
        or plan.get("group_count") != EXPECTED_GROUPS
        or plan.get("wave_count") != EXPECTED_WAVES
    ):
        raise ProductionCorpusPilotError("status pilot plan digest changed")
    root = Path(output_root).absolute()
    if not root.exists():
        return {
            "archive_payloads_rehashed": False,
            "complete": False,
            "exists": False,
            "group_count": EXPECTED_GROUPS,
            "next_sequence": 0,
            "next_wave_ordinal": plan["execution_groups"][0]["wave_ordinal"],
            "partial_group_prefix": 0,
            "pilot_plan_sha256": plan["plan_sha256"],
            "production_admissible": False,
            "wave_count": EXPECTED_WAVES,
        }
    if root.is_symlink() or not root.is_dir():
        raise ProductionCorpusPilotError("raw status root is unsafe")
    contract = CF.load_json(root / E.RUN_FILE)
    bound_contract = {
        name: item for name, item in contract.items() if name != "contract_sha256"
    }
    if (
        contract.get("contract_sha256") != _sha(bound_contract)
        or contract.get("pilot_plan_sha256") != plan["plan_sha256"]
        or contract.get("production_admissible") is not False
        or contract.get("production_ready") is not False
    ):
        raise ProductionCorpusPilotError("raw status contract changed")
    if catalog is not None and contract != build_raw_contract(
        plan, catalog, episode_horizon=episode_horizon
    ):
        raise ProductionCorpusPilotError("raw status contract differs from catalog")
    progress = CF.load_json(root / E.PROGRESS_FILE)
    if not isinstance(progress, dict) or set(progress) != {
        "complete", "content_root_sha256", "contract_sha256", "entries", "format", "version"
    }:
        raise ProductionCorpusPilotError("raw status progress fields changed")
    entries = progress["entries"]
    if (
        progress["format"] != E.FORMAT
        or progress["version"] != E.VERSION
        or progress["contract_sha256"] != contract["contract_sha256"]
        or type(progress["complete"]) is not bool
        or not isinstance(entries, list)
        or len(entries) > EXPECTED_GROUPS
    ):
        raise ProductionCorpusPilotError("raw status progress identity changed")
    prior = None
    expected_names = set()
    for sequence, entry in enumerate(entries):
        if (
            not isinstance(entry, dict)
            or entry.get("sequence") != sequence
            or entry.get("previous_entry_sha256") != prior
        ):
            raise ProductionCorpusPilotError("raw status entry chain changed")
        payload = dict(entry)
        entry_sha256 = payload.pop("entry_sha256", None)
        if entry_sha256 != CF.sha256_bytes(E.ENTRY_DOMAIN + CF.canonical_json(payload)):
            raise ProductionCorpusPilotError("raw status entry digest changed")
        archive = entry.get("archive")
        expected_name = E.shard_name(sequence)
        path = root / E.SHARD_DIRECTORY / expected_name
        if (
            not isinstance(archive, dict)
            or archive.get("path") != expected_name
            or path.is_symlink()
            or not path.is_file()
            or path.stat().st_size != archive.get("bytes")
        ):
            raise ProductionCorpusPilotError("raw status archive inventory changed")
        expected_names.add(expected_name)
        prior = entry_sha256
    shard_root = root / E.SHARD_DIRECTORY
    if shard_root.is_symlink() or not shard_root.is_dir():
        raise ProductionCorpusPilotError("raw status shard root is unsafe")
    actual_names = {path.name for path in shard_root.iterdir() if path.is_file()}
    allowed = expected_names | {E.shard_name(len(entries))}
    if not expected_names <= actual_names or not actual_names <= allowed:
        raise ProductionCorpusPilotError("raw status shard inventory is unexpected")
    if progress["complete"]:
        manifest = CF.load_json(root / E.MANIFEST_FILE)
        descriptor = {
            name: item for name, item in manifest.items() if name != "manifest_sha256"
        }
        if (
            len(entries) != EXPECTED_GROUPS
            or manifest.get("manifest_sha256") != _sha(descriptor)
            or manifest.get("contract_sha256") != contract["contract_sha256"]
            or manifest.get("production_admissible") is not False
            or manifest.get("content_root_sha256") != progress["content_root_sha256"]
        ):
            raise ProductionCorpusPilotError("raw status completion manifest changed")
    elif (root / E.MANIFEST_FILE).exists() or progress["content_root_sha256"] is not None:
        raise ProductionCorpusPilotError("incomplete raw status has completion state")
    next_sequence = len(entries)
    next_record = (
        None if next_sequence == EXPECTED_GROUPS
        else plan["execution_groups"][next_sequence]
    )
    return {
        "actor_turns": sum(int(entry["actor_turns"]) for entry in entries),
        "archive_payloads_rehashed": False,
        "complete": progress["complete"],
        "episode_count": sum(int(entry["episode_count"]) for entry in entries),
        "exists": True,
        "group_count": EXPECTED_GROUPS,
        "next_sequence": next_sequence,
        "next_wave_ordinal": None if next_record is None else next_record["wave_ordinal"],
        "partial_group_prefix": 0 if next_record is None else next_record["wave_group_offset"],
        "pilot_plan_sha256": plan["plan_sha256"],
        "production_admissible": False,
        "raw_contract_sha256": contract["contract_sha256"],
        "transition_count": sum(int(entry["transitions"]) for entry in entries),
        "wave_count": EXPECTED_WAVES,
    }


__all__ = [
    "BoardCatalog",
    "DEFAULT_HELDOUT_ROOTS",
    "EXPECTED_EPISODES",
    "EXPECTED_GROUPS",
    "EXPECTED_WAVES",
    "PilotRawWriter",
    "ProductionCorpusPilotError",
    "build_pilot_plan",
    "build_raw_contract",
    "materialize_or_load_boards",
    "open_raw_writer",
    "pack_wave_trace",
    "raw_schema_manifest",
    "read_raw_status",
    "validate_pilot_plan",
]
