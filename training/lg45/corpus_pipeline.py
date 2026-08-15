"""Production orchestration for exact LG-45 sequential corpus generation.

The pipeline has one accelerator rollout producer and a bounded pool of CPU
process consumers.  The handoff is an on-disk queue beneath the corpus root,
so a crash never depends on in-memory futures for recovery.  Consumers derive
privileged/counterfactual labels, validate chronology, deterministically
compress both shard halves, and stage their attestations.  The coordinator
publishes only consecutive shard pairs and advances one fsync'd progress file.

Defaults target one RTX 3090 and a Ryzen 7950X: 128 environments x 32 scan
steps, four logical CPUs reserved for the GPU feed and OS, one worker per
remaining physical-core estimate, and eight NVMe queue slots.  Every value is
part of the run contract and may be overridden without hardcoding a device
count.
"""

from __future__ import annotations

import concurrent.futures
import fcntl
import multiprocessing
import os
import platform
import shutil
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import jax
import jaxlib
import jax.numpy as jnp
import numpy as np

from generals.core.env import GeneralsEnv
from generals.core.game import GameState
from training import memory as MEMORY
from training import wire as WIRE
from training.lg45 import corpus_format as CF
from training.lg45 import history as HISTORY
from training.lg45 import corpus_rollout as CR
from training.lg45 import rollout_coverage as RC


LARGE_CONFIRMATION = "LG45_CORPUS_OVER_100K_ACK"
COMPETITION_DIMENSIONS = tuple(
    (height, width) for height in range(18, 22) for width in range(18, 22)
)
RAW_PREFIX = "raw-"
RAW_FORMAT = "lg45-raw-rollout"
RAW_VERSION = 2
PRODUCER_STATE_VERSION = 2
PRODUCER_STATE_PREFIX = "producer-state-"
RUN_FILE = "run.json"
BOARDS_FILE = "boards.json"
PROGRESS_FILE = "progress.json"
MANIFEST_FILE = "manifest.json"


@dataclass(frozen=True)
class ResourceTopology:
    reserved_logical_cpus: int
    worker_processes: int
    queue_depth: int
    producer_devices: int = 1

    @classmethod
    def detect(
        cls,
        *,
        reserved_logical_cpus: int = 4,
        worker_processes: int | None = None,
        queue_depth: int | None = None,
        producer_devices: int | None = None,
    ) -> "ResourceTopology":
        logical = os.cpu_count() or 1
        if hasattr(os, "sched_getaffinity"):
            logical = min(logical, len(os.sched_getaffinity(0)))
        if not 0 <= reserved_logical_cpus < logical:
            raise ValueError("reserved logical CPUs must lie in 0..cpu_count-1")
        available = logical - reserved_logical_cpus
        # SMT siblings do not double DEFLATE throughput.  One process per
        # physical-core estimate saturates a 7950X without starving JAX feed.
        workers = max(1, (available + 1) // 2) if worker_processes is None else worker_processes
        depth = max(2, min(workers, 8)) if queue_depth is None else queue_depth
        if producer_devices is None:
            producer_devices = 1
        if type(workers) is not int or not 1 <= workers <= available:
            raise ValueError(
                f"worker_processes must lie in 1..{available} after the reserved CPU margin"
            )
        return cls(
            reserved_logical_cpus=reserved_logical_cpus,
            worker_processes=workers,
            queue_depth=depth,
            producer_devices=producer_devices,
        )

    def __post_init__(self) -> None:
        if type(self.reserved_logical_cpus) is not int or self.reserved_logical_cpus < 0:
            raise ValueError("reserved_logical_cpus must be nonnegative")
        if type(self.worker_processes) is not int or self.worker_processes <= 0:
            raise ValueError("worker_processes must be positive")
        if type(self.queue_depth) is not int or self.queue_depth <= 0:
            raise ValueError("queue_depth must be positive")
        if type(self.producer_devices) is not int or self.producer_devices <= 0:
            raise ValueError("producer_devices must be positive")
        if self.producer_devices != 1:
            raise ValueError(
                "corpus format v1 supports one deterministic producer stream; "
                "run one disjoint output root per accelerator and merge manifests"
            )


@dataclass(frozen=True)
class CorpusConfig:
    seed: int
    split: str
    target_actor_turns: int
    pool_size: int = 2048
    producer: CR.ProducerSpec = field(default_factory=CR.ProducerSpec)
    topology: ResourceTopology = field(default_factory=ResourceTopology.detect)
    coverage_gates: RC.CoverageGates = field(default_factory=RC.CoverageGates)
    route_pairs: tuple[tuple[str, str], ...] = (
        ("expander", "random"),
        ("random", "expander"),
        ("builder_seed", "touch_finisher"),
        ("builder_chain", "frontier_sweep"),
        ("frontier_sweep", "security"),
        ("touch_finisher", "builder_chain"),
        ("collector", "hunter"),
        ("hunter", "harvester"),
        ("build_economy", "security"),
        ("security", "build_economy"),
    )
    excluded_board_digests: tuple[str, ...] = ()
    exclusion_sources: tuple[Mapping[str, Any], ...] = ()
    smoke: bool = False
    large_confirmation: str | None = None
    board_candidate_batch: int = 16
    require_production_admission: bool = False
    requested_platform: str = "auto"

    def __post_init__(self) -> None:
        if type(self.seed) is not int or not 0 <= self.seed < 2**31:
            raise ValueError("seed must be an integer in 0..2^31-1")
        if self.split not in CF.SPLIT_NAMES:
            raise ValueError(f"split must be one of {CF.SPLIT_NAMES}")
        if type(self.target_actor_turns) is not int or self.target_actor_turns <= 0:
            raise ValueError("target_actor_turns must be positive")
        if type(self.pool_size) is not int or self.pool_size < self.producer.num_envs:
            raise ValueError("pool_size must be at least num_envs")
        if self.pool_size % len(COMPETITION_DIMENSIONS):
            raise ValueError("pool_size must be divisible by 16 competition dimensions")
        if not self.route_pairs:
            raise ValueError("route_pairs cannot be empty")
        if not isinstance(self.coverage_gates, RC.CoverageGates):
            raise TypeError("coverage_gates must be CoverageGates")
        for pair in self.route_pairs:
            if len(pair) != 2 or any(name not in CR.SCRIPT_ROUTES for name in pair):
                raise ValueError(f"invalid route pair {pair!r}")
        for digest in self.excluded_board_digests:
            if not CF.SHA256_RE.fullmatch(digest):
                raise ValueError(f"invalid excluded board digest {digest!r}")
        if type(self.board_candidate_batch) is not int or self.board_candidate_batch <= 0:
            raise ValueError("board_candidate_batch must be positive")
        if self.require_production_admission:
            raise ValueError(
                "LG45 plan-v2 production admission is unavailable: exact future-horizon "
                "security/conversion labels are not implemented; use bootstrap mode only"
            )
        if self.requested_platform not in ("auto", "gpu", "cpu"):
            raise ValueError("requested_platform must be auto, gpu, or cpu")
        if self.smoke:
            if self.producer.episode_horizon > 32:
                raise ValueError("smoke episode_horizon cannot exceed 32")
            if self.target_actor_turns > self.producer.actor_turns_per_chunk:
                raise ValueError("smoke runs are limited to one rollout chunk")
        elif self.producer.episode_horizon != 1200:
            raise ValueError("production corpus episodes must use the 1200-turn horizon")
        possible = self.target_actor_turns + self.producer.actor_turns_per_chunk - 1
        if possible > 100_000 and self.large_confirmation != LARGE_CONFIRMATION:
            raise ValueError(
                "run can exceed 100,000 actor turns; pass the exact large-run "
                f"confirmation {LARGE_CONFIRMATION!r}"
            )

    def contract(self) -> dict[str, Any]:
        return {
            "board_candidate_batch": self.board_candidate_batch,
            "competition_dimensions": [list(item) for item in COMPETITION_DIMENSIONS],
            "coverage_gates": asdict(self.coverage_gates),
            "environment_mode": "competition",
            "excluded_board_count": len(self.excluded_board_digests),
            "excluded_board_root": CF.board_digest_root(self.excluded_board_digests),
            "exclusion_sources": [dict(item) for item in self.exclusion_sources],
            "format": CF.FORMAT,
            "format_version": CF.FORMAT_VERSION,
            "raw_rollout_version": RAW_VERSION,
            "rollout_version": CR.ROLLOUT_VERSION,
            "producer_state_version": PRODUCER_STATE_VERSION,
            "script_routes": dict(CR.SCRIPT_ROUTES),
            "script_state_fields": list(CR.ScriptState._fields),
            "pool_size": self.pool_size,
            "production_admission_required": self.require_production_admission,
            "production_admissible": CF.PRODUCTION_ADMISSIBLE,
            "producer": asdict(self.producer),
            "route_pairs": [list(item) for item in self.route_pairs],
            "requested_platform": self.requested_platform,
            "seed": self.seed,
            "smoke": self.smoke,
            "split": self.split,
            "split_ranges": [list(item) for item in CF.SPLIT_RANGES],
            "schema_profile": CF.SCHEMA_PROFILE,
            "target_actor_turns": self.target_actor_turns,
            "topology": asdict(self.topology),
            "provenance": _source_provenance(),
        }

    @property
    def contract_sha256(self) -> str:
        return CF.sha256_bytes(CF.canonical_json(self.contract()))


@dataclass(frozen=True)
class BoardPool:
    env: GeneralsEnv
    states: GameState
    digests: tuple[str, ...]
    candidate_indices: np.ndarray
    grid_dims: np.ndarray
    public_attestation: Mapping[str, Any]
    privileged_attestation: Mapping[str, Any]


def _source_provenance() -> dict[str, Any]:
    repository = Path(__file__).resolve().parents[2]
    relative_paths = (
        "scripts/lg45_generate_corpus.py",
        "training/lg45/corpus_format.py",
        "training/lg45/corpus_rollout.py",
        "training/lg45/corpus_pipeline.py",
        "training/lg45/corpus_worker.py",
        "generals/core/game.py",
        "generals/core/env.py",
        "generals/modifiers/build_castles.py",
        "generals/modifiers/deathtouch.py",
        "training/wire.py",
        "training/memory.py",
        "training/features.py",
        "training/lg45/history.py",
    )
    source_hashes = {}
    for relative in relative_paths:
        path = repository / relative
        if not path.is_file() or path.is_symlink():
            raise FileNotFoundError(f"bound source is not a regular file: {path}")
        source_hashes[relative] = CF.file_sha256(path)
    environment = GeneralsEnv(mode="competition", pool_size=16)
    rule_fields = (
        "mode", "min_grid_size", "max_grid_size", "pad_to", "truncation",
        "mountain_density_range", "num_castles_range", "min_generals_distance",
        "max_generals_distance", "castle_val_range", "perfect_info",
        "build_castles", "deathtouch_turn",
    )
    return {
        "environment_signature": {
            name: (
                list(getattr(environment, name))
                if isinstance(getattr(environment, name), tuple)
                else getattr(environment, name)
            )
            for name in rule_fields
        },
        "software": {
            "jax": jax.__version__,
            "jaxlib": jaxlib.__version__,
            "numpy": np.__version__,
            "python": platform.python_version(),
            "python_implementation": platform.python_implementation(),
        },
        "source_sha256": source_hashes,
    }


def _state_at(states: GameState, index: int) -> GameState:
    return jax.tree.map(lambda value: value[index], states)


def _stack_states(states: Sequence[GameState]) -> GameState:
    return jax.tree.map(lambda *values: jnp.stack(values), *states)


def _candidate_key(seed: int, candidate_index: int):
    key = jax.random.PRNGKey(seed)
    key = jax.random.fold_in(key, np.uint32(0x4C473435))
    return jax.random.fold_in(key, np.uint32(candidate_index))


def _board_digest(state: GameState) -> str:
    concrete = jax.device_get(state)
    return CF.canonical_board_sha256(
        np.asarray(concrete.mountains),
        np.asarray(concrete.general_positions),
        np.asarray(concrete.grid_dims),
    )


def build_board_pool(config: CorpusConfig) -> tuple[GeneralsEnv, GameState, tuple[str, ...], np.ndarray, np.ndarray]:
    """Generate a dimension-balanced, split-filtered exact competition pool."""

    env = GeneralsEnv(mode="competition", pool_size=config.pool_size)
    quota = config.pool_size // len(COMPETITION_DIMENSIONS)
    accepted: list[list[tuple[int, str, GameState]]] = [
        [] for _ in COMPETITION_DIMENSIONS
    ]
    excluded = set(config.excluded_board_digests)
    seen = set(excluded)
    rounds = 0
    max_rounds = max(10_000, quota * 100)
    while min(len(bucket) for bucket in accepted) < quota:
        if rounds >= max_rounds:
            counts = [len(bucket) for bucket in accepted]
            raise RuntimeError(f"board split filter exhausted candidate budget: {counts}")
        batch_rounds = range(rounds, rounds + config.board_candidate_batch)
        for dimension_index, (height, width) in enumerate(COMPETITION_DIMENSIONS):
            if len(accepted[dimension_index]) >= quota:
                continue
            candidate_indices = [
                round_index * len(COMPETITION_DIMENSIONS) + dimension_index
                for round_index in batch_rounds
            ]
            keys = jnp.stack(
                [_candidate_key(config.seed, index) for index in candidate_indices]
            )
            batch = env._make_pool_batch(keys, height, width)
            batch = jax.device_get(batch)
            for offset, candidate_index in enumerate(candidate_indices):
                state = _state_at(batch, offset)
                digest = _board_digest(state)
                if digest in seen or CF.split_for_board(digest) != config.split:
                    continue
                seen.add(digest)
                accepted[dimension_index].append((candidate_index, digest, state))
                if len(accepted[dimension_index]) >= quota:
                    break
        rounds += config.board_candidate_batch

    ordered: list[tuple[int, str, GameState]] = []
    for position in range(quota):
        for dimension_index in range(len(COMPETITION_DIMENSIONS)):
            ordered.append(accepted[dimension_index][position])
    states = _stack_states([item[2] for item in ordered])
    candidates = np.asarray([item[0] for item in ordered], dtype=np.uint64)
    digests = tuple(item[1] for item in ordered)
    dimensions = np.asarray(jax.device_get(states.grid_dims), dtype=np.uint8)
    return env, states, digests, candidates, dimensions


def _game_state_arrays(states: GameState, prefix: str = "state_") -> dict[str, np.ndarray]:
    return {
        f"{prefix}{name}": np.asarray(jax.device_get(getattr(states, name)))
        for name in states._fields
    }


def _game_state_from_arrays(arrays: Mapping[str, np.ndarray], prefix: str = "state_") -> GameState:
    missing = [name for name in GameState._fields if f"{prefix}{name}" not in arrays]
    if missing:
        raise CF.CorpusFormatError(f"board/producer state is missing fields: {missing}")
    return GameState(*(jnp.asarray(arrays[f"{prefix}{name}"]) for name in GameState._fields))


def _write_board_tables(
    root: Path,
    config: CorpusConfig,
    states: GameState,
    digests: Sequence[str],
    candidates: np.ndarray,
    dimensions: np.ndarray,
) -> dict[str, Any]:
    pair_sha = CF.sha256_bytes(
        CF.canonical_json(
            {
                "contract_sha256": config.contract_sha256,
                "digest_root": CF.board_digest_root(digests),
            }
        )
    )
    common = {
        "contract_sha256": config.contract_sha256,
        "format": CF.BOARD_FORMAT,
        "pair_sha256": pair_sha,
        "version": CF.BOARD_FORMAT_VERSION,
    }
    public_arrays = {
        "metadata_json": CF.metadata_array({**common, "kind": "public"}),
        "pool_slot": np.arange(len(digests), dtype=np.uint32),
        "board_sha256": np.asarray(digests, dtype="S64"),
        "candidate_index": np.asarray(candidates, dtype=np.uint64),
        "grid_dims": np.asarray(dimensions, dtype=np.uint8),
    }
    privileged_arrays = {
        "metadata_json": CF.metadata_array({**common, "kind": "privileged"}),
        **_game_state_arrays(states),
    }
    public = CF.write_archive_atomic(root / "boards-public.npz", public_arrays)
    privileged = CF.write_archive_atomic(
        root / "boards-privileged.npz", privileged_arrays
    )
    attestation = {
        "board_count": len(digests),
        "board_digest_root": CF.board_digest_root(digests),
        "pair_sha256": pair_sha,
        "public": public,
        "privileged": privileged,
    }
    CF.write_json_atomic(root / BOARDS_FILE, attestation, replace=False)
    return attestation


def _load_board_tables(root: Path, config: CorpusConfig) -> BoardPool:
    attestation = CF.load_json(root / BOARDS_FILE)
    public_path = root / "boards-public.npz"
    privileged_path = root / "boards-privileged.npz"
    public = CF.load_archive(public_path, expected_sha256=attestation["public"]["sha256"])
    privileged = CF.load_archive(
        privileged_path, expected_sha256=attestation["privileged"]["sha256"]
    )
    public_meta = CF.decode_metadata(public["metadata_json"])
    privileged_meta = CF.decode_metadata(privileged["metadata_json"])
    if public_meta.get("contract_sha256") != config.contract_sha256:
        raise CF.CorpusFormatError("board table contract mismatch")
    if public_meta.get("pair_sha256") != privileged_meta.get("pair_sha256"):
        raise CF.CorpusFormatError("public/privileged board pair mismatch")
    digests = tuple(value.decode("ascii") for value in public["board_sha256"])
    if len(digests) != config.pool_size or len(set(digests)) != len(digests):
        raise CF.CorpusFormatError("board table count/uniqueness mismatch")
    if any(CF.split_for_board(value) != config.split for value in digests):
        raise CF.CorpusFormatError("board table crosses the requested split")
    if set(digests) & set(config.excluded_board_digests):
        raise CF.CorpusFormatError("board table intersects the exclusion ledger")
    if CF.board_digest_root(digests) != attestation["board_digest_root"]:
        raise CF.CorpusFormatError("board digest root mismatch")
    states = _game_state_from_arrays(privileged)
    env = GeneralsEnv(mode="competition", pool_size=config.pool_size)
    return BoardPool(
        env=env,
        states=states,
        digests=digests,
        candidate_indices=np.asarray(public["candidate_index"], dtype=np.uint64),
        grid_dims=np.asarray(public["grid_dims"], dtype=np.uint8),
        public_attestation=attestation["public"],
        privileged_attestation=attestation["privileged"],
    )


def _routes(config: CorpusConfig) -> np.ndarray:
    result = np.empty((config.producer.num_envs, 2), dtype=np.int32)
    for lane in range(config.producer.num_envs):
        pair = config.route_pairs[lane % len(config.route_pairs)]
        result[lane] = [CR.SCRIPT_ROUTES[pair[0]], CR.SCRIPT_ROUTES[pair[1]]]
    return CR.validate_routes(result, config.producer.num_envs)


def _ownership_code(ownership: np.ndarray) -> np.ndarray:
    ownership = np.asarray(ownership, dtype=bool)
    if ownership.shape[-3] != 2:
        raise CF.CorpusFormatError("ownership must have a two-seat axis")
    overlap = ownership[..., 0, :, :] & ownership[..., 1, :, :]
    if np.any(overlap):
        raise CF.CorpusFormatError("a cell cannot be owned by both seats")
    return np.where(
        ownership[..., 0, :, :],
        np.int8(0),
        np.where(ownership[..., 1, :, :], np.int8(1), np.int8(-1)),
    )


def _wire_arrays(frame, prefix: str = "wire_") -> dict[str, np.ndarray]:
    mapping = {
        "type_grid": "type",
        "owner_grid": "owner",
        "army_grid": "army",
        "turn": "turn",
        "my_land": "my_land",
        "my_army": "my_army",
        "opp_land": "opp_land",
        "opp_army": "opp_army",
    }
    return {
        f"{prefix}{target}": np.asarray(jax.device_get(getattr(frame, source)))
        for source, target in mapping.items()
    }


def _memory_arrays(memory, prefix: str = "carry_memory_") -> dict[str, np.ndarray]:
    return {
        f"{prefix}{name}": np.asarray(jax.device_get(getattr(memory, name)))
        for name in memory._fields
    }


def _script_state_arrays(
    state: CR.ScriptState, prefix: str = "carry_script_"
) -> dict[str, np.ndarray]:
    return {
        f"{prefix}{name}": np.asarray(jax.device_get(getattr(state, name)))
        for name in state._fields
    }


def _raw_chunk_arrays(
    chunk: CR.RawRolloutChunk,
    *,
    contract_sha256: str,
    sequence: int,
) -> dict[str, np.ndarray]:
    concrete = jax.device_get(chunk)
    steps = concrete.steps
    metadata = {
        "contract_sha256": contract_sha256,
        "format": RAW_FORMAT,
        "sequence": sequence,
        "version": RAW_VERSION,
    }
    arrays: dict[str, np.ndarray] = {
        "metadata_json": CF.metadata_array(metadata),
        "state_armies": np.asarray(steps.state.armies),
        "state_ownership": np.asarray(steps.state.ownership),
        "state_castles": np.asarray(steps.state.castles),
        "state_general_positions": np.asarray(steps.state.general_positions),
        "state_grid_dims": np.asarray(steps.state.grid_dims),
        "state_time": np.asarray(steps.state.time),
        "state_winner": np.asarray(steps.state.winner),
        "next_armies": np.asarray(steps.successor.armies),
        "next_ownership": np.asarray(steps.successor.ownership),
        "next_castles": np.asarray(steps.successor.castles),
        "next_time": np.asarray(steps.successor.time),
        "next_winner": np.asarray(steps.successor.winner),
        "actions": np.asarray(steps.actions),
        "behavior_policy_id": np.asarray(steps.behavior_policy_id),
        "behavior_log_probability": np.asarray(steps.behavior_log_probability),
        "behavior_value": np.asarray(steps.behavior_value),
        "behavior_value_valid": np.asarray(steps.behavior_value_valid),
        "episode_lane": np.asarray(steps.lane_ids),
        "episode_sequence": np.asarray(steps.episode_sequences),
        "episode_step": np.asarray(steps.episode_steps),
        "pool_slot": np.asarray(steps.pool_slots),
        "build_eligible": np.asarray(steps.build_eligible),
        "legal_build_count": np.asarray(steps.legal_build_count),
        "terminated": np.asarray(steps.terminated),
        "truncated": np.asarray(steps.truncated),
        "winner": np.asarray(steps.winner),
        **_wire_arrays(steps.observations),
        **_game_state_arrays(concrete.final_carry.game_state, "carry_state_"),
        **_wire_arrays(concrete.final_carry.observations, "carry_wire_"),
        **_memory_arrays(concrete.final_carry.memories),
        **_script_state_arrays(concrete.final_carry.script_states),
        "carry_rng_keys": np.asarray(concrete.final_carry.rng_keys),
        "carry_lane_ids": np.asarray(concrete.final_carry.lane_ids),
        "carry_episode_sequences": np.asarray(concrete.final_carry.episode_sequences),
        "carry_episode_steps": np.asarray(concrete.final_carry.episode_steps),
        "carry_pool_slots": np.asarray(concrete.final_carry.pool_slots),
    }
    return arrays


def _carry_from_arrays(arrays: Mapping[str, np.ndarray]) -> CR.ProducerCarry:
    from training import memory as M
    from training import wire as W

    wire_names = {
        "type_grid": "type",
        "owner_grid": "owner",
        "army_grid": "army",
        "turn": "turn",
        "my_land": "my_land",
        "my_army": "my_army",
        "opp_land": "opp_land",
        "opp_army": "opp_army",
    }
    observations = W.WireFrame(
        *(jnp.asarray(arrays[f"carry_wire_{wire_names[name]}"]) for name in W.WireFrame._fields)
    )
    memories = M.MemoryState(
        *(jnp.asarray(arrays[f"carry_memory_{name}"]) for name in M.MemoryState._fields)
    )
    return CR.ProducerCarry(
        game_state=_game_state_from_arrays(arrays, "carry_state_"),
        observations=observations,
        memories=memories,
        rng_keys=jnp.asarray(arrays["carry_rng_keys"]),
        script_states=CR.ScriptState(
            *(
                jnp.asarray(arrays[f"carry_script_{name}"])
                for name in CR.ScriptState._fields
            )
        ),
        lane_ids=jnp.asarray(arrays["carry_lane_ids"]),
        episode_sequences=jnp.asarray(arrays["carry_episode_sequences"]),
        episode_steps=jnp.asarray(arrays["carry_episode_steps"]),
        pool_slots=jnp.asarray(arrays["carry_pool_slots"]),
    )


def _raw_metadata(arrays: Mapping[str, np.ndarray]) -> dict[str, Any]:
    metadata = CF.decode_metadata(arrays["metadata_json"])
    if metadata.get("format") != RAW_FORMAT or metadata.get("version") != RAW_VERSION:
        raise CF.CorpusFormatError("raw rollout format/version mismatch")
    return metadata


def _validate_raw(arrays: Mapping[str, np.ndarray], contract_sha256: str, sequence: int) -> tuple[int, int]:
    metadata = _raw_metadata(arrays)
    if metadata.get("contract_sha256") != contract_sha256 or metadata.get("sequence") != sequence:
        raise CF.CorpusFormatError("raw rollout identity mismatch")
    actions = np.asarray(arrays["actions"])
    if actions.ndim != 4 or actions.shape[-2:] != (2, 5) or actions.dtype.kind not in "iu":
        raise CF.CorpusFormatError("raw actions must have shape (T,B,2,5)")
    time_steps, lanes = actions.shape[:2]
    expected_grid = (time_steps, lanes, 21, 21)
    for name in ("state_armies", "state_castles", "next_armies", "next_castles"):
        if np.asarray(arrays[name]).shape != expected_grid:
            raise CF.CorpusFormatError(f"raw {name} has the wrong shape")
    if np.asarray(arrays["state_ownership"]).shape != (time_steps, lanes, 2, 21, 21):
        raise CF.CorpusFormatError("raw state_ownership has the wrong shape")
    if np.any((actions[..., 0] < 0) | (actions[..., 0] > 2)):
        raise CF.CorpusFormatError("raw action kind lies outside move/pass/build")
    canonical_pass = actions[..., 0] == 1
    if np.any(actions[..., 1:][canonical_pass] != 0):
        raise CF.CorpusFormatError("raw pass actions are not canonical")
    state_time = np.asarray(arrays["state_time"])
    next_time = np.asarray(arrays["next_time"])
    if np.any(next_time != state_time + 1):
        raise CF.CorpusFormatError("every exact successor must advance one turn")
    wire_turn = np.asarray(arrays["wire_turn"])
    if wire_turn.shape != (time_steps, lanes, 2):
        raise CF.CorpusFormatError("raw wire turn shape mismatch")
    if np.any(wire_turn != state_time[..., None]):
        raise CF.CorpusFormatError("wire/state chronology mismatch")
    terminated = np.asarray(arrays["terminated"], dtype=bool)
    truncated = np.asarray(arrays["truncated"], dtype=bool)
    if np.any(terminated & truncated):
        raise CF.CorpusFormatError("a step cannot terminate and truncate")
    return time_steps, lanes


def _totals(armies: np.ndarray, ownership: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    army = np.stack(
        [np.sum(np.where(ownership[..., seat, :, :], armies, 0), axis=(-2, -1)) for seat in range(2)],
        axis=-1,
    )
    land = np.stack(
        [np.sum(ownership[..., seat, :, :], axis=(-2, -1)) for seat in range(2)],
        axis=-1,
    )
    return army.astype(np.int32), land.astype(np.int16)


def _counterfactual_labels(arrays: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Exact unilateral selected-action outcome relative to a pass baseline."""

    actions = np.asarray(arrays["actions"], dtype=np.int32)
    armies = np.asarray(arrays["state_armies"], dtype=np.int32)
    ownership = np.asarray(arrays["state_ownership"], dtype=bool)
    castles = np.asarray(arrays["state_castles"], dtype=bool)
    generals = np.asarray(arrays["state_general_positions"], dtype=np.int32)
    dimensions = np.asarray(arrays["state_grid_dims"], dtype=np.int32)
    time_steps, lanes = actions.shape[:2]
    swing = np.zeros((time_steps, lanes, 2), dtype=np.int32)
    land_delta = np.zeros((time_steps, lanes, 2), dtype=np.int8)
    general_capture = np.zeros((time_steps, lanes, 2), dtype=np.uint8)
    build_cost = np.zeros((time_steps, lanes, 2), dtype=np.int16)
    offsets = ((-1, 0), (1, 0), (0, -1), (0, 1))
    for tick in range(time_steps):
        for lane in range(lanes):
            height, width = dimensions[tick, lane]
            for seat in range(2):
                kind, row, column, direction, split = actions[tick, lane, seat]
                if kind == 0:
                    if not (0 <= row < height and 0 <= column < width and 0 <= direction < 4):
                        continue
                    source = int(armies[tick, lane, row, column])
                    if not ownership[tick, lane, seat, row, column] or source < 2:
                        continue
                    dr, dc = offsets[direction]
                    destination_row, destination_column = row + dr, column + dc
                    if not (0 <= destination_row < height and 0 <= destination_column < width):
                        continue
                    moved = source // 2 if split == 1 else source - 1
                    moved = max(0, min(moved, source - 1))
                    if moved == 0:
                        continue
                    if ownership[tick, lane, seat, destination_row, destination_column]:
                        continue
                    defender = int(armies[tick, lane, destination_row, destination_column])
                    swing[tick, lane, seat] = -min(moved, defender)
                    captured = moved > defender
                    land_delta[tick, lane, seat] = np.int8(captured)
                    enemy_general = generals[tick, lane, 1 - seat]
                    general_capture[tick, lane, seat] = np.uint8(
                        captured
                        and destination_row == int(enemy_general[0])
                        and destination_column == int(enemy_general[1])
                    )
                elif kind == 2:
                    if not (0 <= row < height and 0 <= column < width):
                        continue
                    structures = castles[tick, lane] & ownership[tick, lane, seat]
                    own_general = generals[tick, lane, seat]
                    structures = structures.copy()
                    structures[int(own_general[0]), int(own_general[1])] = True
                    structure_rows, structure_columns = np.nonzero(structures)
                    cost = 35
                    for sr, sc in zip(structure_rows, structure_columns, strict=True):
                        cost += max(0, 14 - 2 * (abs(row - int(sr)) + abs(column - int(sc))))
                    build_cost[tick, lane, seat] = np.int16(cost)
                    swing[tick, lane, seat] = -cost
    return {
        "cf_unilateral_army_swing": swing,
        "cf_unilateral_land_delta": land_delta,
        "cf_general_capture": general_capture,
        "cf_build_cost": build_cost,
    }


def process_raw_shard(
    raw_path: str,
    staging_directory: str,
    contract_sha256: str,
    sequence: int,
    raw_sha256: str,
) -> dict[str, Any]:
    """CPU worker entry point: validate, label, compress, and attest one pair."""

    # Keep child processes from starting large implicit BLAS thread pools.
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    arrays = CF.load_archive(raw_path, expected_sha256=raw_sha256)
    time_steps, lanes = _validate_raw(arrays, contract_sha256, sequence)
    pair_sha = CF.shard_pair_sha256(contract_sha256, sequence, raw_sha256)
    public: dict[str, np.ndarray] = {
        "wire_type": np.asarray(arrays["wire_type"], dtype=np.uint8),
        "wire_owner": np.asarray(arrays["wire_owner"], dtype=np.uint8),
        "wire_army": np.asarray(arrays["wire_army"], dtype=np.int32),
        "wire_turn": np.asarray(arrays["wire_turn"], dtype=np.uint16),
        "wire_my_land": np.asarray(arrays["wire_my_land"], dtype=np.uint16),
        "wire_my_army": np.asarray(arrays["wire_my_army"], dtype=np.int32),
        "wire_opp_land": np.asarray(arrays["wire_opp_land"], dtype=np.uint16),
        "wire_opp_army": np.asarray(arrays["wire_opp_army"], dtype=np.int32),
        "actions": np.asarray(arrays["actions"], dtype=np.int16),
        "behavior_policy_id": np.asarray(arrays["behavior_policy_id"], dtype=np.uint8),
        "behavior_log_probability": np.asarray(
            arrays["behavior_log_probability"], dtype=np.float32
        ),
        "behavior_value": np.asarray(arrays["behavior_value"], dtype=np.float32),
        "behavior_value_valid": np.asarray(
            arrays["behavior_value_valid"], dtype=np.uint8
        ),
        "episode_lane": np.asarray(arrays["episode_lane"], dtype=np.uint16),
        "episode_sequence": np.asarray(arrays["episode_sequence"], dtype=np.uint32),
        "episode_step": np.asarray(arrays["episode_step"], dtype=np.uint16),
        "pool_slot": np.asarray(arrays["pool_slot"], dtype=np.uint32),
        "build_eligible": np.asarray(arrays["build_eligible"], dtype=np.uint8),
        "legal_build_count": np.asarray(arrays["legal_build_count"], dtype=np.uint16),
        "terminated": np.asarray(arrays["terminated"], dtype=np.uint8),
        "truncated": np.asarray(arrays["truncated"], dtype=np.uint8),
        "winner": np.asarray(arrays["winner"], dtype=np.int8),
    }
    terminated = np.asarray(arrays["terminated"], dtype=bool)
    truncated = np.asarray(arrays["truncated"], dtype=bool)
    winners = np.asarray(arrays["winner"], dtype=np.int8)
    terminal_result = np.full((*winners.shape, 2), -2, dtype=np.int8)
    terminal_result[truncated] = 0
    for seat in range(2):
        terminal_result[..., seat] = np.where(
            terminated,
            np.where(winners == seat, np.int8(1), np.int8(-1)),
            terminal_result[..., seat],
        )
    public["terminal_result"] = terminal_result
    coverage = CF.coverage_from_public(public)
    common = {
        "axis_order": ["time", "lane", "seat"],
        "contract_sha256": contract_sha256,
        "format": CF.FORMAT,
        "history_abi_version": HISTORY.HISTORY_ABI_VERSION,
        "memory_abi_version": MEMORY.MEMORY_ABI_VERSION,
        "pair_sha256": pair_sha,
        "production_admissible": CF.PRODUCTION_ADMISSIBLE,
        "schema_profile": CF.SCHEMA_PROFILE,
        "shard_index": sequence,
        "time_steps": time_steps,
        "lanes": lanes,
        "version": CF.FORMAT_VERSION,
        "wire_abi_version": WIRE.WIRE_ABI_VERSION,
    }
    public["metadata_json"] = CF.metadata_array(
        {**common, "coverage": coverage.to_dict(), "kind": "public"}
    )

    state_ownership = np.asarray(arrays["state_ownership"], dtype=bool)
    successor_ownership = np.asarray(arrays["next_ownership"], dtype=bool)
    successor_army, successor_land = _totals(
        np.asarray(arrays["next_armies"], dtype=np.int32), successor_ownership
    )
    done = np.asarray(arrays["terminated"], dtype=bool) | np.asarray(
        arrays["truncated"], dtype=bool
    )
    terminal_indices = np.argwhere(done).astype(np.int32)
    terminal_selection = (terminal_indices[:, 0], terminal_indices[:, 1])
    if terminal_indices.size:
        terminal_armies = np.asarray(arrays["next_armies"])[terminal_selection]
        terminal_ownership = _ownership_code(successor_ownership[terminal_selection])
        terminal_castles = np.asarray(arrays["next_castles"])[terminal_selection]
    else:
        terminal_armies = np.zeros((0, 21, 21), dtype=np.int32)
        terminal_ownership = np.zeros((0, 21, 21), dtype=np.int8)
        terminal_castles = np.zeros((0, 21, 21), dtype=np.uint8)
    privileged: dict[str, np.ndarray] = {
        "metadata_json": CF.metadata_array(
            {
                **common,
                "counterfactual_semantics": "selected unilateral action minus pass before simultaneous resolution",
                "kind": "privileged",
            }
        ),
        "state_armies": np.asarray(arrays["state_armies"], dtype=np.int32),
        "state_ownership": _ownership_code(state_ownership),
        "state_castles": np.asarray(arrays["state_castles"], dtype=np.uint8),
        "state_time": np.asarray(arrays["state_time"], dtype=np.uint16),
        "state_winner": np.asarray(arrays["state_winner"], dtype=np.int8),
        "terminal_indices": terminal_indices,
        "terminal_armies": np.asarray(terminal_armies, dtype=np.int32),
        "terminal_ownership": np.asarray(terminal_ownership, dtype=np.int8),
        "terminal_castles": np.asarray(terminal_castles, dtype=np.uint8),
        "tail_armies": np.asarray(arrays["carry_state_armies"], dtype=np.int32),
        "tail_ownership": _ownership_code(np.asarray(arrays["carry_state_ownership"], dtype=bool)),
        "tail_castles": np.asarray(arrays["carry_state_castles"], dtype=np.uint8),
        "tail_time": np.asarray(arrays["carry_state_time"], dtype=np.uint16),
        "tail_winner": np.asarray(arrays["carry_state_winner"], dtype=np.int8),
        "priv_next_army": successor_army,
        "priv_next_land": successor_land,
        **_counterfactual_labels(arrays),
    }
    CF.validate_public_payload(public)
    CF.validate_privileged_payload(privileged)
    final_staging = Path(staging_directory)
    if final_staging.exists() or final_staging.is_symlink():
        raise CF.CollisionError(f"final staging directory already exists: {final_staging}")
    final_staging.parent.mkdir(parents=True, exist_ok=True)
    # Live work never shares the finalized staging namespace.  The coordinator
    # inventories only ``queue/staged/<sequence>`` and therefore cannot mistake
    # or delete a worker's directory while compression is in progress.
    working_root = final_staging.parent.parent / "working"
    working_root.mkdir(parents=True, exist_ok=True)
    staging = working_root / f"{final_staging.name}-{os.getpid()}"
    if staging.exists() or staging.is_symlink():
        raise CF.CollisionError(f"worker staging directory already exists: {staging}")
    staging.mkdir()
    public_path = staging / f"{PUBLIC_NAME(sequence)}"
    privileged_path = staging / f"{PRIVILEGED_NAME(sequence)}"
    if public_path.exists() or privileged_path.exists():
        raise CF.CollisionError(f"staged shard {sequence} already exists")
    public_attestation = CF.write_archive_atomic(public_path, public)
    privileged_attestation = CF.write_archive_atomic(privileged_path, privileged)
    descriptor = {
        "coverage": coverage.to_dict(),
        "index": sequence,
        "pair_sha256": pair_sha,
        "public": public_attestation,
        "privileged": privileged_attestation,
        "raw_sha256": raw_sha256,
    }
    CF.write_json_atomic(staging / "descriptor.json", descriptor, replace=False)
    os.replace(staging, final_staging)
    CF._fsync_directory(final_staging.parent)
    return descriptor


def PUBLIC_NAME(index: int) -> str:
    return f"{CF.PUBLIC_SHARD_PREFIX}{index:06d}{CF.ARCHIVE_SUFFIX}"


def PRIVILEGED_NAME(index: int) -> str:
    return f"{CF.PRIVILEGED_SHARD_PREFIX}{index:06d}{CF.ARCHIVE_SUFFIX}"


def RAW_NAME(index: int) -> str:
    return f"{RAW_PREFIX}{index:06d}{CF.ARCHIVE_SUFFIX}"


def PRODUCER_STATE_NAME(next_sequence: int) -> str:
    return f"{PRODUCER_STATE_PREFIX}{next_sequence:06d}{CF.ARCHIVE_SUFFIX}"


class CorpusRun:
    """Locked output root with strict collision and resume validation."""

    def __init__(self, root: Path, config: CorpusConfig, *, resume: bool):
        self.root = root
        self.config = config
        self.resume_requested = resume
        self.lock_handle = None
        self.board_pool: BoardPool | None = None
        self.progress: dict[str, Any] | None = None

    def __enter__(self) -> "CorpusRun":
        if self.resume_requested:
            if not self.root.is_dir() or self.root.is_symlink():
                raise CF.CollisionError("resume root must be an existing regular directory")
        else:
            if self.root.exists() or self.root.is_symlink():
                raise CF.CollisionError("new corpus root must not already exist")
            self.root.mkdir(parents=True)
        self.lock_handle = open(self.root / ".generation.lock", "a+b")
        fcntl.flock(self.lock_handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        if self.resume_requested:
            self._resume()
        else:
            self._create()
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        if self.lock_handle is not None:
            fcntl.flock(self.lock_handle.fileno(), fcntl.LOCK_UN)
            self.lock_handle.close()

    @property
    def next_shard(self) -> int:
        assert self.progress is not None
        return len(self.progress["shards"])

    @property
    def coverage(self) -> CF.Coverage:
        assert self.progress is not None
        return CF.Coverage.from_dict(self.progress["coverage"])

    def _allowed_root_members(self) -> set[str]:
        return {
            ".generation.lock", RUN_FILE, BOARDS_FILE, PROGRESS_FILE, MANIFEST_FILE,
            "boards-public.npz", "boards-privileged.npz", "public", "privileged",
            "queue", "producer",
        }

    def _guard_members(self) -> None:
        unknown = sorted(path.name for path in self.root.iterdir() if path.name not in self._allowed_root_members())
        if unknown:
            raise CF.CollisionError(f"unknown corpus-root members: {unknown}")

    def _create(self) -> None:
        for name in (
            "public", "privileged", "queue/raw", "queue/staged",
            "queue/working", "producer",
        ):
            (self.root / name).mkdir(parents=True)
        run = {
            "contract": self.config.contract(),
            "contract_sha256": self.config.contract_sha256,
            "format": CF.FORMAT,
            "version": CF.FORMAT_VERSION,
        }
        CF.write_json_atomic(self.root / RUN_FILE, run, replace=False)
        env, states, digests, candidates, dimensions = build_board_pool(self.config)
        board_attestation = _write_board_tables(
            self.root, self.config, states, digests, candidates, dimensions
        )
        run_binding_sha256 = CF.sha256_bytes(
            CF.canonical_json(
                {
                    "board_pair_sha256": board_attestation["pair_sha256"],
                    "board_public_payload_sha256": board_attestation["public"]["payload_sha256"],
                    "board_privileged_payload_sha256": board_attestation["privileged"]["payload_sha256"],
                    "contract_sha256": self.config.contract_sha256,
                }
            )
        )
        run = {
            **run,
            "board_attestation": board_attestation,
            "run_binding_sha256": run_binding_sha256,
        }
        CF.write_json_atomic(self.root / RUN_FILE, run)
        self.board_pool = BoardPool(
            env=env,
            states=states,
            digests=digests,
            candidate_indices=candidates,
            grid_dims=dimensions,
            public_attestation=board_attestation["public"],
            privileged_attestation=board_attestation["privileged"],
        )
        self.progress = {
            "complete": False,
            "contract_sha256": self.config.contract_sha256,
            "coverage": CF.Coverage().to_dict(),
            "format": CF.FORMAT,
            "run_binding_sha256": run_binding_sha256,
            "shards": [],
            "version": CF.FORMAT_VERSION,
        }
        CF.write_json_atomic(self.root / PROGRESS_FILE, self.progress, replace=False)
        self._guard_members()

    def _resume(self) -> None:
        self._guard_members()
        _clean_stale_working_directories(self.root)
        run = CF.load_json(self.root / RUN_FILE)
        if run.get("contract_sha256") != self.config.contract_sha256:
            raise CF.CollisionError("resume contract SHA-256 differs from requested config")
        if run.get("contract") != self.config.contract():
            raise CF.CollisionError("resume contract body differs from requested config")
        self.board_pool = _load_board_tables(self.root, self.config)
        board_attestation = run.get("board_attestation")
        if board_attestation != CF.load_json(self.root / BOARDS_FILE):
            raise CF.CorpusFormatError("run/board attestation mismatch")
        expected_binding = CF.sha256_bytes(
            CF.canonical_json(
                {
                    "board_pair_sha256": board_attestation["pair_sha256"],
                    "board_public_payload_sha256": board_attestation["public"]["payload_sha256"],
                    "board_privileged_payload_sha256": board_attestation["privileged"]["payload_sha256"],
                    "contract_sha256": self.config.contract_sha256,
                }
            )
        )
        if run.get("run_binding_sha256") != expected_binding:
            raise CF.CorpusFormatError("run binding SHA-256 mismatch")
        self.progress = CF.load_json(self.root / PROGRESS_FILE)
        if self.progress.get("contract_sha256") != self.config.contract_sha256:
            raise CF.CorpusFormatError("progress contract mismatch")
        if self.progress.get("run_binding_sha256") != expected_binding:
            raise CF.CorpusFormatError("progress run binding mismatch")
        self._validate_published()

    def _validate_published(self) -> None:
        assert self.progress is not None
        accumulated = CF.Coverage()
        for index, entry in enumerate(self.progress.get("shards", [])):
            if entry.get("index") != index:
                raise CF.CorpusFormatError("published shard indexes are not consecutive")
            public_path = self.root / "public" / PUBLIC_NAME(index)
            privileged_path = self.root / "privileged" / PRIVILEGED_NAME(index)
            public = CF.load_archive(public_path, expected_sha256=entry["public"]["sha256"])
            privileged = CF.load_archive(
                privileged_path, expected_sha256=entry["privileged"]["sha256"]
            )
            public_meta = CF.validate_public_payload(public)
            privileged_meta = CF.validate_privileged_payload(privileged)
            if public_meta["pair_sha256"] != privileged_meta["pair_sha256"]:
                raise CF.CorpusFormatError("published shard pair binding mismatch")
            coverage = CF.Coverage.from_dict(entry["coverage"])
            if public_meta["coverage"] != coverage.to_dict():
                raise CF.CorpusFormatError("published coverage mismatch")
            accumulated += coverage
        if accumulated.to_dict() != self.progress.get("coverage"):
            raise CF.CorpusFormatError("cumulative coverage ledger mismatch")

    def publish(self, sequence: int) -> dict[str, Any]:
        if sequence != self.next_shard:
            raise CF.CollisionError("shards must be published in exact consecutive order")
        staging = self.root / "queue/staged" / f"{sequence:06d}"
        descriptor = CF.load_json(staging / "descriptor.json")
        if descriptor.get("index") != sequence:
            raise CF.CorpusFormatError("staged descriptor index mismatch")
        staged_public = staging / PUBLIC_NAME(sequence)
        staged_privileged = staging / PRIVILEGED_NAME(sequence)
        final_public = self.root / "public" / PUBLIC_NAME(sequence)
        final_privileged = self.root / "privileged" / PRIVILEGED_NAME(sequence)
        # A crash between the two moves is recoverable: accept an already moved
        # member only when its exact staged attestation matches.
        for staged, final, attestation in (
            (staged_public, final_public, descriptor["public"]),
            (staged_privileged, final_privileged, descriptor["privileged"]),
        ):
            if final.exists():
                if CF.file_sha256(final) != attestation["sha256"]:
                    raise CF.CollisionError(f"final shard collision: {final}")
            else:
                if not staged.is_file() or CF.file_sha256(staged) != attestation["sha256"]:
                    raise CF.CorpusFormatError(f"staged shard is missing/corrupt: {staged}")
                os.replace(staged, final)
                CF._fsync_directory(final.parent)
        entry = {
            "coverage": descriptor["coverage"],
            "index": sequence,
            "pair_sha256": descriptor["pair_sha256"],
            "public": {**descriptor["public"], "path": f"public/{PUBLIC_NAME(sequence)}"},
            "privileged": {**descriptor["privileged"], "path": f"privileged/{PRIVILEGED_NAME(sequence)}"},
            "raw_sha256": descriptor["raw_sha256"],
        }
        assert self.progress is not None
        coverage = self.coverage + CF.Coverage.from_dict(entry["coverage"])
        self.progress = {
            **self.progress,
            "coverage": coverage.to_dict(),
            "shards": [*self.progress["shards"], entry],
        }
        CF.write_json_atomic(self.root / PROGRESS_FILE, self.progress)
        return entry

    def finalize(self, telemetry: Mapping[str, Any]) -> dict[str, Any]:
        assert self.progress is not None
        lane_metrics = RC.audit_public_shards(
            CF.load_archive(
                self.root / entry["public"]["path"],
                expected_sha256=entry["public"]["sha256"],
            )
            for entry in self.progress["shards"]
        )
        lane_coverage = {
            "gates": asdict(self.config.coverage_gates),
            "metrics": lane_metrics,
            "evaluation": RC.evaluate_coverage_gates(
                lane_metrics, self.config.coverage_gates
            ),
        }
        manifest = {
            "admission": {
                "production_admissible": CF.PRODUCTION_ADMISSIBLE,
                "public_missing_fields": list(CF.PUBLIC_PLAN_MISSING_FIELDS),
                "privileged_missing_fields": list(CF.PRIVILEGED_PLAN_MISSING_FIELDS),
                "schema_profile": CF.SCHEMA_PROFILE,
            },
            "boards": CF.load_json(self.root / BOARDS_FILE),
            "contract_sha256": self.config.contract_sha256,
            "content_root": CF.content_root(self.progress["shards"]),
            "coverage": self.progress["coverage"],
            "format": CF.FORMAT,
            "lane_coverage": lane_coverage,
            "shards": self.progress["shards"],
            "telemetry": dict(telemetry),
            "version": CF.FORMAT_VERSION,
        }
        manifest_sha = CF.write_json_atomic(
            self.root / MANIFEST_FILE, manifest, replace=not (self.root / MANIFEST_FILE).exists()
        )
        self.progress = {**self.progress, "complete": True, "manifest_sha256": manifest_sha}
        CF.write_json_atomic(self.root / PROGRESS_FILE, self.progress)
        return manifest


def _save_producer_state(root: Path, next_sequence: int, carry: CR.ProducerCarry, contract_sha256: str) -> Path:
    arrays = {
        "metadata_json": CF.metadata_array(
            {
                "contract_sha256": contract_sha256,
                "format": "lg45-producer-state",
                "next_sequence": next_sequence,
                "version": PRODUCER_STATE_VERSION,
            }
        ),
        **_game_state_arrays(carry.game_state, "carry_state_"),
        **_wire_arrays(carry.observations, "carry_wire_"),
        **_memory_arrays(carry.memories),
        **_script_state_arrays(carry.script_states),
        "carry_rng_keys": np.asarray(jax.device_get(carry.rng_keys)),
        "carry_lane_ids": np.asarray(jax.device_get(carry.lane_ids)),
        "carry_episode_sequences": np.asarray(jax.device_get(carry.episode_sequences)),
        "carry_episode_steps": np.asarray(jax.device_get(carry.episode_steps)),
        "carry_pool_slots": np.asarray(jax.device_get(carry.pool_slots)),
    }
    path = root / "producer" / PRODUCER_STATE_NAME(next_sequence)
    CF.write_archive_atomic(path, arrays, compress=False)
    return path


def _load_latest_producer_state(root: Path, contract_sha256: str) -> tuple[int, CR.ProducerCarry] | None:
    candidates = sorted((root / "producer").glob(f"{PRODUCER_STATE_PREFIX}*{CF.ARCHIVE_SUFFIX}"))
    if not candidates:
        return None
    path = candidates[-1]
    arrays = CF.load_archive(path)
    metadata = CF.decode_metadata(arrays["metadata_json"])
    _validate_producer_state_metadata(metadata, contract_sha256)
    next_sequence = metadata.get("next_sequence")
    if type(next_sequence) is not int or path.name != PRODUCER_STATE_NAME(next_sequence):
        raise CF.CorpusFormatError("producer state filename/sequence mismatch")
    return next_sequence, _carry_from_arrays(arrays)


def _validate_producer_state_metadata(
    metadata: Mapping[str, Any], contract_sha256: str
) -> None:
    if (
        metadata.get("format") != "lg45-producer-state"
        or metadata.get("version") != PRODUCER_STATE_VERSION
    ):
        raise CF.CorpusFormatError("producer state format/version mismatch")
    if metadata.get("contract_sha256") != contract_sha256:
        raise CF.CorpusFormatError("producer state contract mismatch")


def _raw_inventory(root: Path, contract_sha256: str) -> dict[int, tuple[Path, str]]:
    result = {}
    for path in sorted((root / "queue/raw").glob(f"{RAW_PREFIX}*{CF.ARCHIVE_SUFFIX}")):
        arrays = CF.load_archive(path)
        metadata = _raw_metadata(arrays)
        sequence = metadata.get("sequence")
        if type(sequence) is not int or path.name != RAW_NAME(sequence):
            raise CF.CollisionError(f"raw queue filename mismatch: {path}")
        if metadata.get("contract_sha256") != contract_sha256:
            raise CF.CollisionError(f"raw queue contract mismatch: {path}")
        result[sequence] = (path, CF.file_sha256(path))
    return result


def _recover_producer_from_raw(
    root: Path,
    contract_sha256: str,
    next_sequence: int,
    carry: CR.ProducerCarry,
    raw: Mapping[int, tuple[Path, str]],
) -> tuple[int, CR.ProducerCarry]:
    """Advance through consecutive authenticated raw tails after a crash."""

    sequence = next_sequence
    recovered = carry
    while sequence in raw:
        arrays = CF.load_archive(raw[sequence][0], expected_sha256=raw[sequence][1])
        _validate_raw(arrays, contract_sha256, sequence)
        recovered = _carry_from_arrays(arrays)
        sequence += 1
    if sequence != next_sequence:
        _save_producer_state(root, sequence, recovered, contract_sha256)
    return sequence, recovered


def _prune_producer_states(root: Path, *, keep: int = 2) -> None:
    if type(keep) is not int or keep <= 0:
        raise ValueError("producer-state retention must be positive")
    paths = sorted((root / "producer").glob(f"{PRODUCER_STATE_PREFIX}*{CF.ARCHIVE_SUFFIX}"))
    for path in paths[:-keep]:
        if path.is_symlink() or not path.is_file():
            raise CF.CollisionError(f"unexpected producer state member: {path}")
        path.unlink()
    CF._fsync_directory(root / "producer")


def _stage_inventory(root: Path) -> set[int]:
    staged = set()
    for directory in (root / "queue/staged").iterdir():
        if not directory.is_dir() or directory.is_symlink() or not directory.name.isdigit():
            raise CF.CollisionError(f"unexpected staging member: {directory}")
        descriptor = CF.load_json(directory / "descriptor.json")
        sequence = int(directory.name)
        if descriptor.get("index") != sequence:
            raise CF.CorpusFormatError("staging descriptor sequence mismatch")
        staged.add(sequence)
    return staged


def _clean_stale_working_directories(root: Path) -> None:
    """Remove known worker residues only while the run lock is held and idle."""

    working = root / "queue/working"
    working.mkdir(parents=True, exist_ok=True)
    for path in working.iterdir():
        prefix, separator, pid = path.name.rpartition("-")
        known = prefix.isdigit() and len(prefix) == 6 and separator and pid.isdigit()
        if not known or path.is_symlink() or not path.is_dir():
            raise CF.CollisionError(f"unexpected worker staging member: {path}")
        shutil.rmtree(path)
    CF._fsync_directory(working)


def generate_corpus(
    output_root: str | os.PathLike[str],
    config: CorpusConfig,
    *,
    resume: bool = False,
) -> dict[str, Any]:
    """Run or exactly resume the bounded producer/consumer pipeline."""

    root = Path(output_root).resolve()
    started = time.monotonic()
    producer_seconds = 0.0
    worker_wait_seconds = 0.0
    raw_bytes = 0
    with CorpusRun(root, config, resume=resume) as run:
        assert run.board_pool is not None
        if run.progress and run.progress.get("complete"):
            return CF.load_json(root / MANIFEST_FILE)
        producer = make_or_restore_producer(run, config)
        next_sequence, carry = producer
        if next_sequence < run.next_shard:
            raise CF.CorpusFormatError("producer continuation predates published shards")
        raw = _raw_inventory(root, config.contract_sha256)
        next_sequence, carry = _recover_producer_from_raw(
            root,
            config.contract_sha256,
            next_sequence,
            carry,
            raw,
        )
        _prune_producer_states(root)
        staged = _stage_inventory(root)
        required_pending = set(range(run.next_shard, next_sequence))
        if not required_pending.issubset(set(raw) | staged):
            missing = sorted(required_pending - (set(raw) | staged))
            raise CF.CorpusFormatError(f"producer continuation has missing queue shards: {missing}")

        routes = jnp.asarray(_routes(config))
        collect = CR.make_rollout_producer(run.board_pool.env, config.producer)
        produced_actor_turns = next_sequence * config.producer.actor_turns_per_chunk
        futures: dict[concurrent.futures.Future, int] = {}
        submitted: set[int] = set()
        completed: set[int] = set(staged)

        from training.lg45.corpus_worker import process_raw_shard_spawned

        with concurrent.futures.ProcessPoolExecutor(
            max_workers=config.topology.worker_processes,
            mp_context=multiprocessing.get_context("spawn"),
        ) as executor:
            while run.coverage.actor_turns < config.target_actor_turns:
                raw = _raw_inventory(root, config.contract_sha256)
                staged = _stage_inventory(root)
                completed |= staged
                for sequence, (path, digest) in raw.items():
                    if sequence < run.next_shard or sequence in completed or sequence in submitted:
                        continue
                    staging = root / "queue/staged" / f"{sequence:06d}"
                    future = executor.submit(
                        process_raw_shard_spawned,
                        str(path),
                        str(staging),
                        config.contract_sha256,
                        sequence,
                        digest,
                    )
                    futures[future] = sequence
                    submitted.add(sequence)

                outstanding = len([index for index in raw if index >= run.next_shard]) + len(
                    [index for index in staged if index >= run.next_shard]
                )
                while (
                    outstanding < config.topology.queue_depth
                    and produced_actor_turns < config.target_actor_turns
                ):
                    before = time.monotonic()
                    chunk = collect(carry, run.board_pool.states, routes)
                    jax.block_until_ready(chunk.steps.actions)
                    producer_seconds += time.monotonic() - before
                    arrays = _raw_chunk_arrays(
                        chunk,
                        contract_sha256=config.contract_sha256,
                        sequence=next_sequence,
                    )
                    raw_path = root / "queue/raw" / RAW_NAME(next_sequence)
                    attestation = CF.write_archive_atomic(raw_path, arrays, compress=False)
                    raw_bytes += int(attestation["bytes"])
                    carry = chunk.final_carry
                    next_sequence += 1
                    _save_producer_state(
                        root, next_sequence, carry, config.contract_sha256
                    )
                    _prune_producer_states(root)
                    produced_actor_turns += config.producer.actor_turns_per_chunk
                    raw[next_sequence - 1] = (raw_path, attestation["sha256"])
                    outstanding += 1
                    staging = root / "queue/staged" / f"{next_sequence - 1:06d}"
                    future = executor.submit(
                        process_raw_shard_spawned,
                        str(raw_path),
                        str(staging),
                        config.contract_sha256,
                        next_sequence - 1,
                        attestation["sha256"],
                    )
                    futures[future] = next_sequence - 1
                    submitted.add(next_sequence - 1)

                while run.next_shard in completed or (root / "queue/staged" / f"{run.next_shard:06d}" / "descriptor.json").is_file():
                    sequence = run.next_shard
                    run.publish(sequence)
                    completed.add(sequence)
                    raw_path = root / "queue/raw" / RAW_NAME(sequence)
                    if raw_path.exists():
                        raw_path.unlink()
                    staged_dir = root / "queue/staged" / f"{sequence:06d}"
                    if staged_dir.exists():
                        shutil.rmtree(staged_dir)
                    if run.coverage.actor_turns >= config.target_actor_turns:
                        break
                if run.coverage.actor_turns >= config.target_actor_turns:
                    break
                if not futures:
                    # A queue-depth-one pipeline normally reaches this boundary
                    # after publishing its sole completed shard.  The producer
                    # can refill the queue on the next loop iteration; only a
                    # producer that has already exhausted its bounded target is
                    # genuinely stuck.
                    if produced_actor_turns < config.target_actor_turns:
                        continue
                    raise RuntimeError("pipeline has no producer or consumer work")
                wait_started = time.monotonic()
                done, _ = concurrent.futures.wait(
                    tuple(futures), return_when=concurrent.futures.FIRST_COMPLETED
                )
                worker_wait_seconds += time.monotonic() - wait_started
                for future in done:
                    sequence = futures.pop(future)
                    future.result()
                    completed.add(sequence)

            for future in futures:
                future.cancel()

        elapsed = time.monotonic() - started
        telemetry = {
            "elapsed_seconds": elapsed,
            "producer_seconds": producer_seconds,
            "worker_wait_seconds": worker_wait_seconds,
            "raw_bytes_written": raw_bytes,
            "actor_turns_per_second": run.coverage.actor_turns / max(elapsed, 1e-9),
            "topology": asdict(config.topology),
            "queue_depth": config.topology.queue_depth,
            "device_platforms": [device.platform for device in jax.devices()],
        }
        return run.finalize(telemetry)


def make_or_restore_producer(run: CorpusRun, config: CorpusConfig) -> tuple[int, CR.ProducerCarry]:
    latest = _load_latest_producer_state(run.root, config.contract_sha256)
    if latest is not None:
        return latest
    if run.next_shard:
        raise CF.CorpusFormatError("published corpus is missing producer continuation")
    assert run.board_pool is not None
    carry = CR.initialize_from_pool(
        run.board_pool.states,
        jax.random.fold_in(jax.random.PRNGKey(config.seed), np.uint32(0x50524F44)),
        num_envs=config.producer.num_envs,
    )
    _save_producer_state(run.root, 0, carry, config.contract_sha256)
    return 0, carry
