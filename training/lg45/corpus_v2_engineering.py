"""Real-generator orchestration for a non-admissible LG-45 v2 artifact.

This runner deliberately targets the first honest integration milestone: exact
competition JAX rollouts are retained in the complete-episode spool, one or
more ready shards are materialized with full capture lookahead, and the absent
counterfactual oracle keeps recoverability explicitly invalid.  It cannot
claim production admission.  Every continuation is source- and pair-bound so
the same root may be authenticated as an exact no-op after completion.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import fcntl
import os
from pathlib import Path
import platform
import time
from typing import Any, Mapping, Sequence

import jax
import jax.numpy as jnp
import jaxlib
import numpy as np

from generals.core.env import GeneralsEnv
from training.lg45 import corpus_format as CF
from training.lg45 import corpus_pipeline as CP
from training.lg45 import corpus_rollout as CR
from training.lg45 import corpus_v2_admission as A
from training.lg45 import corpus_v2_carry as C
from training.lg45 import corpus_v2_labels as L
from training.lg45 import corpus_v2_materializer as M
from training.lg45 import corpus_v2_oracle as O
from training.lg45 import corpus_v2_publisher as P
from training.lg45 import corpus_v2_production_sampler as PS
from training.lg45 import corpus_v2_source as V2S
from training.lg45 import corpus_v2_spool as S
from training.lg45 import corpus_v2_strata as G


FORMAT = "lg45-v2-complete-episode-engineering-run"
VERSION = 1
RUN_FILE = "run.json"
PROGRESS_FILE = "progress.json"
MANIFEST_FILE = "engineering-manifest.json"
LOCK_FILE = ".engineering.lock"
SOURCE_DIRECTORY = "source"
OUTPUT_DIRECTORY = "output"
CARRY_DIRECTORY = "carry"
PRODUCER_DIRECTORY = "producer"
LARGE_CONFIRMATION = CP.LARGE_CONFIRMATION

if G.ROUTE_IDS != CR.SCRIPT_ROUTES:
    raise AssertionError("rollout route IDs differ from the frozen strata registry")

DEFAULT_ROUTE_PAIRS = (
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


class EngineeringRunError(RuntimeError):
    """The engineering artifact cannot proceed without losing provenance."""


@dataclass(frozen=True)
class EngineeringConfig:
    seed: int
    excluded_board_digests: tuple[str, ...]
    exclusion_sources: tuple[Mapping[str, Any], ...]
    split_manifest_paths: tuple[str, ...]
    split: str = "train"
    pool_size: int = 128
    num_envs: int = 128
    board_round_capacity: int = 1
    rollout_length: int = 32
    episode_horizon: int = 1200
    minimum_source_chunks: int = 0
    max_source_chunks: int = 40
    output_shards: int = 1
    route_pairs: tuple[tuple[str, str], ...] = DEFAULT_ROUTE_PAIRS
    requested_platform: str = "gpu"
    large_confirmation: str | None = None
    board_candidate_batch: int = 16

    def __post_init__(self) -> None:
        if type(self.seed) is not int or not 0 <= self.seed < 2**31:
            raise ValueError("seed must lie in 0..2^31-1")
        if self.split not in CF.SPLIT_NAMES:
            raise ValueError(f"split must be one of {CF.SPLIT_NAMES}")
        if not G.strata_for_split(self.split):
            raise ValueError("the reserved audit split is not a generation stratum")
        for name, value in (
            ("pool_size", self.pool_size),
            ("num_envs", self.num_envs),
            ("board_round_capacity", self.board_round_capacity),
            ("rollout_length", self.rollout_length),
            ("max_source_chunks", self.max_source_chunks),
            ("output_shards", self.output_shards),
            ("board_candidate_batch", self.board_candidate_batch),
        ):
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.pool_size < self.num_envs or self.pool_size % 16:
            raise ValueError("pool_size must be >= num_envs and divisible by 16")
        if self.num_envs % 2:
            raise ValueError("production-strata generation requires an even num_envs")
        required_boards = (self.num_envs // 2) * self.board_round_capacity
        if self.pool_size < required_boards:
            raise ValueError(
                "pool_size is too small for unique matched-group episode boards: "
                f"need at least {required_boards}"
            )
        if self.episode_horizon != 1200:
            raise ValueError("the complete-episode engineering run pins horizon 1200")
        if self.output_shards >= self.max_source_chunks:
            raise ValueError("complete lookahead requires source chunks beyond output shards")
        if type(self.minimum_source_chunks) is not int or self.minimum_source_chunks < 0:
            raise ValueError("minimum_source_chunks must be a nonnegative integer")
        if self.minimum_source_chunks > self.max_source_chunks:
            raise ValueError("minimum_source_chunks cannot exceed max_source_chunks")
        if not self.route_pairs:
            raise ValueError("route_pairs cannot be empty")
        if self.route_pairs != DEFAULT_ROUTE_PAIRS:
            raise ValueError(
                "custom route_pairs are disabled by the exact production-strata schedule"
            )
        for pair in self.route_pairs:
            if len(pair) != 2 or any(name not in CR.SCRIPT_ROUTES for name in pair):
                raise ValueError(f"unknown route pair {pair!r}")
        if self.requested_platform not in ("gpu", "cpu"):
            raise ValueError("requested_platform must be gpu or cpu")
        if not self.split_manifest_paths:
            raise ValueError("at least one held-out split manifest is required")
        for source in self.exclusion_sources:
            if set(source) != {"path", "sha256"}:
                raise ValueError("exclusion source fields mismatch")
        for digest in self.excluded_board_digests:
            if CF.SHA256_RE.fullmatch(digest) is None:
                raise ValueError("excluded board digest is not a SHA-256")
        possible = self.max_source_chunks * self.actor_turns_per_chunk
        if possible > 100_000 and self.large_confirmation != LARGE_CONFIRMATION:
            raise ValueError(
                "run can exceed 100,000 actor turns; pass the exact confirmation "
                f"{LARGE_CONFIRMATION!r}"
            )

    @property
    def producer(self) -> CR.ProducerSpec:
        return CR.ProducerSpec(
            num_envs=self.num_envs,
            rollout_length=self.rollout_length,
            episode_horizon=self.episode_horizon,
        )

    @property
    def actor_turns_per_chunk(self) -> int:
        return self.producer.actor_turns_per_chunk

    def board_config(self) -> CP.CorpusConfig:
        # The legacy config is reused only for its audited deterministic board
        # generator/table format.  Its worker topology never runs here.
        return CP.CorpusConfig(
            seed=self.seed,
            split=self.split,
            target_actor_turns=self.max_source_chunks * self.actor_turns_per_chunk,
            pool_size=self.pool_size,
            producer=self.producer,
            topology=CP.ResourceTopology(
                reserved_logical_cpus=0,
                worker_processes=1,
                queue_depth=1,
                producer_devices=1,
            ),
            route_pairs=self.route_pairs,
            excluded_board_digests=self.excluded_board_digests,
            exclusion_sources=self.exclusion_sources,
            large_confirmation=LARGE_CONFIRMATION,
            board_candidate_batch=self.board_candidate_batch,
            requested_platform=self.requested_platform,
        )

    def request_contract(self) -> dict[str, Any]:
        source = _source_binding()
        split_evidence = _split_evidence(self.split_manifest_paths)
        behavior = _behavior_registry()
        strata = _stratum_registry(self.route_pairs, self.num_envs)
        generation_schedule = _generation_schedule(
            self.split, self.num_envs, self.board_round_capacity
        )
        descriptor = {
            "behavior_registry": behavior,
            "behavior_registry_sha256": CF.sha256_bytes(CF.canonical_json(behavior)),
            "board_config": self.board_config().contract(),
            "board_config_sha256": self.board_config().contract_sha256,
            "board_exclusion_sha256": CF.board_digest_root(
                self.excluded_board_digests
            ),
            "configuration": {
                **asdict(self),
                "exclusion_sources": [dict(item) for item in self.exclusion_sources],
                "route_pairs": [list(item) for item in self.route_pairs],
            },
            "counterfactual_oracle": O.oracle_interface_manifest(),
            "format": FORMAT,
            "generation_schedule": generation_schedule,
            "generation_schedule_sha256": CF.sha256_bytes(
                CF.canonical_json(generation_schedule)
            ),
            "rules_sha256": _rules_sha256(),
            "source_binding": source,
            "source_binding_sha256": CF.sha256_bytes(CF.canonical_json(source)),
            "split_evidence": split_evidence,
            "stratum_registry": strata,
            "stratum_registry_sha256": G.registry_sha256(),
            "version": VERSION,
        }
        descriptor["request_sha256"] = CF.sha256_bytes(CF.canonical_json(descriptor))
        return descriptor


def _repository() -> Path:
    return Path(__file__).resolve().parents[2]


def _source_binding() -> dict[str, Any]:
    paths = (
        "scripts/lg45_generate_v2_engineering.py",
        "training/lg45/corpus_format.py",
        "training/lg45/corpus_pipeline.py",
        "training/lg45/corpus_rollout.py",
        "training/lg45/corpus_v2_admission.py",
        "training/lg45/corpus_v2_carry.py",
        "training/lg45/corpus_v2_engineering.py",
        "training/lg45/corpus_v2_labels.py",
        "training/lg45/corpus_v2_materializer.py",
        "training/lg45/corpus_v2_oracle.py",
        "training/lg45/corpus_v2_publisher.py",
        "training/lg45/corpus_v2_production_sampler.py",
        "training/lg45/corpus_v2_source.py",
        "training/lg45/corpus_v2_spool.py",
        "training/lg45/corpus_v2_strata.py",
        "generals/core/game.py",
        "generals/core/env.py",
        "generals/modifiers/build_castles.py",
        "generals/modifiers/deathtouch.py",
        "training/features.py",
        "training/memory.py",
        "training/wire.py",
        "training/lg45/history.py",
    )
    hashes: dict[str, str] = {}
    for relative in paths:
        path = _repository() / relative
        if not path.is_file() or path.is_symlink():
            raise EngineeringRunError(f"bound source is missing or unsafe: {path}")
        hashes[relative] = CF.file_sha256(path)
    return {
        "runtime": {
            "jax": jax.__version__,
            "jaxlib": jaxlib.__version__,
            "numpy": np.__version__,
            "python": platform.python_version(),
            "python_implementation": platform.python_implementation(),
        },
        "source_sha256": hashes,
    }


def _rule_signature() -> dict[str, Any]:
    env = GeneralsEnv(mode="competition", pool_size=16)
    names = (
        "mode", "min_grid_size", "max_grid_size", "pad_to", "truncation",
        "mountain_density_range", "num_castles_range", "min_generals_distance",
        "max_generals_distance", "castle_val_range", "perfect_info",
        "build_castles", "deathtouch_turn",
    )
    return {
        name: list(getattr(env, name)) if isinstance(getattr(env, name), tuple)
        else getattr(env, name)
        for name in names
    }


def _rules_sha256() -> str:
    return CF.sha256_bytes(CF.canonical_json(_rule_signature()))


def _behavior_registry() -> dict[str, Any]:
    return {
        "format": "lg45-engineering-behavior-registry",
        "routes": [
            {"id": route_id, "name": name}
            for name, route_id in sorted(CR.SCRIPT_ROUTES.items(), key=lambda item: item[1])
        ],
        "version": 1,
    }


def _stratum_registry(
    route_pairs: Sequence[tuple[str, str]], lanes: int
) -> dict[str, Any]:
    # Retain the historical signature for callers while refusing to derive a
    # production name from arbitrary route pairs.  The exact registry is
    # independent of lane count and post-hoc event inference.
    del route_pairs, lanes
    return G.registry_manifest()


def _generation_schedule(
    split: str, lanes: int, board_round_capacity: int
) -> dict[str, Any]:
    schedule = G.lane_schedule(
        split=split, lanes=lanes, route_ids=CR.SCRIPT_ROUTES
    )
    initial_slots = PS.initial_pool_slots(
        lanes=lanes,
        target_episode_sequences=tuple(range(board_round_capacity)),
    )
    return {
        "board_round_capacity": board_round_capacity,
        "board_slot_formula": "pair*board_round_capacity+episode_sequence",
        "focal_seat": list(schedule["focal_seats"]),
        "format": "lg45-production-strata-lane-schedule",
        "initial_pool_slot": initial_slots.tolist(),
        "matched_member": list(schedule["matched_members"]),
        "route_id": [list(item) for item in schedule["routes"]],
        "split": split,
        "stratum_id": list(schedule["stratum_ids"]),
        "version": 1,
    }


def _split_evidence(paths: Sequence[str]) -> dict[str, str]:
    sources = []
    by_split: dict[str, set[str]] = {name: set() for name in CF.SPLIT_NAMES}
    for raw in paths:
        path = Path(raw).resolve(strict=True)
        value = CF.load_json(path)
        sources.append({"path": str(path), "sha256": CF.file_sha256(path)})
        for record in value.get("records", []) if isinstance(value, dict) else ():
            if not isinstance(record, dict):
                continue
            split = record.get("split")
            digest = record.get("canonical_initial_board_sha256")
            if split in by_split and isinstance(digest, str) and CF.SHA256_RE.fullmatch(digest):
                by_split[split].add(digest)
    if not by_split["development"] or not by_split["final"]:
        raise EngineeringRunError(
            "split manifests must expose development and final canonical boards"
        )
    return {
        "development_split_sha256": CF.sha256_bytes(
            b"lg45-development-split-v1\0" + CF.canonical_json(sorted(by_split["development"]))
        ),
        "final_split_sha256": CF.sha256_bytes(
            b"lg45-final-split-v1\0" + CF.canonical_json(sorted(by_split["final"]))
        ),
        "split_manifest_sha256": CF.sha256_bytes(CF.canonical_json(sources)),
    }


def _component_contracts(
    request: Mapping[str, Any], board_attestation: Mapping[str, Any]
) -> dict[str, dict[str, Any]]:
    board_table_sha = board_attestation["privileged"]["payload_sha256"]
    publisher = P.build_run_contract(
        behavior_registry_sha256=request["behavior_registry_sha256"],
        board_exclusion_sha256=request["board_exclusion_sha256"],
        board_table_sha256=board_table_sha,
        counterfactual_oracle_id=A.ORACLE_ABSENT,
        rules_sha256=request["rules_sha256"],
        source_binding_sha256=request["source_binding_sha256"],
        stratum_registry_sha256=request["stratum_registry_sha256"],
    )
    config = request["configuration"]
    spool = S.build_spool_contract(
        chunk_steps=config["rollout_length"],
        lanes=config["num_envs"],
        max_episode_steps=config["episode_horizon"],
        producer_contract_sha256=request["request_sha256"],
        production_contract_sha256=publisher["contract_sha256"],
        generation_split=config["split"],
        stratum_registry_sha256=request["stratum_registry_sha256"],
    )
    carry = C.build_contract(
        lanes=config["num_envs"],
        height=21,
        width=21,
        publisher_contract_sha256=publisher["contract_sha256"],
        spool_contract_sha256=spool["contract_sha256"],
    )
    return {"carry": carry, "publisher": publisher, "spool": spool}


def _same_json_descriptor(left: Any, right: Any) -> bool:
    """Compare the serialized identity, not Python tuple/list containers."""

    return CF.canonical_json(left) == CF.canonical_json(right)


class EngineeringRun:
    """Top-level collision guard binding boards and all three durable stores."""

    def __init__(self, root: Path, config: EngineeringConfig, *, resume: bool):
        self.root = root
        self.config = config
        self.resume = resume
        self.lock_handle = None
        self.request = config.request_contract()
        self.run: dict[str, Any] | None = None
        self.progress: dict[str, Any] | None = None
        self.board_pool: CP.BoardPool | None = None

    def __enter__(self) -> "EngineeringRun":
        if self.resume:
            if not self.root.is_dir() or self.root.is_symlink():
                raise EngineeringRunError("resume root must be a regular directory")
        else:
            if self.root.exists() or self.root.is_symlink():
                raise EngineeringRunError("new engineering root must not exist")
            self.root.mkdir(parents=True)
        self.lock_handle = open(self.root / LOCK_FILE, "a+b")
        try:
            fcntl.flock(self.lock_handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            self._resume() if self.resume else self._create()
        except BaseException:
            if self.lock_handle is not None:
                try:
                    fcntl.flock(self.lock_handle.fileno(), fcntl.LOCK_UN)
                finally:
                    self.lock_handle.close()
                    self.lock_handle = None
            raise
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        if self.lock_handle is not None:
            fcntl.flock(self.lock_handle.fileno(), fcntl.LOCK_UN)
            self.lock_handle.close()
            self.lock_handle = None

    def _create(self) -> None:
        (self.root / PRODUCER_DIRECTORY).mkdir()
        board_config = self.config.board_config()
        env, states, digests, candidates, dimensions = CP.build_board_pool(board_config)
        board_attestation = CP._write_board_tables(
            self.root, board_config, states, digests, candidates, dimensions
        )
        components = _component_contracts(self.request, board_attestation)
        binding = CF.sha256_bytes(
            CF.canonical_json(
                {
                    "board_pair_sha256": board_attestation["pair_sha256"],
                    "board_public_payload_sha256": board_attestation["public"]["payload_sha256"],
                    "board_privileged_payload_sha256": board_attestation["privileged"]["payload_sha256"],
                    "carry_contract_sha256": components["carry"]["contract_sha256"],
                    "publisher_contract_sha256": components["publisher"]["contract_sha256"],
                    "request_sha256": self.request["request_sha256"],
                    "spool_contract_sha256": components["spool"]["contract_sha256"],
                }
            )
        )
        self.run = {
            "board_attestation": board_attestation,
            "component_contracts": components,
            "format": FORMAT,
            "request": self.request,
            "run_binding_sha256": binding,
            "version": VERSION,
        }
        with S.CompleteEpisodeSpool(
            self.root / SOURCE_DIRECTORY, components["spool"], resume=False
        ), P.ProductionPublisher(
            self.root / OUTPUT_DIRECTORY, components["publisher"], resume=False
        ), C.PublicCarryJournal(
            self.root / CARRY_DIRECTORY, components["carry"], resume=False
        ):
            pass
        CF.write_json_atomic(self.root / RUN_FILE, self.run, replace=False)
        self.progress = {
            "complete": False,
            "format": FORMAT,
            "manifest_sha256": None,
            "run_binding_sha256": binding,
            "version": VERSION,
        }
        CF.write_json_atomic(self.root / PROGRESS_FILE, self.progress, replace=False)
        self.board_pool = CP.BoardPool(
            env=env,
            states=states,
            digests=tuple(digests),
            candidate_indices=candidates,
            grid_dims=dimensions,
            public_attestation=board_attestation["public"],
            privileged_attestation=board_attestation["privileged"],
        )
        self._guard_root()

    def _resume(self) -> None:
        self._guard_root()
        run = CF.load_json(self.root / RUN_FILE)
        if not isinstance(run, dict) or set(run) != {
            "board_attestation", "component_contracts", "format", "request",
            "run_binding_sha256", "version",
        }:
            raise EngineeringRunError("engineering run descriptor fields mismatch")
        if (
            run["format"] != FORMAT
            or run["version"] != VERSION
            or not _same_json_descriptor(run["request"], self.request)
        ):
            raise EngineeringRunError("resume request differs from the persisted run")
        self.board_pool = CP._load_board_tables(self.root, self.config.board_config())
        board_attestation = CF.load_json(self.root / CP.BOARDS_FILE)
        if run["board_attestation"] != board_attestation:
            raise EngineeringRunError("run and board attestations differ")
        expected_components = _component_contracts(self.request, board_attestation)
        if run["component_contracts"] != expected_components:
            raise EngineeringRunError("persisted component contracts differ")
        expected_binding = CF.sha256_bytes(
            CF.canonical_json(
                {
                    "board_pair_sha256": board_attestation["pair_sha256"],
                    "board_public_payload_sha256": board_attestation["public"]["payload_sha256"],
                    "board_privileged_payload_sha256": board_attestation["privileged"]["payload_sha256"],
                    "carry_contract_sha256": expected_components["carry"]["contract_sha256"],
                    "publisher_contract_sha256": expected_components["publisher"]["contract_sha256"],
                    "request_sha256": self.request["request_sha256"],
                    "spool_contract_sha256": expected_components["spool"]["contract_sha256"],
                }
            )
        )
        if run["run_binding_sha256"] != expected_binding:
            raise EngineeringRunError("engineering run binding mismatch")
        progress = CF.load_json(self.root / PROGRESS_FILE)
        if not isinstance(progress, dict) or set(progress) != {
            "complete", "format", "manifest_sha256", "run_binding_sha256", "version"
        }:
            raise EngineeringRunError("engineering progress fields mismatch")
        if (
            type(progress["complete"]) is not bool
            or progress["format"] != FORMAT
            or progress["version"] != VERSION
            or progress["run_binding_sha256"] != expected_binding
            or (progress["manifest_sha256"] is not None and CF.SHA256_RE.fullmatch(progress["manifest_sha256"]) is None)
        ):
            raise EngineeringRunError("engineering progress identity mismatch")
        if progress["complete"]:
            manifest_path = self.root / MANIFEST_FILE
            if not manifest_path.is_file() or manifest_path.is_symlink():
                raise EngineeringRunError("completed run lacks its engineering manifest")
            if CF.file_sha256(manifest_path) != progress["manifest_sha256"]:
                raise EngineeringRunError("engineering manifest hash mismatch")
        self.run = run
        self.progress = progress

    def _guard_root(self) -> None:
        allowed = {
            LOCK_FILE, RUN_FILE, PROGRESS_FILE, MANIFEST_FILE, CP.BOARDS_FILE,
            "boards-public.npz", "boards-privileged.npz", SOURCE_DIRECTORY,
            OUTPUT_DIRECTORY, CARRY_DIRECTORY, PRODUCER_DIRECTORY,
        }
        unknown = sorted(path.name for path in self.root.iterdir() if path.name not in allowed)
        if unknown:
            raise EngineeringRunError(f"unknown engineering-root members: {unknown}")

    def mark_complete(self, manifest: Mapping[str, Any]) -> dict[str, Any]:
        if self.progress is None or self.run is None:
            raise EngineeringRunError("engineering run is not open")
        value = dict(manifest)
        path = self.root / MANIFEST_FILE
        if path.exists():
            persisted = CF.load_json(path)
            if not isinstance(persisted, dict) or set(persisted) != set(value):
                raise EngineeringRunError("existing engineering manifest fields differ")
            deterministic = {name for name in value if name != "telemetry"}
            if any(persisted[name] != value[name] for name in deterministic):
                raise EngineeringRunError("existing engineering manifest differs")
            telemetry = persisted.get("telemetry")
            if not isinstance(telemetry, dict) or set(telemetry) != set(value["telemetry"]):
                raise EngineeringRunError("existing engineering telemetry fields differ")
            for name in (
                "actor_turns_per_second", "elapsed_seconds", "materializer_seconds",
                "output_bytes", "producer_seconds", "published_actor_turns",
            ):
                if not isinstance(telemetry[name], (int, float)) or telemetry[name] < 0:
                    raise EngineeringRunError("existing engineering telemetry is invalid")
            if not isinstance(telemetry["device_platforms"], list):
                raise EngineeringRunError("existing device telemetry is invalid")
            # The manifest write is intentionally the first half of the final
            # commit.  If progress was not written before a crash, retain its
            # original measured telemetry after authenticating all core fields.
            value = persisted
            digest = CF.file_sha256(path)
        else:
            digest = CF.write_json_atomic(path, value, replace=False)
        self.progress = {
            **self.progress,
            "complete": True,
            "manifest_sha256": digest,
        }
        CF.write_json_atomic(self.root / PROGRESS_FILE, self.progress)
        return value


def _producer_state_inventory(
    root: Path, contract_sha256: str, *, max_states: int
) -> None:
    directory = root / PRODUCER_DIRECTORY
    if not directory.is_dir() or directory.is_symlink():
        raise EngineeringRunError("producer-state directory is unsafe")
    paths = sorted(directory.iterdir())
    if not all(path.is_file() and not path.is_symlink() for path in paths):
        raise EngineeringRunError("producer-state inventory contains an unsafe member")
    parsed = []
    for path in paths:
        if not path.name.startswith(CP.PRODUCER_STATE_PREFIX) or not path.name.endswith(CF.ARCHIVE_SUFFIX):
            raise EngineeringRunError(f"unknown producer-state member: {path}")
        packed = CF.load_archive(path)
        metadata = CF.decode_metadata(packed["metadata_json"])
        CP._validate_producer_state_metadata(metadata, contract_sha256)
        sequence = metadata.get("next_sequence")
        if type(sequence) is not int or path.name != CP.PRODUCER_STATE_NAME(sequence):
            raise EngineeringRunError("producer-state filename/metadata mismatch")
        parsed.append(sequence)
    if (
        parsed != sorted(set(parsed))
        or len(parsed) > max_states
        or (len(parsed) > 1 and parsed != list(range(parsed[0], parsed[-1] + 1)))
    ):
        raise EngineeringRunError("producer states are duplicated or exceed retention")


def _make_or_restore_producer(
    run: EngineeringRun, spool: S.CompleteEpisodeSpool
) -> tuple[int, CR.ProducerCarry]:
    assert run.board_pool is not None
    contract_sha = run.request["request_sha256"]
    # Three states are a legal crash residue when the new continuation was
    # fsync'd immediately before rotation of the oldest verified state.
    _producer_state_inventory(run.root, contract_sha, max_states=3)
    latest = CP._load_latest_producer_state(run.root, contract_sha)
    if latest is None:
        if spool.next_sequence:
            raise EngineeringRunError("raw spool exists without producer continuation")
        carry = CR.initialize_from_pool(
            run.board_pool.states,
            jax.random.fold_in(jax.random.PRNGKey(run.config.seed), np.uint32(0x5632454E)),
            num_envs=run.config.num_envs,
            initial_pool_slots=np.asarray(
                run.request["generation_schedule"]["initial_pool_slot"],
                dtype=np.int32,
            ),
        )
        CP._save_producer_state(run.root, 0, carry, contract_sha)
        return 0, carry
    next_sequence, carry = latest
    if next_sequence > spool.next_sequence:
        raise EngineeringRunError("producer continuation exceeds the raw spool")
    while next_sequence < spool.next_sequence:
        carry = CP._carry_from_arrays(spool.load_chunk(next_sequence))
        next_sequence += 1
    if next_sequence != latest[0]:
        CP._save_producer_state(run.root, next_sequence, carry, contract_sha)
    CP._prune_producer_states(run.root)
    _producer_state_inventory(run.root, contract_sha, max_states=2)
    return next_sequence, carry


def _board_truth(run: EngineeringRun) -> M.BoardTruthTable:
    assert run.run is not None
    privileged = CF.load_archive(
        run.root / "boards-privileged.npz",
        expected_sha256=run.run["board_attestation"]["privileged"]["sha256"],
    )
    return M.BoardTruthTable(
        mountains=np.asarray(privileged["state_mountains"], dtype=bool),
        general_positions=np.asarray(privileged["state_general_positions"], dtype=np.int16),
        grid_dims=np.asarray(privileged["state_grid_dims"], dtype=np.int16),
        table_sha256=run.run["board_attestation"]["privileged"]["payload_sha256"],
    )


def _engineering_evidence(
    run: EngineeringRun,
    publisher: P.ProductionPublisher,
) -> dict[str, Any]:
    assert run.run is not None and run.board_pool is not None and publisher.progress is not None
    ledger_names = publisher.progress["shards"][0]["ledger"]
    ledger = {
        name: sum(entry["ledger"][name] for entry in publisher.progress["shards"])
        for name in ledger_names
    }
    split = run.request["split_evidence"]
    overlap = len(set(run.board_pool.digests) & set(run.config.excluded_board_digests))
    actual_strata: dict[str, int] = {name: 0 for name in A.REQUIRED_STRATA}
    strata_ledger = {
        "engineering_generation_registry_sha256": run.request["stratum_registry_sha256"],
        "production_required_strata": actual_strata,
    }
    unfinished = 0 if publisher.tail is None else int(
        np.count_nonzero(~np.asarray(publisher.tail.boundary, dtype=bool))
    )
    contract = run.run["component_contracts"]["publisher"]
    return {
        "actor_turns": ledger["actor_turns"],
        "behavior_registry_sha256": contract["behavior_registry_sha256"],
        "board_exclusion_sha256": contract["board_exclusion_sha256"],
        "board_overlap_count": overlap,
        "board_payloads_authenticated": True,
        "board_table_sha256": contract["board_table_sha256"],
        "build_eligible": ledger["build_eligible"],
        "builds": ledger["builds"],
        "capture_invalid_count": ledger["capture_invalid_count"],
        "complete_episodes": ledger["complete_episodes"],
        "contract_sha256": contract["contract_sha256"],
        "counterfactual_oracle_id": A.ORACLE_ABSENT,
        "development_split_sha256": split["development_split_sha256"],
        "final_split_sha256": split["final_split_sha256"],
        "label_schema_sha256": contract["label_schema_sha256"],
        "pair_count": publisher.next_sequence,
        "pairs_authenticated": True,
        "recoverability_invalid_count": ledger["recoverability_invalid_count"],
        "rules_sha256": contract["rules_sha256"],
        "source_binding_sha256": contract["source_binding_sha256"],
        "split_manifest_sha256": split["split_manifest_sha256"],
        "strata_counts": actual_strata,
        "strata_ledger_sha256": CF.sha256_bytes(CF.canonical_json(strata_ledger)),
        "stratum_registry_sha256": contract["stratum_registry_sha256"],
        "unfinished_lane_count": unfinished,
    }


def _directory_bytes(path: Path) -> int:
    return sum(
        item.stat().st_size
        for item in path.rglob("*")
        if item.is_file() and not item.is_symlink()
    )


def _coverage(root: Path, publisher: P.ProductionPublisher) -> dict[str, Any]:
    assert publisher.progress is not None
    public_counts = {name: 0 for name in L.PUBLIC_LABEL_DTYPES}
    capture_positive = {str(horizon): 0 for horizon in L.CAPTURE_HORIZONS}
    capture_valid = {str(horizon): 0 for horizon in L.CAPTURE_HORIZONS}
    terminated = truncated = 0
    for entry in publisher.progress["shards"]:
        public = CF.load_archive(root / OUTPUT_DIRECTORY / entry["public"]["path"], expected_sha256=entry["public"]["sha256"])
        privileged = CF.load_archive(root / OUTPUT_DIRECTORY / entry["privileged"]["path"], expected_sha256=entry["privileged"]["sha256"])
        for name in public_counts:
            public_counts[name] += int(np.count_nonzero(public[name]))
        for horizon in L.CAPTURE_HORIZONS:
            capture_positive[str(horizon)] += int(np.count_nonzero(privileged[f"capture_within_{horizon}"]))
            capture_valid[str(horizon)] += int(np.count_nonzero(privileged[f"capture_within_{horizon}_valid"]))
        terminated += int(np.count_nonzero(public["terminated"]))
        truncated += int(np.count_nonzero(public["truncated"]))
    return {
        "capture_positive": capture_positive,
        "capture_valid": capture_valid,
        "public_tag_nonzero": public_counts,
        "terminated": terminated,
        "truncated": truncated,
    }


def generate(
    output_root: str | os.PathLike[str],
    config: EngineeringConfig,
    *,
    resume: bool = False,
) -> dict[str, Any]:
    """Generate, resume, or authenticate the complete-window engineering run."""

    root = Path(output_root).resolve()
    started = time.monotonic()
    producer_seconds = 0.0
    materializer_seconds = 0.0
    with EngineeringRun(root, config, resume=resume) as run:
        assert run.run is not None and run.progress is not None and run.board_pool is not None
        components = run.run["component_contracts"]
        with S.CompleteEpisodeSpool(
            root / SOURCE_DIRECTORY, components["spool"], resume=True
        ) as spool, P.ProductionPublisher(
            root / OUTPUT_DIRECTORY, components["publisher"], resume=True
        ) as publisher, C.PublicCarryJournal(
            root / CARRY_DIRECTORY, components["carry"], resume=True
        ) as carry_journal:
            if carry_journal.next_sequence > publisher.next_sequence:
                raise EngineeringRunError("public carry journal exceeds publication")
            if publisher.next_sequence > spool.ready_through + 1:
                raise EngineeringRunError("published output exceeds the ready source watermark")

            if not run.progress["complete"]:
                next_sequence, producer_carry = _make_or_restore_producer(run, spool)
                schedule = run.request["generation_schedule"]
                routes = np.asarray(schedule["route_id"], dtype=np.int32)
                CR.validate_routes(routes, config.num_envs)
                lane_strata = np.asarray(schedule["stratum_id"], dtype=np.uint16)
                strata = np.broadcast_to(
                    lane_strata[:, None], (config.num_envs, 2)
                ).copy()
                matched_members = np.asarray(
                    schedule["matched_member"], dtype=np.uint8
                )
                focal_seats = np.asarray(schedule["focal_seat"], dtype=np.uint8)
                provenance = np.full(
                    (config.num_envs,), G.PROVENANCE_GENERATED, dtype=np.uint8
                )
                collect = CR.make_rollout_producer(run.board_pool.env, config.producer)
                while (
                    spool.ready_through < config.output_shards - 1
                    or next_sequence < config.minimum_source_chunks
                ):
                    if next_sequence >= config.max_source_chunks:
                        raise EngineeringRunError(
                            "source chunk ceiling reached before complete-episode watermark"
                        )
                    before = time.monotonic()
                    chunk = collect(producer_carry, run.board_pool.states, jnp.asarray(routes))
                    jax.block_until_ready(chunk.steps.actions)
                    producer_seconds += time.monotonic() - before
                    raw = CP._raw_chunk_arrays(
                        chunk,
                        contract_sha256=run.request["request_sha256"],
                        sequence=next_sequence,
                    )
                    adapted = V2S.adapt_rollout_raw(
                        raw,
                        behavior_route_id=routes,
                        generation_stratum_id=strata,
                        generation_matched_group_id=G.matched_group_ids(
                            raw["episode_sequence"], lanes=config.num_envs
                        ),
                        generation_matched_member=matched_members,
                        generation_focal_seat=focal_seats,
                        generation_provenance_id=provenance,
                        generation_split=config.split,
                    )
                    spool.append_chunk(next_sequence, adapted)
                    producer_carry = chunk.final_carry
                    next_sequence += 1
                    CP._save_producer_state(
                        root, next_sequence, producer_carry, run.request["request_sha256"]
                    )
                    CP._prune_producer_states(root)

                board = _board_truth(run)
                oracle = O.AbsentCounterfactualOracle()
                while carry_journal.next_sequence < publisher.next_sequence:
                    sequence = carry_journal.next_sequence
                    before = time.monotonic()
                    materialized = M.materialize_ready_chunk(
                        spool, sequence,
                        board_table=board,
                        publisher_contract=components["publisher"],
                        public_carry=carry_journal.latest(),
                        oracle=oracle,
                    )
                    materializer_seconds += time.monotonic() - before
                    entry = publisher.progress["shards"][sequence]
                    if CF.decode_metadata(materialized.public["metadata_json"])["pair_sha256"] != entry["pair_sha256"]:
                        raise EngineeringRunError("recomputed public carry pair differs from publication")
                    carry_journal.append(
                        sequence,
                        pair_sha256=entry["pair_sha256"],
                        carry=materialized.next_public_carry,
                    )

                while publisher.next_sequence < config.output_shards:
                    sequence = publisher.next_sequence
                    before = time.monotonic()
                    materialized = M.materialize_ready_chunk(
                        spool, sequence,
                        board_table=board,
                        publisher_contract=components["publisher"],
                        public_carry=carry_journal.latest(),
                        oracle=oracle,
                    )
                    materializer_seconds += time.monotonic() - before
                    staging = root / OUTPUT_DIRECTORY / P.STAGED_DIRECTORY / f"{sequence:06d}"
                    if not staging.exists():
                        publisher.stage_pair(
                            sequence,
                            materialized.public,
                            materialized.privileged,
                            complete_labels=False,
                        )
                    entry = publisher.publish_next()
                    expected_pair = CF.decode_metadata(materialized.public["metadata_json"])["pair_sha256"]
                    if entry["pair_sha256"] != expected_pair:
                        raise EngineeringRunError("published pair differs from materialization")
                    carry_journal.append(
                        sequence,
                        pair_sha256=entry["pair_sha256"],
                        carry=materialized.next_public_carry,
                    )

                if carry_journal.next_sequence != publisher.next_sequence:
                    raise EngineeringRunError("publication and public carry are not synchronized")
                evidence = _engineering_evidence(run, publisher)
                publisher_manifest = publisher.finalize(evidence)
                elapsed = time.monotonic() - started
                raw_actor_turns = spool.next_sequence * config.actor_turns_per_chunk
                published_actor_turns = evidence["actor_turns"]
                source_bytes = _directory_bytes(root / SOURCE_DIRECTORY)
                output_bytes = _directory_bytes(root / OUTPUT_DIRECTORY)
                manifest = {
                    "admission": publisher_manifest["admission"],
                    "component_contracts": components,
                    "coverage": _coverage(root, publisher),
                    "format": FORMAT,
                    "publisher_content_root": publisher_manifest["content_root"],
                    "request_sha256": run.request["request_sha256"],
                    "run_binding_sha256": run.run["run_binding_sha256"],
                    "source": {
                        "actor_turns": raw_actor_turns,
                        "bytes": source_bytes,
                        "bytes_per_actor_turn": source_bytes / max(raw_actor_turns, 1),
                        "chunks": spool.next_sequence,
                        "complete_episodes": spool.progress["complete_episodes"],
                        "preserved_for_replay": True,
                        "ready_through": spool.ready_through,
                    },
                    "telemetry": {
                        "actor_turns_per_second": raw_actor_turns / max(elapsed, 1e-9),
                        "device_platforms": [device.platform for device in jax.devices()],
                        "elapsed_seconds": elapsed,
                        "materializer_seconds": materializer_seconds,
                        "output_bytes": output_bytes,
                        "producer_seconds": producer_seconds,
                        "published_actor_turns": published_actor_turns,
                    },
                    "version": VERSION,
                }
                return run.mark_complete(manifest)

            # Exact no-op: component constructors already reauthenticated all
            # source, pair, chronology, and carry bytes under the bound source.
            if not publisher.progress["complete"] or carry_journal.next_sequence != publisher.next_sequence:
                raise EngineeringRunError("completed top-level run has incomplete components")
            manifest = CF.load_json(root / MANIFEST_FILE)
            publisher_manifest = CF.load_json(root / OUTPUT_DIRECTORY / P.MANIFEST_FILE)
            if (
                manifest.get("run_binding_sha256") != run.run["run_binding_sha256"]
                or manifest.get("request_sha256") != run.request["request_sha256"]
                or manifest.get("publisher_content_root") != publisher_manifest["content_root"]
                or manifest.get("admission") != publisher_manifest["admission"]
            ):
                raise EngineeringRunError("engineering manifest differs from authenticated components")
            return manifest
