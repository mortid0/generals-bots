"""One bounded real-policy rehearsal for the frozen production-v1 schedule.

This module deliberately cannot generate corpus output.  It selects four
atomic groups from every frozen natural matchup row, materializes one unique
train-split 18x19 competition board per group, and exercises both seat-swapped
members with the authenticated retained policies.  LG45 parent calls use the
sealed homogeneous B16 GPU contract; native and scripted policies see public
``WireFrame`` values only.

The real production board contract spans every ordered dimension in 18..21.
The sealed B16 result covers only 18x19, so even a completely green rehearsal
is an unconditional NO-GO for the 5M tranche.  This limitation is part of the
hashed manifest and report, not a comment-only caveat.
"""

from __future__ import annotations

import copy
import gc
import hashlib
import json
import math
import os
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path
import resource
import shutil
import subprocess
import tempfile
import threading
import time
from typing import Any, Callable, Mapping, Sequence

import jax
import jax.numpy as jnp
import jax.random as jrandom
import numpy as np

from competition.action_trace import action_trace_sha256, joint_action_sha256
from competition.fixed_boards import generate_fixed_board
from competition.subprocess_evaluation import action_is_legal, transition
from generals.core import game
from generals.core.game import GameState
from generals.modifiers import build_castles as BC
from training import features as F
from training import memory as M
from training import policy as Policy
from training import wire as W
from training.lg45 import corpus_format as CF
from training.lg45 import corpus_pipeline as CP
from training.lg45 import corpus_rollout as CR
from training.lg45 import corpus_v2_production_sampler as P
from training.lg45 import corpus_v2_runtime as R
from training.lg45 import frozen_policy_adapters as A
from training.lg45 import parent_rollout_benchmark as B
from training.lg45 import production_rollout_orchestrator as O


FORMAT = "lg45-production-v1-real-policy-rehearsal"
VERSION = 1
REPORT_FORMAT = "lg45-production-v1-real-policy-rehearsal-report"
REPORT_VERSION = 1
CURSOR_FORMAT = "lg45-production-v1-rehearsal-cursor"
PROGRESS_FORMAT = "lg45-production-v1-rehearsal-pass-progress"
GRID_DIMS = (18, 19)
PRODUCTION_GRID_DIMS = tuple(
    (height, width)
    for height in range(18, 22)
    for width in range(18, 22)
)
GROUPS_PER_MATCHUP = 4
MATCHUP_ROWS = len(P.NATURAL_MATCHUPS)
GROUP_COUNT = GROUPS_PER_MATCHUP * MATCHUP_ROWS
GAME_LANES = GROUP_COUNT * 2
LOGICAL_ACTOR_SESSIONS = GAME_LANES * 2
MAX_REHEARSAL_LANES = P.MAX_REHEARSAL_LANES
PARENT_BATCH_SIZE = 16
DEFAULT_MAX_TURNS = 120
MIN_FREE_DISK_BYTES = 5 << 30
DEFAULT_CPU_WORKERS = 24
MAX_CPU_WORKERS = 24
CPU_WORKER_CHOICES = (1, 8, 24)
DEFAULT_MAX_INFLIGHT_WAVES = 3
MAX_INFLIGHT_WAVES = 3
MIN_HOST_MEM_AVAILABLE_BYTES = 16 << 30
MAX_PROCESS_TREE_FOOTPRINT_BYTES = 45 << 30
MAX_PROCESS_TREE_SWAP_BYTES = 7 << 30

COMPARISON_PATH = "artifacts/lg45_parent_rollout_benchmark_gpu_compare_v2_20260814.json"
COMPARISON_FILE_SHA256 = (
    "b26521f02dc0a9f4fe9093875e53efb38a1aae3cff92681a2896f0ea999aab72"
)
COMPARISON_SHA256 = (
    "75d9107ae4096fdd1c77276d41c24f64d0723f789faf4c7513b8bd672a9b62fa"
)
B16_REPORT_PATH = "artifacts/lg45_parent_rollout_benchmark_gpu_b16_v2_20260814.json"
B16_REPORT_FILE_SHA256 = (
    "6a7723beefa2396bdf96f05f932d3fdc45c7778a99a4bc57a907a56ba54e42ff"
)
B16_REPORT_SHA256 = (
    "d73fe944a49631f137e96379a231ba68bc7db45b6d64fd641923eaba8c26375d"
)
B16_CONTRACT_SHA256 = (
    "99a0b75bb3c9a9c840fa2e44279f107816ae99b93e561f1b2467ff4cc4aa9094"
)
B16_SOURCE_SHA256 = (
    "94a82060589a04ae0109aa05ab967325f03249e3a41afa7a7d302a9d9ee5c1a8"
)
B16_FIXTURE_SHA256 = (
    "daa534d0de860eec3fa5058f85e2b2efcb430e64d538f5bf57f639a0d71ce116"
)
PRODUCTION_MANIFEST_SHA256 = (
    "9f813ed0d42dc52b8ce0794e1f05e2c66d98a14e2fc3df10030d0a81ac4f0cec"
)
EXPECTED_SOURCE_FILES = {
    "training/features.py": (
        "b3d26873ab2ad104394ad0d7448cc7bb6b91a009dfe1d41e869f16e05bcffa4f"
    ),
    "training/memory.py": (
        "ebf1f844b9ec940d57758adc4f9197acc39a26927440657d35210ba7492a3c41"
    ),
    "training/policy.py": (
        "ab9320d7aee2139c8f14ea73f3f1e4da60c50bc59ea47410b3d973277782268f"
    ),
    "training/wire.py": (
        "f162a03451a0a07d474e9a523df10aef7094ba496f597b6690306f75f3aa94d1"
    ),
    "training/lg45/corpus_rollout.py": (
        "146f64eee711b8a30a7e6e234a3564c51953cba025422f844f14ef4c7bd9aa6b"
    ),
    "training/lg45/frozen_policy_adapters.py": (
        "d2ea256f08f46d2ebbe2fb29c6a050268f6f4e05bb34b9aa9b40c073012cc6cd"
    ),
    "training/lg45/parent_rollout_benchmark.py": (
        "8ad8b4307541a41c8bf74d53b63108d3535ecb1f369af39c55576404f3e95b66"
    ),
    "training/lg45/production_rollout_orchestrator.py": (
        "278b24a910c54838e126b48eba59b59eb1f838570a1d90ceb0d70a3bf6ae34f9"
    ),
}


class ProductionRehearsalError(RuntimeError):
    """A frozen identity, schedule, public action, or replay failed closed."""


@dataclass(frozen=True)
class LaneAdvance:
    """One side-effect-free authoritative lane result."""

    actions: tuple[tuple[int, int, int, int, int], ...]
    build_counts: tuple[tuple[bool, int], ...]
    lane_index: int
    next_state: GameState


class HostTaskTracker:
    """Account for every task submitted to the one bounded host executor."""

    def __init__(self, max_workers: int):
        if max_workers not in CPU_WORKER_CHOICES or type(max_workers) is not int:
            raise ValueError(f"max_workers must be one of {CPU_WORKER_CHOICES}")
        self.max_workers = max_workers
        self._lock = threading.Lock()
        self._active = 0
        self._maximum_active = 0
        self._outstanding = 0
        self._maximum_outstanding = 0
        self._submitted = 0

    def submit(
        self,
        executor: ThreadPoolExecutor,
        function: Callable[..., Any],
        /,
        *args: Any,
        **kwargs: Any,
    ) -> Future[Any]:
        with self._lock:
            self._outstanding += 1
            self._submitted += 1
            self._maximum_outstanding = max(
                self._maximum_outstanding, self._outstanding
            )

        def invoke() -> Any:
            with self._lock:
                self._active += 1
                self._maximum_active = max(self._maximum_active, self._active)
                if self._active > self.max_workers:
                    self._active -= 1
                    self._outstanding -= 1
                    raise ProductionRehearsalError("host task ceiling was exceeded")
            try:
                return function(*args, **kwargs)
            finally:
                with self._lock:
                    self._active -= 1
                    self._outstanding -= 1

        try:
            return executor.submit(invoke)
        except BaseException:
            with self._lock:
                self._outstanding -= 1
            raise

    def telemetry(self) -> dict[str, int]:
        with self._lock:
            return {
                "active_tasks": self._active,
                "max_workers": self.max_workers,
                "maximum_active_tasks": self._maximum_active,
                "maximum_outstanding_tasks": self._maximum_outstanding,
                "outstanding_tasks": self._outstanding,
                "submitted_tasks": self._submitted,
            }


def canonical_json(value: Any) -> bytes:
    return json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("ascii")


def identity_sha256(value: Any) -> str:
    return hashlib.sha256(canonical_json(value)).hexdigest()


def _strict_json(path: Path) -> dict[str, Any]:
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ProductionRehearsalError(
                    f"duplicate JSON key {key!r} in {path}"
                )
            result[key] = value
        return result

    try:
        payload = path.read_bytes()
        value = json.loads(
            payload,
            object_pairs_hook=pairs,
            parse_constant=lambda token: (_ for _ in ()).throw(
                ValueError(f"invalid JSON constant {token}")
            ),
        )
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as error:
        raise ProductionRehearsalError(f"invalid strict JSON: {path}") from error
    if type(value) is not dict or payload != canonical_json(value) + b"\n":
        raise ProductionRehearsalError(f"noncanonical JSON: {path}")
    return value


def _matchup_key(phase: str, left: str, right: str) -> tuple[str, str]:
    return phase, f"{left}-vs-{right}"


def _select_groups(source: Mapping[str, Any]) -> list[dict[str, Any]]:
    groups = source["groups"]
    selected: list[dict[str, Any]] = []
    seen_boards: set[tuple[str, int]] = set()
    for phase, left, right, _ in P.NATURAL_MATCHUPS:
        matchup_id = f"{left}-vs-{right}"
        candidates = [
            group_record
            for group_record in groups
            if group_record["phase"] == phase
            and group_record["stratum"] == "natural_train"
            and group_record["matchup_id"] == matchup_id
        ]
        picks: list[Mapping[str, Any]] = []
        if phase == "mixed":
            for episode_sequence in range(GROUPS_PER_MATCHUP):
                pick = next(
                    (
                        item
                        for item in candidates
                        if item["episode_sequence"] == episode_sequence
                        and (item["root_id"], item["board_slot"])
                        not in seen_boards
                    ),
                    None,
                )
                if pick is None:
                    raise ProductionRehearsalError(
                        "mixed matchup lacks a unique group in every production round"
                    )
                picks.append(pick)
                seen_boards.add((pick["root_id"], pick["board_slot"]))
        else:
            for item in candidates:
                board = (item["root_id"], item["board_slot"])
                if board in seen_boards:
                    continue
                picks.append(item)
                seen_boards.add(board)
                if len(picks) == GROUPS_PER_MATCHUP:
                    break
            if len(picks) != GROUPS_PER_MATCHUP:
                raise ProductionRehearsalError(
                    "calibration matchup lacks four unique production groups"
                )
        for item in picks:
            selected.append(
                {
                    "rehearsal_group_ordinal": len(selected) + 1,
                    "source_group_index": item["global_group_ordinal"] - 1,
                    "source_group": copy.deepcopy(dict(item)),
                }
            )
    return selected


def _wave_rows() -> tuple[tuple[str, tuple[tuple[str, str], ...]], ...]:
    rows = tuple(
        _matchup_key(phase, left, right)
        for phase, left, right, _ in P.NATURAL_MATCHUPS
    )
    return (
        ("mixed-native-a9-run3", (rows[0],)),
        ("mixed-native-run3-run42", (rows[1],)),
        ("mixed-native-a9-run42", (rows[2],)),
        ("mixed-parent-native", (rows[3], rows[4])),
        ("mixed-parent-self", (rows[5],)),
        ("mixed-scripts", (rows[6],)),
        ("calibration-native-a9-run3", (rows[7],)),
        ("calibration-native-run3-run42", (rows[8],)),
        ("calibration-native-a9-run42", (rows[9],)),
        ("calibration-parent-native", (rows[10], rows[11])),
    )


def _build_waves(groups: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    by_row: dict[tuple[str, str], list[Mapping[str, Any]]] = {}
    for wrapper in groups:
        source = wrapper["source_group"]
        by_row.setdefault((source["phase"], source["matchup_id"]), []).append(
            wrapper
        )
    waves = []
    for wave_ordinal, (wave_id, rows) in enumerate(_wave_rows(), 1):
        wave_groups = [copy.deepcopy(dict(item)) for row in rows for item in by_row[row]]
        parent_sessions = sum(
            1
            for wrapper in wave_groups
            for member in wrapper["source_group"]["members"]
            for policy_id in member["policies_by_seat"]
            if policy_id == "lg45-parent"
        )
        games = 2 * len(wave_groups)
        actor_sessions = 2 * games
        if parent_sessions not in (0, PARENT_BATCH_SIZE):
            raise ProductionRehearsalError(
                f"wave {wave_id} has {parent_sessions} parent sessions, not 0/B16"
            )
        waves.append(
            {
                "actor_sessions": actor_sessions,
                "game_lanes": games,
                "group_ordinals": [
                    item["rehearsal_group_ordinal"] for item in wave_groups
                ],
                "matchup_rows": [
                    {"phase": phase, "matchup_id": matchup_id}
                    for phase, matchup_id in rows
                ],
                "parent_batch_size": parent_sessions,
                "wave_id": wave_id,
                "wave_ordinal": wave_ordinal,
            }
        )
    return waves


def build_rehearsal_manifest(
    source_manifest: Mapping[str, Any] | None = None,
    *,
    max_turns: int = DEFAULT_MAX_TURNS,
) -> dict[str, Any]:
    """Select bounded group identities without materializing or running them."""

    if type(max_turns) is not int or not 1 <= max_turns <= P.EPISODE_HORIZON:
        raise ValueError("max_turns must be an integer in 1..1200")
    source = (
        O.build_production_rollout_manifest(P.FIRST_TRANCHE_ACTOR_TURNS)
        if source_manifest is None
        else copy.deepcopy(dict(source_manifest))
    )
    O.validate_production_rollout_manifest(source)
    if source["manifest_sha256"] != PRODUCTION_MANIFEST_SHA256:
        raise ProductionRehearsalError("frozen 5M orchestrator manifest changed")
    groups = _select_groups(source)
    waves = _build_waves(groups)
    value = {
        "batch_contract": {
            "homogeneous_grid_dims": list(GRID_DIMS),
            "no_padding_or_shape_reinterpretation": True,
            "parent_physical_batch_size": PARENT_BATCH_SIZE,
            "sealed_b16_contract_sha256": B16_CONTRACT_SHA256,
            "sealed_b16_fixture_sha256": B16_FIXTURE_SHA256,
            "sealed_b16_source_sha256": B16_SOURCE_SHA256,
        },
        "board_contract": {
            "dimension": list(GRID_DIMS),
            "fixed_competition_generator": "stage10_seed_dimension_fold_in_pool16_v1",
            "group_bound_seed": True,
            "members_share_one_immutable_board": True,
            "split": "train",
            "unique_board_per_group": True,
        },
        "bulk_output_performed": False,
        "format": FORMAT,
        "game_lanes": GAME_LANES,
        "go_for_bulk_generation": False,
        "group_count": GROUP_COUNT,
        "groups": groups,
        "groups_per_matchup": GROUPS_PER_MATCHUP,
        "hard_stop_conditions": [
            "foreign-gpu-process",
            "runtime-or-source-identity-mismatch",
            "policy-artifact-or-build-mismatch",
            "public-policy-protocol-or-forfeit",
            "noncanonical-or-public-illegal-action",
            "engine-illegal-action",
            "parent-nonfinite-or-selector-illegal",
            "board-duplicate-or-nontrain-split",
            "cursor-resume-assignment-mismatch",
            "primary-replay-action-carry-state-or-ledger-mismatch",
            "resource-monitor-failure",
        ],
        "logical_actor_sessions": LOGICAL_ACTOR_SESSIONS,
        "matchup_rows": MATCHUP_ROWS,
        "max_rehearsal_lanes": MAX_REHEARSAL_LANES,
        "max_turns": max_turns,
        "production_dimension_gate": {
            "production_dimensions": [list(item) for item in PRODUCTION_GRID_DIMS],
            "rehearsal_covers_all_production_dimensions": False,
            "status": "open-blocker-homogeneous-b16-only",
        },
        "production_ready": False,
        "rehearsal_only": True,
        "source_production_manifest_sha256": source["manifest_sha256"],
        "strata": {"natural_train": GROUP_COUNT},
        "version": VERSION,
        "waves": waves,
    }
    value["manifest_sha256"] = identity_sha256(value)
    validate_rehearsal_manifest(value, source_manifest=source)
    return value


def validate_rehearsal_manifest(
    manifest: Mapping[str, Any],
    *,
    source_manifest: Mapping[str, Any] | None = None,
) -> None:
    if not isinstance(manifest, Mapping):
        raise ProductionRehearsalError("rehearsal manifest must be a mapping")
    payload = copy.deepcopy(dict(manifest))
    digest = payload.pop("manifest_sha256", None)
    if type(digest) is not str or digest != identity_sha256(payload):
        raise ProductionRehearsalError("rehearsal manifest hash mismatch")
    if (
        manifest.get("format") != FORMAT
        or manifest.get("version") != VERSION
        or manifest.get("production_ready") is not False
        or manifest.get("go_for_bulk_generation") is not False
        or manifest.get("bulk_output_performed") is not False
        or manifest.get("rehearsal_only") is not True
        or manifest.get("group_count") != GROUP_COUNT
        or manifest.get("game_lanes") != GAME_LANES
        or manifest.get("logical_actor_sessions") != LOGICAL_ACTOR_SESSIONS
        or LOGICAL_ACTOR_SESSIONS > MAX_REHEARSAL_LANES
    ):
        raise ProductionRehearsalError("rehearsal scope/readiness gate mismatch")
    dimension_gate = manifest.get("production_dimension_gate")
    if (
        not isinstance(dimension_gate, Mapping)
        or dimension_gate.get("rehearsal_covers_all_production_dimensions") is not False
        or dimension_gate.get("status") != "open-blocker-homogeneous-b16-only"
        or dimension_gate.get("production_dimensions")
        != [list(item) for item in PRODUCTION_GRID_DIMS]
    ):
        raise ProductionRehearsalError("production dimension blocker was weakened")
    source = (
        O.build_production_rollout_manifest(P.FIRST_TRANCHE_ACTOR_TURNS)
        if source_manifest is None
        else copy.deepcopy(dict(source_manifest))
    )
    O.validate_production_rollout_manifest(source)
    if source["manifest_sha256"] != PRODUCTION_MANIFEST_SHA256:
        raise ProductionRehearsalError("source production manifest changed")
    groups = manifest.get("groups")
    if not isinstance(groups, list) or groups != _select_groups(source):
        raise ProductionRehearsalError("rehearsal group selection changed")
    rows: dict[tuple[str, str], list[int]] = {}
    seen_source_indices = set()
    seen_boards = set()
    calibration_started = False
    for ordinal, wrapper in enumerate(groups, 1):
        if wrapper.get("rehearsal_group_ordinal") != ordinal:
            raise ProductionRehearsalError("rehearsal ordinals are not contiguous")
        index = wrapper.get("source_group_index")
        source_group = wrapper.get("source_group")
        if (
            type(index) is not int
            or not 0 <= index < len(source["groups"])
            or source_group != source["groups"][index]
            or index in seen_source_indices
        ):
            raise ProductionRehearsalError("source group binding mismatch")
        seen_source_indices.add(index)
        board = (source_group["root_id"], source_group["board_slot"])
        if board in seen_boards:
            raise ProductionRehearsalError("source board identity was reused")
        seen_boards.add(board)
        calibration = source_group["phase"] == "natural-calibration"
        calibration_started = calibration_started or calibration
        if calibration_started and not calibration:
            raise ProductionRehearsalError("final calibration is not last")
        if source_group["stratum"] != "natural_train":
            raise ProductionRehearsalError("all-row rehearsal must remain natural")
        rows.setdefault(
            (source_group["phase"], source_group["matchup_id"]), []
        ).append(source_group["episode_sequence"])
        members = source_group["members"]
        if (
            len(members) != 2
            or members[0]["policies_by_seat"]
            != members[1]["policies_by_seat"][::-1]
        ):
            raise ProductionRehearsalError("exact seat swap changed")
    expected_rows = {
        _matchup_key(phase, left, right)
        for phase, left, right, _ in P.NATURAL_MATCHUPS
    }
    if set(rows) != expected_rows or any(
        len(values) != GROUPS_PER_MATCHUP for values in rows.values()
    ):
        raise ProductionRehearsalError("matchup row coverage changed")
    for (phase, _), sequences in rows.items():
        expected = list(range(GROUPS_PER_MATCHUP)) if phase == "mixed" else [0] * 4
        if sequences != expected:
            raise ProductionRehearsalError("multi-round/calibration sequence selection changed")
    if manifest.get("waves") != _build_waves(groups):
        raise ProductionRehearsalError("physical wave schedule changed")


class RehearsalCursor:
    """Authenticated group cursor for the selected bounded manifest."""

    def __init__(
        self,
        manifest: Mapping[str, Any],
        *,
        snapshot: Mapping[str, Any] | None = None,
    ):
        validate_rehearsal_manifest(manifest)
        self.manifest = copy.deepcopy(dict(manifest))
        self.cursor = 0
        self.digest = hashlib.sha256(
            b"lg45-production-v1-rehearsal-cursor\0"
            + bytes.fromhex(self.manifest["manifest_sha256"])
        ).hexdigest()
        if snapshot is not None:
            self._restore(snapshot)

    def current(self) -> Mapping[str, Any] | None:
        if self.cursor == len(self.manifest["groups"]):
            return None
        return copy.deepcopy(self.manifest["groups"][self.cursor])

    def commit(self, sticky_identity_sha256: str) -> None:
        current = self.current()
        if current is None:
            raise ProductionRehearsalError("rehearsal cursor is already complete")
        expected = current["source_group"]["sticky_identity_sha256"]
        if sticky_identity_sha256 != expected:
            raise ProductionRehearsalError("rehearsal cursor cannot skip a group")
        self.digest = hashlib.sha256(
            bytes.fromhex(self.digest) + bytes.fromhex(expected)
        ).hexdigest()
        self.cursor += 1

    def snapshot(self) -> dict[str, Any]:
        current = self.current()
        payload = {
            "cursor": self.cursor,
            "cursor_digest": self.digest,
            "format": CURSOR_FORMAT,
            "manifest_sha256": self.manifest["manifest_sha256"],
            "next_sticky_identity_sha256": (
                None
                if current is None
                else current["source_group"]["sticky_identity_sha256"]
            ),
            "version": VERSION,
        }
        return {**payload, "snapshot_sha256": identity_sha256(payload)}

    def _restore(self, snapshot: Mapping[str, Any]) -> None:
        if not isinstance(snapshot, Mapping):
            raise ProductionRehearsalError("resume snapshot must be a mapping")
        payload = copy.deepcopy(dict(snapshot))
        digest = payload.pop("snapshot_sha256", None)
        if type(digest) is not str or digest != identity_sha256(payload):
            raise ProductionRehearsalError("resume snapshot hash mismatch")
        cursor = snapshot.get("cursor")
        if (
            snapshot.get("format") != CURSOR_FORMAT
            or snapshot.get("version") != VERSION
            or snapshot.get("manifest_sha256") != self.manifest["manifest_sha256"]
            or type(cursor) is not int
            or not 0 <= cursor <= len(self.manifest["groups"])
        ):
            raise ProductionRehearsalError("resume snapshot identity/range mismatch")
        expected = RehearsalCursor(self.manifest)
        for wrapper in self.manifest["groups"][:cursor]:
            expected.commit(wrapper["source_group"]["sticky_identity_sha256"])
        if (
            snapshot.get("cursor_digest") != expected.digest
            or snapshot.get("next_sticky_identity_sha256")
            != expected.snapshot()["next_sticky_identity_sha256"]
        ):
            raise ProductionRehearsalError("resume snapshot assignment mismatch")
        self.cursor = expected.cursor
        self.digest = expected.digest


def game_state_sha256(state: GameState) -> str:
    if not isinstance(state, GameState):
        raise TypeError("state must be a GameState")
    digest = hashlib.sha256()
    for name, value in zip(GameState._fields, state, strict=True):
        array = np.asarray(jax.device_get(value))
        digest.update(name.encode("ascii") + b"\0")
        digest.update(str(array.dtype).encode("ascii") + b"\0")
        digest.update(canonical_json(list(array.shape)))
        digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


@dataclass(frozen=True)
class MaterializedBoards:
    descriptors: Mapping[str, Mapping[str, Any]]
    states: Mapping[str, GameState]


def _board_seed(sticky_identity_sha256: str, attempt: int) -> int:
    if type(attempt) is not int or attempt < 0:
        raise ValueError("attempt must be a nonnegative integer")
    payload = (
        b"lg45-production-v1-homogeneous-rehearsal-board\0"
        + bytes.fromhex(sticky_identity_sha256)
        + attempt.to_bytes(4, "big")
    )
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "big")


def materialize_boards(
    manifest: Mapping[str, Any],
    *,
    cpu_device: Any,
    maximum_attempts: int = 1024,
) -> MaterializedBoards:
    """Create unique group-bound 18x19 train-split competition boards."""

    validate_rehearsal_manifest(manifest)
    if type(maximum_attempts) is not int or maximum_attempts <= 0:
        raise ValueError("maximum_attempts must be positive")
    states: dict[str, GameState] = {}
    descriptors: dict[str, Mapping[str, Any]] = {}
    seen: set[str] = set()
    for wrapper in manifest["groups"]:
        source = wrapper["source_group"]
        sticky = source["sticky_identity_sha256"]
        selected = None
        with jax.default_device(cpu_device):
            for attempt in range(maximum_attempts):
                seed = _board_seed(sticky, attempt)
                state = generate_fixed_board(seed, GRID_DIMS)
                jax.block_until_ready(state.armies)
                canonical = CP._board_digest(state)
                if canonical in seen or CF.split_for_board(canonical) != "train":
                    continue
                selected = (attempt, seed, state, canonical)
                break
        if selected is None:
            raise ProductionRehearsalError(
                "unique train-split board search exhausted its bound"
            )
        attempt, seed, state, canonical = selected
        if (
            tuple(int(value) for value in np.asarray(state.grid_dims)) != GRID_DIMS
            or int(state.time) != 0
            or int(state.winner) != -1
        ):
            raise ProductionRehearsalError("materialized board contract mismatch")
        seen.add(canonical)
        states[sticky] = state
        descriptors[sticky] = {
            "board_canonical_sha256": canonical,
            "board_seed": seed,
            "board_seed_attempt": attempt,
            "board_state_sha256": game_state_sha256(state),
            "dimension": list(GRID_DIMS),
            "source_board_namespace": source["board_namespace"],
            "split": "train",
            "sticky_identity_sha256": sticky,
        }
    if len(states) != GROUP_COUNT or len(seen) != GROUP_COUNT:
        raise ProductionRehearsalError("materialized board cardinality mismatch")
    return MaterializedBoards(descriptors=descriptors, states=states)


def authenticate_rehearsal_inputs(repository: str | os.PathLike[str]) -> dict[str, Any]:
    """Authenticate the sealed benchmark, sources, runtime, and four policies."""

    root = Path(repository).resolve()
    runtime = R.preflight("generator")
    if (
        runtime.get("production_runtime_compatible") is not True
        or runtime.get("authorizes_bulk_generation") is not False
    ):
        raise ProductionRehearsalError("exact .venv-train runtime preflight failed")
    sources = {}
    for relative, expected in EXPECTED_SOURCE_FILES.items():
        path = root / relative
        if path.is_symlink() or not path.is_file():
            raise ProductionRehearsalError(f"sealed source is absent/unsafe: {relative}")
        actual = CF.file_sha256(path)
        if actual != expected:
            raise ProductionRehearsalError(f"sealed source changed: {relative}")
        sources[relative] = actual
    comparison_path = root / COMPARISON_PATH
    report_path = root / B16_REPORT_PATH
    if (
        comparison_path.is_symlink()
        or report_path.is_symlink()
        or CF.file_sha256(comparison_path) != COMPARISON_FILE_SHA256
        or CF.file_sha256(report_path) != B16_REPORT_FILE_SHA256
    ):
        raise ProductionRehearsalError("sealed B16 artifact file identity changed")
    comparison = _strict_json(comparison_path)
    report = _strict_json(report_path)
    if (
        comparison.get("comparison_sha256") != COMPARISON_SHA256
        or comparison.get("all_action_and_carry_parity") is not True
        or comparison.get("production_ready") is not False
        or comparison.get("production_generation_performed") is not False
        or comparison.get("fixture", {}).get("fixture_sha256")
        != B16_FIXTURE_SHA256
        or comparison.get("source", {}).get("source_sha256") != B16_SOURCE_SHA256
        or report.get("report_sha256") != B16_REPORT_SHA256
        or report.get("contract", {}).get("contract_sha256")
        != B16_CONTRACT_SHA256
        or report.get("benchmark", {}).get("physical_batch_size")
        != PARENT_BATCH_SIZE
        or report.get("benchmark", {}).get("steady", {}).get(
            "actor_replies_per_second"
        )
        != 4725.107372502016
        or report.get("benchmark", {}).get("parity", {}).get("illegal_actions")
        != 0
        or report.get("benchmark", {}).get("parity", {}).get("nonfinite_outputs")
        != 0
        or report.get("gpu_memory", {}).get("foreign_gpu_pids") != []
        or report.get("production_ready") is not False
        or report.get("production_generation_performed") is not False
    ):
        raise ProductionRehearsalError("sealed B16 semantic identity changed")
    policies = {
        policy_id: A.authenticate_policy(root, policy_id)
        for policy_id in A.POLICIES
    }
    if any(
        value.get("production_ready") is not False
        or value.get("public_input_only") is not True
        for value in policies.values()
    ):
        raise ProductionRehearsalError("frozen policy readiness/public ABI changed")
    return {
        "b16": {
            "comparison_file_sha256": COMPARISON_FILE_SHA256,
            "comparison_sha256": COMPARISON_SHA256,
            "contract_sha256": B16_CONTRACT_SHA256,
            "fixture_sha256": B16_FIXTURE_SHA256,
            "report_file_sha256": B16_REPORT_FILE_SHA256,
            "report_sha256": B16_REPORT_SHA256,
            "source_sha256": B16_SOURCE_SHA256,
        },
        "policies": policies,
        "runtime": runtime,
        "sealed_sources": sources,
    }


def _proc_status_value(pid: int, name: str) -> int | None:
    try:
        text = Path(f"/proc/{pid}/status").read_text(encoding="ascii")
    except (OSError, UnicodeDecodeError):
        return None
    prefix = f"{name}:"
    for line in text.splitlines():
        if line.startswith(prefix):
            fields = line.split()
            if len(fields) >= 2 and fields[1].isdigit():
                multiplier = 1024 if len(fields) >= 3 and fields[2] == "kB" else 1
                return int(fields[1]) * multiplier
    return None


def _meminfo_value(name: str) -> int | None:
    try:
        text = Path("/proc/meminfo").read_text(encoding="ascii")
    except (OSError, UnicodeDecodeError):
        return None
    prefix = f"{name}:"
    for line in text.splitlines():
        if line.startswith(prefix):
            fields = line.split()
            if len(fields) >= 2 and fields[1].isdigit():
                multiplier = 1024 if len(fields) >= 3 and fields[2] == "kB" else 1
                return int(fields[1]) * multiplier
    return None


def _descendant_pids(root_pid: int) -> set[int]:
    result = {root_pid}
    pending = [root_pid]
    while pending:
        pid = pending.pop()
        path = Path(f"/proc/{pid}/task/{pid}/children")
        try:
            children = [int(value) for value in path.read_text().split()]
        except (OSError, ValueError):
            continue
        for child in children:
            if child not in result:
                result.add(child)
                pending.append(child)
    return result


def _proc_io(pids: Sequence[int]) -> tuple[int, int]:
    read_bytes = 0
    write_bytes = 0
    for pid in pids:
        try:
            lines = Path(f"/proc/{pid}/io").read_text(encoding="ascii").splitlines()
        except (OSError, UnicodeDecodeError):
            continue
        values = {}
        for line in lines:
            key, _, value = line.partition(":")
            if value.strip().isdigit():
                values[key] = int(value.strip())
        read_bytes += values.get("read_bytes", 0)
        write_bytes += values.get("write_bytes", 0)
    return read_bytes, write_bytes


def _mount_identity(path: Path) -> dict[str, Any]:
    try:
        result = subprocess.run(
            ["findmnt", "--noheadings", "--output", "SOURCE,FSTYPE,TARGET", "--target", str(path)],
            check=True,
            capture_output=True,
            text=True,
            timeout=5.0,
        )
        fields = result.stdout.strip().split()
        if len(fields) < 3:
            raise ValueError("findmnt returned fewer than three fields")
        return {
            "filesystem_type": fields[1],
            "mount_source": fields[0],
            "mount_target": " ".join(fields[2:]),
            "probe_error": None,
        }
    except (OSError, subprocess.SubprocessError, ValueError) as error:
        return {
            "filesystem_type": None,
            "mount_source": None,
            "mount_target": None,
            "probe_error": f"{type(error).__name__}: {error}",
        }


class HostResourceMonitor:
    """Bounded RSS/process/load/disk sampler for the rehearsal process tree."""

    def __init__(self, output_parent: Path, *, interval_seconds: float = 0.2):
        self.output_parent = output_parent
        self.interval_seconds = interval_seconds
        self.pid = os.getpid()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._samples = 0
        self._peak_rss = 0
        self._peak_swap = 0
        self._peak_footprint = 0
        self._peak_processes = 0
        self._peak_load1 = 0.0
        self._minimum_mem_available = _meminfo_value("MemAvailable")
        self._minimum_free = shutil.disk_usage(output_parent).free
        self._errors: list[str] = []
        self._hard_stop: str | None = None
        self._initial_io = _proc_io(tuple(_descendant_pids(self.pid)))

    def _sample(self) -> None:
        pids = _descendant_pids(self.pid)
        rss = sum(_proc_status_value(pid, "VmRSS") or 0 for pid in pids)
        swap = sum(_proc_status_value(pid, "VmSwap") or 0 for pid in pids)
        available = _meminfo_value("MemAvailable")
        if available is None:
            raise ProductionRehearsalError("cannot read host MemAvailable")
        self._samples += 1
        self._peak_rss = max(self._peak_rss, rss)
        self._peak_swap = max(self._peak_swap, swap)
        self._peak_footprint = max(self._peak_footprint, rss + swap)
        self._peak_processes = max(self._peak_processes, len(pids))
        self._peak_load1 = max(self._peak_load1, os.getloadavg()[0])
        self._minimum_mem_available = (
            available
            if self._minimum_mem_available is None
            else min(self._minimum_mem_available, available)
        )
        self._minimum_free = min(
            self._minimum_free, shutil.disk_usage(self.output_parent).free
        )
        if available < MIN_HOST_MEM_AVAILABLE_BYTES:
            self._hard_stop = "host MemAvailable fell below 16 GiB"
        elif rss + swap >= MAX_PROCESS_TREE_FOOTPRINT_BYTES:
            self._hard_stop = "process-tree RSS+swap reached 45 GiB"
        elif swap >= MAX_PROCESS_TREE_SWAP_BYTES:
            self._hard_stop = "process-tree swap reached 7 GiB"

    def _loop(self) -> None:
        while not self._stop.wait(self.interval_seconds):
            try:
                self._sample()
                if self._hard_stop is not None:
                    return
            except BaseException as error:  # fail closed after the monitored section
                self._errors.append(f"{type(error).__name__}: {error}")
                return

    def start(self) -> None:
        self._sample()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def raise_if_failed(self) -> None:
        if self._errors:
            raise ProductionRehearsalError(
                "resource monitor failed: " + "; ".join(self._errors)
            )
        if self._hard_stop is not None:
            raise ProductionRehearsalError("resource hard stop: " + self._hard_stop)

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=10.0)
        self._sample()
        if self._errors:
            raise ProductionRehearsalError(
                "resource monitor failed: " + "; ".join(self._errors)
            )
        pids = tuple(_descendant_pids(self.pid))
        final_io = _proc_io(pids)
        return {
            "affinity_logical_cpus": len(os.sched_getaffinity(0)),
            "disk_free_bytes_at_end": shutil.disk_usage(self.output_parent).free,
            "disk_free_bytes_minimum": self._minimum_free,
            "io_read_bytes_delta": max(0, final_io[0] - self._initial_io[0]),
            "io_write_bytes_delta": max(0, final_io[1] - self._initial_io[1]),
            "mount": _mount_identity(self.output_parent),
            "hard_stop_triggered": self._hard_stop,
            "minimum_host_mem_available_bytes": self._minimum_mem_available,
            "peak_load_average_1m": self._peak_load1,
            "peak_process_tree_count": self._peak_processes,
            "peak_process_tree_footprint_bytes": self._peak_footprint,
            "peak_process_tree_rss_bytes": self._peak_rss,
            "peak_process_tree_swap_bytes": self._peak_swap,
            "sampling_interval_ms": 1000.0 * self.interval_seconds,
            "samples": self._samples,
        }


def _latency_summary(values: Sequence[float]) -> dict[str, Any]:
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0:
        return {
            "maximum_ms": 0.0,
            "p50_ms": 0.0,
            "p95_ms": 0.0,
            "p99_ms": 0.0,
            "samples": 0,
        }
    if not np.all(np.isfinite(array)) or np.any(array < 0):
        raise ProductionRehearsalError("nonfinite/negative actor latency")
    return {
        "maximum_ms": 1000.0 * float(array.max()),
        "p50_ms": 1000.0 * float(np.percentile(array, 50)),
        "p95_ms": 1000.0 * float(np.percentile(array, 95)),
        "p99_ms": 1000.0 * float(np.percentile(array, 99)),
        "samples": int(array.size),
    }


def _require_no_foreign_gpu_processes() -> dict[int, int]:
    processes = B._query_gpu_processes()
    foreign = sorted(pid for pid in processes if pid != os.getpid())
    if foreign:
        raise ProductionRehearsalError(
            f"GPU is not exclusive before parent load: {foreign}"
        )
    return processes


@jax.jit
def _build_counts(state: GameState) -> jnp.ndarray:
    masks = jnp.stack(
        (BC.legal_build_mask(state, 0), BC.legal_build_mask(state, 1))
    )
    return jnp.stack(
        (
            jnp.any(masks, axis=(-2, -1)).astype(jnp.int32),
            jnp.sum(masks, axis=(-2, -1), dtype=jnp.int32),
        ),
        axis=-1,
    )


@jax.jit
def _exact_step(state: GameState, actions: jnp.ndarray):
    return transition(state, actions)


def _script_transition_kernel(
    route: jnp.ndarray,
    padded_frame: W.WireFrame,
    padded_memory: M.MemoryState,
    script_state: CR.ScriptState,
    key: jnp.ndarray,
    grid_dims: jnp.ndarray,
) -> tuple[jnp.ndarray, CR.ScriptState]:
    """Fixed-21x21 exact script transition, lowered once before concurrency."""

    inputs = CR._script_inputs_one(padded_frame, padded_memory, grid_dims)
    return CR.scripted_transition(route, inputs, script_state, key)


def _script_public_action_legal_kernel(
    padded_frame: W.WireFrame,
    padded_memory: M.MemoryState,
    grid_dims: jnp.ndarray,
    action: jnp.ndarray,
) -> jnp.ndarray:
    """Fixed-21x21 mask/decode mirror of frozen public action legality."""

    action = jnp.asarray(action, dtype=jnp.int32)
    active = F.active_mask_from_dims(grid_dims)
    cost = F.build_cost_grid(padded_frame, active)
    build_mask = F.legal_build_mask(padded_frame, active, cost)
    move_mask4 = F.legal_move_mask(padded_frame, padded_memory, active)
    move_mask8 = Policy.move_mask_to_channels(
        move_mask4, padded_frame.army_grid
    )
    decoded = Policy.decode_action(
        action, F.ACTOR_BOARD_SIZE, F.ACTOR_BOARD_SIZE
    )
    index = decoded.conditional_index
    move_index = jnp.clip(index, 0, move_mask8.size - 1)
    build_index = jnp.clip(index, 0, build_mask.size - 1)
    move_legal = move_mask8.reshape(-1)[move_index]
    build_legal = build_mask.reshape(-1)[build_index]
    canonical_pass = jnp.all(
        action == jnp.asarray((1, 0, 0, 0, 0), dtype=jnp.int32)
    )
    canonical_build = (action[0] != 2) | (
        (action[3] == 0) & (action[4] == 0)
    )
    selected = jnp.where(
        decoded.action_type == Policy.TYPE_MOVE,
        move_legal,
        jnp.where(
            decoded.action_type == Policy.TYPE_BUILD,
            build_legal,
            jnp.where(
                decoded.action_type == Policy.TYPE_PASS,
                canonical_pass,
                jnp.bool_(False),
            ),
        ),
    )
    return canonical_build & decoded.valid & selected


def _stack_frames(frames: Sequence[W.WireFrame], device: Any) -> W.WireFrame:
    if not frames:
        raise ValueError("cannot stack zero public frames")
    return jax.tree.map(
        lambda *values: jax.device_put(jnp.stack(values), device), *frames
    )


def _canonical_action_payload(
    action: Sequence[int], grid_dims: tuple[int, int] = GRID_DIMS
) -> bool:
    values = tuple(int(value) for value in action)
    if len(values) != 5:
        return False
    kind, row, col, direction, split = values
    if kind == 1:
        return values == (1, 0, 0, 0, 0)
    if not (0 <= row < grid_dims[0] and 0 <= col < grid_dims[1]):
        return False
    if kind == 2:
        return direction == 0 and split == 0
    if kind == 0:
        return direction in range(4) and split in range(2)
    return False


class SerializedParentB16Dispatcher:
    """Serialize every exact B16 launch while waves overlap on the host."""

    def __init__(self, compiled: B.CompiledParentBatch):
        if getattr(compiled, "batch_size", None) != PARENT_BATCH_SIZE:
            raise ProductionRehearsalError("parent dispatcher requires exact B16")
        self.compiled = compiled
        self._lock = threading.Lock()
        self._active = 0
        self._calls = 0
        self._maximum_active = 0

    def dispatch(
        self,
        parent: "ParentB16Wave",
        frames: Mapping[tuple[int, int], W.WireFrame],
        *,
        wave_id: str,
    ) -> dict[tuple[int, int], tuple[int, int, int, int, int]]:
        if parent.compiled is not self.compiled:
            raise ProductionRehearsalError("parent dispatcher/compiled identity changed")
        with self._lock:
            self._active += 1
            self._calls += 1
            self._maximum_active = max(self._maximum_active, self._active)
            if self._active != 1:
                self._active -= 1
                raise ProductionRehearsalError("concurrent B16 dispatch was attempted")
            try:
                return parent._act_exact(frames, wave_id=wave_id)
            finally:
                self._active -= 1

    def telemetry(self) -> dict[str, int]:
        with self._lock:
            return {
                "calls": self._calls,
                "maximum_active_calls": self._maximum_active,
            }

    def carry_sha256(self, parent: "ParentB16Wave") -> str:
        if parent.compiled is not self.compiled:
            raise ProductionRehearsalError("parent dispatcher/compiled identity changed")
        with self._lock:
            return parent._carry_sha256_exact()


_SCRIPTED_TRANSITION_SOURCE = CR.scripted_transition


def _tree_array_abi(value: Any) -> tuple[Any, tuple[tuple[tuple[int, ...], str], ...]]:
    leaves, structure = jax.tree_util.tree_flatten(value)
    try:
        signature = tuple(
            (tuple(leaf.shape), np.dtype(leaf.dtype).str) for leaf in leaves
        )
    except (AttributeError, TypeError) as error:
        raise ProductionRehearsalError(
            "script kernel arguments contain a non-array leaf"
        ) from error
    return structure, signature


class SerializedScriptKernelDispatcher:
    """Own exactly two fixed-21x21 CPU executables for every script session."""

    def __init__(self, cpu_device: Any):
        if getattr(cpu_device, "platform", None) != "cpu":
            raise ProductionRehearsalError("script dispatcher requires a CPU device")
        repository = Path(__file__).resolve().parents[2]
        kernel_sources = (
            "training/features.py",
            "training/memory.py",
            "training/policy.py",
            "training/wire.py",
            "training/lg45/corpus_rollout.py",
        )
        if any(
            (repository / relative).is_symlink()
            or not (repository / relative).is_file()
            or CF.file_sha256(repository / relative)
            != EXPECTED_SOURCE_FILES[relative]
            for relative in kernel_sources
        ):
            raise ProductionRehearsalError("script kernel source identity changed")
        source_path = Path(CR.__file__)
        if (
            source_path.is_symlink()
            or not source_path.is_file()
            or CF.file_sha256(source_path)
            != EXPECTED_SOURCE_FILES["training/lg45/corpus_rollout.py"]
            or CR.scripted_transition is not _SCRIPTED_TRANSITION_SOURCE
        ):
            raise ProductionRehearsalError("script transition source identity changed")
        self.cpu_device = cpu_device
        self._lock = threading.Lock()
        self._step_executable = None
        self._legality_executable = None
        self._step_abi = None
        self._legality_abi = None
        self._compile_seconds = 0.0
        self._active = 0
        self._calls = 0
        self._canonical_pass_fast_paths = 0
        self._legality_calls = 0
        self._maximum_active = 0
        self._prewarm_calls = 0
        self._signature_rejections = 0

    @staticmethod
    def _source_is_frozen() -> bool:
        return CR.scripted_transition is _SCRIPTED_TRANSITION_SOURCE

    def _prepare(
        self, session: Any, frame: W.WireFrame
    ) -> tuple[
        W.WireFrame,
        M.MemoryState,
        jnp.ndarray,
        tuple[Any, ...],
    ]:
        if type(session) is not O.ScriptPublicSession:
            raise ProductionRehearsalError(
                "compiled script dispatcher requires the exact public session"
            )
        checked = A.normalize_public_frame(frame, session.grid_dims)
        turn = int(checked.turn)
        if session._last_turn is None:
            if turn != 0:
                raise ProductionRehearsalError(
                    "a compiled script session must begin at turn zero"
                )
            next_memory = M.init_from_frame(checked)
        else:
            if turn != session._last_turn + 1:
                raise ProductionRehearsalError(
                    "compiled public script turns must be contiguous"
                )
            if not isinstance(session._memory, M.MemoryState):
                raise ProductionRehearsalError("compiled script memory is absent")
            next_memory = M.update(session._memory, checked)
        padded_frame = F.pad_wire_frame(checked)
        padded_memory = F.pad_memory_state(next_memory)
        if any(
            getattr(padded_frame, name).shape != (F.ACTOR_BOARD_SIZE,) * 2
            for name in ("type_grid", "owner_grid", "army_grid")
        ) or any(
            getattr(padded_memory, name).shape != (F.ACTOR_BOARD_SIZE,) * 2
            for name in padded_memory._fields
        ):
            raise ProductionRehearsalError("script kernel padding ABI changed")
        split = jrandom.split(session._rng_key, 2)
        arguments = (
            jnp.asarray(CR.SCRIPT_ROUTES[session.route], dtype=jnp.int32),
            padded_frame,
            padded_memory,
            session._script_state,
            split[1],
            jnp.asarray(session.grid_dims, dtype=jnp.int32),
        )
        return checked, next_memory, split[0], arguments

    def _accept(
        self,
        session: O.ScriptPublicSession,
        checked: W.WireFrame,
        next_memory: M.MemoryState,
        next_rng_key: jnp.ndarray,
        action_array: jnp.ndarray,
        next_script_state: CR.ScriptState,
        legal_array: jnp.ndarray,
    ) -> tuple[int, int, int, int, int]:
        raw_action = np.asarray(jax.device_get(action_array))
        raw_legal = np.asarray(jax.device_get(legal_array))
        if (
            raw_action.shape != (Policy.ACTION_SIZE,)
            or np.dtype(raw_action.dtype) != np.dtype(np.int32)
            or raw_legal.shape != ()
            or np.dtype(raw_legal.dtype) != np.dtype(np.bool_)
            or not isinstance(next_script_state, CR.ScriptState)
        ):
            raise ProductionRehearsalError("compiled script output ABI changed")
        action = tuple(int(value) for value in raw_action)
        if not bool(raw_legal):
            raise ProductionRehearsalError(
                "compiled script emitted a public-illegal action"
            )
        session._rng_key = next_rng_key
        session._script_state = next_script_state
        session._memory = next_memory
        session._last_turn = int(checked.turn)
        return action  # type: ignore[return-value]

    def _act_locked(
        self, session: O.ScriptPublicSession, frame: W.WireFrame
    ) -> tuple[int, int, int, int, int]:
        if (
            self._step_executable is None
            or self._legality_executable is None
            or not self._source_is_frozen()
        ):
            raise ProductionRehearsalError(
                "script kernels were not prewarmed from frozen source"
            )
        checked, next_memory, next_rng_key, step_arguments = self._prepare(
            session, frame
        )
        if _tree_array_abi(step_arguments) != self._step_abi:
            self._signature_rejections += 1
            raise ProductionRehearsalError(
                "script step ABI changed; dynamic recompilation is forbidden"
            )
        action_array, next_script_state = self._step_executable(*step_arguments)
        legal_array = self._legal_locked(
            step_arguments[1],
            step_arguments[2],
            step_arguments[5],
            action_array,
        )
        jax.block_until_ready((action_array, next_script_state, next_memory))
        return self._accept(
            session,
            checked,
            next_memory,
            next_rng_key,
            action_array,
            next_script_state,
            legal_array,
        )

    def _legal_locked(
        self,
        padded_frame: W.WireFrame,
        padded_memory: M.MemoryState,
        grid_dims: jnp.ndarray,
        action_array: jnp.ndarray,
    ) -> jnp.ndarray:
        if self._legality_executable is None or not self._source_is_frozen():
            raise ProductionRehearsalError(
                "script legality kernel was not prewarmed from frozen source"
            )
        raw_action = np.asarray(jax.device_get(action_array))
        if (
            raw_action.shape != (Policy.ACTION_SIZE,)
            or np.dtype(raw_action.dtype) != np.dtype(np.int32)
        ):
            raise ProductionRehearsalError("compiled script action ABI changed")
        values = tuple(int(value) for value in raw_action)
        if values[0] == Policy.ENGINE_KIND_PASS:
            self._canonical_pass_fast_paths += 1
            return jnp.asarray(
                values == (Policy.ENGINE_KIND_PASS, 0, 0, 0, 0),
                dtype=jnp.bool_,
            )
        if values[0] == Policy.ENGINE_KIND_BUILD and values[3:] != (0, 0):
            return jnp.asarray(False, dtype=jnp.bool_)
        legality_arguments = (
            padded_frame,
            padded_memory,
            grid_dims,
            action_array,
        )
        if _tree_array_abi(legality_arguments) != self._legality_abi:
            self._signature_rejections += 1
            raise ProductionRehearsalError(
                "script legality ABI changed; dynamic recompilation is forbidden"
            )
        legal_array = self._legality_executable(*legality_arguments)
        jax.block_until_ready(legal_array)
        return legal_array

    def is_public_action_legal(
        self,
        frame: W.WireFrame,
        memory: M.MemoryState,
        grid_dims: tuple[int, int],
        action: Sequence[int],
    ) -> bool:
        with self._lock, jax.default_device(self.cpu_device):
            self._active += 1
            self._legality_calls += 1
            self._maximum_active = max(self._maximum_active, self._active)
            if self._active != 1:
                self._active -= 1
                raise ProductionRehearsalError(
                    "concurrent compiled legality dispatch was attempted"
                )
            try:
                checked = A.normalize_public_frame(frame, grid_dims)
                padded_frame = F.pad_wire_frame(checked)
                padded_memory = F.pad_memory_state(memory)
                action_array = jnp.asarray(tuple(action), dtype=jnp.int32)
                if action_array.shape != (Policy.ACTION_SIZE,):
                    return False
                legal = self._legal_locked(
                    padded_frame,
                    padded_memory,
                    jnp.asarray(grid_dims, dtype=jnp.int32),
                    action_array,
                )
                raw = np.asarray(jax.device_get(legal))
                if raw.shape != () or np.dtype(raw.dtype) != np.dtype(np.bool_):
                    raise ProductionRehearsalError(
                        "compiled public legality output ABI changed"
                    )
                return bool(raw)
            finally:
                self._active -= 1

    def prewarm(self, frame: W.WireFrame) -> dict[str, Any]:
        with self._lock, jax.default_device(self.cpu_device):
            if self._step_executable is not None or self._legality_executable is not None:
                raise ProductionRehearsalError("script kernels were prewarmed twice")
            session = O.ScriptPublicSession(
                route="expander", seat=0, grid_dims=GRID_DIMS, seed=0
            )
            checked, next_memory, next_rng_key, step_arguments = self._prepare(
                session, frame
            )
            started = time.perf_counter()
            self._step_abi = _tree_array_abi(step_arguments)
            self._step_executable = jax.jit(_script_transition_kernel).lower(
                *step_arguments
            ).compile()
            action_array, next_script_state = self._step_executable(*step_arguments)
            legality_arguments = (
                step_arguments[1],
                step_arguments[2],
                step_arguments[5],
                action_array,
            )
            self._legality_abi = _tree_array_abi(legality_arguments)
            self._legality_executable = jax.jit(
                _script_public_action_legal_kernel
            ).lower(*legality_arguments).compile()
            legal_array = self._legality_executable(*legality_arguments)
            jax.block_until_ready(
                (action_array, next_script_state, next_memory, legal_array)
            )
            first_action = self._accept(
                session,
                checked,
                next_memory,
                next_rng_key,
                action_array,
                next_script_state,
                legal_array,
            )
            random_session = O.ScriptPublicSession(
                route="random", seat=1, grid_dims=GRID_DIMS, seed=1
            )
            second_action = self._act_locked(random_session, frame)
            self._prewarm_calls = 2
            self._compile_seconds = time.perf_counter() - started
            return {
                "compiled_kernel_count": 2,
                "dynamic_grid_dims": True,
                "fixed_padded_grid_dims": [F.ACTOR_BOARD_SIZE, F.ACTOR_BOARD_SIZE],
                "prewarm_actions": [list(first_action), list(second_action)],
                "seconds": self._compile_seconds,
                "single_threaded_before_executor": True,
                "source_file_sha256": EXPECTED_SOURCE_FILES[
                    "training/lg45/corpus_rollout.py"
                ],
            }

    def act(
        self, session: O.ScriptPublicSession, frame: W.WireFrame
    ) -> tuple[int, int, int, int, int]:
        with self._lock, jax.default_device(self.cpu_device):
            self._active += 1
            self._calls += 1
            self._maximum_active = max(self._maximum_active, self._active)
            if self._active != 1:
                self._active -= 1
                raise ProductionRehearsalError(
                    "concurrent compiled script dispatch was attempted"
                )
            try:
                return self._act_locked(session, frame)
            finally:
                self._active -= 1

    def telemetry(self) -> dict[str, Any]:
        with self._lock:
            return {
                "calls": self._calls,
                "canonical_pass_fast_paths": self._canonical_pass_fast_paths,
                "compiled_kernel_count": int(
                    self._step_executable is not None
                ) + int(self._legality_executable is not None),
                "compile_seconds": self._compile_seconds,
                "legality_calls": self._legality_calls,
                "maximum_active_calls": self._maximum_active,
                "prewarm_calls": self._prewarm_calls,
                "signature_rejections": self._signature_rejections,
            }


class ParentB16Wave:
    """Fresh homogeneous B16 carries for exactly one physical wave."""

    def __init__(
        self,
        compiled: B.CompiledParentBatch,
        slots: Sequence[tuple[int, int]],
        *,
        dispatcher: SerializedParentB16Dispatcher,
        wave_id: str,
    ):
        if (
            len(slots) != PARENT_BATCH_SIZE
            or len(set(slots)) != PARENT_BATCH_SIZE
            or any(
                type(slot) is not tuple
                or len(slot) != 2
                or type(slot[0]) is not int
                or slot[0] < 0
                or type(slot[1]) is not int
                or slot[1] not in (0, 1)
                for slot in slots
            )
        ):
            raise ProductionRehearsalError("parent wave must have 16 unique slots")
        if type(wave_id) is not str or not wave_id:
            raise ProductionRehearsalError("parent wave identity is absent")
        if dispatcher.compiled is not compiled:
            raise ProductionRehearsalError("parent dispatcher/compiled identity changed")
        self.compiled = compiled
        self.dispatcher = dispatcher
        self.slots = tuple(slots)
        self.wave_id = wave_id
        self.memory = None
        self.history = None
        self.turns = 0
        self.illegal = 0
        self.nonfinite = 0
        self.latencies: list[float] = []

    def act(
        self,
        frames: Mapping[tuple[int, int], W.WireFrame],
        *,
        wave_id: str,
    ) -> dict[tuple[int, int], tuple[int, int, int, int, int]]:
        return self.dispatcher.dispatch(self, frames, wave_id=wave_id)

    def _act_exact(
        self,
        frames: Mapping[tuple[int, int], W.WireFrame],
        *,
        wave_id: str,
    ) -> dict[tuple[int, int], tuple[int, int, int, int, int]]:
        if wave_id != self.wave_id:
            raise ProductionRehearsalError("parent B16 cross-wave frame batch")
        if set(frames) != set(self.slots):
            raise ProductionRehearsalError("parent B16 slot set changed within wave")
        ordered = [frames[slot] for slot in self.slots]
        if any(not isinstance(frame, W.WireFrame) for frame in ordered):
            raise ProductionRehearsalError("parent B16 received a non-wire frame")
        grid_names = ("type_grid", "owner_grid", "army_grid")
        scalar_names = (
            "turn",
            "my_land",
            "my_army",
            "opp_land",
            "opp_army",
        )
        if any(
            tuple(getattr(frame, name).shape) != GRID_DIMS
            or np.dtype(getattr(frame, name).dtype) != np.dtype(np.int32)
            for frame in ordered
            for name in grid_names
        ):
            raise ProductionRehearsalError(
                "parent B16 frames are not homogeneous int32 18x19"
            )
        if any(
            tuple(getattr(frame, name).shape) != ()
            or np.dtype(getattr(frame, name).dtype) != np.dtype(np.int32)
            for frame in ordered
            for name in scalar_names
        ):
            raise ProductionRehearsalError(
                "parent B16 frame scalars are not scalar int32"
            )
        batch = _stack_frames(ordered, self.compiled.device)
        seats = jax.device_put(
            jnp.asarray([seat for _, seat in self.slots], dtype=jnp.int32),
            self.compiled.device,
        )
        started = time.perf_counter()
        if self.turns == 0:
            memory, history, actions, legal, finite = self.compiled.initialize(
                batch, seats
            )
        else:
            memory, history, actions, legal, finite = self.compiled.update(
                self.memory, self.history, batch, seats
            )
        jax.block_until_ready(actions)
        self.latencies.append(time.perf_counter() - started)
        host_actions = np.asarray(jax.device_get(actions))
        host_legal = np.asarray(jax.device_get(legal))
        host_finite = np.asarray(jax.device_get(finite))
        if (
            host_actions.shape != (PARENT_BATCH_SIZE, 5)
            or np.dtype(host_actions.dtype) != np.dtype(np.int32)
            or host_legal.shape != (PARENT_BATCH_SIZE,)
            or np.dtype(host_legal.dtype) != np.dtype(np.bool_)
            or host_finite.shape != (PARENT_BATCH_SIZE,)
            or np.dtype(host_finite.dtype) != np.dtype(np.bool_)
        ):
            raise ProductionRehearsalError("parent B16 output ABI changed")
        if any(not _canonical_action_payload(action) for action in host_actions):
            raise ProductionRehearsalError("parent B16 action is noncanonical")
        self.illegal += int(np.count_nonzero(~host_legal))
        self.nonfinite += int(np.count_nonzero(~host_finite))
        if self.illegal or self.nonfinite:
            raise ProductionRehearsalError("parent selector/nonfinite gate failed")
        self.memory = memory
        self.history = history
        self.turns += 1
        return {
            slot: tuple(int(value) for value in host_actions[index])
            for index, slot in enumerate(self.slots)
        }

    def carry_sha256(self) -> str:
        return self.dispatcher.carry_sha256(self)

    def _carry_sha256_exact(self) -> str:
        if self.memory is None or self.history is None:
            raise ProductionRehearsalError("parent wave produced no carry")
        return B._tree_digest(self.memory, self.history)


def _wave_groups(
    manifest: Mapping[str, Any], wave: Mapping[str, Any]
) -> list[Mapping[str, Any]]:
    by_ordinal = {
        item["rehearsal_group_ordinal"]: item for item in manifest["groups"]
    }
    try:
        return [by_ordinal[value] for value in wave["group_ordinals"]]
    except KeyError as error:
        raise ProductionRehearsalError("wave references an absent group") from error


def _game_lanes(
    manifest: Mapping[str, Any],
    wave: Mapping[str, Any],
    boards: MaterializedBoards,
) -> list[dict[str, Any]]:
    result = []
    for wrapper in _wave_groups(manifest, wave):
        source = wrapper["source_group"]
        sticky = source["sticky_identity_sha256"]
        try:
            initial = boards.states[sticky]
            board = boards.descriptors[sticky]
        except KeyError as error:
            raise ProductionRehearsalError("wave board binding is absent") from error
        for member_record in source["members"]:
            member = member_record["matched_member"]
            result.append(
                {
                    "board": board,
                    "game_id": f"r{wrapper['rehearsal_group_ordinal']:02d}-m{member}",
                    "initial_state": initial,
                    "matched_member": member,
                    "matchup_id": source["matchup_id"],
                    "phase": source["phase"],
                    "policies_by_seat": tuple(member_record["policies_by_seat"]),
                    "rehearsal_group_ordinal": wrapper["rehearsal_group_ordinal"],
                    "sticky_identity_sha256": sticky,
                    "stratum": source["stratum"],
                }
            )
    if len(result) != wave["game_lanes"]:
        raise ProductionRehearsalError("wave game-lane cardinality changed")
    return result


def _public_frame(state: GameState, seat: int, cpu_device: Any) -> W.WireFrame:
    with jax.default_device(cpu_device):
        encoded = W.encode_wire(game.get_observation(state, seat))
        frame = A.normalize_public_frame(encoded, GRID_DIMS)
        jax.block_until_ready(frame.turn)
    if not isinstance(frame, W.WireFrame):
        raise ProductionRehearsalError("engine did not produce a WireFrame")
    return frame


def _call_native_public_session(
    session: A.NativePublicSession,
    frame: W.WireFrame,
    script_dispatcher: SerializedScriptKernelDispatcher,
) -> tuple[int, int, int, int, int]:
    """Exact frozen native transaction using the fixed legality executable."""

    if session._closed:
        raise A.FrozenPolicyAdapterError("native public session is closed")
    checked = A.normalize_public_frame(frame, session.grid_dims)
    turn = int(checked.turn)
    if session._last_turn is None:
        if turn != 0:
            raise A.FrozenPolicyAdapterError("a public session must begin at turn zero")
        next_memory = M.init_from_frame(checked)
    else:
        if turn != session._last_turn + 1:
            raise A.FrozenPolicyAdapterError("public turns must be contiguous")
        if not isinstance(session._memory, M.MemoryState):
            raise A.FrozenPolicyAdapterError("native public memory is absent")
        next_memory = M.update(session._memory, checked)
    outcome = session._harness.request(
        A.encode_public_frame(checked, session.grid_dims)
    )
    if outcome.fault is not None or outcome.forfeited:
        session.close()
        raise A.FrozenPolicyAdapterError(
            "native policy protocol failure: "
            f"fault={outcome.fault!r} forfeit={outcome.forfeit!r}"
        )
    action = tuple(int(value) for value in outcome.action)
    if not script_dispatcher.is_public_action_legal(
        checked, next_memory, session.grid_dims, action
    ):
        session.close()
        raise A.FrozenPolicyAdapterError(
            "native policy emitted a public-illegal action"
        )
    session._memory = next_memory
    session._last_turn = turn
    return action  # type: ignore[return-value]


def _call_public_session(
    session: Any,
    frame: W.WireFrame,
    cpu_device: Any,
    script_dispatcher: SerializedScriptKernelDispatcher | None = None,
):
    started = time.perf_counter()
    with jax.default_device(cpu_device):
        if type(session) is A.NativePublicSession:
            if not isinstance(script_dispatcher, SerializedScriptKernelDispatcher):
                raise ProductionRehearsalError(
                    "exact native session has no compiled legality dispatcher"
                )
            action = _call_native_public_session(
                session, frame, script_dispatcher
            )
        elif type(session) is O.ScriptPublicSession:
            if not isinstance(script_dispatcher, SerializedScriptKernelDispatcher):
                raise ProductionRehearsalError(
                    "exact script session has no compiled singleton dispatcher"
                )
            action = script_dispatcher.act(session, frame)
        else:
            action = session.act(frame)
    finished = time.perf_counter()
    return tuple(int(value) for value in action), started, finished


def _public_frames_for_lane(
    lane_index: int, state: GameState, cpu_device: Any
) -> tuple[int, tuple[W.WireFrame, W.WireFrame]]:
    """Encode both public seats without mutating wave-owned state."""

    return lane_index, (
        _public_frame(state, 0, cpu_device),
        _public_frame(state, 1, cpu_device),
    )


def _advance_lane(
    lane_index: int,
    lane: Mapping[str, Any],
    state: GameState,
    actions: tuple[
        tuple[int, int, int, int, int], tuple[int, int, int, int, int]
    ],
    cpu_device: Any,
) -> LaneAdvance:
    """Validate, measure, and transition one lane without shared mutations."""

    if len(actions) != 2:
        raise ProductionRehearsalError("lane advance requires two actor replies")
    with jax.default_device(cpu_device):
        counts = np.asarray(jax.device_get(_build_counts(state)), dtype=np.int32)
    if counts.shape != (2, 2):
        raise ProductionRehearsalError("authoritative build-count ABI changed")
    for seat, action in enumerate(actions):
        if not _canonical_action_payload(action):
            raise ProductionRehearsalError(
                f"noncanonical action at {lane['game_id']} seat {seat}"
            )
        if not action_is_legal(state, seat, action):
            raise ProductionRehearsalError(
                f"engine-illegal action at {lane['game_id']} seat {seat}"
            )
    action_array = jnp.asarray(actions, dtype=jnp.int32)
    with jax.default_device(cpu_device):
        next_state, _ = _exact_step(state, action_array)
        jax.block_until_ready(next_state.time)
    return LaneAdvance(
        actions=actions,
        build_counts=tuple(
            (bool(counts[seat, 0]), int(counts[seat, 1])) for seat in (0, 1)
        ),
        lane_index=lane_index,
        next_state=next_state,
    )


def _resolve_all(futures: Sequence[Future[Any]]) -> list[Any]:
    """Drain every submitted task before propagating the first failure."""

    results: list[Any] = []
    first_error: BaseException | None = None
    for future in futures:
        try:
            results.append(future.result())
        except BaseException as error:
            results.append(None)
            if first_error is None:
                first_error = error
    if first_error is not None:
        raise first_error
    return results


def _cancel_and_drain(futures: Sequence[Future[Any]]) -> None:
    for future in futures:
        future.cancel()
    for future in futures:
        try:
            future.result()
        except BaseException:
            pass


def _submit_tracked(
    executor: ThreadPoolExecutor,
    task_tracker: HostTaskTracker,
    jobs: Any,
) -> list[Future[Any]]:
    """Submit an entire stage or drain its captured prefix on any failure."""

    futures: list[Future[Any]] = []
    try:
        for function, args in jobs:
            futures.append(task_tracker.submit(executor, function, *args))
    except BaseException:
        _cancel_and_drain(futures)
        raise
    return futures


def _new_build_ledger() -> dict[str, Any]:
    return {
        "action_kinds": {"build": 0, "move": 0, "pass": 0},
        "actor_turns": 0,
        "build_actions": 0,
        "build_eligible_actor_turns": 0,
        "legal_build_options": 0,
    }


def _add_build_ledger(target: dict[str, Any], source: Mapping[str, Any]) -> None:
    target["actor_turns"] += int(source["actor_turns"])
    target["build_actions"] += int(source["build_actions"])
    target["build_eligible_actor_turns"] += int(
        source["build_eligible_actor_turns"]
    )
    target["legal_build_options"] += int(source["legal_build_options"])
    for name in ("build", "move", "pass"):
        target["action_kinds"][name] += int(source["action_kinds"][name])


def _record_actor_turn(
    ledger: dict[str, Any], action: tuple[int, int, int, int, int], eligible: bool, options: int
) -> None:
    kind_names = {0: "move", 1: "pass", 2: "build"}
    name = kind_names.get(action[0])
    if name is None:
        raise ProductionRehearsalError("action kind lies outside move/pass/build")
    if action[0] == 1 and action != (1, 0, 0, 0, 0):
        raise ProductionRehearsalError("policy emitted a noncanonical pass")
    ledger["actor_turns"] += 1
    ledger["action_kinds"][name] += 1
    ledger["build_actions"] += int(action[0] == 2)
    ledger["build_eligible_actor_turns"] += int(eligible)
    ledger["legal_build_options"] += int(options)


def _close_public_sessions(
    sessions: Mapping[tuple[int, int], Any],
    policies: Mapping[tuple[int, int], str],
) -> dict[str, Any]:
    clean = True
    native_peak: dict[str, list[int]] = {}
    errors = []
    for slot, session in sessions.items():
        harness = getattr(session, "_harness", None)
        try:
            O._close_session(session)
        except BaseException as error:
            errors.append(f"{slot}: close {type(error).__name__}: {error}")
        if harness is not None:
            peak = getattr(harness, "peak_rss_bytes", None)
            if type(peak) is int:
                native_peak.setdefault(policies[slot], []).append(peak)
            closed = bool(getattr(harness, "closed_cleanly", False))
            clean = clean and closed
            if not closed:
                errors.append(f"{slot}: native process did not close cleanly")
    if errors:
        raise ProductionRehearsalError("; ".join(errors))
    return {
        "all_native_processes_closed_cleanly": clean,
        "native_peak_rss_bytes": {
            policy: {
                "maximum": max(values),
                "sessions": len(values),
                "sum": sum(values),
            }
            for policy, values in sorted(native_peak.items())
        },
    }


def _open_external_sessions(
    lanes: Sequence[Mapping[str, Any]],
    registry: O.ExactPolicyRegistry,
    cpu_device: Any,
    *,
    abort_check: Callable[[], None] | None = None,
) -> tuple[dict[tuple[int, int], Any], dict[tuple[int, int], str], list[tuple[int, int]]]:
    sessions: dict[tuple[int, int], Any] = {}
    policies: dict[tuple[int, int], str] = {}
    parent_slots = []
    try:
        if abort_check is not None:
            abort_check()
        for lane_index, lane in enumerate(lanes):
            for seat, policy_id in enumerate(lane["policies_by_seat"]):
                if abort_check is not None:
                    abort_check()
                slot = (lane_index, seat)
                if policy_id == "lg45-parent":
                    parent_slots.append(slot)
                    continue
                with jax.default_device(cpu_device):
                    sessions[slot] = registry.open_session(
                        policy_id,
                        seat=seat,
                        grid_dims=GRID_DIMS,
                        seed=O._session_seed(
                            lane["sticky_identity_sha256"],
                            lane["matched_member"],
                            seat,
                        ),
                    )
                policies[slot] = policy_id
                if abort_check is not None:
                    abort_check()
    except BaseException:
        _close_public_sessions(sessions, policies)
        raise
    return sessions, policies, parent_slots


def _run_wave_once(
    manifest: Mapping[str, Any],
    wave: Mapping[str, Any],
    boards: MaterializedBoards,
    registry: O.ExactPolicyRegistry,
    compiled_parent: B.CompiledParentBatch,
    *,
    cpu_device: Any,
    executor: ThreadPoolExecutor,
    task_tracker: HostTaskTracker,
    parent_dispatcher: SerializedParentB16Dispatcher,
    script_dispatcher: SerializedScriptKernelDispatcher,
    cancel_event: threading.Event | None = None,
    abort_check: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Run one physical wave; all external sessions and parent carries are fresh."""

    def check_abort() -> None:
        if cancel_event is not None and cancel_event.is_set():
            raise ProductionRehearsalError("parallel wave pass was cancelled")
        if abort_check is not None:
            abort_check()

    check_abort()
    lanes = _game_lanes(manifest, wave, boards)
    states = [lane["initial_state"] for lane in lanes]
    sessions, external_policies, parent_slots = _open_external_sessions(
        lanes, registry, cpu_device, abort_check=check_abort
    )
    parent: ParentB16Wave | None = None
    actions_by_turn: list[np.ndarray] = []
    lane_ledgers = [_new_build_ledger() for _ in lanes]
    policy_ledgers: dict[str, dict[str, Any]] = {}
    external_latencies: dict[str, list[float]] = {}
    overlap_seconds = 0.0
    overlap_turns = 0
    engine_illegal = 0
    started_wave = time.perf_counter()
    shutdown = None

    try:
        check_abort()
        if len(parent_slots) != wave["parent_batch_size"]:
            raise ProductionRehearsalError("runtime parent slot count changed")
        parent = (
            None
            if not parent_slots
            else ParentB16Wave(
                compiled_parent,
                parent_slots,
                dispatcher=parent_dispatcher,
                wave_id=wave["wave_id"],
            )
        )
        for _ in range(manifest["max_turns"]):
            check_abort()
            if any(int(state.winner) >= 0 for state in states):
                break
            frame_futures = _submit_tracked(
                executor,
                task_tracker,
                (
                    (
                        _public_frames_for_lane,
                        (lane_index, state, cpu_device),
                    )
                    for lane_index, state in enumerate(states)
                ),
            )
            frame_results = _resolve_all(frame_futures)
            frames: dict[tuple[int, int], W.WireFrame] = {}
            for expected_index, frame_result in enumerate(frame_results):
                lane_index, pair = frame_result
                if lane_index != expected_index or len(pair) != 2:
                    raise ProductionRehearsalError(
                        "public-frame lane result order changed"
                    )
                frames[(lane_index, 0)] = pair[0]
                frames[(lane_index, 1)] = pair[1]
            actor_slots = tuple(sessions)
            actor_futures = _submit_tracked(
                executor,
                task_tracker,
                (
                    (
                        _call_public_session,
                        (
                            sessions[slot],
                            frames[slot],
                            cpu_device,
                            script_dispatcher,
                        ),
                    )
                    for slot in actor_slots
                ),
            )
            parent_started = time.perf_counter()
            try:
                parent_actions = (
                    {}
                    if parent is None
                    else parent.act(
                        {slot: frames[slot] for slot in parent_slots},
                        wave_id=wave["wave_id"],
                    )
                )
            except BaseException:
                _cancel_and_drain(actor_futures)
                raise
            parent_finished = time.perf_counter()
            actor_results = _resolve_all(actor_futures)
            actions: dict[
                tuple[int, int], tuple[int, int, int, int, int]
            ] = dict(parent_actions)
            intervals = []
            for slot, actor_result in zip(actor_slots, actor_results, strict=True):
                action, started, finished = actor_result
                actions[slot] = action
                intervals.append((started, finished))
                policy = external_policies[slot]
                external_latencies.setdefault(policy, []).append(finished - started)
            expected_slots = {
                (lane_index, seat)
                for lane_index in range(len(lanes))
                for seat in (0, 1)
            }
            if set(actions) != expected_slots:
                raise ProductionRehearsalError("actor reply slot set changed")
            if parent is not None and intervals:
                external_start = min(item[0] for item in intervals)
                external_finish = max(item[1] for item in intervals)
                overlap = max(
                    0.0,
                    min(parent_finished, external_finish)
                    - max(parent_started, external_start),
                )
                overlap_seconds += overlap
                overlap_turns += int(overlap > 0.0)
            lane_futures = _submit_tracked(
                executor,
                task_tracker,
                (
                    (
                        _advance_lane,
                        (
                            lane_index,
                            lane,
                            state,
                            (
                                actions[(lane_index, 0)],
                                actions[(lane_index, 1)],
                            ),
                            cpu_device,
                        ),
                    )
                    for lane_index, (lane, state) in enumerate(
                        zip(lanes, states, strict=True)
                    )
                ),
            )
            advances = _resolve_all(lane_futures)
            turn_actions = np.empty((len(lanes), 2, 5), dtype=np.int32)
            next_states: list[GameState] = []
            for expected_index, advance in enumerate(advances):
                if not isinstance(advance, LaneAdvance) or advance.lane_index != expected_index:
                    raise ProductionRehearsalError("lane advance result order changed")
                next_states.append(advance.next_state)
                for seat, action in enumerate(advance.actions):
                    turn_actions[expected_index, seat] = action
                    eligible, options = advance.build_counts[seat]
                    policy_id = lanes[expected_index]["policies_by_seat"][seat]
                    ledger = policy_ledgers.setdefault(policy_id, _new_build_ledger())
                    _record_actor_turn(ledger, action, eligible, options)
                    _record_actor_turn(
                        lane_ledgers[expected_index], action, eligible, options
                    )
            states = next_states
            actions_by_turn.append(turn_actions)
            del (
                actor_futures,
                actor_results,
                advances,
                frame_futures,
                frame_results,
                frames,
                lane_futures,
            )
    finally:
        shutdown = _close_public_sessions(sessions, external_policies)
    if not actions_by_turn:
        raise ProductionRehearsalError("wave produced zero exact turns")
    action_array = np.stack(actions_by_turn)
    member_results = []
    matchup_ledgers: dict[str, dict[str, Any]] = {}
    stratum_ledgers: dict[str, dict[str, Any]] = {}
    for lane_index, (lane, final_state) in enumerate(zip(lanes, states, strict=True)):
        joint = [
            joint_action_sha256(
                tuple(tuple(int(value) for value in action) for action in row)
            )
            for row in action_array[:, lane_index]
        ]
        member_ledger = lane_ledgers[lane_index]
        matchup_key = f"{lane['phase']}:{lane['matchup_id']}"
        matchup = matchup_ledgers.setdefault(matchup_key, _new_build_ledger())
        _add_build_ledger(matchup, member_ledger)
        stratum = stratum_ledgers.setdefault(lane["stratum"], _new_build_ledger())
        _add_build_ledger(stratum, member_ledger)
        member_results.append(
            {
                "action_trace_sha256": action_trace_sha256(joint),
                "board_canonical_sha256": lane["board"]["board_canonical_sha256"],
                "final_state_sha256": game_state_sha256(final_state),
                "game_id": lane["game_id"],
                "matched_member": lane["matched_member"],
                "policies_by_seat": list(lane["policies_by_seat"]),
                "rehearsal_group_ordinal": lane["rehearsal_group_ordinal"],
                "turns": int(action_array.shape[0]),
                "winner": int(final_state.winner),
            }
        )
    deterministic = {
        "action_payload_sha256": hashlib.sha256(
            action_array.tobytes(order="C")
        ).hexdigest(),
        "member_results": member_results,
        "parent_final_carry_sha256": None if parent is None else parent.carry_sha256(),
        "policy_build_ledgers": policy_ledgers,
        "turns": int(action_array.shape[0]),
        "wave_id": wave["wave_id"],
    }
    return {
        "deterministic": deterministic,
        "engine_illegal_actions": engine_illegal,
        "external_latency": {
            policy: _latency_summary(values)
            for policy, values in sorted(external_latencies.items())
        },
        "matchup_action_ledgers": matchup_ledgers,
        "parent_latency": (
            _latency_summary([])
            if parent is None
            else _latency_summary(parent.latencies)
        ),
        "parent_nonfinite_outputs": 0 if parent is None else parent.nonfinite,
        "parent_selector_illegal_actions": 0 if parent is None else parent.illegal,
        "protocol_faults": 0,
        "forfeits": 0,
        "gpu_cpu_overlap_seconds": overlap_seconds,
        "gpu_cpu_overlap_turns": overlap_turns,
        "session_shutdown": shutdown,
        "stratum_action_ledgers": stratum_ledgers,
        "terminal_games": sum(int(state.winner) >= 0 for state in states),
        "wall_seconds": time.perf_counter() - started_wave,
    }


def _warm_parent_b16(
    manifest: Mapping[str, Any],
    boards: MaterializedBoards,
    compiled_parent: B.CompiledParentBatch,
    *,
    cpu_device: Any,
    parent_dispatcher: SerializedParentB16Dispatcher,
) -> dict[str, Any]:
    """Compile initialize/update before native 150ms deadline windows begin."""

    wave = next(
        item for item in manifest["waves"] if item["wave_id"] == "mixed-parent-native"
    )
    lanes = _game_lanes(manifest, wave, boards)
    slots = [
        (lane_index, seat)
        for lane_index, lane in enumerate(lanes)
        for seat, policy_id in enumerate(lane["policies_by_seat"])
        if policy_id == "lg45-parent"
    ]
    parent = ParentB16Wave(
        compiled_parent,
        slots,
        dispatcher=parent_dispatcher,
        wave_id=wave["wave_id"],
    )
    states = [lane["initial_state"] for lane in lanes]
    first_frames = {
        slot: _public_frame(states[slot[0]], slot[1], cpu_device) for slot in slots
    }
    first_actions = parent.act(first_frames, wave_id=wave["wave_id"])
    pass_actions = jnp.asarray(((1, 0, 0, 0, 0), (1, 0, 0, 0, 0)), dtype=jnp.int32)
    next_states = []
    for state in states:
        with jax.default_device(cpu_device):
            next_state, _ = _exact_step(state, pass_actions)
            jax.block_until_ready(next_state.time)
        next_states.append(next_state)
    second_frames = {
        slot: _public_frame(next_states[slot[0]], slot[1], cpu_device)
        for slot in slots
    }
    second_actions = parent.act(second_frames, wave_id=wave["wave_id"])
    return {
        "action_sha256": identity_sha256(
            {
                "turn0": [list(first_actions[slot]) for slot in slots],
                "turn1": [list(second_actions[slot]) for slot in slots],
            }
        ),
        "compile_initialize_seconds": parent.latencies[0],
        "compile_update_seconds": parent.latencies[1],
        "final_carry_sha256": parent.carry_sha256(),
        "parent_sessions": len(slots),
        "public_frames_only": True,
    }


def _warm_cpu_lane_kernels(
    manifest: Mapping[str, Any],
    boards: MaterializedBoards,
    *,
    cpu_device: Any,
) -> dict[str, Any]:
    """Compile public-frame/build/transition kernels before host concurrency."""

    wave = manifest["waves"][0]
    lane = _game_lanes(manifest, wave, boards)[0]
    state = lane["initial_state"]
    started = time.perf_counter()
    lane_index, frames = _public_frames_for_lane(0, state, cpu_device)
    canonical_pass = (1, 0, 0, 0, 0)
    advanced = _advance_lane(
        lane_index,
        lane,
        state,
        (canonical_pass, canonical_pass),
        cpu_device,
    )
    if lane_index != 0 or len(frames) != 2 or advanced.lane_index != 0:
        raise ProductionRehearsalError("CPU lane-kernel warmup ABI changed")
    return {
        "initial_state_sha256": game_state_sha256(state),
        "next_state_sha256": game_state_sha256(advanced.next_state),
        "public_frame_count": len(frames),
        "seconds": time.perf_counter() - started,
        "single_threaded_before_executor": True,
    }


def _warm_script_kernels(
    manifest: Mapping[str, Any],
    boards: MaterializedBoards,
    dispatcher: SerializedScriptKernelDispatcher,
    *,
    cpu_device: Any,
) -> dict[str, Any]:
    """Lower the two fixed-21x21 script executables before the shared pool."""

    waves = [wave for wave in manifest["waves"] if wave["wave_id"] == "mixed-scripts"]
    if len(waves) != 1:
        raise ProductionRehearsalError("exact mixed-script warmup wave changed")
    lane = _game_lanes(manifest, waves[0], boards)[0]
    frame = _public_frame(lane["initial_state"], 0, cpu_device)
    return dispatcher.prewarm(frame)


def _commit_wave(cursor: RehearsalCursor, wave: Mapping[str, Any]) -> None:
    for ordinal in wave["group_ordinals"]:
        current = cursor.current()
        if current is None or current["rehearsal_group_ordinal"] != ordinal:
            raise ProductionRehearsalError("wave execution/cursor order diverged")
        cursor.commit(current["source_group"]["sticky_identity_sha256"])


def _run_pass(
    manifest: Mapping[str, Any],
    boards: MaterializedBoards,
    registry: O.ExactPolicyRegistry,
    compiled_parent: B.CompiledParentBatch,
    *,
    cpu_device: Any,
    exercise_resume: bool,
    executor: ThreadPoolExecutor,
    task_tracker: HostTaskTracker,
    parent_dispatcher: SerializedParentB16Dispatcher,
    script_dispatcher: SerializedScriptKernelDispatcher,
    cpu_workers: int,
    max_inflight_waves: int = DEFAULT_MAX_INFLIGHT_WAVES,
    abort_check: Callable[[], None] | None = None,
    progress_callback: Callable[[Mapping[str, Any]], None] | None = None,
    initial_progress: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    if cpu_workers not in CPU_WORKER_CHOICES or type(cpu_workers) is not int:
        raise ValueError(f"cpu_workers must be one of {CPU_WORKER_CHOICES}")
    if task_tracker.max_workers != cpu_workers:
        raise ProductionRehearsalError("executor/task-tracker worker identity changed")
    if (
        type(max_inflight_waves) is not int
        or not 1 <= max_inflight_waves <= MAX_INFLIGHT_WAVES
    ):
        raise ValueError(
            f"max_inflight_waves must be an integer in 1..{MAX_INFLIGHT_WAVES}"
        )
    pass_name = "primary" if exercise_resume else "replay"
    if initial_progress is None:
        cursor = RehearsalCursor(manifest)
        results: list[dict[str, Any]] = []
        resume = None
    else:
        _pass_progress_record(pass_name, manifest, initial_progress)
        cursor = RehearsalCursor(
            manifest, snapshot=initial_progress["complete_cursor"]
        )
        results = copy.deepcopy(initial_progress["waves"])
        resume = copy.deepcopy(initial_progress["restart_resume"])
    start_index = len(results)
    cancel_event = threading.Event()
    completion_order: list[str] = []
    peak_buffered_waves = 0
    submitted_waves = 0
    submitted_tasks_before = task_tracker.telemetry()["submitted_tasks"]
    waves = list(manifest["waves"])

    def execute(index: int) -> dict[str, Any]:
        if cancel_event.is_set():
            raise ProductionRehearsalError("parallel wave pass was cancelled")
        return _run_wave_once(
            manifest,
            waves[index],
            boards,
            registry,
            compiled_parent,
            cpu_device=cpu_device,
            executor=executor,
            task_tracker=task_tracker,
            parent_dispatcher=parent_dispatcher,
            script_dispatcher=script_dispatcher,
            cancel_event=cancel_event,
            abort_check=abort_check,
        )

    def commit_result(index: int, result: dict[str, Any]) -> None:
        nonlocal cursor, resume
        wave = waves[index]
        current = cursor.current()
        if (
            current is None
            or current["rehearsal_group_ordinal"] != wave["group_ordinals"][0]
        ):
            raise ProductionRehearsalError("wave does not begin at current group")
        results.append(result)
        _commit_wave(cursor, wave)
        if exercise_resume and wave["wave_id"] == "mixed-scripts":
            before = cursor.snapshot()
            restored = RehearsalCursor(manifest, snapshot=before)
            if restored.snapshot() != before:
                raise ProductionRehearsalError("restart/resume snapshot changed")
            next_group = restored.current()
            if (
                next_group is None
                or next_group["source_group"]["phase"] != "natural-calibration"
            ):
                raise ProductionRehearsalError("resume did not preserve calibration-last")
            cursor = restored
            resume = {
                "mixed_groups_committed": cursor.cursor,
                "snapshot": before,
                "restored_next_group_ordinal": next_group[
                    "rehearsal_group_ordinal"
                ],
            }
        if progress_callback is not None:
            progress_callback(
                {
                    "complete_cursor": cursor.snapshot(),
                    "restart_resume": copy.deepcopy(resume),
                    "waves": copy.deepcopy(results),
                }
            )
        gc.collect()

    if cpu_workers == 1:
        for index in range(start_index, len(waves)):
            result = execute(index)
            completion_order.append(waves[index]["wave_id"])
            submitted_waves += 1
            peak_buffered_waves = 1
            commit_result(index, result)
    else:
        effective_inflight = min(max_inflight_waves, cpu_workers - 1)
        pending: dict[int, Future[Any]] = {}
        completed: dict[int, dict[str, Any]] = {}
        next_submit = start_index
        next_commit = start_index
        try:
            while next_commit < len(waves):
                while (
                    next_submit < len(waves)
                    and len(pending) + len(completed) < effective_inflight
                ):
                    if exercise_resume and next_submit >= 6 and next_commit < 6:
                        break
                    pending[next_submit] = task_tracker.submit(
                        executor, execute, next_submit
                    )
                    next_submit += 1
                    submitted_waves += 1
                    peak_buffered_waves = max(
                        peak_buffered_waves, len(pending) + len(completed)
                    )
                if not pending:
                    raise ProductionRehearsalError(
                        "ordered wave scheduler reached an empty pending set"
                    )
                done, _ = wait(tuple(pending.values()), return_when=FIRST_COMPLETED)
                done_indices = sorted(
                    index for index, future in pending.items() if future in done
                )
                for index in done_indices:
                    future = pending.pop(index)
                    completed[index] = future.result()
                    completion_order.append(waves[index]["wave_id"])
                    del future
                while next_commit in completed:
                    result = completed.pop(next_commit)
                    commit_result(next_commit, result)
                    del result
                    next_commit += 1
        except BaseException:
            cancel_event.set()
            for future in pending.values():
                future.cancel()
            for future in pending.values():
                try:
                    future.result()
                except BaseException:
                    pass
            raise
    if cursor.current() is not None or cursor.cursor != GROUP_COUNT:
        raise ProductionRehearsalError("rehearsal cursor did not complete")
    if exercise_resume and resume is None:
        raise ProductionRehearsalError("restart/resume boundary was not exercised")
    return {
        "complete_cursor": cursor.snapshot(),
        "parallelism": {
            "completion_order": completion_order,
            "cpu_workers": cpu_workers,
            "max_inflight_waves": 1 if cpu_workers == 1 else effective_inflight,
            "ordered_commit": True,
            "peak_buffered_waves": peak_buffered_waves,
            "resumed_waves": start_index,
            "submitted_host_tasks": (
                task_tracker.telemetry()["submitted_tasks"] - submitted_tasks_before
            ),
            "submitted_waves": submitted_waves,
        },
        "restart_resume": resume,
        "waves": results,
    }


def _aggregate_qa(
    manifest: Mapping[str, Any], primary: Mapping[str, Any]
) -> dict[str, Any]:
    policy: dict[str, dict[str, Any]] = {}
    matchup: dict[str, dict[str, Any]] = {}
    stratum: dict[str, dict[str, Any]] = {}
    totals = _new_build_ledger()
    for wave in primary["waves"]:
        for policy_id, ledger in wave["deterministic"]["policy_build_ledgers"].items():
            _add_build_ledger(policy.setdefault(policy_id, _new_build_ledger()), ledger)
        for matchup_id, ledger in wave["matchup_action_ledgers"].items():
            _add_build_ledger(matchup.setdefault(matchup_id, _new_build_ledger()), ledger)
        for name, ledger in wave["stratum_action_ledgers"].items():
            _add_build_ledger(stratum.setdefault(name, _new_build_ledger()), ledger)
    for ledger in policy.values():
        _add_build_ledger(totals, ledger)
    expected_actor_turns = sum(
        wave["deterministic"]["turns"]
        * 2
        * len(wave["deterministic"]["member_results"])
        for wave in primary["waves"]
    )
    if totals["actor_turns"] != expected_actor_turns:
        raise ProductionRehearsalError("QA actor-turn ledger does not conserve")
    matchup_total = _new_build_ledger()
    for ledger in matchup.values():
        _add_build_ledger(matchup_total, ledger)
    stratum_total = _new_build_ledger()
    for ledger in stratum.values():
        _add_build_ledger(stratum_total, ledger)
    if matchup_total != totals or stratum_total != totals:
        raise ProductionRehearsalError("matchup/stratum QA ledgers do not conserve")
    matchup_group_counts: dict[str, int] = {}
    for wrapper in manifest["groups"]:
        group = wrapper["source_group"]
        key = f"{group['phase']}:{group['matchup_id']}"
        matchup_group_counts[key] = matchup_group_counts.get(key, 0) + 1
    return {
        "build_ledger": totals,
        "engine_illegal_actions": sum(
            wave["engine_illegal_actions"] for wave in primary["waves"]
        ),
        "forfeits": sum(wave["forfeits"] for wave in primary["waves"]),
        "matchup_build_ledgers": matchup,
        "matchup_group_counts": matchup_group_counts,
        "parent_nonfinite_outputs": sum(
            wave["parent_nonfinite_outputs"] for wave in primary["waves"]
        ),
        "parent_selector_illegal_actions": sum(
            wave["parent_selector_illegal_actions"] for wave in primary["waves"]
        ),
        "policy_build_ledgers": policy,
        "protocol_faults": sum(
            wave["protocol_faults"] for wave in primary["waves"]
        ),
        "stratum_build_ledgers": stratum,
        "stratum_group_counts": {"natural_train": GROUP_COUNT},
        "terminal_games": sum(wave["terminal_games"] for wave in primary["waves"]),
    }


def _exact_replay_gate(
    primary: Mapping[str, Any], replay: Mapping[str, Any]
) -> dict[str, Any]:
    if len(primary["waves"]) != len(replay["waves"]):
        raise ProductionRehearsalError("replay wave cardinality changed")
    rows = []
    for first, second in zip(primary["waves"], replay["waves"], strict=True):
        equal = first["deterministic"] == second["deterministic"]
        rows.append(
            {
                "action_carry_state_and_ledger_equal": equal,
                "primary_action_payload_sha256": first["deterministic"][
                    "action_payload_sha256"
                ],
                "replay_action_payload_sha256": second["deterministic"][
                    "action_payload_sha256"
                ],
                "wave_id": first["deterministic"]["wave_id"],
            }
        )
        if not equal:
            raise ProductionRehearsalError(
                f"exact replay mismatch in {first['deterministic']['wave_id']}"
            )
    return {
        "all_waves_exact": True,
        "fresh_sessions_and_parent_carries_on_replay": True,
        "rows": rows,
    }


def _write_new_json(path: Path, value: Mapping[str, Any]) -> None:
    if path.exists() or path.is_symlink():
        raise ProductionRehearsalError(f"refusing to overwrite {path}")
    try:
        with path.open("xb") as handle:
            handle.write(canonical_json(value) + b"\n")
            handle.flush()
            os.fsync(handle.fileno())
    except OSError as error:
        raise ProductionRehearsalError(f"cannot write {path}") from error


def _pass_progress_record(
    pass_name: str,
    manifest: Mapping[str, Any],
    state: Mapping[str, Any],
) -> dict[str, Any]:
    if pass_name not in ("primary", "replay"):
        raise ValueError("pass_name must be primary or replay")
    if set(state) != {"complete_cursor", "restart_resume", "waves"}:
        raise ProductionRehearsalError("pass progress state fields changed")
    waves = copy.deepcopy(state["waves"])
    if not isinstance(waves, list) or len(waves) > len(manifest["waves"]):
        raise ProductionRehearsalError("pass progress wave cardinality changed")
    for index, result in enumerate(waves):
        if (
            not isinstance(result, Mapping)
            or result.get("deterministic", {}).get("wave_id")
            != manifest["waves"][index]["wave_id"]
        ):
            raise ProductionRehearsalError("pass progress wave prefix changed")
    cursor = RehearsalCursor(manifest, snapshot=state["complete_cursor"])
    expected_cursor = sum(
        len(wave["group_ordinals"])
        for wave in manifest["waves"][: len(waves)]
    )
    if cursor.cursor != expected_cursor:
        raise ProductionRehearsalError("pass progress cursor/wave prefix diverged")
    restart_resume = copy.deepcopy(state["restart_resume"])
    if pass_name == "replay" and restart_resume is not None:
        raise ProductionRehearsalError("replay progress contains a resume fence")
    if pass_name == "primary":
        if len(waves) < 6 and restart_resume is not None:
            raise ProductionRehearsalError("primary resume fence appeared too early")
        if len(waves) >= 6 and not isinstance(restart_resume, Mapping):
            raise ProductionRehearsalError("primary resume fence is absent")
        if len(waves) >= 6:
            if set(restart_resume) != {
                "mixed_groups_committed",
                "restored_next_group_ordinal",
                "snapshot",
            }:
                raise ProductionRehearsalError("primary resume fence fields changed")
            boundary = RehearsalCursor(
                manifest, snapshot=restart_resume["snapshot"]
            )
            next_group = boundary.current()
            if (
                boundary.cursor != 28
                or restart_resume["mixed_groups_committed"] != 28
                or restart_resume["restored_next_group_ordinal"] != 29
                or next_group is None
                or next_group["rehearsal_group_ordinal"] != 29
                or next_group["source_group"]["phase"] != "natural-calibration"
            ):
                raise ProductionRehearsalError("primary resume fence content changed")
    payload = {
        "completed_waves": len(waves),
        "cursor": cursor.snapshot(),
        "format": PROGRESS_FORMAT,
        "go_for_bulk_generation": False,
        "manifest_sha256": manifest["manifest_sha256"],
        "pass_name": pass_name,
        "production_ready": False,
        "restart_resume": restart_resume,
        "version": VERSION,
        "wave_results": waves,
    }
    return {**payload, "progress_sha256": identity_sha256(payload)}


def _validate_pass_progress(
    record: Mapping[str, Any],
    pass_name: str,
    manifest: Mapping[str, Any],
) -> dict[str, Any]:
    if not isinstance(record, Mapping):
        raise ProductionRehearsalError("pass progress must be a mapping")
    payload = copy.deepcopy(dict(record))
    digest = payload.pop("progress_sha256", None)
    if type(digest) is not str or digest != identity_sha256(payload):
        raise ProductionRehearsalError("pass progress hash mismatch")
    if (
        record.get("format") != PROGRESS_FORMAT
        or record.get("version") != VERSION
        or record.get("manifest_sha256") != manifest["manifest_sha256"]
        or record.get("pass_name") != pass_name
        or record.get("production_ready") is not False
        or record.get("go_for_bulk_generation") is not False
    ):
        raise ProductionRehearsalError("pass progress identity/readiness changed")
    state = {
        "complete_cursor": copy.deepcopy(record.get("cursor")),
        "restart_resume": copy.deepcopy(record.get("restart_resume")),
        "waves": copy.deepcopy(record.get("wave_results")),
    }
    expected = _pass_progress_record(pass_name, manifest, state)
    if dict(record) != expected or record.get("completed_waves") != len(state["waves"]):
        raise ProductionRehearsalError("pass progress canonical content changed")
    return state


def _write_pass_progress(
    directory: Path,
    pass_name: str,
    manifest: Mapping[str, Any],
    state: Mapping[str, Any],
) -> Path:
    if directory.is_symlink() or not directory.is_dir():
        raise ProductionRehearsalError("progress directory is absent or unsafe")
    record = _pass_progress_record(pass_name, manifest, state)
    completed = record["completed_waves"]
    if completed < 1:
        raise ProductionRehearsalError("refusing to journal zero completed waves")
    path = directory / f"{pass_name}-wave-{completed:02d}.json"
    _write_new_json(path, record)
    try:
        descriptor = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    except OSError as error:
        raise ProductionRehearsalError("cannot fsync progress directory") from error
    return path


def _load_pass_progress(
    directory: Path,
    pass_name: str,
    manifest: Mapping[str, Any],
) -> dict[str, Any] | None:
    if directory.is_symlink() or not directory.is_dir():
        raise ProductionRehearsalError("progress directory is absent or unsafe")
    allowed_prefixes = ("primary-wave-", "replay-wave-")
    indexed: dict[int, Path] = {}
    for path in directory.iterdir():
        if path.is_symlink() or not path.is_file():
            raise ProductionRehearsalError("progress entry is not a regular file")
        if not path.name.startswith(allowed_prefixes) or not path.name.endswith(".json"):
            raise ProductionRehearsalError("unexpected progress journal entry")
        stem = path.name.removesuffix(".json")
        prefix, _, ordinal_text = stem.rpartition("-")
        if prefix != f"{pass_name}-wave":
            continue
        if len(ordinal_text) != 2 or not ordinal_text.isdigit():
            raise ProductionRehearsalError("invalid progress journal ordinal")
        ordinal = int(ordinal_text)
        if not 1 <= ordinal <= len(manifest["waves"]) or ordinal in indexed:
            raise ProductionRehearsalError("progress journal ordinal changed")
        indexed[ordinal] = path
    if not indexed:
        return None
    if sorted(indexed) != list(range(1, max(indexed) + 1)):
        raise ProductionRehearsalError("progress journal has a gap")
    previous: dict[str, Any] | None = None
    for ordinal in sorted(indexed):
        state = _validate_pass_progress(
            _strict_json(indexed[ordinal]), pass_name, manifest
        )
        if len(state["waves"]) != ordinal:
            raise ProductionRehearsalError("progress filename/content diverged")
        if previous is not None and state["waves"][:-1] != previous["waves"]:
            raise ProductionRehearsalError("progress journal rewrote its prefix")
        previous = state
    return previous


def _write_failure_attempt(
    destination: Path, failure: Mapping[str, Any]
) -> Path:
    directory = destination / "failures"
    if directory.exists():
        if directory.is_symlink() or not directory.is_dir():
            raise ProductionRehearsalError("failure directory is unsafe")
    else:
        directory.mkdir(mode=0o700)
    existing = sorted(directory.iterdir())
    expected_names = [f"attempt-{index:04d}.json" for index in range(1, len(existing) + 1)]
    if any(path.is_symlink() or not path.is_file() for path in existing) or [
        path.name for path in existing
    ] != expected_names:
        raise ProductionRehearsalError("failure attempt history is not contiguous")
    path = directory / f"attempt-{len(existing) + 1:04d}.json"
    _write_new_json(path, failure)
    descriptor = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    return path


def _rehearsal_source_identity(repository: Path) -> dict[str, Any]:
    names = (
        "training/lg45/production_rollout_rehearsal.py",
        "scripts/lg45_rehearse_production_v1.py",
    )
    files = {}
    for relative in names:
        path = repository / relative
        if path.is_symlink() or not path.is_file():
            raise ProductionRehearsalError(f"rehearsal source is absent: {relative}")
        files[relative] = CF.file_sha256(path)
    value = {"algorithm": "sha256", "files": files}
    return {**value, "source_sha256": identity_sha256(value)}


def _validate_resume_plan(
    existing: Mapping[str, Any], candidate: Mapping[str, Any]
) -> dict[str, Any]:
    if not isinstance(existing, Mapping):
        raise ProductionRehearsalError("resume plan must be a mapping")
    payload = copy.deepcopy(dict(existing))
    digest = payload.pop("plan_sha256", None)
    if type(digest) is not str or digest != identity_sha256(payload):
        raise ProductionRehearsalError("resume plan hash mismatch")
    if set(existing) != set(candidate):
        raise ProductionRehearsalError("resume plan fields changed")
    for name in candidate:
        if name in ("gpu_process_baseline_mib", "plan_sha256"):
            continue
        if existing.get(name) != candidate.get(name):
            raise ProductionRehearsalError(f"resume plan changed at {name}")
    baseline = existing.get("gpu_process_baseline_mib")
    if not isinstance(baseline, Mapping) or any(
        type(pid) is not str
        or not pid.isdigit()
        or type(memory) is not int
        or memory < 0
        for pid, memory in baseline.items()
    ):
        raise ProductionRehearsalError("resume GPU baseline is invalid")
    return copy.deepcopy(dict(existing))


def run_rehearsal(
    repository: str | os.PathLike[str],
    output: str | os.PathLike[str],
    *,
    max_turns: int = DEFAULT_MAX_TURNS,
    cpu_workers: int = DEFAULT_CPU_WORKERS,
    max_inflight_waves: int = DEFAULT_MAX_INFLIGHT_WAVES,
    resume: bool = False,
) -> dict[str, Any]:
    """Perform the single bounded rehearsal and write its nonproduction artifact."""

    if cpu_workers not in CPU_WORKER_CHOICES or type(cpu_workers) is not int:
        raise ValueError(f"cpu_workers must be one of {CPU_WORKER_CHOICES}")
    if cpu_workers > len(os.sched_getaffinity(0)):
        raise ProductionRehearsalError(
            "requested CPU workers exceed the process affinity"
        )
    if (
        type(max_inflight_waves) is not int
        or not 1 <= max_inflight_waves <= MAX_INFLIGHT_WAVES
    ):
        raise ValueError(
            f"max_inflight_waves must be an integer in 1..{MAX_INFLIGHT_WAVES}"
        )
    root = Path(repository).resolve()
    destination = Path(output).resolve()
    if type(resume) is not bool:
        raise TypeError("resume must be bool")
    if destination.is_symlink():
        raise ProductionRehearsalError("rehearsal output must not be a symlink")
    if resume:
        if not destination.is_dir():
            raise ProductionRehearsalError("resume output directory is absent")
        if (destination / "report.json").exists() or (
            destination / "report.json"
        ).is_symlink():
            raise ProductionRehearsalError("completed rehearsal cannot be resumed")
    elif destination.exists():
        raise ProductionRehearsalError("rehearsal output must not already exist")
    if destination.parent.is_symlink() or not destination.parent.is_dir():
        raise ProductionRehearsalError("rehearsal output parent is absent or unsafe")
    initial_disk = shutil.disk_usage(destination.parent)
    if initial_disk.free < MIN_FREE_DISK_BYTES:
        raise ProductionRehearsalError("less than 5 GiB is free before rehearsal")
    expected_python = R.expected_python(root).resolve()
    if Path(os.sys.executable).resolve() != expected_python:
        raise ProductionRehearsalError("rehearsal is not running under .venv-train")
    required_environment = {
        "CUDA_VISIBLE_DEVICES": "0",
        "JAX_PLATFORMS": "cuda,cpu",
        "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
    }
    if any(os.environ.get(name) != value for name, value in required_environment.items()):
        raise ProductionRehearsalError("rehearsal CUDA/JAX environment is not frozen")
    authentication = authenticate_rehearsal_inputs(root)
    manifest = build_rehearsal_manifest(max_turns=max_turns)
    cpu_devices = jax.devices("cpu")
    if len(cpu_devices) != 1:
        raise ProductionRehearsalError("rehearsal requires exactly one CPU backend")
    cpu_device = cpu_devices[0]
    host_started_wall = time.perf_counter()
    host_started_cpu = time.process_time()
    usage_self_before = resource.getrusage(resource.RUSAGE_SELF)
    usage_children_before = resource.getrusage(resource.RUSAGE_CHILDREN)
    host_monitor = HostResourceMonitor(destination.parent)
    gpu_monitor = None
    host_telemetry = None
    gpu_telemetry = None
    destination_created = resume
    try:
        host_monitor.start()
        host_monitor.raise_if_failed()
        boards = materialize_boards(manifest, cpu_device=cpu_device)
        host_monitor.raise_if_failed()
        with tempfile.TemporaryDirectory(
            prefix="lg45-production-v1-rehearsal-", dir="/tmp"
        ) as temporary:
            build_root = Path(temporary)
            prepared = {}
            for policy_id in ("run3", "a9", "run42"):
                host_monitor.raise_if_failed()
                prepared[policy_id] = A.prepare_native_policy(
                    root, policy_id, build_root / policy_id
                )
                host_monitor.raise_if_failed()
            registry = O.ExactPolicyRegistry(prepared_native=prepared)
            host_monitor.raise_if_failed()
            gpu_process_baseline = _require_no_foreign_gpu_processes()
            host_monitor.raise_if_failed()
            params, _, parent_summary, gpu_device = B.load_parent(root, platform="gpu")
            host_monitor.raise_if_failed()
            compiled = B.CompiledParentBatch(
                params, batch_size=PARENT_BATCH_SIZE, device=gpu_device
            )
            parent_dispatcher = SerializedParentB16Dispatcher(compiled)
            script_dispatcher = SerializedScriptKernelDispatcher(cpu_device)
            task_tracker = HostTaskTracker(cpu_workers)
            candidate_plan = {
                "authentication": authentication,
                "board_descriptors": {
                    key: dict(value) for key, value in boards.descriptors.items()
                },
                "bulk_output_performed": False,
                "environment": required_environment,
                "execution_contract": {
                    "cpu_worker_choices": list(CPU_WORKER_CHOICES),
                    "cpu_workers": cpu_workers,
                    "max_inflight_waves": max_inflight_waves,
                    "one_shared_executor": True,
                    "ordered_cursor_commit": True,
                    "append_only_fsynced_wave_journal": True,
                    "primary_and_replay_sequential": True,
                    "same_directory_explicit_resume": True,
                    "single_serialized_b16_dispatcher": True,
                    "single_serialized_script_kernel_dispatcher": True,
                    "fixed_21x21_dynamic_dims_script_kernels": True,
                    "compiled_script_kernel_count": 2,
                },
                "go_for_bulk_generation": False,
                "gpu_process_baseline_mib": {
                    str(pid): memory
                    for pid, memory in sorted(gpu_process_baseline.items())
                },
                "manifest": manifest,
                "native_builds": {
                    policy_id: copy.deepcopy(dict(value.manifest))
                    for policy_id, value in prepared.items()
                },
                "parent": parent_summary,
                "production_ready": False,
                "rehearsal_only": True,
                "source": _rehearsal_source_identity(root),
            }
            candidate_plan["plan_sha256"] = identity_sha256(candidate_plan)
            host_monitor.raise_if_failed()
            if resume:
                plan = _validate_resume_plan(
                    _strict_json(destination / "manifest.json"), candidate_plan
                )
            else:
                plan = candidate_plan
                destination.mkdir(mode=0o700)
                destination_created = True
                _write_new_json(destination / "manifest.json", plan)
            progress_directory = destination / "progress"
            failures_directory = destination / "failures"
            if resume:
                if (
                    progress_directory.is_symlink()
                    or not progress_directory.is_dir()
                    or failures_directory.is_symlink()
                    or not failures_directory.is_dir()
                ):
                    raise ProductionRehearsalError(
                        "resume journal/failure directory is absent or unsafe"
                    )
            else:
                progress_directory.mkdir(mode=0o700)
                failures_directory.mkdir(mode=0o700)
            primary_initial = _load_pass_progress(
                progress_directory, "primary", manifest
            )
            replay_initial = _load_pass_progress(
                progress_directory, "replay", manifest
            )
            if replay_initial is not None and (
                primary_initial is None
                or len(primary_initial["waves"]) != len(manifest["waves"])
            ):
                raise ProductionRehearsalError(
                    "replay progress exists before primary completion"
                )
            gpu_monitor = B.GPUMemoryMonitor(interval_seconds=0.1)
            gpu_monitor.start()
            gpu_monitor.mark_inference()
            host_monitor.raise_if_failed()
            cpu_lane_warmup = _warm_cpu_lane_kernels(
                manifest, boards, cpu_device=cpu_device
            )
            script_kernel_warmup = _warm_script_kernels(
                manifest,
                boards,
                script_dispatcher,
                cpu_device=cpu_device,
            )
            parent_warmup = _warm_parent_b16(
                manifest,
                boards,
                compiled,
                cpu_device=cpu_device,
                parent_dispatcher=parent_dispatcher,
            )
            with ThreadPoolExecutor(
                max_workers=cpu_workers,
                thread_name_prefix="lg45-rehearsal",
            ) as executor:
                primary = _run_pass(
                    manifest,
                    boards,
                    registry,
                    compiled,
                    cpu_device=cpu_device,
                    exercise_resume=True,
                    executor=executor,
                    task_tracker=task_tracker,
                    parent_dispatcher=parent_dispatcher,
                    script_dispatcher=script_dispatcher,
                    cpu_workers=cpu_workers,
                    max_inflight_waves=max_inflight_waves,
                    abort_check=host_monitor.raise_if_failed,
                    initial_progress=primary_initial,
                    progress_callback=lambda state: _write_pass_progress(
                        progress_directory, "primary", manifest, state
                    ),
                )
                replay = _run_pass(
                    manifest,
                    boards,
                    registry,
                    compiled,
                    cpu_device=cpu_device,
                    exercise_resume=False,
                    executor=executor,
                    task_tracker=task_tracker,
                    parent_dispatcher=parent_dispatcher,
                    script_dispatcher=script_dispatcher,
                    cpu_workers=cpu_workers,
                    max_inflight_waves=max_inflight_waves,
                    abort_check=host_monitor.raise_if_failed,
                    initial_progress=replay_initial,
                    progress_callback=lambda state: _write_pass_progress(
                        progress_directory, "replay", manifest, state
                    ),
                )
            task_telemetry = task_tracker.telemetry()
            parent_dispatch_telemetry = parent_dispatcher.telemetry()
            script_dispatch_telemetry = script_dispatcher.telemetry()
            if (
                task_telemetry["active_tasks"] != 0
                or task_telemetry["outstanding_tasks"] != 0
                or task_telemetry["maximum_active_tasks"] > cpu_workers
                or parent_dispatch_telemetry["maximum_active_calls"] > 1
                or script_dispatch_telemetry["maximum_active_calls"] > 1
                or script_dispatch_telemetry["compiled_kernel_count"] != 2
                or script_dispatch_telemetry["prewarm_calls"] != 2
                or script_dispatch_telemetry["signature_rejections"] != 0
            ):
                raise ProductionRehearsalError("bounded parallelism telemetry failed")
            host_monitor.raise_if_failed()
            replay_gate = _exact_replay_gate(primary, replay)
            qa = _aggregate_qa(manifest, primary)
            if any(
                qa[name] != 0
                for name in (
                    "engine_illegal_actions",
                    "forfeits",
                    "parent_nonfinite_outputs",
                    "parent_selector_illegal_actions",
                    "protocol_faults",
                )
            ):
                raise ProductionRehearsalError("zero-fault QA gate failed")
            gpu_telemetry = gpu_monitor.stop()
            gpu_monitor = None
        host_telemetry = host_monitor.stop()
        if host_telemetry.get("hard_stop_triggered") is not None:
            raise ProductionRehearsalError(
                "resource hard stop: " + host_telemetry["hard_stop_triggered"]
            )
        usage_self_after = resource.getrusage(resource.RUSAGE_SELF)
        usage_children_after = resource.getrusage(resource.RUSAGE_CHILDREN)
        wall_seconds = time.perf_counter() - host_started_wall
        cpu_seconds = (
            usage_self_after.ru_utime
            + usage_self_after.ru_stime
            - usage_self_before.ru_utime
            - usage_self_before.ru_stime
            + usage_children_after.ru_utime
            + usage_children_after.ru_stime
            - usage_children_before.ru_utime
            - usage_children_before.ru_stime
        )
        report = {
            "artifact_payload_bytes_before_report": sum(
                path.stat().st_size
                for path in destination.rglob("*")
                if path.is_file() and not path.is_symlink()
            ),
            "bulk_output_performed": False,
            "five_million_decision": {
                "decision": "NO-GO",
                "reason": "this bounded nonproduction rehearsal does not authorize the all-dimension production corpus",
                "recoverability_and_admission_gate_excluded": True,
            },
            "format": REPORT_FORMAT,
            "go_for_bulk_generation": False,
            "gpu_cpu_overlap": {
                "seconds": sum(
                    wave["gpu_cpu_overlap_seconds"] for wave in primary["waves"]
                ),
                "turns": sum(
                    wave["gpu_cpu_overlap_turns"] for wave in primary["waves"]
                ),
            },
            "manifest_sha256": manifest["manifest_sha256"],
            "plan_sha256": plan["plan_sha256"],
            "production_dimension_gate": manifest["production_dimension_gate"],
            "production_ready": False,
            "cpu_lane_warmup": cpu_lane_warmup,
            "script_kernel_warmup": script_kernel_warmup,
            "parent_b16_warmup": parent_warmup,
            "parallelism": {
                "executor": task_telemetry,
                "parent_dispatcher": parent_dispatch_telemetry,
                "script_dispatcher": script_dispatch_telemetry,
                "primary": primary["parallelism"],
                "replay": replay["parallelism"],
            },
            "qa": qa,
            "rehearsal_gate_passed": True,
            "rehearsal_only": True,
            "replay": replay_gate,
            "reset_resume": primary["restart_resume"],
            "resume": {
                "explicit_resume_requested": resume,
                "primary_waves_reused": 0 if primary_initial is None else len(primary_initial["waves"]),
                "replay_waves_reused": 0 if replay_initial is None else len(replay_initial["waves"]),
            },
            "resources": {
                "average_utilized_cpu_cores": cpu_seconds / wall_seconds,
                "cpu_seconds": cpu_seconds,
                "gpu": gpu_telemetry,
                "host": host_telemetry,
                "initial_disk_free_bytes": initial_disk.free,
                "process_peak_rss_bytes": int(usage_self_after.ru_maxrss) * 1024,
                "wall_seconds": wall_seconds,
            },
            "version": REPORT_VERSION,
            "wave_results": primary["waves"],
        }
        report["report_sha256"] = identity_sha256(report)
        _write_new_json(destination / "report.json", report)
        return report
    except BaseException as error:
        if gpu_monitor is not None:
            try:
                gpu_telemetry = gpu_monitor.stop()
            except BaseException as monitor_error:
                gpu_telemetry = {
                    "monitor_stop_error": f"{type(monitor_error).__name__}: {monitor_error}"
                }
        try:
            host_telemetry = host_monitor.stop()
        except BaseException as monitor_error:
            host_telemetry = {
                "monitor_stop_error": f"{type(monitor_error).__name__}: {monitor_error}"
            }
        if destination_created:
            failure = {
                "error": f"{type(error).__name__}: {error}",
                "format": REPORT_FORMAT,
                "go_for_bulk_generation": False,
                "gpu": gpu_telemetry,
                "host": host_telemetry,
                "production_ready": False,
                "rehearsal_gate_passed": False,
                "rehearsal_only": True,
                "version": REPORT_VERSION,
            }
            failure["failure_sha256"] = identity_sha256(failure)
            try:
                _write_failure_attempt(destination, failure)
            except BaseException:
                pass
        raise


__all__ = [
    "CPU_WORKER_CHOICES",
    "DEFAULT_CPU_WORKERS",
    "DEFAULT_MAX_INFLIGHT_WAVES",
    "DEFAULT_MAX_TURNS",
    "FORMAT",
    "GAME_LANES",
    "GRID_DIMS",
    "GROUP_COUNT",
    "LOGICAL_ACTOR_SESSIONS",
    "MAX_INFLIGHT_WAVES",
    "PARENT_BATCH_SIZE",
    "ProductionRehearsalError",
    "RehearsalCursor",
    "SerializedScriptKernelDispatcher",
    "authenticate_rehearsal_inputs",
    "build_rehearsal_manifest",
    "game_state_sha256",
    "materialize_boards",
    "run_rehearsal",
    "validate_rehearsal_manifest",
]
