"""Deterministic, read-only discovery index for public replay candidates.

This module deliberately stops before corpus admission.  It validates public
replay payloads, content-addresses compressed and uncompressed inputs, groups
exact duplicates and D4-equivalent boards, reconstructs actions/builds, and
emits conservative rare-strategy tags.  Download provenance is not inferred
from a temporary filename: a discovery index authenticates *content*, not its
origin or suitability as a training label.

Action reconstruction inverts the public state transition in competition
order (manifested builds, two moves, then scheduled growth).  All distinct
seat-action tuples are retained while resolution-order duplicates are ignored.
An unexplained transition makes a replay ineligible for the
``exact_rule_compatible`` tag; ambiguity remains an explicit discovery metric
and never implies behavioral-cloning admission.
"""
from __future__ import annotations

import concurrent.futures
import gzip
import hashlib
import json
import multiprocessing
import os
import tempfile
from datetime import date
import time
from collections import Counter, deque
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np


QUARANTINE_FORMAT = "generals-bots.lg45-replay-quarantine"
QUARANTINE_VERSION = 1
QUARANTINE_STATUS = "quarantine-not-training-admitted"
FORMAT = "generals-bots.lg45-replay-discovery"
VERSION = 1
DEFAULT_RESERVED_THREADS = 8
DEFAULT_WORKER_CAP = 24
COMPETITION_MIN_DIM = 18
COMPETITION_MAX_DIM = 21
COMPETITION_MAX_TICKS = 1200
DEATHTOUCH_TURN = 800
PHASE_BOUNDS = (0, 50, 200, 500, 800, 1200)

_DIRECTIONS = ((-1, 0), (1, 0), (0, -1), (0, 1))
_BASE_COST = 35
_PROXIMITY_PENALTY = 14
_PROXIMITY_DECAY = 2
_RADIUS = (_PROXIMITY_PENALTY - 1) // _PROXIMITY_DECAY
_MAX_DIFF_CELLS = 40
_MAX_CANDIDATE_PAIRS = 400_000


class ReplayDiscoveryError(ValueError):
    """A replay cannot be safely indexed under the public-v1 contract."""


@dataclass(frozen=True)
class Source:
    """A stable source name and an input directory (the path is not indexed)."""

    name: str
    directory: Path


@dataclass(frozen=True)
class DiscoveryPerformance:
    """Nondeterministic runtime measurements kept outside the index digest."""

    workers: int
    wall_seconds: float
    worker_cpu_seconds: float
    bytes_read: int
    files: int

    @property
    def files_per_second(self) -> float:
        return self.files / self.wall_seconds if self.wall_seconds else 0.0

    @property
    def mebibytes_per_second(self) -> float:
        return self.bytes_read / (1024 * 1024 * self.wall_seconds) if self.wall_seconds else 0.0

    @property
    def average_busy_cores(self) -> float:
        return self.worker_cpu_seconds / self.wall_seconds if self.wall_seconds else 0.0


@dataclass(frozen=True)
class _ParsedReplay:
    height: int
    width: int
    players: tuple[str, str]
    generals: tuple[tuple[int, int], tuple[int, int]]
    winner: int
    seed: int | None
    mountains: np.ndarray
    armies: np.ndarray
    owners: np.ndarray
    built_by_state: tuple[tuple[tuple[int, int], ...], ...]
    total_ticks: int


@dataclass(frozen=True)
class _Move:
    row: int
    col: int
    direction: int
    split: bool
    dest_row: int
    dest_col: int


@dataclass(frozen=True)
class _Build:
    row: int
    col: int
    cost: int


@dataclass(frozen=True)
class _Reconstruction:
    actions: tuple[Mapping[int, _Move | _Build | None] | None, ...]
    unexplained_tick_indices: tuple[int, ...]
    builds: tuple[tuple[int, int, int, int, int], ...]
    unexplained_ticks: int
    ambiguous_ticks: int
    ambiguity_seat_masks: tuple[int, ...]
    ambiguous_actor_actions: int
    build_disagreement_ticks: int
    max_action_pair_solutions: int


def canonical_json(value: Any) -> bytes:
    """Strict JSON representation used for every index and collection hash."""

    return json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


def recommended_workers(
    *,
    hardware_threads: int | None = None,
    reserve_threads: int = DEFAULT_RESERVED_THREADS,
    cap: int = DEFAULT_WORKER_CAP,
) -> int:
    """Use most CPU threads while retaining headroom for GPU feeding and OS."""

    threads = hardware_threads if hardware_threads is not None else (os.cpu_count() or 1)
    if threads <= 0 or reserve_threads < 0 or cap <= 0:
        raise ValueError("worker sizing arguments are invalid")
    return max(1, min(cap, threads - reserve_threads if threads > reserve_threads else 1))


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _read_payload(path: Path) -> tuple[bytes, bytes, Mapping[str, Any]]:
    stored = path.read_bytes()
    try:
        payload = gzip.decompress(stored) if stored[:2] == b"\x1f\x8b" else stored
    except (OSError, EOFError) as error:
        raise ReplayDiscoveryError("invalid gzip stream") from error
    try:
        value = json.loads(payload)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ReplayDiscoveryError("payload is not valid UTF-8 JSON") from error
    if not isinstance(value, dict):
        raise ReplayDiscoveryError("replay payload must be a JSON object")
    return stored, payload, value


def _coordinate(value: Any, *, name: str, height: int, width: int) -> tuple[int, int]:
    if not (
        isinstance(value, list)
        and len(value) == 2
        and all(type(item) is int for item in value)
    ):
        raise ReplayDiscoveryError(f"{name} must be an integer coordinate pair")
    row, col = value
    if not (0 <= row < height and 0 <= col < width):
        raise ReplayDiscoveryError(f"{name} lies outside the replay board")
    return row, col


def validate_replay(value: Mapping[str, Any]) -> _ParsedReplay:
    """Validate and array-pack one public replay-v1 payload."""

    required = {
        "version", "dims", "players", "winner", "generals", "mountains",
        "castles", "ticks", "total_ticks",
    }
    missing = sorted(required - set(value))
    if missing:
        raise ReplayDiscoveryError(f"missing replay fields: {', '.join(missing)}")
    if value["version"] != 1:
        raise ReplayDiscoveryError("only public replay version 1 is supported")
    dims = value["dims"]
    if not isinstance(dims, dict) or type(dims.get("rows")) is not int or type(dims.get("cols")) is not int:
        raise ReplayDiscoveryError("dims must contain integer rows and cols")
    height, width = dims["rows"], dims["cols"]
    if height <= 0 or width <= 0:
        raise ReplayDiscoveryError("board dimensions must be positive")
    players = value["players"]
    if not (
        isinstance(players, list)
        and len(players) == 2
        and all(isinstance(player, str) and player for player in players)
    ):
        raise ReplayDiscoveryError("players must contain two nonempty names")
    winner = value["winner"]
    if type(winner) is not int or winner not in (-1, 0, 1):
        raise ReplayDiscoveryError("winner must be -1, 0, or 1")
    seed = value.get("seed")
    if seed is not None and type(seed) is not int:
        raise ReplayDiscoveryError("seed must be an integer or null")
    generals_value = value["generals"]
    if not isinstance(generals_value, list) or len(generals_value) != 2:
        raise ReplayDiscoveryError("generals must contain two coordinates")
    generals = tuple(
        _coordinate(item, name=f"general {index}", height=height, width=width)
        for index, item in enumerate(generals_value)
    )
    if generals[0] == generals[1]:
        raise ReplayDiscoveryError("generals must occupy distinct cells")
    mountains_value = value["mountains"]
    if not isinstance(mountains_value, list):
        raise ReplayDiscoveryError("mountains must be a coordinate list")
    mountain_cells = [
        _coordinate(item, name="mountain", height=height, width=width)
        for item in mountains_value
    ]
    if len(set(mountain_cells)) != len(mountain_cells):
        raise ReplayDiscoveryError("mountain coordinates contain duplicates")
    if set(generals) & set(mountain_cells):
        raise ReplayDiscoveryError("a general cannot occupy a mountain")
    castles_value = value["castles"]
    if not isinstance(castles_value, list):
        raise ReplayDiscoveryError("castles must be a coordinate list")
    for item in castles_value:
        _coordinate(item, name="castle", height=height, width=width)
    total_ticks = value["total_ticks"]
    if type(total_ticks) is not int or total_ticks <= 0:
        raise ReplayDiscoveryError("total_ticks must be a positive integer")
    ticks = value["ticks"]
    if not isinstance(ticks, list) or len(ticks) != total_ticks + 1:
        raise ReplayDiscoveryError("ticks must contain total_ticks + 1 states")
    built_by_state: list[tuple[tuple[int, int], ...]] = []
    for tick_index, tick in enumerate(ticks):
        if not isinstance(tick, dict):
            raise ReplayDiscoveryError("every tick must be a JSON object")
        built_value = tick.get("built", [])
        if not isinstance(built_value, list) or len(built_value) > 2:
            raise ReplayDiscoveryError("tick built must contain at most two coordinates")
        built = tuple(
            _coordinate(item, name="built", height=height, width=width)
            for item in built_value
        )
        if len(set(built)) != len(built):
            raise ReplayDiscoveryError("tick built coordinates contain duplicates")
        if set(built) & (set(generals) | set(mountain_cells)):
            raise ReplayDiscoveryError("tick built targets a general or mountain")
        if tick_index == 0 and built:
            raise ReplayDiscoveryError("initial state cannot contain a built event")
        built_by_state.append(built)
    try:
        armies = np.asarray([tick["armies"] for tick in ticks], np.int64)
        owners = np.asarray([tick["owners"] for tick in ticks], np.int8)
    except (KeyError, TypeError, ValueError, OverflowError) as error:
        raise ReplayDiscoveryError("tick grids are not rectangular integer arrays") from error
    expected = (total_ticks + 1, height, width)
    if armies.shape != expected or owners.shape != expected:
        raise ReplayDiscoveryError(f"tick grids must have shape {expected}")
    if np.any(armies < 0):
        raise ReplayDiscoveryError("army values must be nonnegative")
    if np.any((owners < -1) | (owners > 1)):
        raise ReplayDiscoveryError("owner values must lie in {-1,0,1}")
    mountains = np.zeros((height, width), bool)
    for row, col in mountain_cells:
        mountains[row, col] = True
    if np.any(armies[:, mountains] != 0) or np.any(owners[:, mountains] != -1):
        raise ReplayDiscoveryError("mountain cells changed state")
    return _ParsedReplay(
        height=height,
        width=width,
        players=(players[0], players[1]),
        generals=(generals[0], generals[1]),
        winner=winner,
        seed=seed,
        mountains=mountains,
        armies=armies,
        owners=owners,
        built_by_state=tuple(built_by_state),
        total_ticks=total_ticks,
    )


def _rotate(row: int, col: int, height: int, width: int) -> tuple[int, int, int, int]:
    return col, height - 1 - row, width, height


def _transform_coordinate(
    row: int, col: int, height: int, width: int, mirror: bool, rotations: int
) -> tuple[int, int, int, int]:
    if mirror:
        col = width - 1 - col
    for _ in range(rotations):
        row, col, height, width = _rotate(row, col, height, width)
    return row, col, height, width


def canonical_board_sha256(value: Mapping[str, Any]) -> str:
    """Hash topology modulo D4 transforms and general-seat exchange."""

    dims = value.get("dims")
    if not isinstance(dims, dict):
        raise ReplayDiscoveryError("cannot hash a board without dims")
    height, width = dims.get("rows"), dims.get("cols")
    if type(height) is not int or type(width) is not int or height <= 0 or width <= 0:
        raise ReplayDiscoveryError("cannot hash invalid board dimensions")
    generals = [
        _coordinate(item, name="general", height=height, width=width)
        for item in value.get("generals", [])
    ]
    mountains = [
        _coordinate(item, name="mountain", height=height, width=width)
        for item in value.get("mountains", [])
    ]
    castles = [
        _coordinate(item, name="castle", height=height, width=width)
        for item in value.get("castles", [])
    ]
    variants: list[bytes] = []
    for mirror in (False, True):
        for rotations in range(4):
            def moved(cells: Iterable[tuple[int, int]]) -> list[list[int]]:
                return sorted(
                    [list(_transform_coordinate(r, c, height, width, mirror, rotations)[:2]) for r, c in cells]
                )

            _, _, out_height, out_width = _transform_coordinate(
                0, 0, height, width, mirror, rotations
            )
            variants.append(
                canonical_json(
                    {
                        "castles": moved(castles),
                        "dims": [out_height, out_width],
                        "generals": moved(generals),
                        "mountains": moved(mountains),
                    }
                )
            )
    return _sha256(min(variants))


def _build_cost_grid(structures: np.ndarray, owned: np.ndarray) -> np.ndarray:
    height, width = owned.shape
    mask = (structures & owned).astype(np.int32)
    cost = np.full((height, width), _BASE_COST, np.int32)
    for d_row in range(-_RADIUS, _RADIUS + 1):
        for d_col in range(-_RADIUS, _RADIUS + 1):
            surcharge = _PROXIMITY_PENALTY - _PROXIMITY_DECAY * (abs(d_row) + abs(d_col))
            if surcharge <= 0:
                continue
            shifted = np.zeros_like(mask)
            r0, r1 = max(0, d_row), max(0, min(height, height + d_row))
            c0, c1 = max(0, d_col), max(0, min(width, width + d_col))
            shifted[r0 - d_row:r1 - d_row, c0 - d_col:c1 - d_col] = mask[r0:r1, c0:c1]
            cost += surcharge * shifted
    return cost


class _Solver:
    def __init__(self, replay: _ParsedReplay) -> None:
        self.replay = replay
        self.general_mask = np.zeros((replay.height, replay.width), bool)
        for row, col in replay.generals:
            self.general_mask[row, col] = True

    def _undo_growth(self, post_tick: int, castles: np.ndarray) -> np.ndarray:
        armies = self.replay.armies[post_tick].copy()
        owned = self.replay.owners[post_tick] >= 0
        if post_tick % 50 == 0:
            armies -= owned
        if post_tick % 2 == 0:
            armies -= (castles | self.general_mask) & owned
        return armies

    @staticmethod
    def _apply(
        armies: np.ndarray,
        owners: np.ndarray,
        seat: int,
        source_row: int,
        source_col: int,
        dest_row: int,
        dest_col: int,
        amount: int,
    ) -> None:
        if owners[dest_row, dest_col] == seat:
            armies[dest_row, dest_col] += amount
            armies[source_row, source_col] -= amount
            return
        target = armies[dest_row, dest_col]
        armies[dest_row, dest_col] = abs(target - amount)
        armies[source_row, source_col] -= amount
        if amount > target:
            owners[dest_row, dest_col] = seat

    def _candidates(
        self,
        seat: int,
        cells: Sequence[tuple[int, int]],
        armies: np.ndarray,
        owners: np.ndarray,
    ) -> list[_Move | None]:
        candidates: list[_Move | None] = [None]
        cellset = set(cells)
        for source_row, source_col in cells:
            if owners[source_row, source_col] != seat or armies[source_row, source_col] < 2:
                continue
            for direction, (delta_row, delta_col) in enumerate(_DIRECTIONS):
                dest_row, dest_col = source_row + delta_row, source_col + delta_col
                if (dest_row, dest_col) not in cellset or self.replay.mountains[dest_row, dest_col]:
                    continue
                for split in (False, True):
                    amount = armies[source_row, source_col] // 2 if split else armies[source_row, source_col] - 1
                    amount = max(0, min(amount, armies[source_row, source_col] - 1))
                    if amount > 0:
                        candidates.append(
                            _Move(source_row, source_col, direction, split, dest_row, dest_col)
                        )
        return candidates

    def _solve_moves(
        self,
        base: np.ndarray,
        pre_owners: np.ndarray,
        target_armies: np.ndarray,
        post_owners: np.ndarray,
        *,
        inactive_seats: frozenset[int] = frozenset(),
    ) -> tuple[dict[int, _Move | None], ...]:
        diff = np.argwhere((base != target_armies) | (pre_owners != post_owners))
        cells = [(int(row), int(col)) for row, col in diff]
        if not cells:
            return ({0: None, 1: None},)
        if len(cells) > _MAX_DIFF_CELLS:
            return ()
        candidates = [
            [None] if seat in inactive_seats else self._candidates(seat, cells, base, pre_owners)
            for seat in (0, 1)
        ]
        if len(candidates[0]) * len(candidates[1]) > _MAX_CANDIDATE_PAIRS:
            return ()
        solutions: dict[tuple[_Move | None, _Move | None], dict[int, _Move | None]] = {}
        for move0, move1 in product(candidates[0], candidates[1]):
            for order in ((0, 1), (1, 0)):
                armies, owners = base.copy(), pre_owners.copy()
                valid = True
                for seat in order:
                    move = move0 if seat == 0 else move1
                    if move is None:
                        continue
                    if owners[move.row, move.col] != seat or armies[move.row, move.col] < 2:
                        valid = False
                        break
                    source = armies[move.row, move.col]
                    amount = source // 2 if move.split else source - 1
                    if amount <= 0:
                        valid = False
                        break
                    self._apply(
                        armies,
                        owners,
                        seat,
                        move.row,
                        move.col,
                        move.dest_row,
                        move.dest_col,
                        int(amount),
                    )
                if valid and np.array_equal(armies, target_armies) and np.array_equal(owners, post_owners):
                    solutions[(move0, move1)] = {0: move0, 1: move1}
                if move0 is None and move1 is None:
                    break
        return tuple(solutions.values())

    def _explicit_build_hypothesis(
        self,
        tick: int,
        pre_armies: np.ndarray,
        pre_owners: np.ndarray,
        castles: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, dict[int, _Build], bool]:
        """Apply replay-manifested builds for the transition into tick+1."""

        base = pre_armies.copy()
        hypothesis = castles.copy()
        proposed: dict[int, _Build] = {}
        valid = True
        for row, col in self.replay.built_by_state[tick + 1]:
            seat = int(pre_owners[row, col])
            if (
                seat not in (0, 1)
                or seat in proposed
                or bool(self.general_mask[row, col])
                or bool(castles[row, col])
            ):
                valid = False
                hypothesis[row, col] = True
                continue
            costs = _build_cost_grid(castles | self.general_mask, pre_owners == seat)
            cost = int(costs[row, col])
            if int(base[row, col]) < cost:
                valid = False
            else:
                base[row, col] -= cost
            hypothesis[row, col] = True
            proposed[seat] = _Build(row, col, cost)
        return base, hypothesis, proposed, valid

    def run(self) -> _Reconstruction:
        castles = np.zeros((self.replay.height, self.replay.width), bool)
        actions: list[Mapping[int, _Move | _Build | None] | None] = []
        builds: list[tuple[int, int, int, int, int]] = []
        unexplained = 0
        ambiguous_ticks = 0
        unexplained_tick_indices: list[int] = []
        ambiguous_actor_actions = 0
        build_disagreement_ticks = 0
        ambiguity_seat_masks: list[int] = []
        max_action_pair_solutions = 0
        for tick in range(self.replay.total_ticks):
            pre_armies = self.replay.armies[tick]
            pre_owners = self.replay.owners[tick]
            post_owners = self.replay.owners[tick + 1]
            base, hypothesis, found_builds, builds_valid = self._explicit_build_hypothesis(
                tick, pre_armies, pre_owners, castles
            )
            if self.replay.winner >= 0 and tick + 1 == self.replay.total_ticks:
                if not builds_valid:
                    build_disagreement_ticks += 1
                for seat, build in found_builds.items():
                    builds.append((tick, seat, build.row, build.col, build.cost))
                castles = hypothesis

                actions.append(None)  # terminal ownership transfer is not an action label
                ambiguity_seat_masks.append(0)
                continue
            solutions = () if not builds_valid else self._solve_moves(
                base,
                pre_owners,
                self._undo_growth(tick + 1, hypothesis),
                post_owners,
                inactive_seats=frozenset(found_builds),
            )
            if not solutions:
                unexplained += 1
                unexplained_tick_indices.append(tick)
                if self.replay.built_by_state[tick + 1]:
                    build_disagreement_ticks += 1
                castles = hypothesis
                actions.append(None)
                ambiguity_seat_masks.append(0)
                continue
            max_action_pair_solutions = max(max_action_pair_solutions, len(solutions))
            if len(solutions) > 1:
                ambiguous_ticks += 1
            ambiguity_mask = 0
            for seat in (0, 1):
                seat_ambiguous = len({solution[seat] for solution in solutions}) > 1
                ambiguous_actor_actions += int(seat_ambiguous)
                ambiguity_mask |= int(seat_ambiguous) << seat
            ambiguity_seat_masks.append(ambiguity_mask)
            row = dict(solutions[0])
            for seat, build in found_builds.items():
                row[seat] = build
                builds.append((tick, seat, build.row, build.col, build.cost))
            castles = hypothesis
            actions.append(row)
        return _Reconstruction(
            actions=tuple(actions),
            builds=tuple(builds),
            unexplained_ticks=unexplained,
            ambiguous_ticks=ambiguous_ticks,
            unexplained_tick_indices=tuple(unexplained_tick_indices),
            ambiguous_actor_actions=ambiguous_actor_actions,
            build_disagreement_ticks=build_disagreement_ticks,
            max_action_pair_solutions=max_action_pair_solutions,
            ambiguity_seat_masks=tuple(ambiguity_seat_masks),
        )


def reconstruct_actions(replay: _ParsedReplay) -> _Reconstruction:
    """Invert all nonterminal transitions under the exact competition order."""

    return _Solver(replay).run()


def _phase(tick: int) -> int:
    return min(len(PHASE_BOUNDS) - 2, max(0, int(np.searchsorted(PHASE_BOUNDS, tick, side="right") - 1)))


def _distance_grid(height: int, width: int, mountains: np.ndarray, start: tuple[int, int]) -> np.ndarray:
    distances = np.full((height, width), -1, np.int16)
    distances[start] = 0
    queue: deque[tuple[int, int]] = deque([start])
    while queue:
        row, col = queue.popleft()
        for delta_row, delta_col in _DIRECTIONS:
            next_row, next_col = row + delta_row, col + delta_col
            if (
                0 <= next_row < height
                and 0 <= next_col < width
                and not mountains[next_row, next_col]
                and distances[next_row, next_col] < 0
            ):
                distances[next_row, next_col] = distances[row, col] + 1
                queue.append((next_row, next_col))
    return distances


def _nonzero_mask_runs(values: Sequence[int]) -> list[list[int]]:
    """Encode nonzero equal-value runs as [start, length, mask]."""

    runs: list[list[int]] = []
    start: int | None = None
    current = 0
    for index, value in enumerate((*values, 0)):
        if value not in (0, 1, 2, 3):
            raise ValueError("seat ambiguity masks must use two bits")
        if value == current:
            continue
        if current:
            assert start is not None
            runs.append([start, index - start, current])
        if value:
            start = index
        else:
            start = None
        current = value
    return runs


def _strategy_metrics(replay: _ParsedReplay, reconstruction: _Reconstruction) -> dict[str, Any]:
    labelled_by_phase = [0] * 5
    builds_by_phase = [0] * 5
    moves = passes = half_moves = 0
    for tick, row in enumerate(reconstruction.actions):
        if row is None:
            continue
        phase = _phase(tick)
        for seat in (0, 1):
            action = row.get(seat)
            labelled_by_phase[phase] += 1
            if isinstance(action, _Build):
                builds_by_phase[phase] += 1
            elif isinstance(action, _Move):
                moves += 1
                half_moves += int(action.split)
            else:
                passes += 1

    owners = replay.owners[:-1]
    first_contacts: list[int] = []
    recontacts = 0
    # Public visibility is the exact 3x3 dilation around owned cells.  A
    # recontact is a new visible-enemy run after an earlier visible run ended;
    # it is intentionally a mining tag, not an assertion about strategy.
    for seat in (0, 1):
        owned = owners == seat
        padded = np.pad(owned, ((0, 0), (1, 1), (1, 1)), constant_values=False)
        visible = np.zeros_like(owned)
        for delta_row in range(3):
            for delta_col in range(3):
                visible |= padded[
                    :, delta_row:delta_row + replay.height, delta_col:delta_col + replay.width
                ]
        enemy_visible = (visible & (owners == 1 - seat)).any(axis=(1, 2))
        starts = np.flatnonzero(enemy_visible & ~np.r_[False, enemy_visible[:-1]])
        if starts.size:
            first_contacts.append(int(starts[0]))
            recontacts += max(0, int(starts.size) - 1)
    first_contact = min(first_contacts) if first_contacts else None

    early_limit = min(101, replay.total_ticks)
    early_distance = None
    early_tick = None
    for defender in (0, 1):
        distances = _distance_grid(
            replay.height, replay.width, replay.mountains, replay.generals[defender]
        )
        for tick in range(early_limit):
            mask = (replay.owners[tick] == 1 - defender) & (replay.armies[tick] >= 10) & (distances >= 0)
            if not np.any(mask):
                continue
            distance = int(distances[mask].min())
            if early_distance is None or distance < early_distance:
                early_distance, early_tick = distance, tick
    early_pressure = early_distance is not None and early_distance <= 4

    terminal_pre_tick = max(0, replay.total_ticks - 1)
    touching_sources: list[int] = []
    if replay.total_ticks >= DEATHTOUCH_TURN:
        for seat in (0, 1):
            general_row, general_col = replay.generals[1 - seat]
            found = False
            for delta_row, delta_col in _DIRECTIONS:
                row, col = general_row + delta_row, general_col + delta_col
                if 0 <= row < replay.height and 0 <= col < replay.width:
                    found |= bool(
                        replay.owners[terminal_pre_tick, row, col] == seat
                        and replay.armies[terminal_pre_tick, row, col] >= 2
                    )
            if found:
                touching_sources.append(seat)
    deathtouch_candidate = (
        replay.total_ticks >= DEATHTOUCH_TURN
        and (
            replay.winner in touching_sources
            or (replay.winner == -1 and len(touching_sources) == 2)
        )
    )
    hard_draw = replay.winner == -1 and replay.total_ticks >= 1100
    builds = [
        {
            "cost": cost,
            "general_manhattan": abs(row - replay.generals[seat][0]) + abs(col - replay.generals[seat][1]),
            "row": row,
            "seat": seat,
            "tick": tick,
            "col": col,
        }
        for tick, seat, row, col, cost in reconstruction.builds
    ]
    tags: list[str] = []
    if len(builds) >= 2:
        tags.append("build_chain")
    if any(build["tick"] >= 500 for build in builds):
        tags.append("late_build")
    if replay.total_ticks >= 800:
        tags.append("late_800")
    if deathtouch_candidate:
        tags.append("deathtouch_candidate")
    if hard_draw:
        tags.append("hard_draw_candidate")
    if recontacts:
        tags.append("public_recontact_candidate")
    if early_pressure:
        tags.append("early_general_pressure_candidate")
    return {
        "ambiguous_actor_actions": reconstruction.ambiguous_actor_actions,
        "ambiguity_mask_encoding": "nonzero-runs-[start,length,seat-bitmask]",
        "ambiguity_seat_mask_rle": _nonzero_mask_runs(reconstruction.ambiguity_seat_masks),
        "ambiguous_ticks": reconstruction.ambiguous_ticks,
        "build_events": builds,
        "builds": len(builds),
        "builds_by_phase": builds_by_phase,
        "deathtouch_candidate": deathtouch_candidate,
        "early_pressure_min_distance": early_distance,
        "early_pressure_tick": early_tick,
        "first_build_tick": builds[0]["tick"] if builds else None,
        "first_contact_tick": first_contact,
        "half_moves": half_moves,
        "hard_draw_candidate": hard_draw,
        "labelled_actor_turns": sum(labelled_by_phase),
        "labelled_actor_turns_by_phase": labelled_by_phase,
        "manifested_build_events": sum(map(len, replay.built_by_state)),
        "moves": moves,
        "public_recontacts": recontacts,
        "passes": passes,
        "tags": tags,
        "unique_actor_turns": sum(labelled_by_phase) - reconstruction.ambiguous_actor_actions,
        "unexplained_tick_indices": list(reconstruction.unexplained_tick_indices),
    }


def _is_exact_rule_shape(value: Mapping[str, Any], replay: _ParsedReplay) -> bool:
    return (
        COMPETITION_MIN_DIM <= replay.height <= COMPETITION_MAX_DIM
        and COMPETITION_MIN_DIM <= replay.width <= COMPETITION_MAX_DIM
        and replay.total_ticks <= COMPETITION_MAX_TICKS
        and value.get("castles") == []
    )


def _analyze_worker(task: tuple[str, str, str]) -> dict[str, Any]:
    source, name, path_value = task
    started = time.process_time()
    path = Path(path_value)
    row: dict[str, Any] = {"name": name, "source": source}
    try:
        stored, payload, value = _read_payload(path)
        row.update(
            {
                "bytes": len(stored),
                "file_sha256": _sha256(stored),
                "payload_bytes": len(payload),
                "payload_sha256": _sha256(payload),
            }
        )
        parsed = validate_replay(value)
        reconstruction = reconstruct_actions(parsed)
        metrics = _strategy_metrics(parsed, reconstruction)
        exact_shape = _is_exact_rule_shape(value, parsed)
        transition_satisfiable = (
            exact_shape
            and reconstruction.unexplained_ticks == 0
            and reconstruction.build_disagreement_ticks == 0
        )
        row.update(
            {
                "board_sha256": canonical_board_sha256(value),
                "dimensions": [parsed.height, parsed.width],
                "all_action_tuples_unique": transition_satisfiable and reconstruction.ambiguous_ticks == 0,
                "exact_rule_compatible": transition_satisfiable,
                "players": list(parsed.players),
                "reconstruction_ambiguous_actor_actions": reconstruction.ambiguous_actor_actions,
                "reconstruction_ambiguous_ticks": reconstruction.ambiguous_ticks,
                "reconstruction_build_disagreement_ticks": reconstruction.build_disagreement_ticks,
                "reconstruction_max_action_pair_solutions": reconstruction.max_action_pair_solutions,
                "reconstruction_unexplained_ticks": reconstruction.unexplained_ticks,
                "seed": parsed.seed,
                "strategy": metrics,
                "total_ticks": parsed.total_ticks,
                "valid": True,
                "winner": parsed.winner,
            }
        )
    except (OSError, ReplayDiscoveryError, ValueError, TypeError) as error:
        row.update({"error": str(error), "valid": False})
        if "bytes" not in row:
            try:
                row["bytes"] = path.stat().st_size
            except OSError:
                row["bytes"] = 0
    row["_cpu_seconds"] = time.process_time() - started
    return row


def _reference_worker(task: tuple[str, str]) -> dict[str, Any]:
    name, path_value = task
    started = time.process_time()
    path = Path(path_value)
    try:
        stored, payload, value = _read_payload(path)
        parsed = validate_replay(value)
        result = {
            "board_sha256": canonical_board_sha256(value),
            "bytes": len(stored),
            "name": name,
            "payload_sha256": _sha256(payload),
            "valid": True,
        }
        del parsed
    except (OSError, ReplayDiscoveryError, ValueError, TypeError) as error:
        result = {
            "bytes": path.stat().st_size if path.exists() else 0,
            "error": str(error),
            "name": name,
            "valid": False,
        }
    result["_cpu_seconds"] = time.process_time() - started
    return result


def _input_files(source: Source) -> list[tuple[str, str, str]]:
    if not source.name or "/" in source.name:
        raise ValueError("source names must be nonempty path-free identifiers")
    directory = Path(source.directory)
    if not directory.is_dir():
        raise ReplayDiscoveryError(f"source directory is missing: {directory}")
    paths = sorted(
        path for path in directory.iterdir()
        if path.is_file() and (path.suffix == ".json" or path.name.endswith(".json.gz"))
    )
    return [(source.name, path.name, os.fspath(path)) for path in paths]


def _counter_rows(counter: Counter[Any], key: str) -> list[dict[str, Any]]:
    return [{key: value, "count": count} for value, count in sorted(counter.items(), key=lambda item: str(item[0]))]


def discover(
    sources: Sequence[Source],
    *,
    reference_directory: Path | None = None,
    workers: int | None = None,
) -> tuple[dict[str, Any], DiscoveryPerformance]:
    """Analyze sources in bounded processes and return a deterministic index."""

    if not sources:
        raise ValueError("at least one discovery source is required")
    worker_count = recommended_workers() if workers is None else workers
    if not 1 <= worker_count <= DEFAULT_WORKER_CAP:
        raise ValueError(f"workers must be in 1..{DEFAULT_WORKER_CAP}")
    tasks = [task for source in sources for task in _input_files(source)]
    if not tasks:
        raise ReplayDiscoveryError("discovery sources contain no replay files")
    started = time.monotonic()
    spawn_context = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=worker_count, mp_context=spawn_context
    ) as executor:
        rows = list(executor.map(_analyze_worker, tasks, chunksize=1))
    reference_rows: list[dict[str, Any]] = []
    if reference_directory is not None:
        reference_path = Path(reference_directory)
        if not reference_path.is_dir():
            raise ReplayDiscoveryError("reference directory is missing")
        reference_tasks = [
            (path.name, os.fspath(path))
            for path in sorted(reference_path.glob("*.json"))
            if path.is_file() and path.name not in {"index.json", "ratings.json"}
        ]
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=worker_count, mp_context=spawn_context
        ) as executor:
            reference_rows = list(executor.map(_reference_worker, reference_tasks, chunksize=1))
    wall_seconds = time.monotonic() - started
    worker_cpu_seconds = sum(float(row.pop("_cpu_seconds")) for row in rows)
    worker_cpu_seconds += sum(float(row.pop("_cpu_seconds")) for row in reference_rows)
    bytes_read = sum(int(row.get("bytes", 0)) for row in rows + reference_rows)

    valid_rows = [row for row in rows if row["valid"]]
    invalid_rows = [row for row in rows if not row["valid"]]
    reference_valid = [row for row in reference_rows if row["valid"]]
    reference_payloads: dict[str, list[str]] = {}
    for row in reference_valid:
        reference_payloads.setdefault(row["payload_sha256"], []).append(row["name"])
    reference_boards = {row["board_sha256"] for row in reference_valid}

    groups: dict[str, list[dict[str, Any]]] = {}
    for row in valid_rows:
        groups.setdefault(row["payload_sha256"], []).append(row)
    records: list[dict[str, Any]] = []
    for payload_sha, aliases in sorted(groups.items()):
        aliases.sort(key=lambda row: (row["source"], row["name"]))
        representative = dict(aliases[0])
        representative["aliases"] = [
            {
                "bytes": row["bytes"],
                "file_sha256": row["file_sha256"],
                "name": row["name"],
                "source": row["source"],
            }
            for row in aliases
        ]
        representative["reference_exact_matches"] = sorted(reference_payloads.get(payload_sha, []))
        representative["reference_board_overlap"] = representative["board_sha256"] in reference_boards
        for field in ("bytes", "file_sha256", "name", "source"):
            representative.pop(field, None)
        records.append(representative)

    source_counts = Counter(row["source"] for row in rows)
    source_valid = Counter(row["source"] for row in valid_rows)
    dimensions = Counter("x".join(map(str, row["dimensions"])) for row in valid_rows)
    players = Counter(player for row in valid_rows for player in row["players"])
    tag_counts = Counter(tag for row in valid_rows for tag in row["strategy"]["tags"])
    exact_compatible = sum(bool(row["exact_rule_compatible"]) for row in valid_rows)
    action_unique_files = sum(bool(row["all_action_tuples_unique"]) for row in valid_rows)
    ambiguous_files = sum(row["reconstruction_ambiguous_ticks"] > 0 for row in valid_rows)
    ambiguous_ticks = sum(row["reconstruction_ambiguous_ticks"] for row in valid_rows)
    ambiguous_actor_actions = sum(row["reconstruction_ambiguous_actor_actions"] for row in valid_rows)
    build_disagreement_files = sum(row["reconstruction_build_disagreement_ticks"] > 0 for row in valid_rows)
    build_disagreement_ticks = sum(row["reconstruction_build_disagreement_ticks"] for row in valid_rows)
    total_builds = sum(int(row["strategy"]["builds"]) for row in valid_rows)
    manifested_builds = sum(int(row["strategy"]["manifested_build_events"]) for row in valid_rows)
    total_actor_turns = sum(int(row["strategy"]["labelled_actor_turns"]) for row in valid_rows)
    unique_actor_turns = sum(int(row["strategy"]["unique_actor_turns"]) for row in valid_rows)
    unique_boards = {row["board_sha256"] for row in valid_rows}
    duplicate_groups = [aliases for aliases in groups.values() if len(aliases) > 1]
    cross_source_groups = [
        aliases for aliases in duplicate_groups
        if len({row["source"] for row in aliases}) > 1
    ]
    exact_reference_payloads = {row["payload_sha256"] for row in valid_rows} & set(reference_payloads)
    board_reference_overlap = unique_boards & reference_boards

    source_summaries = []
    for source in sorted(source_counts):
        source_rows = [row for row in valid_rows if row["source"] == source]
        source_payloads = {row["payload_sha256"] for row in source_rows}
        source_summaries.append(
            {
                "bytes": sum(int(row.get("bytes", 0)) for row in rows if row["source"] == source),
                "files": source_counts[source],
                "name": source,
                "payload_sha256": _sha256(canonical_json(sorted(source_payloads))),
                "unique_payloads": len(source_payloads),
                "valid_files": source_valid[source],
            }
        )
    reference_summary = None
    if reference_directory is not None:
        reference_summary = {
            "files": len(reference_rows),
            "payload_set_sha256": _sha256(
                canonical_json(sorted(row["payload_sha256"] for row in reference_valid))
            ),
            "unique_boards": len(reference_boards),
            "unique_payloads": len(reference_payloads),
            "valid_files": len(reference_valid),
        }
    index: dict[str, Any] = {
        "counts": {
            "all_action_tuples_unique_files": action_unique_files,
            "ambiguous_actor_actions": ambiguous_actor_actions,
            "ambiguous_files": ambiguous_files,
            "ambiguous_ticks": ambiguous_ticks,
            "board_overlap_with_reference": len(board_reference_overlap),
            "build_disagreement_files": build_disagreement_files,
            "build_disagreement_ticks": build_disagreement_ticks,
            "build_events": total_builds,
            "cross_source_duplicate_payloads": len(cross_source_groups),
            "duplicate_files": len(valid_rows) - len(groups),
            "duplicate_payload_groups": len(duplicate_groups),
            "exact_payload_overlap_with_reference": len(exact_reference_payloads),
            "exact_rule_compatible_files": exact_compatible,
            "input_files": len(rows),
            "invalid_files": len(invalid_rows),
            "labelled_actor_turns": total_actor_turns,
            "manifested_build_events": manifested_builds,
            "unique_actor_turns": unique_actor_turns,
            "unique_boards": len(unique_boards),
            "unique_payloads": len(groups),
            "valid_files": len(valid_rows),
        },
        "dimensions": _counter_rows(dimensions, "dimensions"),
        "format": FORMAT,
        "invalid": [
            {key: row[key] for key in ("source", "name", "error") if key in row}
            for row in sorted(invalid_rows, key=lambda row: (row["source"], row["name"]))
        ],
        "players": _counter_rows(players, "player"),
        "provenance": {
            "admission_status": "discovery-only",
            "action_label_status": "candidate-only; ambiguous actor actions require masking",
            "source_authentication": "unverified-temporary-download",
            "statement": "Content hashes and transition checks do not establish origin, rights, or BC admission.",
        },
        "records": records,
        "reference": reference_summary,
        "sources": source_summaries,
        "strategy_tags": _counter_rows(tag_counts, "tag"),
        "version": VERSION,
    }
    index["index_sha256"] = _sha256(canonical_json(index))
    performance = DiscoveryPerformance(
        workers=worker_count,
        wall_seconds=wall_seconds,
        worker_cpu_seconds=worker_cpu_seconds,
        bytes_read=bytes_read,
        files=len(rows) + len(reference_rows),
    )
    return index, performance



def _canonical_document(value: Any) -> bytes:
    return canonical_json(value) + b"\n"


def _validated_index_sha256(index: Mapping[str, Any]) -> str:
    claimed = index.get("index_sha256")
    if not isinstance(claimed, str):
        raise ReplayDiscoveryError("discovery index has no SHA-256")
    unsigned = dict(index)
    unsigned.pop("index_sha256", None)
    actual = _sha256(canonical_json(unsigned))
    if actual != claimed:
        raise ReplayDiscoveryError("discovery index SHA-256 mismatch")
    return actual


def _atomic_write_new(path: Path, payload: bytes) -> dict[str, Any]:
    """Publish complete bytes without replacing an existing path."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if os.path.lexists(path):
        raise FileExistsError(f"refusing to replace existing path: {path}")
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.tmp-", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
    finally:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
    return {"bytes": len(payload), "sha256": _sha256(payload)}


def write_discovery_index(index: Mapping[str, Any], path: Path) -> dict[str, Any]:
    """Atomically publish a canonical index at a fresh path."""

    _validated_index_sha256(index)
    result = _atomic_write_new(Path(path), _canonical_document(index))
    return {"bytes": result["bytes"], "path": os.fspath(path), "sha256": result["sha256"]}


def _candidate_dossier(index: Mapping[str, Any]) -> dict[str, Any]:
    records = list(index["records"])
    exact = [record for record in records if record["exact_rule_compatible"]]
    categories: dict[str, set[str]] = {}

    def select(name: str, selected: Iterable[Mapping[str, Any]]) -> None:
        for record in selected:
            categories.setdefault(record["payload_sha256"], set()).add(name)

    select(
        "hard_draw",
        (record for record in exact if record["strategy"]["hard_draw_candidate"]),
    )
    select(
        "high_build",
        sorted(
            (record for record in exact if record["strategy"]["builds"]),
            key=lambda record: (
                -int(record["strategy"]["builds"]),
                -int(record["total_ticks"]),
                record["payload_sha256"],
            ),
        )[:12],
    )
    select(
        "early_pressure",
        sorted(
            (
                record
                for record in exact
                if record["strategy"]["early_pressure_tick"] is not None
                and record["strategy"]["early_pressure_min_distance"] <= 4
            ),
            key=lambda record: (
                int(record["strategy"]["early_pressure_tick"]),
                int(record["strategy"]["early_pressure_min_distance"]),
                record["payload_sha256"],
            ),
        )[:12],
    )
    select(
        "late_or_deathtouch",
        (
            record
            for record in exact
            if "late_build" in record["strategy"]["tags"]
            or "deathtouch_candidate" in record["strategy"]["tags"]
        ),
    )
    by_sha = {record["payload_sha256"]: record for record in records}
    entries = []
    for payload_sha in sorted(categories):
        record = by_sha[payload_sha]
        strategy = record["strategy"]
        entries.append(
            {
                "aliases": [
                    f"{alias['source']}/{alias['name']}" for alias in record["aliases"]
                ],
                "ambiguity": {
                    "actor_actions": strategy["ambiguous_actor_actions"],
                    "mask_rle": strategy["ambiguity_seat_mask_rle"],
                    "ticks": strategy["ambiguous_ticks"],
                    "unexplained_tick_indices": strategy["unexplained_tick_indices"],
                },
                "board_sha256": record["board_sha256"],
                "build_events": strategy["build_events"],
                "categories": sorted(categories[payload_sha]),
                "dimensions": record["dimensions"],
                "payload_sha256": payload_sha,
                "players": record["players"],
                "strategy_tags": strategy["tags"],
                "total_ticks": record["total_ticks"],
                "winner": record["winner"],
            }
        )
    return {
        "format": "generals-bots.lg45-replay-candidate-dossier",
        "review_status": "read-only-candidate-review; not training admitted",
        "selection": {
            "early_pressure": "12 earliest exact-rule candidates within distance four",
            "hard_draw": "all exact-rule draws lasting at least 1100 ticks",
            "high_build": "12 highest-build exact-rule candidates",
            "late_or_deathtouch": "all exact-rule late-build or deathtouch candidates",
        },
        "entries": entries,
        "version": 1,
    }


def preserve_quarantine(
    index: Mapping[str, Any],
    sources: Sequence[Source],
    root: Path,
) -> dict[str, Any]:
    """Preserve unique payloads in a byte-authenticated, non-admitted quarantine."""

    index_sha = _validated_index_sha256(index)
    if int(index["counts"]["invalid_files"]):
        raise ReplayDiscoveryError("refusing to preserve an index containing invalid files")
    source_names = [source.name for source in sources]
    if len(set(source_names)) != len(source_names):
        raise ValueError("quarantine source names must be unique")
    root = Path(root)
    root.parent.mkdir(parents=True, exist_ok=True)
    root.mkdir()
    written: list[dict[str, Any]] = []

    def put(relative: str, payload: bytes) -> dict[str, Any]:
        result = _atomic_write_new(root / relative, payload)
        entry = {"bytes": result["bytes"], "path": relative, "sha256": result["sha256"]}
        written.append(entry)
        return entry

    status = {
        "admission_status": QUARANTINE_STATUS,
        "content_hashes_authenticate_bytes_only": True,
        "created_date": date.today().isoformat(),
        "origin_authenticated": False,
        "rights_authenticated": False,
        "training_use_authorized": False,
    }
    put("STATUS.json", _canonical_document(status))

    expected_aliases: dict[tuple[str, str], tuple[str, Mapping[str, Any]]] = {}
    for record in index["records"]:
        for alias in record["aliases"]:
            key = (alias["source"], alias["name"])
            if key in expected_aliases:
                raise ReplayDiscoveryError(f"duplicate source alias in index: {key}")
            expected_aliases[key] = (record["payload_sha256"], alias)

    payload_inventory: list[dict[str, Any]] = []
    preserved_payloads: set[str] = set()
    source_documents = []
    global_source_entries: list[dict[str, Any]] = []
    for source in sorted(sources, key=lambda item: item.name):
        entries = []
        for source_name, name, path_value in _input_files(source):
            stored, payload, _ = _read_payload(Path(path_value))
            key = (source_name, name)
            expected = expected_aliases.pop(key, None)
            if expected is None:
                raise ReplayDiscoveryError(f"source alias missing from index: {source_name}/{name}")
            payload_sha, alias = expected
            stored_sha = _sha256(stored)
            actual_payload_sha = _sha256(payload)
            if (
                stored_sha != alias["file_sha256"]
                or len(stored) != alias["bytes"]
                or actual_payload_sha != payload_sha
            ):
                raise ReplayDiscoveryError(f"source bytes changed after discovery: {source_name}/{name}")
            entry = {
                "compression": "gzip" if stored[:2] == b"\x1f\x8b" else "none",
                "name": name,
                "payload_bytes": len(payload),
                "payload_sha256": payload_sha,
                "source": source_name,
                "stored_bytes": len(stored),
                "stored_file_sha256": stored_sha,
            }
            entries.append(entry)
            global_source_entries.append(entry)
            if payload_sha not in preserved_payloads:
                relative = f"payloads/sha256/{payload_sha[:2]}/{payload_sha}.json"
                file_entry = put(relative, payload)
                if file_entry["sha256"] != payload_sha:
                    raise ReplayDiscoveryError("preserved payload hash differs from discovery hash")
                payload_inventory.append(
                    {
                        "bytes": len(payload),
                        "path": relative,
                        "payload_sha256": payload_sha,
                    }
                )
                preserved_payloads.add(payload_sha)
        entries.sort(key=lambda entry: entry["name"])
        source_documents.append(
            {
                "directory": os.fspath(Path(source.directory).resolve()),
                "entries": entries,
                "entry_root_sha256": _sha256(canonical_json(entries)),
                "name": source.name,
            }
        )
    if expected_aliases:
        missing = min(expected_aliases)
        raise ReplayDiscoveryError(f"indexed alias missing from sources: {missing[0]}/{missing[1]}")
    if len(preserved_payloads) != int(index["counts"]["unique_payloads"]):
        raise ReplayDiscoveryError("preserved unique-payload count differs from discovery index")

    payload_inventory.sort(key=lambda entry: entry["payload_sha256"])
    payload_inventory_root = _sha256(canonical_json(payload_inventory))
    payload_document = {
        "entries": payload_inventory,
        "entry_root_sha256": payload_inventory_root,
        "format": "generals-bots.lg45-quarantine-payload-inventory",
        "version": 1,
    }
    global_source_entries.sort(key=lambda entry: (entry["source"], entry["name"]))
    source_root = _sha256(canonical_json(global_source_entries))
    source_document = {
        "assertion_scope": "local source-directory bytes observed during preservation",
        "global_entry_root_sha256": source_root,
        "origin_authenticated": False,
        "rights_authenticated": False,
        "sources": source_documents,
    }
    action_entries = [
        {
            "ambiguity_mask_encoding": record["strategy"]["ambiguity_mask_encoding"],
            "ambiguity_seat_mask_rle": record["strategy"]["ambiguity_seat_mask_rle"],
            "ambiguous_actor_actions": record["strategy"]["ambiguous_actor_actions"],
            "build_events": record["strategy"]["build_events"],
            "build_event_source": "ticks[*].built validated against state transitions",
            "exact_rule_compatible": record["exact_rule_compatible"],
            "payload_sha256": record["payload_sha256"],
            "total_ticks": record["total_ticks"],
            "unexplained_tick_indices": record["strategy"]["unexplained_tick_indices"],
        }
        for record in index["records"]
    ]
    action_entries.sort(key=lambda entry: entry["payload_sha256"])
    action_root = _sha256(canonical_json(action_entries))
    action_document = {
        "admission_status": QUARANTINE_STATUS,
        "entries": action_entries,
        "entry_root_sha256": action_root,
        "format": "generals-bots.lg45-quarantine-action-attestations",
        "version": 1,
    }
    dossier = _candidate_dossier(index)
    dossier_root = _sha256(canonical_json(dossier["entries"]))
    dossier["entry_root_sha256"] = dossier_root

    put("index.json", _canonical_document(index))
    put("payload_inventory.json", _canonical_document(payload_document))
    put("source_directory_attestations.json", _canonical_document(source_document))
    put("action_attestations.json", _canonical_document(action_document))
    put("candidate_dossier.json", _canonical_document(dossier))
    written.sort(key=lambda entry: entry["path"])
    artifact_root = _sha256(canonical_json(written))
    manifest = {
        "admission_status": QUARANTINE_STATUS,
        "counts": {
            "action_attestations": len(action_entries),
            "candidate_dossier_entries": len(dossier["entries"]),
            "source_aliases": len(global_source_entries),
            "unique_payloads": len(payload_inventory),
        },
        "files": written,
        "format": QUARANTINE_FORMAT,
        "origin_authenticated": False,
        "rights_authenticated": False,
        "roots": {
            "action_attestations_sha256": action_root,
            "artifact_file_inventory_sha256": artifact_root,
            "candidate_dossier_sha256": dossier_root,
            "discovery_index_sha256": index_sha,
            "payload_inventory_sha256": payload_inventory_root,
            "source_directory_attestations_sha256": source_root,
        },
        "training_use_authorized": False,
        "version": QUARANTINE_VERSION,
    }
    _atomic_write_new(root / "MANIFEST.json", _canonical_document(manifest))
    return verify_quarantine(root)


def verify_quarantine(root: Path) -> dict[str, Any]:
    """Verify every preserved byte plus all inventory and attestation roots."""

    root = Path(root)
    manifest_bytes = (root / "MANIFEST.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    if manifest.get("admission_status") != QUARANTINE_STATUS:
        raise ReplayDiscoveryError("quarantine admission status is missing or unsafe")
    files = manifest.get("files")
    if not isinstance(files, list):
        raise ReplayDiscoveryError("quarantine manifest file inventory is invalid")
    if _sha256(canonical_json(files)) != manifest["roots"]["artifact_file_inventory_sha256"]:
        raise ReplayDiscoveryError("quarantine artifact file-inventory root mismatch")
    verified_bytes = len(manifest_bytes)
    for entry in files:
        relative = Path(entry["path"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ReplayDiscoveryError("quarantine manifest contains an unsafe path")
        payload = (root / relative).read_bytes()
        if len(payload) != entry["bytes"] or _sha256(payload) != entry["sha256"]:
            raise ReplayDiscoveryError(f"quarantine file hash mismatch: {relative}")
        verified_bytes += len(payload)

    payload_document = json.loads((root / "payload_inventory.json").read_bytes())
    payload_entries = payload_document["entries"]
    payload_root = _sha256(canonical_json(payload_entries))
    if (
        payload_root != payload_document["entry_root_sha256"]
        or payload_root != manifest["roots"]["payload_inventory_sha256"]
    ):
        raise ReplayDiscoveryError("quarantine payload-inventory root mismatch")
    payload_bytes = 0
    for entry in payload_entries:
        payload = (root / entry["path"]).read_bytes()
        if len(payload) != entry["bytes"] or _sha256(payload) != entry["payload_sha256"]:
            raise ReplayDiscoveryError(f"preserved payload hash mismatch: {entry['payload_sha256']}")
        payload_bytes += len(payload)

    source_document = json.loads((root / "source_directory_attestations.json").read_bytes())
    source_entries = sorted(
        (entry for source in source_document["sources"] for entry in source["entries"]),
        key=lambda entry: (entry["source"], entry["name"]),
    )
    source_root = _sha256(canonical_json(source_entries))
    if (
        source_root != source_document["global_entry_root_sha256"]
        or source_root != manifest["roots"]["source_directory_attestations_sha256"]
    ):
        raise ReplayDiscoveryError("quarantine source-attestation root mismatch")

    action_document = json.loads((root / "action_attestations.json").read_bytes())
    action_root = _sha256(canonical_json(action_document["entries"]))
    if (
        action_root != action_document["entry_root_sha256"]
        or action_root != manifest["roots"]["action_attestations_sha256"]
    ):
        raise ReplayDiscoveryError("quarantine action-attestation root mismatch")
    stored_index = json.loads((root / "index.json").read_bytes())
    if _validated_index_sha256(stored_index) != manifest["roots"]["discovery_index_sha256"]:
        raise ReplayDiscoveryError("quarantine discovery-index root mismatch")
    dossier = json.loads((root / "candidate_dossier.json").read_bytes())
    if _sha256(canonical_json(dossier["entries"])) != manifest["roots"]["candidate_dossier_sha256"]:
        raise ReplayDiscoveryError("quarantine dossier root mismatch")
    return {
        "artifact_file_inventory_sha256": manifest["roots"]["artifact_file_inventory_sha256"],
        "files_verified": len(files) + 1,
        "manifest_sha256": _sha256(manifest_bytes),
        "payload_bytes": payload_bytes,
        "root": os.fspath(root),
        "source_aliases": len(source_entries),
        "unique_payloads": len(payload_entries),
        "verified_bytes": verified_bytes,
    }


def summary(index: Mapping[str, Any]) -> dict[str, Any]:
    """Compact deterministic view suitable for terminal reporting."""

    return {
        "counts": index["counts"],
        "dimensions": index["dimensions"],
        "format": index["format"],
        "index_sha256": index["index_sha256"],
        "players": index["players"],
        "provenance": index["provenance"],
        "reference": index["reference"],
        "sources": index["sources"],
        "strategy_tags": index["strategy_tags"],
        "version": index["version"],
    }


__all__ = [
    "DEFAULT_RESERVED_THREADS",
    "DEFAULT_WORKER_CAP",
    "QUARANTINE_FORMAT",
    "QUARANTINE_STATUS",
    "QUARANTINE_VERSION",
    "DiscoveryPerformance",
    "FORMAT",
    "ReplayDiscoveryError",
    "Source",
    "VERSION",
    "canonical_board_sha256",
    "canonical_json",
    "discover",
    "recommended_workers",
    "reconstruct_actions",
    "preserve_quarantine",
    "summary",
    "verify_quarantine",
    "write_discovery_index",
    "validate_replay",
]
