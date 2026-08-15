"""Streaming, public-only coverage audit for LG-45 scripted rollout lanes."""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
from typing import Iterable, Mapping

import numpy as np

from training import policy as P
from training import wire as W
from training.lg45 import corpus_rollout as CR


@dataclass(frozen=True)
class CoverageGates:
    """Advisory production/pilot gates, serialized into the run contract."""

    min_frontier_move_rate: float = 0.75
    max_builder_pass_rate: float = 0.50
    min_builder_builds_per_million: float = 500.0
    min_first_build_turn_110_180_fraction: float = 0.60
    min_first_build_distance_6_9_fraction: float = 0.60
    min_terminations_per_million: float = 10.0
    min_deathtouch_terminations_per_million: float = 5.0

    def __post_init__(self) -> None:
        for name, value in asdict(self).items():
            if type(value) not in (int, float) or not np.isfinite(value) or value < 0:
                raise ValueError(f"coverage gate {name} must be finite and nonnegative")
        for name in (
            "min_frontier_move_rate",
            "max_builder_pass_rate",
            "min_first_build_turn_110_180_fraction",
            "min_first_build_distance_6_9_fraction",
        ):
            if getattr(self, name) > 1:
                raise ValueError(f"coverage gate {name} must lie in 0..1")


_FRONTIER_ROUTES = frozenset(
    (CR.SCRIPT_ROUTES["collector"], CR.SCRIPT_ROUTES["frontier_sweep"])
)
_BUILDER_ROUTES = frozenset(
    (
        CR.SCRIPT_ROUTES["build_economy"],
        CR.SCRIPT_ROUTES["builder_seed"],
        CR.SCRIPT_ROUTES["builder_chain"],
    )
)
_DIRECTIONS = ((-1, 0), (1, 0), (0, -1), (0, 1))


def _counter() -> dict[str, int]:
    return {"actor_turns": 0, "move_actions": 0, "pass_actions": 0, "build_actions": 0}


def _add(counter: dict[str, int], kinds: np.ndarray) -> None:
    counter["actor_turns"] += int(kinds.size)
    counter["move_actions"] += int(np.count_nonzero(kinds == P.ENGINE_KIND_MOVE))
    counter["pass_actions"] += int(np.count_nonzero(kinds == P.ENGINE_KIND_PASS))
    counter["build_actions"] += int(np.count_nonzero(kinds == P.ENGINE_KIND_BUILD))


def _rates(counter: Mapping[str, int]) -> dict[str, int | float]:
    turns = int(counter["actor_turns"])
    scale = max(turns, 1)
    return {
        **{name: int(value) for name, value in counter.items()},
        "move_rate": float(counter["move_actions"] / scale),
        "pass_rate": float(counter["pass_actions"] / scale),
        "builds_per_million": float(counter["build_actions"] * 1_000_000 / scale),
    }


def _terrain_distance(mountains: np.ndarray, source: tuple[int, int], target: tuple[int, int]) -> int | None:
    height, width = mountains.shape
    queue = deque([(source[0], source[1], 0)])
    seen = {source}
    while queue:
        row, col, distance = queue.popleft()
        if (row, col) == target:
            return distance
        for delta_row, delta_col in _DIRECTIONS:
            nxt = row + delta_row, col + delta_col
            if (
                0 <= nxt[0] < height
                and 0 <= nxt[1] < width
                and nxt not in seen
                and not bool(mountains[nxt])
            ):
                seen.add(nxt)
                queue.append((nxt[0], nxt[1], distance + 1))
    return None


def audit_public_shards(
    shards: Iterable[Mapping[str, np.ndarray]],
) -> dict[str, object]:
    """Stream chronological public shards into route/build/termination metrics."""

    route_counts = {route: _counter() for route in range(1, len(CR.SCRIPT_NAMES) + 1)}
    frontier = _counter()
    builders = _counter()
    actor_turns = 0
    terminated_games = 0
    deathtouch_terminations = 0
    episode_mountains: dict[tuple[int, int, int], np.ndarray] = {}
    first_build_seen: set[tuple[int, int, int]] = set()
    first_turns: list[int] = []
    first_distances: list[int] = []
    first_distance_unknown = 0

    for arrays in shards:
        actions = np.asarray(arrays["actions"])
        routes = np.asarray(arrays["behavior_policy_id"])
        turns = np.asarray(arrays["wire_turn"])
        types = np.asarray(arrays["wire_type"])
        owners = np.asarray(arrays["wire_owner"])
        lanes = np.asarray(arrays["episode_lane"])
        sequences = np.asarray(arrays["episode_sequence"])
        steps = np.asarray(arrays["episode_step"])
        terminated = np.asarray(arrays["terminated"], dtype=bool)
        winner = np.asarray(arrays["winner"])
        if actions.shape[:3] != routes.shape or turns.shape != routes.shape:
            raise ValueError("public coverage action/route/turn shapes disagree")
        if types.shape[:3] != routes.shape or owners.shape != types.shape:
            raise ValueError("public coverage wire-grid shapes disagree")
        kinds = actions[..., 0]
        actor_turns += int(kinds.size)
        for route in route_counts:
            selected = kinds[routes == route]
            _add(route_counts[route], selected)
            if route in _FRONTIER_ROUTES:
                _add(frontier, selected)
            if route in _BUILDER_ROUTES:
                _add(builders, selected)

        time_steps, lane_count = actions.shape[:2]
        for time_index in range(time_steps):
            for lane_index in range(lane_count):
                lane = int(lanes[time_index, lane_index])
                sequence = int(sequences[time_index, lane_index])
                if int(steps[time_index, lane_index]) == 0:
                    for seat in range(2):
                        key = (lane, sequence, seat)
                        episode_mountains[key] = np.asarray(
                            np.isin(
                                types[time_index, lane_index, seat],
                                (W.TYPE_MOUNTAIN, W.TYPE_STRUCTURE_IN_FOG),
                            ),
                            dtype=bool,
                        )

                for seat in range(2):
                    key = (lane, sequence, seat)
                    action = actions[time_index, lane_index, seat]
                    route = int(routes[time_index, lane_index, seat])
                    if (
                        int(action[0]) == P.ENGINE_KIND_BUILD
                        and route in _BUILDER_ROUTES
                        and key not in first_build_seen
                    ):
                        first_build_seen.add(key)
                        first_turns.append(int(turns[time_index, lane_index, seat]))
                        general = np.argwhere(
                            (types[time_index, lane_index, seat] == W.TYPE_GENERAL)
                            & (owners[time_index, lane_index, seat] == W.OWNER_ME)
                        )
                        mountains = episode_mountains.get(key)
                        if mountains is None or general.shape != (1, 2):
                            first_distance_unknown += 1
                        else:
                            distance = _terrain_distance(
                                mountains,
                                (int(general[0, 0]), int(general[0, 1])),
                                (int(action[1]), int(action[2])),
                            )
                            if distance is None:
                                first_distance_unknown += 1
                            else:
                                first_distances.append(distance)

                if terminated[time_index, lane_index]:
                    terminated_games += 1
                    turn = int(turns[time_index, lane_index, 0])
                    touches = []
                    for seat in range(2):
                        action = actions[time_index, lane_index, seat]
                        if int(action[0]) != P.ENGINE_KIND_MOVE:
                            continue
                        row, col, direction = map(int, action[1:4])
                        if not 0 <= direction < len(_DIRECTIONS):
                            continue
                        destination = (
                            row + _DIRECTIONS[direction][0],
                            col + _DIRECTIONS[direction][1],
                        )
                        if not (0 <= destination[0] < types.shape[-2] and 0 <= destination[1] < types.shape[-1]):
                            continue
                        touches.append(
                            types[time_index, lane_index, seat][destination] == W.TYPE_GENERAL
                            and owners[time_index, lane_index, seat][destination] == W.OWNER_OPP
                            and (int(winner[time_index, lane_index]) in (seat, -1))
                        )
                    if turn >= 800 and any(touches):
                        deathtouch_terminations += 1

    scale = max(actor_turns, 1)
    first_count = len(first_turns)
    distance_count = len(first_distances)
    return {
        "actor_turns": actor_turns,
        "routes": {
            CR.SCRIPT_NAMES[route - 1]: _rates(route_counts[route])
            for route in route_counts
        },
        "frontier": _rates(frontier),
        "builders": _rates(builders),
        "first_builds": {
            "count": first_count,
            "turn_110_180_count": int(sum(110 <= turn <= 180 for turn in first_turns)),
            "turn_110_180_fraction": float(
                sum(110 <= turn <= 180 for turn in first_turns) / max(first_count, 1)
            ),
            "median_turn": float(np.median(first_turns)) if first_turns else None,
            "distance_known_count": distance_count,
            "distance_unknown_count": first_distance_unknown,
            "distance_6_9_count": int(sum(6 <= distance <= 9 for distance in first_distances)),
            "distance_6_9_fraction": float(
                sum(6 <= distance <= 9 for distance in first_distances)
                / max(distance_count, 1)
            ),
            "median_distance": float(np.median(first_distances)) if first_distances else None,
        },
        "terminations": {
            "count": terminated_games,
            "per_million_actor_turns": float(terminated_games * 1_000_000 / scale),
            "visible_general_touch_count": deathtouch_terminations,
            "visible_general_touch_per_million_actor_turns": float(
                deathtouch_terminations * 1_000_000 / scale
            ),
        },
    }


def evaluate_coverage_gates(
    metrics: Mapping[str, object], gates: CoverageGates
) -> dict[str, object]:
    """Evaluate every serialized advisory gate with explicit operands."""

    frontier = metrics["frontier"]
    builders = metrics["builders"]
    first = metrics["first_builds"]
    terminations = metrics["terminations"]
    specifications = (
        ("frontier_move_rate", frontier["move_rate"], ">=", gates.min_frontier_move_rate),
        ("builder_pass_rate", builders["pass_rate"], "<=", gates.max_builder_pass_rate),
        ("builder_builds_per_million", builders["builds_per_million"], ">=", gates.min_builder_builds_per_million),
        ("first_build_turn_110_180_fraction", first["turn_110_180_fraction"], ">=", gates.min_first_build_turn_110_180_fraction),
        ("first_build_distance_6_9_fraction", first["distance_6_9_fraction"], ">=", gates.min_first_build_distance_6_9_fraction),
        ("terminations_per_million", terminations["per_million_actor_turns"], ">=", gates.min_terminations_per_million),
        ("deathtouch_terminations_per_million", terminations["visible_general_touch_per_million_actor_turns"], ">=", gates.min_deathtouch_terminations_per_million),
    )
    checks = {}
    for name, actual, operator, threshold in specifications:
        passed = actual >= threshold if operator == ">=" else actual <= threshold
        checks[name] = {
            "actual": float(actual),
            "operator": operator,
            "passed": bool(passed),
            "threshold": float(threshold),
        }
    return {"advisory": True, "passed": all(item["passed"] for item in checks.values()), "checks": checks}
