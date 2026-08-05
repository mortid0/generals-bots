#!/usr/bin/env python3
"""Generate or verify the canonical Stage 1 wire/memory replay fixture."""
from __future__ import annotations

import argparse
import hashlib
import sys
from collections import deque
from pathlib import Path

import jax
import jax.numpy as jnp
import jax.random as jrandom
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from training import memory as M  # noqa: E402
from training import wire as W  # noqa: E402
from training.golden import (  # noqa: E402
    GoldenScenario,
    GoldenStep,
    parse_golden,
    replay_golden,
    serialize_golden,
)
from generals.core import game  # noqa: E402
from generals.core.env import GeneralsEnv  # noqa: E402
from generals.core.grid import generate_grid  # noqa: E402
from generals.modifiers import build_castles as build_castles_modifier  # noqa: E402

DEFAULT_OUTPUT = REPO_ROOT / "tests" / "goldens" / "stage1_memory_v1.txt"


def _frame(
    type_rows,
    *,
    owners=(),
    armies=(),
    turn=0,
    my_land=1,
    my_army=1,
    opp_land=1,
    opp_army=1,
):
    type_grid = jnp.asarray(type_rows, dtype=jnp.int32)
    owner_grid = jnp.zeros(type_grid.shape, dtype=jnp.int32)
    army_grid = jnp.zeros(type_grid.shape, dtype=jnp.int32)
    for row, col, value in owners:
        owner_grid = owner_grid.at[row, col].set(value)
    for row, col, value in armies:
        army_grid = army_grid.at[row, col].set(value)
    return W.WireFrame(
        type_grid=type_grid,
        owner_grid=owner_grid,
        army_grid=army_grid,
        turn=jnp.int32(turn),
        my_land=jnp.int32(my_land),
        my_army=jnp.int32(my_army),
        opp_land=jnp.int32(opp_land),
        opp_army=jnp.int32(opp_army),
    )


def _record(scenario_id, inputs):
    memory = None
    snapshot = None
    steps = []
    for operation, step_id, frame in inputs:
        if operation in {"INIT", "RESET"}:
            snapshot = M.init_snapshot(frame)
            memory = snapshot.memory
        elif operation == "UPDATE":
            if memory is None:
                raise ValueError(f"{scenario_id}: UPDATE before INIT")
            snapshot = M.update_snapshot(memory, frame)
            memory = snapshot.memory
        elif operation == "RESUME":
            if snapshot is None:
                raise ValueError(f"{scenario_id}: RESUME before INIT")
            resumed_frame, memory = M.resume(snapshot)
            for field in frame._fields:
                actual = np.asarray(getattr(resumed_frame, field))
                expected = np.asarray(getattr(frame, field))
                if (
                    actual.dtype != expected.dtype
                    or actual.shape != expected.shape
                    or not np.array_equal(actual, expected)
                ):
                    raise ValueError(
                        f"{scenario_id}: RESUME frame differs in {field}"
                    )
        else:
            raise ValueError(f"{scenario_id}: unknown operation {operation}")
        steps.append(
            GoldenStep(
                operation=operation,
                step_id=step_id,
                frame=frame,
                expected=memory,
            )
        )
    return GoldenScenario(scenario_id=scenario_id, steps=tuple(steps))


def _frame0_mountains_hidden_general():
    frame0 = _frame(
        [
            [W.TYPE_GENERAL, W.TYPE_MOUNTAIN, W.TYPE_FOG, W.TYPE_STRUCTURE_IN_FOG, W.TYPE_FOG],
            [W.TYPE_PLAIN, W.TYPE_PLAIN, W.TYPE_FOG, W.TYPE_FOG, W.TYPE_FOG],
            [W.TYPE_FOG, W.TYPE_FOG, W.TYPE_STRUCTURE_IN_FOG, W.TYPE_FOG, W.TYPE_FOG],
            [W.TYPE_FOG, W.TYPE_FOG, W.TYPE_FOG, W.TYPE_FOG, W.TYPE_FOG],
        ],
        owners=[(0, 0, W.OWNER_ME)],
        armies=[(0, 0, 1)],
        my_land=1,
        my_army=1,
        opp_land=1,
        opp_army=1,
    )
    return _record(
        "frame0_mountains_hidden_general",
        [("INIT", "initial_frame", frame0)],
    )


def _castle_lifecycle_and_stale_army():
    initial_rows = [
        [W.TYPE_GENERAL, W.TYPE_PLAIN, W.TYPE_PLAIN, W.TYPE_FOG, W.TYPE_STRUCTURE_IN_FOG],
        [W.TYPE_PLAIN, W.TYPE_PLAIN, W.TYPE_PLAIN, W.TYPE_FOG, W.TYPE_FOG],
        [W.TYPE_PLAIN, W.TYPE_PLAIN, W.TYPE_PLAIN, W.TYPE_FOG, W.TYPE_FOG],
    ]
    initial = _frame(
        initial_rows,
        owners=[
            (0, 0, W.OWNER_ME),
            (1, 1, W.OWNER_ME),
            (1, 2, W.OWNER_OPP),
        ],
        armies=[
            (0, 0, 1),
            (1, 1, 3),
            (1, 2, 8),
        ],
        my_land=2,
        my_army=4,
        opp_land=2,
        opp_army=9,
    )
    fogged_rows = [
        [W.TYPE_GENERAL, W.TYPE_PLAIN, W.TYPE_FOG, W.TYPE_FOG, W.TYPE_STRUCTURE_IN_FOG],
        [W.TYPE_PLAIN, W.TYPE_PLAIN, W.TYPE_STRUCTURE_IN_FOG, W.TYPE_FOG, W.TYPE_FOG],
        [W.TYPE_FOG, W.TYPE_FOG, W.TYPE_FOG, W.TYPE_FOG, W.TYPE_FOG],
    ]
    born = _frame(
        fogged_rows,
        owners=[(0, 0, W.OWNER_ME)],
        armies=[(0, 0, 2)],
        turn=1,
        my_army=2,
        opp_land=2,
        opp_army=9,
    )
    aged = _frame(
        fogged_rows,
        owners=[(0, 0, W.OWNER_ME)],
        armies=[(0, 0, 3)],
        turn=2,
        my_army=3,
        opp_land=2,
        opp_army=9,
    )
    visible_castle_rows = [
        [W.TYPE_GENERAL, W.TYPE_PLAIN, W.TYPE_PLAIN, W.TYPE_FOG, W.TYPE_STRUCTURE_IN_FOG],
        [W.TYPE_PLAIN, W.TYPE_PLAIN, W.TYPE_CASTLE, W.TYPE_FOG, W.TYPE_FOG],
        [W.TYPE_PLAIN, W.TYPE_PLAIN, W.TYPE_PLAIN, W.TYPE_FOG, W.TYPE_FOG],
    ]
    enemy_castle = _frame(
        visible_castle_rows,
        owners=[
            (0, 0, W.OWNER_ME),
            (1, 1, W.OWNER_ME),
            (1, 2, W.OWNER_OPP),
        ],
        armies=[
            (0, 0, 4),
            (1, 1, 2),
            (1, 2, 5),
        ],
        turn=3,
        my_land=2,
        my_army=6,
        opp_land=2,
        opp_army=6,
    )
    own_castle = _frame(
        visible_castle_rows,
        owners=[
            (0, 0, W.OWNER_ME),
            (1, 1, W.OWNER_ME),
            (1, 2, W.OWNER_ME),
        ],
        armies=[
            (0, 0, 5),
            (1, 1, 2),
            (1, 2, 11),
        ],
        turn=4,
        my_land=3,
        my_army=18,
        opp_land=1,
        opp_army=1,
    )
    return _record(
        "castle_lifecycle_and_stale_army",
        [
            ("INIT", "plain_seen_with_enemy_army", initial),
            ("UPDATE", "castle_born_under_fog", born),
            ("UPDATE", "fog_age_increments", aged),
            ("UPDATE", "enemy_castle_visible", enemy_castle),
            ("UPDATE", "castle_captured", own_castle),
        ],
    )


def _enemy_general_refog():
    visible = _frame(
        [
            [W.TYPE_GENERAL, W.TYPE_PLAIN, W.TYPE_FOG, W.TYPE_STRUCTURE_IN_FOG],
            [W.TYPE_PLAIN, W.TYPE_PLAIN, W.TYPE_GENERAL, W.TYPE_FOG],
            [W.TYPE_FOG, W.TYPE_FOG, W.TYPE_FOG, W.TYPE_FOG],
        ],
        owners=[
            (0, 0, W.OWNER_ME),
            (1, 1, W.OWNER_ME),
            (1, 2, W.OWNER_OPP),
        ],
        armies=[
            (0, 0, 3),
            (1, 1, 2),
            (1, 2, 9),
        ],
        turn=0,
        my_land=2,
        my_army=5,
        opp_army=9,
    )
    hidden_rows = [
        [W.TYPE_GENERAL, W.TYPE_PLAIN, W.TYPE_FOG, W.TYPE_STRUCTURE_IN_FOG],
        [W.TYPE_PLAIN, W.TYPE_PLAIN, W.TYPE_FOG, W.TYPE_FOG],
        [W.TYPE_FOG, W.TYPE_FOG, W.TYPE_FOG, W.TYPE_FOG],
    ]
    hidden1 = _frame(
        hidden_rows,
        owners=[(0, 0, W.OWNER_ME)],
        armies=[(0, 0, 4)],
        turn=1,
        my_army=4,
        opp_army=10,
    )
    hidden2 = _frame(
        hidden_rows,
        owners=[(0, 0, W.OWNER_ME)],
        armies=[(0, 0, 5)],
        turn=2,
        my_army=5,
        opp_army=11,
    )
    return _record(
        "enemy_general_refog",
        [
            ("INIT", "enemy_general_visible", visible),
            ("UPDATE", "enemy_general_hidden", hidden1),
            ("UPDATE", "enemy_general_still_hidden", hidden2),
        ],
    )


def _continuation_and_reset():
    initial = _frame(
        [
            [W.TYPE_GENERAL, W.TYPE_PLAIN, W.TYPE_PLAIN, W.TYPE_PLAIN, W.TYPE_PLAIN],
            [W.TYPE_PLAIN, W.TYPE_PLAIN, W.TYPE_PLAIN, W.TYPE_PLAIN, W.TYPE_GENERAL],
            [W.TYPE_STRUCTURE_IN_FOG, W.TYPE_FOG, W.TYPE_PLAIN, W.TYPE_PLAIN, W.TYPE_PLAIN],
        ],
        owners=[
            (0, 0, W.OWNER_ME),
            (1, 2, W.OWNER_OPP),
            (1, 3, W.OWNER_ME),
            (1, 4, W.OWNER_OPP),
        ],
        armies=[
            (0, 0, 2),
            (1, 2, 6),
            (1, 3, 3),
            (1, 4, 12),
        ],
        turn=0,
        my_land=2,
        my_army=5,
        opp_land=2,
        opp_army=18,
    )
    snapshot = _frame(
        [
            [W.TYPE_GENERAL, W.TYPE_PLAIN, W.TYPE_FOG, W.TYPE_FOG, W.TYPE_FOG],
            [W.TYPE_PLAIN, W.TYPE_PLAIN, W.TYPE_STRUCTURE_IN_FOG, W.TYPE_FOG, W.TYPE_FOG],
            [W.TYPE_STRUCTURE_IN_FOG, W.TYPE_FOG, W.TYPE_FOG, W.TYPE_FOG, W.TYPE_FOG],
        ],
        owners=[(0, 0, W.OWNER_ME)],
        armies=[(0, 0, 3)],
        turn=1,
        my_army=3,
        opp_land=2,
        opp_army=19,
    )
    next_frame = snapshot._replace(
        turn=jnp.int32(2),
        my_army=jnp.int32(4),
        army_grid=snapshot.army_grid.at[0, 0].set(4),
    )
    reset = _frame(
        [
            [W.TYPE_GENERAL, W.TYPE_MOUNTAIN, W.TYPE_FOG, W.TYPE_FOG, W.TYPE_FOG],
            [W.TYPE_PLAIN, W.TYPE_PLAIN, W.TYPE_FOG, W.TYPE_FOG, W.TYPE_FOG],
            [W.TYPE_FOG, W.TYPE_FOG, W.TYPE_FOG, W.TYPE_FOG, W.TYPE_STRUCTURE_IN_FOG],
        ],
        owners=[(0, 0, W.OWNER_ME)],
        armies=[(0, 0, 1)],
        turn=0,
    )
    return _record(
        "continuation_and_reset",
        [
            ("INIT", "continuation_source", initial),
            ("UPDATE", "snapshot_after_observation", snapshot),
            ("RESUME", "snapshot_frame_not_reobserved", snapshot),
            ("UPDATE", "first_new_frame", next_frame),
            ("RESET", "fresh_episode", reset),
        ],
    )


_PASS = jnp.asarray([1, 0, 0, 0, 0], dtype=jnp.int32)
_DIRECTIONS = ((-1, 0), (1, 0), (0, -1), (0, 1))


def _shortest_path(passable, start, goal):
    """Return the deterministic row/column path between two cells."""
    height, width = passable.shape
    frontier = deque([start])
    previous = {start: None}
    while frontier:
        row, col = frontier.popleft()
        if (row, col) == goal:
            break
        for d_row, d_col in _DIRECTIONS:
            neighbor = (row + d_row, col + d_col)
            n_row, n_col = neighbor
            if (
                0 <= n_row < height
                and 0 <= n_col < width
                and passable[neighbor]
                and neighbor not in previous
            ):
                previous[neighbor] = (row, col)
                frontier.append(neighbor)
    if goal not in previous:
        raise ValueError("competition fixture generals are disconnected")

    path = []
    cell = goal
    while cell is not None:
        path.append(cell)
        cell = previous[cell]
    return tuple(reversed(path))


def _move_action(source, destination):
    delta = (destination[0] - source[0], destination[1] - source[1])
    try:
        direction = _DIRECTIONS.index(delta)
    except ValueError as error:
        raise ValueError(
            f"non-adjacent fixture move {source} -> {destination}"
        ) from error
    return jnp.asarray([0, source[0], source[1], direction, 0], dtype=jnp.int32)


def _competition_engine_18x21():
    """Record a pristine competition game through a long real refogging run."""
    height, width = 18, 21
    env = GeneralsEnv(mode="competition", pool_size=1)
    grid = generate_grid(
        jrandom.PRNGKey(32),
        grid_dims=(height, width),
        pad_to=env.pad_to,
        mountain_density_range=env.mountain_density_range,
        num_castles_range=env.num_castles_range,
        min_generals_distance=env.min_generals_distance,
        max_generals_distance=env.max_generals_distance,
        castle_val_range=env.castle_val_range,
    )
    grid = build_castles_modifier.strip_neutral_castles(grid)[:height, :width]
    state = game.create_initial_state(
        grid.astype(jnp.int32), grid_dims=(height, width)
    )
    pool = jax.tree.map(lambda leaf: leaf[None], state)

    general_0 = tuple(int(value) for value in state.general_positions[0])
    general_1 = tuple(int(value) for value in state.general_positions[1])
    path = _shortest_path(np.asarray(state.passable), general_0, general_1)
    if len(path) - 1 != 17:
        raise ValueError(
            "competition fixture seed 32 walking distance changed: "
            f"got {len(path) - 1}, expected 17"
        )

    # Both untouched generals naturally reach ten army at turn 18. Player 0
    # advances nine edges through turn 26; player 1 advances seven through turn
    # 24, waits beside that frontier, and captures it at turn 27. Losing the
    # frontier makes three previously visible cells enter fog on frame 28, then
    # passing through frame 42 ages them from 1 through 15.
    player_0_start = 18
    player_0_moves = 9
    player_1_start = 18
    player_1_moves = 7
    capture_turn = 27
    capture_target = path[player_0_moves]
    capture_source = path[player_0_moves + 1]

    inputs = []
    for turn in range(43):
        frame = W.encode_wire(game.get_observation(state, 0))
        operation = "INIT" if turn == 0 else "UPDATE"
        inputs.append((operation, f"engine_turn_{turn:02d}", frame))
        if turn == 42:
            break

        player_0_action = _PASS
        if player_0_start <= turn < player_0_start + player_0_moves:
            path_index = turn - player_0_start
            player_0_action = _move_action(
                path[path_index], path[path_index + 1]
            )

        player_1_action = _PASS
        if player_1_start <= turn < player_1_start + player_1_moves:
            path_index = len(path) - 1 - (turn - player_1_start)
            player_1_action = _move_action(
                path[path_index], path[path_index - 1]
            )
        elif turn == capture_turn:
            player_1_action = _move_action(capture_source, capture_target)

        actions = jnp.stack([player_0_action, player_1_action])
        timestep, state = env.step(state, actions, pool)
        if turn == capture_turn and (
            bool(state.ownership[0][capture_target])
            or not bool(state.ownership[1][capture_target])
        ):
            raise ValueError("competition fixture frontier capture did not execute")
        if bool(timestep.terminated) or bool(timestep.truncated):
            raise ValueError("competition fixture ended before frame 43")

    return _record("competition_engine_18x21", inputs)


def _competition_contact_18x21():
    """Record a real build-and-contact trajectory on a competition rectangle.

    The earlier long opening deliberately stops before either persistent
    discovery occurs. Stage 11 needs one deployment-sized sequence in which
    the actor first builds a castle, then walks far enough to reveal the enemy
    general. Decisions below are state-driven rather than tied to exact turn
    numbers, so a harmless production-phase change does not silently turn the
    fixture into an impossible script.
    """
    height, width = 18, 21
    env = GeneralsEnv(mode="competition", pool_size=1)
    grid = generate_grid(
        jrandom.PRNGKey(32),
        grid_dims=(height, width),
        pad_to=env.pad_to,
        mountain_density_range=env.mountain_density_range,
        num_castles_range=env.num_castles_range,
        min_generals_distance=env.min_generals_distance,
        max_generals_distance=env.max_generals_distance,
        castle_val_range=env.castle_val_range,
    )
    grid = build_castles_modifier.strip_neutral_castles(grid)[:height, :width]
    state = game.create_initial_state(
        grid.astype(jnp.int32), grid_dims=(height, width)
    )
    pool = jax.tree.map(lambda leaf: leaf[None], state)

    general_0 = tuple(int(value) for value in state.general_positions[0])
    general_1 = tuple(int(value) for value in state.general_positions[1])
    path = _shortest_path(np.asarray(state.passable), general_0, general_1)
    if len(path) - 1 != 17:
        raise ValueError(
            "competition contact seed walking distance changed: "
            f"got {len(path) - 1}, expected 17"
        )

    build_index = 7
    reveal_index = len(path) - 2
    path_index = 0
    built = False
    inputs = []
    for _ in range(240):
        frame = W.encode_wire(game.get_observation(state, 0))
        operation = "INIT" if not inputs else "UPDATE"
        inputs.append(
            (operation, f"contact_turn_{int(state.time):03d}", frame)
        )

        enemy_visible = bool(
            jnp.any(
                (frame.type_grid == W.TYPE_GENERAL)
                & (frame.owner_grid == W.OWNER_OPP)
            )
        )
        if built and enemy_visible:
            break

        action_0 = _PASS
        if not built:
            if path_index == 0 and int(state.armies[general_0]) < 50:
                pass
            elif path_index < build_index:
                action_0 = _move_action(
                    path[path_index], path[path_index + 1]
                )
                path_index += 1
            else:
                build_cost = int(
                    build_castles_modifier.build_cost_grid(state, 0)[
                        path[build_index]
                    ]
                )
                if int(state.armies[path[build_index]]) >= build_cost:
                    action_0 = jnp.asarray(
                        [2, path[build_index][0], path[build_index][1], 0, 0],
                        dtype=jnp.int32,
                    )
                    built = True
        elif path_index < reveal_index:
            steps_left = reveal_index - path_index
            if int(state.armies[path[path_index]]) >= steps_left + 2:
                action_0 = _move_action(
                    path[path_index], path[path_index + 1]
                )
                path_index += 1

        actions = jnp.stack([action_0, _PASS])
        timestep, state = env.step(state, actions, pool)
        if bool(timestep.terminated) or bool(timestep.truncated):
            raise ValueError("competition contact fixture ended before discovery")
    else:
        raise ValueError("competition contact fixture exceeded 240 turns")

    if not bool(state.castles[path[build_index]]):
        raise ValueError("competition contact fixture castle was not built")
    scenario = _record("competition_contact_18x21", inputs)
    final = scenario.steps[-1].expected
    if not bool(jnp.any(final.known_castles)):
        raise ValueError("competition contact fixture did not remember a castle")
    if not bool(jnp.any(final.enemy_general)):
        raise ValueError(
            "competition contact fixture did not discover the enemy general"
        )
    return scenario


def build_scenarios():
    """Build the deterministic semantic cases in canonical order."""
    return (
        _frame0_mountains_hidden_general(),
        _castle_lifecycle_and_stale_army(),
        _enemy_general_refog(),
        _continuation_and_reset(),
        _competition_engine_18x21(),
        _competition_contact_18x21(),
    )


def canonical_bytes() -> bytes:
    scenarios = build_scenarios()
    text = serialize_golden(scenarios)
    parsed = parse_golden(text)
    replay_golden(parsed)
    return text.encode("ascii")


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="fixture path (default: tests/goldens/stage1_memory_v1.txt)",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="verify the fixture is canonical without rewriting it",
    )
    args = parser.parse_args(argv)

    output = args.output.resolve()
    expected = canonical_bytes()
    if args.check:
        try:
            actual = output.read_bytes()
        except FileNotFoundError:
            print(f"missing Stage 1 golden: {output}", file=sys.stderr)
            return 1
        if actual != expected:
            print(
                f"stale Stage 1 golden: {output} "
                f"(actual sha256={_digest(actual)}, expected sha256={_digest(expected)})",
                file=sys.stderr,
            )
            return 1
        print(f"Stage 1 golden OK: {output} (sha256={_digest(actual)})")
        return 0

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(expected)
    print(f"wrote {output} (sha256={_digest(expected)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
