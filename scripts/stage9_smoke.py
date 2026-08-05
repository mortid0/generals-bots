#!/usr/bin/env python3
"""Fast deterministic CPU smoke for the Stage 9 runtime contracts."""
from __future__ import annotations

import json
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import jax.random as jrandom  # noqa: E402
import numpy as np  # noqa: E402

from generals.core import game  # noqa: E402
from generals.core.env import GeneralsEnv  # noqa: E402
from generals.modifiers import build_castles as BC  # noqa: E402
from generals.modifiers import deathtouch as DT  # noqa: E402
from training import collector as R  # noqa: E402
from training import critic as C  # noqa: E402
from training import deathtouch_reservoir as DR  # noqa: E402
from training import features as F  # noqa: E402
from training import memory as M  # noqa: E402
from training import policy as P  # noqa: E402
from training import tactical as T  # noqa: E402
from training import wire as W  # noqa: E402


UP, DOWN, LEFT, RIGHT = range(4)
PASS = jnp.array([P.ENGINE_KIND_PASS, 0, 0, 0, 0], dtype=jnp.int32)


def _board(*, side: int, turn: int = 0) -> game.GameState:
    grid = jnp.zeros((side, side), dtype=jnp.int32)
    grid = grid.at[0, 0].set(1).at[0, side - 1].set(2)
    return game.create_initial_state(grid)._replace(time=jnp.int32(turn))


def _give(
    state: game.GameState,
    seat: int,
    site: tuple[int, int],
    army: int,
) -> game.GameState:
    row, col = site
    ownership = state.ownership.at[:, row, col].set(False)
    ownership = ownership.at[seat, row, col].set(True)
    return state._replace(
        armies=state.armies.at[row, col].set(jnp.int32(army)),
        ownership=ownership,
        ownership_neutral=state.ownership_neutral.at[row, col].set(False),
    )


def _move(row: int, col: int, direction: int) -> jnp.ndarray:
    return jnp.array(
        [P.ENGINE_KIND_MOVE, row, col, direction, 0], dtype=jnp.int32
    )


def _pass_policy(_params, _inputs, _key):
    return PASS, jnp.float32(0.0)


def _zero_critic(_params, _inputs):
    zero = jnp.float32(0.0)
    return C.CriticOutputs(full_value=zero, opening_value=zero)


def _tree_equal(left, right) -> bool:
    if jax.tree.structure(left) != jax.tree.structure(right):
        return False
    return all(
        np.array_equal(np.asarray(a), np.asarray(b))
        for a, b in zip(jax.tree.leaves(left), jax.tree.leaves(right))
    )


def _feature_smoke() -> dict[str, object]:
    state = _board(side=6)
    state = _give(state, 1, (0, 1), 5)
    state = _give(state, 0, (0, 4), 5)
    scalar_index = {name: i for i, name in enumerate(F.SCALARS)}
    channel_index = {name: i for i, name in enumerate(F.CHANNELS)}

    countdown = []
    active = []
    inputs_at_threshold = None
    for turn in (799, 800, 900):
        current = state._replace(time=jnp.int32(turn))
        frame = W.encode_wire(game.get_observation(current, 0))
        memory = M.init_from_frame(frame)
        inputs = F.actor_inputs(frame, memory, seat=0)
        countdown.append(
            float(inputs.scalars[scalar_index["deathtouch_countdown"]])
        )
        active.append(float(inputs.scalars[scalar_index["deathtouch_active"]]))
        if turn == 800:
            inputs_at_threshold = inputs

    assert inputs_at_threshold is not None
    enemy_touch = float(
        inputs_at_threshold.planes[
            channel_index["touch_threat_sources"], 0, 1
        ]
    )
    own_touch = float(
        inputs_at_threshold.planes[channel_index["own_touch_sources"], 0, 4]
    )
    enemy_general_known = float(
        inputs_at_threshold.planes[
            channel_index["enemy_general_known"], 0, 5
        ]
    )
    abi_frozen = (
        F.CHANNEL_ABI_VERSION == 1
        and F.SCALAR_ABI_VERSION == 1
        and F.CHANNELS[-2:]
        == ("touch_threat_sources", "own_touch_sources")
        and F.SCALARS[4:6]
        == ("deathtouch_countdown", "deathtouch_active")
    )
    passed = (
        abi_frozen
        and np.allclose(countdown, (-0.01, 0.0, 1.0), atol=1.0e-6)
        and active == [0.0, 1.0, 1.0]
        and enemy_touch == 1.0
        and own_touch == 1.0
        and enemy_general_known == 1.0
    )
    return {
        "abi_frozen": abi_frozen,
        "active": [int(value) for value in active],
        "countdown": [round(value, 6) for value in countdown],
        "enemy_touch": int(enemy_touch),
        "own_touch": int(own_touch),
        "passed": bool(passed),
    }


def _reservoir_smoke() -> dict[str, object]:
    initial = _board(side=4)
    pool = jax.tree.map(lambda value: jnp.stack((value, value)), initial)
    env = GeneralsEnv(
        grid_dims=(4, 4),
        pool_size=2,
        truncation=20,
        build_castles=True,
        deathtouch_turn=3,
    )
    config = DR.DeathtouchCurriculumConfig(
        capacity=1,
        target_lane_fraction=0.5,
        window_start=2,
        window_end=4,
        full_game_only=True,
        seed_min_size=1,
        seed_chunk_steps=2,
    )
    seed_state = R.initialize_from_pool(
        pool,
        jrandom.PRNGKey(11),
        num_envs=1,
        symmetries=jnp.zeros((1,), dtype=jnp.int32),
    )
    seed_rollout = R.make_rollout_chunk(
        env,
        2,
        policy_apply=_pass_policy,
        critic_apply=_zero_critic,
    )(None, None, seed_state, pool)
    jax.block_until_ready(seed_rollout)
    source = seed_rollout.final_state
    genuine_boundary = (
        int(source.game_state.time[0]) == 2
        and int(source.episode_steps[0]) == 2
        and bool(jnp.all(source.observations.turn[0] == 2))
        and not bool(source.opening_episode[0])
    )

    reservoir = DR.update_from_state(
        DR.DeathtouchReservoir(snapshot=None, eligible_seen=0),
        source,
        pool,
        env,
        config,
        seed=29,
        update_step=0,
    )
    restored = R.resume(reservoir.snapshot, pool, env)
    snapshot_exact = _tree_equal(restored, source)

    carrier = R.initialize_from_pool(
        pool,
        jrandom.PRNGKey(17),
        num_envs=2,
        symmetries=jnp.array([3, 6], dtype=jnp.int32),
    )
    mixed, reservoir, metrics = DR.mix_into_state(
        reservoir,
        carrier,
        pool,
        env,
        config,
        seed=31,
        update_step=1,
    )
    injected = np.flatnonzero(
        np.asarray(jax.device_get(DR.eligibility_by_lane(mixed, config)))
    )
    mixed_source = (
        R.select_collector_lanes(mixed, injected)
        if injected.size == 1
        else None
    )
    mix_exact = mixed_source is not None and _tree_equal(mixed_source, restored)

    continue_rollout = R.make_rollout_chunk(
        env,
        2,
        policy_apply=_pass_policy,
        critic_apply=_zero_critic,
    )
    expected = continue_rollout(None, None, restored, pool)
    actual = continue_rollout(None, None, mixed, pool)
    jax.block_until_ready((expected, actual))
    continued_lane = (
        R.select_collector_lanes(actual.final_state, injected)
        if injected.size == 1
        else None
    )
    continuation_exact = continued_lane is not None and _tree_equal(
        continued_lane, expected.final_state
    )
    continued_turn = (
        int(continued_lane.game_state.time[0])
        if continued_lane is not None
        else -1
    )
    passed = (
        genuine_boundary
        and reservoir.size == 1
        and metrics["injected_lanes"] == 1
        and metrics["post_mix_window_lanes"] == 1
        and snapshot_exact
        and mix_exact
        and continuation_exact
        and continued_turn == 4
    )
    return {
        "continued_turn": continued_turn,
        "continuation_exact": bool(continuation_exact),
        "genuine_boundary": bool(genuine_boundary),
        "injected_lanes": metrics["injected_lanes"],
        "mix_exact": bool(mix_exact),
        "passed": bool(passed),
        "reservoir_size": reservoir.size,
        "snapshot_exact": bool(snapshot_exact),
        "source_turn": int(source.game_state.time[0]),
    }


def _engine_outcome(state, actions, perspective: int) -> tuple[int, bool, int]:
    built, rewritten = BC.apply_build_actions(state, actions)
    _, info = DT.step(built, rewritten, T.DEATHTOUCH_TURN)
    winner = int(info.winner)
    done = bool(info.is_done)
    outcome = (
        T.CONTINUE
        if not done
        else T.DRAW
        if winner < 0
        else T.WIN
        if winner == perspective
        else T.LOSS
    )
    return winner, done, outcome


def _prediction_matches_engine(prediction, engine) -> bool:
    winner, done, outcome = engine
    return (
        int(prediction.winner) == winner
        and bool(prediction.is_done) == done
        and int(prediction.outcome) == outcome
    )


def _tactical_smoke() -> dict[str, object]:
    state = _board(side=6, turn=T.DEATHTOUCH_TURN)
    state = _give(state, 0, (0, 4), 5)
    state = _give(state, 1, (0, 1), 5)
    state = _give(state, 0, (1, 1), 10)

    direct_touch = _move(0, 4, RIGHT)
    opponent_touch = _move(0, 1, LEFT)
    decision = T.resolve_tactical_action(state, 0, direct_touch)
    mutual = jnp.stack([direct_touch, opponent_touch])
    defended = jnp.stack([decision.action, opponent_touch])
    mutual_prediction = T.predict_joint_outcome(state, mutual, 0)
    defended_prediction = T.predict_joint_outcome(state, defended, 0)
    engine_parity = _prediction_matches_engine(
        mutual_prediction, _engine_outcome(state, mutual, 0)
    ) and _prediction_matches_engine(
        defended_prediction, _engine_outcome(state, defended, 0)
    )
    action = [int(value) for value in np.asarray(decision.action)]
    legal = bool(T.is_action_legal(state, 0, decision.action))
    passed = (
        bool(decision.engaged)
        and action == [P.ENGINE_KIND_MOVE, 1, 1, UP, 0]
        and int(decision.worst_outcome) == T.CONTINUE
        and int(mutual_prediction.outcome) == T.DRAW
        and int(defended_prediction.outcome) == T.CONTINUE
        and legal
        and engine_parity
    )
    return {
        "defense_action": action,
        "defended_outcome": int(defended_prediction.outcome),
        "engine_parity": bool(engine_parity),
        "legal": legal,
        "mutual_outcome": int(mutual_prediction.outcome),
        "passed": bool(passed),
        "worst_outcome": int(decision.worst_outcome),
    }


def run_smoke() -> dict[str, object]:
    """Run every bounded Stage 9 check on the CPU and return JSON-safe data."""
    cpu = jax.devices("cpu")[0]
    with jax.default_device(cpu):
        features = _feature_smoke()
        reservoir = _reservoir_smoke()
        tactical = _tactical_smoke()
    return {
        "features": features,
        "passed": bool(
            features["passed"]
            and reservoir["passed"]
            and tactical["passed"]
        ),
        "reservoir": reservoir,
        "tactical": tactical,
    }


def main() -> int:
    result = run_smoke()
    print(json.dumps(result, sort_keys=True, separators=(",", ":")))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
