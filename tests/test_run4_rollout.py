"""Boundary-focused contracts for the isolated Run4 collector."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from generals.core import game
from generals.core.env import GeneralsEnv
from training import memory as M
from training.run4 import history as H
from training.run4 import network as N
from training.run4 import rollout as R
from training.run4.config import Run4ModelConfig


def _config():
    return Run4ModelConfig(
        history_size=2,
        temporal_window=4,
        depth=1,
        embed_dim=12,
        num_heads=3,
        ff_factor=1,
        temporal_hidden=4,
        value_bins=8,
        use_bfloat16=False,
    )


def _unique_pool(size: int):
    states = []
    for index in range(size):
        height = 18 + index % 4
        width = 18 + (index // 4) % 4
        first = (index % height, 0)
        second = (height - 1 - (index % height), width - 1)
        if first == second:
            second = (height - 1, width - 1)
        grid = jnp.zeros((height, width), dtype=jnp.int32)
        grid = grid.at[first].set(1).at[second].set(2)
        grid = jnp.pad(
            grid,
            ((0, 21 - height), (0, 21 - width)),
            constant_values=-2,
        )
        states.append(game.create_initial_state(grid, grid_dims=(height, width)))
    return jax.tree.map(lambda *values: jnp.stack(values), *states)


def _pass_model(params, inputs, config):
    del inputs
    return N.Run4Outputs(
        move_logits=jnp.zeros((8, 21, 21), dtype=jnp.float32),
        build_logits=jnp.zeros((21, 21), dtype=jnp.float32),
        type_logits=jnp.asarray([-jnp.inf, -jnp.inf, 0.0], dtype=jnp.float32),
        value_logits=jnp.zeros((config.value_bins,), dtype=jnp.float32),
        value=jnp.asarray(params["value"], dtype=jnp.float32),
    )


def _late_turn(state, config, turn=1199):
    game_state = state.game_state._replace(
        time=jnp.full_like(state.game_state.time, turn)
    )
    observations = R._observe_both(game_state)
    return state._replace(
        game_state=game_state,
        observations=observations,
        memories=M.init_from_frame(observations),
        histories=H.init_from_frame(observations, config),
    )


def _assert_trees_equal(left, right):
    assert jax.tree.structure(left) == jax.tree.structure(right)
    for left_leaf, right_leaf in zip(jax.tree.leaves(left), jax.tree.leaves(right)):
        np.testing.assert_array_equal(left_leaf, right_leaf)


def test_initial_and_reset_boards_use_one_nonwrapping_cursor():
    config = _config()
    pool = _unique_pool(8)
    env = GeneralsEnv(mode="competition", pool_size=8)
    state = R.initialize_from_pool(
        pool,
        jax.random.PRNGKey(3),
        num_envs=2,
        config=config,
        symmetries=jnp.asarray([0, 7], dtype=jnp.int32),
    )
    np.testing.assert_array_equal(state.game_state.pool_idx, [0, 1])
    assert int(state.pool_cursor) == 2

    state = _late_turn(state, config)
    collect = R.make_rollout_segment(
        env,
        1,
        config=config,
        model_apply=_pass_model,
    )
    next_state, batch = collect({"value": jnp.float32(0.75)}, state, pool)

    # Both old episodes hit the exact hard cap and receive never-used boards.
    np.testing.assert_array_equal(next_state.game_state.pool_idx, [2, 3])
    assert int(next_state.pool_cursor) == 4
    np.testing.assert_array_equal(next_state.episode_ids, [1, 1])
    np.testing.assert_array_equal(next_state.episode_steps, [0, 0])
    assert not set(np.asarray(state.game_state.pool_idx)).intersection(
        set(np.asarray(next_state.game_state.pool_idx))
    )

    assert batch.rewards.shape == (1, 2, 2)
    np.testing.assert_array_equal(batch.rewards, 0.0)
    np.testing.assert_array_equal(batch.terminated, False)
    np.testing.assert_array_equal(batch.hard_draw_truncated, True)
    # Hard draws are real boundaries; the fresh reset frame is never used as
    # the old episode's bootstrap.
    np.testing.assert_array_equal(batch.final_bootstrap, 0.0)


def test_hard_draw_resets_memory_history_and_episode_symmetry():
    config = _config()
    pool = _unique_pool(8)
    env = GeneralsEnv(mode="competition", pool_size=8)
    state = R.initialize_from_pool(
        pool,
        jax.random.PRNGKey(8),
        num_envs=2,
        config=config,
        symmetries=jnp.asarray([0, 0], dtype=jnp.int32),
    )
    state = _late_turn(state, config)
    next_state, _ = R.make_rollout_segment(
        env, 1, config=config, model_apply=_pass_model
    )({"value": jnp.float32(0.5)}, state, pool)

    np.testing.assert_array_equal(next_state.observations.turn, 0)
    np.testing.assert_array_equal(next_state.histories.own_army_deltas, 0)
    np.testing.assert_array_equal(next_state.histories.enemy_army_deltas, 0)
    np.testing.assert_array_equal(
        next_state.histories.temporal_valid.sum(axis=-1), 1
    )
    # Fresh memory is tagged to the new frame rather than aged from turn 1199.
    visible = next_state.memories.ever_seen
    np.testing.assert_array_equal(
        jnp.where(visible, next_state.memories.turns_since_seen, 0), 0
    )
    assert bool(jnp.all((next_state.symmetries >= 0) & (next_state.symmetries < 8)))


def test_segment_is_deterministic_and_tail_bootstraps_only_unfinished_lanes():
    config = _config()
    pool = _unique_pool(12)
    env = GeneralsEnv(mode="competition", pool_size=12)
    state = R.initialize_from_pool(
        pool,
        jax.random.PRNGKey(11),
        num_envs=2,
        config=config,
    )
    collect = R.make_rollout_segment(
        env, 2, config=config, model_apply=_pass_model
    )
    params = {"value": jnp.float32(0.625)}
    first = collect(params, state, pool)
    resumed = collect(params, state, pool)
    _assert_trees_equal(first, resumed)

    final_state, batch = first
    assert int(final_state.pool_cursor) == 2  # no reset, no board consumed
    np.testing.assert_array_equal(batch.terminated, False)
    np.testing.assert_array_equal(batch.hard_draw_truncated, False)
    np.testing.assert_allclose(batch.final_bootstrap, 0.625, atol=0)
    assert batch.inputs.planes.dtype == jnp.bfloat16
    assert batch.inputs.scalars.dtype == jnp.bfloat16
    assert batch.inputs.temporal.dtype == jnp.bfloat16
    assert batch.inputs.move_mask8.dtype == jnp.bool_
    restored = R.restore_actor_inputs(batch.inputs)
    assert restored.planes.dtype == jnp.float32
    assert restored.scalars.dtype == jnp.float32
    assert restored.temporal.dtype == jnp.float32


def test_physical_transition_is_the_exact_environment_step_for_ongoing_games():
    config = _config()
    pool = _unique_pool(8)
    env = GeneralsEnv(mode="competition", pool_size=8)
    state = R.initialize_from_pool(
        pool,
        jax.random.PRNGKey(19),
        num_envs=2,
        config=config,
        symmetries=jnp.asarray([3, 6], dtype=jnp.int32),
    )
    next_state, batch = R.make_rollout_segment(
        env, 1, config=config, model_apply=_pass_model
    )({"value": jnp.float32(0.0)}, state, pool)
    expected_timestep, expected_state = jax.vmap(
        lambda physical, actions: env.step(physical, actions, pool)
    )(state.game_state, batch.actions[0])

    np.testing.assert_array_equal(expected_timestep.terminated, False)
    _assert_trees_equal(next_state.game_state, expected_state)


def test_capacity_preflight_fails_before_any_possible_wrap_and_refresh_is_host_side():
    config = _config()
    pool = _unique_pool(8)
    env = GeneralsEnv(mode="competition", pool_size=8)
    state = R.initialize_from_pool(
        pool,
        jax.random.PRNGKey(23),
        num_envs=2,
        config=config,
    )
    with pytest.raises(R.PoolCapacityError, match="remaining=6, required=8"):
        R.make_rollout_segment(
            env, 4, config=config, model_apply=_pass_model
        )({"value": jnp.float32(0.0)}, state, pool)

    fresh = R.install_fresh_pool(state, pool)
    assert int(fresh.pool_cursor) == 0
    _assert_trees_equal(fresh.game_state, state.game_state)
    assert R.preflight_segment_capacity(fresh, pool, 4) == 8


def test_noncompetition_transition_rules_are_rejected():
    config = _config()
    pool = _unique_pool(8)
    bad_env = GeneralsEnv(
        min_grid_size=18,
        max_grid_size=21,
        pad_to=21,
        pool_size=8,
        truncation=1200,
        min_generals_distance=17,
        build_castles=False,
        deathtouch_turn=800,
    )
    state = R.initialize_from_pool(
        pool,
        jax.random.PRNGKey(29),
        num_envs=2,
        config=config,
    )
    with pytest.raises(ValueError, match="non-spawn competition rule"):
        R.make_rollout_segment(
            bad_env, 1, config=config, model_apply=_pass_model
        )({"value": jnp.float32(0.0)}, state, pool)
