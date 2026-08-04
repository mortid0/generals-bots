"""Forward-contract tests for Stage 5 collector extension points.

The actor and critic are intentionally tiny. These tests pin orchestration,
continuation context, and boundary behavior without coupling to network
numerics or requiring accelerator hardware.
"""

import jax
import jax.numpy as jnp
import jax.random as jrandom
import numpy as np
import pytest

from generals.core import game
from generals.core.env import GeneralsEnv
from training import collector as R
from training import critic as C
from training import critic_features as CF
from training import features as F
from training import memory as M
from training import policy as P
from training import symmetry as S


BOARD_SIZE = 4
PASS = jnp.array([P.ENGINE_KIND_PASS, 0, 0, 0, 0], dtype=jnp.int32)


def _state(*, side=BOARD_SIZE, time=0, p0_army=6):
    grid = jnp.zeros((side, side), dtype=jnp.int32)
    grid = grid.at[0, 0].set(1).at[side - 1, side - 1].set(2)
    state = game.create_initial_state(grid)
    return state._replace(
        armies=state.armies.at[0, 0].set(jnp.int32(p0_army)),
        time=jnp.int32(time),
    )


def _pool(*states):
    return jax.tree.map(lambda *values: jnp.stack(values), *states)


def _env(pool_size, *, truncation, side=BOARD_SIZE):
    return GeneralsEnv(
        grid_dims=(side, side),
        pool_size=pool_size,
        truncation=truncation,
        build_castles=False,
        deathtouch_turn=None,
    )


def _assert_trees_equal(actual, expected):
    assert jax.tree.structure(actual) == jax.tree.structure(expected)
    for actual_leaf, expected_leaf in zip(
        jax.tree.leaves(actual), jax.tree.leaves(expected)
    ):
        np.testing.assert_array_equal(actual_leaf, expected_leaf)


def _parameter_tagged_pass_policy(params, _inputs, _key):
    return PASS, jnp.asarray(params, dtype=jnp.float32)


def _tagged_critic(_params, inputs):
    turn = jnp.rint(
        inputs.scalars[CF.SCALARS.index("turn_frac")]
        * jnp.float32(F.TOTAL_TURNS)
    )
    seat = inputs.scalars[CF.SCALARS.index("learner_seat")]
    full = turn + seat / jnp.float32(4.0)
    return C.CriticOutputs(
        full_value=full,
        opening_value=-full - jnp.float32(2.0),
    )


def _one_step_rollout(
    env,
    *,
    actor_params_mode=R.ACTOR_PARAMS_SHARED,
    truncation_bootstrap_capacity=R.TRUNCATION_BOOTSTRAP_CAPACITY,
):
    return R.make_rollout_chunk(
        env,
        1,
        policy_apply=_parameter_tagged_pass_policy,
        critic_apply=_tagged_critic,
        actor_params_mode=actor_params_mode,
        truncation_bootstrap_capacity=truncation_bootstrap_capacity,
    )


def test_symmetry_is_fixed_while_ongoing_and_resampled_from_exact_reset_key():
    pool = _pool(
        _state(time=1),
        _state(time=4, p0_army=7),
        _state(time=2, p0_army=8),
        _state(p0_army=9),
        _state(p0_army=10),
    )
    env = _env(5, truncation=5)
    state = R.initialize_from_pool(
        pool,
        jrandom.PRNGKey(101),
        num_envs=3,
        symmetries=jnp.array([2, 3, 6], dtype=jnp.int32),
    )
    split_keys = jax.vmap(lambda key: jrandom.split(key, 4))(state.rng_keys)
    reset_candidates = jax.vmap(
        lambda key: jrandom.randint(
            key, (), minval=0, maxval=S.NUM_SYMS, dtype=jnp.int32
        )
    )(split_keys[:, 1])

    # Make the reset lane's old value different so this proves replacement,
    # not merely that a random draw happened to equal the existing symmetry.
    old_symmetries = state.symmetries.at[1].set(
        (reset_candidates[1] + jnp.int32(1)) % jnp.int32(S.NUM_SYMS)
    )
    state = state._replace(symmetries=old_symmetries)
    expected_reset = jnp.array([False, True, False])
    expected_symmetries = jnp.where(
        expected_reset, reset_candidates, old_symmetries
    )

    rollout = _one_step_rollout(env)
    first = rollout(jnp.float32(-0.5), None, state, pool)
    jax.block_until_ready(first)

    np.testing.assert_array_equal(first.steps.reset[0], expected_reset)
    np.testing.assert_array_equal(first.steps.symmetries[0], old_symmetries)
    np.testing.assert_array_equal(
        first.final_state.symmetries, expected_symmetries
    )
    np.testing.assert_array_equal(first.final_state.rng_keys, split_keys[:, 0])
    assert int(first.final_state.symmetries[1]) != int(old_symmetries[1])

    second = rollout(jnp.float32(-0.5), None, first.final_state, pool)
    jax.block_until_ready(second)
    np.testing.assert_array_equal(second.steps.reset[0], False)
    np.testing.assert_array_equal(
        second.final_state.symmetries, first.final_state.symmetries
    )


def test_actor_parameter_modes_route_shared_and_per_seat_values():
    pool = _pool(_state(), _state(p0_army=7))
    env = _env(2, truncation=20)
    state = R.initialize_from_pool(
        pool,
        jrandom.PRNGKey(202),
        num_envs=1,
        symmetries=jnp.zeros((1,), dtype=jnp.int32),
    )

    per_seat = _one_step_rollout(
        env, actor_params_mode=R.ACTOR_PARAMS_PER_SEAT
    )(
        jnp.array([-0.75, -1.25], dtype=jnp.float32),
        None,
        state,
        pool,
    )
    shared = _one_step_rollout(
        env, actor_params_mode=R.ACTOR_PARAMS_SHARED
    )(jnp.float32(-0.375), None, state, pool)
    jax.block_until_ready(per_seat)
    jax.block_until_ready(shared)

    np.testing.assert_array_equal(
        per_seat.steps.behavior_log_probs[0, 0], [-0.75, -1.25]
    )
    np.testing.assert_array_equal(
        shared.steps.behavior_log_probs[0, 0], [-0.375, -0.375]
    )
    np.testing.assert_array_equal(per_seat.steps.actions[0, 0], [PASS, PASS])
    np.testing.assert_array_equal(shared.steps.actions[0, 0], [PASS, PASS])

    with pytest.raises(ValueError, match="actor_params_mode"):
        R.make_rollout_chunk(
            env,
            1,
            policy_apply=_parameter_tagged_pass_policy,
            critic_apply=_tagged_critic,
            actor_params_mode="mixed",
        )
    with pytest.raises(ValueError, match="actor_params_mode"):
        R.collect_reference(
            env,
            1,
            jnp.float32(-0.5),
            None,
            state,
            pool,
            policy_apply=_parameter_tagged_pass_policy,
            critic_apply=_tagged_critic,
            actor_params_mode="mixed",
        )


def test_lane_selection_snapshot_replacement_and_injection_are_full_context():
    pool = _pool(*(_state(p0_army=6 + lane) for lane in range(4)))
    env = _env(4, truncation=9)
    state = R.initialize_from_pool(
        pool,
        jrandom.PRNGKey(303),
        num_envs=4,
        symmetries=jnp.array([0, 2, 4, 6], dtype=jnp.int32),
    )._replace(
        episode_ids=jnp.array([10, 20, 30, 40], dtype=jnp.int32),
        episode_steps=jnp.array([1, 3, 5, 7], dtype=jnp.int32),
    )
    source_indices = jnp.array([3, 1], dtype=jnp.int32)
    target_indices = jnp.array([0, 2], dtype=jnp.int32)
    expected_selected = jax.tree.map(
        lambda value: value[source_indices], state
    )

    selected = R.select_collector_lanes(state, source_indices)
    _assert_trees_equal(selected, expected_selected)

    saved = R.snapshot_lanes(state, source_indices, pool, env)
    _assert_trees_equal(R.resume(saved, pool, env), expected_selected)

    expected_replaced = jax.tree.map(
        lambda target, replacement: target.at[target_indices].set(replacement),
        state,
        expected_selected,
    )
    replaced = R.replace_collector_lanes(
        state, target_indices, expected_selected
    )
    injected = R.inject_snapshot_lanes(
        state, target_indices, saved, pool, env
    )
    _assert_trees_equal(replaced, expected_replaced)
    _assert_trees_equal(injected, expected_replaced)

    untargeted = jnp.array([1, 3], dtype=jnp.int32)
    _assert_trees_equal(
        R.select_collector_lanes(replaced, untargeted),
        R.select_collector_lanes(state, untargeted),
    )
    _assert_trees_equal(
        R.select_collector_lanes(injected, untargeted),
        R.select_collector_lanes(state, untargeted),
    )


def test_lane_context_operations_fail_closed_on_invalid_injection():
    pool = _pool(*(_state(p0_army=6 + lane) for lane in range(4)))
    env = _env(4, truncation=9)
    state = R.initialize_from_pool(
        pool,
        jrandom.PRNGKey(404),
        num_envs=4,
        symmetries=jnp.arange(4, dtype=jnp.int32),
    )
    selected = R.select_collector_lanes(
        state, jnp.array([3, 1], dtype=jnp.int32)
    )
    saved = R.snapshot_lanes(
        state, jnp.array([3, 1], dtype=jnp.int32), pool, env
    )

    with pytest.raises(ValueError, match="duplicate"):
        R.select_collector_lanes(state, jnp.array([0, 0]))
    with pytest.raises(ValueError, match=r"\[0, 4\)"):
        R.snapshot_lanes(state, jnp.array([4]), pool, env)
    with pytest.raises(ValueError, match="duplicate"):
        R.replace_collector_lanes(state, jnp.array([0, 0]), selected)
    with pytest.raises(ValueError, match=r"\[0, 4\)"):
        R.inject_snapshot_lanes(
            state, jnp.array([0, 4]), saved, pool, env
        )
    with pytest.raises(ValueError, match="replacement batch"):
        R.replace_collector_lanes(state, jnp.array([0]), selected)

    wrong_shape_pool = _pool(_state(side=5), _state(side=5, p0_army=7))
    wrong_shape = R.initialize_from_pool(
        wrong_shape_pool,
        jrandom.PRNGKey(405),
        num_envs=1,
        symmetries=jnp.zeros((1,), dtype=jnp.int32),
    )
    with pytest.raises(ValueError, match="trailing shapes"):
        R.replace_collector_lanes(state, jnp.array([0]), wrong_shape)

    changed_pool = pool._replace(
        armies=pool.armies.at[0, 0, 0].add(jnp.int32(1))
    )
    with pytest.raises(ValueError, match="reset-pool contents mismatch"):
        R.inject_snapshot_lanes(
            state, jnp.array([0, 2]), saved, changed_pool, env
        )
    changed_rules = _env(4, truncation=10)
    with pytest.raises(ValueError, match="environment/rules mismatch"):
        R.inject_snapshot_lanes(
            state, jnp.array([0, 2]), saved, pool, changed_rules
        )


def _truncation_case(truncated_lanes):
    current = [
        _state(time=4 if lane in truncated_lanes else 1, p0_army=6 + lane)
        for lane in range(5)
    ]
    reset_targets = [_state(p0_army=20 + lane) for lane in range(5)]
    pool = _pool(*(current + reset_targets))
    state = R.initialize_from_pool(
        pool,
        jrandom.PRNGKey(500 + sum(truncated_lanes)),
        num_envs=5,
        symmetries=jnp.arange(5, dtype=jnp.int32),
    )
    return pool, state._replace(
        game_state=state.game_state._replace(
            pool_idx=jnp.arange(5, 10, dtype=jnp.int32)
        ),
        episode_steps=jnp.asarray(
            [4 if lane in truncated_lanes else 1 for lane in range(5)],
            dtype=jnp.int32,
        ),
    )


def test_sparse_truncation_and_overflow_match_independent_reference_exactly():
    env = _env(10, truncation=5)
    capacity = 2
    rollout = _one_step_rollout(
        env, truncation_bootstrap_capacity=capacity
    )

    for truncated_lanes in ((3,), (0, 2, 4)):
        pool, state = _truncation_case(truncated_lanes)
        compiled = rollout(jnp.float32(-0.5), None, state, pool)
        reference = R.collect_reference(
            env,
            1,
            jnp.float32(-0.5),
            None,
            state,
            pool,
            policy_apply=_parameter_tagged_pass_policy,
            critic_apply=_tagged_critic,
            truncation_bootstrap_capacity=capacity,
        )
        jax.block_until_ready(compiled)

        expected_truncated = np.zeros((5,), dtype=np.bool_)
        expected_truncated[list(truncated_lanes)] = True
        np.testing.assert_array_equal(
            compiled.steps.truncated[0], expected_truncated
        )
        _assert_trees_equal(compiled, reference)


def test_reference_reset_and_ongoing_memory_with_jax_checks_enabled():
    """The branch-free fresh candidate must honor init's frame-zero contract."""
    pool = _pool(
        _state(time=4, p0_army=6),
        _state(time=1, p0_army=7),
        _state(p0_army=20),
        _state(p0_army=21),
    )
    env = _env(4, truncation=5)
    state = R.initialize_from_pool(
        pool,
        jrandom.PRNGKey(606),
        num_envs=2,
        symmetries=jnp.array([1, 5], dtype=jnp.int32),
    )
    state = state._replace(
        game_state=state.game_state._replace(
            pool_idx=jnp.array([2, 3], dtype=jnp.int32)
        ),
        episode_steps=jnp.array([4, 1], dtype=jnp.int32),
    )

    with jax.enable_checks():
        chunk = R.collect_reference(
            env,
            1,
            jnp.float32(-0.5),
            None,
            state,
            pool,
            policy_apply=_parameter_tagged_pass_policy,
            critic_apply=_tagged_critic,
        )

    np.testing.assert_array_equal(chunk.steps.reset[0], [True, False])
    np.testing.assert_array_equal(
        chunk.final_state.observed_memories.observed_turns,
        chunk.final_state.observations.turn,
    )

    reset_frame = jax.tree.map(
        lambda value: value[0], chunk.final_state.observations
    )
    ongoing_frame = jax.tree.map(
        lambda value: value[1], chunk.final_state.observations
    )
    old_ongoing_memory = jax.tree.map(
        lambda value: value[1], state.observed_memories.memory
    )
    expected_reset = M.init_from_frame(reset_frame)
    expected_ongoing = M.update(old_ongoing_memory, ongoing_frame)
    actual_reset = jax.tree.map(
        lambda value: value[0], chunk.final_state.observed_memories.memory
    )
    actual_ongoing = jax.tree.map(
        lambda value: value[1], chunk.final_state.observed_memories.memory
    )
    _assert_trees_equal(actual_reset, expected_reset)
    _assert_trees_equal(actual_ongoing, expected_ongoing)
