"""Stage 5 batched rollout collector acceptance tests.

The policies and critic in this module are intentionally tiny.  These tests
exercise collector sequencing, not neural-network numerics, and should remain
cheap enough to run as focused regression tests on CPU-only machines.
"""

from dataclasses import replace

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
from training import curriculum as CU
from training import features as F
from training import memory as M
from training import network as N
from training import policy as P
from training import symmetry as S


BOARD_SIZE = 4
PASS = jnp.array([P.ENGINE_KIND_PASS, 0, 0, 0, 0], dtype=jnp.int32)
MOVE_RIGHT = jnp.array(
    [P.ENGINE_KIND_MOVE, 0, 0, 3, 0], dtype=jnp.int32
)
BUILD_2_2 = jnp.array(
    [P.ENGINE_KIND_BUILD, 2, 2, 0, 0], dtype=jnp.int32
)


def _state(*, time=0, adjacent_generals=False, p0_army=6):
    """Small valid state, optionally one legal P0 move from termination."""
    grid = jnp.zeros((BOARD_SIZE, BOARD_SIZE), dtype=jnp.int32)
    p1_position = (0, 1) if adjacent_generals else (3, 3)
    grid = grid.at[0, 0].set(1).at[p1_position].set(2)
    state = game.create_initial_state(grid)
    return state._replace(
        armies=state.armies.at[0, 0].set(jnp.int32(p0_army)),
        time=jnp.int32(time),
    )


def _pool(*states):
    return jax.tree.map(lambda *values: jnp.stack(values), *states)


def _assert_trees_equal(actual, expected):
    assert jax.tree.structure(actual) == jax.tree.structure(expected)
    for actual_leaf, expected_leaf in zip(
        jax.tree.leaves(actual), jax.tree.leaves(expected)
    ):
        np.testing.assert_array_equal(actual_leaf, expected_leaf)


def _assert_curriculum_rollouts_equal(actual, expected):
    """Require exact oracle parity except for two fused float32 reward leaves."""
    np.testing.assert_allclose(
        actual.steps.rewards,
        expected.steps.rewards,
        rtol=0,
        atol=1e-7,
    )
    np.testing.assert_allclose(
        actual.steps.shaping_rewards,
        expected.steps.shaping_rewards,
        rtol=0,
        atol=1e-7,
    )
    exact_actual = actual._replace(
        steps=actual.steps._replace(
            rewards=expected.steps.rewards,
            shaping_rewards=expected.steps.shaping_rewards,
        )
    )
    _assert_trees_equal(exact_actual, expected)


def _random_legal_policy(_params, inputs, key):
    """Use a keyed pass/move choice while always emitting canonical actions."""
    move_mask = inputs.move_mask8.reshape(-1)
    move = P.encode_action(
        P.TYPE_MOVE,
        jnp.argmax(move_mask),
        F.ACTOR_BOARD_SIZE,
        F.ACTOR_BOARD_SIZE,
    )
    take_move = jrandom.bernoulli(key) & jnp.any(move_mask)
    action = jnp.where(take_move, move, PASS)
    log_prob = jnp.where(take_move, -0.75, -0.25).astype(jnp.float32)
    return action, log_prob


def _key_fingerprint_policy(_params, _inputs, key):
    """Expose the received seat-action key without affecting the engine."""
    return PASS, jrandom.uniform(key, dtype=jnp.float32)


def _scripted_capture_policy(_params, inputs, _key):
    """P0 attacks right from (0,0); P1 passes."""
    seat = inputs.scalars[F.SCALARS.index("seat")]
    return jnp.where(seat == 0, MOVE_RIGHT, PASS), jnp.float32(-0.5)


def _tagged_critic(_params, inputs):
    """Expose time, seat, and retained memory directly in value predictions."""
    # Rounding makes this synthetic tag invariant to XLA fusion of the
    # normalize/de-normalize pair in the compiled scan.
    turn = jnp.rint(
        inputs.scalars[CF.SCALARS.index("turn_frac")]
        * jnp.float32(F.TOTAL_TURNS)
    )
    seat = inputs.scalars[CF.SCALARS.index("learner_seat")]
    known_castles = inputs.planes[
        CF.CHANNELS.index("learner_memory_known_castles")
    ].sum()
    full = turn + jnp.float32(10.0) * known_castles + seat / 4.0
    return C.CriticOutputs(
        full_value=full,
        opening_value=-full - jnp.float32(2.0),
    )


def _new_env(pool_size, *, truncation):
    return GeneralsEnv(
        grid_dims=(BOARD_SIZE, BOARD_SIZE),
        pool_size=pool_size,
        truncation=truncation,
        build_castles=False,
        deathtouch_turn=None,
    )


def _give(state, player, position, army):
    row, col = position
    return state._replace(
        armies=state.armies.at[row, col].set(jnp.int32(army)),
        ownership=state.ownership.at[player, row, col].set(True),
        ownership_neutral=state.ownership_neutral.at[row, col].set(False),
    )


def _hard_state_at_796():
    """Plausible late-game state used to reach every hard continuation edge."""
    size = 8
    grid = jnp.zeros((size, size), dtype=jnp.int32)
    grid = grid.at[0, 0].set(1).at[0, 7].set(2)
    state = game.create_initial_state(grid)._replace(time=jnp.int32(796))
    state = _give(state, 0, (2, 2), 120)  # later becomes a castle
    state = _give(state, 0, (6, 6), 5)  # scout revealing (7,7)
    state = _give(state, 0, (0, 6), 5)  # eventual deathtouch source
    state = _give(state, 1, (6, 5), 10)  # captures the scout
    state = _give(state, 1, (7, 7), 9)  # remembered under subsequent fog
    return state._replace(armies=state.armies.at[0, 7].set(jnp.int32(50)))


def _empty_state_8(*, p0_army=1):
    grid = jnp.zeros((8, 8), dtype=jnp.int32)
    grid = grid.at[0, 0].set(1).at[7, 7].set(2)
    state = game.create_initial_state(grid)
    return state._replace(
        armies=state.armies.at[0, 0].set(jnp.int32(p0_army))
    )


def _hard_prep_policy(_params, inputs, _key):
    """Capture the scout at 796 and build the castle at 798."""
    turn = jnp.rint(
        inputs.scalars[F.SCALARS.index("turn_frac")]
        * jnp.float32(F.TOTAL_TURNS)
    ).astype(jnp.int32)
    seat = inputs.scalars[F.SCALARS.index("seat")].astype(jnp.int32)
    capture_scout = jnp.array(
        [P.ENGINE_KIND_MOVE, 6, 5, 3, 0], dtype=jnp.int32
    )
    action = jnp.where((turn == 796) & (seat == 1), capture_scout, PASS)
    action = jnp.where((turn == 798) & (seat == 0), BUILD_2_2, action)
    return action, jnp.float32(-0.125)


def _hard_finish_policy(_params, inputs, _key):
    """Pass over 799->800, then touch the stacked general at turn 800."""
    turn = jnp.rint(
        inputs.scalars[F.SCALARS.index("turn_frac")]
        * jnp.float32(F.TOTAL_TURNS)
    ).astype(jnp.int32)
    seat = inputs.scalars[F.SCALARS.index("seat")].astype(jnp.int32)
    touch = jnp.array(
        [P.ENGINE_KIND_MOVE, 0, 6, 3, 0], dtype=jnp.int32
    )
    return jnp.where((turn >= 800) & (seat == 0), touch, PASS), jnp.float32(
        -0.25
    )


def test_jitted_rollout_matches_reference_and_fixed_seed_reproduces():
    pool = _pool(*(_state(p0_army=6 + index) for index in range(4)))
    env = _new_env(4, truncation=2)
    symmetries = jnp.array([1, 6], dtype=jnp.int32)
    # This seed produces a post-reset move after its lane symmetry changes,
    # making the inverse-action assertion sensitive to stale D4 metadata.
    collector_key = jrandom.PRNGKey(0)
    state_a = R.initialize_from_pool(
        pool,
        collector_key,
        num_envs=2,
        symmetries=symmetries,
    )
    state_b = R.initialize_from_pool(
        pool,
        collector_key,
        num_envs=2,
        symmetries=symmetries,
    )
    _assert_trees_equal(state_a, state_b)

    rollout = R.make_rollout_chunk(
        env,
        3,
        policy_apply=_random_legal_policy,
        critic_apply=_tagged_critic,
    )
    compiled = rollout(None, None, state_a, pool)
    reference = R.collect_reference(
        env,
        3,
        None,
        None,
        state_a,
        pool,
        policy_apply=_random_legal_policy,
        critic_apply=_tagged_critic,
    )
    reproduced = rollout(None, None, state_b, pool)
    jax.block_until_ready(compiled)
    jax.block_until_ready(reproduced)

    _assert_trees_equal(compiled, reference)
    _assert_trees_equal(compiled, reproduced)

    steps = compiled.steps
    assert steps.game_state.armies.shape == (3, 2, BOARD_SIZE, BOARD_SIZE)
    assert steps.observations.type_grid.shape == (
        3,
        2,
        2,
        BOARD_SIZE,
        BOARD_SIZE,
    )
    assert steps.observed_memories.memory.known_castles.shape == (
        3,
        2,
        2,
        BOARD_SIZE,
        BOARD_SIZE,
    )
    assert steps.actions.shape == (3, 2, 2, P.ACTION_SIZE)
    assert steps.env_actions.shape == steps.actions.shape
    assert steps.actions.dtype == jnp.int32
    assert steps.behavior_log_probs.shape == (3, 2, 2)
    assert steps.rewards.shape == (3, 2, 2)
    assert steps.values.full_value.shape == (3, 2, 2)
    assert steps.bootstrap_values.full_value.shape == (3, 2, 2)
    assert steps.reset.shape == (3, 2)
    assert compiled.final_values.full_value.shape == (2, 2)

    expected_turns = jnp.broadcast_to(
        steps.game_state.time[..., None], steps.observations.turn.shape
    )
    np.testing.assert_array_equal(steps.observations.turn, expected_turns)
    np.testing.assert_array_equal(
        steps.observed_memories.observed_turns, expected_turns
    )
    np.testing.assert_array_equal(
        compiled.final_state.observations.turn,
        compiled.final_state.observed_memories.observed_turns,
    )
    np.testing.assert_array_equal(
        compiled.final_state.observations.turn,
        jnp.broadcast_to(
            compiled.final_state.game_state.time[..., None],
            compiled.final_state.observations.turn.shape,
        ),
    )
    np.testing.assert_array_equal(
        steps.episode_starts, steps.episode_steps == 0
    )

    # D4 remains fixed within an episode and uses its reserved per-step key to
    # sample a fresh selector only after reset.
    assert bool(jnp.any(steps.reset))
    expected_symmetries = []
    expected_current = symmetries
    expected_keys = state_a.rng_keys
    for timestep_index in range(steps.symmetries.shape[0]):
        expected_symmetries.append(expected_current)
        split_keys = jax.vmap(lambda key: jrandom.split(key, 4))(expected_keys)
        expected_keys = split_keys[:, 0]
        reset_symmetries = jax.vmap(
            lambda key: jrandom.randint(
                key, (), 0, S.NUM_SYMS, dtype=jnp.int32
            )
        )(split_keys[:, 1])
        expected_current = jnp.where(
            steps.reset[timestep_index],
            reset_symmetries,
            expected_current,
        )
    np.testing.assert_array_equal(
        steps.symmetries, jnp.stack(expected_symmetries)
    )
    np.testing.assert_array_equal(
        compiled.final_state.symmetries, expected_current
    )

    decoded = jax.vmap(
        lambda action: P.decode_action(
            action, F.ACTOR_BOARD_SIZE, F.ACTOR_BOARD_SIZE
        )
    )(steps.actions.reshape((-1, P.ACTION_SIZE)))
    assert bool(jnp.all(decoded.valid))
    action_is_move = steps.actions[..., 0] == P.ENGINE_KIND_MOVE
    assert bool(jnp.any(action_is_move))
    assert bool(jnp.any(~action_is_move))
    post_reset_changed_symmetry = (steps.episode_ids > 0) & (
        steps.symmetries != symmetries[None, :]
    )
    assert bool(
        jnp.any(action_is_move & post_reset_changed_symmetry[..., None])
    )
    np.testing.assert_array_equal(
        steps.behavior_log_probs,
        jnp.where(
            action_is_move,
            jnp.float32(-0.75),
            jnp.float32(-0.25),
        ),
    )
    for timestep in range(steps.actions.shape[0]):
        for lane in range(steps.actions.shape[1]):
            inverse = S.INVERSE[int(steps.symmetries[timestep, lane])]
            for player in range(2):
                expected_env_action = S.transform_action(
                    steps.actions[timestep, lane, player],
                    inverse,
                    F.ACTOR_BOARD_SIZE,
                    F.ACTOR_BOARD_SIZE,
                )
                np.testing.assert_array_equal(
                    steps.env_actions[timestep, lane, player],
                    expected_env_action,
                )


def test_stage7_episode_key_preserves_frozen_stage5_action_streams():
    pool = _pool(_state(p0_army=6), _state(p0_army=7))
    env = _new_env(2, truncation=20)
    state = R.initialize_from_pool(
        pool,
        jrandom.PRNGKey(706),
        num_envs=2,
        symmetries=jnp.zeros((2,), dtype=jnp.int32),
    )
    chunk = R.make_rollout_chunk(
        env,
        1,
        policy_apply=_key_fingerprint_policy,
        critic_apply=_tagged_critic,
    )(None, None, state, pool)

    frozen_four_way = jax.vmap(lambda key: jrandom.split(key, 4))(
        state.rng_keys
    )
    expected = jax.vmap(
        lambda seat_keys: jax.vmap(
            lambda key: jrandom.uniform(key, dtype=jnp.float32)
        )(seat_keys)
    )(frozen_four_way[:, 2:4])

    np.testing.assert_array_equal(chunk.steps.behavior_log_probs[0], expected)


def test_jitted_rollout_matches_reference_with_curriculum_enabled():
    config = CU.OpeningCurriculumConfig(
        opening_horizon_min=80,
        opening_horizon_max=80,
    )
    runtime = CU.CurriculumRuntime(
        opening_probability=jnp.float32(1.0),
        pbrs_scale=jnp.float32(0.75),
        gamma=jnp.float32(0.97),
    )
    pool = _pool(
        _state(time=78, p0_army=12),
        _state(time=79, p0_army=11),
        _state(time=10, p0_army=10),
        _state(time=79, p0_army=9),
    )
    env = _new_env(4, truncation=1200)
    symmetries = jnp.asarray([2, 7], dtype=jnp.int32)
    collector_key = jrandom.PRNGKey(707)
    state_a = R.initialize_from_pool(
        pool,
        collector_key,
        num_envs=2,
        symmetries=symmetries,
        curriculum_config=config,
        runtime=runtime,
        full_horizon=env.truncation,
    )
    state_b = R.initialize_from_pool(
        pool,
        collector_key,
        num_envs=2,
        symmetries=symmetries,
        curriculum_config=config,
        runtime=runtime,
        full_horizon=env.truncation,
    )

    rollout = R.make_rollout_chunk(
        env,
        4,
        policy_apply=_random_legal_policy,
        critic_apply=_tagged_critic,
        curriculum_config=config,
    )
    compiled = rollout(None, None, state_a, pool, runtime)
    reference = R.collect_reference(
        env,
        4,
        None,
        None,
        state_a,
        pool,
        policy_apply=_random_legal_policy,
        critic_apply=_tagged_critic,
        curriculum_config=config,
        runtime=runtime,
    )
    reproduced = rollout(None, None, state_b, pool, runtime)
    jax.block_until_ready(compiled)
    jax.block_until_ready(reproduced)

    _assert_curriculum_rollouts_equal(compiled, reference)
    _assert_trees_equal(compiled, reproduced)
    assert bool(jnp.all(compiled.steps.opening_episode))
    assert bool(jnp.any(compiled.steps.truncated))
    assert bool(jnp.any(~compiled.steps.truncated))
    assert bool(jnp.any(compiled.steps.shaping_rewards != 0.0))


def test_default_actor_log_prob_is_for_exact_stored_canonical_action():
    pool = _pool(_state(p0_army=80), _state(p0_army=70))
    env = _new_env(2, truncation=20)
    symmetry = 5
    state = R.initialize_from_pool(
        pool,
        jrandom.PRNGKey(41),
        num_envs=1,
        symmetries=jnp.array([symmetry], dtype=jnp.int32),
    )
    actor_params = N.init_actor(jrandom.PRNGKey(42))
    rollout = R.make_rollout_chunk(env, 1, critic_apply=_tagged_critic)
    chunk = rollout(actor_params, None, state, pool)
    jax.block_until_ready(chunk)

    for seat in range(2):
        frame = jax.tree.map(
            lambda value: value[0, 0, seat], chunk.steps.observations
        )
        memory = jax.tree.map(
            lambda value: value[0, 0, seat],
            chunk.steps.observed_memories.memory,
        )
        inputs = F.actor_inputs(
            frame,
            memory,
            seat,
            chunk.steps.game_state.grid_dims[0, 0],
        )
        canonical_inputs = S.transform_spatial_tree(inputs, symmetry)
        outputs = N.actor_forward(actor_params, canonical_inputs)
        distribution = P.make_dist(
            outputs,
            canonical_inputs.move_mask8,
            canonical_inputs.build_mask,
        )
        stored_action = chunk.steps.actions[0, 0, seat]
        recomputed_log_prob = P.log_prob(distribution, stored_action)
        np.testing.assert_allclose(
            chunk.steps.behavior_log_probs[0, 0, seat],
            recomputed_log_prob,
            rtol=1e-6,
            atol=1e-6,
        )

        decoded = P.decode_action(
            stored_action, F.ACTOR_BOARD_SIZE, F.ACTOR_BOARD_SIZE
        )
        assert bool(decoded.valid)
        np.testing.assert_array_equal(
            stored_action,
            P.encode_action(
                decoded.action_type,
                decoded.conditional_index,
                F.ACTOR_BOARD_SIZE,
                F.ACTOR_BOARD_SIZE,
            ),
        )
        np.testing.assert_array_equal(
            chunk.steps.env_actions[0, 0, seat],
            S.transform_action(
                stored_action,
                S.INVERSE[symmetry],
                F.ACTOR_BOARD_SIZE,
                F.ACTOR_BOARD_SIZE,
            ),
        )


def test_mixed_boundaries_reset_and_bootstrap_from_the_right_episode():
    # Lane 0 captures a general, lane 1 reaches the configured horizon, and
    # lane 2 remains ongoing.  Entries 3 and 4 are fresh reset targets.
    pool = _pool(
        _state(time=2, adjacent_generals=True),
        _state(time=4),
        _state(time=2),
        _state(),
        _state(p0_army=8),
        _state(p0_army=9),
    )
    env = _new_env(6, truncation=5)
    state = R.initialize_from_pool(
        pool,
        jrandom.PRNGKey(8),
        num_envs=3,
        symmetries=jnp.zeros((3,), dtype=jnp.int32),
    )
    state = state._replace(
        game_state=state.game_state._replace(
            pool_idx=jnp.array([3, 4, 5], dtype=jnp.int32)
        ),
        episode_ids=jnp.array([10, 20, 30], dtype=jnp.int32),
        episode_steps=jnp.array([2, 4, 2], dtype=jnp.int32),
    )

    # This marker survives an ordinary update but cannot exist in either fresh
    # reset state.  The truncation value therefore proves that last_state used
    # the old episode's post-action memory rather than reset memory.
    memories = state.observed_memories.memory
    memories = memories._replace(
        known_castles=memories.known_castles.at[1].set(True)
    )
    state = state._replace(
        observed_memories=state.observed_memories._replace(memory=memories)
    )

    chunk = R.collect_reference(
        env,
        1,
        None,
        None,
        state,
        pool,
        policy_apply=_scripted_capture_policy,
        critic_apply=_tagged_critic,
    )
    steps = chunk.steps

    np.testing.assert_array_equal(steps.terminated[0], [True, False, False])
    np.testing.assert_array_equal(steps.truncated[0], [False, True, False])
    np.testing.assert_array_equal(steps.reset[0], [True, True, False])
    np.testing.assert_array_equal(steps.winners[0], [0, -1, -1])
    np.testing.assert_array_equal(steps.completed_lengths[0], [3, 5, 0])
    np.testing.assert_array_equal(steps.rewards[0, 0], [1.0, -1.0])
    np.testing.assert_array_equal(
        chunk.final_state.episode_ids, [11, 21, 30]
    )
    np.testing.assert_array_equal(
        chunk.final_state.episode_steps, [0, 0, 3]
    )
    np.testing.assert_array_equal(chunk.final_state.game_state.time, [0, 0, 3])

    # True termination is zero.  Truncation uses time 5 plus the retained
    # 4x4 known-castle marker (16 * 10).  Ongoing uses the final carry at t=3.
    expected_full_bootstrap = np.array(
        [
            [0.0, 0.0],
            [165.0, 165.25],
            [3.0, 3.25],
        ],
        dtype=np.float32,
    )
    expected_opening_bootstrap = np.where(
        np.array([[True], [False], [False]]),
        0.0,
        -expected_full_bootstrap - 2.0,
    )
    np.testing.assert_allclose(
        steps.bootstrap_values.full_value[0],
        expected_full_bootstrap,
        rtol=0.0,
        atol=2e-5,
    )
    np.testing.assert_allclose(
        steps.bootstrap_values.opening_value[0],
        expected_opening_bootstrap,
        rtol=0.0,
        atol=2e-5,
    )

    fresh = M.init_from_frame(chunk.final_state.observations)
    updated = M.update(memories, chunk.final_state.observations)
    for actual_leaf, fresh_leaf, updated_leaf in zip(
        jax.tree.leaves(chunk.final_state.observed_memories.memory),
        jax.tree.leaves(fresh),
        jax.tree.leaves(updated),
    ):
        np.testing.assert_array_equal(actual_leaf[:2], fresh_leaf[:2])
        np.testing.assert_array_equal(actual_leaf[2], updated_leaf[2])
    assert not bool(
        jnp.any(
            chunk.final_state.observed_memories.memory.known_castles[1]
        )
    )
    np.testing.assert_array_equal(
        chunk.final_state.observed_memories.observed_turns,
        chunk.final_state.observations.turn,
    )


def test_snapshot_resume_exact_across_build_fog_and_deathtouch_boundary():
    pool = _pool(
        _hard_state_at_796(),
        _empty_state_8(),
        _empty_state_8(p0_army=2),
    )
    env = GeneralsEnv(
        grid_dims=(8, 8),
        pool_size=3,
        truncation=1200,
        build_castles=True,
        deathtouch_turn=800,
    )
    state = R.initialize_from_pool(
        pool,
        jrandom.PRNGKey(73),
        num_envs=1,
        symmetries=jnp.zeros((1,), dtype=jnp.int32),
    )._replace(episode_steps=jnp.array([796], dtype=jnp.int32))

    # These are real engine transitions: the scout is captured, its old view
    # ages under fog for three observations, and an affordable build creates a
    # castle on the physical board at 798 -> 799.
    prep = R.collect_reference(
        env,
        3,
        None,
        None,
        state,
        pool,
        policy_apply=_hard_prep_policy,
        critic_apply=_tagged_critic,
    )
    hard_state = prep.final_state
    np.testing.assert_array_equal(
        prep.steps.game_state.time[:, 0], [796, 797, 798]
    )
    np.testing.assert_array_equal(prep.steps.actions[2, 0, 0], BUILD_2_2)
    assert not bool(prep.steps.game_state.castles[2, 0, 2, 2])
    assert bool(hard_state.game_state.castles[0, 2, 2])
    assert int(hard_state.game_state.time[0]) == 799
    assert int(hard_state.episode_steps[0]) == 799
    assert int(
        hard_state.observed_memories.memory.turns_since_seen[0, 0, 7, 7]
    ) == 3
    assert int(
        hard_state.observed_memories.memory.last_army[0, 0, 7, 7]
    ) == 9

    saved = R.snapshot(hard_state, pool, env)
    restored = R.resume(saved, pool, env)
    _assert_trees_equal(restored, hard_state)
    uninterrupted = R.collect_reference(
        env,
        2,
        None,
        None,
        hard_state,
        pool,
        policy_apply=_hard_finish_policy,
        critic_apply=_tagged_critic,
    )
    resumed = R.collect_reference(
        env,
        2,
        None,
        None,
        restored,
        pool,
        policy_apply=_hard_finish_policy,
        critic_apply=_tagged_critic,
    )
    _assert_trees_equal(resumed, uninterrupted)

    steps = resumed.steps
    np.testing.assert_array_equal(steps.game_state.time[:, 0], [799, 800])
    np.testing.assert_array_equal(
        steps.observations.turn[:, 0], [[799, 799], [800, 800]]
    )
    np.testing.assert_array_equal(steps.actions[0, 0], jnp.stack([PASS, PASS]))
    np.testing.assert_array_equal(
        steps.actions[1, 0, 0],
        [P.ENGINE_KIND_MOVE, 0, 6, 3, 0],
    )
    np.testing.assert_array_equal(steps.terminated[:, 0], [False, True])
    np.testing.assert_array_equal(steps.truncated[:, 0], [False, False])
    np.testing.assert_array_equal(steps.winners[:, 0], [-1, 0])
    np.testing.assert_array_equal(steps.completed_lengths[:, 0], [0, 801])
    assert bool(jnp.all(steps.game_state.castles[:, 0, 2, 2]))
    np.testing.assert_array_equal(
        steps.observed_memories.memory.turns_since_seen[:, 0, 0, 7, 7],
        [3, 4],
    )
    # The move cannot win ordinary combat; termination at t=800 is therefore
    # specifically the deathtouch rule, not an ordinary general capture.
    assert int(steps.game_state.armies[1, 0, 0, 7]) > int(
        steps.game_state.armies[1, 0, 0, 6]
    ) - 1
    np.testing.assert_array_equal(steps.rewards[1, 0], [1.0, -1.0])

    deathtouch_active = []
    for timestep in range(2):
        frame = jax.tree.map(
            lambda value: value[timestep, 0, 0], steps.observations
        )
        memory = jax.tree.map(
            lambda value: value[timestep, 0, 0],
            steps.observed_memories.memory,
        )
        inputs = F.actor_inputs(
            frame,
            memory,
            0,
            steps.game_state.grid_dims[timestep, 0],
        )
        deathtouch_active.append(
            inputs.scalars[F.SCALARS.index("deathtouch_active")]
        )
    np.testing.assert_array_equal(deathtouch_active, [0.0, 1.0])


def test_snapshot_resume_is_exact_and_versions_fail_closed():
    pool = _pool(_state(), _state(p0_army=7), _state(p0_army=8))
    env = _new_env(3, truncation=100)
    state = R.initialize_from_pool(
        pool,
        jrandom.PRNGKey(99),
        num_envs=2,
        symmetries=jnp.array([2, 7], dtype=jnp.int32),
    )
    state = state._replace(
        episode_ids=jnp.array([4, 9], dtype=jnp.int32),
        episode_steps=jnp.array([17, 31], dtype=jnp.int32),
    )
    saved = R.snapshot(state, pool, env)
    restored = R.resume(saved, pool, env)
    _assert_trees_equal(restored, state)

    two_steps = R.make_rollout_chunk(
        env,
        2,
        policy_apply=_random_legal_policy,
        critic_apply=_tagged_critic,
    )
    four_steps = R.make_rollout_chunk(
        env,
        4,
        policy_apply=_random_legal_policy,
        critic_apply=_tagged_critic,
    )
    uninterrupted = four_steps(None, None, state, pool)
    first_half = two_steps(None, None, state, pool)
    middle = R.resume(
        R.snapshot(first_half.final_state, pool, env), pool, env
    )
    second_half = two_steps(None, None, middle, pool)
    combined_steps = jax.tree.map(
        lambda first, second: jnp.concatenate([first, second]),
        first_half.steps,
        second_half.steps,
    )
    _assert_trees_equal(combined_steps, uninterrupted.steps)
    _assert_trees_equal(second_half.final_state, uninterrupted.final_state)
    _assert_trees_equal(second_half.final_values, uninterrupted.final_values)

    mismatches = (
        ("snapshot_version", "snapshot version mismatch"),
        ("collector_state_version", "collector state version mismatch"),
        ("wire_abi_version", "wire ABI version mismatch"),
        ("memory_abi_version", "memory ABI version mismatch"),
    )
    for field, message in mismatches:
        incompatible = replace(saved, **{field: getattr(saved, field) + 1})
        with pytest.raises(ValueError, match=message):
            R.resume(incompatible, pool, env)

    with pytest.raises(ValueError, match="reset-pool size mismatch"):
        R.resume(replace(saved, pool_size=2), pool, env)

    changed_pool = pool._replace(armies=pool.armies.at[0, 0, 0].add(1))
    with pytest.raises(ValueError, match="reset-pool contents mismatch"):
        R.resume(saved, changed_pool, env)

    changed_rules = _new_env(3, truncation=101)
    with pytest.raises(ValueError, match="environment/rules mismatch"):
        R.resume(saved, pool, changed_rules)


def _jaxpr_primitive_names(value):
    """Recursively include primitives hidden inside jit/scan sub-jaxprs."""
    if hasattr(value, "eqns"):
        names = []
        for equation in value.eqns:
            names.append(equation.primitive.name)
            names.extend(_jaxpr_primitive_names(equation.params))
        return names
    if hasattr(value, "jaxpr") and hasattr(value.jaxpr, "eqns"):
        return _jaxpr_primitive_names(value.jaxpr)
    if isinstance(value, dict):
        return [
            name
            for child in value.values()
            for name in _jaxpr_primitive_names(child)
        ]
    if isinstance(value, (tuple, list)):
        return [
            name for child in value for name in _jaxpr_primitive_names(child)
        ]
    return []


def test_hot_scan_jaxpr_has_no_host_callbacks():
    pool = _pool(_state(), _state(p0_army=7))
    env = _new_env(2, truncation=3)
    state = R.initialize_from_pool(
        pool,
        jrandom.PRNGKey(5),
        num_envs=1,
        symmetries=jnp.array([3], dtype=jnp.int32),
    )
    rollout = R.make_rollout_chunk(
        env,
        2,
        policy_apply=_random_legal_policy,
        critic_apply=_tagged_critic,
    )
    closed_jaxpr = jax.make_jaxpr(rollout)(None, None, state, pool)
    primitives = set(_jaxpr_primitive_names(closed_jaxpr))

    assert "scan" in primitives
    assert primitives.isdisjoint(
        {
            "pure_callback",
            "io_callback",
            "debug_callback",
            "host_callback",
            "outside_call",
        }
    )
