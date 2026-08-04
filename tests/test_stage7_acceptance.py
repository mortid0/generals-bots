"""End-to-end Stage 7 collector boundary and shaping acceptance tests."""
from __future__ import annotations

import jax
import jax.numpy as jnp
import jax.random as jrandom
import numpy as np
import pytest

from generals.core import game
from generals.core.env import GeneralsEnv
from training import collector as R
from training import collector_persistence as CP
from training import critic as C
from training import critic_features as CF
from training import curriculum as CU
from training import features as F
from training import memory as M
from training import opening_metrics as OM
from training import policy as P
from training import wire as W


PASS = jnp.asarray([P.ENGINE_KIND_PASS, 0, 0, 0, 0], dtype=jnp.int32)
MOVE_RIGHT = jnp.asarray(
    [P.ENGINE_KIND_MOVE, 0, 0, 3, 0], dtype=jnp.int32
)


def _state(*, time=0, p0_army=5):
    grid = jnp.zeros((4, 4), dtype=jnp.int32)
    grid = grid.at[0, 0].set(1).at[3, 3].set(2)
    state = game.create_initial_state(grid)
    return state._replace(
        armies=state.armies.at[0, 0].set(jnp.int32(p0_army)),
        time=jnp.int32(time),
    )


def _stack(*states):
    return jax.tree.map(lambda *values: jnp.stack(values), *states)


def _collector_for_states(
    pool,
    states,
    *,
    opening,
    horizons,
    episode_steps,
    pbrs_scales=None,
):
    batch = states.armies.shape[0]
    base = R.initialize_from_pool(
        pool,
        jrandom.PRNGKey(9),
        num_envs=batch,
        symmetries=jnp.zeros((batch,), dtype=jnp.int32),
    )
    observations = W.encode_wire(R._observe_both(states))
    frame_zero = observations._replace(
        turn=jnp.zeros_like(observations.turn)
    )
    memories = M.init_from_frame(frame_zero)
    observed_memories = CF.ObservedMemories(
        memory=memories,
        observed_turns=observations.turn,
    )
    contacts = jax.vmap(CU.update_contact)(
        jnp.zeros((batch,), dtype=bool),
        jnp.full((batch,), -1, dtype=jnp.int32),
        states,
    )
    result = base._replace(
        game_state=states,
        observations=observations,
        observed_memories=observed_memories,
        opening_episode=jnp.asarray(opening, dtype=bool),
        episode_horizon=jnp.asarray(horizons, dtype=jnp.int32),
        episode_steps=jnp.asarray(episode_steps, dtype=jnp.int32),
        ever_contact=contacts.ever_contact,
        contact_turn=contacts.contact_turn,
        episode_pbrs_scale=(
            base.episode_pbrs_scale
            if pbrs_scales is None
            else jnp.asarray(pbrs_scales, dtype=jnp.float32)
        ),
    )
    R._validate_collector_state(result)
    return result


def _capture_policy(_params, inputs, _key):
    seat = inputs.scalars[F.SCALARS.index("seat")].astype(jnp.int32)
    return jnp.where(seat == 0, MOVE_RIGHT, PASS), jnp.float32(0.0)


def _pass_policy(_params, _inputs, _key):
    return PASS, jnp.float32(0.0)


def _tagged_critic(_params, _inputs):
    return C.CriticOutputs(
        full_value=jnp.float32(3.0),
        opening_value=jnp.float32(7.0),
    )


def _runtime(*, opening_probability=1.0, pbrs_scale=1.0, gamma=0.999):
    return CU.CurriculumRuntime(
        opening_probability=jnp.float32(opening_probability),
        pbrs_scale=jnp.float32(pbrs_scale),
        gamma=jnp.float32(gamma),
    )


@pytest.mark.parametrize("horizon", [80, 100])
def test_opening_horizon_is_inclusive_and_has_no_off_by_one(horizon):
    pool = _stack(_state(), _state())
    env = GeneralsEnv(grid_dims=(4, 4), pool_size=2, truncation=1200)
    config = CU.OpeningCurriculumConfig(
        opening_horizon_min=horizon,
        opening_horizon_max=horizon,
    )
    states = _stack(
        _state(time=horizon - 2),
        _state(time=horizon - 1),
    )
    collector = _collector_for_states(
        pool,
        states,
        opening=[True, True],
        horizons=[horizon, horizon],
        episode_steps=[horizon - 2, horizon - 1],
    )

    chunk = R.make_rollout_chunk(
        env,
        1,
        policy_apply=_pass_policy,
        critic_apply=_tagged_critic,
        curriculum_config=config,
    )(None, None, collector, pool, _runtime())

    np.testing.assert_array_equal(chunk.steps.truncated[0], [False, True])
    np.testing.assert_array_equal(chunk.steps.reset[0], [False, True])
    np.testing.assert_array_equal(
        chunk.steps.bootstrap_values.opening_value[0, 1],
        np.zeros((2,), dtype=np.float32),
    )


def test_cutoff_scores_last_state_before_reset_and_rewards_stay_zero_sum():
    pool = _stack(_state(), _state())
    env = GeneralsEnv(grid_dims=(4, 4), pool_size=2, truncation=1200)
    config = CU.OpeningCurriculumConfig()
    current = _stack(_state(time=79))
    collector = _collector_for_states(
        pool,
        current,
        opening=[True],
        horizons=[80],
        episode_steps=[79],
    )

    chunk = R.make_rollout_chunk(
        env,
        1,
        policy_apply=_capture_policy,
        critic_apply=_tagged_critic,
        curriculum_config=config,
    )(None, None, collector, pool, _runtime(pbrs_scale=0.0))

    # P0 claims one of 16 playable cells on the cutoff transition. The
    # post-reset pool state is tied 1-1, so this distinguishes last_state.
    expected = np.asarray([1.0 / 16.0, -1.0 / 16.0], dtype=np.float32)
    np.testing.assert_allclose(
        chunk.steps.opening_scores[0, 0], expected, rtol=1e-6, atol=0
    )
    np.testing.assert_allclose(
        chunk.steps.rewards[0, 0], expected, rtol=1e-6, atol=0
    )
    np.testing.assert_array_equal(chunk.steps.environment_rewards[0, 0], 0.0)
    np.testing.assert_allclose(
        chunk.steps.rewards.sum(axis=-1), 0.0, rtol=0, atol=1e-7
    )
    np.testing.assert_array_equal(
        chunk.final_state.game_state.time, np.zeros((1,), dtype=np.int32)
    )
    metrics = OM.summarize_opening_rollout(chunk)
    assert metrics["opening_transitions"] == 1
    np.testing.assert_allclose(metrics["new_cells_per_move"], [1.0, 0.0])
    assert metrics["pass_rate"] == [0.0, 1.0]
    assert "dimension:4x4" in metrics["topology_buckets"]

    # Host metrics consume compact rollout leaves, not the large spatial
    # ownership and mountain histories retained for PPO inputs.
    poisoned_state = chunk.steps.game_state._replace(
        ownership=object(), mountains=object()
    )
    compact_chunk = chunk._replace(
        steps=chunk.steps._replace(game_state=poisoned_state)
    )
    rollout = OM.summarize_rollout(
        compact_chunk, include_opening_diagnostics=True
    )
    assert rollout["opening_cutoffs"] == 1
    assert rollout["full_game_timeouts"] == 0
    assert rollout["truncations"] == 1
    assert rollout["land_at_turn"] == metrics["land_at_turn"]
    assert (
        rollout["two_turn_reversal_rate"]
        == metrics["two_turn_reversal_rate"]
    )
    assert rollout["opening_diagnostics"] == metrics

    repeated = jax.tree.map(
        lambda value: jnp.concatenate((value, value), axis=0), chunk.steps
    )
    p0_actions = jnp.stack(
        (
            jnp.asarray([P.ENGINE_KIND_MOVE, 0, 0, 3, 0]),
            jnp.asarray([P.ENGINE_KIND_MOVE, 0, 1, 2, 0]),
        )
    )
    actions = jnp.stack(
        (p0_actions, jnp.stack((PASS, PASS))), axis=1
    )[:, None]
    repeated = repeated._replace(
        actions=actions,
        env_actions=actions,
        episode_ids=jnp.zeros((2, 1), dtype=jnp.int32),
        episode_steps=jnp.arange(2, dtype=jnp.int32)[:, None],
        reinforcement_moves=jnp.asarray(
            [[[True, False]], [[True, False]]]
        ),
        new_cells=jnp.zeros((2, 1, 2), dtype=bool),
    )
    loop_metrics = OM.summarize_opening_rollout(
        chunk._replace(steps=repeated)
    )
    assert loop_metrics["reinforcement_rate"] == [1.0, 0.0]
    assert loop_metrics["two_turn_reversal_rate"] == [0.5, 0.0]


def test_shared_contact_persists_then_clears_exactly_once_on_reset():
    contacted = _state(time=5)
    contacted = contacted._replace(
        ownership=contacted.ownership.at[0, 1, 1].set(True).at[1, 2, 2].set(True),
        ownership_neutral=contacted.ownership_neutral.at[1, 1].set(False).at[2, 2].set(False),
    )
    pool = _stack(_state(), _state())
    env = GeneralsEnv(grid_dims=(4, 4), pool_size=2, truncation=1200)
    collector = _collector_for_states(
        pool,
        _stack(contacted),
        opening=[True],
        horizons=[6],
        episode_steps=[5],
    )
    assert bool(collector.ever_contact[0])
    assert int(collector.contact_turn[0]) == 5

    chunk = R.make_rollout_chunk(
        env,
        1,
        policy_apply=_pass_policy,
        critic_apply=_tagged_critic,
        curriculum_config=CU.OpeningCurriculumConfig(),
    )(None, None, collector, pool, _runtime())

    assert bool(chunk.steps.ever_contact[0, 0])
    assert int(chunk.steps.contact_turn[0, 0]) == 5
    assert not bool(chunk.final_state.ever_contact[0])
    assert int(chunk.final_state.contact_turn[0]) == -1
    assert int(chunk.final_state.episode_ids[0]) == 1


def test_first_contact_on_opening_cutoff_is_recorded_on_that_transition():
    approaching = _state(time=79)
    approaching = approaching._replace(
        armies=approaching.armies.at[0, 2].set(jnp.int32(1)),
        ownership=approaching.ownership.at[1, 0, 2].set(True),
        ownership_neutral=approaching.ownership_neutral.at[0, 2].set(False),
    )
    pool = _stack(_state(), _state())
    env = GeneralsEnv(grid_dims=(4, 4), pool_size=2, truncation=1200)
    collector = _collector_for_states(
        pool,
        _stack(approaching),
        opening=[True],
        horizons=[80],
        episode_steps=[79],
    )
    assert not bool(collector.ever_contact[0])

    chunk = R.make_rollout_chunk(
        env,
        1,
        policy_apply=_capture_policy,
        critic_apply=_tagged_critic,
        curriculum_config=CU.OpeningCurriculumConfig(),
    )(None, None, collector, pool, _runtime())

    assert bool(chunk.steps.truncated[0, 0])
    assert bool(chunk.steps.first_contact_event[0, 0])
    assert not bool(chunk.final_state.ever_contact[0])
    assert OM.summarize_opening_rollout(chunk)["first_contact_events"] == 1


def test_contact_present_at_episode_start_is_recorded_exactly_once():
    contacted = _state()
    contacted = contacted._replace(
        ownership=contacted.ownership.at[0, 1, 1].set(True).at[1, 2, 2].set(True),
        ownership_neutral=contacted.ownership_neutral.at[1, 1].set(False).at[2, 2].set(False),
    )
    pool = _stack(_state(), _state())
    env = GeneralsEnv(grid_dims=(4, 4), pool_size=2, truncation=1200)
    collector = _collector_for_states(
        pool,
        _stack(contacted),
        opening=[True],
        horizons=[2],
        episode_steps=[0],
    )
    assert bool(collector.ever_contact[0])
    assert int(collector.contact_turn[0]) == 0

    chunk = R.make_rollout_chunk(
        env,
        2,
        policy_apply=_pass_policy,
        critic_apply=_tagged_critic,
        curriculum_config=CU.OpeningCurriculumConfig(),
    )(None, None, collector, pool, _runtime())

    np.testing.assert_array_equal(
        chunk.steps.first_contact_event[:, 0], [True, False]
    )
    assert OM.summarize_opening_rollout(chunk)["first_contact_events"] == 1


def test_mixed_opening_and_full_lanes_share_one_pbrs_contact_weight():
    pool = _stack(_state(), _state())
    env = GeneralsEnv(grid_dims=(4, 4), pool_size=2, truncation=2)
    collector = _collector_for_states(
        pool,
        _stack(_state(), _state()),
        opening=[True, False],
        horizons=[1, 1200],
        episode_steps=[0, 0],
    )
    chunk = R.make_rollout_chunk(
        env,
        1,
        policy_apply=_pass_policy,
        critic_apply=_tagged_critic,
        curriculum_config=CU.OpeningCurriculumConfig(),
    )(None, None, collector, pool, _runtime(opening_probability=0.0))

    np.testing.assert_array_equal(chunk.steps.opening_episode[0], [True, False])
    np.testing.assert_array_equal(chunk.steps.reset[0], [True, False])
    np.testing.assert_allclose(
        chunk.steps.shaping_rewards.sum(axis=-1), 0.0, rtol=0, atol=1e-7
    )
    np.testing.assert_array_equal(
        chunk.steps.potential_weight[0], np.ones((2,), dtype=np.float32)
    )


def test_full_timeout_keeps_successor_potential_but_opening_cutoff_zeros_it():
    imbalanced = _state(time=1)
    imbalanced = imbalanced._replace(
        ownership=imbalanced.ownership.at[0, 0, 1].set(True),
        ownership_neutral=imbalanced.ownership_neutral.at[0, 1].set(False),
    )
    pool = _stack(_state(), _state())
    env = GeneralsEnv(grid_dims=(4, 4), pool_size=2, truncation=2)
    config = CU.OpeningCurriculumConfig()
    collector = _collector_for_states(
        pool,
        _stack(imbalanced, imbalanced),
        opening=[True, False],
        horizons=[2, 2],
        episode_steps=[1, 1],
        pbrs_scales=[1.0, 1.0],
    )
    runtime = _runtime(opening_probability=0.0, pbrs_scale=0.25, gamma=0.9)

    chunk = R.make_rollout_chunk(
        env,
        1,
        policy_apply=_pass_policy,
        critic_apply=_tagged_critic,
        curriculum_config=config,
    )(None, None, collector, pool, runtime)

    current = CU.land_potential(imbalanced, False, -1, config)
    successor_state = game.step(imbalanced, jnp.stack((PASS, PASS)))[0]
    successor = CU.land_potential(successor_state, False, -1, config)
    expected_opening = CU.pbrs_delta(
        current, successor, runtime.gamma, boundary=True
    )
    expected_full = CU.pbrs_delta(current, successor, runtime.gamma)
    np.testing.assert_allclose(
        chunk.steps.shaping_rewards[0, 0], expected_opening
    )
    np.testing.assert_allclose(
        chunk.steps.shaping_rewards[0, 1],
        expected_full,
        rtol=1.0e-6,
        atol=1.0e-8,
    )
    np.testing.assert_array_equal(
        chunk.steps.bootstrap_values.opening_value[0, 0], [0.0, 0.0]
    )
    np.testing.assert_array_equal(
        chunk.steps.bootstrap_values.full_value[0, 1], [3.0, 3.0]
    )
    np.testing.assert_allclose(
        chunk.final_state.episode_pbrs_scale, [0.25, 0.25]
    )
    rollout = OM.summarize_rollout(chunk)
    assert rollout["truncations"] == 2
    assert rollout["opening_cutoffs"] == 1
    assert rollout["full_game_timeouts"] == 1


def test_pbrs_scale_is_frozen_until_the_episode_resets():
    pool = _stack(_state(), _state())
    env = GeneralsEnv(grid_dims=(4, 4), pool_size=2, truncation=20)
    collector = _collector_for_states(
        pool,
        _stack(_state()),
        opening=[False],
        horizons=[20],
        episode_steps=[0],
        pbrs_scales=[0.75],
    )

    chunk = R.make_rollout_chunk(
        env,
        1,
        policy_apply=_pass_policy,
        critic_apply=_tagged_critic,
        curriculum_config=CU.OpeningCurriculumConfig(),
    )(None, None, collector, pool, _runtime(pbrs_scale=0.25))

    assert not bool(chunk.steps.reset[0, 0])
    np.testing.assert_array_equal(
        chunk.final_state.episode_pbrs_scale, [0.75]
    )


def test_stage7_collector_metadata_roundtrips_through_snapshot(tmp_path):
    pool = _stack(_state(), _state())
    env = GeneralsEnv(grid_dims=(4, 4), pool_size=2, truncation=1200)
    state = _collector_for_states(
        pool,
        _stack(_state(time=7)),
        opening=[True],
        horizons=[91],
        episode_steps=[7],
        pbrs_scales=[0.75],
    )._replace(
        ever_contact=jnp.asarray([True]),
        contact_turn=jnp.asarray([7], dtype=jnp.int32),
    )
    path = tmp_path / "stage7.snapshot"
    CP.save_snapshot(path, R.snapshot(state, pool, env))

    restored = R.resume(CP.load_snapshot(path), pool, env)

    for field in (
        "ever_contact",
        "contact_turn",
        "opening_episode",
        "episode_horizon",
        "episode_pbrs_scale",
    ):
        np.testing.assert_array_equal(getattr(restored, field), getattr(state, field))
