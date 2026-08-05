"""Acceptance coverage for the Stage 9 turn-window continuation source."""

import dataclasses

import jax
import jax.numpy as jnp
import jax.random as jrandom
import numpy as np
import pytest

from generals.core import game
from generals.core.env import GeneralsEnv
from training import build_reservoir as BR
from training import collector as R
from training import deathtouch_reservoir as DR


BOARD_SIZE = 4


def _state(turn):
    grid = jnp.zeros((BOARD_SIZE, BOARD_SIZE), dtype=jnp.int32)
    grid = grid.at[0, 0].set(1).at[-1, -1].set(2)
    state = game.create_initial_state(grid)
    return state._replace(
        time=jnp.int32(turn),
        armies=state.armies.at[0, 0].set(jnp.int32(turn + 2)),
    )


def _pool(*states):
    return jax.tree.map(lambda *values: jnp.stack(values), *states)


def _env(pool_size):
    return GeneralsEnv(
        grid_dims=(BOARD_SIZE, BOARD_SIZE),
        pool_size=pool_size,
        truncation=1200,
        build_castles=True,
        deathtouch_turn=800,
    )


def _collector(pool, seed=0):
    batch_size = int(pool.armies.shape[0])
    return R.initialize_from_pool(
        pool,
        jrandom.PRNGKey(seed),
        num_envs=batch_size,
        symmetries=jnp.arange(batch_size, dtype=jnp.int32) % 8,
    )


def _config(capacity=4, fraction=0.25):
    return DR.DeathtouchCurriculumConfig(
        capacity=capacity,
        target_lane_fraction=fraction,
        window_start=750,
        window_end=850,
        full_game_only=True,
        seed_min_size=1,
        seed_chunk_steps=10,
    )


def _assert_trees_equal(actual, expected):
    assert jax.tree.structure(actual) == jax.tree.structure(expected)
    for actual_leaf, expected_leaf in zip(
        jax.tree.leaves(actual), jax.tree.leaves(expected)
    ):
        np.testing.assert_array_equal(actual_leaf, expected_leaf)


def _lanes_equal(left, left_lane, right, right_lane):
    return all(
        np.array_equal(
            np.asarray(jax.device_get(left_leaf))[left_lane],
            np.asarray(jax.device_get(right_leaf))[right_lane],
        )
        for left_leaf, right_leaf in zip(
            jax.tree.leaves(left), jax.tree.leaves(right)
        )
    )


def test_window_is_inclusive_and_opening_lanes_are_excluded():
    pool = _pool(*(_state(turn) for turn in (749, 750, 800, 850, 851)))
    state = _collector(pool)
    config = _config(capacity=5)
    np.testing.assert_array_equal(
        DR.eligibility_by_lane(state, config),
        [False, True, True, True, False],
    )
    opening = state._replace(
        opening_episode=state.opening_episode.at[2].set(True)
    )
    np.testing.assert_array_equal(
        DR.eligibility_by_lane(opening, config),
        [False, True, False, True, False],
    )


def test_algorithm_r_is_deterministic_and_chunking_invariant():
    pool = _pool(*(_state(750 + lane) for lane in range(12)))
    env = _env(12)
    state = _collector(pool, seed=11)
    config = _config(capacity=4)
    empty = DR.DeathtouchReservoir(snapshot=None, eligible_seen=0)

    one = DR.update_from_state(
        empty, state, pool, env, config, seed=91, update_step=7
    )
    again = DR.update_from_state(
        empty, state, pool, env, config, seed=91, update_step=7
    )
    split = DR.update_from_state(
        empty,
        R.select_collector_lanes(state, np.arange(5)),
        pool,
        env,
        config,
        seed=91,
        update_step=7,
    )
    split = DR.update_from_state(
        split,
        R.select_collector_lanes(state, np.arange(5, 12)),
        pool,
        env,
        config,
        seed=91,
        update_step=7,
    )

    assert one.size == again.size == split.size == 4
    assert one.eligible_seen == again.eligible_seen == split.eligible_seen == 12
    _assert_trees_equal(one.snapshot.state, again.snapshot.state)
    _assert_trees_equal(one.snapshot.state, split.snapshot.state)
    DR.validate_reservoir(one, config, pool, env)


def test_bootstrap_prefix_retires_before_algorithm_r_with_exact_replay():
    pool = _pool(*(_state(750 + lane) for lane in range(9)))
    env = _env(9)
    state = _collector(pool, seed=17)
    config = _config(capacity=8)
    seed_state = R.select_collector_lanes(state, np.arange(4))
    captured = DR.update_from_state(
        DR.DeathtouchReservoir(snapshot=None, eligible_seen=0),
        seed_state,
        pool,
        env,
        config,
        seed=71,
        update_step=0,
    )
    bootstrap = dataclasses.replace(
        captured,
        eligible_seen=0,
        bootstrap_lanes=captured.size,
    )
    DR.validate_reservoir(bootstrap, config, pool, env)

    partial_input = R.select_collector_lanes(state, np.arange(4, 6))
    partial = DR.update_from_state(
        bootstrap,
        partial_input,
        pool,
        env,
        config,
        seed=71,
        update_step=1,
    )
    replayed_partial = DR.update_from_state(
        bootstrap,
        partial_input,
        pool,
        env,
        config,
        seed=71,
        update_step=1,
    )
    assert partial.size == 4
    assert partial.eligible_seen == 2
    assert partial.bootstrap_lanes == 2
    _assert_trees_equal(partial.snapshot.state, replayed_partial.snapshot.state)
    for slot in (0, 1):
        assert _lanes_equal(
            partial.snapshot.state,
            slot,
            bootstrap.snapshot.state,
            slot,
        )
    # Retirement proceeds from the end of the bootstrap prefix. The source
    # mapping is therefore deterministic even before Algorithm R is active.
    assert _lanes_equal(partial.snapshot.state, 2, state, 5)
    assert _lanes_equal(partial.snapshot.state, 3, state, 4)
    DR.validate_reservoir(partial, config, pool, env)

    final_input = R.select_collector_lanes(state, np.arange(6, 8))
    retired = DR.update_from_state(
        partial,
        final_input,
        pool,
        env,
        config,
        seed=71,
        update_step=2,
    )
    replayed_retired = DR.update_from_state(
        replayed_partial,
        final_input,
        pool,
        env,
        config,
        seed=71,
        update_step=2,
    )
    assert retired.size == 4
    assert retired.eligible_seen == 4
    assert retired.bootstrap_lanes == 0
    _assert_trees_equal(retired.snapshot.state, replayed_retired.snapshot.state)
    for slot, source_lane in enumerate((7, 6, 5, 4)):
        assert _lanes_equal(
            retired.snapshot.state, slot, state, source_lane
        )
    assert not any(
        _lanes_equal(retired.snapshot.state, slot, state, bootstrap_lane)
        for slot in range(retired.size)
        for bootstrap_lane in range(4)
    )
    DR.validate_reservoir(retired, config, pool, env)

    appended = DR.update_from_state(
        retired,
        R.select_collector_lanes(state, np.asarray([8])),
        pool,
        env,
        config,
        seed=71,
        update_step=3,
    )
    assert appended.size == 5
    assert appended.eligible_seen == 5
    assert appended.bootstrap_lanes == 0
    DR.validate_reservoir(appended, config, pool, env)


def test_reservoir_types_are_not_interchangeable():
    pool = _pool(_state(800))
    env = _env(1)
    state = _collector(pool)
    build_config = BR.BuildOpportunityConfig(
        capacity=1,
        target_lane_fraction=1.0,
        seed_min_size=1,
        seed_max_steps=1,
    )
    deathtouch_config = _config(capacity=1, fraction=1.0)
    build = BR.BuildReservoir(snapshot=None, eligible_seen=0)
    deathtouch = DR.DeathtouchReservoir(snapshot=None, eligible_seen=0)

    assert not isinstance(deathtouch, BR.BuildReservoir)
    with pytest.raises(TypeError, match="must be a BuildReservoir"):
        BR.validate_reservoir(
            deathtouch, build_config, pool, env
        )
    with pytest.raises(TypeError, match="must be a BuildReservoir"):
        BR.update_from_state(
            deathtouch,
            state,
            pool,
            env,
            build_config,
            seed=1,
            update_step=0,
        )
    with pytest.raises(TypeError, match="must be a DeathtouchReservoir"):
        DR.validate_reservoir(
            build, deathtouch_config, pool, env
        )
    with pytest.raises(TypeError, match="must be a DeathtouchReservoir"):
        DR.update_from_state(
            build,
            state,
            pool,
            env,
            deathtouch_config,
            seed=1,
            update_step=0,
        )


def test_mixture_fills_only_shortfall_and_preserves_whole_context():
    ordinary = tuple(_state(100 + lane) for lane in range(8))
    window = tuple(_state(800 + lane) for lane in range(2))
    pool = _pool(*(ordinary + window))
    env = _env(10)
    all_state = _collector(pool, seed=23)
    config = _config(capacity=2, fraction=0.25)
    sources = R.select_collector_lanes(all_state, np.arange(8, 10))
    reservoir = DR.update_from_state(
        DR.DeathtouchReservoir(snapshot=None, eligible_seen=0),
        sources,
        pool,
        env,
        config,
        seed=33,
        update_step=4,
    )
    reservoir = dataclasses.replace(
        reservoir,
        eligible_seen=0,
        bootstrap_lanes=reservoir.size,
    )
    reservoir_state = R.resume(reservoir.snapshot, pool, env)
    target = R.select_collector_lanes(all_state, np.arange(8))
    mixed, updated, metrics = DR.mix_into_state(
        reservoir,
        target,
        pool,
        env,
        config,
        seed=44,
        update_step=5,
    )

    assert metrics["natural_window_lanes"] == 0
    assert metrics["target_window_lanes"] == 2
    assert metrics["injected_lanes"] == 2
    assert metrics["post_mix_window_lanes"] == 2
    assert metrics["bootstrap_lanes_remaining"] == 2
    assert metrics["bootstrap_lane_fraction"] == 1.0
    assert metrics["bootstrap_injected_lanes"] == 2
    assert updated.injected_lanes == 2
    assert updated.bootstrap_lanes == 2
    changed = [
        lane
        for lane in range(8)
        if not _lanes_equal(mixed, lane, target, lane)
    ]
    assert len(changed) == 2
    for lane in range(8):
        if lane not in changed:
            assert _lanes_equal(mixed, lane, target, lane)
            continue
        matches = [
            source_lane
            for source_lane in range(2)
            if _lanes_equal(mixed, lane, reservoir_state, source_lane)
        ]
        assert len(matches) == 1


def test_stage9_metadata_retains_build_source_and_fails_closed():
    metadata = DR.default_stage9_curriculum_state(
        deathtouch_config=_config(capacity=9)
    )
    assert metadata["stage"] == 9
    assert BR.config_from_curriculum_state(metadata) is not None
    assert DR.config_from_curriculum_state(metadata) == _config(capacity=9)

    malformed = dict(metadata)
    malformed.pop("deathtouch")
    with pytest.raises(ValueError, match="fields mismatch"):
        DR.config_from_curriculum_state(malformed)


def test_validation_binds_window_to_live_deathtouch_rule():
    pool = _pool(_state(800))
    state = _collector(pool)
    env = _env(1)
    reservoir = DR.update_from_state(
        DR.DeathtouchReservoir(snapshot=None, eligible_seen=0),
        state,
        pool,
        env,
        _config(capacity=1),
        seed=1,
        update_step=0,
    )
    bad = DR.DeathtouchCurriculumConfig(
        capacity=1,
        target_lane_fraction=1.0,
        window_start=700,
        window_end=799,
        seed_min_size=1,
    )
    with pytest.raises(ValueError, match="must contain"):
        DR.validate_reservoir(reservoir, bad, pool, env)


def test_build_mixture_cannot_overwrite_a_protected_stage9_lane():
    build_source = _state(100)
    build_source = build_source._replace(
        armies=build_source.armies.at[0, 1].set(80),
        ownership=build_source.ownership.at[0, 0, 1].set(True),
        ownership_neutral=build_source.ownership_neutral.at[0, 1].set(False),
    )
    window_target = _state(800)
    pool = _pool(build_source, window_target)
    env = _env(2)
    state = _collector(pool, seed=55)
    build_config = BR.BuildOpportunityConfig(
        capacity=1,
        target_lane_fraction=1.0,
        seed_min_size=1,
        seed_max_steps=1,
    )
    source = R.select_collector_lanes(state, np.asarray([0]))
    reservoir = BR.update_from_state(
        BR.BuildReservoir(snapshot=None, eligible_seen=0),
        source,
        pool,
        env,
        build_config,
        seed=66,
        update_step=1,
    )
    target = R.select_collector_lanes(state, np.asarray([1]))
    mixed, _, metrics = BR.mix_into_state(
        reservoir,
        target,
        pool,
        env,
        build_config,
        seed=77,
        update_step=2,
        protected_lanes=DR.eligibility_by_lane(target, _config(capacity=1)),
    )

    assert metrics["protected_lanes"] == 1
    assert metrics["available_injection_targets"] == 0
    assert metrics["injected_lanes"] == 0
    _assert_trees_equal(mixed, target)
