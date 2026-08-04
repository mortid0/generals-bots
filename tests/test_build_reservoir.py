"""Stage 8 build-opportunity reservoir acceptance tests.

The tests use real ``CollectorState`` continuations throughout.  They pin the
important curriculum invariant: a reservoir lane is a whole continuation,
not a reconstructed game board or a freshly observed approximation.
"""

import jax
import jax.numpy as jnp
import jax.random as jrandom
import numpy as np

from generals.core import game
from generals.core.env import GeneralsEnv
from training import build_reservoir as BR
from training import collector as R
from training import collector_persistence as CP
from training import critic as C
from training import features as F
from training import policy as P


BOARD_SIZE = 4
PASS = jnp.array([P.ENGINE_KIND_PASS, 0, 0, 0, 0], dtype=jnp.int32)
MOVE_RIGHT = jnp.array(
    [P.ENGINE_KIND_MOVE, 0, 0, 3, 0], dtype=jnp.int32
)
BUILD_RIGHT = jnp.array(
    [P.ENGINE_KIND_BUILD, 0, 1, 0, 0], dtype=jnp.int32
)


def _pool(*states):
    return jax.tree.map(lambda *values: jnp.stack(values), *states)


def _env(pool_size, *, truncation=1200):
    return GeneralsEnv(
        grid_dims=(BOARD_SIZE, BOARD_SIZE),
        pool_size=pool_size,
        truncation=truncation,
        build_castles=True,
        deathtouch_turn=None,
    )


def _state(*, legal_build, tag, general_army=1):
    grid = jnp.zeros((BOARD_SIZE, BOARD_SIZE), dtype=jnp.int32)
    grid = grid.at[0, 0].set(1).at[-1, -1].set(2)
    state = game.create_initial_state(grid)._replace(
        armies=game.create_initial_state(grid).armies.at[0, 0].set(
            jnp.int32(general_army)
        ),
        time=jnp.int32(tag),
    )
    if not legal_build:
        return state
    # (0, 1) costs 47 next to the P0 general.  The tag also makes every
    # candidate's physical state distinguishable after Algorithm R sampling.
    return state._replace(
        armies=state.armies.at[0, 1].set(jnp.int32(60 + tag)),
        ownership=state.ownership.at[0, 0, 1].set(True),
        ownership_neutral=state.ownership_neutral.at[0, 1].set(False),
    )


def _collector(pool, *, seed=0):
    batch_size = int(pool.armies.shape[0])
    return R.initialize_from_pool(
        pool,
        jrandom.PRNGKey(seed),
        num_envs=batch_size,
        symmetries=(jnp.arange(batch_size, dtype=jnp.int32) % 8),
    )


def _config(*, capacity, target_lane_fraction=0.2):
    return BR.BuildOpportunityConfig(
        capacity=capacity,
        target_lane_fraction=target_lane_fraction,
        full_game_only=True,
        seed_min_size=1,
        seed_max_steps=8,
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


def _zero_critic(_params, _inputs):
    zero = jnp.float32(0.0)
    return C.CriticOutputs(full_value=zero, opening_value=zero)


def _advance_policy(_params, inputs, _key):
    seat = inputs.scalars[F.SCALARS.index("seat")]
    return jnp.where(seat == 0, MOVE_RIGHT, PASS), jnp.float32(-0.25)


def _build_policy(_params, inputs, _key):
    seat = inputs.scalars[F.SCALARS.index("seat")]
    return jnp.where(seat == 0, BUILD_RIGHT, PASS), jnp.float32(-0.5)


def test_real_collector_trajectory_reaches_and_captures_build_continuation():
    """An ordinary move creates the opportunity captured at a chunk boundary."""
    initial = _state(legal_build=False, tag=0, general_army=60)
    pool = _pool(initial)
    env = _env(1, truncation=20)
    state = R.initialize_from_pool(
        pool,
        jrandom.PRNGKey(7),
        num_envs=1,
        symmetries=jnp.zeros((1,), dtype=jnp.int32),
    )
    np.testing.assert_array_equal(BR.eligibility_by_lane(state, env), [False])

    advance = R.make_rollout_chunk(
        env,
        1,
        policy_apply=_advance_policy,
        critic_apply=_zero_critic,
    )(None, None, state, pool)
    jax.block_until_ready(advance)
    np.testing.assert_array_equal(
        BR.eligibility_by_lane(advance.final_state, env), [True]
    )

    reservoir = BR.update_from_state(
        BR.BuildReservoir(snapshot=None, eligible_seen=0),
        advance.final_state,
        pool,
        env,
        _config(capacity=4),
        seed=91,
        update_step=3,
    )
    assert reservoir.size == 1
    assert reservoir.eligible_seen == 1
    restored = R.resume(reservoir.snapshot, pool, env)
    _assert_trees_equal(restored, advance.final_state)

    # The captured continuation is immediately actionable; no observation or
    # memory reconstruction is needed before executing the legal build.
    built = R.make_rollout_chunk(
        env,
        1,
        policy_apply=_build_policy,
        critic_apply=_zero_critic,
    )(None, None, restored, pool)
    jax.block_until_ready(built)
    assert bool(built.steps.builds.eligible[0, 0, 0])
    assert bool(built.steps.builds.selected[0, 0, 0])
    assert bool(built.steps.builds.executed[0, 0, 0])
    assert bool(built.final_state.game_state.castles[0, 0, 1])


def test_algorithm_r_is_deterministic_and_chunking_invariant():
    candidates = tuple(
        _state(legal_build=True, tag=100 + lane)
        for lane in range(16)
    )
    pool = _pool(*candidates)
    env = _env(len(candidates))
    state = _collector(pool, seed=11)
    config = _config(capacity=4)
    empty = BR.BuildReservoir(snapshot=None, eligible_seen=0)

    one_shot = BR.update_from_state(
        empty,
        state,
        pool,
        env,
        config,
        seed=0xC0FFEE,
        update_step=17,
    )
    repeated = BR.update_from_state(
        empty,
        state,
        pool,
        env,
        config,
        seed=0xC0FFEE,
        update_step=17,
    )

    first = R.select_collector_lanes(state, np.arange(7))
    second = R.select_collector_lanes(state, np.arange(7, 16))
    split = BR.update_from_state(
        empty,
        first,
        pool,
        env,
        config,
        seed=0xC0FFEE,
        update_step=17,
    )
    split = BR.update_from_state(
        split,
        second,
        pool,
        env,
        config,
        seed=0xC0FFEE,
        update_step=17,
    )

    assert one_shot.size == repeated.size == split.size == config.capacity
    assert one_shot.eligible_seen == repeated.eligible_seen == split.eligible_seen == 16
    _assert_trees_equal(one_shot.snapshot.state, repeated.snapshot.state)
    _assert_trees_equal(one_shot.snapshot.state, split.snapshot.state)
    BR.validate_reservoir(one_shot, config, pool, env)


def test_mixture_injects_exact_context_only_for_shortfall_and_then_decays():
    ineligible = tuple(
        _state(legal_build=False, tag=lane) for lane in range(10)
    )
    eligible = tuple(
        _state(legal_build=True, tag=200 + lane) for lane in range(4)
    )
    pool = _pool(*(ineligible + eligible))
    env = _env(len(ineligible) + len(eligible))
    all_state = _collector(pool, seed=23)
    config = _config(capacity=4, target_lane_fraction=0.2)
    source_state = R.select_collector_lanes(all_state, np.arange(10, 14))
    reservoir = BR.update_from_state(
        BR.BuildReservoir(snapshot=None, eligible_seen=0),
        source_state,
        pool,
        env,
        config,
        seed=1234,
        update_step=4,
    )
    reservoir_state = R.resume(reservoir.snapshot, pool, env)

    none_natural = R.select_collector_lanes(all_state, np.arange(10))
    none_natural = none_natural._replace(
        build_tracker=none_natural.build_tracker._replace(
            occupied=none_natural.build_tracker.occupied.at[
                :, 0, 0
            ].set(True)
        )
    )
    one_natural = R.select_collector_lanes(
        all_state, np.asarray([10, *range(1, 10)])
    )
    two_natural = R.select_collector_lanes(
        all_state, np.asarray([10, 11, *range(2, 10)])
    )

    mixed, after_none, metrics_none = BR.mix_into_state(
        reservoir,
        none_natural,
        pool,
        env,
        config,
        seed=5678,
        update_step=9,
    )
    mixed_again, _, metrics_again = BR.mix_into_state(
        reservoir,
        none_natural,
        pool,
        env,
        config,
        seed=5678,
        update_step=9,
    )
    _, after_one, metrics_one = BR.mix_into_state(
        reservoir,
        one_natural,
        pool,
        env,
        config,
        seed=5678,
        update_step=9,
    )
    untouched, after_two, metrics_two = BR.mix_into_state(
        reservoir,
        two_natural,
        pool,
        env,
        config,
        seed=5678,
        update_step=9,
    )
    _, accumulated, metrics_accumulated = BR.mix_into_state(
        after_none,
        none_natural,
        pool,
        env,
        config,
        seed=5678,
        update_step=10,
    )

    assert [
        metrics_none["natural_eligible_lanes"],
        metrics_one["natural_eligible_lanes"],
        metrics_two["natural_eligible_lanes"],
    ] == [0, 1, 2]
    assert [
        metrics_none["injected_lanes"],
        metrics_one["injected_lanes"],
        metrics_two["injected_lanes"],
    ] == [2, 1, 0]
    assert [
        metrics_none["post_mix_eligible_lanes"],
        metrics_one["post_mix_eligible_lanes"],
        metrics_two["post_mix_eligible_lanes"],
    ] == [2, 2, 2]
    assert after_none.injected_lanes == 2
    assert after_one.injected_lanes == 1
    assert after_two.injected_lanes == 0
    assert metrics_none["discarded_attributions"] == 2
    assert metrics_none["cumulative_discarded_attributions"] == 2
    assert after_none.discarded_attributions == 2
    assert metrics_one["discarded_attributions"] == 0
    assert metrics_two["discarded_attributions"] == 0
    assert metrics_accumulated["discarded_attributions"] == 2
    assert (
        metrics_accumulated["cumulative_discarded_attributions"] == 4
    )
    assert accumulated.discarded_attributions == 4
    _assert_trees_equal(mixed, mixed_again)
    assert metrics_none == metrics_again
    _assert_trees_equal(untouched, two_natural)

    # Exactly two target lanes changed, each to one complete, distinct source
    # continuation. Every untargeted lane remains bit-exact over every leaf,
    # including both observations, both memories, RNG, D4, and trackers.
    changed = [
        lane
        for lane in range(10)
        if not _lanes_equal(mixed, lane, none_natural, lane)
    ]
    assert len(changed) == 2
    matched_sources = []
    for lane in range(10):
        if lane not in changed:
            assert _lanes_equal(mixed, lane, none_natural, lane)
            continue
        matches = [
            source_lane
            for source_lane in range(reservoir.size)
            if _lanes_equal(mixed, lane, reservoir_state, source_lane)
        ]
        assert len(matches) == 1
        matched_sources.extend(matches)
    assert len(set(matched_sources)) == 2


def test_reservoir_snapshot_persistence_preserves_exact_continuation(tmp_path):
    states = tuple(
        _state(legal_build=True, tag=300 + lane) for lane in range(3)
    )
    pool = _pool(*states)
    env = _env(len(states))
    state = _collector(pool, seed=31)
    config = _config(capacity=3)
    reservoir = BR.update_from_state(
        BR.BuildReservoir(snapshot=None, eligible_seen=0),
        state,
        pool,
        env,
        config,
        seed=43,
        update_step=5,
    )

    path = tmp_path / "build-reservoir.snapshot"
    CP.save_snapshot(path, reservoir.snapshot)
    loaded = BR.BuildReservoir(
        snapshot=CP.load_snapshot(path),
        eligible_seen=reservoir.eligible_seen,
        injected_lanes=reservoir.injected_lanes,
    )

    BR.validate_reservoir(loaded, config, pool, env)
    assert loaded.size == reservoir.size
    assert loaded.eligible_seen == reservoir.eligible_seen
    assert loaded.injected_lanes == reservoir.injected_lanes
    _assert_trees_equal(
        R.resume(loaded.snapshot, pool, env),
        R.resume(reservoir.snapshot, pool, env),
    )
