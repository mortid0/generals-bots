"""Stage 10 hard-state mining and exact continuation acceptance tests."""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import jax.random as jrandom
import numpy as np
import pytest

from generals.core import game
from generals.core.env import GeneralsEnv
from training import collector as R
from training import critic as C
from training import features as F
from training import hard_state_reservoir as H
from training import policy as P


PASS = jnp.array([P.ENGINE_KIND_PASS, 0, 0, 0, 0], dtype=jnp.int32)
FINISH_RIGHT = jnp.array(
    [P.ENGINE_KIND_MOVE, 0, 1, 3, 0], dtype=jnp.int32
)


def _tagged_state(tag: int):
    """P0 has a tagged source immediately left of P1's general."""
    grid = jnp.zeros((4, 4), dtype=jnp.int32)
    grid = grid.at[0, 0].set(1).at[0, 2].set(2)
    state = game.create_initial_state(grid)
    return state._replace(
        armies=state.armies.at[0, 1].set(jnp.int32(4 + tag)),
        ownership=state.ownership.at[0, 0, 1].set(True),
        ownership_neutral=state.ownership_neutral.at[0, 1].set(False),
    )


def _pool(*states):
    return jax.tree.map(lambda *values: jnp.stack(values), *states)


def _env(pool_size: int, *, truncation: int = 200):
    return GeneralsEnv(
        grid_dims=(4, 4),
        pool_size=pool_size,
        truncation=truncation,
        build_castles=True,
        deathtouch_turn=None,
    )


def _collector(pool, *, seed: int = 0):
    batch_size = int(pool.armies.shape[0])
    return R.initialize_from_pool(
        pool,
        jrandom.PRNGKey(seed),
        num_envs=batch_size,
        symmetries=jnp.zeros((batch_size,), dtype=jnp.int32),
    )


def _zero_critic(_params, _inputs):
    zero = jnp.float32(0.0)
    return C.CriticOutputs(full_value=zero, opening_value=zero)


def _finish_policy(_params, inputs, _key):
    seat = inputs.scalars[F.SCALARS.index("seat")]
    return jnp.where(seat == 0, FINISH_RIGHT, PASS), jnp.float32(0.0)


def _pass_policy(_params, _inputs, _key):
    return PASS, jnp.float32(0.0)


def _collect(env, state, pool, policy):
    return R.collect_reference(
        env,
        1,
        None,
        None,
        state,
        pool,
        policy_apply=policy,
        critic_apply=_zero_critic,
    )


def _assert_trees_equal(actual, expected):
    assert jax.tree.structure(actual) == jax.tree.structure(expected)
    for actual_leaf, expected_leaf in zip(
        jax.tree.leaves(actual), jax.tree.leaves(expected)
    ):
        if jax.dtypes.issubdtype(actual_leaf.dtype, jax.dtypes.prng_key):
            actual_leaf = jax.random.key_data(actual_leaf)
            expected_leaf = jax.random.key_data(expected_leaf)
        np.testing.assert_array_equal(actual_leaf, expected_leaf)


def _lanes_equal(left, left_lane, right, right_lane):
    for left_leaf, right_leaf in zip(
        jax.tree.leaves(left), jax.tree.leaves(right)
    ):
        if jax.dtypes.issubdtype(left_leaf.dtype, jax.dtypes.prng_key):
            left_leaf = jax.random.key_data(left_leaf)
            right_leaf = jax.random.key_data(right_leaf)
        if not np.array_equal(
            np.asarray(jax.device_get(left_leaf))[left_lane],
            np.asarray(jax.device_get(right_leaf))[right_lane],
        ):
            return False
    return True


def _select_chunk_lanes(chunk: R.RolloutChunk, lanes):
    lanes = np.asarray(lanes, dtype=np.int64)
    return R.RolloutChunk(
        final_state=R.select_collector_lanes(chunk.final_state, lanes),
        steps=jax.tree.map(lambda value: value[:, lanes], chunk.steps),
        final_values=jax.tree.map(
            lambda value: value[lanes], chunk.final_values
        ),
    )


@dataclass(frozen=True)
class _Context:
    pool: game.GameState
    env: GeneralsEnv
    start: R.CollectorState
    finish: R.RolloutChunk
    ongoing: R.RolloutChunk
    config: H.HardStateConfig
    opponent_ids: tuple[str, ...]
    learner_seats: tuple[int, ...]
    hard: H.HardSeedReservoir
    failure: H.FailureContinuationReservoir


@pytest.fixture(scope="module")
def context():
    states = tuple(_tagged_state(tag) for tag in range(10))
    pool = _pool(*states)
    env = _env(len(states))
    start = _collector(pool, seed=17)
    finish = _collect(env, start, pool, _finish_policy)
    ongoing = _collect(env, start, pool, _pass_policy)
    jax.block_until_ready((finish, ongoing))

    config = H.HardStateConfig(
        hard_seed_capacity=10,
        failure_capacity=10,
        hard_seed_target_lane_fraction=0.20,
        failure_target_lane_fraction=0.20,
        failure_min_turn=0,
        failure_score_threshold=0.0,
    )
    opponent_ids = tuple(f"source-{lane}" for lane in range(10))
    learner_seats = (1,) * 10
    hard = H.mine_hard_seeds(
        H.HardSeedReservoir(snapshot=None, eligible_seen=0),
        start,
        finish,
        pool,
        env,
        config,
        opponent_ids=opponent_ids,
        learner_seats=learner_seats,
        seed=20260804,
        update_step=3,
    )
    failure = H.mine_failure_continuations(
        H.FailureContinuationReservoir(snapshot=None, eligible_seen=0),
        ongoing,
        pool,
        env,
        config,
        opponent_ids=opponent_ids,
        learner_seats=learner_seats,
        seed=20260804,
        update_step=3,
    )
    return _Context(
        pool=pool,
        env=env,
        start=start,
        finish=finish,
        ongoing=ongoing,
        config=config,
        opponent_ids=opponent_ids,
        learner_seats=learner_seats,
        hard=hard,
        failure=failure,
    )


def test_config_and_metadata_schemas_are_strict_and_round_trip():
    default = H.HardStateConfig()
    assert default == H.HardStateConfig(
        hard_seed_capacity=4096,
        failure_capacity=4096,
        hard_seed_target_lane_fraction=0.05,
        failure_target_lane_fraction=0.10,
        failure_min_turn=100,
        failure_score_threshold=-0.15,
    )
    assert H.HardStateConfig.from_dict(default.to_dict()) == default
    metadata = H.config_metadata(default)
    assert H.config_from_metadata(metadata) == default

    bad_configs = (
        {"hard_seed_capacity": 0},
        {"failure_capacity": -1},
        {"failure_min_turn": -1},
        {"hard_seed_target_lane_fraction": 0.0},
        {"failure_target_lane_fraction": float("nan")},
        {
            "hard_seed_target_lane_fraction": 0.6,
            "failure_target_lane_fraction": 0.5,
        },
        {"failure_score_threshold": 0.1},
    )
    for replacements in bad_configs:
        with pytest.raises((TypeError, ValueError)):
            H.HardStateConfig(**replacements)

    with pytest.raises(ValueError, match="fields mismatch"):
        H.HardStateConfig.from_dict({})
    with pytest.raises(ValueError, match="fields mismatch"):
        H.config_from_metadata({**metadata, "extra": 1})
    with pytest.raises(ValueError, match="version mismatch"):
        H.config_from_metadata({**metadata, "version": 999})

    empty_hard = H.HardSeedReservoir(None, 0)
    empty_failure = H.FailureContinuationReservoir(None, 0)
    combined = H.reservoirs_metadata(empty_hard, empty_failure)
    loaded_hard, loaded_failure = H.reservoirs_from_metadata(
        combined,
        hard_seed_snapshot=None,
        failure_snapshot=None,
    )
    assert loaded_hard == empty_hard
    assert loaded_failure == empty_failure

    hard_descriptor = empty_hard.to_metadata()
    with pytest.raises(ValueError, match="stream mismatch"):
        H.FailureContinuationReservoir.from_metadata(
            None, hard_descriptor
        )
    with pytest.raises(ValueError, match="fields mismatch"):
        H.HardSeedReservoir.from_metadata(
            None, {**hard_descriptor, "extra": 1}
        )


def test_genuine_rollouts_mine_exact_loss_start_and_low_score_tail(context):
    np.testing.assert_array_equal(context.finish.steps.terminated, True)
    np.testing.assert_array_equal(context.finish.steps.winners, 0)
    np.testing.assert_array_equal(context.finish.steps.reset, True)
    np.testing.assert_array_equal(context.ongoing.steps.terminated, False)
    np.testing.assert_array_equal(context.ongoing.steps.reset, False)

    np.testing.assert_array_equal(
        H.hard_seed_loss_mask(
            context.start, context.finish, context.learner_seats
        ),
        True,
    )
    scores = H.privileged_failure_scores(
        context.ongoing.final_state, context.learner_seats
    )
    assert np.all(np.asarray(scores) < 0.0)
    np.testing.assert_array_equal(
        H.failure_eligibility_by_lane(
            context.ongoing.final_state,
            context.learner_seats,
            context.config,
            just_reset=context.ongoing.steps.reset[-1],
        ),
        True,
    )

    hard_state = R.resume(context.hard.snapshot, context.pool, context.env)
    failure_state = R.resume(
        context.failure.snapshot, context.pool, context.env
    )
    _assert_trees_equal(hard_state, context.start)
    _assert_trees_equal(failure_state, context.ongoing.final_state)
    assert context.hard.source_opponent_ids == context.opponent_ids
    assert context.failure.source_opponent_ids == context.opponent_ids
    assert context.hard.source_learner_seats == context.learner_seats
    assert context.failure.source_learner_seats == context.learner_seats

    H.validate_reservoirs(
        context.hard,
        context.failure,
        context.config,
        context.pool,
        context.env,
        known_opponent_ids=context.opponent_ids,
    )
    hard_round_trip = H.HardSeedReservoir.from_metadata(
        context.hard.snapshot, context.hard.to_metadata()
    )
    failure_round_trip = H.FailureContinuationReservoir.from_metadata(
        context.failure.snapshot, context.failure.to_metadata()
    )
    assert hard_round_trip.to_metadata() == context.hard.to_metadata()
    assert failure_round_trip.to_metadata() == context.failure.to_metadata()
    _assert_trees_equal(hard_round_trip.snapshot, context.hard.snapshot)
    _assert_trees_equal(failure_round_trip.snapshot, context.failure.snapshot)


def test_failure_validation_rejects_auto_reset_boundary(context):
    np.testing.assert_array_equal(context.finish.steps.reset[-1], True)
    np.testing.assert_array_equal(context.finish.final_state.episode_steps, 0)
    reset_failure = H.FailureContinuationReservoir(
        snapshot=R.snapshot(
            context.finish.final_state,
            context.pool,
            context.env,
        ),
        eligible_seen=len(context.opponent_ids),
        source_opponent_ids=context.opponent_ids,
        source_learner_seats=context.learner_seats,
    )
    with pytest.raises(ValueError, match="every stored failure continuation"):
        H.validate_failure_reservoir(
            reset_failure,
            context.config,
            context.pool,
            context.env,
            known_opponent_ids=context.opponent_ids,
        )


def test_hard_seed_rejects_mismatched_pre_action_curriculum_fields(context):
    mismatched = context.start._replace(
        opening_episode=~context.start.opening_episode
    )
    with pytest.raises(ValueError, match="first opening_episode"):
        H.hard_seed_loss_mask(
            mismatched,
            context.finish,
            context.learner_seats,
        )

    mismatched_observations = context.start._replace(
        observations=context.start.observations._replace(
            turn=context.start.observations.turn.at[0, 0].add(jnp.int32(1))
        )
    )
    with pytest.raises(ValueError, match="first observations"):
        H.hard_seed_loss_mask(
            mismatched_observations,
            context.finish,
            context.learner_seats,
        )


def test_rollout_start_check_transfers_only_compact_mismatch_flags(
    context, monkeypatch
):
    expected_flags = (
        len(jax.tree.leaves(context.start.game_state))
        + len(jax.tree.leaves(context.start.observations))
        + len(jax.tree.leaves(context.start.observed_memories))
        + 6
    )
    # Compile before observing transfers so this test pins the steady-state
    # boundary rather than JAX's one-time executable setup.
    jax.block_until_ready(
        H._rollout_start_mismatch_flags(context.start, context.finish.steps)
    )
    original_device_get = jax.device_get
    transferred_shapes = []

    def tracked_device_get(value):
        transferred_shapes.append(tuple(value.shape))
        return original_device_get(value)

    monkeypatch.setattr(H.jax, "device_get", tracked_device_get)
    H._assert_rollout_start(context.start, context.finish)
    assert transferred_shapes.count((expected_flags,)) == 1
    assert set(transferred_shapes) <= {
        (len(context.opponent_ids),),
        (expected_flags,),
    }


def test_prepared_update_reuses_validation_and_direct_state_replay(
    context, monkeypatch
):
    original_validate = H._validated_reservoir_state
    validated_streams = []

    def counted_validate(reservoir, *args, **kwargs):
        validated_streams.append(type(reservoir))
        return original_validate(reservoir, *args, **kwargs)

    monkeypatch.setattr(H, "_validated_reservoir_state", counted_validate)
    prepared = H.prepare_hard_state_update(
        context.hard,
        context.failure,
        context.config,
        context.pool,
        context.env,
    )
    assert validated_streams == [
        H.HardSeedReservoir,
        H.FailureContinuationReservoir,
    ]

    def forbidden_snapshot_round_trip(*_args, **_kwargs):
        raise AssertionError("prepared replay used a snapshot round-trip")

    monkeypatch.setattr(R, "snapshot_lanes", forbidden_snapshot_round_trip)
    monkeypatch.setattr(R, "inject_snapshot_lanes", forbidden_snapshot_round_trip)
    (
        _mixed,
        _ids,
        _seats,
        mixed_hard,
        mixed_failure,
        _metrics,
    ) = H.mix_into_state(
        context.hard,
        context.failure,
        context.start,
        context.pool,
        context.env,
        context.config,
        opponent_ids=context.opponent_ids,
        learner_seats=context.learner_seats,
        seed=5,
        update_step=6,
        prepared=prepared,
    )
    mined_hard, mined_failure, _ = H.mine_from_rollout(
        mixed_hard,
        mixed_failure,
        context.start,
        context.finish,
        context.pool,
        context.env,
        context.config,
        opponent_ids=context.opponent_ids,
        learner_seats=context.learner_seats,
        seed=5,
        update_step=6,
        prepared=prepared,
    )
    assert validated_streams == [
        H.HardSeedReservoir,
        H.FailureContinuationReservoir,
    ]
    assert mined_hard.eligible_seen == context.hard.eligible_seen + 10
    assert mined_failure is mixed_failure
    assert mined_hard.snapshot is not context.hard.snapshot
    assert mined_hard.snapshot.pool_sha256 == context.hard.snapshot.pool_sha256
    assert (
        mined_hard.snapshot.environment_signature
        == context.hard.snapshot.environment_signature
    )

    stale_hard = dataclasses.replace(
        mixed_hard, eligible_seen=mixed_hard.eligible_seen + 1
    )
    with pytest.raises(ValueError, match="hard-seed stream is stale"):
        H.mix_into_state(
            stale_hard,
            mixed_failure,
            context.start,
            context.pool,
            context.env,
            context.config,
            opponent_ids=context.opponent_ids,
            learner_seats=context.learner_seats,
            seed=5,
            update_step=6,
            prepared=prepared,
        )

    unvalidated = dataclasses.replace(prepared, _validation_token=object())
    with pytest.raises(ValueError, match="context was not validated"):
        H.mix_into_state(
            context.hard,
            context.failure,
            context.start,
            context.pool,
            context.env,
            context.config,
            opponent_ids=context.opponent_ids,
            learner_seats=context.learner_seats,
            seed=5,
            update_step=6,
            prepared=unvalidated,
        )


def test_algorithm_r_materializes_only_final_accepted_candidates(
    context, monkeypatch
):
    config = dataclasses.replace(
        context.config,
        hard_seed_capacity=3,
        failure_capacity=3,
    )
    snapshotted_sizes = []
    original_snapshot = R.snapshot

    def tracked_snapshot(state, pool, env):
        snapshotted_sizes.append(R._validate_collector_state(state))
        return original_snapshot(state, pool, env)

    monkeypatch.setattr(R, "snapshot", tracked_snapshot)

    def forbidden_full_resnapshot(*_args, **_kwargs):
        raise AssertionError("Algorithm R resnapshotted a combined reservoir")

    monkeypatch.setattr(R, "snapshot_lanes", forbidden_full_resnapshot)
    mined = H.mine_hard_seeds(
        H.HardSeedReservoir(None, 0),
        context.start,
        context.finish,
        context.pool,
        context.env,
        config,
        opponent_ids=context.opponent_ids,
        learner_seats=context.learner_seats,
        seed=0,
        update_step=9,
    )
    assert mined.size == 3
    assert snapshotted_sizes == [3]

    snapshotted_sizes.clear()
    replaced = H.mine_hard_seeds(
        mined,
        context.start,
        context.finish,
        context.pool,
        context.env,
        config,
        opponent_ids=context.opponent_ids,
        learner_seats=context.learner_seats,
        seed=1,
        update_step=10,
    )
    assert replaced.eligible_seen == mined.eligible_seen + 10
    assert snapshotted_sizes == []
    assert replaced.snapshot.pool_sha256 == mined.snapshot.pool_sha256


def test_algorithm_r_is_deterministic_chunking_invariant_and_domain_separated(
    context,
):
    config = dataclasses.replace(
        context.config,
        hard_seed_capacity=3,
        failure_capacity=3,
    )
    empty = H.HardSeedReservoir(None, 0)
    one_shot = H.mine_hard_seeds(
        empty,
        context.start,
        context.finish,
        context.pool,
        context.env,
        config,
        opponent_ids=context.opponent_ids,
        learner_seats=context.learner_seats,
        seed=0,
        update_step=9,
    )
    repeated = H.mine_hard_seeds(
        empty,
        context.start,
        context.finish,
        context.pool,
        context.env,
        config,
        opponent_ids=context.opponent_ids,
        learner_seats=context.learner_seats,
        seed=0,
        update_step=9,
    )

    first_lanes = np.arange(4)
    second_lanes = np.arange(4, 10)
    split = H.mine_hard_seeds(
        empty,
        R.select_collector_lanes(context.start, first_lanes),
        _select_chunk_lanes(context.finish, first_lanes),
        context.pool,
        context.env,
        config,
        opponent_ids=context.opponent_ids[:4],
        learner_seats=context.learner_seats[:4],
        seed=0,
        update_step=9,
    )
    split = H.mine_hard_seeds(
        split,
        R.select_collector_lanes(context.start, second_lanes),
        _select_chunk_lanes(context.finish, second_lanes),
        context.pool,
        context.env,
        config,
        opponent_ids=context.opponent_ids[4:],
        learner_seats=context.learner_seats[4:],
        seed=0,
        update_step=9,
    )

    assert one_shot.size == repeated.size == split.size == 3
    assert one_shot.eligible_seen == repeated.eligible_seen == split.eligible_seen == 10
    assert one_shot.source_opponent_ids == repeated.source_opponent_ids
    assert one_shot.source_opponent_ids == split.source_opponent_ids
    assert one_shot.source_learner_seats == split.source_learner_seats
    _assert_trees_equal(one_shot.snapshot, repeated.snapshot)
    _assert_trees_equal(one_shot.snapshot, split.snapshot)

    failure = H.mine_failure_continuations(
        H.FailureContinuationReservoir(None, 0),
        context.ongoing,
        context.pool,
        context.env,
        config,
        opponent_ids=context.opponent_ids,
        learner_seats=context.learner_seats,
        seed=0,
        update_step=9,
    )
    # The same candidate ordinal stream is intentionally sampled in distinct
    # domains, so adding one source cannot perturb or clone the other.
    assert one_shot.source_opponent_ids == (
        "source-3",
        "source-7",
        "source-2",
    )
    assert failure.source_opponent_ids == (
        "source-0",
        "source-3",
        "source-9",
    )
    domains = {
        H._HARD_ALGORITHM_R_DOMAIN,
        H._FAILURE_ALGORITHM_R_DOMAIN,
        H._FAILURE_MIX_SOURCE_DOMAIN,
        H._FAILURE_MIX_TARGET_DOMAIN,
        H._HARD_MIX_SOURCE_DOMAIN,
        H._HARD_MIX_TARGET_DOMAIN,
    }
    assert len(domains) == 6


def test_failure_then_hard_mix_is_disjoint_exact_and_rebinds_targets(context):
    target = _collector(context.pool, seed=91)
    protected = np.zeros((10,), dtype=bool)
    protected[:2] = True
    target_ids = tuple(f"target-{lane}" for lane in range(10))
    target_seats = np.zeros((10,), dtype=np.int8)
    seed = 31415
    update_step = 8

    available = np.flatnonzero(~protected)
    failure_target_order = H._sample_without_replacement(
        len(available),
        2,
        seed=seed,
        update_step=update_step,
        domain=H._FAILURE_MIX_TARGET_DOMAIN,
    )
    failure_targets = available[failure_target_order]
    after_failure_protected = protected.copy()
    after_failure_protected[failure_targets] = True
    hard_available = np.flatnonzero(~after_failure_protected)
    hard_target_order = H._sample_without_replacement(
        len(hard_available),
        2,
        seed=seed,
        update_step=update_step,
        domain=H._HARD_MIX_TARGET_DOMAIN,
    )
    hard_targets = hard_available[hard_target_order]
    failure_sources = H._sample_without_replacement(
        context.failure.size,
        2,
        seed=seed,
        update_step=update_step,
        domain=H._FAILURE_MIX_SOURCE_DOMAIN,
    )
    hard_sources = H._sample_without_replacement(
        context.hard.size,
        2,
        seed=seed,
        update_step=update_step,
        domain=H._HARD_MIX_SOURCE_DOMAIN,
    )

    (
        mixed,
        rebound_ids,
        rebound_seats,
        updated_hard,
        updated_failure,
        metrics,
    ) = H.mix_into_state(
        context.hard,
        context.failure,
        target,
        context.pool,
        context.env,
        context.config,
        opponent_ids=target_ids,
        learner_seats=target_seats,
        seed=seed,
        update_step=update_step,
        protected_lanes=protected,
    )

    assert rebound_ids == target_ids
    np.testing.assert_array_equal(rebound_seats, target_seats)
    assert set(failure_targets).isdisjoint(hard_targets)
    assert set(np.flatnonzero(protected)).isdisjoint(failure_targets)
    assert set(np.flatnonzero(protected)).isdisjoint(hard_targets)
    expected_changed = set(failure_targets) | set(hard_targets)
    actual_changed = {
        lane
        for lane in range(10)
        if not _lanes_equal(mixed, lane, target, lane)
    }
    assert actual_changed == expected_changed

    failure_state = R.resume(
        context.failure.snapshot, context.pool, context.env
    )
    hard_state = R.resume(context.hard.snapshot, context.pool, context.env)
    for target_lane, source_lane in zip(
        failure_targets.tolist(), failure_sources.tolist()
    ):
        assert _lanes_equal(
            mixed, target_lane, failure_state, source_lane
        )
    for target_lane, source_lane in zip(
        hard_targets.tolist(), hard_sources.tolist()
    ):
        assert _lanes_equal(mixed, target_lane, hard_state, source_lane)
    for lane in set(range(10)) - expected_changed:
        assert _lanes_equal(mixed, lane, target, lane)

    assert metrics["failure_injected_lanes"] == 2
    assert metrics["hard_seed_injected_lanes"] == 2
    assert metrics["total_injected_lanes"] == 4
    assert metrics["protected_lanes"] == 2
    assert metrics["post_mix_protected_lanes"] == 6
    assert metrics["total_source_opponent_mismatches"] == 4
    assert metrics["total_source_learner_seat_mismatches"] == 4
    assert updated_failure.injected_lanes == 2
    assert updated_hard.injected_lanes == 2
    assert updated_failure.source_opponent_mismatches == 2
    assert updated_hard.source_opponent_mismatches == 2
    # Replaying does not mutate the retained source provenance.
    assert updated_failure.source_opponent_ids == context.opponent_ids
    assert updated_hard.source_opponent_ids == context.opponent_ids
    assert updated_failure.source_learner_seats == context.learner_seats
    assert updated_hard.source_learner_seats == context.learner_seats


def test_terminal_and_truncation_resets_never_become_failure_snapshots(context):
    terminal = H.mine_failure_continuations(
        H.FailureContinuationReservoir(None, 0),
        context.finish,
        context.pool,
        context.env,
        context.config,
        opponent_ids=context.opponent_ids,
        learner_seats=context.learner_seats,
        seed=11,
        update_step=0,
    )
    assert terminal == H.FailureContinuationReservoir(None, 0)

    truncating_env = _env(10, truncation=1)
    truncating_start = _collector(context.pool, seed=23)
    truncated_chunk = _collect(
        truncating_env,
        truncating_start,
        context.pool,
        _pass_policy,
    )
    np.testing.assert_array_equal(truncated_chunk.steps.truncated, True)
    np.testing.assert_array_equal(truncated_chunk.steps.reset, True)
    truncated = H.mine_failure_continuations(
        H.FailureContinuationReservoir(None, 0),
        truncated_chunk,
        context.pool,
        truncating_env,
        context.config,
        opponent_ids=context.opponent_ids,
        learner_seats=context.learner_seats,
        seed=12,
        update_step=0,
    )
    assert truncated == H.FailureContinuationReservoir(None, 0)


def test_malformed_assignments_bindings_provenance_and_counters_fail_closed(
    context,
):
    with pytest.raises(ValueError, match="length 10"):
        H.validate_population_assignments(
            context.opponent_ids[:-1], context.learner_seats, 10
        )
    with pytest.raises(ValueError, match="nonempty"):
        H.validate_population_assignments(
            ("", *context.opponent_ids[1:]), context.learner_seats, 10
        )
    with pytest.raises(ValueError, match="-1, 0, or 1"):
        H.validate_population_assignments(
            context.opponent_ids, (2, *context.learner_seats[1:]), 10
        )
    with pytest.raises(TypeError, match="integer"):
        H.validate_population_assignments(
            context.opponent_ids, np.zeros((10,), dtype=np.float32), 10
        )

    with pytest.raises(ValueError, match="zero counters"):
        H.HardSeedReservoir(None, 1)
    with pytest.raises(ValueError, match="uint64"):
        H.HardSeedReservoir(None, -1)
    with pytest.raises(ValueError, match="uint64"):
        H.FailureContinuationReservoir(
            None,
            0,
            source_opponent_mismatches=1 << 64,
        )
    with pytest.raises(ValueError, match="one entry per snapshot lane"):
        dataclasses.replace(
            context.hard,
            source_opponent_ids=context.hard.source_opponent_ids[:-1],
        )
    with pytest.raises(ValueError, match="unknown opponents"):
        H.validate_hard_seed_reservoir(
            context.hard,
            context.config,
            context.pool,
            context.env,
            known_opponent_ids=("someone-else",),
        )
    with pytest.raises(TypeError, match="HardSeedReservoir"):
        H.validate_hard_seed_reservoir(
            context.failure, context.config, context.pool, context.env
        )

    changed_pool = context.pool._replace(
        armies=context.pool.armies.at[0, 0, 0].add(jnp.int32(1))
    )
    with pytest.raises(ValueError, match="reset-pool contents mismatch"):
        H.validate_hard_seed_reservoir(
            context.hard,
            context.config,
            changed_pool,
            context.env,
        )
    with pytest.raises(ValueError, match="reset-pool contents mismatch"):
        H.mix_into_state(
            context.hard,
            context.failure,
            context.start,
            changed_pool,
            context.env,
            context.config,
            opponent_ids=context.opponent_ids,
            learner_seats=context.learner_seats,
            seed=1,
            update_step=1,
        )
    changed_env = _env(10, truncation=context.env.truncation + 1)
    with pytest.raises(ValueError, match="environment/rules mismatch"):
        H.validate_failure_reservoir(
            context.failure,
            context.config,
            context.pool,
            changed_env,
        )

    with pytest.raises(ValueError, match=r"shape \(10,\)"):
        H.mix_into_state(
            context.hard,
            context.failure,
            context.start,
            context.pool,
            context.env,
            context.config,
            opponent_ids=context.opponent_ids,
            learner_seats=context.learner_seats,
            seed=1,
            update_step=1,
            protected_lanes=np.zeros((9,), dtype=bool),
        )
    with pytest.raises(TypeError, match="dtype bool"):
        H.mix_into_state(
            context.hard,
            context.failure,
            context.start,
            context.pool,
            context.env,
            context.config,
            opponent_ids=context.opponent_ids,
            learner_seats=context.learner_seats,
            seed=1,
            update_step=1,
            protected_lanes=np.zeros((10,), dtype=np.int32),
        )
