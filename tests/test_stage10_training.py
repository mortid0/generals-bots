"""Stage 10 population-training orchestration and CLI acceptance tests."""
from __future__ import annotations

import dataclasses
import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from generals.core import game
from generals.core.env import GeneralsEnv
from scripts import stage10_train as CLI
from training import build_reservoir as BR
from training import checkpoint as K
from training import collector as R
from training import critic as C
from training import curriculum as CU
from training import deathtouch_reservoir as DR
from training import hard_state_reservoir as HS
from training import learner as L
from training import network as N
from training import opponent_population as OP
from training import population_collector as PC
from training import stage10_checkpoint as S10K
from training import stage10_training as ST


BATCH_SIZE = 20
SEED = 20260805


def _pool(batch_size: int = BATCH_SIZE):
    grid = jnp.zeros((4, 4), dtype=jnp.int32)
    grid = grid.at[0, 0].set(1).at[3, 3].set(2)
    state = game.create_initial_state(grid)
    return jax.tree.map(
        lambda value: jnp.repeat(value[None], batch_size, axis=0), state
    )


def _save_base(path: Path, base: K.CheckpointBundle) -> None:
    K.save_checkpoint(
        path,
        base.learner_state,
        base.collector_state,
        base.pool,
        base.env,
        base.config,
        base.run_provenance,
        base.curriculum_state,
        base.opponent_archive_metadata,
        build_reservoir=base.build_reservoir,
        deathtouch_reservoir=base.deathtouch_reservoir,
    )


def _counter_values(base: K.CheckpointBundle) -> tuple[int, int, int]:
    learner = base.learner_state
    return (
        int(np.asarray(jax.device_get(learner.update_step))),
        int(np.asarray(jax.device_get(learner.optimizer_state.step))),
        L.environment_steps_to_int(learner.environment_steps),
    )


@dataclass(frozen=True)
class Stage10TrainingCase:
    base: K.CheckpointBundle
    initial_session: S10K.Stage10CheckpointBundle
    replay_session: S10K.Stage10CheckpointBundle
    archive_root: Path
    archive_checkpoint: Path


@pytest.fixture(scope="module")
def stage10_case(tmp_path_factory) -> Stage10TrainingCase:
    directory = tmp_path_factory.mktemp("stage10-training")
    archive_root = directory / "archive"
    archive_root.mkdir()
    pool = _pool()
    env = GeneralsEnv(
        grid_dims=(4, 4),
        pool_size=BATCH_SIZE,
        truncation=120,
        build_castles=True,
        deathtouch_turn=2,
    )
    opening = CU.OpeningCurriculumConfig(
        opening_probability_initial=0.0,
        opening_probability_final=0.0,
        opening_heavy_environment_steps=0,
        transition_environment_steps=1,
        pbrs_scale_initial=0.1,
        pbrs_scale_final=0.1,
    )
    build_config = BR.BuildOpportunityConfig(
        capacity=32,
        target_lane_fraction=0.15,
        seed_min_size=1,
        seed_max_steps=1,
    )
    death_config = DR.DeathtouchCurriculumConfig(
        capacity=32,
        target_lane_fraction=0.15,
        window_start=1,
        window_end=3,
        seed_min_size=1,
        seed_chunk_steps=1,
    )
    curriculum_state = DR.default_stage9_curriculum_state(
        opening_config=opening,
        build_config=build_config,
        deathtouch_config=death_config,
    )
    actor_key, critic_key, learner_key, collector_key = jax.random.split(
        jax.random.PRNGKey(SEED), 4
    )
    learner_state = L.init_learner_state(
        N.init_actor(actor_key), C.init_critic(critic_key), learner_key
    )
    collector_state = R.initialize_from_pool(
        pool,
        collector_key,
        num_envs=BATCH_SIZE,
        symmetries=jnp.zeros((BATCH_SIZE,), dtype=jnp.int32),
        curriculum_config=opening,
        runtime=CU.runtime_for_environment_steps(opening, 0, 0.999),
        full_horizon=env.truncation,
    )
    config = L.PPOConfig(
        compute_dtype="float32",
        num_epochs=1,
        num_minibatches=1,
        rollout_length=1,
        learning_rate=1.0e-6,
        warmup_gradient_steps=0,
        decay_gradient_steps=0,
        end_learning_rate_fraction=1.0,
        value_clip_epsilon=None,
    )
    base = K.CheckpointBundle(
        learner_state=learner_state,
        collector_state=collector_state,
        pool=pool,
        env=env,
        config=config,
        run_provenance=K.RunProvenance(initial_seed=SEED),
        curriculum_state=curriculum_state,
        opponent_archive_metadata=[],
        build_reservoir=BR.BuildReservoir(None, 0),
        deathtouch_reservoir=DR.DeathtouchReservoir(None, 0),
    )

    archive_checkpoint = archive_root / "champion.checkpoint"
    _save_base(archive_checkpoint, base)
    entry = OP.archive_entry_from_checkpoint(
        archive_checkpoint,
        checkpoint_id="champion-0",
        protected=True,
        stored_path=archive_checkpoint.name,
    )
    manifest = OP.OpponentArchiveManifest(entries=(entry,))
    hard_config = HS.HardStateConfig(
        hard_seed_capacity=4,
        failure_capacity=4,
    )
    initial_session = ST.initialize_session(
        base,
        manifest,
        archive_root=archive_root,
        scripted_opponents=("expander", "random"),
        hard_config=hard_config,
        pfsp_replan_interval_updates=1,
    )

    snapshot = R.snapshot_lanes(
        base.collector_state, np.asarray([0], dtype=np.int64), pool, env
    )
    opponent_ids, learner_seats = ST.population_assignments(
        initial_session.group_plan
    )
    pairs = tuple(dict.fromkeys(zip(opponent_ids, learner_seats, strict=True)))
    hard_seed = None
    for opponent_id, learner_seat in pairs:
        candidate = HS.HardSeedReservoir(
            snapshot=snapshot,
            eligible_seen=1,
            source_opponent_ids=(opponent_id,),
            source_learner_seats=(int(learner_seat),),
        )
        *_, mix_metrics = HS.mix_into_state(
            candidate,
            initial_session.failure,
            base.collector_state,
            pool,
            env,
            hard_config,
            opponent_ids=opponent_ids,
            learner_seats=learner_seats,
            seed=SEED,
            update_step=0,
        )
        if (
            mix_metrics["total_source_opponent_mismatches"]
            or mix_metrics["total_source_learner_seat_mismatches"]
        ):
            hard_seed = candidate
            break
    assert hard_seed is not None
    replay_session = dataclasses.replace(
        initial_session, hard_seed=hard_seed
    )
    replay_session = S10K.bind_base_metadata(replay_session)
    ST.validate_session(replay_session)
    return Stage10TrainingCase(
        base=base,
        initial_session=initial_session,
        replay_session=replay_session,
        archive_root=archive_root,
        archive_checkpoint=archive_checkpoint,
    )


@pytest.fixture(scope="module")
def stage10_executables(stage10_case):
    return ST.build_executables(
        stage10_case.replay_session,
        archive_root=stage10_case.archive_root,
    )


@pytest.fixture(scope="module")
def expanded_archive_manifest(stage10_case):
    actor_params = jax.tree.map(
        lambda value: value + jnp.asarray(0.03125, dtype=value.dtype),
        stage10_case.base.learner_state.actor_params,
    )
    learner_state = stage10_case.base.learner_state._replace(
        actor_params=actor_params
    )
    challenger_base = dataclasses.replace(
        stage10_case.base,
        learner_state=learner_state,
    )
    checkpoint = stage10_case.archive_root / "champion-1.checkpoint"
    _save_base(checkpoint, challenger_base)
    challenger = OP.archive_entry_from_checkpoint(
        checkpoint,
        checkpoint_id="champion-1",
        protected=True,
        stored_path=checkpoint.name,
    )
    incumbent = stage10_case.initial_session.archive_manifest.entries[0]
    return OP.OpponentArchiveManifest(entries=(incumbent, challenger))


def test_archive_rebind_preserves_exact_training_state_and_replans_cold(
    stage10_case, expanded_archive_manifest, tmp_path
):
    session = dataclasses.replace(
        stage10_case.replay_session,
        matchup_stats=(OP.MatchupStats("champion-0", wins=4),),
        pending_matchup_stats=(OP.MatchupStats("champion-0", draws=3),),
        pfsp_replan_interval_updates=3,
        last_pfsp_replan_update=0,
    )
    session = S10K.bind_base_metadata(session)
    before_counters = _counter_values(session.base)

    rebound = ST.rebind_archive(
        session,
        expanded_archive_manifest,
        archive_root=stage10_case.archive_root,
    )

    assert rebound.archive_manifest == expanded_archive_manifest
    assert rebound.matchup_stats == session.matchup_stats
    assert rebound.pending_matchup_stats == session.pending_matchup_stats
    assert rebound.last_pfsp_replan_update == session.last_pfsp_replan_update
    assert (
        rebound.pfsp_replan_interval_updates
        == session.pfsp_replan_interval_updates
    )
    assert rebound.mixture_config is session.mixture_config
    assert rebound.hard_config is session.hard_config
    assert rebound.hard_seed is session.hard_seed
    assert rebound.failure is session.failure
    assert rebound.base.learner_state is session.base.learner_state
    assert rebound.base.collector_state is session.base.collector_state
    assert rebound.base.pool is session.base.pool
    assert rebound.base.build_reservoir is session.base.build_reservoir
    assert (
        rebound.base.deathtouch_reservoir
        is session.base.deathtouch_reservoir
    )
    assert _counter_values(rebound.base) == before_counters
    assert OP.pfsp_probabilities(
        rebound.archive_manifest.entries,
        rebound.matchup_stats,
    ) == (0.0, 1.0)
    assert rebound.group_plan.sha256 != session.group_plan.sha256
    assert "champion-1" in ST.population_assignments(rebound.group_plan)[0]
    assert rebound.base.opponent_archive_metadata == S10K.base_metadata(rebound)
    ST.validate_session(rebound, archive_root=stage10_case.archive_root)

    path = tmp_path / "rebound.stage10"
    S10K.save_checkpoint(path, rebound)
    loaded = S10K.load_checkpoint(
        path, archive_root=stage10_case.archive_root
    )
    assert loaded.archive_manifest == rebound.archive_manifest
    assert loaded.matchup_stats == rebound.matchup_stats
    assert loaded.pending_matchup_stats == rebound.pending_matchup_stats
    assert loaded.last_pfsp_replan_update == rebound.last_pfsp_replan_update
    assert _counter_values(loaded.base) == before_counters


def test_archive_rebind_is_a_strict_authenticated_expansion(
    stage10_case, expanded_archive_manifest
):
    session = stage10_case.replay_session
    incumbent, challenger = expanded_archive_manifest.entries

    with pytest.raises(ValueError, match="add at least one"):
        ST.rebind_archive(
            session,
            session.archive_manifest,
            archive_root=stage10_case.archive_root,
        )

    removed = OP.OpponentArchiveManifest(entries=(challenger,))
    with pytest.raises(ValueError, match="may not remove"):
        ST.rebind_archive(
            session,
            removed,
            archive_root=stage10_case.archive_root,
        )

    changed_incumbent = dataclasses.replace(
        incumbent, protected=not incumbent.protected
    )
    changed = OP.OpponentArchiveManifest(
        entries=(changed_incumbent, challenger)
    )
    with pytest.raises(ValueError, match="may not replace or mutate"):
        ST.rebind_archive(
            session,
            changed,
            archive_root=stage10_case.archive_root,
        )

    missing_challenger = dataclasses.replace(
        challenger, path="missing-champion.checkpoint"
    )
    missing = OP.OpponentArchiveManifest(
        entries=(incumbent, missing_challenger)
    )
    with pytest.raises(FileNotFoundError):
        ST.rebind_archive(
            session,
            missing,
            archive_root=stage10_case.archive_root,
        )
    ST.validate_session(session, archive_root=stage10_case.archive_root)


def test_archive_rebind_refreshes_actors_without_rebuilding_callables(
    stage10_case,
    stage10_executables,
    expanded_archive_manifest,
):
    rebound = ST.rebind_archive(
        stage10_case.replay_session,
        expanded_archive_manifest,
        archive_root=stage10_case.archive_root,
    )
    refreshed = ST.refresh_executables(
        rebound,
        stage10_executables,
        archive_root=stage10_case.archive_root,
    )

    assert refreshed.collect is stage10_executables.collect
    assert refreshed.update is stage10_executables.update
    assert refreshed.archived_params is not (
        stage10_executables.archived_params
    )
    assert set(refreshed.archived_params) == {"champion-0", "champion-1"}
    assert refreshed.archive_manifest_sha256 == OP.manifest_sha256(
        expanded_archive_manifest
    )
    assert refreshed.runtime_session_sha256 == ST.runtime_session_sha256(
        rebound
    )


def test_cli_rebind_publishes_exact_state_before_any_further_update(
    stage10_case, expanded_archive_manifest, tmp_path
):
    source = tmp_path / "source.stage10"
    output = tmp_path / "rebound.stage10"
    manifest_path = tmp_path / "expanded-archive.json"
    log_path = tmp_path / "rebind.jsonl"
    S10K.save_checkpoint(source, stage10_case.replay_session)
    OP.save_manifest(manifest_path, expanded_archive_manifest)
    source_sha256 = OP.file_sha256(source)
    before = _counter_values(stage10_case.replay_session.base)
    before_reservoirs = HS.reservoirs_metadata(
        stage10_case.replay_session.hard_seed,
        stage10_case.replay_session.failure,
    )

    assert CLI.main(
        [
            "--resume-from",
            str(source),
            "--checkpoint",
            str(output),
            "--archive-root",
            str(stage10_case.archive_root),
            "--rebind-archive-manifest",
            str(manifest_path),
            "--target-updates",
            "0",
            "--log-path",
            str(log_path),
        ]
    ) == 0

    assert OP.file_sha256(source) == source_sha256
    rebound = S10K.load_checkpoint(
        output, archive_root=stage10_case.archive_root
    )
    assert rebound.archive_manifest == expanded_archive_manifest
    assert _counter_values(rebound.base) == before
    assert rebound.matchup_stats == stage10_case.replay_session.matchup_stats
    assert (
        rebound.pending_matchup_stats
        == stage10_case.replay_session.pending_matchup_stats
    )
    assert rebound.last_pfsp_replan_update == (
        stage10_case.replay_session.last_pfsp_replan_update
    )
    assert HS.reservoirs_metadata(
        rebound.hard_seed, rebound.failure
    ) == before_reservoirs
    events = [json.loads(line) for line in log_path.read_text().splitlines()]
    checkpoints = [event for event in events if event["event"] == "checkpoint"]
    assert [event["reason"] for event in checkpoints] == ["archive_rebind"]
    assert [event["update_step"] for event in checkpoints] == [before[0]]


def test_stage9_dependency_plan_assignments_and_metadata_binding(stage10_case):
    stage8_base = dataclasses.replace(
        stage10_case.base,
        curriculum_state=BR.default_stage8_curriculum_state(),
        deathtouch_reservoir=None,
    )
    with pytest.raises(ValueError, match="Stage 9 curriculum"):
        ST.initialize_session(
            stage8_base,
            stage10_case.initial_session.archive_manifest,
            archive_root=stage10_case.archive_root,
        )
    future_base = dataclasses.replace(
        stage10_case.base,
        curriculum_state={
            **stage10_case.base.curriculum_state,
            "stage": 10,
        },
    )
    with pytest.raises(ValueError, match="Stage 9 curriculum"):
        ST.initialize_session(
            future_base,
            stage10_case.initial_session.archive_manifest,
            archive_root=stage10_case.archive_root,
        )
    missing_build = dataclasses.replace(
        stage10_case.base, build_reservoir=None
    )
    with pytest.raises(ValueError, match="Stage 8 build reservoir"):
        ST.initialize_session(
            missing_build,
            stage10_case.initial_session.archive_manifest,
            archive_root=stage10_case.archive_root,
        )

    repeated = ST.initialize_session(
        stage10_case.base,
        stage10_case.initial_session.archive_manifest,
        archive_root=stage10_case.archive_root,
        scripted_opponents=("random", "expander"),
        hard_config=stage10_case.initial_session.hard_config,
        pfsp_replan_interval_updates=1,
    )
    expected = stage10_case.initial_session
    assert repeated.group_plan.groups == expected.group_plan.groups
    assert repeated.group_plan.sha256 == expected.group_plan.sha256
    np.testing.assert_array_equal(
        repeated.group_plan.trainable_mask, expected.group_plan.trainable_mask
    )
    assert expected.group_plan.category_counts == {
        OP.KIND_LATEST: 13,
        OP.KIND_HISTORICAL: 5,
        OP.KIND_SCRIPTED: 2,
    }
    opponent_ids, learner_seats = ST.population_assignments(
        expected.group_plan
    )
    assert len(opponent_ids) == BATCH_SIZE
    assert np.all(learner_seats[:13] == -1)
    np.testing.assert_array_equal(
        learner_seats[13:],
        np.argmax(expected.group_plan.trainable_mask[13:], axis=1),
    )
    assert expected.base.opponent_archive_metadata == S10K.base_metadata(
        expected
    )

    stale = dataclasses.replace(
        expected,
        base=dataclasses.replace(
            expected.base, opponent_archive_metadata=[]
        ),
    )
    with pytest.raises(ValueError, match="metadata binding is stale"):
        ST.validate_session(stale)


def test_build_executables_requires_the_immutable_external_archive(
    stage10_case, stage10_executables, tmp_path
):
    assert set(stage10_executables.archived_params) == {"champion-0"}
    assert stage10_executables.group_plan_sha256 == (
        stage10_case.replay_session.group_plan.sha256
    )
    entry = stage10_case.replay_session.archive_manifest.entries[0]
    assert entry.checkpoint_sha256 == OP.file_sha256(
        stage10_case.archive_checkpoint
    )
    with pytest.raises(FileNotFoundError):
        ST.build_executables(
            stage10_case.replay_session,
            archive_root=tmp_path / "missing-archive",
        )


def test_training_archive_root_rejects_a_relative_symlink_escape(
    stage10_case, tmp_path
):
    archive_root = tmp_path / "archive"
    archive_root.mkdir()
    relative_path = "escaped.checkpoint"
    (archive_root / relative_path).symlink_to(stage10_case.archive_checkpoint)
    entry = dataclasses.replace(
        stage10_case.initial_session.archive_manifest.entries[0],
        path=relative_path,
    )
    manifest = OP.OpponentArchiveManifest((entry,))

    with pytest.raises(OP.ArchiveFormatError, match="escapes archive_root"):
        ST.initialize_session(
            stage10_case.base,
            manifest,
            archive_root=archive_root,
            hard_config=stage10_case.initial_session.hard_config,
        )

    escaped_session = dataclasses.replace(
        stage10_case.initial_session,
        archive_manifest=manifest,
    )
    escaped_session = S10K.bind_base_metadata(escaped_session)
    with pytest.raises(OP.ArchiveFormatError, match="escapes archive_root"):
        ST.validate_session(escaped_session, archive_root=archive_root)


def test_build_loads_archive_once_and_runtime_fingerprint_rejects_reuse(
    stage10_case, stage10_executables, monkeypatch
):
    calls = 0
    original = OP.validate_archive_root

    def counted(manifest, archive_root):
        nonlocal calls
        calls += 1
        return original(manifest, archive_root)

    monkeypatch.setattr(OP, "validate_archive_root", counted)
    rebuilt = ST.build_executables(
        stage10_case.replay_session,
        archive_root=stage10_case.archive_root,
    )
    assert calls == 1
    expected = ST.runtime_session_sha256(stage10_case.replay_session)
    assert rebuilt.runtime_session_sha256 == expected
    assert stage10_executables.runtime_session_sha256 == expected

    changed_config = dataclasses.replace(
        stage10_case.replay_session.base.config,
        learning_rate=stage10_case.replay_session.base.config.learning_rate * 0.5,
    )
    changed_base = dataclasses.replace(
        stage10_case.replay_session.base,
        config=changed_config,
    )
    changed_session = dataclasses.replace(
        stage10_case.replay_session,
        base=changed_base,
    )
    assert ST.runtime_session_sha256(changed_session) != expected
    assert ST.callable_contract_sha256(changed_session) != (
        stage10_executables.callable_contract_sha256
    )
    with pytest.raises(ValueError, match="another Stage 10 runtime session"):
        ST.run_update(
            changed_session,
            stage10_executables,
            materialize_metrics=False,
        )
    with pytest.raises(ValueError, match="callable contract changed"):
        ST.refresh_executables(
            changed_session,
            stage10_executables,
            archive_root=stage10_case.archive_root,
        )


def test_population_rollout_outcomes_aggregate_only_full_historical_games(
    stage10_case,
):
    steps = SimpleNamespace(
        reset=jnp.asarray(
            [
                [True, True, True, True, True, True],
                [True, False, False, False, False, False],
            ],
            dtype=jnp.bool_,
        ),
        opening_episode=jnp.asarray(
            [
                [False, False, False, False, False, True],
                [False, False, False, False, False, False],
            ],
            dtype=jnp.bool_,
        ),
        winners=jnp.asarray(
            [
                [0, 0, -1, 0, 0, 1],
                [1, -1, -1, -1, -1, -1],
            ],
            dtype=jnp.int32,
        ),
    )
    rollout = PC.PopulationRollout(
        chunk=SimpleNamespace(steps=steps),
        actor_training_mask=jnp.ones((6, 2), dtype=jnp.bool_),
        opponent_ids=(
            "champion-0",
            "champion-0",
            "champion-0",
            OP.LATEST_ACTOR_ID,
            "expander",
            "champion-0",
        ),
        learner_seats=np.asarray([0, 1, 0, -1, 0, 1], dtype=np.int8),
        groups=(),
    )
    assert ST.matchup_delta_from_rollout(
        rollout, stage10_case.initial_session.archive_manifest
    ) == (OP.MatchupStats("champion-0", wins=1, losses=2, draws=1),)

    invalid = dataclasses.replace(
        rollout,
        chunk=SimpleNamespace(
            steps=SimpleNamespace(
                reset=steps.reset,
                opening_episode=steps.opening_episode,
                winners=steps.winners.at[0, 0].set(2),
            )
        ),
    )
    with pytest.raises(ValueError, match="invalid winner"):
        ST.matchup_delta_from_rollout(
            invalid, stage10_case.initial_session.archive_manifest
        )


def test_replan_boundary_commits_pending_and_stales_old_executables(
    stage10_case,
):
    session = dataclasses.replace(
        stage10_case.replay_session,
        pfsp_replan_interval_updates=1,
    )
    session = S10K.bind_base_metadata(session)
    executables = ST.build_executables(
        session, archive_root=stage10_case.archive_root
    )
    committed, pending, plan, last_update, replanned = ST._advance_matchup_plan(
        session,
        (OP.MatchupStats("champion-0", wins=2, draws=1),),
        1,
    )
    assert committed == (OP.MatchupStats("champion-0", wins=2, draws=1),)
    assert pending == ()
    assert plan.sha256 == session.group_plan.sha256
    assert last_update == 1
    assert replanned is True

    learner = session.base.learner_state._replace(
        update_step=jnp.asarray(1, dtype=jnp.int32)
    )
    advanced = dataclasses.replace(
        session,
        base=dataclasses.replace(session.base, learner_state=learner),
        matchup_stats=committed,
        pending_matchup_stats=pending,
        group_plan=plan,
        last_pfsp_replan_update=last_update,
    )
    advanced = S10K.bind_base_metadata(advanced)
    assert ST.runtime_session_sha256(advanced) != (
        executables.runtime_session_sha256
    )
    with pytest.raises(ValueError, match="another Stage 10 runtime session"):
        ST.run_update(
            advanced,
            executables,
            materialize_metrics=False,
        )

    refreshed = ST.refresh_executables(
        advanced,
        executables,
        archive_root=stage10_case.archive_root,
    )
    assert refreshed.collect is executables.collect
    assert refreshed.update is executables.update
    assert refreshed.archived_params is executables.archived_params
    assert set(refreshed.archived_params) == {"champion-0"}
    assert refreshed.callable_contract_sha256 == (
        executables.callable_contract_sha256
    )
    assert refreshed.group_plan_sha256 == advanced.group_plan.sha256
    assert refreshed.archive_manifest_sha256 == OP.manifest_sha256(
        advanced.archive_manifest
    )
    assert refreshed.runtime_session_sha256 == ST.runtime_session_sha256(
        advanced
    )


def test_pending_matchups_resume_exactly_before_replan_boundary(
    stage10_case, tmp_path
):
    session = stage10_case.initial_session
    optimizer = session.base.learner_state.optimizer_state._replace(
        step=jnp.asarray(1, dtype=jnp.int32)
    )
    learner = session.base.learner_state._replace(
        optimizer_state=optimizer,
        update_step=jnp.asarray(1, dtype=jnp.int32),
        environment_steps=L.increment_environment_steps(
            session.base.learner_state.environment_steps,
            BATCH_SIZE * session.base.config.rollout_length,
        ),
    )
    before_boundary = dataclasses.replace(
        session,
        base=dataclasses.replace(session.base, learner_state=learner),
        pending_matchup_stats=(
            OP.MatchupStats("champion-0", draws=1),
        ),
        pfsp_replan_interval_updates=2,
        last_pfsp_replan_update=0,
    )
    before_boundary = S10K.bind_base_metadata(before_boundary)
    path = tmp_path / "before-replan.stage10"
    S10K.save_checkpoint(path, before_boundary)
    resumed = S10K.load_checkpoint(
        path, archive_root=stage10_case.archive_root
    )

    delta = (OP.MatchupStats("champion-0", wins=2, losses=3),)
    uninterrupted = ST._advance_matchup_plan(before_boundary, delta, 2)
    after_resume = ST._advance_matchup_plan(resumed, delta, 2)
    assert uninterrupted[:2] == after_resume[:2]
    assert uninterrupted[2].sha256 == after_resume[2].sha256
    assert uninterrupted[3:] == after_resume[3:]


def test_run_updates_must_stop_at_executable_refresh_boundary(stage10_case):
    session = dataclasses.replace(
        stage10_case.initial_session,
        pfsp_replan_interval_updates=1,
    )
    session = S10K.bind_base_metadata(session)
    with pytest.raises(ValueError, match="cannot cross a PFSP replan boundary"):
        ST.run_updates(session, 2, executables=object())


def test_session_validation_uses_complete_opponent_universe(
    stage10_case, monkeypatch
):
    captured = None

    def validate(*_args, known_opponent_ids, **_kwargs):
        nonlocal captured
        captured = set(known_opponent_ids)

    monkeypatch.setattr(HS, "validate_reservoirs", validate)
    ST.validate_session(stage10_case.initial_session)
    assert captured == {
        OP.LATEST_ACTOR_ID,
        "champion-0",
        "expander",
        "random",
    }


def test_real_grouped_update_uses_fixed_routes_masked_ppo_and_hard_rebinding(
    stage10_case, stage10_executables
):
    before = _counter_values(stage10_case.replay_session.base)
    run = ST.run_updates(
        stage10_case.replay_session,
        1,
        executables=stage10_executables,
    )
    assert run.updates_executed == 1
    assert run.last_update is not None
    result = run.last_update
    after = _counter_values(run.session.base)
    assert after == (before[0] + 1, before[1] + 1, before[2] + BATCH_SIZE)

    expected_ids, expected_seats = ST.population_assignments(
        stage10_case.replay_session.group_plan
    )
    assert result.rollout.opponent_ids == expected_ids
    np.testing.assert_array_equal(result.rollout.learner_seats, expected_seats)
    np.testing.assert_array_equal(
        result.rollout.actor_training_mask,
        stage10_case.replay_session.group_plan.trainable_mask,
    )
    population = result.metrics["population"]
    assert population["category_lane_counts"] == {
        OP.KIND_LATEST: 13,
        OP.KIND_HISTORICAL: 5,
        OP.KIND_SCRIPTED: 2,
    }
    assert population["actor_samples"] == 13 * 2 + 5 + 2
    assert population["trainable_lanes_by_seat"] == [17, 16]
    assert sum(group["lanes"] for group in population["groups"]) == BATCH_SIZE
    expected_group_lanes = [
        group.lane_count for group in stage10_case.replay_session.group_plan.groups
    ]
    assert population["collector_invocations"] == len(expected_group_lanes)
    assert population["group_lane_counts"] == expected_group_lanes
    assert population["distinct_group_lane_counts"] == sorted(
        set(expected_group_lanes)
    )
    assert population["minimum_group_lanes"] == min(expected_group_lanes)
    assert population["maximum_group_lanes"] == max(expected_group_lanes)
    assert 0.0 <= result.metrics["grouped_collector_seconds"]
    assert (
        result.metrics["grouped_collector_seconds"]
        <= result.metrics["collector_seconds"]
    )
    assert 0.0 <= result.metrics["hard_state_prepare_seconds"]
    assert 0.0 <= result.metrics["hard_state_mining_seconds"]

    hard_mix = result.metrics["hard_state_mix"]
    assert hard_mix["hard_seed_injected_lanes"] == 1
    assert hard_mix["total_injected_lanes"] == 1
    assert (
        hard_mix["total_source_opponent_mismatches"]
        + hard_mix["total_source_learner_seat_mismatches"]
        >= 1
    )
    assert run.session.hard_seed.injected_lanes == 1
    assert result.replanned is True
    assert result.metrics["matchup"]["replanned"] is True
    assert run.session.last_pfsp_replan_update == after[0]
    for value in result.diagnostics:
        assert np.isfinite(float(np.asarray(jax.device_get(value))))
    assert run.session.base.opponent_archive_metadata == S10K.base_metadata(
        run.session
    )
    ST.validate_session(run.session)


def test_run_updates_zero_is_an_exact_noop(stage10_case, stage10_executables):
    run = ST.run_updates(
        stage10_case.replay_session,
        0,
        executables=stage10_executables,
    )
    assert run.session is stage10_case.replay_session
    assert run.updates_executed == 0
    assert run.last_update is None


def test_stage10_cli_help_source_requirements_and_resume_assertions(
    stage10_case,
):
    script = Path(__file__).resolve().parents[1] / "scripts" / "stage10_train.py"
    completed = subprocess.run(
        [sys.executable, str(script), "--help"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0
    assert "--source-checkpoint" in completed.stdout
    assert "--resume-from" in completed.stdout
    assert "--archive-root" in completed.stdout

    parsed = CLI.parse_args(
        [
            "--source-checkpoint",
            "stage9.checkpoint",
            "--archive-root",
            "archive",
            "--target-updates",
            "0",
        ]
    )
    assert parsed.source_checkpoint == Path("stage9.checkpoint")
    with pytest.raises(SystemExit):
        CLI.parse_args(
            [
                "--source-checkpoint",
                "stage9.checkpoint",
                "--resume",
                "--archive-root",
                "archive",
                "--target-updates",
                "0",
            ]
        )

    source_args = SimpleNamespace(
        resume=False,
        resume_from=None,
        checkpoint=Path("stage10.checkpoint"),
        archive_root=stage10_case.archive_root,
        source_checkpoint=Path("stage9.checkpoint"),
        archive_manifest=None,
        matchup_stats=None,
        scripts=None,
    )
    with pytest.raises(ValueError, match="required with --source-checkpoint"):
        CLI._load_or_initialize(source_args, K, OP, S10K, ST)

    class ResumedCheckpoint:
        @staticmethod
        def load_checkpoint(_path, *, archive_root):
            assert archive_root == stage10_case.archive_root
            return stage10_case.initial_session

    resume_values = vars(source_args).copy()
    resume_values.update(
        resume=True, source_checkpoint=None, scripts=["pass"]
    )
    resume_args = SimpleNamespace(**resume_values)
    with pytest.raises(ValueError, match="script values differ"):
        CLI._load_or_initialize(
            resume_args, K, OP, ResumedCheckpoint, ST
        )
