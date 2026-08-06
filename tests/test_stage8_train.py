"""Stage 8 training entry-point and reservoir orchestration contracts."""
from __future__ import annotations

import dataclasses
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from generals.core import game
from generals.core.env import GeneralsEnv
from scripts import stage6_train as T
from scripts import stage8_train as S8
from training import build_reservoir as BR
from training import checkpoint as K
from training import collector as R
from training import critic as C
from training import curriculum as CU
from training import features as F
from training import learner as L
from training import network as N
from training import policy as P


ROOT = Path(__file__).parents[1]


@pytest.fixture(scope="module", autouse=True)
def training_stack():
    T.load_training_stack()


def _assert_trees_equal(actual, expected):
    assert jax.tree.structure(actual) == jax.tree.structure(expected)
    for actual_leaf, expected_leaf in zip(
        jax.tree.leaves(actual), jax.tree.leaves(expected)
    ):
        if jax.dtypes.issubdtype(actual_leaf.dtype, jax.dtypes.prng_key):
            assert jax.dtypes.issubdtype(
                expected_leaf.dtype, jax.dtypes.prng_key
            )
            actual_leaf = jax.random.key_data(actual_leaf)
            expected_leaf = jax.random.key_data(expected_leaf)
        np.testing.assert_array_equal(actual_leaf, expected_leaf)


def _eligible_pool():
    """Return one small reset state with a legal build for both seats."""
    grid = jnp.zeros((4, 4), dtype=jnp.int32)
    grid = grid.at[0, 0].set(1).at[3, 3].set(2)
    state = game.create_initial_state(grid)
    ownership = state.ownership
    ownership = ownership.at[0, 0, 1].set(True)
    ownership = ownership.at[1, 3, 2].set(True)
    neutral = state.ownership_neutral
    neutral = neutral.at[0, 1].set(False).at[3, 2].set(False)
    armies = state.armies.at[0, 1].set(jnp.int32(80))
    armies = armies.at[3, 2].set(jnp.int32(80))
    state = state._replace(
        armies=armies,
        ownership=ownership,
        ownership_neutral=neutral,
    )
    return jax.tree.map(lambda value: value[None], state)


def _curriculum_and_build_config():
    curriculum_state = S8._default_curriculum_state()
    build_config = BR.BuildOpportunityConfig(
        capacity=4,
        target_lane_fraction=1.0,
        full_game_only=True,
        seed_min_size=1,
        seed_max_steps=1,
    )
    curriculum_state["build"]["config"] = build_config.to_dict()
    return curriculum_state, build_config


@pytest.fixture(scope="module")
def stage8_context():
    pool = _eligible_pool()
    env = GeneralsEnv(
        grid_dims=(4, 4),
        pool_size=1,
        truncation=20,
        build_castles=True,
        deathtouch_turn=None,
    )
    actor_key, critic_key, collector_key, learner_key = jax.random.split(
        jax.random.PRNGKey(20260804), 4
    )
    learner_state = L.init_learner_state(
        N.init_actor(actor_key),
        C.init_critic(critic_key),
        learner_key,
    )
    collector_state = R.initialize_from_pool(
        pool,
        collector_key,
        num_envs=1,
        symmetries=jnp.asarray([5], dtype=jnp.int32),
    )
    config = L.PPOConfig(
        rollout_length=1,
        num_epochs=1,
        num_minibatches=1,
        compute_dtype="float32",
    )
    curriculum_state, build_config = _curriculum_and_build_config()
    reservoir = BR.update_from_state(
        BR.BuildReservoir(snapshot=None, eligible_seen=0),
        collector_state,
        pool,
        env,
        build_config,
        seed=20260804,
        update_step=0,
    )
    assert reservoir.size == 1
    session = K.CheckpointBundle(
        learner_state=learner_state,
        collector_state=collector_state,
        pool=pool,
        env=env,
        config=config,
        run_provenance=K.RunProvenance(initial_seed=20260804),
        curriculum_state=curriculum_state,
        opponent_archive_metadata=[],
        build_reservoir=dataclasses.replace(
            reservoir, injected_lanes=3
        ),
    )
    return session, build_config


def test_direct_script_help_imports_from_repository_root():
    environment = os.environ.copy()
    environment["JAX_PLATFORMS"] = "cpu"
    completed = subprocess.run(
        [sys.executable, "scripts/stage8_train.py", "--help"],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    assert "target-environment-steps" in completed.stdout


def test_stage8_defaults_are_full_games_with_a_build_reservoir():
    state = S8._default_curriculum_state()
    opening = CU.config_from_curriculum_state(state)
    build = BR.config_from_curriculum_state(state)

    assert state["enabled"] is True
    assert state["stage"] == 8
    assert state["version"] == CU.CURRICULUM_VERSION
    assert opening is not None
    assert opening.opening_probability_initial == 0.0
    assert opening.opening_probability_final == 0.0
    assert opening.opening_heavy_environment_steps == 0
    assert opening.pbrs_scale_initial == opening.pbrs_scale_final == 0.10
    assert build == BR.BuildOpportunityConfig()
    assert build.full_game_only is True
    assert build.target_lane_fraction == 0.15


def test_stage8_installs_all_driver_defaults_and_restores_them(monkeypatch):
    original = (
        S8._driver.DEFAULT_CHECKPOINT,
        S8._driver.DEFAULT_LOG_INTERVAL,
        S8._driver.DEFAULT_CURRICULUM_FACTORY,
        S8._driver.PROGRAM_NAME,
        S8._driver.REQUIRED_CURRICULUM_STAGE,
        S8._driver.REQUIRED_CURRICULUM_VALIDATOR,
    )

    def fake_main(argv):
        assert argv == ["--target-updates", "1"]
        assert S8._driver.DEFAULT_CHECKPOINT == S8.DEFAULT_CHECKPOINT
        assert S8._driver.DEFAULT_LOG_INTERVAL == S8.DEFAULT_LOG_INTERVAL == 10
        assert S8._driver.DEFAULT_CURRICULUM_FACTORY is S8._default_curriculum_state
        assert S8._driver.PROGRAM_NAME == "stage8_train"
        assert S8._driver.REQUIRED_CURRICULUM_STAGE == 8
        assert S8._driver.REQUIRED_CURRICULUM_VALIDATOR is None
        return 17

    monkeypatch.setattr(S8._driver, "main", fake_main)

    assert S8.main(["--target-updates", "1"]) == 17
    assert (
        S8._driver.DEFAULT_CHECKPOINT,
        S8._driver.DEFAULT_LOG_INTERVAL,
        S8._driver.DEFAULT_CURRICULUM_FACTORY,
        S8._driver.PROGRAM_NAME,
        S8._driver.REQUIRED_CURRICULUM_STAGE,
        S8._driver.REQUIRED_CURRICULUM_VALIDATOR,
    ) == original


def test_seed_funnel_captures_a_real_full_game_build_boundary(stage8_context):
    session, build_config = stage8_context
    empty = dataclasses.replace(
        session,
        build_reservoir=BR.BuildReservoir(snapshot=None, eligible_seen=0),
    )

    seeded = T._seed_build_reservoir(empty, build_config)

    assert seeded.size == build_config.seed_min_size == 1
    assert seeded.eligible_seen == 1
    assert seeded.injected_lanes == 0
    resumed = R.resume(seeded.snapshot, session.pool, session.env)
    np.testing.assert_array_equal(
        BR.eligibility_by_lane(resumed, session.env),
        np.ones((1,), dtype=bool),
    )
    np.testing.assert_array_equal(
        resumed.opening_episode,
        np.zeros((1,), dtype=bool),
    )
    np.testing.assert_array_equal(
        resumed.episode_pbrs_scale,
        np.full((1,), 0.10, dtype=np.float32),
    )


def test_seed_funnel_reaches_every_competition_dimension_within_default_budget():
    """Exercise the production funnel on all ordered 18--21 board sizes."""
    seed = 20260804
    env, pool = R.create_competition_pool(
        jax.random.PRNGKey(seed), len(R.COMPETITION_DIMENSIONS)
    )
    curriculum_state = S8._default_curriculum_state()
    build_config = BR.config_from_curriculum_state(curriculum_state)
    assert build_config == BR.BuildOpportunityConfig()
    assert build_config.seed_max_steps == 160

    collector_state = R.initialize_from_pool(
        pool,
        jax.random.PRNGKey(seed + 1),
        num_envs=len(R.COMPETITION_DIMENSIONS),
    )
    session = SimpleNamespace(
        env=env,
        pool=pool,
        collector_state=collector_state,
        config=SimpleNamespace(
            gamma=0.999,
            truncation_bootstrap_capacity=R.TRUNCATION_BOOTSTRAP_CAPACITY,
        ),
        curriculum_state=curriculum_state,
        run_provenance=K.RunProvenance(initial_seed=seed),
    )

    seeded = T._seed_build_reservoir(session, build_config)
    resumed = R.resume(seeded.snapshot, pool, env)

    assert env.mode == "competition"
    assert tuple(sorted(map(tuple, np.asarray(pool.grid_dims)))) == (
        R.COMPETITION_DIMENSIONS
    )
    assert seeded.size == seeded.eligible_seen == len(R.COMPETITION_DIMENSIONS)
    assert seeded.injected_lanes == 0
    assert tuple(
        sorted(map(tuple, np.asarray(resumed.game_state.grid_dims)))
    ) == R.COMPETITION_DIMENSIONS
    np.testing.assert_array_equal(
        BR.eligibility_by_lane(resumed, env),
        np.ones((len(R.COMPETITION_DIMENSIONS),), dtype=bool),
    )
    np.testing.assert_array_equal(
        resumed.opening_episode,
        np.zeros((len(R.COMPETITION_DIMENSIONS),), dtype=bool),
    )
    np.testing.assert_array_equal(
        resumed.episode_horizon,
        np.full((len(R.COMPETITION_DIMENSIONS),), env.truncation, dtype=np.int32),
    )
    assert int(np.max(np.asarray(resumed.episode_steps))) < (
        build_config.seed_max_steps
    )
    BR.validate_reservoir(seeded, build_config, pool, env)


def test_seed_policy_feeds_a_general_then_stops_at_build_eligibility():
    shape = (F.ACTOR_BOARD_SIZE, F.ACTOR_BOARD_SIZE)
    planes = jnp.zeros((len(F.CHANNELS), *shape), dtype=jnp.float32)
    planes = planes.at[F.CHANNELS.index("own_general"), 2, 2].set(1.0)
    move_mask = jnp.zeros((P.NUM_MOVE_CHANNELS, *shape), dtype=bool)
    move_mask = move_mask.at[1, 2, 2].set(True)
    inputs = F.ActorInputs(
        planes=planes,
        scalars=jnp.zeros((len(F.SCALARS),), dtype=jnp.float32),
        move_mask8=move_mask,
        build_mask=jnp.zeros(shape, dtype=bool),
        active=jnp.ones(shape, dtype=bool),
    )

    feed_action, _ = T._build_seed_policy(None, inputs, None)
    decoded_feed = P.decode_action(feed_action, *shape)
    assert int(decoded_feed.action_type) == P.TYPE_MOVE
    assert int(feed_action[3]) == 1

    eligible_inputs = inputs._replace(
        build_mask=inputs.build_mask.at[2, 3].set(True)
    )
    pass_action, _ = T._build_seed_policy(None, eligible_inputs, None)
    assert int(P.decode_action(pass_action, *shape).action_type) == P.TYPE_PASS


def test_driver_mixes_before_collect_updates_afterward_and_reports_metrics(
    stage8_context, monkeypatch
):
    session, _ = stage8_context
    initial_state = session.collector_state
    mixed_state = initial_state._replace(
        episode_steps=initial_state.episode_steps + jnp.int32(10)
    )
    final_state = mixed_state._replace(
        episode_steps=mixed_state.episode_steps + jnp.int32(1)
    )
    learner_state = SimpleNamespace(
        actor_params="actor-before",
        critic_params="critic-before",
        update_step=jnp.asarray(7, dtype=jnp.int32),
        environment_steps=jnp.asarray([12, 0], dtype=jnp.uint32),
    )
    learner_after = SimpleNamespace(
        actor_params="actor-after",
        critic_params="critic-after",
        update_step=jnp.asarray(8, dtype=jnp.int32),
        environment_steps=jnp.asarray([13, 0], dtype=jnp.uint32),
    )
    session = dataclasses.replace(
        session,
        learner_state=learner_state,
        config=dataclasses.replace(session.config, rollout_length=2),
    )
    reservoir_after_mix = session.build_reservoir
    reservoir_after_update = dataclasses.replace(
        reservoir_after_mix,
        injected_lanes=reservoir_after_mix.injected_lanes + 1,
    )
    mixture_metrics = {
        "natural_eligible_lanes": 0,
        "injected_lanes": 1,
        "post_mix_eligible_fraction": 1.0,
    }
    calls = []

    def fake_mix(reservoir, state, pool, env, config, **kwargs):
        calls.append(("mix", reservoir, state, pool, env, config, kwargs))
        return mixed_state, reservoir_after_mix, mixture_metrics

    def fake_collect(actor_params, critic_params, state, pool, runtime):
        calls.append(
            (
                "collect",
                actor_params,
                critic_params,
                state,
                pool,
                runtime,
            )
        )
        return SimpleNamespace(final_state=final_state)

    def fake_reservoir_update(reservoir, state, pool, env, config, **kwargs):
        calls.append(("reservoir_update", reservoir, state, kwargs))
        return reservoir_after_update

    diagnostics = L.PPODiagnostics(
        **{
            name: jnp.float32(0.0)
            for name in L.PPODiagnostics._fields
        }
    )

    def fake_learner_update(state, chunk):
        calls.append(("learner_update", state, chunk))
        return learner_after, diagnostics

    def fake_rollout(chunk, *, include_opening_diagnostics):
        assert chunk.final_state is final_state
        assert include_opening_diagnostics is True
        return {"fake_rollout": True}

    def fake_build_metrics(
        chunk, *, learner_diagnostics, mixture_metrics: dict
    ):
        assert chunk.final_state is final_state
        assert learner_diagnostics is diagnostics
        assert mixture_metrics is not None
        assert mixture_metrics["injected_lanes"] == 1
        return {"fake_build": True, **mixture_metrics}

    monkeypatch.setattr(T.BR, "mix_into_state", fake_mix)
    monkeypatch.setattr(T.BR, "update_from_state", fake_reservoir_update)
    monkeypatch.setattr(T.BM, "summarize_build_rollout", fake_build_metrics)
    monkeypatch.setattr(T, "_rollout_record", fake_rollout)
    monkeypatch.setattr(T.jax, "block_until_ready", lambda _value: None)

    result = T.run_update(
        session,
        T.TrainExecutables(
            collect=fake_collect,
            update=fake_learner_update,
        ),
    )

    assert [call[0] for call in calls] == [
        "mix",
        "collect",
        "reservoir_update",
        "learner_update",
    ]
    mix_call = calls[0]
    assert mix_call[1] is session.build_reservoir
    assert mix_call[2] is initial_state
    assert mix_call[-1] == {"seed": 20260804, "update_step": 7}
    collect_call = calls[1]
    assert collect_call[1:4] == (
        "actor-before",
        "critic-before",
        mixed_state,
    )
    reservoir_update_call = calls[2]
    assert reservoir_update_call[1] is reservoir_after_mix
    assert reservoir_update_call[2] is final_state
    assert reservoir_update_call[-1] == {
        "seed": 20260804,
        "update_step": 7,
    }
    assert result.session.learner_state is learner_after
    assert result.session.collector_state is final_state
    assert result.session.build_reservoir is reservoir_after_update
    assert result.metrics["environment_steps_this_update"] == 2
    assert result.metrics["rollout"] == {"fake_rollout": True}
    assert result.metrics["build"] == {
        "fake_build": True,
        **mixture_metrics,
    }


def test_checkpoint_resume_preserves_reservoir_and_next_update_stream(
    stage8_context, tmp_path
):
    T.load_training_stack()
    session, build_config = stage8_context
    path = tmp_path / "stage8.checkpoint"
    T.checkpoint_session(path, session)

    restored = T.load_session(path)

    assert restored.curriculum_state == session.curriculum_state
    assert restored.build_reservoir is not None
    assert restored.build_reservoir.eligible_seen == 1
    assert restored.build_reservoir.injected_lanes == 3
    assert restored.build_reservoir.size == 1
    _assert_trees_equal(
        restored.build_reservoir.snapshot.state,
        session.build_reservoir.snapshot.state,
    )

    continuous = BR.update_from_state(
        session.build_reservoir,
        session.collector_state,
        session.pool,
        session.env,
        build_config,
        seed=session.run_provenance.initial_seed,
        update_step=9,
    )
    resumed = BR.update_from_state(
        restored.build_reservoir,
        restored.collector_state,
        restored.pool,
        restored.env,
        build_config,
        seed=restored.run_provenance.initial_seed,
        update_step=9,
    )

    assert resumed.eligible_seen == continuous.eligible_seen == 2
    assert resumed.injected_lanes == continuous.injected_lanes == 3
    _assert_trees_equal(resumed.snapshot.state, continuous.snapshot.state)
