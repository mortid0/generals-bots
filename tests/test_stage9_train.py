"""Stage 9 training entrypoint and turn-window seed-funnel contracts."""
from __future__ import annotations

import dataclasses
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import jax.random as jrandom
import numpy as np
import pytest

from generals.core import game
from generals.core.env import GeneralsEnv
from scripts import stage6_train as T
from scripts import stage9_train as S9
from training import build_reservoir as BR
from training import checkpoint as K
from training import collector as R
from training import curriculum as CU
from training import deathtouch_reservoir as DR
from training import features as F
from training import learner as L
from training import policy as P


ROOT = Path(__file__).parents[1]


@pytest.fixture(scope="module", autouse=True)
def training_stack():
    T.load_training_stack()


def test_direct_script_help_imports_from_repository_root():
    environment = os.environ.copy()
    environment["JAX_PLATFORMS"] = "cpu"
    completed = subprocess.run(
        [sys.executable, "scripts/stage9_train.py", "--help"],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert "target-environment-steps" in completed.stdout


def test_defaults_stack_build_and_deathtouch_sources_on_full_games():
    state = S9._default_curriculum_state()
    opening = CU.config_from_curriculum_state(state)
    build = BR.config_from_curriculum_state(state)
    deathtouch = DR.config_from_curriculum_state(state)

    assert state["stage"] == 9 and state["enabled"] is True
    assert opening.opening_probability_initial == 0.0
    assert opening.opening_probability_final == 0.0
    assert opening.pbrs_scale_initial == opening.pbrs_scale_final == 0.10
    assert build == BR.BuildOpportunityConfig()
    assert deathtouch == DR.DeathtouchCurriculumConfig()
    assert (deathtouch.window_start, deathtouch.window_end) == (750, 850)
    assert build.full_game_only and deathtouch.full_game_only


def test_entrypoint_installs_stage9_defaults_and_restores_driver(monkeypatch):
    original = (
        S9._driver.DEFAULT_CHECKPOINT,
        S9._driver.DEFAULT_LOG_INTERVAL,
        S9._driver.DEFAULT_CURRICULUM_FACTORY,
        S9._driver.PROGRAM_NAME,
        S9._driver.REQUIRED_CURRICULUM_STAGE,
        S9._driver.REQUIRED_CURRICULUM_VALIDATOR,
    )

    def fake_main(argv):
        assert argv == ["--target-updates", "1"]
        assert S9._driver.DEFAULT_CHECKPOINT == S9.DEFAULT_CHECKPOINT
        assert S9._driver.DEFAULT_CURRICULUM_FACTORY is S9._default_curriculum_state
        assert S9._driver.PROGRAM_NAME == "stage9_train"
        assert S9._driver.REQUIRED_CURRICULUM_STAGE == 9
        assert S9._driver.REQUIRED_CURRICULUM_VALIDATOR is None
        return 19

    monkeypatch.setattr(S9._driver, "main", fake_main)
    assert S9.main(["--target-updates", "1"]) == 19
    assert (
        S9._driver.DEFAULT_CHECKPOINT,
        S9._driver.DEFAULT_LOG_INTERVAL,
        S9._driver.DEFAULT_CURRICULUM_FACTORY,
        S9._driver.PROGRAM_NAME,
        S9._driver.REQUIRED_CURRICULUM_STAGE,
        S9._driver.REQUIRED_CURRICULUM_VALIDATOR,
    ) == original


def test_seed_policy_is_canonical_pass():
    shape = (F.ACTOR_BOARD_SIZE, F.ACTOR_BOARD_SIZE)
    inputs = F.ActorInputs(
        planes=jnp.zeros((len(F.CHANNELS), *shape), dtype=jnp.float32),
        scalars=jnp.zeros((len(F.SCALARS),), dtype=jnp.float32),
        move_mask8=jnp.ones((P.NUM_MOVE_CHANNELS, *shape), dtype=bool),
        build_mask=jnp.ones(shape, dtype=bool),
        active=jnp.ones(shape, dtype=bool),
    )
    action, log_prob = T._deathtouch_seed_policy(None, inputs, None)
    np.testing.assert_array_equal(action, [P.ENGINE_KIND_PASS, 0, 0, 0, 0])
    assert float(log_prob) == 0.0


def test_seed_funnel_reaches_exact_genuine_turn_without_double_observation():
    grid = jnp.zeros((4, 4), dtype=jnp.int32)
    grid = grid.at[0, 0].set(1).at[3, 3].set(2)
    initial = game.create_initial_state(grid)
    pool = jax.tree.map(
        lambda value: jnp.repeat(value[None], 4, axis=0), initial
    )
    env = GeneralsEnv(
        grid_dims=(4, 4),
        pool_size=4,
        truncation=20,
        build_castles=True,
        deathtouch_turn=3,
    )
    opening = CU.OpeningCurriculumConfig(
        opening_probability_initial=0.0,
        opening_probability_final=0.0,
        opening_heavy_environment_steps=0,
        transition_environment_steps=1,
        pbrs_scale_initial=0.1,
        pbrs_scale_final=0.1,
    )
    config = DR.DeathtouchCurriculumConfig(
        capacity=4,
        target_lane_fraction=0.25,
        window_start=2,
        window_end=4,
        seed_min_size=2,
        seed_chunk_steps=2,
    )
    curriculum_state = DR.default_stage9_curriculum_state(
        opening_config=opening,
        deathtouch_config=config,
    )
    collector_state = R.initialize_from_pool(
        pool,
        jrandom.PRNGKey(4),
        num_envs=4,
        curriculum_config=opening,
        runtime=CU.runtime_for_environment_steps(opening, 0, 0.999),
        full_horizon=env.truncation,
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
        run_provenance=K.RunProvenance(initial_seed=20260804),
    )

    seeded = T._seed_deathtouch_reservoir(session, config)
    resumed = R.resume(seeded.snapshot, pool, env)
    assert seeded.size == 2
    assert seeded.eligible_seen == 0
    assert seeded.bootstrap_lanes == 2
    np.testing.assert_array_equal(resumed.game_state.time, [2, 2])
    np.testing.assert_array_equal(resumed.observations.turn, [[2, 2], [2, 2]])
    np.testing.assert_array_equal(resumed.episode_steps, [2, 2])
    np.testing.assert_array_equal(resumed.opening_episode, [False, False])
    np.testing.assert_allclose(resumed.episode_pbrs_scale, [0.1, 0.1])
    DR.validate_reservoir(seeded, config, pool, env)


def test_seed_funnel_reaches_every_competition_dimension_at_exact_turn_750():
    """Exercise the production funnel on all ordered 18--21 board sizes."""
    seed = 20260804
    env, pool = R.create_competition_pool(
        jrandom.PRNGKey(seed), len(R.COMPETITION_DIMENSIONS)
    )
    curriculum_state = S9._default_curriculum_state()
    config = DR.config_from_curriculum_state(curriculum_state)
    assert config == DR.DeathtouchCurriculumConfig()

    collector_state = R.initialize_from_pool(
        pool,
        jrandom.PRNGKey(seed + 1),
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

    seeded = T._seed_deathtouch_reservoir(session, config)
    resumed = R.resume(seeded.snapshot, pool, env)

    assert env.mode == "competition"
    assert tuple(sorted(map(tuple, np.asarray(pool.grid_dims)))) == (
        R.COMPETITION_DIMENSIONS
    )
    assert seeded.size == seeded.bootstrap_lanes == len(
        R.COMPETITION_DIMENSIONS
    )
    assert seeded.eligible_seen == seeded.injected_lanes == 0
    assert tuple(
        sorted(map(tuple, np.asarray(resumed.game_state.grid_dims)))
    ) == R.COMPETITION_DIMENSIONS
    np.testing.assert_array_equal(
        resumed.game_state.time,
        np.full(
            (len(R.COMPETITION_DIMENSIONS),),
            config.window_start,
            dtype=np.int32,
        ),
    )
    np.testing.assert_array_equal(
        resumed.observations.turn,
        np.full(
            (len(R.COMPETITION_DIMENSIONS), 2),
            config.window_start,
            dtype=np.int32,
        ),
    )
    np.testing.assert_array_equal(
        resumed.episode_steps,
        np.full(
            (len(R.COMPETITION_DIMENSIONS),),
            config.window_start,
            dtype=np.int32,
        ),
    )
    np.testing.assert_array_equal(
        resumed.opening_episode,
        np.zeros((len(R.COMPETITION_DIMENSIONS),), dtype=bool),
    )
    np.testing.assert_array_equal(
        resumed.episode_horizon,
        np.full(
            (len(R.COMPETITION_DIMENSIONS),),
            env.truncation,
            dtype=np.int32,
        ),
    )
    np.testing.assert_array_equal(
        DR.eligibility_by_lane(resumed, config),
        np.ones((len(R.COMPETITION_DIMENSIONS),), dtype=bool),
    )
    DR.validate_reservoir(seeded, config, pool, env)


@dataclasses.dataclass(frozen=True)
class _DriverSession:
    learner_state: object
    collector_state: object
    pool: object
    env: object
    config: object
    run_provenance: object
    curriculum_state: object
    opponent_archive_metadata: object
    build_reservoir: object
    deathtouch_reservoir: object


def test_update_mixes_deathtouch_then_build_without_overwriting_window_lanes(
    monkeypatch,
):
    grid = jnp.zeros((4, 4), dtype=jnp.int32)
    grid = grid.at[0, 0].set(1).at[3, 3].set(2)
    initial = game.create_initial_state(grid)
    pool = jax.tree.map(lambda value: value[None], initial)
    env = GeneralsEnv(
        grid_dims=(4, 4),
        pool_size=1,
        truncation=20,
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
    deathtouch_config = DR.DeathtouchCurriculumConfig(
        capacity=1,
        target_lane_fraction=1.0,
        window_start=1,
        window_end=3,
        seed_min_size=1,
    )
    curriculum_state = DR.default_stage9_curriculum_state(
        opening_config=opening,
        build_config=BR.BuildOpportunityConfig(
            capacity=1,
            target_lane_fraction=1.0,
            seed_min_size=1,
            seed_max_steps=1,
        ),
        deathtouch_config=deathtouch_config,
    )
    state = R.initialize_from_pool(
        pool, jrandom.PRNGKey(9), num_envs=1
    )
    learner_before = SimpleNamespace(
        actor_params="actor-before",
        critic_params="critic-before",
        update_step=jnp.int32(7),
        environment_steps=jnp.asarray([12, 0], dtype=jnp.uint32),
    )
    learner_after = SimpleNamespace(
        actor_params="actor-after",
        critic_params="critic-after",
        update_step=jnp.int32(8),
        environment_steps=jnp.asarray([14, 0], dtype=jnp.uint32),
    )
    build_before = BR.BuildReservoir(snapshot=None, eligible_seen=0)
    death_before = DR.DeathtouchReservoir(snapshot=None, eligible_seen=0)
    session = _DriverSession(
        learner_state=learner_before,
        collector_state=state,
        pool=pool,
        env=env,
        config=SimpleNamespace(rollout_length=2, gamma=0.999),
        run_provenance=K.RunProvenance(initial_seed=20260804),
        curriculum_state=curriculum_state,
        opponent_archive_metadata=[],
        build_reservoir=build_before,
        deathtouch_reservoir=death_before,
    )
    after_death_mix = state._replace(
        game_state=state.game_state._replace(time=jnp.asarray([2]))
    )
    after_build_mix = after_death_mix._replace(
        episode_steps=after_death_mix.episode_steps + 10
    )
    final_state = after_build_mix._replace(
        episode_steps=after_build_mix.episode_steps + 1
    )
    death_after_mix = death_before
    death_after_update = death_before
    build_after_mix = build_before
    build_after_update = build_before
    calls = []

    def death_mix(reservoir, collector_state, *args, **kwargs):
        calls.append(("death_mix", collector_state, kwargs))
        return after_death_mix, death_after_mix, {"injected_lanes": 1}

    def build_mix(reservoir, collector_state, *args, **kwargs):
        calls.append(("build_mix", collector_state, kwargs))
        np.testing.assert_array_equal(kwargs["protected_lanes"], [True])
        return after_build_mix, build_after_mix, {"injected_lanes": 0}

    def collect(actor, critic, collector_state, reset_pool, runtime):
        calls.append(("collect", collector_state, {}))
        assert (actor, critic) == ("actor-before", "critic-before")
        return SimpleNamespace(final_state=final_state)

    def build_update(reservoir, collector_state, *args, **kwargs):
        calls.append(("build_update", collector_state, kwargs))
        return build_after_update

    def death_update(reservoir, collector_state, *args, **kwargs):
        calls.append(("death_update", collector_state, kwargs))
        return death_after_update

    diagnostics = L.PPODiagnostics(
        **{name: jnp.float32(0.0) for name in L.PPODiagnostics._fields}
    )

    def learner_update(learner_state, chunk):
        calls.append(("learner", chunk.final_state, {}))
        return learner_after, diagnostics

    monkeypatch.setattr(T.DR, "mix_into_state", death_mix)
    monkeypatch.setattr(T.BR, "mix_into_state", build_mix)
    monkeypatch.setattr(T.BR, "update_from_state", build_update)
    monkeypatch.setattr(T.DR, "update_from_state", death_update)
    monkeypatch.setattr(T, "_rollout_record", lambda *_args, **_kwargs: {})
    monkeypatch.setattr(
        T.BM, "summarize_build_rollout", lambda *_args, **_kwargs: {}
    )
    monkeypatch.setattr(
        T.DM, "summarize_deathtouch_rollout", lambda *_args, **_kwargs: {}
    )
    monkeypatch.setattr(T.jax, "block_until_ready", lambda value: value)

    result = T.run_update(
        session,
        T.TrainExecutables(collect=collect, update=learner_update),
    )

    assert [name for name, *_ in calls] == [
        "death_mix",
        "build_mix",
        "collect",
        "build_update",
        "death_update",
        "learner",
    ]
    assert calls[0][1] is state
    assert calls[1][1] is after_death_mix
    assert calls[2][1] is after_build_mix
    assert calls[3][1] is calls[4][1] is final_state
    assert result.session.collector_state is final_state
    assert result.session.build_reservoir is build_after_update
    assert result.session.deathtouch_reservoir is death_after_update
    assert "build" in result.metrics and "deathtouch" in result.metrics
