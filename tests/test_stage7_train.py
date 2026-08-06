"""Stage 7 training entry-point contract tests."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from scripts import stage7_train as S7
from training import curriculum as CU
from training import learner as L


ROOT = Path(__file__).parents[1]


def test_direct_script_help_imports_from_repository_root():
    environment = os.environ.copy()
    environment["JAX_PLATFORMS"] = "cpu"
    completed = subprocess.run(
        [sys.executable, "scripts/stage7_train.py", "--help"],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    assert "target-environment-steps" in completed.stdout


def test_stage7_defaults_enable_the_versioned_opening_curriculum():
    state = S7._default_curriculum_state()

    assert state["enabled"] is True
    assert state["stage"] == 7
    assert state["version"] == CU.CURRICULUM_VERSION
    assert CU.config_from_curriculum_state(state) == CU.OpeningCurriculumConfig()


def test_stage7_installs_a_log_gated_default_and_restores_driver(monkeypatch):
    original = (
        S7._driver.DEFAULT_CHECKPOINT,
        S7._driver.DEFAULT_LOG_INTERVAL,
        S7._driver.DEFAULT_CURRICULUM_FACTORY,
        S7._driver.PROGRAM_NAME,
        S7._driver.REQUIRED_CURRICULUM_STAGE,
        S7._driver.REQUIRED_CURRICULUM_VALIDATOR,
    )

    def fake_main(_argv):
        assert S7._driver.DEFAULT_LOG_INTERVAL == S7.DEFAULT_LOG_INTERVAL == 10
        assert S7._driver.REQUIRED_CURRICULUM_STAGE == 7
        assert S7._driver.REQUIRED_CURRICULUM_VALIDATOR is None
        return 0

    monkeypatch.setattr(S7._driver, "main", fake_main)

    assert S7.main([]) == 0
    assert (
        S7._driver.DEFAULT_CHECKPOINT,
        S7._driver.DEFAULT_LOG_INTERVAL,
        S7._driver.DEFAULT_CURRICULUM_FACTORY,
        S7._driver.PROGRAM_NAME,
        S7._driver.REQUIRED_CURRICULUM_STAGE,
        S7._driver.REQUIRED_CURRICULUM_VALIDATOR,
    ) == original


def test_enabled_curriculum_checkpoint_roundtrip(tmp_path):
    S7._driver.load_training_stack()
    config = CU.OpeningCurriculumConfig(
        opening_horizon_min=91,
        opening_horizon_max=91,
        opening_probability_initial=1.0,
        opening_probability_final=1.0,
        opening_heavy_environment_steps=0,
        transition_environment_steps=1,
        pbrs_scale_initial=0.75,
        pbrs_scale_final=0.75,
    )
    curriculum_state = CU.default_curriculum_state(config)
    session = S7._driver.initialize_session(
        seed=20260804,
        batch_size=16,
        pool_size=16,
        config=L.PPOConfig(
            rollout_length=1,
            num_epochs=1,
            num_minibatches=1,
            compute_dtype="float32",
        ),
        curriculum_state=curriculum_state,
    )
    path = tmp_path / "stage7.checkpoint"
    S7._driver.checkpoint_session(path, session)

    restored = S7._driver.load_session(path)

    assert restored.curriculum_state == curriculum_state
    np.testing.assert_array_equal(
        restored.collector_state.opening_episode,
        np.ones((16,), dtype=bool),
    )
    np.testing.assert_array_equal(
        restored.collector_state.episode_horizon,
        np.full((16,), 91, dtype=np.int32),
    )
    np.testing.assert_array_equal(
        restored.collector_state.episode_pbrs_scale,
        np.full((16,), 0.75, dtype=np.float32),
    )
