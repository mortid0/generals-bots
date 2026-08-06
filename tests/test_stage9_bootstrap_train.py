"""Single-run Stage 7--9 production curriculum entry-point contracts."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import stage9_train as S9
from scripts import stage9_bootstrap_train as S9B
from training import build_reservoir as BR
from training import curriculum as CU
from training import deathtouch_reservoir as DR


ROOT = Path(__file__).parents[1]


def test_direct_script_help_imports_from_repository_root():
    environment = os.environ.copy()
    environment["JAX_PLATFORMS"] = "cpu"
    completed = subprocess.run(
        [sys.executable, "scripts/stage9_bootstrap_train.py", "--help"],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert "target-environment-steps" in completed.stdout


def test_default_composes_all_sources_with_the_real_opening_schedule():
    state = S9B._default_curriculum_state()
    opening = CU.config_from_curriculum_state(state)
    build = BR.config_from_curriculum_state(state)
    deathtouch = DR.config_from_curriculum_state(state)

    assert state["stage"] == 9 and state["enabled"] is True
    assert opening == CU.OpeningCurriculumConfig()
    assert opening.opening_probability_initial == 0.90
    assert opening.opening_probability_final == 0.0
    assert opening.opening_heavy_environment_steps == 20_000_000
    assert opening.transition_environment_steps == 60_000_000
    assert opening.pbrs_scale_initial == 1.0
    assert opening.pbrs_scale_final == 0.10
    assert build == BR.BuildOpportunityConfig()
    assert deathtouch == DR.DeathtouchCurriculumConfig()
    assert build.full_game_only and deathtouch.full_game_only

    assert state == DR.default_stage9_curriculum_state(
        CU.OpeningCurriculumConfig()
    )
    assert (
        CU.runtime_for_environment_steps(opening, 0, 0.999).opening_probability
        == 0.90
    )
    assert (
        CU.runtime_for_environment_steps(
            opening, 20_000_000, 0.999
        ).opening_probability
        == 0.90
    )
    final = CU.runtime_for_environment_steps(opening, 80_000_000, 0.999)
    assert final.opening_probability == 0.0
    assert final.pbrs_scale == 0.10


def test_resume_lineage_accepts_bootstrap_and_rejects_mature_stage9():
    S9B._validate_curriculum_state(S9B._default_curriculum_state())
    with pytest.raises(ValueError, match="opening-bootstrap lineage"):
        S9B._validate_curriculum_state(S9._default_curriculum_state())


def test_driver_hook_rejects_wrong_stage_and_mature_stage9(monkeypatch):
    S9B._driver.load_training_stack()
    monkeypatch.setattr(S9B._driver, "REQUIRED_CURRICULUM_STAGE", 9)
    monkeypatch.setattr(
        S9B._driver,
        "REQUIRED_CURRICULUM_VALIDATOR",
        S9B._validate_curriculum_state,
    )
    S9B._driver._validate_required_curriculum_state(
        S9B._default_curriculum_state()
    )
    with pytest.raises(ValueError, match="opening-bootstrap lineage"):
        S9B._driver._validate_required_curriculum_state(
            S9._default_curriculum_state()
        )
    with pytest.raises(ValueError, match="enabled Stage 9 curriculum"):
        S9B._driver._validate_required_curriculum_state(
            CU.default_curriculum_state()
        )


def test_two_phase_targets_pin_one_100m_decay_horizon():
    S9B._driver.load_training_stack()
    phase_one = S9B._driver.parse_args(
        [
            "--target-environment-steps",
            "20000000",
            "--decay-environment-steps",
            "100000000",
        ]
    )
    assert (
        S9B._driver._config_for_new_run(phase_one).decay_environment_steps
        == 100_000_000
    )
    phase_two = S9B._driver.parse_args(
        [
            "--resume-from",
            "opening.checkpoint",
            "--target-environment-steps",
            "100000000",
            "--decay-environment-steps",
            "100000000",
        ]
    )
    assert phase_two.decay_environment_steps == 100_000_000
    armies = SimpleNamespace(shape=(1024,))
    session = SimpleNamespace(
        config=S9B._driver._config_for_new_run(phase_one),
        pool=SimpleNamespace(armies=armies),
        collector_state=SimpleNamespace(
            game_state=SimpleNamespace(armies=armies)
        ),
    )
    S9B._driver._validate_resume_options(phase_two, session)

    mismatched = S9B._driver.parse_args(
        [
            "--resume-from",
            "opening.checkpoint",
            "--target-environment-steps",
            "100000000",
            "--decay-environment-steps",
            "20000000",
        ]
    )
    with pytest.raises(ValueError, match="decay_environment_steps"):
        S9B._driver._validate_resume_options(mismatched, session)


def test_wrapper_changes_only_new_run_factory_and_restores_stage9(monkeypatch):
    original_driver = (
        S9B._driver.DEFAULT_CHECKPOINT,
        S9B._driver.DEFAULT_LOG_INTERVAL,
        S9B._driver.DEFAULT_CURRICULUM_FACTORY,
        S9B._driver.PROGRAM_NAME,
        S9B._driver.REQUIRED_CURRICULUM_STAGE,
        S9B._driver.REQUIRED_CURRICULUM_VALIDATOR,
    )

    def fake_driver_main(argv):
        assert argv == ["--target-updates", "1"]
        assert S9B._driver.DEFAULT_CHECKPOINT == S9B.DEFAULT_CHECKPOINT
        assert (
            S9B._driver.DEFAULT_CURRICULUM_FACTORY
            is S9B._default_curriculum_state
        )
        assert S9B._driver.PROGRAM_NAME == "stage9_bootstrap_train"
        assert S9B._driver.REQUIRED_CURRICULUM_STAGE == 9
        assert (
            S9B._driver.REQUIRED_CURRICULUM_VALIDATOR
            is S9B._validate_curriculum_state
        )
        return 79

    monkeypatch.setattr(S9B._driver, "main", fake_driver_main)
    assert S9B.main(["--target-updates", "1"]) == 79
    assert (
        S9B._driver.DEFAULT_CHECKPOINT,
        S9B._driver.DEFAULT_LOG_INTERVAL,
        S9B._driver.DEFAULT_CURRICULUM_FACTORY,
        S9B._driver.PROGRAM_NAME,
        S9B._driver.REQUIRED_CURRICULUM_STAGE,
        S9B._driver.REQUIRED_CURRICULUM_VALIDATOR,
    ) == original_driver
