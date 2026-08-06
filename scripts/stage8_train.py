#!/usr/bin/env python3
"""Run the Stage 8 build curriculum through the bounded PPO driver."""
from __future__ import annotations

import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from scripts import stage6_train as _driver


DEFAULT_CHECKPOINT = Path("artifacts/checkpoints/stage8_latest.checkpoint")
DEFAULT_LOG_INTERVAL = 10


def _default_curriculum_state():
    # Stage 8 samples full games. The Stage 7 PBRS machinery remains active at
    # its terminal scale, but opening-only truncations are disabled.
    from training import build_reservoir
    from training import curriculum

    opening = curriculum.OpeningCurriculumConfig(
        opening_probability_initial=0.0,
        opening_probability_final=0.0,
        opening_heavy_environment_steps=0,
        transition_environment_steps=1,
        pbrs_scale_initial=0.10,
        pbrs_scale_final=0.10,
    )
    return build_reservoir.default_stage8_curriculum_state(opening)


def main(argv=None) -> int:
    previous = (
        _driver.DEFAULT_CHECKPOINT,
        _driver.DEFAULT_LOG_INTERVAL,
        _driver.DEFAULT_CURRICULUM_FACTORY,
        _driver.PROGRAM_NAME,
        _driver.REQUIRED_CURRICULUM_STAGE,
        _driver.REQUIRED_CURRICULUM_VALIDATOR,
    )
    _driver.DEFAULT_CHECKPOINT = DEFAULT_CHECKPOINT
    _driver.DEFAULT_LOG_INTERVAL = DEFAULT_LOG_INTERVAL
    _driver.DEFAULT_CURRICULUM_FACTORY = _default_curriculum_state
    _driver.PROGRAM_NAME = "stage8_train"
    _driver.REQUIRED_CURRICULUM_STAGE = 8
    _driver.REQUIRED_CURRICULUM_VALIDATOR = None
    try:
        return _driver.main(argv)
    finally:
        (
            _driver.DEFAULT_CHECKPOINT,
            _driver.DEFAULT_LOG_INTERVAL,
            _driver.DEFAULT_CURRICULUM_FACTORY,
            _driver.PROGRAM_NAME,
            _driver.REQUIRED_CURRICULUM_STAGE,
            _driver.REQUIRED_CURRICULUM_VALIDATOR,
        ) = previous


if __name__ == "__main__":
    raise SystemExit(main())
