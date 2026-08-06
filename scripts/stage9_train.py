#!/usr/bin/env python3
"""Run the Stage 9 deathtouch curriculum through the bounded PPO driver."""
from __future__ import annotations

import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from scripts import stage6_train as _driver


DEFAULT_CHECKPOINT = Path("artifacts/checkpoints/stage9_latest.checkpoint")
DEFAULT_LOG_INTERVAL = 10


def _default_curriculum_state():
    """Retain mature opening/build sources and add the 750..850 source."""
    from training import curriculum
    from training import deathtouch_reservoir

    opening = curriculum.OpeningCurriculumConfig(
        opening_probability_initial=0.0,
        opening_probability_final=0.0,
        opening_heavy_environment_steps=0,
        transition_environment_steps=1,
        pbrs_scale_initial=0.10,
        pbrs_scale_final=0.10,
    )
    return deathtouch_reservoir.default_stage9_curriculum_state(opening)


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
    _driver.PROGRAM_NAME = "stage9_train"
    _driver.REQUIRED_CURRICULUM_STAGE = 9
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
