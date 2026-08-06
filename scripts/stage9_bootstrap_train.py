#!/usr/bin/env python3
"""Run one Stage 9 session with the full Stage 7 opening bootstrap."""
from __future__ import annotations

import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from scripts import stage6_train as _driver


DEFAULT_CHECKPOINT = Path(
    "artifacts/checkpoints/stage9_bootstrap_latest.checkpoint"
)
DEFAULT_LOG_INTERVAL = 10


def _default_curriculum_state():
    """Compose all Stage 7--9 sources without flattening the opening schedule."""
    from training import curriculum as CU
    from training import deathtouch_reservoir as DR

    return DR.default_stage9_curriculum_state(
        CU.config_from_curriculum_state(CU.default_curriculum_state())
    )


def _validate_curriculum_state(value) -> None:
    if value != _default_curriculum_state():
        raise ValueError(
            "stage9_bootstrap_train requires a checkpoint from the canonical "
            "Stage 7 opening-bootstrap lineage"
        )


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
    _driver.PROGRAM_NAME = "stage9_bootstrap_train"
    _driver.REQUIRED_CURRICULUM_STAGE = 9
    _driver.REQUIRED_CURRICULUM_VALIDATOR = _validate_curriculum_state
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
