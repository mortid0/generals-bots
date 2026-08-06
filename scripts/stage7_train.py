#!/usr/bin/env python3
"""Run the Stage 7 opening curriculum through the bounded PPO driver.

The durable locking, checkpoint, resume, and stopping semantics remain owned
by :mod:`scripts.stage6_train`; this entry point changes only the new-run
curriculum metadata and default artifact name.
"""
from __future__ import annotations

import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from scripts import stage6_train as _driver


DEFAULT_CHECKPOINT = Path("artifacts/checkpoints/stage7_latest.checkpoint")
DEFAULT_LOG_INTERVAL = 10


def _default_curriculum_state():
    # Import only after the driver's --platform override has been applied to
    # JAX in normal CLI use.
    from training import curriculum

    return curriculum.default_curriculum_state()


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
    _driver.PROGRAM_NAME = "stage7_train"
    _driver.REQUIRED_CURRICULUM_STAGE = 7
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
