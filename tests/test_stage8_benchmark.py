"""Regression coverage for the real Stage 8 benchmark surface."""

import argparse
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import stage8_benchmark as B


def test_stage8_benchmark_defaults_to_mature_reservoir_cost():
    args = B.parse_args([])

    assert args.batch_size == B.DEFAULT_BATCH_SIZE
    assert args.rollout_length == B.DEFAULT_ROLLOUT_LENGTH
    assert args.reservoir_fill == "capacity"


def test_stage8_benchmark_can_measure_only_the_seeded_reservoir():
    args = B.parse_args(["--reservoir-fill", "seeded", "--samples", "2"])

    assert args.reservoir_fill == "seeded"
    assert args.samples == 2


def test_stage8_benchmark_shape_checks_competition_coverage_and_minibatches():
    args = B.parse_args(
        [
            "--batch-size",
            "16",
            "--rollout-length",
            "1",
            "--num-minibatches",
            "8",
        ]
    )
    assert B._validate_shape(args) == 32

    with pytest.raises(ValueError, match="16 competition"):
        B._validate_shape(
            argparse.Namespace(
                batch_size=17, rollout_length=1, num_minibatches=1
            )
        )

    with pytest.raises(ValueError, match="divide evenly"):
        B._validate_shape(
            argparse.Namespace(
                batch_size=16, rollout_length=1, num_minibatches=3
            )
        )


def test_capacity_fill_repeats_whole_context_without_losing_counters(
    monkeypatch,
):
    @dataclass(frozen=True)
    class Snapshot:
        state: dict

    @dataclass(frozen=True)
    class Reservoir:
        snapshot: Snapshot
        eligible_seen: int
        injected_lanes: int = 0
        discarded_attributions: int = 0

        @property
        def size(self):
            return int(self.snapshot.state["value"].shape[0])

    @dataclass(frozen=True)
    class Session:
        build_reservoir: Reservoir
        curriculum_state: dict
        pool: object = None
        env: object = None

    config = SimpleNamespace(capacity=5)
    validations = []
    fake_build_reservoir = SimpleNamespace(
        config_from_curriculum_state=lambda _state: config,
        validate_reservoir=lambda reservoir, *_args: validations.append(
            reservoir
        ),
    )
    fake_collector = SimpleNamespace(
        resume=lambda snapshot, *_args: snapshot.state,
        _validate_collector_state=lambda state: int(
            state["value"].shape[0]
        ),
    )
    monkeypatch.setattr(B.T, "BR", fake_build_reservoir)
    monkeypatch.setattr(B.T, "R", fake_collector)

    session = Session(
        build_reservoir=Reservoir(
            snapshot=Snapshot(
                state={"value": np.asarray([10, 20], dtype=np.int32)}
            ),
            eligible_seen=2,
            injected_lanes=3,
            discarded_attributions=7,
        ),
        curriculum_state={},
    )
    filled = B._saturate_reservoir(session)

    np.testing.assert_array_equal(
        filled.build_reservoir.snapshot.state["value"],
        np.asarray([10, 20, 10, 20, 10], dtype=np.int32),
    )
    assert filled.build_reservoir.eligible_seen == 5
    assert filled.build_reservoir.injected_lanes == 3
    assert filled.build_reservoir.discarded_attributions == 7
    assert validations == [filled.build_reservoir]
