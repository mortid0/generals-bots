from __future__ import annotations

import os

import numpy as np
import pytest

from scripts import lg45_train_bc as T
from training.lg45.replay import EpochPlan


def test_source_identity_binds_model_config_and_trainer():
    identity = T.source_identity()
    assert "configs/lg45/model.json" in identity["files"]
    assert "scripts/lg45_train_bc.py" in identity["files"]
    assert len(identity["source_sha256"]) == 64


def test_fresh_output_guard_rejects_collisions_and_symlink_ancestors(tmp_path):
    target = tmp_path / "fresh"
    assert T.guard_fresh_output(target) == target
    target.mkdir()
    with pytest.raises(FileExistsError, match="already exists"):
        T.guard_fresh_output(target)

    real = tmp_path / "real"
    real.mkdir()
    link = tmp_path / "linked"
    link.symlink_to(real, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        T.guard_fresh_output(link / "run")


def test_fresh_cli_rejects_nonbootstrap_depth():
    parser = T.build_parser()
    args = parser.parse_args(
        ["--out-dir", os.fspath("/tmp/lg45-unused"), "--active-depth", "7"]
    )
    with pytest.raises(SystemExit):
        T._validate_args(parser, args)


def test_runtime_requirements_fail_closed():
    report = {
        "backend": "gpu",
        "devices": [
            {
                "id": 0,
                "platform": "gpu",
                "kind": "NVIDIA GeForce RTX 3090",
                "bytes_limit": 100,
                "bytes_in_use": 0,
            }
        ],
    }
    valid = {
        "device_count": 1,
        "device_kind": "NVIDIA GeForce RTX 3090",
        "minimum_device_memory_bytes": 100,
    }
    T._enforce_runtime_requirements(report, valid)

    with pytest.raises(RuntimeError, match="accelerator"):
        T._enforce_runtime_requirements(report, {**valid, "device_count": 2})
    with pytest.raises(RuntimeError, match="device kind"):
        T._enforce_runtime_requirements(report, {**valid, "device_kind": "H100"})
    with pytest.raises(RuntimeError, match="byte limit"):
        T._enforce_runtime_requirements(
            report, {**valid, "minimum_device_memory_bytes": 101}
        )


def test_cli_rejects_invalid_wall_checkpoint_cadence():
    parser = T.build_parser()
    args = parser.parse_args(
        [
            "--out-dir",
            os.fspath("/tmp/lg45-unused"),
            "--checkpoint-every-seconds",
            "0",
        ]
    )
    with pytest.raises(SystemExit):
        T._validate_args(parser, args)


def test_epoch_plan_health_exposes_total_build_schedule():
    plan = EpochPlan(
        epoch=0,
        sample_indices=np.arange(10, dtype=np.int64),
        symmetries=np.zeros((10,), np.uint8),
        phases=np.repeat(np.arange(5, dtype=np.uint8), 2),
        is_build=np.asarray([True] + [False] * 9),
        sha256="a" * 64,
    )
    health = T._plan_health(plan, ((0, 1),) * 5)
    assert health["epoch_plan_samples"] == 10
    assert health["epoch_plan_build_count"] == 1
    assert health["epoch_plan_build_fraction"] == pytest.approx(0.1)
    assert health["epoch_plan_phase_counts"] == [2] * 5
