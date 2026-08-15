from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from training.lg45 import network as N
from training.lg45 import parent_rollout_benchmark as B
from training.lg45 import parent_rollout_dynamic_benchmark as D

REPOSITORY = Path(__file__).resolve().parents[1]

def _fake_forward(inputs):
    del inputs
    return N.LG45Outputs(
        move_logits=jnp.zeros((8, 21, 21), jnp.float32),
        build_logits=jnp.zeros((21, 21), jnp.float32),
        type_logits=jnp.asarray((-20.0, -20.0, 20.0), jnp.float32),
        value_logits=jnp.zeros((128,), jnp.float32), value=jnp.float32(0.0))

@pytest.fixture(scope="module")
def fixture(tmp_path_factory):
    path = tmp_path_factory.mktemp("dynamic-parent") / "fixture"
    D.prepare_public_fixture(path, root=REPOSITORY,
        board_seeds=D.DEFAULT_BOARD_SEEDS, turns=3)
    return D.open_public_fixture(path)

def test_all_shapes_are_native_homogeneous_and_contract_bound(fixture):
    assert len(D.ALL_GRID_DIMS) == 16
    assert fixture.lanes == 16 and fixture.turns == 3
    order = np.arange(16, dtype=np.int32)
    for dims in D.ALL_GRID_DIMS:
        bucket = fixture.bucket(dims)
        frame = bucket.frame(0, order)
        assert frame.type_grid.shape == (16, *dims)
        assert frame.owner_grid.shape == (16, *dims)
        assert frame.army_grid.shape == (16, *dims)
    config = D.DynamicBenchmarkConfig("cpu", 16, 1, 1, 1)
    contract = D.bind_contract(config=config, fixture=fixture, root=REPOSITORY)
    assert contract["config_sha256"] == config.sha256
    assert contract["requirements"]["all_16_competition_shapes"] is True
    assert contract["requirements"]["homogeneous_shape_buckets_only"] is True
    assert contract["requirements"]["cross_shape_padding_or_reinterpretation"] is False
    assert contract["sealed_fixed_shape_baseline"]["file_sha256"] == D.FIXED_BASELINE_FILE_SHA256
    with pytest.raises(ValueError, match="B16"):
        D.DynamicBenchmarkConfig("cpu", 8, 1, 1, 1)
    with pytest.raises(ValueError, match="all 16"):
        D.DynamicBenchmarkConfig("cpu", 16, 1, 1, 1,
                                 grid_dims=D.ALL_GRID_DIMS[:-1])

def test_padded_or_reinterpreted_bucket_fails_closed(fixture):
    bucket = fixture.bucket((18, 18))
    arrays = dict(bucket.arrays)
    arrays["type_grid"] = np.pad(arrays["type_grid"], ((0, 0), (0, 0),
                                                        (0, 1), (0, 0)))
    bad = D.ShapeReplayBucket((18, 18), bucket.turns, bucket.lanes,
                              arrays, bucket.manifest)
    with pytest.raises(D.DynamicParentBenchmarkError, match="padded"):
        bad.frame(0, np.arange(16, dtype=np.int32))

def test_fixture_manifest_tampering_fails_closed(fixture, tmp_path):
    copied = tmp_path / "copied"
    shutil.copytree(fixture.path, copied)
    manifest = copied / "manifest.json"
    value = json.loads(manifest.read_bytes())
    value["cross_shape_padding_or_reinterpretation"] = True
    manifest.write_bytes(B.canonical_json(value) + b"\n")
    with pytest.raises(D.DynamicParentBenchmarkError, match="identity"):
        D.open_public_fixture(copied)

def test_fake_pipeline_exact_b1_b16_all_shapes_reset_and_swap(fixture):
    result = D.run_dynamic_benchmark(params=None, fixture=fixture,
        config=D.DynamicBenchmarkConfig("cpu", 16, 1, 1, 1),
        device=jax.devices("cpu")[0], forward_one=_fake_forward)
    assert result["shape_count"] == 16
    assert result["aggregate"]["all_action_and_carry_parity"] is True
    assert result["aggregate"]["illegal_actions"] == 0
    assert result["aggregate"]["nonfinite_outputs"] == 0
    assert [row["grid_dims"] for row in result["shape_rows"]] == [
        list(x) for x in D.ALL_GRID_DIMS]
    for row in result["shape_rows"]:
        assert row["native_grid_shape"] == row["grid_dims"]
        assert row["exact_action_parity"] is True
        assert row["exact_public_carry_parity"] is True
        for key in ("reference", "target"):
            parity = row[key]["parity"]
            assert parity["illegal_actions"] == parity["nonfinite_outputs"] == 0
            assert parity["reset_action_equal"] is True
            assert parity["reset_public_carry_equal"] is True
            assert parity["seat_swap_order_action_equal"] is True
            assert parity["seat_swap_order_public_carry_equal"] is True
    contract = D.bind_contract(config=D.DynamicBenchmarkConfig(
        "cpu", 16, 1, 1, 1), fixture=fixture, root=REPOSITORY)
    report = D.bind_report(contract=contract, runtime={"backend": "cpu"},
        parent=D.fixed_baseline_identity(REPOSITORY), benchmark=result,
        gpu_memory=None)
    assert D.validate_report(report) == report
    bad = json.loads(json.dumps(report)); bad["benchmark"]["shape_count"] = 15
    body = dict(bad); body.pop("report_sha256")
    bad["report_sha256"] = B.identity_sha256(body)
    with pytest.raises(D.DynamicParentBenchmarkError, match="report"):
        D.validate_report(bad)
    bad = json.loads(json.dumps(report))
    bad["benchmark"]["shape_rows"][3]["exact_action_parity"] = False
    body = dict(bad); body.pop("report_sha256")
    bad["report_sha256"] = B.identity_sha256(body)
    with pytest.raises(D.DynamicParentBenchmarkError, match="report"):
        D.validate_report(bad)

def test_gpu_dry_run_forces_cpu_before_jax_import(fixture):
    command = [sys.executable,
        os.fspath(REPOSITORY / "scripts/lg45_benchmark_parent_rollout_dynamic.py"),
        "run", "--fixture", os.fspath(fixture.path), "--platform", "gpu",
        "--target-batch-size", "16", "--warmup-updates", "1",
        "--measured-updates", "1", "--parity-updates", "1", "--dry-run"]
    env = dict(os.environ)
    env.update({"CUDA_VISIBLE_DEVICES": "0", "JAX_PLATFORMS": "cuda",
                "XLA_PYTHON_CLIENT_PREALLOCATE": "true"})
    completed = subprocess.run(command, cwd=REPOSITORY, env=env,
        check=True, capture_output=True, text=True, timeout=60)
    value = json.loads(completed.stdout)
    assert value["event"] == "dry-run"
    assert value["shape_count"] == 16
    assert value["effective_validation_platform"] == "cpu"
