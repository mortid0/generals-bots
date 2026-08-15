from __future__ import annotations

import json
import os
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from training.lg45 import network as N
from training.lg45 import parent_rollout_benchmark as B


REPOSITORY = Path(__file__).resolve().parents[1]
RUN_REAL = os.environ.get("LG45_PARENT_BENCHMARK_INTEGRATION") == "1"
REAL = pytest.mark.skipif(
    not RUN_REAL,
    reason="set LG45_PARENT_BENCHMARK_INTEGRATION=1 for exact parent CPU parity",
)


def _fake_forward(inputs):
    del inputs
    return N.LG45Outputs(
        move_logits=jnp.zeros((8, 21, 21), jnp.float32),
        build_logits=jnp.zeros((21, 21), jnp.float32),
        type_logits=jnp.asarray((-20.0, -20.0, 20.0), jnp.float32),
        value_logits=jnp.zeros((128,), jnp.float32),
        value=jnp.float32(0.0),
    )


def _fixture(tmp_path: Path, *, seeds=(17,), turns=3):
    path = tmp_path / "fixture"
    B.prepare_public_fixture(
        path,
        root=REPOSITORY,
        board_seeds=seeds,
        turns=turns,
    )
    return B.open_public_fixture(path)


def test_config_and_fixture_bind_exact_matched_member_seat_swap(tmp_path):
    fixture = _fixture(tmp_path)
    assert fixture.turns == 3 and fixture.lanes == 4
    assert fixture.manifest["lane_factorization"] == {
        "boards": 1,
        "matched_members": 2,
        "policy_slots": 2,
        "formula": "seat=policy_slot-xor-matched_member",
    }
    assert fixture.arrays["seat"].tolist() == [0, 1, 1, 0]
    assert fixture.arrays["build_member"].tolist() == [0, 0, 1, 1]
    assert fixture.arrays["policy_slot"].tolist() == [0, 1, 0, 1]
    assert np.array_equal(
        fixture.arrays["turn"],
        np.broadcast_to(np.arange(3, dtype=np.int32)[:, None], (3, 4)),
    )
    config = B.BenchmarkConfig("cpu", 2, 1, 1, 1)
    contract = B.bind_contract(config=config, fixture=fixture, root=REPOSITORY)
    assert contract["config_sha256"] == config.sha256
    assert contract["fixture"]["logical_sessions"] == 4
    assert contract["parent"]["checkpoint_sha256"] == (
        "fdbebdd29460b6d7c9138abf460c5dbb3d5bc80192865e5bc2859994b4f2c353"
    )
    assert contract["requirements"]["production_generation"] is False
    with pytest.raises(B.ParentRolloutBenchmarkError, match="divide"):
        B.bind_contract(
            config=B.BenchmarkConfig("cpu", 8, 1, 1, 1),
            fixture=fixture,
            root=REPOSITORY,
        )


def test_fixture_payload_or_source_tampering_fails_closed(tmp_path):
    fixture = _fixture(tmp_path)
    manifest_path = fixture.path / "manifest.json"
    value = json.loads(manifest_path.read_bytes())
    value["turns"] = 4
    manifest_path.write_bytes(B.canonical_json(value) + b"\n")
    with pytest.raises(B.ParentRolloutBenchmarkError, match="identity"):
        B.open_public_fixture(fixture.path)


def test_fake_public_pipeline_is_exact_across_b1_b2_b4_reset_and_swap(tmp_path):
    fixture = _fixture(tmp_path)
    results = []
    for batch_size in (1, 2, 4):
        config = B.BenchmarkConfig("cpu", batch_size, 1, 1, 1)
        results.append(
            B.run_benchmark(
                params=None,
                fixture=fixture,
                config=config,
                device=jax.devices("cpu")[0],
                forward_one=_fake_forward,
            )
        )
    parity = [item["parity"] for item in results]
    assert len({item["action_sha256"] for item in parity}) == 1
    assert len({item["final_public_carry_sha256"] for item in parity}) == 1
    for item in parity:
        assert item["illegal_actions"] == 0
        assert item["nonfinite_outputs"] == 0
        assert item["reset_action_equal"] is True
        assert item["reset_public_carry_equal"] is True
        assert item["seat_swap_order_action_equal"] is True
        assert item["seat_swap_order_public_carry_equal"] is True


def test_report_comparison_is_digest_bound_and_rejects_parity_mismatch(tmp_path):
    fixture = _fixture(tmp_path)
    source = B.source_identity(REPOSITORY)
    parent = B.parent_identity(REPOSITORY)
    reports = []
    for batch_size in (1, 2):
        config = B.BenchmarkConfig("cpu", batch_size, 1, 1, 1)
        contract = B.bind_contract(config=config, fixture=fixture, root=REPOSITORY)
        result = B.run_benchmark(
            params=None,
            fixture=fixture,
            config=config,
            device=jax.devices("cpu")[0],
            forward_one=_fake_forward,
        )
        reports.append(
            B.bind_report(
                contract=contract,
                runtime={"backend": "cpu"},
                parent=parent,
                benchmark=result,
                gpu_memory=None,
            )
        )
    comparison = B.compare_reports(reports)
    assert comparison["source"] == source
    assert comparison["all_action_and_carry_parity"] is True
    bad = json.loads(json.dumps(reports[1]))
    bad["benchmark"]["parity"]["action_sha256"] = "0" * 64
    body = dict(bad)
    body.pop("report_sha256")
    bad["report_sha256"] = B.identity_sha256(body)
    comparison = B.compare_reports((reports[0], bad))
    assert comparison["all_action_and_carry_parity"] is False


def test_gpu_monitor_accepts_and_records_only_own_starting_pid(monkeypatch):
    pid = os.getpid()
    monkeypatch.setattr(B, "_query_gpu_processes", lambda: {pid: 321})
    monitor = B.GPUMemoryMonitor(interval_seconds=60.0)
    monitor.start()
    assert monitor._records[0][1] == {pid: 321}
    monitor.mark_inference()
    result = monitor.stop()
    assert result["observed_pids"] == [pid]
    assert result["peak_end_to_end_mib"] == 321
    assert result["peak_inference_mib"] == 321
    assert result["foreign_gpu_pids"] == []


def test_gpu_monitor_rejects_foreign_starting_pid(monkeypatch):
    pid = os.getpid()
    monkeypatch.setattr(
        B,
        "_query_gpu_processes",
        lambda: {pid: 321, pid + 10_000: 654},
    )
    monitor = B.GPUMemoryMonitor(interval_seconds=60.0)
    with pytest.raises(B.ParentRolloutBenchmarkError, match=str(pid + 10_000)):
        monitor.start()
    assert monitor._records == []


@REAL
def test_real_parent_cpu_b1_b2_action_carry_parity(tmp_path):
    fixture = _fixture(tmp_path)
    params, _, parent, device = B.load_parent(REPOSITORY, platform="cpu")
    results = []
    for batch_size in (1, 2):
        result = B.run_benchmark(
            params=params,
            fixture=fixture,
            config=B.BenchmarkConfig("cpu", batch_size, 1, 1, 1),
            device=device,
        )
        results.append(result)
        assert result["parity"]["illegal_actions"] == 0
        assert result["parity"]["nonfinite_outputs"] == 0
    assert results[0]["parity"]["action_sha256"] == results[1]["parity"][
        "action_sha256"
    ]
    assert results[0]["parity"]["final_public_carry_sha256"] == results[1][
        "parity"
    ]["final_public_carry_sha256"]
    assert parent["checkpoint_step"] == 32_768
