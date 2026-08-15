from __future__ import annotations

import argparse
import json
import os
import textwrap
from pathlib import Path

import pytest

from scripts import lg45_bc_scaling_audit as SA


def test_device_count_parsing_is_fail_closed():
    assert SA.parse_device_counts("1,2,4") == (1, 2, 4)
    with pytest.raises(SA.AuditError, match="baseline"):
        SA.parse_device_counts("2,4")
    with pytest.raises(SA.AuditError, match="increasing"):
        SA.parse_device_counts("1,4,2")
    with pytest.raises(SA.AuditError, match="outside"):
        SA.parse_device_counts("1,3")
    with pytest.raises(SA.AuditError, match="integers"):
        SA.parse_device_counts("1,two")


def _health_line(
    step: int, throughput: float, loss: float, *, checkpoint_seconds: float = 0.0
) -> str:
    return json.dumps(
        {
            "event": "step",
            "step": step,
            "samples_per_second": throughput,
            "step_seconds": 0.5 + checkpoint_seconds,
            "update_seconds": 0.05,
            "materialize_wait_seconds": 0.05,
            "checkpoint_seconds": checkpoint_seconds,
            "learning_rate": 1.0e-4,
            "loss_total": loss,
        }
    )


def test_health_parsing_rejects_torn_and_invalid_logs(tmp_path):
    torn = tmp_path / "torn.jsonl"
    torn.write_bytes(b'{"event":"step"}\n{"event":"st')
    with pytest.raises(SA.AuditError, match="torn"):
        SA.parse_health_records(torn)

    invalid = tmp_path / "invalid.jsonl"
    invalid.write_bytes(b"not json\n")
    with pytest.raises(SA.AuditError, match="not JSON"):
        SA.parse_health_records(invalid)

    missing = tmp_path / "missing.jsonl"
    missing.write_text(
        json.dumps({"event": "step", "step": 1, "samples_per_second": 1.0})
        + "\n"
    )
    with pytest.raises(SA.AuditError, match="finite field"):
        SA.extract_step_records(SA.parse_health_records(missing))

    backwards = tmp_path / "backwards.jsonl"
    backwards.write_text(
        _health_line(2, 10.0, 1.0) + "\n" + _health_line(1, 10.0, 1.0) + "\n"
    )
    with pytest.raises(SA.AuditError, match="increasing"):
        SA.extract_step_records(SA.parse_health_records(backwards))


def test_steady_state_summary_discards_warmup_and_checkpoint_steps(tmp_path):
    path = tmp_path / "health.jsonl"
    lines = [_health_line(0, 1.0, 9.0)]  # warmup outlier
    lines += [_health_line(step, 100.0 + step % 2, 1.0) for step in range(1, 11)]
    # A checkpoint step reports depressed throughput; the median must exclude
    # it while the checkpoint fraction still accounts for it.
    lines.append(_health_line(11, 20.0, 1.0, checkpoint_seconds=2.0))
    path.write_text("\n".join(lines) + "\n")
    steps = SA.extract_step_records(SA.parse_health_records(path))
    summary = SA.steady_state_summary(steps, warmup_steps=1)
    assert summary["steady_steps"] == 11
    assert summary["checkpoint_steps_excluded"] == 1
    assert 100.0 <= summary["samples_per_second_median"] <= 101.0
    total_step_seconds = 10 * 0.5 + 2.5
    assert summary["data_wait_fraction"] == pytest.approx(
        (11 * 0.05) / total_step_seconds, rel=1.0e-6
    )
    assert summary["checkpoint_fraction"] == pytest.approx(
        2.0 / total_step_seconds, rel=1.0e-6
    )
    with pytest.raises(SA.AuditError, match="warmup"):
        SA.steady_state_summary(steps, warmup_steps=len(steps))


def test_efficiency_table_and_plan_gates():
    summaries = {
        1: {"samples_per_second_median": 1000.0},
        4: {"samples_per_second_median": 3400.0},
        8: {"samples_per_second_median": 5200.0},
    }
    table = SA.efficiency_table(summaries)
    by_devices = {row["devices"]: row for row in table}
    assert by_devices[4]["efficiency"] == pytest.approx(0.85)
    assert by_devices[8]["efficiency"] == pytest.approx(0.65)
    failures = SA.check_gates(table)
    assert len(failures) == 1 and "8-device" in failures[0]

    with pytest.raises(SA.AuditError, match="baseline"):
        SA.efficiency_table({4: {"samples_per_second_median": 1.0}})


def test_curve_agreement_matches_and_flags_divergence():
    baseline = {step: 1.0 / (1 + step) for step in range(20)}
    close = {step: value * 1.001 for step, value in baseline.items()}
    far = {step: value * 1.5 for step, value in baseline.items()}
    result = SA.curve_agreement(
        {1: baseline, 2: close}, tolerance=0.05
    )
    assert result["within_tolerance"]
    result = SA.curve_agreement({1: baseline, 4: far}, tolerance=0.05)
    assert not result["within_tolerance"]
    with pytest.raises(SA.AuditError, match="matched steps"):
        SA.curve_agreement(
            {1: baseline, 2: {99: 1.0}}, tolerance=0.05
        )


STUB_DRIVER = textwrap.dedent(
    """
    import argparse, json, os, sys
    from pathlib import Path

    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--require-device-count", type=int, required=True)
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--store-root", type=Path, required=True)
    args = parser.parse_args()

    if args.batch_size % args.require_device_count:
        raise SystemExit("global batch must divide by device count")

    efficiency = {
        1: 1.0,
        2: float(os.environ.get("STUB_EFF_2", "0.95")),
        4: float(os.environ.get("STUB_EFF_4", "0.90")),
        8: float(os.environ.get("STUB_EFF_8", "0.75")),
    }[args.require_device_count]
    base = 1000.0
    throughput = base * args.require_device_count * efficiency
    jitter = float(os.environ.get("STUB_LOSS_JITTER", "0.0"))

    # The shared store must be reused across every device count.
    args.store_root.mkdir(parents=True, exist_ok=True)
    marker = args.store_root / "store_users.txt"
    with marker.open("a") as handle:
        handle.write(f"{args.require_device_count}\\n")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / "health.jsonl").open("w") as handle:
        handle.write(json.dumps({"event": "start"}) + "\\n")
        for step in range(1, args.steps + 1):
            loss = 2.0 / (1.0 + 0.01 * step)
            if args.require_device_count != 1:
                loss *= 1.0 + jitter
            checkpoint_seconds = 3.0 if step % 25 == 0 else 0.0
            handle.write(json.dumps({
                "event": "step",
                "step": step,
                "samples_per_second": (
                    throughput * (0.2 if checkpoint_seconds else 1.0)
                ),
                "step_seconds": 0.4 + checkpoint_seconds,
                "update_seconds": 0.02,
                "materialize_wait_seconds": 0.01,
                "checkpoint_seconds": checkpoint_seconds,
                "learning_rate": 1e-4,
                "loss_total": loss,
            }) + "\\n")
        handle.write(json.dumps({"event": "complete"}) + "\\n")
    print(json.dumps({"event": "complete"}))
    """
).strip()


def _audit_args(tmp_path: Path, stub: Path, **overrides) -> argparse.Namespace:
    values = {
        "out_dir": tmp_path / "audit",
        "driver": stub,
        "device_counts": "1,2,4",
        "global_batch_size": 64,
        "steps": 40,
        "warmup_steps": 5,
        "curve_tolerance": 0.05,
        "driver_timeout_seconds": 120.0,
        "driver_arg": [],
        "store_root": None,
    }
    values.update(overrides)
    return argparse.Namespace(**values)


def _write_stub(tmp_path: Path) -> Path:
    stub = tmp_path / "stub_driver.py"
    stub.write_text(STUB_DRIVER)
    return stub


def test_end_to_end_audit_passes_and_reports(tmp_path, monkeypatch):
    stub = _write_stub(tmp_path)
    monkeypatch.setenv("STUB_EFF_4", "0.90")
    report = SA.run_audit(_audit_args(tmp_path, stub))
    assert report["passed"] and report["gate_failures"] == []
    by_devices = {row["devices"]: row for row in report["efficiency"]}
    assert by_devices[4]["efficiency"] == pytest.approx(0.90, rel=1.0e-6)
    assert report["curve_agreement"]["within_tolerance"]
    # Every run shared one store root, and checkpoint steps were excluded.
    users = (tmp_path / "audit" / "store" / "store_users.txt").read_text()
    assert users.splitlines() == ["1", "2", "4"]
    assert report["runs"]["1"]["checkpoint_steps_excluded"] == 1
    written = json.loads(
        (tmp_path / "audit" / "scaling_audit.json").read_text()
    )
    assert written["report_sha256"] == report["report_sha256"]
    # Fresh-output guard on rerun.
    with pytest.raises(SA.AuditError, match="already exists"):
        SA.run_audit(_audit_args(tmp_path, stub))


def test_end_to_end_audit_fails_efficiency_gate(tmp_path, monkeypatch):
    stub = _write_stub(tmp_path)
    monkeypatch.setenv("STUB_EFF_4", "0.60")
    report = SA.run_audit(
        _audit_args(tmp_path, stub, out_dir=tmp_path / "audit-fail")
    )
    assert not report["passed"]
    assert any("4-device" in failure for failure in report["gate_failures"])


def test_end_to_end_audit_fails_curve_gate(tmp_path, monkeypatch):
    stub = _write_stub(tmp_path)
    monkeypatch.setenv("STUB_EFF_4", "0.90")
    monkeypatch.setenv("STUB_LOSS_JITTER", "0.25")
    report = SA.run_audit(
        _audit_args(tmp_path, stub, out_dir=tmp_path / "audit-curve")
    )
    assert not report["passed"]
    assert any("curve" in failure for failure in report["gate_failures"])


def test_main_exit_codes(tmp_path, monkeypatch):
    stub = _write_stub(tmp_path)
    monkeypatch.setenv("STUB_EFF_4", "0.90")
    monkeypatch.delenv("STUB_LOSS_JITTER", raising=False)
    assert (
        SA.main(
            [
                "--out-dir",
                os.fspath(tmp_path / "main-pass"),
                "--driver",
                os.fspath(stub),
                "--device-counts",
                "1,2,4",
                "--global-batch-size",
                "64",
                "--steps",
                "40",
                "--warmup-steps",
                "5",
            ]
        )
        == 0
    )
    monkeypatch.setenv("STUB_EFF_4", "0.10")
    assert (
        SA.main(
            [
                "--out-dir",
                os.fspath(tmp_path / "main-fail"),
                "--driver",
                os.fspath(stub),
                "--device-counts",
                "1,2,4",
                "--global-batch-size",
                "64",
                "--steps",
                "40",
                "--warmup-steps",
                "5",
            ]
        )
        == 1
    )
