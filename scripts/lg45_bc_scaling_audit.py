#!/usr/bin/env python3
"""Fixed-workload strong-scaling audit for the LG-45 production BC trainer.

Plan section 4 requires strong-scaling a fixed global workload before any
multi-GPU reservation: at least 80% throughput efficiency at four devices and
70% at eight, with loss-versus-samples curves agreeing across device counts.
This harness runs the production driver once per requested device count with
an identical global batch (per-device batch shrinks as devices grow), parses
the driver's digest-friendly health.jsonl, and emits one canonical-JSON
report with throughput, efficiency, data-wait, checkpoint overhead, curve
agreement, and pass/fail gates.

The harness never imports JAX and holds no model state; every measured number
comes from the audited driver's own health log.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

REPORT_FORMAT = "generals-bots.lg45-bc-scaling-audit"
REPORT_VERSION = 1
DEFAULT_DRIVER = ROOT / "scripts/lg45_train_bc_production.py"
SUPPORTED_DEVICE_COUNTS = (1, 2, 4, 8)
# Plan section 4: required strong-scaling efficiency by device count.
EFFICIENCY_GATES = {4: 0.80, 8: 0.70}
# Health fields the production driver guarantees on every step record.
# samples_per_second is the authoritative throughput (derived from
# step_seconds).  update_seconds is the synchronous dispatch portion of a
# pipelined loop with one-step-lagged diagnostics: it is reported but never
# interpreted as compute time.
REQUIRED_STEP_FIELDS = (
    "step",
    "samples_per_second",
    "step_seconds",
    "update_seconds",
    "materialize_wait_seconds",
    "checkpoint_seconds",
    "learning_rate",
    "loss_total",
)


class AuditError(RuntimeError):
    """The audit could not produce a trustworthy report."""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--driver",
        type=Path,
        default=DEFAULT_DRIVER,
        help="production BC driver script to audit",
    )
    parser.add_argument(
        "--device-counts",
        default="1,2,4",
        help="comma-separated device counts; 1 is the mandatory baseline",
    )
    parser.add_argument(
        "--global-batch-size",
        type=int,
        default=1024,
        help="fixed global samples per optimizer step across every run",
    )
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument(
        "--warmup-steps",
        type=int,
        default=20,
        help="leading step records discarded as compile/cache warmup",
    )
    parser.add_argument(
        "--curve-tolerance",
        type=float,
        default=0.05,
        help="maximum relative loss deviation versus the one-device curve",
    )
    parser.add_argument(
        "--driver-timeout-seconds",
        type=float,
        default=6.0 * 3600.0,
        help="hard wall-clock limit for one driver invocation",
    )
    parser.add_argument(
        "--driver-arg",
        action="append",
        default=[],
        metavar="ARG",
        help="extra argument passed through to every driver invocation "
        "(repeatable; use once per token)",
    )
    parser.add_argument(
        "--store-root",
        type=Path,
        default=None,
        help="shared sample-store root reused by every run so store "
        "materialization drops out of the scaling curve "
        "(default: OUT_DIR/store)",
    )
    return parser


def parse_device_counts(value: str) -> tuple[int, ...]:
    try:
        counts = tuple(int(item) for item in value.split(","))
    except ValueError as error:
        raise AuditError(f"device counts are not integers: {value!r}") from error
    if not counts or len(set(counts)) != len(counts) or list(counts) != sorted(counts):
        raise AuditError("device counts must be strictly increasing and nonempty")
    for count in counts:
        if count not in SUPPORTED_DEVICE_COUNTS:
            raise AuditError(
                f"device count {count} is outside {SUPPORTED_DEVICE_COUNTS}"
            )
    if counts[0] != 1:
        raise AuditError("the one-device baseline is mandatory for efficiency")
    return counts


def validate_args(args: argparse.Namespace) -> tuple[int, ...]:
    counts = parse_device_counts(args.device_counts)
    if args.global_batch_size <= 0:
        raise AuditError("--global-batch-size must be positive")
    for count in counts:
        if args.global_batch_size % count:
            raise AuditError(
                f"--global-batch-size must be divisible by device count {count}"
            )
    if args.steps <= 0:
        raise AuditError("--steps must be positive")
    if not 0 <= args.warmup_steps < args.steps:
        raise AuditError("--warmup-steps must lie in [0, steps)")
    if not math.isfinite(args.curve_tolerance) or args.curve_tolerance <= 0.0:
        raise AuditError("--curve-tolerance must be finite and positive")
    if (
        not math.isfinite(args.driver_timeout_seconds)
        or args.driver_timeout_seconds <= 0.0
    ):
        raise AuditError("--driver-timeout-seconds must be finite and positive")
    if args.driver.is_symlink() or not args.driver.is_file():
        raise AuditError(f"driver script is missing or symlinked: {args.driver}")
    return counts


def build_driver_command(
    args: argparse.Namespace, device_count: int, run_dir: Path, store_root: Path
) -> list[str]:
    """Assemble one driver invocation.

    This is the single place that knows the production driver's flag surface
    (frozen 2026-08-15); keep it aligned with
    scripts/lg45_train_bc_production.py.  The driver takes the GLOBAL batch
    and derives the per-device shard internally, so the same --batch-size is
    passed at every device count (fixed global workload).  One shared
    --store-root serves every run so store materialization cost drops out of
    the scaling curve; steady-state knobs (--store-workers,
    --assembly-threads, --prefetch-batches, --group-cache, split/plan/seed,
    cadence) ride through --driver-arg and must be held fixed across device
    counts by the caller.
    """

    command = [
        sys.executable,
        os.fspath(args.driver),
        "--out-dir",
        os.fspath(run_dir),
        "--steps",
        str(args.steps),
        "--require-device-count",
        str(device_count),
        "--batch-size",
        str(args.global_batch_size),
        "--store-root",
        os.fspath(store_root),
    ]
    command.extend(args.driver_arg)
    return command


def parse_health_records(path: Path) -> list[dict[str, Any]]:
    """Parse an append-only health log, rejecting torn or invalid records."""

    if path.is_symlink() or not path.is_file():
        raise AuditError(f"health log is missing or unsafe: {path}")
    payload = path.read_bytes()
    if not payload:
        raise AuditError(f"health log is empty: {path}")
    if not payload.endswith(b"\n"):
        raise AuditError(f"health log has a torn final record: {path}")
    records = []
    for line_number, line in enumerate(payload.decode("utf-8").splitlines(), 1):
        try:
            record = json.loads(line)
        except json.JSONDecodeError as error:
            raise AuditError(
                f"health log line {line_number} is not JSON: {path}"
            ) from error
        if type(record) is not dict or type(record.get("event")) is not str:
            raise AuditError(f"health log line {line_number} is not a record")
        records.append(record)
    return records


def extract_step_records(records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    steps = []
    previous = None
    for record in records:
        if record.get("event") != "step":
            continue
        for field in REQUIRED_STEP_FIELDS:
            value = record.get(field)
            if type(value) not in (int, float) or not math.isfinite(float(value)):
                raise AuditError(
                    f"step record is missing finite field {field!r}"
                )
        step = int(record["step"])
        if previous is not None and step <= previous:
            raise AuditError("health step records are not strictly increasing")
        previous = step
        steps.append(dict(record))
    if not steps:
        raise AuditError("health log contains no step records")
    return steps


def _median(values: Sequence[float]) -> float:
    return float(statistics.median(values))


def _quantile(values: Sequence[float], fraction: float) -> float:
    ordered = sorted(float(value) for value in values)
    if not ordered:
        raise AuditError("quantile of an empty sequence")
    position = fraction * (len(ordered) - 1)
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def steady_state_summary(
    steps: Sequence[Mapping[str, Any]], *, warmup_steps: int
) -> dict[str, Any]:
    """Summarize post-warmup throughput and overhead fractions.

    Throughput quantiles exclude steps that committed a checkpoint
    (checkpoint_seconds > 0), per the driver's guidance; overhead fractions
    are computed over total step_seconds of every steady step, because
    update_seconds in the pipelined loop is dispatch time only.
    """

    if warmup_steps >= len(steps):
        raise AuditError(
            f"warmup ({warmup_steps}) consumed every step record ({len(steps)})"
        )
    steady = steps[warmup_steps:]
    clean = [
        record for record in steady if float(record["checkpoint_seconds"]) <= 0.0
    ]
    if not clean:
        raise AuditError(
            "every steady step committed a checkpoint; loosen the cadence"
        )
    throughput = [float(record["samples_per_second"]) for record in clean]
    wait_seconds = [float(record["materialize_wait_seconds"]) for record in steady]
    checkpoint_seconds = [float(record["checkpoint_seconds"]) for record in steady]
    step_seconds = [float(record["step_seconds"]) for record in steady]
    total_step = sum(step_seconds)
    return {
        "steady_steps": len(steady),
        "checkpoint_steps_excluded": len(steady) - len(clean),
        "warmup_steps_discarded": warmup_steps,
        "samples_per_second_median": _median(throughput),
        "samples_per_second_p10": _quantile(throughput, 0.10),
        "samples_per_second_p90": _quantile(throughput, 0.90),
        "step_seconds_median": _median(step_seconds),
        "data_wait_seconds_median": _median(wait_seconds),
        "data_wait_fraction": (
            sum(wait_seconds) / total_step if total_step > 0.0 else 0.0
        ),
        "checkpoint_fraction": (
            sum(checkpoint_seconds) / total_step if total_step > 0.0 else 0.0
        ),
    }


def efficiency_table(
    summaries: Mapping[int, Mapping[str, Any]]
) -> list[dict[str, Any]]:
    """Strong-scaling efficiency of the fixed global workload versus 1 device."""

    if 1 not in summaries:
        raise AuditError("efficiency requires the one-device baseline")
    baseline = float(summaries[1]["samples_per_second_median"])
    if baseline <= 0.0:
        raise AuditError("baseline throughput must be positive")
    table = []
    for devices in sorted(summaries):
        throughput = float(summaries[devices]["samples_per_second_median"])
        table.append(
            {
                "devices": devices,
                "samples_per_second_median": throughput,
                "speedup": throughput / baseline,
                "efficiency": throughput / (devices * baseline),
            }
        )
    return table


def check_gates(table: Sequence[Mapping[str, Any]]) -> list[str]:
    """Return plan-section-4 gate failures for the device counts present."""

    failures = []
    for row in table:
        devices = int(row["devices"])
        required = EFFICIENCY_GATES.get(devices)
        if required is None:
            continue
        efficiency = float(row["efficiency"])
        if efficiency < required:
            failures.append(
                f"{devices}-device efficiency {efficiency:.3f} "
                f"is below the required {required:.2f}"
            )
    return failures


def loss_curves(
    step_records: Mapping[int, Sequence[Mapping[str, Any]]],
    *,
    warmup_steps: int,
) -> dict[int, dict[int, float]]:
    curves: dict[int, dict[int, float]] = {}
    for devices, steps in step_records.items():
        curve = {}
        for record in steps[warmup_steps:]:
            curve[int(record["step"])] = float(record["loss_total"])
        curves[devices] = curve
    return curves


def curve_agreement(
    curves: Mapping[int, Mapping[int, float]],
    *,
    tolerance: float,
    minimum_points: int = 8,
) -> dict[str, Any]:
    """Compare every loss curve against the one-device curve at matched steps.

    An identical global batch gives every run the same nominal optimization
    trajectory; residual deviation is floating-point reassociation across the
    device reduction, which must stay within the configured tolerance.
    """

    if 1 not in curves:
        raise AuditError("curve agreement requires the one-device baseline")
    baseline = curves[1]
    comparisons = []
    worst = 0.0
    for devices in sorted(curves):
        if devices == 1:
            continue
        matched = sorted(set(baseline) & set(curves[devices]))
        if len(matched) < minimum_points:
            raise AuditError(
                f"{devices}-device run shares only {len(matched)} matched steps "
                f"with the baseline; at least {minimum_points} are required"
            )
        deviations = []
        for step in matched:
            reference = baseline[step]
            other = curves[devices][step]
            scale = max(abs(reference), abs(other), 1.0e-8)
            deviations.append(abs(reference - other) / scale)
        maximum = max(deviations)
        worst = max(worst, maximum)
        comparisons.append(
            {
                "devices": devices,
                "matched_steps": len(matched),
                "max_relative_deviation": maximum,
                "median_relative_deviation": _median(deviations),
                "within_tolerance": maximum <= tolerance,
            }
        )
    return {
        "tolerance": tolerance,
        "comparisons": comparisons,
        "max_relative_deviation": worst,
        "within_tolerance": all(
            item["within_tolerance"] for item in comparisons
        )
        if comparisons
        else True,
    }


def _guard_fresh_output(path: Path) -> None:
    if os.path.lexists(os.fspath(path)):
        raise AuditError(f"fresh output already exists: {path}")


def _canonical_json(value: Any) -> bytes:
    return json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


def _write_report(path: Path, report: dict[str, Any]) -> dict[str, Any]:
    body = dict(report)
    body["report_sha256"] = hashlib.sha256(_canonical_json(body)).hexdigest()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("wb") as handle:
        handle.write(_canonical_json(body) + b"\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    return body


def run_driver(
    command: Sequence[str], *, timeout_seconds: float, log_path: Path
) -> dict[str, Any]:
    started = time.perf_counter()
    with log_path.open("wb") as handle:
        try:
            completed = subprocess.run(
                list(command),
                stdout=handle,
                stderr=subprocess.STDOUT,
                timeout=timeout_seconds,
                check=False,
            )
        except subprocess.TimeoutExpired as error:
            raise AuditError(
                f"driver exceeded {timeout_seconds:.0f}s: {' '.join(command)}"
            ) from error
    elapsed = time.perf_counter() - started
    if completed.returncode != 0:
        tail = log_path.read_bytes()[-2048:].decode("utf-8", "replace")
        raise AuditError(
            f"driver exited {completed.returncode}; log tail:\n{tail}"
        )
    return {"wall_seconds": elapsed, "returncode": completed.returncode}


def run_audit(args: argparse.Namespace) -> dict[str, Any]:
    counts = validate_args(args)
    _guard_fresh_output(args.out_dir)
    args.out_dir.mkdir(parents=True, exist_ok=False)
    store_root = (
        args.store_root if args.store_root is not None else args.out_dir / "store"
    )

    runs: dict[int, dict[str, Any]] = {}
    step_records: dict[int, list[dict[str, Any]]] = {}
    for devices in counts:
        run_dir = args.out_dir / f"devices-{devices}"
        command = build_driver_command(args, devices, run_dir, store_root)
        outcome = run_driver(
            command,
            timeout_seconds=args.driver_timeout_seconds,
            log_path=args.out_dir / f"devices-{devices}.log",
        )
        records = parse_health_records(run_dir / "health.jsonl")
        steps = extract_step_records(records)
        if len(steps) < args.steps:
            raise AuditError(
                f"{devices}-device run logged {len(steps)} step records, "
                f"expected at least {args.steps}"
            )
        step_records[devices] = steps
        runs[devices] = {
            "command": list(command),
            "wall_seconds": outcome["wall_seconds"],
            "per_device_batch_size": args.global_batch_size // devices,
            **steady_state_summary(steps, warmup_steps=args.warmup_steps),
        }

    table = efficiency_table(runs)
    gate_failures = check_gates(table)
    agreement = curve_agreement(
        loss_curves(step_records, warmup_steps=args.warmup_steps),
        tolerance=args.curve_tolerance,
    )
    if not agreement["within_tolerance"]:
        gate_failures.append(
            "loss curves deviate beyond the configured tolerance"
        )

    # A failed efficiency gate with a data-wait fraction well above the
    # baseline's usually means the host assembly pipeline saturated, not the
    # device step: raise --assembly-threads/--prefetch-batches and rerun
    # before concluding a scaling wall.
    notes = []
    baseline_wait = float(runs[1]["data_wait_fraction"])
    for row in table:
        devices = int(row["devices"])
        if devices == 1 or devices not in EFFICIENCY_GATES:
            continue
        wait = float(runs[devices]["data_wait_fraction"])
        if float(row["efficiency"]) < EFFICIENCY_GATES[devices] and (
            wait > max(2.0 * baseline_wait, 0.05)
        ):
            notes.append(
                f"{devices}-device data-wait fraction {wait:.3f} vs baseline "
                f"{baseline_wait:.3f}: host assembly likely saturated; raise "
                "--assembly-threads/--prefetch-batches before concluding a "
                "scaling wall"
            )

    report = {
        "format": REPORT_FORMAT,
        "version": REPORT_VERSION,
        "driver": os.fspath(args.driver),
        "device_counts": list(counts),
        "global_batch_size": args.global_batch_size,
        "steps": args.steps,
        "warmup_steps": args.warmup_steps,
        "runs": {str(devices): value for devices, value in runs.items()},
        "efficiency": table,
        "efficiency_gates": {
            str(devices): gate for devices, gate in EFFICIENCY_GATES.items()
        },
        "curve_agreement": agreement,
        "gate_failures": gate_failures,
        "passed": not gate_failures,
        "time_unix": time.time(),
    }
    return _write_report(args.out_dir / "scaling_audit.json", report)


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        report = run_audit(args)
    except AuditError as error:
        print(json.dumps({"event": "audit_error", "error": str(error)}))
        return 2
    print(
        json.dumps(
            {
                "event": "audit_complete",
                "passed": report["passed"],
                "gate_failures": report["gate_failures"],
                "efficiency": report["efficiency"],
                "report": os.fspath(args.out_dir / "scaling_audit.json"),
            },
            sort_keys=True,
        )
    )
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
