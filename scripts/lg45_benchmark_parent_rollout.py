#!/usr/bin/env python3
"""Prepare and benchmark the frozen LG-45 parent on tiny public replays."""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
from pathlib import Path
from typing import Sequence


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    fixture = commands.add_parser("prepare-fixture")
    fixture.add_argument("--out-dir", type=Path, required=True)
    fixture.add_argument("--turns", type=int, required=True)
    fixture.add_argument("--board-seed", action="append", type=int, required=True)

    run = commands.add_parser("run")
    run.add_argument("--fixture", type=Path, required=True)
    run.add_argument("--platform", choices=("cpu", "gpu"), required=True)
    run.add_argument("--batch-size", type=int, choices=(1, 2, 4, 8, 16), required=True)
    run.add_argument("--warmup-updates", type=int, required=True)
    run.add_argument("--measured-updates", type=int, required=True)
    run.add_argument("--parity-updates", type=int, default=2)
    run.add_argument("--out-report", type=Path)
    run.add_argument("--dry-run", action="store_true")

    compare = commands.add_parser("compare")
    compare.add_argument("--report", type=Path, action="append", required=True)
    compare.add_argument("--out-report", type=Path, required=True)
    return parser


def _configure_platform(platform: str) -> None:
    if "jax" in sys.modules or "jaxlib" in sys.modules:
        raise RuntimeError("JAX was imported before platform selection")
    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    if platform == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        os.environ["JAX_PLATFORMS"] = "cpu"
    else:
        os.environ["JAX_PLATFORMS"] = "cuda"


def _emit(value) -> None:
    print(
        json.dumps(
            value,
            allow_nan=False,
            ensure_ascii=True,
            separators=(",", ":"),
            sort_keys=True,
        ),
        flush=True,
    )


def _read_report(path: Path, B):
    value = json.loads(
        path.read_bytes(),
        parse_constant=lambda token: (_ for _ in ()).throw(
            B.ParentRolloutBenchmarkError(f"invalid JSON constant {token}")
        ),
    )
    checked = B.validate_report(value)
    if path.read_bytes() != B.canonical_json(checked) + b"\n":
        raise B.ParentRolloutBenchmarkError(f"report is not canonical: {path}")
    return checked


def _prepare(args) -> int:
    _configure_platform("cpu")
    from training.lg45 import parent_rollout_benchmark as B

    manifest = B.prepare_public_fixture(
        args.out_dir,
        root=ROOT,
        board_seeds=tuple(args.board_seed),
        turns=args.turns,
    )
    reopened = B.open_public_fixture(args.out_dir)
    if reopened.sha256 != manifest["fixture_sha256"]:
        raise B.ParentRolloutBenchmarkError("fixture reopen identity differs")
    _emit(
        {
            "event": "fixture-complete",
            "path": os.fspath(reopened.path),
            "fixture_sha256": reopened.sha256,
            "manifest_file_sha256": B.file_sha256(reopened.path / "manifest.json"),
            "payload_sha256": reopened.manifest["payload_sha256"],
            "turns": reopened.turns,
            "logical_sessions": reopened.lanes,
        }
    )
    return 0


def _run(args) -> int:
    if args.dry_run:
        if args.out_report is not None:
            raise ValueError("--dry-run does not accept --out-report")
    elif args.out_report is None:
        raise ValueError("run requires --out-report unless --dry-run is set")
    _configure_platform(args.platform)
    from training.lg45 import parent_rollout_benchmark as B

    fixture = B.open_public_fixture(args.fixture)
    config = B.BenchmarkConfig(
        platform=args.platform,
        batch_size=args.batch_size,
        warmup_updates=args.warmup_updates,
        measured_updates=args.measured_updates,
        parity_updates=args.parity_updates,
    )
    contract = B.bind_contract(config=config, fixture=fixture, root=ROOT)
    if args.dry_run:
        _emit(
            {
                "event": "dry-run",
                "contract_sha256": contract["contract_sha256"],
                "config_sha256": config.sha256,
                "fixture_sha256": fixture.sha256,
                "source_sha256": contract["source"]["source_sha256"],
                "parent_checkpoint_sha256": contract["parent"]["checkpoint_sha256"],
            }
        )
        return 0

    monitor = B.GPUMemoryMonitor() if args.platform == "gpu" else None
    monitor_stopped = False
    try:
        if monitor is not None:
            monitor.start()
        params, _, parent, device = B.load_parent(ROOT, platform=args.platform)
        gc.collect()
        if monitor is not None:
            monitor.mark_inference()
        runtime = B.runtime_identity(args.platform, device)
        result = B.run_benchmark(
            params=params,
            fixture=fixture,
            config=config,
            device=device,
        )
        gpu_memory = None
        if monitor is not None:
            gpu_memory = monitor.stop()
            monitor_stopped = True

        reopened = B.open_public_fixture(args.fixture)
        rebound = B.bind_contract(config=config, fixture=reopened, root=ROOT)
        if rebound != contract:
            raise B.ParentRolloutBenchmarkError(
                "benchmark contract changed during execution"
            )
        report = B.bind_report(
            contract=contract,
            runtime=runtime,
            parent=parent,
            benchmark=result,
            gpu_memory=gpu_memory,
        )
        B.validate_report(report)
        B.write_json_atomic(args.out_report, report)
        persisted = _read_report(args.out_report, B)
        if persisted != report:
            raise B.ParentRolloutBenchmarkError("persisted report differs")
        _emit(
            {
                "event": "complete",
                "path": os.fspath(args.out_report.resolve()),
                "report_sha256": report["report_sha256"],
                "contract_sha256": contract["contract_sha256"],
                "batch_size": config.batch_size,
                "platform": config.platform,
                "actor_replies_per_second": result["steady"][
                    "actor_replies_per_second"
                ],
                "peak_inference_mib": (
                    None
                    if gpu_memory is None
                    else gpu_memory["peak_inference_mib"]
                ),
            }
        )
        return 0
    finally:
        if monitor is not None and not monitor_stopped:
            monitor.stop()


def _compare(args) -> int:
    _configure_platform("cpu")
    from training.lg45 import parent_rollout_benchmark as B

    reports = [_read_report(path, B) for path in args.report]
    comparison = B.compare_reports(reports)
    B.write_json_atomic(args.out_report, comparison)
    _emit(
        {
            "event": "comparison-complete",
            "path": os.fspath(args.out_report.resolve()),
            "comparison_sha256": comparison["comparison_sha256"],
            "all_action_and_carry_parity": comparison[
                "all_action_and_carry_parity"
            ],
        }
    )
    return 0 if comparison["all_action_and_carry_parity"] else 2


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "prepare-fixture":
        return _prepare(args)
    if args.command == "run":
        return _run(args)
    if args.command == "compare":
        return _compare(args)
    raise AssertionError("unreachable command")


if __name__ == "__main__":
    raise SystemExit(main())
