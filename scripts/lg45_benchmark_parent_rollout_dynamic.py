#!/usr/bin/env python3
"""Prepare and run the all-shape frozen LG-45 parent batching gate."""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

def parser():
    value = argparse.ArgumentParser(description=__doc__)
    commands = value.add_subparsers(dest="command", required=True)
    fixture = commands.add_parser("prepare-fixture")
    fixture.add_argument("--out-dir", type=Path, required=True)
    fixture.add_argument("--turns", type=int, required=True)
    fixture.add_argument("--board-seed", action="append", type=int, required=True)
    run = commands.add_parser("run")
    run.add_argument("--fixture", type=Path, required=True)
    run.add_argument("--platform", choices=("cpu", "gpu"), required=True)
    run.add_argument("--target-batch-size", type=int, choices=(16,), required=True)
    run.add_argument("--warmup-updates", type=int, required=True)
    run.add_argument("--measured-updates", type=int, required=True)
    run.add_argument("--parity-updates", type=int, required=True)
    run.add_argument("--out-report", type=Path)
    run.add_argument("--dry-run", action="store_true")
    return value

def _configure(requested, *, dry_run=False):
    if "jax" in sys.modules or "jaxlib" in sys.modules:
        raise RuntimeError("JAX imported before platform selection")
    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    effective = "cpu" if dry_run else requested
    if effective == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        os.environ["JAX_PLATFORMS"] = "cpu"
    else:
        os.environ["JAX_PLATFORMS"] = "cuda"

def _emit(value):
    print(json.dumps(value, allow_nan=False, ensure_ascii=True,
                     separators=(",", ":"), sort_keys=True), flush=True)

def _read_report(path, D, B):
    raw = path.read_bytes()
    value = json.loads(raw, parse_constant=lambda token: (_ for _ in ()).throw(
        D.DynamicParentBenchmarkError(f"invalid JSON constant {token}")))
    D.validate_report(value)
    if raw != B.canonical_json(value) + b"\n":
        raise D.DynamicParentBenchmarkError("report is not canonical")
    return value

def _prepare(args):
    _configure("cpu")
    from training.lg45 import parent_rollout_dynamic_benchmark as D
    from training.lg45 import parent_rollout_benchmark as B
    manifest = D.prepare_public_fixture(args.out_dir, root=ROOT,
        board_seeds=tuple(args.board_seed), turns=args.turns)
    reopened = D.open_public_fixture(args.out_dir)
    if reopened.sha256 != manifest["fixture_sha256"]:
        raise D.DynamicParentBenchmarkError("fixture reopen differs")
    _emit({"event": "fixture-complete", "path": os.fspath(reopened.path),
        "fixture_sha256": reopened.sha256,
        "manifest_file_sha256": B.file_sha256(reopened.path / "manifest.json"),
        "payload_sha256": reopened.manifest["payload_sha256"],
        "shape_count": len(D.ALL_GRID_DIMS), "turns": reopened.turns,
        "logical_sessions_per_shape": reopened.lanes})
    return 0

def _run(args):
    if args.dry_run and args.out_report is not None:
        raise ValueError("--dry-run does not accept --out-report")
    if not args.dry_run and args.out_report is None:
        raise ValueError("run requires --out-report")
    _configure(args.platform, dry_run=args.dry_run)
    from training.lg45 import parent_rollout_dynamic_benchmark as D
    from training.lg45 import parent_rollout_benchmark as B
    fixture = D.open_public_fixture(args.fixture)
    config = D.DynamicBenchmarkConfig(args.platform, args.target_batch_size,
        args.warmup_updates, args.measured_updates, args.parity_updates)
    contract = D.bind_contract(config=config, fixture=fixture, root=ROOT)
    if args.dry_run:
        _emit({"event": "dry-run", "config_sha256": config.sha256,
            "contract_sha256": contract["contract_sha256"],
            "fixture_sha256": fixture.sha256,
            "source_sha256": contract["source"]["source_sha256"],
            "parent_checkpoint_sha256": contract["parent"]["checkpoint_sha256"],
            "shape_count": len(D.ALL_GRID_DIMS),
            "effective_validation_platform": "cpu"})
        return 0
    monitor = B.GPUMemoryMonitor() if args.platform == "gpu" else None
    stopped = False
    try:
        if monitor is not None: monitor.start()
        params, _, parent, device = B.load_parent(ROOT, platform=args.platform)
        gc.collect()
        if monitor is not None: monitor.mark_inference()
        runtime = B.runtime_identity(args.platform, device)
        def progress(row):
            _emit({"event": "shape-complete", **row})
        benchmark = D.run_dynamic_benchmark(params=params, fixture=fixture,
            config=config, device=device, progress=progress)
        gpu_memory = None
        if monitor is not None:
            gpu_memory = monitor.stop(); stopped = True
        reopened = D.open_public_fixture(args.fixture)
        if D.bind_contract(config=config, fixture=reopened, root=ROOT) != contract:
            raise D.DynamicParentBenchmarkError("contract changed during run")
        report = D.bind_report(contract=contract, runtime=runtime, parent=parent,
            benchmark=benchmark, gpu_memory=gpu_memory)
        D.validate_report(report)
        B.write_json_atomic(args.out_report, report)
        if _read_report(args.out_report, D, B) != report:
            raise D.DynamicParentBenchmarkError("persisted report differs")
        aggregate = benchmark["aggregate"]
        _emit({"event": "complete", "path": os.fspath(args.out_report.resolve()),
            "report_sha256": report["report_sha256"],
            "contract_sha256": contract["contract_sha256"],
            "target_actor_replies_per_second": aggregate["target_actor_replies_per_second"],
            "target_speedup_vs_reference": aggregate["target_speedup_vs_reference"],
            "peak_inference_mib": None if gpu_memory is None else gpu_memory["peak_inference_mib"]})
        return 0
    finally:
        if monitor is not None and not stopped: monitor.stop()

def main(argv=None):
    args = parser().parse_args(argv)
    return _prepare(args) if args.command == "prepare-fixture" else _run(args)

if __name__ == "__main__":
    raise SystemExit(main())
