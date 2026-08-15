#!/usr/bin/env python3
"""Run one production-bound, engineering-only H4 witness interval pilot."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import resource
import sys
import time
from typing import Sequence


# This bounded integration is deliberately CPU-only.  Set these before JAX or
# NumPy enters the process; the artifact records the exact source/runtime.
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["JAX_PLATFORMS"] = "cpu"
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=1")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, os.fspath(ROOT))

import jax  # noqa: E402

from training.lg45 import corpus_format as CF  # noqa: E402
from training.lg45 import corpus_v2_production_witness as V  # noqa: E402
from training.lg45 import production_rollout_orchestrator as O  # noqa: E402


ARCHIVE_NAME = "production-bound-witness-interval.npz"
REPORT_NAME = "report.json"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--resume", action="store_true")
    return parser


def _prepare_root(path: Path, *, resume: bool) -> Path:
    unresolved = Path(path)
    if unresolved.is_symlink():
        raise V.ProductionWitnessError("output root cannot be a symlink")
    if resume:
        if not unresolved.is_dir():
            raise V.ProductionWitnessError("resume output root is not a directory")
    else:
        if unresolved.exists():
            raise V.ProductionWitnessError("fresh output root already exists")
        unresolved.mkdir(parents=True, exist_ok=False)
    root = unresolved.resolve()
    allowed = {ARCHIVE_NAME, REPORT_NAME}
    unexpected = sorted(path.name for path in root.iterdir() if path.name not in allowed)
    if unexpected:
        raise V.ProductionWitnessError(
            f"output root contains unexpected members: {unexpected}"
        )
    return root


def _affinity() -> list[int]:
    try:
        value = sorted(os.sched_getaffinity(0))
    except (AttributeError, OSError) as error:
        raise V.ProductionWitnessError("CPU affinity cannot be authenticated") from error
    if not value:
        raise V.ProductionWitnessError("CPU affinity is empty")
    return value


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    started = time.monotonic()
    try:
        if jax.default_backend() != "cpu" or jax.device_count() != 1:
            raise V.ProductionWitnessError(
                "pilot requires exactly one forced CPU JAX device"
            )
        root = _prepare_root(Path(args.output_root), resume=args.resume)
        archive_path = root / ARCHIVE_NAME
        report_path = root / REPORT_NAME
        if report_path.exists() and not archive_path.exists():
            raise V.ProductionWitnessError("report exists without its archive")

        manifest = O.build_production_rollout_manifest(V.TARGET_ACTOR_TURNS)
        source = V.materialize_production_group(manifest)
        result = V.write_pilot_archive(
            archive_path,
            source,
            resume=archive_path.exists(),
        )
        if report_path.exists():
            report = V.validate_pilot_report(
                CF.load_json(report_path), result, source
            )
        else:
            runtime = {
                "board_generation_seconds": source.board_generation_seconds,
                "cpu_affinity": _affinity(),
                "jax_backend": jax.default_backend(),
                "jax_device_count": jax.device_count(),
                "max_rss_kib": int(
                    resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                ),
                "wall_seconds": time.monotonic() - started,
            }
            report = V.build_pilot_report(result, source, runtime=runtime)
            CF.write_json_atomic(report_path, report, replace=False)
            V.validate_pilot_report(CF.load_json(report_path), result, source)
        if set(path.name for path in root.iterdir()) != {ARCHIVE_NAME, REPORT_NAME}:
            raise V.ProductionWitnessError("completed output inventory is not exact")
    except (
        CF.CollisionError,
        CF.CorpusFormatError,
        O.ProductionRolloutContractError,
        OSError,
        TypeError,
        ValueError,
        V.ProductionWitnessError,
    ) as error:
        print(f"LG45 production witness pilot failed: {error}", file=sys.stderr)
        return 1

    summary = {
        "archive_path": os.fspath(archive_path),
        "archive_sha256": result["archive_sha256"],
        "board_materialization_bound": True,
        "engineering_nonadmissible": True,
        "interval_summary": result["profile"].summary,
        "report_file_sha256": CF.file_sha256(report_path),
        "report_path": os.fspath(report_path),
        "report_sha256": report["report_sha256"],
        "resumed": bool(args.resume),
        "source_binding_sha256": source.binding_sha256,
    }
    print(json.dumps(summary, sort_keys=True, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
