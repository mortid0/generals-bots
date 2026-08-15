#!/usr/bin/env python3
"""Emit a local-only, non-authorizing replay provenance candidate report."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Sequence

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from training.lg45 import corpus_format as CF  # noqa: E402
from training.lg45 import replay_quarantine_provenance as P  # noqa: E402


MAX_CPUS = 4


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quarantine-root", required=True)
    parser.add_argument("--curation-manifest", required=True)
    parser.add_argument("--acquisition-script", required=True)
    parser.add_argument("--live-catalog", required=True)
    parser.add_argument("--sprint-catalog", required=True)
    parser.add_argument("--acquisition-session-log", required=True)
    parser.add_argument("--out-report", required=True)
    parser.add_argument("--cpu-affinity", default="auto", help="CPU set such as 0-3; auto selects at most four allowed CPUs")
    return parser


def _parse_affinity(value: str) -> set[int] | None:
    try:
        allowed = set(os.sched_getaffinity(0))
    except (AttributeError, OSError) as error:
        if value == "auto":
            return None
        raise P.ReplayProvenanceError("explicit CPU affinity is unsupported") from error
    if value == "current":
        if not allowed or len(allowed) > MAX_CPUS:
            raise P.ReplayProvenanceError("current affinity must already be restricted to one to four CPUs")
        return None
    if value == "auto":
        return set(sorted(allowed)[: min(MAX_CPUS, len(allowed))])
    selected: set[int] = set()
    for token in value.split(","):
        token = token.strip()
        if not token:
            raise P.ReplayProvenanceError("CPU affinity contains an empty token")
        if "-" in token:
            pieces = token.split("-", 1)
            try:
                start, stop = (int(item) for item in pieces)
            except ValueError as error:
                raise P.ReplayProvenanceError("CPU affinity range is invalid") from error
            if start < 0 or stop < start:
                raise P.ReplayProvenanceError("CPU affinity range is invalid")
            selected.update(range(start, stop + 1))
        else:
            try:
                selected.add(int(token))
            except ValueError as error:
                raise P.ReplayProvenanceError("CPU affinity ID is invalid") from error
    if not selected or len(selected) > MAX_CPUS:
        raise P.ReplayProvenanceError("affinity must contain one to four CPUs")
    if not selected <= allowed:
        raise P.ReplayProvenanceError("requested affinity is outside the allowed set")
    return selected


def _guard_output(destination: Path, quarantine_root: Path, inputs: Sequence[Path]) -> None:
    output = destination.resolve()
    quarantine = quarantine_root.resolve()
    if output == quarantine or quarantine in output.parents:
        raise P.ReplayProvenanceError("provenance report must be outside quarantine")
    if output in {path.resolve() for path in inputs}:
        raise P.ReplayProvenanceError("provenance report cannot overwrite evidence")


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    inputs = [Path(args.curation_manifest), Path(args.acquisition_script), Path(args.live_catalog), Path(args.sprint_catalog), Path(args.acquisition_session_log)]
    try:
        affinity = _parse_affinity(args.cpu_affinity)
        if affinity is not None:
            os.sched_setaffinity(0, affinity)
        quarantine = Path(args.quarantine_root)
        destination = Path(args.out_report)
        _guard_output(destination, quarantine, inputs)
        curation_sha_before = CF.file_sha256(inputs[0])
        report = P.build_report(
            quarantine,
            curation_manifest=inputs[0],
            acquisition_script=inputs[1],
            live_catalog=inputs[2],
            sprint_catalog=inputs[3],
            acquisition_session_log=inputs[4],
            verify_local_source_bytes=True,
        )
        file_sha256 = P.write_report_atomic(destination, report)
        if CF.file_sha256(inputs[0]) != curation_sha_before:
            raise P.ReplayProvenanceError("curation manifest changed during audit")
    except (OSError, ValueError, P.ReplayProvenanceError) as error:
        print(f"LG45 replay provenance audit failed: {error}", file=sys.stderr)
        return 1
    summary = {
        "candidate_only": True,
        "gpu_visible": False,
        "origin_authenticated": False,
        "report_file_sha256": file_sha256,
        "report_path": os.fspath(destination.resolve()),
        "report_sha256": report["report_sha256"],
        "rights_authenticated": False,
        "source_aliases": sum(row["alias_count"] for row in report["sources"]),
        "training_use_authorized": False,
    }
    print(json.dumps(summary, sort_keys=True, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
