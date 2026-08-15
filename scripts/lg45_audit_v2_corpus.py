#!/usr/bin/env python3
"""Read-only recurring QA entry point for LG-45 production-v2 corpora."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Sequence


# The auditor is NumPy-only.  Pin common numerical runtimes before importing
# the corpus modules so a QA invocation cannot contend with the 3090 trainer.
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

from training.lg45 import corpus_format as CF  # noqa: E402
from training.lg45 import corpus_v2_quality as Q  # noqa: E402


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Authenticate LG45 source/compaction/publisher/board roots and emit "
            "one immutable digest-bound CPU-only QA report. Repeat all four root "
            "options in the same order for a multi-split final audit."
        )
    )
    parser.add_argument("--source-root", action="append", required=True)
    parser.add_argument("--compaction-root", action="append", required=True)
    parser.add_argument("--publisher-root", action="append", required=True)
    parser.add_argument("--board-root", action="append", required=True)
    parser.add_argument("--heldout-manifest", action="append", required=True)
    parser.add_argument("--mode", choices=sorted(Q.REPORT_MODES), required=True)
    parser.add_argument("--shard-index", type=int)
    parser.add_argument("--start-shard", type=int, default=0)
    parser.add_argument("--behavior-registry-sha256")
    parser.add_argument("--prior-report")
    parser.add_argument("--prior-report-file-sha256")
    parser.add_argument(
        "--cpu-affinity",
        default="auto",
        help=(
            "comma/range CPU set (for example 0-3), 'auto' for the first two "
            "currently allowed CPUs, or 'current' only when already limited "
            "to <=4 CPUs"
        ),
    )
    parser.add_argument("--out-report", required=True)
    return parser


def _parse_affinity(value: str) -> set[int] | None:
    try:
        allowed = set(os.sched_getaffinity(0))
    except (AttributeError, OSError) as error:
        if value == "auto":
            return None
        raise Q.CorpusQualityError("explicit CPU affinity is unsupported") from error
    if value == "current":
        if not allowed or len(allowed) > 4:
            raise Q.CorpusQualityError(
                "current affinity must already be restricted to one to four logical CPUs"
            )
        return None
    if value == "auto":
        return set(sorted(allowed)[: min(2, len(allowed))])
    selected: set[int] = set()
    for token in value.split(","):
        token = token.strip()
        if not token:
            raise Q.CorpusQualityError("CPU affinity contains an empty token")
        if "-" in token:
            pieces = token.split("-", 1)
            try:
                start, stop = (int(item) for item in pieces)
            except ValueError as error:
                raise Q.CorpusQualityError("CPU affinity range is invalid") from error
            if start < 0 or stop < start:
                raise Q.CorpusQualityError("CPU affinity range is invalid")
            selected.update(range(start, stop + 1))
        else:
            try:
                selected.add(int(token))
            except ValueError as error:
                raise Q.CorpusQualityError("CPU affinity ID is invalid") from error
    if not selected or len(selected) > 4:
        raise Q.CorpusQualityError("auditor affinity must contain one to four logical CPUs")
    if not selected <= allowed:
        raise Q.CorpusQualityError(
            f"requested CPU affinity is outside the allowed set: {sorted(selected - allowed)}"
        )
    return selected


def _pipelines(args: argparse.Namespace) -> tuple[Q.PipelinePaths, ...]:
    roots: Sequence[Sequence[str]] = (
        args.source_root,
        args.compaction_root,
        args.publisher_root,
        args.board_root,
    )
    lengths = {len(values) for values in roots}
    if len(lengths) != 1:
        raise Q.CorpusQualityError(
            "source/compaction/publisher/board root counts must be equal"
        )
    return tuple(
        Q.PipelinePaths.from_values(source, compaction, publisher, board)
        for source, compaction, publisher, board in zip(*roots, strict=True)
    )


def _prior(args: argparse.Namespace) -> dict | None:
    if args.prior_report is None:
        if args.prior_report_file_sha256 is not None:
            raise Q.CorpusQualityError(
                "prior-report-file-sha256 requires --prior-report"
            )
        return None
    path = Path(args.prior_report).resolve(strict=True)
    if not path.is_file() or path.is_symlink():
        raise Q.CorpusQualityError("prior QA report is not a regular file")
    if args.prior_report_file_sha256 is not None:
        expected = args.prior_report_file_sha256
        if CF.SHA256_RE.fullmatch(expected) is None:
            raise Q.CorpusQualityError("prior report file SHA-256 is invalid")
        if CF.file_sha256(path) != expected:
            raise Q.CorpusQualityError("prior report file SHA-256 mismatch")
    return Q.validate_report(CF.load_json(path))


def _guard_output(path: Path, pipelines: Sequence[Q.PipelinePaths]) -> None:
    resolved = path.resolve()
    for pipeline in pipelines:
        for root in (
            pipeline.source_root,
            pipeline.compaction_root,
            pipeline.publisher_root,
            pipeline.board_root,
        ):
            if resolved == root or root in resolved.parents:
                raise Q.CorpusQualityError(
                    "QA report must be outside every audited corpus root"
                )


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        selected_affinity = _parse_affinity(args.cpu_affinity)
        if selected_affinity is not None:
            os.sched_setaffinity(0, selected_affinity)
        pipelines = _pipelines(args)
        destination = Path(args.out_report)
        _guard_output(destination, pipelines)
        prior = _prior(args)
        report = Q.audit_corpus(
            pipelines,
            heldout_manifests=args.heldout_manifest,
            mode=args.mode,
            shard_index=args.shard_index,
            start_shard=args.start_shard,
            behavior_registry_sha256=args.behavior_registry_sha256,
            prior_report=prior,
        )
        file_sha = Q.write_report_atomic(destination, report)
    except (OSError, ValueError, Q.CorpusQualityError) as error:
        print(f"lg45 corpus QA setup failed: {error}", file=sys.stderr)
        return 1
    summary = {
        "admitted": report["admission"]["admitted"],
        "integrity_passed": report["integrity_passed"],
        "quality_passed": report["quality_passed"],
        "report_file_sha256": file_sha,
        "report_path": str(destination.resolve()),
        "report_sha256": report["report_sha256"],
    }
    print(json.dumps(summary, sort_keys=True, separators=(",", ":")))
    if not report["integrity_passed"] or not report["quality_passed"]:
        return 2
    if args.mode == "final" and not report["admission"]["admitted"]:
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
