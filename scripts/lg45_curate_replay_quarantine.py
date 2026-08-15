#!/usr/bin/env python3
"""Emit a dry, candidate-only manifest for an authenticated replay quarantine."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Sequence


# Set these before NumPy or any LG45 module is imported.  The curator never
# needs JAX or a GPU and is capped at four logical CPUs.
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from training.lg45 import replay_quarantine_curation as C  # noqa: E402


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quarantine-root", required=True)
    parser.add_argument("--heldout-manifest", action="append", required=True)
    parser.add_argument("--out-manifest", required=True)
    parser.add_argument(
        "--workers",
        type=int,
        default=C.MAX_WORKERS,
        help="deep-validation worker processes, restricted to 1..4",
    )
    parser.add_argument(
        "--cpu-affinity",
        default="auto",
        help=(
            "comma/range CPU set such as 0-3; auto selects at most four "
            "currently allowed CPUs; current requires an existing <=4 CPU limit"
        ),
    )
    return parser


def _parse_affinity(value: str) -> set[int] | None:
    try:
        allowed = set(os.sched_getaffinity(0))
    except (AttributeError, OSError) as error:
        if value == "auto":
            return None
        raise C.ReplayCurationError("explicit CPU affinity is unsupported") from error
    if value == "current":
        if not allowed or len(allowed) > C.MAX_WORKERS:
            raise C.ReplayCurationError(
                "current affinity must already be restricted to one to four CPUs"
            )
        return None
    if value == "auto":
        return set(sorted(allowed)[: min(C.MAX_WORKERS, len(allowed))])
    selected: set[int] = set()
    for token in value.split(","):
        token = token.strip()
        if not token:
            raise C.ReplayCurationError("CPU affinity contains an empty token")
        if "-" in token:
            pieces = token.split("-", 1)
            try:
                start, stop = (int(item) for item in pieces)
            except ValueError as error:
                raise C.ReplayCurationError("CPU affinity range is invalid") from error
            if start < 0 or stop < start:
                raise C.ReplayCurationError("CPU affinity range is invalid")
            selected.update(range(start, stop + 1))
        else:
            try:
                selected.add(int(token))
            except ValueError as error:
                raise C.ReplayCurationError("CPU affinity ID is invalid") from error
    if not selected or len(selected) > C.MAX_WORKERS:
        raise C.ReplayCurationError("curator affinity must contain one to four CPUs")
    if not selected <= allowed:
        raise C.ReplayCurationError(
            f"requested CPU affinity is outside the allowed set: {sorted(selected - allowed)}"
        )
    return selected


def _guard_output(destination: Path, quarantine_root: Path) -> None:
    output = destination.resolve()
    quarantine = quarantine_root.resolve()
    if output == quarantine or quarantine in output.parents:
        raise C.ReplayCurationError(
            "dry curation manifest must be outside the immutable quarantine"
        )


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if not 1 <= args.workers <= C.MAX_WORKERS:
            raise C.ReplayCurationError(
                f"workers must be in 1..{C.MAX_WORKERS}"
            )
        affinity = _parse_affinity(args.cpu_affinity)
        if affinity is not None:
            os.sched_setaffinity(0, affinity)
        quarantine_root = Path(args.quarantine_root)
        destination = Path(args.out_manifest)
        _guard_output(destination, quarantine_root)
        manifest = C.curate_quarantine(
            quarantine_root,
            heldout_manifests=args.heldout_manifest,
            workers=args.workers,
        )
        file_sha256 = C.write_manifest_atomic(destination, manifest)
    except (OSError, ValueError, C.ReplayCurationError) as error:
        print(f"LG45 replay quarantine curation failed: {error}", file=sys.stderr)
        return 1
    summary = {
        "candidate_only": True,
        "counts": manifest["counts"],
        "gpu_visible": False,
        "manifest_file_sha256": file_sha256,
        "manifest_path": os.fspath(destination.resolve()),
        "manifest_sha256": manifest["manifest_sha256"],
        "origin_authenticated": False,
        "rights_authenticated": False,
        "training_use_authorized": False,
        "workers": args.workers,
    }
    print(json.dumps(summary, sort_keys=True, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
