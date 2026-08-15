#!/usr/bin/env python3
"""Profile honest recoverability intervals without writing corpus labels."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys


os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from training.lg45 import corpus_v2_exact_subset_oracle as X  # noqa: E402
from training.lg45 import corpus_v2_interval_profiler as I  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--board-archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source-sequence", type=int, default=0)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--reserved-cpus", type=int, default=0)
    parser.add_argument("--max-inflight", type=int, default=24)
    parser.add_argument("--horizon", type=int, default=4)
    parser.add_argument("--max-transitions-per-certificate", type=int, default=128)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    config = X.ExactSubsetConfig(
        horizon=args.horizon,
        max_transitions_per_certificate=args.max_transitions_per_certificate,
    )
    contract = I.build_contract(
        args.source_root,
        args.board_archive,
        source_sequence=args.source_sequence,
        workers=args.workers,
        reserved_cpus=args.reserved_cpus,
        max_inflight=args.max_inflight,
        oracle_config=config,
    )
    if args.dry_run:
        print(json.dumps({"dry_run": True, "contract": contract}, sort_keys=True))
        return 0
    report = I.profile_interval_shard(
        args.source_root,
        args.board_archive,
        args.output,
        source_sequence=args.source_sequence,
        workers=args.workers,
        reserved_cpus=args.reserved_cpus,
        max_inflight=args.max_inflight,
        oracle_config=config,
        resume=args.resume,
    )
    print(json.dumps({"event": "complete", "report": report}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
