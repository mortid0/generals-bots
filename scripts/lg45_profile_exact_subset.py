"""Profile exact-subset certificate coverage/cost without publishing labels."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from training.lg45 import corpus_v2_exact_subset_oracle as X
from training.lg45 import corpus_v2_oracle_profiler as O


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--board-archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start-sequence", type=int, default=0)
    parser.add_argument("--stop-sequence", type=int)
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
    contract = O.build_contract(
        args.source_root,
        args.board_archive,
        start_sequence=args.start_sequence,
        stop_sequence=args.stop_sequence,
        workers=args.workers,
        reserved_cpus=args.reserved_cpus,
        max_inflight=args.max_inflight,
        oracle_config=config,
    )
    if args.dry_run:
        print(json.dumps({"dry_run": True, "contract": contract}, sort_keys=True))
        return 0
    manifest = O.profile_exact_subset(
        args.source_root,
        args.board_archive,
        args.output,
        start_sequence=args.start_sequence,
        stop_sequence=args.stop_sequence,
        workers=args.workers,
        reserved_cpus=args.reserved_cpus,
        max_inflight=args.max_inflight,
        oracle_config=config,
        resume=args.resume,
    )
    print(json.dumps({"event": "complete", "manifest": manifest}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
