#!/usr/bin/env python3
"""Profile bounded public threat witnesses on authenticated shard zero."""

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
sys.path.insert(0, os.fspath(ROOT))

from training.lg45 import corpus_v2_threat_profiler as P  # noqa: E402
from training.lg45 import corpus_v2_threat_witness as T  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-targets-per-phase", type=int, default=2)
    parser.add_argument("--max-initial-worlds", type=int, default=32)
    parser.add_argument("--max-transition-nodes-per-step", type=int, default=1024)
    parser.add_argument("--max-frontier", type=int, default=32)
    parser.add_argument("--hostile-action-branch", type=int, default=16)
    parser.add_argument("--horizon", type=int, default=4)
    parser.add_argument("--max-route-candidates", type=int, default=128)
    parser.add_argument("--lower-positive-count", type=int, default=7884)
    parser.add_argument("--lower-denominator", type=int, default=16078)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    try:
        config = T.ThreatSearchConfig(
            max_initial_worlds=args.max_initial_worlds,
            max_transition_nodes_per_step=args.max_transition_nodes_per_step,
            max_frontier=args.max_frontier,
            hostile_action_branch=args.hostile_action_branch,
            horizon=args.horizon,
            max_route_candidates=args.max_route_candidates,
        )
        report = P.profile_shard0(
            args.source_root,
            args.output,
            config=config,
            workers=args.workers,
            max_targets_per_phase=args.max_targets_per_phase,
            lower_positive_count=args.lower_positive_count,
            lower_denominator=args.lower_denominator,
            dry_run=args.dry_run,
            resume=args.resume,
        )
    except (OSError, ValueError, P.ThreatProfileError, T.ThreatWitnessError) as error:
        print(f"LG45 threat-witness profile failed: {error}", file=sys.stderr)
        return 1
    if args.dry_run:
        print(json.dumps({"dry_run": True, **report}, sort_keys=True))
    else:
        print(
            json.dumps(
                {
                    "complete": True,
                    "output": os.fspath(args.output.resolve()),
                    "report_sha256": report["report_sha256"],
                    "shard_decisive_floor": report["shard_decisive_floor"],
                },
                sort_keys=True,
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
