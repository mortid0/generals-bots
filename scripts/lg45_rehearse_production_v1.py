#!/usr/bin/env python3
"""Run exactly one bounded, nonproduction production-v1 policy rehearsal."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from training.lg45 import production_rollout_rehearsal as R  # noqa: E402


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-turns", type=int, default=R.DEFAULT_MAX_TURNS)
    parser.add_argument(
        "--cpu-workers",
        type=int,
        choices=R.CPU_WORKER_CHOICES,
        default=R.DEFAULT_CPU_WORKERS,
    )
    parser.add_argument(
        "--max-inflight-waves",
        type=int,
        choices=range(1, R.MAX_INFLIGHT_WAVES + 1),
        default=R.DEFAULT_MAX_INFLIGHT_WAVES,
    )
    parser.add_argument(
        "--confirm-single-rehearsal",
        action="store_true",
        help="required guard; never authorizes corpus or 5M generation",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="resume only an authenticated incomplete artifact at a wave boundary",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if not args.confirm_single_rehearsal:
        raise R.ProductionRehearsalError(
            "--confirm-single-rehearsal is required"
        )
    report = R.run_rehearsal(
        REPOSITORY_ROOT,
        args.output,
        max_turns=args.max_turns,
        cpu_workers=args.cpu_workers,
        max_inflight_waves=args.max_inflight_waves,
        resume=args.resume,
    )
    print(
        json.dumps(
            {
                "event": "bounded_rehearsal_complete",
                "five_million_decision": report["five_million_decision"],
                "go_for_bulk_generation": False,
                "output": str(args.output.resolve()),
                "report_sha256": report["report_sha256"],
            },
            allow_nan=False,
            separators=(",", ":"),
            sort_keys=True,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except R.ProductionRehearsalError as error:
        print(f"production-v1 rehearsal failed: {error}", file=sys.stderr)
        raise SystemExit(78) from error
