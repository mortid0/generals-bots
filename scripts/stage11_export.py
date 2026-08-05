#!/usr/bin/env python3
"""Export a canonical base-checkpoint actor for the Stage 11 C++ target."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import jax.random as jrandom


REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from training import actor_export as AE  # noqa: E402
from training import checkpoint as K  # noqa: E402
from training import network as N  # noqa: E402


def _fixture_seed(raw: str) -> int:
    try:
        seed = int(raw)
    except ValueError as error:
        raise argparse.ArgumentTypeError("fixture seed must be an integer") from error
    if not 0 <= seed <= 0xFFFFFFFF:
        raise argparse.ArgumentTypeError("fixture seed must lie in 0..4294967295")
    return seed


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--checkpoint",
        type=Path,
        help=(
            "canonical base training.checkpoint to validate and export; "
            "Stage 10 envelopes must first be exported to canonical base format"
        ),
    )
    source.add_argument(
        "--fixture-seed",
        type=_fixture_seed,
        help=(
            "TESTING ONLY: explicitly export deterministic initialized actor "
            "parameters instead of loading a trained checkpoint"
        ),
    )
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="destination actor binary (written atomically)",
    )
    return parser


def main(argv=None) -> int:
    args = _parser().parse_args(argv)
    if args.checkpoint is not None:
        checkpoint = K.load_checkpoint(args.checkpoint)
        actor_params = checkpoint.learner_state.actor_params
        source = {"kind": "checkpoint", "path": str(args.checkpoint)}
    else:
        actor_params = N.init_actor(jrandom.PRNGKey(args.fixture_seed))
        source = {"kind": "fixture_seed", "seed": args.fixture_seed}

    exported = AE.save_actor_export(args.output, actor_params)
    report = {
        "format": "generals-bots-actor",
        "format_version": exported.metadata.format_version,
        "output": str(args.output),
        "file_nbytes": args.output.stat().st_size,
        "sha256": exported.sha256,
        "tensor_count": exported.metadata.tensor_count,
        "parameter_count": exported.metadata.parameter_count,
        "source": source,
    }
    print(json.dumps(report, allow_nan=False, separators=(",", ":"), sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, TypeError, ValueError) as error:
        print(f"stage11_export: {error}", file=sys.stderr)
        raise SystemExit(1) from error
