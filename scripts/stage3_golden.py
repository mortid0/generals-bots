#!/usr/bin/env python3
"""Generate or verify the sparse-text Stage 3 actor parity fixture."""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from training import network as N  # noqa: E402
from training.actor_golden import (  # noqa: E402
    canonical_spec,
    materialize_golden,
    parse_golden,
    serialize_golden,
)

DEFAULT_OUTPUT = REPO_ROOT / "tests" / "goldens" / "stage3_actor_v1.txt"


def _digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def canonical_bytes() -> bytes:
    return serialize_golden(canonical_spec()).encode("ascii")


def verify_values(raw: bytes) -> None:
    text = raw.decode("ascii")
    spec = parse_golden(text)
    if serialize_golden(spec) != text:
        raise ValueError("Stage 3 golden is not in canonical form")
    values = materialize_golden(spec)
    actual = N.actor_forward(values.params, values.inputs)
    for name, observed, expected in zip(
        actual._fields, actual, values.expected
    ):
        np.testing.assert_array_equal(
            np.asarray(observed),
            np.asarray(expected),
            err_msg=f"Stage 3 golden output mismatch in {name}",
        )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="verify the committed fixture instead of updating it",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"fixture path (default: {DEFAULT_OUTPUT})",
    )
    args = parser.parse_args(argv)

    expected = canonical_bytes()
    if args.check:
        try:
            actual = args.output.read_bytes()
        except FileNotFoundError:
            print(f"missing Stage 3 golden: {args.output}", file=sys.stderr)
            return 1
        if actual != expected:
            print(
                f"stale Stage 3 golden: {args.output} "
                f"(actual sha256={_digest(actual)}, "
                f"expected sha256={_digest(expected)})",
                file=sys.stderr,
            )
            return 1
        verify_values(actual)
        action = "verified"
    else:
        verify_values(expected)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_bytes(expected)
        action = "wrote"

    print(f"{action} {args.output}")
    print(f"sha256={_digest(expected)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
