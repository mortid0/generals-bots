#!/usr/bin/env python3
"""Print the authoritative LG family parameter and MAC ledgers."""

from __future__ import annotations

import argparse
import json

from training.lg45.spec import DEFAULT_SPEC


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--blocks", type=int, choices=range(1, 12), default=11)
    args = parser.parse_args()
    payload = {
        "global_blocks": args.blocks,
        "tokens": DEFAULT_SPEC.tokens,
        "parameter_count": DEFAULT_SPEC.parameter_count(global_blocks=args.blocks),
        "parameter_ledger": DEFAULT_SPEC.parameter_ledger(global_blocks=args.blocks),
        "mac_count_per_reply": DEFAULT_SPEC.mac_count(global_blocks=args.blocks),
        "mac_ledger": DEFAULT_SPEC.mac_ledger(global_blocks=args.blocks),
        "raw_int8_mib": DEFAULT_SPEC.parameter_count(global_blocks=args.blocks) / (1 << 20),
    }
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
