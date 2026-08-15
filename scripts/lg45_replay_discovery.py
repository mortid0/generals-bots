#!/usr/bin/env python3
"""Index public replay candidates without writing or admitting a corpus."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from training.lg45 import replay_discovery as D  # noqa: E402


def _source(value: str) -> D.Source:
    name, separator, path = value.partition("=")
    if not separator or not name or not path:
        raise argparse.ArgumentTypeError("sources must use NAME=PATH")
    return D.Source(name=name, directory=Path(path))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        action="append",
        type=_source,
        help="named replay directory as NAME=PATH; may be repeated",
    )
    parser.add_argument(
        "--reference",
        type=Path,
        default=None,
        help="optional retained raw-replay directory for exact/board overlap",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=D.recommended_workers(),
        help="bounded process workers (default reserves eight hardware threads)",
    )
    parser.add_argument(
        "--output-index",
        type=Path,
        help="atomically write the full canonical index to a fresh path",
    )
    parser.add_argument(
        "--preserve-root",
        type=Path,
        help="preserve unique payloads in a fresh quarantine-not-training-admitted root",
    )
    parser.add_argument(
        "--summary-only",
        action="store_true",
        help="print aggregate counts rather than every content-addressed record",
    )
    parser.add_argument("--pretty", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    for path in (args.output_index, args.preserve_root):
        if path is not None and os.path.lexists(path):
            parser.error(f"refusing to replace existing path: {path}")
    if args.output_index is not None and args.preserve_root is not None:
        output_path = args.output_index.resolve()
        preserve_path = args.preserve_root.resolve()
        if output_path == preserve_path or preserve_path in output_path.parents:
            parser.error("--output-index must not be inside --preserve-root")
    sources = args.source or [
        D.Source("live", Path("/tmp/resbot_live_replays")),
        D.Source("sprint", Path("/tmp/resbot_sprint_replays")),
    ]
    index, performance = D.discover(
        sources,
        reference_directory=args.reference,
        workers=args.workers,
    )
    output = D.summary(index) if args.summary_only else index
    preservation = None
    if args.preserve_root is not None:
        preservation = D.preserve_quarantine(index, sources, args.preserve_root)
    index_write = None
    if args.output_index is not None:
        index_write = D.write_discovery_index(index, args.output_index)
    print(
        json.dumps(
            output,
            allow_nan=False,
            ensure_ascii=True,
            indent=2 if args.pretty else None,
            separators=None if args.pretty else (",", ":"),
            sort_keys=True,
        )
    )
    runtime = {
        "average_busy_cores": performance.average_busy_cores,
        "files": performance.files,
        "files_per_second": performance.files_per_second,
        "mebibytes_per_second": performance.mebibytes_per_second,
        "wall_seconds": performance.wall_seconds,
        "worker_cpu_seconds": performance.worker_cpu_seconds,
        "workers": performance.workers,
    }
    print(json.dumps({"discovery_runtime": runtime}, sort_keys=True), file=sys.stderr)
    if preservation is not None:
        print(json.dumps({"quarantine_verification": preservation}, sort_keys=True), file=sys.stderr)
    if index_write is not None:
        print(json.dumps({"index_write": index_write}, sort_keys=True), file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
