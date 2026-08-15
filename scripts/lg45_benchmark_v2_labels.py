#!/usr/bin/env python3
"""Benchmark deterministic spawned CPU labels on one episode-major shard."""

from __future__ import annotations

import argparse
from pathlib import Path
import time

from training.lg45 import corpus_format as CF
from training.lg45 import corpus_v2_parallel_labels as P


def _workers(value: str) -> tuple[int, ...]:
    try:
        result = tuple(int(item) for item in value.split(","))
    except ValueError as error:
        raise argparse.ArgumentTypeError("workers must be comma-separated integers") from error
    if not result or any(item <= 0 for item in result):
        raise argparse.ArgumentTypeError("workers must be positive")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard", type=Path, required=True)
    parser.add_argument("--boards", type=Path, required=True)
    parser.add_argument("--workers", type=_workers, default=(1, 4, 8, 16))
    parser.add_argument("--reserved-cpus", type=int, default=8)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not args.shard.is_file() or args.shard.is_symlink():
        parser.error("--shard must be a regular file")
    if not args.boards.is_file() or args.boards.is_symlink():
        parser.error("--boards must be a regular file")
    if args.reserved_cpus < 0:
        parser.error("--reserved-cpus must be nonnegative")
    if args.output is not None and (args.output.exists() or args.output.is_symlink()):
        parser.error("--output already exists")
    for workers in args.workers:
        P.validate_worker_topology(workers, reserved_cpus=args.reserved_cpus)
    P.configure_cpu_worker_environment()
    started = time.perf_counter()
    tasks = P.load_compacted_tasks(args.shard, args.boards)
    load_seconds = time.perf_counter() - started
    result = P.benchmark_scaling(
        tasks,
        args.workers,
        reserved_cpus=args.reserved_cpus,
    )
    descriptor = {
        **result,
        "board_archive_sha256": CF.file_sha256(args.boards),
        "episode_count": len(tasks),
        "label_source_sha256": CF.file_sha256(Path(P.__file__).resolve()),
        "load_seconds": load_seconds,
        "shard_sha256": CF.file_sha256(args.shard),
    }
    final = {
        **descriptor,
        "benchmark_sha256": CF.sha256_bytes(CF.canonical_json(descriptor)),
    }
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        CF.write_json_atomic(args.output, final, replace=False)
    print(CF.canonical_json(final).decode("ascii"), flush=True)


if __name__ == "__main__":
    main()
