"""Guarded CLI for the LG-45 exact-rule sequential corpus pipeline."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Generate or exactly resume the authenticated LG45 bootstrap corpus. "
            "Place --output on NVMe; raw queue backpressure is disk-backed."
        )
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--seed", type=int, default=45)
    parser.add_argument(
        "--split",
        choices=("train", "development", "audit", "final"),
        default="train",
    )
    parser.add_argument("--target-actor-turns", type=int, required=True)
    parser.add_argument("--pool-size", type=int, default=2048)
    parser.add_argument("--num-envs", type=int, default=128)
    parser.add_argument("--rollout-length", type=int, default=32)
    parser.add_argument("--board-candidate-batch", type=int, default=16)
    parser.add_argument("--reserved-logical-cpus", type=int, default=4)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--queue-depth", type=int)
    parser.add_argument(
        "--route-pair",
        action="append",
        metavar="SEAT0:SEAT1",
        help="repeat to set the deterministic lane mixture",
    )
    parser.add_argument(
        "--exclude-manifest",
        action="append",
        type=Path,
        default=[],
        help="JSON manifest whose explicitly board-named SHA-256 values are excluded",
    )
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument(
        "--smoke-horizon",
        type=int,
        default=2,
        help="collection truncation for --smoke only (1..32)",
    )
    parser.add_argument(
        "--confirm-large",
        help="required exact acknowledgement for any run that can exceed 100k actor turns",
    )
    parser.add_argument(
        "--require-production-admission",
        action="store_true",
        help="fail closed unless every LG45 plan-v2 data field is implemented",
    )
    parser.add_argument(
        "--platform",
        choices=("auto", "gpu", "cpu"),
        default="auto",
        help="JAX platform; auto uses the installed accelerator",
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser


def _route_pairs(raw: list[str] | None) -> tuple[tuple[str, str], ...] | None:
    if raw is None:
        return None
    result = []
    for value in raw:
        left, separator, right = value.partition(":")
        if not separator or not left or not right or ":" in right:
            raise ValueError(f"invalid --route-pair {value!r}; expected SEAT0:SEAT1")
        result.append((left, right))
    return tuple(result)


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.platform != "auto":
        requested_jax_platform = "cuda" if args.platform == "gpu" else "cpu"
        existing = os.environ.get("JAX_PLATFORMS")
        if existing is not None and existing != requested_jax_platform:
            raise RuntimeError(
                "explicit --platform conflicts with pre-set JAX_PLATFORMS: "
                f"requested {requested_jax_platform!r}, found {existing!r}"
            )
        os.environ["JAX_PLATFORMS"] = requested_jax_platform
    # Keep the coordinator/feed path bounded; CPU child workers set these too.
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

    from training.lg45 import corpus_format as CF
    from training.lg45 import corpus_pipeline as CP
    from training.lg45 import corpus_rollout as CR

    excluded, sources = CF.extract_excluded_board_digests(args.exclude_manifest)
    producer = CR.ProducerSpec(
        num_envs=args.num_envs,
        rollout_length=args.rollout_length,
        episode_horizon=args.smoke_horizon if args.smoke else 1200,
    )
    topology = CP.ResourceTopology.detect(
        reserved_logical_cpus=args.reserved_logical_cpus,
        worker_processes=args.workers,
        queue_depth=args.queue_depth,
        producer_devices=1,
    )
    route_pairs = _route_pairs(args.route_pair)
    options = {
        "seed": args.seed,
        "split": args.split,
        "target_actor_turns": args.target_actor_turns,
        "pool_size": args.pool_size,
        "producer": producer,
        "topology": topology,
        "excluded_board_digests": excluded,
        "exclusion_sources": sources,
        "smoke": args.smoke,
        "large_confirmation": args.confirm_large,
        "board_candidate_batch": args.board_candidate_batch,
        "require_production_admission": args.require_production_admission,
        "requested_platform": args.platform,
    }
    if route_pairs is not None:
        options["route_pairs"] = route_pairs
    config = CP.CorpusConfig(**options)
    preflight = {
        "actor_turns_per_chunk": producer.actor_turns_per_chunk,
        "contract": config.contract(),
        "contract_sha256": config.contract_sha256,
        "output": str(args.output.resolve()),
        "resume": args.resume,
    }
    print(json.dumps({"event": "preflight", **preflight}, sort_keys=True))
    if args.dry_run:
        return 0
    if args.platform != "auto":
        import jax

        backend = jax.default_backend()
        expected_backend = "gpu" if args.platform == "gpu" else "cpu"
        if backend != expected_backend or not jax.devices(expected_backend):
            raise RuntimeError(
                f"requested {args.platform!r}, but JAX initialized backend {backend!r}"
            )
    manifest = CP.generate_corpus(args.output, config, resume=args.resume)
    print(
        json.dumps(
            {
                "event": "complete",
                "manifest": str((args.output / CP.MANIFEST_FILE).resolve()),
                "admission": manifest["admission"],
                "coverage": manifest["coverage"],
                "content_root": manifest["content_root"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
