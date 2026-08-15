"""Guarded CLI for the oracle-absent complete-episode v2 engineering run."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Generate or authenticate an exact-rule, complete-window LG45 v2 "
            "engineering artifact. The absent oracle makes it non-production."
        )
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--seed", type=int, default=47)
    parser.add_argument("--split", choices=("train", "development", "audit", "final"), default="train")
    parser.add_argument("--pool-size", type=int, default=128)
    parser.add_argument("--num-envs", type=int, default=128)
    parser.add_argument(
        "--board-round-capacity",
        type=int,
        default=1,
        help=(
            "reserve this many unique consecutive boards per matched lane pair; "
            "must cover the largest selected episode sequence plus one"
        ),
    )
    parser.add_argument("--rollout-length", type=int, default=32)
    parser.add_argument("--minimum-source-chunks", type=int, default=0)
    parser.add_argument("--max-source-chunks", type=int, default=40)
    parser.add_argument("--output-shards", type=int, default=1)
    parser.add_argument("--board-candidate-batch", type=int, default=16)
    parser.add_argument(
        "--route-pair", action="append", metavar="SEAT0:SEAT1",
        help="repeat to replace the pinned deterministic route mixture",
    )
    parser.add_argument(
        "--exclude-manifest", action="append", type=Path, required=True,
        help="held-out split JSON; all explicitly board-named hashes are excluded",
    )
    parser.add_argument(
        "--confirm-large",
        help="exact acknowledgement required when the source ceiling exceeds 100k turns",
    )
    parser.add_argument("--platform", choices=("gpu", "cpu"), default="gpu")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def _route_pairs(raw: list[str] | None):
    if raw is None:
        return None
    result = []
    for item in raw:
        left, separator, right = item.partition(":")
        if not separator or not left or not right or ":" in right:
            raise ValueError(f"invalid --route-pair {item!r}; expected SEAT0:SEAT1")
        result.append((left, right))
    return tuple(result)


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    requested = "cuda" if args.platform == "gpu" else "cpu"
    existing = os.environ.get("JAX_PLATFORMS")
    if existing is not None and existing != requested:
        raise RuntimeError(
            "explicit --platform conflicts with pre-set JAX_PLATFORMS: "
            f"requested {requested!r}, found {existing!r}"
        )
    os.environ["JAX_PLATFORMS"] = requested
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

    from training.lg45 import corpus_format as CF
    from training.lg45 import corpus_v2_engineering as E

    excluded, sources = CF.extract_excluded_board_digests(args.exclude_manifest)
    options = {
        "seed": args.seed,
        "split": args.split,
        "pool_size": args.pool_size,
        "num_envs": args.num_envs,
        "board_round_capacity": args.board_round_capacity,
        "rollout_length": args.rollout_length,
        "minimum_source_chunks": args.minimum_source_chunks,
        "max_source_chunks": args.max_source_chunks,
        "output_shards": args.output_shards,
        "excluded_board_digests": excluded,
        "exclusion_sources": sources,
        "split_manifest_paths": tuple(str(path.resolve(strict=True)) for path in args.exclude_manifest),
        "requested_platform": args.platform,
        "large_confirmation": args.confirm_large,
        "board_candidate_batch": args.board_candidate_batch,
    }
    route_pairs = _route_pairs(args.route_pair)
    if route_pairs is not None:
        raise SystemExit(
            "--route-pair is disabled: generation uses the exact registry-bound "
            "seat-swapped strata schedule"
        )
    config = E.EngineeringConfig(**options)
    request = config.request_contract()
    print(
        json.dumps(
            {
                "event": "preflight",
                "actor_turns_per_chunk": config.actor_turns_per_chunk,
                "board_exclusion_count": len(excluded),
                "estimated_max_source_actor_turns": (
                    config.max_source_chunks * config.actor_turns_per_chunk
                ),
                "minimum_source_actor_turns": (
                    config.minimum_source_chunks * config.actor_turns_per_chunk
                ),
                "non_production_reason": "counterfactual oracle is explicitly absent",
                "output": str(args.output.resolve()),
                "request_contract_summary": {
                    "behavior_registry_sha256": request["behavior_registry_sha256"],
                    "board_config_sha256": request["board_config_sha256"],
                    "board_exclusion_sha256": request["board_exclusion_sha256"],
                    "format": request["format"],
                    "oracle_interface_sha256": CF.sha256_bytes(
                        CF.canonical_json(request["counterfactual_oracle"])
                    ),
                    "rules_sha256": request["rules_sha256"],
                    "source_binding_sha256": request["source_binding_sha256"],
                    "split_evidence": request["split_evidence"],
                    "stratum_registry_sha256": request["stratum_registry_sha256"],
                    "version": request["version"],
                },
                "request_sha256": request["request_sha256"],
                "resume": args.resume,
            },
            sort_keys=True,
        )
    )
    if args.dry_run:
        return 0

    import jax

    expected_backend = "gpu" if args.platform == "gpu" else "cpu"
    backend = jax.default_backend()
    if backend != expected_backend or not jax.devices(expected_backend):
        raise RuntimeError(
            f"requested {args.platform!r}, but JAX initialized backend {backend!r}"
        )
    manifest = E.generate(args.output, config, resume=args.resume)
    print(
        json.dumps(
            {
                "admission": manifest["admission"],
                "coverage": manifest["coverage"],
                "event": "complete",
                "manifest": str((args.output / E.MANIFEST_FILE).resolve()),
                "publisher_content_root": manifest["publisher_content_root"],
                "request_sha256": manifest["request_sha256"],
                "source": manifest["source"],
                "telemetry": manifest["telemetry"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
