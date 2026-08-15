#!/usr/bin/env python3
"""Build one authenticated read-only materialization cache for a BC-v2 pair."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Sequence


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import lg45_train_bc as BASE
from scripts import lg45_train_bc_v2_fork as FORK


CACHE_BUILD_FORMAT = "generals-bots.lg45-bc-v2-shared-cache-build"
CACHE_BUILD_VERSION = 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-cache", type=Path, required=True)
    parser.add_argument("--parent-run-dir", type=Path, required=True)
    parser.add_argument("--parent-checkpoint", type=Path, required=True)
    parser.add_argument("--parent-checkpoint-sha256", required=True)
    parser.add_argument("--parent-contract-sha256", required=True)
    parser.add_argument("--parent-config-sha256", required=True)
    parser.add_argument("--parent-source-sha256", required=True)
    parser.add_argument(
        "--split-manifest", type=Path, default=BASE.DEFAULT_SPLIT_MANIFEST
    )
    parser.add_argument(
        "--split-manifest-sha256",
        default=BASE.DEFAULT_SPLIT_MANIFEST_SHA256,
    )
    parser.add_argument("--plan-samples", type=int, required=True)
    parser.add_argument("--materialization-shard-size", type=int, default=256)
    parser.add_argument("--platform", choices=("cpu", "gpu"), required=True)
    parser.add_argument("--require-device-count", type=int, default=1)
    parser.add_argument("--require-device-kind")
    parser.add_argument("--require-device-memory-bytes", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def _validate_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if args.plan_samples <= 0:
        parser.error("--plan-samples must be positive")
    if args.materialization_shard_size <= 0:
        parser.error("--materialization-shard-size must be positive")
    if args.require_device_count <= 0:
        parser.error("--require-device-count must be positive")
    if args.require_device_kind == "":
        parser.error("--require-device-kind must not be empty")
    if args.require_device_memory_bytes < 0:
        parser.error("--require-device-memory-bytes must be nonnegative")


def _emit(value) -> None:
    print(
        json.dumps(
            value,
            allow_nan=False,
            ensure_ascii=True,
            separators=(",", ":"),
            sort_keys=True,
        ),
        flush=True,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _validate_args(parser, args)
    BASE._configure_platform(args.platform)
    jax, _, np, _, BC, _, F, K, Z, N, R, spec, L = FORK._runtime_modules()

    FORK._guard_parent_disjoint(
        args.parent_checkpoint, args.parent_run_dir, args.out_cache
    )
    BASE.guard_fresh_output(args.out_cache)
    claim = None
    if not args.dry_run:
        claim = F.claim_fresh_cache_build(
            args.out_cache,
            {
                "pid": os.getpid(),
                "argv": list(sys.argv),
                "argv_sha256": hashlib.sha256(
                    F.canonical_json(list(sys.argv))
                ).hexdigest(),
                "fork_source_sha256": FORK.source_identity(ROOT)[
                    "source_sha256"
                ],
                "parent_checkpoint_sha256": args.parent_checkpoint_sha256,
                "split_manifest_sha256": args.split_manifest_sha256,
                "plan_samples": args.plan_samples,
                "shard_size": args.materialization_shard_size,
            },
        )
    dataset = R.AuthenticatedDataset(
        args.split_manifest,
        expected_sha256=args.split_manifest_sha256,
        split="train",
    )
    parent_state, parent_config, parent, _ = FORK._load_parent(
        args,
        dataset,
        jax=jax,
        np=np,
        BC=BC,
        F=F,
        K=K,
        N=N,
        L=L,
        spec=spec,
    )
    config = F.matched_config(
        parent_config,
        arm="control",
        batch_size=1,
        plan_samples=args.plan_samples,
    )
    inherited = F.rebase_parent_state(parent_state, parent_config, config)
    summary = F.validate_fork_state(inherited, config, parent, spec=spec)
    plan = FORK._current_plan(dataset, config, summary["sampler_epoch"])
    base_source = BASE.source_identity(ROOT)
    if base_source["source_sha256"] != parent.source_sha256:
        raise F.ForkContractError("cache materializer source differs from parent")
    expected = Z.cache_contract(
        dataset,
        plan,
        source_sha256=parent.source_sha256,
        shard_size=args.materialization_shard_size,
    )
    device = BASE._device_report(jax, args.platform)
    requirements = {
        "device_count": args.require_device_count,
        "device_kind": args.require_device_kind,
        "minimum_device_memory_bytes": args.require_device_memory_bytes,
    }
    BASE._enforce_runtime_requirements(device, requirements)
    del inherited
    del parent_state
    gc.collect()

    if args.dry_run:
        if K.file_sha256(args.parent_checkpoint) != parent.checkpoint_sha256:
            raise F.ForkContractError("parent checkpoint changed during cache dry run")
        if R.file_sha256(args.split_manifest) != args.split_manifest_sha256:
            raise F.ForkContractError("split manifest changed during cache dry run")
        if BASE.source_identity(ROOT) != base_source:
            raise F.ForkContractError("materializer source changed during cache dry run")
        _emit(
            {
                "format": CACHE_BUILD_FORMAT,
                "version": CACHE_BUILD_VERSION,
                "event": "dry_run",
                "cache_path": str(args.out_cache.resolve()),
                "cache_contract": expected,
                "device": device,
                "parent": parent.to_dict(),
                "initial_state": summary,
                "epoch_plan": BASE._plan_health(plan, R.PHASE_BOUNDS),
                "data_sha256": F.identity_sha256(dataset.attestation),
            }
        )
        return 0

    started = time.perf_counter()
    cache = Z.build_epoch_cache(
        args.out_cache,
        dataset,
        plan,
        source_sha256=parent.source_sha256,
        shard_size=args.materialization_shard_size,
    )
    elapsed = time.perf_counter() - started
    if cache.manifest["contract"] != expected:
        raise F.ForkContractError("built cache contract differs from expectation")
    reopened, identity = F.open_shared_materialization_cache(
        args.out_cache,
        dataset,
        plan,
        materializer_source_sha256=parent.source_sha256,
        shard_size=args.materialization_shard_size,
    )
    if reopened.manifest != cache.manifest:
        raise F.ForkContractError("reopened cache manifest differs")
    if K.file_sha256(args.parent_checkpoint) != parent.checkpoint_sha256:
        raise F.ForkContractError("parent checkpoint changed during cache build")
    if R.file_sha256(args.split_manifest) != args.split_manifest_sha256:
        raise F.ForkContractError("split manifest changed during cache build")
    if BASE.source_identity(ROOT) != base_source:
        raise F.ForkContractError("materializer source changed during cache build")
    FORK._guard_parent_disjoint(
        args.parent_checkpoint, args.parent_run_dir, args.out_cache
    )
    completion = F.complete_cache_build_claim(claim, identity)
    _emit(
        {
            "format": CACHE_BUILD_FORMAT,
            "version": CACHE_BUILD_VERSION,
            "event": "complete",
            "cache": identity,
            "claim": claim,
            "claim_completion": completion,
            "cache_payload_bytes": sum(
                int(shard["bytes"]) for shard in cache.manifest["shards"]
            ),
            "cache_shards": len(cache.manifest["shards"]),
            "elapsed_seconds": elapsed,
            "device": device,
            "parent": parent.to_dict(),
            "initial_state": summary,
            "data_sha256": F.identity_sha256(dataset.attestation),
        }
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
