#!/usr/bin/env python3
"""Build the one authenticated epoch-0 cache shared by LG-45 pilot children.

Unlike the BC-v2 fork cache, this cache deliberately follows the experimental
children's reset sampler clock.  Both adaptive-role and Cell-Region K32 plans
are derived independently and must be byte-identical at epoch zero before any
cache is built.  Epoch 16 (the inherited-parent fork cache) is never accepted.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import lg45_train_bc as BASE
from scripts import lg45_train_experimental_pilot as PILOT_RUNNER


CACHE_BUILD_FORMAT = "generals-bots.lg45-experimental-pilot-cache-build"
CACHE_BUILD_VERSION = 1
PLAN_PROOF_FORMAT = "generals-bots.lg45-experimental-pilot-plan-proof"
PLAN_PROOF_VERSION = 1
BINDING_FORMAT = "generals-bots.lg45-experimental-pilot-cache-binding"
BINDING_VERSION = 1
EPOCH = 0
PLAN_SAMPLES = 4096
ADAPTIVE_ROLE_SEMANTIC_SHA256 = (
    "692d426b08ebafd19a93e4edfd49aabc2eaa11eef704569049806cb019f43e69"
)
CELL_REGION_K32_SEMANTIC_SHA256 = (
    "1c020fbeb237ecfa43de8442bae8581cce4a12700c3e062565b20bfabfb79925"
)
SHA256_PATTERN = re.compile(r"[0-9a-f]{64}\Z")
SOURCE_FILES = ("scripts/lg45_prepare_experimental_pilot_cache.py",)
PLAN_ARRAY_FIELDS = (
    "sample_indices",
    "symmetries",
    "phases",
    "is_build",
)


class ExperimentalCacheError(ValueError):
    """An epoch-0 experimental cache identity violated its contract."""


def canonical_json(value: Any) -> bytes:
    return json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


def identity_sha256(value: Any) -> str:
    return hashlib.sha256(canonical_json(value)).hexdigest()


def _require_sha256(value: Any, name: str) -> str:
    if type(value) is not str or SHA256_PATTERN.fullmatch(value) is None:
        raise ExperimentalCacheError(f"{name} must be a lowercase SHA-256")
    return value


def source_identity(root: Path = ROOT) -> dict[str, Any]:
    files: dict[str, str] = {}
    for relative in SOURCE_FILES:
        path = root / relative
        if path.is_symlink() or not path.is_file():
            raise ExperimentalCacheError(
                f"cache-builder source dependency is unsafe: {relative}"
            )
        files[relative] = BASE._file_sha256(path)
    value = {
        "format": f"{CACHE_BUILD_FORMAT}-source",
        "version": 1,
        "algorithm": "sha256",
        "experimental_pilot_source": PILOT_RUNNER.source_identity(root),
        "files": files,
    }
    value["source_sha256"] = identity_sha256(value)
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-cache", type=Path, required=True)
    parser.add_argument("--parent-run-dir", type=Path, required=True)
    parser.add_argument("--parent-checkpoint", type=Path, required=True)
    parser.add_argument("--parent-checkpoint-sha256", required=True)
    parser.add_argument("--parent-contract-sha256", required=True)
    parser.add_argument("--parent-config-sha256", required=True)
    parser.add_argument("--parent-source-sha256", required=True)
    parser.add_argument("--parent-data-sha256", required=True)
    parser.add_argument(
        "--split-manifest", type=Path, default=BASE.DEFAULT_SPLIT_MANIFEST
    )
    parser.add_argument(
        "--split-manifest-sha256",
        default=BASE.DEFAULT_SPLIT_MANIFEST_SHA256,
    )
    parser.add_argument(
        "--adaptive-role-config",
        type=Path,
        default=ROOT / "configs/lg45_adaptive_roles/model.json",
    )
    parser.add_argument(
        "--adaptive-role-semantic-sha256",
        default=ADAPTIVE_ROLE_SEMANTIC_SHA256,
    )
    parser.add_argument(
        "--cell-region-config",
        type=Path,
        default=ROOT / "configs/lg45_cell_region/model.json",
    )
    parser.add_argument(
        "--cell-region-semantic-sha256",
        default=CELL_REGION_K32_SEMANTIC_SHA256,
    )
    parser.add_argument("--materialization-shard-size", type=int, default=256)
    parser.add_argument("--require-device-count", type=int, default=1)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def _validate_args(parser: argparse.ArgumentParser, args) -> None:
    for name in (
        "parent_checkpoint_sha256",
        "parent_contract_sha256",
        "parent_config_sha256",
        "parent_source_sha256",
        "parent_data_sha256",
        "split_manifest_sha256",
        "adaptive_role_semantic_sha256",
        "cell_region_semantic_sha256",
    ):
        try:
            _require_sha256(getattr(args, name), name)
        except ExperimentalCacheError as error:
            parser.error(str(error))
    if args.materialization_shard_size <= 0:
        parser.error("--materialization-shard-size must be positive")
    if args.require_device_count <= 0:
        parser.error("--require-device-count must be positive")


def _runtime_modules():
    (
        jax,
        np_module,
        BC,
        F,
        K,
        P,
        N,
        R,
        base_spec,
        L,
    ) = PILOT_RUNNER._runtime_modules()
    from training.lg45 import materialized as Z

    return jax, np_module, BC, F, K, P, N, R, base_spec, L, Z


def _plan_array_sha256(value: Any) -> str:
    array = np.ascontiguousarray(value)
    digest = hashlib.sha256()
    digest.update(array.dtype.str.encode("ascii"))
    digest.update(canonical_json(list(array.shape)))
    digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def _plan_for(dataset, objective, epoch: int):
    return dataset.make_epoch_plan(
        epoch,
        samples=objective.plan_samples,
        seed=objective.seed,
        build_fraction=objective.build_fraction,
        augment_d4=objective.augment_d4,
    )


def prove_identical_epoch0_plans(
    dataset,
    parent_config,
    adaptive_architecture: Mapping[str, Any],
    cell_architecture: Mapping[str, Any],
    *,
    P,
):
    """Derive both child plans independently and prove byte identity."""

    if adaptive_architecture.get("architecture") != "adaptive-role":
        raise ExperimentalCacheError("adaptive architecture identity mismatch")
    if cell_architecture.get("architecture") != "cell-region-k32":
        raise ExperimentalCacheError("Cell-Region architecture identity mismatch")
    configs = {
        "adaptive-role": P.make_pilot_config(
            parent_config,
            adaptive_architecture,
            initialization_seed=20260813,
            d4_coefficient_start=0.1,
            d4_coefficient_end=0.1,
            d4_ramp_updates=0,
        ),
        "cell-region-k32": P.make_pilot_config(
            parent_config,
            cell_architecture,
            initialization_seed=20260813,
            d4_coefficient_start=0.1,
            d4_coefficient_end=0.1,
            d4_ramp_updates=0,
        ),
    }
    objectives = {
        name: config.objective.to_dict() for name, config in configs.items()
    }
    if objectives["adaptive-role"] != objectives["cell-region-k32"]:
        raise ExperimentalCacheError("pilot sampler objectives differ")
    plans = {
        name: _plan_for(dataset, config.objective, EPOCH)
        for name, config in configs.items()
    }
    for name, plan in plans.items():
        if plan.epoch != EPOCH or len(plan) != PLAN_SAMPLES:
            raise ExperimentalCacheError(
                f"{name} did not derive the mandatory epoch-0/4096 plan"
            )
    first = plans["adaptive-role"]
    second = plans["cell-region-k32"]
    if first.sha256 != second.sha256:
        raise ExperimentalCacheError("pilot epoch-plan SHA-256 values differ")
    field_sha256: dict[str, str] = {}
    for field in PLAN_ARRAY_FIELDS:
        left = np.asarray(getattr(first, field))
        right = np.asarray(getattr(second, field))
        if (
            left.dtype != right.dtype
            or left.shape != right.shape
            or not np.array_equal(left, right)
        ):
            raise ExperimentalCacheError(
                f"pilot epoch-plan field {field} differs"
            )
        field_sha256[field] = _plan_array_sha256(left)
    proof = {
        "format": PLAN_PROOF_FORMAT,
        "version": PLAN_PROOF_VERSION,
        "epoch": EPOCH,
        "samples": PLAN_SAMPLES,
        "epoch_zero_required": True,
        "epoch16_accepted": False,
        "plan_sha256": first.sha256,
        "byte_identical": True,
        "field_sha256": field_sha256,
        "common_sampler_objective": objectives["adaptive-role"],
        "common_sampler_objective_sha256": identity_sha256(
            objectives["adaptive-role"]
        ),
        "architectures": {
            name: {
                "semantic_sha256": config.architecture_semantic_sha256,
                "architecture_config_sha256": (
                    config.architecture_config_sha256
                ),
                "plan_derivation_config_sha256": config.sha256,
                "plan_sha256": plans[name].sha256,
            }
            for name, config in configs.items()
        },
    }
    proof["proof_sha256"] = identity_sha256(proof)
    return first, proof


def build_cache_binding(
    *,
    parent,
    data_attestation: Mapping[str, Any],
    base_source: Mapping[str, Any],
    builder_source: Mapping[str, Any],
    plan_proof: Mapping[str, Any],
    cache_contract: Mapping[str, Any],
    P,
) -> dict[str, Any]:
    """Bind the immutable parent, data, base materializer, and epoch-0 plan."""

    data_sha256 = P.identity_sha256(data_attestation)
    base_source_sha256 = base_source.get("source_sha256")
    builder_source_sha256 = builder_source.get("source_sha256")
    _require_sha256(base_source_sha256, "base materializer source SHA-256")
    _require_sha256(builder_source_sha256, "cache builder source SHA-256")
    if parent.data_sha256 != data_sha256:
        raise ExperimentalCacheError("parent and cache data identities differ")
    if parent.source_sha256 != base_source_sha256:
        raise ExperimentalCacheError(
            "parent and base materializer source identities differ"
        )
    if (
        plan_proof.get("epoch") != EPOCH
        or plan_proof.get("samples") != PLAN_SAMPLES
        or plan_proof.get("epoch16_accepted") is not False
        or plan_proof.get("byte_identical") is not True
    ):
        raise ExperimentalCacheError("epoch-0 plan proof is invalid")
    _require_sha256(plan_proof.get("plan_sha256"), "plan SHA-256")
    _require_sha256(plan_proof.get("proof_sha256"), "plan proof SHA-256")
    proof_body = dict(plan_proof)
    proof_declared = proof_body.pop("proof_sha256")
    if identity_sha256(proof_body) != proof_declared:
        raise ExperimentalCacheError("plan proof digest differs")
    if (
        cache_contract.get("epoch") != EPOCH
        or cache_contract.get("samples") != PLAN_SAMPLES
        or cache_contract.get("plan_sha256") != plan_proof["plan_sha256"]
        or cache_contract.get("source_sha256") != parent.source_sha256
    ):
        raise ExperimentalCacheError("materialization cache contract differs")
    value = {
        "format": BINDING_FORMAT,
        "version": BINDING_VERSION,
        "parent": parent.to_dict(),
        "data_sha256": data_sha256,
        "base_materializer_source_sha256": base_source_sha256,
        "builder_source_sha256": builder_source_sha256,
        "plan_proof": dict(plan_proof),
        "cache_contract": dict(cache_contract),
    }
    value["binding_sha256"] = identity_sha256(value)
    return value


def validate_epoch0_cache_identity(
    identity: Mapping[str, Any],
    *,
    plan_proof: Mapping[str, Any],
    parent,
    data_attestation: Mapping[str, Any],
    F,
    P,
) -> dict[str, Any]:
    """Reject inherited epoch-16 caches before public identity wrapping."""

    if identity.get("epoch") != EPOCH:
        raise ExperimentalCacheError(
            "experimental pilot cache must be epoch 0; epoch 16 is forbidden"
        )
    if (
        identity.get("samples") != PLAN_SAMPLES
        or identity.get("plan_sha256") != plan_proof.get("plan_sha256")
        or identity.get("materializer_source_sha256")
        != parent.source_sha256
    ):
        raise ExperimentalCacheError("experimental cache identity differs")
    try:
        F.revalidate_shared_materialization_manifest(identity)
        wrapped = P.shared_cache_identity(
            identity,
            plan_sha256=plan_proof["plan_sha256"],
            data_attestation=data_attestation,
            source_sha256=parent.source_sha256,
        )
    except (F.ForkContractError, P.PilotContractError, OSError) as error:
        raise ExperimentalCacheError(
            "experimental cache failed public identity validation"
        ) from error
    if wrapped["authenticated_data_sha256"] != P.identity_sha256(
        data_attestation
    ):
        raise ExperimentalCacheError("experimental cache data digest differs")
    return wrapped


def dry_run_record(
    *,
    binding: Mapping[str, Any],
    device: Mapping[str, Any],
    out_cache: Path,
) -> dict[str, Any]:
    return {
        "format": CACHE_BUILD_FORMAT,
        "version": CACHE_BUILD_VERSION,
        "event": "dry_run",
        "writes_performed": False,
        "cache_path": os.fspath(out_cache.resolve(strict=False)),
        "binding": dict(binding),
        "device": dict(device),
    }


def _emit(value: Mapping[str, Any]) -> None:
    print(canonical_json(dict(value)).decode("ascii"), flush=True)


def _revalidate_dependencies(
    args,
    *,
    base_source,
    builder_source,
    K,
    R,
) -> None:
    PILOT_RUNNER._guard_disjoint(
        args.parent_checkpoint, args.parent_run_dir, args.out_cache
    )
    if K.file_sha256(args.parent_checkpoint) != args.parent_checkpoint_sha256:
        raise ExperimentalCacheError("immutable parent checkpoint changed")
    if R.file_sha256(args.split_manifest) != args.split_manifest_sha256:
        raise ExperimentalCacheError("split manifest changed")
    if BASE.source_identity(ROOT) != base_source:
        raise ExperimentalCacheError("base materializer source changed")
    if source_identity(ROOT) != builder_source:
        raise ExperimentalCacheError("cache builder source changed")


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _validate_args(parser, args)
    BASE._configure_platform("cpu")
    builder_source = source_identity(ROOT)
    PILOT_RUNNER._guard_disjoint(
        args.parent_checkpoint, args.parent_run_dir, args.out_cache
    )
    BASE.guard_fresh_output(args.out_cache)
    claim = None
    if not args.dry_run:
        claim = None  # Assigned after runtime modules expose the shared primitive.

    (
        jax,
        np_module,
        BC,
        F,
        K,
        P,
        N,
        R,
        base_spec,
        L,
        Z,
    ) = _runtime_modules()
    if not args.dry_run:
        claim = F.claim_fresh_cache_build(
            args.out_cache,
            {
                "pid": os.getpid(),
                "argv": list(sys.argv if argv is None else argv),
                "builder_source_sha256": builder_source["source_sha256"],
                "parent_checkpoint_sha256": args.parent_checkpoint_sha256,
                "parent_contract_sha256": args.parent_contract_sha256,
                "parent_config_sha256": args.parent_config_sha256,
                "parent_source_sha256": args.parent_source_sha256,
                "parent_data_sha256": args.parent_data_sha256,
                "split_manifest_sha256": args.split_manifest_sha256,
                "epoch": EPOCH,
                "plan_samples": PLAN_SAMPLES,
                "shard_size": args.materialization_shard_size,
                "architectures": ["adaptive-role", "cell-region-k32"],
            },
        )
    dataset = R.AuthenticatedDataset(
        args.split_manifest,
        expected_sha256=args.split_manifest_sha256,
        split="train",
    )
    parent_state, parent_config, parent, parent_summary = (
        PILOT_RUNNER._load_parent(
            args,
            dataset,
            jax=jax,
            np=np_module,
            BC=BC,
            K=K,
            P=P,
            N=N,
            spec=base_spec,
            L=L,
        )
    )
    expected_parent = {
        "config_sha256": args.parent_config_sha256,
        "source_sha256": args.parent_source_sha256,
        "data_sha256": args.parent_data_sha256,
    }
    if any(
        getattr(parent, name) != value
        for name, value in expected_parent.items()
    ):
        raise ExperimentalCacheError("explicit parent identity differs")
    adaptive = P.architecture_identity(
        "adaptive-role",
        expected_semantic_sha256=args.adaptive_role_semantic_sha256,
        config_path=args.adaptive_role_config,
    )
    cell = P.architecture_identity(
        "cell-region-k32",
        expected_semantic_sha256=args.cell_region_semantic_sha256,
        config_path=args.cell_region_config,
    )
    plan, plan_proof = prove_identical_epoch0_plans(
        dataset, parent_config, adaptive, cell, P=P
    )
    base_source = BASE.source_identity(ROOT)
    expected_contract = Z.cache_contract(
        dataset,
        plan,
        source_sha256=parent.source_sha256,
        shard_size=args.materialization_shard_size,
    )
    binding = build_cache_binding(
        parent=parent,
        data_attestation=dataset.attestation,
        base_source=base_source,
        builder_source=builder_source,
        plan_proof=plan_proof,
        cache_contract=expected_contract,
        P=P,
    )
    device = BASE._device_report(jax, "cpu")
    BASE._enforce_runtime_requirements(
        device,
        {
            "device_count": args.require_device_count,
            "device_kind": "cpu",
            "minimum_device_memory_bytes": 0,
        },
    )
    del parent_state
    gc.collect()
    _revalidate_dependencies(
        args,
        base_source=base_source,
        builder_source=builder_source,
        K=K,
        R=R,
    )
    if args.dry_run:
        _emit(
            dry_run_record(
                binding=binding,
                device=device,
                out_cache=args.out_cache,
            )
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
    if cache.manifest["contract"] != expected_contract:
        raise ExperimentalCacheError("built cache contract differs")
    reopened, identity = F.open_shared_materialization_cache(
        args.out_cache,
        dataset,
        plan,
        materializer_source_sha256=parent.source_sha256,
        shard_size=args.materialization_shard_size,
    )
    if reopened.manifest != cache.manifest:
        raise ExperimentalCacheError("reopened cache manifest differs")
    wrapped = validate_epoch0_cache_identity(
        identity,
        plan_proof=plan_proof,
        parent=parent,
        data_attestation=dataset.attestation,
        F=F,
        P=P,
    )
    _revalidate_dependencies(
        args,
        base_source=base_source,
        builder_source=builder_source,
        K=K,
        R=R,
    )
    completion = F.complete_cache_build_claim(claim, identity)
    _emit(
        {
            "format": CACHE_BUILD_FORMAT,
            "version": CACHE_BUILD_VERSION,
            "event": "complete",
            "binding": binding,
            "shared_cache": wrapped,
            "claim": claim,
            "claim_completion": completion,
            "parent_state": parent_summary,
            "cache_payload_bytes": sum(
                int(shard["bytes"])
                for shard in cache.manifest["shards"]
            ),
            "cache_shards": len(cache.manifest["shards"]),
            "elapsed_seconds": elapsed,
            "device": device,
        }
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
