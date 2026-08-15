#!/usr/bin/env python3
"""Evaluate one named LG-45 checkpoint on an authenticated held-out split.

The requested CPU or exact RTX 3090 backend is selected before JAX is imported.
The process writes exactly one fresh, digest-bound JSON report and does not
build a persistent feature cache or mutate the checkpoint/data tree.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Sequence


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


GPU_KIND = "NVIDIA GeForce RTX 3090"
GPU_MINIMUM_BYTES = 18_000_000_000
SAFE_BATCH_SIZES = (1, 2, 4, 8, 16)


def _configure_platform(platform: str) -> None:
    if platform not in ("cpu", "gpu"):
        raise ValueError("evaluation platform must be cpu or gpu")
    desired = "cpu" if platform == "cpu" else "cuda"
    existing = os.environ.get("JAX_PLATFORMS")
    if existing is not None and existing != desired:
        raise RuntimeError(
            f"JAX_PLATFORMS={existing!r} conflicts with {platform} evaluation"
        )
    os.environ["JAX_PLATFORMS"] = desired
    if platform == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["JAX_ENABLE_COMPILATION_CACHE"] = "0"
    sys.dont_write_bytecode = True


def _runtime_modules():
    import jax
    import jax.numpy as jnp
    import jaxlib
    import numpy as np

    from training.lg45 import checkpoint as K
    from training.lg45 import evaluation as E
    from training.lg45 import network as N
    from training.lg45.spec import DEFAULT_SPEC

    return jax, jnp, jaxlib, np, K, E, N, DEFAULT_SPEC


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--checkpoint-sha256",
        required=True,
        help="mandatory whole-file digest of the named checkpoint",
    )
    parser.add_argument(
        "--checkpoint-contract-sha256",
        required=True,
        help="mandatory run-contract digest embedded in the checkpoint",
    )
    parser.add_argument(
        "--checkpoint-config-sha256",
        required=True,
        help=(
            "mandatory base-BC, BC-v2, or pilot config digest embedded in "
            "the checkpoint"
        ),
    )
    parser.add_argument(
        "--checkpoint-source-sha256",
        required=True,
        help=(
            "mandatory base, fork, or pilot training-source digest embedded "
            "in the checkpoint"
        ),
    )
    parser.add_argument(
        "--active-depth", type=int, choices=(3, 7, 9, 11), required=True
    )
    parser.add_argument("--split-manifest", type=Path, required=True)
    parser.add_argument(
        "--split-manifest-sha256",
        required=True,
        help="mandatory whole-file digest of the authenticated Atlas manifest",
    )
    parser.add_argument(
        "--split", choices=("development", "final"), required=True
    )
    parser.add_argument(
        "--platform",
        choices=("cpu", "gpu"),
        required=True,
        help="explicit execution backend; GPU requires one exact RTX 3090",
    )
    parser.add_argument(
        "--batch-size", type=int, choices=SAFE_BATCH_SIZES, default=2
    )
    parser.add_argument("--out-report", type=Path, required=True)
    return parser


def _validate_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")
    if os.path.lexists(os.fspath(args.out_report)):
        parser.error("--out-report must name a fresh path")
    if args.out_report.parent.is_symlink() or not args.out_report.parent.is_dir():
        parser.error("--out-report parent must be an existing non-symlink directory")


def _runtime_identity(jax, jaxlib, np, platform: str) -> dict[str, Any]:
    expected_backend = "cpu" if platform == "cpu" else "gpu"
    if jax.default_backend() != expected_backend:
        raise RuntimeError(
            f"held-out evaluator selected {jax.default_backend()!r}, "
            f"expected {expected_backend!r}"
        )
    devices = jax.devices()
    if not devices or any(device.platform != expected_backend for device in devices):
        raise RuntimeError("held-out evaluator exposed the wrong JAX device platform")
    if platform == "gpu":
        if len(devices) != 1:
            raise RuntimeError(
                f"GPU evaluation requires exactly one accelerator, got {len(devices)}"
            )
        device = devices[0]
        if str(device.device_kind) != GPU_KIND:
            raise RuntimeError(
                f"GPU evaluation requires {GPU_KIND!r}, got {device.device_kind!r}"
            )
        byte_limit = (device.memory_stats() or {}).get("bytes_limit")
        if byte_limit is None or int(byte_limit) < GPU_MINIMUM_BYTES:
            raise RuntimeError(
                "RTX 3090 allocator byte limit is below the 18 GB evaluation floor: "
                f"{byte_limit!r}"
            )
    device_rows = []
    for device in devices:
        stats = device.memory_stats() or {}
        device_rows.append(
            {
                "id": int(device.id),
                "platform": str(device.platform),
                "kind": str(device.device_kind),
                "bytes_limit": (
                    None
                    if stats.get("bytes_limit") is None
                    else int(stats["bytes_limit"])
                ),
            }
        )
    return {
        "backend": expected_backend,
        "requested_platform": platform,
        "python_version": list(sys.version_info[:3]),
        "python_cache_tag": sys.implementation.cache_tag,
        "jax_version": str(jax.__version__),
        "jaxlib_version": str(jaxlib.__version__),
        "numpy_version": str(np.__version__),
        "devices": device_rows,
        "requirements": (
            {
                "device_count": 1,
                "device_kind": GPU_KIND,
                "minimum_allocator_bytes": GPU_MINIMUM_BYTES,
            }
            if platform == "gpu"
            else {
                "device_platform": "cpu",
                "cuda_visible_devices": False,
            }
        ),
        "persistent_compilation_cache": False,
        "cuda_visible_devices": platform == "gpu",
    }


def _emit(value: dict[str, Any]) -> None:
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
    _configure_platform(args.platform)
    jax, jnp, jaxlib, np, K, E, _, _ = _runtime_modules()

    runtime = _runtime_identity(jax, jaxlib, np, args.platform)
    evaluation_source = E.evaluation_source_identity(ROOT)
    dataset = E.EvaluationDataset(
        args.split_manifest,
        expected_sha256=args.split_manifest_sha256,
        split=args.split,
    )
    state, checkpoint_contract, checkpoint_metadata = K.load(
        args.checkpoint,
        expected_sha256=args.checkpoint_sha256,
        expected_contract_sha256=args.checkpoint_contract_sha256,
    )
    bc_config = E.validate_checkpoint_contract(
        checkpoint_contract,
        expected_config_sha256=args.checkpoint_config_sha256,
        expected_source_sha256=args.checkpoint_source_sha256,
        expected_active_depth=args.active_depth,
        root=ROOT,
    )
    objective_config = E.checkpoint_objective_config(bc_config)
    architecture, _, _ = E.checkpoint_architecture_components(bc_config)
    abi = E.abi_identity(bc_config)
    checkpoint_provenance = E.checkpoint_training_provenance(
        checkpoint_contract, bc_config
    )
    state_summary = E.validate_checkpoint_state(
        state,
        config=bc_config,
        metadata=checkpoint_metadata,
        contract=checkpoint_contract,
    )
    evaluation_config = E.EvaluationConfig(
        split=args.split,
        active_depth=args.active_depth,
        platform=args.platform,
        batch_size=args.batch_size,
        value_sigma=objective_config.value_sigma,
    )
    provenance = E.natural_provenance(dataset)
    evaluation_contract = E.bind_evaluation_contract(
        {
            "format": E.EVALUATION_CONTRACT_FORMAT,
            "version": E.EVALUATION_CONTRACT_VERSION,
            "checkpoint": {
                "checkpoint_sha256": args.checkpoint_sha256,
                "run_contract_sha256": args.checkpoint_contract_sha256,
                "config_sha256": args.checkpoint_config_sha256,
                "training_source_sha256": args.checkpoint_source_sha256,
                "training_data": checkpoint_contract["data"],
                "training_provenance": checkpoint_provenance,
            },
            "heldout_data": dataset.attestation,
            "evaluation_config": evaluation_config.to_dict(),
            "evaluation_config_sha256": evaluation_config.sha256,
            "model": E.evaluation_model_identity(
                checkpoint_contract, bc_config
            ),
            "abi": abi,
            "evaluation_source": evaluation_source,
            "runtime": runtime,
            "provenance": provenance,
        }
    )

    def forward(params, inputs):
        return jax.vmap(
            lambda item: E.checkpoint_actor_forward(
                params,
                item,
                bc_config,
                active_depth=args.active_depth,
                compute_dtype=jnp.bfloat16,
            )
        )(inputs)

    compiled_forward = jax.jit(forward)
    compiled_score = jax.jit(
        lambda outputs, batch: E.score_outputs(
            outputs, batch, value_sigma=objective_config.value_sigma
        )
    )
    accumulator = E.EvaluationAccumulator(
        records=len(dataset.records), boards=len(dataset.board_digests)
    )
    processed = 0
    progress_interval = 1_000
    next_progress = progress_interval
    started = time.monotonic()
    _emit(
        {
            "event": "start",
            "processed": 0,
            "samples": len(dataset),
            "batch_size": args.batch_size,
            "scan_chunk": E.EVALUATION_SCAN_CHUNK,
            "checkpoint_sha256": args.checkpoint_sha256,
            "checkpoint_training_kind": checkpoint_provenance[
                "training_kind"
            ],
            "checkpoint_architecture": architecture,
            "checkpoint_fork_arm": checkpoint_provenance.get("arm"),
            "evaluation_contract_sha256": evaluation_contract[
                "contract_sha256"
            ],
        }
    )
    for evaluation_batch in dataset.iter_batches(args.batch_size):
        outputs = compiled_forward(state.params, evaluation_batch.batch.inputs)
        rows = compiled_score(outputs, evaluation_batch.batch)
        jax.block_until_ready(rows)
        accumulator.add(rows, evaluation_batch)
        processed += int(evaluation_batch.batch.actions.shape[0])
        if processed >= next_progress or processed == len(dataset):
            elapsed = time.monotonic() - started
            _emit(
                {
                    "event": "progress",
                    "processed": processed,
                    "samples": len(dataset),
                    "elapsed_seconds": elapsed,
                    "samples_per_second": processed / elapsed,
                    "checkpoint_sha256": args.checkpoint_sha256,
                    "evaluation_contract_sha256": evaluation_contract[
                        "contract_sha256"
                    ],
                }
            )
            while next_progress <= processed:
                next_progress += progress_interval
    metrics = accumulator.finalize(
        config=objective_config,
        expected_samples=len(dataset),
    )

    # A long CPU evaluation is publishable only if every input and both source
    # ledgers are still byte-identical at the commit boundary.
    dataset.revalidate()
    if K.file_sha256(args.checkpoint) != args.checkpoint_sha256:
        raise E.EvaluationContractError("checkpoint changed during evaluation")
    revalidated_config = E.validate_checkpoint_contract(
        checkpoint_contract,
        expected_config_sha256=args.checkpoint_config_sha256,
        expected_source_sha256=args.checkpoint_source_sha256,
        expected_active_depth=args.active_depth,
        root=ROOT,
    )
    if (
        revalidated_config != bc_config
        or E.checkpoint_training_provenance(
            checkpoint_contract, revalidated_config
        )
        != checkpoint_provenance
    ):
        raise E.EvaluationContractError(
            "checkpoint training provenance changed during evaluation"
        )
    if E.evaluation_source_identity(ROOT) != evaluation_source:
        raise E.EvaluationContractError("evaluation source changed during evaluation")
    if E.abi_identity(revalidated_config) != abi:
        raise E.EvaluationContractError("evaluation ABI changed during evaluation")

    report = E.bind_report(
        {
            "format": E.REPORT_FORMAT,
            "version": E.REPORT_VERSION,
            "evaluation_contract": evaluation_contract,
            "checkpoint_state": state_summary,
            "checkpoint_metadata": checkpoint_metadata,
            "checkpoint_training_provenance": checkpoint_provenance,
            "heldout_data": dataset.attestation,
            "provenance": provenance,
            "metrics": metrics,
        }
    )
    E.write_report_atomic(args.out_report, report)
    _emit(
        {
            "event": "complete",
            "report_sha256": report["report_sha256"],
            "evaluation_contract_sha256": evaluation_contract["contract_sha256"],
            "checkpoint_sha256": args.checkpoint_sha256,
            "checkpoint_training_kind": checkpoint_provenance[
                "training_kind"
            ],
            "checkpoint_architecture": architecture,
            "checkpoint_fork_arm": checkpoint_provenance.get("arm"),
            "split_manifest_sha256": args.split_manifest_sha256,
            "split": args.split,
            "samples": len(dataset),
            "illegal_labels": metrics["count_weighted_actor_turns"][
                "illegal_labels"
            ],
            "paired_game_eval": False,
        }
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
