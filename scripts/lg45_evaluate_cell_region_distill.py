#!/usr/bin/env python3
"""Evaluate one authenticated Cell-Region distillation handoff on held-out data."""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Sequence


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import lg45_evaluate_bc as BASE_CLI


def _runtime_modules():
    import jax
    import jax.numpy as jnp
    import jaxlib
    import numpy as np

    from training.lg45 import cell_region_distill as D
    from training.lg45 import cell_region_distill_evaluation as DE
    from training.lg45 import cell_region_network as CR
    from training.lg45 import checkpoint as K
    from training.lg45 import evaluation as E
    from training.lg45.cell_region_spec import CELL_REGION_K32_SPEC

    return jax, jnp, jaxlib, np, D, DE, CR, K, E, CELL_REGION_K32_SPEC


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--checkpoint-sha256", required=True)
    parser.add_argument("--checkpoint-contract-sha256", required=True)
    parser.add_argument("--checkpoint-config-sha256", required=True)
    parser.add_argument("--checkpoint-source-sha256", required=True)
    parser.add_argument("--checkpoint-health", type=Path, required=True)
    parser.add_argument("--checkpoint-health-sha256", required=True)
    parser.add_argument("--base-distillation-contract", type=Path, required=True)
    parser.add_argument("--base-distillation-contract-file-sha256", required=True)
    parser.add_argument("--parent-checkpoint", type=Path, required=True)
    parser.add_argument("--parent-contract", type=Path, required=True)
    parser.add_argument("--parent-contract-file-sha256", required=True)
    parser.add_argument("--stage-parent-snapshot", type=Path, required=True)
    parser.add_argument("--stage-parent-manifest-file-sha256", required=True)
    parser.add_argument("--stage-parent-health", type=Path, required=True)
    parser.add_argument("--stage-parent-health-sha256", required=True)
    parser.add_argument("--trajectory-report", type=Path, required=True)
    parser.add_argument("--trajectory-report-file-sha256", required=True)
    parser.add_argument(
        "--active-depth", type=int, choices=(3,), required=True
    )
    parser.add_argument("--split-manifest", type=Path, required=True)
    parser.add_argument("--split-manifest-sha256", required=True)
    parser.add_argument("--split", choices=("development", "final"), required=True)
    parser.add_argument("--platform", choices=("cpu", "gpu"), required=True)
    parser.add_argument(
        "--batch-size", type=int, choices=BASE_CLI.SAFE_BATCH_SIZES, default=2
    )
    parser.add_argument("--out-report", type=Path, required=True)
    return parser


def _validate_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if os.path.lexists(os.fspath(args.out_report)):
        parser.error("--out-report must name a fresh path")
    if args.out_report.parent.is_symlink() or not args.out_report.parent.is_dir():
        parser.error("--out-report parent must be an existing non-symlink directory")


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


def _evidence(args, DE):
    return DE.EvidencePaths(
        base_contract=args.base_distillation_contract,
        base_contract_file_sha256=args.base_distillation_contract_file_sha256,
        parent_checkpoint=args.parent_checkpoint,
        parent_contract=args.parent_contract,
        parent_contract_file_sha256=args.parent_contract_file_sha256,
        stage_parent_snapshot=args.stage_parent_snapshot,
        stage_parent_manifest_file_sha256=args.stage_parent_manifest_file_sha256,
        stage_parent_health=args.stage_parent_health,
        stage_parent_health_sha256=args.stage_parent_health_sha256,
        checkpoint_health=args.checkpoint_health,
        checkpoint_health_sha256=args.checkpoint_health_sha256,
        trajectory_report=args.trajectory_report,
        trajectory_report_file_sha256=args.trajectory_report_file_sha256,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _validate_args(parser, args)
    BASE_CLI._configure_platform(args.platform)
    jax, jnp, jaxlib, np, D, DE, CR, K, E, cell_spec = _runtime_modules()

    runtime = BASE_CLI._runtime_identity(jax, jaxlib, np, args.platform)
    evaluation_source = DE.source_identity(ROOT)
    evidence = _evidence(args, DE)
    state, checkpoint_contract, checkpoint_metadata = K.load(
        args.checkpoint,
        expected_sha256=args.checkpoint_sha256,
        expected_contract_sha256=args.checkpoint_contract_sha256,
        registry={"CellRegionHandoffState": D.CellRegionHandoffState},
    )
    validated = DE.validate_handoff(
        state,
        checkpoint_contract,
        checkpoint_metadata,
        checkpoint_path=args.checkpoint,
        checkpoint_sha256=args.checkpoint_sha256,
        expected_config_sha256=args.checkpoint_config_sha256,
        expected_source_sha256=args.checkpoint_source_sha256,
        expected_active_depth=args.active_depth,
        evidence=evidence,
        root=ROOT,
    )
    gc.collect()
    dataset = E.EvaluationDataset(
        args.split_manifest,
        expected_sha256=args.split_manifest_sha256,
        split=args.split,
    )
    objective = validated.objective_config
    evaluation_config = E.EvaluationConfig(
        split=args.split,
        active_depth=args.active_depth,
        platform=args.platform,
        batch_size=args.batch_size,
        value_sigma=objective.value_sigma,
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
                "training_provenance": validated.training_provenance,
                "distillation_evidence": validated.evidence_identity,
            },
            "heldout_data": dataset.attestation,
            "evaluation_config": evaluation_config.to_dict(),
            "evaluation_config_sha256": evaluation_config.sha256,
            "model": validated.model_identity,
            "abi": validated.abi_identity,
            "evaluation_source": evaluation_source,
            "runtime": runtime,
            "provenance": provenance,
        }
    )

    def forward(params, inputs):
        return jax.vmap(
            lambda item: CR.actor_forward(
                params,
                item,
                cell_spec,
                active_depth=args.active_depth,
                compute_dtype=jnp.bfloat16,
            )
        )(inputs)

    compiled_forward = jax.jit(forward)
    compiled_score = jax.jit(
        lambda outputs, batch: E.score_outputs(
            outputs, batch, value_sigma=objective.value_sigma
        )
    )
    accumulator = E.EvaluationAccumulator(
        records=len(dataset.records), boards=len(dataset.board_digests)
    )
    processed = 0
    next_progress = 1_000
    started = time.monotonic()
    _emit(
        {
            "event": "start",
            "processed": 0,
            "samples": len(dataset),
            "batch_size": args.batch_size,
            "scan_chunk": E.EVALUATION_SCAN_CHUNK,
            "checkpoint_sha256": args.checkpoint_sha256,
            "checkpoint_training_kind": validated.training_provenance[
                "training_kind"
            ],
            "checkpoint_architecture": "cell-region-k32",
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
                next_progress += 1_000
    metrics = accumulator.finalize(config=objective, expected_samples=len(dataset))

    dataset.revalidate()
    DE.revalidate_evidence(
        contract=checkpoint_contract,
        checkpoint_path=args.checkpoint,
        checkpoint_sha256=args.checkpoint_sha256,
        evidence=evidence,
        root=ROOT,
    )
    if DE.source_identity(ROOT) != evaluation_source:
        raise DE.DistillEvaluationError(
            "distillation evaluation source changed during evaluation"
        )
    report = E.bind_report(
        {
            "format": E.REPORT_FORMAT,
            "version": E.REPORT_VERSION,
            "evaluation_contract": evaluation_contract,
            "checkpoint_state": validated.state_summary,
            "checkpoint_metadata": checkpoint_metadata,
            "checkpoint_training_provenance": validated.training_provenance,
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
            "checkpoint_training_kind": validated.training_provenance[
                "training_kind"
            ],
            "checkpoint_architecture": "cell-region-k32",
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
