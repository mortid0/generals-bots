#!/usr/bin/env python3
"""Score the LG-45 build type gate on every natural eligible held-out row.

The process reconstructs authenticated public observations exactly as the
held-out evaluator does, retains scores only in memory, and writes one fresh
digest-bound diagnostic JSON.  It does not tune or mutate the checkpoint and
does not claim gameplay or promotion evidence.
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

from scripts import lg45_evaluate_bc as BASE


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--checkpoint-sha256", required=True)
    parser.add_argument("--checkpoint-contract-sha256", required=True)
    parser.add_argument("--checkpoint-config-sha256", required=True)
    parser.add_argument("--checkpoint-source-sha256", required=True)
    parser.add_argument(
        "--active-depth", type=int, choices=(3, 7, 9, 11), required=True
    )
    parser.add_argument("--split-manifest", type=Path, required=True)
    parser.add_argument("--split-manifest-sha256", required=True)
    parser.add_argument("--split", choices=("development", "final"), required=True)
    parser.add_argument("--platform", choices=("cpu", "gpu"), required=True)
    parser.add_argument(
        "--batch-size", type=int, choices=BASE.SAFE_BATCH_SIZES, default=16
    )
    parser.add_argument("--bias-min", type=float, default=-8.0)
    parser.add_argument("--bias-max", type=float, default=8.0)
    parser.add_argument("--bias-step", type=float, default=0.25)
    parser.add_argument("--ece-bins", type=int, default=15)
    parser.add_argument("--out-report", type=Path, required=True)
    parser.add_argument(
        "--preflight-only",
        action="store_true",
        help="validate identities/state on CPU without inference or publication",
    )
    return parser


def _validate_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")
    if os.path.lexists(os.fspath(args.out_report)):
        parser.error("--out-report must name a fresh path")
    if args.out_report.parent.is_symlink() or not args.out_report.parent.is_dir():
        parser.error(
            "--out-report parent must be an existing non-symlink directory"
        )
    if args.preflight_only and args.platform != "cpu":
        parser.error("--preflight-only requires --platform cpu")


def _runtime_modules():
    import jax
    import jax.numpy as jnp
    import jaxlib
    import numpy as np

    from training import policy as P
    from training.lg45 import build_calibration as C
    from training.lg45 import checkpoint as K
    from training.lg45 import evaluation as E

    return jax, jnp, jaxlib, np, P, C, K, E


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


def _score_batch(jax, jnp, P, outputs, batch):
    """Return raw type-head fields; the host keeps only eligible rows."""

    def score_one(output, move_mask8, build_mask, action):
        distribution = P.make_dist(output, move_mask8, build_mask)
        decoded = P.decode_action(
            action, output.build_logits.shape[0], output.build_logits.shape[1]
        )
        safe_build = jnp.clip(
            decoded.conditional_index, 0, distribution.build_site_logp.size - 1
        )
        is_build = decoded.action_type == P.TYPE_BUILD
        eligible = distribution.build_any
        build_logp = distribution.type_logp[P.TYPE_BUILD]
        move_logp = distribution.type_logp[P.TYPE_MOVE]
        pass_logp = distribution.type_logp[P.TYPE_PASS]
        conditional_logp = jnp.where(
            is_build, distribution.build_site_logp[safe_build], jnp.float32(0.0)
        )
        conditional_correct = is_build & (
            jnp.argmax(distribution.build_site_logp) == safe_build
        )
        return (
            eligible,
            jnp.where(eligible, jnp.exp(build_logp), jnp.float32(0.0)),
            jnp.where(
                eligible,
                build_logp - move_logp,
                jnp.float32(0.0),
            ),
            jnp.where(
                eligible,
                build_logp - pass_logp,
                jnp.float32(0.0),
            ),
            is_build,
            jnp.sum(build_mask, dtype=jnp.int32),
            conditional_logp,
            conditional_correct,
        )

    return jax.vmap(score_one)(
        outputs,
        batch.inputs.move_mask8,
        batch.inputs.build_mask,
        batch.actions,
    )


def _architecture_model_identity(C, E, checkpoint_contract, training_config):
    architecture, _, _ = E.checkpoint_architecture_components(training_config)
    if architecture not in C.SUPPORTED_MODEL_ARCHITECTURES:
        raise C.BuildCalibrationError(
            f"build calibration does not support architecture {architecture!r}"
        )
    model = E.evaluation_model_identity(checkpoint_contract, training_config)
    declared = model.get("architecture")
    if declared is None:
        model = {**model, "architecture": architecture}
    elif declared != architecture:
        raise C.BuildCalibrationError(
            "checkpoint model architecture differs from evaluator dispatch"
        )
    objective = E.checkpoint_objective_config(training_config)
    if (
        model.get("active_depth") != objective.active_depth
        or model.get("parameter_count")
        != C.MODEL_PARAMETER_COUNTS.get(architecture)
    ):
        raise C.BuildCalibrationError(
            "checkpoint model identity differs from frozen architecture ledger"
        )
    return architecture, model


def _forward_batch(jax, jnp, E, params, inputs, training_config, active_depth):
    return jax.vmap(
        lambda item: E.checkpoint_actor_forward(
            params,
            item,
            training_config,
            active_depth=active_depth,
            compute_dtype=jnp.bfloat16,
        )
    )(inputs)


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _validate_args(parser, args)
    BASE._configure_platform(args.platform)
    (
        jax,
        jnp,
        jaxlib,
        np,
        P,
        C,
        K,
        E,
    ) = _runtime_modules()

    config = C.BuildCalibrationConfig(
        split=args.split,
        active_depth=args.active_depth,
        platform=args.platform,
        batch_size=args.batch_size,
        bias_min=args.bias_min,
        bias_max=args.bias_max,
        bias_step=args.bias_step,
        ece_bins=args.ece_bins,
    )
    runtime = BASE._runtime_identity(jax, jaxlib, np, args.platform)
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
    training_config = E.validate_checkpoint_contract(
        checkpoint_contract,
        expected_config_sha256=args.checkpoint_config_sha256,
        expected_source_sha256=args.checkpoint_source_sha256,
        expected_active_depth=args.active_depth,
        root=ROOT,
    )
    architecture, model_identity = _architecture_model_identity(
        C, E, checkpoint_contract, training_config
    )
    training_provenance = E.checkpoint_training_provenance(
        checkpoint_contract, training_config
    )
    state_summary = E.validate_checkpoint_state(
        state,
        config=training_config,
        metadata=checkpoint_metadata,
        contract=checkpoint_contract,
    )
    if state_summary.get("parameter_count") != model_identity["parameter_count"]:
        raise C.BuildCalibrationError(
            "checkpoint state size differs from frozen model identity"
        )
    if state_summary.get("architecture", architecture) != architecture:
        raise C.BuildCalibrationError(
            "checkpoint state architecture differs from evaluator dispatch"
        )
    abi = E.abi_identity(training_config)
    baseline_source = E.evaluation_source_identity(ROOT)
    diagnostic_source = C.source_identity(ROOT)
    _, partition = C.canonical_board_partition(dataset.board_digests, config)
    provenance = {
        "diagnostic_kind": "natural-build-type-calibration",
        "diagnostic_only": True,
        "natural_distribution": True,
        "all_authenticated_labels": True,
        "manifest_order": True,
        "row_selection": config.row_selection,
        "canonical_board_partition": True,
        "d4_augmentation": False,
        "d4_symmetry": 0,
        "persistent_feature_cache": False,
        "paired_game_eval": False,
        "promotion_evidence": False,
        "interpretation": (
            "Build-gate ranking/calibration diagnostic only; strength and "
            "promotion still require paired gameplay arenas."
        ),
    }
    contract = C.bind_contract(
        {
            "format": C.CONTRACT_FORMAT,
            "version": C.CONTRACT_VERSION,
            "diagnostic_only": True,
            "checkpoint": {
                "checkpoint_sha256": args.checkpoint_sha256,
                "run_contract_sha256": args.checkpoint_contract_sha256,
                "config_sha256": args.checkpoint_config_sha256,
                "training_source_sha256": args.checkpoint_source_sha256,
                "training_data": checkpoint_contract["data"],
                "training_provenance": training_provenance,
            },
            "heldout_data": dataset.attestation,
            "config": config.to_dict(),
            "config_sha256": config.sha256,
            "partition": partition,
            "model": model_identity,
            "abi": abi,
            "baseline_evaluation_source": baseline_source,
            "diagnostic_source": diagnostic_source,
            "runtime": runtime,
            "provenance": provenance,
        }
    )

    def revalidate_external_identities() -> None:
        dataset.revalidate()
        if K.file_sha256(args.checkpoint) != args.checkpoint_sha256:
            raise C.BuildCalibrationError("checkpoint changed during diagnostic")
        revalidated_training = E.validate_checkpoint_contract(
            checkpoint_contract,
            expected_config_sha256=args.checkpoint_config_sha256,
            expected_source_sha256=args.checkpoint_source_sha256,
            expected_active_depth=args.active_depth,
            root=ROOT,
        )
        revalidated_architecture, revalidated_model = _architecture_model_identity(
            C, E, checkpoint_contract, revalidated_training
        )
        if (
            revalidated_training != training_config
            or revalidated_architecture != architecture
            or revalidated_model != model_identity
            or E.checkpoint_training_provenance(
                checkpoint_contract, revalidated_training
            )
            != training_provenance
            or E.evaluation_source_identity(ROOT) != baseline_source
            or E.abi_identity(revalidated_training) != abi
            or C.source_identity(ROOT) != diagnostic_source
        ):
            raise C.BuildCalibrationError(
                "checkpoint, architecture, ABI, or source identity changed"
            )

    if args.preflight_only:
        revalidate_external_identities()
        if os.path.lexists(os.fspath(args.out_report)):
            raise C.BuildCalibrationError(
                "fresh report path changed during CPU preflight"
            )
        _emit(
            {
                "event": "preflight_complete",
                "architecture": architecture,
                "checkpoint_sha256": args.checkpoint_sha256,
                "contract_sha256": contract["contract_sha256"],
                "diagnostic_source_sha256": diagnostic_source["source_sha256"],
                "evaluation_source_sha256": baseline_source["source_sha256"],
                "heldout_attestation_sha256": dataset.attestation[
                    "attestation_sha256"
                ],
                "model": model_identity,
                "output_fresh": True,
                "platform": args.platform,
                "publication": False,
            }
        )
        return 0

    def forward(params, inputs):
        return _forward_batch(
            jax,
            jnp,
            E,
            params,
            inputs,
            training_config,
            args.active_depth,
        )

    compiled_forward = jax.jit(forward)
    compiled_score = jax.jit(
        lambda outputs, batch: _score_batch(jax, jnp, P, outputs, batch)
    )
    fields: list[list[np.ndarray]] = [[] for _ in range(9)]
    processed = 0
    eligible_total = 0
    next_progress = 1_000
    started = time.monotonic()
    _emit(
        {
            "event": "start",
            "checkpoint_sha256": args.checkpoint_sha256,
            "contract_sha256": contract["contract_sha256"],
            "samples": len(dataset),
            "batch_size": args.batch_size,
            "split": args.split,
            "architecture": architecture,
            "diagnostic_only": True,
        }
    )
    for evaluation_batch in dataset.iter_batches(args.batch_size):
        outputs = compiled_forward(state.params, evaluation_batch.batch.inputs)
        scored = compiled_score(outputs, evaluation_batch.batch)
        jax.block_until_ready(scored)
        (
            eligible,
            probability,
            build_minus_move,
            build_minus_pass,
            is_build,
            legal_count,
            conditional_logp,
            conditional_correct,
        ) = [np.asarray(jax.device_get(value)) for value in scored]
        eligible = eligible.astype(bool, copy=False)
        if np.any(is_build.astype(bool, copy=False) & ~eligible):
            raise C.BuildCalibrationError(
                "authenticated build label is not build-eligible"
            )
        if np.any(eligible):
            fields[0].append(probability[eligible])
            fields[1].append(build_minus_move[eligible])
            fields[2].append(build_minus_pass[eligible])
            fields[3].append(is_build[eligible])
            fields[4].append(
                np.asarray(jax.device_get(evaluation_batch.batch.phases))[eligible]
            )
            fields[5].append(legal_count[eligible])
            fields[6].append(
                np.asarray(jax.device_get(evaluation_batch.board_indices))[eligible]
            )
            fields[7].append(conditional_logp[eligible])
            fields[8].append(conditional_correct[eligible])
            eligible_total += int(eligible.sum())
        processed += int(eligible.size)
        if processed >= next_progress or processed == len(dataset):
            elapsed = time.monotonic() - started
            _emit(
                {
                    "event": "progress",
                    "processed": processed,
                    "eligible": eligible_total,
                    "samples": len(dataset),
                    "elapsed_seconds": elapsed,
                    "samples_per_second": processed / max(elapsed, 1.0e-12),
                    "checkpoint_sha256": args.checkpoint_sha256,
                    "contract_sha256": contract["contract_sha256"],
                }
            )
            while next_progress <= processed:
                next_progress += 1_000

    if any(not chunks for chunks in fields):
        raise C.BuildCalibrationError("natural eligible score population is empty")
    rows = C.BuildCalibrationRows(
        *(np.ascontiguousarray(np.concatenate(chunks)) for chunks in fields)
    )
    metrics, observed_partition, row_identity = C.analyze(
        rows,
        board_digests=dataset.board_digests,
        config=config,
    )
    if observed_partition != partition:
        raise C.BuildCalibrationError("canonical-board partition changed")
    if row_identity["samples"] != eligible_total:
        raise C.BuildCalibrationError("eligible-row counter differs from score rows")

    # Revalidate every external identity after the long scan and before the
    # exclusive report publication.
    revalidate_external_identities()
    report = C.bind_report(
        {
            "format": C.REPORT_FORMAT,
            "version": C.REPORT_VERSION,
            "diagnostic_only": True,
            "contract": contract,
            "checkpoint_state": state_summary,
            "checkpoint_metadata": checkpoint_metadata,
            "checkpoint_training_provenance": training_provenance,
            "heldout_data": dataset.attestation,
            "eligible_rows_identity": row_identity,
            "metrics": metrics,
            "provenance": provenance,
        }
    )
    C.write_report_atomic(args.out_report, report)
    elapsed = time.monotonic() - started
    _emit(
        {
            "event": "complete",
            "report_sha256": report["report_sha256"],
            "contract_sha256": contract["contract_sha256"],
            "checkpoint_sha256": args.checkpoint_sha256,
            "architecture": architecture,
            "samples": len(dataset),
            "eligible": eligible_total,
            "builds": row_identity["builds"],
            "selected_calibration_bias": metrics["selected_calibration_bias"][
                "bias"
            ],
            "elapsed_seconds": elapsed,
            "paired_game_eval": False,
            "promotion_evidence": False,
        }
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
