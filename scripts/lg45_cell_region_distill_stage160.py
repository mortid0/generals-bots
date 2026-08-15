#!/usr/bin/env python3
"""Snapshot and run the bounded TYPE1 Cell-Region step160→192 stage."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import lg45_cell_region_distill as BASE_DISTILL
from scripts import lg45_cell_region_distill_continuation as PRIOR_RUNNER
from scripts import lg45_cell_region_distill_fork as FORK_RUNNER
from scripts import lg45_train_bc as BASE
from scripts import lg45_train_experimental_pilot as PILOT_RUNNER


SOURCE_FORMAT = "generals-bots.lg45-cell-region-distill-stage160-source"
SOURCE_VERSION = 1
HEALTH_FORMAT = "generals-bots.lg45-cell-region-distill-stage160-health"
HEALTH_VERSION = 1
SOURCE_FILES = (
    "training/lg45/cell_region_distill_stage160.py",
    "scripts/lg45_cell_region_distill_stage160.py",
)


def _canonical_json(value: Any) -> bytes:
    return json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


def _identity_sha256(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value)).hexdigest()


def source_identity(root: Path = ROOT) -> dict[str, Any]:
    files = {}
    for relative in SOURCE_FILES:
        path = root / relative
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"continuation source dependency is unsafe: {relative}")
        files[relative] = BASE._file_sha256(path)
    value = {
        "format": SOURCE_FORMAT,
        "version": SOURCE_VERSION,
        "algorithm": "sha256",
        "prior_continuation_source": PRIOR_RUNNER.source_identity(root),
        "files": files,
    }
    value["source_sha256"] = _identity_sha256(value)
    return value


def _emit(value: Mapping[str, Any]) -> None:
    print(_canonical_json(dict(value)).decode("ascii"), flush=True)


def _add_stage_parent_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--stage-parent-run-dir", type=Path, required=True)
    parser.add_argument("--stage-parent-checkpoint", type=Path, required=True)
    parser.add_argument("--stage-parent-checkpoint-sha256", required=True)
    parser.add_argument("--stage-parent-contract-sha256", required=True)
    parser.add_argument("--stage-parent-health-sha256", required=True)
    parser.add_argument("--stage-parent-snapshot", type=Path, required=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    snapshot = subparsers.add_parser("snapshot-stage-parent")
    _add_stage_parent_arguments(snapshot)
    snapshot.add_argument("--platform", choices=("cpu",), default="cpu")
    train = subparsers.add_parser("train")
    BASE_DISTILL._add_parent_arguments(train)
    FORK_RUNNER._add_snapshot_arguments(train)
    train.add_argument("--parent-snapshot-sha256", required=True)
    train.add_argument("--teacher-cache", type=Path, required=True)
    train.add_argument("--teacher-cache-contract-sha256", required=True)
    _add_stage_parent_arguments(train)
    train.add_argument("--stage-parent-snapshot-sha256", required=True)
    train.add_argument("--continuation-id", required=True)
    train.add_argument("--out-dir", type=Path, required=True)
    train.add_argument("--updates", type=int, required=True)
    train.add_argument("--checkpoint-every", type=int, default=16)
    train.add_argument("--log-every", type=int, default=1)
    train.add_argument("--resume-latest", action="store_true")
    train.add_argument("--dry-run", action="store_true")
    return parser


def _validate_args(parser: argparse.ArgumentParser, args) -> None:
    if args.command == "snapshot-stage-parent":
        return
    BASE_DISTILL._validate_args(parser, args)
    if args.distill_parent_step != 64:
        parser.error("continuation base parent step must equal 64")
    if args.updates <= 0 or args.updates > 32:
        parser.error("continuation updates must lie in 1..32")
    if args.checkpoint_every <= 0 or args.log_every <= 0:
        parser.error("checkpoint/log cadence must be positive")


def _strict_health(path: Path) -> tuple[bytes, list[dict[str, Any]]]:
    if path.is_symlink() or not path.is_file():
        raise ValueError("stage parent health is missing or unsafe")
    payload = path.read_bytes()
    if not payload or not payload.endswith(b"\n"):
        raise ValueError("stage parent health is incomplete")
    records = []
    for raw in payload.splitlines():
        try:
            value = json.loads(
                raw,
                object_pairs_hook=lambda pairs: FORK_RUNNER._pairs(
                    pairs, "continuation health"
                ),
                parse_constant=lambda token: FORK_RUNNER._reject(
                    token, "continuation health"
                ),
            )
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ValueError("stage parent health is unreadable") from error
        if type(value) is not dict or raw != _canonical_json(value):
            raise ValueError("stage parent health is not canonical")
        records.append(value)
    return payload, records


def _validate_parent_health(
    path: Path,
    *,
    expected_sha256: str,
    expected_contract_sha256: str,
    expected_checkpoint_sha256: str,
    expected_step: int,
) -> dict[str, Any]:
    payload, records = _strict_health(path)
    if hashlib.sha256(payload).hexdigest() != expected_sha256:
        raise ValueError("stage parent health digest differs")
    complete = records[-1]
    if (
        complete.get("event") != "complete"
        or complete.get("contract_sha256") != expected_contract_sha256
        or complete.get("checkpoint_sha256") != expected_checkpoint_sha256
        or complete.get("step") != expected_step
        or complete.get("optimizer_step") != expected_step
        or complete.get("examples_seen") != expected_step * 8
        or complete.get("sampler_cursor") != expected_step * 8
    ):
        raise ValueError("stage parent health completion differs")
    return complete


def _base_config_from_fork_contract(contract, D):
    try:
        value = contract["config"]
    except (KeyError, TypeError) as error:
        raise ValueError("stage parent lacks the base config lineage") from error
    return D.DistillConfig.from_dict(value)


def _snapshot(args) -> int:
    import jax

    from training.lg45 import cell_region_distill as D
    from training.lg45 import cell_region_distill_continuation as PC
    from training.lg45 import cell_region_distill_fork as F
    from training.lg45 import cell_region_distill_stage160 as C
    from training.lg45 import checkpoint as K

    if jax.default_backend() != "cpu":
        raise C.DistillContinuationError("stage snapshot must run on CPU")
    contract = FORK_RUNNER._strict_contract(
        args.stage_parent_run_dir / "contract.json", K
    )
    if (
        contract["contract_sha256"] != args.stage_parent_contract_sha256
        or contract.get("source") != PRIOR_RUNNER.source_identity(ROOT)
        or contract.get("continuation", {}).get("format") != PC.CONTINUATION_FORMAT
        or contract.get("continuation", {}).get("arm") != C.ARM
        or contract.get("continuation", {}).get("dynamic_early_pass_type_multiplier") != 1.0
        or contract.get("continuation", {}).get("training_window", {}).get("end_exclusive")
        != C.PARENT_EXAMPLES
    ):
        raise C.DistillContinuationError("stage parent contract differs")
    _validate_parent_health(
        args.stage_parent_run_dir / "health.jsonl",
        expected_sha256=args.stage_parent_health_sha256,
        expected_contract_sha256=args.stage_parent_contract_sha256,
        expected_checkpoint_sha256=args.stage_parent_checkpoint_sha256,
        expected_step=C.PARENT_STEP,
    )
    config = _base_config_from_fork_contract(contract, D)
    manifest = F.create_parent_snapshot(
        source_run=args.stage_parent_run_dir,
        source_checkpoint=args.stage_parent_checkpoint,
        expected_checkpoint_sha256=args.stage_parent_checkpoint_sha256,
        expected_contract_sha256=args.stage_parent_contract_sha256,
        destination=args.stage_parent_snapshot,
        base_config=config,
        source_identity=source_identity(ROOT),
        expected_step=C.PARENT_STEP,
    )
    reopened = F.open_parent_snapshot(
        args.stage_parent_snapshot,
        expected_snapshot_sha256=manifest["snapshot_sha256"],
        base_config=config,
    )
    if (
        reopened[3] != manifest
        or reopened[1] != contract
        or source_identity(ROOT) != manifest["source"]
    ):
        raise C.DistillContinuationError("stage snapshot reopen differs")
    _emit(
        {
            "event": "cell_region_distill_stage160_parent_snapshot_complete",
            "snapshot": manifest,
            "checkpoint_sha256": manifest["checkpoint_sha256"],
            "snapshot_sha256": manifest["snapshot_sha256"],
        }
    )
    return 0


def _metadata(summary, contract, layout, C):
    return C.checkpoint_metadata(
        summary, contract=contract, parameter_layout=layout
    )


def _validate_loaded_metadata(metadata, expected, rolling, C):
    required = {
        **dict(expected),
        "rolling_slot": rolling.slot,
        "save_generation": rolling.generation,
    }
    if metadata != required:
        raise C.DistillContinuationError("continuation checkpoint metadata differs")


def _health(contract, event, summary, **extra):
    return {
        "format": HEALTH_FORMAT,
        "version": HEALTH_VERSION,
        "event": event,
        "contract_sha256": contract["contract_sha256"],
        **dict(summary),
        **extra,
    }


def _load_stage_parent(args, context, original_snapshot, base_contract, modules, C, F, PC):
    jax, jnp, np, BC, CKF, D, CR, K, P, N, R, cell_spec, base_spec, L = modules
    del jax, jnp, np, BC, CKF, CR, K, P, N, R, cell_spec, base_spec, L
    state, contract, metadata, snapshot = F.open_parent_snapshot(
        args.stage_parent_snapshot,
        expected_snapshot_sha256=args.stage_parent_snapshot_sha256,
        base_config=context["config"],
    )
    prior = contract.get("continuation", {})
    if (
        snapshot.get("source") != source_identity(ROOT)
        or snapshot.get("checkpoint_sha256") != args.stage_parent_checkpoint_sha256
        or snapshot.get("run_contract_sha256") != args.stage_parent_contract_sha256
        or contract.get("source") != PRIOR_RUNNER.source_identity(ROOT)
        or prior.get("format") != PC.CONTINUATION_FORMAT
        or prior.get("arm") != C.ARM
        or prior.get("dynamic_early_pass_type_multiplier") != C.EARLY_PASS_MULTIPLIER
        or prior.get("base_distillation_contract_sha256") != base_contract["contract_sha256"]
        or prior.get("input_cache") != context["input_identity"]
        or prior.get("teacher_cache") != context["teacher_identity"]
        or prior.get("training_window", {}).get("end_exclusive") != C.PARENT_EXAMPLES
    ):
        raise C.DistillContinuationError("stage parent snapshot lineage differs")
    layout = D.production_parameter_layout(context["cell_spec"])
    summary = PC.validate_continuation_state(
        state,
        context["config"],
        metadata=metadata,
    )
    if summary["step"] != C.PARENT_STEP or summary["sampler_cursor"] != C.PARENT_EXAMPLES:
        raise C.DistillContinuationError("stage parent final clock differs")
    expected = PRIOR_RUNNER._metadata(summary, contract, layout, PC)
    if metadata != {**expected, "rolling_slot": 0, "save_generation": 2}:
        raise C.DistillContinuationError("stage parent checkpoint metadata differs")
    C._strict_parent_summary(
        {name: summary[name] for name in (
            "step", "examples_seen", "sampler_epoch", "sampler_cursor",
            "optimizer_step", "fresh_parameter_count", "gradient_accumulation_steps",
        )}
    )
    _validate_parent_health(
        args.stage_parent_run_dir / "health.jsonl",
        expected_sha256=args.stage_parent_health_sha256,
        expected_contract_sha256=args.stage_parent_contract_sha256,
        expected_checkpoint_sha256=args.stage_parent_checkpoint_sha256,
        expected_step=C.PARENT_STEP,
    )
    return state, snapshot, contract


def _train(args) -> int:
    modules = BASE_DISTILL._runtime_modules()
    jax, jnp, np, BC, CKF, D, CR, K, P, N, R, cell_spec, base_spec, L = modules
    del BC, P, N, R, base_spec, L
    from training.lg45 import cell_region_distill_continuation as PC
    from training.lg45 import cell_region_distill_fork as F
    from training.lg45 import cell_region_distill_stage160 as C

    PILOT_RUNNER._guard_disjoint(args.parent_checkpoint, args.parent_run_dir, args.out_dir)
    PILOT_RUNNER._guard_cache_disjoint(args.shared_materialization_cache, args.out_dir)
    PILOT_RUNNER._guard_cache_disjoint(args.teacher_cache, args.out_dir)
    FORK_RUNNER._guard_tree_disjoint(args.distill_parent_run_dir, args.out_dir, "base distill run")
    FORK_RUNNER._guard_tree_disjoint(args.parent_snapshot, args.out_dir, "base parent snapshot")
    FORK_RUNNER._guard_tree_disjoint(args.stage_parent_run_dir, args.out_dir, "stage parent run")
    FORK_RUNNER._guard_tree_disjoint(args.stage_parent_snapshot, args.out_dir, "stage parent snapshot")
    context = BASE_DISTILL._load_context(args, modules)
    teacher = FORK_RUNNER._teacher(args, context, D)
    context["teacher_identity"] = teacher.identity
    _, _, original_snapshot, base_contract = FORK_RUNNER._load_parent(
        args, context, modules, F
    )
    stage_state, stage_snapshot, stage_contract = _load_stage_parent(
        args, context, original_snapshot, base_contract, modules, C, F, PC
    )
    if base_contract["distillation"]["teacher_cache"] != teacher.identity:
        raise C.DistillContinuationError("base teacher identity differs")
    layout = D.production_parameter_layout(cell_spec)
    exposure_batch = context["materialized"].batch(
        C.TRAINING_ROW_START, C.TRAINING_ROW_END_EXCLUSIVE - C.TRAINING_ROW_START
    )
    exposure_teacher = teacher.batch(
        C.TRAINING_ROW_START, C.TRAINING_ROW_END_EXCLUSIVE - C.TRAINING_ROW_START
    )
    exposure = C.audit_training_window(
        phases=jax.device_get(exposure_batch.phases),
        actions=jax.device_get(exposure_batch.actions),
        move_mask8=jax.device_get(exposure_batch.inputs.move_mask8),
        build_mask=jax.device_get(exposure_batch.inputs.build_mask),
        teacher_type_logits=jax.device_get(exposure_teacher.type_logits),
        record_indices=jax.device_get(exposure_batch.record_indices),
        ticks=jax.device_get(exposure_batch.ticks),
    )
    source = source_identity(ROOT)
    runtime = {
        "requested_platform": args.platform,
        "compute_dtype": context["config"].compute_dtype,
        "master_dtype": "float32",
        "algorithm": "sequential-physical-b1-stage160-type1-continuation",
        "identity": BASE._jsonable(BASE._runtime_identity(jax, np, context["device"])),
        "requirements": BASE._jsonable(context["requirements"]),
    }
    contract = C.build_run_contract(
        continuation_id=args.continuation_id,
        stage_parent_snapshot=stage_snapshot,
        stage_parent_health_sha256=args.stage_parent_health_sha256,
        base_contract=base_contract,
        input_cache=context["input_identity"],
        teacher_cache=teacher.identity,
        training_exposure=exposure,
        source=source,
        runtime=runtime,
    )
    summary = C.validate_continuation_state(stage_state, context["config"])
    dry = {
        "format": HEALTH_FORMAT,
        "version": HEALTH_VERSION,
        "event": "train_dry_run",
        "writes_performed": False,
        "contract": contract,
        "stage_parent_contract_sha256": stage_contract["contract_sha256"],
        "stage_parent_state": summary,
        "parameter_layout": layout.to_dict(),
        "training_exposure": exposure,
        "planned_additional_updates": args.updates,
        "planned_end_step": summary["step"] + args.updates,
        "planned_rows": [
            summary["sampler_cursor"],
            summary["sampler_cursor"] + args.updates * C.ACCUMULATION_STEPS,
        ],
        "device": context["device"],
    }
    # Full live-input revalidation before any output mutation.
    BASE_DISTILL._revalidate(args, context, modules, teacher_identity=teacher.identity)
    if source_identity(ROOT) != source:
        raise C.DistillContinuationError("continuation source changed")
    reopened_stage = F.open_parent_snapshot(
        args.stage_parent_snapshot,
        expected_snapshot_sha256=args.stage_parent_snapshot_sha256,
        base_config=context["config"],
    )
    if reopened_stage[3] != stage_snapshot or C.validate_training_exposure(exposure) != exposure:
        raise C.DistillContinuationError("continuation stage/exposure changed")
    if args.dry_run:
        BASE.guard_fresh_output(args.out_dir)
        _emit(dry)
        return 0

    child, lineage = CR.partial_initialize_from_v2(
        context["parent_state"].params,
        jax.random.PRNGKey(context["config"].initialization_seed),
        cell_spec,
        parent_sha256=context["parent"].checkpoint_sha256,
    )
    copied, initial_fresh, observed_layout = D.partition_cell_region_parameters(child, lineage)
    if (
        observed_layout != layout
        or lineage != base_contract["distillation"]["initialization"]
        or tuple(stage_state.trainable_params) != layout.fresh_names
    ):
        raise C.DistillContinuationError("continuation reconstruction differs")
    template = D.parameter_template(child)
    del child, initial_fresh, context["parent_state"]
    gc.collect()
    if args.resume_latest:
        BASE._guard_resume_output(args.out_dir)
        if (args.out_dir / "contract.json").read_bytes() != K.canonical_json(contract) + b"\n":
            raise C.DistillContinuationError("resume continuation contract differs")
        state, loaded_contract, metadata, rolling = CKF.load_generation_checkpoint(
            args.out_dir / "checkpoints",
            expected_contract_sha256=contract["contract_sha256"],
            registry={
                "CellRegionDistillState": D.CellRegionDistillState,
                "AdamState": type(stage_state.optimizer),
            },
        )
        if loaded_contract != contract:
            raise C.DistillContinuationError("loaded continuation contract differs")
        summary = C.validate_continuation_state(state, context["config"], metadata=metadata)
        _validate_loaded_metadata(metadata, _metadata(summary, contract, layout, C), rolling, C)
        generation = rolling.generation
        resumed = True
    else:
        BASE.guard_fresh_output(args.out_dir)
        args.out_dir.mkdir(parents=True, exist_ok=False)
        K.write_json_atomic(args.out_dir / "contract.json", contract)
        state = stage_state
        generation = 0
        rolling = CKF.save_generation_checkpoint(
            args.out_dir / "checkpoints",
            state,
            contract,
            step=summary["step"],
            generation=generation,
            metadata=_metadata(summary, contract, layout, C),
        )
        resumed = False
    if summary["continuation_updates"] + args.updates > C.ADDITIONAL_UPDATES:
        raise C.DistillContinuationError("continuation would exceed step192")
    D.validate_cache_window(summary, context["config"], args.updates)
    health_path = args.out_dir / "health.jsonl"
    BASE._verify_existing_health(health_path)
    BASE._append_jsonl(
        health_path,
        _health(
            contract,
            "resume" if resumed else "start",
            summary,
            checkpoint_sha256=rolling.sha256,
            save_generation=rolling.generation,
            time_unix=time.time(),
        ),
        K,
    )
    forward = D.make_cell_region_student_forward(template, cell_spec)

    def compiled_update(state_value, copied_value, inputs, teachers, phases, multiplier):
        return F.train_step(
            state_value,
            copied_value,
            inputs,
            teachers,
            phases,
            context["config"],
            multiplier,
            student_forward=forward,
        )

    update = jax.jit(compiled_update)
    dynamic_multiplier = jnp.asarray(C.EARLY_PASS_MULTIPLIER, jnp.float32)
    last_saved = rolling.step
    started = time.perf_counter()
    for local in range(args.updates):
        cursor = int(np.asarray(jax.device_get(state.sampler_cursor)))
        batch = context["materialized"].batch(cursor, C.ACCUMULATION_STEPS)
        teacher_batch = teacher.batch(cursor, C.ACCUMULATION_STEPS)
        update_started = time.perf_counter()
        state, diagnostics = update(
            state, copied, batch.inputs, teacher_batch, batch.phases, dynamic_multiplier
        )
        diagnostics = jax.device_get(diagnostics)
        summary = C.validate_continuation_state(state, context["config"])
        final = local + 1 == args.updates
        if summary["step"] % args.checkpoint_every == 0 or final:
            generation += 1
            rolling = CKF.save_generation_checkpoint(
                args.out_dir / "checkpoints",
                state,
                contract,
                step=summary["step"],
                generation=generation,
                metadata=_metadata(summary, contract, layout, C),
            )
            last_saved = summary["step"]
        if summary["step"] % args.log_every == 0 or final:
            loss = {
                name: float(np.asarray(value))
                for name, value in zip(diagnostics.loss._fields, diagnostics.loss, strict=True)
            }
            event = _health(
                contract,
                "update",
                summary,
                loss=loss,
                early_pass_eligible_count=loss["early_pass_eligible"] * C.ACCUMULATION_STEPS,
                gradient_norm=float(np.asarray(diagnostics.gradient_norm)),
                clipped_gradient_norm=float(np.asarray(diagnostics.clipped_gradient_norm)),
                learning_rate=float(np.asarray(diagnostics.learning_rate)),
                dynamic_early_pass_type_multiplier=float(np.asarray(dynamic_multiplier)),
                update_seconds=time.perf_counter() - update_started,
                checkpoint_sha256=rolling.sha256 if last_saved == summary["step"] else None,
                time_unix=time.time(),
            )
            scalars = (*loss.values(), event["gradient_norm"], event["clipped_gradient_norm"])
            if not all(math.isfinite(value) for value in scalars):
                raise C.DistillContinuationError("continuation health is non-finite")
            BASE._append_jsonl(health_path, event, K)
            _emit(event)
    handoff = D.materialize_handoff(copied, state, template)
    handoff_path = args.out_dir / f"handoff-step-{summary['step']:06d}.checkpoint"
    if os.path.lexists(os.fspath(handoff_path)):
        raise FileExistsError("continuation handoff already exists")
    handoff_sha = K.save(
        handoff_path,
        handoff,
        contract,
        metadata={
            **_metadata(summary, contract, layout, C),
            "optimizer_state": "absent-reset-required",
            "supervised_child_clocks": "reset-required",
        },
    )
    BASE_DISTILL._revalidate(args, context, modules, teacher_identity=teacher.identity)
    reopened_stage = F.open_parent_snapshot(
        args.stage_parent_snapshot,
        expected_snapshot_sha256=args.stage_parent_snapshot_sha256,
        base_config=context["config"],
    )
    _validate_parent_health(
        args.stage_parent_run_dir / "health.jsonl",
        expected_sha256=args.stage_parent_health_sha256,
        expected_contract_sha256=args.stage_parent_contract_sha256,
        expected_checkpoint_sha256=args.stage_parent_checkpoint_sha256,
        expected_step=C.PARENT_STEP,
    )
    if (
        source_identity(ROOT) != source
        or reopened_stage[3] != stage_snapshot
        or C.validate_training_exposure(exposure) != exposure
    ):
        raise C.DistillContinuationError(
            "continuation source/stage/exposure changed after training"
        )
    complete = _health(
        contract,
        "complete",
        summary,
        checkpoint_sha256=rolling.sha256,
        save_generation=rolling.generation,
        handoff_checkpoint=os.fspath(handoff_path),
        handoff_sha256=handoff_sha,
        elapsed_seconds=time.perf_counter() - started,
        time_unix=time.time(),
    )
    BASE._append_jsonl(health_path, complete, K)
    _emit(complete)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _validate_args(parser, args)
    BASE._configure_platform(args.platform)
    if args.command == "snapshot-stage-parent":
        return _snapshot(args)
    return _train(args)


if __name__ == "__main__":
    raise SystemExit(main())
