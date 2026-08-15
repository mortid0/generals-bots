#!/usr/bin/env python3
"""Compare immutable TYPE1 step160 with its bounded step192 continuation."""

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
from scripts import lg45_cell_region_distill_stage160 as STAGE_RUNNER
from scripts import lg45_cell_region_distill_trajectory_probe as BASE_TRAJECTORY_RUNNER
from scripts import lg45_train_bc as BASE
from scripts import lg45_train_experimental_pilot as PILOT_RUNNER


SOURCE_FORMAT = "generals-bots.lg45-cell-region-distill-stage160-trajectory-source"
SOURCE_VERSION = 1
SOURCE_FILES = (
    "training/lg45/cell_region_distill_stage160_trajectory.py",
    "scripts/lg45_cell_region_distill_stage160_trajectory.py",
)


def _canonical_json(value: Any) -> bytes:
    return json.dumps(value, allow_nan=False, ensure_ascii=True, separators=(",", ":"), sort_keys=True).encode("utf-8")


def _identity_sha256(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value)).hexdigest()


def source_identity(root: Path = ROOT) -> dict[str, Any]:
    files = {}
    for relative in SOURCE_FILES:
        path = root / relative
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"continuation trajectory source is unsafe: {relative}")
        files[relative] = BASE._file_sha256(path)
    value = {
        "format": SOURCE_FORMAT,
        "version": SOURCE_VERSION,
        "algorithm": "sha256",
        "stage160_source": STAGE_RUNNER.source_identity(root),
        "base_trajectory_source": BASE_TRAJECTORY_RUNNER.source_identity(root),
        "files": files,
    }
    value["source_sha256"] = _identity_sha256(value)
    return value


def _emit(value: Mapping[str, Any]) -> None:
    print(_canonical_json(dict(value)).decode("ascii"), flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    BASE_DISTILL._add_parent_arguments(parser)
    FORK_RUNNER._add_snapshot_arguments(parser)
    parser.add_argument("--parent-snapshot-sha256", required=True)
    parser.add_argument("--teacher-cache", type=Path, required=True)
    parser.add_argument("--teacher-cache-contract-sha256", required=True)
    STAGE_RUNNER._add_stage_parent_arguments(parser)
    parser.add_argument("--stage-parent-snapshot-sha256", required=True)
    parser.add_argument("--continuation-id", required=True)
    parser.add_argument("--future-run-dir", type=Path, required=True)
    parser.add_argument("--future-checkpoint-sha256", required=True)
    parser.add_argument("--probe-start", type=int, default=3584)
    parser.add_argument("--probe-count", type=int, default=512)
    parser.add_argument("--out-report", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def _validate_args(parser, args) -> None:
    if args.distill_parent_step != 64:
        parser.error("trajectory base parent step must equal64")
    if args.probe_start != 3584 or args.probe_count != 512:
        parser.error("trajectory selector must remain rows3584:4096")
    if args.require_device_count <= 0 or args.require_device_memory_bytes < 0:
        parser.error("device requirements are invalid")


def _event_clock(event, step, C):
    expected = {
        "step": step,
        "optimizer_step": step,
        "examples_seen": step * C.ACCUMULATION_STEPS,
        "sampler_epoch": 0,
        "sampler_cursor": step * C.ACCUMULATION_STEPS,
        "fresh_parameter_count": 982960,
        "gradient_accumulation_steps": C.ACCUMULATION_STEPS,
        "stage_parent_step": C.PARENT_STEP,
        "stage_parent_examples_seen": C.PARENT_EXAMPLES,
        "continuation_updates": step - C.PARENT_STEP,
        "continuation_examples_seen": (step - C.PARENT_STEP) * C.ACCUMULATION_STEPS,
        "training_row_start": C.TRAINING_ROW_START,
        "training_row_end_exclusive": step * C.ACCUMULATION_STEPS,
    }
    if any(event.get(name) != value for name, value in expected.items()):
        raise C.DistillContinuationError("trajectory health clock differs")


def _validate_future_health(path, *, contract_sha256, checkpoint_sha256, C):
    payload, records = STAGE_RUNNER._strict_health(path)
    if len(records) != 34:
        raise C.DistillContinuationError("future health event count differs")
    for event in records:
        if event.get("format") != STAGE_RUNNER.HEALTH_FORMAT or event.get("version") != STAGE_RUNNER.HEALTH_VERSION or event.get("contract_sha256") != contract_sha256:
            raise C.DistillContinuationError("future health format/contract differs")
    start = records[0]
    if start.get("event") != "start" or start.get("save_generation") != 0 or type(start.get("checkpoint_sha256")) is not str:
        raise C.DistillContinuationError("future start event differs")
    _event_clock(start, C.PARENT_STEP, C)
    targeted = []
    updates = records[1:33]
    for step, event in zip(range(C.PARENT_STEP + 1, C.FUTURE_STEP + 1), updates, strict=True):
        if event.get("event") != "update" or event.get("dynamic_early_pass_type_multiplier") != 1.0:
            raise C.DistillContinuationError("future update event differs")
        _event_clock(event, step, C)
        eligible = event.get("early_pass_eligible_count")
        if eligible == 1.0:
            targeted.append(step)
        elif eligible != 0.0:
            raise C.DistillContinuationError("future targeted exposure count differs")
        expected_checkpoint = checkpoint_sha256 if step == C.FUTURE_STEP else None
        if step == 176:
            if type(event.get("checkpoint_sha256")) is not str:
                raise C.DistillContinuationError("future step176 checkpoint missing")
        elif event.get("checkpoint_sha256") != expected_checkpoint:
            raise C.DistillContinuationError("future checkpoint cadence differs")
        loss = event.get("loss")
        if type(loss) is not dict or set(loss) != {
            "total", "raw_total", "type_kl", "move_kl", "build_kl", "value_kl",
            "policy_max_abs_logp", "value_max_abs_logp",
            "early_pass_eligible", "early_pass_type_weight",
        }:
            raise C.DistillContinuationError("future health loss fields differ")
        scalars = (
            event.get("gradient_norm"), event.get("clipped_gradient_norm"),
            event.get("learning_rate"), event.get("update_seconds"), *loss.values(),
        )
        if not scalars or not all(type(value) in (int, float) and math.isfinite(value) for value in scalars):
            raise C.DistillContinuationError("future health is non-finite")
    if targeted != list(C.EXPECTED_TARGETED_STEPS):
        raise C.DistillContinuationError("future targeted update steps differ")
    complete = records[-1]
    if complete.get("event") != "complete" or complete.get("checkpoint_sha256") != checkpoint_sha256 or complete.get("save_generation") != 2:
        raise C.DistillContinuationError("future completion event differs")
    _event_clock(complete, C.FUTURE_STEP, C)
    return {
        "future_health_sha256": hashlib.sha256(payload).hexdigest(),
        "health_event_sha256": hashlib.sha256(_canonical_json(records)).hexdigest(),
    }


def _open_future(args, context, stage_snapshot, layout, modules, C):
    _, _, _, _, CKF, D, _, K, _, _, _, _, _, L = modules
    contract = FORK_RUNNER._strict_contract(args.future_run_dir / "contract.json", K)
    if (
        contract.get("source") != STAGE_RUNNER.source_identity(ROOT)
        or contract.get("continuation", {}).get("continuation_id") != args.continuation_id
        or contract.get("continuation", {}).get("stage_parent", {}).get("snapshot_sha256") != stage_snapshot["snapshot_sha256"]
    ):
        raise C.DistillContinuationError("future continuation contract differs")
    state, loaded_contract, metadata, rolling = CKF.load_generation_checkpoint(
        args.future_run_dir / "checkpoints",
        expected_contract_sha256=contract["contract_sha256"],
        registry={"CellRegionDistillState": D.CellRegionDistillState, "AdamState": L.AdamState},
    )
    if loaded_contract != contract or rolling.sha256 != args.future_checkpoint_sha256:
        raise C.DistillContinuationError("future continuation checkpoint differs")
    summary = C.validate_continuation_state(state, context["config"], metadata=metadata)
    STAGE_RUNNER._validate_loaded_metadata(metadata, STAGE_RUNNER._metadata(summary, contract, layout, C), rolling, C)
    if summary["step"] != C.FUTURE_STEP or rolling.generation != 2 or rolling.slot != 0:
        raise C.DistillContinuationError("future continuation final clock differs")
    health = _validate_future_health(
        args.future_run_dir / "health.jsonl",
        contract_sha256=contract["contract_sha256"],
        checkpoint_sha256=rolling.sha256,
        C=C,
    )
    return state, contract, summary, rolling, health


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser(); args = parser.parse_args(argv); _validate_args(parser, args)
    BASE._configure_platform(args.platform)
    import jax
    import numpy as np
    from training.lg45 import cell_region_distill as D
    from training.lg45 import cell_region_distill_continuation as PC
    from training.lg45 import cell_region_distill_stage160 as C
    from training.lg45 import cell_region_distill_stage160_trajectory as T
    from training.lg45 import cell_region_distill_fork as F
    from training.lg45 import cell_region_distill_probe as P

    modules = BASE_DISTILL._runtime_modules()
    jax_m, jnp, np_m, BC, CKF, D_m, CR, K, PILOT, N, R, cell_spec, base_spec, L = modules
    del jax_m, jnp, np_m, BC, D_m, PILOT, N, R, base_spec
    for parent, child, name in (
        (args.stage_parent_snapshot, args.future_run_dir, "stage/future"),
        (args.stage_parent_snapshot, args.out_report, "stage/report"),
        (args.future_run_dir, args.out_report, "future/report"),
    ):
        FORK_RUNNER._guard_tree_disjoint(parent, child, name)
    PILOT_RUNNER._guard_cache_disjoint(args.shared_materialization_cache, args.out_report)
    PILOT_RUNNER._guard_cache_disjoint(args.teacher_cache, args.out_report)
    context = BASE_DISTILL._load_context(args, modules)
    teacher = FORK_RUNNER._teacher(args, context, D); context["teacher_identity"] = teacher.identity
    _, _, original_snapshot, base_contract = FORK_RUNNER._load_parent(args, context, modules, F)
    prior_state, stage_snapshot, prior_contract = STAGE_RUNNER._load_stage_parent(
        args, context, original_snapshot, base_contract, modules, C, F, PC
    )
    if base_contract["distillation"]["teacher_cache"] != teacher.identity:
        raise C.DistillContinuationError("trajectory teacher identity differs")
    layout = D.production_parameter_layout(cell_spec)
    future_state, future_contract, future_summary, future_rolling, health = _open_future(
        args, context, stage_snapshot, layout, modules, C
    )
    selector = P.fixed_row_selector(
        start=args.probe_start, count=args.probe_count,
        plan_samples=context["config"].plan_samples,
        trained_prefix=future_summary["sampler_cursor"],
    )
    runtime = {
        "requested_platform": args.platform,
        "compute_dtype": context["config"].compute_dtype,
        "algorithm": "single-process-prior-then-future-sequential-physical-b1",
        "identity": BASE._jsonable(BASE._runtime_identity(jax, np, context["device"])),
        "requirements": BASE._jsonable(context["requirements"]),
    }
    contract = T.build_contract(
        stage_parent_snapshot=stage_snapshot,
        stage_parent_health_sha256=args.stage_parent_health_sha256,
        future_contract=future_contract,
        future_checkpoint_sha256=future_rolling.sha256,
        future_summary=future_summary,
        future_generation=future_rolling.generation,
        future_slot=future_rolling.slot,
        future_health_sha256=health["future_health_sha256"],
        health_event_sha256=health["health_event_sha256"],
        selector=selector,
        source=source_identity(ROOT),
        runtime=runtime,
    )
    BASE_DISTILL._revalidate(args, context, modules, teacher_identity=teacher.identity)
    if source_identity(ROOT) != contract["source"]:
        raise T.ContinuationTrajectoryError("trajectory source changed")
    if args.out_report.is_symlink() or os.path.lexists(os.fspath(args.out_report)):
        raise FileExistsError("trajectory report destination is not fresh")
    if args.dry_run:
        _emit({
            "event": "cell_region_distill_stage160_trajectory_dry_run",
            "writes_performed": False,
            "contract": contract,
            "prior_state": stage_snapshot["state"],
            "future_state": future_summary,
            "out_report": os.fspath(args.out_report.resolve(strict=False)),
        })
        return 0
    child, lineage = CR.partial_initialize_from_v2(
        context["parent_state"].params,
        jax.random.PRNGKey(context["config"].initialization_seed),
        cell_spec,
        parent_sha256=context["parent"].checkpoint_sha256,
    )
    copied, initial_fresh, observed_layout = D.partition_cell_region_parameters(child, lineage)
    if observed_layout != layout or lineage != base_contract["distillation"]["initialization"] or tuple(prior_state.trainable_params) != layout.fresh_names or tuple(future_state.trainable_params) != layout.fresh_names:
        raise T.ContinuationTrajectoryError("trajectory parameter lineage differs")
    template = D.parameter_template(child)
    del child, initial_fresh, context["parent_state"]
    gc.collect()
    batch = context["materialized"].batch(args.probe_start, args.probe_count)
    teachers = teacher.batch(args.probe_start, args.probe_count)
    P.validate_probe_batch(batch.inputs, teachers, args.probe_count)
    forward = D.make_cell_region_student_forward(template, cell_spec)
    evaluate = jax.jit(T.make_paired_scan(forward, context["config"]))
    eligible = jax.jit(jax.vmap(lambda one_input, one_teacher, phase: F.early_pass_eligible(one_teacher, one_input, phase, context["config"])))(batch.inputs, teachers, batch.phases)
    started = time.perf_counter()
    losses = np.asarray(jax.device_get(evaluate(copied, prior_state.trainable_params, future_state.trainable_params, batch.inputs, teachers)), np.float32)
    elapsed = time.perf_counter() - started
    report = T.bind_report(
        contract=contract, losses=losses, phases=np.asarray(batch.phases),
        is_build=np.asarray(batch.is_build), record_indices=np.asarray(batch.record_indices),
        ticks=np.asarray(batch.ticks), early_pass_eligible=np.asarray(eligible),
        elapsed_seconds=elapsed,
    )
    file_sha = T.write_report(args.out_report, report)
    reopened = T.validate_report(json.loads(args.out_report.read_bytes()))
    if reopened != report or source_identity(ROOT) != contract["source"]:
        raise T.ContinuationTrajectoryError("trajectory report/source reopen differs")
    BASE_DISTILL._revalidate(args, context, modules, teacher_identity=teacher.identity)
    reopened_stage = F.open_parent_snapshot(
        args.stage_parent_snapshot,
        expected_snapshot_sha256=args.stage_parent_snapshot_sha256,
        base_config=context["config"],
    )
    _validate_future_health(args.future_run_dir / "health.jsonl", contract_sha256=future_contract["contract_sha256"], checkpoint_sha256=future_rolling.sha256, C=C)
    if reopened_stage[3] != stage_snapshot or source_identity(ROOT) != contract["source"]:
        raise T.ContinuationTrajectoryError("trajectory inputs/source changed after report")
    _emit({
        "event": "cell_region_distill_stage160_trajectory_complete",
        "report": os.fspath(args.out_report), "file_sha256": file_sha,
        "report_sha256": report["report_sha256"],
        "contract_sha256": contract["contract_sha256"],
        "metrics": report["metrics"], "elapsed_seconds": elapsed,
    })
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
