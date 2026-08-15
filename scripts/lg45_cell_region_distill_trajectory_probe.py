#!/usr/bin/env python3
"""Compare retained and exact-resumed TYPE1 Cell-Region checkpoints."""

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
from scripts import lg45_cell_region_distill_fork as FORK_RUNNER
from scripts import lg45_cell_region_distill_paired_probe as PAIRED_RUNNER
from scripts import lg45_train_bc as BASE
from scripts import lg45_train_experimental_pilot as PILOT_RUNNER


SOURCE_FORMAT = "generals-bots.lg45-cell-region-distill-trajectory-probe-source"
SOURCE_VERSION = 1
SOURCE_FILES = (
    "training/lg45/cell_region_distill_trajectory_probe.py",
    "scripts/lg45_cell_region_distill_trajectory_probe.py",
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
            raise ValueError(f"trajectory probe source is unsafe: {relative}")
        files[relative] = BASE._file_sha256(path)
    value = {
        "format": SOURCE_FORMAT,
        "version": SOURCE_VERSION,
        "algorithm": "sha256",
        "paired_probe_source": PAIRED_RUNNER.source_identity(root),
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
    parser.add_argument("--pair-id", required=True)
    parser.add_argument("--max-fork-updates", type=int, default=64)
    parser.add_argument("--prior-run-dir", type=Path, required=True)
    parser.add_argument("--prior-checkpoint-sha256", required=True)
    parser.add_argument("--prior-health-sha256", required=True)
    parser.add_argument("--future-run-dir", type=Path, required=True)
    parser.add_argument("--future-checkpoint-sha256", required=True)
    parser.add_argument("--probe-start", type=int, default=3584)
    parser.add_argument("--probe-count", type=int, default=512)
    parser.add_argument("--out-report", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def _validate_args(parser: argparse.ArgumentParser, args) -> None:
    if args.distill_parent_step != 64:
        parser.error("trajectory probe parent step must equal 64")
    if args.max_fork_updates != 64:
        parser.error("trajectory probe max-fork-updates must equal 64")
    if args.probe_start != 3584 or args.probe_count != 512:
        parser.error("trajectory probe selector must remain rows 3584:4096")
    if args.require_device_count <= 0 or args.require_device_memory_bytes < 0:
        parser.error("device requirements are invalid")


def _strict_health(path: Path) -> tuple[bytes, list[dict[str, Any]]]:
    if path.is_symlink() or not path.is_file():
        raise ValueError("trajectory health log is missing or unsafe")
    payload = path.read_bytes()
    if not payload or not payload.endswith(b"\n"):
        raise ValueError("trajectory health log is incomplete")
    records = []
    for raw in payload.splitlines():
        try:
            value = json.loads(
                raw,
                object_pairs_hook=lambda pairs: FORK_RUNNER._pairs(
                    pairs, "trajectory health"
                ),
                parse_constant=lambda token: FORK_RUNNER._reject(
                    token, "trajectory health"
                ),
            )
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ValueError("trajectory health log is unreadable") from error
        if type(value) is not dict or raw != _canonical_json(value):
            raise ValueError("trajectory health log is not canonical")
        records.append(value)
    return payload, records


def _event_clock(event: Mapping[str, Any], step: int, M) -> None:
    expected = {
        "step": step,
        "optimizer_step": step,
        "examples_seen": step * 8,
        "sampler_epoch": 0,
        "sampler_cursor": step * 8,
        "parent_step": 64,
        "parent_examples_seen": 512,
        "parent_sampler_cursor": 512,
        "fork_updates": step - 64,
        "fork_examples_seen": step * 8 - 512,
        "training_row_start": 512,
        "training_row_end_exclusive": step * 8,
        "gradient_accumulation_steps": 8,
        "fresh_parameter_count": 982960,
    }
    for name, expected_value in expected.items():
        if event.get(name) != expected_value:
            raise M.DistillForkError(f"trajectory health {name} differs")


def _validate_health_continuation(
    *,
    prior_path: Path,
    future_path: Path,
    contract_sha256: str,
    prior_checkpoint_sha256: str,
    expected_prior_health_sha256: str,
    future_checkpoint_sha256: str,
    M,
) -> dict[str, str]:
    prior_payload, prior_records = _strict_health(prior_path)
    future_payload, future_records = _strict_health(future_path)
    prior_health_sha256 = BASE._file_sha256(prior_path)
    if prior_health_sha256 != expected_prior_health_sha256:
        raise M.DistillForkError("retained prior health digest differs")
    if not future_payload.startswith(prior_payload):
        raise M.DistillForkError("future health lacks the byte-identical prior prefix")
    extension_payload = future_payload[len(prior_payload) :]
    if not extension_payload:
        raise M.DistillForkError("future health extension is empty")
    extension_records = future_records[len(prior_records) :]
    if len(extension_records) != 34:
        raise M.DistillForkError("future health extension event count differs")
    if (
        not prior_records
        or prior_records[-1].get("event") != "complete"
        or prior_records[-1].get("step") != 96
        or prior_records[-1].get("checkpoint_sha256")
        != prior_checkpoint_sha256
    ):
        raise M.DistillForkError("retained prior health seal differs")
    for event in extension_records:
        if (
            event.get("format") != FORK_RUNNER.HEALTH_FORMAT
            or event.get("version") != FORK_RUNNER.HEALTH_VERSION
            or event.get("contract_sha256") != contract_sha256
        ):
            raise M.DistillForkError("trajectory health format/contract differs")
    resume = extension_records[0]
    if (
        resume.get("event") != "resume"
        or resume.get("checkpoint_sha256") != prior_checkpoint_sha256
        or resume.get("save_generation") != 2
    ):
        raise M.DistillForkError("trajectory resume event differs")
    _event_clock(resume, 96, M)
    updates = extension_records[1:33]
    for step, event in zip(range(97, 129), updates, strict=True):
        if event.get("event") != "update":
            raise M.DistillForkError("trajectory update event differs")
        _event_clock(event, step, M)
        if event.get("dynamic_early_pass_type_multiplier") != 1.0:
            raise M.DistillForkError("trajectory dynamic TYPE1 scalar differs")
        expected_checkpoint = (
            future_checkpoint_sha256 if step == 128 else None
        )
        if step == 112:
            if type(event.get("checkpoint_sha256")) is not str:
                raise M.DistillForkError("trajectory step112 checkpoint is missing")
        elif event.get("checkpoint_sha256") != expected_checkpoint:
            raise M.DistillForkError("trajectory checkpoint cadence differs")
        scalars = (
            event.get("gradient_norm"),
            event.get("clipped_gradient_norm"),
            event.get("learning_rate"),
            event.get("update_seconds"),
            *event.get("loss", {}).values(),
        )
        if not scalars or not all(
            type(value) in (int, float) and math.isfinite(value)
            for value in scalars
        ):
            raise M.DistillForkError("trajectory health contains non-finite values")
    complete = extension_records[-1]
    if (
        complete.get("event") != "complete"
        or complete.get("checkpoint_sha256") != future_checkpoint_sha256
        or complete.get("save_generation") != 4
    ):
        raise M.DistillForkError("trajectory completion event differs")
    _event_clock(complete, 128, M)
    return {
        "prior_health_sha256": prior_health_sha256,
        "future_health_sha256": BASE._file_sha256(future_path),
        "health_prefix_sha256": hashlib.sha256(prior_payload).hexdigest(),
        "health_extension_sha256": hashlib.sha256(extension_payload).hexdigest(),
    }


def _open_type1(
    *,
    run_dir,
    expected_checkpoint_sha256,
    pair,
    base_config,
    snapshot,
    layout,
    modules,
    M,
):
    _, _, _, _, _, CKF, D, _, K, L = modules
    contract = FORK_RUNNER._strict_contract(run_dir / "contract.json", K)
    if (
        contract.get("fork", {}).get("arm") != "type1"
        or contract.get("fork", {}).get("early_pass_type_multiplier") != 1.0
        or contract.get("fork", {}).get("pair") != pair
        or contract.get("source") != FORK_RUNNER.source_identity(ROOT)
    ):
        raise M.DistillForkError("trajectory TYPE1 contract differs")
    state, loaded_contract, metadata, rolling = CKF.load_generation_checkpoint(
        run_dir / "checkpoints",
        expected_contract_sha256=contract["contract_sha256"],
        registry={
            "CellRegionDistillState": D.CellRegionDistillState,
            "AdamState": L.AdamState,
        },
    )
    if loaded_contract != contract or rolling.sha256 != expected_checkpoint_sha256:
        raise M.DistillForkError("trajectory checkpoint identity differs")
    summary = M.validate_fork_state(
        state,
        base_config,
        snapshot,
        max_fork_updates=64,
        metadata=metadata,
    )
    arm_config = M.ForkConfig.for_arm("type1")
    FORK_RUNNER._validate_loaded_metadata(
        metadata,
        FORK_RUNNER._metadata(summary, pair, arm_config, layout, M),
        rolling,
        M,
    )
    return state, contract, summary, rolling


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _validate_args(parser, args)
    BASE._configure_platform(args.platform)

    import jax
    import numpy as np

    from training.lg45 import cell_region_distill as D
    from training.lg45 import cell_region_distill_fork as M
    from training.lg45 import cell_region_distill_paired_probe as PP
    from training.lg45 import cell_region_distill_probe as P
    from training.lg45 import cell_region_distill_trajectory_probe as T

    modules = BASE_DISTILL._runtime_modules()
    (
        jax_m,
        jnp,
        np_m,
        BC,
        CKF,
        D_m,
        CR,
        K,
        PILOT,
        N,
        R,
        cell_spec,
        base_spec,
        L,
    ) = modules
    del jax_m, jnp, np_m, BC, D_m, PILOT, N, R, base_spec
    compact_modules = (None, None, None, None, None, CKF, D, CR, K, L)
    for parent, child, context_name in (
        (args.prior_run_dir, args.future_run_dir, "trajectory runs"),
        (args.prior_run_dir, args.out_report, "prior run/report"),
        (args.future_run_dir, args.out_report, "future run/report"),
        (args.parent_snapshot, args.out_report, "snapshot/report"),
    ):
        FORK_RUNNER._guard_tree_disjoint(parent, child, context_name)
    PILOT_RUNNER._guard_cache_disjoint(
        args.shared_materialization_cache, args.out_report
    )
    PILOT_RUNNER._guard_cache_disjoint(args.teacher_cache, args.out_report)
    context = BASE_DISTILL._load_context(args, modules)
    teacher = FORK_RUNNER._teacher(args, context, D)
    context["teacher_identity"] = teacher.identity
    parent_state, parent_metadata, snapshot, base_contract = (
        FORK_RUNNER._load_parent(args, context, modules, M)
    )
    del parent_metadata
    if base_contract["distillation"]["teacher_cache"] != teacher.identity:
        raise M.DistillForkError("trajectory teacher identity differs")
    pair = M.build_pair_identity(
        pair_id=args.pair_id,
        parent_snapshot=snapshot,
        base_contract=base_contract,
        input_cache=context["input_identity"],
        teacher_cache=teacher.identity,
        source=FORK_RUNNER.source_identity(ROOT),
        max_fork_updates=args.max_fork_updates,
    )
    layout = D.production_parameter_layout(cell_spec)
    prior_state, prior_contract, prior_summary, prior_rolling = _open_type1(
        run_dir=args.prior_run_dir,
        expected_checkpoint_sha256=args.prior_checkpoint_sha256,
        pair=pair,
        base_config=context["config"],
        snapshot=snapshot,
        layout=layout,
        modules=compact_modules,
        M=M,
    )
    future_state, future_contract, future_summary, future_rolling = _open_type1(
        run_dir=args.future_run_dir,
        expected_checkpoint_sha256=args.future_checkpoint_sha256,
        pair=pair,
        base_config=context["config"],
        snapshot=snapshot,
        layout=layout,
        modules=compact_modules,
        M=M,
    )
    if prior_contract != future_contract:
        raise M.DistillForkError("trajectory run contracts differ")
    health = _validate_health_continuation(
        prior_path=args.prior_run_dir / "health.jsonl",
        future_path=args.future_run_dir / "health.jsonl",
        contract_sha256=prior_contract["contract_sha256"],
        prior_checkpoint_sha256=prior_rolling.sha256,
        expected_prior_health_sha256=args.prior_health_sha256,
        future_checkpoint_sha256=future_rolling.sha256,
        M=M,
    )
    selector = P.fixed_row_selector(
        start=args.probe_start,
        count=args.probe_count,
        plan_samples=context["config"].plan_samples,
        trained_prefix=future_summary["sampler_cursor"],
    )
    runtime = {
        "requested_platform": args.platform,
        "compute_dtype": context["config"].compute_dtype,
        "algorithm": "single-process-prior-then-future-sequential-physical-b1",
        "identity": BASE._jsonable(
            BASE._runtime_identity(jax, np, context["device"])
        ),
        "requirements": BASE._jsonable(context["requirements"]),
    }
    contract = T.build_contract(
        pair=pair,
        prior_contract=prior_contract,
        future_contract=future_contract,
        prior_checkpoint_sha256=prior_rolling.sha256,
        future_checkpoint_sha256=future_rolling.sha256,
        prior_summary=prior_summary,
        future_summary=future_summary,
        prior_generation=prior_rolling.generation,
        future_generation=future_rolling.generation,
        prior_slot=prior_rolling.slot,
        future_slot=future_rolling.slot,
        prior_health_sha256=health["prior_health_sha256"],
        future_health_sha256=health["future_health_sha256"],
        health_prefix_sha256=health["health_prefix_sha256"],
        health_extension_sha256=health["health_extension_sha256"],
        selector=selector,
        source=source_identity(ROOT),
        runtime=runtime,
    )
    FORK_RUNNER._revalidate(
        args,
        context,
        modules,
        M,
        teacher_identity=teacher.identity,
        snapshot_identity=snapshot,
        base_contract=base_contract,
        pair=pair,
    )
    if args.out_report.is_symlink() or os.path.lexists(os.fspath(args.out_report)):
        raise FileExistsError("trajectory report destination is not fresh")
    if args.dry_run:
        _emit(
            {
                "event": "cell_region_distill_trajectory_probe_dry_run",
                "writes_performed": False,
                "contract": contract,
                "prior_state": prior_summary,
                "future_state": future_summary,
                "out_report": os.fspath(args.out_report.resolve(strict=False)),
            }
        )
        return 0

    child, lineage = CR.partial_initialize_from_v2(
        context["parent_state"].params,
        jax.random.PRNGKey(context["config"].initialization_seed),
        cell_spec,
        parent_sha256=context["parent"].checkpoint_sha256,
    )
    copied, initial_fresh, observed_layout = D.partition_cell_region_parameters(
        child, lineage
    )
    if (
        observed_layout != layout
        or lineage != base_contract["distillation"]["initialization"]
        or tuple(prior_state.trainable_params) != layout.fresh_names
        or tuple(future_state.trainable_params) != layout.fresh_names
    ):
        raise T.TrajectoryProbeError("trajectory parameter lineage differs")
    template = D.parameter_template(child)
    del child, initial_fresh, parent_state, context["parent_state"]
    gc.collect()
    batch = context["materialized"].batch(args.probe_start, args.probe_count)
    teachers = teacher.batch(args.probe_start, args.probe_count)
    P.validate_probe_batch(batch.inputs, teachers, args.probe_count)
    forward = D.make_cell_region_student_forward(template, cell_spec)
    evaluate = jax.jit(PP.make_paired_sequential_probe(forward, context["config"]))
    eligible = jax.jit(
        jax.vmap(
            lambda one_input, one_teacher, phase: M.early_pass_eligible(
                one_teacher, one_input, phase, context["config"]
            )
        )
    )(batch.inputs, teachers, batch.phases)
    started = time.perf_counter()
    losses = np.asarray(
        jax.device_get(
            evaluate(
                copied,
                prior_state.trainable_params,
                future_state.trainable_params,
                batch.inputs,
                teachers,
            )
        ),
        np.float32,
    )
    elapsed = time.perf_counter() - started
    report = T.bind_report(
        contract=contract,
        losses=losses,
        phases=np.asarray(batch.phases),
        is_build=np.asarray(batch.is_build),
        record_indices=np.asarray(batch.record_indices),
        ticks=np.asarray(batch.ticks),
        early_pass_eligible=np.asarray(eligible),
        elapsed_seconds=elapsed,
    )
    file_sha = T.write_report(args.out_report, report)
    reopened = T.validate_report(json.loads(args.out_report.read_bytes()))
    if reopened != report or source_identity(ROOT) != contract["source"]:
        raise T.TrajectoryProbeError("trajectory report/source reopen differs")
    FORK_RUNNER._revalidate(
        args,
        context,
        modules,
        M,
        teacher_identity=teacher.identity,
        snapshot_identity=snapshot,
        base_contract=base_contract,
        pair=pair,
    )
    _validate_health_continuation(
        prior_path=args.prior_run_dir / "health.jsonl",
        future_path=args.future_run_dir / "health.jsonl",
        contract_sha256=prior_contract["contract_sha256"],
        prior_checkpoint_sha256=prior_rolling.sha256,
        expected_prior_health_sha256=args.prior_health_sha256,
        future_checkpoint_sha256=future_rolling.sha256,
        M=M,
    )
    _emit(
        {
            "event": "cell_region_distill_trajectory_probe_complete",
            "report": os.fspath(args.out_report),
            "file_sha256": file_sha,
            "report_sha256": report["report_sha256"],
            "contract_sha256": contract["contract_sha256"],
            "metrics": report["metrics"],
            "elapsed_seconds": elapsed,
        }
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
