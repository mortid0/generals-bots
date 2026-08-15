#!/usr/bin/env python3
"""Evaluate matched type1/type2 distillation forks in one fixed-tail process."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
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
from scripts import lg45_train_bc as BASE
from scripts import lg45_train_experimental_pilot as PILOT_RUNNER


SOURCE_FORMAT = "generals-bots.lg45-cell-region-distill-paired-probe-source"
SOURCE_VERSION = 1
SOURCE_FILES = (
    "training/lg45/cell_region_distill_paired_probe.py",
    "scripts/lg45_cell_region_distill_paired_probe.py",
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
            raise ValueError(f"paired probe source is unsafe: {relative}")
        files[relative] = BASE._file_sha256(path)
    value = {
        "format": SOURCE_FORMAT,
        "version": SOURCE_VERSION,
        "algorithm": "sha256",
        "fork_source": FORK_RUNNER.source_identity(root),
        "files": files,
    }
    value["source_sha256"] = _identity_sha256(value)
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    BASE_DISTILL._add_parent_arguments(parser)
    FORK_RUNNER._add_snapshot_arguments(parser)
    parser.add_argument("--parent-snapshot-sha256", required=True)
    parser.add_argument("--teacher-cache", type=Path, required=True)
    parser.add_argument("--teacher-cache-contract-sha256", required=True)
    parser.add_argument("--pair-id", required=True)
    parser.add_argument("--max-fork-updates", type=int, default=64)
    parser.add_argument("--control-run-dir", type=Path, required=True)
    parser.add_argument("--control-checkpoint-sha256", required=True)
    parser.add_argument("--treatment-run-dir", type=Path, required=True)
    parser.add_argument("--treatment-checkpoint-sha256", required=True)
    parser.add_argument("--probe-start", type=int, default=3584)
    parser.add_argument("--probe-count", type=int, default=512)
    parser.add_argument("--out-report", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def _validate_args(parser, args):
    if args.distill_parent_step != 64:
        parser.error("paired probe parent step must equal 64")
    if args.max_fork_updates not in (32, 64):
        parser.error("max-fork-updates must equal 32 or 64")
    if args.probe_start < 0 or args.probe_count <= 0:
        parser.error("probe start/count are invalid")
    if args.require_device_count <= 0 or args.require_device_memory_bytes < 0:
        parser.error("device requirements are invalid")


def _emit(value: Mapping[str, Any]) -> None:
    print(_canonical_json(dict(value)).decode("ascii"), flush=True)


def _open_arm(
    *,
    run_dir,
    expected_checkpoint_sha256,
    expected_arm,
    pair,
    base_config,
    snapshot,
    max_fork_updates,
    layout,
    M,
    CKF,
    D,
    K,
    L,
):
    contract = FORK_RUNNER._strict_contract(run_dir / "contract.json", K)
    if (
        contract.get("fork", {}).get("arm") != expected_arm
        or contract.get("fork", {}).get("pair") != pair
        or contract.get("source") != FORK_RUNNER.source_identity(ROOT)
    ):
        raise M.DistillForkError(f"{expected_arm} fork contract differs")
    state, loaded_contract, metadata, rolling = CKF.load_generation_checkpoint(
        run_dir / "checkpoints",
        expected_contract_sha256=contract["contract_sha256"],
        registry={
            "CellRegionDistillState": D.CellRegionDistillState,
            "AdamState": L.AdamState,
        },
    )
    if loaded_contract != contract or rolling.sha256 != expected_checkpoint_sha256:
        raise M.DistillForkError(f"{expected_arm} checkpoint differs")
    summary = M.validate_fork_state(
        state,
        base_config,
        snapshot,
        max_fork_updates=max_fork_updates,
        metadata=metadata,
    )
    arm_config = M.ForkConfig.for_arm(expected_arm)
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

    modules = BASE_DISTILL._runtime_modules()
    jax_m, jnp, np_m, BC, CKF, D_m, CR, K, PILOT, N, R, cell_spec, base_spec, L = modules
    del jax_m, np_m, BC, D_m, PILOT, N, R, base_spec
    for parent, child, context in (
        (args.control_run_dir, args.treatment_run_dir, "matched arm runs"),
        (args.control_run_dir, args.out_report, "control run/report"),
        (args.treatment_run_dir, args.out_report, "treatment run/report"),
        (args.parent_snapshot, args.out_report, "snapshot/report"),
    ):
        FORK_RUNNER._guard_tree_disjoint(parent, child, context)
    PILOT_RUNNER._guard_cache_disjoint(args.shared_materialization_cache, args.out_report)
    PILOT_RUNNER._guard_cache_disjoint(args.teacher_cache, args.out_report)
    context = BASE_DISTILL._load_context(args, modules)
    teacher = FORK_RUNNER._teacher(args, context, D)
    context["teacher_identity"] = teacher.identity
    parent_state, parent_metadata, snapshot, base_contract = FORK_RUNNER._load_parent(
        args, context, modules, M
    )
    del parent_metadata
    if base_contract["distillation"]["teacher_cache"] != teacher.identity:
        raise M.DistillForkError("paired probe teacher identity differs")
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
    control_state, control_contract, control_summary, control_rolling = _open_arm(
        run_dir=args.control_run_dir,
        expected_checkpoint_sha256=args.control_checkpoint_sha256,
        expected_arm="type1",
        pair=pair,
        base_config=context["config"],
        snapshot=snapshot,
        max_fork_updates=args.max_fork_updates,
        layout=layout,
        M=M,
        CKF=CKF,
        D=D,
        K=K,
        L=L,
    )
    treatment_state, treatment_contract, treatment_summary, treatment_rolling = _open_arm(
        run_dir=args.treatment_run_dir,
        expected_checkpoint_sha256=args.treatment_checkpoint_sha256,
        expected_arm="type2",
        pair=pair,
        base_config=context["config"],
        snapshot=snapshot,
        max_fork_updates=args.max_fork_updates,
        layout=layout,
        M=M,
        CKF=CKF,
        D=D,
        K=K,
        L=L,
    )
    if (
        control_summary != treatment_summary
        or control_summary["fork_updates"] not in (32, 64)
        or control_rolling.step != treatment_rolling.step
    ):
        raise PP.PairedProbeError("matched arm clocks differ")
    selector = P.fixed_row_selector(
        start=args.probe_start,
        count=args.probe_count,
        plan_samples=context["config"].plan_samples,
        trained_prefix=control_summary["sampler_cursor"],
    )
    runtime = {
        "requested_platform": args.platform,
        "compute_dtype": context["config"].compute_dtype,
        "algorithm": "single-process-control-then-treatment-sequential-physical-b1",
        "identity": BASE._jsonable(
            BASE._runtime_identity(jax, np, context["device"])
        ),
        "requirements": BASE._jsonable(context["requirements"]),
    }
    probe_contract = PP.build_contract(
        pair=pair,
        control_contract=control_contract,
        treatment_contract=treatment_contract,
        control_checkpoint_sha256=control_rolling.sha256,
        treatment_checkpoint_sha256=treatment_rolling.sha256,
        checkpoint_step=control_summary["step"],
        checkpoint_examples_seen=control_summary["examples_seen"],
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
        raise FileExistsError("paired probe report destination is not fresh")
    if args.dry_run:
        _emit(
            {
                "event": "cell_region_distill_paired_probe_dry_run",
                "writes_performed": False,
                "contract": probe_contract,
                "control_state": control_summary,
                "treatment_state": treatment_summary,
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
        or tuple(control_state.trainable_params) != layout.fresh_names
        or tuple(treatment_state.trainable_params) != layout.fresh_names
    ):
        raise PP.PairedProbeError("paired probe parameter lineage differs")
    template = D.parameter_template(child)
    del child, initial_fresh, parent_state, context["parent_state"]
    gc.collect()
    batch = context["materialized"].batch(args.probe_start, args.probe_count)
    teachers = teacher.batch(args.probe_start, args.probe_count)
    P.validate_probe_batch(batch.inputs, teachers, args.probe_count)
    forward = D.make_cell_region_student_forward(template, cell_spec)
    evaluate = jax.jit(
        PP.make_paired_sequential_probe(forward, context["config"])
    )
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
                control_state.trainable_params,
                treatment_state.trainable_params,
                batch.inputs,
                teachers,
            )
        ),
        np.float32,
    )
    elapsed = time.perf_counter() - started
    report = PP.bind_report(
        contract=probe_contract,
        losses=losses,
        phases=np.asarray(batch.phases),
        is_build=np.asarray(batch.is_build),
        record_indices=np.asarray(batch.record_indices),
        ticks=np.asarray(batch.ticks),
        early_pass_eligible=np.asarray(eligible),
        elapsed_seconds=elapsed,
    )
    file_sha = PP.write_report(args.out_report, report)
    reopened = PP.validate_report(json.loads(args.out_report.read_bytes()))
    if reopened != report or source_identity(ROOT) != probe_contract["source"]:
        raise PP.PairedProbeError("paired report/source reopen differs")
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
    _emit(
        {
            "event": "cell_region_distill_paired_probe_complete",
            "report": os.fspath(args.out_report),
            "file_sha256": file_sha,
            "report_sha256": report["report_sha256"],
            "contract_sha256": probe_contract["contract_sha256"],
            "metrics": report["metrics"],
            "elapsed_seconds": elapsed,
        }
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
