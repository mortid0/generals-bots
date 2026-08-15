#!/usr/bin/env python3
"""Run an authenticated fixed-row Cell-Region teacher-KL probe."""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import lg45_cell_region_distill as RUNNER
from scripts import lg45_train_bc as BASE


def _emit(value: Mapping[str, Any]) -> None:
    print(
        json.dumps(
            dict(value),
            allow_nan=False,
            ensure_ascii=True,
            separators=(",", ":"),
            sort_keys=True,
        ),
        flush=True,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    RUNNER._add_parent_arguments(parser)
    parser.add_argument("--distill-run-dir", type=Path, required=True)
    parser.add_argument("--distill-checkpoint-sha256", required=True)
    parser.add_argument("--teacher-cache", type=Path, required=True)
    parser.add_argument("--teacher-cache-contract-sha256", required=True)
    parser.add_argument("--probe-start", type=int, default=3584)
    parser.add_argument("--probe-count", type=int, default=512)
    parser.add_argument("--out-report", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def _guard_output_fresh(path: Path) -> None:
    if os.path.lexists(os.fspath(path)):
        raise FileExistsError("probe report destination is not fresh")
    if path.parent.is_symlink() or not path.parent.is_dir():
        raise ValueError("probe report parent is missing or unsafe")


def _load_contract(path: Path, CHECKPOINT) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file():
        raise ValueError("distillation contract is missing or unsafe")
    try:
        value = CHECKPOINT._strict_json_loads(
            path.read_bytes(), "distillation contract"
        )
    except (OSError, CHECKPOINT.CheckpointFormatError) as error:
        raise ValueError("distillation contract is unreadable") from error
    CHECKPOINT.validate_run_contract(value)
    return value


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.probe_start < 0 or args.probe_count <= 0:
        parser.error("probe start/count are out of range")
    if args.dry_run and os.path.lexists(os.fspath(args.out_report)):
        parser.error("dry-run report destination must be fresh")
    BASE._configure_platform(args.platform)

    import jax
    import numpy as np

    from training.lg45 import bc_v2_fork as FORK
    from training.lg45 import cell_region_distill as DISTILL
    from training.lg45 import cell_region_distill_probe as PROBE
    from training.lg45 import cell_region_network as CELL
    from training.lg45 import checkpoint as CHECKPOINT

    modules = RUNNER._runtime_modules()
    context = RUNNER._load_context(args, modules)
    RUNNER.PILOT_RUNNER._guard_cache_disjoint(
        args.teacher_cache, args.distill_run_dir
    )
    RUNNER.PILOT_RUNNER._guard_disjoint(
        args.parent_checkpoint, args.parent_run_dir, args.distill_run_dir
    )
    teacher = DISTILL.TeacherCache.open(
        args.teacher_cache,
        expected_contract_sha256=args.teacher_cache_contract_sha256,
    )
    expected_teacher = DISTILL.teacher_cache_contract(
        parent=context["parent"].to_dict(),
        input_cache=context["input_identity"],
        source=context["source"],
        samples=context["config"].plan_samples,
        shard_size=teacher.manifest["contract"]["shard_size"],
    )
    if teacher.manifest["contract"] != expected_teacher:
        raise PROBE.DistillProbeError("teacher cache differs from live inputs")
    context["teacher_identity"] = teacher.identity
    contract = _load_contract(
        args.distill_run_dir / "contract.json", CHECKPOINT
    )
    config = DISTILL.DistillConfig.from_dict(contract["config"])
    if config != context["config"]:
        raise PROBE.DistillProbeError("probe CLI config differs from run contract")
    state, loaded_contract, metadata, rolling = DISTILL.load_generation_checkpoint(
        args.distill_run_dir / "checkpoints",
        expected_contract_sha256=contract["contract_sha256"],
    )
    if (
        loaded_contract != contract
        or rolling.sha256 != args.distill_checkpoint_sha256
    ):
        raise PROBE.DistillProbeError("distillation checkpoint identity differs")
    summary = DISTILL.validate_distill_state(state, config, metadata=metadata)
    layout = DISTILL.production_parameter_layout(context["cell_spec"])
    expected_metadata = RUNNER._metadata(summary, context, layout, DISTILL)
    RUNNER._validate_loaded_generation_metadata(
        metadata, expected_metadata, rolling, DISTILL
    )

    parent_params = context["parent_state"].params
    child, lineage = CELL.partial_initialize_from_v2(
        parent_params,
        jax.random.PRNGKey(config.initialization_seed),
        context["cell_spec"],
        parent_sha256=context["parent"].checkpoint_sha256,
    )
    copied, initial_fresh, observed_layout = (
        DISTILL.partition_cell_region_parameters(child, lineage)
    )
    if observed_layout != layout:
        raise PROBE.DistillProbeError("executed parameter layout differs")
    if lineage != contract["distillation"]["initialization"]:
        raise PROBE.DistillProbeError("reconstructed initialization differs")
    expected_contract = DISTILL.build_run_contract(
        config=config,
        parent=context["parent"].to_dict(),
        model=context["architecture"],
        data=context["dataset"].attestation,
        input_cache=context["input_identity"],
        teacher_cache=teacher.identity,
        source=context["source"],
        runtime=contract["runtime"],
        initialization_lineage=lineage,
        parameter_layout=layout,
    )
    if expected_contract != contract:
        raise PROBE.DistillProbeError("distillation contract differs from live inputs")
    if tuple(state.trainable_params) != layout.fresh_names:
        raise PROBE.DistillProbeError("checkpoint fresh parameter tree differs")
    if summary["sampler_cursor"] != summary["examples_seen"]:
        raise PROBE.DistillProbeError("probe requires the epoch-zero prefix clock")
    selector = PROBE.fixed_row_selector(
        start=args.probe_start,
        count=args.probe_count,
        plan_samples=config.plan_samples,
        trained_prefix=summary["sampler_cursor"],
    )
    source = PROBE.source_identity(ROOT, context["source"])
    runtime = {
        "requested_platform": args.platform,
        "compute_dtype": config.compute_dtype,
        "algorithm": "jax-lax-scan-sequential-physical-b1",
        "identity": BASE._jsonable(
            BASE._runtime_identity(jax, np, context["device"])
        ),
        "requirements": BASE._jsonable(context["requirements"]),
    }
    probe_contract = PROBE.build_probe_contract(
        distill_contract=contract,
        checkpoint_sha256=rolling.sha256,
        checkpoint_step=summary["step"],
        checkpoint_examples_seen=summary["examples_seen"],
        input_cache=context["input_identity"],
        teacher_cache=teacher.identity,
        selector=selector,
        source=source,
        runtime=runtime,
    )
    _guard_output_fresh(args.out_report)
    RUNNER._revalidate(
        args, context, modules, teacher_identity=teacher.identity
    )
    if args.dry_run:
        _emit(
            {
                "event": "cell_region_distill_probe_dry_run",
                "writes_performed": False,
                "contract": probe_contract,
                "state": summary,
                "parameter_layout": layout.to_dict(),
                "out_report": os.fspath(args.out_report.resolve(strict=False)),
            }
        )
        return 0

    inputs = context["materialized"].batch(
        args.probe_start, args.probe_count
    ).inputs
    teachers = teacher.batch(args.probe_start, args.probe_count)
    PROBE.validate_probe_batch(inputs, teachers, args.probe_count)
    template = DISTILL.parameter_template(child)
    forward = DISTILL.make_cell_region_student_forward(
        template, context["cell_spec"]
    )
    evaluate = jax.jit(PROBE.make_sequential_probe(forward, config))
    del child, parent_params, context["parent_state"]
    gc.collect()
    started = time.perf_counter()
    initial_losses = np.asarray(
        jax.device_get(evaluate(copied, initial_fresh, inputs, teachers)),
        dtype=np.float32,
    )
    checkpoint_losses = np.asarray(
        jax.device_get(
            evaluate(copied, state.trainable_params, inputs, teachers)
        ),
        dtype=np.float32,
    )
    elapsed = time.perf_counter() - started
    report = PROBE.bind_probe_report(
        contract=probe_contract,
        initialization_losses=initial_losses,
        checkpoint_losses=checkpoint_losses,
        elapsed_seconds=elapsed,
    )
    _guard_output_fresh(args.out_report)
    file_sha256 = PROBE.write_probe_report(args.out_report, report)
    reopened = PROBE.validate_probe_report(
        json.loads(args.out_report.read_bytes())
    )
    if reopened != report or PROBE.source_identity(ROOT, context["source"]) != source:
        raise PROBE.DistillProbeError("sealed probe report/source differs")
    FORK.revalidate_shared_materialization_manifest(context["input_identity"])
    DISTILL.revalidate_teacher_cache_identity(teacher.identity)
    RUNNER._revalidate(
        args, context, modules, teacher_identity=teacher.identity
    )
    _emit(
        {
            "event": "cell_region_distill_probe_complete",
            "report": os.fspath(args.out_report),
            "file_sha256": file_sha256,
            "report_sha256": report["report_sha256"],
            "contract_sha256": probe_contract["contract_sha256"],
            "metrics": report["metrics"],
            "elapsed_seconds": elapsed,
        }
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
