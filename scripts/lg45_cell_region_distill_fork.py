#!/usr/bin/env python3
"""Snapshot and run matched targeted early-pass Cell-Region distill forks."""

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
from scripts import lg45_train_bc as BASE
from scripts import lg45_train_experimental_pilot as PILOT_RUNNER


SOURCE_FORMAT = "generals-bots.lg45-cell-region-distill-fork-source"
SOURCE_VERSION = 1
HEALTH_FORMAT = "generals-bots.lg45-cell-region-distill-fork-health"
HEALTH_VERSION = 1
SOURCE_FILES = (
    "training/lg45/cell_region_distill_fork.py",
    "scripts/lg45_cell_region_distill_fork.py",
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
            raise ValueError(f"fork source dependency is unsafe: {relative}")
        files[relative] = BASE._file_sha256(path)
    value = {
        "format": SOURCE_FORMAT,
        "version": SOURCE_VERSION,
        "algorithm": "sha256",
        "base_distillation_source": BASE_DISTILL.source_identity(root),
        "files": files,
    }
    value["source_sha256"] = _identity_sha256(value)
    return value


def _emit(value: Mapping[str, Any]) -> None:
    print(_canonical_json(dict(value)).decode("ascii"), flush=True)


def _add_snapshot_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--distill-parent-run-dir", type=Path, required=True)
    parser.add_argument("--distill-parent-checkpoint", type=Path, required=True)
    parser.add_argument("--distill-parent-checkpoint-sha256", required=True)
    parser.add_argument("--distill-parent-contract-sha256", required=True)
    parser.add_argument("--distill-parent-step", type=int, default=64)
    parser.add_argument("--parent-snapshot", type=Path, required=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    snapshot = subparsers.add_parser("snapshot-parent")
    _add_snapshot_arguments(snapshot)
    snapshot.add_argument("--platform", choices=("cpu",), default="cpu")
    train = subparsers.add_parser("train")
    BASE_DISTILL._add_parent_arguments(train)
    _add_snapshot_arguments(train)
    train.add_argument("--parent-snapshot-sha256", required=True)
    train.add_argument("--teacher-cache", type=Path, required=True)
    train.add_argument("--teacher-cache-contract-sha256", required=True)
    train.add_argument("--pair-id", required=True)
    train.add_argument("--arm", choices=("type1", "type2"), required=True)
    train.add_argument("--max-fork-updates", type=int, default=64)
    train.add_argument("--out-dir", type=Path, required=True)
    train.add_argument("--updates", type=int, required=True)
    train.add_argument("--checkpoint-every", type=int, default=16)
    train.add_argument("--log-every", type=int, default=1)
    train.add_argument("--resume-latest", action="store_true")
    train.add_argument("--dry-run", action="store_true")
    return parser


def _validate_args(parser: argparse.ArgumentParser, args) -> None:
    if args.distill_parent_step != 64:
        parser.error("the matched fork parent step must equal 64")
    if args.command == "snapshot-parent":
        return
    BASE_DISTILL._validate_args(parser, args)
    if args.max_fork_updates not in (32, 64):
        parser.error("max-fork-updates must equal staged 32 or 64")
    if args.updates > args.max_fork_updates:
        parser.error("additional updates exceed the pair maximum")


def _strict_contract(path: Path, K) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file():
        raise ValueError("distillation contract is missing or unsafe")
    try:
        value = json.loads(
            path.read_bytes(),
            object_pairs_hook=lambda pairs: _pairs(pairs, "distillation contract"),
            parse_constant=lambda token: _reject(token, "distillation contract"),
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError("distillation contract is unreadable") from error
    return K.validate_run_contract(value)


def _pairs(pairs, context):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"{context} contains duplicate key {key!r}")
        result[key] = value
    return result


def _reject(token, context):
    raise ValueError(f"{context} contains invalid value {token}")


def _guard_tree_disjoint(parent: Path, output: Path, context: str) -> None:
    source = parent.resolve()
    target = output.resolve(strict=False)
    if (
        source == target
        or source in target.parents
        or target in source.parents
    ):
        raise ValueError(f"{context} and fork output must be disjoint")


def _snapshot(args) -> int:
    import jax

    from training.lg45 import cell_region_distill as D
    from training.lg45 import cell_region_distill_fork as F
    from training.lg45 import checkpoint as K

    if jax.default_backend() != "cpu":
        raise F.DistillForkError("parent snapshot must run on CPU")
    contract = _strict_contract(
        args.distill_parent_run_dir / "contract.json", K
    )
    if contract["contract_sha256"] != args.distill_parent_contract_sha256:
        raise F.DistillForkError("parent run contract digest differs")
    if BASE_DISTILL.source_identity(ROOT) != contract["source"]:
        raise F.DistillForkError("parent distillation source changed")
    config = D.DistillConfig.from_dict(contract["config"])
    manifest = F.create_parent_snapshot(
        source_run=args.distill_parent_run_dir,
        source_checkpoint=args.distill_parent_checkpoint,
        expected_checkpoint_sha256=args.distill_parent_checkpoint_sha256,
        expected_contract_sha256=args.distill_parent_contract_sha256,
        destination=args.parent_snapshot,
        base_config=config,
        source_identity=source_identity(ROOT),
        expected_step=args.distill_parent_step,
    )
    reopened = F.open_parent_snapshot(
        args.parent_snapshot,
        expected_snapshot_sha256=manifest["snapshot_sha256"],
        base_config=config,
    )
    if reopened[3] != manifest or BASE_DISTILL.source_identity(ROOT) != contract["source"]:
        raise F.DistillForkError("snapshot post-commit revalidation differs")
    _emit(
        {
            "event": "cell_region_distill_fork_parent_snapshot_complete",
            "writes_performed": True,
            "snapshot": manifest,
            "checkpoint_sha256": manifest["checkpoint_sha256"],
            "snapshot_sha256": manifest["snapshot_sha256"],
        }
    )
    return 0


def _teacher(args, context, D):
    teacher = D.TeacherCache.open(
        args.teacher_cache,
        expected_contract_sha256=args.teacher_cache_contract_sha256,
    )
    expected = D.teacher_cache_contract(
        parent=context["parent"].to_dict(),
        input_cache=context["input_identity"],
        source=context["source"],
        samples=context["config"].plan_samples,
        shard_size=teacher.manifest["contract"]["shard_size"],
    )
    if teacher.manifest["contract"] != expected:
        raise D.DistillContractError("teacher cache differs from live base inputs")
    return teacher


def _load_parent(args, context, modules, M):
    jax, jnp, np, BC, F, D, CR, K, P, N, R, cell_spec, base_spec, L = modules
    del jax, jnp, np, BC, F, P, N, R, cell_spec, base_spec, L
    base_contract = _strict_contract(
        args.distill_parent_run_dir / "contract.json", K
    )
    if base_contract["contract_sha256"] != args.distill_parent_contract_sha256:
        raise M.DistillForkError("base distillation contract digest differs")
    if (
        D.DistillConfig.from_dict(base_contract["config"]) != context["config"]
        or base_contract["source"] != context["source"]
        or base_contract["distillation"]["input_cache"] != context["input_identity"]
    ):
        raise M.DistillForkError("base distillation live identity differs")
    state, loaded_contract, metadata, snapshot = M.open_parent_snapshot(
        args.parent_snapshot,
        expected_snapshot_sha256=args.parent_snapshot_sha256,
        base_config=context["config"],
    )
    if (
        loaded_contract != base_contract
        or snapshot["checkpoint_sha256"]
        != args.distill_parent_checkpoint_sha256
        or snapshot["run_contract_sha256"]
        != args.distill_parent_contract_sha256
        or snapshot["source"] != source_identity(ROOT)
        or snapshot["state"]["step"] != args.distill_parent_step
    ):
        raise M.DistillForkError("immutable fork parent identity differs")
    return state, metadata, snapshot, base_contract


def _revalidate(
    args,
    context,
    modules,
    M,
    *,
    teacher_identity,
    snapshot_identity,
    base_contract,
    pair,
) -> None:
    jax, jnp, np, BC, F, D, CR, K, P, N, R, cell_spec, base_spec, L = modules
    del jax, jnp, np, BC, CR, P, N, cell_spec, base_spec, L
    BASE_DISTILL._revalidate(
        args, context, modules, teacher_identity=teacher_identity
    )
    if (
        _strict_contract(args.distill_parent_run_dir / "contract.json", K)
        != base_contract
        or source_identity(ROOT) != pair["source"]
    ):
        raise M.DistillForkError("fork source/base contract changed")
    reopened = M.open_parent_snapshot(
        args.parent_snapshot,
        expected_snapshot_sha256=args.parent_snapshot_sha256,
        base_config=context["config"],
    )
    if reopened[3] != snapshot_identity:
        raise M.DistillForkError("fork parent snapshot changed")
    F.revalidate_shared_materialization_manifest(context["input_identity"])
    D.revalidate_teacher_cache_identity(teacher_identity)


def _metadata(summary, pair, arm_config, layout, M):
    return M.checkpoint_metadata(
        summary,
        pair=pair,
        arm_config=arm_config,
        parameter_layout=layout,
    )


def _validate_loaded_metadata(metadata, expected, rolling, M):
    required = {
        **dict(expected),
        "rolling_slot": rolling.slot,
        "save_generation": rolling.generation,
    }
    if metadata != required:
        raise M.DistillForkError("fork checkpoint metadata differs")


def _health(contract, event, summary, **extra):
    return {
        "format": HEALTH_FORMAT,
        "version": HEALTH_VERSION,
        "event": event,
        "contract_sha256": contract["contract_sha256"],
        **dict(summary),
        **extra,
    }


def _train(args) -> int:
    modules = BASE_DISTILL._runtime_modules()
    jax, jnp, np, BC, CKF, D, CR, K, P, N, R, cell_spec, base_spec, L = modules
    del BC, P, N, R, base_spec, L
    from training.lg45 import cell_region_distill_fork as M

    PILOT_RUNNER._guard_disjoint(
        args.parent_checkpoint, args.parent_run_dir, args.out_dir
    )
    PILOT_RUNNER._guard_cache_disjoint(args.shared_materialization_cache, args.out_dir)
    PILOT_RUNNER._guard_cache_disjoint(args.teacher_cache, args.out_dir)
    _guard_tree_disjoint(args.distill_parent_run_dir, args.out_dir, "base distill run")
    _guard_tree_disjoint(args.parent_snapshot, args.out_dir, "parent snapshot")
    context = BASE_DISTILL._load_context(args, modules)
    teacher = _teacher(args, context, D)
    context["teacher_identity"] = teacher.identity
    parent_state, parent_metadata, snapshot, base_contract = _load_parent(
        args, context, modules, M
    )
    if base_contract["distillation"]["teacher_cache"] != teacher.identity:
        raise M.DistillForkError("base distillation teacher identity differs")
    layout = D.production_parameter_layout(cell_spec)
    arm_config = M.ForkConfig.for_arm(args.arm)
    source = source_identity(ROOT)
    pair = M.build_pair_identity(
        pair_id=args.pair_id,
        parent_snapshot=snapshot,
        base_contract=base_contract,
        input_cache=context["input_identity"],
        teacher_cache=teacher.identity,
        source=source,
        max_fork_updates=args.max_fork_updates,
    )
    runtime = {
        "requested_platform": args.platform,
        "compute_dtype": context["config"].compute_dtype,
        "master_dtype": "float32",
        "algorithm": "sequential-physical-b1-dynamic-early-pass-type-multiplier",
        "identity": BASE._jsonable(
            BASE._runtime_identity(jax, np, context["device"])
        ),
        "requirements": BASE._jsonable(context["requirements"]),
    }
    contract = M.build_arm_contract(
        pair=pair,
        arm_config=arm_config,
        base_contract=base_contract,
        source=source,
        runtime=runtime,
    )
    summary = M.validate_fork_state(
        parent_state,
        context["config"],
        snapshot,
        max_fork_updates=args.max_fork_updates,
        metadata=parent_metadata,
    )
    if summary["fork_updates"] + args.updates > args.max_fork_updates:
        raise M.DistillForkError("requested updates exceed the matched pair window")
    D.validate_cache_window(summary, context["config"], args.updates)
    dry = {
        "format": HEALTH_FORMAT,
        "version": HEALTH_VERSION,
        "event": "train_dry_run",
        "writes_performed": False,
        "contract": contract,
        "pair": pair,
        "arm": arm_config.to_dict(),
        "parent_state": summary,
        "parameter_layout": layout.to_dict(),
        "planned_additional_updates": args.updates,
        "planned_end_step": summary["step"] + args.updates,
        "planned_rows": [
            summary["sampler_cursor"],
            summary["sampler_cursor"]
            + args.updates * context["config"].gradient_accumulation_steps,
        ],
        "device": context["device"],
    }
    _revalidate(
        args,
        context,
        modules,
        M,
        teacher_identity=teacher.identity,
        snapshot_identity=snapshot,
        base_contract=base_contract,
        pair=pair,
    )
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
    copied, initial_fresh, observed_layout = D.partition_cell_region_parameters(
        child, lineage
    )
    if (
        observed_layout != layout
        or lineage != base_contract["distillation"]["initialization"]
        or tuple(parent_state.trainable_params) != layout.fresh_names
    ):
        raise M.DistillForkError("fork reconstruction/parent fresh tree differs")
    template = D.parameter_template(child)
    del child, initial_fresh, context["parent_state"]
    gc.collect()
    if args.resume_latest:
        BASE._guard_resume_output(args.out_dir)
        if (args.out_dir / "contract.json").read_bytes() != K.canonical_json(contract) + b"\n":
            raise M.DistillForkError("resume arm contract differs")
        state, loaded_contract, metadata, rolling = CKF.load_generation_checkpoint(
            args.out_dir / "checkpoints",
            expected_contract_sha256=contract["contract_sha256"],
            registry={
                "CellRegionDistillState": D.CellRegionDistillState,
                "AdamState": type(parent_state.optimizer),
            },
        )
        if loaded_contract != contract:
            raise M.DistillForkError("loaded fork contract differs")
        summary = M.validate_fork_state(
            state,
            context["config"],
            snapshot,
            max_fork_updates=args.max_fork_updates,
            metadata=metadata,
        )
        _validate_loaded_metadata(
            metadata, _metadata(summary, pair, arm_config, layout, M), rolling, M
        )
        generation = rolling.generation
        resumed = True
    else:
        BASE.guard_fresh_output(args.out_dir)
        args.out_dir.mkdir(parents=True, exist_ok=False)
        K.write_json_atomic(args.out_dir / "contract.json", contract)
        state = parent_state
        generation = 0
        rolling = CKF.save_generation_checkpoint(
            args.out_dir / "checkpoints",
            state,
            contract,
            step=summary["step"],
            generation=generation,
            metadata=_metadata(summary, pair, arm_config, layout, M),
        )
        resumed = False
    if summary["fork_updates"] + args.updates > args.max_fork_updates:
        raise M.DistillForkError("resume would exceed the matched pair window")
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
        return M.train_step(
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
    dynamic_multiplier = jnp.asarray(
        arm_config.early_pass_type_multiplier, jnp.float32
    )
    last_saved = rolling.step
    started = time.perf_counter()
    for local in range(args.updates):
        cursor = int(np.asarray(jax.device_get(state.sampler_cursor)))
        batch = context["materialized"].batch(
            cursor, context["config"].gradient_accumulation_steps
        )
        teacher_batch = teacher.batch(
            cursor, context["config"].gradient_accumulation_steps
        )
        update_started = time.perf_counter()
        state, diagnostics = update(
            state,
            copied,
            batch.inputs,
            teacher_batch,
            batch.phases,
            dynamic_multiplier,
        )
        diagnostics = jax.device_get(diagnostics)
        summary = M.validate_fork_state(
            state,
            context["config"],
            snapshot,
            max_fork_updates=args.max_fork_updates,
        )
        final = local + 1 == args.updates
        if summary["step"] % args.checkpoint_every == 0 or final:
            generation += 1
            rolling = CKF.save_generation_checkpoint(
                args.out_dir / "checkpoints",
                state,
                contract,
                step=summary["step"],
                generation=generation,
                metadata=_metadata(summary, pair, arm_config, layout, M),
            )
            last_saved = summary["step"]
        if summary["step"] % args.log_every == 0 or final:
            loss = {
                name: float(np.asarray(value))
                for name, value in zip(
                    diagnostics.loss._fields, diagnostics.loss, strict=True
                )
            }
            event = _health(
                contract,
                "update",
                summary,
                loss=loss,
                early_pass_eligible_count=(
                    loss["early_pass_eligible"]
                    * context["config"].gradient_accumulation_steps
                ),
                gradient_norm=float(np.asarray(diagnostics.gradient_norm)),
                clipped_gradient_norm=float(
                    np.asarray(diagnostics.clipped_gradient_norm)
                ),
                learning_rate=float(np.asarray(diagnostics.learning_rate)),
                dynamic_early_pass_type_multiplier=float(
                    np.asarray(dynamic_multiplier)
                ),
                update_seconds=time.perf_counter() - update_started,
                checkpoint_sha256=(
                    rolling.sha256 if last_saved == summary["step"] else None
                ),
                time_unix=time.time(),
            )
            scalars = (
                *loss.values(),
                event["gradient_norm"],
                event["clipped_gradient_norm"],
            )
            if not all(math.isfinite(value) for value in scalars):
                raise M.DistillForkError("fork health is non-finite")
            BASE._append_jsonl(health_path, event, K)
            _emit(event)
    handoff = D.materialize_handoff(copied, state, template)
    handoff_path = args.out_dir / f"handoff-step-{summary['step']:06d}.checkpoint"
    if os.path.lexists(os.fspath(handoff_path)):
        raise FileExistsError("fork handoff already exists")
    handoff_sha = K.save(
        handoff_path,
        handoff,
        contract,
        metadata={
            **_metadata(summary, pair, arm_config, layout, M),
            "optimizer_state": "absent-reset-required",
            "supervised_child_clocks": "reset-required",
        },
    )
    _revalidate(
        args,
        context,
        modules,
        M,
        teacher_identity=teacher.identity,
        snapshot_identity=snapshot,
        base_contract=base_contract,
        pair=pair,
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
    if args.command == "snapshot-parent":
        return _snapshot(args)
    return _train(args)


if __name__ == "__main__":
    raise SystemExit(main())
