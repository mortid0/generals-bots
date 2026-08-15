#!/usr/bin/env python3
"""Prepare cached parent logits and train a fresh-only Cell-Region warm-start."""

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

from scripts import lg45_train_bc as BASE
from scripts import lg45_train_experimental_pilot as PILOT_RUNNER


SOURCE_FORMAT = "generals-bots.lg45-cell-region-distill-source"
SOURCE_VERSION = 1
HEALTH_FORMAT = "generals-bots.lg45-cell-region-distill-health"
HEALTH_VERSION = 1
SOURCE_FILES = (
    "training/lg45/cell_region_distill.py",
    "training/lg45/cell_region_network.py",
    "training/lg45/cell_region_spec.py",
    "training/lg45/network.py",
    "training/lg45/checkpoint.py",
    "training/lg45/materialized.py",
    "training/lg45/bc_v2_fork.py",
    "training/policy.py",
    "training/run4/learner.py",
    "configs/lg45_cell_region/model.json",
    "scripts/lg45_cell_region_distill.py",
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
    files: dict[str, str] = {}
    for relative in SOURCE_FILES:
        path = root / relative
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"distillation source dependency is unsafe: {relative}")
        files[relative] = BASE._file_sha256(path)
    value = {
        "format": SOURCE_FORMAT,
        "version": SOURCE_VERSION,
        "algorithm": "sha256",
        "pilot_source": PILOT_RUNNER.source_identity(root),
        "files": files,
    }
    value["source_sha256"] = _identity_sha256(value)
    return value


def _add_parent_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--parent-run-dir", type=Path, required=True)
    parser.add_argument("--parent-checkpoint", type=Path, required=True)
    parser.add_argument("--parent-checkpoint-sha256", required=True)
    parser.add_argument("--parent-contract-sha256", required=True)
    parser.add_argument(
        "--split-manifest", type=Path, default=BASE.DEFAULT_SPLIT_MANIFEST
    )
    parser.add_argument(
        "--split-manifest-sha256",
        default=BASE.DEFAULT_SPLIT_MANIFEST_SHA256,
    )
    parser.add_argument(
        "--architecture-semantic-sha256", required=True
    )
    parser.add_argument(
        "--architecture-config",
        type=Path,
        default=ROOT / "configs/lg45_cell_region/model.json",
    )
    parser.add_argument(
        "--shared-materialization-cache", type=Path, required=True
    )
    parser.add_argument("--materialization-shard-size", type=int, default=256)
    parser.add_argument("--initialization-seed", type=int, default=20260813)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1.0e-4)
    parser.add_argument("--gradient-clip", type=float, default=1.0)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--type-coefficient", type=float, default=1.0)
    parser.add_argument("--move-coefficient", type=float, default=1.0)
    parser.add_argument("--build-coefficient", type=float, default=1.0)
    parser.add_argument("--value-coefficient", type=float, default=0.25)
    parser.add_argument("--platform", choices=("gpu", "cpu"), default="cpu")
    parser.add_argument("--require-device-count", type=int, default=1)
    parser.add_argument("--require-device-kind")
    parser.add_argument("--require-device-memory-bytes", type=int, default=0)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    prepare = subparsers.add_parser("prepare-teacher")
    _add_parent_arguments(prepare)
    prepare.add_argument("--out-teacher-cache", type=Path, required=True)
    prepare.add_argument("--teacher-shard-size", type=int, default=256)
    prepare.add_argument("--teacher-inference-batch-size", type=int, default=16)
    prepare.add_argument("--dry-run", action="store_true")
    train = subparsers.add_parser("train")
    _add_parent_arguments(train)
    train.add_argument("--teacher-cache", type=Path, required=True)
    train.add_argument("--teacher-cache-contract-sha256", required=True)
    train.add_argument("--out-dir", type=Path, required=True)
    train.add_argument("--updates", type=int, required=True)
    train.add_argument("--checkpoint-every", type=int, default=16)
    train.add_argument("--log-every", type=int, default=1)
    train.add_argument("--resume-latest", action="store_true")
    train.add_argument("--dry-run", action="store_true")
    return parser


def _validate_args(parser: argparse.ArgumentParser, args) -> None:
    positive = (
        args.materialization_shard_size,
        args.gradient_accumulation_steps,
        args.require_device_count,
    )
    if min(positive) <= 0:
        parser.error("cache/accumulation/device counts must be positive")
    values = (
        args.learning_rate,
        args.gradient_clip,
        args.temperature,
    )
    if any(not math.isfinite(value) or value <= 0.0 for value in values):
        parser.error("learning-rate/clip/temperature must be finite and positive")
    coefficients = (
        args.type_coefficient,
        args.move_coefficient,
        args.build_coefficient,
        args.value_coefficient,
    )
    if any(not math.isfinite(value) or value < 0.0 for value in coefficients):
        parser.error("loss coefficients must be finite and nonnegative")
    if not any(coefficients):
        parser.error("at least one loss coefficient must be positive")
    if args.require_device_memory_bytes < 0:
        parser.error("device memory requirement must be nonnegative")
    if args.command == "prepare-teacher":
        if min(args.teacher_shard_size, args.teacher_inference_batch_size) <= 0:
            parser.error("teacher shard/inference batch must be positive")
    else:
        if min(args.updates, args.checkpoint_every, args.log_every) <= 0:
            parser.error("updates/checkpoint/log counts must be positive")
        if args.resume_latest and args.dry_run:
            parser.error("--resume-latest and --dry-run are mutually exclusive")


def _runtime_modules():
    import jax
    import jax.numpy as jnp
    import numpy as np

    from training.lg45 import bc as BC
    from training.lg45 import bc_v2_fork as F
    from training.lg45 import cell_region_distill as D
    from training.lg45 import cell_region_network as CR
    from training.lg45 import checkpoint as K
    from training.lg45 import experimental_pilot as P
    from training.lg45 import network as N
    from training.lg45 import replay as R
    from training.lg45.cell_region_spec import CellRegionSpec
    from training.lg45.spec import DEFAULT_SPEC
    from training.run4 import learner as L

    return jax, jnp, np, BC, F, D, CR, K, P, N, R, CellRegionSpec(), DEFAULT_SPEC, L


def _emit(value: Mapping[str, Any]) -> None:
    print(_canonical_json(dict(value)).decode("ascii"), flush=True)


def _config(args, D):
    return D.DistillConfig(
        active_depth=3,
        plan_samples=4096,
        microbatch_size=1,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        gradient_clip=args.gradient_clip,
        temperature=args.temperature,
        type_coefficient=args.type_coefficient,
        move_coefficient=args.move_coefficient,
        build_coefficient=args.build_coefficient,
        value_coefficient=args.value_coefficient,
        initialization_seed=args.initialization_seed,
        compute_dtype="bfloat16",
    )


def _load_context(args, modules):
    (
        jax,
        jnp,
        np,
        BC,
        F,
        D,
        CR,
        K,
        P,
        N,
        R,
        cell_spec,
        base_spec,
        L,
    ) = modules
    PILOT_RUNNER._guard_disjoint(
        args.parent_checkpoint, args.parent_run_dir, args.shared_materialization_cache
    )
    dataset = R.AuthenticatedDataset(
        args.split_manifest,
        expected_sha256=args.split_manifest_sha256,
        split="train",
    )
    parent_state, parent_config, parent, parent_summary = PILOT_RUNNER._load_parent(
        args,
        dataset,
        jax=jax,
        np=np,
        BC=BC,
        K=K,
        P=P,
        N=N,
        spec=base_spec,
        L=L,
    )
    architecture = P.architecture_identity(
        "cell-region-k32",
        expected_semantic_sha256=args.architecture_semantic_sha256,
        config_path=args.architecture_config,
    )
    config = _config(args, D)
    plan_config = P.make_pilot_config(
        parent_config,
        architecture,
        initialization_seed=args.initialization_seed,
        d4_coefficient_start=0.0,
        d4_coefficient_end=0.0,
        d4_ramp_updates=0,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        build_decision_coefficient=0.0,
        build_positive_weight=1.0,
        region_load_balance_coefficient=0.0,
        region_assignment_entropy_penalty_coefficient=0.0,
        region_pairwise_cosine_coefficient=0.0,
    )
    plan = dataset.make_epoch_plan(
        0,
        samples=4096,
        seed=plan_config.objective.seed,
        build_fraction=plan_config.objective.build_fraction,
        augment_d4=plan_config.objective.augment_d4,
    )
    materialized, input_identity = F.open_shared_materialization_cache(
        args.shared_materialization_cache,
        dataset,
        plan,
        materializer_source_sha256=parent.source_sha256,
        shard_size=args.materialization_shard_size,
    )
    source = source_identity(ROOT)
    device = BASE._device_report(jax, args.platform)
    requirements = {
        "device_count": args.require_device_count,
        "device_kind": args.require_device_kind,
        "minimum_device_memory_bytes": args.require_device_memory_bytes,
    }
    BASE._enforce_runtime_requirements(device, requirements)
    return {
        "dataset": dataset,
        "parent_state": parent_state,
        "parent": parent,
        "parent_summary": parent_summary,
        "architecture": architecture,
        "config": config,
        "plan": plan,
        "materialized": materialized,
        "input_identity": input_identity,
        "source": source,
        "device": device,
        "requirements": requirements,
        "cell_spec": cell_spec,
    }


def _revalidate(args, context, modules, *, teacher_identity=None) -> None:
    (
        jax,
        jnp,
        np,
        BC,
        F,
        D,
        CR,
        K,
        P,
        N,
        R,
        cell_spec,
        base_spec,
        L,
    ) = modules
    del jax, jnp, np, BC, CR, P, N, cell_spec, base_spec, L
    PILOT_RUNNER._guard_disjoint(
        args.parent_checkpoint, args.parent_run_dir, args.shared_materialization_cache
    )
    if K.file_sha256(args.parent_checkpoint) != args.parent_checkpoint_sha256:
        raise D.DistillContractError("immutable parent checkpoint changed")
    if R.file_sha256(args.split_manifest) != args.split_manifest_sha256:
        raise D.DistillContractError("split manifest changed")
    if source_identity(ROOT) != context["source"]:
        raise D.DistillContractError("distillation source ledger changed")
    F.revalidate_shared_materialization_manifest(context["input_identity"])
    if teacher_identity is not None:
        D.revalidate_teacher_cache_identity(teacher_identity)


def _prepare_teacher(args, context, modules) -> int:
    jax, jnp, np, BC, F, D, CR, K, P, N, R, cell_spec, base_spec, L = modules
    del BC, F, CR, K, P, R, cell_spec, base_spec, L
    PILOT_RUNNER._guard_disjoint(
        args.parent_checkpoint, args.parent_run_dir, args.out_teacher_cache
    )
    PILOT_RUNNER._guard_cache_disjoint(
        args.shared_materialization_cache, args.out_teacher_cache
    )
    contract = D.teacher_cache_contract(
        parent=context["parent"].to_dict(),
        input_cache=context["input_identity"],
        source=context["source"],
        samples=4096,
        shard_size=args.teacher_shard_size,
    )
    dry = {
        "format": HEALTH_FORMAT,
        "version": HEALTH_VERSION,
        "event": "teacher_cache_dry_run",
        "writes_performed": False,
        "contract": contract,
        "out_teacher_cache": os.fspath(args.out_teacher_cache.resolve(strict=False)),
        "input_cache": context["input_identity"],
        "parent": context["parent"].to_dict(),
        "device": context["device"],
        "raw_payload_bytes": 67_174_400,
    }
    _revalidate(args, context, modules)
    if args.dry_run:
        BASE.guard_fresh_output(args.out_teacher_cache)
        _emit(dry)
        return 0
    BASE.guard_fresh_output(args.out_teacher_cache)
    parent_params = context["parent_state"].params
    del context["parent_state"]
    gc.collect()

    def forward_many(params, inputs):
        return jax.vmap(
            lambda one: N.actor_forward(
                params,
                one,
                active_depth=3,
                compute_dtype=jnp.bfloat16,
            )
        )(inputs)

    compiled = jax.jit(forward_many)

    def producer(start: int, count: int):
        pieces = {name: [] for name in D.TEACHER_FIELDS}
        for offset in range(0, count, args.teacher_inference_batch_size):
            take = min(args.teacher_inference_batch_size, count - offset)
            batch = context["materialized"].batch(start + offset, take)
            output = jax.device_get(compiled(parent_params, batch.inputs))
            for name in D.TEACHER_FIELDS:
                pieces[name].append(np.asarray(getattr(output, name), np.float32))
        return D.TeacherBatch(
            *(jnp.asarray(np.concatenate(pieces[name], axis=0)) for name in D.TEACHER_FIELDS)
        )

    started = time.perf_counter()
    cache, claim, completion = D.build_teacher_cache(
        args.out_teacher_cache,
        contract,
        producer,
        owner={
            "pid": os.getpid(),
            "purpose": "cell-region-parent-logit-cache",
            "contract_sha256": contract["contract_sha256"],
        },
    )
    _revalidate(args, context, modules, teacher_identity=cache.identity)
    _emit(
        {
            **dry,
            "event": "teacher_cache_complete",
            "writes_performed": True,
            "teacher_cache": cache.identity,
            "claim": claim,
            "completion": completion,
            "shards": len(cache.manifest["shards"]),
            "payload_bytes": sum(x["bytes"] for x in cache.manifest["shards"]),
            "elapsed_seconds": time.perf_counter() - started,
        }
    )
    return 0


def _metadata(summary, context, layout, D):
    return D.checkpoint_metadata(
        summary,
        parent_checkpoint_sha256=context["parent"].checkpoint_sha256,
        input_cache_payload_sha256=context["input_identity"]["payload_sha256"],
        teacher_cache_payload_sha256=context["teacher_identity"]["payload_sha256"],
        parameter_layout=layout,
    )


def _validate_loaded_generation_metadata(metadata, expected, rolling, D) -> None:
    """Require the base state identity and authenticated rotation identity."""

    required = {
        **dict(expected),
        "rolling_slot": rolling.slot,
        "save_generation": rolling.generation,
    }
    if metadata != required:
        raise D.DistillContractError("resume checkpoint metadata differs")


def _health(contract, event: str, summary, **extra):
    return {
        "format": HEALTH_FORMAT,
        "version": HEALTH_VERSION,
        "event": event,
        "contract_sha256": contract["contract_sha256"],
        **dict(summary),
        **extra,
    }


def _train(args, context, modules) -> int:
    jax, jnp, np, BC, F, D, CR, K, P, N, R, cell_spec, base_spec, L = modules
    del BC, F, N, R, base_spec, L
    PILOT_RUNNER._guard_cache_disjoint(args.teacher_cache, args.out_dir)
    PILOT_RUNNER._guard_cache_disjoint(args.shared_materialization_cache, args.out_dir)
    PILOT_RUNNER._guard_disjoint(args.parent_checkpoint, args.parent_run_dir, args.out_dir)
    PILOT_RUNNER._guard_disjoint(
        args.parent_checkpoint, args.parent_run_dir, args.teacher_cache
    )
    PILOT_RUNNER._guard_cache_disjoint(
        args.shared_materialization_cache, args.teacher_cache
    )
    teacher = D.TeacherCache.open(
        args.teacher_cache,
        expected_contract_sha256=args.teacher_cache_contract_sha256,
    )
    expected_teacher_contract = D.teacher_cache_contract(
        parent=context["parent"].to_dict(),
        input_cache=context["input_identity"],
        source=context["source"],
        samples=4096,
        shard_size=teacher.manifest["contract"]["shard_size"],
    )
    if teacher.manifest["contract"] != expected_teacher_contract:
        raise D.DistillContractError("teacher cache contract differs from live inputs")
    context["teacher_identity"] = teacher.identity
    layout = D.production_parameter_layout(cell_spec)
    dry_record = {
        "format": HEALTH_FORMAT,
        "version": HEALTH_VERSION,
        "event": "train_dry_run",
        "writes_performed": False,
        "child_allocated": False,
        "contract_created": False,
        "config": context["config"].to_dict(),
        "config_sha256": context["config"].sha256,
        "model": context["architecture"],
        "parent": context["parent"].to_dict(),
        "parent_state": context["parent_summary"],
        "input_cache": context["input_identity"],
        "teacher_cache": teacher.identity,
        "parameter_layout": layout.to_dict(),
        "memory": D.persistent_memory_ledger(layout),
        "planned_updates": args.updates,
        "planned_examples": args.updates * context["config"].gradient_accumulation_steps,
        "device": context["device"],
    }
    _revalidate(args, context, modules, teacher_identity=teacher.identity)
    if args.dry_run:
        BASE.guard_fresh_output(args.out_dir)
        D.validate_cache_window(
            {"sampler_epoch": 0, "sampler_cursor": 0}, context["config"], args.updates
        )
        _emit(dry_record)
        return 0

    child, lineage = CR.partial_initialize_from_v2(
        context["parent_state"].params,
        jax.random.PRNGKey(context["config"].initialization_seed),
        cell_spec,
        parent_sha256=context["parent"].checkpoint_sha256,
    )
    copied, fresh, observed_layout = D.partition_cell_region_parameters(child, lineage)
    if observed_layout != layout:
        raise D.DistillContractError("executed parameter layout differs from dry ledger")
    template = D.parameter_template(child)
    initial_state = D.initialize_distill_state(fresh, context["config"])
    runtime = {
        "requested_platform": args.platform,
        "compute_dtype": "bfloat16",
        "master_dtype": "float32",
        "identity": BASE._jsonable(BASE._runtime_identity(jax, np, context["device"])),
        "requirements": BASE._jsonable(context["requirements"]),
    }
    contract = D.build_run_contract(
        config=context["config"],
        parent=context["parent"].to_dict(),
        model=context["architecture"],
        data=context["dataset"].attestation,
        input_cache=context["input_identity"],
        teacher_cache=teacher.identity,
        source=context["source"],
        runtime=runtime,
        initialization_lineage=lineage,
        parameter_layout=layout,
    )
    del child, fresh, context["parent_state"]
    gc.collect()
    if args.resume_latest:
        BASE._guard_resume_output(args.out_dir)
        contract_path = args.out_dir / "contract.json"
        if contract_path.read_bytes() != K.canonical_json(contract) + b"\n":
            raise D.DistillContractError("resume contract differs")
        state, loaded_contract, metadata, rolling = D.load_generation_checkpoint(
            args.out_dir / "checkpoints",
            expected_contract_sha256=contract["contract_sha256"],
        )
        if loaded_contract != contract:
            raise D.DistillContractError("loaded distillation contract differs")
        summary = D.validate_distill_state(state, context["config"], metadata=metadata)
        expected_metadata = _metadata(summary, context, layout, D)
        _validate_loaded_generation_metadata(
            metadata, expected_metadata, rolling, D
        )
        generation = rolling.generation
        resumed = True
    else:
        BASE.guard_fresh_output(args.out_dir)
        args.out_dir.mkdir(parents=True, exist_ok=False)
        K.write_json_atomic(args.out_dir / "contract.json", contract)
        state = initial_state
        summary = D.validate_distill_state(state, context["config"])
        generation = 0
        rolling = D.save_generation_checkpoint(
            args.out_dir / "checkpoints",
            state,
            contract,
            generation=generation,
            metadata=_metadata(summary, context, layout, D),
        )
        resumed = False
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

    def compiled_update(
        current_state, copied_parameters, input_batch, teacher_batch
    ):
        return D.train_step(
            current_state,
            copied_parameters,
            input_batch,
            teacher_batch,
            context["config"],
            student_forward=forward,
        )

    update = jax.jit(compiled_update)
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
            state, copied, batch.inputs, teacher_batch
        )
        diagnostics = jax.device_get(diagnostics)
        summary = D.validate_distill_state(state, context["config"])
        final = local + 1 == args.updates
        if summary["step"] % args.checkpoint_every == 0 or final:
            generation += 1
            rolling = D.save_generation_checkpoint(
                args.out_dir / "checkpoints",
                state,
                contract,
                generation=generation,
                metadata=_metadata(summary, context, layout, D),
            )
            last_saved = summary["step"]
        if summary["step"] % args.log_every == 0 or final:
            loss = {name: float(np.asarray(value)) for name, value in zip(diagnostics.loss._fields, diagnostics.loss, strict=True)}
            event = _health(
                contract,
                "update",
                summary,
                loss=loss,
                gradient_norm=float(np.asarray(diagnostics.gradient_norm)),
                clipped_gradient_norm=float(np.asarray(diagnostics.clipped_gradient_norm)),
                learning_rate=float(np.asarray(diagnostics.learning_rate)),
                update_seconds=time.perf_counter() - update_started,
                checkpoint_sha256=(rolling.sha256 if last_saved == summary["step"] else None),
                time_unix=time.time(),
            )
            if not all(math.isfinite(value) for value in (*loss.values(), event["gradient_norm"], event["clipped_gradient_norm"])):
                raise D.DistillContractError("non-finite distillation health")
            BASE._append_jsonl(health_path, event, K)
            _emit(event)
    handoff = D.materialize_handoff(copied, state, template)
    handoff_path = args.out_dir / f"handoff-step-{summary['step']:06d}.checkpoint"
    if os.path.lexists(os.fspath(handoff_path)):
        raise FileExistsError("handoff checkpoint already exists")
    handoff_sha = K.save(
        handoff_path,
        handoff,
        contract,
        metadata={
            **_metadata(summary, context, layout, D),
            "optimizer_state": "absent-reset-required",
            "supervised_child_clocks": "reset-required",
        },
    )
    _revalidate(args, context, modules, teacher_identity=teacher.identity)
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
    modules = _runtime_modules()
    context = _load_context(args, modules)
    if args.command == "prepare-teacher":
        return _prepare_teacher(args, context, modules)
    return _train(args, context, modules)


if __name__ == "__main__":
    raise SystemExit(main())
