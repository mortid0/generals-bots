#!/usr/bin/env python3
"""Run a fail-closed Patch49, adaptive-role, or Cell-Region BC-v2 pilot.

The frozen v2 checkpoint is an immutable parent.  This runner creates a new
child lineage with architecture-specific initialization, reset Adam,
reset clocks, batch one, active depth three, and an authenticated 4096-row
epoch plan.  It never resumes or mutates the v2 lineage.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import lg45_train_bc as BASE


SOURCE_FORMAT = "generals-bots.lg45-experimental-pilot-source"
SOURCE_VERSION = 1
HEALTH_FORMAT = "generals-bots.lg45-experimental-pilot-health"
HEALTH_VERSION = 1
SOURCE_FILES = (
    "training/lg45/bc_v2.py",
    "training/lg45/bc_v2_fork.py",
    "training/lg45/experimental_pilot.py",
    "training/lg45/adaptive_role_spec.py",
    "training/lg45/adaptive_role_network.py",
    "training/lg45/cell_region_spec.py",
    "training/lg45/cell_region_network.py",
    "training/lg45/spec.py",
    "training/lg45/network.py",
    "configs/lg45/model.json",
    "configs/lg45_adaptive_roles/model.json",
    "configs/lg45_cell_region/model.json",
    "scripts/lg45_train_experimental_pilot.py",
)


def _runtime_modules():
    import jax
    import numpy as np

    from training.lg45 import bc as BC
    from training.lg45 import bc_v2_fork as F
    from training.lg45 import checkpoint as K
    from training.lg45 import experimental_pilot as P
    from training.lg45 import network as N
    from training.lg45 import replay as R
    from training.lg45.spec import DEFAULT_SPEC
    from training.run4 import learner as L

    return jax, np, BC, F, K, P, N, R, DEFAULT_SPEC, L


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--architecture",
        choices=("patch49-reset", "adaptive-role", "cell-region-k32"),
        required=True,
    )
    parser.add_argument("--architecture-semantic-sha256", required=True)
    parser.add_argument("--architecture-config", type=Path)
    parser.add_argument("--out-dir", type=Path, required=True)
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
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument(
        "--gradient-accumulation-steps", type=int, required=True
    )
    parser.add_argument("--learning-rate", type=float, required=True)
    parser.add_argument("--initialization-seed", type=int, default=20260813)
    parser.add_argument("--d4-coefficient-start", type=float, default=0.0)
    parser.add_argument("--d4-coefficient-end", type=float, default=0.1)
    parser.add_argument("--d4-ramp-updates", type=int, default=100)
    parser.add_argument(
        "--build-decision-coefficient", type=float, default=0.0
    )
    parser.add_argument("--build-positive-weight", type=float, default=1.0)
    parser.add_argument(
        "--region-load-balance-coefficient", type=float, default=0.0
    )
    parser.add_argument(
        "--region-assignment-entropy-penalty-coefficient",
        type=float,
        default=0.0,
    )
    parser.add_argument(
        "--region-pairwise-cosine-coefficient", type=float, default=0.0
    )
    parser.add_argument("--checkpoint-every", type=int, default=10)
    parser.add_argument("--log-every", type=int, default=1)
    parser.add_argument("--health-snapshot-every", type=int, default=10)
    parser.add_argument("--platform", choices=("gpu", "cpu"), default="cpu")
    parser.add_argument("--require-device-count", type=int, default=1)
    parser.add_argument("--require-device-kind")
    parser.add_argument("--require-device-memory-bytes", type=int, default=0)
    parser.add_argument("--shared-materialization-cache", type=Path)
    parser.add_argument("--materialization-shard-size", type=int, default=256)
    parser.add_argument("--resume-latest", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    return parser


def _validate_args(parser: argparse.ArgumentParser, args) -> None:
    if args.steps <= 0:
        parser.error("--steps must be positive")
    if args.gradient_accumulation_steps <= 0:
        parser.error("--gradient-accumulation-steps must be positive")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0.0:
        parser.error("--learning-rate must be finite/positive")
    if min(
        args.checkpoint_every,
        args.log_every,
        args.health_snapshot_every,
        args.materialization_shard_size,
        args.require_device_count,
    ) <= 0:
        parser.error("checkpoint/log/cache/device counts must be positive")
    if args.require_device_memory_bytes < 0:
        parser.error("--require-device-memory-bytes must be nonnegative")
    if args.require_device_kind == "":
        parser.error("--require-device-kind must not be empty")
    if args.d4_ramp_updates < 0:
        parser.error("--d4-ramp-updates must be nonnegative")
    if (
        not math.isfinite(args.build_decision_coefficient)
        or args.build_decision_coefficient < 0.0
    ):
        parser.error(
            "--build-decision-coefficient must be finite/nonnegative"
        )
    if (
        not math.isfinite(args.build_positive_weight)
        or args.build_positive_weight <= 0.0
    ):
        parser.error("--build-positive-weight must be finite/positive")
    coefficients = (
        args.d4_coefficient_start,
        args.d4_coefficient_end,
        args.region_load_balance_coefficient,
        args.region_assignment_entropy_penalty_coefficient,
        args.region_pairwise_cosine_coefficient,
    )
    if any(not math.isfinite(value) or value < 0.0 for value in coefficients):
        parser.error("objective coefficients must be finite/nonnegative")
    region_coefficients = coefficients[2:]
    if args.architecture != "cell-region-k32" and any(region_coefficients):
        parser.error("region auxiliary terms require cell-region-k32")
    if args.smoke and (args.steps != 1 or any(region_coefficients)):
        parser.error("--smoke requires one step and zero region auxiliaries")
    if args.dry_run and args.resume_latest:
        parser.error("--dry-run and --resume-latest are mutually exclusive")


def source_identity(root: Path = ROOT) -> dict[str, Any]:
    files: dict[str, str] = {}
    for relative in SOURCE_FILES:
        path = root / relative
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"pilot source dependency is unsafe: {relative}")
        files[relative] = BASE._file_sha256(path)
    value = {
        "format": SOURCE_FORMAT,
        "version": SOURCE_VERSION,
        "algorithm": "sha256",
        "base_source": BASE.source_identity(root),
        "files": files,
    }
    value["source_sha256"] = hashlib.sha256(
        json.dumps(
            value,
            allow_nan=False,
            ensure_ascii=True,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()
    return value


def _guard_disjoint(parent_checkpoint: Path, parent_run: Path, output: Path) -> None:
    if parent_run.is_symlink() or not parent_run.is_dir():
        raise ValueError("parent run must be an existing non-symlink directory")
    checkpoint = parent_checkpoint.resolve()
    run = parent_run.resolve()
    target = output.resolve(strict=False)
    if run not in checkpoint.parents:
        raise ValueError("parent checkpoint is outside the declared parent run")
    relative = checkpoint.relative_to(run)
    if len(relative.parts) < 2 or relative.parts[0] != "checkpoints":
        raise ValueError("parent checkpoint is outside the checkpoints tree")
    if (
        target == run
        or run in target.parents
        or target in run.parents
        or target == checkpoint
        or checkpoint in target.parents
        or target in checkpoint.parents
    ):
        raise ValueError("pilot output and immutable parent must be disjoint")


def _guard_cache_disjoint(cache: Path, output: Path) -> None:
    sealed = cache.resolve()
    target = output.resolve(strict=False)
    if sealed == target or sealed in target.parents or target in sealed.parents:
        raise ValueError("shared cache and pilot output must be disjoint")


def _load_parent(args, dataset, *, jax, np, BC, K, P, N, spec, L):
    state, contract, metadata = K.load(
        args.parent_checkpoint,
        expected_sha256=args.parent_checkpoint_sha256,
        expected_contract_sha256=args.parent_contract_sha256,
    )
    parent, parent_config = P.parent_identity_from_checkpoint(
        state,
        contract,
        checkpoint_sha256=args.parent_checkpoint_sha256,
    )
    if parent.run_contract_sha256 != args.parent_contract_sha256:
        raise P.PilotContractError("parent run-contract identity differs")
    current_base_source = BASE.source_identity(ROOT)
    if contract.get("source") != current_base_source:
        raise P.PilotContractError("parent source ledger is not current")
    if contract.get("data") != dataset.attestation:
        raise P.PilotContractError("pilot data differs from parent data")
    summary = BASE.validate_state(
        state,
        parent_config,
        spec,
        jax=jax,
        np=np,
        BC=BC,
        N=N,
        L=L,
    )
    if metadata.get("step") != summary["step"]:
        raise P.PilotContractError("parent checkpoint metadata step differs")
    return state, parent_config, parent, summary


def _current_plan(dataset, config, epoch: int):
    return dataset.make_epoch_plan(
        epoch,
        samples=config.objective.plan_samples,
        seed=config.objective.seed,
        build_fraction=config.objective.build_fraction,
        augment_d4=config.objective.augment_d4,
    )


def build_dry_run_record(
    *,
    config,
    architecture: Mapping[str, Any],
    parent,
    parent_summary: Mapping[str, int],
    transplant_ledger: Mapping[str, int],
    data_sha256: str,
    source_sha256: str,
    plan,
    shared_cache: Mapping[str, Any] | None,
    device: Mapping[str, Any],
    steps: int,
) -> dict[str, Any]:
    """Return the write-free preflight record used by CLI and tests."""

    return {
        "format": HEALTH_FORMAT,
        "version": HEALTH_VERSION,
        "event": "dry_run",
        "writes_performed": False,
        "child_allocated": False,
        "contract_created": False,
        "architecture": architecture["architecture"],
        "architecture_semantic_sha256": architecture["semantic_sha256"],
        "architecture_config_sha256": architecture["config_sha256"],
        "parameter_count": architecture["parameter_count"],
        "mac_count": architecture["mac_count"],
        "config_sha256": config.sha256,
        "parent": parent.to_dict(),
        "parent_state": dict(parent_summary),
        "transplant_ledger": dict(transplant_ledger),
        "initialization": (
            "full-parameter-copy-reset-not-resume"
            if config.architecture == "patch49-reset"
            else "partial-initialization-not-resume"
        ),
        "optimizer": "fresh-zero-adam",
        "child_clocks": "reset-to-zero",
        "microbatch_size": 1,
        "gradient_accumulation_steps": (
            config.gradient_accumulation_steps
        ),
        "effective_batch_size": config.gradient_accumulation_steps,
        "learning_rate": config.learning_rate,
        "active_depth": 3,
        "plan_samples": len(plan),
        "build_auxiliary": {
            "build_decision_coefficient": (
                config.objective.build_decision_coefficient
            ),
            "build_positive_weight": config.objective.build_positive_weight,
            "paired_supervision": config.objective.paired_supervision,
            "static_paired_d4_coefficient": (
                config.objective.paired_d4_coefficient
            ),
            "dynamic_d4_schedule_separate": True,
        },
        "epoch_plan_sha256": plan.sha256,
        "data_sha256": data_sha256,
        "source_sha256": source_sha256,
        "shared_cache": None if shared_cache is None else dict(shared_cache),
        "planned_optimizer_updates": steps,
        "planned_examples": steps * config.gradient_accumulation_steps,
        "device": dict(device),
    }


def _emit(value: Mapping[str, Any]) -> None:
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


def _health_base(contract: Mapping[str, Any]) -> dict[str, Any]:
    pilot = contract["pilot"]
    return {
        "format": HEALTH_FORMAT,
        "version": HEALTH_VERSION,
        "contract_sha256": contract["contract_sha256"],
        "architecture": pilot["architecture"],
        "architecture_semantic_sha256": contract["model"][
            "semantic_sha256"
        ],
        "parent_checkpoint_sha256": pilot["immutable_v2_parent"][
            "checkpoint_sha256"
        ],
        "parameter_count": contract["model"]["parameter_count"],
        "active_depth": pilot["active_depth"],
    }


def _revalidate_dependencies(args, contract, source, *, F, K, P, R) -> None:
    _guard_disjoint(
        args.parent_checkpoint, args.parent_run_dir, args.out_dir
    )
    if K.file_sha256(args.parent_checkpoint) != args.parent_checkpoint_sha256:
        raise P.PilotContractError("immutable parent checkpoint changed")
    if R.file_sha256(args.split_manifest) != args.split_manifest_sha256:
        raise P.PilotContractError("split manifest changed")
    if source_identity(ROOT) != source or contract["source"] != source:
        raise P.PilotContractError("pilot source ledger changed")
    shared = contract["pilot"]["shared_cache"]
    if shared is not None:
        F.revalidate_shared_materialization_manifest(
            shared["materialization"]
        )


def _metadata(summary, plan, config, parent, shared_cache, P):
    return P.checkpoint_metadata(
        summary,
        epoch_plan_sha256=plan.sha256,
        architecture_semantic_sha256=(
            config.architecture_semantic_sha256
        ),
        parent_checkpoint_sha256=parent.checkpoint_sha256,
        shared_cache=shared_cache,
    )


def _validate_shared_cache_window(summary, config, steps: int, P) -> None:
    """Reject any invocation that reaches or crosses the sealed epoch boundary."""

    consumed = steps * config.gradient_accumulation_steps
    if (
        summary["sampler_epoch"] != 0
        or summary["sampler_cursor"] + consumed
        >= config.objective.plan_samples
    ):
        raise P.PilotContractError(
            "one shared cache cannot cross or end on an epoch boundary"
        )


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _validate_args(parser, args)
    BASE._configure_platform(args.platform)
    (
        jax,
        np,
        BC,
        F,
        K,
        P,
        N,
        R,
        base_spec,
        L,
    ) = _runtime_modules()

    _guard_disjoint(
        args.parent_checkpoint, args.parent_run_dir, args.out_dir
    )
    if args.shared_materialization_cache is not None:
        _guard_cache_disjoint(
            args.shared_materialization_cache, args.out_dir
        )
        _guard_disjoint(
            args.parent_checkpoint,
            args.parent_run_dir,
            args.shared_materialization_cache,
        )
    dataset = R.AuthenticatedDataset(
        args.split_manifest,
        expected_sha256=args.split_manifest_sha256,
        split="train",
    )
    parent_state, parent_config, parent, parent_summary = _load_parent(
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
        args.architecture,
        expected_semantic_sha256=args.architecture_semantic_sha256,
        config_path=args.architecture_config,
    )
    config = P.make_pilot_config(
        parent_config,
        architecture,
        initialization_seed=args.initialization_seed,
        d4_coefficient_start=args.d4_coefficient_start,
        d4_coefficient_end=args.d4_coefficient_end,
        d4_ramp_updates=args.d4_ramp_updates,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        build_decision_coefficient=args.build_decision_coefficient,
        build_positive_weight=args.build_positive_weight,
        region_load_balance_coefficient=(
            args.region_load_balance_coefficient
        ),
        region_assignment_entropy_penalty_coefficient=(
            args.region_assignment_entropy_penalty_coefficient
        ),
        region_pairwise_cosine_coefficient=(
            args.region_pairwise_cosine_coefficient
        ),
    )
    plan = _current_plan(dataset, config, 0)
    device = BASE._device_report(jax, args.platform)
    runtime_requirements = {
        "device_count": int(args.require_device_count),
        "device_kind": args.require_device_kind,
        "minimum_device_memory_bytes": int(
            args.require_device_memory_bytes
        ),
        "materialization_cache": {
            "mode": (
                "shared-read-only"
                if args.shared_materialization_cache is not None
                else "direct-authenticated"
            ),
            "shard_size": int(args.materialization_shard_size),
        },
    }
    BASE._enforce_runtime_requirements(device, runtime_requirements)
    runtime_identity = BASE._runtime_identity(jax, np, device)
    source = source_identity(ROOT)
    materialized = None
    shared_cache = None
    if args.shared_materialization_cache is not None:
        materialized, opened_identity = F.open_shared_materialization_cache(
            args.shared_materialization_cache,
            dataset,
            plan,
            materializer_source_sha256=parent.source_sha256,
            shard_size=args.materialization_shard_size,
        )
        shared_cache = P.shared_cache_identity(
            opened_identity,
            plan_sha256=plan.sha256,
            data_attestation=dataset.attestation,
            source_sha256=parent.source_sha256,
        )
        if (
            not args.resume_latest
            and args.steps * config.gradient_accumulation_steps
            >= config.objective.plan_samples
        ):
            raise P.PilotContractError(
                "one shared cache cannot cross or end on an epoch boundary"
            )
    transplant_ledger = P.partial_initialization_ledger_from_v2(
        parent_state.params, args.architecture
    )
    if args.dry_run:
        BASE.guard_fresh_output(args.out_dir)
        record = build_dry_run_record(
            config=config,
            architecture=architecture,
            parent=parent,
            parent_summary=parent_summary,
            transplant_ledger=transplant_ledger,
            data_sha256=P.identity_sha256(dataset.attestation),
            source_sha256=source["source_sha256"],
            plan=plan,
            shared_cache=shared_cache,
            device=device,
            steps=args.steps,
        )
        if K.file_sha256(args.parent_checkpoint) != parent.checkpoint_sha256:
            raise P.PilotContractError("immutable parent changed during dry run")
        _emit(record)
        return 0

    initial_state, initialization_lineage = P.initialize_child_from_v2(
        parent_state.params, config, parent
    )
    if {
        key: initialization_lineage[key] for key in transplant_ledger
    } != transplant_ledger:
        raise P.PilotContractError("transplant execution differs from ledger")
    runtime = {
        "requested_platform": args.platform,
        "compute_dtype": "bfloat16",
        "master_dtype": "float32",
        "identity": BASE._jsonable(runtime_identity),
        "requirements": BASE._jsonable(runtime_requirements),
    }
    contract = P.build_run_contract(
        config=config,
        architecture=architecture,
        parent=parent,
        data_attestation=dataset.attestation,
        epoch_plan={"epoch": 0, "samples": len(plan), "sha256": plan.sha256},
        shared_cache=shared_cache,
        source=source,
        runtime=runtime,
        initialization_lineage=initialization_lineage,
    )
    _revalidate_dependencies(
        args, contract, source, F=F, K=K, P=P, R=R
    )
    del parent_state
    gc.collect()

    if args.resume_latest:
        BASE._guard_resume_output(args.out_dir)
        contract_path = args.out_dir / "contract.json"
        expected_contract = K.canonical_json(contract) + b"\n"
        if (
            contract_path.is_symlink()
            or not contract_path.is_file()
            or contract_path.read_bytes() != expected_contract
        ):
            raise P.PilotContractError("resume pilot contract differs")
        state, loaded_contract, metadata, rolling = (
            P.load_generation_checkpoint(
                args.out_dir / "checkpoints",
                expected_contract_sha256=contract["contract_sha256"],
            )
        )
        if loaded_contract != contract:
            raise P.PilotContractError("loaded pilot contract differs")
        summary = P.validate_child_state(
            state, config, metadata=metadata
        )
        plan = _current_plan(dataset, config, summary["sampler_epoch"])
        if metadata.get("epoch_plan_sha256") != plan.sha256:
            raise P.PilotContractError("resume epoch-plan identity differs")
        expected_metadata = _metadata(
            summary, plan, config, parent, shared_cache, P
        )
        if any(
            metadata.get(name) != value
            for name, value in expected_metadata.items()
        ):
            raise P.PilotContractError("resume checkpoint identity differs")
        del initial_state
        resumed = True
    else:
        BASE.guard_fresh_output(args.out_dir)
        args.out_dir.mkdir(parents=True, exist_ok=False)
        K.write_json_atomic(args.out_dir / "contract.json", contract)
        state = initial_state
        summary = P.validate_child_state(state, config)
        rolling = P.save_generation_checkpoint(
            args.out_dir / "checkpoints",
            state,
            contract,
            generation=0,
            metadata=_metadata(
                summary, plan, config, parent, shared_cache, P
            ),
        )
        resumed = False
    if shared_cache is not None:
        _validate_shared_cache_window(summary, config, args.steps, P)

    health_path = args.out_dir / "health.jsonl"
    BASE._verify_existing_health(health_path)
    health_base = _health_base(contract)
    BASE._append_jsonl(
        health_path,
        {
            **health_base,
            "event": "resume" if resumed else "start",
            **summary,
            "save_generation": rolling.generation,
            "checkpoint_sha256": rolling.sha256,
            "shared_cache": shared_cache,
            "device": device,
            "smoke": bool(args.smoke),
            "time_unix": time.time(),
        },
        K,
    )
    _emit({**health_base, "event": "ready", **summary})

    def compiled_update(current_state, batch, d4_coefficient):
        next_state, diagnostics = P.train_step(
            current_state,
            batch,
            config,
            paired_d4_coefficient=d4_coefficient,
        )
        return P.advance_sampler(next_state, config), diagnostics

    update = jax.jit(compiled_update)
    final_rolling = rolling
    last_saved_step = rolling.step
    cached_epoch = summary["sampler_epoch"]
    for local_step in range(args.steps):
        loop_started = time.perf_counter()
        epoch = int(np.asarray(jax.device_get(state.sampler_epoch)))
        cursor = int(np.asarray(jax.device_get(state.sampler_cursor)))
        if epoch != cached_epoch:
            if materialized is not None:
                raise P.PilotContractError("shared cache epoch changed")
            plan = _current_plan(dataset, config, epoch)
            cached_epoch = epoch
        batch_started = time.perf_counter()
        batch = (
            dataset.batch_from_plan(
                plan, cursor, config.gradient_accumulation_steps
            )
            if materialized is None
            else materialized.batch(
                cursor, config.gradient_accumulation_steps
            )
        )
        batch_seconds = time.perf_counter() - batch_started
        d4_coefficient = P.dynamic_d4_coefficient(config, state.step)
        update_started = time.perf_counter()
        state, diagnostics = update(state, batch, d4_coefficient)
        jax.block_until_ready((state, diagnostics))
        update_seconds = time.perf_counter() - update_started
        metrics = P.diagnostics_metrics(diagnostics, config)
        if metrics["base_illegal_count"] or metrics["paired_illegal_count"]:
            raise RuntimeError("an illegal authenticated label reached pilot BC")
        summary = P.validate_child_state(state, config)
        step = summary["step"]
        next_plan = (
            plan
            if summary["sampler_epoch"] == epoch
            else _current_plan(dataset, config, summary["sampler_epoch"])
        )
        due = step % args.checkpoint_every == 0
        final_step = local_step + 1 == args.steps
        checkpoint_seconds = 0.0
        if due or final_step:
            _revalidate_dependencies(
                args, contract, source, F=F, K=K, P=P, R=R
            )
            checkpoint_started = time.perf_counter()
            final_rolling = P.save_generation_checkpoint(
                args.out_dir / "checkpoints",
                state,
                contract,
                generation=final_rolling.generation + 1,
                metadata=_metadata(
                    summary, next_plan, config, parent, shared_cache, P
                ),
            )
            checkpoint_seconds = time.perf_counter() - checkpoint_started
            last_saved_step = step
        log_due = step % args.log_every == 0 or due or final_step
        if log_due:
            snapshot = {}
            if step % args.health_snapshot_every == 0 or final_step:
                snapshot = P.accumulated_architecture_health_snapshot(
                    state.params, batch.inputs, config
                )
            step_seconds = time.perf_counter() - loop_started
            record = {
                **health_base,
                "event": "step",
                **summary,
                "consumed_sampler_epoch": epoch,
                "consumed_sampler_cursor": cursor,
                "consumed_example_count": (
                    config.gradient_accumulation_steps
                ),
                "consumed_sampler_end_cursor": (
                    cursor + config.gradient_accumulation_steps
                ),
                "local_step": local_step,
                **metrics,
                **snapshot,
                "batch_seconds": batch_seconds,
                "update_seconds": update_seconds,
                "checkpoint_seconds": checkpoint_seconds,
                "step_seconds": step_seconds,
                "save_generation": (
                    final_rolling.generation
                    if last_saved_step == step
                    else None
                ),
                "checkpoint_sha256": (
                    final_rolling.sha256 if last_saved_step == step else None
                ),
                "time_unix": time.time(),
            }
            BASE._append_jsonl(health_path, record, K)
            _emit(record)
        plan = next_plan

    final_summary = P.validate_child_state(state, config)
    if last_saved_step != final_summary["step"]:
        raise AssertionError("final exact-resume checkpoint was not committed")
    _revalidate_dependencies(args, contract, source, F=F, K=K, P=P, R=R)
    if args.shared_materialization_cache is not None:
        sealed_plan = _current_plan(dataset, config, 0)
        _, observed_identity = F.open_shared_materialization_cache(
            args.shared_materialization_cache,
            dataset,
            sealed_plan,
            materializer_source_sha256=parent.source_sha256,
            shard_size=args.materialization_shard_size,
        )
        observed_shared = P.shared_cache_identity(
            observed_identity,
            plan_sha256=sealed_plan.sha256,
            data_attestation=dataset.attestation,
            source_sha256=parent.source_sha256,
        )
        if observed_shared != shared_cache:
            raise P.PilotContractError("shared cache identity changed")
    final = {
        **health_base,
        "event": "complete",
        **final_summary,
        "save_generation": final_rolling.generation,
        "checkpoint": {
            "path": final_rolling.path.name,
            "sha256": final_rolling.sha256,
            "slot": final_rolling.slot,
        },
        "smoke": bool(args.smoke),
        "time_unix": time.time(),
    }
    BASE._append_jsonl(health_path, final, K)
    _emit(final)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
