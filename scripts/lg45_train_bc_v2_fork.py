#!/usr/bin/env python3
"""Train one arm of a matched, immutable-parent LG-45 BC-v2 fork.

Invoke this runner once for ``control`` and once for ``treatment`` with the
same pair ID and parent identities.  Both arms execute two supervised views;
only the treatment's explicit D4-consistency coefficient differs (0 vs 0.1).
The parent checkpoint is read-only and can never be used as a resume target.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Sequence


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import lg45_train_bc as BASE


SOURCE_FORMAT = "generals-bots.lg45-bc-v2-fork-source"
SOURCE_VERSION = 1
HEALTH_FORMAT = "generals-bots.lg45-bc-v2-fork-health"
HEALTH_VERSION = 1
FORK_FORMAT = "generals-bots.lg45-bc-v2-fork"
FORK_VERSION = 1
FORK_SOURCE_FILES = (
    "training/lg45/bc_v2.py",
    "training/lg45/bc_v2_fork.py",
    "scripts/lg45_train_bc_v2_fork.py",
    "scripts/lg45_prepare_bc_v2_cache.py",
)


def _runtime_modules():
    import jax
    import jax.numpy as jnp
    import numpy as np

    from training import symmetry as S
    from training.lg45 import bc as BC
    from training.lg45 import bc_v2 as V2
    from training.lg45 import bc_v2_fork as F
    from training.lg45 import checkpoint as K
    from training.lg45 import materialized as Z
    from training.lg45 import network as N
    from training.lg45 import replay as R
    from training.lg45.spec import DEFAULT_SPEC
    from training.run4 import learner as L

    return jax, jnp, np, S, BC, V2, F, K, Z, N, R, DEFAULT_SPEC, L


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair-id", required=True)
    parser.add_argument("--arm", choices=("control", "treatment"), required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--parent-run-dir",
        type=Path,
        required=True,
        help="immutable parent run root containing the checkpoint",
    )
    parser.add_argument("--parent-checkpoint", type=Path, required=True)
    parser.add_argument("--parent-checkpoint-sha256", required=True)
    parser.add_argument("--parent-contract-sha256", required=True)
    parser.add_argument("--parent-config-sha256", required=True)
    parser.add_argument("--parent-source-sha256", required=True)
    parser.add_argument(
        "--split-manifest", type=Path, default=BASE.DEFAULT_SPLIT_MANIFEST
    )
    parser.add_argument(
        "--split-manifest-sha256",
        default=BASE.DEFAULT_SPLIT_MANIFEST_SHA256,
    )
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument(
        "--batch-size",
        type=int,
        choices=(1, 2),
        default=1,
        help="unique positions/update; each executes two actor views",
    )
    parser.add_argument(
        "--plan-samples",
        type=int,
        default=None,
        help="defaults to the parent plan length",
    )
    parser.add_argument("--checkpoint-every", type=int, default=50)
    parser.add_argument("--checkpoint-every-seconds", type=float, default=None)
    parser.add_argument("--log-every", type=int, default=1)
    parser.add_argument("--platform", choices=("gpu", "cpu"), default="gpu")
    parser.add_argument("--require-device-count", type=int, default=1)
    parser.add_argument("--require-device-kind")
    parser.add_argument("--require-device-memory-bytes", type=int, default=0)
    parser.add_argument("--no-materialization-cache", action="store_true")
    parser.add_argument(
        "--shared-materialization-cache",
        type=Path,
        help="existing authenticated cache opened read-only by both arms",
    )
    parser.add_argument("--materialization-shard-size", type=int, default=256)
    parser.add_argument("--resume-latest", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    return parser


def _validate_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if args.steps <= 0:
        parser.error("--steps must be positive")
    if args.plan_samples is not None and args.plan_samples <= 0:
        parser.error("--plan-samples must be positive")
    if args.checkpoint_every <= 0 or args.log_every <= 0:
        parser.error("checkpoint/log cadence must be positive")
    if args.checkpoint_every_seconds is not None and (
        not math.isfinite(args.checkpoint_every_seconds)
        or args.checkpoint_every_seconds <= 0.0
    ):
        parser.error("wall checkpoint cadence must be finite and positive")
    if args.require_device_count <= 0:
        parser.error("--require-device-count must be positive")
    if args.require_device_kind == "":
        parser.error("--require-device-kind must not be empty")
    if args.require_device_memory_bytes < 0:
        parser.error("--require-device-memory-bytes must be nonnegative")
    if args.materialization_shard_size <= 0:
        parser.error("--materialization-shard-size must be positive")
    if args.no_materialization_cache and args.shared_materialization_cache:
        parser.error(
            "--no-materialization-cache and --shared-materialization-cache "
            "are mutually exclusive"
        )
    if args.smoke and args.steps != 1:
        parser.error("--smoke requires --steps=1")
    if args.smoke and args.dry_run:
        parser.error("--smoke and --dry-run are mutually exclusive")
    if args.resume_latest and args.dry_run:
        parser.error("--resume-latest and --dry-run are mutually exclusive")


def source_identity(root: Path = ROOT) -> dict[str, Any]:
    files = {}
    for relative in FORK_SOURCE_FILES:
        path = root / relative
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"fork source dependency is unsafe: {relative}")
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


def _parent_expected_model(parent_config, spec) -> dict[str, Any]:
    return {
        "name": "lg-45",
        "spec": BASE._jsonable(asdict(spec)),
        "parameter_count": spec.parameter_count(),
        "mac_per_reply": spec.mac_count(),
        "full_blocks": spec.global_blocks,
        "active_depth": parent_config.active_depth,
        "checkpoint_topology": "one-full-tree",
    }


def _load_parent(
    args,
    dataset,
    *,
    jax,
    np,
    BC,
    F,
    K,
    N,
    L,
    spec,
):
    state, contract, metadata = K.load(
        args.parent_checkpoint,
        expected_sha256=args.parent_checkpoint_sha256,
        expected_contract_sha256=args.parent_contract_sha256,
    )
    expected_fields = {
        "format",
        "version",
        "config",
        "config_sha256",
        "data",
        "source",
        "model",
        "runtime",
        "contract_sha256",
    }
    if set(contract) != expected_fields:
        raise F.ForkContractError("parent is not a frozen bootstrap contract")
    parent_config = BC.BCConfig.from_dict(contract["config"])
    if (
        contract["contract_sha256"] != args.parent_contract_sha256
        or contract["config_sha256"] != parent_config.sha256
        or parent_config.sha256 != args.parent_config_sha256
    ):
        raise F.ForkContractError("parent run/config identity mismatch")
    current_base_source = BASE.source_identity(ROOT)
    if (
        contract["source"] != current_base_source
        or contract["source"].get("source_sha256")
        != args.parent_source_sha256
    ):
        raise F.ForkContractError("parent source ledger is not current")
    if contract["data"] != dataset.attestation:
        raise F.ForkContractError("fork data differs from parent training data")
    if contract["model"] != _parent_expected_model(parent_config, spec):
        raise F.ForkContractError("parent LG-45 model contract mismatch")
    if (
        contract["runtime"].get("compute_dtype") != "bfloat16"
        or contract["runtime"].get("master_dtype") != "float32"
    ):
        raise F.ForkContractError("parent precision contract mismatch")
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
        raise F.ForkContractError("parent checkpoint metadata step mismatch")
    optimizer_step = int(np.asarray(jax.device_get(state.optimizer.count)))
    parent = F.ParentIdentity(
        checkpoint_sha256=args.parent_checkpoint_sha256,
        run_contract_sha256=args.parent_contract_sha256,
        config_sha256=args.parent_config_sha256,
        source_sha256=args.parent_source_sha256,
        data_sha256=F.identity_sha256(contract["data"]),
        step=summary["step"],
        examples_seen=summary["examples_seen"],
        sampler_epoch=summary["sampler_epoch"],
        sampler_cursor=summary["sampler_cursor"],
        optimizer_step=optimizer_step,
        batch_size=parent_config.batch_size,
        plan_samples=parent_config.plan_samples,
    )
    return state, parent_config, parent, contract


def build_run_contract(
    *,
    arm: str,
    pair_id: str,
    config,
    parent,
    dataset,
    source,
    platform: str,
    runtime_identity: dict[str, Any],
    runtime_requirements: dict[str, Any],
    parent_run_dir: Path,
    materialization: dict[str, Any],
    spec,
    F,
    K,
) -> dict[str, Any]:
    data_sha256 = F.identity_sha256(dataset.attestation)
    pair = F.bind_pair_identity(
        pair_id=pair_id,
        parent=parent,
        config=config,
        data_sha256=data_sha256,
        source_sha256=source["source_sha256"],
        materialization=materialization,
    )
    value = {
        "format": K.RUN_CONTRACT_FORMAT,
        "version": K.RUN_CONTRACT_VERSION,
        "config": config.to_dict(),
        "config_sha256": config.sha256,
        "data": dataset.attestation,
        "data_sha256": data_sha256,
        "source": source,
        "model": {
            "name": "lg-45",
            "spec": BASE._jsonable(asdict(spec)),
            "parameter_count": spec.parameter_count(),
            "mac_per_reply": spec.mac_count(),
            "full_blocks": spec.global_blocks,
            "active_depth": config.active_depth,
            "checkpoint_topology": "one-full-tree",
        },
        "runtime": {
            "requested_platform": platform,
            "compute_dtype": "bfloat16",
            "master_dtype": "float32",
            "identity": BASE._jsonable(runtime_identity),
            "requirements": BASE._jsonable(runtime_requirements),
        },
        "fork": {
            "format": FORK_FORMAT,
            "version": FORK_VERSION,
            "arm": arm,
            "paired_d4_coefficient": config.paired_d4_coefficient,
            "pair": pair,
            "parent": parent.to_dict(),
            "immutable_parent_run": os.fspath(parent_run_dir.resolve()),
            "materialization": materialization,
            "lineage_examples": (
                "parent_examples_seen + "
                "(step - parent_step) * fork_batch_size"
            ),
            "sampler_clock": "sampler_epoch * plan_samples + sampler_cursor",
            "parent_mutation_allowed": False,
        },
    }
    return K.bind_run_contract(value)


def _guard_parent_disjoint(
    parent_checkpoint: Path, parent_run_dir: Path, out_dir: Path
) -> None:
    if parent_run_dir.is_symlink() or not parent_run_dir.is_dir():
        raise ValueError("declared parent run must be an existing non-symlink directory")
    parent = parent_checkpoint.resolve()
    parent_run = parent_run_dir.resolve()
    output = out_dir.resolve(strict=False)
    if parent_run not in parent.parents:
        raise ValueError("parent checkpoint is outside the declared parent run")
    relative = parent.relative_to(parent_run)
    if len(relative.parts) < 2 or relative.parts[0] != "checkpoints":
        raise ValueError("parent checkpoint is outside the parent checkpoints tree")
    if (
        parent == output
        or output in parent.parents
        or parent in output.parents
        or output == parent_run
        or parent_run in output.parents
        or output in parent_run.parents
    ):
        raise ValueError("fork output and immutable parent paths must be disjoint")


def _guard_shared_cache_disjoint(cache_path: Path, out_dir: Path) -> None:
    cache = cache_path.resolve()
    output = out_dir.resolve(strict=False)
    if cache == output or cache in output.parents or output in cache.parents:
        raise ValueError("shared cache and fork output paths must be disjoint")


def _revalidate_dependencies(args, contract, source, *, F, K, R) -> None:
    _guard_parent_disjoint(
        args.parent_checkpoint, args.parent_run_dir, args.out_dir
    )
    if args.shared_materialization_cache is not None:
        _guard_parent_disjoint(
            args.parent_checkpoint,
            args.parent_run_dir,
            args.shared_materialization_cache,
        )
        _guard_shared_cache_disjoint(
            args.shared_materialization_cache, args.out_dir
        )
    if K.file_sha256(args.parent_checkpoint) != args.parent_checkpoint_sha256:
        raise ValueError("immutable parent checkpoint changed during fork run")
    if R.file_sha256(args.split_manifest) != args.split_manifest_sha256:
        raise ValueError("fork split manifest changed during fork run")
    if source_identity(ROOT) != source or contract["source"] != source:
        raise ValueError("fork source ledger changed during fork run")
    materialization = contract["fork"]["materialization"]
    if materialization.get("mode") == "shared-read-only":
        F.revalidate_shared_materialization_manifest(materialization)


def _current_plan(dataset, config, epoch: int):
    return dataset.make_epoch_plan(
        epoch,
        samples=config.plan_samples,
        seed=config.seed,
        build_fraction=config.build_fraction,
        augment_d4=config.augment_d4,
    )


def _plan_metadata(summary, plan, contract) -> dict[str, Any]:
    return {
        "sampler_epoch": summary["sampler_epoch"],
        "sampler_cursor": summary["sampler_cursor"],
        "epoch_plan_sha256": plan.sha256,
        "pair_sha256": contract["fork"]["pair"]["pair_sha256"],
        "parent_checkpoint_sha256": contract["fork"]["parent"][
            "checkpoint_sha256"
        ],
    }


def _save_checkpoint(
    out_dir,
    state,
    contract,
    summary,
    plan,
    generation,
    args,
    source,
    *,
    F,
    K,
    R,
):
    _revalidate_dependencies(args, contract, source, F=F, K=K, R=R)
    return F.save_generation_checkpoint(
        out_dir / "checkpoints",
        state,
        contract,
        step=summary["step"],
        generation=generation,
        metadata=_plan_metadata(summary, plan, contract),
    )


def _health_base(contract) -> dict[str, Any]:
    return {
        "format": HEALTH_FORMAT,
        "version": HEALTH_VERSION,
        "contract_sha256": contract["contract_sha256"],
        "pair_sha256": contract["fork"]["pair"]["pair_sha256"],
        "arm": contract["fork"]["arm"],
        "paired_d4_coefficient": contract["fork"][
            "paired_d4_coefficient"
        ],
        "parent_checkpoint_sha256": contract["fork"]["parent"][
            "checkpoint_sha256"
        ],
        "full_parameter_count": contract["model"]["parameter_count"],
        "active_depth": contract["model"]["active_depth"],
    }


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


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _validate_args(parser, args)
    BASE._configure_platform(args.platform)
    jax, jnp, np, S, BC, V2, F, K, Z, N, R, spec, L = _runtime_modules()

    _guard_parent_disjoint(
        args.parent_checkpoint, args.parent_run_dir, args.out_dir
    )
    dataset = R.AuthenticatedDataset(
        args.split_manifest,
        expected_sha256=args.split_manifest_sha256,
        split="train",
    )
    parent_state, parent_config, parent, _ = _load_parent(
        args,
        dataset,
        jax=jax,
        np=np,
        BC=BC,
        F=F,
        K=K,
        N=N,
        L=L,
        spec=spec,
    )
    config = F.matched_config(
        parent_config,
        arm=args.arm,
        batch_size=args.batch_size,
        plan_samples=args.plan_samples,
    )
    inherited = F.rebase_parent_state(parent_state, parent_config, config)
    for name in ("params", "optimizer", "step", "examples_seen", "rng_key"):
        if getattr(inherited, name) is not getattr(parent_state, name):
            raise F.ForkContractError(f"fork unexpectedly changed inherited {name}")
    initial_summary = F.validate_fork_state(
        inherited, config, parent, spec=spec
    )
    initial_plan = _current_plan(
        dataset, config, initial_summary["sampler_epoch"]
    )
    device = BASE._device_report(jax, args.platform)
    runtime_requirements = BASE._runtime_requirements(args)
    BASE._enforce_runtime_requirements(device, runtime_requirements)
    runtime_identity = BASE._runtime_identity(jax, np, device)
    source = source_identity(ROOT)
    if args.shared_materialization_cache is not None:
        _, materialization = F.open_shared_materialization_cache(
            args.shared_materialization_cache,
            dataset,
            initial_plan,
            materializer_source_sha256=parent.source_sha256,
            shard_size=args.materialization_shard_size,
        )
    elif args.no_materialization_cache:
        materialization = {
            "mode": "direct-chronological",
            "epoch": int(initial_plan.epoch),
            "plan_sha256": initial_plan.sha256,
            "samples": len(initial_plan),
            "materializer_source_sha256": parent.source_sha256,
        }
    else:
        expected_private = Z.cache_contract(
            dataset,
            initial_plan,
            source_sha256=source["source_sha256"],
            shard_size=args.materialization_shard_size,
        )
        materialization = {
            "mode": "private-write",
            "epoch": int(initial_plan.epoch),
            "plan_sha256": initial_plan.sha256,
            "samples": len(initial_plan),
            "contract_sha256": expected_private["contract_sha256"],
            "materializer_source_sha256": source["source_sha256"],
        }
    contract = build_run_contract(
        arm=args.arm,
        pair_id=args.pair_id,
        config=config,
        parent=parent,
        dataset=dataset,
        source=source,
        platform=args.platform,
        runtime_identity=runtime_identity,
        runtime_requirements=runtime_requirements,
        parent_run_dir=args.parent_run_dir,
        materialization=materialization,
        spec=spec,
        F=F,
        K=K,
    )
    if args.resume_latest:
        BASE._guard_resume_output(args.out_dir)
    else:
        BASE.guard_fresh_output(args.out_dir)

    dry = {
        **_health_base(contract),
        "event": "dry_run" if args.dry_run else "validated",
        "config_sha256": config.sha256,
        "source_sha256": source["source_sha256"],
        "data_sha256": contract["data_sha256"],
        "device": device,
        "runtime": contract["runtime"],
        "planned_steps": args.steps,
        "batch_size": config.batch_size,
        "effective_actor_views_per_update": 2 * config.batch_size,
        "plan_samples": config.plan_samples,
        "initial_state": initial_summary,
        "initial_epoch_plan_sha256": initial_plan.sha256,
        "materialization": materialization,
        "sampler_rebased": config.plan_samples != parent_config.plan_samples,
    }
    if args.dry_run:
        _revalidate_dependencies(args, contract, source, F=F, K=K, R=R)
        _emit(dry)
        return 0

    if args.resume_latest:
        expected = K.canonical_json(contract) + b"\n"
        contract_path = args.out_dir / "contract.json"
        if (
            contract_path.is_symlink()
            or not contract_path.is_file()
            or contract_path.read_bytes() != expected
        ):
            raise F.ForkContractError("resume fork contract differs")
        state, loaded_contract, metadata, rolling = (
            F.load_generation_checkpoint(
                args.out_dir / "checkpoints",
                expected_contract_sha256=contract["contract_sha256"],
            )
        )
        if loaded_contract != contract:
            raise F.ForkContractError("loaded fork contract differs")
        summary = F.validate_fork_state(
            state, config, parent, spec=spec, metadata=metadata
        )
        plan = _current_plan(dataset, config, summary["sampler_epoch"])
        if metadata.get("epoch_plan_sha256") != plan.sha256:
            raise F.ForkContractError("resume epoch-plan identity differs")
        was_resumed = True
        del inherited
        del parent_state
        gc.collect()
    else:
        state = inherited
        summary = initial_summary
        plan = initial_plan
        BASE.guard_fresh_output(args.out_dir)
        args.out_dir.mkdir(parents=True, exist_ok=False)
        K.write_json_atomic(args.out_dir / "contract.json", contract)
        rolling = _save_checkpoint(
            args.out_dir,
            state,
            contract,
            summary,
            plan,
            0,
            args,
            source,
            F=F,
            K=K,
            R=R,
        )
        was_resumed = False

    health_path = args.out_dir / "health.jsonl"
    BASE._verify_existing_health(health_path)
    base = _health_base(contract)
    BASE._append_jsonl(
        health_path,
        {
            **base,
            "event": "resume" if was_resumed else "start",
            **summary,
            **BASE._plan_health(plan, R.PHASE_BOUNDS),
            "save_generation": rolling.generation,
            "checkpoint": {
                "path": rolling.path.name,
                "sha256": rolling.sha256,
                "slot": rolling.slot,
            },
            "device": device,
            "smoke": bool(args.smoke),
            "time_unix": time.time(),
        },
        K,
    )
    _emit(
        {
            **base,
            "event": "ready",
            **summary,
            **BASE._plan_health(plan, R.PHASE_BOUNDS),
            "save_generation": rolling.generation,
            "resumed": was_resumed,
        }
    )

    materialized_epoch = None

    def prepare_materialized_epoch(current_plan):
        shared = args.shared_materialization_cache is not None
        cache_path = (
            args.shared_materialization_cache
            if shared
            else args.out_dir
            / "materialized"
            / f"epoch-{int(current_plan.epoch):08d}"
        )
        cache_label = (
            os.fspath(cache_path.resolve())
            if shared
            else os.fspath(cache_path.relative_to(args.out_dir))
        )
        reused = shared or cache_path.exists()
        started = time.perf_counter()
        BASE._append_jsonl(
            health_path,
            {
                **base,
                "event": "materialization_start",
                **BASE._plan_health(current_plan, R.PHASE_BOUNDS),
                "cache_path": cache_label,
                "read_only": shared,
                "reused": reused,
                "time_unix": time.time(),
            },
            K,
        )
        if shared:
            cache, observed = F.open_shared_materialization_cache(
                cache_path,
                dataset,
                current_plan,
                materializer_source_sha256=parent.source_sha256,
                shard_size=args.materialization_shard_size,
            )
            if observed != contract["fork"]["materialization"]:
                raise F.ForkContractError("shared cache identity changed")
        else:
            cache = Z.build_epoch_cache(
                cache_path,
                dataset,
                current_plan,
                source_sha256=source["source_sha256"],
                shard_size=args.materialization_shard_size,
            )
        elapsed = time.perf_counter() - started
        BASE._append_jsonl(
            health_path,
            {
                **base,
                "event": "materialization_ready",
                **BASE._plan_health(current_plan, R.PHASE_BOUNDS),
                "cache_path": cache_label,
                "read_only": shared,
                "cache_contract_sha256": cache.manifest["contract"][
                    "contract_sha256"
                ],
                "cache_payload_sha256": cache.manifest["payload_sha256"],
                "cache_shards": len(cache.manifest["shards"]),
                "materialization_seconds": elapsed,
                "reused": reused,
                "time_unix": time.time(),
            },
            K,
        )
        return cache

    if not args.no_materialization_cache:
        materialized_epoch = prepare_materialized_epoch(plan)

    def compiled_update(current_state, batch, paired_d4_coefficient):
        next_state, diagnostics = V2.train_step(
            current_state,
            batch,
            config,
            spec,
            paired_d4_coefficient=paired_d4_coefficient,
        )
        return V2.advance_sampler(next_state, config), diagnostics

    update = jax.jit(compiled_update)
    runtime_paired_d4_coefficient = jnp.asarray(
        config.paired_d4_coefficient, jnp.float32
    )
    cached_epoch = summary["sampler_epoch"]
    final_rolling = rolling
    last_saved_step = rolling.step
    last_checkpoint_wall = time.monotonic()
    for local_step in range(args.steps):
        loop_started = time.perf_counter()
        epoch = int(np.asarray(jax.device_get(state.sampler_epoch)))
        cursor = int(np.asarray(jax.device_get(state.sampler_cursor)))
        if epoch != cached_epoch:
            plan = _current_plan(dataset, config, epoch)
            if not args.no_materialization_cache:
                materialized_epoch = prepare_materialized_epoch(plan)
            cached_epoch = epoch
        materialize_started = time.perf_counter()
        batch = (
            dataset.batch_from_plan(plan, cursor, config.batch_size)
            if materialized_epoch is None
            else materialized_epoch.batch(cursor, config.batch_size)
        )
        materialize_elapsed = time.perf_counter() - materialize_started
        paired_key = jax.random.fold_in(state.rng_key, jnp.uint32(0x4434))
        paired_symmetries = jax.random.randint(
            paired_key,
            (config.batch_size,),
            minval=1,
            maxval=S.NUM_SYMS,
            dtype=jnp.int32,
        )
        update_started = time.perf_counter()
        state, diagnostics = update(
            state, batch, runtime_paired_d4_coefficient
        )
        jax.block_until_ready((state, diagnostics))
        update_elapsed = time.perf_counter() - update_started
        metrics = F.diagnostics_metrics(diagnostics, config)
        if metrics["base_illegal_count"] or metrics["paired_illegal_count"]:
            raise RuntimeError("an illegal authenticated label reached BC-v2")
        summary = F.validate_fork_state(state, config, parent, spec=spec)
        step = summary["step"]
        current_plan = (
            plan
            if summary["sampler_epoch"] == epoch
            else _current_plan(dataset, config, summary["sampler_epoch"])
        )
        step_due = step % args.checkpoint_every == 0
        time_due = (
            args.checkpoint_every_seconds is not None
            and time.monotonic() - last_checkpoint_wall
            >= args.checkpoint_every_seconds
        )
        final_step = local_step + 1 == args.steps
        reasons = []
        if step_due:
            reasons.append("steps")
        if time_due:
            reasons.append("wall_time")
        if final_step:
            reasons.append("final")
        checkpoint_elapsed = 0.0
        if step_due or time_due or final_step:
            checkpoint_started = time.perf_counter()
            final_rolling = _save_checkpoint(
                args.out_dir,
                state,
                contract,
                summary,
                current_plan,
                final_rolling.generation + 1,
                args,
                source,
                F=F,
                K=K,
                R=R,
            )
            checkpoint_elapsed = time.perf_counter() - checkpoint_started
            last_checkpoint_wall = time.monotonic()
            last_saved_step = step
        if step % args.log_every == 0 or step_due or time_due or final_step:
            phase_counts = np.bincount(
                np.asarray(jax.device_get(batch.phases), np.int64),
                minlength=len(R.PHASE_BOUNDS),
            )
            build_count = int(
                np.asarray(jax.device_get(batch.is_build), bool).sum()
            )
            symmetry_counts = np.bincount(
                np.asarray(jax.device_get(paired_symmetries), np.int64),
                minlength=S.NUM_SYMS,
            )
            step_elapsed = time.perf_counter() - loop_started
            BASE._append_jsonl(
                health_path,
                {
                    **base,
                    "event": "step",
                    **summary,
                    **BASE._plan_health(plan, R.PHASE_BOUNDS),
                    "consumed_sampler_epoch": epoch,
                    "consumed_sampler_cursor": cursor,
                    "local_step": local_step,
                    **metrics,
                    "sampled_build_count": build_count,
                    "sampled_build_fraction": build_count / config.batch_size,
                    "sampled_phase_counts": [int(value) for value in phase_counts],
                    "paired_symmetry_counts": [
                        int(value) for value in symmetry_counts
                    ],
                    "materialize_seconds": materialize_elapsed,
                    "update_seconds": update_elapsed,
                    "checkpoint_seconds": checkpoint_elapsed,
                    "checkpoint_reasons": reasons,
                    "step_seconds": step_elapsed,
                    "unique_samples_per_second": config.batch_size
                    / max(step_elapsed, 1.0e-12),
                    "effective_views_per_second": 2 * config.batch_size
                    / max(step_elapsed, 1.0e-12),
                    "save_generation": (
                        final_rolling.generation
                        if last_saved_step == step
                        else None
                    ),
                    "checkpoint_sha256": (
                        final_rolling.sha256 if last_saved_step == step else None
                    ),
                    "time_unix": time.time(),
                },
                K,
            )

    final_summary = F.validate_fork_state(state, config, parent, spec=spec)
    if last_saved_step != final_summary["step"]:
        raise AssertionError("final BC-v2 exact-resume checkpoint was not committed")
    _revalidate_dependencies(args, contract, source, F=F, K=K, R=R)
    if args.shared_materialization_cache is not None:
        sealed_plan = _current_plan(
            dataset, config, materialization["epoch"]
        )
        _, observed = F.open_shared_materialization_cache(
            args.shared_materialization_cache,
            dataset,
            sealed_plan,
            materializer_source_sha256=parent.source_sha256,
            shard_size=args.materialization_shard_size,
        )
        if observed != materialization:
            raise F.ForkContractError("shared cache identity changed at completion")
    final = {
        **base,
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
