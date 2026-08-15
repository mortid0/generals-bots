#!/usr/bin/env python3
"""Authenticated, exactly resumable supervised bootstrap for LG-45.

A fresh run always initializes and checkpoints the complete eleven-block
45,933,583-parameter actor.  active_depth=3 selects only the first forward
prefix for bootstrap optimization; it never creates a shallow model.
"""

from __future__ import annotations

import argparse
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

DEFAULT_SPLIT_MANIFEST = (
    ROOT / "artifacts/atlas/foundation_20260810/manifests/bc_split_v1.json"
)
DEFAULT_SPLIT_MANIFEST_SHA256 = (
    "045733b7d0cd550c4b0fa09334604c4663de7e04cd120cc1be20e0915b58705c"
)
HEALTH_FORMAT = "generals-bots.lg45-bc-health"
HEALTH_VERSION = 1
SOURCE_FORMAT = "generals-bots.lg45-bc-source"
SOURCE_VERSION = 1
SOURCE_FILES = (
    "configs/lg45/model.json",
    "generals/core/game.py",
    "generals/core/observation.py",
    "training/features.py",
    "training/memory.py",
    "training/network.py",
    "training/policy.py",
    "training/symmetry.py",
    "training/wire.py",
    "training/run4/config.py",
    "training/run4/history.py",
    "training/run4/learner.py",
    "training/run4/replay.py",
    "training/lg45/spec.py",
    "training/lg45/history.py",
    "training/lg45/materialized.py",
    "training/lg45/network.py",
    "training/lg45/replay.py",
    "training/lg45/bc.py",
    "training/lg45/checkpoint.py",
    "scripts/lg45_train_bc.py",
)


def _configure_platform(requested: str) -> None:
    desired = "cuda" if requested == "gpu" else "cpu"
    existing = os.environ.get("JAX_PLATFORMS")
    if existing is not None and existing != desired:
        raise RuntimeError(
            f"JAX_PLATFORMS={existing!r} conflicts with requested {requested!r}"
        )
    os.environ["JAX_PLATFORMS"] = desired


def _runtime_modules():
    import jax
    import numpy as np

    from training.lg45 import bc as BC
    from training.lg45 import checkpoint as K
    from training.lg45 import materialized as Z
    from training.lg45 import network as N
    from training.lg45 import replay as R
    from training.lg45.spec import DEFAULT_SPEC
    from training.run4 import learner as L

    return jax, np, BC, K, Z, N, R, DEFAULT_SPEC, L


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--split-manifest",
        type=Path,
        default=DEFAULT_SPLIT_MANIFEST,
        help="authenticated Atlas board-disjoint split manifest",
    )
    parser.add_argument(
        "--split-manifest-sha256",
        default=DEFAULT_SPLIT_MANIFEST_SHA256,
        help="mandatory exact SHA-256 of the split manifest",
    )
    parser.add_argument(
        "--split",
        choices=("train", "development"),
        default="train",
        help="authenticated split to train from",
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--plan-samples", type=int, default=4096)
    parser.add_argument("--learning-rate", type=float, default=1.0e-4)
    parser.add_argument("--gradient-clip", type=float, default=1.0)
    parser.add_argument("--type-coefficient", type=float, default=1.0)
    parser.add_argument("--move-coefficient", type=float, default=1.0)
    parser.add_argument("--build-coefficient", type=float, default=1.0)
    parser.add_argument("--value-coefficient", type=float, default=0.25)
    parser.add_argument("--value-sigma", type=float, default=0.04)
    parser.add_argument("--build-fraction", type=float, default=0.01)
    parser.add_argument(
        "--active-depth",
        type=int,
        choices=(3, 7, 9, 11),
        default=3,
        help="forward prefix; the checkpoint tree always contains all 11 blocks",
    )
    parser.add_argument("--seed", type=int, default=20260813)
    parser.add_argument("--no-augment-d4", action="store_true")
    parser.add_argument("--checkpoint-every", type=int, default=50)
    parser.add_argument(
        "--checkpoint-every-seconds",
        type=float,
        default=None,
        help="also checkpoint after this much wall time; disabled by default",
    )
    parser.add_argument("--log-every", type=int, default=1)
    parser.add_argument("--platform", choices=("gpu", "cpu"), default="gpu")
    parser.add_argument(
        "--require-device-count",
        type=int,
        default=1,
        help="fail unless JAX exposes exactly this many requested devices",
    )
    parser.add_argument(
        "--require-device-kind",
        help="fail unless every requested device kind matches this exact string",
    )
    parser.add_argument(
        "--require-device-memory-bytes",
        type=int,
        default=0,
        help="fail unless each requested device reports at least this byte limit",
    )
    parser.add_argument("--no-materialization-cache", action="store_true")
    parser.add_argument(
        "--materialization-shard-size",
        type=int,
        default=256,
        help="samples per atomic disposable public-input cache shard",
    )
    resume = parser.add_mutually_exclusive_group()
    resume.add_argument(
        "--resume-latest",
        action="store_true",
        help="resume from the digest-bound latest pointer in OUT_DIR",
    )
    resume.add_argument(
        "--resume-checkpoint",
        type=Path,
        help="resume one explicitly named checkpoint",
    )
    parser.add_argument(
        "--resume-sha256",
        help="mandatory whole-file digest with --resume-checkpoint",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="authenticate data/config/source and report without creating output",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="require exactly one real update and report the full-tree count",
    )
    return parser


def _validate_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if args.steps <= 0:
        parser.error("--steps must be positive")
    if args.checkpoint_every <= 0 or args.log_every <= 0:
        parser.error("--checkpoint-every and --log-every must be positive")
    if args.checkpoint_every_seconds is not None and (
        not math.isfinite(args.checkpoint_every_seconds)
        or args.checkpoint_every_seconds <= 0.0
    ):
        parser.error("--checkpoint-every-seconds must be finite and positive")
    if args.require_device_count <= 0:
        parser.error("--require-device-count must be positive")
    if args.require_device_kind == "":
        parser.error("--require-device-kind must not be empty")
    if args.require_device_memory_bytes < 0:
        parser.error("--require-device-memory-bytes must be nonnegative")
    if args.materialization_shard_size <= 0:
        parser.error("--materialization-shard-size must be positive")
    if args.smoke and args.steps != 1:
        parser.error("--smoke requires --steps=1")
    if args.smoke and args.dry_run:
        parser.error("--smoke and --dry-run are mutually exclusive")
    if args.resume_checkpoint is not None and args.resume_sha256 is None:
        parser.error("--resume-checkpoint requires --resume-sha256")
    if args.resume_checkpoint is None and args.resume_sha256 is not None:
        parser.error("--resume-sha256 requires --resume-checkpoint")
    if not (args.resume_latest or args.resume_checkpoint) and args.active_depth != 3:
        parser.error("a fresh random bootstrap must use --active-depth=3")


def _lexists(path: Path) -> bool:
    return os.path.lexists(os.fspath(path))


def guard_fresh_output(path: str | os.PathLike[str]) -> Path:
    """Reject any existing target or symlinked existing ancestor."""

    target = Path(path)
    if _lexists(target):
        raise FileExistsError(f"fresh output already exists: {target}")
    ancestor = target.parent
    while not _lexists(ancestor):
        if ancestor == ancestor.parent:
            break
        ancestor = ancestor.parent
    while True:
        if ancestor.is_symlink():
            raise ValueError(f"output ancestor must not be a symlink: {ancestor}")
        if ancestor == ancestor.parent:
            break
        ancestor = ancestor.parent
    return target


def _guard_resume_output(path: Path) -> Path:
    if path.is_symlink() or not path.is_dir():
        raise ValueError("resume output must be an existing non-symlink directory")
    return path


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_identity(root: Path = ROOT) -> dict[str, Any]:
    files: dict[str, str] = {}
    for relative in SOURCE_FILES:
        path = root / relative
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"source dependency is missing or symlinked: {relative}")
        files[relative] = _file_sha256(path)
    payload = {
        "format": SOURCE_FORMAT,
        "version": SOURCE_VERSION,
        "algorithm": "sha256",
        "files": files,
    }
    canonical = json.dumps(
        payload,
        allow_nan=False,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    payload["source_sha256"] = hashlib.sha256(canonical).hexdigest()
    return payload


def _jsonable(value: Any) -> Any:
    return json.loads(
        json.dumps(
            value,
            allow_nan=False,
            ensure_ascii=True,
            separators=(",", ":"),
            sort_keys=True,
        )
    )


def build_run_contract(
    config,
    dataset,
    *,
    platform: str,
    runtime_identity: dict[str, Any],
    runtime_requirements: dict[str, Any],
    spec,
    checkpoint_module,
) -> dict[str, Any]:
    source = source_identity()
    value = {
        "format": checkpoint_module.RUN_CONTRACT_FORMAT,
        "version": checkpoint_module.RUN_CONTRACT_VERSION,
        "config": config.to_dict(),
        "config_sha256": config.sha256,
        "data": dataset.attestation,
        "source": source,
        "model": {
            "name": "lg-45",
            "spec": _jsonable(asdict(spec)),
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
            "identity": _jsonable(runtime_identity),
            "requirements": _jsonable(runtime_requirements),
        },
    }
    return checkpoint_module.bind_run_contract(value)


def _device_report(jax, requested: str) -> dict[str, Any]:
    backend = jax.default_backend()
    if requested == "gpu" and backend != "gpu":
        raise RuntimeError(f"GPU training requested but JAX selected {backend!r}")
    if requested == "cpu" and backend != "cpu":
        raise RuntimeError(f"CPU training requested but JAX selected {backend!r}")
    devices = []
    for device in jax.devices():
        stats = device.memory_stats() or {}
        devices.append(
            {
                "id": int(device.id),
                "platform": str(device.platform),
                "kind": str(device.device_kind),
                "bytes_limit": (
                    None
                    if stats.get("bytes_limit") is None
                    else int(stats["bytes_limit"])
                ),
                "bytes_in_use": (
                    None
                    if stats.get("bytes_in_use") is None
                    else int(stats["bytes_in_use"])
                ),
            }
        )
    if not devices:
        raise RuntimeError("JAX reported no devices")
    return {
        "backend": backend,
        "jax_version": str(jax.__version__),
        "devices": devices,
    }


def _runtime_requirements(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "device_count": int(args.require_device_count),
        "device_kind": args.require_device_kind,
        "minimum_device_memory_bytes": int(args.require_device_memory_bytes),
        "materialization_cache": {
            "enabled": not args.no_materialization_cache,
            "shard_size": int(args.materialization_shard_size),
        },
    }


def _enforce_runtime_requirements(
    report: dict[str, Any], requirements: dict[str, Any]
) -> None:
    devices = report["devices"]
    expected_count = requirements["device_count"]
    if len(devices) != expected_count:
        raise RuntimeError(
            f"required {expected_count} accelerator(s), JAX exposed {len(devices)}"
        )
    expected_kind = requirements["device_kind"]
    if expected_kind is not None:
        mismatched = [item["kind"] for item in devices if item["kind"] != expected_kind]
        if mismatched:
            raise RuntimeError(
                f"required device kind {expected_kind!r}, got {mismatched!r}"
            )
    minimum_memory = requirements["minimum_device_memory_bytes"]
    for item in devices:
        available = item["bytes_limit"]
        if minimum_memory and (available is None or available < minimum_memory):
            raise RuntimeError(
                f"device {item['id']} reports byte limit {available!r}, "
                f"required at least {minimum_memory}"
            )


def _runtime_identity(jax, np, report: dict[str, Any]) -> dict[str, Any]:
    import jaxlib

    return {
        "python_executable": os.path.abspath(sys.executable),
        "python_prefix": os.path.abspath(sys.prefix),
        "python_version": list(sys.version_info[:3]),
        "python_cache_tag": sys.implementation.cache_tag,
        "jax_version": str(jax.__version__),
        "jaxlib_version": str(jaxlib.__version__),
        "numpy_version": str(np.__version__),
        "backend": report["backend"],
        "devices": [
            {
                "id": item["id"],
                "platform": item["platform"],
                "kind": item["kind"],
                "bytes_limit": item["bytes_limit"],
            }
            for item in report["devices"]
        ],
    }


def _host_int(jax, np, value: Any, name: str) -> int:
    array = np.asarray(jax.device_get(value))
    if array.shape != ():
        raise ValueError(f"{name} must be a scalar")
    return int(array)


def validate_state(state, config, spec, *, jax, np, BC, N, L) -> dict[str, int]:
    if not isinstance(state, BC.BCTrainState):
        raise TypeError("checkpoint state is not BCTrainState")
    count = N.parameter_count(state.params)
    if count != spec.parameter_count() or config.full_blocks != spec.global_blocks:
        raise ValueError("checkpoint does not contain the complete LG-45 tree")
    if not isinstance(state.optimizer, L.AdamState):
        raise TypeError("checkpoint optimizer is not AdamState")
    structure = jax.tree.structure(state.params)
    if (
        structure != jax.tree.structure(state.optimizer.first_moment)
        or structure != jax.tree.structure(state.optimizer.second_moment)
    ):
        raise ValueError("checkpoint Adam moments do not match the full parameter tree")
    step = _host_int(jax, np, state.step, "step")
    examples = _host_int(jax, np, state.examples_seen, "examples_seen")
    epoch = _host_int(jax, np, state.sampler_epoch, "sampler_epoch")
    cursor = _host_int(jax, np, state.sampler_cursor, "sampler_cursor")
    optimizer_step = _host_int(jax, np, state.optimizer.count, "optimizer.count")
    if min(step, examples, epoch, cursor, optimizer_step) < 0:
        raise ValueError("checkpoint counters must be nonnegative")
    if optimizer_step != step:
        raise ValueError("optimizer and training steps disagree")
    if cursor >= config.plan_samples or cursor % config.batch_size:
        raise ValueError("checkpoint sampler cursor is not on a batch boundary")
    if epoch * config.plan_samples + cursor != examples:
        raise ValueError("checkpoint sampler clock and sample clock disagree")
    expected_examples = step * config.batch_size
    if expected_examples <= (1 << 32) - 1 and examples != expected_examples:
        raise ValueError("checkpoint update and sample clocks disagree")
    key = np.asarray(jax.device_get(state.rng_key))
    if key.shape != (2,) or key.dtype != np.dtype("uint32"):
        raise ValueError("checkpoint RNG key must be a raw uint32[2] key")
    return {
        "step": step,
        "examples_seen": examples,
        "sampler_epoch": epoch,
        "sampler_cursor": cursor,
        "parameter_count": count,
    }


def _append_jsonl(path: Path, value: dict[str, Any], checkpoint_module) -> None:
    if path.is_symlink() or (path.exists() and not path.is_file()):
        raise ValueError("health log destination is unsafe")
    payload = checkpoint_module.canonical_json(value) + b"\n"
    flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND
    descriptor = os.open(path, flags, 0o600)
    try:
        with os.fdopen(descriptor, "ab", closefd=True) as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
    except BaseException:
        try:
            os.close(descriptor)
        except OSError:
            pass
        raise


def _verify_existing_health(path: Path) -> None:
    if path.is_symlink() or (path.exists() and not path.is_file()):
        raise ValueError("health log is unsafe")
    if path.exists():
        payload = path.read_bytes()
        if payload and not payload.endswith(b"\n"):
            raise ValueError("health log has a torn final record")


def _health_base(contract: dict[str, Any]) -> dict[str, Any]:
    return {
        "format": HEALTH_FORMAT,
        "version": HEALTH_VERSION,
        "contract_sha256": contract["contract_sha256"],
        "full_blocks": contract["model"]["full_blocks"],
        "active_depth": contract["model"]["active_depth"],
        "full_parameter_count": contract["model"]["parameter_count"],
    }


def _plan_health(plan, phase_bounds) -> dict[str, Any]:
    build_count = int(plan.is_build.sum())
    samples = len(plan)
    if samples <= 0:
        raise ValueError("epoch plan must not be empty")
    return {
        "epoch_plan_sha256": plan.sha256,
        "epoch_plan_samples": samples,
        "epoch_plan_build_count": build_count,
        "epoch_plan_build_fraction": build_count / samples,
        "epoch_plan_phase_counts": [
            int((plan.phases == phase).sum())
            for phase in range(len(phase_bounds))
        ],
    }
def _checkpoint(
    out_dir: Path,
    state,
    contract,
    *,
    step: int,
    epoch: int,
    cursor: int,
    plan_sha256: str,
    checkpoint_module,
):
    return checkpoint_module.save_rolling(
        out_dir / "checkpoints",
        state,
        contract,
        step=step,
        metadata={
            "sampler_epoch": epoch,
            "sampler_cursor": cursor,
            "epoch_plan_sha256": plan_sha256,
        },
    )


def _load_or_initialize(
    args,
    config,
    contract,
    *,
    out_dir: Path,
    jax,
    np,
    BC,
    K,
    N,
    spec,
    L,
):
    resumed = bool(args.resume_latest or args.resume_checkpoint)
    if resumed:
        _guard_resume_output(out_dir)
        contract_path = out_dir / "contract.json"
        expected = K.canonical_json(contract) + b"\n"
        if (
            contract_path.is_symlink()
            or not contract_path.is_file()
            or contract_path.read_bytes() != expected
        ):
            raise ValueError("resume run contract does not match config/data/source")
        if args.resume_latest:
            state, loaded_contract, metadata, rolling = K.load_latest(
                out_dir / "checkpoints",
                expected_contract_sha256=contract["contract_sha256"],
            )
        else:
            state, loaded_contract, metadata = K.load(
                args.resume_checkpoint,
                expected_sha256=args.resume_sha256,
                expected_contract_sha256=contract["contract_sha256"],
            )
            rolling = K.RollingCheckpoint(
                args.resume_checkpoint,
                args.resume_sha256,
                int(metadata.get("step", -1)),
                -1,
            )
        if loaded_contract != contract:
            raise ValueError("loaded checkpoint contract differs from run contract")
        summary = validate_state(
            state, config, spec, jax=jax, np=np, BC=BC, N=N, L=L
        )
        if rolling.step != summary["step"] or metadata.get("step") != summary["step"]:
            raise ValueError("checkpoint pointer/metadata step mismatch")
        return state, summary, rolling, True

    guard_fresh_output(out_dir)
    state = BC.init_state(
        jax.random.PRNGKey(config.seed),
        config,
        spec,
        require_fresh_depth=True,
    )
    jax.block_until_ready(state)
    summary = validate_state(
        state, config, spec, jax=jax, np=np, BC=BC, N=N, L=L
    )
    guard_fresh_output(out_dir)
    out_dir.mkdir(parents=True, exist_ok=False)
    K.write_json_atomic(out_dir / "contract.json", contract)
    rolling = _checkpoint(
        out_dir,
        state,
        contract,
        step=0,
        epoch=0,
        cursor=0,
        plan_sha256="0" * 64,
        checkpoint_module=K,
    )
    return state, summary, rolling, False


def _finite_metrics(values: Sequence[float]) -> bool:
    return all(math.isfinite(float(value)) for value in values)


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
    _configure_platform(args.platform)
    jax, np, BC, K, Z, N, R, spec, L = _runtime_modules()

    config = BC.BCConfig(
        full_blocks=spec.global_blocks,
        active_depth=args.active_depth,
        batch_size=args.batch_size,
        plan_samples=args.plan_samples,
        learning_rate=args.learning_rate,
        gradient_clip=args.gradient_clip,
        type_coefficient=args.type_coefficient,
        move_coefficient=args.move_coefficient,
        build_coefficient=args.build_coefficient,
        value_coefficient=args.value_coefficient,
        value_sigma=args.value_sigma,
        build_fraction=args.build_fraction,
        augment_d4=not args.no_augment_d4,
        seed=args.seed,
        teacher_weight=0.0,
    )
    dataset = R.AuthenticatedDataset(
        args.split_manifest,
        expected_sha256=args.split_manifest_sha256,
        split=args.split,
    )
    device = _device_report(jax, args.platform)
    runtime_requirements = _runtime_requirements(args)
    _enforce_runtime_requirements(device, runtime_requirements)
    runtime_identity = _runtime_identity(jax, np, device)
    contract = build_run_contract(
        config,
        dataset,
        platform=args.platform,
        runtime_identity=runtime_identity,
        runtime_requirements=runtime_requirements,
        spec=spec,
        checkpoint_module=K,
    )
    out_dir = args.out_dir
    resumed = bool(args.resume_latest or args.resume_checkpoint)
    if resumed:
        _guard_resume_output(out_dir)
    else:
        guard_fresh_output(out_dir)

    dry_summary = {
        **_health_base(contract),
        "event": "dry_run" if args.dry_run else "validated",
        "config_sha256": config.sha256,
        "data": dataset.attestation,
        "source_sha256": contract["source"]["source_sha256"],
        "device": device,
        "runtime": contract["runtime"],
        "planned_steps": args.steps,
    }
    if args.dry_run:
        _emit(dry_summary)
        return 0

    state, state_summary, rolling, was_resumed = _load_or_initialize(
        args,
        config,
        contract,
        out_dir=out_dir,
        jax=jax,
        np=np,
        BC=BC,
        K=K,
        N=N,
        spec=spec,
        L=L,
    )
    cached_epoch = state_summary["sampler_epoch"]
    plan = dataset.make_epoch_plan(
        cached_epoch,
        samples=config.plan_samples,
        seed=config.seed,
        build_fraction=config.build_fraction,
        augment_d4=config.augment_d4,
    )
    plan_health = _plan_health(plan, R.PHASE_BOUNDS)
    health_path = out_dir / "health.jsonl"
    _verify_existing_health(health_path)
    base = _health_base(contract)
    _append_jsonl(
        health_path,
        {
            **base,
            "event": "resume" if was_resumed else "start",
            **state_summary,
            **plan_health,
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
            **state_summary,
            **plan_health,
            "resumed": was_resumed,
            "smoke": bool(args.smoke),
        }
    )

    materialized_epoch = None

    def prepare_materialized_epoch(current_plan):
        cache_path = (
            out_dir
            / "materialized"
            / f"epoch-{int(current_plan.epoch):08d}"
        )
        reused = cache_path.exists()
        started = time.perf_counter()
        _append_jsonl(
            health_path,
            {
                **base,
                "event": "materialization_start",
                **_plan_health(current_plan, R.PHASE_BOUNDS),
                "cache_path": os.fspath(cache_path.relative_to(out_dir)),
                "reused": reused,
                "time_unix": time.time(),
            },
            K,
        )
        cache = Z.build_epoch_cache(
            cache_path,
            dataset,
            current_plan,
            source_sha256=contract["source"]["source_sha256"],
            shard_size=args.materialization_shard_size,
        )
        elapsed = time.perf_counter() - started
        total_bytes = sum(
            int(item["bytes"]) for item in cache.manifest["shards"]
        )
        _append_jsonl(
            health_path,
            {
                **base,
                "event": "materialization_ready",
                **_plan_health(current_plan, R.PHASE_BOUNDS),
                "cache_path": os.fspath(cache_path.relative_to(out_dir)),
                "cache_contract_sha256": cache.manifest["contract"][
                    "contract_sha256"
                ],
                "cache_payload_sha256": cache.manifest["payload_sha256"],
                "cache_shards": len(cache.manifest["shards"]),
                "cache_bytes": total_bytes,
                "materialization_seconds": elapsed,
                "materialization_samples_per_second": len(current_plan)
                / max(elapsed, 1.0e-12),
                "reused": reused,
                "time_unix": time.time(),
            },
            K,
        )
        return cache

    if not args.no_materialization_cache:
        materialized_epoch = prepare_materialized_epoch(plan)

    def compiled_update(current_state, batch):
        next_state, diagnostics = BC.train_step(
            current_state, batch, config, spec
        )
        return BC.advance_sampler(next_state, config), diagnostics

    update = jax.jit(compiled_update)
    last_saved_step = state_summary["step"]
    final_rolling = rolling
    last_checkpoint_wall = time.monotonic()
    for local_step in range(args.steps):
        loop_started = time.perf_counter()
        epoch = _host_int(jax, np, state.sampler_epoch, "sampler_epoch")
        cursor = _host_int(jax, np, state.sampler_cursor, "sampler_cursor")
        if cached_epoch != epoch:
            plan = dataset.make_epoch_plan(
                epoch,
                samples=config.plan_samples,
                seed=config.seed,
                build_fraction=config.build_fraction,
                augment_d4=config.augment_d4,
            )
            plan_health = _plan_health(plan, R.PHASE_BOUNDS)
            if not args.no_materialization_cache:
                materialized_epoch = prepare_materialized_epoch(plan)
            cached_epoch = epoch
        assert plan is not None
        materialize_started = time.perf_counter()
        batch = (
            dataset.batch_from_plan(plan, cursor, config.batch_size)
            if materialized_epoch is None
            else materialized_epoch.batch(cursor, config.batch_size)
        )
        materialize_elapsed = time.perf_counter() - materialize_started
        update_started = time.perf_counter()
        state, diagnostics = update(state, batch)
        jax.block_until_ready((state, diagnostics))
        update_elapsed = time.perf_counter() - update_started

        host_loss = jax.device_get(diagnostics.loss)
        losses = [
            float(host_loss.total),
            float(host_loss.type),
            float(host_loss.move),
            float(host_loss.build),
            float(host_loss.value),
            float(diagnostics.gradient_norm),
            float(diagnostics.clipped_gradient_norm),
        ]
        if not _finite_metrics(losses):
            raise FloatingPointError("non-finite LG-45 BC health metric")
        if int(host_loss.illegal_count) != 0:
            raise RuntimeError("an illegal authenticated label reached the learner")

        summary = validate_state(
            state, config, spec, jax=jax, np=np, BC=BC, N=N, L=L
        )
        step = summary["step"]
        step_checkpoint_due = step % args.checkpoint_every == 0
        time_checkpoint_due = (
            args.checkpoint_every_seconds is not None
            and time.monotonic() - last_checkpoint_wall
            >= args.checkpoint_every_seconds
        )
        checkpoint_due = step_checkpoint_due or time_checkpoint_due
        final_step = local_step + 1 == args.steps
        checkpoint_reasons = []
        if step_checkpoint_due:
            checkpoint_reasons.append("steps")
        if time_checkpoint_due:
            checkpoint_reasons.append("wall_time")
        if final_step:
            checkpoint_reasons.append("final")
        checkpoint_elapsed = 0.0
        if checkpoint_due or final_step:
            checkpoint_started = time.perf_counter()
            final_rolling = _checkpoint(
                out_dir,
                state,
                contract,
                step=step,
                epoch=summary["sampler_epoch"],
                cursor=summary["sampler_cursor"],
                plan_sha256=plan.sha256,
                checkpoint_module=K,
            )
            checkpoint_elapsed = time.perf_counter() - checkpoint_started
            last_checkpoint_wall = time.monotonic()
            last_saved_step = step

        log_due = step % args.log_every == 0 or checkpoint_due or final_step
        if log_due:
            phase_counts = np.bincount(
                np.asarray(jax.device_get(batch.phases), dtype=np.int64),
                minlength=len(R.PHASE_BOUNDS),
            )
            build_count = int(
                np.asarray(jax.device_get(batch.is_build), dtype=np.bool_).sum()
            )
            step_elapsed = time.perf_counter() - loop_started
            record = {
                **base,
                "event": "step",
                **summary,
                **plan_health,
                "consumed_sampler_epoch": epoch,
                "consumed_sampler_cursor": cursor,
                "local_step": local_step,
                "loss_total": losses[0],
                "loss_type": losses[1],
                "loss_move": losses[2],
                "loss_build": losses[3],
                "loss_value": losses[4],
                "type_accuracy": float(host_loss.type_accuracy),
                "move_accuracy": float(host_loss.move_accuracy),
                "build_accuracy": float(host_loss.build_accuracy),
                "move_count": int(host_loss.move_count),
                "build_count": int(host_loss.build_count),
                "pass_count": int(host_loss.pass_count),
                "illegal_count": int(host_loss.illegal_count),
                "sampled_build_count": build_count,
                "sampled_build_fraction": build_count / config.batch_size,
                "sampled_phase_counts": [int(value) for value in phase_counts],
                "gradient_norm": losses[5],
                "clipped_gradient_norm": losses[6],
                "learning_rate": float(diagnostics.learning_rate),
                "materialize_seconds": materialize_elapsed,
                "update_seconds": update_elapsed,
                "checkpoint_seconds": checkpoint_elapsed,
                "checkpoint_reasons": checkpoint_reasons,
                "step_seconds": step_elapsed,
                "samples_per_second": config.batch_size
                / max(step_elapsed, 1.0e-12),
                "update_samples_per_second": config.batch_size
                / max(update_elapsed, 1.0e-12),
                "checkpoint_sha256": (
                    final_rolling.sha256 if last_saved_step == step else None
                ),
                "time_unix": time.time(),
            }
            _append_jsonl(health_path, record, K)

    final_summary = validate_state(
        state, config, spec, jax=jax, np=np, BC=BC, N=N, L=L
    )
    if last_saved_step != final_summary["step"]:
        raise AssertionError("final exact-resume checkpoint was not committed")
    final = {
        **base,
        "event": "complete",
        **final_summary,
        "checkpoint": {
            "path": final_rolling.path.name,
            "sha256": final_rolling.sha256,
            "slot": final_rolling.slot,
        },
        "smoke": bool(args.smoke),
        "time_unix": time.time(),
    }
    _append_jsonl(health_path, final, K)
    _emit(final)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
