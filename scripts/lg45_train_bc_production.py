#!/usr/bin/env python3
"""Authenticated, exactly resumable, data-parallel LG-45 production trainer.

One jitted step trains the complete eleven-block actor tree, its EMA, and
the training-only auxiliary tree on a 1-D device mesh: state replicated,
the global batch sharded on its leading axis, gradients averaged exactly
once per optimizer step.  Batches stream from an epoch-invariant canonical
sample store with D4 applied on-device, assembled by background threads.

Every property that would break the checkpoint lineage if added later is
present from the first step: EMA, the LR schedule, auxiliary heads,
multi-exit deep supervision, and first-class depth-transition lineage.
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
DEFAULT_STORE_ROOT = ROOT / "artifacts/lg45_canonical_store"
HEALTH_FORMAT = "generals-bots.lg45-bc-production-health"
HEALTH_VERSION = 1
SOURCE_FORMAT = "generals-bots.lg45-bc-production-source"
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
    "training/lg45/network.py",
    "training/lg45/network_exits.py",
    "training/lg45/replay.py",
    "training/lg45/checkpoint.py",
    "training/lg45/bc_aux_labels.py",
    "training/lg45/bc_production.py",
    "training/lg45/bc_stream.py",
    "scripts/lg45_train_bc_production.py",
)


def _configure_platform(requested: str, out_dir: Path) -> None:
    desired = "cuda" if requested == "gpu" else "cpu"
    existing = os.environ.get("JAX_PLATFORMS")
    if existing is not None and existing != desired:
        raise RuntimeError(
            f"JAX_PLATFORMS={existing!r} conflicts with requested {requested!r}"
        )
    os.environ["JAX_PLATFORMS"] = desired
    if desired == "cuda":
        # Autotuning selects kernels per process, so a resumed run can
        # compile different algorithms than the run it continues and break
        # bitwise exact resume (measured on the 3090: 501/865 leaves diverged
        # flag-free; --xla_gpu_autotune_level=0 restores bit equality but
        # costs ~33x on the conv-heavy trunk). A per-run persisted autotune
        # cache keeps full-speed kernels while pinning every later process
        # of the same run to the first process's choices; deterministic_ops
        # forbids nondeterministic kernels inside those choices.
        # A sibling dotdir keyed to the run: it must exist before JAX loads,
        # which is before the fresh-output guard inspects OUT_DIR itself.
        cache_dir = (
            out_dir.parent / f".{out_dir.name}.xla-autotune"
        ).resolve()
        cache_dir.mkdir(parents=True, exist_ok=True)
        flags = os.environ.get("XLA_FLAGS", "")
        for flag in (
            "--xla_gpu_deterministic_ops=true",
            f"--xla_gpu_per_fusion_autotune_cache_dir={os.fspath(cache_dir)}",
        ):
            if flag not in flags:
                flags = f"{flags} {flag}".strip()
        os.environ["XLA_FLAGS"] = flags


def _runtime_modules():
    import jax
    import numpy as np

    from training.lg45 import bc_production as BP
    from training.lg45 import bc_stream as Z
    from training.lg45 import checkpoint as K
    from training.lg45 import network as N
    from training.lg45 import network_exits as NX
    from training.lg45 import replay as R
    from training.lg45.spec import DEFAULT_SPEC

    return jax, np, BP, Z, K, N, NX, R, DEFAULT_SPEC


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-manifest", type=Path, default=DEFAULT_SPLIT_MANIFEST)
    parser.add_argument(
        "--split-manifest-sha256", default=DEFAULT_SPLIT_MANIFEST_SHA256
    )
    parser.add_argument("--split", choices=("train", "development"), default="train")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=1)

    parser.add_argument("--batch-size", type=int, default=512,
                        help="global batch; sharded across the device mesh")
    parser.add_argument("--plan-samples", type=int, default=1_048_576)
    parser.add_argument("--seed", type=int, default=20260815)
    parser.add_argument("--no-augment-d4", action="store_true")
    parser.add_argument("--base-learning-rate", type=float, default=1.0e-4)
    parser.add_argument("--warmup-steps", type=int, default=2_000)
    parser.add_argument("--schedule-steps", type=int, default=100_000)
    parser.add_argument("--final-learning-rate-fraction", type=float, default=0.10)
    parser.add_argument("--gradient-clip", type=float, default=1.0)
    parser.add_argument("--ema-decay", type=float, default=0.9999)
    parser.add_argument("--type-coefficient", type=float, default=1.0)
    parser.add_argument("--move-coefficient", type=float, default=1.0)
    parser.add_argument("--build-coefficient", type=float, default=1.0)
    parser.add_argument("--value-coefficient", type=float, default=0.25)
    parser.add_argument("--value-sigma", type=float, default=0.04)
    parser.add_argument("--build-fraction", type=float, default=0.01)
    parser.add_argument("--build-decision-coefficient", type=float, default=0.25)
    parser.add_argument("--build-positive-weight", type=float, default=32.0)
    parser.add_argument(
        "--active-depth", type=int, choices=(3, 7, 9, 11), default=3
    )
    parser.add_argument(
        "--exit-depths",
        default=None,
        help="comma-separated trunk exits, deepest must equal --active-depth "
        "(default: the active depth alone)",
    )
    parser.add_argument(
        "--exit-weights",
        default=None,
        help="comma-separated per-exit loss weights (default: 1.0 for one exit)",
    )
    parser.add_argument(
        "--aux-coefficient",
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="override one auxiliary coefficient, e.g. hidden_owner=0.2; "
        "repeatable; names match ProductionBCConfig aux_*_coefficient fields",
    )

    parser.add_argument("--store-root", type=Path, default=DEFAULT_STORE_ROOT)
    parser.add_argument("--store-workers", type=int, default=max(os.cpu_count() // 2, 1))
    parser.add_argument("--group-slots", type=int, default=256)
    parser.add_argument("--assembly-threads", type=int, default=3)
    parser.add_argument("--prefetch-batches", type=int, default=6)
    parser.add_argument("--group-cache", type=int, default=96)

    parser.add_argument("--platform", choices=("gpu", "cpu"), default="gpu")
    parser.add_argument("--require-device-count", type=int, default=1)
    parser.add_argument("--require-device-kind")
    parser.add_argument("--require-device-memory-bytes", type=int, default=0)
    parser.add_argument(
        "--max-illegal-fraction",
        type=float,
        default=1.0e-6,
        help="abort when cumulative illegal labels exceed this fraction of "
        "cumulative examples; illegal rows never enter the objective",
    )

    parser.add_argument("--checkpoint-every", type=int, default=500)
    parser.add_argument("--checkpoint-every-seconds", type=float, default=900.0)
    parser.add_argument("--milestone-every", type=int, default=0,
                        help="save an EMA-actor milestone every N steps (0 = off)")
    parser.add_argument("--log-every", type=int, default=20)
    resume = parser.add_mutually_exclusive_group()
    resume.add_argument("--resume-latest", action="store_true")
    resume.add_argument("--resume-checkpoint", type=Path)
    resume.add_argument(
        "--transition-parent-dir",
        type=Path,
        help="continue a finished production run at a deeper --active-depth: "
        "zero newly exposed LayerScales in the online and EMA trees, prove "
        "exact prefix preservation, and start this fresh OUT_DIR with lineage",
    )
    parser.add_argument("--resume-sha256")
    parser.add_argument(
        "--transition-probes",
        type=int,
        default=8,
        help="random probe inputs for the prefix-preservation proof",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--smoke", action="store_true",
                        help="require exactly one real update and report counts")
    return parser


def _parse_exits(args) -> tuple[tuple[int, ...], tuple[float, ...]]:
    if args.exit_depths is None:
        depths: tuple[int, ...] = (args.active_depth,)
    else:
        depths = tuple(int(item) for item in str(args.exit_depths).split(","))
    if args.exit_weights is None:
        weights: tuple[float, ...] = tuple(1.0 for _ in depths)
    else:
        weights = tuple(float(item) for item in str(args.exit_weights).split(","))
    return depths, weights


def _parse_aux_overrides(items: Sequence[str]) -> dict[str, float]:
    overrides: dict[str, float] = {}
    for item in items:
        name, _, raw = str(item).partition("=")
        if not name or not raw:
            raise ValueError(f"aux coefficient override {item!r} must be NAME=VALUE")
        field = f"aux_{name}_coefficient"
        if field in overrides:
            raise ValueError(f"duplicate aux coefficient override {name!r}")
        overrides[field] = float(raw)
    return overrides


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
    if args.milestone_every < 0:
        parser.error("--milestone-every must be nonnegative")
    if args.require_device_count <= 0:
        parser.error("--require-device-count must be positive")
    if args.batch_size % args.require_device_count:
        parser.error("--batch-size must be divisible by --require-device-count")
    if args.require_device_kind == "":
        parser.error("--require-device-kind must not be empty")
    if args.require_device_memory_bytes < 0:
        parser.error("--require-device-memory-bytes must be nonnegative")
    if not 0.0 <= args.max_illegal_fraction < 1.0:
        parser.error("--max-illegal-fraction must lie in [0, 1)")
    for name in ("store_workers", "group_slots", "assembly_threads",
                 "prefetch_batches", "group_cache"):
        if getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.smoke and args.steps != 1:
        parser.error("--smoke requires --steps=1")
    if args.smoke and args.dry_run:
        parser.error("--smoke and --dry-run are mutually exclusive")
    if args.resume_checkpoint is not None and args.resume_sha256 is None:
        parser.error("--resume-checkpoint requires --resume-sha256")
    if args.resume_checkpoint is None and args.resume_sha256 is not None:
        parser.error("--resume-sha256 requires --resume-checkpoint")
    if args.transition_probes <= 0:
        parser.error("--transition-probes must be positive")
    continuing = bool(
        args.resume_latest or args.resume_checkpoint or args.transition_parent_dir
    )
    if not continuing and args.active_depth != 3:
        parser.error("a fresh production bootstrap must use --active-depth=3")


def _lexists(path: Path) -> bool:
    return os.path.lexists(os.fspath(path))


def guard_fresh_output(path: str | os.PathLike[str]) -> Path:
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
        payload, allow_nan=False, ensure_ascii=True,
        separators=(",", ":"), sort_keys=True,
    ).encode("utf-8")
    payload["source_sha256"] = hashlib.sha256(canonical).hexdigest()
    return payload


def _jsonable(value: Any) -> Any:
    return json.loads(
        json.dumps(
            value, allow_nan=False, ensure_ascii=True,
            separators=(",", ":"), sort_keys=True,
        )
    )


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
                    None if stats.get("bytes_limit") is None
                    else int(stats["bytes_limit"])
                ),
            }
        )
    if not devices:
        raise RuntimeError("JAX reported no devices")
    return {"backend": backend, "jax_version": str(jax.__version__), "devices": devices}


def _runtime_requirements(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "device_count": int(args.require_device_count),
        "device_kind": args.require_device_kind,
        "minimum_device_memory_bytes": int(args.require_device_memory_bytes),
        "data_parallel": {
            "mesh_axes": ["data"],
            "global_batch": int(args.batch_size),
            "per_device_batch": int(args.batch_size // args.require_device_count),
        },
        "illegal_label_policy": {
            "objective": "legal-masked",
            "max_illegal_fraction": float(args.max_illegal_fraction),
        },
        "canonical_store": {
            "group_slots": int(args.group_slots),
        },
    }


def _enforce_runtime_requirements(report, requirements) -> None:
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


def _runtime_identity(jax, np, report) -> dict[str, Any]:
    import jaxlib

    return {
        "python_executable": os.path.abspath(sys.executable),
        "python_version": list(sys.version_info[:3]),
        "jax_version": str(jax.__version__),
        "jaxlib_version": str(jaxlib.__version__),
        "numpy_version": str(np.__version__),
        "backend": report["backend"],
        "devices": report["devices"],
        "xla_flags": os.environ.get("XLA_FLAGS", ""),
    }


def build_run_contract(
    config,
    dataset,
    *,
    platform: str,
    runtime_identity: dict[str, Any],
    runtime_requirements: dict[str, Any],
    lineage: dict[str, Any] | None,
    spec,
    BP,
    NX,
    checkpoint_module,
) -> dict[str, Any]:
    source = source_identity()
    value = {
        "format": BP.RUN_CONTRACT_FORMAT,
        "version": BP.RUN_CONTRACT_VERSION,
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
            "exit_depths": list(config.exit_depths),
            "checkpoint_topology": "one-full-tree",
            "aux_head_version": NX.AUX_HEAD_VERSION,
            "aux_parameter_count": NX.expected_aux_parameter_count(spec),
        },
        "runtime": {
            "requested_platform": platform,
            "compute_dtype": "bfloat16",
            "master_dtype": "float32",
            "identity": _jsonable(runtime_identity),
            "requirements": _jsonable(runtime_requirements),
        },
        "lineage": BP.validate_lineage(lineage),
    }
    return checkpoint_module.bind_run_contract(value)


def _append_jsonl(path: Path, value: dict[str, Any], checkpoint_module) -> None:
    if path.is_symlink() or (path.exists() and not path.is_file()):
        raise ValueError("health log destination is unsafe")
    payload = checkpoint_module.canonical_json(value) + b"\n"
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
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


def _emit(value: dict[str, Any]) -> None:
    print(
        json.dumps(
            value, allow_nan=False, ensure_ascii=True,
            separators=(",", ":"), sort_keys=True,
        ),
        flush=True,
    )


def _store_path(args, contract_sha: str) -> Path:
    return args.store_root / f"store-{contract_sha[:16]}"


def _checkpoint(
    out_dir, checkpoint_state, contract, *, step, clock, plan_sha256,
    cumulative_illegal, K,
):
    return K.save_rolling(
        out_dir / "checkpoints",
        checkpoint_state,
        contract,
        step=step,
        metadata={
            "sampler_epoch": clock.epoch,
            "sampler_cursor": clock.cursor,
            "examples_seen": clock.examples_seen,
            "epoch_plan_sha256": plan_sha256,
            "cumulative_illegal": cumulative_illegal,
        },
    )


def _probe_inputs(jax, np, spec, count: int, seed: int):
    """Synthetic 21-canvas probe batch for the prefix-preservation proof."""

    from training.lg45 import history as HH

    rng = np.random.default_rng(seed)
    board = spec.board_size
    move = np.zeros((count, 8, board, board), bool)
    build = np.zeros((count, board, board), bool)
    move[:, 0, 1, 1] = True
    build[:, 2, 2] = True
    import jax.numpy as jnp

    return HH.LG45ActorInputs(
        planes=jnp.asarray(
            rng.standard_normal((count, spec.input_planes, board, board)),
            jnp.float32,
        ),
        history=jnp.asarray(
            rng.standard_normal((count, spec.history_series, spec.history_input_width)),
            jnp.float32,
        ),
        move_mask8=jnp.asarray(move),
        build_mask=jnp.asarray(build),
        active=jnp.ones((count, board, board), jnp.bool_),
    )


def _transition_from_parent(args, config, *, jax, np, BP, K, spec):
    """Load, transform, and verify a parent run for a deeper continuation."""

    import jax.numpy as jnp

    parent_dir = args.transition_parent_dir
    if parent_dir.is_symlink() or not parent_dir.is_dir():
        raise ValueError("transition parent must be an existing run directory")
    contract_path = parent_dir / "contract.json"
    if contract_path.is_symlink() or not contract_path.is_file():
        raise ValueError("transition parent lacks contract.json")
    parent_contract = K.validate_run_contract(
        json.loads(contract_path.read_bytes())
    )
    parent_config = BP.ProductionBCConfig.from_dict(parent_contract["config"])
    previous_depth = parent_config.active_depth
    if config.active_depth <= previous_depth:
        raise ValueError(
            f"transition must deepen the trunk: parent active_depth "
            f"{previous_depth}, requested {config.active_depth}"
        )
    parent_state, loaded_contract, metadata, rolling = K.load_latest(
        parent_dir / "checkpoints",
        expected_contract_sha256=parent_contract["contract_sha256"],
        registry=BP.checkpoint_registry(),
    )
    if loaded_contract != parent_contract:
        raise ValueError("parent checkpoint contract differs from parent contract.json")
    parent_summary = BP.validate_production_state(
        parent_state, parent_config, spec, lineage=parent_contract.get("lineage")
    )
    transitioned = BP.transition_state(
        parent_state, previous_depth, config.active_depth, spec
    )
    probes = _probe_inputs(jax, np, spec, args.transition_probes, config.seed)
    verified_dtypes = []
    for dtype in (jnp.bfloat16, jnp.float32):
        BP.verify_depth_transition(
            parent_state.state.params,
            transitioned.state.params,
            previous_depth,
            config.active_depth,
            probes,
            spec,
            compute_dtype=dtype,
        )
        BP.verify_depth_transition(
            parent_state.state.ema_params,
            transitioned.state.ema_params,
            previous_depth,
            config.active_depth,
            probes,
            spec,
            compute_dtype=dtype,
        )
        verified_dtypes.append(str(jnp.dtype(dtype)))
    lineage = {
        "parent_contract_sha256": parent_contract["contract_sha256"],
        "parent_checkpoint_sha256": rolling.sha256,
        "parent_step": parent_summary["step"],
        "parent_examples_seen": parent_summary["examples_seen"],
        "previous_active_depth": previous_depth,
    }
    evidence = {
        "previous_active_depth": previous_depth,
        "new_active_depth": config.active_depth,
        "probe_count": int(args.transition_probes),
        "verified_compute_dtypes": verified_dtypes,
        "verified_trees": ["params", "ema_params"],
        "parent_checkpoint": {
            "path": os.fspath(rolling.path),
            "sha256": rolling.sha256,
            "step": rolling.step,
        },
        "parent_cumulative_illegal": int(metadata.get("cumulative_illegal", 0)),
    }
    return transitioned, lineage, evidence


def _load_or_initialize(
    args, config, contract, *, out_dir, jax, BP, K, spec, transitioned=None
):
    resumed = bool(args.resume_latest or args.resume_checkpoint)
    lineage = contract.get("lineage")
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
        registry = BP.checkpoint_registry()
        if args.resume_latest:
            checkpoint_state, loaded_contract, metadata, rolling = K.load_latest(
                out_dir / "checkpoints",
                expected_contract_sha256=contract["contract_sha256"],
                registry=registry,
            )
        else:
            checkpoint_state, loaded_contract, metadata = K.load(
                args.resume_checkpoint,
                expected_sha256=args.resume_sha256,
                expected_contract_sha256=contract["contract_sha256"],
                registry=registry,
            )
            rolling = K.RollingCheckpoint(
                args.resume_checkpoint,
                args.resume_sha256,
                int(metadata.get("step", -1)),
                -1,
            )
        if loaded_contract != contract:
            raise ValueError("loaded checkpoint contract differs from run contract")
        summary = BP.validate_production_state(
            checkpoint_state, config, spec, lineage=lineage
        )
        if rolling.step != summary["step"] or metadata.get("step") != summary["step"]:
            raise ValueError("checkpoint pointer/metadata step mismatch")
        recorded = metadata.get("cumulative_illegal", 0)
        if type(recorded) is not int or recorded < 0:
            raise ValueError("checkpoint cumulative_illegal metadata is invalid")
        summary["cumulative_illegal"] = recorded
        return checkpoint_state, summary, rolling, True

    guard_fresh_output(out_dir)
    if transitioned is not None:
        checkpoint_state, parent_cumulative_illegal = transitioned
    else:
        checkpoint_state = BP.init_state(
            jax.random.PRNGKey(config.seed), config, spec, require_fresh_depth=True
        )
        parent_cumulative_illegal = 0
    jax.block_until_ready(checkpoint_state.state)
    summary = BP.validate_production_state(
        checkpoint_state, config, spec, lineage=lineage
    )
    out_dir.mkdir(parents=True, exist_ok=False)
    K.write_json_atomic(out_dir / "contract.json", contract)
    rolling = _checkpoint(
        out_dir,
        checkpoint_state,
        contract,
        step=summary["step"],
        clock=checkpoint_state.clock,
        plan_sha256="0" * 64,
        cumulative_illegal=parent_cumulative_illegal,
        K=K,
    )
    summary["cumulative_illegal"] = parent_cumulative_illegal
    return checkpoint_state, summary, rolling, False


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _validate_args(parser, args)
    _configure_platform(args.platform, args.out_dir)
    jax, np, BP, Z, K, N, NX, R, spec = _runtime_modules()
    from jax.sharding import Mesh, NamedSharding, PartitionSpec

    exit_depths, exit_weights = _parse_exits(args)
    aux_overrides = _parse_aux_overrides(args.aux_coefficient)
    config = BP.ProductionBCConfig(
        full_blocks=spec.global_blocks,
        active_depth=args.active_depth,
        batch_size=args.batch_size,
        plan_samples=args.plan_samples,
        seed=args.seed,
        augment_d4=not args.no_augment_d4,
        base_learning_rate=args.base_learning_rate,
        warmup_steps=args.warmup_steps,
        schedule_steps=args.schedule_steps,
        final_learning_rate_fraction=args.final_learning_rate_fraction,
        gradient_clip=args.gradient_clip,
        ema_decay=args.ema_decay,
        type_coefficient=args.type_coefficient,
        move_coefficient=args.move_coefficient,
        build_coefficient=args.build_coefficient,
        value_coefficient=args.value_coefficient,
        value_sigma=args.value_sigma,
        build_fraction=args.build_fraction,
        build_decision_coefficient=args.build_decision_coefficient,
        build_positive_weight=args.build_positive_weight,
        exit_depths=exit_depths,
        exit_weights=exit_weights,
        **aux_overrides,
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

    out_dir = args.out_dir
    resumed = bool(args.resume_latest or args.resume_checkpoint)
    existing_lineage = None
    transitioned = None
    transition_evidence = None
    if resumed:
        _guard_resume_output(out_dir)
        contract_path = out_dir / "contract.json"
        if contract_path.is_symlink() or not contract_path.is_file():
            raise ValueError("resume requires an existing contract.json")
        existing = json.loads(contract_path.read_bytes())
        existing_lineage = existing.get("lineage")
    else:
        guard_fresh_output(out_dir)
        if args.transition_parent_dir is not None:
            transitioned_state, existing_lineage, transition_evidence = (
                _transition_from_parent(
                    args, config, jax=jax, np=np, BP=BP, K=K, spec=spec
                )
            )
            transitioned = (
                transitioned_state,
                transition_evidence["parent_cumulative_illegal"],
            )

    contract = build_run_contract(
        config,
        dataset,
        platform=args.platform,
        runtime_identity=runtime_identity,
        runtime_requirements=runtime_requirements,
        lineage=existing_lineage,
        spec=spec,
        BP=BP,
        NX=NX,
        checkpoint_module=K,
    )

    dry_summary = {
        "format": HEALTH_FORMAT,
        "version": HEALTH_VERSION,
        "event": "dry_run" if args.dry_run else "validated",
        "contract_sha256": contract["contract_sha256"],
        "config_sha256": config.sha256,
        "data": dataset.attestation,
        "source_sha256": contract["source"]["source_sha256"],
        "device": device,
        "lineage": contract.get("lineage"),
        "planned_steps": args.steps,
    }
    if args.dry_run:
        _emit(dry_summary)
        return 0

    checkpoint_state, state_summary, rolling, was_resumed = _load_or_initialize(
        args,
        config,
        contract,
        out_dir=out_dir,
        jax=jax,
        BP=BP,
        K=K,
        spec=spec,
        transitioned=transitioned,
    )
    state, clock = checkpoint_state.state, checkpoint_state.clock
    lineage = contract.get("lineage")

    health_path = out_dir / "health.jsonl"
    _verify_existing_health(health_path)
    base = {
        "format": HEALTH_FORMAT,
        "version": HEALTH_VERSION,
        "contract_sha256": contract["contract_sha256"],
        "active_depth": config.active_depth,
        "exit_depths": list(config.exit_depths),
        "full_parameter_count": contract["model"]["parameter_count"],
        "aux_parameter_count": contract["model"]["aux_parameter_count"],
    }

    # ----- canonical store (incrementally grown to plan coverage) -----
    store_contract_value = Z.store_contract(
        dataset, source_sha256=contract["source"]["source_sha256"]
    )
    store_dir = _store_path(args, store_contract_value["contract_sha256"])
    last_progress = {"time": 0.0, "started": 0.0}

    def store_progress(done: int, total: int, entry: dict[str, Any]) -> None:
        now = time.monotonic()
        if now - last_progress["time"] < 15.0 and done != total:
            return
        last_progress["time"] = now
        _append_jsonl(
            health_path,
            {
                **base,
                "event": "store_build_progress",
                "groups_done": done,
                "groups_total": total,
                "elapsed_seconds": time.perf_counter() - last_progress["started"],
                "time_unix": time.time(),
            },
            K,
        )

    def ensure_store_coverage(current_plan) -> Z.CanonicalSampleStore:
        needed = np.unique(
            dataset.record_indices[np.asarray(current_plan.sample_indices, np.int64)]
        )
        last_progress["started"] = time.perf_counter()
        ensured = Z.build_canonical_store(
            store_dir,
            dataset,
            source_sha256=contract["source"]["source_sha256"],
            workers=args.store_workers,
            group_slots=args.group_slots,
            record_indices=needed,
            progress=store_progress,
        )
        _append_jsonl(
            health_path,
            {
                **base,
                "event": "store_ready",
                "store_path": os.fspath(store_dir),
                "store_contract_sha256": store_contract_value["contract_sha256"],
                "store_samples": int(ensured.manifest["samples"]),
                "store_groups": len(ensured.manifest["groups"]),
                "plan_groups": int(needed.size),
                "store_build_seconds": time.perf_counter() - last_progress["started"],
                "store_workers": args.store_workers,
                "time_unix": time.time(),
            },
            K,
        )
        return ensured

    # ----- mesh, shardings, compiled step -----
    mesh = Mesh(np.asarray(jax.devices()), ("data",))
    replicated = NamedSharding(mesh, PartitionSpec())
    sharded_batch = NamedSharding(mesh, PartitionSpec("data"))
    update = jax.jit(
        BP.train_step,
        static_argnums=(2, 3),
        in_shardings=(replicated, sharded_batch),
        out_shardings=(replicated, replicated),
        donate_argnums=(0,),
    )
    state = jax.device_put(state, replicated)

    plan = dataset.make_epoch_plan(
        clock.epoch,
        samples=config.plan_samples,
        seed=config.seed,
        build_fraction=config.build_fraction,
        augment_d4=config.augment_d4,
    )
    store = ensure_store_coverage(plan)
    cache = Z._GroupCache(store, args.group_cache)
    index = Z.plan_index(dataset, store, plan)

    if transition_evidence is not None:
        _append_jsonl(
            health_path,
            {
                **base,
                "event": "transition",
                **transition_evidence,
                "lineage": lineage,
                "time_unix": time.time(),
            },
            K,
        )
    _append_jsonl(
        health_path,
        {
            **base,
            "event": "resume" if was_resumed else "start",
            **state_summary,
            "epoch_plan_sha256": plan.sha256,
            "checkpoint": {
                "path": rolling.path.name,
                "sha256": rolling.sha256,
                "slot": rolling.slot,
            },
            "device": device,
            "lineage": lineage,
            "smoke": bool(args.smoke),
            "time_unix": time.time(),
        },
        K,
    )
    _emit({**base, "event": "ready", **state_summary, "resumed": was_resumed})

    def make_stream(start_cursor: int) -> Z.EpochBatchStream:
        return Z.EpochBatchStream(
            cache,
            index,
            batch_size=config.batch_size,
            start_cursor=start_cursor,
            threads=args.assembly_threads,
            prefetch_batches=args.prefetch_batches,
        )

    def host_to_device(host: dict[str, Any]) -> BP.ProductionBatch:
        from training.lg45 import history as HH
        from training.lg45.bc_aux_labels import AuxTargets, aux_targets_member_name

        inputs = HH.LG45ActorInputs(
            planes=host["planes"],
            history=host["history"],
            move_mask8=host["move_mask8"],
            build_mask=host["build_mask"],
            active=host["active"],
        )
        aux = AuxTargets(
            **{
                aux_targets_member_name(field): host[field]
                for field in Z.AL.AUX_TARGET_FIELDS
            }
        )
        batch = BP.ProductionBatch(
            inputs=inputs,
            actions=host["actions"],
            outcomes=host["outcomes"],
            symmetries=host["symmetries"],
            aux=aux,
        )
        return jax.device_put(batch, sharded_batch)

    pending: list[dict[str, Any]] = []
    cumulative_illegal = int(state_summary.get("cumulative_illegal", 0))
    last_saved_step = state_summary["step"]
    final_rolling = rolling
    last_checkpoint_wall = time.monotonic()
    remaining = args.steps
    stream = make_stream(clock.cursor)
    stream_iter = iter(stream)
    plan_sha = plan.sha256

    def flush_diagnostics(entry: dict[str, Any], *, force_log: bool) -> None:
        nonlocal cumulative_illegal
        step_value = entry["step"]
        diagnostics = entry["diagnostics"]
        timings = entry["timings"]
        entry_clock = entry["clock"]
        host_loss = jax.device_get(diagnostics.loss)
        finals = [
            float(host_loss.total),
            float(host_loss.supervised),
            float(host_loss.aux.total),
            float(diagnostics.gradient_norm),
            float(diagnostics.aux_gradient_norm),
        ]
        if not all(math.isfinite(value) for value in finals):
            raise FloatingPointError("non-finite LG-45 production health metric")
        step_illegal = int(sum(int(exit.illegal_count) for exit in host_loss.exits))
        cumulative_illegal += step_illegal
        examples = entry_clock.examples_seen
        if examples > 0 and (
            cumulative_illegal / examples > args.max_illegal_fraction
        ):
            raise RuntimeError(
                "cumulative illegal labels "
                f"{cumulative_illegal}/{examples} exceed the contract tolerance"
            )
        if not force_log:
            return
        deepest = host_loss.exits[-1]
        record = {
            **base,
            "event": "step",
            "step": step_value,
            "examples_seen": entry_clock.examples_seen,
            "sampler_epoch": entry_clock.epoch,
            "sampler_cursor": entry_clock.cursor,
            "epoch_plan_sha256": entry["plan_sha256"],
            "loss_total": finals[0],
            "loss_supervised": finals[1],
            "loss_aux": finals[2],
            "exit_losses": [float(exit.total) for exit in host_loss.exits],
            "loss_type": float(deepest.type),
            "loss_move": float(deepest.move),
            "loss_build": float(deepest.build),
            "loss_value": float(deepest.value),
            "loss_build_decision": float(deepest.build_decision),
            "type_accuracy": float(deepest.type_accuracy),
            "move_accuracy": float(deepest.move_accuracy),
            "aux_losses": {
                "hidden_owner": float(host_loss.aux.hidden_owner),
                "hidden_army": float(host_loss.aux.hidden_army),
                "enemy_general": float(host_loss.aux.enemy_general),
                "opponent_type": float(host_loss.aux.opponent_type),
                "opponent_cell": float(host_loss.aux.opponent_cell),
                "next_owner": float(host_loss.aux.next_owner),
                "next_army_delta": float(host_loss.aux.next_army_delta),
                "capture_horizon": float(host_loss.aux.capture_horizon),
                "hostile_arrival": float(host_loss.aux.hostile_arrival),
                "attack_margin": float(host_loss.aux.attack_margin),
                "returnable_mass": float(host_loss.aux.returnable_mass),
                "stack_continuation": float(host_loss.aux.stack_continuation),
                "attack_defense": float(host_loss.aux.attack_defense),
            },
            "illegal_count": step_illegal,
            "illegal_cumulative": cumulative_illegal,
            "gradient_norm": finals[3],
            "clipped_gradient_norm": float(diagnostics.clipped_gradient_norm),
            "aux_gradient_norm": finals[4],
            "learning_rate": float(diagnostics.learning_rate),
            "materialize_wait_seconds": timings["wait"],
            "update_seconds": timings["update"],
            "step_seconds": timings["step"],
            "checkpoint_seconds": timings["checkpoint"],
            "samples_per_second": config.batch_size / max(timings["step"], 1.0e-12),
            "time_unix": time.time(),
        }
        _append_jsonl(health_path, record, K)

    while remaining > 0:
        loop_started = time.perf_counter()
        wait_started = time.perf_counter()
        try:
            cursor, host = next(stream_iter)
        except StopIteration:
            new_clock_epoch = clock.epoch
            if clock.cursor != 0:
                raise AssertionError("epoch stream ended off the plan boundary")
            plan = dataset.make_epoch_plan(
                new_clock_epoch,
                samples=config.plan_samples,
                seed=config.seed,
                build_fraction=config.build_fraction,
                augment_d4=config.augment_d4,
            )
            store = ensure_store_coverage(plan)
            cache.update_store(store)
            index = Z.plan_index(dataset, store, plan)
            plan_sha = plan.sha256
            _append_jsonl(
                health_path,
                {
                    **base,
                    "event": "epoch",
                    "sampler_epoch": clock.epoch,
                    "epoch_plan_sha256": plan_sha,
                    "time_unix": time.time(),
                },
                K,
            )
            stream = make_stream(0)
            stream_iter = iter(stream)
            continue
        if cursor != clock.cursor:
            raise AssertionError("stream cursor diverged from the sampler clock")
        batch = host_to_device(host)
        wait_elapsed = time.perf_counter() - wait_started

        update_started = time.perf_counter()
        state, diagnostics = update(state, batch, config, spec)
        clock = BP.advance_clock(clock, config)
        remaining -= 1
        step_value = state_summary["step"] + (args.steps - remaining)

        # One-step-lagged diagnostics: fetching step k-1 blocks until it has
        # finished on the device, which both overlaps host work with step k
        # and naturally bounds the dispatch queue to one step in flight.
        while pending:
            flush_entry = pending.pop(0)
            flush_diagnostics(
                flush_entry,
                force_log=flush_entry["step"] % args.log_every == 0,
            )

        checkpoint_elapsed = 0.0
        step_checkpoint_due = step_value % args.checkpoint_every == 0
        time_checkpoint_due = (
            args.checkpoint_every_seconds is not None
            and time.monotonic() - last_checkpoint_wall >= args.checkpoint_every_seconds
        )
        final_step = remaining == 0
        if step_checkpoint_due or time_checkpoint_due or final_step:
            jax.block_until_ready(state)
            checkpoint_started = time.perf_counter()
            checkpoint_state = BP.ProductionCheckpointState(state=state, clock=clock)
            summary = BP.validate_production_state(
                checkpoint_state, config, spec, lineage=lineage
            )
            if summary["step"] != step_value:
                raise AssertionError("device step diverged from the host step count")
            final_rolling = _checkpoint(
                out_dir,
                checkpoint_state,
                contract,
                step=step_value,
                clock=clock,
                plan_sha256=plan_sha,
                cumulative_illegal=cumulative_illegal,
                K=K,
            )
            checkpoint_elapsed = time.perf_counter() - checkpoint_started
            last_checkpoint_wall = time.monotonic()
            last_saved_step = step_value
            if args.milestone_every and step_value % args.milestone_every == 0:
                milestone_dir = out_dir / "milestones"
                milestone_path = milestone_dir / f"ema-actor-{step_value:09d}.checkpoint"
                digest = K.save(
                    milestone_path,
                    {"ema_params": state.ema_params},
                    contract,
                    metadata={"role": "ema-actor-milestone", "step": step_value},
                )
                _append_jsonl(
                    health_path,
                    {
                        **base,
                        "event": "milestone",
                        "step": step_value,
                        "path": milestone_path.name,
                        "sha256": digest,
                        "time_unix": time.time(),
                    },
                    K,
                )
        update_elapsed = time.perf_counter() - update_started

        pending.append(
            {
                "step": step_value,
                "diagnostics": diagnostics,
                "clock": clock,
                "plan_sha256": plan_sha,
                "timings": {
                    "wait": wait_elapsed,
                    "update": update_elapsed,
                    "step": time.perf_counter() - loop_started,
                    "checkpoint": checkpoint_elapsed,
                },
            }
        )

    while pending:
        flush_entry = pending.pop(0)
        flush_diagnostics(flush_entry, force_log=True)

    checkpoint_state = BP.ProductionCheckpointState(state=state, clock=clock)
    final_summary = BP.validate_production_state(
        checkpoint_state, config, spec, lineage=lineage
    )
    if last_saved_step != final_summary["step"]:
        raise AssertionError("final exact-resume checkpoint was not committed")
    final = {
        **base,
        "event": "complete",
        **final_summary,
        "illegal_cumulative": cumulative_illegal,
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
