"""Fail-closed matched forks for the Cell-Region distillation warm-start.

The fork inherits the compact fresh-only parameters, Adam moments, RNG, and
global clocks from an immutable distillation snapshot.  Both arms consume the
same sealed cache rows.  Their only difference is a *dynamic* float32
multiplier on type KL for phase-zero states where move and pass are legal,
build is illegal, and the authenticated parent teacher assigns at least 0.9
probability to pass.  The multiplier is therefore an executable argument, not
a Python constant, so control and treatment lower to the same JAX program.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from training import policy as POLICY
from training.lg45 import bc_v2_fork as CHECKPOINT_FORK
from training.lg45 import cell_region_distill as DISTILL
from training.lg45 import checkpoint as CHECKPOINT
from training.run4 import learner as LEARNER


FORK_FORMAT = "generals-bots.lg45-cell-region-distill-fork"
FORK_VERSION = 1
FORK_CONFIG_FORMAT = f"{FORK_FORMAT}-config"
FORK_CONFIG_VERSION = 1
PAIR_FORMAT = f"{FORK_FORMAT}-matched-pair"
PAIR_VERSION = 1
SNAPSHOT_FORMAT = f"{FORK_FORMAT}-parent-snapshot"
SNAPSHOT_VERSION = 1
SNAPSHOT_CLAIM_FORMAT = f"{SNAPSHOT_FORMAT}-claim"
SNAPSHOT_CLAIM_VERSION = 1
ARM_MULTIPLIERS = {"type1": 1.0, "type2": 2.0}
EARLY_PHASE = 0
TEACHER_PASS_THRESHOLD = 0.9
PREREGISTERED_EARLY_PASS_ROWS = (3591, 3744, 3753, 3793, 3993)
SHA256_PATTERN = re.compile(r"[0-9a-f]{64}\Z")
PAIR_ID_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,95}\Z")


class DistillForkError(ValueError):
    """A fork, snapshot, lineage, or matched-arm invariant failed."""


def canonical_json(value: Any) -> bytes:
    return json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


def identity_sha256(value: Any) -> str:
    return hashlib.sha256(canonical_json(value)).hexdigest()


def _strict_json(payload: bytes, context: str) -> Any:
    def pairs(pairs_value):
        result = {}
        for key, value in pairs_value:
            if key in result:
                raise DistillForkError(f"{context} contains duplicate key {key!r}")
            result[key] = value
        return result

    def reject(token):
        raise DistillForkError(f"{context} contains invalid value {token}")

    try:
        return json.loads(
            payload, object_pairs_hook=pairs, parse_constant=reject
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise DistillForkError(f"{context} is not strict JSON") from error


def _clean_mapping(value: Mapping[str, Any], context: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{context} must be a mapping")
    clean = _strict_json(canonical_json(dict(value)), context)
    if type(clean) is not dict:
        raise DistillForkError(f"{context} must be an object")
    return clean


def _require_sha256(value: Any, context: str) -> str:
    if type(value) is not str or SHA256_PATTERN.fullmatch(value) is None:
        raise DistillForkError(f"{context} must be a lowercase SHA-256")
    return value


def _write_exclusive_json(path: Path, value: Mapping[str, Any]) -> None:
    payload = canonical_json(_clean_mapping(value, "exclusive JSON")) + b"\n"
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(descriptor, "wb", closefd=True) as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
    except BaseException:
        try:
            os.close(descriptor)
        except OSError:
            pass
        raise


@dataclass(frozen=True)
class ForkConfig:
    """The arm-specific scalar and arm-independent targeted-loss semantics."""

    arm: str
    early_pass_type_multiplier: float
    early_phase: int = EARLY_PHASE
    teacher_pass_threshold: float = TEACHER_PASS_THRESHOLD

    def __post_init__(self) -> None:
        if self.arm not in ARM_MULTIPLIERS:
            raise DistillForkError(f"arm must be one of {sorted(ARM_MULTIPLIERS)}")
        if (
            type(self.early_pass_type_multiplier) not in (int, float)
            or not math.isfinite(self.early_pass_type_multiplier)
            or float(self.early_pass_type_multiplier) != ARM_MULTIPLIERS[self.arm]
        ):
            raise DistillForkError("arm and early-pass type multiplier differ")
        if type(self.early_phase) is not int or self.early_phase != EARLY_PHASE:
            raise DistillForkError("early phase must remain zero")
        if (
            type(self.teacher_pass_threshold) not in (int, float)
            or float(self.teacher_pass_threshold) != TEACHER_PASS_THRESHOLD
        ):
            raise DistillForkError("teacher pass threshold differs")

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": FORK_CONFIG_FORMAT,
            "version": FORK_CONFIG_VERSION,
            **asdict(self),
            "early_pass_definition": (
                "phase0-and-move-legal-and-build-illegal-and-"
                "masked-teacher-pass-probability-at-least-0.9"
            ),
            "base_type_coefficient_unchanged": True,
            "runtime_scalar_dtype": "float32",
        }

    @classmethod
    def for_arm(cls, arm: str) -> "ForkConfig":
        if arm not in ARM_MULTIPLIERS:
            raise DistillForkError(f"arm must be one of {sorted(ARM_MULTIPLIERS)}")
        return cls(arm=arm, early_pass_type_multiplier=ARM_MULTIPLIERS[arm])


class ForkLoss(NamedTuple):
    total: jnp.ndarray
    raw_total: jnp.ndarray
    type_kl: jnp.ndarray
    move_kl: jnp.ndarray
    build_kl: jnp.ndarray
    value_kl: jnp.ndarray
    policy_max_abs_logp: jnp.ndarray
    value_max_abs_logp: jnp.ndarray
    early_pass_eligible: jnp.ndarray
    early_pass_type_weight: jnp.ndarray


class ForkTrainDiagnostics(NamedTuple):
    loss: ForkLoss
    gradient_norm: jnp.ndarray
    clipped_gradient_norm: jnp.ndarray
    learning_rate: jnp.ndarray
    gradient_accumulation_steps: jnp.ndarray


def early_pass_eligible(
    teacher: DISTILL.TeacherBatch,
    inputs: Any,
    phase: jnp.ndarray,
    config: DISTILL.DistillConfig,
) -> jnp.ndarray:
    """Return the exact scalar eligibility predicate used by both arms."""

    temperature = jnp.float32(config.temperature)
    teacher_scaled = DISTILL._scaled_outputs(
        DISTILL.teacher_outputs(teacher), temperature
    )
    distribution = POLICY.make_dist(
        teacher_scaled, inputs.move_mask8, inputs.build_mask
    )
    threshold = jnp.log(jnp.float32(TEACHER_PASS_THRESHOLD))
    return (
        (jnp.asarray(phase, jnp.int32) == jnp.int32(EARLY_PHASE))
        & distribution.move_any
        & (~distribution.build_any)
        & (distribution.type_logp[POLICY.TYPE_PASS] >= threshold)
    )


def targeted_loss_from_outputs(
    student: Any,
    teacher: DISTILL.TeacherBatch,
    inputs: Any,
    phase: jnp.ndarray,
    config: DISTILL.DistillConfig,
    early_pass_type_multiplier: jnp.ndarray,
) -> ForkLoss:
    """Add only the dynamic eligible-row type bonus to the frozen base loss."""

    multiplier = jnp.asarray(early_pass_type_multiplier, jnp.float32)
    raw = DISTILL.distill_loss_from_outputs(student, teacher, inputs, config)
    eligible = early_pass_eligible(teacher, inputs, phase, config)
    weight = jnp.float32(1.0) + jnp.where(
        eligible, multiplier - jnp.float32(1.0), jnp.float32(0.0)
    )
    bonus = (
        jnp.float32(config.type_coefficient)
        * (weight - jnp.float32(1.0))
        * raw.type_kl
    )
    return ForkLoss(
        total=raw.total + bonus,
        raw_total=raw.total,
        type_kl=raw.type_kl,
        move_kl=raw.move_kl,
        build_kl=raw.build_kl,
        value_kl=raw.value_kl,
        policy_max_abs_logp=raw.policy_max_abs_logp,
        value_max_abs_logp=raw.value_max_abs_logp,
        early_pass_eligible=jnp.asarray(eligible, jnp.float32),
        early_pass_type_weight=weight,
    )


def train_step(
    state: DISTILL.CellRegionDistillState,
    copied_params: Any,
    batch_inputs: Any,
    teacher_batch: DISTILL.TeacherBatch,
    phases: jnp.ndarray,
    config: DISTILL.DistillConfig,
    early_pass_type_multiplier: jnp.ndarray,
    *,
    student_forward: Callable[[Any, Any, Any], Any],
) -> tuple[DISTILL.CellRegionDistillState, ForkTrainDiagnostics]:
    """Sequential physical-b1 accumulation with one clipped Adam update."""

    if not isinstance(state, DISTILL.CellRegionDistillState):
        raise TypeError("state must be CellRegionDistillState")
    if not isinstance(teacher_batch, DISTILL.TeacherBatch):
        raise TypeError("teacher_batch must be TeacherBatch")
    if not callable(student_forward):
        raise TypeError("student_forward must be callable")
    accumulation = config.gradient_accumulation_steps
    if teacher_batch.type_logits.shape[0] != accumulation:
        raise DistillForkError("teacher batch differs from accumulation")
    leaves = jax.tree.leaves(batch_inputs)
    if not leaves or any(value.shape[0] != accumulation for value in leaves):
        raise DistillForkError("input batch differs from accumulation")
    if phases.shape != (accumulation,):
        raise DistillForkError("phase batch differs from accumulation")

    def evaluate_one(trainable, index):
        one_input = DISTILL._slice_row(batch_inputs, index)
        one_teacher = DISTILL._slice_row(teacher_batch, index)
        one_phase = jax.lax.dynamic_index_in_dim(
            phases, index, axis=0, keepdims=False
        )

        def objective(params):
            outputs = student_forward(copied_params, params, one_input)
            loss = targeted_loss_from_outputs(
                outputs,
                one_teacher,
                one_input,
                one_phase,
                config,
                early_pass_type_multiplier,
            )
            return loss.total, loss

        (_, loss), gradient = jax.value_and_grad(
            objective, has_aux=True
        )(trainable)
        return gradient, loss

    gradient_sum, loss_sum = evaluate_one(state.trainable_params, jnp.int32(0))

    def scan(carry, index):
        accumulated_gradient, accumulated_loss = carry
        gradient, loss = evaluate_one(state.trainable_params, index)
        return (
            jax.tree.map(jnp.add, accumulated_gradient, gradient),
            jax.tree.map(jnp.add, accumulated_loss, loss),
        ), None

    if accumulation > 1:
        (gradient_sum, loss_sum), _ = jax.lax.scan(
            scan,
            (gradient_sum, loss_sum),
            jnp.arange(1, accumulation, dtype=jnp.int32),
        )
    divisor = jnp.float32(accumulation)
    gradients = jax.tree.map(lambda value: value / divisor, gradient_sum)
    loss = jax.tree.map(lambda value: value / divisor, loss_sum)
    update = LEARNER.adam_step(
        state.trainable_params,
        gradients,
        state.optimizer,
        jnp.float32(config.learning_rate),
        max_gradient_norm=config.gradient_clip,
    )
    next_state = state._replace(
        trainable_params=update.params,
        optimizer=update.optimizer,
        step=state.step + jnp.int32(1),
        examples_seen=(
            state.examples_seen + jnp.uint32(config.gradient_accumulation_steps)
        ),
        sampler_cursor=(
            state.sampler_cursor + jnp.int32(config.gradient_accumulation_steps)
        ),
        rng_key=jax.random.fold_in(state.rng_key, state.step + jnp.int32(1)),
    )
    return next_state, ForkTrainDiagnostics(
        loss=loss,
        gradient_norm=update.gradient_norm,
        clipped_gradient_norm=update.clipped_gradient_norm,
        learning_rate=jnp.float32(config.learning_rate),
        gradient_accumulation_steps=jnp.int32(accumulation),
    )


def _guard_snapshot_disjoint(
    source_run: Path, source_checkpoint: Path, destination: Path
) -> None:
    if source_run.is_symlink() or not source_run.is_dir():
        raise DistillForkError("source run must be an existing regular directory")
    run = source_run.resolve()
    checkpoint = source_checkpoint.resolve()
    target = destination.resolve(strict=False)
    if run not in checkpoint.parents:
        raise DistillForkError("source checkpoint is outside source run")
    relative = checkpoint.relative_to(run)
    if len(relative.parts) < 2 or relative.parts[0] != "checkpoints":
        raise DistillForkError("source checkpoint is outside checkpoints tree")
    if (
        target == run
        or run in target.parents
        or target in run.parents
        or target == checkpoint
        or checkpoint in target.parents
        or target in checkpoint.parents
    ):
        raise DistillForkError("snapshot and source run must be disjoint")


def _snapshot_claim_path(destination: Path) -> Path:
    return destination.parent / f".{destination.name}.snapshot-lock-v1"


def create_parent_snapshot(
    *,
    source_run: str | os.PathLike[str],
    source_checkpoint: str | os.PathLike[str],
    expected_checkpoint_sha256: str,
    expected_contract_sha256: str,
    destination: str | os.PathLike[str],
    base_config: DISTILL.DistillConfig,
    source_identity: Mapping[str, Any],
    expected_step: int = 64,
    expected_fresh_parameter_count: int = DISTILL.FRESH_PARAMETER_COUNT,
) -> dict[str, Any]:
    """Atomically copy and seal the compact parent state in a fresh sibling."""

    _require_sha256(expected_checkpoint_sha256, "parent checkpoint digest")
    _require_sha256(expected_contract_sha256, "parent contract digest")
    if type(expected_step) is not int or expected_step < 0:
        raise DistillForkError("expected parent step is invalid")
    source_run_path = Path(source_run)
    source_path = Path(source_checkpoint)
    target = Path(destination)
    _guard_snapshot_disjoint(source_run_path, source_path, target)
    if os.path.lexists(os.fspath(target)):
        raise FileExistsError("snapshot destination is not fresh")
    if target.parent.is_symlink() or not target.parent.is_dir():
        raise DistillForkError("snapshot parent is missing or unsafe")
    checkpoint_source_sha = CHECKPOINT.file_sha256(source_path)
    if checkpoint_source_sha != expected_checkpoint_sha256:
        raise DistillForkError("source checkpoint digest differs")
    state, contract, metadata = CHECKPOINT.load(
        source_path,
        expected_sha256=expected_checkpoint_sha256,
        expected_contract_sha256=expected_contract_sha256,
        registry={
            "CellRegionDistillState": DISTILL.CellRegionDistillState,
            "AdamState": LEARNER.AdamState,
        },
    )
    summary = DISTILL.validate_distill_state(
        state,
        base_config,
        expected_fresh_parameter_count=expected_fresh_parameter_count,
        metadata=metadata,
    )
    if summary["step"] != expected_step:
        raise DistillForkError("source checkpoint step differs")
    source_value = _clean_mapping(source_identity, "fork source identity")
    _require_sha256(source_value.get("source_sha256"), "fork source digest")
    lock = _snapshot_claim_path(target)
    try:
        os.mkdir(lock, 0o700)
    except FileExistsError as error:
        raise DistillForkError("snapshot has an exclusive or stale claim") from error
    if os.path.lexists(os.fspath(target)):
        raise DistillForkError("snapshot target appeared after claim")
    claim = {
        "format": SNAPSHOT_CLAIM_FORMAT,
        "version": SNAPSHOT_CLAIM_VERSION,
        "target": os.fspath(target.resolve(strict=False)),
        "source_checkpoint": os.fspath(source_path.resolve()),
        "source_checkpoint_sha256": expected_checkpoint_sha256,
        "automatic_stale_claim_recovery": False,
    }
    claim["claim_sha256"] = identity_sha256(claim)
    _write_exclusive_json(lock / "owner.json", claim)
    temporary = Path(
        tempfile.mkdtemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
    )
    member = f"step-{expected_step:06d}-{expected_checkpoint_sha256[:12]}.checkpoint"
    try:
        copied = temporary / member
        with source_path.open("rb") as reader, copied.open("xb") as writer:
            shutil.copyfileobj(reader, writer, length=1 << 20)
            writer.flush()
            os.fsync(writer.fileno())
        if (
            CHECKPOINT.file_sha256(source_path) != expected_checkpoint_sha256
            or CHECKPOINT.file_sha256(copied) != expected_checkpoint_sha256
        ):
            raise DistillForkError("snapshot copy or source changed")
        manifest = {
            "format": SNAPSHOT_FORMAT,
            "version": SNAPSHOT_VERSION,
            "path": os.fspath(target.resolve(strict=False)),
            "checkpoint_member": member,
            "checkpoint_sha256": expected_checkpoint_sha256,
            "run_contract_sha256": expected_contract_sha256,
            "run_contract": contract,
            "source_run": os.fspath(source_run_path.resolve()),
            "source_checkpoint": os.fspath(source_path.resolve()),
            "state": summary,
            "checkpoint_metadata_sha256": identity_sha256(metadata),
            "source": source_value,
            "claim_sha256": claim["claim_sha256"],
        }
        manifest["snapshot_sha256"] = identity_sha256(manifest)
        _write_exclusive_json(temporary / "manifest.json", manifest)
        directory_fd = os.open(temporary, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
        if os.path.lexists(os.fspath(target)):
            raise DistillForkError("snapshot target appeared before commit")
        os.replace(temporary, target)
        parent_fd = os.open(target.parent, os.O_RDONLY)
        try:
            os.fsync(parent_fd)
        finally:
            os.close(parent_fd)
        completion = {
            "format": SNAPSHOT_CLAIM_FORMAT,
            "version": SNAPSHOT_CLAIM_VERSION,
            "event": "complete",
            "claim_sha256": claim["claim_sha256"],
            "snapshot": manifest,
        }
        completion["completion_sha256"] = identity_sha256(completion)
        _write_exclusive_json(lock / "complete.json", completion)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    opened = open_parent_snapshot(
        target,
        expected_snapshot_sha256=manifest["snapshot_sha256"],
        base_config=base_config,
        expected_fresh_parameter_count=expected_fresh_parameter_count,
    )
    if opened[3] != manifest:
        raise DistillForkError("reopened snapshot identity differs")
    return manifest


def open_parent_snapshot(
    path: str | os.PathLike[str],
    *,
    expected_snapshot_sha256: str,
    base_config: DISTILL.DistillConfig,
    expected_fresh_parameter_count: int = DISTILL.FRESH_PARAMETER_COUNT,
) -> tuple[Any, dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Fully authenticate one immutable compact distillation parent."""

    _require_sha256(expected_snapshot_sha256, "snapshot digest")
    root = Path(path)
    manifest_path = root / "manifest.json"
    if root.is_symlink() or not root.is_dir():
        raise DistillForkError("snapshot root is missing or unsafe")
    if manifest_path.is_symlink() or not manifest_path.is_file():
        raise DistillForkError("snapshot manifest is missing or unsafe")
    manifest = _strict_json(manifest_path.read_bytes(), "snapshot manifest")
    expected_fields = {
        "format",
        "version",
        "path",
        "checkpoint_member",
        "checkpoint_sha256",
        "run_contract_sha256",
        "run_contract",
        "source_run",
        "source_checkpoint",
        "state",
        "checkpoint_metadata_sha256",
        "source",
        "claim_sha256",
        "snapshot_sha256",
    }
    if type(manifest) is not dict or set(manifest) != expected_fields:
        raise DistillForkError("snapshot manifest fields differ")
    digest = manifest["snapshot_sha256"]
    body = dict(manifest)
    body.pop("snapshot_sha256")
    if (
        manifest["format"] != SNAPSHOT_FORMAT
        or manifest["version"] != SNAPSHOT_VERSION
        or digest != identity_sha256(body)
        or digest != expected_snapshot_sha256
        or manifest["path"] != os.fspath(root.resolve())
    ):
        raise DistillForkError("snapshot format/version/digest differs")
    checkpoint_sha = _require_sha256(
        manifest["checkpoint_sha256"], "snapshot checkpoint digest"
    )
    contract_sha = _require_sha256(
        manifest["run_contract_sha256"], "snapshot contract digest"
    )
    member = manifest["checkpoint_member"]
    if type(member) is not str or member != (
        f"step-{manifest['state']['step']:06d}-{checkpoint_sha[:12]}.checkpoint"
    ):
        raise DistillForkError("snapshot checkpoint member differs")
    checkpoint_path = root / member
    if checkpoint_path.is_symlink() or not checkpoint_path.is_file():
        raise DistillForkError("snapshot checkpoint is missing or unsafe")
    if {entry.name for entry in root.iterdir()} != {"manifest.json", member}:
        raise DistillForkError("snapshot contains unexpected entries")
    state, contract, metadata = CHECKPOINT.load(
        checkpoint_path,
        expected_sha256=checkpoint_sha,
        expected_contract_sha256=contract_sha,
        registry={
            "CellRegionDistillState": DISTILL.CellRegionDistillState,
            "AdamState": LEARNER.AdamState,
        },
    )
    summary = DISTILL.validate_distill_state(
        state,
        base_config,
        expected_fresh_parameter_count=expected_fresh_parameter_count,
        metadata=metadata,
    )
    if (
        contract != manifest["run_contract"]
        or summary != manifest["state"]
        or identity_sha256(metadata) != manifest["checkpoint_metadata_sha256"]
    ):
        raise DistillForkError("snapshot checkpoint payload differs")
    lock = _snapshot_claim_path(root)
    owner_path = lock / "owner.json"
    complete_path = lock / "complete.json"
    if (
        lock.is_symlink()
        or not lock.is_dir()
        or owner_path.is_symlink()
        or not owner_path.is_file()
        or complete_path.is_symlink()
        or not complete_path.is_file()
    ):
        raise DistillForkError("snapshot ownership evidence is missing")
    owner = _strict_json(owner_path.read_bytes(), "snapshot owner")
    owner_body = dict(owner)
    owner_sha = owner_body.pop("claim_sha256", None)
    if (
        owner_body.get("format") != SNAPSHOT_CLAIM_FORMAT
        or owner_body.get("version") != SNAPSHOT_CLAIM_VERSION
        or owner_body.get("target") != os.fspath(root.resolve())
        or owner_body.get("automatic_stale_claim_recovery") is not False
        or owner_sha != identity_sha256(owner_body)
        or owner_sha != manifest["claim_sha256"]
    ):
        raise DistillForkError("snapshot owner identity differs")
    completion = _strict_json(complete_path.read_bytes(), "snapshot completion")
    completion_body = dict(completion)
    completion_sha = completion_body.pop("completion_sha256", None)
    if (
        completion_body.get("format") != SNAPSHOT_CLAIM_FORMAT
        or completion_body.get("version") != SNAPSHOT_CLAIM_VERSION
        or completion_body.get("event") != "complete"
        or completion_body.get("claim_sha256") != owner_sha
        or completion_body.get("snapshot") != manifest
        or completion_sha != identity_sha256(completion_body)
    ):
        raise DistillForkError("snapshot completion identity differs")
    return state, contract, metadata, manifest


def build_pair_identity(
    *,
    pair_id: str,
    parent_snapshot: Mapping[str, Any],
    base_contract: Mapping[str, Any],
    input_cache: Mapping[str, Any],
    teacher_cache: Mapping[str, Any],
    source: Mapping[str, Any],
    max_fork_updates: int,
) -> dict[str, Any]:
    """Bind the complete arm-independent experimental identity."""

    if type(pair_id) is not str or PAIR_ID_PATTERN.fullmatch(pair_id) is None:
        raise DistillForkError("pair id is invalid")
    if type(max_fork_updates) is not int or max_fork_updates <= 0:
        raise DistillForkError("maximum fork updates must be positive")
    parent = _clean_mapping(parent_snapshot, "parent snapshot")
    base = _clean_mapping(base_contract, "base distillation contract")
    inputs = _clean_mapping(input_cache, "input cache")
    teachers = _clean_mapping(teacher_cache, "teacher cache")
    source_value = _clean_mapping(source, "fork source")
    for value, name in (
        (parent.get("snapshot_sha256"), "snapshot"),
        (base.get("contract_sha256"), "base contract"),
        (inputs.get("payload_sha256"), "input cache"),
        (teachers.get("payload_sha256"), "teacher cache"),
        (source_value.get("source_sha256"), "fork source"),
    ):
        _require_sha256(value, name)
    parent_state = parent.get("state")
    if type(parent_state) is not dict:
        raise DistillForkError("snapshot state identity is missing")
    accumulation = base.get("config", {}).get("gradient_accumulation_steps")
    if type(accumulation) is not int or accumulation <= 0:
        raise DistillForkError("base accumulation identity differs")
    start = parent_state.get("sampler_cursor")
    end = start + max_fork_updates * accumulation
    if (
        type(start) is not int
        or start < 0
        or end >= base.get("config", {}).get("plan_samples", -1)
    ):
        raise DistillForkError("fork cache window crosses the sealed epoch")
    if teachers.get("input_cache_payload_sha256") != inputs["payload_sha256"]:
        raise DistillForkError("teacher and input cache identities differ")
    value = {
        "format": PAIR_FORMAT,
        "version": PAIR_VERSION,
        "pair_id": pair_id,
        "parent_snapshot": parent,
        "base_distillation": {
            "contract_sha256": base["contract_sha256"],
            "config_sha256": base["config_sha256"],
            "source_sha256": base["source"]["source_sha256"],
            "checkpoint_step": parent_state["step"],
            "checkpoint_examples_seen": parent_state["examples_seen"],
            "checkpoint_sampler_cursor": start,
        },
        "arms": dict(ARM_MULTIPLIERS),
        "remedy": {
            "kind": "targeted-early-pass-type-kl-multiplier",
            "early_phase": EARLY_PHASE,
            "teacher_pass_threshold": TEACHER_PASS_THRESHOLD,
            "move_must_be_legal": True,
            "build_must_be_illegal": True,
            "multiplier_argument": "dynamic-float32-identical-stablehlo",
            "base_type_coefficient_unchanged": True,
        },
        "input_cache": inputs,
        "teacher_cache": teachers,
        "training_window": {
            "start": start,
            "end_exclusive": end,
            "max_fork_updates": max_fork_updates,
            "gradient_accumulation_steps": accumulation,
            "same_rows_and_order_for_both_arms": True,
        },
        "source": source_value,
        "state_inheritance": [
            "fresh_trainable_params",
            "fresh_adam_first_moment",
            "fresh_adam_second_moment",
            "adam_count",
            "rng_key",
            "global_step",
            "examples_seen",
            "sampler_epoch",
            "sampler_cursor",
        ],
        "optimizer_reset_allowed": False,
        "sample_replay_allowed": False,
    }
    value["pair_sha256"] = identity_sha256(value)
    return value


def build_arm_contract(
    *,
    pair: Mapping[str, Any],
    arm_config: ForkConfig,
    base_contract: Mapping[str, Any],
    source: Mapping[str, Any],
    runtime: Mapping[str, Any],
) -> dict[str, Any]:
    pair_value = _clean_mapping(pair, "pair identity")
    if pair_value.get("pair_sha256") != identity_sha256(
        {k: v for k, v in pair_value.items() if k != "pair_sha256"}
    ):
        raise DistillForkError("pair digest differs")
    base = _clean_mapping(base_contract, "base distillation contract")
    source_value = _clean_mapping(source, "fork source")
    runtime_value = _clean_mapping(runtime, "fork runtime")
    value = {
        "format": CHECKPOINT.RUN_CONTRACT_FORMAT,
        "version": CHECKPOINT.RUN_CONTRACT_VERSION,
        "config": arm_config.to_dict(),
        "config_sha256": identity_sha256(arm_config.to_dict()),
        "model": base["model"],
        "data": base["data"],
        "runtime": runtime_value,
        "source": source_value,
        "fork": {
            "format": FORK_FORMAT,
            "version": FORK_VERSION,
            "arm": arm_config.arm,
            "early_pass_type_multiplier": float(
                arm_config.early_pass_type_multiplier
            ),
            "pair": pair_value,
            "base_distillation_contract_sha256": base["contract_sha256"],
            "parent_mutation_allowed": False,
            "checkpoint_rotation": "save-generation-modulo-two",
            "updates_are_additional": True,
            "global_clocks_are_inherited": True,
        },
    }
    return CHECKPOINT.bind_run_contract(value)


def validate_fork_state(
    state: DISTILL.CellRegionDistillState,
    base_config: DISTILL.DistillConfig,
    parent_snapshot: Mapping[str, Any],
    *,
    max_fork_updates: int,
    expected_fresh_parameter_count: int = DISTILL.FRESH_PARAMETER_COUNT,
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, int]:
    summary = DISTILL.validate_distill_state(
        state,
        base_config,
        expected_fresh_parameter_count=expected_fresh_parameter_count,
        metadata=metadata,
    )
    parent = _clean_mapping(parent_snapshot, "parent snapshot")
    parent_state = parent.get("state")
    if type(parent_state) is not dict:
        raise DistillForkError("parent snapshot state is missing")
    parent_step = parent_state.get("step")
    parent_examples = parent_state.get("examples_seen")
    parent_cursor = parent_state.get("sampler_cursor")
    updates = summary["step"] - parent_step
    examples = summary["examples_seen"] - parent_examples
    if (
        type(max_fork_updates) is not int
        or max_fork_updates <= 0
        or updates < 0
        or updates > max_fork_updates
        or examples != updates * base_config.gradient_accumulation_steps
        or summary["sampler_cursor"] - parent_cursor != examples
        or summary["sampler_epoch"] != parent_state.get("sampler_epoch")
        or summary["optimizer_step"] != summary["step"]
    ):
        raise DistillForkError("fork state lineage clocks differ")
    return {
        **summary,
        "parent_step": parent_step,
        "parent_examples_seen": parent_examples,
        "parent_sampler_cursor": parent_cursor,
        "fork_updates": updates,
        "fork_examples_seen": examples,
        "training_row_start": parent_cursor,
        "training_row_end_exclusive": summary["sampler_cursor"],
    }


def checkpoint_metadata(
    summary: Mapping[str, int],
    *,
    pair: Mapping[str, Any],
    arm_config: ForkConfig,
    parameter_layout: DISTILL.ParameterLayout,
) -> dict[str, Any]:
    pair_value = _clean_mapping(pair, "pair identity")
    return {
        **dict(summary),
        "pair_sha256": _require_sha256(pair_value.get("pair_sha256"), "pair digest"),
        "parent_snapshot_sha256": _require_sha256(
            pair_value["parent_snapshot"]["snapshot_sha256"],
            "parent snapshot digest",
        ),
        "arm": arm_config.arm,
        "early_pass_type_multiplier": float(
            arm_config.early_pass_type_multiplier
        ),
        "parameter_layout": parameter_layout.to_dict(),
        "optimizer_reset": False,
        "sample_replay": False,
    }


__all__ = [
    "ARM_MULTIPLIERS",
    "DistillForkError",
    "EARLY_PHASE",
    "FORK_FORMAT",
    "ForkConfig",
    "ForkLoss",
    "ForkTrainDiagnostics",
    "PREREGISTERED_EARLY_PASS_ROWS",
    "TEACHER_PASS_THRESHOLD",
    "build_arm_contract",
    "build_pair_identity",
    "canonical_json",
    "checkpoint_metadata",
    "create_parent_snapshot",
    "early_pass_eligible",
    "identity_sha256",
    "open_parent_snapshot",
    "targeted_loss_from_outputs",
    "train_step",
    "validate_fork_state",
]
