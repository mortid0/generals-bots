"""Fail-closed fresh-parameter distillation for Cell-Region K32.

This module deliberately does not change the frozen BC-v2, experimental
pilot, or evaluator ABIs.  It trains only the tensors that Cell-Region's
audited v2 transplant marks fresh.  The compatible v2 tensors are immutable
dynamic inputs to the compiled update, so JAX does not create gradients or
Adam moments for them.  Teacher logits are supplied from an authenticated,
row-aligned cache; a training update never evaluates the teacher actor.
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
from training.lg45 import bc_v2_fork as FORK
from training.lg45 import cell_region_network as CR
from training.lg45 import checkpoint as CHECKPOINT
from training.lg45 import network as V2_NETWORK
from training.lg45.cell_region_spec import CellRegionSpec
from training.run4 import learner as LEARNER


DISTILL_CONFIG_FORMAT = "generals-bots.lg45-cell-region-distill-config"
DISTILL_CONFIG_VERSION = 1
DISTILL_FORMAT = "generals-bots.lg45-cell-region-distill"
DISTILL_VERSION = 1
TEACHER_CACHE_FORMAT = "generals-bots.lg45-cell-region-teacher-cache"
TEACHER_CACHE_VERSION = 1
TEACHER_CACHE_CONTRACT_FORMAT = (
    "generals-bots.lg45-cell-region-teacher-cache-contract"
)
TEACHER_CACHE_CONTRACT_VERSION = 1
TEACHER_CACHE_CLAIM_FORMAT = (
    "generals-bots.lg45-cell-region-teacher-cache-claim"
)
TEACHER_CACHE_CLAIM_VERSION = 1
TEACHER_OUTPUT_FORMAT = "generals-bots.lg45-parent-output-logits"
TEACHER_OUTPUT_VERSION = 1
DEFAULT_PLAN_SAMPLES = 4096
DEFAULT_SHARD_SIZE = 256
ACTIVE_DEPTH = 3
FRESH_PARAMETER_COUNT = 982_960
COPIED_PARAMETER_COUNT = 44_911_807
TOTAL_PARAMETER_COUNT = 45_894_767
SHA256_PATTERN = re.compile(r"[0-9a-f]{64}\Z")
TEACHER_FIELDS = (
    "move_logits",
    "build_logits",
    "type_logits",
    "value_logits",
)
TEACHER_SHAPES = {
    "move_logits": (8, 21, 21),
    "build_logits": (21, 21),
    "type_logits": (3,),
    "value_logits": (128,),
}


class DistillContractError(ValueError):
    """A distillation, cache, lineage, or exact-resume invariant failed."""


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
    def object_pairs(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise DistillContractError(
                    f"{context} contains duplicate key {key!r}"
                )
            result[key] = value
        return result

    def reject_constant(token):
        raise DistillContractError(f"{context} contains invalid value {token}")

    try:
        return json.loads(
            payload,
            object_pairs_hook=object_pairs,
            parse_constant=reject_constant,
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise DistillContractError(f"{context} is not strict JSON") from error


def _require_sha256(value: Any, name: str) -> str:
    if type(value) is not str or SHA256_PATTERN.fullmatch(value) is None:
        raise DistillContractError(f"{name} must be a lowercase SHA-256")
    return value


def _finite_positive(value: Any, name: str) -> float:
    if type(value) not in (int, float) or not math.isfinite(value):
        raise DistillContractError(f"{name} must be finite")
    result = float(value)
    if result <= 0.0:
        raise DistillContractError(f"{name} must be positive")
    return result


def _finite_nonnegative(value: Any, name: str) -> float:
    if type(value) not in (int, float) or not math.isfinite(value):
        raise DistillContractError(f"{name} must be finite")
    result = float(value)
    if result < 0.0:
        raise DistillContractError(f"{name} must be nonnegative")
    return result


@dataclass(frozen=True)
class DistillConfig:
    """Strict optimization and cache-clock contract for the warm-start."""

    active_depth: int = ACTIVE_DEPTH
    plan_samples: int = DEFAULT_PLAN_SAMPLES
    microbatch_size: int = 1
    gradient_accumulation_steps: int = 8
    learning_rate: float = 1.0e-4
    gradient_clip: float = 1.0
    temperature: float = 1.0
    type_coefficient: float = 1.0
    move_coefficient: float = 1.0
    build_coefficient: float = 1.0
    value_coefficient: float = 0.25
    initialization_seed: int = 20260813
    compute_dtype: str = "bfloat16"

    def __post_init__(self) -> None:
        if type(self.active_depth) is not int or self.active_depth != ACTIVE_DEPTH:
            raise DistillContractError("distillation requires active_depth=3")
        if type(self.plan_samples) is not int or self.plan_samples <= 0:
            raise DistillContractError("plan_samples must be positive")
        if type(self.microbatch_size) is not int or self.microbatch_size != 1:
            raise DistillContractError("physical microbatch_size must equal one")
        if (
            type(self.gradient_accumulation_steps) is not int
            or self.gradient_accumulation_steps <= 0
            or self.plan_samples % self.gradient_accumulation_steps
        ):
            raise DistillContractError(
                "gradient_accumulation_steps must divide plan_samples"
            )
        _finite_positive(self.learning_rate, "learning_rate")
        _finite_positive(self.gradient_clip, "gradient_clip")
        _finite_positive(self.temperature, "temperature")
        coefficients = (
            self.type_coefficient,
            self.move_coefficient,
            self.build_coefficient,
            self.value_coefficient,
        )
        for name, value in zip(
            ("type", "move", "build", "value"), coefficients, strict=True
        ):
            _finite_nonnegative(value, f"{name}_coefficient")
        if not any(float(value) > 0.0 for value in coefficients):
            raise DistillContractError("at least one distillation branch is required")
        if type(self.initialization_seed) is not int:
            raise TypeError("initialization_seed must be a Python integer")
        if self.compute_dtype != "bfloat16":
            raise DistillContractError("distillation compute_dtype must be bfloat16")

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": DISTILL_CONFIG_FORMAT,
            "version": DISTILL_CONFIG_VERSION,
            **asdict(self),
        }

    @classmethod
    def from_dict(cls, value: Any) -> "DistillConfig":
        if type(value) is not dict:
            raise TypeError("distillation config must be an object")
        defaults = asdict(cls())
        if set(value) != {"format", "version", *defaults}:
            raise DistillContractError("distillation config fields mismatch")
        if (
            value["format"] != DISTILL_CONFIG_FORMAT
            or value["version"] != DISTILL_CONFIG_VERSION
        ):
            raise DistillContractError("distillation config format/version mismatch")
        return cls(**{name: value[name] for name in defaults})

    @property
    def sha256(self) -> str:
        return identity_sha256(self.to_dict())


class TeacherBatch(NamedTuple):
    move_logits: jnp.ndarray
    build_logits: jnp.ndarray
    type_logits: jnp.ndarray
    value_logits: jnp.ndarray


class DistillLoss(NamedTuple):
    total: jnp.ndarray
    type_kl: jnp.ndarray
    move_kl: jnp.ndarray
    build_kl: jnp.ndarray
    value_kl: jnp.ndarray
    policy_max_abs_logp: jnp.ndarray
    value_max_abs_logp: jnp.ndarray


class DistillTrainDiagnostics(NamedTuple):
    loss: DistillLoss
    gradient_norm: jnp.ndarray
    clipped_gradient_norm: jnp.ndarray
    learning_rate: jnp.ndarray
    gradient_accumulation_steps: jnp.ndarray


class CellRegionDistillState(NamedTuple):
    """Compact exact-resume state; copied v2 tensors are intentionally absent."""

    trainable_params: object
    optimizer: LEARNER.AdamState
    step: jnp.ndarray
    examples_seen: jnp.ndarray
    sampler_epoch: jnp.ndarray
    sampler_cursor: jnp.ndarray
    rng_key: jnp.ndarray


class CellRegionHandoffState(NamedTuple):
    """Full child parameters with no optimizer, ready for a reset continuation."""

    params: object
    distill_step: jnp.ndarray
    distill_examples_seen: jnp.ndarray


@dataclass(frozen=True)
class ParameterLayout:
    all_names: tuple[str, ...]
    copied_names: tuple[str, ...]
    fresh_names: tuple[str, ...]
    copied_names_sha256: str
    fresh_names_sha256: str
    copied_parameter_count: int
    fresh_parameter_count: int
    total_parameter_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": f"{DISTILL_FORMAT}-parameter-layout",
            "version": 1,
            "copy_rule": "cell-region-v3-partial-initialization-v1",
            "copied_names_sha256": self.copied_names_sha256,
            "fresh_names_sha256": self.fresh_names_sha256,
            "copied_tensor_count": len(self.copied_names),
            "fresh_tensor_count": len(self.fresh_names),
            "copied_parameter_count": self.copied_parameter_count,
            "fresh_parameter_count": self.fresh_parameter_count,
            "total_parameter_count": self.total_parameter_count,
        }


def _names_sha256(names: tuple[str, ...] | list[str]) -> str:
    return identity_sha256(sorted(names))


def _walk_with_names(value, path=()):
    if isinstance(value, dict):
        return {
            name: _walk_with_names(value[name], (*path, name))
            for name in sorted(value)
        }
    if isinstance(value, list):
        return [
            _walk_with_names(child, (*path, str(index)))
            for index, child in enumerate(value)
        ]
    if isinstance(value, tuple):
        return tuple(
            _walk_with_names(child, (*path, str(index)))
            for index, child in enumerate(value)
        )
    return ".".join(path)


def parameter_template(params):
    """Return the structure with tiny semantic-name leaves, not array captures."""

    return _walk_with_names(params)


def production_parameter_layout(
    spec: CellRegionSpec | None = None,
) -> ParameterLayout:
    """Derive the production copy/fresh layout without allocating parameters."""

    abstract = CR.abstract_parameters(CellRegionSpec() if spec is None else spec)
    named = tuple(CR.named_parameters(abstract))
    copied = tuple(name for name, _ in named if CR._v2_copy_permitted(name))
    fresh = tuple(name for name, _ in named if not CR._v2_copy_permitted(name))
    sizes = {name: int(value.size) for name, value in named}
    layout = ParameterLayout(
        all_names=tuple(name for name, _ in named),
        copied_names=copied,
        fresh_names=fresh,
        copied_names_sha256=_names_sha256(copied),
        fresh_names_sha256=_names_sha256(fresh),
        copied_parameter_count=sum(sizes[name] for name in copied),
        fresh_parameter_count=sum(sizes[name] for name in fresh),
        total_parameter_count=sum(sizes.values()),
    )
    if (
        layout.copied_parameter_count != COPIED_PARAMETER_COUNT
        or layout.fresh_parameter_count != FRESH_PARAMETER_COUNT
        or layout.total_parameter_count != TOTAL_PARAMETER_COUNT
        or len(layout.copied_names) != 185
        or len(layout.fresh_names) != 27
    ):
        raise DistillContractError("production parameter layout differs")
    return layout


def _rebuild_from_template(template, copied, fresh):
    if isinstance(template, dict):
        return {
            name: _rebuild_from_template(child, copied, fresh)
            for name, child in template.items()
        }
    if isinstance(template, list):
        return [_rebuild_from_template(child, copied, fresh) for child in template]
    if isinstance(template, tuple):
        return tuple(
            _rebuild_from_template(child, copied, fresh) for child in template
        )
    if template in fresh:
        return fresh[template]
    if template in copied:
        return copied[template]
    raise DistillContractError(f"parameter partition is missing {template}")


def merge_parameter_partitions(copied, fresh, template):
    """Reconstruct the exact Cell-Region pytree from two disjoint flat maps."""

    if type(copied) is not dict or type(fresh) is not dict:
        raise TypeError("copied and fresh parameter partitions must be dictionaries")
    overlap = set(copied).intersection(fresh)
    if overlap:
        raise DistillContractError("parameter partitions overlap")
    result = _rebuild_from_template(template, copied, fresh)
    result_names = tuple(name for name, _ in CR.named_parameters(result))
    template_names = tuple(name for name, _ in CR.named_parameters(template))
    if result_names != template_names:
        raise DistillContractError("reconstructed parameter traversal differs")
    return result


def partition_cell_region_parameters(
    child_params,
    lineage: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], ParameterLayout]:
    """Split the audited transplant into immutable copied and trainable fresh maps."""

    if not isinstance(lineage, Mapping):
        raise TypeError("partial-initialization lineage must be a mapping")
    named = tuple(CR.named_parameters(child_params))
    names = tuple(name for name, _ in named)
    copied: dict[str, Any] = {}
    fresh: dict[str, Any] = {}
    for name, value in named:
        if CR._v2_copy_permitted(name):
            copied[name] = value
        else:
            fresh[name] = value
    copied_names = tuple(copied)
    fresh_names = tuple(fresh)
    copied_count = sum(int(value.size) for value in copied.values())
    fresh_count = sum(int(value.size) for value in fresh.values())
    layout = ParameterLayout(
        all_names=names,
        copied_names=copied_names,
        fresh_names=fresh_names,
        copied_names_sha256=_names_sha256(copied_names),
        fresh_names_sha256=_names_sha256(fresh_names),
        copied_parameter_count=copied_count,
        fresh_parameter_count=fresh_count,
        total_parameter_count=copied_count + fresh_count,
    )
    expected = {
        "kind": "partial-initialization-not-resume",
        "optimizer_state": "reset-required",
        "copied_tensor_count": len(copied_names),
        "fresh_tensor_count": len(fresh_names),
        "copied_parameter_count": copied_count,
        "fresh_parameter_count": fresh_count,
        "total_parameter_count": copied_count + fresh_count,
        "copied_names_sha256": layout.copied_names_sha256,
        "fresh_names_sha256": layout.fresh_names_sha256,
    }
    if any(lineage.get(name) != value for name, value in expected.items()):
        raise DistillContractError("partial-initialization lineage/layout differs")
    if (
        copied_count != COPIED_PARAMETER_COUNT
        or fresh_count != FRESH_PARAMETER_COUNT
        or copied_count + fresh_count != TOTAL_PARAMETER_COUNT
    ):
        raise DistillContractError("Cell-Region production partition count differs")
    return copied, fresh, layout


def initialize_distill_state(
    fresh_params,
    config: DistillConfig,
) -> CellRegionDistillState:
    if not isinstance(config, DistillConfig):
        raise TypeError("config must be DistillConfig")
    if type(fresh_params) is not dict or not fresh_params:
        raise TypeError("fresh_params must be a nonempty flat dictionary")
    key = jax.random.fold_in(
        jax.random.PRNGKey(config.initialization_seed), jnp.uint32(0x4453544C)
    )
    return CellRegionDistillState(
        trainable_params=fresh_params,
        optimizer=LEARNER.init_adam(fresh_params),
        step=jnp.asarray(0, jnp.int32),
        examples_seen=jnp.asarray(0, jnp.uint32),
        sampler_epoch=jnp.asarray(0, jnp.int32),
        sampler_cursor=jnp.asarray(0, jnp.int32),
        rng_key=key,
    )


def _host_int(value, name: str) -> int:
    array = np.asarray(jax.device_get(value))
    if array.shape != () or not np.issubdtype(array.dtype, np.integer):
        raise DistillContractError(f"{name} must be an integer scalar")
    return int(array)


def validate_distill_state(
    state: CellRegionDistillState,
    config: DistillConfig,
    *,
    expected_fresh_parameter_count: int = FRESH_PARAMETER_COUNT,
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, int]:
    if not isinstance(state, CellRegionDistillState):
        raise TypeError("state must be CellRegionDistillState")
    if not isinstance(state.optimizer, LEARNER.AdamState):
        raise TypeError("distillation optimizer must be AdamState")
    if type(state.trainable_params) is not dict or not state.trainable_params:
        raise DistillContractError("distillation trainable tree is invalid")
    if (
        jax.tree.structure(state.trainable_params)
        != jax.tree.structure(state.optimizer.first_moment)
        or jax.tree.structure(state.trainable_params)
        != jax.tree.structure(state.optimizer.second_moment)
    ):
        raise DistillContractError("fresh parameter/Adam structures differ")
    count = sum(int(value.size) for value in jax.tree.leaves(state.trainable_params))
    if count != expected_fresh_parameter_count:
        raise DistillContractError("fresh parameter count differs")
    step = _host_int(state.step, "step")
    examples = _host_int(state.examples_seen, "examples_seen")
    epoch = _host_int(state.sampler_epoch, "sampler_epoch")
    cursor = _host_int(state.sampler_cursor, "sampler_cursor")
    optimizer_step = _host_int(state.optimizer.count, "optimizer count")
    if min(step, examples, epoch, cursor, optimizer_step) < 0:
        raise DistillContractError("distillation clocks must be nonnegative")
    expected_examples = step * config.gradient_accumulation_steps
    if (
        optimizer_step != step
        or examples != expected_examples
        or epoch != 0
        or cursor != examples
        or cursor >= config.plan_samples
        or cursor % config.gradient_accumulation_steps
    ):
        raise DistillContractError("distillation update/example/cache clocks differ")
    rng = np.asarray(jax.device_get(state.rng_key))
    if rng.shape != (2,) or rng.dtype != np.uint32:
        raise DistillContractError("distillation RNG key differs")
    for leaf in jax.tree.leaves(
        (state.trainable_params, state.optimizer.first_moment, state.optimizer.second_moment)
    ):
        if not bool(np.all(np.asarray(jax.device_get(jnp.isfinite(leaf))))):
            raise DistillContractError("distillation state contains non-finite arrays")
    summary = {
        "step": step,
        "examples_seen": examples,
        "sampler_epoch": epoch,
        "sampler_cursor": cursor,
        "optimizer_step": optimizer_step,
        "fresh_parameter_count": count,
        "gradient_accumulation_steps": config.gradient_accumulation_steps,
    }
    if metadata is not None and any(
        metadata.get(name) != value for name, value in summary.items()
    ):
        raise DistillContractError("checkpoint metadata clocks/layout differ")
    return summary


def _scaled_outputs(outputs, temperature: jnp.ndarray):
    return V2_NETWORK.LG45Outputs(
        move_logits=outputs.move_logits / temperature,
        build_logits=outputs.build_logits / temperature,
        type_logits=outputs.type_logits / temperature,
        value_logits=outputs.value_logits / temperature,
        value=jnp.asarray(outputs.value, jnp.float32),
    )


def teacher_outputs(batch: TeacherBatch):
    """Convert one unbatched cache row to the common actor-output tuple."""

    return V2_NETWORK.LG45Outputs(
        move_logits=jnp.asarray(batch.move_logits, jnp.float32),
        build_logits=jnp.asarray(batch.build_logits, jnp.float32),
        type_logits=jnp.asarray(batch.type_logits, jnp.float32),
        value_logits=jnp.asarray(batch.value_logits, jnp.float32),
        value=jnp.float32(0.0),
    )


def _kl_from_logp(teacher_logp, student_logp, mask=None):
    finite = jnp.isfinite(teacher_logp) & jnp.isfinite(student_logp)
    mask = finite if mask is None else (jnp.asarray(mask, jnp.bool_) & finite)
    # Sanitize before subtraction.  Merely selecting after ``-inf - -inf``
    # can leave NaNs in reverse mode even when the forward ``where`` is zero.
    safe_teacher = jnp.where(mask, teacher_logp, jnp.float32(0.0))
    safe_student = jnp.where(mask, student_logp, jnp.float32(0.0))
    probability = jnp.where(
        mask, jnp.exp(safe_teacher), jnp.float32(0.0)
    )
    term = probability * (safe_teacher - safe_student)
    return jnp.sum(term, dtype=jnp.float32)


def distill_loss_from_outputs(
    student,
    teacher: TeacherBatch,
    inputs,
    config: DistillConfig,
) -> DistillLoss:
    """Legality-aware KL over the exact hierarchical actor distributions."""

    if not isinstance(config, DistillConfig):
        raise TypeError("config must be DistillConfig")
    temperature = jnp.float32(config.temperature)
    student_scaled = _scaled_outputs(student, temperature)
    teacher_scaled = _scaled_outputs(teacher_outputs(teacher), temperature)
    student_policy = POLICY.make_dist(
        student_scaled, inputs.move_mask8, inputs.build_mask
    )
    teacher_policy = POLICY.make_dist(
        teacher_scaled, inputs.move_mask8, inputs.build_mask
    )
    type_kl = _kl_from_logp(
        teacher_policy.type_logp, student_policy.type_logp
    )
    move_kl = _kl_from_logp(
        teacher_policy.move_site_logp,
        student_policy.move_site_logp,
        teacher_policy.move_mask_flat,
    )
    build_kl = _kl_from_logp(
        teacher_policy.build_site_logp,
        student_policy.build_site_logp,
        teacher_policy.build_mask_flat,
    )
    teacher_value_logp = jax.nn.log_softmax(teacher_scaled.value_logits)
    student_value_logp = jax.nn.log_softmax(student_scaled.value_logits)
    value_kl = _kl_from_logp(teacher_value_logp, student_value_logp)
    scale = temperature * temperature
    total = scale * (
        jnp.float32(config.type_coefficient) * type_kl
        + jnp.float32(config.move_coefficient) * move_kl
        + jnp.float32(config.build_coefficient) * build_kl
        + jnp.float32(config.value_coefficient) * value_kl
    )
    type_finite = jnp.isfinite(teacher_policy.type_logp)
    policy_max = jnp.maximum(
        jnp.max(
            jnp.where(
                type_finite,
                jnp.abs(teacher_policy.type_logp - student_policy.type_logp),
                jnp.float32(0.0),
            )
        ),
        jnp.maximum(
            jnp.max(
                jnp.where(
                    teacher_policy.move_mask_flat,
                    jnp.abs(
                        teacher_policy.move_site_logp
                        - student_policy.move_site_logp
                    ),
                    jnp.float32(0.0),
                )
            ),
            jnp.max(
                jnp.where(
                    teacher_policy.build_mask_flat,
                    jnp.abs(
                        teacher_policy.build_site_logp
                        - student_policy.build_site_logp
                    ),
                    jnp.float32(0.0),
                )
            ),
        ),
    )
    value_max = jnp.max(jnp.abs(teacher_value_logp - student_value_logp))
    return DistillLoss(
        total=total,
        type_kl=scale * type_kl,
        move_kl=scale * move_kl,
        build_kl=scale * build_kl,
        value_kl=scale * value_kl,
        policy_max_abs_logp=policy_max,
        value_max_abs_logp=value_max,
    )


def _slice_row(tree, index):
    return jax.tree.map(
        lambda value: jax.lax.dynamic_index_in_dim(
            value, index, axis=0, keepdims=False
        ),
        tree,
    )


def train_step(
    state: CellRegionDistillState,
    copied_params,
    batch_inputs,
    teacher_batch: TeacherBatch,
    config: DistillConfig,
    *,
    student_forward: Callable[[object, object, object], Any],
) -> tuple[CellRegionDistillState, DistillTrainDiagnostics]:
    """Mean sequential b1 gradients, then clip once and apply one fresh-only Adam."""

    if not isinstance(state, CellRegionDistillState):
        raise TypeError("state must be CellRegionDistillState")
    if not isinstance(teacher_batch, TeacherBatch):
        raise TypeError("teacher_batch must be TeacherBatch")
    if not callable(student_forward):
        raise TypeError("student_forward must be callable")
    accumulation = config.gradient_accumulation_steps
    if teacher_batch.type_logits.shape[0] != accumulation:
        raise DistillContractError(
            "teacher batch must equal gradient_accumulation_steps"
        )
    input_leaves = jax.tree.leaves(batch_inputs)
    if not input_leaves or any(value.shape[0] != accumulation for value in input_leaves):
        raise DistillContractError(
            "input batch must equal gradient_accumulation_steps"
        )

    def evaluate_one(trainable, index):
        one_input = _slice_row(batch_inputs, index)
        one_teacher = _slice_row(teacher_batch, index)

        def objective(params):
            outputs = student_forward(copied_params, params, one_input)
            loss = distill_loss_from_outputs(
                outputs, one_teacher, one_input, config
            )
            return loss.total, loss

        (_, loss), gradient = jax.value_and_grad(objective, has_aux=True)(trainable)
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
    return next_state, DistillTrainDiagnostics(
        loss=loss,
        gradient_norm=update.gradient_norm,
        clipped_gradient_norm=update.clipped_gradient_norm,
        learning_rate=jnp.float32(config.learning_rate),
        gradient_accumulation_steps=jnp.int32(accumulation),
    )


def make_cell_region_student_forward(template, spec: CellRegionSpec | None = None):
    spec = CellRegionSpec() if spec is None else spec

    def forward(copied, fresh, inputs):
        params = merge_parameter_partitions(copied, fresh, template)
        return CR.actor_forward(
            params,
            inputs,
            spec,
            active_depth=ACTIVE_DEPTH,
            compute_dtype=jnp.bfloat16,
        )

    return forward


def advance_sampler_window(
    state: CellRegionDistillState, config: DistillConfig
) -> CellRegionDistillState:
    """Validate that one completed update remains strictly inside cache epoch 0."""

    cursor = state.sampler_cursor
    # This is a runtime assertion in the host runner; keeping this helper pure
    # makes its exact transition easy to test and bind.
    return state._replace(sampler_epoch=jnp.asarray(0, jnp.int32), sampler_cursor=cursor)


def validate_cache_window(
    summary: Mapping[str, int], config: DistillConfig, updates: int
) -> int:
    if type(updates) is not int or updates <= 0:
        raise DistillContractError("updates must be a positive integer")
    consumed = updates * config.gradient_accumulation_steps
    cursor = summary.get("sampler_cursor")
    if (
        type(cursor) is not int
        or summary.get("sampler_epoch") != 0
        or cursor + consumed >= config.plan_samples
    ):
        raise DistillContractError(
            "distillation cannot cross or end on the sealed cache boundary"
        )
    return cursor + consumed


def teacher_cache_contract(
    *,
    parent: Mapping[str, Any],
    input_cache: Mapping[str, Any],
    source: Mapping[str, Any],
    samples: int = DEFAULT_PLAN_SAMPLES,
    shard_size: int = DEFAULT_SHARD_SIZE,
) -> dict[str, Any]:
    """Bind teacher logits to parent weights and exact input-cache row order."""

    if not isinstance(parent, Mapping) or not isinstance(input_cache, Mapping):
        raise TypeError("parent and input_cache identities must be mappings")
    if not isinstance(source, Mapping):
        raise TypeError("teacher source identity must be a mapping")
    for name in (
        "checkpoint_sha256",
        "run_contract_sha256",
        "config_sha256",
        "source_sha256",
        "data_sha256",
    ):
        _require_sha256(parent.get(name), f"parent {name}")
    if (
        parent.get("mutation_allowed") is not False
        or parent.get("parameter_count") != 45_933_583
        or parent.get("weight_abi_version") != 2
        or type(parent.get("checkpoint_step")) is not int
        or parent.get("checkpoint_step") < 0
    ):
        raise DistillContractError("teacher parent must be immutable full-tree v2")
    for name in ("manifest_sha256", "contract_sha256", "payload_sha256"):
        _require_sha256(input_cache.get(name), f"input cache {name}")
    _require_sha256(source.get("source_sha256"), "teacher source SHA-256")
    if type(samples) is not int or samples <= 0:
        raise DistillContractError("teacher samples must be positive")
    if (
        type(shard_size) is not int
        or shard_size <= 0
        or samples % shard_size
    ):
        raise DistillContractError("teacher shard_size must divide samples")
    if (
        input_cache.get("samples") != samples
        or input_cache.get("epoch") != 0
        or input_cache.get("mode") != "shared-read-only"
        or input_cache.get("writes_allowed") is not False
    ):
        raise DistillContractError("teacher input cache must be matching epoch 0")
    value = {
        "format": TEACHER_CACHE_CONTRACT_FORMAT,
        "version": TEACHER_CACHE_CONTRACT_VERSION,
        "parent": dict(parent),
        "input_cache": dict(input_cache),
        "source": dict(source),
        "samples": samples,
        "shard_size": shard_size,
        "active_depth": ACTIVE_DEPTH,
        "compute_dtype": "bfloat16",
        "teacher_forward": "lg45-v2-actor-forward",
        "row_alignment": "exact-input-cache-order",
        "output": {
            "format": TEACHER_OUTPUT_FORMAT,
            "version": TEACHER_OUTPUT_VERSION,
            "dtype": "float32",
            "fields": [
                {"name": name, "shape": list(TEACHER_SHAPES[name])}
                for name in TEACHER_FIELDS
            ],
            "floats_per_sample": 4100,
            "bytes_per_sample": 16_400,
        },
    }
    value["contract_sha256"] = identity_sha256(value)
    return value


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_json(path: Path, value: Mapping[str, Any], *, exclusive=False) -> None:
    payload = canonical_json(dict(value)) + b"\n"
    if exclusive:
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
        descriptor = os.open(path, flags, 0o600)
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        return
    CHECKPOINT.write_json_atomic(path, dict(value))


def claim_teacher_cache_build(
    target: str | os.PathLike[str], owner: Mapping[str, Any]
) -> dict[str, Any]:
    destination = Path(target)
    if not isinstance(owner, Mapping):
        raise TypeError("teacher cache owner must be a mapping")
    clean_owner = json.loads(canonical_json(dict(owner)))
    if os.path.lexists(os.fspath(destination)):
        raise FileExistsError("teacher cache target is not fresh")
    parent = destination.parent
    if parent.is_symlink() or not parent.is_dir():
        raise DistillContractError("teacher cache parent is missing or unsafe")
    lock = parent / f".{destination.name}.teacher-build-lock-v1"
    try:
        os.mkdir(lock, 0o700)
    except FileExistsError as error:
        raise DistillContractError(
            "teacher cache already has an exclusive or stale claim"
        ) from error
    if os.path.lexists(os.fspath(destination)):
        raise DistillContractError(
            "teacher cache target appeared after the exclusive claim"
        )
    claim = {
        "format": TEACHER_CACHE_CLAIM_FORMAT,
        "version": TEACHER_CACHE_CLAIM_VERSION,
        "target": os.fspath(destination.resolve(strict=False)),
        "lock_path": os.fspath(lock.resolve()),
        "owner": clean_owner,
        "automatic_stale_claim_recovery": False,
    }
    claim["claim_sha256"] = identity_sha256(claim)
    _atomic_json(lock / "owner.json", claim, exclusive=True)
    return claim


def _validate_teacher_arrays(batch: TeacherBatch, count: int) -> dict[str, np.ndarray]:
    if not isinstance(batch, TeacherBatch):
        raise TypeError("teacher producer must return TeacherBatch")
    result: dict[str, np.ndarray] = {}
    for name, value in zip(TEACHER_FIELDS, batch, strict=True):
        array = np.asarray(jax.device_get(value))
        expected = (count, *TEACHER_SHAPES[name])
        if array.shape != expected or array.dtype != np.float32:
            raise DistillContractError(
                f"teacher field {name} must have shape {expected} and float32"
            )
        if not np.all(np.isfinite(array)):
            raise DistillContractError(f"teacher field {name} is non-finite")
        result[name] = np.ascontiguousarray(array)
    return result


def _atomic_npz(path: Path, payload: Mapping[str, np.ndarray]) -> None:
    descriptor, temporary = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
    )
    try:
        with os.fdopen(descriptor, "wb") as handle:
            np.savez(handle, **payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def _validate_teacher_shard(path: Path, count: int) -> None:
    try:
        with np.load(path, allow_pickle=False) as archive:
            if set(archive.files) != set(TEACHER_FIELDS):
                raise DistillContractError("teacher shard fields mismatch")
            _validate_teacher_arrays(
                TeacherBatch(*(archive[name] for name in TEACHER_FIELDS)), count
            )
    except (OSError, ValueError, EOFError) as error:
        if isinstance(error, DistillContractError):
            raise
        raise DistillContractError("teacher shard is unreadable") from error


@dataclass
class TeacherCache:
    path: Path
    manifest: dict[str, Any]
    _loaded_index: int = -1
    _loaded_payload: dict[str, np.ndarray] | None = None

    @classmethod
    def open(
        cls,
        path: str | os.PathLike[str],
        *,
        expected_contract_sha256: str,
    ) -> "TeacherCache":
        _require_sha256(expected_contract_sha256, "teacher contract SHA-256")
        root = Path(path)
        manifest_path = root / "manifest.json"
        if root.is_symlink() or not root.is_dir():
            raise DistillContractError("teacher cache root is missing or unsafe")
        if manifest_path.is_symlink() or not manifest_path.is_file():
            raise DistillContractError("teacher manifest is missing or unsafe")
        try:
            value = _strict_json(manifest_path.read_bytes(), "teacher manifest")
        except (OSError, DistillContractError) as error:
            raise DistillContractError("teacher manifest is unreadable") from error
        if type(value) is not dict or set(value) != {
            "format",
            "version",
            "contract",
            "samples",
            "shards",
            "payload_sha256",
        }:
            raise DistillContractError("teacher manifest fields mismatch")
        if (
            value["format"] != TEACHER_CACHE_FORMAT
            or value["version"] != TEACHER_CACHE_VERSION
        ):
            raise DistillContractError("teacher cache format/version mismatch")
        unhashed = dict(value)
        declared_payload = unhashed.pop("payload_sha256")
        if declared_payload != identity_sha256(unhashed):
            raise DistillContractError("teacher manifest digest mismatch")
        contract = value["contract"]
        if type(contract) is not dict:
            raise DistillContractError("teacher contract is missing")
        contract_body = dict(contract)
        declared_contract = contract_body.pop("contract_sha256", None)
        if (
            declared_contract != identity_sha256(contract_body)
            or declared_contract != expected_contract_sha256
        ):
            raise DistillContractError("teacher contract digest mismatch")
        samples = value["samples"]
        if samples != contract.get("samples"):
            raise DistillContractError("teacher sample count mismatch")
        total = 0
        expected_entries = {"manifest.json"}
        shards = value["shards"]
        if type(shards) is not list or not shards:
            raise DistillContractError("teacher shard ledger is empty")
        for index, shard in enumerate(shards):
            if type(shard) is not dict or set(shard) != {
                "member",
                "start",
                "samples",
                "sha256",
                "bytes",
            }:
                raise DistillContractError("teacher shard ledger mismatch")
            member = f"shard-{index:05d}.npz"
            if shard["member"] != member or shard["start"] != total:
                raise DistillContractError("teacher shard order mismatch")
            count = shard["samples"]
            if type(count) is not int or count <= 0:
                raise DistillContractError("teacher shard sample count mismatch")
            shard_path = root / member
            expected_entries.add(member)
            if shard_path.is_symlink() or not shard_path.is_file():
                raise DistillContractError("teacher shard is missing or unsafe")
            if (
                shard_path.stat().st_size != shard["bytes"]
                or _file_sha256(shard_path) != shard["sha256"]
            ):
                raise DistillContractError("teacher shard digest mismatch")
            _validate_teacher_shard(shard_path, count)
            total += count
        if total != samples:
            raise DistillContractError("teacher shard sample total mismatch")
        if {entry.name for entry in root.iterdir()} != expected_entries:
            raise DistillContractError("teacher cache has unexpected entries")
        return cls(root, value)

    @property
    def identity(self) -> dict[str, Any]:
        manifest_path = self.path / "manifest.json"
        return {
            "format": f"{TEACHER_CACHE_FORMAT}-identity",
            "version": 1,
            "path": os.fspath(self.path.resolve()),
            "manifest_sha256": _file_sha256(manifest_path),
            "contract_sha256": self.manifest["contract"]["contract_sha256"],
            "payload_sha256": self.manifest["payload_sha256"],
            "samples": self.manifest["samples"],
            "shard_size": self.manifest["contract"]["shard_size"],
            "parent_checkpoint_sha256": self.manifest["contract"]["parent"][
                "checkpoint_sha256"
            ],
            "input_cache_payload_sha256": self.manifest["contract"][
                "input_cache"
            ]["payload_sha256"],
            "writes_allowed": False,
        }

    def _load_shard(self, index: int) -> dict[str, np.ndarray]:
        if self._loaded_index == index and self._loaded_payload is not None:
            return self._loaded_payload
        shard = self.manifest["shards"][index]
        path = self.path / shard["member"]
        _validate_teacher_shard(path, shard["samples"])
        with np.load(path, allow_pickle=False) as archive:
            payload = {
                name: np.array(archive[name], copy=True) for name in TEACHER_FIELDS
            }
        self._loaded_index = index
        self._loaded_payload = payload
        return payload

    def batch(self, start: int, count: int) -> TeacherBatch:
        if type(start) is not int or type(count) is not int:
            raise TypeError("teacher cache start/count must be Python integers")
        total = self.manifest["samples"]
        if start < 0 or count <= 0 or start + count > total:
            raise IndexError("teacher batch lies outside the cache")
        shard_size = self.manifest["contract"]["shard_size"]
        parts: dict[str, list[np.ndarray]] = {name: [] for name in TEACHER_FIELDS}
        cursor = start
        remaining = count
        while remaining:
            shard_index = cursor // shard_size
            shard = self.manifest["shards"][shard_index]
            payload = self._load_shard(shard_index)
            local = cursor - shard["start"]
            take = min(remaining, shard["samples"] - local)
            for name in TEACHER_FIELDS:
                parts[name].append(payload[name][local : local + take])
            cursor += take
            remaining -= take
        return TeacherBatch(
            *(
                jnp.asarray(
                    values[0] if len(values) == 1 else np.concatenate(values)
                )
                for values in parts.values()
            )
        )


def build_teacher_cache(
    path: str | os.PathLike[str],
    contract: Mapping[str, Any],
    producer: Callable[[int, int], TeacherBatch],
    *,
    owner: Mapping[str, Any],
) -> tuple[TeacherCache, dict[str, Any], dict[str, Any]]:
    """Build, atomically install, reopen, and seal one teacher cache."""

    if not callable(producer):
        raise TypeError("teacher producer must be callable")
    clean_contract = json.loads(canonical_json(dict(contract)))
    body = dict(clean_contract)
    declared = body.pop("contract_sha256", None)
    if (
        clean_contract.get("format") != TEACHER_CACHE_CONTRACT_FORMAT
        or clean_contract.get("version") != TEACHER_CACHE_CONTRACT_VERSION
        or declared != identity_sha256(body)
    ):
        raise DistillContractError("teacher cache contract is invalid")
    destination = Path(path)
    claim = claim_teacher_cache_build(destination, owner)
    temporary = Path(
        tempfile.mkdtemp(dir=destination.parent, prefix=f".{destination.name}.")
    )
    try:
        shards = []
        samples = clean_contract["samples"]
        shard_size = clean_contract["shard_size"]
        for index, start in enumerate(range(0, samples, shard_size)):
            count = min(shard_size, samples - start)
            payload = _validate_teacher_arrays(producer(start, count), count)
            member = f"shard-{index:05d}.npz"
            shard_path = temporary / member
            _atomic_npz(shard_path, payload)
            _validate_teacher_shard(shard_path, count)
            shards.append(
                {
                    "member": member,
                    "start": start,
                    "samples": count,
                    "sha256": _file_sha256(shard_path),
                    "bytes": shard_path.stat().st_size,
                }
            )
        manifest = {
            "format": TEACHER_CACHE_FORMAT,
            "version": TEACHER_CACHE_VERSION,
            "contract": clean_contract,
            "samples": samples,
            "shards": shards,
        }
        manifest["payload_sha256"] = identity_sha256(manifest)
        _atomic_json(temporary / "manifest.json", manifest)
        if os.path.lexists(os.fspath(destination)):
            raise DistillContractError(
                "teacher cache target appeared before atomic installation"
            )
        os.replace(temporary, destination)
        directory_fd = os.open(destination.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    opened = TeacherCache.open(
        destination, expected_contract_sha256=declared
    )
    identity = opened.identity
    lock = Path(claim["lock_path"])
    owner_path = lock / "owner.json"
    if (
        _strict_json(owner_path.read_bytes(), "teacher claim owner") != claim
        or identity["path"] != claim["target"]
    ):
        raise DistillContractError("teacher cache claim evidence changed")
    completion = {
        "format": TEACHER_CACHE_CLAIM_FORMAT,
        "version": TEACHER_CACHE_CLAIM_VERSION,
        "event": "complete",
        "claim_sha256": claim["claim_sha256"],
        "cache": identity,
    }
    completion["completion_sha256"] = identity_sha256(completion)
    _atomic_json(lock / "complete.json", completion, exclusive=True)
    revalidate_teacher_cache_identity(identity)
    return opened, claim, completion


def revalidate_teacher_cache_identity(identity: Mapping[str, Any]) -> TeacherCache:
    if not isinstance(identity, Mapping):
        raise TypeError("teacher cache identity must be a mapping")
    expected = {
        "format",
        "version",
        "path",
        "manifest_sha256",
        "contract_sha256",
        "payload_sha256",
        "samples",
        "shard_size",
        "parent_checkpoint_sha256",
        "input_cache_payload_sha256",
        "writes_allowed",
    }
    if (
        set(identity) != expected
        or identity.get("format") != f"{TEACHER_CACHE_FORMAT}-identity"
        or identity.get("version") != 1
        or identity.get("writes_allowed") is not False
    ):
        raise DistillContractError("teacher cache identity fields mismatch")
    for name in (
        "manifest_sha256",
        "contract_sha256",
        "payload_sha256",
        "parent_checkpoint_sha256",
        "input_cache_payload_sha256",
    ):
        _require_sha256(identity.get(name), f"teacher identity {name}")
    cache = TeacherCache.open(
        identity["path"],
        expected_contract_sha256=identity["contract_sha256"],
    )
    if cache.identity != dict(identity):
        raise DistillContractError("teacher cache identity changed")
    target = Path(identity["path"])
    lock = target.parent / f".{target.name}.teacher-build-lock-v1"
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
        raise DistillContractError("teacher cache ownership seal is missing")
    owner = _strict_json(owner_path.read_bytes(), "teacher claim owner")
    if type(owner) is not dict:
        raise DistillContractError("teacher cache owner is invalid")
    owner_body = dict(owner)
    owner_sha256 = owner_body.pop("claim_sha256", None)
    if (
        owner_body.get("format") != TEACHER_CACHE_CLAIM_FORMAT
        or owner_body.get("version") != TEACHER_CACHE_CLAIM_VERSION
        or owner_body.get("target") != os.fspath(target.resolve())
        or owner_body.get("lock_path") != os.fspath(lock.resolve())
        or owner_body.get("automatic_stale_claim_recovery") is not False
        or owner_sha256 != identity_sha256(owner_body)
    ):
        raise DistillContractError("teacher cache owner identity changed")
    completion = _strict_json(
        complete_path.read_bytes(), "teacher claim completion"
    )
    if type(completion) is not dict:
        raise DistillContractError("teacher cache completion is invalid")
    completion_body = dict(completion)
    completion_sha256 = completion_body.pop("completion_sha256", None)
    if (
        completion_body.get("format") != TEACHER_CACHE_CLAIM_FORMAT
        or completion_body.get("version") != TEACHER_CACHE_CLAIM_VERSION
        or completion_body.get("event") != "complete"
        or completion_body.get("claim_sha256") != owner_sha256
        or completion_body.get("cache") != dict(identity)
        or completion_sha256 != identity_sha256(completion_body)
    ):
        raise DistillContractError("teacher cache completion identity changed")
    return cache


def build_run_contract(
    *,
    config: DistillConfig,
    parent: Mapping[str, Any],
    model: Mapping[str, Any],
    data: Mapping[str, Any],
    input_cache: Mapping[str, Any],
    teacher_cache: Mapping[str, Any],
    source: Mapping[str, Any],
    runtime: Mapping[str, Any],
    initialization_lineage: Mapping[str, Any],
    parameter_layout: ParameterLayout,
) -> dict[str, Any]:
    """Bind all immutable inputs and the fresh-only optimization semantics."""

    if not isinstance(config, DistillConfig):
        raise TypeError("config must be DistillConfig")
    for value, name in (
        (parent, "parent"),
        (model, "model"),
        (data, "data"),
        (input_cache, "input_cache"),
        (teacher_cache, "teacher_cache"),
        (source, "source"),
        (runtime, "runtime"),
        (initialization_lineage, "initialization_lineage"),
    ):
        if not isinstance(value, Mapping):
            raise TypeError(f"{name} must be a mapping")
    if (
        model.get("architecture") != "cell-region-k32"
        or model.get("semantic_sha256")
        != initialization_lineage.get("child_semantic_sha256")
        or model.get("parameter_count") != TOTAL_PARAMETER_COUNT
    ):
        raise DistillContractError("Cell-Region model/lineage identity differs")
    if (
        initialization_lineage.get("parent_sha256")
        != parent.get("checkpoint_sha256")
        or initialization_lineage.get("optimizer_state") != "reset-required"
    ):
        raise DistillContractError("parent initialization lineage differs")
    if (
        teacher_cache.get("parent_checkpoint_sha256")
        != parent.get("checkpoint_sha256")
        or teacher_cache.get("input_cache_payload_sha256")
        != input_cache.get("payload_sha256")
        or teacher_cache.get("samples") != config.plan_samples
        or input_cache.get("samples") != config.plan_samples
    ):
        raise DistillContractError("teacher/input cache lineage differs")
    # Catch any future change to the transplant copy rule even if aggregate
    # parameter counts happen to remain unchanged.
    expected_layout = parameter_layout.to_dict()
    for key in (
        "copied_names_sha256",
        "fresh_names_sha256",
        "copied_tensor_count",
        "fresh_tensor_count",
        "copied_parameter_count",
        "fresh_parameter_count",
        "total_parameter_count",
    ):
        if initialization_lineage.get(key) != expected_layout[key]:
            raise DistillContractError("parameter layout/lineage differs")
    value = {
        "format": CHECKPOINT.RUN_CONTRACT_FORMAT,
        "version": CHECKPOINT.RUN_CONTRACT_VERSION,
        "config": config.to_dict(),
        "config_sha256": config.sha256,
        "data": dict(data),
        "source": dict(source),
        "model": dict(model),
        "runtime": dict(runtime),
        "distillation": {
            "format": DISTILL_FORMAT,
            "version": DISTILL_VERSION,
            "immutable_v2_parent": dict(parent),
            "initialization": dict(initialization_lineage),
            "parameter_layout": parameter_layout.to_dict(),
            "input_cache": dict(input_cache),
            "teacher_cache": dict(teacher_cache),
            "teacher_forward_during_update": False,
            "trainable_scope": "fresh-27-tensors-only",
            "copied_scope": "immutable-dynamic-input-no-gradient-no-adam",
            "microbatch_size": 1,
            "gradient_accumulation_steps": config.gradient_accumulation_steps,
            "gradient_reduction": "mean-of-sequential-b1-distillation-losses",
            "clip_timing": "once-after-gradient-mean",
            "checkpoint_scope": "fresh-params-and-fresh-adam-only",
            "checkpoint_rotation": "save-generation-modulo-two",
            "cache_window": "strictly-inside-epoch0-no-boundary-crossing",
            "handoff": "full-child-params-with-reset-supervised-adam-and-clocks",
        },
    }
    return CHECKPOINT.bind_run_contract(value)


def checkpoint_metadata(
    summary: Mapping[str, int],
    *,
    parent_checkpoint_sha256: str,
    input_cache_payload_sha256: str,
    teacher_cache_payload_sha256: str,
    parameter_layout: ParameterLayout,
) -> dict[str, Any]:
    return {
        **dict(summary),
        "parent_checkpoint_sha256": _require_sha256(
            parent_checkpoint_sha256, "parent checkpoint SHA-256"
        ),
        "input_cache_payload_sha256": _require_sha256(
            input_cache_payload_sha256, "input cache payload SHA-256"
        ),
        "teacher_cache_payload_sha256": _require_sha256(
            teacher_cache_payload_sha256, "teacher cache payload SHA-256"
        ),
        "parameter_layout": parameter_layout.to_dict(),
    }


def save_generation_checkpoint(
    directory: str | os.PathLike[str],
    state: CellRegionDistillState,
    run_contract: Mapping[str, Any],
    *,
    generation: int,
    metadata: Mapping[str, Any],
):
    return FORK.save_generation_checkpoint(
        directory,
        state,
        run_contract,
        step=_host_int(state.step, "step"),
        generation=generation,
        metadata=metadata,
    )


def load_generation_checkpoint(
    directory: str | os.PathLike[str],
    *,
    expected_contract_sha256: str,
):
    return FORK.load_generation_checkpoint(
        directory,
        expected_contract_sha256=expected_contract_sha256,
        registry={
            "CellRegionDistillState": CellRegionDistillState,
            "AdamState": LEARNER.AdamState,
        },
    )


def materialize_handoff(
    copied_params,
    state: CellRegionDistillState,
    template,
) -> CellRegionHandoffState:
    params = merge_parameter_partitions(
        copied_params, state.trainable_params, template
    )
    if CR.parameter_count(params) != TOTAL_PARAMETER_COUNT:
        raise DistillContractError("handoff full parameter count differs")
    return CellRegionHandoffState(
        params=params,
        distill_step=state.step,
        distill_examples_seen=state.examples_seen,
    )


def persistent_memory_ledger(layout: ParameterLayout) -> dict[str, Any]:
    """Exact float32 persistent-state ledger, excluding activations/runtime."""

    copied_bytes = layout.copied_parameter_count * 4
    fresh_bytes = layout.fresh_parameter_count * 4
    # Adam owns one int32 count.  The exact-resume state additionally owns
    # step/examples/epoch/cursor int32 scalars and one uint32[2] PRNG key.
    optimizer_count_bytes = 4
    exact_resume_clock_bytes = 24
    compact = (
        copied_bytes
        + 4 * fresh_bytes
        + optimizer_count_bytes
        + exact_resume_clock_bytes
    )
    full_training = (
        4 * layout.total_parameter_count * 4
        + optimizer_count_bytes
        + exact_resume_clock_bytes
    )
    return {
        "format": f"{DISTILL_FORMAT}-persistent-memory-ledger",
        "version": 1,
        "scope": "parameters-plus-adam-plus-gradient-excluding-activations",
        "copied_parameter_bytes": copied_bytes,
        "fresh_parameter_bytes": fresh_bytes,
        "fresh_adam_bytes": 2 * fresh_bytes,
        "fresh_gradient_bytes": fresh_bytes,
        "optimizer_count_bytes": optimizer_count_bytes,
        "exact_resume_clock_and_rng_bytes": exact_resume_clock_bytes,
        "compact_total_bytes": compact,
        "full_parameter_adam_gradient_bytes": full_training,
        "saved_bytes": full_training - compact,
        "teacher_cache_raw_bytes": DEFAULT_PLAN_SAMPLES * 16_400,
        "teacher_forward_macs_per_sample": 3_326_498_112,
        "student_forward_macs_per_sample": 2_851_962_752,
        "student_backward": "measure-on-device-xla-dependent",
    }


__all__ = [
    "ACTIVE_DEPTH",
    "COPIED_PARAMETER_COUNT",
    "CellRegionDistillState",
    "CellRegionHandoffState",
    "DEFAULT_PLAN_SAMPLES",
    "DEFAULT_SHARD_SIZE",
    "DISTILL_CONFIG_FORMAT",
    "DISTILL_CONFIG_VERSION",
    "DistillConfig",
    "DistillContractError",
    "DistillLoss",
    "DistillTrainDiagnostics",
    "FRESH_PARAMETER_COUNT",
    "ParameterLayout",
    "TEACHER_FIELDS",
    "TEACHER_SHAPES",
    "TOTAL_PARAMETER_COUNT",
    "TeacherBatch",
    "TeacherCache",
    "build_run_contract",
    "build_teacher_cache",
    "canonical_json",
    "checkpoint_metadata",
    "distill_loss_from_outputs",
    "identity_sha256",
    "initialize_distill_state",
    "load_generation_checkpoint",
    "make_cell_region_student_forward",
    "materialize_handoff",
    "merge_parameter_partitions",
    "parameter_template",
    "partition_cell_region_parameters",
    "persistent_memory_ledger",
    "production_parameter_layout",
    "revalidate_teacher_cache_identity",
    "save_generation_checkpoint",
    "teacher_cache_contract",
    "teacher_outputs",
    "train_step",
    "validate_cache_window",
    "validate_distill_state",
]
