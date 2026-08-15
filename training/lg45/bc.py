"""Separated-loss supervised bootstrap for the full-tree LG-45 actor.

Every state owns the complete 11-block parameter and Adam trees.  During the
first bootstrap phase ``active_depth=3`` merely selects the forward prefix;
it never creates a shallow checkpoint or a different model identity.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp

from training import policy as P
from training.lg45 import network as N
from training.lg45.replay import BCBatch
from training.lg45.spec import DEFAULT_SPEC, LG45Spec
from training.run4 import learner as L


CONFIG_FORMAT = "generals-bots.lg45-bc-config"
CONFIG_VERSION = 1
FRESH_ACTIVE_DEPTH = 3


def _finite(name: str, value: Any) -> float:
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return float(value)


@dataclass(frozen=True)
class BCConfig:
    """Strict, JSON-representable bootstrap optimization contract."""

    full_blocks: int = 11
    active_depth: int = FRESH_ACTIVE_DEPTH
    batch_size: int = 8
    plan_samples: int = 4096
    learning_rate: float = 1.0e-4
    gradient_clip: float = 1.0
    type_coefficient: float = 1.0
    move_coefficient: float = 1.0
    build_coefficient: float = 1.0
    value_coefficient: float = 0.25
    value_sigma: float = 0.04
    build_fraction: float = 0.01
    augment_d4: bool = True
    seed: int = 20260813
    teacher_weight: float = 0.0

    def __post_init__(self) -> None:
        if type(self.full_blocks) is not int or self.full_blocks != 11:
            raise ValueError("LG-45 BC checkpoints require full_blocks=11")
        if type(self.active_depth) is not int or self.active_depth not in (3, 7, 9, 11):
            raise ValueError("active_depth must be one of 3, 7, 9, or 11")
        if type(self.batch_size) is not int or self.batch_size <= 0:
            raise ValueError("batch_size must be a positive integer")
        if type(self.plan_samples) is not int or self.plan_samples <= 0:
            raise ValueError("plan_samples must be a positive integer")
        if self.plan_samples % self.batch_size:
            raise ValueError("plan_samples must be divisible by batch_size")
        for name in (
            "learning_rate",
            "gradient_clip",
            "type_coefficient",
            "move_coefficient",
            "build_coefficient",
            "value_coefficient",
            "value_sigma",
            "build_fraction",
            "teacher_weight",
        ):
            value = _finite(name, getattr(self, name))
            if value < 0.0:
                raise ValueError(f"{name} must be nonnegative")
        if self.learning_rate <= 0.0 or self.gradient_clip <= 0.0:
            raise ValueError("learning_rate and gradient_clip must be positive")
        if self.value_sigma <= 0.0:
            raise ValueError("value_sigma must be positive")
        if self.build_fraction > 1.0:
            raise ValueError("build_fraction must lie in [0, 1]")
        if self.teacher_weight != 0.0:
            raise ValueError("legacy teacher support is intentionally zero in bootstrap v1")
        if type(self.augment_d4) is not bool or type(self.seed) is not int:
            raise TypeError("augment_d4 must be bool and seed must be int")

    def to_dict(self) -> dict[str, Any]:
        return {"format": CONFIG_FORMAT, "version": CONFIG_VERSION, **asdict(self)}

    @classmethod
    def from_dict(cls, value: Any) -> "BCConfig":
        if type(value) is not dict:
            raise TypeError("BC config must be an object")
        expected = {"format", "version", *asdict(cls()).keys()}
        if set(value) != expected:
            raise ValueError("BC config fields mismatch")
        if value["format"] != CONFIG_FORMAT or value["version"] != CONFIG_VERSION:
            raise ValueError("BC config format/version mismatch")
        kwargs = {key: value[key] for key in asdict(cls())}
        return cls(**kwargs)

    @property
    def sha256(self) -> str:
        payload = json.dumps(
            self.to_dict(), allow_nan=False, separators=(",", ":"), sort_keys=True
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()


class BCLoss(NamedTuple):
    total: jnp.ndarray
    type: jnp.ndarray
    move: jnp.ndarray
    build: jnp.ndarray
    value: jnp.ndarray
    type_accuracy: jnp.ndarray
    move_accuracy: jnp.ndarray
    build_accuracy: jnp.ndarray
    move_count: jnp.ndarray
    build_count: jnp.ndarray
    pass_count: jnp.ndarray
    illegal_count: jnp.ndarray


class BCTrainState(NamedTuple):
    """Exact-resume state for one full 11-block parameter tree."""

    params: object
    optimizer: L.AdamState
    step: jnp.ndarray
    examples_seen: jnp.ndarray
    sampler_epoch: jnp.ndarray
    sampler_cursor: jnp.ndarray
    rng_key: jnp.ndarray


class TrainDiagnostics(NamedTuple):
    loss: BCLoss
    gradient_norm: jnp.ndarray
    clipped_gradient_norm: jnp.ndarray
    learning_rate: jnp.ndarray


def _masked_mean(values: jnp.ndarray, mask: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
    mask = jnp.asarray(mask, jnp.bool_)
    values = jnp.asarray(values, jnp.float32)
    count = jnp.sum(mask.astype(jnp.int32))
    total = jnp.sum(jnp.where(mask, values, jnp.float32(0.0)), dtype=jnp.float32)
    return total / jnp.maximum(count.astype(jnp.float32), 1.0), count


def loss_from_outputs(outputs, batch: BCBatch, config: BCConfig) -> BCLoss:
    """Compute branch-normalized losses from already-batched actor outputs."""

    if not isinstance(batch, BCBatch):
        raise TypeError("batch must be an LG-45 BCBatch")
    if not isinstance(config, BCConfig):
        raise TypeError("config must be BCConfig")
    actions = jnp.asarray(batch.actions, jnp.int32)
    if actions.ndim != 2 or actions.shape[1] != P.ACTION_SIZE:
        raise ValueError("BC actions must have shape (B, 5)")

    def score_one(output, move_mask8, build_mask, action):
        dist = P.make_dist(output, move_mask8, build_mask)
        decoded = P.decode_action(action, output.build_logits.shape[0], output.build_logits.shape[1])
        safe_type = jnp.clip(decoded.action_type, 0, len(P.TYPE_NAMES) - 1)
        safe_move = jnp.clip(decoded.conditional_index, 0, dist.move_site_logp.size - 1)
        safe_build = jnp.clip(decoded.conditional_index, 0, dist.build_site_logp.size - 1)
        is_move = decoded.action_type == P.TYPE_MOVE
        is_build = decoded.action_type == P.TYPE_BUILD
        is_pass = decoded.action_type == P.TYPE_PASS
        legal = decoded.valid & (
            (is_move & dist.move_mask_flat[safe_move])
            | (is_build & dist.build_mask_flat[safe_build])
            | is_pass
        )
        type_nll = -dist.type_logp[safe_type]
        move_nll = -dist.move_site_logp[safe_move]
        build_nll = -dist.build_site_logp[safe_build]
        type_correct = jnp.argmax(dist.type_logp) == decoded.action_type
        move_correct = jnp.argmax(dist.move_site_logp) == safe_move
        build_correct = jnp.argmax(dist.build_site_logp) == safe_build
        return (
            type_nll,
            move_nll,
            build_nll,
            is_move,
            is_build,
            is_pass,
            legal,
            type_correct,
            move_correct,
            build_correct,
        )

    scored = jax.vmap(score_one)(
        outputs, batch.inputs.move_mask8, batch.inputs.build_mask, actions
    )
    (
        type_nll,
        move_nll,
        build_nll,
        is_move,
        is_build,
        is_pass,
        legal,
        type_correct,
        move_correct,
        build_correct,
    ) = scored
    type_loss = jnp.mean(type_nll, dtype=jnp.float32)
    move_loss, move_count = _masked_mean(move_nll, is_move)
    build_loss, build_count = _masked_mean(build_nll, is_build)
    value_losses = L.hl_gauss_cross_entropy(
        outputs.value_logits,
        batch.outcomes,
        num_bins=outputs.value_logits.shape[-1],
        value_min=-1.0,
        value_max=1.0,
        sigma=config.value_sigma,
    )
    value_loss = jnp.mean(value_losses, dtype=jnp.float32)
    type_accuracy = jnp.mean(type_correct.astype(jnp.float32), dtype=jnp.float32)
    move_accuracy, _ = _masked_mean(move_correct.astype(jnp.float32), is_move)
    build_accuracy, _ = _masked_mean(build_correct.astype(jnp.float32), is_build)
    pass_count = jnp.sum(is_pass.astype(jnp.int32))
    illegal_count = jnp.sum((~legal).astype(jnp.int32))
    total = (
        jnp.float32(config.type_coefficient) * type_loss
        + jnp.float32(config.move_coefficient) * move_loss
        + jnp.float32(config.build_coefficient) * build_loss
        + jnp.float32(config.value_coefficient) * value_loss
    )
    return BCLoss(
        total=total,
        type=type_loss,
        move=move_loss,
        build=build_loss,
        value=value_loss,
        type_accuracy=type_accuracy,
        move_accuracy=move_accuracy,
        build_accuracy=build_accuracy,
        move_count=move_count,
        build_count=build_count,
        pass_count=pass_count,
        illegal_count=illegal_count,
    )


def batch_loss(
    params,
    batch: BCBatch,
    config: BCConfig,
    spec: LG45Spec = DEFAULT_SPEC,
) -> BCLoss:
    """Run the configured active prefix while retaining the full parameter tree."""

    if config.full_blocks != spec.global_blocks:
        raise ValueError("BC full_blocks does not match the LG-45 model contract")

    def forward_one(inputs):
        return N.actor_forward(
            params,
            inputs,
            spec,
            active_depth=config.active_depth,
            compute_dtype=jnp.bfloat16,
        )

    outputs = jax.vmap(forward_one)(batch.inputs)
    return loss_from_outputs(outputs, batch, config)


def init_state(
    key,
    config: BCConfig,
    spec: LG45Spec = DEFAULT_SPEC,
    *,
    require_fresh_depth: bool = True,
) -> BCTrainState:
    """Initialize all 11 blocks randomly; optionally enforce fresh depth three."""

    if not isinstance(config, BCConfig):
        raise TypeError("config must be BCConfig")
    if require_fresh_depth and config.active_depth != FRESH_ACTIVE_DEPTH:
        raise ValueError("a fresh LG-45 bootstrap must start with active_depth=3")
    if config.full_blocks != spec.global_blocks or spec.global_blocks != 11:
        raise ValueError("fresh bootstrap requires the full 11-block LG-45 topology")
    params = N.init_actor(key, spec)
    count = N.parameter_count(params)
    expected = spec.parameter_count()
    if count != expected:
        raise ValueError(
            f"initialized full-tree parameter count {count} does not match {expected}"
        )
    optimizer = L.init_adam(params)
    return BCTrainState(
        params=params,
        optimizer=optimizer,
        step=jnp.asarray(0, jnp.int32),
        examples_seen=jnp.asarray(0, jnp.uint32),
        sampler_epoch=jnp.asarray(0, jnp.int32),
        sampler_cursor=jnp.asarray(0, jnp.int32),
        rng_key=jax.random.fold_in(key, jnp.uint32(0x4243)),
    )


def train_step(
    state: BCTrainState,
    batch: BCBatch,
    config: BCConfig,
    spec: LG45Spec = DEFAULT_SPEC,
) -> tuple[BCTrainState, TrainDiagnostics]:
    """Apply one globally clipped Adam step to the active-depth objective."""

    if not isinstance(state, BCTrainState):
        raise TypeError("state must be BCTrainState")
    def loss_fn(params):
        diagnostics = batch_loss(params, batch, config, spec)
        return diagnostics.total, diagnostics

    (_, loss), gradients = jax.value_and_grad(loss_fn, has_aux=True)(state.params)
    update = L.adam_step(
        state.params,
        gradients,
        state.optimizer,
        jnp.float32(config.learning_rate),
        max_gradient_norm=config.gradient_clip,
    )
    batch_size = batch.actions.shape[0]
    next_state = state._replace(
        params=update.params,
        optimizer=update.optimizer,
        step=state.step + jnp.int32(1),
        examples_seen=state.examples_seen + jnp.asarray(batch_size, jnp.uint32),
        rng_key=jax.random.fold_in(state.rng_key, state.step + jnp.int32(1)),
    )
    return next_state, TrainDiagnostics(
        loss=loss,
        gradient_norm=update.gradient_norm,
        clipped_gradient_norm=update.clipped_gradient_norm,
        learning_rate=jnp.float32(config.learning_rate),
    )


def advance_sampler(state: BCTrainState, config: BCConfig) -> BCTrainState:
    """Advance one consumed batch on the deterministic epoch-plan clock."""

    cursor = state.sampler_cursor + jnp.int32(config.batch_size)
    endpoint = cursor == jnp.int32(config.plan_samples)
    cursor = jnp.where(endpoint, jnp.int32(0), cursor)
    epoch = state.sampler_epoch + endpoint.astype(jnp.int32)
    return state._replace(sampler_cursor=cursor, sampler_epoch=epoch)


__all__ = [
    "BCConfig",
    "BCLoss",
    "BCTrainState",
    "CONFIG_FORMAT",
    "CONFIG_VERSION",
    "FRESH_ACTIVE_DEPTH",
    "TrainDiagnostics",
    "advance_sampler",
    "batch_loss",
    "init_state",
    "loss_from_outputs",
    "train_step",
]
