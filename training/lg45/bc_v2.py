"""Matched two-view BC objective for LG-45 symmetry experiments.

This module deliberately leaves :mod:`training.lg45.bc` frozen as the
bootstrap control.  Both experiment arms supervise one public position and a
non-identity D4 view of that same position.  The treatment arm additionally
penalizes policy/value disagreement after mapping the second view back to the
first.  Consequently the arms consume the same unique frames and execute the
same two actor forwards.

The original three-way type cross entropy is retained.  A temporary binary
build-decision auxiliary is added only on build-eligible states because the
frozen control learned the conditional build cell while selecting the build
type on zero held-out build examples.  Its positive weight and coefficient are
explicit run-contract fields and can decay to zero in later stages.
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
from training import symmetry as S
from training.lg45 import bc as BC
from training.lg45 import history as H
from training.lg45 import network as N
from training.lg45.replay import BCBatch
from training.lg45.spec import DEFAULT_SPEC, LG45Spec
from training.run4 import learner as L


CONFIG_FORMAT = "generals-bots.lg45-bc-two-view"
CONFIG_VERSION = 2


def _finite_nonnegative(name: str, value: Any) -> float:
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    result = float(value)
    if result < 0.0:
        raise ValueError(f"{name} must be nonnegative")
    return result


@dataclass(frozen=True)
class BCV2Config(BC.BCConfig):
    """Strict contract shared by the matched control and D4 treatment arms."""

    build_decision_coefficient: float = 0.25
    build_positive_weight: float = 32.0
    paired_d4_coefficient: float = 0.0
    consistency_type_coefficient: float = 1.0
    consistency_move_coefficient: float = 1.0
    consistency_build_coefficient: float = 1.0
    consistency_value_coefficient: float = 0.25
    paired_supervision: bool = True
    paired_nonidentity: bool = True

    def __post_init__(self) -> None:
        super().__post_init__()
        for name in (
            "build_decision_coefficient",
            "build_positive_weight",
            "paired_d4_coefficient",
            "consistency_type_coefficient",
            "consistency_move_coefficient",
            "consistency_build_coefficient",
            "consistency_value_coefficient",
        ):
            _finite_nonnegative(name, getattr(self, name))
        if self.build_positive_weight <= 0.0:
            raise ValueError("build_positive_weight must be positive")
        if self.paired_supervision is not True:
            raise ValueError("BC v2 requires supervised loss on both D4 views")
        if self.paired_nonidentity is not True:
            raise ValueError("BC v2 requires a non-identity paired D4 view")

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": CONFIG_FORMAT,
            "version": CONFIG_VERSION,
            **asdict(self),
        }

    @classmethod
    def from_dict(cls, value: Any) -> "BCV2Config":
        if type(value) is not dict:
            raise TypeError("BC v2 config must be an object")
        expected = {"format", "version", *asdict(cls()).keys()}
        if set(value) != expected:
            raise ValueError("BC v2 config fields mismatch")
        if value["format"] != CONFIG_FORMAT or value["version"] != CONFIG_VERSION:
            raise ValueError("BC v2 config format/version mismatch")
        return cls(**{name: value[name] for name in asdict(cls())})

    @property
    def sha256(self) -> str:
        payload = json.dumps(
            self.to_dict(),
            allow_nan=False,
            ensure_ascii=True,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()


class ConsistencyLoss(NamedTuple):
    total: jnp.ndarray
    type: jnp.ndarray
    move: jnp.ndarray
    build: jnp.ndarray
    value: jnp.ndarray
    move_count: jnp.ndarray
    build_count: jnp.ndarray


class BCV2Loss(NamedTuple):
    total: jnp.ndarray
    supervised: jnp.ndarray
    build_decision: jnp.ndarray
    build_decision_count: jnp.ndarray
    consistency: ConsistencyLoss
    base: BC.BCLoss
    paired: BC.BCLoss


class TrainDiagnostics(NamedTuple):
    loss: BCV2Loss
    gradient_norm: jnp.ndarray
    clipped_gradient_norm: jnp.ndarray
    learning_rate: jnp.ndarray


def transform_batch(batch: BCBatch, symmetries: jnp.ndarray) -> BCBatch:
    """Transform a batched public input/label pair with traced D4 selectors."""

    if not isinstance(batch, BCBatch):
        raise TypeError("batch must be an LG-45 BCBatch")
    selectors = jnp.asarray(symmetries)
    if selectors.shape != (batch.actions.shape[0],):
        raise ValueError("paired symmetries must have one selector per sample")
    if not jnp.issubdtype(selectors.dtype, jnp.integer):
        raise TypeError("paired symmetries must have integer dtype")
    inputs = jax.vmap(H.transform_actor_inputs_dynamic)(batch.inputs, selectors)
    board_height, board_width = batch.inputs.active.shape[-2:]
    actions = jax.vmap(
        lambda action, selector: S.transform_action_dynamic(
            action, selector, board_height, board_width
        )
    )(batch.actions, selectors)
    return batch._replace(inputs=inputs, actions=actions)


def _masked_mean(values: jnp.ndarray, mask: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
    values = jnp.asarray(values, jnp.float32)
    mask = jnp.asarray(mask, jnp.bool_)
    count = jnp.sum(mask.astype(jnp.int32))
    total = jnp.sum(jnp.where(mask, values, jnp.float32(0.0)), dtype=jnp.float32)
    return total / jnp.maximum(count.astype(jnp.float32), 1.0), count


def _categorical_js(logp_a: jnp.ndarray, logp_b: jnp.ndarray) -> jnp.ndarray:
    """Finite Jensen-Shannon divergence for masked categorical log-probs."""

    probability_a = jnp.exp(logp_a.astype(jnp.float32))
    probability_b = jnp.exp(logp_b.astype(jnp.float32))
    mixture = jnp.float32(0.5) * (probability_a + probability_b)
    tiny = jnp.finfo(jnp.float32).tiny
    log_a = jnp.log(jnp.maximum(probability_a, tiny))
    log_b = jnp.log(jnp.maximum(probability_b, tiny))
    log_mixture = jnp.log(jnp.maximum(mixture, tiny))
    kl_a = jnp.sum(probability_a * (log_a - log_mixture), dtype=jnp.float32)
    kl_b = jnp.sum(probability_b * (log_b - log_mixture), dtype=jnp.float32)
    return jnp.float32(0.5) * (kl_a + kl_b)


def _aligned_paired_distribution(output, inputs: H.LG45ActorInputs, symmetry):
    distribution = P.make_dist(output, inputs.move_mask8, inputs.build_mask)
    inverse = S.INVERSE_ARR[jnp.asarray(symmetry, jnp.int32)]
    board = output.build_logits.shape[0]
    move = S.transform_move_channels_dynamic(
        distribution.move_site_logp.reshape(P.NUM_MOVE_CHANNELS, board, board),
        inverse,
    ).reshape(-1)
    build = S.transform_plane_dynamic(
        distribution.build_site_logp.reshape(board, board), inverse
    ).reshape(-1)
    return distribution, move, build


def consistency_from_outputs(
    base_outputs: N.LG45Outputs,
    paired_outputs: N.LG45Outputs,
    base_inputs: H.LG45ActorInputs,
    paired_inputs: H.LG45ActorInputs,
    symmetries: jnp.ndarray,
    config: BCV2Config,
) -> ConsistencyLoss:
    """Compare two batched views after returning the paired policy to base."""

    if not isinstance(config, BCV2Config):
        raise TypeError("config must be BCV2Config")

    def score_one(base, paired, inputs_a, inputs_b, symmetry):
        distribution_a = P.make_dist(
            base, inputs_a.move_mask8, inputs_a.build_mask
        )
        distribution_b, move_b, build_b = _aligned_paired_distribution(
            paired, inputs_b, symmetry
        )
        type_js = _categorical_js(
            distribution_a.type_logp, distribution_b.type_logp
        )
        move_js = _categorical_js(distribution_a.move_site_logp, move_b)
        build_js = _categorical_js(distribution_a.build_site_logp, build_b)
        value_js = _categorical_js(
            jax.nn.log_softmax(base.value_logits.astype(jnp.float32)),
            jax.nn.log_softmax(paired.value_logits.astype(jnp.float32)),
        )
        return (
            type_js,
            move_js,
            build_js,
            value_js,
            distribution_a.move_any & distribution_b.move_any,
            distribution_a.build_any & distribution_b.build_any,
        )

    type_js, move_js, build_js, value_js, move_valid, build_valid = jax.vmap(
        score_one
    )(base_outputs, paired_outputs, base_inputs, paired_inputs, symmetries)
    type_loss = jnp.mean(type_js, dtype=jnp.float32)
    move_loss, move_count = _masked_mean(move_js, move_valid)
    build_loss, build_count = _masked_mean(build_js, build_valid)
    value_loss = jnp.mean(value_js, dtype=jnp.float32)
    total = (
        jnp.float32(config.consistency_type_coefficient) * type_loss
        + jnp.float32(config.consistency_move_coefficient) * move_loss
        + jnp.float32(config.consistency_build_coefficient) * build_loss
        + jnp.float32(config.consistency_value_coefficient) * value_loss
    )
    return ConsistencyLoss(
        total=total,
        type=type_loss,
        move=move_loss,
        build=build_loss,
        value=value_loss,
        move_count=move_count,
        build_count=build_count,
    )


def build_decision_loss(
    outputs: N.LG45Outputs,
    batch: BCBatch,
    config: BCV2Config,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Balanced binary build-vs-nonbuild auxiliary on eligible states only."""

    def score_one(output, move_mask8, build_mask, action):
        distribution = P.make_dist(output, move_mask8, build_mask)
        decoded = P.decode_action(
            action, output.build_logits.shape[0], output.build_logits.shape[1]
        )
        is_build = decoded.action_type == P.TYPE_BUILD
        nonbuild_logp = jnp.logaddexp(
            distribution.type_logp[P.TYPE_MOVE],
            distribution.type_logp[P.TYPE_PASS],
        )
        nll = jnp.where(
            is_build,
            -distribution.type_logp[P.TYPE_BUILD],
            -nonbuild_logp,
        )
        weight = jnp.where(
            is_build, jnp.float32(config.build_positive_weight), jnp.float32(1.0)
        )
        return nll * weight, distribution.build_any

    losses, eligible = jax.vmap(score_one)(
        outputs, batch.inputs.move_mask8, batch.inputs.build_mask, batch.actions
    )
    return _masked_mean(losses, eligible)


def loss_from_outputs(
    base_outputs: N.LG45Outputs,
    paired_outputs: N.LG45Outputs,
    base_batch: BCBatch,
    paired_batch: BCBatch,
    symmetries: jnp.ndarray,
    config: BCV2Config,
    *,
    paired_d4_coefficient: jnp.ndarray | None = None,
) -> BCV2Loss:
    """Compute the matched two-view supervised and consistency objective."""

    base = BC.loss_from_outputs(base_outputs, base_batch, config)
    paired = BC.loss_from_outputs(paired_outputs, paired_batch, config)
    supervised = jnp.float32(0.5) * (base.total + paired.total)
    base_build, base_count = build_decision_loss(base_outputs, base_batch, config)
    paired_build, paired_count = build_decision_loss(
        paired_outputs, paired_batch, config
    )
    build_decision = jnp.float32(0.5) * (base_build + paired_build)
    consistency = consistency_from_outputs(
        base_outputs,
        paired_outputs,
        base_batch.inputs,
        paired_batch.inputs,
        symmetries,
        config,
    )
    runtime_coefficient = (
        jnp.asarray(config.paired_d4_coefficient, jnp.float32)
        if paired_d4_coefficient is None
        else jnp.asarray(paired_d4_coefficient, jnp.float32)
    )
    if runtime_coefficient.shape != ():
        raise ValueError("paired D4 coefficient must be a scalar")
    total = (
        supervised
        + jnp.float32(config.build_decision_coefficient) * build_decision
        + runtime_coefficient * consistency.total
    )
    if base_count.shape != () or paired_count.shape != ():
        raise AssertionError("build decision counts must be scalars")
    return BCV2Loss(
        total=total,
        supervised=supervised,
        build_decision=build_decision,
        build_decision_count=base_count,
        consistency=consistency,
        base=base,
        paired=paired,
    )


def batch_loss(
    params,
    batch: BCBatch,
    symmetries: jnp.ndarray,
    config: BCV2Config,
    spec: LG45Spec = DEFAULT_SPEC,
    *,
    paired_d4_coefficient: jnp.ndarray | None = None,
) -> BCV2Loss:
    """Run two supervised views from one full-tree LG-45 parameter set."""

    if config.full_blocks != spec.global_blocks:
        raise ValueError("BC v2 full_blocks does not match the model contract")
    paired = transform_batch(batch, symmetries)

    def forward_one(inputs):
        return N.actor_forward(
            params,
            inputs,
            spec,
            active_depth=config.active_depth,
            compute_dtype=jnp.bfloat16,
        )

    base_outputs = jax.vmap(forward_one)(batch.inputs)
    paired_outputs = jax.vmap(forward_one)(paired.inputs)
    return loss_from_outputs(
        base_outputs,
        paired_outputs,
        batch,
        paired,
        symmetries,
        config,
        paired_d4_coefficient=paired_d4_coefficient,
    )


def train_step(
    state: BC.BCTrainState,
    batch: BCBatch,
    config: BCV2Config,
    spec: LG45Spec = DEFAULT_SPEC,
    *,
    paired_d4_coefficient: jnp.ndarray | None = None,
) -> tuple[BC.BCTrainState, TrainDiagnostics]:
    """Apply one deterministic paired-view Adam update."""

    if not isinstance(state, BC.BCTrainState):
        raise TypeError("state must be BCTrainState")
    symmetry_key = jax.random.fold_in(state.rng_key, jnp.uint32(0x4434))
    symmetries = jax.random.randint(
        symmetry_key,
        (batch.actions.shape[0],),
        minval=1,
        maxval=S.NUM_SYMS,
        dtype=jnp.int32,
    )

    def loss_fn(params):
        diagnostics = batch_loss(
            params,
            batch,
            symmetries,
            config,
            spec,
            paired_d4_coefficient=paired_d4_coefficient,
        )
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


def advance_sampler(state: BC.BCTrainState, config: BCV2Config) -> BC.BCTrainState:
    return BC.advance_sampler(state, config)


__all__ = [
    "BCV2Config",
    "BCV2Loss",
    "CONFIG_FORMAT",
    "CONFIG_VERSION",
    "ConsistencyLoss",
    "TrainDiagnostics",
    "advance_sampler",
    "batch_loss",
    "build_decision_loss",
    "consistency_from_outputs",
    "loss_from_outputs",
    "train_step",
    "transform_batch",
]
