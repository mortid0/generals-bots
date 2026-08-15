"""Production supervised trainer core for the LG-45 H100 campaign.

This module carries every plan-§3 property that cannot be retrofitted into a
running checkpoint lineage:

* EMA of the deployed actor tree lives in the exact-resume state from step 0
  and is transformed alongside the parameters at every depth transition.
* The learning-rate schedule (linear warmup, cosine decay, floor) is a pure
  contract-bound function of the update step.
* The plan-required auxiliary heads exist as a separate training-only
  parameter tree from the first step; their supervision weights may be zero,
  annealed, or retired without changing any tree structure.
* Deep supervision applies the shared deployed heads at several trunk exits
  of one forward pass; a single exit reproduces the bootstrap objective.
* The sampler clock (epoch, cursor, examples seen) is host-side arbitrary
  precision Python integers serialized as checkpoint literals, so no counter
  can wrap regardless of corpus scale.
* Depth transitions are first-class: `transition_state` zeroes newly exposed
  LayerScales in both the online and EMA trees, `verify_depth_transition`
  proves prefix equality, and contract lineage keeps the clock identities
  checkable across `active_depth` and batch-size changes.

Supervised NLL terms are averaged only over legally labeled rows, matching
the repaired bootstrap objective; illegal rows contribute exactly zero and
stay observable through per-exit illegal counts.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from typing import Any, Mapping, NamedTuple

import jax
import jax.numpy as jnp

from training import policy as P
from training import symmetry as S
from training.lg45 import bc_aux_labels as AL
from training.lg45 import history as H
from training.lg45 import network as N
from training.lg45 import network_exits as NX
from training.lg45.bc_aux_labels import AuxTargets
from training.lg45.spec import DEFAULT_SPEC, LG45Spec
from training.run4 import learner as L


from training.lg45.checkpoint import (
    RUN_CONTRACT_FORMAT,
    RUN_CONTRACT_VERSION,
)

CONFIG_FORMAT = "generals-bots.lg45-bc-production-config"
CONFIG_VERSION = 1
FRESH_ACTIVE_DEPTH = 3

_LINEAGE_FIELDS = {
    "parent_contract_sha256",
    "parent_checkpoint_sha256",
    "parent_step",
    "parent_examples_seen",
    "previous_active_depth",
}


def _finite(name: str, value: Any) -> float:
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return float(value)


def _float_tuple(name: str, value: Any) -> tuple[float, ...]:
    if type(value) is not tuple:
        raise ValueError(f"{name} must be a tuple")
    return tuple(_finite(f"{name}[{i}]", item) for i, item in enumerate(value))


@dataclass(frozen=True)
class ProductionBCConfig:
    """Strict, JSON-representable production optimization contract.

    ``batch_size`` is the global batch: the driver shards it across the
    data-parallel device axis and the gradient is averaged exactly once per
    optimizer step.
    """

    full_blocks: int = 11
    active_depth: int = FRESH_ACTIVE_DEPTH
    batch_size: int = 512
    plan_samples: int = 1_048_576
    seed: int = 20260815
    augment_d4: bool = True

    base_learning_rate: float = 1.0e-4
    warmup_steps: int = 2_000
    schedule_steps: int = 100_000
    final_learning_rate_fraction: float = 0.10
    gradient_clip: float = 1.0
    ema_decay: float = 0.9999

    type_coefficient: float = 1.0
    move_coefficient: float = 1.0
    build_coefficient: float = 1.0
    value_coefficient: float = 0.25
    value_sigma: float = 0.04
    build_fraction: float = 0.01
    build_decision_coefficient: float = 0.25
    build_positive_weight: float = 32.0

    exit_depths: tuple = (FRESH_ACTIVE_DEPTH,)
    exit_weights: tuple = (1.0,)

    aux_hidden_owner_coefficient: float = 0.10
    aux_hidden_army_coefficient: float = 0.10
    aux_enemy_general_coefficient: float = 0.10
    aux_opponent_action_coefficient: float = 0.10
    aux_next_observation_coefficient: float = 0.10
    aux_capture_horizon_coefficient: float = 0.05
    aux_hostile_arrival_coefficient: float = 0.05
    aux_attack_margin_coefficient: float = 0.05
    aux_returnable_mass_coefficient: float = 0.05
    aux_stack_continuation_coefficient: float = 0.05
    aux_attack_defense_coefficient: float = 0.05

    def __post_init__(self) -> None:
        if type(self.full_blocks) is not int or self.full_blocks != 11:
            raise ValueError("LG-45 production checkpoints require full_blocks=11")
        if type(self.active_depth) is not int or self.active_depth not in (3, 7, 9, 11):
            raise ValueError("active_depth must be one of 3, 7, 9, or 11")
        for name in ("batch_size", "plan_samples", "warmup_steps", "schedule_steps"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if self.batch_size <= 0 or self.plan_samples <= 0 or self.schedule_steps <= 0:
            raise ValueError("batch_size, plan_samples, and schedule_steps must be positive")
        if self.plan_samples % self.batch_size:
            raise ValueError("plan_samples must be divisible by batch_size")
        if self.warmup_steps >= self.schedule_steps:
            raise ValueError("warmup_steps must be smaller than schedule_steps")
        if type(self.augment_d4) is not bool or type(self.seed) is not int:
            raise TypeError("augment_d4 must be bool and seed must be int")
        for name in (
            "base_learning_rate",
            "final_learning_rate_fraction",
            "gradient_clip",
            "ema_decay",
            "type_coefficient",
            "move_coefficient",
            "build_coefficient",
            "value_coefficient",
            "value_sigma",
            "build_fraction",
            "build_decision_coefficient",
            "build_positive_weight",
        ):
            value = _finite(name, getattr(self, name))
            if value < 0.0:
                raise ValueError(f"{name} must be nonnegative")
        if self.base_learning_rate <= 0.0 or self.gradient_clip <= 0.0:
            raise ValueError("base_learning_rate and gradient_clip must be positive")
        if not 0.0 < self.final_learning_rate_fraction <= 1.0:
            raise ValueError("final_learning_rate_fraction must lie in (0, 1]")
        if not 0.0 <= self.ema_decay < 1.0:
            raise ValueError("ema_decay must lie in [0, 1)")
        if self.value_sigma <= 0.0 or self.build_positive_weight <= 0.0:
            raise ValueError("value_sigma and build_positive_weight must be positive")
        if self.build_fraction > 1.0:
            raise ValueError("build_fraction must lie in [0, 1]")
        depths = NX.validate_exit_depths(self.exit_depths)
        if depths[-1] != self.active_depth:
            raise ValueError("the deepest exit must equal active_depth")
        weights = _float_tuple("exit_weights", self.exit_weights)
        if len(weights) != len(depths):
            raise ValueError("exit_weights must match exit_depths")
        if any(weight < 0.0 for weight in weights):
            raise ValueError("exit weights must be nonnegative")
        if weights[-1] <= 0.0:
            raise ValueError("the deepest exit weight must be positive")
        for name in _AUX_COEFFICIENT_FIELDS:
            if _finite(name, getattr(self, name)) < 0.0:
                raise ValueError(f"{name} must be nonnegative")

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["exit_depths"] = list(self.exit_depths)
        value["exit_weights"] = list(self.exit_weights)
        return {"format": CONFIG_FORMAT, "version": CONFIG_VERSION, **value}

    @classmethod
    def from_dict(cls, value: Any) -> "ProductionBCConfig":
        if type(value) is not dict:
            raise TypeError("production BC config must be an object")
        expected = {"format", "version", *asdict(cls()).keys()}
        if set(value) != expected:
            raise ValueError("production BC config fields mismatch")
        if value["format"] != CONFIG_FORMAT or value["version"] != CONFIG_VERSION:
            raise ValueError("production BC config format/version mismatch")
        kwargs = {key: value[key] for key in asdict(cls())}
        for name in ("exit_depths", "exit_weights"):
            if type(kwargs[name]) is not list:
                raise ValueError(f"{name} must be a list in serialized form")
            kwargs[name] = tuple(kwargs[name])
        return cls(**kwargs)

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


_AUX_COEFFICIENT_FIELDS = (
    "aux_hidden_owner_coefficient",
    "aux_hidden_army_coefficient",
    "aux_enemy_general_coefficient",
    "aux_opponent_action_coefficient",
    "aux_next_observation_coefficient",
    "aux_capture_horizon_coefficient",
    "aux_hostile_arrival_coefficient",
    "aux_attack_margin_coefficient",
    "aux_returnable_mass_coefficient",
    "aux_stack_continuation_coefficient",
    "aux_attack_defense_coefficient",
)


class SamplerClock(NamedTuple):
    """Host-side arbitrary-precision sampler position.

    Python integers serialize as exact checkpoint literals, so these
    counters cannot wrap at any corpus scale; the uint32 identity-check
    failure mode of the bootstrap trainer is structurally gone.
    """

    epoch: int
    cursor: int
    examples_seen: int


class ProductionBCState(NamedTuple):
    """Device-resident exact-resume state for one full 11-block lineage."""

    params: object
    aux_params: object
    ema_params: object
    optimizer: L.AdamState
    aux_optimizer: L.AdamState
    step: jnp.ndarray
    rng_key: jnp.ndarray


class ProductionCheckpointState(NamedTuple):
    """Everything one exact resume needs: device state plus host clock."""

    state: ProductionBCState
    clock: SamplerClock


class ProductionBatch(NamedTuple):
    """One canonical global batch plus its D4 selectors and aux sidecar."""

    inputs: H.LG45ActorInputs
    actions: jnp.ndarray     # (B, 5) int32 canonical engine actions
    outcomes: jnp.ndarray    # (B,) float32
    symmetries: jnp.ndarray  # (B,) int32 in [0, 8)
    aux: AuxTargets


class ExitLoss(NamedTuple):
    total: jnp.ndarray
    type: jnp.ndarray
    move: jnp.ndarray
    build: jnp.ndarray
    value: jnp.ndarray
    build_decision: jnp.ndarray
    type_accuracy: jnp.ndarray
    move_accuracy: jnp.ndarray
    build_accuracy: jnp.ndarray
    move_count: jnp.ndarray
    build_count: jnp.ndarray
    pass_count: jnp.ndarray
    illegal_count: jnp.ndarray
    build_decision_count: jnp.ndarray


class AuxLoss(NamedTuple):
    total: jnp.ndarray
    hidden_owner: jnp.ndarray
    hidden_army: jnp.ndarray
    enemy_general: jnp.ndarray
    opponent_type: jnp.ndarray
    opponent_cell: jnp.ndarray
    next_owner: jnp.ndarray
    next_army_delta: jnp.ndarray
    capture_horizon: jnp.ndarray
    hostile_arrival: jnp.ndarray
    attack_margin: jnp.ndarray
    returnable_mass: jnp.ndarray
    stack_continuation: jnp.ndarray
    attack_defense: jnp.ndarray
    hidden_cell_count: jnp.ndarray
    delta_cell_count: jnp.ndarray
    opponent_cell_count: jnp.ndarray
    stack_count: jnp.ndarray


class ProductionLoss(NamedTuple):
    total: jnp.ndarray
    supervised: jnp.ndarray
    exits: tuple
    aux: AuxLoss


class TrainDiagnostics(NamedTuple):
    loss: ProductionLoss
    gradient_norm: jnp.ndarray
    clipped_gradient_norm: jnp.ndarray
    aux_gradient_norm: jnp.ndarray
    aux_clipped_gradient_norm: jnp.ndarray
    learning_rate: jnp.ndarray


def learning_rate_for_step(config: ProductionBCConfig, step) -> jnp.ndarray:
    """Pure float32 warmup-cosine-floor schedule of the update step."""

    step = jnp.asarray(step, jnp.float32)
    base = jnp.float32(config.base_learning_rate)
    floor = jnp.float32(config.final_learning_rate_fraction)
    warmup = jnp.float32(config.warmup_steps)
    horizon = jnp.float32(config.schedule_steps)
    warmup_factor = jnp.where(
        warmup > 0.0,
        jnp.minimum((step + 1.0) / jnp.maximum(warmup, 1.0), 1.0),
        jnp.float32(1.0),
    )
    progress = jnp.clip(
        (step - warmup) / jnp.maximum(horizon - warmup, 1.0), 0.0, 1.0
    )
    cosine = 0.5 * (1.0 + jnp.cos(jnp.float32(math.pi) * progress))
    decay_factor = floor + (jnp.float32(1.0) - floor) * cosine
    return base * jnp.minimum(warmup_factor, decay_factor).astype(jnp.float32)


def _masked_mean(values: jnp.ndarray, mask: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
    mask = jnp.asarray(mask, jnp.bool_)
    values = jnp.asarray(values, jnp.float32)
    count = jnp.sum(mask.astype(jnp.int32))
    total = jnp.sum(jnp.where(mask, values, jnp.float32(0.0)), dtype=jnp.float32)
    return total / jnp.maximum(count.astype(jnp.float32), 1.0), count


def transform_production_batch(batch: ProductionBatch, spec: LG45Spec) -> ProductionBatch:
    """Apply per-sample D4 selectors to inputs, labels, and spatial targets."""

    selectors = jnp.asarray(batch.symmetries, jnp.int32)
    inputs = jax.vmap(H.transform_actor_inputs_dynamic)(batch.inputs, selectors)
    board = spec.board_size
    actions = jax.vmap(
        lambda action, selector: S.transform_action_dynamic(
            action, selector, board, board
        )
    )(batch.actions, selectors)
    plane = jax.vmap(S.transform_plane_dynamic)
    aux = batch.aux._replace(
        hidden_owner=plane(batch.aux.hidden_owner, selectors),
        hidden_army=plane(batch.aux.hidden_army, selectors),
        hidden_mask=plane(batch.aux.hidden_mask, selectors),
        enemy_general=plane(batch.aux.enemy_general, selectors),
        opponent_cell=plane(batch.aux.opponent_cell, selectors),
        next_owner=plane(batch.aux.next_owner, selectors),
        next_army_delta=plane(batch.aux.next_army_delta, selectors),
        next_army_delta_mask=plane(batch.aux.next_army_delta_mask, selectors),
    )
    return batch._replace(inputs=inputs, actions=actions, aux=aux)


def exit_loss_from_outputs(
    outputs: N.LG45Outputs,
    inputs: H.LG45ActorInputs,
    actions: jnp.ndarray,
    outcomes: jnp.ndarray,
    config: ProductionBCConfig,
) -> ExitLoss:
    """Legality-masked branch losses for one exit's batched outputs."""

    def score_one(output, move_mask8, build_mask, action):
        dist = P.make_dist(output, move_mask8, build_mask)
        decoded = P.decode_action(
            action, output.build_logits.shape[0], output.build_logits.shape[1]
        )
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
        nonbuild_logp = jnp.logaddexp(
            dist.type_logp[P.TYPE_MOVE], dist.type_logp[P.TYPE_PASS]
        )
        decision_nll = jnp.where(
            is_build, -dist.type_logp[P.TYPE_BUILD], -nonbuild_logp
        )
        decision_weight = jnp.where(
            is_build, jnp.float32(config.build_positive_weight), jnp.float32(1.0)
        )
        return (
            -dist.type_logp[safe_type],
            -dist.move_site_logp[safe_move],
            -dist.build_site_logp[safe_build],
            is_move,
            is_build,
            is_pass,
            legal,
            jnp.argmax(dist.type_logp) == decoded.action_type,
            jnp.argmax(dist.move_site_logp) == safe_move,
            jnp.argmax(dist.build_site_logp) == safe_build,
            decision_nll * decision_weight,
            dist.build_any,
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
        decision_nll,
        decision_eligible,
    ) = jax.vmap(score_one)(
        outputs, inputs.move_mask8, inputs.build_mask, actions
    )
    # Every NLL average is restricted to legally labeled rows: an illegal
    # row would otherwise contribute -log(0) and poison the run.
    type_loss, _ = _masked_mean(type_nll, legal)
    move_loss, move_count = _masked_mean(move_nll, is_move & legal)
    build_loss, build_count = _masked_mean(build_nll, is_build & legal)
    value_losses = L.hl_gauss_cross_entropy(
        outputs.value_logits,
        outcomes,
        num_bins=outputs.value_logits.shape[-1],
        value_min=-1.0,
        value_max=1.0,
        sigma=config.value_sigma,
    )
    value_loss = jnp.mean(value_losses, dtype=jnp.float32)
    decision_loss, decision_count = _masked_mean(
        decision_nll, decision_eligible & legal
    )
    type_accuracy, _ = _masked_mean(type_correct.astype(jnp.float32), legal)
    move_accuracy, _ = _masked_mean(
        move_correct.astype(jnp.float32), is_move & legal
    )
    build_accuracy, _ = _masked_mean(
        build_correct.astype(jnp.float32), is_build & legal
    )
    total = (
        jnp.float32(config.type_coefficient) * type_loss
        + jnp.float32(config.move_coefficient) * move_loss
        + jnp.float32(config.build_coefficient) * build_loss
        + jnp.float32(config.value_coefficient) * value_loss
        + jnp.float32(config.build_decision_coefficient) * decision_loss
    )
    return ExitLoss(
        total=total,
        type=type_loss,
        move=move_loss,
        build=build_loss,
        value=value_loss,
        build_decision=decision_loss,
        type_accuracy=type_accuracy,
        move_accuracy=move_accuracy,
        build_accuracy=build_accuracy,
        move_count=move_count,
        build_count=build_count,
        pass_count=jnp.sum(is_pass.astype(jnp.int32)),
        illegal_count=jnp.sum((~legal).astype(jnp.int32)),
        build_decision_count=decision_count,
    )


def _class_nll(logits: jnp.ndarray, targets: jnp.ndarray) -> jnp.ndarray:
    log_probabilities = jax.nn.log_softmax(logits.astype(jnp.float32), axis=-1)
    return -jnp.take_along_axis(
        log_probabilities, targets[..., None].astype(jnp.int32), axis=-1
    )[..., 0]


def _plane_softmax_nll(logits: jnp.ndarray, one_hot: jnp.ndarray) -> jnp.ndarray:
    flat = logits.reshape(logits.shape[0], -1).astype(jnp.float32)
    target = one_hot.reshape(one_hot.shape[0], -1).astype(jnp.float32)
    return -jnp.sum(target * jax.nn.log_softmax(flat, axis=-1), axis=-1)


def aux_loss_from_outputs(
    aux_outputs: NX.AuxOutputs,
    targets: AuxTargets,
    active: jnp.ndarray,
    config: ProductionBCConfig,
) -> AuxLoss:
    """Masked cross entropies for every training-only auxiliary head.

    ``active`` is the transformed board-region mask; next-observation heads
    are supervised only inside it so canvas padding never carries labels.
    """

    hidden_owner, hidden_cells = _masked_mean(
        _class_nll(aux_outputs.hidden_owner_logits, targets.hidden_owner),
        targets.hidden_mask,
    )
    hidden_army, _ = _masked_mean(
        _class_nll(aux_outputs.hidden_army_logits, targets.hidden_army),
        targets.hidden_mask,
    )
    enemy_general = jnp.mean(
        _plane_softmax_nll(aux_outputs.enemy_general_logits, targets.enemy_general),
        dtype=jnp.float32,
    )
    opponent_type = jnp.mean(
        _class_nll(aux_outputs.opponent_type_logits, targets.opponent_type),
        dtype=jnp.float32,
    )
    opponent_cell, opponent_cells = _masked_mean(
        _plane_softmax_nll(aux_outputs.opponent_cell_logits, targets.opponent_cell),
        targets.opponent_cell_valid,
    )
    next_owner, _ = _masked_mean(
        _class_nll(aux_outputs.next_owner_logits, targets.next_owner),
        jnp.asarray(active, jnp.bool_),
    )
    next_army_delta, delta_cells = _masked_mean(
        _class_nll(aux_outputs.next_army_delta_logits, targets.next_army_delta),
        targets.next_army_delta_mask,
    )
    capture_horizon = jnp.mean(
        _class_nll(aux_outputs.capture_horizon_logits, targets.capture_horizon),
        dtype=jnp.float32,
    )
    hostile_arrival = jnp.mean(
        _class_nll(aux_outputs.hostile_arrival_logits, targets.hostile_arrival),
        dtype=jnp.float32,
    )
    attack_margin = jnp.mean(
        _class_nll(aux_outputs.attack_margin_logits, targets.attack_margin),
        dtype=jnp.float32,
    )
    returnable_mass = jnp.mean(
        _class_nll(aux_outputs.returnable_mass_logits, targets.returnable_mass),
        dtype=jnp.float32,
    )
    logit = aux_outputs.stack_continuation_logit.astype(jnp.float32)
    label = targets.stack_continuation.astype(jnp.float32)
    stack_nll = (
        jnp.maximum(logit, 0.0)
        - logit * label
        + jnp.log1p(jnp.exp(-jnp.abs(logit)))
    )
    stack_continuation, stack_count = _masked_mean(
        stack_nll, targets.stack_continuation_valid
    )
    attack_defense = jnp.mean(
        _class_nll(aux_outputs.attack_defense_logits, targets.attack_defense),
        dtype=jnp.float32,
    )
    total = (
        jnp.float32(config.aux_hidden_owner_coefficient) * hidden_owner
        + jnp.float32(config.aux_hidden_army_coefficient) * hidden_army
        + jnp.float32(config.aux_enemy_general_coefficient) * enemy_general
        + jnp.float32(config.aux_opponent_action_coefficient)
        * (opponent_type + opponent_cell)
        + jnp.float32(config.aux_next_observation_coefficient)
        * (next_owner + next_army_delta)
        + jnp.float32(config.aux_capture_horizon_coefficient) * capture_horizon
        + jnp.float32(config.aux_hostile_arrival_coefficient) * hostile_arrival
        + jnp.float32(config.aux_attack_margin_coefficient) * attack_margin
        + jnp.float32(config.aux_returnable_mass_coefficient) * returnable_mass
        + jnp.float32(config.aux_stack_continuation_coefficient) * stack_continuation
        + jnp.float32(config.aux_attack_defense_coefficient) * attack_defense
    )
    return AuxLoss(
        total=total,
        hidden_owner=hidden_owner,
        hidden_army=hidden_army,
        enemy_general=enemy_general,
        opponent_type=opponent_type,
        opponent_cell=opponent_cell,
        next_owner=next_owner,
        next_army_delta=next_army_delta,
        capture_horizon=capture_horizon,
        hostile_arrival=hostile_arrival,
        attack_margin=attack_margin,
        returnable_mass=returnable_mass,
        stack_continuation=stack_continuation,
        attack_defense=attack_defense,
        hidden_cell_count=hidden_cells,
        delta_cell_count=delta_cells,
        opponent_cell_count=opponent_cells,
        stack_count=stack_count,
    )


def production_loss(
    params,
    aux_params,
    batch: ProductionBatch,
    config: ProductionBCConfig,
    spec: LG45Spec = DEFAULT_SPEC,
) -> ProductionLoss:
    """Two-tree deep-supervised objective on one D4-selected global batch."""

    if config.full_blocks != spec.global_blocks:
        raise ValueError("production full_blocks does not match the model contract")
    transformed = transform_production_batch(batch, spec)

    def forward_one(inputs):
        return NX.actor_forward_exits(
            params,
            inputs,
            spec,
            exit_depths=config.exit_depths,
            compute_dtype=jnp.bfloat16,
        )

    forward = jax.vmap(forward_one)(transformed.inputs)
    exits = []
    for outputs in forward.outputs:
        exits.append(
            exit_loss_from_outputs(
                outputs,
                transformed.inputs,
                transformed.actions,
                transformed.outcomes,
                config,
            )
        )
    supervised = sum(
        (
            jnp.float32(weight) * exit.total
            for weight, exit in zip(config.exit_weights, exits, strict=True)
        ),
        jnp.float32(0.0),
    )

    def aux_one(local, tokens):
        return NX.aux_forward(
            aux_params, local, tokens, spec, compute_dtype=jnp.bfloat16
        )

    aux_outputs = jax.vmap(aux_one)(forward.local, forward.tokens)
    aux = aux_loss_from_outputs(
        aux_outputs, transformed.aux, transformed.inputs.active, config
    )
    total = supervised + aux.total
    return ProductionLoss(
        total=total, supervised=supervised, exits=tuple(exits), aux=aux
    )


def init_state(
    key,
    config: ProductionBCConfig,
    spec: LG45Spec = DEFAULT_SPEC,
    *,
    require_fresh_depth: bool = True,
) -> ProductionCheckpointState:
    """Initialize the complete two-tree state plus a zero host clock."""

    if not isinstance(config, ProductionBCConfig):
        raise TypeError("config must be ProductionBCConfig")
    if require_fresh_depth and config.active_depth != FRESH_ACTIVE_DEPTH:
        raise ValueError("a fresh LG-45 production run must start with active_depth=3")
    if config.full_blocks != spec.global_blocks:
        raise ValueError("fresh production runs require the full LG-45 topology")
    params = N.init_actor(key, spec)
    count = N.parameter_count(params)
    if count != spec.parameter_count():
        raise ValueError(
            f"initialized actor parameter count {count} does not match "
            f"{spec.parameter_count()}"
        )
    aux_params = NX.init_aux_heads(
        jax.random.fold_in(key, jnp.uint32(0x41585831)), spec
    )
    aux_count = NX.aux_parameter_count(aux_params)
    if aux_count != NX.expected_aux_parameter_count(spec):
        raise ValueError("initialized auxiliary head count mismatch")
    ema_params = jax.tree.map(lambda value: jnp.array(value, copy=True), params)

    def _unaliased_adam(tree) -> L.AdamState:
        # The sealed init_adam reuses one zero tree for both moments; donated
        # jitted steps reject pytrees that alias the same buffer twice.
        optimizer = L.init_adam(tree)
        return optimizer._replace(
            second_moment=jax.tree.map(
                lambda value: jnp.array(value, copy=True),
                optimizer.second_moment,
            )
        )

    state = ProductionBCState(
        params=params,
        aux_params=aux_params,
        ema_params=ema_params,
        optimizer=_unaliased_adam(params),
        aux_optimizer=_unaliased_adam(aux_params),
        step=jnp.asarray(0, jnp.int32),
        rng_key=jax.random.fold_in(key, jnp.uint32(0x50524F44)),
    )
    return ProductionCheckpointState(
        state=state, clock=SamplerClock(epoch=0, cursor=0, examples_seen=0)
    )


def train_step(
    state: ProductionBCState,
    batch: ProductionBatch,
    config: ProductionBCConfig,
    spec: LG45Spec = DEFAULT_SPEC,
) -> tuple[ProductionBCState, TrainDiagnostics]:
    """One deep-supervised update: two Adam trees, one EMA, scheduled LR."""

    if not isinstance(state, ProductionBCState):
        raise TypeError("state must be ProductionBCState")

    def loss_fn(params, aux_params):
        diagnostics = production_loss(params, aux_params, batch, config, spec)
        return diagnostics.total, diagnostics

    (_, loss), gradients = jax.value_and_grad(
        loss_fn, argnums=(0, 1), has_aux=True
    )(state.params, state.aux_params)
    actor_gradients, aux_gradients = gradients
    learning_rate = learning_rate_for_step(config, state.step)
    update = L.adam_step(
        state.params,
        actor_gradients,
        state.optimizer,
        learning_rate,
        max_gradient_norm=config.gradient_clip,
    )
    aux_update = L.adam_step(
        state.aux_params,
        aux_gradients,
        state.aux_optimizer,
        learning_rate,
        max_gradient_norm=config.gradient_clip,
    )
    decay = jnp.float32(config.ema_decay)
    ema_params = jax.tree.map(
        lambda ema, params: ema * decay + params * (jnp.float32(1.0) - decay),
        state.ema_params,
        update.params,
    )
    next_state = state._replace(
        params=update.params,
        aux_params=aux_update.params,
        ema_params=ema_params,
        optimizer=update.optimizer,
        aux_optimizer=aux_update.optimizer,
        step=state.step + jnp.int32(1),
        rng_key=jax.random.fold_in(state.rng_key, state.step + jnp.int32(1)),
    )
    return next_state, TrainDiagnostics(
        loss=loss,
        gradient_norm=update.gradient_norm,
        clipped_gradient_norm=update.clipped_gradient_norm,
        aux_gradient_norm=aux_update.gradient_norm,
        aux_clipped_gradient_norm=aux_update.clipped_gradient_norm,
        learning_rate=learning_rate,
    )


def advance_clock(clock: SamplerClock, config: ProductionBCConfig) -> SamplerClock:
    """Advance one consumed global batch on the host-precision plan clock."""

    if not isinstance(clock, SamplerClock):
        raise TypeError("clock must be a SamplerClock")
    cursor = clock.cursor + config.batch_size
    epoch = clock.epoch
    if cursor == config.plan_samples:
        cursor = 0
        epoch += 1
    elif cursor > config.plan_samples:
        raise ValueError("sampler cursor overran the epoch plan")
    return SamplerClock(
        epoch=epoch,
        cursor=cursor,
        examples_seen=clock.examples_seen + config.batch_size,
    )


def validate_lineage(value: Any) -> dict[str, Any] | None:
    """Validate the optional depth-transition lineage block of a contract."""

    if value is None:
        return None
    if type(value) is not dict or set(value) != _LINEAGE_FIELDS:
        raise ValueError("contract lineage fields mismatch")
    for name in ("parent_contract_sha256", "parent_checkpoint_sha256"):
        digest = value[name]
        if type(digest) is not str or len(digest) != 64:
            raise ValueError(f"lineage {name} must be a 64-character digest")
    for name in ("parent_step", "parent_examples_seen"):
        if type(value[name]) is not int or value[name] < 0:
            raise ValueError(f"lineage {name} must be a nonnegative integer")
    if value["previous_active_depth"] not in (3, 7, 9):
        raise ValueError("lineage previous_active_depth must be 3, 7, or 9")
    return dict(value)


def lineage_offsets(lineage: Mapping[str, Any] | None) -> tuple[int, int]:
    """Return (step_offset, examples_offset) for clock identity checks."""

    if lineage is None:
        return 0, 0
    return int(lineage["parent_step"]), int(lineage["parent_examples_seen"])


def validate_production_state(
    checkpoint_state: ProductionCheckpointState,
    config: ProductionBCConfig,
    spec: LG45Spec,
    *,
    lineage: Mapping[str, Any] | None = None,
) -> dict[str, int]:
    """Full-tree and clock-identity validation for save/resume boundaries."""

    if not isinstance(checkpoint_state, ProductionCheckpointState):
        raise TypeError("checkpoint state is not ProductionCheckpointState")
    state, clock = checkpoint_state.state, checkpoint_state.clock
    if not isinstance(state, ProductionBCState):
        raise TypeError("device state is not ProductionBCState")
    if not isinstance(clock, SamplerClock):
        raise TypeError("sampler clock is not SamplerClock")
    for name, value in (("epoch", clock.epoch), ("cursor", clock.cursor),
                        ("examples_seen", clock.examples_seen)):
        if type(value) is not int or value < 0:
            raise ValueError(f"sampler clock {name} must be a nonnegative integer")
    count = N.parameter_count(state.params)
    if count != spec.parameter_count() or config.full_blocks != spec.global_blocks:
        raise ValueError("checkpoint does not contain the complete LG-45 actor tree")
    aux_count = NX.aux_parameter_count(state.aux_params)
    if aux_count != NX.expected_aux_parameter_count(spec):
        raise ValueError("checkpoint does not contain the complete auxiliary tree")
    if not isinstance(state.optimizer, L.AdamState) or not isinstance(
        state.aux_optimizer, L.AdamState
    ):
        raise TypeError("checkpoint optimizers are not AdamState")
    structure = jax.tree.structure(state.params)
    if (
        structure != jax.tree.structure(state.optimizer.first_moment)
        or structure != jax.tree.structure(state.optimizer.second_moment)
        or structure != jax.tree.structure(state.ema_params)
    ):
        raise ValueError("actor Adam/EMA trees do not match the full parameter tree")
    aux_structure = jax.tree.structure(state.aux_params)
    if (
        aux_structure != jax.tree.structure(state.aux_optimizer.first_moment)
        or aux_structure != jax.tree.structure(state.aux_optimizer.second_moment)
    ):
        raise ValueError("auxiliary Adam trees do not match the auxiliary tree")
    import numpy as np

    step = int(np.asarray(jax.device_get(state.step)))
    optimizer_step = int(np.asarray(jax.device_get(state.optimizer.count)))
    aux_step = int(np.asarray(jax.device_get(state.aux_optimizer.count)))
    if min(step, optimizer_step, aux_step) < 0:
        raise ValueError("checkpoint counters must be nonnegative")
    if optimizer_step != step or aux_step != step:
        raise ValueError("optimizer and training steps disagree")
    if clock.cursor >= config.plan_samples or clock.cursor % config.batch_size:
        raise ValueError("checkpoint sampler cursor is not on a batch boundary")
    step_offset, examples_offset = lineage_offsets(validate_lineage(
        dict(lineage) if lineage is not None else None
    ))
    if step < step_offset or clock.examples_seen < examples_offset:
        raise ValueError("checkpoint clocks precede their lineage offsets")
    if clock.examples_seen - examples_offset != (step - step_offset) * config.batch_size:
        raise ValueError("checkpoint update and sample clocks disagree")
    if clock.epoch * config.plan_samples + clock.cursor != (
        clock.examples_seen - examples_offset
    ):
        raise ValueError("checkpoint sampler clock and sample clock disagree")
    key = np.asarray(jax.device_get(state.rng_key))
    if key.shape != (2,) or key.dtype != np.dtype("uint32"):
        raise ValueError("checkpoint RNG key must be a raw uint32[2] key")
    return {
        "step": step,
        "examples_seen": clock.examples_seen,
        "sampler_epoch": clock.epoch,
        "sampler_cursor": clock.cursor,
        "parameter_count": count,
        "aux_parameter_count": aux_count,
    }


def checkpoint_registry() -> dict[str, type]:
    """Named-tuple registry for production checkpoints."""

    return {
        cls.__name__: cls
        for cls in (
            ProductionCheckpointState,
            ProductionBCState,
            SamplerClock,
            L.AdamState,
        )
    }


def transition_state(
    checkpoint_state: ProductionCheckpointState,
    previous_depth: int,
    new_depth: int,
    spec: LG45Spec = DEFAULT_SPEC,
) -> ProductionCheckpointState:
    """Zero newly exposed LayerScales in the online and EMA trees.

    Optimizer moments, the auxiliary tree, the update step, and the RNG key
    carry over unchanged; the sampler clock restarts for the new stage while
    contract lineage preserves the cross-stage identities.
    """

    state = checkpoint_state.state
    params = N.prepare_depth_growth(
        state.params, previous_depth, new_depth, spec
    )
    ema_params = N.prepare_depth_growth(
        state.ema_params, previous_depth, new_depth, spec
    )
    return ProductionCheckpointState(
        state=state._replace(params=params, ema_params=ema_params),
        clock=SamplerClock(
            epoch=0,
            cursor=0,
            examples_seen=checkpoint_state.clock.examples_seen,
        ),
    )


def verify_depth_transition(
    old_params,
    new_params,
    previous_depth: int,
    new_depth: int,
    inputs: H.LG45ActorInputs,
    spec: LG45Spec = DEFAULT_SPEC,
    *,
    compute_dtype=jnp.bfloat16,
) -> None:
    """Require exact prefix preservation on a batch of probe inputs."""

    import numpy as np

    def forward(params, depth, sample):
        return N.actor_forward(
            params, sample, spec, active_depth=depth, compute_dtype=compute_dtype
        )

    old_outputs = jax.vmap(lambda sample: forward(old_params, previous_depth, sample))(
        inputs
    )
    new_outputs = jax.vmap(lambda sample: forward(new_params, new_depth, sample))(
        inputs
    )
    for name, old_leaf, new_leaf in zip(
        old_outputs._fields, old_outputs, new_outputs, strict=True
    ):
        if not np.array_equal(
            np.asarray(jax.device_get(old_leaf)),
            np.asarray(jax.device_get(new_leaf)),
        ):
            raise ValueError(
                f"depth transition failed exact prefix preservation on {name}"
            )


__all__ = [
    "AuxLoss",
    "CONFIG_FORMAT",
    "CONFIG_VERSION",
    "ExitLoss",
    "FRESH_ACTIVE_DEPTH",
    "ProductionBCConfig",
    "ProductionBCState",
    "ProductionBatch",
    "ProductionCheckpointState",
    "ProductionLoss",
    "RUN_CONTRACT_FORMAT",
    "RUN_CONTRACT_VERSION",
    "SamplerClock",
    "TrainDiagnostics",
    "advance_clock",
    "aux_loss_from_outputs",
    "checkpoint_registry",
    "exit_loss_from_outputs",
    "init_state",
    "learning_rate_for_step",
    "lineage_offsets",
    "production_loss",
    "train_step",
    "transform_production_batch",
    "transition_state",
    "validate_lineage",
    "validate_production_state",
    "verify_depth_transition",
]
