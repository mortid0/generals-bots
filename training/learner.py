"""Stage 6 PPO learner for canonical competition rollouts.

The learner consumes :class:`training.collector.RolloutChunk` values directly.
It deliberately reconstructs actor and centralized-critic inputs only for the
current minibatch: materializing both seat-expanded 31-plane tensors for a
1024x64 rollout would consume several GiB before model activations.

Boundary semantics come from the collector.  ``bootstrap_values`` is zero for
true terminations, the old episode's successor value for truncations, and the
shifted/tail value for ordinary continuation.  GAE therefore uses that value
in its delta and uses ``~reset`` only for the recursive term.
"""
from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp
import jax.random as jrandom

from training import collector as R
from training import critic as C
from training import critic_features as CF
from training import features as F
from training import network as N
from training import policy as P
from training import symmetry as S


LEARNER_STATE_VERSION = 1
OPTIMIZER_STATE_VERSION = 1
PPO_OBJECTIVE_VERSION = 3
# Stage 10 keeps the original all-seat PPO path byte-for-byte compatible and
# adds an explicitly versioned masked-actor variant. The latter trains the
# centralized critic on every perspective but excludes frozen opponent seats
# from actor-side normalization, losses, regularizers, and diagnostics.
POPULATION_PPO_OBJECTIVE_VERSION = 1
MIXED_PRECISION_POLICY_VERSION = 1
_UINT32_MASK = (1 << 32) - 1
_UINT64_MAX = (1 << 64) - 1
DEFAULT_DECAY_ENVIRONMENT_STEPS = 100_000_000


def decay_gradient_steps_for_environment_budget(
    total_environment_steps: int,
    rollout_batch_size: int,
    rollout_length: int,
    num_epochs: int,
    num_minibatches: int,
) -> int:
    """Convert an environment-step budget to an optimizer-step horizon.

    The ceiling keeps the schedule above its floor until the requested number
    of environment transitions has been collected, even when the budget ends
    partway through a rollout chunk.
    """
    values = {
        "total_environment_steps": total_environment_steps,
        "rollout_batch_size": rollout_batch_size,
        "rollout_length": rollout_length,
        "num_epochs": num_epochs,
        "num_minibatches": num_minibatches,
    }
    for name, value in values.items():
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must be a positive int")
    numerator = total_environment_steps * num_epochs * num_minibatches
    denominator = rollout_batch_size * rollout_length
    return (numerator + denominator - 1) // denominator


@dataclass(frozen=True)
class PPOConfig:
    """Static, checkpoint-bound PPO and optimizer configuration."""

    gamma: float = 0.999
    gae_lambda: float = 0.95
    clip_epsilon: float = 0.20
    value_clip_epsilon: float | None = 0.20
    value_loss_coefficient: float = 0.5
    entropy_type_coefficient: float = 0.01
    entropy_move_coefficient: float = 0.001
    entropy_build_coefficient: float = 0.001
    build_floor_probability: float = 0.02
    build_floor_coefficient: float = 0.10
    actor_max_grad_norm: float = 1.0
    critic_max_grad_norm: float = 1.0
    learning_rate: float = 3.0e-4
    end_learning_rate_fraction: float = 0.10
    warmup_gradient_steps: int = 10
    decay_gradient_steps: int | None = None
    decay_environment_steps: int = DEFAULT_DECAY_ENVIRONMENT_STEPS
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    adam_epsilon: float = 1.0e-5
    num_epochs: int = 4
    num_minibatches: int = 64
    rollout_length: int = 64
    truncation_bootstrap_capacity: int = R.TRUNCATION_BOOTSTRAP_CAPACITY
    compute_dtype: str = "bfloat16"

    def __post_init__(self):
        unit_interval = {
            "gamma": self.gamma,
            "gae_lambda": self.gae_lambda,
            "clip_epsilon": self.clip_epsilon,
            "end_learning_rate_fraction": self.end_learning_rate_fraction,
            "adam_beta1": self.adam_beta1,
            "adam_beta2": self.adam_beta2,
        }
        for name, value in unit_interval.items():
            if type(value) not in (int, float) or not math.isfinite(value):
                raise TypeError(f"{name} must be a finite number")
        if not 0.0 < self.gamma <= 1.0:
            raise ValueError("gamma must be in (0, 1]")
        if not 0.0 <= self.gae_lambda <= 1.0:
            raise ValueError("gae_lambda must be in [0, 1]")
        if not self.clip_epsilon > 0.0:
            raise ValueError("clip_epsilon must be positive")
        if self.value_clip_epsilon is not None:
            if (
                type(self.value_clip_epsilon) not in (int, float)
                or not math.isfinite(self.value_clip_epsilon)
                or self.value_clip_epsilon <= 0.0
            ):
                raise ValueError("value_clip_epsilon must be positive or None")
        nonnegative = {
            "value_loss_coefficient": self.value_loss_coefficient,
            "entropy_type_coefficient": self.entropy_type_coefficient,
            "entropy_move_coefficient": self.entropy_move_coefficient,
            "entropy_build_coefficient": self.entropy_build_coefficient,
            "build_floor_coefficient": self.build_floor_coefficient,
        }
        for name, value in nonnegative.items():
            if (
                type(value) not in (int, float)
                or not math.isfinite(value)
                or value < 0.0
            ):
                raise ValueError(f"{name} must be finite and nonnegative")
        if (
            type(self.build_floor_probability) not in (int, float)
            or not math.isfinite(self.build_floor_probability)
        ):
            raise TypeError(
                "build_floor_probability must be a finite number"
            )
        if not 0.0 < self.build_floor_probability < 1.0:
            raise ValueError("build_floor_probability must be in (0, 1)")
        positive = {
            "actor_max_grad_norm": self.actor_max_grad_norm,
            "critic_max_grad_norm": self.critic_max_grad_norm,
            "learning_rate": self.learning_rate,
            "adam_epsilon": self.adam_epsilon,
        }
        for name, value in positive.items():
            if (
                type(value) not in (int, float)
                or not math.isfinite(value)
                or value <= 0.0
            ):
                raise ValueError(f"{name} must be finite and positive")
        if not 0.0 <= self.end_learning_rate_fraction <= 1.0:
            raise ValueError("end_learning_rate_fraction must be in [0, 1]")
        if not 0.0 <= self.adam_beta1 < 1.0:
            raise ValueError("adam_beta1 must be in [0, 1)")
        if not 0.0 <= self.adam_beta2 < 1.0:
            raise ValueError("adam_beta2 must be in [0, 1)")
        if self.decay_gradient_steps is not None and (
            type(self.decay_gradient_steps) is not int
            or self.decay_gradient_steps < 0
        ):
            raise ValueError(
                "decay_gradient_steps must be a nonnegative int or None"
            )
        for name in ("warmup_gradient_steps",):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a nonnegative int")
        for name in (
            "decay_environment_steps",
            "num_epochs",
            "num_minibatches",
            "rollout_length",
            "truncation_bootstrap_capacity",
        ):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive int")
        if self.compute_dtype not in ("float32", "bfloat16"):
            raise ValueError("compute_dtype must be 'float32' or 'bfloat16'")

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, value: dict) -> "PPOConfig":
        if type(value) is not dict:
            raise TypeError("PPO config must be an object")
        expected = {field.name for field in dataclasses.fields(cls)}
        actual = set(value)
        if actual != expected:
            raise ValueError(
                "PPO config fields mismatch: "
                f"missing={sorted(expected - actual)}, "
                f"extra={sorted(actual - expected)}"
            )
        return cls(**value)


class MixedPrecisionPolicy(NamedTuple):
    parameter_dtype: jnp.dtype
    compute_dtype: jnp.dtype
    output_dtype: jnp.dtype
    reduction_dtype: jnp.dtype


def mixed_precision_policy(config: PPOConfig) -> MixedPrecisionPolicy:
    """Return the explicit master/compute/output/reduction dtype contract."""
    compute = jnp.float32 if config.compute_dtype == "float32" else jnp.bfloat16
    return MixedPrecisionPolicy(
        parameter_dtype=jnp.dtype(jnp.float32),
        compute_dtype=jnp.dtype(compute),
        output_dtype=jnp.dtype(jnp.float32),
        reduction_dtype=jnp.dtype(jnp.float32),
    )


class AdamState(NamedTuple):
    actor_m: object
    actor_v: object
    critic_m: object
    critic_v: object
    step: jnp.ndarray


class LearnerState(NamedTuple):
    actor_params: object
    critic_params: object
    optimizer_state: AdamState
    rng_key: jnp.ndarray
    update_step: jnp.ndarray  # Completed outer PPO/chunk updates.
    environment_steps: jnp.ndarray  # uint32[2] logical uint64 [low, high].


class Advantages(NamedTuple):
    values: jnp.ndarray
    returns: jnp.ndarray


class NormalizedAdvantages(NamedTuple):
    values: jnp.ndarray
    mean: jnp.ndarray
    std: jnp.ndarray


class PPOMinibatch(NamedTuple):
    actor_inputs: F.ActorInputs
    critic_inputs: C.CriticInputs
    actions: jnp.ndarray
    old_log_probs: jnp.ndarray
    advantages: jnp.ndarray
    returns: jnp.ndarray
    old_values: jnp.ndarray
    opening_mask: jnp.ndarray
    actor_mask: jnp.ndarray | None = None


class LossDiagnostics(NamedTuple):
    total_loss: jnp.ndarray
    policy_loss: jnp.ndarray
    value_loss: jnp.ndarray
    full_value_loss: jnp.ndarray
    opening_value_loss: jnp.ndarray
    opening_sample_frequency: jnp.ndarray
    entropy_type: jnp.ndarray
    entropy_move: jnp.ndarray
    entropy_build: jnp.ndarray
    build_floor_loss: jnp.ndarray
    approximate_kl: jnp.ndarray
    clip_fraction: jnp.ndarray
    eligible_build_frequency: jnp.ndarray
    eligible_build_probability_sum: jnp.ndarray
    eligible_build_count: jnp.ndarray
    eligible_build_site_entropy_sum: jnp.ndarray
    eligible_build_site_entropy_normalized_sum: jnp.ndarray
    selected_build_frequency: jnp.ndarray
    selected_build_count: jnp.ndarray
    actor_logit_rms: jnp.ndarray
    critic_value_rms: jnp.ndarray
    actor_sample_count: jnp.ndarray | None = None


class PPODiagnostics(NamedTuple):
    total_loss: jnp.ndarray
    policy_loss: jnp.ndarray
    value_loss: jnp.ndarray
    full_value_loss: jnp.ndarray
    opening_value_loss: jnp.ndarray
    opening_sample_frequency: jnp.ndarray
    entropy_type: jnp.ndarray
    entropy_move: jnp.ndarray
    entropy_build: jnp.ndarray
    build_floor_loss: jnp.ndarray
    approximate_kl: jnp.ndarray
    max_approximate_kl: jnp.ndarray
    clip_fraction: jnp.ndarray
    eligible_build_frequency: jnp.ndarray
    eligible_build_probability: jnp.ndarray
    eligible_build_site_entropy: jnp.ndarray
    eligible_build_site_entropy_normalized: jnp.ndarray
    selected_build_frequency: jnp.ndarray
    selected_build_probability: jnp.ndarray
    actor_logit_rms: jnp.ndarray
    critic_value_rms: jnp.ndarray
    actor_gradient_norm: jnp.ndarray
    actor_clipped_gradient_norm: jnp.ndarray
    critic_gradient_norm: jnp.ndarray
    critic_clipped_gradient_norm: jnp.ndarray
    max_actor_gradient_norm: jnp.ndarray
    max_critic_gradient_norm: jnp.ndarray
    learning_rate: jnp.ndarray
    advantage_mean: jnp.ndarray
    advantage_std: jnp.ndarray


class _MinibatchDiagnostics(NamedTuple):
    losses: LossDiagnostics
    actor_gradient_norm: jnp.ndarray
    actor_clipped_gradient_norm: jnp.ndarray
    critic_gradient_norm: jnp.ndarray
    critic_clipped_gradient_norm: jnp.ndarray
    learning_rate: jnp.ndarray
    advantage_mean: jnp.ndarray
    advantage_std: jnp.ndarray


def _float32_tree(tree):
    return jax.tree.map(
        lambda value: value.astype(jnp.float32)
        if jnp.issubdtype(value.dtype, jnp.floating)
        else value,
        tree,
    )


def _environment_step_counter(value):
    counter = jnp.asarray(value)
    if counter.shape != (2,):
        raise ValueError("environment step counter must have shape (2,)")
    if counter.dtype != jnp.uint32:
        raise TypeError("environment step counter must have dtype uint32")
    return counter


def increment_environment_steps(counter, increment: int):
    """Add a static nonnegative count to uint32 ``[low, high]`` limbs."""
    counter = _environment_step_counter(counter)
    if type(increment) is not int or not 0 <= increment <= _UINT64_MAX:
        raise ValueError("environment step increment must be a uint64-range int")
    low_increment = jnp.asarray(increment & _UINT32_MASK, dtype=jnp.uint32)
    high_increment = jnp.asarray(increment >> 32, dtype=jnp.uint32)
    low = counter[0] + low_increment
    carry = (low < counter[0]).astype(jnp.uint32)
    high = counter[1] + high_increment + carry
    return jnp.stack((low, high))


def environment_steps_to_int(counter) -> int:
    """Convert a concrete uint32 limb counter to an exact Python integer."""
    counter = _environment_step_counter(counter)
    if isinstance(counter, jax.core.Tracer):
        raise TypeError("environment step counter must be concrete")
    host = jax.device_get(counter)
    return int(host[0]) + (int(host[1]) << 32)


def init_learner_state(actor_params, critic_params, key) -> LearnerState:
    """Create float32 master parameters and zero Adam moments."""
    actor_params = _float32_tree(actor_params)
    critic_params = _float32_tree(critic_params)
    actor_zero = jax.tree.map(jnp.zeros_like, actor_params)
    critic_zero = jax.tree.map(jnp.zeros_like, critic_params)
    optimizer = AdamState(
        actor_m=actor_zero,
        actor_v=actor_zero,
        critic_m=critic_zero,
        critic_v=critic_zero,
        step=jnp.asarray(0, dtype=jnp.int32),
    )
    return LearnerState(
        actor_params=actor_params,
        critic_params=critic_params,
        optimizer_state=optimizer,
        rng_key=key,
        update_step=jnp.asarray(0, dtype=jnp.int32),
        environment_steps=jnp.zeros((2,), dtype=jnp.uint32),
    )


def generalized_advantage_estimate(
    rewards,
    values,
    bootstrap_values,
    resets,
    *,
    gamma: float,
    gae_lambda: float,
) -> Advantages:
    """Compute float32 GAE over time-major ``(T,...,seat)`` values.

    ``resets`` has no seat axis and is broadcast across both perspectives.
    Its mask stops only the recursive term; the already-selected bootstrap is
    always part of the current delta, including at a time-limit truncation.
    """
    rewards = jnp.asarray(rewards, dtype=jnp.float32)
    values = jnp.asarray(values, dtype=jnp.float32)
    bootstrap_values = jnp.asarray(bootstrap_values, dtype=jnp.float32)
    resets = jnp.asarray(resets, dtype=bool)
    if rewards.shape != values.shape or rewards.shape != bootstrap_values.shape:
        raise ValueError(
            "rewards, values, and bootstrap_values must have identical shapes"
        )
    if rewards.ndim < 2:
        raise ValueError("GAE values must be time-major with a seat axis")
    if resets.shape != rewards.shape[:-1]:
        raise ValueError(
            f"reset shape must be {rewards.shape[:-1]}, got {resets.shape}"
        )
    gamma32 = jnp.asarray(gamma, dtype=jnp.float32)
    lambda32 = jnp.asarray(gae_lambda, dtype=jnp.float32)
    deltas = rewards + gamma32 * bootstrap_values - values
    continuation = (~resets)[..., None].astype(jnp.float32)

    def reverse_step(next_advantage, inputs):
        delta, continues = inputs
        advantage = delta + gamma32 * lambda32 * continues * next_advantage
        return advantage, advantage

    initial = jnp.zeros_like(deltas[0])
    _, reversed_advantages = jax.lax.scan(
        reverse_step,
        initial,
        (deltas[::-1], continuation[::-1]),
    )
    advantages = reversed_advantages[::-1]
    return Advantages(values=advantages, returns=advantages + values)


def normalize_advantages(
    advantages,
    epsilon: float = 1.0e-8,
    *,
    mask=None,
):
    """Normalize actor advantages with an optional frozen-opponent mask.

    The unmasked path deliberately retains the Stage 6 arithmetic. Stage 10
    supplies a ``(T,B,2)`` mask and computes both moments only from seats
    controlled by the learner. Excluded values are returned as exact zeroes so
    they cannot leak into actor gradients after minibatch gathering.
    """
    advantages = jnp.asarray(advantages, dtype=jnp.float32)
    if mask is None:
        mean = jnp.mean(advantages, dtype=jnp.float32)
        variance = jnp.mean(
            jnp.square(advantages - mean), dtype=jnp.float32
        )
        selected = advantages
    else:
        mask = jnp.asarray(mask, dtype=bool)
        if mask.shape != advantages.shape:
            raise ValueError(
                "advantage mask must match advantages: "
                f"got {mask.shape} and {advantages.shape}"
            )
        count = jnp.sum(mask.astype(jnp.float32), dtype=jnp.float32)
        count = jnp.maximum(count, jnp.float32(1.0))
        mean = jnp.sum(
            jnp.where(mask, advantages, jnp.float32(0.0)),
            dtype=jnp.float32,
        ) / count
        variance = jnp.sum(
            jnp.where(
                mask,
                jnp.square(advantages - mean),
                jnp.float32(0.0),
            ),
            dtype=jnp.float32,
        ) / count
        selected = jnp.where(mask, advantages, mean)
    std = jnp.sqrt(variance)
    denominator = jnp.maximum(std, jnp.asarray(epsilon, dtype=jnp.float32))
    normalized = (selected - mean) / denominator
    if mask is not None:
        normalized = jnp.where(mask, normalized, jnp.float32(0.0))
    return NormalizedAdvantages(normalized, mean, std)


def clipped_policy_objective(
    new_log_probs,
    old_log_probs,
    advantages,
    clip,
    *,
    mask=None,
):
    """Return PPO policy loss, ratios, and per-sample clipping decisions."""
    new_log_probs = jnp.asarray(new_log_probs, dtype=jnp.float32)
    old_log_probs = jnp.asarray(old_log_probs, dtype=jnp.float32)
    advantages = jnp.asarray(advantages, dtype=jnp.float32)
    if mask is not None:
        mask = jnp.asarray(mask, dtype=bool)
        if mask.shape != advantages.shape:
            raise ValueError("policy mask must match policy samples")
        # Frozen actions may come from a completely different policy family.
        # Make their ratio exactly one before any exponential or product, not
        # merely at the final reduction, so inactive infinities cannot form
        # NaNs or contaminate reverse-mode derivatives.
        safe_new_log_probs = jnp.where(
            mask, new_log_probs, jnp.float32(0.0)
        )
        safe_old_log_probs = jnp.where(
            mask, old_log_probs, jnp.float32(0.0)
        )
        log_delta = safe_new_log_probs - safe_old_log_probs
        advantages = jnp.where(mask, advantages, jnp.float32(0.0))
    else:
        log_delta = new_log_probs - old_log_probs
    ratio = jnp.exp(log_delta)
    clipped_ratio = jnp.clip(ratio, 1.0 - clip, 1.0 + clip)
    unclipped = ratio * advantages
    clipped = clipped_ratio * advantages
    selected = jnp.minimum(unclipped, clipped)
    if mask is None:
        loss = -jnp.mean(selected, dtype=jnp.float32)
    else:
        count = jnp.sum(mask.astype(jnp.float32), dtype=jnp.float32)
        loss = -jnp.sum(
            jnp.where(mask, selected, jnp.float32(0.0)),
            dtype=jnp.float32,
        ) / jnp.maximum(count, jnp.float32(1.0))
    # Standard PPO clip fraction counts every ratio outside the clip band.
    was_clipped = jnp.abs(ratio - 1.0) > clip
    return loss, ratio, was_clipped


def clipped_value_objective(predictions, old_values, returns, clip):
    """PPO value loss; ``clip=None`` selects ordinary float32 half-MSE."""
    predictions = jnp.asarray(predictions, dtype=jnp.float32)
    old_values = jnp.asarray(old_values, dtype=jnp.float32)
    returns = jnp.asarray(returns, dtype=jnp.float32)
    raw = jnp.square(predictions - returns)
    if clip is None:
        selected = raw
    else:
        clipped_predictions = old_values + jnp.clip(
            predictions - old_values, -clip, clip
        )
        clipped = jnp.square(clipped_predictions - returns)
        selected = jnp.maximum(raw, clipped)
    return jnp.float32(0.5) * jnp.mean(selected, dtype=jnp.float32)


def masked_clipped_value_objective(
    predictions,
    old_values,
    returns,
    mask,
    clip,
):
    """Clipped half-MSE over one value head, with a finite empty mask.

    Opening and full-game samples share minibatches, but their value targets
    are semantically distinct.  Masking the per-sample errors before the
    reduction makes an absent phase contribute exactly zero loss and exactly
    zero gradient to that phase's head.
    """
    predictions = jnp.asarray(predictions, dtype=jnp.float32)
    old_values = jnp.asarray(old_values, dtype=jnp.float32)
    returns = jnp.asarray(returns, dtype=jnp.float32)
    mask = jnp.asarray(mask, dtype=bool)
    if not (
        predictions.shape
        == old_values.shape
        == returns.shape
        == mask.shape
    ):
        raise ValueError(
            "value predictions, old values, returns, and mask must have "
            "identical shapes"
        )

    raw = jnp.square(predictions - returns)
    if clip is None:
        selected = raw
    else:
        clipped_predictions = old_values + jnp.clip(
            predictions - old_values, -clip, clip
        )
        clipped = jnp.square(clipped_predictions - returns)
        selected = jnp.maximum(raw, clipped)
    count = jnp.sum(mask.astype(jnp.float32), dtype=jnp.float32)
    error_sum = jnp.sum(
        jnp.where(mask, selected, jnp.float32(0.0)),
        dtype=jnp.float32,
    )
    return jnp.float32(0.5) * error_sum / jnp.maximum(
        count, jnp.float32(1.0)
    )


def build_probability_floor_loss(
    build_log_probs,
    eligible,
    *,
    probability_floor: float,
    coefficient: float,
    sample_mask=None,
):
    """Exact legal-build-only probability-floor penalty.

    Ineligible log probabilities may be ``-inf``.  Replace them before the
    subtraction so the zero mask can never form ``0 * inf``.
    """
    build_log_probs = jnp.asarray(build_log_probs, dtype=jnp.float32)
    eligible = jnp.asarray(eligible, dtype=bool)
    reduction_mask = None
    if sample_mask is not None:
        sample_mask = jnp.asarray(sample_mask, dtype=bool)
        if sample_mask.shape != build_log_probs.shape:
            raise ValueError("build-floor sample mask must match samples")
        eligible = eligible & sample_mask
        reduction_mask = sample_mask
    log_floor = jnp.log(jnp.asarray(probability_floor, dtype=jnp.float32))
    safe_log_prob = jnp.where(eligible, build_log_probs, log_floor)
    shortfall = jax.nn.relu(log_floor - safe_log_prob)
    per_sample = jnp.where(eligible, jnp.square(shortfall), 0.0)
    if reduction_mask is None:
        mean = jnp.mean(per_sample, dtype=jnp.float32)
    else:
        count = jnp.sum(
            reduction_mask.astype(jnp.float32), dtype=jnp.float32
        )
        mean = jnp.sum(
            jnp.where(reduction_mask, per_sample, jnp.float32(0.0)),
            dtype=jnp.float32,
        ) / jnp.maximum(count, jnp.float32(1.0))
    return jnp.asarray(coefficient, dtype=jnp.float32) * mean


def resolve_decay_gradient_steps(
    config: PPOConfig, rollout_batch_size: int
) -> int:
    """Resolve the checkpoint-bound LR horizon for an actual rollout batch."""
    if config.decay_gradient_steps is not None:
        return config.decay_gradient_steps
    return decay_gradient_steps_for_environment_budget(
        config.decay_environment_steps,
        rollout_batch_size,
        config.rollout_length,
        config.num_epochs,
        config.num_minibatches,
    )


def learning_rate(
    config: PPOConfig,
    step,
    *,
    decay_gradient_steps: int | None = None,
):
    """Gradient-step warmup then cosine decay to a fixed end fraction."""
    if decay_gradient_steps is None:
        decay_gradient_steps = config.decay_gradient_steps
    if decay_gradient_steps is None:
        raise ValueError(
            "rollout-dependent decay_gradient_steps must be resolved first"
        )
    step = jnp.asarray(step, dtype=jnp.float32)
    base = jnp.asarray(config.learning_rate, dtype=jnp.float32)
    end = jnp.asarray(config.end_learning_rate_fraction, dtype=jnp.float32)
    if config.warmup_gradient_steps:
        warmup = jnp.minimum(
            (step + 1.0) / jnp.float32(config.warmup_gradient_steps), 1.0
        )
        decay_step = jnp.maximum(
            step - config.warmup_gradient_steps, 0.0
        )
    else:
        warmup = jnp.float32(1.0)
        decay_step = step
    if decay_gradient_steps:
        progress = jnp.minimum(
            decay_step / jnp.float32(decay_gradient_steps), 1.0
        )
    else:
        progress = jnp.float32(1.0)
    cosine = jnp.float32(0.5) * (1.0 + jnp.cos(jnp.pi * progress))
    decay = end + (1.0 - end) * cosine
    scale = jnp.where(step < config.warmup_gradient_steps, warmup, decay)
    return base * scale


def _cast_floating(tree, dtype):
    return jax.tree.map(
        lambda value: value.astype(dtype)
        if jnp.issubdtype(value.dtype, jnp.floating)
        else value,
        tree,
    )


def actor_forward_train(params, inputs: F.ActorInputs, compute_dtype):
    """Actor forward with float32 outputs and optional BF16 compute."""
    dtype = jnp.dtype(compute_dtype)
    if dtype == jnp.dtype(jnp.float32):
        return N.actor_forward(params, inputs)
    if dtype != jnp.dtype(jnp.bfloat16):
        raise ValueError("actor compute dtype must be float32 or bfloat16")
    N._validate_inputs(inputs)
    params = _cast_floating(params, dtype)
    planes = inputs.planes.astype(dtype)
    scalars = inputs.scalars.astype(dtype)
    scalar_embedding = N._scalar_embedding(params["scalar_mlp"], scalars)
    x = jax.nn.relu(N._conv(params["stem"], planes))
    for block_index, block in enumerate(params["blocks"]):
        hidden = N._conv(block["conv1"], x, dilation=N.DILATIONS[block_index])
        hidden = jax.nn.relu(
            N._film(block["film"], scalar_embedding, hidden)
        ).astype(dtype)
        hidden = N._conv(block["conv2"], hidden, dilation=N.DILATIONS[block_index])
        x = jax.nn.relu(x + hidden).astype(dtype)
        if "pool" in block:
            pooled = N._masked_pool_stats(
                x.astype(jnp.float32), inputs.active
            ).astype(dtype)
            x = x + N._linear(block["pool"], pooled)[:, None, None]
    move_logits = N._conv(params["move_head"], x)
    build_logits = N._conv(params["build_head"], x)[0]
    move_summary_mask = inputs.move_mask8 & inputs.active[None, :, :]
    build_summary_mask = inputs.build_mask & inputs.active
    summaries = N._masked_summaries(
        move_logits.astype(jnp.float32),
        build_logits.astype(jnp.float32),
        move_summary_mask,
        build_summary_mask,
    ).astype(dtype)
    type_input = jnp.concatenate(
        [
            N._masked_pool_stats(
                x.astype(jnp.float32), inputs.active
            ).astype(dtype),
            scalar_embedding,
            summaries,
        ]
    )
    type_hidden = jax.nn.relu(N._linear(params["type_mlp"]["hidden"], type_input))
    type_logits = N._linear(params["type_mlp"]["out"], type_hidden)
    return N.ActorOutputs(
        move_logits.astype(jnp.float32),
        build_logits.astype(jnp.float32),
        type_logits.astype(jnp.float32),
    )


def critic_forward_train(params, inputs: C.CriticInputs, compute_dtype):
    """Centralized critic forward with float32 outputs and BF16 compute."""
    dtype = jnp.dtype(compute_dtype)
    if dtype == jnp.dtype(jnp.float32):
        return C.critic_forward(params, inputs)
    if dtype != jnp.dtype(jnp.bfloat16):
        raise ValueError("critic compute dtype must be float32 or bfloat16")
    C._validate_inputs(inputs)
    params = _cast_floating(params, dtype)
    scalar_embedding = C._scalar_embedding(
        params["scalar_mlp"], inputs.scalars.astype(dtype)
    )
    x = jax.nn.relu(C._conv(params["stem"], inputs.planes.astype(dtype)))
    for block_index, block in enumerate(params["blocks"]):
        hidden = C._conv(block["conv1"], x, dilation=C.DILATIONS[block_index])
        hidden = jax.nn.relu(
            C._film(block["film"], scalar_embedding, hidden)
        ).astype(dtype)
        hidden = C._conv(block["conv2"], hidden, dilation=C.DILATIONS[block_index])
        x = jax.nn.relu(x + hidden).astype(dtype)
        if "pool" in block:
            pooled = C._masked_pool_stats(
                x.astype(jnp.float32), inputs.active
            ).astype(dtype)
            x = x + C._linear(block["pool"], pooled)[:, None, None]
    value_input = jnp.concatenate(
        [
            C._masked_pool_stats(
                x.astype(jnp.float32), inputs.active
            ).astype(dtype),
            scalar_embedding,
        ]
    )

    def head(name):
        head_params = params["heads"][name]
        hidden = jax.nn.relu(C._linear(head_params["hidden"], value_input))
        return C._linear(head_params["out"], hidden)[0].astype(jnp.float32)

    return C.CriticOutputs(full_value=head("full"), opening_value=head("opening"))


def make_policy_apply(config: PPOConfig):
    """Return a collector policy using the learner's exact compute policy."""
    compute_dtype = mixed_precision_policy(config).compute_dtype

    def policy_apply(params, inputs, key):
        outputs = actor_forward_train(params, inputs, compute_dtype)
        distribution = P.make_dist(outputs, inputs.move_mask8, inputs.build_mask)
        return P.sample(key, distribution)

    return policy_apply


def make_critic_apply(config: PPOConfig):
    """Return a collector critic using the learner's exact compute policy."""
    compute_dtype = mixed_precision_policy(config).compute_dtype

    def critic_apply(params, inputs):
        return critic_forward_train(params, inputs, compute_dtype)

    return critic_apply


def _sample_shape(steps: R.RolloutStep):
    shape = steps.rewards.shape
    if len(shape) != 3 or shape[-1] != R.NUM_PLAYERS:
        raise ValueError(f"rollout rewards must have shape (T,B,2), got {shape}")
    expected_opening_shape = shape[:-1]
    if steps.opening_episode.shape != expected_opening_shape:
        raise ValueError(
            "rollout opening_episode must have shape "
            f"{expected_opening_shape}, got {steps.opening_episode.shape}"
        )
    if steps.opening_episode.dtype != jnp.bool_:
        raise TypeError("rollout opening_episode must have dtype bool")
    return shape[0], shape[1], shape[0] * shape[1] * shape[2]


def _select_rollout_value_streams(steps: R.RolloutStep):
    """Select the full/opening baseline and bootstrap for every sample."""
    _sample_shape(steps)
    expected = steps.rewards.shape
    value_fields = {
        "full values": steps.values.full_value,
        "opening values": steps.values.opening_value,
        "full bootstrap values": steps.bootstrap_values.full_value,
        "opening bootstrap values": steps.bootstrap_values.opening_value,
    }
    for name, value in value_fields.items():
        if value.shape != expected:
            raise ValueError(
                f"rollout {name} must have shape {expected}, got {value.shape}"
            )
    opening = steps.opening_episode[..., None]
    values = jnp.where(
        opening,
        steps.values.opening_value,
        steps.values.full_value,
    )
    bootstrap_values = jnp.where(
        opening,
        steps.bootstrap_values.opening_value,
        steps.bootstrap_values.full_value,
    )
    return values, bootstrap_values


def gather_minibatch(
    steps: R.RolloutStep,
    normalized_advantages,
    returns,
    flat_indices,
    *,
    actor_training_mask=None,
) -> PPOMinibatch:
    """Gather raw ``(time, game, seat)`` samples and lazily derive inputs."""
    time_count, batch_size, _ = _sample_shape(steps)
    del time_count
    flat_indices = jnp.asarray(flat_indices, dtype=jnp.int32)
    per_time = batch_size * R.NUM_PLAYERS
    time_indices = flat_indices // per_time
    remainder = flat_indices % per_time
    game_indices = remainder // R.NUM_PLAYERS
    seats = remainder % R.NUM_PLAYERS

    frames = jax.tree.map(
        lambda value: value[time_indices, game_indices, seats],
        steps.observations,
    )
    memories = jax.tree.map(
        lambda value: value[time_indices, game_indices, seats],
        steps.observed_memories.memory,
    )
    grid_dims = steps.game_state.grid_dims[time_indices, game_indices]
    actor_inputs = jax.vmap(F.actor_inputs, in_axes=(0, 0, 0, 0))(
        frames, memories, seats, grid_dims
    )
    symmetries = steps.symmetries[time_indices, game_indices]
    actor_inputs = jax.vmap(S.transform_spatial_tree_dynamic)(
        actor_inputs, symmetries
    )

    states = jax.tree.map(
        lambda value: value[time_indices, game_indices], steps.game_state
    )
    observed_memories = jax.tree.map(
        lambda value: value[time_indices, game_indices],
        steps.observed_memories,
    )
    critic_inputs = jax.vmap(CF.critic_inputs, in_axes=(0, 0, 0))(
        states, observed_memories, seats
    )
    critic_inputs = jax.vmap(S.transform_spatial_tree_dynamic)(
        critic_inputs, symmetries
    )

    flat = lambda value: value.reshape((-1,) + value.shape[3:])
    opening_mask = jnp.broadcast_to(
        steps.opening_episode[..., None], steps.rewards.shape
    ).reshape(-1)[flat_indices]
    full_old_values = steps.values.full_value.reshape(-1)[flat_indices]
    opening_old_values = steps.values.opening_value.reshape(-1)[flat_indices]
    actor_mask = None
    if actor_training_mask is not None:
        actor_training_mask = jnp.asarray(actor_training_mask)
        expected_mask_shape = (batch_size, R.NUM_PLAYERS)
        if actor_training_mask.shape != expected_mask_shape:
            raise ValueError(
                "actor_training_mask must have shape "
                f"{expected_mask_shape}, got {actor_training_mask.shape}"
            )
        if actor_training_mask.dtype != jnp.bool_:
            raise TypeError("actor_training_mask must have dtype bool")
        actor_mask = actor_training_mask[game_indices, seats]
    return PPOMinibatch(
        actor_inputs=actor_inputs,
        critic_inputs=critic_inputs,
        actions=flat(steps.actions)[flat_indices],
        old_log_probs=flat(steps.behavior_log_probs)[flat_indices],
        advantages=jnp.asarray(normalized_advantages).reshape(-1)[flat_indices],
        returns=jnp.asarray(returns).reshape(-1)[flat_indices],
        old_values=jnp.where(
            opening_mask, opening_old_values, full_old_values
        ),
        opening_mask=opening_mask,
        actor_mask=actor_mask,
    )


def _loss(actor_params, critic_params, batch: PPOMinibatch, config: PPOConfig):
    compute_dtype = mixed_precision_policy(config).compute_dtype
    actor_mask = batch.actor_mask
    if actor_mask is not None:
        actor_mask = jnp.asarray(actor_mask)
        if actor_mask.ndim != 1:
            raise ValueError("minibatch actor_mask must have shape (N,)")
        if actor_mask.dtype != jnp.bool_:
            raise TypeError("minibatch actor_mask must have dtype bool")

    def actor_mean(value):
        value = jnp.asarray(value, dtype=jnp.float32)
        if actor_mask is None:
            return jnp.mean(value, axis=0, dtype=jnp.float32)
        if value.shape[0] != actor_mask.shape[0]:
            raise ValueError("actor metric must match actor_mask samples")
        weights = actor_mask.astype(jnp.float32)
        expanded = weights.reshape((weights.shape[0],) + (1,) * (value.ndim - 1))
        count = jnp.sum(weights, dtype=jnp.float32)
        return jnp.sum(
            jnp.where(expanded.astype(bool), value, jnp.float32(0.0)),
            axis=0,
            dtype=jnp.float32,
        ) / jnp.maximum(count, jnp.float32(1.0))

    def score_one(inputs, action):
        outputs = actor_forward_train(actor_params, inputs, compute_dtype)
        distribution = P.make_dist(
            outputs, inputs.move_mask8, inputs.build_mask
        )
        logits_square_sum = (
            jnp.sum(jnp.square(outputs.move_logits), dtype=jnp.float32)
            + jnp.sum(jnp.square(outputs.build_logits), dtype=jnp.float32)
            + jnp.sum(jnp.square(outputs.type_logits), dtype=jnp.float32)
        )
        logits_count = outputs.move_logits.size + outputs.build_logits.size + outputs.type_logits.size
        return (
            P.log_prob(distribution, action),
            P.entropies(distribution),
            distribution.type_logp[P.TYPE_BUILD],
            distribution.build_any,
            logits_square_sum / jnp.float32(logits_count),
        )

    new_log_probs, entropies, build_log_probs, build_eligible, logit_means = (
        jax.vmap(score_one)(batch.actor_inputs, batch.actions)
    )
    critic_outputs = jax.vmap(
        lambda inputs: critic_forward_train(
            critic_params, inputs, compute_dtype
        )
    )(batch.critic_inputs)
    full_predictions = critic_outputs.full_value.astype(jnp.float32)
    opening_predictions = critic_outputs.opening_value.astype(jnp.float32)
    opening_mask = jnp.asarray(batch.opening_mask, dtype=bool)
    full_mask = ~opening_mask
    predictions = jnp.where(
        opening_mask, opening_predictions, full_predictions
    )

    policy_loss, ratios, clipped = clipped_policy_objective(
        new_log_probs,
        batch.old_log_probs,
        batch.advantages,
        config.clip_epsilon,
        mask=actor_mask,
    )
    log_ratio = new_log_probs.astype(jnp.float32) - batch.old_log_probs.astype(
        jnp.float32
    )
    if actor_mask is not None:
        log_ratio = jnp.where(actor_mask, log_ratio, jnp.float32(0.0))
    full_value_loss = masked_clipped_value_objective(
        full_predictions,
        batch.old_values,
        batch.returns,
        full_mask,
        config.value_clip_epsilon,
    )
    opening_value_loss = masked_clipped_value_objective(
        opening_predictions,
        batch.old_values,
        batch.returns,
        opening_mask,
        config.value_clip_epsilon,
    )
    opening_sample_frequency = jnp.mean(
        opening_mask.astype(jnp.float32), dtype=jnp.float32
    )
    value_loss = (
        (jnp.float32(1.0) - opening_sample_frequency) * full_value_loss
        + opening_sample_frequency * opening_value_loss
    )
    mean_entropies = actor_mean(entropies)
    entropy_bonus = (
        jnp.float32(config.entropy_type_coefficient) * mean_entropies[0]
        + jnp.float32(config.entropy_move_coefficient) * mean_entropies[1]
        + jnp.float32(config.entropy_build_coefficient) * mean_entropies[2]
    )
    floor_loss = build_probability_floor_loss(
        build_log_probs,
        build_eligible,
        probability_floor=config.build_floor_probability,
        coefficient=config.build_floor_coefficient,
        sample_mask=actor_mask,
    )
    total = (
        policy_loss
        + jnp.float32(config.value_loss_coefficient) * value_loss
        + floor_loss
        - entropy_bonus
    ).astype(jnp.float32)
    selected_build = batch.actions[:, 0] == P.ENGINE_KIND_BUILD
    actor_build_eligible = (
        build_eligible
        if actor_mask is None
        else build_eligible & actor_mask
    )
    eligible_build = actor_build_eligible.astype(jnp.float32)
    legal_build_counts = jax.vmap(
        lambda inputs: jnp.sum(
            inputs.build_mask, dtype=jnp.float32
        )
    )(batch.actor_inputs)
    build_site_entropies = entropies[:, 2].astype(jnp.float32)
    normalized_entropy_denominator = jnp.log(
        jnp.maximum(legal_build_counts, jnp.float32(2.0))
    )
    normalized_site_entropies = jnp.where(
        legal_build_counts > 1.0,
        build_site_entropies / normalized_entropy_denominator,
        jnp.float32(0.0),
    )
    eligible_build_probability_sum = jnp.sum(
        jnp.where(
            actor_build_eligible,
            jnp.exp(build_log_probs.astype(jnp.float32)),
            jnp.float32(0.0),
        ),
        dtype=jnp.float32,
    )
    eligible_build_count = jnp.sum(eligible_build, dtype=jnp.float32)
    actor_sample_count = (
        jnp.asarray(batch.actions.shape[0], dtype=jnp.float32)
        if actor_mask is None
        else jnp.sum(actor_mask.astype(jnp.float32), dtype=jnp.float32)
    )
    diagnostics = LossDiagnostics(
        total_loss=total,
        policy_loss=policy_loss,
        value_loss=value_loss,
        full_value_loss=full_value_loss,
        opening_value_loss=opening_value_loss,
        opening_sample_frequency=opening_sample_frequency,
        entropy_type=mean_entropies[0],
        entropy_move=mean_entropies[1],
        entropy_build=mean_entropies[2],
        build_floor_loss=floor_loss,
        approximate_kl=actor_mean(
            (ratios - jnp.float32(1.0)) - log_ratio
        ),
        clip_fraction=actor_mean(clipped.astype(jnp.float32)),
        eligible_build_frequency=actor_mean(eligible_build),
        eligible_build_probability_sum=eligible_build_probability_sum,
        eligible_build_count=eligible_build_count,
        eligible_build_site_entropy_sum=jnp.sum(
            jnp.where(
                actor_build_eligible,
                build_site_entropies,
                jnp.float32(0.0),
            ),
            dtype=jnp.float32,
        ),
        eligible_build_site_entropy_normalized_sum=jnp.sum(
            jnp.where(
                actor_build_eligible,
                normalized_site_entropies,
                jnp.float32(0.0),
            ),
            dtype=jnp.float32,
        ),
        selected_build_frequency=actor_mean(
            selected_build.astype(jnp.float32)
        ),
        selected_build_count=jnp.sum(
            jnp.where(
                actor_mask if actor_mask is not None else True,
                selected_build,
                False,
            ).astype(jnp.float32),
            dtype=jnp.float32,
        ),
        actor_logit_rms=jnp.sqrt(actor_mean(logit_means)),
        critic_value_rms=jnp.sqrt(
            jnp.mean(jnp.square(predictions), dtype=jnp.float32)
        ),
        actor_sample_count=actor_sample_count,
    )
    return total, diagnostics


def _tree_squared_norm(*trees):
    terms = [
        jnp.sum(jnp.square(leaf.astype(jnp.float32)), dtype=jnp.float32)
        for tree in trees
        for leaf in jax.tree.leaves(tree)
    ]
    return sum(terms, jnp.float32(0.0))


def _adam_update(
    actor_params,
    critic_params,
    optimizer,
    actor_grad,
    critic_grad,
    config,
    *,
    decay_gradient_steps: int | None = None,
):
    def clip_gradient(gradient, max_norm):
        norm = jnp.sqrt(_tree_squared_norm(gradient))
        scale = jnp.minimum(
            jnp.float32(1.0),
            jnp.float32(max_norm) / jnp.maximum(norm, 1.0e-12),
        )
        gradient = jax.tree.map(
            lambda value: value.astype(jnp.float32) * scale,
            gradient,
        )
        return gradient, norm, norm * scale

    actor_grad, actor_norm, actor_clipped_norm = clip_gradient(
        actor_grad, config.actor_max_grad_norm
    )
    critic_grad, critic_norm, critic_clipped_norm = clip_gradient(
        critic_grad, config.critic_max_grad_norm
    )
    beta1 = jnp.float32(config.adam_beta1)
    beta2 = jnp.float32(config.adam_beta2)

    def moments(m, v, grad):
        return (
            beta1 * m + (1.0 - beta1) * grad,
            beta2 * v + (1.0 - beta2) * jnp.square(grad),
        )

    def update_moments(m_tree, v_tree, gradient_tree):
        m_leaves, definition = jax.tree.flatten(m_tree)
        v_leaves, v_definition = jax.tree.flatten(v_tree)
        gradient_leaves, gradient_definition = jax.tree.flatten(gradient_tree)
        if definition != v_definition or definition != gradient_definition:
            raise ValueError("Adam moment and gradient trees must match")
        updated = [
            moments(m, v, gradient)
            for m, v, gradient in zip(
                m_leaves, v_leaves, gradient_leaves, strict=True
            )
        ]
        return (
            jax.tree.unflatten(definition, [pair[0] for pair in updated]),
            jax.tree.unflatten(definition, [pair[1] for pair in updated]),
        )

    actor_m, actor_v = update_moments(
        optimizer.actor_m, optimizer.actor_v, actor_grad
    )
    critic_m, critic_v = update_moments(
        optimizer.critic_m, optimizer.critic_v, critic_grad
    )
    next_step = optimizer.step + jnp.int32(1)
    correction1 = 1.0 - jnp.power(beta1, next_step.astype(jnp.float32))
    correction2 = 1.0 - jnp.power(beta2, next_step.astype(jnp.float32))
    rate = learning_rate(
        config,
        optimizer.step,
        decay_gradient_steps=decay_gradient_steps,
    )

    def update(params, m, v):
        m_hat = m / correction1
        v_hat = v / correction2
        return params - rate * m_hat / (
            jnp.sqrt(v_hat) + jnp.float32(config.adam_epsilon)
        )

    actor_params = jax.tree.map(update, actor_params, actor_m, actor_v)
    critic_params = jax.tree.map(update, critic_params, critic_m, critic_v)
    return (
        actor_params,
        critic_params,
        AdamState(actor_m, actor_v, critic_m, critic_v, next_step),
        actor_norm,
        actor_clipped_norm,
        critic_norm,
        critic_clipped_norm,
        rate,
    )


def _aggregate_minibatch_diagnostics(
    diagnostics: _MinibatchDiagnostics,
    *,
    actor_masked: bool = False,
) -> PPODiagnostics:
    if type(actor_masked) is not bool:
        raise TypeError("actor_masked must be a bool")
    losses = diagnostics.losses

    def mean(value):
        return jnp.mean(value, axis=0, dtype=jnp.float32)

    if actor_masked:
        actor_counts = losses.actor_sample_count.astype(jnp.float32)
        actor_count = jnp.sum(actor_counts, axis=0, dtype=jnp.float32)

        def actor_mean(value):
            weighted = jnp.sum(
                value.astype(jnp.float32) * actor_counts,
                axis=0,
                dtype=jnp.float32,
            )
            return jnp.where(
                actor_count > 0.0,
                weighted / jnp.maximum(actor_count, jnp.float32(1.0)),
                jnp.float32(0.0),
            )

        max_approximate_kl = jnp.where(
            actor_count > 0.0,
            jnp.max(
                jnp.where(
                    actor_counts > 0.0,
                    losses.approximate_kl,
                    -jnp.inf,
                ),
                axis=0,
            ),
            jnp.float32(0.0),
        )
    else:
        # Keep the Stage 6--9 reduction jaxpr and rounding unchanged.
        actor_mean = mean
        max_approximate_kl = jnp.max(losses.approximate_kl, axis=0)

    eligible_count = jnp.sum(
        losses.eligible_build_count, axis=0, dtype=jnp.float32
    )
    eligible_probability = jnp.where(
        eligible_count > 0.0,
        jnp.sum(
            losses.eligible_build_probability_sum,
            axis=0,
            dtype=jnp.float32,
        )
        / eligible_count,
        jnp.float32(0.0),
    )
    eligible_site_entropy = jnp.where(
        eligible_count > 0.0,
        jnp.sum(
            losses.eligible_build_site_entropy_sum,
            axis=0,
            dtype=jnp.float32,
        )
        / eligible_count,
        jnp.float32(0.0),
    )
    eligible_site_entropy_normalized = jnp.where(
        eligible_count > 0.0,
        jnp.sum(
            losses.eligible_build_site_entropy_normalized_sum,
            axis=0,
            dtype=jnp.float32,
        )
        / eligible_count,
        jnp.float32(0.0),
    )
    selected_count = jnp.sum(
        losses.selected_build_count, axis=0, dtype=jnp.float32
    )
    opening_frequencies = losses.opening_sample_frequency.astype(jnp.float32)
    full_frequencies = jnp.float32(1.0) - opening_frequencies

    def phase_mean(value, frequencies):
        total_frequency = jnp.sum(frequencies, axis=0, dtype=jnp.float32)
        weighted = jnp.sum(
            value * frequencies, axis=0, dtype=jnp.float32
        )
        return jnp.where(
            total_frequency > 0.0,
            weighted / jnp.maximum(total_frequency, jnp.float32(1.0e-12)),
            jnp.float32(0.0),
        )

    return PPODiagnostics(
        total_loss=mean(losses.total_loss),
        policy_loss=actor_mean(losses.policy_loss),
        value_loss=mean(losses.value_loss),
        full_value_loss=phase_mean(
            losses.full_value_loss, full_frequencies
        ),
        opening_value_loss=phase_mean(
            losses.opening_value_loss, opening_frequencies
        ),
        opening_sample_frequency=mean(opening_frequencies),
        entropy_type=actor_mean(losses.entropy_type),
        entropy_move=actor_mean(losses.entropy_move),
        entropy_build=actor_mean(losses.entropy_build),
        build_floor_loss=actor_mean(losses.build_floor_loss),
        approximate_kl=actor_mean(losses.approximate_kl),
        max_approximate_kl=max_approximate_kl,
        clip_fraction=actor_mean(losses.clip_fraction),
        eligible_build_frequency=actor_mean(
            losses.eligible_build_frequency
        ),
        eligible_build_probability=eligible_probability,
        eligible_build_site_entropy=eligible_site_entropy,
        eligible_build_site_entropy_normalized=(
            eligible_site_entropy_normalized
        ),
        selected_build_frequency=actor_mean(
            losses.selected_build_frequency
        ),
        selected_build_probability=jnp.where(
            eligible_count > 0.0,
            selected_count / eligible_count,
            jnp.float32(0.0),
        ),
        actor_logit_rms=actor_mean(losses.actor_logit_rms),
        critic_value_rms=mean(losses.critic_value_rms),
        actor_gradient_norm=mean(diagnostics.actor_gradient_norm),
        actor_clipped_gradient_norm=mean(
            diagnostics.actor_clipped_gradient_norm
        ),
        critic_gradient_norm=mean(diagnostics.critic_gradient_norm),
        critic_clipped_gradient_norm=mean(
            diagnostics.critic_clipped_gradient_norm
        ),
        max_actor_gradient_norm=jnp.max(
            diagnostics.actor_gradient_norm, axis=0
        ),
        max_critic_gradient_norm=jnp.max(
            diagnostics.critic_gradient_norm, axis=0
        ),
        learning_rate=mean(diagnostics.learning_rate),
        advantage_mean=mean(diagnostics.advantage_mean),
        advantage_std=mean(diagnostics.advantage_std),
    )


def _make_ppo_update(config: PPOConfig, *, actor_masked: bool):
    if not isinstance(config, PPOConfig):
        raise TypeError("config must be a PPOConfig")
    if type(actor_masked) is not bool:
        raise TypeError("actor_masked must be a bool")

    def update(
        state: LearnerState,
        chunk: R.RolloutChunk,
        actor_training_mask,
    ):
        time_count, batch_size, sample_count = _sample_shape(chunk.steps)
        if time_count != config.rollout_length:
            raise ValueError(
                f"rollout time axis must match configured rollout_length "
                f"{config.rollout_length}, got {time_count}"
            )
        if sample_count % config.num_minibatches:
            raise ValueError(
                f"{sample_count} samples must divide into "
                f"{config.num_minibatches} minibatches"
            )
        decay_gradient_steps = resolve_decay_gradient_steps(
            config, batch_size
        )
        if actor_masked:
            actor_training_mask = jnp.asarray(actor_training_mask)
            expected_mask_shape = (batch_size, R.NUM_PLAYERS)
            if actor_training_mask.shape != expected_mask_shape:
                raise ValueError(
                    "actor_training_mask must have shape "
                    f"{expected_mask_shape}, got {actor_training_mask.shape}"
                )
            if actor_training_mask.dtype != jnp.bool_:
                raise TypeError("actor_training_mask must have dtype bool")
            advantage_mask = jnp.broadcast_to(
                actor_training_mask[None, :, :],
                chunk.steps.rewards.shape,
            )
        else:
            if actor_training_mask is not None:
                raise ValueError(
                    "the all-seat PPO path does not accept an actor mask"
                )
            advantage_mask = None
        values, bootstrap_values = _select_rollout_value_streams(chunk.steps)
        gae = generalized_advantage_estimate(
            chunk.steps.rewards,
            values,
            bootstrap_values,
            chunk.steps.reset,
            gamma=config.gamma,
            gae_lambda=config.gae_lambda,
        )
        normalized = normalize_advantages(
            gae.values, mask=advantage_mask
        )
        next_rng, shuffle_rng = jrandom.split(state.rng_key)
        epoch_keys = jrandom.split(shuffle_rng, config.num_epochs)
        permutations = jax.vmap(
            lambda key: jrandom.permutation(key, sample_count)
        )(epoch_keys)
        minibatch_size = sample_count // config.num_minibatches
        minibatches = permutations.reshape(
            config.num_epochs * config.num_minibatches, minibatch_size
        )

        def minibatch_step(carry, indices):
            actor_params, critic_params, optimizer = carry
            batch = gather_minibatch(
                chunk.steps,
                normalized.values,
                gae.returns,
                indices,
                actor_training_mask=actor_training_mask,
            )
            (loss, losses), (actor_grad, critic_grad) = jax.value_and_grad(
                _loss, argnums=(0, 1), has_aux=True
            )(actor_params, critic_params, batch, config)
            del loss
            (
                actor_params,
                critic_params,
                optimizer,
                actor_gradient_norm,
                actor_clipped_gradient_norm,
                critic_gradient_norm,
                critic_clipped_gradient_norm,
                rate,
            ) = _adam_update(
                actor_params,
                critic_params,
                optimizer,
                actor_grad,
                critic_grad,
                config,
                decay_gradient_steps=decay_gradient_steps,
            )
            diagnostics = _MinibatchDiagnostics(
                losses=losses,
                actor_gradient_norm=actor_gradient_norm,
                actor_clipped_gradient_norm=actor_clipped_gradient_norm,
                critic_gradient_norm=critic_gradient_norm,
                critic_clipped_gradient_norm=critic_clipped_gradient_norm,
                learning_rate=rate,
                advantage_mean=normalized.mean,
                advantage_std=normalized.std,
            )
            return (actor_params, critic_params, optimizer), diagnostics

        (actor_params, critic_params, optimizer), diagnostics = jax.lax.scan(
            minibatch_step,
            (state.actor_params, state.critic_params, state.optimizer_state),
            minibatches,
        )
        diagnostics = _aggregate_minibatch_diagnostics(
            diagnostics, actor_masked=actor_masked
        )
        next_state = LearnerState(
            actor_params=actor_params,
            critic_params=critic_params,
            optimizer_state=optimizer,
            rng_key=next_rng,
            update_step=state.update_step + jnp.int32(1),
            environment_steps=increment_environment_steps(
                state.environment_steps,
                time_count * batch_size,
            ),
        )
        return next_state, diagnostics

    if actor_masked:
        return jax.jit(update)
    return jax.jit(lambda state, chunk: update(state, chunk, None))


def make_ppo_update(config: PPOConfig):
    """Build the Stage 6 all-seat PPO update over one rollout chunk."""
    return _make_ppo_update(config, actor_masked=False)


def make_population_ppo_update(config: PPOConfig):
    """Build Stage 10 PPO with a runtime (B,2) actor-training mask.

    The centralized critic continues to learn from both seat perspectives.
    Only actor-side advantage normalization, PPO, entropy, build-floor, KL,
    clipping, and action diagnostics use the supplied learner-controlled mask.
    """
    return _make_ppo_update(config, actor_masked=True)


def tree_statistics(tree) -> dict[str, float]:
    """Host-side per-leaf RMS/max statistics for early-update diagnostics."""
    result = {}
    for path, leaf in jax.tree_util.tree_flatten_with_path(tree)[0]:
        name_parts = []
        for key in path:
            if hasattr(key, "key"):
                name_parts.append(str(key.key))
            elif hasattr(key, "idx"):
                name_parts.append(str(key.idx))
            elif hasattr(key, "name"):
                name_parts.append(str(key.name))
            else:
                name_parts.append(str(key))
        value = jnp.asarray(leaf, dtype=jnp.float32)
        prefix = ".".join(name_parts)
        result[f"{prefix}.rms"] = float(jnp.sqrt(jnp.mean(jnp.square(value))))
        result[f"{prefix}.max_abs"] = float(jnp.max(jnp.abs(value)))
    return result
