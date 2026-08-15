"""Run4 PPO and optimizer primitives.

This module is intentionally independent of the frozen Stage 6--10 learner
and of any particular Run4 network parameter schema.  Parameters, gradients,
and EMA weights are ordinary nested JAX pytrees; the forthcoming Transformer
can therefore use these helpers without teaching the optimizer about layer
names or model structure.

The defaults reproduce the transferable parts of the released AverageJoe
recipe: sparse W/D/L returns, ``gamma=1``, GAE 0.9, top-25% absolute-advantage
selection, one PPO epoch, an HL-Gauss categorical value, global gradient
clipping, power-law learning-rate and entropy schedules, and EMA 0.999.

Run4 treats the competition turn cap as a real draw, not as an artificial time
limit.  :func:`sparse_wdl_gae` consequently zero-bootstraps both decisive
terminations and hard-draw truncations.  Only an unfinished rollout tail may
use the supplied bootstrap value.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.scipy.special import ndtr

from training import policy as P


VALUE_BINS = 128
VALUE_MIN = -1.0
VALUE_MAX = 1.0
HL_GAUSS_SIGMA = 0.04

DEFAULT_GAMMA = 1.0
DEFAULT_GAE_LAMBDA = 0.90
DEFAULT_CLIP_EPSILON = 0.20
DEFAULT_VALUE_COEFFICIENT = 0.50
DEFAULT_GRADIENT_CLIP = 0.267
DEFAULT_ADVANTAGE_TOP_FRACTION = 0.25

DEFAULT_ADAM_BETA1 = 0.9
DEFAULT_ADAM_BETA2 = 0.999
DEFAULT_ADAM_EPSILON = 1.0e-8
DEFAULT_EMA_DECAY = 0.999
DEFAULT_REFERENCE_BATCH_SAMPLES = 524_288

DEFAULT_LR_NUMERATOR = 0.50
DEFAULT_LR_EXPONENT = 1.10
DEFAULT_LR_MIN = 5.0e-6
DEFAULT_LR_MAX = 1.0e-4
DEFAULT_ENTROPY_START = 0.05
DEFAULT_ENTROPY_EXPONENT = 0.20
DEFAULT_ENTROPY_MIN = 0.001


class AdvantageTargets(NamedTuple):
    """GAE policy advantages and matching categorical-value targets."""

    advantages: jnp.ndarray
    returns: jnp.ndarray


class NormalizedAdvantages(NamedTuple):
    """Normalized advantages plus the pre-normalization moments."""

    values: jnp.ndarray
    mean: jnp.ndarray
    std: jnp.ndarray


class AdvantageSelection(NamedTuple):
    """Flat top-absolute-advantage indices and their signed values."""

    indices: jnp.ndarray
    advantages: jnp.ndarray
    absolute_advantages: jnp.ndarray


class PPOLoss(NamedTuple):
    """Scalar PPO objective and finite update diagnostics."""

    total: jnp.ndarray
    policy: jnp.ndarray
    value: jnp.ndarray
    entropy: jnp.ndarray
    approximate_kl: jnp.ndarray
    clip_fraction: jnp.ndarray
    ratio_mean: jnp.ndarray


class AdamState(NamedTuple):
    """Generic Adam moments for an arbitrary nested parameter pytree."""

    count: jnp.ndarray
    first_moment: object
    second_moment: object


class GradientUpdate(NamedTuple):
    """One globally clipped Adam update and its norm evidence."""

    params: object
    optimizer: AdamState
    gradient_norm: jnp.ndarray
    clipped_gradient_norm: jnp.ndarray


class LearnerState(NamedTuple):
    """Exact-resume Run4 learner state independent of network structure."""

    online_params: object
    ema_params: object
    optimizer: AdamState
    update_step: jnp.ndarray
    learner_samples: jnp.ndarray
    rng_key: jnp.ndarray


def _finite_number(name: str, value) -> float:
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def _probability(name: str, value, *, include_zero: bool = False) -> float:
    value = _finite_number(name, value)
    lower_valid = value >= 0.0 if include_zero else value > 0.0
    if not lower_valid or value > 1.0:
        interval = "[0, 1]" if include_zero else "(0, 1]"
        raise ValueError(f"{name} must be in {interval}")
    return value


def _runtime_scalar(name: str, value) -> jnp.ndarray:
    """Normalize a possibly traced runtime scalar without a host transfer."""

    scalar = jnp.asarray(value, dtype=jnp.float32)
    if scalar.shape != ():
        raise ValueError(f"{name} must be a scalar")
    if type(value) in (int, float) and not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return scalar


def sparse_wdl_rewards(winners, terminated, perspective_seats) -> jnp.ndarray:
    """Return exact sparse terminal W/D/L rewards for arbitrary perspectives."""

    winners = jnp.asarray(winners, dtype=jnp.int32)
    terminated = jnp.asarray(terminated, dtype=jnp.bool_)
    perspective_seats = jnp.asarray(perspective_seats, dtype=jnp.int32)
    try:
        shape = jnp.broadcast_shapes(
            winners.shape, terminated.shape, perspective_seats.shape
        )
    except ValueError as error:
        raise ValueError(
            "winner, termination, and perspective shapes must broadcast"
        ) from error
    winners = jnp.broadcast_to(winners, shape)
    terminated = jnp.broadcast_to(terminated, shape)
    perspective_seats = jnp.broadcast_to(perspective_seats, shape)
    won = winners == perspective_seats
    lost = winners == (jnp.int32(1) - perspective_seats)
    outcome = won.astype(jnp.float32) - lost.astype(jnp.float32)
    return jnp.where(terminated, outcome, jnp.float32(0.0))


def value_bin_centers(
    *,
    num_bins: int = VALUE_BINS,
    value_min: float = VALUE_MIN,
    value_max: float = VALUE_MAX,
) -> jnp.ndarray:
    """Return the float32 centers of the categorical value support."""

    if type(num_bins) is not int or num_bins < 2:
        raise ValueError("num_bins must be an integer of at least two")
    value_min = _finite_number("value_min", value_min)
    value_max = _finite_number("value_max", value_max)
    if value_min >= value_max:
        raise ValueError("value_min must be less than value_max")
    return jnp.linspace(
        jnp.float32(value_min),
        jnp.float32(value_max),
        num_bins,
        dtype=jnp.float32,
    )


def hl_gauss_targets(
    targets,
    *,
    num_bins: int = VALUE_BINS,
    value_min: float = VALUE_MIN,
    value_max: float = VALUE_MAX,
    sigma: float = HL_GAUSS_SIGMA,
) -> jnp.ndarray:
    """Encode scalar values as normalized histogram-loss Gaussian targets.

    Each bin receives the Gaussian probability mass in the half-bin interval
    around its center, matching the released training implementation.  Values
    are clipped to the representable support before encoding, and the retained
    mass is normalized so every row sums to one even at the two endpoints.
    """

    sigma = _finite_number("sigma", sigma)
    if sigma <= 0.0:
        raise ValueError("sigma must be positive")
    centers = value_bin_centers(
        num_bins=num_bins, value_min=value_min, value_max=value_max
    )
    values = jnp.asarray(targets, dtype=jnp.float32)
    values = jnp.clip(values, jnp.float32(value_min), jnp.float32(value_max))
    half_width = jnp.float32(
        (float(value_max) - float(value_min)) / (num_bins - 1) / 2.0
    )
    scaled_upper = (
        centers + half_width - values[..., None]
    ) / jnp.float32(sigma)
    scaled_lower = (
        centers - half_width - values[..., None]
    ) / jnp.float32(sigma)
    probabilities = ndtr(scaled_upper) - ndtr(scaled_lower)
    normalizer = jnp.sum(probabilities, axis=-1, keepdims=True)
    return probabilities / jnp.maximum(normalizer, jnp.float32(1.0e-8))


def hl_gauss_expectation(
    logits,
    *,
    num_bins: int = VALUE_BINS,
    value_min: float = VALUE_MIN,
    value_max: float = VALUE_MAX,
) -> jnp.ndarray:
    """Decode categorical value logits to their float32 expectation."""

    logits = jnp.asarray(logits, dtype=jnp.float32)
    if logits.ndim < 1 or logits.shape[-1] != num_bins:
        raise ValueError(
            f"value logits must end in {num_bins} bins, got {logits.shape}"
        )
    centers = value_bin_centers(
        num_bins=num_bins, value_min=value_min, value_max=value_max
    )
    probabilities = jax.nn.softmax(logits, axis=-1)
    return jnp.sum(probabilities * centers, axis=-1, dtype=jnp.float32)


def hl_gauss_cross_entropy(
    logits,
    targets,
    *,
    num_bins: int = VALUE_BINS,
    value_min: float = VALUE_MIN,
    value_max: float = VALUE_MAX,
    sigma: float = HL_GAUSS_SIGMA,
) -> jnp.ndarray:
    """Return unreduced HL-Gauss cross entropy for every value sample."""

    logits = jnp.asarray(logits, dtype=jnp.float32)
    targets = jnp.asarray(targets, dtype=jnp.float32)
    if logits.shape != targets.shape + (num_bins,):
        raise ValueError(
            "value logits must have target shape plus the bin axis: "
            f"got {logits.shape} and {targets.shape}"
        )
    target_probabilities = hl_gauss_targets(
        targets,
        num_bins=num_bins,
        value_min=value_min,
        value_max=value_max,
        sigma=sigma,
    )
    return -jnp.sum(
        target_probabilities * jax.nn.log_softmax(logits, axis=-1),
        axis=-1,
        dtype=jnp.float32,
    )


def sparse_wdl_gae(
    rewards,
    values,
    terminated,
    hard_draw_truncated,
    rollout_bootstrap,
    *,
    gamma: float = DEFAULT_GAMMA,
    gae_lambda: float = DEFAULT_GAE_LAMBDA,
) -> AdvantageTargets:
    """Compute GAE with zero bootstrap at all real competition boundaries.

    Inputs are time-major and may have arbitrary trailing batch/seat axes.
    ``terminated`` and ``hard_draw_truncated`` must have exactly the same shape
    as rewards.  A decisive termination carries its sparse ``+1/-1`` reward;
    a hard draw carries zero.  Both stop the recursion and force the successor
    value to zero.  ``rollout_bootstrap`` is used only after the final element
    and only if that tail is unfinished.
    """

    gamma = _probability("gamma", gamma)
    gae_lambda = _probability("gae_lambda", gae_lambda, include_zero=True)
    rewards = jnp.asarray(rewards, dtype=jnp.float32)
    values = jnp.asarray(values, dtype=jnp.float32)
    terminated = jnp.asarray(terminated, dtype=jnp.bool_)
    hard_draw_truncated = jnp.asarray(hard_draw_truncated, dtype=jnp.bool_)
    rollout_bootstrap = jnp.asarray(rollout_bootstrap, dtype=jnp.float32)
    if rewards.ndim < 1 or rewards.shape[0] == 0:
        raise ValueError("GAE inputs must have a nonempty time axis")
    if values.shape != rewards.shape:
        raise ValueError("values must have the same shape as rewards")
    def broadcast_boundary(name, boundary):
        if boundary.shape == rewards.shape[:-1]:
            boundary = boundary[..., None]
        try:
            return jnp.broadcast_to(boundary, rewards.shape)
        except ValueError as error:
            raise ValueError(
                f"{name} must broadcast to reward shape {rewards.shape}, "
                f"got {boundary.shape}"
            ) from error

    terminated = broadcast_boundary("terminated", terminated)
    hard_draw_truncated = broadcast_boundary(
        "hard_draw_truncated", hard_draw_truncated
    )
    if rollout_bootstrap.shape != rewards.shape[1:]:
        raise ValueError(
            "rollout_bootstrap must have the reward trailing shape: "
            f"got {rollout_bootstrap.shape} and {rewards.shape[1:]}"
        )

    done = terminated | hard_draw_truncated
    successor_values = jnp.concatenate(
        (values[1:], rollout_bootstrap[None]), axis=0
    )
    successor_values = jnp.where(done, jnp.float32(0.0), successor_values)
    continuation = (~done).astype(jnp.float32)
    deltas = (
        rewards
        + jnp.float32(gamma) * successor_values
        - values
    )

    def reverse_step(next_advantage, inputs):
        delta, continues = inputs
        advantage = (
            delta
            + jnp.float32(gamma * gae_lambda)
            * continues
            * next_advantage
        )
        return advantage, advantage

    _, reversed_advantages = jax.lax.scan(
        reverse_step,
        jnp.zeros_like(rollout_bootstrap, dtype=jnp.float32),
        (deltas[::-1], continuation[::-1]),
    )
    advantages = reversed_advantages[::-1]
    return AdvantageTargets(
        advantages=advantages,
        returns=advantages + values,
    )


def normalize_advantages(
    advantages,
    *,
    epsilon: float = 1.0e-8,
) -> NormalizedAdvantages:
    """Normalize one complete rollout in float32."""

    epsilon = _finite_number("epsilon", epsilon)
    if epsilon <= 0.0:
        raise ValueError("epsilon must be positive")
    advantages = jnp.asarray(advantages, dtype=jnp.float32)
    if advantages.size == 0:
        raise ValueError("advantages must not be empty")
    mean = jnp.mean(advantages, dtype=jnp.float32)
    variance = jnp.mean(
        jnp.square(advantages - mean), dtype=jnp.float32
    )
    std = jnp.sqrt(variance)
    normalized = (advantages - mean) / jnp.maximum(
        std, jnp.float32(epsilon)
    )
    return NormalizedAdvantages(normalized, mean, std)


def selected_sample_count(
    total_samples: int,
    *,
    fraction: float = DEFAULT_ADVANTAGE_TOP_FRACTION,
    minibatch_size: int,
) -> int:
    """Round the top-fraction budget down to complete minibatches."""

    if type(total_samples) is not int or total_samples <= 0:
        raise ValueError("total_samples must be a positive int")
    if type(minibatch_size) is not int or minibatch_size <= 0:
        raise ValueError("minibatch_size must be a positive int")
    fraction = _probability("fraction", fraction)
    requested = int(total_samples * fraction)
    selected = requested - requested % minibatch_size
    if selected < minibatch_size:
        raise ValueError(
            "top-advantage fraction retains less than one complete minibatch"
        )
    return selected


def select_top_advantages(
    normalized_advantages,
    *,
    fraction: float = DEFAULT_ADVANTAGE_TOP_FRACTION,
    minibatch_size: int,
) -> AdvantageSelection:
    """Select complete minibatches by absolute normalized advantage.

    The returned ``advantages`` preserve their signs.  Only the ranking uses
    absolute magnitude, so unusually bad actions are retained alongside
    unusually good ones.  Indices address the row-major flattened rollout.
    """

    advantages = jnp.asarray(normalized_advantages, dtype=jnp.float32)
    if advantages.size == 0:
        raise ValueError("normalized_advantages must not be empty")
    count = selected_sample_count(
        advantages.size,
        fraction=fraction,
        minibatch_size=minibatch_size,
    )
    flat = advantages.reshape(-1)
    absolute, indices = jax.lax.top_k(jnp.abs(flat), count)
    return AdvantageSelection(
        indices=indices.astype(jnp.int32),
        advantages=flat[indices],
        absolute_advantages=absolute,
    )


def hierarchical_joint_entropy(distribution: P.PolicyDist) -> jnp.ndarray:
    """Return entropy of the actual hierarchical move/build/pass policy.

    ``Policy.entropies`` reports the two site entropies conditionally.  The
    entropy of the joint action distribution weights those terms by the type
    probabilities rather than adding all three components unconditionally.
    """

    if not isinstance(distribution, P.PolicyDist):
        raise TypeError("distribution must be a training.policy.PolicyDist")
    components = P.entropies(distribution).astype(jnp.float32)
    type_probabilities = jnp.exp(
        distribution.type_logp.astype(jnp.float32)
    )
    return (
        components[0]
        + type_probabilities[P.TYPE_MOVE] * components[1]
        + type_probabilities[P.TYPE_BUILD] * components[2]
    ).astype(jnp.float32)


def ppo_loss(
    new_log_probs,
    old_log_probs,
    advantages,
    value_logits,
    value_targets,
    joint_entropies,
    *,
    entropy_coefficient,
    clip_epsilon: float = DEFAULT_CLIP_EPSILON,
    value_coefficient: float = DEFAULT_VALUE_COEFFICIENT,
    num_bins: int = VALUE_BINS,
    value_min: float = VALUE_MIN,
    value_max: float = VALUE_MAX,
    sigma: float = HL_GAUSS_SIGMA,
) -> PPOLoss:
    """Return PPO's clipped policy plus categorical-value objective."""

    clip_epsilon = _finite_number("clip_epsilon", clip_epsilon)
    value_coefficient = _finite_number(
        "value_coefficient", value_coefficient
    )
    entropy_coefficient = _runtime_scalar(
        "entropy_coefficient", entropy_coefficient
    )
    if clip_epsilon <= 0.0:
        raise ValueError("clip_epsilon must be positive")
    if value_coefficient < 0.0:
        raise ValueError("value coefficient must be nonnegative")

    new_log_probs = jnp.asarray(new_log_probs, dtype=jnp.float32)
    old_log_probs = jnp.asarray(old_log_probs, dtype=jnp.float32)
    advantages = jnp.asarray(advantages, dtype=jnp.float32)
    value_targets = jnp.asarray(value_targets, dtype=jnp.float32)
    joint_entropies = jnp.asarray(joint_entropies, dtype=jnp.float32)
    sample_shape = advantages.shape
    for name, value in (
        ("new_log_probs", new_log_probs),
        ("old_log_probs", old_log_probs),
        ("value_targets", value_targets),
        ("joint_entropies", joint_entropies),
    ):
        if value.shape != sample_shape:
            raise ValueError(
                f"{name} must have advantage shape {sample_shape}, "
                f"got {value.shape}"
            )
    if advantages.size == 0:
        raise ValueError("PPO batch must not be empty")

    log_ratio = new_log_probs - old_log_probs
    ratios = jnp.exp(log_ratio)
    clipped_ratios = jnp.clip(
        ratios,
        jnp.float32(1.0 - clip_epsilon),
        jnp.float32(1.0 + clip_epsilon),
    )
    policy = -jnp.mean(
        jnp.minimum(ratios * advantages, clipped_ratios * advantages),
        dtype=jnp.float32,
    )
    value = jnp.mean(
        hl_gauss_cross_entropy(
            value_logits,
            value_targets,
            num_bins=num_bins,
            value_min=value_min,
            value_max=value_max,
            sigma=sigma,
        ),
        dtype=jnp.float32,
    )
    entropy = jnp.mean(joint_entropies, dtype=jnp.float32)
    total = (
        policy
        + jnp.float32(value_coefficient) * value
        - entropy_coefficient * entropy
    )
    approximate_kl = jnp.mean(
        (ratios - jnp.float32(1.0)) - log_ratio,
        dtype=jnp.float32,
    )
    clip_fraction = jnp.mean(
        (jnp.abs(ratios - jnp.float32(1.0)) > clip_epsilon).astype(
            jnp.float32
        ),
        dtype=jnp.float32,
    )
    return PPOLoss(
        total=total,
        policy=policy,
        value=value,
        entropy=entropy,
        approximate_kl=approximate_kl,
        clip_fraction=clip_fraction,
        ratio_mean=jnp.mean(ratios, dtype=jnp.float32),
    )


def sample_schedule_progress(
    learner_samples,
    *,
    reference_batch_samples: int = DEFAULT_REFERENCE_BATCH_SAMPLES,
) -> jnp.ndarray:
    """Return completed published-size learner batches as a float32 scalar."""

    if type(reference_batch_samples) is not int or reference_batch_samples <= 0:
        raise ValueError("reference_batch_samples must be a positive int")
    samples = jnp.asarray(learner_samples, dtype=jnp.float32)
    if samples.shape != ():
        raise ValueError("learner_samples must be a scalar")
    if type(learner_samples) in (int, float) and (
        not math.isfinite(learner_samples) or learner_samples < 0
    ):
        raise ValueError("learner_samples must be finite and nonnegative")
    return jnp.maximum(samples, jnp.float32(0.0)) / jnp.float32(
        reference_batch_samples
    )


def learning_rate_schedule(
    learner_samples,
    *,
    reference_batch_samples: int = DEFAULT_REFERENCE_BATCH_SAMPLES,
    numerator: float = DEFAULT_LR_NUMERATOR,
    exponent: float = DEFAULT_LR_EXPONENT,
    minimum: float = DEFAULT_LR_MIN,
    maximum: float = DEFAULT_LR_MAX,
) -> jnp.ndarray:
    """Published power-law LR on the Run4.1 learner-sample clock."""

    numerator = _finite_number("numerator", numerator)
    exponent = _finite_number("exponent", exponent)
    minimum = _finite_number("minimum", minimum)
    maximum = _finite_number("maximum", maximum)
    if numerator <= 0.0 or exponent <= 0.0:
        raise ValueError("numerator and exponent must be positive")
    if minimum <= 0.0 or minimum > maximum:
        raise ValueError("learning-rate bounds must satisfy 0 < min <= max")
    iteration = sample_schedule_progress(
        learner_samples,
        reference_batch_samples=reference_batch_samples,
    ) + jnp.float32(1.0)
    raw = jnp.float32(numerator) / jnp.power(
        iteration, jnp.float32(exponent)
    )
    return jnp.clip(raw, jnp.float32(minimum), jnp.float32(maximum))


def entropy_coefficient_schedule(
    learner_samples,
    *,
    reference_batch_samples: int = DEFAULT_REFERENCE_BATCH_SAMPLES,
    start: float = DEFAULT_ENTROPY_START,
    exponent: float = DEFAULT_ENTROPY_EXPONENT,
    minimum: float = DEFAULT_ENTROPY_MIN,
) -> jnp.ndarray:
    """Published plain-entropy schedule on the learner-sample clock."""

    start = _finite_number("start", start)
    exponent = _finite_number("exponent", exponent)
    minimum = _finite_number("minimum", minimum)
    if start < 0.0 or exponent <= 0.0 or not 0.0 <= minimum <= start:
        raise ValueError(
            "entropy schedule requires start >= minimum >= 0 and exponent > 0"
        )
    iteration = sample_schedule_progress(
        learner_samples,
        reference_batch_samples=reference_batch_samples,
    ) + jnp.float32(1.0)
    raw = jnp.float32(start) / jnp.power(
        iteration, jnp.float32(exponent)
    )
    return jnp.maximum(raw, jnp.float32(minimum))


def tree_global_norm(tree) -> jnp.ndarray:
    """Compute one float32 L2 norm over every floating gradient leaf."""

    leaves = jax.tree.leaves(tree)
    if not leaves:
        raise ValueError("gradient tree must contain at least one leaf")
    terms = []
    for leaf in leaves:
        value = jnp.asarray(leaf)
        if not jnp.issubdtype(value.dtype, jnp.floating):
            raise TypeError("gradient leaves must have floating dtypes")
        terms.append(
            jnp.sum(jnp.square(value.astype(jnp.float32)), dtype=jnp.float32)
        )
    return jnp.sqrt(sum(terms, jnp.float32(0.0)))


def clip_gradients_by_global_norm(
    gradients,
    max_norm: float = DEFAULT_GRADIENT_CLIP,
):
    """Clip one complete gradient pytree by a single shared norm."""

    max_norm = _finite_number("max_norm", max_norm)
    if max_norm <= 0.0:
        raise ValueError("max_norm must be positive")
    norm = tree_global_norm(gradients)
    scale = jnp.minimum(
        jnp.float32(1.0),
        jnp.float32(max_norm) / jnp.maximum(norm, jnp.float32(1.0e-12)),
    )
    clipped = jax.tree.map(
        lambda value: value.astype(jnp.float32) * scale,
        gradients,
    )
    return clipped, norm, norm * scale


def init_adam(params) -> AdamState:
    """Initialize generic float32 Adam moments for ``params``."""

    leaves = jax.tree.leaves(params)
    if not leaves:
        raise ValueError("parameter tree must contain at least one leaf")
    for leaf in leaves:
        if not jnp.issubdtype(jnp.asarray(leaf).dtype, jnp.floating):
            raise TypeError("parameter leaves must have floating dtypes")
    zero = jax.tree.map(
        lambda value: jnp.zeros_like(value, dtype=jnp.float32), params
    )
    return AdamState(
        count=jnp.asarray(0, dtype=jnp.int32),
        first_moment=zero,
        second_moment=zero,
    )


def init_learner(params, rng_key) -> LearnerState:
    """Initialize online/EMA masters, Adam moments, counter, and learner RNG."""

    online_params = jax.tree.map(
        lambda value: jnp.asarray(value, dtype=jnp.float32), params
    )
    ema_params = init_ema(online_params)
    return LearnerState(
        online_params=online_params,
        ema_params=ema_params,
        optimizer=init_adam(online_params),
        update_step=jnp.asarray(0, dtype=jnp.int32),
        learner_samples=jnp.asarray(0, dtype=jnp.uint32),
        rng_key=rng_key,
    )


def adam_step(
    params,
    gradients,
    optimizer: AdamState,
    learning_rate,
    *,
    max_gradient_norm: float = DEFAULT_GRADIENT_CLIP,
    beta1: float = DEFAULT_ADAM_BETA1,
    beta2: float = DEFAULT_ADAM_BETA2,
    epsilon: float = DEFAULT_ADAM_EPSILON,
) -> GradientUpdate:
    """Apply globally clipped Adam to an arbitrary matching parameter tree."""

    if not isinstance(optimizer, AdamState):
        raise TypeError("optimizer must be an AdamState")
    if jax.tree.structure(params) != jax.tree.structure(gradients):
        raise ValueError("parameter and gradient tree structures must match")
    if jax.tree.structure(params) != jax.tree.structure(
        optimizer.first_moment
    ) or jax.tree.structure(params) != jax.tree.structure(
        optimizer.second_moment
    ):
        raise ValueError("parameter and Adam moment tree structures must match")
    beta1 = _probability("beta1", beta1, include_zero=True)
    beta2 = _probability("beta2", beta2, include_zero=True)
    if beta1 == 1.0 or beta2 == 1.0:
        raise ValueError("Adam betas must be less than one")
    epsilon = _finite_number("epsilon", epsilon)
    if epsilon <= 0.0:
        raise ValueError("epsilon must be positive")
    rate = jnp.asarray(learning_rate, dtype=jnp.float32)
    if rate.shape != ():
        raise ValueError("learning_rate must be a scalar")

    gradients, gradient_norm, clipped_gradient_norm = (
        clip_gradients_by_global_norm(gradients, max_gradient_norm)
    )
    first = jax.tree.map(
        lambda old, grad: (
            jnp.float32(beta1) * old
            + jnp.float32(1.0 - beta1) * grad
        ),
        optimizer.first_moment,
        gradients,
    )
    second = jax.tree.map(
        lambda old, grad: (
            jnp.float32(beta2) * old
            + jnp.float32(1.0 - beta2) * jnp.square(grad)
        ),
        optimizer.second_moment,
        gradients,
    )
    count = optimizer.count + jnp.int32(1)
    count_float = count.astype(jnp.float32)
    correction1 = jnp.float32(1.0) - jnp.power(
        jnp.float32(beta1), count_float
    )
    correction2 = jnp.float32(1.0) - jnp.power(
        jnp.float32(beta2), count_float
    )
    first_hat = jax.tree.map(lambda value: value / correction1, first)
    second_hat = jax.tree.map(lambda value: value / correction2, second)
    updated = jax.tree.map(
        lambda param, first_value, second_value: (
            param.astype(jnp.float32)
            - rate
            * first_value
            / (jnp.sqrt(second_value) + jnp.float32(epsilon))
        ),
        params,
        first_hat,
        second_hat,
    )
    return GradientUpdate(
        params=updated,
        optimizer=AdamState(count, first, second),
        gradient_norm=gradient_norm,
        clipped_gradient_norm=clipped_gradient_norm,
    )


def init_ema(params):
    """Create an independent float32 EMA tree initialized from online weights."""

    leaves = jax.tree.leaves(params)
    if not leaves:
        raise ValueError("parameter tree must contain at least one leaf")
    for leaf in leaves:
        if not jnp.issubdtype(jnp.asarray(leaf).dtype, jnp.floating):
            raise TypeError("parameter leaves must have floating dtypes")
    return jax.tree.map(
        lambda value: jnp.asarray(value, dtype=jnp.float32) + jnp.float32(0.0),
        params,
    )


def update_ema(
    ema_params,
    online_params,
    decay: float = DEFAULT_EMA_DECAY,
):
    """Update a generic EMA parameter tree once per completed PPO update."""

    decay = _probability("decay", decay, include_zero=True)
    if decay == 1.0:
        raise ValueError("EMA decay must be less than one")
    if jax.tree.structure(ema_params) != jax.tree.structure(online_params):
        raise ValueError("EMA and online parameter tree structures must match")
    return jax.tree.map(
        lambda ema, online: (
            jnp.float32(decay) * ema.astype(jnp.float32)
            + jnp.float32(1.0 - decay) * online.astype(jnp.float32)
        ),
        ema_params,
        online_params,
    )


def effective_ema_decay(
    decay: float,
    samples_this_update: int,
    reference_batch_samples: int = DEFAULT_REFERENCE_BATCH_SAMPLES,
) -> float:
    """Scale one published EMA tick to the physical learner batch size."""

    decay = _probability("decay", decay, include_zero=True)
    if decay == 1.0:
        raise ValueError("EMA decay must be less than one")
    if type(samples_this_update) is not int or samples_this_update <= 0:
        raise ValueError("samples_this_update must be a positive int")
    if type(reference_batch_samples) is not int or reference_batch_samples <= 0:
        raise ValueError("reference_batch_samples must be a positive int")
    return decay ** (samples_this_update / reference_batch_samples)
