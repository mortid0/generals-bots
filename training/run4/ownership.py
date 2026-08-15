"""Learner-seat ownership primitives for heterogeneous Run4.1 rollouts.

Frozen opponents generate environment transitions but are not samples from the
current behavior policy.  Their seats must be removed before advantage
normalization and top-|A| selection, rather than retained with a zero final
loss.  These small functions provide the fail-closed boundary used by the
future mixed collector/updater without changing legacy self-play batches.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np


NUM_PLAYERS = 2


class LearnerSelection(NamedTuple):
    indices: jnp.ndarray
    normalized_advantages: jnp.ndarray
    mean: jnp.ndarray
    std: jnp.ndarray
    learner_samples: jnp.ndarray
    selected_samples: jnp.ndarray


def validate_trainable_mask(mask: jnp.ndarray, batch_size: int) -> None:
    if type(batch_size) is not int or batch_size <= 0:
        raise ValueError("batch_size must be a positive Python int")
    if mask.shape != (batch_size, NUM_PLAYERS):
        raise ValueError(f"trainable_mask must have shape ({batch_size}, 2)")
    if mask.dtype != jnp.bool_:
        raise TypeError("trainable_mask must use bool dtype")


def learner_sample_count(
    trainable_mask: jnp.ndarray,
    rollout_length: int,
) -> int:
    """Return the static number of learner-controlled action samples."""

    if type(rollout_length) is not int or rollout_length <= 0:
        raise ValueError("rollout_length must be a positive Python int")
    validate_trainable_mask(trainable_mask, trainable_mask.shape[0])
    if isinstance(trainable_mask, jax.core.Tracer):
        raise TypeError("learner sample count is a concrete planning operation")
    seats = int(np.asarray(jax.device_get(trainable_mask), dtype=np.bool_).sum())
    if seats <= 0:
        raise ValueError("at least one seat must belong to the learner")
    return rollout_length * seats


def expand_trainable_mask(
    trainable_mask: jnp.ndarray,
    rollout_length: int,
) -> jnp.ndarray:
    if type(rollout_length) is not int or rollout_length <= 0:
        raise ValueError("rollout_length must be a positive Python int")
    validate_trainable_mask(trainable_mask, trainable_mask.shape[0])
    return jnp.broadcast_to(
        trainable_mask[None, :, :],
        (rollout_length,) + trainable_mask.shape,
    )


def select_learner_advantages(
    advantages: jnp.ndarray,
    trainable_mask: jnp.ndarray,
    *,
    fraction: float,
    minibatch_size: int,
    epsilon: float = 1.0e-8,
) -> LearnerSelection:
    """Normalize and top-|A| select only current-policy seat samples.

    ``advantages`` has shape ``(T,B,2)``.  The returned indices address its
    ordinary C-order flattening and can gather all other flattened rollout
    leaves.  The selected count is static because seat ownership is fixed for
    the rollout; opponent re-planning happens only for reset episodes between
    collector segments.
    """

    if advantages.ndim != 3 or advantages.shape[2] != NUM_PLAYERS:
        raise ValueError("advantages must have shape (T,B,2)")
    if advantages.dtype != jnp.float32:
        raise TypeError("advantages must use float32")
    validate_trainable_mask(trainable_mask, advantages.shape[1])
    if type(fraction) not in (int, float) or not 0.0 < float(fraction) <= 1.0:
        raise ValueError("fraction must be in (0,1]")
    if type(minibatch_size) is not int or minibatch_size <= 0:
        raise ValueError("minibatch_size must be positive")
    if type(epsilon) not in (int, float) or float(epsilon) <= 0.0:
        raise ValueError("epsilon must be positive")

    total = advantages.size
    ownership = expand_trainable_mask(trainable_mask, advantages.shape[0]).reshape(-1)
    # nonzero(size=...) gives a fixed shape suitable for jit.  Seat ownership
    # is a frozen host plan, so its concrete count is part of the executable.
    if isinstance(trainable_mask, jax.core.Tracer):
        raise TypeError("trainable_mask must be a concrete frozen plan")
    learner_count = learner_sample_count(trainable_mask, advantages.shape[0])
    learner_indices = jnp.nonzero(ownership, size=learner_count)[0]
    learner_advantages = advantages.reshape(total)[learner_indices]
    mean = jnp.mean(learner_advantages, dtype=jnp.float32)
    std = jnp.std(learner_advantages, dtype=jnp.float32)
    normalized = (learner_advantages - mean) / jnp.maximum(
        std, jnp.float32(epsilon)
    )

    selected_count = int(learner_count * float(fraction))
    selected_count -= selected_count % minibatch_size
    if selected_count < minibatch_size:
        raise ValueError(
            "learner top-advantage selection retains no complete minibatch"
        )
    _, local = jax.lax.top_k(jnp.abs(normalized), selected_count)
    selected_indices = learner_indices[local]
    return LearnerSelection(
        indices=selected_indices,
        normalized_advantages=normalized[local],
        mean=mean,
        std=std,
        # One rollout is bounded well below int32; the persistent cumulative
        # sample clock uses its separate exact-resume representation.
        learner_samples=jnp.asarray(learner_count, jnp.int32),
        selected_samples=jnp.asarray(selected_count, jnp.int32),
    )
