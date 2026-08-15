"""JAX training adapter for the privileged recoverability interval-v4 ABI.

The deployed actor ABI is unchanged.  A temporary critic/auxiliary head may
produce ordinal logits, and :func:`augment_bc_objective` combines its interval
negative log-likelihood with any existing BC scalar.  Targets are read only
from an already authenticated v4 sidecar and never from actor inputs.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from training.lg45 import corpus_format as CF
from training.lg45 import corpus_v2_labels as L
from training.lg45 import corpus_v2_recoverability_interval_v4 as I4
from training.lg45 import corpus_v2_recoverability_schema_v4 as S4


FORMAT = "lg45-recoverability-interval-training"
VERSION = 4
# Class zero is bottom -1; classes 1..1201 represent state ticks 0..1200.
ORDINAL_CLASS_COUNT = L.EPISODE_HORIZON + 2
_CONFIG_DOMAIN = b"generals-bots-lg45-recoverability-training-config-v4\0"


class RecoverabilityTrainingV4Error(ValueError):
    """Interval training inputs do not satisfy the v4 loss contract."""


@dataclass(frozen=True)
class IntervalTrainingConfig:
    """Versioned weight and class ABI for a temporary privileged head."""

    coefficient: float
    ordinal_class_count: int = ORDINAL_CLASS_COUNT

    def __post_init__(self) -> None:
        if type(self.coefficient) not in (int, float) or not math.isfinite(self.coefficient) or self.coefficient < 0.0:
            raise RecoverabilityTrainingV4Error("interval coefficient must be finite/nonnegative")
        object.__setattr__(self, "coefficient", float(self.coefficient))
        if type(self.ordinal_class_count) is not int or self.ordinal_class_count != ORDINAL_CLASS_COUNT:
            raise RecoverabilityTrainingV4Error(
                f"interval-v4 requires exactly {ORDINAL_CLASS_COUNT} ordinal classes"
            )

    def descriptor(self) -> dict[str, Any]:
        return {
            "actor_abi_changed": False,
            "coefficient": self.coefficient,
            "exact_scalar_semantics": "only a valid Jlo=Jhi collapse",
            "format": FORMAT,
            "interval_schema_sha256": S4.schema_sha256(),
            "loss": "-log summed softmax mass over inclusive [Jlo,Jhi]",
            "ordinal_bottom": I4.BOTTOM,
            "ordinal_class_count": self.ordinal_class_count,
            "target_members": [
                "latest_recoverable_tick_lower",
                "latest_recoverable_tick_upper",
                "recoverability_suffix_integrity_valid",
            ],
            "version": VERSION,
        }

    @property
    def config_sha256(self) -> str:
        return CF.sha256_bytes(_CONFIG_DOMAIN + CF.canonical_json(self.descriptor()))


class IntervalTargets(NamedTuple):
    lower: jnp.ndarray
    upper: jnp.ndarray
    valid: jnp.ndarray


class IntervalLoss(NamedTuple):
    mean: jnp.ndarray
    total: jnp.ndarray
    count: jnp.ndarray
    contract_invalid_count: jnp.ndarray


class CombinedBCIntervalLoss(NamedTuple):
    total: jnp.ndarray
    bc: jnp.ndarray
    interval: IntervalLoss


def targets_from_validated_sidecar(
    arrays: Mapping[str, Any], *, actor_turn_indices: Any | None = None
) -> IntervalTargets:
    """Adapt authenticated sidecar suffix arrays to a flat JAX training batch.

    This performs an independent cheap dtype/shape/exact-collapse check.  The
    caller must still run :func:`S4.validate_sidecar` once when opening an
    archive because only that replay binds proof identities and base history.
    """

    required = {
        "latest_recoverable_tick_lower",
        "latest_recoverable_tick_upper",
        "recoverability_suffix_integrity_valid",
        "latest_recoverable_tick_exact",
        "latest_recoverable_tick_exact_valid",
    }
    missing = sorted(required - set(arrays))
    if missing:
        raise RecoverabilityTrainingV4Error(f"interval target members missing: {missing}")
    lower = np.asarray(arrays["latest_recoverable_tick_lower"])
    upper = np.asarray(arrays["latest_recoverable_tick_upper"])
    valid = np.asarray(arrays["recoverability_suffix_integrity_valid"])
    exact = np.asarray(arrays["latest_recoverable_tick_exact"])
    exact_valid = np.asarray(arrays["latest_recoverable_tick_exact_valid"])
    if lower.dtype != np.dtype(np.int16) or lower.ndim != 2 or lower.shape[1:] != (2,):
        raise RecoverabilityTrainingV4Error("Jlo must use int16 shape (N,2)")
    for name, value, dtype in (
        ("Jhi", upper, np.int16),
        ("suffix valid", valid, np.uint8),
        ("exact scalar", exact, np.int16),
        ("exact valid", exact_valid, np.uint8),
    ):
        if value.dtype != np.dtype(dtype) or value.shape != lower.shape:
            raise RecoverabilityTrainingV4Error(
                f"{name} must use {np.dtype(dtype)} shape {lower.shape}"
            )
    if np.any((valid != 0) & (valid != 1)) or np.any((exact_valid != 0) & (exact_valid != 1)):
        raise RecoverabilityTrainingV4Error("interval target masks must be binary")
    valid_bool = valid.astype(bool)
    exact_bool = exact_valid.astype(bool)
    if np.any(lower[valid_bool] < I4.BOTTOM) or np.any(upper[valid_bool] < lower[valid_bool]) or np.any(upper[valid_bool] > L.EPISODE_HORIZON):
        raise RecoverabilityTrainingV4Error("valid suffix interval lies outside the ordinal ABI")
    expected_exact = valid_bool & (lower == upper)
    if not np.array_equal(exact_bool, expected_exact):
        raise RecoverabilityTrainingV4Error(
            "exact_valid must hold iff the valid interval collapses"
        )
    if np.any(exact[~exact_bool] != I4.BOTTOM) or np.any(
        exact[exact_bool] != lower[exact_bool]
    ):
        raise RecoverabilityTrainingV4Error(
            "exact scalar is present outside a valid collapse"
        )
    flat_lower = lower.reshape(-1)
    flat_upper = upper.reshape(-1)
    flat_valid = valid.reshape(-1)
    if actor_turn_indices is not None:
        indices = np.asarray(actor_turn_indices)
        if not np.issubdtype(indices.dtype, np.integer) or indices.ndim != 1:
            raise RecoverabilityTrainingV4Error("actor_turn_indices must be a one-dimensional integer array")
        if np.any(indices < 0) or np.any(indices >= flat_lower.size):
            raise RecoverabilityTrainingV4Error("actor_turn_indices lie outside the sidecar")
        flat_lower = flat_lower[indices]
        flat_upper = flat_upper[indices]
        flat_valid = flat_valid[indices]
    return IntervalTargets(
        lower=jnp.asarray(flat_lower, jnp.int32),
        upper=jnp.asarray(flat_upper, jnp.int32),
        valid=jnp.asarray(flat_valid, jnp.bool_),
    )


def interval_ordinal_loss(
    logits: jnp.ndarray, targets: IntervalTargets
) -> IntervalLoss:
    """Differentiable ``-log`` probability mass over inclusive ``[Jlo,Jhi]``.

    Invalid/masked rows use a safe dummy interval and have exactly zero loss
    and zero gradient.  A malformed *requested-valid* interval makes the mean
    and total NaN so a traced training step fails loudly rather than silently
    dropping corrupted supervision.
    """

    scores = jnp.asarray(logits)
    lower = jnp.asarray(targets.lower)
    upper = jnp.asarray(targets.upper)
    requested = jnp.asarray(targets.valid, jnp.bool_)
    if scores.ndim < 1 or scores.shape[-1] != ORDINAL_CLASS_COUNT:
        raise RecoverabilityTrainingV4Error(
            f"interval logits must end in {ORDINAL_CLASS_COUNT} classes"
        )
    if lower.shape != scores.shape[:-1] or upper.shape != lower.shape or requested.shape != lower.shape:
        raise RecoverabilityTrainingV4Error("interval target shape differs from logits")
    if not jnp.issubdtype(scores.dtype, jnp.floating):
        raise RecoverabilityTrainingV4Error("interval logits must use a floating dtype")
    if not jnp.issubdtype(lower.dtype, jnp.integer) or not jnp.issubdtype(upper.dtype, jnp.integer):
        raise RecoverabilityTrainingV4Error("interval targets must use integer bounds")

    in_range = (
        (lower >= I4.BOTTOM)
        & (upper >= lower)
        & (upper <= ORDINAL_CLASS_COUNT - 2)
    )
    contract_invalid = requested & ~in_range
    effective = requested & in_range
    # Masked/malformed rows use class zero during the calculation so neither
    # -inf nor an empty reduction can contaminate otherwise valid gradients.
    clipped_lower = jnp.clip(lower, I4.BOTTOM, ORDINAL_CLASS_COUNT - 2)
    clipped_upper = jnp.clip(upper, I4.BOTTOM, ORDINAL_CLASS_COUNT - 2)
    safe_lower = jnp.where(effective, clipped_lower + 1, jnp.int32(0))
    safe_upper = jnp.where(effective, clipped_upper + 1, jnp.int32(0))
    classes = jnp.arange(ORDINAL_CLASS_COUNT, dtype=jnp.int32)
    included = (classes >= safe_lower[..., None]) & (classes <= safe_upper[..., None])
    log_probability = jax.nn.log_softmax(scores.astype(jnp.float32), axis=-1)
    interval_log_mass = jax.scipy.special.logsumexp(
        jnp.where(included, log_probability, -jnp.inf), axis=-1
    )
    losses = jnp.where(effective, -interval_log_mass, jnp.float32(0.0))
    count = jnp.sum(effective.astype(jnp.int32))
    total = jnp.sum(losses, dtype=jnp.float32)
    mean = total / jnp.maximum(count.astype(jnp.float32), jnp.float32(1.0))
    invalid_count = jnp.sum(contract_invalid.astype(jnp.int32))
    poison = invalid_count != 0
    return IntervalLoss(
        mean=jnp.where(poison, jnp.float32(jnp.nan), mean),
        total=jnp.where(poison, jnp.float32(jnp.nan), total),
        count=count,
        contract_invalid_count=invalid_count,
    )


def augment_bc_objective(
    bc_total: jnp.ndarray,
    interval_logits: jnp.ndarray,
    targets: IntervalTargets,
    config: IntervalTrainingConfig,
) -> CombinedBCIntervalLoss:
    """Compose interval supervision with an existing BC scalar loss."""

    if not isinstance(config, IntervalTrainingConfig):
        raise TypeError("config must be IntervalTrainingConfig")
    bc = jnp.asarray(bc_total, jnp.float32)
    if bc.shape != ():
        raise RecoverabilityTrainingV4Error("BC total must be a scalar")
    interval = interval_ordinal_loss(interval_logits, targets)
    total = bc + jnp.float32(config.coefficient) * interval.mean
    return CombinedBCIntervalLoss(total=total, bc=bc, interval=interval)


__all__ = [
    "CombinedBCIntervalLoss",
    "FORMAT",
    "IntervalLoss",
    "IntervalTargets",
    "IntervalTrainingConfig",
    "ORDINAL_CLASS_COUNT",
    "RecoverabilityTrainingV4Error",
    "VERSION",
    "augment_bc_objective",
    "interval_ordinal_loss",
    "targets_from_validated_sidecar",
]
