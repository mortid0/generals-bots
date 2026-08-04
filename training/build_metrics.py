"""Compact host-side diagnostics for the Stage 8 build curriculum.

The collector records :class:`training.build_tracking.BuildStep` leaves so
logging never has to transfer the rollout's spatial game-state history.  This
module deliberately reads only that compact record.  In particular, callers
may replace large ``RolloutStep`` leaves with sentinels and this summary will
continue to work.

All empty reductions have explicit finite-zero semantics.  Lifecycle metrics
describe builds finalized at an episode boundary; a build captured before the
boundary remains in the durable tracker and is emitted exactly once when that
episode finishes.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import jax
import numpy as np

from training import build_tracking as BT


BUILD_METRICS_VERSION = 1
NUM_PLAYERS = BT.NUM_PLAYERS

# Inclusive lower, exclusive upper. ``None`` is an open upper bound.  Buckets
# are intentionally independent rather than a sparse five-way cross product.
TIMING_BUCKETS = (
    ("0-99", 0, 100),
    ("100-299", 100, 300),
    ("300-599", 300, 600),
    ("600-799", 600, 800),
    ("800+", 800, None),
)
COST_BUCKETS = (
    ("35", 35, 36),
    ("36-47", 36, 48),
    ("48-63", 48, 64),
    ("64+", 64, None),
)
REMAINDER_BUCKETS = (
    ("0", 0, 1),
    ("1-7", 1, 8),
    ("8-31", 8, 32),
    ("32+", 32, None),
)
DISTANCE_BUCKETS = (
    ("1-2", 1, 3),
    ("3-6", 3, 7),
    ("7+", 7, None),
)
FRONTIER_BUCKETS = (
    ("0", 0, 1),
    ("1", 1, 2),
    ("2+", 2, None),
)

_IMMEDIATE_FIELDS = (
    "eligible",
    "legal_site_count",
    "selected",
    "executed",
    "cost",
    "post_build_army",
    "distance_to_general",
    "frontier_neighbors",
    "tracker_overflow",
)
_LIFECYCLE_FIELDS = (
    "finalized",
    "finalized_captured",
    "finalized_start_turn",
    "finalized_survival_turns",
    "finalized_cost",
    "finalized_post_build_army",
    "finalized_distance_to_general",
    "finalized_frontier_neighbors",
    "finalized_production",
    "finalized_outcome",
)
_BOOLEAN_FIELDS = {
    "eligible",
    "selected",
    "executed",
    "finalized",
    "finalized_captured",
}


def _safe_rate(numerator, denominator) -> float:
    denominator = int(denominator)
    if denominator <= 0:
        return 0.0
    return float(numerator) / float(denominator)


def _integer_summary(values, selected) -> dict[str, int | float]:
    """Return JSON-safe integer distribution statistics under ``selected``."""
    chosen = np.asarray(values)[np.asarray(selected, dtype=np.bool_)]
    if chosen.size == 0:
        return {
            "count": 0,
            "sum": 0,
            "mean": 0.0,
            "min": 0,
            "max": 0,
        }
    chosen = chosen.astype(np.int64, copy=False)
    return {
        "count": int(chosen.size),
        "sum": int(np.sum(chosen, dtype=np.int64)),
        "mean": float(np.mean(chosen, dtype=np.float64)),
        "min": int(np.min(chosen)),
        "max": int(np.max(chosen)),
    }


def _field_value(value, name: str):
    if isinstance(value, Mapping):
        if name in value:
            return value[name]
        raise KeyError(name)
    if hasattr(value, name):
        return getattr(value, name)
    raise KeyError(name)


def _first_field(value, names: tuple[str, ...], context: str):
    for name in names:
        try:
            return _field_value(value, name), name
        except KeyError:
            pass
    raise ValueError(
        f"learner diagnostics are missing {context}; expected one of "
        + ", ".join(names)
    )


def _finite_scalar(value, context: str) -> float:
    array = np.asarray(jax.device_get(value))
    if array.shape != ():
        raise ValueError(f"{context} must be a scalar, got shape {array.shape}")
    if array.dtype == np.dtype(np.bool_):
        raise TypeError(f"{context} must be numeric, not boolean")
    if not np.issubdtype(array.dtype, np.number):
        raise TypeError(f"{context} must be numeric")
    result = float(array)
    if not math.isfinite(result):
        raise ValueError(f"{context} must be finite")
    return result


def _learner_summary(learner_diagnostics) -> dict[str, bool | float]:
    if learner_diagnostics is None:
        return {
            "supplied": False,
            "eligible_build_probability": 0.0,
            "type_entropy": 0.0,
            "build_site_entropy": 0.0,
        }

    probability_value, _ = _first_field(
        learner_diagnostics,
        ("eligible_build_probability",),
        "eligible build probability",
    )
    type_value, _ = _first_field(
        learner_diagnostics,
        ("type_entropy", "entropy_type"),
        "type entropy",
    )
    site_value, _ = _first_field(
        learner_diagnostics,
        (
            "eligible_build_site_entropy",
            "build_site_entropy",
            "entropy_build",
        ),
        "build-site entropy",
    )
    probability = _finite_scalar(
        probability_value, "learner eligible build probability"
    )
    type_entropy = _finite_scalar(type_value, "learner type entropy")
    site_entropy = _finite_scalar(site_value, "learner build-site entropy")
    if not 0.0 <= probability <= 1.0:
        raise ValueError("learner eligible build probability must be in [0, 1]")
    if type_entropy < 0.0:
        raise ValueError("learner type entropy must be nonnegative")
    if site_entropy < 0.0:
        raise ValueError("learner build-site entropy must be nonnegative")
    return {
        "supplied": True,
        "eligible_build_probability": probability,
        "type_entropy": type_entropy,
        "build_site_entropy": site_entropy,
    }


def _json_safe(value, context: str):
    """Copy arbitrary mixture metadata while rejecting arrays and NaN/Inf."""
    if value is None or type(value) in (bool, str):
        return value
    if type(value) is int:
        return value
    if type(value) is float:
        if not math.isfinite(value):
            raise ValueError(f"{context} must be finite")
        return value
    if isinstance(value, Mapping):
        result = {}
        for key, item in value.items():
            if type(key) is not str:
                raise TypeError(f"{context} keys must be strings")
            result[key] = _json_safe(item, f"{context}.{key}")
        return result
    if isinstance(value, (list, tuple)):
        return [
            _json_safe(item, f"{context}[{index}]")
            for index, item in enumerate(value)
        ]

    array = np.asarray(jax.device_get(value))
    if array.shape != ():
        raise ValueError(
            f"{context} may contain only scalars, got shape {array.shape}"
        )
    if array.dtype == np.dtype(np.bool_):
        return bool(array)
    if np.issubdtype(array.dtype, np.integer):
        return int(array)
    if np.issubdtype(array.dtype, np.floating):
        result = float(array)
        if not math.isfinite(result):
            raise ValueError(f"{context} must be finite")
        return result
    raise TypeError(f"{context} contains a non-JSON scalar")


def _mixture_summary(mixture_metrics) -> dict[str, Any]:
    if mixture_metrics is None:
        return {}
    if not isinstance(mixture_metrics, Mapping):
        raise TypeError("mixture_metrics must be a mapping or None")
    return _json_safe(mixture_metrics, "mixture_metrics")


def _compact_arrays(chunk) -> dict[str, np.ndarray]:
    if not hasattr(chunk, "steps"):
        raise TypeError("build rollout summary requires a chunk with steps")
    steps = chunk.steps
    if not hasattr(steps, "builds"):
        raise ValueError("rollout steps do not carry the Stage 8 builds contract")
    builds = steps.builds
    if not isinstance(builds, BT.BuildStep):
        raise TypeError("rollout steps.builds must be a BuildStep")

    # Transfer the compact record alone.  Do not device_get ``steps`` or
    # ``chunk``: their spatial histories are intentionally outside this API.
    host = jax.device_get(builds)
    arrays = {
        name: np.asarray(getattr(host, name)) for name in BT.BuildStep._fields
    }
    base_shape = arrays["eligible"].shape
    if (
        len(base_shape) != 3
        or base_shape[-1] != NUM_PLAYERS
        or base_shape[0] <= 0
        or base_shape[1] <= 0
    ):
        raise ValueError(
            "build eligible must have nonempty shape (T,B,2), "
            f"got {base_shape}"
        )
    slot_shape = base_shape + (BT.MAX_TRACKED_BUILDS,)

    for name in _IMMEDIATE_FIELDS:
        value = arrays[name]
        if value.shape != base_shape:
            raise ValueError(
                f"build {name} must have shape {base_shape}, got {value.shape}"
            )
    for name in _LIFECYCLE_FIELDS:
        value = arrays[name]
        if value.shape != slot_shape:
            raise ValueError(
                f"build {name} must have shape {slot_shape}, got {value.shape}"
            )
    for name, value in arrays.items():
        expected = np.dtype(np.bool_ if name in _BOOLEAN_FIELDS else np.int32)
        if value.dtype != expected:
            raise TypeError(
                f"build {name} must have dtype {expected}, got {value.dtype}"
            )

    eligible = arrays["eligible"]
    legal_count = arrays["legal_site_count"]
    selected = arrays["selected"]
    executed = arrays["executed"]
    finalized = arrays["finalized"]
    captured = arrays["finalized_captured"]

    if np.any(legal_count < 0):
        raise ValueError("build legal_site_count must be nonnegative")
    if np.any(legal_count > 21 * 21):
        raise ValueError("build legal_site_count exceeds the actor board")
    if not np.array_equal(eligible, legal_count > 0):
        raise ValueError("build eligible must equal legal_site_count > 0")
    if np.any(executed & ~selected):
        raise ValueError("an executed build must also be selected")
    if np.any(executed & ~eligible):
        raise ValueError("an executed build must be eligible")
    if np.any(captured & ~finalized):
        raise ValueError("a captured lifecycle record must be finalized")
    if np.any(arrays["tracker_overflow"] < 0):
        raise ValueError("build tracker_overflow must be nonnegative")

    immediate_metrics = (
        "cost",
        "post_build_army",
        "distance_to_general",
        "frontier_neighbors",
    )
    for name in immediate_metrics:
        if np.any(arrays[name][~executed] != 0):
            raise ValueError(f"build {name} must be zero when not executed")
    if np.any(arrays["cost"][executed] < 35):
        raise ValueError("executed build cost must be at least 35")
    if np.any(arrays["post_build_army"][executed] < 0):
        raise ValueError("executed build post_build_army must be nonnegative")
    if np.any(arrays["distance_to_general"][executed] < 1):
        raise ValueError("executed build distance_to_general must be positive")
    if np.any(
        (arrays["frontier_neighbors"][executed] < 0)
        | (arrays["frontier_neighbors"][executed] > 4)
    ):
        raise ValueError("executed build frontier_neighbors must be in 0..4")

    lifecycle_metrics = (
        "finalized_start_turn",
        "finalized_survival_turns",
        "finalized_cost",
        "finalized_post_build_army",
        "finalized_distance_to_general",
        "finalized_frontier_neighbors",
        "finalized_production",
        "finalized_outcome",
    )
    for name in lifecycle_metrics:
        if np.any(arrays[name][~finalized] != 0):
            raise ValueError(f"build {name} must be zero when not finalized")
    nonnegative_lifecycle = (
        "finalized_start_turn",
        "finalized_survival_turns",
        "finalized_post_build_army",
        "finalized_production",
    )
    for name in nonnegative_lifecycle:
        if np.any(arrays[name][finalized] < 0):
            raise ValueError(f"build {name} must be nonnegative")
    if np.any(arrays["finalized_cost"][finalized] < 35):
        raise ValueError("finalized build cost must be at least 35")
    if np.any(arrays["finalized_distance_to_general"][finalized] < 1):
        raise ValueError("finalized build distance_to_general must be positive")
    finalized_frontier = arrays["finalized_frontier_neighbors"][finalized]
    if np.any((finalized_frontier < 0) | (finalized_frontier > 4)):
        raise ValueError("finalized build frontier_neighbors must be in 0..4")
    outcomes = arrays["finalized_outcome"][finalized]
    if np.any(~np.isin(outcomes, (-1, 0, 1))):
        raise ValueError("finalized build outcome must be -1, 0, or 1")
    return arrays


def _lifecycle_summary(
    arrays: dict[str, np.ndarray], selected
) -> dict[str, Any]:
    finalized = arrays["finalized"] & np.asarray(selected, dtype=np.bool_)
    captured = arrays["finalized_captured"] & finalized
    count = int(np.count_nonzero(finalized))
    captured_count = int(np.count_nonzero(captured))
    outcomes = arrays["finalized_outcome"]
    wins = int(np.count_nonzero(finalized & (outcomes == 1)))
    draws = int(np.count_nonzero(finalized & (outcomes == 0)))
    losses = int(np.count_nonzero(finalized & (outcomes == -1)))
    outcome_sum = int(np.sum(outcomes[finalized], dtype=np.int64))
    return {
        "finalized_builds": count,
        "captured_builds": captured_count,
        "uncaptured_builds": count - captured_count,
        "capture_rate": _safe_rate(captured_count, count),
        "survival_turns": _integer_summary(
            arrays["finalized_survival_turns"], finalized
        ),
        "captured_survival_turns": _integer_summary(
            arrays["finalized_survival_turns"], captured
        ),
        "production": _integer_summary(
            arrays["finalized_production"], finalized
        ),
        "outcome": {
            "wins": wins,
            "draws": draws,
            "losses": losses,
            "score_sum": outcome_sum,
            "mean_score": _safe_rate(outcome_sum, count),
        },
    }


def _bucket_mask(values, lower: int, upper: int | None):
    selected = np.asarray(values) >= lower
    if upper is not None:
        selected &= np.asarray(values) < upper
    return selected


def _conditioned_summaries(arrays: dict[str, np.ndarray]) -> dict[str, Any]:
    dimensions = (
        ("timing", "finalized_start_turn", TIMING_BUCKETS),
        ("cost", "finalized_cost", COST_BUCKETS),
        (
            "remainder",
            "finalized_post_build_army",
            REMAINDER_BUCKETS,
        ),
        (
            "distance_to_general",
            "finalized_distance_to_general",
            DISTANCE_BUCKETS,
        ),
        (
            "frontier_neighbors",
            "finalized_frontier_neighbors",
            FRONTIER_BUCKETS,
        ),
    )
    finalized = arrays["finalized"]
    result = {}
    for dimension, field, buckets in dimensions:
        values = arrays[field]
        assigned = np.zeros_like(finalized, dtype=np.int32)
        summaries = {}
        for label, lower, upper in buckets:
            membership = finalized & _bucket_mask(values, lower, upper)
            assigned += membership.astype(np.int32)
            summaries[label] = _lifecycle_summary(arrays, membership)
        if np.any(assigned[finalized] != 1):
            raise ValueError(
                f"finalized builds do not map exactly once to {dimension} buckets"
            )
        result[dimension] = summaries
    return result


def _per_seat_counts(mask) -> list[int]:
    mask = np.asarray(mask, dtype=np.bool_)
    return [
        int(np.count_nonzero(mask[..., seat])) for seat in range(NUM_PLAYERS)
    ]


def summarize_build_rollout(
    chunk,
    learner_diagnostics=None,
    mixture_metrics=None,
) -> dict[str, Any]:
    """Return a strict, JSON-safe summary of compact Stage 8 build leaves.

    ``learner_diagnostics`` may be a mapping or a named tuple carrying the
    learner's eligible build probability and independent type/build-site
    entropies. ``mixture_metrics`` is copied recursively after rejecting
    non-string keys, non-scalar arrays, and non-finite numbers.
    """
    arrays = _compact_arrays(chunk)
    eligible = arrays["eligible"]
    selected = arrays["selected"]
    executed = arrays["executed"]
    legal_count = arrays["legal_site_count"]
    decision_states = int(eligible.size)
    decisions_per_seat = int(np.prod(eligible.shape[:-1], dtype=np.int64))

    eligible_count = int(np.count_nonzero(eligible))
    selected_count = int(np.count_nonzero(selected))
    selected_eligible_count = int(np.count_nonzero(selected & eligible))
    executed_count = int(np.count_nonzero(executed))
    legal_site_sum = int(np.sum(legal_count, dtype=np.int64))
    overflow_by_seat = [
        int(np.sum(arrays["tracker_overflow"][..., seat], dtype=np.int64))
        for seat in range(NUM_PLAYERS)
    ]
    overflow = sum(overflow_by_seat)

    eligible_by_seat = _per_seat_counts(eligible)
    selected_by_seat = _per_seat_counts(selected)
    executed_by_seat = _per_seat_counts(executed)
    legal_by_seat = [
        int(np.sum(legal_count[..., seat], dtype=np.int64))
        for seat in range(NUM_PLAYERS)
    ]

    all_lifecycle = _lifecycle_summary(arrays, arrays["finalized"])
    result = {
        "schema_version": BUILD_METRICS_VERSION,
        "decision_states": decision_states,
        "decision_states_by_seat": [decisions_per_seat] * NUM_PLAYERS,
        "eligible_states": eligible_count,
        "eligible_states_by_seat": eligible_by_seat,
        "eligible_state_frequency": _safe_rate(
            eligible_count, decision_states
        ),
        "eligible_state_frequency_by_seat": [
            _safe_rate(value, decisions_per_seat)
            for value in eligible_by_seat
        ],
        "legal_site_count": legal_site_sum,
        "legal_site_count_by_seat": legal_by_seat,
        "mean_legal_sites_per_state": _safe_rate(
            legal_site_sum, decision_states
        ),
        "mean_legal_sites_when_eligible": _safe_rate(
            legal_site_sum, eligible_count
        ),
        "selected_builds": selected_count,
        "selected_builds_by_seat": selected_by_seat,
        "selected_build_frequency": _safe_rate(
            selected_count, decision_states
        ),
        "selected_build_frequency_when_eligible": _safe_rate(
            selected_eligible_count, eligible_count
        ),
        "executed_builds": executed_count,
        "executed_builds_by_seat": executed_by_seat,
        "executed_build_frequency": _safe_rate(
            executed_count, decision_states
        ),
        "executed_build_frequency_when_eligible": _safe_rate(
            executed_count, eligible_count
        ),
        "execution_rate_when_selected": _safe_rate(
            executed_count, selected_count
        ),
        "selected_but_not_executed": selected_count - executed_count,
        "cost": _integer_summary(arrays["cost"], executed),
        "post_build_army": _integer_summary(
            arrays["post_build_army"], executed
        ),
        "lifecycle": all_lifecycle,
        "conditioned": _conditioned_summaries(arrays),
        "tracker_overflow": overflow,
        "tracker_overflow_by_seat": overflow_by_seat,
        "tracker_overflowed": overflow > 0,
        "learner": _learner_summary(learner_diagnostics),
        "mixture": _mixture_summary(mixture_metrics),
    }
    return result
