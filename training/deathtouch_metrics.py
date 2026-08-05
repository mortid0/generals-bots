"""Compact host-side diagnostics for the Stage 9 turn-window curriculum.

Only scalar/action rollout leaves cross the device boundary.  In particular,
this reducer never transfers ``RolloutStep.game_state`` or either spatial wire
grid.  Regimes are defined from the pre-action wire turn and form an exact,
mutually exclusive partition::

    pre         turn < window_start
    transition window_start <= turn <= window_end
    post        turn > window_end

Terminal draws are selected with ``terminated & (winner == -1)``.  This is
important for deathtouch because an ongoing game and a terminal mutual-touch
draw both use winner ``-1``; the termination bit is the disambiguator.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import jax
import numpy as np

from training import policy as P


DEATHTOUCH_METRICS_VERSION = 1
DEFAULT_WINDOW_START = 750
DEFAULT_WINDOW_END = 850
NUM_PLAYERS = 2

_REGIME_NAMES = ("pre", "transition", "post")
_ACTION_KINDS = (
    ("move", P.ENGINE_KIND_MOVE),
    ("build", P.ENGINE_KIND_BUILD),
    ("pass", P.ENGINE_KIND_PASS),
)


def _safe_pair(values) -> list[float]:
    values = np.asarray(values, dtype=np.float64)
    if values.shape != (NUM_PLAYERS,):
        raise ValueError(
            f"internal per-seat reduction must have shape ({NUM_PLAYERS},), "
            f"got {values.shape}"
        )
    return [float(values[0]), float(values[1])]


def _integer_pair(values) -> list[int]:
    values = np.asarray(values, dtype=np.int64)
    if values.shape != (NUM_PLAYERS,):
        raise ValueError(
            f"internal per-seat reduction must have shape ({NUM_PLAYERS},), "
            f"got {values.shape}"
        )
    return [int(values[0]), int(values[1])]


def _json_safe(value, context: str):
    """Copy mixture metadata while rejecting arrays, non-string keys, and NaN."""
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


def _validate_window(window_start: int, window_end: int) -> None:
    if type(window_start) is not int:
        raise TypeError("window_start must be an integer")
    if type(window_end) is not int:
        raise TypeError("window_end must be an integer")
    if window_start < 0:
        raise ValueError("window_start must be nonnegative")
    if window_end < window_start:
        raise ValueError("window_end must be at least window_start")


def _numeric(name: str, value: np.ndarray) -> None:
    if value.dtype == np.dtype(np.bool_) or not np.issubdtype(
        value.dtype, np.number
    ):
        raise TypeError(f"deathtouch {name} must be numeric")
    if not np.isfinite(value).all():
        raise ValueError(f"deathtouch {name} must be finite")


def _compact_arrays(chunk) -> dict[str, np.ndarray]:
    """Transfer and validate the compact Stage 9 reducer contract only."""
    if not hasattr(chunk, "steps"):
        raise TypeError("deathtouch rollout summary requires a chunk with steps")
    steps = chunk.steps
    if not hasattr(steps, "observations") or not hasattr(
        steps.observations, "turn"
    ):
        raise ValueError("rollout steps do not carry observations.turn")

    required = (
        "actions",
        "rewards",
        "environment_rewards",
        "terminated",
        "winners",
    )
    missing = [name for name in required if not hasattr(steps, name)]
    if missing:
        raise ValueError(
            "rollout steps do not carry the Stage 9 metric contract: "
            + ", ".join(missing)
        )

    # Do not device_get `steps`, `observations`, or `game_state`: those include
    # full 21x21 histories.  The wire turn is the canonical pre-action time.
    host = jax.device_get(
        (
            steps.observations.turn,
            steps.actions,
            steps.rewards,
            steps.environment_rewards,
            steps.terminated,
            steps.winners,
        )
    )
    (
        turns_by_seat,
        actions,
        rewards,
        environment_rewards,
        terminated,
        winners,
    ) = map(np.asarray, host)

    if turns_by_seat.ndim != 3 or turns_by_seat.shape[-1] != NUM_PLAYERS:
        raise ValueError(
            "deathtouch observations.turn must have shape (T,B,2), "
            f"got {turns_by_seat.shape}"
        )
    time_steps, batch_size, _ = turns_by_seat.shape
    if time_steps <= 0 or batch_size <= 0:
        raise ValueError(
            "deathtouch observations.turn must have nonempty T and B axes"
        )
    if not np.issubdtype(turns_by_seat.dtype, np.integer):
        raise TypeError("deathtouch observations.turn must be integer")
    if np.any(turns_by_seat < 0):
        raise ValueError("deathtouch observations.turn must be nonnegative")
    if not np.array_equal(turns_by_seat[..., 0], turns_by_seat[..., 1]):
        raise ValueError("both seats must observe the same pre-action turn")

    base = (time_steps, batch_size)
    expected_actions = base + (NUM_PLAYERS, P.ACTION_SIZE)
    expected_players = base + (NUM_PLAYERS,)
    if actions.shape != expected_actions:
        raise ValueError(
            f"deathtouch actions must have shape {expected_actions}, "
            f"got {actions.shape}"
        )
    if not np.issubdtype(actions.dtype, np.integer):
        raise TypeError("deathtouch actions must be integer")
    valid_kinds = np.asarray([kind for _, kind in _ACTION_KINDS])
    if not np.isin(actions[..., 0], valid_kinds).all():
        raise ValueError("deathtouch actions contain an unknown action kind")

    for name, values in (
        ("rewards", rewards),
        ("environment_rewards", environment_rewards),
    ):
        if values.shape != expected_players:
            raise ValueError(
                f"deathtouch {name} must have shape {expected_players}, "
                f"got {values.shape}"
            )
        _numeric(name, values)

    if terminated.shape != base:
        raise ValueError(
            f"deathtouch terminated must have shape {base}, "
            f"got {terminated.shape}"
        )
    if terminated.dtype != np.dtype(np.bool_):
        raise TypeError("deathtouch terminated must be boolean")
    if winners.shape != base:
        raise ValueError(
            f"deathtouch winners must have shape {base}, got {winners.shape}"
        )
    if not np.issubdtype(winners.dtype, np.integer):
        raise TypeError("deathtouch winners must be integer")
    if not np.isin(winners, (-1, 0, 1)).all():
        raise ValueError("deathtouch winners must contain only -1, 0, or 1")
    if np.any((~terminated) & (winners != -1)):
        raise ValueError("a nonterminal deathtouch transition cannot name a winner")

    return {
        "turn": turns_by_seat[..., 0].astype(np.int64, copy=False),
        "actions": actions,
        "rewards": rewards,
        "environment_rewards": environment_rewards,
        "terminated": terminated,
        "winners": winners.astype(np.int64, copy=False),
    }


def _regime_summary(
    arrays: dict[str, np.ndarray], selected: np.ndarray
) -> dict[str, Any]:
    actions = arrays["actions"]
    rewards = arrays["rewards"].astype(np.float64, copy=False)
    environment_rewards = arrays["environment_rewards"].astype(
        np.float64, copy=False
    )
    terminated = arrays["terminated"] & selected
    winners = arrays["winners"]

    transitions = int(np.count_nonzero(selected))
    selected_players = selected[..., None]
    action_counts: dict[str, list[int]] = {}
    action_rates: dict[str, list[float]] = {}
    for name, kind in _ACTION_KINDS:
        counts = np.sum(
            selected_players & (actions[..., 0] == kind),
            axis=(0, 1),
            dtype=np.int64,
        )
        action_counts[name] = _integer_pair(counts)
        rates = (
            counts.astype(np.float64) / transitions
            if transitions
            else np.zeros((NUM_PLAYERS,), dtype=np.float64)
        )
        action_rates[name] = _safe_pair(rates)

    reward_sums = np.sum(
        np.where(selected_players, rewards, 0.0), axis=(0, 1), dtype=np.float64
    )
    environment_reward_sums = np.sum(
        np.where(selected_players, environment_rewards, 0.0),
        axis=(0, 1),
        dtype=np.float64,
    )
    denominator = float(transitions) if transitions else 1.0
    reward_means = (
        reward_sums / denominator
        if transitions
        else np.zeros((NUM_PLAYERS,), dtype=np.float64)
    )
    environment_reward_means = (
        environment_reward_sums / denominator
        if transitions
        else np.zeros((NUM_PLAYERS,), dtype=np.float64)
    )

    wins = np.asarray(
        [np.count_nonzero(terminated & (winners == seat)) for seat in range(2)],
        dtype=np.int64,
    )
    losses = wins[::-1].copy()
    draws_count = int(np.count_nonzero(terminated & (winners == -1)))
    draws = np.full((NUM_PLAYERS,), draws_count, dtype=np.int64)
    terminal_episodes = int(np.count_nonzero(terminated))

    return {
        "transitions": transitions,
        "decisions_by_seat": [transitions, transitions],
        "action_counts_by_seat": action_counts,
        "action_rates_by_seat": action_rates,
        "reward_sum_by_seat": _safe_pair(reward_sums),
        "mean_reward_by_seat": _safe_pair(reward_means),
        "environment_reward_sum_by_seat": _safe_pair(
            environment_reward_sums
        ),
        "mean_environment_reward_by_seat": _safe_pair(
            environment_reward_means
        ),
        "terminal_episodes": terminal_episodes,
        "terminal_outcomes_by_seat": {
            "wins": _integer_pair(wins),
            "draws": _integer_pair(draws),
            "losses": _integer_pair(losses),
        },
    }


def summarize_deathtouch_rollout(
    chunk,
    *,
    mixture_metrics=None,
    window_start: int = DEFAULT_WINDOW_START,
    window_end: int = DEFAULT_WINDOW_END,
) -> dict[str, Any]:
    """Return JSON-safe pre/transition/post Stage 9 rollout diagnostics.

    ``window_start`` and ``window_end`` are inclusive.  Empty regimes retain
    the complete schema with finite numeric zeroes, which keeps JSONL consumers
    and resumed runs stable when a short chunk does not cross every boundary.
    """
    _validate_window(window_start, window_end)
    arrays = _compact_arrays(chunk)
    turn = arrays["turn"]
    masks = {
        "pre": turn < window_start,
        "transition": (turn >= window_start) & (turn <= window_end),
        "post": turn > window_end,
    }
    partition = sum(mask.astype(np.int8) for mask in masks.values())
    if not np.all(partition == 1):
        raise RuntimeError("deathtouch regime masks do not form a partition")

    return {
        "version": DEATHTOUCH_METRICS_VERSION,
        "window": {
            "start_inclusive": window_start,
            "end_inclusive": window_end,
        },
        "regimes": {
            name: _regime_summary(arrays, masks[name])
            for name in _REGIME_NAMES
        },
        "mixture": _mixture_summary(mixture_metrics),
    }
