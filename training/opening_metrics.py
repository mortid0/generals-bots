"""Canonical host-side rollout diagnostics for the opening curriculum.

The collector records compact privileged leaves for these summaries. Metric
materialization therefore transfers neither full ownership planes nor full
mountain masks, and the training driver can defer it to logging boundaries.
"""
from __future__ import annotations

from typing import Any

import jax
import numpy as np

from training import policy as P


MILESTONE_TURNS = (25, 50, 75, 100)
_DIRECTIONS = np.asarray(((-1, 0), (1, 0), (0, -1), (0, 1)))


def _json_float_pair(values) -> list[float]:
    values = np.asarray(values, dtype=np.float64)
    return [float(values[0]), float(values[1])]


def _safe_rate(numerator, denominator):
    numerator = np.asarray(numerator, dtype=np.float64)
    denominator = np.asarray(denominator, dtype=np.float64)
    return np.divide(
        numerator,
        denominator,
        out=np.zeros_like(numerator, dtype=np.float64),
        where=denominator > 0,
    )


def _topology_buckets(
    grid_dims,
    active_mountain_count,
    symmetries,
    opening_scores,
    opening_boundaries,
) -> dict[str, dict[str, float | int]]:
    """Aggregate boundary scores without iterating over rollout lanes."""
    selected_dims = np.asarray(grid_dims)[opening_boundaries]
    if selected_dims.size == 0:
        return {}

    heights = selected_dims[:, 0].astype(np.int64)
    widths = selected_dims[:, 1].astype(np.int64)
    mountain_count = np.asarray(active_mountain_count)[
        opening_boundaries
    ].astype(np.float64)
    density = mountain_count / np.maximum(heights * widths, 1)
    dimensions = np.char.add(
        np.char.add(heights.astype(str), "x"), widths.astype(str)
    )
    aspects = np.where(
        heights == widths,
        "square",
        np.where(heights > widths, "portrait", "landscape"),
    )
    obstacles = np.where(
        density < 0.22,
        "open",
        np.where(density < 0.23, "mixed", "dense"),
    )
    d4 = np.asarray(symmetries)[opening_boundaries].astype(str)
    scores = np.asarray(opening_scores, dtype=np.float64)[
        opening_boundaries, 0
    ]

    result: dict[str, dict[str, float | int]] = {}
    for prefix, labels in (
        ("dimension", dimensions),
        ("aspect", aspects),
        ("obstacles", obstacles),
        ("d4", d4),
    ):
        unique, inverse = np.unique(labels, return_inverse=True)
        counts = np.bincount(inverse)
        score_sums = np.bincount(inverse, weights=scores)
        for index, label in enumerate(unique):
            count = int(counts[index])
            result[f"{prefix}:{label}"] = {
                "samples": count,
                "mean_normalized_land_score": float(
                    score_sums[index] / count
                ),
            }
    return dict(sorted(result.items()))


def _summaries(chunk) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compute the driver and opening views from one compact host transfer."""
    steps = chunk.steps
    required = (
        "post_land",
        "new_cells",
        "reinforcement_moves",
        "active_mountain_count",
        "opening_episode",
        "environment_rewards",
        "shaping_rewards",
        "first_contact_event",
        "opening_scores",
        "reset",
    )
    missing = [name for name in required if not hasattr(steps, name)]
    if missing:
        raise ValueError(
            "rollout does not carry the Stage 7 metric contract: "
            + ", ".join(missing)
        )

    host = jax.device_get(
        (
            steps.game_state.grid_dims,
            steps.post_land,
            steps.new_cells,
            steps.reinforcement_moves,
            steps.active_mountain_count,
            steps.actions,
            steps.env_actions,
            steps.episode_ids,
            steps.episode_steps,
            steps.observations.turn[..., 0],
            steps.symmetries,
            steps.opening_episode,
            steps.first_contact_event,
            steps.rewards,
            steps.environment_rewards,
            steps.shaping_rewards,
            steps.opening_scores,
            steps.terminated,
            steps.truncated,
            steps.reset,
            steps.completed_lengths,
        )
    )
    (
        grid_dims,
        post_land,
        new_cells,
        reinforcement,
        active_mountain_count,
        actions,
        env_actions,
        episode_ids,
        episode_steps,
        pre_turn,
        symmetries,
        opening_episode,
        first_contact_event,
        rewards,
        environment_rewards,
        shaping_rewards,
        opening_scores,
        terminated,
        truncated,
        reset,
        completed_lengths,
    ) = map(np.asarray, host)

    if post_land.ndim != 3 or post_land.shape[-1] != 2:
        raise ValueError(
            f"post_land must have shape (T,B,2), got {post_land.shape}"
        )

    move = actions[..., 0] == P.ENGINE_KIND_MOVE
    passed = actions[..., 0] == P.ENGINE_KIND_PASS
    move_count = move.sum(axis=(0, 1), dtype=np.int64)
    source = env_actions[..., 1:3].astype(np.int64)
    direction = env_actions[..., 3].astype(np.int64)
    destination = source + _DIRECTIONS[np.clip(direction, 0, 3)]

    reversal = np.zeros_like(move, dtype=bool)
    if move.shape[0] > 1:
        same_episode = episode_ids[1:] == episode_ids[:-1]
        consecutive = episode_steps[1:] == episode_steps[:-1] + 1
        reverse_edge = np.all(source[1:] == destination[:-1], axis=-1) & np.all(
            destination[1:] == source[:-1], axis=-1
        )
        reversal[1:] = (
            reverse_edge
            & move[1:]
            & move[:-1]
            & same_episode[..., None]
            & consecutive[..., None]
        )

    milestone_land: dict[str, list[float]] = {}
    # Opening milestones use physical game time. The wire turn is its compact
    # canonical representation for host diagnostics.
    post_episode_turn = pre_turn + 1
    for milestone in MILESTONE_TURNS:
        selected = opening_episode & (post_episode_turn == milestone)
        count = int(np.count_nonzero(selected))
        mean = (
            np.sum(np.where(selected[..., None], post_land, 0), axis=(0, 1))
            / count
            if count
            else np.zeros((2,), dtype=np.float64)
        )
        milestone_land[str(milestone)] = _json_float_pair(mean)

    opening_transition_count = int(np.count_nonzero(opening_episode))
    opening_boundaries = opening_episode & reset
    opening_cutoffs = truncated & opening_episode
    full_game_timeouts = truncated & ~opening_episode
    new_cells_per_move = _json_float_pair(
        _safe_rate(new_cells.sum(axis=(0, 1)), move_count)
    )
    pass_rate = _json_float_pair(passed.mean(axis=(0, 1)))
    reinforcement_rate = _json_float_pair(
        _safe_rate(reinforcement.sum(axis=(0, 1)), move_count)
    )
    reversal_rate = _json_float_pair(
        _safe_rate(reversal.sum(axis=(0, 1)), move_count)
    )
    environment_reward_sum = _json_float_pair(
        environment_rewards.sum(axis=(0, 1))
    )
    shaping_reward_sum = _json_float_pair(
        shaping_rewards.sum(axis=(0, 1))
    )
    completed = int(np.count_nonzero(reset))

    opening = {
        "opening_transitions": opening_transition_count,
        "opening_cutoffs": int(np.count_nonzero(opening_cutoffs)),
        "land_at_turn": milestone_land,
        "new_cells_per_move": new_cells_per_move,
        "pass_rate": pass_rate,
        "reinforcement_rate": reinforcement_rate,
        "two_turn_reversal_rate": reversal_rate,
        "first_contact_events": int(np.count_nonzero(first_contact_event)),
        "environment_reward_sum": environment_reward_sum,
        "shaping_reward_sum": shaping_reward_sum,
        "topology_buckets": _topology_buckets(
            grid_dims,
            active_mountain_count,
            symmetries,
            opening_scores,
            opening_boundaries,
        ),
    }
    rollout = {
        "episode_completions": completed,
        "terminations": int(np.count_nonzero(terminated)),
        # Compatibility total retained while the two causes remain distinct.
        "truncations": int(np.count_nonzero(truncated)),
        "opening_cutoffs": int(np.count_nonzero(opening_cutoffs)),
        "full_game_timeouts": int(np.count_nonzero(full_game_timeouts)),
        "reward_sum_by_seat": _json_float_pair(
            rewards.sum(axis=(0, 1))
        ),
        "environment_reward_sum_by_seat": environment_reward_sum,
        "shaping_reward_sum_by_seat": shaping_reward_sum,
        "opening_score_sum_by_seat": _json_float_pair(
            opening_scores.sum(axis=(0, 1))
        ),
        "zero_sum_residual_max": float(
            np.max(np.abs(np.sum(rewards, axis=-1)), initial=0.0)
        ),
        "opening_transition_fraction": float(np.mean(opening_episode)),
        "first_contact_events": opening["first_contact_events"],
        "land_at_turn": milestone_land,
        "new_cells_per_move": new_cells_per_move,
        "pass_rate": pass_rate,
        "reinforcement_rate": reinforcement_rate,
        "two_turn_reversal_rate": reversal_rate,
        # Backward-compatible alias for the old, misleading JSONL field name.
        "reinforcement_loop_rate": reversal_rate,
        "mean_completed_episode_length": (
            float(np.sum(completed_lengths) / completed)
            if completed
            else 0.0
        ),
    }
    return rollout, opening


def summarize_rollout(
    chunk, *, include_opening_diagnostics: bool = False
) -> dict[str, Any]:
    """Return the canonical JSON-safe training-driver rollout record."""
    rollout, opening = _summaries(chunk)
    if include_opening_diagnostics:
        rollout["opening_diagnostics"] = opening
    return rollout


def summarize_opening_rollout(chunk) -> dict[str, Any]:
    """Return Stage 7 diagnostics in absolute seat order."""
    _, opening = _summaries(chunk)
    return opening
