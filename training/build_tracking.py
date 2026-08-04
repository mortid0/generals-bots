"""Durable build-event attribution for Stage 8 training rollouts.

The tracker is part of ``CollectorState`` so a castle built in one rollout
chunk can be captured or reach an episode outcome in a later chunk.  Fixed
slots keep the device shape static; overflow is explicit rather than silently
misattributing a later castle.
"""
from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

from generals.core import game
from generals.modifiers import build_castles as BC


BUILD_TRACKER_VERSION = 1
MAX_TRACKED_BUILDS = 8
NUM_PLAYERS = 2


class BuildTracker(NamedTuple):
    occupied: jnp.ndarray
    owned: jnp.ndarray
    site_row: jnp.ndarray
    site_col: jnp.ndarray
    start_turn: jnp.ndarray
    capture_turn: jnp.ndarray
    cost: jnp.ndarray
    post_build_army: jnp.ndarray
    distance_to_general: jnp.ndarray
    frontier_neighbors: jnp.ndarray
    production: jnp.ndarray
    overflow: jnp.ndarray


class BuildStep(NamedTuple):
    """Compact per-transition build metrics in absolute player order."""

    eligible: jnp.ndarray
    legal_site_count: jnp.ndarray
    selected: jnp.ndarray
    executed: jnp.ndarray
    cost: jnp.ndarray
    post_build_army: jnp.ndarray
    distance_to_general: jnp.ndarray
    frontier_neighbors: jnp.ndarray
    finalized: jnp.ndarray
    finalized_captured: jnp.ndarray
    finalized_start_turn: jnp.ndarray
    finalized_survival_turns: jnp.ndarray
    finalized_cost: jnp.ndarray
    finalized_post_build_army: jnp.ndarray
    finalized_distance_to_general: jnp.ndarray
    finalized_frontier_neighbors: jnp.ndarray
    finalized_production: jnp.ndarray
    finalized_outcome: jnp.ndarray
    tracker_overflow: jnp.ndarray


class _Attempt(NamedTuple):
    selected: jnp.ndarray
    executed: jnp.ndarray
    row: jnp.ndarray
    col: jnp.ndarray
    cost: jnp.ndarray
    post_build_army: jnp.ndarray
    distance_to_general: jnp.ndarray
    frontier_neighbors: jnp.ndarray


def init_tracker(batch_size: int) -> BuildTracker:
    if type(batch_size) is not int or batch_size <= 0:
        raise ValueError("build tracker batch_size must be a positive integer")
    slots = (batch_size, NUM_PLAYERS, MAX_TRACKED_BUILDS)
    zeros = jnp.zeros(slots, dtype=jnp.int32)
    negatives = jnp.full(slots, -1, dtype=jnp.int32)
    return BuildTracker(
        occupied=jnp.zeros(slots, dtype=jnp.bool_),
        owned=jnp.zeros(slots, dtype=jnp.bool_),
        site_row=negatives,
        site_col=negatives,
        start_turn=negatives,
        capture_turn=negatives,
        cost=zeros,
        post_build_army=zeros,
        distance_to_general=zeros,
        frontier_neighbors=zeros,
        production=zeros,
        overflow=jnp.zeros((batch_size, NUM_PLAYERS), dtype=jnp.int32),
    )


def validate_tracker(tracker: BuildTracker, batch_size: int) -> None:
    if not isinstance(tracker, BuildTracker):
        raise TypeError("collector build_tracker must be a BuildTracker")
    slot_shape = (batch_size, NUM_PLAYERS, MAX_TRACKED_BUILDS)
    boolean_fields = ("occupied", "owned")
    for name in BuildTracker._fields:
        value = getattr(tracker, name)
        expected = (
            (batch_size, NUM_PLAYERS) if name == "overflow" else slot_shape
        )
        if value.shape != expected:
            raise ValueError(
                f"collector build_tracker {name} must have shape {expected}, "
                f"got {value.shape}"
            )
        expected_dtype = jnp.bool_ if name in boolean_fields else jnp.int32
        if value.dtype != expected_dtype:
            raise TypeError(
                f"collector build_tracker {name} must have dtype "
                f"{jnp.dtype(expected_dtype)}, got {value.dtype}"
            )


def _shift(mask, delta_row: int, delta_col: int):
    height, width = mask.shape
    padded = jnp.pad(mask, 1, constant_values=False)
    return jax.lax.dynamic_slice(
        padded,
        (1 + delta_row, 1 + delta_col),
        (height, width),
    )


def _attempt_one(
    state: game.GameState, seat, action, build_enabled: bool
) -> _Attempt:
    height, width = state.armies.shape
    selected = action[0] == BC.BUILD
    row, col = action[1], action[2]
    in_bounds = (
        (row >= 0)
        & (row < state.grid_dims[0])
        & (col >= 0)
        & (col < state.grid_dims[1])
    )
    safe_row = jnp.clip(row, 0, height - 1)
    safe_col = jnp.clip(col, 0, width - 1)
    cost_grid = BC.build_cost_grid(state, seat)
    legal = BC.legal_build_mask(state, seat, cost_grid)
    executed = (
        selected
        & jnp.asarray(build_enabled, dtype=jnp.bool_)
        & in_bounds
        & legal[safe_row, safe_col]
    )
    cost = cost_grid[safe_row, safe_col]
    post_army = state.armies[safe_row, safe_col] - cost

    rows = jnp.arange(height, dtype=jnp.int32)[:, None]
    cols = jnp.arange(width, dtype=jnp.int32)[None, :]
    own_general = state.generals & state.ownership[seat]
    manhattan = jnp.abs(rows - safe_row) + jnp.abs(cols - safe_col)
    distance = jnp.min(
        jnp.where(own_general, manhattan, jnp.int32(height + width))
    )

    active_rows = rows < state.grid_dims[0]
    active_cols = cols < state.grid_dims[1]
    active = active_rows & active_cols
    frontier_cell = active & state.passable & ~state.ownership[seat]
    frontier = sum(
        _shift(frontier_cell, delta_row, delta_col)
        for delta_row, delta_col in game.DIRECTIONS.tolist()
    )[safe_row, safe_col].astype(jnp.int32)

    return _Attempt(
        selected=selected,
        executed=executed,
        row=safe_row.astype(jnp.int32),
        col=safe_col.astype(jnp.int32),
        cost=jnp.where(executed, cost, jnp.int32(0)),
        post_build_army=jnp.where(executed, post_army, jnp.int32(0)),
        distance_to_general=jnp.where(executed, distance, jnp.int32(0)),
        frontier_neighbors=jnp.where(executed, frontier, jnp.int32(0)),
    )


def update_one_game(
    tracker: BuildTracker,
    current: game.GameState,
    successor: game.GameState,
    actions,
    eligible,
    legal_site_count,
    reset,
    terminated,
    winner,
    *,
    build_enabled: bool,
) -> tuple[BuildTracker, BuildStep]:
    """Advance one lane after builds, moves, and global production resolve."""
    seats = jnp.arange(NUM_PLAYERS, dtype=jnp.int32)
    attempts = jax.vmap(
        lambda seat, action: _attempt_one(
            current, seat, action, build_enabled
        )
    )(seats, actions)

    free = ~tracker.occupied
    has_free = jnp.any(free, axis=-1)
    slot_index = jnp.argmax(free, axis=-1)
    insert = attempts.executed & has_free
    insert_mask = (
        jnp.arange(MAX_TRACKED_BUILDS, dtype=jnp.int32)[None, :]
        == slot_index[:, None]
    ) & insert[:, None]

    def insert_values(old, new):
        return jnp.where(insert_mask, new[:, None], old)

    occupied = tracker.occupied | insert_mask
    owned = tracker.owned | insert_mask
    site_row = insert_values(tracker.site_row, attempts.row)
    site_col = insert_values(tracker.site_col, attempts.col)
    start_turn = insert_values(
        tracker.start_turn,
        jnp.full((NUM_PLAYERS,), current.time, dtype=jnp.int32),
    )
    capture_turn = jnp.where(insert_mask, jnp.int32(-1), tracker.capture_turn)
    cost = insert_values(tracker.cost, attempts.cost)
    post_build_army = insert_values(
        tracker.post_build_army, attempts.post_build_army
    )
    distance_to_general = insert_values(
        tracker.distance_to_general, attempts.distance_to_general
    )
    frontier_neighbors = insert_values(
        tracker.frontier_neighbors, attempts.frontier_neighbors
    )
    production = jnp.where(insert_mask, jnp.int32(0), tracker.production)
    overflow = tracker.overflow + (attempts.executed & ~has_free).astype(jnp.int32)

    safe_rows = jnp.clip(site_row, 0, current.armies.shape[0] - 1)
    safe_cols = jnp.clip(site_col, 0, current.armies.shape[1] - 1)
    still_owned = (
        occupied
        & successor.castles[safe_rows, safe_cols]
        & successor.ownership[seats[:, None], safe_rows, safe_cols]
    )
    lost = owned & ~still_owned
    capture_turn = jnp.where(lost, successor.time, capture_turn)
    owned = owned & still_owned
    produced = (
        owned
        & ~jnp.asarray(terminated, dtype=jnp.bool_)
        & (successor.time % jnp.int32(2) == 0)
    )
    production = production + produced.astype(jnp.int32)

    finalized = occupied & jnp.asarray(reset, dtype=jnp.bool_)
    survival_end = jnp.where(capture_turn >= 0, capture_turn, successor.time)
    survival = jnp.maximum(survival_end - start_turn, jnp.int32(0))
    outcomes = jnp.where(
        winner < 0,
        jnp.int32(0),
        jnp.where(seats == winner, jnp.int32(1), jnp.int32(-1)),
    )

    updated = BuildTracker(
        occupied=occupied,
        owned=owned,
        site_row=site_row,
        site_col=site_col,
        start_turn=start_turn,
        capture_turn=capture_turn,
        cost=cost,
        post_build_army=post_build_army,
        distance_to_general=distance_to_general,
        frontier_neighbors=frontier_neighbors,
        production=production,
        overflow=overflow,
    )
    empty = jax.tree.map(lambda value: jnp.zeros_like(value), updated)
    empty = empty._replace(
        site_row=jnp.full_like(updated.site_row, -1),
        site_col=jnp.full_like(updated.site_col, -1),
        start_turn=jnp.full_like(updated.start_turn, -1),
        capture_turn=jnp.full_like(updated.capture_turn, -1),
    )
    next_tracker = jax.tree.map(
        lambda kept, cleared: jnp.where(reset, cleared, kept), updated, empty
    )
    step = BuildStep(
        eligible=jnp.asarray(eligible, dtype=jnp.bool_),
        legal_site_count=jnp.asarray(legal_site_count, dtype=jnp.int32),
        selected=attempts.selected,
        executed=attempts.executed,
        cost=attempts.cost,
        post_build_army=attempts.post_build_army,
        distance_to_general=attempts.distance_to_general,
        frontier_neighbors=attempts.frontier_neighbors,
        finalized=finalized,
        finalized_captured=finalized & (capture_turn >= 0),
        finalized_start_turn=jnp.where(finalized, start_turn, jnp.int32(0)),
        finalized_survival_turns=jnp.where(finalized, survival, jnp.int32(0)),
        finalized_cost=jnp.where(finalized, cost, jnp.int32(0)),
        finalized_post_build_army=jnp.where(
            finalized, post_build_army, jnp.int32(0)
        ),
        finalized_distance_to_general=jnp.where(
            finalized, distance_to_general, jnp.int32(0)
        ),
        finalized_frontier_neighbors=jnp.where(
            finalized, frontier_neighbors, jnp.int32(0)
        ),
        finalized_production=jnp.where(finalized, production, jnp.int32(0)),
        finalized_outcome=jnp.where(
            finalized, outcomes[:, None], jnp.int32(0)
        ),
        tracker_overflow=jnp.where(reset, overflow, jnp.int32(0)),
    )
    return next_tracker, step
