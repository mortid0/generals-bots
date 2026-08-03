"""Observation-memory automaton — the single spec for JAX and C++.

The automaton consumes wire frames (training/wire.py) and nothing else, so
the C++ agent can replay it exactly. Every rule below is part of the
deployment contract; tests/test_memory_automaton.py are the goldens both
implementations must pass.

Rules (competition preset — build-castles — ONLY):

  Frame 0 (before either player has acted):
    * initial_mountains := type ∈ {MOUNTAIN, STRUCTURE_IN_FOG}. Neutral
      castles are stripped from competition maps and no castle can have been
      built yet, so every structure silhouette on the first frame is a
      mountain. Generals never appear in structures_in_fog (a fogged enemy
      general renders as plain FOG), so this cannot swallow a general.
      The mask is frozen for the rest of the game and is the COMPLETE
      mountain layout: every mountain is either visible or a silhouette on
      frame 0. Under any ruleset with neutral castles this rule is wrong —
      do not reuse the automaton there.

  Every frame (including frame 0):
    * visible := type ∉ {FOG, STRUCTURE_IN_FOG}.
    * known_castles |= (type == CASTLE)
                     | (type == STRUCTURE_IN_FOG  &  ~initial_mountains).
      Monotone: castles are never destroyed, only captured. A silhouette on
      a cell that was not a frame-0 mountain can only be a built castle —
      including cells remembered as plain (someone built there under fog).
    * enemy_general |= (type == GENERAL & owner == OPP). Generals never move.
    * last_owner, last_army := frame values where visible, else unchanged.
    * turns_since_seen := 0 where visible, else min(previous + 1, NEVER_SEEN).
    * ever_seen |= visible.

  Snapshot/resume (training continuation pools; deployment never resumes):
    a snapshot is the memory AFTER observing frame t. Resuming from it, act
    at t with the snapshot as-is — do NOT re-observe frame t — and update
    normally from frame t+1 on. Re-observing would double-age fogged cells.

  Auto-reset: a fresh episode re-initialises from its own frame 0 via
  init_from_frame; nothing carries over. reset_or_update covers the batched
  case where only some environments reset.
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp

from training.wire import (
    OWNER_OPP,
    TYPE_CASTLE,
    TYPE_FOG,
    TYPE_GENERAL,
    TYPE_MOUNTAIN,
    TYPE_STRUCTURE_IN_FOG,
    WireFrame,
)

# Sentinel age for never-seen cells. Games cap at 1200 turns and updates
# saturate here, so NEVER_SEEN is unreachable by aging alone; ever_seen
# disambiguates regardless.
NEVER_SEEN = 10_000


class MemoryState(NamedTuple):
    """Per-player persistent knowledge. All fields (H, W); dtypes fixed."""

    initial_mountains: jnp.ndarray  # bool, frozen at frame 0, complete
    known_castles: jnp.ndarray      # bool, monotone
    enemy_general: jnp.ndarray      # bool, monotone
    last_owner: jnp.ndarray         # int32 OWNER_*, valid where ever_seen
    last_army: jnp.ndarray          # int32, valid where ever_seen
    turns_since_seen: jnp.ndarray   # int32, 0 = visible now
    ever_seen: jnp.ndarray          # bool


def _observe(mem: MemoryState, frame: WireFrame) -> MemoryState:
    """Fold one frame into memory. initial_mountains passes through."""
    visible = (frame.type_grid != TYPE_FOG) & (frame.type_grid != TYPE_STRUCTURE_IN_FOG)

    known_castles = (
        mem.known_castles
        | (frame.type_grid == TYPE_CASTLE)
        | ((frame.type_grid == TYPE_STRUCTURE_IN_FOG) & ~mem.initial_mountains)
    )
    enemy_general = mem.enemy_general | (
        (frame.type_grid == TYPE_GENERAL) & (frame.owner_grid == OWNER_OPP)
    )

    return MemoryState(
        initial_mountains=mem.initial_mountains,
        known_castles=known_castles,
        enemy_general=enemy_general,
        last_owner=jnp.where(visible, frame.owner_grid, mem.last_owner),
        last_army=jnp.where(visible, frame.army_grid, mem.last_army),
        turns_since_seen=jnp.where(
            visible, 0, jnp.minimum(mem.turns_since_seen + 1, NEVER_SEEN)
        ).astype(jnp.int32),
        ever_seen=mem.ever_seen | visible,
    )


def blank(shape: tuple[int, int]) -> MemoryState:
    """All-unknown memory; only meaningful as input to init_from_frame."""
    b = jnp.zeros(shape, dtype=bool)
    i = jnp.zeros(shape, dtype=jnp.int32)
    return MemoryState(
        initial_mountains=b,
        known_castles=b,
        enemy_general=b,
        last_owner=i,
        last_army=i,
        turns_since_seen=jnp.full(shape, NEVER_SEEN, dtype=jnp.int32),
        ever_seen=b,
    )


def init_from_frame(frame: WireFrame) -> MemoryState:
    """Memory after observing frame 0 (the pre-action handshake frame)."""
    mem = blank(frame.type_grid.shape)
    mem = mem._replace(
        initial_mountains=(frame.type_grid == TYPE_MOUNTAIN)
        | (frame.type_grid == TYPE_STRUCTURE_IN_FOG)
    )
    return _observe(mem, frame)


def update(mem: MemoryState, frame: WireFrame) -> MemoryState:
    """Memory after observing one post-frame-0 frame."""
    return _observe(mem, frame)


def reset_or_update(
    reset_mem: MemoryState, mem: MemoryState, frame: WireFrame, was_reset: jnp.ndarray
) -> MemoryState:
    """Batched-collector step: fresh episodes take reset_mem, others update.

    `reset_mem` is init_from_frame(frame) for ordinary auto-resets, or a
    restored snapshot for continuation-pool episodes (in which case `frame`
    is the snapshot's own frame and must not be re-observed — pass the
    snapshot straight through).
    """
    updated = update(mem, frame)
    return jax.tree.map(
        lambda r, u: jnp.where(was_reset, r, u), reset_mem, updated
    )
