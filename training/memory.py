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
    create a typed ContinuationSnapshot with init_snapshot or update_snapshot.
    It holds memory AFTER observing frame t and both static ABI versions.
    resume validates and unwraps it without re-observing frame t; act at t
    with that pair and update normally from frame t+1 on. Re-observing would
    double-age fogged cells.

  Auto-reset: a fresh episode re-initialises from its own frame 0 via
  init_from_frame; nothing carries over. reset_or_update covers the batched
  case where only some environments reset.
"""
from dataclasses import dataclass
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
    WIRE_ABI_VERSION,
    WireFrame,
)

# Sentinel age for never-seen cells. Games cap at 1200 turns and updates
# saturate here, so NEVER_SEEN is unreachable by aging alone; ever_seen
# disambiguates regardless.
NEVER_SEEN = 10_000

# Increment whenever the MemoryState fields or transition semantics change.
# This is intentionally independent of the wire ABI: either side may evolve
# without pretending that the other contract changed as well.
MEMORY_ABI_VERSION = 1


class MemoryState(NamedTuple):
    """Per-player persistent knowledge. All fields (H, W); dtypes fixed."""

    initial_mountains: jnp.ndarray  # bool, frozen at frame 0, complete
    known_castles: jnp.ndarray      # bool, monotone
    enemy_general: jnp.ndarray      # bool, monotone
    last_owner: jnp.ndarray         # int32 OWNER_*, valid where ever_seen
    last_army: jnp.ndarray          # int32, valid where ever_seen
    turns_since_seen: jnp.ndarray   # int32, 0 = visible now
    ever_seen: jnp.ndarray          # bool


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True, eq=False)
class ContinuationSnapshot:
    """A post-observation frame/memory pair with static ABI metadata.

    The frame and memory are dynamic pytree children, while ABI versions are
    static auxiliary data. Consequently ``resume`` can fail closed while a
    snapshot is passed through ``jit`` or ``vmap`` rather than trying to make
    a Python decision from a traced version scalar. Equality and hashing
    intentionally use object identity: snapshots are safe cache/static-argument
    keys, and callers compare payloads explicitly rather than applying array
    equality through the wrapper.
    """

    frame: WireFrame
    memory: MemoryState
    wire_abi_version: int = WIRE_ABI_VERSION
    memory_abi_version: int = MEMORY_ABI_VERSION

    def tree_flatten(self):
        children = (self.frame, self.memory)
        aux_data = (self.wire_abi_version, self.memory_abi_version)
        return children, aux_data

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        wire_abi_version, memory_abi_version = aux_data
        frame, memory = children
        return cls(
            frame=frame,
            memory=memory,
            wire_abi_version=wire_abi_version,
            memory_abi_version=memory_abi_version,
        )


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


def blank(shape: tuple[int, ...]) -> MemoryState:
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
    # Inspecting a concrete JAX value from Python forces a device sync. Keep
    # the frame-zero assertion available for explicit debug/reference runs,
    # while the default collector path treats frame zero as a precondition and
    # remains fully asynchronous. Traced inputs always use the precondition.
    should_check_turn = (
        jax.config.jax_enable_checks
        and not isinstance(frame.turn, jax.core.Tracer)
    )
    if should_check_turn and not bool(jnp.all(jnp.asarray(frame.turn) == 0)):
        raise ValueError(
            "init_from_frame requires frame 0 (turn == 0); "
            f"got {frame.turn!r}"
        )

    mem = blank(frame.type_grid.shape)
    mem = mem._replace(
        initial_mountains=(frame.type_grid == TYPE_MOUNTAIN)
        | (frame.type_grid == TYPE_STRUCTURE_IN_FOG)
    )
    return _observe(mem, frame)


def update(mem: MemoryState, frame: WireFrame) -> MemoryState:
    """Memory after observing one post-frame-0 frame."""
    return _observe(mem, frame)


def init_snapshot(frame: WireFrame) -> ContinuationSnapshot:
    """Capture frame 0 and its memory after observing it exactly once."""
    return ContinuationSnapshot(frame=frame, memory=init_from_frame(frame))


def update_snapshot(mem: MemoryState, frame: WireFrame) -> ContinuationSnapshot:
    """Capture a later frame and its memory after observing it exactly once."""
    return ContinuationSnapshot(frame=frame, memory=update(mem, frame))


def resume(saved: ContinuationSnapshot) -> tuple[WireFrame, MemoryState]:
    """Validate and unwrap a continuation without observing its frame again."""
    if not isinstance(saved, ContinuationSnapshot):
        raise TypeError("resume requires a ContinuationSnapshot")
    if type(saved.wire_abi_version) is not int:
        raise ValueError("snapshot wire ABI version must be a static Python int")
    if saved.wire_abi_version != WIRE_ABI_VERSION:
        raise ValueError(
            "snapshot wire ABI version mismatch: "
            f"got {saved.wire_abi_version}, expected {WIRE_ABI_VERSION}"
        )
    if type(saved.memory_abi_version) is not int:
        raise ValueError("snapshot memory ABI version must be a static Python int")
    if saved.memory_abi_version != MEMORY_ABI_VERSION:
        raise ValueError(
            "snapshot memory ABI version mismatch: "
            f"got {saved.memory_abi_version}, expected {MEMORY_ABI_VERSION}"
        )
    return saved.frame, saved.memory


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

    def select(reset_value, updated_value):
        # A collector mask has shape (...batch dimensions...), while every
        # MemoryState leaf appends H,W. jnp.where aligns dimensions from the
        # right, so a raw (B,) condition does not broadcast over (B,H,W).
        # Append singleton spatial axes explicitly. The scalar case remains
        # valid and broadcasts over an unbatched (H,W) leaf.
        condition = jnp.asarray(was_reset, dtype=bool)
        expected_leaf_ndim = condition.ndim + 2
        if (
            reset_value.ndim != expected_leaf_ndim
            or updated_value.ndim != expected_leaf_ndim
        ):
            raise ValueError(
                "reset mask must contain every batch axis and no spatial axes: "
                f"mask ndim {condition.ndim} requires memory leaf ndim "
                f"{expected_leaf_ndim}, got reset/update leaf ndims "
                f"{reset_value.ndim}/{updated_value.ndim}"
            )
        if reset_value.shape != updated_value.shape:
            raise ValueError(
                "reset and updated memory leaves must have identical shapes: "
                f"got {reset_value.shape} and {updated_value.shape}"
            )
        if condition.shape != updated_value.shape[:-2]:
            raise ValueError(
                "reset mask shape must exactly match memory batch axes: "
                f"got mask shape {condition.shape} for memory leaf shape "
                f"{updated_value.shape}"
            )
        condition = jnp.reshape(condition, condition.shape + (1, 1))
        return jnp.where(condition, reset_value, updated_value)

    return jax.tree.map(select, reset_mem, updated)
