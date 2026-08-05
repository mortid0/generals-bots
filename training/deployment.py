"""Wire-only deployment boundary shared by Python parity and the C++ actor.

The Stage 9 tactical oracle operates on :class:`generals.core.game.GameState`
because it also serves as an engine-parity reference.  A deployed agent never
receives that privileged state.  This module constructs the deliberately
partial state that is sufficient for the bounded one-tick resolver using only
the current perspective-relative wire frame, persistent actor memory, exact
board dimensions, and the handshake seat.

Unknown cells remain neutral with zero armies.  That is safe at this boundary:
the tactical candidate set is restricted to currently visible sources and
destinations, and every cell adjacent to either visible own territory or the
own general is visible under the competition fog rule.  The remembered enemy
general location is exposed only after discovery.  Consequently hidden owner
or army changes cannot affect a deployment decision.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

from generals.core.game import GameState
from training import tactical as T
from training.features import ACTOR_BOARD_SIZE
from training.memory import MemoryState
from training.wire import (
    OWNER_ME,
    OWNER_OPP,
    TYPE_FOG,
    TYPE_GENERAL,
    TYPE_STRUCTURE_IN_FOG,
    WireFrame,
)


# Increment when the reconstruction rules or tactical call contract changes.
DEPLOYMENT_TACTICAL_ADAPTER_VERSION = 1


def _validated_dims(frame: WireFrame, grid_dims) -> jnp.ndarray:
    shape = frame.type_grid.shape
    if len(shape) != 2:
        raise ValueError(f"deployment wire grids must be rank 2, got {shape}")
    if any(axis < 1 or axis > ACTOR_BOARD_SIZE for axis in shape):
        raise ValueError(
            "deployment wire dimensions must each lie in "
            f"1..{ACTOR_BOARD_SIZE}, got {shape}"
        )
    if frame.owner_grid.shape != shape or frame.army_grid.shape != shape:
        raise ValueError("deployment wire grids must have identical shapes")
    if grid_dims is None:
        grid_dims = shape
    dims = jnp.asarray(grid_dims)
    if dims.shape != (2,):
        raise ValueError(f"grid_dims must have shape (2,), got {dims.shape}")
    if dims.dtype == jnp.bool_ or not jnp.issubdtype(dims.dtype, jnp.integer):
        raise TypeError(f"grid_dims must use an integer dtype, got {dims.dtype}")
    if not isinstance(dims, jax.core.Tracer):
        height, width = (int(value) for value in dims)
        if not (1 <= height <= shape[0] and 1 <= width <= shape[1]):
            raise ValueError(
                f"grid_dims {(height, width)} do not fit wire shape {shape}"
            )
        if shape != (ACTOR_BOARD_SIZE, ACTOR_BOARD_SIZE) and (
            height,
            width,
        ) != shape:
            raise ValueError(
                f"exact deployment shape {shape} requires matching grid_dims"
            )
    return dims.astype(jnp.int32)


def _active_for_shape(shape: tuple[int, int], dims: jnp.ndarray) -> jnp.ndarray:
    rows = jnp.arange(shape[0], dtype=jnp.int32)[:, None]
    cols = jnp.arange(shape[1], dtype=jnp.int32)[None, :]
    return (rows < dims[0]) & (cols < dims[1])


def visible_known_mask(
    frame: WireFrame, grid_dims=None
) -> jnp.ndarray:
    """Return cells whose current owner and army are available to deployment."""
    dims = _validated_dims(frame, grid_dims)
    active = _active_for_shape(frame.type_grid.shape, dims)
    visible = (frame.type_grid != TYPE_FOG) & (
        frame.type_grid != TYPE_STRUCTURE_IN_FOG
    )
    return active & visible


def wire_tactical_state(
    frame: WireFrame,
    memory: MemoryState,
    seat,
    grid_dims=None,
) -> GameState:
    """Reconstruct the non-privileged state consumed by the tactical oracle.

    ``seat`` is the absolute player id learned in the handshake.  Wire owner
    codes remain perspective-relative and are placed into the corresponding
    absolute ownership plane here.
    """
    dims = _validated_dims(frame, grid_dims)
    shape = frame.type_grid.shape
    if any(getattr(memory, name).shape != shape for name in memory._fields):
        raise ValueError("deployment memory grids must match the wire shape")

    seat_value = jnp.asarray(seat)
    if seat_value.shape != ():
        raise ValueError("deployment seat must be a scalar")
    if seat_value.dtype == jnp.bool_ or not jnp.issubdtype(
        seat_value.dtype, jnp.integer
    ):
        raise TypeError("deployment seat must use an integer dtype")
    if not isinstance(seat_value, jax.core.Tracer) and int(seat_value) not in (
        0,
        1,
    ):
        raise ValueError("deployment seat must be 0 or 1")
    seat_value = seat_value.astype(jnp.int32)

    active = _active_for_shape(shape, dims)
    known = visible_known_mask(frame, dims)
    own = active & (frame.owner_grid == OWNER_ME)
    opponent = known & (frame.owner_grid == OWNER_OPP)
    ownership_perspective = jnp.stack([own, opponent])
    ownership = jnp.where(
        seat_value == 0,
        ownership_perspective,
        ownership_perspective[::-1],
    )

    own_general = active & (frame.type_grid == TYPE_GENERAL) & own
    enemy_general = active & memory.enemy_general
    own_position = jnp.argwhere(own_general, size=1, fill_value=-1)[0]
    enemy_position = jnp.argwhere(enemy_general, size=1, fill_value=-1)[0]
    positions_perspective = jnp.stack([own_position, enemy_position])
    general_positions = jnp.where(
        seat_value == 0,
        positions_perspective,
        positions_perspective[::-1],
    ).astype(jnp.int32)

    mountains = active & memory.initial_mountains
    passable = active & ~mountains
    occupied = ownership[0] | ownership[1]
    return GameState(
        armies=jnp.where(known, frame.army_grid, 0).astype(jnp.int32),
        ownership=ownership.astype(jnp.bool_),
        ownership_neutral=passable & ~occupied,
        generals=own_general | enemy_general,
        castles=active & memory.known_castles,
        mountains=mountains,
        passable=passable,
        general_positions=general_positions,
        grid_dims=dims,
        time=frame.turn.astype(jnp.int32),
        winner=jnp.int32(-1),
        pool_idx=jnp.int32(0),
    )


def resolve_wire_tactical_action(
    frame: WireFrame,
    memory: MemoryState,
    seat,
    fallback_action: jnp.ndarray,
    grid_dims=None,
    *,
    deathtouch_turn: int = T.DEATHTOUCH_TURN,
    build_enabled: bool = True,
) -> T.TacticalDecision:
    """Apply the Stage 9 resolver at the strict deployment knowledge boundary."""
    state = wire_tactical_state(frame, memory, seat, grid_dims)
    known = visible_known_mask(frame, state.grid_dims)
    return T.resolve_tactical_action(
        state,
        jnp.asarray(seat, dtype=jnp.int32),
        fallback_action,
        known_mask=known,
        enemy_general_known=jnp.any(memory.enemy_general),
        deathtouch_turn=deathtouch_turn,
        build_enabled=build_enabled,
    )
