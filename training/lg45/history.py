"""Public full-game history contract for the LG-45 actor.

The state in this module is deterministic public actor memory.  It contains
no learned recurrent state and consumes only :class:`training.wire.WireFrame`
values.  Spatial transitions are retained losslessly in 1,200-entry circular
rings, while the actor sees a fixed 12-plane multiscale projection per player:
four exact recent transitions followed by eight signed sums over log-spaced
lag windows.  Scoreboards likewise retain the complete public game and are
presented as two grouped metric vectors.

Physical circular-ring order is deliberately private to this module.  Actor
inputs are always chronological, left-zero-padded, and contain no stale values
after a reset or before a ring becomes full.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

from training import features as legacy_features
from training import symmetry
from training.memory import MemoryState
from training.wire import (
    OWNER_ME,
    OWNER_OPP,
    TYPE_FOG,
    TYPE_STRUCTURE_IN_FOG,
    WireFrame,
)


HISTORY_ABI_VERSION = 2
HISTORY_TURNS = 1200
RECENT_LAGS = 4
AGGREGATE_WINDOWS = (
    (4, 8),
    (8, 16),
    (16, 32),
    (32, 64),
    (64, 128),
    (128, 256),
    (256, 512),
    (512, 1200),
)
SPATIAL_HISTORY_PLANES = RECENT_LAGS + len(AGGREGATE_WINDOWS)
COORDINATE_CHANNELS = ("row_coordinate", "column_coordinate")

_ARMY_LOG_DENOMINATOR = jnp.log(jnp.float32(2000.0))
_DELTA_LOG_DENOMINATOR = jnp.log(jnp.float32(500.0))


class LG45HistoryState(NamedTuple):
    """One perspective's exact public history carry.

    Leading batch axes are supported by ``init_from_frame``, ``update``, and
    ``reset_or_update``.  Spatial leaves end in ``H,W``; delta rings end in
    ``1200,H,W``; scoreboard rings and their validity mask end in ``1200``.
    Cursors identify the next physical slot to write and counts saturate at
    :data:`HISTORY_TURNS`.
    """

    last_own_army: jnp.ndarray       # (..., H, W) int32
    last_enemy_army: jnp.ndarray     # (..., H, W) int32, last observed
    own_army_deltas: jnp.ndarray     # (..., 1200, H, W) int32
    enemy_army_deltas: jnp.ndarray   # (..., 1200, H, W) int32
    delta_cursor: jnp.ndarray        # (...) int32, next physical write
    delta_count: jnp.ndarray         # (...) int32, saturating valid count
    own_army: jnp.ndarray            # (..., 1200) int32
    opp_army: jnp.ndarray            # (..., 1200) int32
    own_land: jnp.ndarray            # (..., 1200) int32
    opp_land: jnp.ndarray            # (..., 1200) int32
    scoreboard_valid: jnp.ndarray    # (..., 1200) bool, physical order
    scoreboard_cursor: jnp.ndarray   # (...) int32, next physical write
    scoreboard_count: jnp.ndarray    # (...) int32, saturating valid count


class LG45ActorInputs(NamedTuple):
    """Frozen public input bundle consumed by the LG-45 network."""

    planes: jnp.ndarray       # (57, 21, 21) float32
    history: jnp.ndarray      # (2, 2400) float32: army row, land row
    move_mask8: jnp.ndarray   # (8, 21, 21) bool
    build_mask: jnp.ndarray   # (21, 21) bool
    active: jnp.ndarray       # (21, 21) bool


def _validate_frame(frame: WireFrame) -> tuple[tuple[int, ...], int, int]:
    if not isinstance(frame, WireFrame):
        raise TypeError("LG-45 history requires a WireFrame")
    shape = frame.type_grid.shape
    if len(shape) < 2:
        raise ValueError("wire grids must end in two spatial dimensions")
    if frame.owner_grid.shape != shape or frame.army_grid.shape != shape:
        raise ValueError("wire type/owner/army grids must have identical shapes")
    leading = shape[:-2]
    for name in ("turn", "my_land", "my_army", "opp_land", "opp_army"):
        if getattr(frame, name).shape != leading:
            raise ValueError(
                f"wire scalar {name} must have leading shape {leading}, "
                f"got {getattr(frame, name).shape}"
            )
    return leading, shape[-2], shape[-1]


def _visible(frame: WireFrame) -> jnp.ndarray:
    return (frame.type_grid != TYPE_FOG) & (
        frame.type_grid != TYPE_STRUCTURE_IN_FOG
    )


def _current_own_army(frame: WireFrame) -> jnp.ndarray:
    return jnp.where(frame.owner_grid == OWNER_ME, frame.army_grid, 0).astype(
        jnp.int32
    )


def _visible_enemy_army(frame: WireFrame) -> jnp.ndarray:
    return jnp.where(
        _visible(frame) & (frame.owner_grid == OWNER_OPP),
        frame.army_grid,
        0,
    ).astype(jnp.int32)


def init_from_frame(frame: WireFrame) -> LG45HistoryState:
    """Initialize a fresh episode after observing its first public frame."""

    leading, height, width = _validate_frame(frame)
    delta_shape = leading + (HISTORY_TURNS, height, width)
    scoreboard_shape = leading + (HISTORY_TURNS,)
    own_army = jnp.zeros(scoreboard_shape, dtype=jnp.int32)
    opp_army = jnp.zeros(scoreboard_shape, dtype=jnp.int32)
    own_land = jnp.zeros(scoreboard_shape, dtype=jnp.int32)
    opp_land = jnp.zeros(scoreboard_shape, dtype=jnp.int32)
    valid = jnp.zeros(scoreboard_shape, dtype=jnp.bool_)

    # Slot zero is the first physical entry; chronological presentation moves
    # it to the right edge until more public frames arrive.
    own_army = own_army.at[..., 0].set(frame.my_army.astype(jnp.int32))
    opp_army = opp_army.at[..., 0].set(frame.opp_army.astype(jnp.int32))
    own_land = own_land.at[..., 0].set(frame.my_land.astype(jnp.int32))
    opp_land = opp_land.at[..., 0].set(frame.opp_land.astype(jnp.int32))
    valid = valid.at[..., 0].set(True)
    scalar_shape = leading
    return LG45HistoryState(
        last_own_army=_current_own_army(frame),
        last_enemy_army=_visible_enemy_army(frame),
        own_army_deltas=jnp.zeros(delta_shape, dtype=jnp.int32),
        enemy_army_deltas=jnp.zeros(delta_shape, dtype=jnp.int32),
        delta_cursor=jnp.zeros(scalar_shape, dtype=jnp.int32),
        delta_count=jnp.zeros(scalar_shape, dtype=jnp.int32),
        own_army=own_army,
        opp_army=opp_army,
        own_land=own_land,
        opp_land=opp_land,
        scoreboard_valid=valid,
        scoreboard_cursor=jnp.ones(scalar_shape, dtype=jnp.int32),
        scoreboard_count=jnp.ones(scalar_shape, dtype=jnp.int32),
    )


def _validate_state_for_frame(
    state: LG45HistoryState, frame: WireFrame
) -> tuple[tuple[int, ...], int, int]:
    if not isinstance(state, LG45HistoryState):
        raise TypeError("state must be an LG45HistoryState")
    leading, height, width = _validate_frame(frame)
    spatial = leading + (height, width)
    delta_shape = leading + (HISTORY_TURNS, height, width)
    scoreboard_shape = leading + (HISTORY_TURNS,)
    if state.last_own_army.shape != spatial or state.last_enemy_army.shape != spatial:
        raise ValueError("LG-45 last-army grids must match the wire grids")
    if state.own_army_deltas.shape != delta_shape or (
        state.enemy_army_deltas.shape != delta_shape
    ):
        raise ValueError(
            "LG-45 own/enemy delta rings must have shape "
            f"{delta_shape}"
        )
    for name in ("own_army", "opp_army", "own_land", "opp_land"):
        if getattr(state, name).shape != scoreboard_shape:
            raise ValueError(
                f"LG-45 scoreboard {name} must have shape {scoreboard_shape}"
            )
    if state.scoreboard_valid.shape != scoreboard_shape:
        raise ValueError("LG-45 scoreboard validity mask has the wrong shape")
    if state.scoreboard_valid.dtype != jnp.bool_:
        raise TypeError("LG-45 scoreboard_valid must use bool dtype")
    for name in (
        "delta_cursor",
        "delta_count",
        "scoreboard_cursor",
        "scoreboard_count",
    ):
        value = getattr(state, name)
        if value.shape != leading:
            raise ValueError(f"LG-45 {name} must have leading shape {leading}")
        if value.dtype != jnp.int32:
            raise TypeError(f"LG-45 {name} must use int32 dtype")
    return leading, height, width


def _write_spatial_ring(
    ring: jnp.ndarray, cursor: jnp.ndarray, value: jnp.ndarray
) -> jnp.ndarray:
    """Write one spatial value per leading lane at its dynamic cursor."""

    leading = cursor.shape
    lanes = 1
    for size in leading:
        lanes *= size
    height, width = ring.shape[-2:]
    flat_ring = ring.reshape((lanes, HISTORY_TURNS, height, width))
    flat_cursor = cursor.reshape((lanes,))
    flat_value = value.reshape((lanes, height, width))
    written = jax.vmap(lambda r, c, v: r.at[c].set(v))(
        flat_ring, flat_cursor, flat_value
    )
    return written.reshape(ring.shape)


def _write_scoreboard_ring(
    ring: jnp.ndarray, cursor: jnp.ndarray, value: jnp.ndarray
) -> jnp.ndarray:
    """Write one scalar per leading lane at its dynamic cursor."""

    leading = cursor.shape
    lanes = 1
    for size in leading:
        lanes *= size
    flat_ring = ring.reshape((lanes, HISTORY_TURNS))
    flat_cursor = cursor.reshape((lanes,))
    flat_value = value.reshape((lanes,))
    written = jax.vmap(lambda r, c, v: r.at[c].set(v))(
        flat_ring, flat_cursor, flat_value
    )
    return written.reshape(ring.shape)


def update(state: LG45HistoryState, frame: WireFrame) -> LG45HistoryState:
    """Fold one later public frame into an ongoing episode."""

    _validate_state_for_frame(state, frame)
    visible = _visible(frame)
    own_now = _current_own_army(frame)
    own_delta = (own_now - state.last_own_army).astype(jnp.int32)

    enemy_visible_now = jnp.where(
        frame.owner_grid == OWNER_OPP, frame.army_grid, 0
    ).astype(jnp.int32)
    enemy_delta = jnp.where(
        visible,
        enemy_visible_now - state.last_enemy_army,
        0,
    ).astype(jnp.int32)
    enemy_now = jnp.where(
        visible, enemy_visible_now, state.last_enemy_army
    ).astype(jnp.int32)

    delta_cursor = state.delta_cursor
    scoreboard_cursor = state.scoreboard_cursor
    next_delta_cursor = (delta_cursor + 1) % HISTORY_TURNS
    next_scoreboard_cursor = (scoreboard_cursor + 1) % HISTORY_TURNS
    return LG45HistoryState(
        last_own_army=own_now,
        last_enemy_army=enemy_now,
        own_army_deltas=_write_spatial_ring(
            state.own_army_deltas, delta_cursor, own_delta
        ),
        enemy_army_deltas=_write_spatial_ring(
            state.enemy_army_deltas, delta_cursor, enemy_delta
        ),
        delta_cursor=next_delta_cursor.astype(jnp.int32),
        delta_count=jnp.minimum(
            state.delta_count + jnp.int32(1), jnp.int32(HISTORY_TURNS)
        ),
        own_army=_write_scoreboard_ring(
            state.own_army, scoreboard_cursor, frame.my_army.astype(jnp.int32)
        ),
        opp_army=_write_scoreboard_ring(
            state.opp_army, scoreboard_cursor, frame.opp_army.astype(jnp.int32)
        ),
        own_land=_write_scoreboard_ring(
            state.own_land, scoreboard_cursor, frame.my_land.astype(jnp.int32)
        ),
        opp_land=_write_scoreboard_ring(
            state.opp_land, scoreboard_cursor, frame.opp_land.astype(jnp.int32)
        ),
        scoreboard_valid=_write_scoreboard_ring(
            state.scoreboard_valid,
            scoreboard_cursor,
            jnp.ones_like(frame.my_army, dtype=jnp.bool_),
        ),
        scoreboard_cursor=next_scoreboard_cursor.astype(jnp.int32),
        scoreboard_count=jnp.minimum(
            state.scoreboard_count + jnp.int32(1), jnp.int32(HISTORY_TURNS)
        ),
    )


def reset_or_update(
    state: LG45HistoryState, frame: WireFrame, was_reset: jnp.ndarray
) -> LG45HistoryState:
    """Reset selected leading lanes and update all remaining lanes once."""

    leading, _, _ = _validate_state_for_frame(state, frame)
    condition = jnp.asarray(was_reset, dtype=jnp.bool_)
    if condition.shape != leading:
        raise ValueError(
            f"reset mask must match history leading axes {leading}, "
            f"got {condition.shape}"
        )
    fresh = init_from_frame(frame)
    ongoing = update(state, frame)

    def choose(reset_value, update_value):
        selector = condition.reshape(
            condition.shape + (1,) * (reset_value.ndim - condition.ndim)
        )
        return jnp.where(selector, reset_value, update_value)

    return jax.tree.map(choose, fresh, ongoing)


def _logical_delta_lags(
    ring: jnp.ndarray, cursor: jnp.ndarray, count: jnp.ndarray
) -> jnp.ndarray:
    """Return newest-first logical lags for one unbatched spatial ring."""

    if cursor.shape != () or count.shape != () or ring.ndim != 3:
        raise ValueError("actor delta projection requires one unbatched history lane")
    lags = jnp.arange(HISTORY_TURNS, dtype=jnp.int32)
    indices = (cursor - jnp.int32(1) - lags) % HISTORY_TURNS
    ordered = jnp.take(ring, indices, axis=0)
    return jnp.where(
        (lags < count)[:, None, None], ordered, jnp.int32(0)
    )


def _normalize_delta(values: jnp.ndarray) -> jnp.ndarray:
    values = values.astype(jnp.float32)
    return (
        jnp.sign(values)
        * jnp.log1p(jnp.abs(values))
        / _DELTA_LOG_DENOMINATOR
    ).astype(jnp.float32)


def spatial_history_planes(state: LG45HistoryState) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Project full rings to the fixed own/enemy 12-plane actor summaries."""

    own_lags = _logical_delta_lags(
        state.own_army_deltas, state.delta_cursor, state.delta_count
    )
    enemy_lags = _logical_delta_lags(
        state.enemy_army_deltas, state.delta_cursor, state.delta_count
    )

    def project(lags: jnp.ndarray) -> jnp.ndarray:
        planes = [lags[index] for index in range(RECENT_LAGS)]
        planes.extend(
            jnp.sum(lags[start:end], axis=0, dtype=jnp.int32)
            for start, end in AGGREGATE_WINDOWS
        )
        return _normalize_delta(jnp.stack(planes, axis=0))

    return project(own_lags), project(enemy_lags)


def _chronological_scoreboard(
    ring: jnp.ndarray,
    valid_ring: jnp.ndarray,
    cursor: jnp.ndarray,
    count: jnp.ndarray,
) -> jnp.ndarray:
    """Return one unbatched scoreboard in left-padded chronological order."""

    if ring.shape != (HISTORY_TURNS,) or valid_ring.shape != (HISTORY_TURNS,):
        raise ValueError("actor scoreboard projection requires one unbatched lane")
    if cursor.shape != () or count.shape != ():
        raise ValueError("actor scoreboard projection requires scalar ring metadata")
    positions = jnp.arange(HISTORY_TURNS, dtype=jnp.int32)
    left_padding = jnp.int32(HISTORY_TURNS) - count
    logical_offsets = positions - left_padding
    indices = (cursor - count + logical_offsets) % HISTORY_TURNS
    values = jnp.take(ring, indices, axis=0)
    valid = (positions >= left_padding) & jnp.take(valid_ring, indices, axis=0)
    return jnp.where(valid, values, jnp.int32(0))


def scoreboard_history(state: LG45HistoryState, cells) -> jnp.ndarray:
    """Return normalized grouped scoreboard tokens with shape ``(2, 2400)``.

    Row zero is army: own 1,200 chronological values followed by opponent
    1,200.  Row one is land in the same order.  Pregame slots remain zero.
    """

    ordered = [
        _chronological_scoreboard(
            values,
            state.scoreboard_valid,
            state.scoreboard_cursor,
            state.scoreboard_count,
        )
        for values in (state.own_army, state.opp_army, state.own_land, state.opp_land)
    ]
    own_army, opp_army, own_land, opp_land = ordered
    army = jnp.concatenate((own_army, opp_army)).astype(jnp.float32)
    army = jnp.log1p(army) / _ARMY_LOG_DENOMINATOR
    active_cells = jnp.maximum(jnp.asarray(cells, dtype=jnp.float32), 1.0)
    land = jnp.concatenate((own_land, opp_land)).astype(jnp.float32)
    land = land / active_cells
    return jnp.stack((army, land), axis=0).astype(jnp.float32)


def _coordinate_planes(active: jnp.ndarray) -> jnp.ndarray:
    coordinates = jnp.linspace(
        0.0,
        1.0,
        legacy_features.ACTOR_BOARD_SIZE,
        dtype=jnp.float32,
    )
    row = jnp.broadcast_to(coordinates[:, None], active.shape)
    column = jnp.broadcast_to(coordinates[None, :], active.shape)
    return jnp.stack((row, column)) * active[None, :, :]


def _pad_spatial_history(values: jnp.ndarray) -> jnp.ndarray:
    if values.ndim != 3 or values.shape[0] != SPATIAL_HISTORY_PLANES:
        raise ValueError(
            "spatial history must have shape "
            f"({SPATIAL_HISTORY_PLANES}, H, W), got {values.shape}"
        )
    _, height, width = values.shape
    side = legacy_features.ACTOR_BOARD_SIZE
    if not 1 <= height <= side or not 1 <= width <= side:
        raise ValueError("spatial history does not fit the actor canvas")
    return jnp.pad(values, ((0, 0), (0, side - height), (0, side - width)))


def actor_inputs(
    frame: WireFrame,
    memory: MemoryState,
    history: LG45HistoryState,
    seat,
    grid_dims=None,
) -> LG45ActorInputs:
    """Build the frozen LG-45 public actor input from one history lane."""

    _, height, width = _validate_state_for_frame(history, frame)
    if frame.type_grid.ndim != 2:
        raise ValueError("LG-45 actor input reconstruction requires one history lane")
    base = legacy_features.actor_inputs(frame, memory, seat, grid_dims)
    own_history, enemy_history = spatial_history_planes(history)
    own_history = _pad_spatial_history(own_history)
    enemy_history = _pad_spatial_history(enemy_history)
    own_history = own_history * base.active[None, :, :]
    enemy_history = enemy_history * base.active[None, :, :]
    planes = jnp.concatenate(
        (
            base.planes,
            _coordinate_planes(base.active),
            own_history,
            enemy_history,
        ),
        axis=0,
    ).astype(jnp.float32)
    expected_planes = len(legacy_features.CHANNELS) + 2 + 2 * SPATIAL_HISTORY_PLANES
    if planes.shape != (
        expected_planes,
        legacy_features.ACTOR_BOARD_SIZE,
        legacy_features.ACTOR_BOARD_SIZE,
    ):
        raise ValueError("LG-45 actor planes do not match the frozen 57-plane ABI")
    del height, width
    return LG45ActorInputs(
        planes=planes,
        history=scoreboard_history(history, base.active.sum()),
        move_mask8=base.move_mask8,
        build_mask=base.build_mask,
        active=base.active,
    )


def transform_history(state: LG45HistoryState, transform: int) -> LG45HistoryState:
    """Apply one static D4 transform to spatial history fields only."""

    if not isinstance(state, LG45HistoryState):
        raise TypeError("state must be an LG45HistoryState")
    return state._replace(
        last_own_army=symmetry.transform_plane(state.last_own_army, transform),
        last_enemy_army=symmetry.transform_plane(state.last_enemy_army, transform),
        own_army_deltas=symmetry.transform_plane(state.own_army_deltas, transform),
        enemy_army_deltas=symmetry.transform_plane(state.enemy_army_deltas, transform),
    )


def transform_history_dynamic(
    state: LG45HistoryState, transform
) -> LG45HistoryState:
    """Apply a traced D4 transform to square spatial history fields."""

    if not isinstance(state, LG45HistoryState):
        raise TypeError("state must be an LG45HistoryState")
    return state._replace(
        last_own_army=symmetry.transform_plane_dynamic(
            state.last_own_army, transform
        ),
        last_enemy_army=symmetry.transform_plane_dynamic(
            state.last_enemy_army, transform
        ),
        own_army_deltas=symmetry.transform_plane_dynamic(
            state.own_army_deltas, transform
        ),
        enemy_army_deltas=symmetry.transform_plane_dynamic(
            state.enemy_army_deltas, transform
        ),
    )


def transform_actor_inputs(
    inputs: LG45ActorInputs, transform: int
) -> LG45ActorInputs:
    """Apply one static D4 transform while regenerating canonical coordinates."""

    if not isinstance(inputs, LG45ActorInputs):
        raise TypeError("inputs must be an LG45ActorInputs")
    base_count = len(legacy_features.CHANNELS)
    transformed_active = symmetry.transform_plane(inputs.active, transform)
    planes = jnp.concatenate(
        (
            symmetry.transform_plane(inputs.planes[:base_count], transform),
            _coordinate_planes(transformed_active),
            symmetry.transform_plane(inputs.planes[base_count + 2 :], transform),
        ),
        axis=0,
    )
    return inputs._replace(
        planes=planes,
        move_mask8=symmetry.transform_move_channels(
            inputs.move_mask8, transform
        ),
        build_mask=symmetry.transform_plane(inputs.build_mask, transform),
        active=transformed_active,
    )


def transform_actor_inputs_dynamic(
    inputs: LG45ActorInputs, transform
) -> LG45ActorInputs:
    """Traced-selector counterpart of :func:`transform_actor_inputs`."""

    if not isinstance(inputs, LG45ActorInputs):
        raise TypeError("inputs must be an LG45ActorInputs")
    base_count = len(legacy_features.CHANNELS)
    transformed_active = symmetry.transform_plane_dynamic(
        inputs.active, transform
    )
    planes = jnp.concatenate(
        (
            symmetry.transform_plane_dynamic(
                inputs.planes[:base_count], transform
            ),
            _coordinate_planes(transformed_active),
            symmetry.transform_plane_dynamic(
                inputs.planes[base_count + 2 :], transform
            ),
        ),
        axis=0,
    )
    return inputs._replace(
        planes=planes,
        move_mask8=symmetry.transform_move_channels_dynamic(
            inputs.move_mask8, transform
        ),
        build_mask=symmetry.transform_plane_dynamic(
            inputs.build_mask, transform
        ),
        active=transformed_active,
    )


def channel_names() -> tuple[str, ...]:
    """Return the ordered 57-plane names for manifests and parity tests."""

    summaries = tuple(f"lag_{lag}" for lag in range(RECENT_LAGS)) + tuple(
        f"sum_{start}_{end - 1}" for start, end in AGGREGATE_WINDOWS
    )
    own = tuple(f"own_army_delta_{name}" for name in summaries)
    enemy = tuple(f"enemy_army_delta_{name}" for name in summaries)
    return tuple(legacy_features.CHANNELS) + COORDINATE_CHANNELS + own + enemy


# Concise aliases used by network, replay, and checkpoint code.
HistoryState = LG45HistoryState
ActorInputs = LG45ActorInputs

