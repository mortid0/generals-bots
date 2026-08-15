"""Run4 observation history and history-aware actor inputs.

The frozen Atlas memory remains the authority for persistent fog knowledge and
exact action legality.  Run4 adds only the temporal information needed by the
history Transformer:

* seven newest-first own-army delta planes;
* seven newest-first *observed* enemy-army delta planes; and
* 512 chronological opponent-army and opponent-land totals.

Spatial channel zero is the current transition; temporal rings are
oldest-to-newest.  A new episode starts with zero spatial deltas and exactly
one valid scoreboard sample.  Unlike the published original-rules code, Run4
retains the last *observed* enemy army through fog and emits zero delta while
hidden.  That competition-specific correction prevents a wire-masked zero
from becoming a fictitious army loss; it neither observes nor reconstructs a
hidden change.  All state is perspective-relative and derives exclusively
from the public wire frame.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

from training import features as legacy_features
from training import symmetry as symmetry
from training.memory import MemoryState
from training.run4.config import Run4ModelConfig
from training.wire import (
    OWNER_ME,
    OWNER_OPP,
    TYPE_FOG,
    TYPE_STRUCTURE_IN_FOG,
    WireFrame,
)


HISTORY_ABI_VERSION = 1
DEFAULT_HISTORY_SIZE = 7
DEFAULT_TEMPORAL_WINDOW = 512
COORDINATE_CHANNELS = ("row_coordinate", "column_coordinate")
_ARMY_LOG_DENOMINATOR = jnp.log(jnp.float32(2000.0))
_DELTA_LOG_DENOMINATOR = jnp.log(jnp.float32(500.0))


class Run4HistoryState(NamedTuple):
    """One perspective's exact Run4 history carry.

    Leading batch axes are permitted.  Spatial leaves end in ``H,W`` and
    delta leaves end in ``K,H,W``.  Temporal leaves end in ``T``.
    """

    last_own_army: jnp.ndarray       # (..., H, W) int32
    last_enemy_army: jnp.ndarray     # (..., H, W) int32, last observed
    own_army_deltas: jnp.ndarray     # (..., K, H, W) int32, newest first
    enemy_army_deltas: jnp.ndarray   # (..., K, H, W) int32, newest first
    opponent_army: jnp.ndarray       # (..., T) int32
    opponent_land: jnp.ndarray       # (..., T) int32
    temporal_valid: jnp.ndarray      # (..., T) bool


class Run4ActorInputs(NamedTuple):
    """History-aware actor bundle on the fixed deployment canvas."""

    planes: jnp.ndarray          # (31 + 2 + 2K, 21, 21) float32
    scalars: jnp.ndarray         # (16,) float32, legacy scalar ABI
    temporal: jnp.ndarray        # (2, T) float32: opponent army, land
    temporal_valid: jnp.ndarray  # (T,) bool
    move_mask8: jnp.ndarray      # (8, 21, 21) bool
    build_mask: jnp.ndarray      # (21, 21) bool
    active: jnp.ndarray          # (21, 21) bool


def _model_sizes(
    config: Run4ModelConfig | None,
) -> tuple[int, int]:
    if config is None:
        return DEFAULT_HISTORY_SIZE, DEFAULT_TEMPORAL_WINDOW
    if not isinstance(config, Run4ModelConfig):
        raise TypeError("config must be a Run4ModelConfig or None")
    return config.history_size, config.temporal_window


def _validate_frame(frame: WireFrame) -> tuple[tuple[int, ...], int, int]:
    if not isinstance(frame, WireFrame):
        raise TypeError("Run4 history requires a WireFrame")
    grid_shape = frame.type_grid.shape
    if len(grid_shape) < 2:
        raise ValueError("wire grids must end in two spatial dimensions")
    if frame.owner_grid.shape != grid_shape or frame.army_grid.shape != grid_shape:
        raise ValueError("wire type/owner/army grids must have identical shapes")
    leading = grid_shape[:-2]
    for name in ("turn", "my_land", "my_army", "opp_land", "opp_army"):
        if getattr(frame, name).shape != leading:
            raise ValueError(
                f"wire scalar {name} must have leading shape {leading}, "
                f"got {getattr(frame, name).shape}"
            )
    return leading, grid_shape[-2], grid_shape[-1]


def _visible(frame: WireFrame) -> jnp.ndarray:
    return (frame.type_grid != TYPE_FOG) & (
        frame.type_grid != TYPE_STRUCTURE_IN_FOG
    )


def _current_own_army(frame: WireFrame) -> jnp.ndarray:
    return jnp.where(frame.owner_grid == OWNER_ME, frame.army_grid, 0).astype(
        jnp.int32
    )


def _initial_enemy_army(frame: WireFrame) -> jnp.ndarray:
    return jnp.where(
        _visible(frame) & (frame.owner_grid == OWNER_OPP),
        frame.army_grid,
        0,
    ).astype(jnp.int32)


def init_from_frame(
    frame: WireFrame,
    config: Run4ModelConfig | None = None,
) -> Run4HistoryState:
    """Initialize a fresh episode after observing its first wire frame."""

    history_size, temporal_window = _model_sizes(config)
    return _init_with_sizes(frame, history_size, temporal_window)


def _init_with_sizes(
    frame: WireFrame,
    history_size: int,
    temporal_window: int,
) -> Run4HistoryState:
    leading, height, width = _validate_frame(frame)
    delta_shape = leading + (history_size, height, width)
    temporal_shape = leading + (temporal_window,)
    opponent_army = jnp.zeros(temporal_shape, dtype=jnp.int32)
    opponent_land = jnp.zeros(temporal_shape, dtype=jnp.int32)
    valid = jnp.zeros(temporal_shape, dtype=jnp.bool_)
    opponent_army = opponent_army.at[..., -1].set(
        frame.opp_army.astype(jnp.int32)
    )
    opponent_land = opponent_land.at[..., -1].set(
        frame.opp_land.astype(jnp.int32)
    )
    valid = valid.at[..., -1].set(True)
    return Run4HistoryState(
        last_own_army=_current_own_army(frame),
        last_enemy_army=_initial_enemy_army(frame),
        own_army_deltas=jnp.zeros(delta_shape, dtype=jnp.int32),
        enemy_army_deltas=jnp.zeros(delta_shape, dtype=jnp.int32),
        opponent_army=opponent_army,
        opponent_land=opponent_land,
        temporal_valid=valid,
    )


def _append(ring: jnp.ndarray, value: jnp.ndarray) -> jnp.ndarray:
    if ring.shape[:-1] != value.shape:
        raise ValueError(
            f"ring value shape {value.shape} must match {ring.shape[:-1]}"
        )
    return jnp.concatenate((ring[..., 1:], value[..., None]), axis=-1)


def _append_plane(ring: jnp.ndarray, value: jnp.ndarray) -> jnp.ndarray:
    if ring.shape[:-3] + ring.shape[-2:] != value.shape:
        raise ValueError(
            "plane-ring value must match its leading and spatial shapes: "
            f"got {value.shape} for {ring.shape}"
        )
    return jnp.concatenate((value[..., None, :, :], ring[..., :-1, :, :]), axis=-3)


def _validate_state_for_frame(
    state: Run4HistoryState,
    frame: WireFrame,
) -> tuple[tuple[int, ...], int, int, int, int]:
    if not isinstance(state, Run4HistoryState):
        raise TypeError("state must be a Run4HistoryState")
    leading, height, width = _validate_frame(frame)
    spatial = leading + (height, width)
    if state.last_own_army.shape != spatial or state.last_enemy_army.shape != spatial:
        raise ValueError("Run4 last-army grids must match the wire grids")
    if state.own_army_deltas.ndim != len(leading) + 3:
        raise ValueError("Run4 own delta history has the wrong rank")
    if state.enemy_army_deltas.shape != state.own_army_deltas.shape:
        raise ValueError("Run4 own/enemy delta histories must match")
    if state.own_army_deltas.shape[:-3] != leading or (
        state.own_army_deltas.shape[-2:] != (height, width)
    ):
        raise ValueError("Run4 delta history must match wire leading/spatial axes")
    if state.opponent_army.shape != state.opponent_land.shape or (
        state.opponent_army.shape != state.temporal_valid.shape
    ):
        raise ValueError("Run4 temporal history leaves must have identical shapes")
    if state.opponent_army.shape[:-1] != leading:
        raise ValueError("Run4 temporal history leading axes must match the wire")
    if state.temporal_valid.dtype != jnp.bool_:
        raise TypeError("Run4 temporal_valid must have dtype bool")
    return (
        leading,
        height,
        width,
        state.own_army_deltas.shape[-3],
        state.opponent_army.shape[-1],
    )


def update(state: Run4HistoryState, frame: WireFrame) -> Run4HistoryState:
    """Fold one later frame into an ongoing episode history."""

    _validate_state_for_frame(state, frame)
    visible = _visible(frame)
    own_now = _current_own_army(frame)
    own_delta = own_now - state.last_own_army

    enemy_visible_now = jnp.where(
        frame.owner_grid == OWNER_OPP, frame.army_grid, 0
    ).astype(jnp.int32)
    enemy_delta = jnp.where(
        visible,
        enemy_visible_now - state.last_enemy_army,
        0,
    ).astype(jnp.int32)
    enemy_now = jnp.where(
        visible,
        enemy_visible_now,
        state.last_enemy_army,
    ).astype(jnp.int32)

    return Run4HistoryState(
        last_own_army=own_now,
        last_enemy_army=enemy_now,
        own_army_deltas=_append_plane(state.own_army_deltas, own_delta),
        enemy_army_deltas=_append_plane(state.enemy_army_deltas, enemy_delta),
        opponent_army=_append(
            state.opponent_army, frame.opp_army.astype(jnp.int32)
        ),
        opponent_land=_append(
            state.opponent_land, frame.opp_land.astype(jnp.int32)
        ),
        temporal_valid=_append(
            state.temporal_valid,
            jnp.ones_like(frame.opp_army, dtype=jnp.bool_),
        ),
    )


def reset_or_update(
    state: Run4HistoryState,
    frame: WireFrame,
    was_reset: jnp.ndarray,
) -> Run4HistoryState:
    """Reset selected leading lanes; update every other lane exactly once."""

    leading, _, _, history_size, temporal_window = _validate_state_for_frame(
        state, frame
    )
    condition = jnp.asarray(was_reset, dtype=jnp.bool_)
    if condition.shape != leading:
        raise ValueError(
            f"reset mask must match history leading axes {leading}, "
            f"got {condition.shape}"
        )
    fresh = _init_with_sizes(frame, history_size, temporal_window)
    ongoing = update(state, frame)

    def choose(reset_value, update_value):
        if reset_value.shape != update_value.shape:
            raise ValueError("fresh and updated Run4 history leaves must match")
        selector = condition.reshape(condition.shape + (1,) * (
            reset_value.ndim - condition.ndim
        ))
        return jnp.where(selector, reset_value, update_value)

    return jax.tree.map(choose, fresh, ongoing)


def channel_names(config: Run4ModelConfig) -> tuple[str, ...]:
    """Return the ordered Run4 plane names for manifests and parity tests."""

    if not isinstance(config, Run4ModelConfig):
        raise TypeError("config must be a Run4ModelConfig")
    own = tuple(f"own_army_delta_{index}" for index in range(config.history_size))
    enemy = tuple(
        f"enemy_army_delta_{index}" for index in range(config.history_size)
    )
    return tuple(legacy_features.CHANNELS) + COORDINATE_CHANNELS + own + enemy


def num_input_planes(config: Run4ModelConfig) -> int:
    return len(channel_names(config))


def _pad_history_planes(
    values: jnp.ndarray,
    board_size: int,
) -> jnp.ndarray:
    if values.ndim != 3:
        raise ValueError(f"history planes must have shape (K,H,W), got {values.shape}")
    _, height, width = values.shape
    if height > board_size or width > board_size:
        raise ValueError("history planes do not fit the configured board canvas")
    return jnp.pad(
        values,
        ((0, 0), (0, board_size - height), (0, board_size - width)),
    )


def _normalize_delta(values: jnp.ndarray) -> jnp.ndarray:
    values = values.astype(jnp.float32)
    return jnp.sign(values) * jnp.log1p(jnp.abs(values)) / _DELTA_LOG_DENOMINATOR


def _coordinate_planes(active: jnp.ndarray) -> jnp.ndarray:
    """Canonical 0..1 canvas coordinates, zeroed outside the active board."""

    if active.ndim != 2 or active.shape[0] != active.shape[1]:
        raise ValueError("Run4 actor coordinates require a square canvas")
    coordinates = jnp.linspace(
        0.0,
        1.0,
        active.shape[0],
        dtype=jnp.float32,
    )
    row = jnp.broadcast_to(coordinates[:, None], active.shape)
    column = jnp.broadcast_to(coordinates[None, :], active.shape)
    return jnp.stack((row, column)) * active[None, :, :]


def actor_inputs(
    frame: WireFrame,
    memory: MemoryState,
    history: Run4HistoryState,
    seat,
    grid_dims=None,
    config: Run4ModelConfig | None = None,
) -> Run4ActorInputs:
    """Construct Run4 inputs while reusing the exact legacy masks/features."""

    config = Run4ModelConfig() if config is None else config
    if not isinstance(config, Run4ModelConfig):
        raise TypeError("config must be a Run4ModelConfig or None")
    if config.board_size != legacy_features.ACTOR_BOARD_SIZE:
        raise ValueError(
            "Run4 actor inputs currently require the legacy 21x21 canvas"
        )
    _, _, _, history_size, temporal_window = _validate_state_for_frame(
        history, frame
    )
    if history_size != config.history_size:
        raise ValueError("history spatial window does not match model config")
    if temporal_window != config.temporal_window:
        raise ValueError("history temporal window does not match model config")

    base = legacy_features.actor_inputs(frame, memory, seat, grid_dims)
    coordinate_planes = _coordinate_planes(base.active)
    own_deltas = _pad_history_planes(
        _normalize_delta(history.own_army_deltas), config.board_size
    )
    enemy_deltas = _pad_history_planes(
        _normalize_delta(history.enemy_army_deltas), config.board_size
    )
    delta_planes = jnp.concatenate((own_deltas, enemy_deltas), axis=0)
    delta_planes = delta_planes * base.active[None, :, :]
    planes = jnp.concatenate(
        (base.planes, coordinate_planes, delta_planes), axis=0
    ).astype(jnp.float32)

    valid = history.temporal_valid.astype(jnp.bool_)
    cells = jnp.maximum(base.active.sum().astype(jnp.float32), 1.0)
    opponent_army = jnp.log1p(history.opponent_army.astype(jnp.float32)) / (
        _ARMY_LOG_DENOMINATOR
    )
    opponent_land = history.opponent_land.astype(jnp.float32) / cells
    temporal = jnp.stack((opponent_army, opponent_land), axis=0)
    temporal = jnp.where(valid[None, :], temporal, 0.0).astype(jnp.float32)
    return Run4ActorInputs(
        planes=planes,
        scalars=base.scalars,
        temporal=temporal,
        temporal_valid=valid,
        move_mask8=base.move_mask8,
        build_mask=base.build_mask,
        active=base.active,
    )


def transform_history(
    state: Run4HistoryState,
    transform: int,
) -> Run4HistoryState:
    """Apply one static D4 transform to spatial history only."""

    return state._replace(
        last_own_army=symmetry.transform_plane(state.last_own_army, transform),
        last_enemy_army=symmetry.transform_plane(
            state.last_enemy_army, transform
        ),
        own_army_deltas=symmetry.transform_plane(
            state.own_army_deltas, transform
        ),
        enemy_army_deltas=symmetry.transform_plane(
            state.enemy_army_deltas, transform
        ),
    )


def transform_history_dynamic(
    state: Run4HistoryState,
    transform,
) -> Run4HistoryState:
    """Apply a traced D4 transform to spatial history only."""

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
    inputs: Run4ActorInputs,
    transform: int,
) -> Run4ActorInputs:
    """Apply D4 to spatial inputs/masks and leave temporal data unchanged."""

    if not isinstance(inputs, Run4ActorInputs):
        raise TypeError("inputs must be Run4ActorInputs")
    transformed_active = symmetry.transform_plane(inputs.active, transform)
    legacy_count = len(legacy_features.CHANNELS)
    transformed_planes = jnp.concatenate(
        (
            symmetry.transform_plane(inputs.planes[:legacy_count], transform),
            _coordinate_planes(transformed_active),
            symmetry.transform_plane(
                inputs.planes[legacy_count + len(COORDINATE_CHANNELS) :],
                transform,
            ),
        ),
        axis=0,
    )
    return inputs._replace(
        planes=transformed_planes,
        move_mask8=symmetry.transform_move_channels(
            inputs.move_mask8, transform
        ),
        build_mask=symmetry.transform_plane(inputs.build_mask, transform),
        active=transformed_active,
    )


def transform_actor_inputs_dynamic(
    inputs: Run4ActorInputs,
    transform,
) -> Run4ActorInputs:
    """Traced-selector version of :func:`transform_actor_inputs`."""

    if not isinstance(inputs, Run4ActorInputs):
        raise TypeError("inputs must be Run4ActorInputs")
    transformed_active = symmetry.transform_plane_dynamic(
        inputs.active, transform
    )
    legacy_count = len(legacy_features.CHANNELS)
    transformed_planes = jnp.concatenate(
        (
            symmetry.transform_plane_dynamic(
                inputs.planes[:legacy_count], transform
            ),
            _coordinate_planes(transformed_active),
            symmetry.transform_plane_dynamic(
                inputs.planes[legacy_count + len(COORDINATE_CHANNELS) :],
                transform,
            ),
        ),
        axis=0,
    )
    return inputs._replace(
        planes=transformed_planes,
        move_mask8=symmetry.transform_move_channels_dynamic(
            inputs.move_mask8, transform
        ),
        build_mask=symmetry.transform_plane_dynamic(
            inputs.build_mask, transform
        ),
        active=transformed_active,
    )


# Concise public aliases used by collector/checkpoint registries.
HistoryState = Run4HistoryState
Run4Inputs = Run4ActorInputs
