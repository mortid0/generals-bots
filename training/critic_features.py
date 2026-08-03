"""Privileged full-state features for the training-only critic.

This module is the explicit asymmetric boundary: unlike actor feature code, it
accepts :class:`generals.core.game.GameState`. It canonicalizes physical truth
and both players' post-observation memories into learner-relative channels.
The resulting :class:`training.critic.CriticInputs` can be consumed by the
standalone critic but must never be passed to the actor or exported to C++.

The memory argument is an ``ObservedMemories`` bundle. Its ``MemoryState``
leaves have shape ``(2,H,W)`` in absolute player order, and its two frame
turns must equal the physical state's turn. The learner's memory block is
emitted first and the opponent's second. Each block keeps that observer's
original ``OWNER_ME``/``OWNER_OPP`` meanings; owner codes are not
reinterpreted when the player axis is reordered.
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp

from generals.core.game import GameState
from training.critic import CriticInputs
from training.features import (
    ACTOR_BOARD_SIZE,
    DEATHTOUCH_TURN,
    LAND_PRODUCTION_PERIOD,
    TOTAL_TURNS,
    active_mask_from_dims,
    pad_memory_state,
)
from training.memory import MemoryState
from training.wire import OWNER_ME, OWNER_NEUTRAL, OWNER_OPP, WireFrame


CRITIC_INPUT_ABI_VERSION = 1

_ARMY_LOG_SCALE = jnp.log(500.0)
_TOTAL_ARMY_LOG_SCALE = jnp.log(2000.0)


# Ordered channel names are checkpoint metadata for the training-only critic.
TRUTH_CHANNELS = (
    "active",
    "passable_true",
    "mountains_true",
    "owner_learner_true",
    "owner_opponent_true",
    "owner_neutral_true",
    "general_learner_true",
    "general_opponent_true",
    "castle_learner_true",
    "castle_opponent_true",
    "castle_neutral_true",
    "army_log_true",
    "army_linear_true",
)

MEMORY_CHANNELS = (
    "initial_mountains",
    "known_castles",
    "enemy_general",
    "last_owner_me",
    "last_owner_opp",
    "last_owner_neutral",
    "last_army_log",
    "staleness",
    "never_seen",
)

CHANNELS = TRUTH_CHANNELS + tuple(
    f"learner_memory_{name}" for name in MEMORY_CHANNELS
) + tuple(f"opponent_memory_{name}" for name in MEMORY_CHANNELS)

SCALARS = (
    "turn_frac",
    "turns_left_frac",
    "structure_parity",
    "land_tick_phase",
    "deathtouch_countdown",
    "deathtouch_active",
    "learner_seat",
    "active_frac",
    "learner_land_frac_true",
    "opponent_land_frac_true",
    "learner_army_log_true",
    "opponent_army_log_true",
    "land_diff_frac_true",
    "army_diff_log_true",
    "learner_castle_frac_true",
    "opponent_castle_frac_true",
)

TRUTH_SLICE = slice(0, len(TRUTH_CHANNELS))
LEARNER_MEMORY_SLICE = slice(
    len(TRUTH_CHANNELS), len(TRUTH_CHANNELS) + len(MEMORY_CHANNELS)
)
OPPONENT_MEMORY_SLICE = slice(
    LEARNER_MEMORY_SLICE.stop,
    LEARNER_MEMORY_SLICE.stop + len(MEMORY_CHANNELS),
)

_STATE_DTYPES = {
    "armies": jnp.dtype(jnp.int32),
    "ownership": jnp.dtype(jnp.bool_),
    "ownership_neutral": jnp.dtype(jnp.bool_),
    "generals": jnp.dtype(jnp.bool_),
    "castles": jnp.dtype(jnp.bool_),
    "mountains": jnp.dtype(jnp.bool_),
    "passable": jnp.dtype(jnp.bool_),
    "general_positions": jnp.dtype(jnp.int32),
    "grid_dims": jnp.dtype(jnp.int32),
    "time": jnp.dtype(jnp.int32),
    "winner": jnp.dtype(jnp.int32),
    "pool_idx": jnp.dtype(jnp.int32),
}

_MEMORY_DTYPES = {
    "initial_mountains": jnp.dtype(jnp.bool_),
    "known_castles": jnp.dtype(jnp.bool_),
    "enemy_general": jnp.dtype(jnp.bool_),
    "last_owner": jnp.dtype(jnp.int32),
    "last_army": jnp.dtype(jnp.int32),
    "turns_since_seen": jnp.dtype(jnp.int32),
    "ever_seen": jnp.dtype(jnp.bool_),
}


class ObservedMemories(NamedTuple):
    """Both post-observation memories atomically tagged with their frame turns."""

    memory: MemoryState  # leaves (2,H,W), absolute player order
    observed_turns: jnp.ndarray  # (2,) int32, one turn per player's frame


def stack_observed_memories(
    frame0: WireFrame,
    memory0: MemoryState,
    frame1: WireFrame,
    memory1: MemoryState,
) -> ObservedMemories:
    """Bind two unbatched post-observation memories to their source frames."""
    for player, frame, memory in (
        (0, frame0, memory0),
        (1, frame1, memory1),
    ):
        if not isinstance(frame, WireFrame):
            raise TypeError(
                f"player {player} observation must be a WireFrame"
            )
        if not isinstance(memory, MemoryState):
            raise TypeError(
                f"player {player} observation memory must be a MemoryState"
            )
        if frame.turn.shape != () or frame.turn.dtype != jnp.int32:
            raise TypeError(
                f"player {player} frame turn must be scalar int32"
            )
        if frame.type_grid.ndim != 2:
            raise ValueError(
                f"player {player} frame grids must be two-dimensional"
            )
        for name in memory._fields:
            if getattr(memory, name).shape != frame.type_grid.shape:
                raise ValueError(
                    f"player {player} memory {name} must match frame shape "
                    f"{frame.type_grid.shape}, got {getattr(memory, name).shape}"
                )
    if frame0.type_grid.shape != frame1.type_grid.shape:
        raise ValueError(
            "both player observation frames must have the same shape"
        )
    return ObservedMemories(
        memory=jax.tree.map(
            lambda left, right: jnp.stack([left, right]),
            memory0,
            memory1,
        ),
        observed_turns=jnp.stack([frame0.turn, frame1.turn]),
    )


def _validate_state_and_memories(state, memories):
    if not isinstance(state, GameState):
        raise TypeError("critic_inputs requires a generals.core.game.GameState")
    if not isinstance(memories, ObservedMemories):
        raise TypeError("critic_inputs requires ObservedMemories")
    if memories.observed_turns.shape != (2,):
        raise ValueError(
            "observed memory turns must have shape (2,), got "
            f"{memories.observed_turns.shape}"
        )
    if memories.observed_turns.dtype != jnp.int32:
        raise TypeError(
            "observed memory turns must have dtype int32, got "
            f"{memories.observed_turns.dtype}"
        )

    shape = state.armies.shape
    if len(shape) != 2:
        raise ValueError(f"state armies must have shape (H,W), got {shape}")
    height, width = shape
    if (
        height < 1
        or width < 1
        or height > ACTOR_BOARD_SIZE
        or width > ACTOR_BOARD_SIZE
    ):
        raise ValueError(
            f"critic state must fit 1..{ACTOR_BOARD_SIZE} on each side, got {shape}"
        )

    state_shapes = {
        "armies": shape,
        "ownership": (2, *shape),
        "ownership_neutral": shape,
        "generals": shape,
        "castles": shape,
        "mountains": shape,
        "passable": shape,
        "general_positions": (2, 2),
        "grid_dims": (2,),
        "time": (),
        "winner": (),
        "pool_idx": (),
    }
    for name, expected_shape in state_shapes.items():
        value = getattr(state, name)
        if value.shape != expected_shape:
            raise ValueError(
                f"state {name} must have shape {expected_shape}, got {value.shape}"
            )
        expected_dtype = _STATE_DTYPES[name]
        if value.dtype != expected_dtype:
            raise TypeError(
                f"state {name} must have dtype {expected_dtype}, got {value.dtype}"
            )

    expected_memory_shape = (2, *shape)
    for name in memories.memory._fields:
        value = getattr(memories.memory, name)
        if value.shape != expected_memory_shape:
            raise ValueError(
                "stacked memory leaves must have shape "
                f"{expected_memory_shape}; {name} has {value.shape}"
            )
        expected_dtype = _MEMORY_DTYPES[name]
        if value.dtype != expected_dtype:
            raise TypeError(
                f"stacked memory {name} must have dtype {expected_dtype}, "
                f"got {value.dtype}"
            )


def _validated_seat(learner_seat):
    seat = jnp.asarray(learner_seat)
    if seat.shape != ():
        raise ValueError(f"learner_seat must be scalar, got shape {seat.shape}")
    if seat.dtype == jnp.bool_ or not jnp.issubdtype(seat.dtype, jnp.integer):
        raise TypeError(f"learner_seat must use an integer dtype, got {seat.dtype}")
    if not isinstance(seat, jax.core.Tracer) and int(seat) not in (0, 1):
        raise ValueError(f"learner_seat must be 0 or 1, got {int(seat)}")
    return seat.astype(jnp.int32)


def _pad_grid(grid, fill):
    height, width = grid.shape
    if (height, width) == (ACTOR_BOARD_SIZE, ACTOR_BOARD_SIZE):
        return grid
    return jnp.pad(
        grid,
        ((0, ACTOR_BOARD_SIZE - height), (0, ACTOR_BOARD_SIZE - width)),
        constant_values=fill,
    )


def _identity_general_plane(position, shape):
    rows = jnp.arange(shape[0], dtype=jnp.int32)[:, None]
    cols = jnp.arange(shape[1], dtype=jnp.int32)[None, :]
    valid = (
        (position[0] >= 0)
        & (position[0] < shape[0])
        & (position[1] >= 0)
        & (position[1] < shape[1])
    )
    return valid & (rows == position[0]) & (cols == position[1])


def memory_planes(memory: MemoryState):
    """Project one Stage 1 memory into the critic's ordered nine planes."""
    ever_seen = memory.ever_seen
    last_army = jnp.where(
        ever_seen, jnp.maximum(memory.last_army, 0), 0
    ).astype(jnp.float32)
    planes = (
        memory.initial_mountains,
        memory.known_castles,
        memory.enemy_general,
        ever_seen & (memory.last_owner == OWNER_ME),
        ever_seen & (memory.last_owner == OWNER_OPP),
        ever_seen & (memory.last_owner == OWNER_NEUTRAL),
        jnp.log1p(last_army) / _ARMY_LOG_SCALE,
        jnp.minimum(memory.turns_since_seen, 64).astype(jnp.float32) / 64.0,
        ~ever_seen,
    )
    return tuple(plane.astype(jnp.float32) for plane in planes)


def critic_inputs(
    state: GameState,
    memories: ObservedMemories,
    learner_seat,
) -> CriticInputs:
    """Construct the fixed 21x21 privileged critic input.

    ``state`` and ``memories`` must describe the same pre-action instant.
    The bundle carries the two source-frame turns, and both must equal
    ``state.time``.
    Competition pool states may already be 21x21-padded; exact smaller states
    are bottom/right padded here. Only ``grid_dims`` defines active cells.

    Concrete seats outside ``{0,1}`` raise. Under ``jit``, where Python cannot
    inspect traced values, an invalid seat or stale memory bundle gathers
    safely and poisons every float input with NaN so training fails loudly.
    """
    _validate_state_and_memories(state, memories)
    memory_state = memories.memory
    memories_are_aligned = jnp.all(memories.observed_turns == state.time)
    if (
        not isinstance(memories.observed_turns, jax.core.Tracer)
        and not isinstance(state.time, jax.core.Tracer)
        and not bool(memories_are_aligned)
    ):
        raise ValueError(
            "observed memory turns must both equal state time "
            f"{int(state.time)}; got "
            f"{tuple(int(turn) for turn in memories.observed_turns)}"
        )
    requested_seat = _validated_seat(learner_seat)
    seat_is_valid = (requested_seat == 0) | (requested_seat == 1)
    learner_seat = jnp.clip(requested_seat, 0, 1)
    opponent_seat = 1 - learner_seat
    physical_shape = state.armies.shape

    # Exact deployment states are not pre-padded, so their retained dimensions
    # must agree with their physical grids. Traced and 21x21 pool states use
    # grid_dims as a precondition and stay synchronization-free.
    if (
        physical_shape != (ACTOR_BOARD_SIZE, ACTOR_BOARD_SIZE)
        and not isinstance(state.grid_dims, jax.core.Tracer)
        and not bool(
            jnp.array_equal(
                state.grid_dims,
                jnp.asarray(physical_shape, dtype=jnp.int32),
            )
        )
    ):
        raise ValueError(
            f"exact state shape {physical_shape} is incompatible with grid_dims "
            f"{tuple(int(x) for x in state.grid_dims)}"
        )

    active = active_mask_from_dims(state.grid_dims)
    own = _pad_grid(state.ownership[learner_seat], False) & active
    opponent = _pad_grid(state.ownership[opponent_seat], False) & active
    neutral = _pad_grid(state.ownership_neutral, False) & active
    passable = _pad_grid(state.passable, False) & active
    mountains = _pad_grid(state.mountains, False) & active
    castles = _pad_grid(state.castles, False) & active
    armies = jnp.where(
        active, _pad_grid(state.armies, 0).astype(jnp.float32), 0.0
    )

    own_general = _pad_grid(
        _identity_general_plane(
            state.general_positions[learner_seat], physical_shape
        ),
        False,
    )
    opponent_general = _pad_grid(
        _identity_general_plane(
            state.general_positions[opponent_seat], physical_shape
        ),
        False,
    )

    learner_memory = jax.tree.map(
        lambda leaf: leaf[learner_seat], memory_state
    )
    opponent_memory = jax.tree.map(
        lambda leaf: leaf[opponent_seat], memory_state
    )
    learner_memory = pad_memory_state(learner_memory)
    opponent_memory = pad_memory_state(opponent_memory)

    truth_planes = (
        active,
        passable,
        mountains,
        own,
        opponent,
        neutral,
        own_general,
        opponent_general,
        castles & own,
        castles & opponent,
        castles & neutral,
        jnp.log1p(jnp.maximum(armies, 0.0)) / _ARMY_LOG_SCALE,
        jnp.clip(armies / 64.0, 0.0, 4.0),
    )
    planes = jnp.stack(
        [
            *(plane.astype(jnp.float32) for plane in truth_planes),
            *memory_planes(learner_memory),
            *memory_planes(opponent_memory),
        ]
    )
    planes = jnp.where(active[None, :, :], planes, 0.0)

    cells = jnp.maximum(active.sum().astype(jnp.float32), 1.0)
    turn = state.time.astype(jnp.float32)
    own_land = own.sum().astype(jnp.float32)
    opponent_land = opponent.sum().astype(jnp.float32)
    own_army = jnp.sum(armies * own.astype(jnp.float32))
    opponent_army = jnp.sum(armies * opponent.astype(jnp.float32))
    own_castles = (castles & own).sum().astype(jnp.float32)
    opponent_castles = (castles & opponent).sum().astype(jnp.float32)

    scalars = jnp.stack(
        [
            turn / TOTAL_TURNS,
            (TOTAL_TURNS - turn) / TOTAL_TURNS,
            (state.time % 2).astype(jnp.float32),
            ((state.time + 1) % LAND_PRODUCTION_PERIOD).astype(jnp.float32)
            / LAND_PRODUCTION_PERIOD,
            jnp.clip((turn - DEATHTOUCH_TURN) / 100.0, -1.0, 1.0),
            (state.time >= DEATHTOUCH_TURN).astype(jnp.float32),
            learner_seat.astype(jnp.float32),
            cells / jnp.float32(ACTOR_BOARD_SIZE * ACTOR_BOARD_SIZE),
            own_land / cells,
            opponent_land / cells,
            jnp.log1p(own_army) / _TOTAL_ARMY_LOG_SCALE,
            jnp.log1p(opponent_army) / _TOTAL_ARMY_LOG_SCALE,
            (own_land - opponent_land) / cells,
            (jnp.log1p(own_army) - jnp.log1p(opponent_army))
            / _TOTAL_ARMY_LOG_SCALE,
            own_castles / cells,
            opponent_castles / cells,
        ]
    ).astype(jnp.float32)

    # Invalid dynamic metadata cannot be raised from ordinary jitted code.
    # Keep gathers in bounds, then make either contract violation unmistakable.
    metadata_is_valid = seat_is_valid & memories_are_aligned
    planes = jnp.where(metadata_is_valid, planes, jnp.nan)
    scalars = jnp.where(metadata_is_valid, scalars, jnp.nan)
    return CriticInputs(planes=planes, scalars=scalars, active=active)
