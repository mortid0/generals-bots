"""Frozen feature/scalar ABI and exact legality masks — wire-level only.

Everything here is a pure function of (WireFrame, MemoryState, seat, active
rectangle), so the C++ agent reproduces it exactly. Engine state never leaks
in; the engine appears only in tests, as the oracle the wire-level build
cost and legality masks must agree with.

Notes pinned by the locked design:
  * Move legality uses the COMPLETE mountain map (memory.initial_mountains),
    which is strictly stronger than visible-mountain masking and equals the
    engine's passability truth (tests/test_features.py proves it).
  * Build legality is exact: own cell, plain, army >= dynamic cost. Own
    cells are always visible, so no memory is involved.
  * The actor always receives a 21x21 tensor. Training frames already have
    that physical shape; exact deployment frames are padded on the bottom and
    right by :func:`actor_inputs`. `active` is the only source of real-board
    extent, and every other plane and conditional action mask is zero/false
    outside it.
  * Distance planes use 42 rounds of plus-kernel min-relaxation and the fixed
    denominator 42 (twice the actor side), regardless of the real rectangle or
    whether an exact wire frame was padded first. Unreachable and clipped
    distances are 1.0 on active cells.
  * Visible enemy threat proximity uses an eight-hop window derived from the
    own-general distance field, so nearby danger is high-valued and separated
    from the zero used away from a threat source.
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp

from training.memory import NEVER_SEEN, MemoryState
from training.wire import (
    OWNER_ME,
    OWNER_NEUTRAL,
    OWNER_OPP,
    TYPE_CASTLE,
    TYPE_FOG,
    TYPE_GENERAL,
    TYPE_MOUNTAIN,
    TYPE_PLAIN,
    TYPE_STRUCTURE_IN_FOG,
    WireFrame,
)

# Stage 2 actor ABI. These versions are independent because changing a feature
# channel does not necessarily change scalar interpretation (and vice versa).
CHANNEL_ABI_VERSION = 1
SCALAR_ABI_VERSION = 1
ACTOR_BOARD_SIZE = 21
DISTANCE_HORIZON = 2 * ACTOR_BOARD_SIZE  # fixed for every real HxW rectangle
THREAT_PROXIMITY_HORIZON = 8
LAND_PRODUCTION_PERIOD = 50

# These competition-rule values are part of the scalar ABI. Tests compare the
# live engine preset so a rules change fails loudly instead of mutating actors.
TOTAL_TURNS = 1200
DEATHTOUCH_TURN = 800

# Build pricing, mirroring generals.modifiers.build_castles exactly.
BASE_COST = 35
PROXIMITY_PENALTY = 14
PROXIMITY_DECAY = 2
_RADIUS = (PROXIMITY_PENALTY - 1) // PROXIMITY_DECAY

# Direction order everywhere: 0=up 1=down 2=left 3=right (engine codes).
_DIRS = ((-1, 0), (1, 0), (0, -1), (0, 1))

_ARMY_LOG_SCALE = jnp.log(500.0)  # log1p(army) reaches ~1.25 at 500


class ActorInputs(NamedTuple):
    """One frozen, single-player actor input on the 21x21 deployment canvas."""

    planes: jnp.ndarray       # (C, 21, 21) float32
    scalars: jnp.ndarray      # (S,) float32
    move_mask8: jnp.ndarray   # (8, 21, 21) bool
    build_mask: jnp.ndarray   # (21, 21) bool
    active: jnp.ndarray       # (21, 21) bool


def _active_for(frame: WireFrame, active: jnp.ndarray) -> jnp.ndarray:
    active = jnp.asarray(active, dtype=bool)
    if active.shape != frame.type_grid.shape:
        raise ValueError(
            "active must match the wire grid shape: "
            f"got {active.shape} and {frame.type_grid.shape}"
        )
    return active


def _shift(x: jnp.ndarray, dr: int, dc: int, fill):
    """x shifted so out[r, c] = x[r - dr, c - dc]; out-of-range = fill."""
    H, W = x.shape
    p = max(abs(dr), abs(dc))
    padded = jnp.pad(x, p, constant_values=fill)
    return jax.lax.dynamic_slice(padded, (p - dr, p - dc), (H, W))


def build_cost_grid(frame: WireFrame, active: jnp.ndarray) -> jnp.ndarray:
    """(H, W) int32 castle price for the frame's owner, from own structures.

    35 + max(0, 14 - 2 * manhattan) per own structure. Own structures are
    always visible, so this equals the engine's price exactly on active cells.
    Inactive structures are ignored and inactive output cells are zero.
    """
    active = _active_for(frame, active)
    own_structures = (
        active
        & (frame.owner_grid == OWNER_ME)
        & ((frame.type_grid == TYPE_CASTLE) | (frame.type_grid == TYPE_GENERAL))
    ).astype(jnp.int32)

    cost = jnp.full(frame.type_grid.shape, BASE_COST, dtype=jnp.int32)
    for di in range(-_RADIUS, _RADIUS + 1):
        for dj in range(-_RADIUS, _RADIUS + 1):
            surcharge = PROXIMITY_PENALTY - PROXIMITY_DECAY * (abs(di) + abs(dj))
            if surcharge <= 0:
                continue
            cost = cost + surcharge * _shift(own_structures, di, dj, 0)
    return jnp.where(active, cost, 0)


def legal_build_mask(frame: WireFrame, active: jnp.ndarray, cost: jnp.ndarray | None = None) -> jnp.ndarray:
    """(H, W) bool — own plain cell holding at least the dynamic cost."""
    active = _active_for(frame, active)
    if cost is None:
        cost = build_cost_grid(frame, active)
    return (
        active
        & (frame.owner_grid == OWNER_ME)
        & (frame.type_grid == TYPE_PLAIN)
        & (frame.army_grid >= cost)
    )


def legal_move_mask(frame: WireFrame, mem: MemoryState, active: jnp.ndarray) -> jnp.ndarray:
    """(H, W, 4) bool — move from (r, c) toward dir d is engine-valid.

    Source: mine with army >= 2. Destination: in bounds and not a mountain —
    and memory's frame-0 mask is the complete mountain layout, so this equals
    true passability, fog included.
    """
    active = _active_for(frame, active)
    source_ok = active & (frame.owner_grid == OWNER_ME) & (frame.army_grid >= 2)
    passable = active & ~mem.initial_mountains
    dirs = []
    for dr, dc in _DIRS:
        # dest_ok[r, c] = passable[r + dr, c + dc], False out of bounds
        dirs.append(source_ok & _shift(passable, -dr, -dc, False))
    return jnp.stack(dirs, axis=-1)


def geodesic_distance(sources: jnp.ndarray, passable: jnp.ndarray) -> jnp.ndarray:
    """(H, W) float32 hop distance to nearest source through passable cells.

    Exactly DISTANCE_HORIZON rounds are used and values are clipped and divided
    by that same fixed constant. Shape never changes the feature's meaning.
    """
    inf = jnp.float32(DISTANCE_HORIZON)
    d0 = jnp.where(sources & passable, 0.0, inf)

    def body(_, d):
        best = d
        for dr, dc in _DIRS:
            best = jnp.minimum(best, _shift(d, dr, dc, inf) + 1.0)
        return jnp.where(passable, jnp.minimum(d, best), inf)

    d = jax.lax.fori_loop(0, DISTANCE_HORIZON, body, d0)
    return jnp.minimum(d, inf) / inf


def _adjacent_any(mask: jnp.ndarray) -> jnp.ndarray:
    """True where any 4-neighbour is in `mask`."""
    out = jnp.zeros_like(mask, dtype=bool)
    for dr, dc in _DIRS:
        out = out | _shift(mask, dr, dc, False)
    return out


# Channel names double as the C++ contract; order is load-bearing.
CHANNELS = (
    "active",
    "visible",
    "fog",
    "structure_in_fog",
    "plain_visible",
    "mountains_known",
    "castles_known",
    "own_general",
    "own_castles",
    "enemy_general_known",
    "owner_me",
    "owner_opp_visible",
    "neutral_visible",
    "army_log",
    "army_lin",
    "last_owner_me",
    "last_owner_opp",
    "last_army_log",
    "staleness",
    "never_seen",
    "build_cost",
    "build_legal",
    "afford_margin",
    "post_build_army_log",
    "dist_own_structures",
    "dist_own_general",
    "dist_enemy_general",
    "visible_enemy_threat_sources",
    "enemy_threat_proximity_to_general",
    "touch_threat_sources",
    "own_touch_sources",
)


def feature_planes(
    frame: WireFrame, mem: MemoryState, active: jnp.ndarray
) -> jnp.ndarray:
    """(len(CHANNELS), H, W) float32 input planes for the actor."""
    active = _active_for(frame, active)
    t, o, a = frame.type_grid, frame.owner_grid, frame.army_grid
    visible = (t != TYPE_FOG) & (t != TYPE_STRUCTURE_IN_FOG)
    passable = active & ~mem.initial_mountains

    cost = build_cost_grid(frame, active)
    build_ok = legal_build_mask(frame, active, cost)

    own_general = (t == TYPE_GENERAL) & (o == OWNER_ME)
    own_castles = (t == TYPE_CASTLE) & (o == OWNER_ME)
    own_structures = own_general | own_castles

    visible_enemy_threat_src = (
        active & visible & (o == OWNER_OPP) & (a >= 2)
    )
    enemy_touch_src = (
        visible_enemy_threat_src & _adjacent_any(own_general)
    )
    my_touch_src = (
        (o == OWNER_ME) & (a >= 2) & _adjacent_any(mem.enemy_general)
    )

    af = a.astype(jnp.float32)
    last_af = mem.last_army.astype(jnp.float32)
    costf = cost.astype(jnp.float32)

    dist_own_structures = geodesic_distance(own_structures, passable)
    dist_own_general = geodesic_distance(own_general, passable)
    dist_enemy_general = geodesic_distance(mem.enemy_general, passable)
    enemy_threat_proximity = jnp.where(
        visible_enemy_threat_src,
        jnp.clip(
            1.0
            - dist_own_general
            * (jnp.float32(DISTANCE_HORIZON) / THREAT_PROXIMITY_HORIZON),
            0.0,
            1.0,
        ),
        0.0,
    )

    planes = [
        active,
        visible,
        t == TYPE_FOG,
        t == TYPE_STRUCTURE_IN_FOG,
        t == TYPE_PLAIN,
        mem.initial_mountains,
        mem.known_castles,
        own_general,
        own_castles,
        mem.enemy_general,
        o == OWNER_ME,
        o == OWNER_OPP,
        visible & (o == OWNER_NEUTRAL),
        jnp.log1p(af) / _ARMY_LOG_SCALE,
        jnp.clip(af / 64.0, 0.0, 4.0),
        mem.ever_seen & (mem.last_owner == OWNER_ME),
        mem.ever_seen & (mem.last_owner == OWNER_OPP),
        jnp.log1p(last_af) / _ARMY_LOG_SCALE,
        jnp.minimum(mem.turns_since_seen, 64).astype(jnp.float32) / 64.0,
        ~mem.ever_seen,
        costf / 64.0,
        build_ok,
        jnp.clip((af - costf) / 64.0, -1.0, 1.0),
        jnp.log1p(jnp.where(build_ok, af - costf, 0.0)) / _ARMY_LOG_SCALE,
        dist_own_structures,
        dist_own_general,
        dist_enemy_general,
        visible_enemy_threat_src,
        enemy_threat_proximity,
        enemy_touch_src,
        my_touch_src,
    ]
    stacked = jnp.stack([p.astype(jnp.float32) for p in planes], axis=0)
    return jnp.where(active[None, :, :], stacked, 0.0)


SCALARS = (
    "turn_frac",
    "turns_left_frac",
    "structure_parity",
    "land_tick_phase",
    "deathtouch_countdown",
    "deathtouch_active",
    "seat",
    "active_frac",
    "my_land_frac",
    "opp_land_frac",
    "my_army_log",
    "opp_army_log",
    "land_diff_frac",
    "army_diff_log",
    "has_legal_build",
    "num_legal_builds_log",
)


def film_scalars(frame: WireFrame, seat, build_ok: jnp.ndarray, active: jnp.ndarray) -> jnp.ndarray:
    """(len(SCALARS),) float32 global conditioning vector."""
    active = _active_for(frame, active)
    if build_ok.shape != active.shape:
        raise ValueError(
            f"build mask must match active shape: got {build_ok.shape} and {active.shape}"
        )
    cells = jnp.maximum(active.sum().astype(jnp.float32), 1.0)
    turn = frame.turn.astype(jnp.float32)
    my_army = frame.my_army.astype(jnp.float32)
    opp_army = frame.opp_army.astype(jnp.float32)
    n_build = (build_ok & active).sum().astype(jnp.float32)

    army_log_hi = jnp.log(2000.0)
    vals = [
        turn / TOTAL_TURNS,
        (TOTAL_TURNS - turn) / TOTAL_TURNS,
        (frame.turn % 2).astype(jnp.float32),
        ((frame.turn + 1) % LAND_PRODUCTION_PERIOD).astype(jnp.float32)
        / LAND_PRODUCTION_PERIOD,
        jnp.clip((turn - DEATHTOUCH_TURN) / 100.0, -1.0, 1.0),
        (frame.turn >= DEATHTOUCH_TURN).astype(jnp.float32),
        jnp.asarray(seat, jnp.float32),
        cells / jnp.float32(ACTOR_BOARD_SIZE * ACTOR_BOARD_SIZE),
        frame.my_land.astype(jnp.float32) / cells,
        frame.opp_land.astype(jnp.float32) / cells,
        jnp.log1p(my_army) / army_log_hi,
        jnp.log1p(opp_army) / army_log_hi,
        (frame.my_land - frame.opp_land).astype(jnp.float32) / cells,
        (jnp.log1p(my_army) - jnp.log1p(opp_army)) / army_log_hi,
        (n_build > 0).astype(jnp.float32),
        jnp.log1p(n_build) / jnp.log(32.0),
    ]
    return jnp.stack(vals)


def _validated_grid_dims(grid_dims) -> jnp.ndarray:
    """Validate static dimension metadata without inspecting traced values."""
    dims = jnp.asarray(grid_dims)
    if dims.shape != (2,):
        raise ValueError(f"grid_dims must have shape (2,), got {dims.shape}")
    if dims.dtype == jnp.bool_ or not jnp.issubdtype(dims.dtype, jnp.integer):
        raise TypeError(f"grid_dims must use an integer dtype, got {dims.dtype}")
    if not isinstance(dims, jax.core.Tracer):
        valid = (dims >= 1) & (dims <= ACTOR_BOARD_SIZE)
        if not bool(jnp.all(valid)):
            raise ValueError(
                "grid_dims values must each be in "
                f"1..{ACTOR_BOARD_SIZE}, got {tuple(int(x) for x in dims)}"
            )
    return dims.astype(jnp.int32)


def active_mask_from_dims(grid_dims) -> jnp.ndarray:
    """Return the 21x21 real-board mask for a handshake/training (H, W)."""
    dims = _validated_grid_dims(grid_dims)
    rows = jnp.arange(ACTOR_BOARD_SIZE, dtype=jnp.int32)[:, None]
    cols = jnp.arange(ACTOR_BOARD_SIZE, dtype=jnp.int32)[None, :]
    return (rows < dims[0]) & (cols < dims[1])


def _actor_pad_width(shape: tuple[int, ...]) -> tuple[tuple[int, int], tuple[int, int]]:
    if len(shape) != 2:
        raise ValueError(f"actor spatial arrays must be rank 2, got shape {shape}")
    H, W = shape
    if H < 1 or W < 1 or H > ACTOR_BOARD_SIZE or W > ACTOR_BOARD_SIZE:
        raise ValueError(
            f"actor grid must fit 1..{ACTOR_BOARD_SIZE} on each side, got {shape}"
        )
    return ((0, ACTOR_BOARD_SIZE - H), (0, ACTOR_BOARD_SIZE - W))


def _pad_grid(grid: jnp.ndarray, fill) -> jnp.ndarray:
    pad_width = _actor_pad_width(grid.shape)
    if pad_width == ((0, 0), (0, 0)):
        return grid
    return jnp.pad(grid, pad_width, constant_values=fill)


def pad_wire_frame(frame: WireFrame) -> WireFrame:
    """Bottom/right-pad one exact deployment frame to the actor canvas."""
    shape = frame.type_grid.shape
    if frame.owner_grid.shape != shape or frame.army_grid.shape != shape:
        raise ValueError("wire type/owner/army grids must have identical shapes")
    if shape == (ACTOR_BOARD_SIZE, ACTOR_BOARD_SIZE):
        return frame
    return frame._replace(
        type_grid=_pad_grid(frame.type_grid, TYPE_MOUNTAIN),
        owner_grid=_pad_grid(frame.owner_grid, OWNER_NEUTRAL),
        army_grid=_pad_grid(frame.army_grid, 0),
    )


def pad_memory_state(mem: MemoryState) -> MemoryState:
    """Bottom/right-pad exact deployment memory; padding stays impassable."""
    shape = mem.initial_mountains.shape
    if any(getattr(mem, name).shape != shape for name in mem._fields):
        raise ValueError("all memory grids must have identical shapes")
    if shape == (ACTOR_BOARD_SIZE, ACTOR_BOARD_SIZE):
        return mem
    return MemoryState(
        initial_mountains=_pad_grid(mem.initial_mountains, True),
        known_castles=_pad_grid(mem.known_castles, False),
        enemy_general=_pad_grid(mem.enemy_general, False),
        last_owner=_pad_grid(mem.last_owner, OWNER_NEUTRAL),
        last_army=_pad_grid(mem.last_army, 0),
        turns_since_seen=_pad_grid(mem.turns_since_seen, NEVER_SEEN),
        ever_seen=_pad_grid(mem.ever_seen, False),
    )


def actor_inputs(
    frame: WireFrame,
    mem: MemoryState,
    seat,
    grid_dims=None,
) -> ActorInputs:
    """Build the frozen 21x21 actor input from training or exact wire grids.

    Exact deployment frames infer H/W when grid_dims is omitted. Training frames
    are already 21x21 and must pass their retained real grid_dims.
    """
    exact_shape = frame.type_grid.shape
    if mem.initial_mountains.shape != exact_shape:
        raise ValueError(
            "wire and memory grids must have identical shapes before actor padding"
        )
    if grid_dims is None:
        grid_dims = exact_shape

    dims = _validated_grid_dims(grid_dims)
    if (
        exact_shape != (ACTOR_BOARD_SIZE, ACTOR_BOARD_SIZE)
        and not isinstance(dims, jax.core.Tracer)
        and not bool(
            jnp.array_equal(dims, jnp.asarray(exact_shape, dtype=jnp.int32))
        )
    ):
        raise ValueError(
            f"exact wire shape {exact_shape} is incompatible with grid_dims "
            f"{tuple(int(x) for x in dims)}"
        )

    frame = pad_wire_frame(frame)
    mem = pad_memory_state(mem)
    active = active_mask_from_dims(dims)
    cost = build_cost_grid(frame, active)
    build_mask = legal_build_mask(frame, active, cost)
    move_mask4 = legal_move_mask(frame, mem, active)

    # The 8-channel order is owned and versioned by the Stage 2 action contract.
    from training.policy import move_mask_to_channels

    move_mask8 = move_mask_to_channels(move_mask4, frame.army_grid)
    planes = feature_planes(frame, mem, active)
    scalars = film_scalars(frame, seat, build_mask, active)
    return ActorInputs(
        planes=planes,
        scalars=scalars,
        move_mask8=move_mask8,
        build_mask=build_mask,
        active=active,
    )
