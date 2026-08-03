"""Feature planes, FiLM scalars, and exact legality masks — wire-level only.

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
  * `active` marks the true board rectangle. Training boards from the pool
    and deployment frames are both mountain-padded to the same square, and
    padding is indistinguishable from map mountains by design; the caller
    supplies the rectangle (collector: per-pool-entry dims; C++: handshake).
  * Distance planes are geodesic through known-passable cells, computed by
    H+W rounds of plus-kernel min-relaxation, clipped and normalised by H+W.
    Unreachable / unknown-source cells sit at 1.0.
"""
import jax
import jax.numpy as jnp

from generals.core.env import _MODE_PRESETS

from training.memory import MemoryState
from training.wire import (
    OWNER_ME,
    OWNER_NEUTRAL,
    OWNER_OPP,
    TYPE_CASTLE,
    TYPE_FOG,
    TYPE_GENERAL,
    TYPE_PLAIN,
    TYPE_STRUCTURE_IN_FOG,
    WireFrame,
)

# Ruleset constants, read from the competition preset so they cannot drift.
TOTAL_TURNS = _MODE_PRESETS["competition"]["truncation"]          # 1200
DEATHTOUCH_TURN = _MODE_PRESETS["competition"]["deathtouch_turn"]  # 800

# Build pricing, mirroring generals.modifiers.build_castles exactly.
BASE_COST = 35
PROXIMITY_PENALTY = 14
PROXIMITY_DECAY = 2
_RADIUS = (PROXIMITY_PENALTY - 1) // PROXIMITY_DECAY

# Direction order everywhere: 0=up 1=down 2=left 3=right (engine codes).
_DIRS = ((-1, 0), (1, 0), (0, -1), (0, 1))

_ARMY_LOG_SCALE = jnp.log(500.0)  # log1p(army) reaches ~1.25 at 500


def _shift(x: jnp.ndarray, dr: int, dc: int, fill):
    """x shifted so out[r, c] = x[r - dr, c - dc]; out-of-range = fill."""
    H, W = x.shape
    p = max(abs(dr), abs(dc))
    padded = jnp.pad(x, p, constant_values=fill)
    return jax.lax.dynamic_slice(padded, (p - dr, p - dc), (H, W))


def build_cost_grid(frame: WireFrame) -> jnp.ndarray:
    """(H, W) int32 castle price for the frame's owner, from own structures.

    35 + max(0, 14 - 2 * manhattan) per own structure. Own structures are
    always visible, so this equals the engine's price exactly.
    """
    own_structures = (
        (frame.owner_grid == OWNER_ME)
        & ((frame.type_grid == TYPE_CASTLE) | (frame.type_grid == TYPE_GENERAL))
    ).astype(jnp.int32)

    cost = jnp.full(frame.type_grid.shape, BASE_COST, dtype=jnp.int32)
    for di in range(-_RADIUS, _RADIUS + 1):
        for dj in range(-_RADIUS, _RADIUS + 1):
            surcharge = PROXIMITY_PENALTY - PROXIMITY_DECAY * (abs(di) + abs(dj))
            if surcharge <= 0:
                continue
            cost = cost + surcharge * _shift(own_structures, di, dj, 0)
    return cost


def legal_build_mask(frame: WireFrame, cost: jnp.ndarray | None = None) -> jnp.ndarray:
    """(H, W) bool — own plain cell holding at least the dynamic cost."""
    if cost is None:
        cost = build_cost_grid(frame)
    return (
        (frame.owner_grid == OWNER_ME)
        & (frame.type_grid == TYPE_PLAIN)
        & (frame.army_grid >= cost)
    )


def legal_move_mask(frame: WireFrame, mem: MemoryState) -> jnp.ndarray:
    """(H, W, 4) bool — move from (r, c) toward dir d is engine-valid.

    Source: mine with army >= 2. Destination: in bounds and not a mountain —
    and memory's frame-0 mask is the complete mountain layout, so this equals
    true passability, fog included.
    """
    source_ok = (frame.owner_grid == OWNER_ME) & (frame.army_grid >= 2)
    passable = ~mem.initial_mountains
    dirs = []
    for dr, dc in _DIRS:
        # dest_ok[r, c] = passable[r + dr, c + dc], False out of bounds
        dirs.append(source_ok & _shift(passable, -dr, -dc, False))
    return jnp.stack(dirs, axis=-1)


def geodesic_distance(sources: jnp.ndarray, passable: jnp.ndarray) -> jnp.ndarray:
    """(H, W) float32 hop distance to nearest source through passable cells.

    H+W rounds of 4-neighbour min-relaxation, clipped to H+W; result is
    normalised to [0, 1] with unreachable (and no-source) cells at 1.0.
    """
    H, W = sources.shape
    horizon = H + W
    inf = jnp.float32(horizon)
    d0 = jnp.where(sources & passable, 0.0, inf)

    def body(_, d):
        best = d
        for dr, dc in _DIRS:
            best = jnp.minimum(best, _shift(d, dr, dc, inf) + 1.0)
        return jnp.where(passable, jnp.minimum(d, best), inf)

    d = jax.lax.fori_loop(0, horizon, body, d0)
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
    "touch_threat_sources",
    "own_touch_sources",
)


def feature_planes(
    frame: WireFrame, mem: MemoryState, active: jnp.ndarray
) -> jnp.ndarray:
    """(len(CHANNELS), H, W) float32 input planes for the actor."""
    t, o, a = frame.type_grid, frame.owner_grid, frame.army_grid
    visible = (t != TYPE_FOG) & (t != TYPE_STRUCTURE_IN_FOG)
    passable = ~mem.initial_mountains

    cost = build_cost_grid(frame)
    build_ok = legal_build_mask(frame, cost)

    own_general = (t == TYPE_GENERAL) & (o == OWNER_ME)
    own_castles = (t == TYPE_CASTLE) & (o == OWNER_ME)
    own_structures = own_general | own_castles

    enemy_touch_src = (
        (o == OWNER_OPP) & (a >= 2) & _adjacent_any(own_general)
    )
    my_touch_src = (
        (o == OWNER_ME) & (a >= 2) & _adjacent_any(mem.enemy_general)
    )

    af = a.astype(jnp.float32)
    last_af = mem.last_army.astype(jnp.float32)
    costf = cost.astype(jnp.float32)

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
        geodesic_distance(own_structures, passable),
        geodesic_distance(own_general, passable),
        geodesic_distance(mem.enemy_general, passable),
        enemy_touch_src,
        my_touch_src,
    ]
    return jnp.stack([p.astype(jnp.float32) for p in planes], axis=0)


SCALARS = (
    "turn_frac",
    "turns_left_frac",
    "structure_parity",
    "deathtouch_countdown",
    "deathtouch_active",
    "seat",
    "my_land_frac",
    "opp_land_frac",
    "my_army_log",
    "opp_army_log",
    "land_diff_frac",
    "army_diff_log",
    "has_legal_build",
    "num_legal_builds_log",
)


def film_scalars(frame: WireFrame, seat, build_ok: jnp.ndarray) -> jnp.ndarray:
    """(len(SCALARS),) float32 global conditioning vector."""
    H, W = frame.type_grid.shape
    cells = jnp.float32(H * W)
    turn = frame.turn.astype(jnp.float32)
    my_army = frame.my_army.astype(jnp.float32)
    opp_army = frame.opp_army.astype(jnp.float32)
    n_build = build_ok.sum().astype(jnp.float32)

    army_log_hi = jnp.log(2000.0)
    vals = [
        turn / TOTAL_TURNS,
        (TOTAL_TURNS - turn) / TOTAL_TURNS,
        (frame.turn % 2).astype(jnp.float32),
        jnp.clip((turn - DEATHTOUCH_TURN) / 100.0, -1.0, 1.0),
        (frame.turn >= DEATHTOUCH_TURN).astype(jnp.float32),
        jnp.asarray(seat, jnp.float32),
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
