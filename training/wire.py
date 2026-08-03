"""Wire-level observation frames — the JAX mirror of the stdio protocol.

competition/protocol.py reduces an Observation to three integer grids plus
five scalars before it ever reaches an agent. This module rebuilds exactly
those grids with jnp ops so the training pipeline sees what the deployed bot
sees, nothing more. Oracle-tested against protocol.encode_observation in
tests/test_memory_automaton.py — if the protocol changes, that test fails.

All constants match competition/protocol.py by value.
"""
from typing import NamedTuple

import jax.numpy as jnp

from generals.core.observation import Observation

TYPE_FOG = 0
TYPE_PLAIN = 1
TYPE_MOUNTAIN = 2
TYPE_CASTLE = 3
TYPE_GENERAL = 4
TYPE_STRUCTURE_IN_FOG = 5

OWNER_NEUTRAL = 0
OWNER_ME = 1
OWNER_OPP = 2

# Increment only when the deployed wire representation changes. Stage 6
# checkpoints and Stage 11 exports must carry this value so incompatible
# actors fail closed instead of silently interpreting a different contract.
WIRE_ABI_VERSION = 1


class WireFrame(NamedTuple):
    """One per-turn frame as the wire protocol defines it.

    Grids are (H, W) int32; scalars are int32 ()-shaped. `army_grid` is 0
    wherever the cell is not visible, matching the protocol's fog masking.
    """

    type_grid: jnp.ndarray
    owner_grid: jnp.ndarray
    army_grid: jnp.ndarray
    turn: jnp.ndarray
    my_land: jnp.ndarray
    my_army: jnp.ndarray
    opp_land: jnp.ndarray
    opp_army: jnp.ndarray


def encode_wire(obs: Observation) -> WireFrame:
    """Build the wire frame from a perspective-baked Observation.

    The type grid is written in the same override order as
    protocol.encode_observation: plain, then fog, structures-in-fog,
    mountains, castles, generals — later writes win.
    """
    t = jnp.full(obs.armies.shape, TYPE_PLAIN, dtype=jnp.int32)
    t = jnp.where(obs.fog_cells, TYPE_FOG, t)
    t = jnp.where(obs.structures_in_fog, TYPE_STRUCTURE_IN_FOG, t)
    t = jnp.where(obs.mountains, TYPE_MOUNTAIN, t)
    t = jnp.where(obs.castles, TYPE_CASTLE, t)
    t = jnp.where(obs.generals, TYPE_GENERAL, t)

    o = jnp.full(obs.armies.shape, OWNER_NEUTRAL, dtype=jnp.int32)
    o = jnp.where(obs.owned_cells, OWNER_ME, o)
    o = jnp.where(obs.opponent_cells, OWNER_OPP, o)

    return WireFrame(
        type_grid=t,
        owner_grid=o,
        army_grid=obs.armies.astype(jnp.int32),
        turn=obs.timestep.astype(jnp.int32),
        my_land=obs.owned_land_count.astype(jnp.int32),
        my_army=obs.owned_army_count.astype(jnp.int32),
        opp_land=obs.opponent_land_count.astype(jnp.int32),
        opp_army=obs.opponent_army_count.astype(jnp.int32),
    )
