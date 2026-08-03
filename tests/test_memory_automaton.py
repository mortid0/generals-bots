"""Golden tests for the wire encoding and the observation-memory automaton.

These are the JAX/C++ parity contract (training/memory.py docstring). The
C++ agent must reproduce every behaviour pinned here, replaying the same
frames; the recorded-frame goldens for the C++ side will be generated from
these scenarios.

Covers: wire parity against competition/protocol.py (oracle), frame-0
mountain derivation (incl. fogged-general exclusion), plain→built-castle
under fog, castle capture, last-seen aging, auto-reset re-init,
continuation snapshot/resume, and D4 equivariance of the whole automaton.
"""
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import jax.random as jrandom
import numpy as np

from generals.agents import RandomAgent
from generals.core import game

from training import memory as M
from training import wire as W
from training.symmetry import NUM_SYMS, transform_spatial_tree

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "competition"))
import protocol  # noqa: E402  (competition/ is not a package)


# ---------------------------------------------------------------- helpers

def board(size=8, mountains=(), time=0):
    """P0 general at (0,0), P1 general at (size-1,size-1)."""
    grid = jnp.zeros((size, size), dtype=jnp.int32)
    grid = grid.at[0, 0].set(1).at[size - 1, size - 1].set(2)
    for i, j in mountains:
        grid = grid.at[i, j].set(-2)
    return game.create_initial_state(grid)._replace(time=jnp.int32(time))


def give(state, player, ij, army):
    """Hand cell ij to `player` with `army` on it."""
    i, j = ij
    return state._replace(
        armies=state.armies.at[i, j].set(army),
        ownership=state.ownership.at[player, i, j].set(True),
        ownership_neutral=state.ownership_neutral.at[i, j].set(False),
    )


def take_away(state, player, ij):
    """Return cell ij to neutral."""
    i, j = ij
    return state._replace(
        armies=state.armies.at[i, j].set(0),
        ownership=state.ownership.at[player, i, j].set(False),
        ownership_neutral=state.ownership_neutral.at[i, j].set(True),
    )


def frame(state, player):
    return W.encode_wire(game.get_observation(state, player))


def rollout_frames(size=8, steps=24, seed=0):
    """Random-agent rollout; returns per-step (frame_p0, frame_p1) plus dims."""
    agent = RandomAgent()
    state = board(size)
    key = jrandom.PRNGKey(seed)
    frames = []
    for _ in range(steps):
        obs0 = game.get_observation(state, 0)
        obs1 = game.get_observation(state, 1)
        frames.append((W.encode_wire(obs0), W.encode_wire(obs1)))
        key, k0, k1 = jrandom.split(key, 3)
        actions = jnp.stack([agent.act(obs0, k0), agent.act(obs1, k1)])
        state, _ = game.step(state, actions)
    return frames


def trees_equal(a, b) -> bool:
    return all(
        bool(jnp.array_equal(x, y))
        for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b))
    )


# ------------------------------------------------------------ wire parity

def parse_protocol_frame(text: str, H: int, W_: int):
    """Parse protocol.encode_observation output back into scalar row + grids."""
    lines = text.strip("\n").split("\n")
    scalars = np.array([int(x) for x in lines[0].split()])
    grids = np.array(
        [[int(x) for x in line.split()] for line in lines[1:]]
    ).reshape(3, H, W_)
    return scalars, grids


def test_wire_matches_protocol_oracle():
    agent = RandomAgent()
    state = board(8)
    key = jrandom.PRNGKey(2)
    for _ in range(16):
        for player in (0, 1):
            obs = game.get_observation(state, player)
            scalars, grids = parse_protocol_frame(
                protocol.encode_observation(obs), 8, 8
            )
            wf = W.encode_wire(obs)
            ours = np.stack(
                [np.asarray(wf.type_grid), np.asarray(wf.owner_grid), np.asarray(wf.army_grid)]
            )
            assert np.array_equal(grids, ours)
            assert np.array_equal(
                scalars,
                np.array([int(wf.turn), int(wf.my_land), int(wf.my_army),
                          int(wf.opp_land), int(wf.opp_army)]),
            )
        obs0 = game.get_observation(state, 0)
        obs1 = game.get_observation(state, 1)
        key, k0, k1 = jrandom.split(key, 3)
        actions = jnp.stack([agent.act(obs0, k0), agent.act(obs1, k1)])
        state, _ = game.step(state, actions)


# -------------------------------------------------------- frame-0 mountains

def test_frame0_mountains_complete_and_general_excluded():
    mountains = [(2, 2), (2, 3), (5, 5), (6, 1), (0, 7)]
    state = board(10, mountains=[(m[0], m[1]) for m in mountains])
    f0 = frame(state, 0)

    mem = M.init_from_frame(f0)
    # The frame-0 rule recovers the COMPLETE mountain layout...
    assert bool(jnp.array_equal(mem.initial_mountains, state.mountains))
    # ...and cannot swallow the fogged enemy general: it renders as plain FOG.
    assert int(f0.type_grid[9, 9]) == W.TYPE_FOG
    assert not bool(mem.initial_mountains[9, 9])
    assert not bool(mem.enemy_general.any())
    assert not bool(mem.known_castles.any())
    # Own general observed: visible, owned, army recorded.
    assert int(mem.last_owner[0, 0]) == W.OWNER_ME
    assert int(mem.turns_since_seen[0, 0]) == 0
    assert bool(mem.ever_seen[0, 0])


# ------------------------------------- castles: birth under fog, capture

def test_plain_becomes_built_castle_under_fog_then_captured():
    X = (0, 4)
    S1 = give(board(8, mountains=[(5, 5)]), 0, (0, 3), 5)  # X visible plain
    f1 = frame(S1, 0)
    mem = M.init_from_frame(f1)
    assert int(f1.type_grid[X]) == W.TYPE_PLAIN
    assert not bool(mem.known_castles.any())
    assert int(mem.turns_since_seen[X]) == 0

    # P0 loses (0,3); P1 builds a castle on X. X falls into fog for P0.
    S2 = take_away(S1, 0, (0, 3))
    S2 = give(S2, 1, X, 3)
    S2 = S2._replace(castles=S2.castles.at[X].set(True))
    f2 = frame(S2, 0)
    assert int(f2.type_grid[X]) == W.TYPE_STRUCTURE_IN_FOG

    mem = M.update(mem, f2)
    # Silhouette on a non-frame-0-mountain cell => built castle, even though
    # this cell was remembered as plain.
    assert bool(mem.known_castles[X])
    assert not bool(mem.initial_mountains[X])
    # The frame-0 mountain silhouette stays a mountain, not a castle.
    assert bool(mem.initial_mountains[5, 5])
    assert not bool(mem.known_castles[5, 5])
    # Fogged cells age; remembered owner/army stay at last sighting.
    assert int(mem.turns_since_seen[X]) == 1
    assert int(mem.last_owner[X]) == W.OWNER_NEUTRAL
    mem = M.update(mem, f2)
    assert int(mem.turns_since_seen[X]) == 2

    # P0 captures the castle: visible again, ownership flips in memory.
    S3 = take_away(S2, 1, X)
    S3 = give(S3, 0, X, 10)  # the castle mask itself persists through capture
    f3 = frame(S3, 0)
    assert int(f3.type_grid[X]) == W.TYPE_CASTLE

    mem = M.update(mem, f3)
    assert bool(mem.known_castles[X])
    assert int(mem.last_owner[X]) == W.OWNER_ME
    assert int(mem.last_army[X]) == 10
    assert int(mem.turns_since_seen[X]) == 0


def test_enemy_general_location_persists_after_refog():
    S1 = give(board(8), 0, (6, 7), 5)  # scout adjacent to P1's general (7,7)
    f1 = frame(S1, 0)
    mem = M.init_from_frame(f1)
    assert int(f1.type_grid[7, 7]) == W.TYPE_GENERAL
    assert bool(mem.enemy_general[7, 7])
    assert int(mem.last_owner[7, 7]) == W.OWNER_OPP

    S2 = take_away(S1, 0, (6, 7))  # lose the scout; the general re-fogs
    f2 = frame(S2, 0)
    assert int(f2.type_grid[7, 7]) == W.TYPE_FOG
    mem = M.update(mem, f2)
    assert bool(mem.enemy_general[7, 7])
    assert int(mem.last_owner[7, 7]) == W.OWNER_OPP


# ------------------------------------------------- reset and continuation

def test_auto_reset_reinitialises_from_new_map():
    mem_a = M.init_from_frame(frame(board(8, mountains=[(3, 3)]), 0))
    map_b = board(8, mountains=[(1, 6), (6, 1)])
    f0_b = frame(map_b, 0)

    fresh = M.init_from_frame(f0_b)
    kept = M.reset_or_update(fresh, mem_a, f0_b, jnp.bool_(True))
    assert trees_equal(kept, fresh)
    assert bool(jnp.array_equal(kept.initial_mountains, map_b.mountains))

    not_reset = M.reset_or_update(fresh, mem_a, f0_b, jnp.bool_(False))
    assert trees_equal(not_reset, M.update(mem_a, f0_b))


def test_continuation_snapshot_resume_matches_uninterrupted():
    frames = rollout_frames(size=8, steps=24, seed=3)
    for player in (0, 1):
        mems = [M.init_from_frame(frames[0][player])]
        for t in range(1, len(frames)):
            mems.append(M.update(mems[-1], frames[t][player]))

        # Snapshot after observing frame 12; resume without re-observing it.
        resumed = mems[12]
        for t in range(13, len(frames)):
            resumed = M.update(resumed, frames[t][player])
            assert trees_equal(resumed, mems[t]), f"diverged at t={t}"


# ------------------------------------------------------- D4 equivariance

def test_d4_equivariance_over_rollout():
    frames = rollout_frames(size=8, steps=20, seed=4)
    for s in range(NUM_SYMS):
        for player in (0, 1):
            mem_t = M.init_from_frame(transform_spatial_tree(frames[0][player], s))
            for t in range(1, len(frames)):
                mem_t = M.update(mem_t, transform_spatial_tree(frames[t][player], s))
            mem = M.init_from_frame(frames[0][player])
            for t in range(1, len(frames)):
                mem = M.update(mem, frames[t][player])
            assert trees_equal(mem_t, transform_spatial_tree(mem, s)), f"s={s}"
