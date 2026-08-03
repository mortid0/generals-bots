"""Goldens for wire-level features and legality masks.

The engine is the oracle: build prices against build_castles.build_cost_grid
(and apply_build_actions behaviour), move legality against true passability,
and the feature stack must be D4-equivariant end to end.
"""
import jax.numpy as jnp
import jax.random as jrandom
import numpy as np

from generals.agents import RandomAgent
from generals.core import game
from generals.modifiers import build_castles as bc

from training import features as F
from training import memory as M
from training import wire as W
from training.symmetry import NUM_SYMS, transform_plane, transform_spatial_tree
from tests.test_memory_automaton import board, frame, give


def with_castle(state, player, ij, army):
    state = give(state, player, ij, army)
    return state._replace(castles=state.castles.at[ij].set(True))


def structured_board():
    """10x10 with own/enemy castles and a mountain, both perspectives useful."""
    state = board(10, mountains=[(6, 6)])
    state = with_castle(state, 0, (0, 5), 12)
    state = with_castle(state, 0, (4, 4), 7)
    state = with_castle(state, 1, (9, 5), 9)
    state = give(state, 0, (2, 2), 50)
    state = give(state, 1, (8, 8), 40)
    return state


# ---------------------------------------------------------------- pricing

def test_build_cost_matches_engine_for_both_seats():
    state = structured_board()
    for player in (0, 1):
        ours = F.build_cost_grid(frame(state, player))
        oracle = bc.build_cost_grid(state, player)
        assert bool(jnp.array_equal(ours, oracle)), f"player {player}"


def test_legal_build_mask_matches_engine_rule_and_behaviour():
    state = structured_board()
    cost_at = int(bc.build_cost_grid(state, 0)[2, 2])

    for army, expect in ((cost_at, True), (cost_at - 1, False)):
        s = give(state, 0, (2, 2), army)
        mask = F.legal_build_mask(frame(s, 0))
        assert bool(mask[2, 2]) is expect

        # Engine behaviour agrees: a masked-True build lands, False is a pass.
        actions = jnp.array([[2, 2, 2, 0, 0], [1, 0, 0, 0, 0]], dtype=jnp.int32)
        s2, rewritten = bc.apply_build_actions(s, actions)
        assert bool(s2.castles[2, 2]) is expect
        assert int(rewritten[0, 0]) == 1  # builds are consumed as passes

    # Never legal on castles, generals, or enemy/neutral cells.
    mask = F.legal_build_mask(frame(state, 0))
    assert not bool(mask[0, 5]) and not bool(mask[0, 0]) and not bool(mask[8, 8])


# ------------------------------------------------------------- move mask

def expected_move_mask(state, player):
    own = np.asarray(state.ownership[player])
    army = np.asarray(state.armies)
    passable = np.asarray(state.passable)
    H, Wd = own.shape
    out = np.zeros((H, Wd, 4), dtype=bool)
    for r in range(H):
        for c in range(Wd):
            if not (own[r, c] and army[r, c] >= 2):
                continue
            for d, (dr, dc) in enumerate(((-1, 0), (1, 0), (0, -1), (0, 1))):
                nr, nc = r + dr, c + dc
                if 0 <= nr < H and 0 <= nc < Wd and passable[nr, nc]:
                    out[r, c, d] = True
    return out


def test_move_mask_matches_true_passability_through_fog():
    agent = RandomAgent()
    state = board(8, mountains=[(2, 2), (2, 3), (5, 1), (6, 6)])
    key = jrandom.PRNGKey(7)
    mems = [M.init_from_frame(frame(state, p)) for p in (0, 1)]
    for _ in range(12):
        for p in (0, 1):
            ours = np.asarray(F.legal_move_mask(frame(state, p), mems[p]))
            assert np.array_equal(ours, expected_move_mask(state, p)), f"p{p}"
        obs0 = game.get_observation(state, 0)
        obs1 = game.get_observation(state, 1)
        key, k0, k1 = jrandom.split(key, 3)
        actions = jnp.stack([agent.act(obs0, k0), agent.act(obs1, k1)])
        state, _ = game.step(state, actions)
        mems = [M.update(mems[p], frame(state, p)) for p in (0, 1)]


# ------------------------------------------------------------- distances

def test_geodesic_distance_basics():
    H = Wd = 6
    passable = jnp.ones((H, Wd), dtype=bool)
    src = jnp.zeros((H, Wd), dtype=bool).at[0, 0].set(True)
    d = F.geodesic_distance(src, passable)
    horizon = H + Wd
    for k in range(1, 5):
        assert abs(float(d[0, k]) - k / horizon) < 1e-6

    # Walled-off pocket is unreachable -> 1.0
    walls = passable.at[4, 4].set(False).at[4, 5].set(False).at[5, 4].set(False)
    d2 = F.geodesic_distance(src, walls)
    assert float(d2[5, 5]) == 1.0
    # Distance routes around walls, not through them.
    assert float(d2[3, 5]) < 1.0


# ------------------------------------------------------- planes + scalars

def test_feature_planes_d4_equivariant():
    state = structured_board()
    for p in (0, 1):
        f = frame(state, p)
        mem = M.init_from_frame(f)
        active = jnp.ones(f.type_grid.shape, dtype=bool)
        planes = F.feature_planes(f, mem, active)
        assert planes.shape == (len(F.CHANNELS), 10, 10)
        assert bool(jnp.all(jnp.isfinite(planes)))
        for s in range(NUM_SYMS):
            moved = F.feature_planes(
                transform_spatial_tree(f, s),
                transform_spatial_tree(mem, s),
                transform_plane(active, s),
            )
            assert bool(jnp.allclose(moved, transform_plane(planes, s), atol=1e-6)), f"s={s}"


def test_film_scalars_deathtouch_phases():
    state = structured_board()
    build_none = jnp.zeros((10, 10), dtype=bool)
    idx = {name: i for i, name in enumerate(F.SCALARS)}

    for turn, countdown, active_flag in ((0, -1.0, 0.0), (800, 0.0, 1.0), (950, 1.0, 1.0)):
        f = frame(state._replace(time=jnp.int32(turn)), 0)
        sc = F.film_scalars(f, seat=0, build_ok=build_none)
        assert sc.shape == (len(F.SCALARS),)
        assert abs(float(sc[idx["deathtouch_countdown"]]) - countdown) < 1e-6
        assert float(sc[idx["deathtouch_active"]]) == active_flag
        assert float(sc[idx["has_legal_build"]]) == 0.0

    f = frame(state, 1)
    sc = F.film_scalars(f, seat=1, build_ok=build_none.at[3, 3].set(True))
    assert float(sc[idx["seat"]]) == 1.0
    assert float(sc[idx["has_legal_build"]]) == 1.0
