"""Goldens for wire-level features and legality masks.

The engine is the oracle: build prices against build_castles.build_cost_grid
(and apply_build_actions behaviour), move legality against true passability,
and the feature stack must be D4-equivariant end to end.
"""
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import jax.random as jrandom
import numpy as np
import pytest

from generals.agents import RandomAgent
from generals.core import game
from generals.core.env import _MODE_PRESETS
from generals.modifiers import build_castles as bc

from training import features as F
from training import memory as M
from training import policy as P
from training import wire as W
from training.symmetry import (
    NUM_SYMS,
    transform_move_channels,
    transform_move_mask,
    transform_plane,
    transform_spatial_tree,
)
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
        f = frame(state, player)
        active = jnp.ones(f.type_grid.shape, dtype=bool)
        ours = F.build_cost_grid(f, active)
        oracle = bc.build_cost_grid(state, player)
        assert bool(jnp.array_equal(ours, oracle)), f"player {player}"


def test_legal_build_mask_matches_engine_rule_and_behaviour():
    state = structured_board()
    cost_at = int(bc.build_cost_grid(state, 0)[2, 2])

    for army, expect in ((cost_at, True), (cost_at - 1, False)):
        s = give(state, 0, (2, 2), army)
        mask = F.legal_build_mask(frame(s, 0), jnp.ones(s.armies.shape, dtype=bool))
        assert bool(mask[2, 2]) is expect

        # Engine behaviour agrees: a masked-True build lands, False is a pass.
        actions = jnp.array([[2, 2, 2, 0, 0], [1, 0, 0, 0, 0]], dtype=jnp.int32)
        s2, rewritten = bc.apply_build_actions(s, actions)
        assert bool(s2.castles[2, 2]) is expect
        assert int(rewritten[0, 0]) == 1  # builds are consumed as passes

    # Never legal on castles, generals, or enemy/neutral cells.
    mask = F.legal_build_mask(frame(state, 0), jnp.ones(state.armies.shape, dtype=bool))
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
            expected = expected_move_mask(state, p)
            H, Wd = expected.shape[:2]
            padded_expected = np.zeros(
                (F.ACTOR_BOARD_SIZE, F.ACTOR_BOARD_SIZE, 4), dtype=bool
            )
            padded_expected[:H, :Wd] = expected
            padded_frame = F.pad_wire_frame(frame(state, p))
            padded_mem = F.pad_memory_state(mems[p])
            active = F.active_mask_from_dims((H, Wd))
            ours = np.asarray(
                F.legal_move_mask(padded_frame, padded_mem, active)
            )
            assert np.array_equal(ours, padded_expected), f"p{p}"
        obs0 = game.get_observation(state, 0)
        obs1 = game.get_observation(state, 1)
        key, k0, k1 = jrandom.split(key, 3)
        actions = jnp.stack([agent.act(obs0, k0), agent.act(obs1, k1)])
        state, _ = game.step(state, actions)
        mems = [M.update(mems[p], frame(state, p)) for p in (0, 1)]


def test_padded_move_mask_indices_and_samples_execute_engine_moves():
    state = board((18, 18), mountains=[(5, 6), (11, 16)])
    state = give(state, 0, (5, 5), 2)
    state = give(state, 0, (10, 16), 7)
    state = give(state, 0, (0, 10), 4)
    f = frame(state, 0)
    mem = M.init_from_frame(f)
    inputs = F.actor_inputs(f, mem, seat=0)

    flat_mask = np.asarray(inputs.move_mask8).reshape(-1)
    legal_indices = np.flatnonzero(flat_mask)
    assert legal_indices.size > 0

    cells = F.ACTOR_BOARD_SIZE * F.ACTOR_BOARD_SIZE
    site = 5 * F.ACTOR_BOARD_SIZE + 5
    for direction in range(P.NUM_DIRECTIONS):
        if bool(inputs.move_mask8[direction, 5, 5]):
            assert not bool(
                flat_mask[(P.NUM_DIRECTIONS + direction) * cells + site]
            )

    logits = SimpleNamespace(
        move_logits=jnp.zeros_like(inputs.move_mask8, dtype=jnp.float32),
        build_logits=jnp.zeros_like(inputs.build_mask, dtype=jnp.float32),
        type_logits=jnp.array([0.0, -jnp.inf, -jnp.inf], dtype=jnp.float32),
    )
    dist = P.make_dist(logits, inputs.move_mask8, inputs.build_mask)
    for index in legal_indices:
        action = P.encode_action(P.TYPE_MOVE, int(index), 21, 21)
        assert int(action[0]) == P.ENGINE_KIND_MOVE
        assert bool(jnp.isfinite(P.log_prob(dist, action)))
        moved = game.execute_action(state, 0, action)
        assert not bool(jnp.array_equal(moved.armies, state.armies))

    keys = jrandom.split(jrandom.PRNGKey(91), 128)
    sampled_actions, _ = jax.vmap(lambda key: P.sample(key, dist))(keys)
    for action in sampled_actions:
        moved = game.execute_action(state, 0, action)
        assert not bool(jnp.array_equal(moved.armies, state.armies))


def test_invalid_encoded_action_is_engine_safe_pass():
    state = board((18, 21))
    sentinel = P.encode_action(P.TYPE_MOVE, -1, 21, 21)
    np.testing.assert_array_equal(sentinel, [P.ENGINE_KIND_PASS, 0, 0, 0, 0])
    moved = game.execute_action(state, 0, sentinel)
    for before, after in zip(jax.tree.leaves(state), jax.tree.leaves(moved)):
        np.testing.assert_array_equal(after, before)


# ------------------------------------------------------------- distances

def test_geodesic_distance_basics():
    H = Wd = 6
    passable = jnp.ones((H, Wd), dtype=bool)
    src = jnp.zeros((H, Wd), dtype=bool).at[0, 0].set(True)
    d = F.geodesic_distance(src, passable)
    horizon = F.DISTANCE_HORIZON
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
        sc = F.film_scalars(f, seat=0, build_ok=build_none, active=jnp.ones_like(build_none, dtype=bool))
        assert sc.shape == (len(F.SCALARS),)
        assert abs(float(sc[idx["deathtouch_countdown"]]) - countdown) < 1e-6
        assert float(sc[idx["deathtouch_active"]]) == active_flag
        assert float(sc[idx["has_legal_build"]]) == 0.0

    f = frame(state, 1)
    sc = F.film_scalars(f, seat=1, build_ok=build_none.at[3, 3].set(True), active=jnp.ones_like(build_none, dtype=bool))
    assert float(sc[idx["seat"]]) == 1.0
    assert float(sc[idx["has_legal_build"]]) == 1.0



def test_land_tick_phase_tracks_next_engine_update_and_active_fraction():
    state = board((18, 20))
    build_none = jnp.zeros((18, 20), dtype=bool)
    active = jnp.ones((18, 20), dtype=bool)
    idx = {name: i for i, name in enumerate(F.SCALARS)}

    for turn, expected_phase in ((48, 49 / 50), (49, 0.0), (50, 1 / 50), (99, 0.0)):
        f = frame(state._replace(time=jnp.int32(turn)), 0)
        scalars = F.film_scalars(f, seat=0, build_ok=build_none, active=active)
        assert abs(float(scalars[idx["land_tick_phase"]]) - expected_phase) < 1e-6
        assert abs(float(scalars[idx["active_frac"]]) - 360 / 441) < 1e-6

    next_state, _ = game.step(
        state._replace(time=jnp.int32(49)),
        jnp.array(
            [[1, 0, 0, 0, 0], [1, 0, 0, 0, 0]],
            dtype=jnp.int32,
        ),
    )
    assert int(next_state.time) == 50
    assert int(next_state.armies[0, 0] - state.armies[0, 0]) == 2


def test_stage2_feature_and_scalar_abis_are_frozen():
    assert F.CHANNEL_ABI_VERSION == 1
    assert F.SCALAR_ABI_VERSION == 1
    assert F.ACTOR_BOARD_SIZE == 21
    assert F.DISTANCE_HORIZON == 42
    assert F.THREAT_PROXIMITY_HORIZON == 8
    assert F.LAND_PRODUCTION_PERIOD == 50
    assert F.TOTAL_TURNS == 1200
    assert F.DEATHTOUCH_TURN == 800
    competition = _MODE_PRESETS["competition"]
    assert competition["truncation"] == F.TOTAL_TURNS
    assert competition["deathtouch_turn"] == F.DEATHTOUCH_TURN
    assert F.CHANNELS == (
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
    assert F.SCALARS == (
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


def test_actor_inputs_zero_padding_and_use_active_area_for_all_16_dims():
    scalar_index = {name: i for i, name in enumerate(F.SCALARS)}
    for h in range(18, 22):
        for w in range(18, 22):
            state = board((h, w))
            f = frame(state, 0)
            mem = M.init_from_frame(f)
            inputs = F.actor_inputs(f, mem, seat=0)

            assert inputs.planes.shape == (len(F.CHANNELS), 21, 21)
            assert inputs.scalars.shape == (len(F.SCALARS),)
            assert inputs.move_mask8.shape == (8, 21, 21)
            assert inputs.build_mask.shape == (21, 21)
            assert int(inputs.active.sum()) == h * w
            assert bool(inputs.active[:h, :w].all())
            assert not bool(inputs.active[h:, :].any())
            assert not bool(inputs.active[:, w:].any())

            inactive = ~inputs.active
            assert not bool((inputs.planes[:, inactive] != 0).any())
            assert not bool(inputs.move_mask8[:, inactive].any())
            assert not bool(inputs.build_mask[inactive].any())
            expected_land = float(f.my_land) / (h * w)
            actual_land = float(inputs.scalars[scalar_index["my_land_frac"]])
            actual_active = float(inputs.scalars[scalar_index["active_frac"]])
            assert abs(actual_land - expected_land) < 1e-7
            assert abs(actual_active - (h * w) / (21 * 21)) < 1e-7



def test_inactive_structures_sources_and_destinations_are_explicitly_excluded():
    for h in range(18, 22):
        for w in range(18, 22):
            if (h, w) == (21, 21):
                continue
            f = frame(board((h, w)), 0)
            mem = M.init_from_frame(f)
            padded_f = F.pad_wire_frame(f)
            padded_mem = F.pad_memory_state(mem)
            active = F.active_mask_from_dims((h, w))

            if h < 21:
                src, dst, direction = (h - 1, 0), (h, 0), 1
            else:
                src, dst, direction = (0, w - 1), (0, w), 3

            baseline = F.build_cost_grid(padded_f, active)
            structure_f = padded_f._replace(
                type_grid=padded_f.type_grid.at[dst].set(W.TYPE_CASTLE),
                owner_grid=padded_f.owner_grid.at[dst].set(W.OWNER_ME),
            )
            structure_cost = F.build_cost_grid(structure_f, active)
            assert int(structure_cost[dst]) == 0
            assert int(structure_cost[src]) == int(baseline[src])

            adversarial_f = padded_f._replace(
                type_grid=padded_f.type_grid.at[src].set(W.TYPE_PLAIN).at[dst].set(W.TYPE_PLAIN),
                owner_grid=padded_f.owner_grid.at[src].set(W.OWNER_ME).at[dst].set(W.OWNER_ME),
                army_grid=padded_f.army_grid.at[src].set(100).at[dst].set(100),
            )
            adversarial_mem = padded_mem._replace(
                initial_mountains=padded_mem.initial_mountains.at[dst].set(False)
            )
            build_mask = F.legal_build_mask(adversarial_f, active)
            move_mask = F.legal_move_mask(adversarial_f, adversarial_mem, active)
            assert bool(build_mask[src])
            assert not bool(build_mask[dst])
            assert not bool(move_mask[src][direction])
            assert not bool(move_mask[dst].any())


def test_exact_frame_padding_matches_already_padded_training_input():
    for h, w in ((18, 21), (21, 18)):
        f = frame(board((h, w), mountains=[(3, 4), (7, 8)]), 0)
        mem = M.init_from_frame(f)
        exact = F.actor_inputs(f, mem, seat=0)

        padded_f = F.pad_wire_frame(f)
        padded_mem = F.pad_memory_state(mem)
        assert F.pad_wire_frame(padded_f) is padded_f
        assert F.pad_memory_state(padded_mem) is padded_mem

        active = F.active_mask_from_dims((h, w))
        inactive = ~active
        assert bool((padded_f.type_grid[inactive] == W.TYPE_MOUNTAIN).all())
        assert bool(padded_mem.initial_mountains[inactive].all())

        training = F.actor_inputs(
            padded_f, padded_mem, seat=0, grid_dims=jnp.array([h, w])
        )
        for exact_leaf, training_leaf in zip(exact, training):
            assert bool(jnp.allclose(exact_leaf, training_leaf))


def test_distance_normalization_is_fixed_for_exact_and_padded_rectangles():
    h, w = 18, 21
    sources = jnp.zeros((h, w), dtype=bool).at[0, 0].set(True)
    passable = jnp.ones((h, w), dtype=bool)
    exact = F.geodesic_distance(sources, passable)

    sources_padded = jnp.pad(sources, ((0, 3), (0, 0)), constant_values=False)
    passable_padded = jnp.pad(passable, ((0, 3), (0, 0)), constant_values=False)
    padded = F.geodesic_distance(sources_padded, passable_padded)

    assert bool(jnp.allclose(exact, padded[:h, :w]))
    assert abs(float(exact[0, 7]) - 7.0 / F.DISTANCE_HORIZON) < 1e-7


def test_nonadjacent_visible_enemy_sources_carry_high_threat_proximity():
    state = board(21)
    state = give(state, 0, (1, 3), 1)
    state = give(state, 1, (0, 4), 7)
    state = give(state, 1, (2, 4), 1)
    state = give(state, 1, (0, 1), 5)
    f = frame(state, 0)
    mem = M.init_from_frame(f)
    active = jnp.ones((21, 21), dtype=bool)
    planes = F.feature_planes(f, mem, active)
    index = {name: i for i, name in enumerate(F.CHANNELS)}

    assert float(planes[index["visible_enemy_threat_sources"], 0, 4]) == 1.0
    assert float(planes[index["visible_enemy_threat_sources"], 0, 1]) == 1.0
    near = float(planes[index["enemy_threat_proximity_to_general"], 0, 1])
    assert abs(near - 0.875) < 1e-7
    assert float(planes[index["touch_threat_sources"], 0, 1]) == 1.0
    assert float(planes[index["visible_enemy_threat_sources"], 2, 4]) == 0.0
    proximity = float(
        planes[index["enemy_threat_proximity_to_general"], 0, 4]
    )
    assert abs(proximity - (1.0 - 4.0 / F.THREAT_PROXIMITY_HORIZON)) < 1e-7
    assert float(planes[index["touch_threat_sources"], 0, 4]) == 0.0


def test_feature_planes_d4_equivariant_on_padded_rectangle():
    state = board((18, 21), mountains=[(3, 4), (7, 8)])
    state = with_castle(state, 0, (4, 4), 20)
    state = give(state, 0, (6, 5), 8)
    f = frame(state, 0)
    mem = M.init_from_frame(f)
    f = F.pad_wire_frame(f)
    mem = F.pad_memory_state(mem)
    active = F.active_mask_from_dims((18, 21))
    planes = F.feature_planes(f, mem, active)

    for s in range(NUM_SYMS):
        active_t = transform_plane(active, s)
        moved = F.feature_planes(
            transform_spatial_tree(f, s),
            transform_spatial_tree(mem, s),
            active_t,
        )
        expected = transform_plane(planes, s)
        assert bool(jnp.allclose(moved, expected, atol=1e-6)), f"s={s}"
        assert not bool((moved[:, ~active_t] != 0).any())



def test_real_frame_move_masks_d4_equivariant_on_padded_canvas():
    state = board((18, 21), mountains=[(3, 4), (7, 8), (12, 17)])
    state = give(state, 0, (5, 5), 2)
    state = give(state, 0, (16, 19), 7)
    f = F.pad_wire_frame(frame(state, 0))
    mem = F.pad_memory_state(M.init_from_frame(frame(state, 0)))
    active = F.active_mask_from_dims((18, 21))
    mask4 = F.legal_move_mask(f, mem, active)
    mask8 = P.move_mask_to_channels(mask4, f.army_grid)

    assert not bool(mask8[4:, 5, 5].any())

    for s in range(NUM_SYMS):
        moved_f = transform_spatial_tree(f, s)
        moved_mem = transform_spatial_tree(mem, s)
        moved_active = transform_plane(active, s)
        actual4 = F.legal_move_mask(moved_f, moved_mem, moved_active)
        actual8 = P.move_mask_to_channels(actual4, moved_f.army_grid)
        np.testing.assert_array_equal(actual4, transform_move_mask(mask4, s))
        np.testing.assert_array_equal(actual8, transform_move_channels(mask8, s))
        assert not bool(actual8[:, ~moved_active].any())


def test_seat1_build_mask_matches_actual_engine_behavior():
    state = structured_board()
    target = (8, 8)
    cost_at = int(bc.build_cost_grid(state, 1)[target])
    pass_action = jnp.array([1, 0, 0, 0, 0], dtype=jnp.int32)
    build_action = jnp.array([2, target[0], target[1], 0, 0], dtype=jnp.int32)

    for army, expect in ((cost_at, True), (cost_at - 1, False)):
        candidate = give(state, 1, target, army)
        f = frame(candidate, 1)
        active = jnp.ones(candidate.armies.shape, dtype=bool)
        mask = F.legal_build_mask(f, active)
        assert bool(mask[target]) is expect

        actions = jnp.stack([pass_action, build_action])
        next_state, rewritten = bc.apply_build_actions(candidate, actions)
        assert bool(next_state.castles[target]) is expect
        assert int(rewritten[1, 0]) == 1


def test_active_dims_validation_and_traced_execution():
    for bad_dtype in (
        jnp.array([18.5, 21.0], dtype=jnp.float32),
        jnp.array([True, True], dtype=bool),
    ):
        with pytest.raises(TypeError, match="integer dtype"):
            F.active_mask_from_dims(bad_dtype)

    for bad_shape in (
        jnp.array(18, dtype=jnp.int32),
        jnp.array([18], dtype=jnp.int32),
        jnp.array([18, 21, 20], dtype=jnp.int32),
    ):
        with pytest.raises(ValueError, match="shape"):
            F.active_mask_from_dims(bad_shape)

    for out_of_range in ((0, 21), (-1, 20), (18, 0), (22, 21), (21, 22)):
        with pytest.raises(ValueError, match="1..21"):
            F.active_mask_from_dims(out_of_range)

    compiled = jax.jit(F.active_mask_from_dims)(
        jnp.array([18, 21], dtype=jnp.int32)
    )
    assert int(compiled.sum()) == 18 * 21
    batched = jax.vmap(F.active_mask_from_dims)(
        jnp.array([[18, 21], [21, 18]], dtype=jnp.int32)
    )
    assert batched.shape == (2, 21, 21)
    assert tuple(int(x) for x in batched.sum(axis=(1, 2))) == (378, 378)


def test_actor_inputs_rejects_dims_incompatible_with_exact_frame():
    f = frame(board((18, 21)), 0)
    mem = M.init_from_frame(f)
    for incompatible in ((18, 20), (19, 21)):
        with pytest.raises(ValueError, match="incompatible"):
            F.actor_inputs(f, mem, seat=0, grid_dims=incompatible)


def test_all_feature_and_scalar_formulas_golden():
    state = structured_board()
    state = give(state, 0, (2, 2), 90)
    state = state._replace(time=jnp.int32(851))
    f = frame(state, 0)
    mem = M.init_from_frame(f._replace(turn=jnp.int32(0)))
    active = jnp.ones((10, 10), dtype=bool)
    cost = F.build_cost_grid(f, active)
    build_mask = F.legal_build_mask(f, active, cost)
    planes = F.feature_planes(f, mem, active)
    scalars = F.film_scalars(f, seat=0, build_ok=build_mask, active=active)

    assert int(cost[2, 2]) == 51
    assert int(build_mask.sum()) == 1
    expected_cell = jnp.asarray(
        [
            1.0,
            1.0,
            0.0,
            0.0,
            1.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            1.0,
            0.0,
            0.0,
            np.log(91.0) / np.log(500.0),
            90.0 / 64.0,
            1.0,
            0.0,
            np.log(91.0) / np.log(500.0),
            0.0,
            0.0,
            51.0 / 64.0,
            1.0,
            39.0 / 64.0,
            np.log(40.0) / np.log(500.0),
            4.0 / 42.0,
            4.0 / 42.0,
            1.0,
            0.0,
            0.0,
            0.0,
            0.0,
        ],
        dtype=jnp.float32,
    )
    expected_scalars = jnp.asarray(
        [
            851.0 / 1200.0,
            349.0 / 1200.0,
            1.0,
            2.0 / 50.0,
            0.51,
            1.0,
            0.0,
            100.0 / (21.0 * 21.0),
            4.0 / 100.0,
            3.0 / 100.0,
            np.log(111.0) / np.log(2000.0),
            np.log(51.0) / np.log(2000.0),
            1.0 / 100.0,
            (np.log(111.0) - np.log(51.0)) / np.log(2000.0),
            1.0,
            np.log(2.0) / np.log(32.0),
        ],
        dtype=jnp.float32,
    )
    np.testing.assert_allclose(
        np.asarray(planes[:, 2, 2]), np.asarray(expected_cell), atol=1e-6
    )
    np.testing.assert_allclose(
        np.asarray(scalars), np.asarray(expected_scalars), atol=1e-6
    )
