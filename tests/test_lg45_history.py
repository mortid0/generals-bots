from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from training import features as legacy_features
from training import symmetry
from training.lg45 import history as H
from training.memory import init_from_frame as init_memory
from training.wire import (
    OWNER_ME,
    OWNER_NEUTRAL,
    OWNER_OPP,
    TYPE_FOG,
    TYPE_PLAIN,
    WireFrame,
)


def _frame(
    *,
    turn: int = 0,
    own_cell: int = 5,
    visible_enemy_cell: int = 9,
    hidden_enemy: bool = False,
    my_army: int = 11,
    opp_army: int = 17,
    my_land: int = 2,
    opp_land: int = 3,
    shape: tuple[int, int] = (3, 3),
) -> WireFrame:
    types = jnp.full(shape, TYPE_PLAIN, dtype=jnp.int32)
    owners = jnp.full(shape, OWNER_NEUTRAL, dtype=jnp.int32)
    armies = jnp.zeros(shape, dtype=jnp.int32)
    owners = owners.at[0, 0].set(OWNER_ME)
    armies = armies.at[0, 0].set(own_cell)
    owners = owners.at[-1, -1].set(OWNER_OPP)
    armies = armies.at[-1, -1].set(7)
    owners = owners.at[1, 1].set(OWNER_OPP)
    armies = armies.at[1, 1].set(visible_enemy_cell)
    if hidden_enemy:
        types = types.at[1, 1].set(TYPE_FOG)
        owners = owners.at[1, 1].set(OWNER_NEUTRAL)
        armies = armies.at[1, 1].set(0)
    return WireFrame(
        type_grid=types,
        owner_grid=owners,
        army_grid=armies,
        turn=jnp.int32(turn),
        my_land=jnp.int32(my_land),
        my_army=jnp.int32(my_army),
        opp_land=jnp.int32(opp_land),
        opp_army=jnp.int32(opp_army),
    )


def _stack(*frames: WireFrame) -> WireFrame:
    return jax.tree.map(lambda *values: jnp.stack(values), *frames)


def _tree_arrays_equal(left, right) -> None:
    for expected, actual in zip(left, right, strict=True):
        np.testing.assert_array_equal(expected, actual)


def _normalized_delta(value):
    value = np.asarray(value, dtype=np.float32)
    return np.sign(value) * np.log1p(np.abs(value)) / np.log(np.float32(500.0))


def test_init_has_full_int32_rings_and_left_padded_public_scoreboard():
    state = H.init_from_frame(_frame())

    assert state.own_army_deltas.shape == (1200, 3, 3)
    assert state.enemy_army_deltas.shape == (1200, 3, 3)
    assert state.own_army_deltas.dtype == jnp.int32
    assert state.enemy_army_deltas.dtype == jnp.int32
    assert state.own_army.shape == (1200,)
    assert state.scoreboard_valid.dtype == jnp.bool_
    assert int(state.delta_count) == 0
    assert int(state.scoreboard_count) == 1
    assert int(state.scoreboard_valid.sum()) == 1

    grouped = H.scoreboard_history(state, 9)
    assert grouped.shape == (2, 2400)
    np.testing.assert_array_equal(grouped[:, :1199], 0.0)
    np.testing.assert_array_equal(grouped[:, 1200:2399], 0.0)
    np.testing.assert_allclose(grouped[0, 1199], np.log1p(11) / np.log(2000.0))
    np.testing.assert_allclose(grouped[0, 2399], np.log1p(17) / np.log(2000.0))
    np.testing.assert_allclose(grouped[1, 1199], 2 / 9)
    np.testing.assert_allclose(grouped[1, 2399], 3 / 9)


def test_update_is_fog_safe_and_recontact_uses_last_observed_enemy_army():
    initial = _frame()
    state = H.init_from_frame(initial)
    hidden = H.update(
        state,
        _frame(
            turn=1,
            own_cell=8,
            hidden_enemy=True,
            my_army=14,
            opp_army=15,
        ),
    )

    assert int(hidden.own_army_deltas[0, 0, 0]) == 3
    assert int(hidden.enemy_army_deltas[0, 1, 1]) == 0
    assert int(hidden.last_enemy_army[1, 1]) == 9

    recontact = H.update(
        hidden,
        _frame(
            turn=2,
            own_cell=8,
            visible_enemy_cell=6,
            my_army=14,
            opp_army=12,
        ),
    )
    newest_physical = (int(recontact.delta_cursor) - 1) % H.HISTORY_TURNS
    previous_physical = (newest_physical - 1) % H.HISTORY_TURNS
    assert int(recontact.enemy_army_deltas[newest_physical, 1, 1]) == -3
    assert int(recontact.enemy_army_deltas[previous_physical, 1, 1]) == 0
    assert int(recontact.last_enemy_army[1, 1]) == 6


def test_multiscale_boundary_impulses_are_signed_sums_not_averages():
    state = H.init_from_frame(_frame(shape=(2, 2)))
    own_ring = jnp.zeros_like(state.own_army_deltas)
    expected_raw = np.zeros((H.SPATIAL_HISTORY_PLANES,), dtype=np.int32)

    impulses = {
        0: 1,
        1: -2,
        2: 3,
        3: -4,
        4: 5,
        7: -7,
        8: 9,
        15: -15,
        16: 17,
        31: -31,
        32: 33,
        63: -63,
        64: 65,
        127: -127,
        128: 129,
        255: -255,
        256: 257,
        511: -511,
        512: 513,
        1199: -1199,
    }
    for lag, value in impulses.items():
        physical = (H.HISTORY_TURNS - 1 - lag) % H.HISTORY_TURNS
        own_ring = own_ring.at[physical, 0, 0].set(value)
    expected_raw[:4] = [impulses[index] for index in range(4)]
    for index, (start, end) in enumerate(H.AGGREGATE_WINDOWS, start=4):
        expected_raw[index] = sum(
            value for lag, value in impulses.items() if start <= lag < end
        )

    state = state._replace(
        own_army_deltas=own_ring,
        delta_cursor=jnp.int32(0),
        delta_count=jnp.int32(H.HISTORY_TURNS),
    )
    own, enemy = H.spatial_history_planes(state)
    np.testing.assert_allclose(own[:, 0, 0], _normalized_delta(expected_raw))
    np.testing.assert_array_equal(own[:, 1:, :], 0.0)
    np.testing.assert_array_equal(enemy, 0.0)


def test_startup_counts_mask_poisoned_stale_ring_values():
    state = H.init_from_frame(_frame(shape=(2, 2)))
    poisoned = state._replace(
        own_army_deltas=jnp.full_like(state.own_army_deltas, 12345),
        enemy_army_deltas=jnp.full_like(state.enemy_army_deltas, -54321),
        own_army=jnp.full_like(state.own_army, 999),
        opp_army=jnp.full_like(state.opp_army, 888),
        own_land=jnp.full_like(state.own_land, 777),
        opp_land=jnp.full_like(state.opp_land, 666),
        scoreboard_valid=jnp.zeros_like(state.scoreboard_valid),
        delta_count=jnp.int32(0),
        scoreboard_count=jnp.int32(0),
        scoreboard_cursor=jnp.int32(0),
    )
    own, enemy = H.spatial_history_planes(poisoned)
    np.testing.assert_array_equal(own, 0.0)
    np.testing.assert_array_equal(enemy, 0.0)
    np.testing.assert_array_equal(H.scoreboard_history(poisoned, 4), 0.0)


def test_ring_wrap_overwrites_exact_slots_and_counts_saturate():
    state = H.init_from_frame(_frame(shape=(2, 2)))
    state = state._replace(
        own_army_deltas=jnp.full_like(state.own_army_deltas, -99),
        enemy_army_deltas=jnp.full_like(state.enemy_army_deltas, -88),
        delta_cursor=jnp.int32(H.HISTORY_TURNS - 1),
        delta_count=jnp.int32(H.HISTORY_TURNS),
        own_army=jnp.arange(H.HISTORY_TURNS, dtype=jnp.int32),
        opp_army=jnp.arange(H.HISTORY_TURNS, dtype=jnp.int32) + 2000,
        own_land=jnp.arange(H.HISTORY_TURNS, dtype=jnp.int32) + 4000,
        opp_land=jnp.arange(H.HISTORY_TURNS, dtype=jnp.int32) + 6000,
        scoreboard_valid=jnp.ones_like(state.scoreboard_valid),
        scoreboard_cursor=jnp.int32(H.HISTORY_TURNS - 1),
        scoreboard_count=jnp.int32(H.HISTORY_TURNS),
    )

    first = H.update(
        state,
        _frame(
            turn=1,
            own_cell=8,
            visible_enemy_cell=6,
            my_army=101,
            opp_army=201,
            my_land=7,
            opp_land=8,
            shape=(2, 2),
        ),
    )
    second = H.update(
        first,
        _frame(
            turn=2,
            own_cell=10,
            visible_enemy_cell=5,
            my_army=102,
            opp_army=202,
            my_land=9,
            opp_land=10,
            shape=(2, 2),
        ),
    )
    assert int(second.delta_cursor) == 1
    assert int(second.scoreboard_cursor) == 1
    assert int(second.delta_count) == H.HISTORY_TURNS
    assert int(second.scoreboard_count) == H.HISTORY_TURNS
    assert int(second.own_army_deltas[-1, 0, 0]) == 3
    assert int(second.own_army_deltas[0, 0, 0]) == 2

    ordered_own = H._chronological_scoreboard(
        second.own_army,
        second.scoreboard_valid,
        second.scoreboard_cursor,
        second.scoreboard_count,
    )
    assert int(ordered_own[-2]) == 101
    assert int(ordered_own[-1]) == 102
    assert int(ordered_own[0]) == 1


def test_reset_update_jit_and_vmap_have_identical_semantics():
    initial = _stack(_frame(), _frame(my_army=21, opp_army=27))
    state = H.init_from_frame(initial)
    next_frames = _stack(
        _frame(turn=0, own_cell=20, my_army=99, opp_army=88),
        _frame(turn=1, own_cell=8, my_army=24, opp_army=25),
    )
    reset = H.reset_or_update(state, next_frames, jnp.asarray([True, False]))
    assert int(reset.delta_count[0]) == 0
    assert int(reset.scoreboard_count[0]) == 1
    assert int(reset.own_army[0, 0]) == 99
    assert int(reset.delta_count[1]) == 1
    assert int(reset.own_army_deltas[1, 0, 0, 0]) == 3

    eager = H.update(state, next_frames)
    compiled = jax.jit(H.update)(state, next_frames)
    _tree_arrays_equal(eager, compiled)

    vmapped_init = jax.vmap(H.init_from_frame)(initial)
    _tree_arrays_equal(state, vmapped_init)
    vmapped_update = jax.vmap(H.update)(state, next_frames)
    _tree_arrays_equal(eager, vmapped_update)


def test_actor_inputs_group_scoreboards_reuse_masks_and_transform_d4():
    frame0 = _frame(my_army=10, opp_army=20, my_land=1, opp_land=2)
    state = H.init_from_frame(frame0)
    frame1 = _frame(
        turn=1,
        own_cell=8,
        visible_enemy_cell=6,
        my_army=11,
        opp_army=21,
        my_land=3,
        opp_land=4,
    )
    state = H.update(state, frame1)
    memory = init_memory(frame1._replace(turn=jnp.int32(0)))
    inputs = H.actor_inputs(frame1, memory, state, 0)
    legacy = legacy_features.actor_inputs(frame1, memory, 0)

    assert inputs._fields == (
        "planes",
        "history",
        "move_mask8",
        "build_mask",
        "active",
    )
    assert inputs.planes.shape == (57, 21, 21)
    assert inputs.history.shape == (2, 2400)
    np.testing.assert_array_equal(inputs.move_mask8, legacy.move_mask8)
    np.testing.assert_array_equal(inputs.build_mask, legacy.build_mask)
    np.testing.assert_array_equal(inputs.active, legacy.active)

    army_expected = np.log1p([10, 11, 20, 21]) / np.log(2000.0)
    np.testing.assert_allclose(inputs.history[0, 1198:1200], army_expected[:2])
    np.testing.assert_allclose(inputs.history[0, 2398:2400], army_expected[2:])
    np.testing.assert_allclose(inputs.history[1, 1198:1200], [1 / 9, 3 / 9])
    np.testing.assert_allclose(inputs.history[1, 2398:2400], [2 / 9, 4 / 9])

    coordinates = jnp.arange(21, dtype=jnp.float32) / 20.0
    expected_row = jnp.broadcast_to(coordinates[:, None], (21, 21)) * inputs.active
    expected_col = jnp.broadcast_to(coordinates[None, :], (21, 21)) * inputs.active
    np.testing.assert_array_equal(inputs.planes[31], expected_row)
    np.testing.assert_array_equal(inputs.planes[32], expected_col)

    transformed = H.transform_actor_inputs(inputs, 1)
    dynamic = jax.jit(H.transform_actor_inputs_dynamic)(inputs, jnp.int32(1))
    _tree_arrays_equal(transformed, dynamic)
    np.testing.assert_array_equal(transformed.history, inputs.history)
    restored = H.transform_actor_inputs(transformed, symmetry.INVERSE[1])
    _tree_arrays_equal(inputs, restored)


def test_history_d4_changes_only_spatial_fields_and_dynamic_matches_static():
    state = H.update(
        H.init_from_frame(_frame()),
        _frame(turn=1, own_cell=8, visible_enemy_cell=6),
    )
    transformed = H.transform_history(state, 5)
    dynamic = jax.jit(H.transform_history_dynamic)(state, jnp.int32(5))
    _tree_arrays_equal(transformed, dynamic)
    np.testing.assert_array_equal(transformed.own_army, state.own_army)
    np.testing.assert_array_equal(transformed.opp_army, state.opp_army)
    np.testing.assert_array_equal(
        transformed.scoreboard_valid, state.scoreboard_valid
    )
    restored = H.transform_history(transformed, symmetry.INVERSE[5])
    _tree_arrays_equal(state, restored)

