from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from training import features as legacy_features
from training import symmetry
from training.memory import init_from_frame as init_memory
from training.run4 import history as H
from training.run4.config import Run4ModelConfig
from training.wire import (
    OWNER_ME,
    OWNER_NEUTRAL,
    OWNER_OPP,
    TYPE_FOG,
    TYPE_PLAIN,
    WireFrame,
)


def _config() -> Run4ModelConfig:
    return Run4ModelConfig(history_size=3, temporal_window=4)


def _frame(
    *,
    turn: int = 0,
    own_army: int = 5,
    enemy_army: int = 7,
    hidden_enemy: bool = False,
    opp_total: int = 16,
    opp_land: int = 2,
) -> WireFrame:
    types = jnp.full((3, 3), TYPE_PLAIN, dtype=jnp.int32)
    owners = jnp.full((3, 3), OWNER_NEUTRAL, dtype=jnp.int32)
    armies = jnp.zeros((3, 3), dtype=jnp.int32)
    owners = owners.at[0, 0].set(OWNER_ME)
    armies = armies.at[0, 0].set(own_army)
    owners = owners.at[2, 2].set(OWNER_OPP)
    armies = armies.at[2, 2].set(enemy_army)
    owners = owners.at[1, 1].set(OWNER_OPP)
    armies = armies.at[1, 1].set(9)
    if hidden_enemy:
        types = types.at[1, 1].set(TYPE_FOG)
        owners = owners.at[1, 1].set(OWNER_NEUTRAL)
        armies = armies.at[1, 1].set(0)
    return WireFrame(
        type_grid=types,
        owner_grid=owners,
        army_grid=armies,
        turn=jnp.int32(turn),
        my_land=jnp.int32(1),
        my_army=jnp.int32(own_army),
        opp_land=jnp.int32(opp_land),
        opp_army=jnp.int32(opp_total),
    )


def _stack(*frames: WireFrame) -> WireFrame:
    return jax.tree.map(lambda *values: jnp.stack(values), *frames)


def test_init_update_and_fogged_enemy_deltas_are_observation_safe():
    state = H.init_from_frame(_frame(), _config())
    assert state.own_army_deltas.shape == (3, 3, 3)
    assert state.opponent_army.shape == (4,)
    np.testing.assert_array_equal(state.own_army_deltas, 0)
    np.testing.assert_array_equal(state.enemy_army_deltas, 0)
    np.testing.assert_array_equal(state.temporal_valid, [False, False, False, True])
    assert int(state.opponent_army[-1]) == 16
    assert int(state.last_enemy_army[1, 1]) == 9

    hidden = H.update(
        state,
        _frame(
            turn=1,
            own_army=8,
            enemy_army=4,
            hidden_enemy=True,
            opp_total=13,
            opp_land=3,
        ),
    )
    assert int(hidden.own_army_deltas[0, 0, 0]) == 3
    assert int(hidden.enemy_army_deltas[0, 2, 2]) == -3
    assert int(hidden.enemy_army_deltas[0, 1, 1]) == 0
    assert int(hidden.last_enemy_army[1, 1]) == 9
    np.testing.assert_array_equal(hidden.opponent_army, [0, 0, 16, 13])

    visible = H.update(
        hidden,
        _frame(turn=2, own_army=8, enemy_army=4, opp_total=10, opp_land=3),
    )
    # The reappearing enemy cell is compared with its last observation, not
    # with the zero transmitted while it was in fog.
    assert int(visible.enemy_army_deltas[0, 1, 1]) == 0
    reappeared = _frame(turn=3, own_army=8, enemy_army=4, opp_total=7, opp_land=3)
    reappeared = reappeared._replace(
        army_grid=reappeared.army_grid.at[1, 1].set(6)
    )
    visible = H.update(hidden, reappeared)
    assert int(visible.enemy_army_deltas[0, 1, 1]) == -3
    # The previous visible transition shifted to channel one.
    assert int(visible.enemy_army_deltas[1, 2, 2]) == -3


def test_reset_or_update_resets_selected_batched_lanes_exactly():
    initial = _stack(_frame(), _frame())
    state = H.init_from_frame(initial, _config())
    next_frames = _stack(
        _frame(turn=0, own_army=20, opp_total=99, opp_land=8),
        _frame(turn=1, own_army=8, opp_total=13, opp_land=3),
    )
    result = H.reset_or_update(
        state, next_frames, jnp.asarray([True, False])
    )

    np.testing.assert_array_equal(result.own_army_deltas[0], 0)
    assert int(result.temporal_valid[0].sum()) == 1
    assert int(result.opponent_army[0, -1]) == 99
    assert int(result.own_army_deltas[1, 0, 0, 0]) == 3
    assert int(result.temporal_valid[1].sum()) == 2
    np.testing.assert_array_equal(result.opponent_army[1], [0, 0, 16, 13])


def test_d4_transforms_only_spatial_history_and_is_jittable():
    state = H.update(H.init_from_frame(_frame(), _config()), _frame(turn=1, own_army=8))
    transformed = H.transform_history(state, 1)
    np.testing.assert_array_equal(transformed.opponent_army, state.opponent_army)
    np.testing.assert_array_equal(transformed.opponent_land, state.opponent_land)
    np.testing.assert_array_equal(transformed.temporal_valid, state.temporal_valid)
    restored = H.transform_history(transformed, symmetry.INVERSE[1])
    for before, after in zip(state, restored, strict=True):
        np.testing.assert_array_equal(before, after)

    dynamic = jax.jit(H.transform_history_dynamic)(state, jnp.int32(1))
    for expected, actual in zip(transformed, dynamic, strict=True):
        np.testing.assert_array_equal(expected, actual)


def test_actor_inputs_reuse_legacy_masks_and_keep_coordinates_canonical():
    config = _config()
    frame = _frame()
    memory = init_memory(frame)
    history = H.init_from_frame(frame, config)
    inputs = H.actor_inputs(frame, memory, history, 0, config=config)
    legacy = legacy_features.actor_inputs(frame, memory, 0)

    assert inputs.planes.shape == (31 + 2 + 2 * config.history_size, 21, 21)
    assert inputs.temporal.shape == (2, config.temporal_window)
    np.testing.assert_array_equal(inputs.move_mask8, legacy.move_mask8)
    np.testing.assert_array_equal(inputs.build_mask, legacy.build_mask)
    np.testing.assert_array_equal(inputs.active, legacy.active)
    np.testing.assert_allclose(inputs.planes[31, :3, :3], [[0.0] * 3, [0.05] * 3, [0.1] * 3])
    np.testing.assert_allclose(inputs.planes[32, :3, :3], [[0.0, 0.05, 0.1]] * 3)

    transformed = H.transform_actor_inputs(inputs, 1)
    dynamic = jax.jit(H.transform_actor_inputs_dynamic)(inputs, jnp.int32(1))
    for expected, actual in zip(transformed, dynamic, strict=True):
        np.testing.assert_array_equal(expected, actual)
    np.testing.assert_array_equal(transformed.temporal, inputs.temporal)
    np.testing.assert_array_equal(transformed.temporal_valid, inputs.temporal_valid)

    coordinates = jnp.arange(21, dtype=jnp.float32) / 20.0
    expected_row = jnp.broadcast_to(coordinates[:, None], (21, 21)) * transformed.active
    expected_col = jnp.broadcast_to(coordinates[None, :], (21, 21)) * transformed.active
    np.testing.assert_array_equal(transformed.planes[31], expected_row)
    np.testing.assert_array_equal(transformed.planes[32], expected_col)
