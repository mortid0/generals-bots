"""Acceptance tests for the wire-only Stage 11 tactical boundary."""

import jax
import jax.numpy as jnp
import numpy as np

from training import deployment as D
from training import memory as M
from training import tactical as T
from training import wire as W


PASS = jnp.asarray([1, 0, 0, 0, 0], dtype=jnp.int32)


def _frame(
    types,
    owners,
    armies,
    *,
    turn=0,
    my_land=2,
    my_army=3,
    opp_land=1,
    opp_army=1,
):
    return W.WireFrame(
        type_grid=jnp.asarray(types, dtype=jnp.int32),
        owner_grid=jnp.asarray(owners, dtype=jnp.int32),
        army_grid=jnp.asarray(armies, dtype=jnp.int32),
        turn=jnp.int32(turn),
        my_land=jnp.int32(my_land),
        my_army=jnp.int32(my_army),
        opp_land=jnp.int32(opp_land),
        opp_army=jnp.int32(opp_army),
    )


def _contact_frame(turn=800):
    types = np.full((5, 5), W.TYPE_PLAIN, dtype=np.int32)
    owners = np.zeros((5, 5), dtype=np.int32)
    armies = np.zeros((5, 5), dtype=np.int32)
    types[2, 2] = W.TYPE_GENERAL
    owners[2, 2] = W.OWNER_ME
    armies[2, 2] = 7
    owners[2, 3] = W.OWNER_ME
    armies[2, 3] = 2
    types[2, 4] = W.TYPE_GENERAL
    owners[2, 4] = W.OWNER_OPP
    armies[2, 4] = 50
    return _frame(
        types,
        owners,
        armies,
        turn=turn,
        my_land=2,
        my_army=9,
        opp_army=50,
    )


def _memory_after_contact(frame):
    initial = frame._replace(turn=jnp.int32(0))
    return M.update(M.init_from_frame(initial), frame)


def test_adapter_version_and_absolute_seat_mapping_are_frozen():
    assert D.DEPLOYMENT_TACTICAL_ADAPTER_VERSION == 1
    frame = _contact_frame()
    memory = _memory_after_contact(frame)

    as_zero = D.wire_tactical_state(frame, memory, 0)
    as_one = D.wire_tactical_state(frame, memory, 1)
    np.testing.assert_array_equal(as_zero.ownership[0], frame.owner_grid == W.OWNER_ME)
    np.testing.assert_array_equal(as_zero.ownership[1], frame.owner_grid == W.OWNER_OPP)
    np.testing.assert_array_equal(as_one.ownership[1], frame.owner_grid == W.OWNER_ME)
    np.testing.assert_array_equal(as_one.ownership[0], frame.owner_grid == W.OWNER_OPP)
    np.testing.assert_array_equal(as_zero.general_positions[0], [2, 2])
    np.testing.assert_array_equal(as_zero.general_positions[1], [2, 4])
    np.testing.assert_array_equal(as_one.general_positions[1], [2, 2])
    np.testing.assert_array_equal(as_one.general_positions[0], [2, 4])


def test_wire_resolver_takes_known_deathtouch_finish():
    frame = _contact_frame(turn=T.DEATHTOUCH_TURN)
    memory = _memory_after_contact(frame)
    decision = D.resolve_wire_tactical_action(frame, memory, 0, PASS)

    assert bool(decision.engaged)
    assert bool(decision.overrode_fallback)
    assert int(decision.worst_outcome) == T.WIN
    np.testing.assert_array_equal(
        decision.action,
        np.asarray([0, 2, 3, 3, 0], dtype=np.int32),
    )


def test_unknown_hidden_owner_and_army_cannot_change_tactical_decision():
    frame = _contact_frame(turn=T.DEATHTOUCH_TURN)
    # Hide a remote region while preserving the locally visible finish.
    hidden = jnp.zeros((5, 5), dtype=jnp.bool_).at[0, 0].set(True).at[0, 1].set(True)
    frame = frame._replace(
        type_grid=jnp.where(hidden, W.TYPE_FOG, frame.type_grid),
        owner_grid=jnp.where(hidden, W.OWNER_NEUTRAL, frame.owner_grid),
        army_grid=jnp.where(hidden, 0, frame.army_grid),
    )
    memory = _memory_after_contact(frame)
    mutated = memory._replace(
        last_owner=memory.last_owner.at[0, 0].set(W.OWNER_OPP).at[0, 1].set(W.OWNER_ME),
        last_army=memory.last_army.at[0, 0].set(2_000_000).at[0, 1].set(1_000_000),
        turns_since_seen=memory.turns_since_seen.at[0, 0].set(1).at[0, 1].set(9999),
        ever_seen=memory.ever_seen.at[0, 0].set(True).at[0, 1].set(True),
    )

    baseline_state = D.wire_tactical_state(frame, memory, 0)
    mutated_state = D.wire_tactical_state(frame, mutated, 0)
    baseline = D.resolve_wire_tactical_action(frame, memory, 0, PASS)
    changed = D.resolve_wire_tactical_action(frame, mutated, 0, PASS)
    for left, right in zip(
        jax.tree.leaves(baseline_state),
        jax.tree.leaves(mutated_state),
        strict=True,
    ):
        np.testing.assert_array_equal(left, right)
    for left, right in zip(
        jax.tree.leaves(baseline), jax.tree.leaves(changed), strict=True
    ):
        np.testing.assert_array_equal(left, right)


def test_padded_training_shape_respects_exact_active_rectangle():
    exact = _contact_frame(turn=799)
    exact_memory = _memory_after_contact(exact)
    frame = exact._replace(
        type_grid=jnp.pad(exact.type_grid, ((0, 16), (0, 16)), constant_values=W.TYPE_MOUNTAIN),
        owner_grid=jnp.pad(exact.owner_grid, ((0, 16), (0, 16))),
        army_grid=jnp.pad(exact.army_grid, ((0, 16), (0, 16))),
    )
    memory = M.MemoryState(
        initial_mountains=jnp.pad(
            exact_memory.initial_mountains,
            ((0, 16), (0, 16)),
            constant_values=True,
        ),
        known_castles=jnp.pad(exact_memory.known_castles, ((0, 16), (0, 16))),
        enemy_general=jnp.pad(exact_memory.enemy_general, ((0, 16), (0, 16))),
        last_owner=jnp.pad(exact_memory.last_owner, ((0, 16), (0, 16))),
        last_army=jnp.pad(exact_memory.last_army, ((0, 16), (0, 16))),
        turns_since_seen=jnp.pad(
            exact_memory.turns_since_seen,
            ((0, 16), (0, 16)),
            constant_values=M.NEVER_SEEN,
        ),
        ever_seen=jnp.pad(exact_memory.ever_seen, ((0, 16), (0, 16))),
    )
    state = D.wire_tactical_state(frame, memory, 0, grid_dims=(5, 5))
    known = D.visible_known_mask(frame, (5, 5))

    assert state.armies.shape == (21, 21)
    assert int(known.sum()) == 25
    assert not bool(known[5:, :].any())
    assert not bool(known[:, 5:].any())
    assert not bool(state.passable[5:, :].any())
    assert not bool(state.passable[:, 5:].any())
