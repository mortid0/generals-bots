"""Switch-free dynamic D4 and collector reset-memory regression tests."""

from collections import Counter
import itertools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from training import critic as C
from training import memory as M
from training import symmetry as S
from training import wire as W
from training.features import ActorInputs


def _assert_tree_equal(actual, expected):
    def compare(left, right):
        np.testing.assert_array_equal(np.asarray(left), np.asarray(right))

    jax.tree.map(compare, actual, expected)


def _wire_frame(side=5):
    cells = jnp.arange(side * side, dtype=jnp.int32).reshape(side, side)
    return W.WireFrame(
        type_grid=cells % jnp.int32(6),
        owner_grid=(cells // jnp.int32(2)) % jnp.int32(3),
        army_grid=cells * jnp.int32(3) + jnp.int32(1),
        turn=jnp.int32(0),
        my_land=jnp.int32(7),
        my_army=jnp.int32(43),
        opp_land=jnp.int32(9),
        opp_army=jnp.int32(51),
    )


def _typed_spatial_tree(side=5):
    cells = jnp.arange(side * side, dtype=jnp.int32).reshape(side, side)
    frame = _wire_frame(side)
    memory = M.init_from_frame(frame)
    actor = ActorInputs(
        planes=jnp.arange(
            3 * side * side, dtype=jnp.float32
        ).reshape(3, side, side),
        scalars=jnp.array([1.25, -2.5], dtype=jnp.float32),
        move_mask8=(
            jnp.arange(8 * side * side).reshape(8, side, side) % 7 == 0
        ),
        build_mask=cells % 5 == 0,
        active=cells % 3 != 0,
    )
    critic = C.CriticInputs(
        planes=jnp.arange(
            4 * side * side, dtype=jnp.float32
        ).reshape(4, side, side),
        scalars=jnp.array([0.5, 4.0, -3.0], dtype=jnp.float32),
        active=cells % 4 != 0,
    )
    return {
        "frame": frame,
        "memory": memory,
        "actor": actor,
        "critic": critic,
        "raw": jnp.arange(2 * side * side).reshape(2, side, side),
        "scalar": jnp.array([11, 13, 17], dtype=jnp.int32),
    }


def test_dynamic_spatial_tree_matches_static_for_all_typed_leaves_and_symmetries():
    tree = _typed_spatial_tree()
    compiled = jax.jit(S.transform_spatial_tree_dynamic)

    for symmetry in range(S.NUM_SYMS):
        actual = compiled(tree, jnp.int32(symmetry))
        expected = S.transform_spatial_tree(tree, symmetry)
        _assert_tree_equal(actual, expected)


def test_batched_dynamic_transform_matches_distinct_static_lane_symmetries():
    batch_size = S.NUM_SYMS
    one = _typed_spatial_tree()["actor"]
    batch = jax.tree.map(
        lambda value: jnp.stack(
            [value + jnp.asarray(lane, dtype=value.dtype) for lane in range(batch_size)]
        ),
        one,
    )
    symmetries = jnp.arange(S.NUM_SYMS, dtype=jnp.int32)

    actual = jax.jit(
        jax.vmap(S.transform_spatial_tree_dynamic, in_axes=(0, 0))
    )(batch, symmetries)
    expected = jax.tree.map(
        lambda *values: jnp.stack(values),
        *[
            S.transform_spatial_tree(
                jax.tree.map(lambda value: value[lane], batch), lane
            )
            for lane in range(batch_size)
        ],
    )
    _assert_tree_equal(actual, expected)


def _all_canonical_actions(side):
    cells = np.array(list(itertools.product(range(side), repeat=2)), dtype=np.int32)
    builds = np.column_stack(
        (
            np.full((len(cells),), 2, dtype=np.int32),
            cells,
            np.zeros((len(cells), 2), dtype=np.int32),
        )
    )
    moves = np.array(
        [
            (0, row, col, direction, split)
            for row, col in cells
            for direction in range(4)
            for split in range(2)
        ],
        dtype=np.int32,
    )
    dirty_builds = builds.copy()
    dirty_builds[:, 3] = 99
    dirty_builds[:, 4] = 6
    return jnp.asarray(
        np.concatenate(
            (
                np.array([[1, 0, 0, 0, 0]], dtype=np.int32),
                np.array([[1, side + 5, side + 7, 99, 6]], dtype=np.int32),
                builds,
                dirty_builds,
                moves,
            )
        )
    )


@pytest.mark.parametrize(("height", "width"), ((18, 21), (21, 18), (21, 21)))
def test_dynamic_action_matches_static_exhaustively(height, width):
    actions = _all_canonical_actions(min(height, width))
    repeated_actions = jnp.tile(actions, (S.NUM_SYMS, 1))
    symmetries = jnp.repeat(
        jnp.arange(S.NUM_SYMS, dtype=jnp.int32), actions.shape[0]
    )

    transform_many = jax.jit(
        jax.vmap(
            lambda action, symmetry: S.transform_action_dynamic(
                action, symmetry, height, width
            )
        )
    )
    actual = transform_many(repeated_actions, symmetries)
    expected = jnp.concatenate(
        [
            jax.vmap(
                lambda action, symmetry=symmetry: S.transform_action(
                    action, symmetry, height, width
                )
            )(actions)
            for symmetry in range(S.NUM_SYMS)
        ]
    )
    np.testing.assert_array_equal(actual, expected)

    inverse_symmetries = S.INVERSE_ARR[symmetries]
    actual_inverse = transform_many(repeated_actions, inverse_symmetries)
    expected_inverse = jnp.concatenate(
        [
            jax.vmap(
                lambda action, symmetry=S.INVERSE[symmetry]: S.transform_action(
                    action, symmetry, height, width
                )
            )(actions)
            for symmetry in range(S.NUM_SYMS)
        ]
    )
    np.testing.assert_array_equal(actual_inverse, expected_inverse)


def _primitive_counts(closed_jaxpr):
    counts = Counter()

    def walk(value):
        if hasattr(value, "jaxpr") and not hasattr(value, "eqns"):
            walk(value.jaxpr)
        elif hasattr(value, "eqns"):
            for equation in value.eqns:
                counts[equation.primitive.name] += 1
                for nested in equation.params.values():
                    walk(nested)
        elif isinstance(value, dict):
            for nested in value.values():
                walk(nested)
        elif isinstance(value, (tuple, list)):
            for nested in value:
                walk(nested)

    walk(closed_jaxpr)
    return counts


def test_batched_dynamic_plane_jaxpr_has_gathers_not_eight_d4_branches():
    planes = jnp.zeros((8, 4, 21, 21), dtype=jnp.float32)
    symmetries = jnp.arange(S.NUM_SYMS, dtype=jnp.int32)
    traced = jax.make_jaxpr(
        lambda values, selectors: jax.vmap(S.transform_plane_dynamic)(
            values, selectors
        )
    )(planes, symmetries)
    counts = _primitive_counts(traced)

    assert counts["gather"] == 2
    assert counts["rev"] == 0
    assert counts["transpose"] == 0
    assert counts["cond"] == 0
    assert counts["select_n"] == 0


def _batched_frames(turns):
    batch_size, players = turns.shape
    side = 4
    cells = jnp.arange(
        batch_size * players * side * side, dtype=jnp.int32
    ).reshape(batch_size, players, side, side)
    return W.WireFrame(
        type_grid=(cells + turns[..., None, None]) % jnp.int32(6),
        owner_grid=(cells // jnp.int32(3)) % jnp.int32(3),
        army_grid=cells + jnp.int32(2),
        turn=turns,
        my_land=turns + jnp.int32(5),
        my_army=turns + jnp.int32(20),
        opp_land=turns + jnp.int32(7),
        opp_army=turns + jnp.int32(25),
    )


def test_direct_fresh_memory_keeps_reset_lanes_fresh_and_updates_ongoing_lanes():
    initial = _batched_frames(jnp.zeros((2, 2), dtype=jnp.int32))
    current = M.update(
        M.init_from_frame(initial),
        _batched_frames(jnp.ones((2, 2), dtype=jnp.int32)),
    )
    next_frames = _batched_frames(
        jnp.array([[0, 0], [2, 2]], dtype=jnp.int32)
    )
    reset_players = jnp.array(
        [[True, True], [False, False]], dtype=jnp.bool_
    )

    @jax.jit
    def reset_or_update(current_memories, observations, reset_mask):
        fresh = M.init_from_frame(observations)
        return M.reset_or_update(
            fresh, current_memories, observations, reset_mask
        )

    actual = reset_or_update(current, next_frames, reset_players)
    fresh = M.init_from_frame(
        jax.tree.map(lambda value: value[0], next_frames)
    )
    updated = M.update(
        jax.tree.map(lambda value: value[1], current),
        jax.tree.map(lambda value: value[1], next_frames),
    )
    expected = jax.tree.map(
        lambda fresh_value, updated_value: jnp.stack(
            (fresh_value, updated_value)
        ),
        fresh,
        updated,
    )
    _assert_tree_equal(actual, expected)


def test_dynamic_transform_validation_is_shape_and_dtype_explicit():
    with pytest.raises(ValueError, match="square"):
        S.transform_plane_dynamic(jnp.zeros((4, 5)), jnp.int32(0))
    with pytest.raises(ValueError, match="scalar"):
        S.transform_plane_dynamic(jnp.zeros((5, 5)), jnp.zeros((1,), jnp.int32))
    with pytest.raises(TypeError, match="integer"):
        S.transform_plane_dynamic(jnp.zeros((5, 5)), jnp.float32(0))
