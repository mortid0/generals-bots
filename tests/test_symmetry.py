"""Exhaustive D4 contract tests for rectangular and padded actor tensors."""

import jax.numpy as jnp
import numpy as np
import pytest

from training.features import ActorInputs
from training.symmetry import (
    DIR_PERM,
    INVERSE,
    NUM_SYMS,
    inverse_transform_conditional_log_probs,
    transform_action,
    transform_conditional_log_probs,
    transform_coords,
    transform_move_channels,
    transform_move_mask,
    transform_plane,
    transform_spatial_tree,
    transformed_dims,
)

_DIR_VECS = ((-1, 0), (1, 0), (0, -1), (0, 1))
_RECTS = ((18, 21), (21, 18))
_TENSOR_DIMS = _RECTS + ((21, 21),)
_PASS = np.array([1, 0, 0, 0, 0], dtype=np.int32)


def _plane_oracle(x: np.ndarray, s: int) -> np.ndarray:
    out = np.rot90(x, k=s % 4, axes=(-2, -1))
    return np.flip(out, axis=-1) if s >= 4 else out


def _move_channels_oracle(x: np.ndarray, s: int) -> np.ndarray:
    spatial = _plane_oracle(x, s)
    out = np.empty_like(spatial)
    for old_channel in range(x.shape[-3]):
        split_offset, old_direction = divmod(old_channel, 4)
        new_channel = 4 * split_offset + DIR_PERM[s][old_direction]
        out[..., new_channel, :, :] = spatial[..., old_channel, :, :]
    return out


@pytest.mark.parametrize(("H", "W"), _RECTS)
def test_planes_and_coords_exact_rectangles(H, W):
    """Every cell agrees with NumPy geometry on both required rectangles."""
    x = np.arange(H * W, dtype=np.int32).reshape(H, W)
    for s in range(NUM_SYMS):
        moved = np.asarray(transform_plane(jnp.asarray(x), s))
        expected = _plane_oracle(x, s)
        np.testing.assert_array_equal(moved, expected)
        assert moved.shape == transformed_dims(s, H, W)

        for r in range(H):
            for c in range(W):
                r2, c2 = transform_coords(r, c, s, H, W)
                assert moved[r2, c2] == x[r, c]

        restored = transform_plane(jnp.asarray(moved), INVERSE[s])
        np.testing.assert_array_equal(restored, x)


@pytest.mark.parametrize(("H", "W"), _RECTS)
def test_directions_track_exact_rectangles(H, W):
    """Every in-bounds directed edge maps to the declared direction code."""
    for s in range(NUM_SYMS):
        for d, (dr, dc) in enumerate(_DIR_VECS):
            for r in range(max(0, -dr), H - max(0, dr)):
                for c in range(max(0, -dc), W - max(0, dc)):
                    r2, c2 = transform_coords(r, c, s, H, W)
                    n2 = transform_coords(r + dr, c + dc, s, H, W)
                    dr2, dc2 = _DIR_VECS[DIR_PERM[s][d]]
                    assert n2 == (r2 + dr2, c2 + dc2)


@pytest.mark.parametrize(("H", "W"), _TENSOR_DIMS)
@pytest.mark.parametrize("n_channels", (4, 8))
def test_move_channels_exact_and_round_trip(H, W, n_channels):
    """Leading axes, direction channels, split groups, and cells all move."""
    x = np.arange(2 * n_channels * H * W, dtype=np.int32).reshape(
        2, n_channels, H, W
    )
    for s in range(NUM_SYMS):
        moved = transform_move_channels(jnp.asarray(x), s)
        np.testing.assert_array_equal(moved, _move_channels_oracle(x, s))
        restored = transform_move_channels(moved, INVERSE[s])
        np.testing.assert_array_equal(restored, x)


@pytest.mark.parametrize(("H", "W"), _TENSOR_DIMS)
def test_direction_last_move_masks_exact_and_round_trip(H, W):
    """The policy legality layout (..., H, W, 4) uses the same edge map."""
    values = np.arange(2 * H * W * 4).reshape(2, H, W, 4)
    mask = (values % 7 == 0) | (values % 11 == 0)
    channels = np.moveaxis(mask, -1, -3)
    for s in range(NUM_SYMS):
        moved = transform_move_mask(jnp.asarray(mask), s)
        expected = np.moveaxis(_move_channels_oracle(channels, s), -3, -1)
        np.testing.assert_array_equal(moved, expected)
        restored = transform_move_mask(moved, INVERSE[s])
        np.testing.assert_array_equal(restored, mask)


@pytest.mark.parametrize(("H", "W"), _TENSOR_DIMS)
def test_flat_conditional_log_probs_exact_and_inverse(H, W):
    """Flat channel-major move/build heads are permuted, never renormalized."""
    move = np.arange(2 * 8 * H * W, dtype=np.float32).reshape(2, 8 * H * W)
    move = -move / np.float32(17.0)
    build = np.arange(2 * H * W, dtype=np.float32).reshape(2, H * W)
    build = -build / np.float32(13.0)
    move[:, ::19] = -np.inf
    build[:, ::23] = -np.inf

    for s in range(NUM_SYMS):
        h2, w2 = transformed_dims(s, H, W)
        moved_move, moved_build = transform_conditional_log_probs(
            jnp.asarray(move), jnp.asarray(build), s, H, W
        )
        expected_move = _move_channels_oracle(move.reshape(2, 8, H, W), s)
        expected_build = _plane_oracle(build.reshape(2, H, W), s)
        np.testing.assert_array_equal(
            moved_move, expected_move.reshape(2, 8 * h2 * w2)
        )
        np.testing.assert_array_equal(moved_build, expected_build.reshape(2, h2 * w2))

        restored_move, restored_build = inverse_transform_conditional_log_probs(
            moved_move, moved_build, s, H, W
        )
        np.testing.assert_array_equal(restored_move, move)
        np.testing.assert_array_equal(restored_build, build)


@pytest.mark.parametrize(("H", "W"), _RECTS)
def test_canonical_move_build_pass_actions(H, W):
    coords = ((0, 0), (0, W - 1), (H - 1, 0), (H - 1, W - 1), (H // 2, W // 2))
    for s in range(NUM_SYMS):
        h2, w2 = transformed_dims(s, H, W)
        np.testing.assert_array_equal(transform_action(jnp.asarray(_PASS), s, H, W), _PASS)
        # Even non-canonical aliases normalize instead of indexing garbage dir.
        dirty_pass = jnp.array([1, H + 5, W + 7, 99, 6], dtype=jnp.int32)
        np.testing.assert_array_equal(transform_action(dirty_pass, s, H, W), _PASS)

        for r, c in coords:
            r2, c2 = transform_coords(r, c, s, H, W)
            build = jnp.array([2, r, c, 0, 0], dtype=jnp.int32)
            moved_build = transform_action(build, s, H, W)
            np.testing.assert_array_equal(moved_build, [2, r2, c2, 0, 0])
            dirty_build = jnp.array([2, r, c, 99, 6], dtype=jnp.int32)
            np.testing.assert_array_equal(
                transform_action(dirty_build, s, H, W), moved_build
            )
            np.testing.assert_array_equal(
                transform_action(moved_build, INVERSE[s], h2, w2), build
            )

            for d in range(4):
                for split in range(2):
                    move = jnp.array([0, r, c, d, split], dtype=jnp.int32)
                    moved_move = transform_action(move, s, H, W)
                    np.testing.assert_array_equal(
                        moved_move, [0, r2, c2, DIR_PERM[s][d], split]
                    )
                    np.testing.assert_array_equal(
                        transform_action(moved_move, INVERSE[s], h2, w2), move
                    )


@pytest.mark.parametrize(("active_h", "active_w"), _RECTS)
def test_padded_active_masks_and_physical_coordinate_trap(active_h, active_w):
    """D4 uses the full 21x21 canvas, never the smaller active dimensions."""
    physical_h = physical_w = 21
    active = np.zeros((physical_h, physical_w), dtype=np.bool_)
    active[:active_h, :active_w] = True
    r, c = active_h - 1, active_w - 1

    for s in range(NUM_SYMS):
        moved_active = transform_plane(jnp.asarray(active), s)
        assert moved_active.shape == (physical_h, physical_w)
        assert int(moved_active.sum()) == active_h * active_w
        np.testing.assert_array_equal(
            transform_plane(moved_active, INVERSE[s]), active
        )

        move = jnp.array([0, r, c, 3, 1], dtype=jnp.int32)
        moved_move = transform_action(move, s, physical_h, physical_w)
        r2, c2 = transform_coords(r, c, s, physical_h, physical_w)
        assert bool(moved_active[r2, c2])
        np.testing.assert_array_equal(
            moved_move, [0, r2, c2, DIR_PERM[s][3], 1]
        )
        np.testing.assert_array_equal(
            transform_action(moved_move, INVERSE[s], physical_h, physical_w), move
        )

    # A 180-degree turn exposes the classic bug: using active H/W incorrectly
    # packs the transformed rectangle back against the edge of the canvas.
    full_coords = transform_coords(r, c, 2, physical_h, physical_w)
    active_coords = transform_coords(r, c, 2, active_h, active_w)
    assert full_coords != active_coords
    padded_action = transform_action(
        jnp.array([2, r, c, 0, 0], dtype=jnp.int32),
        2,
        physical_h,
        physical_w,
    )
    np.testing.assert_array_equal(padded_action[1:3], full_coords)


@pytest.mark.parametrize(("active_h", "active_w"), _RECTS)
def test_actor_inputs_field_aware_padded_round_trip(active_h, active_w):
    """Typed actor inputs permute move channels without touching scalars."""
    H = W = 21
    active = np.zeros((H, W), dtype=np.bool_)
    active[:active_h, :active_w] = True

    plane_values = np.arange(3 * H * W, dtype=np.float32).reshape(3, H, W)
    planes = np.where(active[None], plane_values, np.float32(0.0))
    mask_values = np.arange(8 * H * W, dtype=np.int32).reshape(8, H, W)
    move_mask8 = active[None] & ((mask_values % 13 == 0) | (mask_values % 17 == 0))
    build_mask = active & (np.arange(H * W).reshape(H, W) % 9 == 0)
    scalars = np.array([0.125, -2.0, 7.5], dtype=np.float32)
    inputs = ActorInputs(
        planes=jnp.asarray(planes),
        scalars=jnp.asarray(scalars),
        move_mask8=jnp.asarray(move_mask8),
        build_mask=jnp.asarray(build_mask),
        active=jnp.asarray(active),
    )

    for s in range(NUM_SYMS):
        moved = transform_spatial_tree(inputs, s)
        assert isinstance(moved, ActorInputs)
        np.testing.assert_array_equal(moved.planes, _plane_oracle(planes, s))
        np.testing.assert_array_equal(
            moved.move_mask8, _move_channels_oracle(move_mask8, s)
        )
        np.testing.assert_array_equal(moved.build_mask, _plane_oracle(build_mask, s))
        np.testing.assert_array_equal(moved.active, _plane_oracle(active, s))
        np.testing.assert_array_equal(moved.scalars, scalars)

        moved_active = np.asarray(moved.active)
        assert not np.asarray(moved.planes)[:, ~moved_active].any()
        assert not np.asarray(moved.move_mask8)[:, ~moved_active].any()
        assert not np.asarray(moved.build_mask)[~moved_active].any()

        restored = transform_spatial_tree(moved, INVERSE[s])
        for field in ActorInputs._fields:
            np.testing.assert_array_equal(getattr(restored, field), getattr(inputs, field))


@pytest.mark.parametrize("bad_s", (-1, 8, True, 1.0))
def test_symmetry_selector_must_be_static_and_in_range(bad_s):
    error = TypeError if type(bad_s) is not int else ValueError
    with pytest.raises(error):
        transform_plane(jnp.zeros((18, 21)), bad_s)
    with pytest.raises(error):
        transform_move_channels(jnp.zeros((8, 18, 21)), bad_s)
    with pytest.raises(error):
        transform_action(jnp.array([1, 0, 0, 0, 0]), bad_s, 18, 21)


def test_static_array_selector_and_head_shape_validation():
    with pytest.raises(TypeError):
        transform_plane(jnp.zeros((18, 21)), jnp.int32(0))
    with pytest.raises(ValueError):
        transform_move_channels(jnp.zeros((5, 18, 21)), 0)
    with pytest.raises(ValueError):
        transform_move_mask(jnp.zeros((18, 21, 8)), 0)
    with pytest.raises(ValueError):
        transform_conditional_log_probs(
            jnp.zeros((8 * 18 * 21 - 1,)), jnp.zeros((18 * 21,)), 0, 18, 21
        )
