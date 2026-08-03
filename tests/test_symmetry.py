"""D4 transform goldens: planes, coordinates, directions, actions agree.

These pin the geometry the collector (rollout augmentation) and the C++
deployment ensemble both rely on: however a plane moves, coordinates and
direction codes move with it, and every symmetry undoes through INVERSE.
"""
import jax.numpy as jnp
import numpy as np

from training.symmetry import (
    DIR_PERM,
    INVERSE,
    NUM_SYMS,
    transform_action,
    transform_coords,
    transform_plane,
    transformed_dims,
)

_DIR_VECS = ((-1, 0), (1, 0), (0, -1), (0, 1))
H, W = 6, 9  # deliberately rectangular


def test_plane_round_trip():
    rng = np.random.default_rng(0)
    x = jnp.asarray(rng.integers(0, 100, size=(H, W)))
    for s in range(NUM_SYMS):
        y = transform_plane(transform_plane(x, s), INVERSE[s])
        assert y.shape == x.shape
        assert bool(jnp.array_equal(y, x)), f"symmetry {s} round trip failed"


def test_coords_track_plane():
    rng = np.random.default_rng(1)
    for s in range(NUM_SYMS):
        for _ in range(20):
            r, c = int(rng.integers(H)), int(rng.integers(W))
            plane = jnp.zeros((H, W), dtype=jnp.int32).at[r, c].set(1)
            moved = transform_plane(plane, s)
            r2, c2 = transform_coords(r, c, s, H, W)
            assert moved.shape == transformed_dims(s, H, W)
            assert int(moved[r2, c2]) == 1
            assert int(moved.sum()) == 1


def test_directions_track_plane():
    rng = np.random.default_rng(2)
    for s in range(NUM_SYMS):
        for _ in range(20):
            d = int(rng.integers(4))
            dr, dc = _DIR_VECS[d]
            # a source cell whose d-neighbor is in bounds
            r = int(rng.integers(max(0, -dr), H - max(0, dr)))
            c = int(rng.integers(max(0, -dc), W - max(0, dc)))
            nr, nc = r + dr, c + dc

            r2, c2 = transform_coords(r, c, s, H, W)
            n2 = transform_coords(nr, nc, s, H, W)
            dr2, dc2 = _DIR_VECS[DIR_PERM[s][d]]
            assert n2 == (r2 + dr2, c2 + dc2), f"symmetry {s} direction {d}"


def test_action_round_trip():
    rng = np.random.default_rng(3)
    for s in range(NUM_SYMS):
        h2, w2 = transformed_dims(s, H, W)
        for _ in range(10):
            a = jnp.array(
                [0, int(rng.integers(H)), int(rng.integers(W)), int(rng.integers(4)), int(rng.integers(2))],
                dtype=jnp.int32,
            )
            b = transform_action(transform_action(a, s, H, W), INVERSE[s], h2, w2)
            assert bool(jnp.array_equal(a, b)), f"symmetry {s} action round trip"
