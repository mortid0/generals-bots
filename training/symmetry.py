"""D4 board symmetries for planes, coordinates, directions, and actions.

The rules have no preferred direction, so the 8 dihedral symmetries map
games to exactly equivalent games. Convention: symmetry s ∈ [0, 8) is
    s < 4:  rotate 90° counter-clockwise s times (numpy rot90 semantics)
    s ≥ 4:  rotate (s - 4) times, THEN flip left-right (last axis)
Odd rotations swap H and W; everything here is shape-generic.

`s` is a static Python int throughout — collectors that need a traced
symmetry wrap these in lax.switch over the 8 branches.
"""
import jax
import jax.numpy as jnp

from training.memory import MemoryState
from training.wire import WireFrame

NUM_SYMS = 8

# Direction codes, matching the engine: 0=up 1=down 2=left 3=right.
_DIR_VECS = ((-1, 0), (1, 0), (0, -1), (0, 1))


def _rot_vec(v):
    """Direction vector under one CCW plane rotation: (dr, dc) -> (-dc, dr)."""
    return (-v[1], v[0])


def _perm_for(s: int) -> tuple[int, ...]:
    out = []
    for v in _DIR_VECS:
        for _ in range(s % 4):
            v = _rot_vec(v)
        if s >= 4:
            v = (v[0], -v[1])
        out.append(_DIR_VECS.index(v))
    return tuple(out)


# DIR_PERM[s][d] = direction code of d after symmetry s.
DIR_PERM = tuple(_perm_for(s) for s in range(NUM_SYMS))
DIR_PERM_ARR = jnp.array(DIR_PERM, dtype=jnp.int32)  # (8, 4) for traced dirs

# Every reflection (s >= 4) is an involution; rotations invert to 4-k.
INVERSE = tuple(s if s >= 4 else (4 - s) % 4 for s in range(NUM_SYMS))


def transform_plane(x: jnp.ndarray, s: int) -> jnp.ndarray:
    """Apply symmetry s to the last two axes of x."""
    x = jnp.rot90(x, k=s % 4, axes=(-2, -1))
    if s >= 4:
        x = jnp.flip(x, axis=-1)
    return x


def transform_coords(r, c, s: int, H: int, W: int):
    """Map cell (r, c) on an (H, W) board the way transform_plane moves it."""
    h, w = H, W
    for _ in range(s % 4):
        r, c, h, w = w - 1 - c, r, w, h
    if s >= 4:
        c = w - 1 - c
    return r, c


def transformed_dims(s: int, H: int, W: int) -> tuple[int, int]:
    """Board dims after symmetry s ((W, H) for odd rotations)."""
    return (W, H) if s % 2 else (H, W)


def transform_spatial_tree(tree, s: int):
    """Apply symmetry s to spatial leaves while leaving wire scalars fixed.

    Works on WireFrame (grids move, scalars don't) and MemoryState (all
    leaves move), including either type nested anywhere in dicts, tuples, or
    other pytrees. Wire scalars may themselves have two or more batch axes,
    so dimensionality alone cannot identify spatial fields.
    """
    def transform_node(node):
        if isinstance(node, WireFrame):
            return node._replace(
                type_grid=transform_plane(node.type_grid, s),
                owner_grid=transform_plane(node.owner_grid, s),
                army_grid=transform_plane(node.army_grid, s),
            )
        if isinstance(node, MemoryState):
            return jax.tree.map(lambda x: transform_plane(x, s), node)
        return (
            transform_plane(node, s) if getattr(node, "ndim", 0) >= 2 else node
        )

    return jax.tree.map(
        transform_node,
        tree,
        is_leaf=lambda node: isinstance(node, (WireFrame, MemoryState)),
    )


def transform_action(action: jnp.ndarray, s: int, H: int, W: int) -> jnp.ndarray:
    """Apply symmetry s to a [pass, row, col, dir, split] action.

    Coordinates and direction transform unconditionally; for pass actions
    they are meaningless either way, and builds only use the coordinates.
    """
    p, r, c, d, sp = action[0], action[1], action[2], action[3], action[4]
    r2, c2 = transform_coords(r, c, s, H, W)
    d2 = DIR_PERM_ARR[s, d]
    return jnp.stack([p, r2, c2, d2, sp]).astype(action.dtype)
