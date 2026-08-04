"""D4 board symmetries for planes, coordinates, directions, and actions.

The rules have no preferred direction, so the 8 dihedral symmetries map
games to exactly equivalent games. Convention: symmetry s ∈ [0, 8) is
    s < 4:  rotate 90° counter-clockwise s times (numpy rot90 semantics)
    s ≥ 4:  rotate (s - 4) times, THEN flip left-right (last axis)
Odd rotations swap H and W; everything here is shape-generic.

The original helpers take a static Python ``s`` and remain shape-generic.
Collectors use the separate ``*_dynamic`` helpers for traced selectors on
their square deployment canvas.  Those helpers gather through precomputed D4
permutations, so batching different symmetries does not materialize all eight
flip/transpose branches.
"""
from functools import lru_cache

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
INVERSE_ARR = jnp.array(INVERSE, dtype=jnp.int32)


def _validate_symmetry(s: int) -> None:
    """Require the static Python symmetry selector used by all D4 helpers."""
    if type(s) is not int:  # bools, arrays, and tracers are not static selectors.
        raise TypeError("s must be a static Python int in [0, 7]")
    if not 0 <= s < NUM_SYMS:
        raise ValueError("s must be in [0, 7]")


def _validate_dims(H: int, W: int) -> None:
    if type(H) is not int or type(W) is not int:
        raise TypeError("H and W must be static Python ints")
    if H <= 0 or W <= 0:
        raise ValueError("H and W must be positive")


def transform_plane(x: jnp.ndarray, s: int) -> jnp.ndarray:
    """Apply symmetry s to the last two axes of x."""
    _validate_symmetry(s)
    if getattr(x, "ndim", 0) < 2:
        raise ValueError("plane must have at least two dimensions")
    x = jnp.rot90(x, k=s % 4, axes=(-2, -1))
    if s >= 4:
        x = jnp.flip(x, axis=-1)
    return x


def transform_coords(r, c, s: int, H: int, W: int):
    """Map cell (r, c) on an (H, W) board the way transform_plane moves it."""
    _validate_symmetry(s)
    _validate_dims(H, W)
    h, w = H, W
    for _ in range(s % 4):
        r, c, h, w = w - 1 - c, r, w, h
    if s >= 4:
        c = w - 1 - c
    return r, c


def _normalize_dynamic_symmetry(s) -> jnp.ndarray:
    """Return a scalar integer selector without inspecting its device value."""
    s = jnp.asarray(s)
    if s.shape != ():
        raise ValueError("dynamic symmetry selector must be a scalar")
    if not jnp.issubdtype(s.dtype, jnp.integer):
        raise TypeError("dynamic symmetry selector must have integer dtype")
    return s


@lru_cache(maxsize=None)
def _square_plane_gather_data(side: int) -> tuple[tuple[int, ...], ...]:
    """Host-constant output-to-input permutations for a square plane."""
    if type(side) is not int or side <= 0:
        raise ValueError("square side must be a positive Python int")
    permutations = []
    for symmetry in range(NUM_SYMS):
        output_to_input = [0] * (side * side)
        for row in range(side):
            for col in range(side):
                moved_row, moved_col = transform_coords(
                    row, col, symmetry, side, side
                )
                output_to_input[moved_row * side + moved_col] = row * side + col
        permutations.append(tuple(output_to_input))
    return tuple(permutations)


@lru_cache(maxsize=None)
def _square_move_gather_data(
    side: int, n_channels: int
) -> tuple[tuple[int, ...], ...]:
    """Combined direction/spatial permutations for 4/8-channel tensors."""
    if n_channels not in (4, 8):
        raise ValueError("move channel axis must have length 4 or 8")
    plane_size = side * side
    permutations = []
    for symmetry in range(NUM_SYMS):
        output_to_input = [0] * (n_channels * plane_size)
        for old_channel in range(n_channels):
            split_offset, old_direction = divmod(old_channel, 4)
            new_channel = 4 * split_offset + DIR_PERM[symmetry][old_direction]
            for row in range(side):
                for col in range(side):
                    moved_row, moved_col = transform_coords(
                        row, col, symmetry, side, side
                    )
                    output_index = (
                        new_channel * plane_size + moved_row * side + moved_col
                    )
                    input_index = old_channel * plane_size + row * side + col
                    output_to_input[output_index] = input_index
        permutations.append(tuple(output_to_input))
    return tuple(permutations)


def transform_plane_dynamic(x: jnp.ndarray, s) -> jnp.ndarray:
    """Apply a traced D4 selector to the last two axes of a square tensor.

    A dynamic selector cannot change an array's static shape, so this API is
    deliberately square-only.  The collector's actor and critic canvases are
    both 21x21.  Static rectangular transforms continue to use
    :func:`transform_plane`.
    """
    if getattr(x, "ndim", 0) < 2:
        raise ValueError("plane must have at least two dimensions")
    height, width = x.shape[-2:]
    if height != width:
        raise ValueError(
            "dynamic D4 transforms require square spatial axes; "
            f"got {(height, width)}"
        )
    symmetry = _normalize_dynamic_symmetry(s)
    gather_indices = jnp.take(
        jnp.asarray(_square_plane_gather_data(height), dtype=jnp.int32),
        symmetry,
        axis=0,
        mode="clip",
    )
    leading_shape = x.shape[:-2]
    flattened = x.reshape(leading_shape + (height * width,))
    return jnp.take(
        flattened, gather_indices, axis=-1, mode="clip"
    ).reshape(x.shape)


def transform_move_channels_dynamic(x: jnp.ndarray, s) -> jnp.ndarray:
    """Dynamically transform square 4/8-channel tensors with one data gather."""
    if getattr(x, "ndim", 0) < 3:
        raise ValueError("move channels must have shape (..., 4 or 8, H, W)")
    n_channels = x.shape[-3]
    if n_channels not in (4, 8):
        raise ValueError("move channel axis must have length 4 or 8")
    height, width = x.shape[-2:]
    if height != width:
        raise ValueError(
            "dynamic D4 transforms require square spatial axes; "
            f"got {(height, width)}"
        )
    symmetry = _normalize_dynamic_symmetry(s)
    gather_indices = jnp.take(
        jnp.asarray(
            _square_move_gather_data(height, n_channels), dtype=jnp.int32
        ),
        symmetry,
        axis=0,
        mode="clip",
    )
    leading_shape = x.shape[:-3]
    flattened_size = n_channels * height * width
    flattened = x.reshape(leading_shape + (flattened_size,))
    return jnp.take(
        flattened, gather_indices, axis=-1, mode="clip"
    ).reshape(x.shape)


def transformed_dims(s: int, H: int, W: int) -> tuple[int, int]:
    """Board dims after symmetry s ((W, H) for odd rotations)."""
    _validate_symmetry(s)
    _validate_dims(H, W)
    return (W, H) if s % 2 else (H, W)


def transform_move_channels(x: jnp.ndarray, s: int) -> jnp.ndarray:
    """Transform direction-bearing channel-first spatial tensors.

    ``x`` has shape ``(..., 4, H, W)`` or ``(..., 8, H, W)``. Four-channel
    tensors contain one channel per engine direction. Eight-channel tensors
    contain the four full-move directions followed by their four half-move
    twins. Spatial cells and directions transform together; the full/half
    group is preserved.
    """
    _validate_symmetry(s)
    if getattr(x, "ndim", 0) < 3:
        raise ValueError("move channels must have shape (..., 4 or 8, H, W)")
    n_channels = x.shape[-3]
    if n_channels not in (4, 8):
        raise ValueError("move channel axis must have length 4 or 8")

    # DIR_PERM maps old direction -> new direction. jnp.take constructs the
    # output, so it needs the inverse mapping: old direction for each new one.
    old_for_new = [0] * 4
    for old_direction, new_direction in enumerate(DIR_PERM[s]):
        old_for_new[new_direction] = old_direction
    channel_order = tuple(
        old_direction + split_offset
        for split_offset in range(0, n_channels, 4)
        for old_direction in old_for_new
    )
    return jnp.take(
        transform_plane(x, s),
        jnp.asarray(channel_order, dtype=jnp.int32),
        axis=-3,
    )


def transform_move_mask(mask: jnp.ndarray, s: int) -> jnp.ndarray:
    """Transform a direction-last legality mask of shape ``(..., H, W, 4)``."""
    _validate_symmetry(s)
    if getattr(mask, "ndim", 0) < 3 or mask.shape[-1] != 4:
        raise ValueError("move mask must have shape (..., H, W, 4)")
    channel_first = jnp.moveaxis(mask, -1, -3)
    return jnp.moveaxis(transform_move_channels(channel_first, s), -3, -1)


def transform_conditional_log_probs(
    move_site_logp: jnp.ndarray,
    build_site_logp: jnp.ndarray,
    s: int,
    H: int,
    W: int,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Transform flattened conditional policy heads into symmetry ``s``.

    The move flattening order is ``(..., 8, H, W)`` in channel-major order;
    the build order is row-major ``(..., H, W)``. Leading dimensions are
    preserved. ``H`` and ``W`` are the physical dimensions of the input
    tensors, including padding when the actor operates on a padded canvas.
    Type probabilities are deliberately not accepted here because D4 does
    not permute the move/build/pass type head.
    """
    _validate_symmetry(s)
    _validate_dims(H, W)
    if getattr(move_site_logp, "ndim", 0) < 1:
        raise ValueError("move_site_logp must have a flat trailing axis")
    if getattr(build_site_logp, "ndim", 0) < 1:
        raise ValueError("build_site_logp must have a flat trailing axis")
    if move_site_logp.shape[-1] != 8 * H * W:
        raise ValueError("move_site_logp trailing axis must have length 8*H*W")
    if build_site_logp.shape[-1] != H * W:
        raise ValueError("build_site_logp trailing axis must have length H*W")

    h2, w2 = transformed_dims(s, H, W)
    move_shape = move_site_logp.shape[:-1]
    build_shape = build_site_logp.shape[:-1]
    move = move_site_logp.reshape(move_shape + (8, H, W))
    build = build_site_logp.reshape(build_shape + (H, W))
    move2 = transform_move_channels(move, s).reshape(move_shape + (8 * h2 * w2,))
    build2 = transform_plane(build, s).reshape(build_shape + (h2 * w2,))
    return move2, build2


def inverse_transform_conditional_log_probs(
    move_site_logp: jnp.ndarray,
    build_site_logp: jnp.ndarray,
    s: int,
    H: int,
    W: int,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Undo ``s`` on flat heads; ``H, W`` are the original physical dims."""
    _validate_symmetry(s)
    _validate_dims(H, W)
    h2, w2 = transformed_dims(s, H, W)
    return transform_conditional_log_probs(
        move_site_logp,
        build_site_logp,
        INVERSE[s],
        h2,
        w2,
    )


def transform_spatial_tree(tree, s: int):
    """Apply symmetry s to spatial leaves while leaving wire scalars fixed.

    Works on WireFrame (grids move, scalars don't), MemoryState (all leaves
    move), ActorInputs (planes/build/active move, move-mask directions also
    permute, scalars don't), and CriticInputs (planes/active move, scalars
    don't), including these types nested anywhere in other pytrees. Typed
    scalars may themselves have two or more batch axes, so dimensionality
    alone cannot identify spatial fields.
    """
    _validate_symmetry(s)

    # Local import keeps the low-level wire/memory symmetry module safe from
    # import cycles if feature construction itself imports a D4 helper.
    from training.critic import CriticInputs
    from training.features import ActorInputs

    typed_leaves = (WireFrame, MemoryState, ActorInputs, CriticInputs)

    def transform_node(node):
        if isinstance(node, WireFrame):
            return node._replace(
                type_grid=transform_plane(node.type_grid, s),
                owner_grid=transform_plane(node.owner_grid, s),
                army_grid=transform_plane(node.army_grid, s),
            )
        if isinstance(node, MemoryState):
            return jax.tree.map(lambda x: transform_plane(x, s), node)
        if isinstance(node, ActorInputs):
            return node._replace(
                planes=transform_plane(node.planes, s),
                scalars=node.scalars,
                move_mask8=transform_move_channels(node.move_mask8, s),
                build_mask=transform_plane(node.build_mask, s),
                active=transform_plane(node.active, s),
            )
        if isinstance(node, CriticInputs):
            return node._replace(
                planes=transform_plane(node.planes, s),
                scalars=node.scalars,
                active=transform_plane(node.active, s),
            )
        return (
            transform_plane(node, s) if getattr(node, "ndim", 0) >= 2 else node
        )

    return jax.tree.map(
        transform_node,
        tree,
        is_leaf=lambda node: isinstance(node, typed_leaves),
    )


def transform_spatial_tree_dynamic(tree, s):
    """Apply a traced D4 selector to square spatial leaves in the tree.

    This mirrors transform_spatial_tree field-for-field while each transformed
    leaf uses one output-to-input data gather. Scalar fields are unchanged.
    """
    symmetry = _normalize_dynamic_symmetry(s)

    from training.critic import CriticInputs
    from training.features import ActorInputs

    typed_leaves = (WireFrame, MemoryState, ActorInputs, CriticInputs)

    def transform_node(node):
        if isinstance(node, WireFrame):
            return node._replace(
                type_grid=transform_plane_dynamic(node.type_grid, symmetry),
                owner_grid=transform_plane_dynamic(node.owner_grid, symmetry),
                army_grid=transform_plane_dynamic(node.army_grid, symmetry),
            )
        if isinstance(node, MemoryState):
            return jax.tree.map(
                lambda x: transform_plane_dynamic(x, symmetry), node
            )
        if isinstance(node, ActorInputs):
            return node._replace(
                planes=transform_plane_dynamic(node.planes, symmetry),
                scalars=node.scalars,
                move_mask8=transform_move_channels_dynamic(
                    node.move_mask8, symmetry
                ),
                build_mask=transform_plane_dynamic(node.build_mask, symmetry),
                active=transform_plane_dynamic(node.active, symmetry),
            )
        if isinstance(node, CriticInputs):
            return node._replace(
                planes=transform_plane_dynamic(node.planes, symmetry),
                scalars=node.scalars,
                active=transform_plane_dynamic(node.active, symmetry),
            )
        return (
            transform_plane_dynamic(node, symmetry)
            if getattr(node, "ndim", 0) >= 2
            else node
        )

    return jax.tree.map(
        transform_node,
        tree,
        is_leaf=lambda node: isinstance(node, typed_leaves),
    )


def transform_action(action: jnp.ndarray, s: int, H: int, W: int) -> jnp.ndarray:
    """Apply symmetry s to a [pass, row, col, dir, split] action.

    ``H`` and ``W`` are the physical tensor dimensions, not the dimensions of
    a possibly smaller active rectangle inside a padded tensor. Moves map
    coordinates and direction while preserving split. Builds map only their
    coordinates and remain canonical with zero direction/split. Pass remains
    the single canonical action ``[1, 0, 0, 0, 0]``.
    """
    _validate_symmetry(s)
    _validate_dims(H, W)
    if getattr(action, "shape", None) != (5,):
        raise ValueError("action must have shape (5,)")
    p, r, c, d, sp = action[0], action[1], action[2], action[3], action[4]
    r2, c2 = transform_coords(r, c, s, H, W)
    is_move = p == 0
    is_pass = p == 1
    # Non-move auxiliary fields are semantically unused. Select direction 0
    # before the gather so even non-canonical pass/build aliases are safe.
    d2 = DIR_PERM_ARR[s, jnp.where(is_move, d, 0)]
    zero = jnp.zeros_like(p)
    return jnp.stack(
        [
            p,
            jnp.where(is_pass, zero, r2),
            jnp.where(is_pass, zero, c2),
            jnp.where(is_move, d2, zero),
            jnp.where(is_move, sp, zero),
        ]
    ).astype(action.dtype)


def transform_action_dynamic(
    action: jnp.ndarray, s, H: int, W: int
) -> jnp.ndarray:
    """Apply a traced symmetry to one action without an eight-way switch."""
    _validate_dims(H, W)
    if getattr(action, "shape", None) != (5,):
        raise ValueError("action must have shape (5,)")
    symmetry = _normalize_dynamic_symmetry(s)
    p, r, c, d, sp = action[0], action[1], action[2], action[3], action[4]

    transformed_rows = jnp.stack(
        (
            r,
            W - 1 - c,
            H - 1 - r,
            c,
            r,
            W - 1 - c,
            H - 1 - r,
            c,
        )
    )
    transformed_cols = jnp.stack(
        (
            c,
            r,
            W - 1 - c,
            H - 1 - r,
            W - 1 - c,
            H - 1 - r,
            c,
            r,
        )
    )
    r2 = jnp.take(transformed_rows, symmetry, axis=0)
    c2 = jnp.take(transformed_cols, symmetry, axis=0)

    is_move = p == 0
    is_pass = p == 1
    d2 = DIR_PERM_ARR[symmetry, jnp.where(is_move, d, 0)]
    zero = jnp.zeros_like(p)
    return jnp.stack(
        [
            p,
            jnp.where(is_pass, zero, r2),
            jnp.where(is_pass, zero, c2),
            jnp.where(is_move, d2, zero),
            jnp.where(is_move, sp, zero),
        ]
    ).astype(action.dtype)
