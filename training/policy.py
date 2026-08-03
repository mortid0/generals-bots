"""Versioned hierarchical policy contract over competition engine actions.

The policy is a distribution over three semantic action types::

    P(move action) = P(move)  * P(cell, direction, split | move)
    P(build cell)  = P(build) * P(cell | build)
    P(pass)        = P(pass)

The engine wire action is the five-int array ``[kind, row, col, direction,
split]``. Move conditionals are flattened channel-major: the eight channels
are all-but-one U/D/L/R followed by half U/D/L/R, then row-major cells.
Pass/build auxiliary fields have their protocol semantics (they are ignored),
while :func:`encode_action` and policy sampling emit canonical zeroes.

Masking lives here, not in the network. A non-empty conditional head uses
exact ``-inf`` for illegal entries. An empty head is represented by inert
finite zeroes; its action type is independently masked from the type head.
"""
from typing import NamedTuple, Protocol

import jax
import jax.numpy as jnp
import jax.random as jrandom


# Frozen JAX/C++ action ABI. Tuple order is load-bearing.
ACTION_ABI_VERSION = 1
ACTION_FIELDS = ("kind", "row", "col", "direction", "split")
TYPE_NAMES = ("move", "build", "pass")
DIRECTION_NAMES = ("up", "down", "left", "right")
MOVE_CHANNELS = (
    "all_but_one_up",
    "all_but_one_down",
    "all_but_one_left",
    "all_but_one_right",
    "half_up",
    "half_down",
    "half_left",
    "half_right",
)
MOVE_FLATTEN_ORDER = ("channel", "row", "col")
BUILD_FLATTEN_ORDER = ("row", "col")

TYPE_MOVE, TYPE_BUILD, TYPE_PASS = range(len(TYPE_NAMES))
ENGINE_KIND_MOVE = 0
ENGINE_KIND_PASS = 1
ENGINE_KIND_BUILD = 2
NUM_DIRECTIONS = len(DIRECTION_NAMES)
NUM_MOVE_CHANNELS = len(MOVE_CHANNELS)
ACTION_SIZE = len(ACTION_FIELDS)


class PolicyLogits(Protocol):
    """Structural interface supplied by the later-stage actor network."""

    move_logits: jnp.ndarray   # (8, H, W), unmasked
    build_logits: jnp.ndarray  # (H, W), unmasked
    type_logits: jnp.ndarray   # (3,), unmasked in TYPE_NAMES order


class DecodedAction(NamedTuple):
    """Semantic policy coordinates plus structural wire validity.

    ``conditional_index`` is always safe to use as an array index. ``valid``
    says whether the original wire fields were structurally valid; legality
    against the current board mask is checked separately by :func:`log_prob`.
    """

    action_type: jnp.ndarray        # TYPE_* or -1 for an unknown engine kind
    conditional_index: jnp.ndarray  # move/build flat index; zero for pass
    valid: jnp.ndarray              # scalar bool, structural validity only


class PolicyDist(NamedTuple):
    type_logp: jnp.ndarray        # (3,)
    move_site_logp: jnp.ndarray   # (8*H*W,)
    build_site_logp: jnp.ndarray  # (H*W,)
    move_any: jnp.ndarray         # () bool
    build_any: jnp.ndarray        # () bool
    move_mask_flat: jnp.ndarray   # (8*H*W,) bool
    build_mask_flat: jnp.ndarray  # (H*W,) bool
    dims: tuple[int, int]         # (H, W), derived from static logit shapes


def move_mask_to_channels(
    move_mask: jnp.ndarray, army_grid: jnp.ndarray
) -> jnp.ndarray:
    """Convert base ``(H,W,4)`` legality to exact ``(8,H,W)`` actions.

    The first four channels are all-but-one moves. Half moves use the same
    directed edges except at sources holding exactly two armies, where both
    split modes execute the same one-army move and the half alias is masked.
    """
    if move_mask.ndim != 3 or move_mask.shape[-1] != NUM_DIRECTIONS:
        raise ValueError(
            "move mask must have shape (H, W, 4); "
            f"got {move_mask.shape}"
        )
    army_grid = jnp.asarray(army_grid)
    if army_grid.shape != move_mask.shape[:2]:
        raise ValueError(
            "army grid must match the move mask's spatial shape; "
            f"got {army_grid.shape} and {move_mask.shape[:2]}"
        )
    directions_first = jnp.transpose(move_mask, (2, 0, 1))
    half = directions_first & (army_grid[None, :, :] > 2)
    return jnp.concatenate([directions_first, half], axis=0)


def _masked_log_softmax(logits: jnp.ndarray, mask: jnp.ndarray) -> jnp.ndarray:
    """Exact masked log-softmax; an empty mask returns finite inert zeroes."""
    any_valid = mask.any()
    # Give an empty head one temporary finite category, avoiding log_softmax of
    # all -inf. Its result is discarded in favour of inert zeroes below.
    fallback = jnp.arange(logits.size).reshape(logits.shape) == 0
    safe_mask = mask | ((~any_valid) & fallback)
    logp = jax.nn.log_softmax(jnp.where(safe_mask, logits, -jnp.inf))
    return jnp.where(any_valid, logp, jnp.zeros_like(logp))


def make_dist(
    out: PolicyLogits,
    move_mask8: jnp.ndarray,
    build_mask: jnp.ndarray,
) -> PolicyDist:
    """Build a fail-closed distribution from raw logits and exact masks."""
    if out.build_logits.ndim != 2:
        raise ValueError(
            "build logits must have shape (H, W); "
            f"got {out.build_logits.shape}"
        )
    H, W = out.build_logits.shape
    expected_move = (NUM_MOVE_CHANNELS, H, W)
    expected_build = (H, W)
    expected_type = (len(TYPE_NAMES),)
    if out.move_logits.shape != expected_move:
        raise ValueError(
            f"move logits must have shape {expected_move}; got {out.move_logits.shape}"
        )
    if out.type_logits.shape != expected_type:
        raise ValueError(
            f"type logits must have shape {expected_type}; got {out.type_logits.shape}"
        )
    if move_mask8.shape != expected_move:
        raise ValueError(
            f"move mask must have shape {expected_move}; got {move_mask8.shape}"
        )
    if build_mask.shape != expected_build:
        raise ValueError(
            f"build mask must have shape {expected_build}; got {build_mask.shape}"
        )

    move_mask_flat = move_mask8.astype(bool).reshape(-1)
    build_mask_flat = build_mask.astype(bool).reshape(-1)
    move_any = move_mask_flat.any()
    build_any = build_mask_flat.any()
    type_mask = jnp.stack([move_any, build_any, jnp.bool_(True)])

    return PolicyDist(
        type_logp=_masked_log_softmax(out.type_logits, type_mask),
        move_site_logp=_masked_log_softmax(
            out.move_logits.reshape(-1), move_mask_flat
        ),
        build_site_logp=_masked_log_softmax(
            out.build_logits.reshape(-1), build_mask_flat
        ),
        move_any=move_any,
        build_any=build_any,
        move_mask_flat=move_mask_flat,
        build_mask_flat=build_mask_flat,
        dims=(H, W),
    )


def encode_action(action_type, conditional_index, H, W) -> jnp.ndarray:
    """Encode policy coordinates as one canonical int32 engine action.

    Invalid type/index pairs emit the canonical pass sentinel
    ``[1,0,0,0,0]``. This remains an engine no-op and a valid wire line even if
    a caller accidentally forwards it; structural/board validity is tracked
    separately where actions are decoded or scored. Pass has no conditional.
    """
    t = jnp.asarray(action_type, dtype=jnp.int32)
    idx = jnp.asarray(conditional_index, dtype=jnp.int32)
    cells = H * W

    move_ok = (t == TYPE_MOVE) & (idx >= 0) & (idx < NUM_MOVE_CHANNELS * cells)
    build_ok = (t == TYPE_BUILD) & (idx >= 0) & (idx < cells)
    pass_ok = t == TYPE_PASS

    safe_move_idx = jnp.clip(idx, 0, NUM_MOVE_CHANNELS * cells - 1)
    channel, move_site = safe_move_idx // cells, safe_move_idx % cells
    move_r, move_c = move_site // W, move_site % W
    move = jnp.stack(
        [
            jnp.int32(ENGINE_KIND_MOVE),
            move_r,
            move_c,
            channel % NUM_DIRECTIONS,
            channel // NUM_DIRECTIONS,
        ]
    ).astype(jnp.int32)

    safe_build_idx = jnp.clip(idx, 0, cells - 1)
    build = jnp.stack(
        [
            jnp.int32(ENGINE_KIND_BUILD),
            safe_build_idx // W,
            safe_build_idx % W,
            jnp.int32(0),
            jnp.int32(0),
        ]
    ).astype(jnp.int32)
    passed = jnp.array([ENGINE_KIND_PASS, 0, 0, 0, 0], dtype=jnp.int32)
    invalid = passed

    candidate = jnp.where(
        t == TYPE_MOVE,
        move,
        jnp.where(t == TYPE_BUILD, build, jnp.where(pass_ok, passed, invalid)),
    )
    valid = move_ok | build_ok | pass_ok
    return jnp.where(valid, candidate, invalid)


def decode_action(action: jnp.ndarray, H, W) -> DecodedAction:
    """Decode one wire action, reporting structural rather than board validity.

    Pass ignores every auxiliary field. Build uses only row/column and ignores
    direction/split, matching the public protocol. Moves require every field
    to lie in its declared range. The returned index is clipped and therefore
    safe even when ``valid`` is false.
    """
    action = jnp.asarray(action)
    if action.shape != (ACTION_SIZE,):
        raise ValueError(f"action must have shape ({ACTION_SIZE},); got {action.shape}")
    if not jnp.issubdtype(action.dtype, jnp.integer):
        raise ValueError(f"action must have integer dtype; got {action.dtype}")

    kind, r, c, direction, split = (action[i] for i in range(ACTION_SIZE))
    row_ok = (r >= 0) & (r < H)
    col_ok = (c >= 0) & (c < W)
    direction_ok = (direction >= 0) & (direction < NUM_DIRECTIONS)
    split_ok = (split >= 0) & (split < 2)

    is_move = kind == ENGINE_KIND_MOVE
    is_build = kind == ENGINE_KIND_BUILD
    is_pass = kind == ENGINE_KIND_PASS
    move_valid = is_move & row_ok & col_ok & direction_ok & split_ok
    build_valid = is_build & row_ok & col_ok
    valid = move_valid | build_valid | is_pass

    safe_r = jnp.clip(r, 0, H - 1).astype(jnp.int32)
    safe_c = jnp.clip(c, 0, W - 1).astype(jnp.int32)
    safe_direction = jnp.clip(direction, 0, NUM_DIRECTIONS - 1).astype(jnp.int32)
    safe_split = jnp.clip(split, 0, 1).astype(jnp.int32)
    move_index = (
        (safe_direction + NUM_DIRECTIONS * safe_split) * (H * W)
        + safe_r * W
        + safe_c
    ).astype(jnp.int32)
    build_index = (safe_r * W + safe_c).astype(jnp.int32)

    action_type = jnp.where(
        is_move,
        jnp.int32(TYPE_MOVE),
        jnp.where(
            is_build,
            jnp.int32(TYPE_BUILD),
            jnp.where(is_pass, jnp.int32(TYPE_PASS), jnp.int32(-1)),
        ),
    )
    conditional_index = jnp.where(
        is_move, move_index, jnp.where(is_build, build_index, jnp.int32(0))
    )
    return DecodedAction(action_type, conditional_index, valid)


def sample(key, dist: PolicyDist):
    """Draw one canonical engine action; return ``(action(5,), joint_logp)``."""
    H, W = dist.dims
    kt, km, kb = jrandom.split(key, 3)
    action_type = jrandom.categorical(kt, dist.type_logp)
    move_idx = jrandom.categorical(km, dist.move_site_logp)
    build_idx = jrandom.categorical(kb, dist.build_site_logp)

    candidates = jnp.stack(
        [
            encode_action(TYPE_MOVE, move_idx, H, W),
            encode_action(TYPE_BUILD, build_idx, H, W),
            encode_action(TYPE_PASS, 0, H, W),
        ]
    )
    action = candidates[action_type]
    site_logp = jnp.where(
        action_type == TYPE_MOVE,
        dist.move_site_logp[move_idx],
        jnp.where(
            action_type == TYPE_BUILD, dist.build_site_logp[build_idx], 0.0
        ),
    )
    return action, dist.type_logp[action_type] + site_logp


def log_prob(dist: PolicyDist, action: jnp.ndarray) -> jnp.ndarray:
    """Joint log-probability, ``-inf`` for malformed or board-illegal actions."""
    H, W = dist.dims
    decoded = decode_action(action, H, W)

    # Clip every index before every gather. This is required even though
    # decode_action already returns a safe index: under vmap, jnp.where may
    # evaluate operands for action kinds that are not ultimately selected.
    safe_type = jnp.clip(decoded.action_type, 0, len(TYPE_NAMES) - 1)
    safe_move_idx = jnp.clip(
        decoded.conditional_index, 0, dist.move_site_logp.shape[0] - 1
    )
    safe_build_idx = jnp.clip(
        decoded.conditional_index, 0, dist.build_site_logp.shape[0] - 1
    )

    is_move = decoded.action_type == TYPE_MOVE
    is_build = decoded.action_type == TYPE_BUILD
    is_pass = decoded.action_type == TYPE_PASS
    move_legal = decoded.valid & is_move & dist.move_mask_flat[safe_move_idx]
    build_legal = decoded.valid & is_build & dist.build_mask_flat[safe_build_idx]
    pass_legal = decoded.valid & is_pass
    legal = move_legal | build_legal | pass_legal

    site_logp = jnp.where(
        is_move,
        dist.move_site_logp[safe_move_idx],
        jnp.where(is_build, dist.build_site_logp[safe_build_idx], 0.0),
    )
    joint = dist.type_logp[safe_type] + site_logp
    return jnp.where(legal, joint, -jnp.inf)


def entropies(dist: PolicyDist) -> jnp.ndarray:
    """``(H(type), H(site|move), H(site|build))``; empty heads return zero."""
    def entropy(logp, available):
        p = jnp.exp(logp)
        terms = p * jnp.where(p > 0, logp, 0.0)
        return jnp.where(available, -terms.sum(), 0.0)

    return jnp.stack(
        [
            entropy(dist.type_logp, jnp.bool_(True)),
            entropy(dist.move_site_logp, dist.move_any),
            entropy(dist.build_site_logp, dist.build_any),
        ]
    )


def greedy(dist: PolicyDist) -> jnp.ndarray:
    """Joint argmax with frozen first-index ties: move, then build, then pass."""
    H, W = dist.dims
    move_idx = jnp.argmax(dist.move_site_logp)
    build_idx = jnp.argmax(dist.build_site_logp)
    move_score = jnp.where(
        dist.move_any,
        dist.type_logp[TYPE_MOVE] + dist.move_site_logp[move_idx],
        -jnp.inf,
    )
    build_score = jnp.where(
        dist.build_any,
        dist.type_logp[TYPE_BUILD] + dist.build_site_logp[build_idx],
        -jnp.inf,
    )
    totals = jnp.stack([move_score, build_score, dist.type_logp[TYPE_PASS]])
    action_type = jnp.argmax(totals)  # jnp.argmax freezes the first-index tie.
    candidates = jnp.stack(
        [
            encode_action(TYPE_MOVE, move_idx, H, W),
            encode_action(TYPE_BUILD, build_idx, H, W),
            encode_action(TYPE_PASS, 0, H, W),
        ]
    )
    return candidates[action_type]
