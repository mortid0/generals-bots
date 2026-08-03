"""Hierarchical masked policy distribution over engine actions.

    P(move a)  = P(type=move)  * P(a | move)      a in 8*H*W site-channels
    P(build c) = P(type=build) * P(c | build)     c in H*W cells
    P(pass)    = P(type=pass)

One coherent categorical: joint log-probs are exact for PPO, greedy decode
compares joint scores. Legality masking happens here and only here — the
network emits raw logits. Type "move"/"build" are masked out when no site
is legal; pass is always legal. Engine encoding: [pass, row, col, dir,
split] with pass=0 move, 1 pass, 2 build; move channels 0-3 are full moves
(split=0) in engine direction order, 4-7 the half-move twins.
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp
import jax.random as jrandom

from training.network import ActorOutputs

_NEG = jnp.float32(-1e9)

TYPE_MOVE, TYPE_BUILD, TYPE_PASS = 0, 1, 2


class PolicyDist(NamedTuple):
    type_logp: jnp.ndarray        # (3,)
    move_site_logp: jnp.ndarray   # (8*H*W,)
    build_site_logp: jnp.ndarray  # (H*W,)
    move_any: jnp.ndarray         # () bool
    build_any: jnp.ndarray        # () bool
    move_mask_flat: jnp.ndarray   # (8*H*W,) bool
    build_mask_flat: jnp.ndarray  # (H*W,) bool
    dims: tuple[int, int]         # static (H, W)


def _masked_log_softmax(logits, mask):
    return jax.nn.log_softmax(jnp.where(mask, logits, _NEG))


def make_dist(out: ActorOutputs, move_mask8: jnp.ndarray, build_mask: jnp.ndarray) -> PolicyDist:
    H, W = out.build_logits.shape
    move_mask_flat = move_mask8.reshape(-1)
    build_mask_flat = build_mask.reshape(-1)
    move_any = move_mask_flat.any()
    build_any = build_mask_flat.any()

    type_mask = jnp.stack([move_any, build_any, jnp.bool_(True)])
    return PolicyDist(
        type_logp=_masked_log_softmax(out.type_logits, type_mask),
        move_site_logp=_masked_log_softmax(out.move_logits.reshape(-1), move_mask_flat),
        build_site_logp=_masked_log_softmax(out.build_logits.reshape(-1), build_mask_flat),
        move_any=move_any,
        build_any=build_any,
        move_mask_flat=move_mask_flat,
        build_mask_flat=build_mask_flat,
        dims=(H, W),
    )


def _decode_move(idx, H, W):
    ch, site = idx // (H * W), idx % (H * W)
    r, c = site // W, site % W
    return jnp.stack([jnp.int32(0), r, c, ch % 4, ch // 4]).astype(jnp.int32)


def _decode_build(idx, W):
    return jnp.stack(
        [jnp.int32(2), idx // W, idx % W, jnp.int32(0), jnp.int32(0)]
    ).astype(jnp.int32)


_PASS_ACTION = jnp.array([1, 0, 0, 0, 0], dtype=jnp.int32)


def sample(key, dist: PolicyDist):
    """Draw one engine action; returns (action(5,), joint_logp)."""
    H, W = dist.dims
    kt, km, kb = jrandom.split(key, 3)
    t = jrandom.categorical(kt, dist.type_logp)
    move_idx = jrandom.categorical(km, dist.move_site_logp)
    build_idx = jrandom.categorical(kb, dist.build_site_logp)

    candidates = jnp.stack(
        [_decode_move(move_idx, H, W), _decode_build(build_idx, W), _PASS_ACTION]
    )
    action = candidates[t]
    site_logp = jnp.where(
        t == TYPE_MOVE,
        dist.move_site_logp[move_idx],
        jnp.where(t == TYPE_BUILD, dist.build_site_logp[build_idx], 0.0),
    )
    return action, dist.type_logp[t] + site_logp


def log_prob(dist: PolicyDist, action: jnp.ndarray) -> jnp.ndarray:
    """Joint log-prob of an engine action under this distribution."""
    H, W = dist.dims
    pass_field, r, c, d, sp = action[0], action[1], action[2], action[3], action[4]
    t = jnp.where(pass_field == 0, TYPE_MOVE, jnp.where(pass_field == 2, TYPE_BUILD, TYPE_PASS))
    move_idx = (d + 4 * sp) * (H * W) + r * W + c
    build_idx = r * W + c
    site_logp = jnp.where(
        t == TYPE_MOVE,
        dist.move_site_logp[move_idx],
        jnp.where(t == TYPE_BUILD, dist.build_site_logp[build_idx], 0.0),
    )
    return dist.type_logp[t] + site_logp


def entropies(dist: PolicyDist) -> jnp.ndarray:
    """(3,): H(type), H(site|move), H(site|build); empty heads give 0.

    The loss weights these separately (and scales the conditional terms by
    P(type)), per the locked design.
    """
    def h(logp, valid):
        p = jnp.exp(logp)
        return jnp.where(valid, -(p * jnp.where(p > 0, logp, 0.0)).sum(), 0.0)

    return jnp.stack(
        [
            h(dist.type_logp, jnp.bool_(True)),
            h(dist.move_site_logp, dist.move_any),
            h(dist.build_site_logp, dist.build_any),
        ]
    )


def greedy(dist: PolicyDist) -> jnp.ndarray:
    """Argmax over the JOINT distribution (deployment decode)."""
    H, W = dist.dims
    move_idx = jnp.argmax(dist.move_site_logp)
    build_idx = jnp.argmax(dist.build_site_logp)
    totals = jnp.stack(
        [
            dist.type_logp[TYPE_MOVE] + dist.move_site_logp[move_idx],
            dist.type_logp[TYPE_BUILD] + dist.build_site_logp[build_idx],
            dist.type_logp[TYPE_PASS],
        ]
    )
    t = jnp.argmax(totals)
    candidates = jnp.stack(
        [_decode_move(move_idx, H, W), _decode_build(build_idx, W), _PASS_ACTION]
    )
    return candidates[t]
