"""Actor network — dense dilated CNN, FiLM everywhere, pool-broadcast.

Pure-JAX, library-free: params are a nested dict of named arrays, which is
also the C++ export format (each leaf becomes one named tensor). Locked
architecture:

    planes (C, H, W)
      -> 3x3 stem, 48 ch
      -> 6 residual blocks, two 3x3 convs each, dilations 1,2,4,1,2,4
         FiLM from the scalar vector inside every block,
         global mean+max pool-broadcast after blocks 1, 3, 5 (0-indexed)
      -> move head 1x1 -> 8 logit maps (dirs 0-3 full, 4-7 half)
      -> build head 1x1 -> 1 logit map
      -> type head: [trunk mean+max pool | scalars | masked site summaries]
         -> MLP -> 3 logits (move, build, pass)

Site summaries reach the type head so "is the best site any good" doesn't
have to squeeze through the pooling bottleneck. Masked means are sum/count;
empty masks zero their summaries (never -inf into the MLP). The type-head
bias starts at log([.90, .03, .07]) so builds begin at ~3% when eligible.

All functions take a single sample (no batch dim); vmap for batches.
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp
import jax.random as jrandom

CHANNELS = 48
DILATIONS = (1, 2, 4, 1, 2, 4)
POOL_BLOCKS = (1, 3, 5)
TYPE_HIDDEN = 64
FILM_HIDDEN = 32
NUM_MOVE_CHANNELS = 8  # dirs 0-3 = move all-but-one, 4-7 = move half
INIT_TYPE_PRIOR = (0.90, 0.03, 0.07)  # move, build, pass


class ActorOutputs(NamedTuple):
    move_logits: jnp.ndarray   # (8, H, W), unmasked
    build_logits: jnp.ndarray  # (H, W), unmasked
    type_logits: jnp.ndarray   # (3,), unmasked


def _conv_init(key, out_ch, in_ch, k):
    std = (2.0 / (in_ch * k * k)) ** 0.5
    return {
        "w": jrandom.normal(key, (out_ch, in_ch, k, k), jnp.float32) * std,
        "b": jnp.zeros((out_ch,), jnp.float32),
    }


def _linear_init(key, out_dim, in_dim, scale=None):
    std = (2.0 / in_dim) ** 0.5 if scale is None else scale
    return {
        "w": jrandom.normal(key, (out_dim, in_dim), jnp.float32) * std,
        "b": jnp.zeros((out_dim,), jnp.float32),
    }


def _conv(p, x, dilation=1):
    """3x3 (or 1x1) conv on (C, H, W), SAME padding, given dilation."""
    k = p["w"].shape[-1]
    pad = dilation * (k - 1) // 2
    y = jax.lax.conv_general_dilated(
        x[None],
        p["w"],
        window_strides=(1, 1),
        padding=((pad, pad), (pad, pad)),
        rhs_dilation=(dilation, dilation),
        dimension_numbers=("NCHW", "OIHW", "NCHW"),
    )[0]
    return y + p["b"][:, None, None]


def _linear(p, x):
    return p["w"] @ x + p["b"]


def init_actor(key, n_planes: int, n_scalars: int) -> dict:
    keys = iter(jrandom.split(key, 64))
    params = {
        "stem": _conv_init(next(keys), CHANNELS, n_planes, 3),
        "blocks": [],
        "move_head": _conv_init(next(keys), NUM_MOVE_CHANNELS, CHANNELS, 1),
        "build_head": _conv_init(next(keys), 1, CHANNELS, 1),
    }
    # near-uniform initial site policies
    params["move_head"]["w"] = params["move_head"]["w"] * 0.01
    params["build_head"]["w"] = params["build_head"]["w"] * 0.01

    for i in range(len(DILATIONS)):
        block = {
            "conv1": _conv_init(next(keys), CHANNELS, CHANNELS, 3),
            "conv2": _conv_init(next(keys), CHANNELS, CHANNELS, 3),
            "film": {
                "hidden": _linear_init(next(keys), FILM_HIDDEN, n_scalars),
                # zero-init: FiLM starts as identity (gamma=1, beta=0)
                "out": _linear_init(next(keys), 2 * CHANNELS, FILM_HIDDEN, scale=0.0),
            },
        }
        if i in POOL_BLOCKS:
            # zero-init: broadcast starts as a no-op
            block["pool"] = _linear_init(next(keys), CHANNELS, 2 * CHANNELS, scale=0.0)
        params["blocks"].append(block)

    n_summary = 7  # max/mean/logcount for move and build, has-build flag
    type_in = 2 * CHANNELS + n_scalars + n_summary
    params["type_mlp"] = {
        "hidden": _linear_init(next(keys), TYPE_HIDDEN, type_in),
        "out": _linear_init(next(keys), 3, TYPE_HIDDEN, scale=0.01),
    }
    params["type_mlp"]["out"]["b"] = jnp.log(jnp.array(INIT_TYPE_PRIOR, jnp.float32))
    return params


def _film(p, scalars, x):
    h = jax.nn.relu(_linear(p["hidden"], scalars))
    gamma_beta = _linear(p["out"], h)
    gamma = 1.0 + gamma_beta[:CHANNELS]
    beta = gamma_beta[CHANNELS:]
    return x * gamma[:, None, None] + beta[:, None, None]


def _pool_stats(x):
    """(2*C,) global mean and max of a (C, H, W) map."""
    return jnp.concatenate([x.mean(axis=(1, 2)), x.max(axis=(1, 2))])


def _masked_summaries(move_logits, build_logits, move_mask8, build_mask):
    """7 finite stats: max/mean/logcount per head + has-build. Empty -> 0."""
    def stats(logits, mask):
        n = mask.sum()
        any_ = n > 0
        neg = jnp.float32(-1e9)
        mx = jnp.where(any_, jnp.max(jnp.where(mask, logits, neg)), 0.0)
        mn = jnp.where(any_, jnp.sum(jnp.where(mask, logits, 0.0)) / jnp.maximum(n, 1), 0.0)
        return mx, mn, jnp.log1p(n.astype(jnp.float32)) / jnp.log(32.0), any_

    m_mx, m_mn, m_ct, _ = stats(move_logits, move_mask8)
    b_mx, b_mn, b_ct, b_any = stats(build_logits, build_mask)
    return jnp.stack([m_mx, m_mn, m_ct, b_mx, b_mn, b_ct, b_any.astype(jnp.float32)])


def actor_forward(
    params: dict,
    planes: jnp.ndarray,
    scalars: jnp.ndarray,
    move_mask8: jnp.ndarray,
    build_mask: jnp.ndarray,
) -> ActorOutputs:
    """Single-sample forward. Masks are used ONLY for the type-head
    summaries; logits come back unmasked (policy.py owns masking)."""
    x = jax.nn.relu(_conv(params["stem"], planes))
    for i, block in enumerate(params["blocks"]):
        h = _conv(block["conv1"], x, dilation=DILATIONS[i])
        h = jax.nn.relu(_film(block["film"], scalars, h))
        h = _conv(block["conv2"], h, dilation=DILATIONS[i])
        x = jax.nn.relu(x + h)
        if "pool" in block:
            x = x + _linear(block["pool"], _pool_stats(x))[:, None, None]

    move_logits = _conv(params["move_head"], x)
    build_logits = _conv(params["build_head"], x)[0]

    summaries = _masked_summaries(move_logits, build_logits, move_mask8, build_mask)
    type_in = jnp.concatenate([_pool_stats(x), scalars, summaries])
    h = jax.nn.relu(_linear(params["type_mlp"]["hidden"], type_in))
    type_logits = _linear(params["type_mlp"]["out"], h)

    return ActorOutputs(move_logits, build_logits, type_logits)


def move_mask_to_channels(move_mask: jnp.ndarray) -> jnp.ndarray:
    """(H, W, 4) legality -> (8, H, W): full and half share validity."""
    m = jnp.transpose(move_mask, (2, 0, 1))
    return jnp.concatenate([m, m], axis=0)
