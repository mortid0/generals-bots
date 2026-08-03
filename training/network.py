"""Frozen deployable dense-CNN actor.

The model is pure JAX and uses a nested dictionary/list parameter tree whose
names and shapes are part of :data:`WEIGHT_ABI_VERSION`. It consumes the
Stage 2 :class:`training.features.ActorInputs` bundle, so the active mask
cannot be accidentally dropped at a call site.

Spatial path (NCHW activations, OIHW cross-correlation kernels):

    31x21x21 planes
      -> dense 3x3 stem, 48 channels, ReLU
      -> six residual blocks, two dense 3x3 convolutions each
         dilations 1,2,4,1,2,4; shared-scalar FiLM after conv1
         active-masked mean/max pool-broadcast after blocks 2, 4, and 6
      -> 1x1 move (8 channels) and build (1 channel) heads

One shared scalar MLP supplies the embedding used by every FiLM projection
and by the action-type MLP. The type MLP also receives active-masked trunk
mean/max and max/mean/log-count/availability summaries from both conditional
heads. Conditional logits remain unmasked; ``training.policy`` exclusively
owns action masking and normalization.

Only dense convolution, bias, ReLU, addition, multiplication, masked
reductions, log1p, and small dense layers are used. Convolution and dense dot
products request highest JAX precision so an Ampere GPU does not silently use
TF32 for an actor that will later be reproduced with float32 C++ arithmetic.
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp
import jax.random as jrandom

from training.features import ActorInputs
from training.policy import MOVE_CHANNELS, TYPE_NAMES

# Increment whenever parameter names/shapes, forward operations, or numeric
# conventions change. Checkpoints and C++ exports must require an exact match
# before interpreting actor weights. Initialization evolves independently:
# changing how new weights are sampled does not invalidate an existing tensor.
WEIGHT_ABI_VERSION = 1
INITIALIZATION_VERSION = 2

NUM_INPUT_PLANES = 31
NUM_INPUT_SCALARS = 16
BOARD_SIZE = 21
CHANNELS = 48
DILATIONS = (1, 2, 4, 1, 2, 4)
POOL_BLOCKS = (1, 3, 5)  # zero-based: inject after residual blocks 2, 4, 6
SCALAR_HIDDEN = 64
SCALAR_EMBED = 32
TYPE_HIDDEN = 64
NUM_MOVE_CHANNELS = len(MOVE_CHANNELS)
NUM_ACTION_TYPES = len(TYPE_NAMES)
NUM_HEAD_SUMMARIES = 8
COUNT_LOG_DENOMINATOR = 32.0
INIT_TYPE_PRIOR = (0.90, 0.025, 0.075)  # move, build, pass
RECEPTIVE_FIELD_RADIUS = 1 + 2 * sum(DILATIONS)
RECEPTIVE_FIELD_SIZE = 1 + 2 * RECEPTIVE_FIELD_RADIUS
RESIDUAL_CONV2_INIT_SCALE = (2 * len(DILATIONS)) ** -0.5


class ActorOutputs(NamedTuple):
    move_logits: jnp.ndarray   # (8, 21, 21), unmasked float32
    build_logits: jnp.ndarray  # (21, 21), unmasked float32
    type_logits: jnp.ndarray   # (3,), unmasked float32


def named_parameters(params):
    """Return the canonical ordered (path, tensor) export sequence.

    Dictionaries are traversed by sorted key and lists by decimal index. Names
    are semantic, dot-separated paths; consumers must not infer meaning from a
    framework-specific pytree leaf order.
    """

    def walk(value, path):
        if isinstance(value, dict):
            for key in sorted(value):
                yield from walk(value[key], (*path, key))
        elif isinstance(value, (list, tuple)):
            for index, child in enumerate(value):
                yield from walk(child, (*path, str(index)))
        else:
            yield ".".join(path), value

    return tuple(walk(params, ()))


def _conv_init(key, out_ch, in_ch, kernel_size, *, scale=1.0):
    std = (2.0 / (in_ch * kernel_size * kernel_size)) ** 0.5 * scale
    return {
        "w": jrandom.normal(
            key,
            (out_ch, in_ch, kernel_size, kernel_size),
            dtype=jnp.float32,
        )
        * jnp.float32(std),
        "b": jnp.zeros((out_ch,), dtype=jnp.float32),
    }


def _linear_init(key, out_dim, in_dim, scale=None):
    std = (2.0 / in_dim) ** 0.5 if scale is None else scale
    return {
        "w": jrandom.normal(
            key, (out_dim, in_dim), dtype=jnp.float32
        )
        * jnp.float32(std),
        "b": jnp.zeros((out_dim,), dtype=jnp.float32),
    }


def _conv(params, x, dilation=1):
    """Dense SAME-padded cross-correlation on one ``(C,H,W)`` sample."""
    kernel_size = params["w"].shape[-1]
    pad = dilation * (kernel_size - 1) // 2
    y = jax.lax.conv_general_dilated(
        x[None],
        params["w"],
        window_strides=(1, 1),
        padding=((pad, pad), (pad, pad)),
        rhs_dilation=(dilation, dilation),
        dimension_numbers=("NCHW", "OIHW", "NCHW"),
        precision=jax.lax.Precision.HIGHEST,
    )[0]
    return y + params["b"][:, None, None]


def _linear(params, x):
    return (
        jnp.dot(
            params["w"],
            x,
            precision=jax.lax.Precision.HIGHEST,
        )
        + params["b"]
    )


def init_actor(
    key,
    n_planes: int = NUM_INPUT_PLANES,
    n_scalars: int = NUM_INPUT_SCALARS,
) -> dict:
    """Initialize the frozen actor parameter tree in float32.

    The explicit dimensions remain accepted for call-site clarity, but V1 has
    one fixed Stage 2 input ABI and rejects incompatible values.
    """
    if n_planes != NUM_INPUT_PLANES:
        raise ValueError(
            f"actor requires {NUM_INPUT_PLANES} input planes, got {n_planes}"
        )
    if n_scalars != NUM_INPUT_SCALARS:
        raise ValueError(
            f"actor requires {NUM_INPUT_SCALARS} scalars, got {n_scalars}"
        )

    keys = iter(jrandom.split(key, 64))
    params = {
        "stem": _conv_init(next(keys), CHANNELS, n_planes, 3),
        "scalar_mlp": {
            "hidden": _linear_init(next(keys), SCALAR_HIDDEN, n_scalars),
            "out": _linear_init(next(keys), SCALAR_EMBED, SCALAR_HIDDEN),
        },
        "blocks": [],
        "move_head": _conv_init(next(keys), NUM_MOVE_CHANNELS, CHANNELS, 1),
        "build_head": _conv_init(next(keys), 1, CHANNELS, 1),
    }

    # Conditional heads start nearly uniform over their legal sites.
    params["move_head"]["w"] *= jnp.float32(0.01)
    params["build_head"]["w"] *= jnp.float32(0.01)

    for block_index in range(len(DILATIONS)):
        block = {
            "conv1": _conv_init(next(keys), CHANNELS, CHANNELS, 3),
            # Dampen the six residual branches without making their first-step
            # gradients zero. This is initializer-only; forward ABI is unchanged.
            "conv2": _conv_init(
                next(keys),
                CHANNELS,
                CHANNELS,
                3,
                scale=RESIDUAL_CONV2_INIT_SCALE,
            ),
            # Zero initialization makes FiLM start as gamma=1, beta=0.
            "film": _linear_init(
                next(keys), 2 * CHANNELS, SCALAR_EMBED, scale=0.0
            ),
        }
        if block_index in POOL_BLOCKS:
            # Pool-broadcast begins as a no-op but receives gradient at step 1.
            block["pool"] = _linear_init(
                next(keys), CHANNELS, 2 * CHANNELS, scale=0.0
            )
        params["blocks"].append(block)

    type_input_size = 2 * CHANNELS + SCALAR_EMBED + NUM_HEAD_SUMMARIES
    params["type_mlp"] = {
        "hidden": _linear_init(next(keys), TYPE_HIDDEN, type_input_size),
        # A tiny nonzero kernel preserves gradient flow through the hidden
        # layer while keeping the declared prior tightly controlled.
        "out": _linear_init(
            next(keys), NUM_ACTION_TYPES, TYPE_HIDDEN, scale=0.001
        ),
    }
    params["type_mlp"]["out"]["b"] = jnp.log(
        jnp.asarray(INIT_TYPE_PRIOR, dtype=jnp.float32)
    )
    return params


def _scalar_embedding(params, scalars):
    hidden = jax.nn.relu(_linear(params["hidden"], scalars))
    return jax.nn.relu(_linear(params["out"], hidden))


def _film(params, scalar_embedding, x):
    gamma_beta = _linear(params, scalar_embedding)
    gamma = jnp.float32(1.0) + gamma_beta[:CHANNELS]
    beta = gamma_beta[CHANNELS:]
    return x * gamma[:, None, None] + beta[:, None, None]


def _masked_pool_stats(x, active):
    """Active-masked ``[mean(C), max(C)]`` with a finite empty fallback."""
    if x.ndim != 3:
        raise ValueError(f"pool input must have shape (C,H,W), got {x.shape}")
    if active.shape != x.shape[-2:]:
        raise ValueError(
            f"active mask must match pool spatial shape, got {active.shape} "
            f"and {x.shape[-2:]}"
        )
    active = active.astype(bool)
    count = active.sum()
    any_active = count > 0
    mask = active[None, :, :]
    mean = jnp.sum(jnp.where(mask, x, 0.0), axis=(1, 2)) / jnp.maximum(
        count, 1
    ).astype(jnp.float32)
    fallback = jnp.arange(active.size).reshape(active.shape) == 0
    max_mask = mask | ((~any_active) & fallback[None, :, :])
    maximum = jnp.max(jnp.where(max_mask, x, -jnp.inf), axis=(1, 2))
    maximum = jnp.where(any_active, maximum, 0.0)
    return jnp.concatenate([mean, maximum])


def _masked_summaries(move_logits, build_logits, move_mask8, build_mask):
    """Eight finite head stats in move-then-build order.

    Each head contributes ``max, mean, log_count, available``. ``log_count``
    is ``log1p(number_legal) / log(32)``. An empty head contributes four
    zeroes; true negative infinity is used while masking non-empty maxima.
    """

    def stats(logits, mask):
        mask = mask.astype(bool)
        count = mask.sum()
        available = count > 0
        fallback = jnp.arange(mask.size).reshape(mask.shape) == 0
        max_mask = mask | ((~available) & fallback)
        maximum = jnp.max(jnp.where(max_mask, logits, -jnp.inf))
        maximum = jnp.where(available, maximum, 0.0)
        mean = jnp.sum(jnp.where(mask, logits, 0.0)) / jnp.maximum(
            count, 1
        ).astype(jnp.float32)
        mean = jnp.where(available, mean, 0.0)
        log_count = jnp.log1p(count.astype(jnp.float32)) / jnp.log(
            jnp.float32(COUNT_LOG_DENOMINATOR)
        )
        return jnp.stack(
            [maximum, mean, log_count, available.astype(jnp.float32)]
        )

    return jnp.concatenate(
        [
            stats(move_logits, move_mask8),
            stats(build_logits, build_mask),
        ]
    )


def _validate_inputs(inputs: ActorInputs) -> None:
    if not isinstance(inputs, ActorInputs):
        raise TypeError("actor_forward requires a training.features.ActorInputs")
    expected_spatial = (BOARD_SIZE, BOARD_SIZE)
    expected_shapes = {
        "planes": (NUM_INPUT_PLANES, *expected_spatial),
        "scalars": (NUM_INPUT_SCALARS,),
        "move_mask8": (NUM_MOVE_CHANNELS, *expected_spatial),
        "build_mask": expected_spatial,
        "active": expected_spatial,
    }
    expected_dtypes = {
        "planes": jnp.dtype(jnp.float32),
        "scalars": jnp.dtype(jnp.float32),
        "move_mask8": jnp.dtype(jnp.bool_),
        "build_mask": jnp.dtype(jnp.bool_),
        "active": jnp.dtype(jnp.bool_),
    }
    for name, expected_shape in expected_shapes.items():
        value = getattr(inputs, name)
        if value.shape != expected_shape:
            raise ValueError(
                f"actor {name} must have shape {expected_shape}, got {value.shape}"
            )
        if value.dtype != expected_dtypes[name]:
            raise TypeError(
                f"actor {name} must have dtype {expected_dtypes[name]}, "
                f"got {value.dtype}"
            )


def actor_forward(params: dict, inputs: ActorInputs) -> ActorOutputs:
    """Run one actor sample; use :func:`jax.vmap` for leading batch axes."""
    _validate_inputs(inputs)
    scalar_embedding = _scalar_embedding(params["scalar_mlp"], inputs.scalars)
    x = jax.nn.relu(_conv(params["stem"], inputs.planes))

    for block_index, block in enumerate(params["blocks"]):
        hidden = _conv(
            block["conv1"], x, dilation=DILATIONS[block_index]
        )
        hidden = jax.nn.relu(
            _film(block["film"], scalar_embedding, hidden)
        )
        hidden = _conv(
            block["conv2"], hidden, dilation=DILATIONS[block_index]
        )
        x = jax.nn.relu(x + hidden)
        if "pool" in block:
            pooled = _masked_pool_stats(x, inputs.active)
            x = x + _linear(block["pool"], pooled)[:, None, None]

    move_logits = _conv(params["move_head"], x)
    build_logits = _conv(params["build_head"], x)[0]

    # Stage 2 guarantees the conditional masks exclude inactive cells. AND
    # with active again here so malformed callers still cannot contaminate the
    # type summaries with synthetic padding.
    move_summary_mask = inputs.move_mask8 & inputs.active[None, :, :]
    build_summary_mask = inputs.build_mask & inputs.active
    summaries = _masked_summaries(
        move_logits,
        build_logits,
        move_summary_mask,
        build_summary_mask,
    )
    type_input = jnp.concatenate(
        [
            _masked_pool_stats(x, inputs.active),
            scalar_embedding,
            summaries,
        ]
    )
    type_hidden = jax.nn.relu(
        _linear(params["type_mlp"]["hidden"], type_input)
    )
    type_logits = _linear(params["type_mlp"]["out"], type_hidden)
    return ActorOutputs(move_logits, build_logits, type_logits)
