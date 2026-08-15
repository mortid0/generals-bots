"""Pure-JAX history-aware patch Transformer for Run4.

The actor consumes :class:`training.run4.history.Run4ActorInputs`, produces
the frozen hierarchical move/build/pass logits, and additionally predicts a
categorical value distribution.  Parameters remain float32 masters.  Optional
BF16 execution is confined to convolution and dense products; layer-normal
statistics, attention logits/softmax, residual additions, output logits, and
the value expectation stay float32.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
import jax.random as jrandom

from training import features as legacy_features
from training import network as legacy_network
from training import policy
from training.run4.config import Run4ModelConfig
from training.run4.history import Run4ActorInputs, num_input_planes


WEIGHT_ABI_VERSION = 1
INITIALIZATION_VERSION = 1
TEMPORAL_CHANNELS = 2
EXTRA_TOKENS = 4  # opponent army, opponent land, scalar, value
_TYPE_PRIOR = (0.90, 0.025, 0.075)
_LAYER_NORM_EPSILON = 1.0e-5


class Run4Outputs(NamedTuple):
    """Hierarchical actor logits plus categorical and expected value."""

    move_logits: jnp.ndarray   # (8, H, W), float32
    build_logits: jnp.ndarray  # (H, W), float32
    type_logits: jnp.ndarray   # (3,), float32
    value_logits: jnp.ndarray  # (value_bins,), float32
    value: jnp.ndarray         # (), float32

    @property
    def actor(self) -> legacy_network.ActorOutputs:
        return legacy_network.ActorOutputs(
            self.move_logits,
            self.build_logits,
            self.type_logits,
        )


def as_actor_outputs(outputs: Run4Outputs) -> legacy_network.ActorOutputs:
    if not isinstance(outputs, Run4Outputs):
        raise TypeError("outputs must be Run4Outputs")
    return outputs.actor


def _normal(key, shape, std: float) -> jnp.ndarray:
    return jrandom.normal(key, shape, dtype=jnp.float32) * jnp.float32(std)


def _linear_init(
    key,
    output_size: int,
    input_size: int,
    *,
    scale: float = 1.0,
) -> dict[str, jnp.ndarray]:
    std = scale / math.sqrt(float(input_size))
    return {
        "w": _normal(key, (output_size, input_size), std),
        "b": jnp.zeros((output_size,), dtype=jnp.float32),
    }


def _norm_init(width: int) -> dict[str, jnp.ndarray]:
    return {
        "scale": jnp.ones((width,), dtype=jnp.float32),
        "bias": jnp.zeros((width,), dtype=jnp.float32),
    }


def init_actor(key, config: Run4ModelConfig | None = None) -> dict:
    """Initialize one deterministic float32 Run4 parameter tree."""

    config = Run4ModelConfig() if config is None else config
    if not isinstance(config, Run4ModelConfig):
        raise TypeError("config must be a Run4ModelConfig or None")
    if config.board_size != legacy_features.ACTOR_BOARD_SIZE:
        raise ValueError("Run4 currently requires the legacy 21x21 actor canvas")

    key_count = 12 + 4 * config.depth
    keys = iter(jrandom.split(key, key_count))
    width = config.embed_dim
    patch = config.patch_size
    patches_per_side = config.board_size // patch
    token_count = patches_per_side * patches_per_side + EXTRA_TOKENS
    ff_width = config.ff_factor * width
    residual_scale = 1.0 / math.sqrt(2.0 * config.depth)

    patch_fan_in = num_input_planes(config) * patch * patch
    params: dict = {
        "patch_embed": {
            "w": _normal(
                next(keys),
                (width, num_input_planes(config), patch, patch),
                math.sqrt(2.0 / patch_fan_in),
            ),
            "b": jnp.zeros((width,), dtype=jnp.float32),
        },
        "position": _normal(next(keys), (token_count, width), 0.02),
        "value_token": _normal(next(keys), (width,), 0.02),
        "scalar": _linear_init(
            next(keys), width, legacy_network.NUM_INPUT_SCALARS
        ),
        "temporal": {
            "army": {
                "hidden": _linear_init(
                    next(keys), config.temporal_hidden, config.temporal_window
                ),
                "out": _linear_init(
                    next(keys), width, config.temporal_hidden
                ),
            },
            "land": {
                "hidden": _linear_init(
                    next(keys), config.temporal_hidden, config.temporal_window
                ),
                "out": _linear_init(
                    next(keys), width, config.temporal_hidden
                ),
            },
        },
        "blocks": [],
    }
    for _ in range(config.depth):
        params["blocks"].append(
            {
                "attention_norm": _norm_init(width),
                "qkv": _linear_init(next(keys), 3 * width, width),
                "attention_out": _linear_init(
                    next(keys), width, width, scale=residual_scale
                ),
                "ff_norm": _norm_init(width),
                "ff_in": _linear_init(next(keys), ff_width, width),
                "ff_out": _linear_init(
                    next(keys), width, ff_width, scale=residual_scale
                ),
            }
        )

    params["final_norm"] = _norm_init(width)
    params["heads"] = {
        "move": _linear_init(
            next(keys),
            policy.NUM_MOVE_CHANNELS * patch * patch,
            width,
            scale=0.01,
        ),
        "build": _linear_init(
            next(keys), patch * patch, width, scale=0.01
        ),
        "type": _linear_init(
            next(keys), len(policy.TYPE_NAMES), width, scale=0.01
        ),
        "value": _linear_init(
            next(keys), config.value_bins, width, scale=0.01
        ),
    }
    params["heads"]["type"]["b"] = jnp.log(
        jnp.asarray(_TYPE_PRIOR, dtype=jnp.float32)
    )
    return params


def named_parameters(params) -> tuple[tuple[str, jnp.ndarray], ...]:
    """Return the stable semantic traversal used by future Run4 exports."""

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


def parameter_count(params) -> int:
    return sum(int(value.size) for _, value in named_parameters(params))


def value_support(config: Run4ModelConfig) -> jnp.ndarray:
    if not isinstance(config, Run4ModelConfig):
        raise TypeError("config must be a Run4ModelConfig")
    return jnp.linspace(
        config.value_min,
        config.value_max,
        config.value_bins,
        dtype=jnp.float32,
    )


def _resolve_compute_dtype(config: Run4ModelConfig, compute_dtype) -> jnp.dtype:
    if compute_dtype is None:
        compute_dtype = jnp.bfloat16 if config.use_bfloat16 else jnp.float32
    dtype = jnp.dtype(compute_dtype)
    if dtype not in (jnp.dtype(jnp.float32), jnp.dtype(jnp.bfloat16)):
        raise ValueError("Run4 compute dtype must be float32 or bfloat16")
    return dtype


def _linear(params, values, compute_dtype):
    values = values.astype(compute_dtype)
    weights = params["w"].astype(compute_dtype)
    bias = params["b"].astype(compute_dtype)
    return jnp.matmul(
        values,
        jnp.swapaxes(weights, -1, -2),
        precision=jax.lax.Precision.HIGHEST,
    ) + bias


def _layer_norm(params, values, compute_dtype):
    # Statistics and affine application remain FP32 even in BF16 mode.
    values32 = values.astype(jnp.float32)
    mean = jnp.mean(values32, axis=-1, keepdims=True, dtype=jnp.float32)
    variance = jnp.mean(
        jnp.square(values32 - mean),
        axis=-1,
        keepdims=True,
        dtype=jnp.float32,
    )
    normalized = (values32 - mean) * jax.lax.rsqrt(
        variance + jnp.float32(_LAYER_NORM_EPSILON)
    )
    result = normalized * params["scale"] + params["bias"]
    return result.astype(compute_dtype)


def _patch_embed(params, planes, patch_size: int, compute_dtype):
    values = planes.astype(compute_dtype)[None, :, :, :]
    weights = params["w"].astype(compute_dtype)
    convolved = jax.lax.conv_general_dilated(
        values,
        weights,
        window_strides=(patch_size, patch_size),
        padding="VALID",
        dimension_numbers=("NCHW", "OIHW", "NCHW"),
        precision=jax.lax.Precision.HIGHEST,
    )[0]
    convolved = convolved + params["b"].astype(compute_dtype)[:, None, None]
    return jnp.transpose(convolved, (1, 2, 0)).reshape(-1, convolved.shape[0])


def _temporal_token(params, sequence, compute_dtype):
    hidden = jax.nn.gelu(
        _linear(params["hidden"], sequence, compute_dtype), approximate=True
    )
    return _linear(params["out"], hidden, compute_dtype)


def _attention(block, tokens, token_valid, config, compute_dtype):
    token_count = tokens.shape[0]
    width = config.embed_dim
    head_width = width // config.num_heads
    normalized = _layer_norm(block["attention_norm"], tokens, compute_dtype)
    qkv = _linear(block["qkv"], normalized, compute_dtype)
    qkv = qkv.reshape(token_count, 3, config.num_heads, head_width)
    q, k, v = (jnp.transpose(qkv[:, index], (1, 0, 2)) for index in range(3))

    # Attention probabilities are always computed in FP32.
    logits = jnp.einsum(
        "htd,hsd->hts",
        q.astype(jnp.float32),
        k.astype(jnp.float32),
        precision=jax.lax.Precision.HIGHEST,
    ) / jnp.sqrt(jnp.float32(head_width))
    logits = jnp.where(token_valid[None, None, :], logits, -jnp.inf)
    probabilities = jax.nn.softmax(logits, axis=-1).astype(jnp.float32)
    attended = jnp.einsum(
        "hts,hsd->htd",
        probabilities,
        v.astype(jnp.float32),
        precision=jax.lax.Precision.HIGHEST,
    )
    attended = jnp.transpose(attended, (1, 0, 2)).reshape(token_count, width)
    projected = _linear(
        block["attention_out"], attended, compute_dtype
    ).astype(jnp.float32)
    return tokens.astype(jnp.float32) + projected


def _feed_forward(block, tokens, compute_dtype):
    normalized = _layer_norm(block["ff_norm"], tokens, compute_dtype)
    hidden = jax.nn.gelu(
        _linear(block["ff_in"], normalized, compute_dtype), approximate=True
    )
    projected = _linear(block["ff_out"], hidden, compute_dtype).astype(
        jnp.float32
    )
    return tokens.astype(jnp.float32) + projected


def _patch_valid(active: jnp.ndarray, patch_size: int) -> jnp.ndarray:
    side = active.shape[0] // patch_size
    return jnp.any(
        active.reshape(side, patch_size, side, patch_size), axis=(1, 3)
    ).reshape(-1)


def _unpatch_move(values, config: Run4ModelConfig) -> jnp.ndarray:
    patch = config.patch_size
    side = config.board_size // patch
    values = values.reshape(
        side, side, policy.NUM_MOVE_CHANNELS, patch, patch
    )
    return jnp.transpose(values, (2, 0, 3, 1, 4)).reshape(
        policy.NUM_MOVE_CHANNELS, config.board_size, config.board_size
    )


def _unpatch_build(values, config: Run4ModelConfig) -> jnp.ndarray:
    patch = config.patch_size
    side = config.board_size // patch
    values = values.reshape(side, side, patch, patch)
    return jnp.transpose(values, (0, 2, 1, 3)).reshape(
        config.board_size, config.board_size
    )


def _validate_inputs(inputs: Run4ActorInputs, config: Run4ModelConfig) -> None:
    if not isinstance(inputs, Run4ActorInputs):
        raise TypeError("actor_forward requires Run4ActorInputs")
    board = config.board_size
    expected = {
        "planes": (num_input_planes(config), board, board),
        "scalars": (legacy_network.NUM_INPUT_SCALARS,),
        "temporal": (TEMPORAL_CHANNELS, config.temporal_window),
        "temporal_valid": (config.temporal_window,),
        "move_mask8": (policy.NUM_MOVE_CHANNELS, board, board),
        "build_mask": (board, board),
        "active": (board, board),
    }
    floating = frozenset(
        (jnp.dtype(jnp.float32), jnp.dtype(jnp.bfloat16))
    )
    dtypes = {
        "planes": floating,
        "scalars": floating,
        "temporal": floating,
        "temporal_valid": jnp.dtype(jnp.bool_),
        "move_mask8": jnp.dtype(jnp.bool_),
        "build_mask": jnp.dtype(jnp.bool_),
        "active": jnp.dtype(jnp.bool_),
    }
    for name, shape in expected.items():
        value = getattr(inputs, name)
        if value.shape != shape:
            raise ValueError(
                f"Run4 actor {name} must have shape {shape}, got {value.shape}"
            )
        expected_dtype = dtypes[name]
        dtype_valid = (
            value.dtype in expected_dtype
            if isinstance(expected_dtype, frozenset)
            else value.dtype == expected_dtype
        )
        if not dtype_valid:
            raise TypeError(
                f"Run4 actor {name} must have dtype {expected_dtype}, "
                f"got {value.dtype}"
            )


def actor_forward(
    params,
    inputs: Run4ActorInputs,
    config: Run4ModelConfig | None = None,
    *,
    compute_dtype=None,
) -> Run4Outputs:
    """Run one sample; batch with :func:`jax.vmap`."""

    config = Run4ModelConfig() if config is None else config
    if not isinstance(config, Run4ModelConfig):
        raise TypeError("config must be a Run4ModelConfig or None")
    _validate_inputs(inputs, config)
    dtype = _resolve_compute_dtype(config, compute_dtype)

    spatial = _patch_embed(
        params["patch_embed"], inputs.planes, config.patch_size, dtype
    )
    valid_temporal = inputs.temporal_valid.astype(jnp.float32)
    temporal = inputs.temporal * valid_temporal[None, :]
    army_token = _temporal_token(
        params["temporal"]["army"], temporal[0], dtype
    )
    land_token = _temporal_token(
        params["temporal"]["land"], temporal[1], dtype
    )
    scalar_token = _linear(params["scalar"], inputs.scalars, dtype)
    value_token = params["value_token"].astype(dtype)
    tokens = jnp.concatenate(
        (
            spatial,
            army_token[None, :],
            land_token[None, :],
            scalar_token[None, :],
            value_token[None, :],
        ),
        axis=0,
    )
    tokens = (
        tokens + params["position"].astype(dtype)
    ).astype(jnp.float32)
    token_valid = jnp.concatenate(
        (
            _patch_valid(inputs.active, config.patch_size),
            jnp.ones((EXTRA_TOKENS,), dtype=jnp.bool_),
        )
    )

    for block in params["blocks"]:
        tokens = _attention(block, tokens, token_valid, config, dtype)
        tokens = _feed_forward(block, tokens, dtype)
    tokens = _layer_norm(params["final_norm"], tokens, jnp.float32)

    spatial_count = (config.board_size // config.patch_size) ** 2
    spatial_tokens = tokens[:spatial_count]
    scalar_token = tokens[spatial_count + 2]
    value_token = tokens[spatial_count + 3]
    move_logits = _unpatch_move(
        _linear(params["heads"]["move"], spatial_tokens, dtype).astype(
            jnp.float32
        ),
        config,
    )
    build_logits = _unpatch_build(
        _linear(params["heads"]["build"], spatial_tokens, dtype).astype(
            jnp.float32
        ),
        config,
    )
    type_logits = _linear(
        params["heads"]["type"], scalar_token, dtype
    ).astype(jnp.float32)
    categorical_value = _linear(
        params["heads"]["value"], value_token, dtype
    ).astype(jnp.float32)
    probabilities = jax.nn.softmax(categorical_value, axis=-1).astype(
        jnp.float32
    )
    expected_value = jnp.sum(
        probabilities * value_support(config), dtype=jnp.float32
    )
    return Run4Outputs(
        move_logits=move_logits,
        build_logits=build_logits,
        type_logits=type_logits,
        value_logits=categorical_value,
        value=expected_value,
    )
