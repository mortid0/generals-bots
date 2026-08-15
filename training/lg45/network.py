"""Pure-JAX implementation of the deployed LG-45 actor.

The parameter tree mirrors the native feasibility runtime one tensor at a
time. A checkpoint always contains all eleven global blocks. Progressive
training depth is an execution mode over a prefix of that one tree; it is
never represented by a separately initialized shallow model.

Float32 master parameters are used for training. Dense and convolutional
products default to BF16, while RMS statistics, RoPE, attention logits,
softmax, residual streams, LayerScale application, and returned logits stay
in FP32. The actor consumes only public state through LG45ActorInputs.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
import jax.random as jrandom

from training import network as legacy_network
from training.lg45.history import LG45ActorInputs
from training.lg45.spec import DEFAULT_SPEC, LG45Spec


WEIGHT_ABI_VERSION = 2
INITIALIZATION_VERSION = 1
SUPPORTED_ACTIVE_DEPTHS = (3, 7, 9, 11)
NUM_MOVE_CHANNELS = 8
_RMS_EPSILON = 1.0e-6
_ROPE_BASE = 10_000.0
_DIRECTION_PHASE = 0.17


class LG45Outputs(NamedTuple):
    """Unmasked hierarchical policy outputs and public value distribution."""

    move_logits: jnp.ndarray   # (8, H, W), float32
    build_logits: jnp.ndarray  # (H, W), float32
    type_logits: jnp.ndarray   # (3,), float32: move, build, pass
    value_logits: jnp.ndarray  # (value_bins,), float32
    value: jnp.ndarray         # (), float32 expectation on [-1, 1]

    @property
    def actor(self) -> legacy_network.ActorOutputs:
        return legacy_network.ActorOutputs(
            self.move_logits,
            self.build_logits,
            self.type_logits,
        )


class NativeTensorManifestEntry(NamedTuple):
    """One logical tensor in the versioned native-constructor traversal."""

    name: str
    shape: tuple[int, ...]
    size: int
    dtype: str


def as_actor_outputs(outputs: LG45Outputs) -> legacy_network.ActorOutputs:
    """Return the common hierarchical-policy view of LG-45 outputs."""

    if not isinstance(outputs, LG45Outputs):
        raise TypeError("outputs must be LG45Outputs")
    return outputs.actor


def _resolve_spec(spec: LG45Spec | None) -> LG45Spec:
    spec = DEFAULT_SPEC if spec is None else spec
    if not isinstance(spec, LG45Spec):
        raise TypeError("spec must be an LG45Spec or None")
    if spec.global_blocks != 11:
        raise ValueError("LG-45 checkpoints must contain exactly eleven global blocks")
    if spec.history_series != 2:
        raise ValueError("LG-45 requires exactly two grouped history tokens")
    if spec.belief_tokens != 4 or spec.special_tokens != 6:
        raise ValueError("LG-45 requires policy/value plus four belief tokens")
    if spec.action_types != 3:
        raise ValueError("LG-45 requires move/build/pass action types")
    if spec.local_kernel % 2 != 1:
        raise ValueError("LG-45 local kernels must have odd extent")
    head_width = spec.model_width // spec.attention_heads
    if head_width % 4:
        raise ValueError("LG-45 2-D RoPE requires head width divisible by four")
    return spec


def _resolve_active_depth(active_depth: int | None, spec: LG45Spec) -> int:
    depth = spec.global_blocks if active_depth is None else active_depth
    if type(depth) is not int or depth not in SUPPORTED_ACTIVE_DEPTHS:
        raise ValueError(
            f"active_depth must be one of {SUPPORTED_ACTIVE_DEPTHS}, got {depth!r}"
        )
    if depth > spec.global_blocks:
        raise ValueError("active_depth exceeds the checkpoint trunk")
    return depth


def _normal(key, shape: tuple[int, ...], stddev: float) -> jnp.ndarray:
    return jrandom.normal(key, shape, dtype=jnp.float32) * jnp.float32(stddev)


def _weight(key, outputs: int, inputs: int, stddev: float) -> jnp.ndarray:
    """Initialize a native-oriented dense matrix with shape (out, in)."""

    return _normal(key, (outputs, inputs), stddev)


def _local_block_init(keys, spec: LG45Spec) -> dict[str, jnp.ndarray]:
    channels = spec.local_width
    expansion = spec.local_expansion
    return {
        "norm": jnp.ones((channels,), dtype=jnp.float32),
        "depthwise_w": _normal(
            next(keys),
            (channels, spec.local_kernel, spec.local_kernel),
            math.sqrt(2.0 / float(spec.local_kernel**2)),
        ),
        "depthwise_b": jnp.zeros((channels,), dtype=jnp.float32),
        "gate_up_w": _weight(
            next(keys),
            2 * expansion,
            channels,
            math.sqrt(2.0 / float(channels)),
        ),
        "down_w": _weight(
            next(keys),
            channels,
            expansion,
            math.sqrt(1.0 / float(expansion)),
        ),
        "layer_scale": jnp.full((channels,), 0.02, dtype=jnp.float32),
    }


def _global_block_init(keys, spec: LG45Spec) -> dict[str, jnp.ndarray]:
    width = spec.model_width
    ffn = spec.global_ffn
    return {
        "attention_norm": jnp.ones((width,), dtype=jnp.float32),
        "query_w": _weight(
            next(keys), width, width, math.sqrt(1.0 / float(width))
        ),
        "key_w": _weight(
            next(keys), width, width, math.sqrt(1.0 / float(width))
        ),
        "value_w": _weight(
            next(keys), width, width, math.sqrt(1.0 / float(width))
        ),
        "attention_out_w": _weight(
            next(keys), width, width, math.sqrt(1.0 / float(width))
        ),
        "attention_scale": jnp.full((width,), 0.02, dtype=jnp.float32),
        "ffn_norm": jnp.ones((width,), dtype=jnp.float32),
        "gate_up_w": _weight(
            next(keys), 2 * ffn, width, math.sqrt(2.0 / float(width))
        ),
        "down_w": _weight(
            next(keys), width, ffn, math.sqrt(1.0 / float(ffn))
        ),
        "ffn_scale": jnp.full((width,), 0.02, dtype=jnp.float32),
    }


def init_actor(key, spec: LG45Spec | None = None) -> dict:
    """Initialize one complete eleven-block FP32 LG-45 parameter tree.

    active_depth is intentionally absent. Every run starts with and
    checkpoints the same full tree, including blocks that are not active yet.
    """

    spec = _resolve_spec(spec)
    keys = iter(jrandom.split(key, 128))
    channels = spec.local_width
    width = spec.model_width
    patch = spec.patch_size

    params: dict = {
        "input_plane_gains": jnp.ones(
            (spec.input_planes,), dtype=jnp.float32
        ),
        "local_stem": {
            "w": _normal(
                next(keys),
                (channels, spec.input_planes, 3, 3),
                math.sqrt(2.0 / float(spec.input_planes * 9)),
            ),
            "b": jnp.zeros((channels,), dtype=jnp.float32),
            "norm": jnp.ones((channels,), dtype=jnp.float32),
        },
        "local_encoder": [
            _local_block_init(keys, spec)
            for _ in range(spec.local_encoder_blocks)
        ],
        "patch_projection": {
            "w": _normal(
                next(keys),
                (width, channels, patch, patch),
                math.sqrt(2.0 / float(channels * patch * patch)),
            ),
            "b": jnp.zeros((width,), dtype=jnp.float32),
            "norm": jnp.ones((width,), dtype=jnp.float32),
        },
        "history_encoders": [],
        "learned_tokens": _normal(
            next(keys), (spec.special_tokens, width), 0.02
        ),
        "token_type_embeddings": _normal(next(keys), (8, width), 0.02),
        "relative_position_bias": jnp.zeros(
            (2, 2 * spec.board_size - 1, spec.attention_heads),
            dtype=jnp.float32,
        ),
        "global_blocks": [],
        "final_global_norm": jnp.ones((width,), dtype=jnp.float32),
        "context_projection_w": _weight(
            next(keys), channels, width, math.sqrt(1.0 / float(width))
        ),
        "skip_projection_w": _weight(
            next(keys), channels, channels, math.sqrt(1.0 / float(channels))
        ),
        "fusion_bias": jnp.zeros((channels,), dtype=jnp.float32),
        "local_decoder": [
            _local_block_init(keys, spec)
            for _ in range(spec.local_decoder_blocks)
        ],
        "final_local_norm": jnp.ones((channels,), dtype=jnp.float32),
    }

    for _ in range(spec.history_series):
        params["history_encoders"].append(
            {
                "hidden_w": _weight(
                    next(keys),
                    spec.history_hidden,
                    spec.history_input_width,
                    math.sqrt(2.0 / float(spec.history_input_width)),
                ),
                "hidden_b": jnp.zeros(
                    (spec.history_hidden,), dtype=jnp.float32
                ),
                "out_w": _weight(
                    next(keys),
                    width,
                    spec.history_hidden,
                    math.sqrt(1.0 / float(spec.history_hidden)),
                ),
                "out_b": jnp.zeros((width,), dtype=jnp.float32),
                "norm": jnp.ones((width,), dtype=jnp.float32),
            }
        )

    params["global_blocks"] = [
        _global_block_init(keys, spec) for _ in range(spec.global_blocks)
    ]
    params["edge_head"] = {
        "hidden_w": _weight(
            next(keys),
            spec.edge_hidden,
            2 * channels + spec.direction_width,
            math.sqrt(2.0 / float(2 * channels + spec.direction_width)),
        ),
        "hidden_b": jnp.zeros((spec.edge_hidden,), dtype=jnp.float32),
        "norm": jnp.ones((spec.edge_hidden,), dtype=jnp.float32),
        "out_w": _weight(
            next(keys),
            2,
            spec.edge_hidden,
            math.sqrt(1.0 / float(spec.edge_hidden)),
        ),
        "out_b": jnp.zeros((2,), dtype=jnp.float32),
    }
    params["build_head"] = {
        "hidden_w": _weight(
            next(keys),
            spec.build_hidden,
            channels,
            math.sqrt(2.0 / float(channels)),
        ),
        "hidden_b": jnp.zeros((spec.build_hidden,), dtype=jnp.float32),
        "out_w": _weight(
            next(keys),
            1,
            spec.build_hidden,
            math.sqrt(1.0 / float(spec.build_hidden)),
        ),
        "out_b": jnp.zeros((1,), dtype=jnp.float32),
    }
    params["type_head"] = {
        "hidden_w": _weight(
            next(keys),
            spec.type_hidden,
            width,
            math.sqrt(2.0 / float(width)),
        ),
        "hidden_b": jnp.zeros((spec.type_hidden,), dtype=jnp.float32),
        "out_w": _weight(
            next(keys),
            spec.action_types,
            spec.type_hidden,
            math.sqrt(1.0 / float(spec.type_hidden)),
        ),
        "out_b": jnp.zeros((spec.action_types,), dtype=jnp.float32),
    }
    params["value_head"] = {
        "w": _weight(
            next(keys),
            spec.value_bins,
            width,
            math.sqrt(1.0 / float(width)),
        ),
        "b": jnp.zeros((spec.value_bins,), dtype=jnp.float32),
    }
    return params


def named_parameters(params) -> tuple[tuple[str, jnp.ndarray], ...]:
    """Return the sorted semantic checkpoint traversal (not native storage order)."""

    def walk(value, path):
        if isinstance(value, dict):
            for name in sorted(value):
                yield from walk(value[name], (*path, name))
        elif isinstance(value, (list, tuple)):
            for index, child in enumerate(value):
                yield from walk(child, (*path, str(index)))
        else:
            yield ".".join(path), value

    return tuple(walk(params, ()))


def _require_native_weight_abi(abi_version: int) -> None:
    if type(abi_version) is not int or abi_version != WEIGHT_ABI_VERSION:
        raise ValueError(
            "unsupported LG-45 native weight ABI: "
            f"{abi_version!r}; expected {WEIGHT_ABI_VERSION}"
        )


def _native_relative_bias_layout(value):
    """Convert semantic (axis, delta, head) bias to native (axis, head, delta)."""

    if len(value.shape) != 3:
        raise ValueError("relative_position_bias must have rank three")
    axes = (0, 2, 1)
    if isinstance(value, jax.ShapeDtypeStruct):
        return jax.ShapeDtypeStruct(
            tuple(value.shape[index] for index in axes),
            value.dtype,
        )
    return jnp.transpose(value, axes)


def native_parameters(
    params,
    *,
    abi_version: int = WEIGHT_ABI_VERSION,
) -> tuple[tuple[str, object], ...]:
    """Return logical tensors in C++ Model constructor-consumption order.

    This is the versioned native storage traversal, distinct from the sorted
    semantic checkpoint traversal returned by named_parameters. Matrix axes
    already use native (output, input) order. Relative-position bias is the
    sole required layout transform: semantic (axis, delta, head) becomes
    native (axis, head, delta).

    The traversal only specifies logical tensor order and layout. It does not
    serialize, quantize, supply q8 scales, or define a weight-file container;
    in particular, the native runtime's random q8 stress stream is not a
    trained-model exporter.
    """

    _require_native_weight_abi(abi_version)
    result: list[tuple[str, object]] = []

    def add(name: str, value) -> None:
        result.append((name, value))

    add("input_plane_gains", params["input_plane_gains"])
    for field in ("w", "b", "norm"):
        add(f"local_stem.{field}", params["local_stem"][field])
    for field in ("w", "b", "norm"):
        add(f"patch_projection.{field}", params["patch_projection"][field])
    add("context_projection_w", params["context_projection_w"])
    add("skip_projection_w", params["skip_projection_w"])
    add("fusion_bias", params["fusion_bias"])

    for field in ("hidden_w", "hidden_b", "norm", "out_w", "out_b"):
        add(f"edge_head.{field}", params["edge_head"][field])
    for head_name in ("build_head", "type_head"):
        for field in ("hidden_w", "hidden_b", "out_w", "out_b"):
            add(f"{head_name}.{field}", params[head_name][field])
    for field in ("w", "b"):
        add(f"value_head.{field}", params["value_head"][field])

    add("learned_tokens", params["learned_tokens"])
    add("token_type_embeddings", params["token_type_embeddings"])
    add(
        "relative_position_bias",
        _native_relative_bias_layout(params["relative_position_bias"]),
    )
    add("final_global_norm", params["final_global_norm"])
    add("final_local_norm", params["final_local_norm"])

    local_fields = (
        "norm",
        "depthwise_b",
        "gate_up_w",
        "down_w",
        "layer_scale",
        "depthwise_w",
    )
    for index, block in enumerate(params["local_encoder"]):
        for field in local_fields:
            add(f"local_encoder.{index}.{field}", block[field])

    history_fields = ("hidden_w", "hidden_b", "out_w", "out_b", "norm")
    for index, encoder in enumerate(params["history_encoders"]):
        for field in history_fields:
            add(f"history_encoders.{index}.{field}", encoder[field])

    global_fields = (
        "attention_norm",
        "query_w",
        "key_w",
        "value_w",
        "attention_out_w",
        "attention_scale",
        "ffn_norm",
        "gate_up_w",
        "down_w",
        "ffn_scale",
    )
    for index, block in enumerate(params["global_blocks"]):
        for field in global_fields:
            add(f"global_blocks.{index}.{field}", block[field])

    for index, block in enumerate(params["local_decoder"]):
        for field in local_fields:
            add(f"local_decoder.{index}.{field}", block[field])

    native_names = tuple(name for name, _ in result)
    semantic_names = tuple(name for name, _ in named_parameters(params))
    if len(native_names) != len(set(native_names)):
        raise ValueError("native LG-45 tensor traversal contains duplicate names")
    if set(native_names) != set(semantic_names):
        missing = sorted(set(semantic_names) - set(native_names))
        extra = sorted(set(native_names) - set(semantic_names))
        raise ValueError(
            f"native LG-45 tensor coverage mismatch: missing={missing}, extra={extra}"
        )
    return tuple(result)


def native_tensor_manifest(
    params,
    *,
    abi_version: int = WEIGHT_ABI_VERSION,
) -> tuple[NativeTensorManifestEntry, ...]:
    """Describe every logical tensor in the selected native weight ABI."""

    entries = []
    for name, value in native_parameters(params, abi_version=abi_version):
        shape = tuple(int(extent) for extent in value.shape)
        entries.append(
            NativeTensorManifestEntry(
                name=name,
                shape=shape,
                size=math.prod(shape),
                dtype=str(jnp.dtype(value.dtype)),
            )
        )
    return tuple(entries)


def parameter_count(params) -> int:
    """Count every scalar in the complete checkpoint tree."""

    return sum(int(value.size) for _, value in named_parameters(params))


def value_support(spec: LG45Spec | None = None) -> jnp.ndarray:
    """Return the public win/draw/loss value-bin support."""

    spec = _resolve_spec(spec)
    return jnp.linspace(-1.0, 1.0, spec.value_bins, dtype=jnp.float32)


def _resolve_compute_dtype(compute_dtype) -> jnp.dtype:
    dtype = jnp.dtype(jnp.bfloat16 if compute_dtype is None else compute_dtype)
    if dtype not in (jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.float32)):
        raise ValueError("LG-45 compute dtype must be bfloat16 or float32")
    return dtype


def _linear(weight, values, compute_dtype) -> jnp.ndarray:
    """Bias-free dense product in the selected low-precision compute dtype."""

    return jnp.matmul(
        values.astype(compute_dtype),
        jnp.swapaxes(weight.astype(compute_dtype), -1, -2),
        precision=jax.lax.Precision.HIGHEST,
    )


def _rms_norm(values, gain) -> jnp.ndarray:
    """RMSNorm with FP32 statistics and affine application."""

    values32 = values.astype(jnp.float32)
    mean_square = jnp.mean(
        jnp.square(values32), axis=-1, keepdims=True, dtype=jnp.float32
    )
    return (
        values32
        * jax.lax.rsqrt(mean_square + jnp.float32(_RMS_EPSILON))
        * gain.astype(jnp.float32)
    )


def _local_block_forward(block, state, spec: LG45Spec, compute_dtype):
    normalized = _rms_norm(state, block["norm"])
    kernel = jnp.transpose(block["depthwise_w"], (1, 2, 0))[:, :, None, :]
    spatial = jax.lax.conv_general_dilated(
        normalized.astype(compute_dtype)[None, :, :, :],
        kernel.astype(compute_dtype),
        window_strides=(1, 1),
        padding="SAME",
        feature_group_count=spec.local_width,
        dimension_numbers=("NHWC", "HWIO", "NHWC"),
        precision=jax.lax.Precision.HIGHEST,
    )[0]
    spatial = spatial + block["depthwise_b"].astype(compute_dtype)
    gate_up = _linear(block["gate_up_w"], spatial, compute_dtype)
    gate, up = jnp.split(gate_up, 2, axis=-1)
    hidden = jax.nn.silu(gate) * up
    update = _linear(block["down_w"], hidden, compute_dtype).astype(jnp.float32)
    return (
        state.astype(jnp.float32)
        + update * block["layer_scale"].astype(jnp.float32)
    )


def _local_encode(params, planes, spec: LG45Spec, compute_dtype):
    scaled = (
        planes.astype(jnp.float32)
        * params["input_plane_gains"][:, None, None]
    )
    convolved = jax.lax.conv_general_dilated(
        scaled.astype(compute_dtype)[None, :, :, :],
        params["local_stem"]["w"].astype(compute_dtype),
        window_strides=(1, 1),
        padding="SAME",
        dimension_numbers=("NCHW", "OIHW", "NCHW"),
        precision=jax.lax.Precision.HIGHEST,
    )[0]
    state = jnp.transpose(convolved, (1, 2, 0))
    state = state + params["local_stem"]["b"].astype(compute_dtype)
    state = _rms_norm(state, params["local_stem"]["norm"])
    for block in params["local_encoder"]:
        state = _local_block_forward(block, state, spec, compute_dtype)
    return state


def _patch_tokens(params, local, spec: LG45Spec, compute_dtype):
    convolved = jax.lax.conv_general_dilated(
        jnp.transpose(local, (2, 0, 1))[None].astype(compute_dtype),
        params["patch_projection"]["w"].astype(compute_dtype),
        window_strides=(spec.patch_size, spec.patch_size),
        padding="VALID",
        dimension_numbers=("NCHW", "OIHW", "NCHW"),
        precision=jax.lax.Precision.HIGHEST,
    )[0]
    patches = jnp.transpose(convolved, (1, 2, 0)).reshape(
        spec.patch_tokens, spec.model_width
    )
    patches = patches + params["patch_projection"]["b"].astype(compute_dtype)
    return _rms_norm(patches, params["patch_projection"]["norm"])


def _history_token(encoder, values, compute_dtype):
    hidden = _linear(encoder["hidden_w"], values, compute_dtype)
    hidden = jax.nn.silu(
        hidden + encoder["hidden_b"].astype(compute_dtype)
    )
    output = _linear(encoder["out_w"], hidden, compute_dtype)
    output = output + encoder["out_b"].astype(compute_dtype)
    return _rms_norm(output, encoder["norm"])


def _token_type_indices(spec: LG45Spec) -> jnp.ndarray:
    special = [min(7, index + 3) for index in range(spec.special_tokens)]
    return jnp.asarray(
        [0] * spec.patch_tokens + [1, 2] + special,
        dtype=jnp.int32,
    )


def _apply_2d_rope(values, spec: LG45Spec) -> jnp.ndarray:
    """Apply the native row/column RoPE layout to spatial tokens only."""

    head_width = spec.model_width // spec.attention_heads
    pair_count = head_width // 2
    axis_pairs = head_width // 4
    side = spec.board_size // spec.patch_size
    rows = (jnp.arange(spec.patch_tokens, dtype=jnp.int32) // side).astype(
        jnp.float32
    )
    cols = (jnp.arange(spec.patch_tokens, dtype=jnp.int32) % side).astype(
        jnp.float32
    )
    pair = jnp.arange(pair_count, dtype=jnp.int32)
    frequencies = jnp.power(
        jnp.float32(_ROPE_BASE),
        -2.0
        * (pair % axis_pairs).astype(jnp.float32)
        / jnp.float32(pair_count),
    )
    position = jnp.where(
        pair[None, :] < axis_pairs,
        rows[:, None],
        cols[:, None],
    )
    angles = position * frequencies[None, :]
    cosine = jnp.cos(angles)[:, None, :]
    sine = jnp.sin(angles)[:, None, :]

    spatial = values[: spec.patch_tokens].astype(jnp.float32).reshape(
        spec.patch_tokens, spec.attention_heads, pair_count, 2
    )
    first, second = spatial[..., 0], spatial[..., 1]
    rotated = jnp.stack(
        (first * cosine - second * sine, first * sine + second * cosine),
        axis=-1,
    ).reshape(spec.patch_tokens, spec.model_width)
    return jnp.concatenate(
        (rotated, values[spec.patch_tokens :].astype(jnp.float32)), axis=0
    )


def _relative_attention_bias(params, spec: LG45Spec) -> jnp.ndarray:
    side = spec.board_size // spec.patch_size
    positions = jnp.arange(spec.patch_tokens, dtype=jnp.int32)
    rows = positions // side
    cols = positions % side
    offset = spec.board_size - 1
    row_index = rows[:, None] - rows[None, :] + offset
    col_index = cols[:, None] - cols[None, :] + offset
    relative = params["relative_position_bias"]
    row_bias = relative[0][row_index]
    col_bias = relative[1][col_index]
    patch_bias = jnp.transpose(row_bias + col_bias, (2, 0, 1))
    result = jnp.zeros(
        (spec.attention_heads, spec.tokens, spec.tokens), dtype=jnp.float32
    )
    return result.at[:, : spec.patch_tokens, : spec.patch_tokens].set(
        patch_bias.astype(jnp.float32)
    )


def _global_block_forward(
    block,
    tokens,
    relative_bias,
    spec: LG45Spec,
    compute_dtype,
):
    normalized = _rms_norm(tokens, block["attention_norm"])
    query = _linear(block["query_w"], normalized, compute_dtype)
    key = _linear(block["key_w"], normalized, compute_dtype)
    query = _apply_2d_rope(query, spec)
    key = _apply_2d_rope(key, spec)
    value = _linear(block["value_w"], normalized, compute_dtype).astype(
        jnp.float32
    )
    head_width = spec.model_width // spec.attention_heads
    query = jnp.transpose(
        query.reshape(spec.tokens, spec.attention_heads, head_width),
        (1, 0, 2),
    )
    key = jnp.transpose(
        key.reshape(spec.tokens, spec.attention_heads, head_width),
        (1, 0, 2),
    )
    value = jnp.transpose(
        value.reshape(spec.tokens, spec.attention_heads, head_width),
        (1, 0, 2),
    )
    logits = jnp.einsum(
        "htd,hsd->hts",
        query,
        key,
        precision=jax.lax.Precision.HIGHEST,
    ) / jnp.sqrt(jnp.float32(head_width))
    probabilities = jax.nn.softmax(
        logits.astype(jnp.float32) + relative_bias, axis=-1
    ).astype(jnp.float32)
    attended = jnp.einsum(
        "hts,hsd->htd",
        probabilities,
        value,
        precision=jax.lax.Precision.HIGHEST,
    )
    attended = jnp.transpose(attended, (1, 0, 2)).reshape(
        spec.tokens, spec.model_width
    )
    attention_update = _linear(
        block["attention_out_w"], attended, compute_dtype
    ).astype(jnp.float32)
    tokens = (
        tokens.astype(jnp.float32)
        + attention_update * block["attention_scale"].astype(jnp.float32)
    )

    normalized = _rms_norm(tokens, block["ffn_norm"])
    gate_up = _linear(block["gate_up_w"], normalized, compute_dtype)
    gate, up = jnp.split(gate_up, 2, axis=-1)
    hidden = jax.nn.silu(gate) * up
    ffn_update = _linear(block["down_w"], hidden, compute_dtype).astype(
        jnp.float32
    )
    return (
        tokens
        + ffn_update * block["ffn_scale"].astype(jnp.float32)
    )


def _local_decode(params, tokens, local_skip, spec: LG45Spec, compute_dtype):
    patches = tokens[: spec.patch_tokens]
    context = _linear(
        params["context_projection_w"], patches, compute_dtype
    ).astype(jnp.float32)
    side = spec.board_size // spec.patch_size
    context = context.reshape(side, side, spec.local_width)
    context = jnp.repeat(context, spec.patch_size, axis=0)
    context = jnp.repeat(context, spec.patch_size, axis=1)
    skip = _linear(
        params["skip_projection_w"], local_skip, compute_dtype
    ).astype(jnp.float32)
    state = jax.nn.silu(
        skip + context + params["fusion_bias"].astype(jnp.float32)
    )
    for block in params["local_decoder"]:
        state = _local_block_forward(block, state, spec, compute_dtype)
    return _rms_norm(state, params["final_local_norm"])


def _direction_vectors(spec: LG45Spec) -> jnp.ndarray:
    direction = jnp.arange(1, 5, dtype=jnp.float32)[:, None]
    channel = jnp.arange(
        1, spec.direction_width + 1, dtype=jnp.float32
    )[None, :]
    return jnp.sin(direction * channel * jnp.float32(_DIRECTION_PHASE))


def _neighbor_features(local) -> jnp.ndarray:
    height, width, _ = local.shape
    padded = jnp.pad(local, ((1, 1), (1, 1), (0, 0)))
    directions = ((-1, 0), (1, 0), (0, -1), (0, 1))
    return jnp.stack(
        tuple(
            padded[
                1 + row_delta : 1 + row_delta + height,
                1 + col_delta : 1 + col_delta + width,
                :,
            ]
            for row_delta, col_delta in directions
        ),
        axis=2,
    )


def _policy_heads(params, local, tokens, spec: LG45Spec, compute_dtype):
    source = jnp.broadcast_to(
        local[:, :, None, :],
        (spec.board_size, spec.board_size, 4, spec.local_width),
    )
    destination = _neighbor_features(local)
    direction = jnp.broadcast_to(
        _direction_vectors(spec)[None, None, :, :],
        (
            spec.board_size,
            spec.board_size,
            4,
            spec.direction_width,
        ),
    )
    edge_rows = jnp.concatenate((source, destination, direction), axis=-1)
    edge_hidden = _linear(
        params["edge_head"]["hidden_w"], edge_rows, compute_dtype
    )
    edge_hidden = edge_hidden + params["edge_head"]["hidden_b"].astype(
        compute_dtype
    )
    edge_hidden = jax.nn.silu(
        _rms_norm(edge_hidden, params["edge_head"]["norm"])
    )
    edge_logits = _linear(
        params["edge_head"]["out_w"], edge_hidden, compute_dtype
    ).astype(jnp.float32)
    edge_logits = edge_logits + params["edge_head"]["out_b"].astype(
        jnp.float32
    )
    move_logits = jnp.transpose(edge_logits, (3, 2, 0, 1)).reshape(
        NUM_MOVE_CHANNELS, spec.board_size, spec.board_size
    )

    build_hidden = _linear(
        params["build_head"]["hidden_w"], local, compute_dtype
    )
    build_hidden = jax.nn.silu(
        build_hidden + params["build_head"]["hidden_b"].astype(compute_dtype)
    )
    build_logits = _linear(
        params["build_head"]["out_w"], build_hidden, compute_dtype
    ).astype(jnp.float32)
    build_logits = (
        build_logits + params["build_head"]["out_b"].astype(jnp.float32)
    )[..., 0]

    policy_index = spec.patch_tokens + spec.history_series
    policy_token = tokens[policy_index]
    type_hidden = _linear(
        params["type_head"]["hidden_w"], policy_token, compute_dtype
    )
    type_hidden = jax.nn.silu(
        type_hidden + params["type_head"]["hidden_b"].astype(compute_dtype)
    )
    type_logits = _linear(
        params["type_head"]["out_w"], type_hidden, compute_dtype
    ).astype(jnp.float32)
    type_logits = type_logits + params["type_head"]["out_b"].astype(
        jnp.float32
    )

    value_token = tokens[policy_index + 1]
    value_logits = _linear(
        params["value_head"]["w"], value_token, compute_dtype
    ).astype(jnp.float32)
    value_logits = value_logits + params["value_head"]["b"].astype(
        jnp.float32
    )
    return move_logits, build_logits, type_logits, value_logits


def _validate_inputs(inputs: LG45ActorInputs, spec: LG45Spec) -> None:
    if not isinstance(inputs, LG45ActorInputs):
        raise TypeError("actor_forward requires LG45ActorInputs")
    board = spec.board_size
    expected_shapes = {
        "planes": (spec.input_planes, board, board),
        "history": (spec.history_series, spec.history_input_width),
        "move_mask8": (NUM_MOVE_CHANNELS, board, board),
        "build_mask": (board, board),
        "active": (board, board),
    }
    float_dtypes = frozenset(
        (jnp.dtype(jnp.float32), jnp.dtype(jnp.bfloat16))
    )
    for name, expected_shape in expected_shapes.items():
        value = getattr(inputs, name)
        if value.shape != expected_shape:
            raise ValueError(
                f"LG-45 actor {name} must have shape {expected_shape}, "
                f"got {value.shape}"
            )
        expected_dtype = (
            float_dtypes if name in ("planes", "history")
            else jnp.dtype(jnp.bool_)
        )
        valid = (
            value.dtype in expected_dtype
            if isinstance(expected_dtype, frozenset)
            else value.dtype == expected_dtype
        )
        if not valid:
            raise TypeError(
                f"LG-45 actor {name} must have dtype {expected_dtype}, "
                f"got {value.dtype}"
            )


def _validate_parameter_tree(params, spec: LG45Spec) -> None:
    if not isinstance(params, dict):
        raise TypeError("params must be an LG-45 parameter dictionary")
    blocks = params.get("global_blocks")
    if not isinstance(blocks, (list, tuple)) or len(blocks) != spec.global_blocks:
        raise ValueError("LG-45 parameter tree must contain all eleven blocks")


def actor_forward(
    params,
    inputs: LG45ActorInputs,
    spec: LG45Spec | None = None,
    *,
    active_depth: int | None = None,
    compute_dtype=None,
) -> LG45Outputs:
    """Run one public actor sample using an active prefix of the full tree."""

    spec = _resolve_spec(spec)
    depth = _resolve_active_depth(active_depth, spec)
    _validate_parameter_tree(params, spec)
    _validate_inputs(inputs, spec)
    dtype = _resolve_compute_dtype(compute_dtype)

    local_skip = _local_encode(params, inputs.planes, spec, dtype)
    patches = _patch_tokens(params, local_skip, spec, dtype)
    history_tokens = jnp.stack(
        tuple(
            _history_token(encoder, inputs.history[index], dtype)
            for index, encoder in enumerate(params["history_encoders"])
        )
    )
    tokens = jnp.concatenate(
        (
            patches,
            history_tokens,
            params["learned_tokens"].astype(jnp.float32),
        ),
        axis=0,
    )
    tokens = (
        tokens.astype(jnp.float32)
        + params["token_type_embeddings"][_token_type_indices(spec)].astype(
            jnp.float32
        )
    )
    relative_bias = _relative_attention_bias(params, spec)
    for block_index in range(depth):
        tokens = _global_block_forward(
            params["global_blocks"][block_index],
            tokens,
            relative_bias,
            spec,
            dtype,
        )
    tokens = _rms_norm(tokens, params["final_global_norm"])

    local = _local_decode(params, tokens, local_skip, spec, dtype)
    move_logits, build_logits, type_logits, value_logits = _policy_heads(
        params, local, tokens, spec, dtype
    )
    probabilities = jax.nn.softmax(value_logits, axis=-1).astype(jnp.float32)
    expected_value = jnp.sum(
        probabilities * value_support(spec), dtype=jnp.float32
    )
    return LG45Outputs(
        move_logits=move_logits.astype(jnp.float32),
        build_logits=build_logits.astype(jnp.float32),
        type_logits=type_logits.astype(jnp.float32),
        value_logits=value_logits.astype(jnp.float32),
        value=expected_value,
    )


def zero_new_block_layer_scales(
    params,
    previous_depth: int,
    active_depth: int,
    spec: LG45Spec | None = None,
):
    """Zero LayerScale only in blocks newly exposed by a depth transition.

    The returned tree has exactly the same leaves and shapes as params.
    Forwarding it at active_depth is exactly equivalent to forwarding the
    original tree at previous_depth until optimization opens the new residual
    branches through their LayerScales.
    """

    spec = _resolve_spec(spec)
    _validate_parameter_tree(params, spec)
    if (
        type(previous_depth) is not int
        or previous_depth not in SUPPORTED_ACTIVE_DEPTHS
    ):
        raise ValueError(
            f"previous_depth must be one of {SUPPORTED_ACTIVE_DEPTHS}"
        )
    active_depth = _resolve_active_depth(active_depth, spec)
    if active_depth <= previous_depth:
        raise ValueError("active_depth must be greater than previous_depth")

    blocks = list(params["global_blocks"])
    for index in range(previous_depth, active_depth):
        block = dict(blocks[index])
        block["attention_scale"] = jnp.zeros_like(block["attention_scale"])
        block["ffn_scale"] = jnp.zeros_like(block["ffn_scale"])
        blocks[index] = block
    result = dict(params)
    result["global_blocks"] = blocks
    return result


def prepare_depth_growth(
    params,
    previous_depth: int,
    active_depth: int,
    spec: LG45Spec | None = None,
):
    """Progressive-training alias for zeroing newly active branches."""

    return zero_new_block_layer_scales(
        params,
        previous_depth=previous_depth,
        active_depth=active_depth,
        spec=spec,
    )


ActorInputs = LG45ActorInputs
ActorOutputs = LG45Outputs

