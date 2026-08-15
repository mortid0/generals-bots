"""Python-only JAX prototype of the LG-45 Cell-Region actor.

The frozen patch actor remains in :mod:`training.lg45.network`.  This module
has an independent ABI-v3 tree, no native exporter, and no resume
compatibility with LG-45 v2.  Its optional v2 transplant is explicitly a
partial initialization with a reset optimizer, not a checkpoint resume.
"""

from __future__ import annotations

import hashlib
import json
import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
import jax.random as jrandom

from training import symmetry as S
from training.lg45 import history as H
from training.lg45 import network as patch_network
from training.lg45.cell_region_spec import (
    CELL_REGION_MODEL_FORMAT,
    CELL_REGION_WEIGHT_ABI_VERSION,
    SUPPORTED_ACTIVE_DEPTHS,
    CellRegionSpec,
)


_COUNT_EPSILON = 1.0e-6
_SMOOTH_EPSILON = 1.0e-30
_ROPE_BASE = 10_000.0

LG45Outputs = patch_network.LG45Outputs


class CellRegionDiagnostics(NamedTuple):
    """Public forward diagnostics; none are recurrent actor state."""

    assignment: jnp.ndarray  # (21, 21, K)
    counts: jnp.ndarray  # (K,)
    centroids: jnp.ndarray  # (K, 2), row then column
    mean: jnp.ndarray  # (K, C)
    smoothmax: jnp.ndarray  # (K, C), zeros in mean-only mode
    active_count: jnp.ndarray  # (), float32


class CellRegionForward(NamedTuple):
    outputs: LG45Outputs
    diagnostics: CellRegionDiagnostics


class RegionAdjacencyRelations(NamedTuple):
    """Distinct geometric and mountain-excluding move relations."""

    geometric_active: jnp.ndarray  # (K, K)
    traversable_move: jnp.ndarray  # (K, K)


class RegionAdjacencyBiases(NamedTuple):
    geometric_active: jnp.ndarray  # (heads, K, K)
    traversable_move: jnp.ndarray  # (heads, K, K)
    combined: jnp.ndarray  # (heads, K, K)


class D4Diagnostic(NamedTuple):
    assignment_max_abs: jnp.ndarray
    assignment_rms: jnp.ndarray
    centroid_max_abs: jnp.ndarray
    move_max_abs: jnp.ndarray
    build_max_abs: jnp.ndarray
    type_max_abs: jnp.ndarray
    value_logits_max_abs: jnp.ndarray
    value_max_abs: jnp.ndarray
    move_kl: jnp.ndarray
    build_kl: jnp.ndarray
    type_kl: jnp.ndarray
    move_argmax_agreement: jnp.ndarray
    build_argmax_agreement: jnp.ndarray


class TensorManifestEntry(NamedTuple):
    name: str
    shape: tuple[int, ...]
    size: int
    dtype: str


def _resolve_spec(spec: CellRegionSpec | None) -> CellRegionSpec:
    if spec is None:
        spec = CellRegionSpec()
    if not isinstance(spec, CellRegionSpec):
        raise TypeError("spec must be a CellRegionSpec or None")
    return spec


def _resolve_active_depth(
    active_depth: int | None, spec: CellRegionSpec
) -> int:
    depth = spec.global_blocks if active_depth is None else active_depth
    if type(depth) is not int or depth not in SUPPORTED_ACTIVE_DEPTHS:
        raise ValueError(
            f"active_depth must be one of {SUPPORTED_ACTIVE_DEPTHS}"
        )
    return depth


def init_actor(key, spec: CellRegionSpec | None = None) -> dict:
    """Initialize one complete eleven-block ABI-v3 parameter tree."""

    spec = _resolve_spec(spec)
    keys = iter(jrandom.split(key, 256))
    c = spec.local_width
    d = spec.model_width
    k = spec.region_count

    params: dict = {
        "input_plane_gains": jnp.ones(
            (spec.input_planes,), dtype=jnp.float32
        ),
        "local_stem": {
            "w": patch_network._normal(
                next(keys),
                (c, spec.input_planes, 3, 3),
                math.sqrt(2.0 / float(spec.input_planes * 9)),
            ),
            "b": jnp.zeros((c,), dtype=jnp.float32),
            "norm": jnp.ones((c,), dtype=jnp.float32),
        },
        "local_encoder": [
            patch_network._local_block_init(keys, spec)
            for _ in range(spec.local_encoder_blocks)
        ],
        "region_assignment": {
            "w": patch_network._weight(
                next(keys), k, c, math.sqrt(1.0 / float(c))
            ),
            "b": jnp.zeros((k,), dtype=jnp.float32),
        },
        "region_pool": {
            "mean_w": patch_network._weight(
                next(keys), d, c, math.sqrt(1.0 / float(c))
            ),
            "bias": jnp.zeros((d,), dtype=jnp.float32),
            "norm": jnp.ones((d,), dtype=jnp.float32),
        },
        "history_encoders": [],
        "learned_tokens": patch_network._normal(
            next(keys), (spec.special_tokens, d), 0.02
        ),
        "token_type_embeddings": patch_network._normal(
            next(keys), (8, d), 0.02
        ),
        "relative_position_bias": jnp.zeros(
            (
                2,
                2 * spec.board_size - 1,
                spec.attention_heads,
            ),
            dtype=jnp.float32,
        ),
        "global_blocks": [],
        "final_global_norm": jnp.ones((d,), dtype=jnp.float32),
        "region_unpool_w": patch_network._weight(
            next(keys), c, d, math.sqrt(1.0 / float(d))
        ),
        "local_decoder": [
            patch_network._local_block_init(keys, spec)
            for _ in range(spec.local_decoder_blocks)
        ],
        "final_local_norm": jnp.ones((c,), dtype=jnp.float32),
    }
    # Consume the optional branch key in both modes so every shared tensor has
    # identical initialization under a matched seed.
    smooth_key = next(keys)
    if spec.pooling_mode == "three_stat":
        params["region_pool"].update(
            {
                "smooth_w": patch_network._weight(
                    smooth_key, d, c, math.sqrt(1.0 / float(c))
                ),
                # This is an FP16 nonmatrix vector in the audited packed
                # layout.  It is FP32 in the training master tree.
                "count_w": jnp.zeros((d,), dtype=jnp.float32),
            }
        )

    for _ in range(spec.history_series):
        params["history_encoders"].append(
            {
                "hidden_w": patch_network._weight(
                    next(keys),
                    spec.history_hidden,
                    spec.history_input_width,
                    math.sqrt(2.0 / float(spec.history_input_width)),
                ),
                "hidden_b": jnp.zeros(
                    (spec.history_hidden,), dtype=jnp.float32
                ),
                "out_w": patch_network._weight(
                    next(keys),
                    d,
                    spec.history_hidden,
                    math.sqrt(1.0 / float(spec.history_hidden)),
                ),
                "out_b": jnp.zeros((d,), dtype=jnp.float32),
                "norm": jnp.ones((d,), dtype=jnp.float32),
            }
        )

    params["global_blocks"] = [
        patch_network._global_block_init(keys, spec)
        for _ in range(spec.global_blocks)
    ]
    params["edge_head"] = {
        "hidden_w": patch_network._weight(
            next(keys),
            spec.edge_hidden,
            2 * c + spec.direction_width,
            math.sqrt(2.0 / float(2 * c + spec.direction_width)),
        ),
        "hidden_b": jnp.zeros((spec.edge_hidden,), dtype=jnp.float32),
        "norm": jnp.ones((spec.edge_hidden,), dtype=jnp.float32),
        "out_w": patch_network._weight(
            next(keys),
            2,
            spec.edge_hidden,
            math.sqrt(1.0 / float(spec.edge_hidden)),
        ),
        "out_b": jnp.zeros((2,), dtype=jnp.float32),
    }
    params["build_head"] = {
        "hidden_w": patch_network._weight(
            next(keys),
            spec.build_hidden,
            c,
            math.sqrt(2.0 / float(c)),
        ),
        "hidden_b": jnp.zeros((spec.build_hidden,), dtype=jnp.float32),
        "out_w": patch_network._weight(
            next(keys),
            1,
            spec.build_hidden,
            math.sqrt(1.0 / float(spec.build_hidden)),
        ),
        "out_b": jnp.zeros((1,), dtype=jnp.float32),
    }
    params["type_head"] = {
        "hidden_w": patch_network._weight(
            next(keys),
            spec.type_hidden,
            d,
            math.sqrt(2.0 / float(d)),
        ),
        "hidden_b": jnp.zeros((spec.type_hidden,), dtype=jnp.float32),
        "out_w": patch_network._weight(
            next(keys),
            spec.action_types,
            spec.type_hidden,
            math.sqrt(1.0 / float(spec.type_hidden)),
        ),
        "out_b": jnp.zeros((spec.action_types,), dtype=jnp.float32),
    }
    params["value_head"] = {
        "w": patch_network._weight(
            next(keys),
            spec.value_bins,
            d,
            math.sqrt(1.0 / float(d)),
        ),
        "b": jnp.zeros((spec.value_bins,), dtype=jnp.float32),
    }
    return params


def named_parameters(params) -> tuple[tuple[str, object], ...]:
    """Return a stable sorted semantic traversal."""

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


def parameter_count(params) -> int:
    return sum(int(value.size) for _, value in named_parameters(params))


def abstract_parameters(spec: CellRegionSpec | None = None):
    """Return the full parameter tree as ShapeDtypeStruct leaves."""

    spec = _resolve_spec(spec)
    key = jax.ShapeDtypeStruct((2,), jnp.uint32)
    return jax.eval_shape(lambda value: init_actor(value, spec), key)


def tensor_manifest(
    params,
) -> tuple[TensorManifestEntry, ...]:
    entries = []
    for name, value in named_parameters(params):
        shape = tuple(int(extent) for extent in value.shape)
        entries.append(
            TensorManifestEntry(
                name=name,
                shape=shape,
                size=math.prod(shape),
                dtype=str(jnp.dtype(value.dtype)),
            )
        )
    return tuple(entries)


def semantic_manifest(spec: CellRegionSpec | None = None) -> dict[str, object]:
    """Return a canonical Python-only ABI-v3 semantic manifest."""

    spec = _resolve_spec(spec)
    entries = tensor_manifest(abstract_parameters(spec))
    core: dict[str, object] = {
        "format": f"{CELL_REGION_MODEL_FORMAT}-semantic-manifest",
        "version": 1,
        "weight_abi_version": CELL_REGION_WEIGHT_ABI_VERSION,
        "native_export_supported": False,
        "checkpoint_compatibility": "separate-v3-lineage",
        "architecture_scope": {
            "prototype": "adaptive-cell-region",
            "local_encoder": "ordinary-convolution",
            "absolute_coordinate_input_planes": True,
            "exact_d4_equivariant": False,
            "full_topology_bias": False,
            "later_exact_model_requires_separate_abi": True,
        },
        "spec": spec.to_dict(),
        "operator": {
            "assignment": "active-masked-cell-softmax-over-fixed-region-ids",
            "pooling": spec.pooling_mode,
            "three_stat_order": (
                ["mean", "smoothmax", "log1p-count"]
                if spec.pooling_mode == "three_stat"
                else ["mean"]
            ),
            "sum_reconstruction": "count-times-mean",
            "projection": (
                "split-aligned-mean-smooth-count"
                if spec.pooling_mode == "three_stat"
                else "aligned-mean-only"
            ),
            "position": "centroid-scaled-continuous-2d-rope",
            "rope_centroid_scale": spec.centroid_rope_scale,
            "relation": "bilinear-factorized-2x41xheads",
            "relative_bias_centroid_scale": (
                spec.relative_bias_centroid_scale
            ),
            "unpool": "same-assignment-then-direct-cell-skip",
            "adjacency_bias_mainline": "off",
            "adjacency_hook": (
                "geometric-active-and-mountain-excluding-traversable-distinct"
            ),
            "initialization": {
                "from_scratch_extra_decoder_layer_scale": 0.02,
                "partial_v2_extra_decoder_layer_scale": 0.0,
                "partial_v2_zeroed_decoder_blocks": list(
                    range(3, spec.local_decoder_blocks)
                ),
            },
        },
        "fixed_region_channel_ids": list(range(spec.region_count)),
        "parameter_count": sum(entry.size for entry in entries),
        "mac_count": spec.mac_count(),
        "tensors": [
            {
                "name": entry.name,
                "shape": list(entry.shape),
                "size": entry.size,
                "dtype": entry.dtype,
            }
            for entry in entries
        ],
    }
    encoded = json.dumps(
        core, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    result = dict(core)
    result["semantic_sha256"] = hashlib.sha256(encoded).hexdigest()
    return result


def canonical_model_config(
    spec: CellRegionSpec | None = None,
) -> dict[str, object]:
    """Return the compact canonical config bound to the semantic manifest."""

    spec = _resolve_spec(spec)
    manifest = semantic_manifest(spec)
    return {
        "format": f"{CELL_REGION_MODEL_FORMAT}-model",
        "version": CELL_REGION_WEIGHT_ABI_VERSION,
        "name": f"lg-45-cell-region-k{spec.region_count}",
        "status": "python-only-prototype-no-native-export",
        "weight_abi_version": CELL_REGION_WEIGHT_ABI_VERSION,
        "semantic_sha256": manifest["semantic_sha256"],
        "architecture_scope": manifest["architecture_scope"],
        "spec": manifest["spec"],
        "operator": manifest["operator"],
        "fixed_region_channel_ids": manifest["fixed_region_channel_ids"],
        "one_full_parameter_tree": True,
        "training_active_depths": list(SUPPORTED_ACTIVE_DEPTHS),
        "deployed_parameter_count": manifest["parameter_count"],
        "worst_case_macs_per_reply": manifest["mac_count"],
    }


def _validate_parameter_tree(params, spec: CellRegionSpec) -> None:
    if not isinstance(params, dict):
        raise TypeError("params must be a Cell-Region parameter dictionary")
    blocks = params.get("global_blocks")
    if not isinstance(blocks, (list, tuple)) or len(blocks) != 11:
        raise ValueError("Cell-Region parameter tree must contain eleven blocks")
    decoder = params.get("local_decoder")
    if (
        not isinstance(decoder, (list, tuple))
        or len(decoder) != spec.local_decoder_blocks
    ):
        raise ValueError("Cell-Region decoder depth does not match the spec")
    expected_pool = (
        frozenset(("mean_w", "smooth_w", "count_w", "bias", "norm"))
        if spec.pooling_mode == "three_stat"
        else frozenset(("mean_w", "bias", "norm"))
    )
    if frozenset(params.get("region_pool", ())) != expected_pool:
        raise ValueError("Cell-Region pooling tree does not match pooling_mode")


def _validate_inputs(inputs: H.LG45ActorInputs, spec: CellRegionSpec) -> None:
    patch_network._validate_inputs(inputs, spec)
    if inputs.history.shape != (2, 2400):
        raise ValueError("Cell-Region history must have shape (2, 2400)")


def _centroids(
    assignment_flat: jnp.ndarray,
    counts: jnp.ndarray,
    spec: CellRegionSpec,
) -> jnp.ndarray:
    rows = jnp.repeat(
        jnp.arange(spec.board_size, dtype=jnp.float32),
        spec.board_size,
    )
    cols = jnp.tile(
        jnp.arange(spec.board_size, dtype=jnp.float32),
        spec.board_size,
    )
    safe_counts = jnp.maximum(counts, jnp.float32(_COUNT_EPSILON))
    row = jnp.matmul(
        jnp.swapaxes(assignment_flat, 0, 1), rows
    ) / safe_counts
    col = jnp.matmul(
        jnp.swapaxes(assignment_flat, 0, 1), cols
    ) / safe_counts
    result = jnp.stack((row, col), axis=-1)
    return jnp.where(
        (counts > jnp.float32(_COUNT_EPSILON))[:, None],
        result,
        jnp.float32(0.0),
    )


def _region_tokens(
    params,
    local: jnp.ndarray,
    active: jnp.ndarray,
    spec: CellRegionSpec,
    compute_dtype,
) -> tuple[jnp.ndarray, CellRegionDiagnostics]:
    c = spec.local_width
    flat = local.reshape(spec.cells, c).astype(jnp.float32)
    active_flat = active.reshape(spec.cells)
    logits = patch_network._linear(
        params["region_assignment"]["w"], flat, compute_dtype
    )
    logits = logits + params["region_assignment"]["b"].astype(compute_dtype)
    assignment = jax.nn.softmax(logits.astype(jnp.float32), axis=-1)
    assignment = jnp.where(
        active_flat[:, None], assignment, jnp.float32(0.0)
    )
    counts = jnp.sum(assignment, axis=0, dtype=jnp.float32)
    safe_counts = jnp.maximum(counts, jnp.float32(_COUNT_EPSILON))
    weighted_sum = jnp.matmul(
        jnp.swapaxes(assignment, 0, 1),
        flat,
        precision=jax.lax.Precision.HIGHEST,
    )
    mean = weighted_sum / safe_counts[:, None]
    valid = counts > jnp.float32(_COUNT_EPSILON)
    mean = jnp.where(valid[:, None], mean, jnp.float32(0.0))

    projected = patch_network._linear(
        params["region_pool"]["mean_w"], mean, compute_dtype
    )
    smoothmax = jnp.zeros_like(mean)
    if spec.pooling_mode == "three_stat":
        tau = jnp.float32(spec.smoothmax_tau)
        scaled = flat / tau
        any_active = jnp.any(active_flat)
        maximum = jnp.max(
            jnp.where(
                active_flat[:, None], scaled, jnp.float32(-1.0e30)
            ),
            axis=0,
        )
        maximum = jnp.where(any_active, maximum, jnp.float32(0.0))
        exponential = jnp.where(
            active_flat[:, None],
            jnp.exp(scaled - maximum[None, :]),
            jnp.float32(0.0),
        )
        smooth_sum = jnp.matmul(
            jnp.swapaxes(assignment, 0, 1),
            exponential,
            precision=jax.lax.Precision.HIGHEST,
        )
        smooth_normalized = smooth_sum / safe_counts[:, None]
        smoothmax = tau * (
            jnp.log(
                jnp.maximum(
                    smooth_normalized, jnp.float32(_SMOOTH_EPSILON)
                )
            )
            + maximum[None, :]
        )
        smoothmax = jnp.where(
            valid[:, None], smoothmax, jnp.float32(0.0)
        )
        projected = projected + patch_network._linear(
            params["region_pool"]["smooth_w"], smoothmax, compute_dtype
        )
        projected = projected + (
            jnp.log1p(counts)[:, None]
            * params["region_pool"]["count_w"].astype(jnp.float32)[None, :]
        )
    projected = (
        projected
        + params["region_pool"]["bias"].astype(jnp.float32)[None, :]
    )
    tokens = patch_network._rms_norm(
        projected, params["region_pool"]["norm"]
    )
    centroids = _centroids(assignment, counts, spec)
    diagnostics = CellRegionDiagnostics(
        assignment=assignment.reshape(
            spec.board_size, spec.board_size, spec.region_count
        ),
        counts=counts,
        centroids=centroids,
        mean=mean,
        smoothmax=smoothmax,
        active_count=jnp.sum(active_flat, dtype=jnp.float32),
    )
    return tokens, diagnostics


def _token_type_indices(spec: CellRegionSpec) -> jnp.ndarray:
    special = [min(7, index + 3) for index in range(spec.special_tokens)]
    return jnp.asarray(
        [0] * spec.region_count + [1, 2] + special,
        dtype=jnp.int32,
    )


def apply_continuous_rope(
    values: jnp.ndarray,
    centroids: jnp.ndarray,
    spec: CellRegionSpec,
) -> jnp.ndarray:
    """Apply continuous centroid-scaled 2-D RoPE to region tokens only."""

    head_width = spec.model_width // spec.attention_heads
    pair_count = head_width // 2
    axis_pairs = head_width // 4
    pair = jnp.arange(pair_count, dtype=jnp.int32)
    frequencies = jnp.power(
        jnp.float32(_ROPE_BASE),
        -2.0
        * (pair % axis_pairs).astype(jnp.float32)
        / jnp.float32(pair_count),
    )
    scaled = centroids.astype(jnp.float32) * jnp.float32(
        spec.centroid_rope_scale
    )
    position = jnp.where(
        pair[None, :] < axis_pairs,
        scaled[:, 0, None],
        scaled[:, 1, None],
    )
    angles = position * frequencies[None, :]
    cosine = jnp.cos(angles)[:, None, :]
    sine = jnp.sin(angles)[:, None, :]
    spatial = values[: spec.region_count].astype(jnp.float32).reshape(
        spec.region_count,
        spec.attention_heads,
        pair_count,
        2,
    )
    first, second = spatial[..., 0], spatial[..., 1]
    rotated = jnp.stack(
        (
            first * cosine - second * sine,
            first * sine + second * cosine,
        ),
        axis=-1,
    ).reshape(spec.region_count, spec.model_width)
    return jnp.concatenate(
        (rotated, values[spec.region_count :].astype(jnp.float32)),
        axis=0,
    )


def continuous_relative_attention_bias(
    relative: jnp.ndarray,
    centroids: jnp.ndarray,
    spec: CellRegionSpec,
    *,
    extra_region_bias: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """Bilinearly reuse the 656-value factorized cell-delta table."""

    expected = (
        2,
        2 * spec.board_size - 1,
        spec.attention_heads,
    )
    if relative.shape != expected:
        raise ValueError(
            f"relative bias must have shape {expected}, got {relative.shape}"
        )
    offset = spec.board_size - 1

    def interpolate(axis: int, delta: jnp.ndarray) -> jnp.ndarray:
        position = jnp.clip(
            delta + jnp.float32(offset),
            jnp.float32(0.0),
            jnp.float32(2 * offset),
        )
        lower = jnp.floor(position).astype(jnp.int32)
        upper = jnp.minimum(lower + 1, jnp.int32(2 * offset))
        fraction = position - lower.astype(jnp.float32)
        low_value = jnp.take(relative[axis], lower, axis=0)
        high_value = jnp.take(relative[axis], upper, axis=0)
        return low_value + (
            high_value - low_value
        ) * fraction[..., None]

    relation_centroids = centroids.astype(jnp.float32) * jnp.float32(
        spec.relative_bias_centroid_scale
    )
    row_delta = (
        relation_centroids[:, 0, None]
        - relation_centroids[None, :, 0]
    )
    col_delta = (
        relation_centroids[:, 1, None]
        - relation_centroids[None, :, 1]
    )
    region = jnp.transpose(
        interpolate(0, row_delta) + interpolate(1, col_delta),
        (2, 0, 1),
    )
    if extra_region_bias is not None:
        expected_extra = (
            spec.attention_heads,
            spec.region_count,
            spec.region_count,
        )
        if extra_region_bias.shape != expected_extra:
            raise ValueError(
                "extra_region_bias must have shape "
                f"{expected_extra}, got {extra_region_bias.shape}"
            )
        region = region + extra_region_bias.astype(jnp.float32)
    result = jnp.zeros(
        (spec.attention_heads, spec.tokens, spec.tokens),
        dtype=jnp.float32,
    )
    return result.at[
        :, : spec.region_count, : spec.region_count
    ].set(region)


def _global_block_forward(
    block,
    tokens: jnp.ndarray,
    centroids: jnp.ndarray,
    relative_bias: jnp.ndarray,
    spec: CellRegionSpec,
    compute_dtype,
) -> jnp.ndarray:
    normalized = patch_network._rms_norm(
        tokens, block["attention_norm"]
    )
    query = patch_network._linear(
        block["query_w"], normalized, compute_dtype
    )
    key = patch_network._linear(
        block["key_w"], normalized, compute_dtype
    )
    query = apply_continuous_rope(query, centroids, spec)
    key = apply_continuous_rope(key, centroids, spec)
    value = patch_network._linear(
        block["value_w"], normalized, compute_dtype
    ).astype(jnp.float32)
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
        logits.astype(jnp.float32) + relative_bias,
        axis=-1,
    )
    attended = jnp.einsum(
        "hts,hsd->htd",
        probabilities,
        value,
        precision=jax.lax.Precision.HIGHEST,
    )
    attended = jnp.transpose(attended, (1, 0, 2)).reshape(
        spec.tokens, spec.model_width
    )
    attention_update = patch_network._linear(
        block["attention_out_w"], attended, compute_dtype
    ).astype(jnp.float32)
    tokens = (
        tokens.astype(jnp.float32)
        + attention_update * block["attention_scale"].astype(jnp.float32)
    )
    normalized = patch_network._rms_norm(tokens, block["ffn_norm"])
    gate_up = patch_network._linear(
        block["gate_up_w"], normalized, compute_dtype
    )
    gate, up = jnp.split(gate_up, 2, axis=-1)
    hidden = jax.nn.silu(gate) * up
    update = patch_network._linear(
        block["down_w"], hidden, compute_dtype
    ).astype(jnp.float32)
    return tokens + update * block["ffn_scale"].astype(jnp.float32)


def _local_decode(
    params,
    tokens: jnp.ndarray,
    assignment: jnp.ndarray,
    local_skip: jnp.ndarray,
    spec: CellRegionSpec,
    compute_dtype,
) -> jnp.ndarray:
    region_local = patch_network._linear(
        params["region_unpool_w"],
        tokens[: spec.region_count],
        compute_dtype,
    ).astype(jnp.float32)
    assignment_flat = assignment.reshape(spec.cells, spec.region_count)
    context = jnp.matmul(
        assignment_flat,
        region_local,
        precision=jax.lax.Precision.HIGHEST,
    ).reshape(spec.board_size, spec.board_size, spec.local_width)
    state = jax.nn.silu(local_skip.astype(jnp.float32) + context)
    for block in params["local_decoder"]:
        state = patch_network._local_block_forward(
            block, state, spec, compute_dtype
        )
    return patch_network._rms_norm(
        state, params["final_local_norm"]
    )


def value_support(spec: CellRegionSpec) -> jnp.ndarray:
    return jnp.linspace(
        -1.0, 1.0, spec.value_bins, dtype=jnp.float32
    )


def actor_forward_with_diagnostics(
    params,
    inputs: H.LG45ActorInputs,
    spec: CellRegionSpec | None = None,
    *,
    active_depth: int | None = None,
    compute_dtype=None,
    extra_region_bias: jnp.ndarray | None = None,
) -> CellRegionForward:
    """Run one public actor sample and return non-recurrent region diagnostics."""

    spec = _resolve_spec(spec)
    depth = _resolve_active_depth(active_depth, spec)
    _validate_parameter_tree(params, spec)
    _validate_inputs(inputs, spec)
    dtype = patch_network._resolve_compute_dtype(compute_dtype)

    # Fail closed against arbitrary values in inactive canvas cells.
    masked_planes = jnp.where(
        inputs.active[None, :, :],
        inputs.planes,
        jnp.float32(0.0),
    )
    local_skip = patch_network._local_encode(
        params, masked_planes, spec, dtype
    )
    regions, diagnostics = _region_tokens(
        params, local_skip, inputs.active, spec, dtype
    )
    history_tokens = jnp.stack(
        tuple(
            patch_network._history_token(
                encoder, inputs.history[index], dtype
            )
            for index, encoder in enumerate(params["history_encoders"])
        )
    )
    tokens = jnp.concatenate(
        (
            regions,
            history_tokens,
            params["learned_tokens"].astype(jnp.float32),
        ),
        axis=0,
    )
    tokens = (
        tokens
        + params["token_type_embeddings"][
            _token_type_indices(spec)
        ].astype(jnp.float32)
    )
    relative_bias = continuous_relative_attention_bias(
        params["relative_position_bias"],
        diagnostics.centroids,
        spec,
        extra_region_bias=extra_region_bias,
    )
    for index in range(depth):
        tokens = _global_block_forward(
            params["global_blocks"][index],
            tokens,
            diagnostics.centroids,
            relative_bias,
            spec,
            dtype,
        )
    tokens = patch_network._rms_norm(
        tokens, params["final_global_norm"]
    )
    local = _local_decode(
        params,
        tokens,
        diagnostics.assignment,
        local_skip,
        spec,
        dtype,
    )
    move, build, type_logits, value_logits = (
        patch_network._policy_heads(
            params, local, tokens, spec, dtype
        )
    )
    probabilities = jax.nn.softmax(value_logits, axis=-1)
    value = jnp.sum(
        probabilities * value_support(spec), dtype=jnp.float32
    )
    outputs = LG45Outputs(
        move_logits=move.astype(jnp.float32),
        build_logits=build.astype(jnp.float32),
        type_logits=type_logits.astype(jnp.float32),
        value_logits=value_logits.astype(jnp.float32),
        value=value.astype(jnp.float32),
    )
    return CellRegionForward(outputs=outputs, diagnostics=diagnostics)


def actor_forward(
    params,
    inputs: H.LG45ActorInputs,
    spec: CellRegionSpec | None = None,
    *,
    active_depth: int | None = None,
    compute_dtype=None,
    extra_region_bias: jnp.ndarray | None = None,
) -> LG45Outputs:
    return actor_forward_with_diagnostics(
        params,
        inputs,
        spec,
        active_depth=active_depth,
        compute_dtype=compute_dtype,
        extra_region_bias=extra_region_bias,
    ).outputs


def _normalized_region_adjacency(
    assignment: jnp.ndarray,
    node_mask: jnp.ndarray,
) -> jnp.ndarray:
    masked = assignment * node_mask[..., None].astype(jnp.float32)
    horizontal_mask = node_mask[:, :-1] & node_mask[:, 1:]
    vertical_mask = node_mask[:-1, :] & node_mask[1:, :]

    def pair(left, right, mask):
        weighted_left = left * mask[..., None].astype(jnp.float32)
        weighted_right = right * mask[..., None].astype(jnp.float32)
        forward = jnp.einsum(
            "...k,...l->kl",
            weighted_left,
            weighted_right,
            precision=jax.lax.Precision.HIGHEST,
        )
        return forward + jnp.swapaxes(forward, 0, 1)

    raw = pair(
        masked[:, :-1, :],
        masked[:, 1:, :],
        horizontal_mask,
    ) + pair(
        masked[:-1, :, :],
        masked[1:, :, :],
        vertical_mask,
    )
    counts = jnp.sum(masked, axis=(0, 1), dtype=jnp.float32)
    denominator = jnp.sqrt(
        jnp.maximum(
            counts[:, None] * counts[None, :],
            jnp.float32(_COUNT_EPSILON),
        )
    )
    return raw / denominator


def region_adjacency_relations(
    assignment: jnp.ndarray,
    *,
    active: jnp.ndarray,
    traversable: jnp.ndarray,
) -> RegionAdjacencyRelations:
    """Build distinct active-geometry and traversable-move region graphs.

    `traversable` must already exclude mountains and any other cells through
    which a move edge is impossible.  It is intersected with `active` here;
    the geometric graph intentionally uses active cells regardless of
    mountain status.
    """

    if assignment.ndim != 3:
        raise ValueError("assignment must have shape (H, W, K)")
    if active.shape != assignment.shape[:2]:
        raise ValueError("active shape must match assignment spatial axes")
    if traversable.shape != active.shape:
        raise ValueError("traversable shape must match active")
    if active.dtype != jnp.bool_ or traversable.dtype != jnp.bool_:
        raise TypeError("active and traversable must be boolean")
    return RegionAdjacencyRelations(
        geometric_active=_normalized_region_adjacency(
            assignment, active
        ),
        traversable_move=_normalized_region_adjacency(
            assignment, active & traversable
        ),
    )


def region_adjacency_bias_hook(
    relations: RegionAdjacencyRelations,
    *,
    geometric_head_scales: jnp.ndarray,
    traversable_head_scales: jnp.ndarray,
) -> RegionAdjacencyBiases:
    """Turn diagnostic relations into an optional per-head region bias.

    These scales are external to the audited mainline parameter tree.  Calling
    this hook therefore never changes the clean K32/K40 ledger implicitly.
    """

    if not isinstance(relations, RegionAdjacencyRelations):
        raise TypeError("relations must be RegionAdjacencyRelations")
    geometric_head_scales = jnp.asarray(
        geometric_head_scales, jnp.float32
    )
    traversable_head_scales = jnp.asarray(
        traversable_head_scales, jnp.float32
    )
    if (
        geometric_head_scales.ndim != 1
        or traversable_head_scales.shape != geometric_head_scales.shape
    ):
        raise ValueError("adjacency head scales must be equal-length vectors")
    geometric = (
        geometric_head_scales[:, None, None]
        * relations.geometric_active[None, :, :]
    )
    traversable = (
        traversable_head_scales[:, None, None]
        * relations.traversable_move[None, :, :]
    )
    return RegionAdjacencyBiases(
        geometric_active=geometric,
        traversable_move=traversable,
        combined=geometric + traversable,
    )


def _distribution_kl(first: jnp.ndarray, second: jnp.ndarray) -> jnp.ndarray:
    first = first.reshape(-1).astype(jnp.float32)
    second = second.reshape(-1).astype(jnp.float32)
    log_first = jax.nn.log_softmax(first)
    log_second = jax.nn.log_softmax(second)
    probability = jnp.exp(log_first)
    return jnp.sum(
        probability * (log_first - log_second), dtype=jnp.float32
    )


def d4_diagnostic(
    params,
    inputs: H.LG45ActorInputs,
    symmetry: int,
    spec: CellRegionSpec | None = None,
    *,
    active_depth: int = 3,
    compute_dtype=None,
) -> D4Diagnostic:
    """Measure, but do not assume, D4 equivariance for one public input."""

    spec = _resolve_spec(spec)
    if type(symmetry) is not int or symmetry not in range(S.NUM_SYMS):
        raise ValueError("symmetry must lie in 0..7")
    base = actor_forward_with_diagnostics(
        params,
        inputs,
        spec,
        active_depth=active_depth,
        compute_dtype=compute_dtype,
    )
    transformed_inputs = H.transform_actor_inputs(inputs, symmetry)
    transformed = actor_forward_with_diagnostics(
        params,
        transformed_inputs,
        spec,
        active_depth=active_depth,
        compute_dtype=compute_dtype,
    )
    expected_assignment = jnp.moveaxis(
        S.transform_plane(
            jnp.moveaxis(base.diagnostics.assignment, -1, 0),
            symmetry,
        ),
        0,
        -1,
    )
    expected_counts = jnp.sum(
        expected_assignment, axis=(0, 1), dtype=jnp.float32
    )
    expected_centroids = _centroids(
        expected_assignment.reshape(spec.cells, spec.region_count),
        expected_counts,
        spec,
    )
    expected_move = S.transform_move_channels(
        base.outputs.move_logits, symmetry
    )
    expected_build = S.transform_plane(
        base.outputs.build_logits, symmetry
    )

    def max_abs(first, second):
        return jnp.max(jnp.abs(first - second))

    assignment_delta = (
        expected_assignment - transformed.diagnostics.assignment
    )
    return D4Diagnostic(
        assignment_max_abs=jnp.max(jnp.abs(assignment_delta)),
        assignment_rms=jnp.sqrt(
            jnp.mean(jnp.square(assignment_delta), dtype=jnp.float32)
        ),
        centroid_max_abs=max_abs(
            expected_centroids, transformed.diagnostics.centroids
        ),
        move_max_abs=max_abs(
            expected_move, transformed.outputs.move_logits
        ),
        build_max_abs=max_abs(
            expected_build, transformed.outputs.build_logits
        ),
        type_max_abs=max_abs(
            base.outputs.type_logits, transformed.outputs.type_logits
        ),
        value_logits_max_abs=max_abs(
            base.outputs.value_logits,
            transformed.outputs.value_logits,
        ),
        value_max_abs=max_abs(
            base.outputs.value, transformed.outputs.value
        ),
        move_kl=_distribution_kl(
            expected_move, transformed.outputs.move_logits
        ),
        build_kl=_distribution_kl(
            expected_build, transformed.outputs.build_logits
        ),
        type_kl=_distribution_kl(
            base.outputs.type_logits, transformed.outputs.type_logits
        ),
        move_argmax_agreement=(
            jnp.argmax(expected_move)
            == jnp.argmax(transformed.outputs.move_logits)
        ),
        build_argmax_agreement=(
            jnp.argmax(expected_build)
            == jnp.argmax(transformed.outputs.build_logits)
        ),
    )


def _v2_copy_permitted(name: str) -> bool:
    if name.startswith("region_") or name == "relative_position_bias":
        return False
    if name.startswith("local_decoder."):
        index = int(name.split(".", 2)[1])
        return index < 3
    return True


def partial_initialization_ledger_from_v2(
    v2_params,
    spec: CellRegionSpec | None = None,
) -> dict[str, int]:
    """Derive exact copy/fresh counts from names, shapes, and dtypes only."""

    spec = _resolve_spec(spec)
    source = dict(named_parameters(v2_params))
    copied_tensors = 0
    fresh_tensors = 0
    copied_parameters = 0
    fresh_parameters = 0
    for name, value in named_parameters(abstract_parameters(spec)):
        candidate = source.get(name)
        compatible = (
            _v2_copy_permitted(name)
            and candidate is not None
            and tuple(candidate.shape) == tuple(value.shape)
            and jnp.dtype(candidate.dtype) == jnp.dtype(value.dtype)
        )
        if compatible:
            copied_tensors += 1
            copied_parameters += int(value.size)
        else:
            fresh_tensors += 1
            fresh_parameters += int(value.size)
    return {
        "copied_tensor_count": copied_tensors,
        "fresh_tensor_count": fresh_tensors,
        "copied_parameter_count": copied_parameters,
        "fresh_parameter_count": fresh_parameters,
        "total_parameter_count": copied_parameters + fresh_parameters,
    }


def partial_initialize_from_v2(
    v2_params,
    key,
    spec: CellRegionSpec | None = None,
    *,
    parent_sha256: str,
) -> tuple[dict, dict[str, object]]:
    """Copy compatible v2 tensors into a freshly initialized v3 tree.

    Region assignment/pooling/unpool tensors, the relative-position table,
    and decoder blocks 3-5 are never copied.  The new blocks' internal weights
    remain freshly random, but their LayerScale vectors are zeroed so each new
    residual block starts as an exact identity.  Random-from-scratch v3 keeps
    the ordinary 0.02 LayerScale initialization.  The returned lineage
    explicitly requires a reset optimizer and labels the operation partial
    initialization, never resume.  Fair final comparisons should instead use
    matched random seeds.
    """

    spec = _resolve_spec(spec)
    if (
        not isinstance(parent_sha256, str)
        or len(parent_sha256) != 64
        or any(character not in "0123456789abcdef" for character in parent_sha256)
    ):
        raise ValueError("parent_sha256 must be 64 lowercase hexadecimal digits")
    fresh = init_actor(key, spec)
    source = dict(named_parameters(v2_params))
    copied_names: list[str] = []
    fresh_names: list[str] = []

    def rebuild(value, path):
        if isinstance(value, dict):
            return {
                name: rebuild(child, (*path, name))
                for name, child in value.items()
            }
        if isinstance(value, list):
            return [
                rebuild(child, (*path, str(index)))
                for index, child in enumerate(value)
            ]
        if isinstance(value, tuple):
            return tuple(
                rebuild(child, (*path, str(index)))
                for index, child in enumerate(value)
            )
        name = ".".join(path)
        candidate = source.get(name)
        compatible = (
            _v2_copy_permitted(name)
            and candidate is not None
            and tuple(candidate.shape) == tuple(value.shape)
            and jnp.dtype(candidate.dtype) == jnp.dtype(value.dtype)
        )
        if compatible:
            copied_names.append(name)
            return candidate
        fresh_names.append(name)
        return value

    result = rebuild(fresh, ())
    decoder = list(result["local_decoder"])
    for index in range(3, len(decoder)):
        block = dict(decoder[index])
        block["layer_scale"] = jnp.zeros_like(block["layer_scale"])
        decoder[index] = block
    result = dict(result)
    result["local_decoder"] = decoder
    sizes = dict(
        (name, int(value.size)) for name, value in named_parameters(result)
    )
    copied_count = sum(sizes[name] for name in copied_names)
    fresh_count = sum(sizes[name] for name in fresh_names)

    def names_sha256(names: list[str]) -> str:
        payload = json.dumps(
            sorted(names), separators=(",", ":")
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    lineage: dict[str, object] = {
        "format": f"{CELL_REGION_MODEL_FORMAT}-partial-initialization",
        "version": 1,
        "kind": "partial-initialization-not-resume",
        "parent_weight_abi_version": 2,
        "parent_sha256": parent_sha256,
        "child_weight_abi_version": CELL_REGION_WEIGHT_ABI_VERSION,
        "child_semantic_sha256": semantic_manifest(spec)["semantic_sha256"],
        "optimizer_state": "reset-required",
        "fair_final_policy": "matched-random-seeds-required",
        "copy_rule": "exact-semantic-name-shape-and-dtype",
        "region_and_extra_local_tensors": "fresh",
        "relative_position_bias": "fresh-coordinate-semantics-changed",
        "from_scratch_extra_decoder_layer_scale": 0.02,
        "partial_v2_extra_decoder_layer_scale": 0.0,
        "partial_v2_zeroed_decoder_blocks": list(
            range(3, spec.local_decoder_blocks)
        ),
        "copied_tensor_count": len(copied_names),
        "fresh_tensor_count": len(fresh_names),
        "copied_parameter_count": copied_count,
        "fresh_parameter_count": fresh_count,
        "total_parameter_count": copied_count + fresh_count,
        "copied_names_sha256": names_sha256(copied_names),
        "fresh_names_sha256": names_sha256(fresh_names),
    }
    encoded = json.dumps(
        lineage, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    lineage["lineage_sha256"] = hashlib.sha256(encoded).hexdigest()
    return result, lineage


ActorInputs = H.LG45ActorInputs
ActorOutputs = LG45Outputs
