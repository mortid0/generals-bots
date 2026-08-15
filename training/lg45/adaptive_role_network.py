"""Python-only Patch49 actor with four adaptive high-resolution role tokens.

The complete LG-45 v2 parameter subtree and token topology are preserved.
Only the content placed in the four former belief/scratch positions changes.
This module has a separate ABI and no native exporter or resume compatibility.
"""

from __future__ import annotations

import hashlib
import json
import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
import jax.random as jrandom

from training.lg45 import network as patch_network
from training.lg45.adaptive_role_spec import (
    ADAPTIVE_ROLE_MODEL_FORMAT,
    ADAPTIVE_ROLE_WEIGHT_ABI_VERSION,
    ADAPTIVE_ROLE_DEFAULT_SPEC,
    AdaptiveRoleSpec,
)
from training.lg45.history import LG45ActorInputs


_COUNT_EPSILON = 1.0e-6
_ENTROPY_EPSILON = 1.0e-30
_ROLE_KEY_FOLD_IN = 0x524F4C45

LG45Outputs = patch_network.LG45Outputs
SUPPORTED_ACTIVE_DEPTHS = patch_network.SUPPORTED_ACTIVE_DEPTHS


class AdaptiveRoleDiagnostics(NamedTuple):
    """Training/evaluation metrics; none are recurrent actor state."""

    assignment: jnp.ndarray  # (21, 21, 4)
    mass: jnp.ndarray  # (4,)
    mass_fraction: jnp.ndarray  # (4,)
    spatial_entropy: jnp.ndarray  # (4,)
    normalized_spatial_entropy: jnp.ndarray  # (4,)
    centroids: jnp.ndarray  # (4, 2), row then column
    pairwise_assignment_cosine: jnp.ndarray  # (4, 4)
    max_pairwise_assignment_cosine: jnp.ndarray  # ()
    mean_cell_assignment_entropy: jnp.ndarray  # (), normalized to [0, 1]
    low_mass: jnp.ndarray  # (4,), bool
    active_count: jnp.ndarray  # ()


class AdaptiveRoleForward(NamedTuple):
    outputs: LG45Outputs
    diagnostics: AdaptiveRoleDiagnostics


class TensorManifestEntry(NamedTuple):
    name: str
    shape: tuple[int, ...]
    size: int
    dtype: str


def _resolve_spec(spec: AdaptiveRoleSpec | None) -> AdaptiveRoleSpec:
    spec = ADAPTIVE_ROLE_DEFAULT_SPEC if spec is None else spec
    if not isinstance(spec, AdaptiveRoleSpec):
        raise TypeError("spec must be an AdaptiveRoleSpec or None")
    return spec


def init_actor(key, spec: AdaptiveRoleSpec | None = None) -> dict:
    """Initialize the unchanged v2 subtree plus the six-tensor role adapter."""

    spec = _resolve_spec(spec)
    params = dict(patch_network.init_actor(key, spec.base))
    role_key = jrandom.fold_in(key, _ROLE_KEY_FOLD_IN)
    assignment_key, projection_key = jrandom.split(role_key)
    c = spec.local_width
    d = spec.model_width
    r = spec.role_tokens
    params["role_adapter"] = {
        "assignment_w": patch_network._weight(
            assignment_key, r, c, math.sqrt(1.0 / float(c))
        ),
        "assignment_b": jnp.zeros((r,), dtype=jnp.float32),
        "projection_w": patch_network._weight(
            projection_key, d, c, math.sqrt(1.0 / float(c))
        ),
        "projection_b": jnp.zeros((d,), dtype=jnp.float32),
        "projection_norm": jnp.ones((d,), dtype=jnp.float32),
        "layer_scale": jnp.full(
            (d,), spec.role_layer_scale_init, dtype=jnp.float32
        ),
    }
    return params


def named_parameters(params) -> tuple[tuple[str, object], ...]:
    """Return stable semantic names for the entire experimental tree."""

    return patch_network.named_parameters(params)


def parameter_count(params) -> int:
    return sum(int(value.size) for _, value in named_parameters(params))


def abstract_parameters(spec: AdaptiveRoleSpec | None = None):
    spec = _resolve_spec(spec)
    key = jax.ShapeDtypeStruct((2,), jnp.uint32)
    return jax.eval_shape(lambda value: init_actor(value, spec), key)


def _require_weight_abi(abi_version: int) -> None:
    if (
        type(abi_version) is not int
        or abi_version != ADAPTIVE_ROLE_WEIGHT_ABI_VERSION
    ):
        raise ValueError(
            "unsupported adaptive-role weight ABI: "
            f"{abi_version!r}; expected {ADAPTIVE_ROLE_WEIGHT_ABI_VERSION}"
        )


def abi_parameters(
    params,
    *,
    abi_version: int = ADAPTIVE_ROLE_WEIGHT_ABI_VERSION,
) -> tuple[tuple[str, object], ...]:
    """Return the logical deployment traversal; no serializer is claimed."""

    _require_weight_abi(abi_version)
    base_params = dict(params)
    adapter = base_params.pop("role_adapter")
    result = list(
        patch_network.native_parameters(
            base_params, abi_version=patch_network.WEIGHT_ABI_VERSION
        )
    )
    for field in (
        "assignment_w",
        "assignment_b",
        "projection_w",
        "projection_b",
        "projection_norm",
        "layer_scale",
    ):
        result.append((f"role_adapter.{field}", adapter[field]))
    names = tuple(name for name, _ in result)
    if len(names) != len(set(names)):
        raise ValueError("adaptive-role ABI contains duplicate tensor names")
    if set(names) != {name for name, _ in named_parameters(params)}:
        raise ValueError("adaptive-role ABI does not cover the full tree")
    return tuple(result)


def abi_tensor_manifest(
    params,
    *,
    abi_version: int = ADAPTIVE_ROLE_WEIGHT_ABI_VERSION,
) -> tuple[TensorManifestEntry, ...]:
    entries = []
    for name, value in abi_parameters(params, abi_version=abi_version):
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


def semantic_manifest(spec: AdaptiveRoleSpec | None = None) -> dict[str, object]:
    """Return the canonical operator, tensor, and diagnostic contract."""

    spec = _resolve_spec(spec)
    entries = abi_tensor_manifest(abstract_parameters(spec))
    core: dict[str, object] = {
        "format": f"{ADAPTIVE_ROLE_MODEL_FORMAT}-semantic-manifest",
        "version": 1,
        "weight_abi_version": ADAPTIVE_ROLE_WEIGHT_ABI_VERSION,
        "base_weight_abi_version": patch_network.WEIGHT_ABI_VERSION,
        "native_export_supported": False,
        "checkpoint_compatibility": "separate-v3-partial-init-only",
        "comparison_class": "cheap-diagnostic-not-matched-finalist",
        "architecture_scope": {
            "base_topology": "frozen-patch49",
            "adaptive_content_replaces_constant_only_behavior": True,
            "policy_value_tokens_preserved": True,
            "ordinary_local_convolution": True,
            "absolute_coordinate_input_planes": True,
            "exact_d4_equivariant": False,
        },
        "spec": spec.to_dict(),
        "operator": {
            "source": "all-441-post-encoder-local-cells",
            "assignment": "active-masked-softmax-over-four-fixed-role-ids",
            "pool": "mass-normalized-weighted-mean",
            "projection": "shared-aligned-192-to-512",
            "role_token": "existing-role-identity-plus-scaled-adaptive-content",
            "inactive_noise_invariance": "post-encoder-role-adapter-boundary",
            "empty_canvas": "zero-adaptive-content",
            "from_scratch_layer_scale": spec.role_layer_scale_init,
            "partial_v2_layer_scale": 0.0,
        },
        "diagnostics": [
            "mass",
            "mass_fraction",
            "spatial_entropy",
            "normalized_spatial_entropy",
            "centroids",
            "pairwise_assignment_cosine",
            "max_pairwise_assignment_cosine",
            "mean_cell_assignment_entropy",
            "low_mass",
        ],
        "token_indices": {
            "patch": [0, spec.patch_tokens - 1],
            "history": [spec.patch_tokens, spec.patch_tokens + 1],
            "policy": spec.patch_tokens + 2,
            "value": spec.patch_tokens + 3,
            "adaptive_roles": [
                spec.patch_tokens + 4,
                spec.patch_tokens + 5,
                spec.patch_tokens + 6,
                spec.patch_tokens + 7,
            ],
        },
        "base_parameter_count": spec.base.parameter_count(),
        "adapter_parameter_delta": spec.role_parameter_count,
        "parameter_count": sum(entry.size for entry in entries),
        "base_mac_count": spec.base.mac_count(),
        "adapter_mac_delta": spec.role_mac_count,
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
    spec: AdaptiveRoleSpec | None = None,
) -> dict[str, object]:
    spec = _resolve_spec(spec)
    manifest = semantic_manifest(spec)
    return {
        "format": f"{ADAPTIVE_ROLE_MODEL_FORMAT}-model",
        "version": ADAPTIVE_ROLE_WEIGHT_ABI_VERSION,
        "name": "lg-45-patch49-adaptive-roles-r4",
        "status": "python-only-diagnostic-no-native-export",
        "weight_abi_version": ADAPTIVE_ROLE_WEIGHT_ABI_VERSION,
        "semantic_sha256": manifest["semantic_sha256"],
        "comparison_class": manifest["comparison_class"],
        "architecture_scope": manifest["architecture_scope"],
        "spec": manifest["spec"],
        "operator": manifest["operator"],
        "diagnostics": manifest["diagnostics"],
        "token_indices": manifest["token_indices"],
        "base_parameter_count": manifest["base_parameter_count"],
        "adapter_parameter_delta": manifest["adapter_parameter_delta"],
        "deployed_parameter_count": manifest["parameter_count"],
        "base_mac_count": manifest["base_mac_count"],
        "adapter_mac_delta": manifest["adapter_mac_delta"],
        "worst_case_macs_per_reply": manifest["mac_count"],
    }


def _validate_parameter_tree(params, spec: AdaptiveRoleSpec) -> None:
    patch_network._validate_parameter_tree(params, spec.base)
    adapter = params.get("role_adapter") if isinstance(params, dict) else None
    if not isinstance(adapter, dict):
        raise ValueError("adaptive-role tree is missing role_adapter")
    expected = {
        "assignment_w": (spec.role_tokens, spec.local_width),
        "assignment_b": (spec.role_tokens,),
        "projection_w": (spec.model_width, spec.local_width),
        "projection_b": (spec.model_width,),
        "projection_norm": (spec.model_width,),
        "layer_scale": (spec.model_width,),
    }
    if set(adapter) != set(expected):
        raise ValueError("adaptive-role adapter fields do not match ABI-v3")
    for name, shape in expected.items():
        if tuple(adapter[name].shape) != shape:
            raise ValueError(
                f"role_adapter.{name} must have shape {shape}, "
                f"got {adapter[name].shape}"
            )


def adaptive_role_tokens(
    adapter,
    role_identity: jnp.ndarray,
    local: jnp.ndarray,
    active: jnp.ndarray,
    spec: AdaptiveRoleSpec | None = None,
    *,
    compute_dtype=None,
) -> tuple[jnp.ndarray, AdaptiveRoleDiagnostics]:
    """Build four roles from high-resolution cells with exact mask safety."""

    spec = _resolve_spec(spec)
    dtype = patch_network._resolve_compute_dtype(compute_dtype)
    expected_local = (
        spec.board_size,
        spec.board_size,
        spec.local_width,
    )
    if local.shape != expected_local:
        raise ValueError(
            f"local role source must have shape {expected_local}, got {local.shape}"
        )
    if active.shape != (spec.board_size, spec.board_size):
        raise ValueError("active role mask has the wrong board shape")
    if role_identity.shape != (spec.role_tokens, spec.model_width):
        raise ValueError("role identity anchors have the wrong shape")

    active_f = active.astype(jnp.float32)
    masked_local = jnp.where(
        active[..., None], local.astype(jnp.float32), jnp.float32(0.0)
    )
    logits = patch_network._linear(
        adapter["assignment_w"], masked_local, dtype
    ).astype(jnp.float32)
    logits = logits + adapter["assignment_b"].astype(jnp.float32)
    assignment = jax.nn.softmax(logits, axis=-1) * active_f[..., None]
    mass = jnp.sum(assignment, axis=(0, 1), dtype=jnp.float32)
    safe_mass = jnp.maximum(mass, jnp.float32(_COUNT_EPSILON))
    pooled = jnp.einsum(
        "hwr,hwc->rc",
        assignment,
        masked_local,
        precision=jax.lax.Precision.HIGHEST,
    ) / safe_mass[:, None]
    pooled = jnp.where(mass[:, None] > _COUNT_EPSILON, pooled, 0.0)
    projected = patch_network._linear(
        adapter["projection_w"], pooled, dtype
    ).astype(jnp.float32)
    projected = projected + adapter["projection_b"].astype(jnp.float32)
    projected = patch_network._rms_norm(
        projected, adapter["projection_norm"]
    )
    tokens = role_identity.astype(jnp.float32) + (
        projected * adapter["layer_scale"].astype(jnp.float32)
    )

    active_count = jnp.sum(active_f, dtype=jnp.float32)
    mass_fraction = jnp.where(
        active_count > 0.0, mass / jnp.maximum(active_count, 1.0), 0.0
    )
    spatial_probability = assignment / safe_mass[None, None, :]
    spatial_entropy = -jnp.sum(
        jnp.where(
            spatial_probability > 0.0,
            spatial_probability
            * jnp.log(
                jnp.maximum(spatial_probability, _ENTROPY_EPSILON)
            ),
            0.0,
        ),
        axis=(0, 1),
        dtype=jnp.float32,
    )
    entropy_scale = jnp.log(jnp.maximum(active_count, 2.0))
    normalized_spatial_entropy = jnp.where(
        active_count > 1.0, spatial_entropy / entropy_scale, 0.0
    )

    rows = jnp.arange(spec.board_size, dtype=jnp.float32)[:, None]
    cols = jnp.arange(spec.board_size, dtype=jnp.float32)[None, :]
    centroid_rows = jnp.sum(
        assignment * rows[..., None], axis=(0, 1), dtype=jnp.float32
    ) / safe_mass
    centroid_cols = jnp.sum(
        assignment * cols[..., None], axis=(0, 1), dtype=jnp.float32
    ) / safe_mass
    centroids = jnp.stack((centroid_rows, centroid_cols), axis=-1)
    centroids = jnp.where(mass[:, None] > _COUNT_EPSILON, centroids, 0.0)

    flattened = assignment.reshape(spec.cells, spec.role_tokens)
    gram = jnp.einsum("nr,ns->rs", flattened, flattened)
    norm = jnp.sqrt(jnp.maximum(jnp.diag(gram), 0.0))
    denominator = norm[:, None] * norm[None, :]
    pairwise_cosine = jnp.where(
        denominator > _COUNT_EPSILON,
        gram / jnp.maximum(denominator, _COUNT_EPSILON),
        0.0,
    )
    off_diagonal = jnp.where(
        jnp.eye(spec.role_tokens, dtype=jnp.bool_),
        jnp.float32(-1.0),
        pairwise_cosine,
    )
    max_pairwise_cosine = jnp.maximum(jnp.max(off_diagonal), 0.0)

    cell_entropy = -jnp.sum(
        jnp.where(
            assignment > 0.0,
            assignment * jnp.log(jnp.maximum(assignment, _ENTROPY_EPSILON)),
            0.0,
        ),
        axis=-1,
    )
    mean_cell_entropy = jnp.where(
        active_count > 0.0,
        jnp.sum(cell_entropy, dtype=jnp.float32)
        / jnp.maximum(active_count, 1.0)
        / jnp.log(jnp.float32(spec.role_tokens)),
        0.0,
    )
    low_mass = (active_count > 0.0) & (
        mass_fraction < jnp.float32(spec.collapse_mass_fraction)
    )
    diagnostics = AdaptiveRoleDiagnostics(
        assignment=assignment,
        mass=mass,
        mass_fraction=mass_fraction,
        spatial_entropy=spatial_entropy,
        normalized_spatial_entropy=normalized_spatial_entropy,
        centroids=centroids,
        pairwise_assignment_cosine=pairwise_cosine,
        max_pairwise_assignment_cosine=max_pairwise_cosine,
        mean_cell_assignment_entropy=mean_cell_entropy,
        low_mass=low_mass,
        active_count=active_count,
    )
    return tokens, diagnostics


def actor_forward_with_diagnostics(
    params,
    inputs: LG45ActorInputs,
    spec: AdaptiveRoleSpec | None = None,
    *,
    active_depth: int | None = None,
    compute_dtype=None,
) -> AdaptiveRoleForward:
    """Run one public sample while exposing role-health diagnostics."""

    spec = _resolve_spec(spec)
    depth = patch_network._resolve_active_depth(active_depth, spec.base)
    _validate_parameter_tree(params, spec)
    patch_network._validate_inputs(inputs, spec.base)
    dtype = patch_network._resolve_compute_dtype(compute_dtype)

    local_skip = patch_network._local_encode(
        params, inputs.planes, spec.base, dtype
    )
    patches = patch_network._patch_tokens(
        params, local_skip, spec.base, dtype
    )
    history_tokens = jnp.stack(
        tuple(
            patch_network._history_token(
                encoder, inputs.history[index], dtype
            )
            for index, encoder in enumerate(params["history_encoders"])
        )
    )
    role_tokens, diagnostics = adaptive_role_tokens(
        params["role_adapter"],
        params["learned_tokens"][2:],
        local_skip,
        inputs.active,
        spec,
        compute_dtype=dtype,
    )
    special_tokens = jnp.concatenate(
        (params["learned_tokens"][:2].astype(jnp.float32), role_tokens),
        axis=0,
    )
    tokens = jnp.concatenate(
        (patches, history_tokens, special_tokens), axis=0
    )
    tokens = tokens.astype(jnp.float32) + params[
        "token_type_embeddings"
    ][patch_network._token_type_indices(spec.base)].astype(jnp.float32)
    relative_bias = patch_network._relative_attention_bias(params, spec.base)
    for block_index in range(depth):
        tokens = patch_network._global_block_forward(
            params["global_blocks"][block_index],
            tokens,
            relative_bias,
            spec.base,
            dtype,
        )
    tokens = patch_network._rms_norm(tokens, params["final_global_norm"])
    local = patch_network._local_decode(
        params, tokens, local_skip, spec.base, dtype
    )
    move_logits, build_logits, type_logits, value_logits = (
        patch_network._policy_heads(
            params, local, tokens, spec.base, dtype
        )
    )
    probabilities = jax.nn.softmax(value_logits, axis=-1).astype(jnp.float32)
    expected_value = jnp.sum(
        probabilities * patch_network.value_support(spec.base),
        dtype=jnp.float32,
    )
    outputs = LG45Outputs(
        move_logits=move_logits.astype(jnp.float32),
        build_logits=build_logits.astype(jnp.float32),
        type_logits=type_logits.astype(jnp.float32),
        value_logits=value_logits.astype(jnp.float32),
        value=expected_value,
    )
    return AdaptiveRoleForward(outputs=outputs, diagnostics=diagnostics)


def actor_forward(
    params,
    inputs: LG45ActorInputs,
    spec: AdaptiveRoleSpec | None = None,
    *,
    active_depth: int | None = None,
    compute_dtype=None,
) -> LG45Outputs:
    return actor_forward_with_diagnostics(
        params,
        inputs,
        spec,
        active_depth=active_depth,
        compute_dtype=compute_dtype,
    ).outputs


def partial_initialization_ledger_from_v2(
    v2_params,
    spec: AdaptiveRoleSpec | None = None,
) -> dict[str, int]:
    """Derive exact v2 copy/fresh counts from names, shapes, and dtypes."""

    spec = _resolve_spec(spec)
    source = dict(patch_network.named_parameters(v2_params))
    copied_tensors = 0
    fresh_tensors = 0
    copied_parameters = 0
    fresh_parameters = 0
    for name, value in named_parameters(abstract_parameters(spec)):
        candidate = source.get(name)
        compatible = (
            not name.startswith("role_adapter.")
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
    spec: AdaptiveRoleSpec | None = None,
    *,
    parent_sha256: str,
) -> tuple[dict, dict[str, object]]:
    """Create an exact-zero-gate v2 warm-start; this is never a resume."""

    spec = _resolve_spec(spec)
    if (
        not isinstance(parent_sha256, str)
        or len(parent_sha256) != 64
        or any(
            character not in "0123456789abcdef"
            for character in parent_sha256
        )
    ):
        raise ValueError("parent_sha256 must be 64 lowercase hexadecimal digits")
    fresh = init_actor(key, spec)
    source = dict(patch_network.named_parameters(v2_params))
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
            not name.startswith("role_adapter.")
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
    adapter = dict(result["role_adapter"])
    adapter["layer_scale"] = jnp.zeros_like(adapter["layer_scale"])
    result = dict(result)
    result["role_adapter"] = adapter
    sizes = {name: int(value.size) for name, value in named_parameters(result)}
    copied_count = sum(sizes[name] for name in copied_names)
    fresh_count = sum(sizes[name] for name in fresh_names)

    def names_sha256(names: list[str]) -> str:
        payload = json.dumps(
            sorted(names), separators=(",", ":")
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    lineage: dict[str, object] = {
        "format": f"{ADAPTIVE_ROLE_MODEL_FORMAT}-partial-initialization",
        "version": 1,
        "kind": "partial-initialization-not-resume",
        "comparison_class": "cheap-diagnostic-not-matched-finalist",
        "parent_weight_abi_version": patch_network.WEIGHT_ABI_VERSION,
        "parent_sha256": parent_sha256,
        "child_weight_abi_version": ADAPTIVE_ROLE_WEIGHT_ABI_VERSION,
        "child_semantic_sha256": semantic_manifest(spec)["semantic_sha256"],
        "optimizer_state": "reset-required",
        "copy_rule": "exact-semantic-name-shape-and-dtype",
        "role_adapter": "fresh",
        "from_scratch_role_layer_scale": spec.role_layer_scale_init,
        "partial_v2_role_layer_scale": 0.0,
        "step_zero_actor_equivalence": "exact",
        "fair_final_policy": "matched-random-seeds-required",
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


ActorInputs = LG45ActorInputs
ActorOutputs = LG45Outputs
