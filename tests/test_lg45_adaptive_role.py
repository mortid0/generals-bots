from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from training.lg45 import adaptive_role_network as N
from training.lg45 import network as V2
from training.lg45.adaptive_role_spec import (
    ADAPTIVE_ROLE_DEFAULT_SPEC,
    AdaptiveRoleSpec,
)
from training.lg45.history import LG45ActorInputs
from training.lg45.spec import DEFAULT_SPEC


ROOT = Path(__file__).resolve().parents[1]


def _tiny_spec() -> AdaptiveRoleSpec:
    base = dataclasses.replace(
        DEFAULT_SPEC,
        local_width=8,
        local_expansion=12,
        local_kernel=3,
        local_encoder_blocks=1,
        local_decoder_blocks=1,
        model_width=8,
        attention_heads=1,
        global_ffn=12,
        history_hidden=4,
        direction_width=4,
        edge_hidden=6,
        build_hidden=5,
        type_hidden=7,
        value_bins=5,
    )
    return AdaptiveRoleSpec(base=base)


def _inputs(
    *,
    key=jax.random.PRNGKey(101),
    active: jnp.ndarray | None = None,
) -> LG45ActorInputs:
    if active is None:
        rows = jnp.arange(21)[:, None]
        cols = jnp.arange(21)[None, :]
        active = (rows < 18) & (cols < 17)
    return LG45ActorInputs(
        planes=jax.random.normal(key, (57, 21, 21), dtype=jnp.float32),
        history=jnp.linspace(
            -1.0, 1.0, 2 * 2400, dtype=jnp.float32
        ).reshape(2, 2400),
        move_mask8=jnp.broadcast_to(active, (8, 21, 21)),
        build_mask=active,
        active=active,
    )


def _all_finite(tree) -> bool:
    return all(
        np.all(np.isfinite(np.asarray(value)))
        for value in jax.tree.leaves(tree)
        if jnp.issubdtype(jnp.asarray(value).dtype, jnp.inexact)
    )


def test_exact_diagnostic_ledgers_and_full_patch49_tree():
    spec = ADAPTIVE_ROLE_DEFAULT_SPEC
    assert spec.base.parameter_count() == 45_933_583
    assert spec.role_parameter_count == 100_612
    assert spec.parameter_count() == 46_034_195
    assert spec.base.mac_count() == 3_326_498_112
    assert spec.role_mac_count == 1_070_592
    assert spec.mac_count() == 3_327_568_704
    assert spec.base.input_planes == 57
    assert spec.base.history_series == 2
    assert spec.base.history_input_width == 2400
    assert spec.patch_tokens == 49
    assert spec.tokens == 57

    shapes = N.abstract_parameters(spec)
    assert len(shapes["global_blocks"]) == 11
    assert N.parameter_count(shapes) == spec.parameter_count()
    manifest = N.abi_tensor_manifest(shapes)
    assert len(manifest) == 198
    assert sum(entry.size for entry in manifest) == 46_034_195
    assert tuple(entry.name for entry in manifest[-6:]) == (
        "role_adapter.assignment_w",
        "role_adapter.assignment_b",
        "role_adapter.projection_w",
        "role_adapter.projection_b",
        "role_adapter.projection_norm",
        "role_adapter.layer_scale",
    )
    assert tuple(entry.shape for entry in manifest[-6:]) == (
        (4, 192),
        (4,),
        (512, 192),
        (512,),
        (512,),
        (512,),
    )
    with pytest.raises(ValueError, match="unsupported adaptive-role"):
        N.abi_parameters(shapes, abi_version=2)


def test_matched_seed_preserves_every_base_tensor_and_scratch_indices():
    spec = _tiny_spec()
    key = jax.random.PRNGKey(1)
    v2 = V2.init_actor(key, spec.base)
    adaptive = N.init_actor(key, spec)
    adaptive_base = dict(adaptive)
    adapter = adaptive_base.pop("role_adapter")
    for (left_name, left), (right_name, right) in zip(
        V2.named_parameters(v2), V2.named_parameters(adaptive_base), strict=True
    ):
        assert left_name == right_name
        np.testing.assert_array_equal(left, right)
    np.testing.assert_array_equal(
        adapter["layer_scale"], jnp.full((8,), 0.02, jnp.float32)
    )
    manifest = N.semantic_manifest(ADAPTIVE_ROLE_DEFAULT_SPEC)
    assert manifest["token_indices"] == {
        "patch": [0, 48],
        "history": [49, 50],
        "policy": 51,
        "value": 52,
        "adaptive_roles": [53, 54, 55, 56],
    }


def test_role_adapter_masks_inactive_local_noise_and_conserves_counts():
    spec = _tiny_spec()
    params = N.init_actor(jax.random.PRNGKey(2), spec)
    local = jax.random.normal(
        jax.random.PRNGKey(3), (21, 21, 8), dtype=jnp.float32
    )
    rows = jnp.arange(21)[:, None]
    cols = jnp.arange(21)[None, :]
    active = (rows < 13) & (cols < 11)
    noisy = jnp.where(active[..., None], local, local * 1.0e5 + 123.0)
    identity = params["learned_tokens"][2:]
    first = N.adaptive_role_tokens(
        params["role_adapter"],
        identity,
        local,
        active,
        spec,
        compute_dtype=jnp.float32,
    )
    second = N.adaptive_role_tokens(
        params["role_adapter"],
        identity,
        noisy,
        active,
        spec,
        compute_dtype=jnp.float32,
    )
    for left, right in zip(jax.tree.leaves(first), jax.tree.leaves(second)):
        np.testing.assert_array_equal(left, right)

    tokens, diagnostics = first
    assert tokens.shape == (4, 8)
    np.testing.assert_allclose(
        jnp.sum(diagnostics.assignment, axis=-1),
        active.astype(jnp.float32),
        rtol=0.0,
        atol=1.0e-6,
    )
    assert float(jnp.sum(diagnostics.mass)) == pytest.approx(float(active.sum()))
    assert float(jnp.sum(diagnostics.mass_fraction)) == pytest.approx(1.0)
    assert diagnostics.centroids.shape == (4, 2)
    assert diagnostics.spatial_entropy.shape == (4,)
    assert diagnostics.low_mass.shape == (4,)
    assert _all_finite(first)


def test_uniform_routing_exposes_balanced_but_collapsed_roles():
    spec = _tiny_spec()
    params = N.init_actor(jax.random.PRNGKey(4), spec)
    adapter = dict(params["role_adapter"])
    adapter["assignment_w"] = jnp.zeros_like(adapter["assignment_w"])
    adapter["assignment_b"] = jnp.zeros_like(adapter["assignment_b"])
    local = jax.random.normal(
        jax.random.PRNGKey(5), (21, 21, 8), dtype=jnp.float32
    )
    active = jnp.zeros((21, 21), jnp.bool_).at[:5, :7].set(True)
    _, diagnostics = N.adaptive_role_tokens(
        adapter,
        params["learned_tokens"][2:],
        local,
        active,
        spec,
        compute_dtype=jnp.float32,
    )
    np.testing.assert_allclose(diagnostics.mass, 35.0 / 4.0)
    np.testing.assert_allclose(diagnostics.mass_fraction, 0.25)
    np.testing.assert_allclose(diagnostics.centroids, [[2.0, 3.0]] * 4)
    np.testing.assert_allclose(
        diagnostics.normalized_spatial_entropy, 1.0, atol=3.0e-7
    )
    assert float(diagnostics.mean_cell_assignment_entropy) == pytest.approx(1.0)
    assert float(diagnostics.max_pairwise_assignment_cosine) == pytest.approx(1.0)
    np.testing.assert_array_equal(diagnostics.low_mass, False)


def test_empty_canvas_forward_and_role_gradients_are_finite():
    spec = _tiny_spec()
    params = N.init_actor(jax.random.PRNGKey(6), spec)
    active = jnp.zeros((21, 21), jnp.bool_)
    result = N.actor_forward_with_diagnostics(
        params,
        _inputs(active=active),
        spec,
        active_depth=3,
        compute_dtype=jnp.float32,
    )
    assert _all_finite(result)
    np.testing.assert_array_equal(result.diagnostics.assignment, 0.0)
    np.testing.assert_array_equal(result.diagnostics.mass, 0.0)
    np.testing.assert_array_equal(result.diagnostics.centroids, 0.0)
    np.testing.assert_array_equal(result.diagnostics.low_mass, False)

    local = jnp.zeros((21, 21, 8), jnp.float32)
    identity = params["learned_tokens"][2:]

    def loss(adapter):
        tokens, _ = N.adaptive_role_tokens(
            adapter,
            identity,
            local,
            active,
            spec,
            compute_dtype=jnp.float32,
        )
        return jnp.sum(tokens)

    assert _all_finite(jax.grad(loss)(params["role_adapter"]))


def test_all_active_depths_and_jit_keep_policy_value_topology():
    spec = _tiny_spec()
    params = N.init_actor(jax.random.PRNGKey(7), spec)
    inputs = _inputs()
    for depth in N.SUPPORTED_ACTIVE_DEPTHS:
        result = N.actor_forward_with_diagnostics(
            params,
            inputs,
            spec,
            active_depth=depth,
            compute_dtype=jnp.float32,
        )
        assert result.outputs.move_logits.shape == (8, 21, 21)
        assert result.outputs.build_logits.shape == (21, 21)
        assert result.outputs.type_logits.shape == (3,)
        assert result.outputs.value_logits.shape == (5,)
        assert result.diagnostics.assignment.shape == (21, 21, 4)
        assert _all_finite(result)

    compiled = jax.jit(
        lambda tree, sample: N.actor_forward_with_diagnostics(
            tree,
            sample,
            spec,
            active_depth=3,
            compute_dtype=jnp.float32,
        )
    )(params, inputs)
    assert _all_finite(compiled)


def test_partial_v2_init_is_exact_step_zero_actor_equivalence():
    spec = _tiny_spec()
    source = V2.init_actor(jax.random.PRNGKey(8), spec.base)
    fresh_key = jax.random.PRNGKey(9)
    fresh = N.init_actor(fresh_key, spec)
    transplanted, lineage = N.partial_initialize_from_v2(
        source,
        fresh_key,
        spec,
        parent_sha256="b" * 64,
    )
    for name in (
        "assignment_w",
        "assignment_b",
        "projection_w",
        "projection_b",
        "projection_norm",
    ):
        np.testing.assert_array_equal(
            transplanted["role_adapter"][name], fresh["role_adapter"][name]
        )
    np.testing.assert_array_equal(
        fresh["role_adapter"]["layer_scale"],
        jnp.full_like(fresh["role_adapter"]["layer_scale"], 0.02),
    )
    np.testing.assert_array_equal(
        transplanted["role_adapter"]["layer_scale"], 0.0
    )

    inputs = _inputs()
    control = V2.actor_forward(
        source,
        inputs,
        spec.base,
        active_depth=3,
        compute_dtype=jnp.float32,
    )
    candidate = N.actor_forward(
        transplanted,
        inputs,
        spec,
        active_depth=3,
        compute_dtype=jnp.float32,
    )
    for left, right in zip(jax.tree.leaves(control), jax.tree.leaves(candidate)):
        np.testing.assert_array_equal(left, right)

    assert lineage["kind"] == "partial-initialization-not-resume"
    assert lineage["optimizer_state"] == "reset-required"
    assert lineage["comparison_class"] == "cheap-diagnostic-not-matched-finalist"
    assert lineage["role_adapter"] == "fresh"
    assert lineage["from_scratch_role_layer_scale"] == 0.02
    assert lineage["partial_v2_role_layer_scale"] == 0.0
    assert lineage["step_zero_actor_equivalence"] == "exact"
    assert lineage["parent_sha256"] == "b" * 64
    assert (
        lineage["copied_tensor_count"] + lineage["fresh_tensor_count"]
        == len(N.named_parameters(transplanted))
    )
    assert lineage["total_parameter_count"] == spec.parameter_count()
    with pytest.raises(ValueError, match="parent_sha256"):
        N.partial_initialize_from_v2(
            source, fresh_key, spec, parent_sha256="invalid"
        )


def test_full_partial_initialization_ledger_copies_complete_v2_subtree():
    key = jax.ShapeDtypeStruct((2,), jnp.uint32)
    v2_abstract = jax.eval_shape(lambda value: V2.init_actor(value), key)
    assert N.partial_initialization_ledger_from_v2(
        v2_abstract, ADAPTIVE_ROLE_DEFAULT_SPEC
    ) == {
        "copied_tensor_count": 192,
        "fresh_tensor_count": 6,
        "copied_parameter_count": 45_933_583,
        "fresh_parameter_count": 100_612,
        "total_parameter_count": 46_034_195,
    }


def test_manifest_and_canonical_config_fail_closed_on_scope_and_mismatch():
    first = N.semantic_manifest(ADAPTIVE_ROLE_DEFAULT_SPEC)
    second = N.semantic_manifest(ADAPTIVE_ROLE_DEFAULT_SPEC)
    assert first == second
    assert first["semantic_sha256"] == (
        "692d426b08ebafd19a93e4edfd49aabc2eaa11eef704569049806cb019f43e69"
    )
    assert first["native_export_supported"] is False
    assert first["comparison_class"] == "cheap-diagnostic-not-matched-finalist"
    assert first["architecture_scope"]["base_topology"] == "frozen-patch49"
    assert first["architecture_scope"]["exact_d4_equivariant"] is False
    assert first["architecture_scope"][
        "adaptive_content_replaces_constant_only_behavior"
    ] is True
    assert first["adapter_parameter_delta"] == 100_612
    assert first["adapter_mac_delta"] == 1_070_592
    assert first["parameter_count"] == 46_034_195
    assert first["mac_count"] == 3_327_568_704

    payload = json.loads(
        (ROOT / "configs/lg45_adaptive_roles/model.json").read_text()
    )
    assert payload == N.canonical_model_config(ADAPTIVE_ROLE_DEFAULT_SPEC)
