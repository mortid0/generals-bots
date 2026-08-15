from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from training.lg45 import cell_region_network as N
from training.lg45 import network as V2
from training.lg45.cell_region_spec import (
    CELL_REGION_DEFAULT_SPEC,
    CELL_REGION_K24_SPEC,
    CELL_REGION_K32_SPEC,
    CELL_REGION_K40_SPEC,
)
from training.lg45.history import LG45ActorInputs
from training.lg45.spec import DEFAULT_SPEC


ROOT = Path(__file__).resolve().parents[1]


def _tiny_spec(*, pooling_mode: str = "three_stat"):
    return dataclasses.replace(
        CELL_REGION_K32_SPEC,
        pooling_mode=pooling_mode,
        local_width=8,
        local_expansion=12,
        local_kernel=3,
        local_encoder_blocks=1,
        local_decoder_blocks=6,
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


def _tiny_v2_spec():
    return dataclasses.replace(
        DEFAULT_SPEC,
        local_width=8,
        local_expansion=12,
        local_kernel=3,
        local_encoder_blocks=1,
        local_decoder_blocks=3,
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


def _inputs(
    *,
    key=jax.random.PRNGKey(101),
    active: jnp.ndarray | None = None,
) -> LG45ActorInputs:
    if active is None:
        rows = jnp.arange(21)[:, None]
        cols = jnp.arange(21)[None, :]
        active = (rows < 18) & (cols < 17)
    planes = jax.random.normal(key, (57, 21, 21), dtype=jnp.float32)
    return LG45ActorInputs(
        planes=planes,
        history=jnp.zeros((2, 2400), jnp.float32),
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


def test_exact_k32_k40_and_mean_only_ledgers():
    assert CELL_REGION_DEFAULT_SPEC == CELL_REGION_K32_SPEC
    assert CELL_REGION_K24_SPEC.parameter_count() == 45_893_223
    assert CELL_REGION_K24_SPEC.mac_count() == 2_505_906_048
    assert CELL_REGION_K32_SPEC.parameter_count() == 45_894_767
    assert CELL_REGION_K32_SPEC.mac_count() == 2_851_962_752
    assert CELL_REGION_K40_SPEC.parameter_count() == 45_896_311
    assert CELL_REGION_K40_SPEC.mac_count() == 3_199_461_248
    mean_only = CELL_REGION_K32_SPEC.with_pooling_mode("mean_only")
    assert mean_only.parameter_count() == 45_795_951
    assert mean_only.mac_count() == 2_846_091_136
    k40_mean_only = CELL_REGION_K40_SPEC.with_pooling_mode("mean_only")
    assert k40_mean_only.parameter_count() == 45_797_495
    assert k40_mean_only.mac_count() == 3_192_121_728
    assert CELL_REGION_K24_SPEC.tokens == 32
    assert CELL_REGION_K32_SPEC.tokens == 40
    assert CELL_REGION_K40_SPEC.tokens == 48
    assert CELL_REGION_K40_SPEC.history_input_width == 2400


def test_mean_only_ablation_preserves_shared_initialization():
    key = jax.random.PRNGKey(3)
    three_stat = N.init_actor(key, _tiny_spec())
    mean_only = N.init_actor(key, _tiny_spec(pooling_mode="mean_only"))
    np.testing.assert_array_equal(
        three_stat["region_pool"]["mean_w"],
        mean_only["region_pool"]["mean_w"],
    )
    np.testing.assert_array_equal(
        three_stat["history_encoders"][0]["hidden_w"],
        mean_only["history_encoders"][0]["hidden_w"],
    )
    np.testing.assert_array_equal(
        three_stat["global_blocks"][10]["gate_up_w"],
        mean_only["global_blocks"][10]["gate_up_w"],
    )
    np.testing.assert_array_equal(
        three_stat["value_head"]["w"], mean_only["value_head"]["w"]
    )


def test_manifest_is_stable_complete_and_explicitly_python_only():
    first = N.semantic_manifest(CELL_REGION_K32_SPEC)
    second = N.semantic_manifest(CELL_REGION_K32_SPEC)
    assert first == second
    assert (
        first["semantic_sha256"]
        == "1c020fbeb237ecfa43de8442bae8581cce4a12700c3e062565b20bfabfb79925"
    )
    assert first["weight_abi_version"] == 3
    assert first["native_export_supported"] is False
    assert first["architecture_scope"] == {
        "prototype": "adaptive-cell-region",
        "local_encoder": "ordinary-convolution",
        "absolute_coordinate_input_planes": True,
        "exact_d4_equivariant": False,
        "full_topology_bias": False,
        "later_exact_model_requires_separate_abi": True,
    }
    assert first["parameter_count"] == CELL_REGION_K32_SPEC.parameter_count()
    assert first["mac_count"] == CELL_REGION_K32_SPEC.mac_count()
    assert first["fixed_region_channel_ids"] == list(range(32))
    assert first["spec"]["region_count"] == 32
    assert first["operator"]["rope_centroid_scale"] == pytest.approx(1 / 3)
    assert first["operator"]["relative_bias_centroid_scale"] == 1.0
    assert first["operator"]["initialization"] == {
        "from_scratch_extra_decoder_layer_scale": 0.02,
        "partial_v2_extra_decoder_layer_scale": 0.0,
        "partial_v2_zeroed_decoder_blocks": [3, 4, 5],
    }
    names = tuple(entry["name"] for entry in first["tensors"])
    assert len(names) == len(set(names))
    assert any(name.startswith("region_assignment.") for name in names)
    assert any(name.startswith("region_pool.") for name in names)
    assert "region_unpool_w" in names
    assert not any(name.startswith("patch_projection.") for name in names)
    assert sum(entry["size"] for entry in first["tensors"]) == first[
        "parameter_count"
    ]


def test_canonical_k32_json_is_exactly_bound_to_spec_and_manifest():
    payload = json.loads(
        (ROOT / "configs/lg45_cell_region/model.json").read_text()
    )
    assert payload == N.canonical_model_config(CELL_REGION_K32_SPEC)
    assert payload["semantic_sha256"] == N.semantic_manifest(
        CELL_REGION_K32_SPEC
    )["semantic_sha256"]
    assert payload["spec"]["region_count"] == 32
    assert payload["operator"]["adjacency_bias_mainline"] == "off"
    assert payload["architecture_scope"]["exact_d4_equivariant"] is False


def test_full_tree_active_depths_are_finite_and_conserve_assignment():
    spec = _tiny_spec()
    params = N.init_actor(jax.random.PRNGKey(7), spec)
    assert len(params["global_blocks"]) == 11
    assert len(params["local_decoder"]) == 6
    assert N.parameter_count(params) == spec.parameter_count()
    inputs = _inputs()
    expected_active = float(np.asarray(inputs.active).sum())

    for depth in (3, 7, 9, 11):
        result = N.actor_forward_with_diagnostics(
            params,
            inputs,
            spec,
            active_depth=depth,
            compute_dtype=jnp.float32,
        )
        assert _all_finite(result)
        assert result.outputs.move_logits.shape == (8, 21, 21)
        assert result.outputs.build_logits.shape == (21, 21)
        assert result.outputs.type_logits.shape == (3,)
        assert result.outputs.value_logits.shape == (5,)
        assert result.diagnostics.assignment.shape == (21, 21, 32)
        np.testing.assert_allclose(
            np.asarray(result.diagnostics.assignment.sum(axis=-1)),
            np.asarray(inputs.active, np.float32),
            rtol=0.0,
            atol=2.0e-6,
        )
        assert float(result.diagnostics.counts.sum()) == pytest.approx(
            expected_active, abs=2.0e-4
        )


def test_inactive_noise_is_inert_and_empty_canvas_is_safe():
    spec = _tiny_spec()
    params = N.init_actor(jax.random.PRNGKey(11), spec)
    inputs = _inputs()
    noise = jax.random.normal(
        jax.random.PRNGKey(12), inputs.planes.shape, dtype=jnp.float32
    ) * 10_000.0
    noisy = inputs._replace(
        planes=jnp.where(inputs.active[None], inputs.planes, noise)
    )
    first = N.actor_forward_with_diagnostics(
        params,
        inputs,
        spec,
        active_depth=3,
        compute_dtype=jnp.float32,
    )
    second = N.actor_forward_with_diagnostics(
        params,
        noisy,
        spec,
        active_depth=3,
        compute_dtype=jnp.float32,
    )
    for left, right in zip(
        jax.tree.leaves(first), jax.tree.leaves(second), strict=True
    ):
        np.testing.assert_array_equal(left, right)

    empty_active = jnp.zeros((21, 21), jnp.bool_)
    empty = _inputs(active=empty_active)
    empty_result = N.actor_forward_with_diagnostics(
        params,
        empty,
        spec,
        active_depth=3,
        compute_dtype=jnp.float32,
    )
    assert _all_finite(empty_result)
    np.testing.assert_array_equal(
        empty_result.diagnostics.assignment,
        np.zeros((21, 21, 32), np.float32),
    )
    np.testing.assert_array_equal(
        empty_result.diagnostics.counts, np.zeros((32,), np.float32)
    )
    np.testing.assert_array_equal(
        empty_result.diagnostics.centroids,
        np.zeros((32, 2), np.float32),
    )

    def empty_value(tree):
        return N.actor_forward(
            tree,
            empty,
            spec,
            active_depth=3,
            compute_dtype=jnp.float32,
        ).value

    assert _all_finite(jax.grad(empty_value)(params))


def test_forward_is_jittable_and_vmappable():
    spec = _tiny_spec(pooling_mode="mean_only")
    params = N.init_actor(jax.random.PRNGKey(121), spec)
    first = _inputs(key=jax.random.PRNGKey(122))
    second = _inputs(key=jax.random.PRNGKey(123))
    batch = jax.tree.map(
        lambda left, right: jnp.stack((left, right)),
        first,
        second,
    )
    forward = jax.jit(
        jax.vmap(
            lambda one: N.actor_forward(
                params,
                one,
                spec,
                active_depth=3,
                compute_dtype=jnp.float32,
            )
        )
    )
    outputs = forward(batch)
    assert _all_finite(outputs)
    assert outputs.move_logits.shape == (2, 8, 21, 21)
    assert outputs.build_logits.shape == (2, 21, 21)
    assert outputs.type_logits.shape == (2, 3)
    assert outputs.value_logits.shape == (2, 5)


def test_public_input_abi_fails_closed_on_history_shape():
    spec = _tiny_spec()
    params = N.init_actor(jax.random.PRNGKey(13), spec)
    bad = _inputs()._replace(history=jnp.zeros((2, 2399), jnp.float32))
    with pytest.raises(ValueError, match="history"):
        N.actor_forward(
            params,
            bad,
            spec,
            active_depth=3,
            compute_dtype=jnp.float32,
        )


def test_continuous_relation_interpolates_the_656_value_table():
    spec = _tiny_spec()
    table = jnp.zeros((2, 41, 1), jnp.float32)
    table = table.at[0, :, 0].set(jnp.arange(41, dtype=jnp.float32))
    table = table.at[1, :, 0].set(
        100.0 + jnp.arange(41, dtype=jnp.float32)
    )
    centroids = jnp.zeros((32, 2), jnp.float32)
    centroids = centroids.at[1].set(jnp.asarray((2.5, 3.25)))
    bias = N.continuous_relative_attention_bias(table, centroids, spec)
    assert bias.shape == (1, 40, 40)
    # Query region 0 minus source region 1 gives deltas -2.5 and -3.25.
    assert float(bias[0, 0, 1]) == pytest.approx(17.5 + 116.75)
    np.testing.assert_array_equal(bias[:, 32:, :], 0.0)
    np.testing.assert_array_equal(bias[:, :, 32:], 0.0)

    values = jax.random.normal(
        jax.random.PRNGKey(14), (40, 8), dtype=jnp.float32
    )
    unchanged = N.apply_continuous_rope(
        values, jnp.zeros((32, 2), jnp.float32), spec
    )
    np.testing.assert_allclose(unchanged, values, rtol=0.0, atol=1.0e-7)

    scaled_spec = dataclasses.replace(
        spec, relative_bias_centroid_scale=1.0 / 3.0
    )
    scaled_bias = N.continuous_relative_attention_bias(
        table, centroids, scaled_spec
    )
    assert float(scaled_bias[0, 0, 1]) == pytest.approx(
        (20.0 - 2.5 / 3.0) + (120.0 - 3.25 / 3.0)
    )


def test_adjacency_hook_keeps_geometry_and_traversability_distinct():
    assignment = jnp.zeros((21, 21, 32), jnp.float32)
    assignment = assignment.at[10, 9, 0].set(1.0)
    assignment = assignment.at[10, 10, 1].set(1.0)
    active = jnp.zeros((21, 21), jnp.bool_)
    active = active.at[10, 9].set(True).at[10, 10].set(True)
    # Treat the second active cell as a mountain for move topology.
    traversable = jnp.zeros((21, 21), jnp.bool_)
    traversable = traversable.at[10, 9].set(True)
    relations = N.region_adjacency_relations(
        assignment, active=active, traversable=traversable
    )
    assert float(relations.geometric_active[0, 1]) > 0.0
    assert float(relations.traversable_move[0, 1]) == 0.0
    biases = N.region_adjacency_bias_hook(
        relations,
        geometric_head_scales=jnp.asarray((1.0, 2.0), jnp.float32),
        traversable_head_scales=jnp.asarray((3.0, 4.0), jnp.float32),
    )
    assert biases.combined.shape == (2, 32, 32)
    np.testing.assert_allclose(
        biases.combined,
        biases.geometric_active + biases.traversable_move,
    )


def test_d4_hook_reports_finite_diagnostics_without_permuting_region_ids():
    spec = _tiny_spec(pooling_mode="mean_only")
    params = N.init_actor(jax.random.PRNGKey(15), spec)
    result = N.d4_diagnostic(
        params,
        _inputs(),
        5,
        spec,
        active_depth=3,
        compute_dtype=jnp.float32,
    )
    assert _all_finite(result)
    assert np.asarray(result.assignment_max_abs).shape == ()
    assert np.asarray(result.move_argmax_agreement).dtype == np.bool_


def test_v2_transplant_is_partial_initialization_and_resets_optimizer():
    spec = _tiny_spec()
    v2_params = V2.init_actor(jax.random.PRNGKey(16), _tiny_v2_spec())
    v2_params = dict(v2_params)
    v2_params["relative_position_bias"] = jnp.ones_like(
        v2_params["relative_position_bias"]
    )
    fresh_key = jax.random.PRNGKey(17)
    fresh = N.init_actor(fresh_key, spec)
    transplanted, lineage = N.partial_initialize_from_v2(
        v2_params,
        fresh_key,
        spec,
        parent_sha256="a" * 64,
    )
    np.testing.assert_array_equal(
        transplanted["local_stem"]["w"], v2_params["local_stem"]["w"]
    )
    np.testing.assert_array_equal(
        transplanted["local_decoder"][0]["gate_up_w"],
        v2_params["local_decoder"][0]["gate_up_w"],
    )
    np.testing.assert_array_equal(
        transplanted["region_assignment"]["w"],
        fresh["region_assignment"]["w"],
    )
    np.testing.assert_array_equal(
        transplanted["region_pool"]["smooth_w"],
        fresh["region_pool"]["smooth_w"],
    )
    np.testing.assert_array_equal(
        transplanted["region_unpool_w"], fresh["region_unpool_w"]
    )
    np.testing.assert_array_equal(
        transplanted["local_decoder"][5]["gate_up_w"],
        fresh["local_decoder"][5]["gate_up_w"],
    )
    np.testing.assert_array_equal(
        transplanted["relative_position_bias"],
        fresh["relative_position_bias"],
    )
    for index in range(3):
        np.testing.assert_array_equal(
            transplanted["local_decoder"][index]["layer_scale"],
            v2_params["local_decoder"][index]["layer_scale"],
        )
    for index in range(3, 6):
        np.testing.assert_array_equal(
            fresh["local_decoder"][index]["layer_scale"],
            jnp.full_like(
                fresh["local_decoder"][index]["layer_scale"], 0.02
            ),
        )
        np.testing.assert_array_equal(
            transplanted["local_decoder"][index]["layer_scale"],
            jnp.zeros_like(
                transplanted["local_decoder"][index]["layer_scale"]
            ),
        )
    assert lineage["kind"] == "partial-initialization-not-resume"
    assert lineage["optimizer_state"] == "reset-required"
    assert lineage["parent_sha256"] == "a" * 64
    assert lineage["copy_rule"] == "exact-semantic-name-shape-and-dtype"
    assert lineage["region_and_extra_local_tensors"] == "fresh"
    assert lineage["relative_position_bias"] == (
        "fresh-coordinate-semantics-changed"
    )
    assert lineage["from_scratch_extra_decoder_layer_scale"] == 0.02
    assert lineage["partial_v2_extra_decoder_layer_scale"] == 0.0
    assert lineage["partial_v2_zeroed_decoder_blocks"] == [3, 4, 5]
    assert lineage["child_semantic_sha256"] == N.semantic_manifest(spec)[
        "semantic_sha256"
    ]
    assert lineage["copied_parameter_count"] > 0
    assert lineage["fresh_parameter_count"] > 0
    assert lineage["total_parameter_count"] == spec.parameter_count()
    assert len(lineage["lineage_sha256"]) == 64

    with pytest.raises(ValueError, match="parent_sha256"):
        N.partial_initialize_from_v2(
            v2_params, fresh_key, spec, parent_sha256="not-a-sha"
        )


def test_full_k32_partial_initialization_ledger_is_exact():
    key = jax.ShapeDtypeStruct((2,), jnp.uint32)
    v2_abstract = jax.eval_shape(
        lambda value: V2.init_actor(value, DEFAULT_SPEC), key
    )
    assert N.partial_initialization_ledger_from_v2(
        v2_abstract, CELL_REGION_K32_SPEC
    ) == {
        "copied_tensor_count": 185,
        "fresh_tensor_count": 27,
        "copied_parameter_count": 44_911_807,
        "fresh_parameter_count": 982_960,
        "total_parameter_count": 45_894_767,
    }
