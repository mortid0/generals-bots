from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from training.lg45 import network as N
from training.lg45.history import LG45ActorInputs
from training.lg45.spec import DEFAULT_SPEC, LG45Spec


def _tiny_spec() -> LG45Spec:
    """Keep every LG-45 structural choice while making execution inexpensive."""

    return dataclasses.replace(
        DEFAULT_SPEC,
        board_size=3,
        input_planes=5,
        local_width=8,
        local_expansion=12,
        local_kernel=3,
        local_encoder_blocks=1,
        local_decoder_blocks=1,
        patch_size=3,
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


def _inputs(spec: LG45Spec) -> LG45ActorInputs:
    board = spec.board_size
    planes = jnp.linspace(
        -1.0,
        1.0,
        spec.input_planes * board * board,
        dtype=jnp.float32,
    ).reshape(spec.input_planes, board, board)
    history = jnp.linspace(
        0.0,
        1.0,
        spec.history_series * spec.history_input_width,
        dtype=jnp.float32,
    ).reshape(spec.history_series, spec.history_input_width)
    return LG45ActorInputs(
        planes=planes,
        history=history,
        move_mask8=jnp.ones(
            (N.NUM_MOVE_CHANNELS, board, board), dtype=jnp.bool_
        ),
        build_mask=jnp.ones((board, board), dtype=jnp.bool_),
        active=jnp.ones((board, board), dtype=jnp.bool_),
    )


def test_default_init_shape_is_one_exact_full_eleven_block_checkpoint():
    shapes = jax.eval_shape(N.init_actor, jax.random.PRNGKey(0))

    assert len(shapes["global_blocks"]) == 11
    assert N.parameter_count(shapes) == 45_933_583
    assert N.parameter_count(shapes) == DEFAULT_SPEC.parameter_count()
    assert shapes["history_encoders"][0]["hidden_w"].shape == (192, 2400)
    assert shapes["history_encoders"][1]["hidden_w"].shape == (192, 2400)

    named = N.named_parameters(shapes)
    names = tuple(name for name, _ in named)
    assert len(names) == len(set(names))
    assert names == tuple(name for name, _ in N.named_parameters(shapes))
    assert all(value.dtype == jnp.float32 for _, value in named)


def test_native_weight_abi_v2_has_exact_order_shapes_and_unique_full_coverage():
    shapes = jax.eval_shape(N.init_actor, jax.random.PRNGKey(10))
    native = N.native_parameters(shapes)
    manifest = N.native_tensor_manifest(shapes)

    assert N.WEIGHT_ABI_VERSION == 2
    assert len(native) == len(manifest) == 192
    assert sum(entry.size for entry in manifest) == 45_933_583
    names = tuple(name for name, _ in native)
    assert names == tuple(entry.name for entry in manifest)
    assert len(names) == len(set(names))
    assert set(names) == {
        name for name, _ in N.named_parameters(shapes)
    }

    assert tuple((entry.name, entry.shape) for entry in manifest[:12]) == (
        ("input_plane_gains", (57,)),
        ("local_stem.w", (192, 57, 3, 3)),
        ("local_stem.b", (192,)),
        ("local_stem.norm", (192,)),
        ("patch_projection.w", (512, 192, 3, 3)),
        ("patch_projection.b", (512,)),
        ("patch_projection.norm", (512,)),
        ("context_projection_w", (192, 512)),
        ("skip_projection_w", (192, 192)),
        ("fusion_bias", (192,)),
        ("edge_head.hidden_w", (128, 416)),
        ("edge_head.hidden_b", (128,)),
    )
    assert tuple((entry.name, entry.shape) for entry in manifest[-6:]) == (
        ("local_decoder.2.norm", (192,)),
        ("local_decoder.2.depthwise_b", (192,)),
        ("local_decoder.2.gate_up_w", (768, 192)),
        ("local_decoder.2.down_w", (192, 384)),
        ("local_decoder.2.layer_scale", (192,)),
        ("local_decoder.2.depthwise_w", (192, 5, 5)),
    )
    assert {
        entry.name: entry.shape for entry in manifest
    }["relative_position_bias"] == (2, 8, 41)
    assert all(entry.dtype == "float32" for entry in manifest)

    with pytest.raises(ValueError, match="unsupported LG-45 native weight ABI"):
        N.native_parameters(shapes, abi_version=1)


def test_native_weight_abi_transposes_relative_bias_storage_only():
    spec = _tiny_spec()
    params = N.init_actor(jax.random.PRNGKey(11), spec)
    semantic = jnp.arange(
        2 * (2 * spec.board_size - 1) * spec.attention_heads,
        dtype=jnp.float32,
    ).reshape(2, 2 * spec.board_size - 1, spec.attention_heads)
    params = dict(params)
    params["relative_position_bias"] = semantic

    native = dict(N.native_parameters(params))["relative_position_bias"]
    np.testing.assert_array_equal(native, jnp.transpose(semantic, (0, 2, 1)))
    assert params["relative_position_bias"].shape == (
        2,
        2 * spec.board_size - 1,
        spec.attention_heads,
    )


def test_small_initialized_tree_matches_the_authoritative_parameter_ledger():
    spec = _tiny_spec()
    params = N.init_actor(jax.random.PRNGKey(1), spec)

    assert len(params["global_blocks"]) == spec.global_blocks == 11
    assert N.parameter_count(params) == spec.parameter_count()
    assert all(
        value.dtype == jnp.float32
        for _, value in N.named_parameters(params)
    )


@pytest.mark.parametrize("active_depth", N.SUPPORTED_ACTIVE_DEPTHS)
def test_all_active_depths_use_the_same_tree_and_return_hierarchical_outputs(
    active_depth,
):
    spec = _tiny_spec()
    params = N.init_actor(jax.random.PRNGKey(2), spec)
    inputs = _inputs(spec)
    outputs = N.actor_forward(
        params,
        inputs,
        spec,
        active_depth=active_depth,
        compute_dtype=jnp.float32,
    )

    assert outputs.move_logits.shape == (
        N.NUM_MOVE_CHANNELS,
        spec.board_size,
        spec.board_size,
    )
    assert outputs.build_logits.shape == (spec.board_size, spec.board_size)
    assert outputs.type_logits.shape == (spec.action_types,)
    assert outputs.value_logits.shape == (spec.value_bins,)
    assert outputs.value.shape == ()
    assert all(value.dtype == jnp.float32 for value in outputs)
    assert all(bool(jnp.all(jnp.isfinite(value))) for value in outputs)
    assert -1.0 <= float(outputs.value) <= 1.0
    actor = N.as_actor_outputs(outputs)
    assert actor.move_logits is outputs.move_logits


def test_bfloat16_products_keep_outputs_and_value_softmax_in_float32():
    spec = _tiny_spec()
    params = N.init_actor(jax.random.PRNGKey(3), spec)
    inputs = _inputs(spec)._replace(
        planes=_inputs(spec).planes.astype(jnp.bfloat16),
        history=_inputs(spec).history.astype(jnp.bfloat16),
    )
    forward = jax.jit(
        lambda p, x: N.actor_forward(
            p,
            x,
            spec,
            active_depth=3,
        )
    )
    outputs = forward(params, inputs)

    assert all(value.dtype == jnp.float32 for value in outputs)
    np.testing.assert_allclose(
        outputs.value,
        jnp.sum(
            jax.nn.softmax(outputs.value_logits)
            * N.value_support(spec)
        ),
        rtol=1.0e-6,
        atol=1.0e-6,
    )


def test_zero_layerscale_growth_is_logit_equivalent_in_the_same_full_tree():
    spec = _tiny_spec()
    params = N.init_actor(jax.random.PRNGKey(4), spec)
    inputs = _inputs(spec)
    grown = N.prepare_depth_growth(
        params,
        previous_depth=3,
        active_depth=7,
        spec=spec,
    )

    assert N.parameter_count(grown) == N.parameter_count(params)
    before = N.named_parameters(params)
    after = N.named_parameters(grown)
    assert tuple(name for name, _ in before) == tuple(name for name, _ in after)
    assert tuple(value.shape for _, value in before) == tuple(
        value.shape for _, value in after
    )
    for index in range(3):
        np.testing.assert_array_equal(
            grown["global_blocks"][index]["attention_scale"],
            params["global_blocks"][index]["attention_scale"],
        )
    for index in range(3, 7):
        np.testing.assert_array_equal(
            grown["global_blocks"][index]["attention_scale"], 0.0
        )
        np.testing.assert_array_equal(
            grown["global_blocks"][index]["ffn_scale"], 0.0
        )
        assert bool(
            jnp.all(params["global_blocks"][index]["attention_scale"] != 0.0)
        )
    for index in range(7, 11):
        np.testing.assert_array_equal(
            grown["global_blocks"][index]["attention_scale"],
            params["global_blocks"][index]["attention_scale"],
        )

    shallow = N.actor_forward(
        params,
        inputs,
        spec,
        active_depth=3,
        compute_dtype=jnp.float32,
    )
    deep = N.actor_forward(
        grown,
        inputs,
        spec,
        active_depth=7,
        compute_dtype=jnp.float32,
    )
    for expected, actual in zip(shallow, deep, strict=True):
        np.testing.assert_array_equal(expected, actual)


def test_forward_rejects_invalid_depth_input_shape_and_partial_tree():
    spec = _tiny_spec()
    params = N.init_actor(jax.random.PRNGKey(5), spec)
    inputs = _inputs(spec)

    with pytest.raises(ValueError, match="active_depth"):
        N.actor_forward(params, inputs, spec, active_depth=5)
    with pytest.raises(ValueError, match="history must have shape"):
        N.actor_forward(
            params,
            inputs._replace(history=inputs.history[:, :-1]),
            spec,
            active_depth=3,
        )
    partial = dict(params)
    partial["global_blocks"] = params["global_blocks"][:3]
    with pytest.raises(ValueError, match="all eleven"):
        N.actor_forward(partial, inputs, spec, active_depth=3)

