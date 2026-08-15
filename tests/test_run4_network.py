from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from training import policy
from training.run4 import history as H
from training.run4 import network as N
from training.run4.config import Run4ModelConfig


def _config(*, bfloat16: bool = False) -> Run4ModelConfig:
    return Run4ModelConfig(
        history_size=3,
        temporal_window=8,
        depth=2,
        embed_dim=32,
        num_heads=4,
        ff_factor=2,
        temporal_hidden=16,
        value_bins=16,
        use_bfloat16=bfloat16,
    )


def _inputs(config: Run4ModelConfig) -> H.Run4ActorInputs:
    planes = jnp.linspace(
        -1.0,
        1.0,
        H.num_input_planes(config) * 21 * 21,
        dtype=jnp.float32,
    ).reshape(H.num_input_planes(config), 21, 21)
    active = jnp.zeros((21, 21), dtype=jnp.bool_).at[:18, :20].set(True)
    move_mask = jnp.zeros((8, 21, 21), dtype=jnp.bool_)
    move_mask = move_mask.at[:, :18, :20].set(True)
    build_mask = jnp.zeros((21, 21), dtype=jnp.bool_).at[:18, :20].set(True)
    return H.Run4ActorInputs(
        planes=jnp.where(active[None, :, :], planes, 0.0),
        scalars=jnp.linspace(0.0, 1.0, 16, dtype=jnp.float32),
        temporal=jnp.linspace(0.0, 1.0, 16, dtype=jnp.float32).reshape(2, 8),
        temporal_valid=jnp.asarray(
            [False, False, True, True, True, True, True, True]
        ),
        move_mask8=move_mask,
        build_mask=build_mask,
        active=active,
    )


def test_parameter_manifest_is_unique_complete_and_counted():
    config = _config()
    params = N.init_actor(jax.random.PRNGKey(0), config)
    named = N.named_parameters(params)
    names = tuple(name for name, _ in named)
    assert names == tuple(sorted(names))
    assert len(names) == len(set(names))
    expected = sum(int(value.size) for value in jax.tree.leaves(params))
    assert N.parameter_count(params) == expected
    assert 30_000 < expected < 100_000
    assert all(value.dtype == jnp.float32 for _, value in named)


@pytest.mark.parametrize("compute_dtype", [jnp.float32, jnp.bfloat16])
def test_forward_shapes_finiteness_and_hierarchical_actor_contract(compute_dtype):
    config = _config()
    params = N.init_actor(jax.random.PRNGKey(1), config)
    inputs = _inputs(config)
    outputs = jax.jit(
        lambda p, x: N.actor_forward(
            p, x, config, compute_dtype=compute_dtype
        )
    )(params, inputs)

    assert outputs.move_logits.shape == (8, 21, 21)
    assert outputs.build_logits.shape == (21, 21)
    assert outputs.type_logits.shape == (3,)
    assert outputs.value_logits.shape == (config.value_bins,)
    assert outputs.value.shape == ()
    assert all(value.dtype == jnp.float32 for value in outputs)
    assert all(bool(jnp.all(jnp.isfinite(value))) for value in outputs)
    assert config.value_min <= float(outputs.value) <= config.value_max

    actor = N.as_actor_outputs(outputs)
    distribution = policy.make_dist(
        actor, inputs.move_mask8, inputs.build_mask
    )
    sampled, log_probability = policy.sample(
        jax.random.PRNGKey(2), distribution
    )
    assert sampled.shape == (5,)
    assert bool(jnp.isfinite(log_probability))


def test_bfloat16_stored_inputs_are_accepted_with_float32_outputs():
    config = _config(bfloat16=True)
    params = N.init_actor(jax.random.PRNGKey(20), config)
    inputs = _inputs(config)
    stored = inputs._replace(
        planes=inputs.planes.astype(jnp.bfloat16),
        scalars=inputs.scalars.astype(jnp.bfloat16),
        temporal=inputs.temporal.astype(jnp.bfloat16),
    )
    outputs = N.actor_forward(params, stored, config)
    assert all(value.dtype == jnp.float32 for value in outputs)
    assert all(bool(jnp.all(jnp.isfinite(value))) for value in outputs)


def test_invalid_temporal_padding_is_inert():
    config = _config()
    params = N.init_actor(jax.random.PRNGKey(3), config)
    inputs = _inputs(config)
    changed = inputs._replace(
        temporal=inputs.temporal.at[:, :2].set(jnp.float32(1.0e6))
    )
    left = N.actor_forward(params, inputs, config, compute_dtype=jnp.float32)
    right = N.actor_forward(params, changed, config, compute_dtype=jnp.float32)
    for before, after in zip(left, right, strict=True):
        np.testing.assert_array_equal(before, after)


def test_every_parameter_receives_a_finite_gradient():
    config = _config()
    params = N.init_actor(jax.random.PRNGKey(4), config)
    inputs = _inputs(config)

    def objective(actor_params):
        outputs = N.actor_forward(
            actor_params, inputs, config, compute_dtype=jnp.float32
        )
        return (
            jnp.mean(jnp.square(outputs.move_logits))
            + jnp.mean(jnp.square(outputs.build_logits))
            + jnp.mean(jnp.square(outputs.type_logits))
            + jnp.mean(jnp.square(outputs.value_logits))
            + outputs.value
        )

    gradients = jax.grad(objective)(params)
    leaves = jax.tree.leaves(gradients)
    assert leaves
    assert all(bool(jnp.all(jnp.isfinite(value))) for value in leaves)
    assert sum(float(jnp.sum(jnp.abs(value))) for value in leaves) > 0.0


def test_forward_rejects_wrong_history_shape():
    config = _config()
    params = N.init_actor(jax.random.PRNGKey(5), config)
    bad = _inputs(config)._replace(
        temporal=jnp.zeros((2, config.temporal_window - 1), dtype=jnp.float32)
    )
    with pytest.raises(ValueError, match="temporal must have shape"):
        N.actor_forward(params, bad, config)


def test_default_model_is_multi_million_parameter_scale():
    params = N.init_actor(jax.random.PRNGKey(6), Run4ModelConfig())
    count = N.parameter_count(params)
    assert 4_000_000 < count < 8_000_000
