from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from training import policy as P
from training.run4 import history as H
from training.run4 import learner as L
from training.run4 import network as N
from training.run4 import rollout as R
from training.run4 import training as T
from training.run4.config import Run4Config, Run4ModelConfig


def _config() -> Run4Config:
    model = Run4ModelConfig(
        history_size=1,
        temporal_window=2,
        depth=1,
        embed_dim=8,
        num_heads=2,
        ff_factor=1,
        temporal_hidden=4,
        value_bins=8,
        use_bfloat16=False,
    )
    return Run4Config(
        model=model,
        num_envs=2,
        rollout_length=2,
        segment_length=2,
        minibatch_size=2,
        num_epochs=1,
        gae_lambda=0.0,
        advantage_top_fraction=0.5,
    )


def _stored_inputs(config: Run4Config) -> H.Run4ActorInputs:
    sample_shape = (
        config.rollout_length,
        config.num_envs,
        2,
    )
    model = config.model
    planes = jnp.zeros(
        sample_shape + (H.num_input_planes(model), 21, 21),
        dtype=jnp.bfloat16,
    )
    scalars = jnp.broadcast_to(
        jnp.linspace(0.0, 1.0, 16, dtype=jnp.float32),
        sample_shape + (16,),
    ).astype(jnp.bfloat16)
    # Give each flattened sample a distinct, observation-valid scalar.  The
    # actor test below therefore cannot pass through accidental cancellation.
    scalar_ids = jnp.arange(np.prod(sample_shape), dtype=jnp.float32).reshape(
        sample_shape
    )
    scalars = scalars.at[..., 0].set((scalar_ids / 8.0).astype(jnp.bfloat16))
    temporal = jnp.zeros(
        sample_shape + (2, model.temporal_window), dtype=jnp.bfloat16
    )
    temporal_valid = jnp.ones(
        sample_shape + (model.temporal_window,), dtype=jnp.bool_
    )
    move_mask = jnp.zeros(
        sample_shape + (P.NUM_MOVE_CHANNELS, 21, 21), dtype=jnp.bool_
    ).at[..., 0, 0, 0].set(True)
    build_mask = jnp.zeros(sample_shape + (21, 21), dtype=jnp.bool_)
    active = jnp.ones(sample_shape + (21, 21), dtype=jnp.bool_)
    return H.Run4ActorInputs(
        planes=planes,
        scalars=scalars,
        temporal=temporal,
        temporal_valid=temporal_valid,
        move_mask8=move_mask,
        build_mask=build_mask,
        active=active,
    )


def _behavior_log_probs(params, inputs, actions, config):
    flat_inputs = R.restore_actor_inputs(
        jax.tree.map(
            lambda value: value.reshape((-1,) + value.shape[3:]), inputs
        )
    )
    flat_actions = actions.reshape(-1, P.ACTION_SIZE)

    def score_one(actor_inputs, action):
        outputs = N.actor_forward(params, actor_inputs, config.model)
        distribution = P.make_dist(
            outputs, actor_inputs.move_mask8, actor_inputs.build_mask
        )
        return P.log_prob(distribution, action)

    return jax.vmap(score_one)(flat_inputs, flat_actions).reshape(
        config.rollout_length, config.num_envs, 2
    )


def _batch(params, config: Run4Config) -> R.RolloutBatch:
    sample_shape = (config.rollout_length, config.num_envs, 2)
    inputs = _stored_inputs(config)
    passed = P.encode_action(P.TYPE_PASS, 0, 21, 21)
    moved = P.encode_action(P.TYPE_MOVE, 0, 21, 21)
    actions = jnp.broadcast_to(
        passed, sample_shape + (P.ACTION_SIZE,)
    ).copy()
    # Flattened samples four and five are the terminal loss and win.  They are
    # both selected by absolute advantage, with different semantic actions.
    actions = actions.at[1, 0, 1].set(moved)
    behavior_log_probs = _behavior_log_probs(
        params, inputs, actions, config
    )
    rewards = jnp.zeros(sample_shape, dtype=jnp.float32)
    rewards = rewards.at[1, 0, 0].set(-1.0)
    rewards = rewards.at[1, 0, 1].set(1.0)
    terminated = jnp.zeros(sample_shape, dtype=jnp.bool_)
    terminated = terminated.at[1, 0, :].set(True)
    hard_draw = jnp.zeros(sample_shape, dtype=jnp.bool_)
    hard_draw = hard_draw.at[1, 1, :].set(True)
    episode_starts = jnp.zeros(sample_shape, dtype=jnp.bool_)
    episode_starts = episode_starts.at[0].set(True)
    return R.RolloutBatch(
        inputs=inputs,
        actions=actions,
        behavior_log_probs=behavior_log_probs,
        values=jnp.zeros(sample_shape, dtype=jnp.float32),
        rewards=rewards,
        terminated=terminated,
        hard_draw_truncated=hard_draw,
        episode_ids=jnp.zeros(sample_shape, dtype=jnp.int32),
        episode_starts=episode_starts,
        final_bootstrap=jnp.zeros(sample_shape[1:], dtype=jnp.float32),
    )


def _assert_trees_equal(left, right):
    assert jax.tree.structure(left) == jax.tree.structure(right)
    for left_leaf, right_leaf in zip(
        jax.tree.leaves(left), jax.tree.leaves(right), strict=True
    ):
        np.testing.assert_array_equal(left_leaf, right_leaf)


def _assert_trees_allclose(left, right):
    assert jax.tree.structure(left) == jax.tree.structure(right)
    for left_leaf, right_leaf in zip(
        jax.tree.leaves(left), jax.tree.leaves(right), strict=True
    ):
        np.testing.assert_allclose(
            left_leaf, right_leaf, rtol=1.0e-6, atol=1.0e-7
        )


def test_tiny_real_network_update_is_deterministic_and_updates_once():
    config = _config()
    params = N.init_actor(jax.random.PRNGKey(1), config.model)
    state = L.init_learner(params, jax.random.PRNGKey(2))
    batch = _batch(params, config)
    update = T.make_ppo_update(config)

    next_state, diagnostics = update(state, batch)
    repeated_state, repeated_diagnostics = update(state, batch)
    _assert_trees_equal(next_state, repeated_state)
    _assert_trees_equal(diagnostics, repeated_diagnostics)

    assert not np.array_equal(
        state.online_params["heads"]["type"]["w"],
        next_state.online_params["heads"]["type"]["w"],
    )
    assert not np.array_equal(
        state.online_params["heads"]["value"]["w"],
        next_state.online_params["heads"]["value"]["w"],
    )
    expected_ema = L.update_ema(
        state.ema_params,
        next_state.online_params,
        L.effective_ema_decay(
            config.ema_decay,
            config.actor_samples_per_update,
            config.reference_batch_samples,
        ),
    )
    _assert_trees_allclose(next_state.ema_params, expected_ema)

    selected_count = 4
    expected_minibatches = selected_count // config.minibatch_size
    assert int(next_state.optimizer.count) == expected_minibatches
    assert int(next_state.update_step) == int(state.update_step) + 1
    assert int(next_state.learner_samples) == config.actor_samples_per_update
    np.testing.assert_array_equal(
        next_state.rng_key, jax.random.split(state.rng_key)[0]
    )
    assert int(diagnostics.selected_count) == selected_count
    assert float(diagnostics.selected_fraction) == pytest.approx(0.5)
    assert float(diagnostics.selected_advantage_min) < 0.0
    assert float(diagnostics.selected_negative_fraction) > 0.0
    assert float(diagnostics.learning_rate) == pytest.approx(
        config.learning_rate_max
    )
    assert float(diagnostics.entropy_coefficient) == pytest.approx(
        config.entropy_start
    )
    assert float(diagnostics.schedule_progress) == 0.0
    assert float(diagnostics.effective_ema_decay) == pytest.approx(
        config.ema_decay
        ** (config.actor_samples_per_update / config.reference_batch_samples)
    )
    assert float(diagnostics.clipped_gradient_norm) <= (
        config.gradient_clip + 1.0e-6
    )
    assert all(
        bool(jnp.all(jnp.isfinite(value)))
        for value in jax.tree.leaves(diagnostics)
    )


def test_updater_rejects_more_than_the_published_single_epoch():
    with pytest.raises(ValueError, match="exactly one PPO epoch"):
        T.make_ppo_update(dataclasses.replace(_config(), num_epochs=2))


def test_frozen_opponent_seats_are_excluded_and_sample_clock_is_learner_only():
    config = dataclasses.replace(_config(), advantage_top_fraction=1.0)
    params = N.init_actor(jax.random.PRNGKey(11), config.model)
    state = L.init_learner(params, jax.random.PRNGKey(12))
    batch = _batch(params, config)
    trainable_mask = jnp.asarray(
        [[True, False], [False, True]], dtype=jnp.bool_
    )

    next_state, diagnostics = T.make_ppo_update(
        config, trainable_mask=trainable_mask
    )(state, batch)

    expected = config.rollout_length * 2
    assert int(next_state.learner_samples) == expected
    assert int(diagnostics.learner_samples_this_update) == expected
    assert int(diagnostics.selected_count) == expected
    assert float(diagnostics.selected_fraction) == 1.0
    assert float(diagnostics.effective_ema_decay) == pytest.approx(
        config.ema_decay ** (expected / config.reference_batch_samples)
    )
