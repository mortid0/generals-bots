"""Real-model acceptance coverage for the Stage 6 PPO learner."""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from scripts import stage6_smoke as S6
from training import collector as R
from training import learner as L
from training import policy as P


@pytest.fixture(scope="module")
def context():
    return S6.make_smoke_context()


@pytest.fixture(scope="module")
def real_pool_training_report():
    return S6.run_training_smoke()


def _assert_trees_equal(actual, expected):
    assert jax.tree.structure(actual) == jax.tree.structure(expected)
    for actual_leaf, expected_leaf in zip(
        jax.tree.leaves(actual), jax.tree.leaves(expected)
    ):
        np.testing.assert_array_equal(actual_leaf, expected_leaf)


def _tree_changed(actual, expected) -> bool:
    return any(
        not np.array_equal(np.asarray(actual_leaf), np.asarray(expected_leaf))
        for actual_leaf, expected_leaf in zip(
            jax.tree.leaves(actual), jax.tree.leaves(expected)
        )
    )


def test_lazy_gather_rescores_stored_d4_canonical_actions(context):
    batch = context.fixed_batch
    compute_dtype = L.mixed_precision_policy(context.config).compute_dtype

    def rescore(inputs, action):
        outputs = L.actor_forward_train(
            context.learner_state.actor_params,
            inputs,
            compute_dtype,
        )
        distribution = P.make_dist(
            outputs,
            inputs.move_mask8,
            inputs.build_mask,
        )
        return P.log_prob(distribution, action)

    rescored = jax.vmap(rescore)(batch.actor_inputs, batch.actions)
    np.testing.assert_allclose(
        rescored,
        batch.old_log_probs,
        rtol=1.0e-6,
        atol=1.0e-6,
    )
    np.testing.assert_allclose(
        jnp.exp(rescored - batch.old_log_probs),
        jnp.ones_like(rescored),
        rtol=1.0e-6,
        atol=1.0e-6,
    )

    canonical = np.asarray(context.chunk.steps.actions).reshape(-1, P.ACTION_SIZE)
    physical = np.asarray(context.chunk.steps.env_actions).reshape(
        -1, P.ACTION_SIZE
    )
    assert np.any(np.any(canonical != physical, axis=1))
    np.testing.assert_array_equal(
        np.asarray(context.chunk.steps.symmetries),
        np.asarray([[S6.SYMMETRY]], dtype=np.int32),
    )


def test_ppo_update_rejects_a_chunk_with_the_wrong_rollout_length(context):
    config_data = context.config.to_dict()
    config_data["rollout_length"] = context.config.rollout_length + 1
    mismatched = L.PPOConfig.from_dict(config_data)

    with pytest.raises(ValueError, match="configured rollout_length"):
        L.make_ppo_update(mismatched)(context.learner_state, context.chunk)


def test_real_actor_critic_update_is_finite_deterministic_and_improves(context):
    update = L.make_ppo_update(context.config)
    updated, diagnostics = update(context.learner_state, context.chunk)
    repeated, repeated_diagnostics = update(
        context.learner_state,
        context.chunk,
    )
    jax.block_until_ready((updated, diagnostics, repeated, repeated_diagnostics))

    _assert_trees_equal(updated, repeated)
    _assert_trees_equal(diagnostics, repeated_diagnostics)
    assert _tree_changed(
        updated.actor_params,
        context.learner_state.actor_params,
    )
    assert _tree_changed(
        updated.critic_params,
        context.learner_state.critic_params,
    )
    _assert_trees_equal(
        updated.critic_params["heads"]["opening"],
        context.learner_state.critic_params["heads"]["opening"],
    )

    assert int(updated.update_step) == int(context.learner_state.update_step) + 1
    assert L.environment_steps_to_int(updated.environment_steps) == 1
    assert int(updated.optimizer_state.step) == (
        int(context.learner_state.optimizer_state.step)
        + context.config.num_epochs * context.config.num_minibatches
    )
    for leaf in jax.tree.leaves(updated.actor_params):
        assert leaf.dtype == jnp.float32
        assert bool(jnp.all(jnp.isfinite(leaf)))
    for leaf in jax.tree.leaves(updated.critic_params):
        assert leaf.dtype == jnp.float32
        assert bool(jnp.all(jnp.isfinite(leaf)))
    for value in diagnostics:
        assert value.dtype == jnp.float32
        assert bool(jnp.isfinite(value))

    initial = S6.fixed_objective(
        context.learner_state,
        context.fixed_batch,
        context.config,
    )
    final = S6.fixed_objective(
        updated,
        context.fixed_batch,
        context.config,
    )
    assert final < initial, (initial, final)

    initial_metrics = S6.fixed_batch_metrics(
        context.learner_state,
        context.fixed_batch,
        context.config,
    )
    final_metrics = S6.fixed_batch_metrics(
        updated,
        context.fixed_batch,
        context.config,
    )
    log_prob_delta = np.asarray(
        final_metrics.selected_action_log_probs
        - initial_metrics.selected_action_log_probs
    )
    advantages = np.asarray(context.fixed_batch.advantages)
    np.testing.assert_allclose(np.sort(advantages), [-1.0, 1.0], atol=1e-6)
    assert np.all(log_prob_delta[advantages > 0.0] > 0.0), log_prob_delta
    assert np.all(log_prob_delta[advantages < 0.0] < 0.0), log_prob_delta
    assert float(np.mean(log_prob_delta * advantages)) > 0.0
    assert (
        float(final_metrics.value_half_mse)
        < float(initial_metrics.value_half_mse)
    )

    actor_gradient_proxy = S6.gradient_proxy_summary(
        updated.optimizer_state.actor_m
    )
    critic_gradient_proxy = S6.gradient_proxy_summary(
        updated.optimizer_state.critic_m
    )
    for summary in (actor_gradient_proxy, critic_gradient_proxy):
        assert summary["finite"]
        assert summary["max_leaf_rms"] > 0.0
        assert summary["zero_rms_leaf_count"] < summary["leaf_count"]



def test_real_pool_multi_update_training_has_sustained_trends(
    real_pool_training_report,
):
    report = real_pool_training_report
    assert report["passed"], report
    assert report["pool_size"] == len(R.COMPETITION_DIMENSIONS)
    assert report["num_envs"] == len(R.COMPETITION_DIMENSIONS)
    assert {tuple(value) for value in report["pool_dimensions"]} == set(
        R.COMPETITION_DIMENSIONS
    )
    assert report["pool_dimensions"] == report["lane_dimensions"]
    assert report["outer_updates"] == S6.TRAINING_UPDATES
    assert report["optimizer_steps"] == (
        S6.TRAINING_UPDATES
        * S6.TRAINING_NUM_EPOCHS
        * S6.TRAINING_NUM_MINIBATCHES
    )
    assert report["environment_steps"] == (
        S6.TRAINING_UPDATES
        * S6.TRAINING_NUM_ENVS
        * S6.TRAINING_ROLLOUT_LENGTH
    )
    assert report["checkpoint_resume_exact"]
    assert report["improved_from_initialization"]
    assert report["reference_objective_decrease"] > 0.0
    assert all(item["objective_decrease"] > 0.0 for item in report["updates"])
    assert all(
        item["value_half_mse_decrease"] > 0.0
        for item in report["updates"]
    )
    assert all(
        item["mean_log_prob_delta_times_advantage"] > 0.0
        for item in report["updates"]
    )


def test_real_pool_multi_update_training_is_exactly_reproducible(
    real_pool_training_report,
):
    assert real_pool_training_report["deterministic_replay_exact"]
