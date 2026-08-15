"""Focused contracts for the isolated Run4 learner primitives."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from training import policy as P
from training.run4 import learner as L


def test_sparse_wdl_rewards_are_terminal_and_perspective_relative():
    rewards = L.sparse_wdl_rewards(
        winners=jnp.asarray([-1, 0, 1, -1]),
        terminated=jnp.asarray([False, True, True, True]),
        perspective_seats=jnp.asarray([0, 0, 0, 1]),
    )
    np.testing.assert_array_equal(rewards, [0.0, 1.0, -1.0, 0.0])


def test_sparse_gae_zero_bootstraps_decisions_and_hard_draws_only():
    rewards = jnp.asarray(
        [
            [[0.0, 0.0]],
            [[1.0, -1.0]],
            [[0.0, 0.0]],
            [[0.0, 0.0]],
        ],
        dtype=jnp.float32,
    )
    values = jnp.zeros_like(rewards).at[2, 0].set(
        jnp.asarray([3.0, 4.0])
    )
    # Boundaries intentionally omit the seat axis; Run4 broadcasts them.
    terminated = jnp.asarray([[False], [True], [False], [False]])
    hard_draw = jnp.asarray([[False], [False], [True], [False]])
    result = L.sparse_wdl_gae(
        rewards,
        values,
        terminated,
        hard_draw,
        jnp.asarray([[5.0, 50.0]], dtype=jnp.float32),
        gamma=1.0,
        gae_lambda=1.0,
    )
    expected_advantages = np.asarray(
        [
            [[1.0, -1.0]],
            [[1.0, -1.0]],
            [[-3.0, -4.0]],
            [[5.0, 50.0]],
        ],
        dtype=np.float32,
    )
    expected_returns = np.asarray(
        [
            [[1.0, -1.0]],
            [[1.0, -1.0]],
            [[0.0, 0.0]],
            [[5.0, 50.0]],
        ],
        dtype=np.float32,
    )
    np.testing.assert_array_equal(result.advantages, expected_advantages)
    np.testing.assert_array_equal(result.returns, expected_returns)

    changed_tail = L.sparse_wdl_gae(
        rewards.at[3].set(1000.0),
        values,
        terminated,
        hard_draw,
        jnp.asarray([[500.0, 5000.0]], dtype=jnp.float32),
        gamma=1.0,
        gae_lambda=1.0,
    )
    np.testing.assert_array_equal(
        changed_tail.advantages[:3], result.advantages[:3]
    )


def test_hl_gauss_targets_and_expectation_are_finite_and_symmetric():
    targets = L.hl_gauss_targets(jnp.asarray([-1.0, 0.0, 1.0]))
    assert targets.shape == (3, 128)
    assert targets.dtype == jnp.float32
    assert bool(jnp.all(jnp.isfinite(targets)))
    np.testing.assert_allclose(targets.sum(axis=-1), 1.0, atol=2e-6)
    np.testing.assert_allclose(targets[0], targets[2, ::-1], atol=2e-6)
    np.testing.assert_allclose(targets[1], targets[1, ::-1], atol=2e-6)

    logits = jnp.full((3, 128), -50.0, dtype=jnp.float32)
    logits = logits.at[0, 0].set(50.0).at[1, 63:65].set(50.0).at[2, -1].set(50.0)
    expected = L.hl_gauss_expectation(logits)
    np.testing.assert_allclose(expected, [-1.0, 0.0, 1.0], atol=2e-6)

    uniform_loss = L.hl_gauss_cross_entropy(
        jnp.zeros((3, 128), dtype=jnp.float32),
        jnp.asarray([-1.0, 0.0, 1.0]),
    )
    np.testing.assert_allclose(uniform_loss, np.log(128.0), atol=2e-6)


def test_normalization_and_top_absolute_advantage_selection():
    constant = L.normalize_advantages(jnp.full((2, 3), 7.0))
    np.testing.assert_array_equal(constant.values, np.zeros((2, 3)))
    assert float(constant.mean) == 7.0
    assert float(constant.std) == 0.0

    advantages = jnp.asarray([0.1, -9.0, 8.0, 0.2, 7.0, -6.0, 0.3, -5.0])
    selected = L.select_top_advantages(
        advantages, fraction=0.5, minibatch_size=2
    )
    assert set(np.asarray(selected.indices).tolist()) == {1, 2, 4, 5}
    assert set(np.asarray(selected.advantages).tolist()) == {-9.0, 8.0, 7.0, -6.0}
    np.testing.assert_array_equal(
        selected.absolute_advantages,
        np.sort(np.abs(np.asarray(selected.advantages)))[::-1],
    )
    assert L.selected_sample_count(17, fraction=0.5, minibatch_size=3) == 6
    with pytest.raises(ValueError, match="less than one complete minibatch"):
        L.selected_sample_count(7, fraction=0.25, minibatch_size=2)


def test_hierarchical_entropy_weights_conditional_heads_by_type_probability():
    probabilities = jnp.asarray([0.5, 0.25, 0.25], dtype=jnp.float32)
    outputs = SimpleNamespace(
        move_logits=jnp.zeros((8, 1, 1), dtype=jnp.float32),
        build_logits=jnp.zeros((1, 1), dtype=jnp.float32),
        type_logits=jnp.log(probabilities),
    )
    move_mask = jnp.zeros((8, 1, 1), dtype=bool).at[:2, 0, 0].set(True)
    distribution = P.make_dist(
        outputs, move_mask, jnp.ones((1, 1), dtype=bool)
    )
    actual = L.hierarchical_joint_entropy(distribution)
    expected = -jnp.sum(probabilities * jnp.log(probabilities)) + 0.5 * jnp.log(2.0)
    np.testing.assert_allclose(actual, expected, atol=2e-7)


def test_ppo_combines_clipped_policy_categorical_value_and_joint_entropy():
    old_log_probs = jnp.zeros((2,), dtype=jnp.float32)
    new_log_probs = jnp.log(jnp.asarray([1.3, 0.7], dtype=jnp.float32))
    advantages = jnp.asarray([1.0, -1.0], dtype=jnp.float32)
    value_logits = jnp.zeros((2, 128), dtype=jnp.float32)
    value_targets = jnp.asarray([1.0, -1.0], dtype=jnp.float32)
    entropies = jnp.ones((2,), dtype=jnp.float32)
    loss = L.ppo_loss(
        new_log_probs,
        old_log_probs,
        advantages,
        value_logits,
        value_targets,
        entropies,
        entropy_coefficient=jnp.float32(0.1),
    )
    np.testing.assert_allclose(loss.policy, -0.2, atol=2e-7)
    np.testing.assert_allclose(loss.value, np.log(128.0), atol=2e-6)
    np.testing.assert_allclose(
        loss.total, -0.2 + 0.5 * np.log(128.0) - 0.1, atol=2e-6
    )
    np.testing.assert_allclose(loss.clip_fraction, 1.0, atol=0)

    def differentiable(actor_log_probs, critic_logits):
        return L.ppo_loss(
            actor_log_probs,
            old_log_probs,
            advantages,
            critic_logits,
            value_targets,
            entropies,
            entropy_coefficient=jnp.float32(0.1),
        ).total

    actor_grad, critic_grad = jax.grad(
        differentiable, argnums=(0, 1)
    )(jnp.log(jnp.asarray([1.1, 0.9])), value_logits)
    assert bool(jnp.any(actor_grad != 0.0))
    assert bool(jnp.any(critic_grad != 0.0))
    assert bool(jnp.all(jnp.isfinite(critic_grad)))
    jitted = jax.jit(differentiable)(
        jnp.log(jnp.asarray([1.1, 0.9])), value_logits
    )
    assert bool(jnp.isfinite(jitted))


def test_published_schedules_are_one_indexed_clipped_and_jittable():
    np.testing.assert_allclose(L.learning_rate_schedule(0), 1.0e-4, atol=0)
    np.testing.assert_allclose(L.entropy_coefficient_schedule(0), 0.05, atol=0)
    np.testing.assert_allclose(
        L.entropy_coefficient_schedule(999 * 524_288),
        0.05 / 1000.0**0.2,
        rtol=2e-6,
    )
    np.testing.assert_allclose(
        L.learning_rate_schedule(10**9 * 524_288), 5.0e-6, atol=0
    )
    np.testing.assert_allclose(
        L.entropy_coefficient_schedule(10**9 * 524_288), 0.001, atol=0
    )
    value = jax.jit(L.learning_rate_schedule)(jnp.uint32(123))
    assert value.shape == () and value.dtype == jnp.float32

    np.testing.assert_allclose(
        L.sample_schedule_progress(65_536), 0.125, atol=0
    )
    np.testing.assert_allclose(
        L.effective_ema_decay(0.999, 65_536), 0.999**0.125, rtol=1e-12
    )


def test_global_clip_adam_and_ema_are_generic_nested_tree_operations():
    params = {
        "actor": {"weight": jnp.asarray([0.0, 0.0])},
        "critic": (jnp.asarray([0.0]),),
    }
    gradients = {
        "actor": {"weight": jnp.asarray([3.0, 4.0])},
        "critic": (jnp.asarray([12.0]),),
    }
    clipped, norm, clipped_norm = L.clip_gradients_by_global_norm(
        gradients, 1.3
    )
    np.testing.assert_allclose(norm, 13.0, atol=1e-6)
    np.testing.assert_allclose(clipped_norm, 1.3, atol=1e-6)
    np.testing.assert_allclose(clipped["actor"]["weight"], [0.3, 0.4], atol=1e-7)
    np.testing.assert_allclose(clipped["critic"][0], [1.2], atol=1e-7)

    optimizer = L.init_adam(params)
    updated = L.adam_step(
        params,
        gradients,
        optimizer,
        jnp.float32(0.1),
        max_gradient_norm=1.3,
        beta1=0.0,
        beta2=0.0,
        epsilon=1.0e-8,
    )
    assert int(updated.optimizer.count) == 1
    np.testing.assert_allclose(updated.gradient_norm, 13.0, atol=1e-6)
    np.testing.assert_allclose(updated.clipped_gradient_norm, 1.3, atol=1e-6)
    np.testing.assert_allclose(updated.params["actor"]["weight"], [-0.1, -0.1], atol=1e-6)
    np.testing.assert_allclose(updated.params["critic"][0], [-0.1], atol=1e-6)

    ema = L.init_ema({"weight": jnp.asarray([1.0], dtype=jnp.bfloat16)})
    assert ema["weight"].dtype == jnp.float32
    ema = L.update_ema(ema, {"weight": jnp.asarray([2.0])})
    np.testing.assert_allclose(ema["weight"], [1.001], atol=2e-7)

    learner = L.init_learner(
        {"weight": jnp.asarray([1.0], dtype=jnp.bfloat16)},
        jax.random.key(7),
    )
    assert isinstance(learner, L.LearnerState)
    assert learner.online_params["weight"].dtype == jnp.float32
    np.testing.assert_array_equal(
        learner.online_params["weight"], learner.ema_params["weight"]
    )
    assert int(learner.optimizer.count) == 0
    assert int(learner.update_step) == 0
    assert int(learner.learner_samples) == 0
