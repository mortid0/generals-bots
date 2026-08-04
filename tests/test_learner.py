import math
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from training import critic as C
from training import collector as R
from training import features as F
from training import learner as L
from training import network as N
from training import policy as P


def test_gae_handles_continuation_termination_and_truncation_without_leakage():
    # gamma=lambda=1 makes each boundary calculation directly inspectable.
    # t=1 is a true terminal (zero bootstrap), t=3 is a truncation (nonzero
    # bootstrap), and the other transitions continue normally.
    rewards = jnp.asarray(
        [
            [[1.0, 10.0]],
            [[2.0, 20.0]],
            [[3.0, 30.0]],
            [[4.0, 40.0]],
            [[5.0, 50.0]],
        ],
        dtype=jnp.float32,
    )
    values = jnp.zeros_like(rewards)
    bootstraps = jnp.zeros_like(rewards).at[3, 0].set(
        jnp.asarray([7.0, 70.0], dtype=jnp.float32)
    ).at[4, 0].set(jnp.asarray([6.0, 60.0], dtype=jnp.float32))
    resets = jnp.asarray([[False], [True], [False], [True], [False]])

    result = L.generalized_advantage_estimate(
        rewards,
        values,
        bootstraps,
        resets,
        gamma=1.0,
        gae_lambda=1.0,
    )

    expected = np.asarray(
        [
            [[3.0, 30.0]],       # continuation includes t=1
            [[2.0, 20.0]],       # terminal: zero bootstrap, stop recursion
            [[14.0, 140.0]],     # continuation includes truncated t=3
            [[11.0, 110.0]],     # truncation: include bootstrap, then stop
            [[11.0, 110.0]],     # chunk tail: include continuation bootstrap
        ],
        dtype=np.float32,
    )
    np.testing.assert_array_equal(result.values, expected)
    np.testing.assert_array_equal(result.returns, expected)
    assert result.values.dtype == jnp.float32
    assert result.returns.dtype == jnp.float32

    # A reward in the episode after t=3 must not leak through that reset.
    changed = L.generalized_advantage_estimate(
        rewards.at[4].set(jnp.asarray([[500.0, 5000.0]], dtype=jnp.float32)),
        values,
        bootstraps,
        resets,
        gamma=1.0,
        gae_lambda=1.0,
    )
    np.testing.assert_array_equal(changed.values[:4], result.values[:4])


@pytest.mark.parametrize(
    ("rewards", "values", "bootstraps", "resets", "message"),
    [
        (
            jnp.zeros((2, 1, 2)),
            jnp.zeros((1, 1, 2)),
            jnp.zeros((2, 1, 2)),
            jnp.zeros((2, 1), dtype=bool),
            "identical shapes",
        ),
        (
            jnp.zeros((2,)),
            jnp.zeros((2,)),
            jnp.zeros((2,)),
            jnp.zeros((), dtype=bool),
            "time-major",
        ),
        (
            jnp.zeros((2, 1, 2)),
            jnp.zeros((2, 1, 2)),
            jnp.zeros((2, 1, 2)),
            jnp.zeros((2,), dtype=bool),
            "reset shape",
        ),
    ],
)
def test_gae_rejects_incompatible_shapes(
    rewards, values, bootstraps, resets, message
):
    with pytest.raises(ValueError, match=message):
        L.generalized_advantage_estimate(
            rewards,
            values,
            bootstraps,
            resets,
            gamma=0.99,
            gae_lambda=0.95,
        )


def test_advantages_are_normalized_over_the_complete_batch():
    advantages = jnp.asarray(
        [[[1.0, 2.0], [3.0, 4.0]], [[5.0, 6.0], [7.0, 8.0]]],
        dtype=jnp.float32,
    )
    result = L.normalize_advantages(advantages)

    float32_epsilon = np.finfo(np.float32).eps
    expected_mean = np.float32(4.5)
    expected_std = np.sqrt(np.mean(np.square(np.arange(1, 9) - 4.5)))
    np.testing.assert_allclose(
        result.mean, expected_mean, rtol=0, atol=float32_epsilon
    )
    np.testing.assert_allclose(
        result.std, expected_std, rtol=0, atol=2 * float32_epsilon
    )
    np.testing.assert_allclose(
        jnp.mean(result.values, dtype=jnp.float32),
        0.0,
        rtol=0,
        atol=2 * float32_epsilon,
    )
    np.testing.assert_allclose(
        jnp.mean(jnp.square(result.values), dtype=jnp.float32),
        1.0,
        rtol=0,
        atol=4 * float32_epsilon,
    )
    assert result.values.shape == advantages.shape
    assert result.values.dtype == jnp.float32


def test_constant_advantages_have_a_finite_zero_normalization():
    result = L.normalize_advantages(jnp.full((3, 2, 2), 7.0))
    np.testing.assert_array_equal(result.values, np.zeros((3, 2, 2)))
    assert float(result.mean) == 7.0
    assert float(result.std) == 0.0
    assert bool(jnp.all(jnp.isfinite(result.values)))


def test_environment_step_counter_carries_across_the_low_uint32_limb():
    counter = jnp.asarray([0xFFFFFFFE, 7], dtype=jnp.uint32)
    incremented = L.increment_environment_steps(counter, 5)

    np.testing.assert_array_equal(
        incremented,
        np.asarray([3, 8], dtype=np.uint32),
    )
    assert L.environment_steps_to_int(incremented) == (8 << 32) + 3
    with pytest.raises(ValueError, match=r"shape \(2,\)"):
        L.increment_environment_steps(jnp.zeros((1,), dtype=jnp.uint32), 1)
    with pytest.raises(TypeError, match="dtype uint32"):
        L.increment_environment_steps(jnp.zeros((2,), dtype=jnp.int32), 1)
    with pytest.raises(ValueError, match="uint64-range"):
        L.increment_environment_steps(counter, -1)


def test_clipped_policy_objective_has_the_correct_advantage_signs():
    ratios = jnp.asarray([1.5, 1.5, 0.5, 0.5], dtype=jnp.float32)
    advantages = jnp.asarray([1.0, -1.0, 1.0, -1.0], dtype=jnp.float32)

    loss, actual_ratios, clipped = L.clipped_policy_objective(
        jnp.log(ratios),
        jnp.zeros_like(ratios),
        advantages,
        0.2,
    )

    # Surrogate selection remains advantage-sign-dependent, yielding
    # [1.2, -1.5, 0.5, -0.8]. The clip diagnostic independently counts every
    # ratio outside the band.
    np.testing.assert_allclose(actual_ratios, ratios, rtol=1e-6, atol=0)
    np.testing.assert_array_equal(clipped, [True, True, True, True])
    np.testing.assert_allclose(loss, 0.15, rtol=1e-6, atol=0)
    assert loss.dtype == jnp.float32


def test_value_objective_supports_clipped_and_unclipped_losses():
    prediction = jnp.asarray([0.5], dtype=jnp.float32)
    old_value = jnp.asarray([0.0], dtype=jnp.float32)
    returns = jnp.asarray([1.0], dtype=jnp.float32)

    ordinary = L.clipped_value_objective(
        prediction, old_value, returns, clip=None
    )
    clipped = L.clipped_value_objective(
        prediction, old_value, returns, clip=0.2
    )

    # Ordinary: 0.5*(0.5-1)^2. Clipped prediction is 0.2, whose larger
    # squared error is selected by the PPO value objective.
    np.testing.assert_allclose(ordinary, 0.125, rtol=0, atol=1e-7)
    np.testing.assert_allclose(clipped, 0.32, rtol=0, atol=1e-7)
    assert ordinary.dtype == clipped.dtype == jnp.float32


def test_mixed_opening_and_full_rollout_selects_distinct_value_streams():
    opening = jnp.asarray([[False, True], [True, False]])
    full_values = jnp.arange(8, dtype=jnp.float32).reshape((2, 2, 2))
    opening_values = full_values + 100.0
    full_bootstraps = full_values + 10.0
    opening_bootstraps = full_values + 200.0
    steps = SimpleNamespace(
        rewards=jnp.zeros((2, 2, 2), dtype=jnp.float32),
        opening_episode=opening,
        values=C.CriticOutputs(full_values, opening_values),
        bootstrap_values=C.CriticOutputs(
            full_bootstraps, opening_bootstraps
        ),
    )

    values, bootstraps = L._select_rollout_value_streams(steps)

    expected_mask = np.broadcast_to(np.asarray(opening)[..., None], (2, 2, 2))
    np.testing.assert_array_equal(
        values,
        np.where(expected_mask, opening_values, full_values),
    )
    np.testing.assert_array_equal(
        bootstraps,
        np.where(expected_mask, opening_bootstraps, full_bootstraps),
    )


def test_masked_value_objective_has_finite_empty_loss_and_zero_gradient():
    predictions = jnp.asarray([2.0, -3.0], dtype=jnp.float32)
    old_values = jnp.zeros_like(predictions)
    returns = jnp.asarray([1.0, 1.0], dtype=jnp.float32)
    empty = jnp.zeros((2,), dtype=bool)

    def objective(value):
        return L.masked_clipped_value_objective(
            value, old_values, returns, empty, clip=0.2
        )

    assert float(objective(predictions)) == 0.0
    np.testing.assert_array_equal(
        jax.grad(objective)(predictions), np.zeros((2,), dtype=np.float32)
    )


@pytest.mark.parametrize("opening_sample", [False, True])
def test_loss_updates_only_the_value_head_matching_the_phase(opening_sample):
    config = L.PPOConfig(
        compute_dtype="float32",
        value_clip_epsilon=None,
        value_loss_coefficient=1.0,
        entropy_type_coefficient=0.0,
        entropy_move_coefficient=0.0,
        entropy_build_coefficient=0.0,
        build_floor_coefficient=0.0,
        num_epochs=1,
        num_minibatches=1,
        rollout_length=1,
    )
    actor_params = N.init_actor(jax.random.PRNGKey(40))
    critic_params = C.init_critic(jax.random.PRNGKey(41))
    actor_inputs = _actor_inputs()
    critic_inputs = _critic_inputs()
    actor_output = L.actor_forward_train(
        actor_params, actor_inputs, jnp.float32
    )
    distribution = P.make_dist(
        actor_output, actor_inputs.move_mask8, actor_inputs.build_mask
    )
    action = jnp.asarray(
        [P.ENGINE_KIND_PASS, 0, 0, 0, 0], dtype=jnp.int32
    )
    critic_output = C.critic_forward(critic_params, critic_inputs)
    selected_old = (
        critic_output.opening_value
        if opening_sample
        else critic_output.full_value
    )
    batch = L.PPOMinibatch(
        actor_inputs=jax.tree.map(lambda value: value[None], actor_inputs),
        critic_inputs=jax.tree.map(lambda value: value[None], critic_inputs),
        actions=action[None],
        old_log_probs=P.log_prob(distribution, action)[None],
        advantages=jnp.zeros((1,), dtype=jnp.float32),
        returns=(selected_old + 1.0)[None],
        old_values=selected_old[None],
        opening_mask=jnp.asarray([opening_sample]),
    )

    gradient = jax.grad(
        lambda params: L._loss(actor_params, params, batch, config)[0]
    )(critic_params)
    active = "opening" if opening_sample else "full"
    inactive = "full" if opening_sample else "opening"
    assert any(
        bool(jnp.any(value != 0.0))
        for value in jax.tree.leaves(gradient["heads"][active])
    )
    assert all(
        bool(jnp.all(value == 0.0))
        for value in jax.tree.leaves(gradient["heads"][inactive])
    )


def test_build_floor_is_legal_only_and_safe_for_ineligible_negative_infinity():
    log_probs = jnp.asarray(
        [math.log(0.01), math.log(0.03), -jnp.inf, -jnp.inf],
        dtype=jnp.float32,
    )
    eligible = jnp.asarray([True, True, False, False])

    def floor_loss(values):
        return L.build_probability_floor_loss(
            values,
            eligible,
            probability_floor=0.02,
            coefficient=0.5,
        )

    loss = floor_loss(log_probs)
    gradient = jax.grad(floor_loss)(log_probs)
    expected = 0.5 * math.log(2.0) ** 2 / 4.0
    np.testing.assert_allclose(loss, expected, rtol=1e-6, atol=0)
    assert bool(jnp.all(jnp.isfinite(gradient)))
    assert float(gradient[0]) < 0.0
    np.testing.assert_array_equal(gradient[1:], np.zeros(3, dtype=np.float32))

    all_ineligible = jnp.asarray([False, False])

    def all_ineligible_loss(values):
        return L.build_probability_floor_loss(
            values,
            all_ineligible,
            probability_floor=0.02,
            coefficient=1.0,
        )

    ineligible_log_probs = jnp.asarray([-jnp.inf, -jnp.inf])
    assert float(all_ineligible_loss(ineligible_log_probs)) == 0.0
    np.testing.assert_array_equal(
        jax.grad(all_ineligible_loss)(ineligible_log_probs),
        np.zeros(2, dtype=np.float32),
    )


def test_learning_rate_reaches_gradient_step_warmup_and_decay_endpoints():
    config = L.PPOConfig(
        learning_rate=1.0,
        end_learning_rate_fraction=0.1,
        warmup_gradient_steps=4,
        decay_gradient_steps=6,
    )
    np.testing.assert_allclose(L.learning_rate(config, 0), 0.25, rtol=0, atol=0)
    np.testing.assert_allclose(L.learning_rate(config, 3), 1.0, rtol=0, atol=0)
    # The first post-warmup step starts at the cosine peak; decay then spans
    # exactly six optimizer steps.
    np.testing.assert_allclose(L.learning_rate(config, 4), 1.0, rtol=0, atol=0)
    np.testing.assert_allclose(L.learning_rate(config, 10), 0.1, rtol=0, atol=1e-7)
    np.testing.assert_allclose(L.learning_rate(config, 100), 0.1, rtol=0, atol=1e-7)
    assert L.learning_rate(config, 0).dtype == jnp.float32

    no_warmup = L.PPOConfig(
        learning_rate=2.0,
        end_learning_rate_fraction=0.25,
        warmup_gradient_steps=0,
        decay_gradient_steps=4,
    )
    np.testing.assert_allclose(L.learning_rate(no_warmup, 0), 2.0, rtol=0, atol=0)
    np.testing.assert_allclose(L.learning_rate(no_warmup, 4), 0.5, rtol=0, atol=0)


def test_environment_budget_resolves_to_the_exact_optimizer_horizon():
    assert L.decay_gradient_steps_for_environment_budget(
        100_000_000,
        1024,
        64,
        4,
        64,
    ) == 390_625
    # A partial final rollout rounds up instead of reaching the floor early.
    assert L.decay_gradient_steps_for_environment_budget(10, 3, 2, 1, 1) == 2

    config = L.PPOConfig(
        decay_gradient_steps=None,
        decay_environment_steps=100_000_000,
        rollout_length=64,
        num_epochs=4,
        num_minibatches=64,
    )
    assert L.resolve_decay_gradient_steps(config, 1024) == 390_625
    assert L.resolve_decay_gradient_steps(
        L.PPOConfig(decay_gradient_steps=17), 1024
    ) == 17
    with pytest.raises(ValueError, match="must be resolved"):
        L.learning_rate(config, 0)


@pytest.mark.parametrize("field_index", range(5))
def test_environment_budget_rejects_nonpositive_dimensions(field_index):
    values = [100, 2, 4, 3, 5]
    values[field_index] = 0
    with pytest.raises(ValueError, match="positive int"):
        L.decay_gradient_steps_for_environment_budget(*values)


def _actor_inputs():
    active = jnp.ones((N.BOARD_SIZE, N.BOARD_SIZE), dtype=bool)
    return F.ActorInputs(
        planes=jnp.zeros(
            (N.NUM_INPUT_PLANES, N.BOARD_SIZE, N.BOARD_SIZE),
            dtype=jnp.float32,
        ),
        scalars=jnp.zeros((N.NUM_INPUT_SCALARS,), dtype=jnp.float32),
        move_mask8=jnp.ones(
            (N.NUM_MOVE_CHANNELS, N.BOARD_SIZE, N.BOARD_SIZE), dtype=bool
        ),
        build_mask=active,
        active=active,
    )


def _critic_inputs():
    return C.CriticInputs(
        planes=jnp.zeros(
            (C.NUM_INPUT_PLANES, C.BOARD_SIZE, C.BOARD_SIZE),
            dtype=jnp.float32,
        ),
        scalars=jnp.zeros((C.NUM_INPUT_SCALARS,), dtype=jnp.float32),
        active=jnp.ones((C.BOARD_SIZE, C.BOARD_SIZE), dtype=bool),
    )


def test_bfloat16_compute_keeps_float32_outputs_and_master_parameters():
    config = L.PPOConfig(compute_dtype="bfloat16")
    policy = L.mixed_precision_policy(config)
    assert policy.parameter_dtype == jnp.dtype(jnp.float32)
    assert policy.compute_dtype == jnp.dtype(jnp.bfloat16)
    assert policy.output_dtype == jnp.dtype(jnp.float32)
    assert policy.reduction_dtype == jnp.dtype(jnp.float32)

    actor_params = N.init_actor(jax.random.PRNGKey(1))
    critic_params = C.init_critic(jax.random.PRNGKey(2))
    low_precision_actor = jax.tree.map(
        lambda value: value.astype(jnp.bfloat16), actor_params
    )
    low_precision_critic = jax.tree.map(
        lambda value: value.astype(jnp.bfloat16), critic_params
    )
    state = L.init_learner_state(
        low_precision_actor,
        low_precision_critic,
        jax.random.PRNGKey(3),
    )
    assert all(
        leaf.dtype == jnp.float32
        for leaf in jax.tree.leaves(state.actor_params)
    )
    assert all(
        leaf.dtype == jnp.float32
        for leaf in jax.tree.leaves(state.critic_params)
    )
    assert all(
        leaf.dtype == jnp.float32
        for leaf in jax.tree.leaves(state.optimizer_state)
        if jnp.issubdtype(leaf.dtype, jnp.floating)
    )

    actor_output = L.actor_forward_train(
        state.actor_params, _actor_inputs(), policy.compute_dtype
    )
    critic_output = L.critic_forward_train(
        state.critic_params, _critic_inputs(), policy.compute_dtype
    )
    for leaf in jax.tree.leaves((actor_output, critic_output)):
        assert leaf.dtype == jnp.float32
        assert bool(jnp.all(jnp.isfinite(leaf)))

    distribution = P.make_dist(
        actor_output,
        _actor_inputs().move_mask8,
        _actor_inputs().build_mask,
    )
    action = jnp.asarray([P.ENGINE_KIND_PASS, 0, 0, 0, 0], dtype=jnp.int32)
    new_log_prob = P.log_prob(distribution, action)
    log_ratio = jnp.log(jnp.float32(1.5))
    batch = L.PPOMinibatch(
        actor_inputs=jax.tree.map(lambda value: value[None], _actor_inputs()),
        critic_inputs=jax.tree.map(lambda value: value[None], _critic_inputs()),
        actions=action[None],
        old_log_probs=(new_log_prob - log_ratio)[None],
        advantages=jnp.zeros((1,), dtype=jnp.float32),
        returns=critic_output.full_value[None],
        old_values=critic_output.full_value[None],
        opening_mask=jnp.zeros((1,), dtype=bool),
    )
    loss, diagnostics = L._loss(
        state.actor_params,
        state.critic_params,
        batch,
        config,
    )
    assert loss.dtype == jnp.float32
    assert all(value.dtype == jnp.float32 for value in diagnostics)
    np.testing.assert_allclose(
        diagnostics.approximate_kl,
        (jnp.float32(1.5) - jnp.float32(1.0)) - log_ratio,
        rtol=1e-5,
        atol=1e-6,
    )
    # Training forwards cast temporary copies, never the master trees.
    assert all(
        leaf.dtype == jnp.float32
        for leaf in jax.tree.leaves(
            (state.actor_params, state.critic_params)
        )
    )


def test_adam_clips_actor_and_critic_gradients_independently():
    actor_params = {"weight": jnp.zeros((2,), dtype=jnp.float32)}
    critic_params = {"weight": jnp.zeros((1,), dtype=jnp.float32)}
    state = L.init_learner_state(
        actor_params, critic_params, jax.random.PRNGKey(0)
    )
    actor_gradient = {"weight": jnp.asarray([3.0, 4.0])}
    critic_gradient = {"weight": jnp.asarray([12.0])}
    config = L.PPOConfig(
        actor_max_grad_norm=2.0,
        critic_max_grad_norm=6.0,
        learning_rate=0.01,
        end_learning_rate_fraction=1.0,
        warmup_gradient_steps=0,
        decay_gradient_steps=1,
        adam_beta1=0.0,
        adam_beta2=0.0,
    )

    (
        _,
        _,
        optimizer,
        actor_norm,
        actor_clipped_norm,
        critic_norm,
        critic_clipped_norm,
        _,
    ) = L._adam_update(
        state.actor_params,
        state.critic_params,
        state.optimizer_state,
        actor_gradient,
        critic_gradient,
        config,
    )

    np.testing.assert_allclose(actor_norm, 5.0, rtol=0, atol=1e-6)
    np.testing.assert_allclose(actor_clipped_norm, 2.0, rtol=0, atol=1e-6)
    np.testing.assert_allclose(critic_norm, 12.0, rtol=0, atol=1e-6)
    np.testing.assert_allclose(critic_clipped_norm, 6.0, rtol=0, atol=1e-6)
    assert int(optimizer.step) == 1
    np.testing.assert_allclose(
        optimizer.actor_m["weight"],
        np.asarray([3.0, 4.0], dtype=np.float32) * np.float32(2.0 / 5.0),
        rtol=1e-6,
        atol=0,
    )
    np.testing.assert_allclose(
        optimizer.critic_m["weight"],
        np.asarray([6.0], dtype=np.float32),
        rtol=1e-6,
        atol=0,
    )


def test_diagnostics_keep_weighted_build_probability_and_minibatch_spikes():
    ordinary = jnp.asarray([1.0, 3.0], dtype=jnp.float32)
    losses = L.LossDiagnostics(
        total_loss=ordinary,
        policy_loss=ordinary,
        value_loss=ordinary,
        full_value_loss=ordinary,
        opening_value_loss=ordinary,
        opening_sample_frequency=jnp.asarray([0.25, 0.75]),
        entropy_type=ordinary,
        entropy_move=ordinary,
        entropy_build=ordinary,
        build_floor_loss=ordinary,
        approximate_kl=jnp.asarray([0.1, 0.7], dtype=jnp.float32),
        clip_fraction=ordinary,
        eligible_build_frequency=ordinary,
        eligible_build_probability_sum=jnp.asarray(
            [0.9, 0.9], dtype=jnp.float32
        ),
        eligible_build_count=jnp.asarray([9.0, 1.0], dtype=jnp.float32),
        eligible_build_site_entropy_sum=jnp.asarray(
            [9.0, 1.0], dtype=jnp.float32
        ),
        eligible_build_site_entropy_normalized_sum=jnp.asarray(
            [0.45, 0.05], dtype=jnp.float32
        ),
        selected_build_frequency=ordinary,
        selected_build_count=jnp.asarray([3.0, 1.0], dtype=jnp.float32),
        actor_logit_rms=ordinary,
        critic_value_rms=ordinary,
    )
    minibatches = L._MinibatchDiagnostics(
        losses=losses,
        actor_gradient_norm=jnp.asarray([2.0, 5.0], dtype=jnp.float32),
        actor_clipped_gradient_norm=jnp.asarray(
            [1.0, 1.0], dtype=jnp.float32
        ),
        critic_gradient_norm=jnp.asarray([3.0, 9.0], dtype=jnp.float32),
        critic_clipped_gradient_norm=jnp.asarray(
            [1.0, 1.0], dtype=jnp.float32
        ),
        learning_rate=ordinary,
        advantage_mean=ordinary,
        advantage_std=ordinary,
    )

    diagnostics = L._aggregate_minibatch_diagnostics(minibatches)

    np.testing.assert_allclose(
        diagnostics.eligible_build_probability, 0.18, rtol=0, atol=1e-7
    )
    np.testing.assert_allclose(
        diagnostics.eligible_build_site_entropy, 1.0, rtol=0, atol=1e-7
    )
    np.testing.assert_allclose(
        diagnostics.eligible_build_site_entropy_normalized,
        0.05,
        rtol=0,
        atol=1e-7,
    )
    np.testing.assert_allclose(
        diagnostics.selected_build_probability, 0.4, rtol=0, atol=1e-7
    )
    np.testing.assert_allclose(diagnostics.approximate_kl, 0.4, atol=1e-7)
    np.testing.assert_allclose(diagnostics.max_approximate_kl, 0.7, atol=0)
    np.testing.assert_allclose(diagnostics.actor_gradient_norm, 3.5, atol=0)
    np.testing.assert_allclose(
        diagnostics.max_actor_gradient_norm, 5.0, atol=0
    )
    np.testing.assert_allclose(diagnostics.critic_gradient_norm, 6.0, atol=0)
    np.testing.assert_allclose(
        diagnostics.max_critic_gradient_norm, 9.0, atol=0
    )


    no_eligible_losses = losses._replace(
        eligible_build_frequency=jnp.zeros((2,), dtype=jnp.float32),
        eligible_build_probability_sum=jnp.zeros((2,), dtype=jnp.float32),
        eligible_build_count=jnp.zeros((2,), dtype=jnp.float32),
        eligible_build_site_entropy_sum=jnp.zeros((2,), dtype=jnp.float32),
        eligible_build_site_entropy_normalized_sum=jnp.zeros(
            (2,), dtype=jnp.float32
        ),
        selected_build_count=jnp.zeros((2,), dtype=jnp.float32),
    )
    no_eligible = L._aggregate_minibatch_diagnostics(
        minibatches._replace(losses=no_eligible_losses)
    )
    assert float(no_eligible.eligible_build_frequency) == 0.0
    assert float(no_eligible.eligible_build_probability) == 0.0
    assert float(no_eligible.eligible_build_site_entropy) == 0.0
    assert float(no_eligible.eligible_build_site_entropy_normalized) == 0.0
    assert float(no_eligible.selected_build_probability) == 0.0
    assert bool(jnp.isfinite(no_eligible.eligible_build_probability))


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("gamma", 0.0),
        ("gamma", float("nan")),
        ("gae_lambda", 1.01),
        ("clip_epsilon", 0.0),
        ("value_clip_epsilon", 0.0),
        ("value_loss_coefficient", -0.1),
        ("entropy_type_coefficient", -0.1),
        ("build_floor_probability", 0.0),
        ("build_floor_probability", 1.0),
        ("build_floor_probability", float("nan")),
        ("build_floor_probability", np.float32(0.02)),
        ("build_floor_probability", jnp.asarray(0.02)),
        ("build_floor_coefficient", -0.1),
        ("actor_max_grad_norm", 0.0),
        ("critic_max_grad_norm", 0.0),
        ("learning_rate", 0.0),
        ("end_learning_rate_fraction", 1.01),
        ("adam_beta1", 1.0),
        ("adam_beta2", 1.0),
        ("adam_epsilon", 0.0),
        ("warmup_gradient_steps", -1),
        ("warmup_gradient_steps", 1.5),
        ("decay_gradient_steps", -1),
        ("decay_gradient_steps", 1.5),
        ("decay_environment_steps", 0),
        ("num_epochs", 0),
        ("num_minibatches", 0),
        ("rollout_length", 0),
        ("rollout_length", 1.5),
        ("truncation_bootstrap_capacity", 0),
        ("truncation_bootstrap_capacity", 1.5),
        ("compute_dtype", "float16"),
    ],
)
def test_ppo_config_rejects_invalid_values(field, value):
    with pytest.raises((TypeError, ValueError)):
        L.PPOConfig(**{field: value})


def test_ppo_config_round_trip_is_strict():
    config = L.PPOConfig(compute_dtype="float32", value_clip_epsilon=None)
    encoded = config.to_dict()
    assert encoded["gamma"] == 0.999
    assert encoded["actor_max_grad_norm"] == 1.0
    assert encoded["critic_max_grad_norm"] == 1.0
    assert encoded["decay_gradient_steps"] is None
    assert encoded["decay_environment_steps"] == 100_000_000
    assert encoded["num_minibatches"] == 64
    assert encoded["rollout_length"] == 64
    assert (
        encoded["truncation_bootstrap_capacity"]
        == R.TRUNCATION_BOOTSTRAP_CAPACITY
    )
    assert L.PPOConfig.from_dict(encoded) == config
    with pytest.raises(TypeError, match="must be an object"):
        L.PPOConfig.from_dict([])
    with pytest.raises(ValueError, match="fields mismatch"):
        L.PPOConfig.from_dict({**encoded, "unknown": 1})
    missing = dict(encoded)
    del missing["gamma"]
    with pytest.raises(ValueError, match="fields mismatch"):
        L.PPOConfig.from_dict(missing)
