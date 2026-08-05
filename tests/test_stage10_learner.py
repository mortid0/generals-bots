"""Stage 10 frozen-opponent PPO masking contracts."""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from training import critic as C
from training import features as F
from training import learner as L
from training import network as N
from training import policy as P


def _actor_inputs():
    active = jnp.ones(
        (F.ACTOR_BOARD_SIZE, F.ACTOR_BOARD_SIZE), dtype=bool
    )
    return F.ActorInputs(
        planes=jnp.zeros(
            (len(F.CHANNELS), F.ACTOR_BOARD_SIZE, F.ACTOR_BOARD_SIZE),
            dtype=jnp.float32,
        ),
        scalars=jnp.zeros((len(F.SCALARS),), dtype=jnp.float32),
        move_mask8=jnp.ones(
            (
                P.NUM_MOVE_CHANNELS,
                F.ACTOR_BOARD_SIZE,
                F.ACTOR_BOARD_SIZE,
            ),
            dtype=bool,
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


def _batch(
    actor_params,
    critic_params,
    *,
    actor_mask,
    frozen_action,
    frozen_advantage,
):
    actor_inputs = _actor_inputs()
    critic_inputs = _critic_inputs()
    output = N.actor_forward(actor_params, actor_inputs)
    distribution = P.make_dist(
        output, actor_inputs.move_mask8, actor_inputs.build_mask
    )
    candidate_action = jnp.asarray(
        [P.ENGINE_KIND_PASS, 0, 0, 0, 0], dtype=jnp.int32
    )
    candidate_log_prob = P.log_prob(distribution, candidate_action)
    critic_output = C.critic_forward(critic_params, critic_inputs)
    return L.PPOMinibatch(
        actor_inputs=jax.tree.map(
            lambda value: jnp.repeat(value[None], 2, axis=0),
            actor_inputs,
        ),
        critic_inputs=jax.tree.map(
            lambda value: jnp.repeat(value[None], 2, axis=0),
            critic_inputs,
        ),
        actions=jnp.stack((candidate_action, frozen_action)),
        old_log_probs=jnp.asarray(
            [candidate_log_prob, -1_000.0], dtype=jnp.float32
        ),
        advantages=jnp.asarray(
            [1.0, frozen_advantage], dtype=jnp.float32
        ),
        returns=jnp.asarray(
            [
                critic_output.full_value + 1.0,
                critic_output.full_value - 1.0,
            ],
            dtype=jnp.float32,
        ),
        old_values=jnp.repeat(critic_output.full_value[None], 2),
        opening_mask=jnp.zeros((2,), dtype=bool),
        actor_mask=jnp.asarray(actor_mask, dtype=bool),
    )


def _assert_trees_equal(left, right):
    assert jax.tree.structure(left) == jax.tree.structure(right)
    for left_leaf, right_leaf in zip(
        jax.tree.leaves(left), jax.tree.leaves(right), strict=True
    ):
        np.testing.assert_array_equal(left_leaf, right_leaf)


def test_masked_advantage_normalization_uses_only_learner_seats():
    advantages = jnp.asarray(
        [[[1.0, 100.0], [3.0, 200.0]]], dtype=jnp.float32
    )
    mask = jnp.asarray([[[True, False], [True, False]]])
    normalized = L.normalize_advantages(advantages, mask=mask)

    assert float(normalized.mean) == 2.0
    assert float(normalized.std) == 1.0
    np.testing.assert_array_equal(
        normalized.values,
        np.asarray([[[-1.0, 0.0], [1.0, 0.0]]], dtype=np.float32),
    )


def test_policy_ratio_and_floor_masks_have_zero_frozen_gradient():
    mask = jnp.asarray([True, False])
    old = jnp.asarray([0.0, -1_000.0], dtype=jnp.float32)
    advantages = jnp.asarray([1.0, 1_000.0], dtype=jnp.float32)

    def objective(new):
        policy, _, _ = L.clipped_policy_objective(
            new, old, advantages, 0.2, mask=mask
        )
        floor = L.build_probability_floor_loss(
            new,
            jnp.asarray([True, True]),
            probability_floor=0.02,
            coefficient=1.0,
            sample_mask=mask,
        )
        return policy + floor

    gradient = jax.grad(objective)(
        jnp.asarray([-0.1, 1_000.0], dtype=jnp.float32)
    )
    assert bool(jnp.all(jnp.isfinite(gradient)))
    assert float(gradient[0]) != 0.0
    assert float(gradient[1]) == 0.0

    inactive = jnp.asarray([False, False])
    infinite = jnp.asarray([-jnp.inf, jnp.inf], dtype=jnp.float32)

    def inactive_policy(new):
        loss, ratios, _ = L.clipped_policy_objective(
            new,
            infinite,
            jnp.asarray([1.0, -1.0]),
            0.2,
            mask=inactive,
        )
        return loss, ratios

    (inactive_loss, ratios), inactive_gradient = jax.value_and_grad(
        inactive_policy, has_aux=True
    )(infinite)
    assert float(inactive_loss) == 0.0
    np.testing.assert_array_equal(ratios, np.ones((2,), dtype=np.float32))
    np.testing.assert_array_equal(
        inactive_gradient, np.zeros((2,), dtype=np.float32)
    )

    def inactive_floor(log_probs):
        return L.build_probability_floor_loss(
            log_probs,
            jnp.asarray([True]),
            probability_floor=0.02,
            coefficient=1.0,
            sample_mask=jnp.asarray([False]),
        )

    floor_value, floor_gradient = jax.value_and_grad(inactive_floor)(
        jnp.asarray([-jnp.inf], dtype=jnp.float32)
    )
    assert float(floor_value) == 0.0
    np.testing.assert_array_equal(
        floor_gradient, np.zeros((1,), dtype=np.float32)
    )


def test_frozen_action_cannot_change_actor_gradient_or_diagnostics():
    actor_params = N.init_actor(jax.random.PRNGKey(1))
    critic_params = C.init_critic(jax.random.PRNGKey(2))
    config = L.PPOConfig(
        compute_dtype="float32",
        value_loss_coefficient=0.0,
        num_epochs=1,
        num_minibatches=1,
        rollout_length=1,
    )
    move = P.encode_action(
        P.TYPE_MOVE, 0, F.ACTOR_BOARD_SIZE, F.ACTOR_BOARD_SIZE
    )
    build = P.encode_action(
        P.TYPE_BUILD, 7, F.ACTOR_BOARD_SIZE, F.ACTOR_BOARD_SIZE
    )
    first = _batch(
        actor_params,
        critic_params,
        actor_mask=[True, False],
        frozen_action=move,
        frozen_advantage=10.0,
    )
    second = _batch(
        actor_params,
        critic_params,
        actor_mask=[True, False],
        frozen_action=build,
        frozen_advantage=-10_000.0,
    )

    def actor_result(batch):
        (loss, diagnostics), gradient = jax.value_and_grad(
            lambda params: L._loss(
                params, critic_params, batch, config
            ),
            has_aux=True,
        )(actor_params)
        return loss, diagnostics, gradient

    first_loss, first_diagnostics, first_gradient = actor_result(first)
    second_loss, second_diagnostics, second_gradient = actor_result(second)
    np.testing.assert_array_equal(first_loss, second_loss)
    _assert_trees_equal(first_gradient, second_gradient)
    for name in (
        "policy_loss",
        "entropy_type",
        "entropy_move",
        "entropy_build",
        "build_floor_loss",
        "approximate_kl",
        "clip_fraction",
        "selected_build_frequency",
        "actor_logit_rms",
    ):
        np.testing.assert_array_equal(
            getattr(first_diagnostics, name),
            getattr(second_diagnostics, name),
        )
    assert float(first_diagnostics.actor_sample_count) == 1.0


def test_all_frozen_batch_has_zero_actor_gradient_but_trains_critic():
    actor_params = N.init_actor(jax.random.PRNGKey(3))
    critic_params = C.init_critic(jax.random.PRNGKey(4))
    config = L.PPOConfig(
        compute_dtype="float32",
        value_loss_coefficient=1.0,
        entropy_type_coefficient=0.0,
        entropy_move_coefficient=0.0,
        entropy_build_coefficient=0.0,
        build_floor_coefficient=0.0,
        num_epochs=1,
        num_minibatches=1,
        rollout_length=1,
    )
    batch = _batch(
        actor_params,
        critic_params,
        actor_mask=[False, False],
        frozen_action=P.encode_action(
            P.TYPE_BUILD, 0, F.ACTOR_BOARD_SIZE, F.ACTOR_BOARD_SIZE
        ),
        frozen_advantage=1_000.0,
    )
    batch = batch._replace(returns=batch.old_values + 1.0)
    (_, diagnostics), (actor_gradient, critic_gradient) = jax.value_and_grad(
        L._loss, argnums=(0, 1), has_aux=True
    )(actor_params, critic_params, batch, config)

    assert all(
        bool(jnp.all(leaf == 0.0)) for leaf in jax.tree.leaves(actor_gradient)
    )
    assert any(
        bool(jnp.any(leaf != 0.0))
        for leaf in jax.tree.leaves(critic_gradient)
    )
    assert float(diagnostics.actor_sample_count) == 0.0
    for name in (
        "policy_loss",
        "entropy_type",
        "entropy_move",
        "entropy_build",
        "build_floor_loss",
        "approximate_kl",
        "clip_fraction",
        "actor_logit_rms",
    ):
        assert float(getattr(diagnostics, name)) == 0.0
    assert all(bool(jnp.isfinite(value)) for value in diagnostics)

    unmasked = batch._replace(actor_mask=None)
    _, legacy_diagnostics = L._loss(
        actor_params, critic_params, unmasked, config
    )
    assert float(legacy_diagnostics.actor_sample_count) == 2.0
