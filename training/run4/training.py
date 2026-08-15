"""One exact Run4 PPO update over a collected rollout.

This module is the narrow integration layer between the Run4 collector,
history-aware network, hierarchical policy, and the generic learner
primitives.  A rollout is flattened in time/game/seat order, advantages are
normalized over that complete population, and only the largest absolute
advantages are retained.  The selected population is shuffled exactly once
and consumed as complete minibatches.

The optimizer advances once per minibatch.  The outer learner update counter,
learner RNG, and EMA advance exactly once after the complete PPO update, which
keeps checkpoint/resume behavior unambiguous.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import jax.random as jrandom

from training import policy as P
from training.run4 import learner as L
from training.run4 import network as N
from training.run4 import ownership as O
from training.run4 import rollout as R
from training.run4.config import Run4Config


NUM_PLAYERS = 2


class PPOMinibatch(NamedTuple):
    """Selected flat samples consumed by one optimizer step."""

    inputs: object
    actions: jnp.ndarray
    old_log_probs: jnp.ndarray
    advantages: jnp.ndarray
    returns: jnp.ndarray


class TrainingDiagnostics(NamedTuple):
    """Aggregated optimizer, policy, and selection evidence for one update."""

    total_loss: jnp.ndarray
    policy_loss: jnp.ndarray
    value_loss: jnp.ndarray
    entropy: jnp.ndarray
    approximate_kl: jnp.ndarray
    max_approximate_kl: jnp.ndarray
    clip_fraction: jnp.ndarray
    ratio_mean: jnp.ndarray
    gradient_norm: jnp.ndarray
    clipped_gradient_norm: jnp.ndarray
    max_gradient_norm: jnp.ndarray
    learning_rate: jnp.ndarray
    entropy_coefficient: jnp.ndarray
    schedule_progress: jnp.ndarray
    effective_ema_decay: jnp.ndarray
    learner_samples_this_update: jnp.ndarray
    advantage_mean: jnp.ndarray
    advantage_std: jnp.ndarray
    selected_count: jnp.ndarray
    selected_fraction: jnp.ndarray
    selected_advantage_mean: jnp.ndarray
    selected_advantage_min: jnp.ndarray
    selected_advantage_max: jnp.ndarray
    selected_absolute_advantage_mean: jnp.ndarray
    selected_absolute_advantage_min: jnp.ndarray
    selected_absolute_advantage_max: jnp.ndarray
    selected_negative_fraction: jnp.ndarray


class _MinibatchDiagnostics(NamedTuple):
    loss: L.PPOLoss
    gradient_norm: jnp.ndarray
    clipped_gradient_norm: jnp.ndarray


def _validate_rollout(batch: R.RolloutBatch, config: Run4Config) -> tuple[int, int, int]:
    if not isinstance(batch, R.RolloutBatch):
        raise TypeError("batch must be a Run4 RolloutBatch")
    sample_shape = batch.rewards.shape
    if len(sample_shape) != 3 or sample_shape[-1] != NUM_PLAYERS:
        raise ValueError(
            "rollout rewards must have shape (T,B,2), "
            f"got {sample_shape}"
        )
    time_count, batch_size, players = sample_shape
    if time_count != config.rollout_length:
        raise ValueError(
            "rollout time axis must match configured rollout_length "
            f"{config.rollout_length}, got {time_count}"
        )
    if batch_size != config.num_envs:
        raise ValueError(
            "rollout batch axis must match configured num_envs "
            f"{config.num_envs}, got {batch_size}"
        )
    for name in (
        "behavior_log_probs",
        "values",
        "terminated",
        "hard_draw_truncated",
    ):
        value = getattr(batch, name)
        if value.shape != sample_shape:
            raise ValueError(
                f"rollout {name} must have shape {sample_shape}, "
                f"got {value.shape}"
            )
    if batch.actions.shape != sample_shape + (P.ACTION_SIZE,):
        raise ValueError(
            "rollout actions must have shape "
            f"{sample_shape + (P.ACTION_SIZE,)}, got {batch.actions.shape}"
        )
    if batch.final_bootstrap.shape != sample_shape[1:]:
        raise ValueError(
            "rollout final_bootstrap must have shape "
            f"{sample_shape[1:]}, got {batch.final_bootstrap.shape}"
        )
    for name in ("episode_ids", "episode_starts"):
        value = getattr(batch, name)
        if value.shape != sample_shape:
            raise ValueError(
                f"rollout {name} must have shape {sample_shape}, "
                f"got {value.shape}"
            )
    for path, value in jax.tree_util.tree_leaves_with_path(batch.inputs):
        if value.shape[:3] != sample_shape:
            rendered = jax.tree_util.keystr(path)
            raise ValueError(
                "rollout input leaves must start with (T,B,2); "
                f"input{rendered} has shape {value.shape}"
            )
    return time_count, batch_size, time_count * batch_size * players


def _flatten_samples(tree):
    """Flatten the leading ``(T,B,2)`` axes of every rollout leaf."""

    return jax.tree.map(
        lambda value: value.reshape((-1,) + value.shape[3:]),
        tree,
    )


def _gather_minibatch(
    flat_inputs,
    flat_actions,
    flat_old_log_probs,
    flat_advantages,
    flat_returns,
    indices,
) -> PPOMinibatch:
    stored_inputs = jax.tree.map(lambda value: value[indices], flat_inputs)
    return PPOMinibatch(
        inputs=R.restore_actor_inputs(stored_inputs),
        actions=flat_actions[indices],
        old_log_probs=flat_old_log_probs[indices],
        advantages=flat_advantages[indices],
        returns=flat_returns[indices],
    )


def _loss(
    params,
    batch: PPOMinibatch,
    config: Run4Config,
    entropy_coefficient,
) -> tuple[jnp.ndarray, L.PPOLoss]:
    def score_one(inputs, action):
        outputs = N.actor_forward(params, inputs, config.model)
        distribution = P.make_dist(
            outputs, inputs.move_mask8, inputs.build_mask
        )
        return (
            P.log_prob(distribution, action),
            L.hierarchical_joint_entropy(distribution),
            outputs.value_logits,
        )

    new_log_probs, joint_entropies, value_logits = jax.vmap(score_one)(
        batch.inputs, batch.actions
    )
    losses = L.ppo_loss(
        new_log_probs,
        batch.old_log_probs,
        batch.advantages,
        value_logits,
        batch.returns,
        joint_entropies,
        entropy_coefficient=entropy_coefficient,
        clip_epsilon=config.clip_epsilon,
        value_coefficient=config.value_coefficient,
        num_bins=config.model.value_bins,
        value_min=config.model.value_min,
        value_max=config.model.value_max,
        sigma=config.hl_gauss_sigma,
    )
    return losses.total, losses


def _aggregate_diagnostics(
    minibatches: _MinibatchDiagnostics,
    normalized: L.NormalizedAdvantages,
    selection: L.AdvantageSelection,
    *,
    total_samples: int,
    learning_rate,
    entropy_coefficient,
    schedule_progress,
    effective_ema_decay,
    learner_samples_this_update,
) -> TrainingDiagnostics:
    mean = lambda value: jnp.mean(value, axis=0, dtype=jnp.float32)
    losses = minibatches.loss
    signed = selection.advantages.astype(jnp.float32)
    absolute = selection.absolute_advantages.astype(jnp.float32)
    negative = (signed < jnp.float32(0.0)).astype(jnp.float32)
    return TrainingDiagnostics(
        total_loss=mean(losses.total),
        policy_loss=mean(losses.policy),
        value_loss=mean(losses.value),
        entropy=mean(losses.entropy),
        approximate_kl=mean(losses.approximate_kl),
        max_approximate_kl=jnp.max(losses.approximate_kl, axis=0),
        clip_fraction=mean(losses.clip_fraction),
        ratio_mean=mean(losses.ratio_mean),
        gradient_norm=mean(minibatches.gradient_norm),
        clipped_gradient_norm=mean(minibatches.clipped_gradient_norm),
        max_gradient_norm=jnp.max(minibatches.gradient_norm, axis=0),
        learning_rate=jnp.asarray(learning_rate, dtype=jnp.float32),
        entropy_coefficient=jnp.asarray(
            entropy_coefficient, dtype=jnp.float32
        ),
        schedule_progress=jnp.asarray(schedule_progress, dtype=jnp.float32),
        effective_ema_decay=jnp.asarray(
            effective_ema_decay, dtype=jnp.float32
        ),
        learner_samples_this_update=jnp.asarray(
            learner_samples_this_update, dtype=jnp.int32
        ),
        advantage_mean=normalized.mean,
        advantage_std=normalized.std,
        selected_count=jnp.asarray(signed.size, dtype=jnp.int32),
        selected_fraction=(
            jnp.float32(signed.size) / jnp.float32(total_samples)
        ),
        selected_advantage_mean=jnp.mean(signed, dtype=jnp.float32),
        selected_advantage_min=jnp.min(signed),
        selected_advantage_max=jnp.max(signed),
        selected_absolute_advantage_mean=jnp.mean(
            absolute, dtype=jnp.float32
        ),
        selected_absolute_advantage_min=jnp.min(absolute),
        selected_absolute_advantage_max=jnp.max(absolute),
        selected_negative_fraction=jnp.mean(negative, dtype=jnp.float32),
    )


def make_ppo_update(config: Run4Config, trainable_mask=None):
    """Build the jitted, one-epoch Run4 PPO update.

    The returned callable has signature ``(LearnerState, RolloutBatch) ->
    (LearnerState, TrainingDiagnostics)``.  It consumes precisely one split of
    the learner RNG: the first child becomes the next saved key and the second
    shuffles the selected samples.
    """

    if not isinstance(config, Run4Config):
        raise TypeError("config must be a Run4Config")
    if config.num_epochs != 1:
        raise ValueError("the published Run4 recipe requires exactly one PPO epoch")
    if trainable_mask is None:
        trainable_mask = jnp.ones((config.num_envs, NUM_PLAYERS), dtype=jnp.bool_)
    else:
        if isinstance(trainable_mask, jax.core.Tracer):
            raise TypeError("trainable_mask must be a concrete frozen plan")
        trainable_mask = jnp.asarray(trainable_mask)
    O.validate_trainable_mask(trainable_mask, config.num_envs)
    learner_samples_per_update = O.learner_sample_count(
        trainable_mask, config.rollout_length
    )

    def update(state: L.LearnerState, batch: R.RolloutBatch):
        if not isinstance(state, L.LearnerState):
            raise TypeError("state must be a Run4 LearnerState")
        _, _, total_samples = _validate_rollout(batch, config)
        targets = L.sparse_wdl_gae(
            batch.rewards,
            batch.values,
            batch.terminated,
            batch.hard_draw_truncated,
            batch.final_bootstrap,
            gamma=config.gamma,
            gae_lambda=config.gae_lambda,
        )
        learner_selection = O.select_learner_advantages(
            targets.advantages,
            trainable_mask,
            fraction=config.advantage_top_fraction,
            minibatch_size=config.minibatch_size,
        )
        normalized_values = jnp.zeros(
            (total_samples,), dtype=jnp.float32
        ).at[learner_selection.indices].set(
            learner_selection.normalized_advantages
        ).reshape(targets.advantages.shape)
        normalized = L.NormalizedAdvantages(
            values=normalized_values,
            mean=learner_selection.mean,
            std=learner_selection.std,
        )
        selection = L.AdvantageSelection(
            indices=learner_selection.indices,
            advantages=learner_selection.normalized_advantages,
            absolute_advantages=jnp.abs(
                learner_selection.normalized_advantages
            ),
        )

        next_rng, shuffle_rng = jrandom.split(state.rng_key)
        shuffled = selection.indices[
            jrandom.permutation(shuffle_rng, selection.indices.shape[0])
        ]
        minibatch_indices = shuffled.reshape(-1, config.minibatch_size)

        flat_inputs = _flatten_samples(batch.inputs)
        flat_actions = batch.actions.reshape(total_samples, P.ACTION_SIZE)
        flat_old_log_probs = batch.behavior_log_probs.reshape(total_samples)
        flat_advantages = normalized.values.reshape(total_samples)
        flat_returns = targets.returns.reshape(total_samples)
        schedule_progress = L.sample_schedule_progress(
            state.learner_samples,
            reference_batch_samples=config.reference_batch_samples,
        )
        rate = L.learning_rate_schedule(
            state.learner_samples,
            reference_batch_samples=config.reference_batch_samples,
            numerator=config.learning_rate_numerator,
            exponent=config.learning_rate_exponent,
            minimum=config.learning_rate_min,
            maximum=config.learning_rate_max,
        )
        entropy_coefficient = L.entropy_coefficient_schedule(
            state.learner_samples,
            reference_batch_samples=config.reference_batch_samples,
            start=config.entropy_start,
            exponent=config.entropy_exponent,
            minimum=config.entropy_min,
        )

        def minibatch_step(carry, indices):
            online_params, optimizer = carry
            minibatch = _gather_minibatch(
                flat_inputs,
                flat_actions,
                flat_old_log_probs,
                flat_advantages,
                flat_returns,
                indices,
            )
            def minibatch_loss(params):
                return _loss(
                    params, minibatch, config, entropy_coefficient
                )

            (_, losses), gradients = jax.value_and_grad(
                minibatch_loss, has_aux=True
            )(online_params)
            gradient_update = L.adam_step(
                online_params,
                gradients,
                optimizer,
                rate,
                max_gradient_norm=config.gradient_clip,
                beta1=config.adam_beta1,
                beta2=config.adam_beta2,
                epsilon=config.adam_epsilon,
            )
            diagnostics = _MinibatchDiagnostics(
                loss=losses,
                gradient_norm=gradient_update.gradient_norm,
                clipped_gradient_norm=gradient_update.clipped_gradient_norm,
            )
            return (
                gradient_update.params,
                gradient_update.optimizer,
            ), diagnostics

        (online_params, optimizer), minibatch_diagnostics = jax.lax.scan(
            minibatch_step,
            (state.online_params, state.optimizer),
            minibatch_indices,
        )
        ema_decay = L.effective_ema_decay(
            config.ema_decay,
            learner_samples_per_update,
            config.reference_batch_samples,
        )
        ema_params = L.update_ema(state.ema_params, online_params, ema_decay)
        next_state = L.LearnerState(
            online_params=online_params,
            ema_params=ema_params,
            optimizer=optimizer,
            update_step=state.update_step + jnp.int32(1),
            learner_samples=(
                state.learner_samples
                + jnp.asarray(learner_samples_per_update, dtype=jnp.uint32)
            ),
            rng_key=next_rng,
        )
        diagnostics = _aggregate_diagnostics(
            minibatch_diagnostics,
            normalized,
            selection,
            total_samples=learner_samples_per_update,
            learning_rate=rate,
            entropy_coefficient=entropy_coefficient,
            schedule_progress=schedule_progress,
            effective_ema_decay=ema_decay,
            learner_samples_this_update=learner_samples_per_update,
        )
        return next_state, diagnostics

    return jax.jit(update)
