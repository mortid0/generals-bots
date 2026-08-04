"""Deterministic Stage 6 PPO acceptance runs with the production models.

The default ``training`` mode runs repeated collect/update cycles on one map
from every 18--21 competition dimension.  It evaluates each freshly collected
on-policy batch before and after its update, so the acceptance signal does not
claim that a handful of random-policy turns improve gameplay.  Rollout reward,
GAE-return, policy-alignment, and value-error trends are all emitted.

The smaller ``gradient-direction`` mode retains the focused one-step 4x4
check.  It is useful when iterating on loss algebra, but is not the Stage 6
multi-update exit gate.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path
from typing import NamedTuple

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import jax
import jax.numpy as jnp
import numpy as np

from scripts import stage6_train as T6
from generals.core import game
from generals.core.env import GeneralsEnv
from training import collector as R
from training import critic as C
from training import learner as L
from training import network as N
from training import policy as P


SEED = 20260803
SYMMETRY = 5
COMPETITION_POOL_SIZE = len(R.COMPETITION_DIMENSIONS)
TRAINING_UPDATES = 3
TRAINING_NUM_ENVS = COMPETITION_POOL_SIZE
TRAINING_ROLLOUT_LENGTH = 4
TRAINING_NUM_EPOCHS = 1
TRAINING_NUM_MINIBATCHES = 2


class SmokeContext(NamedTuple):
    config: L.PPOConfig
    pool: game.GameState
    env: GeneralsEnv
    chunk: R.RolloutChunk
    learner_state: L.LearnerState
    fixed_batch: L.PPOMinibatch


class FixedBatchMetrics(NamedTuple):
    selected_action_log_probs: jnp.ndarray
    value_half_mse: jnp.ndarray


def smoke_config(*, learning_rate: float = 1.0e-6) -> L.PPOConfig:
    """Return the small, constant-rate float32 acceptance configuration."""
    return L.PPOConfig(
        compute_dtype="float32",
        num_epochs=1,
        num_minibatches=1,
        rollout_length=1,
        learning_rate=learning_rate,
        warmup_gradient_steps=0,
        decay_gradient_steps=0,
        end_learning_rate_fraction=1.0,
        value_clip_epsilon=None,
    )


def training_smoke_config(
    *,
    updates: int = TRAINING_UPDATES,
    rollout_length: int = TRAINING_ROLLOUT_LENGTH,
    learning_rate: float = 1.0e-5,
) -> L.PPOConfig:
    """Return the bounded real-pool acceptance-training configuration.

    The schedule spans the complete intended smoke run.  Two minibatches per
    update ensure that every outer update performs multiple optimizer steps.
    """
    if type(updates) is not int or updates < 2:
        raise ValueError("training smoke requires at least two updates")
    gradient_steps = updates * TRAINING_NUM_EPOCHS * TRAINING_NUM_MINIBATCHES
    return L.PPOConfig(
        compute_dtype="float32",
        num_epochs=TRAINING_NUM_EPOCHS,
        num_minibatches=TRAINING_NUM_MINIBATCHES,
        rollout_length=rollout_length,
        learning_rate=learning_rate,
        warmup_gradient_steps=2,
        decay_gradient_steps=gradient_steps,
        end_learning_rate_fraction=0.5,
    )


def _small_pool() -> game.GameState:
    """One valid 4x4 position with move and build choices for both seats."""
    grid = jnp.zeros((4, 4), dtype=jnp.int32)
    grid = grid.at[0, 0].set(1).at[3, 3].set(2)
    state = game.create_initial_state(grid)

    # Add one owned plain cell per seat.  Eighty armies exceeds the maximum
    # adjacent-general castle price, so both actor perspectives exercise the
    # legal-build type without changing the general cells' wire semantics.
    ownership = state.ownership
    ownership = ownership.at[0, 0, 1].set(True)
    ownership = ownership.at[1, 3, 2].set(True)
    neutral = state.ownership_neutral
    neutral = neutral.at[0, 1].set(False).at[3, 2].set(False)
    armies = state.armies.at[0, 1].set(jnp.int32(80))
    armies = armies.at[3, 2].set(jnp.int32(80))
    state = state._replace(
        armies=armies,
        ownership=ownership,
        ownership_neutral=neutral,
    )
    return jax.tree.map(lambda value: value[None], state)


def _fixed_minibatch(
    config: L.PPOConfig,
    chunk: R.RolloutChunk,
) -> L.PPOMinibatch:
    gae = L.generalized_advantage_estimate(
        chunk.steps.rewards,
        chunk.steps.values.full_value,
        chunk.steps.bootstrap_values.full_value,
        chunk.steps.reset,
        gamma=config.gamma,
        gae_lambda=config.gae_lambda,
    )
    normalized = L.normalize_advantages(gae.values)
    sample_count = int(np.prod(chunk.steps.rewards.shape))
    return L.gather_minibatch(
        chunk.steps,
        normalized.values,
        gae.returns,
        jnp.arange(sample_count, dtype=jnp.int32),
    )


def make_smoke_context(
    *,
    learning_rate: float = 1.0e-6,
) -> SmokeContext:
    """Collect one real-model rollout and construct its fixed PPO batch."""
    config = smoke_config(learning_rate=learning_rate)
    pool = _small_pool()
    env = GeneralsEnv(
        grid_dims=(4, 4),
        pool_size=1,
        truncation=20,
        build_castles=True,
        deathtouch_turn=None,
    )
    actor_key, critic_key, collector_key, learner_key = jax.random.split(
        jax.random.PRNGKey(SEED), 4
    )
    learner_state = L.init_learner_state(
        N.init_actor(actor_key),
        C.init_critic(critic_key),
        learner_key,
    )
    collector_state = R.initialize_from_pool(
        pool,
        collector_key,
        num_envs=1,
        symmetries=jnp.asarray([SYMMETRY], dtype=jnp.int32),
    )
    collect = R.make_rollout_chunk(
        env,
        config.rollout_length,
        policy_apply=L.make_policy_apply(config),
        critic_apply=L.make_critic_apply(config),
        truncation_bootstrap_capacity=config.truncation_bootstrap_capacity,
    )
    chunk = collect(
        learner_state.actor_params,
        learner_state.critic_params,
        collector_state,
        pool,
    )
    jax.block_until_ready(chunk)
    batch = _fixed_minibatch(config, chunk)
    jax.block_until_ready(batch)
    return SmokeContext(config, pool, env, chunk, learner_state, batch)


def fixed_objective(
    state: L.LearnerState,
    batch: L.PPOMinibatch,
    config: L.PPOConfig,
) -> float:
    """Evaluate the exact fixed-batch PPO objective used by the update."""
    loss, _ = L._loss(
        state.actor_params,
        state.critic_params,
        batch,
        config,
    )
    return float(jax.device_get(loss))


def fixed_batch_metrics(
    state: L.LearnerState,
    batch: L.PPOMinibatch,
    config: L.PPOConfig,
) -> FixedBatchMetrics:
    """Score selected actions and critic error on the fixed PPO batch."""
    compute_dtype = L.mixed_precision_policy(config).compute_dtype

    def score_action(inputs, action):
        outputs = L.actor_forward_train(
            state.actor_params,
            inputs,
            compute_dtype,
        )
        distribution = P.make_dist(
            outputs,
            inputs.move_mask8,
            inputs.build_mask,
        )
        return P.log_prob(distribution, action)

    selected_log_probs = jax.vmap(score_action)(
        batch.actor_inputs,
        batch.actions,
    ).astype(jnp.float32)
    values = jax.vmap(
        lambda inputs: L.critic_forward_train(
            state.critic_params,
            inputs,
            compute_dtype,
        ).full_value
    )(batch.critic_inputs).astype(jnp.float32)
    value_half_mse = jnp.float32(0.5) * jnp.mean(
        jnp.square(values - batch.returns.astype(jnp.float32)),
        dtype=jnp.float32,
    )
    return FixedBatchMetrics(selected_log_probs, value_half_mse)


def _diagnostics_dict(diagnostics: L.PPODiagnostics) -> dict[str, float]:
    return {
        name: float(jax.device_get(value))
        for name, value in zip(diagnostics._fields, diagnostics)
    }


def gradient_proxy_summary(moment_tree) -> dict[str, float | int | bool]:
    """Summarize per-leaf clipped-gradient proxies from first-step Adam m."""
    statistics = L.tree_statistics(moment_tree)
    leaf_rms = [
        value for name, value in statistics.items() if name.endswith(".rms")
    ]
    finite = bool(leaf_rms) and all(np.isfinite(value) for value in leaf_rms)
    return {
        "finite": finite,
        "min_leaf_rms": float(min(leaf_rms)),
        "max_leaf_rms": float(max(leaf_rms)),
        "zero_rms_leaf_count": sum(value == 0.0 for value in leaf_rms),
        "leaf_count": len(leaf_rms),
    }


def _tree_sha256(tree) -> str:
    """Return a stable host fingerprint for deterministic-run evidence."""
    digest = hashlib.sha256()
    for path, leaf in jax.tree_util.tree_flatten_with_path(tree)[0]:
        if jax.dtypes.issubdtype(leaf.dtype, jax.dtypes.prng_key):
            leaf = jax.random.key_data(leaf)
        array = np.asarray(jax.device_get(leaf))
        digest.update(str(path).encode("utf-8"))
        digest.update(array.dtype.str.encode("ascii"))
        digest.update(np.asarray(array.shape, dtype=np.int64).tobytes())
        digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def _session_sha256(session) -> str:
    """Fingerprint every checkpoint-bound session component."""
    digest = hashlib.sha256()
    for value in (
        _tree_sha256(session.learner_state),
        _tree_sha256(session.collector_state),
        _tree_sha256(session.pool),
    ):
        digest.update(value.encode("ascii"))
    metadata = {
        "config": session.config.to_dict(),
        "run_provenance": session.run_provenance.to_dict(),
        "curriculum_state": session.curriculum_state,
        "opponent_archive_metadata": session.opponent_archive_metadata,
        "environment_signature": R._environment_signature(session.env),
    }
    digest.update(
        json.dumps(metadata, sort_keys=True, separators=(",", ":")).encode(
            "utf-8"
        )
    )
    return digest.hexdigest()


def _training_update_metrics(
    before_state: L.LearnerState,
    after_state: L.LearnerState,
    chunk: R.RolloutChunk,
    config: L.PPOConfig,
    diagnostics: L.PPODiagnostics,
) -> dict[str, object]:
    """Measure one fresh rollout batch on both sides of its PPO update."""
    batch = _fixed_minibatch(config, chunk)
    before_objective = fixed_objective(before_state, batch, config)
    after_objective = fixed_objective(after_state, batch, config)
    before_metrics = fixed_batch_metrics(before_state, batch, config)
    after_metrics = fixed_batch_metrics(after_state, batch, config)
    log_prob_delta = np.asarray(
        jax.device_get(
            after_metrics.selected_action_log_probs
            - before_metrics.selected_action_log_probs
        )
    )
    advantages = np.asarray(jax.device_get(batch.advantages))
    returns = np.asarray(jax.device_get(batch.returns))
    rewards = np.asarray(jax.device_get(chunk.steps.rewards))
    resets = np.asarray(jax.device_get(chunk.steps.reset))
    completed_lengths = np.asarray(
        jax.device_get(chunk.steps.completed_lengths)
    )
    objective_delta = before_objective - after_objective
    value_before = float(jax.device_get(before_metrics.value_half_mse))
    value_after = float(jax.device_get(after_metrics.value_half_mse))
    policy_alignment = float(np.mean(log_prob_delta * advantages))
    diagnostic_values = _diagnostics_dict(diagnostics)
    finite = bool(
        np.isfinite(before_objective)
        and np.isfinite(after_objective)
        and np.isfinite(value_before)
        and np.isfinite(value_after)
        and np.isfinite(policy_alignment)
        and np.all(np.isfinite(returns))
        and np.all(np.isfinite(rewards))
        and all(np.isfinite(value) for value in diagnostic_values.values())
    )
    return {
        "objective_before": before_objective,
        "objective_after": after_objective,
        "objective_decrease": objective_delta,
        "objective_improved": objective_delta > 0.0,
        "value_half_mse_before": value_before,
        "value_half_mse_after": value_after,
        "value_half_mse_decrease": value_before - value_after,
        "value_improved": value_after < value_before,
        "mean_log_prob_delta_times_advantage": policy_alignment,
        "policy_direction_improved": policy_alignment > 0.0,
        "mean_gae_return": float(np.mean(returns)),
        "std_gae_return": float(np.std(returns)),
        "mean_rollout_reward": float(np.mean(rewards)),
        "sum_rollout_reward": float(np.sum(rewards)),
        "completed_episode_count": int(np.count_nonzero(resets)),
        "mean_completed_length": (
            float(np.mean(completed_lengths[resets]))
            if np.any(resets)
            else 0.0
        ),
        "all_finite": finite,
        "diagnostics": diagnostic_values,
    }


def training_smoke_passed(report: dict) -> bool:
    """Return whether a real-pool report satisfies the Stage 6 exit gate."""
    trends = report["updates"]
    return bool(
        report["all_finite"]
        and report["competition_dimensions_complete"]
        and report["competition_dimensions_exercised"]
        and report["checkpoint_resume_exact"]
        and report["deterministic_replay_exact"]
        and report["improved_from_initialization"]
        and report["outer_updates"] >= 2
        and report["optimizer_steps"] > report["outer_updates"]
        and len(trends) == report["outer_updates"]
        and all(update["objective_improved"] for update in trends)
        and all(update["value_improved"] for update in trends)
        and all(update["policy_direction_improved"] for update in trends)
    )


def run_training_smoke(
    *,
    updates: int = TRAINING_UPDATES,
    num_envs: int = TRAINING_NUM_ENVS,
    rollout_length: int = TRAINING_ROLLOUT_LENGTH,
    learning_rate: float = 1.0e-5,
) -> dict:
    """Run deterministic, repeated driver updates on the competition pool."""
    if type(num_envs) is not int or not 0 < num_envs <= COMPETITION_POOL_SIZE:
        raise ValueError(
            f"num_envs must be in 1..{COMPETITION_POOL_SIZE}, got {num_envs!r}"
        )
    config = training_smoke_config(
        updates=updates,
        rollout_length=rollout_length,
        learning_rate=learning_rate,
    )
    T6.load_training_stack()
    session = T6.initialize_session(
        seed=SEED,
        batch_size=num_envs,
        pool_size=COMPETITION_POOL_SIZE,
        config=config,
    )
    dimensions = sorted(
        tuple(int(value) for value in row)
        for row in np.asarray(jax.device_get(session.pool.grid_dims))
    )
    lane_dimensions = sorted(
        tuple(int(value) for value in row)
        for row in np.asarray(
            jax.device_get(session.collector_state.game_state.grid_dims)
        )
    )
    expected_dimensions = sorted(R.COMPETITION_DIMENSIONS)
    executables = T6.build_executables(session)
    initial_learner_state = session.learner_state
    reference_chunk = None
    replay_session = session
    trace = []
    checkpoint_resume_exact = False
    deterministic_replay_exact = True
    checkpoint_bytes = 0
    with tempfile.TemporaryDirectory(prefix="stage6-training-smoke-") as tmp:
        checkpoint_path = Path(tmp) / "resume.checkpoint"
        for update_index in range(updates):
            before_state = session.learner_state
            result = T6.run_update(session, executables)
            replay_result = T6.run_update(replay_session, executables)
            metrics = _training_update_metrics(
                before_state,
                result.session.learner_state,
                result.chunk,
                config,
                result.diagnostics,
            )
            metrics["update"] = update_index + 1
            trace.append(metrics)
            session = result.session
            replay_session = replay_result.session
            if update_index == 0:
                reference_chunk = result.chunk
                before_resume = _session_sha256(session)
                T6.checkpoint_session(checkpoint_path, session)
                checkpoint_bytes = checkpoint_path.stat().st_size
                session = T6.load_session(checkpoint_path)
                checkpoint_resume_exact = (
                    _session_sha256(session) == before_resume
                )
            deterministic_replay_exact = bool(
                deterministic_replay_exact
                and _tree_sha256(result.chunk)
                == _tree_sha256(replay_result.chunk)
                and _tree_sha256(result.diagnostics)
                == _tree_sha256(replay_result.diagnostics)
                and _session_sha256(session)
                == _session_sha256(replay_session)
            )

    learner_state = session.learner_state
    if reference_chunk is None:
        raise AssertionError("training smoke did not retain its first rollout")
    reference_batch = _fixed_minibatch(config, reference_chunk)
    initial_reference_objective = fixed_objective(
        initial_learner_state, reference_batch, config
    )
    final_reference_objective = fixed_objective(
        learner_state, reference_batch, config
    )
    reference_objective_decrease = initial_reference_objective - final_reference_objective
    report = {
        "backend": jax.default_backend(),
        "compute_dtype": config.compute_dtype,
        "seed": SEED,
        "pool_size": COMPETITION_POOL_SIZE,
        "num_envs": num_envs,
        "pool_dimensions": [list(value) for value in dimensions],
        "lane_dimensions": [list(value) for value in lane_dimensions],
        "competition_dimensions_complete": dimensions == expected_dimensions,
        "competition_dimensions_exercised": (
            lane_dimensions == expected_dimensions
        ),
        "rollout_length": rollout_length,
        "rollout_shape": [rollout_length, num_envs, R.NUM_PLAYERS],
        "outer_updates": int(jax.device_get(learner_state.update_step)),
        "optimizer_steps": int(
            jax.device_get(learner_state.optimizer_state.step)
        ),
        "environment_steps": L.environment_steps_to_int(
            learner_state.environment_steps
        ),
        "checkpoint_after_update": 1,
        "checkpoint_bytes": checkpoint_bytes,
        "checkpoint_resume_exact": checkpoint_resume_exact,
        "deterministic_replay_exact": deterministic_replay_exact,
        "reference_batch_update": 1,
        "initial_reference_objective": initial_reference_objective,
        "final_reference_objective": final_reference_objective,
        "reference_objective_decrease": reference_objective_decrease,
        "improved_from_initialization": reference_objective_decrease > 0.0,
        "all_finite": bool(
            all(item["all_finite"] for item in trace)
            and np.isfinite(initial_reference_objective)
            and np.isfinite(final_reference_objective)
        ),
        "updates": trace,
        "learner_state_sha256": _tree_sha256(learner_state),
        "collector_state_sha256": _tree_sha256(session.collector_state),
    }
    report["passed"] = training_smoke_passed(report)
    return report


def run_smoke(*, learning_rate: float = 1.0e-6) -> dict:
    """Run one PPO update and return directly checkable numeric evidence."""
    context = make_smoke_context(learning_rate=learning_rate)
    initial = fixed_objective(
        context.learner_state,
        context.fixed_batch,
        context.config,
    )
    initial_metrics = fixed_batch_metrics(
        context.learner_state,
        context.fixed_batch,
        context.config,
    )
    update = L.make_ppo_update(context.config)
    final_state, diagnostics = update(context.learner_state, context.chunk)
    jax.block_until_ready((final_state, diagnostics))
    final = fixed_objective(final_state, context.fixed_batch, context.config)
    final_metrics = fixed_batch_metrics(
        final_state,
        context.fixed_batch,
        context.config,
    )
    log_prob_delta = np.asarray(
        jax.device_get(
            final_metrics.selected_action_log_probs
            - initial_metrics.selected_action_log_probs
        )
    )
    advantages = np.asarray(jax.device_get(context.fixed_batch.advantages))
    positive_delta = float(np.mean(log_prob_delta[advantages > 0.0]))
    negative_delta = float(np.mean(log_prob_delta[advantages < 0.0]))
    aligned_delta = float(np.mean(log_prob_delta * advantages))
    initial_value_half_mse = float(
        jax.device_get(initial_metrics.value_half_mse)
    )
    final_value_half_mse = float(
        jax.device_get(final_metrics.value_half_mse)
    )
    policy_direction_improved = positive_delta > 0.0 and negative_delta < 0.0
    critic_half_mse_improved = final_value_half_mse < initial_value_half_mse
    actor_gradient_proxy = gradient_proxy_summary(
        final_state.optimizer_state.actor_m
    )
    critic_gradient_proxy = gradient_proxy_summary(
        final_state.optimizer_state.critic_m
    )
    diagnostic_values = _diagnostics_dict(diagnostics)
    finite = bool(
        np.isfinite(initial)
        and np.isfinite(final)
        and np.isfinite(positive_delta)
        and np.isfinite(negative_delta)
        and np.isfinite(aligned_delta)
        and np.isfinite(initial_value_half_mse)
        and np.isfinite(final_value_half_mse)
        and actor_gradient_proxy["finite"]
        and critic_gradient_proxy["finite"]
        and all(np.isfinite(value) for value in diagnostic_values.values())
    )
    return {
        "backend": jax.default_backend(),
        "compute_dtype": context.config.compute_dtype,
        "rollout_shape": list(context.chunk.steps.rewards.shape),
        "initial_fixed_objective": initial,
        "final_fixed_objective": final,
        "objective_improved": final < initial,
        "positive_advantage_log_prob_delta": positive_delta,
        "negative_advantage_log_prob_delta": negative_delta,
        "mean_log_prob_delta_times_advantage": aligned_delta,
        "policy_direction_improved": policy_direction_improved,
        "initial_value_half_mse": initial_value_half_mse,
        "final_value_half_mse": final_value_half_mse,
        "critic_half_mse_improved": critic_half_mse_improved,
        "actor_gradient_proxy": actor_gradient_proxy,
        "critic_gradient_proxy": critic_gradient_proxy,
        "all_finite": finite,
        "diagnostics": diagnostic_values,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("training", "gradient-direction"),
        default="training",
    )
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--updates", type=int, default=TRAINING_UPDATES)
    parser.add_argument("--num-envs", type=int, default=TRAINING_NUM_ENVS)
    parser.add_argument(
        "--rollout-length", type=int, default=TRAINING_ROLLOUT_LENGTH
    )
    args = parser.parse_args()
    if args.mode == "training":
        report = run_training_smoke(
            updates=args.updates,
            num_envs=args.num_envs,
            rollout_length=args.rollout_length,
            learning_rate=(
                1.0e-5 if args.learning_rate is None else args.learning_rate
            ),
        )
        passed = report["passed"]
    else:
        report = run_smoke(
            learning_rate=(
                1.0e-6 if args.learning_rate is None else args.learning_rate
            )
        )
        passed = (
            report["all_finite"]
            and report["objective_improved"]
            and report["policy_direction_improved"]
            and report["critic_half_mse_improved"]
        )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
