#!/usr/bin/env python3
"""Deterministic CPU smoke for the Stage 7 cutoff and dual-head path."""
from __future__ import annotations

import json
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import jax.random as jrandom  # noqa: E402
import numpy as np  # noqa: E402

from generals.core import game  # noqa: E402
from generals.core.env import GeneralsEnv  # noqa: E402
from training import collector as R  # noqa: E402
from training import critic as C  # noqa: E402
from training import curriculum as CU  # noqa: E402
from training import learner as L  # noqa: E402
from training import network as N  # noqa: E402


def _tree_equal(left, right) -> bool:
    return all(
        np.array_equal(np.asarray(a), np.asarray(b))
        for a, b in zip(jax.tree.leaves(left), jax.tree.leaves(right))
    )


def main() -> int:
    grid = jnp.zeros((4, 4), dtype=jnp.int32)
    grid = grid.at[0, 0].set(1).at[3, 3].set(2)
    initial = game.create_initial_state(grid)
    pool = jax.tree.map(lambda value: jnp.stack((value, value)), initial)
    env = GeneralsEnv(grid_dims=(4, 4), pool_size=2, truncation=1200)
    curriculum = CU.OpeningCurriculumConfig(
        opening_horizon_min=80,
        opening_horizon_max=80,
        opening_heavy_environment_steps=0,
        transition_environment_steps=1,
        opening_probability_initial=1.0,
        opening_probability_final=1.0,
    )
    runtime = CU.CurriculumRuntime(
        opening_probability=jnp.float32(1.0),
        pbrs_scale=jnp.float32(1.0),
        gamma=jnp.float32(0.999),
    )
    config = L.PPOConfig(
        rollout_length=1,
        num_epochs=1,
        num_minibatches=1,
        compute_dtype="float32",
        warmup_gradient_steps=0,
        decay_gradient_steps=1,
    )
    collector_state = R.initialize_from_pool(
        pool,
        jrandom.PRNGKey(1),
        num_envs=2,
        curriculum_config=curriculum,
        runtime=runtime,
        full_horizon=env.truncation,
    )._replace(episode_horizon=jnp.ones((2,), dtype=jnp.int32))
    learner_state = L.init_learner_state(
        N.init_actor(jrandom.PRNGKey(2)),
        C.init_critic(jrandom.PRNGKey(3)),
        jrandom.PRNGKey(4),
    )
    collect = R.make_rollout_chunk(
        env,
        config.rollout_length,
        policy_apply=L.make_policy_apply(config),
        critic_apply=L.make_critic_apply(config),
        curriculum_config=curriculum,
    )
    chunk = collect(
        learner_state.actor_params,
        learner_state.critic_params,
        collector_state,
        pool,
        runtime,
    )
    updated, diagnostics = L.make_ppo_update(config)(learner_state, chunk)
    jax.block_until_ready((chunk, updated, diagnostics))

    zero_sum = bool(
        jnp.allclose(chunk.steps.rewards.sum(axis=-1), 0.0, atol=1.0e-7)
    )
    opening_cutoffs = bool(
        jnp.all(chunk.steps.opening_episode)
        and jnp.all(chunk.steps.truncated)
        and jnp.all(
            chunk.steps.bootstrap_values.opening_value == 0.0
        )
    )
    full_head_unchanged = _tree_equal(
        learner_state.critic_params["heads"]["full"],
        updated.critic_params["heads"]["full"],
    )
    result = {
        "zero_sum_rewards": zero_sum,
        "opening_cutoffs": opening_cutoffs,
        "full_head_unchanged": full_head_unchanged,
        "opening_sample_frequency": float(
            diagnostics.opening_sample_frequency
        ),
        "finite_diagnostics": all(
            bool(jnp.all(jnp.isfinite(value))) for value in diagnostics
        ),
    }
    result["passed"] = all(
        (
            result["zero_sum_rewards"],
            result["opening_cutoffs"],
            result["full_head_unchanged"],
            result["opening_sample_frequency"] == 1.0,
            result["finite_diagnostics"],
        )
    )
    print(json.dumps(result, sort_keys=True))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
