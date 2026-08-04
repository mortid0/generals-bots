#!/usr/bin/env python3
"""Deterministic CPU smoke for Stage 8 reservoir mixing and build metrics."""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import jax.random as jrandom  # noqa: E402
import numpy as np  # noqa: E402

from generals.core import game  # noqa: E402
from generals.core.env import GeneralsEnv  # noqa: E402
from training import build_metrics as BM  # noqa: E402
from training import build_reservoir as BR  # noqa: E402
from training import collector as R  # noqa: E402
from training import collector_persistence as CP  # noqa: E402
from training import critic as C  # noqa: E402
from training import features as F  # noqa: E402
from training import policy as P  # noqa: E402


PASS = P.encode_action(
    P.TYPE_PASS, 0, F.ACTOR_BOARD_SIZE, F.ACTOR_BOARD_SIZE
)


def _zero_critic(_params, _inputs):
    zero = jnp.float32(0.0)
    return C.CriticOutputs(full_value=zero, opening_value=zero)


def _funnel_policy(_params, inputs, _key):
    own_general = inputs.planes[F.CHANNELS.index("own_general")] > 0.5
    feed_mask = inputs.move_mask8[: P.NUM_DIRECTIONS] & own_general[None]
    feed = P.encode_action(
        P.TYPE_MOVE,
        jnp.argmax(feed_mask.reshape(-1)),
        F.ACTOR_BOARD_SIZE,
        F.ACTOR_BOARD_SIZE,
    )
    action = jnp.where(
        ~jnp.any(inputs.build_mask) & jnp.any(feed_mask), feed, PASS
    )
    return action, jnp.float32(0.0)


def _builder_policy(_params, inputs, _key):
    build = P.encode_action(
        P.TYPE_BUILD,
        jnp.argmax(inputs.build_mask.reshape(-1)),
        F.ACTOR_BOARD_SIZE,
        F.ACTOR_BOARD_SIZE,
    )
    return jnp.where(jnp.any(inputs.build_mask), build, PASS), jnp.float32(0.0)


def _tree_equal(left, right) -> bool:
    return all(
        np.array_equal(np.asarray(a), np.asarray(b))
        for a, b in zip(jax.tree.leaves(left), jax.tree.leaves(right))
    )


def main() -> int:
    grid = jnp.zeros((4, 4), dtype=jnp.int32)
    grid = grid.at[0, 0].set(1).at[3, 3].set(2)
    initial = game.create_initial_state(grid)
    pool = jax.tree.map(
        lambda value: jnp.stack((value, value, value, value)), initial
    )
    pool = pool._replace(pool_idx=jnp.arange(4, dtype=jnp.int32))
    env = GeneralsEnv(
        grid_dims=(4, 4),
        pool_size=4,
        truncation=1_200,
        build_castles=True,
        deathtouch_turn=None,
    )
    config = BR.BuildOpportunityConfig(
        capacity=4,
        target_lane_fraction=0.25,
        seed_min_size=4,
        seed_max_steps=120,
    )
    runtime = None
    seed_state = R.initialize_from_pool(
        pool, jrandom.PRNGKey(1), num_envs=4
    )
    seed_step = R.make_rollout_chunk(
        env,
        1,
        policy_apply=_funnel_policy,
        critic_apply=_zero_critic,
    )
    for _ in range(config.seed_max_steps):
        if int(jnp.sum(BR.eligibility_by_lane(seed_state, env))) == 4:
            break
        chunk = seed_step(None, None, seed_state, pool, runtime)
        jax.block_until_ready(chunk)
        seed_state = chunk.final_state
    reservoir = BR.update_from_state(
        BR.BuildReservoir(None, 0),
        seed_state,
        pool,
        env,
        config,
        seed=7,
        update_step=0,
    )

    carrier = R.initialize_from_pool(
        pool, jrandom.PRNGKey(2), num_envs=4
    )
    mixed, reservoir, mixture = BR.mix_into_state(
        reservoir,
        carrier,
        pool,
        env,
        config,
        seed=7,
        update_step=0,
    )
    build_step = R.make_rollout_chunk(
        env,
        1,
        policy_apply=_builder_policy,
        critic_apply=_zero_critic,
    )
    built = build_step(None, None, mixed, pool, runtime)
    jax.block_until_ready(built)
    metrics = BM.summarize_build_rollout(
        built, mixture_metrics=mixture
    )

    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "reservoir.snapshot"
        CP.save_snapshot(path, reservoir.snapshot)
        restored = R.resume(CP.load_snapshot(path), pool, env)
    persisted_exactly = _tree_equal(restored, reservoir.snapshot.state)

    result = {
        "reservoir_size": reservoir.size,
        "injected_lanes": mixture["injected_lanes"],
        "post_mix_eligible_fraction": mixture[
            "post_mix_eligible_fraction"
        ],
        "executed_builds": metrics["executed_builds"],
        "persisted_exactly": persisted_exactly,
        "tracker_overflowed": metrics["tracker_overflowed"],
    }
    result["passed"] = (
        result["reservoir_size"] == 4
        and result["injected_lanes"] == 1
        and result["post_mix_eligible_fraction"] >= 0.25
        and result["executed_builds"] >= 1
        and result["persisted_exactly"]
        and not result["tracker_overflowed"]
    )
    print(json.dumps(result, sort_keys=True))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
