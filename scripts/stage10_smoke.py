#!/usr/bin/env python3
"""Fast deterministic CPU smoke for Stage 10 population contracts."""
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
from training import hard_state_reservoir as HS  # noqa: E402
from training import learner as L  # noqa: E402
from training import opponent_population as OP  # noqa: E402
from training import promotion as PR  # noqa: E402


def _entry(index: int) -> OP.OpponentArchiveEntry:
    checkpoint_id = f"champion-{index:02d}"
    return OP.OpponentArchiveEntry(
        checkpoint_id=checkpoint_id,
        role=OP.ROLE_CHAMPION,
        path=f"{checkpoint_id}.checkpoint",
        checkpoint_sha256=f"{index + 1:064x}",
        actor_sha256=f"{index + 1001:064x}",
        update_step=index,
        environment_steps=index * 1_000,
        protected=index == 0,
        abi=OP.current_actor_abi(),
    )


def _population_smoke():
    manifest = OP.OpponentArchiveManifest(
        entries=tuple(_entry(index) for index in range(8))
    )
    plan = OP.plan_opponent_groups(
        1024,
        manifest,
        ("expander", "harvester", "hunter"),
        matchup_stats=(
            OP.MatchupStats("champion-00", wins=1, losses=1, draws=2),
        ),
    )
    counts = plan.category_counts
    seat_counts = plan.learner_seat_counts
    passed = (
        counts == {"latest": 666, "historical": 256, "scripted": 102}
        and abs(seat_counts[0] - seat_counts[1]) <= 1
        and plan.trainable_mask.shape == (1024, 2)
        and len(plan.sha256) == 64
        and OP.promotion_ready(manifest)
    )
    return manifest, {
        "category_lane_counts": counts,
        "group_count": len(plan.groups),
        "learner_seat_counts": list(seat_counts),
        "passed": bool(passed),
        "plan_sha256": plan.sha256,
    }


def _hard_state_smoke():
    grid = jnp.zeros((4, 4), dtype=jnp.int32)
    grid = grid.at[0, 0].set(1).at[3, 3].set(2)
    initial = game.create_initial_state(grid)
    pool = jax.tree.map(
        lambda value: jnp.repeat(value[None], 4, axis=0), initial
    )
    env = GeneralsEnv(
        grid_dims=(4, 4),
        pool_size=4,
        truncation=20,
        build_castles=True,
        deathtouch_turn=10,
    )
    state = R.initialize_from_pool(
        pool,
        jrandom.PRNGKey(10),
        num_envs=4,
        symmetries=jnp.arange(4, dtype=jnp.int32),
    )
    hard = HS.HardSeedReservoir(snapshot=None, eligible_seen=0)
    failure = HS.FailureContinuationReservoir(snapshot=None, eligible_seen=0)
    mixed, ids, seats, hard, failure, metrics = HS.mix_into_state(
        hard,
        failure,
        state,
        pool,
        env,
        HS.HardStateConfig(hard_seed_capacity=4, failure_capacity=4),
        opponent_ids=("latest", "champion-00", "champion-00", "expander"),
        learner_seats=(-1, 0, 1, 0),
        seed=10,
        update_step=0,
        protected_lanes=np.asarray([True, False, False, True]),
    )
    exact = all(
        np.array_equal(np.asarray(left), np.asarray(right))
        for left, right in zip(
            jax.tree.leaves(state), jax.tree.leaves(mixed), strict=True
        )
    )
    passed = (
        exact
        and ids == ("latest", "champion-00", "champion-00", "expander")
        and seats.tolist() == [-1, 0, 1, 0]
        and hard.size == failure.size == 0
        and metrics["total_injected_lanes"] == 0
        and metrics["protected_lanes"] == 2
    )
    return {
        "assignments_rebound_exactly": ids
        == ("latest", "champion-00", "champion-00", "expander"),
        "protected_lanes": metrics["protected_lanes"],
        "state_bit_exact": bool(exact),
        "passed": bool(passed),
    }


def _masked_learner_smoke():
    normalized = L.normalize_advantages(
        jnp.asarray([999.0, -1.0, 1.0], dtype=jnp.float32),
        mask=jnp.asarray([False, True, True]),
    )
    values = np.asarray(normalized.values)
    passed = (
        L.POPULATION_PPO_OBJECTIVE_VERSION == 1
        and float(normalized.mean) == 0.0
        and float(normalized.std) == 1.0
        and np.array_equal(values, np.asarray([0.0, -1.0, 1.0]))
    )
    return {
        "masked_values": values.tolist(),
        "mean": float(normalized.mean),
        "passed": bool(passed),
        "std": float(normalized.std),
    }


def _promotion_smoke(manifest: OP.OpponentArchiveManifest):
    seed_manifest = PR.PromotionSeedManifest(
        name="stage10-smoke-heldout",
        seeds=(7001, 7002),
        dimensions=((18, 18),),
    )
    archive_ids = tuple(entry.checkpoint_id for entry in manifest.entries)
    config = PR.PromotionConfig.from_categories(
        latest=("latest",),
        archive=archive_ids,
        scripts=("expander",),
        protected=("champion-00", "expander"),
        min_independent_boards=2,
    )
    results = []
    for opponent in config.opponents:
        for seed in seed_manifest.seeds:
            for seat in (0, 1):
                latest = opponent.category == PR.CATEGORY_LATEST
                results.append(
                    PR.MatchupResult(
                        candidate_id="candidate",
                        opponent_id=opponent.opponent_id,
                        opponent_category=opponent.category,
                        seed=seed,
                        dimension=(18, 18),
                        candidate_seat=seat,
                        candidate_score=1.0 if latest else 0.0,
                        incumbent_score=None if latest else 0.0,
                        turns=100,
                    )
                )
    seed_evidence = {"training": (1,), "hard_mining": (2,)}
    full = PR.build_promotion_report(
        "candidate",
        seed_manifest,
        results,
        config,
        other_seed_sets=seed_evidence,
    )
    quick = PR.build_promotion_report(
        "candidate",
        seed_manifest,
        results,
        config,
        profile=PR.PROFILE_QUICK,
        other_seed_sets=seed_evidence,
    )
    PR.validate_promotion_report(full)
    passed = (
        full["gates"]["passed"]
        and full["coverage"]["both_seats_complete"]
        and not quick["gates"]["passed"]
    )
    return {
        "full_contract_passed": full["gates"]["passed"],
        "games": full["matrix"]["overall"]["games"],
        "quick_can_promote": quick["gates"]["passed"],
        "report_sha256": PR.promotion_report_sha256(full),
        "passed": bool(passed),
    }


def run_smoke() -> dict[str, object]:
    cpu = jax.devices("cpu")[0]
    with jax.default_device(cpu):
        manifest, population = _population_smoke()
        hard_state = _hard_state_smoke()
        learner = _masked_learner_smoke()
        promotion = _promotion_smoke(manifest)
    return {
        "kind": "synthetic_contract_smoke",
        "population": population,
        "hard_state": hard_state,
        "learner": learner,
        "promotion": promotion,
        "passed": all(
            section["passed"]
            for section in (population, hard_state, learner, promotion)
        ),
    }


def main() -> int:
    result = run_smoke()
    print(json.dumps(result, allow_nan=False, sort_keys=True, separators=(",", ":")))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
