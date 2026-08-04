from types import SimpleNamespace

import jax.numpy as jnp

from training import build_metrics as BM
from training import build_tracking as BT


def _chunk_with_one_build():
    base = (2, 1, 2)
    slots = base + (BT.MAX_TRACKED_BUILDS,)
    eligible = jnp.zeros(base, dtype=bool).at[0, 0, :].set(True)
    legal = jnp.zeros(base, dtype=jnp.int32).at[0, 0, 0].set(2)
    legal = legal.at[0, 0, 1].set(1)
    selected = jnp.zeros(base, dtype=bool).at[0, 0, 0].set(True)
    executed = selected

    finalized = jnp.zeros(slots, dtype=bool).at[1, 0, 0, 0].set(True)
    captured = jnp.zeros(slots, dtype=bool).at[1, 0, 0, 0].set(True)

    def immediate(value):
        return jnp.zeros(base, dtype=jnp.int32).at[0, 0, 0].set(value)

    def lifecycle(value):
        return jnp.zeros(slots, dtype=jnp.int32).at[1, 0, 0, 0].set(value)

    builds = BT.BuildStep(
        eligible=eligible,
        legal_site_count=legal,
        selected=selected,
        executed=executed,
        cost=immediate(47),
        post_build_army=immediate(5),
        distance_to_general=immediate(1),
        frontier_neighbors=immediate(2),
        finalized=finalized,
        finalized_captured=captured,
        finalized_start_turn=lifecycle(50),
        finalized_survival_turns=lifecycle(10),
        finalized_cost=lifecycle(47),
        finalized_post_build_army=lifecycle(5),
        finalized_distance_to_general=lifecycle(1),
        finalized_frontier_neighbors=lifecycle(2),
        finalized_production=lifecycle(5),
        finalized_outcome=lifecycle(1),
        tracker_overflow=jnp.zeros(base, dtype=jnp.int32),
    )
    return SimpleNamespace(steps=SimpleNamespace(builds=builds))


def test_build_summary_reports_decisions_lifecycle_and_conditioning():
    diagnostics = SimpleNamespace(
        eligible_build_probability=jnp.float32(0.25),
        type_entropy=jnp.float32(0.7),
        eligible_build_site_entropy=jnp.float32(1.2),
    )
    mixture = {
        "natural_eligible_fraction": 0.0,
        "post_mix_eligible_fraction": 0.5,
        "injected_lanes": 1,
    }

    result = BM.summarize_build_rollout(
        _chunk_with_one_build(), diagnostics, mixture
    )

    assert result["decision_states"] == 4
    assert result["eligible_states"] == 2
    assert result["eligible_state_frequency"] == 0.5
    assert result["mean_legal_sites_when_eligible"] == 1.5
    assert result["selected_builds"] == 1
    assert result["executed_builds"] == 1
    assert result["cost"]["mean"] == 47.0
    assert result["post_build_army"]["mean"] == 5.0
    assert result["lifecycle"]["capture_rate"] == 1.0
    assert result["lifecycle"]["survival_turns"]["mean"] == 10.0
    assert result["lifecycle"]["production"]["sum"] == 5
    assert result["lifecycle"]["outcome"]["mean_score"] == 1.0
    assert result["conditioned"]["timing"]["0-99"][
        "finalized_builds"
    ] == 1
    assert result["conditioned"]["distance_to_general"]["1-2"][
        "finalized_builds"
    ] == 1
    assert result["mixture"] == mixture


def test_type_and_site_entropy_are_independent_metrics():
    chunk = _chunk_with_one_build()
    first = BM.summarize_build_rollout(
        chunk,
        SimpleNamespace(
            eligible_build_probability=0.2,
            type_entropy=0.1,
            eligible_build_site_entropy=1.5,
        ),
    )["learner"]
    second = BM.summarize_build_rollout(
        chunk,
        SimpleNamespace(
            eligible_build_probability=0.2,
            type_entropy=0.9,
            eligible_build_site_entropy=1.5,
        ),
    )["learner"]

    assert first["type_entropy"] != second["type_entropy"]
    assert first["build_site_entropy"] == second["build_site_entropy"]


def test_empty_build_reductions_are_finite_zeroes():
    base = (1, 1, 2)
    slots = base + (BT.MAX_TRACKED_BUILDS,)
    builds = BT.BuildStep(
        eligible=jnp.zeros(base, dtype=bool),
        legal_site_count=jnp.zeros(base, dtype=jnp.int32),
        selected=jnp.zeros(base, dtype=bool),
        executed=jnp.zeros(base, dtype=bool),
        cost=jnp.zeros(base, dtype=jnp.int32),
        post_build_army=jnp.zeros(base, dtype=jnp.int32),
        distance_to_general=jnp.zeros(base, dtype=jnp.int32),
        frontier_neighbors=jnp.zeros(base, dtype=jnp.int32),
        finalized=jnp.zeros(slots, dtype=bool),
        finalized_captured=jnp.zeros(slots, dtype=bool),
        finalized_start_turn=jnp.zeros(slots, dtype=jnp.int32),
        finalized_survival_turns=jnp.zeros(slots, dtype=jnp.int32),
        finalized_cost=jnp.zeros(slots, dtype=jnp.int32),
        finalized_post_build_army=jnp.zeros(slots, dtype=jnp.int32),
        finalized_distance_to_general=jnp.zeros(slots, dtype=jnp.int32),
        finalized_frontier_neighbors=jnp.zeros(slots, dtype=jnp.int32),
        finalized_production=jnp.zeros(slots, dtype=jnp.int32),
        finalized_outcome=jnp.zeros(slots, dtype=jnp.int32),
        tracker_overflow=jnp.zeros(base, dtype=jnp.int32),
    )
    result = BM.summarize_build_rollout(
        SimpleNamespace(steps=SimpleNamespace(builds=builds))
    )

    assert result["eligible_state_frequency"] == 0.0
    assert result["execution_rate_when_selected"] == 0.0
    assert result["cost"]["mean"] == 0.0
    assert result["lifecycle"]["capture_rate"] == 0.0
    assert result["lifecycle"]["outcome"]["mean_score"] == 0.0
