"""Production-v1 mixture and bounded scheduling contract tests."""

from __future__ import annotations

import numpy as np
import pytest

from training.lg45 import corpus_rollout as CR
from training.lg45 import corpus_v2_production_sampler as P
from training.lg45 import corpus_v2_strata as G


def test_production_mix_is_natural_majority_and_keeps_every_rare_stratum():
    manifest = P.production_manifest()
    assert sum(item.basis_points for item in P.TURN_QUOTAS) == 10_000
    assert manifest["natural_total_basis_points"] == 7_000
    assert manifest["final_natural_calibration_basis_points"] == 1_000
    assert {item.stratum for item in P.TURN_QUOTAS} == {
        item.name for item in G.strata_for_split("train")
    }
    rare = [item for item in P.TURN_QUOTAS if item.stratum != "natural_train"]
    assert min(item.basis_points for item in rare) >= 60
    assert manifest["go_for_bulk_generation"] is False


def test_build_weighting_projects_past_the_frozen_plan_gate():
    projection = P.projected_builds(P.FULL_ACTOR_TURNS)
    assert projection >= 10_000
    assert P.projected_builds(P.FIRST_TRANCHE_ACTOR_TURNS) >= 1_000
    measured_turns = sum(item[0] for item in P.MEASURED_GROUPS.values())
    measured_builds = sum(item[1] for item in P.MEASURED_GROUPS.values())
    assert measured_turns == 106_956
    assert measured_builds == 32
    assert sum(P.MEASURED_BUILD_ELIGIBLE.values()) == 54_603
    assert int(P.projected_build_eligible(P.FULL_ACTOR_TURNS)) == 34_028_872


def test_520_lane_mixed_rehearsal_is_natural_majority_with_rare_floors():
    schedule = P.scripted_rehearsal_schedule(
        lanes=520, phase="mixed", route_ids=CR.SCRIPT_ROUTES
    )
    assert len(schedule["routes"]) == 520
    assert sum(schedule["pair_counts"].values()) == 260
    assert set(schedule["pair_counts"]) == {
        item.name for item in G.strata_for_split("train")
    }
    assert min(schedule["pair_counts"].values()) >= 1
    projected = {
        name: count * P.MEASURED_GROUPS[name][0]
        for name, count in schedule["pair_counts"].items()
    }
    assert projected["natural_train"] / sum(projected.values()) > 0.60
    members = np.asarray(schedule["matched_members"])
    assert np.array_equal(members[0::2], np.zeros(260, dtype=np.uint8))
    assert np.array_equal(members[1::2], np.ones(260, dtype=np.uint8))


def test_multi_round_board_blocks_are_unique_and_pair_preserving():
    lanes = 520
    target = (0, 1, 2, 3)
    assert P.minimum_pool_size(
        lanes=lanes, target_episode_sequences=target
    ) == 1_040
    slots = P.initial_pool_slots(
        lanes=lanes, target_episode_sequences=target
    )
    assert np.array_equal(slots[0::2], slots[1::2])
    assert slots[0] == 0
    assert slots[2] == 4
    groups = P.board_group_schedule(
        lanes=lanes, target_episode_sequences=target, pool_size=1_040
    )
    assert len(groups) == 1_040
    assert len({item["board_slot"] for item in groups}) == len(groups)
    assert len({item["group_id"] for item in groups}) == len(groups)
    with pytest.raises(ValueError, match="at least 1040"):
        P.board_group_schedule(
            lanes=lanes, target_episode_sequences=target, pool_size=1_024
        )


def test_exact_5m_and_50m_roots_are_resumable_and_within_rehearsed_cap():
    first = P.production_roots(P.FIRST_TRANCHE_ACTOR_TURNS)
    assert [item["lanes"] for item in first] == [502, 82, 210]
    assert first[0]["target_episode_sequences"] == [0, 1, 2, 3]
    assert [item["pool_size"] for item in first] == [1_008, 96, 224]
    assert first[-1]["final_natural_calibration"] is True
    assert sum(item["complete_groups"] for item in first) == 1_150
    assert sum(item["complete_episodes"] for item in first) == 2_300
    assert sum(item["actor_turns_projected_from_routes_v4"] for item in first) == 5_049_430
    assert sum(item["raw_actor_turns_ceiling"] for item in first) == 5_520_000
    assert [item["source_chunks"] for item in first] == [120, 30, 30]

    full = P.production_roots(P.FULL_ACTOR_TURNS)
    assert len(full) == 5
    assert max(item["lanes"] for item in full) <= 520
    assert sum(item["complete_groups"] for item in full) == 11_398
    assert sum(item["complete_episodes"] for item in full) == 22_796
    assert sum(item["actor_turns_projected_from_routes_v4"] for item in full) == 50_073_014
    assert sum(item["raw_actor_turns_ceiling"] for item in full) == 54_710_400
    assert [item["phase"] for item in full[-2:]] == [
        "natural-calibration",
        "natural-calibration",
    ]
    for index, item in enumerate(full):
        assert item["board_exclusion_predecessors"] == [
            prior["root_id"] for prior in full[:index]
        ]


def test_no_frozen_policy_is_silently_declared_runnable():
    assert {item["id"] for item in P.FROZEN_POLICIES} == {
        "a9",
        "lg45-parent",
        "run3",
        "run42",
    }
    assert all(item["rollout_adapter"] is None for item in P.FROZEN_POLICIES)
    assert sum(item[3] for item in P.NATURAL_MATCHUPS) == 7_000
    assert sum(P.RETAINED_TRAIN_DEMONSTRATOR_ACTIONS.values()) == 643_668


def test_natural_matchup_targets_are_exact_at_both_scales():
    first = P.natural_matchup_group_targets(P.FIRST_TRANCHE_ACTOR_TURNS)
    assert first["mixed"] == {
        "a9-vs-run3": 146,
        "run3-vs-run42": 104,
        "a9-vs-run42": 83,
        "lg45-parent-vs-run3": 83,
        "lg45-parent-vs-a9": 83,
        "lg45-parent-vs-lg45-parent": 63,
        "script-expander-vs-script-random": 63,
    }
    assert sum(first["mixed"].values()) == 625
    assert sum(first["natural-calibration"].values()) == 105
    full = P.natural_matchup_group_targets(P.FULL_ACTOR_TURNS)
    assert sum(full["mixed"].values()) == 6_250
    assert sum(full["natural-calibration"].values()) == 1_042
