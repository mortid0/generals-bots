"""Frozen production-v1 group orchestration and exact CPU smoke tests."""

from __future__ import annotations

import copy
import os
from collections import Counter
from pathlib import Path

import pytest

from competition.fixed_boards import generate_fixed_board
from competition.subprocess_evaluation import action_is_legal
from generals.core import game
from training import wire as W
from training.lg45 import corpus_format as CF
from training.lg45 import corpus_v2_production_sampler as P
from training.lg45 import frozen_policy_adapters as A
from training.lg45 import production_rollout_orchestrator as O


REPOSITORY = Path(__file__).resolve().parents[1]
RUN_INTEGRATION = os.environ.get("LG45_PRODUCTION_ORCHESTRATOR_INTEGRATION") == "1"
INTEGRATION = pytest.mark.skipif(
    not RUN_INTEGRATION,
    reason=(
        "set LG45_PRODUCTION_ORCHESTRATOR_INTEGRATION=1 for exact native/parent "
        "two-pair matchup smoke"
    ),
)
MATCHUP_PHASES = tuple(
    (phase, f"{left}-vs-{right}")
    for phase, left, right, _ in P.NATURAL_MATCHUPS
)


@pytest.fixture(scope="module")
def first_manifest():
    return O.build_production_rollout_manifest(P.FIRST_TRANCHE_ACTOR_TURNS)


def _hash(value):
    return CF.sha256_bytes(CF.canonical_json(value))


def _fixed(seed: int = 17):
    return generate_fixed_board(seed, (18, 19))


def test_manifests_preserve_frozen_roots_and_never_open_bulk_gate(first_manifest):
    full = O.build_production_rollout_manifest(P.FULL_ACTOR_TURNS)

    assert first_manifest["group_count"] == 1_150
    assert full["group_count"] == 11_398
    assert [root["lanes"] for root in first_manifest["roots"]] == [502, 82, 210]
    assert len(full["roots"]) == 5
    assert max(root["lanes"] for root in full["roots"]) <= 520
    for manifest in (first_manifest, full):
        assert manifest["production_ready"] is False
        assert manifest["go_for_bulk_generation"] is False
        assert manifest["bulk_output_performed"] is False
        assert manifest["cpu_only"] is True
        assert manifest["lg45_gpu_throughput_status"] == "deferred"
        assert manifest["requirements"] == dict(O.REQUIREMENTS)
        assert [item["policy_id"] for item in manifest["policy_bindings"]["frozen"]] == [
            "run3",
            "a9",
            "run42",
            "lg45-parent",
        ]
        assert [
            item["artifact_sha256"]
            for item in manifest["policy_bindings"]["frozen"]
        ] == [A.POLICIES[name].artifact_sha256 for name in A.POLICIES]


def test_group_schedule_is_round_major_unique_sticky_and_exactly_seat_swapped(
    first_manifest,
):
    all_boards = set()
    for root in first_manifest["roots"]:
        groups = [
            item for item in first_manifest["groups"] if item["root_id"] == root["root_id"]
        ]
        assert [(item["episode_sequence"], item["pair"]) for item in groups] == sorted(
            (item["episode_sequence"], item["pair"]) for item in groups
        )
        assert len({item["board_slot"] for item in groups}) == len(groups)
        assert len({item["root_group_id"] for item in groups}) == len(groups)
        all_boards.update((item["root_id"], item["board_slot"]) for item in groups)
    assert len(all_boards) == first_manifest["group_count"]

    for group_record in first_manifest["groups"]:
        assert group_record["sticky_scope"] == O.STICKY_SCOPE
        assert group_record["reset_boundary_before"] is True
        assert group_record["members"] == [
            {
                "focal_seat": 0,
                "matched_member": 0,
                "policies_by_seat": [
                    group_record["left_policy_id"],
                    group_record["right_policy_id"],
                ],
            },
            {
                "focal_seat": 1,
                "matched_member": 1,
                "policies_by_seat": [
                    group_record["right_policy_id"],
                    group_record["left_policy_id"],
                ],
            },
        ]
    phases = [item["phase"] for item in first_manifest["groups"]]
    first_calibration = phases.index("natural-calibration")
    assert set(phases[first_calibration:]) == {"natural-calibration"}


def test_group_quotas_and_every_natural_matchup_are_exact(first_manifest):
    expected_strata = Counter()
    for row in P.target_turn_quotas(P.FIRST_TRANCHE_ACTOR_TURNS):
        expected_strata[row["stratum"]] += row["minimum_complete_groups"]
    assert Counter(item["stratum"] for item in first_manifest["groups"]) == expected_strata

    actual = {}
    for phase in ("mixed", "natural-calibration"):
        actual[phase] = Counter(
            item["matchup_id"]
            for item in first_manifest["groups"]
            if item["phase"] == phase and item["stratum"] == "natural_train"
        )
    assert actual == {
        phase: Counter(counts)
        for phase, counts in P.natural_matchup_group_targets(
            P.FIRST_TRANCHE_ACTOR_TURNS
        ).items()
    }


def test_restart_resume_reproduces_the_exact_next_group(first_manifest):
    first = O.ProductionRolloutOrchestrator(first_manifest)
    identities = [item["sticky_identity_sha256"] for item in first_manifest["groups"]]
    for identity in identities[:7]:
        first.commit_group(identity)
    snapshot = first.snapshot()
    resumed = O.ProductionRolloutOrchestrator(first_manifest, snapshot=snapshot)

    assert resumed.cursor == 7
    assert resumed.current_group() == first_manifest["groups"][7]
    assert resumed.snapshot() == snapshot
    with pytest.raises(O.ProductionRolloutContractError, match="skip or substitute"):
        resumed.commit_group(identities[8])
    resumed.commit_group(identities[7])
    assert resumed.current_group() == first_manifest["groups"][8]

    tampered = dict(snapshot)
    tampered["cursor"] = 8
    with pytest.raises(O.ProductionRolloutContractError, match="snapshot hash"):
        O.ProductionRolloutOrchestrator(first_manifest, snapshot=tampered)


def test_manifest_policy_or_identity_tampering_fails_closed(first_manifest):
    tampered = copy.deepcopy(first_manifest)
    group_record = tampered["groups"][0]
    group_record["left_policy_id"] = "script:pass"
    group_record["members"][0]["policies_by_seat"][0] = "script:pass"
    group_record["members"][1]["policies_by_seat"][1] = "script:pass"
    group_payload = dict(group_record)
    group_payload.pop("sticky_identity_sha256")
    group_record["sticky_identity_sha256"] = _hash(group_payload)
    manifest_payload = dict(tampered)
    manifest_payload.pop("manifest_sha256")
    tampered["manifest_sha256"] = _hash(manifest_payload)

    with pytest.raises(O.ProductionRolloutContractError, match="policy assignment"):
        O.validate_production_rollout_manifest(tampered)


def test_script_session_is_public_only_contiguous_and_reset_deterministic():
    state = _fixed()
    frame = W.encode_wire(game.get_observation(state, 0))
    first = O.ScriptPublicSession(
        route="expander", seat=0, grid_dims=(18, 19), seed=123
    )
    with pytest.raises(TypeError, match="only WireFrame"):
        first.act(state)
    action = first.act(frame)
    assert action_is_legal(state, 0, action)
    with pytest.raises(O.ProductionRolloutContractError, match="contiguous"):
        first.act(frame)

    reset = O.ScriptPublicSession(
        route="expander", seat=0, grid_dims=(18, 19), seed=123
    )
    assert reset.act(frame) == action
    with pytest.raises(O.ProductionRolloutContractError, match="was not prepared"):
        O.ExactPolicyRegistry().open_session(
            "run3", seat=0, grid_dims=(18, 19), seed=0
        )


def test_tiny_exact_engine_script_group_resets_and_swaps(first_manifest):
    group_record = next(
        item
        for item in first_manifest["groups"]
        if item["matchup_id"] == "script-expander-vs-script-random"
    )
    evidence = O.run_exact_group_smoke(
        group_record, _fixed(), O.ExactPolicyRegistry(), max_turns=2
    )

    assert evidence["passed"] is True
    assert evidence["production_ready"] is False
    assert evidence["bulk_output_performed"] is False
    assert evidence["policy_input_type"] == "training.wire.WireFrame"
    assert evidence["session_resets"] == 4
    assert [item["policies_by_seat"] for item in evidence["members"]] == [
        ["script-expander", "script-random"],
        ["script-random", "script-expander"],
    ]
    assert all(item["turns"] == 2 for item in evidence["members"])


@pytest.fixture(scope="module")
def exact_registry(tmp_path_factory):
    prepared = {
        policy_id: A.prepare_native_policy(
            REPOSITORY,
            policy_id,
            tmp_path_factory.mktemp(f"production-{policy_id}") / "prepared",
        )
        for policy_id in ("run3", "a9", "run42")
    }
    parent = A.load_lg45_parent_cpu(REPOSITORY)
    return O.ExactPolicyRegistry(prepared_native=prepared, lg45_parent=parent)


@INTEGRATION
def test_exact_registry_rejects_privileged_state_for_all_frozen_policies(
    exact_registry,
):
    state = _fixed()
    for policy_id in A.POLICIES:
        session = exact_registry.open_session(
            policy_id, seat=0, grid_dims=(18, 19), seed=0
        )
        try:
            with pytest.raises(TypeError, match="only WireFrame"):
                session.act(state)
        finally:
            close = getattr(session, "close", None)
            if callable(close):
                close()


@INTEGRATION
@pytest.mark.parametrize("phase,matchup_id", MATCHUP_PHASES)
def test_two_exact_board_pairs_per_natural_matchup(
    first_manifest, exact_registry, phase, matchup_id
):
    selected = [
        item
        for item in first_manifest["groups"]
        if item["phase"] == phase and item["matchup_id"] == matchup_id
    ][:2]
    assert len(selected) == 2

    evidence = [
        O.run_exact_group_smoke(
            group_record,
            _fixed(101 + index),
            exact_registry,
            max_turns=2,
        )
        for index, group_record in enumerate(selected)
    ]
    assert all(item["passed"] for item in evidence)
    assert all(
        member["turns"] == 2
        for item in evidence
        for member in item["members"]
    )
    assert all(
        member["session_boundary_was_fresh"] is True
        for item in evidence
        for member in item["members"]
    )
