"""Exact and fail-closed tests for prospective public witness groups."""

from __future__ import annotations

import copy
import itertools

import jax.numpy as jnp
import numpy as np
import pytest

from generals.core import game as core_game
from training.lg45 import corpus_format as CF
from training.lg45 import corpus_v2_generals_oracle as G
from training.lg45 import corpus_v2_prospective_witness as P
from training.lg45 import corpus_v2_public_witness as W


def _source_manifest() -> dict:
    payload = {
        "board_slot": 7,
        "episode_sequence": 0,
        "left_policy_id": "left-public-policy",
        "matched_group_size": 2,
        "members": [
            {
                "focal_seat": 0,
                "matched_member": 0,
                "policies_by_seat": [
                    "left-public-policy",
                    "right-public-policy",
                ],
            },
            {
                "focal_seat": 1,
                "matched_member": 1,
                "policies_by_seat": [
                    "right-public-policy",
                    "left-public-policy",
                ],
            },
        ],
        "reset_boundary_before": True,
        "right_policy_id": "right-public-policy",
        "root_group_id": 11,
        "root_id": "tiny-prospective-root",
    }
    group = {**payload, "sticky_identity_sha256": P._sha(payload)}
    descriptor = {
        "format": "lg45-test-rollout-manifest",
        "groups": [group],
        "version": 1,
    }
    return {**descriptor, "manifest_sha256": P._sha(descriptor)}


def _tiny_state(size: int) -> G.CompetitionContinuationState:
    grid = np.full((21, 21), -2, dtype=np.int32)
    grid[:size, :size] = 0
    grid[1, 0] = 1
    grid[1, 2] = 2
    initial = core_game.create_initial_state(
        jnp.asarray(grid), grid_dims=(size, size)
    )
    armies = np.asarray(initial.armies).copy()
    armies[1, 0] = 5
    armies[1, 2] = 5
    return G.continuation_state(
        armies=armies,
        ownership=np.asarray(initial.ownership),
        castles=np.asarray(initial.castles),
        mountains=np.asarray(initial.mountains),
        general_positions=np.asarray(initial.general_positions),
        grid_dims=np.asarray(initial.grid_dims),
        time=1,
    )


def _legal_actions(
    state: G.CompetitionContinuationState,
    seat: int,
    game: G.ExactCompetitionContinuationGame,
) -> tuple[np.ndarray, ...]:
    height, width = (int(value) for value in np.asarray(state.state.grid_dims))
    actions = [G.PASS_ACTION.copy()]
    for row, column in np.ndindex((height, width)):
        for direction, split in itertools.product(range(4), range(2)):
            candidate = np.asarray(
                [0, row, column, direction, split], dtype=np.int32
            )
            if game.is_legal(state, seat, candidate):
                actions.append(candidate)
        candidate = np.asarray([2, row, column, 0, 0], dtype=np.int32)
        if game.is_legal(state, seat, candidate):
            actions.append(candidate)
    return tuple(actions)


@pytest.mark.parametrize("size", (3, 4))
def test_tiny_exhaustive_coupling_matches_manual_exact_step(size: int):
    game = G.ExactCompetitionContinuationGame()
    state = _tiny_state(size)
    defender_actions = _legal_actions(state, 0, game)
    hostile_actions = _legal_actions(state, 1, game)
    checked = 0
    for own in defender_actions:
        for first, second in itertools.product(hostile_actions, repeat=2):
            manual = (
                game.step(state, (own, first)),
                game.step(state, (own, second)),
            )
            expected_match = (
                game.observation_key(game.public_observation(manual[0], 0))
                == game.observation_key(game.public_observation(manual[1], 0))
            )
            coupled = P.couple_exact_transition(
                (state, state),
                defender_seat=0,
                defender_action=own,
                hostile_actions=(first, second),
                game=game,
            )
            assert coupled.current_public_match
            assert coupled.next_public_match is expected_match
            assert tuple(
                W.state_payload_sha256(value) for value in coupled.successors
            ) == tuple(W.state_payload_sha256(value) for value in manual)
            checked += 1
    assert checked == len(defender_actions) * len(hostile_actions) ** 2


def test_public_mismatch_rejects_the_whole_coupled_group():
    game = G.ExactCompetitionContinuationGame()
    state = _tiny_state(3)
    visible_attack = np.asarray([0, 1, 2, 2, 0], dtype=np.int32)
    assert game.is_legal(state, 1, visible_attack)
    result = P.couple_exact_transition(
        (state, state),
        defender_seat=0,
        defender_action=G.PASS_ACTION,
        hostile_actions=(G.PASS_ACTION, visible_attack),
        game=game,
    )
    assert result.current_public_match
    assert not result.next_public_match
    assert len(result.successors) == 2


def test_source_binding_rejects_resealed_nonatomic_or_changed_group():
    manifest = _source_manifest()
    binding = P.SourceGroupBinding.from_manifest(manifest, 0)
    assert binding.descriptor()["board_materialization_bound"] is False
    assert P._validate_source_binding_descriptor(binding.descriptor())

    tampered = copy.deepcopy(manifest)
    tampered["groups"][0]["members"].pop()
    group = tampered["groups"][0]
    payload = {
        name: value
        for name, value in group.items()
        if name != "sticky_identity_sha256"
    }
    group["sticky_identity_sha256"] = P._sha(payload)
    unsigned = {
        name: value for name, value in tampered.items() if name != "manifest_sha256"
    }
    tampered["manifest_sha256"] = P._sha(unsigned)
    with pytest.raises(P.ProspectiveWitnessError, match="seat-swapped"):
        P.SourceGroupBinding.from_manifest(tampered, 0)


@pytest.fixture(scope="module")
def exact_group():
    source = P.SourceGroupBinding.from_manifest(_source_manifest(), 0)
    initial, certificate = P.generated_competition_fixture(0)
    schedule = P.build_diamond_threat_schedule(source, initial, certificate)
    attempt = P.collect_prospective_group(schedule)
    assert attempt.accepted and attempt.group is not None
    return attempt.group


def test_exact_prospective_group_is_sampler_certified_and_u0_h1_4(exact_group):
    group = exact_group
    assert group.schedule.schedule_descriptor["prior_id"].startswith(
        "competition-sampler-support-v1:"
    )
    assert group.decision_tick == 128
    assert len(group.verified_catalog.catalog.records) == 2
    assert [row["horizon"] for row in group.horizon_results] == [1, 2, 3, 4]
    assert all(row["valid"] and not row["recoverable"] for row in group.horizon_results)
    assert len(group.policy_witnesses) == 4
    assert all(
        row["valid"] and not row["recoverable"]
        for row in group.policy_witnesses
    )
    game = G.ExactCompetitionContinuationGame()
    for tick, record in enumerate(group.selection_records):
        assert record["public_prefix_sha256"] == W.public_history_sha256(
            game, group.defender_public_history[: tick + 1]
        )


def test_atomic_archive_exact_resume_and_independent_u0_replay(tmp_path, exact_group):
    destination = tmp_path / "group-000000.npz"
    first = P.write_group_atomic(destination, exact_group)
    authenticated = P.validate_group_archive(
        destination,
        expected_source_binding_sha256=exact_group.schedule.source.binding_sha256,
    )
    second = P.write_group_atomic(destination, exact_group, resume=True)
    assert first == second
    assert authenticated["candidate_count"] == 2
    assert authenticated["decision_tick"] == 128
    with pytest.raises(P.ProspectiveWitnessError, match="already exists"):
        P.write_group_atomic(destination, exact_group)


def test_resealed_action_tape_tamper_fails_online_schedule_check(tmp_path, exact_group):
    arrays = P.group_archive_arrays(exact_group)
    hostile = np.asarray(arrays["hostile_actions"]).copy()
    assert not np.array_equal(hostile[0, 100], G.PASS_ACTION)
    hostile[0, 100] = G.PASS_ACTION
    arrays["hostile_actions"] = hostile
    metadata = CF.decode_metadata(arrays[P.METADATA_MEMBER])
    metadata["hostile_action_payload_sha256"] = CF.array_payload_sha256(
        {"actions": hostile}
    )
    unsigned = {
        name: value for name, value in metadata.items() if name != "group_sha256"
    }
    metadata["group_sha256"] = P._sha(unsigned)
    arrays[P.METADATA_MEMBER] = CF.metadata_array(metadata)
    destination = tmp_path / "tampered.npz"
    CF.write_archive_atomic(destination, arrays, compress=True)
    with pytest.raises(P.ProspectiveWitnessError, match="online public-prefix"):
        P.validate_group_archive(destination)


def test_resealed_oracle_claim_tamper_fails_recomputation(tmp_path, exact_group):
    arrays = P.group_archive_arrays(exact_group)
    metadata = CF.decode_metadata(arrays[P.METADATA_MEMBER])
    metadata["horizon_results"][0]["recoverable"] = True
    unsigned = {
        name: value for name, value in metadata.items() if name != "group_sha256"
    }
    metadata["group_sha256"] = P._sha(unsigned)
    arrays[P.METADATA_MEMBER] = CF.metadata_array(metadata)
    destination = tmp_path / "false-oracle.npz"
    CF.write_archive_atomic(destination, arrays, compress=True)
    with pytest.raises(P.ProspectiveWitnessError, match="exact recomputation"):
        P.validate_group_archive(destination)
