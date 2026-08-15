"""Truthful-subset qualification and exact finite-game parity tests."""

from __future__ import annotations

import copy

import numpy as np
import pytest

from training.lg45 import corpus_v2_bounded_oracle as B
from training.lg45 import corpus_v2_exact_subset_oracle as X
from training.lg45 import corpus_v2_generals_oracle as G
from training.lg45 import corpus_v2_labels as L
from training.lg45 import corpus_v2_oracle as O


def _episode(*, time: int = 0, armies_per_general: int = 5):
    height = width = 2
    armies = np.zeros((height, width), dtype=np.int32)
    ownership = np.zeros((2, height, width), dtype=bool)
    generals = np.asarray([[0, 0], [1, 1]], dtype=np.int16)
    for seat, (row, column) in enumerate(generals):
        armies[row, column] = armies_per_general
        ownership[seat, row, column] = True
    mountains = np.zeros((1, height, width), dtype=bool)
    castles = np.zeros((height, width), dtype=bool)
    wire_type = np.full((1, 1, 2, height, width), L.TYPE_PLAIN, dtype=np.uint8)
    wire_owner = np.zeros_like(wire_type)
    wire_army = np.broadcast_to(
        armies, (1, 1, 2, height, width)
    ).astype(np.int32).copy()
    for observer in range(2):
        for owner, (row, column) in enumerate(generals):
            wire_type[0, 0, observer, row, column] = L.TYPE_GENERAL
            wire_owner[0, 0, observer, row, column] = (
                L.OWNER_ME if owner == observer else L.OWNER_OPP
            )
    values = {
        "episode_sequence": np.zeros((1, 1), dtype=np.uint32),
        "episode_step": np.zeros((1, 1), dtype=np.uint16),
        "pool_slot": np.zeros((1, 1), dtype=np.uint32),
        "state_armies": armies[None, None, ...],
        "state_castles": castles[None, None, ...],
        "state_general_positions": generals[None, None, ...],
        "state_grid_dims": np.asarray([[[height, width]]], dtype=np.int16),
        "state_ownership": ownership[None, None, ...],
        "state_time": np.asarray([[time]], dtype=np.uint16),
        "state_winner": np.full((1, 1), -1, dtype=np.int8),
        "terminated": np.zeros((1, 1), dtype=np.uint8),
        "truncated": np.ones((1, 1), dtype=np.uint8),
        "wire_army": wire_army,
        "wire_my_army": np.full((1, 1, 2), armies_per_general, dtype=np.int32),
        "wire_my_land": np.ones((1, 1, 2), dtype=np.uint16),
        "wire_opp_army": np.full((1, 1, 2), armies_per_general, dtype=np.int32),
        "wire_opp_land": np.ones((1, 1, 2), dtype=np.uint16),
        "wire_owner": wire_owner,
        "wire_turn": np.full((1, 1, 2), time, dtype=np.uint16),
        "wire_type": wire_type,
    }
    return values, mountains


def _truth_episode(
    *,
    armies: np.ndarray,
    ownership: np.ndarray,
    mountains: np.ndarray,
    generals: np.ndarray,
) -> dict[str, np.ndarray]:
    """Build two chronological frames through the exact public adapter."""

    game = G.ExactCompetitionContinuationGame()
    steps = 2
    height, width = armies.shape
    castles = np.zeros_like(mountains, dtype=bool)
    wire_type = np.zeros((steps, 1, 2, height, width), dtype=np.uint8)
    wire_owner = np.zeros_like(wire_type)
    wire_army = np.zeros_like(wire_type, dtype=np.int32)
    wire_my_land = np.zeros((steps, 1, 2), dtype=np.uint16)
    wire_my_army = np.zeros((steps, 1, 2), dtype=np.int32)
    wire_opp_land = np.zeros((steps, 1, 2), dtype=np.uint16)
    wire_opp_army = np.zeros((steps, 1, 2), dtype=np.int32)
    wire_turn = np.zeros((steps, 1, 2), dtype=np.uint16)
    for tick in range(steps):
        state = G.continuation_state(
            armies=armies,
            ownership=ownership,
            castles=castles,
            mountains=mountains,
            general_positions=generals,
            grid_dims=np.asarray([height, width], dtype=np.int16),
            time=tick,
            winner=-1,
            pool_idx=0,
        )
        for seat in range(2):
            observation = game.public_observation(state, seat)
            types = np.full((height, width), L.TYPE_PLAIN, dtype=np.uint8)
            types[np.asarray(observation[7], dtype=bool)] = L.TYPE_FOG
            types[np.asarray(observation[8], dtype=bool)] = L.TYPE_STRUCTURE_IN_FOG
            types[np.asarray(observation[3], dtype=bool)] = L.TYPE_MOUNTAIN
            types[np.asarray(observation[2], dtype=bool)] = L.TYPE_CASTLE
            types[np.asarray(observation[1], dtype=bool)] = L.TYPE_GENERAL
            owners = np.full((height, width), L.OWNER_NEUTRAL, dtype=np.uint8)
            owners[np.asarray(observation[5], dtype=bool)] = L.OWNER_ME
            owners[np.asarray(observation[6], dtype=bool)] = L.OWNER_OPP
            wire_type[tick, 0, seat] = types
            wire_owner[tick, 0, seat] = owners
            wire_army[tick, 0, seat] = np.asarray(observation[0], dtype=np.int32)
            wire_my_land[tick, 0, seat] = int(np.asarray(observation[9]).item())
            wire_my_army[tick, 0, seat] = int(np.asarray(observation[10]).item())
            wire_opp_land[tick, 0, seat] = int(np.asarray(observation[11]).item())
            wire_opp_army[tick, 0, seat] = int(np.asarray(observation[12]).item())
            wire_turn[tick, 0, seat] = int(np.asarray(observation[13]).item())
    return {
        "episode_sequence": np.zeros((steps, 1), dtype=np.uint32),
        "episode_step": np.arange(steps, dtype=np.uint16)[:, None],
        "pool_slot": np.zeros((steps, 1), dtype=np.uint32),
        "state_armies": np.broadcast_to(armies, (steps, 1, height, width)).copy(),
        "state_castles": np.broadcast_to(
            castles, (steps, 1, height, width)
        ).copy(),
        "state_general_positions": np.broadcast_to(
            generals, (steps, 1, 2, 2)
        ).copy(),
        "state_grid_dims": np.broadcast_to(
            np.asarray([height, width], dtype=np.int16), (steps, 1, 2)
        ).copy(),
        "state_ownership": np.broadcast_to(
            ownership, (steps, 1, 2, height, width)
        ).copy(),
        "state_time": np.arange(steps, dtype=np.uint16)[:, None],
        "state_winner": np.full((steps, 1), -1, dtype=np.int8),
        "terminated": np.zeros((steps, 1), dtype=np.uint8),
        "truncated": np.asarray([[0], [1]], dtype=np.uint8),
        "wire_army": wire_army,
        "wire_my_army": wire_my_army,
        "wire_my_land": wire_my_land,
        "wire_opp_army": wire_opp_army,
        "wire_opp_land": wire_opp_land,
        "wire_owner": wire_owner,
        "wire_turn": wire_turn,
        "wire_type": wire_type,
    }


def _manual_survival(
    scenario: B.HiddenScenario,
    defender_seat: int,
    defender: X.CurrentPublicPolicy,
    hostile: X.CurrentPublicPolicy,
    horizon: int,
) -> bool:
    game = G.ExactCompetitionContinuationGame()
    state = scenario.state
    histories = [(), ()]
    for _ in range(horizon):
        if game.is_terminal(state):
            return game.winner(state) != 1 - defender_seat
        observations = tuple(game.public_observation(state, seat) for seat in range(2))
        histories = [(*histories[seat], observations[seat]) for seat in range(2)]
        policies = [hostile, hostile]
        policies[defender_seat] = defender
        actions = tuple(
            policies[seat].action(histories[seat], seat) for seat in range(2)
        )
        assert all(game.is_legal(state, seat, action) for seat, action in enumerate(actions))
        state = game.step(state, actions)
    return not game.is_terminal(state) or game.winner(state) != 1 - defender_seat


def test_fully_observed_singleton_matches_manual_exact_policy_quantifiers():
    episode, mountains = _episode()
    spec = X.worker_spec(X.ExactSubsetConfig(horizon=2, max_transitions_per_certificate=64))
    oracle = X.oracle_from_worker_spec(spec, mountains)
    provider = oracle.information_sets
    assert isinstance(provider, X.FullyObservedSingletonProvider)
    assert np.all(provider.qualification_mask(episode))
    information_set = provider.information_set(episode, 0, 0, 0)
    assert information_set is not None and len(information_set.scenarios) == 1
    policies = X.policy_family()
    expected = any(
        all(
            _manual_survival(
                information_set.scenarios[0], 0, defender, hostile, horizon=2
            )
            for hostile in policies
        )
        for defender in policies
    )
    result = oracle.search_information_set(information_set, defender_seat=0)
    assert result.valid
    assert result.recoverable == expected
    certificates = oracle.certify_episode(episode)
    assert certificates.valid.tolist() == [[[True, True]]]
    targets = O.recoverability_targets(oracle, episode)
    assert targets["latest_recoverable_tick_valid"].tolist() == [[[1, 1]]]
    assert np.all(targets["latest_recoverable_tick"] == 0)


def test_fogged_or_ambiguous_position_is_invalid_without_privileged_singleton():
    episode, mountains = _episode()
    episode["wire_type"][0, 0, 0, 0, 1] = L.TYPE_FOG
    oracle = X.oracle_from_worker_spec(X.worker_spec(), mountains)
    provider = oracle.information_sets
    assert provider.information_set(episode, 0, 0, 0) is None
    assert provider.information_set(episode, 0, 0, 1) is not None
    certificates = oracle.certify_episode(episode)
    assert certificates.valid.tolist() == [[[False, True]]]
    assert not certificates.recoverable[0, 0, 0]
    statistics = oracle.certification_statistics()
    assert statistics["attempted_certificates"] == 2
    assert statistics["unsupported_certificates"] == 1
    assert statistics["searched_certificates"] == 1


def test_public_completeness_is_checked_against_truth_and_spec_is_immutable():
    episode, mountains = _episode()
    oracle = X.oracle_from_worker_spec(X.worker_spec(), mountains)
    changed = {name: np.array(value, copy=True) for name, value in episode.items()}
    changed["state_armies"][0, 0, 0, 0] += 1
    assert np.all(oracle.information_sets.qualification_mask(changed))
    with pytest.raises(X.ExactSubsetOracleError, match="reconstruct exact truth"):
        oracle.information_sets.information_set(changed, 0, 0, 0)

    spec = X.worker_spec()
    tampered = copy.deepcopy(spec)
    tampered["config"]["horizon"] += 1
    with pytest.raises(X.ExactSubsetOracleError, match="spec digest/manifest"):
        X.oracle_from_worker_spec(tampered, mountains)
    assert "positive-only" in spec["qualification_scope"]
    assert spec["unsupported_positions_valid"] is False
    assert len(spec["defender_policy_manifests"]) == 4
    assert spec["defender_policy_manifests"] == spec["hostile_policy_manifests"]


def test_transition_budget_exhaustion_remains_invalid_not_negative():
    episode, mountains = _episode(armies_per_general=1)
    spec = X.worker_spec(
        X.ExactSubsetConfig(horizon=4, max_transitions_per_certificate=1)
    )
    oracle = X.oracle_from_worker_spec(spec, mountains)
    certificates = oracle.certify_episode(episode)
    assert not np.any(certificates.valid)
    assert not np.any(certificates.recoverable)
    statistics = oracle.certification_statistics()
    assert statistics["budget_invalid_certificates"] == 2
    assert statistics["search_transitions"] == 2


def test_h_local_clear_general_quotient_is_positive_only_and_threat_rejects():
    size = 5
    generals = np.asarray([[2, 2], [0, 0]], dtype=np.int16)
    armies = np.zeros((size, size), dtype=np.int32)
    ownership = np.zeros((2, size, size), dtype=bool)
    armies[2, 2] = 5
    armies[0, 0] = 100
    ownership[0, 2, 2] = True
    ownership[1, 0, 0] = True
    wire_type = np.full((1, 1, 2, size, size), L.TYPE_FOG, dtype=np.uint8)
    wire_owner = np.zeros_like(wire_type)
    wire_army = np.zeros((1, 1, 2, size, size), dtype=np.int32)
    rows, columns = np.ogrid[:size, :size]
    for seat, (row, column) in enumerate(generals):
        local = np.abs(rows - row) + np.abs(columns - column) <= 1
        wire_type[0, 0, seat, local] = L.TYPE_PLAIN
        wire_army[0, 0, seat, local] = armies[local]
        wire_type[0, 0, seat, row, column] = L.TYPE_GENERAL
        wire_owner[0, 0, seat, row, column] = L.OWNER_ME
    episode = {
        "episode_sequence": np.zeros((1, 1), dtype=np.uint32),
        "episode_step": np.zeros((1, 1), dtype=np.uint16),
        "pool_slot": np.zeros((1, 1), dtype=np.uint32),
        "state_armies": armies[None, None],
        "state_castles": np.zeros((1, 1, size, size), dtype=bool),
        "state_general_positions": generals[None, None],
        "state_grid_dims": np.asarray([[[size, size]]], dtype=np.int16),
        "state_ownership": ownership[None, None],
        "state_time": np.asarray([[0]], dtype=np.uint16),
        "state_winner": np.full((1, 1), -1, dtype=np.int8),
        "terminated": np.zeros((1, 1), dtype=np.uint8),
        "truncated": np.ones((1, 1), dtype=np.uint8),
        "wire_army": wire_army,
        "wire_my_army": np.asarray([[[5, 100]]], dtype=np.int32),
        "wire_my_land": np.ones((1, 1, 2), dtype=np.uint16),
        "wire_opp_army": np.asarray([[[100, 5]]], dtype=np.int32),
        "wire_opp_land": np.ones((1, 1, 2), dtype=np.uint16),
        "wire_owner": wire_owner,
        "wire_turn": np.zeros((1, 1, 2), dtype=np.uint16),
        "wire_type": wire_type,
    }
    mountains = np.zeros((1, size, size), dtype=bool)
    oracle = X.oracle_from_worker_spec(
        X.worker_spec(
            X.ExactSubsetConfig(horizon=1, max_transitions_per_certificate=32)
        ),
        mountains,
    )
    information_set = oracle.information_sets.information_set(
        episode, 0, 0, 0
    )
    assert information_set is not None
    assert information_set.certificate_mode == X.POSITIVE_TOPOLOGY_MODE
    certificates = oracle.certify_episode(episode)
    assert np.all(certificates.valid)
    assert np.all(certificates.recoverable)

    threatened = {name: np.array(value, copy=True) for name, value in episode.items()}
    threatened["state_ownership"][0, 0, 1, 2, 3] = True
    threatened["state_armies"][0, 0, 2, 3] = 2
    threatened["wire_owner"][0, 0, 0, 2, 3] = L.OWNER_OPP
    threatened["wire_army"][0, 0, 0, 2, 3] = 2
    threatened["wire_opp_land"][0, 0, 0] = 2
    threatened["wire_opp_army"][0, 0, 0] = 102
    assert oracle.information_sets.information_set(
        threatened, 0, 0, 0
    ) is None


def test_public_frame_zero_topology_barrier_is_sound_and_gap_fails_closed():
    size = 7
    generals = np.asarray([[3, 2], [0, 6]], dtype=np.int16)
    armies = np.zeros((size, size), dtype=np.int32)
    ownership = np.zeros((2, size, size), dtype=bool)
    for row, column in ((3, 2), (2, 2), (4, 2), (3, 1)):
        ownership[0, row, column] = True
        armies[row, column] = 1
    armies[3, 2] = 8
    ownership[1, 0, 6] = True
    armies[0, 6] = 5
    ownership[1, 3, 4] = True
    armies[3, 4] = 40
    mountains = np.zeros((size, size), dtype=bool)
    mountains[3, 3] = True
    episode = _truth_episode(
        armies=armies,
        ownership=ownership,
        mountains=mountains,
        generals=generals,
    )
    spec = X.worker_spec(
        X.ExactSubsetConfig(horizon=2, max_transitions_per_certificate=64)
    )
    oracle = X.oracle_from_worker_spec(spec, mountains[None])
    information_set = oracle.information_sets.information_set(
        episode, 1, 0, 0
    )
    assert information_set is not None
    assert information_set.certificate_mode == X.POSITIVE_TOPOLOGY_MODE
    result = oracle.search_information_set(information_set, defender_seat=0)
    assert result.valid and result.recoverable

    open_episode = _truth_episode(
        armies=armies,
        ownership=ownership,
        mountains=np.zeros_like(mountains),
        generals=generals,
    )
    open_oracle = X.oracle_from_worker_spec(
        spec, np.zeros((1, size, size), dtype=bool)
    )
    assert open_oracle.information_sets.information_set(
        open_episode, 1, 0, 0
    ) is None

    mismatched = X.oracle_from_worker_spec(
        spec, np.zeros((1, size, size), dtype=bool)
    )
    with pytest.raises(X.ExactSubsetOracleError, match="mountain memory differs"):
        mismatched.information_sets.information_set(episode, 1, 0, 0)

    sliced = {name: np.asarray(value)[1:] for name, value in episode.items()}
    with pytest.raises(X.ExactSubsetOracleError, match="runs from step zero"):
        oracle.information_sets.qualification_mask(sliced)
