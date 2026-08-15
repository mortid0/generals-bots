"""Tiny exhaustive parity checks for replay-certified public witnesses."""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import pytest

from tests.test_lg45_corpus_v2_recoverability_interval_exhaustive import (
    _initial_state,
    _legal_actions,
    _oracle,
)
from training.lg45 import corpus_v2_bounded_oracle as B
from training.lg45 import corpus_v2_generals_oracle as G
from training.lg45 import corpus_v2_public_witness as W
from training.lg45 import corpus_v2_recoverability_interval as I


def _public_equivalent_trace_class(size: int, history_steps: int):
    game = G.ExactCompetitionContinuationGame()
    initial_groups = defaultdict(list)
    for position in np.ndindex((size, size)):
        if position == (0, 0):
            continue
        state = _initial_state(size, position)
        key = game.observation_key(game.public_observation(state, 0))
        initial_groups[key].append(state)
    initial_states = max(initial_groups.values(), key=len)
    first_observation = game.public_observation(initial_states[0], 0)
    if history_steps == 0:
        candidates = tuple(
            W.HiddenTraceCandidate(state, ()) for state in initial_states
        )
        return game, tuple(initial_states), (first_observation,), (), candidates

    successors = defaultdict(list)
    for state in initial_states:
        for hostile_action in _legal_actions(game, state, 1):
            successor = game.step(state, (G.PASS_ACTION, hostile_action))
            key = (
                game.observation_key(game.public_observation(state, 0)),
                game.observation_key(game.public_observation(successor, 0)),
            )
            successors[key].append((state, hostile_action, successor))
    equivalent = max(successors.values(), key=len)
    history = (
        game.public_observation(equivalent[0][0], 0),
        game.public_observation(equivalent[0][2], 0),
    )
    candidates = tuple(
        W.HiddenTraceCandidate(state, (hostile_action,))
        for state, hostile_action, _ in equivalent
    )
    return game, tuple(initial_states), history, (G.PASS_ACTION,), candidates


@pytest.mark.parametrize("size", (3, 4))
@pytest.mark.parametrize("history_steps", (0, 1))
@pytest.mark.parametrize("horizon", (1, 2, 3, 4))
def test_replay_certified_catalog_matches_exhaustive_information_set(
    size: int, history_steps: int, horizon: int
):
    game, initial_states, history, own_actions, candidates = (
        _public_equivalent_trace_class(size, history_steps)
    )
    support = W.FiniteInitialStateSupport(initial_states)
    verified = W.build_verified_witness_catalog(
        candidates,
        defender_seat=0,
        defender_public_history=history,
        defender_actions=own_actions,
        support=support,
        game=game,
    )
    expected_count = {(3, 0): 5, (3, 1): 16, (4, 0): 12, (4, 1): 64}[
        size, history_steps
    ]
    assert len(verified.catalog.records) == expected_count

    oracle = _oracle(size, horizon)
    information_set = B.PublicInformationSet(
        tuple(record.scenario for record in verified.catalog.records),
        certificate_mode="tiny-exhaustive-replay-certified",
    )
    reference = oracle.search_information_set(information_set, defender_seat=0)
    overapprox = I.ScenarioCatalog(
        verified.catalog.records, "complete-overapprox"
    )
    interval = I.solve_interval(
        oracle,
        I.InformationEnvelope(overapprox, verified.catalog),
        defender_seat=0,
    )
    assert reference.valid and interval.binary_valid
    assert interval.binary_certificate() == (reference.recoverable, True)


def test_catalog_is_order_independent_and_has_no_realized_truth_input():
    game, initial_states, history, own_actions, candidates = (
        _public_equivalent_trace_class(3, 1)
    )
    support = W.FiniteInitialStateSupport(tuple(reversed(initial_states)))
    forward = W.build_verified_witness_catalog(
        candidates,
        defender_seat=0,
        defender_public_history=history,
        defender_actions=own_actions,
        support=support,
        game=game,
    )
    reverse = W.build_verified_witness_catalog(
        tuple(reversed(candidates)),
        defender_seat=0,
        defender_public_history=history,
        defender_actions=own_actions,
        support=support,
        game=game,
    )
    assert forward.candidate_source_sha256 == reverse.candidate_source_sha256
    assert forward.defender_public_history_sha256 == (
        reverse.defender_public_history_sha256
    )
    assert forward.catalog_binding_sha256 == reverse.catalog_binding_sha256
    assert [row.scenario_sha256 for row in forward.catalog.records] == [
        row.scenario_sha256 for row in reverse.catalog.records
    ]
    assert W.SELECTION_INPUTS == (
        "bound_candidate_source",
        "defender_own_past_actions",
        "defender_public_history",
    )


def test_replay_rejects_history_action_and_support_tampering():
    game, initial_states, history, own_actions, candidates = (
        _public_equivalent_trace_class(3, 1)
    )
    support = W.FiniteInitialStateSupport(initial_states)
    changed = list(history)
    fields = list(changed[-1])
    fields[-1] = np.asarray(fields[-1]) + 1
    changed[-1] = tuple(fields)
    with pytest.raises(W.PublicWitnessError, match="public frame"):
        W.build_verified_witness_catalog(
            candidates,
            defender_seat=0,
            defender_public_history=changed,
            defender_actions=own_actions,
            support=support,
            game=game,
        )

    illegal = W.HiddenTraceCandidate(
        candidates[0].initial_state,
        (np.asarray([0, 0, 0, 0, 0], dtype=np.int32),),
    )
    with pytest.raises(W.PublicWitnessError, match="hostile action is illegal"):
        W.build_verified_witness_catalog(
            (illegal,),
            defender_seat=0,
            defender_public_history=history,
            defender_actions=own_actions,
            support=support,
            game=game,
        )

    reduced = W.FiniteInitialStateSupport(initial_states[:-1])
    excluded = next(
        candidate
        for candidate in candidates
        if W.state_payload_sha256(candidate.initial_state)
        == W.state_payload_sha256(initial_states[-1])
    )
    with pytest.raises(W.PublicWitnessError, match="outside bound support"):
        W.build_verified_witness_catalog(
            (excluded,),
            defender_seat=0,
            defender_public_history=history,
            defender_actions=own_actions,
            support=reduced,
            game=game,
        )


def test_replay_certified_subset_preserves_upper_monotonicity():
    game, initial_states, history, own_actions, candidates = (
        _public_equivalent_trace_class(4, 1)
    )
    verified = W.build_verified_witness_catalog(
        candidates,
        defender_seat=0,
        defender_public_history=history,
        defender_actions=own_actions,
        support=W.FiniteInitialStateSupport(initial_states),
        game=game,
    )
    oracle = _oracle(4, 4)
    whole = oracle.search_information_set(
        verified.catalog.information_set(), defender_seat=0
    )
    singleton = oracle.search_information_set(
        B.PublicInformationSet(
            (verified.catalog.records[0].scenario,),
            certificate_mode="tiny-replay-certified-subset",
        ),
        defender_seat=0,
    )
    assert whole.valid and singleton.valid
    assert int(whole.recoverable) <= int(singleton.recoverable)
