"""Exact tiny parity and fail-closed checks for the public MITM probe."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest

from tests.test_lg45_corpus_v2_recoverability_interval_exhaustive import _legal_actions
from tests.test_lg45_corpus_v2_sampler_support import _generated_fixture
from tests.test_lg45_corpus_v2_threat_witness import _wire_history
from training.lg45 import corpus_format as CF
from training.lg45 import corpus_v2_generals_oracle as G
from training.lg45 import corpus_v2_observation_delta_mitm as M
from training.lg45 import corpus_v2_public_witness as W
from training.lg45 import corpus_v2_sampler_support as S
from training.lg45 import corpus_v2_threat_witness as T


@dataclass(frozen=True)
class _TinyWorld:
    state: G.CompetitionContinuationState
    state_sha256: str


def _padded_initial_state(size: int, opponent_general: tuple[int, int]):
    armies = np.zeros((21, 21), dtype=np.int32)
    armies[0, 0] = 5
    armies[opponent_general] = 5
    ownership = np.zeros((2, 21, 21), dtype=bool)
    ownership[0, 0, 0] = True
    ownership[(1, *opponent_general)] = True
    mountains = np.ones((21, 21), dtype=bool)
    mountains[:size, :size] = False
    return G.continuation_state(
        armies=armies,
        ownership=ownership,
        castles=np.zeros((21, 21), dtype=bool),
        mountains=mountains,
        general_positions=np.asarray(
            [[0, 0], opponent_general], dtype=np.int32
        ),
        grid_dims=np.asarray([size, size], dtype=np.int32),
        time=0,
    )


def _trace_key(node: T.ReplayNode) -> tuple[str, tuple[int, ...], str]:
    assert len(node.hostile_actions) == 1
    return (
        node.world.state_sha256,
        tuple(int(value) for value in node.hostile_actions[0]),
        W.state_payload_sha256(node.state),
    )


@pytest.mark.parametrize("size", (3, 4))
def test_one_edge_inverse_join_matches_exhaustive_exact_rule_traces(size: int):
    """The backward contact join neither adds nor loses a tiny exact trace."""

    game = G.ExactCompetitionContinuationGame()
    realized = _padded_initial_state(size, (2, 1))
    hostile_action = np.asarray([0, 2, 1, 0, 0], dtype=np.int32)
    assert game.is_legal(realized, 1, hostile_action)
    successor = game.step(realized, (G.PASS_ACTION, hostile_action))
    history = _wire_history(
        (
            game.public_observation(realized, 0),
            game.public_observation(successor, 0),
        ),
        (G.PASS_ACTION,),
    )
    first_key = game.observation_key(history.observation(0))
    initial_states = tuple(
        state
        for position in np.ndindex((size, size))
        if position != (0, 0)
        for state in (_padded_initial_state(size, position),)
        if game.observation_key(game.public_observation(state, 0)) == first_key
    )
    nodes = tuple(
        T.ReplayNode(
            _TinyWorld(state, W.state_payload_sha256(state)),
            state,
            (),
            ((), ()),
        )
        for state in initial_states
    )
    plan = M.build_backward_plan(history, decision_tick=1)
    assert plan.layers[0].anchor_tick == 1
    assert plan.layers[0].target_cells == ((1, 1),)
    config = T.ThreatSearchConfig(
        max_initial_worlds=128,
        max_transition_nodes_per_step=200_000,
        max_frontier=200_000,
        hostile_action_branch=1,
        max_route_candidates=1,
    )
    actual, stats = M.advance_delta_mitm(
        nodes,
        history,
        plan,
        tick=0,
        config=config,
        exhaustive=True,
        game=game,
    )

    expected = set()
    expected_next = game.observation_key(history.observation(1))
    enumerated = 0
    for node in nodes:
        for action in _legal_actions(game, node.state, 1):
            enumerated += 1
            candidate = game.step(node.state, (G.PASS_ACTION, action))
            if game.observation_key(game.public_observation(candidate, 0)) == expected_next:
                expected.add(
                    (
                        node.world.state_sha256,
                        tuple(int(value) for value in action),
                        W.state_payload_sha256(candidate),
                    )
                )
    assert stats.attempted_transitions == enumerated
    assert stats.scalar_matches >= stats.public_matches
    assert stats.public_matches == stats.inverse_joined_candidates
    assert {_trace_key(node) for node in actual} == expected


def test_sampler_certified_result_is_replay_verified_end_to_end():
    game = G.ExactCompetitionContinuationGame()
    initial, certificate = _generated_fixture(0)
    successor = game.step(initial, (G.PASS_ACTION, G.PASS_ACTION))
    history = _wire_history(
        (
            game.public_observation(initial, 0),
            game.public_observation(successor, 0),
        ),
        (G.PASS_ACTION,),
        episode_id="sampler-certified-mitm",
    )
    attestation = S.validate_sampler_support(initial, certificate)
    world = T.CertifiedInitialWorld(
        initial,
        certificate,
        attestation,
        W.state_payload_sha256(initial),
    )
    result = M.search_certified_prefix(
        (world,),
        history,
        config=T.ThreatSearchConfig(
            max_initial_worlds=1,
            max_transition_nodes_per_step=10_000,
            max_frontier=256,
            hostile_action_branch=1,
            max_route_candidates=1,
        ),
        game=game,
    )
    assert result.death_edge is None
    assert result.frontier
    verified = M.verify_search_result(result, history, game=game)
    assert len(verified.catalog.records) == len(result.frontier)
    assert verified.catalog_binding_sha256


def test_plan_rejects_post_decision_frame_and_manifest_binds_public_only_inputs():
    game = G.ExactCompetitionContinuationGame()
    initial, _ = _generated_fixture(1)
    first = game.step(initial, (G.PASS_ACTION, G.PASS_ACTION))
    second = game.step(first, (G.PASS_ACTION, G.PASS_ACTION))
    history = _wire_history(
        tuple(game.public_observation(state, 0) for state in (initial, first, second)),
        (G.PASS_ACTION, G.PASS_ACTION),
    )
    with pytest.raises(M.ObservationDeltaMITMError, match="future frames forbidden"):
        M.build_backward_plan(history, decision_tick=1)

    config = T.ThreatSearchConfig()
    manifest = M.extractor_manifest(config)
    assert manifest["engineering_nonadmissible"] is True
    assert manifest["binary_v3_admission_unchanged"] is True
    assert not set(manifest["forbidden_episode_inputs"]) & set(
        manifest["input_fields"]
    )
    unsigned = {
        name: value for name, value in manifest.items() if name != "manifest_sha256"
    }
    assert manifest["manifest_sha256"] == CF.sha256_bytes(
        CF.canonical_json(unsigned)
    )


def test_empty_result_cannot_be_reinterpreted_as_negative():
    game = G.ExactCompetitionContinuationGame()
    initial, _ = _generated_fixture(2)
    history = _wire_history((game.public_observation(initial, 0),), ())
    plan = M.build_backward_plan(history, decision_tick=0)
    result = M.DeltaMITMSearchResult(plan, (), (), 0)
    with pytest.raises(M.ObservationDeltaMITMError, match="no witness semantics"):
        M.verify_search_result(result, history, game=game)
