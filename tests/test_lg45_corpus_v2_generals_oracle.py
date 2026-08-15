"""Exact competition-rule parity tests for bounded oracle transitions."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from training.lg45 import corpus_v2_bounded_oracle as B
from training.lg45 import corpus_v2_generals_oracle as G


PASS = np.asarray([1, 0, 0, 0, 0], dtype=np.int32)


def _truth(*, time: int = 0):
    size = 5
    armies = np.zeros((size, size), dtype=np.int32)
    ownership = np.zeros((2, size, size), dtype=bool)
    generals = np.asarray([[0, 0], [4, 4]], dtype=np.int32)
    for seat, (row, column) in enumerate(generals):
        armies[row, column] = 1
        ownership[seat, row, column] = True
    return {
        "armies": armies,
        "ownership": ownership,
        "castles": np.zeros((size, size), dtype=bool),
        "mountains": np.zeros((size, size), dtype=bool),
        "general_positions": generals,
        "grid_dims": np.asarray([size, size], dtype=np.int32),
        "time": time,
    }


def test_lone_deathtouch_uses_exact_build_then_move_order():
    truth = _truth(time=G.DEATHTOUCH_TURN)
    truth["ownership"][0, 4, 3] = True
    truth["armies"][4, 3] = 2
    truth["armies"][4, 4] = 100
    state = G.continuation_state(**truth)
    exact = G.ExactCompetitionContinuationGame()
    touch = np.asarray([0, 4, 3, 3, 0], dtype=np.int32)
    assert exact.is_legal(state, 0, touch)
    successor = exact.step(state, (touch, PASS))
    assert exact.is_terminal(successor)
    assert exact.winner(successor) == 0


def test_mutual_deathtouch_preserves_terminal_draw_not_ongoing():
    truth = _truth(time=G.DEATHTOUCH_TURN)
    truth["ownership"][0, 4, 3] = True
    truth["ownership"][1, 0, 1] = True
    truth["armies"][4, 3] = 2
    truth["armies"][0, 1] = 2
    truth["armies"][0, 0] = 100
    truth["armies"][4, 4] = 100
    state = G.continuation_state(**truth)
    exact = G.ExactCompetitionContinuationGame()
    actions = (
        np.asarray([0, 4, 3, 3, 0], dtype=np.int32),
        np.asarray([0, 0, 1, 2, 0], dtype=np.int32),
    )
    successor = exact.step(state, actions)
    assert exact.is_terminal(successor)
    assert exact.winner(successor) == -1


def test_build_legality_cost_and_growth_match_exact_competition_step():
    truth = _truth(time=1)
    truth["ownership"][0, 1, 1] = True
    truth["armies"][1, 1] = 100
    state = G.continuation_state(**truth)
    exact = G.ExactCompetitionContinuationGame()
    build = np.asarray([2, 1, 1, 0, 0], dtype=np.int32)
    assert exact.is_legal(state, 0, build)
    assert not exact.is_legal(state, 0, np.asarray([2, 1, 1, 1, 0]))
    successor = exact.step(state, (build, PASS))
    # Cost is 35 + (14 - 2*distance(1,1 -> 0,0)) = 45. At new
    # time two, the newly built owned castle receives one growth army.
    assert bool(np.asarray(successor.state.castles)[1, 1])
    assert int(np.asarray(successor.state.armies)[1, 1]) == 56


def test_observation_key_identifies_equal_public_information_not_hidden_truth():
    left = _truth(time=17)
    right = _truth(time=17)
    left["ownership"][1, 3, 3] = True
    left["armies"][3, 3] = 9
    right["ownership"][1, 3, 2] = True
    right["armies"][3, 2] = 9
    exact = G.ExactCompetitionContinuationGame()
    left_state = G.continuation_state(**left)
    right_state = G.continuation_state(**right)
    left_key = exact.observation_key(exact.public_observation(left_state, 0))
    right_key = exact.observation_key(exact.public_observation(right_state, 0))
    assert left_key == right_key
    assert exact.observation_key(exact.public_observation(left_state, 1)) != (
        exact.observation_key(exact.public_observation(right_state, 1))
    )


@dataclass(frozen=True)
class PassPolicy:
    policy_id: str

    def action(self, public_history, seat: int):
        del public_history, seat
        return PASS.copy()


class StaticProvider:
    provider_id = f"exact-test-info-v1:{'7' * 64}"

    def __init__(self, value):
        self.value = value

    def information_set(self, episode, tick: int, lane: int, seat: int):
        del episode, tick, lane, seat
        return self.value


def test_exact_game_plugs_into_public_information_oracle_and_binds_sources():
    left = _truth(time=17)
    right = _truth(time=17)
    left["ownership"][1, 3, 3] = True
    left["armies"][3, 3] = 9
    right["ownership"][1, 3, 2] = True
    right["armies"][3, 2] = 9
    information_set = B.PublicInformationSet(
        (
            B.HiddenScenario(G.continuation_state(**left), ((), ())),
            B.HiddenScenario(G.continuation_state(**right), ((), ())),
        )
    )
    exact = G.ExactCompetitionContinuationGame()
    policy = PassPolicy(f"pass-policy-v1:{'8' * 64}")
    oracle = B.PublicInformationBoundedOracle(
        config=B.BoundedOracleConfig(
            horizon=1, max_transitions_per_certificate=8
        ),
        game=exact,
        information_sets=StaticProvider(information_set),
        defender_policies=(policy,),
        hostile_policies=(policy,),
    )
    result = oracle.search_information_set(information_set, defender_seat=0)
    assert result.recoverable and result.valid
    manifest = exact.manifest()
    assert manifest["no_auto_reset"] is True
    assert manifest["deathtouch_turn"] == 800
    assert manifest["build_phase"].startswith("both builds")
    assert set(manifest["source_sha256"]) >= {
        "generals/core/game.py",
        "generals/modifiers/build_castles.py",
        "generals/modifiers/deathtouch.py",
    }

