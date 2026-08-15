"""Tiny exhaustive-game parity tests for the production-v2 oracle contract."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pytest

from training.lg45 import corpus_v2_bounded_oracle as B
from training.lg45 import corpus_v2_oracle as O


def _id(name: str, digit: str) -> str:
    return f"{name}:{digit * 64}"


@dataclass(frozen=True)
class ToyState:
    turn: int
    danger: int
    reveal_turn: int
    lethal_turn: int
    winner: int = -1


class ToySimultaneousGame:
    game_id = _id("toy-simultaneous-v1", "1")

    def public_observation(self, state: ToyState, seat: int):
        visible = state.danger if seat == 1 or state.turn >= state.reveal_turn else -1
        return state.turn, visible, seat

    def observation_key(self, observation) -> bytes:
        return repr(tuple(observation)).encode("ascii")

    def is_legal(self, state: ToyState, seat: int, action: int) -> bool:
        del state, seat
        return type(action) is int and action in (0, 1)

    def step(self, state: ToyState, actions: tuple[int, int]) -> ToyState:
        # Both choices are supplied together. Seat one attacks the hidden side;
        # seat zero survives only if its independently selected block matches.
        winner = state.winner
        if (
            winner < 0
            and state.turn >= state.lethal_turn
            and actions[1] == state.danger
            and actions[0] != state.danger
        ):
            winner = 1
        return replace(state, turn=state.turn + 1, winner=winner)

    def is_terminal(self, state: ToyState) -> bool:
        return state.winner >= 0

    def winner(self, state: ToyState) -> int:
        return state.winner


@dataclass(frozen=True)
class FixedPolicy:
    selected: int
    policy_id: str

    def action(self, public_history, seat: int) -> int:
        del public_history, seat
        return self.selected


@dataclass(frozen=True)
class VisibleSidePolicy:
    policy_id: str

    def action(self, public_history, seat: int) -> int:
        del seat
        visible = int(public_history[-1][1])
        return 0 if visible < 0 else visible


class StaticProvider:
    provider_id = _id("toy-info-v1", "2")

    def __init__(self, information_set: B.PublicInformationSet):
        self.value = information_set

    def information_set(self, episode, tick: int, lane: int, seat: int):
        del episode, tick, lane, seat
        return self.value


def _scenario(state: ToyState, *, prior=((), ())) -> B.HiddenScenario:
    return B.HiddenScenario(state=state, prior_public_histories=prior)


def _oracle(
    information_set: B.PublicInformationSet,
    *,
    horizon: int,
    defender_policies,
    hostile_policies,
    budget: int = 10_000,
) -> B.PublicInformationBoundedOracle:
    return B.PublicInformationBoundedOracle(
        config=B.BoundedOracleConfig(
            horizon=horizon,
            max_transitions_per_certificate=budget,
        ),
        game=ToySimultaneousGame(),
        information_sets=StaticProvider(information_set),
        defender_policies=defender_policies,
        hostile_policies=hostile_policies,
    )


def _manual_survives(
    state: ToyState,
    defender,
    hostile,
    *,
    horizon: int,
) -> bool:
    game = ToySimultaneousGame()
    histories = [(), ()]
    for _ in range(horizon):
        if game.winner(state) == 0:
            return True
        if game.winner(state) == 1:
            return False
        observations = tuple(game.public_observation(state, seat) for seat in range(2))
        histories = [(*histories[seat], observations[seat]) for seat in range(2)]
        state = game.step(
            state,
            (
                defender.action(histories[0], 0),
                hostile.action(histories[1], 1),
            ),
        )
    return game.winner(state) != 1


def test_exhaustive_quantifier_order_matches_manual_finite_game():
    states = (
        ToyState(0, 0, reveal_turn=99, lethal_turn=0),
        ToyState(0, 1, reveal_turn=99, lethal_turn=0),
    )
    information_set = B.PublicInformationSet(tuple(_scenario(state) for state in states))
    defenders = (
        FixedPolicy(0, _id("block-left-v1", "3")),
        FixedPolicy(1, _id("block-right-v1", "4")),
    )
    hostile = (VisibleSidePolicy(_id("attack-visible-v1", "5")),)
    oracle = _oracle(
        information_set,
        horizon=1,
        defender_policies=defenders,
        hostile_policies=hostile,
    )

    expected = any(
        all(
            _manual_survives(state, defender, attack, horizon=1)
            for attack in hostile
            for state in states
        )
        for defender in defenders
    )
    result = oracle.search_information_set(information_set, defender_seat=0)
    assert expected is False
    assert result == B.SearchResult(
        recoverable=False,
        valid=True,
        transitions=3,
        defender_policy_id=None,
    )


def test_one_public_policy_can_adapt_to_later_public_observations():
    states = (
        ToyState(0, 0, reveal_turn=1, lethal_turn=1),
        ToyState(0, 1, reveal_turn=1, lethal_turn=1),
    )
    information_set = B.PublicInformationSet(tuple(_scenario(state) for state in states))
    adaptive = VisibleSidePolicy(_id("adaptive-public-defense-v1", "6"))
    attack = VisibleSidePolicy(_id("attack-visible-v1", "7"))
    oracle = _oracle(
        information_set,
        horizon=2,
        defender_policies=(adaptive,),
        hostile_policies=(attack,),
    )
    result = oracle.search_information_set(information_set, defender_seat=0)
    assert result.recoverable is True
    assert result.valid is True
    assert result.transitions == 4
    assert result.defender_policy_id == adaptive.policy_id


def test_defender_information_history_must_match_across_hidden_scenarios():
    state0 = ToyState(0, 0, reveal_turn=99, lethal_turn=99)
    state1 = ToyState(0, 1, reveal_turn=99, lethal_turn=99)
    information_set = B.PublicInformationSet(
        (
            _scenario(state0, prior=(((-1, 0, 0),), ())),
            _scenario(state1, prior=(((-1, 1, 0),), ())),
        )
    )
    oracle = _oracle(
        information_set,
        horizon=1,
        defender_policies=(FixedPolicy(0, _id("defender-v1", "8")),),
        hostile_policies=(FixedPolicy(0, _id("hostile-v1", "9")),),
    )
    with pytest.raises(B.BoundedOracleError, match="defender public history"):
        oracle.search_information_set(information_set, defender_seat=0)


def test_budget_exhaustion_is_invalid_never_a_negative_certificate():
    information_set = B.PublicInformationSet(
        (
            _scenario(ToyState(0, 0, reveal_turn=99, lethal_turn=99)),
            _scenario(ToyState(0, 1, reveal_turn=99, lethal_turn=99)),
        )
    )
    oracle = _oracle(
        information_set,
        horizon=1,
        defender_policies=(FixedPolicy(0, _id("defender-v1", "a")),),
        hostile_policies=(FixedPolicy(0, _id("hostile-v1", "b")),),
        budget=1,
    )
    assert oracle.search_information_set(
        information_set, defender_seat=0
    ) == B.SearchResult(False, False, 1, None)


def test_manifest_binds_bounded_scope_no_pruning_and_transition_order():
    information_set = B.PublicInformationSet(
        (_scenario(ToyState(0, 0, reveal_turn=99, lethal_turn=99)),)
    )
    oracle = _oracle(
        information_set,
        horizon=4,
        defender_policies=(FixedPolicy(0, _id("defender-v1", "c")),),
        hostile_policies=(FixedPolicy(0, _id("hostile-v1", "d")),),
    )
    manifest = oracle.manifest()
    assert manifest["config"]["horizon"] == 4
    assert manifest["config"]["candidate_pruning"] == "none"
    assert manifest["config"]["survival_claim"] == "survival-through-H-only"
    assert manifest["config"]["counterfactual_family_scope"] == (
        "manifest-enumerated-finite-policy-family"
    )
    assert "game_id binds" in manifest["simultaneous_action_semantics"]
    assert "ongoing/draw through H" in manifest["terminal_semantics"]
    assert O.validate_oracle_id(oracle.oracle_id, allow_absent=False) == oracle.oracle_id
    with pytest.raises(ValueError, match="pruning"):
        B.BoundedOracleConfig(
            horizon=4,
            max_transitions_per_certificate=100,
            candidate_pruning="top-k",
        )


def test_complete_episode_reduction_and_chronology_fail_closed():
    information_set = B.PublicInformationSet(
        (_scenario(ToyState(0, 0, reveal_turn=99, lethal_turn=99)),)
    )
    oracle = _oracle(
        information_set,
        horizon=1,
        defender_policies=(FixedPolicy(0, _id("defender-v1", "e")),),
        hostile_policies=(FixedPolicy(0, _id("hostile-v1", "f")),),
    )
    episode = {
        "episode_sequence": np.zeros((3, 1), dtype=np.uint32),
        "episode_step": np.arange(3, dtype=np.uint16)[:, None],
        "state_time": np.asarray([[7], [8], [9]], dtype=np.uint16),
        "terminated": np.asarray([[0], [0], [1]], dtype=np.uint8),
        "truncated": np.zeros((3, 1), dtype=np.uint8),
    }
    targets = O.recoverability_targets(oracle, episode)
    assert np.all(targets["latest_recoverable_tick_valid"] == 1)
    assert np.all(targets["latest_recoverable_tick"] == 9)

    incomplete = {name: np.array(value, copy=True) for name, value in episode.items()}
    incomplete["terminated"].fill(0)
    certificate = oracle.certify_episode(incomplete)
    assert not np.any(certificate.valid)
    assert not np.any(certificate.recoverable)

    mid_boundary = {name: np.array(value, copy=True) for name, value in episode.items()}
    mid_boundary["terminated"][1] = 1
    with pytest.raises(B.BoundedOracleError, match="before the end"):
        oracle.certify_episode(mid_boundary)

    suffix = {name: np.array(value[1:], copy=True) for name, value in episode.items()}
    with pytest.raises(B.BoundedOracleError, match="step zero"):
        oracle.certify_episode(suffix)
