"""Exhaustive tiny exact-rule public-history interval checks.

The finite hypothesis class is intentionally explicit: a flat 3x3 or 4x4
board, one five-army general/land cell per player, defender general at (0,0),
every hidden opponent-general placement sharing the defender observation, and
(for the one-step history) every exact legal hostile action while the defender
passes.  No state/action from that class is sampled or pruned.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import pytest

from generals.modifiers import build_castles
from training.lg45 import corpus_format as CF
from training.lg45 import corpus_v2_bounded_oracle as B
from training.lg45 import corpus_v2_exact_subset_oracle as X
from training.lg45 import corpus_v2_generals_oracle as G
from training.lg45 import corpus_v2_recoverability_interval as I


def _initial_state(size: int, opponent_general: tuple[int, int]):
    armies = np.zeros((size, size), dtype=np.int32)
    armies[0, 0] = 5
    armies[opponent_general] = 5
    ownership = np.zeros((2, size, size), dtype=bool)
    ownership[0, 0, 0] = True
    ownership[(1, *opponent_general)] = True
    return G.continuation_state(
        armies=armies,
        ownership=ownership,
        castles=np.zeros((size, size), dtype=bool),
        mountains=np.zeros((size, size), dtype=bool),
        general_positions=np.asarray([[0, 0], opponent_general], dtype=np.int16),
        grid_dims=np.asarray([size, size], dtype=np.int16),
        time=0,
        winner=-1,
        pool_idx=0,
    )


def _legal_actions(game: G.ExactCompetitionContinuationGame, state, seat: int):
    height, width = (int(value) for value in np.asarray(state.state.grid_dims))
    candidates = [G.PASS_ACTION]
    for kind in (0, build_castles.BUILD):
        for row in range(height):
            for column in range(width):
                for direction in range(4):
                    for split in range(2):
                        candidates.append(
                            np.asarray(
                                [kind, row, column, direction, split],
                                dtype=np.int32,
                            )
                        )
    return tuple(action for action in candidates if game.is_legal(state, seat, action))


def _record(
    *,
    size: int,
    opponent_general: tuple[int, int],
    action: np.ndarray | None,
    scenario: B.HiddenScenario,
) -> I.ScenarioRecord:
    identity = {
        "action": None if action is None else np.asarray(action).tolist(),
        "board_size": size,
        "opponent_general": list(opponent_general),
        "prior_history_length": len(scenario.prior_public_histories[0]),
    }
    return I.ScenarioRecord(
        scenario_sha256=CF.sha256_bytes(CF.canonical_json(identity)),
        scenario=scenario,
    )


def _exhaustive_public_history_catalog(
    size: int, history_steps: int
) -> tuple[I.ScenarioRecord, ...]:
    """Enumerate the largest public-equivalent class without sampling."""

    if size not in (3, 4) or history_steps not in (0, 1):
        raise ValueError("tiny catalog supports size 3/4 and history length 0/1")
    game = G.ExactCompetitionContinuationGame()
    initial_groups: dict[bytes, list[tuple[tuple[int, int], object]]] = defaultdict(list)
    for position in np.ndindex((size, size)):
        if position == (0, 0):
            continue
        state = _initial_state(size, position)
        key = game.observation_key(game.public_observation(state, 0))
        initial_groups[key].append((position, state))
    candidates = max(initial_groups.values(), key=len)
    assert len(candidates) == {3: 5, 4: 12}[size]
    if history_steps == 0:
        return tuple(
            _record(
                size=size,
                opponent_general=position,
                action=None,
                scenario=B.HiddenScenario(state, ((), ())),
            )
            for position, state in candidates
        )

    successor_groups: dict[
        tuple[bytes, bytes],
        list[tuple[tuple[int, int], np.ndarray, object, tuple[object, object]]],
    ] = defaultdict(list)
    enumerated_actions = 0
    for position, state in candidates:
        observations = (
            game.public_observation(state, 0),
            game.public_observation(state, 1),
        )
        first_key = game.observation_key(observations[0])
        for hostile_action in _legal_actions(game, state, 1):
            enumerated_actions += 1
            successor = game.step(state, (G.PASS_ACTION, hostile_action))
            history_key = (
                first_key,
                game.observation_key(game.public_observation(successor, 0)),
            )
            successor_groups[history_key].append(
                (position, hostile_action, successor, observations)
            )
    assert enumerated_actions == {3: 29, 4: 84}[size]
    equivalent = max(successor_groups.values(), key=len)
    assert len(equivalent) == {3: 16, 4: 64}[size]
    result = tuple(
        _record(
            size=size,
            opponent_general=position,
            action=hostile_action,
            scenario=B.HiddenScenario(
                successor,
                ((observations[0],), (observations[1],)),
            ),
        )
        for position, hostile_action, successor, observations in equivalent
    )
    # This is the public-history condition required by the bounded oracle, not
    # merely equality of the current truth state.
    defender_keys = {
        tuple(
            game.observation_key(observation)
            for observation in (
                *record.scenario.prior_public_histories[0],
                game.public_observation(record.scenario.state, 0),
            )
        )
        for record in result
    }
    assert len(defender_keys) == 1
    return result


def _oracle(size: int, horizon: int) -> B.PublicInformationBoundedOracle:
    policies = X.policy_family()
    return B.PublicInformationBoundedOracle(
        config=B.BoundedOracleConfig(
            horizon=horizon,
            max_transitions_per_certificate=200_000,
        ),
        game=G.ExactCompetitionContinuationGame(),
        information_sets=X.FullyObservedSingletonProvider(
            np.zeros((1, size, size), dtype=bool), horizon=horizon
        ),
        defender_policies=policies,
        hostile_policies=policies,
    )


def _envelope(
    overapprox: tuple[I.ScenarioRecord, ...],
    witnesses: tuple[I.ScenarioRecord, ...],
) -> I.InformationEnvelope:
    return I.InformationEnvelope(
        I.ScenarioCatalog(overapprox, "complete-overapprox"),
        I.ScenarioCatalog(witnesses, "consistent-witness"),
    )


@pytest.mark.parametrize("size", (3, 4))
@pytest.mark.parametrize("history_steps", (0, 1))
@pytest.mark.parametrize("horizon", (1, 2, 3, 4))
def test_exhaustive_public_history_interval_parity_and_monotonicity(
    size: int, history_steps: int, horizon: int
):
    records = _exhaustive_public_history_catalog(size, history_steps)
    oracle = _oracle(size, horizon)
    scenarios = tuple(record.scenario for record in records)
    reference = oracle.search_information_set(
        B.PublicInformationSet(scenarios, certificate_mode="tiny-exhaustive"),
        defender_seat=0,
    )
    exact = I.solve_interval(
        oracle, _envelope(records, records), defender_seat=0
    )
    assert reference.valid and exact.binary_valid
    assert exact.binary_certificate() == (reference.recoverable, True)

    singleton = I.solve_interval(
        oracle, _envelope(records[:1], records[:1]), defender_seat=0
    )
    # Robust survival is antitone as exact hidden scenarios are added.  This
    # checks both interval endpoints, at every requested board/horizon/history.
    assert int(exact.lower_recoverable) <= int(singleton.lower_recoverable)
    assert int(exact.upper_recoverable) <= int(singleton.upper_recoverable)
    assert exact.lower_valid and exact.upper_valid

