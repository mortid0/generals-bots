"""Replay-certified public-history witness catalogs for interval experiments.

This module is deliberately outside the production-v3 label/admission ABI.  It
implements the proof obligation needed by an *upper* recoverability endpoint:
every retained hidden trace is replay-reachable from a manifest-bound initial
prior and produces exactly the defender's supplied public history.

The verifier never reads a realized simulator state, opponent-action column,
pool slot, outcome, or future frame.  Its only episode-dependent inputs are the
defender public prefix and that defender's own past actions.  Hidden opponent
actions and initial states come from a separately bound candidate source.

Membership in a finite initial-state manifest is enough for controlled
counterfactual experiments, but is not by itself competition-sampler support.
Other mechanically bound adapters may prove a distinct prior: a finite
deterministic PRNG-key image requires a key/preimage, while the separately
versioned ideal sampler-support prior uses a positive-measure latent-order
certificate.  Those priors must never be conflated.
"""

from __future__ import annotations

from dataclasses import dataclass
import struct
from typing import Any, Protocol, Sequence, runtime_checkable

import numpy as np

from training.lg45 import corpus_format as CF
from training.lg45 import corpus_v2_bounded_oracle as B
from training.lg45 import corpus_v2_generals_oracle as G
from training.lg45 import corpus_v2_recoverability_interval as I


FORMAT = "lg45-replay-certified-public-witness"
VERSION = 1
FINITE_SUPPORT_FORMAT = "lg45-finite-initial-state-support"
FINITE_SUPPORT_VERSION = 1
SELECTION_INPUTS = (
    "bound_candidate_source",
    "defender_own_past_actions",
    "defender_public_history",
)


class PublicWitnessError(ValueError):
    """A candidate cannot prove membership in the defender information set."""


@runtime_checkable
class InitialStateSupport(Protocol):
    """Mechanically checkable initial-prior membership boundary."""

    @property
    def support_id(self) -> str:
        """Return a versioned prior/proof identifier."""

    @property
    def manifest_sha256(self) -> str:
        """Return the canonical prior manifest digest."""

    def certify(self, state: G.CompetitionContinuationState) -> dict[str, Any]:
        """Prove that ``state`` belongs to the bound initial prior."""


def _state_arrays(value: Any) -> dict[str, np.ndarray]:
    if not isinstance(value, G.CompetitionContinuationState):
        raise PublicWitnessError(
            "witness state must be CompetitionContinuationState"
        )
    state = value.state
    return {
        "armies": np.asarray(state.armies),
        "castles": np.asarray(state.castles),
        "general_positions": np.asarray(state.general_positions),
        "generals": np.asarray(state.generals),
        "grid_dims": np.asarray(state.grid_dims),
        "mountains": np.asarray(state.mountains),
        "ownership": np.asarray(state.ownership),
        "ownership_neutral": np.asarray(state.ownership_neutral),
        "passable": np.asarray(state.passable),
        # pool_idx is reset-routing metadata, not part of no-reset game truth.
        "terminal": np.asarray(value.terminal, dtype=np.bool_),
        "terminal_winner": np.asarray(value.terminal_winner, dtype=np.int32),
        "time": np.asarray(state.time),
        "winner": np.asarray(state.winner),
    }


def state_payload_sha256(value: Any) -> str:
    """Canonical semantic state identity, excluding reset-only pool routing."""

    return CF.array_payload_sha256(_state_arrays(value))


def _action_tape(actions: Sequence[Any], *, name: str) -> np.ndarray:
    rows: list[np.ndarray] = []
    for action in actions:
        value = np.asarray(action)
        if value.shape != (5,) or value.dtype.kind not in "iu":
            raise PublicWitnessError(f"{name} actions must be integer shape (5,)")
        rows.append(np.asarray(value, dtype=np.int32))
    if not rows:
        return np.empty((0, 5), dtype=np.int32)
    return np.stack(rows)


def _keys_digest(keys: Sequence[bytes], *, domain: bytes) -> str:
    payload = bytearray(domain)
    payload.extend(struct.pack("<Q", len(keys)))
    for key in keys:
        if not isinstance(key, bytes):
            raise PublicWitnessError("observation keys must be bytes")
        payload.extend(struct.pack("<Q", len(key)))
        payload.extend(key)
    return CF.sha256_bytes(bytes(payload))


def public_history_sha256(
    game: B.PublicInformationGame, history: Sequence[Any]
) -> str:
    return _keys_digest(
        [game.observation_key(observation) for observation in history],
        domain=b"lg45-defender-public-history-v1\0",
    )


@dataclass(frozen=True)
class HiddenTraceCandidate:
    """One source-bound initial state and hidden opponent action transcript."""

    initial_state: G.CompetitionContinuationState
    hostile_actions: tuple[np.ndarray, ...]


class FiniteInitialStateSupport:
    """Canonical finite prior for prospective counterfactual experiments.

    This proves membership only in the exact finite catalog passed here.  The
    catalog must itself be authenticated by the surrounding source contract.
    """

    def __init__(self, states: Sequence[G.CompetitionContinuationState]) -> None:
        if not states:
            raise PublicWitnessError("finite initial support cannot be empty")
        identities = sorted(state_payload_sha256(state) for state in states)
        if len(set(identities)) != len(identities):
            raise PublicWitnessError("finite initial support contains duplicates")
        self._members = frozenset(identities)
        descriptor = {
            "format": FINITE_SUPPORT_FORMAT,
            "member_state_sha256": identities,
            "version": FINITE_SUPPORT_VERSION,
        }
        self._manifest_sha256 = CF.sha256_bytes(CF.canonical_json(descriptor))
        self._support_id = (
            f"lg45-finite-initial-support-v1:{self._manifest_sha256}"
        )

    @property
    def support_id(self) -> str:
        return self._support_id

    @property
    def manifest_sha256(self) -> str:
        return self._manifest_sha256

    def certify(self, state: G.CompetitionContinuationState) -> dict[str, Any]:
        identity = state_payload_sha256(state)
        if identity not in self._members:
            raise PublicWitnessError("candidate initial state is outside bound support")
        return {
            "member_state_sha256": identity,
            "support_manifest_sha256": self._manifest_sha256,
        }


@dataclass(frozen=True)
class VerifiedWitnessCatalog:
    """A canonical replay-certified witness catalog and its public binding."""

    catalog: I.ScenarioCatalog
    candidate_source_sha256: str
    defender_public_history_sha256: str
    catalog_binding_sha256: str


def _candidate_source_sha256(
    candidates: Sequence[HiddenTraceCandidate],
    *,
    support: InitialStateSupport,
) -> str:
    entries = []
    for candidate in candidates:
        hostile = _action_tape(candidate.hostile_actions, name="hostile")
        entries.append(
            {
                "hostile_action_payload_sha256": CF.array_payload_sha256(
                    {"actions": hostile}
                ),
                "initial_state_sha256": state_payload_sha256(
                    candidate.initial_state
                ),
            }
        )
    # Source identity is order-independent; duplicate traces fail later after
    # replay-derived scenario identities are available.
    entries.sort(key=lambda item: CF.canonical_json(item))
    return CF.sha256_bytes(
        CF.canonical_json(
            {
                "candidate_entries": entries,
                "selection_inputs": list(SELECTION_INPUTS),
                "support_id": support.support_id,
            }
        )
    )


def _replay_candidate(
    candidate: HiddenTraceCandidate,
    *,
    defender_seat: int,
    defender_public_history: tuple[Any, ...],
    defender_actions: tuple[np.ndarray, ...],
    support: InitialStateSupport,
    game: G.ExactCompetitionContinuationGame,
) -> tuple[I.ScenarioRecord, dict[str, Any]]:
    if defender_seat not in (0, 1):
        raise PublicWitnessError("defender seat must be zero or one")
    if len(defender_public_history) != len(defender_actions) + 1:
        raise PublicWitnessError(
            "public history must contain one more frame than past own actions"
        )
    hostile_actions = tuple(_action_tape(candidate.hostile_actions, name="hostile"))
    if len(hostile_actions) != len(defender_actions):
        raise PublicWitnessError("hidden and defender action tapes differ in length")
    support_certificate = support.certify(candidate.initial_state)
    state = candidate.initial_state
    histories: list[tuple[Any, ...]] = [(), ()]
    for step, own_action in enumerate(defender_actions):
        observations = tuple(game.public_observation(state, seat) for seat in (0, 1))
        actual_key = game.observation_key(observations[defender_seat])
        expected_key = game.observation_key(defender_public_history[step])
        if actual_key != expected_key:
            raise PublicWitnessError(
                "candidate replay disagrees with defender public history"
            )
        histories = [
            (*histories[seat], observations[seat]) for seat in (0, 1)
        ]
        hostile_seat = 1 - defender_seat
        actions: list[Any] = [None, None]
        actions[defender_seat] = own_action
        actions[hostile_seat] = hostile_actions[step]
        if not game.is_legal(state, defender_seat, own_action):
            raise PublicWitnessError("defender public action is illegal in candidate")
        if not game.is_legal(state, hostile_seat, hostile_actions[step]):
            raise PublicWitnessError("hidden hostile action is illegal in candidate")
        state = game.step(state, (actions[0], actions[1]))
    final_actual = game.observation_key(
        game.public_observation(state, defender_seat)
    )
    final_expected = game.observation_key(defender_public_history[-1])
    if final_actual != final_expected:
        raise PublicWitnessError(
            "candidate replay disagrees with final defender public frame"
        )
    scenario = B.HiddenScenario(
        state=state,
        prior_public_histories=(histories[0], histories[1]),
    )
    own_tape = _action_tape(defender_actions, name="defender")
    hostile_tape = _action_tape(hostile_actions, name="hostile")
    public_digest = public_history_sha256(game, defender_public_history)
    initial_digest = state_payload_sha256(candidate.initial_state)
    current_digest = state_payload_sha256(state)
    history_digests = [
        _keys_digest(
            [game.observation_key(observation) for observation in history],
            domain=f"lg45-seat-{seat}-prior-public-history-v1\0".encode("ascii"),
        )
        for seat, history in enumerate(histories)
    ]
    descriptor = {
        "current_state_sha256": current_digest,
        "defender_action_payload_sha256": CF.array_payload_sha256(
            {"actions": own_tape}
        ),
        "defender_public_history_sha256": public_digest,
        "defender_seat": defender_seat,
        "format": FORMAT,
        "game_id": game.game_id,
        "hostile_action_payload_sha256": CF.array_payload_sha256(
            {"actions": hostile_tape}
        ),
        "initial_state_sha256": initial_digest,
        "initial_support_certificate": support_certificate,
        "prior_public_history_sha256": history_digests,
        "selection_inputs": list(SELECTION_INPUTS),
        "version": VERSION,
    }
    scenario_sha256 = CF.sha256_bytes(CF.canonical_json(descriptor))
    return I.ScenarioRecord(scenario_sha256, scenario), descriptor


def build_verified_witness_catalog(
    candidates: Sequence[HiddenTraceCandidate],
    *,
    defender_seat: int,
    defender_public_history: Sequence[Any],
    defender_actions: Sequence[Any],
    support: InitialStateSupport,
    game: G.ExactCompetitionContinuationGame | None = None,
) -> VerifiedWitnessCatalog:
    """Replay and canonically bind a finite public-consistent witness set.

    Candidate order cannot affect the result.  An empty or partially invalid
    input fails closed; callers may not silently discard inconsistent members.
    """

    if not candidates:
        raise PublicWitnessError("witness candidate source cannot be empty")
    if not isinstance(support, InitialStateSupport):
        raise PublicWitnessError("initial support is not mechanically checkable")
    exact_game = G.ExactCompetitionContinuationGame() if game is None else game
    if not isinstance(exact_game, G.ExactCompetitionContinuationGame):
        raise PublicWitnessError("witness verifier requires the exact game adapter")
    public_history = tuple(defender_public_history)
    own_actions_array = _action_tape(tuple(defender_actions), name="defender")
    own_actions = tuple(own_actions_array)
    public_digest = public_history_sha256(exact_game, public_history)
    source_digest = _candidate_source_sha256(candidates, support=support)
    replayed = [
        _replay_candidate(
            candidate,
            defender_seat=defender_seat,
            defender_public_history=public_history,
            defender_actions=own_actions,
            support=support,
            game=exact_game,
        )
        for candidate in candidates
    ]
    records = tuple(
        sorted(
            (item[0] for item in replayed),
            key=lambda row: row.scenario_sha256,
        )
    )
    identifiers = [record.scenario_sha256 for record in records]
    if len(set(identifiers)) != len(identifiers):
        raise PublicWitnessError("candidate source contains duplicate hidden traces")
    catalog = I.ScenarioCatalog(records, "consistent-witness")
    binding = {
        "candidate_source_sha256": source_digest,
        "catalog_sha256": catalog.catalog_sha256,
        "defender_public_history_sha256": public_digest,
        "format": FORMAT,
        "game_id": exact_game.game_id,
        "initial_support_id": support.support_id,
        "privileged_realized_truth_input": False,
        "selection_inputs": list(SELECTION_INPUTS),
        "version": VERSION,
    }
    return VerifiedWitnessCatalog(
        catalog=catalog,
        candidate_source_sha256=source_digest,
        defender_public_history_sha256=public_digest,
        catalog_binding_sha256=CF.sha256_bytes(CF.canonical_json(binding)),
    )


__all__ = [
    "FINITE_SUPPORT_FORMAT",
    "FINITE_SUPPORT_VERSION",
    "FORMAT",
    "FiniteInitialStateSupport",
    "HiddenTraceCandidate",
    "InitialStateSupport",
    "PublicWitnessError",
    "SELECTION_INPUTS",
    "VERSION",
    "VerifiedWitnessCatalog",
    "build_verified_witness_catalog",
    "public_history_sha256",
    "state_payload_sha256",
]
