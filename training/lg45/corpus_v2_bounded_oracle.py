"""Reference public-information bounded-continuation recoverability oracle.

This module freezes the semantics before optimizing them.  A certificate does
not claim survival against a silently pruned action set.  It exhaustively
evaluates an explicitly manifest-bound family of adaptive public policies over
an explicitly manifest-bound information set:

    exists defender policy, for every hostile policy, for every hidden state,
    the defender survives the configured exact-simulator horizon.

Policies receive public-observation histories only.  They never receive the
privileged simulator state.  A provider must supply hidden states that share
the same initial defender observation.  Node-budget exhaustion produces an
invalid certificate, never a negative label.  "Recoverable" means bounded
survival under this named finite game; it is not eventual-game recoverability.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence, runtime_checkable

import numpy as np

from training.lg45 import corpus_format as CF
from training.lg45 import corpus_v2_oracle as O


FORMAT = "lg45-public-information-bounded-oracle"
VERSION = 1
SEMANTICS = (
    "exists one manifest-family defender policy; for every manifest-family "
    "hostile policy and every state in the public information set, exact "
    "continuation avoids an opponent win through H transitions"
)
POSITIVE_ONLY_CERTIFICATE_MODES = frozenset(
    {
        "positive-only-h-local-equivalence",
        "positive-only-h-public-topology-equivalence",
    }
)


class BoundedOracleError(O.OracleContractError):
    """The finite public-information game cannot issue a sound certificate."""


def _require_id(value: Any, name: str) -> str:
    try:
        return O.validate_oracle_id(value, allow_absent=False)
    except O.OracleContractError as error:
        raise BoundedOracleError(f"{name}: {error}") from error


@runtime_checkable
class PublicInformationGame(Protocol):
    """Exact transition boundary used by the exhaustive reference oracle."""

    @property
    def game_id(self) -> str:
        """Return a versioned source/rules-bound ID."""

    def public_observation(self, state: Any, seat: int) -> Any:
        """Return a deterministic public observation, never privileged truth."""

    def observation_key(self, observation: Any) -> bytes:
        """Return a canonical equality key for public information sets."""

    def is_legal(self, state: Any, seat: int, action: Any) -> bool:
        """Validate an action under the exact current state/rules."""

    def step(self, state: Any, actions: tuple[Any, Any]) -> Any:
        """Apply one exact simultaneous transition without auto-reset."""

    def is_terminal(self, state: Any) -> bool:
        """Return true for wins and terminal draws (winner may remain -1)."""

    def winner(self, state: Any) -> int:
        """Return the winning seat, or -1 for ongoing/terminal draw."""


@runtime_checkable
class PublicPolicy(Protocol):
    """A deterministic adaptive policy over its own public history."""

    @property
    def policy_id(self) -> str:
        """Return a versioned implementation/configuration ID."""

    def action(self, public_history: tuple[Any, ...], seat: int) -> Any:
        """Choose from public history only; privileged state is unavailable."""


@dataclass(frozen=True)
class HiddenScenario:
    """One exact hidden state and the public histories that led to it.

    Histories exclude the observation of ``state`` itself. The oracle appends
    that observation before asking either policy for its first action. The
    defender history must agree across every scenario in one information set;
    the hostile player's history may differ because it is not defender-visible.
    """

    state: Any
    prior_public_histories: tuple[tuple[Any, ...], tuple[Any, ...]]


@dataclass(frozen=True)
class PublicInformationSet:
    """Finite manifest-provider enumeration for one public decision point."""

    scenarios: tuple[HiddenScenario, ...]
    certificate_mode: str = "enumerated-complete"


@runtime_checkable
class InformationSetProvider(Protocol):
    """Manifest-bound finite hidden-state set consistent with public history."""

    @property
    def provider_id(self) -> str:
        """Return a versioned construction/source ID."""

    def information_set(
        self,
        episode: Mapping[str, Any],
        tick: int,
        lane: int,
        seat: int,
    ) -> PublicInformationSet | None:
        """Return the pinned set, or ``None`` when completeness is unproven.

        Unsupported or ambiguous states are not negative examples.  The oracle
        records an invalid certificate without running a privileged singleton
        continuation.
        """


@dataclass(frozen=True)
class BoundedOracleConfig:
    horizon: int
    max_transitions_per_certificate: int
    information_set_semantics: str = "manifest-enumerated-public-consistent-v1"
    defender_can_condition_on_future_public_observations: bool = True
    hostile_can_condition_on_future_public_observations: bool = True
    quantifier_order: str = "exists-defender-forall-hostile-forall-hidden"
    counterfactual_family_scope: str = "manifest-enumerated-finite-policy-family"
    candidate_pruning: str = "none"
    survival_claim: str = "survival-through-H-only"

    def __post_init__(self) -> None:
        if type(self.horizon) is not int or not 1 <= self.horizon <= 32:
            raise ValueError("bounded oracle horizon must lie in 1..32")
        if (
            type(self.max_transitions_per_certificate) is not int
            or self.max_transitions_per_certificate <= 0
        ):
            raise ValueError("bounded oracle node budget must be positive")
        if self.information_set_semantics != "manifest-enumerated-public-consistent-v1":
            raise ValueError("unknown information-set semantics")
        if self.quantifier_order != "exists-defender-forall-hostile-forall-hidden":
            raise ValueError("oracle quantifier order is pinned")
        if self.counterfactual_family_scope != "manifest-enumerated-finite-policy-family":
            raise ValueError("counterfactual family scope is pinned")
        if self.candidate_pruning != "none":
            raise ValueError(
                "reference oracle does not permit unsound candidate pruning"
            )
        if self.survival_claim != "survival-through-H-only":
            raise ValueError("bounded certificates cannot claim eventual survival")
        if self.defender_can_condition_on_future_public_observations is not True:
            raise ValueError("defender continuation must remain public-history adaptive")
        if self.hostile_can_condition_on_future_public_observations is not True:
            raise ValueError("hostile continuation must remain public-history adaptive")


@dataclass(frozen=True)
class SearchResult:
    recoverable: bool
    valid: bool
    transitions: int
    defender_policy_id: str | None


def _family_manifest(policies: Sequence[PublicPolicy], label: str) -> list[str]:
    if not policies:
        raise BoundedOracleError(f"{label} policy family cannot be empty")
    identifiers = []
    for policy in policies:
        if not isinstance(policy, PublicPolicy):
            raise BoundedOracleError(f"{label} member does not implement PublicPolicy")
        identifiers.append(_require_id(policy.policy_id, f"{label} policy_id"))
    if len(set(identifiers)) != len(identifiers):
        raise BoundedOracleError(f"{label} policy IDs must be unique")
    return identifiers


class PublicInformationBoundedOracle:
    """Exhaustive finite-family reference implementation of the oracle ABI."""

    def __init__(
        self,
        *,
        config: BoundedOracleConfig,
        game: PublicInformationGame,
        information_sets: InformationSetProvider,
        defender_policies: Sequence[PublicPolicy],
        hostile_policies: Sequence[PublicPolicy],
    ) -> None:
        if not isinstance(config, BoundedOracleConfig):
            raise TypeError("config must be BoundedOracleConfig")
        if not isinstance(game, PublicInformationGame):
            raise BoundedOracleError("game does not implement PublicInformationGame")
        if not isinstance(information_sets, InformationSetProvider):
            raise BoundedOracleError(
                "information_sets does not implement InformationSetProvider"
            )
        self.config = config
        self.game = game
        self.information_sets = information_sets
        self.defender_policies = tuple(defender_policies)
        self.hostile_policies = tuple(hostile_policies)
        defender_ids = _family_manifest(self.defender_policies, "defender")
        hostile_ids = _family_manifest(self.hostile_policies, "hostile")
        descriptor = {
            "config": {
                "candidate_pruning": config.candidate_pruning,
                "counterfactual_family_scope": config.counterfactual_family_scope,
                "defender_can_condition_on_future_public_observations": True,
                "horizon": config.horizon,
                "hostile_can_condition_on_future_public_observations": True,
                "information_set_semantics": config.information_set_semantics,
                "max_transitions_per_certificate": (
                    config.max_transitions_per_certificate
                ),
                "quantifier_order": config.quantifier_order,
                "survival_claim": config.survival_claim,
            },
            "defender_policy_ids": defender_ids,
            "format": FORMAT,
            "game_id": _require_id(game.game_id, "game_id"),
            "hostile_policy_ids": hostile_ids,
            "information_set_provider_id": _require_id(
                information_sets.provider_id, "provider_id"
            ),
            "interface_sha256": O.oracle_interface_sha256(),
            "simultaneous_action_semantics": (
                "both public policies choose before exact game.step; game_id binds "
                "the deterministic within-step resolution order"
            ),
            "terminal_semantics": (
                "opponent winner before or through H is failure; defender winner is "
                "survival; ongoing/draw through H is bounded survival"
            ),
            "semantics": SEMANTICS,
            "source_sha256": CF.file_sha256(Path(__file__).resolve()),
            "unsupported_information_set_semantics": (
                "provider None emits recoverable=false,valid=false without search"
            ),
            "version": VERSION,
        }
        digest = CF.sha256_bytes(CF.canonical_json(descriptor))
        self._manifest = {**descriptor, "manifest_sha256": digest}
        self._oracle_id = f"lg45-public-info-bounded-v1:{digest}"
        self._last_certification_statistics = {
            "attempted_certificates": 0,
            "budget_invalid_certificates": 0,
            "recoverable_certificates": 0,
            "rejected_negative_certificates": 0,
            "searched_certificates": 0,
            "search_transitions": 0,
            "unsupported_certificates": 0,
            "valid_certificates": 0,
        }

    @property
    def oracle_id(self) -> str:
        return self._oracle_id

    def manifest(self) -> dict[str, Any]:
        return dict(self._manifest)

    def certification_statistics(self) -> dict[str, int]:
        """Return counters for the most recent complete certify call."""

        return dict(self._last_certification_statistics)

    def _survives(
        self,
        scenario: HiddenScenario,
        *,
        defender_seat: int,
        defender_policy: PublicPolicy,
        hostile_policy: PublicPolicy,
        transition_counter: list[int],
    ) -> bool | None:
        state = scenario.state
        prior = scenario.prior_public_histories
        if (
            not isinstance(prior, tuple)
            or len(prior) != 2
            or not all(isinstance(history, tuple) for history in prior)
        ):
            raise BoundedOracleError(
                "scenario prior_public_histories must be a pair of tuples"
            )
        histories: list[tuple[Any, ...]] = [tuple(prior[0]), tuple(prior[1])]
        for _ in range(self.config.horizon):
            winner = int(self.game.winner(state))
            if bool(self.game.is_terminal(state)):
                return winner != 1 - defender_seat
            observations = (
                self.game.public_observation(state, 0),
                self.game.public_observation(state, 1),
            )
            histories = [
                (*histories[seat], observations[seat]) for seat in range(2)
            ]
            policies = [hostile_policy, hostile_policy]
            policies[defender_seat] = defender_policy
            actions = tuple(
                policies[seat].action(histories[seat], seat) for seat in range(2)
            )
            for seat, action in enumerate(actions):
                if not self.game.is_legal(state, seat, action):
                    raise BoundedOracleError(
                        f"policy {policies[seat].policy_id} emitted an illegal action"
                    )
            if transition_counter[0] >= self.config.max_transitions_per_certificate:
                return None
            state = self.game.step(state, actions)
            transition_counter[0] += 1
        winner = int(self.game.winner(state))
        return not bool(self.game.is_terminal(state)) or winner != 1 - defender_seat

    def _history_key(self, history: tuple[Any, ...]) -> tuple[bytes, ...]:
        result: list[bytes] = []
        for observation in history:
            key = self.game.observation_key(observation)
            if not isinstance(key, bytes):
                raise BoundedOracleError("game observation_key must return bytes")
            result.append(key)
        return tuple(result)

    def search_information_set(
        self, information_set: PublicInformationSet, *, defender_seat: int
    ) -> SearchResult:
        if defender_seat not in (0, 1):
            raise BoundedOracleError("defender seat must be zero or one")
        if not isinstance(information_set, PublicInformationSet):
            raise BoundedOracleError("provider must return PublicInformationSet")
        scenarios = tuple(information_set.scenarios)
        if not scenarios:
            raise BoundedOracleError("information set cannot be empty")
        initial_keys: set[tuple[bytes, ...]] = set()
        for scenario in scenarios:
            if not isinstance(scenario, HiddenScenario):
                raise BoundedOracleError(
                    "information set members must be HiddenScenario"
                )
            prior = scenario.prior_public_histories
            if (
                not isinstance(prior, tuple)
                or len(prior) != 2
                or not all(isinstance(history, tuple) for history in prior)
            ):
                raise BoundedOracleError(
                    "scenario prior_public_histories must be a pair of tuples"
                )
            current = self.game.public_observation(scenario.state, defender_seat)
            initial_keys.add(
                self._history_key((*prior[defender_seat], current))
            )
        if len(initial_keys) != 1:
            raise BoundedOracleError(
                "information-set scenarios disagree on defender public history"
            )
        transitions = [0]
        for defender in self.defender_policies:
            robust = True
            for hostile in self.hostile_policies:
                for scenario in scenarios:
                    survived = self._survives(
                        scenario,
                        defender_seat=defender_seat,
                        defender_policy=defender,
                        hostile_policy=hostile,
                        transition_counter=transitions,
                    )
                    if survived is None:
                        return SearchResult(False, False, transitions[0], None)
                    if not survived:
                        robust = False
                        break
                if not robust:
                    break
            if robust:
                return SearchResult(
                    True, True, transitions[0], defender.policy_id
                )
        return SearchResult(False, True, transitions[0], None)

    def certify_episode(
        self, episode: Mapping[str, Any]
    ) -> O.CounterfactualCertificates:
        required = {
            "episode_sequence",
            "episode_step",
            "terminated",
            "truncated",
        }
        missing = required - set(episode)
        if missing:
            raise BoundedOracleError(f"oracle episode is missing {sorted(missing)}")
        sequence = np.asarray(episode["episode_sequence"])
        episode_step = np.asarray(episode["episode_step"])
        terminated = np.asarray(episode["terminated"], dtype=bool)
        truncated = np.asarray(episode["truncated"], dtype=bool)
        if (
            sequence.ndim != 2
            or episode_step.shape != sequence.shape
            or terminated.shape != sequence.shape
            or truncated.shape != sequence.shape
        ):
            raise BoundedOracleError("episode chronology must use shape (T,B)")
        if np.any(terminated & truncated):
            raise BoundedOracleError("episode boundary flags overlap")
        shape = sequence.shape + (2,)
        recoverable = np.zeros(shape, dtype=bool)
        valid = np.zeros(shape, dtype=bool)
        boundaries = terminated | truncated
        steps, lanes = sequence.shape
        statistics = {
            "attempted_certificates": 0,
            "budget_invalid_certificates": 0,
            "recoverable_certificates": 0,
            "rejected_negative_certificates": 0,
            "searched_certificates": 0,
            "search_transitions": 0,
            "unsupported_certificates": 0,
            "valid_certificates": 0,
        }
        for lane in range(lanes):
            start = 0
            while start < steps:
                episode_id = int(sequence[start, lane])
                stop = start + 1
                while stop < steps and int(sequence[stop, lane]) == episode_id:
                    stop += 1
                exact_boundary = bool(boundaries[stop - 1, lane])
                run_boundary = boundaries[start:stop, lane]
                if np.any(run_boundary[:-1]):
                    raise BoundedOracleError(
                        "episode boundary occurs before the end of its sequence run"
                    )
                expected_steps = np.arange(stop - start, dtype=np.int64)
                if not np.array_equal(
                    np.asarray(episode_step[start:stop, lane], dtype=np.int64),
                    expected_steps,
                ):
                    raise BoundedOracleError(
                        "oracle requires complete episode runs beginning at step zero"
                    )
                if stop < steps and not exact_boundary:
                    raise BoundedOracleError(
                        "episode sequence changes without an authenticated boundary"
                    )
                if exact_boundary:
                    for tick in range(start, stop):
                        for seat in range(2):
                            statistics["attempted_certificates"] += 1
                            information_set = self.information_sets.information_set(
                                episode, tick, lane, seat
                            )
                            if information_set is None:
                                statistics["unsupported_certificates"] += 1
                                continue
                            statistics["searched_certificates"] += 1
                            result = self.search_information_set(
                                information_set, defender_seat=seat
                            )
                            statistics["search_transitions"] += result.transitions
                            if information_set.certificate_mode not in (
                                {"enumerated-complete"}
                                | POSITIVE_ONLY_CERTIFICATE_MODES
                            ):
                                raise BoundedOracleError(
                                    "provider returned an unknown certificate mode"
                                )
                            if (
                                information_set.certificate_mode
                                in POSITIVE_ONLY_CERTIFICATE_MODES
                                and result.valid
                                and not result.recoverable
                            ):
                                statistics["rejected_negative_certificates"] += 1
                                result = SearchResult(
                                    recoverable=False,
                                    valid=False,
                                    transitions=result.transitions,
                                    defender_policy_id=None,
                                )
                            if result.valid:
                                statistics["valid_certificates"] += 1
                            else:
                                statistics["budget_invalid_certificates"] += 1
                            if result.recoverable:
                                statistics["recoverable_certificates"] += 1
                            recoverable[tick, lane, seat] = result.recoverable
                            valid[tick, lane, seat] = result.valid
                start = stop
        self._last_certification_statistics = statistics
        return O.CounterfactualCertificates(
            recoverable=recoverable,
            valid=valid,
        )
