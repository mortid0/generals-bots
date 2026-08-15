"""Prospective sampler-certified public-history witness groups.

This isolated engineering module constructs counterfactual scenarios before a
rollout, advances every scheduled scenario online against one shared defender
public prefix, and commits a group only when *all* scheduled members replay to
that exact prefix.  There is no survivor filtering: one mismatch rejects the
whole attempt.  It is not wired to corpus-v3, admission, or production output.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from pathlib import Path
import time
from typing import Any, Mapping, Protocol, Sequence

import jax
import jax.numpy as jnp
import numpy as np

from generals.core import game as core_game
from generals.core import grid as core_grid
from generals.core.env import GeneralsEnv
from training.lg45 import corpus_format as CF
from training.lg45 import corpus_v2_bounded_oracle as B
from training.lg45 import corpus_v2_exact_subset_oracle as X
from training.lg45 import corpus_v2_generals_oracle as G
from training.lg45 import corpus_v2_public_witness as W
from training.lg45 import corpus_v2_sampler_support as S


FORMAT = "lg45-prospective-public-witness-group"
VERSION = 1
SOURCE_FORMAT = "lg45-prospective-source-group-binding"
SOURCE_VERSION = 1
SCHEDULE_FORMAT = "lg45-prospective-public-witness-schedule"
SCHEDULE_VERSION = 1
CONVEYOR_FORMAT = "lg45-public-conveyor-policy"
ATTACK_FORMAT = "lg45-public-fixed-visible-attack"
METADATA_MEMBER = "prospective_metadata_json"
SELECTION_DOMAIN = b"generals-bots-lg45-prospective-selection-v1\0"


class ProspectiveWitnessError(RuntimeError):
    """A source, schedule, public coupling, proof, or archive fails closed."""


class PublicPolicy(Protocol):
    policy_id: str
    policy_manifest: Mapping[str, Any]

    def action(self, public_history: tuple[Any, ...], seat: int) -> np.ndarray: ...


def _sources() -> dict[str, str]:
    root = Path(__file__).resolve().parents[2]
    names = (
        "generals/core/env.py",
        "generals/core/game.py",
        "generals/core/grid.py",
        "generals/modifiers/build_castles.py",
        "generals/modifiers/deathtouch.py",
        "training/lg45/corpus_v2_bounded_oracle.py",
        "training/lg45/corpus_v2_exact_subset_oracle.py",
        "training/lg45/corpus_v2_generals_oracle.py",
        "training/lg45/corpus_v2_prospective_witness.py",
        "training/lg45/corpus_v2_public_witness.py",
        "training/lg45/corpus_v2_sampler_support.py",
    )
    orchestrator = root / "training/lg45/production_rollout_orchestrator.py"
    if orchestrator.is_file():
        names = (*names, "training/lg45/production_rollout_orchestrator.py")
    return {name: CF.file_sha256(root / name) for name in names}


def _sha(value: Any) -> str:
    return CF.sha256_bytes(CF.canonical_json(value))


def _coordinate(value: Any, name: str) -> tuple[int, int]:
    if type(value) not in (tuple, list) or len(value) != 2:
        raise ProspectiveWitnessError(f"{name} must be a coordinate pair")
    if any(type(item) is not int for item in value):
        raise ProspectiveWitnessError(f"{name} coordinates must be integers")
    return int(value[0]), int(value[1])


def _move_action(
    source: tuple[int, int], destination: tuple[int, int]
) -> np.ndarray:
    offsets = ((-1, 0), (1, 0), (0, -1), (0, 1))
    delta = destination[0] - source[0], destination[1] - source[1]
    try:
        direction = offsets.index(delta)
    except ValueError as error:
        raise ProspectiveWitnessError(
            "prospective route contains a non-edge"
        ) from error
    return np.asarray([0, source[0], source[1], direction, 0], dtype=np.int32)


def _action_array(value: Any, *, name: str) -> np.ndarray:
    result = np.asarray(value)
    if result.shape != (5,) or result.dtype.kind not in "iu":
        raise ProspectiveWitnessError(f"{name} must be integer shape (5,)")
    return np.asarray(result, dtype=np.int32)


def _source_binding_unsigned(
    *,
    source_manifest_format: str,
    source_manifest_version: int,
    source_manifest_sha256: str,
    source_group_index: int,
    source_group: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "board_materialization_bound": False,
        "format": SOURCE_FORMAT,
        "scheduling_identity_only": True,
        "source_group": dict(source_group),
        "source_group_index": source_group_index,
        "source_manifest_format": source_manifest_format,
        "source_manifest_sha256": source_manifest_sha256,
        "source_manifest_version": source_manifest_version,
        "version": SOURCE_VERSION,
    }


def _validate_source_group(group: Mapping[str, Any]) -> None:
    if not isinstance(group, Mapping):
        raise ProspectiveWitnessError("source group is not an object")
    payload = dict(group)
    sticky = payload.pop("sticky_identity_sha256", None)
    members = payload.get("members")
    left = payload.get("left_policy_id")
    right = payload.get("right_policy_id")
    if (
        type(sticky) is not str
        or sticky != _sha(payload)
        or payload.get("matched_group_size") != 2
        or payload.get("reset_boundary_before") is not True
        or members
        != [
            {
                "focal_seat": 0,
                "matched_member": 0,
                "policies_by_seat": [left, right],
            },
            {
                "focal_seat": 1,
                "matched_member": 1,
                "policies_by_seat": [right, left],
            },
        ]
    ):
        raise ProspectiveWitnessError(
            "source group is not an atomic seat-swapped identity"
        )


@dataclass(frozen=True)
class SourceGroupBinding:
    source_manifest_format: str
    source_manifest_version: int
    source_manifest_sha256: str
    source_group_index: int
    source_group: Mapping[str, Any]
    binding_sha256: str

    @classmethod
    def from_manifest(
        cls, manifest: Mapping[str, Any], group_index: int
    ) -> "SourceGroupBinding":
        if not isinstance(manifest, Mapping):
            raise ProspectiveWitnessError("source manifest is not an object")
        unsigned = {
            name: value for name, value in manifest.items() if name != "manifest_sha256"
        }
        manifest_sha = manifest.get("manifest_sha256")
        groups = manifest.get("groups")
        if (
            type(manifest_sha) is not str
            or manifest_sha != _sha(unsigned)
            or not isinstance(groups, list)
            or type(group_index) is not int
            or not 0 <= group_index < len(groups)
        ):
            raise ProspectiveWitnessError("source manifest/group identity is invalid")
        group = groups[group_index]
        _validate_source_group(group)
        if (
            type(manifest.get("format")) is not str
            or type(manifest.get("version")) is not int
        ):
            raise ProspectiveWitnessError("source manifest format/version is invalid")
        source_descriptor = _source_binding_unsigned(
            source_manifest_format=manifest["format"],
            source_manifest_version=manifest["version"],
            source_manifest_sha256=manifest_sha,
            source_group_index=group_index,
            source_group=group,
        )
        return cls(
            source_manifest_format=str(manifest.get("format")),
            source_manifest_version=int(manifest.get("version")),
            source_manifest_sha256=manifest_sha,
            source_group_index=group_index,
            source_group=dict(group),
            binding_sha256=_sha(source_descriptor),
        )

    def descriptor(self) -> dict[str, Any]:
        unsigned = _source_binding_unsigned(
            source_manifest_format=self.source_manifest_format,
            source_manifest_version=self.source_manifest_version,
            source_manifest_sha256=self.source_manifest_sha256,
            source_group_index=self.source_group_index,
            source_group=self.source_group,
        )
        return {**unsigned, "binding_sha256": self.binding_sha256}


def _validate_source_binding_descriptor(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ProspectiveWitnessError("source binding is not an object")
    unsigned = {
        name: item for name, item in value.items() if name != "binding_sha256"
    }
    required = {
        "board_materialization_bound",
        "format",
        "scheduling_identity_only",
        "source_group",
        "source_group_index",
        "source_manifest_format",
        "source_manifest_sha256",
        "source_manifest_version",
        "version",
    }
    if (
        set(unsigned) != required
        or unsigned.get("format") != SOURCE_FORMAT
        or unsigned.get("version") != SOURCE_VERSION
        or unsigned.get("board_materialization_bound") is not False
        or unsigned.get("scheduling_identity_only") is not True
        or type(unsigned.get("source_group_index")) is not int
        or type(unsigned.get("source_manifest_format")) is not str
        or type(unsigned.get("source_manifest_version")) is not int
        or CF.SHA256_RE.fullmatch(
            str(unsigned.get("source_manifest_sha256"))
        )
        is None
        or value.get("binding_sha256") != _sha(unsigned)
    ):
        raise ProspectiveWitnessError("source binding identity is invalid")
    _validate_source_group(unsigned["source_group"])
    return value


def _source_binding_from_descriptor(value: Any) -> SourceGroupBinding:
    descriptor = _validate_source_binding_descriptor(value)
    return SourceGroupBinding(
        source_manifest_format=descriptor["source_manifest_format"],
        source_manifest_version=descriptor["source_manifest_version"],
        source_manifest_sha256=descriptor["source_manifest_sha256"],
        source_group_index=descriptor["source_group_index"],
        source_group=dict(descriptor["source_group"]),
        binding_sha256=descriptor["binding_sha256"],
    )


@dataclass(frozen=True)
class ConveyorPublicPolicy:
    path: tuple[tuple[int, int], ...]
    policy_id: str
    policy_manifest: Mapping[str, Any]

    @classmethod
    def create(cls, path: Sequence[tuple[int, int]]) -> "ConveyorPublicPolicy":
        route = tuple(_coordinate(value, "conveyor path") for value in path)
        if len(route) < 2 or len(set(route)) != len(route):
            raise ProspectiveWitnessError("conveyor path is not a simple route")
        for source, destination in zip(route, route[1:]):
            _move_action(source, destination)
        descriptor = {
            "action_source": "latest defender public observation only",
            "format": CONVEYOR_FORMAT,
            "path": [list(value) for value in route],
            "privileged_input": False,
            "source_sha256": _sources()[
                "training/lg45/corpus_v2_prospective_witness.py"
            ],
            "version": 1,
        }
        digest = _sha(descriptor)
        return cls(
            route,
            f"lg45-public-conveyor-v1:{digest}",
            {**descriptor, "manifest_sha256": digest},
        )

    def action(self, public_history: tuple[Any, ...], seat: int) -> np.ndarray:
        if seat not in (0, 1) or not public_history:
            raise ProspectiveWitnessError("conveyor requires a public history")
        observation = public_history[-1]
        armies = np.asarray(observation[0])
        owned = np.asarray(observation[5], dtype=bool)
        if owned[self.path[0]] and int(armies[self.path[0]]) >= 2:
            return _move_action(self.path[0], self.path[1])
        for index in range(len(self.path) - 2, 0, -1):
            if owned[self.path[index]] and int(armies[self.path[index]]) >= 2:
                return _move_action(self.path[index], self.path[index + 1])
        return G.PASS_ACTION.copy()


@dataclass(frozen=True)
class FixedVisibleAttackPolicy:
    source: tuple[int, int]
    destination: tuple[int, int]
    policy_id: str
    policy_manifest: Mapping[str, Any]

    @classmethod
    def create(
        cls, source: tuple[int, int], destination: tuple[int, int]
    ) -> "FixedVisibleAttackPolicy":
        source = _coordinate(source, "attack source")
        destination = _coordinate(destination, "attack destination")
        _move_action(source, destination)
        descriptor = {
            "action_source": "latest exact public observation only",
            "destination": list(destination),
            "format": ATTACK_FORMAT,
            "no_hidden_state": True,
            "source": list(source),
            "source_sha256": _sources()[
                "training/lg45/corpus_v2_prospective_witness.py"
            ],
            "version": 1,
        }
        digest = _sha(descriptor)
        return cls(
            source,
            destination,
            f"lg45-public-fixed-visible-attack-v1:{digest}",
            {**descriptor, "manifest_sha256": digest},
        )

    def action(self, public_history: tuple[Any, ...], seat: int) -> np.ndarray:
        if seat not in (0, 1) or not public_history:
            raise ProspectiveWitnessError("attack policy requires public history")
        observation = public_history[-1]
        armies = np.asarray(observation[0])
        owned = np.asarray(observation[5], dtype=bool)
        known_passable = (
            np.asarray(observation[4], dtype=bool)
            | owned
            | np.asarray(observation[6], dtype=bool)
        )
        if (
            owned[self.source]
            and int(armies[self.source]) >= 2
            and known_passable[self.destination]
        ):
            return _move_action(self.source, self.destination)
        return G.PASS_ACTION.copy()


def _conveyor_from_manifest(value: Any) -> ConveyorPublicPolicy:
    if not isinstance(value, dict):
        raise ProspectiveWitnessError("conveyor policy manifest is not an object")
    try:
        policy = ConveyorPublicPolicy.create(value["path"])
    except (KeyError, TypeError, ValueError) as error:
        raise ProspectiveWitnessError("conveyor policy manifest is invalid") from error
    if dict(policy.policy_manifest) != value:
        raise ProspectiveWitnessError("conveyor policy manifest identity mismatch")
    return policy


def _attack_from_manifest(value: Any) -> FixedVisibleAttackPolicy:
    if not isinstance(value, dict):
        raise ProspectiveWitnessError("attack policy manifest is not an object")
    try:
        policy = FixedVisibleAttackPolicy.create(value["source"], value["destination"])
    except (KeyError, TypeError, ValueError) as error:
        raise ProspectiveWitnessError("attack policy manifest is invalid") from error
    if dict(policy.policy_manifest) != value:
        raise ProspectiveWitnessError("attack policy manifest identity mismatch")
    return policy


@dataclass(frozen=True)
class ProspectiveCandidatePlan:
    initial_state: G.CompetitionContinuationState
    certificate: S.SamplerSupportCertificate
    hostile_path: tuple[tuple[int, int], ...]
    wait_steps: int
    candidate_id: str
    support_attestation: Mapping[str, Any]

    @classmethod
    def create(
        cls,
        initial_state: G.CompetitionContinuationState,
        certificate: S.SamplerSupportCertificate,
        hostile_path: Sequence[tuple[int, int]],
        *,
        wait_steps: int,
    ) -> "ProspectiveCandidatePlan":
        if type(wait_steps) is not int or wait_steps < 0:
            raise ProspectiveWitnessError("candidate wait steps are invalid")
        path = tuple(_coordinate(value, "hostile path") for value in hostile_path)
        if len(path) < 2 or len(set(path)) != len(path):
            raise ProspectiveWitnessError("hostile path is not a simple route")
        for source, destination in zip(path, path[1:]):
            _move_action(source, destination)
        try:
            attestation = S.validate_sampler_support(initial_state, certificate)
        except S.SamplerSupportError as error:
            raise ProspectiveWitnessError(
                f"candidate is outside competition-sampler-support-v1: {error}"
            ) from error
        descriptor = {
            "certificate_sha256": certificate.certificate_sha256,
            "hostile_path": [list(value) for value in path],
            "initial_state_sha256": W.state_payload_sha256(initial_state),
            "prior_id": attestation["prior_id"],
            "wait_steps": wait_steps,
        }
        candidate_id = f"lg45-prospective-candidate-v1:{_sha(descriptor)}"
        return cls(
            initial_state,
            certificate,
            path,
            wait_steps,
            candidate_id,
            attestation,
        )

    def action(self, tick: int, public_prefix_sha256: str) -> np.ndarray:
        if (
            type(tick) is not int
            or tick < 0
            or CF.SHA256_RE.fullmatch(public_prefix_sha256) is None
        ):
            raise ProspectiveWitnessError("candidate online action context is invalid")
        ordinal = tick - self.wait_steps
        if 0 <= ordinal < len(self.hostile_path) - 1:
            return _move_action(
                self.hostile_path[ordinal], self.hostile_path[ordinal + 1]
            )
        return G.PASS_ACTION.copy()

    def descriptor(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "certificate": self.certificate.descriptor(),
            "hostile_path": [list(value) for value in self.hostile_path],
            "initial_state_sha256": W.state_payload_sha256(self.initial_state),
            "support_attestation_sha256": self.support_attestation[
                "attestation_sha256"
            ],
            "wait_steps": self.wait_steps,
        }


def _candidate_from_descriptor(
    state: G.CompetitionContinuationState, value: Any
) -> ProspectiveCandidatePlan:
    if not isinstance(value, dict):
        raise ProspectiveWitnessError("candidate plan is not an object")
    certificate_value = value.get("certificate")
    if not isinstance(certificate_value, dict):
        raise ProspectiveWitnessError("candidate certificate metadata is invalid")
    try:
        certificate = S.SamplerSupportCertificate(
            tuple(
                tuple(item)
                for item in certificate_value["stripped_castle_cells"]
            ),
            tuple(
                tuple(item)
                for item in certificate_value["ordered_spawn_candidates"]
            ),
        )
        candidate = ProspectiveCandidatePlan.create(
            state,
            certificate,
            value["hostile_path"],
            wait_steps=value["wait_steps"],
        )
    except (KeyError, S.SamplerSupportError, TypeError, ValueError) as error:
        raise ProspectiveWitnessError(
            "candidate plan cannot be reconstructed"
        ) from error
    if candidate.descriptor() != value:
        raise ProspectiveWitnessError("candidate plan identity mismatch")
    return candidate


@dataclass(frozen=True)
class ProspectiveSchedule:
    source: SourceGroupBinding
    defender_seat: int
    candidates: tuple[ProspectiveCandidatePlan, ...]
    defender_policy: ConveyorPublicPolicy
    attack_policy: FixedVisibleAttackPolicy
    minimum_decision_tick: int
    maximum_steps: int
    initial_public_history_sha256: str
    schedule_sha256: str
    schedule_descriptor: Mapping[str, Any]

    @classmethod
    def create(
        cls,
        source: SourceGroupBinding,
        candidates: Sequence[ProspectiveCandidatePlan],
        *,
        defender_seat: int,
        defender_policy: ConveyorPublicPolicy,
        attack_policy: FixedVisibleAttackPolicy,
        minimum_decision_tick: int,
        maximum_steps: int,
        game: G.ExactCompetitionContinuationGame | None = None,
    ) -> "ProspectiveSchedule":
        plans = tuple(candidates)
        if (
            defender_seat not in (0, 1)
            or len(plans) < 2
            or len({plan.candidate_id for plan in plans}) != len(plans)
            or type(minimum_decision_tick) is not int
            or type(maximum_steps) is not int
            or not 0 < minimum_decision_tick <= maximum_steps <= 1199
        ):
            raise ProspectiveWitnessError(
                "prospective schedule cardinality/timing is invalid"
            )
        exact = G.ExactCompetitionContinuationGame() if game is None else game
        initial = tuple(
            exact.public_observation(plan.initial_state, defender_seat)
            for plan in plans
        )
        keys = tuple(exact.observation_key(value) for value in initial)
        if len(set(keys)) != 1:
            raise ProspectiveWitnessError(
                "scheduled initial worlds lack one defender public frame"
            )
        public_digest = W.public_history_sha256(exact, (initial[0],))
        descriptor = {
            "all_or_nothing_candidate_retention": True,
            "attack_policy_manifest": dict(attack_policy.policy_manifest),
            "candidate_plans": [plan.descriptor() for plan in plans],
            "defender_policy_manifest": dict(defender_policy.policy_manifest),
            "defender_seat": defender_seat,
            "format": SCHEDULE_FORMAT,
            "initial_public_history_sha256": public_digest,
            "maximum_steps": maximum_steps,
            "minimum_decision_tick": minimum_decision_tick,
            "prior_id": S.sampler_prior_manifest()["prior_id"],
            "selection_inputs": [
                "source_group_binding",
                "shared_defender_public_prefix_digest",
                "precommitted_candidate_plan",
            ],
            "source": source.descriptor(),
            "source_sha256": _sources(),
            "version": SCHEDULE_VERSION,
        }
        digest = _sha(descriptor)
        return cls(
            source,
            defender_seat,
            plans,
            defender_policy,
            attack_policy,
            minimum_decision_tick,
            maximum_steps,
            public_digest,
            digest,
            {**descriptor, "schedule_sha256": digest},
        )


def _schedule_from_descriptor(
    value: Any,
    *,
    states: Sequence[G.CompetitionContinuationState],
) -> ProspectiveSchedule:
    if not isinstance(value, dict):
        raise ProspectiveWitnessError("prospective schedule is not an object")
    candidate_values = value.get("candidate_plans")
    if not isinstance(candidate_values, list) or len(candidate_values) != len(states):
        raise ProspectiveWitnessError("schedule candidate cardinality mismatch")
    try:
        source = _source_binding_from_descriptor(value["source"])
        candidates = tuple(
            _candidate_from_descriptor(state, descriptor)
            for state, descriptor in zip(states, candidate_values, strict=True)
        )
        schedule = ProspectiveSchedule.create(
            source,
            candidates,
            defender_seat=value["defender_seat"],
            defender_policy=_conveyor_from_manifest(
                value["defender_policy_manifest"]
            ),
            attack_policy=_attack_from_manifest(value["attack_policy_manifest"]),
            minimum_decision_tick=value["minimum_decision_tick"],
            maximum_steps=value["maximum_steps"],
        )
    except (KeyError, TypeError, ValueError) as error:
        raise ProspectiveWitnessError(
            "prospective schedule cannot be reconstructed"
        ) from error
    if dict(schedule.schedule_descriptor) != value:
        raise ProspectiveWitnessError("prospective schedule identity mismatch")
    return schedule


@dataclass(frozen=True)
class CoupledTransition:
    successors: tuple[G.CompetitionContinuationState, ...]
    current_public_match: bool
    next_public_match: bool


def couple_exact_transition(
    states: Sequence[G.CompetitionContinuationState],
    *,
    defender_seat: int,
    defender_action: Any,
    hostile_actions: Sequence[Any],
    game: G.ExactCompetitionContinuationGame | None = None,
) -> CoupledTransition:
    """One exhaustive-testable all-member coupling edge."""

    exact = G.ExactCompetitionContinuationGame() if game is None else game
    members = tuple(states)
    hostile = tuple(
        _action_array(value, name="hostile action") for value in hostile_actions
    )
    own = _action_array(defender_action, name="defender action")
    if defender_seat not in (0, 1) or not members or len(hostile) != len(members):
        raise ProspectiveWitnessError("coupled transition inputs are inconsistent")
    current_keys = tuple(
        exact.observation_key(exact.public_observation(state, defender_seat))
        for state in members
    )
    if len(set(current_keys)) != 1:
        return CoupledTransition((), False, False)
    successors = []
    for state, hostile_action in zip(members, hostile, strict=True):
        hostile_seat = 1 - defender_seat
        if not exact.is_legal(state, defender_seat, own) or not exact.is_legal(
            state, hostile_seat, hostile_action
        ):
            raise ProspectiveWitnessError("scheduled online action is illegal")
        pair = [None, None]
        pair[defender_seat] = own
        pair[hostile_seat] = hostile_action
        successors.append(exact.step(state, (pair[0], pair[1])))
    next_keys = tuple(
        exact.observation_key(exact.public_observation(state, defender_seat))
        for state in successors
    )
    return CoupledTransition(tuple(successors), True, len(set(next_keys)) == 1)


@dataclass(frozen=True)
class CollectedProspectiveGroup:
    schedule: ProspectiveSchedule
    defender_actions: tuple[np.ndarray, ...]
    hostile_action_tapes: tuple[tuple[np.ndarray, ...], ...]
    defender_public_history: tuple[Any, ...]
    verified_catalog: W.VerifiedWitnessCatalog
    horizon_results: tuple[Mapping[str, Any], ...]
    policy_witnesses: tuple[Mapping[str, Any], ...]
    selection_records: tuple[Mapping[str, Any], ...]
    decision_tick: int
    elapsed_seconds: float


@dataclass(frozen=True)
class ProspectiveAttempt:
    accepted: bool
    reason: str
    matched_prefix_steps: int
    candidate_count: int
    transition_count: int
    elapsed_seconds: float
    group: CollectedProspectiveGroup | None


def _support_for_candidates(
    candidates: Sequence[ProspectiveCandidatePlan],
) -> S.CertifiedSamplerSupport:
    unique: dict[str, ProspectiveCandidatePlan] = {}
    for candidate in candidates:
        unique.setdefault(W.state_payload_sha256(candidate.initial_state), candidate)
    return S.CertifiedSamplerSupport(
        tuple((value.initial_state, value.certificate) for value in unique.values())
    )


def _oracle(
    catalog: W.VerifiedWitnessCatalog,
    *,
    defender_seat: int,
    defenders: Sequence[Any],
    hostile_policy: FixedVisibleAttackPolicy,
    horizon: int,
) -> B.RecoverabilityResult:
    oracle = B.PublicInformationBoundedOracle(
        config=B.BoundedOracleConfig(
            horizon=horizon,
            max_transitions_per_certificate=100_000,
        ),
        game=G.ExactCompetitionContinuationGame(),
        information_sets=X.FullyObservedSingletonProvider(
            np.zeros((1, 21, 21), dtype=bool), horizon=horizon
        ),
        defender_policies=tuple(defenders),
        hostile_policies=(hostile_policy,),
    )
    return oracle.search_information_set(
        catalog.catalog.information_set(), defender_seat=defender_seat
    )


def _loss_precheck(
    states: Sequence[G.CompetitionContinuationState],
    histories: Sequence[Sequence[tuple[Any, ...]]],
    observations: Sequence[tuple[Any, Any]],
    schedule: ProspectiveSchedule,
    game: G.ExactCompetitionContinuationGame,
) -> bool:
    hostile_seat = 1 - schedule.defender_seat
    for defender in X.policy_family():
        loses = False
        for index, state in enumerate(states):
            defender_history = (
                *histories[index][schedule.defender_seat],
                observations[index][schedule.defender_seat],
            )
            hostile_history = (
                *histories[index][hostile_seat],
                observations[index][hostile_seat],
            )
            own = defender.action(defender_history, schedule.defender_seat)
            hostile = schedule.attack_policy.action(hostile_history, hostile_seat)
            if not game.is_legal(
                state, schedule.defender_seat, own
            ) or not game.is_legal(state, hostile_seat, hostile):
                continue
            pair = [None, None]
            pair[schedule.defender_seat] = own
            pair[hostile_seat] = hostile
            successor = game.step(state, (pair[0], pair[1]))
            loses = loses or game.winner(successor) == hostile_seat
        if not loses:
            return False
    return True


def _verified_at_prefix(
    schedule: ProspectiveSchedule,
    defender_actions: Sequence[np.ndarray],
    hostile_tapes: Sequence[Sequence[np.ndarray]],
    public_history: Sequence[Any],
) -> W.VerifiedWitnessCatalog:
    support = _support_for_candidates(schedule.candidates)
    return S.build_sampler_witness_catalog(
        tuple(
            W.HiddenTraceCandidate(candidate.initial_state, tuple(tape))
            for candidate, tape in zip(
                schedule.candidates, hostile_tapes, strict=True
            )
        ),
        defender_seat=schedule.defender_seat,
        defender_public_history=tuple(public_history),
        defender_actions=tuple(defender_actions),
        certified_support=support,
        game=G.ExactCompetitionContinuationGame(),
    )


def collect_prospective_group(
    schedule: ProspectiveSchedule,
    *,
    game: G.ExactCompetitionContinuationGame | None = None,
) -> ProspectiveAttempt:
    """Collect one all-or-nothing exact prospective group."""

    exact = G.ExactCompetitionContinuationGame() if game is None else game
    started = time.monotonic()
    states = [candidate.initial_state for candidate in schedule.candidates]
    histories: list[list[tuple[Any, ...]]] = [
        [(), ()] for _ in schedule.candidates
    ]
    public_history: list[Any] = []
    own_actions: list[np.ndarray] = []
    hostile_tapes: list[list[np.ndarray]] = [
        [] for _ in schedule.candidates
    ]
    selection_records: list[dict[str, Any]] = []
    transitions = 0
    for tick in range(schedule.maximum_steps + 1):
        observations = [
            tuple(exact.public_observation(state, seat) for seat in (0, 1))
            for state in states
        ]
        defender_keys = [
            exact.observation_key(value[schedule.defender_seat])
            for value in observations
        ]
        if len(set(defender_keys)) != 1:
            return ProspectiveAttempt(
                False,
                "scheduled_member_public_mismatch",
                len(public_history),
                len(states),
                transitions,
                time.monotonic() - started,
                None,
            )
        public_history.append(observations[0][schedule.defender_seat])
        public_digest = W.public_history_sha256(exact, public_history)
        if tick >= schedule.minimum_decision_tick and _loss_precheck(
            states, histories, observations, schedule, exact
        ):
            verified = _verified_at_prefix(
                schedule, own_actions, hostile_tapes, public_history
            )
            horizon_rows = []
            for horizon in range(1, 5):
                result = _oracle(
                    verified,
                    defender_seat=schedule.defender_seat,
                    defenders=X.policy_family(),
                    hostile_policy=schedule.attack_policy,
                    horizon=horizon,
                )
                horizon_rows.append(
                    {
                        "horizon": horizon,
                        "recoverable": result.recoverable,
                        "transitions": result.transitions,
                        "valid": result.valid,
                    }
                )
            policy_rows = []
            for defender in X.policy_family():
                result = _oracle(
                    verified,
                    defender_seat=schedule.defender_seat,
                    defenders=(defender,),
                    hostile_policy=schedule.attack_policy,
                    horizon=4,
                )
                policy_rows.append(
                    {
                        "defender_policy_id": defender.policy_id,
                        "recoverable": result.recoverable,
                        "transitions": result.transitions,
                        "valid": result.valid,
                    }
                )
            if all(
                row["valid"] and not row["recoverable"]
                for row in horizon_rows
            ) and all(
                row["valid"] and not row["recoverable"]
                for row in policy_rows
            ):
                group = CollectedProspectiveGroup(
                    schedule=schedule,
                    defender_actions=tuple(own_actions),
                    hostile_action_tapes=tuple(tuple(value) for value in hostile_tapes),
                    defender_public_history=tuple(public_history),
                    verified_catalog=verified,
                    horizon_results=tuple(horizon_rows),
                    policy_witnesses=tuple(policy_rows),
                    selection_records=tuple(selection_records),
                    decision_tick=tick,
                    elapsed_seconds=time.monotonic() - started,
                )
                return ProspectiveAttempt(
                    True,
                    "exact_public_match_and_u0",
                    len(public_history),
                    len(states),
                    transitions,
                    group.elapsed_seconds,
                    group,
                )
        if tick == schedule.maximum_steps:
            break
        own = _action_array(
            schedule.defender_policy.action(
                tuple(public_history), schedule.defender_seat
            ),
            name="online defender action",
        )
        hostile = tuple(
            candidate.action(tick, public_digest)
            for candidate in schedule.candidates
        )
        action_descriptor = {
            "candidate_ids": [value.candidate_id for value in schedule.candidates],
            "defender_action_sha256": CF.array_payload_sha256(
                {"action": own}
            ),
            "hostile_action_sha256": [
                CF.array_payload_sha256({"action": value}) for value in hostile
            ],
            "public_prefix_sha256": public_digest,
            "schedule_sha256": schedule.schedule_sha256,
            "tick": tick,
        }
        selection_records.append(
            {
                **action_descriptor,
                "selection_sha256": CF.sha256_bytes(
                    SELECTION_DOMAIN + CF.canonical_json(action_descriptor)
                ),
            }
        )
        coupled = couple_exact_transition(
            states,
            defender_seat=schedule.defender_seat,
            defender_action=own,
            hostile_actions=hostile,
            game=exact,
        )
        if not coupled.current_public_match or not coupled.next_public_match:
            return ProspectiveAttempt(
                False,
                "scheduled_member_next_public_mismatch",
                len(public_history),
                len(states),
                transitions + len(states),
                time.monotonic() - started,
                None,
            )
        for index, observation_pair in enumerate(observations):
            for seat in (0, 1):
                histories[index][seat] = (
                    *histories[index][seat],
                    observation_pair[seat],
                )
        own_actions.append(own)
        for tape, action in zip(hostile_tapes, hostile, strict=True):
            tape.append(action)
        states = list(coupled.successors)
        transitions += len(states)
    return ProspectiveAttempt(
        False,
        "maximum_steps_without_u0",
        len(public_history),
        len(states),
        transitions,
        time.monotonic() - started,
        None,
    )


def _shortest_path(
    passable: np.ndarray,
    start: tuple[int, int],
    goal: tuple[int, int],
    *,
    blocked: frozenset[tuple[int, int]] = frozenset(),
) -> tuple[tuple[int, int], ...] | None:
    queue = deque([start])
    previous: dict[tuple[int, int], tuple[int, int] | None] = {start: None}
    while queue:
        current = queue.popleft()
        if current == goal:
            path = []
            while current is not None:
                path.append(current)
                current = previous[current]
            return tuple(reversed(path))
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            candidate = current[0] + dr, current[1] + dc
            if (
                0 <= candidate[0] < passable.shape[0]
                and 0 <= candidate[1] < passable.shape[1]
                and passable[candidate]
                and candidate not in blocked
                and candidate not in previous
            ):
                previous[candidate] = current
                queue.append(candidate)
    return None


def _drain_path(
    passable: np.ndarray,
    general: tuple[int, int],
    hostile_target: tuple[int, int],
) -> tuple[tuple[int, int], ...] | None:
    def visit(path: list[tuple[int, int]]) -> tuple[tuple[int, int], ...] | None:
        if len(path) == 6:
            return tuple(path)
        current = path[-1]
        neighbors = []
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            candidate = current[0] + dr, current[1] + dc
            if (
                0 <= candidate[0] < passable.shape[0]
                and 0 <= candidate[1] < passable.shape[1]
                and passable[candidate]
                and candidate != hostile_target
                and candidate not in path
            ):
                neighbors.append(candidate)
        neighbors.sort(
            key=lambda cell: (
                -abs(cell[0] - hostile_target[0])
                - abs(cell[1] - hostile_target[1]),
                cell,
            )
        )
        for candidate in neighbors:
            result = visit([*path, candidate])
            if result is not None:
                return result
        return None

    return visit([general])


def _diamond_routes(
    passable: np.ndarray,
    hostile_general: tuple[int, int],
    target: tuple[int, int],
    defender_land: tuple[tuple[int, int], ...],
) -> tuple[tuple[tuple[int, int], ...], tuple[tuple[int, int], ...]] | None:
    blocked = frozenset(defender_land) - {target}
    choices = []
    for row, column in np.ndindex(passable.shape):
        start = row, column
        if not passable[start] or start in blocked:
            continue
        for dr, dc in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
            convergence = row + dr, column + dc
            first_mid = row + dr, column
            second_mid = row, column + dc
            cells = convergence, first_mid, second_mid
            if any(
                not (
                    0 <= cell[0] < passable.shape[0]
                    and 0 <= cell[1] < passable.shape[1]
                )
                or not passable[cell]
                or cell in blocked
                for cell in cells
            ):
                continue
            if any(
                max(abs(mid[0] - own[0]), abs(mid[1] - own[1])) <= 1
                for mid in (first_mid, second_mid)
                for own in defender_land
            ):
                continue
            prefix = _shortest_path(
                passable,
                hostile_general,
                start,
                blocked=blocked | frozenset(cells),
            )
            suffix = _shortest_path(
                passable,
                convergence,
                target,
                blocked=blocked | {start, first_mid, second_mid},
            )
            if prefix is None or suffix is None:
                continue
            left = (*prefix, first_mid, *suffix)
            right = (*prefix, second_mid, *suffix)
            if len(set(left)) != len(left) or len(set(right)) != len(right):
                continue
            choices.append((len(left), left, right))
    if not choices:
        return None
    _, left, right = min(
        choices, key=lambda value: (value[0], value[1], value[2])
    )
    return left, right


def generated_competition_fixture(
    seed: int, *, height: int = 18, width: int = 18
) -> tuple[G.CompetitionContinuationState, S.SamplerSupportCertificate]:
    """Materialize one exact board and its ideal-sampler support certificate."""

    config = S.COMPETITION_CONFIG
    if (
        type(seed) is not int
        or seed < 0
        or type(height) is not int
        or type(width) is not int
        or not config.min_height <= height <= config.max_height
        or not config.min_width <= width <= config.max_width
    ):
        raise ProspectiveWitnessError("competition fixture seed/dimensions are invalid")
    env = GeneralsEnv(mode="competition", pool_size=16)
    key = jax.random.PRNGKey(seed)
    keys = jax.random.split(key, 14)
    area = height * width
    number_castles = int(
        jax.random.randint(
            keys[0], (), env.num_castles_range[0], env.num_castles_range[1] + 1
        )
    )
    minimum_mountains = math.floor(env.mountain_density_range[0] * area)
    maximum_mountains = math.floor(env.mountain_density_range[1] * area)
    number_mountains = int(
        jax.random.randint(
            keys[1], (), minimum_mountains, maximum_mountains + 1
        )
    )
    maximum_slots = min(
        area, max(1, math.ceil(env.mountain_density_range[1] * area))
    )
    _, mountain_indices = jax.lax.top_k(
        jax.random.gumbel(keys[8], shape=(area,)), maximum_slots
    )
    mountain_indices = np.asarray(mountain_indices)
    mountain_mask = np.zeros(area, dtype=bool)
    mountain_mask[mountain_indices[:number_mountains]] = True
    mountain_mask = mountain_mask.reshape(height, width)
    castle_scores = np.where(
        mountain_mask.reshape(-1),
        np.asarray(jax.random.gumbel(keys[9], shape=(area,))),
        -np.inf,
    )
    _, castle_indices = jax.lax.top_k(
        jnp.asarray(castle_scores), min(20, area)
    )
    castle_indices = np.asarray(castle_indices)
    castle_mask = np.zeros(area, dtype=bool)
    castle_mask[castle_indices[:number_castles]] = True
    castle_mask = castle_mask.reshape(height, width)
    passable = ~mountain_mask | castle_mask
    near_castle = castle_mask.copy()
    for _ in range(6):
        near_castle = (
            np.asarray(core_grid._dilate4(jnp.asarray(near_castle))) & passable
        )
    logits = np.where(passable, np.where(near_castle, 20.0, 0.0), -np.inf)
    _, candidates = jax.lax.top_k(
        jnp.asarray(logits.reshape(-1))
        + jax.random.gumbel(keys[2], shape=(area,)),
        core_grid.SPAWN_CANDIDATES,
    )
    ordered_candidates = tuple(
        (int(index) // width, int(index) % width)
        for index in np.asarray(candidates)
    )
    castles = tuple(
        sorted(
            tuple(int(value) for value in row)
            for row in np.argwhere(castle_mask)
        )
    )
    state = env._make_single_state_fixed(key, height, width)
    continuation = G.CompetitionContinuationState(state, False, -1)
    certificate = S.SamplerSupportCertificate(castles, ordered_candidates)
    try:
        S.validate_sampler_support(continuation, certificate)
    except S.SamplerSupportError as error:
        raise ProspectiveWitnessError(
            "exact generated fixture lacks its sampler-support proof"
        ) from error
    return continuation, certificate


def build_diamond_threat_schedule(
    source: SourceGroupBinding,
    initial_state: G.CompetitionContinuationState,
    certificate: S.SamplerSupportCertificate,
    *,
    defender_seat: int = 0,
) -> ProspectiveSchedule:
    """Build the deterministic two-route prospective schedule used by the pilot."""

    if defender_seat != 0:
        raise ProspectiveWitnessError(
            "engineering diamond builder currently binds seat zero"
        )
    truth = S._initial_truth(initial_state, S.COMPETITION_CONFIG)
    height, width = int(truth["height"]), int(truth["width"])
    passable = ~np.asarray(truth["mountains"][:height, :width], dtype=bool)
    defender_general, hostile_general = (
        tuple(int(item) for item in row) for row in truth["positions"]
    )
    targets = []
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        target = defender_general[0] + dr, defender_general[1] + dc
        if (
            0 <= target[0] < height
            and 0 <= target[1] < width
            and passable[target]
        ):
            targets.append(target)
    for target in sorted(targets):
        drain = _drain_path(passable, defender_general, target)
        if drain is None:
            continue
        routes = _diamond_routes(passable, hostile_general, target, drain)
        if routes is None:
            continue
        wait_steps = max(100, 2 * len(routes[0]) + 24)
        candidates = tuple(
            ProspectiveCandidatePlan.create(
                initial_state, certificate, route, wait_steps=wait_steps
            )
            for route in routes
        )
        minimum = wait_steps + len(routes[0]) - 1
        return ProspectiveSchedule.create(
            source,
            candidates,
            defender_seat=defender_seat,
            defender_policy=ConveyorPublicPolicy.create(drain),
            attack_policy=FixedVisibleAttackPolicy.create(
                target, defender_general
            ),
            minimum_decision_tick=minimum,
            maximum_steps=minimum + 8,
        )
    raise ProspectiveWitnessError("initial board lacks a deterministic diamond threat")


def _initial_arrays(
    candidates: Sequence[ProspectiveCandidatePlan],
) -> dict[str, np.ndarray]:
    names = tuple(W._state_arrays(candidates[0].initial_state))
    return {
        f"initial_{name}": np.stack(
            [W._state_arrays(candidate.initial_state)[name] for candidate in candidates]
        )
        for name in names
    }


def _group_metadata(group: CollectedProspectiveGroup) -> dict[str, Any]:
    hostile = np.stack(
        [np.stack(value) for value in group.hostile_action_tapes]
    )
    own = np.stack(group.defender_actions)
    selection_root = _sha(list(group.selection_records))
    unsigned = {
        "attack_policy_manifest": dict(group.schedule.attack_policy.policy_manifest),
        "candidate_plans": [
            candidate.descriptor() for candidate in group.schedule.candidates
        ],
        "candidate_source_sha256": group.verified_catalog.candidate_source_sha256,
        "catalog_binding_sha256": group.verified_catalog.catalog_binding_sha256,
        "catalog_sha256": group.verified_catalog.catalog.catalog_sha256,
        "decision_tick": group.decision_tick,
        "defender_action_payload_sha256": CF.array_payload_sha256(
            {"actions": own}
        ),
        "defender_policy_manifest": dict(
            group.schedule.defender_policy.policy_manifest
        ),
        "defender_public_history_sha256": (
            group.verified_catalog.defender_public_history_sha256
        ),
        "defender_seat": group.schedule.defender_seat,
        "engineering_nonadmissible": True,
        "format": FORMAT,
        "horizon_results": list(group.horizon_results),
        "hostile_action_payload_sha256": CF.array_payload_sha256(
            {"actions": hostile}
        ),
        "policy_witnesses": list(group.policy_witnesses),
        "production_board_materialization_claimed": False,
        "schedule": dict(group.schedule.schedule_descriptor),
        "selection_record_count": len(group.selection_records),
        "selection_record_root_sha256": selection_root,
        "selection_records": list(group.selection_records),
        "source": group.schedule.source.descriptor(),
        "source_sha256": _sources(),
        "version": VERSION,
    }
    return {**unsigned, "group_sha256": _sha(unsigned)}


def group_archive_arrays(group: CollectedProspectiveGroup) -> dict[str, np.ndarray]:
    metadata = _group_metadata(group)
    arrays = {
        **_initial_arrays(group.schedule.candidates),
        "defender_actions": np.stack(group.defender_actions),
        "hostile_actions": np.stack(
            [np.stack(value) for value in group.hostile_action_tapes]
        ),
        METADATA_MEMBER: CF.metadata_array(metadata),
    }
    return arrays


def _reconstruct_initial_states(
    arrays: Mapping[str, np.ndarray], candidate_count: int
) -> tuple[G.CompetitionContinuationState, ...]:
    fields = (
        "armies",
        "ownership",
        "ownership_neutral",
        "generals",
        "castles",
        "mountains",
        "passable",
        "general_positions",
        "grid_dims",
        "time",
        "winner",
    )
    for name in (*fields, "terminal", "terminal_winner"):
        value = np.asarray(arrays.get(f"initial_{name}"))
        if value.shape[0] != candidate_count:
            raise ProspectiveWitnessError("initial state archive cardinality mismatch")
    result = []
    for index in range(candidate_count):
        state = core_game.GameState(
            *(jnp.asarray(arrays[f"initial_{name}"][index]) for name in fields),
            pool_idx=jnp.asarray(0, dtype=jnp.int32),
        )
        result.append(
            G.CompetitionContinuationState(
                state,
                bool(arrays["initial_terminal"][index]),
                int(arrays["initial_terminal_winner"][index]),
            )
        )
    return tuple(result)


def validate_group_archive(
    path: Path | str,
    *,
    expected_source_binding_sha256: str | None = None,
) -> dict[str, Any]:
    """Authenticate source, schedule, replay, and every stored U=0 claim."""

    arrays = CF.load_archive(path)
    if METADATA_MEMBER not in arrays:
        raise ProspectiveWitnessError("prospective archive lacks metadata")
    metadata = CF.decode_metadata(arrays[METADATA_MEMBER])
    if not isinstance(metadata, dict):
        raise ProspectiveWitnessError("prospective metadata is not an object")
    unsigned = {
        name: value for name, value in metadata.items() if name != "group_sha256"
    }
    candidates = metadata.get("candidate_plans")
    if (
        metadata.get("format") != FORMAT
        or metadata.get("version") != VERSION
        or metadata.get("engineering_nonadmissible") is not True
        or metadata.get("production_board_materialization_claimed") is not False
        or metadata.get("group_sha256") != _sha(unsigned)
        or metadata.get("source_sha256") != _sources()
        or not isinstance(candidates, list)
        or len(candidates) < 2
    ):
        raise ProspectiveWitnessError("prospective group metadata identity mismatch")
    count = len(candidates)
    own = np.asarray(arrays.get("defender_actions"))
    hostile = np.asarray(arrays.get("hostile_actions"))
    if (
        own.ndim != 2
        or own.shape[1:] != (5,)
        or hostile.shape != (count, len(own), 5)
    ):
        raise ProspectiveWitnessError("prospective action tape ABI mismatch")
    if metadata["defender_action_payload_sha256"] != CF.array_payload_sha256(
        {"actions": own}
    ) or metadata["hostile_action_payload_sha256"] != CF.array_payload_sha256(
        {"actions": hostile}
    ):
        raise ProspectiveWitnessError("prospective action tape digest mismatch")
    states = _reconstruct_initial_states(arrays, count)
    schedule = _schedule_from_descriptor(metadata.get("schedule"), states=states)
    source = _validate_source_binding_descriptor(metadata.get("source"))
    if (
        source != schedule.source.descriptor()
        or candidates
        != [candidate.descriptor() for candidate in schedule.candidates]
        or metadata.get("defender_policy_manifest")
        != schedule.defender_policy.policy_manifest
        or metadata.get("attack_policy_manifest")
        != schedule.attack_policy.policy_manifest
        or (
            expected_source_binding_sha256 is not None
            and source.get("binding_sha256")
            != expected_source_binding_sha256
        )
    ):
        raise ProspectiveWitnessError("source/schedule cross-identity mismatch")
    exact = G.ExactCompetitionContinuationGame()
    defender_seat = schedule.defender_seat
    replay_states = list(states)
    histories: list[list[tuple[Any, ...]]] = [
        [(), ()] for _ in schedule.candidates
    ]
    public_history: list[Any] = []
    selection_rows: list[dict[str, Any]] = []
    schedule_sha = schedule.schedule_sha256
    candidate_ids = [value.candidate_id for value in schedule.candidates]
    final_observations: list[tuple[Any, Any]] | None = None
    for tick in range(len(own) + 1):
        observations = [
            tuple(exact.public_observation(state, seat) for seat in (0, 1))
            for state in replay_states
        ]
        if (
            len(
                {
                    exact.observation_key(value[defender_seat])
                    for value in observations
                }
            )
            != 1
        ):
            raise ProspectiveWitnessError("archive replay loses shared public history")
        public_history.append(observations[0][defender_seat])
        if tick == len(own):
            final_observations = observations
            break
        public_digest = W.public_history_sha256(exact, public_history)
        expected_own = schedule.defender_policy.action(
            tuple(public_history), defender_seat
        )
        expected_hostile = tuple(
            candidate.action(tick, public_digest)
            for candidate in schedule.candidates
        )
        if not np.array_equal(own[tick], expected_own) or any(
            not np.array_equal(hostile[index, tick], action)
            for index, action in enumerate(expected_hostile)
        ):
            raise ProspectiveWitnessError(
                "archive action differs from online public-prefix schedule"
            )
        action_descriptor = {
            "candidate_ids": candidate_ids,
            "defender_action_sha256": CF.array_payload_sha256(
                {"action": own[tick]}
            ),
            "hostile_action_sha256": [
                CF.array_payload_sha256({"action": hostile[index, tick]})
                for index in range(count)
            ],
            "public_prefix_sha256": public_digest,
            "schedule_sha256": schedule_sha,
            "tick": tick,
        }
        selection_rows.append(
            {
                **action_descriptor,
                "selection_sha256": CF.sha256_bytes(
                    SELECTION_DOMAIN + CF.canonical_json(action_descriptor)
                ),
            }
        )
        coupled = couple_exact_transition(
            replay_states,
            defender_seat=defender_seat,
            defender_action=own[tick],
            hostile_actions=hostile[:, tick],
            game=exact,
        )
        if not coupled.next_public_match:
            raise ProspectiveWitnessError("archive replay coupling mismatch")
        for index, pair in enumerate(observations):
            for seat in (0, 1):
                histories[index][seat] = (*histories[index][seat], pair[seat])
        replay_states = list(coupled.successors)
    if (
        metadata.get("decision_tick") != len(own)
        or not (
            schedule.minimum_decision_tick
            <= len(own)
            <= schedule.maximum_steps
        )
        or metadata["selection_records"] != selection_rows
        or metadata["selection_record_count"] != len(selection_rows)
        or metadata["selection_record_root_sha256"] != _sha(selection_rows)
        or metadata["defender_public_history_sha256"]
        != W.public_history_sha256(exact, public_history)
    ):
        raise ProspectiveWitnessError("public prefix/selection binding mismatch")
    unique: dict[
        str, tuple[G.CompetitionContinuationState, S.SamplerSupportCertificate]
    ] = {}
    for candidate in schedule.candidates:
        unique.setdefault(
            W.state_payload_sha256(candidate.initial_state),
            (candidate.initial_state, candidate.certificate),
        )
    support = S.CertifiedSamplerSupport(tuple(unique.values()))
    verified = S.build_sampler_witness_catalog(
        tuple(
            W.HiddenTraceCandidate(state, tuple(hostile[index]))
            for index, state in enumerate(states)
        ),
        defender_seat=defender_seat,
        defender_public_history=public_history,
        defender_actions=own,
        certified_support=support,
        game=exact,
    )
    if (
        verified.catalog_binding_sha256 != metadata["catalog_binding_sha256"]
        or verified.catalog.catalog_sha256 != metadata["catalog_sha256"]
        or verified.candidate_source_sha256 != metadata["candidate_source_sha256"]
    ):
        raise ProspectiveWitnessError("verified catalog identity mismatch")
    if final_observations is None or not _loss_precheck(
        replay_states, histories, final_observations, schedule, exact
    ):
        raise ProspectiveWitnessError("archive final prefix lacks its U=0 precheck")
    try:
        horizon_rows = []
        for horizon in range(1, 5):
            result = _oracle(
                verified,
                defender_seat=defender_seat,
                defenders=X.policy_family(),
                hostile_policy=schedule.attack_policy,
                horizon=horizon,
            )
            horizon_rows.append(
                {
                    "horizon": horizon,
                    "recoverable": result.recoverable,
                    "transitions": result.transitions,
                    "valid": result.valid,
                }
            )
        policy_rows = []
        for defender in X.policy_family():
            result = _oracle(
                verified,
                defender_seat=defender_seat,
                defenders=(defender,),
                hostile_policy=schedule.attack_policy,
                horizon=4,
            )
            policy_rows.append(
                {
                    "defender_policy_id": defender.policy_id,
                    "recoverable": result.recoverable,
                    "transitions": result.transitions,
                    "valid": result.valid,
                }
            )
    except B.BoundedOracleError as error:
        raise ProspectiveWitnessError(
            "archive U=0 oracle recomputation failed"
        ) from error
    if (
        metadata.get("horizon_results") != horizon_rows
        or metadata.get("policy_witnesses") != policy_rows
        or not all(row["valid"] and not row["recoverable"] for row in horizon_rows)
        or not all(row["valid"] and not row["recoverable"] for row in policy_rows)
    ):
        raise ProspectiveWitnessError(
            "archive U=0 claim differs from exact recomputation"
        )
    return {
        "archive_payload_sha256": CF.array_payload_sha256(arrays),
        "candidate_count": count,
        "decision_tick": len(own),
        "group_sha256": metadata["group_sha256"],
        "metadata": metadata,
    }


def write_group_atomic(
    path: Path | str,
    group: CollectedProspectiveGroup,
    *,
    resume: bool = False,
) -> dict[str, Any]:
    destination = Path(path)
    expected = _group_metadata(group)
    if destination.exists():
        if not resume:
            raise ProspectiveWitnessError("prospective group archive already exists")
        authenticated = validate_group_archive(
            destination,
            expected_source_binding_sha256=group.schedule.source.binding_sha256,
        )
        if authenticated["group_sha256"] != expected["group_sha256"]:
            raise ProspectiveWitnessError("resume prospective group identity changed")
        return {
            "bytes": destination.stat().st_size,
            "path": destination.name,
            "payload_sha256": authenticated["archive_payload_sha256"],
            "sha256": CF.file_sha256(destination),
        }
    attestation = CF.write_archive_atomic(
        destination, group_archive_arrays(group), compress=True
    )
    authenticated = validate_group_archive(
        destination,
        expected_source_binding_sha256=group.schedule.source.binding_sha256,
    )
    if authenticated["group_sha256"] != expected["group_sha256"]:
        raise ProspectiveWitnessError("published prospective group identity changed")
    return attestation


__all__ = [
    "ATTACK_FORMAT",
    "CONVEYOR_FORMAT",
    "CollectedProspectiveGroup",
    "ConveyorPublicPolicy",
    "CoupledTransition",
    "FORMAT",
    "FixedVisibleAttackPolicy",
    "ProspectiveAttempt",
    "ProspectiveCandidatePlan",
    "ProspectiveSchedule",
    "ProspectiveWitnessError",
    "SourceGroupBinding",
    "VERSION",
    "build_diamond_threat_schedule",
    "collect_prospective_group",
    "couple_exact_transition",
    "generated_competition_fixture",
    "group_archive_arrays",
    "validate_group_archive",
    "write_group_atomic",
]
