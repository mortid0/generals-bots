"""Sound lower/upper algebra for incomplete public information sets.

This module is deliberately not a production corpus oracle.  It freezes the
only sound way to use a tractable hidden-state abstraction while the exact
public information set is not enumerated:

* solve an over-approximation to obtain a lower bound on robust survival;
* solve an authenticated consistent witness subset to obtain an upper bound;
* emit an existing binary certificate only when both bounds are valid and
  equal.

A false lower bound means "not certified by the over-approximation", not
"unrecoverable".  A true upper bound means "not disproved by the witnesses",
not "recoverable".  Treating either one alone as a complete binary target is a
contract error.  A future total provider must construct both catalogs from the
defender's public history, bind their canonical identities, and prove
``witnesses subset actual information set subset over-approximation``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from training.lg45 import corpus_format as CF
from training.lg45 import corpus_v2_bounded_oracle as B


FORMAT = "lg45-recoverability-information-envelope"
VERSION = 1
CONTRACT_FORMAT = "lg45-recoverability-interval-contract"
CONTRACT_VERSION = 1


class RecoverabilityIntervalError(ValueError):
    """An interval catalog, proof contract, or bound is inconsistent."""


@dataclass(frozen=True)
class ScenarioRecord:
    """Canonical provider identity paired with one exact hidden scenario."""

    scenario_sha256: str
    scenario: B.HiddenScenario

    def __post_init__(self) -> None:
        if (
            not isinstance(self.scenario_sha256, str)
            or CF.SHA256_RE.fullmatch(self.scenario_sha256) is None
            or not isinstance(self.scenario, B.HiddenScenario)
        ):
            raise RecoverabilityIntervalError("scenario record identity is invalid")


@dataclass(frozen=True)
class ScenarioCatalog:
    """Ordered exact-scenario catalog with a deterministic identity root."""

    records: tuple[ScenarioRecord, ...]
    catalog_kind: str

    def __post_init__(self) -> None:
        if self.catalog_kind not in ("complete-overapprox", "consistent-witness"):
            raise RecoverabilityIntervalError("scenario catalog kind is invalid")
        if self.catalog_kind == "complete-overapprox" and not self.records:
            raise RecoverabilityIntervalError("over-approximation cannot be empty")
        identifiers = [record.scenario_sha256 for record in self.records]
        if len(set(identifiers)) != len(identifiers):
            raise RecoverabilityIntervalError("scenario catalog IDs are not unique")

    @property
    def catalog_sha256(self) -> str:
        return CF.sha256_bytes(
            CF.canonical_json(
                {
                    "catalog_kind": self.catalog_kind,
                    "scenario_sha256": [
                        record.scenario_sha256 for record in self.records
                    ],
                }
            )
        )

    def information_set(self) -> B.PublicInformationSet:
        if not self.records:
            raise RecoverabilityIntervalError(
                "an empty witness catalog has no search information set"
            )
        return B.PublicInformationSet(
            tuple(record.scenario for record in self.records),
            certificate_mode=(
                "enumerated-complete-overapprox"
                if self.catalog_kind == "complete-overapprox"
                else "enumerated-consistent-witness"
            ),
        )


@dataclass(frozen=True)
class InformationEnvelope:
    """Mechanically bound catalogs satisfying the provider's subset claim."""

    overapprox: ScenarioCatalog
    witnesses: ScenarioCatalog

    def __post_init__(self) -> None:
        if self.overapprox.catalog_kind != "complete-overapprox":
            raise RecoverabilityIntervalError("envelope overapprox kind mismatch")
        if self.witnesses.catalog_kind != "consistent-witness":
            raise RecoverabilityIntervalError("envelope witness kind mismatch")
        over = {
            record.scenario_sha256: record.scenario
            for record in self.overapprox.records
        }
        for record in self.witnesses.records:
            if (
                record.scenario_sha256 not in over
                or over[record.scenario_sha256] is not record.scenario
            ):
                raise RecoverabilityIntervalError(
                    "witness catalog is not an exact subset of the overapprox catalog"
                )

    @property
    def envelope_sha256(self) -> str:
        return CF.sha256_bytes(
            CF.canonical_json(
                {
                    "format": FORMAT,
                    "overapprox_catalog_sha256": self.overapprox.catalog_sha256,
                    "version": VERSION,
                    "witness_catalog_sha256": self.witnesses.catalog_sha256,
                }
            )
        )


@dataclass(frozen=True)
class RecoverabilityInterval:
    """Sound Boolean interval plus exact search validity/cost evidence."""

    lower_recoverable: bool
    lower_valid: bool
    upper_recoverable: bool
    upper_valid: bool
    lower_transitions: int
    upper_transitions: int
    envelope_sha256: str

    def __post_init__(self) -> None:
        boolean_names = (
            "lower_recoverable",
            "lower_valid",
            "upper_recoverable",
            "upper_valid",
        )
        if any(type(getattr(self, name)) is not bool for name in boolean_names):
            raise RecoverabilityIntervalError("interval flags must be Boolean")
        if (
            type(self.lower_transitions) is not int
            or type(self.upper_transitions) is not int
            or self.lower_transitions < 0
            or self.upper_transitions < 0
        ):
            raise RecoverabilityIntervalError("interval transition counts are invalid")
        if CF.SHA256_RE.fullmatch(self.envelope_sha256) is None:
            raise RecoverabilityIntervalError("interval envelope digest is invalid")
        if self.lower_valid and self.upper_valid and (
            self.lower_recoverable and not self.upper_recoverable
        ):
            raise RecoverabilityIntervalError(
                "lower bound exceeds upper bound; provider subset proof is broken"
            )

    @property
    def binary_valid(self) -> bool:
        return (
            self.lower_valid
            and self.upper_valid
            and self.lower_recoverable == self.upper_recoverable
        )

    def binary_certificate(self) -> tuple[bool, bool]:
        """Return ``(recoverable, valid)`` for the existing ABI, fail closed."""

        if not self.binary_valid:
            return False, False
        return self.lower_recoverable, True


def _normalize_search(result: B.SearchResult, *, lower: bool) -> tuple[bool, bool]:
    if not isinstance(result, B.SearchResult):
        raise RecoverabilityIntervalError("bounded oracle returned the wrong result type")
    if result.valid:
        return bool(result.recoverable), True
    # Invalid lower searches know nothing beyond False <= R. Invalid upper
    # searches know nothing beyond R <= True.
    return (False if lower else True), False


def solve_interval(
    oracle: B.PublicInformationBoundedOracle,
    envelope: InformationEnvelope,
    *,
    defender_seat: int,
) -> RecoverabilityInterval:
    """Solve sound bounds for one public decision point.

    The provider proof obligation is external but explicit: every actual
    public-consistent state must occur in ``overapprox`` and every ``witness``
    must be actual-consistent.  Catalog subset identity is checked here.
    """

    if not isinstance(oracle, B.PublicInformationBoundedOracle):
        raise RecoverabilityIntervalError("interval solver requires the exact bounded oracle")
    if not isinstance(envelope, InformationEnvelope):
        raise RecoverabilityIntervalError("interval solver requires an information envelope")
    lower_result = oracle.search_information_set(
        envelope.overapprox.information_set(), defender_seat=defender_seat
    )
    lower, lower_valid = _normalize_search(lower_result, lower=True)
    if envelope.witnesses.records:
        upper_result = oracle.search_information_set(
            envelope.witnesses.information_set(), defender_seat=defender_seat
        )
        upper, upper_valid = _normalize_search(upper_result, lower=False)
        upper_transitions = upper_result.transitions
    else:
        # The empty witness set disproves nothing; R <= True is a valid
        # vacuous upper bound and requires no simulation.
        upper, upper_valid, upper_transitions = True, True, 0
    return RecoverabilityInterval(
        lower_recoverable=lower,
        lower_valid=lower_valid,
        upper_recoverable=upper,
        upper_valid=upper_valid,
        lower_transitions=lower_result.transitions,
        upper_transitions=upper_transitions,
        envelope_sha256=envelope.envelope_sha256,
    )


def build_interval_contract(
    *,
    oracle_manifest: Mapping[str, Any],
    provider_manifest: Mapping[str, Any],
) -> dict[str, Any]:
    """Bind the proof obligations that a future total provider must meet."""

    if not isinstance(oracle_manifest, Mapping) or not isinstance(
        provider_manifest, Mapping
    ):
        raise RecoverabilityIntervalError("interval manifests must be objects")
    for value, label in (
        (oracle_manifest, "oracle"),
        (provider_manifest, "provider"),
    ):
        unsigned = {
            name: item for name, item in value.items() if name != "manifest_sha256"
        }
        if value.get("manifest_sha256") != CF.sha256_bytes(CF.canonical_json(unsigned)):
            raise RecoverabilityIntervalError(f"{label} manifest digest mismatch")
    required_provider = {
        "actual_information_subset_of_overapprox": True,
        "canonical_scenario_identity": True,
        "catalogs_derived_from_public_history_only": True,
        "returns_envelope_for_every_public_state": True,
        "witness_subset_of_actual_information": True,
    }
    if any(provider_manifest.get(name) is not expected for name, expected in required_provider.items()):
        raise RecoverabilityIntervalError("provider manifest lacks a total subset proof obligation")
    source = CF.file_sha256(Path(__file__).resolve())
    descriptor = {
        "admission_semantics": (
            "existing binary recoverability is valid only when lower and upper "
            "searches are valid and equal; ambiguity remains invalid"
        ),
        "format": CONTRACT_FORMAT,
        "interval_source_sha256": source,
        "lower_bound": "robust survival over complete adversarial overapproximation",
        "oracle_manifest_sha256": oracle_manifest["manifest_sha256"],
        "provider_manifest_sha256": provider_manifest["manifest_sha256"],
        "quantifier_order": "exists-defender-forall-hostile-forall-hidden",
        "upper_bound": "robust survival over authenticated actual-consistent witnesses",
        "version": CONTRACT_VERSION,
    }
    return {
        **descriptor,
        "contract_sha256": CF.sha256_bytes(CF.canonical_json(descriptor)),
    }


__all__ = [
    "CONTRACT_FORMAT",
    "CONTRACT_VERSION",
    "FORMAT",
    "InformationEnvelope",
    "RecoverabilityInterval",
    "RecoverabilityIntervalError",
    "ScenarioCatalog",
    "ScenarioRecord",
    "VERSION",
    "build_interval_contract",
    "solve_interval",
]
