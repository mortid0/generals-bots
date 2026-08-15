"""Version-4 recoverability intervals for incomplete public information.

The production target is an interval, never an inferred binary label.  At one
public decision point let ``W`` be authenticated actual-consistent witnesses,
``I`` the actual public information set, and ``O`` a complete adversarial
over-approximation.  A provider proves ``W subset I subset O`` and bounded
search records

``L = R(O) <= R(I) <= R(W) = U``.

An exhausted/invalid lower search is normalized to zero and an
exhausted/invalid upper search to one.  Those values are uninformative but
sound.  Failed inclusion verification is different: it invalidates proof
integrity and can never be waived by a utility threshold.

This module is NumPy-only.  It defines canonical proof/search/journal
identities, complete-episode suffix reduction with bottom ``-1``, and a
reference interval ordinal loss.  It deliberately does not enumerate hidden
states or run an oracle.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Mapping, Sequence

import numpy as np

from training.lg45 import corpus_format as CF


FORMAT = "lg45-recoverability-interval"
VERSION = 4
CONTRACT_FORMAT = "lg45-recoverability-interval-contract"
CONTRACT_VERSION = 4
JOURNAL_FORMAT = "lg45-recoverability-proof-journal"
JOURNAL_VERSION = 4
BOTTOM = -1

_IDENTIFIER_RE = re.compile(r"^[a-z0-9][a-z0-9._-]*:[0-9a-f]{64}$")
_INCLUSION_RELATIONS = (
    "witness-subset-actual",
    "actual-subset-overapprox",
)
_BOUNDS = ("lower", "upper")
_INCLUSION_DOMAIN = b"generals-bots-lg45-recoverability-inclusion-v4\0"
_SEARCH_DOMAIN = b"generals-bots-lg45-recoverability-search-v4\0"
_ENTRY_DOMAIN = b"generals-bots-lg45-recoverability-proof-entry-v4\0"
_JOURNAL_DOMAIN = b"generals-bots-lg45-recoverability-proof-journal-v4\0"
_CONTRACT_DOMAIN = b"generals-bots-lg45-recoverability-contract-v4\0"


class RecoverabilityIntervalV4Error(ValueError):
    """A v4 proof, interval, suffix, or loss violates its ABI."""


def _sha(value: Any, label: str) -> str:
    if not isinstance(value, str) or CF.SHA256_RE.fullmatch(value) is None:
        raise RecoverabilityIntervalV4Error(f"{label} is not a lowercase SHA-256")
    return value


def _identifier(value: Any, label: str) -> str:
    if not isinstance(value, str) or _IDENTIFIER_RE.fullmatch(value) is None:
        raise RecoverabilityIntervalV4Error(
            f"{label} must be a manifest-bound name:sha256 identity"
        )
    return value


def _exact_keys(value: Mapping[str, Any], expected: Sequence[str], label: str) -> None:
    actual = set(value)
    wanted = set(expected)
    if actual != wanted:
        raise RecoverabilityIntervalV4Error(
            f"{label} fields mismatch; missing={sorted(wanted - actual)}, "
            f"extra={sorted(actual - wanted)}"
        )


def _identity(domain: bytes, descriptor: Mapping[str, Any]) -> str:
    return CF.sha256_bytes(domain + CF.canonical_json(descriptor))


@dataclass(frozen=True)
class InclusionProofIdentity:
    """Canonical identity of one independently verified set inclusion.

    The actual information set may be too large to enumerate.  Its commitment
    is nevertheless the exact same canonical digest in both inclusions.  The
    proof payload and versioned verifier are external artifacts bound here.
    ``verified=False`` is representable for audit, but production integrity
    admission rejects it unconditionally.
    """

    relation: str
    public_history_sha256: str
    subset_commitment_sha256: str
    superset_commitment_sha256: str
    actual_information_sha256: str
    provider_contract_sha256: str
    verifier_id: str
    proof_payload_sha256: str
    verified: bool

    def __post_init__(self) -> None:
        if self.relation not in _INCLUSION_RELATIONS:
            raise RecoverabilityIntervalV4Error("inclusion relation is invalid")
        for name in (
            "public_history_sha256",
            "subset_commitment_sha256",
            "superset_commitment_sha256",
            "actual_information_sha256",
            "provider_contract_sha256",
            "proof_payload_sha256",
        ):
            _sha(getattr(self, name), name)
        _identifier(self.verifier_id, "verifier_id")
        if type(self.verified) is not bool:
            raise RecoverabilityIntervalV4Error("inclusion verified flag must be Boolean")
        if self.relation == "witness-subset-actual":
            if self.superset_commitment_sha256 != self.actual_information_sha256:
                raise RecoverabilityIntervalV4Error(
                    "W subset I proof does not use the actual-information commitment"
                )
        elif self.subset_commitment_sha256 != self.actual_information_sha256:
            raise RecoverabilityIntervalV4Error(
                "I subset O proof does not use the actual-information commitment"
            )

    def descriptor(self) -> dict[str, Any]:
        return {
            "actual_information_sha256": self.actual_information_sha256,
            "proof_payload_sha256": self.proof_payload_sha256,
            "provider_contract_sha256": self.provider_contract_sha256,
            "public_history_sha256": self.public_history_sha256,
            "relation": self.relation,
            "subset_commitment_sha256": self.subset_commitment_sha256,
            "superset_commitment_sha256": self.superset_commitment_sha256,
            "verified": self.verified,
            "verifier_id": self.verifier_id,
        }

    @property
    def inclusion_sha256(self) -> str:
        return _identity(_INCLUSION_DOMAIN, self.descriptor())

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "InclusionProofIdentity":
        if not isinstance(value, Mapping):
            raise RecoverabilityIntervalV4Error("inclusion proof must be an object")
        _exact_keys(value, cls.__dataclass_fields__, "inclusion proof")
        return cls(**dict(value))


@dataclass(frozen=True)
class SearchIdentity:
    """Canonical bounded-search result with mandatory fail normalization."""

    bound: str
    public_history_sha256: str
    catalog_sha256: str
    inclusion_sha256: str
    oracle_id: str
    defender_seat: int
    horizon: int
    transition_budget: int
    transitions: int
    raw_recoverable: bool
    search_valid: bool
    normalized_recoverable: bool

    def __post_init__(self) -> None:
        if self.bound not in _BOUNDS:
            raise RecoverabilityIntervalV4Error("search bound is invalid")
        for name in (
            "public_history_sha256",
            "catalog_sha256",
            "inclusion_sha256",
        ):
            _sha(getattr(self, name), name)
        _identifier(self.oracle_id, "oracle_id")
        if type(self.defender_seat) is not int or self.defender_seat not in (0, 1):
            raise RecoverabilityIntervalV4Error("defender_seat must be zero or one")
        if type(self.horizon) is not int or self.horizon <= 0:
            raise RecoverabilityIntervalV4Error("search horizon must be positive")
        if type(self.transition_budget) is not int or self.transition_budget <= 0:
            raise RecoverabilityIntervalV4Error("transition budget must be positive")
        if (
            type(self.transitions) is not int
            or self.transitions < 0
            or self.transitions > self.transition_budget
        ):
            raise RecoverabilityIntervalV4Error(
                "search transitions must lie inside the declared budget"
            )
        for name in ("raw_recoverable", "search_valid", "normalized_recoverable"):
            if type(getattr(self, name)) is not bool:
                raise RecoverabilityIntervalV4Error(f"{name} must be Boolean")
        expected = (
            self.raw_recoverable
            if self.search_valid
            else self.bound == "upper"
        )
        if self.normalized_recoverable is not expected:
            fallback = 0 if self.bound == "lower" else 1
            raise RecoverabilityIntervalV4Error(
                f"invalid {self.bound} search must normalize to {fallback}"
            )

    def descriptor(self) -> dict[str, Any]:
        return {
            "bound": self.bound,
            "catalog_sha256": self.catalog_sha256,
            "defender_seat": self.defender_seat,
            "horizon": self.horizon,
            "inclusion_sha256": self.inclusion_sha256,
            "normalized_recoverable": self.normalized_recoverable,
            "oracle_id": self.oracle_id,
            "public_history_sha256": self.public_history_sha256,
            "raw_recoverable": self.raw_recoverable,
            "search_valid": self.search_valid,
            "transition_budget": self.transition_budget,
            "transitions": self.transitions,
        }

    @property
    def search_sha256(self) -> str:
        return _identity(_SEARCH_DOMAIN, self.descriptor())

    @classmethod
    def normalized(
        cls,
        *,
        bound: str,
        public_history_sha256: str,
        catalog_sha256: str,
        inclusion_sha256: str,
        oracle_id: str,
        defender_seat: int,
        horizon: int,
        transition_budget: int,
        transitions: int,
        raw_recoverable: bool,
        search_valid: bool,
    ) -> "SearchIdentity":
        if type(search_valid) is not bool or type(raw_recoverable) is not bool:
            raise RecoverabilityIntervalV4Error("raw search flags must be Boolean")
        normalized = raw_recoverable if search_valid else bound == "upper"
        return cls(
            bound=bound,
            public_history_sha256=public_history_sha256,
            catalog_sha256=catalog_sha256,
            inclusion_sha256=inclusion_sha256,
            oracle_id=oracle_id,
            defender_seat=defender_seat,
            horizon=horizon,
            transition_budget=transition_budget,
            transitions=transitions,
            raw_recoverable=raw_recoverable,
            search_valid=search_valid,
            normalized_recoverable=normalized,
        )

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "SearchIdentity":
        if not isinstance(value, Mapping):
            raise RecoverabilityIntervalV4Error("search identity must be an object")
        _exact_keys(value, cls.__dataclass_fields__, "search identity")
        return cls(**dict(value))


@dataclass(frozen=True)
class ProofJournalEntry:
    """One canonical public decision-point proof of ``L <= R(I) <= U``."""

    point_ordinal: int
    episode_id_sha256: str
    transition_index: int
    episode_step: int
    state_time: int
    defender_seat: int
    public_history_sha256: str
    witness_catalog_sha256: str
    actual_information_sha256: str
    overapprox_catalog_sha256: str
    witness_subset_actual: InclusionProofIdentity
    actual_subset_overapprox: InclusionProofIdentity
    lower_search: SearchIdentity
    upper_search: SearchIdentity

    def __post_init__(self) -> None:
        for name in ("point_ordinal", "transition_index", "episode_step", "state_time"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise RecoverabilityIntervalV4Error(f"{name} must be nonnegative")
        if type(self.defender_seat) is not int or self.defender_seat not in (0, 1):
            raise RecoverabilityIntervalV4Error("defender_seat must be zero or one")
        for name in (
            "episode_id_sha256",
            "public_history_sha256",
            "witness_catalog_sha256",
            "actual_information_sha256",
            "overapprox_catalog_sha256",
        ):
            _sha(getattr(self, name), name)
        if not isinstance(self.witness_subset_actual, InclusionProofIdentity) or not isinstance(
            self.actual_subset_overapprox, InclusionProofIdentity
        ):
            raise RecoverabilityIntervalV4Error("journal inclusions have the wrong type")
        if not isinstance(self.lower_search, SearchIdentity) or not isinstance(
            self.upper_search, SearchIdentity
        ):
            raise RecoverabilityIntervalV4Error("journal searches have the wrong type")

        w_i = self.witness_subset_actual
        i_o = self.actual_subset_overapprox
        if w_i.relation != "witness-subset-actual" or i_o.relation != "actual-subset-overapprox":
            raise RecoverabilityIntervalV4Error("journal inclusion roles are swapped")
        if w_i.public_history_sha256 != self.public_history_sha256 or i_o.public_history_sha256 != self.public_history_sha256:
            raise RecoverabilityIntervalV4Error("inclusion proof uses another public history")
        if w_i.subset_commitment_sha256 != self.witness_catalog_sha256:
            raise RecoverabilityIntervalV4Error("W subset I proof uses another witness catalog")
        if i_o.superset_commitment_sha256 != self.overapprox_catalog_sha256:
            raise RecoverabilityIntervalV4Error("I subset O proof uses another overapproximation")
        if w_i.actual_information_sha256 != self.actual_information_sha256 or i_o.actual_information_sha256 != self.actual_information_sha256:
            raise RecoverabilityIntervalV4Error("inclusions do not share the actual-information commitment")
        if w_i.provider_contract_sha256 != i_o.provider_contract_sha256:
            raise RecoverabilityIntervalV4Error("inclusions use different provider contracts")

        lower = self.lower_search
        upper = self.upper_search
        if lower.bound != "lower" or upper.bound != "upper":
            raise RecoverabilityIntervalV4Error("journal search roles are swapped")
        if lower.public_history_sha256 != self.public_history_sha256 or upper.public_history_sha256 != self.public_history_sha256:
            raise RecoverabilityIntervalV4Error("search uses another public history")
        if lower.catalog_sha256 != self.overapprox_catalog_sha256 or lower.inclusion_sha256 != i_o.inclusion_sha256:
            raise RecoverabilityIntervalV4Error("lower search is not bound to R(O)")
        if upper.catalog_sha256 != self.witness_catalog_sha256 or upper.inclusion_sha256 != w_i.inclusion_sha256:
            raise RecoverabilityIntervalV4Error("upper search is not bound to R(W)")
        if lower.oracle_id != upper.oracle_id:
            raise RecoverabilityIntervalV4Error("bound searches use different oracles")
        if lower.horizon != upper.horizon:
            raise RecoverabilityIntervalV4Error(
                "lower and upper searches use different horizons"
            )
        if lower.defender_seat != self.defender_seat or upper.defender_seat != self.defender_seat:
            raise RecoverabilityIntervalV4Error("search defender seat differs from journal point")
        if self.lower_recoverable and not self.upper_recoverable:
            raise RecoverabilityIntervalV4Error(
                "interval violates L=R(O) <= R(I) <= R(W)=U"
            )

    @property
    def lower_recoverable(self) -> bool:
        return self.lower_search.normalized_recoverable

    @property
    def upper_recoverable(self) -> bool:
        return self.upper_search.normalized_recoverable

    @property
    def integrity_valid(self) -> bool:
        return self.witness_subset_actual.verified and self.actual_subset_overapprox.verified

    @property
    def exact_binary_valid(self) -> bool:
        return self.integrity_valid and self.lower_recoverable == self.upper_recoverable

    def descriptor(self) -> dict[str, Any]:
        return {
            "actual_information_sha256": self.actual_information_sha256,
            "actual_subset_overapprox": self.actual_subset_overapprox.descriptor(),
            "defender_seat": self.defender_seat,
            "episode_id_sha256": self.episode_id_sha256,
            "episode_step": self.episode_step,
            "lower_search": self.lower_search.descriptor(),
            "overapprox_catalog_sha256": self.overapprox_catalog_sha256,
            "point_ordinal": self.point_ordinal,
            "public_history_sha256": self.public_history_sha256,
            "state_time": self.state_time,
            "transition_index": self.transition_index,
            "upper_search": self.upper_search.descriptor(),
            "witness_catalog_sha256": self.witness_catalog_sha256,
            "witness_subset_actual": self.witness_subset_actual.descriptor(),
        }

    @property
    def entry_sha256(self) -> str:
        return _identity(_ENTRY_DOMAIN, self.descriptor())

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "ProofJournalEntry":
        if not isinstance(value, Mapping):
            raise RecoverabilityIntervalV4Error("proof journal entry must be an object")
        _exact_keys(value, cls.__dataclass_fields__, "proof journal entry")
        kwargs = dict(value)
        kwargs["witness_subset_actual"] = InclusionProofIdentity.from_dict(
            kwargs["witness_subset_actual"]
        )
        kwargs["actual_subset_overapprox"] = InclusionProofIdentity.from_dict(
            kwargs["actual_subset_overapprox"]
        )
        kwargs["lower_search"] = SearchIdentity.from_dict(kwargs["lower_search"])
        kwargs["upper_search"] = SearchIdentity.from_dict(kwargs["upper_search"])
        return cls(**kwargs)


@dataclass(frozen=True)
class ProofJournal:
    """Ordered, replayable collection of every point proof in one sidecar."""

    entries: tuple[ProofJournalEntry, ...]

    def __post_init__(self) -> None:
        if not self.entries:
            raise RecoverabilityIntervalV4Error("proof journal cannot be empty")
        if any(not isinstance(entry, ProofJournalEntry) for entry in self.entries):
            raise RecoverabilityIntervalV4Error("proof journal entry type is invalid")
        for ordinal, entry in enumerate(self.entries):
            if entry.point_ordinal != ordinal:
                raise RecoverabilityIntervalV4Error(
                    "proof journal point ordinals must be zero-based consecutive"
                )
        identities = [entry.entry_sha256 for entry in self.entries]
        if len(set(identities)) != len(identities):
            raise RecoverabilityIntervalV4Error("proof journal contains duplicate entries")
        oracle_ids = {entry.lower_search.oracle_id for entry in self.entries}
        provider_contracts = {
            entry.witness_subset_actual.provider_contract_sha256
            for entry in self.entries
        }
        horizons = {entry.lower_search.horizon for entry in self.entries}
        if len(oracle_ids) != 1 or len(provider_contracts) != 1:
            raise RecoverabilityIntervalV4Error(
                "one proof journal must use one oracle and provider contract"
            )
        if len(horizons) != 1:
            raise RecoverabilityIntervalV4Error(
                "one proof journal must use one uniform search horizon"
            )

    @property
    def oracle_id(self) -> str:
        return self.entries[0].lower_search.oracle_id

    @property
    def provider_contract_sha256(self) -> str:
        return self.entries[0].witness_subset_actual.provider_contract_sha256

    @property
    def horizon(self) -> int:
        return self.entries[0].lower_search.horizon

    def descriptor(self) -> dict[str, Any]:
        return {
            "entry_sha256": [entry.entry_sha256 for entry in self.entries],
            "format": JOURNAL_FORMAT,
            "horizon": self.horizon,
            "oracle_id": self.oracle_id,
            "point_count": len(self.entries),
            "provider_contract_sha256": self.provider_contract_sha256,
            "version": JOURNAL_VERSION,
        }

    @property
    def journal_sha256(self) -> str:
        return _identity(_JOURNAL_DOMAIN, self.descriptor())

    def to_dict(self) -> dict[str, Any]:
        descriptor = self.descriptor()
        return {
            **descriptor,
            "entries": [entry.descriptor() for entry in self.entries],
            "journal_sha256": self.journal_sha256,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "ProofJournal":
        if not isinstance(value, Mapping):
            raise RecoverabilityIntervalV4Error("proof journal must be an object")
        expected = {
            "entries",
            "entry_sha256",
            "format",
            "horizon",
            "journal_sha256",
            "oracle_id",
            "point_count",
            "provider_contract_sha256",
            "version",
        }
        _exact_keys(value, expected, "proof journal")
        if value["format"] != JOURNAL_FORMAT or value["version"] != JOURNAL_VERSION:
            raise RecoverabilityIntervalV4Error("proof journal format/version mismatch")
        if not isinstance(value["entries"], list):
            raise RecoverabilityIntervalV4Error("proof journal entries must be a list")
        journal = cls(tuple(ProofJournalEntry.from_dict(item) for item in value["entries"]))
        if value["point_count"] != len(journal.entries):
            raise RecoverabilityIntervalV4Error("proof journal point count mismatch")
        if value["entry_sha256"] != journal.descriptor()["entry_sha256"]:
            raise RecoverabilityIntervalV4Error("proof journal entry digest mismatch")
        if value["oracle_id"] != journal.oracle_id or value["provider_contract_sha256"] != journal.provider_contract_sha256:
            raise RecoverabilityIntervalV4Error("proof journal identity binding mismatch")
        if value["horizon"] != journal.horizon:
            raise RecoverabilityIntervalV4Error("proof journal horizon binding mismatch")
        if value["journal_sha256"] != journal.journal_sha256:
            raise RecoverabilityIntervalV4Error("proof journal root mismatch")
        return journal


def suffix_intervals(
    *,
    episode_offsets: Any,
    state_time: Any,
    lower_recoverable: Any,
    upper_recoverable: Any,
    interval_integrity_valid: Any,
) -> dict[str, np.ndarray]:
    """Reduce point bounds to complete-episode suffix targets.

    ``Jlo``/``Jhi`` are the greatest state ticks in the remaining suffix whose
    lower/upper bound is true.  Their bottom value is exactly ``-1``.  A suffix
    is integrity-valid only when every proof from the prefix through the
    episode boundary is valid.  The scalar target is valid only on an exact
    collapse, including a valid ``(-1, -1)`` collapse.
    """

    offsets = np.asarray(episode_offsets)
    times = np.asarray(state_time)
    lower = np.asarray(lower_recoverable)
    upper = np.asarray(upper_recoverable)
    integrity = np.asarray(interval_integrity_valid)
    if offsets.dtype != np.dtype(np.uint32) or offsets.ndim != 1 or offsets.size < 2:
        raise RecoverabilityIntervalV4Error("episode_offsets must use uint32 shape (E+1,)")
    transitions = int(offsets[-1])
    expected = (transitions, 2)
    if times.dtype != np.dtype(np.uint16) or times.shape != (transitions,):
        raise RecoverabilityIntervalV4Error("state_time must use uint16 shape (N,)")
    for name, value in (
        ("lower_recoverable", lower),
        ("upper_recoverable", upper),
        ("interval_integrity_valid", integrity),
    ):
        if value.dtype != np.dtype(np.uint8) or value.shape != expected:
            raise RecoverabilityIntervalV4Error(f"{name} must use uint8 shape {expected}")
        if np.any((value != 0) & (value != 1)):
            raise RecoverabilityIntervalV4Error(f"{name} must be binary")
    if int(offsets[0]) != 0 or np.any(offsets[1:] <= offsets[:-1]):
        raise RecoverabilityIntervalV4Error("episode offsets must be strict and zero-based")
    if np.any(lower > upper):
        raise RecoverabilityIntervalV4Error("point lower bound exceeds upper bound")
    if np.any(times > np.iinfo(np.int16).max):
        raise RecoverabilityIntervalV4Error("state_time exceeds the v4 int16 ordinal ABI")

    jlo = np.full(expected, BOTTOM, dtype=np.int16)
    jhi = np.full(expected, BOTTOM, dtype=np.int16)
    suffix_valid = np.zeros(expected, dtype=np.uint8)
    for start_u, stop_u in zip(offsets[:-1], offsets[1:]):
        start, stop = int(start_u), int(stop_u)
        if np.any(times[start + 1 : stop] < times[start : stop - 1]):
            raise RecoverabilityIntervalV4Error("state_time decreases inside an episode")
        for seat in range(2):
            latest_lower = BOTTOM
            latest_upper = BOTTOM
            valid = True
            for point in range(stop - 1, start - 1, -1):
                valid = valid and bool(integrity[point, seat])
                if lower[point, seat]:
                    latest_lower = max(latest_lower, int(times[point]))
                if upper[point, seat]:
                    latest_upper = max(latest_upper, int(times[point]))
                jlo[point, seat] = np.int16(latest_lower)
                jhi[point, seat] = np.int16(latest_upper)
                suffix_valid[point, seat] = np.uint8(valid)
    if np.any(jlo > jhi):
        raise RecoverabilityIntervalV4Error("suffix lower ordinal exceeds upper ordinal")
    exact_valid = ((suffix_valid == 1) & (jlo == jhi)).astype(np.uint8)
    exact = np.where(exact_valid == 1, jlo, BOTTOM).astype(np.int16)
    return {
        "latest_recoverable_tick_lower": jlo,
        "latest_recoverable_tick_upper": jhi,
        "recoverability_suffix_integrity_valid": suffix_valid,
        "latest_recoverable_tick_exact": exact,
        "latest_recoverable_tick_exact_valid": exact_valid,
    }


def interval_ordinal_nll(
    logits: Any,
    lower: Any,
    upper: Any,
    *,
    valid: Any | None = None,
    reduction: str = "mean",
) -> np.ndarray | np.floating[Any]:
    """Negative log probability mass assigned to an inclusive ordinal interval.

    Class zero represents bottom ``-1`` and class ``t+1`` represents tick
    ``t``.  For a collapsed interval this is exactly ordinary scalar
    cross-entropy.  Invalid rows contribute zero and are excluded from the mean.
    """

    scores = np.asarray(logits)
    lo = np.asarray(lower)
    hi = np.asarray(upper)
    if scores.ndim < 1 or scores.shape[-1] < 1:
        raise RecoverabilityIntervalV4Error("ordinal logits require a nonempty class axis")
    if not np.issubdtype(scores.dtype, np.floating):
        raise RecoverabilityIntervalV4Error("ordinal logits must use a floating dtype")
    shape = scores.shape[:-1]
    if lo.shape != shape or hi.shape != shape:
        raise RecoverabilityIntervalV4Error("ordinal interval shape differs from logits")
    if not np.issubdtype(lo.dtype, np.integer) or not np.issubdtype(hi.dtype, np.integer):
        raise RecoverabilityIntervalV4Error("ordinal bounds must be integers")
    if valid is None:
        mask = np.ones(shape, dtype=bool)
    else:
        mask = np.asarray(valid)
        if mask.shape != shape or mask.dtype not in (np.dtype(bool), np.dtype(np.uint8)):
            raise RecoverabilityIntervalV4Error("ordinal valid mask has wrong shape or dtype")
        if np.any((mask != 0) & (mask != 1)):
            raise RecoverabilityIntervalV4Error("ordinal valid mask must be binary")
        mask = mask.astype(bool, copy=False)
    classes = scores.shape[-1]
    if (
        np.any(lo[mask] < BOTTOM)
        or np.any(hi[mask] < lo[mask])
        or np.any(hi[mask] > classes - 2)
    ):
        raise RecoverabilityIntervalV4Error("valid ordinal interval is outside the class axis")

    flat_scores = scores.reshape((-1, classes)).astype(np.float64, copy=False)
    flat_mask = mask.reshape(-1)
    raw_lo = lo.reshape(-1)
    raw_hi = hi.reshape(-1)
    flat_lo = np.zeros(flat_mask.size, dtype=np.int64)
    flat_hi = np.zeros(flat_mask.size, dtype=np.int64)
    flat_lo[flat_mask] = raw_lo[flat_mask].astype(np.int64, copy=False) + 1
    flat_hi[flat_mask] = raw_hi[flat_mask].astype(np.int64, copy=False) + 1
    losses = np.zeros(flat_mask.size, dtype=np.float64)
    for row in np.flatnonzero(flat_mask):
        values = flat_scores[row]
        total_max = float(np.max(values))
        total_lse = total_max + float(np.log(np.exp(values - total_max).sum()))
        interval = values[flat_lo[row] : flat_hi[row] + 1]
        interval_max = float(np.max(interval))
        interval_lse = interval_max + float(
            np.log(np.exp(interval - interval_max).sum())
        )
        losses[row] = total_lse - interval_lse
    shaped = losses.reshape(shape)
    if reduction == "none":
        return shaped
    if reduction == "sum":
        return np.asarray(shaped.sum(), dtype=np.float64)[()]
    if reduction == "mean":
        count = int(np.count_nonzero(mask))
        return np.asarray(shaped.sum() / count if count else 0.0, dtype=np.float64)[()]
    raise RecoverabilityIntervalV4Error("ordinal reduction must be none, sum, or mean")


def build_interval_contract(
    *,
    oracle_manifest: Mapping[str, Any],
    provider_manifest: Mapping[str, Any],
    verifier_manifest: Mapping[str, Any],
) -> dict[str, Any]:
    """Build the immutable semantic contract consumed by v4 proof journals."""

    manifests = {
        "oracle": oracle_manifest,
        "provider": provider_manifest,
        "verifier": verifier_manifest,
    }
    for label, manifest in manifests.items():
        if not isinstance(manifest, Mapping):
            raise RecoverabilityIntervalV4Error(f"{label} manifest must be an object")
        unsigned = {name: item for name, item in manifest.items() if name != "manifest_sha256"}
        if manifest.get("manifest_sha256") != CF.sha256_bytes(CF.canonical_json(unsigned)):
            raise RecoverabilityIntervalV4Error(f"{label} manifest digest mismatch")
    required = {
        "actual_information_subset_of_overapprox": True,
        "canonical_public_history_identity": True,
        "canonical_set_commitments": True,
        "catalogs_derived_from_public_history_only": True,
        "returns_envelope_for_every_public_state": True,
        "witness_subset_of_actual_information": True,
    }
    if any(provider_manifest.get(name) is not expected for name, expected in required.items()):
        raise RecoverabilityIntervalV4Error("provider lacks the v4 total-inclusion obligations")
    descriptor = {
        "actor_input_exclusion": "all interval fields are privileged sidecar-only",
        "exact_scalar_semantics": "emit only when suffix Jlo equals Jhi under valid integrity",
        "fail_normalization": {"lower": 0, "upper": 1},
        "format": CONTRACT_FORMAT,
        "interval_semantics": "W subset I subset O; L=R(O)<=R(I)<=U=R(W)",
        "loss": "negative log summed softmax mass over inclusive [Jlo,Jhi]",
        "oracle_manifest_sha256": oracle_manifest["manifest_sha256"],
        "ordinal_bottom": BOTTOM,
        "provider_manifest_sha256": provider_manifest["manifest_sha256"],
        "suffix_semantics": "Jlo=max lower-positive suffix tick; Jhi=max upper-positive suffix tick",
        "verifier_manifest_sha256": verifier_manifest["manifest_sha256"],
        "version": CONTRACT_VERSION,
    }
    return {
        **descriptor,
        "contract_sha256": _identity(_CONTRACT_DOMAIN, descriptor),
    }


__all__ = [
    "BOTTOM",
    "CONTRACT_FORMAT",
    "CONTRACT_VERSION",
    "FORMAT",
    "InclusionProofIdentity",
    "JOURNAL_FORMAT",
    "JOURNAL_VERSION",
    "ProofJournal",
    "ProofJournalEntry",
    "RecoverabilityIntervalV4Error",
    "SearchIdentity",
    "VERSION",
    "build_interval_contract",
    "interval_ordinal_nll",
    "suffix_intervals",
]
