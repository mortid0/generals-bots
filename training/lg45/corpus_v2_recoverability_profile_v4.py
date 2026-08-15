"""Read-only integrity and utility profile for interval-v4 sidecars.

Structural/tamper errors raise during replay.  A structurally valid profile can
still contain unverified inclusion proofs; those are counted as integrity
failures, independently of bounded-search coverage and interval width utility.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping

import numpy as np

from training.lg45 import corpus_format as CF
from training.lg45 import corpus_v2_recoverability_interval_v4 as I4
from training.lg45 import corpus_v2_recoverability_schema_v4 as S4


FORMAT = "lg45-recoverability-interval-profile"
VERSION = 4
_PROFILE_DOMAIN = b"generals-bots-lg45-recoverability-profile-v4\0"


class RecoverabilityProfileV4Error(ValueError):
    """A v4 profile is malformed or inconsistent with its counts."""


_COUNT_FIELDS = (
    "actor_turns",
    "episode_count",
    "point_count",
    "witness_subset_actual_verified_count",
    "actual_subset_overapprox_verified_count",
    "interval_integrity_valid_count",
    "normalization_valid_count",
    "point_interval_order_valid_count",
    "recoverable_lower_count",
    "recoverable_upper_count",
    "lower_search_valid_count",
    "upper_search_valid_count",
    "point_interval_collapsed_count",
    "suffix_integrity_valid_count",
    "suffix_exact_count",
    "suffix_ambiguous_count",
    "suffix_width_observation_count",
    "suffix_width_sum",
    "suffix_width_p95",
    "suffix_width_max",
)


@dataclass(frozen=True)
class RecoverabilityProfile:
    base_pair_sha256: str
    schema_sha256: str
    proof_journal_sha256: str
    sidecar_payload_sha256: str
    actor_input_exclusion: bool
    base_production_admissible: bool
    terminal_outcome_policy_bound: bool
    actor_turns: int
    episode_count: int
    point_count: int
    witness_subset_actual_verified_count: int
    actual_subset_overapprox_verified_count: int
    interval_integrity_valid_count: int
    normalization_valid_count: int
    point_interval_order_valid_count: int
    recoverable_lower_count: int
    recoverable_upper_count: int
    lower_search_valid_count: int
    upper_search_valid_count: int
    point_interval_collapsed_count: int
    suffix_integrity_valid_count: int
    suffix_exact_count: int
    suffix_ambiguous_count: int
    suffix_width_observation_count: int
    suffix_width_sum: int
    suffix_width_p95: int
    suffix_width_max: int

    def __post_init__(self) -> None:
        for name in (
            "base_pair_sha256",
            "schema_sha256",
            "proof_journal_sha256",
            "sidecar_payload_sha256",
        ):
            value = getattr(self, name)
            if not isinstance(value, str) or CF.SHA256_RE.fullmatch(value) is None:
                raise RecoverabilityProfileV4Error(f"{name} is not a SHA-256")
        for name in (
            "actor_input_exclusion",
            "base_production_admissible",
            "terminal_outcome_policy_bound",
        ):
            if type(getattr(self, name)) is not bool:
                raise RecoverabilityProfileV4Error(f"{name} must be Boolean")
        for name in _COUNT_FIELDS:
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise RecoverabilityProfileV4Error(f"{name} must be nonnegative")
        bounded = (
            "witness_subset_actual_verified_count",
            "actual_subset_overapprox_verified_count",
            "interval_integrity_valid_count",
            "normalization_valid_count",
            "point_interval_order_valid_count",
            "recoverable_lower_count",
            "recoverable_upper_count",
            "lower_search_valid_count",
            "upper_search_valid_count",
            "point_interval_collapsed_count",
            "suffix_integrity_valid_count",
            "suffix_exact_count",
            "suffix_ambiguous_count",
        )
        if any(getattr(self, name) > self.point_count for name in bounded):
            raise RecoverabilityProfileV4Error("profile count exceeds point count")
        if self.actor_turns != self.point_count:
            raise RecoverabilityProfileV4Error("one v4 point is required per actor turn")
        if self.suffix_width_observation_count != self.suffix_integrity_valid_count:
            raise RecoverabilityProfileV4Error("width observations must be integrity-valid suffixes")
        if self.suffix_exact_count + self.suffix_ambiguous_count != self.suffix_integrity_valid_count:
            raise RecoverabilityProfileV4Error("valid suffix intervals do not partition exact/ambiguous")
        if self.suffix_width_observation_count == 0:
            if any((self.suffix_width_sum, self.suffix_width_p95, self.suffix_width_max)):
                raise RecoverabilityProfileV4Error("empty width profile must use zero summaries")
        elif self.suffix_width_p95 > self.suffix_width_max:
            raise RecoverabilityProfileV4Error("p95 width exceeds maximum width")

    @property
    def integrity_passed(self) -> bool:
        return (
            self.actor_input_exclusion
            and self.base_production_admissible
            and self.terminal_outcome_policy_bound
            and self.witness_subset_actual_verified_count == self.point_count
            and self.actual_subset_overapprox_verified_count == self.point_count
            and self.interval_integrity_valid_count == self.point_count
            and self.normalization_valid_count == self.point_count
            and self.point_interval_order_valid_count == self.point_count
            and self.suffix_integrity_valid_count == self.point_count
        )

    @property
    def mean_suffix_width(self) -> float | None:
        if self.suffix_width_observation_count == 0:
            return None
        return self.suffix_width_sum / self.suffix_width_observation_count

    def descriptor(self) -> dict[str, Any]:
        return {
            "actor_input_exclusion": self.actor_input_exclusion,
            "actual_subset_overapprox_verified_count": self.actual_subset_overapprox_verified_count,
            "actor_turns": self.actor_turns,
            "base_pair_sha256": self.base_pair_sha256,
            "base_production_admissible": self.base_production_admissible,
            "episode_count": self.episode_count,
            "format": FORMAT,
            "interval_integrity_valid_count": self.interval_integrity_valid_count,
            "lower_search_valid_count": self.lower_search_valid_count,
            "normalization_valid_count": self.normalization_valid_count,
            "point_count": self.point_count,
            "point_interval_collapsed_count": self.point_interval_collapsed_count,
            "point_interval_order_valid_count": self.point_interval_order_valid_count,
            "proof_journal_sha256": self.proof_journal_sha256,
            "recoverable_lower_count": self.recoverable_lower_count,
            "recoverable_upper_count": self.recoverable_upper_count,
            "schema_sha256": self.schema_sha256,
            "sidecar_payload_sha256": self.sidecar_payload_sha256,
            "suffix_ambiguous_count": self.suffix_ambiguous_count,
            "suffix_exact_count": self.suffix_exact_count,
            "suffix_integrity_valid_count": self.suffix_integrity_valid_count,
            "suffix_width_max": self.suffix_width_max,
            "suffix_width_observation_count": self.suffix_width_observation_count,
            "suffix_width_p95": self.suffix_width_p95,
            "suffix_width_sum": self.suffix_width_sum,
            "terminal_outcome_policy_bound": self.terminal_outcome_policy_bound,
            "upper_search_valid_count": self.upper_search_valid_count,
            "version": VERSION,
            "witness_subset_actual_verified_count": self.witness_subset_actual_verified_count,
        }

    @property
    def profile_sha256(self) -> str:
        return CF.sha256_bytes(_PROFILE_DOMAIN + CF.canonical_json(self.descriptor()))

    def to_dict(self) -> dict[str, Any]:
        return {**self.descriptor(), "profile_sha256": self.profile_sha256}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "RecoverabilityProfile":
        if not isinstance(value, Mapping):
            raise RecoverabilityProfileV4Error("profile must be an object")
        expected = set(cls.__dataclass_fields__) | {"format", "version", "profile_sha256"}
        if set(value) != expected:
            raise RecoverabilityProfileV4Error("profile fields mismatch")
        if value["format"] != FORMAT or value["version"] != VERSION:
            raise RecoverabilityProfileV4Error("profile format/version mismatch")
        kwargs = {name: value[name] for name in cls.__dataclass_fields__}
        result = cls(**kwargs)
        if value["profile_sha256"] != result.profile_sha256:
            raise RecoverabilityProfileV4Error("profile digest mismatch")
        return result


def profile_sidecar(
    arrays: Mapping[str, Any],
    *,
    binding: S4.BaseEpisodeBinding,
    journal: I4.ProofJournal,
) -> RecoverabilityProfile:
    """Replay a sidecar and report integrity separately from label utility."""

    S4.assert_factory_binding(binding)
    S4.validate_sidecar(
        arrays,
        binding=binding,
        journal=journal,
        require_integrity=False,
    )
    metadata = CF.decode_metadata(np.asarray(arrays["metadata_json"]))
    lower = np.asarray(arrays["recoverable_lower"], dtype=bool)
    upper = np.asarray(arrays["recoverable_upper"], dtype=bool)
    lower_valid = np.asarray(arrays["recoverable_lower_search_valid"], dtype=bool)
    upper_valid = np.asarray(arrays["recoverable_upper_search_valid"], dtype=bool)
    integrity = np.asarray(
        arrays["recoverability_interval_integrity_valid"], dtype=bool
    )
    suffix_valid = np.asarray(
        arrays["recoverability_suffix_integrity_valid"], dtype=bool
    )
    jlo = np.asarray(arrays["latest_recoverable_tick_lower"], dtype=np.int64)
    jhi = np.asarray(arrays["latest_recoverable_tick_upper"], dtype=np.int64)
    exact_valid = np.asarray(
        arrays["latest_recoverable_tick_exact_valid"], dtype=bool
    )
    widths = (jhi - jlo)[suffix_valid]
    if widths.size:
        ordered = np.sort(widths)
        p95_index = max(0, math.ceil(0.95 * ordered.size) - 1)
        width_sum = int(ordered.sum(dtype=np.int64))
        width_p95 = int(ordered[p95_index])
        width_max = int(ordered[-1])
    else:
        width_sum = width_p95 = width_max = 0
    entries = journal.entries
    point_count = len(entries)
    normalized = sum(
        entry.lower_search.normalized_recoverable
        == (entry.lower_search.raw_recoverable if entry.lower_search.search_valid else False)
        and entry.upper_search.normalized_recoverable
        == (entry.upper_search.raw_recoverable if entry.upper_search.search_valid else True)
        for entry in entries
    )
    return RecoverabilityProfile(
        base_pair_sha256=binding.pair_sha256,
        schema_sha256=metadata["schema_sha256"],
        proof_journal_sha256=journal.journal_sha256,
        sidecar_payload_sha256=CF.array_payload_sha256(arrays),
        actor_input_exclusion=(
            tuple(metadata["actor_input_members"]) == S4.ACTOR_INPUT_MEMBERS
            and metadata["actor_input_abi_version"] == S4.ACTOR_INPUT_ABI_VERSION
        ),
        base_production_admissible=metadata["base_production_admissible"],
        terminal_outcome_policy_bound=(
            metadata["terminal_outcome_policy"] == S4.TERMINAL_OUTCOME_POLICY
        ),
        actor_turns=point_count,
        episode_count=binding.episode_count,
        point_count=point_count,
        witness_subset_actual_verified_count=sum(
            entry.witness_subset_actual.verified for entry in entries
        ),
        actual_subset_overapprox_verified_count=sum(
            entry.actual_subset_overapprox.verified for entry in entries
        ),
        interval_integrity_valid_count=int(np.count_nonzero(integrity)),
        normalization_valid_count=int(normalized),
        point_interval_order_valid_count=int(np.count_nonzero(lower <= upper)),
        recoverable_lower_count=int(np.count_nonzero(lower)),
        recoverable_upper_count=int(np.count_nonzero(upper)),
        lower_search_valid_count=int(np.count_nonzero(lower_valid)),
        upper_search_valid_count=int(np.count_nonzero(upper_valid)),
        point_interval_collapsed_count=int(np.count_nonzero(lower == upper)),
        suffix_integrity_valid_count=int(np.count_nonzero(suffix_valid)),
        suffix_exact_count=int(np.count_nonzero(exact_valid)),
        suffix_ambiguous_count=int(np.count_nonzero(suffix_valid & ~exact_valid)),
        suffix_width_observation_count=int(widths.size),
        suffix_width_sum=width_sum,
        suffix_width_p95=width_p95,
        suffix_width_max=width_max,
    )


__all__ = [
    "FORMAT",
    "RecoverabilityProfile",
    "RecoverabilityProfileV4Error",
    "VERSION",
    "profile_sidecar",
]
