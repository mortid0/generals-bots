"""Production admission for recoverability interval-v4 evidence.

Integrity gates are exact and non-configurable: every public-history binding,
set inclusion, normalization, interval order, suffix, and actor exclusion must
pass.  Utility thresholds are a separate versioned policy.  Wide/ambiguous
sound intervals may fail utility, but are never relabeled as negative and can
never compensate for an integrity failure.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

from training.lg45 import corpus_format as CF
from training.lg45 import corpus_v2_recoverability_profile_v4 as P4


FORMAT = "lg45-recoverability-interval-admission"
VERSION = 4
THRESHOLD_FORMAT = "lg45-recoverability-interval-utility-thresholds"
THRESHOLD_VERSION = 4
_THRESHOLD_DOMAIN = b"generals-bots-lg45-recoverability-thresholds-v4\0"
_DECISION_DOMAIN = b"generals-bots-lg45-recoverability-admission-v4\0"


class RecoverabilityAdmissionV4Error(ValueError):
    """Admission thresholds or evidence are malformed."""


@dataclass(frozen=True)
class UtilityThresholds:
    """Explicit utility policy; no threshold may weaken proof integrity."""

    min_actor_turns: int
    min_episode_count: int
    min_lower_search_valid_fraction: float
    min_upper_search_valid_fraction: float
    min_suffix_exact_fraction: float
    max_mean_suffix_width: float
    max_p95_suffix_width: int

    def __post_init__(self) -> None:
        for name in ("min_actor_turns", "min_episode_count", "max_p95_suffix_width"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise RecoverabilityAdmissionV4Error(f"{name} must be nonnegative")
        for name in (
            "min_lower_search_valid_fraction",
            "min_upper_search_valid_fraction",
            "min_suffix_exact_fraction",
        ):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise RecoverabilityAdmissionV4Error(f"{name} must lie in [0,1]")
            object.__setattr__(self, name, float(value))
        value = self.max_mean_suffix_width
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0.0:
            raise RecoverabilityAdmissionV4Error("max_mean_suffix_width must be finite and nonnegative")
        object.__setattr__(self, "max_mean_suffix_width", float(value))

    def descriptor(self) -> dict[str, Any]:
        return {
            "format": THRESHOLD_FORMAT,
            "max_mean_suffix_width": self.max_mean_suffix_width,
            "max_p95_suffix_width": self.max_p95_suffix_width,
            "min_actor_turns": self.min_actor_turns,
            "min_episode_count": self.min_episode_count,
            "min_lower_search_valid_fraction": self.min_lower_search_valid_fraction,
            "min_suffix_exact_fraction": self.min_suffix_exact_fraction,
            "min_upper_search_valid_fraction": self.min_upper_search_valid_fraction,
            "version": THRESHOLD_VERSION,
        }

    @property
    def thresholds_sha256(self) -> str:
        return CF.sha256_bytes(_THRESHOLD_DOMAIN + CF.canonical_json(self.descriptor()))


@dataclass(frozen=True)
class AdmissionDecision:
    profile_sha256: str
    thresholds_sha256: str
    integrity_passed: bool
    utility_passed: bool
    production_admitted: bool
    integrity_reasons: tuple[str, ...]
    utility_reasons: tuple[str, ...]

    def __post_init__(self) -> None:
        for name in ("profile_sha256", "thresholds_sha256"):
            value = getattr(self, name)
            if not isinstance(value, str) or CF.SHA256_RE.fullmatch(value) is None:
                raise RecoverabilityAdmissionV4Error(f"{name} is not a SHA-256")
        for name in ("integrity_passed", "utility_passed", "production_admitted"):
            if type(getattr(self, name)) is not bool:
                raise RecoverabilityAdmissionV4Error(f"{name} must be Boolean")
        if self.integrity_passed != (not self.integrity_reasons):
            raise RecoverabilityAdmissionV4Error("integrity result disagrees with reasons")
        if self.utility_passed != (not self.utility_reasons):
            raise RecoverabilityAdmissionV4Error("utility result disagrees with reasons")
        if self.production_admitted != (self.integrity_passed and self.utility_passed):
            raise RecoverabilityAdmissionV4Error("production admission must require both gates")

    def descriptor(self) -> dict[str, Any]:
        return {
            "format": FORMAT,
            "integrity_passed": self.integrity_passed,
            "integrity_reasons": list(self.integrity_reasons),
            "production_admitted": self.production_admitted,
            "profile_sha256": self.profile_sha256,
            "thresholds_sha256": self.thresholds_sha256,
            "utility_passed": self.utility_passed,
            "utility_reasons": list(self.utility_reasons),
            "version": VERSION,
        }

    @property
    def decision_sha256(self) -> str:
        return CF.sha256_bytes(_DECISION_DOMAIN + CF.canonical_json(self.descriptor()))

    def to_dict(self) -> dict[str, Any]:
        return {**self.descriptor(), "decision_sha256": self.decision_sha256}


def evaluate_admission(
    profile: P4.RecoverabilityProfile,
    *,
    thresholds: UtilityThresholds,
) -> AdmissionDecision:
    """Evaluate hard integrity gates and independent utility gates."""

    if not isinstance(profile, P4.RecoverabilityProfile):
        raise RecoverabilityAdmissionV4Error("admission requires a canonical v4 profile")
    if not isinstance(thresholds, UtilityThresholds):
        raise RecoverabilityAdmissionV4Error("admission requires canonical utility thresholds")
    points = profile.point_count
    integrity_reasons: list[str] = []
    if not profile.actor_input_exclusion:
        integrity_reasons.append("actor input does not exactly exclude the v4 sidecar")
    if not profile.base_production_admissible:
        integrity_reasons.append(
            "validated base v3 pair is not production-admissible; composition fails"
        )
    if not profile.terminal_outcome_policy_bound:
        integrity_reasons.append(
            "authoritative done-mask/terminal-draw fail-close policy is not bound"
        )
    exact_integrity_counts = (
        ("W subset I proofs", profile.witness_subset_actual_verified_count),
        ("I subset O proofs", profile.actual_subset_overapprox_verified_count),
        ("interval proof integrity", profile.interval_integrity_valid_count),
        ("fail normalization", profile.normalization_valid_count),
        ("point interval order", profile.point_interval_order_valid_count),
        ("complete-episode suffix integrity", profile.suffix_integrity_valid_count),
    )
    for label, count in exact_integrity_counts:
        if count != points:
            integrity_reasons.append(f"{label} cover {count}/{points} actor turns")

    utility_reasons: list[str] = []
    if profile.actor_turns < thresholds.min_actor_turns:
        utility_reasons.append(
            f"actor turns {profile.actor_turns} are below {thresholds.min_actor_turns}"
        )
    if profile.episode_count < thresholds.min_episode_count:
        utility_reasons.append(
            f"complete episodes {profile.episode_count} are below {thresholds.min_episode_count}"
        )
    denominator = points if points else 1
    lower_fraction = profile.lower_search_valid_count / denominator
    upper_fraction = profile.upper_search_valid_count / denominator
    exact_fraction = profile.suffix_exact_count / denominator
    if lower_fraction < thresholds.min_lower_search_valid_fraction:
        utility_reasons.append(
            "lower-search valid fraction "
            f"{lower_fraction:.12g} is below {thresholds.min_lower_search_valid_fraction:.12g}"
        )
    if upper_fraction < thresholds.min_upper_search_valid_fraction:
        utility_reasons.append(
            "upper-search valid fraction "
            f"{upper_fraction:.12g} is below {thresholds.min_upper_search_valid_fraction:.12g}"
        )
    if exact_fraction < thresholds.min_suffix_exact_fraction:
        utility_reasons.append(
            f"exact suffix fraction {exact_fraction:.12g} is below "
            f"{thresholds.min_suffix_exact_fraction:.12g}"
        )
    mean_width = profile.mean_suffix_width
    if mean_width is None:
        utility_reasons.append("no integrity-valid suffix widths are available")
    elif mean_width > thresholds.max_mean_suffix_width:
        utility_reasons.append(
            f"mean suffix width {mean_width:.12g} exceeds {thresholds.max_mean_suffix_width:.12g}"
        )
    if profile.suffix_width_p95 > thresholds.max_p95_suffix_width:
        utility_reasons.append(
            f"p95 suffix width {profile.suffix_width_p95} exceeds "
            f"{thresholds.max_p95_suffix_width}"
        )
    integrity = not integrity_reasons
    utility = not utility_reasons
    return AdmissionDecision(
        profile_sha256=profile.profile_sha256,
        thresholds_sha256=thresholds.thresholds_sha256,
        integrity_passed=integrity,
        utility_passed=utility,
        production_admitted=integrity and utility,
        integrity_reasons=tuple(integrity_reasons),
        utility_reasons=tuple(utility_reasons),
    )


__all__ = [
    "AdmissionDecision",
    "FORMAT",
    "RecoverabilityAdmissionV4Error",
    "THRESHOLD_FORMAT",
    "THRESHOLD_VERSION",
    "UtilityThresholds",
    "VERSION",
    "evaluate_admission",
]
