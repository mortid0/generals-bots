"""Versioned Stage 10 opponent archives and homogeneous rollout plans.

The archive manifest is deliberately external to learner checkpoints.  Every
entry binds an immutable checkpoint file by its complete SHA-256 digest and
also binds the actor parameter tree by a framework-independent digest.  An
archived actor is usable only after the ordinary checkpoint loader has
validated the complete checkpoint and this module has rechecked both hashes,
the recorded counters, and actor ABI provenance.

Opponent selection is a host-boundary operation.  It is deterministic, uses
Hamilton (largest-remainder) allocation for every finite lane budget, and
returns homogeneous contiguous groups.  Latest-self groups use shared actor
parameters.  Historical groups explicitly describe the two-seat parameter
order, while scripted groups name the separate adapter that must be used by
the caller.  The accompanying ``(B, 2)`` mask identifies exactly which actions
belong to the current learner and may enter an actor-policy objective.
"""
from __future__ import annotations

import dataclasses
import errno
import hashlib
import json
import math
import os
import re
import shutil
import stat
import struct
import tempfile
import zipfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any, NamedTuple

import jax
import numpy as np

from training import features as F
from training import memory as M
from training import network as N
from training import policy as P
from training import wire as W


OPPONENT_POPULATION_VERSION = 1
ARCHIVE_FORMAT = "generals-bots.opponent-archive"
ARCHIVE_FORMAT_VERSION = 1
MAX_ARCHIVE_ENTRIES = 16
MIN_PROMOTION_ARCHIVE_ENTRIES = 8

ROLE_CHAMPION = "champion"
ROLE_EXPLOITER = "exploiter"
ARCHIVE_ROLES = (ROLE_CHAMPION, ROLE_EXPLOITER)

KIND_LATEST = "latest"
KIND_HISTORICAL = "historical"
KIND_SCRIPTED = "scripted"
OPPONENT_KINDS = (KIND_LATEST, KIND_HISTORICAL, KIND_SCRIPTED)

ACTOR_PARAMS_SHARED = "shared"
ACTOR_PARAMS_PER_SEAT = "per_seat"
ACTOR_PARAMS_SCRIPTED_ADAPTER = "scripted_adapter"
LATEST_ACTOR_ID = "latest"

_ACTOR_FINGERPRINT_DOMAIN = b"generals-bots-actor-tree-v1\0"
_PLAN_FINGERPRINT_DOMAIN = b"generals-bots-opponent-plan-v1\0"
_GROUP_ID_FINGERPRINT_DOMAIN = b"generals-bots-opponent-group-id-v1\0"
_CHECKPOINT_SUFFIX = ".checkpoint"
_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}\Z")
_SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")
_UINT64_MAX = (1 << 64) - 1


class ArchiveFormatError(ValueError):
    """An opponent archive manifest is malformed or incompatible."""


def _require_exact_keys(value: Any, expected, context: str) -> dict[str, Any]:
    if type(value) is not dict:
        raise ArchiveFormatError(f"{context} must be an object")
    expected = set(expected)
    actual = set(value)
    if actual != expected:
        raise ArchiveFormatError(
            f"{context} fields mismatch: missing={sorted(expected - actual)}, "
            f"extra={sorted(actual - expected)}"
        )
    return value


def _require_int(value: Any, context: str, *, minimum: int = 0) -> int:
    if type(value) is not int:
        raise ArchiveFormatError(f"{context} must be an integer")
    if value < minimum:
        raise ArchiveFormatError(f"{context} must be at least {minimum}")
    return value


def _validate_identifier(value: Any, context: str) -> str:
    if type(value) is not str or _ID_RE.fullmatch(value) is None:
        raise ValueError(
            f"{context} must match {_ID_RE.pattern!r}"
        )
    return value


def _validate_digest(value: Any, context: str) -> str:
    if type(value) is not str or _SHA256_RE.fullmatch(value) is None:
        raise ValueError(f"{context} must be a lowercase SHA-256 digest")
    return value


def _canonical_json(value: Any) -> bytes:
    return json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


def _reject_nonfinite_json(token: str):
    raise ArchiveFormatError(f"manifest contains invalid JSON value {token}")


def _reject_duplicate_json_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ArchiveFormatError(
                f"manifest contains duplicate object key {key!r}"
            )
        result[key] = value
    return result


@dataclass(frozen=True)
class ActorABIProvenance:
    """Actor interpretation versions recorded by an archived checkpoint."""

    wire_abi_version: int
    memory_abi_version: int
    actor_channel_abi_version: int
    actor_scalar_abi_version: int
    action_abi_version: int
    actor_weight_abi_version: int
    actor_initialization_version: int

    def __post_init__(self) -> None:
        for field_name in (
            "wire_abi_version",
            "memory_abi_version",
            "actor_channel_abi_version",
            "actor_scalar_abi_version",
            "action_abi_version",
            "actor_weight_abi_version",
            "actor_initialization_version",
        ):
            value = getattr(self, field_name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{field_name} must be a positive integer")

    def to_dict(self) -> dict[str, int]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, value: Any) -> "ActorABIProvenance":
        fields = tuple(field.name for field in dataclasses.fields(cls))
        descriptor = _require_exact_keys(value, fields, "actor ABI provenance")
        values = {
            name: _require_int(
                descriptor[name], f"actor ABI provenance {name}", minimum=1
            )
            for name in fields
        }
        return cls(**values)

    @classmethod
    def from_checkpoint_versions(
        cls, versions: Mapping[str, Any]
    ) -> "ActorABIProvenance":
        if not isinstance(versions, Mapping):
            raise ArchiveFormatError("checkpoint versions must be an object")
        names = tuple(field.name for field in dataclasses.fields(cls))
        missing = [name for name in names if name not in versions]
        if missing:
            raise ArchiveFormatError(
                f"checkpoint versions are missing actor fields {missing}"
            )
        return cls(
            **{
                name: _require_int(
                    versions[name], f"checkpoint version {name}", minimum=1
                )
                for name in names
            }
        )

    def require_runtime_compatible(self) -> None:
        """Fail unless this actor can be interpreted by the current runtime.

        Initialization provenance is intentionally not required to equal the
        current initializer: it changes how new parameters are sampled, not
        how an existing parameter tree is interpreted.  The checkpoint loader
        applies the same distinction.
        """

        current = current_actor_abi()
        behavioral_fields = (
            "wire_abi_version",
            "memory_abi_version",
            "actor_channel_abi_version",
            "actor_scalar_abi_version",
            "action_abi_version",
            "actor_weight_abi_version",
        )
        mismatches = {
            name: (getattr(self, name), getattr(current, name))
            for name in behavioral_fields
            if getattr(self, name) != getattr(current, name)
        }
        if mismatches:
            raise ArchiveFormatError(
                "archived actor ABI is incompatible with this runtime: "
                + ", ".join(
                    f"{name}={actual} (expected {expected})"
                    for name, (actual, expected) in sorted(mismatches.items())
                )
            )


def current_actor_abi() -> ActorABIProvenance:
    return ActorABIProvenance(
        wire_abi_version=W.WIRE_ABI_VERSION,
        memory_abi_version=M.MEMORY_ABI_VERSION,
        actor_channel_abi_version=F.CHANNEL_ABI_VERSION,
        actor_scalar_abi_version=F.SCALAR_ABI_VERSION,
        action_abi_version=P.ACTION_ABI_VERSION,
        actor_weight_abi_version=N.WEIGHT_ABI_VERSION,
        actor_initialization_version=N.INITIALIZATION_VERSION,
    )


@dataclass(frozen=True)
class OpponentArchiveEntry:
    """One immutable external learner checkpoint usable as an opponent."""

    checkpoint_id: str
    role: str
    path: str
    checkpoint_sha256: str
    actor_sha256: str
    update_step: int
    environment_steps: int
    protected: bool
    abi: ActorABIProvenance

    def __post_init__(self) -> None:
        _validate_identifier(self.checkpoint_id, "checkpoint_id")
        if self.role not in ARCHIVE_ROLES:
            raise ValueError(
                f"archive role must be one of {ARCHIVE_ROLES}, got {self.role!r}"
            )
        if (
            type(self.path) is not str
            or not self.path
            or "\x00" in self.path
            or self.path != self.path.strip()
        ):
            raise ValueError("archive path must be a nonempty clean string")
        _validate_digest(self.checkpoint_sha256, "checkpoint_sha256")
        _validate_digest(self.actor_sha256, "actor_sha256")
        for name in ("update_step", "environment_steps"):
            value = getattr(self, name)
            if type(value) is not int or not 0 <= value <= _UINT64_MAX:
                raise ValueError(f"{name} must be a uint64")
        if type(self.protected) is not bool:
            raise TypeError("protected must be a bool")
        if not isinstance(self.abi, ActorABIProvenance):
            raise TypeError("abi must be ActorABIProvenance")

    def to_dict(self) -> dict[str, Any]:
        return {
            "checkpoint_id": self.checkpoint_id,
            "role": self.role,
            "path": self.path,
            "checkpoint_sha256": self.checkpoint_sha256,
            "actor_sha256": self.actor_sha256,
            "update_step": self.update_step,
            "environment_steps": self.environment_steps,
            "protected": self.protected,
            "abi": self.abi.to_dict(),
        }

    @classmethod
    def from_dict(cls, value: Any) -> "OpponentArchiveEntry":
        fields = tuple(field.name for field in dataclasses.fields(cls))
        descriptor = _require_exact_keys(value, fields, "archive entry")
        try:
            return cls(
                checkpoint_id=descriptor["checkpoint_id"],
                role=descriptor["role"],
                path=descriptor["path"],
                checkpoint_sha256=descriptor["checkpoint_sha256"],
                actor_sha256=descriptor["actor_sha256"],
                update_step=_require_int(
                    descriptor["update_step"], "archive update_step"
                ),
                environment_steps=_require_int(
                    descriptor["environment_steps"],
                    "archive environment_steps",
                ),
                protected=descriptor["protected"],
                abi=ActorABIProvenance.from_dict(descriptor["abi"]),
            )
        except (TypeError, ValueError) as error:
            raise ArchiveFormatError(str(error)) from error


@dataclass(frozen=True)
class OpponentArchiveManifest:
    """Canonical immutable archive index containing one through 16 entries."""

    entries: tuple[OpponentArchiveEntry, ...]
    format_version: int = ARCHIVE_FORMAT_VERSION
    population_version: int = OPPONENT_POPULATION_VERSION

    def __post_init__(self) -> None:
        if type(self.entries) is not tuple:
            raise TypeError("archive entries must be a tuple")
        if not 1 <= len(self.entries) <= MAX_ARCHIVE_ENTRIES:
            raise ValueError(
                f"archive must contain 1..{MAX_ARCHIVE_ENTRIES} entries"
            )
        if any(not isinstance(entry, OpponentArchiveEntry) for entry in self.entries):
            raise TypeError("every archive entry must be OpponentArchiveEntry")
        if (
            type(self.format_version) is not int
            or self.format_version != ARCHIVE_FORMAT_VERSION
        ):
            raise ValueError(
                f"format_version must equal {ARCHIVE_FORMAT_VERSION}"
            )
        if (
            type(self.population_version) is not int
            or self.population_version != OPPONENT_POPULATION_VERSION
        ):
            raise ValueError(
                "population_version must equal "
                f"{OPPONENT_POPULATION_VERSION}"
            )
        expected_order = tuple(
            sorted(self.entries, key=lambda entry: entry.checkpoint_id)
        )
        if self.entries != expected_order:
            raise ValueError("archive entries must be sorted by checkpoint_id")

        uniqueness = {
            "checkpoint_id": [entry.checkpoint_id for entry in self.entries],
            "path": [entry.path for entry in self.entries],
            "checkpoint_sha256": [
                entry.checkpoint_sha256 for entry in self.entries
            ],
            "actor_sha256": [entry.actor_sha256 for entry in self.entries],
        }
        for name, values in uniqueness.items():
            if len(values) != len(set(values)):
                raise ValueError(f"archive contains duplicate {name}")
        first_abi = self.entries[0].abi
        if any(entry.abi != first_abi for entry in self.entries[1:]):
            raise ValueError("all archived actors must share one actor ABI")

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": ARCHIVE_FORMAT,
            "format_version": self.format_version,
            "population_version": self.population_version,
            "entries": [entry.to_dict() for entry in self.entries],
        }

    @classmethod
    def from_dict(cls, value: Any) -> "OpponentArchiveManifest":
        descriptor = _require_exact_keys(
            value,
            ("format", "format_version", "population_version", "entries"),
            "archive manifest",
        )
        if descriptor["format"] != ARCHIVE_FORMAT:
            raise ArchiveFormatError(
                f"unknown archive format {descriptor['format']!r}"
            )
        format_version = _require_int(
            descriptor["format_version"], "archive format_version", minimum=1
        )
        population_version = _require_int(
            descriptor["population_version"],
            "archive population_version",
            minimum=1,
        )
        raw_entries = descriptor["entries"]
        if type(raw_entries) is not list:
            raise ArchiveFormatError("archive entries must be an array")
        try:
            return cls(
                entries=tuple(
                    OpponentArchiveEntry.from_dict(entry)
                    for entry in raw_entries
                ),
                format_version=format_version,
                population_version=population_version,
            )
        except (TypeError, ValueError) as error:
            if isinstance(error, ArchiveFormatError):
                raise
            raise ArchiveFormatError(str(error)) from error


@dataclass(frozen=True)
class OpponentMixtureConfig:
    """Checkpoint-worthy Stage 10 opponent-mixture policy."""

    latest_fraction: float = 0.65
    historical_fraction: float = 0.25
    scripted_fraction: float = 0.10
    archive_capacity: int = MAX_ARCHIVE_ENTRIES
    promotion_min_entries: int = MIN_PROMOTION_ARCHIVE_ENTRIES
    version: int = OPPONENT_POPULATION_VERSION

    def __post_init__(self) -> None:
        fractions = (
            self.latest_fraction,
            self.historical_fraction,
            self.scripted_fraction,
        )
        for name, value in zip(
            ("latest_fraction", "historical_fraction", "scripted_fraction"),
            fractions,
            strict=True,
        ):
            if type(value) not in (int, float) or not math.isfinite(float(value)):
                raise TypeError(f"{name} must be a finite number")
            if not 0.0 <= float(value) <= 1.0:
                raise ValueError(f"{name} must be in [0, 1]")
        if not math.isclose(sum(map(float, fractions)), 1.0, abs_tol=1e-12):
            raise ValueError("opponent mixture fractions must sum to 1")
        if type(self.archive_capacity) is not int or not (
            1 <= self.archive_capacity <= MAX_ARCHIVE_ENTRIES
        ):
            raise ValueError(
                f"archive_capacity must be in 1..{MAX_ARCHIVE_ENTRIES}"
            )
        if type(self.promotion_min_entries) is not int or not (
            MIN_PROMOTION_ARCHIVE_ENTRIES
            <= self.promotion_min_entries
            <= self.archive_capacity
        ):
            raise ValueError(
                "promotion_min_entries must be at least "
                f"{MIN_PROMOTION_ARCHIVE_ENTRIES} and no greater than capacity"
            )
        if type(self.version) is not int or self.version != OPPONENT_POPULATION_VERSION:
            raise ValueError(
                f"opponent config version must equal {OPPONENT_POPULATION_VERSION}"
            )

    @property
    def fractions(self) -> tuple[float, float, float]:
        return (
            float(self.latest_fraction),
            float(self.historical_fraction),
            float(self.scripted_fraction),
        )

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, value: Any) -> "OpponentMixtureConfig":
        fields = tuple(field.name for field in dataclasses.fields(cls))
        descriptor = _require_exact_keys(value, fields, "opponent config")
        try:
            return cls(**descriptor)
        except (TypeError, ValueError) as error:
            raise ArchiveFormatError(str(error)) from error


@dataclass(frozen=True)
class MatchupStats:
    """Current-policy outcomes against one archived opponent."""

    checkpoint_id: str
    wins: int = 0
    losses: int = 0
    draws: int = 0

    def __post_init__(self) -> None:
        _validate_identifier(self.checkpoint_id, "matchup checkpoint_id")
        for name in ("wins", "losses", "draws"):
            value = getattr(self, name)
            if type(value) is not int or not 0 <= value <= _UINT64_MAX:
                raise ValueError(f"matchup {name} must be a uint64")

    @property
    def games(self) -> int:
        return self.wins + self.losses + self.draws

    @property
    def score_rate(self) -> float | None:
        if self.games == 0:
            return None
        return (self.wins + 0.5 * self.draws) / self.games

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def _stats_by_id(
    matchup_stats: Mapping[str, Any] | Sequence[MatchupStats] | None,
) -> dict[str, MatchupStats]:
    if matchup_stats is None:
        return {}
    if isinstance(matchup_stats, Mapping):
        result = {}
        for checkpoint_id, value in matchup_stats.items():
            _validate_identifier(checkpoint_id, "matchup key")
            if isinstance(value, MatchupStats):
                stats = value
                if stats.checkpoint_id != checkpoint_id:
                    raise ValueError("matchup mapping key and checkpoint_id differ")
            elif type(value) in (tuple, list) and len(value) == 3:
                stats = MatchupStats(checkpoint_id, *value)
            elif type(value) is dict:
                descriptor = _require_exact_keys(
                    value, ("wins", "losses", "draws"), "matchup counts"
                )
                stats = MatchupStats(checkpoint_id=checkpoint_id, **descriptor)
            else:
                raise TypeError(
                    "matchup mapping values must be MatchupStats, W/L/D triples, "
                    "or exact W/L/D objects"
                )
            result[checkpoint_id] = stats
        return result
    if isinstance(matchup_stats, Sequence) and not isinstance(
        matchup_stats, (str, bytes)
    ):
        result = {}
        for stats in matchup_stats:
            if not isinstance(stats, MatchupStats):
                raise TypeError("matchup sequence must contain MatchupStats")
            if stats.checkpoint_id in result:
                raise ValueError("duplicate matchup checkpoint_id")
            result[stats.checkpoint_id] = stats
        return result
    raise TypeError("matchup_stats must be a mapping, sequence, or None")


def merge_matchup_stats(
    base: Mapping[str, Any] | Sequence[MatchupStats] | None,
    delta: Mapping[str, Any] | Sequence[MatchupStats] | None,
    *,
    known_checkpoint_ids: Sequence[str] | None = None,
) -> tuple[MatchupStats, ...]:
    """Add exact W/L/D counters and return canonical checkpoint-ID order.

    This is a host-boundary operation used when a fixed PFSP plan reaches an
    explicit re-planning boundary. Per-update deltas remain separate from the
    statistics that produced the active plan until that boundary. All sums
    are checked before constructing the uint64-bounded :class:`MatchupStats`.
    """

    base_by_id = _stats_by_id(base)
    delta_by_id = _stats_by_id(delta)
    if known_checkpoint_ids is not None:
        if isinstance(known_checkpoint_ids, (str, bytes)):
            raise TypeError("known_checkpoint_ids must be a finite sequence")
        known = tuple(known_checkpoint_ids)
        for checkpoint_id in known:
            _validate_identifier(checkpoint_id, "known checkpoint ID")
        if len(set(known)) != len(known):
            raise ValueError("known_checkpoint_ids must be unique")
        unknown = sorted((set(base_by_id) | set(delta_by_id)) - set(known))
        if unknown:
            raise ValueError(
                f"matchup stats contain unknown checkpoint IDs {unknown}"
            )

    merged = []
    for checkpoint_id in sorted(set(base_by_id) | set(delta_by_id)):
        before = base_by_id.get(checkpoint_id, MatchupStats(checkpoint_id))
        increment = delta_by_id.get(checkpoint_id, MatchupStats(checkpoint_id))
        counts = {}
        for name in ("wins", "losses", "draws"):
            value = getattr(before, name) + getattr(increment, name)
            if value > _UINT64_MAX:
                raise OverflowError(f"matchup {name} would overflow uint64")
            counts[name] = value
        merged.append(MatchupStats(checkpoint_id=checkpoint_id, **counts))
    return tuple(merged)


def pfsp_difficulty(stats: MatchupStats | None) -> float:
    """Return a cold-first PFSP score, with draws worth exactly one half.

    Unplayed opponents all receive the same maximal cold-start weight.  Once
    played, ``4*p*(1-p)`` is maximal at a learner score rate of 0.5 and falls
    symmetrically to zero at either deterministic extreme.
    """

    if stats is None or stats.games == 0:
        return 1.0
    score = stats.score_rate
    assert score is not None
    return 4.0 * score * (1.0 - score)


def pfsp_probabilities(
    entries: Sequence[OpponentArchiveEntry],
    matchup_stats: Mapping[str, Any] | Sequence[MatchupStats] | None = None,
) -> tuple[float, ...]:
    """Return deterministic probabilities aligned with ``entries``."""

    entries = tuple(entries)
    if not entries:
        raise ValueError("PFSP requires at least one archive entry")
    if any(not isinstance(entry, OpponentArchiveEntry) for entry in entries):
        raise TypeError("PFSP entries must be OpponentArchiveEntry values")
    stats = _stats_by_id(matchup_stats)
    known_ids = {entry.checkpoint_id for entry in entries}
    unknown = sorted(set(stats) - known_ids)
    if unknown:
        raise ValueError(f"matchup stats contain unknown checkpoint IDs {unknown}")
    raw = [pfsp_difficulty(stats.get(entry.checkpoint_id)) for entry in entries]
    total = math.fsum(raw)
    if total <= 0.0:
        return tuple(1.0 / len(entries) for _ in entries)
    return tuple(value / total for value in raw)


def _fraction(value: Any, context: str) -> Fraction:
    if type(value) not in (int, float) or not math.isfinite(float(value)):
        raise TypeError(f"{context} must be a finite number")
    if value < 0:
        raise ValueError(f"{context} must be nonnegative")
    return Fraction(str(value))


def _largest_remainder_counts(total: int, weights: Sequence[Any]) -> tuple[int, ...]:
    if type(total) is not int or total < 0:
        raise ValueError("lane total must be a nonnegative integer")
    weights = tuple(weights)
    if not weights:
        raise ValueError("largest-remainder allocation requires weights")
    exact = tuple(
        _fraction(value, f"weight {index}")
        for index, value in enumerate(weights)
    )
    weight_sum = sum(exact, Fraction(0, 1))
    if weight_sum <= 0:
        raise ValueError("at least one allocation weight must be positive")
    quotas = tuple(Fraction(total, 1) * value / weight_sum for value in exact)
    floors = [quota.numerator // quota.denominator for quota in quotas]
    remaining = total - sum(floors)
    order = sorted(
        range(len(quotas)),
        key=lambda index: (-(quotas[index] - floors[index]), index),
    )
    for index in order[:remaining]:
        floors[index] += 1
    result = tuple(floors)
    if sum(result) != total:
        raise RuntimeError("largest-remainder allocation lost lanes")
    return result


def largest_remainder_allocation(total: int, weights):
    """Allocate exactly ``total`` lanes, breaking equal remainders by order.

    A mapping produces a mapping with the same iteration order; a finite
    sequence produces a tuple.
    """

    if isinstance(weights, Mapping):
        keys = tuple(weights)
        counts = _largest_remainder_counts(total, tuple(weights[key] for key in keys))
        return {key: count for key, count in zip(keys, counts, strict=True)}
    if isinstance(weights, Sequence) and not isinstance(weights, (str, bytes)):
        return _largest_remainder_counts(total, weights)
    raise TypeError("weights must be a mapping or finite sequence")


@dataclass(frozen=True)
class OpponentGroup:
    """One contiguous homogeneous collector invocation."""

    group_id: str
    kind: str
    opponent_id: str | None
    learner_seat: int | None
    lane_start: int
    lane_count: int
    actor_params_mode: str
    seat_actor_ids: tuple[str, str]
    trainable_seats: tuple[bool, bool]

    def __post_init__(self) -> None:
        _validate_identifier(self.group_id, "group_id")
        if self.kind not in OPPONENT_KINDS:
            raise ValueError(f"unknown opponent kind {self.kind!r}")
        if self.kind == KIND_LATEST:
            if self.opponent_id is not None or self.learner_seat is not None:
                raise ValueError("latest-self group has no opponent ID or learner seat")
            expected_mode = ACTOR_PARAMS_SHARED
            expected_actors = (LATEST_ACTOR_ID, LATEST_ACTOR_ID)
            expected_trainable = (True, True)
        else:
            _validate_identifier(self.opponent_id, "opponent_id")
            if self.learner_seat not in (0, 1):
                raise ValueError("non-self group learner_seat must be 0 or 1")
            expected_mode = (
                ACTOR_PARAMS_PER_SEAT
                if self.kind == KIND_HISTORICAL
                else ACTOR_PARAMS_SCRIPTED_ADAPTER
            )
            opponent_actor_id = (
                self.opponent_id
                if self.kind == KIND_HISTORICAL
                else f"script.{self.opponent_id}"
            )
            actor_ids = [opponent_actor_id, opponent_actor_id]
            actor_ids[self.learner_seat] = LATEST_ACTOR_ID
            expected_actors = tuple(actor_ids)
            trainable = [False, False]
            trainable[self.learner_seat] = True
            expected_trainable = tuple(trainable)
        if self.actor_params_mode != expected_mode:
            raise ValueError(
                f"{self.kind} group actor_params_mode must be {expected_mode!r}"
            )
        if self.seat_actor_ids != expected_actors:
            raise ValueError("group seat actor order is inconsistent")
        if self.trainable_seats != expected_trainable:
            raise ValueError("group trainable seat mask is inconsistent")
        if type(self.lane_start) is not int or self.lane_start < 0:
            raise ValueError("lane_start must be nonnegative")
        if type(self.lane_count) is not int or self.lane_count <= 0:
            raise ValueError("lane_count must be positive")

    @property
    def lane_stop(self) -> int:
        return self.lane_start + self.lane_count


@dataclass(frozen=True)
class OpponentGroupPlan:
    """A fixed contiguous group plan plus its exact actor-trainability mask."""

    batch_size: int
    groups: tuple[OpponentGroup, ...]
    trainable_mask: np.ndarray = field(repr=False, compare=False)
    version: int = OPPONENT_POPULATION_VERSION

    def __post_init__(self) -> None:
        if type(self.batch_size) is not int or self.batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if type(self.groups) is not tuple or not self.groups:
            raise TypeError("groups must be a nonempty tuple")
        if any(not isinstance(group, OpponentGroup) for group in self.groups):
            raise TypeError("groups must contain OpponentGroup values")
        cursor = 0
        expected_mask = np.zeros((self.batch_size, 2), dtype=np.bool_)
        for group in self.groups:
            if group.lane_start != cursor:
                raise ValueError("opponent groups must be contiguous and ordered")
            cursor = group.lane_stop
            if cursor > self.batch_size:
                raise ValueError("opponent group exceeds batch size")
            expected_mask[group.lane_start:cursor] = group.trainable_seats
        if cursor != self.batch_size:
            raise ValueError("opponent groups must cover the complete batch")
        mask = np.asarray(self.trainable_mask)
        if mask.shape != (self.batch_size, 2) or mask.dtype != np.bool_:
            raise TypeError(
                f"trainable_mask must be bool ({self.batch_size}, 2)"
            )
        if not np.array_equal(mask, expected_mask):
            raise ValueError("trainable_mask does not match group ownership")
        immutable_mask = np.array(mask, dtype=np.bool_, copy=True)
        immutable_mask.setflags(write=False)
        object.__setattr__(self, "trainable_mask", immutable_mask)
        if type(self.version) is not int or self.version != OPPONENT_POPULATION_VERSION:
            raise ValueError(
                f"group plan version must equal {OPPONENT_POPULATION_VERSION}"
            )

    @property
    def category_counts(self) -> dict[str, int]:
        return {
            kind: sum(group.lane_count for group in self.groups if group.kind == kind)
            for kind in OPPONENT_KINDS
        }

    @property
    def learner_seat_counts(self) -> tuple[int, int]:
        return tuple(
            int(np.sum(self.trainable_mask[:, seat]))
            - sum(
                group.lane_count
                for group in self.groups
                if group.kind == KIND_LATEST
            )
            for seat in (0, 1)
        )

    @property
    def sha256(self) -> str:
        digest = hashlib.sha256(_PLAN_FINGERPRINT_DOMAIN)
        digest.update(struct.pack("<Q", self.batch_size))
        for group in self.groups:
            payload = _canonical_json(dataclasses.asdict(group))
            digest.update(struct.pack("<Q", len(payload)))
            digest.update(payload)
        digest.update(np.ascontiguousarray(self.trainable_mask).tobytes())
        return digest.hexdigest()


def _append_group(
    groups: list[OpponentGroup],
    *,
    kind: str,
    opponent_id: str | None,
    learner_seat: int | None,
    lane_count: int,
) -> None:
    if lane_count == 0:
        return
    lane_start = sum(group.lane_count for group in groups)
    if kind == KIND_LATEST:
        group_id = "latest"
        mode = ACTOR_PARAMS_SHARED
        actors = (LATEST_ACTOR_ID, LATEST_ACTOR_ID)
        trainable = (True, True)
    else:
        assert opponent_id is not None and learner_seat in (0, 1)
        readable_group_id = f"{kind}.{opponent_id}.seat{learner_seat}"
        if _ID_RE.fullmatch(readable_group_id) is not None:
            group_id = readable_group_id
        else:
            digest = hashlib.sha256(_GROUP_ID_FINGERPRINT_DOMAIN)
            digest.update(readable_group_id.encode("utf-8"))
            group_id = f"{kind}.{digest.hexdigest()}.seat{learner_seat}"
        mode = (
            ACTOR_PARAMS_PER_SEAT
            if kind == KIND_HISTORICAL
            else ACTOR_PARAMS_SCRIPTED_ADAPTER
        )
        opponent_actor = (
            opponent_id if kind == KIND_HISTORICAL else f"script.{opponent_id}"
        )
        actors_list = [opponent_actor, opponent_actor]
        actors_list[learner_seat] = LATEST_ACTOR_ID
        actors = tuple(actors_list)
        trainable_list = [False, False]
        trainable_list[learner_seat] = True
        trainable = tuple(trainable_list)
    groups.append(
        OpponentGroup(
            group_id=group_id,
            kind=kind,
            opponent_id=opponent_id,
            learner_seat=learner_seat,
            lane_start=lane_start,
            lane_count=lane_count,
            actor_params_mode=mode,
            seat_actor_ids=actors,
            trainable_seats=trainable,
        )
    )


def plan_opponent_groups(
    batch_size: int,
    manifest: OpponentArchiveManifest,
    scripted_opponents: Sequence[str],
    *,
    matchup_stats: Mapping[str, Any] | Sequence[MatchupStats] | None = None,
    config: OpponentMixtureConfig | None = None,
) -> OpponentGroupPlan:
    """Build a deterministic fixed group plan for one collector batch."""

    if type(batch_size) is not int or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")
    if not isinstance(manifest, OpponentArchiveManifest):
        raise TypeError("manifest must be OpponentArchiveManifest")
    if config is None:
        config = OpponentMixtureConfig()
    if not isinstance(config, OpponentMixtureConfig):
        raise TypeError("config must be OpponentMixtureConfig")
    if len(manifest.entries) > config.archive_capacity:
        raise ValueError("manifest exceeds configured archive capacity")
    if not isinstance(scripted_opponents, Sequence) or isinstance(
        scripted_opponents, (str, bytes)
    ):
        raise TypeError("scripted_opponents must be a finite sequence")
    scripted = tuple(sorted(scripted_opponents))
    if not scripted:
        raise ValueError("at least one scripted opponent is required")
    for opponent_id in scripted:
        _validate_identifier(opponent_id, "scripted opponent ID")
    if len(scripted) != len(set(scripted)):
        raise ValueError("scripted opponent IDs must be unique")
    archive_ids = {entry.checkpoint_id for entry in manifest.entries}
    collisions = sorted(archive_ids & ({LATEST_ACTOR_ID} | set(scripted)))
    if collisions:
        raise ValueError(
            "archive checkpoint IDs collide with reserved population IDs: "
            f"{collisions}"
        )

    latest_count, historical_count, scripted_count = _largest_remainder_counts(
        batch_size, config.fractions
    )
    historical_probabilities = pfsp_probabilities(
        manifest.entries, matchup_stats
    )
    historical_allocations = _largest_remainder_counts(
        historical_count, historical_probabilities
    )
    scripted_allocations = _largest_remainder_counts(
        scripted_count, (1,) * len(scripted)
    )

    groups: list[OpponentGroup] = []
    _append_group(
        groups,
        kind=KIND_LATEST,
        opponent_id=None,
        learner_seat=None,
        lane_count=latest_count,
    )

    # For every odd opponent allocation, give the extra lane to the currently
    # underrepresented learner seat.  This keeps each opponent split within
    # one and the complete non-self plan globally balanced within one.
    seat_balance = 0  # seat-0 lanes minus seat-1 lanes

    def add_nonself(kind: str, opponent_id: str, count: int) -> None:
        nonlocal seat_balance
        half = count // 2
        counts = [half, half]
        if count % 2:
            extra_seat = 0 if seat_balance <= 0 else 1
            counts[extra_seat] += 1
        seat_balance += counts[0] - counts[1]
        for learner_seat, lane_count in enumerate(counts):
            _append_group(
                groups,
                kind=kind,
                opponent_id=opponent_id,
                learner_seat=learner_seat,
                lane_count=lane_count,
            )

    for entry, count in zip(
        manifest.entries, historical_allocations, strict=True
    ):
        add_nonself(KIND_HISTORICAL, entry.checkpoint_id, count)
    for opponent_id, count in zip(scripted, scripted_allocations, strict=True):
        add_nonself(KIND_SCRIPTED, opponent_id, count)

    mask = np.concatenate(
        [
            np.broadcast_to(
                np.asarray(group.trainable_seats, dtype=np.bool_),
                (group.lane_count, 2),
            )
            for group in groups
        ],
        axis=0,
    )
    plan = OpponentGroupPlan(
        batch_size=batch_size,
        groups=tuple(groups),
        trainable_mask=mask,
    )
    seat0, seat1 = plan.learner_seat_counts
    if abs(seat0 - seat1) > 1:
        raise RuntimeError("non-self learner seat allocation is unbalanced")
    return plan


def _update_fingerprint(digest, payload: bytes | memoryview) -> None:
    payload = memoryview(payload).cast("B")
    digest.update(struct.pack("<Q", len(payload)))
    digest.update(payload)


def actor_tree_sha256(actor_params: Any) -> str:
    """Hash actor parameters by semantic name, dtype, shape, and exact bytes."""

    digest = hashlib.sha256(_ACTOR_FINGERPRINT_DOMAIN)
    named = N.named_parameters(actor_params)
    digest.update(struct.pack("<Q", len(named)))
    seen = set()
    for name, value in named:
        if type(name) is not str or not name or name in seen:
            raise TypeError("actor parameter names must be unique nonempty strings")
        seen.add(name)
        if isinstance(value, jax.core.Tracer):
            raise TypeError("actor hashing is a concrete host-boundary operation")
        array = np.asarray(jax.device_get(value))
        if array.dtype.hasobject:
            raise TypeError(f"actor parameter {name} cannot use object dtype")
        if array.dtype.kind in "fc" and np.any(~np.isfinite(array)):
            raise ValueError(f"actor parameter {name} contains non-finite values")
        canonical_dtype = array.dtype.newbyteorder("<")
        canonical = np.ascontiguousarray(
            array.astype(canonical_dtype, copy=False)
        )
        _update_fingerprint(digest, name.encode("utf-8"))
        _update_fingerprint(digest, canonical.dtype.str.encode("ascii"))
        digest.update(struct.pack("<Q", canonical.ndim))
        for extent in canonical.shape:
            digest.update(struct.pack("<Q", int(extent)))
        _update_fingerprint(digest, canonical.tobytes(order="C"))
    return digest.hexdigest()


def file_sha256(path: str | os.PathLike) -> str:
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"checkpoint file not found: {source}")
    digest = hashlib.sha256()
    with source.open("rb") as handle:
        while payload := handle.read(1 << 20):
            digest.update(payload)
    return digest.hexdigest()


def _checkpoint_abi(path: Path) -> ActorABIProvenance:
    # Import lazily so a future checkpoint format may itself validate Stage 10
    # metadata without introducing an import cycle at module initialization.
    from training import checkpoint as K

    try:
        with zipfile.ZipFile(path, mode="r") as archive:
            manifest, _ = K._read_manifest(archive)
            K._validate_manifest(manifest)
    except (OSError, zipfile.BadZipFile) as error:
        raise ArchiveFormatError("archived checkpoint is corrupt") from error
    return ActorABIProvenance.from_checkpoint_versions(manifest["versions"])


def _scalar_counter(value: Any, context: str) -> int:
    if isinstance(value, jax.core.Tracer):
        raise TypeError(f"{context} must be concrete")
    array = np.asarray(jax.device_get(value))
    if array.shape != () or array.dtype.kind not in "iu":
        raise TypeError(f"{context} must be a scalar integer")
    result = int(array)
    if result < 0:
        raise ValueError(f"{context} must be nonnegative")
    return result


def archive_entry_from_checkpoint(
    checkpoint_path: str | os.PathLike,
    *,
    checkpoint_id: str,
    role: str = ROLE_CHAMPION,
    protected: bool = False,
    stored_path: str | os.PathLike | None = None,
) -> OpponentArchiveEntry:
    """Validate a full checkpoint and construct its immutable archive entry."""

    from training import checkpoint as K
    from training import learner as L

    source = Path(checkpoint_path)
    before = file_sha256(source)
    bundle = K.load_checkpoint(source)
    after = file_sha256(source)
    if after != before:
        raise ArchiveFormatError("checkpoint changed while it was being loaded")
    abi = _checkpoint_abi(source)
    abi.require_runtime_compatible()
    actor_digest = actor_tree_sha256(bundle.learner_state.actor_params)
    update_step = _scalar_counter(
        bundle.learner_state.update_step, "checkpoint update_step"
    )
    environment_steps = L.environment_steps_to_int(
        bundle.learner_state.environment_steps
    )
    return OpponentArchiveEntry(
        checkpoint_id=checkpoint_id,
        role=role,
        path=os.fspath(source if stored_path is None else stored_path),
        checkpoint_sha256=before,
        actor_sha256=actor_digest,
        update_step=update_step,
        environment_steps=environment_steps,
        protected=protected,
        abi=abi,
    )


def resolve_entry_path(
    entry: OpponentArchiveEntry,
    base_directory: str | os.PathLike | None = None,
) -> Path:
    if not isinstance(entry, OpponentArchiveEntry):
        raise TypeError("entry must be OpponentArchiveEntry")
    path = Path(entry.path)
    if path.is_absolute() or base_directory is None:
        return path
    return Path(base_directory) / path


def load_archived_checkpoint(
    entry: OpponentArchiveEntry,
    base_directory: str | os.PathLike | None = None,
):
    """Load one archive entry, failing closed on every recorded mismatch."""

    from training import checkpoint as K
    from training import learner as L

    path = resolve_entry_path(entry, base_directory)
    before = file_sha256(path)
    if before != entry.checkpoint_sha256:
        raise ArchiveFormatError(
            f"archived checkpoint SHA-256 mismatch for {entry.checkpoint_id}"
        )
    bundle = K.load_checkpoint(path)
    after = file_sha256(path)
    if after != before:
        raise ArchiveFormatError("archived checkpoint changed while loading")
    actual_abi = _checkpoint_abi(path)
    if actual_abi != entry.abi:
        raise ArchiveFormatError(
            f"archived actor ABI provenance mismatch for {entry.checkpoint_id}"
        )
    actual_abi.require_runtime_compatible()
    actual_actor_digest = actor_tree_sha256(bundle.learner_state.actor_params)
    if actual_actor_digest != entry.actor_sha256:
        raise ArchiveFormatError(
            f"archived actor SHA-256 mismatch for {entry.checkpoint_id}"
        )
    actual_update = _scalar_counter(
        bundle.learner_state.update_step, "archived update_step"
    )
    actual_environment_steps = L.environment_steps_to_int(
        bundle.learner_state.environment_steps
    )
    if actual_update != entry.update_step:
        raise ArchiveFormatError(
            f"archived update_step mismatch for {entry.checkpoint_id}"
        )
    if actual_environment_steps != entry.environment_steps:
        raise ArchiveFormatError(
            f"archived environment_steps mismatch for {entry.checkpoint_id}"
        )
    return bundle


def load_archived_actor(
    entry: OpponentArchiveEntry,
    base_directory: str | os.PathLike | None = None,
):
    """Return actor parameters only after full checkpoint validation."""

    return load_archived_checkpoint(entry, base_directory).learner_state.actor_params


def validate_archive(
    manifest: OpponentArchiveManifest,
    base_directory: str | os.PathLike | None = None,
) -> tuple[Any, ...]:
    """Validate and load all archived actors in canonical manifest order."""

    if not isinstance(manifest, OpponentArchiveManifest):
        raise TypeError("manifest must be OpponentArchiveManifest")
    return tuple(
        load_archived_actor(entry, base_directory) for entry in manifest.entries
    )


def validate_archive_root(
    manifest: OpponentArchiveManifest,
    archive_root: str | os.PathLike,
) -> tuple[Any, ...]:
    """Validate and load an archive confined to one explicit directory.

    Stage 10 continuation files deliberately store only relative archive entry
    paths. Lexical checks reject absolute paths and parent traversal, while
    resolved checks reject symlinks that leave ``archive_root``. The returned
    actor trees retain the manifest's canonical entry order.
    """

    if not isinstance(manifest, OpponentArchiveManifest):
        raise TypeError("manifest must be OpponentArchiveManifest")
    root = Path(archive_root)
    if not root.is_dir():
        raise FileNotFoundError(f"archive_root is not a directory: {root}")
    resolved_root = root.resolve()
    actors = []
    for entry in manifest.entries:
        relative = Path(entry.path)
        if relative.is_absolute() or ".." in relative.parts:
            raise ArchiveFormatError(
                "archive entry paths must remain relative to archive_root"
            )
        resolved = (resolved_root / relative).resolve()
        if resolved_root != resolved and resolved_root not in resolved.parents:
            raise ArchiveFormatError(
                f"archive entry path escapes archive_root: {entry.path!r}"
            )
        # Load the already-resolved target rather than following the entry
        # symlink a second time after the containment decision.
        resolved_entry = dataclasses.replace(entry, path=os.fspath(resolved))
        actors.append(load_archived_actor(resolved_entry))
    return tuple(actors)


def manifest_sha256(manifest: OpponentArchiveManifest) -> str:
    if not isinstance(manifest, OpponentArchiveManifest):
        raise TypeError("manifest must be OpponentArchiveManifest")
    return hashlib.sha256(_canonical_json(manifest.to_dict())).hexdigest()


def _fsync_path(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def save_manifest(
    path: str | os.PathLike, manifest: OpponentArchiveManifest
) -> None:
    """Atomically write the canonical external archive manifest."""

    if not isinstance(manifest, OpponentArchiveManifest):
        raise TypeError("manifest must be OpponentArchiveManifest")
    destination = Path(path)
    if destination.is_symlink():
        raise ValueError("archive manifest destination must not be a symlink")
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = _canonical_json(manifest.to_dict())
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
        temporary = None
        _fsync_path(destination.parent)
    finally:
        if temporary is not None:
            try:
                temporary.unlink()
            except FileNotFoundError:
                pass


def load_manifest(path: str | os.PathLike) -> OpponentArchiveManifest:
    source = Path(path)
    try:
        payload = source.read_bytes()
    except OSError:
        raise
    try:
        value = json.loads(
            payload,
            parse_constant=_reject_nonfinite_json,
            object_pairs_hook=_reject_duplicate_json_keys,
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ArchiveFormatError("archive manifest is not valid JSON") from error
    return OpponentArchiveManifest.from_dict(value)


def promotion_ready(
    manifest: OpponentArchiveManifest,
    minimum_entries: int = MIN_PROMOTION_ARCHIVE_ENTRIES,
) -> bool:
    if not isinstance(manifest, OpponentArchiveManifest):
        raise TypeError("manifest must be OpponentArchiveManifest")
    if type(minimum_entries) is not int or not (
        MIN_PROMOTION_ARCHIVE_ENTRIES
        <= minimum_entries
        <= MAX_ARCHIVE_ENTRIES
    ):
        raise ValueError(
            "minimum_entries must be in "
            f"{MIN_PROMOTION_ARCHIVE_ENTRIES}..{MAX_ARCHIVE_ENTRIES}"
        )
    return len(manifest.entries) >= minimum_entries


def _eviction_candidate(
    entries: Sequence[OpponentArchiveEntry],
) -> OpponentArchiveEntry:
    candidates = [entry for entry in entries if not entry.protected]
    if not candidates:
        raise ValueError("archive is full and every entry is protected")
    # Oldest logical training state first; identifiers and digests make all
    # remaining ties process-stable.
    return min(
        candidates,
        key=lambda entry: (
            entry.environment_steps,
            entry.update_step,
            entry.checkpoint_id,
            entry.checkpoint_sha256,
        ),
    )


def _existing_immutable_sha256(path: Path) -> str:
    """Hash one existing single-link regular file without following symlinks."""
    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
    nofollow = getattr(os, "O_NOFOLLOW", 0)
    if not nofollow:
        if path.is_symlink():
            raise ValueError(
                "archive checkpoint destination must not be a symlink"
            )
    flags |= nofollow
    try:
        descriptor = os.open(path, flags)
    except OSError as error:
        if error.errno == errno.ELOOP:
            raise ValueError(
                "archive checkpoint destination must not be a symlink"
            ) from error
        raise
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1:
            raise FileExistsError(
                "immutable archive destination must be a single-link "
                f"regular file: {path}"
            )
        digest = hashlib.sha256()
        while payload := os.read(descriptor, 1 << 20):
            digest.update(payload)
        after = os.fstat(descriptor)
        current = os.stat(path, follow_symlinks=False)
        stable_fields = (
            "st_dev",
            "st_ino",
            "st_mode",
            "st_nlink",
            "st_size",
            "st_mtime_ns",
            "st_ctime_ns",
        )
        if any(
            getattr(before, name) != getattr(after, name)
            or getattr(after, name) != getattr(current, name)
            for name in stable_fields
        ):
            raise FileExistsError(
                f"immutable archive destination changed while hashed: {path}"
            )
        return digest.hexdigest()
    finally:
        os.close(descriptor)


def _copy_checkpoint_immutable(
    source: Path, destination: Path, expected_sha256: str
) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        existing_sha256 = _existing_immutable_sha256(destination)
    except FileNotFoundError:
        pass
    else:
        if existing_sha256 != expected_sha256:
            raise FileExistsError(
                f"immutable archive destination already differs: {destination}"
            )
        return
    temporary: Path | None = None
    try:
        with source.open("rb") as input_handle, tempfile.NamedTemporaryFile(
            mode="wb",
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as output_handle:
            temporary = Path(output_handle.name)
            shutil.copyfileobj(input_handle, output_handle, length=1 << 20)
            output_handle.flush()
            os.fsync(output_handle.fileno())
        if file_sha256(temporary) != expected_sha256:
            raise ArchiveFormatError("checkpoint changed while being copied")
        try:
            # The temporary is created in the destination directory, so a hard
            # link is an atomic no-replace publication on the same filesystem.
            # Unlike os.replace, it cannot overwrite an immutable archive file
            # that appears between validation and publication.
            os.link(temporary, destination)
        except FileExistsError:
            if _existing_immutable_sha256(destination) != expected_sha256:
                raise FileExistsError(
                    f"immutable archive destination appeared with other bytes: "
                    f"{destination}"
                )
        else:
            temporary.unlink()
            temporary = None
            if _existing_immutable_sha256(destination) != expected_sha256:
                raise ArchiveFormatError(
                    "published archive checkpoint SHA-256 mismatch"
                )
            _fsync_path(destination.parent)
    finally:
        if temporary is not None:
            try:
                temporary.unlink()
            except FileNotFoundError:
                pass


class PromotionResult(NamedTuple):
    manifest: OpponentArchiveManifest
    entry: OpponentArchiveEntry
    evicted: OpponentArchiveEntry | None


def promote_checkpoint(
    source_checkpoint: str | os.PathLike,
    archive_directory: str | os.PathLike,
    *,
    checkpoint_id: str,
    role: str = ROLE_CHAMPION,
    protected: bool = False,
    manifest: OpponentArchiveManifest | None = None,
    manifest_path: str | os.PathLike | None = None,
    capacity: int = MAX_ARCHIVE_ENTRIES,
    expected_checkpoint_sha256: str | None = None,
) -> PromotionResult:
    """Validate and immutably copy one promoted checkpoint into the archive.

    If ``manifest_path`` is supplied, the new manifest is atomically written
    only after the checkpoint copy is durable.  A caller that already locked
    and authenticated the source should pass ``expected_checkpoint_sha256``;
    publication then cannot silently switch actors or destination names.
    Eviction removes an entry from the manifest but deliberately does not
    delete its external checkpoint.
    """

    _validate_identifier(checkpoint_id, "checkpoint_id")
    if expected_checkpoint_sha256 is not None:
        _validate_digest(
            expected_checkpoint_sha256, "expected_checkpoint_sha256"
        )
    if type(capacity) is not int or not 1 <= capacity <= MAX_ARCHIVE_ENTRIES:
        raise ValueError(f"capacity must be in 1..{MAX_ARCHIVE_ENTRIES}")
    if manifest is None and manifest_path is not None and Path(manifest_path).exists():
        manifest = load_manifest(manifest_path)
    if manifest is not None and not isinstance(manifest, OpponentArchiveManifest):
        raise TypeError("manifest must be OpponentArchiveManifest or None")
    existing = [] if manifest is None else list(manifest.entries)
    if len(existing) > capacity:
        raise ValueError("existing archive exceeds requested capacity")

    source = Path(source_checkpoint)
    candidate = archive_entry_from_checkpoint(
        source,
        checkpoint_id=checkpoint_id,
        role=role,
        protected=protected,
    )
    if (
        expected_checkpoint_sha256 is not None
        and candidate.checkpoint_sha256 != expected_checkpoint_sha256
    ):
        raise ArchiveFormatError(
            "promoted checkpoint SHA-256 differs from the locked expectation"
        )
    for entry in existing:
        if entry.checkpoint_id == candidate.checkpoint_id:
            raise ValueError(f"duplicate archive checkpoint_id {checkpoint_id!r}")
        if entry.checkpoint_sha256 == candidate.checkpoint_sha256:
            raise ValueError("checkpoint is already present in the archive")
        if entry.actor_sha256 == candidate.actor_sha256:
            raise ValueError("actor tree is already present in the archive")
        if entry.abi != candidate.abi:
            raise ValueError("promoted actor ABI differs from the archive ABI")

    evicted = None
    if len(existing) >= capacity:
        evicted = _eviction_candidate(existing)
        existing.remove(evicted)

    archive_directory = Path(archive_directory)
    destination_name = (
        f"{checkpoint_id}-{candidate.checkpoint_sha256[:16]}"
        f"{_CHECKPOINT_SUFFIX}"
    )
    destination = archive_directory / destination_name
    _copy_checkpoint_immutable(
        source, destination, candidate.checkpoint_sha256
    )
    candidate = dataclasses.replace(candidate, path=destination_name)
    entries = tuple(
        sorted((*existing, candidate), key=lambda entry: entry.checkpoint_id)
    )
    next_manifest = OpponentArchiveManifest(entries=entries)
    if manifest_path is not None:
        save_manifest(manifest_path, next_manifest)
    return PromotionResult(next_manifest, candidate, evicted)


# Concise compatibility aliases for callers that use the stage's shorter
# terminology.  The canonical names above remain the serialized contract.
ArchiveEntry = OpponentArchiveEntry
ArchiveManifest = OpponentArchiveManifest
OpponentPopulationConfig = OpponentMixtureConfig
hash_actor_tree = actor_tree_sha256
pfsp_weights = pfsp_probabilities
build_group_plan = plan_opponent_groups
save_archive_manifest = save_manifest
load_archive_manifest = load_manifest
