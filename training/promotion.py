"""Stage 10 promotion evidence, statistics, and fail-closed gates.

This module deliberately does not play games.  It owns the portable boundary
between a matchup runner and a promotion decision:

* a versioned manifest freezes the promotion boards;
* each result is one board-paired candidate/incumbent observation;
* repeated orientations and both seat assignments are clustered by board
  before Student-t inference;
* the full gate requires latest, archive, and scripted-opponent evidence;
* protected regressions require narrowly scoped, auditable overrides.

Promotion seeds are model-selection data.  They must be disjoint from training
and hard-state-mining seeds, and from final Stage 12 evaluation seeds once that
set exists.  :func:`validate_seed_disjointness` provides the common validator.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Iterable, Mapping, Sequence


PROMOTION_SEED_MANIFEST_FORMAT = "generals-bots.promotion-seeds"
PROMOTION_SEED_MANIFEST_VERSION = 1
MATCHUP_RESULT_VERSION = 1
PROMOTION_CONFIG_VERSION = 1
PROMOTION_OVERRIDE_VERSION = 1
PROMOTION_REPORT_FORMAT = "generals-bots.promotion-report"
PROMOTION_REPORT_VERSION = 1

CATEGORY_LATEST = "latest"
CATEGORY_ARCHIVE = "archive"
CATEGORY_SCRIPTS = "scripts"
OPPONENT_CATEGORIES = (
    CATEGORY_LATEST,
    CATEGORY_ARCHIVE,
    CATEGORY_SCRIPTS,
)

PROFILE_FULL = "full"
PROFILE_QUICK = "quick"
PROFILE_INCOMPLETE = "incomplete"
EVALUATION_PROFILES = (PROFILE_FULL, PROFILE_QUICK, PROFILE_INCOMPLETE)

MIN_FULL_ARCHIVE_OPPONENTS = 8
MIN_PRODUCTION_INDEPENDENT_BOARDS = 32
MAX_UINT32 = (1 << 32) - 1

_NONREGRESSION_GATE = "protected_baseline_nonregression"

# Two-sided 95% Student-t critical values.  This is the same frozen table used
# by the Stage 8 and Stage 9 evaluators; interpolation is intentionally avoided.
_T_CRITICAL_95 = (
    12.706204736,
    4.302652730,
    3.182446305,
    2.776445105,
    2.570581836,
    2.446911851,
    2.364624252,
    2.306004135,
    2.262157163,
    2.228138852,
    2.200985160,
    2.178812830,
    2.160368656,
    2.144786688,
    2.131449546,
    2.119905299,
    2.109815578,
    2.100922040,
    2.093024054,
    2.085963447,
    2.079613845,
    2.073873068,
    2.068657610,
    2.063898982,
    2.059538553,
    2.055529439,
    2.051830516,
    2.048407142,
    2.045229642,
    2.042272456,
)
_T_CRITICAL_95_TAIL = (
    (40, 2.021075390),
    (60, 2.000297822),
    (80, 1.990063421),
    (100, 1.983971519),
    (120, 1.979930405),
    (200, 1.971896224),
    (500, 1.964719838),
    (1_000, 1.962339081),
    (10_000, 1.960201240),
    (100_000, 1.959987708),
)


def _require_exact_keys(value: Any, expected: set[str], context: str) -> dict:
    if type(value) is not dict:
        raise TypeError(f"{context} must be an object")
    actual = set(value)
    if actual != expected:
        raise ValueError(
            f"{context} fields mismatch: "
            f"missing={sorted(expected - actual)}, "
            f"extra={sorted(actual - expected)}"
        )
    return value


def _exact_int(
    value: Any,
    context: str,
    *,
    minimum: int | None = None,
    maximum: int | None = None,
) -> int:
    if type(value) is not int:
        raise TypeError(f"{context} must be an integer")
    if minimum is not None and value < minimum:
        raise ValueError(f"{context} must be at least {minimum}")
    if maximum is not None and value > maximum:
        raise ValueError(f"{context} must be at most {maximum}")
    return value


def _finite_float(value: Any, context: str) -> float:
    if type(value) not in (int, float):
        raise TypeError(f"{context} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{context} must be finite")
    return result


def _nonempty_string(value: Any, context: str) -> str:
    if type(value) is not str:
        raise TypeError(f"{context} must be a string")
    if not value or value.strip() != value:
        raise ValueError(
            f"{context} must be nonempty and have no surrounding whitespace"
        )
    return value


def _string_tuple(value: Iterable[str], context: str) -> tuple[str, ...]:
    if isinstance(value, (str, bytes)):
        raise TypeError(f"{context} must be a sequence of strings")
    result = tuple(
        _nonempty_string(item, f"{context}[{index}]")
        for index, item in enumerate(value)
    )
    if len(set(result)) != len(result):
        raise ValueError(f"{context} must not contain duplicates")
    return result


def _canonical_value(value: Any, context: str = "value") -> Any:
    """Return a strict JSON-compatible copy, rejecting lossy coercions."""
    if hasattr(value, "to_dict") and callable(value.to_dict):
        value = value.to_dict()
    if value is None or type(value) in (bool, int, str):
        return value
    if type(value) is float:
        if not math.isfinite(value):
            raise ValueError(f"{context} contains a non-finite number")
        return value
    if type(value) in (list, tuple):
        return [
            _canonical_value(item, f"{context}[{index}]")
            for index, item in enumerate(value)
        ]
    if type(value) is dict:
        normalized = {}
        for key, item in value.items():
            if type(key) is not str:
                raise TypeError(f"{context} object keys must be strings")
            normalized[key] = _canonical_value(item, f"{context}.{key}")
        return normalized
    raise TypeError(
        f"{context} must contain only JSON-compatible values, "
        f"got {type(value).__name__}"
    )


def canonical_json_bytes(value: Any) -> bytes:
    """Serialize one report object with the repository's canonical JSON form."""
    return json.dumps(
        _canonical_value(value),
        allow_nan=False,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


def canonical_json(value: Any) -> str:
    """Return canonical JSON text without a trailing newline."""
    return canonical_json_bytes(value).decode("utf-8")


def canonical_sha256(value: Any) -> str:
    """Hash the canonical JSON bytes for portable report provenance."""
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def _normalize_dimensions(value: Iterable[Sequence[int]]) -> tuple[tuple[int, int], ...]:
    if isinstance(value, (str, bytes)):
        raise TypeError("promotion dimensions must be a sequence")
    dimensions: list[tuple[int, int]] = []
    for index, dimension in enumerate(value):
        if type(dimension) not in (tuple, list) or len(dimension) != 2:
            raise ValueError(
                f"promotion dimensions[{index}] must contain height and width"
            )
        height = _exact_int(
            dimension[0], f"promotion dimensions[{index}].height", minimum=1
        )
        width = _exact_int(
            dimension[1], f"promotion dimensions[{index}].width", minimum=1
        )
        dimensions.append((height, width))
    if not dimensions:
        raise ValueError("promotion dimensions must not be empty")
    if len(set(dimensions)) != len(dimensions):
        raise ValueError("promotion dimensions must not contain duplicates")
    return tuple(dimensions)


def _normalize_seeds(value: Iterable[int], context: str) -> tuple[int, ...]:
    if isinstance(value, (str, bytes)):
        raise TypeError(f"{context} must be a sequence")
    seeds = tuple(
        _exact_int(seed, f"{context}[{index}]", minimum=0, maximum=MAX_UINT32)
        for index, seed in enumerate(value)
    )
    if not seeds:
        raise ValueError(f"{context} must not be empty")
    if len(set(seeds)) != len(seeds):
        raise ValueError(f"{context} must not contain duplicates")
    return seeds


@dataclass(frozen=True)
class PromotionSeedManifest:
    """Immutable board set used for Stage 10 model-selection games."""

    name: str
    seeds: tuple[int, ...]
    dimensions: tuple[tuple[int, int], ...]
    version: int = PROMOTION_SEED_MANIFEST_VERSION
    format: str = PROMOTION_SEED_MANIFEST_FORMAT

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", _nonempty_string(self.name, "manifest name"))
        object.__setattr__(
            self, "seeds", _normalize_seeds(self.seeds, "promotion seeds")
        )
        object.__setattr__(
            self, "dimensions", _normalize_dimensions(self.dimensions)
        )
        if type(self.version) is not int or self.version != PROMOTION_SEED_MANIFEST_VERSION:
            raise ValueError(
                "promotion seed manifest version must equal "
                f"{PROMOTION_SEED_MANIFEST_VERSION}"
            )
        if self.format != PROMOTION_SEED_MANIFEST_FORMAT:
            raise ValueError(
                "promotion seed manifest format must equal "
                f"{PROMOTION_SEED_MANIFEST_FORMAT!r}"
            )

    @property
    def board_count(self) -> int:
        return len(self.seeds) * len(self.dimensions)

    @property
    def board_keys(self) -> tuple[str, ...]:
        return tuple(
            board_key(seed, dimension)
            for dimension in self.dimensions
            for seed in self.seeds
        )

    @property
    def sha256(self) -> str:
        return canonical_sha256(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": self.format,
            "version": self.version,
            "name": self.name,
            "seeds": list(self.seeds),
            "dimensions": [list(dimension) for dimension in self.dimensions],
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "PromotionSeedManifest":
        value = _require_exact_keys(
            value,
            {"format", "version", "name", "seeds", "dimensions"},
            "promotion seed manifest",
        )
        return cls(
            format=value["format"],
            version=value["version"],
            name=value["name"],
            seeds=value["seeds"],
            dimensions=value["dimensions"],
        )


def board_key(seed: int, dimension: Sequence[int]) -> str:
    """Return the canonical independent-board cluster identifier."""
    seed = _exact_int(seed, "board seed", minimum=0, maximum=MAX_UINT32)
    dimensions = _normalize_dimensions((dimension,))
    height, width = dimensions[0]
    return f"{height}x{width}:{seed}"


def validate_seed_disjointness(
    promotion: PromotionSeedManifest | Iterable[int],
    other_seed_sets: Mapping[str, Iterable[int]],
) -> dict[str, Any]:
    """Reject overlap and return canonical evidence for every compared domain.

    ``other_seed_sets`` is intentionally generic.  Callers should include the
    training, hard-mining, and final-evaluation domains that exist at the time
    the report is produced.
    """
    if isinstance(promotion, PromotionSeedManifest):
        promotion_seeds = promotion.seeds
        promotion_sha256 = promotion.sha256
    else:
        promotion_seeds = _normalize_seeds(promotion, "promotion seeds")
        promotion_sha256 = canonical_sha256(list(promotion_seeds))
    if type(other_seed_sets) is not dict:
        raise TypeError("other_seed_sets must be an object")

    promotion_set = set(promotion_seeds)
    domains: dict[str, Any] = {}
    for raw_name in sorted(other_seed_sets):
        name = _nonempty_string(raw_name, "seed domain name")
        values = other_seed_sets[raw_name]
        if isinstance(values, (str, bytes)):
            raise TypeError(f"seed domain {name} must be a sequence")
        normalized = tuple(
            _exact_int(
                seed,
                f"seed domain {name}[{index}]",
                minimum=0,
                maximum=MAX_UINT32,
            )
            for index, seed in enumerate(values)
        )
        if len(set(normalized)) != len(normalized):
            raise ValueError(f"seed domain {name} contains duplicate seeds")
        overlap = sorted(promotion_set.intersection(normalized))
        if overlap:
            raise ValueError(
                f"promotion seeds overlap seed domain {name}: {overlap}"
            )
        domains[name] = {
            "count": len(normalized),
            "sha256": canonical_sha256(list(normalized)),
            "overlap": [],
        }
    return {
        "promotion_seed_count": len(promotion_seeds),
        "promotion_seed_sha256": promotion_sha256,
        "domains": domains,
        "disjoint": True,
    }


@dataclass(frozen=True, order=True)
class OpponentSpec:
    """One expected promotion opponent and its protection status."""

    category: str
    opponent_id: str
    protected: bool = False

    def __post_init__(self) -> None:
        if self.category not in OPPONENT_CATEGORIES:
            raise ValueError(
                f"opponent category must be one of {OPPONENT_CATEGORIES}, "
                f"got {self.category!r}"
            )
        object.__setattr__(
            self,
            "opponent_id",
            _nonempty_string(self.opponent_id, "opponent_id"),
        )
        if type(self.protected) is not bool:
            raise TypeError("opponent protected must be a bool")

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "OpponentSpec":
        value = _require_exact_keys(
            value,
            {"category", "opponent_id", "protected"},
            "opponent specification",
        )
        return cls(**value)


@dataclass(frozen=True)
class MatchupResult:
    """One board-paired candidate outcome against a configured opponent.

    Scores are terminal W/L/D values from the candidate perspective: ``+1``,
    ``-1``, or ``0``.  Archive/script records carry the incumbent's outcome on
    the same board and seat, making their nonregression delta paired by design.
    Latest-self head-to-head records normally leave ``incumbent_score`` null.
    """

    candidate_id: str
    opponent_id: str
    opponent_category: str
    seed: int
    dimension: tuple[int, int]
    candidate_seat: int
    candidate_score: float
    incumbent_score: float | None
    turns: int
    replicate_id: str = "default"
    version: int = MATCHUP_RESULT_VERSION

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "candidate_id",
            _nonempty_string(self.candidate_id, "candidate_id"),
        )
        object.__setattr__(
            self,
            "opponent_id",
            _nonempty_string(self.opponent_id, "opponent_id"),
        )
        if self.opponent_category not in OPPONENT_CATEGORIES:
            raise ValueError(
                f"opponent_category must be one of {OPPONENT_CATEGORIES}"
            )
        object.__setattr__(
            self,
            "seed",
            _exact_int(self.seed, "matchup seed", minimum=0, maximum=MAX_UINT32),
        )
        object.__setattr__(
            self,
            "dimension",
            _normalize_dimensions((self.dimension,))[0],
        )
        object.__setattr__(
            self,
            "candidate_seat",
            _exact_int(self.candidate_seat, "candidate_seat", minimum=0, maximum=1),
        )
        score = _finite_float(self.candidate_score, "candidate_score")
        if score not in (-1.0, 0.0, 1.0):
            raise ValueError("candidate_score must be -1, 0, or 1")
        object.__setattr__(self, "candidate_score", score)
        if self.incumbent_score is not None:
            incumbent_score = _finite_float(
                self.incumbent_score, "incumbent_score"
            )
            if incumbent_score not in (-1.0, 0.0, 1.0):
                raise ValueError("incumbent_score must be -1, 0, or 1")
            object.__setattr__(self, "incumbent_score", incumbent_score)
        object.__setattr__(
            self, "turns", _exact_int(self.turns, "matchup turns", minimum=0)
        )
        object.__setattr__(
            self,
            "replicate_id",
            _nonempty_string(self.replicate_id, "replicate_id"),
        )
        if type(self.version) is not int or self.version != MATCHUP_RESULT_VERSION:
            raise ValueError(
                f"matchup result version must equal {MATCHUP_RESULT_VERSION}"
            )

    @property
    def board_key(self) -> str:
        return board_key(self.seed, self.dimension)

    @property
    def outcome(self) -> str:
        return "win" if self.candidate_score > 0 else (
            "loss" if self.candidate_score < 0 else "draw"
        )

    @property
    def paired_delta(self) -> float | None:
        if self.incumbent_score is None:
            return None
        return self.candidate_score - self.incumbent_score

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "candidate_id": self.candidate_id,
            "opponent_id": self.opponent_id,
            "opponent_category": self.opponent_category,
            "seed": self.seed,
            "dimension": list(self.dimension),
            "board_key": self.board_key,
            "candidate_seat": self.candidate_seat,
            "candidate_score": self.candidate_score,
            "incumbent_score": self.incumbent_score,
            "turns": self.turns,
            "replicate_id": self.replicate_id,
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "MatchupResult":
        value = _require_exact_keys(
            value,
            {
                "version",
                "candidate_id",
                "opponent_id",
                "opponent_category",
                "seed",
                "dimension",
                "board_key",
                "candidate_seat",
                "candidate_score",
                "incumbent_score",
                "turns",
                "replicate_id",
            },
            "matchup result",
        )
        expected_board_key = board_key(value["seed"], value["dimension"])
        if value["board_key"] != expected_board_key:
            raise ValueError(
                "matchup result board_key mismatch: "
                f"got {value['board_key']!r}, expected {expected_board_key!r}"
            )
        fields = dict(value)
        del fields["board_key"]
        return cls(**fields)


def _student_t_critical_95(degrees_of_freedom: int) -> float:
    degrees_of_freedom = _exact_int(
        degrees_of_freedom, "degrees_of_freedom", minimum=1
    )
    if degrees_of_freedom <= len(_T_CRITICAL_95):
        return _T_CRITICAL_95[degrees_of_freedom - 1]
    critical = _T_CRITICAL_95[-1]
    for tabulated_df, candidate in _T_CRITICAL_95_TAIL:
        if degrees_of_freedom < tabulated_df:
            return critical
        critical = candidate
    return critical


def confidence_interval_95(values: Iterable[float]) -> dict[str, Any]:
    """Return a two-sided 95% Student-t interval over independent values."""
    normalized = tuple(
        _finite_float(value, f"confidence values[{index}]")
        for index, value in enumerate(values)
    )
    count = len(normalized)
    mean = math.fsum(normalized) / count if count else 0.0
    if count <= 1:
        low = high = mean
    else:
        squared = math.fsum((value - mean) ** 2 for value in normalized)
        standard_deviation = math.sqrt(squared / (count - 1))
        half_width = (
            _student_t_critical_95(count - 1)
            * standard_deviation
            / math.sqrt(count)
        )
        low, high = mean - half_width, mean + half_width
    return {
        "independent_boards": count,
        "mean": mean,
        "low": low,
        "high": high,
    }


def _cluster_values(
    results: Sequence[MatchupResult],
    selector,
) -> tuple[float, ...]:
    clusters: dict[str, list[float]] = defaultdict(list)
    for result in results:
        value = selector(result)
        if value is not None:
            clusters[result.board_key].append(
                _finite_float(value, "clustered matchup value")
            )
    return tuple(
        math.fsum(clusters[key]) / len(clusters[key])
        for key in sorted(clusters)
    )


def _wdl(results: Sequence[MatchupResult]) -> dict[str, int]:
    wins = sum(result.candidate_score > 0 for result in results)
    losses = sum(result.candidate_score < 0 for result in results)
    draws = len(results) - wins - losses
    return {"wins": wins, "losses": losses, "draws": draws}


def _matchup_bucket(results: Sequence[MatchupResult]) -> dict[str, Any]:
    candidate_values = _cluster_values(results, lambda result: result.candidate_score)
    paired_values = _cluster_values(results, lambda result: result.paired_delta)
    paired_games = sum(result.incumbent_score is not None for result in results)
    seats: dict[str, Any] = {}
    for seat in (0, 1):
        selected = tuple(result for result in results if result.candidate_seat == seat)
        values = _cluster_values(selected, lambda result: result.candidate_score)
        deltas = _cluster_values(selected, lambda result: result.paired_delta)
        seats[str(seat)] = {
            "games": len(selected),
            **_wdl(selected),
            "candidate_score": confidence_interval_95(values),
            "paired_delta": (
                confidence_interval_95(deltas) if deltas else None
            ),
        }
    return {
        "games": len(results),
        **_wdl(results),
        "turns": sum(result.turns for result in results),
        "mean_turns": (
            sum(result.turns for result in results) / len(results)
            if results
            else 0.0
        ),
        "candidate_score": confidence_interval_95(candidate_values),
        "paired_games": paired_games,
        "paired_complete": paired_games == len(results),
        "paired_delta": (
            confidence_interval_95(paired_values) if paired_values else None
        ),
        "seats": seats,
        "both_seats_present": all(seats[str(seat)]["games"] > 0 for seat in (0, 1)),
    }


def _normalize_results(
    results: Iterable[MatchupResult | dict[str, Any]],
) -> tuple[MatchupResult, ...]:
    normalized = tuple(
        result
        if isinstance(result, MatchupResult)
        else MatchupResult.from_dict(result)
        for result in results
    )
    if not normalized:
        raise ValueError("promotion evaluation requires at least one matchup result")
    candidate_ids = {result.candidate_id for result in normalized}
    if len(candidate_ids) != 1:
        raise ValueError("all matchup results must use the same candidate_id")
    record_keys = [
        (
            result.opponent_category,
            result.opponent_id,
            result.board_key,
            result.candidate_seat,
            result.replicate_id,
        )
        for result in normalized
    ]
    if len(set(record_keys)) != len(record_keys):
        raise ValueError("matchup results contain duplicate evaluation records")
    return normalized


def summarize_matchup_matrix(
    results: Iterable[MatchupResult | dict[str, Any]],
) -> dict[str, Any]:
    """Summarize W/L/D and board-clustered confidence intervals."""
    normalized = _normalize_results(results)
    by_category: dict[str, list[MatchupResult]] = defaultdict(list)
    by_opponent: dict[tuple[str, str], list[MatchupResult]] = defaultdict(list)
    for result in normalized:
        by_category[result.opponent_category].append(result)
        by_opponent[(result.opponent_category, result.opponent_id)].append(result)

    category_summaries = {
        category: _matchup_bucket(tuple(by_category.get(category, ())))
        for category in OPPONENT_CATEGORIES
    }
    opponent_summaries = []
    for (category, opponent_id), selected in sorted(by_opponent.items()):
        opponent_summaries.append(
            {
                "category": category,
                "opponent_id": opponent_id,
                **_matchup_bucket(tuple(selected)),
            }
        )
    return {
        "candidate_id": normalized[0].candidate_id,
        "overall": _matchup_bucket(normalized),
        "categories": category_summaries,
        "opponents": opponent_summaries,
    }


# A compact alias is convenient for callers that already use ``summarize`` in
# stage-specific evaluator modules.
summarize_matchups = summarize_matchup_matrix


@dataclass(frozen=True)
class PromotionConfig:
    """Frozen statistical and exact-coverage contract for one promotion run."""

    opponents: tuple[OpponentSpec, ...]
    min_independent_boards: int = MIN_PRODUCTION_INDEPENDENT_BOARDS
    latest_superiority_margin: float = 0.0
    nonregression_tolerance: float = 0.05
    required_seed_domains: tuple[str, ...] = ("training", "hard_mining")
    minimum_archive_opponents: int = MIN_FULL_ARCHIVE_OPPONENTS
    version: int = PROMOTION_CONFIG_VERSION

    def __post_init__(self) -> None:
        opponents = tuple(
            opponent
            if isinstance(opponent, OpponentSpec)
            else OpponentSpec.from_dict(opponent)
            for opponent in self.opponents
        )
        if not opponents:
            raise ValueError("promotion config opponents must not be empty")
        identities = [(opponent.category, opponent.opponent_id) for opponent in opponents]
        if len(set(identities)) != len(identities):
            raise ValueError("promotion config contains duplicate opponents")
        global_ids = [opponent.opponent_id for opponent in opponents]
        if len(set(global_ids)) != len(global_ids):
            raise ValueError("opponent_id values must be unique across categories")
        object.__setattr__(self, "opponents", opponents)
        object.__setattr__(
            self,
            "min_independent_boards",
            _exact_int(
                self.min_independent_boards,
                "min_independent_boards",
                minimum=2,
            ),
        )
        margin = _finite_float(
            self.latest_superiority_margin, "latest_superiority_margin"
        )
        if not -1.0 <= margin <= 1.0:
            raise ValueError("latest_superiority_margin must be in [-1, 1]")
        object.__setattr__(self, "latest_superiority_margin", margin)
        tolerance = _finite_float(
            self.nonregression_tolerance, "nonregression_tolerance"
        )
        if not 0.0 <= tolerance <= 2.0:
            raise ValueError("nonregression_tolerance must be in [0, 2]")
        object.__setattr__(self, "nonregression_tolerance", tolerance)
        object.__setattr__(
            self,
            "required_seed_domains",
            _string_tuple(self.required_seed_domains, "required_seed_domains"),
        )
        archive_minimum = _exact_int(
            self.minimum_archive_opponents,
            "minimum_archive_opponents",
            minimum=MIN_FULL_ARCHIVE_OPPONENTS,
        )
        object.__setattr__(self, "minimum_archive_opponents", archive_minimum)
        if type(self.version) is not int or self.version != PROMOTION_CONFIG_VERSION:
            raise ValueError(
                f"promotion config version must equal {PROMOTION_CONFIG_VERSION}"
            )

    def category(self, category: str) -> tuple[OpponentSpec, ...]:
        if category not in OPPONENT_CATEGORIES:
            raise ValueError(f"unknown opponent category {category!r}")
        return tuple(
            opponent for opponent in self.opponents if opponent.category == category
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "opponents": [opponent.to_dict() for opponent in self.opponents],
            "min_independent_boards": self.min_independent_boards,
            "latest_superiority_margin": self.latest_superiority_margin,
            "nonregression_tolerance": self.nonregression_tolerance,
            "required_seed_domains": list(self.required_seed_domains),
            "minimum_archive_opponents": self.minimum_archive_opponents,
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "PromotionConfig":
        value = _require_exact_keys(
            value,
            {
                "version",
                "opponents",
                "min_independent_boards",
                "latest_superiority_margin",
                "nonregression_tolerance",
                "required_seed_domains",
                "minimum_archive_opponents",
            },
            "promotion config",
        )
        return cls(**value)

    @classmethod
    def from_categories(
        cls,
        *,
        latest: Iterable[str],
        archive: Iterable[str],
        scripts: Iterable[str],
        protected: Iterable[str] = (),
        **kwargs,
    ) -> "PromotionConfig":
        """Build a config while retaining explicit category membership."""
        latest_ids = _string_tuple(latest, "latest opponents")
        archive_ids = _string_tuple(archive, "archive opponents")
        script_ids = _string_tuple(scripts, "script opponents")
        protected_ids = set(_string_tuple(protected, "protected opponents"))
        all_ids = set(latest_ids) | set(archive_ids) | set(script_ids)
        unknown = protected_ids - all_ids
        if unknown:
            raise ValueError(
                f"protected opponents are not configured: {sorted(unknown)}"
            )
        opponents = tuple(
            OpponentSpec(category, opponent_id, opponent_id in protected_ids)
            for category, identities in (
                (CATEGORY_LATEST, latest_ids),
                (CATEGORY_ARCHIVE, archive_ids),
                (CATEGORY_SCRIPTS, script_ids),
            )
            for opponent_id in identities
        )
        return cls(opponents=opponents, **kwargs)


@dataclass(frozen=True)
class PromotionOverride:
    """Explicit acceptance of one measured protected-baseline regression."""

    override_id: str
    opponent_category: str
    opponent_id: str
    reason: str
    approved_by: str
    approved_at: str
    evidence: str
    gate: str = _NONREGRESSION_GATE
    version: int = PROMOTION_OVERRIDE_VERSION

    def __post_init__(self) -> None:
        for name in (
            "override_id",
            "opponent_id",
            "reason",
            "approved_by",
            "approved_at",
            "evidence",
        ):
            object.__setattr__(
                self, name, _nonempty_string(getattr(self, name), name)
            )
        if self.opponent_category not in OPPONENT_CATEGORIES:
            raise ValueError(
                f"override category must be one of {OPPONENT_CATEGORIES}"
            )
        if self.gate != _NONREGRESSION_GATE:
            raise ValueError(
                f"promotion override gate must equal {_NONREGRESSION_GATE!r}"
            )
        if type(self.version) is not int or self.version != PROMOTION_OVERRIDE_VERSION:
            raise ValueError(
                f"promotion override version must equal {PROMOTION_OVERRIDE_VERSION}"
            )
        try:
            parsed = datetime.fromisoformat(self.approved_at.replace("Z", "+00:00"))
        except ValueError as error:
            raise ValueError("approved_at must be an ISO-8601 timestamp") from error
        if parsed.tzinfo is None:
            raise ValueError("approved_at must include a timezone")

    @property
    def identity(self) -> tuple[str, str]:
        return self.opponent_category, self.opponent_id

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "PromotionOverride":
        value = _require_exact_keys(
            value,
            {
                "version",
                "override_id",
                "opponent_category",
                "opponent_id",
                "reason",
                "approved_by",
                "approved_at",
                "evidence",
                "gate",
            },
            "promotion override",
        )
        return cls(**value)


def _coverage_report(
    results: tuple[MatchupResult, ...],
    manifest: PromotionSeedManifest,
    config: PromotionConfig,
) -> dict[str, Any]:
    expected_opponents = {
        (opponent.category, opponent.opponent_id): opponent
        for opponent in config.opponents
    }
    actual_opponents = {
        (result.opponent_category, result.opponent_id) for result in results
    }
    missing_opponents = sorted(set(expected_opponents) - actual_opponents)
    unexpected_opponents = sorted(actual_opponents - set(expected_opponents))

    expected_boards = set(manifest.board_keys)
    unexpected_boards = sorted(
        {result.board_key for result in results} - expected_boards
    )
    expected_cases = {
        (category, opponent_id, board, seat)
        for category, opponent_id in expected_opponents
        for board in expected_boards
        for seat in (0, 1)
    }
    actual_cases = {
        (
            result.opponent_category,
            result.opponent_id,
            result.board_key,
            result.candidate_seat,
        )
        for result in results
    }
    missing_cases = sorted(expected_cases - actual_cases)
    unexpected_cases = sorted(actual_cases - expected_cases)
    missing_categories = [
        category
        for category in OPPONENT_CATEGORIES
        if not config.category(category)
        or not any(result.opponent_category == category for result in results)
    ]

    def case_dict(case):
        category, opponent_id, board, seat = case
        return {
            "category": category,
            "opponent_id": opponent_id,
            "board_key": board,
            "candidate_seat": seat,
        }

    exact = not (
        missing_opponents
        or unexpected_opponents
        or unexpected_boards
        or missing_cases
        or unexpected_cases
        or missing_categories
    )
    return {
        "exact": exact,
        "categories_complete": not missing_categories,
        "both_seats_complete": not missing_cases and not unexpected_cases,
        "missing_categories": missing_categories,
        "missing_opponents": [
            {"category": category, "opponent_id": opponent_id}
            for category, opponent_id in missing_opponents
        ],
        "unexpected_opponents": [
            {"category": category, "opponent_id": opponent_id}
            for category, opponent_id in unexpected_opponents
        ],
        "unexpected_boards": unexpected_boards,
        "missing_cases": [case_dict(case) for case in missing_cases],
        "unexpected_cases": [case_dict(case) for case in unexpected_cases],
        "expected_boards": len(expected_boards),
        "expected_opponents": len(expected_opponents),
    }


def _opponent_summary_map(matrix: dict[str, Any]) -> dict[tuple[str, str], dict]:
    return {
        (summary["category"], summary["opponent_id"]): summary
        for summary in matrix["opponents"]
    }


def _normalize_overrides(
    overrides: Iterable[PromotionOverride | dict[str, Any]],
) -> tuple[PromotionOverride, ...]:
    normalized = tuple(
        override
        if isinstance(override, PromotionOverride)
        else PromotionOverride.from_dict(override)
        for override in overrides
    )
    ids = [override.override_id for override in normalized]
    if len(set(ids)) != len(ids):
        raise ValueError("promotion override_id values must be unique")
    identities = [override.identity for override in normalized]
    if len(set(identities)) != len(identities):
        raise ValueError("only one override may target each protected baseline")
    return normalized


def build_promotion_report(
    candidate_id: str,
    manifest: PromotionSeedManifest | dict[str, Any],
    results: Iterable[MatchupResult | dict[str, Any]],
    config: PromotionConfig | dict[str, Any],
    *,
    profile: str = PROFILE_FULL,
    evaluation_complete: bool = True,
    other_seed_sets: Mapping[str, Iterable[int]] | None = None,
    overrides: Iterable[PromotionOverride | dict[str, Any]] = (),
) -> dict[str, Any]:
    """Build one canonical, fail-closed Stage 10 promotion decision report."""
    candidate_id = _nonempty_string(candidate_id, "candidate_id")
    if not isinstance(manifest, PromotionSeedManifest):
        manifest = PromotionSeedManifest.from_dict(manifest)
    if not isinstance(config, PromotionConfig):
        config = PromotionConfig.from_dict(config)
    normalized = _normalize_results(results)
    if normalized[0].candidate_id != candidate_id:
        raise ValueError("report candidate_id does not match matchup results")
    if profile not in EVALUATION_PROFILES:
        raise ValueError(
            f"promotion profile must be one of {EVALUATION_PROFILES}"
        )
    if type(evaluation_complete) is not bool:
        raise TypeError("evaluation_complete must be a bool")
    normalized_overrides = _normalize_overrides(overrides)

    seed_evidence = validate_seed_disjointness(
        manifest, {} if other_seed_sets is None else other_seed_sets
    )
    supplied_seed_domains = set(seed_evidence["domains"])
    missing_seed_domains = sorted(
        name
        for name in config.required_seed_domains
        if name not in supplied_seed_domains
        or seed_evidence["domains"][name]["count"] == 0
    )

    matrix = summarize_matchup_matrix(normalized)
    coverage = _coverage_report(normalized, manifest, config)
    summary_by_opponent = _opponent_summary_map(matrix)
    configured = {
        (opponent.category, opponent.opponent_id): opponent
        for opponent in config.opponents
    }
    overrides_by_identity = {
        override.identity: override for override in normalized_overrides
    }

    opponent_gates: list[dict[str, Any]] = []
    used_override_ids: set[str] = set()
    for identity, opponent in sorted(configured.items()):
        summary = summary_by_opponent.get(identity)
        if summary is None:
            opponent_gates.append(
                {
                    "category": opponent.category,
                    "opponent_id": opponent.opponent_id,
                    "protected": opponent.protected,
                    "sample_sufficient": False,
                    "pairing_complete": False,
                    "measured_passed": False,
                    "override_id": None,
                    "effective_passed": False,
                    "reason": "missing_results",
                }
            )
            continue

        candidate_ci = summary["candidate_score"]
        sample_sufficient = (
            candidate_ci["independent_boards"] >= config.min_independent_boards
            and all(
                summary["seats"][str(seat)]["candidate_score"][
                    "independent_boards"
                ]
                >= config.min_independent_boards
                for seat in (0, 1)
            )
        )
        if opponent.category == CATEGORY_LATEST:
            pairing_complete = True
            measured_passed = (
                sample_sufficient
                and candidate_ci["low"] > config.latest_superiority_margin
            )
            reason = (
                "latest_superiority"
                if measured_passed
                else "latest_superiority_not_demonstrated"
            )
        else:
            pairing_complete = summary["paired_complete"]
            delta = summary["paired_delta"]
            measured_passed = (
                sample_sufficient
                and pairing_complete
                and delta is not None
                and delta["low"] >= -config.nonregression_tolerance
            )
            reason = (
                "paired_nonregression"
                if measured_passed
                else (
                    "paired_evidence_incomplete"
                    if not pairing_complete or delta is None
                    else "paired_nonregression_not_demonstrated"
                )
            )

        applicable_override = None
        requested_override = overrides_by_identity.get(identity)
        # Only a sufficiently sampled, completely paired, measured regression
        # against an explicitly protected baseline may be overridden.  Missing
        # evidence, latest-superiority failures, and unprotected failures stay
        # fail-closed.
        override_eligible = (
            opponent.category != CATEGORY_LATEST
            and opponent.protected
            and sample_sufficient
            and pairing_complete
            and not measured_passed
        )
        if requested_override is not None and override_eligible:
            applicable_override = requested_override
            used_override_ids.add(requested_override.override_id)
        effective_passed = measured_passed or applicable_override is not None
        opponent_gates.append(
            {
                "category": opponent.category,
                "opponent_id": opponent.opponent_id,
                "protected": opponent.protected,
                "sample_sufficient": sample_sufficient,
                "pairing_complete": pairing_complete,
                "measured_passed": measured_passed,
                "override_id": (
                    None
                    if applicable_override is None
                    else applicable_override.override_id
                ),
                "effective_passed": effective_passed,
                "reason": (
                    "explicit_regression_override"
                    if applicable_override is not None
                    else reason
                ),
            }
        )

    configured_protected = {
        identity for identity, opponent in configured.items() if opponent.protected
    }
    invalid_override_ids = sorted(
        override.override_id
        for override in normalized_overrides
        if override.identity not in configured_protected
    )
    unused_override_ids = sorted(
        override.override_id
        for override in normalized_overrides
        if override.override_id not in used_override_ids
        and override.override_id not in invalid_override_ids
    )
    override_audit_clean = not invalid_override_ids and not unused_override_ids

    gates_by_category = {
        category: all(
            gate["effective_passed"]
            for gate in opponent_gates
            if gate["category"] == category
        )
        and any(gate["category"] == category for gate in opponent_gates)
        for category in OPPONENT_CATEGORIES
    }
    archive_count = len(config.category(CATEGORY_ARCHIVE))
    profile_eligible = profile == PROFILE_FULL and evaluation_complete
    gates = {
        "full_profile": profile_eligible,
        "seed_disjointness_evidenced": not missing_seed_domains,
        "exact_coverage": coverage["exact"],
        "latest_gate": gates_by_category[CATEGORY_LATEST],
        "archive_gate": gates_by_category[CATEGORY_ARCHIVE],
        "scripts_gate": gates_by_category[CATEGORY_SCRIPTS],
        "minimum_archive_population": (
            archive_count >= config.minimum_archive_opponents
            and archive_count >= MIN_FULL_ARCHIVE_OPPONENTS
        ),
        "protected_baseline_nonregression": all(
            gate["effective_passed"]
            for gate in opponent_gates
            if gate["protected"]
        ),
        "override_audit_clean": override_audit_clean,
    }
    # Listing all three category gates here is intentional: latest-only
    # evidence can never satisfy ``passed``.
    gates["passed"] = all(gates.values())

    report = {
        "format": PROMOTION_REPORT_FORMAT,
        "version": PROMOTION_REPORT_VERSION,
        "candidate_id": candidate_id,
        "profile": profile,
        "evaluation_complete": evaluation_complete,
        "seed_manifest": manifest.to_dict(),
        "seed_manifest_sha256": manifest.sha256,
        "seed_disjointness": {
            **seed_evidence,
            "required_domains": list(config.required_seed_domains),
            "missing_required_domains": missing_seed_domains,
        },
        "config": config.to_dict(),
        "matrix": matrix,
        "coverage": coverage,
        "opponent_gates": opponent_gates,
        "overrides": {
            "records": [override.to_dict() for override in normalized_overrides],
            "used_override_ids": sorted(used_override_ids),
            "unused_override_ids": unused_override_ids,
            "invalid_override_ids": invalid_override_ids,
            "audit_clean": override_audit_clean,
        },
        "gates": gates,
    }
    # Exercise strict JSON validation before handing the report to a caller.
    canonical_json_bytes(report)
    return report


def promotion_report_sha256(report: Mapping[str, Any]) -> str:
    """Validate the report envelope and hash its canonical JSON bytes."""
    validate_promotion_report(report)
    return canonical_sha256(dict(report))


def validate_promotion_report(report: Mapping[str, Any]) -> None:
    """Validate the strict envelope and self-consistency of a built report."""
    value = _require_exact_keys(
        dict(report) if isinstance(report, Mapping) else report,
        {
            "format",
            "version",
            "candidate_id",
            "profile",
            "evaluation_complete",
            "seed_manifest",
            "seed_manifest_sha256",
            "seed_disjointness",
            "config",
            "matrix",
            "coverage",
            "opponent_gates",
            "overrides",
            "gates",
        },
        "promotion report",
    )
    if value["format"] != PROMOTION_REPORT_FORMAT:
        raise ValueError("promotion report format mismatch")
    if value["version"] != PROMOTION_REPORT_VERSION:
        raise ValueError("promotion report version mismatch")
    candidate_id = _nonempty_string(value["candidate_id"], "candidate_id")
    if value["profile"] not in EVALUATION_PROFILES:
        raise ValueError("promotion report profile mismatch")
    if type(value["evaluation_complete"]) is not bool:
        raise TypeError("promotion report evaluation_complete must be a bool")
    manifest = PromotionSeedManifest.from_dict(value["seed_manifest"])
    if value["seed_manifest_sha256"] != manifest.sha256:
        raise ValueError("promotion report seed manifest digest mismatch")
    PromotionConfig.from_dict(value["config"])
    if type(value["matrix"]) is not dict:
        raise TypeError("promotion report matrix must be an object")
    if value["matrix"].get("candidate_id") != candidate_id:
        raise ValueError("promotion report matrix candidate mismatch")
    if type(value["gates"]) is not dict or "passed" not in value["gates"]:
        raise ValueError("promotion report gates must contain passed")
    if type(value["gates"]["passed"]) is not bool:
        raise TypeError("promotion report gates.passed must be a bool")
    canonical_json_bytes(value)


# ``evaluate_promotion`` names the semantic operation, while
# ``build_promotion_report`` makes clear that no gameplay is executed.
evaluate_promotion = build_promotion_report
