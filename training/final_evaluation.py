"""Pure-Python evidence contracts for the final held-out evaluation.

This module deliberately does not import JAX or play games.  It owns the
portable boundary between Stage 12 evaluation runners and the final decision:

* a versioned manifest freezes explicit ``(seed, height, width)`` boards;
* named seed domains prove that those seeds were not used before evaluation;
* typed JAX and C++ records share one strict, versioned row schema;
* full-profile coverage is the exact board/opponent/seat Cartesian product;
* C++ subprocess evidence is an exact, paired-seat subset of that product;
* confidence intervals resample independent boards, never individual seats;
* canonical JSON can be reconstructed and authenticated from the raw rows.

Synthetic or quick-profile evidence is useful for plumbing, but the final gate
is intentionally impossible to pass unless the profile is ``full``.
"""

from __future__ import annotations

import dataclasses
import functools
import hashlib
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, ClassVar, Iterable, Mapping, Sequence

import numpy as np

from competition.action_trace import (
    ACTION_TRACE_CONTRACT,
    ACTION_TRACE_SUMMARY_CONTRACT,
    action_trace_sha256 as compute_action_trace_sha256,
)
from training.script_catalog import SCRIPT_NAMES as BUNDLED_SCRIPT_NAMES


MANIFEST_FORMAT = "generals-bots.final-evaluation-manifest"
MANIFEST_VERSION = 1
SEED_EVIDENCE_FORMAT = "generals-bots.final-evaluation-seed-evidence"
SEED_EVIDENCE_VERSION = 1
CONFIG_FORMAT = "generals-bots.final-evaluation-config"
CONFIG_VERSION = 1
GAME_RECORD_VERSION = 3
REPORT_FORMAT = "generals-bots.final-evaluation-report"
REPORT_VERSION = 3

RUNNER_JAX = "jax"
RUNNER_CPP = "cpp"
RUNNERS = (RUNNER_JAX, RUNNER_CPP)

CATEGORY_BUNDLED = "bundled"
CATEGORY_LATEST = "latest"
CATEGORY_PROTECTED = "protected"
CATEGORY_EXPLOITER = "exploiter"
CATEGORY_HARD = "hard"
CATEGORY_ABLATION = "ablation"
OPPONENT_CATEGORIES = (
    CATEGORY_BUNDLED,
    CATEGORY_LATEST,
    CATEGORY_PROTECTED,
    CATEGORY_EXPLOITER,
    CATEGORY_HARD,
    CATEGORY_ABLATION,
)

ABLATION_NO_BUILD = "no_build"
ABLATION_NO_TACTICAL = "no_tactical"
ABLATION_NO_ENSEMBLE = "no_ensemble"
REQUIRED_ABLATIONS = (
    ABLATION_NO_BUILD,
    ABLATION_NO_TACTICAL,
    ABLATION_NO_ENSEMBLE,
)

PROFILE_FULL = "full"
PROFILE_QUICK = "quick"
PROFILES = (PROFILE_FULL, PROFILE_QUICK)

REQUIRED_SEED_DOMAINS = (
    "training",
    "curriculum",
    "hard_mining",
    "model_selection",
)

MIN_BOARD_SIDE = 18
MAX_BOARD_SIDE = 21
TURN_LIMIT = 1200
MAX_UINT32 = (1 << 32) - 1
MAX_UINT64 = (1 << 64) - 1

# These are immutable eligibility boundaries for a final Stage 12 report.  A
# configuration may demand more evidence or tighter latency, but it cannot
# weaken these values and still pass the final gate.
FINAL_MINIMUM_INDEPENDENT_BOARDS = 32
FINAL_MINIMUM_CPP_BOARD_PAIRS = 32
FINAL_MINIMUM_BOOTSTRAP_RESAMPLES = 10_000
# The configurable margin is the floor for selected bundled/scripted
# baselines. Checkpoint opponents use the separate category policy below.
FINAL_MINIMUM_BASELINE_MARGIN = 0.0
FINAL_LATEST_PROTECTED_BASELINE_MARGIN = -0.05
FINAL_MAXIMUM_CPP_FIRST_REPLY_MS = 10_000.0
FINAL_MAXIMUM_CPP_STEADY_P99_MS = 100.0

BASELINE_GATE_CATEGORIES = (
    CATEGORY_BUNDLED,
    CATEGORY_LATEST,
    CATEGORY_PROTECTED,
)
BASELINE_REPORT_ONLY_CATEGORIES = (
    CATEGORY_EXPLOITER,
    CATEGORY_HARD,
    CATEGORY_ABLATION,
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
    # Avoid two canonical encodings for the same statistical zero.
    return 0.0 if result == 0.0 else result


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
    if len(result) != len(set(result)):
        raise ValueError(f"{context} must not contain duplicates")
    return result


def _canonical_value(value: Any, context: str = "value") -> Any:
    if hasattr(value, "to_dict") and callable(value.to_dict):
        value = value.to_dict()
    if value is None or type(value) in (bool, int, str):
        return value
    if type(value) is float:
        if not math.isfinite(value):
            raise ValueError(f"{context} contains a non-finite number")
        return 0.0 if value == 0.0 else value
    if type(value) in (list, tuple):
        return [
            _canonical_value(item, f"{context}[{index}]")
            for index, item in enumerate(value)
        ]
    if type(value) is dict:
        normalized: dict[str, Any] = {}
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
    """Serialize strict JSON with stable key ordering and no insignificant space."""

    return json.dumps(
        _canonical_value(value),
        allow_nan=False,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


def canonical_json(value: Any) -> str:
    return canonical_json_bytes(value).decode("utf-8")


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


@dataclass(frozen=True, order=True)
class BoardCase:
    """One independently generated held-out board."""

    seed: int
    height: int
    width: int

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "seed",
            _exact_int(self.seed, "board seed", minimum=0, maximum=MAX_UINT32),
        )
        object.__setattr__(
            self,
            "height",
            _exact_int(
                self.height,
                "board height",
                minimum=MIN_BOARD_SIDE,
                maximum=MAX_BOARD_SIDE,
            ),
        )
        object.__setattr__(
            self,
            "width",
            _exact_int(
                self.width,
                "board width",
                minimum=MIN_BOARD_SIDE,
                maximum=MAX_BOARD_SIDE,
            ),
        )

    @property
    def board_key(self) -> str:
        return f"{self.height}x{self.width}:{self.seed}"

    @property
    def dimension_key(self) -> str:
        return f"{self.height}x{self.width}"

    def to_dict(self) -> dict[str, int]:
        return {
            "seed": self.seed,
            "height": self.height,
            "width": self.width,
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "BoardCase":
        value = _require_exact_keys(
            value, {"seed", "height", "width"}, "held-out board case"
        )
        return cls(**value)


def _normalize_board_cases(
    cases: Iterable[BoardCase | Mapping[str, Any] | Sequence[int]],
) -> tuple[BoardCase, ...]:
    if isinstance(cases, (str, bytes)):
        raise TypeError("held-out board cases must be a sequence")
    normalized: list[BoardCase] = []
    for index, case in enumerate(cases):
        if isinstance(case, BoardCase):
            normalized.append(case)
        elif type(case) is dict:
            normalized.append(BoardCase.from_dict(case))
        elif type(case) in (tuple, list) and len(case) == 3:
            normalized.append(BoardCase(case[0], case[1], case[2]))
        else:
            raise TypeError(
                f"held-out board cases[{index}] must be BoardCase, an object, "
                "or a (seed, height, width) triple"
            )
    if not normalized:
        raise ValueError("held-out board cases must not be empty")
    keys = [case.board_key for case in normalized]
    if len(keys) != len(set(keys)):
        raise ValueError("held-out board cases must not contain duplicates")
    seeds = [case.seed for case in normalized]
    if len(seeds) != len(set(seeds)):
        raise ValueError(
            "held-out board cases must use one independent seed per board"
        )
    return tuple(sorted(normalized, key=lambda case: case.board_key))


@dataclass(frozen=True)
class HeldOutManifest:
    """Versioned, canonical list of explicit final-evaluation boards."""

    name: str
    cases: tuple[BoardCase, ...]
    version: int = MANIFEST_VERSION
    format: str = MANIFEST_FORMAT

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", _nonempty_string(self.name, "manifest name"))
        object.__setattr__(self, "cases", _normalize_board_cases(self.cases))
        if type(self.version) is not int or self.version != MANIFEST_VERSION:
            raise ValueError(
                f"held-out manifest version must equal {MANIFEST_VERSION}"
            )
        if self.format != MANIFEST_FORMAT:
            raise ValueError(
                f"held-out manifest format must equal {MANIFEST_FORMAT!r}"
            )

    @property
    def board_keys(self) -> tuple[str, ...]:
        return tuple(case.board_key for case in self.cases)

    @property
    def seeds(self) -> tuple[int, ...]:
        return tuple(sorted({case.seed for case in self.cases}))

    @property
    def sha256(self) -> str:
        return canonical_sha256(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": self.format,
            "version": self.version,
            "name": self.name,
            "cases": [case.to_dict() for case in self.cases],
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "HeldOutManifest":
        value = _require_exact_keys(
            value,
            {"format", "version", "name", "cases"},
            "held-out manifest",
        )
        return cls(**value)


@dataclass(frozen=True, order=True)
class SeedDomain:
    name: str
    seeds: tuple[int, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", _nonempty_string(self.name, "seed domain name"))
        if isinstance(self.seeds, (str, bytes)):
            raise TypeError(f"seed domain {self.name!r} must be a sequence")
        seeds = tuple(
            _exact_int(
                seed,
                f"seed domain {self.name}[{index}]",
                minimum=0,
                maximum=MAX_UINT32,
            )
            for index, seed in enumerate(self.seeds)
        )
        if len(seeds) != len(set(seeds)):
            raise ValueError(f"seed domain {self.name!r} contains duplicate seeds")
        object.__setattr__(self, "seeds", tuple(sorted(seeds)))

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "seeds": list(self.seeds)}


def _normalize_seed_domains(
    value: Mapping[str, Iterable[int]] | Iterable[SeedDomain | Mapping[str, Any]],
) -> tuple[SeedDomain, ...]:
    if isinstance(value, Mapping):
        domains = tuple(SeedDomain(name, tuple(seeds)) for name, seeds in value.items())
    else:
        if isinstance(value, (str, bytes)):
            raise TypeError("seed evidence domains must be an object or sequence")
        normalized: list[SeedDomain] = []
        for index, domain in enumerate(value):
            if isinstance(domain, SeedDomain):
                normalized.append(domain)
            elif type(domain) is dict:
                domain = _require_exact_keys(
                    domain, {"name", "seeds"}, f"seed domains[{index}]"
                )
                normalized.append(SeedDomain(domain["name"], domain["seeds"]))
            else:
                raise TypeError(
                    f"seed domains[{index}] must be SeedDomain or an object"
                )
        domains = tuple(normalized)
    names = [domain.name for domain in domains]
    if len(names) != len(set(names)):
        raise ValueError("seed evidence contains duplicate domain names")
    missing = sorted(set(REQUIRED_SEED_DOMAINS) - set(names))
    if missing:
        raise ValueError(f"seed evidence missing required domains: {missing}")
    return tuple(sorted(domains, key=lambda domain: domain.name))


@dataclass(frozen=True)
class SeedEvidence:
    """Raw seed lists needed to audit final-evaluation disjointness."""

    domains: tuple[SeedDomain, ...]
    version: int = SEED_EVIDENCE_VERSION
    format: str = SEED_EVIDENCE_FORMAT

    def __post_init__(self) -> None:
        object.__setattr__(self, "domains", _normalize_seed_domains(self.domains))
        if type(self.version) is not int or self.version != SEED_EVIDENCE_VERSION:
            raise ValueError(
                f"seed evidence version must equal {SEED_EVIDENCE_VERSION}"
            )
        if self.format != SEED_EVIDENCE_FORMAT:
            raise ValueError(
                f"seed evidence format must equal {SEED_EVIDENCE_FORMAT!r}"
            )

    @classmethod
    def from_mapping(cls, domains: Mapping[str, Iterable[int]]) -> "SeedEvidence":
        return cls(domains)  # type: ignore[arg-type]

    @property
    def domain_map(self) -> dict[str, tuple[int, ...]]:
        return {domain.name: domain.seeds for domain in self.domains}

    def validate_disjoint(self, manifest: HeldOutManifest) -> dict[str, Any]:
        held_out = set(manifest.seeds)
        summaries: dict[str, Any] = {}
        for domain in self.domains:
            overlap = sorted(held_out.intersection(domain.seeds))
            if overlap:
                raise ValueError(
                    f"held-out seeds overlap seed domain {domain.name}: {overlap}"
                )
            summaries[domain.name] = {
                "count": len(domain.seeds),
                "sha256": canonical_sha256(list(domain.seeds)),
                "overlap": [],
            }
        empty_required_domains = sorted(
            domain
            for domain in REQUIRED_SEED_DOMAINS
            if not self.domain_map[domain]
        )
        return {
            "held_out_seed_count": len(manifest.seeds),
            "held_out_seed_sha256": canonical_sha256(list(manifest.seeds)),
            "domains": summaries,
            "empty_required_domains": empty_required_domains,
            "required_domains_nonempty": not empty_required_domains,
            "disjoint": True,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": self.format,
            "version": self.version,
            "domains": [domain.to_dict() for domain in self.domains],
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "SeedEvidence":
        value = _require_exact_keys(
            value,
            {"format", "version", "domains"},
            "final-evaluation seed evidence",
        )
        return cls(**value)


@dataclass(frozen=True, order=True)
class OpponentSpec:
    opponent_id: str
    category: str

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "opponent_id",
            _nonempty_string(self.opponent_id, "opponent_id"),
        )
        if self.category not in OPPONENT_CATEGORIES:
            raise ValueError(
                f"opponent category must be one of {OPPONENT_CATEGORIES}, "
                f"got {self.category!r}"
            )

    def to_dict(self) -> dict[str, str]:
        return {"opponent_id": self.opponent_id, "category": self.category}

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "OpponentSpec":
        value = _require_exact_keys(
            value, {"opponent_id", "category"}, "opponent specification"
        )
        return cls(**value)


def _normalize_opponents(
    value: Iterable[OpponentSpec | Mapping[str, Any]],
) -> tuple[OpponentSpec, ...]:
    if isinstance(value, (str, bytes)):
        raise TypeError("opponents must be a sequence")
    opponents = tuple(
        opponent
        if isinstance(opponent, OpponentSpec)
        else OpponentSpec.from_dict(opponent)  # type: ignore[arg-type]
        for opponent in value
    )
    if not opponents:
        raise ValueError("opponents must not be empty")
    identities = [opponent.opponent_id for opponent in opponents]
    if len(identities) != len(set(identities)):
        raise ValueError("opponent_id values must be globally unique")
    categories = {opponent.category for opponent in opponents}
    missing_categories = sorted(set(OPPONENT_CATEGORIES) - categories)
    if missing_categories:
        raise ValueError(
            "full evaluation config is missing opponent categories: "
            f"{missing_categories}"
        )
    ablations = {
        opponent.opponent_id
        for opponent in opponents
        if opponent.category == CATEGORY_ABLATION
    }
    required = set(REQUIRED_ABLATIONS)
    if ablations != required:
        raise ValueError(
            "ablation opponents must be exactly "
            f"{sorted(required)}; missing={sorted(required - ablations)}, "
            f"extra={sorted(ablations - required)}"
        )
    category_order = {category: index for index, category in enumerate(OPPONENT_CATEGORIES)}
    return tuple(
        sorted(
            opponents,
            key=lambda opponent: (
                category_order[opponent.category],
                opponent.opponent_id,
            ),
        )
    )


@dataclass(frozen=True)
class EvaluationConfig:
    """Frozen statistical and coverage policy for one final evaluation."""

    candidate_id: str
    opponents: tuple[OpponentSpec, ...]
    minimum_baseline_ids: tuple[str, ...]
    minimum_independent_boards: int = 32
    minimum_baseline_margin: float = 0.0
    minimum_cpp_board_pairs: int = 32
    maximum_cpp_first_reply_ms: float = 10_000.0
    maximum_cpp_steady_p99_ms: float = 100.0
    bootstrap_resamples: int = 10_000
    bootstrap_seed: int = 0
    version: int = CONFIG_VERSION
    format: str = CONFIG_FORMAT

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "candidate_id",
            _nonempty_string(self.candidate_id, "candidate_id"),
        )
        opponents = _normalize_opponents(self.opponents)
        object.__setattr__(self, "opponents", opponents)
        baseline_ids = _string_tuple(
            self.minimum_baseline_ids, "minimum_baseline_ids"
        )
        if not baseline_ids:
            raise ValueError("minimum_baseline_ids must not be empty")
        by_id = {opponent.opponent_id: opponent for opponent in opponents}
        unknown = sorted(set(baseline_ids) - set(by_id))
        if unknown:
            raise ValueError(f"minimum baselines are not configured: {unknown}")
        invalid = sorted(
            opponent_id
            for opponent_id in baseline_ids
            if by_id[opponent_id].category == CATEGORY_ABLATION
        )
        if invalid:
            raise ValueError(
                f"actor ablations cannot be minimum baselines: {invalid}"
            )
        object.__setattr__(self, "minimum_baseline_ids", tuple(sorted(baseline_ids)))
        object.__setattr__(
            self,
            "minimum_independent_boards",
            _exact_int(
                self.minimum_independent_boards,
                "minimum_independent_boards",
                minimum=1,
            ),
        )
        margin = _finite_float(
            self.minimum_baseline_margin, "minimum_baseline_margin"
        )
        if not -1.0 <= margin <= 1.0:
            raise ValueError("minimum_baseline_margin must be in [-1, 1]")
        object.__setattr__(self, "minimum_baseline_margin", margin)
        object.__setattr__(
            self,
            "minimum_cpp_board_pairs",
            _exact_int(
                self.minimum_cpp_board_pairs,
                "minimum_cpp_board_pairs",
                minimum=1,
            ),
        )
        first_limit = _finite_float(
            self.maximum_cpp_first_reply_ms, "maximum_cpp_first_reply_ms"
        )
        if first_limit <= 0.0:
            raise ValueError("maximum_cpp_first_reply_ms must be positive")
        object.__setattr__(self, "maximum_cpp_first_reply_ms", first_limit)
        p99_limit = _finite_float(
            self.maximum_cpp_steady_p99_ms, "maximum_cpp_steady_p99_ms"
        )
        if p99_limit <= 0.0:
            raise ValueError("maximum_cpp_steady_p99_ms must be positive")
        object.__setattr__(self, "maximum_cpp_steady_p99_ms", p99_limit)
        object.__setattr__(
            self,
            "bootstrap_resamples",
            _exact_int(
                self.bootstrap_resamples,
                "bootstrap_resamples",
                minimum=1,
            ),
        )
        object.__setattr__(
            self,
            "bootstrap_seed",
            _exact_int(
                self.bootstrap_seed,
                "bootstrap_seed",
                minimum=0,
                maximum=MAX_UINT64,
            ),
        )
        if type(self.version) is not int or self.version != CONFIG_VERSION:
            raise ValueError(
                f"final-evaluation config version must equal {CONFIG_VERSION}"
            )
        if self.format != CONFIG_FORMAT:
            raise ValueError(
                f"final-evaluation config format must equal {CONFIG_FORMAT!r}"
            )

    @property
    def opponent_map(self) -> dict[str, OpponentSpec]:
        return {opponent.opponent_id: opponent for opponent in self.opponents}

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": self.format,
            "version": self.version,
            "candidate_id": self.candidate_id,
            "opponents": [opponent.to_dict() for opponent in self.opponents],
            "minimum_baseline_ids": list(self.minimum_baseline_ids),
            "minimum_independent_boards": self.minimum_independent_boards,
            "minimum_baseline_margin": self.minimum_baseline_margin,
            "minimum_cpp_board_pairs": self.minimum_cpp_board_pairs,
            "maximum_cpp_first_reply_ms": self.maximum_cpp_first_reply_ms,
            "maximum_cpp_steady_p99_ms": self.maximum_cpp_steady_p99_ms,
            "bootstrap_resamples": self.bootstrap_resamples,
            "bootstrap_seed": self.bootstrap_seed,
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "EvaluationConfig":
        value = _require_exact_keys(
            value,
            {
                "format",
                "version",
                "candidate_id",
                "opponents",
                "minimum_baseline_ids",
                "minimum_independent_boards",
                "minimum_baseline_margin",
                "minimum_cpp_board_pairs",
                "maximum_cpp_first_reply_ms",
                "maximum_cpp_steady_p99_ms",
                "bootstrap_resamples",
                "bootstrap_seed",
            },
            "final-evaluation config",
        )
        return cls(**value)


@dataclass(frozen=True)
class _GameRecord:
    """Shared immutable fields for JAX and C++ game evidence."""

    RUNNER: ClassVar[str]

    candidate_id: str
    opponent_id: str
    board: BoardCase
    candidate_seat: int
    score: int
    turns: int
    version: int = GAME_RECORD_VERSION
    action_trace_sha256: str = ""
    # Detailed turn evidence is transient runner state. It is deliberately
    # excluded from equality and the canonical report; runners stream it to an
    # authenticated sidecar and retain only the aggregate above in each row.
    action_digests: tuple[str, ...] = dataclasses.field(
        default=(), compare=False, repr=False
    )

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "candidate_id",
            _nonempty_string(self.candidate_id, "game candidate_id"),
        )
        object.__setattr__(
            self,
            "opponent_id",
            _nonempty_string(self.opponent_id, "game opponent_id"),
        )
        if not isinstance(self.board, BoardCase):
            if type(self.board) is not dict:
                raise TypeError("game board must be BoardCase or an object")
            object.__setattr__(self, "board", BoardCase.from_dict(self.board))
        object.__setattr__(
            self,
            "candidate_seat",
            _exact_int(
                self.candidate_seat,
                "candidate_seat",
                minimum=0,
                maximum=1,
            ),
        )
        score = _exact_int(self.score, "game score", minimum=-1, maximum=1)
        if score not in (-1, 0, 1):
            raise ValueError("game score must be -1, 0, or 1")
        object.__setattr__(self, "score", score)
        object.__setattr__(
            self,
            "turns",
            _exact_int(self.turns, "game turns", minimum=0, maximum=TURN_LIMIT),
        )
        if type(self.version) is not int or self.version != GAME_RECORD_VERSION:
            raise ValueError(f"game record version must equal {GAME_RECORD_VERSION}")
        if type(self.action_trace_sha256) is not str:
            raise TypeError("game action_trace_sha256 must be a string")
        if self.action_trace_sha256 and (
            len(self.action_trace_sha256) != 64
            or any(
                character not in "0123456789abcdef"
                for character in self.action_trace_sha256
            )
        ):
            raise ValueError(
                "game action_trace_sha256 must be empty or a lowercase "
                "SHA-256 hex string"
            )
        if type(self.action_digests) is not tuple:
            raise TypeError("game action_digests must be a tuple")
        if self.action_digests and len(self.action_digests) != self.turns:
            raise ValueError(
                "nonempty game action_digests must contain exactly one digest per turn"
            )
        for digest in self.action_digests:
            if (
                type(digest) is not str
                or len(digest) != 64
                or any(character not in "0123456789abcdef" for character in digest)
            ):
                raise ValueError(
                    "game action_digests must contain lowercase SHA-256 hex strings"
                )
        if self.action_digests:
            computed = compute_action_trace_sha256(self.action_digests)
            if self.action_trace_sha256 and self.action_trace_sha256 != computed:
                raise ValueError(
                    "game action_trace_sha256 does not match action_digests"
                )
            object.__setattr__(self, "action_trace_sha256", computed)

    @property
    def runner(self) -> str:
        return type(self).RUNNER

    @property
    def board_key(self) -> str:
        return self.board.board_key

    @property
    def dimension_key(self) -> str:
        return self.board.dimension_key

    @property
    def outcome(self) -> str:
        if self.score > 0:
            return "win"
        if self.score < 0:
            return "loss"
        return "draw"

    @property
    def record_key(self) -> tuple[str, str, str, int]:
        return self.runner, self.board_key, self.opponent_id, self.candidate_seat

    @property
    def case_key(self) -> tuple[str, str, int]:
        return self.board_key, self.opponent_id, self.candidate_seat

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "runner": self.runner,
            "candidate_id": self.candidate_id,
            "opponent_id": self.opponent_id,
            "board": self.board.to_dict(),
            "board_key": self.board_key,
            "candidate_seat": self.candidate_seat,
            "score": self.score,
            "turns": self.turns,
            "action_trace_sha256": self.action_trace_sha256,
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]):
        value = _require_exact_keys(
            value,
            {
                "version",
                "runner",
                "candidate_id",
                "opponent_id",
                "board",
                "board_key",
                "candidate_seat",
                "score",
                "turns",
                "action_trace_sha256",
            },
            f"{cls.RUNNER} game record",
        )
        if value["runner"] != cls.RUNNER:
            raise ValueError(
                f"game record runner must equal {cls.RUNNER!r}, "
                f"got {value['runner']!r}"
            )
        board = BoardCase.from_dict(value["board"])
        if value["board_key"] != board.board_key:
            raise ValueError(
                "game record board_key mismatch: "
                f"got {value['board_key']!r}, expected {board.board_key!r}"
            )
        return cls(
            candidate_id=value["candidate_id"],
            opponent_id=value["opponent_id"],
            board=board,
            candidate_seat=value["candidate_seat"],
            score=value["score"],
            turns=value["turns"],
            version=value["version"],
            action_trace_sha256=value["action_trace_sha256"],
        )


@dataclass(frozen=True)
class JaxGameRecord(_GameRecord):
    RUNNER: ClassVar[str] = RUNNER_JAX


@dataclass(frozen=True)
class CppGameRecord(_GameRecord):
    RUNNER: ClassVar[str] = RUNNER_CPP

    protocol_faults: int = 0
    illegal_actions: int = 0
    forfeited: bool = False
    clean_eof: bool = True
    first_reply_ms: float = 0.0
    steady_p99_ms: float = 0.0

    def __post_init__(self) -> None:
        super().__post_init__()
        object.__setattr__(
            self,
            "protocol_faults",
            _exact_int(self.protocol_faults, "C++ protocol_faults", minimum=0),
        )
        object.__setattr__(
            self,
            "illegal_actions",
            _exact_int(self.illegal_actions, "C++ illegal_actions", minimum=0),
        )
        if type(self.forfeited) is not bool:
            raise TypeError("C++ forfeited must be a bool")
        if type(self.clean_eof) is not bool:
            raise TypeError("C++ clean_eof must be a bool")
        first_reply_ms = _finite_float(self.first_reply_ms, "C++ first_reply_ms")
        if first_reply_ms < 0.0:
            raise ValueError("C++ first_reply_ms must be nonnegative")
        object.__setattr__(self, "first_reply_ms", first_reply_ms)
        steady_p99_ms = _finite_float(self.steady_p99_ms, "C++ steady_p99_ms")
        if steady_p99_ms < 0.0:
            raise ValueError("C++ steady_p99_ms must be nonnegative")
        object.__setattr__(self, "steady_p99_ms", steady_p99_ms)

    def to_dict(self) -> dict[str, Any]:
        return {
            **super().to_dict(),
            "protocol_faults": self.protocol_faults,
            "illegal_actions": self.illegal_actions,
            "forfeited": self.forfeited,
            "clean_eof": self.clean_eof,
            "first_reply_ms": self.first_reply_ms,
            "steady_p99_ms": self.steady_p99_ms,
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "CppGameRecord":
        value = _require_exact_keys(
            value,
            {
                "version",
                "runner",
                "candidate_id",
                "opponent_id",
                "board",
                "board_key",
                "candidate_seat",
                "score",
                "turns",
                "protocol_faults",
                "illegal_actions",
                "forfeited",
                "clean_eof",
                "first_reply_ms",
                "steady_p99_ms",
                "action_trace_sha256",
            },
            "cpp game record",
        )
        if value["runner"] != RUNNER_CPP:
            raise ValueError(
                f"game record runner must equal {RUNNER_CPP!r}, "
                f"got {value['runner']!r}"
            )
        board = BoardCase.from_dict(value["board"])
        if value["board_key"] != board.board_key:
            raise ValueError(
                "game record board_key mismatch: "
                f"got {value['board_key']!r}, expected {board.board_key!r}"
            )
        return cls(
            candidate_id=value["candidate_id"],
            opponent_id=value["opponent_id"],
            board=board,
            candidate_seat=value["candidate_seat"],
            score=value["score"],
            turns=value["turns"],
            version=value["version"],
            protocol_faults=value["protocol_faults"],
            illegal_actions=value["illegal_actions"],
            forfeited=value["forfeited"],
            clean_eof=value["clean_eof"],
            first_reply_ms=value["first_reply_ms"],
            steady_p99_ms=value["steady_p99_ms"],
            action_trace_sha256=value["action_trace_sha256"],
        )


GameRecord = JaxGameRecord | CppGameRecord


def game_record_from_dict(value: dict[str, Any]) -> GameRecord:
    if type(value) is not dict:
        raise TypeError("game record must be an object")
    runner = value.get("runner")
    if runner == RUNNER_JAX:
        return JaxGameRecord.from_dict(value)
    if runner == RUNNER_CPP:
        return CppGameRecord.from_dict(value)
    raise ValueError(f"game record runner must be one of {RUNNERS}, got {runner!r}")


def _normalize_records(
    records: Iterable[GameRecord | Mapping[str, Any]],
    candidate_id: str,
) -> tuple[GameRecord, ...]:
    if isinstance(records, (str, bytes)):
        raise TypeError("game records must be a sequence")
    normalized = tuple(
        record
        if isinstance(record, (JaxGameRecord, CppGameRecord))
        else game_record_from_dict(record)  # type: ignore[arg-type]
        for record in records
    )
    if not normalized:
        raise ValueError("final evaluation requires at least one game record")
    wrong_candidates = sorted(
        {record.candidate_id for record in normalized if record.candidate_id != candidate_id}
    )
    if wrong_candidates:
        raise ValueError(
            "game records do not match configured candidate_id; "
            f"unexpected={wrong_candidates}"
        )
    keys = [record.record_key for record in normalized]
    if len(keys) != len(set(keys)):
        counts: dict[tuple[str, str, str, int], int] = defaultdict(int)
        for key in keys:
            counts[key] += 1
        duplicates = sorted(key for key, count in counts.items() if count > 1)
        raise ValueError(f"game records contain duplicate evaluation rows: {duplicates}")
    runner_order = {runner: index for index, runner in enumerate(RUNNERS)}
    return tuple(
        sorted(
            normalized,
            key=lambda record: (
                runner_order[record.runner],
                record.board_key,
                record.opponent_id,
                record.candidate_seat,
            ),
        )
    )


def _profile_scope(
    manifest: HeldOutManifest,
    config: EvaluationConfig,
    profile: str,
) -> tuple[tuple[BoardCase, ...], tuple[OpponentSpec, ...]]:
    if profile not in PROFILES:
        raise ValueError(f"evaluation profile must be one of {PROFILES}")
    if profile == PROFILE_FULL:
        return manifest.cases, config.opponents

    # A quick profile is deterministic and bounded: one board, one opponent per
    # category, all named minimum baselines, and all required ablations.
    selected_ids = set(config.minimum_baseline_ids) | set(REQUIRED_ABLATIONS)
    for category in OPPONENT_CATEGORIES:
        selected_ids.add(
            next(
                opponent.opponent_id
                for opponent in config.opponents
                if opponent.category == category
            )
        )
    opponents = tuple(
        opponent
        for opponent in config.opponents
        if opponent.opponent_id in selected_ids
    )
    return (manifest.cases[0],), opponents


def expected_jax_case_keys(
    manifest: HeldOutManifest,
    config: EvaluationConfig,
    profile: str = PROFILE_FULL,
) -> tuple[tuple[str, str, int], ...]:
    """Return canonical ``(board_key, opponent_id, seat)`` coverage keys."""

    boards, opponents = _profile_scope(manifest, config, profile)
    return tuple(
        (board.board_key, opponent.opponent_id, seat)
        for board in boards
        for opponent in opponents
        for seat in (0, 1)
    )


def _case_key_dict(key: tuple[str, str, int]) -> dict[str, Any]:
    board_key, opponent_id, seat = key
    return {
        "board_key": board_key,
        "opponent_id": opponent_id,
        "candidate_seat": seat,
    }


def _pair_key_dict(
    key: tuple[str, str], missing_seats: Sequence[int] | None = None
) -> dict[str, Any]:
    board_key, opponent_id = key
    result: dict[str, Any] = {
        "board_key": board_key,
        "opponent_id": opponent_id,
    }
    if missing_seats is not None:
        result["missing_seats"] = list(missing_seats)
    return result


def coverage_report(
    manifest: HeldOutManifest,
    config: EvaluationConfig,
    records: Iterable[GameRecord],
    *,
    profile: str = PROFILE_FULL,
) -> dict[str, Any]:
    """Validate exact JAX coverage and the exact paired-seat C++ subset."""

    normalized = tuple(records)
    expected_jax = set(expected_jax_case_keys(manifest, config, profile))
    universe = {
        (board.board_key, opponent.opponent_id, seat)
        for board in manifest.cases
        for opponent in config.opponents
        for seat in (0, 1)
    }
    actual_jax = {
        record.case_key for record in normalized if record.runner == RUNNER_JAX
    }
    actual_cpp = {
        record.case_key for record in normalized if record.runner == RUNNER_CPP
    }
    missing_jax_action_traces = sorted(
        record.case_key
        for record in normalized
        if record.runner == RUNNER_JAX
        and record.case_key in expected_jax
        and not record.action_trace_sha256
    )

    missing_jax = sorted(expected_jax - actual_jax)
    unexpected_jax = sorted(actual_jax - expected_jax)
    unexpected_cpp = sorted(actual_cpp - universe)

    cpp_seats: dict[tuple[str, str], set[int]] = defaultdict(set)
    for board_key, opponent_id, seat in actual_cpp:
        if (board_key, opponent_id, seat) in universe:
            cpp_seats[(board_key, opponent_id)].add(seat)
    incomplete_cpp_pairs = sorted(
        (pair, sorted({0, 1} - seats))
        for pair, seats in cpp_seats.items()
        if seats != {0, 1}
    )
    complete_cpp_pairs = sorted(
        pair for pair, seats in cpp_seats.items() if seats == {0, 1}
    )

    jax_by_key = {
        record.case_key: record
        for record in normalized
        if record.runner == RUNNER_JAX
    }
    cpp_jax_action_mismatches: list[dict[str, Any]] = []
    cpp_jax_outcome_differences: list[dict[str, Any]] = []
    unsafe_cpp_rows: list[dict[str, Any]] = []
    for record in normalized:
        if record.runner != RUNNER_CPP or record.case_key not in universe:
            continue
        if not isinstance(record, CppGameRecord):
            raise TypeError("C++ runner row must be CppGameRecord")
        runtime_failures = []
        if record.turns == 0:
            runtime_failures.append("no_applied_turns")
        if record.protocol_faults != 0:
            runtime_failures.append("protocol_faults")
        if record.illegal_actions != 0:
            runtime_failures.append("illegal_actions")
        if record.forfeited:
            runtime_failures.append("forfeited")
        if not record.clean_eof:
            runtime_failures.append("unclean_eof")
        if record.first_reply_ms > config.maximum_cpp_first_reply_ms:
            runtime_failures.append("first_reply_deadline")
        if record.steady_p99_ms > config.maximum_cpp_steady_p99_ms:
            runtime_failures.append("steady_p99_deadline")
        if runtime_failures:
            unsafe_cpp_rows.append(
                {
                    **_case_key_dict(record.case_key),
                    "failures": runtime_failures,
                    "protocol_faults": record.protocol_faults,
                    "illegal_actions": record.illegal_actions,
                    "forfeited": record.forfeited,
                    "clean_eof": record.clean_eof,
                    "first_reply_ms": record.first_reply_ms,
                    "steady_p99_ms": record.steady_p99_ms,
                }
            )
        reference = jax_by_key.get(record.case_key)
        if reference is None:
            cpp_jax_action_mismatches.append(
                {**_case_key_dict(record.case_key), "reason": "missing_jax_reference"}
            )
            cpp_jax_outcome_differences.append(
                {**_case_key_dict(record.case_key), "reason": "missing_jax_reference"}
            )
            continue
        if record.score != reference.score or record.turns != reference.turns:
            cpp_jax_outcome_differences.append(
                {
                    **_case_key_dict(record.case_key),
                    "reason": "outcome_mismatch",
                    "jax": {"score": reference.score, "turns": reference.turns},
                    "cpp": {"score": record.score, "turns": record.turns},
                }
            )
        if not reference.action_trace_sha256:
            cpp_jax_action_mismatches.append(
                {
                    **_case_key_dict(record.case_key),
                    "reason": "missing_jax_action_trace",
                }
            )
            continue
        if not record.action_trace_sha256:
            cpp_jax_action_mismatches.append(
                {
                    **_case_key_dict(record.case_key),
                    "reason": "missing_cpp_action_trace",
                }
            )
            continue
        if reference.action_trace_sha256 != record.action_trace_sha256:
            cpp_jax_action_mismatches.append(
                {
                    **_case_key_dict(record.case_key),
                    "reason": "action_trace_mismatch",
                    "jax_action_trace_sha256": reference.action_trace_sha256,
                    "cpp_action_trace_sha256": record.action_trace_sha256,
                }
            )

    exact_jax = not missing_jax and not unexpected_jax
    exact_cpp_subset = not unexpected_cpp and not incomplete_cpp_pairs
    cpp_jax_action_exact = not cpp_jax_action_mismatches
    cpp_runtime_safe = not unsafe_cpp_rows
    return {
        "jax": {
            "expected_rows": len(expected_jax),
            "actual_rows": len(actual_jax),
            "missing": [_case_key_dict(key) for key in missing_jax],
            "unexpected": [_case_key_dict(key) for key in unexpected_jax],
            "missing_action_traces": [
                _case_key_dict(key) for key in missing_jax_action_traces
            ],
            "action_traces_complete": not missing_jax_action_traces,
            "exact": exact_jax,
        },
        "cpp": {
            "actual_rows": len(actual_cpp),
            "complete_board_opponent_pairs": len(complete_cpp_pairs),
            "distinct_boards": len({board for board, _ in complete_cpp_pairs}),
            "unexpected": [_case_key_dict(key) for key in unexpected_cpp],
            "incomplete_pairs": [
                _pair_key_dict(pair, missing) for pair, missing in incomplete_cpp_pairs
            ],
            "exact_paired_subset": exact_cpp_subset,
            "minimum_required_pairs": config.minimum_cpp_board_pairs,
            "minimum_coverage_met": (
                len(complete_cpp_pairs) >= config.minimum_cpp_board_pairs
            ),
            "action_trace_contract": ACTION_TRACE_CONTRACT,
            "action_trace_summary_contract": ACTION_TRACE_SUMMARY_CONTRACT,
            "jax_action_parity_mismatches": cpp_jax_action_mismatches,
            "jax_action_parity_exact": cpp_jax_action_exact,
            "jax_outcome_differences": cpp_jax_outcome_differences,
            "jax_outcome_exact": not cpp_jax_outcome_differences,
            "runtime_limits_ms": {
                "first_reply": config.maximum_cpp_first_reply_ms,
                "steady_p99": config.maximum_cpp_steady_p99_ms,
            },
            "unsafe_runtime_rows": unsafe_cpp_rows,
            "runtime_safe": cpp_runtime_safe,
        },
        "exact": bool(
            exact_jax and exact_cpp_subset and cpp_jax_action_exact and cpp_runtime_safe
        ),
    }


class _SplitMix64:
    """Tiny specified PRNG so bootstrap results do not depend on Python RNG."""

    _MASK = (1 << 64) - 1

    def __init__(self, seed: int):
        self.state = seed & self._MASK

    def next(self) -> int:
        self.state = (self.state + 0x9E3779B97F4A7C15) & self._MASK
        value = self.state
        value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & self._MASK
        value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & self._MASK
        return (value ^ (value >> 31)) & self._MASK


def _percentile(sorted_values: Sequence[float], probability: float) -> float:
    if len(sorted_values) == 0:
        raise ValueError("percentile requires at least one value")
    position = (len(sorted_values) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return sorted_values[lower]
    fraction = position - lower
    return (
        sorted_values[lower] * (1.0 - fraction)
        + sorted_values[upper] * fraction
    )


def _derived_bootstrap_seed(seed: int, label: str) -> int:
    payload = f"stage12-bootstrap-v1\0{seed}\0{label}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little")


def bootstrap_score_ci(
    values: Iterable[float],
    *,
    resamples: int = 10_000,
    seed: int = 0,
    label: str = "score",
) -> dict[str, Any]:
    """Return a deterministic percentile CI over independent board scores."""

    normalized = tuple(
        _finite_float(value, f"bootstrap values[{index}]")
        for index, value in enumerate(values)
    )
    if not normalized:
        raise ValueError("bootstrap confidence interval requires at least one value")
    resamples = _exact_int(resamples, "bootstrap resamples", minimum=1)
    seed = _exact_int(seed, "bootstrap seed", minimum=0, maximum=MAX_UINT64)
    label = _nonempty_string(label, "bootstrap label")
    mean, low, high, derived_seed = _bootstrap_score_statistics(
        normalized,
        resamples,
        seed,
        label,
    )
    count = len(normalized)
    return {
        "method": "deterministic_board_cluster_percentile_bootstrap",
        "confidence": 0.95,
        "independent_boards": count,
        "resamples": resamples,
        "seed": seed,
        "derived_seed": derived_seed,
        "mean": 0.0 if mean == 0.0 else mean,
        "low": 0.0 if low == 0.0 else low,
        "high": 0.0 if high == 0.0 else high,
    }


@functools.lru_cache(maxsize=2_048)
def _bootstrap_score_statistics(
    normalized: tuple[float, ...],
    resamples: int,
    seed: int,
    label: str,
) -> tuple[float, float, float, int]:
    """Compute one bootstrap once and vectorize its specified SplitMix64 draws.

    Final-evaluation scores are integers clustered across exactly two seats, so
    their board means are exact multiples of one half. Summing those scaled
    integers keeps the vectorized result bit-for-bit equivalent to ``fsum``.
    The generic public helper retains ``fsum`` for other numeric inputs.
    """

    count = len(normalized)
    mean = math.fsum(normalized) / count
    derived_seed = _derived_bootstrap_seed(seed, label)
    samples = np.empty(resamples, dtype=np.float64)
    values = np.asarray(normalized, dtype=np.float64)
    doubled = values * 2.0
    exact_half_scores = bool(np.all(doubled == np.rint(doubled)))
    scaled_values = np.rint(doubled).astype(np.int64) if exact_half_scores else None

    # Bound the temporary index matrix while retaining one contiguous SplitMix
    # stream. Typical final runs need only one block (10k x 32 draws).
    maximum_draws_per_block = 1_000_000
    rows_per_block = max(1, maximum_draws_per_block // count)
    increment = np.uint64(0x9E3779B97F4A7C15)
    mask_multiplier_1 = np.uint64(0xBF58476D1CE4E5B9)
    mask_multiplier_2 = np.uint64(0x94D049BB133111EB)
    initial_state = np.uint64(derived_seed)
    modulus = np.uint64(count)

    for row_start in range(0, resamples, rows_per_block):
        row_stop = min(resamples, row_start + rows_per_block)
        draw_start = row_start * count
        draw_count = (row_stop - row_start) * count
        offsets = np.arange(
            draw_start + 1,
            draw_start + draw_count + 1,
            dtype=np.uint64,
        )
        states = initial_state + increment * offsets
        mixed = states
        mixed = ((mixed ^ (mixed >> np.uint64(30))) * mask_multiplier_1)
        mixed = ((mixed ^ (mixed >> np.uint64(27))) * mask_multiplier_2)
        mixed ^= mixed >> np.uint64(31)
        indices = (mixed % modulus).astype(np.intp).reshape(-1, count)
        if scaled_values is not None:
            totals = np.sum(scaled_values[indices], axis=1, dtype=np.int64)
            samples[row_start:row_stop] = totals / (2.0 * count)
        else:
            sampled = values[indices]
            samples[row_start:row_stop] = np.fromiter(
                (math.fsum(row) / count for row in sampled),
                dtype=np.float64,
                count=row_stop - row_start,
            )

    samples.sort()
    low = float(_percentile(samples, 0.025))
    high = float(_percentile(samples, 0.975))
    return mean, low, high, derived_seed


def _wdl(records: Sequence[GameRecord]) -> dict[str, int]:
    wins = sum(record.score > 0 for record in records)
    losses = sum(record.score < 0 for record in records)
    draws = len(records) - wins - losses
    return {"wins": wins, "losses": losses, "draws": draws}


def _clustered_scores(records: Sequence[GameRecord]) -> tuple[float, ...]:
    clusters: dict[str, list[float]] = defaultdict(list)
    for record in records:
        clusters[record.board_key].append(float(record.score))
    return tuple(
        math.fsum(clusters[key]) / len(clusters[key]) for key in sorted(clusters)
    )


def _bucket(
    records: Sequence[GameRecord],
    config: EvaluationConfig,
    label: str,
) -> dict[str, Any]:
    if not records:
        return {
            "games": 0,
            "wins": 0,
            "losses": 0,
            "draws": 0,
            "turns": 0,
            "mean_turns": 0.0,
            "score_ci": None,
        }
    turns = sum(record.turns for record in records)
    return {
        "games": len(records),
        **_wdl(records),
        "turns": turns,
        "mean_turns": turns / len(records),
        "score_ci": bootstrap_score_ci(
            _clustered_scores(records),
            resamples=config.bootstrap_resamples,
            seed=config.bootstrap_seed,
            label=label,
        ),
    }


def summarize_records(
    records: Iterable[GameRecord],
    config: EvaluationConfig,
    *,
    runner: str,
) -> dict[str, Any]:
    """Summarize one runner with board-clustered score intervals."""

    if runner not in RUNNERS:
        raise ValueError(f"runner must be one of {RUNNERS}")
    selected = tuple(record for record in records if record.runner == runner)
    opponent_map = config.opponent_map
    unknown_opponent_ids = sorted(
        {record.opponent_id for record in selected} - set(opponent_map)
    )
    if unknown_opponent_ids:
        raise ValueError(
            f"{runner} records reference unconfigured opponents: "
            f"{unknown_opponent_ids}"
        )
    by_seat = {
        str(seat): tuple(
            record for record in selected if record.candidate_seat == seat
        )
        for seat in (0, 1)
    }
    dimensions = sorted({record.dimension_key for record in selected})
    by_dimension = {
        dimension: tuple(
            record for record in selected if record.dimension_key == dimension
        )
        for dimension in dimensions
    }
    by_category = {
        category: tuple(
            record
            for record in selected
            if opponent_map[record.opponent_id].category == category
        )
        for category in OPPONENT_CATEGORIES
    }
    opponents = []
    for opponent in config.opponents:
        opponent_records = tuple(
            record for record in selected if record.opponent_id == opponent.opponent_id
        )
        opponents.append(
            {
                "opponent_id": opponent.opponent_id,
                "category": opponent.category,
                **_bucket(
                    opponent_records,
                    config,
                    f"{runner}:opponent:{opponent.opponent_id}",
                ),
            }
        )
    return {
        "runner": runner,
        "overall": _bucket(selected, config, f"{runner}:overall"),
        "seats": {
            seat: _bucket(rows, config, f"{runner}:seat:{seat}")
            for seat, rows in by_seat.items()
        },
        "dimensions": {
            dimension: _bucket(
                rows, config, f"{runner}:dimension:{dimension}"
            )
            for dimension, rows in by_dimension.items()
        },
        "categories": {
            category: _bucket(
                rows, config, f"{runner}:category:{category}"
            )
            for category, rows in by_category.items()
        },
        "opponents": opponents,
    }


def _minimum_baseline_report(
    jax_summary: dict[str, Any], config: EvaluationConfig
) -> dict[str, Any]:
    summaries = {
        summary["opponent_id"]: summary for summary in jax_summary["opponents"]
    }
    selected_ids = set(config.minimum_baseline_ids)
    decisions: list[dict[str, Any]] = []
    for opponent in config.opponents:
        summary = summaries[opponent.opponent_id]
        interval = summary["score_ci"]
        sample_sufficient = bool(
            interval is not None
            and interval["independent_boards"] >= config.minimum_independent_boards
        )
        if opponent.category == CATEGORY_BUNDLED:
            margin: float | None = config.minimum_baseline_margin
        elif opponent.category in (CATEGORY_LATEST, CATEGORY_PROTECTED):
            margin = FINAL_LATEST_PROTECTED_BASELINE_MARGIN
        else:
            margin = None
        selected = opponent.opponent_id in selected_ids
        gated = bool(selected and margin is not None)
        meets_threshold = (
            None
            if margin is None
            else bool(sample_sufficient and interval["low"] > margin)
        )
        decisions.append(
            {
                "opponent_id": opponent.opponent_id,
                "category": opponent.category,
                "selected": selected,
                "policy": "required" if gated else "report_only",
                "sample_sufficient": sample_sufficient,
                "margin": margin,
                "low": None if interval is None else interval["low"],
                "meets_threshold": meets_threshold,
                "passed": meets_threshold if gated else None,
            }
        )
    required = [item for item in decisions if item["policy"] == "required"]
    return {
        "opponents": decisions,
        "required_opponent_ids": [item["opponent_id"] for item in required],
        "passed": bool(required and all(item["passed"] for item in required)),
    }


def final_policy_lock_report(
    config: EvaluationConfig | Mapping[str, Any],
) -> dict[str, Any]:
    """Report whether a config preserves every immutable final-run boundary."""

    if not isinstance(config, EvaluationConfig):
        config = EvaluationConfig.from_dict(config)  # type: ignore[arg-type]
    selected_ids = set(config.minimum_baseline_ids)
    selected_gated_ids = sorted(
        opponent.opponent_id
        for opponent in config.opponents
        if opponent.opponent_id in selected_ids
        and opponent.category in BASELINE_GATE_CATEGORIES
    )
    selected_report_only_ids = sorted(
        opponent.opponent_id
        for opponent in config.opponents
        if opponent.opponent_id in selected_ids
        and opponent.category in BASELINE_REPORT_ONLY_CATEGORIES
    )
    configured_bundled_ids = sorted(
        opponent.opponent_id
        for opponent in config.opponents
        if opponent.category == CATEGORY_BUNDLED
    )
    required_bundled_ids = sorted(BUNDLED_SCRIPT_NAMES)
    missing_bundled_catalog_ids = sorted(
        set(required_bundled_ids) - set(configured_bundled_ids)
    )
    unexpected_bundled_catalog_ids = sorted(
        set(configured_bundled_ids) - set(required_bundled_ids)
    )
    complete_bundled_catalog = bool(
        not missing_bundled_catalog_ids
        and not unexpected_bundled_catalog_ids
    )
    missing_bundled_ids = sorted(set(required_bundled_ids) - selected_ids)
    selected_latest_or_protected_ids = sorted(
        opponent.opponent_id
        for opponent in config.opponents
        if opponent.opponent_id in selected_ids
        and opponent.category in (CATEGORY_LATEST, CATEGORY_PROTECTED)
    )
    complete_selected_suite = bool(
        complete_bundled_catalog
        and not missing_bundled_ids
        and selected_latest_or_protected_ids
    )
    checks = {
        "minimum_independent_boards": (
            config.minimum_independent_boards
            >= FINAL_MINIMUM_INDEPENDENT_BOARDS
        ),
        "minimum_cpp_board_pairs": (
            config.minimum_cpp_board_pairs >= FINAL_MINIMUM_CPP_BOARD_PAIRS
        ),
        "bootstrap_resamples": (
            config.bootstrap_resamples >= FINAL_MINIMUM_BOOTSTRAP_RESAMPLES
        ),
        "minimum_baseline_margin": (
            config.minimum_baseline_margin >= FINAL_MINIMUM_BASELINE_MARGIN
        ),
        "maximum_cpp_first_reply_ms": (
            config.maximum_cpp_first_reply_ms
            <= FINAL_MAXIMUM_CPP_FIRST_REPLY_MS
        ),
        "maximum_cpp_steady_p99_ms": (
            config.maximum_cpp_steady_p99_ms
            <= FINAL_MAXIMUM_CPP_STEADY_P99_MS
        ),
        "all_bundled_minimum_baselines": not missing_bundled_ids,
        "complete_bundled_opponent_catalog": complete_bundled_catalog,
        "latest_or_protected_minimum_baseline": bool(
            selected_latest_or_protected_ids
        ),
        "selected_minimum_baseline_suite": complete_selected_suite,
    }
    return {
        "minimums": {
            "minimum_independent_boards": FINAL_MINIMUM_INDEPENDENT_BOARDS,
            "minimum_cpp_board_pairs": FINAL_MINIMUM_CPP_BOARD_PAIRS,
            "bootstrap_resamples": FINAL_MINIMUM_BOOTSTRAP_RESAMPLES,
            "minimum_baseline_margin": FINAL_MINIMUM_BASELINE_MARGIN,
            "latest_protected_baseline_margin": (
                FINAL_LATEST_PROTECTED_BASELINE_MARGIN
            ),
        },
        "maximums": {
            "maximum_cpp_first_reply_ms": FINAL_MAXIMUM_CPP_FIRST_REPLY_MS,
            "maximum_cpp_steady_p99_ms": FINAL_MAXIMUM_CPP_STEADY_P99_MS,
        },
        "selected_gated_minimum_baseline_ids": selected_gated_ids,
        "selected_report_only_opponent_ids": selected_report_only_ids,
        "configured_bundled_opponent_ids": configured_bundled_ids,
        "required_bundled_minimum_baseline_ids": required_bundled_ids,
        "required_bundled_opponent_count": len(BUNDLED_SCRIPT_NAMES),
        "missing_bundled_catalog_ids": missing_bundled_catalog_ids,
        "unexpected_bundled_catalog_ids": unexpected_bundled_catalog_ids,
        "missing_bundled_minimum_baseline_ids": missing_bundled_ids,
        "selected_latest_or_protected_minimum_baseline_ids": (
            selected_latest_or_protected_ids
        ),
        "observed": {
            "minimum_independent_boards": config.minimum_independent_boards,
            "minimum_cpp_board_pairs": config.minimum_cpp_board_pairs,
            "bootstrap_resamples": config.bootstrap_resamples,
            "minimum_baseline_margin": config.minimum_baseline_margin,
            "maximum_cpp_first_reply_ms": config.maximum_cpp_first_reply_ms,
            "maximum_cpp_steady_p99_ms": config.maximum_cpp_steady_p99_ms,
            "minimum_baseline_ids": list(config.minimum_baseline_ids),
        },
        "checks": checks,
        "passed": all(checks.values()),
    }


def build_evaluation_document(
    manifest: HeldOutManifest | Mapping[str, Any],
    config: EvaluationConfig | Mapping[str, Any],
    seed_evidence: SeedEvidence | Mapping[str, Iterable[int]] | Mapping[str, Any],
    records: Iterable[GameRecord | Mapping[str, Any]],
    *,
    profile: str = PROFILE_FULL,
) -> dict[str, Any]:
    """Build one canonical, fail-closed final-evaluation report document."""

    if not isinstance(manifest, HeldOutManifest):
        manifest = HeldOutManifest.from_dict(manifest)  # type: ignore[arg-type]
    if not isinstance(config, EvaluationConfig):
        config = EvaluationConfig.from_dict(config)  # type: ignore[arg-type]
    if not isinstance(seed_evidence, SeedEvidence):
        if type(seed_evidence) is dict and set(seed_evidence) == {
            "format",
            "version",
            "domains",
        }:
            seed_evidence = SeedEvidence.from_dict(seed_evidence)  # type: ignore[arg-type]
        else:
            seed_evidence = SeedEvidence.from_mapping(seed_evidence)  # type: ignore[arg-type]
    if profile not in PROFILES:
        raise ValueError(f"evaluation profile must be one of {PROFILES}")
    seed_report = seed_evidence.validate_disjoint(manifest)
    normalized = _normalize_records(records, config.candidate_id)
    coverage = coverage_report(
        manifest, config, normalized, profile=profile
    )
    summaries = {
        runner: summarize_records(normalized, config, runner=runner)
        for runner in RUNNERS
    }
    baseline = _minimum_baseline_report(summaries[RUNNER_JAX], config)
    policy_lock = final_policy_lock_report(config)
    gates = {
        "full_profile": profile == PROFILE_FULL,
        "seed_disjointness": seed_report["disjoint"],
        "seed_domains_nonempty": seed_report["required_domains_nonempty"],
        "exact_jax_coverage": coverage["jax"]["exact"],
        "jax_action_traces_complete": coverage["jax"][
            "action_traces_complete"
        ],
        "exact_cpp_paired_subset": coverage["cpp"]["exact_paired_subset"],
        "minimum_cpp_coverage": coverage["cpp"]["minimum_coverage_met"],
        "cpp_jax_action_parity": coverage["cpp"]["jax_action_parity_exact"],
        "cpp_runtime_safe": coverage["cpp"]["runtime_safe"],
        "final_policy_lock": policy_lock["passed"],
        "minimum_baselines": baseline["passed"],
    }
    gates["passed"] = all(gates.values())
    return {
        "format": REPORT_FORMAT,
        "version": REPORT_VERSION,
        "profile": profile,
        "candidate_id": config.candidate_id,
        "manifest": manifest.to_dict(),
        "manifest_sha256": manifest.sha256,
        "config": config.to_dict(),
        "seed_evidence": seed_evidence.to_dict(),
        "seed_disjointness": seed_report,
        "records": [record.to_dict() for record in normalized],
        "record_count": len(normalized),
        "coverage": coverage,
        "summaries": summaries,
        "final_policy_lock": policy_lock,
        "minimum_baseline_gate": baseline,
        "gates": gates,
    }


def validate_evaluation_document(value: dict[str, Any]) -> dict[str, Any]:
    """Recompute all derived fields from raw evidence and reject any drift."""

    value = _require_exact_keys(
        value,
        {
            "format",
            "version",
            "profile",
            "candidate_id",
            "manifest",
            "manifest_sha256",
            "config",
            "seed_evidence",
            "seed_disjointness",
            "records",
            "record_count",
            "coverage",
            "summaries",
            "final_policy_lock",
            "minimum_baseline_gate",
            "gates",
        },
        "final-evaluation report",
    )
    if value["format"] != REPORT_FORMAT:
        raise ValueError(f"report format must equal {REPORT_FORMAT!r}")
    if type(value["version"]) is not int or value["version"] != REPORT_VERSION:
        raise ValueError(f"report version must equal {REPORT_VERSION}")
    manifest = HeldOutManifest.from_dict(value["manifest"])
    if value["manifest_sha256"] != manifest.sha256:
        raise ValueError("final-evaluation manifest SHA-256 mismatch")
    config = EvaluationConfig.from_dict(value["config"])
    if value["candidate_id"] != config.candidate_id:
        raise ValueError("report candidate_id does not match config")
    evidence = SeedEvidence.from_dict(value["seed_evidence"])
    if type(value["records"]) is not list:
        raise TypeError("report records must be an array")
    records = tuple(game_record_from_dict(record) for record in value["records"])
    if type(value["record_count"]) is not int or value["record_count"] != len(records):
        raise ValueError("report record_count mismatch")
    rebuilt = build_evaluation_document(
        manifest,
        config,
        evidence,
        records,
        profile=value["profile"],
    )
    if canonical_json_bytes(value) != canonical_json_bytes(rebuilt):
        raise ValueError("final-evaluation report does not match raw evidence")
    return rebuilt


def evaluation_document_sha256(value: dict[str, Any]) -> str:
    """Validate and hash the exact final-evaluation report document."""

    validate_evaluation_document(value)
    return canonical_sha256(value)


__all__ = [
    "ABLATION_NO_BUILD",
    "ABLATION_NO_ENSEMBLE",
    "ABLATION_NO_TACTICAL",
    "BoardCase",
    "CATEGORY_ABLATION",
    "CATEGORY_BUNDLED",
    "CATEGORY_EXPLOITER",
    "CATEGORY_HARD",
    "CATEGORY_LATEST",
    "CATEGORY_PROTECTED",
    "CppGameRecord",
    "EvaluationConfig",
    "FINAL_MAXIMUM_CPP_FIRST_REPLY_MS",
    "FINAL_MAXIMUM_CPP_STEADY_P99_MS",
    "FINAL_LATEST_PROTECTED_BASELINE_MARGIN",
    "FINAL_MINIMUM_BASELINE_MARGIN",
    "FINAL_MINIMUM_BOOTSTRAP_RESAMPLES",
    "FINAL_MINIMUM_CPP_BOARD_PAIRS",
    "FINAL_MINIMUM_INDEPENDENT_BOARDS",
    "HeldOutManifest",
    "JaxGameRecord",
    "OPPONENT_CATEGORIES",
    "OpponentSpec",
    "PROFILE_FULL",
    "PROFILE_QUICK",
    "REQUIRED_ABLATIONS",
    "REQUIRED_SEED_DOMAINS",
    "SeedDomain",
    "SeedEvidence",
    "bootstrap_score_ci",
    "build_evaluation_document",
    "canonical_json",
    "canonical_json_bytes",
    "canonical_sha256",
    "coverage_report",
    "evaluation_document_sha256",
    "final_policy_lock_report",
    "expected_jax_case_keys",
    "game_record_from_dict",
    "summarize_records",
    "validate_evaluation_document",
]
