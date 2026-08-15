"""Natural-distribution diagnostics for the LG-45 build type gate.

This module is deliberately separate from the held-out evaluator and every
training objective.  It consumes ephemeral, already authenticated eligible
rows, computes deterministic NumPy metrics, and binds one diagnostic-only
report.  It never changes logits, checkpoints, datasets, or promotion state.

The binary probability is ``P(type=build)`` from the deployed three-way type
distribution.  Additive bias is applied to the build logit only.  Rank metrics
therefore remain invariant over the sweep, while calibration and the masked
type-head argmax can change. Canonical boards, rather than actor turns, are
split between calibration and test so the same map cannot occur in both.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, NamedTuple, Sequence

import numpy as np


CONFIG_FORMAT = "generals-bots.lg45-build-calibration-config"
CONFIG_VERSION = 1
CONTRACT_FORMAT = "generals-bots.lg45-build-calibration-contract"
CONTRACT_VERSION = 1
REPORT_FORMAT = "generals-bots.lg45-build-calibration-diagnostic"
REPORT_VERSION = 1
SOURCE_FORMAT = "generals-bots.lg45-build-calibration-source"
SOURCE_VERSION = 1
ROWS_FORMAT = "generals-bots.lg45-build-calibration-eligible-rows"
ROWS_VERSION = 1
PARTITION_FORMAT = "generals-bots.lg45-canonical-board-calibration-split"
PARTITION_VERSION = 1

SOURCE_FILES = (
    "scripts/lg45_build_calibration.py",
    "training/lg45/build_calibration.py",
)
SHA256_PATTERN = re.compile(r"[0-9a-f]{64}\Z")
DEFAULT_PARTITION_SALT = "lg45-build-calibration-canonical-boards-v1"
PHASE_NAMES = (
    "turns_000_049",
    "turns_050_199",
    "turns_200_499",
    "turns_500_799",
    "turns_800_1199",
)
LEGAL_COUNT_STRATA = (
    ("legal_1", 1, 1),
    ("legal_2", 2, 2),
    ("legal_3_4", 3, 4),
    ("legal_5_8", 5, 8),
    ("legal_9_plus", 9, None),
)
SUPPORTED_MODEL_ARCHITECTURES = (
    "patch49",
    "patch49-reset",
    "adaptive-role",
    "cell-region-k32",
)
MODEL_PARAMETER_COUNTS = {
    "patch49": 45_933_583,
    "patch49-reset": 45_933_583,
    "adaptive-role": 46_034_195,
    "cell-region-k32": 45_894_767,
}
MODEL_WEIGHT_ABI = {
    "patch49": 2,
    "patch49-reset": 2,
    "adaptive-role": 3,
    "cell-region-k32": 3,
}


class BuildCalibrationError(ValueError):
    """A calibration input, metric, or report violated its contract."""


def canonical_json(value: Any) -> bytes:
    return json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


def _jsonable(value: Any, context: str = "value") -> Any:
    if value is None or type(value) in (bool, int, str):
        return value
    if type(value) is float:
        if not math.isfinite(value):
            raise BuildCalibrationError(f"{context} contains a non-finite float")
        return value
    if isinstance(value, np.generic):
        return _jsonable(value.item(), context)
    if type(value) in (list, tuple):
        return [
            _jsonable(item, f"{context}[{index}]")
            for index, item in enumerate(value)
        ]
    if isinstance(value, Mapping):
        if any(type(key) is not str for key in value):
            raise BuildCalibrationError(f"{context} has a non-string object key")
        return {
            key: _jsonable(item, f"{context}.{key}")
            for key, item in value.items()
        }
    raise BuildCalibrationError(
        f"{context} contains unsupported type {type(value).__name__}"
    )


def identity_sha256(value: Any) -> str:
    return hashlib.sha256(canonical_json(_jsonable(value))).hexdigest()


def file_sha256(path: str | os.PathLike[str]) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _require_sha256(value: Any, name: str) -> str:
    if type(value) is not str or SHA256_PATTERN.fullmatch(value) is None:
        raise BuildCalibrationError(f"{name} must be a lowercase SHA-256")
    return value


def source_identity(root: str | os.PathLike[str]) -> dict[str, Any]:
    """Hash only the two isolated diagnostic implementation files."""

    base = Path(root).resolve()
    files: dict[str, str] = {}
    for relative in SOURCE_FILES:
        path = base / relative
        if path.is_symlink() or not path.is_file():
            raise BuildCalibrationError(
                f"build-calibration source dependency is unsafe: {relative}"
            )
        files[relative] = file_sha256(path)
    body = {
        "format": SOURCE_FORMAT,
        "version": SOURCE_VERSION,
        "algorithm": "sha256",
        "files": files,
    }
    return {**body, "source_sha256": identity_sha256(body)}


@dataclass(frozen=True)
class BuildCalibrationConfig:
    """Strict scoring and publication configuration."""

    split: str
    active_depth: int
    platform: str
    batch_size: int = 16
    bias_min: float = -8.0
    bias_max: float = 8.0
    bias_step: float = 0.25
    ece_bins: int = 15
    probability_clip: float = 1.0e-15
    partition_salt: str = DEFAULT_PARTITION_SALT
    calibration_board_numerator: int = 1
    calibration_board_denominator: int = 2
    compute_dtype: str = "bfloat16"
    sample_selection: str = "all-labels-in-authenticated-manifest-order"
    row_selection: str = "all-and-only-build-eligible-actor-turns"
    d4_symmetry: int = 0
    persistent_feature_cache: bool = False

    def __post_init__(self) -> None:
        if self.split not in ("development", "final"):
            raise ValueError("split must be development or final")
        if self.active_depth not in (3, 7, 9, 11):
            raise ValueError("active depth is unsupported")
        if self.platform not in ("cpu", "gpu"):
            raise ValueError("platform must be cpu or gpu")
        if type(self.batch_size) is not int or self.batch_size <= 0:
            raise ValueError("batch size must be positive")
        for name in ("bias_min", "bias_max", "bias_step", "probability_clip"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
        if self.bias_min >= self.bias_max or self.bias_step <= 0.0:
            raise ValueError("bias sweep bounds/step are invalid")
        steps = (float(self.bias_max) - float(self.bias_min)) / float(
            self.bias_step
        )
        if not math.isclose(steps, round(steps), rel_tol=0.0, abs_tol=1.0e-9):
            raise ValueError("bias step must divide the closed sweep range")
        if round(steps) > 512:
            raise ValueError("bias sweep may contain at most 513 points")
        if type(self.ece_bins) is not int or not 2 <= self.ece_bins <= 100:
            raise ValueError("ECE bin count must lie in [2, 100]")
        if not 0.0 < float(self.probability_clip) < 0.5:
            raise ValueError("probability clip must lie in (0, 0.5)")
        if (
            type(self.partition_salt) is not str
            or not self.partition_salt
            or len(self.partition_salt.encode("utf-8")) > 256
        ):
            raise ValueError("partition salt must be 1-256 UTF-8 bytes")
        if (
            type(self.calibration_board_numerator) is not int
            or type(self.calibration_board_denominator) is not int
            or self.calibration_board_denominator <= 1
            or not 0 < self.calibration_board_numerator < self.calibration_board_denominator
        ):
            raise ValueError("calibration board fraction is invalid")
        if self.compute_dtype != "bfloat16":
            raise ValueError("diagnostic inference requires bfloat16 products")
        if self.sample_selection != "all-labels-in-authenticated-manifest-order":
            raise ValueError("diagnostic may not resample held-out labels")
        if self.row_selection != "all-and-only-build-eligible-actor-turns":
            raise ValueError("diagnostic row selection is fixed")
        if self.d4_symmetry != 0 or self.persistent_feature_cache is not False:
            raise ValueError("diagnostic requires identity D4 and no feature cache")

    def to_dict(self) -> dict[str, Any]:
        return {"format": CONFIG_FORMAT, "version": CONFIG_VERSION, **asdict(self)}

    @classmethod
    def from_dict(cls, value: Any) -> "BuildCalibrationConfig":
        if type(value) is not dict:
            raise TypeError("build-calibration config must be an object")
        expected = {"format", "version", *asdict(cls("development", 3, "cpu")).keys()}
        if set(value) != expected:
            raise ValueError("build-calibration config fields mismatch")
        if value["format"] != CONFIG_FORMAT or value["version"] != CONFIG_VERSION:
            raise ValueError("build-calibration config format/version mismatch")
        names = asdict(cls("development", 3, "cpu"))
        return cls(**{name: value[name] for name in names})

    @property
    def sha256(self) -> str:
        return identity_sha256(self.to_dict())

    @property
    def bias_values(self) -> np.ndarray:
        count = int(
            round((float(self.bias_max) - float(self.bias_min)) / float(self.bias_step))
        )
        values = float(self.bias_min) + np.arange(count + 1, dtype=np.float64) * float(
            self.bias_step
        )
        values[-1] = float(self.bias_max)
        return np.round(values, decimals=12)


class BuildCalibrationRows(NamedTuple):
    """Ephemeral model scores for all and only build-eligible natural rows."""

    build_probability: np.ndarray
    build_minus_move_margin: np.ndarray
    build_minus_pass_margin: np.ndarray
    is_build: np.ndarray
    phase: np.ndarray
    legal_build_count: np.ndarray
    board_index: np.ndarray
    conditional_site_logp: np.ndarray
    conditional_site_correct: np.ndarray


def _one_dimensional(value: Any, dtype: Any, name: str) -> np.ndarray:
    result = np.asarray(value, dtype=dtype)
    if result.ndim != 1:
        raise BuildCalibrationError(f"{name} must be one-dimensional")
    return np.ascontiguousarray(result)


def validate_rows(
    rows: BuildCalibrationRows,
    *,
    board_count: int,
) -> BuildCalibrationRows:
    if not isinstance(rows, BuildCalibrationRows):
        raise TypeError("rows must be BuildCalibrationRows")
    if type(board_count) is not int or board_count < 2:
        raise BuildCalibrationError("at least two canonical boards are required")
    checked = BuildCalibrationRows(
        build_probability=_one_dimensional(
            rows.build_probability, np.float64, "build_probability"
        ),
        build_minus_move_margin=_one_dimensional(
            rows.build_minus_move_margin, np.float64, "build_minus_move_margin"
        ),
        build_minus_pass_margin=_one_dimensional(
            rows.build_minus_pass_margin, np.float64, "build_minus_pass_margin"
        ),
        is_build=_one_dimensional(rows.is_build, bool, "is_build"),
        phase=_one_dimensional(rows.phase, np.int32, "phase"),
        legal_build_count=_one_dimensional(
            rows.legal_build_count, np.int32, "legal_build_count"
        ),
        board_index=_one_dimensional(rows.board_index, np.int32, "board_index"),
        conditional_site_logp=_one_dimensional(
            rows.conditional_site_logp, np.float64, "conditional_site_logp"
        ),
        conditional_site_correct=_one_dimensional(
            rows.conditional_site_correct, bool, "conditional_site_correct"
        ),
    )
    sizes = {value.size for value in checked}
    if sizes == {0} or len(sizes) != 1:
        raise BuildCalibrationError("eligible row arrays are empty or inconsistent")
    if (
        np.any(~np.isfinite(checked.build_probability))
        or np.any((checked.build_probability < 0.0) | (checked.build_probability > 1.0))
        # Move can be masked while build remains legal, giving +inf.  NaN and
        # -inf cannot represent an eligible build score against move.
        or np.any(np.isnan(checked.build_minus_move_margin))
        or np.any(np.isneginf(checked.build_minus_move_margin))
        or np.any(~np.isfinite(checked.build_minus_pass_margin))
        or np.any((checked.phase < 0) | (checked.phase >= len(PHASE_NAMES)))
        or np.any(checked.legal_build_count <= 0)
        or np.any((checked.board_index < 0) | (checked.board_index >= board_count))
    ):
        raise BuildCalibrationError("eligible row values are outside their domains")
    build = checked.is_build
    if (
        np.any(~np.isfinite(checked.conditional_site_logp[build]))
        or np.any(checked.conditional_site_logp[build] > 1.0e-7)
        or np.any(checked.conditional_site_logp[~build] != 0.0)
        or np.any(checked.conditional_site_correct[~build])
    ):
        raise BuildCalibrationError("conditional-site fields are inconsistent")
    if not np.any(build) or np.all(build):
        raise BuildCalibrationError(
            "eligible rows require both build and nonbuild natural labels"
        )
    return checked


def _array_digest(digest: "hashlib._Hash", value: np.ndarray) -> None:
    array = np.ascontiguousarray(value)
    digest.update(array.dtype.str.encode("ascii"))
    digest.update(canonical_json(list(array.shape)))
    digest.update(array.tobytes(order="C"))


def rows_identity(rows: BuildCalibrationRows) -> dict[str, Any]:
    digest = hashlib.sha256()
    for value in rows:
        _array_digest(digest, value)
    result = {
        "format": ROWS_FORMAT,
        "version": ROWS_VERSION,
        "selection": "all-and-only-build-eligible-actor-turns",
        "manifest_order": True,
        "samples": int(rows.is_build.size),
        "builds": int(np.count_nonzero(rows.is_build)),
        "nonbuilds": int(np.count_nonzero(~rows.is_build)),
        "rows_sha256": digest.hexdigest(),
    }
    result["identity_sha256"] = identity_sha256(result)
    return result


def canonical_board_partition(
    board_digests: Sequence[str], config: BuildCalibrationConfig
) -> tuple[np.ndarray, dict[str, Any]]:
    """Deterministically split unique canonical boards, never actor turns."""

    if not isinstance(config, BuildCalibrationConfig):
        raise TypeError("config must be BuildCalibrationConfig")
    boards = tuple(board_digests)
    if len(boards) < 2 or len(set(boards)) != len(boards):
        raise BuildCalibrationError("canonical board identities must be unique")
    for board in boards:
        _require_sha256(board, "canonical board digest")
    scored = []
    for index, board in enumerate(boards):
        score = hashlib.sha256(
            config.partition_salt.encode("utf-8")
            + b"\0"
            + board.encode("ascii")
        ).hexdigest()
        scored.append((score, board, index))
    scored.sort()
    calibration_count = (
        len(boards) * config.calibration_board_numerator
    ) // config.calibration_board_denominator
    calibration_count = min(max(calibration_count, 1), len(boards) - 1)
    calibration_indices = {item[2] for item in scored[:calibration_count]}
    mask = np.asarray(
        [index in calibration_indices for index in range(len(boards))], bool
    )
    calibration_boards = sorted(
        boards[index] for index in range(len(boards)) if mask[index]
    )
    test_boards = sorted(
        boards[index] for index in range(len(boards)) if not mask[index]
    )
    assignment = np.ascontiguousarray(mask.astype(np.uint8))
    partition = {
        "format": PARTITION_FORMAT,
        "version": PARTITION_VERSION,
        "unit": "canonical-initial-board-sha256",
        "algorithm": "sha256-salt-sort-then-exact-fraction-v1",
        "salt": config.partition_salt,
        "calibration_fraction": [
            config.calibration_board_numerator,
            config.calibration_board_denominator,
        ],
        "total_boards": len(boards),
        "calibration_boards": len(calibration_boards),
        "test_boards": len(test_boards),
        "calibration_board_set_sha256": identity_sha256(calibration_boards),
        "test_board_set_sha256": identity_sha256(test_boards),
        "manifest_order_assignment_sha256": hashlib.sha256(
            assignment.tobytes(order="C")
        ).hexdigest(),
        "disjoint": not bool(set(calibration_boards) & set(test_boards)),
        "complete": sorted(calibration_boards + test_boards) == sorted(boards),
    }
    partition["partition_sha256"] = identity_sha256(partition)
    return mask, partition


def _biased_probability(probability: np.ndarray, bias: float) -> np.ndarray:
    probability = np.asarray(probability, np.float64)
    # Algebraically equivalent to sigmoid(logit(p) + bias), with exact
    # endpoint handling and no overflow for the fixed finite sweep.
    scale = math.exp(-float(bias))
    denominator = probability + (1.0 - probability) * scale
    return np.divide(
        probability,
        denominator,
        out=np.zeros_like(probability),
        where=denominator > 0.0,
    )


def _roc_auc(labels: np.ndarray, scores: np.ndarray) -> float | None:
    labels = np.asarray(labels, bool)
    scores = np.asarray(scores, np.float64)
    positives = int(labels.sum())
    negatives = int(labels.size - positives)
    if positives == 0 or negatives == 0:
        return None
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    ranks = np.empty(scores.size, np.float64)
    start = 0
    while start < scores.size:
        stop = start + 1
        while stop < scores.size and sorted_scores[stop] == sorted_scores[start]:
            stop += 1
        ranks[order[start:stop]] = 0.5 * (start + 1 + stop)
        start = stop
    rank_sum = float(ranks[labels].sum(dtype=np.float64))
    return (
        rank_sum - positives * (positives + 1) / 2.0
    ) / (positives * negatives)


def _average_precision(labels: np.ndarray, scores: np.ndarray) -> float | None:
    labels = np.asarray(labels, bool)
    scores = np.asarray(scores, np.float64)
    positives = int(labels.sum())
    if positives == 0:
        return None
    order = np.argsort(-scores, kind="mergesort")
    ordered_scores = scores[order]
    ordered_labels = labels[order]
    true_positive = 0
    false_positive = 0
    result = 0.0
    start = 0
    while start < scores.size:
        stop = start + 1
        while stop < scores.size and ordered_scores[stop] == ordered_scores[start]:
            stop += 1
        group_positive = int(ordered_labels[start:stop].sum())
        group_negative = stop - start - group_positive
        true_positive += group_positive
        false_positive += group_negative
        precision = true_positive / (true_positive + false_positive)
        result += (group_positive / positives) * precision
        start = stop
    return result


def _ece(labels: np.ndarray, probability: np.ndarray, bins: int) -> float:
    labels = np.asarray(labels, bool)
    probability = np.asarray(probability, np.float64)
    indices = np.minimum((probability * bins).astype(np.int64), bins - 1)
    result = 0.0
    for index in range(bins):
        selected = indices == index
        count = int(selected.sum())
        if count:
            confidence = float(probability[selected].mean(dtype=np.float64))
            frequency = float(labels[selected].mean(dtype=np.float64))
            result += count / labels.size * abs(confidence - frequency)
    return result


def _reliability_bins(
    labels: np.ndarray, probability: np.ndarray, bins: int
) -> list[dict[str, Any]]:
    labels = np.asarray(labels, bool)
    probability = np.asarray(probability, np.float64)
    indices = np.minimum((probability * bins).astype(np.int64), bins - 1)
    result = []
    for index in range(bins):
        selected = indices == index
        count = int(selected.sum())
        result.append(
            {
                "lower": index / bins,
                "upper": (index + 1) / bins,
                "count": count,
                "mean_probability": (
                    None
                    if count == 0
                    else float(probability[selected].mean(dtype=np.float64))
                ),
                "build_frequency": (
                    None
                    if count == 0
                    else float(labels[selected].mean(dtype=np.float64))
                ),
            }
        )
    return result


def _confusion(labels: np.ndarray, predicted: np.ndarray) -> dict[str, Any]:
    labels = np.asarray(labels, bool)
    predicted = np.asarray(predicted, bool)
    true_positive = int(np.count_nonzero(labels & predicted))
    false_positive = int(np.count_nonzero(~labels & predicted))
    true_negative = int(np.count_nonzero(~labels & ~predicted))
    false_negative = int(np.count_nonzero(labels & ~predicted))
    predicted_positive = true_positive + false_positive
    actual_positive = true_positive + false_negative
    actual_negative = true_negative + false_positive
    return {
        "true_positive": true_positive,
        "false_positive": false_positive,
        "true_negative": true_negative,
        "false_negative": false_negative,
        "predicted_builds": predicted_positive,
        "precision": (
            None if predicted_positive == 0 else true_positive / predicted_positive
        ),
        "recall": None if actual_positive == 0 else true_positive / actual_positive,
        "false_positive_rate": (
            None if actual_negative == 0 else false_positive / actual_negative
        ),
        "accuracy": (true_positive + true_negative) / labels.size,
    }


def _probability_summary(probability: np.ndarray) -> dict[str, Any]:
    value = np.asarray(probability, np.float64)
    quantiles = np.quantile(
        value, (0.0, 0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 1.0)
    )
    return {
        "count": int(value.size),
        "mean": float(value.mean(dtype=np.float64)),
        "standard_deviation": float(value.std(dtype=np.float64)),
        "minimum": float(quantiles[0]),
        "p01": float(quantiles[1]),
        "p10": float(quantiles[2]),
        "p25": float(quantiles[3]),
        "median": float(quantiles[4]),
        "p75": float(quantiles[5]),
        "p90": float(quantiles[6]),
        "p99": float(quantiles[7]),
        "maximum": float(quantiles[8]),
    }


def _sweep_point(
    labels: np.ndarray,
    base_probability: np.ndarray,
    build_minus_move_margin: np.ndarray,
    build_minus_pass_margin: np.ndarray,
    bias: float,
    config: BuildCalibrationConfig,
    *,
    reliability: bool = False,
) -> dict[str, Any]:
    probability = _biased_probability(base_probability, bias)
    clipped = np.clip(
        probability, config.probability_clip, 1.0 - config.probability_clip
    )
    binary_nll = -np.where(labels, np.log(clipped), np.log1p(-clipped))
    # The masked type-head order is move, build, pass. jnp.argmax returns the
    # first maximum, so build must strictly beat move but may tie pass.
    predicted = (build_minus_move_margin + float(bias) > 0.0) & (
        build_minus_pass_margin + float(bias) >= 0.0
    )
    result = {
        "bias": float(bias),
        "binary_nll": float(binary_nll.mean(dtype=np.float64)),
        "brier": float(np.square(probability - labels).mean(dtype=np.float64)),
        "ece": _ece(labels, probability, config.ece_bins),
        "confusion": _confusion(labels, predicted),
    }
    if reliability:
        result["reliability_bins"] = _reliability_bins(
            labels, probability, config.ece_bins
        )
    return result


def _subset_metrics(
    rows: BuildCalibrationRows,
    selected: np.ndarray,
    config: BuildCalibrationConfig,
    *,
    selected_bias: float | None,
) -> dict[str, Any]:
    selected = np.asarray(selected, bool)
    count = int(selected.sum())
    if count == 0:
        return {
            "samples": 0,
            "builds": 0,
            "nonbuilds": 0,
            "rank": {"roc_auc": None, "pr_auc_average_precision": None},
            "probability_at_zero_bias": None,
            "sweep": [],
            "at_selected_calibration_bias": None,
        }
    labels = rows.is_build[selected]
    probability = rows.build_probability[selected]
    build_minus_move = rows.build_minus_move_margin[selected]
    build_minus_pass = rows.build_minus_pass_margin[selected]
    builds = int(labels.sum())
    sweep = [
        _sweep_point(
            labels,
            probability,
            build_minus_move,
            build_minus_pass,
            float(bias),
            config,
        )
        for bias in config.bias_values
    ]
    return {
        "samples": count,
        "builds": builds,
        "nonbuilds": count - builds,
        "natural_build_rate": builds / count,
        "rank": {
            "roc_auc": _roc_auc(labels, probability),
            "pr_auc_average_precision": _average_precision(labels, probability),
            "pr_auc_algorithm": "average-precision-at-distinct-score-thresholds-v1",
        },
        "probability_at_zero_bias": {
            "all": _probability_summary(probability),
            "build_labels": (
                None if builds == 0 else _probability_summary(probability[labels])
            ),
            "nonbuild_labels": (
                None
                if builds == count
                else _probability_summary(probability[~labels])
            ),
        },
        "sweep": sweep,
        "at_selected_calibration_bias": (
            None
            if selected_bias is None
            else _sweep_point(
                labels,
                probability,
                build_minus_move,
                build_minus_pass,
                selected_bias,
                config,
                reliability=True,
            )
        ),
    }


def _conditional_site_metrics(
    rows: BuildCalibrationRows, selected: np.ndarray
) -> dict[str, Any]:
    selected = np.asarray(selected, bool) & rows.is_build
    count = int(selected.sum())
    if count == 0:
        return {
            "builds": 0,
            "top1_accuracy": None,
            "nll": None,
            "geometric_mean_target_probability": None,
            "mean_legal_build_count": None,
        }
    logp = rows.conditional_site_logp[selected]
    return {
        "builds": count,
        "top1_accuracy": float(rows.conditional_site_correct[selected].mean()),
        "nll": float(-logp.mean(dtype=np.float64)),
        "geometric_mean_target_probability": float(
            math.exp(float(logp.mean(dtype=np.float64)))
        ),
        "mean_legal_build_count": float(
            rows.legal_build_count[selected].mean(dtype=np.float64)
        ),
    }


def _partition_masks(
    rows: BuildCalibrationRows, calibration_boards: np.ndarray
) -> dict[str, np.ndarray]:
    calibration = calibration_boards[rows.board_index]
    return {
        "all": np.ones(rows.is_build.size, bool),
        "calibration": calibration,
        "test": ~calibration,
    }


def analyze(
    rows: BuildCalibrationRows,
    *,
    board_digests: Sequence[str],
    config: BuildCalibrationConfig,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Return ``(metrics, partition, row_identity)`` for natural eligible rows."""

    checked = validate_rows(rows, board_count=len(board_digests))
    calibration_boards, partition = canonical_board_partition(board_digests, config)
    masks = _partition_masks(checked, calibration_boards)
    for name, mask in masks.items():
        if not np.any(mask):
            raise BuildCalibrationError(f"{name} actor-turn partition is empty")
    calibration_labels = checked.is_build[masks["calibration"]]
    if not np.any(calibration_labels) or np.all(calibration_labels):
        raise BuildCalibrationError(
            "calibration actor turns require both build and nonbuild labels"
        )
    calibration_points = [
        _sweep_point(
            calibration_labels,
            checked.build_probability[masks["calibration"]],
            checked.build_minus_move_margin[masks["calibration"]],
            checked.build_minus_pass_margin[masks["calibration"]],
            float(bias),
            config,
        )
        for bias in config.bias_values
    ]
    chosen = min(
        calibration_points,
        key=lambda item: (
            item["binary_nll"],
            abs(item["bias"]),
            item["bias"],
        ),
    )
    selected_bias = float(chosen["bias"])

    partitions = {
        name: _subset_metrics(
            checked, mask, config, selected_bias=selected_bias
        )
        for name, mask in masks.items()
    }
    phase = {}
    for phase_index, phase_name in enumerate(PHASE_NAMES):
        phase_mask = checked.phase == phase_index
        phase[phase_name] = {
            name: _subset_metrics(
                checked,
                mask & phase_mask,
                config,
                selected_bias=selected_bias,
            )
            for name, mask in masks.items()
        }
    legal_count = {}
    for name, lower, upper in LEGAL_COUNT_STRATA:
        stratum = checked.legal_build_count >= lower
        if upper is not None:
            stratum &= checked.legal_build_count <= upper
        legal_count[name] = {
            partition_name: _subset_metrics(
                checked,
                mask & stratum,
                config,
                selected_bias=selected_bias,
            )
            for partition_name, mask in masks.items()
        }

    conditional = {
        "all_build_labels": {
            name: _conditional_site_metrics(checked, mask)
            for name, mask in masks.items()
        },
        "multi_legal_build_labels": {
            name: _conditional_site_metrics(
                checked, mask & (checked.legal_build_count > 1)
            )
            for name, mask in masks.items()
        },
        "multi_legal_by_phase": {
            phase_name: {
                name: _conditional_site_metrics(
                    checked,
                    mask
                    & (checked.phase == phase_index)
                    & (checked.legal_build_count > 1),
                )
                for name, mask in masks.items()
            }
            for phase_index, phase_name in enumerate(PHASE_NAMES)
        },
    }
    metrics = {
        "metric_semantics": {
            "population": "all natural build-eligible held-out actor turns",
            "positive_label": "expert action type is build",
            "probability": "deployed masked three-way P(type=build)",
            "bias": "additive scalar applied only to the build type logit",
            "decision_scope": (
                "masked three-way type-head argmax; not hierarchical joint-action "
                "greedy"
            ),
            "type_head_tie_rule": (
                "move/build/pass index order: build loses a move tie "
                "and wins a pass tie"
            ),
            "calibration_bias_selection": (
                "minimum calibration-board binary NLL on fixed grid"
            ),
            "auc_bias_invariant": True,
            "conditional_site_scope": "expert build labels only",
        },
        "selected_calibration_bias": {
            "bias": selected_bias,
            "criterion": "minimum-binary-nll-on-calibration-canonical-boards",
            "calibration_point": _sweep_point(
                calibration_labels,
                checked.build_probability[masks["calibration"]],
                checked.build_minus_move_margin[masks["calibration"]],
                checked.build_minus_pass_margin[masks["calibration"]],
                selected_bias,
                config,
                reliability=True,
            ),
        },
        "partitions": partitions,
        "strata": {
            "phase": phase,
            "legal_build_count": legal_count,
        },
        "conditional_site": conditional,
    }
    return _jsonable(metrics), partition, rows_identity(checked)


_CONTRACT_FIELDS = {
    "format",
    "version",
    "diagnostic_only",
    "checkpoint",
    "heldout_data",
    "config",
    "config_sha256",
    "partition",
    "model",
    "abi",
    "baseline_evaluation_source",
    "diagnostic_source",
    "runtime",
    "provenance",
    "contract_sha256",
}
_REPORT_FIELDS = {
    "format",
    "version",
    "diagnostic_only",
    "contract",
    "checkpoint_state",
    "checkpoint_metadata",
    "checkpoint_training_provenance",
    "heldout_data",
    "eligible_rows_identity",
    "metrics",
    "provenance",
    "report_sha256",
}


def _validate_model_and_abi(
    model: Any,
    abi: Any,
    config: BuildCalibrationConfig,
) -> None:
    if type(model) is not dict:
        raise BuildCalibrationError("build-calibration model identity is missing")
    architecture = model.get("architecture")
    blocks = model.get("full_blocks", model.get("global_blocks"))
    if (
        architecture not in SUPPORTED_MODEL_ARCHITECTURES
        or model.get("name") != "lg-45"
        or model.get("parameter_count") != MODEL_PARAMETER_COUNTS.get(architecture)
        or model.get("active_depth") != config.active_depth
        or model.get("checkpoint_topology") != "one-full-tree"
        or blocks != 11
    ):
        raise BuildCalibrationError(
            "build-calibration model architecture identity is invalid"
        )
    required_abi = {
        "format",
        "version",
        "action",
        "wire",
        "memory",
        "history",
        "weight",
        "action_size",
        "board_size",
        "input_planes",
        "history_shape",
        "value_bins",
        "abi_sha256",
    }
    if (
        type(abi) is not dict
        or set(abi) != required_abi
        or abi.get("format") != "generals-bots.lg45-public-model-abi"
        or abi.get("version") != 1
        or abi.get("weight") != MODEL_WEIGHT_ABI.get(architecture)
    ):
        raise BuildCalibrationError("build-calibration model ABI is invalid")
    abi_body = dict(abi)
    declared_abi = abi_body.pop("abi_sha256", None)
    if declared_abi != identity_sha256(abi_body):
        raise BuildCalibrationError("build-calibration model ABI digest mismatch")


def _validate_bound_source(
    value: Any,
    *,
    expected_format: str,
    expected_version: int | None = None,
) -> None:
    if (
        type(value) is not dict
        or set(value) != {"format", "version", "algorithm", "files", "source_sha256"}
        or value.get("format") != expected_format
        or type(value.get("version")) is not int
        or value["version"] <= 0
        or (expected_version is not None and value["version"] != expected_version)
        or value.get("algorithm") != "sha256"
        or type(value.get("files")) is not dict
        or not value["files"]
    ):
        raise BuildCalibrationError("bound source identity is invalid")
    for relative, digest in value["files"].items():
        if type(relative) is not str or not relative:
            raise BuildCalibrationError("bound source path is invalid")
        _require_sha256(digest, f"bound source digest for {relative}")
    body = dict(value)
    declared = body.pop("source_sha256", None)
    if declared != identity_sha256(body):
        raise BuildCalibrationError("bound source identity digest mismatch")


def bind_contract(value: Mapping[str, Any]) -> dict[str, Any]:
    clean = _jsonable(dict(value), "contract")
    clean.pop("contract_sha256", None)
    expected = _CONTRACT_FIELDS - {"contract_sha256"}
    if set(clean) != expected:
        raise BuildCalibrationError("build-calibration contract fields mismatch")
    if (
        clean.get("format") != CONTRACT_FORMAT
        or clean.get("version") != CONTRACT_VERSION
        or clean.get("diagnostic_only") is not True
    ):
        raise BuildCalibrationError("build-calibration contract semantics mismatch")
    try:
        config = BuildCalibrationConfig.from_dict(clean["config"])
    except (TypeError, ValueError) as error:
        raise BuildCalibrationError(str(error)) from error
    if config.sha256 != clean.get("config_sha256"):
        raise BuildCalibrationError("build-calibration config digest mismatch")
    _validate_model_and_abi(clean.get("model"), clean.get("abi"), config)
    provenance = clean.get("provenance")
    if (
        type(provenance) is not dict
        or provenance.get("natural_distribution") is not True
        or provenance.get("all_authenticated_labels") is not True
        or provenance.get("promotion_evidence") is not False
        or provenance.get("paired_game_eval") is not False
    ):
        raise BuildCalibrationError("build-calibration provenance is unsafe")
    partition = clean.get("partition")
    if (
        type(partition) is not dict
        or partition.get("format") != PARTITION_FORMAT
        or partition.get("version") != PARTITION_VERSION
        or partition.get("disjoint") is not True
        or partition.get("complete") is not True
    ):
        raise BuildCalibrationError("canonical-board partition is invalid")
    declared_partition = partition.get("partition_sha256")
    partition_body = dict(partition)
    partition_body.pop("partition_sha256", None)
    if declared_partition != identity_sha256(partition_body):
        raise BuildCalibrationError("canonical-board partition digest mismatch")
    source = clean.get("diagnostic_source")
    _validate_bound_source(
        source,
        expected_format=SOURCE_FORMAT,
        expected_version=SOURCE_VERSION,
    )
    if set(source["files"]) != set(SOURCE_FILES):
        raise BuildCalibrationError("diagnostic source dependency set is invalid")
    _validate_bound_source(
        clean.get("baseline_evaluation_source"),
        expected_format="generals-bots.lg45-evaluation-source",
    )
    clean["contract_sha256"] = identity_sha256(clean)
    return clean


def validate_contract(value: Any) -> dict[str, Any]:
    if type(value) is not dict or set(value) != _CONTRACT_FIELDS:
        raise BuildCalibrationError("build-calibration contract fields mismatch")
    declared = value.get("contract_sha256")
    body = dict(value)
    body.pop("contract_sha256", None)
    rebound = bind_contract(body)
    if declared != rebound["contract_sha256"]:
        raise BuildCalibrationError("build-calibration contract digest mismatch")
    return rebound


def bind_report(value: Mapping[str, Any]) -> dict[str, Any]:
    clean = _jsonable(dict(value), "report")
    clean.pop("report_sha256", None)
    if set(clean) != _REPORT_FIELDS - {"report_sha256"}:
        raise BuildCalibrationError("build-calibration report fields mismatch")
    if (
        clean.get("format") != REPORT_FORMAT
        or clean.get("version") != REPORT_VERSION
        or clean.get("diagnostic_only") is not True
    ):
        raise BuildCalibrationError("build-calibration report semantics mismatch")
    contract = validate_contract(clean.get("contract"))
    if clean.get("heldout_data") != contract["heldout_data"]:
        raise BuildCalibrationError("report heldout identity differs from contract")
    if clean.get("provenance") != contract["provenance"]:
        raise BuildCalibrationError("report provenance differs from contract")
    rows = clean.get("eligible_rows_identity")
    if type(rows) is not dict or rows.get("format") != ROWS_FORMAT:
        raise BuildCalibrationError("eligible-row identity is missing")
    rows_body = dict(rows)
    declared_rows = rows_body.pop("identity_sha256", None)
    if declared_rows != identity_sha256(rows_body):
        raise BuildCalibrationError("eligible-row identity digest mismatch")
    clean["report_sha256"] = identity_sha256(clean)
    return clean


def validate_report(value: Any) -> dict[str, Any]:
    if type(value) is not dict or set(value) != _REPORT_FIELDS:
        raise BuildCalibrationError("build-calibration report fields mismatch")
    declared = value.get("report_sha256")
    body = dict(value)
    body.pop("report_sha256", None)
    rebound = bind_report(body)
    if declared != rebound["report_sha256"]:
        raise BuildCalibrationError("build-calibration report digest mismatch")
    return rebound


def _guard_fresh_report(path: Path) -> None:
    if os.path.lexists(os.fspath(path)):
        raise FileExistsError(f"fresh build-calibration report exists: {path}")
    parent = path.parent
    if parent.is_symlink() or not parent.is_dir():
        raise BuildCalibrationError(
            "report parent must be an existing non-symlink directory"
        )


def write_report_atomic(
    path: str | os.PathLike[str], report: Mapping[str, Any]
) -> None:
    """Publish one canonical report without an overwrite race."""

    destination = Path(path)
    _guard_fresh_report(destination)
    checked = validate_report(dict(report))
    payload = canonical_json(checked) + b"\n"
    descriptor, temporary = tempfile.mkstemp(
        dir=destination.parent,
        prefix=f".{destination.name}.",
        suffix=".tmp",
    )
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        _guard_fresh_report(destination)
        os.link(temporary, destination)
        os.unlink(temporary)
        directory_fd = os.open(destination.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


__all__ = [
    "BuildCalibrationConfig",
    "BuildCalibrationError",
    "BuildCalibrationRows",
    "CONFIG_FORMAT",
    "CONFIG_VERSION",
    "CONTRACT_FORMAT",
    "CONTRACT_VERSION",
    "DEFAULT_PARTITION_SALT",
    "LEGAL_COUNT_STRATA",
    "MODEL_PARAMETER_COUNTS",
    "MODEL_WEIGHT_ABI",
    "PARTITION_FORMAT",
    "PARTITION_VERSION",
    "PHASE_NAMES",
    "REPORT_FORMAT",
    "REPORT_VERSION",
    "ROWS_FORMAT",
    "ROWS_VERSION",
    "SOURCE_FILES",
    "SOURCE_FORMAT",
    "SOURCE_VERSION",
    "SUPPORTED_MODEL_ARCHITECTURES",
    "analyze",
    "bind_contract",
    "bind_report",
    "canonical_board_partition",
    "canonical_json",
    "file_sha256",
    "identity_sha256",
    "rows_identity",
    "source_identity",
    "validate_contract",
    "validate_report",
    "validate_rows",
    "write_report_atomic",
]
