"""Fail-closed same-arm trajectory probe for Cell-Region distillation.

This module compares the retained TYPE1 checkpoint at step 96 with its exact
resume at step 128.  It deliberately does not generalize to arbitrary clocks:
the bounded experiment and its acceptance gates are part of the contract.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from training.lg45 import cell_region_distill as DISTILL
from training.lg45 import cell_region_distill_fork as FORK
from training.lg45 import cell_region_distill_probe as PROBE
from training.lg45 import corpus_format as CORPUS


TRAJECTORY_FORMAT = "generals-bots.lg45-cell-region-distill-trajectory-probe"
TRAJECTORY_VERSION = 1
REPORT_FORMAT = f"{TRAJECTORY_FORMAT}-report"
REPORT_VERSION = 1
ARM = "type1"
PRIOR_STEP = 96
FUTURE_STEP = 128
PRIOR_EXAMPLES = 768
FUTURE_EXAMPLES = 1024
ADDITIONAL_UPDATES = FUTURE_STEP - PRIOR_STEP
TRAINING_ROW_START = PRIOR_EXAMPLES
TRAINING_ROW_END_EXCLUSIVE = FUTURE_EXAMPLES
PRIOR_GENERATION = 2
FUTURE_GENERATION = 4
LOSS_FIELDS = DISTILL.DistillLoss._fields

ACCEPTANCE_RULES = {
    "total_mean": "future-strictly-less-than-prior",
    "move_mean": "future-strictly-less-than-prior",
    "type_mean_max_ratio": 1.02,
    "build_mean_max_ratio": 1.05,
    "total_p99_max_ratio": 1.05,
    "opening_type_nonworsened_required": 4,
    "opening_type_rows": len(FORK.PREREGISTERED_EARLY_PASS_ROWS),
}

FULL_DEVELOPMENT_RULES = {
    "acceptance_required": True,
    "total_mean_max": 0.35,
    "total_p99_max": 3.5,
    "type_mean_max": 0.08,
    "build_mean_max": 0.019,
}


class TrajectoryProbeError(ValueError):
    """A same-arm trajectory contract or report invariant failed."""


def canonical_json(value: Any) -> bytes:
    return json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


def identity_sha256(value: Any) -> str:
    return hashlib.sha256(canonical_json(value)).hexdigest()


def _clean(value: Mapping[str, Any], context: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{context} must be a mapping")
    try:
        clean = json.loads(canonical_json(dict(value)))
    except (TypeError, ValueError) as error:
        raise TrajectoryProbeError(f"{context} is not strict JSON") from error
    if type(clean) is not dict:
        raise TrajectoryProbeError(f"{context} must be an object")
    return clean


def _sha(value: Any, context: str) -> str:
    if (
        type(value) is not str
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise TrajectoryProbeError(f"{context} must be a lowercase SHA-256")
    return value


def _exact_clock(
    summary: Mapping[str, Any],
    *,
    step: int,
    examples: int,
) -> dict[str, int]:
    value = _clean(summary, "checkpoint clock")
    expected = {
        "step": step,
        "optimizer_step": step,
        "examples_seen": examples,
        "sampler_epoch": 0,
        "sampler_cursor": examples,
        "parent_step": 64,
        "parent_examples_seen": 512,
        "parent_sampler_cursor": 512,
        "fork_updates": step - 64,
        "fork_examples_seen": examples - 512,
        "training_row_start": 512,
        "training_row_end_exclusive": examples,
        "fresh_parameter_count": DISTILL.FRESH_PARAMETER_COUNT,
        "gradient_accumulation_steps": 8,
    }
    if value != expected:
        raise TrajectoryProbeError("checkpoint trajectory clock differs")
    return value


def _checkpoint_identity(
    *,
    checkpoint_sha256: str,
    summary: Mapping[str, Any],
    generation: int,
    slot: int,
    health_sha256: str,
    step: int,
    examples: int,
) -> dict[str, Any]:
    if type(generation) is not int or type(slot) is not int:
        raise TrajectoryProbeError("checkpoint generation/slot is invalid")
    expected_generation = PRIOR_GENERATION if step == PRIOR_STEP else FUTURE_GENERATION
    if generation != expected_generation or slot != generation % 2:
        raise TrajectoryProbeError("checkpoint generation/slot differs")
    return {
        "checkpoint_sha256": _sha(checkpoint_sha256, "checkpoint"),
        "clock": _exact_clock(summary, step=step, examples=examples),
        "generation": generation,
        "slot": slot,
        "health_sha256": _sha(health_sha256, "health log"),
    }


def build_contract(
    *,
    pair: Mapping[str, Any],
    prior_contract: Mapping[str, Any],
    future_contract: Mapping[str, Any],
    prior_checkpoint_sha256: str,
    future_checkpoint_sha256: str,
    prior_summary: Mapping[str, Any],
    future_summary: Mapping[str, Any],
    prior_generation: int,
    future_generation: int,
    prior_slot: int,
    future_slot: int,
    prior_health_sha256: str,
    future_health_sha256: str,
    health_prefix_sha256: str,
    health_extension_sha256: str,
    selector: Mapping[str, Any],
    source: Mapping[str, Any],
    runtime: Mapping[str, Any],
) -> dict[str, Any]:
    """Bind the exact retained-step96 to resumed-step128 comparison."""

    pair_value = _clean(pair, "pair")
    prior_run = _clean(prior_contract, "prior contract")
    future_run = _clean(future_contract, "future contract")
    rows = _clean(selector, "selector")
    source_value = _clean(source, "source")
    runtime_value = _clean(runtime, "runtime")
    if pair_value.get("pair_sha256") != identity_sha256(
        {key: value for key, value in pair_value.items() if key != "pair_sha256"}
    ):
        raise TrajectoryProbeError("pair digest differs")
    if prior_run != future_run:
        raise TrajectoryProbeError("trajectory must use one identical TYPE1 contract")
    if (
        prior_run.get("fork", {}).get("arm") != ARM
        or prior_run.get("fork", {}).get("pair") != pair_value
        or prior_run.get("fork", {}).get("early_pass_type_multiplier") != 1.0
    ):
        raise TrajectoryProbeError("trajectory TYPE1 contract/pair differs")
    window = pair_value.get("training_window", {})
    if window != {
        "start": 512,
        "end_exclusive": FUTURE_EXAMPLES,
        "max_fork_updates": 64,
        "gradient_accumulation_steps": 8,
        "same_rows_and_order_for_both_arms": True,
    }:
        raise TrajectoryProbeError("trajectory pair window differs")
    if rows != PROBE.fixed_row_selector(
        start=rows.get("start"),
        count=rows.get("count"),
        plan_samples=rows.get("plan_samples"),
        trained_prefix=rows.get("trained_prefix_at_probe"),
    ):
        raise TrajectoryProbeError("fixed selector semantics differ")
    if (
        rows["trained_prefix_at_probe"] != FUTURE_EXAMPLES
        or rows["start"] < FUTURE_EXAMPLES
    ):
        raise TrajectoryProbeError("selector overlaps the resumed training prefix")
    if runtime_value.get("algorithm") != (
        "single-process-prior-then-future-sequential-physical-b1"
    ):
        raise TrajectoryProbeError("trajectory runtime algorithm differs")
    _sha(source_value.get("source_sha256"), "trajectory source")
    prior = _checkpoint_identity(
        checkpoint_sha256=prior_checkpoint_sha256,
        summary=prior_summary,
        generation=prior_generation,
        slot=prior_slot,
        health_sha256=prior_health_sha256,
        step=PRIOR_STEP,
        examples=PRIOR_EXAMPLES,
    )
    future = _checkpoint_identity(
        checkpoint_sha256=future_checkpoint_sha256,
        summary=future_summary,
        generation=future_generation,
        slot=future_slot,
        health_sha256=future_health_sha256,
        step=FUTURE_STEP,
        examples=FUTURE_EXAMPLES,
    )
    if prior["checkpoint_sha256"] == future["checkpoint_sha256"]:
        raise TrajectoryProbeError("prior and future checkpoints must differ")
    value = {
        "format": TRAJECTORY_FORMAT,
        "version": TRAJECTORY_VERSION,
        "pair": pair_value,
        "arm": {
            "name": ARM,
            "contract_sha256": prior_run["contract_sha256"],
        },
        "checkpoints": {"prior": prior, "future": future},
        "continuation": {
            "additional_updates": ADDITIONAL_UPDATES,
            "training_rows": [TRAINING_ROW_START, TRAINING_ROW_END_EXCLUSIVE],
            "health_prefix_must_be_byte_identical": True,
            "health_prefix_sha256": _sha(
                health_prefix_sha256, "health prefix"
            ),
            "health_extension_sha256": _sha(
                health_extension_sha256, "health extension"
            ),
            "optimizer_reset_allowed": False,
            "sample_replay_allowed": False,
        },
        "selector": rows,
        "preregistered_early_pass_rows": list(
            FORK.PREREGISTERED_EARLY_PASS_ROWS
        ),
        "acceptance_rules": dict(ACCEPTANCE_RULES),
        "full_development_rules": dict(FULL_DEVELOPMENT_RULES),
        "source": source_value,
        "runtime": runtime_value,
    }
    value["contract_sha256"] = identity_sha256(value)
    return value


def validate_contract(value: Mapping[str, Any]) -> dict[str, Any]:
    clean = _clean(value, "trajectory contract")
    expected = {
        "format",
        "version",
        "pair",
        "arm",
        "checkpoints",
        "continuation",
        "selector",
        "preregistered_early_pass_rows",
        "acceptance_rules",
        "full_development_rules",
        "source",
        "runtime",
        "contract_sha256",
    }
    if set(clean) != expected:
        raise TrajectoryProbeError("trajectory contract fields differ")
    digest = clean.pop("contract_sha256")
    if (
        clean.get("format") != TRAJECTORY_FORMAT
        or clean.get("version") != TRAJECTORY_VERSION
        or digest != identity_sha256(clean)
    ):
        raise TrajectoryProbeError("trajectory contract digest differs")
    pair = clean["pair"]
    if pair.get("pair_sha256") != identity_sha256(
        {key: item for key, item in pair.items() if key != "pair_sha256"}
    ):
        raise TrajectoryProbeError("trajectory pair digest differs")
    if clean["arm"] != {
        "name": ARM,
        "contract_sha256": clean["arm"].get("contract_sha256"),
    }:
        raise TrajectoryProbeError("trajectory arm fields differ")
    _sha(clean["arm"]["contract_sha256"], "TYPE1 contract")
    window = pair.get("training_window", {})
    if window != {
        "start": 512,
        "end_exclusive": FUTURE_EXAMPLES,
        "max_fork_updates": 64,
        "gradient_accumulation_steps": 8,
        "same_rows_and_order_for_both_arms": True,
    }:
        raise TrajectoryProbeError("trajectory pair window differs")
    checkpoints = clean["checkpoints"]
    if type(checkpoints) is not dict or set(checkpoints) != {"prior", "future"}:
        raise TrajectoryProbeError("trajectory checkpoints differ")
    expected_checkpoint_fields = {
        "checkpoint_sha256",
        "clock",
        "generation",
        "slot",
        "health_sha256",
    }
    for name, step, examples, generation in (
        ("prior", PRIOR_STEP, PRIOR_EXAMPLES, PRIOR_GENERATION),
        ("future", FUTURE_STEP, FUTURE_EXAMPLES, FUTURE_GENERATION),
    ):
        item = checkpoints[name]
        if type(item) is not dict or set(item) != expected_checkpoint_fields:
            raise TrajectoryProbeError("trajectory checkpoint fields differ")
        _sha(item["checkpoint_sha256"], f"{name} checkpoint")
        _sha(item["health_sha256"], f"{name} health")
        _exact_clock(item["clock"], step=step, examples=examples)
        if item["generation"] != generation or item["slot"] != generation % 2:
            raise TrajectoryProbeError("trajectory generation/slot differs")
    if checkpoints["prior"]["checkpoint_sha256"] == checkpoints["future"]["checkpoint_sha256"]:
        raise TrajectoryProbeError("trajectory checkpoints must differ")
    continuation = clean["continuation"]
    expected_continuation_fields = {
        "additional_updates",
        "training_rows",
        "health_prefix_must_be_byte_identical",
        "health_prefix_sha256",
        "health_extension_sha256",
        "optimizer_reset_allowed",
        "sample_replay_allowed",
    }
    if type(continuation) is not dict or set(continuation) != expected_continuation_fields:
        raise TrajectoryProbeError("trajectory continuation fields differ")
    if (
        continuation["additional_updates"] != ADDITIONAL_UPDATES
        or continuation["training_rows"]
        != [TRAINING_ROW_START, TRAINING_ROW_END_EXCLUSIVE]
        or continuation["health_prefix_must_be_byte_identical"] is not True
        or continuation["optimizer_reset_allowed"] is not False
        or continuation["sample_replay_allowed"] is not False
    ):
        raise TrajectoryProbeError("trajectory continuation semantics differ")
    _sha(continuation["health_prefix_sha256"], "health prefix")
    _sha(continuation["health_extension_sha256"], "health extension")
    selector = clean["selector"]
    if selector != PROBE.fixed_row_selector(
        start=selector.get("start"),
        count=selector.get("count"),
        plan_samples=selector.get("plan_samples"),
        trained_prefix=selector.get("trained_prefix_at_probe"),
    ):
        raise TrajectoryProbeError("trajectory selector differs")
    if selector["trained_prefix_at_probe"] != FUTURE_EXAMPLES:
        raise TrajectoryProbeError("trajectory selector clock differs")
    registered = clean["preregistered_early_pass_rows"]
    if (
        registered != list(FORK.PREREGISTERED_EARLY_PASS_ROWS)
        or not all(selector["start"] <= row < selector["end_exclusive"] for row in registered)
    ):
        raise TrajectoryProbeError("trajectory registered rows differ")
    if clean["acceptance_rules"] != ACCEPTANCE_RULES:
        raise TrajectoryProbeError("trajectory acceptance rules differ")
    if clean["full_development_rules"] != FULL_DEVELOPMENT_RULES:
        raise TrajectoryProbeError("trajectory full-development rules differ")
    _sha(clean.get("source", {}).get("source_sha256"), "trajectory source")
    if clean.get("runtime", {}).get("algorithm") != (
        "single-process-prior-then-future-sequential-physical-b1"
    ):
        raise TrajectoryProbeError("trajectory runtime differs")
    clean["contract_sha256"] = digest
    return clean


def _ratio(future: float, prior: float) -> float:
    if prior <= 0.0:
        if future == prior:
            return 1.0
        return math.inf
    return future / prior


def _gate_metrics(
    prior: Mapping[str, Any],
    future: Mapping[str, Any],
    preregistered: list[Mapping[str, Any]],
) -> dict[str, Any]:
    prior_mean = prior["mean"]
    future_mean = future["mean"]
    prior_p99 = prior["total_distribution"]["p99"]
    future_p99 = future["total_distribution"]["p99"]
    nonworsened = sum(
        row["future"]["type_kl"] <= row["prior"]["type_kl"]
        for row in preregistered
    )
    acceptance = {
        "total_mean_improved": future_mean["total"] < prior_mean["total"],
        "move_mean_improved": future_mean["move_kl"] < prior_mean["move_kl"],
        "type_mean_within_ratio": _ratio(
            future_mean["type_kl"], prior_mean["type_kl"]
        )
        <= ACCEPTANCE_RULES["type_mean_max_ratio"],
        "build_mean_within_ratio": _ratio(
            future_mean["build_kl"], prior_mean["build_kl"]
        )
        <= ACCEPTANCE_RULES["build_mean_max_ratio"],
        "total_p99_within_ratio": _ratio(future_p99, prior_p99)
        <= ACCEPTANCE_RULES["total_p99_max_ratio"],
        "opening_type_nonworsened": nonworsened
        >= ACCEPTANCE_RULES["opening_type_nonworsened_required"],
    }
    accepted = all(acceptance.values())
    readiness = {
        "acceptance_passed": accepted,
        "total_mean_within_limit": future_mean["total"]
        <= FULL_DEVELOPMENT_RULES["total_mean_max"],
        "total_p99_within_limit": future_p99
        <= FULL_DEVELOPMENT_RULES["total_p99_max"],
        "type_mean_within_limit": future_mean["type_kl"]
        <= FULL_DEVELOPMENT_RULES["type_mean_max"],
        "build_mean_within_limit": future_mean["build_kl"]
        <= FULL_DEVELOPMENT_RULES["build_mean_max"],
    }
    return {
        "acceptance": acceptance,
        "accepted": accepted,
        "full_development": readiness,
        "full_development_ready": all(readiness.values()),
        "opening_type_nonworsened_count": nonworsened,
        "observed_ratios": {
            "type_mean": _ratio(future_mean["type_kl"], prior_mean["type_kl"]),
            "build_mean": _ratio(future_mean["build_kl"], prior_mean["build_kl"]),
            "total_p99": _ratio(future_p99, prior_p99),
        },
    }


def bind_report(
    *,
    contract: Mapping[str, Any],
    losses: np.ndarray,
    phases: np.ndarray,
    is_build: np.ndarray,
    record_indices: np.ndarray,
    ticks: np.ndarray,
    early_pass_eligible: np.ndarray,
    elapsed_seconds: float,
) -> dict[str, Any]:
    contract_value = validate_contract(contract)
    count = contract_value["selector"]["count"]
    matrix = np.asarray(losses, np.float32)
    if matrix.shape != (count, 2, len(LOSS_FIELDS)):
        raise TrajectoryProbeError("trajectory loss matrix shape differs")
    metadata = tuple(
        np.asarray(value)
        for value in (phases, is_build, record_indices, ticks, early_pass_eligible)
    )
    if any(value.shape != (count,) for value in metadata):
        raise TrajectoryProbeError("trajectory row metadata shape differs")
    if not np.all(np.isfinite(matrix)):
        raise TrajectoryProbeError("trajectory loss matrix is non-finite")
    start = contract_value["selector"]["start"]
    rows = []
    for index in range(count):
        prior = {
            name: float(matrix[index, 0, column])
            for column, name in enumerate(LOSS_FIELDS)
        }
        future = {
            name: float(matrix[index, 1, column])
            for column, name in enumerate(LOSS_FIELDS)
        }
        rows.append(
            {
                "cache_row": start + index,
                "record_index": int(record_indices[index]),
                "tick": int(ticks[index]),
                "phase": int(phases[index]),
                "is_build": bool(is_build[index]),
                "early_pass_eligible": bool(early_pass_eligible[index]),
                "prior": prior,
                "future": future,
                "future_minus_prior": {
                    name: future[name] - prior[name] for name in LOSS_FIELDS
                },
            }
        )
    prior_summary = PROBE.summarize_loss_matrix(matrix[:, 0, :])
    future_summary = PROBE.summarize_loss_matrix(matrix[:, 1, :])
    registered = set(contract_value["preregistered_early_pass_rows"])
    preregistered = [row for row in rows if row["cache_row"] in registered]
    if len(preregistered) != len(registered):
        raise TrajectoryProbeError("preregistered rows are missing")
    if not math.isfinite(elapsed_seconds) or elapsed_seconds < 0:
        raise TrajectoryProbeError("trajectory elapsed time differs")
    gates = _gate_metrics(prior_summary, future_summary, preregistered)
    value = {
        "format": REPORT_FORMAT,
        "version": REPORT_VERSION,
        "contract": contract_value,
        "metrics": {
            "prior": prior_summary,
            "future": future_summary,
            "future_minus_prior_mean": {
                name: future_summary["mean"][name]
                - prior_summary["mean"][name]
                for name in PROBE.MEAN_LOSS_FIELDS
            },
            "early_pass_eligible_rows": int(np.sum(early_pass_eligible)),
            "preregistered_early_pass": preregistered,
            "gates": gates,
        },
        "loss_fields": list(LOSS_FIELDS),
        "rows": rows,
        "loss_tensor_sha256": hashlib.sha256(
            matrix.astype("<f4", copy=False).tobytes(order="C")
        ).hexdigest(),
        "runtime": {"elapsed_seconds": float(elapsed_seconds)},
    }
    value["report_sha256"] = identity_sha256(value)
    return value


def validate_report(value: Mapping[str, Any]) -> dict[str, Any]:
    clean = _clean(value, "trajectory report")
    expected = {
        "format",
        "version",
        "contract",
        "metrics",
        "loss_fields",
        "rows",
        "loss_tensor_sha256",
        "runtime",
        "report_sha256",
    }
    if set(clean) != expected:
        raise TrajectoryProbeError("trajectory report fields differ")
    digest = clean.pop("report_sha256")
    if (
        clean.get("format") != REPORT_FORMAT
        or clean.get("version") != REPORT_VERSION
        or digest != identity_sha256(clean)
    ):
        raise TrajectoryProbeError("trajectory report digest differs")
    contract = validate_contract(clean["contract"])
    clean["contract"] = contract
    if clean["loss_fields"] != list(LOSS_FIELDS):
        raise TrajectoryProbeError("trajectory report loss fields differ")
    rows = clean["rows"]
    count = contract["selector"]["count"]
    start = contract["selector"]["start"]
    if type(rows) is not list or len(rows) != count:
        raise TrajectoryProbeError("trajectory report row count differs")
    matrix = np.empty((count, 2, len(LOSS_FIELDS)), np.float32)
    expected_row_fields = {
        "cache_row",
        "record_index",
        "tick",
        "phase",
        "is_build",
        "early_pass_eligible",
        "prior",
        "future",
        "future_minus_prior",
    }
    for index, row in enumerate(rows):
        if type(row) is not dict or set(row) != expected_row_fields:
            raise TrajectoryProbeError("trajectory report row fields differ")
        if row["cache_row"] != start + index:
            raise TrajectoryProbeError("trajectory report row order differs")
        for arm_index, name in enumerate(("prior", "future")):
            losses = row[name]
            if type(losses) is not dict or set(losses) != set(LOSS_FIELDS):
                raise TrajectoryProbeError("trajectory row loss fields differ")
            for column, field in enumerate(LOSS_FIELDS):
                item = losses[field]
                if type(item) not in (int, float) or not math.isfinite(item):
                    raise TrajectoryProbeError("trajectory row loss is non-finite")
                matrix[index, arm_index, column] = item
        delta = {
            field: row["future"][field] - row["prior"][field]
            for field in LOSS_FIELDS
        }
        if row["future_minus_prior"] != delta:
            raise TrajectoryProbeError("trajectory row delta differs")
    if hashlib.sha256(matrix.astype("<f4", copy=False).tobytes(order="C")).hexdigest() != clean["loss_tensor_sha256"]:
        raise TrajectoryProbeError("trajectory loss tensor digest differs")
    prior = PROBE.summarize_loss_matrix(matrix[:, 0, :])
    future = PROBE.summarize_loss_matrix(matrix[:, 1, :])
    registered = set(contract["preregistered_early_pass_rows"])
    preregistered = [row for row in rows if row["cache_row"] in registered]
    expected_metrics = {
        "prior": prior,
        "future": future,
        "future_minus_prior_mean": {
            name: future["mean"][name] - prior["mean"][name]
            for name in PROBE.MEAN_LOSS_FIELDS
        },
        "early_pass_eligible_rows": sum(
            bool(row["early_pass_eligible"]) for row in rows
        ),
        "preregistered_early_pass": preregistered,
        "gates": _gate_metrics(prior, future, preregistered),
    }
    if clean["metrics"] != expected_metrics:
        raise TrajectoryProbeError("trajectory report metrics differ")
    runtime = clean["runtime"]
    if (
        type(runtime) is not dict
        or set(runtime) != {"elapsed_seconds"}
        or type(runtime["elapsed_seconds"]) not in (int, float)
        or not math.isfinite(runtime["elapsed_seconds"])
        or runtime["elapsed_seconds"] < 0
    ):
        raise TrajectoryProbeError("trajectory report runtime differs")
    clean["report_sha256"] = digest
    return clean


def write_report(path: str | os.PathLike[str], report: Mapping[str, Any]) -> str:
    clean = validate_report(report)
    destination = Path(path)
    if destination.is_symlink() or os.path.lexists(os.fspath(destination)):
        raise FileExistsError("trajectory report destination is not fresh")
    if destination.parent.is_symlink() or not destination.parent.is_dir():
        raise TrajectoryProbeError("trajectory report parent is missing or unsafe")
    payload = canonical_json(clean) + b"\n"
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary, destination)
        os.unlink(temporary)
        directory = os.open(destination.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise
    return CORPUS.file_sha256(destination)


__all__ = [
    "ACCEPTANCE_RULES",
    "ADDITIONAL_UPDATES",
    "FULL_DEVELOPMENT_RULES",
    "FUTURE_EXAMPLES",
    "FUTURE_GENERATION",
    "FUTURE_STEP",
    "LOSS_FIELDS",
    "PRIOR_EXAMPLES",
    "PRIOR_GENERATION",
    "PRIOR_STEP",
    "TrajectoryProbeError",
    "bind_report",
    "build_contract",
    "canonical_json",
    "identity_sha256",
    "validate_contract",
    "validate_report",
    "write_report",
]
