"""Preregistered fixed-tail trajectory probe for TYPE1 step160→192."""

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
from training.lg45 import cell_region_distill_continuation as PRIOR_CONTINUATION
from training.lg45 import cell_region_distill_stage160 as CONTINUATION
from training.lg45 import cell_region_distill_fork as FORK
from training.lg45 import cell_region_distill_paired_probe as PAIRED_PROBE
from training.lg45 import cell_region_distill_probe as PROBE
from training.lg45 import cell_region_distill_trajectory_probe as BASE_TRAJECTORY
from training.lg45 import checkpoint as CHECKPOINT
from training.lg45 import corpus_format as CORPUS


TRAJECTORY_FORMAT = "generals-bots.lg45-cell-region-distill-stage160-trajectory"
TRAJECTORY_VERSION = 1
REPORT_FORMAT = f"{TRAJECTORY_FORMAT}-report"
REPORT_VERSION = 1
PRIOR_STEP = CONTINUATION.PARENT_STEP
FUTURE_STEP = CONTINUATION.FUTURE_STEP
PRIOR_EXAMPLES = CONTINUATION.PARENT_EXAMPLES
FUTURE_EXAMPLES = CONTINUATION.FUTURE_EXAMPLES
PRIOR_GENERATION = 2
FUTURE_GENERATION = 2
LOSS_FIELDS = DISTILL.DistillLoss._fields
ACCEPTANCE_RULES = dict(BASE_TRAJECTORY.ACCEPTANCE_RULES)
FULL_DEVELOPMENT_RULES = dict(BASE_TRAJECTORY.FULL_DEVELOPMENT_RULES)


class ContinuationTrajectoryError(ValueError):
    """A staged trajectory contract or report invariant failed."""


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
        raise ContinuationTrajectoryError(f"{context} is not strict JSON") from error
    if type(clean) is not dict:
        raise ContinuationTrajectoryError(f"{context} must be an object")
    return clean


def _sha(value: Any, context: str) -> str:
    if (
        type(value) is not str
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ContinuationTrajectoryError(f"{context} must be a lowercase SHA-256")
    return value


def _prior_clock(summary: Mapping[str, Any]) -> dict[str, int]:
    value = _clean(summary, "prior clock")
    expected = {
        "step": PRIOR_STEP,
        "examples_seen": PRIOR_EXAMPLES,
        "sampler_epoch": 0,
        "sampler_cursor": PRIOR_EXAMPLES,
        "optimizer_step": PRIOR_STEP,
        "fresh_parameter_count": DISTILL.FRESH_PARAMETER_COUNT,
        "gradient_accumulation_steps": CONTINUATION.ACCUMULATION_STEPS,
    }
    if value != expected:
        raise ContinuationTrajectoryError("prior clock differs")
    return value


def _future_clock(summary: Mapping[str, Any]) -> dict[str, int]:
    value = _clean(summary, "future clock")
    expected = {
        "step": FUTURE_STEP,
        "examples_seen": FUTURE_EXAMPLES,
        "sampler_epoch": 0,
        "sampler_cursor": FUTURE_EXAMPLES,
        "optimizer_step": FUTURE_STEP,
        "fresh_parameter_count": DISTILL.FRESH_PARAMETER_COUNT,
        "gradient_accumulation_steps": CONTINUATION.ACCUMULATION_STEPS,
        "stage_parent_step": PRIOR_STEP,
        "stage_parent_examples_seen": PRIOR_EXAMPLES,
        "continuation_updates": CONTINUATION.ADDITIONAL_UPDATES,
        "continuation_examples_seen": CONTINUATION.ADDITIONAL_UPDATES
        * CONTINUATION.ACCUMULATION_STEPS,
        "training_row_start": CONTINUATION.TRAINING_ROW_START,
        "training_row_end_exclusive": CONTINUATION.TRAINING_ROW_END_EXCLUSIVE,
    }
    if value != expected:
        raise ContinuationTrajectoryError("future clock differs")
    return value


def build_contract(
    *,
    stage_parent_snapshot: Mapping[str, Any],
    stage_parent_health_sha256: str,
    future_contract: Mapping[str, Any],
    future_checkpoint_sha256: str,
    future_summary: Mapping[str, Any],
    future_generation: int,
    future_slot: int,
    future_health_sha256: str,
    health_event_sha256: str,
    selector: Mapping[str, Any],
    source: Mapping[str, Any],
    runtime: Mapping[str, Any],
) -> dict[str, Any]:
    snapshot = _clean(stage_parent_snapshot, "stage parent snapshot")
    prior_contract = _clean(snapshot.get("run_contract"), "stage parent contract")
    future_run = _clean(future_contract, "future continuation contract")
    rows = _clean(selector, "selector")
    source_value = _clean(source, "source")
    runtime_value = _clean(runtime, "runtime")
    prior_continuation = prior_contract.get("continuation", {})
    continuation = future_run.get("continuation", {})
    if (
        snapshot.get("state") is None
        or prior_continuation.get("format") != PRIOR_CONTINUATION.CONTINUATION_FORMAT
        or prior_continuation.get("arm") != CONTINUATION.ARM
        or prior_continuation.get("dynamic_early_pass_type_multiplier") != 1.0
        or prior_continuation.get("training_window", {}).get("end_exclusive")
        != CONTINUATION.PARENT_EXAMPLES
        or continuation.get("arm") != CONTINUATION.ARM
        or continuation.get("stage_parent", {}).get("snapshot_sha256")
        != snapshot.get("snapshot_sha256")
        or continuation.get("stage_parent", {}).get("checkpoint_sha256")
        != snapshot.get("checkpoint_sha256")
        or continuation.get("stage_parent", {}).get("contract_sha256")
        != prior_contract.get("contract_sha256")
        or continuation.get("stage_parent", {}).get("health_sha256")
        != stage_parent_health_sha256
        or continuation.get("training_window")
        != {
            "start": CONTINUATION.TRAINING_ROW_START,
            "end_exclusive": CONTINUATION.TRAINING_ROW_END_EXCLUSIVE,
            "additional_updates": CONTINUATION.ADDITIONAL_UPDATES,
            "gradient_accumulation_steps": CONTINUATION.ACCUMULATION_STEPS,
        }
    ):
        raise ContinuationTrajectoryError("staged continuation lineage differs")
    CONTINUATION.validate_training_exposure(continuation["training_exposure"])
    if rows != PROBE.fixed_row_selector(
        start=rows.get("start"),
        count=rows.get("count"),
        plan_samples=rows.get("plan_samples"),
        trained_prefix=rows.get("trained_prefix_at_probe"),
    ):
        raise ContinuationTrajectoryError("selector semantics differ")
    if rows["trained_prefix_at_probe"] != FUTURE_EXAMPLES or rows["start"] < FUTURE_EXAMPLES:
        raise ContinuationTrajectoryError("selector overlaps the trained prefix")
    if runtime_value.get("algorithm") != "single-process-prior-then-future-sequential-physical-b1":
        raise ContinuationTrajectoryError("trajectory runtime differs")
    if future_generation != FUTURE_GENERATION or future_slot != FUTURE_GENERATION % 2:
        raise ContinuationTrajectoryError("future checkpoint generation differs")
    value = {
        "format": TRAJECTORY_FORMAT,
        "version": TRAJECTORY_VERSION,
        "arm": CONTINUATION.ARM,
        "checkpoints": {
            "prior": {
                "snapshot_sha256": _sha(snapshot["snapshot_sha256"], "prior snapshot"),
                "checkpoint_sha256": _sha(snapshot["checkpoint_sha256"], "prior checkpoint"),
                "contract_sha256": _sha(prior_contract["contract_sha256"], "prior contract"),
                "health_sha256": _sha(stage_parent_health_sha256, "prior health"),
                "generation": PRIOR_GENERATION,
                "slot": PRIOR_GENERATION % 2,
                "clock": _prior_clock(snapshot["state"]),
            },
            "future": {
                "checkpoint_sha256": _sha(future_checkpoint_sha256, "future checkpoint"),
                "contract_sha256": _sha(future_run["contract_sha256"], "future contract"),
                "health_sha256": _sha(future_health_sha256, "future health"),
                "generation": future_generation,
                "slot": future_slot,
                "clock": _future_clock(future_summary),
            },
        },
        "continuation": {
            "contract": future_run,
            "training_exposure": continuation["training_exposure"],
            "health_event_sha256": _sha(health_event_sha256, "future health events"),
            "health_events": {
                "start": 1,
                "updates": CONTINUATION.ADDITIONAL_UPDATES,
                "complete": 1,
                "targeted_update_steps": list(CONTINUATION.EXPECTED_TARGETED_STEPS),
            },
            "optimizer_reset_allowed": False,
            "sample_replay_allowed": False,
        },
        "selector": rows,
        "preregistered_early_pass_rows": list(FORK.PREREGISTERED_EARLY_PASS_ROWS),
        "acceptance_rules": dict(ACCEPTANCE_RULES),
        "full_development_rules": dict(FULL_DEVELOPMENT_RULES),
        "source": source_value,
        "runtime": runtime_value,
    }
    _sha(source_value.get("source_sha256"), "trajectory source")
    value["contract_sha256"] = identity_sha256(value)
    return value


def validate_contract(value: Mapping[str, Any]) -> dict[str, Any]:
    clean = _clean(value, "trajectory contract")
    digest = clean.pop("contract_sha256", None)
    if (
        clean.get("format") != TRAJECTORY_FORMAT
        or clean.get("version") != TRAJECTORY_VERSION
        or digest != identity_sha256(clean)
        or clean.get("arm") != CONTINUATION.ARM
        or clean.get("acceptance_rules") != ACCEPTANCE_RULES
        or clean.get("full_development_rules") != FULL_DEVELOPMENT_RULES
        or clean.get("preregistered_early_pass_rows")
        != list(FORK.PREREGISTERED_EARLY_PASS_ROWS)
    ):
        raise ContinuationTrajectoryError("trajectory contract identity differs")
    checkpoints = clean.get("checkpoints")
    if type(checkpoints) is not dict or set(checkpoints) != {"prior", "future"}:
        raise ContinuationTrajectoryError("trajectory checkpoint identities differ")
    prior = checkpoints["prior"]
    future = checkpoints["future"]
    if (
        set(prior)
        != {"snapshot_sha256", "checkpoint_sha256", "contract_sha256", "health_sha256", "generation", "slot", "clock"}
        or set(future)
        != {"checkpoint_sha256", "contract_sha256", "health_sha256", "generation", "slot", "clock"}
        or prior["generation"] != PRIOR_GENERATION
        or prior["slot"] != PRIOR_GENERATION % 2
        or future["generation"] != FUTURE_GENERATION
        or future["slot"] != FUTURE_GENERATION % 2
    ):
        raise ContinuationTrajectoryError("trajectory checkpoint fields differ")
    for item, context in (
        (prior["snapshot_sha256"], "prior snapshot"),
        (prior["checkpoint_sha256"], "prior checkpoint"),
        (prior["contract_sha256"], "prior contract"),
        (prior["health_sha256"], "prior health"),
        (future["checkpoint_sha256"], "future checkpoint"),
        (future["contract_sha256"], "future contract"),
        (future["health_sha256"], "future health"),
    ):
        _sha(item, context)
    _prior_clock(prior["clock"])
    _future_clock(future["clock"])
    continuation = clean.get("continuation")
    if type(continuation) is not dict or set(continuation) != {
        "contract", "training_exposure", "health_event_sha256", "health_events",
        "optimizer_reset_allowed", "sample_replay_allowed",
    }:
        raise ContinuationTrajectoryError("trajectory continuation fields differ")
    run_contract = CHECKPOINT.validate_run_contract(continuation["contract"])
    if (
        run_contract["contract_sha256"] != future["contract_sha256"]
        or run_contract["continuation"]["stage_parent"]["snapshot_sha256"]
        != prior["snapshot_sha256"]
        or run_contract["continuation"]["stage_parent"]["checkpoint_sha256"]
        != prior["checkpoint_sha256"]
        or run_contract["continuation"]["stage_parent"]["contract_sha256"]
        != prior["contract_sha256"]
        or run_contract["continuation"]["stage_parent"]["health_sha256"]
        != prior["health_sha256"]
        or continuation["training_exposure"]
        != run_contract["continuation"]["training_exposure"]
        or continuation["health_events"]
        != {
            "start": 1,
            "updates": CONTINUATION.ADDITIONAL_UPDATES,
            "complete": 1,
            "targeted_update_steps": list(CONTINUATION.EXPECTED_TARGETED_STEPS),
        }
        or continuation["optimizer_reset_allowed"] is not False
        or continuation["sample_replay_allowed"] is not False
    ):
        raise ContinuationTrajectoryError("trajectory continuation lineage differs")
    CONTINUATION.validate_training_exposure(continuation["training_exposure"])
    _sha(continuation["health_event_sha256"], "health events")
    selector = clean.get("selector")
    if selector != PROBE.fixed_row_selector(
        start=selector.get("start"), count=selector.get("count"),
        plan_samples=selector.get("plan_samples"),
        trained_prefix=selector.get("trained_prefix_at_probe"),
    ) or selector["trained_prefix_at_probe"] != FUTURE_EXAMPLES:
        raise ContinuationTrajectoryError("trajectory selector differs")
    if not all(selector["start"] <= row < selector["end_exclusive"] for row in FORK.PREREGISTERED_EARLY_PASS_ROWS):
        raise ContinuationTrajectoryError("preregistered rows lie outside selector")
    _sha(clean.get("source", {}).get("source_sha256"), "trajectory source")
    if clean.get("runtime", {}).get("algorithm") != "single-process-prior-then-future-sequential-physical-b1":
        raise ContinuationTrajectoryError("trajectory runtime differs")
    clean["contract_sha256"] = digest
    return clean


def make_paired_scan(student_forward, config):
    return PAIRED_PROBE.make_paired_sequential_probe(student_forward, config)


def _gate_metrics(prior, future, preregistered):
    return BASE_TRAJECTORY._gate_metrics(prior, future, preregistered)


def bind_report(
    *, contract: Mapping[str, Any], losses: np.ndarray, phases: np.ndarray,
    is_build: np.ndarray, record_indices: np.ndarray, ticks: np.ndarray,
    early_pass_eligible: np.ndarray, elapsed_seconds: float,
) -> dict[str, Any]:
    contract_value = validate_contract(contract)
    count = contract_value["selector"]["count"]
    matrix = np.asarray(losses, np.float32)
    metadata = tuple(np.asarray(value) for value in (phases, is_build, record_indices, ticks, early_pass_eligible))
    if matrix.shape != (count, 2, len(LOSS_FIELDS)) or any(value.shape != (count,) for value in metadata):
        raise ContinuationTrajectoryError("trajectory loss/metadata shape differs")
    if not np.all(np.isfinite(matrix)):
        raise ContinuationTrajectoryError("trajectory loss matrix is non-finite")
    start = contract_value["selector"]["start"]
    rows = []
    for index in range(count):
        prior = {name: float(matrix[index, 0, column]) for column, name in enumerate(LOSS_FIELDS)}
        future = {name: float(matrix[index, 1, column]) for column, name in enumerate(LOSS_FIELDS)}
        rows.append({
            "cache_row": start + index,
            "record_index": int(record_indices[index]),
            "tick": int(ticks[index]),
            "phase": int(phases[index]),
            "is_build": bool(is_build[index]),
            "early_pass_eligible": bool(early_pass_eligible[index]),
            "prior": prior,
            "future": future,
            "future_minus_prior": {name: future[name] - prior[name] for name in LOSS_FIELDS},
        })
    prior_summary = PROBE.summarize_loss_matrix(matrix[:, 0, :])
    future_summary = PROBE.summarize_loss_matrix(matrix[:, 1, :])
    registered = set(contract_value["preregistered_early_pass_rows"])
    preregistered = [row for row in rows if row["cache_row"] in registered]
    if len(preregistered) != len(registered) or not math.isfinite(elapsed_seconds) or elapsed_seconds < 0:
        raise ContinuationTrajectoryError("trajectory preregistration/runtime differs")
    value = {
        "format": REPORT_FORMAT,
        "version": REPORT_VERSION,
        "contract": contract_value,
        "metrics": {
            "prior": prior_summary,
            "future": future_summary,
            "future_minus_prior_mean": {
                name: future_summary["mean"][name] - prior_summary["mean"][name]
                for name in PROBE.MEAN_LOSS_FIELDS
            },
            "early_pass_eligible_rows": int(np.sum(early_pass_eligible)),
            "preregistered_early_pass": preregistered,
            "gates": _gate_metrics(prior_summary, future_summary, preregistered),
        },
        "loss_fields": list(LOSS_FIELDS),
        "rows": rows,
        "loss_tensor_sha256": hashlib.sha256(matrix.astype("<f4", copy=False).tobytes(order="C")).hexdigest(),
        "runtime": {"elapsed_seconds": float(elapsed_seconds)},
    }
    value["report_sha256"] = identity_sha256(value)
    return value


def validate_report(value: Mapping[str, Any]) -> dict[str, Any]:
    clean = _clean(value, "trajectory report")
    expected = {"format", "version", "contract", "metrics", "loss_fields", "rows", "loss_tensor_sha256", "runtime", "report_sha256"}
    digest = clean.pop("report_sha256", None)
    if set(clean) != expected - {"report_sha256"} or clean.get("format") != REPORT_FORMAT or clean.get("version") != REPORT_VERSION or digest != identity_sha256(clean):
        raise ContinuationTrajectoryError("trajectory report identity differs")
    contract = validate_contract(clean["contract"])
    count = contract["selector"]["count"]
    rows = clean["rows"]
    if clean["loss_fields"] != list(LOSS_FIELDS) or type(rows) is not list or len(rows) != count:
        raise ContinuationTrajectoryError("trajectory report rows differ")
    matrix = np.empty((count, 2, len(LOSS_FIELDS)), np.float32)
    fields = {"cache_row", "record_index", "tick", "phase", "is_build", "early_pass_eligible", "prior", "future", "future_minus_prior"}
    for index, row in enumerate(rows):
        if type(row) is not dict or set(row) != fields or row["cache_row"] != contract["selector"]["start"] + index:
            raise ContinuationTrajectoryError("trajectory report row identity differs")
        for arm_index, arm in enumerate(("prior", "future")):
            losses = row[arm]
            if type(losses) is not dict or set(losses) != set(LOSS_FIELDS):
                raise ContinuationTrajectoryError("trajectory row losses differ")
            for column, name in enumerate(LOSS_FIELDS):
                item = losses[name]
                if type(item) not in (int, float) or not math.isfinite(item):
                    raise ContinuationTrajectoryError("trajectory loss is non-finite")
                matrix[index, arm_index, column] = item
        if row["future_minus_prior"] != {name: row["future"][name] - row["prior"][name] for name in LOSS_FIELDS}:
            raise ContinuationTrajectoryError("trajectory row delta differs")
    if hashlib.sha256(matrix.astype("<f4", copy=False).tobytes(order="C")).hexdigest() != clean["loss_tensor_sha256"]:
        raise ContinuationTrajectoryError("trajectory loss tensor digest differs")
    prior = PROBE.summarize_loss_matrix(matrix[:, 0, :])
    future = PROBE.summarize_loss_matrix(matrix[:, 1, :])
    registered = set(contract["preregistered_early_pass_rows"])
    preregistered = [row for row in rows if row["cache_row"] in registered]
    expected_metrics = {
        "prior": prior,
        "future": future,
        "future_minus_prior_mean": {name: future["mean"][name] - prior["mean"][name] for name in PROBE.MEAN_LOSS_FIELDS},
        "early_pass_eligible_rows": sum(bool(row["early_pass_eligible"]) for row in rows),
        "preregistered_early_pass": preregistered,
        "gates": _gate_metrics(prior, future, preregistered),
    }
    runtime = clean["runtime"]
    if clean["metrics"] != expected_metrics or type(runtime) is not dict or set(runtime) != {"elapsed_seconds"} or type(runtime["elapsed_seconds"]) not in (int, float) or not math.isfinite(runtime["elapsed_seconds"]) or runtime["elapsed_seconds"] < 0:
        raise ContinuationTrajectoryError("trajectory report metrics/runtime differ")
    clean["contract"] = contract
    clean["report_sha256"] = digest
    return clean


def write_report(path: str | os.PathLike[str], report: Mapping[str, Any]) -> str:
    clean = validate_report(report)
    destination = Path(path)
    if destination.is_symlink() or os.path.lexists(os.fspath(destination)):
        raise FileExistsError("trajectory report destination is not fresh")
    if destination.parent.is_symlink() or not destination.parent.is_dir():
        raise ContinuationTrajectoryError("trajectory report parent is unsafe")
    payload = canonical_json(clean) + b"\n"
    descriptor, temporary = tempfile.mkstemp(prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload); handle.flush(); os.fsync(handle.fileno())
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
    "ACCEPTANCE_RULES", "ContinuationTrajectoryError", "FULL_DEVELOPMENT_RULES",
    "FUTURE_EXAMPLES", "FUTURE_GENERATION", "FUTURE_STEP", "LOSS_FIELDS",
    "PRIOR_EXAMPLES", "PRIOR_GENERATION", "PRIOR_STEP", "bind_report",
    "build_contract", "canonical_json", "identity_sha256", "make_paired_scan",
    "validate_contract", "validate_report", "write_report",
]
