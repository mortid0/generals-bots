"""Bounded TYPE1 Cell-Region distillation continuation from step 160.

This is deliberately a new contract rather than an extension of either sealed
earlier stage.  The preceding contract ends at global step 160.  This stage
inherits the complete compact state at step 160 and permits exactly 32 further
optimizer updates over cache rows 1280:1536.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from typing import Any, Mapping

import numpy as np

from training import policy as POLICY
from training.lg45 import cell_region_distill as DISTILL
from training.lg45 import cell_region_distill_continuation as PRIOR_CONTINUATION
from training.lg45 import cell_region_distill_fork as FORK
from training.lg45 import checkpoint as CHECKPOINT


CONTINUATION_FORMAT = "generals-bots.lg45-cell-region-distill-stage160-continuation"
CONTINUATION_VERSION = 1
CONTINUATION_ID_PATTERN = re.compile(r"[a-z0-9][a-z0-9._-]{0,127}")
PARENT_STEP = 160
FUTURE_STEP = 192
ACCUMULATION_STEPS = 8
ADDITIONAL_UPDATES = FUTURE_STEP - PARENT_STEP
PARENT_EXAMPLES = PARENT_STEP * ACCUMULATION_STEPS
FUTURE_EXAMPLES = FUTURE_STEP * ACCUMULATION_STEPS
TRAINING_ROW_START = PARENT_EXAMPLES
TRAINING_ROW_END_EXCLUSIVE = FUTURE_EXAMPLES
ARM = "type1"
EARLY_PASS_MULTIPLIER = 1.0
EXPECTED_PHASE_COUNTS = (30, 70, 68, 52, 36)
EXPECTED_ACTION_COUNTS = (243, 2, 11)  # move, build, pass
EXPECTED_LEGALITY_COUNTS = (150, 106)  # move-only, move+build
EXPECTED_TARGETED_ROWS = (1297, 1332, 1366, 1375, 1376, 1436, 1493)
EXPECTED_TARGETED_STEPS = (163, 167, 171, 172, 173, 180, 187)


class DistillContinuationError(ValueError):
    """A bounded continuation identity or state invariant failed."""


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
        result = json.loads(canonical_json(dict(value)))
    except (TypeError, ValueError) as error:
        raise DistillContinuationError(f"{context} is not strict JSON") from error
    if type(result) is not dict:
        raise DistillContinuationError(f"{context} must be an object")
    return result


def _sha(value: Any, context: str) -> str:
    if (
        type(value) is not str
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise DistillContinuationError(f"{context} must be a lowercase SHA-256")
    return value


def _strict_parent_summary(summary: Mapping[str, Any]) -> dict[str, int]:
    value = _clean(summary, "continuation parent state")
    expected = {
        "step": PARENT_STEP,
        "examples_seen": PARENT_EXAMPLES,
        "sampler_epoch": 0,
        "sampler_cursor": PARENT_EXAMPLES,
        "optimizer_step": PARENT_STEP,
        "fresh_parameter_count": DISTILL.FRESH_PARAMETER_COUNT,
        "gradient_accumulation_steps": ACCUMULATION_STEPS,
    }
    if value != expected:
        raise DistillContinuationError("continuation parent clocks differ")
    return value


def _masked_pass_probability(type_logits: np.ndarray, move: bool, build: bool) -> float:
    logits = np.asarray(type_logits, np.float32)
    if logits.shape != (len(POLICY.TYPE_NAMES),) or not np.all(np.isfinite(logits)):
        raise DistillContinuationError("teacher type logits differ")
    allowed = np.asarray((move, build, True), bool)
    selected = logits.astype(np.float64)[allowed]
    selected -= np.max(selected)
    denominator = float(np.exp(selected).sum())
    pass_position = int(np.flatnonzero(np.flatnonzero(allowed) == POLICY.TYPE_PASS)[0])
    return float(np.exp(selected[pass_position]) / denominator)


def audit_training_window(
    *,
    phases: Any,
    actions: Any,
    move_mask8: Any,
    build_mask: Any,
    teacher_type_logits: Any,
    record_indices: Any,
    ticks: Any,
) -> dict[str, Any]:
    """Build the backend-independent, preregistered row-exposure identity."""

    phases_array = np.asarray(phases)
    actions_array = np.asarray(actions)
    move_masks = np.asarray(move_mask8)
    build_masks = np.asarray(build_mask)
    teacher_types = np.asarray(teacher_type_logits)
    records = np.asarray(record_indices)
    tick_array = np.asarray(ticks)
    count = TRAINING_ROW_END_EXCLUSIVE - TRAINING_ROW_START
    if (
        phases_array.shape != (count,)
        or actions_array.shape != (count, POLICY.ACTION_SIZE)
        or move_masks.shape[0] != count
        or build_masks.shape[0] != count
        or teacher_types.shape != (count, len(POLICY.TYPE_NAMES))
        or records.shape != (count,)
        or tick_array.shape != (count,)
    ):
        raise DistillContinuationError("training exposure array shape differs")
    move_any = move_masks.astype(bool).reshape(count, -1).any(axis=1)
    build_any = build_masks.astype(bool).reshape(count, -1).any(axis=1)
    if np.any(~move_any):
        raise DistillContinuationError("continuation row lacks a legal move")
    kinds = actions_array[:, 0]
    action_type = np.where(
        kinds == POLICY.ENGINE_KIND_MOVE,
        POLICY.TYPE_MOVE,
        np.where(
            kinds == POLICY.ENGINE_KIND_BUILD,
            POLICY.TYPE_BUILD,
            np.where(kinds == POLICY.ENGINE_KIND_PASS, POLICY.TYPE_PASS, -1),
        ),
    )
    if np.any(action_type < 0):
        raise DistillContinuationError("continuation action kind differs")
    # The materialized cache is already legality checked.  Recheck the exact
    # selected conditional entries here so this exposure identity stands alone.
    legal = np.ones(count, bool)
    for index, action in enumerate(actions_array):
        kind, row, column, direction, split = (int(value) for value in action)
        if kind == POLICY.ENGINE_KIND_MOVE:
            structural = (
                0 <= row < build_masks.shape[1]
                and 0 <= column < build_masks.shape[2]
                and 0 <= direction < POLICY.NUM_DIRECTIONS
                and 0 <= split < 2
            )
            legal[index] = structural and bool(
                move_masks[index, direction + POLICY.NUM_DIRECTIONS * split, row, column]
            )
        elif kind == POLICY.ENGINE_KIND_BUILD:
            structural = (
                0 <= row < build_masks.shape[1]
                and 0 <= column < build_masks.shape[2]
            )
            legal[index] = structural and bool(build_masks[index, row, column])
        else:
            legal[index] = kind == POLICY.ENGINE_KIND_PASS
    if not np.all(legal):
        raise DistillContinuationError("continuation contains an illegal label")
    pass_probabilities = np.asarray(
        [
            _masked_pass_probability(teacher_types[index], bool(move_any[index]), bool(build_any[index]))
            for index in range(count)
        ],
        np.float64,
    )
    eligible = (
        (phases_array == FORK.EARLY_PHASE)
        & move_any
        & (~build_any)
        & (pass_probabilities >= FORK.TEACHER_PASS_THRESHOLD)
    )
    targeted = []
    for local in np.flatnonzero(eligible):
        cache_row = TRAINING_ROW_START + int(local)
        targeted.append(
            {
                "cache_row": cache_row,
                "optimizer_step": PARENT_STEP + 1 + int(local) // ACCUMULATION_STEPS,
                "record_index": int(records[local]),
                "tick": int(tick_array[local]),
                "phase": int(phases_array[local]),
                "expert_action": POLICY.TYPE_NAMES[int(action_type[local])],
                "move_any": bool(move_any[local]),
                "build_any": bool(build_any[local]),
                "teacher_pass_probability": float(pass_probabilities[local]),
            }
        )
    phase_counts = tuple(
        int(np.sum(phases_array == phase)) for phase in range(5)
    )
    action_counts = tuple(
        int(np.sum(action_type == action)) for action in range(len(POLICY.TYPE_NAMES))
    )
    legality_counts = (
        int(np.sum(move_any & (~build_any))),
        int(np.sum(move_any & build_any)),
    )
    if (
        phase_counts != EXPECTED_PHASE_COUNTS
        or action_counts != EXPECTED_ACTION_COUNTS
        or legality_counts != EXPECTED_LEGALITY_COUNTS
        or tuple(row["cache_row"] for row in targeted) != EXPECTED_TARGETED_ROWS
        or tuple(row["optimizer_step"] for row in targeted) != EXPECTED_TARGETED_STEPS
    ):
        raise DistillContinuationError("continuation training exposure differs")
    value = {
        "format": f"{CONTINUATION_FORMAT}-training-exposure",
        "version": 1,
        "window": [TRAINING_ROW_START, TRAINING_ROW_END_EXCLUSIVE],
        "samples": count,
        "phase_counts": list(phase_counts),
        "action_counts": {
            POLICY.TYPE_NAMES[index]: action_counts[index]
            for index in range(len(POLICY.TYPE_NAMES))
        },
        "legality_counts": {
            "move_legal_build_illegal": legality_counts[0],
            "move_legal_build_legal": legality_counts[1],
            "illegal_expert_labels": 0,
        },
        "targeted_early_pass_rows": targeted,
        "targeted_early_pass_count": len(targeted),
        "teacher_pass_probability_algorithm": (
            "float64-host-masked-softmax-from-float32-cache"
        ),
    }
    value["exposure_sha256"] = identity_sha256(value)
    return value


def validate_training_exposure(value: Mapping[str, Any]) -> dict[str, Any]:
    clean = _clean(value, "training exposure")
    digest = clean.pop("exposure_sha256", None)
    if (
        clean.get("format") != f"{CONTINUATION_FORMAT}-training-exposure"
        or clean.get("version") != 1
        or digest != identity_sha256(clean)
        or clean.get("window") != [TRAINING_ROW_START, TRAINING_ROW_END_EXCLUSIVE]
        or clean.get("samples") != TRAINING_ROW_END_EXCLUSIVE - TRAINING_ROW_START
        or clean.get("phase_counts") != list(EXPECTED_PHASE_COUNTS)
        or clean.get("action_counts")
        != {
            POLICY.TYPE_NAMES[index]: EXPECTED_ACTION_COUNTS[index]
            for index in range(len(POLICY.TYPE_NAMES))
        }
        or clean.get("legality_counts")
        != {
            "move_legal_build_illegal": EXPECTED_LEGALITY_COUNTS[0],
            "move_legal_build_legal": EXPECTED_LEGALITY_COUNTS[1],
            "illegal_expert_labels": 0,
        }
        or clean.get("targeted_early_pass_count") != len(EXPECTED_TARGETED_ROWS)
    ):
        raise DistillContinuationError("training exposure identity differs")
    rows = clean.get("targeted_early_pass_rows")
    if (
        type(rows) is not list
        or tuple(row.get("cache_row") for row in rows) != EXPECTED_TARGETED_ROWS
        or tuple(row.get("optimizer_step") for row in rows) != EXPECTED_TARGETED_STEPS
        or any(
            row.get("phase") != 0
            or row.get("expert_action") != "pass"
            or row.get("move_any") is not True
            or row.get("build_any") is not False
            or type(row.get("teacher_pass_probability")) not in (int, float)
            or not math.isfinite(row["teacher_pass_probability"])
            or row["teacher_pass_probability"] < FORK.TEACHER_PASS_THRESHOLD
            for row in rows
        )
    ):
        raise DistillContinuationError("targeted exposure rows differ")
    clean["exposure_sha256"] = digest
    return clean


def build_run_contract(
    *,
    continuation_id: str,
    stage_parent_snapshot: Mapping[str, Any],
    stage_parent_health_sha256: str,
    base_contract: Mapping[str, Any],
    input_cache: Mapping[str, Any],
    teacher_cache: Mapping[str, Any],
    training_exposure: Mapping[str, Any],
    source: Mapping[str, Any],
    runtime: Mapping[str, Any],
) -> dict[str, Any]:
    """Bind one exact step160→192 continuation without optimizer reset."""

    if (
        type(continuation_id) is not str
        or CONTINUATION_ID_PATTERN.fullmatch(continuation_id) is None
    ):
        raise DistillContinuationError("continuation id is invalid")
    snapshot = _clean(stage_parent_snapshot, "stage parent snapshot")
    parent_contract = _clean(snapshot.get("run_contract"), "stage parent contract")
    base = _clean(base_contract, "base distillation contract")
    inputs = _clean(input_cache, "input cache")
    teachers = _clean(teacher_cache, "teacher cache")
    exposure = validate_training_exposure(training_exposure)
    source_value = _clean(source, "continuation source")
    runtime_value = _clean(runtime, "continuation runtime")
    if (
        snapshot.get("checkpoint_sha256") is None
        or snapshot.get("run_contract_sha256") != parent_contract.get("contract_sha256")
        or parent_contract.get("continuation", {}).get("format")
        != PRIOR_CONTINUATION.CONTINUATION_FORMAT
        or parent_contract.get("continuation", {}).get("arm") != ARM
        or parent_contract.get("continuation", {}).get("dynamic_early_pass_type_multiplier") != EARLY_PASS_MULTIPLIER
        or parent_contract.get("continuation", {}).get("training_window", {}).get("end_exclusive")
        != PARENT_EXAMPLES
        or base.get("contract_sha256")
        != parent_contract.get("continuation", {}).get("base_distillation_contract_sha256")
        or teachers.get("input_cache_payload_sha256") != inputs.get("payload_sha256")
        or runtime_value.get("algorithm")
        != "sequential-physical-b1-stage160-type1-continuation"
    ):
        raise DistillContinuationError("continuation parent/base/cache/runtime differs")
    _strict_parent_summary(snapshot.get("state"))
    for item, context in (
        (snapshot.get("snapshot_sha256"), "stage parent snapshot"),
        (snapshot.get("checkpoint_sha256"), "stage parent checkpoint"),
        (stage_parent_health_sha256, "stage parent health"),
        (base.get("contract_sha256"), "base contract"),
        (inputs.get("payload_sha256"), "input cache"),
        (teachers.get("payload_sha256"), "teacher cache"),
        (source_value.get("source_sha256"), "continuation source"),
    ):
        _sha(item, context)
    value = {
        "format": CHECKPOINT.RUN_CONTRACT_FORMAT,
        "version": CHECKPOINT.RUN_CONTRACT_VERSION,
        "config": base["config"],
        "config_sha256": base["config_sha256"],
        "model": base["model"],
        "data": base["data"],
        "runtime": runtime_value,
        "source": source_value,
        "continuation": {
            "format": CONTINUATION_FORMAT,
            "version": CONTINUATION_VERSION,
            "continuation_id": continuation_id,
            "arm": ARM,
            "dynamic_early_pass_type_multiplier": EARLY_PASS_MULTIPLIER,
            "stage_parent": {
                "snapshot_sha256": snapshot["snapshot_sha256"],
                "checkpoint_sha256": snapshot["checkpoint_sha256"],
                "contract_sha256": parent_contract["contract_sha256"],
                "health_sha256": _sha(stage_parent_health_sha256, "stage parent health"),
                "state": _strict_parent_summary(snapshot["state"]),
                "pair_sha256": _sha(
                    parent_contract["continuation"]["stage_parent"]["pair_sha256"],
                    "matched fork pair",
                ),
            },
            "base_distillation_contract_sha256": base["contract_sha256"],
            "input_cache": inputs,
            "teacher_cache": teachers,
            "training_exposure": exposure,
            "training_window": {
                "start": TRAINING_ROW_START,
                "end_exclusive": TRAINING_ROW_END_EXCLUSIVE,
                "additional_updates": ADDITIONAL_UPDATES,
                "gradient_accumulation_steps": ACCUMULATION_STEPS,
            },
            "state_inheritance": [
                "fresh_trainable_params",
                "fresh_adam_first_moment",
                "fresh_adam_second_moment",
                "adam_count",
                "rng_key",
                "global_step",
                "examples_seen",
                "sampler_epoch",
                "sampler_cursor",
            ],
            "optimizer_reset_allowed": False,
            "sample_replay_allowed": False,
            "parent_mutation_allowed": False,
            "checkpoint_rotation": "save-generation-modulo-two",
        },
    }
    return CHECKPOINT.bind_run_contract(value)


def validate_continuation_state(
    state: DISTILL.CellRegionDistillState,
    config: DISTILL.DistillConfig,
    *,
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, int]:
    try:
        summary = DISTILL.validate_distill_state(state, config, metadata=metadata)
    except (DISTILL.DistillContractError, TypeError) as error:
        raise DistillContinuationError("continuation base state differs") from error
    step = summary["step"]
    if (
        config.gradient_accumulation_steps != ACCUMULATION_STEPS
        or step < PARENT_STEP
        or step > FUTURE_STEP
        or summary["examples_seen"] != step * ACCUMULATION_STEPS
        or summary["sampler_epoch"] != 0
        or summary["sampler_cursor"] != summary["examples_seen"]
    ):
        raise DistillContinuationError("continuation state clocks differ")
    updates = step - PARENT_STEP
    return {
        **summary,
        "stage_parent_step": PARENT_STEP,
        "stage_parent_examples_seen": PARENT_EXAMPLES,
        "continuation_updates": updates,
        "continuation_examples_seen": updates * ACCUMULATION_STEPS,
        "training_row_start": TRAINING_ROW_START,
        "training_row_end_exclusive": summary["sampler_cursor"],
    }


def checkpoint_metadata(
    summary: Mapping[str, int],
    *,
    contract: Mapping[str, Any],
    parameter_layout: DISTILL.ParameterLayout,
) -> dict[str, Any]:
    continuation = contract["continuation"]
    return {
        **dict(summary),
        "continuation_id": continuation["continuation_id"],
        "stage_parent_snapshot_sha256": continuation["stage_parent"]["snapshot_sha256"],
        "stage_parent_checkpoint_sha256": continuation["stage_parent"]["checkpoint_sha256"],
        "stage_parent_contract_sha256": continuation["stage_parent"]["contract_sha256"],
        "stage_parent_health_sha256": continuation["stage_parent"]["health_sha256"],
        "training_exposure_sha256": continuation["training_exposure"]["exposure_sha256"],
        "parameter_layout": parameter_layout.to_dict(),
        "optimizer_reset": False,
        "sample_replay": False,
    }


__all__ = [
    "ACCUMULATION_STEPS",
    "ADDITIONAL_UPDATES",
    "ARM",
    "CONTINUATION_FORMAT",
    "CONTINUATION_VERSION",
    "DistillContinuationError",
    "EXPECTED_TARGETED_ROWS",
    "EXPECTED_TARGETED_STEPS",
    "FUTURE_EXAMPLES",
    "FUTURE_STEP",
    "PARENT_EXAMPLES",
    "PARENT_STEP",
    "TRAINING_ROW_END_EXCLUSIVE",
    "TRAINING_ROW_START",
    "audit_training_window",
    "build_run_contract",
    "canonical_json",
    "checkpoint_metadata",
    "identity_sha256",
    "validate_continuation_state",
    "validate_training_exposure",
]
