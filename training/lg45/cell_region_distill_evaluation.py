"""Strict held-out-evaluation adapter for a Cell-Region distillation handoff.

The ordinary held-out evaluator accepts supervised ``BCTrainState``
checkpoints.  A distillation rolling checkpoint intentionally contains only
the 27 fresh tensors, while its handoff checkpoint contains the complete
inference tree but no supervised optimizer.  This module authenticates that
different state ABI and its complete immutable lineage without relaxing any
base/fork/pilot evaluator rule.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import stat
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Mapping

import jax
import numpy as np

from scripts import lg45_cell_region_distill as BASE_RUN
from scripts import lg45_cell_region_distill_continuation as PRIOR_RUN
from scripts import lg45_cell_region_distill_stage160 as STAGE_RUN
from scripts import lg45_cell_region_distill_stage160_trajectory as TRAJECTORY_RUN
from training.lg45 import bc as BC
from training.lg45 import bc_v2_fork as FORK
from training.lg45 import cell_region_distill as DISTILL
from training.lg45 import cell_region_distill_fork as DISTILL_FORK
from training.lg45 import cell_region_distill_stage160 as STAGE
from training.lg45 import cell_region_distill_stage160_trajectory as TRAJECTORY
from training.lg45 import cell_region_network as CR
from training.lg45 import checkpoint as CHECKPOINT
from training.lg45 import evaluation as EVALUATION
from training.lg45 import experimental_pilot as PILOT
from training.lg45 import materialized as MATERIALIZED
from training.lg45.cell_region_spec import (
    CELL_REGION_K32_SPEC,
    CELL_REGION_WEIGHT_ABI_VERSION,
)


SOURCE_FORMAT = "generals-bots.lg45-cell-region-distill-evaluation-source"
SOURCE_VERSION = 1
SOURCE_FILES = (
    "training/lg45/cell_region_distill_evaluation.py",
    "scripts/lg45_evaluate_cell_region_distill.py",
)
CHECKPOINT_FIELDS = {
    "format",
    "version",
    "config",
    "config_sha256",
    "data",
    "source",
    "model",
    "runtime",
    "continuation",
    "contract_sha256",
}
SHA256_CHARS = frozenset("0123456789abcdef")


class DistillEvaluationError(ValueError):
    """A handoff or one of its immutable evidence objects differed."""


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


def _sha(value: Any, context: str) -> str:
    if (
        type(value) is not str
        or len(value) != 64
        or any(character not in SHA256_CHARS for character in value)
    ):
        raise DistillEvaluationError(f"{context} must be a lowercase SHA-256")
    return value


def _safe_file(path: Path, context: str) -> None:
    try:
        info = path.lstat()
    except OSError as error:
        raise DistillEvaluationError(f"{context} is missing or unreadable") from error
    if stat.S_ISLNK(info.st_mode) or not stat.S_ISREG(info.st_mode):
        raise DistillEvaluationError(f"{context} must be a regular non-symlink file")


def _source_file(root: Path, relative: str) -> Path:
    pure = PurePosixPath(relative)
    if pure.is_absolute() or not pure.parts or ".." in pure.parts:
        raise DistillEvaluationError("evaluation source contains an unsafe path")
    path = root.joinpath(*pure.parts)
    _safe_file(path, f"evaluation source dependency {relative}")
    return path


def source_identity(root: Path) -> dict[str, Any]:
    """Bind this adapter on top of the frozen evaluator and training ledgers."""

    files = {
        relative: CHECKPOINT.file_sha256(_source_file(root, relative))
        for relative in sorted(SOURCE_FILES)
    }
    value = {
        "format": SOURCE_FORMAT,
        "version": SOURCE_VERSION,
        "algorithm": "sha256",
        "heldout_evaluator_source": EVALUATION.evaluation_source_identity(root),
        "stage160_source": STAGE_RUN.source_identity(root),
        "trajectory_source": TRAJECTORY_RUN.source_identity(root),
        "files": files,
    }
    value["source_sha256"] = identity_sha256(value)
    return value


def _strict_json_file(
    path: Path,
    *,
    expected_sha256: str,
    context: str,
) -> dict[str, Any]:
    expected_sha256 = _sha(expected_sha256, f"{context} whole-file digest")
    _safe_file(path, context)
    payload = path.read_bytes()
    if CHECKPOINT.file_sha256(path) != expected_sha256:
        raise DistillEvaluationError(f"{context} whole-file digest differs")

    def pairs(pairs_value):
        result = {}
        for key, value in pairs_value:
            if key in result:
                raise DistillEvaluationError(
                    f"{context} contains duplicate key {key!r}"
                )
            result[key] = value
        return result

    try:
        value = json.loads(
            payload,
            object_pairs_hook=pairs,
            parse_constant=lambda token: (_ for _ in ()).throw(
                DistillEvaluationError(f"{context} contains {token}")
            ),
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise DistillEvaluationError(f"{context} is not strict JSON") from error
    if type(value) is not dict or payload != canonical_json(value) + b"\n":
        raise DistillEvaluationError(f"{context} is not canonical JSON")
    return value


@dataclass(frozen=True)
class EvidencePaths:
    base_contract: Path
    base_contract_file_sha256: str
    parent_checkpoint: Path
    parent_contract: Path
    parent_contract_file_sha256: str
    stage_parent_snapshot: Path
    stage_parent_manifest_file_sha256: str
    stage_parent_health: Path
    stage_parent_health_sha256: str
    checkpoint_health: Path
    checkpoint_health_sha256: str
    trajectory_report: Path
    trajectory_report_file_sha256: str

    def __post_init__(self) -> None:
        for name in (
            "base_contract_file_sha256",
            "parent_contract_file_sha256",
            "stage_parent_manifest_file_sha256",
            "stage_parent_health_sha256",
            "checkpoint_health_sha256",
            "trajectory_report_file_sha256",
        ):
            _sha(getattr(self, name), name)


@dataclass(frozen=True)
class ValidatedHandoff:
    distill_config: DISTILL.DistillConfig
    objective_config: BC.BCConfig
    state_summary: dict[str, Any]
    training_provenance: dict[str, Any]
    evidence_identity: dict[str, Any]
    model_identity: dict[str, Any]
    abi_identity: dict[str, Any]


def _validate_runtime(runtime: Any) -> None:
    if type(runtime) is not dict or set(runtime) != {
        "requested_platform",
        "compute_dtype",
        "master_dtype",
        "algorithm",
        "identity",
        "requirements",
    }:
        raise DistillEvaluationError("continuation runtime fields differ")
    requirements = runtime["requirements"]
    identity = runtime["identity"]
    if (
        runtime["requested_platform"] != "gpu"
        or runtime["compute_dtype"] != "bfloat16"
        or runtime["master_dtype"] != "float32"
        or runtime["algorithm"]
        != "sequential-physical-b1-stage160-type1-continuation"
        or requirements
        != {
            "device_count": 1,
            "device_kind": "NVIDIA GeForce RTX 3090",
            "minimum_device_memory_bytes": 18_000_000_000,
        }
        or type(identity) is not dict
        or identity.get("backend") != "gpu"
        or type(identity.get("devices")) is not list
        or len(identity["devices"]) != 1
        or identity["devices"][0].get("kind") != "NVIDIA GeForce RTX 3090"
        or identity["devices"][0].get("platform") != "gpu"
        or type(identity["devices"][0].get("bytes_limit")) is not int
        or identity["devices"][0]["bytes_limit"] < 18_000_000_000
    ):
        raise DistillEvaluationError("continuation runtime semantics differ")


def _validate_input_cache(identity: Mapping[str, Any]) -> None:
    try:
        FORK.revalidate_shared_materialization_manifest(identity)
        cache = MATERIALIZED.MaterializedEpoch.open(
            identity["path"],
            expected_contract_sha256=identity["contract_sha256"],
        )
    except (OSError, TypeError, ValueError) as error:
        raise DistillEvaluationError(str(error)) from error
    manifest = cache.manifest
    if (
        CHECKPOINT.file_sha256(cache.path / "manifest.json")
        != identity["manifest_sha256"]
        or manifest["payload_sha256"] != identity["payload_sha256"]
        or manifest["samples"] != identity["samples"]
        or manifest["contract"].get("epoch") != identity["epoch"]
        or manifest["contract"].get("plan_sha256") != identity["plan_sha256"]
        or manifest["contract"].get("source_sha256")
        != identity["materializer_source_sha256"]
        or manifest["contract"].get("shard_size") != identity["shard_size"]
    ):
        raise DistillEvaluationError("input cache identity differs after full reopen")


def _validate_base_contract(
    value: Mapping[str, Any],
    *,
    root: Path,
) -> tuple[DISTILL.DistillConfig, dict[str, Any]]:
    try:
        checked = CHECKPOINT.validate_run_contract(dict(value))
        config = DISTILL.DistillConfig.from_dict(checked["config"])
        layout = DISTILL.production_parameter_layout(CELL_REGION_K32_SPEC)
    except (TypeError, ValueError) as error:
        raise DistillEvaluationError(str(error)) from error
    distillation = checked.get("distillation")
    if type(distillation) is not dict:
        raise DistillEvaluationError("base distillation identity is missing")
    live_source = BASE_RUN.source_identity(root)
    if checked["source"] != live_source:
        raise DistillEvaluationError("base distillation live source differs")
    try:
        recomputed = DISTILL.build_run_contract(
            config=config,
            parent=distillation["immutable_v2_parent"],
            model=checked["model"],
            data=checked["data"],
            input_cache=distillation["input_cache"],
            teacher_cache=distillation["teacher_cache"],
            source=live_source,
            runtime=checked["runtime"],
            initialization_lineage=distillation["initialization"],
            parameter_layout=layout,
        )
    except (KeyError, TypeError, ValueError) as error:
        raise DistillEvaluationError(str(error)) from error
    if checked != recomputed:
        raise DistillEvaluationError("base distillation contract differs from live recomputation")
    return config, checked


def _validate_parent(
    *,
    base_contract: Mapping[str, Any],
    evidence: EvidencePaths,
    root: Path,
) -> tuple[BC.BCConfig, dict[str, Any]]:
    parent_identity = base_contract["distillation"]["immutable_v2_parent"]
    parent_contract = _strict_json_file(
        evidence.parent_contract,
        expected_sha256=evidence.parent_contract_file_sha256,
        context="immutable BC parent contract",
    )
    if parent_contract.get("contract_sha256") != parent_identity["run_contract_sha256"]:
        raise DistillEvaluationError("immutable BC parent contract lineage differs")
    try:
        state, loaded_contract, metadata = CHECKPOINT.load(
            evidence.parent_checkpoint,
            expected_sha256=parent_identity["checkpoint_sha256"],
            expected_contract_sha256=parent_identity["run_contract_sha256"],
        )
        config = EVALUATION.validate_checkpoint_contract(
            parent_contract,
            expected_config_sha256=parent_identity["config_sha256"],
            expected_source_sha256=parent_identity["source_sha256"],
            expected_active_depth=3,
            root=root,
        )
        summary = EVALUATION.validate_checkpoint_state(
            state,
            config=config,
            metadata=metadata,
            contract=parent_contract,
        )
    except (TypeError, ValueError) as error:
        raise DistillEvaluationError(str(error)) from error
    if (
        not isinstance(config, BC.BCConfig)
        or loaded_contract != parent_contract
        or summary["step"] != parent_identity["checkpoint_step"]
        or summary["parameter_count"] != parent_identity["parameter_count"]
        or PILOT.identity_sha256(parent_contract["data"])
        != parent_identity["data_sha256"]
    ):
        raise DistillEvaluationError("immutable BC parent state/lineage differs")
    del state
    return config, {
        "checkpoint_path": os.fspath(evidence.parent_checkpoint.resolve()),
        "checkpoint_sha256": parent_identity["checkpoint_sha256"],
        "contract_path": os.fspath(evidence.parent_contract.resolve()),
        "contract_file_sha256": evidence.parent_contract_file_sha256,
        "run_contract_sha256": parent_identity["run_contract_sha256"],
        "config_sha256": parent_identity["config_sha256"],
        "source_sha256": parent_identity["source_sha256"],
        "data_sha256": parent_identity["data_sha256"],
        "state": summary,
    }


def _parameter_manifest(params: Any) -> tuple[tuple[str, tuple[int, ...], int, str], ...]:
    return tuple(
        (
            name,
            tuple(int(extent) for extent in value.shape),
            int(value.size),
            str(value.dtype),
        )
        for name, value in CR.named_parameters(params)
    )


def _host_int(value: Any, context: str) -> int:
    array = np.asarray(jax.device_get(value))
    if array.shape != () or array.dtype.kind not in "iu":
        raise DistillEvaluationError(f"{context} must be an integer scalar")
    return int(array)


def validate_handoff_state(
    state: Any,
    *,
    metadata: Mapping[str, Any],
    contract: Mapping[str, Any],
    config: DISTILL.DistillConfig,
) -> dict[str, Any]:
    """Validate the inference-only full tree and exact step192 handoff metadata."""

    if not isinstance(state, DISTILL.CellRegionHandoffState):
        raise DistillEvaluationError(
            "distillation evaluation requires CellRegionHandoffState, not a compact rolling state"
        )
    step = _host_int(state.distill_step, "handoff distill_step")
    examples = _host_int(state.distill_examples_seen, "handoff examples_seen")
    if step != STAGE.FUTURE_STEP or examples != STAGE.FUTURE_EXAMPLES:
        raise DistillEvaluationError("handoff clocks differ from accepted step192")
    actual = _parameter_manifest(state.params)
    expected = _parameter_manifest(CR.abstract_parameters(CELL_REGION_K32_SPEC))
    if actual != expected or sum(row[2] for row in actual) != DISTILL.TOTAL_PARAMETER_COUNT:
        raise DistillEvaluationError("handoff full parameter tree/shape ABI differs")
    summary = {
        "step": step,
        "examples_seen": examples,
        "sampler_epoch": 0,
        "sampler_cursor": examples,
        "optimizer_step": step,
        "fresh_parameter_count": DISTILL.FRESH_PARAMETER_COUNT,
        "gradient_accumulation_steps": STAGE.ACCUMULATION_STEPS,
        "stage_parent_step": STAGE.PARENT_STEP,
        "stage_parent_examples_seen": STAGE.PARENT_EXAMPLES,
        "continuation_updates": STAGE.ADDITIONAL_UPDATES,
        "continuation_examples_seen": STAGE.ADDITIONAL_UPDATES
        * STAGE.ACCUMULATION_STEPS,
        "training_row_start": STAGE.TRAINING_ROW_START,
        "training_row_end_exclusive": STAGE.TRAINING_ROW_END_EXCLUSIVE,
    }
    layout = DISTILL.production_parameter_layout(CELL_REGION_K32_SPEC)
    expected_metadata = {
        **STAGE_RUN._metadata(summary, contract, layout, STAGE),
        "optimizer_state": "absent-reset-required",
        "supervised_child_clocks": "reset-required",
    }
    if type(metadata) is not dict or metadata != expected_metadata:
        raise DistillEvaluationError("handoff metadata/lineage differs")
    if config.active_depth != 3 or len(state.params.get("global_blocks", ())) != 11:
        raise DistillEvaluationError("handoff depth/global-block contract differs")
    return {
        **summary,
        "architecture": "cell-region-k32",
        "parameter_count": sum(row[2] for row in actual),
        "native_tensors": len(actual),
        "full_blocks": len(state.params["global_blocks"]),
        "active_depth": config.active_depth,
        "optimizer_state": "absent-reset-required",
        "supervised_child_clocks": "reset-required",
    }


def _abi_identity() -> dict[str, Any]:
    value = {
        "format": "generals-bots.lg45-public-model-abi",
        "version": 1,
        **EVALUATION.EXPECTED_ABI,
        "weight": CELL_REGION_WEIGHT_ABI_VERSION,
    }
    value["abi_sha256"] = identity_sha256(value)
    return value


def validate_handoff(
    state: Any,
    contract: Any,
    metadata: Mapping[str, Any],
    *,
    checkpoint_path: Path,
    checkpoint_sha256: str,
    expected_config_sha256: str,
    expected_source_sha256: str,
    expected_active_depth: int,
    evidence: EvidencePaths,
    root: Path,
) -> ValidatedHandoff:
    """Authenticate a step192 handoff and every immutable lineage object."""

    checkpoint_sha256 = _sha(checkpoint_sha256, "handoff checkpoint digest")
    _safe_file(checkpoint_path, "handoff checkpoint")
    if CHECKPOINT.file_sha256(checkpoint_path) != checkpoint_sha256:
        raise DistillEvaluationError("handoff checkpoint whole-file digest differs")
    expected_config_sha256 = _sha(expected_config_sha256, "handoff config digest")
    expected_source_sha256 = _sha(expected_source_sha256, "handoff source digest")
    if type(contract) is not dict or set(contract) != CHECKPOINT_FIELDS:
        raise DistillEvaluationError("handoff run-contract fields differ")
    try:
        checked = CHECKPOINT.validate_run_contract(contract)
        config = DISTILL.DistillConfig.from_dict(checked["config"])
    except (TypeError, ValueError) as error:
        raise DistillEvaluationError(str(error)) from error
    live_stage_source = STAGE_RUN.source_identity(root)
    if (
        checked["config_sha256"] != config.sha256
        or config.sha256 != expected_config_sha256
        or config.active_depth != expected_active_depth
        or checked["source"] != live_stage_source
        or live_stage_source["source_sha256"] != expected_source_sha256
    ):
        raise DistillEvaluationError("handoff config/depth/live-source identity differs")
    try:
        expected_model = PILOT.architecture_identity(
            "cell-region-k32",
            expected_semantic_sha256=checked["model"]["semantic_sha256"],
            config_path=root / "configs/lg45_cell_region/model.json",
        )
    except (KeyError, TypeError, ValueError) as error:
        raise DistillEvaluationError(str(error)) from error
    if checked["model"] != expected_model:
        raise DistillEvaluationError("handoff Cell-Region model identity differs")
    _validate_runtime(checked["runtime"])
    continuation = checked["continuation"]
    try:
        STAGE.validate_training_exposure(continuation["training_exposure"])
    except (KeyError, TypeError, ValueError) as error:
        raise DistillEvaluationError(str(error)) from error

    base_contract = _strict_json_file(
        evidence.base_contract,
        expected_sha256=evidence.base_contract_file_sha256,
        context="base distillation contract",
    )
    base_config, base_contract = _validate_base_contract(base_contract, root=root)
    if (
        base_contract["contract_sha256"]
        != continuation.get("base_distillation_contract_sha256")
        or base_config != config
        or base_contract["model"] != checked["model"]
        or base_contract["data"] != checked["data"]
        or base_contract["distillation"]["input_cache"]
        != continuation.get("input_cache")
        or base_contract["distillation"]["teacher_cache"]
        != continuation.get("teacher_cache")
    ):
        raise DistillEvaluationError("handoff/base distillation lineage differs")
    _validate_input_cache(continuation["input_cache"])
    try:
        DISTILL.revalidate_teacher_cache_identity(continuation["teacher_cache"])
    except (OSError, TypeError, ValueError) as error:
        raise DistillEvaluationError(str(error)) from error
    objective_config, parent_identity = _validate_parent(
        base_contract=base_contract,
        evidence=evidence,
        root=root,
    )

    snapshot_manifest = _strict_json_file(
        evidence.stage_parent_snapshot / "manifest.json",
        expected_sha256=evidence.stage_parent_manifest_file_sha256,
        context="step160 parent snapshot manifest",
    )
    stage_parent = continuation.get("stage_parent")
    try:
        _, stage_contract, stage_metadata, opened_snapshot = DISTILL_FORK.open_parent_snapshot(
            evidence.stage_parent_snapshot,
            expected_snapshot_sha256=stage_parent["snapshot_sha256"],
            base_config=config,
        )
    except (KeyError, OSError, TypeError, ValueError) as error:
        raise DistillEvaluationError(str(error)) from error
    if snapshot_manifest != opened_snapshot:
        raise DistillEvaluationError("step160 snapshot manifest differs after reopen")
    try:
        STAGE_RUN._validate_parent_health(
            evidence.stage_parent_health,
            expected_sha256=evidence.stage_parent_health_sha256,
            expected_contract_sha256=stage_parent["contract_sha256"],
            expected_checkpoint_sha256=stage_parent["checkpoint_sha256"],
            expected_step=STAGE.PARENT_STEP,
        )
    except (OSError, TypeError, ValueError) as error:
        raise DistillEvaluationError(str(error)) from error
    if (
        stage_parent["health_sha256"] != evidence.stage_parent_health_sha256
        or opened_snapshot.get("source") != live_stage_source
        or stage_contract.get("source") != PRIOR_RUN.source_identity(root)
        or stage_contract["contract_sha256"] != stage_parent["contract_sha256"]
        or opened_snapshot["checkpoint_sha256"] != stage_parent["checkpoint_sha256"]
        or opened_snapshot["state"] != stage_parent["state"]
        or stage_contract.get("continuation", {}).get(
            "base_distillation_contract_sha256"
        )
        != base_contract["contract_sha256"]
        or stage_contract.get("continuation", {}).get("input_cache")
        != continuation["input_cache"]
        or stage_contract.get("continuation", {}).get("teacher_cache")
        != continuation["teacher_cache"]
    ):
        raise DistillEvaluationError("step160 snapshot/source/lineage differs")
    del stage_metadata
    try:
        recomputed = STAGE.build_run_contract(
            continuation_id=continuation["continuation_id"],
            stage_parent_snapshot=opened_snapshot,
            stage_parent_health_sha256=evidence.stage_parent_health_sha256,
            base_contract=base_contract,
            input_cache=continuation["input_cache"],
            teacher_cache=continuation["teacher_cache"],
            training_exposure=continuation["training_exposure"],
            source=live_stage_source,
            runtime=checked["runtime"],
        )
    except (KeyError, TypeError, ValueError) as error:
        raise DistillEvaluationError(str(error)) from error
    if recomputed != checked:
        raise DistillEvaluationError("handoff contract differs from live recomputation")

    trajectory_value = _strict_json_file(
        evidence.trajectory_report,
        expected_sha256=evidence.trajectory_report_file_sha256,
        context="accepted trajectory report",
    )
    try:
        trajectory = TRAJECTORY.validate_report(trajectory_value)
    except (TypeError, ValueError) as error:
        raise DistillEvaluationError(str(error)) from error
    trajectory_contract = trajectory["contract"]
    future = trajectory_contract["checkpoints"]["future"]
    prior = trajectory_contract["checkpoints"]["prior"]
    gates = trajectory["metrics"]["gates"]
    if (
        trajectory_contract["source"] != TRAJECTORY_RUN.source_identity(root)
        or trajectory_contract["continuation"]["contract"] != checked
        or future["contract_sha256"] != checked["contract_sha256"]
        or future["health_sha256"] != evidence.checkpoint_health_sha256
        or prior["snapshot_sha256"] != opened_snapshot["snapshot_sha256"]
        or gates.get("accepted") is not True
        or gates.get("full_development_ready") is not True
        or any(value is not True for value in gates.get("acceptance", {}).values())
        or any(value is not True for value in gates.get("full_development", {}).values())
    ):
        raise DistillEvaluationError("trajectory acceptance/lineage differs")
    try:
        health = TRAJECTORY_RUN._validate_future_health(
            evidence.checkpoint_health,
            contract_sha256=checked["contract_sha256"],
            checkpoint_sha256=future["checkpoint_sha256"],
            C=STAGE,
        )
        health_payload, health_records = STAGE_RUN._strict_health(
            evidence.checkpoint_health
        )
    except (OSError, TypeError, ValueError) as error:
        raise DistillEvaluationError(str(error)) from error
    complete = health_records[-1]
    if (
        hashlib.sha256(health_payload).hexdigest()
        != evidence.checkpoint_health_sha256
        or health["future_health_sha256"] != evidence.checkpoint_health_sha256
        or health["health_event_sha256"]
        != trajectory_contract["continuation"]["health_event_sha256"]
        or complete.get("handoff_sha256") != checkpoint_sha256
        or type(complete.get("handoff_checkpoint")) is not str
        or (root / complete["handoff_checkpoint"]).resolve()
        != checkpoint_path.resolve()
    ):
        raise DistillEvaluationError("step192 health/handoff evidence differs")

    state_summary = validate_handoff_state(
        state,
        metadata=metadata,
        contract=checked,
        config=config,
    )
    evidence_identity = {
        "format": "generals-bots.lg45-cell-region-distill-evaluation-evidence",
        "version": 1,
        "base_distillation": {
            "path": os.fspath(evidence.base_contract.resolve()),
            "file_sha256": evidence.base_contract_file_sha256,
            "contract_sha256": base_contract["contract_sha256"],
        },
        "immutable_bc_parent": parent_identity,
        "stage_parent": {
            "snapshot_path": os.fspath(evidence.stage_parent_snapshot.resolve()),
            "snapshot_manifest_file_sha256": evidence.stage_parent_manifest_file_sha256,
            "snapshot_sha256": opened_snapshot["snapshot_sha256"],
            "checkpoint_sha256": opened_snapshot["checkpoint_sha256"],
            "contract_sha256": opened_snapshot["run_contract_sha256"],
            "health_path": os.fspath(evidence.stage_parent_health.resolve()),
            "health_sha256": evidence.stage_parent_health_sha256,
        },
        "step192": {
            "checkpoint_health_path": os.fspath(evidence.checkpoint_health.resolve()),
            "checkpoint_health_sha256": evidence.checkpoint_health_sha256,
            "rolling_checkpoint_sha256": future["checkpoint_sha256"],
            "handoff_checkpoint_sha256": checkpoint_sha256,
        },
        "input_cache": continuation["input_cache"],
        "teacher_cache": continuation["teacher_cache"],
        "trajectory": {
            "path": os.fspath(evidence.trajectory_report.resolve()),
            "file_sha256": evidence.trajectory_report_file_sha256,
            "report_sha256": trajectory["report_sha256"],
            "contract_sha256": trajectory_contract["contract_sha256"],
            "selector_sha256": trajectory_contract["selector"]["selector_sha256"],
            "loss_tensor_sha256": trajectory["loss_tensor_sha256"],
            "gates": gates,
        },
    }
    evidence_identity["evidence_sha256"] = identity_sha256(evidence_identity)
    provenance = {
        "format": "generals-bots.lg45-checkpoint-training-provenance",
        "version": 1,
        "training_kind": "cell-region-distillation-handoff",
        "is_fork": False,
        "is_pilot": False,
        "architecture": "cell-region-k32",
        "architecture_semantic_sha256": checked["model"]["semantic_sha256"],
        "architecture_config_sha256": checked["model"]["config_sha256"],
        "parameter_count": checked["model"]["parameter_count"],
        "mac_count": checked["model"]["mac_count"],
        "distillation_config": config.to_dict(),
        "continuation": continuation,
        "evidence": evidence_identity,
    }
    provenance["provenance_sha256"] = identity_sha256(provenance)
    return ValidatedHandoff(
        distill_config=config,
        objective_config=objective_config,
        state_summary=state_summary,
        training_provenance=provenance,
        evidence_identity=evidence_identity,
        model_identity={"name": "lg-45", **checked["model"]},
        abi_identity=_abi_identity(),
    )


def revalidate_evidence(
    *,
    contract: Mapping[str, Any],
    checkpoint_path: Path,
    checkpoint_sha256: str,
    evidence: EvidencePaths,
    root: Path,
) -> None:
    """Commit-boundary byte/source/cache check without allocating another model."""

    if CHECKPOINT.file_sha256(checkpoint_path) != checkpoint_sha256:
        raise DistillEvaluationError("handoff checkpoint changed during evaluation")
    for path, digest, context in (
        (evidence.base_contract, evidence.base_contract_file_sha256, "base contract"),
        (evidence.parent_contract, evidence.parent_contract_file_sha256, "parent contract"),
        (
            evidence.stage_parent_snapshot / "manifest.json",
            evidence.stage_parent_manifest_file_sha256,
            "stage snapshot manifest",
        ),
        (evidence.stage_parent_health, evidence.stage_parent_health_sha256, "stage health"),
        (evidence.checkpoint_health, evidence.checkpoint_health_sha256, "checkpoint health"),
        (
            evidence.trajectory_report,
            evidence.trajectory_report_file_sha256,
            "trajectory report",
        ),
    ):
        _safe_file(path, context)
        if CHECKPOINT.file_sha256(path) != digest:
            raise DistillEvaluationError(f"{context} changed during evaluation")
    base_contract = _strict_json_file(
        evidence.base_contract,
        expected_sha256=evidence.base_contract_file_sha256,
        context="base distillation contract",
    )
    if base_contract["contract_sha256"] != contract["continuation"][
        "base_distillation_contract_sha256"
    ]:
        raise DistillEvaluationError("base contract lineage changed")
    config, checked_base = _validate_base_contract(base_contract, root=root)
    parent = checked_base["distillation"]["immutable_v2_parent"]
    _safe_file(evidence.parent_checkpoint, "immutable BC parent checkpoint")
    if CHECKPOINT.file_sha256(evidence.parent_checkpoint) != parent["checkpoint_sha256"]:
        raise DistillEvaluationError("immutable BC parent checkpoint changed")
    snapshot = contract["continuation"]["stage_parent"]
    try:
        reopened = DISTILL_FORK.open_parent_snapshot(
            evidence.stage_parent_snapshot,
            expected_snapshot_sha256=snapshot["snapshot_sha256"],
            base_config=config,
        )
    except (OSError, TypeError, ValueError) as error:
        raise DistillEvaluationError(str(error)) from error
    if reopened[3]["run_contract_sha256"] != snapshot["contract_sha256"]:
        raise DistillEvaluationError("stage parent snapshot changed")
    if STAGE_RUN.source_identity(root) != contract["source"]:
        raise DistillEvaluationError("stage source changed during evaluation")
    _validate_input_cache(contract["continuation"]["input_cache"])
    try:
        DISTILL.revalidate_teacher_cache_identity(
            contract["continuation"]["teacher_cache"]
        )
    except (OSError, TypeError, ValueError) as error:
        raise DistillEvaluationError(str(error)) from error
    trajectory = TRAJECTORY.validate_report(
        _strict_json_file(
            evidence.trajectory_report,
            expected_sha256=evidence.trajectory_report_file_sha256,
            context="accepted trajectory report",
        )
    )
    if (
        trajectory["contract"]["source"] != TRAJECTORY_RUN.source_identity(root)
        or trajectory["contract"]["continuation"]["contract"] != contract
        or trajectory["metrics"]["gates"].get("full_development_ready") is not True
    ):
        raise DistillEvaluationError("trajectory evidence changed during evaluation")


__all__ = [
    "DistillEvaluationError",
    "EvidencePaths",
    "SOURCE_FILES",
    "SOURCE_FORMAT",
    "SOURCE_VERSION",
    "ValidatedHandoff",
    "canonical_json",
    "identity_sha256",
    "revalidate_evidence",
    "source_identity",
    "validate_handoff",
    "validate_handoff_state",
]
