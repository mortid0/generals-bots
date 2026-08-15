"""Authenticated fixed-row teacher-KL probe for Cell-Region distillation."""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any, Callable, Mapping

import jax
import jax.numpy as jnp
import numpy as np

from training.lg45 import cell_region_distill as DISTILL
from training.lg45 import corpus_format as CORPUS


PROBE_SOURCE_FORMAT = "generals-bots.lg45-cell-region-distill-probe-source"
PROBE_SOURCE_VERSION = 1
PROBE_CONTRACT_FORMAT = "generals-bots.lg45-cell-region-distill-probe-contract"
PROBE_CONTRACT_VERSION = 1
PROBE_REPORT_FORMAT = "generals-bots.lg45-cell-region-distill-probe-report"
PROBE_REPORT_VERSION = 1
PROBE_SOURCE_FILES = (
    "training/lg45/cell_region_distill_probe.py",
    "scripts/lg45_cell_region_distill_probe.py",
)
LOSS_FIELDS = DISTILL.DistillLoss._fields
MEAN_LOSS_FIELDS = LOSS_FIELDS[:5]


class DistillProbeError(ValueError):
    """Raised when probe identity, selection, or metrics fail closed."""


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


def _require_sha256(value: Any, context: str) -> str:
    if (
        type(value) is not str
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise DistillProbeError(f"{context} must be lowercase SHA-256")
    return value


def _clean_mapping(value: Mapping[str, Any], context: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{context} must be a mapping")
    try:
        clean = json.loads(canonical_json(dict(value)))
    except (TypeError, ValueError) as error:
        raise DistillProbeError(f"{context} is not strict JSON") from error
    if type(clean) is not dict:
        raise DistillProbeError(f"{context} must be a JSON object")
    return clean


def source_identity(
    root: str | os.PathLike[str], training_source: Mapping[str, Any]
) -> dict[str, Any]:
    """Bind the isolated probe implementation to the frozen training ledger."""

    base = Path(root)
    training = _clean_mapping(training_source, "training source")
    _require_sha256(training.get("source_sha256"), "training source digest")
    files: dict[str, str] = {}
    for relative in PROBE_SOURCE_FILES:
        path = base / relative
        if path.is_symlink() or not path.is_file():
            raise DistillProbeError(f"probe source dependency is unsafe: {relative}")
        files[relative] = CORPUS.file_sha256(path)
    value = {
        "format": PROBE_SOURCE_FORMAT,
        "version": PROBE_SOURCE_VERSION,
        "algorithm": "sha256",
        "training_source": training,
        "files": files,
    }
    value["source_sha256"] = identity_sha256(value)
    return value


def fixed_row_selector(
    *,
    start: int,
    count: int,
    plan_samples: int,
    trained_prefix: int,
) -> dict[str, Any]:
    """Describe a deterministic cache slice disjoint from the consumed prefix."""

    values = (start, count, plan_samples, trained_prefix)
    if any(type(value) is not int for value in values):
        raise TypeError("probe row selector values must be Python integers")
    if start < 0 or count <= 0 or plan_samples <= 0 or trained_prefix < 0:
        raise DistillProbeError("probe row selector values are out of range")
    end = start + count
    if end > plan_samples:
        raise DistillProbeError("probe row selector exceeds the sealed plan")
    if trained_prefix > start:
        raise DistillProbeError("probe rows overlap the consumed training prefix")
    value = {
        "format": f"{PROBE_CONTRACT_FORMAT}-row-selector",
        "version": 1,
        "selection": "contiguous-materialized-cache-rows",
        "interpretation": "fixed-unconsumed-cache-tail-not-competition-split",
        "start": start,
        "count": count,
        "end_exclusive": end,
        "plan_samples": plan_samples,
        "trained_prefix_at_probe": trained_prefix,
    }
    value["selector_sha256"] = identity_sha256(value)
    return value


def build_probe_contract(
    *,
    distill_contract: Mapping[str, Any],
    checkpoint_sha256: str,
    checkpoint_step: int,
    checkpoint_examples_seen: int,
    input_cache: Mapping[str, Any],
    teacher_cache: Mapping[str, Any],
    selector: Mapping[str, Any],
    source: Mapping[str, Any],
    runtime: Mapping[str, Any],
) -> dict[str, Any]:
    """Build a complete immutable identity for one probe execution."""

    distill = _clean_mapping(distill_contract, "distillation contract")
    input_identity = _clean_mapping(input_cache, "input cache")
    teacher_identity = _clean_mapping(teacher_cache, "teacher cache")
    rows = _clean_mapping(selector, "row selector")
    source_identity_value = _clean_mapping(source, "probe source")
    runtime_identity = _clean_mapping(runtime, "runtime")
    _require_sha256(distill.get("contract_sha256"), "distillation contract digest")
    _require_sha256(checkpoint_sha256, "checkpoint digest")
    _require_sha256(input_identity.get("payload_sha256"), "input cache payload")
    _require_sha256(teacher_identity.get("payload_sha256"), "teacher cache payload")
    _require_sha256(rows.get("selector_sha256"), "row selector digest")
    _require_sha256(source_identity_value.get("source_sha256"), "probe source digest")
    if identity_sha256({k: v for k, v in rows.items() if k != "selector_sha256"}) != rows["selector_sha256"]:
        raise DistillProbeError("row selector digest mismatch")
    if type(checkpoint_step) is not int or checkpoint_step < 0:
        raise DistillProbeError("checkpoint step is invalid")
    if type(checkpoint_examples_seen) is not int or checkpoint_examples_seen < 0:
        raise DistillProbeError("checkpoint example count is invalid")
    if rows["trained_prefix_at_probe"] != checkpoint_examples_seen:
        raise DistillProbeError("selector training prefix differs from checkpoint")
    if teacher_identity.get("input_cache_payload_sha256") != input_identity["payload_sha256"]:
        raise DistillProbeError("teacher and input cache identities differ")
    value = {
        "format": PROBE_CONTRACT_FORMAT,
        "version": PROBE_CONTRACT_VERSION,
        "distillation": {
            "run_contract_sha256": distill["contract_sha256"],
            "config_sha256": distill.get("config_sha256"),
            "checkpoint_sha256": checkpoint_sha256,
            "checkpoint_step": checkpoint_step,
            "checkpoint_examples_seen": checkpoint_examples_seen,
            "initialization_seed": distill["config"]["initialization_seed"],
            "comparison": "deterministic-initialization-versus-checkpoint",
        },
        "input_cache": input_identity,
        "teacher_cache": teacher_identity,
        "selector": rows,
        "source": source_identity_value,
        "runtime": runtime_identity,
    }
    value["contract_sha256"] = identity_sha256(value)
    return value


def validate_probe_contract(value: Mapping[str, Any]) -> dict[str, Any]:
    clean = _clean_mapping(value, "probe contract")
    expected = {
        "format",
        "version",
        "distillation",
        "input_cache",
        "teacher_cache",
        "selector",
        "source",
        "runtime",
        "contract_sha256",
    }
    if set(clean) != expected:
        raise DistillProbeError("probe contract fields mismatch")
    digest = clean.pop("contract_sha256")
    if (
        clean.get("format") != PROBE_CONTRACT_FORMAT
        or clean.get("version") != PROBE_CONTRACT_VERSION
        or digest != identity_sha256(clean)
    ):
        raise DistillProbeError("probe contract format/version/digest mismatch")
    distill = clean["distillation"]
    if type(distill) is not dict or set(distill) != {
        "run_contract_sha256",
        "config_sha256",
        "checkpoint_sha256",
        "checkpoint_step",
        "checkpoint_examples_seen",
        "initialization_seed",
        "comparison",
    }:
        raise DistillProbeError("probe distillation identity fields mismatch")
    for name in ("run_contract_sha256", "config_sha256", "checkpoint_sha256"):
        _require_sha256(distill.get(name), f"probe distillation {name}")
    for name in ("checkpoint_step", "checkpoint_examples_seen", "initialization_seed"):
        if type(distill.get(name)) is not int or distill[name] < 0:
            raise DistillProbeError(f"probe distillation {name} is invalid")
    if distill["comparison"] != "deterministic-initialization-versus-checkpoint":
        raise DistillProbeError("probe comparison semantics differ")
    rows = clean["selector"]
    if type(rows) is not dict:
        raise DistillProbeError("probe row selector is invalid")
    rebuilt_rows = fixed_row_selector(
        start=rows.get("start"),
        count=rows.get("count"),
        plan_samples=rows.get("plan_samples"),
        trained_prefix=rows.get("trained_prefix_at_probe"),
    )
    if rows != rebuilt_rows:
        raise DistillProbeError("probe row selector semantics differ")
    if rows["trained_prefix_at_probe"] != distill["checkpoint_examples_seen"]:
        raise DistillProbeError("probe row selector/checkpoint clocks differ")
    input_identity = clean["input_cache"]
    teacher_identity = clean["teacher_cache"]
    source = clean["source"]
    runtime = clean["runtime"]
    if not all(type(item) is dict for item in (input_identity, teacher_identity, source, runtime)):
        raise DistillProbeError("probe nested identities must be objects")
    _require_sha256(input_identity.get("payload_sha256"), "probe input cache payload")
    _require_sha256(teacher_identity.get("payload_sha256"), "probe teacher cache payload")
    _require_sha256(source.get("source_sha256"), "probe source digest")
    if (
        teacher_identity.get("input_cache_payload_sha256")
        != input_identity["payload_sha256"]
        or input_identity.get("samples") != rows["plan_samples"]
        or teacher_identity.get("samples") != rows["plan_samples"]
        or runtime.get("algorithm") != "jax-lax-scan-sequential-physical-b1"
    ):
        raise DistillProbeError("probe cache/runtime semantics differ")
    clean["contract_sha256"] = digest
    return clean


def validate_probe_batch(inputs: Any, teacher_batch: DISTILL.TeacherBatch, count: int) -> None:
    if type(count) is not int or count <= 0:
        raise DistillProbeError("probe batch count must be positive")
    leaves = jax.tree.leaves(inputs)
    if not leaves or any(value.shape[0] != count for value in leaves):
        raise DistillProbeError("probe input leading dimensions differ")
    if not isinstance(teacher_batch, DISTILL.TeacherBatch):
        raise TypeError("probe teacher batch must be TeacherBatch")
    if any(value.shape[0] != count for value in teacher_batch):
        raise DistillProbeError("probe teacher leading dimensions differ")


def make_sequential_probe(
    student_forward: Callable[[Any, Any, Any], Any],
    config: DISTILL.DistillConfig,
    *,
    loss_function: Callable[..., DISTILL.DistillLoss] = DISTILL.distill_loss_from_outputs,
) -> Callable[[Any, Any, Any, DISTILL.TeacherBatch], jnp.ndarray]:
    """Return a scan whose actor forward always receives exactly one row."""

    if not callable(student_forward) or not callable(loss_function):
        raise TypeError("probe forward and loss function must be callable")
    if not isinstance(config, DISTILL.DistillConfig):
        raise TypeError("probe config must be DistillConfig")

    def evaluate(copied, fresh, inputs, teacher_batch):
        def one(unused, pair):
            del unused
            one_input, one_teacher = pair
            outputs = student_forward(copied, fresh, one_input)
            loss = loss_function(outputs, one_teacher, one_input, config)
            return None, jnp.stack(tuple(loss), axis=0).astype(jnp.float32)

        _, rows = jax.lax.scan(one, None, (inputs, teacher_batch))
        return rows

    return evaluate


def summarize_loss_matrix(losses: np.ndarray) -> dict[str, Any]:
    matrix = np.asarray(losses, dtype=np.float32, order="C")
    if matrix.ndim != 2 or matrix.shape[1] != len(LOSS_FIELDS) or matrix.shape[0] <= 0:
        raise DistillProbeError("probe loss matrix shape differs")
    if not np.all(np.isfinite(matrix)):
        raise DistillProbeError("probe loss matrix is non-finite")
    if np.any(matrix[:, :5] < np.float32(-1.0e-4)) or np.any(matrix[:, 5:] < 0):
        raise DistillProbeError("probe loss matrix violates KL/discrepancy bounds")
    means = {
        name: float(np.mean(matrix[:, index], dtype=np.float64))
        for index, name in enumerate(MEAN_LOSS_FIELDS)
    }
    total = matrix[:, 0].astype(np.float64)
    return {
        "rows": int(matrix.shape[0]),
        "loss_matrix_sha256": hashlib.sha256(matrix.astype("<f4", copy=False).tobytes(order="C")).hexdigest(),
        "mean": means,
        "total_distribution": {
            "minimum": float(np.min(total)),
            "median": float(np.quantile(total, 0.5)),
            "p90": float(np.quantile(total, 0.9)),
            "p99": float(np.quantile(total, 0.99)),
            "maximum": float(np.max(total)),
            "standard_deviation": float(np.std(total)),
        },
        "maximum_log_probability_disagreement": {
            "policy": float(np.max(matrix[:, 5])),
            "value": float(np.max(matrix[:, 6])),
        },
    }


def bind_probe_report(
    *,
    contract: Mapping[str, Any],
    initialization_losses: np.ndarray,
    checkpoint_losses: np.ndarray,
    elapsed_seconds: float,
) -> dict[str, Any]:
    probe_contract = validate_probe_contract(contract)
    if not math.isfinite(elapsed_seconds) or elapsed_seconds < 0:
        raise DistillProbeError("probe elapsed time is invalid")
    initial = summarize_loss_matrix(initialization_losses)
    checkpoint = summarize_loss_matrix(checkpoint_losses)
    expected_rows = probe_contract["selector"]["count"]
    if initial["rows"] != expected_rows or checkpoint["rows"] != expected_rows:
        raise DistillProbeError("probe metric row counts differ from selector")
    delta = {
        name: checkpoint["mean"][name] - initial["mean"][name]
        for name in MEAN_LOSS_FIELDS
    }
    value = {
        "format": PROBE_REPORT_FORMAT,
        "version": PROBE_REPORT_VERSION,
        "contract": probe_contract,
        "metrics": {
            "initialization": initial,
            "checkpoint": checkpoint,
            "checkpoint_minus_initialization_mean": delta,
            "total_kl_improved": delta["total"] < 0.0,
        },
        "runtime": {"elapsed_seconds": float(elapsed_seconds)},
    }
    value["report_sha256"] = identity_sha256(value)
    return value


def _validate_summary(value: Any, expected_rows: int, context: str) -> None:
    if type(value) is not dict or set(value) != {
        "rows",
        "loss_matrix_sha256",
        "mean",
        "total_distribution",
        "maximum_log_probability_disagreement",
    }:
        raise DistillProbeError(f"{context} summary fields mismatch")
    if value["rows"] != expected_rows:
        raise DistillProbeError(f"{context} row count mismatch")
    _require_sha256(value["loss_matrix_sha256"], f"{context} loss matrix")
    mean = value["mean"]
    distribution = value["total_distribution"]
    disagreement = value["maximum_log_probability_disagreement"]
    if type(mean) is not dict or set(mean) != set(MEAN_LOSS_FIELDS):
        raise DistillProbeError(f"{context} mean loss fields mismatch")
    if type(distribution) is not dict or set(distribution) != {
        "minimum",
        "median",
        "p90",
        "p99",
        "maximum",
        "standard_deviation",
    }:
        raise DistillProbeError(f"{context} distribution fields mismatch")
    if type(disagreement) is not dict or set(disagreement) != {"policy", "value"}:
        raise DistillProbeError(f"{context} disagreement fields mismatch")
    scalars = (*mean.values(), *distribution.values(), *disagreement.values())
    if any(type(item) not in (int, float) or not math.isfinite(item) for item in scalars):
        raise DistillProbeError(f"{context} summary is non-finite")
    if any(mean[name] < -1.0e-4 for name in MEAN_LOSS_FIELDS):
        raise DistillProbeError(f"{context} mean KL is out of range")
    if (
        distribution["minimum"] > distribution["median"]
        or distribution["median"] > distribution["p90"]
        or distribution["p90"] > distribution["p99"]
        or distribution["p99"] > distribution["maximum"]
        or distribution["standard_deviation"] < 0
        or min(disagreement.values()) < 0
    ):
        raise DistillProbeError(f"{context} summary ordering is invalid")


def validate_probe_report(value: Mapping[str, Any]) -> dict[str, Any]:
    clean = _clean_mapping(value, "probe report")
    if set(clean) != {"format", "version", "contract", "metrics", "runtime", "report_sha256"}:
        raise DistillProbeError("probe report fields mismatch")
    digest = clean.pop("report_sha256")
    if (
        clean.get("format") != PROBE_REPORT_FORMAT
        or clean.get("version") != PROBE_REPORT_VERSION
        or digest != identity_sha256(clean)
    ):
        raise DistillProbeError("probe report format/version/digest mismatch")
    clean["contract"] = validate_probe_contract(clean["contract"])
    expected_rows = clean["contract"]["selector"]["count"]
    metrics = clean["metrics"]
    if type(metrics) is not dict or set(metrics) != {
        "initialization",
        "checkpoint",
        "checkpoint_minus_initialization_mean",
        "total_kl_improved",
    }:
        raise DistillProbeError("probe report metric fields mismatch")
    _validate_summary(metrics["initialization"], expected_rows, "initialization")
    _validate_summary(metrics["checkpoint"], expected_rows, "checkpoint")
    delta = metrics["checkpoint_minus_initialization_mean"]
    if type(delta) is not dict or set(delta) != set(MEAN_LOSS_FIELDS):
        raise DistillProbeError("probe report delta fields mismatch")
    expected_delta = {
        name: metrics["checkpoint"]["mean"][name]
        - metrics["initialization"]["mean"][name]
        for name in MEAN_LOSS_FIELDS
    }
    if delta != expected_delta or metrics["total_kl_improved"] is not (
        delta["total"] < 0.0
    ):
        raise DistillProbeError("probe report deltas differ")
    runtime = clean["runtime"]
    if (
        type(runtime) is not dict
        or set(runtime) != {"elapsed_seconds"}
        or type(runtime["elapsed_seconds"]) not in (int, float)
        or not math.isfinite(runtime["elapsed_seconds"])
        or runtime["elapsed_seconds"] < 0
    ):
        raise DistillProbeError("probe report runtime differs")
    clean["report_sha256"] = digest
    return clean


def write_probe_report(path: str | os.PathLike[str], report: Mapping[str, Any]) -> str:
    clean = validate_probe_report(report)
    destination = Path(path)
    if destination.is_symlink() or os.path.lexists(os.fspath(destination)):
        raise FileExistsError("probe report destination is not fresh")
    if destination.parent.is_symlink() or not destination.parent.is_dir():
        raise DistillProbeError("probe report parent is missing or unsafe")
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
    "DistillProbeError",
    "LOSS_FIELDS",
    "MEAN_LOSS_FIELDS",
    "PROBE_CONTRACT_FORMAT",
    "PROBE_REPORT_FORMAT",
    "bind_probe_report",
    "build_probe_contract",
    "fixed_row_selector",
    "identity_sha256",
    "make_sequential_probe",
    "source_identity",
    "summarize_loss_matrix",
    "validate_probe_batch",
    "validate_probe_contract",
    "validate_probe_report",
    "write_probe_report",
]
