"""Single-process paired fixed-tail probe for matched distillation forks."""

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
from training.lg45 import cell_region_distill_fork as FORK
from training.lg45 import cell_region_distill_probe as PROBE
from training.lg45 import corpus_format as CORPUS


PAIRED_PROBE_FORMAT = "generals-bots.lg45-cell-region-distill-paired-probe"
PAIRED_PROBE_VERSION = 1
PAIRED_REPORT_FORMAT = f"{PAIRED_PROBE_FORMAT}-report"
PAIRED_REPORT_VERSION = 1
LOSS_FIELDS = DISTILL.DistillLoss._fields


class PairedProbeError(ValueError):
    """A paired fixed-tail contract or report invariant failed."""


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
        raise PairedProbeError(f"{context} is not strict JSON") from error
    if type(result) is not dict:
        raise PairedProbeError(f"{context} must be an object")
    return result


def _sha(value: Any, context: str) -> str:
    if (
        type(value) is not str
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise PairedProbeError(f"{context} must be a lowercase SHA-256")
    return value


def make_paired_sequential_probe(
    student_forward: Callable[[Any, Any, Any], Any],
    config: DISTILL.DistillConfig,
) -> Callable[[Any, Any, Any, Any, DISTILL.TeacherBatch], jnp.ndarray]:
    """Evaluate control then treatment for each physical-b1 cache row."""

    if not callable(student_forward):
        raise TypeError("student forward must be callable")
    if not isinstance(config, DISTILL.DistillConfig):
        raise TypeError("config must be DistillConfig")

    def evaluate(copied, control_fresh, treatment_fresh, inputs, teachers):
        def one(unused, pair):
            del unused
            one_input, one_teacher = pair

            def loss(fresh):
                outputs = student_forward(copied, fresh, one_input)
                value = DISTILL.distill_loss_from_outputs(
                    outputs, one_teacher, one_input, config
                )
                return jnp.stack(tuple(value), axis=0).astype(jnp.float32)

            return None, jnp.stack(
                (loss(control_fresh), loss(treatment_fresh)), axis=0
            )

        _, rows = jax.lax.scan(one, None, (inputs, teachers))
        return rows

    return evaluate


def build_contract(
    *,
    pair: Mapping[str, Any],
    control_contract: Mapping[str, Any],
    treatment_contract: Mapping[str, Any],
    control_checkpoint_sha256: str,
    treatment_checkpoint_sha256: str,
    checkpoint_step: int,
    checkpoint_examples_seen: int,
    selector: Mapping[str, Any],
    source: Mapping[str, Any],
    runtime: Mapping[str, Any],
) -> dict[str, Any]:
    pair_value = _clean(pair, "pair")
    control = _clean(control_contract, "control contract")
    treatment = _clean(treatment_contract, "treatment contract")
    rows = _clean(selector, "selector")
    source_value = _clean(source, "source")
    runtime_value = _clean(runtime, "runtime")
    if pair_value.get("pair_sha256") != identity_sha256(
        {key: value for key, value in pair_value.items() if key != "pair_sha256"}
    ):
        raise PairedProbeError("pair digest differs")
    if (
        control.get("fork", {}).get("pair") != pair_value
        or treatment.get("fork", {}).get("pair") != pair_value
        or control.get("fork", {}).get("arm") != "type1"
        or treatment.get("fork", {}).get("arm") != "type2"
    ):
        raise PairedProbeError("matched arm contracts differ")
    if type(checkpoint_step) is not int or checkpoint_step < 0:
        raise PairedProbeError("checkpoint step is invalid")
    if type(checkpoint_examples_seen) is not int or checkpoint_examples_seen < 0:
        raise PairedProbeError("checkpoint examples are invalid")
    for value, context in (
        (control_checkpoint_sha256, "control checkpoint"),
        (treatment_checkpoint_sha256, "treatment checkpoint"),
        (source_value.get("source_sha256"), "paired probe source"),
    ):
        _sha(value, context)
    if rows != PROBE.fixed_row_selector(
        start=rows.get("start"),
        count=rows.get("count"),
        plan_samples=rows.get("plan_samples"),
        trained_prefix=rows.get("trained_prefix_at_probe"),
    ):
        raise PairedProbeError("fixed selector semantics differ")
    if rows["trained_prefix_at_probe"] != checkpoint_examples_seen:
        raise PairedProbeError("selector and checkpoint examples differ")
    value = {
        "format": PAIRED_PROBE_FORMAT,
        "version": PAIRED_PROBE_VERSION,
        "pair": pair_value,
        "arms": {
            "control": {
                "name": "type1",
                "contract_sha256": control["contract_sha256"],
                "checkpoint_sha256": control_checkpoint_sha256,
            },
            "treatment": {
                "name": "type2",
                "contract_sha256": treatment["contract_sha256"],
                "checkpoint_sha256": treatment_checkpoint_sha256,
            },
        },
        "checkpoint_step": checkpoint_step,
        "checkpoint_examples_seen": checkpoint_examples_seen,
        "selector": rows,
        "preregistered_early_pass_rows": list(
            FORK.PREREGISTERED_EARLY_PASS_ROWS
        ),
        "source": source_value,
        "runtime": runtime_value,
    }
    value["contract_sha256"] = identity_sha256(value)
    return value


def validate_contract(value: Mapping[str, Any]) -> dict[str, Any]:
    clean = _clean(value, "paired probe contract")
    expected = {
        "format",
        "version",
        "pair",
        "arms",
        "checkpoint_step",
        "checkpoint_examples_seen",
        "selector",
        "preregistered_early_pass_rows",
        "source",
        "runtime",
        "contract_sha256",
    }
    if set(clean) != expected:
        raise PairedProbeError("paired probe contract fields differ")
    digest = clean.pop("contract_sha256")
    if (
        clean.get("format") != PAIRED_PROBE_FORMAT
        or clean.get("version") != PAIRED_PROBE_VERSION
        or digest != identity_sha256(clean)
    ):
        raise PairedProbeError("paired probe contract digest differs")
    selector = clean["selector"]
    if selector != PROBE.fixed_row_selector(
        start=selector.get("start"),
        count=selector.get("count"),
        plan_samples=selector.get("plan_samples"),
        trained_prefix=selector.get("trained_prefix_at_probe"),
    ):
        raise PairedProbeError("paired probe selector differs")
    if (
        selector["trained_prefix_at_probe"]
        != clean["checkpoint_examples_seen"]
        or clean["preregistered_early_pass_rows"]
        != list(FORK.PREREGISTERED_EARLY_PASS_ROWS)
        or not all(
            selector["start"] <= row < selector["end_exclusive"]
            for row in clean["preregistered_early_pass_rows"]
        )
    ):
        raise PairedProbeError("paired probe registered rows differ")
    pair = clean["pair"]
    if pair.get("pair_sha256") != identity_sha256(
        {key: item for key, item in pair.items() if key != "pair_sha256"}
    ):
        raise PairedProbeError("paired probe pair digest differs")
    arms = clean["arms"]
    if type(arms) is not dict or set(arms) != {"control", "treatment"}:
        raise PairedProbeError("paired probe arms differ")
    for key, name in (("control", "type1"), ("treatment", "type2")):
        arm = arms[key]
        if type(arm) is not dict or set(arm) != {
            "name",
            "contract_sha256",
            "checkpoint_sha256",
        }:
            raise PairedProbeError("paired probe arm identity fields differ")
        if arm["name"] != name:
            raise PairedProbeError("paired probe arm names differ")
        _sha(arm["contract_sha256"], f"{name} contract")
        _sha(arm["checkpoint_sha256"], f"{name} checkpoint")
    if clean.get("runtime", {}).get("algorithm") != (
        "single-process-control-then-treatment-sequential-physical-b1"
    ):
        raise PairedProbeError("paired probe runtime algorithm differs")
    clean["contract_sha256"] = digest
    return clean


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
        raise PairedProbeError("paired loss matrix shape differs")
    metadata = tuple(
        np.asarray(value)
        for value in (phases, is_build, record_indices, ticks, early_pass_eligible)
    )
    if any(value.shape != (count,) for value in metadata):
        raise PairedProbeError("paired row metadata shape differs")
    if not np.all(np.isfinite(matrix)):
        raise PairedProbeError("paired loss matrix is non-finite")
    start = contract_value["selector"]["start"]
    rows = []
    for index in range(count):
        control = {
            name: float(matrix[index, 0, column])
            for column, name in enumerate(LOSS_FIELDS)
        }
        treatment = {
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
                "control": control,
                "treatment": treatment,
                "treatment_minus_control": {
                    name: treatment[name] - control[name] for name in LOSS_FIELDS
                },
            }
        )
    control_summary = PROBE.summarize_loss_matrix(matrix[:, 0, :])
    treatment_summary = PROBE.summarize_loss_matrix(matrix[:, 1, :])
    registered = set(contract_value["preregistered_early_pass_rows"])
    preregistered = [row for row in rows if row["cache_row"] in registered]
    if len(preregistered) != len(registered):
        raise PairedProbeError("preregistered rows are missing")
    if not math.isfinite(elapsed_seconds) or elapsed_seconds < 0:
        raise PairedProbeError("paired probe elapsed time differs")
    value = {
        "format": PAIRED_REPORT_FORMAT,
        "version": PAIRED_REPORT_VERSION,
        "contract": contract_value,
        "metrics": {
            "control": control_summary,
            "treatment": treatment_summary,
            "treatment_minus_control_mean": {
                name: treatment_summary["mean"][name]
                - control_summary["mean"][name]
                for name in PROBE.MEAN_LOSS_FIELDS
            },
            "early_pass_eligible_rows": int(np.sum(early_pass_eligible)),
            "preregistered_early_pass": preregistered,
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
    clean = _clean(value, "paired probe report")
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
        raise PairedProbeError("paired report fields differ")
    digest = clean.pop("report_sha256")
    if (
        clean.get("format") != PAIRED_REPORT_FORMAT
        or clean.get("version") != PAIRED_REPORT_VERSION
        or digest != identity_sha256(clean)
    ):
        raise PairedProbeError("paired report digest differs")
    contract = validate_contract(clean["contract"])
    clean["contract"] = contract
    if clean["loss_fields"] != list(LOSS_FIELDS):
        raise PairedProbeError("paired report loss fields differ")
    rows = clean["rows"]
    count = contract["selector"]["count"]
    start = contract["selector"]["start"]
    if type(rows) is not list or len(rows) != count:
        raise PairedProbeError("paired report row count differs")
    matrix = np.empty((count, 2, len(LOSS_FIELDS)), np.float32)
    expected_row_fields = {
        "cache_row",
        "record_index",
        "tick",
        "phase",
        "is_build",
        "early_pass_eligible",
        "control",
        "treatment",
        "treatment_minus_control",
    }
    for index, row in enumerate(rows):
        if type(row) is not dict or set(row) != expected_row_fields:
            raise PairedProbeError("paired report row fields differ")
        if row["cache_row"] != start + index:
            raise PairedProbeError("paired report row order differs")
        for arm_index, arm in enumerate(("control", "treatment")):
            values = row[arm]
            if type(values) is not dict or set(values) != set(LOSS_FIELDS):
                raise PairedProbeError("paired report row loss fields differ")
            for column, name in enumerate(LOSS_FIELDS):
                value_item = values[name]
                if type(value_item) not in (int, float) or not math.isfinite(value_item):
                    raise PairedProbeError("paired report row loss is non-finite")
                matrix[index, arm_index, column] = value_item
        expected_delta = {
            name: row["treatment"][name] - row["control"][name]
            for name in LOSS_FIELDS
        }
        if row["treatment_minus_control"] != expected_delta:
            raise PairedProbeError("paired report row delta differs")
    if hashlib.sha256(matrix.astype("<f4", copy=False).tobytes(order="C")).hexdigest() != clean["loss_tensor_sha256"]:
        raise PairedProbeError("paired report loss tensor digest differs")
    control = PROBE.summarize_loss_matrix(matrix[:, 0, :])
    treatment = PROBE.summarize_loss_matrix(matrix[:, 1, :])
    metrics = clean["metrics"]
    registered = set(contract["preregistered_early_pass_rows"])
    expected_registered = [row for row in rows if row["cache_row"] in registered]
    expected_metrics = {
        "control": control,
        "treatment": treatment,
        "treatment_minus_control_mean": {
            name: treatment["mean"][name] - control["mean"][name]
            for name in PROBE.MEAN_LOSS_FIELDS
        },
        "early_pass_eligible_rows": sum(
            bool(row["early_pass_eligible"]) for row in rows
        ),
        "preregistered_early_pass": expected_registered,
    }
    if metrics != expected_metrics:
        raise PairedProbeError("paired report summary differs from rows")
    runtime = clean["runtime"]
    if (
        type(runtime) is not dict
        or set(runtime) != {"elapsed_seconds"}
        or type(runtime["elapsed_seconds"]) not in (int, float)
        or not math.isfinite(runtime["elapsed_seconds"])
        or runtime["elapsed_seconds"] < 0
    ):
        raise PairedProbeError("paired report runtime differs")
    clean["report_sha256"] = digest
    return clean


def write_report(path: str | os.PathLike[str], report: Mapping[str, Any]) -> str:
    clean = validate_report(report)
    destination = Path(path)
    if destination.is_symlink() or os.path.lexists(os.fspath(destination)):
        raise FileExistsError("paired report destination is not fresh")
    if destination.parent.is_symlink() or not destination.parent.is_dir():
        raise PairedProbeError("paired report parent is missing or unsafe")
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
    "LOSS_FIELDS",
    "PairedProbeError",
    "bind_report",
    "build_contract",
    "canonical_json",
    "identity_sha256",
    "make_paired_sequential_probe",
    "validate_contract",
    "validate_report",
    "write_report",
]
