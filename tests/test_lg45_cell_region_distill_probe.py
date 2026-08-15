"""CPU-only tests for the authenticated Cell-Region distillation probe."""

from __future__ import annotations

import copy
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from scripts import lg45_cell_region_distill_probe as CLI
from training.lg45 import cell_region_distill as D
from training.lg45 import cell_region_distill_probe as P
from training.lg45 import checkpoint as K
from training.lg45 import corpus_format as CF


def _rebind_contract(value: dict) -> dict:
    result = copy.deepcopy(value)
    result.pop("contract_sha256", None)
    result["contract_sha256"] = P.identity_sha256(result)
    return result


def _rebind_report(value: dict) -> dict:
    result = copy.deepcopy(value)
    result.pop("report_sha256", None)
    result["report_sha256"] = P.identity_sha256(result)
    return result


def _contract(*, rows: int = 4) -> dict:
    input_cache = {
        "payload_sha256": "c" * 64,
        "samples": 4096,
        "plan_sha256": "1" * 64,
    }
    teacher_cache = {
        "payload_sha256": "d" * 64,
        "input_cache_payload_sha256": input_cache["payload_sha256"],
        "samples": 4096,
    }
    selector = P.fixed_row_selector(
        start=4096 - rows,
        count=rows,
        plan_samples=4096,
        trained_prefix=16,
    )
    return P.build_probe_contract(
        distill_contract={
            "contract_sha256": "a" * 64,
            "config_sha256": "b" * 64,
            "config": {"initialization_seed": 7},
        },
        checkpoint_sha256="e" * 64,
        checkpoint_step=2,
        checkpoint_examples_seen=16,
        input_cache=input_cache,
        teacher_cache=teacher_cache,
        selector=selector,
        source={"source_sha256": "f" * 64},
        runtime={"algorithm": "jax-lax-scan-sequential-physical-b1"},
    )


def _losses(rows: int, scale: float) -> np.ndarray:
    base = np.asarray(
        [2.0, 0.2, 1.5, 0.1, 0.8, 4.0, 3.0], dtype=np.float32
    )
    return np.stack([base * np.float32(scale + index * 0.01) for index in range(rows)])


def test_fixed_selector_is_exact_and_rejects_overlap_or_plan_overrun():
    selector = P.fixed_row_selector(
        start=3584, count=512, plan_samples=4096, trained_prefix=128
    )
    assert selector["end_exclusive"] == 4096
    assert selector["interpretation"].endswith("not-competition-split")
    assert selector["selector_sha256"] == P.identity_sha256(
        {name: value for name, value in selector.items() if name != "selector_sha256"}
    )
    with pytest.raises(P.DistillProbeError, match="overlap"):
        P.fixed_row_selector(
            start=127, count=1, plan_samples=4096, trained_prefix=128
        )
    with pytest.raises(P.DistillProbeError, match="exceeds"):
        P.fixed_row_selector(
            start=3584, count=513, plan_samples=4096, trained_prefix=128
        )


def test_contract_recomputes_selector_cache_and_runtime_semantics():
    contract = _contract()
    assert P.validate_probe_contract(contract) == contract
    mutations = []
    value = copy.deepcopy(contract)
    value["selector"]["interpretation"] = "competition-heldout"
    mutations.append(value)
    value = copy.deepcopy(contract)
    value["teacher_cache"]["input_cache_payload_sha256"] = "9" * 64
    mutations.append(value)
    value = copy.deepcopy(contract)
    value["runtime"]["algorithm"] = "vmap-all-rows"
    mutations.append(value)
    value = copy.deepcopy(contract)
    value["distillation"]["checkpoint_examples_seen"] = 17
    mutations.append(value)
    for mutated in mutations:
        with pytest.raises(P.DistillProbeError):
            P.validate_probe_contract(_rebind_contract(mutated))


def test_sequential_probe_forwards_only_unbatched_rows():
    seen_shapes: list[tuple[int, ...]] = []

    def forward(copied, fresh, one_input):
        del copied, fresh
        seen_shapes.append(tuple(one_input.shape))
        return one_input

    def loss_function(outputs, teacher, inputs, config):
        del inputs, config
        value = jnp.mean(jnp.square(outputs - teacher.type_logits))
        disagreement = jnp.max(jnp.abs(outputs - teacher.type_logits))
        return D.DistillLoss(
            value,
            value,
            value,
            value,
            value,
            disagreement,
            disagreement,
        )

    inputs = jnp.arange(15, dtype=jnp.float32).reshape(5, 3)
    teacher = D.TeacherBatch(
        *(jnp.zeros((5, 3), dtype=jnp.float32) for _ in range(4))
    )
    P.validate_probe_batch(inputs, teacher, 5)
    evaluate = jax.jit(
        P.make_sequential_probe(
            forward, D.DistillConfig(), loss_function=loss_function
        )
    )
    matrix = np.asarray(jax.device_get(evaluate({}, {}, inputs, teacher)))
    assert matrix.shape == (5, len(P.LOSS_FIELDS))
    assert seen_shapes
    assert set(seen_shapes) == {(3,)}


def test_report_digest_metrics_and_atomic_exclusive_write(tmp_path):
    contract = _contract()
    initial = _losses(4, 1.0)
    checkpoint = _losses(4, 0.5)
    report = P.bind_probe_report(
        contract=contract,
        initialization_losses=initial,
        checkpoint_losses=checkpoint,
        elapsed_seconds=1.25,
    )
    assert P.validate_probe_report(report) == report
    assert report["metrics"]["total_kl_improved"] is True
    assert report["metrics"]["checkpoint_minus_initialization_mean"]["total"] < 0
    destination = tmp_path / "probe.json"
    assert P.write_probe_report(destination, report) == CF.file_sha256(destination)
    assert P.validate_probe_report(CF.load_json(destination)) == report
    with pytest.raises(FileExistsError, match="not fresh"):
        P.write_probe_report(destination, report)

    tampered = copy.deepcopy(report)
    tampered["metrics"]["checkpoint_minus_initialization_mean"]["total"] = 0.0
    with pytest.raises(P.DistillProbeError, match="deltas"):
        P.validate_probe_report(_rebind_report(tampered))


def test_probe_source_is_separate_but_binds_training_source():
    training_source = {"source_sha256": "7" * 64}
    source = P.source_identity(Path(__file__).resolve().parents[1], training_source)
    assert source["training_source"] == training_source
    assert set(source["files"]) == set(P.PROBE_SOURCE_FILES)
    assert source["source_sha256"] == P.identity_sha256(
        {name: value for name, value in source.items() if name != "source_sha256"}
    )


def test_cli_contract_loader_rejects_duplicate_keys_before_validation(tmp_path):
    path = tmp_path / "contract.json"
    path.write_bytes(b'{"format":"first","format":"second"}\n')
    with pytest.raises(ValueError, match="unreadable"):
        CLI._load_contract(path, K)
