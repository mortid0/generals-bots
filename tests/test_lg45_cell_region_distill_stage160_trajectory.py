"""CPU-only preregistration tests for the step160→192 fixed-tail probe."""

from __future__ import annotations

import copy
import hashlib
import json

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from scripts import lg45_cell_region_distill_stage160 as RUNNER
from scripts import lg45_cell_region_distill_stage160_trajectory as CLI
from training.lg45 import cell_region_distill as D
from training.lg45 import cell_region_distill_continuation as PRIOR
from training.lg45 import cell_region_distill_stage160 as C
from training.lg45 import cell_region_distill_stage160_trajectory as T
from training.lg45 import cell_region_distill_fork as F
from training.lg45 import cell_region_distill_probe as P


def _sha(character="a"):
    return character * 64


def _exposure():
    rows = []
    for cache_row, step, record, tick, probability in zip(
        C.EXPECTED_TARGETED_ROWS,
        C.EXPECTED_TARGETED_STEPS,
        (1310, 854, 1410, 473, 616, 802, 904),
        (20, 12, 4, 18, 8, 3, 12),
        (0.959699, 0.959548, 0.941134, 0.960596, 0.946909, 0.925657, 0.957847),
        strict=True,
    ):
        rows.append({
            "cache_row": cache_row, "optimizer_step": step,
            "record_index": record, "tick": tick, "phase": 0,
            "expert_action": "pass", "move_any": True, "build_any": False,
            "teacher_pass_probability": probability,
        })
    value = {
        "format": f"{C.CONTINUATION_FORMAT}-training-exposure",
        "version": 1,
        "window": [1280, 1536],
        "samples": 256,
        "phase_counts": [30, 70, 68, 52, 36],
        "action_counts": {"move": 243, "build": 2, "pass": 11},
        "legality_counts": {
            "move_legal_build_illegal": 150,
            "move_legal_build_legal": 106,
            "illegal_expert_labels": 0,
        },
        "targeted_early_pass_rows": rows,
        "targeted_early_pass_count": 7,
        "teacher_pass_probability_algorithm": "float64-host-masked-softmax-from-float32-cache",
    }
    value["exposure_sha256"] = C.identity_sha256(value)
    return value


def _prior_summary():
    return {
        "step": 160, "examples_seen": 1280, "sampler_epoch": 0,
        "sampler_cursor": 1280, "optimizer_step": 160,
        "fresh_parameter_count": D.FRESH_PARAMETER_COUNT,
        "gradient_accumulation_steps": 8,
    }


def _snapshot():
    parent = {
        "contract_sha256": _sha("1"),
        "continuation": {
            "format": PRIOR.CONTINUATION_FORMAT,
            "arm": "type1", "dynamic_early_pass_type_multiplier": 1.0,
            "base_distillation_contract_sha256": _sha("2"),
            "training_window": {"end_exclusive": 1280},
            "stage_parent": {"pair_sha256": _sha("3")},
        },
    }
    return {
        "snapshot_sha256": _sha("4"), "checkpoint_sha256": _sha("5"),
        "run_contract_sha256": _sha("1"), "run_contract": parent,
        "state": _prior_summary(),
    }


def _base():
    config = D.DistillConfig()
    return {
        "contract_sha256": _sha("2"), "config": config.to_dict(),
        "config_sha256": config.sha256, "model": {}, "data": {},
    }


def _future_contract():
    return C.build_run_contract(
        continuation_id="trajectory-test", stage_parent_snapshot=_snapshot(),
        stage_parent_health_sha256=_sha("6"), base_contract=_base(),
        input_cache={"payload_sha256": _sha("7")},
        teacher_cache={"payload_sha256": _sha("8"), "input_cache_payload_sha256": _sha("7")},
        training_exposure=_exposure(), source={"source_sha256": _sha("9")},
        runtime={"algorithm": "sequential-physical-b1-stage160-type1-continuation"},
    )


def _future_summary():
    return {
        "step": 192, "examples_seen": 1536, "sampler_epoch": 0,
        "sampler_cursor": 1536, "optimizer_step": 192,
        "fresh_parameter_count": D.FRESH_PARAMETER_COUNT,
        "gradient_accumulation_steps": 8, "stage_parent_step": 160,
        "stage_parent_examples_seen": 1280, "continuation_updates": 32,
        "continuation_examples_seen": 256, "training_row_start": 1280,
        "training_row_end_exclusive": 1536,
    }


def _contract(count=512):
    return T.build_contract(
        stage_parent_snapshot=_snapshot(), stage_parent_health_sha256=_sha("6"),
        future_contract=_future_contract(), future_checkpoint_sha256=_sha("a"),
        future_summary=_future_summary(), future_generation=2, future_slot=0,
        future_health_sha256=_sha("b"), health_event_sha256=_sha("c"),
        selector=P.fixed_row_selector(start=3584, count=count, plan_samples=4096, trained_prefix=1536),
        source={"source_sha256": _sha("d")},
        runtime={"algorithm": "single-process-prior-then-future-sequential-physical-b1"},
    )


def _losses(count=512):
    matrix = np.zeros((count, 2, len(T.LOSS_FIELDS)), np.float32)
    index = {name: T.LOSS_FIELDS.index(name) for name in T.LOSS_FIELDS}
    matrix[:, 0, index["total"]] = 0.44; matrix[:, 1, index["total"]] = 0.34
    matrix[:, 0, index["move_kl"]] = 0.35; matrix[:, 1, index["move_kl"]] = 0.27
    matrix[:, 0, index["type_kl"]] = 0.072; matrix[:, 1, index["type_kl"]] = 0.070
    matrix[:, 0, index["build_kl"]] = 0.016; matrix[:, 1, index["build_kl"]] = 0.0164
    matrix[:, :, index["value_kl"]] = 0.002
    for row in F.PREREGISTERED_EARLY_PASS_ROWS:
        matrix[row - 3584, 0, index["type_kl"]] = 0.20
        matrix[row - 3584, 1, index["type_kl"]] = 0.18
    return matrix


def test_contract_binds_cross_contract_parent_lineage_and_readiness_rules():
    value = _contract()
    assert T.validate_contract(value) == value
    assert value["checkpoints"]["prior"]["clock"]["step"] == 160
    assert value["checkpoints"]["future"]["clock"]["step"] == 192
    assert value["continuation"]["training_exposure"]["exposure_sha256"] == _exposure()["exposure_sha256"]
    assert value["full_development_rules"]["total_mean_max"] == 0.35


def test_contract_rejects_parent_snapshot_or_future_clock_drift():
    contract = _future_contract()
    contract["continuation"]["stage_parent"]["snapshot_sha256"] = _sha("e")
    with pytest.raises(T.ContinuationTrajectoryError):
        T.build_contract(
            stage_parent_snapshot=_snapshot(), stage_parent_health_sha256=_sha("6"),
            future_contract=contract, future_checkpoint_sha256=_sha("a"),
            future_summary=_future_summary(), future_generation=2, future_slot=0,
            future_health_sha256=_sha("b"), health_event_sha256=_sha("c"),
            selector=P.fixed_row_selector(start=3584, count=512, plan_samples=4096, trained_prefix=1536),
            source={"source_sha256": _sha("d")},
            runtime={"algorithm": "single-process-prior-then-future-sequential-physical-b1"},
        )


def test_report_applies_acceptance_and_full_development_gate():
    count = 512
    report = T.bind_report(
        contract=_contract(count), losses=_losses(count),
        phases=np.zeros(count, np.int32), is_build=np.zeros(count, bool),
        record_indices=np.arange(count), ticks=np.arange(count),
        early_pass_eligible=np.isin(np.arange(3584, 4096), F.PREREGISTERED_EARLY_PASS_ROWS),
        elapsed_seconds=1.0,
    )
    assert T.validate_report(report) == report
    assert report["metrics"]["gates"]["accepted"] is True
    assert report["metrics"]["gates"]["full_development_ready"] is True
    tampered = copy.deepcopy(report); tampered["rows"][0]["future"]["total"] += 1
    with pytest.raises(T.ContinuationTrajectoryError):
        T.validate_report(tampered)


def test_scan_adapter_calls_real_physical_b1_paired_primitive():
    from training.lg45 import network as N

    calls = []

    def forward(copied, fresh, one_input):
        del copied
        calls.append(one_input.planes.shape)
        value = jnp.asarray(fresh, jnp.float32) * one_input.planes[0, 0, 0]
        return D.V2_NETWORK.LG45Outputs(
            move_logits=jnp.zeros((8, 1, 1), jnp.float32),
            build_logits=jnp.zeros((1, 1), jnp.float32),
            type_logits=jnp.stack((value, -value, jnp.float32(0.0))),
            value_logits=jnp.zeros((128,), jnp.float32),
            value=jnp.float32(0.0),
        )

    actor = N.ActorInputs(
        planes=jnp.ones((3, 57, 1, 1), jnp.float32),
        history=jnp.ones((3, 2, 2400), jnp.float32),
        move_mask8=jnp.ones((3, 8, 1, 1), jnp.bool_),
        build_mask=jnp.zeros((3, 1, 1), jnp.bool_),
        active=jnp.zeros((3, 1, 1), jnp.bool_),
    )
    teachers = D.TeacherBatch(
        move_logits=jnp.zeros((3, 8, 1, 1), jnp.float32),
        build_logits=jnp.zeros((3, 1, 1), jnp.float32),
        type_logits=jnp.zeros((3, 3), jnp.float32),
        value_logits=jnp.zeros((3, 128), jnp.float32),
    )
    evaluate = T.make_paired_scan(forward, D.DistillConfig(plan_samples=4096))
    shaped = jax.eval_shape(evaluate, None, 1.0, 2.0, actor, teachers)
    assert shaped.shape == (3, 2, len(T.LOSS_FIELDS))
    assert calls and set(calls) == {(57, 1, 1)}


def _clock_event(event, step, contract_sha, checkpoint=None, generation=None):
    value = {
        "format": RUNNER.HEALTH_FORMAT, "version": RUNNER.HEALTH_VERSION,
        "event": event, "contract_sha256": contract_sha, "step": step,
        "optimizer_step": step, "examples_seen": step * 8, "sampler_epoch": 0,
        "sampler_cursor": step * 8, "fresh_parameter_count": D.FRESH_PARAMETER_COUNT,
        "gradient_accumulation_steps": 8, "stage_parent_step": 160,
        "stage_parent_examples_seen": 1280, "continuation_updates": step - 160,
        "continuation_examples_seen": (step - 160) * 8, "training_row_start": 1280,
        "training_row_end_exclusive": step * 8,
    }
    if checkpoint is not None: value["checkpoint_sha256"] = checkpoint
    if generation is not None: value["save_generation"] = generation
    return value


def test_future_health_requires_exact_targeted_steps_and_checkpoint_cadence(tmp_path):
    contract_sha = _sha("1"); final_sha = _sha("2")
    records = [_clock_event("start", 160, contract_sha, _sha("3"), 0)]
    for step in range(161, 193):
        checkpoint = _sha("4") if step == 176 else final_sha if step == 192 else None
        event = _clock_event("update", step, contract_sha, checkpoint)
        event.update({
            "dynamic_early_pass_type_multiplier": 1.0,
            "early_pass_eligible_count": 1.0 if step in C.EXPECTED_TARGETED_STEPS else 0.0,
            "gradient_norm": 1.0, "clipped_gradient_norm": 1.0,
            "learning_rate": 1e-4, "update_seconds": 0.1,
            "loss": {name: 0.1 for name in D.ForkLoss._fields} if hasattr(D, "ForkLoss") else {
                "total": 0.1, "raw_total": 0.1, "type_kl": 0.1, "move_kl": 0.1,
                "build_kl": 0.1, "value_kl": 0.1, "policy_max_abs_logp": 0.1,
                "value_max_abs_logp": 0.1, "early_pass_eligible": 0.0,
                "early_pass_type_weight": 1.0,
            },
        })
        records.append(event)
    records.append(_clock_event("complete", 192, contract_sha, final_sha, 2))
    path = tmp_path / "health.jsonl"
    path.write_bytes(b"".join(CLI._canonical_json(record) + b"\n" for record in records))
    value = CLI._validate_future_health(path, contract_sha256=contract_sha, checkpoint_sha256=final_sha, C=C)
    assert value["future_health_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    records[10]["early_pass_eligible_count"] = 1.0
    path.write_bytes(b"".join(CLI._canonical_json(record) + b"\n" for record in records))
    with pytest.raises(C.DistillContinuationError):
        CLI._validate_future_health(path, contract_sha256=contract_sha, checkpoint_sha256=final_sha, C=C)
