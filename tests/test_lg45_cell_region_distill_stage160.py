"""CPU-only gates for the bounded Cell-Region step160→192 continuation."""

from __future__ import annotations

import copy

import jax.numpy as jnp
import numpy as np
import pytest

from training.lg45 import cell_region_distill as D
from training.lg45 import cell_region_distill_continuation as PRIOR
from training.lg45 import cell_region_distill_stage160 as C
from training.lg45 import checkpoint as K


def _sha(character="a"):
    return character * 64


def _exposure_arrays():
    count = 256
    targets = np.asarray([17, 52, 86, 95, 96, 156, 213])
    remaining = np.asarray([index for index in range(count) if index not in set(targets)])
    phases = np.full(count, -1, np.int32)
    phases[targets] = 0
    cursor = 0
    for phase, required in zip(range(5), (23, 70, 68, 52, 36), strict=True):
        choices = remaining[cursor : cursor + required]
        phases[choices] = phase
        cursor += required
    actions = np.tile(np.asarray([0, 0, 0, 0, 0], np.int32), (count, 1))
    actions[targets] = np.asarray([1, 0, 0, 0, 0], np.int32)
    extra_pass = np.flatnonzero(phases == 1)[:4]
    actions[extra_pass] = np.asarray([1, 0, 0, 0, 0], np.int32)
    actions[[200, 220]] = np.asarray([2, 0, 0, 0, 0], np.int32)
    move = np.zeros((count, 8, 2, 2), bool)
    move[:, 0, 0, 0] = True
    build = np.zeros((count, 2, 2), bool)
    build_rows = np.asarray([index for index in range(count) if index not in set(targets)])[-106:]
    build[build_rows, 0, 0] = True
    teacher = np.tile(np.asarray([4.0, 0.0, -4.0], np.float32), (count, 1))
    teacher[targets] = np.asarray([-1.5, 0.0, 1.5], np.float32)
    records = np.arange(count, dtype=np.int32) + 100
    ticks = np.arange(count, dtype=np.int32) + 5
    records[targets] = np.asarray([1310, 854, 1410, 473, 616, 802, 904])
    ticks[targets] = np.asarray([20, 12, 4, 18, 8, 3, 12])
    return phases, actions, move, build, teacher, records, ticks


def _exposure():
    phases, actions, move, build, teacher, records, ticks = _exposure_arrays()
    return C.audit_training_window(
        phases=phases,
        actions=actions,
        move_mask8=move,
        build_mask=build,
        teacher_type_logits=teacher,
        record_indices=records,
        ticks=ticks,
    )


def _base_contract():
    return {
        "contract_sha256": _sha("1"),
        "config": D.DistillConfig().to_dict(),
        "config_sha256": D.DistillConfig().sha256,
        "model": {"kind": "cell-region-k32"},
        "data": {"split": "train"},
    }


def _parent_summary():
    return {
        "step": 160,
        "examples_seen": 1280,
        "sampler_epoch": 0,
        "sampler_cursor": 1280,
        "optimizer_step": 160,
        "fresh_parameter_count": D.FRESH_PARAMETER_COUNT,
        "gradient_accumulation_steps": 8,
    }


def _snapshot():
    parent = {
        "contract_sha256": _sha("3"),
        "continuation": {
            "format": PRIOR.CONTINUATION_FORMAT,
            "arm": "type1",
            "dynamic_early_pass_type_multiplier": 1.0,
            "base_distillation_contract_sha256": _sha("1"),
            "training_window": {"end_exclusive": 1280},
            "stage_parent": {"pair_sha256": _sha("2")},
        },
    }
    return {
        "snapshot_sha256": _sha("4"),
        "checkpoint_sha256": _sha("5"),
        "run_contract_sha256": _sha("3"),
        "run_contract": parent,
        "state": _parent_summary(),
    }


def _contract():
    return C.build_run_contract(
        continuation_id="type1-step160-to192-test",
        stage_parent_snapshot=_snapshot(),
        stage_parent_health_sha256=_sha("6"),
        base_contract=_base_contract(),
        input_cache={"payload_sha256": _sha("7")},
        teacher_cache={
            "payload_sha256": _sha("8"),
            "input_cache_payload_sha256": _sha("7"),
        },
        training_exposure=_exposure(),
        source={"source_sha256": _sha("9")},
        runtime={"algorithm": "sequential-physical-b1-stage160-type1-continuation"},
    )


def test_exposure_binds_exact_rows_counts_and_steps():
    value = _exposure()
    assert C.validate_training_exposure(value) == value
    assert value["phase_counts"] == [30, 70, 68, 52, 36]
    assert value["action_counts"] == {"move": 243, "build": 2, "pass": 11}
    assert tuple(row["cache_row"] for row in value["targeted_early_pass_rows"]) == C.EXPECTED_TARGETED_ROWS
    assert tuple(row["optimizer_step"] for row in value["targeted_early_pass_rows"]) == C.EXPECTED_TARGETED_STEPS


def test_exposure_fails_closed_on_row_or_teacher_drift():
    arrays = list(_exposure_arrays())
    arrays[0] = arrays[0].copy(); arrays[0][1] = 1
    with pytest.raises(C.DistillContinuationError):
        C.audit_training_window(
            phases=arrays[0], actions=arrays[1], move_mask8=arrays[2], build_mask=arrays[3],
            teacher_type_logits=arrays[4], record_indices=arrays[5], ticks=arrays[6],
        )
    value = _exposure(); value["targeted_early_pass_rows"][0]["cache_row"] += 1
    with pytest.raises(C.DistillContinuationError):
        C.validate_training_exposure(value)


def test_contract_binds_parent_state_cache_exposure_and_no_reset():
    value = _contract()
    assert K.validate_run_contract(value) == value
    stage = value["continuation"]
    assert stage["training_window"] == {
        "start": 1280,
        "end_exclusive": 1536,
        "additional_updates": 32,
        "gradient_accumulation_steps": 8,
    }
    assert stage["optimizer_reset_allowed"] is False
    assert stage["sample_replay_allowed"] is False
    assert stage["stage_parent"]["checkpoint_sha256"] == _sha("5")


def test_contract_rejects_wrong_parent_arm_or_cache_lineage():
    snapshot = _snapshot(); snapshot["run_contract"]["continuation"]["arm"] = "type2"
    with pytest.raises(C.DistillContinuationError):
        C.build_run_contract(
            continuation_id="bad", stage_parent_snapshot=snapshot,
            stage_parent_health_sha256=_sha("6"), base_contract=_base_contract(),
            input_cache={"payload_sha256": _sha("7")},
            teacher_cache={"payload_sha256": _sha("8"), "input_cache_payload_sha256": _sha("7")},
            training_exposure=_exposure(), source={"source_sha256": _sha("9")},
            runtime={"algorithm": "sequential-physical-b1-stage160-type1-continuation"},
        )


def test_state_clock_and_metadata_are_exact_resume_lineage():
    config = D.DistillConfig()
    state = D.initialize_distill_state(
        {"fresh": jnp.zeros((D.FRESH_PARAMETER_COUNT,), jnp.float32)}, config
    )
    state = state._replace(
        step=jnp.asarray(160, jnp.int32),
        examples_seen=jnp.asarray(1280, jnp.int32),
        sampler_cursor=jnp.asarray(1280, jnp.int32),
        optimizer=state.optimizer._replace(count=jnp.asarray(160, jnp.int32)),
    )
    summary = C.validate_continuation_state(state, config)
    assert summary["continuation_updates"] == 0
    state192 = state._replace(
        step=jnp.asarray(192, jnp.int32),
        examples_seen=jnp.asarray(1536, jnp.int32),
        sampler_cursor=jnp.asarray(1536, jnp.int32),
        optimizer=state.optimizer._replace(count=jnp.asarray(192, jnp.int32)),
    )
    assert C.validate_continuation_state(state192, config)["continuation_updates"] == 32
    bad = state192._replace(sampler_cursor=jnp.asarray(1528, jnp.int32))
    with pytest.raises(C.DistillContinuationError):
        C.validate_continuation_state(bad, config)
