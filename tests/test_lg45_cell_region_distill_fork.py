"""CPU-only tests for the isolated matched Cell-Region distill fork."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from training.lg45 import bc_v2_fork as C
from training.lg45 import cell_region_distill as D
from training.lg45 import cell_region_distill_fork as F
from training.lg45 import cell_region_distill_paired_probe as PP
from training.lg45 import checkpoint as K
from training.lg45 import history as H
from training.lg45 import network as N


def _outputs(*, action_type=None, feature=0.0):
    action_type = (
        np.zeros((3,), np.float32) if action_type is None else action_type
    )
    value = jnp.asarray([feature, 0.0, -feature, 0.0], jnp.float32)
    return N.LG45Outputs(
        jnp.zeros((8, 2, 2), jnp.float32),
        jnp.zeros((2, 2), jnp.float32),
        jnp.asarray(action_type, jnp.float32),
        value,
        jnp.float32(0.0),
    )


def _one_input(*, feature=1.0, move=True, build=False):
    move_mask = np.zeros((8, 2, 2), bool)
    build_mask = np.zeros((2, 2), bool)
    if move:
        move_mask[0, 0, 0] = True
    if build:
        build_mask[0, 1] = True
    return H.LG45ActorInputs(
        planes=jnp.asarray([feature], jnp.float32),
        history=jnp.zeros((1,), jnp.float32),
        move_mask8=jnp.asarray(move_mask),
        build_mask=jnp.asarray(build_mask),
        active=jnp.ones((2, 2), jnp.bool_),
    )


def _teacher(action_type) -> D.TeacherBatch:
    output = _outputs(action_type=np.asarray(action_type, np.float32))
    return D.TeacherBatch(
        output.move_logits,
        output.build_logits,
        output.type_logits,
        output.value_logits,
    )


def _batch(rows):
    return jax.tree.map(lambda *values: jnp.stack(values), *rows)


def _forward(copied, trainable, inputs):
    del copied
    value = trainable["bias"] * inputs.planes[0]
    return _outputs(
        action_type=jnp.stack((value, jnp.float32(-10.0), -value)),
        feature=value,
    )


def _fixture():
    config = D.DistillConfig(
        plan_samples=16,
        gradient_accumulation_steps=4,
        learning_rate=1.0e-3,
    )
    inputs = _batch(
        (
            _one_input(feature=1.0),
            _one_input(feature=0.5),
            _one_input(feature=2.0, move=False),
            _one_input(feature=-1.0),
        )
    )
    # With build illegal these become approximately pass=.95, pass=.95,
    # forced pass=1, and move=.95 respectively.
    teachers = _batch(
        (
            _teacher((-1.5, 0.0, 1.5)),
            _teacher((-1.5, 0.0, 1.5)),
            _teacher((-1.5, 0.0, 1.5)),
            _teacher((1.5, 0.0, -1.5)),
        )
    )
    phases = jnp.asarray([0, 1, 0, 0], jnp.int32)
    state = D.initialize_distill_state({"bias": jnp.float32(0.2)}, config)
    return config, inputs, teachers, phases, state


def _arrays(tree):
    return [np.asarray(jax.device_get(value)) for value in jax.tree.leaves(tree)]


def _minimal_contract():
    return K.bind_run_contract(
        {
            "format": K.RUN_CONTRACT_FORMAT,
            "version": K.RUN_CONTRACT_VERSION,
            "purpose": "cell-region-distill-fork-test",
        }
    )


def test_arm_config_is_locked_to_targeted_type1_and_type2():
    assert F.ForkConfig.for_arm("type1").early_pass_type_multiplier == 1.0
    assert F.ForkConfig.for_arm("type2").early_pass_type_multiplier == 2.0
    assert F.ForkConfig.for_arm("type2").to_dict()[
        "base_type_coefficient_unchanged"
    ] is True
    with pytest.raises(F.DistillForkError, match="arm and"):
        F.ForkConfig("type1", 2.0)
    with pytest.raises(F.DistillForkError, match="arm must"):
        F.ForkConfig.for_arm("other")


def test_early_pass_gate_uses_phase_legality_and_masked_teacher_probability():
    config, inputs, teachers, phases, _ = _fixture()
    observed = []
    for index in range(4):
        one_input = jax.tree.map(lambda value: value[index], inputs)
        one_teacher = jax.tree.map(lambda value: value[index], teachers)
        observed.append(
            bool(
                F.early_pass_eligible(
                    one_teacher, one_input, phases[index], config
                )
            )
        )
    assert observed == [True, False, False, False]


def test_type1_is_exact_base_update_and_forward_remains_physical_b1():
    config, inputs, teachers, phases, state = _fixture()
    shapes = []

    def observed_forward(copied, trainable, one):
        shapes.append(one.planes.shape)
        return _forward(copied, trainable, one)

    base_state, base_diagnostics = D.train_step(
        state, {}, inputs, teachers, config, student_forward=observed_forward
    )
    fork_state, diagnostics = F.train_step(
        state,
        {},
        inputs,
        teachers,
        phases,
        config,
        jnp.asarray(1.0, jnp.float32),
        student_forward=observed_forward,
    )
    assert shapes and set(shapes) == {(1,)}
    for left, right in zip(_arrays(base_state), _arrays(fork_state), strict=True):
        np.testing.assert_array_equal(left, right)
    np.testing.assert_array_equal(
        base_diagnostics.loss.total, diagnostics.loss.total
    )
    np.testing.assert_array_equal(
        base_diagnostics.loss.total, diagnostics.loss.raw_total
    )
    assert float(diagnostics.loss.early_pass_eligible) == pytest.approx(0.25)
    assert float(diagnostics.loss.early_pass_type_weight) == pytest.approx(1.0)


def test_type2_changes_only_dynamic_eligible_bonus_and_has_same_stablehlo():
    config, inputs, teachers, phases, state = _fixture()

    def update(multiplier):
        return F.train_step(
            state,
            {},
            inputs,
            teachers,
            phases,
            config,
            multiplier,
            student_forward=_forward,
        )

    control_state, control = update(jnp.asarray(1.0, jnp.float32))
    treatment_state, treatment = update(jnp.asarray(2.0, jnp.float32))
    assert float(treatment.loss.raw_total) == pytest.approx(
        float(control.loss.raw_total), rel=0, abs=0
    )
    assert float(treatment.loss.type_kl) == pytest.approx(
        float(control.loss.type_kl), rel=0, abs=0
    )
    one_input = jax.tree.map(lambda value: value[0], inputs)
    one_teacher = jax.tree.map(lambda value: value[0], teachers)
    eligible_loss = D.distill_loss_from_outputs(
        _forward({}, state.trainable_params, one_input),
        one_teacher,
        one_input,
        config,
    )
    expected_bonus = float(eligible_loss.type_kl) / 4.0
    assert float(treatment.loss.total - control.loss.total) == pytest.approx(
        expected_bonus, rel=1e-6
    )
    assert float(treatment.loss.early_pass_type_weight) == pytest.approx(1.25)
    assert not np.array_equal(
        np.asarray(control_state.optimizer.first_moment["bias"]),
        np.asarray(treatment_state.optimizer.first_moment["bias"]),
    )

    lowered = jax.jit(update).lower(jnp.asarray(1.0, jnp.float32))
    hlo_control = str(lowered.compiler_ir(dialect="stablehlo"))
    hlo_treatment = str(
        jax.jit(update)
        .lower(jnp.asarray(2.0, jnp.float32))
        .compiler_ir(dialect="stablehlo")
    )
    assert hlo_control == hlo_treatment
    assert "tensor<f32>" in hlo_control


def test_exact_resume_preserves_params_adam_rng_and_global_clocks(tmp_path):
    config, inputs, teachers, phases, initial = _fixture()

    def update(state):
        return F.train_step(
            state,
            {},
            inputs,
            teachers,
            phases,
            config,
            jnp.asarray(2.0, jnp.float32),
            student_forward=_forward,
        )[0]

    uninterrupted = update(update(initial))
    first = update(initial)
    contract = _minimal_contract()
    C.save_generation_checkpoint(
        tmp_path,
        first,
        contract,
        step=1,
        generation=0,
        metadata={"step": 1},
    )
    loaded, loaded_contract, metadata, rolling = C.load_generation_checkpoint(
        tmp_path,
        expected_contract_sha256=contract["contract_sha256"],
        registry={
            "CellRegionDistillState": D.CellRegionDistillState,
            "AdamState": type(first.optimizer),
        },
    )
    assert loaded_contract == contract and metadata["step"] == 1
    assert (rolling.generation, rolling.slot, rolling.step) == (0, 0, 1)
    resumed = update(loaded)
    for left, right in zip(_arrays(uninterrupted), _arrays(resumed), strict=True):
        np.testing.assert_array_equal(left, right)


def test_snapshot_is_atomic_exclusive_and_reopens_full_compact_state(tmp_path):
    config = D.DistillConfig(plan_samples=16, gradient_accumulation_steps=2)
    state = D.initialize_distill_state({"bias": jnp.float32(0.2)}, config)
    summary = D.validate_distill_state(
        state, config, expected_fresh_parameter_count=1
    )
    contract = _minimal_contract()
    source_run = tmp_path / "source"
    source_checkpoint = source_run / "checkpoints" / "rolling-0.checkpoint"
    source_checkpoint.parent.mkdir(parents=True)
    digest = K.save(source_checkpoint, state, contract, metadata=summary)
    destination = tmp_path / "snapshot"
    source_identity = {"source_sha256": "a" * 64}
    manifest = F.create_parent_snapshot(
        source_run=source_run,
        source_checkpoint=source_checkpoint,
        expected_checkpoint_sha256=digest,
        expected_contract_sha256=contract["contract_sha256"],
        destination=destination,
        base_config=config,
        source_identity=source_identity,
        expected_step=0,
        expected_fresh_parameter_count=1,
    )
    loaded, loaded_contract, loaded_metadata, reopened = F.open_parent_snapshot(
        destination,
        expected_snapshot_sha256=manifest["snapshot_sha256"],
        base_config=config,
        expected_fresh_parameter_count=1,
    )
    assert reopened == manifest and loaded_contract == contract
    assert loaded_metadata == summary
    for left, right in zip(_arrays(state), _arrays(loaded), strict=True):
        np.testing.assert_array_equal(left, right)
    assert K.file_sha256(destination / manifest["checkpoint_member"]) == digest
    assert (tmp_path / ".snapshot.snapshot-lock-v1" / "complete.json").is_file()
    with pytest.raises((FileExistsError, F.DistillForkError)):
        F.create_parent_snapshot(
            source_run=source_run,
            source_checkpoint=source_checkpoint,
            expected_checkpoint_sha256=digest,
            expected_contract_sha256=contract["contract_sha256"],
            destination=destination,
            base_config=config,
            source_identity=source_identity,
            expected_step=0,
            expected_fresh_parameter_count=1,
        )
    with pytest.raises(F.DistillForkError, match="disjoint"):
        F.create_parent_snapshot(
            source_run=source_run,
            source_checkpoint=source_checkpoint,
            expected_checkpoint_sha256=digest,
            expected_contract_sha256=contract["contract_sha256"],
            destination=source_run / "nested",
            base_config=config,
            source_identity=source_identity,
            expected_step=0,
            expected_fresh_parameter_count=1,
        )


def _synthetic_parent_snapshot():
    return {
        "snapshot_sha256": "1" * 64,
        "state": {
            "step": 2,
            "examples_seen": 4,
            "sampler_epoch": 0,
            "sampler_cursor": 4,
            "optimizer_step": 2,
            "fresh_parameter_count": 1,
            "gradient_accumulation_steps": 2,
        },
    }


def _synthetic_base_contract():
    config = D.DistillConfig(plan_samples=16, gradient_accumulation_steps=2)
    return {
        "contract_sha256": "2" * 64,
        "config_sha256": config.sha256,
        "config": config.to_dict(),
        "source": {"source_sha256": "3" * 64},
        "model": {"architecture": "cell-region-k32"},
        "data": {"payload_set_sha256": "4" * 64},
    }


def test_pair_and_arm_contract_bind_common_rows_parent_and_only_arm_scalar():
    base = _synthetic_base_contract()
    parent = _synthetic_parent_snapshot()
    input_cache = {"payload_sha256": "5" * 64}
    teacher = {
        "payload_sha256": "6" * 64,
        "input_cache_payload_sha256": input_cache["payload_sha256"],
    }
    source = {"source_sha256": "7" * 64}
    pair = F.build_pair_identity(
        pair_id="early-pass-test",
        parent_snapshot=parent,
        base_contract=base,
        input_cache=input_cache,
        teacher_cache=teacher,
        source=source,
        max_fork_updates=2,
    )
    assert pair["training_window"] == {
        "start": 4,
        "end_exclusive": 8,
        "max_fork_updates": 2,
        "gradient_accumulation_steps": 2,
        "same_rows_and_order_for_both_arms": True,
    }
    control = F.build_arm_contract(
        pair=pair,
        arm_config=F.ForkConfig.for_arm("type1"),
        base_contract=base,
        source=source,
        runtime={"backend": "cpu"},
    )
    treatment = F.build_arm_contract(
        pair=pair,
        arm_config=F.ForkConfig.for_arm("type2"),
        base_contract=base,
        source=source,
        runtime={"backend": "cpu"},
    )
    assert control["fork"]["pair"] == treatment["fork"]["pair"] == pair
    changed_control = copy.deepcopy(control)
    changed_treatment = copy.deepcopy(treatment)
    for value in (changed_control, changed_treatment):
        value.pop("contract_sha256")
        value["fork"].pop("arm")
        value["fork"].pop("early_pass_type_multiplier")
        value["config"].pop("arm")
        value["config"].pop("early_pass_type_multiplier")
        value.pop("config_sha256")
    assert changed_control == changed_treatment


def test_lineage_uses_inherited_global_clocks_without_reset_or_replay():
    config = D.DistillConfig(plan_samples=16, gradient_accumulation_steps=2)
    parent = _synthetic_parent_snapshot()
    state = D.initialize_distill_state({"bias": jnp.float32(0.2)}, config)
    state = state._replace(
        step=jnp.asarray(3, jnp.int32),
        examples_seen=jnp.asarray(6, jnp.uint32),
        sampler_cursor=jnp.asarray(6, jnp.int32),
        optimizer=state.optimizer._replace(count=jnp.asarray(3, jnp.int32)),
    )
    summary = F.validate_fork_state(
        state,
        config,
        parent,
        max_fork_updates=2,
        expected_fresh_parameter_count=1,
    )
    assert summary["fork_updates"] == 1
    assert summary["fork_examples_seen"] == 2
    assert summary["training_row_start"] == 4
    assert summary["training_row_end_exclusive"] == 6
    bad = state._replace(examples_seen=jnp.asarray(8, jnp.uint32))
    with pytest.raises(D.DistillContractError):
        F.validate_fork_state(
            bad,
            config,
            parent,
            max_fork_updates=2,
            expected_fresh_parameter_count=1,
        )


def test_paired_probe_runs_control_then_treatment_at_physical_b1():
    config, inputs, teachers, _, _ = _fixture()
    shapes = []

    def observed(copied, fresh, one):
        shapes.append(tuple(one.planes.shape))
        return _forward(copied, fresh, one)

    evaluate = jax.jit(PP.make_paired_sequential_probe(observed, config))
    losses = np.asarray(
        jax.device_get(
            evaluate(
                {},
                {"bias": jnp.float32(0.2)},
                {"bias": jnp.float32(0.3)},
                inputs,
                teachers,
            )
        )
    )
    assert losses.shape == (4, 2, len(PP.LOSS_FIELDS))
    assert shapes and set(shapes) == {(1,)}


def _paired_contract():
    base = _synthetic_base_contract()
    parent = _synthetic_parent_snapshot()
    input_cache = {"payload_sha256": "5" * 64}
    teacher = {
        "payload_sha256": "6" * 64,
        "input_cache_payload_sha256": input_cache["payload_sha256"],
    }
    fork_source = {"source_sha256": "7" * 64}
    pair = F.build_pair_identity(
        pair_id="early-pass-paired-probe-test",
        parent_snapshot=parent,
        base_contract=base,
        input_cache=input_cache,
        teacher_cache=teacher,
        source=fork_source,
        max_fork_updates=2,
    )
    control = F.build_arm_contract(
        pair=pair,
        arm_config=F.ForkConfig.for_arm("type1"),
        base_contract=base,
        source=fork_source,
        runtime={"backend": "cpu"},
    )
    treatment = F.build_arm_contract(
        pair=pair,
        arm_config=F.ForkConfig.for_arm("type2"),
        base_contract=base,
        source=fork_source,
        runtime={"backend": "cpu"},
    )
    from training.lg45 import cell_region_distill_probe as P

    selector = P.fixed_row_selector(
        start=3584, count=512, plan_samples=4096, trained_prefix=768
    )
    contract = PP.build_contract(
        pair=pair,
        control_contract=control,
        treatment_contract=treatment,
        control_checkpoint_sha256="8" * 64,
        treatment_checkpoint_sha256="9" * 64,
        checkpoint_step=96,
        checkpoint_examples_seen=768,
        selector=selector,
        source={"source_sha256": "a" * 64},
        runtime={
            "algorithm": (
                "single-process-control-then-treatment-sequential-physical-b1"
            )
        },
    )
    return contract


def test_paired_report_binds_all_rows_registered_breakdown_and_is_exclusive(
    tmp_path,
):
    contract = _paired_contract()
    base = np.asarray([2.0, 0.2, 1.5, 0.1, 0.8, 4.0, 3.0], np.float32)
    losses = np.empty((512, 2, len(base)), np.float32)
    for index in range(512):
        losses[index, 0] = base * np.float32(1.0 + index / 10000.0)
        losses[index, 1] = losses[index, 0] * np.float32(0.9)
    rows = np.arange(3584, 4096)
    registered = np.isin(rows, F.PREREGISTERED_EARLY_PASS_ROWS)
    report = PP.bind_report(
        contract=contract,
        losses=losses,
        phases=np.zeros(512, np.int32),
        is_build=np.zeros(512, bool),
        record_indices=np.arange(512, dtype=np.int32),
        ticks=np.arange(512, dtype=np.int32),
        early_pass_eligible=registered,
        elapsed_seconds=2.5,
    )
    assert PP.validate_report(report) == report
    assert report["metrics"]["early_pass_eligible_rows"] == 5
    assert len(report["metrics"]["preregistered_early_pass"]) == 5
    assert report["metrics"]["treatment_minus_control_mean"]["total"] < 0
    destination = tmp_path / "paired.json"
    digest = PP.write_report(destination, report)
    assert digest == K.file_sha256(destination)
    assert PP.validate_report(json.loads(destination.read_bytes())) == report
    with pytest.raises(FileExistsError, match="not fresh"):
        PP.write_report(destination, report)

    tampered = copy.deepcopy(report)
    tampered["rows"][0]["treatment_minus_control"]["total"] = 0.0
    tampered.pop("report_sha256")
    tampered["report_sha256"] = PP.identity_sha256(tampered)
    with pytest.raises(PP.PairedProbeError, match="row delta"):
        PP.validate_report(tampered)


def test_runner_and_paired_probe_sources_are_separate_and_nested():
    from scripts import lg45_cell_region_distill_fork as RUNNER
    from scripts import lg45_cell_region_distill_paired_probe as PAIRED

    runner = RUNNER.source_identity(Path(__file__).resolve().parents[1])
    paired = PAIRED.source_identity(Path(__file__).resolve().parents[1])
    assert paired["fork_source"] == runner
    assert runner["source_sha256"] != paired["source_sha256"]
    assert runner["source_sha256"] == F.identity_sha256(
        {key: value for key, value in runner.items() if key != "source_sha256"}
    )
