from __future__ import annotations

import dataclasses
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from scripts import lg45_cell_region_distill as CLI
from training.lg45 import cell_region_distill as D
from training.lg45 import cell_region_network as CR
from training.lg45 import checkpoint as K
from training.lg45 import history as H
from training.lg45 import network as N
from training.run4 import learner as L


def _outputs(
    *,
    move=None,
    build=None,
    action_type=None,
    value=None,
):
    move = np.zeros((8, 2, 2), np.float32) if move is None else move
    build = np.zeros((2, 2), np.float32) if build is None else build
    action_type = (
        np.zeros((3,), np.float32) if action_type is None else action_type
    )
    value = np.zeros((4,), np.float32) if value is None else value
    return N.LG45Outputs(
        jnp.asarray(move),
        jnp.asarray(build),
        jnp.asarray(action_type),
        jnp.asarray(value),
        jnp.float32(0.0),
    )


def _teacher(outputs) -> D.TeacherBatch:
    return D.TeacherBatch(
        outputs.move_logits,
        outputs.build_logits,
        outputs.type_logits,
        outputs.value_logits,
    )


def _one_inputs(*, move=True, build=True, feature=1.0):
    move_mask = np.zeros((8, 2, 2), bool)
    build_mask = np.zeros((2, 2), bool)
    if move:
        move_mask[0, 0, 0] = True
        move_mask[1, 1, 1] = True
    if build:
        build_mask[0, 1] = True
        build_mask[1, 0] = True
    return H.LG45ActorInputs(
        planes=jnp.asarray([feature], jnp.float32),
        history=jnp.zeros((1,), jnp.float32),
        move_mask8=jnp.asarray(move_mask),
        build_mask=jnp.asarray(build_mask),
        active=jnp.ones((2, 2), jnp.bool_),
    )


def _batch_inputs(features):
    rows = [_one_inputs(feature=float(feature)) for feature in features]
    return jax.tree.map(lambda *values: jnp.stack(values), *rows)


def _batch_teacher(outputs):
    return jax.tree.map(lambda *values: jnp.stack(values), *map(_teacher, outputs))


def test_config_roundtrip_is_strict_and_binds_accumulation_and_lr():
    config = D.DistillConfig(
        plan_samples=32,
        gradient_accumulation_steps=4,
        learning_rate=3.0e-4,
    )
    assert D.DistillConfig.from_dict(config.to_dict()) == config
    assert config.sha256 == D.identity_sha256(config.to_dict())
    legacy = config.to_dict()
    legacy["version"] = 0
    with pytest.raises(D.DistillContractError, match="format/version"):
        D.DistillConfig.from_dict(legacy)
    with pytest.raises(D.DistillContractError, match="physical microbatch"):
        dataclasses.replace(config, microbatch_size=2)


def test_production_partition_is_exact_and_merge_restores_structure():
    child = CR.abstract_parameters()
    named = tuple(CR.named_parameters(child))
    copied = tuple(name for name, _ in named if CR._v2_copy_permitted(name))
    fresh = tuple(name for name, _ in named if not CR._v2_copy_permitted(name))
    sizes = {name: int(value.size) for name, value in named}
    lineage = {
        "kind": "partial-initialization-not-resume",
        "optimizer_state": "reset-required",
        "copied_tensor_count": len(copied),
        "fresh_tensor_count": len(fresh),
        "copied_parameter_count": sum(sizes[name] for name in copied),
        "fresh_parameter_count": sum(sizes[name] for name in fresh),
        "total_parameter_count": sum(sizes.values()),
        "copied_names_sha256": D.identity_sha256(sorted(copied)),
        "fresh_names_sha256": D.identity_sha256(sorted(fresh)),
    }
    frozen, trainable, layout = D.partition_cell_region_parameters(
        child, lineage
    )
    assert len(frozen) == 185
    assert len(trainable) == 27
    assert layout.copied_parameter_count == 44_911_807
    assert layout.fresh_parameter_count == 982_960
    assert layout.total_parameter_count == 45_894_767
    restored = D.merge_parameter_partitions(
        frozen, trainable, D.parameter_template(child)
    )
    assert tuple(CR.named_parameters(restored)) == named
    ledger = D.persistent_memory_ledger(layout)
    assert ledger["compact_total_bytes"] == 195_374_616
    assert ledger["saved_bytes"] == 538_941_684
    assert ledger["teacher_cache_raw_bytes"] == 67_174_400
    assert D.production_parameter_layout() == layout


def test_identical_teacher_has_zero_loss_and_empty_heads_are_finite():
    config = D.DistillConfig(plan_samples=8, gradient_accumulation_steps=2)
    outputs = _outputs(
        move=np.arange(32, dtype=np.float32).reshape(8, 2, 2) / 10,
        build=np.arange(4, dtype=np.float32).reshape(2, 2),
        action_type=np.asarray([0.2, -0.3, 0.7], np.float32),
        value=np.asarray([-1.0, 0.0, 1.0, 2.0], np.float32),
    )
    loss = D.distill_loss_from_outputs(
        outputs, _teacher(outputs), _one_inputs(move=False, build=False), config
    )
    observed = np.asarray(jax.device_get(jax.tree.leaves(loss)))
    assert np.all(np.isfinite(observed))
    assert np.allclose(observed, 0.0, atol=1e-7)

    def objective(type_logits):
        candidate = outputs._replace(type_logits=type_logits)
        return D.distill_loss_from_outputs(
            candidate,
            _teacher(outputs),
            _one_inputs(move=False, build=False),
            config,
        ).total

    gradient = jax.grad(objective)(outputs.type_logits)
    assert np.all(np.isfinite(np.asarray(gradient)))


def test_illegal_logits_do_not_change_legality_aware_loss():
    config = D.DistillConfig(plan_samples=8, gradient_accumulation_steps=2)
    teacher = _outputs()
    changed_move = np.zeros((8, 2, 2), np.float32)
    changed_build = np.zeros((2, 2), np.float32)
    # The two legal entries in each conditional remain unchanged.
    changed_move[:, :, :] = 100.0
    changed_move[0, 0, 0] = 0.0
    changed_move[1, 1, 1] = 0.0
    changed_build[:, :] = -100.0
    changed_build[0, 1] = 0.0
    changed_build[1, 0] = 0.0
    student = _outputs(move=changed_move, build=changed_build)
    loss = D.distill_loss_from_outputs(
        student, _teacher(teacher), _one_inputs(), config
    )
    assert float(loss.total) == pytest.approx(0.0, abs=1e-7)


def _linear_forward(copied, trainable, inputs):
    del copied
    bias = trainable["bias"]
    feature = inputs.planes[0]
    return _outputs(
        move=jnp.zeros((8, 2, 2), jnp.float32),
        build=jnp.zeros((2, 2), jnp.float32),
        action_type=jnp.stack([bias * feature, -bias * feature, jnp.float32(0.0)]),
        value=jnp.asarray(
            [bias * feature, 0.0, -bias * feature, 0.0], jnp.float32
        ),
    )


def _small_state(config):
    return D.initialize_distill_state({"bias": jnp.float32(0.2)}, config)


def test_sequential_accumulation_matches_true_batch_mean_and_is_physical_b1():
    config = D.DistillConfig(
        plan_samples=16,
        gradient_accumulation_steps=4,
        learning_rate=1.0e-3,
    )
    features = jnp.asarray([0.5, 1.0, -0.5, 2.0], jnp.float32)
    inputs = _batch_inputs(features)
    targets = [
        _outputs(
            action_type=np.asarray([value, -value, 0.0], np.float32),
            value=np.asarray([value, 0.0, -value, 0.0], np.float32),
        )
        for value in (0.1, -0.2, 0.4, -0.3)
    ]
    teachers = _batch_teacher(targets)
    state = _small_state(config)
    observed_shapes = []

    def observed_forward(copied, trainable, one):
        observed_shapes.append(one.planes.shape)
        return _linear_forward(copied, trainable, one)

    next_state, diagnostics = D.train_step(
        state,
        {},
        inputs,
        teachers,
        config,
        student_forward=observed_forward,
    )
    assert observed_shapes and all(shape == (1,) for shape in observed_shapes)

    def mean_objective(params):
        losses = []
        for index in range(4):
            one_input = jax.tree.map(lambda value: value[index], inputs)
            one_teacher = jax.tree.map(lambda value: value[index], teachers)
            outputs = _linear_forward({}, params, one_input)
            losses.append(
                D.distill_loss_from_outputs(
                    outputs, one_teacher, one_input, config
                ).total
            )
        return sum(losses) / jnp.float32(4.0)

    gradient = jax.grad(mean_objective)(state.trainable_params)
    expected = L.adam_step(
        state.trainable_params,
        gradient,
        state.optimizer,
        jnp.float32(config.learning_rate),
        max_gradient_norm=config.gradient_clip,
    )
    np.testing.assert_array_equal(next_state.trainable_params["bias"], expected.params["bias"])
    np.testing.assert_array_equal(next_state.optimizer.first_moment["bias"], expected.optimizer.first_moment["bias"])
    assert int(next_state.step) == 1
    assert int(next_state.examples_seen) == 4
    assert int(next_state.sampler_cursor) == 4
    assert float(diagnostics.loss.total) == pytest.approx(float(mean_objective(state.trainable_params)), rel=1e-6)


def test_jitted_update_takes_copied_parameters_dynamically_and_never_updates_them():
    config = D.DistillConfig(plan_samples=8, gradient_accumulation_steps=2)
    inputs = _batch_inputs([1.0, 2.0])
    teachers = _batch_teacher([_outputs(), _outputs()])
    state = _small_state(config)
    copied = {"scale": jnp.float32(2.0)}

    def forward(frozen, trainable, one):
        scaled = {"bias": trainable["bias"] * frozen["scale"]}
        return _linear_forward({}, scaled, one)

    compiled = jax.jit(
        lambda current, frozen, batch, target: D.train_step(
            current,
            frozen,
            batch,
            target,
            config,
            student_forward=forward,
        )
    )
    before = np.asarray(copied["scale"]).copy()
    next_state, _ = compiled(state, copied, inputs, teachers)
    np.testing.assert_array_equal(copied["scale"], before)
    assert set(next_state.trainable_params) == {"bias"}
    assert set(next_state.optimizer.first_moment) == {"bias"}


def _minimal_contract():
    return K.bind_run_contract(
        {
            "format": K.RUN_CONTRACT_FORMAT,
            "version": K.RUN_CONTRACT_VERSION,
            "purpose": "cell-region-distill-test",
        }
    )


def _tree_arrays(tree):
    return [np.asarray(jax.device_get(value)) for value in jax.tree.leaves(tree)]


def test_exact_resume_and_generation_rotation_are_identical(tmp_path):
    config = D.DistillConfig(plan_samples=16, gradient_accumulation_steps=2)
    inputs = _batch_inputs([1.0, 2.0])
    teachers = _batch_teacher([_outputs(), _outputs()])

    def update(state):
        return D.train_step(
            state, {}, inputs, teachers, config, student_forward=_linear_forward
        )[0]

    initial = _small_state(config)
    uninterrupted = update(update(initial))
    interrupted = update(initial)
    contract = _minimal_contract()
    first = D.save_generation_checkpoint(
        tmp_path,
        interrupted,
        contract,
        generation=0,
        metadata={"step": 1},
    )
    loaded, loaded_contract, metadata, rolling = D.load_generation_checkpoint(
        tmp_path, expected_contract_sha256=contract["contract_sha256"]
    )
    assert first.slot == rolling.slot == 0
    assert loaded_contract == contract
    assert metadata["step"] == 1
    resumed = update(loaded)
    for left, right in zip(
        _tree_arrays(uninterrupted), _tree_arrays(resumed), strict=True
    ):
        np.testing.assert_array_equal(left, right)
    second = D.save_generation_checkpoint(
        tmp_path,
        resumed,
        contract,
        generation=1,
        metadata={"step": 2},
    )
    assert second.slot == 1


def test_cli_resume_requires_authenticated_slot_and_generation_metadata():
    expected = {"step": 7, "examples_seen": 56}
    rolling = SimpleNamespace(slot=1, generation=3)
    metadata = {
        **expected,
        "rolling_slot": rolling.slot,
        "save_generation": rolling.generation,
    }
    CLI._validate_loaded_generation_metadata(metadata, expected, rolling, D)

    for name in ("rolling_slot", "save_generation"):
        changed = dict(metadata)
        changed[name] += 1
        with pytest.raises(
            D.DistillContractError, match="resume checkpoint metadata differs"
        ):
            CLI._validate_loaded_generation_metadata(
                changed, expected, rolling, D
            )


def _parent_identity():
    return {
        "format": "generals-bots.lg45-experimental-pilot-parent",
        "version": 1,
        "checkpoint_sha256": "1" * 64,
        "run_contract_sha256": "2" * 64,
        "config_sha256": "3" * 64,
        "source_sha256": "4" * 64,
        "data_sha256": "5" * 64,
        "checkpoint_step": 32768,
        "parameter_count": 45_933_583,
        "weight_abi_version": 2,
        "mutation_allowed": False,
    }


def _input_cache(samples=4):
    return {
        "mode": "shared-read-only",
        "path": "/sealed/input",
        "manifest_sha256": "6" * 64,
        "contract_sha256": "7" * 64,
        "payload_sha256": "8" * 64,
        "epoch": 0,
        "plan_sha256": "9" * 64,
        "samples": samples,
        "shard_size": 2,
        "materializer_source_sha256": "4" * 64,
        "writes_allowed": False,
    }


def _teacher_rows(start, count):
    row = np.arange(start, start + count, dtype=np.float32)
    return D.TeacherBatch(
        jnp.asarray(np.broadcast_to(row[:, None, None, None], (count, 8, 21, 21)).copy()),
        jnp.asarray(np.broadcast_to(row[:, None, None], (count, 21, 21)).copy()),
        jnp.asarray(np.broadcast_to(row[:, None], (count, 3)).copy()),
        jnp.asarray(np.broadcast_to(row[:, None], (count, 128)).copy()),
    )


def test_teacher_cache_is_row_aligned_atomic_reopened_and_tamper_closed(tmp_path):
    source = {"source_sha256": "a" * 64}
    contract = D.teacher_cache_contract(
        parent=_parent_identity(),
        input_cache=_input_cache(),
        source=source,
        samples=4,
        shard_size=2,
    )
    cache, claim, completion = D.build_teacher_cache(
        tmp_path / "teacher",
        contract,
        _teacher_rows,
        owner={"purpose": "unit-test", "pid": 1},
    )
    assert claim["claim_sha256"] == completion["claim_sha256"]
    assert len(cache.manifest["shards"]) == 2
    observed = cache.batch(1, 3)
    np.testing.assert_array_equal(
        np.asarray(observed.type_logits[:, 0]), np.asarray([1.0, 2.0, 3.0])
    )
    reopened = D.revalidate_teacher_cache_identity(cache.identity)
    assert reopened.identity == cache.identity
    with pytest.raises(FileExistsError, match="not fresh"):
        D.build_teacher_cache(
            tmp_path / "teacher",
            contract,
            _teacher_rows,
            owner={"purpose": "racer"},
        )
    (tmp_path / "teacher" / "unexpected").write_text("tamper")
    with pytest.raises(D.DistillContractError, match="unexpected entries"):
        D.TeacherCache.open(
            tmp_path / "teacher",
            expected_contract_sha256=contract["contract_sha256"],
        )


def test_teacher_cache_completion_seal_is_required_and_authenticated(tmp_path):
    contract = D.teacher_cache_contract(
        parent=_parent_identity(),
        input_cache=_input_cache(),
        source={"source_sha256": "a" * 64},
        samples=4,
        shard_size=2,
    )
    cache, claim, completion = D.build_teacher_cache(
        tmp_path / "sealed",
        contract,
        _teacher_rows,
        owner={"purpose": "seal-test"},
    )
    lock = Path(claim["lock_path"])
    changed = dict(completion)
    changed["claim_sha256"] = "0" * 64
    (lock / "complete.json").write_bytes(D.canonical_json(changed) + b"\n")
    with pytest.raises(D.DistillContractError, match="completion identity"):
        D.revalidate_teacher_cache_identity(cache.identity)


def test_teacher_manifest_duplicate_keys_fail_closed(tmp_path):
    root = tmp_path / "duplicate"
    root.mkdir()
    (root / "manifest.json").write_bytes(
        b'{"format":"x","format":"y"}\n'
    )
    with pytest.raises(D.DistillContractError, match="unreadable"):
        D.TeacherCache.open(
            root, expected_contract_sha256="f" * 64
        )


def test_cache_boundary_rejects_end_or_cross_and_allows_strict_prefix():
    config = D.DistillConfig(plan_samples=32, gradient_accumulation_steps=8)
    summary = {"sampler_epoch": 0, "sampler_cursor": 8}
    assert D.validate_cache_window(summary, config, 2) == 24
    with pytest.raises(D.DistillContractError, match="boundary"):
        D.validate_cache_window(summary, config, 3)
    with pytest.raises(D.DistillContractError, match="boundary"):
        D.validate_cache_window({"sampler_epoch": 1, "sampler_cursor": 0}, config, 1)


def test_run_contract_binds_parent_caches_source_layout_and_handoff_semantics():
    config = D.DistillConfig(plan_samples=4, gradient_accumulation_steps=2)
    layout = D.production_parameter_layout()
    semantic = "b" * 64
    lineage = {
        "parent_sha256": _parent_identity()["checkpoint_sha256"],
        "optimizer_state": "reset-required",
        "child_semantic_sha256": semantic,
        **{
            key: layout.to_dict()[key]
            for key in (
                "copied_names_sha256",
                "fresh_names_sha256",
                "copied_tensor_count",
                "fresh_tensor_count",
                "copied_parameter_count",
                "fresh_parameter_count",
                "total_parameter_count",
            )
        },
    }
    teacher_identity = {
        "format": f"{D.TEACHER_CACHE_FORMAT}-identity",
        "version": 1,
        "path": "/sealed/teacher",
        "manifest_sha256": "c" * 64,
        "contract_sha256": "d" * 64,
        "payload_sha256": "e" * 64,
        "samples": 4,
        "shard_size": 2,
        "parent_checkpoint_sha256": _parent_identity()["checkpoint_sha256"],
        "input_cache_payload_sha256": _input_cache()["payload_sha256"],
        "writes_allowed": False,
    }
    model = {
        "architecture": "cell-region-k32",
        "semantic_sha256": semantic,
        "parameter_count": D.TOTAL_PARAMETER_COUNT,
    }
    contract = D.build_run_contract(
        config=config,
        parent=_parent_identity(),
        model=model,
        data={"sealed": True},
        input_cache=_input_cache(),
        teacher_cache=teacher_identity,
        source={"source_sha256": "f" * 64},
        runtime={"backend": "cpu"},
        initialization_lineage=lineage,
        parameter_layout=layout,
    )
    assert K.validate_run_contract(contract) == contract
    stage = contract["distillation"]
    assert stage["teacher_forward_during_update"] is False
    assert stage["trainable_scope"] == "fresh-27-tensors-only"
    assert stage["checkpoint_scope"] == "fresh-params-and-fresh-adam-only"
    assert "reset-supervised-adam" in stage["handoff"]
    wrong_teacher = dict(teacher_identity)
    wrong_teacher["input_cache_payload_sha256"] = "0" * 64
    with pytest.raises(D.DistillContractError, match="cache lineage"):
        D.build_run_contract(
            config=config,
            parent=_parent_identity(),
            model=model,
            data={"sealed": True},
            input_cache=_input_cache(),
            teacher_cache=wrong_teacher,
            source={"source_sha256": "f" * 64},
            runtime={"backend": "cpu"},
            initialization_lineage=lineage,
            parameter_layout=layout,
        )


def test_cli_source_identity_covers_new_code_and_parser_requires_subcommand():
    source = CLI.source_identity()
    assert source["format"] == CLI.SOURCE_FORMAT
    assert set(source["files"]) == set(CLI.SOURCE_FILES)
    body = dict(source)
    declared = body.pop("source_sha256")
    assert CLI._identity_sha256(body) == declared
    with pytest.raises(SystemExit):
        CLI.build_parser().parse_args([])
