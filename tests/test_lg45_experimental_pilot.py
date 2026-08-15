from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from scripts import lg45_train_experimental_pilot as RUNNER
from training import policy as POLICY
from training.lg45 import adaptive_role_network as AR
from training.lg45 import bc as BC
from training.lg45 import bc_v2 as V2
from training.lg45 import bc_v2_fork as F
from training.lg45 import cell_region_network as CR
from training.lg45 import experimental_pilot as P
from training.lg45 import network as V2_NETWORK
from training.lg45.adaptive_role_spec import AdaptiveRoleSpec
from training.lg45.cell_region_spec import CELL_REGION_K32_SPEC
from training.lg45.history import LG45ActorInputs
from training.lg45.replay import BCBatch
from training.lg45.spec import DEFAULT_SPEC
from training.run4 import learner as L


def _tiny_v2_spec(*, local_decoder_blocks: int = 3):
    return dataclasses.replace(
        DEFAULT_SPEC,
        local_width=8,
        local_expansion=12,
        local_kernel=3,
        local_encoder_blocks=1,
        local_decoder_blocks=local_decoder_blocks,
        model_width=8,
        attention_heads=1,
        global_ffn=12,
        history_hidden=4,
        direction_width=4,
        edge_hidden=6,
        build_hidden=5,
        type_hidden=7,
        value_bins=5,
    )


def _tiny_adaptive_spec():
    return AdaptiveRoleSpec(base=_tiny_v2_spec())


def _tiny_cell_spec():
    return dataclasses.replace(
        CELL_REGION_K32_SPEC,
        local_width=8,
        local_expansion=12,
        local_kernel=3,
        local_encoder_blocks=1,
        local_decoder_blocks=6,
        model_width=8,
        attention_heads=1,
        global_ffn=12,
        history_hidden=4,
        direction_width=4,
        edge_hidden=6,
        build_hidden=5,
        type_hidden=7,
        value_bins=5,
    )


def _inputs(*, key=jax.random.PRNGKey(91), empty: bool = False):
    rows = jnp.arange(21)[:, None]
    columns = jnp.arange(21)[None, :]
    active = jnp.zeros((21, 21), jnp.bool_) if empty else (
        (rows < 17) & (columns < 15)
    )
    return LG45ActorInputs(
        planes=jax.random.normal(key, (57, 21, 21), dtype=jnp.float32),
        history=jnp.linspace(-1.0, 1.0, 4800, dtype=jnp.float32).reshape(
            2, 2400
        ),
        move_mask8=jnp.broadcast_to(active, (8, 21, 21)),
        build_mask=active,
        active=active,
    )


def _batch(*, empty: bool = False):
    inputs = jax.tree.map(lambda value: value[None, ...], _inputs(empty=empty))
    return BCBatch(
        inputs=inputs,
        actions=jnp.asarray(
            [[POLICY.ENGINE_KIND_PASS, 0, 0, 0, 0]], jnp.int32
        ),
        outcomes=jnp.asarray([0.25], jnp.float32),
        phases=jnp.asarray([1], jnp.int32),
        is_build=jnp.asarray([False], jnp.bool_),
        record_indices=jnp.asarray([7], jnp.int32),
        ticks=jnp.asarray([13], jnp.int32),
    )


def _repeat_batch(count: int, *, empty: bool = False):
    return jax.tree.map(
        lambda value: jnp.repeat(value, count, axis=0),
        _batch(empty=empty),
    )


def _parent():
    return P.ImmutableV2Parent(
        checkpoint_sha256="a" * 64,
        run_contract_sha256="b" * 64,
        config_sha256="c" * 64,
        source_sha256="d" * 64,
        data_sha256="e" * 64,
        checkpoint_step=321,
    )


def _config(architecture: str, spec, **overrides):
    if architecture == "patch49-reset":
        semantic_sha256 = P.patch49_reset_semantic_manifest(spec)[
            "semantic_sha256"
        ]
    else:
        network = AR if architecture == "adaptive-role" else CR
        semantic_sha256 = network.semantic_manifest(spec)["semantic_sha256"]
    learning_rate = overrides.get("learning_rate", 1.0e-4)
    values = {
        "architecture": architecture,
        "architecture_semantic_sha256": semantic_sha256,
        "architecture_config_sha256": "f" * 64,
        "objective": V2.BCV2Config(
            batch_size=1,
            plan_samples=4096,
            learning_rate=learning_rate,
            build_decision_coefficient=0.0,
            build_positive_weight=1.0,
        ),
        "initialization_seed": 17,
        "d4_coefficient_start": 0.0,
        "d4_coefficient_end": 0.1,
        "d4_ramp_updates": 4,
    }
    values.update(overrides)
    return P.PilotConfig(**values)


def _tree_equal(left, right):
    assert jax.tree.structure(left) == jax.tree.structure(right)
    for a, b in zip(jax.tree.leaves(left), jax.tree.leaves(right), strict=True):
        np.testing.assert_array_equal(a, b)


def test_canonical_architecture_identities_and_exact_full_transplant_ledgers():
    patch_manifest = P.patch49_reset_semantic_manifest()
    patch = P.architecture_identity(
        "patch49-reset",
        expected_semantic_sha256=patch_manifest["semantic_sha256"],
    )
    adaptive = P.architecture_identity(
        "adaptive-role",
        expected_semantic_sha256=(
            "692d426b08ebafd19a93e4edfd49aabc2eaa11eef704569049806cb019f43e69"
        ),
    )
    cell = P.architecture_identity(
        "cell-region-k32",
        expected_semantic_sha256=(
            "1c020fbeb237ecfa43de8442bae8581cce4a12700c3e062565b20bfabfb79925"
        ),
    )
    assert patch["parameter_count"] == 45_933_583
    assert patch["mac_count"] == 3_326_498_112
    assert patch["config_sha256"] == P.PATCH49_MODEL_CONFIG_SHA256
    assert patch_manifest["tensor_count"] == 192
    assert adaptive["parameter_count"] == 46_034_195
    assert cell["parameter_count"] == 45_894_767

    abstract_v2 = jax.eval_shape(
        lambda key: V2_NETWORK.init_actor(key, DEFAULT_SPEC),
        jax.random.PRNGKey(0),
    )
    assert P.partial_initialization_ledger_from_v2(
        abstract_v2, "patch49-reset"
    ) == {
        "copied_tensor_count": 192,
        "fresh_tensor_count": 0,
        "copied_parameter_count": 45_933_583,
        "fresh_parameter_count": 0,
        "total_parameter_count": 45_933_583,
    }
    assert P.partial_initialization_ledger_from_v2(
        abstract_v2, "adaptive-role"
    ) == {
        "copied_tensor_count": 192,
        "fresh_tensor_count": 6,
        "copied_parameter_count": 45_933_583,
        "fresh_parameter_count": 100_612,
        "total_parameter_count": 46_034_195,
    }
    assert P.partial_initialization_ledger_from_v2(
        abstract_v2, "cell-region-k32"
    ) == {
        "copied_tensor_count": 185,
        "fresh_tensor_count": 27,
        "copied_parameter_count": 44_911_807,
        "fresh_parameter_count": 982_960,
        "total_parameter_count": 45_894_767,
    }


def test_config_roundtrip_dynamic_d4_and_zero_default_region_auxiliary():
    spec = _tiny_cell_spec()
    config = _config("cell-region-k32", spec)
    assert P.PilotConfig.from_dict(config.to_dict()) == config
    np.testing.assert_allclose(
        jax.vmap(lambda step: P.dynamic_d4_coefficient(config, step))(
            jnp.asarray([0, 2, 4, 9], jnp.int32)
        ),
        jnp.asarray([0.0, 0.05, 0.1, 0.1], jnp.float32),
    )
    assert config.objective.batch_size == 1
    assert config.gradient_accumulation_steps == 1
    assert config.learning_rate == config.objective.learning_rate == 1.0e-4
    assert config.objective.active_depth == 3
    assert config.objective.plan_samples == 4096
    assert config.objective.build_decision_coefficient == 0.0
    assert config.objective.build_positive_weight == 1.0
    assert config.objective.paired_supervision is True
    assert config.objective.paired_d4_coefficient == 0.0
    assert config.region_load_balance_coefficient == 0.0
    assert config.to_dict()["version"] == 2
    legacy = config.to_dict()
    legacy["version"] = 1
    legacy.pop("gradient_accumulation_steps")
    legacy.pop("learning_rate")
    with pytest.raises(P.PilotContractError, match="fields mismatch"):
        P.PilotConfig.from_dict(legacy)
    with pytest.raises(P.PilotContractError, match="positive divisor"):
        _config(
            "cell-region-k32",
            spec,
            gradient_accumulation_steps=3,
        )
    mismatched_rate = config.to_dict()
    mismatched_rate["learning_rate"] = 1.0e-5
    with pytest.raises(P.PilotContractError, match="learning rates must match"):
        P.PilotConfig.from_dict(mismatched_rate)
    with pytest.raises(P.PilotContractError, match="require cell-region"):
        _config(
            "adaptive-role",
            _tiny_adaptive_spec(),
            region_load_balance_coefficient=0.01,
        )


@pytest.mark.parametrize(
    ("architecture", "spec"),
    (
        ("patch49-reset", _tiny_v2_spec()),
        ("adaptive-role", _tiny_adaptive_spec()),
        ("cell-region-k32", _tiny_cell_spec()),
    ),
)
def test_initialization_resets_optimizer_clocks_and_keeps_full_tree(
    architecture, spec
):
    v2 = V2_NETWORK.init_actor(jax.random.PRNGKey(1), _tiny_v2_spec())
    config = _config(architecture, spec)
    state, lineage = P.initialize_child_from_v2(
        v2, config, _parent(), spec_override=spec
    )
    summary = P.validate_child_state(
        state, config, spec_override=spec
    )
    assert len(state.params["global_blocks"]) == 11
    assert summary["step"] == summary["examples_seen"] == 0
    assert int(state.optimizer.count) == 0
    assert lineage["kind"] == P.initialization_kind(architecture)
    ledger = P.partial_initialization_ledger_from_v2(
        v2, architecture, spec_override=spec
    )
    assert {key: lineage[key] for key in ledger} == ledger
    assert all(
        np.count_nonzero(np.asarray(value)) == 0
        for value in jax.tree.leaves(state.optimizer.first_moment)
    )
    np.testing.assert_array_equal(
        state.rng_key,
        jax.random.fold_in(
            jax.random.PRNGKey(config.initialization_seed),
            jnp.uint32(0x50494C54),
        ),
    )
    if architecture == "patch49-reset":
        _tree_equal(state.params, v2)
        assert ledger["copied_tensor_count"] == len(
            V2_NETWORK.named_parameters(v2)
        )
        assert ledger["fresh_tensor_count"] == 0
    if architecture == "cell-region-k32":
        for block in state.params["local_decoder"][3:]:
            np.testing.assert_array_equal(
                block["layer_scale"], jnp.zeros_like(block["layer_scale"])
            )


def test_patch49_step0_actor_is_bit_identical_and_has_no_region_auxiliary():
    spec = _tiny_v2_spec()
    parent_params = V2_NETWORK.init_actor(jax.random.PRNGKey(19), spec)
    config = _config("patch49-reset", spec)
    state, lineage = P.initialize_child_from_v2(
        parent_params, config, _parent(), spec_override=spec
    )
    _tree_equal(state.params, parent_params)
    inputs = _inputs()
    parent_outputs = V2_NETWORK.actor_forward(
        parent_params,
        inputs,
        spec,
        active_depth=3,
        compute_dtype=jnp.bfloat16,
    )
    child_outputs = V2_NETWORK.actor_forward(
        state.params,
        inputs,
        spec,
        active_depth=3,
        compute_dtype=jnp.bfloat16,
    )
    _tree_equal(parent_outputs, child_outputs)
    loss, auxiliary, health = P.batch_loss(
        state.params,
        _batch(),
        jnp.asarray([3], jnp.int32),
        config,
        paired_d4_coefficient=jnp.float32(0.1),
        spec_override=spec,
    )
    assert np.isfinite(float(loss.total))
    assert all(float(value) == 0.0 for value in auxiliary)
    assert int(health["base_patch49_reset_control"]) == 1
    assert int(health["paired_patch49_reset_control"]) == 1
    assert lineage["step_zero_actor_equivalence"] == (
        "bit-identical-parameters"
    )


def test_accumulated_step_matches_explicit_mean_of_eight_b1_gradients():
    spec = _tiny_v2_spec()
    config = _config(
        "patch49-reset",
        spec,
        gradient_accumulation_steps=8,
        learning_rate=1.0e-5,
    )
    parent_params = V2_NETWORK.init_actor(jax.random.PRNGKey(29), spec)
    initial, _ = P.initialize_child_from_v2(
        parent_params, config, _parent(), spec_override=spec
    )
    batch = _repeat_batch(8)
    symmetry_key = jax.random.fold_in(initial.rng_key, jnp.uint32(0x4434))
    selectors = jax.random.randint(
        symmetry_key, (8,), minval=1, maxval=8, dtype=jnp.int32
    )
    coefficient = P.dynamic_d4_coefficient(config, initial.step)

    def single_objective(params, index):
        one = jax.tree.map(
            lambda value: jax.lax.dynamic_slice_in_dim(
                value, index, 1, axis=0
            ),
            batch,
        )
        one_selector = jax.lax.dynamic_slice_in_dim(
            selectors, index, 1, axis=0
        )
        loss, auxiliary, _ = P.batch_loss(
            params,
            one,
            one_selector,
            config,
            paired_d4_coefficient=coefficient,
            spec_override=spec,
        )
        return loss.total + auxiliary.total

    compiled_loss = jax.jit(single_objective)
    compiled_gradient = jax.jit(jax.grad(single_objective))
    reference_losses = [
        compiled_loss(initial.params, jnp.int32(index)) for index in range(8)
    ]
    reference_gradients = compiled_gradient(initial.params, jnp.int32(0))
    for index in range(1, 8):
        one_gradient = compiled_gradient(initial.params, jnp.int32(index))
        reference_gradients = jax.tree.map(
            lambda left, right: left + right,
            reference_gradients,
            one_gradient,
        )
    reference_gradients = jax.tree.map(
        lambda value: value / jnp.float32(8), reference_gradients
    )
    reference_update = L.adam_step(
        initial.params,
        reference_gradients,
        initial.optimizer,
        jnp.float32(config.learning_rate),
        max_gradient_norm=config.objective.gradient_clip,
    )
    updated, diagnostics = P.train_step(
        initial,
        batch,
        config,
        paired_d4_coefficient=coefficient,
        spec_override=spec,
    )
    updated = P.advance_sampler(updated, config)
    for observed, expected in zip(
        jax.tree.leaves(updated.params),
        jax.tree.leaves(reference_update.params),
        strict=True,
    ):
        np.testing.assert_allclose(observed, expected, rtol=5e-5, atol=2e-5)
    for observed, expected in zip(
        jax.tree.leaves(updated.optimizer),
        jax.tree.leaves(reference_update.optimizer),
        strict=True,
    ):
        np.testing.assert_allclose(observed, expected, rtol=5e-5, atol=2e-5)
    np.testing.assert_allclose(
        diagnostics.loss.total,
        jnp.mean(jnp.stack(reference_losses), dtype=jnp.float32),
        rtol=1e-4,
        atol=1e-4,
    )
    np.testing.assert_allclose(
        diagnostics.gradient_norm,
        reference_update.gradient_norm,
        rtol=3e-4,
        atol=1e-4,
    )
    summary = P.validate_child_state(updated, config, spec_override=spec)
    assert summary == {
        "step": 1,
        "examples_seen": 8,
        "sampler_epoch": 0,
        "sampler_cursor": 8,
        "optimizer_step": 1,
        "gradient_accumulation_steps": 8,
        "parameter_count": spec.parameter_count(),
    }
    metrics = P.diagnostics_metrics(diagnostics, config)
    assert metrics["microbatch_size"] == 1
    assert metrics["gradient_accumulation_steps"] == 8
    assert metrics["effective_batch_size"] == 8
    assert metrics["base_illegal_count"] == 0
    assert metrics["paired_illegal_count"] == 0


def test_all_three_arms_share_matched_child_objective_data_seed_contract():
    parent_config = BC.BCConfig(
        full_blocks=11,
        active_depth=3,
        batch_size=32,
        plan_samples=65536,
        seed=20260814,
    )
    configs = []
    for architecture, digit in (
        ("patch49-reset", "1"),
        ("adaptive-role", "3"),
        ("cell-region-k32", "5"),
    ):
        configs.append(
            P.make_pilot_config(
                parent_config,
                {
                    "architecture": architecture,
                    "semantic_sha256": digit * 64,
                    "config_sha256": str(int(digit) + 1) * 64,
                },
                initialization_seed=20260813,
                d4_coefficient_start=0.0,
                d4_coefficient_end=0.1,
                d4_ramp_updates=100,
            )
        )
    assert len({P.identity_sha256(c.objective.to_dict()) for c in configs}) == 1
    assert {c.objective.plan_samples for c in configs} == {4096}
    assert {c.objective.seed for c in configs} == {parent_config.seed}
    assert {c.initialization_seed for c in configs} == {20260813}
    assert {c.objective.build_decision_coefficient for c in configs} == {0.0}
    assert {c.objective.build_positive_weight for c in configs} == {1.0}
    assert {c.objective.paired_supervision for c in configs} == {True}
    assert {c.objective.paired_d4_coefficient for c in configs} == {0.0}


def test_historical_build_aux_objective_remains_parseable():
    current = _config("adaptive-role", _tiny_adaptive_spec())
    historical = dataclasses.replace(
        current,
        objective=dataclasses.replace(
            current.objective,
            build_decision_coefficient=0.25,
            build_positive_weight=32.0,
        ),
    )
    parsed = P.PilotConfig.from_dict(historical.to_dict())
    assert parsed == historical
    assert parsed.objective.build_decision_coefficient == 0.25
    assert parsed.objective.build_positive_weight == 32.0


def _region_diagnostics_from_logits(logits, *, active_cells: int):
    assignment = jax.nn.softmax(logits, axis=-1)
    if active_cells == 0:
        assignment = jnp.zeros_like(assignment)
    counts = jnp.sum(assignment, axis=1)
    batch, _, regions = assignment.shape
    return CR.CellRegionDiagnostics(
        assignment=assignment.reshape(batch, 2, 2, regions),
        counts=counts,
        centroids=jnp.zeros((batch, regions, 2), jnp.float32),
        mean=jnp.zeros((batch, regions, 8), jnp.float32),
        smoothmax=jnp.zeros((batch, regions, 8), jnp.float32),
        active_count=jnp.full((batch,), active_cells, jnp.float32),
    )


def test_region_auxiliary_is_finite_empty_and_has_nonzero_assignment_gradient():
    spec = _tiny_cell_spec()
    config = _config(
        "cell-region-k32", spec, region_load_balance_coefficient=0.01
    )
    empty = _region_diagnostics_from_logits(
        jnp.zeros((1, 4, 32), jnp.float32), active_cells=0
    )
    empty_loss = P.region_auxiliary_loss(empty, config)
    assert all(np.isfinite(float(value)) for value in empty_loss)
    assert float(empty_loss.total) == 0.0

    logits = jnp.linspace(-2.0, 2.0, 128, dtype=jnp.float32).reshape(
        1, 4, 32
    )

    def objective(value):
        diagnostics = _region_diagnostics_from_logits(value, active_cells=4)
        return P.region_auxiliary_loss(diagnostics, config).total

    gradient = jax.grad(objective)(logits)
    assert np.isfinite(np.asarray(gradient)).all()
    assert float(jnp.linalg.norm(gradient)) > 0.0


def test_cell_zero_aux_task_gradient_nonzero_and_empty_snapshot_finite():
    spec = _tiny_cell_spec()
    config = _config("cell-region-k32", spec)
    params = CR.init_actor(jax.random.PRNGKey(3), spec)
    batch = _batch()

    def objective(assignment_parameters):
        candidate = dict(params)
        candidate["region_assignment"] = assignment_parameters
        loss, auxiliary, _ = P.batch_loss(
            candidate,
            batch,
            jnp.asarray([1], jnp.int32),
            config,
            paired_d4_coefficient=jnp.float32(0.0),
            spec_override=spec,
        )
        return loss.total + auxiliary.total

    gradient = jax.grad(objective)(params["region_assignment"])
    norm = jnp.sqrt(
        sum(jnp.sum(jnp.square(value)) for value in jax.tree.leaves(gradient))
    )
    assert np.isfinite(float(norm)) and float(norm) > 0.0

    empty_inputs = jax.tree.map(lambda value: value[None, ...], _inputs(empty=True))
    snapshot = P.architecture_health_snapshot(
        params, empty_inputs, config, spec_override=spec
    )
    assert all(np.isfinite(float(value)) for value in snapshot.values())
    assert snapshot["region_hard_occupied_mean"] == 0.0
    assert snapshot["region_hard_connected_components_mean"] == 0.0


def test_exact_hard_connected_components_detect_fragmentation():
    labels = np.asarray(
        [[0, 1, 0], [0, 1, 0], [2, 2, 2]], dtype=np.int32
    )
    assignment = jax.nn.one_hot(labels, 32, dtype=jnp.float32)[None, ...]
    metrics = P.hard_region_component_metrics(
        assignment, jnp.ones((1, 3, 3), jnp.bool_)
    )
    assert metrics == {
        "region_hard_occupied_mean": 3.0,
        "region_hard_connected_components_mean": 4.0,
        "region_hard_components_per_occupied": 4.0 / 3.0,
        "region_hard_max_components": 2,
        "region_hard_fragmented_count": 1,
    }


def test_accumulated_health_snapshot_never_forwards_more_than_b1(monkeypatch):
    spec = _tiny_v2_spec()
    config = _config(
        "patch49-reset",
        spec,
        gradient_accumulation_steps=8,
        learning_rate=1.0e-5,
    )
    seen = []

    def fake_snapshot(params, inputs, observed_config, *, spec_override=None):
        del params, spec_override
        assert observed_config is config
        assert all(value.shape[0] == 1 for value in jax.tree.leaves(inputs))
        index = len(seen)
        seen.append(index)
        return {
            "snapshot_patch49_reset_control": 1,
            "snapshot_probe_mean": float(index),
            "snapshot_probe_min": float(index),
            "snapshot_probe_max": float(index),
            "snapshot_probe_count": 1,
        }

    monkeypatch.setattr(P, "architecture_health_snapshot", fake_snapshot)
    result = P.accumulated_architecture_health_snapshot(
        None, _repeat_batch(8).inputs, config, spec_override=spec
    )
    assert seen == list(range(8))
    assert result == {
        "snapshot_patch49_reset_control": 1,
        "snapshot_probe_mean": 3.5,
        "snapshot_probe_min": 0.0,
        "snapshot_probe_max": 7.0,
        "snapshot_probe_count": 8,
    }


def test_accumulated_diagnostics_use_conditional_count_weighting():
    def branch(move, move_count, build, build_count, move_accuracy):
        return BC.BCLoss(
            total=jnp.float32(move + build),
            type=jnp.float32(1.0),
            move=jnp.float32(move),
            build=jnp.float32(build),
            value=jnp.float32(2.0),
            type_accuracy=jnp.float32(0.5),
            move_accuracy=jnp.float32(move_accuracy),
            build_accuracy=jnp.float32(0.0),
            move_count=jnp.int32(move_count),
            build_count=jnp.int32(build_count),
            pass_count=jnp.int32(0),
            illegal_count=jnp.int32(0),
        )

    def loss(move, move_count, build_decision, eligible, accuracy):
        base = branch(move, move_count, 0.0, 0, accuracy)
        paired = branch(move + 2.0, move_count, 0.0, 0, accuracy)
        consistency = V2.ConsistencyLoss(
            total=jnp.float32(move),
            type=jnp.float32(0.25),
            move=jnp.float32(move),
            build=jnp.float32(0.0),
            value=jnp.float32(0.5),
            move_count=jnp.int32(move_count),
            build_count=jnp.int32(0),
        )
        return V2.BCV2Loss(
            total=jnp.float32(10.0 + move),
            supervised=jnp.float32(5.0 + move),
            build_decision=jnp.float32(build_decision),
            build_decision_count=jnp.int32(eligible),
            consistency=consistency,
            base=base,
            paired=paired,
        )

    first = loss(8.0, 1, 4.0, 1, 1.0)
    second = loss(0.0, 0, 0.0, 0, 0.0)
    loss_sum = P._sum_tree(first, second)
    weighted = P._sum_tree(
        P._weighted_loss_sums(first), P._weighted_loss_sums(second)
    )
    result = P._finalize_accumulated_loss(loss_sum, weighted, 2)
    assert float(result.total) == 14.0
    assert int(result.base.move_count) == 1
    assert float(result.base.move) == 8.0
    assert float(result.base.move_accuracy) == 1.0
    assert float(result.paired.move) == 10.0
    assert float(result.build_decision) == 4.0
    assert float(result.consistency.move) == 8.0


def _advance(state, batch, config, spec):
    coefficient = P.dynamic_d4_coefficient(config, state.step)
    state, diagnostics = P.train_step(
        state,
        batch,
        config,
        paired_d4_coefficient=coefficient,
        spec_override=spec,
    )
    return P.advance_sampler(state, config), diagnostics


@pytest.mark.parametrize(
    ("architecture_name", "spec"),
    (
        ("patch49-reset", _tiny_v2_spec()),
        ("adaptive-role", _tiny_adaptive_spec()),
    ),
)
def test_generation_two_slot_resume_is_bit_exact(
    tmp_path, architecture_name, spec
):
    config = _config(
        architecture_name,
        spec,
        gradient_accumulation_steps=2,
        learning_rate=1.0e-5,
    )
    parent = _parent()
    v2 = V2_NETWORK.init_actor(jax.random.PRNGKey(4), _tiny_v2_spec())
    initial, lineage = P.initialize_child_from_v2(
        v2, config, parent, spec_override=spec
    )
    architecture = {
        "architecture": architecture_name,
        "semantic_sha256": config.architecture_semantic_sha256,
        "config_sha256": config.architecture_config_sha256,
        "parameter_count": spec.parameter_count(),
        "mac_count": spec.mac_count(),
    }
    contract = P.build_run_contract(
        config=config,
        architecture=architecture,
        parent=parent,
        data_attestation={"test": "authenticated"},
        epoch_plan={"epoch": 0, "samples": 4096, "sha256": "1" * 64},
        shared_cache=None,
        source={"source_sha256": "2" * 64},
        runtime={"platform": "cpu"},
        initialization_lineage=lineage,
    )
    batch = _repeat_batch(2)
    uninterrupted, _ = _advance(initial, batch, config, spec)
    uninterrupted, _ = _advance(uninterrupted, batch, config, spec)

    first, first_diagnostics = _advance(initial, batch, config, spec)
    first_summary = P.validate_child_state(
        first, config, spec_override=spec
    )
    rolling = P.save_generation_checkpoint(
        tmp_path,
        first,
        contract,
        generation=1,
        metadata=P.checkpoint_metadata(
            first_summary,
            epoch_plan_sha256="1" * 64,
            architecture_semantic_sha256=config.architecture_semantic_sha256,
            parent_checkpoint_sha256=parent.checkpoint_sha256,
            shared_cache=None,
        ),
    )
    assert rolling.slot == 1
    loaded, loaded_contract, metadata, observed = (
        P.load_generation_checkpoint(
            tmp_path,
            expected_contract_sha256=contract["contract_sha256"],
        )
    )
    assert loaded_contract == contract
    assert observed.generation == 1
    P.validate_child_state(
        loaded, config, spec_override=spec, metadata=metadata
    )
    resumed, resumed_diagnostics = _advance(loaded, batch, config, spec)
    _tree_equal(uninterrupted, resumed)

    metrics = P.diagnostics_metrics(first_diagnostics, config)
    assert metrics["dynamic_d4_coefficient"] == 0.0
    assert metrics["loss_region_auxiliary_total"] == 0.0
    assert np.isfinite(metrics["loss_total"])
    assert np.isfinite(
        P.diagnostics_metrics(resumed_diagnostics, config)["loss_total"]
    )


def test_run_contract_binds_zero_aux_and_dry_run_is_write_free(tmp_path):
    spec = _tiny_adaptive_spec()
    config = _config("adaptive-role", spec)
    parent = _parent()
    v2 = V2_NETWORK.init_actor(jax.random.PRNGKey(8), _tiny_v2_spec())
    _, lineage = P.initialize_child_from_v2(
        v2, config, parent, spec_override=spec
    )
    architecture = {
        "architecture": "adaptive-role",
        "semantic_sha256": config.architecture_semantic_sha256,
        "config_sha256": config.architecture_config_sha256,
        "parameter_count": spec.parameter_count(),
        "mac_count": spec.mac_count(),
    }
    contract = P.build_run_contract(
        config=config,
        architecture=architecture,
        parent=parent,
        data_attestation={"manifest": "sealed"},
        epoch_plan={"epoch": 0, "samples": 4096, "sha256": "3" * 64},
        shared_cache=None,
        source={"source_sha256": "4" * 64},
        runtime={"platform": "cpu"},
        initialization_lineage=lineage,
    )
    auxiliary = contract["pilot"]["cell_region_auxiliary"]
    assert contract["pilot"]["version"] == 2
    assert contract["pilot"]["microbatch_size"] == 1
    assert contract["pilot"]["gradient_accumulation_steps"] == 1
    assert contract["pilot"]["effective_batch_size"] == 1
    assert contract["pilot"]["optimizer_schedule"] == {
        "learning_rate": 1.0e-4,
        "gradient_clip": 1.0,
        "gradient_reduction": "mean-of-sequential-b1-objectives",
        "clip_timing": "once-after-gradient-mean",
        "adam_updates_per_window": 1,
    }
    assert auxiliary["first_zero_aux_smoke_required"] is True
    assert auxiliary["load_balance_coefficient"] == 0.0
    assert auxiliary["topology_optimized"] is False
    assert contract["pilot"]["state_transition"] == "partial-init-not-resume"
    assert contract["pilot"]["build_auxiliary"] == (
        P.build_auxiliary_identity(config)
    )

    class Plan:
        sha256 = "3" * 64

        def __len__(self):
            return 4096

    record = RUNNER.build_dry_run_record(
        config=config,
        architecture=architecture,
        parent=parent,
        parent_summary={"step": 321},
        transplant_ledger={"copied_parameter_count": 1},
        data_sha256="5" * 64,
        source_sha256="6" * 64,
        plan=Plan(),
        shared_cache=None,
        device={"backend": "cpu"},
        steps=1,
    )
    assert record["writes_performed"] is False
    assert record["child_allocated"] is False
    assert record["contract_created"] is False
    assert record["build_auxiliary"] == contract["pilot"]["build_auxiliary"]
    assert not (tmp_path / "pilot").exists()


def test_patch49_contract_binds_full_copy_reset_and_no_region_auxiliary():
    spec = _tiny_v2_spec()
    config = _config("patch49-reset", spec)
    parent = _parent()
    v2 = V2_NETWORK.init_actor(jax.random.PRNGKey(18), spec)
    _, lineage = P.initialize_child_from_v2(
        v2, config, parent, spec_override=spec
    )
    architecture = {
        "architecture": "patch49-reset",
        "semantic_sha256": config.architecture_semantic_sha256,
        "config_sha256": config.architecture_config_sha256,
        "parameter_count": spec.parameter_count(),
        "mac_count": spec.mac_count(),
    }
    contract = P.build_run_contract(
        config=config,
        architecture=architecture,
        parent=parent,
        data_attestation={"manifest": "sealed"},
        epoch_plan={"epoch": 0, "samples": 4096, "sha256": "7" * 64},
        shared_cache=None,
        source={"source_sha256": "8" * 64},
        runtime={"platform": "cpu"},
        initialization_lineage=lineage,
    )
    assert contract["pilot"]["state_transition"] == (
        "full-copy-reset-not-resume"
    )
    assert contract["pilot"]["initialization"]["copied_tensor_count"] == len(
        V2_NETWORK.named_parameters(v2)
    )
    auxiliary = contract["pilot"]["cell_region_auxiliary"]
    assert auxiliary["applicable"] is False
    assert auxiliary["load_balance_coefficient"] == 0.0
    assert auxiliary["assignment_entropy_penalty_coefficient"] == 0.0
    assert auxiliary["pairwise_cosine_coefficient"] == 0.0
    assert contract["pilot"]["build_auxiliary"] == {
        "build_decision_coefficient": 0.0,
        "build_positive_weight": 1.0,
        "paired_supervision": True,
        "static_paired_d4_coefficient": 0.0,
        "dynamic_d4_schedule_separate": True,
    }


def test_shared_cache_wrapper_revalidates_final_public_identity(tmp_path):
    root = tmp_path / "cache"
    root.mkdir()
    manifest = root / "manifest.json"
    manifest.write_text("{}\n", encoding="utf-8")
    identity = {
        "mode": "shared-read-only",
        "path": str(root.resolve()),
        "manifest_sha256": P.file_sha256(manifest),
        "contract_sha256": "1" * 64,
        "payload_sha256": "2" * 64,
        "epoch": 0,
        "plan_sha256": "3" * 64,
        "samples": 4096,
        "shard_size": 256,
        "materializer_source_sha256": "4" * 64,
        "writes_allowed": False,
    }
    assert set(identity) == F.SHARED_CACHE_FIELDS
    wrapped = P.shared_cache_identity(
        identity,
        plan_sha256="3" * 64,
        data_attestation={"sealed": True},
        source_sha256="4" * 64,
    )
    assert wrapped["materialization"] == identity
    assert wrapped["open_contract"] == (
        "bc_v2_fork.open_shared_materialization_cache"
    )
    manifest.write_text('{"changed":true}\n', encoding="utf-8")
    with pytest.raises(P.PilotContractError, match="invalid"):
        P.shared_cache_identity(
            identity,
            plan_sha256="3" * 64,
            data_attestation={"sealed": True},
            source_sha256="4" * 64,
        )


def test_runner_parser_enforces_b1_zero_aux_smoke_and_explicit_architecture():
    parser = RUNNER.build_parser()
    args = parser.parse_args(
        [
            "--architecture",
            "cell-region-k32",
            "--architecture-semantic-sha256",
            "1" * 64,
            "--out-dir",
            "/tmp/pilot-child",
            "--parent-run-dir",
            "/tmp/pilot-parent",
            "--parent-checkpoint",
            "/tmp/pilot-parent/checkpoints/parent.checkpoint",
            "--parent-checkpoint-sha256",
            "2" * 64,
            "--parent-contract-sha256",
            "3" * 64,
            "--gradient-accumulation-steps",
            "8",
            "--learning-rate",
            "1e-5",
            "--smoke",
        ]
    )
    RUNNER._validate_args(parser, args)
    assert args.gradient_accumulation_steps == 8
    assert args.learning_rate == 1.0e-5
    assert args.build_decision_coefficient == 0.0
    assert args.build_positive_weight == 1.0
    args.region_load_balance_coefficient = 0.01
    with pytest.raises(SystemExit):
        RUNNER._validate_args(parser, args)
    patch_args = parser.parse_args(
        [
            "--architecture",
            "patch49-reset",
            "--architecture-semantic-sha256",
            "1" * 64,
            "--out-dir",
            "/tmp/pilot-patch49-child",
            "--parent-run-dir",
            "/tmp/pilot-parent",
            "--parent-checkpoint",
            "/tmp/pilot-parent/checkpoints/parent.checkpoint",
            "--parent-checkpoint-sha256",
            "2" * 64,
            "--parent-contract-sha256",
            "3" * 64,
            "--gradient-accumulation-steps",
            "8",
            "--learning-rate",
            "1e-5",
            "--smoke",
        ]
    )
    RUNNER._validate_args(parser, patch_args)
    assert patch_args.architecture == "patch49-reset"
    patch_args.build_positive_weight = 0.0
    with pytest.raises(SystemExit):
        RUNNER._validate_args(parser, patch_args)
    patch_args.build_positive_weight = 1.0
    patch_args.build_decision_coefficient = float("nan")
    with pytest.raises(SystemExit):
        RUNNER._validate_args(parser, patch_args)
    patch_args.build_decision_coefficient = 0.0
    patch_args.gradient_accumulation_steps = 0
    with pytest.raises(SystemExit):
        RUNNER._validate_args(parser, patch_args)
    patch_args.gradient_accumulation_steps = 8
    patch_args.learning_rate = float("nan")
    with pytest.raises(SystemExit):
        RUNNER._validate_args(parser, patch_args)


def test_shared_cache_accumulation_window_rejects_end_and_cross_boundary():
    config = _config(
        "patch49-reset",
        _tiny_v2_spec(),
        gradient_accumulation_steps=8,
        learning_rate=1.0e-5,
    )
    summary = {"sampler_epoch": 0, "sampler_cursor": 0}
    RUNNER._validate_shared_cache_window(summary, config, 511, P)
    with pytest.raises(P.PilotContractError, match="cross or end"):
        RUNNER._validate_shared_cache_window(summary, config, 512, P)
    with pytest.raises(P.PilotContractError, match="cross or end"):
        RUNNER._validate_shared_cache_window(
            {"sampler_epoch": 0, "sampler_cursor": 8}, config, 511, P
        )
    with pytest.raises(P.PilotContractError, match="cross or end"):
        RUNNER._validate_shared_cache_window(
            {"sampler_epoch": 1, "sampler_cursor": 0}, config, 1, P
        )
