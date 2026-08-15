from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from training import policy as P
from training import symmetry as S
from training.lg45 import bc as BC
from training.lg45 import bc_v2 as V2
from training.lg45 import history as H
from training.lg45 import network as N
from training.lg45 import replay as R
from training.lg45.spec import DEFAULT_SPEC


def _inputs(batch: int, board: int = 21) -> H.LG45ActorInputs:
    return H.LG45ActorInputs(
        planes=jnp.zeros((batch, 57, board, board), jnp.float32),
        history=jnp.zeros((batch, 2, 2400), jnp.float32),
        move_mask8=jnp.ones((batch, 8, board, board), jnp.bool_),
        build_mask=jnp.ones((batch, board, board), jnp.bool_),
        active=jnp.ones((batch, board, board), jnp.bool_),
    )


def _batch(kinds: list[int], board: int = 21) -> R.BCBatch:
    actions = np.zeros((len(kinds), P.ACTION_SIZE), np.int32)
    actions[:, 0] = kinds
    actions[:, 1:3] = 1
    actions[np.asarray(kinds) == P.ENGINE_KIND_PASS, 1:3] = 0
    return R.BCBatch(
        inputs=_inputs(len(kinds), board),
        actions=jnp.asarray(actions),
        outcomes=jnp.linspace(-1.0, 1.0, len(kinds)),
        phases=jnp.zeros((len(kinds),), jnp.int32),
        is_build=jnp.asarray(np.asarray(kinds) == P.ENGINE_KIND_BUILD),
        record_indices=jnp.arange(len(kinds), dtype=jnp.int32),
        ticks=jnp.arange(len(kinds), dtype=jnp.int32),
    )


def _outputs(batch: int, board: int = 21, value_bins: int = 5) -> N.LG45Outputs:
    return N.LG45Outputs(
        move_logits=jnp.zeros((batch, 8, board, board), jnp.float32),
        build_logits=jnp.zeros((batch, board, board), jnp.float32),
        type_logits=jnp.zeros((batch, 3), jnp.float32),
        value_logits=jnp.zeros((batch, value_bins), jnp.float32),
        value=jnp.zeros((batch,), jnp.float32),
    )


def _tiny_spec():
    return dataclasses.replace(
        DEFAULT_SPEC,
        local_width=8,
        local_expansion=12,
        local_kernel=3,
        local_encoder_blocks=1,
        local_decoder_blocks=1,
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


def test_config_roundtrip_and_matched_two_view_contract():
    config = V2.BCV2Config(batch_size=2, plan_samples=4)
    assert V2.BCV2Config.from_dict(config.to_dict()) == config
    assert len(config.sha256) == 64
    with pytest.raises(ValueError, match="both D4 views"):
        V2.BCV2Config(paired_supervision=False)
    with pytest.raises(ValueError, match="non-identity"):
        V2.BCV2Config(paired_nonidentity=False)


def test_dynamic_batch_transform_matches_static_public_contract():
    batch = _batch([P.ENGINE_KIND_MOVE, P.ENGINE_KIND_BUILD])
    selectors = jnp.asarray([1, 4], jnp.int32)
    transformed = V2.transform_batch(batch, selectors)
    for index, selector in enumerate((1, 4)):
        expected_inputs = H.transform_actor_inputs(
            jax.tree.map(lambda value: value[index], batch.inputs), selector
        )
        expected_action = S.transform_action(
            batch.actions[index], selector, 21, 21
        )
        for actual, expected in zip(
            jax.tree.leaves(
                jax.tree.map(lambda value: value[index], transformed.inputs)
            ),
            jax.tree.leaves(expected_inputs),
            strict=True,
        ):
            np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(transformed.actions[index], expected_action)


def test_build_decision_auxiliary_uses_explicit_positive_weight():
    batch = _batch([P.ENGINE_KIND_BUILD, P.ENGINE_KIND_MOVE])
    config = V2.BCV2Config(
        batch_size=2,
        plan_samples=4,
        build_positive_weight=32.0,
    )
    loss, count = V2.build_decision_loss(_outputs(2), batch, config)
    expected = (32.0 * np.log(3.0) - np.log(2.0 / 3.0)) / 2.0
    assert int(count) == 2
    assert float(loss) == pytest.approx(expected)


def _equivariant_output_pair(symmetry: int):
    move = (
        jnp.arange(8 * 21 * 21, dtype=jnp.float32).reshape(8, 21, 21)
        / (17.0 * 49.0)
    )
    build = (
        jnp.arange(21 * 21, dtype=jnp.float32).reshape(21, 21)
        / (11.0 * 49.0)
    )
    base = N.LG45Outputs(
        move_logits=move,
        build_logits=build,
        type_logits=jnp.asarray((0.3, -0.2, 0.1), jnp.float32),
        value_logits=jnp.asarray((-0.4, 0.2, 0.1, 0.7, -0.1), jnp.float32),
        value=jnp.asarray(0.0, jnp.float32),
    )
    paired = base._replace(
        move_logits=S.transform_move_channels(move, symmetry),
        build_logits=S.transform_plane(build, symmetry),
    )
    return (
        jax.tree.map(lambda value: value[None], base),
        jax.tree.map(lambda value: value[None], paired),
    )


def test_consistency_is_zero_for_exactly_equivariant_outputs():
    symmetry = 5
    batch = _batch([P.ENGINE_KIND_MOVE])
    paired_batch = V2.transform_batch(batch, jnp.asarray([symmetry], jnp.int32))
    base, paired = _equivariant_output_pair(symmetry)
    loss = V2.consistency_from_outputs(
        base,
        paired,
        batch.inputs,
        paired_batch.inputs,
        jnp.asarray([symmetry], jnp.int32),
        V2.BCV2Config(batch_size=1, plan_samples=2),
    )
    assert float(loss.total) == pytest.approx(0.0, abs=1.0e-7)
    assert int(loss.move_count) == 1
    assert int(loss.build_count) == 1


def test_tiny_full_tree_two_view_objective_is_finite_and_differentiable():
    spec = _tiny_spec()
    config = V2.BCV2Config(
        batch_size=2,
        plan_samples=4,
        paired_d4_coefficient=0.1,
    )
    params = N.init_actor(jax.random.PRNGKey(7), spec)
    batch = _batch([P.ENGINE_KIND_MOVE, P.ENGINE_KIND_BUILD])
    selectors = jnp.asarray([1, 6], jnp.int32)

    def objective(tree):
        return V2.batch_loss(tree, batch, selectors, config, spec).total

    loss, gradients = jax.value_and_grad(objective)(params)
    assert np.isfinite(float(loss))
    assert all(
        np.all(np.isfinite(np.asarray(value))) for value in jax.tree.leaves(gradients)
    )


def test_control_and_treatment_share_identical_supervised_work():
    batch = _batch([P.ENGINE_KIND_MOVE, P.ENGINE_KIND_BUILD])
    paired_batch = V2.transform_batch(batch, jnp.asarray([1, 2], jnp.int32))
    base_outputs = _outputs(2)
    paired_outputs = _outputs(2)._replace(
        move_logits=jnp.arange(2 * 8 * 21 * 21, dtype=jnp.float32).reshape(
            2, 8, 21, 21
        )
        / (29.0 * 49.0)
    )
    control = V2.loss_from_outputs(
        base_outputs,
        paired_outputs,
        batch,
        paired_batch,
        jnp.asarray([1, 2], jnp.int32),
        V2.BCV2Config(batch_size=2, plan_samples=4),
    )
    treatment_config = V2.BCV2Config(
        batch_size=2,
        plan_samples=4,
        paired_d4_coefficient=0.2,
    )
    treatment = V2.loss_from_outputs(
        base_outputs,
        paired_outputs,
        batch,
        paired_batch,
        jnp.asarray([1, 2], jnp.int32),
        treatment_config,
    )
    assert float(treatment.supervised) == pytest.approx(float(control.supervised))
    assert float(treatment.build_decision) == pytest.approx(
        float(control.build_decision)
    )
    assert float(treatment.total - control.total) == pytest.approx(
        0.2 * float(treatment.consistency.total), abs=1.0e-6
    )


def test_dynamic_arm_coefficient_preserves_exact_precoefficient_graph():
    spec = _tiny_spec()
    batch = _batch([P.ENGINE_KIND_MOVE])
    control_config = V2.BCV2Config(
        full_blocks=spec.global_blocks,
        active_depth=3,
        batch_size=1,
        plan_samples=2,
        paired_d4_coefficient=0.0,
    )
    treatment_config = dataclasses.replace(
        control_config, paired_d4_coefficient=0.1
    )
    state = BC.init_state(
        jax.random.PRNGKey(19),
        control_config,
        spec,
        require_fresh_depth=False,
    )

    def make_update(config):
        return jax.jit(
            lambda current, current_batch, coefficient: V2.train_step(
                current,
                current_batch,
                config,
                spec,
                paired_d4_coefficient=coefficient,
            )
        )

    control_update = make_update(control_config)
    treatment_update = make_update(treatment_config)
    control_ir = control_update.lower(
        state, batch, jnp.asarray(0.0, jnp.float32)
    ).as_text()
    treatment_ir = treatment_update.lower(
        state, batch, jnp.asarray(0.1, jnp.float32)
    ).as_text()
    assert control_ir == treatment_ir

    _, control = control_update(state, batch, jnp.asarray(0.0, jnp.float32))
    _, treatment = treatment_update(
        state, batch, jnp.asarray(0.1, jnp.float32)
    )
    for name in ("supervised", "build_decision", "build_decision_count"):
        np.testing.assert_array_equal(
            getattr(control.loss, name), getattr(treatment.loss, name)
        )
    for name in V2.ConsistencyLoss._fields:
        np.testing.assert_array_equal(
            getattr(control.loss.consistency, name),
            getattr(treatment.loss.consistency, name),
        )
    for branch_name in ("base", "paired"):
        control_branch = getattr(control.loss, branch_name)
        treatment_branch = getattr(treatment.loss, branch_name)
        for name in BC.BCLoss._fields:
            np.testing.assert_array_equal(
                getattr(control_branch, name), getattr(treatment_branch, name)
            )
