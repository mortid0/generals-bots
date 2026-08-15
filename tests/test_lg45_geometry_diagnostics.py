from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from scripts import lg45_geometry_diagnostics as CLI
from training import symmetry as S
from training.lg45 import bc as BC
from training.lg45 import bc_v2 as V2
from training.lg45 import evaluation as E
from training.lg45 import experimental_pilot as XP
from training.lg45 import geometry_diagnostics as G
from training.lg45 import history as H
from training.lg45 import network as N
from training.lg45.spec import DEFAULT_SPEC


def _inputs(side: int = 21) -> H.LG45ActorInputs:
    move = np.zeros((8, side, side), bool)
    move[0, 2 % side, 3 % side] = True
    move[3, 4 % side, 5 % side] = True
    build = np.zeros((side, side), bool)
    build[1 % side, 2 % side] = True
    return H.LG45ActorInputs(
        planes=jnp.zeros((57, side, side), jnp.float32),
        history=jnp.zeros((2, 2400), jnp.float32),
        move_mask8=jnp.asarray(move),
        build_mask=jnp.asarray(build),
        active=jnp.ones((side, side), jnp.bool_),
    )


def _outputs() -> N.LG45Outputs:
    move = np.linspace(-1.0, 1.0, 8 * 21 * 21, dtype=np.float32).reshape(
        8, 21, 21
    )
    build = np.linspace(0.5, -0.5, 21 * 21, dtype=np.float32).reshape(21, 21)
    return N.LG45Outputs(
        move_logits=jnp.asarray(move),
        build_logits=jnp.asarray(build),
        type_logits=jnp.asarray((0.4, -0.3, 0.1), jnp.float32),
        value_logits=jnp.zeros((128,), jnp.float32),
        value=jnp.asarray(0.25, jnp.float32),
    )


def _pilot_config(architecture: str) -> XP.PilotConfig:
    return XP.PilotConfig(
        architecture=architecture,
        architecture_semantic_sha256="1" * 64,
        architecture_config_sha256="2" * 64,
        objective=V2.BCV2Config(
            active_depth=3,
            full_blocks=11,
            batch_size=1,
            plan_samples=4096,
            build_decision_coefficient=0.0,
            build_positive_weight=1.0,
            paired_d4_coefficient=0.0,
        ),
    )
def test_d4_views_inverse_align_exact_legal_joint_policy():
    inputs = _inputs()
    outputs = _outputs()
    transformed_inputs = jax.tree.map(
        lambda *values: jnp.stack(values),
        *(H.transform_actor_inputs(inputs, symmetry) for symmetry in G.D4_VIEWS),
    )
    transformed_outputs = N.LG45Outputs(
        move_logits=jnp.stack(
            [
                S.transform_move_channels(outputs.move_logits, symmetry)
                for symmetry in G.D4_VIEWS
            ]
        ),
        build_logits=jnp.stack(
            [
                S.transform_plane(outputs.build_logits, symmetry)
                for symmetry in G.D4_VIEWS
            ]
        ),
        type_logits=jnp.broadcast_to(outputs.type_logits, (8, 3)),
        value_logits=jnp.broadcast_to(outputs.value_logits, (8, 128)),
        value=jnp.full((8,), outputs.value, jnp.float32),
    )
    views = G.canonical_policy_views(
        transformed_outputs,
        transformed_inputs,
        inverse_symmetries=G.D4_VIEWS,
    )
    rows = G.view_diagnostics(views)
    assert float(rows.normalization_error) < 1.0e-6
    assert abs(float(rows.joint_js)) < 1.0e-6
    assert float(rows.max_pairwise_tv) < 1.0e-6
    assert float(rows.value_variance) == 0.0
    assert float(rows.greedy_consensus_fraction) == 1.0
    assert not bool(rows.greedy_disagreement)

    perturbed = transformed_outputs._replace(
        type_logits=transformed_outputs.type_logits.at[1, 0].add(2.0)
    )
    disagreement = G.view_diagnostics(
        G.canonical_policy_views(
            perturbed,
            transformed_inputs,
            inverse_symmetries=G.D4_VIEWS,
        )
    )
    assert float(disagreement.joint_js) > 0.0
    assert float(disagreement.max_pairwise_tv) > 0.0


def test_legality_aware_pass_only_policy_is_normalized():
    inputs = _inputs()._replace(
        move_mask8=jnp.zeros((8, 21, 21), jnp.bool_),
        build_mask=jnp.zeros((21, 21), jnp.bool_),
    )
    repeated_inputs = jax.tree.map(
        lambda value: jnp.broadcast_to(value, (3,) + value.shape), inputs
    )
    outputs = jax.tree.map(
        lambda value: jnp.broadcast_to(value, (3,) + value.shape), _outputs()
    )
    rows = G.view_diagnostics(
        G.canonical_policy_views(
            outputs, repeated_inputs, inverse_symmetries=None
        )
    )
    assert not bool(rows.move_available)
    assert not bool(rows.build_available)
    assert float(rows.normalization_error) == 0.0
    assert float(rows.joint_js) == 0.0


@pytest.mark.parametrize("architecture", XP.ARCHITECTURES)
def test_d4_dispatches_through_exact_contract_architecture(monkeypatch, architecture):
    observed = []

    def fake_forward(
        params,
        inputs,
        config,
        *,
        active_depth,
        compute_dtype,
    ):
        del params, inputs, compute_dtype
        observed.append((config.architecture, active_depth))
        return _outputs()

    monkeypatch.setattr(E, "checkpoint_actor_forward", fake_forward)
    rows = G.d4_actor_diagnostics(
        None,
        _inputs(),
        active_depth=3,
        compute_dtype=jnp.float32,
        config=_pilot_config(architecture),
    )
    assert observed == [(architecture, 3)]
    assert np.isfinite(float(rows.joint_js))
    assert np.isfinite(float(rows.value_variance))


def test_patch_phase_architecture_semantics_accept_lattice_and_reject_regions():
    base = G.patch_phase_intervention_identity(BC.BCConfig())
    patch = G.patch_phase_intervention_identity(_pilot_config("patch49-reset"))
    adaptive = G.patch_phase_intervention_identity(
        _pilot_config("adaptive-role")
    )
    assert base["lattice"] == "patch49-fixed-stride3"
    assert patch["architecture"] == "patch49-reset"
    assert adaptive == {
        "architecture": "adaptive-role",
        "lattice": "inherited-patch49-fixed-stride3",
        "adaptive_role_tokens": "canonical-local-grid-unchanged",
    }
    with pytest.raises(G.GeometryDiagnosticError, match="undefined"):
        G.patch_phase_intervention_identity(
            _pilot_config("cell-region-k32")
        )


def _tiny_spec():
    return replace(
        DEFAULT_SPEC,
        board_size=3,
        local_width=4,
        local_expansion=8,
        local_kernel=3,
        local_encoder_blocks=1,
        local_decoder_blocks=1,
        patch_size=3,
        model_width=8,
        attention_heads=1,
        global_ffn=16,
        history_hidden=2,
        direction_width=4,
        edge_hidden=4,
        build_hidden=2,
        type_hidden=4,
        value_bins=8,
    )


def test_patch_phase_zero_is_stock_actor_and_other_phases_are_interventions():
    spec = _tiny_spec()
    params = N.init_actor(jax.random.PRNGKey(7), spec)
    inputs = _inputs(side=3)
    expected = N.actor_forward(
        params,
        inputs,
        spec,
        active_depth=3,
        compute_dtype=jnp.float32,
    )
    control = G.actor_forward_patch_phase(
        params,
        inputs,
        spec,
        active_depth=3,
        compute_dtype=jnp.float32,
        patch_phase=(0, 0),
    )
    for actual, reference in zip(
        jax.tree.leaves(control), jax.tree.leaves(expected), strict=True
    ):
        np.testing.assert_array_equal(np.asarray(actual), np.asarray(reference))

    intervention = G.actor_forward_patch_phase(
        params,
        inputs._replace(
            planes=inputs.planes.at[0, 0, 0].set(jnp.float32(1.0))
        ),
        spec,
        active_depth=3,
        compute_dtype=jnp.float32,
        patch_phase=(1, 2),
    )
    assert any(
        not np.array_equal(np.asarray(left), np.asarray(right))
        for left, right in zip(
            jax.tree.leaves(intervention), jax.tree.leaves(control), strict=True
        )
    )
    with pytest.raises(ValueError, match="offset"):
        G.actor_forward_patch_phase(
            params,
            inputs,
            spec,
            active_depth=3,
            compute_dtype=jnp.float32,
            patch_phase=(3, 0),
        )


def test_selection_report_and_source_contracts_are_digest_bound():
    indices = G.systematic_midpoint_indices(100, 9)
    assert indices.tolist() == sorted(set(indices.tolist()))
    assert int(indices[0]) > 0 and int(indices[-1]) < 100
    report = G.bind_geometry_report(
        {
            "format": G.GEOMETRY_REPORT_FORMAT,
            "version": G.GEOMETRY_REPORT_VERSION,
            "diagnostic_only": True,
        }
    )
    assert G.validate_geometry_report(json.loads(json.dumps(report))) == report
    tampered = dict(report)
    tampered["diagnostic_only"] = False
    with pytest.raises(G.GeometryDiagnosticError, match="digest"):
        G.validate_geometry_report(tampered)
    source = G.geometry_source_identity(Path(__file__).resolve().parents[1])
    assert source["baseline_evaluation_source"]["format"].endswith(
        "evaluation-source"
    )


def test_selection_and_metric_strata_cover_exact_selected_rows():
    phases = [0, 0, 1, 1]
    kinds = [0, 1, 0, 2]
    eligible = [False, True, True, True]
    selection = CLI._selection_strata(
        phases=phases,
        action_kinds=kinds,
        build_eligible=eligible,
        seats=[0, 1, 1, 0],
        record_indices=[2, 2, 4, 7],
        board_indices=[9, 9, 10, 11],
        phase_names=("early", "late"),
    )
    assert selection["samples"] == 4
    assert selection["phase"] == {"early": 2, "late": 2}
    assert selection["action_type"] == {"move": 2, "pass": 1, "build": 1}
    assert selection["build_decision"] == {
        "eligible_all": 3,
        "eligible_build_taken": 1,
        "eligible_nonbuild": 2,
        "ineligible": 1,
    }
    assert selection["seat"] == {"seat_0": 2, "seat_1": 2}
    assert selection["unique_records"] == 3
    assert selection["unique_canonical_boards"] == 3

    samples = 4
    rows = G.ViewDiagnostics(
        joint_js=jnp.arange(samples, dtype=jnp.float32),
        type_js=jnp.arange(samples, dtype=jnp.float32),
        move_js=jnp.arange(samples, dtype=jnp.float32),
        build_js=jnp.arange(samples, dtype=jnp.float32),
        move_available=jnp.ones((samples,), jnp.bool_),
        build_available=jnp.ones((samples,), jnp.bool_),
        mean_tv_from_control=jnp.zeros((samples,), jnp.float32),
        max_tv_from_control=jnp.zeros((samples,), jnp.float32),
        max_pairwise_tv=jnp.zeros((samples,), jnp.float32),
        greedy_consensus_fraction=jnp.ones((samples,), jnp.float32),
        greedy_disagreement=jnp.zeros((samples,), jnp.bool_),
        value_mean=jnp.zeros((samples,), jnp.float32),
        value_variance=jnp.zeros((samples,), jnp.float32),
        value_range=jnp.zeros((samples,), jnp.float32),
        normalization_error=jnp.zeros((samples,), jnp.float32),
        pairwise_tv=jnp.zeros((samples, 2, 2), jnp.float32),
    )
    metrics = CLI._diagnostic_strata(
        rows,
        phases=phases,
        action_kinds=kinds,
        build_eligible=eligible,
        phase_names=("early", "late"),
        view_labels=("control", "view"),
        summarize=G.summarize_view_diagnostics,
    )
    assert metrics["phase"]["early"]["samples"] == 2
    assert metrics["phase"]["late"]["samples"] == 2
    assert metrics["action_type"]["build"]["samples"] == 1
    assert metrics["build_decision"]["eligible_build_taken"]["samples"] == 1
    assert metrics["build_decision"]["eligible_nonbuild"]["samples"] == 2
    assert metrics["build_decision"]["ineligible"]["samples"] == 1
