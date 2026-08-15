from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from scripts import lg45_build_calibration as CLI
from training import policy as P
from training.lg45 import build_calibration as C
from training.lg45 import evaluation as E
from training.lg45 import history as H
from training.lg45 import network as N
from training.lg45.replay import BCBatch


ROOT = Path(__file__).resolve().parents[1]


def _board(name: str) -> str:
    return hashlib.sha256(name.encode("ascii")).hexdigest()


def _config(**changes) -> C.BuildCalibrationConfig:
    values = {
        "split": "development",
        "active_depth": 3,
        "platform": "cpu",
        "batch_size": 2,
        "bias_min": -2.0,
        "bias_max": 2.0,
        "bias_step": 1.0,
        "ece_bins": 4,
    }
    values.update(changes)
    return C.BuildCalibrationConfig(**values)


def _rows() -> tuple[C.BuildCalibrationRows, tuple[str, ...]]:
    # Every board owns one build and one nonbuild so either board partition
    # has both labels. Positives strictly outrank negatives.
    boards = tuple(_board(f"board-{index}") for index in range(6))
    board_index = np.repeat(np.arange(6, dtype=np.int32), 2)
    is_build = np.tile(np.asarray((True, False)), 6)
    probability = np.tile(np.asarray((0.8, 0.2), np.float64), 6)
    move_margin = np.tile(np.asarray((1.0, -1.0), np.float64), 6)
    pass_margin = np.tile(np.asarray((1.0, -1.0), np.float64), 6)
    phase = np.repeat(np.arange(6, dtype=np.int32) % 5, 2)
    legal_count = np.repeat(
        np.asarray((1, 2, 3, 4, 7, 10), np.int32), 2
    )
    conditional_logp = np.where(
        is_build,
        -np.log(np.maximum(legal_count.astype(np.float64), 1.0)),
        0.0,
    )
    conditional_correct = is_build & (legal_count <= 3)
    return (
        C.BuildCalibrationRows(
            build_probability=probability,
            build_minus_move_margin=move_margin,
            build_minus_pass_margin=pass_margin,
            is_build=is_build,
            phase=phase,
            legal_build_count=legal_count,
            board_index=board_index,
            conditional_site_logp=conditional_logp,
            conditional_site_correct=conditional_correct,
        ),
        boards,
    )


def test_analysis_is_board_disjoint_natural_and_exposes_full_sweep():
    rows, boards = _rows()
    config = _config()
    metrics, partition, identity = C.analyze(
        rows, board_digests=boards, config=config
    )

    assert partition["disjoint"] and partition["complete"]
    assert partition["calibration_boards"] == 3
    assert partition["test_boards"] == 3
    assert identity["samples"] == 12
    assert identity["builds"] == identity["nonbuilds"] == 6
    assert metrics["partitions"]["all"]["rank"] == {
        "roc_auc": 1.0,
        "pr_auc_average_precision": 1.0,
        "pr_auc_algorithm": "average-precision-at-distinct-score-thresholds-v1",
    }
    assert len(metrics["partitions"]["all"]["sweep"]) == 5
    zero = next(
        item
        for item in metrics["partitions"]["all"]["sweep"]
        if item["bias"] == 0.0
    )
    assert zero["confusion"]["true_positive"] == 6
    assert zero["confusion"]["false_positive"] == 0
    assert zero["confusion"]["recall"] == 1.0
    assert zero["confusion"]["false_positive_rate"] == 0.0
    assert set(metrics["strata"]["phase"]) == set(C.PHASE_NAMES)
    assert set(metrics["strata"]["legal_build_count"]) == {
        item[0] for item in C.LEGAL_COUNT_STRATA
    }


def test_multi_legal_conditional_metrics_exclude_mask_trivial_builds():
    rows, boards = _rows()
    metrics, _, _ = C.analyze(rows, board_digests=boards, config=_config())
    all_builds = metrics["conditional_site"]["all_build_labels"]["all"]
    multi = metrics["conditional_site"]["multi_legal_build_labels"]["all"]
    assert all_builds["builds"] == 6
    assert multi["builds"] == 5
    assert all_builds["top1_accuracy"] == pytest.approx(0.5)
    assert multi["top1_accuracy"] == pytest.approx(0.4)
    assert multi["mean_legal_build_count"] == pytest.approx((2 + 3 + 4 + 7 + 10) / 5)
    assert multi["nll"] > 0.0


def test_type_head_ties_follow_frozen_move_build_pass_order():
    point = C._sweep_point(
        np.asarray((True, True, False)),
        np.asarray((0.4, 0.4, 0.2)),
        np.asarray((0.0, 1.0, -1.0)),
        np.asarray((1.0, 0.0, -1.0)),
        0.0,
        _config(),
    )
    assert point["confusion"]["true_positive"] == 1
    assert point["confusion"]["false_negative"] == 1
    assert point["confusion"]["false_positive"] == 0


def test_config_and_row_validation_fail_closed():
    config = _config()
    assert C.BuildCalibrationConfig.from_dict(config.to_dict()) == config
    tampered = config.to_dict()
    tampered["d4_symmetry"] = 1
    with pytest.raises(ValueError, match="identity D4"):
        C.BuildCalibrationConfig.from_dict(tampered)
    with pytest.raises(ValueError, match="divide"):
        _config(bias_step=0.3)

    rows, boards = _rows()
    invalid = rows._replace(legal_build_count=np.zeros(12, np.int32))
    with pytest.raises(C.BuildCalibrationError, match="outside"):
        C.validate_rows(invalid, board_count=len(boards))
    # A masked move produces +inf build-minus-move and remains valid.
    masked_move = rows._replace(
        build_minus_move_margin=np.where(
            np.arange(rows.is_build.size) == 0,
            np.inf,
            rows.build_minus_move_margin,
        )
    )
    C.validate_rows(masked_move, board_count=len(boards))
    invalid = rows._replace(
        conditional_site_logp=np.where(rows.is_build, 0.0, -1.0)
    )
    with pytest.raises(C.BuildCalibrationError, match="conditional-site"):
        C.validate_rows(invalid, board_count=len(boards))


def _provenance() -> dict[str, object]:
    return {
        "natural_distribution": True,
        "all_authenticated_labels": True,
        "promotion_evidence": False,
        "paired_game_eval": False,
    }


def _bound_report(tmp_path: Path) -> dict[str, object]:
    rows, boards = _rows()
    config = _config()
    metrics, partition, identity = C.analyze(
        rows, board_digests=boards, config=config
    )
    contract = C.bind_contract(
        {
            "format": C.CONTRACT_FORMAT,
            "version": C.CONTRACT_VERSION,
            "diagnostic_only": True,
            "checkpoint": {"sha256": "a" * 64},
            "heldout_data": {"sha256": "b" * 64},
            "config": config.to_dict(),
            "config_sha256": config.sha256,
            "partition": partition,
            "model": {
                "name": "lg-45",
                "architecture": "patch49",
                "parameter_count": C.MODEL_PARAMETER_COUNTS["patch49"],
                "full_blocks": 11,
                "active_depth": config.active_depth,
                "checkpoint_topology": "one-full-tree",
            },
            "abi": E.abi_identity(),
            "baseline_evaluation_source": E.evaluation_source_identity(ROOT),
            "diagnostic_source": C.source_identity(ROOT),
            "runtime": {"backend": "cpu"},
            "provenance": _provenance(),
        }
    )
    return C.bind_report(
        {
            "format": C.REPORT_FORMAT,
            "version": C.REPORT_VERSION,
            "diagnostic_only": True,
            "contract": contract,
            "checkpoint_state": {"step": 1},
            "checkpoint_metadata": {"step": 1},
            "checkpoint_training_provenance": {"training_kind": "base-bc"},
            "heldout_data": contract["heldout_data"],
            "eligible_rows_identity": identity,
            "metrics": metrics,
            "provenance": contract["provenance"],
        }
    )


def test_report_is_tamper_evident_and_fresh_only(tmp_path):
    report = _bound_report(tmp_path)
    assert C.validate_report(json.loads(json.dumps(report))) == report
    tampered = json.loads(json.dumps(report))
    tampered["metrics"]["selected_calibration_bias"]["bias"] += 1.0
    with pytest.raises(C.BuildCalibrationError, match="digest"):
        C.validate_report(tampered)

    destination = tmp_path / "build-calibration.json"
    C.write_report_atomic(destination, report)
    assert json.loads(destination.read_bytes()) == report
    with pytest.raises(FileExistsError, match="fresh"):
        C.write_report_atomic(destination, report)


def test_bound_evaluator_source_version_is_live_not_hardcoded():
    source = E.evaluation_source_identity(ROOT)
    source["version"] += 1
    body = dict(source)
    body.pop("source_sha256")
    source["source_sha256"] = C.identity_sha256(body)
    C._validate_bound_source(
        source,
        expected_format="generals-bots.lg45-evaluation-source",
    )
    with pytest.raises(C.BuildCalibrationError, match="invalid"):
        C._validate_bound_source(
            source,
            expected_format="generals-bots.lg45-evaluation-source",
            expected_version=1,
        )


class _FakeArchitectureEvaluation:
    @staticmethod
    def checkpoint_architecture_components(config):
        return config.architecture, object(), object()

    @staticmethod
    def evaluation_model_identity(contract, config):
        del config
        return dict(contract["model"])

    @staticmethod
    def checkpoint_objective_config(config):
        return config.objective


@pytest.mark.parametrize("architecture", C.SUPPORTED_MODEL_ARCHITECTURES)
def test_synthetic_architecture_identity_accepts_only_frozen_ledgers(architecture):
    config = SimpleNamespace(
        architecture=architecture,
        objective=SimpleNamespace(active_depth=3),
    )
    model = {
        "name": "lg-45",
        "parameter_count": C.MODEL_PARAMETER_COUNTS[architecture],
        "active_depth": 3,
    }
    if architecture != "patch49":
        model["architecture"] = architecture
    observed, identity = CLI._architecture_model_identity(
        C,
        _FakeArchitectureEvaluation,
        {"model": model},
        config,
    )
    assert observed == architecture
    assert identity["architecture"] == architecture
    assert identity["parameter_count"] == C.MODEL_PARAMETER_COUNTS[architecture]


@pytest.mark.parametrize("architecture", C.SUPPORTED_MODEL_ARCHITECTURES)
def test_strict_report_model_abi_accepts_each_frozen_architecture(architecture):
    config = _config()
    model = {
        "name": "lg-45",
        "architecture": architecture,
        "parameter_count": C.MODEL_PARAMETER_COUNTS[architecture],
        "active_depth": config.active_depth,
        "checkpoint_topology": "one-full-tree",
        "global_blocks": 11,
    }
    abi = E.abi_identity()
    abi["weight"] = C.MODEL_WEIGHT_ABI[architecture]
    body = dict(abi)
    body.pop("abi_sha256")
    abi["abi_sha256"] = C.identity_sha256(body)
    C._validate_model_and_abi(model, abi, config)
    model["parameter_count"] += 1
    with pytest.raises(C.BuildCalibrationError, match="architecture identity"):
        C._validate_model_and_abi(model, abi, config)


def test_synthetic_architecture_identity_rejects_unknown_or_size_drift():
    config = SimpleNamespace(
        architecture="unknown",
        objective=SimpleNamespace(active_depth=3),
    )
    with pytest.raises(C.BuildCalibrationError, match="does not support"):
        CLI._architecture_model_identity(
            C,
            _FakeArchitectureEvaluation,
            {"model": {"architecture": "unknown"}},
            config,
        )
    config.architecture = "adaptive-role"
    with pytest.raises(C.BuildCalibrationError, match="ledger"):
        CLI._architecture_model_identity(
            C,
            _FakeArchitectureEvaluation,
            {
                "model": {
                    "architecture": "adaptive-role",
                    "active_depth": 3,
                    "parameter_count": C.MODEL_PARAMETER_COUNTS[
                        "adaptive-role"
                    ]
                    + 1,
                }
            },
            config,
        )


def test_synthetic_forward_uses_frozen_evaluator_dispatch():
    class FakeDispatch:
        @staticmethod
        def checkpoint_actor_forward(
            params, item, config, *, active_depth, compute_dtype
        ):
            assert config == "cell-region-k32-config"
            assert active_depth == 3
            assert compute_dtype == jnp.bfloat16
            return item + params

    result = CLI._forward_batch(
        jax,
        jnp,
        FakeDispatch,
        jnp.float32(2.0),
        jnp.arange(6, dtype=jnp.float32).reshape(3, 2),
        "cell-region-k32-config",
        3,
    )
    assert np.asarray(result).tolist() == [[2.0, 3.0], [4.0, 5.0], [6.0, 7.0]]


def _batched_outputs() -> N.LG45Outputs:
    return N.LG45Outputs(
        move_logits=jnp.zeros((3, 8, 3, 3), jnp.float32),
        build_logits=jnp.zeros((3, 3, 3), jnp.float32),
        type_logits=jnp.asarray(
            ((0.0, -1.0, -2.0), (-1.0, 1.0, 0.0), (1.0, 5.0, 0.0)),
            jnp.float32,
        ),
        value_logits=jnp.zeros((3, 8), jnp.float32),
        value=jnp.zeros((3,), jnp.float32),
    )


def _batch() -> BCBatch:
    move = np.zeros((3, 8, 3, 3), bool)
    move[:, 0, 1, 1] = True
    build = np.zeros((3, 3, 3), bool)
    build[0, 0, 0] = True
    build[1, 0, 0] = True
    build[1, 1, 1] = True
    inputs = H.LG45ActorInputs(
        planes=jnp.zeros((3, 57, 3, 3), jnp.float32),
        history=jnp.zeros((3, 2, 2400), jnp.float32),
        move_mask8=jnp.asarray(move),
        build_mask=jnp.asarray(build),
        active=jnp.ones((3, 3, 3), jnp.bool_),
    )
    return BCBatch(
        inputs=inputs,
        actions=jnp.asarray(
            (
                (P.ENGINE_KIND_BUILD, 0, 0, 0, 0),
                (P.ENGINE_KIND_MOVE, 1, 1, 0, 0),
                (P.ENGINE_KIND_MOVE, 1, 1, 0, 0),
            ),
            jnp.int32,
        ),
        outcomes=jnp.zeros((3,), jnp.float32),
        phases=jnp.asarray((1, 2, 3), jnp.int32),
        is_build=jnp.asarray((True, False, False)),
        record_indices=jnp.asarray((0, 1, 2), jnp.int32),
        ticks=jnp.asarray((100, 200, 500), jnp.int32),
    )


def test_jax_batch_extractor_masks_ineligible_rows_and_scores_site():
    scored = CLI._score_batch(jax, jnp, P, _batched_outputs(), _batch())
    (
        eligible,
        probability,
        move_margin,
        pass_margin,
        is_build,
        legal,
        site_logp,
        site_correct,
    ) = (
        np.asarray(value) for value in scored
    )
    assert eligible.tolist() == [True, True, False]
    assert legal.tolist() == [1, 2, 0]
    assert is_build.tolist() == [True, False, False]
    assert probability[0] == pytest.approx(np.exp(-1) / (1 + np.exp(-1) + np.exp(-2)))
    assert move_margin[0] == pytest.approx(-1.0)
    assert pass_margin[0] == pytest.approx(1.0)
    assert site_logp[0] == pytest.approx(0.0)
    assert site_correct.tolist() == [True, False, False]
    assert probability[2] == 0.0
    assert move_margin[2] == 0.0 and pass_margin[2] == 0.0


def test_cli_parser_requires_all_external_digests_and_fresh_output(tmp_path):
    parser = CLI.build_parser()
    args = parser.parse_args(
        [
            "--checkpoint",
            "x.checkpoint",
            "--checkpoint-sha256",
            "a" * 64,
            "--checkpoint-contract-sha256",
            "b" * 64,
            "--checkpoint-config-sha256",
            "c" * 64,
            "--checkpoint-source-sha256",
            "d" * 64,
            "--active-depth",
            "3",
            "--split-manifest",
            "split.json",
            "--split-manifest-sha256",
            "e" * 64,
            "--split",
            "development",
            "--platform",
            "cpu",
            "--out-report",
            str(tmp_path / "fresh.json"),
        ]
    )
    CLI._validate_args(parser, args)
    (tmp_path / "occupied.json").write_text("occupied")
    args.out_report = tmp_path / "occupied.json"
    with pytest.raises(SystemExit):
        CLI._validate_args(parser, args)
    args.out_report = tmp_path / "gpu-preflight.json"
    args.platform = "gpu"
    args.preflight_only = True
    with pytest.raises(SystemExit):
        CLI._validate_args(parser, args)
