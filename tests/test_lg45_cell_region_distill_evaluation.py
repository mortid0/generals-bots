from __future__ import annotations

import copy
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from scripts import lg45_evaluate_cell_region_distill as CLI
from training.lg45 import cell_region_distill as D
from training.lg45 import cell_region_distill_evaluation as DE
from training.lg45 import cell_region_distill_stage160 as STAGE
from training.lg45 import cell_region_network as CR
from training.lg45 import checkpoint as K
from training.lg45 import evaluation as E
from training.lg45.cell_region_spec import CELL_REGION_K32_SPEC


HANDOFF_SHA = "cf13252f8b0d62f264127985f1654fa09d554e3278552f773809824ea9a8b8f6"
CONTRACT_SHA = "899b21932674df1aaf8c3967f538dab4720b00e163bd7eef9e3095c42757fda2"
CONFIG_SHA = "95c701b8849776c2854c68f4be4059aed0b8a7243d897eb6e4614aa2cc7f0a04"
SOURCE_SHA = "5f86939dfed1b857ed70609998e0ae5ee80381fb0fe0004ff85746c93af9d78f"


def _real_paths(root: Path) -> tuple[Path, DE.EvidencePaths]:
    handoff = (
        root
        / "artifacts/lg45_cell_region_distill_type1_step192_v1_20260814/"
        "handoff-step-000192.checkpoint"
    )
    evidence = DE.EvidencePaths(
        base_contract=root
        / "artifacts/lg45_cell_region_distill_fresh27_accum8_lr1e4_smoke_v2_20260813/contract.json",
        base_contract_file_sha256=(
            "75a5e402a3650dc02a6899f83ffee994c3bde242c1c04c24b9669d0fdec0081d"
        ),
        parent_checkpoint=root
        / "artifacts/lg45_bc_depth3_bootstrap_65k_20260813/checkpoints/milestones/"
        "step-00032768-fdbebdd29460.checkpoint",
        parent_contract=root
        / "artifacts/lg45_bc_depth3_bootstrap_65k_20260813/contract.json",
        parent_contract_file_sha256=(
            "084a0d4a72ea7bf73853ac4c70ff86b795ebd283baf6ebb318dcfcdc7ee1ffda"
        ),
        stage_parent_snapshot=root
        / "artifacts/lg45_cell_region_distill_type1_step160_parent_snapshot_v1_20260814",
        stage_parent_manifest_file_sha256=(
            "7896003facfa13d6faf9c5b912aa39e5e30f1ad031f12cfdf9eecd12989702d0"
        ),
        stage_parent_health=root
        / "artifacts/lg45_cell_region_distill_type1_step160_v1_20260814/health.jsonl",
        stage_parent_health_sha256=(
            "4aab7bebbd6b8bdec3cf3a8e52dbffc34774bf3835434c92efafbe6d97de7651"
        ),
        checkpoint_health=root
        / "artifacts/lg45_cell_region_distill_type1_step192_v1_20260814/health.jsonl",
        checkpoint_health_sha256=(
            "1d1d5d53602cf2a92502ae1804c6f44aebc82d97aaa6502d83a436c2e025ee8a"
        ),
        trajectory_report=root
        / "artifacts/lg45_cell_region_distill_type1_step160_to192_tail512_v1_20260814.json",
        trajectory_report_file_sha256=(
            "ea7ebd70aafbbdc78971431ce3aa6a4dcac68418517b8392ae5d29468638ab2a"
        ),
    )
    return handoff, evidence


def _summary() -> dict[str, int]:
    return {
        "step": 192,
        "examples_seen": 1536,
        "sampler_epoch": 0,
        "sampler_cursor": 1536,
        "optimizer_step": 192,
        "fresh_parameter_count": D.FRESH_PARAMETER_COUNT,
        "gradient_accumulation_steps": 8,
        "stage_parent_step": 160,
        "stage_parent_examples_seen": 1280,
        "continuation_updates": 32,
        "continuation_examples_seen": 256,
        "training_row_start": 1280,
        "training_row_end_exclusive": 1536,
    }


def test_handoff_state_has_a_distinct_full_tree_abi_and_exact_metadata():
    params = CR.abstract_parameters(CELL_REGION_K32_SPEC)
    state = D.CellRegionHandoffState(
        params=params,
        distill_step=jnp.asarray(192, jnp.int32),
        distill_examples_seen=jnp.asarray(1536, jnp.int32),
    )
    config = D.DistillConfig()
    contract = {
        "continuation": {
            "continuation_id": "synthetic-stage160-to192",
            "stage_parent": {
                "snapshot_sha256": "1" * 64,
                "checkpoint_sha256": "2" * 64,
                "contract_sha256": "3" * 64,
                "health_sha256": "4" * 64,
            },
            "training_exposure": {"exposure_sha256": "5" * 64},
        }
    }
    metadata = {
        **STAGE.checkpoint_metadata(
            _summary(),
            contract=contract,
            parameter_layout=D.production_parameter_layout(CELL_REGION_K32_SPEC),
        ),
        "optimizer_state": "absent-reset-required",
        "supervised_child_clocks": "reset-required",
    }
    result = DE.validate_handoff_state(
        state, metadata=metadata, contract=contract, config=config
    )
    assert result["parameter_count"] == 45_894_767
    assert result["native_tensors"] == 212
    assert result["step"] == 192 and result["examples_seen"] == 1536
    bad = dict(metadata)
    bad["optimizer_state"] = "present"
    with pytest.raises(DE.DistillEvaluationError, match="metadata"):
        DE.validate_handoff_state(
            state, metadata=bad, contract=contract, config=config
        )
    with pytest.raises(DE.DistillEvaluationError, match="CellRegionHandoffState"):
        DE.validate_handoff_state(
            object(), metadata=metadata, contract=contract, config=config
        )


def test_distillation_cli_requires_every_external_evidence_root(tmp_path):
    parser = CLI.build_parser()
    required = [
        "--checkpoint", str(tmp_path / "checkpoint"),
        "--checkpoint-sha256", "1" * 64,
        "--checkpoint-contract-sha256", "2" * 64,
        "--checkpoint-config-sha256", "3" * 64,
        "--checkpoint-source-sha256", "4" * 64,
        "--checkpoint-health", str(tmp_path / "health"),
        "--checkpoint-health-sha256", "5" * 64,
        "--base-distillation-contract", str(tmp_path / "base"),
        "--base-distillation-contract-file-sha256", "6" * 64,
        "--parent-checkpoint", str(tmp_path / "parent"),
        "--parent-contract", str(tmp_path / "parent-contract"),
        "--parent-contract-file-sha256", "7" * 64,
        "--stage-parent-snapshot", str(tmp_path / "snapshot"),
        "--stage-parent-manifest-file-sha256", "8" * 64,
        "--stage-parent-health", str(tmp_path / "parent-health"),
        "--stage-parent-health-sha256", "9" * 64,
        "--trajectory-report", str(tmp_path / "trajectory"),
        "--trajectory-report-file-sha256", "a" * 64,
        "--active-depth", "3",
        "--split-manifest", str(tmp_path / "split"),
        "--split-manifest-sha256", "b" * 64,
        "--split", "development",
        "--platform", "cpu",
        "--batch-size", "16",
        "--out-report", str(tmp_path / "report"),
    ]
    args = parser.parse_args(required)
    assert args.batch_size == 16
    with pytest.raises(SystemExit):
        parser.parse_args(required[:-2])


def test_real_step192_handoff_strict_preflight_and_provenance():
    root = CLI.ROOT
    handoff, evidence = _real_paths(root)
    if not handoff.is_file():
        pytest.skip("sealed step192 handoff is not present")
    state, contract, metadata = K.load(
        handoff,
        expected_sha256=HANDOFF_SHA,
        expected_contract_sha256=CONTRACT_SHA,
        registry={"CellRegionHandoffState": D.CellRegionHandoffState},
    )
    validated = DE.validate_handoff(
        state,
        contract,
        metadata,
        checkpoint_path=handoff,
        checkpoint_sha256=HANDOFF_SHA,
        expected_config_sha256=CONFIG_SHA,
        expected_source_sha256=SOURCE_SHA,
        expected_active_depth=3,
        evidence=evidence,
        root=root,
    )
    assert validated.objective_config.value_sigma == 0.04
    assert validated.state_summary["step"] == 192
    assert validated.state_summary["parameter_count"] == 45_894_767
    assert validated.training_provenance["training_kind"] == (
        "cell-region-distillation-handoff"
    )
    assert validated.evidence_identity["trajectory"]["gates"][
        "full_development_ready"
    ] is True
    assert validated.abi_identity["weight"] == 3

    bad = copy.deepcopy(metadata)
    bad["optimizer_state"] = "present"
    with pytest.raises(DE.DistillEvaluationError, match="metadata"):
        DE.validate_handoff_state(
            state,
            metadata=bad,
            contract=contract,
            config=validated.distill_config,
        )
    DE.revalidate_evidence(
        contract=contract,
        checkpoint_path=handoff,
        checkpoint_sha256=HANDOFF_SHA,
        evidence=evidence,
        root=root,
    )


def test_real_step192_one_batch_cpu_dispatch():
    if jax.default_backend() != "cpu":
        pytest.skip("real one-batch dispatch must run in a CPU-pinned process")
    root = CLI.ROOT
    handoff, _ = _real_paths(root)
    split = root / "artifacts/atlas/foundation_20260810/manifests/bc_split_v1.json"
    if not handoff.is_file() or not split.is_file():
        pytest.skip("sealed step192/development artifacts are not present")
    state, _, _ = K.load(
        handoff,
        expected_sha256=HANDOFF_SHA,
        expected_contract_sha256=CONTRACT_SHA,
        registry={"CellRegionHandoffState": D.CellRegionHandoffState},
    )
    dataset = E.EvaluationDataset(
        split,
        expected_sha256="045733b7d0cd550c4b0fa09334604c4663de7e04cd120cc1be20e0915b58705c",
        split="development",
    )
    batch = next(dataset.iter_batches(1)).batch
    outputs = CR.actor_forward(
        state.params,
        jax.tree.map(lambda value: value[0], batch.inputs),
        CELL_REGION_K32_SPEC,
        active_depth=3,
        compute_dtype=jnp.bfloat16,
    )
    rows = E.score_outputs(
        jax.tree.map(lambda value: value[None], outputs),
        batch,
        value_sigma=0.04,
    )
    host = np.asarray(jax.device_get(rows.legal))
    assert host.shape == (1,) and bool(host[0])


def test_adapter_source_is_nested_and_digest_bound():
    value = DE.source_identity(CLI.ROOT)
    assert value["format"] == DE.SOURCE_FORMAT
    assert value["heldout_evaluator_source"]["source_sha256"]
    assert value["stage160_source"]["source_sha256"] == SOURCE_SHA
    assert value["source_sha256"] == DE.identity_sha256(
        {name: item for name, item in value.items() if name != "source_sha256"}
    )
