from __future__ import annotations

import copy
import hashlib
import json
import os
import shutil
from dataclasses import asdict
from pathlib import Path

import jax.numpy as jnp
import jax
import numpy as np
import pytest

from scripts import lg45_evaluate_bc as CLI
from scripts import lg45_train_bc_v2_fork as V2_RUN
from scripts import lg45_train_experimental_pilot as PILOT_RUN
from training import policy as P
from training.lg45 import adaptive_role_network as AR
from training.lg45 import bc as BC
from training.lg45 import bc_v2 as V2
from training.lg45 import bc_v2_fork as F
from training.lg45 import cell_region_network as CR
from training.lg45 import checkpoint as K
from training.lg45 import evaluation as E
from training.lg45 import experimental_pilot as XP
from training.lg45 import history as H
from training.lg45 import network as N
from training.lg45 import replay as R
from training.lg45.adaptive_role_spec import ADAPTIVE_ROLE_DEFAULT_SPEC
from training.lg45.cell_region_spec import CELL_REGION_K32_SPEC
from training.lg45.spec import DEFAULT_SPEC
from training.run4 import replay as R4
from training.run4 import learner as L


def _compact(ticks: int = 4) -> dict:
    height = width = 18
    owners = np.full((ticks, height, width), -1, np.int8)
    armies = np.zeros((ticks, height, width), np.int16)
    owners[:, 1, 1] = 0
    owners[:, 16, 16] = 1
    armies[:, 1, 1] = 10
    armies[:, 16, 16] = 10
    actions = np.zeros((ticks, 2, P.ACTION_SIZE), np.int16)
    actions[..., 0] = P.ENGINE_KIND_PASS
    actions[0, 0] = [P.ENGINE_KIND_MOVE, 1, 1, 3, 0]
    labelled = np.zeros((ticks, 2), bool)
    labelled[:-1, 0] = True
    return {
        "version": R4.COMPACT_VERSION,
        "height": height,
        "width": width,
        "players": ["alpha", "beta"],
        "winner": -1,
        "seed": 1,
        "unexplained": 0,
        "source_id": "synthetic",
        "armies": armies,
        "owners": owners,
        "mountains": np.zeros((height, width), bool),
        "generals": np.asarray(((1, 1), (16, 16)), np.int16),
        "castle_builds": np.empty((0, 5), np.int32),
        "actions": actions,
        "labelled": labelled,
    }


def _write_compact(path: Path, compact: dict) -> None:
    meta_keys = (
        "version",
        "height",
        "width",
        "players",
        "winner",
        "seed",
        "unexplained",
        "source_id",
    )
    payload = {key: value for key, value in compact.items() if key not in meta_keys}
    payload["meta"] = np.frombuffer(
        json.dumps({key: compact[key] for key in meta_keys}).encode(), np.uint8
    )
    np.savez_compressed(path, **payload)


def _write_split(path: Path, records: list[dict]) -> str:
    ratings = path.with_name("ratings.json")
    ratings.write_text(json.dumps({"elo": {"alpha": 2500.0}}))
    value = {
        "format": R4.SPLIT_FORMAT,
        "records": records,
        "counts": {},
        "phase_sampling": {
            "max_example_repeats_per_epoch": 4,
            "phases": [
                {
                    "name": f"phase-{index}",
                    "start": start,
                    "stop": stop,
                    "exposure": 0.2,
                }
                for index, (start, stop) in enumerate(R4.PHASE_BOUNDS)
            ],
        },
        "ratings": {
            "path": os.fspath(ratings),
            "sha256": R4.file_sha256(ratings),
        },
        "corpus": {"content_sha256": "9" * 64},
    }
    value["payload_sha256"] = hashlib.sha256(
        R4._canonical_json(value)
    ).hexdigest()
    path.write_text(json.dumps(value))
    return R4.file_sha256(path)


def _inputs() -> H.LG45ActorInputs:
    move = np.zeros((3, 8, 21, 21), bool)
    move[:, 0, 0, 0] = True
    build = np.zeros((3, 21, 21), bool)
    build[:2, 0, 0] = True
    return H.LG45ActorInputs(
        planes=jnp.zeros((3, 57, 21, 21), jnp.float32),
        history=jnp.zeros((3, 2, 2400), jnp.float32),
        move_mask8=jnp.asarray(move),
        build_mask=jnp.asarray(build),
        active=jnp.ones((3, 21, 21), jnp.bool_),
    )


def _batch() -> R.BCBatch:
    actions = jnp.stack(
        (
            P.encode_action(P.TYPE_MOVE, 0, 21, 21),
            P.encode_action(P.TYPE_BUILD, 0, 21, 21),
            P.encode_action(P.TYPE_PASS, 0, 21, 21),
        )
    )
    return R.BCBatch(
        inputs=_inputs(),
        actions=actions,
        outcomes=jnp.asarray((1.0, -1.0, 0.0), jnp.float32),
        phases=jnp.asarray((0, 1, 4), jnp.int32),
        is_build=jnp.asarray((False, True, False), jnp.bool_),
        record_indices=jnp.asarray((0, 1, 0), jnp.int32),
        ticks=jnp.asarray((0, 50, 800), jnp.int32),
    )


def _outputs() -> N.LG45Outputs:
    move_logits = np.zeros((3, 8, 21, 21), np.float32)
    build_logits = np.zeros((3, 21, 21), np.float32)
    type_logits = np.full((3, 3), -4.0, np.float32)
    type_logits[np.arange(3), np.arange(3)] = 4.0
    return N.LG45Outputs(
        move_logits=jnp.asarray(move_logits),
        build_logits=jnp.asarray(build_logits),
        type_logits=jnp.asarray(type_logits),
        value_logits=jnp.zeros((3, 128), jnp.float32),
        value=jnp.zeros((3,), jnp.float32),
    )


def test_separate_evaluation_loader_admits_final_without_relaxing_training(tmp_path):
    compact_path = tmp_path / "game.npz"
    compact = _compact()
    _write_compact(compact_path, compact)
    record = {
        "split": "final",
        "canonical_initial_board_sha256": "a" * 64,
        "record_id": "heldout-record",
        "compact_path": os.fspath(compact_path),
        "compact_sha256": R4.file_sha256(compact_path),
        "seat": 0,
        "demonstrator": "alpha",
        "labelled_actions": 3,
        "action_type_counts": {"move": 1, "pass": 2, "build": 0},
    }
    manifest = tmp_path / "split.json"
    digest = _write_split(manifest, [record])

    dataset = E.EvaluationDataset(
        manifest, expected_sha256=digest, split="final"
    )
    assert len(dataset) == 3
    assert dataset.attestation["split"] == "final"
    assert dataset.attestation["canonical_boards"] == 1
    assert dataset.attestation["d4_augmentation"] is False
    batches = list(dataset.iter_batches(2))
    assert [int(batch.batch.actions.shape[0]) for batch in batches] == [2, 1]
    assert np.concatenate(
        [np.asarray(batch.batch.ticks) for batch in batches]
    ).tolist() == [0, 1, 2]
    reference = list(R.iter_public_samples(compact, 0, ticks=(0, 1, 2)))
    expected_inputs = jax.tree.map(
        lambda *values: np.stack([np.asarray(value) for value in values]),
        *(item[0] for item in reference),
    )
    actual_inputs = jax.tree.map(
        lambda *values: np.concatenate([np.asarray(value) for value in values]),
        *(batch.batch.inputs for batch in batches),
    )
    for actual, expected in zip(
        jax.tree.leaves(actual_inputs),
        jax.tree.leaves(expected_inputs),
        strict=True,
    ):
        np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(
        np.concatenate([np.asarray(batch.batch.actions) for batch in batches]),
        np.stack([np.asarray(item[1]) for item in reference]),
    )
    provenance = E.natural_provenance(dataset)
    assert provenance["natural_distribution"] is True
    assert provenance["paired_game_eval"] is False
    assert provenance["promotion_evidence"] is False

    with pytest.raises(ValueError, match="split"):
        R.AuthenticatedDataset(
            manifest, expected_sha256=digest, split="final"
        )


def test_scoring_and_accumulator_report_weighted_macro_branch_and_strata():
    batch = _batch()
    rows = E.score_outputs(_outputs(), batch, value_sigma=0.04)
    accumulator = E.EvaluationAccumulator(records=2, boards=2)
    accumulator.add(
        rows,
        E.EvaluationBatch(
            batch,
            seats=jnp.asarray((0, 1, 0), jnp.int32),
            board_indices=jnp.asarray((0, 1, 0), jnp.int32),
        ),
    )
    metrics = accumulator.finalize(
        config=BC.BCConfig(batch_size=1, plan_samples=4),
        expected_samples=3,
    )
    weighted = metrics["count_weighted_actor_turns"]
    assert weighted["illegal_labels"] == 0
    assert weighted["branches"]["type"]["denominator"] == 3
    assert weighted["branches"]["move_given_move"]["denominator"] == 1
    assert weighted["branches"]["build_given_build"]["denominator"] == 1
    assert weighted["action_counts"] == {"move": 1, "build": 1, "pass": 1}
    assert metrics["macro_over_records"]["groups"] == 2
    assert metrics["macro_over_canonical_boards"]["groups"] == 2
    assert metrics["strata"]["build_decision"]["eligible_all"]["samples"] == 2
    assert metrics["strata"]["build_decision"]["eligible_build_taken"][
        "samples"
    ] == 1
    assert metrics["strata"]["build_decision"]["eligible_nonbuild"][
        "samples"
    ] == 1
    assert metrics["strata"]["build_decision"]["ineligible"]["samples"] == 1


def test_illegal_label_fails_closed_before_report():
    batch = _batch()._replace(
        inputs=_inputs()._replace(move_mask8=jnp.zeros((3, 8, 21, 21), bool))
    )
    rows = E.score_outputs(_outputs(), batch, value_sigma=0.04)
    accumulator = E.EvaluationAccumulator(records=2, boards=2)
    accumulator.add(
        rows,
        E.EvaluationBatch(
            batch,
            seats=jnp.asarray((0, 1, 0), jnp.int32),
            board_indices=jnp.asarray((0, 1, 0), jnp.int32),
        ),
    )
    with pytest.raises(E.EvaluationContractError, match="illegal"):
        accumulator.finalize(
            config=BC.BCConfig(batch_size=1, plan_samples=4),
            expected_samples=3,
        )


def _source_identity(root: Path) -> dict:
    path = root / "bound.py"
    path.write_text("frozen = True\n")
    value = {
        "format": "generals-bots.lg45-bc-source",
        "version": 1,
        "algorithm": "sha256",
        "files": {"bound.py": K.file_sha256(path)},
    }
    value["source_sha256"] = hashlib.sha256(E.canonical_json(value)).hexdigest()
    return value


def _checkpoint_contract(root: Path) -> tuple[dict, BC.BCConfig, dict]:
    config = BC.BCConfig(batch_size=2, plan_samples=4)
    source = _source_identity(root)
    contract = K.bind_run_contract(
        {
            "format": K.RUN_CONTRACT_FORMAT,
            "version": K.RUN_CONTRACT_VERSION,
            "config": config.to_dict(),
            "config_sha256": config.sha256,
            "data": {"split": "train", "sample_index_sha256": "1" * 64},
            "source": source,
            "model": {
                "name": "lg-45",
                "spec": json.loads(E.canonical_json(asdict(DEFAULT_SPEC))),
                "parameter_count": 45_933_583,
                "mac_per_reply": 3_326_498_112,
                "full_blocks": 11,
                "active_depth": 3,
                "checkpoint_topology": "one-full-tree",
            },
            "runtime": {
                "compute_dtype": "bfloat16",
                "master_dtype": "float32",
            },
        }
    )
    return contract, config, source


def test_checkpoint_contract_rechecks_config_source_model_and_abi(tmp_path):
    contract, config, source = _checkpoint_contract(tmp_path)
    loaded = E.validate_checkpoint_contract(
        contract,
        expected_config_sha256=config.sha256,
        expected_source_sha256=source["source_sha256"],
        expected_active_depth=3,
        root=tmp_path,
    )
    assert loaded == config
    assert E.abi_identity()["weight"] == 2

    (tmp_path / "bound.py").write_text("frozen = False\n")
    with pytest.raises(E.EvaluationContractError, match="source dependency changed"):
        E.validate_checkpoint_contract(
            contract,
            expected_config_sha256=config.sha256,
            expected_source_sha256=source["source_sha256"],
            expected_active_depth=3,
            root=tmp_path,
        )


def _fork_source_identity(root: Path) -> dict:
    dependencies = sorted(
        set(V2_RUN.BASE.SOURCE_FILES) | set(V2_RUN.FORK_SOURCE_FILES)
    )
    for relative in dependencies:
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"synthetic dependency: {relative}\n")
    base = {
        "format": V2_RUN.BASE.SOURCE_FORMAT,
        "version": V2_RUN.BASE.SOURCE_VERSION,
        "algorithm": "sha256",
        "files": {
            relative: K.file_sha256(root / relative)
            for relative in V2_RUN.BASE.SOURCE_FILES
        },
    }
    base["source_sha256"] = hashlib.sha256(
        E.canonical_json(base)
    ).hexdigest()
    source = {
        "format": V2_RUN.SOURCE_FORMAT,
        "version": V2_RUN.SOURCE_VERSION,
        "algorithm": "sha256",
        "base_source": base,
        "files": {
            relative: K.file_sha256(root / relative)
            for relative in V2_RUN.FORK_SOURCE_FILES
        },
    }
    source["source_sha256"] = hashlib.sha256(
        E.canonical_json(source)
    ).hexdigest()
    return source


def _synthetic_fork_contract(
    tmp_path: Path, *, arm: str = "control"
) -> tuple[dict, V2.BCV2Config, dict, F.ParentIdentity]:
    source_root = tmp_path / "source"
    source = _fork_source_identity(source_root)
    data = {"split": "train", "sample_index_sha256": "1" * 64}
    data_sha256 = F.identity_sha256(data)
    parent_run = tmp_path / "parent-run"
    milestones = parent_run / "checkpoints" / "milestones"
    milestones.mkdir(parents=True)
    parent_payload = tmp_path / "parent-payload"
    parent_payload.write_bytes(b"synthetic immutable parent checkpoint")
    parent_checkpoint_sha256 = K.file_sha256(parent_payload)
    parent_checkpoint = (
        milestones
        / f"step-00000002-{parent_checkpoint_sha256[:12]}.checkpoint"
    )
    parent_checkpoint.write_bytes(parent_payload.read_bytes())
    parent_config = BC.BCConfig(batch_size=2, plan_samples=4)
    parent = F.ParentIdentity(
        checkpoint_sha256=parent_checkpoint_sha256,
        run_contract_sha256="2" * 64,
        config_sha256=parent_config.sha256,
        source_sha256=source["base_source"]["source_sha256"],
        data_sha256=data_sha256,
        step=2,
        examples_seen=4,
        sampler_epoch=1,
        sampler_cursor=0,
        optimizer_step=2,
        batch_size=2,
        plan_samples=4,
    )
    config = F.matched_config(
        parent_config, arm=arm, batch_size=1, plan_samples=4
    )
    cache = tmp_path / "shared-cache"
    cache.mkdir()
    manifest = cache / "manifest.json"
    manifest.write_text('{"sealed":true}\n')
    materialization = {
        "mode": "shared-read-only",
        "path": os.fspath(cache.resolve()),
        "manifest_sha256": K.file_sha256(manifest),
        "contract_sha256": "3" * 64,
        "payload_sha256": "4" * 64,
        "epoch": 1,
        "plan_sha256": "5" * 64,
        "samples": 4,
        "shard_size": 2,
        "materializer_source_sha256": parent.source_sha256,
        "writes_allowed": False,
    }
    pair = F.bind_pair_identity(
        pair_id="synthetic-evaluator-pair",
        parent=parent,
        config=config,
        data_sha256=data_sha256,
        source_sha256=source["source_sha256"],
        materialization=materialization,
    )
    contract = K.bind_run_contract(
        {
            "format": K.RUN_CONTRACT_FORMAT,
            "version": K.RUN_CONTRACT_VERSION,
            "config": config.to_dict(),
            "config_sha256": config.sha256,
            "data": data,
            "data_sha256": data_sha256,
            "source": source,
            "model": {
                "name": "lg-45",
                "spec": json.loads(E.canonical_json(asdict(DEFAULT_SPEC))),
                "parameter_count": 45_933_583,
                "mac_per_reply": 3_326_498_112,
                "full_blocks": 11,
                "active_depth": 3,
                "checkpoint_topology": "one-full-tree",
            },
            "runtime": {
                "requested_platform": "cpu",
                "compute_dtype": "bfloat16",
                "master_dtype": "float32",
                "identity": {
                    "backend": "cpu",
                    "devices": [
                        {
                            "id": 0,
                            "platform": "cpu",
                            "kind": "cpu",
                            "bytes_limit": None,
                        }
                    ],
                    "jax_version": "synthetic",
                    "jaxlib_version": "synthetic",
                    "numpy_version": "synthetic",
                    "python_cache_tag": "cpython-test",
                    "python_executable": "/synthetic/python",
                    "python_prefix": "/synthetic",
                    "python_version": [3, 12, 0],
                },
                "requirements": {
                    "device_count": 1,
                    "device_kind": None,
                    "minimum_device_memory_bytes": 0,
                    "materialization_cache": {
                        "enabled": True,
                        "shard_size": 2,
                    },
                },
            },
            "fork": {
                "format": V2_RUN.FORK_FORMAT,
                "version": V2_RUN.FORK_VERSION,
                "arm": arm,
                "paired_d4_coefficient": config.paired_d4_coefficient,
                "pair": pair,
                "parent": parent.to_dict(),
                "immutable_parent_run": os.fspath(parent_run.resolve()),
                "materialization": materialization,
                "lineage_examples": (
                    "parent_examples_seen + "
                    "(step - parent_step) * fork_batch_size"
                ),
                "sampler_clock": (
                    "sampler_epoch * plan_samples + sampler_cursor"
                ),
                "parent_mutation_allowed": False,
            },
        }
    )
    return contract, config, source_root, parent


def _rebind_contract(value: dict) -> dict:
    clean = copy.deepcopy(value)
    clean.pop("contract_sha256", None)
    return K.bind_run_contract(clean)


def test_fork_contract_and_provenance_are_strict_and_recomputed(tmp_path):
    contract, config, source_root, _ = _synthetic_fork_contract(tmp_path)
    loaded = E.validate_checkpoint_contract(
        contract,
        expected_config_sha256=config.sha256,
        expected_source_sha256=contract["source"]["source_sha256"],
        expected_active_depth=3,
        root=source_root,
    )
    assert loaded == config
    provenance = E.checkpoint_training_provenance(contract, loaded)
    assert provenance["training_kind"] == "bc-v2-matched-fork"
    assert provenance["is_fork"] is True
    assert provenance["arm"] == "control"
    assert provenance["pair_sha256"] == contract["fork"]["pair"][
        "pair_sha256"
    ]
    assert len(provenance["provenance_sha256"]) == 64


@pytest.mark.parametrize(
    "component",
    (
        "parent",
        "pair",
        "materialization",
        "arm",
        "config",
        "source",
        "model",
        "runtime",
    ),
)
def test_fork_contract_components_fail_closed(tmp_path, component):
    contract, config, source_root, _ = _synthetic_fork_contract(tmp_path)
    value = copy.deepcopy(contract)
    if component == "parent":
        value["fork"]["parent"]["examples_seen"] += 1
    elif component == "pair":
        value["fork"]["pair"]["pair_id"] = "tampered-pair"
    elif component == "materialization":
        manifest = Path(value["fork"]["materialization"]["path"]) / "manifest.json"
        manifest.write_text('{"sealed":false}\n')
    elif component == "arm":
        value["fork"]["arm"] = "treatment"
    elif component == "config":
        value["config"]["build_positive_weight"] = 31.0
    elif component == "source":
        relative = V2_RUN.FORK_SOURCE_FILES[0]
        (source_root / relative).write_text("tampered\n")
    elif component == "model":
        value["model"]["parameter_count"] -= 1
    elif component == "runtime":
        value["runtime"]["unexpected"] = True
    else:
        raise AssertionError(component)
    value = _rebind_contract(value)
    with pytest.raises(E.EvaluationContractError):
        E.validate_checkpoint_contract(
            value,
            expected_config_sha256=config.sha256,
            expected_source_sha256=contract["source"]["source_sha256"],
            expected_active_depth=3,
            root=source_root,
        )


def test_fork_checkpoint_state_uses_parent_relative_lineage_and_metadata(
    tmp_path,
):
    contract, config, _, parent = _synthetic_fork_contract(tmp_path)
    shapes = jax.eval_shape(
        lambda key: N.init_actor(key, DEFAULT_SPEC), jax.random.PRNGKey(0)
    )
    state = BC.BCTrainState(
        params=shapes,
        optimizer=L.AdamState(
            first_moment=shapes,
            second_moment=shapes,
            count=jnp.asarray(parent.step + 1, jnp.int32),
        ),
        step=jnp.asarray(parent.step + 1, jnp.int32),
        examples_seen=jnp.asarray(parent.examples_seen + 1, jnp.uint32),
        sampler_epoch=jnp.asarray(1, jnp.int32),
        sampler_cursor=jnp.asarray(1, jnp.int32),
        rng_key=jnp.asarray((1, 2), jnp.uint32),
    )
    metadata = {
        "step": 3,
        "sampler_epoch": 1,
        "sampler_cursor": 1,
        "epoch_plan_sha256": "6" * 64,
        "pair_sha256": contract["fork"]["pair"]["pair_sha256"],
        "parent_checkpoint_sha256": parent.checkpoint_sha256,
        "rolling_slot": 0,
        "save_generation": 2,
    }
    summary = E.validate_checkpoint_state(
        state,
        config=config,
        metadata=metadata,
        contract=contract,
    )
    assert summary["fork_updates"] == 1
    assert summary["fork_examples_seen"] == 1
    assert summary["native_tensors"] == 192
    with pytest.raises(E.EvaluationContractError, match="lineage"):
        E.validate_checkpoint_state(
            state._replace(examples_seen=jnp.asarray(6, jnp.uint32)),
            config=config,
            metadata=metadata,
            contract=contract,
        )


@pytest.mark.parametrize(
    (
        "arm",
        "checkpoint",
        "checkpoint_sha256",
        "contract_sha256",
        "config_sha256",
    ),
    (
        (
            "control",
            "artifacts/lg45_bc_v2_b1_control_s4096_v1_20260813/"
            "checkpoints/rolling-0.checkpoint",
            "915fefe6670ae7764beba7bef6209931760ec060debf7a4a7b9b1f7005517b30",
            "d372abd3b6c0c0862564641b74ee1108f7314848c28e3700697ee3c46a9037f9",
            "298ee49d3aa5056bc8dc6acbd0d9bf2e3d489874c73363595a388a5342bb3b04",
        ),
        (
            "treatment",
            "artifacts/lg45_bc_v2_b1_treatment_s4096_v1_20260813/"
            "checkpoints/rolling-0.checkpoint",
            "62c5f6eeb73d9f67b907000558051d8f07de0a18b95cb7c1c7f02baca8ca0de4",
            "4e112fd60bc222419c3e58d5e249cbf7205a3bce013a5d7a46bd5bc2acd3cf6f",
            "e7e9b43735cef7b333d791bbbe7c6bb3ad8553b5fe83c774de332a73430422fb",
        ),
    ),
)
def test_real_sustained_fork_checkpoint_preflight(
    arm,
    checkpoint,
    checkpoint_sha256,
    contract_sha256,
    config_sha256,
):
    path = Path(checkpoint)
    if not path.is_file():
        pytest.skip("sealed sustained fork artifacts are not present")
    state, contract, metadata = K.load(
        path,
        expected_sha256=checkpoint_sha256,
        expected_contract_sha256=contract_sha256,
    )
    config = E.validate_checkpoint_contract(
        contract,
        expected_config_sha256=config_sha256,
        expected_source_sha256=(
            "8521edf57debe468be70fce71a09a56c830b3fb6a498cc2147e3201467be26e8"
        ),
        expected_active_depth=3,
        root=CLI.ROOT,
    )
    summary = E.validate_checkpoint_state(
        state,
        config=config,
        metadata=metadata,
        contract=contract,
    )
    provenance = E.checkpoint_training_provenance(contract, config)
    assert provenance["arm"] == arm
    assert provenance["pair_sha256"] == (
        "a38771196e58dcbf1903b32f1cf5d9b8d8756018248db6e9eb779aa21fb2ff66"
    )
    assert summary["step"] == 36_864
    assert summary["examples_seen"] == 69_632
    assert summary["fork_updates"] == 4_096
    assert summary["sampler_epoch"] == 17
    assert summary["sampler_cursor"] == 0


_PILOT_CONFIG_PATHS = {
    "patch49-reset": "configs/lg45/model.json",
    "adaptive-role": "configs/lg45_adaptive_roles/model.json",
    "cell-region-k32": "configs/lg45_cell_region/model.json",
}


def _pilot_semantic_sha256(architecture: str) -> str:
    if architecture == "patch49-reset":
        manifest = XP.patch49_reset_semantic_manifest(DEFAULT_SPEC)
    elif architecture == "adaptive-role":
        manifest = AR.semantic_manifest(ADAPTIVE_ROLE_DEFAULT_SPEC)
    elif architecture == "cell-region-k32":
        manifest = CR.semantic_manifest(CELL_REGION_K32_SPEC)
    else:
        raise AssertionError(architecture)
    return manifest["semantic_sha256"]


def _copy_pilot_source_tree(destination: Path) -> dict:
    dependencies = sorted(
        set(PILOT_RUN.BASE.SOURCE_FILES) | set(PILOT_RUN.SOURCE_FILES)
    )
    for relative in dependencies:
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(CLI.ROOT / relative, target)
    return PILOT_RUN.source_identity(destination)


def _pilot_initialization(
    architecture: str,
    config: XP.PilotConfig,
    parent: XP.ImmutableV2Parent,
) -> dict:
    ledger = E._pilot_copy_ledger(architecture)
    common = {
        "version": 1,
        "kind": XP.initialization_kind(architecture),
        "parent_sha256": parent.checkpoint_sha256,
        "parent_weight_abi_version": 2,
        "child_semantic_sha256": config.architecture_semantic_sha256,
        "optimizer_state": "reset-required",
        **ledger,
    }
    if architecture == "patch49-reset":
        value = {
            "format": "generals-bots.lg45-patch49-reset-initialization",
            **common,
            "child_weight_abi_version": N.WEIGHT_ABI_VERSION,
            "child_clocks": "reset-required",
            "rng_state": "reset-from-initialization-seed",
            "step_zero_actor_equivalence": "bit-identical-parameters",
        }
    elif architecture == "adaptive-role":
        value = {
            "format": f"{AR.ADAPTIVE_ROLE_MODEL_FORMAT}-partial-initialization",
            **common,
            "child_weight_abi_version": AR.ADAPTIVE_ROLE_WEIGHT_ABI_VERSION,
            "comparison_class": "cheap-diagnostic-not-matched-finalist",
            "copy_rule": "exact-semantic-name-shape-and-dtype",
            "role_adapter": "fresh",
            "from_scratch_role_layer_scale": 0.02,
            "partial_v2_role_layer_scale": 0.0,
            "step_zero_actor_equivalence": "exact",
            "fair_final_policy": "matched-random-seeds-required",
        }
    else:
        value = {
            "format": f"{CR.CELL_REGION_MODEL_FORMAT}-partial-initialization",
            **common,
            "child_weight_abi_version": CR.CELL_REGION_WEIGHT_ABI_VERSION,
            "fair_final_policy": "matched-random-seeds-required",
            "copy_rule": "exact-semantic-name-shape-and-dtype",
            "region_and_extra_local_tensors": "fresh",
            "relative_position_bias": "fresh-coordinate-semantics-changed",
            "from_scratch_extra_decoder_layer_scale": 0.02,
            "partial_v2_extra_decoder_layer_scale": 0.0,
            "partial_v2_zeroed_decoder_blocks": [3, 4, 5],
        }
    value["lineage_sha256"] = XP.identity_sha256(value)
    return value


def _synthetic_pilot_contract(
    tmp_path: Path,
    architecture: str,
) -> tuple[dict, XP.PilotConfig, Path]:
    root = tmp_path / architecture
    source = _copy_pilot_source_tree(root)
    data = {"split": "train", "sample_index_sha256": "7" * 64}
    parent_config = BC.BCConfig()
    parent_contract = K.bind_run_contract(
        {
            "format": K.RUN_CONTRACT_FORMAT,
            "version": K.RUN_CONTRACT_VERSION,
            "config": parent_config.to_dict(),
            "config_sha256": parent_config.sha256,
            "data": data,
            "source": source["base_source"],
            "model": E._expected_model(parent_config),
            "runtime": {
                "compute_dtype": "bfloat16",
                "master_dtype": "float32",
            },
        }
    )
    parent_run = root / "artifacts" / "synthetic-parent"
    milestones = parent_run / "checkpoints" / "milestones"
    milestones.mkdir(parents=True)
    payload = b"synthetic immutable v2 parent checkpoint"
    parent_sha256 = hashlib.sha256(payload).hexdigest()
    parent_checkpoint = (
        milestones / f"step-00000000-{parent_sha256[:12]}.checkpoint"
    )
    parent_checkpoint.write_bytes(payload)
    (parent_run / "contract.json").write_bytes(
        E.canonical_json(parent_contract) + b"\n"
    )
    parent = XP.ImmutableV2Parent(
        checkpoint_sha256=parent_sha256,
        run_contract_sha256=parent_contract["contract_sha256"],
        config_sha256=parent_config.sha256,
        source_sha256=source["base_source"]["source_sha256"],
        data_sha256=XP.identity_sha256(data),
        checkpoint_step=0,
    )
    architecture_identity = XP.architecture_identity(
        architecture,
        expected_semantic_sha256=_pilot_semantic_sha256(architecture),
        config_path=root / _PILOT_CONFIG_PATHS[architecture],
    )
    config = XP.make_pilot_config(
        parent_config,
        architecture_identity,
        initialization_seed=20260813,
        d4_coefficient_start=0.0,
        d4_coefficient_end=0.1,
        d4_ramp_updates=100,
        gradient_accumulation_steps=8,
        learning_rate=1.0e-5,
        build_decision_coefficient=0.0,
        build_positive_weight=1.0,
    )
    plan = {"epoch": 0, "samples": 4096, "sha256": "8" * 64}
    runtime = {
        "requested_platform": "cpu",
        "compute_dtype": "bfloat16",
        "master_dtype": "float32",
        "identity": {
            "backend": "cpu",
            "devices": [
                {
                    "id": 0,
                    "platform": "cpu",
                    "kind": "cpu",
                    "bytes_limit": None,
                }
            ],
            "jax_version": "synthetic",
            "jaxlib_version": "synthetic",
            "numpy_version": "synthetic",
            "python_cache_tag": "cpython-test",
            "python_executable": "/synthetic/python",
            "python_prefix": "/synthetic",
            "python_version": [3, 12, 0],
        },
        "requirements": {
            "device_count": 1,
            "device_kind": None,
            "minimum_device_memory_bytes": 0,
            "materialization_cache": {
                "mode": "direct-authenticated",
                "shard_size": 256,
            },
        },
    }
    contract = XP.build_run_contract(
        config=config,
        architecture=architecture_identity,
        parent=parent,
        data_attestation=data,
        epoch_plan=plan,
        shared_cache=None,
        source=source,
        runtime=runtime,
        initialization_lineage=_pilot_initialization(
            architecture, config, parent
        ),
    )
    return contract, config, root


@pytest.mark.parametrize("architecture", XP.ARCHITECTURES)
def test_synthetic_pilot_contract_is_fully_recomputed_and_provenanced(
    tmp_path,
    architecture,
):
    contract, config, root = _synthetic_pilot_contract(
        tmp_path, architecture
    )
    loaded = E.validate_checkpoint_contract(
        contract,
        expected_config_sha256=config.sha256,
        expected_source_sha256=contract["source"]["source_sha256"],
        expected_active_depth=3,
        root=root,
    )
    assert loaded == config
    name, _, spec = E.checkpoint_architecture_components(loaded)
    assert name == architecture
    assert spec.parameter_count() == contract["model"]["parameter_count"]
    assert E.checkpoint_objective_config(loaded).build_decision_coefficient == 0.0
    assert E.checkpoint_objective_config(loaded).build_positive_weight == 1.0
    provenance = E.checkpoint_training_provenance(contract, loaded)
    assert provenance["training_kind"] == "experimental-pilot"
    assert provenance["architecture"] == architecture
    assert provenance["microbatch_size"] == 1
    assert provenance["gradient_accumulation_steps"] == 8
    assert provenance["effective_batch_size"] == 8
    assert provenance["optimizer_schedule"]["learning_rate"] == 1.0e-5
    assert provenance["build_auxiliary"] == contract["pilot"][
        "build_auxiliary"
    ]
    assert E.evaluation_model_identity(contract, loaded)["semantic_sha256"] == (
        config.architecture_semantic_sha256
    )


@pytest.mark.parametrize("architecture", XP.ARCHITECTURES)
def test_pilot_actor_forward_dispatches_exact_network_and_spec(
    tmp_path,
    monkeypatch,
    architecture,
):
    _, config, _ = _synthetic_pilot_contract(tmp_path, architecture)
    name, network, spec = E.checkpoint_architecture_components(config)
    observed = []

    def fake_forward(
        params,
        inputs,
        selected_spec,
        *,
        active_depth,
        compute_dtype,
    ):
        observed.append(
            (params, inputs, selected_spec, active_depth, compute_dtype)
        )
        return "sentinel-output"

    monkeypatch.setattr(network, "actor_forward", fake_forward)
    assert E.checkpoint_actor_forward(
        "params",
        "inputs",
        config,
        active_depth=3,
        compute_dtype=jnp.float32,
    ) == "sentinel-output"
    assert name == architecture
    assert observed == [("params", "inputs", spec, 3, jnp.float32)]


def test_synthetic_pilot_contract_components_fail_closed(tmp_path):
    contract, config, root = _synthetic_pilot_contract(
        tmp_path, "adaptive-role"
    )
    mutations = []
    value = copy.deepcopy(contract)
    value["pilot"]["immutable_v2_parent"]["checkpoint_sha256"] = "9" * 64
    mutations.append(value)
    value = copy.deepcopy(contract)
    value["model"]["parameter_count"] += 1
    mutations.append(value)
    value = copy.deepcopy(contract)
    value["pilot"]["initialization"]["fresh_tensor_count"] += 1
    mutations.append(value)
    value = copy.deepcopy(contract)
    value["pilot"]["build_auxiliary"]["build_positive_weight"] = 32.0
    mutations.append(value)
    value = copy.deepcopy(contract)
    value["pilot"]["shared_cache"] = {}
    mutations.append(value)
    value = copy.deepcopy(contract)
    value["pilot"]["version"] = 1
    mutations.append(value)
    value = copy.deepcopy(contract)
    value["pilot"]["gradient_accumulation_steps"] = 1
    mutations.append(value)
    value = copy.deepcopy(contract)
    value["pilot"]["optimizer_schedule"]["learning_rate"] = 3.0e-5
    mutations.append(value)
    value = copy.deepcopy(contract)
    value["pilot"]["checkpoint_window"] = "partial-window-allowed"
    mutations.append(value)
    value = copy.deepcopy(contract)
    value["runtime"]["requirements"]["materialization_cache"]["mode"] = (
        "shared-read-only"
    )
    mutations.append(value)
    value = copy.deepcopy(contract)
    value["config"]["objective"]["build_positive_weight"] = 32.0
    mutations.append(value)
    for mutated in mutations:
        with pytest.raises(E.EvaluationContractError):
            E.validate_checkpoint_contract(
                _rebind_contract(mutated),
                expected_config_sha256=config.sha256,
                expected_source_sha256=contract["source"]["source_sha256"],
                expected_active_depth=3,
                root=root,
            )
    dependency = root / PILOT_RUN.SOURCE_FILES[0]
    original = dependency.read_bytes()
    dependency.write_bytes(original + b"# tampered\n")
    try:
        with pytest.raises(E.EvaluationContractError, match="live source"):
            E.validate_checkpoint_contract(
                contract,
                expected_config_sha256=config.sha256,
                expected_source_sha256=contract["source"]["source_sha256"],
                expected_active_depth=3,
                root=root,
            )
    finally:
        dependency.write_bytes(original)


def _pilot_abstract_parameters(architecture: str):
    if architecture == "patch49-reset":
        return jax.eval_shape(
            lambda key: N.init_actor(key, DEFAULT_SPEC),
            jax.random.PRNGKey(0),
        )
    if architecture == "adaptive-role":
        return AR.abstract_parameters(ADAPTIVE_ROLE_DEFAULT_SPEC)
    if architecture == "cell-region-k32":
        return CR.abstract_parameters(CELL_REGION_K32_SPEC)
    raise AssertionError(architecture)


@pytest.mark.parametrize("architecture", XP.ARCHITECTURES)
@pytest.mark.parametrize("generation", (0, 1))
def test_synthetic_pilot_generation_zero_and_one_state_preflight(
    tmp_path,
    architecture,
    generation,
):
    contract, config, _ = _synthetic_pilot_contract(tmp_path, architecture)
    params = _pilot_abstract_parameters(architecture)
    step = generation
    examples_seen = generation * config.gradient_accumulation_steps
    state = BC.BCTrainState(
        params=params,
        optimizer=L.AdamState(
            first_moment=params,
            second_moment=params,
            count=jnp.asarray(step, jnp.int32),
        ),
        step=jnp.asarray(step, jnp.int32),
        examples_seen=jnp.asarray(examples_seen, jnp.uint32),
        sampler_epoch=jnp.asarray(0, jnp.int32),
        sampler_cursor=jnp.asarray(examples_seen, jnp.int32),
        rng_key=jnp.asarray((1, 2), jnp.uint32),
    )
    metadata = {
        "step": step,
        "examples_seen": examples_seen,
        "optimizer_step": step,
        "sampler_epoch": 0,
        "sampler_cursor": examples_seen,
        "gradient_accumulation_steps": 8,
        "epoch_plan_sha256": contract["pilot"]["epoch_plan"]["sha256"],
        "architecture_semantic_sha256": config.architecture_semantic_sha256,
        "parent_checkpoint_sha256": contract["pilot"][
            "immutable_v2_parent"
        ]["checkpoint_sha256"],
        "shared_cache_payload_sha256": None,
        "rolling_slot": generation % 2,
        "save_generation": generation,
    }
    summary = E.validate_checkpoint_state(
        state,
        config=config,
        metadata=metadata,
        contract=contract,
    )
    assert summary["architecture"] == architecture
    assert summary["step"] == step
    assert summary["save_generation"] == generation
    bad = dict(metadata)
    bad["architecture_semantic_sha256"] = "0" * 64
    with pytest.raises(E.EvaluationContractError, match="metadata"):
        E.validate_checkpoint_state(
            state,
            config=config,
            metadata=bad,
            contract=contract,
        )
    bad_accumulation = dict(metadata)
    bad_accumulation["gradient_accumulation_steps"] = 1
    with pytest.raises(E.EvaluationContractError, match="metadata"):
        E.validate_checkpoint_state(
            state,
            config=config,
            metadata=bad_accumulation,
            contract=contract,
        )
    bad_examples = state._replace(
        examples_seen=jnp.asarray(examples_seen + 1, jnp.uint32)
    )
    with pytest.raises(E.EvaluationContractError, match="update/example clocks"):
        E.validate_checkpoint_state(
            bad_examples,
            config=config,
            metadata=metadata,
            contract=contract,
        )


_REAL_PILOT_PREFLIGHTS = (
    (
        "patch49-reset",
        "lg45_patch49_reset_b1_archscreen_c0w1_20260813",
        "fdd584916bf54d95ab13c01b4247f8387aa1452c1bb25503d754e3b03eb3082d",
        "d36585c20e35d6330c5cc149e71f59d3009dbb84d9147edfe0b84b3c9cbfbc37",
        "459a0d01d1c757dba28559bb5d3e14b55cc764d6147c8fd5b9ca880a10c7809e",
        "032dc79e0294ea261eaa3d7e70c98e11ce91185f861db0d79209fa5abb24502d",
    ),
    (
        "adaptive-role",
        "lg45_adaptive_role_b1_archscreen_c0w1_20260813",
        "8608735e1e6c1d2df07c20c51268072b2578fb2c705aabb9bf57909d9eddc4bb",
        "a0f5ec62ce20a937bfe0fd267e0dce5f0c06acee9e8cba80178c921b6d3df080",
        "600889205982992fb6fb258fe5ee6d52454a1af836b752acc90bd11dcf66952c",
        "6976f557eca89c1eee90aa70e961d490897c4c186e7aab21311011e26cbee7ca",
    ),
    (
        "cell-region-k32",
        "lg45_cell_region_k32_b1_archscreen_c0w1_20260813",
        "0d465eb2054cd2564c70f635c33f6535bd53ce98dabc7dcba08c89872d1c535b",
        "389d5533cc1b6a14d49765b7ae724200359880567e50f43841f22af7ea28e76a",
        "9e5189d26a6c4edbe655639f13b013764a10b3a51fa27e45cb92e604c6b9ff14",
        "c8c9caef973eb30d4943ecd1062220f49499f770e5848fa62224cc6b5aa447b8",
    ),
)


@pytest.mark.parametrize(
    "run_name",
    (
        "lg45_patch49_reset_b1_smoke_20260813",
        "lg45_adaptive_role_b1_coeff0_current_20260813",
        "lg45_cell_region_k32_b1_coeff0_current_20260813",
    ),
)
def test_pre_build_aux_pilot_contracts_are_rejected_as_stale(run_name):
    path = CLI.ROOT / "artifacts" / run_name / "contract.json"
    if not path.is_file():
        pytest.skip("stale pilot fixture is not present")
    contract = json.loads(path.read_bytes())
    with pytest.raises(E.EvaluationContractError, match="config fields mismatch"):
        E.validate_checkpoint_contract(
            contract,
            expected_config_sha256=contract["config_sha256"],
            expected_source_sha256=contract["source"]["source_sha256"],
            expected_active_depth=3,
            root=CLI.ROOT,
        )


@pytest.mark.parametrize(
    (
        "architecture",
        "run_name",
        "contract_sha256",
        "config_sha256",
        "generation_zero_sha256",
        "generation_one_sha256",
    ),
    _REAL_PILOT_PREFLIGHTS,
)
def test_real_pilot_v1_contracts_are_rejected_after_accumulation_abi_bump(
    architecture,
    run_name,
    contract_sha256,
    config_sha256,
    generation_zero_sha256,
    generation_one_sha256,
):
    del architecture, contract_sha256, config_sha256
    del generation_zero_sha256, generation_one_sha256
    run = CLI.ROOT / "artifacts" / run_name
    contract_path = run / "contract.json"
    if not contract_path.is_file():
        pytest.skip("sealed pilot-v1 contract is not present")
    contract = json.loads(contract_path.read_bytes())
    assert contract["config"]["version"] == 1
    assert contract["pilot"]["version"] == 1
    with pytest.raises(E.EvaluationContractError, match="config fields mismatch"):
        E.validate_checkpoint_contract(
            contract,
            expected_config_sha256=contract["config_sha256"],
            expected_source_sha256=contract["source"]["source_sha256"],
            expected_active_depth=3,
            root=CLI.ROOT,
        )


def test_historical_pilot_v1_report_remains_digest_revalidatable():
    path = (
        CLI.ROOT
        / "artifacts"
        / "lg45_eval_patch49_reset_step512_archscreen_c0w1_development_20260813.json"
    )
    if not path.is_file():
        pytest.skip("sealed historical pilot-v1 report is not present")
    report = json.loads(path.read_bytes())
    validated = E.validate_report(report)
    assert validated["report_sha256"] == (
        "6a51d69c88475a9be57c26826e310bfc395cee44f08900a442c99e1489c4933f"
    )
    assert validated["checkpoint_training_provenance"]["training_kind"] == (
        "experimental-pilot"
    )


def test_native_manifest_validation_is_exact_without_initializing_full_tree():
    sizes = [1] * 191 + [45_933_583 - 191]
    entries = tuple(
        N.NativeTensorManifestEntry(f"tensor-{index}", (size,), size, "float32")
        for index, size in enumerate(sizes)
    )
    E.validate_native_manifest(entries, entries)
    altered = list(entries)
    altered[0] = N.NativeTensorManifestEntry("wrong", (1,), 1, "float32")
    with pytest.raises(E.EvaluationContractError, match="tree/shape"):
        E.validate_native_manifest(tuple(altered), entries)


def test_expected_manifest_and_checkpoint_state_validation_are_shape_only():
    manifest = E.expected_native_manifest()
    assert len(manifest) == 192
    assert sum(item.size for item in manifest) == 45_933_583
    shapes = jax.eval_shape(
        lambda key: N.init_actor(key, DEFAULT_SPEC), jax.random.PRNGKey(0)
    )
    config = BC.BCConfig(batch_size=2, plan_samples=4)
    state = BC.BCTrainState(
        params=shapes,
        optimizer=L.AdamState(
            first_moment=shapes,
            second_moment=shapes,
            count=jnp.asarray(0, jnp.int32),
        ),
        step=jnp.asarray(0, jnp.int32),
        examples_seen=jnp.asarray(0, jnp.uint32),
        sampler_epoch=jnp.asarray(0, jnp.int32),
        sampler_cursor=jnp.asarray(0, jnp.int32),
        rng_key=jnp.asarray((1, 2), jnp.uint32),
    )
    summary = E.validate_checkpoint_state(
        state, config=config, metadata={"step": 0}
    )
    assert summary["parameter_count"] == 45_933_583
    assert summary["native_tensors"] == 192
    assert summary["full_blocks"] == 11


def test_report_is_digest_bound_atomic_and_fresh(tmp_path):
    report = E.bind_report(
        {
            "format": E.REPORT_FORMAT,
            "version": E.REPORT_VERSION,
            "provenance": {"paired_game_eval": False},
        }
    )
    destination = tmp_path / "report.json"
    E.write_report_atomic(destination, report)
    assert E.validate_report(json.loads(destination.read_text())) == report
    with pytest.raises(FileExistsError, match="fresh"):
        E.write_report_atomic(destination, report)
    tampered = dict(report)
    tampered["provenance"] = {"paired_game_eval": True}
    with pytest.raises(E.EvaluationContractError, match="digest"):
        E.validate_report(tampered)


def test_cli_requires_explicit_platform_and_bounds_batch_size(tmp_path):
    parser = CLI.build_parser()
    required = [
        "--checkpoint", str(tmp_path / "checkpoint"),
        "--checkpoint-sha256", "1" * 64,
        "--checkpoint-contract-sha256", "2" * 64,
        "--checkpoint-config-sha256", "3" * 64,
        "--checkpoint-source-sha256", "4" * 64,
        "--active-depth", "3",
        "--split-manifest", str(tmp_path / "split"),
        "--split-manifest-sha256", "5" * 64,
        "--split", "development",
        "--out-report", str(tmp_path / "report"),
    ]
    with pytest.raises(SystemExit):
        parser.parse_args(required)
    args = parser.parse_args([*required, "--platform", "gpu", "--batch-size", "16"])
    assert args.platform == "gpu" and args.batch_size == 16
    with pytest.raises(SystemExit):
        parser.parse_args([*required, "--platform", "cpu", "--batch-size", "32"])
