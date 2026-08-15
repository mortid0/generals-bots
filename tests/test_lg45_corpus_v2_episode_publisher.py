"""Flat episode schema, materializer, and exact-resume publisher tests."""

from __future__ import annotations

import copy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import lg45_materialize_v2_episode_corpus as CLI
from training.lg45 import corpus_format as CF
from training.lg45 import corpus_v2_admission as A
from training.lg45 import corpus_v2_episode_compactor as E
from training.lg45 import corpus_v2_episode_materializer as M
from training.lg45 import corpus_v2_episode_publisher as W
from training.lg45 import corpus_v2_episode_schema as S
from training.lg45 import corpus_v2_exact_subset_oracle as X
from training.lg45 import corpus_v2_labels as L
from training.lg45 import corpus_v2_parallel_labels as P
from training.lg45 import corpus_v2_strata as G


def _source_contract() -> tuple[dict, dict]:
    descriptor = {
        "format": E.FORMAT,
        "source_snapshot": {
            "generation_split": "train",
            "snapshot_sha256": "1" * 64,
            "stratum_registry_sha256": G.registry_sha256(),
        },
        "version": E.VERSION,
    }
    source_run = {
        **descriptor,
        "contract_sha256": CF.sha256_bytes(CF.canonical_json(descriptor)),
    }
    manifest_descriptor = {
        "actor_turns": 6,
        "complete": True,
        "content_root_sha256": "2" * 64,
        "contract_sha256": source_run["contract_sha256"],
        "episode_count": 1,
        "format": E.FORMAT,
        "no_padding": True,
        "production_admissible": False,
        "purpose": "test complete-episode source",
        "shard_count": 1,
        "source_snapshot_sha256": "1" * 64,
        "transitions": 3,
        "version": E.VERSION,
    }
    source_manifest = {
        **manifest_descriptor,
        "manifest_sha256": CF.sha256_bytes(
            CF.canonical_json(manifest_descriptor)
        ),
    }
    return source_run, source_manifest


def _raw_pair() -> tuple[dict, dict, M.EpisodeMaterializedPair, dict, dict]:
    turns, height, width = 3, 5, 5
    source_run, source_manifest = _source_contract()
    episode_id = "3" * 64
    wire_shape = (turns, 2, height, width)
    wire_type = np.full(wire_shape, L.TYPE_PLAIN, dtype=np.uint8)
    wire_owner = np.zeros(wire_shape, dtype=np.uint8)
    wire_army = np.zeros(wire_shape, dtype=np.int32)
    generals = np.asarray([[0, 0], [4, 4]], dtype=np.int16)
    state_armies = np.zeros((turns, height, width), dtype=np.int32)
    state_ownership = np.zeros((turns, 2, height, width), dtype=bool)
    for tick in range(turns):
        for seat, (row, column) in enumerate(generals):
            state_armies[tick, row, column] = 5
            state_ownership[tick, seat, row, column] = True
            wire_type[tick, seat, row, column] = L.TYPE_GENERAL
            wire_owner[tick, seat, row, column] = L.OWNER_ME
            wire_army[tick, seat, row, column] = 5
    terminated = np.zeros((turns,), dtype=np.uint8)
    terminated[-1] = 1
    winner = np.full((turns,), -1, dtype=np.int8)
    winner[-1] = 0
    actions = np.broadcast_to(
        np.asarray([L.KIND_PASS, 0, 0, 0, 0], dtype=np.int16),
        (turns, 2, 5),
    ).copy()
    raw = {
        "actions": actions,
        "behavior_log_probability": np.zeros((turns, 2), dtype=np.float32),
        "behavior_policy_id": np.ones((turns, 2), dtype=np.uint16),
        "behavior_route_id": np.ones((turns, 2), dtype=np.uint16),
        "behavior_value": np.zeros((turns, 2), dtype=np.float32),
        "behavior_value_valid": np.zeros((turns, 2), dtype=np.uint8),
        "build_eligible": np.zeros((turns, 2), dtype=np.uint8),
        E.METADATA_MEMBER: CF.metadata_array(
            {"contract_sha256": source_run["contract_sha256"]}
        ),
        E.EPISODES_MEMBER: CF.metadata_array(
            {"episodes": [{"episode_id": episode_id}]}
        ),
        "episode_lane": np.zeros((turns,), dtype=np.uint16),
        E.OFFSETS_MEMBER: np.asarray([0, turns], dtype=np.uint32),
        "episode_reset": np.asarray([1, 0, 0], dtype=np.uint8),
        "episode_sequence": np.zeros((turns,), dtype=np.uint32),
        "episode_step": np.arange(turns, dtype=np.uint16),
        "generation_stratum_id": np.ones((turns, 2), dtype=np.uint16),
        "generation_matched_group_id": np.ones((turns,), dtype=np.uint64),
        "generation_matched_member": np.zeros((turns,), dtype=np.uint8),
        "generation_focal_seat": np.zeros((turns,), dtype=np.uint8),
        "generation_provenance_id": np.ones((turns,), dtype=np.uint8),
        "legal_build_count": np.zeros((turns, 2), dtype=np.uint16),
        "next_armies": state_armies.copy(),
        "next_castles": np.zeros((turns, height, width), dtype=bool),
        "next_ownership": state_ownership.copy(),
        "next_time": np.arange(1, turns + 1, dtype=np.int32),
        "next_winner": winner.astype(np.int32),
        "pool_slot": np.zeros((turns,), dtype=np.uint32),
        "state_armies": state_armies,
        "state_castles": np.zeros((turns, height, width), dtype=bool),
        "state_general_positions": np.broadcast_to(
            generals, (turns, 2, 2)
        ).copy(),
        "state_grid_dims": np.full((turns, 2), 5, dtype=np.int16),
        "state_ownership": state_ownership,
        "state_time": np.arange(turns, dtype=np.uint16),
        "state_winner": np.full((turns,), -1, dtype=np.int8),
        "terminated": terminated,
        "truncated": np.zeros((turns,), dtype=np.uint8),
        "winner": winner,
        "wire_army": wire_army,
        "wire_my_army": np.full((turns, 2), 5, dtype=np.int32),
        "wire_my_land": np.ones((turns, 2), dtype=np.uint16),
        "wire_opp_army": np.full((turns, 2), 5, dtype=np.int32),
        "wire_opp_land": np.ones((turns, 2), dtype=np.uint16),
        "wire_owner": wire_owner,
        "wire_turn": np.broadcast_to(
            np.arange(turns, dtype=np.uint16)[:, None], (turns, 2)
        ).copy(),
        "wire_type": wire_type,
    }
    board = {
        "state_mountains": np.zeros((1, height, width), dtype=bool),
    }
    materializer = M.build_contract(
        compaction_contract_sha256=source_run["contract_sha256"],
        board_table_sha256=CF.array_payload_sha256(board),
        rules_sha256="4" * 64,
        source_binding_sha256="5" * 64,
        counterfactual_oracle_id=A.ORACLE_ABSENT,
        generation_split="train",
        stratum_registry_sha256=G.registry_sha256(),
    )
    tasks = P.tasks_from_compacted_arrays(raw, board)
    labels = P.label_tasks(tasks, workers=1, reserved_cpus=0)
    raw_sha = "6" * 64
    raw_payload = CF.array_payload_sha256(raw)
    pair = M.assemble_engineering_pair(
        raw,
        labels,
        contract=materializer,
        raw_compaction_sha256=raw_sha,
        raw_compaction_payload_sha256=raw_payload,
        shard_index=0,
    )
    return materializer, raw, pair, source_run, source_manifest


def _copy(arrays: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {name: np.asarray(value).copy() for name, value in arrays.items()}


def test_flat_pair_separates_truth_and_rejects_metadata_or_terminal_tampering():
    _, _, pair, _, _ = _raw_pair()
    assert S.validate_pair(
        pair.public, pair.privileged, require_complete_labels=False
    ) == {
        "actor_turns": 6,
        "episode_count": 1,
        "pair_sha256": pair.pair_sha256,
        "transitions": 3,
    }
    assert not any(name.startswith("state_") for name in pair.public)
    assert "actions" not in pair.privileged
    assert int(pair.privileged["capture_within_32_valid"].min()) == 1
    assert int(pair.privileged["latest_recoverable_tick_valid"].max()) == 0

    changed = _copy(pair.public)
    metadata = CF.decode_metadata(changed["metadata_json"])
    metadata["coverage"]["first_contact"] += 1
    changed["metadata_json"] = CF.metadata_array(metadata)
    with pytest.raises(S.EpisodeSchemaError, match="coverage"):
        S.validate_pair(changed, pair.privileged, require_complete_labels=False)

    changed = _copy(pair.public)
    changed["terminal_result"][-1, 0] = -1
    with pytest.raises(S.EpisodeSchemaError, match="terminal_result"):
        S.validate_pair(changed, pair.privileged, require_complete_labels=False)

    changed = _copy(pair.public)
    changed["territory_contact"][0, 0] = 1
    with pytest.raises(S.EpisodeSchemaError, match="territory_contact"):
        S.validate_pair(changed, pair.privileged, require_complete_labels=False)

    changed = _copy(pair.public)
    changed["first_contact"][0, 0] = 1
    with pytest.raises(S.EpisodeSchemaError, match="first_contact"):
        S.validate_pair(changed, pair.privileged, require_complete_labels=False)

    assert S.VERSION == 3


def test_publisher_adopts_crash_after_archives_and_exact_resume_is_noop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    materializer, raw, pair, source_run, source_manifest = _raw_pair()
    contract = W.build_run_contract(
        materializer, source_run, source_manifest, compress=True
    )
    root = tmp_path / "published"
    original = CF.write_json_atomic
    with W.EpisodePairWriter(root, contract, resume=False) as writer:
        def fail_progress(path, value, *, replace=True):
            if Path(path).name == W.PROGRESS_FILE:
                raise RuntimeError("injected after archive pair")
            return original(path, value, replace=replace)

        monkeypatch.setattr(CF, "write_json_atomic", fail_progress)
        with pytest.raises(RuntimeError, match="injected"):
            writer.append(
                0,
                pair.public,
                pair.privileged,
                expected_raw_sha256="6" * 64,
                expected_raw_payload_sha256=CF.array_payload_sha256(raw),
            )
    monkeypatch.setattr(CF, "write_json_atomic", original)
    public_sha = CF.file_sha256(root / W.PUBLIC_DIRECTORY / W.public_name(0))
    privileged_sha = CF.file_sha256(
        root / W.PRIVILEGED_DIRECTORY / W.privileged_name(0)
    )
    with W.EpisodePairWriter(root, contract, resume=True) as writer:
        entry = writer.append(
            0,
            pair.public,
            pair.privileged,
            expected_raw_sha256="6" * 64,
            expected_raw_payload_sha256=CF.array_payload_sha256(raw),
        )
        assert entry["public"]["sha256"] == public_sha
        assert entry["privileged"]["sha256"] == privileged_sha
        assert len(entry["stratum_records"]) == 1
        assert entry["stratum_records"][0]["provenance_id"] == 1
        assert len(entry["stratum_records_sha256"]) == 64
        manifest = writer.complete()
        assert manifest["production_admissible"] is False
        assert manifest["counterfactual_oracle_id"] == A.ORACLE_ABSENT
        assert manifest["ledger"]["complete_episodes"] == 1
        assert manifest["stratum_registry_sha256"] == G.registry_sha256()
        assert manifest["strata_ledger"]["authenticated_episode_count"] == 0
        assert manifest["strata_ledger"]["incomplete_episode_count"] == 1
        assert manifest["strata_ledger_sha256"] == manifest["strata_ledger"][
            "ledger_sha256"
        ]
    progress_before = (root / W.PROGRESS_FILE).read_bytes()
    with W.EpisodePairWriter(root, contract, resume=True) as writer:
        assert writer.next_sequence == 1
        assert writer.complete() == manifest
    assert (root / W.PROGRESS_FILE).read_bytes() == progress_before


def test_publisher_rejects_out_of_order_and_next_archive_collision(tmp_path: Path):
    materializer, raw, pair, source_run, source_manifest = _raw_pair()
    contract = W.build_run_contract(
        materializer, source_run, source_manifest, compress=False
    )
    root = tmp_path / "published"
    with W.EpisodePairWriter(root, contract, resume=False) as writer:
        with pytest.raises(W.EpisodePublisherError, match="strictly in order"):
            writer.append(
                1,
                pair.public,
                pair.privileged,
                expected_raw_sha256="6" * 64,
                expected_raw_payload_sha256=CF.array_payload_sha256(raw),
            )
        CF.write_archive_atomic(
            root / W.PUBLIC_DIRECTORY / W.public_name(0),
            {"wrong": np.asarray([1], dtype=np.uint8)},
            compress=False,
        )
        with pytest.raises(W.EpisodePublisherError, match="payload collision"):
            writer.append(
                0,
                pair.public,
                pair.privileged,
                expected_raw_sha256="6" * 64,
                expected_raw_payload_sha256=CF.array_payload_sha256(raw),
            )


def test_named_truthful_subset_publishes_partial_labels_but_cannot_be_admitted(
    tmp_path: Path,
):
    _, raw, _, source_run, source_manifest = _raw_pair()
    raw["wire_type"][:, :, 0, 1] = L.TYPE_FOG
    raw["wire_owner"][:, :, 0, 1] = L.OWNER_NEUTRAL
    raw["wire_army"][:, :, 0, 1] = 0
    board = {"state_mountains": np.zeros((1, 5, 5), dtype=bool)}
    spec = X.worker_spec(
        X.ExactSubsetConfig(horizon=1, max_transitions_per_certificate=32)
    )
    with pytest.raises(
        M.EpisodeMaterializationError, match="manifest-bound worker spec"
    ):
        M.build_contract(
            compaction_contract_sha256=source_run["contract_sha256"],
            board_table_sha256=CF.array_payload_sha256(board),
            rules_sha256="4" * 64,
            source_binding_sha256="5" * 64,
            counterfactual_oracle_id=spec["oracle_id"],
            generation_split="train",
            stratum_registry_sha256=G.registry_sha256(),
            production_complete_labels=False,
        )
    materializer = M.build_contract(
        compaction_contract_sha256=source_run["contract_sha256"],
        board_table_sha256=CF.array_payload_sha256(board),
        rules_sha256="4" * 64,
        source_binding_sha256="5" * 64,
        counterfactual_oracle_id=spec["oracle_id"],
        generation_split="train",
        stratum_registry_sha256=G.registry_sha256(),
        production_complete_labels=False,
        counterfactual_semantics=X.counterfactual_semantics(spec),
        counterfactual_oracle_worker_spec=spec,
    )
    tasks = P.tasks_from_compacted_arrays(
        raw, board, oracle_worker_spec=spec
    )
    labels = P.label_tasks(tasks, workers=1, reserved_cpus=0)
    assert all(result.oracle_id == spec["oracle_id"] for result in labels)
    pair = M.assemble_engineering_pair(
        raw,
        labels,
        contract=materializer,
        raw_compaction_sha256="6" * 64,
        raw_compaction_payload_sha256=CF.array_payload_sha256(raw),
        shard_index=0,
    )
    metadata = CF.decode_metadata(pair.privileged["metadata_json"])
    assert metadata["counterfactual_oracle_id"] == spec["oracle_id"]
    assert not pair.complete_labels
    recoverable_valid = pair.privileged["latest_recoverable_tick_valid"]
    assert np.any(recoverable_valid)
    assert np.any(recoverable_valid == 0)
    S.validate_pair(pair.public, pair.privileged, require_complete_labels=False)
    with pytest.raises(S.EpisodeSchemaError, match="admission flag"):
        S.validate_pair(pair.public, pair.privileged, require_complete_labels=True)

    contract = W.build_run_contract(
        materializer, source_run, source_manifest, compress=False
    )
    assert contract["materializer_contract"][
        "counterfactual_oracle_worker_spec"
    ] == spec
    tampered = copy.deepcopy(contract)
    tampered["materializer_contract"][
        "counterfactual_oracle_worker_spec"
    ]["config"]["horizon"] += 1
    with pytest.raises(W.EpisodePublisherError, match="embedded materializer"):
        W.validate_run_contract(tampered)
    root = tmp_path / "named-partial"
    with W.EpisodePairWriter(root, contract, resume=False) as writer:
        writer.append(
            0,
            pair.public,
            pair.privileged,
            expected_raw_sha256="6" * 64,
            expected_raw_payload_sha256=CF.array_payload_sha256(raw),
        )
        manifest = writer.complete()
    assert manifest["counterfactual_oracle_id"] == spec["oracle_id"]
    assert manifest["production_admissible"] is False
    assert 0 < manifest["ledger"]["recoverability_valid"] < 6


def test_guarded_cli_resolves_only_absent_or_manifest_bound_exact_subset():
    absent = SimpleNamespace(
        counterfactual_oracle=A.ORACLE_ABSENT,
        exact_subset_horizon=None,
        exact_subset_max_transitions_per_certificate=None,
    )
    oracle_id, worker_spec, semantics = CLI._oracle_binding(absent)
    assert oracle_id == A.ORACLE_ABSENT
    assert worker_spec is None
    assert "unknown and invalid" in semantics

    exact = SimpleNamespace(
        counterfactual_oracle="exact-subset",
        exact_subset_horizon=2,
        exact_subset_max_transitions_per_certificate=64,
    )
    oracle_id, worker_spec, semantics = CLI._oracle_binding(exact)
    assert worker_spec is not None
    assert worker_spec["oracle_id"] == oracle_id
    assert worker_spec["config"] == {
        "horizon": 2,
        "max_transitions_per_certificate": 64,
    }
    assert "partial exact-rule" in semantics

    absent.exact_subset_horizon = 1
    with pytest.raises(SystemExit, match="cannot be used with the absent"):
        CLI._oracle_binding(absent)
