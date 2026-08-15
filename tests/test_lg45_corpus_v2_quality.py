"""Focused read-only corpus QA authentication and drift tests."""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from tests.test_lg45_corpus_v2_episode_compactor import _source
from tests.test_lg45_corpus_v2_episode_publisher import _raw_pair
from tests.test_lg45_corpus_v2_matched_source import (
    CONTEXT as MATCHED_CONTEXT,
    _source as _matched_replay_source,
)
from training.lg45 import corpus_format as CF
from training.lg45 import corpus_v2_episode_compactor as E
from training.lg45 import corpus_v2_episode_publisher as P
from training.lg45 import corpus_v2_matched_compactor as MC
from training.lg45 import corpus_v2_matched_source as M
from training.lg45 import corpus_v2_quality as Q


def _board_root(root: Path, *, heldout: bool = False) -> tuple[Path, str, str]:
    root.mkdir()
    height = width = 5
    mountains = np.zeros((1, height, width), dtype=bool)
    generals = np.asarray([[[0, 0], [4, 4]]], dtype=np.int32)
    digest = CF.canonical_board_sha256(mountains[0], generals[0], (height, width))
    pair_sha = "1" * 64
    contract_sha = "2" * 64
    common = {
        "contract_sha256": contract_sha,
        "format": CF.BOARD_FORMAT,
        "pair_sha256": pair_sha,
        "version": CF.BOARD_FORMAT_VERSION,
    }
    public = {
        "metadata_json": CF.metadata_array({**common, "kind": "public"}),
        "pool_slot": np.asarray([0], dtype=np.uint32),
        "board_sha256": np.asarray([digest], dtype="S64"),
        "candidate_index": np.asarray([0], dtype=np.uint64),
        "grid_dims": np.asarray([[height, width]], dtype=np.uint8),
    }
    general_mask = np.zeros_like(mountains)
    general_mask[0, 0, 0] = True
    general_mask[0, 4, 4] = True
    ownership = np.zeros((1, 2, height, width), dtype=bool)
    ownership[0, 0, 0, 0] = True
    ownership[0, 1, 4, 4] = True
    privileged = {
        "metadata_json": CF.metadata_array({**common, "kind": "privileged"}),
        "state_armies": general_mask.astype(np.int32),
        "state_ownership": ownership,
        "state_ownership_neutral": ~general_mask,
        "state_generals": general_mask,
        "state_castles": np.zeros_like(mountains),
        "state_mountains": mountains,
        "state_passable": ~mountains,
        "state_general_positions": generals,
        "state_grid_dims": np.asarray([[height, width]], dtype=np.int32),
        "state_time": np.zeros((1,), dtype=np.int32),
        "state_winner": np.full((1,), -1, dtype=np.int32),
        "state_pool_idx": np.zeros((1,), dtype=np.int32),
    }
    public_attestation = CF.write_archive_atomic(
        root / "boards-public.npz", public, compress=True
    )
    privileged_attestation = CF.write_archive_atomic(
        root / "boards-privileged.npz", privileged, compress=True
    )
    attestation = {
        "board_count": 1,
        "board_digest_root": CF.board_digest_root([digest]),
        "pair_sha256": pair_sha,
        "privileged": privileged_attestation,
        "public": public_attestation,
    }
    CF.write_json_atomic(root / "boards.json", attestation, replace=False)
    excluded = digest if heldout else "f" * 64
    return root, CF.array_payload_sha256(privileged), excluded


def _board_table_for_pair(pair) -> Q.BoardTable:
    return Q.BoardTable(
        root=Path("/test/board"),
        split="train",
        digests=("a" * 64,),
        mountains=np.zeros((1, 5, 5), dtype=bool),
        general_positions=np.asarray([[[0, 0], [4, 4]]], dtype=np.int32),
        grid_dims=np.asarray([[5, 5]], dtype=np.int32),
        payload_sha256=CF.decode_metadata(pair.public["metadata_json"])[
            "board_table_sha256"
        ],
        archive_bytes=0,
        attestation={},
    )


def test_board_attestation_recomputes_truth_and_rejects_heldout_overlap(tmp_path):
    root, payload, excluded = _board_root(tmp_path / "boards")
    board = Q.authenticate_board_table(
        root,
        expected_payload_sha256=payload,
        generation_split=CF.split_for_board(
            CF.load_archive(root / "boards-public.npz")["board_sha256"][0].decode()
        ),
        heldout_digests=frozenset({excluded}),
    )
    assert len(board.digests) == 1
    with pytest.raises(Q.CorpusQualityError, match="held-out union"):
        Q.authenticate_board_table(
            root,
            expected_payload_sha256=payload,
            generation_split=board.split,
            heldout_digests=frozenset(board.digests),
        )


def test_source_and_compaction_chains_are_read_only_and_deep_authenticated(tmp_path):
    source_root = _source(tmp_path / "source")
    compaction_root = tmp_path / "compaction"
    E.compact_complete_episodes(
        source_root, compaction_root, max_transitions=8, resume=False
    )
    before = {
        str(path.relative_to(tmp_path)): CF.file_sha256(path)
        for path in tmp_path.rglob("*")
        if path.is_file()
    }
    source = Q.authenticate_source(source_root)
    compacted = Q.authenticate_compaction(
        compaction_root, source=source, selected_indices=(0, 1)
    )
    deep = Q.authenticate_source_chunks(
        source_root, source, compacted["source_sequences"]
    )
    after = {
        str(path.relative_to(tmp_path)): CF.file_sha256(path)
        for path in tmp_path.rglob("*")
        if path.is_file()
    }
    assert before == after
    assert compacted["manifest"]["actor_turns"] == 30
    assert compacted["source_catalog_count"] == 3
    assert compacted["deep_validated_episode_count"] == 3
    assert len(
        {record["episode_id"] for record in compacted["terminal_records"]}
    ) == 3
    assert deep["deep_validated_chunks"] == [0, 1]


def _matched_source_and_compaction(tmp_path):
    replay = _matched_replay_source(tmp_path / "matched-replay")
    matched = tmp_path / "matched-source"
    compaction = tmp_path / "matched-compaction"
    M.commit_matched_source(
        replay,
        matched,
        production_context=MATCHED_CONTEXT,
        resume=False,
    )
    MC.compact_matched_source(matched, compaction, resume=False)
    return replay, matched, compaction


def test_matched_source_and_identity_compaction_are_deep_authenticated(tmp_path):
    _, matched_root, compaction_root = _matched_source_and_compaction(tmp_path)
    before = {
        str(path.relative_to(tmp_path)): CF.file_sha256(path)
        for path in tmp_path.rglob("*")
        if path.is_file()
    }
    source = Q.authenticate_source(matched_root, require_production=True)
    compacted = Q.authenticate_compaction(
        compaction_root, source=source, selected_indices=(0,)
    )
    deep = Q.authenticate_source_chunks(
        matched_root, source, compacted["source_sequences"]
    )
    after = {
        str(path.relative_to(tmp_path)): CF.file_sha256(path)
        for path in tmp_path.rglob("*")
        if path.is_file()
    }
    assert before == after
    assert source["source_kind"] == M.SOURCE_KIND
    assert source["production_bound"] is True
    assert compacted["source_catalog_count"] == 2
    assert compacted["deep_validated_episode_count"] == 2
    assert deep["deep_validated_groups"] == [0]


def test_matched_completion_certificate_binds_catalogs_and_excludes_scratch(
    tmp_path,
):
    _, matched_root, compaction_root = _matched_source_and_compaction(tmp_path)
    source = Q.authenticate_source(matched_root, require_production=True)
    compaction = Q.authenticate_compaction(
        compaction_root, source=source, selected_indices=(0,)
    )
    publisher = {
        "contract": {"contract_sha256": "a" * 64},
        "progress": {"content_root_sha256": "b" * 64},
        "manifest": {
            "manifest_sha256": "c" * 64,
            "ledger": {"complete_episodes": 2},
        },
    }
    metrics = {
        "distributions": {
            "capture_invalid": 0,
            "capture_mismatch": 0,
            "complete_episodes": 2,
            "recoverability_invalid": 0,
        }
    }
    certificate, tail = Q.derive_completion_certificate(
        [{"source": source, "compaction": compaction, "publisher": publisher}],
        metrics=metrics,
        require_complete=True,
    )
    assert certificate["unfinished_lane_count"] == 0
    assert certificate["source_trailing_partial_lane_count"] == 0
    assert certificate["excluded_replay_scratch_terminal_count"] == 0
    assert certificate["bindings"][0]["source_kind"] == M.SOURCE_KIND
    assert certificate["bindings"][0][
        "source_committed_group_catalog_sha256"
    ] == source["contract"]["committed_group_catalog_sha256"]
    assert tail.episode_sequence.tolist() == [0, 0]
    assert np.all(tail.boundary)


def test_matched_source_rejects_omitted_terminal_descriptor(tmp_path):
    _, matched_root, _ = _matched_source_and_compaction(tmp_path)
    contract = CF.load_json(matched_root / M.RUN_FILE)
    contract["committed_group_catalog"][0]["terminal_members"].pop()
    contract["committed_group_catalog_sha256"] = CF.sha256_bytes(
        CF.canonical_json(contract["committed_group_catalog"])
    )
    unsigned = {
        name: value
        for name, value in contract.items()
        if name != "contract_sha256"
    }
    contract["contract_sha256"] = CF.sha256_bytes(CF.canonical_json(unsigned))
    CF.write_json_atomic(matched_root / M.RUN_FILE, contract)
    with pytest.raises(Q.CorpusQualityError, match="disjoint union"):
        Q.authenticate_source(matched_root, require_production=True)


def test_production_qa_rejects_replay_or_scratch_source_root(tmp_path):
    replay = _matched_replay_source(tmp_path / "scratch-replay")
    with pytest.raises(Q.CorpusQualityError, match="cannot cite.*replay.*scratch"):
        Q.authenticate_source(replay, require_production=True)


def test_matched_source_rejects_reattested_one_member_group(tmp_path):
    _, matched_root, _ = _matched_source_and_compaction(tmp_path)
    path = matched_root / M.GROUP_DIRECTORY / M.group_name(0)
    arrays = CF.load_archive(path)
    descriptors = CF.decode_metadata(arrays[E.EPISODES_MEMBER])["episodes"]
    arrays[E.EPISODES_MEMBER] = CF.metadata_array(
        {"episodes": descriptors[:1]}
    )
    arrays[E.OFFSETS_MEMBER] = arrays[E.OFFSETS_MEMBER][:2]
    path.unlink()
    attestation = CF.write_archive_atomic(path, arrays, compress=False)
    progress = CF.load_json(matched_root / M.PROGRESS_FILE)
    progress["entries"][0]["archive"] = attestation
    CF.write_json_atomic(matched_root / M.PROGRESS_FILE, progress)
    with pytest.raises(Q.CorpusQualityError, match="two exact episodes"):
        Q.authenticate_source(matched_root, require_production=True)


def _completion_inputs(tmp_path):
    source_root = _source(tmp_path / "completion-source")
    compaction_root = tmp_path / "completion-compaction"
    E.compact_complete_episodes(
        source_root, compaction_root, max_transitions=8, resume=False
    )
    source = Q.authenticate_source(source_root)
    compaction = Q.authenticate_compaction(
        compaction_root, source=source, selected_indices=(0, 1)
    )
    publisher = {
        "contract": {"contract_sha256": "a" * 64},
        "progress": {"content_root_sha256": "b" * 64},
        "manifest": {
            "manifest_sha256": "c" * 64,
            "ledger": {"complete_episodes": 3},
        },
    }
    metrics = {
        "distributions": {
            "capture_invalid": 0,
            "capture_mismatch": 0,
            "complete_episodes": 3,
            "recoverability_invalid": 0,
        }
    }
    return {
        "source": source,
        "compaction": compaction,
        "publisher": publisher,
    }, metrics


def test_completion_certificate_uses_real_terminals_and_excludes_source_partial_tail(
    tmp_path,
):
    result, metrics = _completion_inputs(tmp_path)
    certificate, tail = Q.derive_completion_certificate(
        [result], metrics=metrics, require_complete=True
    )
    descriptor = {
        key: value
        for key, value in certificate.items()
        if key != "certificate_sha256"
    }
    assert certificate["certificate_sha256"] == CF.sha256_bytes(
        CF.canonical_json(descriptor)
    )
    assert certificate["authenticated_terminal_episode_count"] == 3
    assert certificate["latest_compacted_lane_count"] == 2
    assert certificate["unfinished_lane_count"] == 0
    assert certificate["source_trailing_partial_lane_count"] == 1
    assert certificate["complete_scope_verified"] is True
    assert np.all(tail.boundary)
    assert tail.episode_sequence.tolist() == [0, 1]
    assert result["compaction"]["source_catalog_count"] == 3
    assert result["compaction"]["deep_validated_episode_count"] == 3


def test_completion_certificate_rejects_compacted_sequence_hole(tmp_path):
    result, metrics = _completion_inputs(tmp_path)
    damaged = copy.deepcopy(result)
    damaged["compaction"]["terminal_records"] = [
        record
        for record in damaged["compaction"]["terminal_records"]
        if not (
            record["episode_lane"] == 1
            and record["episode_sequence"] == 0
        )
    ]
    with pytest.raises(Q.CorpusQualityError, match="consecutive prefix"):
        Q.derive_completion_certificate(
            [damaged], metrics=metrics, require_complete=True
        )


def test_completion_certificate_rejects_nonterminal_compacted_tail(tmp_path):
    result, metrics = _completion_inputs(tmp_path)
    damaged = copy.deepcopy(result)
    latest = max(
        (
            record
            for record in damaged["compaction"]["terminal_records"]
            if record["episode_lane"] == 1
        ),
        key=lambda record: record["episode_sequence"],
    )
    latest["boundary"] = False
    with pytest.raises(Q.CorpusQualityError, match="nonterminal boundary"):
        Q.derive_completion_certificate(
            [damaged], metrics=metrics, require_complete=True
        )


def test_publisher_pair_capture_and_action_legality_are_recomputed(tmp_path):
    materializer, raw, pair, source_run, source_manifest = _raw_pair()
    contract = P.build_run_contract(
        materializer, source_run, source_manifest, compress=True
    )
    root = tmp_path / "publisher"
    with P.EpisodePairWriter(root, contract, resume=False) as writer:
        writer.append(
            0,
            pair.public,
            pair.privileged,
            expected_raw_sha256="6" * 64,
            expected_raw_payload_sha256=CF.array_payload_sha256(raw),
        )
        writer.complete()
    header = Q._load_publisher_header(root)
    compaction = {
        "contract": source_run,
        "manifest": source_manifest,
        "progress": {
            "entries": [
                {
                    "actor_turns": int(pair.public["actions"].shape[0] * 2),
                    "archive": {
                        "payload_sha256": CF.array_payload_sha256(raw),
                        "sha256": "6" * 64,
                    },
                    "episode_count": int(
                        np.asarray(pair.public["episode_offsets"]).size - 1
                    ),
                    "episode_ids": [
                        np.asarray(row, dtype=np.uint8).tobytes().hex()
                        for row in np.asarray(pair.public["episode_ids"])
                    ],
                    "transitions": int(pair.public["actions"].shape[0]),
                }
            ]
        },
    }
    metrics = Q._Metrics()
    published = Q.authenticate_publisher(
        header,
        compaction=compaction,
        board=_board_table_for_pair(pair),
        selected_indices=(0,),
        metrics=metrics,
    )
    finished = metrics.finish()["distributions"]
    assert published["manifest"]["shard_count"] == 1
    assert finished["capture_mismatch"] == 0
    assert finished["pass_actions"] == 6

    bad = {name: np.asarray(value).copy() for name, value in pair.public.items()}
    bad["actions"][0, 0] = np.asarray([1, 1, 0, 0, 0], dtype=np.int16)
    with pytest.raises(Q.CorpusQualityError, match="noncanonical pass"):
        Q._Metrics().add_pair(bad, pair.privileged, _board_table_for_pair(pair))

    forged = {
        name: np.asarray(value).copy() for name, value in pair.public.items()
    }
    forged_count = int(forged["legal_build_count"][0, 0]) + 1
    forged["legal_build_count"][0, 0] = np.uint16(forged_count)
    forged["build_eligible"][0, 0] = np.uint8(forged_count > 0)
    with pytest.raises(
        Q.CorpusQualityError,
        match="legal_build_count differs from exact dynamic-price legality",
    ):
        Q._Metrics().add_pair(
            forged, pair.privileged, _board_table_for_pair(pair)
        )


def _drift_report(*, build_rate: float = 0.01) -> dict:
    distributions = {name: 0.01 for name in Q._DRIFT_RATE_FIELDS}
    distributions["build_rate"] = build_rate
    descriptor = {
        "format": Q.REPORT_FORMAT,
        "identities": {
            "counterfactual_oracle_id": "oracle:" + "1" * 64,
            "label_schema_sha256": "2" * 64,
            "rules_sha256": "3" * 64,
            "source_binding_sha256": "4" * 64,
            "stratum_registry_sha256": "5" * 64,
        },
        "metrics": {"distributions": distributions},
        "storage": {"bytes_per_audited_actor_turn": 100.0},
        "version": Q.REPORT_VERSION,
    }
    return Q.bind_report(descriptor)


def test_report_digest_atomic_write_and_drift_review(tmp_path):
    prior = _drift_report()
    legacy_descriptor = {
        name: value
        for name, value in prior.items()
        if name != "report_sha256"
    }
    legacy_descriptor["version"] = 2
    legacy = {
        **legacy_descriptor,
        "report_sha256": CF.sha256_bytes(
            b"generals-bots-lg45-quality-report-v2\0"
            + CF.canonical_json(legacy_descriptor)
        ),
    }
    with pytest.raises(Q.CorpusQualityError, match="identity mismatch"):
        Q.validate_report(legacy)
    destination = tmp_path / "qa.json"
    file_sha = Q.write_report_atomic(destination, prior)
    assert file_sha == CF.file_sha256(destination)
    assert Q.validate_report(CF.load_json(destination)) == prior
    with pytest.raises(Q.CorpusQualityError, match="already exists"):
        Q.write_report_atomic(destination, prior)

    current = _drift_report(build_rate=0.03)
    drift = Q.compare_drift(
        {
            "distributions": current["metrics"]["distributions"],
            "identities": current["identities"],
            "storage": current["storage"],
        },
        prior,
    )
    assert not drift["passed"]
    assert "build_rate" in drift["review_triggers"]

    tampered = dict(prior)
    tampered["storage"] = {"bytes_per_audited_actor_turn": 101.0}
    with pytest.raises(Q.CorpusQualityError, match="digest mismatch"):
        Q.validate_report(tampered)


def test_storage_projection_reports_requested_5m_10m_50m_footprints():
    result = {
        "board": {"archive_bytes": 10},
        "source": {"deep": {"selected_archive_bytes": 20}},
        "compaction": {"selected_archive_bytes": 30},
        "publisher": {"selected_archive_bytes": 40},
    }
    report = Q.storage_projection([result], actor_turns=10)
    assert report["bytes_per_audited_actor_turn"] == 10.0
    assert set(report["projections"]) == {"5000000", "10000000", "50000000"}
    assert report["projections"]["50000000"]["bytes"] == 500_000_000
    assert "final mode" in report["projection_caveat"]


def test_cli_overrides_hostile_gpu_environment_in_child(tmp_path):
    heldout = tmp_path / "heldout.json"
    heldout.write_text(
        json.dumps({"board_sha256": "f" * 64}), encoding="utf-8"
    )
    report = tmp_path / "qa.json"
    environment = os.environ.copy()
    environment.update(
        {
            "CUDA_VISIBLE_DEVICES": "0",
            "JAX_PLATFORMS": "cuda",
            "OMP_NUM_THREADS": "64",
            "OPENBLAS_NUM_THREADS": "64",
            "MKL_NUM_THREADS": "64",
            "NUMEXPR_NUM_THREADS": "64",
        }
    )
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.lg45_audit_v2_corpus",
            "--source-root",
            str(tmp_path / "missing-source"),
            "--compaction-root",
            str(tmp_path / "missing-compaction"),
            "--publisher-root",
            str(tmp_path / "missing-publisher"),
            "--board-root",
            str(tmp_path / "missing-board"),
            "--heldout-manifest",
            str(heldout),
            "--mode",
            "shard",
            "--shard-index",
            "0",
            "--out-report",
            str(report),
        ],
        check=False,
        env=environment,
    )
    assert completed.returncode == 2
    payload = json.loads(report.read_text(encoding="utf-8"))
    runtime = payload["runtime"]
    assert runtime["gpu_used"] is False
    assert runtime["cuda_visible_devices"] == ""
    assert runtime["jax_platforms"] == "cpu"
    assert runtime["jax_runtime_imported"] is False
    assert set(runtime["thread_environment"].values()) == {"1"}
    assert len(runtime["cpu_affinity"]) <= 2
