"""Atomic matched-group production-source durability tests."""

from __future__ import annotations

from pathlib import Path
import shutil

import numpy as np
import pytest

from scripts import lg45_commit_matched_source as CLI

from training.lg45 import corpus_format as CF
from training.lg45 import corpus_v2_episode_compactor as E
from training.lg45 import corpus_v2_matched_compactor as C
from training.lg45 import corpus_v2_matched_source as M
from training.lg45 import corpus_v2_spool as S
from training.lg45 import corpus_v2_strata as G


CONTEXT = {
    "production_contract_sha256": "2" * 64,
    "rules_sha256": "3" * 64,
    "source_binding_sha256": "4" * 64,
}


def _spool_contract() -> dict:
    return S.build_spool_contract(
        chunk_steps=4,
        lanes=2,
        max_episode_steps=4,
        producer_contract_sha256="1" * 64,
        production_contract_sha256=CONTEXT["production_contract_sha256"],
        generation_split="train",
        stratum_registry_sha256=G.registry_sha256(),
    )


def _chunk(
    *, complete_right: bool = True, episode_sequence: int = 0
) -> dict[str, np.ndarray]:
    steps = np.broadcast_to(np.arange(4, dtype=np.uint16)[:, None], (4, 2)).copy()
    terminated = np.zeros((4, 2), dtype=np.uint8)
    terminated[-1, 0] = 1
    terminated[-1, 1] = int(complete_right)
    winner = np.full((4, 2), -1, dtype=np.int8)
    winner[-1, 0] = 0
    if complete_right:
        winner[-1, 1] = 1
    routes = np.broadcast_to(
        np.asarray([[G.ROUTE_IDS["expander"], G.ROUTE_IDS["random"]],
                    [G.ROUTE_IDS["random"], G.ROUTE_IDS["expander"]]], dtype=np.uint16),
        (4, 2, 2),
    ).copy()
    lane = np.broadcast_to(np.arange(2, dtype=np.uint16), (4, 2)).copy()
    sequence = np.full((4, 2), episode_sequence, dtype=np.uint32)
    sample = np.arange(16, dtype=np.int32).reshape(4, 2, 2)
    return {
        "episode_lane": lane,
        "episode_sequence": sequence,
        "episode_step": steps,
        "episode_reset": (steps == 0).astype(np.uint8),
        "pool_slot": np.zeros((4, 2), dtype=np.uint32),
        "behavior_policy_id": np.ones((4, 2, 2), dtype=np.uint16),
        "behavior_route_id": routes,
        "generation_stratum_id": np.ones((4, 2, 2), dtype=np.uint16),
        "generation_matched_group_id": G.matched_group_ids(sequence, lanes=2),
        "generation_matched_member": np.broadcast_to(
            np.asarray([0, 1], dtype=np.uint8), (4, 2)
        ).copy(),
        "generation_focal_seat": np.broadcast_to(
            np.asarray([0, 1], dtype=np.uint8), (4, 2)
        ).copy(),
        "generation_provenance_id": np.full(
            (4, 2), G.PROVENANCE_GENERATED, dtype=np.uint8
        ),
        "terminated": terminated,
        "truncated": np.zeros((4, 2), dtype=np.uint8),
        "winner": winner,
        "sample_value": sample,
    }


def _source(
    root: Path, *, complete_right: bool = True, episode_rounds: int = 1
) -> Path:
    contract = _spool_contract()
    with S.CompleteEpisodeSpool(root, contract, resume=False) as spool:
        for sequence in range(episode_rounds):
            spool.append_chunk(
                sequence,
                _chunk(
                    complete_right=complete_right,
                    episode_sequence=sequence,
                ),
            )
    return root


def _build(source: Path):
    contract = CF.load_json(source / S.RUN_FILE)
    spool = S.CompleteEpisodeSpool(source, contract, resume=True)
    spool.__enter__()
    built, groups, names = M.build_contract(
        spool,
        target_episode_sequences=(0,),
        production_context=CONTEXT,
    )
    return spool, built, groups, names


def _hashes(root: Path) -> dict[str, str]:
    return {
        str(path.relative_to(root)): CF.file_sha256(path)
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.name not in {M.LOCK_FILE, S.LOCK_FILE}
    }


def test_matched_source_is_atomic_exhaustive_and_exactly_resumable(tmp_path):
    source = _source(tmp_path / "replay")
    destination = tmp_path / "matched"
    manifest = M.commit_matched_source(
        source,
        destination,
        production_context=CONTEXT,
        resume=False,
    )
    assert manifest["source_kind"] == M.SOURCE_KIND
    assert manifest["group_count"] == 1
    assert manifest["episode_count"] == 2
    assert manifest["actor_turns"] == 16
    contract = M.validate_run_contract(CF.load_json(destination / M.RUN_FILE))
    assert contract["replay_terminal_count"] == 2
    assert contract["scratch_terminal_count"] == 0
    progress = M.validate_progress(destination, contract, require_complete=True)
    assert len(progress["entries"]) == 1
    snapshot = M.source_snapshot_descriptor(destination)
    assert snapshot["episode_count"] == 2
    before = _hashes(destination)
    assert M.commit_matched_source(
        source,
        destination,
        production_context=CONTEXT,
        resume=True,
    ) == manifest
    assert _hashes(destination) == before


def test_target_group_fails_closed_when_member_one_has_no_terminal(tmp_path):
    source = _source(tmp_path / "replay", complete_right=False)
    contract = CF.load_json(source / S.RUN_FILE)
    with S.CompleteEpisodeSpool(source, contract, resume=True) as spool:
        with pytest.raises(M.MatchedSourceError, match="member=1"):
            M.build_contract(
                spool,
                target_episode_sequences=(0,),
                production_context=CONTEXT,
            )


def test_cli_target_episode_sequences_default_and_validate():
    assert CLI._target_episode_sequences(None) == (0,)
    assert CLI._target_episode_sequences([0, 1, 3]) == (0, 1, 3)
    with pytest.raises(ValueError, match="sorted unique"):
        CLI._target_episode_sequences([1, 0])
    with pytest.raises(ValueError, match="sorted unique"):
        CLI._target_episode_sequences([0, 0])


def test_multiple_target_episode_rounds_are_canonical_and_atomic(tmp_path):
    source = _source(tmp_path / "replay", episode_rounds=2)
    destination = tmp_path / "matched"
    manifest = M.commit_matched_source(
        source,
        destination,
        target_episode_sequences=(0, 1),
        production_context=CONTEXT,
        resume=False,
    )
    assert manifest["group_count"] == 2
    assert manifest["episode_count"] == 4
    contract = M.validate_run_contract(CF.load_json(destination / M.RUN_FILE))
    assert contract["target_episode_sequences"] == [0, 1]
    assert [item["episode_sequence"] for item in contract["required_group_schedule"]] == [0, 1]
    assert [item["group_id"] for item in contract["required_group_schedule"]] == [1, 2]


def test_member_zero_cannot_be_published_without_member_one(tmp_path):
    source = _source(tmp_path / "replay")
    spool, contract, groups, names = _build(source)
    try:
        arrays = M._materialize_group(
            spool,
            groups[0],
            contract=contract,
            transition_names=names,
            sequence=0,
            previous_entry_sha256=None,
        )
        partial = dict(arrays)
        descriptors = CF.decode_metadata(partial[E.EPISODES_MEMBER])["episodes"]
        partial[E.EPISODES_MEMBER] = CF.metadata_array(
            {"episodes": descriptors[:1]}
        )
        partial[E.OFFSETS_MEMBER] = partial[E.OFFSETS_MEMBER][:2]
        with M.MatchedSourceWriter(tmp_path / "matched", contract, resume=False) as writer:
            with pytest.raises(M.MatchedSourceError, match="exactly two"):
                writer.append(0, partial)
            assert not (tmp_path / "matched" / M.GROUP_DIRECTORY / M.group_name(0)).exists()
    finally:
        spool.__exit__(None, None, None)


def test_archive_before_progress_crash_adopts_exact_whole_group(tmp_path, monkeypatch):
    source = _source(tmp_path / "replay")
    destination = tmp_path / "matched"
    original = CF.write_json_atomic
    injected = False

    def fail(path, value, **kwargs):
        nonlocal injected
        archive = destination / M.GROUP_DIRECTORY / M.group_name(0)
        if Path(path).name == M.PROGRESS_FILE and archive.exists() and not injected:
            injected = True
            raise RuntimeError("injected after group archive")
        return original(path, value, **kwargs)

    monkeypatch.setattr(CF, "write_json_atomic", fail)
    with pytest.raises(RuntimeError, match="after group archive"):
        M.commit_matched_source(
            source, destination, production_context=CONTEXT, resume=False
        )
    assert CF.load_json(destination / M.PROGRESS_FILE)["entries"] == []
    monkeypatch.setattr(CF, "write_json_atomic", original)
    manifest = M.commit_matched_source(
        source, destination, production_context=CONTEXT, resume=True
    )
    assert manifest["group_count"] == 1


def test_manifest_before_complete_progress_is_adopted_exactly(tmp_path, monkeypatch):
    source = _source(tmp_path / "replay")
    destination = tmp_path / "matched"
    original = CF.write_json_atomic
    injected = False

    def fail(path, value, **kwargs):
        nonlocal injected
        manifest = destination / M.MANIFEST_FILE
        if (
            Path(path).name == M.PROGRESS_FILE
            and manifest.exists()
            and value.get("complete") is True
            and not injected
        ):
            injected = True
            raise RuntimeError("injected after manifest")
        return original(path, value, **kwargs)

    monkeypatch.setattr(CF, "write_json_atomic", fail)
    with pytest.raises(RuntimeError, match="after manifest"):
        M.commit_matched_source(
            source, destination, production_context=CONTEXT, resume=False
        )
    progress = CF.load_json(destination / M.PROGRESS_FILE)
    assert progress["complete"] is False
    assert (destination / M.MANIFEST_FILE).is_file()
    expected_manifest = CF.load_json(destination / M.MANIFEST_FILE)
    monkeypatch.setattr(CF, "write_json_atomic", original)
    assert M.commit_matched_source(
        source, destination, production_context=CONTEXT, resume=True
    ) == expected_manifest
    M.validate_progress(destination, require_complete=True)


def test_complete_inventory_rejects_uncommitted_next_archive(tmp_path):
    source = _source(tmp_path / "replay")
    destination = tmp_path / "matched"
    M.commit_matched_source(
        source, destination, production_context=CONTEXT, resume=False
    )
    shutil.copyfile(
        destination / M.GROUP_DIRECTORY / M.group_name(0),
        destination / M.GROUP_DIRECTORY / M.group_name(1),
    )
    with pytest.raises(M.MatchedSourceError, match="unexpected.*inventory"):
        M.validate_progress(destination, require_complete=True)
    with pytest.raises(M.MatchedSourceError, match="unexpected.*inventory"):
        M.MatchedSourceWriter(
            destination,
            CF.load_json(destination / M.RUN_FILE),
            resume=True,
        )


def test_contract_and_archive_tampering_fail_closed(tmp_path):
    source = _source(tmp_path / "replay")
    destination = tmp_path / "matched"
    M.commit_matched_source(
        source, destination, production_context=CONTEXT, resume=False
    )
    contract = CF.load_json(destination / M.RUN_FILE)
    wrong = dict(contract)
    wrong["source_kind"] = "old-rectangular-spool"
    unsigned = {key: value for key, value in wrong.items() if key != "contract_sha256"}
    wrong["contract_sha256"] = CF.sha256_bytes(CF.canonical_json(unsigned))
    with pytest.raises(M.MatchedSourceError, match="identity"):
        M.validate_run_contract(wrong)
    arrays = CF.load_archive(
        destination / M.GROUP_DIRECTORY / M.group_name(0)
    )
    arrays["episode_step"] = arrays["episode_step"].copy()
    arrays["episode_step"][1] = 9
    with pytest.raises(M.MatchedSourceError, match="chronology"):
        M.validate_group_archive(
            arrays,
            contract,
            sequence=0,
            previous_entry_sha256=None,
        )


def test_matched_compaction_is_exhaustive_identity_and_noop_resumable(tmp_path):
    source = _source(tmp_path / "replay")
    matched = tmp_path / "matched"
    compacted = tmp_path / "episodes"
    M.commit_matched_source(
        source, matched, production_context=CONTEXT, resume=False
    )
    manifest = C.compact_matched_source(matched, compacted, resume=False)
    assert manifest["episode_count"] == 2
    assert manifest["transitions"] == 8
    matched_arrays = CF.load_archive(
        matched / M.GROUP_DIRECTORY / M.group_name(0)
    )
    compacted_arrays = CF.load_archive(
        compacted / E.SHARD_DIRECTORY / E.shard_name(0)
    )
    for name in (
        *sorted(CF.load_json(matched / M.RUN_FILE)["transition_schema"]),
        E.OFFSETS_MEMBER,
        E.EPISODES_MEMBER,
    ):
        assert np.array_equal(compacted_arrays[name], matched_arrays[name])
    compaction_run = CF.load_json(compacted / E.RUN_FILE)
    assert compaction_run["source_snapshot"] == M.source_snapshot_descriptor(matched)
    before = _hashes(compacted)
    assert C.compact_matched_source(matched, compacted, resume=True) == manifest
    assert _hashes(compacted) == before
