"""Focused no-padding and exact-resume tests for episode-major compaction."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from training.lg45 import corpus_format as CF
from training.lg45 import corpus_v2_episode_compactor as E
from training.lg45 import corpus_v2_spool as S
from training.lg45 import corpus_v2_strata as G


def _contract():
    return S.build_spool_contract(
        chunk_steps=4,
        lanes=2,
        max_episode_steps=8,
        producer_contract_sha256="1" * 64,
        production_contract_sha256="2" * 64,
        generation_split="train",
        stratum_registry_sha256=G.registry_sha256(),
    )


def _chunk(sequence: int) -> dict[str, np.ndarray]:
    if sequence == 0:
        episode_sequence = np.asarray(
            [[0, 0], [0, 0], [0, 0], [0, 1]], dtype=np.uint32
        )
        step = np.asarray([[0, 0], [1, 1], [2, 2], [3, 0]], dtype=np.uint16)
        terminated = np.asarray(
            [[0, 0], [0, 0], [0, 1], [0, 0]], dtype=np.uint8
        )
        truncated = np.zeros((4, 2), dtype=np.uint8)
        winner = np.asarray(
            [[-1, -1], [-1, -1], [-1, 0], [-1, -1]], dtype=np.int8
        )
        pool = np.asarray([[0, 1], [0, 1], [0, 1], [0, 2]], dtype=np.uint32)
    elif sequence == 1:
        episode_sequence = np.asarray(
            [[0, 1], [0, 1], [0, 1], [0, 2]], dtype=np.uint32
        )
        step = np.asarray([[4, 1], [5, 2], [6, 3], [7, 0]], dtype=np.uint16)
        terminated = np.asarray(
            [[0, 0], [0, 0], [0, 1], [0, 0]], dtype=np.uint8
        )
        truncated = np.asarray(
            [[0, 0], [0, 0], [0, 0], [1, 0]], dtype=np.uint8
        )
        winner = np.asarray(
            [[-1, -1], [-1, -1], [-1, 1], [-1, -1]], dtype=np.int8
        )
        pool = np.asarray([[0, 2], [0, 2], [0, 2], [0, 3]], dtype=np.uint32)
    else:
        raise ValueError(sequence)
    lanes = np.broadcast_to(np.arange(2, dtype=np.uint16), (4, 2)).copy()
    ids = np.zeros((4, 2, 2), dtype=np.uint16)
    for tick in range(4):
        for lane in range(2):
            identity = 1 + 2 * int(episode_sequence[tick, lane]) + lane
            ids[tick, lane] = [identity, identity + 20]
    sample = np.empty((4, 2, 2), dtype=np.int32)
    for tick in range(4):
        for lane in range(2):
            for seat in range(2):
                sample[tick, lane, seat] = sequence * 100 + tick * 10 + lane * 2 + seat
    stratum = np.full(ids.shape, 4, dtype=np.uint16)
    return {
        "episode_lane": lanes,
        "episode_sequence": episode_sequence,
        "episode_step": step,
        "episode_reset": (step == 0).astype(np.uint8),
        "pool_slot": pool,
        "behavior_policy_id": ids,
        "behavior_route_id": ids + 40,
        "generation_stratum_id": stratum,
        "generation_matched_group_id": G.matched_group_ids(
            episode_sequence, lanes=2
        ),
        "generation_matched_member": np.broadcast_to(
            np.asarray([0, 1], dtype=np.uint8), (4, 2)
        ).copy(),
        "generation_focal_seat": np.broadcast_to(
            np.asarray([0, 1], dtype=np.uint8), (4, 2)
        ).copy(),
        "generation_provenance_id": np.full((4, 2), 2, dtype=np.uint8),
        "terminated": terminated,
        "truncated": truncated,
        "winner": winner,
        "sample_value": sample,
    }


def _source(root: Path) -> Path:
    contract = _contract()
    with S.CompleteEpisodeSpool(root, contract, resume=False) as spool:
        spool.append_chunk(0, _chunk(0))
        spool.append_chunk(1, _chunk(1))
        assert spool.progress["complete_episodes"] == 3
        # Only source chunk zero clears the old global watermark, while the
        # catalog already authenticates all three individually complete games.
        assert spool.ready_through == 0
    return root


def _source_hashes(root: Path) -> dict[str, str]:
    return {
        str(path.relative_to(root)): CF.file_sha256(path)
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.name != S.LOCK_FILE
    }


def test_episode_compaction_publishes_all_complete_games_without_padding(tmp_path):
    source = _source(tmp_path / "source")
    destination = tmp_path / "episodes"
    before = _source_hashes(source)
    manifest = E.compact_complete_episodes(
        source, destination, max_transitions=8, resume=False
    )
    assert manifest["episode_count"] == 3
    assert manifest["transitions"] == 15
    assert manifest["actor_turns"] == 30
    assert manifest["shard_count"] == 2
    assert manifest["no_padding"] is True
    assert manifest["production_admissible"] is False
    assert _source_hashes(source) == before

    first = CF.load_archive(destination / E.SHARD_DIRECTORY / E.shard_name(0))
    second = CF.load_archive(destination / E.SHARD_DIRECTORY / E.shard_name(1))
    assert first[E.OFFSETS_MEMBER].tolist() == [0, 3, 7]
    assert second[E.OFFSETS_MEMBER].tolist() == [0, 8]
    assert first["episode_step"].tolist() == [0, 1, 2, 0, 1, 2, 3]
    assert second["episode_step"].tolist() == list(range(8))
    assert int(first["terminated"].sum() + second["terminated"].sum()) == 2
    assert int(first["truncated"].sum() + second["truncated"].sum()) == 1
    assert sum(value.shape[0] for value in (first["sample_value"], second["sample_value"])) == 15

    file_hashes = _source_hashes(destination)
    resumed = E.compact_complete_episodes(
        source, destination, max_transitions=8, resume=True
    )
    assert resumed == manifest
    assert _source_hashes(destination) == file_hashes


def test_archive_before_progress_crash_is_adopted_only_after_exact_recompute(
    tmp_path, monkeypatch
):
    source = _source(tmp_path / "source")
    destination = tmp_path / "episodes"
    original = CF.write_json_atomic
    injected = False

    def fail_after_archive(path, value, **kwargs):
        nonlocal injected
        shard = destination / E.SHARD_DIRECTORY / E.shard_name(0)
        if Path(path).name == E.PROGRESS_FILE and shard.exists() and not injected:
            injected = True
            raise RuntimeError("injected after episode archive")
        return original(path, value, **kwargs)

    monkeypatch.setattr(CF, "write_json_atomic", fail_after_archive)
    with pytest.raises(RuntimeError, match="after episode archive"):
        E.compact_complete_episodes(
            source, destination, max_transitions=8, resume=False
        )
    assert (destination / E.SHARD_DIRECTORY / E.shard_name(0)).is_file()
    assert CF.load_json(destination / E.PROGRESS_FILE)["entries"] == []

    monkeypatch.setattr(CF, "write_json_atomic", original)
    manifest = E.compact_complete_episodes(
        source, destination, max_transitions=8, resume=True
    )
    assert manifest["episode_count"] == 3
    assert manifest["transitions"] == 15


def test_compaction_rejects_bound_too_small_for_a_complete_episode(tmp_path):
    source = _source(tmp_path / "source")
    contract = CF.load_json(source / S.RUN_FILE)
    with S.CompleteEpisodeSpool(source, contract, resume=True) as spool:
        with pytest.raises(E.EpisodeCompactionError, match="accommodate"):
            E.build_compaction_contract(spool, max_transitions=7)
