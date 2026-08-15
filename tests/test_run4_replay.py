from __future__ import annotations

import hashlib
import json
from pathlib import Path

import jax
import numpy as np
import pytest

from training import features as F
from training import memory as M
from training import symmetry as S
from training import wire as W
from training.run4 import history as H
from training.run4 import replay as R
from training.run4.config import Run4ModelConfig


def _compact(*, poison=False, ticks=2):
    height = width = 18
    owners = np.full((ticks, height, width), -1, np.int8)
    armies = np.zeros((ticks, height, width), np.int16)
    owners[:, 1, 1] = 0
    armies[:, 1, 1] = 10
    owners[:, 16, 16] = 1
    owners[:, 15, 16] = 1
    owners[:, 16, 15] = 1
    armies[:, 16, 16] = 7
    armies[:, 15, 16] = 5
    armies[:, 16, 15] = 3
    if poison:
        # Both cells are hidden from seat zero. Moving army between them keeps
        # every public grid and aggregate scoreboard value identical.
        armies[0, 15, 16] -= 2
        armies[0, 16, 15] += 2
    actions = np.zeros((ticks, 2, 5), np.int16)
    actions[..., 0] = 1
    # Exercise spatial/directional D4 rather than only the pass sentinel.
    actions[0, 0] = [0, 1, 1, 3, 0]
    labelled = np.ones((ticks, 2), bool)
    labelled[-1] = False
    return {
        "version": 1,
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


def _write_compact(path: Path, compact):
    meta_keys = (
        "version", "height", "width", "players", "winner", "seed",
        "unexplained", "source_id",
    )
    payload = {key: value for key, value in compact.items() if key not in meta_keys}
    payload["meta"] = np.frombuffer(
        json.dumps({key: compact[key] for key in meta_keys}).encode(), np.uint8
    )
    np.savez_compressed(path, **payload)


def _write_split(path: Path, records):
    ratings_path = path.with_name(f"{path.stem}-ratings.json")
    ratings_path.write_text(json.dumps({
        "elo": {
            record["demonstrator"]: 2500.0
            for record in records if "demonstrator" in record
        }
    }))
    value = {
        "format": R.SPLIT_FORMAT,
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
                for index, (start, stop) in enumerate(R.PHASE_BOUNDS)
            ],
        },
        "ratings": {
            "path": str(ratings_path),
            "sha256": R.file_sha256(ratings_path),
        },
    }
    value["payload_sha256"] = hashlib.sha256(R._canonical_json(value)).hexdigest()
    path.write_text(json.dumps(value))


def test_hidden_state_poisoning_cannot_change_run4_inputs():
    config = Run4ModelConfig(depth=1, embed_dim=24, num_heads=4, temporal_hidden=8)
    clean = list(R.iter_public_samples(_compact(ticks=3), 0, config=config))
    poisoned = list(
        R.iter_public_samples(_compact(poison=True, ticks=3), 0, config=config)
    )
    assert len(clean) == len(poisoned) == 2
    # Check both the poisoned instant and the following prefix state so hidden
    # values cannot leak through persistent memory or either history ring.
    for clean_sample, poisoned_sample in zip(clean, poisoned):
        for left, right in zip(
            jax.tree.leaves(clean_sample[0]),
            jax.tree.leaves(poisoned_sample[0]),
        ):
            assert np.array_equal(np.asarray(left), np.asarray(right))


def test_run4_prefix_matches_legacy_features_and_d4_keeps_label_legal():
    config = Run4ModelConfig(depth=1, embed_dim=24, num_heads=4, temporal_hidden=8)
    compact = _compact()
    state = R.game_state(compact, 0)
    frame = W.encode_wire(__import__("generals.core.game", fromlist=["get_observation"]).get_observation(state, 0))
    memory = M.init_from_frame(frame)
    history = H.init_from_frame(frame, config)
    run4 = H.actor_inputs(frame, memory, history, 0, np.asarray((18, 18)), config)
    legacy = F.actor_inputs(frame, memory, 0, np.asarray((18, 18)))
    assert np.array_equal(np.asarray(run4.planes[: len(F.CHANNELS)]), np.asarray(legacy.planes))
    assert np.array_equal(np.asarray(run4.scalars), np.asarray(legacy.scalars))
    assert np.array_equal(np.asarray(run4.move_mask8), np.asarray(legacy.move_mask8))
    assert np.array_equal(np.asarray(run4.build_mask), np.asarray(legacy.build_mask))

    base_action = np.asarray(next(R.iter_public_samples(compact, 0, config=config))[1])
    for symmetry in range(S.NUM_SYMS):
        inputs, action, _, _ = next(
            R.iter_public_samples(compact, 0, config=config, symmetry=symmetry)
        )
        assert R._label_is_legal(inputs, np.asarray(action))
        restored = S.transform_action(action, S.INVERSE[symmetry], 21, 21)
        assert np.array_equal(np.asarray(restored), base_action)


def test_split_manifest_rejects_board_leakage_and_excluded_arenas(tmp_path):
    board = "a" * 64
    records = [
        {"split": "train", "canonical_initial_board_sha256": board, "record_id": "one"},
        {"split": "audit", "canonical_initial_board_sha256": board, "record_id": "two"},
    ]
    path = tmp_path / "split.json"
    _write_split(path, records)
    with pytest.raises(R.ReplayFormatError, match="overlap"):
        R.load_split_manifest(path)

    records.pop()
    _write_split(path, records)
    with pytest.raises(R.ReplayFormatError, match="excluded"):
        R.load_split_manifest(path, extra_excluded_boards=[board])


def test_cache_contains_only_public_features_and_authenticates_shards(tmp_path):
    compact_path = tmp_path / "game.npz"
    _write_compact(compact_path, _compact())
    compact_sha = R.file_sha256(compact_path)
    record = {
        "split": "train",
        "canonical_initial_board_sha256": "b" * 64,
        "record_id": "record",
        "compact_path": str(compact_path),
        "compact_sha256": compact_sha,
        "seat": 0,
        "demonstrator": "alpha",
    }
    split_path = tmp_path / "split.json"
    _write_split(split_path, [record])
    config = Run4ModelConfig(depth=1, embed_dim=24, num_heads=4, temporal_hidden=8)
    result = R.build_cache(split_path, tmp_path / "cache", config=config, shard_size=8)
    assert result.samples == 1
    manifest = R.load_cache_manifest(result.manifest_path, require_split="train")
    with np.load(tmp_path / "cache" / manifest["shards"][0]["member"], allow_pickle=False) as payload:
        forbidden = {
            "owners", "armies", "generals", "mountains", "game_state",
            "opening_quality", "turn50_land", "turn50_army", "demonstrator_elo",
        }
        assert not (forbidden & set(payload.files))
        decoded = R.decode_shard({name: payload[name] for name in payload.files}, config)
    assert decoded["actions"].shape == (1, 5)
    shard = tmp_path / "cache" / manifest["shards"][0]["member"]
    shard.write_bytes(shard.read_bytes() + b"tamper")
    with pytest.raises(R.ReplayFormatError, match="digest"):
        R.load_cache_manifest(result.manifest_path)


def test_ratings_attestation_is_fail_closed_and_quality_is_manifest_only(tmp_path):
    compact_path = tmp_path / "long.npz"
    _write_compact(compact_path, _compact(ticks=52))
    record = {
        "split": "train",
        "canonical_initial_board_sha256": "c" * 64,
        "record_id": "quality-record",
        "compact_path": str(compact_path),
        "compact_sha256": R.file_sha256(compact_path),
        "seat": 0,
        "demonstrator": "alpha",
    }
    split_path = tmp_path / "split.json"
    _write_split(split_path, [record])
    config = Run4ModelConfig(depth=1, embed_dim=24, num_heads=4, temporal_hidden=8)
    result = R.build_cache(split_path, tmp_path / "cache", config=config, shard_size=64)
    manifest = R.load_cache_manifest(result.manifest_path)
    quality = manifest["records"][0]["opening_quality"]
    assert quality == {
        "reference_tick": 50, "available": True, "land": 1, "army": 10,
        "height": 18, "width": 18, "demonstrator_elo": 2500.0,
        "strong": True,
    }
    assert manifest["opening_quality_contract"]["threshold_source_split"] == "train"
    assert manifest["opening_quality_contract"]["actor_input_fields"] == []

    split = json.loads(split_path.read_text())
    Path(split["ratings"]["path"]).write_text(json.dumps({"elo": {"alpha": 1}}))
    with pytest.raises(R.ReplayFormatError, match="ratings source digest"):
        R.load_split_manifest(split_path)


def test_short_game_and_missing_rating_fall_back_to_ordinary():
    compact = _compact(ticks=51)  # terminal state is tick 50
    quality = R.opening_quality_for_record(
        {"seat": 0, "demonstrator": "unknown"}, compact, {}
    )
    assert quality["available"] is False
    assert quality["land"] is quality["army"] is quality["demonstrator_elo"] is None
    assert quality["strong"] is False


def test_future_opening_quality_changes_metadata_but_never_actor_input():
    config = Run4ModelConfig(depth=1, embed_dim=24, num_heads=4, temporal_hidden=8)
    ordinary = _compact(ticks=52)
    strong = _compact(ticks=52)
    strong["owners"][50, :5, :5] = 0
    strong["armies"][50, :5, :5] = 9
    record = {"seat": 0, "demonstrator": "alpha"}
    left_quality = R.opening_quality_for_record(record, ordinary, {"alpha": 2500})
    right_quality = R.opening_quality_for_record(record, strong, {"alpha": 2500})
    assert (left_quality["land"], left_quality["army"]) != (
        right_quality["land"], right_quality["army"]
    )
    left = next(R.iter_public_samples(ordinary, 0, config=config, ticks=[0]))[0]
    right = next(R.iter_public_samples(strong, 0, config=config, ticks=[0]))[0]
    for left_leaf, right_leaf in zip(jax.tree.leaves(left), jax.tree.leaves(right)):
        assert np.array_equal(np.asarray(left_leaf), np.asarray(right_leaf))


def test_development_cache_reuses_train_derived_opening_thresholds(tmp_path):
    train_path = tmp_path / "train.npz"
    development_path = tmp_path / "development.npz"
    _write_compact(train_path, _compact(ticks=52))
    development = _compact(ticks=52)
    development["owners"][50, :4, :4] = 0
    development["armies"][50, :4, :4] = 20
    _write_compact(development_path, development)
    records = [
        {
            "split": split,
            "canonical_initial_board_sha256": board * 64,
            "record_id": split,
            "compact_path": str(path),
            "compact_sha256": R.file_sha256(path),
            "seat": 0,
            "demonstrator": demonstrator,
        }
        for split, board, path, demonstrator in (
            ("train", "1", train_path, "alpha"),
            ("development", "2", development_path, "beta"),
        )
    ]
    split_path = tmp_path / "split.json"
    _write_split(split_path, records)
    config = Run4ModelConfig(depth=1, embed_dim=24, num_heads=4, temporal_hidden=8)
    result = R.build_cache(
        split_path, tmp_path / "cache-dev", split="development",
        config=config, shard_size=64,
    )
    manifest = R.load_cache_manifest(result.manifest_path, require_split="development")
    contract = manifest["opening_quality_contract"]
    assert contract["threshold_source_split"] == "train"
    assert contract["train_records"] == 1
    assert contract["realized_land_threshold"] == 1
    assert contract["realized_army_threshold"] == 10
    assert manifest["records"][0]["opening_quality"]["land"] == 16


def test_cache_resume_accepts_only_matching_authenticated_progress(tmp_path):
    compact_path = tmp_path / "game.npz"
    _write_compact(compact_path, _compact(ticks=5))
    record = {
        "split": "train",
        "canonical_initial_board_sha256": "d" * 64,
        "record_id": "record",
        "compact_path": str(compact_path),
        "compact_sha256": R.file_sha256(compact_path),
        "seat": 0,
        "demonstrator": "alpha",
    }
    split_path = tmp_path / "split.json"
    _write_split(split_path, [record])
    config = Run4ModelConfig(depth=1, embed_dim=24, num_heads=4, temporal_hidden=8)
    out = tmp_path / "cache"
    result = R.build_cache(split_path, out, config=config, shard_size=2)
    original = R.load_cache_manifest(result.manifest_path)

    # Simulate interruption after the first shard and its atomic progress
    # commit, with a corrupt next shard installed but not committed.
    (out / "manifest.json").unlink()
    (out / "shard-00001.npz").write_bytes(b"uncommitted crash residue")
    progress = json.loads((out / "progress.json").read_text())
    progress["shards"] = progress["shards"][:1]
    progress["samples"] = 2
    progress["next_record"] = 0
    progress["next_tick"] = 2
    R._write_progress(out / "progress.json", progress)
    resumed = R.build_cache(
        split_path, out, config=config, shard_size=2, resume=True
    )
    loaded = R.load_cache_manifest(resumed.manifest_path)
    assert loaded["samples"] == original["samples"] == 4
    assert [item["sha256"] for item in loaded["shards"]] == [
        item["sha256"] for item in original["shards"]
    ]

    with pytest.raises(R.ReplayFormatError, match="contract"):
        R.build_cache(
            split_path, out, config=config, shard_size=3, resume=True
        )


def test_cache_resume_removes_only_exact_next_shard_temp_residue(tmp_path):
    compact_path = tmp_path / "game.npz"
    _write_compact(compact_path, _compact(ticks=5))
    record = {
        "split": "train",
        "canonical_initial_board_sha256": "e" * 64,
        "record_id": "record",
        "compact_path": str(compact_path),
        "compact_sha256": R.file_sha256(compact_path),
        "seat": 0,
        "demonstrator": "alpha",
    }
    split_path = tmp_path / "split.json"
    _write_split(split_path, [record])
    config = Run4ModelConfig(depth=1, embed_dim=24, num_heads=4, temporal_hidden=8)
    out = tmp_path / "cache"
    result = R.build_cache(split_path, out, config=config, shard_size=2)
    original = R.load_cache_manifest(result.manifest_path)

    (out / "manifest.json").unlink()
    progress = json.loads((out / "progress.json").read_text())
    progress["shards"] = progress["shards"][:1]
    progress["samples"] = 2
    progress["next_record"] = 0
    progress["next_tick"] = 2
    R._write_progress(out / "progress.json", progress)
    (out / "shard-00001.npz").unlink()
    residue = out / ".shard-00001.npz.deadbeef.npz"
    residue.write_bytes(b"partial npz from a hard-killed writer")

    resumed = R.build_cache(
        split_path, out, config=config, shard_size=2, resume=True
    )
    assert not residue.exists()
    loaded = R.load_cache_manifest(resumed.manifest_path)
    assert [item["sha256"] for item in loaded["shards"]] == [
        item["sha256"] for item in original["shards"]
    ]


def test_cache_resume_rejects_unrecognized_dot_temp(tmp_path):
    compact_path = tmp_path / "game.npz"
    _write_compact(compact_path, _compact(ticks=5))
    record = {
        "split": "train",
        "canonical_initial_board_sha256": "f" * 64,
        "record_id": "record",
        "compact_path": str(compact_path),
        "compact_sha256": R.file_sha256(compact_path),
        "seat": 0,
        "demonstrator": "alpha",
    }
    split_path = tmp_path / "split.json"
    _write_split(split_path, [record])
    config = Run4ModelConfig(depth=1, embed_dim=24, num_heads=4, temporal_hidden=8)
    out = tmp_path / "cache"
    R.build_cache(split_path, out, config=config, shard_size=2)
    (out / "manifest.json").unlink()
    (out / ".shard-99999.npz.deadbeef.npz").write_bytes(b"unexpected")

    with pytest.raises(R.ReplayFormatError, match="untracked files"):
        R.build_cache(split_path, out, config=config, shard_size=2, resume=True)
