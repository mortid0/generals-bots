from __future__ import annotations

import hashlib
import json

import jax
import numpy as np
import pytest

from training import policy as P
from training.lg45 import materialized as Z
from training.lg45 import replay as R


def _compact(ticks: int = 6):
    height = width = 18
    owners = np.full((ticks, height, width), -1, np.int8)
    armies = np.zeros((ticks, height, width), np.int16)
    owners[:, 1, 1] = 0
    owners[:, 16, 16] = 1
    armies[:, 1, 1] = np.arange(10, 10 + ticks)
    armies[:, 16, 16] = 10
    actions = np.zeros((ticks, 2, 5), np.int16)
    actions[..., 0] = P.ENGINE_KIND_PASS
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


def _dataset(monkeypatch, compact):
    dataset = object.__new__(R.AuthenticatedDataset)
    dataset.split = "train"
    dataset.records = ({"seat": 0},)
    dataset.record_indices = np.zeros((5,), np.int32)
    dataset.ticks = np.arange(5, dtype=np.int32)
    dataset.seats = np.zeros((5,), np.int8)
    dataset.phases = np.zeros((5,), np.int8)
    dataset.is_build = np.zeros((5,), bool)
    dataset.attestation = {
        "split_manifest_sha256": "1" * 64,
        "split_payload_sha256": "2" * 64,
        "corpus_content_sha256": "3" * 64,
        "payload_set_sha256": "4" * 64,
        "sample_index_sha256": "5" * 64,
    }
    monkeypatch.setattr(
        R.AuthenticatedDataset,
        "_compact_for_record",
        lambda self, record_index: compact,
    )
    return dataset


def _manifest_digest(value):
    unhashed = dict(value)
    unhashed.pop("payload_sha256", None)
    return hashlib.sha256(
        json.dumps(
            unhashed,
            allow_nan=False,
            ensure_ascii=True,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()


def _rewrite_shard(root, field, replacement):
    shard_path = root / "shard-00000.npz"
    with np.load(shard_path, allow_pickle=False) as archive:
        payload = {name: np.array(archive[name], copy=True) for name in archive.files}
    payload[field] = replacement(payload[field])
    with shard_path.open("wb") as handle:
        np.savez(handle, **payload)
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["shards"][0]["bytes"] = shard_path.stat().st_size
    manifest["shards"][0]["sha256"] = hashlib.sha256(
        shard_path.read_bytes()
    ).hexdigest()
    manifest["payload_sha256"] = _manifest_digest(manifest)
    manifest_path.write_text(json.dumps(manifest, sort_keys=True) + "\n")


def test_disposable_cache_is_exact_digest_bound_and_public_only(
    tmp_path, monkeypatch
):
    compact = _compact()
    dataset = _dataset(monkeypatch, compact)
    plan = R.EpochPlan(
        epoch=0,
        sample_indices=np.asarray((0, 2, 4), np.int64),
        symmetries=np.zeros((3,), np.uint8),
        phases=np.zeros((3,), np.uint8),
        is_build=np.zeros((3,), bool),
        sha256="6" * 64,
    )
    root = tmp_path / "cache"
    cache = Z.build_epoch_cache(
        root,
        dataset,
        plan,
        source_sha256="7" * 64,
        shard_size=2,
    )
    batch = cache.batch(0, 3)

    expected = [
        inputs
        for inputs, _, _, _ in R.iter_public_samples(
            compact, 0, ticks=[0, 2, 4]
        )
    ]
    for cached_leaf, expected_leaves in zip(
        jax.tree.leaves(batch.inputs),
        zip(*map(jax.tree.leaves, expected)),
        strict=True,
    ):
        cached_array = np.asarray(cached_leaf)
        expected_array = np.stack(expected_leaves)
        if np.issubdtype(cached_array.dtype, np.floating):
            np.testing.assert_allclose(cached_array, expected_array, rtol=0, atol=5e-8)
        else:
            assert np.array_equal(cached_array, expected_array)
    assert np.array_equal(
        np.asarray(batch.actions),
        np.stack([np.asarray(compact["actions"][tick, 0]) for tick in (0, 2, 4)]),
    )

    manifest = json.loads((root / "manifest.json").read_text())
    assert manifest["contract"]["disposable"] is True
    assert manifest["contract"]["authority"] == "authenticated-compact-chronology"
    assert manifest["contract"]["corpus"]["sample_index_sha256"] == "5" * 64
    with np.load(root / "shard-00000.npz", allow_pickle=False) as archive:
        assert "armies" not in archive.files
        assert "owners" not in archive.files

    with pytest.raises(Z.MaterializedCacheError, match="contract"):
        Z.MaterializedEpoch.open(
            root, expected_contract_sha256="0" * 64
        )

    shard = root / "shard-00000.npz"
    payload = bytearray(shard.read_bytes())
    payload[-1] ^= 1
    shard.write_bytes(payload)
    with pytest.raises(Z.MaterializedCacheError, match="digest"):
        Z.MaterializedEpoch.open(
            root,
            expected_contract_sha256=manifest["contract"]["contract_sha256"],
        )

def test_cache_open_rejects_semantic_tampering(tmp_path, monkeypatch):
    compact = _compact()
    dataset = _dataset(monkeypatch, compact)
    plan = R.EpochPlan(
        epoch=0,
        sample_indices=np.asarray((0, 2, 4), np.int64),
        symmetries=np.zeros((3,), np.uint8),
        phases=np.zeros((3,), np.uint8),
        is_build=np.zeros((3,), bool),
        sha256="6" * 64,
    )
    root = tmp_path / "cache"
    Z.build_epoch_cache(
        root,
        dataset,
        plan,
        source_sha256="7" * 64,
        shard_size=2,
    )
    manifest_path = root / "manifest.json"
    shard_path = root / "shard-00000.npz"
    original_manifest = manifest_path.read_bytes()
    original_shard = shard_path.read_bytes()
    manifest = json.loads(original_manifest)
    expected = manifest["contract"]["contract_sha256"]

    manifest["contract"]["abi"]["planes"] = 58
    manifest["payload_sha256"] = _manifest_digest(manifest)
    manifest_path.write_text(json.dumps(manifest, sort_keys=True) + "\n")
    with pytest.raises(Z.MaterializedCacheError, match="contract digest"):
        Z.MaterializedEpoch.open(root, expected_contract_sha256=expected)

    manifest_path.write_bytes(original_manifest)
    unexpected = root / "unexpected.tmp"
    unexpected.write_text("not part of the cache")
    with pytest.raises(Z.MaterializedCacheError, match="unexpected"):
        Z.MaterializedEpoch.open(root, expected_contract_sha256=expected)
    unexpected.unlink()

    _rewrite_shard(root, "actions", lambda value: value.astype(np.int16))
    with pytest.raises(Z.MaterializedCacheError, match="actions dtype"):
        Z.MaterializedEpoch.open(root, expected_contract_sha256=expected)

    shard_path.write_bytes(original_shard)
    manifest_path.write_bytes(original_manifest)
    _rewrite_shard(
        root,
        "build_mask",
        lambda value: value[:, :, :-1],
    )
    with pytest.raises(Z.MaterializedCacheError, match="build_mask shape"):
        Z.MaterializedEpoch.open(root, expected_contract_sha256=expected)
