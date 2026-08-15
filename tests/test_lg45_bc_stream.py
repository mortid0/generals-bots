from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest

from training import policy as P
from training.lg45 import bc_stream as Z
from training.lg45 import replay as R


def _compact(seed: int, ticks: int = 8, height: int = 5, width: int = 5):
    rng = np.random.default_rng(seed)
    owners = np.full((ticks, height, width), -1, np.int8)
    armies = np.zeros((ticks, height, width), np.int32)
    owners[:, 0, 0] = 0
    owners[:, height - 1, width - 1] = 1
    armies[:, 0, 0] = 2 + rng.integers(0, 5)
    armies[:, height - 1, width - 1] = 2 + rng.integers(0, 5)
    actions = np.zeros((ticks, 2, 5), np.int32)
    actions[..., 0] = P.ENGINE_KIND_PASS
    labelled = np.ones((ticks, 2), bool)
    labelled[-1] = False
    labelled[0, 1] = False
    return {
        "version": 1,
        "height": height,
        "width": width,
        "players": ["alpha", "beta"],
        "winner": int(seed % 2),
        "armies": armies,
        "owners": owners,
        "mountains": np.zeros((height, width), bool),
        "generals": np.asarray(((0, 0), (height - 1, width - 1)), np.int32),
        "castle_builds": np.empty((0, 5), np.int32),
        "actions": actions,
        "labelled": labelled,
    }


def _write_compact(path, compact) -> str:
    meta = {
        key: value
        for key, value in compact.items()
        if not isinstance(value, np.ndarray)
    }
    arrays = {
        key: value for key, value in compact.items() if isinstance(value, np.ndarray)
    }
    with path.open("wb") as handle:
        np.savez(
            handle,
            meta=np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=np.uint8),
            **arrays,
        )
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _fake_dataset(tmp_path, record_count: int = 2):
    dataset = object.__new__(R.AuthenticatedDataset)
    records = []
    sample_record: list[int] = []
    sample_tick: list[int] = []
    sample_seat: list[int] = []
    for index in range(record_count):
        compact = _compact(seed=index)
        path = tmp_path / f"compact-{index}.npz"
        digest = _write_compact(path, compact)
        seat = index % 2
        labelled = np.asarray(compact["labelled"], bool)[:, seat]
        ticks = np.flatnonzero(labelled)
        ticks = ticks[ticks < len(compact["armies"]) - 1]
        records.append(
            {
                "record_id": f"synthetic-{index}",
                "_compact_path": str(path),
                "compact_sha256": digest,
                "seat": seat,
            }
        )
        for tick in ticks:
            sample_record.append(index)
            sample_tick.append(int(tick))
            sample_seat.append(seat)
    dataset.records = tuple(records)
    dataset.split = "train"
    dataset.record_indices = np.asarray(sample_record, np.int32)
    dataset.ticks = np.asarray(sample_tick, np.int32)
    dataset.seats = np.asarray(sample_seat, np.int8)
    dataset.phases = np.zeros(len(sample_tick), np.int8)
    dataset.is_build = np.zeros(len(sample_tick), bool)
    dataset.phase_exposures = np.asarray([1.0], np.float64)
    dataset.max_repeats = 4
    dataset.attestation = {
        "split_manifest_sha256": "a" * 64,
        "split_payload_sha256": "b" * 64,
        "corpus_content_sha256": "c" * 64,
        "payload_set_sha256": "d" * 64,
        "sample_index_sha256": "e" * 64,
    }
    return dataset


def _plan(dataset, samples: int, epoch: int = 0):
    rng = np.random.default_rng(1000 + epoch)
    selected = rng.integers(0, len(dataset.ticks), samples).astype(np.int64)
    symmetries = rng.integers(0, 8, samples, dtype=np.uint8)
    phases = dataset.phases[selected].astype(np.uint8)
    builds = dataset.is_build[selected]
    return R.EpochPlan(
        epoch,
        selected,
        symmetries,
        phases,
        builds,
        R._plan_digest(epoch, selected, symmetries, phases, builds),
    )


SOURCE = "f" * 64


def test_store_builds_and_reopens_with_contract(tmp_path):
    dataset = _fake_dataset(tmp_path)
    store = Z.build_canonical_store(
        tmp_path / "store", dataset, source_sha256=SOURCE, workers=1
    )
    contract = Z.store_contract(dataset, source_sha256=SOURCE)
    reopened = Z.CanonicalSampleStore.open(
        tmp_path / "store", expected_contract_sha256=contract["contract_sha256"]
    )
    assert reopened.manifest["samples"] == store.manifest["samples"]
    assert reopened.manifest["samples"] == len(dataset.ticks)
    with pytest.raises(Z.CanonicalStoreError, match="contract"):
        Z.CanonicalSampleStore.open(
            tmp_path / "store", expected_contract_sha256="0" * 64
        )


def test_store_groups_contain_canonical_inputs_and_aux(tmp_path):
    dataset = _fake_dataset(tmp_path)
    store = Z.build_canonical_store(
        tmp_path / "store", dataset, source_sha256=SOURCE, workers=1
    )
    payload = store.load_group(0)
    count = int(store.entries_by_record[0]["samples"])
    for name, (tail, dtype) in Z.GROUP_FIELDS.items():
        assert payload[name].shape == (count, *tail)
        assert payload[name].dtype == dtype
    # Canonical inputs must match a direct sealed-materializer replay.
    compact = R._load_compact(dataset.records[0]["_compact_path"])
    ticks = sorted(payload["ticks"].tolist())
    direct = R.materialize_canonical_ticks(compact, 0, ticks)
    import jax

    for name, leaf in zip(
        ("planes", "history", "move_mask8", "build_mask", "active"),
        jax.tree.leaves(direct),
        strict=True,
    ):
        assert np.array_equal(payload[name], np.asarray(leaf))


def test_interrupted_build_resumes_and_multiworker_matches(tmp_path):
    dataset = _fake_dataset(tmp_path, record_count=3)
    first = Z.build_canonical_store(
        tmp_path / "store-a", dataset, source_sha256=SOURCE, workers=1
    )
    # Simulate an interrupted build: keep group files, delete the manifest.
    (tmp_path / "store-b").mkdir()
    (tmp_path / "store-b" / "groups").mkdir()
    for entry in first.manifest["groups"][:2]:
        source_path = tmp_path / "store-a" / "groups" / entry["member"]
        target = tmp_path / "store-b" / "groups" / entry["member"]
        target.write_bytes(source_path.read_bytes())
    resumed = Z.build_canonical_store(
        tmp_path / "store-b", dataset, source_sha256=SOURCE, workers=1
    )
    parallel = Z.build_canonical_store(
        tmp_path / "store-c", dataset, source_sha256=SOURCE, workers=2
    )
    for record_index in range(3):
        base = first.load_group(record_index)
        for other in (resumed, parallel):
            payload = other.load_group(record_index)
            for name in Z.GROUP_FIELDS:
                assert np.array_equal(base[name], payload[name])


def test_plan_index_and_batch_assembly_match_direct_gather(tmp_path):
    dataset = _fake_dataset(tmp_path)
    store = Z.build_canonical_store(
        tmp_path / "store", dataset, source_sha256=SOURCE, workers=1
    )
    plan = _plan(dataset, samples=12)
    index = Z.plan_index(dataset, store, plan)
    cache = Z._GroupCache(store, capacity=4)
    batch = Z.assemble_batch(cache, index, 4, 4)
    for row in range(4):
        sample = int(plan.sample_indices[4 + row])
        record_index = int(dataset.record_indices[sample])
        tick = int(dataset.ticks[sample])
        payload = store.load_group(record_index)
        position = int(np.searchsorted(np.sort(payload["ticks"]), tick))
        assert np.array_equal(batch["planes"][row], payload["planes"][position])
        assert np.array_equal(
            batch["aux_enemy_general"][row], payload["aux_enemy_general"][position]
        )
    assert np.array_equal(batch["symmetries"], plan.symmetries[4:8].astype(np.int32))


def test_epoch_stream_is_ordered_deterministic_and_resumable(tmp_path):
    dataset = _fake_dataset(tmp_path)
    store = Z.build_canonical_store(
        tmp_path / "store", dataset, source_sha256=SOURCE, workers=1
    )
    plan = _plan(dataset, samples=12)
    index = Z.plan_index(dataset, store, plan)
    cache = Z._GroupCache(store, capacity=4)

    sequential = [
        Z.assemble_batch(cache, index, start, 4) for start in range(0, 12, 4)
    ]
    streamed = list(
        Z.EpochBatchStream(
            cache, index, batch_size=4, threads=3, prefetch_batches=2
        )
    )
    assert [start for start, _ in streamed] == [0, 4, 8]
    for (_, streamed_batch), direct in zip(streamed, sequential, strict=True):
        for name in direct:
            assert np.array_equal(streamed_batch[name], direct[name])

    tail = list(
        Z.EpochBatchStream(
            cache, index, batch_size=4, start_cursor=8, threads=2,
            prefetch_batches=2,
        )
    )
    assert [start for start, _ in tail] == [8]
    for name in sequential[2]:
        assert np.array_equal(tail[0][1][name], sequential[2][name])


def test_incremental_store_extends_coverage_per_plan(tmp_path):
    dataset = _fake_dataset(tmp_path, record_count=3)
    partial = Z.build_canonical_store(
        tmp_path / "store",
        dataset,
        source_sha256=SOURCE,
        workers=1,
        record_indices=[0],
    )
    assert sorted(partial.entries_by_record) == [0]
    extended = Z.build_canonical_store(
        tmp_path / "store",
        dataset,
        source_sha256=SOURCE,
        workers=1,
        record_indices=[0, 2],
    )
    assert sorted(extended.entries_by_record) == [0, 2]
    # Reopening with no new records keeps the union coverage.
    reopened = Z.build_canonical_store(
        tmp_path / "store",
        dataset,
        source_sha256=SOURCE,
        workers=1,
        record_indices=[2],
    )
    assert sorted(reopened.entries_by_record) == [0, 2]
    full = Z.build_canonical_store(
        tmp_path / "store", dataset, source_sha256=SOURCE, workers=1
    )
    assert sorted(full.entries_by_record) == [0, 1, 2]
    reference = Z.build_canonical_store(
        tmp_path / "store-ref", dataset, source_sha256=SOURCE, workers=1
    )
    for record_index in range(3):
        left = full.load_group(record_index)
        right = reference.load_group(record_index)
        for name in Z.GROUP_FIELDS:
            assert np.array_equal(left[name], right[name])


def test_plan_referencing_missing_record_is_rejected(tmp_path):
    dataset = _fake_dataset(tmp_path)
    store = Z.build_canonical_store(
        tmp_path / "store", dataset, source_sha256=SOURCE, workers=1
    )
    del store.entries_by_record[0]
    plan = _plan(dataset, samples=8)
    with pytest.raises(Z.CanonicalStoreError, match="missing from the store"):
        Z.plan_index(dataset, store, plan)
