from __future__ import annotations

import concurrent.futures
import json
import multiprocessing
import os
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from generals.core import game
from generals.core.env import GeneralsEnv
from training import memory as M
from training.lg45 import corpus_format as CF
from training.lg45 import corpus_pipeline as CP
from training.lg45 import corpus_rollout as CR
from training.lg45.corpus_worker import process_raw_shard_spawned


def _initial_state(general0=(2, 2), general1=(15, 15), *, marker=0):
    grid = np.full((21, 21), -2, dtype=np.int32)
    grid[:18, :18] = 0
    grid[general0] = 1
    grid[general1] = 2
    if marker:
        grid[1, marker] = -2
    return game.create_initial_state(jnp.asarray(grid), grid_dims=(18, 18))


def _pool(*states):
    return jax.tree.map(lambda *values: jnp.stack(values), *states)


def _one_step_chunk():
    first = _initial_state(marker=3)
    second = _initial_state((2, 3), (15, 14), marker=4)
    pool = _pool(first, second)
    env = GeneralsEnv(mode="competition", pool_size=2)
    spec = CR.ProducerSpec(num_envs=1, rollout_length=1, episode_horizon=1)
    carry = CR.initialize_from_pool(pool, jax.random.PRNGKey(10), num_envs=1)
    routes = jnp.full((1, 2), CR.SCRIPT_ROUTES["pass"], dtype=jnp.int32)
    chunk = CR.make_rollout_producer(env, spec)(carry, pool, routes)
    return env, pool, carry, chunk


def _raw_archive(tmp_path: Path):
    _, _, carry, chunk = _one_step_chunk()
    contract = "1" * 64
    arrays = CP._raw_chunk_arrays(chunk, contract_sha256=contract, sequence=0)
    raw_path = tmp_path / CP.RAW_NAME(0)
    attestation = CF.write_archive_atomic(raw_path, arrays, compress=False)
    return contract, carry, chunk, raw_path, attestation


def test_board_digest_is_d4_and_seat_invariant():
    mountains = np.zeros((18, 21), dtype=bool)
    mountains[1, 4] = True
    mountains[12, 17] = True
    generals = np.asarray([[2, 3], [14, 18]])
    digest = CF.canonical_board_sha256(mountains, generals, (18, 21))

    encoded = np.zeros((18, 21), dtype=np.int8)
    encoded[mountains] = -2
    encoded[tuple(generals[0])] = 1
    encoded[tuple(generals[1])] = 2
    transformed = np.rot90(encoded)
    transformed = np.where(
        transformed == 1, 2, np.where(transformed == 2, 1, transformed)
    )
    transformed_mountains = transformed == -2
    transformed_generals = np.stack(
        [np.argwhere(transformed == 1)[0], np.argwhere(transformed == 2)[0]]
    )
    assert CF.canonical_board_sha256(
        transformed_mountains, transformed_generals, transformed.shape
    ) == digest
    assert CF.split_for_board(digest) in CF.SPLIT_NAMES


def test_deterministic_archive_and_collision_guard(tmp_path):
    arrays = {
        "z": np.arange(12, dtype=np.int32).reshape(3, 4),
        "a": np.asarray([True, False]),
    }
    left = CF.write_archive_atomic(tmp_path / "left.npz", arrays)
    right = CF.write_archive_atomic(tmp_path / "right.npz", arrays)
    assert left["sha256"] == right["sha256"]
    assert left["payload_sha256"] == right["payload_sha256"]
    with pytest.raises(CF.CollisionError):
        CF.write_archive_atomic(tmp_path / "left.npz", arrays)
    loaded = CF.load_archive(tmp_path / "left.npz", expected_sha256=left["sha256"])
    assert np.array_equal(loaded["z"], arrays["z"])


def test_deterministic_archive_hashes_zero_sized_shapes_without_collision(tmp_path):
    left_arrays = {
        "empty_terminal": np.zeros((0, 21, 21), dtype=np.int32),
        "empty_vector": np.zeros((0,), dtype=np.int32),
    }
    right_arrays = {
        "empty_terminal": np.zeros((0, 21, 21), dtype=np.int32),
        "empty_vector": np.zeros((0,), dtype=np.int32),
    }
    left = CF.write_archive_atomic(tmp_path / "empty-left.npz", left_arrays)
    right = CF.write_archive_atomic(tmp_path / "empty-right.npz", right_arrays)
    assert left["sha256"] == right["sha256"]
    assert left["payload_sha256"] == right["payload_sha256"]
    changed_shape = CF.array_payload_sha256(
        {
            "empty_terminal": np.zeros((0, 21, 20), dtype=np.int32),
            "empty_vector": np.zeros((0,), dtype=np.int32),
        }
    )
    assert changed_shape != left["payload_sha256"]


def test_rollout_reset_is_both_seats_and_last_state_is_pre_reset():
    _, pool, _, chunk = _one_step_chunk()
    concrete = jax.device_get(chunk)
    assert concrete.steps.truncated.tolist() == [[True]]
    assert concrete.steps.terminated.tolist() == [[False]]
    assert concrete.steps.episode_steps.tolist() == [[0]]
    assert concrete.final_carry.episode_sequences.tolist() == [1]
    assert concrete.final_carry.episode_steps.tolist() == [0]
    assert concrete.final_carry.pool_slots.tolist() == [1]
    assert concrete.steps.successor.time.tolist() == [[1]]
    assert concrete.final_carry.game_state.time.tolist() == [0]
    expected = M.init_from_frame(concrete.final_carry.observations)
    for name in M.MemoryState._fields:
        assert np.array_equal(
            np.asarray(getattr(concrete.final_carry.memories, name)),
            np.asarray(getattr(expected, name)),
        ), name
    assert concrete.steps.actions.tolist() == [[[[1, 0, 0, 0, 0], [1, 0, 0, 0, 0]]]]


def test_raw_worker_separates_public_and_privileged_and_is_spawn_safe(tmp_path):
    contract, _, _, raw_path, raw_attestation = _raw_archive(tmp_path)
    staged = tmp_path / "staged" / "000000"
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=1, mp_context=multiprocessing.get_context("spawn")
    ) as executor:
        result = executor.submit(
            process_raw_shard_spawned,
            str(raw_path),
            str(staged),
            contract,
            0,
            raw_attestation["sha256"],
        ).result(timeout=120)
    public = CF.load_archive(staged / CP.PUBLIC_NAME(0), expected_sha256=result["public"]["sha256"])
    privileged = CF.load_archive(
        staged / CP.PRIVILEGED_NAME(0),
        expected_sha256=result["privileged"]["sha256"],
    )
    public_meta = CF.validate_public_payload(public)
    privileged_meta = CF.validate_privileged_payload(privileged)
    assert public_meta["pair_sha256"] == privileged_meta["pair_sha256"]
    assert public_meta["production_admissible"] is False
    assert "state_armies" not in public
    assert "wire_army" not in privileged
    assert public["behavior_policy_id"].tolist() == [[[CR.SCRIPT_ROUTES["pass"]] * 2]]
    assert result["coverage"]["actor_turns"] == 2
    assert result["coverage"]["truncated_games"] == 1


def test_raw_tail_recovers_write_before_continuation_crash(tmp_path):
    contract, carry, chunk, raw_path, raw_attestation = _raw_archive(tmp_path)
    (tmp_path / "producer").mkdir()
    recovered_sequence, recovered = CP._recover_producer_from_raw(
        tmp_path,
        contract,
        0,
        carry,
        {0: (raw_path, raw_attestation["sha256"])},
    )
    assert recovered_sequence == 1
    assert np.array_equal(
        np.asarray(recovered.episode_sequences),
        np.asarray(chunk.final_carry.episode_sequences),
    )
    assert (tmp_path / "producer" / CP.PRODUCER_STATE_NAME(1)).is_file()


def test_atomic_stage_cleanup_and_pair_publish_resume(tmp_path):
    contract, _, _, raw_path, raw_attestation = _raw_archive(tmp_path)
    (tmp_path / "queue/staged").mkdir(parents=True)
    (tmp_path / "queue/working").mkdir()
    incomplete = tmp_path / "queue/working/000001-999"
    incomplete.mkdir()
    (incomplete / "partial").write_bytes(b"partial")
    assert CP._stage_inventory(tmp_path) == set()
    assert incomplete.exists()
    CP._clean_stale_working_directories(tmp_path)
    assert not incomplete.exists()
    unexpected = tmp_path / "queue/staged/.000002.working-888"
    unexpected.mkdir()
    with pytest.raises(CF.CollisionError, match="unexpected staging member"):
        CP._stage_inventory(tmp_path)
    unexpected.rmdir()

    staged = tmp_path / "queue/staged/000000"
    result = CP.process_raw_shard(
        str(raw_path), str(staged), contract, 0, raw_attestation["sha256"]
    )
    (tmp_path / "public").mkdir()
    (tmp_path / "privileged").mkdir()
    # Simulate a crash after the public member moved but before its sidecar or progress.
    os.replace(staged / CP.PUBLIC_NAME(0), tmp_path / "public" / CP.PUBLIC_NAME(0))
    config = object.__new__(CP.CorpusConfig)
    run = CP.CorpusRun(tmp_path, config, resume=True)
    run.progress = {
        "complete": False,
        "contract_sha256": contract,
        "coverage": CF.Coverage().to_dict(),
        "format": CF.FORMAT,
        "run_binding_sha256": "2" * 64,
        "shards": [],
        "version": CF.FORMAT_VERSION,
    }
    entry = run.publish(0)
    assert entry["pair_sha256"] == result["pair_sha256"]
    assert (tmp_path / "privileged" / CP.PRIVILEGED_NAME(0)).is_file()
    assert run.coverage.actor_turns == 2


def test_live_worker_directory_survives_concurrent_stage_inventory(tmp_path, monkeypatch):
    contract, _, _, raw_path, raw_attestation = _raw_archive(tmp_path)
    (tmp_path / "queue/staged").mkdir(parents=True)
    (tmp_path / "queue/working").mkdir()
    final_staging = tmp_path / "queue/staged/000000"
    original = CF.write_archive_atomic
    observed = {"inventories": 0}

    def inventory_during_archive(path, arrays, **kwargs):
        path = Path(path)
        assert path.parent.parent.name == "working"
        assert path.parent.is_dir()
        assert CP._stage_inventory(tmp_path) == set()
        assert path.parent.is_dir(), "inventory removed a live worker directory"
        observed["inventories"] += 1
        return original(path, arrays, **kwargs)

    monkeypatch.setattr(CF, "write_archive_atomic", inventory_during_archive)
    CP.process_raw_shard(
        str(raw_path),
        str(final_staging),
        contract,
        0,
        raw_attestation["sha256"],
    )
    assert observed["inventories"] == 2
    assert final_staging.is_dir()
    assert CP._stage_inventory(tmp_path) == {0}
    assert list((tmp_path / "queue/working").iterdir()) == []


def test_guarded_config_and_affinity_worker_bound(monkeypatch):
    producer = CR.ProducerSpec(num_envs=1, rollout_length=1, episode_horizon=1)
    topology = CP.ResourceTopology(0, 1, 1)
    with pytest.raises(ValueError, match="production admission is unavailable"):
        CP.CorpusConfig(
            seed=1,
            split="train",
            target_actor_turns=2,
            pool_size=16,
            producer=producer,
            topology=topology,
            smoke=True,
            require_production_admission=True,
        )
    with pytest.raises(ValueError, match="100,000"):
        CP.CorpusConfig(
            seed=1,
            split="train",
            target_actor_turns=100_001,
            pool_size=16,
            producer=CR.ProducerSpec(
                num_envs=1, rollout_length=1, episode_horizon=1200
            ),
            topology=topology,
            smoke=False,
        )
    monkeypatch.setattr(os, "cpu_count", lambda: 8)
    monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: set(range(6)))
    with pytest.raises(ValueError, match="1..2"):
        CP.ResourceTopology.detect(
            reserved_logical_cpus=4, worker_processes=3, producer_devices=1
        )


def test_contract_is_json_stable_and_binds_bootstrap_profile():
    config = CP.CorpusConfig(
        seed=3,
        split="train",
        target_actor_turns=2,
        pool_size=16,
        producer=CR.ProducerSpec(num_envs=1, rollout_length=1, episode_horizon=1),
        topology=CP.ResourceTopology(0, 1, 1),
        smoke=True,
        requested_platform="cpu",
    )
    contract = config.contract()
    assert json.loads(CF.canonical_json(contract)) == contract
    assert contract["schema_profile"] == CF.SCHEMA_PROFILE
    assert contract["production_admissible"] is False
    assert "training/lg45/corpus_rollout.py" in contract["provenance"]["source_sha256"]
    assert len(config.contract_sha256) == 64


def test_queue_depth_one_generates_multiple_chunks_and_exactly_resumes(tmp_path):
    root = tmp_path / "corpus"
    config = CP.CorpusConfig(
        seed=31,
        split="train",
        target_actor_turns=4,
        pool_size=16,
        producer=CR.ProducerSpec(num_envs=1, rollout_length=1, episode_horizon=1200),
        topology=CP.ResourceTopology(0, 1, 1),
        requested_platform="cpu",
    )

    manifest = CP.generate_corpus(root, config)
    assert manifest["coverage"]["actor_turns"] == 4
    assert [entry["index"] for entry in manifest["shards"]] == [0, 1]

    progress_before = (root / CP.PROGRESS_FILE).read_bytes()
    resumed = CP.generate_corpus(root, config, resume=True)
    assert resumed == manifest
    assert (root / CP.PROGRESS_FILE).read_bytes() == progress_before
