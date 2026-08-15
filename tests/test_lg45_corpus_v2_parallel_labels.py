"""Deterministic spawned-worker tests for episode-major CPU labels."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from training.lg45 import corpus_v2_labels as L
from training.lg45 import corpus_v2_parallel_labels as P
from training.lg45 import corpus_v2_exact_subset_oracle as X


def _task(index: int, turns: int) -> P.EpisodeLabelTask:
    height = width = 5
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
    winner[-1] = index % 2
    arrays = {
        "actions": np.broadcast_to(
            np.asarray([L.KIND_PASS, 0, 0, 0, 0], dtype=np.int16),
            (turns, 2, 5),
        ).copy(),
        "episode_sequence": np.full((turns,), index, dtype=np.uint32),
        "episode_step": np.arange(turns, dtype=np.uint16),
        "state_armies": state_armies,
        "state_castles": np.zeros((turns, height, width), dtype=bool),
        "state_general_positions": np.broadcast_to(
            generals, (turns, 2, 2)
        ).copy(),
        "state_grid_dims": np.full((turns, 2), 5, dtype=np.int16),
        "state_ownership": state_ownership,
        "state_time": np.arange(turns, dtype=np.uint16),
        "terminated": terminated,
        "truncated": np.zeros((turns,), dtype=np.uint8),
        "winner": winner,
        "wire_army": wire_army,
        "wire_opp_army": np.full((turns, 2), 5, dtype=np.int32),
        "wire_opp_land": np.ones((turns, 2), dtype=np.uint16),
        "wire_owner": wire_owner,
        "wire_turn": np.broadcast_to(
            np.arange(turns, dtype=np.uint16)[:, None], (turns, 2)
        ).copy(),
        "wire_type": wire_type,
    }
    return P.EpisodeLabelTask(
        index=index,
        episode_id=f"{index + 1:064x}",
        arrays=arrays,
        mountains=np.zeros((height, width), dtype=bool),
    )


def test_spawned_workers_match_strict_one_worker_episode_order():
    tasks = (_task(0, 3), _task(1, 4), _task(2, 5))
    serial = P.label_tasks(tasks, workers=1, reserved_cpus=0)
    spawned = P.label_tasks(
        tasks, workers=2, reserved_cpus=0, max_inflight=2
    )
    assert [result.index for result in spawned] == [0, 1, 2]
    assert P.result_root(spawned) == P.result_root(serial)
    for left, right in zip(serial, spawned, strict=True):
        assert left.payload_sha256 == right.payload_sha256
        for name in left.labels:
            assert np.array_equal(left.labels[name], right.labels[name]), name


def test_spawned_cross_shard_groups_share_one_pool_and_yield_strict_order(
    monkeypatch,
):
    first = (_task(0, 8), _task(1, 7))
    second = (
        replace(_task(0, 2), episode_id="a" * 64),
        replace(_task(1, 3), episode_id="b" * 64),
    )
    serial = {
        index: P.label_tasks(tasks, workers=1, reserved_cpus=0)
        for index, tasks in ((7, first), (8, second))
    }
    original = P.ProcessPoolExecutor
    creations = []

    def counted_executor(*args, **kwargs):
        creations.append((args, kwargs))
        return original(*args, **kwargs)

    monkeypatch.setattr(P, "ProcessPoolExecutor", counted_executor)
    grouped = tuple(
        P.label_task_groups(
            ((7, first), (8, second)),
            workers=2,
            reserved_cpus=0,
            max_inflight=3,
        )
    )
    assert [index for index, _ in grouped] == [7, 8]
    assert len(creations) == 1
    for index, results in grouped:
        assert P.result_root(results) == P.result_root(serial[index])


def test_grouped_scheduler_rejects_gaps_and_cross_group_episode_collisions():
    with pytest.raises(P.ParallelLabelError, match="consecutive"):
        tuple(
            P.label_task_groups(
                ((3, (_task(0, 2),)), (5, (replace(_task(0, 2), episode_id="a" * 64),))),
                workers=1,
                reserved_cpus=0,
            )
        )
    with pytest.raises(P.ParallelLabelError, match="across label groups"):
        tuple(
            P.label_task_groups(
                ((3, (_task(0, 2),)), (4, (_task(0, 2),))),
                workers=1,
                reserved_cpus=0,
            )
        )


def test_worker_topology_is_affinity_aware_and_fails_oversubscription(monkeypatch):
    monkeypatch.setattr(P, "affinity_cpu_count", lambda: 16)
    assert P.validate_worker_topology(8, reserved_cpus=8)[
        "available_worker_cpus"
    ] == 8
    with pytest.raises(P.ParallelLabelError, match="exceeds affinity"):
        P.validate_worker_topology(9, reserved_cpus=8)
    assert P.validate_worker_topology(
        9, reserved_cpus=8, allow_oversubscription=True
    )["workers"] == 9


def test_parallel_tasks_require_exact_complete_episode_boundaries():
    task = _task(0, 3)
    task.arrays["terminated"][-1] = 0
    with pytest.raises(P.ParallelLabelError, match="boundary"):
        P.label_tasks((task,), workers=1, reserved_cpus=0)


def test_spawned_exact_subset_oracle_is_cpu_safe_and_deterministic():
    spec = X.worker_spec(
        X.ExactSubsetConfig(horizon=1, max_transitions_per_certificate=32)
    )
    tasks = []
    for index, turns in ((0, 3), (1, 4)):
        task = _task(index, turns)
        # Keep both synthetic seats explicitly outside the exact subset.  Seat
        # zero has a hidden cell inside H; seat one has a visible hostile cell
        # inside H.  This test exercises spawned-worker isolation and ordering,
        # not privileged state reconstruction.
        task.arrays["wire_type"][:, :, 0, 1] = L.TYPE_FOG
        task.arrays["wire_type"][:, 1, 4, 3] = L.TYPE_PLAIN
        task.arrays["wire_owner"][:, 1, 4, 3] = L.OWNER_OPP
        task.arrays["wire_army"][:, 1, 4, 3] = 2
        tasks.append(
            P.EpisodeLabelTask(
                index=task.index,
                episode_id=task.episode_id,
                arrays=task.arrays,
                mountains=task.mountains,
                oracle_worker_spec=spec,
            )
        )
    serial = P.label_tasks(tuple(tasks), workers=1, reserved_cpus=0)
    spawned = P.label_tasks(
        tuple(tasks), workers=2, reserved_cpus=0, max_inflight=2
    )
    assert P.result_root(serial) == P.result_root(spawned)
    assert all(result.oracle_id == spec["oracle_id"] for result in spawned)
    assert all(
        not np.any(result.labels["latest_recoverable_tick_valid"])
        for result in spawned
    )
