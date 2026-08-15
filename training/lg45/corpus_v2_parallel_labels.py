"""Bounded spawned-process labeling for complete episode-major shards.

Workers import only NumPy corpus components.  The parent sets CPU-only and
single-threaded BLAS environment variables before creating a ``spawn`` pool,
keeps at most a configurable number of tasks in flight, and reassembles
results strictly by authenticated episode ordinal.  This avoids CUDA state in
children and bounds IPC/RSS while using the Ryzen cores left after reserving
threads for the rollout producer and operating system.
"""

from __future__ import annotations

from collections import deque
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import dataclass
import multiprocessing
import os
from pathlib import Path
import time
from typing import Any, Iterable, Iterator, Mapping, Sequence

import numpy as np

from training.lg45 import corpus_format as CF
from training.lg45 import corpus_v2_episode_compactor as E
from training.lg45 import corpus_v2_labels as L
from training.lg45 import corpus_v2_materializer as M
from training.lg45 import corpus_v2_oracle as O


FORMAT = "lg45-episode-major-parallel-labels"
VERSION = 3
DEFAULT_RESERVED_CPUS = 8
DEFAULT_INFLIGHT_MULTIPLIER = 2


class ParallelLabelError(RuntimeError):
    """A task, worker topology, or deterministic result violates the contract."""


@dataclass(frozen=True)
class EpisodeLabelTask:
    index: int
    episode_id: str
    arrays: dict[str, np.ndarray]
    mountains: np.ndarray
    oracle_worker_spec: dict[str, Any] | None = None


@dataclass(frozen=True)
class EpisodeLabelResult:
    index: int
    episode_id: str
    labels: dict[str, np.ndarray]
    payload_sha256: str
    transitions: int
    elapsed_seconds: float
    oracle_id: str


def affinity_cpu_count() -> int:
    try:
        count = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        count = os.cpu_count() or 1
    return max(1, int(count))


def configure_cpu_worker_environment() -> None:
    """Pin child imports away from CUDA and nested BLAS thread pools."""

    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"


def validate_worker_topology(
    workers: int,
    *,
    reserved_cpus: int = DEFAULT_RESERVED_CPUS,
    allow_oversubscription: bool = False,
) -> dict[str, int]:
    if type(workers) is not int or workers <= 0:
        raise ParallelLabelError("workers must be a positive integer")
    if type(reserved_cpus) is not int or reserved_cpus < 0:
        raise ParallelLabelError("reserved_cpus must be a nonnegative integer")
    logical = affinity_cpu_count()
    available = max(1, logical - reserved_cpus)
    if workers > available and not allow_oversubscription:
        raise ParallelLabelError(
            f"workers={workers} exceeds affinity CPUs minus reserve ({available})"
        )
    return {
        "affinity_logical_cpus": logical,
        "available_worker_cpus": available,
        "reserved_cpus": reserved_cpus,
        "workers": workers,
    }


_TASK_REQUIRED = frozenset(
    {
        "actions",
        "episode_sequence",
        "episode_step",
        "state_armies",
        "state_castles",
        "state_general_positions",
        "state_grid_dims",
        "state_ownership",
        "state_time",
        "terminated",
        "truncated",
        "winner",
        "wire_army",
        "wire_opp_army",
        "wire_opp_land",
        "wire_owner",
        "wire_turn",
        "wire_type",
    }
)


def _lane_axis(value: Any) -> np.ndarray:
    return np.ascontiguousarray(np.asarray(value)[:, None, ...])


def _label_one(task: EpisodeLabelTask) -> EpisodeLabelResult:
    started = time.perf_counter()
    if not isinstance(task, EpisodeLabelTask):
        raise ParallelLabelError("worker task has the wrong type")
    if type(task.index) is not int or task.index < 0:
        raise ParallelLabelError("episode task index must be nonnegative")
    if not isinstance(task.episode_id, str) or CF.SHA256_RE.fullmatch(task.episode_id) is None:
        raise ParallelLabelError("episode task ID must be a SHA-256")
    missing = _TASK_REQUIRED - set(task.arrays)
    if missing:
        raise ParallelLabelError(f"episode task is missing {sorted(missing)}")
    steps = np.asarray(task.arrays["episode_step"])
    if steps.ndim != 1 or steps.size <= 0:
        raise ParallelLabelError("episode task must contain a nonempty flat stream")
    count = int(steps.size)
    if any(np.asarray(value).shape[0] != count for value in task.arrays.values()):
        raise ParallelLabelError("episode task transition lengths disagree")
    if not np.array_equal(steps.astype(np.int64), np.arange(count, dtype=np.int64)):
        raise ParallelLabelError("episode task does not begin at step zero")
    boundary = np.asarray(task.arrays["terminated"], dtype=bool) | np.asarray(
        task.arrays["truncated"], dtype=bool
    )
    if np.any(boundary[:-1]) or not bool(boundary[-1]):
        raise ParallelLabelError("episode task does not end at exactly one boundary")
    mountains = np.asarray(task.mountains)
    grid_shape = np.asarray(task.arrays["state_armies"]).shape[1:]
    if mountains.shape != grid_shape or mountains.dtype != np.dtype(bool):
        raise ParallelLabelError("episode task mountains have the wrong shape/dtype")

    expanded = {name: _lane_axis(value) for name, value in task.arrays.items()}
    try:
        public, _ = L.label_public_chunk(
            {
                name: expanded[name]
                for name in (
                    "wire_type",
                    "wire_owner",
                    "wire_army",
                    "wire_turn",
                    "wire_opp_land",
                    "wire_opp_army",
                    "actions",
                    "episode_sequence",
                    "episode_step",
                    "truncated",
                )
            },
            expanded["state_grid_dims"],
        )
        route = L.route_truth_labels(
            expanded["state_armies"],
            expanded["state_ownership"],
            mountains[None, ...],
            expanded["state_general_positions"],
            expanded["state_grid_dims"],
            expanded["state_time"],
        )
        capture = L.capture_horizon_labels(
            expanded["episode_sequence"],
            expanded["winner"],
            expanded["terminated"],
            expanded["truncated"],
        )
        for horizon in L.CAPTURE_HORIZONS:
            if np.any(capture[f"capture_within_{horizon}_valid"] != 1):
                raise ParallelLabelError("complete episode has invalid capture lookahead")
        oracle: O.CounterfactualOracle = O.AbsentCounterfactualOracle()
        if task.oracle_worker_spec is not None:
            # Import only after the spawned initializer has pinned JAX to CPU.
            # The absent path remains NumPy-only and never imports exact rules.
            from training.lg45 import corpus_v2_exact_subset_oracle as X

            oracle = X.oracle_from_worker_spec(
                task.oracle_worker_spec, task.mountains
            )
        recoverability = O.recoverability_targets(oracle, expanded)
        privileged = L.assemble_privileged_labels(
            capture, route, recoverability
        )
        counterfactual = M._counterfactual_labels(expanded)
    except (L.LabelContractError, O.OracleContractError) as error:
        raise ParallelLabelError(str(error)) from error
    labels = {
        **{name: np.ascontiguousarray(value[:, 0]) for name, value in public.items()},
        **{name: np.ascontiguousarray(value[:, 0]) for name, value in privileged.items()},
        **{
            name: np.ascontiguousarray(value[:, 0])
            for name, value in counterfactual.items()
        },
    }
    if any(value.shape[0] != count for value in labels.values()):
        raise ParallelLabelError("worker label lengths disagree")
    payload = CF.array_payload_sha256(labels)
    return EpisodeLabelResult(
        index=task.index,
        episode_id=task.episode_id,
        labels=labels,
        payload_sha256=payload,
        transitions=count,
        elapsed_seconds=time.perf_counter() - started,
        oracle_id=oracle.oracle_id,
    )


def _worker_initializer() -> None:
    configure_cpu_worker_environment()


@dataclass
class _PendingGroup:
    index: int
    tasks: tuple[EpisodeLabelTask, ...]
    results: list[EpisodeLabelResult | None]
    submit_cursor: int = 0

    @property
    def complete(self) -> bool:
        return all(result is not None for result in self.results)


def _validate_group(
    raw_index: Any,
    raw_tasks: Sequence[EpisodeLabelTask],
    *,
    expected_index: int | None,
    seen_episode_ids: set[str],
) -> _PendingGroup:
    if type(raw_index) is not int or raw_index < 0:
        raise ParallelLabelError("label group index must be a nonnegative integer")
    if expected_index is not None and raw_index != expected_index:
        raise ParallelLabelError("label groups must be consecutive and strictly ordered")
    tasks = tuple(raw_tasks)
    if not tasks:
        raise ParallelLabelError("label group must contain at least one episode")
    if [task.index for task in tasks] != list(range(len(tasks))):
        raise ParallelLabelError("episode tasks must have consecutive ordered indexes")
    episode_ids = [task.episode_id for task in tasks]
    if len(set(episode_ids)) != len(episode_ids):
        raise ParallelLabelError("episode task IDs must be unique within a group")
    duplicates = seen_episode_ids.intersection(episode_ids)
    if duplicates:
        raise ParallelLabelError("episode task IDs must be unique across label groups")
    seen_episode_ids.update(episode_ids)
    return _PendingGroup(raw_index, tasks, [None] * len(tasks))


def label_task_groups(
    groups: Iterable[tuple[int, Sequence[EpisodeLabelTask]]],
    *,
    workers: int,
    reserved_cpus: int = DEFAULT_RESERVED_CPUS,
    max_inflight: int | None = None,
    allow_oversubscription: bool = False,
) -> Iterator[tuple[int, tuple[EpisodeLabelResult, ...]]]:
    """Label ordered shard groups through one bounded spawned-process pool.

    The input iterator is consumed only while task slots are available, so it
    also serves as a bounded producer queue for authenticated raw shards.  A
    later group may finish first, but results are yielded only after every
    preceding group is complete.  Callers can therefore publish immediately
    in strict source order without recreating the process pool per shard.
    """

    validate_worker_topology(
        workers,
        reserved_cpus=reserved_cpus,
        allow_oversubscription=allow_oversubscription,
    )
    if max_inflight is None:
        max_inflight = DEFAULT_INFLIGHT_MULTIPLIER * workers
    if type(max_inflight) is not int or max_inflight < workers:
        raise ParallelLabelError("max_inflight must be an integer at least workers")
    iterator = iter(groups)
    expected_group: int | None = None
    seen_episode_ids: set[str] = set()
    if workers == 1:
        for raw_index, raw_tasks in iterator:
            group = _validate_group(
                raw_index,
                raw_tasks,
                expected_index=expected_group,
                seen_episode_ids=seen_episode_ids,
            )
            expected_group = group.index + 1
            yield group.index, tuple(_label_one(task) for task in group.tasks)
        return

    configure_cpu_worker_environment()
    context = multiprocessing.get_context("spawn")
    queued: deque[_PendingGroup] = deque()
    pending: dict[Any, tuple[_PendingGroup, int]] = {}
    exhausted = False

    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=context,
        initializer=_worker_initializer,
    ) as executor:
        while pending or queued or not exhausted:
            while len(pending) < max_inflight and not exhausted:
                group = next(
                    (item for item in queued if item.submit_cursor < len(item.tasks)),
                    None,
                )
                if group is None:
                    try:
                        raw_index, raw_tasks = next(iterator)
                    except StopIteration:
                        exhausted = True
                        break
                    group = _validate_group(
                        raw_index,
                        raw_tasks,
                        expected_index=expected_group,
                        seen_episode_ids=seen_episode_ids,
                    )
                    expected_group = group.index + 1
                    queued.append(group)
                task_index = group.submit_cursor
                future = executor.submit(_label_one, group.tasks[task_index])
                pending[future] = (group, task_index)
                group.submit_cursor += 1

            while queued and queued[0].complete:
                group = queued.popleft()
                yield group.index, tuple(
                    result for result in group.results if result is not None
                )
            if not pending:
                if exhausted:
                    break
                continue
            completed, _ = wait(tuple(pending), return_when=FIRST_COMPLETED)
            for future in completed:
                group, expected_index = pending.pop(future)
                result = future.result()
                task = group.tasks[expected_index]
                if (
                    result.index != expected_index
                    or result.episode_id != task.episode_id
                ):
                    raise ParallelLabelError("worker returned the wrong task index")
                group.results[expected_index] = result
    if queued or pending:
        raise ParallelLabelError("worker pool left an episode group incomplete")


def label_tasks(
    tasks: Sequence[EpisodeLabelTask],
    *,
    workers: int,
    reserved_cpus: int = DEFAULT_RESERVED_CPUS,
    max_inflight: int | None = None,
    allow_oversubscription: bool = False,
) -> tuple[EpisodeLabelResult, ...]:
    """Compatibility wrapper for one strictly ordered episode group."""

    ordered = tuple(tasks)
    if not ordered:
        validate_worker_topology(
            workers,
            reserved_cpus=reserved_cpus,
            allow_oversubscription=allow_oversubscription,
        )
        return ()
    labeled = tuple(
        label_task_groups(
            ((0, ordered),),
            workers=workers,
            reserved_cpus=reserved_cpus,
            max_inflight=max_inflight,
            allow_oversubscription=allow_oversubscription,
        )
    )
    if len(labeled) != 1 or labeled[0][0] != 0:
        raise ParallelLabelError("single label group was not returned exactly once")
    return labeled[0][1]


def load_compacted_tasks(
    shard_path: Path | str,
    board_archive_path: Path | str,
    *,
    oracle_worker_spec: Mapping[str, Any] | None = None,
) -> tuple[EpisodeLabelTask, ...]:
    """Load one authenticated compaction shard into bounded episode tasks."""

    arrays = CF.load_archive(shard_path)
    board = CF.load_archive(board_archive_path)
    return tasks_from_compacted_arrays(
        arrays, board, oracle_worker_spec=oracle_worker_spec
    )


def tasks_from_compacted_arrays(
    arrays: Mapping[str, Any],
    board: Mapping[str, Any],
    *,
    oracle_worker_spec: Mapping[str, Any] | None = None,
) -> tuple[EpisodeLabelTask, ...]:
    """Build episode tasks from already authenticated in-memory archives.

    The full materialization pipeline uses this form so each large raw shard
    and the small immutable board table are read exactly once.  The path-based
    helper above remains the convenient standalone entry point.
    """

    if "state_mountains" not in board:
        raise ParallelLabelError("privileged board table lacks state_mountains")
    mountains = np.asarray(board["state_mountains"])
    if oracle_worker_spec is not None and not isinstance(
        oracle_worker_spec, Mapping
    ):
        raise ParallelLabelError("oracle worker spec must be a mapping or None")
    bound_oracle_spec = (
        None if oracle_worker_spec is None else dict(oracle_worker_spec)
    )
    offsets = np.asarray(arrays.get(E.OFFSETS_MEMBER))
    if offsets.ndim != 1 or offsets.dtype != np.dtype(np.uint32) or offsets.size < 2:
        raise ParallelLabelError("compacted episode offsets are invalid")
    descriptors = CF.decode_metadata(np.asarray(arrays[E.EPISODES_MEMBER])).get(
        "episodes"
    )
    if not isinstance(descriptors, list) or len(descriptors) + 1 != offsets.size:
        raise ParallelLabelError("compacted descriptor/offset counts disagree")
    transition_names = sorted(
        name
        for name, value in arrays.items()
        if name not in (E.METADATA_MEMBER, E.EPISODES_MEMBER, E.OFFSETS_MEMBER)
        and np.asarray(value).ndim >= 1
        and np.asarray(value).shape[0] == int(offsets[-1])
    )
    tasks: list[EpisodeLabelTask] = []
    for index, descriptor in enumerate(descriptors):
        start, stop = int(offsets[index]), int(offsets[index + 1])
        if not 0 <= start < stop <= int(offsets[-1]):
            raise ParallelLabelError("compacted episode offsets are not increasing")
        episode_id = descriptor.get("episode_id")
        if not isinstance(episode_id, str) or CF.SHA256_RE.fullmatch(episode_id) is None:
            raise ParallelLabelError("compacted episode descriptor ID is invalid")
        pool = np.asarray(arrays["pool_slot"])[start:stop]
        if pool.size == 0 or np.any(pool != pool[0]) or int(pool[0]) >= mountains.shape[0]:
            raise ParallelLabelError("compacted episode board slot is invalid")
        tasks.append(
            EpisodeLabelTask(
                index=index,
                episode_id=episode_id,
                arrays={
                    name: np.ascontiguousarray(np.asarray(arrays[name])[start:stop])
                    for name in transition_names
                },
                mountains=np.ascontiguousarray(mountains[int(pool[0])]),
                oracle_worker_spec=bound_oracle_spec,
            )
        )
    return tuple(tasks)


def result_root(results: Sequence[EpisodeLabelResult]) -> str:
    descriptor = [
        {
            "episode_id": result.episode_id,
            "index": result.index,
            "payload_sha256": result.payload_sha256,
            "oracle_id": result.oracle_id,
            "transitions": result.transitions,
        }
        for result in results
    ]
    return CF.sha256_bytes(CF.canonical_json(descriptor))


def benchmark_scaling(
    tasks: Sequence[EpisodeLabelTask],
    worker_counts: Sequence[int],
    *,
    reserved_cpus: int = DEFAULT_RESERVED_CPUS,
) -> dict[str, Any]:
    """Benchmark worker counts and require bit-identical ordered label roots."""

    if not worker_counts or any(type(value) is not int for value in worker_counts):
        raise ParallelLabelError("worker_counts must be a nonempty integer sequence")
    actor_turns = 2 * sum(np.asarray(task.arrays["episode_step"]).size for task in tasks)
    rows: list[dict[str, Any]] = []
    baseline: str | None = None
    for workers in worker_counts:
        started = time.perf_counter()
        results = label_tasks(
            tasks,
            workers=workers,
            reserved_cpus=reserved_cpus,
        )
        elapsed = time.perf_counter() - started
        root = result_root(results)
        if baseline is None:
            baseline = root
        elif root != baseline:
            raise ParallelLabelError("parallel label root differs from baseline")
        rows.append(
            {
                "actor_turns": actor_turns,
                "elapsed_seconds": elapsed,
                "episode_count": len(tasks),
                "label_root_sha256": root,
                "throughput_actor_turns_per_second": actor_turns / elapsed,
                "worker_cpu_seconds": sum(result.elapsed_seconds for result in results),
                "workers": workers,
            }
        )
    return {
        "affinity_logical_cpus": affinity_cpu_count(),
        "format": FORMAT,
        "label_root_sha256": baseline,
        "reserved_cpus": reserved_cpus,
        "results": rows,
        "version": VERSION,
    }


__all__ = [
    "EpisodeLabelResult",
    "EpisodeLabelTask",
    "ParallelLabelError",
    "affinity_cpu_count",
    "benchmark_scaling",
    "configure_cpu_worker_environment",
    "label_task_groups",
    "label_tasks",
    "load_compacted_tasks",
    "result_root",
    "tasks_from_compacted_arrays",
    "validate_worker_topology",
]
