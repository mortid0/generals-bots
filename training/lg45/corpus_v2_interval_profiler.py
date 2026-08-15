"""One-shard diagnostic profiler for honest recoverability intervals.

This module never writes corpus labels.  Its lower endpoint is the existing
public-only proven-positive exact-subset certificate, with every unsupported,
negative, or budget-failed result mapped to the tautological Boolean lower
bound ``False``.  Its upper endpoint searches one exact actual-state singleton
from the authenticated privileged spool.  That witness is mathematically an
actual-consistent subset, but its selection uses hidden truth, so the report is
explicitly diagnostic/nonproduction and cannot establish a total public-
history provider or satisfy binary-v3 admission.
"""

from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import dataclass
import fcntl
import multiprocessing
import os
from pathlib import Path
import platform
import resource
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np

from training.lg45 import corpus_format as CF
from training.lg45 import corpus_v2_bounded_oracle as B
from training.lg45 import corpus_v2_episode_compactor as E
from training.lg45 import corpus_v2_exact_subset_oracle as X
from training.lg45 import corpus_v2_generals_oracle as G
from training.lg45 import corpus_v2_labels as L
from training.lg45 import corpus_v2_oracle_profiler as O
from training.lg45 import corpus_v2_parallel_labels as P


FORMAT = "lg45-recoverability-interval-diagnostic-profile"
VERSION = 1
RUN_FILE = "run.json"
REPORT_FILE = "report.json"
LOCK_FILE = ".interval-profile.lock"
REPORT_DOMAIN = b"generals-bots-lg45-interval-profile-report-v1\0"


class IntervalProfileError(RuntimeError):
    """A source, interval endpoint, or diagnostic report fails closed."""


@dataclass(frozen=True)
class IntervalEpisodeProfile:
    index: int
    episode_id: str
    transitions: int
    elapsed_seconds: float
    max_rss_kib: int
    counts: dict[str, int]
    payload_sha256: str


COUNT_NAMES = (
    "actor_turns",
    "ambiguous_intervals",
    "collapsed_intervals",
    "collapsed_negative",
    "collapsed_positive",
    "endpoint_invalid",
    "invariant_violations",
    "lower_bound_false",
    "lower_bound_true",
    "lower_fully_observed",
    "lower_h_local_candidates",
    "lower_search_budget_invalid",
    "lower_search_rejected_negative",
    "lower_search_transitions",
    "lower_search_unsupported",
    "upper_bound_false",
    "upper_bound_true",
    "upper_search_budget_invalid",
    "upper_search_transitions",
    "upper_valid",
)


def _source_hashes() -> dict[str, str]:
    root = Path(__file__).resolve().parents[2]
    names = (
        "scripts/lg45_profile_recoverability_interval.py",
        "training/lg45/corpus_format.py",
        "training/lg45/corpus_v2_bounded_oracle.py",
        "training/lg45/corpus_v2_exact_subset_oracle.py",
        "training/lg45/corpus_v2_generals_oracle.py",
        "training/lg45/corpus_v2_interval_profiler.py",
        "training/lg45/corpus_v2_oracle_profiler.py",
        "training/lg45/corpus_v2_parallel_labels.py",
        "training/lg45/corpus_v2_recoverability_interval.py",
    )
    return {name: CF.file_sha256(root / name) for name in names}


def _endpoint_contract(spec: Mapping[str, Any]) -> dict[str, Any]:
    policies = spec.get("defender_policy_manifests")
    if (
        not isinstance(policies, list)
        or not policies
        or policies != spec.get("hostile_policy_manifests")
        or any(
            policy.get("action_source") != "current exact public observation only"
            or policy.get("no_hidden_state") is not True
            for policy in policies
        )
    ):
        raise IntervalProfileError(
            "diagnostic prior-history elision requires the pinned memoryless policy family"
        )
    descriptor = {
        "binary_v3_admission_unchanged": True,
        "interval_labels_published": False,
        "lower_bound": (
            "existing public-only exact-subset proven positive; every other "
            "result is the tautological false lower bound, never a binary negative"
        ),
        "lower_bound_total": True,
        "prior_history_elision": (
            "safe only for the bound current-observation-only memoryless policies"
        ),
        "privileged_actual_witness": True,
        "public_history_total_provider": False,
        "selection_uses_privileged_truth": True,
        "upper_bound": (
            "exact bounded-oracle search over one authenticated actual-state "
            "singleton; invalid budget normalizes to true with validity false"
        ),
        "upper_witness_actual_consistency_check": (
            "exact game public observation and all scoreboard scalars equal the "
            "authenticated wire frame before search"
        ),
    }
    return {
        **descriptor,
        "endpoint_contract_sha256": CF.sha256_bytes(CF.canonical_json(descriptor)),
    }


def build_contract(
    source_root: Path | str,
    board_archive_path: Path | str,
    *,
    source_sequence: int,
    workers: int,
    reserved_cpus: int,
    max_inflight: int,
    oracle_config: X.ExactSubsetConfig,
) -> dict[str, Any]:
    source = Path(source_root)
    board_path = Path(board_archive_path)
    source_run, source_manifest, source_progress = O._validate_source_metadata(source)
    entries = source_progress["entries"]
    if type(source_sequence) is not int or not 0 <= source_sequence < len(entries):
        raise IntervalProfileError("source sequence is outside the compaction snapshot")
    topology = P.validate_worker_topology(workers, reserved_cpus=reserved_cpus)
    if type(max_inflight) is not int or max_inflight < workers:
        raise IntervalProfileError("max_inflight must be an integer at least workers")
    board = CF.load_archive(board_path)
    if "state_mountains" not in board:
        raise IntervalProfileError("board archive lacks state_mountains")
    spec = X.worker_spec(oracle_config)
    endpoint = _endpoint_contract(spec)
    source_entry = entries[source_sequence]
    runtime = {
        "numpy": np.__version__,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "python_executable": os.path.realpath(sys.executable),
    }
    descriptor = {
        "board_archive_payload_sha256": CF.array_payload_sha256(board),
        "board_archive_sha256": CF.file_sha256(board_path),
        "endpoint_contract": endpoint,
        "endpoint_contract_sha256": endpoint["endpoint_contract_sha256"],
        "engineering_nonadmissible": True,
        "format": FORMAT,
        "max_inflight": max_inflight,
        "oracle_worker_spec": spec,
        "oracle_worker_spec_sha256": spec["worker_spec_sha256"],
        "runtime": runtime,
        "source_archive": dict(source_entry["archive"]),
        "source_code_sha256": _source_hashes(),
        "source_compaction_content_root_sha256": source_manifest[
            "content_root_sha256"
        ],
        "source_compaction_contract_sha256": source_run["contract_sha256"],
        "source_compaction_manifest_sha256": source_manifest["manifest_sha256"],
        "source_compaction_progress_sha256": CF.file_sha256(
            source / E.PROGRESS_FILE
        ),
        "source_entry_sha256": source_entry["entry_sha256"],
        "source_sequence": source_sequence,
        "topology": {
            **topology,
            "affinity": sorted(os.sched_getaffinity(0)),
        },
        "version": VERSION,
    }
    return {
        **descriptor,
        "contract_sha256": CF.sha256_bytes(CF.canonical_json(descriptor)),
    }


def validate_contract(value: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise IntervalProfileError("interval profile contract is not an object")
    result = dict(value)
    unsigned = {name: item for name, item in result.items() if name != "contract_sha256"}
    if result.get("contract_sha256") != CF.sha256_bytes(CF.canonical_json(unsigned)):
        raise IntervalProfileError("interval profile contract digest mismatch")
    spec = result.get("oracle_worker_spec")
    if (
        result.get("format") != FORMAT
        or result.get("version") != VERSION
        or result.get("engineering_nonadmissible") is not True
        or result.get("source_code_sha256") != _source_hashes()
        or not isinstance(spec, Mapping)
        or result.get("oracle_worker_spec_sha256") != spec.get("worker_spec_sha256")
        or result.get("endpoint_contract") != _endpoint_contract(spec)
        or result.get("endpoint_contract_sha256")
        != result.get("endpoint_contract", {}).get("endpoint_contract_sha256")
    ):
        raise IntervalProfileError("interval profile contract identity/source changed")
    return result


def _truth_state(task: P.EpisodeLabelTask, tick: int):
    arrays = task.arrays
    return G.continuation_state(
        armies=np.asarray(arrays["state_armies"])[tick],
        ownership=np.asarray(arrays["state_ownership"])[tick].astype(bool),
        castles=np.asarray(arrays["state_castles"])[tick].astype(bool),
        mountains=np.asarray(task.mountains, dtype=bool),
        general_positions=np.asarray(arrays["state_general_positions"])[tick],
        grid_dims=np.asarray(arrays["state_grid_dims"])[tick],
        time=int(np.asarray(arrays["state_time"])[tick]),
        winner=int(np.asarray(arrays["state_winner"])[tick]),
        pool_idx=int(np.asarray(arrays["pool_slot"])[tick]),
    )


def _assert_actual_witness_consistent(
    game: G.ExactCompetitionContinuationGame,
    task: P.EpisodeLabelTask,
    tick: int,
    seat: int,
    state: Any,
) -> None:
    arrays = task.arrays
    observation = game.public_observation(state, seat)
    dimensions = np.asarray(arrays["state_grid_dims"])[tick]
    height, width = (int(value) for value in dimensions)
    shape = np.asarray(arrays["state_armies"])[tick].shape
    expected_type = np.full(shape, L.TYPE_PLAIN, dtype=np.uint8)
    expected_type[np.asarray(observation[7], dtype=bool)] = L.TYPE_FOG
    expected_type[np.asarray(observation[8], dtype=bool)] = L.TYPE_STRUCTURE_IN_FOG
    expected_type[np.asarray(observation[3], dtype=bool)] = L.TYPE_MOUNTAIN
    expected_type[np.asarray(observation[2], dtype=bool)] = L.TYPE_CASTLE
    expected_type[np.asarray(observation[1], dtype=bool)] = L.TYPE_GENERAL
    expected_owner = np.full(shape, L.OWNER_NEUTRAL, dtype=np.uint8)
    expected_owner[np.asarray(observation[5], dtype=bool)] = L.OWNER_ME
    expected_owner[np.asarray(observation[6], dtype=bool)] = L.OWNER_OPP
    active = np.s_[:height, :width]
    if (
        not np.array_equal(
            np.asarray(arrays["wire_type"])[tick, seat][active],
            expected_type[active],
        )
        or not np.array_equal(
            np.asarray(arrays["wire_owner"])[tick, seat][active],
            expected_owner[active],
        )
        or not np.array_equal(
            np.asarray(arrays["wire_army"])[tick, seat][active],
            np.asarray(observation[0])[active],
        )
    ):
        raise IntervalProfileError(
            "privileged actual witness differs from its authenticated public grid"
        )
    scalar = {
        "wire_turn": observation[13],
        "wire_my_land": observation[9],
        "wire_my_army": observation[10],
        "wire_opp_land": observation[11],
        "wire_opp_army": observation[12],
    }
    for name, expected in scalar.items():
        expected_array = np.asarray(expected).reshape(-1)
        if (
            expected_array.size != 1
            or int(np.asarray(arrays[name])[tick, seat])
            != int(expected_array[0])
        ):
            raise IntervalProfileError(
                f"privileged actual witness differs from public scalar {name}"
            )


def _profile_episode(task: P.EpisodeLabelTask) -> IntervalEpisodeProfile:
    started = time.perf_counter()
    if not isinstance(task, P.EpisodeLabelTask) or not isinstance(
        task.oracle_worker_spec, dict
    ):
        raise IntervalProfileError("interval worker task/spec identity is invalid")
    missing = (P._TASK_REQUIRED | {"pool_slot", "state_winner"}) - set(task.arrays)
    if missing:
        raise IntervalProfileError(f"interval worker task is missing {sorted(missing)}")
    steps = np.asarray(task.arrays["episode_step"])
    count = int(steps.size)
    if (
        steps.ndim != 1
        or count <= 0
        or not np.array_equal(steps.astype(np.int64), np.arange(count))
    ):
        raise IntervalProfileError("interval worker requires one complete episode")
    boundary = np.asarray(task.arrays["terminated"], dtype=bool) | np.asarray(
        task.arrays["truncated"], dtype=bool
    )
    if np.any(boundary[:-1]) or not bool(boundary[-1]):
        raise IntervalProfileError("interval worker episode boundary is invalid")
    expanded = {
        name: np.ascontiguousarray(np.asarray(value)[:, None, ...])
        for name, value in task.arrays.items()
    }
    oracle = X.oracle_from_worker_spec(task.oracle_worker_spec, task.mountains)
    lower_certificates = oracle.certify_episode(expanded)
    lower = np.asarray(lower_certificates.recoverable, dtype=bool)[:, 0]
    lower_search_valid = np.asarray(lower_certificates.valid, dtype=bool)[:, 0]
    if lower.shape != (count, 2) or np.any(lower & ~lower_search_valid):
        raise IntervalProfileError("public lower certificate output is inconsistent")
    lower_stats = oracle.certification_statistics()
    modes = np.asarray(oracle.information_sets._qualification_modes(expanded))[:, 0]
    upper = np.ones((count, 2), dtype=bool)
    upper_valid = np.zeros((count, 2), dtype=bool)
    upper_transitions = 0
    game = oracle.game
    for tick in range(count):
        state = _truth_state(task, tick)
        for seat in range(2):
            _assert_actual_witness_consistent(game, task, tick, seat, state)
            information = B.PublicInformationSet(
                (
                    B.HiddenScenario(
                        state=state,
                        prior_public_histories=((), ()),
                    ),
                ),
                certificate_mode="privileged-actual-singleton-witness-diagnostic",
            )
            result = oracle.search_information_set(information, defender_seat=seat)
            upper_transitions += int(result.transitions)
            if result.valid:
                upper[tick, seat] = bool(result.recoverable)
                upper_valid[tick, seat] = True
    violations = lower & upper_valid & ~upper
    if np.any(violations):
        raise IntervalProfileError(
            "public lower bound exceeds actual-singleton upper bound"
        )
    collapsed_positive = lower & upper_valid & upper
    collapsed_negative = ~lower & upper_valid & ~upper
    ambiguous = ~lower & upper_valid & upper
    endpoint_invalid = ~upper_valid
    actor_turns = 2 * count
    counts = {
        "actor_turns": actor_turns,
        "ambiguous_intervals": int(np.count_nonzero(ambiguous)),
        "collapsed_intervals": int(
            np.count_nonzero(collapsed_positive | collapsed_negative)
        ),
        "collapsed_negative": int(np.count_nonzero(collapsed_negative)),
        "collapsed_positive": int(np.count_nonzero(collapsed_positive)),
        "endpoint_invalid": int(np.count_nonzero(endpoint_invalid)),
        "invariant_violations": int(np.count_nonzero(violations)),
        "lower_bound_false": int(np.count_nonzero(~lower)),
        "lower_bound_true": int(np.count_nonzero(lower)),
        "lower_fully_observed": int(np.count_nonzero(modes == 1)),
        "lower_h_local_candidates": int(np.count_nonzero(modes == 2)),
        "lower_search_budget_invalid": int(
            lower_stats["budget_invalid_certificates"]
        ),
        "lower_search_rejected_negative": int(
            lower_stats["rejected_negative_certificates"]
        ),
        "lower_search_transitions": int(lower_stats["search_transitions"]),
        "lower_search_unsupported": int(lower_stats["unsupported_certificates"]),
        "upper_bound_false": int(np.count_nonzero(~upper)),
        "upper_bound_true": int(np.count_nonzero(upper)),
        "upper_search_budget_invalid": int(np.count_nonzero(~upper_valid)),
        "upper_search_transitions": upper_transitions,
        "upper_valid": int(np.count_nonzero(upper_valid)),
    }
    if (
        set(counts) != set(COUNT_NAMES)
        or counts["lower_bound_true"] + counts["lower_bound_false"] != actor_turns
        or counts["upper_bound_true"] + counts["upper_bound_false"] != actor_turns
        or counts["collapsed_intervals"]
        + counts["ambiguous_intervals"]
        + counts["endpoint_invalid"]
        != actor_turns
        or counts["upper_valid"] + counts["endpoint_invalid"] != actor_turns
    ):
        raise IntervalProfileError("interval endpoint counters do not reconcile")
    payload = CF.array_payload_sha256(
        {
            "lower": lower,
            "lower_search_valid": lower_search_valid,
            "qualification_mode": modes.astype(np.uint8),
            "upper": upper,
            "upper_valid": upper_valid,
        }
    )
    return IntervalEpisodeProfile(
        index=task.index,
        episode_id=task.episode_id,
        transitions=count,
        elapsed_seconds=time.perf_counter() - started,
        max_rss_kib=int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
        counts=counts,
        payload_sha256=payload,
    )


def _worker_initializer() -> None:
    P.configure_cpu_worker_environment()


def _rss_current_kib(pid: int) -> int | None:
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1])
    except (OSError, ValueError, IndexError):
        return None
    return None


def _profile_tasks(
    tasks: Sequence[P.EpisodeLabelTask],
    *,
    workers: int,
    max_inflight: int,
) -> tuple[tuple[IntervalEpisodeProfile, ...], dict[str, int]]:
    if not tasks or [task.index for task in tasks] != list(range(len(tasks))):
        raise IntervalProfileError("interval tasks are empty or unordered")
    if workers == 1:
        results = tuple(_profile_episode(task) for task in tasks)
        return results, {
            "peak_aggregate_child_rss_kib": 0,
            "peak_child_rss_kib": 0,
            "peak_parent_rss_kib": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
            "rss_sample_count": 0,
        }
    P.configure_cpu_worker_environment()
    context = multiprocessing.get_context("spawn")
    ordered: list[IntervalEpisodeProfile | None] = [None] * len(tasks)
    pending: dict[Any, int] = {}
    cursor = 0
    peaks = {
        "peak_aggregate_child_rss_kib": 0,
        "peak_child_rss_kib": 0,
        "peak_parent_rss_kib": 0,
        "rss_sample_count": 0,
    }
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=context,
        initializer=_worker_initializer,
    ) as executor:
        while pending or cursor < len(tasks):
            while cursor < len(tasks) and len(pending) < max_inflight:
                pending[executor.submit(_profile_episode, tasks[cursor])] = cursor
                cursor += 1
            completed, _ = wait(
                tuple(pending), timeout=0.05, return_when=FIRST_COMPLETED
            )
            pids = [process.pid for process in executor._processes.values()]
            rss = [value for pid in pids if (value := _rss_current_kib(pid)) is not None]
            parent = _rss_current_kib(os.getpid()) or 0
            peaks["peak_aggregate_child_rss_kib"] = max(
                peaks["peak_aggregate_child_rss_kib"], sum(rss)
            )
            peaks["peak_child_rss_kib"] = max(
                peaks["peak_child_rss_kib"], max(rss, default=0)
            )
            peaks["peak_parent_rss_kib"] = max(peaks["peak_parent_rss_kib"], parent)
            peaks["rss_sample_count"] += 1
            for future in completed:
                index = pending.pop(future)
                result = future.result()
                if result.index != index or result.episode_id != tasks[index].episode_id:
                    raise IntervalProfileError("interval worker returned wrong identity")
                ordered[index] = result
    if any(result is None for result in ordered):
        raise IntervalProfileError("interval pool left an episode incomplete")
    return tuple(result for result in ordered if result is not None), peaks


def _result_root(results: Sequence[IntervalEpisodeProfile]) -> str:
    return CF.sha256_bytes(
        CF.canonical_json(
            [
                {
                    "counts": result.counts,
                    "episode_id": result.episode_id,
                    "index": result.index,
                    "payload_sha256": result.payload_sha256,
                    "transitions": result.transitions,
                }
                for result in results
            ]
        )
    )


def _aggregate(results: Sequence[IntervalEpisodeProfile]) -> dict[str, int]:
    aggregate = {
        name: sum(result.counts[name] for result in results)
        for name in COUNT_NAMES
    }
    actor_turns = aggregate["actor_turns"]
    if (
        actor_turns != 2 * sum(result.transitions for result in results)
        or aggregate["invariant_violations"] != 0
        or aggregate["lower_bound_true"] + aggregate["lower_bound_false"]
        != actor_turns
        or aggregate["upper_bound_true"] + aggregate["upper_bound_false"]
        != actor_turns
        or aggregate["collapsed_intervals"]
        + aggregate["ambiguous_intervals"]
        + aggregate["endpoint_invalid"]
        != actor_turns
    ):
        raise IntervalProfileError("aggregate interval counters do not reconcile")
    return aggregate


def _bind_report(descriptor: Mapping[str, Any]) -> dict[str, Any]:
    return {
        **dict(descriptor),
        "report_sha256": CF.sha256_bytes(
            REPORT_DOMAIN + CF.canonical_json(dict(descriptor))
        ),
    }


def validate_report(
    value: Mapping[str, Any], *, contract: Mapping[str, Any]
) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise IntervalProfileError("interval report is not an object")
    result = dict(value)
    unsigned = {name: item for name, item in result.items() if name != "report_sha256"}
    if result.get("report_sha256") != CF.sha256_bytes(
        REPORT_DOMAIN + CF.canonical_json(unsigned)
    ):
        raise IntervalProfileError("interval report digest mismatch")
    counts = result.get("counts")
    if (
        result.get("format") != FORMAT
        or result.get("version") != VERSION
        or result.get("complete") is not True
        or result.get("engineering_nonadmissible") is not True
        or result.get("corpus_labels_written") is not False
        or result.get("binary_v3_admission_unchanged") is not True
        or result.get("public_history_total_provider") is not False
        or result.get("contract_sha256") != contract.get("contract_sha256")
        or not isinstance(counts, dict)
        or set(counts) != set(COUNT_NAMES)
        or any(type(counts[name]) is not int or counts[name] < 0 for name in counts)
    ):
        raise IntervalProfileError("interval report identity/counters are invalid")
    total = counts["actor_turns"]
    if (
        total <= 0
        or counts["invariant_violations"] != 0
        or counts["lower_bound_true"] + counts["lower_bound_false"] != total
        or counts["upper_bound_true"] + counts["upper_bound_false"] != total
        or counts["upper_valid"] + counts["endpoint_invalid"] != total
        or counts["collapsed_positive"] + counts["collapsed_negative"]
        != counts["collapsed_intervals"]
        or counts["collapsed_intervals"]
        + counts["ambiguous_intervals"]
        + counts["endpoint_invalid"]
        != total
    ):
        raise IntervalProfileError("interval report endpoint partition is invalid")
    rates = result.get("rates")
    expected_rates = {
        "ambiguity_fraction": counts["ambiguous_intervals"] / total,
        "collapse_fraction": counts["collapsed_intervals"] / total,
        "collapsed_negative_fraction": counts["collapsed_negative"] / total,
        "collapsed_positive_fraction": counts["collapsed_positive"] / total,
        "endpoint_invalid_fraction": counts["endpoint_invalid"] / total,
        "lower_true_fraction": counts["lower_bound_true"] / total,
        "upper_false_fraction": counts["upper_bound_false"] / total,
        "upper_true_fraction": counts["upper_bound_true"] / total,
    }
    if rates != expected_rates:
        raise IntervalProfileError("interval report rates differ from exact counts")
    return result


def _report_value(
    contract: Mapping[str, Any],
    results: Sequence[IntervalEpisodeProfile],
    *,
    elapsed_seconds: float,
    rss: Mapping[str, int],
    runtime_start: Mapping[str, Any],
    runtime_stop: Mapping[str, Any],
) -> dict[str, Any]:
    counts = _aggregate(results)
    actor_turns = counts["actor_turns"]
    exact_transitions = (
        counts["lower_search_transitions"] + counts["upper_search_transitions"]
    )
    worker_cpu = sum(result.elapsed_seconds for result in results)
    descriptor = {
        "binary_v3_admission_unchanged": True,
        "complete": True,
        "contract_sha256": contract["contract_sha256"],
        "corpus_labels_written": False,
        "counts": counts,
        "engineering_nonadmissible": True,
        "episode_count": len(results),
        "format": FORMAT,
        "interval_result_root_sha256": _result_root(results),
        "public_history_total_provider": False,
        "rates": {
            "ambiguity_fraction": counts["ambiguous_intervals"] / actor_turns,
            "collapse_fraction": counts["collapsed_intervals"] / actor_turns,
            "collapsed_negative_fraction": counts["collapsed_negative"] / actor_turns,
            "collapsed_positive_fraction": counts["collapsed_positive"] / actor_turns,
            "endpoint_invalid_fraction": counts["endpoint_invalid"] / actor_turns,
            "lower_true_fraction": counts["lower_bound_true"] / actor_turns,
            "upper_false_fraction": counts["upper_bound_false"] / actor_turns,
            "upper_true_fraction": counts["upper_bound_true"] / actor_turns,
        },
        "runtime": {
            "actor_turns_per_second": actor_turns / elapsed_seconds,
            "elapsed_seconds": elapsed_seconds,
            "exact_search_transitions": exact_transitions,
            "exact_search_transitions_per_second": exact_transitions
            / elapsed_seconds,
            "max_worker_reported_rss_kib": max(
                result.max_rss_kib for result in results
            ),
            **dict(rss),
            "snapshot_start": dict(runtime_start),
            "snapshot_stop": dict(runtime_stop),
            "worker_cpu_seconds": worker_cpu,
            "worker_cpu_utilization": worker_cpu / elapsed_seconds,
        },
        "source_archive": dict(contract["source_archive"]),
        "source_entry_sha256": contract["source_entry_sha256"],
        "source_sequence": contract["source_sequence"],
        "transition_count": actor_turns // 2,
        "version": VERSION,
    }
    return _bind_report(descriptor)


def profile_interval_shard(
    source_root: Path | str,
    board_archive_path: Path | str,
    destination: Path | str,
    *,
    source_sequence: int,
    workers: int,
    reserved_cpus: int,
    max_inflight: int,
    oracle_config: X.ExactSubsetConfig = X.ExactSubsetConfig(),
    resume: bool,
) -> dict[str, Any]:
    source = Path(source_root)
    board_path = Path(board_archive_path)
    destination = Path(destination)
    contract = build_contract(
        source,
        board_path,
        source_sequence=source_sequence,
        workers=workers,
        reserved_cpus=reserved_cpus,
        max_inflight=max_inflight,
        oracle_config=oracle_config,
    )
    _, _, source_progress = O._validate_source_metadata(source)
    source_entry = source_progress["entries"][source_sequence]
    if (
        source_entry["entry_sha256"] != contract["source_entry_sha256"]
        or source_entry["archive"] != contract["source_archive"]
    ):
        raise IntervalProfileError("source changed after interval contract binding")
    if resume:
        if not destination.is_dir() or destination.is_symlink():
            raise IntervalProfileError("interval resume root is missing or unsafe")
    else:
        if destination.exists() or destination.is_symlink():
            raise IntervalProfileError("fresh interval profile root already exists")
        destination.mkdir(parents=True)
    lock = open(destination / LOCK_FILE, "a+b")
    try:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        run_path = destination / RUN_FILE
        report_path = destination / REPORT_FILE
        if resume:
            if validate_contract(CF.load_json(run_path)) != contract:
                raise IntervalProfileError("interval resume contract mismatch")
            if report_path.is_file() and not report_path.is_symlink():
                return validate_report(CF.load_json(report_path), contract=contract)
            if report_path.exists() or report_path.is_symlink():
                raise IntervalProfileError("interval report inventory is unsafe")
        else:
            CF.write_json_atomic(run_path, contract, replace=False)
        archive = source_entry["archive"]
        shard_path = source / E.SHARD_DIRECTORY / E.shard_name(source_sequence)
        arrays = CF.load_archive(shard_path, expected_sha256=archive["sha256"])
        if CF.array_payload_sha256(arrays) != archive["payload_sha256"]:
            raise IntervalProfileError("interval source archive payload mismatch")
        board = CF.load_archive(board_path)
        tasks = P.tasks_from_compacted_arrays(
            arrays,
            board,
            oracle_worker_spec=contract["oracle_worker_spec"],
        )
        runtime_start = O._runtime_snapshot()
        started = time.perf_counter()
        results, rss = _profile_tasks(
            tasks, workers=workers, max_inflight=max_inflight
        )
        elapsed = time.perf_counter() - started
        runtime_stop = O._runtime_snapshot()
        report = _report_value(
            contract,
            results,
            elapsed_seconds=elapsed,
            rss=rss,
            runtime_start=runtime_start,
            runtime_stop=runtime_stop,
        )
        validate_report(report, contract=contract)
        CF.write_json_atomic(report_path, report, replace=False)
        return report
    finally:
        fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
        lock.close()


__all__ = [
    "COUNT_NAMES",
    "FORMAT",
    "IntervalEpisodeProfile",
    "IntervalProfileError",
    "VERSION",
    "build_contract",
    "profile_interval_shard",
    "validate_contract",
    "validate_report",
]
