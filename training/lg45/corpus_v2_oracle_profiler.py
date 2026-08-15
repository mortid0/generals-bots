"""Resumable discard-output profiling for the truthful exact-subset oracle.

This is an engineering profiler, not a corpus publisher.  It runs the exact
production label worker path over authenticated episode-major shards, counts
only emitted oracle certificates, discards label arrays after aggregation, and
commits one strict-order hash-chained progress entry per source shard.
Unsupported positions remain invalid and no admission claim is possible.
"""

from __future__ import annotations

from collections import deque
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import AbstractContextManager
from dataclasses import dataclass
import fcntl
import multiprocessing
import os
from pathlib import Path
import resource
import time
from typing import Any, Mapping, Sequence

import numpy as np

from training.lg45 import corpus_format as CF
from training.lg45 import corpus_v2_episode_compactor as E
from training.lg45 import corpus_v2_exact_subset_oracle as X
from training.lg45 import corpus_v2_parallel_labels as P


FORMAT = "lg45-exact-subset-oracle-profile"
VERSION = 1
RUN_FILE = "run.json"
PROGRESS_FILE = "progress.json"
MANIFEST_FILE = "manifest.json"
LOCK_FILE = ".oracle-profile.lock"
ENTRY_DOMAIN = b"generals-bots-lg45-oracle-profile-entry-v1\0"
CONTENT_DOMAIN = b"generals-bots-lg45-oracle-profile-content-v1\0"

STATISTIC_NAMES = (
    "attempted_certificates",
    "budget_invalid_certificates",
    "recoverable_certificates",
    "rejected_negative_certificates",
    "searched_certificates",
    "search_transitions",
    "unsupported_certificates",
    "valid_certificates",
)


class OracleProfileError(RuntimeError):
    """Source, worker output, or resumable profile state is inconsistent."""


@dataclass(frozen=True)
class OracleEpisodeProfile:
    """Discard-output oracle result with authenticated coverage/cost counters."""

    index: int
    episode_id: str
    transitions: int
    elapsed_seconds: float
    oracle_id: str
    certificate_payload_sha256: str
    qualification_counts: dict[str, int]
    certification_statistics: dict[str, int]


def _source_hashes() -> dict[str, str]:
    root = Path(__file__).resolve().parents[2]
    names = (
        "scripts/lg45_profile_exact_subset.py",
        "training/lg45/corpus_format.py",
        "training/lg45/corpus_v2_bounded_oracle.py",
        "training/lg45/corpus_v2_exact_subset_oracle.py",
        "training/lg45/corpus_v2_generals_oracle.py",
        "training/lg45/corpus_v2_oracle_profiler.py",
        "training/lg45/corpus_v2_parallel_labels.py",
    )
    return {name: CF.file_sha256(root / name) for name in names}


def _descriptor_digest(value: Mapping[str, Any], name: str) -> None:
    if not isinstance(value, Mapping):
        raise OracleProfileError(f"{name} is not an object")
    digest_name = "contract_sha256" if name == "source run" else "manifest_sha256"
    unsigned = {key: item for key, item in value.items() if key != digest_name}
    if value.get(digest_name) != CF.sha256_bytes(CF.canonical_json(unsigned)):
        raise OracleProfileError(f"{name} digest mismatch")


def _validate_source_metadata(
    source: Path,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Authenticate the immutable compaction metadata and its full hash chain."""

    if not source.is_dir() or source.is_symlink():
        raise OracleProfileError("source compaction root is missing or unsafe")
    run = CF.load_json(source / E.RUN_FILE)
    manifest = CF.load_json(source / E.MANIFEST_FILE)
    progress = CF.load_json(source / E.PROGRESS_FILE)
    _descriptor_digest(run, "source run")
    _descriptor_digest(manifest, "source manifest")
    version = run.get("version")
    entries = progress.get("entries")
    if (
        run.get("format") != E.FORMAT
        or version not in (1, E.VERSION)
        or manifest.get("format") != E.FORMAT
        or manifest.get("version") != version
        or manifest.get("complete") is not True
        or manifest.get("contract_sha256") != run.get("contract_sha256")
        or progress.get("format") != E.FORMAT
        or progress.get("version") != version
        or progress.get("complete") is not True
        or progress.get("contract_sha256") != run.get("contract_sha256")
        or progress.get("content_root_sha256") != manifest.get("content_root_sha256")
        or not isinstance(entries, list)
        or len(entries) != manifest.get("shard_count")
    ):
        raise OracleProfileError("source compaction is incomplete or inconsistent")
    entry_domain = f"generals-bots-lg45-episode-major-entry-v{version}\0".encode()
    content_domain = f"generals-bots-lg45-episode-major-content-v{version}\0".encode()
    prior: str | None = None
    content = CF.sha256_bytes(content_domain + run["contract_sha256"].encode("ascii"))
    actor_turns = transitions = episodes = 0
    for sequence, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise OracleProfileError("source progress entry is not an object")
        descriptor = {name: value for name, value in entry.items() if name != "entry_sha256"}
        if (
            entry.get("sequence") != sequence
            or entry.get("previous_entry_sha256") != prior
            or entry.get("contract_sha256") != run["contract_sha256"]
            or entry.get("entry_sha256")
            != CF.sha256_bytes(entry_domain + CF.canonical_json(descriptor))
        ):
            raise OracleProfileError("source compaction progress chain is broken")
        archive = entry.get("archive")
        if (
            not isinstance(archive, dict)
            or archive.get("path") != E.shard_name(sequence)
            or CF.SHA256_RE.fullmatch(str(archive.get("sha256", ""))) is None
            or CF.SHA256_RE.fullmatch(str(archive.get("payload_sha256", ""))) is None
        ):
            raise OracleProfileError("source compaction archive attestation is invalid")
        prior = entry["entry_sha256"]
        content = CF.sha256_bytes(
            content_domain + content.encode("ascii") + prior.encode("ascii")
        )
        actor_turns += int(entry["actor_turns"])
        transitions += int(entry["transitions"])
        episodes += int(entry["episode_count"])
    if (
        content != manifest["content_root_sha256"]
        or actor_turns != manifest["actor_turns"]
        or transitions != manifest["transitions"]
        or episodes != manifest["episode_count"]
    ):
        raise OracleProfileError("source compaction totals/content root mismatch")
    return run, manifest, progress


def _fanout_contract(spec: Mapping[str, Any]) -> dict[str, Any]:
    defender = spec.get("defender_policy_manifests")
    hostile = spec.get("hostile_policy_manifests")
    config = spec.get("config")
    provider = spec.get("provider_manifest")
    if (
        not isinstance(defender, list)
        or not isinstance(hostile, list)
        or not isinstance(config, Mapping)
        or not isinstance(provider, Mapping)
        or not defender
        or not hostile
    ):
        raise OracleProfileError("oracle worker spec lacks exact fanout metadata")
    descriptor = {
        "defender_policy_count": len(defender),
        "horizon": config["horizon"],
        "hostile_policy_count": len(hostile),
        "max_policy_pairs_per_singleton": len(defender) * len(hostile),
        "max_scenarios_per_supported_information_set": 1,
        "max_transitions_per_certificate": config[
            "max_transitions_per_certificate"
        ],
        "provider_manifest_sha256": provider["manifest_sha256"],
        "search_order": "defender-then-hostile-then-singleton; exact early exit",
    }
    return {
        **descriptor,
        "fanout_contract_sha256": CF.sha256_bytes(CF.canonical_json(descriptor)),
    }


def _rejection_contract() -> dict[str, Any]:
    descriptor = {
        "budget_exclusive": (
            "searched invalid certificates minus positive-only rejected negatives"
        ),
        "fail_closed": True,
        "reasons": [
            "unsupported_information_set",
            "positive_only_negative_rejected",
            "transition_budget_exhausted",
        ],
        "statistics_source": (
            "PublicInformationBoundedOracle.certification_statistics"
        ),
    }
    return {
        **descriptor,
        "rejection_contract_sha256": CF.sha256_bytes(CF.canonical_json(descriptor)),
    }


def build_contract(
    source_root: Path | str,
    board_archive_path: Path | str,
    *,
    start_sequence: int,
    stop_sequence: int | None,
    workers: int,
    reserved_cpus: int,
    max_inflight: int,
    oracle_config: X.ExactSubsetConfig,
) -> dict[str, Any]:
    source = Path(source_root)
    board_path = Path(board_archive_path)
    run, manifest, progress = _validate_source_metadata(source)
    entries = progress.get("entries")
    count = len(entries)
    if stop_sequence is None:
        stop_sequence = count
    if (
        type(start_sequence) is not int
        or type(stop_sequence) is not int
        or not 0 <= start_sequence < stop_sequence <= count
    ):
        raise OracleProfileError("profile source sequence interval is invalid")
    topology = P.validate_worker_topology(
        workers, reserved_cpus=reserved_cpus
    )
    if type(max_inflight) is not int or max_inflight < workers:
        raise OracleProfileError("max_inflight must be an integer at least workers")
    board = CF.load_archive(board_path)
    if "state_mountains" not in board:
        raise OracleProfileError("board archive lacks state_mountains")
    spec = X.worker_spec(oracle_config)
    fanout = _fanout_contract(spec)
    rejection = _rejection_contract()
    sources = _source_hashes()
    descriptor = {
        "board_archive_payload_sha256": CF.array_payload_sha256(board),
        "board_archive_sha256": CF.file_sha256(board_path),
        "counterfactual_oracle_id": spec["oracle_id"],
        "engineering_nonadmissible": True,
        "fanout_contract": fanout,
        "fanout_contract_sha256": fanout["fanout_contract_sha256"],
        "format": FORMAT,
        "max_inflight": max_inflight,
        "oracle_worker_spec": spec,
        "oracle_worker_spec_sha256": spec["worker_spec_sha256"],
        "provider_manifest_sha256": spec["provider_manifest"]["manifest_sha256"],
        "rejection_contract": rejection,
        "rejection_contract_sha256": rejection["rejection_contract_sha256"],
        "source_code_sha256": sources,
        "source_compaction_content_root_sha256": manifest["content_root_sha256"],
        "source_compaction_contract_sha256": run["contract_sha256"],
        "source_compaction_manifest_sha256": manifest["manifest_sha256"],
        "source_compaction_progress_sha256": CF.file_sha256(
            source / E.PROGRESS_FILE
        ),
        "source_interval_entry_root_sha256": CF.sha256_bytes(
            CF.canonical_json(entries[start_sequence:stop_sequence])
        ),
        "source_sequence_start": start_sequence,
        "source_sequence_stop": stop_sequence,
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
        raise OracleProfileError("profile contract is not an object")
    result = dict(value)
    unsigned = {key: item for key, item in result.items() if key != "contract_sha256"}
    if result.get("contract_sha256") != CF.sha256_bytes(CF.canonical_json(unsigned)):
        raise OracleProfileError("profile contract digest mismatch")
    spec = result.get("oracle_worker_spec")
    if (
        result.get("format") != FORMAT
        or result.get("version") != VERSION
        or result.get("engineering_nonadmissible") is not True
        or result.get("source_code_sha256") != _source_hashes()
        or not isinstance(spec, Mapping)
        or result.get("oracle_worker_spec_sha256")
        != spec.get("worker_spec_sha256")
        or result.get("provider_manifest_sha256")
        != spec.get("provider_manifest", {}).get("manifest_sha256")
        or result.get("fanout_contract") != _fanout_contract(spec)
        or result.get("fanout_contract_sha256")
        != result.get("fanout_contract", {}).get("fanout_contract_sha256")
        or result.get("rejection_contract") != _rejection_contract()
        or result.get("rejection_contract_sha256")
        != result.get("rejection_contract", {}).get("rejection_contract_sha256")
    ):
        raise OracleProfileError("profile contract identity/source changed")
    start, stop = result.get("source_sequence_start"), result.get("source_sequence_stop")
    if type(start) is not int or type(stop) is not int or not 0 <= start < stop:
        raise OracleProfileError("profile contract source interval is invalid")
    return result


def _profile_episode(task: P.EpisodeLabelTask) -> OracleEpisodeProfile:
    """Run exactly one manifest-bound oracle pass and retain only statistics."""

    started = time.perf_counter()
    if not isinstance(task, P.EpisodeLabelTask):
        raise OracleProfileError("profile worker task has the wrong type")
    if type(task.index) is not int or task.index < 0:
        raise OracleProfileError("profile task index must be nonnegative")
    if (
        not isinstance(task.episode_id, str)
        or CF.SHA256_RE.fullmatch(task.episode_id) is None
        or not isinstance(task.oracle_worker_spec, dict)
    ):
        raise OracleProfileError("profile task identity/oracle binding is invalid")
    missing = P._TASK_REQUIRED - set(task.arrays)
    if missing:
        raise OracleProfileError(f"profile task is missing {sorted(missing)}")
    steps = np.asarray(task.arrays["episode_step"])
    if steps.ndim != 1 or steps.size <= 0:
        raise OracleProfileError("profile task must contain a nonempty flat episode")
    count = int(steps.size)
    if any(np.asarray(value).shape[0] != count for value in task.arrays.values()):
        raise OracleProfileError("profile task transition lengths disagree")
    if not np.array_equal(steps.astype(np.int64), np.arange(count, dtype=np.int64)):
        raise OracleProfileError("profile task does not start at episode step zero")
    boundary = np.asarray(task.arrays["terminated"], dtype=bool) | np.asarray(
        task.arrays["truncated"], dtype=bool
    )
    if np.any(boundary[:-1]) or not bool(boundary[-1]):
        raise OracleProfileError("profile task does not end at exactly one boundary")
    expanded = {
        name: np.ascontiguousarray(np.asarray(value)[:, None, ...])
        for name, value in task.arrays.items()
    }
    oracle = X.oracle_from_worker_spec(task.oracle_worker_spec, task.mountains)
    certificates = oracle.certify_episode(expanded)
    recoverable = np.asarray(certificates.recoverable, dtype=bool)
    valid = np.asarray(certificates.valid, dtype=bool)
    expected_shape = (count, 1, 2)
    if recoverable.shape != expected_shape or valid.shape != expected_shape:
        raise OracleProfileError("profile oracle certificate shape mismatch")
    if np.any(recoverable & ~valid):
        raise OracleProfileError("profile oracle asserted an invalid positive")
    provider = oracle.information_sets
    modes = np.asarray(provider._qualification_modes(expanded), dtype=np.uint8)
    if modes.shape != expected_shape or np.any(modes > 2):
        raise OracleProfileError("profile provider qualification mode mismatch")
    qualification = {
        "fully_observed_certificates": int(np.count_nonzero(modes == 1)),
        "h_local_positive_candidate_certificates": int(np.count_nonzero(modes == 2)),
        "unsupported_certificates": int(np.count_nonzero(modes == 0)),
    }
    raw_statistics = oracle.certification_statistics()
    if set(raw_statistics) != set(STATISTIC_NAMES) or any(
        type(raw_statistics[name]) is not int or raw_statistics[name] < 0
        for name in STATISTIC_NAMES
    ):
        raise OracleProfileError("profile oracle statistics ABI mismatch")
    statistics = {name: int(raw_statistics[name]) for name in STATISTIC_NAMES}
    attempted = 2 * count
    budget_exclusive = (
        statistics["budget_invalid_certificates"]
        - statistics["rejected_negative_certificates"]
    )
    if (
        budget_exclusive < 0
        or statistics["attempted_certificates"] != attempted
        or statistics["unsupported_certificates"]
        != qualification["unsupported_certificates"]
        or statistics["searched_certificates"]
        != qualification["fully_observed_certificates"]
        + qualification["h_local_positive_candidate_certificates"]
        or statistics["valid_certificates"] != int(np.count_nonzero(valid))
        or statistics["recoverable_certificates"]
        != int(np.count_nonzero(recoverable))
        or attempted
        != statistics["unsupported_certificates"]
        + statistics["valid_certificates"]
        + statistics["budget_invalid_certificates"]
    ):
        raise OracleProfileError("profile provider/rejection counters do not reconcile")
    statistics["transition_budget_exhausted_certificates"] = budget_exclusive
    return OracleEpisodeProfile(
        index=task.index,
        episode_id=task.episode_id,
        transitions=count,
        elapsed_seconds=time.perf_counter() - started,
        oracle_id=oracle.oracle_id,
        certificate_payload_sha256=CF.array_payload_sha256(
            {"recoverable": recoverable, "valid": valid}
        ),
        qualification_counts=qualification,
        certification_statistics=statistics,
    )


def _profile_worker_initializer() -> None:
    P.configure_cpu_worker_environment()


@dataclass
class _PendingProfileGroup:
    index: int
    tasks: tuple[P.EpisodeLabelTask, ...]
    results: list[OracleEpisodeProfile | None]
    submit_cursor: int = 0

    @property
    def complete(self) -> bool:
        return all(result is not None for result in self.results)


def _validate_profile_group(
    raw_index: Any,
    raw_tasks: Sequence[P.EpisodeLabelTask],
    *,
    expected_index: int | None,
    seen_episode_ids: set[str],
) -> _PendingProfileGroup:
    if type(raw_index) is not int or raw_index < 0:
        raise OracleProfileError("profile group index must be nonnegative")
    if expected_index is not None and raw_index != expected_index:
        raise OracleProfileError("profile groups must be consecutive and ordered")
    tasks = tuple(raw_tasks)
    if not tasks or [task.index for task in tasks] != list(range(len(tasks))):
        raise OracleProfileError("profile group tasks are empty or unordered")
    episode_ids = [task.episode_id for task in tasks]
    if len(set(episode_ids)) != len(episode_ids) or seen_episode_ids.intersection(
        episode_ids
    ):
        raise OracleProfileError("profile episode IDs are not globally unique")
    seen_episode_ids.update(episode_ids)
    return _PendingProfileGroup(raw_index, tasks, [None] * len(tasks))


def profile_task_groups(
    groups: Sequence[tuple[int, Sequence[P.EpisodeLabelTask]]] | Any,
    *,
    workers: int,
    reserved_cpus: int,
    max_inflight: int,
):
    """Run one bounded spawned pool and yield complete groups strictly in order."""

    P.validate_worker_topology(workers, reserved_cpus=reserved_cpus)
    if type(max_inflight) is not int or max_inflight < workers:
        raise OracleProfileError("profile max_inflight must be at least workers")
    iterator = iter(groups)
    expected_group: int | None = None
    seen_episode_ids: set[str] = set()
    if workers == 1:
        for raw_index, raw_tasks in iterator:
            group = _validate_profile_group(
                raw_index,
                raw_tasks,
                expected_index=expected_group,
                seen_episode_ids=seen_episode_ids,
            )
            expected_group = group.index + 1
            yield group.index, tuple(_profile_episode(task) for task in group.tasks)
        return
    P.configure_cpu_worker_environment()
    context = multiprocessing.get_context("spawn")
    queued: deque[_PendingProfileGroup] = deque()
    pending: dict[Any, tuple[_PendingProfileGroup, int]] = {}
    exhausted = False
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=context,
        initializer=_profile_worker_initializer,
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
                    group = _validate_profile_group(
                        raw_index,
                        raw_tasks,
                        expected_index=expected_group,
                        seen_episode_ids=seen_episode_ids,
                    )
                    expected_group = group.index + 1
                    queued.append(group)
                task_index = group.submit_cursor
                future = executor.submit(_profile_episode, group.tasks[task_index])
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
                group, task_index = pending.pop(future)
                result = future.result()
                task = group.tasks[task_index]
                if result.index != task_index or result.episode_id != task.episode_id:
                    raise OracleProfileError("profile worker returned wrong task identity")
                group.results[task_index] = result
    if queued or pending:
        raise OracleProfileError("profile worker pool left a group incomplete")


def _initial_aggregate() -> dict[str, int | float]:
    return {
        "actor_turns": 0,
        "attempted_certificates": 0,
        "budget_invalid_certificates": 0,
        "certificate_invalid": 0,
        "certificate_positive": 0,
        "certificate_valid": 0,
        "episode_count": 0,
        "fully_observed_certificates": 0,
        "h_local_positive_candidate_certificates": 0,
        "label_worker_cpu_seconds": 0.0,
        "rejected_negative_certificates": 0,
        "search_transitions": 0,
        "searched_certificates": 0,
        "shard_count": 0,
        "transition_budget_exhausted_certificates": 0,
        "transitions": 0,
        "unsupported_certificates": 0,
        "wall_seconds": 0.0,
    }


def _content_root(contract_sha256: str, entries: Sequence[Mapping[str, Any]]) -> str:
    value = CF.sha256_bytes(CONTENT_DOMAIN + contract_sha256.encode("ascii"))
    for entry in entries:
        value = CF.sha256_bytes(
            CONTENT_DOMAIN
            + value.encode("ascii")
            + entry["entry_sha256"].encode("ascii")
        )
    return value


def _runtime_snapshot() -> dict[str, Any]:
    temperatures: dict[str, int] = {}
    thermal_root = Path("/sys/class/thermal")
    if thermal_root.is_dir():
        for path in sorted(thermal_root.glob("thermal_zone*/temp")):
            try:
                temperatures[path.parent.name] = int(path.read_text().strip())
            except (OSError, ValueError):
                continue
    disk: dict[str, list[int]] = {}
    try:
        for line in Path("/proc/diskstats").read_text().splitlines():
            fields = line.split()
            if len(fields) >= 14 and fields[2].startswith("nvme"):
                disk[fields[2]] = [int(value) for value in fields[3:14]]
    except (OSError, ValueError):
        pass
    return {
        "load_average": list(os.getloadavg()),
        "max_rss_children_kib": int(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss),
        "max_rss_parent_kib": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
        "nvme_diskstats": disk,
        "temperatures_millicelsius": temperatures,
    }


def _profile_result_root(results: Sequence[OracleEpisodeProfile]) -> str:
    return CF.sha256_bytes(
        CF.canonical_json(
            [
                {
                    "certificate_payload_sha256": result.certificate_payload_sha256,
                    "certification_statistics": result.certification_statistics,
                    "episode_id": result.episode_id,
                    "index": result.index,
                    "oracle_id": result.oracle_id,
                    "qualification_counts": result.qualification_counts,
                    "transitions": result.transitions,
                }
                for result in results
            ]
        )
    )


class ProfileWriter(AbstractContextManager["ProfileWriter"]):
    def __init__(self, root: Path | str, contract: Mapping[str, Any], *, resume: bool):
        self.root = Path(root)
        self.contract = validate_contract(contract)
        if resume:
            if not self.root.is_dir() or self.root.is_symlink():
                raise OracleProfileError("profile resume root is missing or unsafe")
        else:
            if self.root.exists() or self.root.is_symlink():
                raise OracleProfileError("fresh profile root already exists")
            self.root.mkdir(parents=True)
        self._lock = open(self.root / LOCK_FILE, "a+b")
        try:
            fcntl.flock(self._lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            if resume:
                if validate_contract(CF.load_json(self.root / RUN_FILE)) != self.contract:
                    raise OracleProfileError("profile resume contract mismatch")
                self.progress = CF.load_json(self.root / PROGRESS_FILE)
            else:
                CF.write_json_atomic(self.root / RUN_FILE, self.contract, replace=False)
                self.progress = {
                    "aggregate": _initial_aggregate(),
                    "complete": False,
                    "content_root_sha256": None,
                    "contract_sha256": self.contract["contract_sha256"],
                    "entries": [],
                    "format": FORMAT,
                    "version": VERSION,
                }
                CF.write_json_atomic(self.root / PROGRESS_FILE, self.progress, replace=False)
            self._authenticate()
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        if getattr(self, "_lock", None) is not None:
            fcntl.flock(self._lock.fileno(), fcntl.LOCK_UN)
            self._lock.close()
            self._lock = None

    def __exit__(self, *_args) -> None:
        self.close()

    @property
    def next_sequence(self) -> int:
        return self.contract["source_sequence_start"] + len(self.progress["entries"])

    @property
    def last_entry_sha256(self) -> str | None:
        return None if not self.progress["entries"] else self.progress["entries"][-1]["entry_sha256"]

    def _authenticate(self) -> None:
        expected = {"aggregate", "complete", "content_root_sha256", "contract_sha256", "entries", "format", "version"}
        if not isinstance(self.progress, dict) or set(self.progress) != expected:
            raise OracleProfileError("profile progress fields mismatch")
        entries = self.progress["entries"]
        if (
            self.progress["format"] != FORMAT
            or self.progress["version"] != VERSION
            or self.progress["contract_sha256"] != self.contract["contract_sha256"]
            or type(self.progress["complete"]) is not bool
            or not isinstance(entries, list)
        ):
            raise OracleProfileError("profile progress identity mismatch")
        prior = None
        aggregate = _initial_aggregate()
        for offset, entry in enumerate(entries):
            sequence = self.contract["source_sequence_start"] + offset
            descriptor = {key: item for key, item in entry.items() if key != "entry_sha256"}
            if (
                not isinstance(entry, dict)
                or set(entry)
                != {
                    "delta",
                    "entry_sha256",
                    "episode_ids",
                    "oracle_profile_root_sha256",
                    "previous_entry_sha256",
                    "runtime",
                    "source_archive",
                    "source_sequence",
                }
                or
                entry.get("source_sequence") != sequence
                or entry.get("previous_entry_sha256") != prior
                or entry.get("entry_sha256")
                != CF.sha256_bytes(ENTRY_DOMAIN + CF.canonical_json(descriptor))
                or not isinstance(entry.get("delta"), dict)
                or set(entry["delta"]) != set(aggregate)
            ):
                raise OracleProfileError("profile entry chain is broken")
            delta = entry["delta"]
            integer_names = set(delta) - {
                "label_worker_cpu_seconds",
                "wall_seconds",
            }
            if (
                any(
                    type(delta[name]) is not int or delta[name] < 0
                    for name in integer_names
                )
                or any(
                    not isinstance(delta[name], (int, float)) or delta[name] < 0
                    for name in ("label_worker_cpu_seconds", "wall_seconds")
                )
                or delta["actor_turns"] != 2 * delta["transitions"]
                or delta["attempted_certificates"] != delta["actor_turns"]
                or delta["certificate_valid"] + delta["certificate_invalid"]
                != delta["actor_turns"]
                or delta["certificate_positive"] > delta["certificate_valid"]
                or delta["budget_invalid_certificates"]
                != delta["rejected_negative_certificates"]
                + delta["transition_budget_exhausted_certificates"]
                or delta["searched_certificates"]
                != delta["fully_observed_certificates"]
                + delta["h_local_positive_candidate_certificates"]
                or delta["attempted_certificates"]
                != delta["unsupported_certificates"]
                + delta["searched_certificates"]
                or delta["searched_certificates"]
                != delta["certificate_valid"]
                + delta["budget_invalid_certificates"]
            ):
                raise OracleProfileError("profile entry counters do not reconcile")
            for name in aggregate:
                aggregate[name] += entry["delta"][name]
            prior = entry["entry_sha256"]
        if aggregate != self.progress["aggregate"]:
            raise OracleProfileError("profile aggregate differs from entries")
        expected_complete = self.next_sequence == self.contract["source_sequence_stop"]
        if self.progress["complete"] and not expected_complete:
            raise OracleProfileError("complete profile omits source shards")
        content = _content_root(self.contract["contract_sha256"], entries)
        manifest = self.root / MANIFEST_FILE
        expected_manifest = self._manifest_value(aggregate, content)
        if manifest.exists() and (manifest.is_symlink() or not manifest.is_file()):
            raise OracleProfileError("profile manifest inventory is unsafe")
        if manifest.is_file():
            if CF.load_json(manifest) != expected_manifest or not expected_complete:
                raise OracleProfileError("profile manifest differs from authenticated entries")
            if not self.progress["complete"]:
                self.progress = {
                    **self.progress,
                    "complete": True,
                    "content_root_sha256": content,
                }
                CF.write_json_atomic(self.root / PROGRESS_FILE, self.progress)
        elif self.progress["complete"]:
            if not expected_complete:
                raise OracleProfileError("complete profile omits source shards")
            CF.write_json_atomic(manifest, expected_manifest, replace=False)
        if self.progress["content_root_sha256"] != (
            content if self.progress["complete"] else None
        ):
            raise OracleProfileError("profile content root mismatch")

    def _manifest_value(
        self, aggregate: Mapping[str, int | float], content: str
    ) -> dict[str, Any]:
        actor_turns = int(aggregate["actor_turns"])
        searched = int(aggregate["searched_certificates"])
        descriptor = {
            "aggregate": dict(aggregate),
            "complete": True,
            "content_root_sha256": content,
            "contract_sha256": self.contract["contract_sha256"],
            "engineering_nonadmissible": True,
            "fanout_contract_sha256": self.contract["fanout_contract_sha256"],
            "format": FORMAT,
            "invalid_fraction": aggregate["certificate_invalid"] / max(1, actor_turns),
            "mean_search_transitions_per_searched_certificate": (
                aggregate["search_transitions"] / max(1, searched)
            ),
            "positive_fraction": aggregate["certificate_positive"] / max(1, actor_turns),
            "provider_manifest_sha256": self.contract["provider_manifest_sha256"],
            "rejection_contract_sha256": self.contract[
                "rejection_contract_sha256"
            ],
            "valid_fraction": aggregate["certificate_valid"] / max(1, actor_turns),
            "version": VERSION,
        }
        return {
            **descriptor,
            "manifest_sha256": CF.sha256_bytes(CF.canonical_json(descriptor)),
        }

    def append(
        self,
        source_entry: Mapping[str, Any],
        results: Sequence[OracleEpisodeProfile],
        wall_seconds: float,
    ) -> dict[str, Any]:
        sequence = self.next_sequence
        if source_entry.get("sequence") != sequence or not results:
            raise OracleProfileError("profile result is out of source order or empty")
        if any(result.oracle_id != self.contract["counterfactual_oracle_id"] for result in results):
            raise OracleProfileError("profile result oracle identity differs from contract")
        actor_turns = 2 * sum(int(result.transitions) for result in results)
        statistics = {
            name: sum(result.certification_statistics[name] for result in results)
            for name in (*STATISTIC_NAMES, "transition_budget_exhausted_certificates")
        }
        qualification = {
            name: sum(result.qualification_counts[name] for result in results)
            for name in (
                "fully_observed_certificates",
                "h_local_positive_candidate_certificates",
                "unsupported_certificates",
            )
        }
        valid = statistics["valid_certificates"]
        positive = statistics["recoverable_certificates"]
        invalid = actor_turns - valid
        if (
            statistics["attempted_certificates"] != actor_turns
            or statistics["unsupported_certificates"]
            != qualification["unsupported_certificates"]
            or invalid
            != statistics["unsupported_certificates"]
            + statistics["rejected_negative_certificates"]
            + statistics["transition_budget_exhausted_certificates"]
        ):
            raise OracleProfileError("oracle profile group counts do not reconcile")
        delta = {
            "actor_turns": actor_turns,
            "attempted_certificates": statistics["attempted_certificates"],
            "budget_invalid_certificates": statistics[
                "budget_invalid_certificates"
            ],
            "certificate_invalid": invalid,
            "certificate_positive": positive,
            "certificate_valid": valid,
            "episode_count": len(results),
            "fully_observed_certificates": qualification[
                "fully_observed_certificates"
            ],
            "h_local_positive_candidate_certificates": qualification[
                "h_local_positive_candidate_certificates"
            ],
            "label_worker_cpu_seconds": sum(float(result.elapsed_seconds) for result in results),
            "rejected_negative_certificates": statistics[
                "rejected_negative_certificates"
            ],
            "search_transitions": statistics["search_transitions"],
            "searched_certificates": statistics["searched_certificates"],
            "shard_count": 1,
            "transition_budget_exhausted_certificates": statistics[
                "transition_budget_exhausted_certificates"
            ],
            "transitions": actor_turns // 2,
            "unsupported_certificates": statistics["unsupported_certificates"],
            "wall_seconds": float(wall_seconds),
        }
        descriptor = {
            "delta": delta,
            "episode_ids": [result.episode_id for result in results],
            "oracle_profile_root_sha256": _profile_result_root(results),
            "previous_entry_sha256": self.last_entry_sha256,
            "runtime": _runtime_snapshot(),
            "source_archive": dict(source_entry["archive"]),
            "source_sequence": sequence,
        }
        entry = {**descriptor, "entry_sha256": CF.sha256_bytes(ENTRY_DOMAIN + CF.canonical_json(descriptor))}
        aggregate = dict(self.progress["aggregate"])
        for name in aggregate:
            aggregate[name] += delta[name]
        self.progress = {**self.progress, "aggregate": aggregate, "entries": [*self.progress["entries"], entry]}
        CF.write_json_atomic(self.root / PROGRESS_FILE, self.progress)
        return entry

    def complete(self) -> dict[str, Any]:
        if self.next_sequence != self.contract["source_sequence_stop"]:
            raise OracleProfileError("cannot complete before the bound shard interval")
        content = _content_root(self.contract["contract_sha256"], self.progress["entries"])
        manifest = self._manifest_value(self.progress["aggregate"], content)
        path = self.root / MANIFEST_FILE
        if path.exists() or path.is_symlink():
            if path.is_symlink() or CF.load_json(path) != manifest:
                raise OracleProfileError("profile manifest collision")
        else:
            CF.write_json_atomic(path, manifest, replace=False)
        self.progress = {**self.progress, "complete": True, "content_root_sha256": content}
        CF.write_json_atomic(self.root / PROGRESS_FILE, self.progress)
        return manifest


def profile_exact_subset(
    source_root: Path | str,
    board_archive_path: Path | str,
    destination: Path | str,
    *,
    start_sequence: int = 0,
    stop_sequence: int | None = None,
    workers: int,
    reserved_cpus: int,
    max_inflight: int,
    oracle_config: X.ExactSubsetConfig = X.ExactSubsetConfig(),
    resume: bool,
) -> dict[str, Any]:
    source = Path(source_root)
    board_path = Path(board_archive_path)
    contract = build_contract(
        source,
        board_path,
        start_sequence=start_sequence,
        stop_sequence=stop_sequence,
        workers=workers,
        reserved_cpus=reserved_cpus,
        max_inflight=max_inflight,
        oracle_config=oracle_config,
    )
    source_run, source_manifest, source_progress = _validate_source_metadata(source)
    if (
        source_run["contract_sha256"]
        != contract["source_compaction_contract_sha256"]
        or source_manifest["manifest_sha256"]
        != contract["source_compaction_manifest_sha256"]
        or CF.file_sha256(source / E.PROGRESS_FILE)
        != contract["source_compaction_progress_sha256"]
        or CF.sha256_bytes(
            CF.canonical_json(
                source_progress["entries"][
                    contract["source_sequence_start"] : contract[
                        "source_sequence_stop"
                    ]
                ]
            )
        )
        != contract["source_interval_entry_root_sha256"]
    ):
        raise OracleProfileError("source compaction changed after contract binding")
    board = CF.load_archive(board_path)
    spec = contract["oracle_worker_spec"]
    with ProfileWriter(destination, contract, resume=resume) as writer:
        if writer.progress["complete"]:
            return CF.load_json(Path(destination) / MANIFEST_FILE)
        start = writer.next_sequence
        stop = contract["source_sequence_stop"]

        def groups():
            for sequence in range(start, stop):
                source_entry = source_progress["entries"][sequence]
                archive = source_entry["archive"]
                path = source / E.SHARD_DIRECTORY / E.shard_name(sequence)
                arrays = CF.load_archive(path, expected_sha256=archive["sha256"])
                if CF.array_payload_sha256(arrays) != archive["payload_sha256"]:
                    raise OracleProfileError("source shard payload digest mismatch")
                yield sequence, P.tasks_from_compacted_arrays(
                    arrays, board, oracle_worker_spec=spec
                )

        last_yield = time.perf_counter()
        for sequence, results in profile_task_groups(
            groups(),
            workers=workers,
            reserved_cpus=reserved_cpus,
            max_inflight=max_inflight,
        ):
            now = time.perf_counter()
            entry = writer.append(
                source_progress["entries"][sequence], results, now - last_yield
            )
            last_yield = now
            aggregate = writer.progress["aggregate"]
            print(
                CF.canonical_json(
                    {
                        "aggregate": aggregate,
                        "entry_sha256": entry["entry_sha256"],
                        "event": "profile_shard",
                        "source_sequence": sequence,
                        "throughput_actor_turns_per_second": aggregate["actor_turns"] / max(1e-9, aggregate["wall_seconds"]),
                    }
                ).decode("ascii"),
                flush=True,
            )
        return writer.complete()


__all__ = [
    "FORMAT",
    "MANIFEST_FILE",
    "OracleProfileError",
    "OracleEpisodeProfile",
    "PROGRESS_FILE",
    "ProfileWriter",
    "RUN_FILE",
    "VERSION",
    "build_contract",
    "profile_exact_subset",
    "profile_task_groups",
    "validate_contract",
]
