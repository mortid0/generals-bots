"""Durable episode-major compaction for authenticated LG-45 raw spools.

Fixed rectangular source chunks are ideal for accelerator rollout, but a
global complete-window watermark strands short completed games behind the
slowest lane.  This component extracts every authenticated complete episode,
keeps its transitions chronological and contiguous, and greedily packs whole
episodes onto a flat transition axis.  No episode is split and no padding row
exists, so every persisted row counts as exactly two actor-turns.

The source spool remains immutable.  Output shards bind the complete source
snapshot, episode descriptors, exact source coordinates, transition schema,
and a hash chain.  Resume authenticates and adopts an atomically written next
shard only when recomputation from the source is byte-payload identical.
"""

from __future__ import annotations

from dataclasses import dataclass
import fcntl
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from training.lg45 import corpus_format as CF
from training.lg45 import corpus_v2_spool as S


FORMAT = "lg45-episode-major-raw-compaction"
VERSION = 2
SCHEMA_PROFILE = "lg45-plan-v2-complete-episode-flat-source-strata-v2"
ORDER = "authenticated-boundary-completion-then-lane"
RUN_FILE = "run.json"
PROGRESS_FILE = "progress.json"
MANIFEST_FILE = "manifest.json"
LOCK_FILE = ".episode-compaction.lock"
SHARD_DIRECTORY = "shards"
SHARD_PREFIX = "episodes-"
ARCHIVE_SUFFIX = ".npz"
METADATA_MEMBER = "compaction_metadata_json"
EPISODES_MEMBER = "episode_descriptors_json"
OFFSETS_MEMBER = "episode_offsets"
CONTENT_DOMAIN = b"generals-bots-lg45-episode-major-content-v2\0"
EPISODE_DOMAIN = b"generals-bots-lg45-source-episode-v2\0"
ENTRY_DOMAIN = b"generals-bots-lg45-episode-major-entry-v2\0"


class EpisodeCompactionError(RuntimeError):
    """The source or compacted episode stream violates its immutable contract."""


@dataclass(frozen=True)
class EpisodeRef:
    ordinal: int
    episode_id: str
    lane: int
    episode_sequence: int
    pool_slot: int
    start_sequence: int
    start_tick: int
    end_sequence: int
    end_tick: int
    transitions: int
    terminal_kind: str
    winner: int
    descriptor: dict[str, Any]

@dataclass(frozen=True)
class EpisodeShardPlan:
    sequence: int
    episodes: tuple[EpisodeRef, ...]
    transitions: int


_EPISODE_FIELDS = frozenset(
    {
        "actor_turns",
        "behavior_policy_id",
        "behavior_route_id",
        "end_sequence",
        "end_tick",
        "episode_sequence",
        "generation_stratum_id",
        "generation_matched_group_id",
        "generation_matched_member",
        "generation_focal_seat",
        "generation_provenance_id",
        "lane",
        "pool_slot",
        "start_sequence",
        "start_tick",
        "terminal_kind",
        "winner",
    }
)


def shard_name(sequence: int) -> str:
    return f"{SHARD_PREFIX}{sequence:06d}{ARCHIVE_SUFFIX}"


def _episode_identity(
    descriptor: Mapping[str, Any],
    *,
    spool_contract_sha256: str,
    end_index_sha256: str,
) -> str:
    value = {
        "descriptor": dict(descriptor),
        "end_index_sha256": end_index_sha256,
        "spool_contract_sha256": spool_contract_sha256,
    }
    return CF.sha256_bytes(EPISODE_DOMAIN + CF.canonical_json(value))


def _validate_episode_descriptor(
    value: Any,
    *,
    end_sequence: int,
    chunk_steps: int,
    lanes: int,
    max_episode_steps: int,
) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != _EPISODE_FIELDS:
        raise EpisodeCompactionError("completed episode descriptor fields mismatch")
    integer_fields = (
        "actor_turns",
        "end_sequence",
        "end_tick",
        "episode_sequence",
        "lane",
        "pool_slot",
        "start_sequence",
        "start_tick",
        "winner",
        "generation_matched_group_id",
        "generation_matched_member",
        "generation_focal_seat",
        "generation_provenance_id",
    )
    if any(type(value[name]) is not int for name in integer_fields):
        raise EpisodeCompactionError("completed episode integer field has wrong type")
    if value["end_sequence"] != end_sequence:
        raise EpisodeCompactionError("episode appears in the wrong end index")
    if not 0 <= value["lane"] < lanes:
        raise EpisodeCompactionError("episode lane is outside the source")
    if not 0 <= value["start_tick"] < chunk_steps or not 0 <= value["end_tick"] < chunk_steps:
        raise EpisodeCompactionError("episode tick is outside its source chunk")
    if not 0 <= value["start_sequence"] <= value["end_sequence"]:
        raise EpisodeCompactionError("episode source sequence interval is invalid")
    if value["episode_sequence"] < 0 or value["pool_slot"] < 0:
        raise EpisodeCompactionError("episode identity contains a negative integer")
    if value["generation_matched_group_id"] <= 0:
        raise EpisodeCompactionError("episode matched group ID is reserved")
    if value["generation_matched_member"] not in (0, 1):
        raise EpisodeCompactionError("episode matched member is invalid")
    if value["generation_focal_seat"] not in (0, 1):
        raise EpisodeCompactionError("episode focal seat is invalid")
    if value["generation_provenance_id"] not in (1, 2):
        raise EpisodeCompactionError("episode generation provenance is invalid")
    if value["terminal_kind"] not in ("terminated", "truncated"):
        raise EpisodeCompactionError("episode terminal kind is invalid")
    if value["winner"] not in (-1, 0, 1):
        raise EpisodeCompactionError("episode winner is invalid")
    if value["terminal_kind"] == "terminated" and value["winner"] not in (0, 1):
        raise EpisodeCompactionError("terminated episode requires a winner")
    if value["terminal_kind"] == "truncated" and value["winner"] != -1:
        raise EpisodeCompactionError("truncated episode cannot name a winner")
    transitions = value["actor_turns"] // 2
    if value["actor_turns"] <= 0 or value["actor_turns"] % 2:
        raise EpisodeCompactionError("episode actor-turn count must be positive and even")
    if transitions > max_episode_steps:
        raise EpisodeCompactionError("episode exceeds the configured rule horizon")
    start = value["start_sequence"] * chunk_steps + value["start_tick"]
    end = value["end_sequence"] * chunk_steps + value["end_tick"]
    if end - start + 1 != transitions:
        raise EpisodeCompactionError("episode coordinates disagree with actor-turn count")
    for name in (
        "behavior_policy_id",
        "behavior_route_id",
        "generation_stratum_id",
    ):
        member = value[name]
        if (
            not isinstance(member, list)
            or len(member) != 2
            or any(type(item) is not int or item <= 0 for item in member)
        ):
            raise EpisodeCompactionError(f"episode {name} must be two positive IDs")
    if value["generation_stratum_id"][0] != value["generation_stratum_id"][1]:
        raise EpisodeCompactionError("episode generation stratum is not seat invariant")
    return dict(value)


def episode_catalog(spool: S.CompleteEpisodeSpool) -> tuple[EpisodeRef, ...]:
    """Authenticate and deterministically enumerate every completed episode."""

    chunk_steps = int(spool.contract["chunk_steps"])
    lanes = int(spool.contract["lanes"])
    maximum = int(spool.contract["max_episode_steps"])
    candidates: list[tuple[tuple[int, int, int, int, str], dict[str, Any], str]] = []
    seen: set[tuple[int, int]] = set()
    intervals: dict[int, list[tuple[int, int]]] = {lane: [] for lane in range(lanes)}
    for end_sequence in range(spool.next_sequence):
        index = spool.index_descriptor(end_sequence)
        index_sha = spool.progress["indexes"][end_sequence]["index_sha256"]
        for raw in index["complete_episodes"]:
            descriptor = _validate_episode_descriptor(
                raw,
                end_sequence=end_sequence,
                chunk_steps=chunk_steps,
                lanes=lanes,
                max_episode_steps=maximum,
            )
            key = (descriptor["lane"], descriptor["episode_sequence"])
            if key in seen:
                raise EpisodeCompactionError("duplicate completed source episode")
            seen.add(key)
            start = descriptor["start_sequence"] * chunk_steps + descriptor["start_tick"]
            end = descriptor["end_sequence"] * chunk_steps + descriptor["end_tick"]
            intervals[descriptor["lane"]].append((start, end))
            episode_id = _episode_identity(
                descriptor,
                spool_contract_sha256=spool.contract["contract_sha256"],
                end_index_sha256=index_sha,
            )
            order = (
                end,
                descriptor["lane"],
                descriptor["episode_sequence"],
                start,
                episode_id,
            )
            candidates.append((order, descriptor, episode_id))
    for lane, values in intervals.items():
        prior_end = -1
        for start, end in sorted(values):
            if start <= prior_end:
                raise EpisodeCompactionError(f"completed episodes overlap in lane {lane}")
            prior_end = end
    result: list[EpisodeRef] = []
    for ordinal, (_, descriptor, episode_id) in enumerate(sorted(candidates)):
        result.append(
            EpisodeRef(
                ordinal=ordinal,
                episode_id=episode_id,
                lane=descriptor["lane"],
                episode_sequence=descriptor["episode_sequence"],
                pool_slot=descriptor["pool_slot"],
                start_sequence=descriptor["start_sequence"],
                start_tick=descriptor["start_tick"],
                end_sequence=descriptor["end_sequence"],
                end_tick=descriptor["end_tick"],
                transitions=descriptor["actor_turns"] // 2,
                terminal_kind=descriptor["terminal_kind"],
                winner=descriptor["winner"],
                descriptor=descriptor,
            )
        )
    if len(result) != spool.progress["complete_episodes"]:
        raise EpisodeCompactionError("catalog count differs from spool progress")
    return tuple(result)


def shard_plan(
    episodes: Sequence[EpisodeRef], *, max_transitions: int
) -> tuple[EpisodeShardPlan, ...]:
    if type(max_transitions) is not int or max_transitions <= 0:
        raise EpisodeCompactionError("max_transitions must be positive")
    plans: list[EpisodeShardPlan] = []
    pending: list[EpisodeRef] = []
    count = 0
    for episode in episodes:
        if episode.transitions > max_transitions:
            raise EpisodeCompactionError("an episode exceeds the output shard bound")
        if pending and count + episode.transitions > max_transitions:
            plans.append(EpisodeShardPlan(len(plans), tuple(pending), count))
            pending, count = [], 0
        pending.append(episode)
        count += episode.transitions
    if pending:
        plans.append(EpisodeShardPlan(len(plans), tuple(pending), count))
    return tuple(plans)


def _transition_schema(
    spool: S.CompleteEpisodeSpool,
) -> tuple[dict[str, dict[str, Any]], tuple[str, ...]]:
    if spool.next_sequence <= 0:
        raise EpisodeCompactionError("cannot compact an empty source spool")
    arrays = spool.load_chunk(0)
    prefix = (spool.contract["chunk_steps"], spool.contract["lanes"])
    names = tuple(
        sorted(
            name
            for name, value in arrays.items()
            if np.asarray(value).ndim >= 2 and np.asarray(value).shape[:2] == prefix
        )
    )
    required = set(S.SOURCE_LANE_DTYPES) | set(S.SOURCE_SEAT_DTYPES)
    if not required <= set(names):
        raise EpisodeCompactionError("transition schema omits spool-required fields")
    schema = {
        name: {
            "dtype": np.asarray(arrays[name]).dtype.newbyteorder("<").str,
            "tail_shape": list(np.asarray(arrays[name]).shape[2:]),
        }
        for name in names
    }
    return schema, names


def _source_snapshot(spool: S.CompleteEpisodeSpool) -> dict[str, Any]:
    descriptor = {
        "chunks": [
            {
                "chunk_payload_sha256": entry["chunk_payload_sha256"],
                "chunk_sha256": entry["chunk_sha256"],
                "index_sha256": entry["index_sha256"],
                "sequence": entry["sequence"],
            }
            for entry in spool.progress["indexes"]
        ],
        "complete_episodes": spool.progress["complete_episodes"],
        "last_index_sha256": spool.progress["last_index_sha256"],
        "materialized_through": spool.materialized_through,
        "next_sequence": spool.next_sequence,
        "spool_contract_sha256": spool.contract["contract_sha256"],
        "generation_split": spool.contract["generation_split"],
        "stratum_registry_sha256": spool.contract["stratum_registry_sha256"],
    }
    return {
        **descriptor,
        "snapshot_sha256": CF.sha256_bytes(CF.canonical_json(descriptor)),
    }


def build_compaction_contract(
    spool: S.CompleteEpisodeSpool, *, max_transitions: int
) -> tuple[dict[str, Any], tuple[EpisodeRef, ...], tuple[EpisodeShardPlan, ...], tuple[str, ...]]:
    episodes = episode_catalog(spool)
    if max_transitions < spool.contract["max_episode_steps"]:
        raise EpisodeCompactionError(
            "max_transitions must accommodate one full rule-horizon episode"
        )
    plans = shard_plan(episodes, max_transitions=max_transitions)
    schema, names = _transition_schema(spool)
    catalog_descriptor = [
        {
            "episode_id": item.episode_id,
            "ordinal": item.ordinal,
            "source": item.descriptor,
        }
        for item in episodes
    ]
    plan_descriptor = [
        {
            "episode_ids": [item.episode_id for item in plan.episodes],
            "sequence": plan.sequence,
            "transitions": plan.transitions,
        }
        for plan in plans
    ]
    descriptor = {
        "catalog_sha256": CF.sha256_bytes(CF.canonical_json(catalog_descriptor)),
        "compactor_source_sha256": CF.file_sha256(Path(__file__).resolve()),
        "episode_count": len(episodes),
        "episode_order": ORDER,
        "format": FORMAT,
        "max_transitions_per_shard": max_transitions,
        "no_episode_splitting": True,
        "no_padding": True,
        "plan_sha256": CF.sha256_bytes(CF.canonical_json(plan_descriptor)),
        "schema_profile": SCHEMA_PROFILE,
        "source_snapshot": _source_snapshot(spool),
        "transition_schema": schema,
        "version": VERSION,
    }
    contract = {
        **descriptor,
        "contract_sha256": CF.sha256_bytes(CF.canonical_json(descriptor)),
    }
    return contract, episodes, plans, names


def _validate_transition_chunk(
    arrays: Mapping[str, Any],
    *,
    names: Sequence[str],
    schema: Mapping[str, Mapping[str, Any]],
    chunk_steps: int,
    lanes: int,
) -> None:
    for name in names:
        if name not in arrays:
            raise EpisodeCompactionError(f"source chunk is missing transition {name}")
        value = np.asarray(arrays[name])
        expected = (chunk_steps, lanes, *schema[name]["tail_shape"])
        if value.shape != expected or value.dtype.newbyteorder("<").str != schema[name]["dtype"]:
            raise EpisodeCompactionError(f"source transition schema changed for {name}")


def _validate_episode_arrays(
    arrays: Mapping[str, np.ndarray], episode: EpisodeRef
) -> None:
    count = episode.transitions
    if any(np.asarray(value).shape[0] != count for value in arrays.values()):
        raise EpisodeCompactionError("episode transition member lengths disagree")
    sequence = np.asarray(arrays["episode_sequence"])
    step = np.asarray(arrays["episode_step"])
    lane = np.asarray(arrays["episode_lane"])
    reset = np.asarray(arrays["episode_reset"])
    terminated = np.asarray(arrays["terminated"], dtype=bool)
    truncated = np.asarray(arrays["truncated"], dtype=bool)
    winner = np.asarray(arrays["winner"])
    if not np.all(sequence == episode.episode_sequence):
        raise EpisodeCompactionError("episode sequence differs from source descriptor")
    if not np.array_equal(step.astype(np.int64), np.arange(count, dtype=np.int64)):
        raise EpisodeCompactionError("compacted episode steps are not zero-based consecutive")
    if not np.all(lane == episode.lane):
        raise EpisodeCompactionError("compacted episode lane differs from descriptor")
    if int(reset[0]) != 1 or np.any(reset[1:] != 0):
        raise EpisodeCompactionError("compacted episode reset marker is invalid")
    boundary = terminated | truncated
    if np.any(boundary[:-1]) or not bool(boundary[-1]) or np.any(terminated & truncated):
        raise EpisodeCompactionError("compacted episode boundary is not exactly final")
    if bool(terminated[-1]) != (episode.terminal_kind == "terminated"):
        raise EpisodeCompactionError("compacted terminal kind differs from descriptor")
    if int(winner[-1]) != episode.winner:
        raise EpisodeCompactionError("compacted winner differs from descriptor")
    if np.any(np.asarray(arrays["pool_slot"]) != episode.pool_slot):
        raise EpisodeCompactionError("pool slot changes in compacted episode")
    for name in (
        "behavior_policy_id",
        "behavior_route_id",
        "generation_stratum_id",
        "generation_matched_group_id",
        "generation_matched_member",
        "generation_focal_seat",
        "generation_provenance_id",
    ):
        expected = np.asarray(episode.descriptor[name], dtype=np.asarray(arrays[name]).dtype)
        if np.any(np.asarray(arrays[name]) != expected):
            raise EpisodeCompactionError(f"{name} changes in compacted episode")


def materialize_plan(
    spool: S.CompleteEpisodeSpool,
    plan: EpisodeShardPlan,
    *,
    contract: Mapping[str, Any],
    transition_names: Sequence[str],
    previous_entry_sha256: str | None,
) -> dict[str, np.ndarray]:
    """Extract one plan with one source-chunk load per dependency."""

    if not plan.episodes:
        raise EpisodeCompactionError("cannot materialize an empty episode shard")
    chunk_steps = int(spool.contract["chunk_steps"])
    lanes = int(spool.contract["lanes"])
    buffers: list[dict[str, list[np.ndarray]]] = [
        {name: [] for name in transition_names} for _ in plan.episodes
    ]
    first = min(item.start_sequence for item in plan.episodes)
    last = max(item.end_sequence for item in plan.episodes)
    for source_sequence in range(first, last + 1):
        arrays = spool.load_chunk(source_sequence)
        _validate_transition_chunk(
            arrays,
            names=transition_names,
            schema=contract["transition_schema"],
            chunk_steps=chunk_steps,
            lanes=lanes,
        )
        chunk_start = source_sequence * chunk_steps
        chunk_stop = chunk_start + chunk_steps
        for index, episode in enumerate(plan.episodes):
            start = episode.start_sequence * chunk_steps + episode.start_tick
            stop = episode.end_sequence * chunk_steps + episode.end_tick + 1
            overlap_start = max(start, chunk_start)
            overlap_stop = min(stop, chunk_stop)
            if overlap_start >= overlap_stop:
                continue
            local_start = overlap_start - chunk_start
            local_stop = overlap_stop - chunk_start
            for name in transition_names:
                buffers[index][name].append(
                    np.ascontiguousarray(
                        np.asarray(arrays[name])[local_start:local_stop, episode.lane]
                    )
                )
    records: list[dict[str, np.ndarray]] = []
    descriptors: list[dict[str, Any]] = []
    offsets = [0]
    for episode, pieces in zip(plan.episodes, buffers, strict=True):
        record = {
            name: np.ascontiguousarray(np.concatenate(values, axis=0))
            for name, values in pieces.items()
        }
        _validate_episode_arrays(record, episode)
        payload_sha = CF.array_payload_sha256(record)
        records.append(record)
        offsets.append(offsets[-1] + episode.transitions)
        descriptors.append(
            {
                "episode_id": episode.episode_id,
                "ordinal": episode.ordinal,
                "source": episode.descriptor,
                "transition_payload_sha256": payload_sha,
                "transition_start": offsets[-2],
                "transition_stop": offsets[-1],
            }
        )
    if offsets[-1] != plan.transitions:
        raise EpisodeCompactionError("packed plan transition count mismatch")
    packed = {
        name: np.ascontiguousarray(
            np.concatenate([record[name] for record in records], axis=0)
        )
        for name in transition_names
    }
    metadata = {
        "actor_turns": 2 * plan.transitions,
        "contract_sha256": contract["contract_sha256"],
        "episode_count": len(plan.episodes),
        "episode_order": ORDER,
        "format": FORMAT,
        "no_padding": True,
        "previous_entry_sha256": previous_entry_sha256,
        "schema_profile": SCHEMA_PROFILE,
        "sequence": plan.sequence,
        "source_snapshot_sha256": contract["source_snapshot"]["snapshot_sha256"],
        "transitions": plan.transitions,
        "version": VERSION,
    }
    return {
        **packed,
        OFFSETS_MEMBER: np.asarray(offsets, dtype=np.uint32),
        EPISODES_MEMBER: CF.metadata_array({"episodes": descriptors}),
        METADATA_MEMBER: CF.metadata_array(metadata),
    }


def _entry_descriptor(
    arrays: Mapping[str, np.ndarray],
    attestation: Mapping[str, Any],
) -> dict[str, Any]:
    metadata = CF.decode_metadata(np.asarray(arrays[METADATA_MEMBER]))
    episodes = CF.decode_metadata(np.asarray(arrays[EPISODES_MEMBER]))["episodes"]
    descriptor = {
        "actor_turns": metadata["actor_turns"],
        "archive": dict(attestation),
        "contract_sha256": metadata["contract_sha256"],
        "episode_count": metadata["episode_count"],
        "episode_ids": [item["episode_id"] for item in episodes],
        "previous_entry_sha256": metadata["previous_entry_sha256"],
        "sequence": metadata["sequence"],
        "transitions": metadata["transitions"],
    }
    return {
        **descriptor,
        "entry_sha256": CF.sha256_bytes(ENTRY_DOMAIN + CF.canonical_json(descriptor)),
    }


class EpisodeMajorWriter:
    """Hash-chained, exact-resumable writer for compacted raw episode shards."""

    def __init__(
        self,
        root: Path | str,
        contract: Mapping[str, Any],
        *,
        resume: bool,
    ) -> None:
        self.root = Path(root)
        self.contract = dict(contract)
        expected = self.contract.get("contract_sha256")
        bound = {name: value for name, value in self.contract.items() if name != "contract_sha256"}
        if expected != CF.sha256_bytes(CF.canonical_json(bound)):
            raise EpisodeCompactionError("compaction contract digest mismatch")
        if resume:
            if not self.root.is_dir() or self.root.is_symlink():
                raise EpisodeCompactionError("resume root is missing or unsafe")
        else:
            if self.root.exists() or self.root.is_symlink():
                raise EpisodeCompactionError("fresh compaction root already exists")
            self.root.mkdir(parents=True)
            (self.root / SHARD_DIRECTORY).mkdir()
        lock_path = self.root / LOCK_FILE
        self._lock = open(lock_path, "a+b")
        try:
            fcntl.flock(self._lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            self._lock.close()
            raise EpisodeCompactionError("compaction root is already locked") from error
        try:
            if resume:
                persisted = CF.load_json(self.root / RUN_FILE)
                if persisted != self.contract:
                    raise EpisodeCompactionError("resume compaction contract mismatch")
                self.progress = CF.load_json(self.root / PROGRESS_FILE)
            else:
                CF.write_json_atomic(self.root / RUN_FILE, self.contract, replace=False)
                self.progress = {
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

    def __enter__(self) -> "EpisodeMajorWriter":
        return self

    def __exit__(self, *_args) -> None:
        self.close()

    @property
    def next_sequence(self) -> int:
        return len(self.progress["entries"])

    @property
    def last_entry_sha256(self) -> str | None:
        return None if not self.progress["entries"] else self.progress["entries"][-1]["entry_sha256"]

    def _path(self, sequence: int) -> Path:
        return self.root / SHARD_DIRECTORY / shard_name(sequence)

    def _authenticate(self) -> None:
        expected = {
            "complete",
            "content_root_sha256",
            "contract_sha256",
            "entries",
            "format",
            "version",
        }
        if not isinstance(self.progress, dict) or set(self.progress) != expected:
            raise EpisodeCompactionError("compaction progress fields mismatch")
        if (
            self.progress["format"] != FORMAT
            or self.progress["version"] != VERSION
            or self.progress["contract_sha256"] != self.contract["contract_sha256"]
            or type(self.progress["complete"]) is not bool
            or not isinstance(self.progress["entries"], list)
        ):
            raise EpisodeCompactionError("compaction progress identity mismatch")
        prior = None
        content = CF.sha256_bytes(CONTENT_DOMAIN + self.contract["contract_sha256"].encode("ascii"))
        for sequence, entry in enumerate(self.progress["entries"]):
            if entry.get("sequence") != sequence or entry.get("previous_entry_sha256") != prior:
                raise EpisodeCompactionError("compaction entry chain is broken")
            path = self._path(sequence)
            arrays = CF.load_archive(path, expected_sha256=entry["archive"]["sha256"])
            if CF.array_payload_sha256(arrays) != entry["archive"]["payload_sha256"]:
                raise EpisodeCompactionError("compacted archive payload hash mismatch")
            rebuilt = _entry_descriptor(arrays, entry["archive"])
            if rebuilt != entry:
                raise EpisodeCompactionError("compaction entry differs from its archive")
            prior = entry["entry_sha256"]
            content = CF.sha256_bytes(
                CONTENT_DOMAIN + content.encode("ascii") + prior.encode("ascii")
            )
        files = list((self.root / SHARD_DIRECTORY).iterdir())
        if not all(path.is_file() and not path.is_symlink() for path in files):
            raise EpisodeCompactionError("compaction shard inventory contains unsafe member")
        expected_names = {shard_name(i) for i in range(self.next_sequence)}
        actual_names = {path.name for path in files}
        allowed = expected_names | {shard_name(self.next_sequence)}
        if not expected_names <= actual_names or not actual_names <= allowed:
            raise EpisodeCompactionError("unexpected compaction shard inventory")
        if self.progress["content_root_sha256"] != (content if self.progress["complete"] else None):
            raise EpisodeCompactionError("compaction content root mismatch")
        manifest_path = self.root / MANIFEST_FILE
        if self.progress["complete"] and not manifest_path.is_file():
            raise EpisodeCompactionError("complete compaction lacks its manifest")
        if not self.progress["complete"] and manifest_path.exists():
            raise EpisodeCompactionError("incomplete compaction has a manifest")

    def append(self, sequence: int, arrays: Mapping[str, np.ndarray]) -> dict[str, Any]:
        if sequence != self.next_sequence:
            raise EpisodeCompactionError("compaction shards must commit consecutively")
        expected_payload = CF.array_payload_sha256(arrays)
        path = self._path(sequence)
        if path.exists() or path.is_symlink():
            packed = CF.load_archive(path)
            if CF.array_payload_sha256(packed) != expected_payload:
                raise EpisodeCompactionError("uncommitted compacted shard collision")
            arrays = packed
            attestation = {
                "bytes": path.stat().st_size,
                "path": path.name,
                "payload_sha256": expected_payload,
                "sha256": CF.file_sha256(path),
            }
        else:
            attestation = CF.write_archive_atomic(path, arrays, compress=False)
        entry = _entry_descriptor(arrays, attestation)
        if (
            entry["sequence"] != sequence
            or entry["contract_sha256"] != self.contract["contract_sha256"]
            or entry["previous_entry_sha256"] != self.last_entry_sha256
        ):
            raise EpisodeCompactionError("compacted shard metadata is out of sequence")
        self.progress = {
            **self.progress,
            "entries": [*self.progress["entries"], entry],
        }
        CF.write_json_atomic(self.root / PROGRESS_FILE, self.progress)
        return entry

    def complete(self, *, plan_count: int) -> dict[str, Any]:
        if self.next_sequence != plan_count:
            raise EpisodeCompactionError("cannot complete before every planned shard")
        actor_turns = sum(entry["actor_turns"] for entry in self.progress["entries"])
        transitions = sum(entry["transitions"] for entry in self.progress["entries"])
        episodes = sum(entry["episode_count"] for entry in self.progress["entries"])
        content = CF.sha256_bytes(CONTENT_DOMAIN + self.contract["contract_sha256"].encode("ascii"))
        for entry in self.progress["entries"]:
            content = CF.sha256_bytes(
                CONTENT_DOMAIN
                + content.encode("ascii")
                + entry["entry_sha256"].encode("ascii")
            )
        descriptor = {
            "actor_turns": actor_turns,
            "complete": True,
            "content_root_sha256": content,
            "contract_sha256": self.contract["contract_sha256"],
            "episode_count": episodes,
            "format": FORMAT,
            "no_padding": True,
            "production_admissible": False,
            "purpose": "authenticated complete-episode raw source compaction",
            "shard_count": self.next_sequence,
            "source_snapshot_sha256": self.contract["source_snapshot"]["snapshot_sha256"],
            "transitions": transitions,
            "version": VERSION,
        }
        manifest = {
            **descriptor,
            "manifest_sha256": CF.sha256_bytes(CF.canonical_json(descriptor)),
        }
        manifest_path = self.root / MANIFEST_FILE
        if manifest_path.exists():
            if CF.load_json(manifest_path) != manifest:
                raise EpisodeCompactionError("compaction manifest collision")
        else:
            CF.write_json_atomic(manifest_path, manifest, replace=False)
        self.progress = {
            **self.progress,
            "complete": True,
            "content_root_sha256": content,
        }
        CF.write_json_atomic(self.root / PROGRESS_FILE, self.progress)
        return manifest


def compact_complete_episodes(
    source_root: Path | str,
    destination: Path | str,
    *,
    max_transitions: int,
    resume: bool,
) -> dict[str, Any]:
    """Compact or exactly resume one immutable source snapshot."""

    source_root = Path(source_root)
    source_contract = CF.load_json(source_root / S.RUN_FILE)
    with S.CompleteEpisodeSpool(source_root, source_contract, resume=True) as spool:
        contract, episodes, plans, names = build_compaction_contract(
            spool, max_transitions=max_transitions
        )
        with EpisodeMajorWriter(destination, contract, resume=resume) as writer:
            if writer.progress["complete"]:
                if writer.next_sequence != len(plans):
                    raise EpisodeCompactionError("completed compaction plan count mismatch")
                return CF.load_json(Path(destination) / MANIFEST_FILE)
            while writer.next_sequence < len(plans):
                plan = plans[writer.next_sequence]
                arrays = materialize_plan(
                    spool,
                    plan,
                    contract=contract,
                    transition_names=names,
                    previous_entry_sha256=writer.last_entry_sha256,
                )
                writer.append(plan.sequence, arrays)
            manifest = writer.complete(plan_count=len(plans))
            if manifest["episode_count"] != len(episodes):
                raise EpisodeCompactionError("manifest episode count mismatch")
            return manifest


__all__ = [
    "EpisodeCompactionError",
    "EpisodeMajorWriter",
    "EpisodeRef",
    "EpisodeShardPlan",
    "build_compaction_contract",
    "compact_complete_episodes",
    "episode_catalog",
    "materialize_plan",
    "shard_plan",
    "shard_name",
]
