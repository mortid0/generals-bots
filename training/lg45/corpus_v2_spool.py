"""Durable complete-episode spool for LG-45 production labeling.

The accelerator producer writes fixed-size chronological raw chunks here.  A
chunk becomes label-ready only after every episode intersecting it has reached
an authenticated terminal or truncation boundary.  That supplies exact future
context for capture horizons and a complete suffix for the separately
versioned counterfactual-oracle interface.

This module is NumPy-only and never imports JAX.  Raw chunks and hash-chained
index records precede the progress commit, so a crash at either boundary is
recovered exactly under the same immutable contract.
"""

from __future__ import annotations

from dataclasses import dataclass
import fcntl
import os
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from training.lg45 import corpus_format as CF
from training.lg45 import corpus_v2_labels as L
from training.lg45 import corpus_v2_strata as G


SPOOL_FORMAT = "lg45-complete-episode-spool"
SPOOL_VERSION = 2
SOURCE_SCHEMA_PROFILE = "lg45-plan-v2-raw-source-strata-v2"
SOURCE_METADATA_MEMBER = "spool_metadata_json"
RUN_FILE = "run.json"
PROGRESS_FILE = "progress.json"
LOCK_FILE = ".spool.lock"
CHUNK_DIRECTORY = "chunks"
INDEX_DIRECTORY = "index"
CHUNK_PREFIX = "raw-v2-"
ARCHIVE_SUFFIX = ".npz"
INDEX_SUFFIX = ".json"
WINDOW_DOMAIN = b"generals-bots-lg45-complete-window-v2\0"

SOURCE_LANE_DTYPES: Mapping[str, np.dtype[Any]] = {
    "episode_lane": np.dtype(np.uint16),
    "episode_sequence": np.dtype(np.uint32),
    "episode_step": np.dtype(np.uint16),
    "episode_reset": np.dtype(np.uint8),
    "pool_slot": np.dtype(np.uint32),
    "terminated": np.dtype(np.uint8),
    "truncated": np.dtype(np.uint8),
    "winner": np.dtype(np.int8),
    "generation_matched_group_id": np.dtype(np.uint64),
    "generation_matched_member": np.dtype(np.uint8),
    "generation_focal_seat": np.dtype(np.uint8),
    "generation_provenance_id": np.dtype(np.uint8),
}
SOURCE_SEAT_DTYPES: Mapping[str, np.dtype[Any]] = {
    "behavior_policy_id": np.dtype(np.uint16),
    "behavior_route_id": np.dtype(np.uint16),
    "generation_stratum_id": np.dtype(np.uint16),
}


class SpoolContractError(RuntimeError):
    """The raw source stream cannot be resumed or labeled safely."""


@dataclass(frozen=True)
class SpoolTail:
    """Chronology and open-episode starts immediately after a raw chunk."""

    initialized: np.ndarray
    episode_sequence: np.ndarray
    episode_step: np.ndarray
    boundary: np.ndarray
    pool_slot: np.ndarray
    behavior_policy_id: np.ndarray
    behavior_route_id: np.ndarray
    generation_stratum_id: np.ndarray
    generation_matched_group_id: np.ndarray
    generation_matched_member: np.ndarray
    generation_focal_seat: np.ndarray
    generation_provenance_id: np.ndarray
    open_start_sequence: np.ndarray
    open_start_tick: np.ndarray

    @classmethod
    def empty(cls, lanes: int) -> "SpoolTail":
        if type(lanes) is not int or lanes <= 0:
            raise SpoolContractError("lanes must be a positive integer")
        return cls(
            initialized=np.zeros((lanes,), dtype=bool),
            episode_sequence=np.zeros((lanes,), dtype=np.uint32),
            episode_step=np.zeros((lanes,), dtype=np.uint16),
            boundary=np.zeros((lanes,), dtype=bool),
            pool_slot=np.zeros((lanes,), dtype=np.uint32),
            behavior_policy_id=np.zeros((lanes, 2), dtype=np.uint16),
            behavior_route_id=np.zeros((lanes, 2), dtype=np.uint16),
            generation_stratum_id=np.zeros((lanes, 2), dtype=np.uint16),
            generation_matched_group_id=np.zeros((lanes,), dtype=np.uint64),
            generation_matched_member=np.zeros((lanes,), dtype=np.uint8),
            generation_focal_seat=np.zeros((lanes,), dtype=np.uint8),
            generation_provenance_id=np.zeros((lanes,), dtype=np.uint8),
            open_start_sequence=np.full((lanes,), -1, dtype=np.int64),
            open_start_tick=np.full((lanes,), -1, dtype=np.int32),
        )


_TAIL_DTYPES: Mapping[str, np.dtype[Any]] = {
    "initialized": np.dtype(bool),
    "episode_sequence": np.dtype(np.uint32),
    "episode_step": np.dtype(np.uint16),
    "boundary": np.dtype(bool),
    "pool_slot": np.dtype(np.uint32),
    "behavior_policy_id": np.dtype(np.uint16),
    "behavior_route_id": np.dtype(np.uint16),
    "generation_stratum_id": np.dtype(np.uint16),
    "generation_matched_group_id": np.dtype(np.uint64),
    "generation_matched_member": np.dtype(np.uint8),
    "generation_focal_seat": np.dtype(np.uint8),
    "generation_provenance_id": np.dtype(np.uint8),
    "open_start_sequence": np.dtype(np.int64),
    "open_start_tick": np.dtype(np.int32),
}
_SEAT_TAIL_FIELDS = frozenset(SOURCE_SEAT_DTYPES)


def chunk_name(sequence: int) -> str:
    return f"{CHUNK_PREFIX}{sequence:06d}{ARCHIVE_SUFFIX}"


def index_name(sequence: int) -> str:
    return f"{CHUNK_PREFIX}{sequence:06d}{INDEX_SUFFIX}"


def source_schema_manifest() -> dict[str, Any]:
    def dtype_name(dtype: np.dtype[Any]) -> str:
        return np.dtype(dtype).newbyteorder("<").str

    return {
        "axis_order": ["time", "lane", "seat"],
        "format": SPOOL_FORMAT,
        "lane_dtypes": {
            name: dtype_name(dtype) for name, dtype in SOURCE_LANE_DTYPES.items()
        },
        "profile": SOURCE_SCHEMA_PROFILE,
        "requirements": {
            "both_seats": True,
            "complete_episode_watermark": True,
            "nonzero_provenance_ids": True,
            "pre_action_generation_assignment": True,
            "paired_board_seat_swap_metadata": True,
            "sticky_provenance_within_episode": True,
        },
        "seat_dtypes": {
            name: dtype_name(dtype) for name, dtype in SOURCE_SEAT_DTYPES.items()
        },
        "version": SPOOL_VERSION,
    }


def source_schema_sha256() -> str:
    return CF.sha256_bytes(CF.canonical_json(source_schema_manifest()))


def _require_sha(value: Any, name: str) -> str:
    if not isinstance(value, str) or CF.SHA256_RE.fullmatch(value) is None:
        raise SpoolContractError(f"{name} must be a lowercase SHA-256")
    return value


def build_spool_contract(
    *,
    chunk_steps: int,
    lanes: int,
    max_episode_steps: int,
    producer_contract_sha256: str,
    production_contract_sha256: str,
    generation_split: str,
    stratum_registry_sha256: str,
) -> dict[str, Any]:
    for name, value in (
        ("chunk_steps", chunk_steps),
        ("lanes", lanes),
        ("max_episode_steps", max_episode_steps),
    ):
        if type(value) is not int or value <= 0:
            raise SpoolContractError(f"{name} must be a positive integer")
    if max_episode_steps > 1200:
        raise SpoolContractError("max_episode_steps exceeds competition rules")
    if generation_split not in CF.SPLIT_NAMES or not G.strata_for_split(
        generation_split
    ):
        raise SpoolContractError(
            "generation_split must be train/development/final; audit is reserved"
        )
    descriptor = {
        "chunk_steps": chunk_steps,
        "format": SPOOL_FORMAT,
        "generation_split": generation_split,
        "lanes": lanes,
        "max_episode_steps": max_episode_steps,
        "producer_contract_sha256": _require_sha(
            producer_contract_sha256, "producer_contract_sha256"
        ),
        "production_contract_sha256": _require_sha(
            production_contract_sha256, "production_contract_sha256"
        ),
        "source_schema_profile": SOURCE_SCHEMA_PROFILE,
        "source_schema_sha256": source_schema_sha256(),
        "stratum_registry_sha256": _require_sha(
            stratum_registry_sha256, "stratum_registry_sha256"
        ),
        "version": SPOOL_VERSION,
    }
    descriptor["contract_sha256"] = CF.sha256_bytes(CF.canonical_json(descriptor))
    return _validate_contract(descriptor)


def _validate_contract(contract: Mapping[str, Any]) -> dict[str, Any]:
    expected = {
        "chunk_steps",
        "contract_sha256",
        "format",
        "generation_split",
        "lanes",
        "max_episode_steps",
        "producer_contract_sha256",
        "production_contract_sha256",
        "source_schema_profile",
        "source_schema_sha256",
        "stratum_registry_sha256",
        "version",
    }
    if set(contract) != expected:
        raise SpoolContractError("spool contract fields mismatch")
    if (
        contract["format"] != SPOOL_FORMAT
        or contract["version"] != SPOOL_VERSION
        or contract["source_schema_profile"] != SOURCE_SCHEMA_PROFILE
        or contract["source_schema_sha256"] != source_schema_sha256()
    ):
        raise SpoolContractError("spool contract format/schema mismatch")
    if contract["generation_split"] not in CF.SPLIT_NAMES or not G.strata_for_split(
        contract["generation_split"]
    ):
        raise SpoolContractError("spool contract generation split is invalid")
    if contract["stratum_registry_sha256"] != G.registry_sha256():
        raise SpoolContractError("spool contract does not bind the exact strata registry")
    for name in ("chunk_steps", "lanes", "max_episode_steps"):
        if type(contract[name]) is not int or contract[name] <= 0:
            raise SpoolContractError(f"spool contract {name} is invalid")
    if contract["max_episode_steps"] > 1200:
        raise SpoolContractError("spool contract episode horizon is invalid")
    for name in (
        "contract_sha256",
        "producer_contract_sha256",
        "production_contract_sha256",
        "source_schema_sha256",
        "stratum_registry_sha256",
    ):
        _require_sha(contract[name], name)
    bound = {
        name: value for name, value in contract.items() if name != "contract_sha256"
    }
    if contract["contract_sha256"] != CF.sha256_bytes(CF.canonical_json(bound)):
        raise SpoolContractError("spool contract digest does not bind its descriptor")
    return dict(contract)


def _validate_tail(tail: SpoolTail, *, lanes: int | None = None) -> int:
    if not isinstance(tail, SpoolTail):
        raise SpoolContractError("spool tail has the wrong type")
    initialized = np.asarray(tail.initialized)
    if initialized.ndim != 1 or initialized.shape[0] <= 0:
        raise SpoolContractError("spool tail initialized has the wrong shape")
    actual_lanes = initialized.shape[0]
    if lanes is not None and actual_lanes != lanes:
        raise SpoolContractError("spool tail lane count mismatch")
    for name, dtype in _TAIL_DTYPES.items():
        value = np.asarray(getattr(tail, name))
        expected = (actual_lanes, 2) if name in _SEAT_TAIL_FIELDS else (actual_lanes,)
        if value.shape != expected or value.dtype != dtype:
            raise SpoolContractError(f"spool tail {name} shape/dtype mismatch")
    open_sequence = np.asarray(tail.open_start_sequence)
    open_tick = np.asarray(tail.open_start_tick)
    if np.any((open_sequence < 0) != (open_tick < 0)):
        raise SpoolContractError("spool tail open-episode sentinels disagree")
    if np.any((open_sequence >= 0) & np.asarray(tail.boundary)):
        raise SpoolContractError("a boundary cannot retain an open episode")
    return actual_lanes


def _tail_to_json(tail: SpoolTail) -> dict[str, Any]:
    _validate_tail(tail)
    return {
        name: np.asarray(getattr(tail, name)).tolist()
        for name in SpoolTail.__dataclass_fields__
    }


def _tail_from_json(value: Any, lanes: int) -> SpoolTail:
    expected = set(SpoolTail.__dataclass_fields__)
    if not isinstance(value, dict) or set(value) != expected:
        raise SpoolContractError("persisted spool tail fields mismatch")
    tail = SpoolTail(
        **{
            name: np.ascontiguousarray(
                np.asarray(value[name], dtype=_TAIL_DTYPES[name])
            )
            for name in SpoolTail.__dataclass_fields__
        }
    )
    _validate_tail(tail, lanes=lanes)
    return tail


def _validate_source(
    arrays: Mapping[str, Any], contract: Mapping[str, Any]
) -> tuple[int, int]:
    missing = (set(SOURCE_LANE_DTYPES) | set(SOURCE_SEAT_DTYPES)) - set(arrays)
    if missing:
        raise SpoolContractError(f"raw source chunk is missing {sorted(missing)}")
    if SOURCE_METADATA_MEMBER in arrays:
        raise SpoolContractError(
            f"producer must not supply reserved {SOURCE_METADATA_MEMBER}"
        )
    steps, lanes = contract["chunk_steps"], contract["lanes"]
    lane_shape = (steps, lanes)
    for name, dtype in SOURCE_LANE_DTYPES.items():
        value = np.asarray(arrays[name])
        if value.shape != lane_shape or value.dtype != dtype:
            raise SpoolContractError(
                f"raw source {name} must use {dtype} shape {lane_shape}"
            )
    for name, dtype in SOURCE_SEAT_DTYPES.items():
        value = np.asarray(arrays[name])
        expected = lane_shape + (2,)
        if value.shape != expected or value.dtype != dtype:
            raise SpoolContractError(
                f"raw source {name} must use {dtype} shape {expected}"
            )
    for name in ("episode_reset", "terminated", "truncated"):
        value = np.asarray(arrays[name])
        if np.any((value != 0) & (value != 1)):
            raise SpoolContractError(f"raw source {name} must be binary")
    for name in ("generation_matched_member", "generation_focal_seat"):
        value = np.asarray(arrays[name])
        if np.any((value != 0) & (value != 1)):
            raise SpoolContractError(f"raw source {name} must be binary")
    if np.any(np.asarray(arrays["generation_matched_group_id"]) == 0):
        raise SpoolContractError("raw source matched group contains reserved ID zero")
    provenance = np.asarray(arrays["generation_provenance_id"])
    if np.any((provenance != 1) & (provenance != 2)):
        raise SpoolContractError("raw source generation provenance is unknown")
    if np.any(
        np.asarray(arrays["terminated"], dtype=bool)
        & np.asarray(arrays["truncated"], dtype=bool)
    ):
        raise SpoolContractError("a transition cannot terminate and truncate")
    expected_lane = np.broadcast_to(
        np.arange(lanes, dtype=np.uint16)[None, :], lane_shape
    )
    if np.any(np.asarray(arrays["episode_lane"]) != expected_lane):
        raise SpoolContractError("raw source lane IDs are not canonical")
    for name in SOURCE_SEAT_DTYPES:
        if np.any(np.asarray(arrays[name]) == 0):
            raise SpoolContractError(f"raw source {name} contains reserved ID zero")
    stratum = np.asarray(arrays["generation_stratum_id"])
    if np.any(stratum[..., 0] != stratum[..., 1]):
        raise SpoolContractError("generation stratum must be one episode-level ID")
    for stratum_id in np.unique(stratum[..., 0]):
        spec = G.BY_ID.get(int(stratum_id))
        if spec is None:
            raise SpoolContractError("raw source generation stratum is unknown")
        if spec.split != contract.get("generation_split"):
            raise SpoolContractError("raw source generation stratum crosses its split")
    route = np.asarray(arrays["behavior_route_id"])
    member = np.asarray(arrays["generation_matched_member"])
    focal = np.asarray(arrays["generation_focal_seat"])
    generated = provenance == G.PROVENANCE_GENERATED
    if np.any(generated & (member != focal)):
        raise SpoolContractError("generated focal seat differs from matched member")
    for stratum_id in np.unique(stratum[..., 0]):
        spec = G.BY_ID[int(stratum_id)]
        normal = np.asarray(
            [G.ROUTE_IDS[spec.focal_route], G.ROUTE_IDS[spec.opponent_route]],
            dtype=np.uint16,
        )
        swapped = normal[::-1]
        selected = np.where(member[..., None] == 0, normal, swapped)
        applies = generated & (stratum[..., 0] == stratum_id)
        if np.any(applies & np.any(route != selected, axis=-1)):
            raise SpoolContractError(
                "generated behavior routes differ from the stratum adapter"
            )
    return steps, lanes


def _advance_tail(
    arrays: Mapping[str, Any],
    prior: SpoolTail,
    *,
    source_sequence: int,
    contract: Mapping[str, Any],
) -> tuple[SpoolTail, list[dict[str, Any]], int]:
    steps, lanes = _validate_source(arrays, contract)
    _validate_tail(prior, lanes=lanes)
    sequence = np.asarray(arrays["episode_sequence"])
    episode_step = np.asarray(arrays["episode_step"])
    reset = np.asarray(arrays["episode_reset"], dtype=bool)
    pool = np.asarray(arrays["pool_slot"])
    policy = np.asarray(arrays["behavior_policy_id"])
    route = np.asarray(arrays["behavior_route_id"])
    stratum = np.asarray(arrays["generation_stratum_id"])
    matched_group = np.asarray(arrays["generation_matched_group_id"])
    matched_member = np.asarray(arrays["generation_matched_member"])
    focal_seat = np.asarray(arrays["generation_focal_seat"])
    provenance = np.asarray(arrays["generation_provenance_id"])
    terminated = np.asarray(arrays["terminated"], dtype=bool)
    truncated = np.asarray(arrays["truncated"], dtype=bool)
    winner = np.asarray(arrays["winner"])
    if np.any((winner < -1) | (winner > 1)):
        raise SpoolContractError("raw source winner is outside -1/0/1")
    mutable = {
        name: np.ascontiguousarray(np.asarray(getattr(prior, name)).copy())
        for name in SpoolTail.__dataclass_fields__
    }
    completed: list[dict[str, Any]] = []
    horizon = contract["max_episode_steps"]
    sticky = (
        ("behavior policy", "behavior_policy_id", policy),
        ("behavior route", "behavior_route_id", route),
        ("generation stratum", "generation_stratum_id", stratum),
        ("matched group", "generation_matched_group_id", matched_group),
        ("matched member", "generation_matched_member", matched_member),
        ("focal seat", "generation_focal_seat", focal_seat),
        ("generation provenance", "generation_provenance_id", provenance),
    )
    for tick in range(steps):
        for lane in range(lanes):
            current_sequence = int(sequence[tick, lane])
            current_step = int(episode_step[tick, lane])
            boundary = bool(terminated[tick, lane] or truncated[tick, lane])
            if current_step >= horizon:
                raise SpoolContractError("episode step exceeds the bound horizon")
            if truncated[tick, lane] and current_step != horizon - 1:
                raise SpoolContractError(
                    "truncation does not occur at the rule horizon"
                )
            if terminated[tick, lane]:
                if int(winner[tick, lane]) not in (0, 1):
                    raise SpoolContractError(
                        "a terminal transition requires a winner"
                    )
            elif int(winner[tick, lane]) != -1:
                raise SpoolContractError(
                    "a nonterminal/truncated transition cannot name a winner"
                )
            if not bool(mutable["initialized"][lane]):
                if (
                    current_sequence != 0
                    or current_step != 0
                    or not reset[tick, lane]
                ):
                    raise SpoolContractError(
                        "initial source frame must be sequence/step zero with reset"
                    )
            elif bool(mutable["boundary"][lane]):
                if (
                    current_sequence
                    != int(mutable["episode_sequence"][lane]) + 1
                    or current_step != 0
                    or not reset[tick, lane]
                ):
                    raise SpoolContractError(
                        "a boundary must advance sequence and reset step to zero"
                    )
            else:
                if (
                    current_sequence != int(mutable["episode_sequence"][lane])
                    or current_step != int(mutable["episode_step"][lane]) + 1
                    or reset[tick, lane]
                ):
                    raise SpoolContractError(
                        "a continuing episode must preserve sequence and increment step"
                    )
                if int(pool[tick, lane]) != int(mutable["pool_slot"][lane]):
                    raise SpoolContractError("pool slot changed inside an episode")
                for label, field, value in sticky:
                    if np.any(value[tick, lane] != mutable[field][lane]):
                        raise SpoolContractError(f"{label} changed inside an episode")
            if reset[tick, lane]:
                mutable["open_start_sequence"][lane] = source_sequence
                mutable["open_start_tick"][lane] = tick
            if boundary:
                start_sequence = int(mutable["open_start_sequence"][lane])
                start_tick = int(mutable["open_start_tick"][lane])
                if start_sequence < 0 or start_tick < 0:
                    raise SpoolContractError(
                        "episode boundary has no authenticated start"
                    )
                completed.append(
                    {
                        "actor_turns": 2 * (current_step + 1),
                        "behavior_policy_id": [int(x) for x in policy[tick, lane]],
                        "behavior_route_id": [int(x) for x in route[tick, lane]],
                        "end_sequence": source_sequence,
                        "end_tick": tick,
                        "episode_sequence": current_sequence,
                        "generation_stratum_id": [
                            int(x) for x in stratum[tick, lane]
                        ],
                        "generation_matched_group_id": int(matched_group[tick, lane]),
                        "generation_matched_member": int(matched_member[tick, lane]),
                        "generation_focal_seat": int(focal_seat[tick, lane]),
                        "generation_provenance_id": int(provenance[tick, lane]),
                        "lane": lane,
                        "pool_slot": int(pool[tick, lane]),
                        "start_sequence": start_sequence,
                        "start_tick": start_tick,
                        "terminal_kind": (
                            "terminated" if terminated[tick, lane] else "truncated"
                        ),
                        "winner": int(winner[tick, lane]),
                    }
                )
                mutable["open_start_sequence"][lane] = -1
                mutable["open_start_tick"][lane] = -1
            mutable["initialized"][lane] = True
            mutable["episode_sequence"][lane] = current_sequence
            mutable["episode_step"][lane] = current_step
            mutable["boundary"][lane] = boundary
            mutable["pool_slot"][lane] = pool[tick, lane]
            mutable["behavior_policy_id"][lane] = policy[tick, lane]
            mutable["behavior_route_id"][lane] = route[tick, lane]
            mutable["generation_stratum_id"][lane] = stratum[tick, lane]
            mutable["generation_matched_group_id"][lane] = matched_group[tick, lane]
            mutable["generation_matched_member"][lane] = matched_member[tick, lane]
            mutable["generation_focal_seat"][lane] = focal_seat[tick, lane]
            mutable["generation_provenance_id"][lane] = provenance[tick, lane]
    tail = SpoolTail(**mutable)
    _validate_tail(tail, lanes=lanes)
    open_starts = tail.open_start_sequence[tail.open_start_sequence >= 0]
    ready = (
        source_sequence
        if open_starts.size == 0
        else int(open_starts.min()) - 1
    )
    return tail, completed, ready


def _metadata(contract: Mapping[str, Any], sequence: int) -> np.ndarray:
    return CF.metadata_array(
        {
            "contract_sha256": contract["contract_sha256"],
            "format": SPOOL_FORMAT,
            "sequence": sequence,
            "source_schema_sha256": contract["source_schema_sha256"],
            "version": SPOOL_VERSION,
        }
    )


def _payload(
    arrays: Mapping[str, Any], contract: Mapping[str, Any], sequence: int
) -> dict[str, np.ndarray]:
    _validate_source(arrays, contract)
    return {
        **{
            name: np.ascontiguousarray(np.asarray(value).copy())
            for name, value in arrays.items()
        },
        SOURCE_METADATA_MEMBER: _metadata(contract, sequence),
    }


def _decode_metadata(
    arrays: Mapping[str, Any], contract: Mapping[str, Any], sequence: int
) -> None:
    if SOURCE_METADATA_MEMBER not in arrays:
        raise SpoolContractError("raw source chunk lacks spool metadata")
    actual = CF.decode_metadata(np.asarray(arrays[SOURCE_METADATA_MEMBER]))
    expected = CF.decode_metadata(_metadata(contract, sequence))
    if actual != expected:
        raise SpoolContractError("raw source chunk metadata mismatch")


class CompleteEpisodeSpool:
    """Locked source queue with an exact complete-episode watermark."""

    def __init__(
        self,
        root: str | os.PathLike[str],
        contract: Mapping[str, Any],
        *,
        resume: bool,
    ) -> None:
        self.root = Path(root)
        self.contract = _validate_contract(contract)
        self.resume = resume
        self.lock_handle = None
        self.progress: dict[str, Any] | None = None
        self.tail: SpoolTail | None = None

    def __enter__(self) -> "CompleteEpisodeSpool":
        if self.resume:
            if not self.root.is_dir() or self.root.is_symlink():
                raise SpoolContractError(
                    "resume spool root must be a regular directory"
                )
        else:
            if self.root.exists() or self.root.is_symlink():
                raise SpoolContractError("new spool root must not already exist")
            self.root.mkdir(parents=True)
        self.lock_handle = open(self.root / LOCK_FILE, "a+b")
        try:
            fcntl.flock(
                self.lock_handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB
            )
            self._resume() if self.resume else self._create()
        except BaseException:
            if self.lock_handle is not None:
                try:
                    fcntl.flock(self.lock_handle.fileno(), fcntl.LOCK_UN)
                finally:
                    self.lock_handle.close()
                    self.lock_handle = None
            raise
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        if self.lock_handle is not None:
            fcntl.flock(self.lock_handle.fileno(), fcntl.LOCK_UN)
            self.lock_handle.close()
            self.lock_handle = None

    def _require_open(self) -> None:
        if self.progress is None or self.tail is None:
            raise SpoolContractError("spool is not open")

    @property
    def next_sequence(self) -> int:
        self._require_open()
        return len(self.progress["indexes"])

    @property
    def ready_through(self) -> int:
        self._require_open()
        return int(self.progress["ready_through"])

    @property
    def materialized_through(self) -> int:
        self._require_open()
        return len(self.progress["materializations"]) - 1

    def _create(self) -> None:
        (self.root / CHUNK_DIRECTORY).mkdir()
        (self.root / INDEX_DIRECTORY).mkdir()
        CF.write_json_atomic(self.root / RUN_FILE, self.contract, replace=False)
        self.tail = SpoolTail.empty(self.contract["lanes"])
        self.progress = {
            "complete_episodes": 0,
            "contract_sha256": self.contract["contract_sha256"],
            "format": SPOOL_FORMAT,
            "indexes": [],
            "last_index_sha256": None,
            "materializations": [],
            "ready_through": -1,
            "tail": _tail_to_json(self.tail),
            "version": SPOOL_VERSION,
        }
        CF.write_json_atomic(
            self.root / PROGRESS_FILE, self.progress, replace=False
        )
        self._guard_root()

    def _guard_root(self) -> None:
        allowed = {
            LOCK_FILE,
            RUN_FILE,
            PROGRESS_FILE,
            CHUNK_DIRECTORY,
            INDEX_DIRECTORY,
        }
        unknown = sorted(
            path.name for path in self.root.iterdir() if path.name not in allowed
        )
        if unknown:
            raise SpoolContractError(f"unknown spool-root members: {unknown}")

    def _resume(self) -> None:
        self._guard_root()
        persisted = _validate_contract(CF.load_json(self.root / RUN_FILE))
        if persisted != self.contract:
            raise SpoolContractError(
                "resume contract differs from persisted spool run"
            )
        progress = CF.load_json(self.root / PROGRESS_FILE)
        expected = {
            "complete_episodes",
            "contract_sha256",
            "format",
            "indexes",
            "last_index_sha256",
            "materializations",
            "ready_through",
            "tail",
            "version",
        }
        if not isinstance(progress, dict) or set(progress) != expected:
            raise SpoolContractError("spool progress fields mismatch")
        if (
            progress["format"] != SPOOL_FORMAT
            or progress["version"] != SPOOL_VERSION
            or progress["contract_sha256"]
            != self.contract["contract_sha256"]
            or not isinstance(progress["indexes"], list)
            or not isinstance(progress["materializations"], list)
            or type(progress["complete_episodes"]) is not int
            or progress["complete_episodes"] < 0
            or type(progress["ready_through"]) is not int
        ):
            raise SpoolContractError("spool progress run identity mismatch")
        self.progress = progress
        self.tail = _tail_from_json(
            progress["tail"], self.contract["lanes"]
        )
        self._authenticate_progress()
        self._recover_uncommitted()
        self._clean_acknowledged_chunks()
        self._guard_inventory()

    def _chunk_path(self, sequence: int) -> Path:
        return self.root / CHUNK_DIRECTORY / chunk_name(sequence)

    def _index_path(self, sequence: int) -> Path:
        return self.root / INDEX_DIRECTORY / index_name(sequence)

    def _load_index(
        self, sequence: int, *, expected_sha256: str | None = None
    ) -> dict[str, Any]:
        path = self._index_path(sequence)
        if expected_sha256 is not None and CF.file_sha256(path) != expected_sha256:
            raise SpoolContractError(
                f"raw source index hash mismatch: {sequence}"
            )
        descriptor = CF.load_json(path)
        expected = {
            "chunk",
            "complete_episodes",
            "contract_sha256",
            "format",
            "index",
            "previous_index_sha256",
            "ready_through",
            "tail",
            "version",
        }
        if not isinstance(descriptor, dict) or set(descriptor) != expected:
            raise SpoolContractError(
                f"raw source index {sequence} fields mismatch"
            )
        if (
            descriptor["format"] != SPOOL_FORMAT
            or descriptor["version"] != SPOOL_VERSION
            or descriptor["contract_sha256"]
            != self.contract["contract_sha256"]
            or descriptor["index"] != sequence
            or not isinstance(descriptor["complete_episodes"], list)
            or type(descriptor["ready_through"]) is not int
        ):
            raise SpoolContractError(
                f"raw source index {sequence} identity mismatch"
            )
        return descriptor

    def _authenticate_progress(self) -> None:
        self._require_open()
        previous_sha: str | None = None
        completed = 0
        expected_tail = _tail_to_json(
            SpoolTail.empty(self.contract["lanes"])
        )
        for sequence, entry in enumerate(self.progress["indexes"]):
            expected_entry = {
                "chunk_payload_sha256",
                "chunk_sha256",
                "complete_episodes",
                "index_sha256",
                "ready_through",
                "sequence",
            }
            if not isinstance(entry, dict) or set(entry) != expected_entry:
                raise SpoolContractError(
                    f"progress index entry {sequence} fields mismatch"
                )
            if entry["sequence"] != sequence:
                raise SpoolContractError(
                    "progress raw source indexes are not consecutive"
                )
            descriptor = self._load_index(
                sequence, expected_sha256=entry["index_sha256"]
            )
            if descriptor["previous_index_sha256"] != previous_sha:
                raise SpoolContractError("raw source index hash chain is broken")
            if (
                descriptor["chunk"]["sha256"] != entry["chunk_sha256"]
                or descriptor["chunk"]["payload_sha256"]
                != entry["chunk_payload_sha256"]
                or descriptor["ready_through"] != entry["ready_through"]
                or len(descriptor["complete_episodes"])
                != entry["complete_episodes"]
            ):
                raise SpoolContractError(
                    "progress/index raw source binding mismatch"
                )
            completed += len(descriptor["complete_episodes"])
            expected_tail = descriptor["tail"]
            if sequence > self.materialized_through:
                path = self._chunk_path(sequence)
                if not path.is_file() or path.is_symlink():
                    raise SpoolContractError(
                        f"retained raw source chunk is missing: {sequence}"
                    )
                if CF.file_sha256(path) != entry["chunk_sha256"]:
                    raise SpoolContractError(
                        f"retained raw source chunk hash mismatch: {sequence}"
                    )
            previous_sha = entry["index_sha256"]
        if self.progress["last_index_sha256"] != previous_sha:
            raise SpoolContractError("spool progress last-index hash mismatch")
        if self.progress["tail"] != expected_tail:
            raise SpoolContractError(
                "spool progress tail differs from the authenticated index chain"
            )
        if self.progress["complete_episodes"] != completed:
            raise SpoolContractError(
                "spool complete-episode ledger mismatch"
            )
        expected_ready = (
            -1
            if not self.progress["indexes"]
            else self.progress["indexes"][-1]["ready_through"]
        )
        if self.progress["ready_through"] != expected_ready:
            raise SpoolContractError("spool ready watermark mismatch")
        for sequence, item in enumerate(self.progress["materializations"]):
            if (
                not isinstance(item, dict)
                or set(item) != {"production_pair_sha256", "sequence"}
                or item["sequence"] != sequence
            ):
                raise SpoolContractError(
                    "spool materialization ledger is not consecutive"
                )
            _require_sha(
                item["production_pair_sha256"], "production_pair_sha256"
            )
        if self.materialized_through > self.ready_through:
            raise SpoolContractError(
                "spool materialization exceeds its ready watermark"
            )

    def _descriptor_for(
        self,
        sequence: int,
        attestation: Mapping[str, Any],
        arrays: Mapping[str, Any],
    ) -> tuple[dict[str, Any], SpoolTail]:
        self._require_open()
        tail, completed, ready = _advance_tail(
            arrays,
            self.tail,
            source_sequence=sequence,
            contract=self.contract,
        )
        return self._descriptor_from_transition(
            sequence,
            attestation,
            tail,
            completed=completed,
            ready=ready,
        ), tail

    def _descriptor_from_transition(
        self,
        sequence: int,
        attestation: Mapping[str, Any],
        tail: SpoolTail,
        *,
        completed: list[dict[str, Any]],
        ready: int,
    ) -> dict[str, Any]:
        self._require_open()
        return {
            "chunk": {
                **dict(attestation),
                "path": f"{CHUNK_DIRECTORY}/{chunk_name(sequence)}",
            },
            "complete_episodes": completed,
            "contract_sha256": self.contract["contract_sha256"],
            "format": SPOOL_FORMAT,
            "index": sequence,
            "previous_index_sha256": self.progress[
                "last_index_sha256"
            ],
            "ready_through": ready,
            "tail": _tail_to_json(tail),
            "version": SPOOL_VERSION,
        }

    def _commit_index(
        self,
        descriptor: Mapping[str, Any],
        tail: SpoolTail,
        *,
        index_sha256: str,
    ) -> dict[str, Any]:
        self._require_open()
        sequence = self.next_sequence
        completed = len(descriptor["complete_episodes"])
        entry = {
            "chunk_payload_sha256": descriptor["chunk"]["payload_sha256"],
            "chunk_sha256": descriptor["chunk"]["sha256"],
            "complete_episodes": completed,
            "index_sha256": index_sha256,
            "ready_through": descriptor["ready_through"],
            "sequence": sequence,
        }
        self.progress = {
            **self.progress,
            "complete_episodes": (
                self.progress["complete_episodes"] + completed
            ),
            "indexes": [*self.progress["indexes"], entry],
            "last_index_sha256": index_sha256,
            "ready_through": descriptor["ready_through"],
            "tail": _tail_to_json(tail),
        }
        CF.write_json_atomic(self.root / PROGRESS_FILE, self.progress)
        self.tail = tail
        return entry

    def _recover_uncommitted(self) -> None:
        self._require_open()
        while True:
            sequence = self.next_sequence
            chunk_path = self._chunk_path(sequence)
            index_path = self._index_path(sequence)
            chunk_exists = chunk_path.exists() or chunk_path.is_symlink()
            index_exists = index_path.exists() or index_path.is_symlink()
            if not chunk_exists and not index_exists:
                return
            if not chunk_path.is_file() or chunk_path.is_symlink():
                raise SpoolContractError(
                    "uncommitted raw chunk is missing or unsafe"
                )
            packed = CF.load_archive(chunk_path)
            _decode_metadata(packed, self.contract, sequence)
            arrays = {
                name: value
                for name, value in packed.items()
                if name != SOURCE_METADATA_MEMBER
            }
            attestation = {
                "bytes": chunk_path.stat().st_size,
                "path": chunk_path.name,
                "payload_sha256": CF.array_payload_sha256(packed),
                "sha256": CF.file_sha256(chunk_path),
            }
            expected, tail = self._descriptor_for(
                sequence, attestation, arrays
            )
            if index_exists:
                descriptor = self._load_index(sequence)
                if descriptor != expected:
                    raise SpoolContractError(
                        "uncommitted raw index differs from its chunk"
                    )
                index_sha = CF.file_sha256(index_path)
            else:
                index_sha = CF.write_json_atomic(
                    index_path, expected, replace=False
                )
            self._commit_index(expected, tail, index_sha256=index_sha)

    def _clean_acknowledged_chunks(self) -> None:
        self._require_open()
        for sequence in range(self.materialized_through + 1):
            path = self._chunk_path(sequence)
            if not path.exists() and not path.is_symlink():
                continue
            if not path.is_file() or path.is_symlink():
                raise SpoolContractError(
                    f"acknowledged raw chunk is unsafe: {path}"
                )
            expected = self.progress["indexes"][sequence]["chunk_sha256"]
            if CF.file_sha256(path) != expected:
                raise SpoolContractError(
                    f"acknowledged raw chunk hash mismatch: {sequence}"
                )
            path.unlink()
        CF._fsync_directory(self.root / CHUNK_DIRECTORY)

    def _guard_inventory(self) -> None:
        self._require_open()
        indexes = list((self.root / INDEX_DIRECTORY).iterdir())
        chunks = list((self.root / CHUNK_DIRECTORY).iterdir())
        if not all(path.is_file() and not path.is_symlink() for path in indexes):
            raise SpoolContractError(
                "raw source index inventory contains an unsafe member"
            )
        if not all(path.is_file() and not path.is_symlink() for path in chunks):
            raise SpoolContractError(
                "raw source chunk inventory contains an unsafe member"
            )
        expected_indexes = {
            index_name(sequence) for sequence in range(self.next_sequence)
        }
        expected_chunks = {
            chunk_name(sequence)
            for sequence in range(
                self.materialized_through + 1, self.next_sequence
            )
        }
        if {path.name for path in indexes} != expected_indexes:
            raise SpoolContractError(
                "unexpected raw source index inventory"
            )
        if {path.name for path in chunks} != expected_chunks:
            raise SpoolContractError(
                "unexpected raw source chunk inventory"
            )

    def append_chunk(
        self, sequence: int, arrays: Mapping[str, Any]
    ) -> dict[str, Any]:
        """Persist and index the next producer chunk.

        Repeating an already committed sequence is idempotent only when its
        canonical payload is identical.
        """

        self._require_open()
        if type(sequence) is not int or sequence < 0:
            raise SpoolContractError(
                "raw source sequence must be nonnegative"
            )
        packed = _payload(arrays, self.contract, sequence)
        if sequence < self.next_sequence:
            descriptor = self.index_descriptor(sequence)
            if (
                CF.array_payload_sha256(packed)
                != descriptor["chunk"]["payload_sha256"]
            ):
                raise SpoolContractError(
                    "repeated raw source sequence has different payload"
                )
            return self.progress["indexes"][sequence]
        if sequence != self.next_sequence:
            raise SpoolContractError(
                "raw source chunks must be appended consecutively"
            )
        # Fail before writing any bytes when chronology/provenance is invalid.
        tail, completed, ready = _advance_tail(
            arrays,
            self.tail,
            source_sequence=sequence,
            contract=self.contract,
        )
        attestation = CF.write_archive_atomic(
            self._chunk_path(sequence), packed, compress=False
        )
        descriptor = self._descriptor_from_transition(
            sequence,
            attestation,
            tail,
            completed=completed,
            ready=ready,
        )
        index_sha = CF.write_json_atomic(
            self._index_path(sequence), descriptor, replace=False
        )
        entry = self._commit_index(
            descriptor, tail, index_sha256=index_sha
        )
        self._guard_inventory()
        return entry

    def index_descriptor(self, sequence: int) -> dict[str, Any]:
        self._require_open()
        if (
            type(sequence) is not int
            or not 0 <= sequence < self.next_sequence
        ):
            raise SpoolContractError(
                "raw source index is outside committed progress"
            )
        return self._load_index(
            sequence,
            expected_sha256=self.progress["indexes"][sequence][
                "index_sha256"
            ],
        )

    def load_chunk(self, sequence: int) -> dict[str, np.ndarray]:
        self._require_open()
        if (
            type(sequence) is not int
            or not 0 <= sequence < self.next_sequence
        ):
            raise SpoolContractError(
                "raw source chunk is outside committed progress"
            )
        if sequence <= self.materialized_through:
            raise SpoolContractError(
                "raw source chunk was already materialized and released"
            )
        entry = self.progress["indexes"][sequence]
        packed = CF.load_archive(
            self._chunk_path(sequence),
            expected_sha256=entry["chunk_sha256"],
        )
        _decode_metadata(packed, self.contract, sequence)
        return {
            name: value
            for name, value in packed.items()
            if name != SOURCE_METADATA_MEMBER
        }

    def complete_window_sequences(self, sequence: int) -> tuple[int, ...]:
        """Return all source chunks needed to finish episodes in one chunk."""

        self._require_open()
        if (
            sequence <= self.materialized_through
            or not 0 <= sequence <= self.ready_through
        ):
            raise SpoolContractError(
                "source chunk is not available at the ready watermark"
            )
        current = self.load_chunk(sequence)
        wanted = {
            (lane, int(episode_sequence))
            for lane in range(self.contract["lanes"])
            for episode_sequence in np.unique(
                current["episode_sequence"][:, lane]
            )
        }
        observed: set[tuple[int, int]] = set()
        dependencies: list[int] = []
        cursor = sequence
        while wanted - observed:
            if cursor >= self.next_sequence:
                raise SpoolContractError(
                    "ready watermark lacks a complete episode suffix"
                )
            arrays = self.load_chunk(cursor)
            dependencies.append(cursor)
            boundary = np.asarray(arrays["terminated"], dtype=bool) | np.asarray(
                arrays["truncated"], dtype=bool
            )
            for tick, lane in np.argwhere(boundary):
                key = (
                    int(lane),
                    int(arrays["episode_sequence"][tick, lane]),
                )
                if key in wanted:
                    observed.add(key)
            cursor += 1
        return tuple(dependencies)

    def source_window_sha256(self, sequence: int) -> str:
        dependencies = self.complete_window_sequences(sequence)
        descriptor = {
            "chunks": [
                {
                    "sequence": item,
                    "sha256": self.progress["indexes"][item]["chunk_sha256"],
                }
                for item in dependencies
            ],
            "spool_contract_sha256": self.contract["contract_sha256"],
            "target_sequence": sequence,
        }
        return CF.sha256_bytes(
            WINDOW_DOMAIN + CF.canonical_json(descriptor)
        )

    def capture_labels(self, sequence: int) -> dict[str, np.ndarray]:
        """Compute capture4/8/16/32 with authenticated future context."""

        dependencies = self.complete_window_sequences(sequence)
        current = self.load_chunk(sequence)
        names = (
            "episode_sequence",
            "winner",
            "terminated",
            "truncated",
        )
        parts: dict[str, list[np.ndarray]] = {name: [] for name in names}
        remaining = max(L.CAPTURE_HORIZONS) - 1
        for dependency in dependencies[1:]:
            if remaining <= 0:
                break
            arrays = self.load_chunk(dependency)
            take = min(remaining, arrays["episode_sequence"].shape[0])
            for name in names:
                parts[name].append(np.asarray(arrays[name])[:take])
            remaining -= take
        future = {
            name: (
                np.concatenate(values, axis=0)
                if values
                else np.zeros(
                    (0, self.contract["lanes"]),
                    dtype=np.asarray(current[name]).dtype,
                )
            )
            for name, values in parts.items()
        }
        try:
            labels = L.capture_horizon_labels(
                current["episode_sequence"],
                current["winner"],
                current["terminated"],
                current["truncated"],
                future=future,
            )
        except L.LabelContractError as error:
            raise SpoolContractError(str(error)) from error
        for horizon in L.CAPTURE_HORIZONS:
            if np.any(labels[f"capture_within_{horizon}_valid"] != 1):
                raise SpoolContractError(
                    "ready chunk still has incomplete capture lookahead"
                )
        return labels

    def acknowledge_materialized(
        self, sequence: int, *, production_pair_sha256: str
    ) -> None:
        """Release one consecutive raw chunk after its output pair is durable."""

        self._require_open()
        if sequence != self.materialized_through + 1:
            raise SpoolContractError(
                "raw materialization acknowledgements must be consecutive"
            )
        if sequence > self.ready_through or sequence >= self.next_sequence:
            raise SpoolContractError(
                "cannot acknowledge a raw chunk before it is ready"
            )
        pair_sha = _require_sha(
            production_pair_sha256, "production_pair_sha256"
        )
        self.progress = {
            **self.progress,
            "materializations": [
                *self.progress["materializations"],
                {
                    "production_pair_sha256": pair_sha,
                    "sequence": sequence,
                },
            ],
        }
        # Progress precedes deletion.  Resume verifies and removes an
        # authenticated stale raw chunk left by a crash at this boundary.
        CF.write_json_atomic(self.root / PROGRESS_FILE, self.progress)
        self._clean_acknowledged_chunks()
        self._guard_inventory()
