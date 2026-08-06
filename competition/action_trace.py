"""Compact action-trace hashes and lazy Stage 12 diagnostic sidecars."""

from __future__ import annotations

import hashlib
import json
import numbers
import os
import stat
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence


ACTION_TRACE_CONTRACT = "stage12_joint_wire_action_sha256_v1"
ACTION_TRACE_SUMMARY_CONTRACT = "stage12_ordered_action_trace_sha256_v1"
ACTION_TRACE_SIDECAR_FORMAT = "generals-bots.stage12-action-traces-jsonl"
ACTION_TRACE_SIDECAR_VERSION = 1
ACTION_WIDTH = 5
PLAYER_COUNT = 2
_MAX_ENTRY_BYTES = 1024 * 1024
_RUNNERS = ("jax", "cpp")


def _canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("ascii")


def _clean_string(value: Any, context: str) -> str:
    if type(value) is not str or not value or value.strip() != value:
        raise ValueError(f"{context} must be a nonempty clean string")
    return value


def _sha256(value: Any, context: str) -> str:
    if (
        type(value) is not str
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{context} must be a lowercase SHA-256 digest")
    return value


def _exact_fields(value: Any, fields: set[str], context: str) -> dict[str, Any]:
    if type(value) is not dict or set(value) != fields:
        raise ValueError(f"{context} fields mismatch")
    return value


def joint_action_sha256(actions: Sequence[Sequence[int]]) -> str:
    """Hash one ordered two-player wire action without platform-dependent bytes."""

    if len(actions) != PLAYER_COUNT:
        raise ValueError(f"joint action must contain exactly {PLAYER_COUNT} actions")
    normalized: list[list[int]] = []
    for seat, action in enumerate(actions):
        if len(action) != ACTION_WIDTH:
            raise ValueError(
                f"seat {seat} action must contain exactly {ACTION_WIDTH} integers"
            )
        row: list[int] = []
        for field in action:
            if isinstance(field, bool) or not isinstance(field, numbers.Integral):
                raise TypeError("wire action fields must be integers")
            row.append(int(field))
        # Ignored pass payload fields must not create a false cross-runtime
        # divergence when one implementation has already canonicalized them.
        if row[0] == 1:
            row = [1, 0, 0, 0, 0]
        normalized.append(row)
    return hashlib.sha256(
        _canonical_json_bytes(
            {"contract": ACTION_TRACE_CONTRACT, "actions": normalized}
        )
    ).hexdigest()


def action_trace_sha256(action_digests: Sequence[str]) -> str:
    """Hash an ordered turn-digest stream, including its exact length."""

    if isinstance(action_digests, (str, bytes)):
        raise TypeError("action trace must be a sequence of SHA-256 digests")
    count = len(action_digests)
    if count > 0xFFFFFFFF:
        raise ValueError("action trace is too long")
    digest = hashlib.sha256()
    digest.update(ACTION_TRACE_SUMMARY_CONTRACT.encode("ascii"))
    digest.update(b"\0")
    digest.update(count.to_bytes(4, "big"))
    for index, value in enumerate(action_digests):
        digest.update(bytes.fromhex(_sha256(value, f"action digest {index}")))
    return digest.hexdigest()


@dataclass(frozen=True)
class ActionTraceEntry:
    """One detailed trace row kept outside the compact evaluation report."""

    candidate_id: str
    runner: str
    board_key: str
    opponent_id: str
    candidate_seat: int
    action_digests: tuple[str, ...]
    _trace_sha256: str = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "candidate_id", _clean_string(self.candidate_id, "candidate_id")
        )
        if self.runner not in _RUNNERS:
            raise ValueError(f"runner must be one of {_RUNNERS}")
        object.__setattr__(
            self, "board_key", _clean_string(self.board_key, "board_key")
        )
        object.__setattr__(
            self, "opponent_id", _clean_string(self.opponent_id, "opponent_id")
        )
        if type(self.candidate_seat) is not int or self.candidate_seat not in (0, 1):
            raise ValueError("candidate_seat must be 0 or 1")
        if type(self.action_digests) is not tuple:
            raise TypeError("action_digests must be a tuple")
        if not self.action_digests:
            raise ValueError("sidecar action trace must contain at least one turn")
        if len(self.action_digests) > 1200:
            raise ValueError("sidecar action trace exceeds the 1200-turn horizon")
        for index, digest in enumerate(self.action_digests):
            _sha256(digest, f"action_digests[{index}]")
        object.__setattr__(
            self, "_trace_sha256", action_trace_sha256(self.action_digests)
        )

    @property
    def turns(self) -> int:
        return len(self.action_digests)

    @property
    def action_trace_sha256(self) -> str:
        return self._trace_sha256

    @property
    def storage_key(self) -> tuple[str, str, str, str, int]:
        return (
            self.candidate_id,
            self.runner,
            self.board_key,
            self.opponent_id,
            self.candidate_seat,
        )

    @property
    def case_key(self) -> tuple[str, str, int]:
        return self.board_key, self.opponent_id, self.candidate_seat

    def index_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "runner": self.runner,
            "board_key": self.board_key,
            "opponent_id": self.opponent_id,
            "candidate_seat": self.candidate_seat,
            "turns": self.turns,
            "action_trace_sha256": self.action_trace_sha256,
        }

    def to_dict(self) -> dict[str, Any]:
        return {**self.index_dict(), "action_digests": list(self.action_digests)}

    @classmethod
    def from_dict(cls, value: Any) -> "ActionTraceEntry":
        value = _exact_fields(
            value,
            {
                "candidate_id",
                "runner",
                "board_key",
                "opponent_id",
                "candidate_seat",
                "turns",
                "action_trace_sha256",
                "action_digests",
            },
            "action-trace entry",
        )
        if type(value["action_digests"]) is not list:
            raise TypeError("action-trace entry action_digests must be an array")
        entry = cls(
            value["candidate_id"],
            value["runner"],
            value["board_key"],
            value["opponent_id"],
            value["candidate_seat"],
            tuple(value["action_digests"]),
        )
        if type(value["turns"]) is not int or value["turns"] != entry.turns:
            raise ValueError("action-trace entry turn count mismatch")
        if value["action_trace_sha256"] != entry.action_trace_sha256:
            raise ValueError("action-trace entry aggregate SHA-256 mismatch")
        return entry


def action_trace_entry_from_record(record: Any) -> ActionTraceEntry:
    """Copy the small common game-record interface into a sidecar entry."""

    return ActionTraceEntry(
        record.candidate_id,
        record.runner,
        record.board_key,
        record.opponent_id,
        record.candidate_seat,
        record.action_digests,
    )


def action_trace_index_sha256(entries: Iterable[ActionTraceEntry]) -> str:
    return _action_trace_index_rows_sha256(
        entry.index_dict() for entry in entries
    )


def action_trace_record_index_sha256(records: Iterable[Any]) -> str:
    """Hash compact game rows using the exact sidecar index projection."""

    return _action_trace_index_rows_sha256(
        {
            "candidate_id": record.candidate_id,
            "runner": record.runner,
            "board_key": record.board_key,
            "opponent_id": record.opponent_id,
            "candidate_seat": record.candidate_seat,
            "turns": record.turns,
            "action_trace_sha256": record.action_trace_sha256,
        }
        for record in records
    )


def _action_trace_index_rows_sha256(rows: Iterable[Mapping[str, Any]]) -> str:
    ordered = sorted(
        (dict(row) for row in rows),
        key=lambda row: (
            row["candidate_id"],
            row["runner"],
            row["board_key"],
            row["opponent_id"],
            row["candidate_seat"],
        ),
    )
    return hashlib.sha256(_canonical_json_bytes(ordered)).hexdigest()


def validate_action_trace_sidecar_descriptor(value: Any) -> dict[str, Any]:
    descriptor = _exact_fields(
        value,
        {
            "format",
            "version",
            "path",
            "nbytes",
            "sha256",
            "record_count",
            "index_sha256",
        },
        "action-trace sidecar descriptor",
    )
    if (
        type(descriptor["format"]) is not str
        or descriptor["format"] != ACTION_TRACE_SIDECAR_FORMAT
    ):
        raise ValueError("action-trace sidecar format mismatch")
    if (
        type(descriptor["version"]) is not int
        or descriptor["version"] != ACTION_TRACE_SIDECAR_VERSION
    ):
        raise ValueError("action-trace sidecar version mismatch")
    path = Path(_clean_string(descriptor["path"], "action-trace sidecar path"))
    if not path.is_absolute():
        raise ValueError("action-trace sidecar path must be absolute")
    for field in ("nbytes", "record_count"):
        if type(descriptor[field]) is not int or descriptor[field] < 0:
            raise ValueError(f"action-trace sidecar {field} must be nonnegative")
    _sha256(descriptor["sha256"], "action-trace sidecar sha256")
    _sha256(descriptor["index_sha256"], "action-trace sidecar index_sha256")
    return dict(descriptor)


class ActionTraceSidecarWriter:
    """Stream traces atomically while retaining only a compact in-memory index."""

    def __init__(self, path: str | os.PathLike[str]):
        self.path = Path(path)
        if self.path.is_symlink() or self.path.exists():
            raise FileExistsError(
                "action-trace sidecar output already exists; choose a fresh path"
            )
        self.path.parent.mkdir(parents=True, exist_ok=True)
        handle = tempfile.NamedTemporaryFile(
            mode="wb",
            dir=self.path.parent,
            prefix=f".{self.path.name}.",
            suffix=".tmp",
            delete=False,
        )
        self._handle = handle
        self._temporary = Path(handle.name)
        self._hash = hashlib.sha256()
        self._nbytes = 0
        self._keys: set[tuple[str, str, str, str, int]] = set()
        self._index_rows: list[dict[str, Any]] = []
        self._descriptor: dict[str, Any] | None = None
        self._write_line(
            {
                "format": ACTION_TRACE_SIDECAR_FORMAT,
                "version": ACTION_TRACE_SIDECAR_VERSION,
            }
        )

    def _write_line(self, value: Any) -> None:
        payload = _canonical_json_bytes(value) + b"\n"
        self._handle.write(payload)
        self._hash.update(payload)
        self._nbytes += len(payload)

    def write(self, entry: ActionTraceEntry) -> None:
        if self._descriptor is not None or self._handle.closed:
            raise RuntimeError("action-trace sidecar writer is closed")
        if not isinstance(entry, ActionTraceEntry):
            raise TypeError("sidecar writer requires ActionTraceEntry values")
        if entry.storage_key in self._keys:
            raise ValueError(f"duplicate action-trace entry: {entry.storage_key}")
        self._keys.add(entry.storage_key)
        self._index_rows.append(entry.index_dict())
        self._write_line(entry.to_dict())

    def write_record(self, record: Any) -> None:
        self.write(action_trace_entry_from_record(record))

    def close(self) -> dict[str, Any]:
        if self._descriptor is not None:
            return dict(self._descriptor)
        if self._handle.closed:
            raise RuntimeError("action-trace sidecar writer was aborted")
        try:
            self._handle.flush()
            os.fsync(self._handle.fileno())
            self._handle.close()
            try:
                os.link(self._temporary, self.path, follow_symlinks=False)
            except FileExistsError as error:
                raise FileExistsError(
                    "action-trace sidecar output appeared during evaluation; "
                    "choose a fresh path"
                ) from error
            self._temporary.unlink()
            directory = os.open(self.path.parent, os.O_RDONLY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
        except BaseException:
            self._handle.close()
            if self._temporary.exists():
                self._temporary.unlink()
            raise
        self._descriptor = {
            "format": ACTION_TRACE_SIDECAR_FORMAT,
            "version": ACTION_TRACE_SIDECAR_VERSION,
            "path": os.fspath(self.path.resolve()),
            "nbytes": self._nbytes,
            "sha256": self._hash.hexdigest(),
            "record_count": len(self._index_rows),
            "index_sha256": _action_trace_index_rows_sha256(self._index_rows),
        }
        self._index_rows.clear()
        return dict(self._descriptor)

    @property
    def descriptor(self) -> dict[str, Any]:
        if self._descriptor is None:
            raise RuntimeError("action-trace sidecar is not published")
        return dict(self._descriptor)

    def __enter__(self) -> "ActionTraceSidecarWriter":
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        if exc_type is None:
            self.close()
            return
        self._handle.close()
        if self._temporary.exists():
            self._temporary.unlink()


def _reject_constant(token: str):
    raise ValueError(f"invalid JSON numeric constant {token}")


def _reject_duplicates(pairs):
    value = {}
    for key, item in pairs:
        if key in value:
            raise ValueError(f"duplicate JSON key {key!r}")
        value[key] = item
    return value


def _parse_line(payload: bytes, context: str) -> Any:
    if not payload.endswith(b"\n"):
        raise ValueError(f"{context} must end with a newline")
    try:
        value = json.loads(
            payload[:-1].decode("utf-8"),
            parse_constant=_reject_constant,
            object_pairs_hook=_reject_duplicates,
        )
    except (UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"invalid {context} JSON") from error
    if payload != _canonical_json_bytes(value) + b"\n":
        raise ValueError(f"{context} must use canonical JSON encoding")
    return value


def scan_action_trace_sidecar(
    descriptor: Mapping[str, Any],
    entry_sink: Callable[[ActionTraceEntry], None],
    *,
    case_keys: Iterable[tuple[str, str, int]] | None = None,
    runner: str | None = None,
    candidate_id: str | None = None,
) -> int:
    """Verify one complete sidecar while visiting requested rows immediately."""

    descriptor = validate_action_trace_sidecar_descriptor(dict(descriptor))
    if not callable(entry_sink):
        raise TypeError("action-trace entry sink must be callable")
    if runner is not None and runner not in _RUNNERS:
        raise ValueError(f"runner must be one of {_RUNNERS}")
    if candidate_id is not None:
        candidate_id = _clean_string(candidate_id, "candidate_id filter")
    targets = None if case_keys is None else set(case_keys)
    if targets is not None:
        for key in targets:
            if (
                type(key) is not tuple
                or len(key) != 3
                or type(key[0]) is not str
                or type(key[1]) is not str
                or type(key[2]) is not int
                or key[2] not in (0, 1)
            ):
                raise ValueError("action-trace target case keys are invalid")
    path = Path(descriptor["path"])
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    file_descriptor = os.open(path, flags)
    selected_count = 0
    index_rows: list[dict[str, Any]] = []
    keys: set[tuple[str, str, str, str, int]] = set()
    digest = hashlib.sha256()
    nbytes = 0
    try:
        before = os.fstat(file_descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise ValueError("action-trace sidecar must be a regular file")
        with os.fdopen(file_descriptor, "rb", closefd=False) as handle:
            header = handle.readline(_MAX_ENTRY_BYTES + 1)
            if not header or len(header) > _MAX_ENTRY_BYTES:
                raise ValueError("action-trace sidecar header is missing or oversized")
            digest.update(header)
            nbytes += len(header)
            parsed_header = _exact_fields(
                _parse_line(header, "action-trace sidecar header"),
                {"format", "version"},
                "action-trace sidecar header",
            )
            if (
                type(parsed_header["format"]) is not str
                or parsed_header["format"] != ACTION_TRACE_SIDECAR_FORMAT
                or type(parsed_header["version"]) is not int
                or parsed_header["version"] != ACTION_TRACE_SIDECAR_VERSION
            ):
                raise ValueError("action-trace sidecar header mismatch")
            while True:
                line = handle.readline(_MAX_ENTRY_BYTES + 1)
                if not line:
                    break
                if len(line) > _MAX_ENTRY_BYTES:
                    raise ValueError("action-trace sidecar entry is oversized")
                digest.update(line)
                nbytes += len(line)
                entry = ActionTraceEntry.from_dict(
                    _parse_line(line, "action-trace sidecar entry")
                )
                if entry.storage_key in keys:
                    raise ValueError(
                        f"duplicate action-trace sidecar entry: {entry.storage_key}"
                    )
                keys.add(entry.storage_key)
                index_rows.append(entry.index_dict())
                if (
                    (targets is None or entry.case_key in targets)
                    and (runner is None or entry.runner == runner)
                    and (candidate_id is None or entry.candidate_id == candidate_id)
                ):
                    entry_sink(entry)
                    selected_count += 1
        after = os.fstat(file_descriptor)
    finally:
        os.close(file_descriptor)
    if (
        before.st_dev,
        before.st_ino,
        before.st_size,
        before.st_mtime_ns,
    ) != (
        after.st_dev,
        after.st_ino,
        after.st_size,
        after.st_mtime_ns,
    ):
        raise ValueError("action-trace sidecar changed while reading")
    if nbytes != descriptor["nbytes"] or before.st_size != descriptor["nbytes"]:
        raise ValueError("action-trace sidecar byte count mismatch")
    if digest.hexdigest() != descriptor["sha256"]:
        raise ValueError("action-trace sidecar file SHA-256 mismatch")
    if len(index_rows) != descriptor["record_count"]:
        raise ValueError("action-trace sidecar record count mismatch")
    if _action_trace_index_rows_sha256(index_rows) != descriptor["index_sha256"]:
        raise ValueError("action-trace sidecar index SHA-256 mismatch")
    return selected_count


def read_action_trace_sidecar(
    descriptor: Mapping[str, Any],
    *,
    case_keys: Iterable[tuple[str, str, int]] | None = None,
    runner: str | None = None,
    candidate_id: str | None = None,
) -> tuple[ActionTraceEntry, ...]:
    """Verify the complete sidecar and return only requested diagnostic rows."""

    selected: list[ActionTraceEntry] = []
    scan_action_trace_sidecar(
        descriptor,
        selected.append,
        case_keys=case_keys,
        runner=runner,
        candidate_id=candidate_id,
    )
    return tuple(sorted(selected, key=lambda entry: entry.storage_key))


def localize_action_trace_mismatches(
    jax_entries: Iterable[ActionTraceEntry],
    cpp_entries: Iterable[ActionTraceEntry],
) -> tuple[dict[str, Any], ...]:
    """Return compact first-divergence diagnostics for paired trace rows."""

    jax_rows = tuple(jax_entries)
    cpp_rows = tuple(cpp_entries)
    jax = {entry.case_key: entry for entry in jax_rows}
    cpp = {entry.case_key: entry for entry in cpp_rows}
    if len(jax) != len(jax_rows) or len(cpp) != len(cpp_rows):
        raise ValueError("duplicate action-trace localization case key")
    if set(jax) != set(cpp):
        raise ValueError("JAX and C++ localization trace keys differ")
    diagnostics = []
    for key in sorted(jax):
        left = jax[key]
        right = cpp[key]
        if left.candidate_id != right.candidate_id:
            raise ValueError("JAX and C++ trace candidates differ")
        if left.runner != "jax" or right.runner != "cpp":
            raise ValueError("localization requires JAX and C++ trace rows")
        if left.action_trace_sha256 == right.action_trace_sha256:
            continue
        first = next(
            (
                index
                for index, (jax_digest, cpp_digest) in enumerate(
                    zip(left.action_digests, right.action_digests, strict=False)
                )
                if jax_digest != cpp_digest
            ),
            min(left.turns, right.turns),
        )
        action_difference = first < min(left.turns, right.turns)
        diagnostics.append(
            {
                "board_key": key[0],
                "opponent_id": key[1],
                "candidate_seat": key[2],
                "reason": (
                    "action_mismatch"
                    if action_difference
                    else "action_trace_length_mismatch"
                ),
                "first_divergent_turn": first,
                "jax_action_sha256": (
                    left.action_digests[first] if first < left.turns else None
                ),
                "cpp_action_sha256": (
                    right.action_digests[first] if first < right.turns else None
                ),
                "jax_trace_turns": left.turns,
                "cpp_trace_turns": right.turns,
                "jax_action_trace_sha256": left.action_trace_sha256,
                "cpp_action_trace_sha256": right.action_trace_sha256,
            }
        )
    return tuple(diagnostics)


__all__ = [
    "ACTION_TRACE_CONTRACT",
    "ACTION_TRACE_SIDECAR_FORMAT",
    "ACTION_TRACE_SIDECAR_VERSION",
    "ACTION_TRACE_SUMMARY_CONTRACT",
    "ActionTraceEntry",
    "ActionTraceSidecarWriter",
    "action_trace_entry_from_record",
    "action_trace_index_sha256",
    "action_trace_record_index_sha256",
    "action_trace_sha256",
    "joint_action_sha256",
    "localize_action_trace_mismatches",
    "read_action_trace_sidecar",
    "scan_action_trace_sidecar",
    "validate_action_trace_sidecar_descriptor",
]
