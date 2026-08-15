"""Parent-process safety supervisor for the all-shape rollout gate.

This module deliberately uses only the Python standard library.  The child
bootstrap establishes its parent-death and socket contracts before importing
the JAX-backed rollout implementation.
"""

from __future__ import annotations

from dataclasses import dataclass
import ctypes
import errno
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import select
import shutil
import signal
import socket
import stat
import struct
import subprocess
import threading
import time
from typing import Any, Callable, Mapping, Sequence


SUPERVISOR_FORMAT = "lg45-production-v1-allshape-watchdog-supervisor"
SUPERVISOR_VERSION = 1
ATTEMPT_START_FORMAT = "lg45-production-v1-allshape-watchdog-attempt-start"
ATTEMPT_BIND_FORMAT = "lg45-production-v1-allshape-watchdog-attempt-bind"
ATTEMPT_COMPLETE_FORMAT = "lg45-production-v1-allshape-watchdog-attempt-complete"
ATTEMPT_VERSION = 1
SAMPLE_FORMAT = "lg45-production-v1-allshape-watchdog-sample"
SAMPLE_VERSION = 1
CHILD_REPORT_FORMAT = "lg45-production-v1-allshape-dimension-gate-child-report"
CHILD_REPORT_VERSION = 1
FINAL_REPORT_FORMAT = "lg45-production-v1-allshape-dimension-gate-supervised-report"
FINAL_REPORT_VERSION = 1
PROTOCOL_FORMAT = "lg45-production-v1-allshape-watchdog-control"
PROTOCOL_VERSION = 1
MAX_FRAME_BYTES = 64 * 1024
SAMPLE_INTERVAL_SECONDS = 0.1
MAX_SAMPLE_GAP_SECONDS = 0.75
CHILD_STALE_SAMPLE_SECONDS = 1.5
PROBE_TIMEOUT_SECONDS = 2.0
CHILD_EXIT_DRAIN_SECONDS = 10.0
TERMINATE_GRACE_SECONDS = 5.0
MIN_MEM_AVAILABLE_BYTES = 32 * (1 << 30)
MAX_PROCESS_FOOTPRINT_BYTES = 16 * (1 << 30)
MAX_PROCESS_SWAP_BYTES = 7 * (1 << 30)
MIN_FREE_DISK_BYTES = 5 * (1 << 30)
MAX_PROCESS_COUNT = 64
MAX_OWN_GPU_MEMORY_MIB = 4 * 1024
MAX_TOTAL_GPU_MEMORY_MIB = 6 * 1024
MAX_GPU_TEMPERATURE_C = 85
MAX_WALL_SECONDS = 2 * 60 * 60
REQUIRED_ENVIRONMENT = {
    "CUDA_VISIBLE_DEVICES": "0",
    "JAX_PLATFORMS": "cuda,cpu",
    "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
}
SOURCE_RELATIVE_PATHS = (
    "training/lg45/production_rollout_allshape_watchdog.py",
    "training/lg45/production_rollout_allshape.py",
    "scripts/lg45_allshape_dimension_gate_child.py",
    "scripts/lg45_rehearse_production_v1_allshape.py",
)


class WatchdogError(RuntimeError):
    """The independent watchdog or its durable evidence failed closed."""


def canonical_json(value: Any) -> bytes:
    try:
        return json.dumps(
            value,
            allow_nan=False,
            ensure_ascii=True,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("ascii")
    except (TypeError, ValueError, UnicodeError) as error:
        raise WatchdogError("watchdog value is not canonical JSON") from error


def identity_sha256(value: Any) -> str:
    return hashlib.sha256(canonical_json(value)).hexdigest()


def file_sha256(path: str | os.PathLike[str]) -> str:
    source = Path(path)
    if source.is_symlink() or not source.is_file():
        raise WatchdogError(f"watchdog source is absent/unsafe: {source}")
    digest = hashlib.sha256()
    try:
        with source.open("rb") as handle:
            for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                digest.update(block)
    except OSError as error:
        raise WatchdogError(f"cannot hash watchdog source: {source}") from error
    return digest.hexdigest()


def source_identity(repository: str | Path) -> dict[str, Any]:
    root = Path(repository).resolve()
    files = {
        relative: file_sha256(root / relative)
        for relative in SOURCE_RELATIVE_PATHS
    }
    payload = {"files": files}
    return {**payload, "source_identity_sha256": identity_sha256(payload)}


def watchdog_contract() -> dict[str, Any]:
    payload = {
        "attempt_coverage": "append-only-contiguous-cursor-v1",
        "child_parent_death_signal": "SIGKILL",
        "child_stale_sample_seconds": CHILD_STALE_SAMPLE_SECONDS,
        "containment_mode": (
            "audited-nondaemonizing-subprocesses+linux-subreaper+"
            "pid-starttime+process-group+session-v1"
        ),
        "cgroup_equivalence_claimed": False,
        "external_watchdog_required": True,
        "final_report_writer": "independent-parent-only",
        "journal_writer_lease": "parent-held-inherited-directory-fd-v1",
        "maximum_sample_gap_seconds": MAX_SAMPLE_GAP_SECONDS,
        "probe_timeout_seconds": PROBE_TIMEOUT_SECONDS,
        "protocol_format": PROTOCOL_FORMAT,
        "protocol_version": PROTOCOL_VERSION,
        "sampling_interval_ms": int(SAMPLE_INTERVAL_SECONDS * 1000),
        "stop_if_foreign_gpu_pid": True,
        "stop_if_gpu_temperature_c_at_least": MAX_GPU_TEMPERATURE_C,
        "stop_if_host_mem_available_below_bytes": MIN_MEM_AVAILABLE_BYTES,
        "stop_if_own_gpu_memory_above_mib": MAX_OWN_GPU_MEMORY_MIB,
        "stop_if_process_count_above": MAX_PROCESS_COUNT,
        "stop_if_process_footprint_at_least_bytes": MAX_PROCESS_FOOTPRINT_BYTES,
        "stop_if_process_swap_at_least_bytes": MAX_PROCESS_SWAP_BYTES,
        "stop_if_total_gpu_memory_above_mib": MAX_TOTAL_GPU_MEMORY_MIB,
        "stop_if_wall_seconds_at_least": MAX_WALL_SECONDS,
    }
    return {**payload, "watchdog_contract_sha256": identity_sha256(payload)}


def _fsync_directory(path: Path) -> None:
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_CLOEXEC", 0)
    descriptor = os.open(path, flags)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _write_json_exclusive(path: Path, value: Mapping[str, Any]) -> str:
    if path.is_symlink() or path.exists():
        raise WatchdogError(f"watchdog output is occupied/unsafe: {path}")
    if path.parent.is_symlink() or not path.parent.is_dir():
        raise WatchdogError("watchdog output parent is absent/unsafe")
    payload = canonical_json(value) + b"\n"
    temporary = path.parent / f".{path.name}.{os.getpid()}.{time.monotonic_ns()}.tmp"
    flags = (
        os.O_WRONLY | os.O_CREAT | os.O_EXCL
        | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
    )
    descriptor: int | None = None
    try:
        descriptor = os.open(temporary, flags, 0o600)
        with os.fdopen(descriptor, "wb", closefd=True) as handle:
            descriptor = None
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary, path, follow_symlinks=False)
        _fsync_directory(path.parent)
        os.unlink(temporary)
        _fsync_directory(path.parent)
    except BaseException:
        if descriptor is not None:
            os.close(descriptor)
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise
    return hashlib.sha256(payload).hexdigest()


def _strict_json(path: Path) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file():
        raise WatchdogError(f"watchdog JSON is absent/unsafe: {path}")

    def pairs(items: Sequence[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in items:
            if key in result:
                raise WatchdogError("watchdog JSON contains a duplicate key")
            result[key] = value
        return result

    try:
        raw = path.read_bytes()
        if len(raw) > 64 * 1024 * 1024 or not raw.endswith(b"\n"):
            raise WatchdogError("watchdog JSON framing changed")
        value = json.loads(raw, object_pairs_hook=pairs)
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise WatchdogError(f"cannot read watchdog JSON: {path}") from error
    if not isinstance(value, dict) or canonical_json(value) + b"\n" != raw:
        raise WatchdogError("watchdog JSON is not canonical")
    return value


def _require_sha256(value: Any, label: str) -> str:
    if (
        type(value) is not str or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise WatchdogError(f"{label} is not a SHA-256 digest")
    return value


def _self_hashed(
    value: Any, *, format_name: str, digest_field: str, fields: set[str]
) -> dict[str, Any]:
    if not isinstance(value, Mapping) or set(value) != fields | {digest_field}:
        raise WatchdogError(f"{format_name} schema changed")
    result = dict(value)
    claimed = result.pop(digest_field)
    if claimed != identity_sha256(result):
        raise WatchdogError(f"{format_name} identity changed")
    return dict(value)


def _send_frame(channel: socket.socket, payload: Mapping[str, Any]) -> None:
    encoded = canonical_json(dict(payload))
    if len(encoded) > MAX_FRAME_BYTES:
        raise WatchdogError("watchdog control frame is too large")
    framed = struct.pack("!I", len(encoded)) + encoded
    try:
        channel.sendall(framed)
    except (BrokenPipeError, ConnectionError, OSError) as error:
        raise WatchdogError("watchdog control write failed") from error


def _recv_exact(channel: socket.socket, count: int) -> bytes:
    result = bytearray()
    while len(result) < count:
        try:
            block = channel.recv(count - len(result))
        except socket.timeout as error:
            raise TimeoutError from error
        except OSError as error:
            raise WatchdogError("watchdog control read failed") from error
        if not block:
            raise EOFError("watchdog control channel closed")
        result.extend(block)
    return bytes(result)


def _recv_frame(channel: socket.socket) -> dict[str, Any]:
    size = struct.unpack("!I", _recv_exact(channel, 4))[0]
    if size <= 0 or size > MAX_FRAME_BYTES:
        raise WatchdogError("watchdog control frame length changed")
    raw = _recv_exact(channel, size)
    try:
        value = json.loads(raw)
    except (UnicodeError, json.JSONDecodeError) as error:
        raise WatchdogError("watchdog control frame is not JSON") from error
    if not isinstance(value, dict) or canonical_json(value) != raw:
        raise WatchdogError("watchdog control frame is not canonical")
    return value


def _peer_credentials(channel: socket.socket) -> tuple[int, int, int]:
    if not hasattr(socket, "SO_PEERCRED"):
        raise WatchdogError("SO_PEERCRED is unavailable")
    raw = channel.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12)
    if len(raw) != 12:
        raise WatchdogError("SO_PEERCRED response changed")
    return struct.unpack("3i", raw)


def _directory_identity(path: Path) -> tuple[int, int]:
    try:
        info = os.lstat(path)
    except OSError as error:
        raise WatchdogError(f"watchdog directory is unavailable: {path}") from error
    if (
        stat.S_ISLNK(info.st_mode)
        or not stat.S_ISDIR(info.st_mode)
        or info.st_uid != os.geteuid()
        or stat.S_IMODE(info.st_mode) != 0o700
    ):
        raise WatchdogError(f"watchdog directory is unsafe: {path}")
    return info.st_dev, info.st_ino


class SupervisorJournalLease:
    """Parent-owned journal-directory flock inherited by the rollout child."""

    def __init__(self, root: str | Path, *, resume: bool):
        if type(resume) is not bool:
            raise WatchdogError("watchdog resume flag changed")
        requested = Path(root).absolute()
        if requested.parent.is_symlink() or not requested.parent.is_dir():
            raise WatchdogError("journal parent is absent/unsafe")
        if resume:
            if requested.is_symlink() or not requested.is_dir():
                raise WatchdogError("resume journal is absent/unsafe")
        else:
            if requested.exists() or requested.is_symlink():
                raise WatchdogError("fresh journal path is occupied")
            requested.mkdir(mode=0o700, parents=False)
            _fsync_directory(requested.parent)
        self.root = requested
        self.resume = resume
        self._identity = _directory_identity(requested)
        flags = (
            os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
            | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
        )
        try:
            self.fd = os.open(requested, flags)
            fcntl.flock(self.fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            try:
                os.close(self.fd)
            except (AttributeError, OSError):
                pass
            raise WatchdogError("journal writer lease is unavailable") from error
        self._closed = False
        self.require()

    def require(self) -> None:
        if self._closed:
            raise WatchdogError("supervisor journal lease is closed")
        try:
            locked = os.fstat(self.fd)
        except OSError as error:
            raise WatchdogError("journal lease descriptor is unavailable") from error
        if (
            not stat.S_ISDIR(locked.st_mode)
            or (locked.st_dev, locked.st_ino) != self._identity
            or _directory_identity(self.root) != self._identity
        ):
            raise WatchdogError("journal root changed under supervisor lease")

    def close(self) -> None:
        if getattr(self, "_closed", True):
            return
        self._closed = True
        try:
            fcntl.flock(self.fd, fcntl.LOCK_UN)
        finally:
            os.close(self.fd)

    def __enter__(self) -> "SupervisorJournalLease":
        self.require()
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()


def _journal_record_name(ordinal: int) -> str:
    return f"wave-{ordinal:06d}.json"


def journal_snapshot(root: str | Path) -> dict[str, Any]:
    journal = Path(root).absolute()
    _directory_identity(journal)
    entries = tuple(journal.iterdir())
    if any(entry.is_symlink() or not entry.is_file() for entry in entries):
        raise WatchdogError("journal contains a symlink/non-file")
    plan_path = journal / "plan.json"
    progress: dict[int, Path] = {}
    saw_plan = False
    for entry in entries:
        if entry.name == "plan.json":
            if saw_plan:
                raise WatchdogError("journal plan is duplicated")
            saw_plan = True
            continue
        match = re.fullmatch(r"wave-([0-9]{6})\.json", entry.name)
        if match is None:
            raise WatchdogError("journal contains an unexpected member")
        ordinal = int(match.group(1))
        if ordinal <= 0 or ordinal in progress:
            raise WatchdogError("journal progress ordinal changed")
        progress[ordinal] = entry
    if not entries:
        payload = {
            "cursor": 0,
            "plan_file_sha256": None,
            "plan_sha256": None,
            "records": [],
            "run_contract_sha256": None,
        }
        return {**payload, "journal_snapshot_sha256": identity_sha256(payload)}
    if not saw_plan or set(progress) != set(range(1, len(progress) + 1)):
        raise WatchdogError("journal plan/prefix is incomplete")
    plan = _strict_json(plan_path)
    plan_sha = _require_sha256(plan.get("plan_sha256"), "journal plan")
    contract_sha = _require_sha256(
        plan.get("run_contract_sha256"), "journal run contract"
    )
    records = []
    for ordinal in range(1, len(progress) + 1):
        path = progress[ordinal]
        record = _strict_json(path)
        if (
            type(record.get("ordinal")) is not int
            or record["ordinal"] != ordinal
            or record.get("plan_sha256") != plan_sha
            or record.get("run_contract_sha256") != contract_sha
        ):
            raise WatchdogError("journal record prefix binding changed")
        semantic = dict(record)
        claimed = semantic.pop("record_sha256", None)
        if claimed != identity_sha256(semantic):
            raise WatchdogError("journal record semantic identity changed")
        records.append(
            {
                "file_sha256": file_sha256(path),
                "ordinal": ordinal,
                "record_sha256": claimed,
            }
        )
    payload = {
        "cursor": len(records),
        "plan_file_sha256": file_sha256(plan_path),
        "plan_sha256": plan_sha,
        "records": records,
        "run_contract_sha256": contract_sha,
    }
    return {**payload, "journal_snapshot_sha256": identity_sha256(payload)}


_ATTEMPT_MEMBER_RE = re.compile(
    r"attempt-([0-9]{6})-(start|bind|samples|complete|child)\."
    r"(json|jsonl)"
)


def _attempt_path(root: Path, ordinal: int, kind: str) -> Path:
    suffix = "jsonl" if kind == "samples" else "json"
    return root / f"attempt-{ordinal:06d}-{kind}.{suffix}"


class SampleLog:
    """Canonical append-only, hash-chained external samples."""

    def __init__(self, path: Path, *, attempt_ordinal: int):
        self.path = path
        self.attempt_ordinal = attempt_ordinal
        flags = (
            os.O_WRONLY | os.O_CREAT | os.O_EXCL
            | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
        )
        try:
            descriptor = os.open(path, flags, 0o600)
        except OSError as error:
            raise WatchdogError("sample log path is occupied/unsafe") from error
        self._handle = os.fdopen(descriptor, "wb", buffering=0)
        self.count = 0
        self.last_sha256: str | None = None
        self._closed = False

    def append(self, sample: Mapping[str, Any]) -> dict[str, Any]:
        if self._closed:
            raise WatchdogError("sample log is closed")
        payload = dict(sample)
        if set(payload) != {
            "attempt_ordinal", "elapsed_ns", "format", "gap_ns",
            "gpu", "host", "monotonic_ns", "previous_sample_sha256",
            "processes", "sequence", "version",
        }:
            raise WatchdogError("watchdog sample schema changed")
        if (
            payload["format"] != SAMPLE_FORMAT
            or payload["version"] != SAMPLE_VERSION
            or payload["attempt_ordinal"] != self.attempt_ordinal
            or type(payload["sequence"]) is not int
            or payload["sequence"] != self.count + 1
            or payload["previous_sample_sha256"] != self.last_sha256
        ):
            raise WatchdogError("watchdog sample sequence changed")
        record = {**payload, "sample_sha256": identity_sha256(payload)}
        self._handle.write(canonical_json(record) + b"\n")
        self.count += 1
        self.last_sha256 = record["sample_sha256"]
        if self.count % 10 == 0:
            os.fsync(self._handle.fileno())
        return record

    def close(self) -> dict[str, Any]:
        if not self._closed:
            self._handle.flush()
            os.fsync(self._handle.fileno())
            self._handle.close()
            _fsync_directory(self.path.parent)
            self._closed = True
        if self.count <= 0 or self.last_sha256 is None:
            raise WatchdogError("watchdog sample log is empty")
        return {
            "file_sha256": file_sha256(self.path),
            "last_sample_sha256": self.last_sha256,
            "sample_count": self.count,
        }


def validate_sample_log(path: Path, *, attempt_ordinal: int) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file():
        raise WatchdogError("watchdog sample log is absent/unsafe")
    try:
        raw = path.read_bytes()
    except OSError as error:
        raise WatchdogError("cannot read watchdog sample log") from error
    if not raw or not raw.endswith(b"\n"):
        raise WatchdogError("watchdog sample log is truncated")
    previous = None
    previous_time = None
    count = 0
    for line in raw.splitlines():
        try:
            record = json.loads(line)
        except (UnicodeError, json.JSONDecodeError) as error:
            raise WatchdogError("watchdog sample log is malformed") from error
        if not isinstance(record, dict) or canonical_json(record) != line:
            raise WatchdogError("watchdog sample line is not canonical")
        payload = dict(record)
        claimed = payload.pop("sample_sha256", None)
        if (
            claimed != identity_sha256(payload)
            or payload.get("format") != SAMPLE_FORMAT
            or payload.get("version") != SAMPLE_VERSION
            or payload.get("attempt_ordinal") != attempt_ordinal
            or payload.get("sequence") != count + 1
            or payload.get("previous_sample_sha256") != previous
            or type(payload.get("monotonic_ns")) is not int
            or type(payload.get("gap_ns")) is not int
            or payload["gap_ns"] < 0
            or payload["gap_ns"] > int(MAX_SAMPLE_GAP_SECONDS * 1e9)
            or (
                previous_time is not None
                and payload["monotonic_ns"] <= previous_time
            )
        ):
            raise WatchdogError("watchdog sample chain changed")
        count += 1
        previous = claimed
        previous_time = payload["monotonic_ns"]
    if count <= 0 or previous is None:
        raise WatchdogError("watchdog sample log is empty")
    return {
        "file_sha256": hashlib.sha256(raw).hexdigest(),
        "last_sample_sha256": previous,
        "sample_count": count,
    }


class AttemptLedger:
    """Strict sibling ledger whose completed intervals cover the journal prefix."""

    def __init__(self, journal_root: Path, *, resume: bool):
        self.journal_root = journal_root.absolute()
        self.root = self.journal_root.with_name(self.journal_root.name + ".watchdog")
        if resume:
            _directory_identity(self.root)
        else:
            if self.root.exists() or self.root.is_symlink():
                raise WatchdogError("fresh watchdog ledger path is occupied")
            self.root.mkdir(mode=0o700, parents=False)
            _fsync_directory(self.root.parent)
        self.attempts = self._load_complete_prefix()
        current = journal_snapshot(self.journal_root)
        covered = (
            self.attempts[-1]["journal_after"]
            if self.attempts
            else journal_snapshot(self.journal_root)
        )
        if not self.attempts and current["cursor"] != 0:
            raise WatchdogError("journal prefix lacks watchdog coverage")
        if self.attempts and current != covered:
            raise WatchdogError("journal changed after watchdog completion")
        self.next_ordinal = len(self.attempts) + 1

    def _load_complete_prefix(self) -> list[dict[str, Any]]:
        members: dict[int, dict[str, Path]] = {}
        for entry in self.root.iterdir():
            if entry.is_symlink() or not entry.is_file():
                raise WatchdogError("watchdog ledger contains a symlink/non-file")
            match = _ATTEMPT_MEMBER_RE.fullmatch(entry.name)
            if match is None:
                raise WatchdogError("watchdog ledger contains an unexpected member")
            ordinal = int(match.group(1))
            kind = match.group(2)
            expected_suffix = "jsonl" if kind == "samples" else "json"
            if match.group(3) != expected_suffix or kind in members.setdefault(ordinal, {}):
                raise WatchdogError("watchdog ledger member changed")
            members[ordinal][kind] = entry
        if set(members) != set(range(1, len(members) + 1)):
            raise WatchdogError("watchdog attempt prefix has a gap")
        completed: list[dict[str, Any]] = []
        covered_cursor = 0
        covered_records: list[dict[str, Any]] = []
        for ordinal in range(1, len(members) + 1):
            files = members[ordinal]
            if set(files) not in (
                {"start", "samples", "complete"},
                {"start", "bind", "samples", "complete"},
                {"start", "bind", "samples", "complete", "child"},
            ):
                raise WatchdogError("watchdog attempt is incomplete/non-resumable")
            start = _strict_json(files["start"])
            complete = _strict_json(files["complete"])
            _validate_attempt_start(start, ordinal)
            _validate_attempt_complete(complete, ordinal, start)
            sample = validate_sample_log(files["samples"], attempt_ordinal=ordinal)
            if complete.get("sample_log") != sample:
                raise WatchdogError("attempt completion/sample log changed")
            if complete.get("status") == "watchdog-invalid":
                raise WatchdogError("watchdog-invalid artifact cannot resume")
            before = start["journal_before"]
            after = complete["journal_after"]
            if (
                before["cursor"] != covered_cursor
                or before["records"] != covered_records
                or after["cursor"] < before["cursor"]
                or after["records"][: before["cursor"]] != covered_records
            ):
                raise WatchdogError("watchdog cursor coverage is not contiguous")
            covered_cursor = after["cursor"]
            covered_records = after["records"]
            completed.append(complete)
        return completed

    def start(
        self,
        *,
        nonce_sha256: str,
        supervisor_pid: int,
        child_pid: int,
        child_starttime_ticks: int,
        source: Mapping[str, Any],
        resume: bool,
    ) -> dict[str, Any]:
        ordinal = self.next_ordinal
        before = journal_snapshot(self.journal_root)
        payload = {
            "attempt_ordinal": ordinal,
            "child_pid": child_pid,
            "child_starttime_ticks": child_starttime_ticks,
            "format": ATTEMPT_START_FORMAT,
            "journal_before": before,
            "nonce_sha256": _require_sha256(nonce_sha256, "watchdog nonce"),
            "process_group_id": child_pid,
            "resume": resume,
            "source_identity": dict(source),
            "supervisor_pid": supervisor_pid,
            "version": ATTEMPT_VERSION,
            "watchdog_contract": watchdog_contract(),
        }
        record = {**payload, "attempt_start_sha256": identity_sha256(payload)}
        _write_json_exclusive(_attempt_path(self.root, ordinal, "start"), record)
        return record

    def bind(
        self,
        start: Mapping[str, Any],
        prepared: Mapping[str, Any],
    ) -> dict[str, Any]:
        ordinal = start["attempt_ordinal"]
        current = journal_snapshot(self.journal_root)
        if (
            current["cursor"] != start["journal_before"]["cursor"]
            or current["records"] != start["journal_before"]["records"]
        ):
            raise WatchdogError("journal advanced before watchdog RUN authorization")
        payload = {
            "attempt_ordinal": ordinal,
            "attempt_start_sha256": start["attempt_start_sha256"],
            "format": ATTEMPT_BIND_FORMAT,
            "journal_at_bind": current,
            "prepared": dict(prepared),
            "version": ATTEMPT_VERSION,
        }
        record = {**payload, "attempt_bind_sha256": identity_sha256(payload)}
        _write_json_exclusive(_attempt_path(self.root, ordinal, "bind"), record)
        return record

    def complete(
        self,
        start: Mapping[str, Any],
        *,
        bind: Mapping[str, Any] | None,
        status: str,
        exit_code: int,
        sample_log: Mapping[str, Any],
        cleanup: Mapping[str, Any],
        source_after: Mapping[str, Any],
        child_report: Mapping[str, Any] | None,
    ) -> dict[str, Any]:
        if status not in {
            "monitored-success", "monitored-software-failure", "watchdog-invalid"
        }:
            raise WatchdogError("attempt completion status changed")
        ordinal = start["attempt_ordinal"]
        after = journal_snapshot(self.journal_root)
        payload = {
            "attempt_bind_sha256": (
                None if bind is None else bind["attempt_bind_sha256"]
            ),
            "attempt_ordinal": ordinal,
            "attempt_start_sha256": start["attempt_start_sha256"],
            "child_report": None if child_report is None else dict(child_report),
            "cleanup": dict(cleanup),
            "exit_code": exit_code,
            "format": ATTEMPT_COMPLETE_FORMAT,
            "journal_after": after,
            "sample_log": dict(sample_log),
            "source_identity_after": dict(source_after),
            "status": status,
            "version": ATTEMPT_VERSION,
        }
        record = {**payload, "attempt_complete_sha256": identity_sha256(payload)}
        _write_json_exclusive(_attempt_path(self.root, ordinal, "complete"), record)
        self.attempts.append(record)
        self.next_ordinal += 1
        return record


def _validate_attempt_start(value: Mapping[str, Any], ordinal: int) -> None:
    result = _self_hashed(
        value,
        format_name="watchdog attempt start",
        digest_field="attempt_start_sha256",
        fields={
            "attempt_ordinal", "child_pid", "child_starttime_ticks", "format",
            "journal_before", "nonce_sha256", "process_group_id", "resume",
            "source_identity", "supervisor_pid", "version", "watchdog_contract",
        },
    )
    if (
        result.get("format") != ATTEMPT_START_FORMAT
        or result.get("version") != ATTEMPT_VERSION
        or result.get("attempt_ordinal") != ordinal
        or type(result.get("child_pid")) is not int
        or result.get("process_group_id") != result.get("child_pid")
        or type(result.get("child_starttime_ticks")) is not int
        or type(result.get("supervisor_pid")) is not int
        or type(result.get("resume")) is not bool
        or result.get("watchdog_contract") != watchdog_contract()
    ):
        raise WatchdogError("watchdog attempt start contract changed")
    _require_sha256(result.get("nonce_sha256"), "watchdog nonce")


def _validate_attempt_complete(
    value: Mapping[str, Any], ordinal: int, start: Mapping[str, Any]
) -> None:
    result = _self_hashed(
        value,
        format_name="watchdog attempt completion",
        digest_field="attempt_complete_sha256",
        fields={
            "attempt_bind_sha256", "attempt_ordinal", "attempt_start_sha256",
            "child_report", "cleanup", "exit_code", "format", "journal_after",
            "sample_log", "source_identity_after", "status", "version",
        },
    )
    if (
        result.get("format") != ATTEMPT_COMPLETE_FORMAT
        or result.get("version") != ATTEMPT_VERSION
        or result.get("attempt_ordinal") != ordinal
        or result.get("attempt_start_sha256") != start["attempt_start_sha256"]
        or type(result.get("exit_code")) is not int
        or result.get("status") not in {
            "monitored-success", "monitored-software-failure", "watchdog-invalid"
        }
    ):
        raise WatchdogError("watchdog attempt completion contract changed")


if __name__ == "__main__":
    raise SystemExit(
        "the all-shape watchdog supervisor is not sealed or runnable"
    )
