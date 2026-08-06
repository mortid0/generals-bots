"""Deterministic packaging and clean-room rehearsal for the C++ submission.

This module owns the final upload boundary.  It deliberately packages an
explicit allowlist rather than copying the development directory, validates
the actor export before writing anything, and then validates the finished ZIP
again before extraction.  Rehearsal builds and EOF-smokes the *extracted ZIP*,
so evidence cannot accidentally describe a different working tree.

The archive contains no embedded manifest because the competition upload must
contain exactly one agent directory.  :class:`ArchiveInspection` is the
external, checksummed member manifest retained with Stage 12 evidence.
"""

from __future__ import annotations

import dataclasses
import hashlib
import io
import json
import os
import re
import shutil
import stat
import subprocess
import tempfile
import time
import zipfile
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, Mapping

from competition.submission_fidelity import SubmissionHarness
from training import actor_export as AE


FORMAT = "generals-bots.submission-rehearsal"
FORMAT_VERSION = 1
SUBMISSION_ROOT = "my_bot_cpp"
PRODUCTION_ALLOWLIST = (
    "build.sh",
    "run.sh",
    "main.cpp",
    "agent.hpp",
    "memory.hpp",
    "features.hpp",
    "model.hpp",
    "tactical.hpp",
    "sha256.hpp",
    "weights.bin",
)
SCRIPT_MEMBERS = frozenset({"build.sh", "run.sh"})
ARCHIVE_MEMBER_NAMES = tuple(
    f"{SUBMISSION_ROOT}/{name}" for name in PRODUCTION_ALLOWLIST
)

# Arena limits verified for V1.  Keep these binary-byte limits explicit.
MAX_ARCHIVE_NBYTES = 50 * 1024 * 1024
MAX_UNPACKED_NBYTES = 512 * 1024 * 1024
MAX_FILE_COUNT = 10_000
_ZIP_TIMESTAMP = (1980, 1, 1, 0, 0, 0)
_FILE_MODE = 0o644
_SCRIPT_MODE = 0o755
_HASH_CHUNK = 1024 * 1024


class SubmissionRehearsalError(ValueError):
    """Raised when a source tree or archive violates the upload contract."""


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def file_sha256(path: str | os.PathLike) -> str:
    """Hash one regular, non-symlink file without following a final symlink."""

    source = Path(path)
    try:
        descriptor = os.open(source, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    except OSError as error:
        raise SubmissionRehearsalError(f"could not open regular file: {source}") from error
    digest = hashlib.sha256()
    try:
        info = os.fstat(descriptor)
        if not stat.S_ISREG(info.st_mode):
            raise SubmissionRehearsalError(f"path is not a regular file: {source}")
        while chunk := os.read(descriptor, _HASH_CHUNK):
            digest.update(chunk)
    finally:
        os.close(descriptor)
    return digest.hexdigest()


def _read_regular_file(path: Path) -> tuple[bytes, int]:
    try:
        descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    except OSError as error:
        raise SubmissionRehearsalError(
            f"submission member is absent, unreadable, or a symlink: {path.name}"
        ) from error
    chunks: list[bytes] = []
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise SubmissionRehearsalError(
                f"submission member is not a regular file: {path.name}"
            )
        while chunk := os.read(descriptor, _HASH_CHUNK):
            chunks.append(chunk)
        after = os.fstat(descriptor)
        if (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) != (
            after.st_dev,
            after.st_ino,
            after.st_size,
            after.st_mtime_ns,
        ):
            raise SubmissionRehearsalError(
                f"submission member changed while reading: {path.name}"
            )
    finally:
        os.close(descriptor)
    payload = b"".join(chunks)
    if len(payload) != before.st_size:
        raise SubmissionRehearsalError(
            f"submission member length changed while reading: {path.name}"
        )
    return payload, before.st_mode


def _canonical_sha256(value: Any) -> str:
    payload = json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("ascii")
    return _sha256_bytes(payload)


def _require_sha256(value: str, context: str) -> str:
    if type(value) is not str or len(value) != 64:
        raise SubmissionRehearsalError(f"{context} must be a SHA-256 digest")
    try:
        int(value, 16)
    except ValueError as error:
        raise SubmissionRehearsalError(
            f"{context} must be a lowercase SHA-256 digest"
        ) from error
    if value != value.lower():
        raise SubmissionRehearsalError(
            f"{context} must be a lowercase SHA-256 digest"
        )
    return value


@dataclass(frozen=True)
class MemberRecord:
    """One authenticated file in the external package manifest."""

    path: str
    nbytes: int
    sha256: str
    mode: int
    compressed_nbytes: int | None = None

    def __post_init__(self) -> None:
        if self.path not in ARCHIVE_MEMBER_NAMES:
            raise SubmissionRehearsalError(f"unexpected submission member {self.path!r}")
        if type(self.nbytes) is not int or self.nbytes < 0:
            raise SubmissionRehearsalError("member nbytes must be nonnegative")
        _require_sha256(self.sha256, "member sha256")
        expected_mode = _SCRIPT_MODE if PurePosixPath(self.path).name in SCRIPT_MEMBERS else _FILE_MODE
        if self.mode != expected_mode:
            raise SubmissionRehearsalError(
                f"member {self.path!r} mode must be {expected_mode:o}"
            )
        if self.compressed_nbytes is not None and (
            type(self.compressed_nbytes) is not int or self.compressed_nbytes < 0
        ):
            raise SubmissionRehearsalError(
                "member compressed_nbytes must be nonnegative"
            )

    def content_dict(self) -> dict[str, Any]:
        return {
            "mode": f"{self.mode:04o}",
            "nbytes": self.nbytes,
            "path": self.path,
            "sha256": self.sha256,
        }

    def to_dict(self) -> dict[str, Any]:
        value = self.content_dict()
        value["compressed_nbytes"] = self.compressed_nbytes
        return value


@dataclass(frozen=True)
class ActorSourceProvenance:
    """Authenticated origin of ``weights.bin``.

    Only ``checkpoint_verified`` is eligible for a final trained-artifact gate.
    Fixture and unverified exports remain useful for tests and compiler rehearsal
    but can never become eligible merely because their package passed.
    """

    kind: str
    actor_export_sha256: str
    source_path: str | None = None
    source_sha256: str | None = None
    fixture_seed: int | None = None
    update_step: int | None = None
    environment_steps: int | None = None

    def __post_init__(self) -> None:
        if self.kind not in {
            "checkpoint_verified",
            "fixture_verified",
            "unverified",
        }:
            raise SubmissionRehearsalError("unknown actor source provenance kind")
        _require_sha256(self.actor_export_sha256, "actor export sha256")
        if self.kind == "checkpoint_verified":
            if not self.source_path or self.source_sha256 is None:
                raise SubmissionRehearsalError(
                    "verified checkpoint provenance requires path and digest"
                )
            _require_sha256(self.source_sha256, "checkpoint sha256")
            if self.fixture_seed is not None:
                raise SubmissionRehearsalError(
                    "checkpoint provenance cannot carry a fixture seed"
                )
            if type(self.update_step) is not int or self.update_step <= 0:
                raise SubmissionRehearsalError(
                    "verified checkpoint must record a positive update_step"
                )
            if (
                type(self.environment_steps) is not int
                or self.environment_steps <= 0
            ):
                raise SubmissionRehearsalError(
                    "verified checkpoint must record positive environment_steps"
                )
        elif self.kind == "fixture_verified":
            if (
                type(self.fixture_seed) is not int
                or not 0 <= self.fixture_seed <= 0xFFFFFFFF
            ):
                raise SubmissionRehearsalError(
                    "fixture provenance requires a uint32 seed"
                )
            if any(
                value is not None
                for value in (
                    self.source_path,
                    self.source_sha256,
                    self.update_step,
                    self.environment_steps,
                )
            ):
                raise SubmissionRehearsalError(
                    "fixture provenance cannot claim a checkpoint source"
                )
        elif any(
            value is not None
            for value in (
                self.source_path,
                self.source_sha256,
                self.fixture_seed,
                self.update_step,
                self.environment_steps,
            )
        ):
            raise SubmissionRehearsalError(
                "unverified provenance cannot carry verified source fields"
            )

    @property
    def trained_eligible(self) -> bool:
        return bool(
            self.kind == "checkpoint_verified"
            and self.update_step is not None
            and self.update_step > 0
            and self.environment_steps is not None
            and self.environment_steps > 0
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "actor_export_sha256": self.actor_export_sha256,
            "fixture_seed": self.fixture_seed,
            "kind": self.kind,
            "source_path": self.source_path,
            "source_sha256": self.source_sha256,
            "update_step": self.update_step,
            "environment_steps": self.environment_steps,
            "trained_eligible": self.trained_eligible,
        }


def unverified_actor_source(weights: str | os.PathLike) -> ActorSourceProvenance:
    exported = AE.load_actor_export(weights)
    return ActorSourceProvenance("unverified", exported.sha256)


def verified_fixture_actor_source(
    weights: str | os.PathLike, fixture_seed: int
) -> ActorSourceProvenance:
    """Verify an initialized fixture byte-for-byte and mark it ineligible."""

    if type(fixture_seed) is not int or not 0 <= fixture_seed <= 0xFFFFFFFF:
        raise SubmissionRehearsalError("fixture seed must be a uint32 integer")
    import jax.random as jrandom

    from training import network as N

    actual = Path(weights).read_bytes()
    expected = AE.serialize_actor(N.init_actor(jrandom.PRNGKey(fixture_seed)))
    if actual != expected:
        raise SubmissionRehearsalError(
            "weights.bin does not match the declared initialized fixture seed"
        )
    exported = AE.parse_actor_export(actual)
    return ActorSourceProvenance(
        "fixture_verified", exported.sha256, fixture_seed=fixture_seed
    )


def verified_checkpoint_actor_source(
    weights: str | os.PathLike, checkpoint: str | os.PathLike
) -> ActorSourceProvenance:
    """Bind an export byte-for-byte to a canonical base checkpoint actor."""

    from training import checkpoint as K
    from training import learner as L

    checkpoint_path = Path(checkpoint)
    before = file_sha256(checkpoint_path)
    bundle = K.load_checkpoint(checkpoint_path)
    after = file_sha256(checkpoint_path)
    if before != after:
        raise SubmissionRehearsalError("checkpoint changed while it was loaded")
    expected = AE.serialize_actor(bundle.learner_state.actor_params)
    actual = Path(weights).read_bytes()
    if actual != expected:
        raise SubmissionRehearsalError(
            "weights.bin does not exactly match the canonical checkpoint actor"
        )
    exported = AE.parse_actor_export(actual)
    update_step = int(bundle.learner_state.update_step)
    environment_steps = L.environment_steps_to_int(
        bundle.learner_state.environment_steps
    )
    if update_step <= 0 or environment_steps <= 0:
        raise SubmissionRehearsalError(
            "checkpoint has no completed training progress"
        )
    return ActorSourceProvenance(
        "checkpoint_verified",
        exported.sha256,
        source_path=os.fspath(checkpoint_path),
        source_sha256=before,
        update_step=update_step,
        environment_steps=environment_steps,
    )


@dataclass(frozen=True)
class ArchiveInspection:
    archive_path: str
    archive_nbytes: int
    archive_sha256: str
    unpacked_nbytes: int
    members: tuple[MemberRecord, ...]
    content_manifest_sha256: str
    actor_export_sha256: str
    actor_metadata: Mapping[str, int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "actor": {
                "metadata": dict(self.actor_metadata),
                "sha256": self.actor_export_sha256,
            },
            "archive_nbytes": self.archive_nbytes,
            "archive_path": self.archive_path,
            "archive_sha256": self.archive_sha256,
            "content_manifest_sha256": self.content_manifest_sha256,
            "file_count": len(self.members),
            "members": [member.to_dict() for member in self.members],
            "root": SUBMISSION_ROOT,
            "unpacked_nbytes": self.unpacked_nbytes,
        }


@dataclass(frozen=True)
class CreatedArchive:
    inspection: ArchiveInspection
    actor_source: ActorSourceProvenance

    @property
    def trained_eligible(self) -> bool:
        return self.actor_source.trained_eligible

    def to_dict(self) -> dict[str, Any]:
        return {
            **self.inspection.to_dict(),
            "actor_source": self.actor_source.to_dict(),
            "trained_eligible": self.trained_eligible,
        }


def _content_manifest_sha256(members: Iterable[MemberRecord]) -> str:
    return _canonical_sha256([member.content_dict() for member in members])


def _collect_source(
    source_directory: str | os.PathLike,
) -> tuple[dict[str, bytes], tuple[MemberRecord, ...], AE.ActorExport]:
    root = Path(source_directory)
    try:
        root_info = root.lstat()
    except OSError as error:
        raise SubmissionRehearsalError(
            f"submission source directory does not exist: {root}"
        ) from error
    if stat.S_ISLNK(root_info.st_mode) or not stat.S_ISDIR(root_info.st_mode):
        raise SubmissionRehearsalError(
            "submission source must be a real directory, not a symlink"
        )

    payloads: dict[str, bytes] = {}
    records: list[MemberRecord] = []
    for name in PRODUCTION_ALLOWLIST:
        payload, source_mode = _read_regular_file(root / name)
        if name in SCRIPT_MEMBERS and not (source_mode & stat.S_IXUSR):
            raise SubmissionRehearsalError(
                f"submission launcher must be owner-executable: {name}"
            )
        mode = _SCRIPT_MODE if name in SCRIPT_MEMBERS else _FILE_MODE
        archive_name = f"{SUBMISSION_ROOT}/{name}"
        payloads[name] = payload
        records.append(
            MemberRecord(
                path=archive_name,
                nbytes=len(payload),
                sha256=_sha256_bytes(payload),
                mode=mode,
            )
        )

    try:
        exported = AE.parse_actor_export(payloads["weights.bin"])
    except (TypeError, ValueError) as error:
        raise SubmissionRehearsalError("weights.bin is not a valid actor export") from error
    return payloads, tuple(records), exported


def _zip_info(name: str, mode: int) -> zipfile.ZipInfo:
    info = zipfile.ZipInfo(name, date_time=_ZIP_TIMESTAMP)
    info.create_system = 3
    info.compress_type = zipfile.ZIP_DEFLATED
    info.external_attr = (stat.S_IFREG | mode) << 16
    info.internal_attr = 0
    info.extra = b""
    info.comment = b""
    return info


def create_submission_archive(
    source_directory: str | os.PathLike,
    output_path: str | os.PathLike,
    *,
    actor_source: ActorSourceProvenance | None = None,
    require_trained: bool = False,
) -> CreatedArchive:
    """Create an atomic, deterministic ZIP from the production allowlist.

    Development-only extras in ``source_directory`` are intentionally ignored.
    The resulting archive, however, must contain exactly the allowlist.
    """

    payloads, source_records, exported = _collect_source(source_directory)
    provenance = actor_source or ActorSourceProvenance(
        "unverified", exported.sha256
    )
    if provenance.actor_export_sha256 != exported.sha256:
        raise SubmissionRehearsalError(
            "actor source provenance does not match weights.bin"
        )
    if require_trained and not provenance.trained_eligible:
        raise SubmissionRehearsalError(
            "final packaging requires checkpoint-verified weights; fixtures and "
            "unverified exports are ineligible"
        )

    destination = Path(output_path)
    source_root = Path(source_directory)
    for name in PRODUCTION_ALLOWLIST:
        source_member = source_root / name
        try:
            aliases_source = os.path.samefile(destination, source_member)
        except (OSError, FileNotFoundError):
            aliases_source = (
                destination.resolve(strict=False)
                == source_member.resolve(strict=False)
            )
        if aliases_source:
            raise SubmissionRehearsalError(
                f"archive destination aliases submission source member: {name}"
            )
    if destination.is_symlink():
        raise SubmissionRehearsalError("archive destination must not be a symlink")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
        with zipfile.ZipFile(
            temporary,
            mode="w",
            compression=zipfile.ZIP_DEFLATED,
            compresslevel=9,
            strict_timestamps=True,
        ) as archive:
            for record in source_records:
                name = PurePosixPath(record.path).name
                archive.writestr(
                    _zip_info(record.path, record.mode),
                    payloads[name],
                    compress_type=zipfile.ZIP_DEFLATED,
                    compresslevel=9,
                )
        with temporary.open("rb") as handle:
            os.fsync(handle.fileno())
        if destination.is_symlink():
            raise SubmissionRehearsalError(
                "archive destination became a symlink during creation"
            )
        os.replace(temporary, destination)
        temporary = None
        directory_fd = os.open(destination.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()

    inspection = inspect_submission_archive(destination)
    if inspection.content_manifest_sha256 != _content_manifest_sha256(
        source_records
    ):
        raise SubmissionRehearsalError(
            "finished archive does not match its authenticated source manifest"
        )
    return CreatedArchive(inspection, provenance)


def _validate_member_path(name: str) -> None:
    if type(name) is not str or not name or "\\" in name or "\x00" in name:
        raise SubmissionRehearsalError(f"unsafe ZIP member path {name!r}")
    path = PurePosixPath(name)
    if path.is_absolute() or any(part in {"", ".", ".."} for part in path.parts):
        raise SubmissionRehearsalError(f"unsafe ZIP member path {name!r}")
    if len(path.parts) != 2 or path.parts[0] != SUBMISSION_ROOT:
        raise SubmissionRehearsalError(
            f"ZIP member must be directly below {SUBMISSION_ROOT}/: {name!r}"
        )


def _archive_snapshot(source: Path) -> tuple[bytes, os.stat_result]:
    """Read one no-follow, identity-stable snapshot of an archive path."""

    try:
        descriptor = os.open(
            source, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        )
    except OSError as error:
        raise SubmissionRehearsalError(
            f"submission archive does not exist: {source}"
        ) from error
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise SubmissionRehearsalError(
                "submission archive must be a regular file"
            )
        if before.st_size > MAX_ARCHIVE_NBYTES:
            raise SubmissionRehearsalError(
                f"submission ZIP exceeds {MAX_ARCHIVE_NBYTES} bytes"
            )
        chunks = []
        while chunk := os.read(descriptor, _HASH_CHUNK):
            chunks.append(chunk)
        after = os.fstat(descriptor)
    finally:
        os.close(descriptor)
    identity = lambda value: (
        value.st_dev,
        value.st_ino,
        value.st_mode,
        value.st_nlink,
        value.st_size,
        value.st_mtime_ns,
        value.st_ctime_ns,
    )
    payload = b"".join(chunks)
    if identity(before) != identity(after) or len(payload) != before.st_size:
        raise SubmissionRehearsalError(
            "submission archive changed while it was read"
        )
    return payload, before


def inspect_submission_archive(
    archive_path: str | os.PathLike,
) -> ArchiveInspection:
    """Fully authenticate a candidate upload without extracting it."""

    source = Path(archive_path)
    archive_payload, source_info = _archive_snapshot(source)

    try:
        with zipfile.ZipFile(io.BytesIO(archive_payload), mode="r") as archive:
            infos = archive.infolist()
            if len(infos) > MAX_FILE_COUNT:
                raise SubmissionRehearsalError(
                    f"submission ZIP exceeds {MAX_FILE_COUNT} files"
                )
            names = [info.filename for info in infos]
            if len(names) != len(set(names)):
                raise SubmissionRehearsalError("submission ZIP contains duplicate members")
            for name in names:
                _validate_member_path(name)
            if tuple(names) != ARCHIVE_MEMBER_NAMES:
                missing = sorted(set(ARCHIVE_MEMBER_NAMES) - set(names))
                extra = sorted(set(names) - set(ARCHIVE_MEMBER_NAMES))
                raise SubmissionRehearsalError(
                    f"submission ZIP allowlist mismatch: missing={missing}, extra={extra}"
                )
            unpacked = sum(info.file_size for info in infos)
            if unpacked > MAX_UNPACKED_NBYTES:
                raise SubmissionRehearsalError(
                    f"submission ZIP exceeds {MAX_UNPACKED_NBYTES} unpacked bytes"
                )

            expected_export_nbytes = (
                AE.expected_metadata().header_nbytes
                + AE.expected_metadata().tensor_section_nbytes
                + AE.SHA256_NBYTES
            )
            records: list[MemberRecord] = []
            payloads: dict[str, bytes] = {}
            for info in infos:
                if info.flag_bits & 0x1:
                    raise SubmissionRehearsalError("encrypted ZIP members are not supported")
                if info.compress_type != zipfile.ZIP_DEFLATED:
                    raise SubmissionRehearsalError(
                        f"unexpected compression for {info.filename!r}"
                    )
                raw_mode = info.external_attr >> 16
                file_type = stat.S_IFMT(raw_mode)
                if file_type == stat.S_IFLNK:
                    raise SubmissionRehearsalError(
                        f"submission ZIP contains a symlink: {info.filename}"
                    )
                if info.create_system != 3 or file_type != stat.S_IFREG:
                    raise SubmissionRehearsalError(
                        f"submission ZIP member is not a POSIX regular file: {info.filename}"
                    )
                mode = stat.S_IMODE(raw_mode)
                base_name = PurePosixPath(info.filename).name
                expected_mode = _SCRIPT_MODE if base_name in SCRIPT_MEMBERS else _FILE_MODE
                if mode != expected_mode:
                    raise SubmissionRehearsalError(
                        f"submission ZIP member {info.filename!r} has mode {mode:o}, "
                        f"expected {expected_mode:o}"
                    )
                if (
                    base_name == "weights.bin"
                    and info.file_size != expected_export_nbytes
                ):
                    raise SubmissionRehearsalError(
                        "weights.bin length does not match the frozen actor format"
                    )
                payload = archive.read(info)
                if len(payload) != info.file_size:
                    raise SubmissionRehearsalError(
                        f"ZIP member length mismatch: {info.filename}"
                    )
                payloads[base_name] = payload
                records.append(
                    MemberRecord(
                        path=info.filename,
                        nbytes=len(payload),
                        sha256=_sha256_bytes(payload),
                        mode=mode,
                        compressed_nbytes=info.compress_size,
                    )
                )
    except (OSError, EOFError, zipfile.BadZipFile, RuntimeError) as error:
        if isinstance(error, SubmissionRehearsalError):
            raise
        raise SubmissionRehearsalError("could not read submission ZIP") from error

    try:
        exported = AE.parse_actor_export(payloads["weights.bin"])
    except (TypeError, ValueError) as error:
        raise SubmissionRehearsalError("ZIP weights.bin is not a valid actor export") from error
    metadata = {
        field.name: int(getattr(exported.metadata, field.name))
        for field in dataclasses.fields(exported.metadata)
    }
    return ArchiveInspection(
        archive_path=os.fspath(source),
        archive_nbytes=source_info.st_size,
        archive_sha256=_sha256_bytes(archive_payload),
        unpacked_nbytes=sum(record.nbytes for record in records),
        members=tuple(records),
        content_manifest_sha256=_content_manifest_sha256(records),
        actor_export_sha256=exported.sha256,
        actor_metadata=metadata,
    )


@dataclass(frozen=True)
class ExtractedSubmission:
    directory: Path
    inspection: ArchiveInspection


def extract_submission_archive(
    archive_path: str | os.PathLike, destination: str | os.PathLike
) -> ExtractedSubmission:
    """Safely extract a validated ZIP into a new directory."""

    inspection = inspect_submission_archive(archive_path)
    archive_payload, source_info = _archive_snapshot(Path(archive_path))
    if (
        source_info.st_size != inspection.archive_nbytes
        or _sha256_bytes(archive_payload) != inspection.archive_sha256
    ):
        raise SubmissionRehearsalError(
            "submission archive changed between inspection and extraction"
        )
    target = Path(destination)
    if target.exists() or target.is_symlink():
        raise SubmissionRehearsalError("extraction destination must not exist")
    target.mkdir(mode=0o755)
    root = target / SUBMISSION_ROOT
    root.mkdir(mode=0o755)
    expected = {member.path: member for member in inspection.members}
    with zipfile.ZipFile(io.BytesIO(archive_payload), mode="r") as archive:
        for name in ARCHIVE_MEMBER_NAMES:
            record = expected[name]
            output = root / PurePosixPath(name).name
            with archive.open(name, mode="r") as source, output.open("xb") as sink:
                shutil.copyfileobj(source, sink, length=_HASH_CHUNK)
                sink.flush()
                os.fsync(sink.fileno())
            output.chmod(record.mode)
            if file_sha256(output) != record.sha256:
                raise SubmissionRehearsalError(
                    f"extracted member digest mismatch: {name}"
                )
    return ExtractedSubmission(root, inspection)


@dataclass(frozen=True)
class CompilerProvenance:
    command: str
    resolved_path: str | None
    executable_sha256: str | None
    version: str | None
    version_sha256: str | None
    required_substring: str | None
    matches_required: bool | None
    arena_gxx_12_2: bool

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def arena_gxx_12_2_version(version: Any) -> bool:
    """Recognize the arena compiler family without accepting clang/wrappers."""

    return bool(
        type(version) is str
        and re.search(
            r"(?<![A-Za-z0-9_])g\+\+(?![A-Za-z0-9_])",
            version,
            flags=re.IGNORECASE,
        )
        and re.search(r"(?<![0-9])12\.2(?:\.[0-9]+)?(?![0-9])", version)
    )


def compiler_provenance(
    command: str = "g++", *, required_substring: str | None = None
) -> CompilerProvenance:
    if type(command) is not str or not command or "\x00" in command:
        raise SubmissionRehearsalError("compiler command must be a nonempty string")
    resolved = shutil.which(command)
    if resolved is None:
        return CompilerProvenance(
            command,
            None,
            None,
            None,
            None,
            required_substring,
            False if required_substring else None,
            False,
        )
    resolved = os.fspath(Path(resolved).resolve())
    try:
        executable_sha256 = file_sha256(resolved)
    except OSError:
        executable_sha256 = None
    try:
        result = subprocess.run(
            (resolved, "--version"),
            check=False,
            capture_output=True,
            timeout=10,
        )
    except OSError:
        result = None
    if result is None or result.returncode != 0:
        return CompilerProvenance(
            command,
            resolved,
            executable_sha256,
            None,
            None,
            required_substring,
            False if required_substring else None,
            False,
        )
    raw = result.stdout + result.stderr
    version = raw.decode("utf-8", errors="replace").splitlines()[0] if raw else ""
    arena_compatible = arena_gxx_12_2_version(version)
    matches = (
        None
        if required_substring is None
        else required_substring in version
        and (required_substring != "12.2" or arena_compatible)
    )
    if executable_sha256 is not None and file_sha256(resolved) != executable_sha256:
        raise SubmissionRehearsalError(
            "compiler executable changed while recording provenance"
        )
    return CompilerProvenance(
        command,
        resolved,
        executable_sha256,
        version,
        _sha256_bytes(raw),
        required_substring,
        matches,
        arena_compatible,
    )


@dataclass(frozen=True)
class GitProvenance:
    repository: str
    commit: str
    clean: bool
    status_lines: tuple[str, ...]
    status_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "clean": self.clean,
            "commit": self.commit,
            "repository": self.repository,
            "status_lines": list(self.status_lines),
            "status_sha256": self.status_sha256,
        }


def git_provenance(repository: str | os.PathLike) -> GitProvenance:
    root = Path(repository).resolve()
    try:
        head = subprocess.run(
            ("git", "-C", os.fspath(root), "rev-parse", "HEAD"),
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        ).stdout.strip()
        status_output = subprocess.run(
            (
                "git",
                "-C",
                os.fspath(root),
                "status",
                "--porcelain=v1",
                "--untracked-files=all",
            ),
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        ).stdout
    except (OSError, subprocess.CalledProcessError) as error:
        raise SubmissionRehearsalError("could not collect git provenance") from error
    if len(head) not in (40, 64):
        raise SubmissionRehearsalError("git commit must be a SHA-1 or SHA-256 object ID")
    try:
        int(head, 16)
    except ValueError as error:
        raise SubmissionRehearsalError(
            "git commit must be a hexadecimal object ID"
        ) from error
    lines = tuple(status_output.splitlines())
    return GitProvenance(
        os.fspath(root),
        head,
        not lines,
        lines,
        _sha256_bytes(status_output.encode("utf-8")),
    )


@dataclass(frozen=True)
class BuildReport:
    command: tuple[str, ...]
    returncode: int | None
    elapsed_s: float
    stdout: str
    stderr: str
    agent_regular: bool
    agent_executable: bool
    agent_sha256: str | None
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        value = dataclasses.asdict(self)
        value["command"] = list(self.command)
        return value


def _validate_extracted_tree(root: Path) -> None:
    if root.is_symlink() or not root.is_dir():
        raise SubmissionRehearsalError("extracted submission root is not a real directory")
    names = tuple(sorted(path.name for path in root.iterdir()))
    if names != tuple(sorted(PRODUCTION_ALLOWLIST)):
        raise SubmissionRehearsalError("extracted submission contains unexpected files")
    for name in PRODUCTION_ALLOWLIST:
        path = root / name
        info = path.lstat()
        if stat.S_ISLNK(info.st_mode) or not stat.S_ISREG(info.st_mode):
            raise SubmissionRehearsalError(
                f"extracted submission member is not regular: {name}"
            )
        expected = _SCRIPT_MODE if name in SCRIPT_MEMBERS else _FILE_MODE
        if stat.S_IMODE(info.st_mode) != expected:
            raise SubmissionRehearsalError(
                f"extracted submission member has wrong mode: {name}"
            )


def build_extracted_submission(
    submission_directory: str | os.PathLike,
    *,
    compiler: str = "g++",
    timeout_s: float = 120.0,
) -> BuildReport:
    """Run the packaged ``build.sh`` and validate its generated executable."""

    root = Path(submission_directory)
    _validate_extracted_tree(root)
    if timeout_s <= 0:
        raise SubmissionRehearsalError("build timeout must be positive")
    environment = os.environ.copy()
    environment["CXX"] = compiler
    started = time.monotonic()
    try:
        result = subprocess.run(
            ("./build.sh",),
            cwd=root,
            env=environment,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        returncode: int | None = result.returncode
        stdout, stderr = result.stdout, result.stderr
    except (OSError, subprocess.TimeoutExpired) as error:
        returncode = None
        stdout = ""
        stderr = str(error)
    elapsed = time.monotonic() - started
    agent = root / "agent"
    try:
        agent_info = agent.lstat()
        regular = stat.S_ISREG(agent_info.st_mode) and not stat.S_ISLNK(
            agent_info.st_mode
        )
        executable = regular and bool(agent_info.st_mode & stat.S_IXUSR)
    except OSError:
        regular = executable = False
    try:
        agent_sha256 = file_sha256(agent) if regular else None
    except (OSError, SubmissionRehearsalError):
        agent_sha256 = None
    passed = (
        returncode == 0
        and regular
        and executable
        and agent_sha256 is not None
    )
    return BuildReport(
        ("./build.sh",),
        returncode,
        elapsed,
        stdout,
        stderr,
        regular,
        executable,
        agent_sha256,
        passed,
    )


@contextmanager
def _sanitized_agent_environment():
    names = (
        "GENBOT_ACTOR_WEIGHTS",
        "GENBOT_D4_ENSEMBLE",
        "GENBOT_DISABLE_SIMD",
    )
    prior = {name: os.environ.get(name) for name in names}
    try:
        for name in names:
            os.environ.pop(name, None)
        yield
    finally:
        for name, value in prior.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


@dataclass(frozen=True)
class EofSmokeReport:
    returncode: int | None
    stdout: str
    stderr: str
    clean_exit: bool
    exact_empty_stdout: bool
    elapsed_s: float
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def run_eof_smoke(
    submission_directory: str | os.PathLike,
    *,
    player_id: int = 0,
    height: int = 18,
    width: int = 18,
) -> EofSmokeReport:
    """Send a valid handshake through the strict harness, then close stdin."""

    root = Path(submission_directory)
    agent = root / "agent"
    if not agent.is_file() or not os.access(agent, os.X_OK):
        raise SubmissionRehearsalError("EOF smoke requires a built executable")
    started = time.monotonic()
    with _sanitized_agent_environment():
        harness = SubmissionHarness(
            root / "run.sh",
            player_id=player_id,
            height=height,
            width=width,
            stderr=subprocess.PIPE,
        )
        process = harness.process
        harness.close()
    assert process.stdout is not None
    stdout_bytes = process.stdout.read()
    stderr_bytes = b"" if process.stderr is None else process.stderr.read()
    stdout = stdout_bytes.decode("utf-8", errors="replace")
    stderr = stderr_bytes.decode("utf-8", errors="replace")
    clean = process.returncode == 0
    exact = stdout_bytes == b""
    return EofSmokeReport(
        process.returncode,
        stdout,
        stderr,
        clean,
        exact,
        time.monotonic() - started,
        clean and exact,
    )


@dataclass(frozen=True)
class RehearsalReport:
    archive: CreatedArchive
    compiler: CompilerProvenance
    build: BuildReport
    eof_smoke: EofSmokeReport | None
    git: GitProvenance | None
    passed: bool
    final_gate_eligible: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "archive": self.archive.to_dict(),
            "build": self.build.to_dict(),
            "compiler": self.compiler.to_dict(),
            "eof_smoke": None if self.eof_smoke is None else self.eof_smoke.to_dict(),
            "final_gate_eligible": self.final_gate_eligible,
            "format": FORMAT,
            "git": None if self.git is None else self.git.to_dict(),
            "passed": self.passed,
            "version": FORMAT_VERSION,
        }


def rehearse_submission(
    source_directory: str | os.PathLike,
    output_path: str | os.PathLike,
    *,
    actor_source: ActorSourceProvenance | None = None,
    repository: str | os.PathLike | None = None,
    compiler: str = "g++",
    required_compiler_substring: str | None = "12.2",
    require_trained: bool = False,
) -> RehearsalReport:
    """Package, re-extract, build, and EOF-smoke the exact upload artifact."""

    created = create_submission_archive(
        source_directory,
        output_path,
        actor_source=actor_source,
        require_trained=require_trained,
    )
    compiler_info = compiler_provenance(
        compiler, required_substring=required_compiler_substring
    )
    git_info = None if repository is None else git_provenance(repository)
    with tempfile.TemporaryDirectory(prefix="generals-bots-stage12-") as temporary:
        extracted = extract_submission_archive(
            created.inspection.archive_path, Path(temporary) / "upload"
        )
        build = build_extracted_submission(
            extracted.directory,
            compiler=compiler_info.resolved_path or compiler,
        )
        smoke = run_eof_smoke(extracted.directory) if build.passed else None
    if inspect_submission_archive(created.inspection.archive_path) != created.inspection:
        raise SubmissionRehearsalError(
            "submission archive changed during rehearsal"
        )
    passed = bool(build.passed and smoke is not None and smoke.passed)
    final_gate_eligible = bool(
        passed
        and created.trained_eligible
        and compiler_info.matches_required is True
        and compiler_info.arena_gxx_12_2
        and compiler_info.executable_sha256 is not None
        and git_info is not None
        and git_info.clean
    )
    if (
        compiler_info.resolved_path is not None
        and compiler_info.executable_sha256 is not None
        and file_sha256(compiler_info.resolved_path)
        != compiler_info.executable_sha256
    ):
        raise SubmissionRehearsalError(
            "compiler executable changed during submission rehearsal"
        )
    return RehearsalReport(
        created,
        compiler_info,
        build,
        smoke,
        git_info,
        passed,
        final_gate_eligible,
    )
