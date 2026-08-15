"""Authenticated, resumable storage primitives for the LG-45 corpus.

The public corpus and privileged supervision are deliberately different files.
Public shards contain only chronological wire observations, actions, and
non-secret provenance.  A separately authenticated sidecar contains engine
state and privileged labels.  Consumers must opt in to opening that sidecar.

Archives are deterministic ZIP containers of canonical ``.npy`` members.
Fixed ZIP metadata plus sorted members make an interrupted/resumed run
byte-identical to an uninterrupted run with the same shard boundaries.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import struct
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np


FORMAT = "lg45-sequential-bootstrap-corpus"
FORMAT_VERSION = 1
SCHEMA_PROFILE = "bootstrap-minimal-v1"
PRODUCTION_ADMISSIBLE = False
BOARD_FORMAT = "lg45-board-table"
BOARD_FORMAT_VERSION = 1
PUBLIC_SHARD_PREFIX = "public-"
PRIVILEGED_SHARD_PREFIX = "privileged-"
ARCHIVE_SUFFIX = ".npz"
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
BOARD_DIGEST_DOMAIN = b"generals-bots-lg45-board-d4-seat-v1\0"
SPLIT_DOMAIN = b"generals-bots-lg45-board-split-v1\0"
PAYLOAD_DOMAIN = b"generals-bots-lg45-array-payload-v1\0"
CONTENT_ROOT_DOMAIN = b"generals-bots-lg45-content-root-v1\0"

SPLIT_RANGES: tuple[tuple[str, int, int], ...] = (
    ("train", 0, 8000),
    ("development", 8000, 9000),
    ("audit", 9000, 9500),
    ("final", 9500, 10000),
)
SPLIT_NAMES = tuple(item[0] for item in SPLIT_RANGES)

PUBLIC_REQUIRED = frozenset(
    {
        "metadata_json",
        "wire_type",
        "wire_owner",
        "wire_army",
        "wire_turn",
        "wire_my_land",
        "wire_my_army",
        "wire_opp_land",
        "wire_opp_army",
        "actions",
        "behavior_policy_id",
        "behavior_log_probability",
        "behavior_value",
        "behavior_value_valid",
        "terminal_result",
        "episode_lane",
        "episode_sequence",
        "episode_step",
        "pool_slot",
        "build_eligible",
        "legal_build_count",
        "terminated",
        "truncated",
        "winner",
    }
)
PUBLIC_PLAN_MISSING_FIELDS = (
    "first_contact",
    "recontact",
    "phase",
    "deathtouch",
    "hard_draw",
    "security_tags",
    "conversion_tags",
)
PUBLIC_FORBIDDEN_PREFIXES = ("state_", "next_state_", "priv_", "cf_")
PRIVILEGED_REQUIRED = frozenset(
    {
        "metadata_json",
        "state_armies",
        "state_ownership",
        "state_castles",
        "state_time",
        "state_winner",
        "terminal_indices",
        "terminal_armies",
        "terminal_ownership",
        "terminal_castles",
        "tail_armies",
        "tail_ownership",
        "tail_castles",
        "tail_time",
        "tail_winner",
        "priv_next_army",
        "priv_next_land",
        "cf_unilateral_army_swing",
        "cf_unilateral_land_delta",
        "cf_general_capture",
        "cf_build_cost",
    }
)
PRIVILEGED_PLAN_MISSING_FIELDS = (
    "capture_within_4",
    "capture_within_8",
    "capture_within_16",
    "capture_within_32",
    "terrain_aware_hostile_arrival",
    "attack_mass_after_attrition",
    "friendly_first_arrival_mass",
    "latest_recoverable_tick",
)
PRIVILEGED_FORBIDDEN_PREFIXES = ("wire_", "actions")


class CorpusFormatError(ValueError):
    """An on-disk artifact violates the LG-45 corpus contract."""


class CollisionError(FileExistsError):
    """A path contains data that cannot safely belong to this run."""


def canonical_json(value: Any) -> bytes:
    return json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("ascii")


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def file_sha256(path: str | os.PathLike[str]) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical_array(value: Any) -> np.ndarray:
    array = np.asarray(value)
    if array.dtype.hasobject:
        raise TypeError("corpus arrays cannot use object dtype")
    dtype = array.dtype.newbyteorder("<")
    return np.ascontiguousarray(array.astype(dtype, copy=False))


def array_payload_sha256(arrays: Mapping[str, Any]) -> str:
    digest = hashlib.sha256(PAYLOAD_DOMAIN)
    for name in sorted(arrays):
        if type(name) is not str or not name:
            raise TypeError("archive member names must be nonempty strings")
        array = _canonical_array(arrays[name])
        encoded_name = name.encode("ascii")
        encoded_dtype = array.dtype.str.encode("ascii")
        for payload in (encoded_name, encoded_dtype):
            digest.update(struct.pack("<Q", len(payload)))
            digest.update(payload)
        digest.update(struct.pack("<Q", array.ndim))
        for dimension in array.shape:
            digest.update(struct.pack("<Q", int(dimension)))
        # ``memoryview(array).cast('B')`` raises for shapes containing a zero
        # dimension even though their canonical byte payload is unambiguously
        # empty.  ``tobytes(order='C')`` preserves the same canonical C-order
        # representation for nonempty arrays and returns exactly ``b''`` for
        # every zero-sized shape; dtype and every dimension are already bound
        # above, so different empty shapes cannot collide.
        raw = array.tobytes(order="C")
        digest.update(struct.pack("<Q", len(raw)))
        digest.update(raw)
    return digest.hexdigest()


def _npy_bytes(array: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    np.lib.format.write_array(buffer, _canonical_array(array), allow_pickle=False)
    return buffer.getvalue()


def write_archive_atomic(
    path: str | os.PathLike[str],
    arrays: Mapping[str, Any],
    *,
    compress: bool = True,
) -> dict[str, Any]:
    """Write one deterministic archive atomically and return its attestation."""

    destination = Path(path)
    if destination.is_symlink():
        raise CollisionError(f"refusing symlink archive path: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    canonical = {name: _canonical_array(value) for name, value in arrays.items()}
    payload_sha = array_payload_sha256(canonical)
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    try:
        compression = zipfile.ZIP_DEFLATED if compress else zipfile.ZIP_STORED
        with os.fdopen(fd, "wb") as raw:
            with zipfile.ZipFile(
                raw, mode="w", compression=compression, compresslevel=6
            ) as archive:
                for name in sorted(canonical):
                    info = zipfile.ZipInfo(f"{name}.npy", (1980, 1, 1, 0, 0, 0))
                    info.compress_type = compression
                    info.create_system = 3
                    info.external_attr = 0o100644 << 16
                    archive.writestr(info, _npy_bytes(canonical[name]))
            raw.flush()
            os.fsync(raw.fileno())
        if destination.exists():
            raise CollisionError(f"refusing to replace existing archive: {destination}")
        os.replace(temporary_name, destination)
        _fsync_directory(destination.parent)
    except BaseException:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise
    return {
        "path": destination.name,
        "sha256": file_sha256(destination),
        "payload_sha256": payload_sha,
        "bytes": destination.stat().st_size,
    }


def load_archive(
    path: str | os.PathLike[str], *, expected_sha256: str | None = None
) -> dict[str, np.ndarray]:
    source = Path(path)
    if source.is_symlink() or not source.is_file():
        raise CorpusFormatError(f"archive must be a regular file: {source}")
    if expected_sha256 is not None and file_sha256(source) != expected_sha256:
        raise CorpusFormatError(f"archive SHA-256 mismatch: {source}")
    try:
        with np.load(source, allow_pickle=False) as loaded:
            arrays = {name: _canonical_array(loaded[name]) for name in loaded.files}
    except (OSError, ValueError, zipfile.BadZipFile) as error:
        raise CorpusFormatError(f"cannot read archive {source}: {error}") from error
    return arrays


def write_json_atomic(
    path: str | os.PathLike[str], value: Any, *, replace: bool = True
) -> str:
    destination = Path(path)
    if destination.is_symlink():
        raise CollisionError(f"refusing symlink JSON path: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = canonical_json(value) + b"\n"
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        if not replace and destination.exists():
            raise CollisionError(f"refusing to replace existing JSON: {destination}")
        os.replace(temporary_name, destination)
        _fsync_directory(destination.parent)
    except BaseException:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise
    return sha256_bytes(payload)


def load_json(path: str | os.PathLike[str]) -> Any:
    source = Path(path)
    if source.is_symlink() or not source.is_file():
        raise CorpusFormatError(f"JSON must be a regular file: {source}")
    try:
        with open(source, "rb") as handle:
            return json.load(handle)
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise CorpusFormatError(f"cannot read JSON {source}: {error}") from error


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def metadata_array(metadata: Mapping[str, Any]) -> np.ndarray:
    return np.frombuffer(canonical_json(dict(metadata)), dtype=np.uint8).copy()


def decode_metadata(value: np.ndarray) -> dict[str, Any]:
    value = np.asarray(value)
    if value.ndim != 1 or value.dtype != np.uint8:
        raise CorpusFormatError("metadata_json must be a one-dimensional uint8 array")
    try:
        decoded = json.loads(value.tobytes().decode("ascii"))
    except (UnicodeError, json.JSONDecodeError) as error:
        raise CorpusFormatError("metadata_json is not canonical JSON") from error
    if canonical_json(decoded) != value.tobytes():
        raise CorpusFormatError("metadata_json is not in canonical form")
    if not isinstance(decoded, dict):
        raise CorpusFormatError("metadata_json must encode an object")
    return decoded


def canonical_board_sha256(
    mountains: np.ndarray,
    general_positions: np.ndarray,
    grid_dims: Sequence[int],
) -> str:
    """Hash a physical board invariant to D4 transforms and seat exchange."""

    height, width = (int(grid_dims[0]), int(grid_dims[1]))
    if not (1 <= height <= 21 and 1 <= width <= 21):
        raise ValueError("board dimensions must lie in 1..21")
    mountains = np.asarray(mountains, dtype=bool)
    generals = np.asarray(general_positions, dtype=np.int64)
    if mountains.ndim != 2 or mountains.shape[0] < height or mountains.shape[1] < width:
        raise ValueError("mountain grid is smaller than the active rectangle")
    if generals.shape != (2, 2):
        raise ValueError("general_positions must have shape (2,2)")
    base = np.zeros((height, width), dtype=np.int8)
    base[np.asarray(mountains[:height, :width], dtype=bool)] = -2
    for seat, (row, column) in enumerate(generals):
        if not (0 <= row < height and 0 <= column < width):
            raise ValueError("general lies outside the active rectangle")
        if base[row, column] == -2:
            raise ValueError("general cannot occupy a mountain")
        base[row, column] = seat + 1

    candidates: list[bytes] = []
    for reflect in (False, True):
        reflected = np.fliplr(base) if reflect else base
        for rotations in range(4):
            transformed = np.rot90(reflected, rotations)
            for exchange_seats in (False, True):
                canonical = transformed.copy()
                if exchange_seats:
                    canonical = np.where(
                        canonical == 1,
                        2,
                        np.where(canonical == 2, 1, canonical),
                    ).astype(np.int8)
                header = struct.pack("<HH", *canonical.shape)
                candidates.append(header + canonical.tobytes(order="C"))
    digest = hashlib.sha256(BOARD_DIGEST_DOMAIN)
    digest.update(min(candidates))
    return digest.hexdigest()


def split_for_board(board_sha256: str) -> str:
    if not SHA256_RE.fullmatch(board_sha256):
        raise ValueError("board SHA-256 must be 64 lowercase hexadecimal characters")
    digest = hashlib.sha256(SPLIT_DOMAIN + bytes.fromhex(board_sha256)).digest()
    bucket = int.from_bytes(digest[:8], "little") % 10000
    for name, start, stop in SPLIT_RANGES:
        if start <= bucket < stop:
            return name
    raise AssertionError("split ranges do not cover every bucket")


def board_digest_root(digests: Iterable[str]) -> str:
    normalized = sorted(set(digests))
    for digest in normalized:
        if not SHA256_RE.fullmatch(digest):
            raise ValueError(f"invalid board digest: {digest!r}")
    return sha256_bytes(canonical_json(normalized))


@dataclass(frozen=True)
class Coverage:
    games_started: int = 0
    games_finished: int = 0
    game_turns: int = 0
    actor_turns: int = 0
    move_actions: int = 0
    pass_actions: int = 0
    build_actions: int = 0
    build_eligible: int = 0
    phase_0_49: int = 0
    phase_50_199: int = 0
    phase_200_499: int = 0
    phase_500_799: int = 0
    phase_800_1199: int = 0
    late_actor_turns: int = 0
    terminated_games: int = 0
    truncated_games: int = 0

    def to_dict(self) -> dict[str, int]:
        return {name: int(getattr(self, name)) for name in self.__dataclass_fields__}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "Coverage":
        expected = set(cls.__dataclass_fields__)
        if set(value) != expected:
            raise CorpusFormatError("coverage ledger fields do not match the schema")
        normalized = {}
        for name in expected:
            item = value[name]
            if type(item) is not int or item < 0:
                raise CorpusFormatError(f"coverage {name} must be a nonnegative integer")
            normalized[name] = item
        return cls(**normalized)

    def __add__(self, other: "Coverage") -> "Coverage":
        if not isinstance(other, Coverage):
            return NotImplemented
        return Coverage(
            **{
                name: getattr(self, name) + getattr(other, name)
                for name in self.__dataclass_fields__
            }
        )


def coverage_from_public(arrays: Mapping[str, np.ndarray]) -> Coverage:
    actions = np.asarray(arrays["actions"])
    turns = np.asarray(arrays["wire_turn"])
    if actions.ndim != 4 or actions.shape[-2:] != (2, 5):
        raise CorpusFormatError("actions must have shape (T,B,2,5)")
    if turns.shape != actions.shape[:3]:
        raise CorpusFormatError("wire_turn must have shape (T,B,2)")
    if not np.array_equal(turns[..., 0], turns[..., 1]):
        raise CorpusFormatError("both seats must share each physical turn number")
    physical_turns = turns[..., 0]
    actor_turns = turns.size
    kinds = actions[..., 0]
    terminated = np.asarray(arrays["terminated"], dtype=bool)
    truncated = np.asarray(arrays["truncated"], dtype=bool)
    episode_step = np.asarray(arrays["episode_step"])
    build_eligible = np.asarray(arrays["build_eligible"], dtype=bool)
    expected_tb = actions.shape[:2]
    if terminated.shape != expected_tb or truncated.shape != expected_tb:
        raise CorpusFormatError("done flags must have shape (T,B)")
    if episode_step.shape != expected_tb or build_eligible.shape != actions.shape[:3]:
        raise CorpusFormatError("episode/build coverage shapes are invalid")
    return Coverage(
        games_started=int(np.count_nonzero(episode_step == 0)),
        games_finished=int(np.count_nonzero(terminated | truncated)),
        game_turns=int(np.prod(expected_tb)),
        actor_turns=int(actor_turns),
        move_actions=int(np.count_nonzero(kinds == 0)),
        pass_actions=int(np.count_nonzero(kinds == 1)),
        build_actions=int(np.count_nonzero(kinds == 2)),
        build_eligible=int(np.count_nonzero(build_eligible)),
        phase_0_49=int(2 * np.count_nonzero(physical_turns < 50)),
        phase_50_199=int(2 * np.count_nonzero((physical_turns >= 50) & (physical_turns < 200))),
        phase_200_499=int(2 * np.count_nonzero((physical_turns >= 200) & (physical_turns < 500))),
        phase_500_799=int(2 * np.count_nonzero((physical_turns >= 500) & (physical_turns < 800))),
        phase_800_1199=int(2 * np.count_nonzero(physical_turns >= 800)),
        late_actor_turns=int(2 * np.count_nonzero(physical_turns >= 800)),
        terminated_games=int(np.count_nonzero(terminated)),
        truncated_games=int(np.count_nonzero(truncated)),
    )


def validate_public_payload(arrays: Mapping[str, np.ndarray]) -> dict[str, Any]:
    names = set(arrays)
    missing = PUBLIC_REQUIRED - names
    if missing:
        raise CorpusFormatError(f"public shard is missing members: {sorted(missing)}")
    forbidden = sorted(name for name in names if name.startswith(PUBLIC_FORBIDDEN_PREFIXES))
    if forbidden:
        raise CorpusFormatError(f"public shard leaks privileged members: {forbidden}")
    metadata = decode_metadata(arrays["metadata_json"])
    _validate_shard_metadata(metadata, "public")
    actions = np.asarray(arrays["actions"])
    if actions.dtype.kind not in "iu" or actions.ndim != 4 or actions.shape[-2:] != (2, 5):
        raise CorpusFormatError("public actions must be integer (T,B,2,5)")
    time_steps, lanes = actions.shape[:2]
    grid_shape = (time_steps, lanes, 2, 21, 21)
    for name in ("wire_type", "wire_owner", "wire_army"):
        if np.asarray(arrays[name]).shape != grid_shape:
            raise CorpusFormatError(f"{name} must have shape {grid_shape}")
    scalar_shape = (time_steps, lanes, 2)
    for name in (
        "wire_turn", "wire_my_land", "wire_my_army", "wire_opp_land", "wire_opp_army",
        "build_eligible", "legal_build_count",
    ):
        if np.asarray(arrays[name]).shape != scalar_shape:
            raise CorpusFormatError(f"{name} must have shape {scalar_shape}")
    for name in (
        "behavior_policy_id", "behavior_log_probability", "behavior_value",
        "behavior_value_valid", "terminal_result",
    ):
        if np.asarray(arrays[name]).shape != scalar_shape:
            raise CorpusFormatError(f"{name} must have shape {scalar_shape}")
    for name in ("episode_lane", "episode_sequence", "episode_step", "pool_slot", "terminated", "truncated", "winner"):
        if np.asarray(arrays[name]).shape != (time_steps, lanes):
            raise CorpusFormatError(f"{name} must have shape {(time_steps, lanes)}")
    coverage = coverage_from_public(arrays)
    if metadata.get("coverage") != coverage.to_dict():
        raise CorpusFormatError("public shard coverage metadata is not exact")
    return metadata


def validate_privileged_payload(arrays: Mapping[str, np.ndarray]) -> dict[str, Any]:
    names = set(arrays)
    missing = PRIVILEGED_REQUIRED - names
    if missing:
        raise CorpusFormatError(f"privileged sidecar is missing members: {sorted(missing)}")
    forbidden = sorted(name for name in names if name.startswith(PRIVILEGED_FORBIDDEN_PREFIXES))
    if forbidden:
        raise CorpusFormatError(f"privileged sidecar duplicates public members: {forbidden}")
    metadata = decode_metadata(arrays["metadata_json"])
    _validate_shard_metadata(metadata, "privileged")
    armies = np.asarray(arrays["state_armies"])
    if armies.ndim != 4 or armies.shape[-2:] != (21, 21):
        raise CorpusFormatError("state_armies must have shape (T,B,21,21)")
    time_steps, lanes = armies.shape[:2]
    if np.asarray(arrays["state_ownership"]).shape != (time_steps, lanes, 21, 21):
        raise CorpusFormatError("state_ownership shape mismatch")
    if np.asarray(arrays["state_castles"]).shape != armies.shape:
        raise CorpusFormatError("state_castles shape mismatch")
    if np.asarray(arrays["state_time"]).shape != (time_steps, lanes):
        raise CorpusFormatError("state_time shape mismatch")
    for name in ("priv_next_army", "priv_next_land", "cf_unilateral_army_swing", "cf_unilateral_land_delta", "cf_general_capture", "cf_build_cost"):
        if np.asarray(arrays[name]).shape != (time_steps, lanes, 2):
            raise CorpusFormatError(f"{name} must have shape {(time_steps, lanes, 2)}")
    return metadata


def _validate_shard_metadata(metadata: Mapping[str, Any], kind: str) -> None:
    if metadata.get("format") != FORMAT or metadata.get("version") != FORMAT_VERSION:
        raise CorpusFormatError("shard format/version mismatch")
    if metadata.get("kind") != kind:
        raise CorpusFormatError(f"expected {kind} shard metadata")
    if metadata.get("schema_profile") != SCHEMA_PROFILE:
        raise CorpusFormatError("shard schema profile mismatch")
    if metadata.get("production_admissible") is not PRODUCTION_ADMISSIBLE:
        raise CorpusFormatError("bootstrap shard cannot claim production admission")
    if type(metadata.get("shard_index")) is not int or metadata["shard_index"] < 0:
        raise CorpusFormatError("shard_index must be a nonnegative integer")
    for name in ("contract_sha256", "pair_sha256"):
        if not isinstance(metadata.get(name), str) or not SHA256_RE.fullmatch(metadata[name]):
            raise CorpusFormatError(f"{name} is not a SHA-256")


def shard_pair_sha256(contract_sha256: str, shard_index: int, raw_sha256: str) -> str:
    payload = {
        "contract_sha256": contract_sha256,
        "raw_sha256": raw_sha256,
        "shard_index": shard_index,
    }
    return sha256_bytes(canonical_json(payload))


def content_root(shards: Sequence[Mapping[str, Any]]) -> str:
    digest = hashlib.sha256(CONTENT_ROOT_DOMAIN)
    for entry in shards:
        digest.update(canonical_json(entry))
        digest.update(b"\n")
    return digest.hexdigest()


def extract_excluded_board_digests(paths: Sequence[str | os.PathLike[str]]) -> tuple[tuple[str, ...], tuple[dict[str, Any], ...]]:
    """Extract only explicitly board-named digests from trusted JSON inputs."""

    digests: set[str] = set()
    sources = []
    accepted_keys = {
        "board_sha256",
        "canonical_board_sha256",
        "canonical_initial_board_sha256",
        "initial_board_sha256",
        "board_digests",
    }

    def visit(value: Any, parent_key: str | None = None) -> None:
        if isinstance(value, dict):
            for key, item in value.items():
                visit(item, key)
        elif isinstance(value, list):
            for item in value:
                visit(item, parent_key)
        elif parent_key in accepted_keys and isinstance(value, str) and SHA256_RE.fullmatch(value):
            digests.add(value)

    for raw_path in paths:
        path = Path(raw_path).resolve(strict=True)
        value = load_json(path)
        visit(value)
        sources.append({"path": str(path), "sha256": file_sha256(path)})
    return tuple(sorted(digests)), tuple(sources)
