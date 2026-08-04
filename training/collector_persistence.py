"""Portable, fail-closed persistence for collector continuation snapshots.

The file format deliberately does not use pickle.  A snapshot is one ZIP
container containing a checksummed, versioned JSON manifest and one raw binary
member per named :class:`~training.collector.CollectorState` leaf.  Writes use
a temporary file in the destination directory followed by ``os.replace``, so
an interrupted overwrite leaves the previous checkpoint intact.

Loading reconstructs device arrays, but validating the external reset pool and
environment remains the responsibility of :func:`training.collector.resume`.
That separation lets a checkpoint be inspected without regenerating its pool
while still making an actual continuation fail closed on provenance changes.
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
import zipfile
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from generals.core.game import GameState
from training import build_tracking as BT
from training import collector as R
from training import critic_features as CF
from training import memory as M
from training import wire as W


FORMAT_NAME = "generals-bots.collector-snapshot"
FORMAT_VERSION = 3
_MANIFEST_MEMBER = "manifest.json"
_MANIFEST_DIGEST_MEMBER = "manifest.sha256"


class SnapshotFormatError(ValueError):
    """The snapshot container is corrupt, malformed, or unsupported."""


def _state_items(state: R.CollectorState):
    for field in GameState._fields:
        yield f"state.game_state.{field}", getattr(state.game_state, field)
    for field in W.WireFrame._fields:
        yield f"state.observations.{field}", getattr(state.observations, field)
    for field in M.MemoryState._fields:
        yield (
            f"state.observed_memories.memory.{field}",
            getattr(state.observed_memories.memory, field),
        )
    yield (
        "state.observed_memories.observed_turns",
        state.observed_memories.observed_turns,
    )
    for field in (
        "rng_keys",
        "symmetries",
        "episode_ids",
        "episode_steps",
        "ever_contact",
        "contact_turn",
        "opening_episode",
        "episode_horizon",
        "episode_pbrs_scale",
    ):
        yield f"state.{field}", getattr(state, field)
    for field in BT.BuildTracker._fields:
        yield (
            f"state.build_tracker.{field}",
            getattr(state.build_tracker, field),
        )


_EXPECTED_NAMES = tuple(
    [f"state.game_state.{field}" for field in GameState._fields]
    + [f"state.observations.{field}" for field in W.WireFrame._fields]
    + [
        f"state.observed_memories.memory.{field}"
        for field in M.MemoryState._fields
    ]
    + ["state.observed_memories.observed_turns"]
    + [
        "state.rng_keys",
        "state.symmetries",
        "state.episode_ids",
        "state.episode_steps",
        "state.ever_contact",
        "state.contact_turn",
        "state.opening_episode",
        "state.episode_horizon",
        "state.episode_pbrs_scale",
    ]
    + [
        f"state.build_tracker.{field}"
        for field in BT.BuildTracker._fields
    ]
)

_BOOL_STATE_FIELDS = {
    "ownership",
    "ownership_neutral",
    "generals",
    "castles",
    "mountains",
    "passable",
}
_BOOL_MEMORY_FIELDS = {
    "initial_mountains",
    "known_castles",
    "enemy_general",
    "ever_seen",
}
_EXPECTED_DTYPES = {
    **{
        f"state.game_state.{field}": np.dtype(
            np.bool_ if field in _BOOL_STATE_FIELDS else np.int32
        )
        for field in GameState._fields
    },
    **{
        f"state.observations.{field}": np.dtype(np.int32)
        for field in W.WireFrame._fields
    },
    **{
        f"state.observed_memories.memory.{field}": np.dtype(
            np.bool_ if field in _BOOL_MEMORY_FIELDS else np.int32
        )
        for field in M.MemoryState._fields
    },
    "state.observed_memories.observed_turns": np.dtype(np.int32),
    "state.symmetries": np.dtype(np.int32),
    "state.episode_ids": np.dtype(np.int32),
    "state.episode_steps": np.dtype(np.int32),
    "state.ever_contact": np.dtype(np.bool_),
    "state.contact_turn": np.dtype(np.int32),
    "state.opening_episode": np.dtype(np.bool_),
    "state.episode_horizon": np.dtype(np.int32),
    "state.episode_pbrs_scale": np.dtype(np.float32),
    **{
        f"state.build_tracker.{field}": np.dtype(
            np.bool_ if field in ("occupied", "owned") else np.int32
        )
        for field in BT.BuildTracker._fields
    },
}


def _json_bytes(value) -> bytes:
    return json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


def _reject_nonfinite_json(token):
    raise SnapshotFormatError(
        f"collector snapshot manifest contains invalid JSON value {token}"
    )


def _tuple_tree(value):
    if isinstance(value, list):
        return tuple(_tuple_tree(item) for item in value)
    if value is None or type(value) in (bool, int, float, str):
        return value
    raise SnapshotFormatError(
        "collector snapshot environment signature contains an invalid value"
    )


def _require_exact_keys(value, expected, context):
    if type(value) is not dict:
        raise SnapshotFormatError(f"collector snapshot {context} must be an object")
    actual = set(value)
    expected = set(expected)
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        raise SnapshotFormatError(
            f"collector snapshot {context} fields mismatch: "
            f"missing={missing}, extra={extra}"
        )


def _require_int(value, context):
    if type(value) is not int:
        raise SnapshotFormatError(f"collector snapshot {context} must be an integer")
    return value


def _encode_leaf(name, value, member):
    dtype = value.dtype
    shape = tuple(int(dimension) for dimension in value.shape)
    if jax.dtypes.issubdtype(dtype, jax.dtypes.prng_key):
        storage = np.asarray(jax.device_get(jax.random.key_data(value)))
        encoding = "jax_prng_key"
        extra = {"prng_impl": str(jax.random.key_impl(value))}
        logical_dtype = str(dtype)
    else:
        storage = np.asarray(jax.device_get(value))
        if storage.dtype.hasobject:
            raise TypeError(f"collector snapshot leaf {name} cannot use object dtype")
        encoding = "raw"
        extra = {}
        logical_dtype = storage.dtype.str

    storage = np.ascontiguousarray(storage)
    payload = storage.tobytes(order="C")
    entry = {
        "name": name,
        "member": member,
        "encoding": encoding,
        "dtype": logical_dtype,
        "shape": list(shape),
        "storage_dtype": storage.dtype.str,
        "storage_shape": list(storage.shape),
        "nbytes": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
        **extra,
    }
    return entry, payload


def _validate_semantic_dtype(name, value):
    if name == "state.rng_keys":
        if jax.dtypes.issubdtype(value.dtype, jax.dtypes.prng_key):
            return
        if np.dtype(value.dtype) == np.dtype(np.uint32):
            return
        raise TypeError(
            "collector snapshot rng_keys must use uint32 or a JAX PRNG key dtype"
        )
    expected = _EXPECTED_DTYPES[name]
    if np.dtype(value.dtype) != expected:
        raise TypeError(
            f"collector snapshot leaf {name} must have dtype {expected}, "
            f"got {value.dtype}"
        )


def _metadata(saved: R.CollectorSnapshot):
    return {
        "pool_size": saved.pool_size,
        "pool_sha256": saved.pool_sha256,
        "environment_signature": saved.environment_signature,
        "snapshot_version": saved.snapshot_version,
        "collector_state_version": saved.collector_state_version,
        "wire_abi_version": saved.wire_abi_version,
        "memory_abi_version": saved.memory_abi_version,
    }


def _fsync(path: Path):
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def save_snapshot(path: str | os.PathLike, saved: R.CollectorSnapshot) -> None:
    """Atomically persist ``saved`` without pickle or dtype coercion."""
    if not isinstance(saved, R.CollectorSnapshot):
        raise TypeError("save_snapshot requires a CollectorSnapshot")
    R._validate_collector_state(saved.state)

    state_items = tuple(_state_items(saved.state))
    if tuple(name for name, _ in state_items) != _EXPECTED_NAMES:
        raise TypeError("collector state leaf schema does not match the persistence ABI")
    encoded = []
    entries = []
    for index, (name, value) in enumerate(state_items):
        _validate_semantic_dtype(name, value)
        member = f"leaves/{index:03d}.bin"
        entry, payload = _encode_leaf(name, value, member)
        entries.append(entry)
        encoded.append((member, payload))

    manifest = {
        "format": FORMAT_NAME,
        "format_version": FORMAT_VERSION,
        "metadata": _metadata(saved),
        "leaves": entries,
    }
    manifest_payload = _json_bytes(manifest)
    manifest_digest = hashlib.sha256(manifest_payload).hexdigest().encode("ascii")

    destination = Path(path)
    if destination.name in ("", ".", ".."):
        raise ValueError("collector snapshot path must name a file")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix=f".{destination.name}.",
            suffix=".tmp",
            dir=destination.parent,
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
        with zipfile.ZipFile(
            temporary, mode="w", compression=zipfile.ZIP_STORED
        ) as archive:
            archive.writestr(_MANIFEST_MEMBER, manifest_payload)
            archive.writestr(_MANIFEST_DIGEST_MEMBER, manifest_digest)
            for member, payload in encoded:
                archive.writestr(member, payload)
        _fsync(temporary)
        os.replace(temporary, destination)
        temporary = None
        _fsync(destination.parent)
    finally:
        if temporary is not None:
            try:
                temporary.unlink()
            except FileNotFoundError:
                pass


def _read_manifest(archive: zipfile.ZipFile):
    names = archive.namelist()
    if len(names) != len(set(names)):
        raise SnapshotFormatError("collector snapshot contains duplicate members")
    try:
        manifest_payload = archive.read(_MANIFEST_MEMBER)
        expected_digest = archive.read(_MANIFEST_DIGEST_MEMBER)
    except KeyError as error:
        raise SnapshotFormatError(
            f"collector snapshot is missing {error.args[0]}"
        ) from error
    actual_digest = hashlib.sha256(manifest_payload).hexdigest().encode("ascii")
    if expected_digest != actual_digest:
        raise SnapshotFormatError("collector snapshot manifest checksum mismatch")
    try:
        manifest = json.loads(
            manifest_payload,
            parse_constant=_reject_nonfinite_json,
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise SnapshotFormatError("collector snapshot manifest is not valid JSON") from error
    return manifest, names


def _validate_manifest(manifest, archive_names):
    _require_exact_keys(
        manifest,
        ("format", "format_version", "metadata", "leaves"),
        "manifest",
    )
    if manifest["format"] != FORMAT_NAME:
        raise SnapshotFormatError(
            f"unknown collector snapshot format {manifest['format']!r}"
        )
    _require_int(manifest["format_version"], "format version")
    if manifest["format_version"] != FORMAT_VERSION:
        raise SnapshotFormatError(
            "unsupported collector snapshot format version "
            f"{manifest['format_version']!r}"
        )

    metadata = manifest["metadata"]
    metadata_fields = (
        "pool_size",
        "pool_sha256",
        "environment_signature",
        "snapshot_version",
        "collector_state_version",
        "wire_abi_version",
        "memory_abi_version",
    )
    _require_exact_keys(metadata, metadata_fields, "metadata")
    for field in (
        "pool_size",
        "snapshot_version",
        "collector_state_version",
        "wire_abi_version",
        "memory_abi_version",
    ):
        _require_int(metadata[field], f"metadata {field}")
    pool_sha256 = metadata["pool_sha256"]
    if type(pool_sha256) is not str or len(pool_sha256) != 64:
        raise SnapshotFormatError(
            "collector snapshot metadata pool_sha256 must be a SHA-256 digest"
        )
    try:
        int(pool_sha256, 16)
    except ValueError as error:
        raise SnapshotFormatError(
            "collector snapshot metadata pool_sha256 must be a SHA-256 digest"
        ) from error
    signature = _tuple_tree(metadata["environment_signature"])
    if type(signature) is not tuple:
        raise SnapshotFormatError(
            "collector snapshot metadata environment_signature must be a tuple tree"
        )

    leaves = manifest["leaves"]
    if type(leaves) is not list:
        raise SnapshotFormatError("collector snapshot leaves must be an array")
    if len(leaves) != len(_EXPECTED_NAMES):
        raise SnapshotFormatError(
            f"collector snapshot must contain {len(_EXPECTED_NAMES)} leaves, "
            f"got {len(leaves)}"
        )
    expected_members = {_MANIFEST_MEMBER, _MANIFEST_DIGEST_MEMBER}
    for index, (entry, expected_name) in enumerate(zip(leaves, _EXPECTED_NAMES)):
        common = (
            "name",
            "member",
            "encoding",
            "dtype",
            "shape",
            "storage_dtype",
            "storage_shape",
            "nbytes",
            "sha256",
        )
        if type(entry) is not dict:
            raise SnapshotFormatError(
                f"collector snapshot leaf {index} must be an object"
            )
        encoding = entry.get("encoding")
        expected_keys = common + (("prng_impl",) if encoding == "jax_prng_key" else ())
        _require_exact_keys(entry, expected_keys, f"leaf {index}")
        if entry["name"] != expected_name:
            raise SnapshotFormatError(
                f"collector snapshot leaf {index} must be named {expected_name!r}, "
                f"got {entry['name']!r}"
            )
        expected_member = f"leaves/{index:03d}.bin"
        if entry["member"] != expected_member:
            raise SnapshotFormatError(
                f"collector snapshot leaf {expected_name} has invalid member name"
            )
        expected_members.add(expected_member)
        if encoding not in ("raw", "jax_prng_key"):
            raise SnapshotFormatError(
                f"collector snapshot leaf {expected_name} has unknown encoding {encoding!r}"
            )
        for field in ("shape", "storage_shape"):
            dimensions = entry[field]
            if type(dimensions) is not list or any(
                type(dimension) is not int or dimension < 0
                for dimension in dimensions
            ):
                raise SnapshotFormatError(
                    f"collector snapshot leaf {expected_name} has invalid {field}"
                )
        nbytes = _require_int(entry["nbytes"], f"leaf {expected_name} nbytes")
        if nbytes < 0:
            raise SnapshotFormatError(
                f"collector snapshot leaf {expected_name} has negative nbytes"
            )
        if type(entry["sha256"]) is not str or len(entry["sha256"]) != 64:
            raise SnapshotFormatError(
                f"collector snapshot leaf {expected_name} has invalid checksum"
            )
        try:
            storage_dtype = np.dtype(entry["storage_dtype"])
        except (TypeError, ValueError) as error:
            raise SnapshotFormatError(
                f"collector snapshot leaf {expected_name} has invalid storage dtype"
            ) from error
        expected_nbytes = int(
            storage_dtype.itemsize * np.prod(entry["storage_shape"], dtype=np.int64)
        )
        if nbytes != expected_nbytes:
            raise SnapshotFormatError(
                f"collector snapshot leaf {expected_name} byte count is inconsistent"
            )

    actual_members = set(archive_names)
    if actual_members != expected_members:
        raise SnapshotFormatError(
            "collector snapshot archive members mismatch: "
            f"missing={sorted(expected_members - actual_members)}, "
            f"extra={sorted(actual_members - expected_members)}"
        )
    return metadata, leaves, signature


def _decode_leaf(archive, entry):
    name = entry["name"]
    info = archive.getinfo(entry["member"])
    if info.file_size != entry["nbytes"]:
        raise SnapshotFormatError(
            f"collector snapshot leaf {name} archive size mismatch"
        )
    payload = archive.read(entry["member"])
    if hashlib.sha256(payload).hexdigest() != entry["sha256"]:
        raise SnapshotFormatError(f"collector snapshot leaf {name} checksum mismatch")
    storage_dtype = np.dtype(entry["storage_dtype"])
    storage = np.frombuffer(payload, dtype=storage_dtype).reshape(
        tuple(entry["storage_shape"])
    ).copy()
    if entry["encoding"] == "jax_prng_key":
        try:
            value = jax.random.wrap_key_data(storage, impl=entry["prng_impl"])
        except (TypeError, ValueError) as error:
            raise SnapshotFormatError(
                f"collector snapshot leaf {name} has invalid PRNG metadata"
            ) from error
        if str(value.dtype) != entry["dtype"]:
            raise SnapshotFormatError(
                f"collector snapshot leaf {name} PRNG dtype mismatch"
            )
    else:
        try:
            logical_dtype = np.dtype(entry["dtype"])
        except (TypeError, ValueError) as error:
            raise SnapshotFormatError(
                f"collector snapshot leaf {name} has invalid dtype"
            ) from error
        if logical_dtype != storage_dtype:
            raise SnapshotFormatError(
                f"collector snapshot leaf {name} logical/storage dtype mismatch"
            )
        value = jnp.asarray(storage)
        if np.dtype(value.dtype) != logical_dtype:
            raise SnapshotFormatError(
                f"collector snapshot leaf {name} dtype is unsupported by this JAX process"
            )
    if tuple(value.shape) != tuple(entry["shape"]):
        raise SnapshotFormatError(f"collector snapshot leaf {name} shape mismatch")
    try:
        _validate_semantic_dtype(name, value)
    except TypeError as error:
        raise SnapshotFormatError(str(error)) from error
    return value


def _reconstruct_state(values):
    def fields(prefix, node_type):
        return {
            field: values[f"{prefix}.{field}"] for field in node_type._fields
        }

    game_state = GameState(**fields("state.game_state", GameState))
    observations = W.WireFrame(**fields("state.observations", W.WireFrame))
    memory = M.MemoryState(
        **fields("state.observed_memories.memory", M.MemoryState)
    )
    observed_memories = CF.ObservedMemories(
        memory=memory,
        observed_turns=values["state.observed_memories.observed_turns"],
    )
    build_tracker = BT.BuildTracker(
        **{
            field: values[f"state.build_tracker.{field}"]
            for field in BT.BuildTracker._fields
        }
    )
    return R.CollectorState(
        game_state=game_state,
        observations=observations,
        observed_memories=observed_memories,
        rng_keys=values["state.rng_keys"],
        symmetries=values["state.symmetries"],
        episode_ids=values["state.episode_ids"],
        episode_steps=values["state.episode_steps"],
        ever_contact=values["state.ever_contact"],
        contact_turn=values["state.contact_turn"],
        opening_episode=values["state.opening_episode"],
        episode_horizon=values["state.episode_horizon"],
        episode_pbrs_scale=values["state.episode_pbrs_scale"],
        build_tracker=build_tracker,
    )


def load_snapshot(path: str | os.PathLike) -> R.CollectorSnapshot:
    """Load one snapshot, verifying the complete container before use."""
    try:
        with zipfile.ZipFile(Path(path), mode="r") as archive:
            manifest, archive_names = _read_manifest(archive)
            metadata, leaves, signature = _validate_manifest(
                manifest, archive_names
            )
            values = {
                entry["name"]: _decode_leaf(archive, entry)
                for entry in leaves
            }
    except (zipfile.BadZipFile, RuntimeError, EOFError) as error:
        raise SnapshotFormatError("collector snapshot archive is corrupt") from error

    state = _reconstruct_state(values)
    try:
        R._validate_collector_state(state)
    except (TypeError, ValueError) as error:
        raise SnapshotFormatError(
            f"collector snapshot state validation failed: {error}"
        ) from error
    return R.CollectorSnapshot(
        state=state,
        pool_size=metadata["pool_size"],
        pool_sha256=metadata["pool_sha256"],
        environment_signature=signature,
        snapshot_version=metadata["snapshot_version"],
        collector_state_version=metadata["collector_state_version"],
        wire_abi_version=metadata["wire_abi_version"],
        memory_abi_version=metadata["memory_abi_version"],
    )
