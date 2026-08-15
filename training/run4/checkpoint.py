"""Portable, self-contained Run4 checkpoints.

The legacy checkpoint schema intentionally hard-codes the Atlas CNN.  Run4
uses a separate format that can represent the Transformer, EMA/Adam state,
collector history, and reset pool without pickle.  Array payloads are stored
as individual ``.npy`` members in a ZIP and bound by a strict JSON manifest.
Writes are atomic and loads reject duplicate members, unknown node kinds,
shape/dtype drift, non-finite floating-point state, and digest mismatches.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import re
import tempfile
import zipfile
from pathlib import Path
from typing import Any, Mapping, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from generals.core.game import GameState
from training.memory import MemoryState
from training.wire import WireFrame
from training.run4.config import Run4Config


FORMAT_NAME = "generals-bots.run4-checkpoint"
LEGACY_FORMAT_VERSION = 1
FORMAT_VERSION = 2
MANIFEST_MEMBER = "manifest.json"
MANIFEST_DIGEST_MEMBER = "manifest.sha256"
MAX_MEMBERS = 20_000
MAX_ARRAY_BYTES = 2 << 30
MAX_TOTAL_BYTES = 32 << 30
MAX_MANIFEST_BYTES = 64 << 20
MAX_NPY_OVERHEAD = 1 << 20
ARRAY_MEMBER_PATTERN = re.compile(r"arrays/[0-9]{5}\.npy\Z")
SHA256_PATTERN = re.compile(r"[0-9a-f]{64}\Z")


class CheckpointFormatError(ValueError):
    """The checkpoint is corrupt, incompatible, or not safely representable."""


class _LegacyLearnerState(NamedTuple):
    """Closed v1 learner schema used only while decoding old checkpoints."""

    online_params: object
    ema_params: object
    optimizer: object
    update_step: object
    rng_key: object


def _json_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


def _strict_json_loads(payload: bytes, context: str) -> Any:
    def duplicate_guard(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise CheckpointFormatError(
                    f"{context} contains duplicate key {key!r}"
                )
            result[key] = value
        return result

    def reject_constant(token):
        raise CheckpointFormatError(f"{context} contains invalid value {token}")

    try:
        return json.loads(
            payload,
            object_pairs_hook=duplicate_guard,
            parse_constant=reject_constant,
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise CheckpointFormatError(f"{context} is not valid UTF-8 JSON") from error


def _validate_metadata(value: Any, context: str = "metadata") -> Any:
    if value is None or type(value) in (bool, int, str):
        return value
    if type(value) is float:
        if not math.isfinite(value):
            raise TypeError(f"{context} contains a non-finite float")
        return value
    if type(value) is list:
        return [
            _validate_metadata(item, f"{context}[{index}]")
            for index, item in enumerate(value)
        ]
    if type(value) is dict:
        if any(type(key) is not str for key in value):
            raise TypeError(f"{context} object keys must be strings")
        return {
            key: _validate_metadata(item, f"{context}.{key}")
            for key, item in value.items()
        }
    raise TypeError(f"{context} must contain only strict JSON values")


def _host_array(value: Any, path: str) -> tuple[np.ndarray, str]:
    if isinstance(value, jax.core.Tracer):
        raise TypeError(f"checkpoint leaf {path} must be concrete")
    if hasattr(value, "dtype") and jax.dtypes.issubdtype(
        value.dtype, jax.dtypes.prng_key
    ):
        raise TypeError(
            f"checkpoint leaf {path} uses a typed PRNG key; "
            "typed PRNG keys are not supported; use legacy uint32 keys"
        )
    try:
        array = np.asarray(jax.device_get(value))
    except (TypeError, ValueError) as error:
        raise TypeError(f"checkpoint leaf {path} is not an array") from error
    if array.dtype.hasobject:
        raise TypeError(f"checkpoint leaf {path} cannot have object dtype")
    logical_dtype = str(array.dtype)
    is_bfloat16 = logical_dtype == "bfloat16"
    if not is_bfloat16 and array.dtype.kind not in "biufc":
        raise TypeError(
            f"checkpoint leaf {path} uses unsupported dtype {array.dtype}"
        )
    if array.nbytes > MAX_ARRAY_BYTES:
        raise TypeError(f"checkpoint leaf {path} exceeds the array size limit")
    if is_bfloat16:
        finite = np.asarray(jax.device_get(jnp.isfinite(jnp.asarray(value))))
    elif array.dtype.kind in "fc":
        finite = np.isfinite(array)
    else:
        finite = np.ones((), dtype=bool)
    if not np.all(finite):
        raise TypeError(f"checkpoint leaf {path} contains non-finite values")
    if is_bfloat16:
        contiguous = np.array(array, copy=True, order="C")
        storage = contiguous.view(np.uint16).astype(np.dtype("<u2"), copy=False)
        return np.array(storage, copy=True, order="C"), "bfloat16"
    dtype = array.dtype
    if dtype.byteorder != "|":
        dtype = dtype.newbyteorder("<")
    storage = np.array(array.astype(dtype, copy=False), copy=True, order="C")
    return storage, str(storage.dtype)


def _tree_descriptor(
    value: Any,
    arrays: list[tuple[str, bytes]],
    path: str = "state",
) -> dict[str, Any]:
    """Encode a closed tree language; executable Python objects are forbidden."""
    if isinstance(value, tuple) and hasattr(value, "_fields"):
        fields = tuple(value._fields)
        if any(type(field) is not str for field in fields):
            raise TypeError(f"checkpoint named tuple {path} has invalid fields")
        return {
            "kind": "namedtuple",
            "type": type(value).__name__,
            "fields": list(fields),
            "children": [
                _tree_descriptor(getattr(value, field), arrays, f"{path}.{field}")
                for field in fields
            ],
        }
    if type(value) is dict:
        if any(type(key) is not str for key in value):
            raise TypeError(f"checkpoint dictionary {path} requires string keys")
        keys = sorted(value)
        return {
            "kind": "dict",
            "keys": keys,
            "children": [
                _tree_descriptor(value[key], arrays, f"{path}.{key}")
                for key in keys
            ],
        }
    if type(value) in (list, tuple):
        return {
            "kind": "list" if type(value) is list else "tuple",
            "children": [
                _tree_descriptor(item, arrays, f"{path}.{index}")
                for index, item in enumerate(value)
            ],
        }
    if value is None or type(value) in (bool, int, float, str):
        literal = _validate_metadata(value, path)
        return {"kind": "literal", "value": literal}

    array, logical_dtype = _host_array(value, path)
    member = f"arrays/{len(arrays):05d}.npy"
    buffer = io.BytesIO()
    np.lib.format.write_array(buffer, array, allow_pickle=False)
    payload = buffer.getvalue()
    arrays.append((member, payload))
    return {
        "kind": "array",
        "member": member,
        "dtype": logical_dtype,
        "storage_dtype": array.dtype.str,
        "shape": list(array.shape),
        "nbytes": int(array.nbytes),
        "sha256": hashlib.sha256(array.tobytes(order="C")).hexdigest(),
    }


def _require_exact(value: Any, keys: set[str], context: str) -> dict:
    if type(value) is not dict or set(value) != keys:
        actual = sorted(value) if type(value) is dict else type(value).__name__
        raise CheckpointFormatError(
            f"checkpoint {context} fields mismatch: got {actual}, "
            f"expected {sorted(keys)}"
        )
    return value


def _decode_tree(
    descriptor: Any,
    archive: zipfile.ZipFile,
    registry: Mapping[str, type],
    seen_members: set[str],
    path: str = "state",
) -> Any:
    if type(descriptor) is not dict or type(descriptor.get("kind")) is not str:
        raise CheckpointFormatError(f"checkpoint tree node {path} is invalid")
    kind = descriptor["kind"]
    if kind == "literal":
        _require_exact(descriptor, {"kind", "value"}, path)
        try:
            return _validate_metadata(descriptor["value"], path)
        except TypeError as error:
            raise CheckpointFormatError(
                f"checkpoint literal {path} is invalid"
            ) from error
    if kind in ("list", "tuple"):
        _require_exact(descriptor, {"kind", "children"}, path)
        children = descriptor["children"]
        if type(children) is not list:
            raise CheckpointFormatError(f"checkpoint node {path} children invalid")
        result = [
            _decode_tree(child, archive, registry, seen_members, f"{path}.{index}")
            for index, child in enumerate(children)
        ]
        return result if kind == "list" else tuple(result)
    if kind == "dict":
        _require_exact(descriptor, {"kind", "keys", "children"}, path)
        keys, children = descriptor["keys"], descriptor["children"]
        if (
            type(keys) is not list
            or type(children) is not list
            or len(keys) != len(children)
            or any(type(key) is not str for key in keys)
            or keys != sorted(set(keys))
        ):
            raise CheckpointFormatError(f"checkpoint dictionary {path} invalid")
        return {
            key: _decode_tree(
                child, archive, registry, seen_members, f"{path}.{key}"
            )
            for key, child in zip(keys, children)
        }
    if kind == "namedtuple":
        _require_exact(
            descriptor, {"kind", "type", "fields", "children"}, path
        )
        type_name = descriptor["type"]
        fields, children = descriptor["fields"], descriptor["children"]
        if type(type_name) is not str or type_name not in registry:
            raise CheckpointFormatError(
                f"checkpoint named tuple {path} uses unknown type {type_name!r}"
            )
        cls = registry[type_name]
        expected_fields = list(getattr(cls, "_fields", ()))
        if type(fields) is not list or type(children) is not list or fields != expected_fields:
            raise CheckpointFormatError(
                f"checkpoint named tuple {path} field schema mismatch"
            )
        if len(children) != len(expected_fields):
            raise CheckpointFormatError(
                f"checkpoint named tuple {path} child count mismatch"
            )
        values = [
            _decode_tree(child, archive, registry, seen_members, f"{path}.{field}")
            for field, child in zip(fields, children)
        ]
        return cls(*values)
    if kind != "array":
        raise CheckpointFormatError(
            f"checkpoint tree node {path} has unknown kind {kind!r}"
        )

    _require_exact(
        descriptor,
        {
            "kind",
            "member",
            "dtype",
            "storage_dtype",
            "shape",
            "nbytes",
            "sha256",
        },
        path,
    )
    member = descriptor["member"]
    if (
        type(member) is not str
        or ARRAY_MEMBER_PATTERN.fullmatch(member) is None
        or member in seen_members
    ):
        raise CheckpointFormatError(f"checkpoint array member for {path} invalid")
    seen_members.add(member)
    try:
        member_info = archive.getinfo(member)
    except KeyError as error:
        raise CheckpointFormatError(
            f"checkpoint array member {member!r} is missing"
        ) from error
    if member_info.file_size > MAX_ARRAY_BYTES + MAX_NPY_OVERHEAD:
        raise CheckpointFormatError(
            f"checkpoint array member {member!r} exceeds the payload size limit"
        )
    payload = archive.read(member)
    buffer = io.BytesIO(payload)
    try:
        array = np.lib.format.read_array(buffer, allow_pickle=False)
    except (ValueError, EOFError) as error:
        raise CheckpointFormatError(
            f"checkpoint array member {member!r} is invalid"
        ) from error
    if buffer.tell() != len(payload):
        raise CheckpointFormatError(
            f"checkpoint array member {member!r} has trailing bytes"
        )
    if array.dtype.hasobject or array.dtype.kind not in "biufc":
        raise CheckpointFormatError(
            f"checkpoint array {path} uses unsupported dtype {array.dtype}"
        )
    expected_shape = descriptor["shape"]
    logical_dtype = descriptor["dtype"]
    storage_dtype = descriptor["storage_dtype"]
    nbytes = descriptor["nbytes"]
    checksum = descriptor["sha256"]
    if (
        type(expected_shape) is not list
        or any(type(size) is not int or size < 0 for size in expected_shape)
        or type(logical_dtype) is not str
        or type(storage_dtype) is not str
        or type(nbytes) is not int
        or nbytes < 0
        or nbytes > MAX_ARRAY_BYTES
        or type(checksum) is not str
        or SHA256_PATTERN.fullmatch(checksum) is None
        or list(array.shape) != expected_shape
        or array.dtype.str != storage_dtype
        or int(array.nbytes) != nbytes
        or array.nbytes > MAX_ARRAY_BYTES
        or hashlib.sha256(array.tobytes(order="C")).hexdigest()
        != checksum
    ):
        raise CheckpointFormatError(f"checkpoint array {path} metadata mismatch")
    if logical_dtype == "bfloat16":
        if array.dtype.kind != "u" or array.dtype.itemsize != 2:
            raise CheckpointFormatError(
                f"checkpoint bfloat16 array {path} has invalid storage dtype"
            )
        result = jnp.asarray(array, dtype=jnp.uint16).view(jnp.bfloat16)
        finite = np.asarray(jax.device_get(jnp.isfinite(result)))
    else:
        result = jnp.asarray(array)
        if str(result.dtype) != logical_dtype:
            raise CheckpointFormatError(
                f"checkpoint array {path} logical dtype mismatch"
            )
        finite = (
            np.asarray(jax.device_get(jnp.isfinite(result)))
            if array.dtype.kind in "fc"
            else np.ones((), dtype=bool)
        )
    if not np.all(finite):
        raise CheckpointFormatError(f"checkpoint array {path} is non-finite")
    return result


def _migrate_legacy_state(value: Any, actor_samples_per_update: int) -> Any:
    """Replace decoded v1 learner nodes with the v2 sample-clock schema."""

    if isinstance(value, _LegacyLearnerState):
        from training.run4.learner import LearnerState

        update_array = np.asarray(jax.device_get(value.update_step))
        if (
            update_array.shape != ()
            or not np.issubdtype(update_array.dtype, np.integer)
            or int(update_array) < 0
        ):
            raise CheckpointFormatError(
                "legacy Run4 learner update counter is invalid"
            )
        sample_count = int(update_array) * actor_samples_per_update
        if sample_count > np.iinfo(np.uint32).max:
            raise CheckpointFormatError(
                "legacy Run4 learner sample counter exceeds uint32 capacity"
            )
        samples = jnp.asarray(sample_count, dtype=jnp.uint32)
        return LearnerState(
            value.online_params,
            value.ema_params,
            value.optimizer,
            value.update_step,
            samples,
            value.rng_key,
        )
    if type(value) is dict:
        return {
            key: _migrate_legacy_state(child, actor_samples_per_update)
            for key, child in value.items()
        }
    if type(value) is list:
        return [
            _migrate_legacy_state(child, actor_samples_per_update)
            for child in value
        ]
    if type(value) is tuple and not hasattr(value, "_fields"):
        return tuple(
            _migrate_legacy_state(child, actor_samples_per_update)
            for child in value
        )
    if isinstance(value, tuple) and hasattr(value, "_fields"):
        return type(value)(
            *(
                _migrate_legacy_state(child, actor_samples_per_update)
                for child in value
            )
        )
    return value


def default_registry() -> dict[str, type]:
    """Return the closed set of Run4 named tuples accepted during load."""
    # Lazy imports avoid checkpoint/training initialization cycles.
    from training.run4.history import HistoryState, Run4Inputs
    from training.run4.learner import AdamState, LearnerState
    from training.run4.network import Run4Outputs
    from training.run4.rollout import CollectorState, RolloutBatch, TrainState

    types = (
        GameState,
        WireFrame,
        MemoryState,
        HistoryState,
        Run4Inputs,
        AdamState,
        LearnerState,
        Run4Outputs,
        CollectorState,
        RolloutBatch,
        TrainState,
    )
    return {cls.__name__: cls for cls in types}


def save(
    path: str | Path,
    state: Any,
    config: Run4Config,
    *,
    metadata: Mapping[str, Any] | None = None,
) -> str:
    """Atomically save one exact-resume state and return its SHA-256 digest."""
    if not isinstance(config, Run4Config):
        raise TypeError("checkpoint config must be a Run4Config")
    destination = Path(path)
    if destination.exists() and destination.is_symlink():
        raise ValueError("checkpoint destination must not be a symlink")
    destination.parent.mkdir(parents=True, exist_ok=True)
    clean_metadata = _validate_metadata(dict(metadata or {}))
    arrays: list[tuple[str, bytes]] = []
    state_descriptor = _tree_descriptor(state, arrays)
    if len(arrays) + 2 > MAX_MEMBERS:
        raise TypeError("checkpoint contains too many array leaves")
    total_payload = sum(len(payload) for _, payload in arrays)
    if total_payload > MAX_TOTAL_BYTES:
        raise TypeError("checkpoint exceeds the total size limit")
    manifest = {
        "format": FORMAT_NAME,
        "version": FORMAT_VERSION,
        "config": config.to_dict(),
        "metadata": clean_metadata,
        "state": state_descriptor,
    }
    manifest_payload = _json_bytes(manifest)
    if len(manifest_payload) > MAX_MANIFEST_BYTES:
        raise TypeError("checkpoint manifest exceeds the size limit")
    if total_payload + len(manifest_payload) + 65 > MAX_TOTAL_BYTES:
        raise TypeError("checkpoint exceeds the total size limit")
    manifest_digest = hashlib.sha256(manifest_payload).hexdigest()

    fd, temporary_name = tempfile.mkstemp(
        dir=destination.parent,
        prefix=f".{destination.name}.",
        suffix=".tmp",
    )
    try:
        with os.fdopen(fd, "wb") as raw:
            with zipfile.ZipFile(
                raw, mode="w", compression=zipfile.ZIP_STORED, allowZip64=True
            ) as archive:
                archive.writestr(MANIFEST_MEMBER, manifest_payload)
                archive.writestr(MANIFEST_DIGEST_MEMBER, manifest_digest + "\n")
                for member, payload in arrays:
                    archive.writestr(member, payload)
            raw.flush()
            os.fsync(raw.fileno())
        os.replace(temporary_name, destination)
        directory_fd = os.open(destination.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    except BaseException:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise

    digest = hashlib.sha256()
    with destination.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load(
    path: str | Path,
    *,
    registry: Mapping[str, type] | None = None,
) -> tuple[Any, Run4Config, dict[str, Any]]:
    """Load and validate a checkpoint without executing serialized code."""
    source = Path(path)
    if source.is_symlink():
        raise CheckpointFormatError("checkpoint source must not be a symlink")
    try:
        with zipfile.ZipFile(source, "r", allowZip64=True) as archive:
            infos = archive.infolist()
            names = [info.filename for info in infos]
            if len(names) > MAX_MEMBERS or len(names) != len(set(names)):
                raise CheckpointFormatError(
                    "checkpoint has too many or duplicate ZIP members"
                )
            if MANIFEST_MEMBER not in names or MANIFEST_DIGEST_MEMBER not in names:
                raise CheckpointFormatError("checkpoint manifest is missing")
            if sum(info.file_size for info in infos) > MAX_TOTAL_BYTES:
                raise CheckpointFormatError("checkpoint exceeds the total size limit")
            if archive.getinfo(MANIFEST_MEMBER).file_size > MAX_MANIFEST_BYTES:
                raise CheckpointFormatError("checkpoint manifest exceeds the size limit")
            if archive.getinfo(MANIFEST_DIGEST_MEMBER).file_size != 65:
                raise CheckpointFormatError(
                    "checkpoint manifest digest has an invalid size"
                )
            manifest_payload = archive.read(MANIFEST_MEMBER)
            try:
                digest_payload = archive.read(MANIFEST_DIGEST_MEMBER)
                declared_digest = digest_payload.decode("ascii")
            except UnicodeDecodeError as error:
                raise CheckpointFormatError(
                    "checkpoint manifest digest is not ASCII"
                ) from error
            if (
                re.fullmatch(r"[0-9a-f]{64}\n", declared_digest) is None
                or declared_digest[:-1]
                != hashlib.sha256(manifest_payload).hexdigest()
            ):
                raise CheckpointFormatError("checkpoint manifest digest mismatch")
            manifest = _strict_json_loads(manifest_payload, "checkpoint manifest")
            _require_exact(
                manifest,
                {"format", "version", "config", "metadata", "state"},
                "manifest",
            )
            checkpoint_version = manifest["version"]
            if manifest["format"] != FORMAT_NAME or checkpoint_version not in (
                LEGACY_FORMAT_VERSION,
                FORMAT_VERSION,
            ):
                raise CheckpointFormatError(
                    "checkpoint format/version is incompatible with Run4"
                )
            config_payload = manifest["config"]
            if (
                type(config_payload) is not dict
                or config_payload.get("version") != checkpoint_version
            ):
                raise CheckpointFormatError(
                    "checkpoint and config schema versions disagree"
                )
            try:
                config = Run4Config.from_dict(config_payload)
            except (TypeError, ValueError) as error:
                raise CheckpointFormatError("checkpoint config is invalid") from error
            try:
                metadata_value = _validate_metadata(manifest["metadata"])
            except TypeError as error:
                raise CheckpointFormatError(
                    "checkpoint metadata is invalid"
                ) from error
            if type(metadata_value) is not dict:
                raise CheckpointFormatError("checkpoint metadata must be an object")
            active_registry = dict(default_registry() if registry is None else registry)
            if any(type(key) is not str or type(value) is not type for key, value in active_registry.items()):
                raise TypeError("checkpoint registry must map string names to classes")
            seen_members: set[str] = set()
            if checkpoint_version == LEGACY_FORMAT_VERSION:
                active_registry["LearnerState"] = _LegacyLearnerState
                state = _decode_tree(
                    manifest["state"], archive, active_registry, seen_members
                )
                state = _migrate_legacy_state(
                    state, config.actor_samples_per_update
                )
            else:
                state = _decode_tree(
                    manifest["state"], archive, active_registry, seen_members
                )
            expected_members = {
                MANIFEST_MEMBER,
                MANIFEST_DIGEST_MEMBER,
                *seen_members,
            }
            if set(names) != expected_members:
                raise CheckpointFormatError(
                    "checkpoint contains unexpected ZIP members"
                )
    except (OSError, zipfile.BadZipFile) as error:
        raise CheckpointFormatError("checkpoint is not a readable ZIP file") from error
    return state, config, metadata_value
