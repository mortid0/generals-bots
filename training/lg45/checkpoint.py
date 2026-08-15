"""Portable, atomic, digest-bound LG-45 BC checkpoints.

The archive contains a strict JSON tree descriptor and one allow-pickle-false
NPY member per array.  Loading executes no serialized Python and rejects
unknown node types, duplicate ZIP members, dtype/shape drift, non-finite
floating state, contract mismatches, and whole-file digest mismatches.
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
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import jax
import jax.numpy as jnp
import numpy as np


FORMAT_NAME = "generals-bots.lg45-bc-checkpoint"
FORMAT_VERSION = 1
RUN_CONTRACT_FORMAT = "generals-bots.lg45-bc-run-contract"
RUN_CONTRACT_VERSION = 1
LATEST_FORMAT = "generals-bots.lg45-bc-latest"
LATEST_VERSION = 1
MANIFEST_MEMBER = "manifest.json"
MANIFEST_DIGEST_MEMBER = "manifest.sha256"
ARRAY_PATTERN = re.compile(r"arrays/[0-9]{6}\.npy\Z")
SHA256_PATTERN = re.compile(r"[0-9a-f]{64}\Z")
MAX_MEMBERS = 20_000
MAX_ARRAY_BYTES = 2 << 30
MAX_TOTAL_BYTES = 32 << 30
MAX_MANIFEST_BYTES = 64 << 20


class CheckpointFormatError(ValueError):
    """Checkpoint bytes or their bound run contract are invalid."""


@dataclass(frozen=True)
class RollingCheckpoint:
    path: Path
    sha256: str
    step: int
    slot: int


def canonical_json(value: Any) -> bytes:
    return json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


def file_sha256(path: str | os.PathLike[str]) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _strict_json_loads(payload: bytes, context: str) -> Any:
    def pairs_hook(pairs):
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
            object_pairs_hook=pairs_hook,
            parse_constant=reject_constant,
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise CheckpointFormatError(f"{context} is not strict UTF-8 JSON") from error


def _validate_json(value: Any, context: str = "value") -> Any:
    if value is None or type(value) in (bool, int, str):
        return value
    if type(value) is float:
        if not math.isfinite(value):
            raise TypeError(f"{context} contains a non-finite float")
        return value
    if type(value) is list:
        return [
            _validate_json(item, f"{context}[{index}]")
            for index, item in enumerate(value)
        ]
    if type(value) is dict:
        if any(type(key) is not str for key in value):
            raise TypeError(f"{context} object keys must be strings")
        return {
            key: _validate_json(item, f"{context}.{key}")
            for key, item in value.items()
        }
    raise TypeError(f"{context} is not strict JSON data")


def bind_run_contract(value: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and add the canonical contract digest."""

    if not isinstance(value, Mapping):
        raise TypeError("run contract must be a mapping")
    clean = _validate_json(dict(value), "run_contract")
    clean.pop("contract_sha256", None)
    if clean.get("format") != RUN_CONTRACT_FORMAT:
        raise ValueError("run contract format mismatch")
    if clean.get("version") != RUN_CONTRACT_VERSION:
        raise ValueError("run contract version mismatch")
    clean["contract_sha256"] = hashlib.sha256(canonical_json(clean)).hexdigest()
    return clean


def validate_run_contract(value: Any) -> dict[str, Any]:
    if type(value) is not dict:
        raise CheckpointFormatError("run contract must be an object")
    try:
        clean = _validate_json(value, "run_contract")
    except TypeError as error:
        raise CheckpointFormatError("run contract contains invalid JSON data") from error
    declared = clean.get("contract_sha256")
    unhashed = dict(clean)
    unhashed.pop("contract_sha256", None)
    if declared != hashlib.sha256(canonical_json(unhashed)).hexdigest():
        raise CheckpointFormatError("run contract digest mismatch")
    if (
        clean.get("format") != RUN_CONTRACT_FORMAT
        or clean.get("version") != RUN_CONTRACT_VERSION
    ):
        raise CheckpointFormatError("run contract format/version mismatch")
    return clean


def _host_array(value: Any, path: str) -> tuple[np.ndarray, str]:
    if isinstance(value, jax.core.Tracer):
        raise TypeError(f"checkpoint leaf {path} must be concrete")
    if hasattr(value, "dtype") and jax.dtypes.issubdtype(
        value.dtype, jax.dtypes.prng_key
    ):
        raise TypeError("typed PRNG keys are not supported; use uint32 keys")
    try:
        array = np.asarray(jax.device_get(value))
    except (TypeError, ValueError) as error:
        raise TypeError(f"checkpoint leaf {path} is not an array") from error
    if array.dtype.hasobject or array.dtype.kind not in "biufcV":
        raise TypeError(f"checkpoint leaf {path} has unsupported dtype")
    logical_dtype = str(array.dtype)
    if logical_dtype == "bfloat16":
        finite = np.asarray(jax.device_get(jnp.isfinite(jnp.asarray(value))))
        if not np.all(finite):
            raise TypeError(f"checkpoint leaf {path} contains non-finite values")
        storage = np.array(array, copy=True, order="C").view(np.uint16)
        return storage.astype(np.dtype("<u2"), copy=False), "bfloat16"
    if array.dtype.kind in "fc" and not np.all(np.isfinite(array)):
        raise TypeError(f"checkpoint leaf {path} contains non-finite values")
    if array.nbytes > MAX_ARRAY_BYTES:
        raise TypeError(f"checkpoint leaf {path} exceeds the array size limit")
    dtype = array.dtype if array.dtype.byteorder == "|" else array.dtype.newbyteorder("<")
    return np.array(array.astype(dtype, copy=False), copy=True, order="C"), logical_dtype


def _encode_tree(
    value: Any,
    arrays: list[tuple[str, bytes]],
    path: str = "state",
) -> dict[str, Any]:
    if isinstance(value, tuple) and hasattr(value, "_fields"):
        fields = list(value._fields)
        return {
            "kind": "namedtuple",
            "type": type(value).__name__,
            "fields": fields,
            "children": [
                _encode_tree(getattr(value, field), arrays, f"{path}.{field}")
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
                _encode_tree(value[key], arrays, f"{path}.{key}") for key in keys
            ],
        }
    if type(value) in (list, tuple):
        return {
            "kind": "list" if type(value) is list else "tuple",
            "children": [
                _encode_tree(item, arrays, f"{path}.{index}")
                for index, item in enumerate(value)
            ],
        }
    if value is None or type(value) in (bool, int, float, str):
        return {"kind": "literal", "value": _validate_json(value, path)}

    array, logical_dtype = _host_array(value, path)
    member = f"arrays/{len(arrays):06d}.npy"
    buffer = io.BytesIO()
    np.lib.format.write_array(buffer, array, allow_pickle=False)
    payload = buffer.getvalue()
    arrays.append((member, payload))
    return {
        "kind": "array",
        "member": member,
        "logical_dtype": logical_dtype,
        "storage_dtype": array.dtype.str,
        "shape": list(array.shape),
        "nbytes": int(array.nbytes),
        "sha256": hashlib.sha256(array.tobytes(order="C")).hexdigest(),
    }


def _exact_keys(value: Any, expected: set[str], context: str) -> dict[str, Any]:
    if type(value) is not dict or set(value) != expected:
        raise CheckpointFormatError(f"{context} fields mismatch")
    return value


def _decode_tree(
    descriptor: Any,
    archive: zipfile.ZipFile,
    registry: Mapping[str, type],
    seen: set[str],
    path: str = "state",
) -> Any:
    if type(descriptor) is not dict or type(descriptor.get("kind")) is not str:
        raise CheckpointFormatError(f"tree node {path} is invalid")
    kind = descriptor["kind"]
    if kind == "literal":
        _exact_keys(descriptor, {"kind", "value"}, path)
        try:
            return _validate_json(descriptor["value"], path)
        except TypeError as error:
            raise CheckpointFormatError(f"literal {path} is invalid") from error
    if kind in ("list", "tuple"):
        _exact_keys(descriptor, {"kind", "children"}, path)
        children = descriptor["children"]
        if type(children) is not list:
            raise CheckpointFormatError(f"node {path} children are invalid")
        values = [
            _decode_tree(child, archive, registry, seen, f"{path}.{index}")
            for index, child in enumerate(children)
        ]
        return values if kind == "list" else tuple(values)
    if kind == "dict":
        _exact_keys(descriptor, {"kind", "keys", "children"}, path)
        keys, children = descriptor["keys"], descriptor["children"]
        if (
            type(keys) is not list
            or type(children) is not list
            or len(keys) != len(children)
            or keys != sorted(keys)
            or len(keys) != len(set(keys))
            or any(type(key) is not str for key in keys)
        ):
            raise CheckpointFormatError(f"dictionary node {path} is invalid")
        return {
            key: _decode_tree(child, archive, registry, seen, f"{path}.{key}")
            for key, child in zip(keys, children, strict=True)
        }
    if kind == "namedtuple":
        _exact_keys(
            descriptor, {"kind", "type", "fields", "children"}, path
        )
        type_name = descriptor["type"]
        fields = descriptor["fields"]
        children = descriptor["children"]
        cls = registry.get(type_name)
        if (
            cls is None
            or type(fields) is not list
            or list(getattr(cls, "_fields", ())) != fields
            or type(children) is not list
            or len(children) != len(fields)
        ):
            raise CheckpointFormatError(f"named tuple node {path} is incompatible")
        values = [
            _decode_tree(child, archive, registry, seen, f"{path}.{field}")
            for field, child in zip(fields, children, strict=True)
        ]
        return cls(*values)
    if kind != "array":
        raise CheckpointFormatError(f"tree node {path} has unknown kind {kind!r}")
    _exact_keys(
        descriptor,
        {
            "kind",
            "member",
            "logical_dtype",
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
        or ARRAY_PATTERN.fullmatch(member) is None
        or member in seen
    ):
        raise CheckpointFormatError(f"array member for {path} is invalid")
    seen.add(member)
    try:
        info = archive.getinfo(member)
    except KeyError as error:
        raise CheckpointFormatError(f"array member for {path} is missing") from error
    if info.file_size > MAX_ARRAY_BYTES + (1 << 20):
        raise CheckpointFormatError(f"array member for {path} is oversized")
    try:
        array = np.lib.format.read_array(
            io.BytesIO(archive.read(member)), allow_pickle=False
        )
    except (ValueError, EOFError) as error:
        raise CheckpointFormatError(f"array member for {path} is invalid") from error
    if (
        array.dtype.str != descriptor["storage_dtype"]
        or list(array.shape) != descriptor["shape"]
        or int(array.nbytes) != descriptor["nbytes"]
        or hashlib.sha256(array.tobytes(order="C")).hexdigest()
        != descriptor["sha256"]
    ):
        raise CheckpointFormatError(f"array metadata/digest mismatch for {path}")
    logical = descriptor["logical_dtype"]
    if logical == "bfloat16":
        if array.dtype != np.dtype("<u2"):
            raise CheckpointFormatError(f"bfloat16 storage mismatch for {path}")
        value = jnp.asarray(array.view(jnp.bfloat16))
    else:
        if logical != str(array.dtype):
            raise CheckpointFormatError(f"logical dtype mismatch for {path}")
        value = jnp.asarray(array)
    if jnp.issubdtype(value.dtype, jnp.floating) and not bool(
        np.all(np.asarray(jax.device_get(jnp.isfinite(value))))
    ):
        raise CheckpointFormatError(f"array {path} contains non-finite values")
    return value


def default_registry() -> dict[str, type]:
    from training.lg45.bc import BCTrainState
    from training.run4.learner import AdamState

    return {cls.__name__: cls for cls in (BCTrainState, AdamState)}


def save(
    path: str | os.PathLike[str],
    state: Any,
    run_contract: Mapping[str, Any],
    *,
    metadata: Mapping[str, Any] | None = None,
) -> str:
    """Atomically save exact-resume state and return its whole-file digest."""

    destination = Path(path)
    if destination.exists() and destination.is_symlink():
        raise ValueError("checkpoint destination must not be a symlink")
    destination.parent.mkdir(parents=True, exist_ok=True)
    contract = validate_run_contract(dict(run_contract))
    clean_metadata = _validate_json(dict(metadata or {}), "metadata")
    arrays: list[tuple[str, bytes]] = []
    state_tree = _encode_tree(state, arrays)
    if len(arrays) + 2 > MAX_MEMBERS:
        raise TypeError("checkpoint has too many array members")
    total_array_bytes = sum(len(payload) for _, payload in arrays)
    if total_array_bytes > MAX_TOTAL_BYTES:
        raise TypeError("checkpoint exceeds the total size limit")
    manifest = {
        "format": FORMAT_NAME,
        "version": FORMAT_VERSION,
        "run_contract": contract,
        "metadata": clean_metadata,
        "state": state_tree,
    }
    manifest_payload = canonical_json(manifest)
    if len(manifest_payload) > MAX_MANIFEST_BYTES:
        raise TypeError("checkpoint manifest exceeds the size limit")
    manifest_digest = hashlib.sha256(manifest_payload).hexdigest()

    descriptor, temporary = tempfile.mkstemp(
        dir=destination.parent,
        prefix=f".{destination.name}.",
        suffix=".tmp",
    )
    try:
        with os.fdopen(descriptor, "wb") as raw:
            with zipfile.ZipFile(
                raw, mode="w", compression=zipfile.ZIP_STORED, allowZip64=True
            ) as archive:
                archive.writestr(MANIFEST_MEMBER, manifest_payload)
                archive.writestr(MANIFEST_DIGEST_MEMBER, manifest_digest + "\n")
                for member, payload in arrays:
                    archive.writestr(member, payload)
            raw.flush()
            os.fsync(raw.fileno())
        os.replace(temporary, destination)
        directory_fd = os.open(destination.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise
    return file_sha256(destination)


def load(
    path: str | os.PathLike[str],
    *,
    expected_sha256: str,
    expected_contract_sha256: str,
    registry: Mapping[str, type] | None = None,
) -> tuple[Any, dict[str, Any], dict[str, Any]]:
    """Load only after verifying whole-file and run-contract identities."""

    source = Path(path)
    if source.is_symlink() or not source.is_file():
        raise CheckpointFormatError("checkpoint must be a regular non-symlink file")
    if SHA256_PATTERN.fullmatch(expected_sha256 or "") is None:
        raise TypeError("expected checkpoint SHA-256 is required")
    if SHA256_PATTERN.fullmatch(expected_contract_sha256 or "") is None:
        raise TypeError("expected contract SHA-256 is required")
    if file_sha256(source) != expected_sha256:
        raise CheckpointFormatError("checkpoint whole-file digest mismatch")
    try:
        with zipfile.ZipFile(source, "r", allowZip64=True) as archive:
            infos = archive.infolist()
            names = [info.filename for info in infos]
            if len(names) > MAX_MEMBERS or len(names) != len(set(names)):
                raise CheckpointFormatError("checkpoint has duplicate/excess members")
            if sum(info.file_size for info in infos) > MAX_TOTAL_BYTES:
                raise CheckpointFormatError("checkpoint exceeds the total size limit")
            if MANIFEST_MEMBER not in names or MANIFEST_DIGEST_MEMBER not in names:
                raise CheckpointFormatError("checkpoint manifest members are missing")
            manifest_payload = archive.read(MANIFEST_MEMBER)
            digest_payload = archive.read(MANIFEST_DIGEST_MEMBER)
            if (
                len(digest_payload) != 65
                or digest_payload[-1:] != b"\n"
                or SHA256_PATTERN.fullmatch(digest_payload[:-1].decode("ascii")) is None
                or digest_payload[:-1].decode("ascii")
                != hashlib.sha256(manifest_payload).hexdigest()
            ):
                raise CheckpointFormatError("checkpoint manifest digest mismatch")
            manifest = _strict_json_loads(manifest_payload, "checkpoint manifest")
            _exact_keys(
                manifest,
                {"format", "version", "run_contract", "metadata", "state"},
                "manifest",
            )
            if (
                manifest["format"] != FORMAT_NAME
                or manifest["version"] != FORMAT_VERSION
            ):
                raise CheckpointFormatError("checkpoint format/version mismatch")
            contract = validate_run_contract(manifest["run_contract"])
            if contract["contract_sha256"] != expected_contract_sha256:
                raise CheckpointFormatError("checkpoint run contract mismatch")
            try:
                metadata = _validate_json(manifest["metadata"], "metadata")
            except TypeError as error:
                raise CheckpointFormatError("checkpoint metadata is invalid") from error
            if type(metadata) is not dict:
                raise CheckpointFormatError("checkpoint metadata must be an object")
            active_registry = dict(default_registry() if registry is None else registry)
            if any(
                type(name) is not str or type(cls) is not type
                for name, cls in active_registry.items()
            ):
                raise TypeError("checkpoint registry must map names to classes")
            seen: set[str] = set()
            state = _decode_tree(
                manifest["state"], archive, active_registry, seen
            )
            expected_members = {
                MANIFEST_MEMBER,
                MANIFEST_DIGEST_MEMBER,
                *seen,
            }
            if set(names) != expected_members:
                raise CheckpointFormatError("checkpoint contains unexpected members")
    except (OSError, zipfile.BadZipFile, UnicodeDecodeError) as error:
        if isinstance(error, CheckpointFormatError):
            raise
        raise CheckpointFormatError("checkpoint is not a readable archive") from error
    return state, contract, metadata


def write_json_atomic(
    path: str | os.PathLike[str], value: Mapping[str, Any]
) -> None:
    path = Path(path)
    payload = canonical_json(_validate_json(dict(value), "json_file")) + b"\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
    )
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        directory_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def save_rolling(
    directory: str | os.PathLike[str],
    state: Any,
    run_contract: Mapping[str, Any],
    *,
    step: int,
    metadata: Mapping[str, Any] | None = None,
) -> RollingCheckpoint:
    """Atomically replace one of two rolling slots, then commit latest.json."""

    if type(step) is not int or step < 0:
        raise ValueError("checkpoint step must be a nonnegative integer")
    root = Path(directory)
    if root.exists() and root.is_symlink():
        raise ValueError("checkpoint directory must not be a symlink")
    root.mkdir(parents=True, exist_ok=True)
    contract = validate_run_contract(dict(run_contract))
    slot = step % 2
    member = f"rolling-{slot}.checkpoint"
    destination = root / member
    digest = save(
        destination,
        state,
        contract,
        metadata={**dict(metadata or {}), "step": step, "rolling_slot": slot},
    )
    latest = {
        "format": LATEST_FORMAT,
        "version": LATEST_VERSION,
        "member": member,
        "checkpoint_sha256": digest,
        "contract_sha256": contract["contract_sha256"],
        "step": step,
    }
    latest["payload_sha256"] = hashlib.sha256(canonical_json(latest)).hexdigest()
    write_json_atomic(root / "latest.json", latest)
    return RollingCheckpoint(destination, digest, step, slot)


def load_latest(
    directory: str | os.PathLike[str],
    *,
    expected_contract_sha256: str,
    registry: Mapping[str, type] | None = None,
) -> tuple[Any, dict[str, Any], dict[str, Any], RollingCheckpoint]:
    root = Path(directory)
    pointer = root / "latest.json"
    if pointer.is_symlink() or not pointer.is_file():
        raise CheckpointFormatError("rolling latest pointer is missing or unsafe")
    try:
        value = _strict_json_loads(pointer.read_bytes(), "latest pointer")
    except OSError as error:
        raise CheckpointFormatError("rolling latest pointer is unreadable") from error
    _exact_keys(
        value,
        {
            "format",
            "version",
            "member",
            "checkpoint_sha256",
            "contract_sha256",
            "step",
            "payload_sha256",
        },
        "latest pointer",
    )
    declared = value["payload_sha256"]
    unhashed = dict(value)
    unhashed.pop("payload_sha256")
    if declared != hashlib.sha256(canonical_json(unhashed)).hexdigest():
        raise CheckpointFormatError("rolling latest pointer digest mismatch")
    if (
        value["format"] != LATEST_FORMAT
        or value["version"] != LATEST_VERSION
        or value["member"] not in ("rolling-0.checkpoint", "rolling-1.checkpoint")
        or value["contract_sha256"] != expected_contract_sha256
        or type(value["step"]) is not int
        or value["step"] < 0
    ):
        raise CheckpointFormatError("rolling latest pointer contract mismatch")
    state, contract, metadata = load(
        root / value["member"],
        expected_sha256=value["checkpoint_sha256"],
        expected_contract_sha256=expected_contract_sha256,
        registry=registry,
    )
    rolling = RollingCheckpoint(
        root / value["member"],
        value["checkpoint_sha256"],
        value["step"],
        value["step"] % 2,
    )
    return state, contract, metadata, rolling


__all__ = [
    "CheckpointFormatError",
    "FORMAT_NAME",
    "FORMAT_VERSION",
    "LATEST_FORMAT",
    "MANIFEST_DIGEST_MEMBER",
    "MANIFEST_MEMBER",
    "RUN_CONTRACT_FORMAT",
    "RUN_CONTRACT_VERSION",
    "RollingCheckpoint",
    "bind_run_contract",
    "canonical_json",
    "file_sha256",
    "load",
    "load_latest",
    "save",
    "save_rolling",
    "validate_run_contract",
    "write_json_atomic",
]
