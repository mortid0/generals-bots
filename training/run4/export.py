"""Versioned deployment export and qualification boundary for Run4.

This module is intentionally independent of :mod:`training.actor_export`.
The legacy actor remains format v1 and the Run4 Transformer uses this format
v2 contract.  A file is self-contained: it binds the complete Run4 config,
every observation/action/history/weight ABI, the canonical named parameter
manifest, and tensor bytes with one trailing SHA-256 digest.

FP16 is a storage representation only.  The strict reader converts every
tensor to host-native contiguous FP32 before exposing it to a runtime.  This
keeps the portable file below the competition size budget without silently
changing the model's parameter-tree contract.

The isolated C++ runtime implements public-wire history, the Transformer, and
hierarchical greedy inference using FP32 deployment compute.  The embedded
``use_bfloat16`` field continues to describe training compute; native parity is
against :func:`training.run4.network.actor_forward` with explicit FP32 compute.
:data:`NATIVE_RUNTIME_STATUS` deliberately remains actor-ineligible until the
specific exported bytes pass end-to-end parity and pinned-core latency gates.
"""

from __future__ import annotations

import functools
import hashlib
import hmac
import json
import math
import os
import struct
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from training import features
from training import memory
from training import policy
from training import wire
from training.run4 import history
from training.run4 import network
from training.run4.config import Run4Config


MAGIC = b"GENBOT_RUN4_V2\0\0"
FORMAT_VERSION = 2
SHA256_NBYTES = hashlib.sha256().digest_size
DTYPE_FLOAT16 = 1
DTYPE_FLOAT32 = 2
DEFAULT_STORAGE_DTYPE = "float16"
MAX_EXPORT_BYTES = 256 << 20
MAX_CONFIG_BYTES = 1 << 20
MAX_TENSORS = 4096
MAX_RANK = 8
MAX_PARAMETER_COUNT = 100_000_000

HEADER_U32_FIELDS = (
    "format_version",
    "header_nbytes",
    "wire_abi_version",
    "memory_abi_version",
    "channel_abi_version",
    "scalar_abi_version",
    "action_abi_version",
    "history_abi_version",
    "weight_abi_version",
    "storage_dtype_code",
    "tensor_count",
)

# The three u64 fields are parameter_count, config_nbytes, tensor_section_nbytes.
_HEADER = struct.Struct("<16s" + "I" * len(HEADER_U32_FIELDS) + "QQQ")
_TENSOR_PREFIX = struct.Struct("<HBB")
_TENSOR_COUNTS = struct.Struct("<QQ")
_U32 = struct.Struct("<I")

_STORAGE_DTYPES = {
    "float16": (DTYPE_FLOAT16, np.dtype("<f2")),
    "float32": (DTYPE_FLOAT32, np.dtype("<f4")),
}
_DTYPE_CODE_TO_NAME = {
    code: name for name, (code, _) in _STORAGE_DTYPES.items()
}
_NATIVE_FLOAT32 = np.dtype(np.float32)

NATIVE_RUNTIME_STATUS = {
    "available": True,
    "eligible": False,
    "deployment_compute": "float32",
    "training_compute_source": "config.model.use_bfloat16",
    "blocker_code": "actor_specific_native_qualification_required",
    "runtime_path": "competition/agents/my_bot_run4_cpp",
    "required_before_eligibility": [
        "export-byte-bound public-wire/history/input parity",
        "FP32 Transformer max absolute logit/value error at most 1e-4",
        "exact raw hierarchical greedy action parity through production stdio",
        "exact public-wire tactical final-action and diagnostic parity",
        "one-core full-path p99 latency at most 100 ms",
        "one-core full-path p99 latency below the 150 ms arena deadline",
    ],
    "architecture_evidence": {
        "profile": "campaign-4.92m",
        "parameter_count": 4_920_276,
        "host": "AMD Ryzen 9 7950X",
        "compiler": "g++ 13.3.0",
        "compile_flags": (
            "-O3 -std=c++17 -Wall -Wextra -Wpedantic "
            "-Wconversion -Wshadow -Werror"
        ),
        "affinity_cpu_count": 1,
        "iterations": 1_000,
        "warmup": 50,
        "avx512_p50_ms": 8.795689,
        "avx512_p95_ms": 10.959751,
        "avx512_p99_ms": 12.323591,
        "avx2_p50_ms": 10.742376,
        "avx2_p95_ms": 10.784384,
        "avx2_p99_ms": 10.897476,
        "benchmark_actor_sha256": (
            "340dcd609de3009111e7432878756deac"
            "45c44b62ba0f4ce927dbc3303fbf7bd"
        ),
        "measured_max_logit_error": 6.627453613461398e-6,
        "measured_value_expectation_error": 1.129209405517119e-8,
        "benchmark_source": (
            "competition/agents/my_bot_run4_cpp/benchmark.cpp"
        ),
        "tactical_source_sha256": (
            "351fa35b99b98600ea7b05ef386fe0ede"
            "43d0dccf5714e63eade505e8c1b8e57"
        ),
        "post_tactical_overlay_smoke": {
            "benchmark_actor_sha256": (
                "340dcd609de3009111e7432878756deac"
                "45c44b62ba0f4ce927dbc3303fbf7bd"
            ),
            "iterations": 200,
            "warmup": 20,
            "affinity_cpu_count": 1,
            "dense_kernel": "avx512f-fma",
            "mean_ms": 8.19709091,
            "p99_ms": 8.505476,
            "max_ms": 8.610173,
            "qualification_role": "architecture-smoke-not-final-actor",
        },
    },
}


class Run4ExportFormatError(ValueError):
    """The Run4 actor file is corrupt or incompatible with this runtime."""


@dataclass(frozen=True)
class TensorSchema:
    name: str
    shape: tuple[int, ...]

    @property
    def element_count(self) -> int:
        return math.prod(self.shape)


@dataclass(frozen=True)
class Run4ExportMetadata:
    format_version: int
    header_nbytes: int
    wire_abi_version: int
    memory_abi_version: int
    channel_abi_version: int
    scalar_abi_version: int
    action_abi_version: int
    history_abi_version: int
    weight_abi_version: int
    storage_dtype_code: int
    tensor_count: int
    parameter_count: int
    config_nbytes: int
    tensor_section_nbytes: int

    @property
    def storage_dtype(self) -> str:
        try:
            return _DTYPE_CODE_TO_NAME[self.storage_dtype_code]
        except KeyError as error:
            raise Run4ExportFormatError(
                f"unsupported storage dtype code {self.storage_dtype_code}"
            ) from error


@dataclass(frozen=True)
class Run4ExportTensor:
    name: str
    shape: tuple[int, ...]
    values: np.ndarray


@dataclass(frozen=True)
class Run4ActorExport:
    metadata: Run4ExportMetadata
    config: Run4Config
    tensors: tuple[Run4ExportTensor, ...]
    sha256: str
    file_nbytes: int

    def named_tensors(self) -> tuple[tuple[str, np.ndarray], ...]:
        return tuple((tensor.name, tensor.values) for tensor in self.tensors)


def _canonical_config_bytes(config: Run4Config) -> bytes:
    if not isinstance(config, Run4Config):
        raise TypeError("config must be a Run4Config")
    return json.dumps(
        config.to_dict(),
        allow_nan=False,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("ascii")


def _strict_config(payload: bytes) -> Run4Config:
    def duplicate_guard(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise Run4ExportFormatError(
                    f"Run4 export config contains duplicate key {key!r}"
                )
            result[key] = value
        return result

    def reject_constant(token):
        raise Run4ExportFormatError(
            f"Run4 export config contains invalid value {token}"
        )

    try:
        value = json.loads(
            payload,
            object_pairs_hook=duplicate_guard,
            parse_constant=reject_constant,
        )
        config = Run4Config.from_dict(value)
    except Run4ExportFormatError:
        raise
    except (UnicodeDecodeError, json.JSONDecodeError, TypeError, ValueError) as error:
        raise Run4ExportFormatError("Run4 export config is invalid") from error
    if _canonical_config_bytes(config) != payload:
        raise Run4ExportFormatError("Run4 export config is not canonical JSON")
    return config


def _validate_model_limits(config: Run4Config) -> None:
    """Bound schema construction before handling an untrusted config."""

    model = config.model
    limits = {
        "board_size": 21,
        "history_size": 64,
        "temporal_window": 4096,
        "patch_size": 21,
        "depth": 32,
        "embed_dim": 2048,
        "num_heads": 64,
        "ff_factor": 16,
        "temporal_hidden": 4096,
        "value_bins": 4096,
    }
    if model.board_size != features.ACTOR_BOARD_SIZE:
        raise Run4ExportFormatError("Run4 export board_size is not deployable")
    for field, maximum in limits.items():
        if getattr(model, field) > maximum:
            raise Run4ExportFormatError(
                f"Run4 export model {field} exceeds the parser limit"
            )


@functools.lru_cache(maxsize=16)
def parameter_schema(config: Run4Config) -> tuple[TensorSchema, ...]:
    """Return canonical names and shapes without allocating model weights."""

    if not isinstance(config, Run4Config):
        raise TypeError("config must be a Run4Config")
    _validate_model_limits(config)
    abstract_key = jax.ShapeDtypeStruct((2,), jnp.uint32)
    template = jax.eval_shape(
        lambda key: network.init_actor(key, config.model), abstract_key
    )
    schema = tuple(
        TensorSchema(name, tuple(int(dimension) for dimension in value.shape))
        for name, value in network.named_parameters(template)
    )
    names = tuple(item.name for item in schema)
    if not schema or len(schema) > MAX_TENSORS or len(set(names)) != len(names):
        raise RuntimeError("Run4 parameter schema is empty, duplicate, or too large")
    count = 0
    for item in schema:
        try:
            encoded = item.name.encode("ascii")
        except UnicodeEncodeError as error:
            raise RuntimeError("Run4 parameter names must be ASCII") from error
        if not encoded or len(encoded) > 0xFFFF:
            raise RuntimeError("Run4 parameter name is not exportable")
        if len(item.shape) > MAX_RANK or any(
            dimension < 1 or dimension > 0xFFFFFFFF
            for dimension in item.shape
        ):
            raise RuntimeError(f"Run4 parameter {item.name} shape is not exportable")
        count += item.element_count
    if count > MAX_PARAMETER_COUNT:
        raise Run4ExportFormatError("Run4 parameter count exceeds the parser limit")
    return schema


def _storage(storage_dtype: str) -> tuple[int, np.dtype]:
    if type(storage_dtype) is not str or storage_dtype not in _STORAGE_DTYPES:
        raise ValueError("storage_dtype must be 'float16' or 'float32'")
    return _STORAGE_DTYPES[storage_dtype]


def _record_nbytes(schema: TensorSchema, itemsize: int) -> int:
    return (
        _TENSOR_PREFIX.size
        + len(schema.name.encode("ascii"))
        + len(schema.shape) * _U32.size
        + _TENSOR_COUNTS.size
        + schema.element_count * itemsize
    )


def expected_metadata(
    config: Run4Config,
    storage_dtype: str = DEFAULT_STORAGE_DTYPE,
) -> Run4ExportMetadata:
    schema = parameter_schema(config)
    dtype_code, dtype = _storage(storage_dtype)
    config_nbytes = len(_canonical_config_bytes(config))
    parameter_count = sum(item.element_count for item in schema)
    tensor_section_nbytes = sum(
        _record_nbytes(item, dtype.itemsize) for item in schema
    )
    return Run4ExportMetadata(
        format_version=FORMAT_VERSION,
        header_nbytes=_HEADER.size,
        wire_abi_version=wire.WIRE_ABI_VERSION,
        memory_abi_version=memory.MEMORY_ABI_VERSION,
        channel_abi_version=features.CHANNEL_ABI_VERSION,
        scalar_abi_version=features.SCALAR_ABI_VERSION,
        action_abi_version=policy.ACTION_ABI_VERSION,
        history_abi_version=history.HISTORY_ABI_VERSION,
        weight_abi_version=network.WEIGHT_ABI_VERSION,
        storage_dtype_code=dtype_code,
        tensor_count=len(schema),
        parameter_count=parameter_count,
        config_nbytes=config_nbytes,
        tensor_section_nbytes=tensor_section_nbytes,
    )


def estimated_export_nbytes(
    config: Run4Config,
    storage_dtype: str = DEFAULT_STORAGE_DTYPE,
) -> int:
    metadata = expected_metadata(config, storage_dtype)
    return (
        metadata.header_nbytes
        + metadata.config_nbytes
        + metadata.tensor_section_nbytes
        + SHA256_NBYTES
    )


def _header(metadata: Run4ExportMetadata) -> bytes:
    return _HEADER.pack(
        MAGIC,
        *(int(getattr(metadata, field)) for field in HEADER_U32_FIELDS),
        metadata.parameter_count,
        metadata.config_nbytes,
        metadata.tensor_section_nbytes,
    )


def _host_master(value: Any, schema: TensorSchema) -> np.ndarray:
    if isinstance(value, jax.core.Tracer):
        raise TypeError(f"Run4 parameter {schema.name} must be concrete")
    try:
        array = np.asarray(jax.device_get(value))
    except (TypeError, ValueError) as error:
        raise TypeError(f"Run4 parameter {schema.name} is not an array") from error
    if tuple(array.shape) != schema.shape:
        raise TypeError(
            f"Run4 parameter {schema.name} shape mismatch: "
            f"got {array.shape}, expected {schema.shape}"
        )
    if np.dtype(array.dtype) != _NATIVE_FLOAT32:
        raise TypeError(
            f"Run4 parameter {schema.name} must be a float32 master, "
            f"got {array.dtype}"
        )
    if not bool(np.all(np.isfinite(array))):
        raise TypeError(f"Run4 parameter {schema.name} contains non-finite values")
    return np.ascontiguousarray(array)


def _validated_parameters(params: Any, config: Run4Config):
    schema = parameter_schema(config)
    try:
        named = network.named_parameters(params)
    except (AttributeError, TypeError, ValueError) as error:
        raise TypeError("Run4 parameters do not have the canonical tree") from error
    if tuple(name for name, _ in named) != tuple(item.name for item in schema):
        raise TypeError("Run4 parameter names/order do not match the weight ABI")
    return tuple(
        (expected, _host_master(value, expected))
        for expected, (_, value) in zip(schema, named, strict=True)
    )


def serialize_actor(
    params: Any,
    config: Run4Config,
    *,
    storage_dtype: str = DEFAULT_STORAGE_DTYPE,
) -> bytes:
    """Serialize canonical finite float32 masters to one format-v2 file."""

    named = _validated_parameters(params, config)
    metadata = expected_metadata(config, storage_dtype)
    _, dtype = _storage(storage_dtype)
    records = bytearray()
    for schema, master in named:
        with np.errstate(over="ignore", invalid="ignore"):
            stored = np.ascontiguousarray(master.astype(dtype, copy=False))
        if not bool(np.all(np.isfinite(stored))):
            raise TypeError(
                f"Run4 parameter {schema.name} overflows {storage_dtype} storage"
            )
        name = schema.name.encode("ascii")
        records.extend(_TENSOR_PREFIX.pack(len(name), len(schema.shape), metadata.storage_dtype_code))
        records.extend(name)
        for dimension in schema.shape:
            records.extend(_U32.pack(dimension))
        records.extend(_TENSOR_COUNTS.pack(schema.element_count, stored.nbytes))
        records.extend(stored.tobytes(order="C"))
    if len(records) != metadata.tensor_section_nbytes:
        raise RuntimeError("Run4 tensor section length disagrees with its schema")
    content = _header(metadata) + _canonical_config_bytes(config) + bytes(records)
    if len(content) + SHA256_NBYTES > MAX_EXPORT_BYTES:
        raise ValueError("Run4 export exceeds the hard parser size limit")
    return content + hashlib.sha256(content).digest()


class _Reader:
    def __init__(self, raw: bytes, start: int, end: int):
        self.raw = raw
        self.offset = start
        self.end = end

    def take(self, size: int, context: str) -> bytes:
        if size < 0 or self.offset + size > self.end:
            raise Run4ExportFormatError(
                f"Run4 export is truncated while reading {context}"
            )
        value = self.raw[self.offset : self.offset + size]
        self.offset += size
        return value

    def unpack(self, layout: struct.Struct, context: str):
        return layout.unpack(self.take(layout.size, context))


def _metadata(values) -> Run4ExportMetadata:
    fields = dict(zip(HEADER_U32_FIELDS, values[1 : 1 + len(HEADER_U32_FIELDS)], strict=True))
    parameter_count, config_nbytes, tensor_section_nbytes = values[1 + len(HEADER_U32_FIELDS) :]
    return Run4ExportMetadata(
        **fields,
        parameter_count=parameter_count,
        config_nbytes=config_nbytes,
        tensor_section_nbytes=tensor_section_nbytes,
    )


def _validate_fixed_metadata(metadata: Run4ExportMetadata) -> None:
    expected = {
        "format_version": FORMAT_VERSION,
        "header_nbytes": _HEADER.size,
        "wire_abi_version": wire.WIRE_ABI_VERSION,
        "memory_abi_version": memory.MEMORY_ABI_VERSION,
        "channel_abi_version": features.CHANNEL_ABI_VERSION,
        "scalar_abi_version": features.SCALAR_ABI_VERSION,
        "action_abi_version": policy.ACTION_ABI_VERSION,
        "history_abi_version": history.HISTORY_ABI_VERSION,
        "weight_abi_version": network.WEIGHT_ABI_VERSION,
    }
    for field, wanted in expected.items():
        observed = getattr(metadata, field)
        if observed != wanted:
            raise Run4ExportFormatError(
                f"Run4 export {field} mismatch: got {observed}, expected {wanted}"
            )
    if metadata.storage_dtype_code not in _DTYPE_CODE_TO_NAME:
        raise Run4ExportFormatError("Run4 export storage dtype code is unsupported")
    if not 0 < metadata.tensor_count <= MAX_TENSORS:
        raise Run4ExportFormatError("Run4 export tensor count is invalid")
    if not 0 < metadata.parameter_count <= MAX_PARAMETER_COUNT:
        raise Run4ExportFormatError("Run4 export parameter count is invalid")
    if not 0 < metadata.config_nbytes <= MAX_CONFIG_BYTES:
        raise Run4ExportFormatError("Run4 export config size is invalid")


def parse_actor_export(data: bytes | bytearray | memoryview) -> Run4ActorExport:
    """Fully validate and dequantize an in-memory Run4 actor export."""

    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise TypeError("Run4 export data must be bytes-like")
    raw = bytes(data)
    if len(raw) > MAX_EXPORT_BYTES:
        raise Run4ExportFormatError("Run4 export exceeds the parser size limit")
    if len(raw) < _HEADER.size + SHA256_NBYTES:
        raise Run4ExportFormatError("Run4 export is truncated")
    values = _HEADER.unpack_from(raw)
    if values[0] != MAGIC:
        raise Run4ExportFormatError("Run4 export magic mismatch")
    metadata = _metadata(values)
    _validate_fixed_metadata(metadata)
    content_end = (
        metadata.header_nbytes
        + metadata.config_nbytes
        + metadata.tensor_section_nbytes
    )
    if len(raw) != content_end + SHA256_NBYTES:
        raise Run4ExportFormatError("Run4 export length mismatch")
    stored_digest = raw[content_end:]
    if not hmac.compare_digest(stored_digest, hashlib.sha256(raw[:content_end]).digest()):
        raise Run4ExportFormatError("Run4 export SHA-256 integrity mismatch")

    config_start = metadata.header_nbytes
    config = _strict_config(raw[config_start : config_start + metadata.config_nbytes])
    expected = expected_metadata(config, metadata.storage_dtype)
    if metadata != expected:
        for field in Run4ExportMetadata.__dataclass_fields__:
            if getattr(metadata, field) != getattr(expected, field):
                raise Run4ExportFormatError(f"Run4 export {field} disagrees with config/schema")
        raise Run4ExportFormatError("Run4 export metadata disagrees with config/schema")

    schema = parameter_schema(config)
    _, dtype = _storage(metadata.storage_dtype)
    reader = _Reader(raw, config_start + metadata.config_nbytes, content_end)
    tensors = []
    seen_names: set[str] = set()
    parsed_count = 0
    for index, expected_tensor in enumerate(schema):
        name_nbytes, rank, dtype_code = reader.unpack(_TENSOR_PREFIX, f"tensor {index} prefix")
        if not 0 < name_nbytes <= 0xFFFF:
            raise Run4ExportFormatError("Run4 export tensor name length is invalid")
        try:
            name = reader.take(name_nbytes, f"tensor {index} name").decode("ascii")
        except UnicodeDecodeError as error:
            raise Run4ExportFormatError("Run4 export tensor name is not ASCII") from error
        if name in seen_names:
            raise Run4ExportFormatError(f"Run4 export duplicate tensor {name!r}")
        seen_names.add(name)
        if name != expected_tensor.name:
            raise Run4ExportFormatError(
                f"Run4 export tensor name/order mismatch: got {name!r}, expected {expected_tensor.name!r}"
            )
        if rank != len(expected_tensor.shape) or rank > MAX_RANK:
            raise Run4ExportFormatError(f"Run4 export tensor {name} rank mismatch")
        if dtype_code != metadata.storage_dtype_code:
            raise Run4ExportFormatError(f"Run4 export tensor {name} dtype mismatch")
        shape = tuple(reader.unpack(_U32, f"tensor {name} dimension")[0] for _ in range(rank))
        if shape != expected_tensor.shape:
            raise Run4ExportFormatError(f"Run4 export tensor {name} shape mismatch")
        element_count, data_nbytes = reader.unpack(_TENSOR_COUNTS, f"tensor {name} counts")
        wanted_nbytes = expected_tensor.element_count * dtype.itemsize
        if element_count != expected_tensor.element_count or data_nbytes != wanted_nbytes:
            raise Run4ExportFormatError(f"Run4 export tensor {name} counts mismatch")
        payload = reader.take(data_nbytes, f"tensor {name} data")
        stored = np.frombuffer(payload, dtype=dtype).reshape(shape)
        values32 = np.array(stored, dtype=_NATIVE_FLOAT32, order="C", copy=True)
        if not bool(np.all(np.isfinite(values32))):
            raise Run4ExportFormatError(f"Run4 export tensor {name} is non-finite")
        tensors.append(Run4ExportTensor(name, shape, values32))
        parsed_count += element_count
    if reader.offset != reader.end:
        raise Run4ExportFormatError("Run4 export has trailing tensor bytes")
    if parsed_count != metadata.parameter_count:
        raise Run4ExportFormatError("Run4 export parsed parameter count mismatch")
    return Run4ActorExport(
        metadata=metadata,
        config=config,
        tensors=tuple(tensors),
        sha256=stored_digest.hex(),
        file_nbytes=len(raw),
    )


def _replace_tree(template: Any, values: dict[str, np.ndarray], path=()):
    if isinstance(template, dict):
        return {
            key: _replace_tree(template[key], values, (*path, key))
            for key in sorted(template)
        }
    if isinstance(template, list):
        return [
            _replace_tree(child, values, (*path, str(index)))
            for index, child in enumerate(template)
        ]
    if isinstance(template, tuple):
        return tuple(
            _replace_tree(child, values, (*path, str(index)))
            for index, child in enumerate(template)
        )
    return jnp.asarray(values[".".join(path)], dtype=jnp.float32)


def restore_actor_params(export: Run4ActorExport) -> Any:
    """Rebuild the canonical JAX parameter tree from validated FP32 tensors."""

    if not isinstance(export, Run4ActorExport):
        raise TypeError("export must be a Run4ActorExport")
    abstract_key = jax.ShapeDtypeStruct((2,), jnp.uint32)
    template = jax.eval_shape(
        lambda key: network.init_actor(key, export.config.model), abstract_key
    )
    values = dict(export.named_tensors())
    return _replace_tree(template, values)


def verify_dequantized_parity(params: Any, export: Run4ActorExport) -> dict[str, float | int]:
    """Require byte-exact parity with the declared storage quantization."""

    if not isinstance(export, Run4ActorExport):
        raise TypeError("export must be a Run4ActorExport")
    original = _validated_parameters(params, export.config)
    parsed = export.named_tensors()
    _, dtype = _storage(export.metadata.storage_dtype)
    max_abs_error = 0.0
    for (schema, master), (name, actual) in zip(original, parsed, strict=True):
        if name != schema.name:
            raise ValueError("Run4 dequantized parity name mismatch")
        expected = master.astype(dtype).astype(np.float32)
        if not np.array_equal(actual, expected):
            raise ValueError(f"Run4 dequantized parity failed for {name}")
        if expected.size:
            max_abs_error = max(
                max_abs_error,
                float(np.max(np.abs(master - expected), initial=0.0)),
            )
    return {
        "tensor_count": len(parsed),
        "parameter_count": export.metadata.parameter_count,
        "max_abs_quantization_error": max_abs_error,
    }


def load_actor_export(path: str | os.PathLike) -> Run4ActorExport:
    return parse_actor_export(Path(path).read_bytes())


def save_actor_export(
    path: str | os.PathLike,
    params: Any,
    config: Run4Config,
    *,
    storage_dtype: str = DEFAULT_STORAGE_DTYPE,
) -> Run4ActorExport:
    """Atomically write, reparse, and parity-check one Run4 actor file."""

    payload = serialize_actor(params, config, storage_dtype=storage_dtype)
    parsed = parse_actor_export(payload)
    verify_dequantized_parity(params, parsed)
    destination = Path(path)
    if destination.name in ("", ".", "..") or destination.is_symlink():
        raise ValueError("Run4 export destination must be a nonsymlink file path")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix=f".{destination.name}.", suffix=".tmp",
            dir=destination.parent, delete=False,
        ) as handle:
            temporary = Path(handle.name)
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        if destination.is_symlink():
            raise ValueError("Run4 export destination became a symlink")
        os.replace(temporary, destination)
        temporary = None
    finally:
        if temporary is not None:
            try:
                temporary.unlink()
            except FileNotFoundError:
                pass
    return parsed


def size_qualification(
    config: Run4Config,
    *,
    storage_dtype: str = DEFAULT_STORAGE_DTYPE,
    max_model_bytes: int = 50 << 20,
) -> dict[str, Any]:
    """Return a machine-readable preflight size and native-runtime status."""

    if type(max_model_bytes) is not int or max_model_bytes <= 0:
        raise ValueError("max_model_bytes must be a positive int")
    metadata = expected_metadata(config, storage_dtype)
    file_nbytes = estimated_export_nbytes(config, storage_dtype)
    fp32_master_nbytes = metadata.parameter_count * np.dtype(np.float32).itemsize
    return {
        "format": "generals-bots.run4-actor",
        "format_version": FORMAT_VERSION,
        "storage_dtype": storage_dtype,
        "tensor_count": metadata.tensor_count,
        "parameter_count": metadata.parameter_count,
        "estimated_file_nbytes": file_nbytes,
        "fp32_master_nbytes": fp32_master_nbytes,
        "max_model_bytes": max_model_bytes,
        "size_eligible": file_nbytes <= max_model_bytes,
        "native_runtime": dict(NATIVE_RUNTIME_STATUS),
    }


def qualify_python_runtime(
    params: Any,
    config: Run4Config,
    inputs: history.Run4ActorInputs,
    *,
    storage_dtype: str = DEFAULT_STORAGE_DTYPE,
    warmup_runs: int = 2,
    measured_runs: int = 10,
    max_model_bytes: int = 50 << 20,
    max_latency_ms: float = 1000.0,
) -> dict[str, Any]:
    """Measure loaded-export, single-view JAX latency and size.

    This is a qualification aid, not a competition deployment claim.  It
    always reports the native runtime blocker separately and therefore cannot
    mark the complete submission deployable.
    """

    if type(warmup_runs) is not int or warmup_runs < 0:
        raise ValueError("warmup_runs must be a nonnegative int")
    if type(measured_runs) is not int or measured_runs < 1:
        raise ValueError("measured_runs must be a positive int")
    if not math.isfinite(max_latency_ms) or max_latency_ms <= 0:
        raise ValueError("max_latency_ms must be finite and positive")
    payload = serialize_actor(params, config, storage_dtype=storage_dtype)
    parsed = parse_actor_export(payload)
    parity = verify_dequantized_parity(params, parsed)
    loaded = restore_actor_params(parsed)
    forward = jax.jit(
        lambda tree, observation: network.actor_forward(
            tree, observation, config.model
        )
    )
    for _ in range(warmup_runs):
        jax.block_until_ready(forward(loaded, inputs))
    samples = []
    for _ in range(measured_runs):
        started = time.perf_counter()
        jax.block_until_ready(forward(loaded, inputs))
        samples.append((time.perf_counter() - started) * 1000.0)
    latencies = np.asarray(samples, dtype=np.float64)
    p50 = float(np.percentile(latencies, 50))
    p95 = float(np.percentile(latencies, 95))
    size = size_qualification(
        config,
        storage_dtype=storage_dtype,
        max_model_bytes=max_model_bytes,
    )
    size["actual_file_nbytes"] = len(payload)
    size["sha256"] = parsed.sha256
    size["dequantized_parity"] = parity
    size["python_runtime"] = {
        "qualified": True,
        "device": str(jax.devices()[0]),
        "warmup_runs": warmup_runs,
        "measured_runs": measured_runs,
        "p50_latency_ms": p50,
        "p95_latency_ms": p95,
        "max_latency_ms": float(np.max(latencies)),
        "latency_limit_ms": float(max_latency_ms),
        "latency_eligible": p95 <= max_latency_ms,
    }
    size["deployable"] = bool(
        size["size_eligible"]
        and size["python_runtime"]["latency_eligible"]
        and size["native_runtime"]["eligible"]
    )
    return size
