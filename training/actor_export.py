"""Versioned, self-contained Stage 11 actor export format.

The C++ deployment target cannot depend on Python, JAX, NumPy, ZIP, or a
framework pytree traversal.  This module therefore writes one deliberately
small binary contract containing the frozen deployment versions, fixed model
dimensions, canonical :func:`training.network.named_parameters` manifest, and
all actor tensors as row-major little-endian float32 values.

Format version 1 is byte-exact and uses no implicit native-width values::

    16 bytes  magic ``GENBOT_ACTOR\\0\\0\\0\\0``
    22 u32    fixed header fields in :data:`HEADER_U32_FIELDS` order
     2 u64    parameter_count, tensor_section_nbytes

    repeated tensor records (exactly in ``network.named_parameters`` order):
       u16    ASCII name length
       u8     rank
       u8     dtype code (1 means IEEE-754 float32)
       rank*u32 dimensions
       u64    element count
       u64    data byte count
       bytes  row-major little-endian float32 data

    32 bytes  SHA-256 of every preceding byte

All integers are little-endian.  There is no alignment padding.  The strict
reader requires the current compiled metadata, tensor names, shapes, dtype,
counts, finite values, section length, and digest before returning any tensor.
"""

from __future__ import annotations

import functools
import hashlib
import hmac
import math
import os
import struct
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jax
import jax.random as jrandom
import numpy as np

from training import deployment as D
from training import features as F
from training import memory as M
from training import network as N
from training import policy as P
from training import tactical_version as TV
from training import wire as W


MAGIC = b"GENBOT_ACTOR\x00\x00\x00\x00"
FORMAT_VERSION = 1
DTYPE_FLOAT32 = 1
SHA256_NBYTES = hashlib.sha256().digest_size

# This tuple is the file header contract.  Keep it visible so independent
# consumers can reproduce the exact order without relying on dataclass layout.
HEADER_U32_FIELDS = (
    "format_version",
    "header_nbytes",
    "wire_abi_version",
    "memory_abi_version",
    "channel_abi_version",
    "scalar_abi_version",
    "action_abi_version",
    "tactical_version",
    "deployment_tactical_adapter_version",
    "weight_abi_version",
    "board_size",
    "input_planes",
    "input_scalars",
    "trunk_channels",
    "residual_blocks",
    "scalar_hidden",
    "scalar_embed",
    "type_hidden",
    "move_channels",
    "action_types",
    "head_summaries",
    "tensor_count",
)

_HEADER = struct.Struct("<16s" + "I" * len(HEADER_U32_FIELDS) + "QQ")
_TENSOR_PREFIX = struct.Struct("<HBB")
_TENSOR_COUNTS = struct.Struct("<QQ")
_U32 = struct.Struct("<I")
_LITTLE_FLOAT32 = np.dtype("<f4")
_NATIVE_FLOAT32 = np.dtype(np.float32)


class ActorExportFormatError(ValueError):
    """Raised when an actor export violates the exact format contract."""


@dataclass(frozen=True)
class ActorExportMetadata:
    """The fixed version, model, and manifest metadata stored in the header."""

    format_version: int
    header_nbytes: int
    wire_abi_version: int
    memory_abi_version: int
    channel_abi_version: int
    scalar_abi_version: int
    action_abi_version: int
    tactical_version: int
    deployment_tactical_adapter_version: int
    weight_abi_version: int
    board_size: int
    input_planes: int
    input_scalars: int
    trunk_channels: int
    residual_blocks: int
    scalar_hidden: int
    scalar_embed: int
    type_hidden: int
    move_channels: int
    action_types: int
    head_summaries: int
    tensor_count: int
    parameter_count: int
    tensor_section_nbytes: int


@dataclass(frozen=True)
class ActorExportTensor:
    """One validated canonical named float32 tensor."""

    name: str
    shape: tuple[int, ...]
    values: np.ndarray


@dataclass(frozen=True)
class ActorExport:
    """A fully validated actor export."""

    metadata: ActorExportMetadata
    tensors: tuple[ActorExportTensor, ...]
    sha256: str

    def named_tensors(self) -> tuple[tuple[str, np.ndarray], ...]:
        """Return tensors in the canonical export order."""

        return tuple((tensor.name, tensor.values) for tensor in self.tensors)


@dataclass(frozen=True)
class _TensorSchema:
    name: str
    shape: tuple[int, ...]

    @property
    def element_count(self) -> int:
        return math.prod(self.shape)

    @property
    def data_nbytes(self) -> int:
        return self.element_count * _LITTLE_FLOAT32.itemsize

    @property
    def record_nbytes(self) -> int:
        return (
            _TENSOR_PREFIX.size
            + len(self.name.encode("ascii"))
            + len(self.shape) * _U32.size
            + _TENSOR_COUNTS.size
            + self.data_nbytes
        )


@functools.lru_cache(maxsize=1)
def parameter_schema() -> tuple[_TensorSchema, ...]:
    """Return the canonical current actor tensor names and shapes."""

    template = N.init_actor(jrandom.PRNGKey(0))
    schema = tuple(
        _TensorSchema(name=name, shape=tuple(int(value) for value in tensor.shape))
        for name, tensor in N.named_parameters(template)
    )
    names = tuple(item.name for item in schema)
    if not schema or len(set(names)) != len(names):
        raise RuntimeError("actor parameter schema must contain unique named tensors")
    for item in schema:
        try:
            encoded = item.name.encode("ascii")
        except UnicodeEncodeError as error:
            raise RuntimeError("actor parameter names must be ASCII") from error
        if not encoded or len(encoded) > 0xFFFF:
            raise RuntimeError("actor parameter name length is not exportable")
        if len(item.shape) > 0xFF or any(
            dimension < 1 or dimension > 0xFFFFFFFF for dimension in item.shape
        ):
            raise RuntimeError(f"actor parameter {item.name} has an unsupported shape")
    return schema


def expected_metadata() -> ActorExportMetadata:
    """Return the exact header metadata required by this runtime."""

    schema = parameter_schema()
    return ActorExportMetadata(
        format_version=FORMAT_VERSION,
        header_nbytes=_HEADER.size,
        wire_abi_version=W.WIRE_ABI_VERSION,
        memory_abi_version=M.MEMORY_ABI_VERSION,
        channel_abi_version=F.CHANNEL_ABI_VERSION,
        scalar_abi_version=F.SCALAR_ABI_VERSION,
        action_abi_version=P.ACTION_ABI_VERSION,
        tactical_version=TV.TACTICAL_VERSION,
        deployment_tactical_adapter_version=(
            D.DEPLOYMENT_TACTICAL_ADAPTER_VERSION
        ),
        weight_abi_version=N.WEIGHT_ABI_VERSION,
        board_size=N.BOARD_SIZE,
        input_planes=N.NUM_INPUT_PLANES,
        input_scalars=N.NUM_INPUT_SCALARS,
        trunk_channels=N.CHANNELS,
        residual_blocks=len(N.DILATIONS),
        scalar_hidden=N.SCALAR_HIDDEN,
        scalar_embed=N.SCALAR_EMBED,
        type_hidden=N.TYPE_HIDDEN,
        move_channels=N.NUM_MOVE_CHANNELS,
        action_types=N.NUM_ACTION_TYPES,
        head_summaries=N.NUM_HEAD_SUMMARIES,
        tensor_count=len(schema),
        parameter_count=sum(item.element_count for item in schema),
        tensor_section_nbytes=sum(item.record_nbytes for item in schema),
    )


def _header_values(metadata: ActorExportMetadata) -> tuple[int, ...]:
    return tuple(int(getattr(metadata, name)) for name in HEADER_U32_FIELDS)


def _host_float32(value: Any, schema: _TensorSchema) -> np.ndarray:
    if isinstance(value, jax.core.Tracer):
        raise TypeError(f"actor parameter {schema.name} must be concrete")
    try:
        array = np.asarray(jax.device_get(value))
    except (TypeError, ValueError) as error:
        raise TypeError(f"actor parameter {schema.name} must be an array") from error
    if tuple(array.shape) != schema.shape:
        raise TypeError(
            f"actor parameter {schema.name} must have shape {schema.shape}, "
            f"got {array.shape}"
        )
    if np.dtype(array.dtype) != _NATIVE_FLOAT32:
        raise TypeError(
            f"actor parameter {schema.name} must have dtype float32, "
            f"got {array.dtype}"
        )
    if not bool(np.all(np.isfinite(array))):
        raise TypeError(
            f"actor parameter {schema.name} must contain only finite values"
        )
    return np.ascontiguousarray(array.astype(_LITTLE_FLOAT32, copy=False))


def _validated_named_parameters(
    actor_params: Any,
) -> tuple[tuple[_TensorSchema, np.ndarray], ...]:
    schema = parameter_schema()
    try:
        named = N.named_parameters(actor_params)
    except (AttributeError, TypeError, ValueError) as error:
        raise TypeError("actor parameters do not have the canonical tree shape") from error
    names = tuple(name for name, _ in named)
    expected_names = tuple(item.name for item in schema)
    if names != expected_names:
        raise TypeError(
            "actor parameter names/order do not match the canonical weight ABI"
        )
    return tuple(
        (expected, _host_float32(value, expected))
        for expected, (_, value) in zip(schema, named, strict=True)
    )


def serialize_actor(actor_params: Any) -> bytes:
    """Serialize one exact finite actor parameter tree to format-v1 bytes."""

    named = _validated_named_parameters(actor_params)
    metadata = expected_metadata()
    records = bytearray()
    for schema, array in named:
        name = schema.name.encode("ascii")
        records.extend(
            _TENSOR_PREFIX.pack(len(name), len(schema.shape), DTYPE_FLOAT32)
        )
        records.extend(name)
        for dimension in schema.shape:
            records.extend(_U32.pack(dimension))
        records.extend(
            _TENSOR_COUNTS.pack(schema.element_count, schema.data_nbytes)
        )
        records.extend(array.tobytes(order="C"))

    if len(records) != metadata.tensor_section_nbytes:
        raise RuntimeError("actor tensor section length disagrees with its schema")
    header = _HEADER.pack(
        MAGIC,
        *_header_values(metadata),
        metadata.parameter_count,
        metadata.tensor_section_nbytes,
    )
    content = header + bytes(records)
    return content + hashlib.sha256(content).digest()


class _Reader:
    def __init__(self, data: bytes, start: int, end: int):
        self.data = data
        self.offset = start
        self.end = end

    def take(self, size: int, context: str) -> bytes:
        if size < 0 or self.offset + size > self.end:
            raise ActorExportFormatError(
                f"actor export is truncated while reading {context}"
            )
        payload = self.data[self.offset : self.offset + size]
        self.offset += size
        return payload

    def unpack(self, layout: struct.Struct, context: str) -> tuple[Any, ...]:
        return layout.unpack(self.take(layout.size, context))


def _metadata_from_header(values: tuple[Any, ...]) -> ActorExportMetadata:
    u32_count = len(HEADER_U32_FIELDS)
    u32_values = values[1 : 1 + u32_count]
    parameter_count, tensor_section_nbytes = values[1 + u32_count :]
    fields = dict(zip(HEADER_U32_FIELDS, u32_values, strict=True))
    return ActorExportMetadata(
        **fields,
        parameter_count=parameter_count,
        tensor_section_nbytes=tensor_section_nbytes,
    )


def _validate_metadata(actual: ActorExportMetadata) -> None:
    expected = expected_metadata()
    for field in ActorExportMetadata.__dataclass_fields__:
        observed = getattr(actual, field)
        wanted = getattr(expected, field)
        if observed != wanted:
            raise ActorExportFormatError(
                f"actor export {field} mismatch: got {observed}, expected {wanted}"
            )


def parse_actor_export(data: bytes | bytearray | memoryview) -> ActorExport:
    """Parse and fully validate one in-memory actor export."""

    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise TypeError("actor export data must be bytes-like")
    raw = bytes(data)
    minimum = _HEADER.size + SHA256_NBYTES
    if len(raw) < minimum:
        raise ActorExportFormatError(
            f"actor export is truncated: got {len(raw)} bytes, need at least {minimum}"
        )

    header_values = _HEADER.unpack_from(raw)
    if header_values[0] != MAGIC:
        raise ActorExportFormatError("actor export magic mismatch")
    metadata = _metadata_from_header(header_values)
    content_end = _HEADER.size + metadata.tensor_section_nbytes
    expected_file_nbytes = content_end + SHA256_NBYTES
    if len(raw) != expected_file_nbytes:
        raise ActorExportFormatError(
            "actor export length mismatch: "
            f"got {len(raw)}, expected {expected_file_nbytes}"
        )

    stored_digest = raw[content_end:]
    computed_digest = hashlib.sha256(raw[:content_end]).digest()
    if not hmac.compare_digest(stored_digest, computed_digest):
        raise ActorExportFormatError("actor export SHA-256 integrity mismatch")
    _validate_metadata(metadata)

    reader = _Reader(raw, _HEADER.size, content_end)
    schema = parameter_schema()
    seen_names: set[str] = set()
    tensors = []
    parameter_count = 0
    for tensor_index, expected in enumerate(schema):
        name_nbytes, rank, dtype_code = reader.unpack(
            _TENSOR_PREFIX, f"tensor {tensor_index} prefix"
        )
        if name_nbytes == 0:
            raise ActorExportFormatError("actor export tensor name must not be empty")
        name_bytes = reader.take(name_nbytes, f"tensor {tensor_index} name")
        try:
            name = name_bytes.decode("ascii")
        except UnicodeDecodeError as error:
            raise ActorExportFormatError(
                f"actor export tensor {tensor_index} name must be ASCII"
            ) from error
        if name in seen_names:
            raise ActorExportFormatError(
                f"actor export contains duplicate tensor name {name!r}"
            )
        seen_names.add(name)
        if name != expected.name:
            raise ActorExportFormatError(
                "actor export tensor name/order mismatch at index "
                f"{tensor_index}: got {name!r}, expected {expected.name!r}"
            )
        if rank != len(expected.shape):
            raise ActorExportFormatError(
                f"actor export tensor {name} rank mismatch: "
                f"got {rank}, expected {len(expected.shape)}"
            )
        if dtype_code != DTYPE_FLOAT32:
            raise ActorExportFormatError(
                f"actor export tensor {name} dtype code mismatch: "
                f"got {dtype_code}, expected {DTYPE_FLOAT32}"
            )
        shape = tuple(
            reader.unpack(_U32, f"tensor {name} dimension {axis}")[0]
            for axis in range(rank)
        )
        if shape != expected.shape:
            raise ActorExportFormatError(
                f"actor export tensor {name} shape mismatch: "
                f"got {shape}, expected {expected.shape}"
            )
        element_count, data_nbytes = reader.unpack(
            _TENSOR_COUNTS, f"tensor {name} counts"
        )
        if element_count != expected.element_count:
            raise ActorExportFormatError(
                f"actor export tensor {name} element count mismatch: "
                f"got {element_count}, expected {expected.element_count}"
            )
        if data_nbytes != expected.data_nbytes:
            raise ActorExportFormatError(
                f"actor export tensor {name} byte count mismatch: "
                f"got {data_nbytes}, expected {expected.data_nbytes}"
            )
        payload = reader.take(data_nbytes, f"tensor {name} data")
        values = np.frombuffer(payload, dtype=_LITTLE_FLOAT32).reshape(shape)
        if not bool(np.all(np.isfinite(values))):
            raise ActorExportFormatError(
                f"actor export tensor {name} contains non-finite values"
            )
        # Detach from the input bytes and expose the host-native dtype.
        values = np.array(values, dtype=_NATIVE_FLOAT32, order="C", copy=True)
        tensors.append(ActorExportTensor(name=name, shape=shape, values=values))
        parameter_count += element_count

    if reader.offset != reader.end:
        raise ActorExportFormatError(
            f"actor export has {reader.end - reader.offset} trailing tensor bytes"
        )
    if parameter_count != metadata.parameter_count:
        raise ActorExportFormatError(
            "actor export parsed parameter count disagrees with its header"
        )
    return ActorExport(
        metadata=metadata,
        tensors=tuple(tensors),
        sha256=stored_digest.hex(),
    )


def load_actor_export(path: str | os.PathLike) -> ActorExport:
    """Read and fully validate one actor export file."""

    return parse_actor_export(Path(path).read_bytes())


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def save_actor_export(
    path: str | os.PathLike, actor_params: Any
) -> ActorExport:
    """Atomically validate and write one actor export, then return its manifest."""

    payload = serialize_actor(actor_params)
    parsed = parse_actor_export(payload)
    destination = Path(path)
    if destination.name in ("", ".", ".."):
        raise ValueError("actor export path must name a file")
    if destination.is_symlink():
        raise ValueError("actor export destination must not be a symlink")
    destination.parent.mkdir(parents=True, exist_ok=True)

    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix=f".{destination.name}.",
            suffix=".tmp",
            dir=destination.parent,
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        if destination.is_symlink():
            raise ValueError("actor export destination became a symlink")
        os.replace(temporary, destination)
        temporary = None
        _fsync_directory(destination.parent)
    finally:
        if temporary is not None:
            try:
                temporary.unlink()
            except FileNotFoundError:
                pass
    return parsed
