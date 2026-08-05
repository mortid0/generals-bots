"""Acceptance tests for the Stage 11 versioned actor export boundary."""

from __future__ import annotations

import hashlib
import json
import os
import struct
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import jax.random as jrandom
import numpy as np
import pytest

from scripts import stage11_export as CLI
from training import actor_export as AE
from training import deployment as D
from training import features as F
from training import memory as M
from training import network as N
from training import policy as P
from training import tactical_version as TV
from training import wire as W


@pytest.fixture(scope="module")
def actor_params():
    params = N.init_actor(jrandom.PRNGKey(20260805))
    jax.block_until_ready(params)
    return params


@pytest.fixture(scope="module")
def actor_bytes(actor_params) -> bytes:
    return AE.serialize_actor(actor_params)


def _copy_tree(tree):
    return jax.tree.map(lambda value: value, tree)


def _resign(raw: bytearray) -> bytes:
    raw[-AE.SHA256_NBYTES :] = hashlib.sha256(
        raw[: -AE.SHA256_NBYTES]
    ).digest()
    return bytes(raw)


def _set_header_u32(raw: bytes, field: str, value: int) -> bytes:
    mutated = bytearray(raw)
    offset = len(AE.MAGIC) + 4 * AE.HEADER_U32_FIELDS.index(field)
    struct.pack_into("<I", mutated, offset, value)
    return _resign(mutated)


def _set_header_u64(raw: bytes, index: int, value: int) -> bytes:
    mutated = bytearray(raw)
    offset = len(AE.MAGIC) + 4 * len(AE.HEADER_U32_FIELDS) + 8 * index
    struct.pack_into("<Q", mutated, offset, value)
    return _resign(mutated)


@dataclass(frozen=True)
class _Record:
    prefix: int
    name_offset: int
    name: str
    rank_offset: int
    dtype_offset: int
    dims_offset: int
    counts_offset: int
    data_offset: int
    data_nbytes: int


def _record_locations(raw: bytes) -> tuple[_Record, ...]:
    metadata = AE.expected_metadata()
    offset = metadata.header_nbytes
    records = []
    for _ in range(metadata.tensor_count):
        prefix = offset
        name_nbytes, rank, _ = struct.unpack_from("<HBB", raw, prefix)
        name_offset = prefix + 4
        name = raw[name_offset : name_offset + name_nbytes].decode("ascii")
        dims_offset = name_offset + name_nbytes
        counts_offset = dims_offset + 4 * rank
        _, data_nbytes = struct.unpack_from("<QQ", raw, counts_offset)
        data_offset = counts_offset + 16
        records.append(
            _Record(
                prefix=prefix,
                name_offset=name_offset,
                name=name,
                rank_offset=prefix + 2,
                dtype_offset=prefix + 3,
                dims_offset=dims_offset,
                counts_offset=counts_offset,
                data_offset=data_offset,
                data_nbytes=data_nbytes,
            )
        )
        offset = data_offset + data_nbytes
    assert offset == len(raw) - AE.SHA256_NBYTES
    return tuple(records)


def test_format_v1_round_trip_is_canonical_little_endian_and_integrity_bound(
    actor_params, actor_bytes
):
    parsed = AE.parse_actor_export(actor_bytes)
    metadata = parsed.metadata

    assert len(AE.MAGIC) == 16
    assert actor_bytes[:16] == b"GENBOT_ACTOR\0\0\0\0"
    assert struct.unpack_from("<I", actor_bytes, 16)[0] == AE.FORMAT_VERSION
    assert actor_bytes[-32:] == hashlib.sha256(actor_bytes[:-32]).digest()
    assert parsed.sha256 == actor_bytes[-32:].hex()

    assert metadata.format_version == 1
    assert metadata.header_nbytes == 120
    assert metadata.wire_abi_version == W.WIRE_ABI_VERSION == 1
    assert metadata.memory_abi_version == M.MEMORY_ABI_VERSION == 1
    assert metadata.channel_abi_version == F.CHANNEL_ABI_VERSION == 1
    assert metadata.scalar_abi_version == F.SCALAR_ABI_VERSION == 1
    assert metadata.action_abi_version == P.ACTION_ABI_VERSION == 1
    assert metadata.tactical_version == TV.TACTICAL_VERSION == 1
    assert (
        metadata.deployment_tactical_adapter_version
        == D.DEPLOYMENT_TACTICAL_ADAPTER_VERSION
        == 1
    )
    assert metadata.weight_abi_version == N.WEIGHT_ABI_VERSION == 1
    assert (
        metadata.board_size,
        metadata.input_planes,
        metadata.input_scalars,
        metadata.trunk_channels,
        metadata.residual_blocks,
        metadata.scalar_hidden,
        metadata.scalar_embed,
        metadata.type_hidden,
        metadata.move_channels,
        metadata.action_types,
        metadata.head_summaries,
    ) == (21, 31, 16, 48, 6, 64, 32, 64, 8, 3, 8)
    assert metadata.tensor_count == 56
    assert metadata.parameter_count == 308_396
    assert len(actor_bytes) == (
        metadata.header_nbytes
        + metadata.tensor_section_nbytes
        + AE.SHA256_NBYTES
    )

    expected = N.named_parameters(actor_params)
    assert tuple(name for name, _ in parsed.named_tensors()) == tuple(
        name for name, _ in expected
    )
    for (name, actual), (expected_name, expected_value) in zip(
        parsed.named_tensors(), expected, strict=True
    ):
        assert name == expected_name
        assert actual.dtype == np.dtype(np.float32)
        assert actual.flags.c_contiguous
        np.testing.assert_array_equal(actual, expected_value)

    first_record = _record_locations(actor_bytes)[0]
    first_value = dict(expected)[first_record.name].reshape(-1)[0]
    assert actor_bytes[
        first_record.data_offset : first_record.data_offset + 4
    ] == struct.pack("<f", float(first_value))


def test_serialization_is_deterministic(actor_params, actor_bytes):
    assert AE.serialize_actor(actor_params) == actor_bytes
    assert AE.serialize_actor(_copy_tree(actor_params)) == actor_bytes


@pytest.mark.parametrize(
    "field",
    [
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
    ],
)
def test_parser_rejects_every_wrong_fixed_u32_metadata(actor_bytes, field):
    expected = getattr(AE.expected_metadata(), field)
    mutated = _set_header_u32(actor_bytes, field, expected + 1)
    with pytest.raises(AE.ActorExportFormatError, match=field):
        AE.parse_actor_export(mutated)


def test_parser_rejects_wrong_parameter_and_section_counts(actor_bytes):
    metadata = AE.expected_metadata()
    with pytest.raises(AE.ActorExportFormatError, match="parameter_count"):
        AE.parse_actor_export(
            _set_header_u64(actor_bytes, 0, metadata.parameter_count + 1)
        )

    # A section-size mutation changes the declared file length and must fail
    # before a reader can reinterpret a checksum or an appended record.
    with pytest.raises(AE.ActorExportFormatError, match="length mismatch"):
        AE.parse_actor_export(
            _set_header_u64(actor_bytes, 1, metadata.tensor_section_nbytes + 1)
        )


def test_parser_rejects_bad_magic_checksum_truncation_and_trailing_bytes(
    actor_bytes,
):
    bad_magic = bytearray(actor_bytes)
    bad_magic[0] ^= 1
    with pytest.raises(AE.ActorExportFormatError, match="magic"):
        AE.parse_actor_export(_resign(bad_magic))

    bad_checksum = bytearray(actor_bytes)
    bad_checksum[-1] ^= 1
    with pytest.raises(AE.ActorExportFormatError, match="SHA-256"):
        AE.parse_actor_export(bad_checksum)

    for truncated in (
        actor_bytes[:10],
        actor_bytes[: AE.expected_metadata().header_nbytes],
        actor_bytes[:-1],
        actor_bytes[:-AE.SHA256_NBYTES],
    ):
        with pytest.raises(AE.ActorExportFormatError):
            AE.parse_actor_export(truncated)

    with pytest.raises(AE.ActorExportFormatError, match="length mismatch"):
        AE.parse_actor_export(actor_bytes + b"\0")


def test_parser_rejects_unknown_nonascii_and_duplicate_tensor_names(actor_bytes):
    records = _record_locations(actor_bytes)

    unknown = bytearray(actor_bytes)
    first = records[0]
    unknown[first.name_offset : first.name_offset + len(first.name)] = (
        b"x" * len(first.name)
    )
    with pytest.raises(AE.ActorExportFormatError, match="name/order"):
        AE.parse_actor_export(_resign(unknown))

    nonascii = bytearray(actor_bytes)
    nonascii[first.name_offset] = 0xFF
    with pytest.raises(AE.ActorExportFormatError, match="ASCII"):
        AE.parse_actor_export(_resign(nonascii))

    pair = next(
        (left, right)
        for left_index, left in enumerate(records)
        for right in records[left_index + 1 :]
        if len(left.name) == len(right.name)
    )
    duplicate = bytearray(actor_bytes)
    duplicate[
        pair[1].name_offset : pair[1].name_offset + len(pair[1].name)
    ] = pair[0].name.encode("ascii")
    with pytest.raises(AE.ActorExportFormatError, match="duplicate"):
        AE.parse_actor_export(_resign(duplicate))


def test_parser_rejects_wrong_rank_dtype_shape_and_tensor_counts(actor_bytes):
    first = _record_locations(actor_bytes)[0]

    wrong_rank = bytearray(actor_bytes)
    wrong_rank[first.rank_offset] += 1
    with pytest.raises(AE.ActorExportFormatError, match="rank"):
        AE.parse_actor_export(_resign(wrong_rank))

    wrong_dtype = bytearray(actor_bytes)
    wrong_dtype[first.dtype_offset] = 2
    with pytest.raises(AE.ActorExportFormatError, match="dtype code"):
        AE.parse_actor_export(_resign(wrong_dtype))

    wrong_shape = bytearray(actor_bytes)
    dimension = struct.unpack_from("<I", wrong_shape, first.dims_offset)[0]
    struct.pack_into("<I", wrong_shape, first.dims_offset, dimension + 1)
    with pytest.raises(AE.ActorExportFormatError, match="shape"):
        AE.parse_actor_export(_resign(wrong_shape))

    element_count, data_nbytes = struct.unpack_from(
        "<QQ", actor_bytes, first.counts_offset
    )
    wrong_elements = bytearray(actor_bytes)
    struct.pack_into("<Q", wrong_elements, first.counts_offset, element_count + 1)
    with pytest.raises(AE.ActorExportFormatError, match="element count"):
        AE.parse_actor_export(_resign(wrong_elements))

    wrong_nbytes = bytearray(actor_bytes)
    struct.pack_into("<Q", wrong_nbytes, first.counts_offset + 8, data_nbytes + 4)
    with pytest.raises(AE.ActorExportFormatError, match="byte count"):
        AE.parse_actor_export(_resign(wrong_nbytes))


def test_parser_rejects_nonfinite_tensor_even_with_valid_integrity(actor_bytes):
    first = _record_locations(actor_bytes)[0]
    for value in (float("nan"), float("inf"), -float("inf")):
        mutated = bytearray(actor_bytes)
        struct.pack_into("<f", mutated, first.data_offset, value)
        with pytest.raises(AE.ActorExportFormatError, match="non-finite"):
            AE.parse_actor_export(_resign(mutated))


def test_serializer_rejects_wrong_tree_shape_dtype_and_nonfinite(actor_params):
    extra = _copy_tree(actor_params)
    extra["unexpected"] = jnp.zeros((1,), dtype=jnp.float32)
    with pytest.raises(TypeError, match="names/order"):
        AE.serialize_actor(extra)

    wrong_shape = _copy_tree(actor_params)
    wrong_shape["stem"]["b"] = wrong_shape["stem"]["b"][:-1]
    with pytest.raises(TypeError, match="shape"):
        AE.serialize_actor(wrong_shape)

    wrong_dtype = _copy_tree(actor_params)
    wrong_dtype["stem"]["b"] = wrong_dtype["stem"]["b"].astype(jnp.float16)
    with pytest.raises(TypeError, match="dtype float32"):
        AE.serialize_actor(wrong_dtype)

    nonfinite = _copy_tree(actor_params)
    nonfinite["stem"]["b"] = nonfinite["stem"]["b"].at[0].set(jnp.nan)
    with pytest.raises(TypeError, match="finite"):
        AE.serialize_actor(nonfinite)


def test_atomic_save_load_and_failed_replace_preserves_previous_file(
    actor_params, tmp_path, monkeypatch
):
    destination = tmp_path / "nested" / "actor.bin"
    exported = AE.save_actor_export(destination, actor_params)
    loaded = AE.load_actor_export(destination)
    assert loaded.sha256 == exported.sha256
    assert destination.read_bytes() == AE.serialize_actor(actor_params)

    previous = destination.read_bytes()

    def fail_replace(_source, _destination):
        raise OSError("injected replace failure")

    monkeypatch.setattr(AE.os, "replace", fail_replace)
    with pytest.raises(OSError, match="injected"):
        AE.save_actor_export(destination, actor_params)
    assert destination.read_bytes() == previous
    assert not list(destination.parent.glob(f".{destination.name}.*.tmp"))


def test_save_rejects_symlink_destination(actor_params, tmp_path):
    target = tmp_path / "target.bin"
    target.write_bytes(b"protected")
    link = tmp_path / "actor.bin"
    link.symlink_to(target)
    with pytest.raises(ValueError, match="symlink"):
        AE.save_actor_export(link, actor_params)
    assert target.read_bytes() == b"protected"


def test_cli_requires_exactly_one_explicit_source(tmp_path):
    output = tmp_path / "actor.bin"
    with pytest.raises(SystemExit):
        CLI.main(["--output", str(output)])
    with pytest.raises(SystemExit):
        CLI.main(
            [
                "--checkpoint",
                "base.checkpoint",
                "--fixture-seed",
                "7",
                "--output",
                str(output),
            ]
        )
    with pytest.raises(SystemExit):
        CLI.main(["--fixture-seed", "-1", "--output", str(output)])


def test_cli_fixture_seed_is_explicit_deterministic_and_reported(
    tmp_path, capsys
):
    output = tmp_path / "fixture.bin"
    assert CLI.main(["--fixture-seed", "7", "--output", str(output)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["source"] == {"kind": "fixture_seed", "seed": 7}
    assert report["output"] == str(output)
    assert report["format_version"] == AE.FORMAT_VERSION
    assert report["file_nbytes"] == output.stat().st_size
    assert report["sha256"] == AE.load_actor_export(output).sha256
    assert output.read_bytes() == AE.serialize_actor(
        N.init_actor(jrandom.PRNGKey(7))
    )


def test_cli_checkpoint_uses_canonical_base_loader_and_actor_params(
    actor_params, tmp_path, capsys, monkeypatch
):
    checkpoint_path = tmp_path / "canonical-base.checkpoint"
    output = tmp_path / "checkpoint-actor.bin"
    calls = []

    def load_checkpoint(path):
        calls.append(Path(path))
        return SimpleNamespace(
            learner_state=SimpleNamespace(actor_params=actor_params)
        )

    monkeypatch.setattr(CLI.K, "load_checkpoint", load_checkpoint)
    assert (
        CLI.main(
            [
                "--checkpoint",
                str(checkpoint_path),
                "--output",
                str(output),
            ]
        )
        == 0
    )
    report = json.loads(capsys.readouterr().out)
    assert calls == [checkpoint_path]
    assert report["source"] == {
        "kind": "checkpoint",
        "path": str(checkpoint_path),
    }
    assert output.read_bytes() == AE.serialize_actor(actor_params)


def test_parser_rejects_non_bytes_input():
    with pytest.raises(TypeError, match="bytes-like"):
        AE.parse_actor_export(Path("actor.bin"))
