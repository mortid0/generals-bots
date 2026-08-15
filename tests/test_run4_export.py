"""Acceptance tests for the isolated Run4 deployment boundary."""

from __future__ import annotations

import hashlib
import struct

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from training import features, memory, policy, wire
from training.run4 import export as E
from training.run4 import history, network
from training.run4.config import Run4Config, Run4ModelConfig, scale_model_config


@pytest.fixture(scope="module")
def config() -> Run4Config:
    return Run4Config(
        run_name="run4-export-test",
        model=Run4ModelConfig(
            depth=1,
            embed_dim=24,
            num_heads=4,
            ff_factor=2,
            temporal_hidden=16,
            value_bins=8,
            use_bfloat16=False,
        ),
    )


@pytest.fixture(scope="module")
def params(config):
    value = network.init_actor(jax.random.PRNGKey(444), config.model)
    jax.block_until_ready(value)
    return value


@pytest.fixture(scope="module")
def payload(params, config) -> bytes:
    return E.serialize_actor(params, config)


def _resign(raw: bytearray) -> bytes:
    raw[-E.SHA256_NBYTES :] = hashlib.sha256(
        raw[: -E.SHA256_NBYTES]
    ).digest()
    return bytes(raw)


def _header_u32(payload: bytes, field: str, value: int) -> bytes:
    raw = bytearray(payload)
    offset = len(E.MAGIC) + 4 * E.HEADER_U32_FIELDS.index(field)
    struct.pack_into("<I", raw, offset, value)
    return _resign(raw)


def _first_record(payload: bytes, config: Run4Config):
    metadata = E.expected_metadata(config)
    prefix = metadata.header_nbytes + metadata.config_nbytes
    name_nbytes, rank, _ = struct.unpack_from("<HBB", payload, prefix)
    name_offset = prefix + 4
    dims_offset = name_offset + name_nbytes
    counts_offset = dims_offset + 4 * rank
    _, data_nbytes = struct.unpack_from("<QQ", payload, counts_offset)
    return {
        "name_offset": name_offset,
        "counts_offset": counts_offset,
        "data_offset": counts_offset + 16,
        "data_nbytes": data_nbytes,
    }


def test_fp16_v2_round_trip_is_self_contained_and_dequantizes_to_fp32(
    params, config, payload
):
    parsed = E.parse_actor_export(payload)
    metadata = parsed.metadata
    assert len(E.MAGIC) == 16
    assert payload[:16] == b"GENBOT_RUN4_V2\0\0"
    assert payload[-32:] == hashlib.sha256(payload[:-32]).digest()
    assert parsed.config == config
    assert parsed.file_nbytes == len(payload) == E.estimated_export_nbytes(config)
    assert metadata.format_version == 2
    assert metadata.wire_abi_version == wire.WIRE_ABI_VERSION
    assert metadata.memory_abi_version == memory.MEMORY_ABI_VERSION
    assert metadata.channel_abi_version == features.CHANNEL_ABI_VERSION
    assert metadata.scalar_abi_version == features.SCALAR_ABI_VERSION
    assert metadata.action_abi_version == policy.ACTION_ABI_VERSION
    assert metadata.history_abi_version == history.HISTORY_ABI_VERSION
    assert metadata.weight_abi_version == network.WEIGHT_ABI_VERSION
    assert metadata.storage_dtype == "float16"

    expected = network.named_parameters(params)
    assert tuple(name for name, _ in parsed.named_tensors()) == tuple(
        name for name, _ in expected
    )
    for (_, actual), (_, master) in zip(
        parsed.named_tensors(), expected, strict=True
    ):
        assert actual.dtype == np.dtype(np.float32)
        assert actual.flags.c_contiguous
        np.testing.assert_array_equal(
            actual, np.asarray(master).astype(np.float16).astype(np.float32)
        )
    parity = E.verify_dequantized_parity(params, parsed)
    assert parity["parameter_count"] == metadata.parameter_count
    assert parity["max_abs_quantization_error"] >= 0.0

    restored = E.restore_actor_params(parsed)
    for (name, actual), (expected_name, expected_value) in zip(
        network.named_parameters(restored), parsed.named_tensors(), strict=True
    ):
        assert name == expected_name
        np.testing.assert_array_equal(actual, expected_value)


def test_serialization_is_deterministic_and_fp32_mode_is_exact(params, config, payload):
    assert E.serialize_actor(params, config) == payload
    fp32 = E.parse_actor_export(
        E.serialize_actor(params, config, storage_dtype="float32")
    )
    assert fp32.metadata.storage_dtype == "float32"
    for (_, actual), (_, expected) in zip(
        fp32.named_tensors(), network.named_parameters(params), strict=True
    ):
        np.testing.assert_array_equal(actual, expected)


def test_parser_rejects_digest_truncation_magic_and_resigned_abi(payload):
    corrupted = bytearray(payload)
    corrupted[len(corrupted) // 2] ^= 0x01
    with pytest.raises(E.Run4ExportFormatError, match="SHA-256"):
        E.parse_actor_export(corrupted)
    with pytest.raises(E.Run4ExportFormatError, match="truncated|length"):
        E.parse_actor_export(payload[:-1])
    corrupted = bytearray(payload)
    corrupted[0] ^= 0x01
    with pytest.raises(E.Run4ExportFormatError, match="magic"):
        E.parse_actor_export(corrupted)
    with pytest.raises(E.Run4ExportFormatError, match="history_abi_version"):
        E.parse_actor_export(
            _header_u32(
                payload,
                "history_abi_version",
                history.HISTORY_ABI_VERSION + 1,
            )
        )


def test_parser_rejects_resigned_config_name_counts_and_nonfinite(
    payload, config
):
    metadata = E.expected_metadata(config)
    invalid_config = bytearray(payload)
    config_offset = metadata.header_nbytes
    invalid_config[config_offset] = ord("[")
    with pytest.raises(E.Run4ExportFormatError, match="config"):
        E.parse_actor_export(_resign(invalid_config))

    first = _first_record(payload, config)
    invalid_name = bytearray(payload)
    invalid_name[first["name_offset"]] ^= 0x01
    with pytest.raises(E.Run4ExportFormatError, match="name/order"):
        E.parse_actor_export(_resign(invalid_name))

    invalid_counts = bytearray(payload)
    count, nbytes = struct.unpack_from("<QQ", invalid_counts, first["counts_offset"])
    struct.pack_into(
        "<QQ", invalid_counts, first["counts_offset"], count + 1, nbytes
    )
    with pytest.raises(E.Run4ExportFormatError, match="counts"):
        E.parse_actor_export(_resign(invalid_counts))

    nonfinite = bytearray(payload)
    nonfinite[first["data_offset"] : first["data_offset"] + 2] = b"\x00\x7c"
    with pytest.raises(E.Run4ExportFormatError, match="non-finite"):
        E.parse_actor_export(_resign(nonfinite))


def test_writer_rejects_wrong_tree_dtype_nonfinite_and_storage(params, config):
    wrong_dtype = jax.tree.map(lambda value: value, params)
    wrong_dtype["value_token"] = wrong_dtype["value_token"].astype(jnp.float16)
    with pytest.raises(TypeError, match="float32 master"):
        E.serialize_actor(wrong_dtype, config)

    nonfinite = jax.tree.map(lambda value: value, params)
    nonfinite["value_token"] = nonfinite["value_token"].at[0].set(jnp.inf)
    with pytest.raises(TypeError, match="non-finite"):
        E.serialize_actor(nonfinite, config)

    overflowing = jax.tree.map(lambda value: value, params)
    overflowing["value_token"] = overflowing["value_token"].at[0].set(1.0e10)
    with pytest.raises(TypeError, match="overflows float16"):
        E.serialize_actor(overflowing, config)
    with pytest.raises(ValueError, match="storage_dtype"):
        E.serialize_actor(params, config, storage_dtype="int8")


def test_scale_fp16_estimate_is_below_50_mib_and_native_status_fails_closed():
    scale = Run4Config(run_name="run4-scale", model=scale_model_config())
    result = E.size_qualification(scale)
    assert result["parameter_count"] > 15_000_000
    assert result["estimated_file_nbytes"] < 50 << 20
    assert result["fp32_master_nbytes"] > 50 << 20
    assert result["size_eligible"] is True
    assert result["native_runtime"] == E.NATIVE_RUNTIME_STATUS
    assert result["native_runtime"]["eligible"] is False
    assert result["native_runtime"]["blocker_code"]


def test_python_single_view_qualification_reports_latency_without_deployment_claim(
    params, config
):
    model = config.model
    inputs = history.Run4ActorInputs(
        planes=jnp.zeros(
            (history.num_input_planes(model), model.board_size, model.board_size),
            dtype=jnp.float32,
        ),
        scalars=jnp.zeros((network.legacy_network.NUM_INPUT_SCALARS,), dtype=jnp.float32),
        temporal=jnp.zeros((2, model.temporal_window), dtype=jnp.float32),
        temporal_valid=jnp.ones((model.temporal_window,), dtype=jnp.bool_),
        move_mask8=jnp.ones((8, model.board_size, model.board_size), dtype=jnp.bool_),
        build_mask=jnp.ones((model.board_size, model.board_size), dtype=jnp.bool_),
        active=jnp.ones((model.board_size, model.board_size), dtype=jnp.bool_),
    )
    result = E.qualify_python_runtime(
        params,
        config,
        inputs,
        warmup_runs=1,
        measured_runs=2,
        max_latency_ms=60_000.0,
    )
    assert result["python_runtime"]["qualified"] is True
    assert result["python_runtime"]["latency_eligible"] is True
    assert result["actual_file_nbytes"] == result["estimated_file_nbytes"]
    assert result["dequantized_parity"]["parameter_count"] > 0
    assert result["native_runtime"]["eligible"] is False
    assert result["deployable"] is False
