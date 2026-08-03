"""Versioned sparse-text Stage 3 actor parity fixture.

The fixture describes a complete parameter tree by declaring that every
float32 element starts at one default value, then applying named flat-index
overrides. Inputs and expected outputs use compact active-rectangle rules.
This keeps the artifact small, deterministic, and directly parseable by the
eventual C++ standard-library test while still exercising every residual
block, every FiLM projection, all pool-broadcast sites, both spatial heads,
and the type head.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import jax.numpy as jnp
import jax.random as jrandom
import numpy as np

from training.features import (
    ACTOR_BOARD_SIZE,
    CHANNEL_ABI_VERSION,
    SCALAR_ABI_VERSION,
    ActorInputs,
)
from training.memory import MEMORY_ABI_VERSION
from training.network import (
    INITIALIZATION_VERSION,
    WEIGHT_ABI_VERSION,
    ActorOutputs,
    init_actor,
    named_parameters,
)
from training.policy import ACTION_ABI_VERSION, NUM_MOVE_CHANNELS
from training.wire import WIRE_ABI_VERSION

GOLDEN_FORMAT_VERSION = 2
GOLDEN_MAGIC = "STAGE3_ACTOR_GOLDEN"


@dataclass(frozen=True)
class ActorGoldenSpec:
    active_rect: tuple[int, int, int, int]
    plane_active: tuple[int, float]
    scalar_values: tuple[tuple[int, float], ...]
    move_mask: tuple[tuple[int, int, int], ...]
    build_mask: tuple[tuple[int, int], ...]
    parameter_default: float
    parameter_sets: tuple[tuple[str, int, float], ...]
    expected_move: tuple[tuple[float, float], ...]
    expected_build: tuple[float, float]
    expected_type: tuple[float, float, float]


class ActorGoldenValues(NamedTuple):
    params: dict
    inputs: ActorInputs
    expected: ActorOutputs


def canonical_spec() -> ActorGoldenSpec:
    # Thirty-one legal entries make log1p(count) / log(32) exactly one. The
    # move-channel counts have weighted channel-index sum 31, so their logits
    # also have an exactly integral mean distinct from their maximum.
    move_mask = (
        tuple((0, 3, col) for col in range(1, 21))
        + ((0, 4, 1),)
        + tuple((1, 4, col) for col in range(2, 6))
        + tuple((channel, 4, channel + 4) for channel in range(2, 8))
    )
    build_mask = tuple((3, col) for col in range(1, 21)) + tuple(
        (4, col) for col in range(1, 12)
    )
    parameter_sets = [
        ("stem.w", 4, 1.0),
        # An otherwise isolated channel-1 off-center route is 20 on 342 of
        # 360 active cells and zero on the right edge: mean 19, maximum 20.
        ("stem.w", 284, 20.0),
        # Channel 2 is negative before the stem ReLU. Block 0 converts it to a
        # persistent positive sentinel only if that ReLU is omitted.
        ("stem.w", 562, -1.0),
        ("stem.b", 0, 1.0),
        ("scalar_mlp.hidden.w", 0, 1.0),
        ("scalar_mlp.hidden.b", 0, 1.0),
        ("scalar_mlp.hidden.b", 1, -1.0),
        ("scalar_mlp.out.w", 0, 0.25),
        ("scalar_mlp.out.w", 1, -1.0),
        ("scalar_mlp.out.b", 0, 0.5),
        ("scalar_mlp.out.b", 1, -1.0),
    ]
    for block_index in range(6):
        bias_step = float(block_index + 1)
        parameter_sets.extend(
            [
                (f"blocks.{block_index}.conv1.w", 4, 1.0),
                (f"blocks.{block_index}.conv1.b", 0, bias_step),
                # Channel 3 is negative at every FiLM ReLU; a missing ReLU is
                # converted to a persistent positive residual signal.
                (f"blocks.{block_index}.conv1.b", 3, -1.0),
                (f"blocks.{block_index}.conv2.w", 4, 1.0),
                (f"blocks.{block_index}.conv2.w", 1327, -1.0),
                (f"blocks.{block_index}.conv2.b", 0, 2.0 * bias_step),
                # A fresh negative channel-4 preactivation exercises each
                # residual ReLU. The following block converts an omission.
                (f"blocks.{block_index}.conv2.b", 4, -1.0),
                (f"blocks.{block_index}.film.w", 0, 0.5),
                (f"blocks.{block_index}.film.b", 0, 0.5),
                (f"blocks.{block_index}.film.w", 1536, 2.0),
                (f"blocks.{block_index}.film.b", 48, bias_step),
            ]
        )
        if block_index == 0:
            parameter_sets.extend(
                [
                    ("blocks.0.conv1.w", 886, -1.0),
                    ("blocks.0.conv2.w", 886, 2.0),
                ]
            )
        else:
            parameter_sets.extend(
                [
                    (f"blocks.{block_index}.conv1.w", 2200, -1.0),
                    (f"blocks.{block_index}.conv2.w", 2209, 1.0),
                ]
            )
        if block_index in (2, 4):
            # Convert the previous post-ReLU negative pool broadcast into a
            # persistent channel-7 count before the next residual activation.
            parameter_sets.extend(
                [
                    (f"blocks.{block_index}.conv1.w", 3082, -1.0),
                    (f"blocks.{block_index}.conv2.w", 3091, 1.0),
                ]
            )
        if block_index in (1, 3, 5):
            pool_number = float((block_index + 1) // 2)
            parameter_sets.extend(
                [
                    (f"blocks.{block_index}.pool.w", 0, 1.0),
                    (f"blocks.{block_index}.pool.b", 0, pool_number),
                    # Correct order leaves channel 6 negative after the ReLU;
                    # injecting this inside the ReLU clips it instead.
                    (f"blocks.{block_index}.pool.b", 6, -1.0),
                ]
            )
    for channel in range(NUM_MOVE_CHANNELS):
        parameter_sets.extend(
            [
                ("move_head.w", channel * 48, float(channel + 1)),
                ("move_head.b", channel, float(channel + 10)),
            ]
        )
    parameter_sets.extend(
        [
            ("build_head.w", 0, 4.0),
            ("build_head.b", 0, 101.0),
            # Distinct powers of two make every selected type-input position
            # order-sensitive while keeping every product and sum below 2^24.
            ("type_mlp.hidden.w", 1, 512.0),
            ("type_mlp.hidden.w", 2, 4096.0),
            ("type_mlp.hidden.w", 3, 16384.0),
            ("type_mlp.hidden.w", 4, 32768.0),
            ("type_mlp.hidden.w", 5, 65536.0),
            ("type_mlp.hidden.w", 6, 131072.0),
            ("type_mlp.hidden.w", 7, 262144.0),
            ("type_mlp.hidden.w", 49, 1024.0),
            ("type_mlp.hidden.w", 50, 8192.0),
            ("type_mlp.hidden.w", 96, 256.0),
            ("type_mlp.hidden.w", 97, 2048.0),
            ("type_mlp.hidden.w", 128, 1.0),
            ("type_mlp.hidden.w", 129, 2.0),
            ("type_mlp.hidden.w", 130, 16.0),
            ("type_mlp.hidden.w", 131, 32.0),
            ("type_mlp.hidden.w", 132, 4.0),
            ("type_mlp.hidden.w", 133, 8.0),
            ("type_mlp.hidden.w", 134, 64.0),
            ("type_mlp.hidden.w", 135, 128.0),
            ("type_mlp.hidden.b", 0, 5.0),
            ("type_mlp.hidden.b", 1, -1.0),
            ("type_mlp.out.w", 0, 1.0),
            ("type_mlp.out.w", 1, 1.0),
            ("type_mlp.out.b", 0, 11.0),
            ("type_mlp.out.w", 64, 2.0),
            ("type_mlp.out.b", 1, 13.0),
            ("type_mlp.out.w", 128, 3.0),
            ("type_mlp.out.b", 2, 17.0),
        ]
    )
    return ActorGoldenSpec(
        active_rect=(3, 21, 1, 21),
        plane_active=(0, 1.0),
        scalar_values=((0, 1.0),),
        move_mask=move_mask,
        build_mask=build_mask,
        parameter_default=0.0,
        parameter_sets=tuple(parameter_sets),
        expected_move=(
            (36275.0, 35546.0),
            (72541.0, 71083.0),
            (108807.0, 106620.0),
            (145073.0, 142157.0),
            (181339.0, 177694.0),
            (217605.0, 213231.0),
            (253871.0, 248768.0),
            (290137.0, 284305.0),
        ),
        expected_build=(145161.0, 142245.0),
        expected_type=(2601087.0, 5202165.0, 7803245.0),
    )


def _format_float(value: float) -> str:
    value32 = np.float32(value)
    if not np.isfinite(value32):
        raise ValueError("golden values must be finite float32")
    if value32 == np.floor(value32):
        return str(int(value32))
    return format(float(value32), ".9g")


def serialize_golden(spec: ActorGoldenSpec) -> str:
    lines = [
        f"{GOLDEN_MAGIC} {GOLDEN_FORMAT_VERSION}",
        f"WIRE_ABI_VERSION {WIRE_ABI_VERSION}",
        f"MEMORY_ABI_VERSION {MEMORY_ABI_VERSION}",
        f"CHANNEL_ABI_VERSION {CHANNEL_ABI_VERSION}",
        f"SCALAR_ABI_VERSION {SCALAR_ABI_VERSION}",
        f"ACTION_ABI_VERSION {ACTION_ABI_VERSION}",
        f"WEIGHT_ABI_VERSION {WEIGHT_ABI_VERSION}",
        f"INITIALIZATION_VERSION {INITIALIZATION_VERSION}",
        f"BOARD_SIZE {ACTOR_BOARD_SIZE}",
        "ACTIVE_RECT " + " ".join(str(value) for value in spec.active_rect),
        f"PLANE_ACTIVE {spec.plane_active[0]} "
        f"{_format_float(spec.plane_active[1])}",
        f"SCALAR_SET_COUNT {len(spec.scalar_values)}",
    ]
    lines.extend(
        f"SCALAR_SET {index} {_format_float(value)}"
        for index, value in spec.scalar_values
    )
    lines.append(f"MOVE_MASK_COUNT {len(spec.move_mask)}")
    lines.extend(
        f"MOVE_MASK {channel} {row} {col}"
        for channel, row, col in spec.move_mask
    )
    lines.append(f"BUILD_MASK_COUNT {len(spec.build_mask)}")
    lines.extend(
        f"BUILD_MASK {row} {col}" for row, col in spec.build_mask
    )
    lines.extend(
        [
            f"PARAMETER_DEFAULT {_format_float(spec.parameter_default)}",
            f"PARAMETER_SET_COUNT {len(spec.parameter_sets)}",
        ]
    )
    lines.extend(
        f"PARAMETER_SET {name} {flat_index} {_format_float(value)}"
        for name, flat_index, value in spec.parameter_sets
    )
    lines.append(f"EXPECTED_MOVE_COUNT {len(spec.expected_move)}")
    lines.extend(
        f"EXPECTED_MOVE {channel} {_format_float(active_value)} "
        f"{_format_float(inactive_value)}"
        for channel, (active_value, inactive_value) in enumerate(
            spec.expected_move
        )
    )
    lines.extend(
        [
            "EXPECTED_BUILD "
            + " ".join(_format_float(value) for value in spec.expected_build),
            "EXPECTED_TYPE "
            + " ".join(_format_float(value) for value in spec.expected_type),
            "END_STAGE3_ACTOR_GOLDEN",
        ]
    )
    return "\n".join(lines) + "\n"


class _Reader:
    def __init__(self, text: str):
        if not text.isascii():
            raise ValueError("Stage 3 golden must be ASCII")
        self.lines = [line.split() for line in text.splitlines() if line.strip()]
        self.index = 0

    def expect(self, keyword: str, values: int) -> list[str]:
        if self.index >= len(self.lines):
            raise ValueError(f"expected {keyword}, reached end of fixture")
        parts = self.lines[self.index]
        self.index += 1
        if parts[0] != keyword:
            raise ValueError(f"expected {keyword}, got {parts[0]}")
        if len(parts) != values + 1:
            raise ValueError(
                f"{keyword} expects {values} values, got {len(parts) - 1}"
            )
        return parts[1:]

    def done(self) -> bool:
        return self.index == len(self.lines)


def _integer(raw: str, label: str) -> int:
    try:
        return int(raw)
    except ValueError as error:
        raise ValueError(f"{label} must be an integer, got {raw!r}") from error


def _floating(raw: str, label: str) -> float:
    try:
        value = np.float32(raw)
    except ValueError as error:
        raise ValueError(f"{label} must be float32, got {raw!r}") from error
    if not np.isfinite(value):
        raise ValueError(f"{label} must be finite")
    return float(value)


def _expect_version(reader: _Reader, label: str, expected: int) -> None:
    actual = _integer(reader.expect(label, 1)[0], label)
    if actual != expected:
        raise ValueError(f"{label} mismatch: fixture={actual}, runtime={expected}")


def _count(reader: _Reader, label: str) -> int:
    value = _integer(reader.expect(label, 1)[0], label)
    if value < 0:
        raise ValueError(f"{label} must be nonnegative")
    return value


def parse_golden(text: str) -> ActorGoldenSpec:
    reader = _Reader(text)
    _expect_version(reader, GOLDEN_MAGIC, GOLDEN_FORMAT_VERSION)
    for label, expected in (
        ("WIRE_ABI_VERSION", WIRE_ABI_VERSION),
        ("MEMORY_ABI_VERSION", MEMORY_ABI_VERSION),
        ("CHANNEL_ABI_VERSION", CHANNEL_ABI_VERSION),
        ("SCALAR_ABI_VERSION", SCALAR_ABI_VERSION),
        ("ACTION_ABI_VERSION", ACTION_ABI_VERSION),
        ("WEIGHT_ABI_VERSION", WEIGHT_ABI_VERSION),
        ("INITIALIZATION_VERSION", INITIALIZATION_VERSION),
        ("BOARD_SIZE", ACTOR_BOARD_SIZE),
    ):
        _expect_version(reader, label, expected)

    active_rect = tuple(
        _integer(raw, "ACTIVE_RECT")
        for raw in reader.expect("ACTIVE_RECT", 4)
    )
    row0, row1, col0, col1 = active_rect
    if not (
        0 <= row0 < row1 <= ACTOR_BOARD_SIZE
        and 0 <= col0 < col1 <= ACTOR_BOARD_SIZE
    ):
        raise ValueError(f"invalid ACTIVE_RECT {active_rect}")

    plane = reader.expect("PLANE_ACTIVE", 2)
    plane_active = (
        _integer(plane[0], "PLANE_ACTIVE channel"),
        _floating(plane[1], "PLANE_ACTIVE value"),
    )
    scalar_values = []
    for _ in range(_count(reader, "SCALAR_SET_COUNT")):
        raw = reader.expect("SCALAR_SET", 2)
        scalar_values.append(
            (
                _integer(raw[0], "SCALAR_SET index"),
                _floating(raw[1], "SCALAR_SET value"),
            )
        )
    move_mask = []
    for _ in range(_count(reader, "MOVE_MASK_COUNT")):
        move_mask.append(
            tuple(
                _integer(raw, "MOVE_MASK")
                for raw in reader.expect("MOVE_MASK", 3)
            )
        )
    build_mask = []
    for _ in range(_count(reader, "BUILD_MASK_COUNT")):
        build_mask.append(
            tuple(
                _integer(raw, "BUILD_MASK")
                for raw in reader.expect("BUILD_MASK", 2)
            )
        )
    parameter_default = _floating(
        reader.expect("PARAMETER_DEFAULT", 1)[0], "PARAMETER_DEFAULT"
    )
    parameter_sets = []
    for _ in range(_count(reader, "PARAMETER_SET_COUNT")):
        raw = reader.expect("PARAMETER_SET", 3)
        parameter_sets.append(
            (
                raw[0],
                _integer(raw[1], "PARAMETER_SET flat index"),
                _floating(raw[2], "PARAMETER_SET value"),
            )
        )
    expected_move_count = _count(reader, "EXPECTED_MOVE_COUNT")
    if expected_move_count != NUM_MOVE_CHANNELS:
        raise ValueError(
            f"EXPECTED_MOVE_COUNT must be {NUM_MOVE_CHANNELS}, "
            f"got {expected_move_count}"
        )
    expected_move = []
    for expected_channel in range(expected_move_count):
        raw = reader.expect("EXPECTED_MOVE", 3)
        channel = _integer(raw[0], "EXPECTED_MOVE channel")
        if channel != expected_channel:
            raise ValueError(
                "EXPECTED_MOVE channels must be ordered 0..7, "
                f"got {channel} at position {expected_channel}"
            )
        expected_move.append(
            (
                _floating(raw[1], "EXPECTED_MOVE active"),
                _floating(raw[2], "EXPECTED_MOVE inactive"),
            )
        )
    expected_build = tuple(
        _floating(raw, "EXPECTED_BUILD")
        for raw in reader.expect("EXPECTED_BUILD", 2)
    )
    expected_type = tuple(
        _floating(raw, "EXPECTED_TYPE")
        for raw in reader.expect("EXPECTED_TYPE", 3)
    )
    reader.expect("END_STAGE3_ACTOR_GOLDEN", 0)
    if not reader.done():
        raise ValueError("unexpected trailing Stage 3 golden data")

    spec = ActorGoldenSpec(
        active_rect=active_rect,
        plane_active=plane_active,
        scalar_values=tuple(scalar_values),
        move_mask=tuple(move_mask),
        build_mask=tuple(build_mask),
        parameter_default=parameter_default,
        parameter_sets=tuple(parameter_sets),
        expected_move=tuple(expected_move),
        expected_build=expected_build,
        expected_type=expected_type,
    )
    _validate_spec(spec)
    return spec


def _validate_spec(spec: ActorGoldenSpec) -> None:
    template = init_actor(jrandom.PRNGKey(0))
    named = dict(named_parameters(template))
    if len(spec.expected_move) != NUM_MOVE_CHANNELS:
        raise ValueError(
            f"expected_move must contain {NUM_MOVE_CHANNELS} channels, "
            f"got {len(spec.expected_move)}"
        )
    row0, row1, col0, col1 = spec.active_rect
    if not (
        0 <= row0 < row1 <= ACTOR_BOARD_SIZE
        and 0 <= col0 < col1 <= ACTOR_BOARD_SIZE
    ):
        raise ValueError(f"invalid ACTIVE_RECT {spec.active_rect}")
    if spec.plane_active[0] not in range(template["stem"]["w"].shape[1]):
        raise ValueError("PLANE_ACTIVE channel out of range")

    seen_scalars = set()
    for index, _ in spec.scalar_values:
        if index not in range(template["scalar_mlp"]["hidden"]["w"].shape[1]):
            raise ValueError(f"SCALAR_SET index out of range: {index}")
        if index in seen_scalars:
            raise ValueError(f"duplicate SCALAR_SET index {index}")
        seen_scalars.add(index)

    seen_moves = set()
    for entry in spec.move_mask:
        channel, row, col = entry
        if not (
            0 <= channel < NUM_MOVE_CHANNELS
            and 0 <= row < ACTOR_BOARD_SIZE
            and 0 <= col < ACTOR_BOARD_SIZE
        ):
            raise ValueError(f"MOVE_MASK out of range: {entry}")
        if not (row0 <= row < row1 and col0 <= col < col1):
            raise ValueError(f"MOVE_MASK outside ACTIVE_RECT: {entry}")
        if entry in seen_moves:
            raise ValueError(f"duplicate MOVE_MASK {entry}")
        seen_moves.add(entry)

    seen_builds = set()
    for entry in spec.build_mask:
        row, col = entry
        if not (
            0 <= row < ACTOR_BOARD_SIZE
            and 0 <= col < ACTOR_BOARD_SIZE
        ):
            raise ValueError(f"BUILD_MASK out of range: {entry}")
        if not (row0 <= row < row1 and col0 <= col < col1):
            raise ValueError(f"BUILD_MASK outside ACTIVE_RECT: {entry}")
        if entry in seen_builds:
            raise ValueError(f"duplicate BUILD_MASK {entry}")
        seen_builds.add(entry)

    seen_parameters = set()
    for name, flat_index, _ in spec.parameter_sets:
        if name not in named:
            raise ValueError(f"unknown parameter tensor {name!r}")
        if flat_index < 0 or flat_index >= named[name].size:
            raise ValueError(
                f"flat index {flat_index} out of range for {name} "
                f"with {named[name].size} elements"
            )
        key = (name, flat_index)
        if key in seen_parameters:
            raise ValueError(f"duplicate PARAMETER_SET {name} {flat_index}")
        seen_parameters.add(key)


def materialize_golden(spec: ActorGoldenSpec) -> ActorGoldenValues:
    _validate_spec(spec)
    overrides: dict[str, list[tuple[int, float]]] = {}
    for name, flat_index, value in spec.parameter_sets:
        overrides.setdefault(name, []).append((flat_index, value))

    template = init_actor(jrandom.PRNGKey(0))

    def materialize(value, path=()):
        if isinstance(value, dict):
            return {
                key: materialize(value[key], (*path, key))
                for key in value
            }
        if isinstance(value, list):
            return [
                materialize(child, (*path, str(index)))
                for index, child in enumerate(value)
            ]
        name = ".".join(path)
        flat = jnp.full(
            (value.size,), spec.parameter_default, dtype=jnp.float32
        )
        for flat_index, override in overrides.get(name, ()):
            flat = flat.at[flat_index].set(jnp.float32(override))
        return flat.reshape(value.shape)

    params = materialize(template)
    row0, row1, col0, col1 = spec.active_rect
    active = (
        jnp.zeros((ACTOR_BOARD_SIZE, ACTOR_BOARD_SIZE), dtype=bool)
        .at[row0:row1, col0:col1]
        .set(True)
    )
    plane_channel, plane_value = spec.plane_active
    planes = jnp.zeros(
        (template["stem"]["w"].shape[1], ACTOR_BOARD_SIZE, ACTOR_BOARD_SIZE),
        dtype=jnp.float32,
    ).at[plane_channel].set(
        jnp.where(active, jnp.float32(plane_value), jnp.float32(0.0))
    )
    scalars = jnp.zeros(
        (template["scalar_mlp"]["hidden"]["w"].shape[1],), dtype=jnp.float32
    )
    for index, value in spec.scalar_values:
        scalars = scalars.at[index].set(jnp.float32(value))
    move_mask = jnp.zeros(
        (NUM_MOVE_CHANNELS, ACTOR_BOARD_SIZE, ACTOR_BOARD_SIZE), dtype=bool
    )
    for channel, row, col in spec.move_mask:
        move_mask = move_mask.at[channel, row, col].set(True)
    build_mask = jnp.zeros(
        (ACTOR_BOARD_SIZE, ACTOR_BOARD_SIZE), dtype=bool
    )
    for row, col in spec.build_mask:
        build_mask = build_mask.at[row, col].set(True)
    inputs = ActorInputs(planes, scalars, move_mask, build_mask, active)

    expected = ActorOutputs(
        move_logits=jnp.stack(
            [
                jnp.where(
                    active,
                    jnp.float32(active_value),
                    jnp.float32(inactive_value),
                )
                for active_value, inactive_value in spec.expected_move
            ]
        ),
        build_logits=jnp.where(
            active,
            jnp.float32(spec.expected_build[0]),
            jnp.float32(spec.expected_build[1]),
        ),
        type_logits=jnp.asarray(spec.expected_type, dtype=jnp.float32),
    )
    return ActorGoldenValues(params, inputs, expected)
