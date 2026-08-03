"""Versioned plain-text Stage 1 wire/memory replay goldens.

The format is deliberately line-oriented and integer-only so the eventual C++
test can parse it with the standard library. See docs/stage1.md for the frozen
grammar and replay rules.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import jax.numpy as jnp
import numpy as np

from training import memory as M
from training import wire as W
from training.memory import MEMORY_ABI_VERSION, NEVER_SEEN, MemoryState
from training.wire import WIRE_ABI_VERSION, WireFrame

GOLDEN_FORMAT_VERSION = 1
GOLDEN_MAGIC = "STAGE1_GOLDEN"
OPERATIONS = frozenset({"INIT", "UPDATE", "RESET", "RESUME"})

_INT32_MAX = int(np.iinfo(np.int32).max)
_TYPE_CODES = frozenset(
    {
        W.TYPE_FOG,
        W.TYPE_PLAIN,
        W.TYPE_MOUNTAIN,
        W.TYPE_CASTLE,
        W.TYPE_GENERAL,
        W.TYPE_STRUCTURE_IN_FOG,
    }
)
_OWNER_CODES = frozenset({W.OWNER_NEUTRAL, W.OWNER_ME, W.OWNER_OPP})
_ALLOWED_GRID_VALUES = {
    "TYPE": _TYPE_CODES,
    "OWNER": _OWNER_CODES,
    "LAST_OWNER": _OWNER_CODES,
}
_GRID_BOUNDS = {
    "ARMY": (0, _INT32_MAX),
    "LAST_ARMY": (0, _INT32_MAX),
    "TURNS_SINCE_SEEN": (0, NEVER_SEEN),
}

_FRAME_GRID_FIELDS = (
    ("TYPE", "type_grid", False),
    ("OWNER", "owner_grid", False),
    ("ARMY", "army_grid", False),
)
_MEMORY_GRID_FIELDS = (
    ("INITIAL_MOUNTAINS", "initial_mountains", True),
    ("KNOWN_CASTLES", "known_castles", True),
    ("ENEMY_GENERAL", "enemy_general", True),
    ("LAST_OWNER", "last_owner", False),
    ("LAST_ARMY", "last_army", False),
    ("TURNS_SINCE_SEEN", "turns_since_seen", False),
    ("EVER_SEEN", "ever_seen", True),
)


@dataclass(frozen=True)
class GoldenStep:
    """One frame operation and the complete expected post-operation memory."""

    operation: str
    step_id: str
    frame: WireFrame
    expected: MemoryState


@dataclass(frozen=True)
class GoldenScenario:
    """A reset-bounded replay sequence with fixed board dimensions."""

    scenario_id: str
    steps: tuple[GoldenStep, ...]


def _identifier(value: str, *, what: str) -> str:
    if not value or any(not (char.isalnum() or char in "_-") for char in value):
        raise ValueError(f"{what} must contain only ASCII letters, digits, '_' or '-'")
    if not value.isascii():
        raise ValueError(f"{what} must be ASCII")
    return value


def _shape_of_scenario(scenario: GoldenScenario) -> tuple[int, int]:
    if not scenario.steps:
        raise ValueError(f"scenario {scenario.scenario_id!r} has no steps")
    shape = tuple(int(x) for x in scenario.steps[0].frame.type_grid.shape)
    if len(shape) != 2:
        raise ValueError(f"scenario {scenario.scenario_id!r} is not an unbatched 2-D board")
    return shape


def _require_dtype(value, expected, *, label: str) -> np.ndarray:
    array = np.asarray(value)
    expected_dtype = np.dtype(expected)
    if array.dtype != expected_dtype:
        raise ValueError(
            f"{label} must have ABI dtype {expected_dtype}, got {array.dtype}"
        )
    return array


def _validate_integer_values(array: np.ndarray, *, label: str) -> None:
    allowed = _ALLOWED_GRID_VALUES.get(label)
    if allowed is not None:
        invalid = array[~np.isin(array, tuple(sorted(allowed)))]
        if invalid.size:
            raise ValueError(
                f"{label} contains out-of-range code {int(invalid.flat[0])}; "
                f"expected one of {sorted(allowed)}"
            )

    bounds = _GRID_BOUNDS.get(label)
    if bounds is not None:
        minimum, maximum = bounds
        invalid = array[(array < minimum) | (array > maximum)]
        if invalid.size:
            raise ValueError(
                f"{label} contains out-of-range value {int(invalid.flat[0])}; "
                f"expected {minimum}..{maximum}"
            )


def _validate_grid(value, shape: tuple[int, int], *, boolean: bool, label: str):
    dtype = np.bool_ if boolean else np.int32
    array = _require_dtype(value, dtype, label=label)
    if array.shape != shape:
        raise ValueError(f"{label} has shape {array.shape}, expected {shape}")
    if boolean and not np.isin(array, (0, 1)).all():
        raise ValueError(f"{label} must contain only Boolean values")
    if not boolean:
        _validate_integer_values(array, label=label)
    return array


def _grid_rows(value, shape: tuple[int, int], *, boolean: bool, label: str) -> list[str]:
    array = _validate_grid(value, shape, boolean=boolean, label=label)
    return [" ".join(str(int(cell)) for cell in row) for row in array]


def _scalar(value, *, label: str) -> int:
    array = _require_dtype(value, np.int32, label=label)
    if array.shape != ():
        raise ValueError(f"{label} must be an unbatched scalar, got {array.shape}")
    result = int(array)
    if result < 0:
        raise ValueError(f"{label} must be nonnegative, got {result}")
    return result


def serialize_golden(scenarios: Sequence[GoldenScenario]) -> str:
    """Return the canonical ASCII representation of Stage 1 scenarios."""
    lines = [
        f"{GOLDEN_MAGIC} {GOLDEN_FORMAT_VERSION}",
        f"WIRE_ABI_VERSION {WIRE_ABI_VERSION}",
        f"MEMORY_ABI_VERSION {MEMORY_ABI_VERSION}",
        f"NEVER_SEEN {NEVER_SEEN}",
        f"SCENARIO_COUNT {len(scenarios)}",
    ]

    for scenario in scenarios:
        scenario_id = _identifier(scenario.scenario_id, what="scenario id")
        height, width = _shape_of_scenario(scenario)
        lines.append(f"SCENARIO {scenario_id} {height} {width} {len(scenario.steps)}")

        for index, step in enumerate(scenario.steps):
            operation = step.operation.upper()
            if operation not in OPERATIONS:
                raise ValueError(f"unknown golden operation {step.operation!r}")
            step_id = _identifier(step.step_id, what="step id")
            lines.append(f"STEP {index} {operation} {step_id}")

            scalar_values = (
                _scalar(step.frame.turn, label="TURN"),
                _scalar(step.frame.my_land, label="MY_LAND"),
                _scalar(step.frame.my_army, label="MY_ARMY"),
                _scalar(step.frame.opp_land, label="OPP_LAND"),
                _scalar(step.frame.opp_army, label="OPP_ARMY"),
            )
            lines.append("FRAME " + " ".join(str(value) for value in scalar_values))

            for label, field, boolean in _FRAME_GRID_FIELDS:
                lines.append(label)
                lines.extend(
                    _grid_rows(
                        getattr(step.frame, field),
                        (height, width),
                        boolean=boolean,
                        label=label,
                    )
                )

            lines.append("EXPECTED")
            for label, field, boolean in _MEMORY_GRID_FIELDS:
                lines.append(label)
                lines.extend(
                    _grid_rows(
                        getattr(step.expected, field),
                        (height, width),
                        boolean=boolean,
                        label=label,
                    )
                )
            lines.append("END_STEP")
        lines.append("END_SCENARIO")

    lines.append("END_STAGE1_GOLDEN")
    return "\n".join(lines) + "\n"


class _LineReader:
    def __init__(self, text: str):
        if not text.isascii():
            raise ValueError("golden fixture must be ASCII")
        self._lines = [line.strip() for line in text.splitlines() if line.strip()]
        self._index = 0

    def take(self) -> list[str]:
        if self._index >= len(self._lines):
            raise ValueError("unexpected end of golden fixture")
        line_number = self._index + 1
        parts = self._lines[self._index].split()
        self._index += 1
        if not parts:
            raise ValueError(f"empty golden line {line_number}")
        return parts

    def expect(self, keyword: str, count: int | None = None) -> list[str]:
        parts = self.take()
        if parts[0] != keyword:
            raise ValueError(f"expected {keyword}, got {parts[0]}")
        if count is not None and len(parts) != count:
            raise ValueError(f"{keyword} expects {count - 1} values, got {len(parts) - 1}")
        return parts[1:]

    def done(self) -> bool:
        return self._index == len(self._lines)


def _parse_int(value: str, *, label: str) -> int:
    try:
        return int(value)
    except ValueError as error:
        raise ValueError(f"{label} must be an integer, got {value!r}") from error


def _parse_ranged_int(
    value: str, *, label: str, minimum: int, maximum: int = _INT32_MAX
) -> int:
    result = _parse_int(value, label=label)
    if result < minimum or result > maximum:
        raise ValueError(
            f"{label} out of range: got {result}, expected {minimum}..{maximum}"
        )
    return result


def _validate_parsed_grid_value(value: int, *, label: str, boolean: bool) -> None:
    if boolean:
        if value not in (0, 1):
            raise ValueError(f"{label} must contain only 0 or 1")
        return

    allowed = _ALLOWED_GRID_VALUES.get(label)
    if allowed is not None and value not in allowed:
        raise ValueError(
            f"{label} contains out-of-range code {value}; "
            f"expected one of {sorted(allowed)}"
        )

    minimum, maximum = _GRID_BOUNDS.get(label, (-int(_INT32_MAX) - 1, _INT32_MAX))
    if value < minimum or value > maximum:
        raise ValueError(
            f"{label} contains out-of-range value {value}; "
            f"expected {minimum}..{maximum}"
        )


def _expect_version(reader: _LineReader, label: str, expected: int) -> None:
    value = _parse_int(reader.expect(label, 2)[0], label=label)
    if value != expected:
        raise ValueError(f"{label} mismatch: fixture={value}, runtime={expected}")


def _parse_grid(
    reader: _LineReader,
    label: str,
    shape: tuple[int, int],
    *,
    boolean: bool,
):
    reader.expect(label, 1)
    rows = []
    for _ in range(shape[0]):
        parts = reader.take()
        if len(parts) != shape[1]:
            raise ValueError(
                f"{label} row has {len(parts)} columns, expected {shape[1]}"
            )
        row = [_parse_int(value, label=label) for value in parts]
        for value in row:
            _validate_parsed_grid_value(value, label=label, boolean=boolean)
        rows.append(row)
    dtype = jnp.bool_ if boolean else jnp.int32
    return jnp.asarray(rows, dtype=dtype)


def parse_golden(text: str) -> tuple[GoldenScenario, ...]:
    """Parse and strictly validate a Stage 1 golden fixture."""
    reader = _LineReader(text)
    magic = reader.expect(GOLDEN_MAGIC, 2)
    format_version = _parse_int(magic[0], label=GOLDEN_MAGIC)
    if format_version != GOLDEN_FORMAT_VERSION:
        raise ValueError(
            f"golden format mismatch: fixture={format_version}, "
            f"runtime={GOLDEN_FORMAT_VERSION}"
        )
    _expect_version(reader, "WIRE_ABI_VERSION", WIRE_ABI_VERSION)
    _expect_version(reader, "MEMORY_ABI_VERSION", MEMORY_ABI_VERSION)
    _expect_version(reader, "NEVER_SEEN", NEVER_SEEN)

    scenario_count = _parse_ranged_int(
        reader.expect("SCENARIO_COUNT", 2)[0],
        label="SCENARIO_COUNT",
        minimum=0,
    )

    scenarios = []
    for _ in range(scenario_count):
        header = reader.expect("SCENARIO", 5)
        scenario_id = _identifier(header[0], what="scenario id")
        height = _parse_ranged_int(header[1], label="H", minimum=1)
        width = _parse_ranged_int(header[2], label="W", minimum=1)
        step_count = _parse_ranged_int(header[3], label="step_count", minimum=1)
        shape = (height, width)
        steps = []

        for expected_index in range(step_count):
            step_header = reader.expect("STEP", 4)
            index = _parse_int(step_header[0], label="step index")
            if index != expected_index:
                raise ValueError(
                    f"non-contiguous step index {index}, expected {expected_index}"
                )
            operation = step_header[1]
            if operation not in OPERATIONS:
                raise ValueError(f"unknown golden operation {operation!r}")
            step_id = _identifier(step_header[2], what="step id")

            scalars = reader.expect("FRAME", 6)
            scalar_values = [
                _parse_ranged_int(value, label=label, minimum=0)
                for label, value in zip(
                    ("TURN", "MY_LAND", "MY_ARMY", "OPP_LAND", "OPP_ARMY"),
                    scalars,
                    strict=True,
                )
            ]
            frame_grids = {
                field: _parse_grid(reader, label, shape, boolean=boolean)
                for label, field, boolean in _FRAME_GRID_FIELDS
            }
            frame = WireFrame(
                **frame_grids,
                turn=jnp.int32(scalar_values[0]),
                my_land=jnp.int32(scalar_values[1]),
                my_army=jnp.int32(scalar_values[2]),
                opp_land=jnp.int32(scalar_values[3]),
                opp_army=jnp.int32(scalar_values[4]),
            )

            reader.expect("EXPECTED", 1)
            memory_grids = {
                field: _parse_grid(reader, label, shape, boolean=boolean)
                for label, field, boolean in _MEMORY_GRID_FIELDS
            }
            reader.expect("END_STEP", 1)
            steps.append(
                GoldenStep(
                    operation=operation,
                    step_id=step_id,
                    frame=frame,
                    expected=MemoryState(**memory_grids),
                )
            )

        reader.expect("END_SCENARIO", 1)
        scenarios.append(GoldenScenario(scenario_id=scenario_id, steps=tuple(steps)))

    reader.expect("END_STAGE1_GOLDEN", 1)
    if not reader.done():
        raise ValueError("unexpected data after END_STAGE1_GOLDEN")
    return tuple(scenarios)


def _validate_step_abi(step: GoldenStep, shape: tuple[int, int]) -> None:
    for label, field, boolean in _FRAME_GRID_FIELDS:
        _validate_grid(
            getattr(step.frame, field), shape, boolean=boolean, label=label
        )
    for label, field in (
        ("TURN", "turn"),
        ("MY_LAND", "my_land"),
        ("MY_ARMY", "my_army"),
        ("OPP_LAND", "opp_land"),
        ("OPP_ARMY", "opp_army"),
    ):
        _scalar(getattr(step.frame, field), label=label)
    for label, field, boolean in _MEMORY_GRID_FIELDS:
        _validate_grid(
            getattr(step.expected, field), shape, boolean=boolean, label=label
        )


def _assert_exact_fields(actual, expected, *, context: str) -> None:
    if type(actual) is not type(expected):
        raise AssertionError(
            f"{context}: type mismatch {type(actual).__name__} != "
            f"{type(expected).__name__}"
        )
    for field in expected._fields:
        actual_array = np.asarray(getattr(actual, field))
        expected_array = np.asarray(getattr(expected, field))
        if actual_array.dtype != expected_array.dtype:
            raise AssertionError(
                f"{context}: {field} dtype mismatch "
                f"{actual_array.dtype} != {expected_array.dtype}"
            )
        if actual_array.shape != expected_array.shape:
            raise AssertionError(
                f"{context}: {field} shape mismatch "
                f"{actual_array.shape} != {expected_array.shape}"
            )
        if not np.array_equal(actual_array, expected_array):
            raise AssertionError(f"{context}: {field} value mismatch")


def replay_golden(scenarios: Sequence[GoldenScenario]) -> None:
    """Replay every transition and raise AssertionError on the first mismatch."""
    for scenario in scenarios:
        shape = _shape_of_scenario(scenario)
        memory = None
        snapshot = None
        for index, step in enumerate(scenario.steps):
            _validate_step_abi(step, shape)
            context = f"{scenario.scenario_id} step {index} ({step.step_id})"
            if step.operation in {"INIT", "RESET"}:
                snapshot = M.init_snapshot(step.frame)
                memory = snapshot.memory
            elif step.operation == "UPDATE":
                if memory is None:
                    raise AssertionError(
                        f"{scenario.scenario_id} step {index}: UPDATE before INIT"
                    )
                snapshot = M.update_snapshot(memory, step.frame)
                memory = snapshot.memory
            elif step.operation == "RESUME":
                if snapshot is None:
                    raise AssertionError(
                        f"{scenario.scenario_id} step {index}: RESUME before INIT"
                    )
                resumed_frame, memory = M.resume(snapshot)
                _assert_exact_fields(
                    resumed_frame,
                    step.frame,
                    context=f"{context} resumed frame",
                )
            else:
                raise AssertionError(
                    f"{scenario.scenario_id} step {index}: bad operation {step.operation}"
                )

            _assert_exact_fields(memory, step.expected, context=f"{context} memory")


def load_golden(path: str | Path) -> tuple[GoldenScenario, ...]:
    """Read, parse, and validate a fixture from disk."""
    return parse_golden(Path(path).read_text(encoding="ascii"))
