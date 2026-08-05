"""Acceptance tests for the versioned Stage 1 C++ replay fixture."""
from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from scripts import stage1_golden
from training import memory as M
from training import wire as W
from training.golden import parse_golden, replay_golden, serialize_golden

FIXTURE = Path(__file__).parent / "goldens" / "stage1_memory_v1.txt"


def _trees_equal(left, right):
    return all(
        np.asarray(a).dtype == np.asarray(b).dtype
        and bool(jnp.array_equal(a, b))
        for a, b in zip(jax.tree.leaves(left), jax.tree.leaves(right))
    )


def _replace_first_grid_cell(raw, label, value):
    lines = raw.splitlines()
    keyword_index = lines.index(label)
    row = lines[keyword_index + 1].split()
    row[0] = str(value)
    lines[keyword_index + 1] = " ".join(row)
    return "\n".join(lines) + "\n"


def test_committed_golden_is_canonical_and_replays():
    raw = FIXTURE.read_text(encoding="ascii")
    scenarios = parse_golden(raw)

    assert W.WIRE_ABI_VERSION == 1
    assert M.MEMORY_ABI_VERSION == 1
    assert serialize_golden(scenarios) == raw
    assert raw.encode("ascii") == stage1_golden.canonical_bytes()
    replay_golden(scenarios)


def test_golden_scenarios_pin_required_memory_semantics():
    scenarios = {
        scenario.scenario_id: scenario
        for scenario in parse_golden(FIXTURE.read_text(encoding="ascii"))
    }

    mountains = scenarios["frame0_mountains_hidden_general"].steps[0].expected
    assert bool(mountains.initial_mountains[0, 1])  # visible mountain
    assert bool(mountains.initial_mountains[0, 3])  # fogged silhouette
    assert bool(mountains.initial_mountains[2, 2])  # disconnected silhouette
    assert not bool(mountains.initial_mountains[3, 4])  # hidden general is FOG
    assert not bool(mountains.enemy_general.any())

    castle = scenarios["castle_lifecycle_and_stale_army"].steps
    target = (1, 2)
    assert int(castle[0].expected.last_owner[target]) == W.OWNER_OPP
    assert int(castle[0].expected.last_army[target]) == 8
    assert bool(castle[1].expected.known_castles[target])
    assert int(castle[1].expected.last_owner[target]) == W.OWNER_OPP
    assert int(castle[1].expected.last_army[target]) == 8
    assert int(castle[1].expected.turns_since_seen[target]) == 1
    assert int(castle[2].expected.turns_since_seen[target]) == 2
    assert int(castle[3].expected.last_owner[target]) == W.OWNER_OPP
    assert int(castle[3].expected.last_army[target]) == 5
    assert int(castle[4].expected.last_owner[target]) == W.OWNER_ME
    assert int(castle[4].expected.last_army[target]) == 11

    general = scenarios["enemy_general_refog"].steps
    location = (1, 2)
    for step in general:
        assert bool(step.expected.enemy_general[location])
        assert int(step.expected.last_owner[location]) == W.OWNER_OPP
        assert int(step.expected.last_army[location]) == 9
    assert int(general[1].expected.turns_since_seen[location]) == 1
    assert int(general[2].expected.turns_since_seen[location]) == 2

    continuation = scenarios["continuation_and_reset"].steps
    assert continuation[2].operation == "RESUME"
    assert _trees_equal(continuation[2].expected, continuation[1].expected)
    assert int(continuation[1].expected.turns_since_seen[1, 2]) == 1
    assert int(continuation[3].expected.turns_since_seen[1, 2]) == 2
    reset_memory = continuation[4].expected
    assert not bool(reset_memory.known_castles.any())
    assert not bool(reset_memory.enemy_general.any())
    assert bool(reset_memory.initial_mountains[0, 1])
    assert bool(reset_memory.initial_mountains[2, 4])
    assert not bool(reset_memory.initial_mountains[2, 0])

    competition = scenarios["competition_engine_18x21"].steps
    assert len(competition) == 43
    assert [int(step.frame.turn) for step in competition] == list(range(43))
    assert all(step.frame.type_grid.shape == (18, 21) for step in competition)
    assert competition[0].operation == "INIT"
    assert all(step.operation == "UPDATE" for step in competition[1:])
    assert int(competition[0].frame.my_land) == 1
    assert int(competition[0].frame.opp_land) == 1
    assert int(competition[0].frame.my_army) == 1
    assert int(competition[0].frame.opp_army) == 1
    assert int(competition[27].frame.my_land) == 10
    assert int(competition[28].frame.my_land) == 9
    assert bool(competition[0].expected.initial_mountains.any())
    # Pin the documented scope: realistic contact discovery is a Stage 11 gate.
    assert not bool(competition[-1].expected.known_castles.any())
    assert not bool(competition[-1].expected.enemy_general.any())
    never_seen = ~competition[-1].expected.ever_seen
    assert bool(never_seen.any())
    assert bool(
        jnp.all(
            competition[-1].expected.turns_since_seen[never_seen] == M.NEVER_SEEN
        )
    )

    finite_aged_masks = []
    for step in competition:
        ages = np.asarray(step.expected.turns_since_seen)
        finite_aged_masks.append((ages > 0) & (ages < M.NEVER_SEEN))
    assert not any(mask.any() for mask in finite_aged_masks[:28])

    refogged = finite_aged_masks[28]
    assert int(refogged.sum()) == 3
    assert bool(jnp.all(competition[27].expected.turns_since_seen[refogged] == 0))
    for expected_age, step in enumerate(competition[28:], start=1):
        assert bool(
            jnp.all(step.expected.turns_since_seen[refogged] == expected_age)
        )

    contact = scenarios["competition_contact_18x21"].steps
    assert contact[0].operation == "INIT"
    assert all(step.operation == "UPDATE" for step in contact[1:])
    assert all(step.frame.type_grid.shape == (18, 21) for step in contact)
    assert [int(step.frame.turn) for step in contact] == list(
        range(len(contact))
    )
    assert not bool(contact[0].expected.known_castles.any())
    assert not bool(contact[0].expected.enemy_general.any())
    assert bool(contact[-1].expected.known_castles.any())
    assert bool(contact[-1].expected.enemy_general.any())
    assert bool(
        jnp.any(
            (contact[-1].frame.type_grid == W.TYPE_GENERAL)
            & (contact[-1].frame.owner_grid == W.OWNER_OPP)
        )
    )


@pytest.mark.parametrize(
    ("line", "replacement", "message"),
    [
        ("WIRE_ABI_VERSION 1", "WIRE_ABI_VERSION 99", "WIRE_ABI_VERSION mismatch"),
        ("MEMORY_ABI_VERSION 1", "MEMORY_ABI_VERSION 99", "MEMORY_ABI_VERSION mismatch"),
        ("NEVER_SEEN 10000", "NEVER_SEEN 9999", "NEVER_SEEN mismatch"),
    ],
)
def test_parser_rejects_incompatible_contract(line, replacement, message):
    raw = FIXTURE.read_text(encoding="ascii").replace(line, replacement, 1)
    with pytest.raises(ValueError, match=message):
        parse_golden(raw)


@pytest.mark.parametrize(
    ("label", "value", "message"),
    [
        ("TYPE", 42, "TYPE contains out-of-range code 42"),
        ("OWNER", 7, "OWNER contains out-of-range code 7"),
        ("ARMY", -1, "ARMY contains out-of-range value -1"),
        ("ARMY", 2**31, "ARMY contains out-of-range value 2147483648"),
        ("INITIAL_MOUNTAINS", 2, "INITIAL_MOUNTAINS must contain only 0 or 1"),
        ("LAST_OWNER", 7, "LAST_OWNER contains out-of-range code 7"),
        ("LAST_ARMY", -1, "LAST_ARMY contains out-of-range value -1"),
        (
            "TURNS_SINCE_SEEN",
            M.NEVER_SEEN + 1,
            "TURNS_SINCE_SEEN contains out-of-range value 10001",
        ),
    ],
)
def test_parser_rejects_invalid_grid_codes_and_ranges(label, value, message):
    raw = _replace_first_grid_cell(
        FIXTURE.read_text(encoding="ascii"), label, value
    )
    with pytest.raises(ValueError, match=message):
        parse_golden(raw)


def test_parser_rejects_negative_frame_scalar():
    raw = FIXTURE.read_text(encoding="ascii")
    lines = raw.splitlines()
    frame_index = next(i for i, line in enumerate(lines) if line.startswith("FRAME "))
    values = lines[frame_index].split()
    values[1] = "-1"
    lines[frame_index] = " ".join(values)

    with pytest.raises(ValueError, match="TURN out of range"):
        parse_golden("\n".join(lines) + "\n")


@pytest.mark.parametrize(
    ("target", "field", "dtype", "message"),
    [
        ("frame", "type_grid", jnp.int16, "TYPE must have ABI dtype int32"),
        ("frame", "turn", jnp.int16, "TURN must have ABI dtype int32"),
        (
            "memory",
            "known_castles",
            jnp.int8,
            "KNOWN_CASTLES must have ABI dtype bool",
        ),
    ],
)
def test_serializer_rejects_abi_dtype_drift(target, field, dtype, message):
    scenario = parse_golden(FIXTURE.read_text(encoding="ascii"))[0]
    step = scenario.steps[0]
    if target == "frame":
        value = getattr(step.frame, field).astype(dtype)
        bad_step = replace(step, frame=step.frame._replace(**{field: value}))
    else:
        value = getattr(step.expected, field).astype(dtype)
        bad_step = replace(step, expected=step.expected._replace(**{field: value}))
    bad_scenario = replace(scenario, steps=(bad_step,))

    with pytest.raises(ValueError, match=message):
        serialize_golden((bad_scenario,))


def test_replayer_rejects_runtime_memory_dtype_drift(monkeypatch):
    scenario = parse_golden(FIXTURE.read_text(encoding="ascii"))[0]
    init_snapshot = M.init_snapshot

    def broken_init_snapshot(frame):
        saved = init_snapshot(frame)
        memory = saved.memory._replace(
            last_owner=saved.memory.last_owner.astype(jnp.int8)
        )
        return replace(saved, memory=memory)

    monkeypatch.setattr(M, "init_snapshot", broken_init_snapshot)
    with pytest.raises(AssertionError, match="last_owner dtype mismatch int8 != int32"):
        replay_golden((scenario,))


def test_generator_check_mode_detects_drift(tmp_path):
    output = tmp_path / "golden.txt"
    output.write_bytes(stage1_golden.canonical_bytes())
    assert stage1_golden.main(["--output", str(output), "--check"]) == 0

    output.write_bytes(output.read_bytes() + b"\n")
    assert stage1_golden.main(["--output", str(output), "--check"]) == 1
