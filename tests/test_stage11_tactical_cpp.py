"""High-consequence Python/C++ differential coverage for Stage 11 tactics.

The Stage 9 Python oracle is already exhaustively compared with the composed
build-castles + deathtouch engine.  These tests reuse its declared local-domain
and seeded competition-state generators, then cross the deployment boundary:

* resolver cases are reconstructed from ``get_observation`` -> ``encode_wire``
  plus an explicit full memory snapshot and compared on action and every piece
  of ``TacticalDecision`` metadata;
* joint actions use a model-free C++ batch surface to compare the full bounded
  pair domain, the opponent-completeness cross product, and the original Stage
  9 seeded fuzz sample without 92,000 process launches.
"""

from __future__ import annotations

import importlib.util
import itertools
import subprocess
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from generals.core import game
from training import deployment as D
from training import features as F
from training import memory as M
from training import tactical as T
from training import wire as W


ROOT = Path(__file__).resolve().parents[1]
CPP_SOURCE = ROOT / "competition" / "agents" / "my_bot_cpp"
STAGE9_TEST = ROOT / "tests" / "test_stage9_tactical.py"
CANVAS = F.ACTOR_BOARD_SIZE
PASS = np.asarray([T.ENGINE_KIND_PASS, 0, 0, 0, 0], dtype=np.int32)


@dataclass(frozen=True)
class ResolverCase:
    frame: W.WireFrame
    memory: M.MemoryState
    seat: int
    fallback: np.ndarray


@dataclass(frozen=True)
class OutcomeGroup:
    state: game.GameState
    actions: np.ndarray
    perspectives: np.ndarray
    expected_first: np.ndarray
    expected_outcome: np.ndarray


@pytest.fixture(scope="module")
def stage9() -> ModuleType:
    """Load private Stage 9 corpus builders without copying their semantics."""

    spec = importlib.util.spec_from_file_location(
        "_stage9_tactical_cpp_contract", STAGE9_TEST
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def parity_binary(tmp_path_factory) -> Path:
    output = tmp_path_factory.mktemp("stage11-tactical-cpp") / "parity"
    result = subprocess.run(
        (
            "g++",
            "-O2",
            "-std=c++17",
            "-Wall",
            "-Wextra",
            "-Wpedantic",
            "-Wconversion",
            "-Wshadow",
            "-Werror",
            "-I",
            str(CPP_SOURCE),
            "-o",
            str(output),
            str(CPP_SOURCE / "parity.cpp"),
        ),
        text=True,
        capture_output=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stderr == ""
    return output


def _crop_wire(frame: W.WireFrame, height: int, width: int) -> W.WireFrame:
    return frame._replace(
        type_grid=frame.type_grid[:height, :width],
        owner_grid=frame.owner_grid[:height, :width],
        army_grid=frame.army_grid[:height, :width],
    )


def _wire_case(state: game.GameState, seat: int, fallback) -> ResolverCase:
    """Build a plausible remembered deployment snapshot from an engine state."""

    height, width = (int(value) for value in np.asarray(state.grid_dims))
    frame = _crop_wire(
        W.encode_wire(game.get_observation(state, seat)), height, width
    )
    visible = np.asarray(D.visible_known_mask(frame), dtype=bool)
    enemy_general = np.zeros((height, width), dtype=bool)
    enemy_row, enemy_col = (
        int(value) for value in np.asarray(state.general_positions[1 - seat])
    )
    if 0 <= enemy_row < height and 0 <= enemy_col < width:
        # A continuation may remember a fixed general even if it is fogged now.
        enemy_general[enemy_row, enemy_col] = True

    owners = np.asarray(frame.owner_grid, dtype=np.int32)
    armies = np.asarray(frame.army_grid, dtype=np.int32)
    ever_seen = visible | enemy_general
    last_owner = np.where(visible, owners, W.OWNER_NEUTRAL)
    last_army = np.where(visible, armies, 0)
    if enemy_general.any() and not visible[enemy_row, enemy_col]:
        last_owner[enemy_row, enemy_col] = W.OWNER_OPP
        last_army[enemy_row, enemy_col] = int(state.armies[enemy_row, enemy_col])
    fog_age = min(int(state.time) + 1, M.NEVER_SEEN)
    turns_since_seen = np.where(visible, 0, fog_age).astype(np.int32)
    memory = M.MemoryState(
        initial_mountains=jnp.asarray(state.mountains[:height, :width]),
        known_castles=jnp.asarray(state.castles[:height, :width]),
        enemy_general=jnp.asarray(enemy_general),
        last_owner=jnp.asarray(last_owner),
        last_army=jnp.asarray(last_army),
        turns_since_seen=jnp.asarray(turns_since_seen),
        ever_seen=jnp.asarray(ever_seen),
    )
    return ResolverCase(
        frame=frame,
        memory=memory,
        seat=seat,
        fallback=np.asarray(fallback, dtype=np.int32),
    )


def _int_values(values) -> str:
    return " ".join(str(int(value)) for value in np.asarray(values).reshape(-1))


def _resolver_input(cases: tuple[ResolverCase, ...]) -> str:
    lines = ["STAGE11_TACTICAL_BATCH 1", f"CASE_COUNT {len(cases)}"]
    for case_id, case in enumerate(cases):
        height, width = case.frame.type_grid.shape
        lines.extend(
            (
                f"CASE {case_id} {case.seat} {height} {width}",
                "FRAME "
                + _int_values(
                    (
                        case.frame.turn,
                        case.frame.my_land,
                        case.frame.my_army,
                        case.frame.opp_land,
                        case.frame.opp_army,
                    )
                ),
                "TYPE " + _int_values(case.frame.type_grid),
                "OWNER " + _int_values(case.frame.owner_grid),
                "ARMY " + _int_values(case.frame.army_grid),
                "MEMORY",
            )
        )
        padded = F.pad_memory_state(case.memory)
        lines.extend(
            (
                "INITIAL_MOUNTAINS " + _int_values(padded.initial_mountains),
                "KNOWN_CASTLES " + _int_values(padded.known_castles),
                "ENEMY_GENERAL " + _int_values(padded.enemy_general),
                "LAST_OWNER " + _int_values(padded.last_owner),
                "LAST_ARMY " + _int_values(padded.last_army),
                "TURNS_SINCE_SEEN " + _int_values(padded.turns_since_seen),
                "EVER_SEEN " + _int_values(padded.ever_seen),
                "INITIALIZED 1",
                "END_MEMORY",
                "FALLBACK " + _int_values(case.fallback),
                "END_CASE",
            )
        )
    lines.append("END_STAGE11_TACTICAL_BATCH")
    return "\n".join(lines) + "\n"


def _parse_resolver_output(stdout: str, count: int):
    lines = stdout.splitlines()
    assert lines[:2] == ["STAGE11_TACTICAL_RESULTS 1", f"CASE_COUNT {count}"]
    actions = np.empty((count, 5), dtype=np.int32)
    metadata = np.empty((count, 5), dtype=np.int32)
    cursor = 2
    for case_id in range(count):
        assert lines[cursor] == f"RESULT {case_id}"
        action = lines[cursor + 1].split()
        meta = lines[cursor + 2].split()
        assert action[0] == "TACTICAL_ACTION" and len(action) == 6
        assert meta[0] == "TACTICAL_META" and len(meta) == 6
        actions[case_id] = np.asarray(action[1:], dtype=np.int32)
        metadata[case_id] = np.asarray(meta[1:], dtype=np.int32)
        assert lines[cursor + 3] == f"END_RESULT {case_id}"
        cursor += 4
    assert lines[cursor:] == ["END_STAGE11_TACTICAL_RESULTS"]
    return actions, metadata


def _oracle_resolver(cases: tuple[ResolverCase, ...]):
    actions = np.empty((len(cases), 5), dtype=np.int32)
    metadata = np.empty((len(cases), 5), dtype=np.int32)
    by_shape: dict[tuple[int, int], list[int]] = {}
    for index, case in enumerate(cases):
        by_shape.setdefault(case.frame.type_grid.shape, []).append(index)

    for shape, indices in by_shape.items():
        selected = tuple(cases[index] for index in indices)
        frames = jax.tree.map(
            lambda *values: jnp.stack(values),
            *(case.frame for case in selected),
        )
        memories = jax.tree.map(
            lambda *values: jnp.stack(values),
            *(case.memory for case in selected),
        )
        seats = jnp.asarray([case.seat for case in selected], dtype=jnp.int32)
        fallbacks = jnp.asarray(
            [case.fallback for case in selected], dtype=jnp.int32
        )
        # Keep exact deployment dimensions static while tracing; the adapter
        # deliberately validates ordinary Python dimensions against the frame.
        dims = shape
        decisions = jax.jit(
            jax.vmap(
                lambda frame, memory, seat, fallback: D.resolve_wire_tactical_action(
                    frame, memory, seat, fallback, dims
                )
            )
        )(frames, memories, seats, fallbacks)
        jax.block_until_ready(decisions)
        for offset, index in enumerate(indices):
            actions[index] = np.asarray(decisions.action[offset])
            metadata[index] = np.asarray(
                (
                    decisions.engaged[offset],
                    decisions.overrode_fallback[offset],
                    decisions.worst_outcome[offset],
                    decisions.own_candidate_count[offset],
                    decisions.opponent_candidate_count[offset],
                ),
                dtype=np.int32,
            )
    return actions, metadata


@pytest.fixture(scope="module")
def fuzz_corpus(stage9):
    states = stage9._randomized_competition_state_batch()
    state_count = int(states.armies.shape[0])
    assert state_count == 128

    uniform_count = stage9._FUZZ_UNIFORM_ACTIONS

    def draw(actions, valid, key):
        logits = jnp.where(valid, 0.0, -jnp.inf)
        indices = jax.random.categorical(
            key, logits, shape=(uniform_count,)
        )
        return actions[indices], valid[indices]

    def sample_one(state, key):
        key_0, key_1, key_2, key_3 = jax.random.split(key, 4)
        legal_0 = T.enumerate_legal_actions(state, 0)
        legal_1 = T.enumerate_legal_actions(state, 1)
        local_0 = T.enumerate_local_actions(state, 0)
        local_1 = T.enumerate_local_actions(state, 1)
        uniform_0, valid_uniform_0 = draw(legal_0.actions, legal_0.legal, key_0)
        uniform_1, valid_uniform_1 = draw(legal_1.actions, legal_1.legal, key_1)
        local_0_actions, valid_local_0 = draw(
            local_0.actions, local_0.valid, key_2
        )
        local_1_actions, valid_local_1 = draw(
            local_1.actions, local_1.valid, key_3
        )
        actions = jnp.concatenate(
            (
                jnp.stack((uniform_0, uniform_1), axis=1),
                jnp.stack((local_0_actions, local_1_actions), axis=1),
            ),
            axis=0,
        )
        valid = jnp.concatenate(
            (
                jnp.stack((valid_uniform_0, valid_uniform_1), axis=1),
                jnp.stack((valid_local_0, valid_local_1), axis=1),
            ),
            axis=0,
        )
        return actions, valid, jnp.stack((local_0.overflow, local_1.overflow))

    actions, valid, overflow = jax.jit(jax.vmap(sample_one))(
        states, jax.random.split(jax.random.PRNGKey(0xD1FF), state_count)
    )
    jax.block_until_ready(actions)
    assert not bool(jnp.any(overflow))
    assert bool(jnp.all(valid))
    assert actions.shape == (128, 96, 2, 5)
    return states, actions


def test_cpp_resolver_matches_full_metadata_on_stage9_domain_and_wire_fuzz(
    parity_binary, stage9, fuzz_corpus
):
    _, local_states = stage9._bounded_local_domain()
    cases: list[ResolverCase] = []
    for state in local_states:
        for seat in (0, 1):
            build_fallback = (
                stage9.build(3, 1) if seat == 0 else stage9.build(3, 4)
            )
            direct_fallback = (
                stage9.move(0, 4, stage9.RIGHT)
                if seat == 0
                else stage9.move(0, 1, stage9.LEFT)
            )
            for fallback in (
                stage9.PASS,
                build_fallback,
                direct_fallback,
                jnp.asarray([9, -1, -1, 8, 7], dtype=jnp.int32),
            ):
                cases.append(_wire_case(state, seat, fallback))

    # Add every Stage 9 fuzz stratum/turn for one full-size competition map.
    # Raw predictor fuzz below covers all sixteen competition dimensions.
    fuzz_states, fuzz_actions = fuzz_corpus
    for state_index in range(120, 128):
        state = jax.tree.map(lambda value: value[state_index], fuzz_states)
        for seat in (0, 1):
            cases.append(_wire_case(state, seat, PASS))
            cases.append(
                _wire_case(
                    state,
                    seat,
                    fuzz_actions[
                        state_index,
                        (state_index * 17 + seat * 11) % 96,
                        seat,
                    ],
                )
            )

    frozen_cases = tuple(cases)
    assert len(frozen_cases) == 54 * 2 * 4 + 8 * 2 * 2 == 464
    expected_actions, expected_metadata = _oracle_resolver(frozen_cases)
    result = subprocess.run(
        (parity_binary, "tactical-batch"),
        input=_resolver_input(frozen_cases),
        text=True,
        capture_output=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stderr == ""
    actual_actions, actual_metadata = _parse_resolver_output(
        result.stdout, len(frozen_cases)
    )
    np.testing.assert_array_equal(actual_actions, expected_actions)
    np.testing.assert_array_equal(actual_metadata, expected_metadata)

    # Ensure exact equality did not come from a quiet/pass-only corpus.
    assert np.any(actual_metadata[:, 0] == 1)
    assert np.any(actual_metadata[:, 0] == 0)
    assert np.any(actual_metadata[:, 1] == 1)
    assert set(actual_actions[:, 0]) == {
        T.ENGINE_KIND_MOVE,
        T.ENGINE_KIND_PASS,
        T.ENGINE_KIND_BUILD,
    }
    assert np.max(actual_metadata[:, 3]) > 2
    assert np.max(actual_metadata[:, 4]) > 2


def _pad_state_grid(values, fill):
    values = np.asarray(values)
    height, width = values.shape
    return np.pad(
        values,
        ((0, CANVAS - height), (0, CANVAS - width)),
        constant_values=fill,
    )


def _state_lines(state: game.GameState) -> tuple[str, ...]:
    height, width = state.armies.shape
    return (
        "ARMIES " + _int_values(_pad_state_grid(state.armies, 0)),
        "OWNERSHIP_0 "
        + _int_values(_pad_state_grid(state.ownership[0], False)),
        "OWNERSHIP_1 "
        + _int_values(_pad_state_grid(state.ownership[1], False)),
        "GENERALS " + _int_values(_pad_state_grid(state.generals, False)),
        "PASSABLE " + _int_values(_pad_state_grid(state.passable, False)),
        # All active Stage 9 predictor states are exact-information states.
        "KNOWN "
        + _int_values(
            _pad_state_grid(np.ones((height, width), dtype=bool), False)
        ),
        "GENERAL_POSITIONS " + _int_values(state.general_positions),
    )


def _outcome_input(groups: tuple[OutcomeGroup, ...]) -> str:
    lines = [
        "STAGE11_TACTICAL_OUTCOME_BATCH 1",
        f"STATE_COUNT {len(groups)}",
    ]
    for state_id, group in enumerate(groups):
        height, width = group.state.armies.shape
        lines.append(
            "STATE "
            + _int_values(
                (
                    state_id,
                    height,
                    width,
                    group.state.time,
                    group.state.winner,
                )
            )
        )
        lines.extend(_state_lines(group.state))
        lines.append(f"JOINT_COUNT {len(group.actions)}")
        for joint_id, (perspective, actions) in enumerate(
            zip(group.perspectives, group.actions, strict=True)
        ):
            lines.append(
                f"JOINT {joint_id} {int(perspective)} "
                + _int_values(actions)
            )
        lines.append("END_STATE")
    lines.append("END_STAGE11_TACTICAL_OUTCOME_BATCH")
    return "\n".join(lines) + "\n"


def _parse_outcomes(stdout: str, groups: tuple[OutcomeGroup, ...]):
    lines = stdout.splitlines()
    assert lines[:2] == [
        "STAGE11_TACTICAL_OUTCOMES 1",
        f"STATE_COUNT {len(groups)}",
    ]
    first = []
    outcomes = []
    cursor = 2
    for state_id, group in enumerate(groups):
        assert lines[cursor] == f"STATE {state_id} JOINT_COUNT {len(group.actions)}"
        cursor += 1
        for joint_id in range(len(group.actions)):
            fields = lines[cursor].split()
            assert fields[:2] == ["OUTCOME", str(joint_id)]
            assert len(fields) == 4
            first.append(int(fields[2]))
            outcomes.append(int(fields[3]))
            cursor += 1
        assert lines[cursor] == f"END_STATE {state_id}"
        cursor += 1
    total = sum(len(group.actions) for group in groups)
    assert lines[cursor:] == [f"END_STAGE11_TACTICAL_OUTCOMES joints {total}"]
    return np.asarray(first, dtype=np.int32), np.asarray(outcomes, dtype=np.int32)


def _bounded_pair_groups(stage9) -> tuple[OutcomeGroup, ...]:
    _, states = stage9._bounded_local_domain()
    batch = jax.tree.map(lambda *values: jnp.stack(values), *states)
    fallback_0 = stage9.build(3, 1)
    fallback_1 = stage9.build(3, 4)

    def enumerate_one(state):
        return (
            T.enumerate_local_actions(state, 0, fallback_0),
            T.enumerate_local_actions(state, 1, fallback_1),
        )

    local_0, local_1 = jax.jit(jax.vmap(enumerate_one))(batch)

    def predict_state(state, actions_0, actions_1):
        return jax.vmap(
            lambda action_0: jax.vmap(
                lambda action_1: T.predict_joint_outcome(
                    state, jnp.stack((action_0, action_1)), 0
                )
            )(actions_1)
        )(actions_0)

    predictions = jax.jit(jax.vmap(predict_state))(
        batch, local_0.actions, local_1.actions
    )
    jax.block_until_ready(predictions)
    groups = []
    for index, state in enumerate(states):
        valid = np.asarray(
            local_0.valid[index, :, None] & local_1.valid[index, None, :]
        )
        pairs = np.argwhere(valid)
        actions = np.stack(
            (
                np.asarray(local_0.actions[index])[pairs[:, 0]],
                np.asarray(local_1.actions[index])[pairs[:, 1]],
            ),
            axis=1,
        )
        groups.append(
            OutcomeGroup(
                state=state,
                actions=actions,
                perspectives=np.zeros((len(actions),), dtype=np.int32),
                expected_first=np.asarray(predictions.first_player[index])[valid],
                expected_outcome=np.asarray(predictions.outcome[index])[valid],
            )
        )
    assert sum(len(group.actions) for group in groups) == 1_283
    return tuple(groups)


def _pack_legal(action_set):
    counts = np.asarray(jnp.sum(action_set.legal, axis=1), dtype=np.int32)
    packed_size = int(np.max(counts))
    indices = jax.jit(
        jax.vmap(
            lambda legal: jnp.nonzero(
                legal, size=packed_size, fill_value=0
            )[0]
        )
    )(action_set.legal)
    actions = jax.vmap(lambda values, take: values[take])(
        action_set.actions, indices
    )
    valid = jnp.arange(packed_size)[None, :] < jnp.asarray(counts)[:, None]
    return actions, valid


def _opponent_complete_groups(stage9) -> tuple[OutcomeGroup, ...]:
    _, states = stage9._bounded_local_domain()
    scenario_states = states + states
    batch = jax.tree.map(lambda *values: jnp.stack(values), *scenario_states)
    seats = jnp.concatenate(
        (
            jnp.zeros((len(states),), dtype=jnp.int32),
            jnp.ones((len(states),), dtype=jnp.int32),
        )
    )

    actor, opponent = jax.jit(
        jax.vmap(
            lambda state, seat: (
                T.enumerate_legal_actions(state, seat),
                T.enumerate_legal_actions(state, 1 - seat),
            )
        )
    )(batch, seats)
    actor_actions, actor_valid = _pack_legal(actor)
    opponent_actions, opponent_valid = _pack_legal(opponent)

    def predict_scenario(inputs):
        state, seat, actor_values, opponent_values = inputs

        def predict_pair(actor_action, opponent_action):
            joint = jnp.where(
                seat == 0,
                jnp.stack((actor_action, opponent_action)),
                jnp.stack((opponent_action, actor_action)),
            )
            return T.predict_joint_outcome(state, joint, seat)

        return jax.vmap(
            lambda actor_action: jax.vmap(
                lambda opponent_action: predict_pair(
                    actor_action, opponent_action
                )
            )(opponent_values)
        )(actor_values)

    predictions = jax.jit(
        lambda: jax.lax.map(
            predict_scenario,
            (batch, seats, actor_actions, opponent_actions),
        )
    )()
    jax.block_until_ready(predictions)
    groups = []
    for index, state in enumerate(scenario_states):
        seat = int(seats[index])
        valid = np.asarray(
            actor_valid[index, :, None] & opponent_valid[index, None, :]
        )
        pairs = np.argwhere(valid)
        actors = np.asarray(actor_actions[index])[pairs[:, 0]]
        opponents = np.asarray(opponent_actions[index])[pairs[:, 1]]
        actions = (
            np.stack((actors, opponents), axis=1)
            if seat == 0
            else np.stack((opponents, actors), axis=1)
        )
        groups.append(
            OutcomeGroup(
                state=state,
                actions=actions,
                perspectives=np.full((len(actions),), seat, dtype=np.int32),
                expected_first=np.asarray(predictions.first_player[index])[valid],
                expected_outcome=np.asarray(predictions.outcome[index])[valid],
            )
        )
    assert sum(len(group.actions) for group in groups) == 78_960
    return tuple(groups)


def _fuzz_groups(fuzz_corpus) -> tuple[OutcomeGroup, ...]:
    states, actions = fuzz_corpus
    state_count, action_count = actions.shape[:2]
    perspectives = (
        jnp.arange(action_count)[None, :] + jnp.arange(state_count)[:, None]
    ) % 2

    def predict_state(inputs):
        state, state_actions, state_perspectives = inputs
        return jax.vmap(
            lambda joint, perspective: T.predict_joint_outcome(
                state, joint, perspective
            )
        )(state_actions, state_perspectives)

    predictions = jax.jit(
        lambda: jax.lax.map(
            predict_state, (states, actions, perspectives)
        )
    )()
    jax.block_until_ready(predictions)
    groups = []
    for index in range(state_count):
        state = jax.tree.map(lambda value: value[index], states)
        groups.append(
            OutcomeGroup(
                state=state,
                actions=np.asarray(actions[index]),
                perspectives=np.asarray(perspectives[index]),
                expected_first=np.asarray(predictions.first_player[index]),
                expected_outcome=np.asarray(predictions.outcome[index]),
            )
        )
    assert sum(len(group.actions) for group in groups) == 12_288
    return tuple(groups)


def _negative_wrap_group(stage9) -> OutcomeGroup:
    """Isolate the pass-destination ``[-1, 0]`` ownership wraparound quirk."""

    state = stage9.board(time=800)
    state = stage9.give(state, 1, (5, 0), 2)
    state = stage9.give(state, 0, (2, 2), 10)
    state = state._replace(armies=state.armies.at[0, 0].set(20))
    actions = jnp.stack(
        (stage9.move(2, 2, stage9.RIGHT), stage9.PASS)
    )[None, ...]
    prediction = T.predict_joint_outcome(state, actions[0], 0)
    assert int(prediction.first_player) == 1
    return OutcomeGroup(
        state=state,
        actions=np.asarray(actions),
        perspectives=np.zeros((1,), dtype=np.int32),
        expected_first=np.asarray([prediction.first_player], dtype=np.int32),
        expected_outcome=np.asarray([prediction.outcome], dtype=np.int32),
    )


def test_cpp_predictor_matches_exhaustive_completeness_and_seeded_fuzz(
    parity_binary, stage9, fuzz_corpus
):
    bounded = _bounded_pair_groups(stage9)
    complete = _opponent_complete_groups(stage9)
    fuzz = _fuzz_groups(fuzz_corpus)
    wrap = (_negative_wrap_group(stage9),)
    groups = bounded + complete + fuzz + wrap
    assert len(groups) == 54 + 108 + 128 + 1
    assert sum(len(group.actions) for group in groups) == (
        1_283 + 78_960 + 12_288 + 1
    )

    result = subprocess.run(
        (parity_binary, "tactical-outcome-batch"),
        input=_outcome_input(groups),
        text=True,
        capture_output=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stderr == ""
    actual_first, actual_outcome = _parse_outcomes(result.stdout, groups)
    expected_first = np.concatenate(
        [group.expected_first for group in groups]
    )
    expected_outcome = np.concatenate(
        [group.expected_outcome for group in groups]
    )
    np.testing.assert_array_equal(actual_first, expected_first)
    np.testing.assert_array_equal(actual_outcome, expected_outcome)

    assert set(actual_first) == {0, 1}
    assert set(actual_outcome) == {
        T.LOSS,
        T.DRAW,
        T.CONTINUE,
        T.WIN,
    }
    fuzz_kinds = np.asarray(fuzz_corpus[1])[..., 0]
    assert set(np.unique(fuzz_kinds)) == {
        T.ENGINE_KIND_MOVE,
        T.ENGINE_KIND_PASS,
        T.ENGINE_KIND_BUILD,
    }
    dimensions, counts = np.unique(
        np.asarray(fuzz_corpus[0].grid_dims), axis=0, return_counts=True
    )
    np.testing.assert_array_equal(
        dimensions,
        np.asarray(tuple(itertools.product(range(18, 22), repeat=2))),
    )
    np.testing.assert_array_equal(counts, np.full((16,), 8))
