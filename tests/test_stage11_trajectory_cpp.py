"""Long-horizon Python/C++ deployment parity for Stage 11.

The frame-zero matrix in ``test_stage11_cpp`` is intentionally broad but has
no aged memory.  This module keeps one agent alive for a 64-frame trajectory
with refogged ownership/armies, a remembered castle and enemy general, and
ages spanning 0..63.  Every memory field, feature plane/scalar/mask, policy
log-probability, and final decision is compared on every frame.

Network-action agreement has one explicit numerical escape hatch. A mismatch is
allowed only when the complete competing hierarchical action scores are within
``ACTION_NEAR_TIE_LOGP``. The exact action
agreement rate is still required to be at least 98%; the expected and current
result is 100%.  This separates harmless float32 tie movement from an actual
policy disagreement instead of relying on an undocumented exception. When the
hatch applies, tactical parity is recomputed from the observed C++ fallback so
the same fallback reaches both resolvers.
"""

from __future__ import annotations

import os
import shlex
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import jax
import jax.numpy as jnp
import jax.random as jrandom
import numpy as np
import pytest

from scripts import stage11_benchmark as B
from training import actor_export as AE
from training import deployment as D
from training import features as F
from training import memory as M
from training import network as N
from training import policy as P
from training import symmetry as S
from training import tactical as T
from training import wire as W


ROOT = Path(__file__).resolve().parents[1]
CPP_SOURCE = ROOT / "competition" / "agents" / "my_bot_cpp"
CANVAS = F.ACTOR_BOARD_SIZE
FEATURE_ATOL = 3.0e-7
LOGP_ATOL = 3.0e-6
ACTION_NEAR_TIE_LOGP = 1.0e-5


@dataclass(frozen=True)
class Assets:
    directory: Path
    agent: Path
    parity: Path
    weights: Path
    params: dict


@dataclass(frozen=True)
class ExpectedFrame:
    memory: M.MemoryState
    inputs: F.ActorInputs
    distribution: P.PolicyDist
    network_action: np.ndarray
    tactical: T.TacticalDecision


@pytest.fixture(scope="module")
def assets(tmp_path_factory) -> Assets:
    directory = tmp_path_factory.mktemp("stage11-trajectory-cpp")
    for source in sorted(CPP_SOURCE.iterdir()):
        if source.suffix in {".cpp", ".hpp"}:
            shutil.copy2(source, directory / source.name)

    common = (
        "g++",
        "-O3",
        "-std=c++17",
        "-Wall",
        "-Wextra",
        "-Wpedantic",
        "-Wconversion",
        "-Wshadow",
        "-Werror",
    )
    binaries = {}
    for name, source in (("agent", "main.cpp"), ("parity", "parity.cpp")):
        result = subprocess.run(
            (*common, "-o", name, source),
            cwd=directory,
            text=True,
            capture_output=True,
            timeout=180,
            check=False,
        )
        assert result.returncode == 0, result.stderr
        assert result.stderr == ""
        binaries[name] = directory / name

    initialized = N.init_actor(jrandom.PRNGKey(20260805))
    leaves, definition = jax.tree_util.tree_flatten(initialized)
    keys = jrandom.split(jrandom.PRNGKey(640019), len(leaves))
    perturbed = [
        tensor
        + jrandom.normal(key, tensor.shape, dtype=jnp.float32)
        * jnp.float32(0.002)
        + jnp.float32((index + 1) * 1.0e-6)
        for index, (key, tensor) in enumerate(zip(keys, leaves, strict=True))
    ]
    params = jax.tree_util.tree_unflatten(definition, perturbed)
    params = jax.block_until_ready(params)
    weights = directory / "actor.bin"
    AE.save_actor_export(weights, params)
    return Assets(
        directory=directory,
        agent=binaries["agent"],
        parity=binaries["parity"],
        weights=weights,
        params=params,
    )


def _aged_trajectory(
    *, frames: int = 64, height: int = 19, width: int = 20
) -> tuple[W.WireFrame, ...]:
    """Construct a deterministic wire-valid memory-aging trajectory."""

    if frames < 18:
        raise ValueError("aged trajectory needs at least 18 frames")
    result = []
    for index in range(frames):
        types = np.full((height, width), W.TYPE_FOG, dtype=np.int32)
        owners = np.full((height, width), W.OWNER_NEUTRAL, dtype=np.int32)
        armies = np.zeros((height, width), dtype=np.int32)

        # Permanent visible terrain and owned sources keep legality nontrivial.
        types[0, 1] = W.TYPE_MOUNTAIN
        types[1, 0] = W.TYPE_MOUNTAIN
        types[10, 10] = W.TYPE_GENERAL
        owners[10, 10] = W.OWNER_ME
        armies[10, 10] = 12 + index // 2
        types[10, 11] = W.TYPE_PLAIN
        owners[10, 11] = W.OWNER_ME
        armies[10, 11] = 70 + (index % 9)

        # Three strategic cells are observed once and then age in fog.
        if index == 0:
            types[3, 3] = W.TYPE_PLAIN
            owners[3, 3] = W.OWNER_OPP
            armies[3, 3] = 17
            types[4, 4] = W.TYPE_CASTLE
            owners[4, 4] = W.OWNER_OPP
            armies[4, 4] = 23
            types[5, 5] = W.TYPE_GENERAL
            owners[5, 5] = W.OWNER_OPP
            armies[5, 5] = 31
        else:
            types[4, 4] = W.TYPE_STRUCTURE_IN_FOG

        # A second frontier is re-observed with new data, then ages again.
        if index in (0, 24):
            types[7, 7] = W.TYPE_PLAIN
            owners[7, 7] = W.OWNER_OPP if index == 0 else W.OWNER_ME
            armies[7, 7] = 9 if index == 0 else 44

        # Alternating current visibility prevents a current-frame substitute
        # from accidentally matching all memory-backed channels.
        if index % 5 == 0:
            types[12, 4] = W.TYPE_PLAIN
            owners[12, 4] = W.OWNER_OPP
            armies[12, 4] = 3 + index

        my_land = int(np.count_nonzero(owners == W.OWNER_ME))
        opp_land = int(np.count_nonzero(owners == W.OWNER_OPP))
        my_army = int(armies[owners == W.OWNER_ME].sum())
        opp_army = int(armies[owners == W.OWNER_OPP].sum())
        result.append(
            W.WireFrame(
                type_grid=jnp.asarray(types),
                owner_grid=jnp.asarray(owners),
                army_grid=jnp.asarray(armies),
                turn=jnp.int32(100 + index),
                my_land=jnp.int32(my_land),
                my_army=jnp.int32(my_army),
                opp_land=jnp.int32(opp_land),
                opp_army=jnp.int32(opp_army),
            )
        )
    return tuple(result)


def _rows(grid: np.ndarray) -> list[str]:
    return [" ".join(str(int(value)) for value in row) for row in grid]


def _wire_input(seat: int, frames: tuple[W.WireFrame, ...]) -> str:
    height, width = frames[0].type_grid.shape
    lines = [f"{seat} {height} {width}"]
    for frame in frames:
        lines.append(
            " ".join(
                str(int(value))
                for value in (
                    frame.turn,
                    frame.my_land,
                    frame.my_army,
                    frame.opp_land,
                    frame.opp_army,
                )
            )
        )
        lines.extend(_rows(np.asarray(frame.type_grid)))
        lines.extend(_rows(np.asarray(frame.owner_grid)))
        lines.extend(_rows(np.asarray(frame.army_grid)))
    return "\n".join(lines) + "\n"


def _python_distribution(params, inputs, ensemble: int) -> P.PolicyDist:
    type_logp = []
    move_logp = []
    build_logp = []
    symmetries = {
        1: (0,),
        2: (0, 4),
        4: (0, 1, 2, 3),
        8: tuple(range(8)),
    }[ensemble]
    for symmetry in symmetries:
        transformed = S.transform_spatial_tree(inputs, symmetry)
        outputs = N.actor_forward(params, transformed)
        distribution = P.make_dist(
            outputs, transformed.move_mask8, transformed.build_mask
        )
        inverse_move, inverse_build = S.inverse_transform_conditional_log_probs(
            distribution.move_site_logp,
            distribution.build_site_logp,
            symmetry,
            CANVAS,
            CANVAS,
        )
        type_logp.append(distribution.type_logp)
        move_logp.append(inverse_move)
        build_logp.append(inverse_build)
    return P.PolicyDist(
        type_logp=jnp.mean(jnp.stack(type_logp), axis=0),
        move_site_logp=jnp.mean(jnp.stack(move_logp), axis=0),
        build_site_logp=jnp.mean(jnp.stack(build_logp), axis=0),
        move_any=inputs.move_mask8.any(),
        build_any=inputs.build_mask.any(),
        move_mask_flat=inputs.move_mask8.reshape(-1),
        build_mask_flat=inputs.build_mask.reshape(-1),
        dims=(CANVAS, CANVAS),
    )


def _expected_frames(
    params,
    frames: tuple[W.WireFrame, ...],
    *,
    seat: int,
    ensemble: int,
) -> tuple[ExpectedFrame, ...]:
    memory = None
    expected = []
    for index, frame in enumerate(frames):
        memory = (
            M.init_from_frame(frame)
            if index == 0
            else M.update(memory, frame)
        )
        inputs = F.actor_inputs(frame, memory, seat)
        distribution = _python_distribution(params, inputs, ensemble)
        network_action = np.asarray(P.greedy(distribution), dtype=np.int32)
        tactical = D.resolve_wire_tactical_action(
            frame, memory, seat, jnp.asarray(network_action)
        )
        jax.block_until_ready(tactical)
        expected.append(
            ExpectedFrame(
                memory=memory,
                inputs=inputs,
                distribution=distribution,
                network_action=network_action,
                tactical=tactical,
            )
        )
    return tuple(expected)


def _assert_float_parity(label, actual, expected, atol):
    actual = np.asarray(actual, dtype=np.float32).reshape(-1)
    expected = np.asarray(expected, dtype=np.float32).reshape(-1)
    assert actual.shape == expected.shape, (label, actual.shape, expected.shape)
    assert not np.isnan(actual).any(), f"{label} contains NaN"
    assert not np.isposinf(actual).any(), f"{label} contains +inf"
    np.testing.assert_array_equal(np.isneginf(actual), np.isneginf(expected))
    finite = np.isfinite(expected)
    maximum = float(np.abs(actual[finite] - expected[finite]).max(initial=0.0))
    assert maximum <= atol, f"{label} max_abs={maximum:.9g} > {atol:.9g}"


def _action_hierarchical_logp(
    action: np.ndarray, distribution: P.PolicyDist
) -> float:
    decoded = P.decode_action(jnp.asarray(action), CANVAS, CANVAS)
    assert bool(decoded.valid), f"structurally invalid action {action.tolist()}"
    action_type = int(decoded.action_type)
    conditional = int(decoded.conditional_index)
    type_value = float(distribution.type_logp[action_type])
    if action_type == P.TYPE_MOVE:
        return type_value + float(distribution.move_site_logp[conditional])
    if action_type == P.TYPE_BUILD:
        return type_value + float(distribution.build_site_logp[conditional])
    return type_value


def _actions_are_declared_near_tie(
    actual: np.ndarray, expected: np.ndarray, distribution: P.PolicyDist
) -> bool:
    actual_logp = _action_hierarchical_logp(actual, distribution)
    expected_logp = _action_hierarchical_logp(expected, distribution)
    return abs(actual_logp - expected_logp) <= ACTION_NEAR_TIE_LOGP


def _tactical_expectation_for_observed_network(
    frame: W.WireFrame,
    seat: int,
    expected: ExpectedFrame,
    observed_action: np.ndarray,
) -> tuple[T.TacticalDecision, bool]:
    exact = bool(np.array_equal(observed_action, expected.network_action))
    if exact:
        return expected.tactical, True
    assert _actions_are_declared_near_tie(
        observed_action, expected.network_action, expected.distribution
    ), (
        "network action mismatch outside declared "
        f"{ACTION_NEAR_TIE_LOGP:g} logp near-tie: "
        f"C++={observed_action.tolist()} "
        f"Python={expected.network_action.tolist()}"
    )
    tactical = D.resolve_wire_tactical_action(
        frame,
        expected.memory,
        seat,
        jnp.asarray(observed_action, dtype=jnp.int32),
    )
    return jax.block_until_ready(tactical), False


def test_cross_type_near_tie_uses_complete_hierarchical_score():
    move = np.asarray([P.ENGINE_KIND_MOVE, 0, 0, 0, 0], dtype=np.int32)
    build = np.asarray([P.ENGINE_KIND_BUILD, 0, 0, 0, 0], dtype=np.int32)

    def distribution(build_conditional: float) -> P.PolicyDist:
        return P.PolicyDist(
            type_logp=jnp.asarray([-0.1, -0.100005, -4.0]),
            move_site_logp=jnp.asarray([-1.0] + [-jnp.inf] * 7),
            build_site_logp=jnp.asarray([build_conditional]),
            move_any=jnp.bool_(True),
            build_any=jnp.bool_(True),
            move_mask_flat=jnp.asarray([True] + [False] * 7),
            build_mask_flat=jnp.asarray([True]),
            dims=(1, 1),
        )

    assert not _actions_are_declared_near_tie(
        move, build, distribution(-2.0)
    )
    assert _actions_are_declared_near_tie(
        move, build, distribution(-0.999999)
    )


def test_near_tie_fallback_is_propagated_through_tactical_expectation():
    frame = _aged_trajectory(frames=18)[0]
    seat = 1
    memory = M.init_from_frame(frame)
    inputs = F.actor_inputs(frame, memory, seat)
    move_index = int(
        np.flatnonzero(np.asarray(inputs.move_mask8).reshape(-1))[0]
    )
    python_action = np.asarray(
        P.encode_action(P.TYPE_PASS, 0, CANVAS, CANVAS), dtype=np.int32
    )
    cpp_action = np.asarray(
        P.encode_action(P.TYPE_MOVE, move_index, CANVAS, CANVAS),
        dtype=np.int32,
    )
    move_logp = jnp.full(
        (P.NUM_MOVE_CHANNELS * CANVAS * CANVAS,), -jnp.inf
    ).at[move_index].set(0.0)
    distribution = P.PolicyDist(
        type_logp=jnp.asarray([-5.0e-6, -jnp.inf, 0.0]),
        move_site_logp=move_logp,
        build_site_logp=jnp.full((CANVAS * CANVAS,), -jnp.inf),
        move_any=jnp.bool_(True),
        build_any=jnp.bool_(False),
        move_mask_flat=inputs.move_mask8.reshape(-1),
        build_mask_flat=inputs.build_mask.reshape(-1),
        dims=(CANVAS, CANVAS),
    )
    python_tactical = D.resolve_wire_tactical_action(
        frame, memory, seat, jnp.asarray(python_action)
    )
    expected = ExpectedFrame(
        memory=memory,
        inputs=inputs,
        distribution=distribution,
        network_action=python_action,
        tactical=jax.block_until_ready(python_tactical),
    )

    tactical, exact = _tactical_expectation_for_observed_network(
        frame, seat, expected, cpp_action
    )
    assert not exact
    assert not bool(tactical.engaged)
    np.testing.assert_array_equal(tactical.action, cpp_action)


def _compare_frame(
    index: int,
    observed: dict[str, np.ndarray],
    expected: ExpectedFrame,
    frame: W.WireFrame,
    seat: int,
) -> bool:
    padded_memory = F.pad_memory_state(expected.memory)
    for name in M.MemoryState._fields:
        np.testing.assert_array_equal(
            observed[f"MEMORY {name}"],
            np.asarray(getattr(padded_memory, name)).reshape(-1),
            err_msg=f"frame {index} memory {name}",
        )
    for channel, name in enumerate(F.CHANNELS):
        _assert_float_parity(
            f"frame {index} plane {name}",
            observed[f"PLANE {name}"],
            expected.inputs.planes[channel],
            FEATURE_ATOL,
        )
    for scalar, name in enumerate(F.SCALARS):
        _assert_float_parity(
            f"frame {index} scalar {name}",
            observed[f"SCALAR {name}"],
            expected.inputs.scalars[scalar],
            FEATURE_ATOL,
        )
    np.testing.assert_array_equal(
        observed["ACTIVE"], np.asarray(expected.inputs.active).reshape(-1)
    )
    np.testing.assert_array_equal(
        observed["BUILD_MASK"],
        np.asarray(expected.inputs.build_mask).reshape(-1),
    )
    for channel in range(P.NUM_MOVE_CHANNELS):
        np.testing.assert_array_equal(
            observed[f"MOVE_MASK {channel}"],
            np.asarray(expected.inputs.move_mask8[channel]).reshape(-1),
        )
    _assert_float_parity(
        f"frame {index} move logp",
        observed["LOGP_MOVE"],
        expected.distribution.move_site_logp,
        LOGP_ATOL,
    )
    _assert_float_parity(
        f"frame {index} build logp",
        observed["LOGP_BUILD"],
        expected.distribution.build_site_logp,
        LOGP_ATOL,
    )
    _assert_float_parity(
        f"frame {index} type logp",
        observed["LOGP_TYPE"],
        expected.distribution.type_logp,
        LOGP_ATOL,
    )

    expected_tactical, exact = _tactical_expectation_for_observed_network(
        frame, seat, expected, observed["NETWORK_ACTION"]
    )

    tactical_meta = np.asarray(
        [
            expected_tactical.engaged,
            expected_tactical.overrode_fallback,
            expected_tactical.worst_outcome,
            expected_tactical.own_candidate_count,
            expected_tactical.opponent_candidate_count,
        ],
        dtype=np.int32,
    )
    np.testing.assert_array_equal(observed["TACTICAL_META"], tactical_meta)
    np.testing.assert_array_equal(
        observed["TACTICAL_ACTION"], np.asarray(expected_tactical.action)
    )
    np.testing.assert_array_equal(
        observed["FINAL_ACTION"], np.asarray(expected_tactical.action)
    )
    return exact


def _stream_dump_and_compare(
    assets: Assets,
    frames: tuple[W.WireFrame, ...],
    expected: tuple[ExpectedFrame, ...],
    *,
    seat: int,
    ensemble: int,
) -> tuple[int, int]:
    environment = os.environ.copy()
    environment["GENBOT_D4_ENSEMBLE"] = str(ensemble)
    environment.pop("GENBOT_DISABLE_SIMD", None)
    environment.update(B._RAW_LATENCY_ENV)
    with tempfile.TemporaryFile(mode="w+", encoding="ascii") as input_file:
        input_file.write(_wire_input(seat, frames))
        input_file.seek(0)
        process = subprocess.Popen(
            (assets.parity, "dump", assets.weights),
            stdin=input_file,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=environment,
        )
        assert process.stdout is not None
        assert process.stderr is not None
        frame_index = -1
        current: dict[str, np.ndarray] = {}
        exact_actions = 0
        compared = 0
        try:
            for line in process.stdout:
                fields = line.split()
                assert fields, "empty line in parity dump"
                label = fields[0]
                if label == "BEGIN_FRAME":
                    assert not current
                    frame_index = int(fields[1])
                elif label == "MEMORY":
                    current[f"MEMORY {fields[1]}"] = np.asarray(
                        fields[2:], dtype=np.int32
                    )
                elif label == "PLANE":
                    current[f"PLANE {fields[2]}"] = np.asarray(
                        fields[3:], dtype=np.float32
                    )
                elif label == "SCALAR":
                    current[f"SCALAR {fields[2]}"] = np.asarray(
                        fields[3:], dtype=np.float32
                    )
                elif label == "MOVE_MASK":
                    current[f"MOVE_MASK {fields[1]}"] = np.asarray(
                        fields[2:], dtype=np.int8
                    )
                elif label in {"ACTIVE", "BUILD_MASK"}:
                    current[label] = np.asarray(fields[1:], dtype=np.int8)
                elif label in {"LOGP_MOVE", "LOGP_BUILD", "LOGP_TYPE"}:
                    current[label] = np.asarray(fields[1:], dtype=np.float32)
                elif label in {
                    "NETWORK_ACTION",
                    "TACTICAL_META",
                    "TACTICAL_ACTION",
                    "FINAL_ACTION",
                }:
                    current[label] = np.asarray(fields[1:], dtype=np.int32)
                elif label == "END_FRAME":
                    assert int(fields[1]) == frame_index == compared
                    exact_actions += int(
                        _compare_frame(
                            frame_index,
                            current,
                            expected[frame_index],
                            frames[frame_index],
                            seat,
                        )
                    )
                    compared += 1
                    current = {}
                elif label in {"TRACE", "RAW_MOVE", "RAW_BUILD", "RAW_TYPE"}:
                    # These high-volume lines are covered by the frame-zero
                    # trace test.  Consume them without retaining them so the
                    # long-trajectory test remains memory bounded.
                    continue
                else:
                    raise AssertionError(f"unknown parity dump line: {line[:120]}")
            stderr = process.stderr.read()
            returncode = process.wait(timeout=240)
        finally:
            if process.poll() is None:
                process.kill()
                process.wait(timeout=10)
        assert returncode == 0, stderr
        assert stderr == ""
        assert compared == len(frames)
        assert not current
        return compared, exact_actions


def test_all_64_aged_frames_match_memory_features_logps_and_actions(assets):
    frames = _aged_trajectory()
    expected = _expected_frames(assets.params, frames, seat=1, ensemble=1)

    finite_ages = set()
    for item in expected:
        values = np.asarray(item.memory.turns_since_seen)
        finite_ages.update(
            int(value)
            for value in np.unique(values)
            if value < M.NEVER_SEEN
        )
    assert set(range(16)).issubset(finite_ages)
    assert max(finite_ages) == 63
    assert bool(expected[-1].memory.known_castles[4, 4])
    assert bool(expected[-1].memory.enemy_general[5, 5])
    assert int(expected[-1].memory.last_owner[3, 3]) == W.OWNER_OPP
    assert int(expected[-1].memory.last_army[3, 3]) == 17

    compared, exact_actions = _stream_dump_and_compare(
        assets, frames, expected, seat=1, ensemble=1
    )
    print(
        "aged trajectory exact network-action agreement: "
        f"{exact_actions}/{compared}"
    )
    assert compared == 64
    assert exact_actions / compared >= 0.98


def test_all_eight_d4_views_match_on_aged_seat1_19x20_sequence(assets):
    frames = _aged_trajectory(frames=18)
    expected = _expected_frames(assets.params, frames, seat=1, ensemble=8)
    compared, exact_actions = _stream_dump_and_compare(
        assets, frames, expected, seat=1, ensemble=8
    )
    print(
        "aged D4 exact network-action agreement: "
        f"{exact_actions}/{compared}"
    )
    assert compared == 18
    assert int(expected[-1].memory.turns_since_seen[3, 3]) == 17
    assert exact_actions / compared >= 0.98


def test_cpp_production_decodes_and_emits_a_legal_build_action(assets, tmp_path):
    params = jax.tree.map(jnp.zeros_like, assets.params)
    params["type_mlp"]["out"]["b"] = jnp.asarray(
        [-20.0, 20.0, -20.0], dtype=jnp.float32
    )
    weights = tmp_path / "build-biased.bin"
    AE.save_actor_export(weights, params)

    height, width = 18, 21
    types = np.full((height, width), W.TYPE_MOUNTAIN, dtype=np.int32)
    owners = np.full((height, width), W.OWNER_NEUTRAL, dtype=np.int32)
    armies = np.zeros((height, width), dtype=np.int32)
    types[2, 2] = W.TYPE_PLAIN
    owners[2, 2] = W.OWNER_ME
    armies[2, 2] = 100
    frame = W.WireFrame(
        type_grid=jnp.asarray(types),
        owner_grid=jnp.asarray(owners),
        army_grid=jnp.asarray(armies),
        turn=jnp.int32(0),
        my_land=jnp.int32(1),
        my_army=jnp.int32(100),
        opp_land=jnp.int32(0),
        opp_army=jnp.int32(0),
    )
    inputs = F.actor_inputs(frame, M.init_from_frame(frame), seat=0)
    assert bool(inputs.build_mask[2, 2])
    assert not bool(inputs.move_mask8.any())

    run_sh = tmp_path / "run.sh"
    run_sh.write_text(
        "#!/usr/bin/env bash\nexec " + shlex.quote(str(assets.agent)) + "\n",
        encoding="utf-8",
    )
    workload = (B._encode_wire_frame(frame), B._encode_wire_frame(frame))
    report = B.benchmark_mode(
        run_sh,
        workload,
        height=height,
        width=width,
        ensemble=1,
        cpu_core=None,
        weights_path=weights,
        workload_kind="build-decode-probe",
        min_build_actions=1,
    )
    assert report["faults"] == []
    assert report["illegal_actions"] == 0
    assert report["action_counts"] == {"move": 0, "build": 2, "pass": 0}
    assert report["coverage"]["build_eligible_frames"] == 2
    assert report["passed"]


def test_benchmark_deathtouch_sidecar_observes_real_cpp_overrides(assets):
    workload = B.deathtouch_workload(height=18, width=21, frames=6)
    audit = B.parity_tactical_audit(
        assets.parity,
        assets.weights,
        workload,
        height=18,
        width=21,
        ensemble=1,
    )
    assert sum(audit.engaged) == 5
    assert sum(audit.overrode_fallback) >= 1
    assert all(action == (0, 2, 3, 3, 0) for action in audit.final_actions[1:])
