"""Executable Stage 11 parity tests for the self-contained C++ actor.

The tests deliberately compile from a clean source-only copy.  The parity
binary then exposes the same wire observations consumed by the production
binary, allowing the Python contracts to remain the executable oracle for
memory, features, inference, policy selection, D4 ensembling, and tactics.
"""

from __future__ import annotations

import os
import shutil
import subprocess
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
from training import wire as W


ROOT = Path(__file__).resolve().parents[1]
CPP_SOURCE = ROOT / "competition" / "agents" / "my_bot_cpp"
MEMORY_GOLDEN = ROOT / "tests" / "goldens" / "stage1_memory_v1.txt"
CANVAS = F.ACTOR_BOARD_SIZE

# Frozen after measuring g++ 13.3.0 -O3 against jaxlib's CPU backend with all
# 56 tensors perturbed away from zero-init special cases.  The observed maxima
# were 5.97e-8 (features), 9.54e-7 (traces), 7.16e-7 (heads), and 7.16e-7
# (log-probabilities).  These are absolute float32 bounds, not print bounds.
FEATURE_ATOL = 3.0e-7
TRACE_ATOL = 5.0e-6
HEAD_ATOL = 3.0e-6
LOGP_ATOL = 3.0e-6


@dataclass(frozen=True)
class CppBuild:
    directory: Path
    agent: Path
    parity: Path


@dataclass(frozen=True)
class DumpFrame:
    turn: int
    values: dict[str, np.ndarray]
    network_action: np.ndarray
    tactical_meta: np.ndarray
    tactical_action: np.ndarray
    final_action: np.ndarray


@pytest.fixture(scope="module")
def actor_params():
    initialized = N.init_actor(jrandom.PRNGKey(20260805))
    leaves, definition = jax.tree_util.tree_flatten(initialized)
    assert len(leaves) == len(N.named_parameters(initialized)) == 56
    keys = jrandom.split(jrandom.PRNGKey(110011), len(leaves))
    perturbed = [
        tensor
        + jrandom.normal(key, tensor.shape, dtype=jnp.float32)
        * jnp.float32(0.002)
        + jnp.float32((index + 1) * 1.0e-6)
        for index, (key, tensor) in enumerate(zip(keys, leaves, strict=True))
    ]
    params = jax.tree_util.tree_unflatten(definition, perturbed)
    for original, changed in zip(leaves, jax.tree.leaves(params), strict=True):
        assert bool(jnp.any(original != changed))
    return jax.block_until_ready(params)


@pytest.fixture(scope="module")
def weights(tmp_path_factory, actor_params) -> Path:
    path = tmp_path_factory.mktemp("stage11-weights") / "actor.bin"
    AE.save_actor_export(path, actor_params)
    return path


@pytest.fixture(scope="module")
def cpp_build(tmp_path_factory) -> CppBuild:
    """Compile both targets from a copy containing C++ sources only."""

    directory = tmp_path_factory.mktemp("stage11-cpp") / "my_bot_cpp"
    directory.mkdir()
    copied = []
    for source in sorted(CPP_SOURCE.iterdir()):
        if source.suffix in {".cpp", ".hpp"}:
            shutil.copy2(source, directory / source.name)
            copied.append(source.name)
    assert copied
    assert not tuple(directory.glob("*.py"))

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
            timeout=120,
            check=False,
        )
        assert result.returncode == 0, result.stderr
        assert result.stderr == ""
        binaries[name] = directory / name
    return CppBuild(directory, binaries["agent"], binaries["parity"])


def _frame(height: int, width: int, *, turn: int = 0) -> W.WireFrame:
    """Create a deterministic legal, asymmetric, feature-rich wire frame."""

    types = np.full((height, width), W.TYPE_PLAIN, dtype=np.int32)
    owners = np.full((height, width), W.OWNER_NEUTRAL, dtype=np.int32)
    armies = np.zeros((height, width), dtype=np.int32)

    mountain = np.fromfunction(
        lambda row, col: (row * 7 + col * 11 + 3) % 31 == 0,
        (height, width),
        dtype=int,
    )
    types[mountain] = W.TYPE_MOUNTAIN

    # Clear an asymmetric collection of known strategic cells.
    strategic = (
        (1, 1),
        (1, 2),
        (1, 3),
        (2, 1),
        (height - 2, width - 2),
        (height - 2, width - 3),
        (height // 2, width // 2),
    )
    for row, col in strategic:
        types[row, col] = W.TYPE_PLAIN

    types[1, 1] = W.TYPE_GENERAL
    owners[1, 1] = W.OWNER_ME
    armies[1, 1] = 37
    owners[1, 2] = W.OWNER_ME
    armies[1, 2] = 2
    owners[1, 3] = W.OWNER_ME
    armies[1, 3] = 80
    types[2, 1] = W.TYPE_CASTLE
    owners[2, 1] = W.OWNER_ME
    armies[2, 1] = 9

    types[height - 2, width - 2] = W.TYPE_GENERAL
    owners[height - 2, width - 2] = W.OWNER_OPP
    armies[height - 2, width - 2] = 13
    owners[height - 2, width - 3] = W.OWNER_OPP
    armies[height - 2, width - 3] = 6

    # A visible enemy threat and fog/silhouette make the nonlinear channels
    # sensitive without engaging the bounded tactical override before turn 800.
    owners[height // 2, width // 2] = W.OWNER_OPP
    armies[height // 2, width // 2] = 4
    types[0, width - 1] = W.TYPE_FOG
    types[height - 1, 0] = W.TYPE_STRUCTURE_IN_FOG
    owners[0, width - 1] = W.OWNER_NEUTRAL
    owners[height - 1, 0] = W.OWNER_NEUTRAL

    my_land = int(np.count_nonzero(owners == W.OWNER_ME))
    opp_land = int(np.count_nonzero(owners == W.OWNER_OPP))
    my_army = int(armies[owners == W.OWNER_ME].sum())
    opp_army = int(armies[owners == W.OWNER_OPP].sum())
    return W.WireFrame(
        type_grid=jnp.asarray(types),
        owner_grid=jnp.asarray(owners),
        army_grid=jnp.asarray(armies),
        turn=jnp.int32(turn),
        my_land=jnp.int32(my_land),
        my_army=jnp.int32(my_army),
        opp_land=jnp.int32(opp_land),
        opp_army=jnp.int32(opp_army),
    )


def _contact_frames(height: int = 18, width: int = 21):
    base = _frame(height, width)
    initial_types = np.asarray(base.type_grid).copy()
    initial_owners = np.asarray(base.owner_grid).copy()
    initial_armies = np.asarray(base.army_grid).copy()

    # Relocate the unique generals.  The enemy general is hidden at frame 0,
    # then revealed one step beyond an owned attacking cell at deathtouch.
    initial_types[1, 1] = W.TYPE_PLAIN
    initial_types[height - 2, width - 2] = W.TYPE_PLAIN
    initial_owners[height - 2, width - 2] = W.OWNER_NEUTRAL
    initial_armies[height - 2, width - 2] = 0
    initial_types[4, 5] = W.TYPE_GENERAL
    initial_owners[4, 5] = W.OWNER_ME
    initial_armies[4, 5] = 7
    initial_types[4, 6] = W.TYPE_PLAIN
    initial_owners[4, 6] = W.OWNER_ME
    initial_armies[4, 6] = 2
    initial_types[4, 7] = W.TYPE_FOG
    initial_owners[4, 7] = W.OWNER_NEUTRAL
    initial_armies[4, 7] = 0
    initial = base._replace(
        type_grid=jnp.asarray(initial_types),
        owner_grid=jnp.asarray(initial_owners),
        army_grid=jnp.asarray(initial_armies),
        my_land=jnp.int32(np.count_nonzero(initial_owners == W.OWNER_ME)),
        my_army=jnp.int32(initial_armies[initial_owners == W.OWNER_ME].sum()),
        opp_land=jnp.int32(np.count_nonzero(initial_owners == W.OWNER_OPP)),
        opp_army=jnp.int32(initial_armies[initial_owners == W.OWNER_OPP].sum()),
    )

    types = initial_types.copy()
    owners = initial_owners.copy()
    armies = initial_armies.copy()
    types[4, 7] = W.TYPE_GENERAL
    owners[4, 7] = W.OWNER_OPP
    armies[4, 7] = 50
    contact = initial._replace(
        type_grid=jnp.asarray(types),
        owner_grid=jnp.asarray(owners),
        army_grid=jnp.asarray(armies),
        turn=jnp.int32(800),
        my_land=jnp.int32(np.count_nonzero(owners == W.OWNER_ME)),
        my_army=jnp.int32(armies[owners == W.OWNER_ME].sum()),
        opp_land=jnp.int32(np.count_nonzero(owners == W.OWNER_OPP)),
        opp_army=jnp.int32(armies[owners == W.OWNER_OPP].sum()),
    )
    return initial, contact


def _rows(grid: np.ndarray) -> list[str]:
    return [" ".join(str(int(value)) for value in row) for row in grid]


def _wire_input(seat: int, frames: tuple[W.WireFrame, ...]) -> str:
    height, width = frames[0].type_grid.shape
    lines = [f"{seat} {height} {width}"]
    for frame in frames:
        assert frame.type_grid.shape == (height, width)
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


def _parse_dump(stdout: str) -> tuple[DumpFrame, ...]:
    frames = []
    current: dict[str, object] | None = None
    for line in stdout.splitlines():
        fields = line.split()
        if fields[0] == "BEGIN_FRAME":
            assert current is None and fields[2] == "TURN"
            current = {"index": int(fields[1]), "turn": int(fields[3]), "values": {}}
            continue
        assert current is not None, line
        values = current["values"]
        assert isinstance(values, dict)
        label = fields[0]
        if label == "MEMORY":
            values[f"MEMORY {fields[1]}"] = np.asarray(fields[2:], dtype=np.int32)
        elif label == "PLANE":
            values[f"PLANE {fields[2]}"] = np.asarray(fields[3:], dtype=np.float32)
        elif label == "SCALAR":
            values[f"SCALAR {fields[2]}"] = np.asarray([fields[3]], dtype=np.float32)
        elif label == "MOVE_MASK":
            values[f"MOVE_MASK {fields[1]}"] = np.asarray(fields[2:], dtype=np.int8)
        elif label == "TRACE":
            values[f"TRACE {fields[1]}"] = np.asarray(fields[2:], dtype=np.float32)
        elif label in {
            "ACTIVE",
            "BUILD_MASK",
            "RAW_MOVE",
            "RAW_BUILD",
            "RAW_TYPE",
            "LOGP_MOVE",
            "LOGP_BUILD",
            "LOGP_TYPE",
        }:
            dtype = np.int8 if label in {"ACTIVE", "BUILD_MASK"} else np.float32
            values[label] = np.asarray(fields[1:], dtype=dtype)
        elif label in {"NETWORK_ACTION", "TACTICAL_ACTION", "FINAL_ACTION"}:
            current[label.lower()] = np.asarray(fields[1:], dtype=np.int32)
        elif label == "TACTICAL_META":
            current["tactical_meta"] = np.asarray(fields[1:], dtype=np.int32)
        elif label == "END_FRAME":
            assert int(fields[1]) == current["index"]
            frames.append(
                DumpFrame(
                    turn=int(current["turn"]),
                    values=values,
                    network_action=np.asarray(current["network_action"]),
                    tactical_meta=np.asarray(current["tactical_meta"]),
                    tactical_action=np.asarray(current["tactical_action"]),
                    final_action=np.asarray(current["final_action"]),
                )
            )
            current = None
        else:
            raise AssertionError(f"unknown parity dump line: {line}")
    assert current is None
    return tuple(frames)


def _run_dump(
    cpp_build: CppBuild,
    weights: Path,
    seat: int,
    frames: tuple[W.WireFrame, ...],
    *,
    ensemble: int = 1,
    disable_simd: bool = False,
) -> tuple[DumpFrame, ...]:
    environment = os.environ.copy()
    environment["GENBOT_D4_ENSEMBLE"] = str(ensemble)
    environment.pop("GENBOT_DISABLE_SIMD", None)
    environment.update(B._RAW_LATENCY_ENV)
    if disable_simd:
        environment["GENBOT_DISABLE_SIMD"] = "1"
    result = subprocess.run(
        (cpp_build.parity, "dump", weights),
        input=_wire_input(seat, frames),
        text=True,
        capture_output=True,
        timeout=120,
        env=environment,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stderr == ""
    parsed = _parse_dump(result.stdout)
    assert len(parsed) == len(frames)
    return parsed


def _model_trace(params, inputs):
    scalar_embedding = N._scalar_embedding(params["scalar_mlp"], inputs.scalars)
    trunk = jax.nn.relu(N._conv(params["stem"], inputs.planes))
    traces = {"scalar_embedding": scalar_embedding, "stem": trunk}
    for block_index, block in enumerate(params["blocks"]):
        hidden = N._conv(block["conv1"], trunk, dilation=N.DILATIONS[block_index])
        hidden = jax.nn.relu(N._film(block["film"], scalar_embedding, hidden))
        branch = N._conv(block["conv2"], hidden, dilation=N.DILATIONS[block_index])
        trunk = jax.nn.relu(trunk + branch)
        if "pool" in block:
            pooled = N._masked_pool_stats(trunk, inputs.active)
            trunk = trunk + N._linear(block["pool"], pooled)[:, None, None]
        traces[f"block_{block_index}"] = trunk

    outputs = N.actor_forward(params, inputs)
    summaries = N._masked_summaries(
        outputs.move_logits,
        outputs.build_logits,
        inputs.move_mask8 & inputs.active[None],
        inputs.build_mask & inputs.active,
    )
    type_input = jnp.concatenate(
        [N._masked_pool_stats(trunk, inputs.active), scalar_embedding, summaries]
    )
    traces["type_hidden"] = jax.nn.relu(
        N._linear(params["type_mlp"]["hidden"], type_input)
    )
    return traces, outputs


def _assert_float_parity(label, actual, expected, atol):
    actual = np.asarray(actual, dtype=np.float32).reshape(-1)
    expected = np.asarray(expected, dtype=np.float32).reshape(-1)
    assert actual.shape == expected.shape, (label, actual.shape, expected.shape)
    assert not np.isnan(actual).any(), f"{label} contains NaN"
    assert not np.isposinf(actual).any(), f"{label} contains +inf"
    np.testing.assert_array_equal(np.isneginf(actual), np.isneginf(expected))
    finite = np.isfinite(expected)
    delta = np.abs(actual[finite] - expected[finite])
    maximum = float(delta.max(initial=0.0))
    assert maximum <= atol, f"{label} max_abs={maximum:.9g} > {atol:.9g}"


def _memory_and_inputs(frames, seat):
    memory = None
    results = []
    for index, frame in enumerate(frames):
        memory = M.init_from_frame(frame) if index == 0 else M.update(memory, frame)
        results.append((memory, F.actor_inputs(frame, memory, seat)))
    return tuple(results)


def _python_ensemble(params, inputs, symmetries=range(S.NUM_SYMS)):
    type_logp = []
    move_logp = []
    build_logp = []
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


def _action_is_legal(action, inputs) -> bool:
    decoded = P.decode_action(jnp.asarray(action), CANVAS, CANVAS)
    if not bool(decoded.valid):
        return False
    kind, row, col, direction, split = (int(value) for value in action)
    if kind == P.ENGINE_KIND_PASS:
        return True
    if kind == P.ENGINE_KIND_BUILD:
        return bool(inputs.build_mask[row, col])
    return bool(inputs.move_mask8[4 * split + direction, row, col])


def test_clean_cpp17_build_has_no_framework_runtime_dependency(cpp_build):
    ldd = shutil.which("ldd")
    if ldd is None:
        pytest.skip("ldd is unavailable; cannot inspect the C++ runtime closure")
    forbidden = ("python", "jax", "cuda", "onnx", "tensorflow")
    for binary in (cpp_build.agent, cpp_build.parity):
        result = subprocess.run(
            (ldd, binary),
            text=True,
            capture_output=True,
            timeout=10,
            check=False,
        )
        assert result.returncode == 0, result.stderr
        closure = result.stdout.lower()
        assert not any(name in closure for name in forbidden), closure


def test_stage1_memory_golden_includes_competition_contact(cpp_build):
    fixture = MEMORY_GOLDEN.read_text()
    assert "SCENARIO_COUNT 6" in fixture
    assert "SCENARIO competition_contact_18x21 18 21 123" in fixture
    result = subprocess.run(
        (cpp_build.parity, "memory-golden", MEMORY_GOLDEN),
        text=True,
        capture_output=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stderr == ""
    assert result.stdout == "MEMORY_GOLDEN_OK scenarios 6 steps 180\n"


@pytest.mark.parametrize(
    ("height", "width", "seat"),
    tuple(
        (height, width, (height + width) % 2)
        for height in range(18, 22)
        for width in range(18, 22)
    ),
)
def test_python_cpp_features_heads_logps_and_actions_on_competition_rectangles(
    cpp_build, weights, actor_params, height, width, seat
):
    frame = _frame(height, width)
    observed = _run_dump(cpp_build, weights, seat, (frame,))[0]
    memory, inputs = _memory_and_inputs((frame,), seat)[0]
    traces, outputs = _model_trace(actor_params, inputs)
    distribution = P.make_dist(outputs, inputs.move_mask8, inputs.build_mask)
    network_action = np.asarray(P.greedy(distribution), dtype=np.int32)
    tactical = D.resolve_wire_tactical_action(
        frame, memory, seat, jnp.asarray(network_action)
    )

    for name in M.MemoryState._fields:
        np.testing.assert_array_equal(
            observed.values[f"MEMORY {name}"],
            np.asarray(getattr(F.pad_memory_state(memory), name)).reshape(-1),
        )
    for channel, name in enumerate(F.CHANNELS):
        _assert_float_parity(
            f"plane {name}",
            observed.values[f"PLANE {name}"],
            inputs.planes[channel],
            FEATURE_ATOL,
        )
    for scalar, name in enumerate(F.SCALARS):
        _assert_float_parity(
            f"scalar {name}",
            observed.values[f"SCALAR {name}"],
            inputs.scalars[scalar],
            FEATURE_ATOL,
        )
    np.testing.assert_array_equal(observed.values["ACTIVE"], inputs.active.reshape(-1))
    np.testing.assert_array_equal(
        observed.values["BUILD_MASK"], inputs.build_mask.reshape(-1)
    )
    for channel in range(P.NUM_MOVE_CHANNELS):
        np.testing.assert_array_equal(
            observed.values[f"MOVE_MASK {channel}"],
            inputs.move_mask8[channel].reshape(-1),
        )

    for name, expected in traces.items():
        _assert_float_parity(
            f"trace {name}", observed.values[f"TRACE {name}"], expected, TRACE_ATOL
        )
    _assert_float_parity("raw move", observed.values["RAW_MOVE"], outputs.move_logits, HEAD_ATOL)
    _assert_float_parity("raw build", observed.values["RAW_BUILD"], outputs.build_logits, HEAD_ATOL)
    _assert_float_parity("raw type", observed.values["RAW_TYPE"], outputs.type_logits, HEAD_ATOL)
    _assert_float_parity("move logp", observed.values["LOGP_MOVE"], distribution.move_site_logp, LOGP_ATOL)
    _assert_float_parity("build logp", observed.values["LOGP_BUILD"], distribution.build_site_logp, LOGP_ATOL)
    _assert_float_parity("type logp", observed.values["LOGP_TYPE"], distribution.type_logp, LOGP_ATOL)
    np.testing.assert_array_equal(observed.network_action, network_action)
    np.testing.assert_array_equal(observed.tactical_action, tactical.action)
    np.testing.assert_array_equal(observed.final_action, tactical.action)
    np.testing.assert_array_equal(
        observed.tactical_meta,
        np.asarray(
            [
                tactical.engaged,
                tactical.overrode_fallback,
                tactical.worst_outcome,
                tactical.own_candidate_count,
                tactical.opponent_candidate_count,
            ],
            dtype=np.int32,
        ),
    )
    assert _action_is_legal(observed.network_action, inputs)
    assert _action_is_legal(observed.final_action, inputs)


def test_all_eight_d4_views_are_averaged_after_inverse_transform(
    cpp_build, weights, actor_params
):
    frame = _frame(18, 21)
    observed = _run_dump(cpp_build, weights, 0, (frame,), ensemble=8)[0]
    _, inputs = _memory_and_inputs((frame,), 0)[0]
    distribution = _python_ensemble(actor_params, inputs)
    expected_action = np.asarray(P.greedy(distribution), dtype=np.int32)

    _assert_float_parity("D4 move logp", observed.values["LOGP_MOVE"], distribution.move_site_logp, LOGP_ATOL)
    _assert_float_parity("D4 build logp", observed.values["LOGP_BUILD"], distribution.build_site_logp, LOGP_ATOL)
    _assert_float_parity("D4 type logp", observed.values["LOGP_TYPE"], distribution.type_logp, LOGP_ATOL)
    np.testing.assert_array_equal(observed.network_action, expected_action)
    assert _action_is_legal(observed.final_action, inputs)


def test_portable_convolution_matches_runtime_dispatched_avx2(cpp_build, weights):
    frame = _frame(20, 19)
    simd = _run_dump(cpp_build, weights, 1, (frame,))[0]
    portable = _run_dump(
        cpp_build, weights, 1, (frame,), disable_simd=True
    )[0]

    for label, simd_values in simd.values.items():
        if label.startswith(("TRACE ", "RAW_", "LOGP_")):
            tolerance = TRACE_ATOL if label.startswith("TRACE ") else LOGP_ATOL
            _assert_float_parity(
                f"portable {label}", portable.values[label], simd_values, tolerance
            )
    np.testing.assert_array_equal(portable.network_action, simd.network_action)
    np.testing.assert_array_equal(portable.tactical_action, simd.tactical_action)
    np.testing.assert_array_equal(portable.final_action, simd.final_action)


@pytest.mark.parametrize(
    ("ensemble", "symmetries"),
    ((2, (0, 4)), (4, (0, 1, 2, 3))),
)
def test_partial_d4_modes_use_declared_nested_subgroups(
    cpp_build, weights, actor_params, ensemble, symmetries
):
    frame = _frame(21, 19)
    observed = _run_dump(cpp_build, weights, 1, (frame,), ensemble=ensemble)[0]
    _, inputs = _memory_and_inputs((frame,), 1)[0]
    distribution = _python_ensemble(actor_params, inputs, symmetries)

    _assert_float_parity(
        f"D4-{ensemble} move logp",
        observed.values["LOGP_MOVE"],
        distribution.move_site_logp,
        LOGP_ATOL,
    )
    _assert_float_parity(
        f"D4-{ensemble} build logp",
        observed.values["LOGP_BUILD"],
        distribution.build_site_logp,
        LOGP_ATOL,
    )
    _assert_float_parity(
        f"D4-{ensemble} type logp",
        observed.values["LOGP_TYPE"],
        distribution.type_logp,
        LOGP_ATOL,
    )
    np.testing.assert_array_equal(
        observed.network_action,
        np.asarray(P.greedy(distribution), dtype=np.int32),
    )


def test_tactical_selftest_and_known_deathtouch_override_match_python(
    cpp_build, weights, actor_params
):
    selftest = subprocess.run(
        (cpp_build.parity, "tactical-selftest"),
        text=True,
        capture_output=True,
        timeout=10,
        check=False,
    )
    assert selftest.returncode == 0, selftest.stderr
    assert selftest.stdout == "TACTICAL_SELFTEST_OK mutual_capture draw\n"
    assert selftest.stderr == ""

    frames = _contact_frames()
    observed = _run_dump(cpp_build, weights, 0, frames)
    expected = _memory_and_inputs(frames, 0)
    memory, inputs = expected[-1]
    outputs = N.actor_forward(actor_params, inputs)
    distribution = P.make_dist(outputs, inputs.move_mask8, inputs.build_mask)
    fallback = P.greedy(distribution)
    decision = D.resolve_wire_tactical_action(frames[-1], memory, 0, fallback)

    np.testing.assert_array_equal(observed[-1].tactical_action, decision.action)
    np.testing.assert_array_equal(observed[-1].final_action, decision.action)
    np.testing.assert_array_equal(
        observed[-1].tactical_meta,
        np.asarray(
            [
                decision.engaged,
                decision.overrode_fallback,
                decision.worst_outcome,
                decision.own_candidate_count,
                decision.opponent_candidate_count,
            ],
            dtype=np.int32,
        ),
    )
    assert _action_is_legal(observed[-1].final_action, inputs)


def test_valid_loader_and_corrupt_export_fail_closed_to_legal_protocol_action(
    cpp_build, weights, tmp_path
):
    frame = _frame(18, 21)
    valid = subprocess.run(
        (cpp_build.parity, "dump", weights),
        input=_wire_input(0, (frame,)),
        text=True,
        capture_output=True,
        timeout=30,
        check=False,
    )
    assert valid.returncode == 0, valid.stderr
    assert "BEGIN_FRAME 0 TURN 0" in valid.stdout

    corrupted = tmp_path / "corrupted.bin"
    payload = bytearray(weights.read_bytes())
    payload[-1] ^= 1
    corrupted.write_bytes(payload)
    rejected = subprocess.run(
        (cpp_build.parity, "dump", corrupted),
        input="0 18 21\n",
        text=True,
        capture_output=True,
        timeout=10,
        check=False,
    )
    assert rejected.returncode == 2
    assert rejected.stdout == ""
    assert "SHA-256 mismatch" in rejected.stderr

    environment = os.environ.copy()
    environment["GENBOT_ACTOR_WEIGHTS"] = str(corrupted)
    fallback = subprocess.run(
        (cpp_build.agent,),
        input=_wire_input(0, (frame,)),
        text=True,
        capture_output=True,
        timeout=10,
        env=environment,
        check=False,
    )
    assert fallback.returncode == 0, fallback.stderr
    output_lines = fallback.stdout.splitlines()
    assert len(output_lines) == 1
    action = np.asarray([int(value) for value in output_lines[0].split()])
    assert action.shape == (5,)
    memory = M.init_from_frame(frame)
    inputs = F.actor_inputs(frame, memory, 0)
    assert _action_is_legal(action, inputs)
    assert "actor disabled; legal heuristic fallback" in fallback.stderr


def test_production_parser_emits_exactly_one_action_or_fails_without_stdout(
    cpp_build, weights
):
    frame = _frame(18, 21)
    environment = os.environ.copy()
    environment["GENBOT_ACTOR_WEIGHTS"] = str(weights)
    valid = subprocess.run(
        (cpp_build.agent,),
        input=_wire_input(0, (frame,)),
        text=True,
        capture_output=True,
        timeout=20,
        env=environment,
        check=False,
    )
    assert valid.returncode == 0, valid.stderr
    assert valid.stderr == ""
    assert len(valid.stdout.splitlines()) == 1
    action = np.asarray([int(value) for value in valid.stdout.split()])
    assert action.shape == (5,)
    inputs = F.actor_inputs(frame, M.init_from_frame(frame), 0)
    assert _action_is_legal(action, inputs)

    malformed_handshake = subprocess.run(
        (cpp_build.agent,),
        input="0 18\n",
        text=True,
        capture_output=True,
        timeout=10,
        env=environment,
        check=False,
    )
    assert malformed_handshake.returncode == 2
    assert malformed_handshake.stdout == ""
    assert "malformed handshake" in malformed_handshake.stderr

    incomplete_frame = subprocess.run(
        (cpp_build.agent,),
        input="0 18 21\n0 1 1 1 1\n",
        text=True,
        capture_output=True,
        timeout=10,
        env=environment,
        check=False,
    )
    assert incomplete_frame.returncode == 0
    assert incomplete_frame.stdout == "1 0 0 0 0\n"
    assert "malformed or incomplete observation frame" in incomplete_frame.stderr
