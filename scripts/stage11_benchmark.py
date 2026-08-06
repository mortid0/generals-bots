#!/usr/bin/env python3
"""Benchmark the complete Stage 11 stdio path on quiet and tactical workloads.

The quiet workload is generated once with two deterministic wire-only
expanders under the competition rules and remains the comparable 1200-frame
latency series.  A separate short deathtouch workload contains a remembered
enemy general, a forced local finish, and a legal build site.  The parity
binary audits the latter's C++ tactical metadata without adding diagnostics to
the production stdout protocol or contaminating measured response latency.

Timed samples include writing and flushing one observation, the C++ parser,
memory update, features, inference, tactical resolution, action formatting,
flushing, strict reply parsing, and the exactly-one-reply check. Workload
generation, parity audit, and process startup are reported separately.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import stat
import statistics
import subprocess
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import jax.numpy as jnp
import jax.random as jrandom
import numpy as np


REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from competition import arena_attestation as AA  # noqa: E402
from competition import protocol  # noqa: E402
from competition import submission_rehearsal as SR  # noqa: E402
from competition.submission_fidelity import (  # noqa: E402
    HarnessConfig,
    SubmissionHarness,
)
from generals.core import game  # noqa: E402
from generals.core.env import GeneralsEnv  # noqa: E402
from generals.core.grid import generate_grid  # noqa: E402
from generals.modifiers import build_castles as BC  # noqa: E402
from generals.modifiers import deathtouch as DT  # noqa: E402
from training import actor_export as AE  # noqa: E402
from training import deployment as D  # noqa: E402
from training import features as F  # noqa: E402
from training import memory as M  # noqa: E402
from training import wire as W  # noqa: E402


DEFAULT_AGENT = REPO_ROOT / "competition" / "agents" / "my_bot_cpp" / "run.sh"
_PASS = jnp.asarray([1, 0, 0, 0, 0], dtype=jnp.int32)
_DIRS = ((-1, 0), (1, 0), (0, -1), (0, 1))
_RAW_LATENCY_ENV = {
    # Production keeps the EMA guard enabled.  Benchmarking raises its entry
    # threshold above any viable arena response so the reported percentiles
    # measure every requested model member rather than guarded heuristic frames.
    "GENBOT_RUNTIME_DEADLINE_MS": "10000",
    "GENBOT_RUNTIME_ENTER_FRACTION": "0.95",
    "GENBOT_RUNTIME_RECOVERY_FRACTION": "0.05",
}


@dataclass(frozen=True)
class TacticalAudit:
    """Untimed C++ parity metadata for exactly one benchmark workload."""

    engaged: tuple[bool, ...]
    overrode_fallback: tuple[bool, ...]
    final_actions: tuple[tuple[int, int, int, int, int], ...]


def _positive_int(raw: str) -> int:
    value = int(raw)
    if value <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return value


def _expander_action(frame: W.WireFrame) -> jnp.ndarray:
    """The deterministic starter heuristic, expressed at the wire boundary."""
    types = np.asarray(frame.type_grid)
    owners = np.asarray(frame.owner_grid)
    armies = np.asarray(frame.army_grid)
    height, width = types.shape
    first = None
    best = None
    best_score = -1
    for row in range(height):
        for col in range(width):
            if owners[row, col] != W.OWNER_ME or armies[row, col] <= 1:
                continue
            source_army = int(armies[row, col])
            for direction, (dr, dc) in enumerate(_DIRS):
                dest_row, dest_col = row + dr, col + dc
                if not (0 <= dest_row < height and 0 <= dest_col < width):
                    continue
                if types[dest_row, dest_col] in (
                    W.TYPE_MOUNTAIN,
                    W.TYPE_STRUCTURE_IN_FOG,
                ):
                    continue
                action = (0, row, col, direction, 0)
                if first is None:
                    first = action
                if source_army <= int(armies[dest_row, dest_col]) + 1:
                    continue
                opponent = owners[dest_row, dest_col] == W.OWNER_OPP
                neutral = (
                    owners[dest_row, dest_col] == W.OWNER_NEUTRAL
                    and types[dest_row, dest_col]
                    not in (W.TYPE_FOG, W.TYPE_STRUCTURE_IN_FOG)
                )
                score = source_army * (10 if opponent or neutral else 1)
                score *= 2 if opponent else 1
                if score > best_score:
                    best_score = score
                    best = action
    selected = best if best is not None else first
    if selected is None:
        return _PASS
    return jnp.asarray(selected, dtype=jnp.int32)


def _initial_state(seed: int, height: int, width: int):
    env = GeneralsEnv(mode="competition", pool_size=1)
    grid = generate_grid(
        jrandom.PRNGKey(seed),
        grid_dims=(height, width),
        pad_to=env.pad_to,
        mountain_density_range=env.mountain_density_range,
        num_castles_range=env.num_castles_range,
        min_generals_distance=env.min_generals_distance,
        max_generals_distance=env.max_generals_distance,
        castle_val_range=env.castle_val_range,
    )
    grid = BC.strip_neutral_castles(grid)[:height, :width]
    return game.create_initial_state(
        grid.astype(jnp.int32), grid_dims=(height, width)
    )


def recorded_workload(
    *, seed: int, height: int, width: int, frames: int
) -> tuple[str, ...]:
    """Return contiguous engine-derived seat-0 wire frames."""
    state = _initial_state(seed, height, width)
    workload = []
    memory = [None, None]
    for index in range(frames):
        observations = [game.get_observation(state, seat) for seat in (0, 1)]
        wire = [W.encode_wire(observation) for observation in observations]
        workload.append(protocol.encode_observation(observations[0]))
        for seat in (0, 1):
            memory[seat] = (
                M.init_from_frame(wire[seat])
                if index == 0
                else M.update(memory[seat], wire[seat])
            )
        actions = jnp.stack([_expander_action(frame) for frame in wire])
        state, rewritten = BC.apply_build_actions(state, actions)
        state, info = DT.step(state, rewritten, 800)
        if bool(info.is_done):
            raise RuntimeError(
                "deterministic benchmark game ended before the requested "
                f"{frames} frames (winner={int(info.winner)}, turn={index + 1})"
            )
    return tuple(workload)


def _encode_wire_frame(frame: W.WireFrame) -> str:
    """Encode one already perspective-relative frame for the stdio harness."""

    lines = [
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
    ]
    for grid in (frame.type_grid, frame.owner_grid, frame.army_grid):
        lines.extend(
            " ".join(str(int(value)) for value in row)
            for row in np.asarray(grid)
        )
    return "\n".join(lines) + "\n"


def deathtouch_workload(
    *, height: int, width: int, frames: int = 6
) -> tuple[str, ...]:
    """Return a deterministic short workload that engages the resolver.

    Frame zero establishes memory immediately before deathtouch.  Subsequent
    open-loop frames reveal an enemy general one step beyond a stronger owned
    source, so the bounded resolver has a direct winning move. A separate
    high-army owned plain is build-legal on every frame, making build-mask
    eligibility explicit. Actual build decode is gated separately with a
    build-biased export through this benchmark's production-process path.
    """

    if height < 7 or width < 8:
        raise ValueError("deathtouch workload requires dimensions at least 7x8")
    if frames < 2:
        raise ValueError("deathtouch workload requires at least two frames")

    types = np.full((height, width), W.TYPE_FOG, dtype=np.int32)
    owners = np.full((height, width), W.OWNER_NEUTRAL, dtype=np.int32)
    armies = np.zeros((height, width), dtype=np.int32)
    general = (2, 2)
    finisher = (2, 3)
    enemy = (2, 4)
    build_site = (height - 3, width - 3)

    types[general] = W.TYPE_GENERAL
    owners[general] = W.OWNER_ME
    armies[general] = 3
    types[finisher] = W.TYPE_PLAIN
    owners[finisher] = W.OWNER_ME
    armies[finisher] = 7
    types[build_site] = W.TYPE_PLAIN
    owners[build_site] = W.OWNER_ME
    armies[build_site] = 200

    def frame(turn: int, reveal_enemy: bool) -> W.WireFrame:
        frame_types = types.copy()
        frame_owners = owners.copy()
        frame_armies = armies.copy()
        if reveal_enemy:
            frame_types[enemy] = W.TYPE_GENERAL
            frame_owners[enemy] = W.OWNER_OPP
            frame_armies[enemy] = 5
        return W.WireFrame(
            type_grid=jnp.asarray(frame_types),
            owner_grid=jnp.asarray(frame_owners),
            army_grid=jnp.asarray(frame_armies),
            turn=jnp.int32(turn),
            my_land=jnp.int32(3),
            my_army=jnp.int32(210),
            opp_land=jnp.int32(1),
            opp_army=jnp.int32(5),
        )

    wire = [frame(799, False)]
    wire.extend(frame(800 + index, True) for index in range(frames - 1))
    return tuple(_encode_wire_frame(item) for item in wire)


def parity_tactical_audit(
    parity: Path,
    weights: Path,
    workload: tuple[str, ...],
    *,
    height: int,
    width: int,
    ensemble: int,
) -> TacticalAudit:
    """Read tactical metadata for ``workload`` from the C++ parity target."""

    if not parity.is_file():
        raise FileNotFoundError(parity)
    payload = f"0 {height} {width}\n" + "".join(workload)
    environment = os.environ.copy()
    environment["GENBOT_D4_ENSEMBLE"] = str(ensemble)
    environment.pop("GENBOT_DISABLE_SIMD", None)
    environment.update(_RAW_LATENCY_ENV)
    result = subprocess.run(
        (parity, "dump", weights),
        input=payload,
        text=True,
        capture_output=True,
        timeout=120,
        env=environment,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"C++ tactical parity audit failed ({result.returncode}): "
            f"{result.stderr.strip()}"
        )

    engaged = []
    overrode = []
    final_actions = []
    for line in result.stdout.splitlines():
        fields = line.split()
        if not fields:
            continue
        if fields[0] == "TACTICAL_META":
            if len(fields) != 6:
                raise RuntimeError("malformed TACTICAL_META in parity output")
            engaged.append(bool(int(fields[1])))
            overrode.append(bool(int(fields[2])))
        elif fields[0] == "FINAL_ACTION":
            if len(fields) != 6:
                raise RuntimeError("malformed FINAL_ACTION in parity output")
            final_actions.append(tuple(int(value) for value in fields[1:]))

    expected = len(workload)
    if len(engaged) != expected or len(final_actions) != expected:
        raise RuntimeError(
            "parity audit frame count mismatch: "
            f"metadata={len(engaged)} actions={len(final_actions)} "
            f"expected={expected}"
        )
    return TacticalAudit(
        engaged=tuple(engaged),
        overrode_fallback=tuple(overrode),
        final_actions=tuple(final_actions),
    )


def _parse_wire_frame(payload: str, height: int, width: int) -> W.WireFrame:
    lines = payload.splitlines()
    if len(lines) != 1 + 3 * height:
        raise ValueError("benchmark workload contains a malformed frame")
    scalars = [int(value) for value in lines[0].split()]
    if len(scalars) != 5:
        raise ValueError("benchmark workload contains malformed scalars")

    def grid(offset: int) -> jnp.ndarray:
        rows = [
            [int(value) for value in line.split()]
            for line in lines[offset : offset + height]
        ]
        if any(len(row) != width for row in rows):
            raise ValueError("benchmark workload contains a malformed grid")
        return jnp.asarray(rows, dtype=jnp.int32)

    return W.WireFrame(
        type_grid=grid(1),
        owner_grid=grid(1 + height),
        army_grid=grid(1 + 2 * height),
        turn=jnp.int32(scalars[0]),
        my_land=jnp.int32(scalars[1]),
        my_army=jnp.int32(scalars[2]),
        opp_land=jnp.int32(scalars[3]),
        opp_army=jnp.int32(scalars[4]),
    )


def _wire_action_legal(action, inputs: F.ActorInputs) -> bool:
    kind, row, col, direction, split = action
    if kind == 1:
        return True
    if not (0 <= row < F.ACTOR_BOARD_SIZE and 0 <= col < F.ACTOR_BOARD_SIZE):
        return False
    if kind == 2:
        return bool(inputs.build_mask[row, col])
    if kind != 0 or not (0 <= direction < 4 and 0 <= split < 2):
        return False
    return bool(inputs.move_mask8[4 * split + direction, row, col])


@contextmanager
def _temporary_environments(
    values: dict[str, str], *, unset: tuple[str, ...] = ()
):
    names = set(values) | set(unset)
    previous = {name: os.environ.get(name) for name in names}
    for name in unset:
        os.environ.pop(name, None)
    os.environ.update(values)
    try:
        yield
    finally:
        for name, old_value in previous.items():
            if old_value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = old_value


@contextmanager
def _temporary_affinity(core: int | None):
    if core is None or not hasattr(os, "sched_getaffinity"):
        yield None
        return
    original = os.sched_getaffinity(0)
    if core not in original:
        raise ValueError(
            f"CPU core {core} is outside this process affinity {sorted(original)}"
        )
    os.sched_setaffinity(0, {core})
    try:
        yield core
    finally:
        os.sched_setaffinity(0, original)


def _percentile_ms(values_s: list[float], percentile: float) -> float:
    return float(np.percentile(np.asarray(values_s) * 1000.0, percentile))


def benchmark_mode(
    run_sh: Path,
    workload: tuple[str, ...],
    *,
    height: int,
    width: int,
    ensemble: int,
    cpu_core: int | None,
    weights_path: Path | None = None,
    workload_kind: str = "quiet",
    tactical_audit: TacticalAudit | None = None,
    min_tactical_engaged: int = 0,
    min_tactical_overrides: int = 0,
    min_build_actions: int = 0,
    expect_no_tactical: bool = False,
) -> dict[str, object]:
    config = HarnessConfig(
        first_deadline_s=10.0,
        later_deadline_s=0.150,
        fault_limit=50,
        extra_reply_grace_s=0.0,
    )
    latencies = []
    faults = []
    illegal_actions = 0
    parity_action_mismatches = 0
    action_counts = {"move": 0, "build": 0, "pass": 0}
    enemy_general_known_frames = 0
    python_engaged_frames = 0
    build_eligible_frames = 0
    memory = None
    if tactical_audit is not None and len(tactical_audit.engaged) != len(workload):
        raise ValueError("tactical audit must contain exactly one entry per frame")
    weights_value = "" if weights_path is None else str(weights_path.resolve())
    runtime_environment = {
        "GENBOT_D4_ENSEMBLE": str(ensemble),
        "GENBOT_ACTOR_WEIGHTS": weights_value,
        **_RAW_LATENCY_ENV,
    }
    with _temporary_environments(
        runtime_environment, unset=("GENBOT_DISABLE_SIMD",)
    ):
        # Affinity at fork is inherited by the child. Restore the benchmark
        # process immediately afterward so JAX and reporting are not pinned.
        process_started = time.monotonic()
        with _temporary_affinity(cpu_core):
            harness = SubmissionHarness(
                run_sh,
                player_id=0,
                height=height,
                width=width,
                config=config,
            )
        process_start_ms = (time.monotonic() - process_started) * 1000.0
        with harness:
            for index, frame_payload in enumerate(workload):
                outcome = harness.request(frame_payload)
                latencies.append(outcome.elapsed_s)
                frame = _parse_wire_frame(frame_payload, height, width)
                memory = (
                    M.init_from_frame(frame)
                    if index == 0
                    else M.update(memory, frame)
                )
                inputs = F.actor_inputs(frame, memory, seat=0)
                if not _wire_action_legal(outcome.action, inputs):
                    illegal_actions += 1
                kind_name = {0: "move", 1: "pass", 2: "build"}.get(
                    outcome.action[0]
                )
                if kind_name is not None:
                    action_counts[kind_name] += 1
                if bool(inputs.build_mask.any()):
                    build_eligible_frames += 1
                enemy_known = bool(memory.enemy_general.any())
                enemy_general_known_frames += int(enemy_known)
                # Engagement is not conditional on discovering the enemy
                # general: a visible opponent can threaten our known general.
                # Before turn 800 the ruleset makes engagement impossible.
                if int(frame.turn) >= DT.DEATHTOUCH_TURN:
                    decision = D.resolve_wire_tactical_action(
                        frame,
                        memory,
                        0,
                        jnp.asarray(outcome.action, dtype=jnp.int32),
                    )
                    python_engaged_frames += int(decision.engaged)
                if tactical_audit is not None and (
                    outcome.action != tactical_audit.final_actions[index]
                ):
                    parity_action_mismatches += 1
                if outcome.fault is not None:
                    faults.append(outcome.fault.value)
                if outcome.forfeited:
                    break

    first_ms = latencies[0] * 1000.0 if latencies else None
    steady = latencies[1:]
    metrics = None
    if steady:
        metrics = {
            "median_ms": statistics.median(steady) * 1000.0,
            "p95_ms": _percentile_ms(steady, 95),
            "p99_ms": _percentile_ms(steady, 99),
            "maximum_ms": max(steady) * 1000.0,
        }
    audited_engaged = (
        None if tactical_audit is None else sum(tactical_audit.engaged)
    )
    audited_overrides = (
        None
        if tactical_audit is None
        else sum(tactical_audit.overrode_fallback)
    )
    coverage_passed = bool(
        (not expect_no_tactical or python_engaged_frames == 0)
        and (
            min_tactical_engaged == 0
            or (
                audited_engaged is not None
                and audited_engaged >= min_tactical_engaged
            )
        )
        and (
            min_tactical_overrides == 0
            or (
                audited_overrides is not None
                and audited_overrides >= min_tactical_overrides
            )
        )
        and action_counts["build"] >= min_build_actions
        and parity_action_mismatches == 0
    )
    passed = bool(
        len(latencies) == len(workload)
        and not faults
        and illegal_actions == 0
        and metrics is not None
        and metrics["p99_ms"] <= 100.0
        and coverage_passed
    )
    return {
        "workload": workload_kind,
        "ensemble": ensemble,
        "process_start_ms": process_start_ms,
        "first_reply_ms": first_ms,
        "frames_completed": len(latencies),
        "faults": faults,
        "illegal_actions": illegal_actions,
        "action_counts": action_counts,
        "coverage": {
            "build_eligible_frames": build_eligible_frames,
            "enemy_general_known_frames": enemy_general_known_frames,
            "python_tactical_engaged_frames": python_engaged_frames,
            "cpp_tactical_engaged_frames": audited_engaged,
            "cpp_tactical_override_frames": audited_overrides,
            "parity_action_mismatches": parity_action_mismatches,
            "passed": coverage_passed,
        },
        "steady": metrics,
        "p99_target_ms": 100.0,
        "later_deadline_ms": 150.0,
        "runtime_guard": {
            "mode": "disabled-for-raw-model-latency",
            "environment": {
                **_RAW_LATENCY_ENV,
                "GENBOT_DISABLE_SIMD": "unset",
            },
        },
        "passed": passed,
    }


def _submission_content(run_sh: Path, weights: Path) -> dict[str, object]:
    """Hash the exact normalized files that Stage 12 will place in the ZIP."""

    members = []
    for name in SR.PRODUCTION_ALLOWLIST:
        path = weights if name == "weights.bin" else run_sh.parent / name
        info = path.lstat()
        if stat.S_ISLNK(info.st_mode) or not stat.S_ISREG(info.st_mode):
            raise ValueError(f"submission member is not a regular file: {path}")
        mode = 0o755 if name in SR.SCRIPT_MEMBERS else 0o644
        members.append(
            SR.MemberRecord(
                path=f"{SR.SUBMISSION_ROOT}/{name}",
                nbytes=info.st_size,
                sha256=SR.file_sha256(path),
                mode=mode,
            ).content_dict()
        )
    payload = json.dumps(
        members,
        allow_nan=False,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return {
        "content_manifest_sha256": hashlib.sha256(payload).hexdigest(),
        "members": members,
    }


def _attach_arena_attestation(report: dict[str, object]) -> dict[str, object]:
    """Bind strict current-runtime evidence into one benchmark report."""

    if type(report.get("passed")) is not bool:
        raise ValueError("benchmark report must carry a boolean passed value")
    observed = AA.attest_arena_runtime()
    # Round-trip through the strict serialized schema before retaining any
    # evidence. This recomputes requirements and every nested pass bit.
    validated = AA.ArenaRuntimeAttestation.from_dict(observed.to_dict())
    document = validated.to_dict()
    bound = dict(report)
    bound["arena_attestation"] = document
    bound["passed"] = report["passed"] and validated.passed
    return bound


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agent", type=Path, default=DEFAULT_AGENT)
    parser.add_argument("--seed", type=int, default=32)
    parser.add_argument("--height", type=_positive_int, default=18)
    parser.add_argument("--width", type=_positive_int, default=21)
    parser.add_argument("--frames", type=_positive_int, default=1200)
    parser.add_argument("--coverage-frames", type=_positive_int, default=6)
    parser.add_argument(
        "--ensemble",
        choices=("one", "two", "four", "eight", "both", "all"),
        default="eight",
    )
    parser.add_argument("--cpu-core", type=int)
    parser.add_argument(
        "--weights",
        type=Path,
        help="validated actor export (default: weights.bin beside run.sh)",
    )
    parser.add_argument(
        "--skip-build", action="store_true", help="do not invoke sibling build.sh"
    )
    parser.add_argument(
        "--compiler",
        default=os.environ.get("CXX", "g++"),
        help="C++ compiler executable used for the recorded clean build",
    )
    return parser


def main(argv=None) -> int:
    args = _parser().parse_args(argv)
    run_sh = args.agent.resolve()
    if not run_sh.is_file():
        raise FileNotFoundError(run_sh)
    weights = (
        args.weights.resolve()
        if args.weights is not None
        else run_sh.parent / "weights.bin"
    )
    exported = AE.load_actor_export(weights)
    compiler = SR.compiler_provenance(
        args.compiler, required_substring="12.2"
    )
    build_compiler = compiler.resolved_path or args.compiler
    build = run_sh.parent / "build.sh"
    build_performed = not args.skip_build and build.is_file()
    if build_performed:
        build_environment = os.environ.copy()
        build_environment["CXX"] = build_compiler
        subprocess.run(
            ["bash", str(build)],
            cwd=build.parent,
            env=build_environment,
            check=True,
        )
        subprocess.run(
            ["bash", str(build), "parity"],
            cwd=build.parent,
            env=build_environment,
            check=True,
        )
    parity = run_sh.parent / "parity"
    submission_content = _submission_content(run_sh, weights)
    built_artifacts = {
        "agent": {
            "path": str(run_sh.parent / "agent"),
            "sha256": SR.file_sha256(run_sh.parent / "agent"),
        },
        "parity": {
            "path": str(parity),
            "sha256": SR.file_sha256(parity),
        },
    }

    started = time.monotonic()
    workload = recorded_workload(
        seed=args.seed,
        height=args.height,
        width=args.width,
        frames=args.frames,
    )
    tactical_workload = deathtouch_workload(
        height=args.height,
        width=args.width,
        frames=args.coverage_frames,
    )
    generation_s = time.monotonic() - started
    requested_modes = {
        "one": (1,),
        "two": (2,),
        "four": (4,),
        "eight": (8,),
        "both": (1, 8),
        "all": (1, 2, 4, 8),
    }[args.ensemble]
    modes = []
    tactical_modes = []
    for ensemble in requested_modes:
        modes.append(
            benchmark_mode(
                run_sh,
                workload,
                height=args.height,
                width=args.width,
                ensemble=ensemble,
                cpu_core=args.cpu_core,
                weights_path=weights,
                workload_kind="quiet-recorded",
                expect_no_tactical=True,
            )
        )
        audit = parity_tactical_audit(
            parity,
            weights,
            tactical_workload,
            height=args.height,
            width=args.width,
            ensemble=ensemble,
        )
        tactical_modes.append(
            benchmark_mode(
                run_sh,
                tactical_workload,
                height=args.height,
                width=args.width,
                ensemble=ensemble,
                cpu_core=args.cpu_core,
                weights_path=weights,
                workload_kind="deathtouch-coverage",
                tactical_audit=audit,
                min_tactical_engaged=1,
                min_tactical_overrides=1,
            )
        )
    report = _attach_arena_attestation(
        {
            "format": "generals-bots.stage11-benchmark",
            "format_version": 3,
            "agent": run_sh.name,
            "compiler": compiler.to_dict(),
            "build_performed": build_performed,
            "cpu_core": args.cpu_core,
            "dimensions": [args.height, args.width],
            "frames": len(workload),
            "coverage_frames": len(tactical_workload),
            "weights": {"path": str(weights), "sha256": exported.sha256},
            "submission_content": submission_content,
            "built_artifacts": built_artifacts,
            "seed": args.seed,
            "workload_generation_s": generation_s,
            "modes": modes,
            "coverage_modes": tactical_modes,
            "passed": all(mode["passed"] for mode in (*modes, *tactical_modes)),
        }
    )
    if _submission_content(run_sh, weights) != submission_content:
        raise RuntimeError("submission content changed during benchmark")
    if any(
        SR.file_sha256(Path(artifact["path"])) != artifact["sha256"]
        for artifact in built_artifacts.values()
    ):
        raise RuntimeError("built benchmark artifact changed during benchmark")
    if (
        compiler.resolved_path is not None
        and compiler.executable_sha256 is not None
        and SR.file_sha256(compiler.resolved_path) != compiler.executable_sha256
    ):
        raise RuntimeError("compiler executable changed during benchmark")
    print(json.dumps(report, allow_nan=False, separators=(",", ":"), sort_keys=True))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, RuntimeError, TypeError, ValueError) as error:
        print(f"stage11_benchmark: {error}", file=sys.stderr)
        raise SystemExit(1) from error
