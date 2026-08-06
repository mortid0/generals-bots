"""Contract tests for the full-path Stage 11 latency benchmark."""

from __future__ import annotations

import shlex
import subprocess
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace

import jax.numpy as jnp
import pytest

from competition import arena_attestation as AA
from scripts import stage11_benchmark as B
from training import memory as M
from training import wire as W


ROOT = Path(__file__).resolve().parents[1]


def _arena_attestation(*, passed: bool = True) -> AA.ArenaRuntimeAttestation:
    gib = 1024 * 1024 * 1024
    probes = AA.ArenaProbeSet(
        affinity_cpus=(lambda: (3,)) if passed else (lambda: (3, 4)),
        memory_limits=lambda: AA.MemoryLimitProbe(
            cgroup_version=2,
            cgroup_limit_path="/sys/fs/cgroup/memory.max",
            cgroup_raw_limit=str(2 * gib),
            cgroup_limit_bytes=2 * gib,
            rlimit_as_soft_bytes=None,
            rlimit_as_hard_bytes=None,
        ),
        network_interfaces=lambda: (
            AA.NetworkInterfaceProbe(1, "lo", AA.LOOPBACK_ARPHRD_TYPE),
        ),
        accelerator_devices=lambda: (),
    )
    return AA.attest_arena_runtime(probes)


def test_benchmark_report_binds_strict_passing_arena_attestation(monkeypatch):
    attestation = _arena_attestation()
    monkeypatch.setattr(B.AA, "attest_arena_runtime", lambda: attestation)
    source = {"passed": True, "marker": "unchanged"}

    report = B._attach_arena_attestation(source)

    assert source == {"passed": True, "marker": "unchanged"}
    assert report["passed"] is True
    assert report["arena_attestation"] == attestation.to_dict()
    assert (
        AA.ArenaRuntimeAttestation.from_dict(report["arena_attestation"])
        == attestation
    )


def test_benchmark_report_fails_closed_on_runtime_or_benchmark_failure(monkeypatch):
    failed_runtime = _arena_attestation(passed=False)
    passing_runtime = _arena_attestation()
    monkeypatch.setattr(B.AA, "attest_arena_runtime", lambda: failed_runtime)
    assert B._attach_arena_attestation({"passed": True})["passed"] is False

    monkeypatch.setattr(B.AA, "attest_arena_runtime", lambda: passing_runtime)
    assert B._attach_arena_attestation({"passed": False})["passed"] is False


@pytest.mark.parametrize("mutation", ("derived-pass", "extra-field"))
def test_benchmark_rejects_tampered_attestation_before_embedding(
    monkeypatch, mutation
):
    document = _arena_attestation().to_dict()
    if mutation == "derived-pass":
        document["network"]["passed"] = False
    else:
        document["memory"]["unexpected"] = True
    monkeypatch.setattr(
        B.AA,
        "attest_arena_runtime",
        lambda: SimpleNamespace(to_dict=lambda: document),
    )

    with pytest.raises(AA.ArenaAttestationError):
        B._attach_arena_attestation({"passed": True})


def _frame(types, owners, armies):
    height = len(types)
    width = len(types[0])
    return W.WireFrame(
        type_grid=jnp.asarray(types, dtype=jnp.int32),
        owner_grid=jnp.asarray(owners, dtype=jnp.int32),
        army_grid=jnp.asarray(armies, dtype=jnp.int32),
        turn=jnp.int32(0),
        my_land=jnp.int32(1),
        my_army=jnp.int32(sum(map(sum, armies))),
        opp_land=jnp.int32(0),
        opp_army=jnp.int32(0),
    )


def test_wire_expander_uses_legal_first_move_and_passes_without_one():
    movable = _frame(
        [[W.TYPE_GENERAL, W.TYPE_PLAIN], [W.TYPE_MOUNTAIN, W.TYPE_FOG]],
        [[W.OWNER_ME, W.OWNER_NEUTRAL], [0, 0]],
        [[3, 0], [0, 0]],
    )
    action = B._expander_action(movable)
    assert action.tolist() == [0, 0, 0, 3, 0]
    memory = M.init_from_frame(movable)
    assert not bool(memory.initial_mountains[0, 1])

    blocked = movable._replace(
        type_grid=movable.type_grid.at[0, 1].set(W.TYPE_MOUNTAIN),
        army_grid=movable.army_grid.at[0, 0].set(1),
    )
    assert B._expander_action(blocked).tolist() == [1, 0, 0, 0, 0]


def test_shipping_eight_pass_is_the_benchmark_default():
    assert B._parser().parse_args([]).ensemble == "eight"


def test_make_benchmark_target_generates_and_passes_fixture_weights():
    result = subprocess.run(
        ("make", "-n", "bench-stage11", "CPU_PYTHON=python"),
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    export = "scripts/stage11_export.py --fixture-seed 7"
    benchmark = "scripts/stage11_benchmark.py"
    fixture = "/tmp/generals-bots-stage11-benchmark-fixture.bin"
    assert export in result.stdout
    assert f"--output {fixture}" in result.stdout
    assert benchmark in result.stdout
    assert f"--weights {fixture}" in result.stdout
    assert result.stdout.index(export) < result.stdout.index(benchmark)


def test_all_supported_partial_d4_modes_are_exposed():
    parser = B._parser()
    assert parser.parse_args(["--ensemble", "one"]).ensemble == "one"
    assert parser.parse_args(["--ensemble", "two"]).ensemble == "two"
    assert parser.parse_args(["--ensemble", "four"]).ensemble == "four"
    assert parser.parse_args(["--ensemble", "eight"]).ensemble == "eight"
    assert parser.parse_args(["--ensemble", "all"]).ensemble == "all"


def test_recorded_workload_is_contiguous_complete_wire_frames():
    workload = B.recorded_workload(seed=32, height=18, width=21, frames=8)
    assert len(workload) == 8
    for expected_turn, frame in enumerate(workload):
        lines = frame.splitlines()
        assert len(lines) == 1 + 3 * 18
        assert int(lines[0].split()[0]) == expected_turn
        assert all(len(row.split()) == 21 for row in lines[1:])


def test_deathtouch_workload_has_engaged_and_build_eligible_frames():
    workload = B.deathtouch_workload(height=18, width=21, frames=6)
    memory = None
    engaged = 0
    build_eligible = 0
    for index, payload in enumerate(workload):
        frame = B._parse_wire_frame(payload, 18, 21)
        memory = (
            M.init_from_frame(frame)
            if index == 0
            else M.update(memory, frame)
        )
        inputs = B.F.actor_inputs(frame, memory, seat=0)
        build_eligible += int(bool(inputs.build_mask.any()))
        decision = B.D.resolve_wire_tactical_action(
            frame,
            memory,
            0,
            jnp.asarray([1, 0, 0, 0, 0], dtype=jnp.int32),
        )
        engaged += int(decision.engaged)

    assert len(workload) == 6
    assert engaged == 5
    assert build_eligible == 6


def _reply_agent(tmp_path: Path, action: str = "1 0 0 0 0") -> Path:
    agent = tmp_path / "agent"
    agent.mkdir()
    source = textwrap.dedent(
        """
        import sys

        handshake = sys.stdin.readline().split()
        if len(handshake) != 3:
            raise SystemExit(2)
        _, height, _ = map(int, handshake)
        while True:
            if not sys.stdin.readline():
                break
            for _ in range(3 * height):
                if not sys.stdin.readline():
                    raise SystemExit(3)
            print(ACTION, flush=True)
        """
    ).replace("ACTION", repr(action))
    (agent / "agent.py").write_text(source, encoding="utf-8")
    run_sh = agent / "run.sh"
    run_sh.write_text(
        "#!/usr/bin/env bash\n"
        f"exec {shlex.quote(sys.executable)} -u agent.py\n",
        encoding="utf-8",
    )
    return run_sh


def test_benchmark_mode_measures_actual_stdio_path(tmp_path):
    run_sh = _reply_agent(tmp_path)
    frame = "0 1 1 1 1\n1\n1\n1\n"
    report = B.benchmark_mode(
        run_sh,
        (frame, frame, frame),
        height=1,
        width=1,
        ensemble=1,
        cpu_core=None,
    )
    assert report["frames_completed"] == 3
    assert report["faults"] == []
    assert report["steady"]["median_ms"] >= 0.0
    assert report["process_start_ms"] >= 0.0
    assert report["first_reply_ms"] >= 0.0
    assert report["action_counts"] == {"move": 0, "build": 0, "pass": 3}
    assert report["coverage"]["python_tactical_engaged_frames"] == 0
    assert report["runtime_guard"]["mode"] == "disabled-for-raw-model-latency"
    assert report["runtime_guard"]["environment"] == {
        "GENBOT_RUNTIME_DEADLINE_MS": "10000",
        "GENBOT_RUNTIME_ENTER_FRACTION": "0.95",
        "GENBOT_RUNTIME_RECOVERY_FRACTION": "0.05",
        "GENBOT_DISABLE_SIMD": "unset",
    }
    assert report["passed"]


def test_benchmark_mode_rejects_syntactic_but_illegal_actions(tmp_path):
    run_sh = _reply_agent(tmp_path, "0 0 0 0 0")
    frame = "0 1 1 1 1\n1\n1\n1\n"
    report = B.benchmark_mode(
        run_sh,
        (frame, frame),
        height=1,
        width=1,
        ensemble=1,
        cpu_core=None,
    )
    assert report["faults"] == []
    assert report["illegal_actions"] == 2
    assert not report["passed"]


def test_quiet_gate_detects_opponent_finish_without_enemy_general_memory(tmp_path):
    run_sh = _reply_agent(tmp_path)
    # Our general is known and threatened by a visible adjacent opponent, but
    # the opponent's own general has never been observed.
    frame = "800 1 1 1 3\n4 1\n1 1\n1 2\n0 0\n1 3\n0 0\n"
    report = B.benchmark_mode(
        run_sh,
        (frame, frame),
        height=2,
        width=2,
        ensemble=1,
        cpu_core=None,
        expect_no_tactical=True,
    )
    assert report["coverage"]["enemy_general_known_frames"] == 0
    assert report["coverage"]["python_tactical_engaged_frames"] == 2
    assert not report["coverage"]["passed"]
    assert not report["passed"]


def test_benchmark_mode_counts_and_requires_a_legal_build_decode(tmp_path):
    run_sh = _reply_agent(tmp_path, "2 0 0 0 0")
    frame = "0 1 100 0 0\n1\n1\n100\n"
    report = B.benchmark_mode(
        run_sh,
        (frame, frame),
        height=1,
        width=1,
        ensemble=1,
        cpu_core=None,
        workload_kind="build-decode-probe",
        min_build_actions=1,
    )
    assert report["illegal_actions"] == 0
    assert report["action_counts"] == {"move": 0, "build": 2, "pass": 0}
    assert report["coverage"]["build_eligible_frames"] == 2
    assert report["coverage"]["passed"]
    assert report["passed"]


def test_benchmark_mode_requires_audited_cpp_tactical_coverage(tmp_path):
    winning_move = (0, 2, 3, 3, 0)
    run_sh = _reply_agent(tmp_path, " ".join(str(value) for value in winning_move))
    workload = B.deathtouch_workload(height=18, width=21, frames=3)
    audit = B.TacticalAudit(
        engaged=(False, True, True),
        overrode_fallback=(False, True, True),
        final_actions=(winning_move, winning_move, winning_move),
    )
    report = B.benchmark_mode(
        run_sh,
        workload,
        height=18,
        width=21,
        ensemble=1,
        cpu_core=None,
        workload_kind="deathtouch-coverage",
        tactical_audit=audit,
        min_tactical_engaged=1,
        min_tactical_overrides=1,
    )
    assert report["coverage"] == {
        "build_eligible_frames": 3,
        "enemy_general_known_frames": 2,
        "python_tactical_engaged_frames": 2,
        "cpp_tactical_engaged_frames": 2,
        "cpp_tactical_override_frames": 2,
        "parity_action_mismatches": 0,
        "passed": True,
    }
    assert report["passed"]
