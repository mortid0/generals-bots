from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import stat
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from competition import arena_attestation as AA
from competition import submission_rehearsal as SR
from scripts import stage12_rehearse as R
from training import final_evaluation as FE


ACTOR_SHA = "a" * 64
AGENT_SHA = "b" * 64
CHECKPOINT_SHA = "9" * 64
COMPILER_SHA = "e" * 64


def _write_json(path: Path, value) -> Path:
    path.write_text(json.dumps(value, allow_nan=False), encoding="utf-8")
    return path


def _submission_content():
    members = [
        {
            "mode": "0755" if name in SR.SCRIPT_MEMBERS else "0644",
            "nbytes": (
                R._expected_actor_export_nbytes()
                if name == "weights.bin"
                else index + 1
            ),
            "path": f"{SR.SUBMISSION_ROOT}/{name}",
            "sha256": ACTOR_SHA if name == "weights.bin" else f"{index + 1:064x}",
        }
        for index, name in enumerate(SR.PRODUCTION_ALLOWLIST)
    ]
    return {
        "content_manifest_sha256": FE.canonical_sha256(members),
        "members": members,
    }


def _mode(*, workload="quiet-recorded", ensemble=8, p99=25.0, passed=True):
    frames = 6 if workload == "deathtouch-coverage" else 1200
    return {
        "workload": workload,
        "ensemble": ensemble,
        "process_start_ms": 1.0,
        "first_reply_ms": 2.0,
        "frames_completed": frames,
        "faults": [],
        "illegal_actions": 0,
        "action_counts": {"move": frames, "build": 0, "pass": 0},
        "coverage": {
            "build_eligible_frames": 1,
            "enemy_general_known_frames": 1,
            "python_tactical_engaged_frames": (
                2 if workload == "deathtouch-coverage" else 0
            ),
            "passed": True,
            "cpp_tactical_engaged_frames": (
                2 if workload == "deathtouch-coverage" else 0
            ),
            "cpp_tactical_override_frames": (
                2 if workload == "deathtouch-coverage" else 0
            ),
            "parity_action_mismatches": 0,
        },
        "steady": {
            "median_ms": 20.0,
            "p95_ms": 24.0,
            "p99_ms": p99,
            "maximum_ms": max(30.0, p99 + 1.0),
        },
        "p99_target_ms": 100.0,
        "later_deadline_ms": 150.0,
        "runtime_guard": {
            "mode": "disabled-for-raw-model-latency",
            "environment": dict(R._RAW_LATENCY_ENV),
        },
        "passed": passed,
    }


def _arena_attestation():
    gib = 1024 * 1024 * 1024
    return AA.attest_arena_runtime(
        AA.ArenaProbeSet(
            affinity_cpus=lambda: (3,),
            memory_limits=lambda: AA.MemoryLimitProbe(
                cgroup_version=2,
                cgroup_limit_path="/sys/fs/cgroup/memory.max",
                cgroup_raw_limit=str(2 * gib),
                cgroup_limit_bytes=2 * gib,
                rlimit_as_soft_bytes=None,
                rlimit_as_hard_bytes=None,
            ),
            network_interfaces=lambda: (
                AA.NetworkInterfaceProbe(
                    1, "lo", AA.LOOPBACK_ARPHRD_TYPE
                ),
            ),
            accelerator_devices=lambda: (),
        )
    ).to_dict()


def _benchmark(*, weight_sha=ACTOR_SHA, p99=25.0):
    return {
        "format": "generals-bots.stage11-benchmark",
        "format_version": 3,
        "agent": "run.sh",
        "compiler": {
            "command": "g++",
            "resolved_path": "/usr/bin/g++-12",
            "executable_sha256": COMPILER_SHA,
            "version": "g++ (Debian 12.2.0) 12.2.0",
            "version_sha256": "f" * 64,
            "required_substring": "12.2",
            "matches_required": True,
            "arena_gxx_12_2": True,
        },
        "build_performed": True,
        "cpu_core": 0,
        "dimensions": [18, 21],
        "frames": 1200,
        "coverage_frames": 6,
        "weights": {"path": "weights.bin", "sha256": weight_sha},
        "seed": 1,
        "workload_generation_s": 1.0,
        "modes": [_mode(ensemble=1, p99=p99), _mode(ensemble=8, p99=p99)],
        "coverage_modes": [
            _mode(workload="deathtouch-coverage", ensemble=1),
            _mode(workload="deathtouch-coverage", ensemble=8),
        ],
        "submission_content": _submission_content(),
        "built_artifacts": {
            "agent": {"path": "agent", "sha256": AGENT_SHA},
            "parity": {"path": "parity", "sha256": "c" * 64},
        },
        "arena_attestation": _arena_attestation(),
        "passed": True,
    }


def _constraints(now: datetime):
    return {
        "format": R.ARENA_FORMAT,
        "version": R.ARENA_VERSION,
        "source": R.ARENA_SOURCE,
        "verified_at": now.isoformat(),
        **R.ARENA_VALUES,
    }


def _correctness(*, passed=True, commit="f" * 40):
    compiler = {
        "command": "g++",
        "resolved_path": "/usr/bin/g++-12",
        "executable_sha256": COMPILER_SHA,
        "version": "g++ (Debian 12.2.0) 12.2.0",
        "version_sha256": "f" * 64,
        "required_substring": "12.2",
        "matches_required": True,
        "arena_gxx_12_2": True,
    }
    tool_directory = "/tmp/stage12-compiler"
    runtime = _arena_attestation()
    return {
        "format": R.CORRECTNESS_FORMAT,
        "version": R.CORRECTNESS_VERSION,
        "command": ["/venv/python", "-m", "pytest", "-q", "tests"],
        "repository": "repo",
        "git_commit": commit,
        "git_status_sha256": "0" * 64,
        "python": {
            "path": "/venv/python",
            "sha256": "1" * 64,
            "version": "Python 3.12.10",
            "version_returncode": 0,
        },
        "compiler": compiler,
        "compiler_environment": {
            "path_prepend": tool_directory,
            "gxx": f"{tool_directory}/g++",
            "cxx": f"{tool_directory}/g++",
            "symlink_target": compiler["resolved_path"],
            "executable_sha256": compiler["executable_sha256"],
        },
        "arena_attestation_before": copy.deepcopy(runtime),
        "arena_attestation_after": copy.deepcopy(runtime),
        "arena_requirements_stable": True,
        "timeout_s": 3600.0,
        "timed_out": False,
        "returncode": 0 if passed else 1,
        "duration_s": 1.0,
        "stdout_sha256": "2" * 64,
        "stderr_sha256": "3" * 64,
        "clean_commit": True,
        "python_unchanged": True,
        "compiler_unchanged": True,
        "compiler_enforced": True,
        "passed": passed,
    }


def _rehearsal(*, trained=True, clean=True, compiler=True):
    actor_source = (
        SR.ActorSourceProvenance(
            "checkpoint_verified",
            ACTOR_SHA,
            source_path="champion.checkpoint",
            source_sha256=CHECKPOINT_SHA,
            update_step=1,
            environment_steps=1,
        )
        if trained
        else SR.ActorSourceProvenance(
            "fixture_verified", ACTOR_SHA, fixture_seed=7
        )
    )
    members = tuple(
        SR.MemberRecord(
            path=f"{SR.SUBMISSION_ROOT}/{name}",
            nbytes=(
                R._expected_actor_export_nbytes()
                if name == "weights.bin"
                else index + 1
            ),
            sha256=(ACTOR_SHA if name == "weights.bin" else f"{index + 1:064x}"),
            mode=0o755 if name in SR.SCRIPT_MEMBERS else 0o644,
            compressed_nbytes=index + 1,
        )
        for index, name in enumerate(SR.PRODUCTION_ALLOWLIST)
    )
    inspection = SR.ArchiveInspection(
        archive_path="submission.zip",
        archive_nbytes=100,
        archive_sha256="c" * 64,
        unpacked_nbytes=sum(member.nbytes for member in members),
        members=members,
        content_manifest_sha256=FE.canonical_sha256(
            [member.content_dict() for member in members]
        ),
        actor_export_sha256=ACTOR_SHA,
        actor_metadata=R._expected_actor_metadata(),
    )
    created = SR.CreatedArchive(inspection, actor_source)
    compiler_report = SR.CompilerProvenance(
        command="g++",
        resolved_path=("/usr/bin/g++-12" if compiler else "/usr/bin/g++-13"),
        executable_sha256=COMPILER_SHA,
        version=(
            "g++ (Debian 12.2.0) 12.2.0"
            if compiler
            else "g++ (Debian 13.2.0) 13.2.0"
        ),
        version_sha256="f" * 64,
        required_substring="12.2",
        matches_required=compiler,
        arena_gxx_12_2=compiler,
    )
    build = SR.BuildReport(
        ("./build.sh",), 0, 1.0, "", "", True, True, AGENT_SHA, True
    )
    eof = SR.EofSmokeReport(0, "", "", True, True, 0.1, True)
    status_lines = () if clean else (" M competition/agent.cpp",)
    status_sha256 = hashlib.sha256(
        "".join(f"{line}\n" for line in status_lines).encode("utf-8")
    ).hexdigest()
    git = SR.GitProvenance(
        "repo", "f" * 40, clean, status_lines, status_sha256
    )
    return SR.RehearsalReport(
        created,
        compiler_report,
        build,
        eof,
        git,
        passed=True,
        final_gate_eligible=trained and clean and compiler,
    )


def _descriptor(name):
    return {
        "path": name,
        "nbytes": 100,
        "sha256": "4" * 64,
        "document_sha256": "5" * 64,
    }


def _evaluation_summary():
    return {
        **_descriptor("evaluation.json"),
        "format": FE.REPORT_FORMAT,
        "version": FE.REPORT_VERSION,
        "candidate_id": "champion-1",
        "profile": FE.PROFILE_FULL,
        "gates_passed": True,
        "provenance_bound": True,
        "candidate_actor_export_sha256": ACTOR_SHA,
        "candidate_checkpoint_sha256": CHECKPOINT_SHA,
        "submission_content_manifest_sha256": _rehearsal().archive.inspection.content_manifest_sha256,
        "cpp_compiler_sha256": COMPILER_SHA,
        "cpp_built_agent_sha256": AGENT_SHA,
    }


def _benchmark_summary():
    return {
        **_descriptor("benchmark.json"),
        "format": "generals-bots.stage11-benchmark",
        "version": 3,
        "passed": True,
        "ensemble": 8,
        "p99_ms": 25.0,
        "p99_target_ms": 100.0,
        "weight_sha256": ACTOR_SHA,
        "content_manifest_sha256": _rehearsal().archive.inspection.content_manifest_sha256,
        "built_agent_sha256": AGENT_SHA,
        "compiler_executable_sha256": COMPILER_SHA,
        "arena_attestation_passed": True,
    }


def _constraints_summary():
    return {
        **_descriptor("arena.json"),
        "format": R.ARENA_FORMAT,
        "version": R.ARENA_VERSION,
        "source": R.ARENA_SOURCE,
        "verified_at": "2026-08-05T12:00:00+00:00",
        "exact_values": True,
        "fresh": True,
    }


def test_benchmark_validator_binds_shipping_weights_and_latency(tmp_path):
    path = _write_json(tmp_path / "benchmark.json", _benchmark())
    summary = R.validate_benchmark_report(path, ACTOR_SHA)
    assert summary["passed"]
    assert summary["ensemble"] == 8
    assert summary["p99_ms"] == 25.0
    assert summary["weight_sha256"] == ACTOR_SHA
    assert summary["arena_attestation_passed"] is True

    _write_json(path, _benchmark(weight_sha="b" * 64))
    with pytest.raises(R.Stage12RehearsalError, match="do not match"):
        R.validate_benchmark_report(path, ACTOR_SHA)
    _write_json(path, _benchmark(p99=100.001))
    with pytest.raises(R.Stage12RehearsalError, match="derived gate"):
        R.validate_benchmark_report(path, ACTOR_SHA)

    for field, invalid in (
        ("agent", "agent"),
        ("seed", -1),
        ("workload_generation_s", -0.1),
    ):
        malformed = _benchmark()
        malformed[field] = invalid
        _write_json(path, malformed)
        with pytest.raises(R.Stage12RehearsalError):
            R.validate_benchmark_report(path, ACTOR_SHA)
    missing_weight_path = _benchmark()
    missing_weight_path["weights"]["path"] = ""
    _write_json(path, missing_weight_path)
    with pytest.raises(R.Stage12RehearsalError, match="path"):
        R.validate_benchmark_report(path, ACTOR_SHA)

    for mutation in ("derived-pass", "extra-field"):
        tampered_attestation = _benchmark()
        if mutation == "derived-pass":
            tampered_attestation["arena_attestation"]["network"]["passed"] = False
        else:
            tampered_attestation["arena_attestation"]["memory"]["extra"] = 1
        _write_json(path, tampered_attestation)
        with pytest.raises(R.Stage12RehearsalError, match="attestation"):
            R.validate_benchmark_report(path, ACTOR_SHA)

    fake_compiler = _benchmark()
    fake_compiler["compiler"]["version"] = "clang wrapper 12.2"
    _write_json(path, fake_compiler)
    with pytest.raises(R.Stage12RehearsalError, match="compiler"):
        R.validate_benchmark_report(path, ACTOR_SHA)

    skipped_build = _benchmark()
    skipped_build["build_performed"] = False
    _write_json(path, skipped_build)
    with pytest.raises(R.Stage12RehearsalError, match="pinned"):
        R.validate_benchmark_report(path, ACTOR_SHA)

    missing_tactical = _benchmark()
    missing_tactical["coverage_modes"][0]["coverage"][
        "cpp_tactical_override_frames"
    ] = 0
    _write_json(path, missing_tactical)
    with pytest.raises(R.Stage12RehearsalError, match="derived gate"):
        R.validate_benchmark_report(path, ACTOR_SHA)


def test_arena_constraints_are_exact_official_and_fresh(tmp_path):
    now = datetime(2026, 8, 5, 12, tzinfo=timezone.utc)
    path = _write_json(tmp_path / "arena.json", _constraints(now))
    summary = R.validate_arena_constraints(path, now=now)
    assert summary["exact_values"] and summary["fresh"]

    changed = _constraints(now)
    changed["later_reply_deadline_ms"] = 151
    _write_json(path, changed)
    with pytest.raises(R.Stage12RehearsalError, match="must equal"):
        R.validate_arena_constraints(path, now=now)
    _write_json(path, _constraints(now - timedelta(days=8)))
    with pytest.raises(R.Stage12RehearsalError, match="seven days"):
        R.validate_arena_constraints(path, now=now)


def test_correctness_suite_is_bound_to_clean_commit_and_python(tmp_path, monkeypatch):
    python = tmp_path / "python"
    python.write_bytes(b"fixture-python")
    compiler = tmp_path / "g++-12"
    compiler.write_bytes(b"fixture-compiler")
    compiler.chmod(0o755)
    compiler_sha256 = SR.file_sha256(compiler)
    compiler_info = SR.CompilerProvenance(
        "g++",
        str(compiler),
        compiler_sha256,
        "g++ (Debian 12.2.0) 12.2.0",
        "f" * 64,
        "12.2",
        True,
        True,
    )
    git = SR.GitProvenance("repo", "f" * 40, True, (), "0" * 64)
    monkeypatch.setattr(R.SR, "git_provenance", lambda repository: git)
    monkeypatch.setattr(
        R.SR, "compiler_provenance", lambda *args, **kwargs: compiler_info
    )
    runtime = AA.ArenaRuntimeAttestation.from_dict(_arena_attestation())
    monkeypatch.setattr(R.AA, "attest_arena_runtime", lambda: runtime)

    def run(command, **kwargs):
        environment = kwargs["env"]
        assert Path(environment["CXX"]).resolve() == compiler.resolve()
        assert Path(environment["PATH"].split(":", 1)[0]) == Path(
            environment["CXX"]
        ).parent
        if command[-1] == "--version":
            return subprocess.CompletedProcess(command, 0, "Python 3.12.10\n", "")
        return subprocess.CompletedProcess(command, 0, "100 passed\n", "")

    report = R.run_correctness_suite(
        repository=tmp_path,
        python_executable=python,
        run_fn=run,
    )

    assert report["passed"]
    assert report["git_commit"] == git.commit
    assert report["command"][-4:] == ["-m", "pytest", "-q", "tests"]
    assert len(report["python"]["sha256"]) == 64
    assert report["compiler"]["executable_sha256"] == compiler_sha256
    assert report["compiler_enforced"] is True
    assert report["arena_attestation_before"]["passed"] is True
    assert report["arena_attestation_after"]["passed"] is True
    assert report["arena_requirements_stable"] is True

    changed = copy.deepcopy(report)
    changed["compiler_environment"]["cxx"] = "/usr/bin/clang++"
    with pytest.raises(R.Stage12RehearsalError, match="cross-bound"):
        R.validate_correctness_suite_document(changed)

    changed = copy.deepcopy(report)
    changed["arena_attestation_after"]["network"]["passed"] = False
    with pytest.raises(R.Stage12RehearsalError, match="attestation"):
        R.validate_correctness_suite_document(changed)
    changed = copy.deepcopy(report)
    changed["arena_requirements_stable"] = False
    with pytest.raises(R.Stage12RehearsalError, match="stability"):
        R.validate_correctness_suite_document(changed)


def test_evaluation_validator_recomputes_document(monkeypatch, tmp_path):
    raw = {"format": FE.REPORT_FORMAT}
    path = _write_json(tmp_path / "evaluation.json", raw)
    rebuilt = {
        "format": FE.REPORT_FORMAT,
        "version": FE.REPORT_VERSION,
        "candidate_id": "champion-1",
        "profile": FE.PROFILE_FULL,
        "gates": {"passed": True},
    }
    calls = []

    def validate(value):
        calls.append(value)
        return rebuilt

    monkeypatch.setattr(R.FE, "validate_evaluation_document", validate)
    summary = R.validate_evaluation_report(path)
    assert calls == [raw]
    assert summary["candidate_id"] == "champion-1"
    assert summary["gates_passed"]
    assert not summary["provenance_bound"]


def test_staging_copies_only_allowlist_and_explicit_weights(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    for name in SR.PRODUCTION_ALLOWLIST:
        if name != "weights.bin":
            path = source / name
            path.write_bytes(name.encode())
            path.chmod(0o755 if name in SR.SCRIPT_MEMBERS else 0o600)
    (source / "parity.cpp").write_text("not shipped", encoding="utf-8")
    weights = tmp_path / "chosen.bin"
    weights.write_bytes(b"chosen weights")

    staged = R.stage_submission_tree(source, weights, tmp_path / "staged")
    assert {path.name for path in staged.iterdir()} == set(SR.PRODUCTION_ALLOWLIST)
    assert (staged / "weights.bin").read_bytes() == b"chosen weights"
    assert not (staged / "parity.cpp").exists()
    for name in SR.SCRIPT_MEMBERS:
        assert stat.S_IMODE((staged / name).stat().st_mode) == 0o755


def test_final_gate_requires_every_external_and_provenance_gate():
    evaluation = _evaluation_summary()
    benchmark = _benchmark_summary()
    constraints = _constraints_summary()
    full = R.build_report_document(
        _rehearsal(),
        evaluation,
        benchmark,
        constraints,
        _correctness(),
        quick=False,
    )
    assert full["gates"]["passed"]
    assert full["abi"]["weight_abi_version"] == 1
    assert R.validate_rehearsal_report_document(full) == full

    assert not R.build_report_document(
        _rehearsal(), evaluation, benchmark, constraints, None, quick=True
    )["gates"]["passed"]
    assert not R.build_report_document(
        _rehearsal(trained=False),
        evaluation,
        benchmark,
        constraints,
        _correctness(),
        quick=False,
    )["gates"]["passed"]
    assert not R.build_report_document(
        _rehearsal(clean=False),
        evaluation,
        benchmark,
        constraints,
        _correctness(),
        quick=False,
    )["gates"]["passed"]
    assert not R.build_report_document(
        _rehearsal(compiler=False),
        evaluation,
        benchmark,
        constraints,
        _correctness(),
        quick=False,
    )["gates"]["passed"]
    assert not R.build_report_document(
        _rehearsal(),
        evaluation,
        benchmark,
        constraints,
        _correctness(commit="0" * 40),
        quick=False,
    )["gates"]["passed"]

    mismatched_agent = copy.deepcopy(evaluation)
    mismatched_agent["cpp_built_agent_sha256"] = "8" * 64
    assert not R.build_report_document(
        _rehearsal(),
        mismatched_agent,
        benchmark,
        constraints,
        _correctness(),
        quick=False,
    )["gates"]["passed"]


def test_final_report_validator_rejects_nested_alias_and_gate_tampering():
    document = R.build_report_document(
        _rehearsal(),
        _evaluation_summary(),
        _benchmark_summary(),
        _constraints_summary(),
        _correctness(),
        quick=False,
    )
    mutations = []
    gate = copy.deepcopy(document)
    gate["gates"]["passed"] = False
    mutations.append(gate)
    alias = copy.deepcopy(document)
    alias["artifact"]["archive_sha256"] = "8" * 64
    mutations.append(alias)
    nested = copy.deepcopy(document)
    nested["rehearsal"]["build"]["agent_sha256"] = "7" * 64
    mutations.append(nested)
    extra = copy.deepcopy(document)
    extra["evidence"]["benchmark"]["extra"] = True
    mutations.append(extra)

    for tampered in mutations:
        with pytest.raises(R.Stage12RehearsalError):
            R.validate_rehearsal_report_document(tampered)


def test_publication_reinspects_archive_and_removes_only_its_own_report(tmp_path):
    rehearsal = _rehearsal()
    document = R.build_report_document(
        rehearsal,
        _evaluation_summary(),
        _benchmark_summary(),
        _constraints_summary(),
        _correctness(),
        quick=False,
    )
    expected = rehearsal.archive.inspection
    changed = dataclasses.replace(expected, archive_sha256="8" * 64)
    report_path = tmp_path / "report.json"

    def writer(path, value):
        payload = FE.canonical_json_bytes(value)
        Path(path).write_bytes(payload)
        return hashlib.sha256(payload).hexdigest()

    inspections = iter((expected, changed))
    with pytest.raises(R.Stage12RehearsalError, match="changed after"):
        R.publish_rehearsal_report(
            report_path,
            document,
            "submission.zip",
            expected,
            write_fn=writer,
            inspect_fn=lambda path: next(inspections),
        )
    assert not report_path.exists()

    calls = 0

    def replace_after_write(path):
        nonlocal calls
        calls += 1
        if calls == 2:
            report_path.write_bytes(b"independent replacement")
            return changed
        return expected

    with pytest.raises(R.Stage12RehearsalError, match="changed after"):
        R.publish_rehearsal_report(
            report_path,
            document,
            "submission.zip",
            expected,
            write_fn=writer,
            inspect_fn=replace_after_write,
        )
    assert report_path.read_bytes() == b"independent replacement"

    writer_called = False

    def forbidden_writer(path, value):
        nonlocal writer_called
        writer_called = True
        return "0" * 64

    with pytest.raises(R.Stage12RehearsalError, match="changed before"):
        R.publish_rehearsal_report(
            report_path,
            document,
            "submission.zip",
            expected,
            write_fn=forbidden_writer,
            inspect_fn=lambda path: changed,
        )
    assert writer_called is False


def test_cli_requires_exactly_one_actor_provenance():
    common = [
        "--weights", "w",
        "--evaluation-report", "e",
        "--benchmark-report", "b",
        "--arena-constraints", "c",
        "--archive", "a",
        "--report", "r",
    ]
    with pytest.raises(SystemExit):
        R._parser().parse_args(common)
    args = R._parser().parse_args([*common, "--unverified", "--quick"])
    assert args.unverified and args.quick
    with pytest.raises(SystemExit):
        R._parser().parse_args([*common, "--unverified", "--fixture-seed", "7"])


def test_full_rehearsal_source_is_bound_to_repository(tmp_path):
    R.validate_source_provenance(R.DEFAULT_SOURCE_DIRECTORY, quick=False)
    R.validate_source_provenance(tmp_path, quick=True)
    with pytest.raises(R.Stage12RehearsalError, match=r"repository C\+\+ target"):
        R.validate_source_provenance(tmp_path, quick=False)
