#!/usr/bin/env python3
"""Freeze and rehearse one exact Stage 12 submission artifact.

The CLI copies only the production allowlist plus an explicit actor export into
a temporary tree, then delegates archive creation, extraction, build, and EOF
smoke to :mod:`competition.submission_rehearsal`.  External evaluation,
latency, and live-arena evidence is validated and bound into one atomic report;
it is never trusted merely because a JSON file says ``passed``.
"""
from __future__ import annotations

import argparse
import copy
import dataclasses
import hashlib
import json
import math
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence


REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SOURCE_DIRECTORY = REPO_ROOT / "competition" / "agents" / "my_bot_cpp"
sys.path.insert(0, os.fspath(REPO_ROOT))

from competition import arena_attestation as AA  # noqa: E402
from competition import submission_rehearsal as SR  # noqa: E402
from training import actor_export as AE  # noqa: E402
from training import final_evaluation as FE  # noqa: E402


REPORT_FORMAT = "generals-bots.stage12-rehearsal-report"
REPORT_VERSION = 1
CORRECTNESS_FORMAT = "generals-bots.stage12-correctness-suite"
CORRECTNESS_VERSION = 1
ARENA_FORMAT = "generals-bots.arena-constraints"
ARENA_VERSION = 1
ARENA_SOURCE = "https://www.generals.bot/docs"
MAX_CONSTRAINT_AGE = timedelta(days=7)
MAX_FUTURE_SKEW = timedelta(minutes=5)

ARENA_VALUES: Mapping[str, Any] = {
    "first_reply_deadline_ms": 10_000,
    "later_reply_deadline_ms": 150,
    "fault_limit": 50,
    "archive_limit_bytes": 50 * 1024 * 1024,
    "unpacked_limit_bytes": 512 * 1024 * 1024,
    "file_limit": 10_000,
    "memory_limit_bytes": 2 * 1024 * 1024 * 1024,
    "dedicated_cpu_cores": 1,
    "minimum_board_side": 18,
    "maximum_board_side": 21,
    "turn_limit": 1200,
    "compiler": "g++ 12.2",
    "cpp_standard": "C++17/20",
    "cpu_only": True,
    "offline": True,
    "run_sh_required": True,
    "build_sh_optional": True,
}

_BENCHMARK_KEYS = {
    "format",
    "format_version",
    "agent",
    "compiler",
    "build_performed",
    "cpu_core",
    "dimensions",
    "frames",
    "coverage_frames",
    "weights",
    "seed",
    "workload_generation_s",
    "modes",
    "coverage_modes",
    "submission_content",
    "built_artifacts",
    "arena_attestation",
    "passed",
}
_MODE_KEYS = {
    "workload",
    "ensemble",
    "process_start_ms",
    "first_reply_ms",
    "frames_completed",
    "faults",
    "illegal_actions",
    "action_counts",
    "coverage",
    "steady",
    "p99_target_ms",
    "later_deadline_ms",
    "runtime_guard",
    "passed",
}
_COVERAGE_KEYS = {
    "build_eligible_frames",
    "enemy_general_known_frames",
    "python_tactical_engaged_frames",
    "cpp_tactical_engaged_frames",
    "cpp_tactical_override_frames",
    "parity_action_mismatches",
    "passed",
}
_RAW_LATENCY_ENV = {
    "GENBOT_RUNTIME_DEADLINE_MS": "10000",
    "GENBOT_RUNTIME_ENTER_FRACTION": "0.95",
    "GENBOT_RUNTIME_RECOVERY_FRACTION": "0.05",
    "GENBOT_DISABLE_SIMD": "unset",
}

_REPORT_GATE_KEYS = {
    "full_profile",
    "trained_weights",
    "rehearsal_passed",
    "compiler_gxx_12_2",
    "clean_git",
    "evaluation_passed",
    "evaluation_provenance_bound",
    "evaluation_actor_match",
    "evaluation_checkpoint_match",
    "evaluation_artifact_match",
    "evaluation_compiler_match",
    "benchmark_passed",
    "benchmark_weights_match",
    "benchmark_artifact_match",
    "benchmark_compiler_match",
    "benchmark_arena_attestation",
    "benchmark_cpp_agent_match",
    "rehearsal_agent_match",
    "arena_constraints",
    "correctness_and_parity_suite",
    "correctness_arena_attestation",
    "correctness_compiler_match",
    "passed",
}


class Stage12RehearsalError(ValueError):
    pass


def _require_exact_keys(value: Any, expected: set[str], context: str) -> dict:
    if type(value) is not dict:
        raise Stage12RehearsalError(f"{context} must be an object")
    actual = set(value)
    if actual != expected:
        raise Stage12RehearsalError(
            f"{context} fields mismatch: missing={sorted(expected - actual)}, "
            f"extra={sorted(actual - expected)}"
        )
    return value


def _require_sha256(value: Any, context: str) -> str:
    if type(value) is not str or len(value) != 64 or value != value.lower():
        raise Stage12RehearsalError(f"{context} must be a lowercase SHA-256")
    try:
        int(value, 16)
    except ValueError as error:
        raise Stage12RehearsalError(
            f"{context} must be a lowercase SHA-256"
        ) from error
    return value


def _finite_number(value: Any, context: str) -> float:
    if type(value) not in (int, float) or not math.isfinite(float(value)):
        raise Stage12RehearsalError(f"{context} must be finite")
    return float(value)


def _expected_actor_export_nbytes() -> int:
    metadata = AE.expected_metadata()
    return (
        int(metadata.header_nbytes)
        + int(metadata.tensor_section_nbytes)
        + AE.SHA256_NBYTES
    )


def _reject_constant(token: str):
    raise Stage12RehearsalError(f"JSON contains invalid number {token}")


def _reject_duplicates(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise Stage12RehearsalError(f"JSON contains duplicate key {key!r}")
        result[key] = value
    return result


def _read_regular_bytes(path: str | os.PathLike) -> bytes:
    source = Path(path)
    try:
        descriptor = os.open(source, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    except OSError as error:
        raise Stage12RehearsalError(f"could not open evidence file: {source}") from error
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise Stage12RehearsalError(f"evidence is not a regular file: {source}")
        chunks = []
        while chunk := os.read(descriptor, 1024 * 1024):
            chunks.append(chunk)
        after = os.fstat(descriptor)
    finally:
        os.close(descriptor)
    if (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) != (
        after.st_dev,
        after.st_ino,
        after.st_size,
        after.st_mtime_ns,
    ):
        raise Stage12RehearsalError(f"evidence changed while reading: {source}")
    payload = b"".join(chunks)
    if len(payload) != before.st_size:
        raise Stage12RehearsalError(f"evidence length changed: {source}")
    return payload


def _load_json(path: str | os.PathLike, context: str) -> tuple[dict, dict]:
    payload = _read_regular_bytes(path)
    try:
        value = json.loads(
            payload.decode("utf-8"),
            parse_constant=_reject_constant,
            object_pairs_hook=_reject_duplicates,
        )
    except (UnicodeError, json.JSONDecodeError) as error:
        raise Stage12RehearsalError(f"could not parse {context} JSON") from error
    if type(value) is not dict:
        raise Stage12RehearsalError(f"{context} must be a JSON object")
    descriptor = {
        "path": os.fspath(Path(path)),
        "nbytes": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
        "document_sha256": FE.canonical_sha256(value),
    }
    return value, descriptor


def validate_evaluation_report(path: str | os.PathLike) -> dict[str, Any]:
    document, descriptor = _load_json(path, "final evaluation report")
    from scripts import stage12_evaluate as EVAL

    envelope = document.get("format") == EVAL.ENVELOPE_FORMAT
    try:
        if envelope:
            EVAL.validate_envelope(document)
            rebuilt = FE.validate_evaluation_document(document["evaluation"])
            policy_inputs = document["provenance"]["policy_inputs"]
            actor_sha256 = _require_sha256(
                policy_inputs["candidate_actor_export_sha256"],
                "evaluation candidate actor sha256",
            )
            checkpoint_sha256 = _require_sha256(
                policy_inputs["candidate_checkpoint"]["sha256"],
                "evaluation candidate checkpoint sha256",
            )
            cpp_reference = document["provenance"].get("cpp_evidence")
            submission_content_sha256 = (
                None
                if type(cpp_reference) is not dict
                else cpp_reference.get("submission_content_manifest_sha256")
            )
            cpp_compiler_sha256 = None
            cpp_built_agent_sha256 = None
            if (
                type(cpp_reference) is dict
                and type(cpp_reference.get("envelope")) is dict
            ):
                execution = (
                    cpp_reference["envelope"]
                    .get("provenance", {})
                    .get("candidate", {})
                    .get("execution")
                )
                if type(execution) is dict:
                    compiler = execution.get("compiler")
                    agent = execution.get("agent")
                    if type(compiler) is dict:
                        cpp_compiler_sha256 = compiler.get("sha256")
                    if type(agent) is dict:
                        cpp_built_agent_sha256 = agent.get("sha256")
            if rebuilt["gates"]["passed"] is True:
                submission_content_sha256 = _require_sha256(
                    submission_content_sha256,
                    "evaluation C++ submission-content sha256",
                )
                cpp_compiler_sha256 = _require_sha256(
                    cpp_compiler_sha256,
                    "evaluation C++ compiler sha256",
                )
                cpp_built_agent_sha256 = _require_sha256(
                    cpp_built_agent_sha256,
                    "evaluation C++ built-agent sha256",
                )
        else:
            rebuilt = FE.validate_evaluation_document(document)
            actor_sha256 = checkpoint_sha256 = None
            submission_content_sha256 = None
            cpp_compiler_sha256 = None
            cpp_built_agent_sha256 = None
    except (KeyError, TypeError, ValueError) as error:
        raise Stage12RehearsalError("invalid final evaluation report") from error
    if rebuilt["format"] != FE.REPORT_FORMAT:
        raise Stage12RehearsalError("unsupported final evaluation format")
    return {
        **descriptor,
        "format": rebuilt["format"],
        "version": rebuilt["version"],
        "candidate_id": rebuilt["candidate_id"],
        "profile": rebuilt["profile"],
        "gates_passed": rebuilt["gates"]["passed"] is True,
        "provenance_bound": envelope,
        "candidate_actor_export_sha256": actor_sha256,
        "candidate_checkpoint_sha256": checkpoint_sha256,
        "submission_content_manifest_sha256": submission_content_sha256,
        "cpp_compiler_sha256": cpp_compiler_sha256,
        "cpp_built_agent_sha256": cpp_built_agent_sha256,
    }


def _validate_benchmark_mode(value: Any, context: str) -> dict:
    mode = _require_exact_keys(value, _MODE_KEYS, context)
    if type(mode["ensemble"]) is not int or mode["ensemble"] not in (1, 2, 4, 8):
        raise Stage12RehearsalError(f"{context} has an invalid ensemble")
    if type(mode["passed"]) is not bool:
        raise Stage12RehearsalError(f"{context}.passed must be a bool")
    if type(mode["faults"]) is not list:
        raise Stage12RehearsalError(f"{context}.faults must be an array")
    if type(mode["illegal_actions"]) is not int or mode["illegal_actions"] < 0:
        raise Stage12RehearsalError(f"{context}.illegal_actions must be nonnegative")
    if type(mode["frames_completed"]) is not int or mode["frames_completed"] < 0:
        raise Stage12RehearsalError(f"{context}.frames_completed must be nonnegative")
    actions = _require_exact_keys(
        mode["action_counts"], {"move", "build", "pass"}, f"{context}.action_counts"
    )
    if any(type(count) is not int or count < 0 for count in actions.values()):
        raise Stage12RehearsalError(f"{context}.action_counts must be nonnegative")
    if sum(actions.values()) != mode["frames_completed"]:
        raise Stage12RehearsalError(f"{context}.action_counts do not cover every frame")
    coverage = _require_exact_keys(
        mode["coverage"], _COVERAGE_KEYS, f"{context}.coverage"
    )
    for name in (
        "build_eligible_frames",
        "enemy_general_known_frames",
        "python_tactical_engaged_frames",
        "parity_action_mismatches",
    ):
        if type(coverage[name]) is not int or coverage[name] < 0:
            raise Stage12RehearsalError(
                f"{context}.coverage.{name} must be nonnegative"
            )
    for name in ("cpp_tactical_engaged_frames", "cpp_tactical_override_frames"):
        if coverage[name] is not None and (
            type(coverage[name]) is not int or coverage[name] < 0
        ):
            raise Stage12RehearsalError(
                f"{context}.coverage.{name} must be null or nonnegative"
            )
    if type(coverage["passed"]) is not bool:
        raise Stage12RehearsalError(f"{context}.coverage.passed must be a bool")
    if type(mode["steady"]) is not dict or set(mode["steady"]) != {
        "median_ms",
        "p95_ms",
        "p99_ms",
        "maximum_ms",
    }:
        raise Stage12RehearsalError(f"{context}.steady fields mismatch")
    for name, number in mode["steady"].items():
        if _finite_number(number, f"{context}.steady.{name}") < 0:
            raise Stage12RehearsalError(f"{context}.steady.{name} must be nonnegative")
    metrics = mode["steady"]
    if not (
        metrics["median_ms"]
        <= metrics["p95_ms"]
        <= metrics["p99_ms"]
        <= metrics["maximum_ms"]
    ):
        raise Stage12RehearsalError(
            f"{context}.steady percentiles are unordered"
        )
    for name in ("process_start_ms", "first_reply_ms"):
        if _finite_number(mode[name], f"{context}.{name}") < 0:
            raise Stage12RehearsalError(f"{context}.{name} must be nonnegative")
    guard = _require_exact_keys(
        mode["runtime_guard"], {"mode", "environment"}, f"{context}.runtime_guard"
    )
    if (
        guard["mode"] != "disabled-for-raw-model-latency"
        or guard["environment"] != _RAW_LATENCY_ENV
    ):
        raise Stage12RehearsalError(
            f"{context} did not measure raw model latency with the frozen guard"
        )
    return mode


def _validate_submission_content(value: Any, context: str) -> dict:
    content = _require_exact_keys(
        value, {"content_manifest_sha256", "members"}, context
    )
    digest = _require_sha256(
        content["content_manifest_sha256"], f"{context} digest"
    )
    if type(content["members"]) is not list:
        raise Stage12RehearsalError(f"{context}.members must be an array")
    if len(content["members"]) != len(SR.PRODUCTION_ALLOWLIST):
        raise Stage12RehearsalError(f"{context} must contain the exact allowlist")
    members = []
    expected_paths = [
        f"{SR.SUBMISSION_ROOT}/{name}" for name in SR.PRODUCTION_ALLOWLIST
    ]
    for index, raw in enumerate(content["members"]):
        member = _require_exact_keys(
            raw, {"mode", "nbytes", "path", "sha256"}, f"{context}.members[{index}]"
        )
        if type(member["nbytes"]) is not int or member["nbytes"] < 0:
            raise Stage12RehearsalError(f"{context} member size must be nonnegative")
        _require_sha256(member["sha256"], f"{context} member sha256")
        expected_mode = (
            "0755"
            if SR.PRODUCTION_ALLOWLIST[index] in SR.SCRIPT_MEMBERS
            else "0644"
        )
        if member["mode"] != expected_mode:
            raise Stage12RehearsalError(f"{context} member mode mismatch")
        members.append(member)
    if [member["path"] for member in members] != expected_paths:
        raise Stage12RehearsalError(f"{context} member allowlist/order mismatch")
    weights_member = members[SR.PRODUCTION_ALLOWLIST.index("weights.bin")]
    if weights_member["nbytes"] != _expected_actor_export_nbytes():
        raise Stage12RehearsalError(
            f"{context} weights.bin length does not match the frozen actor format"
        )
    if digest != FE.canonical_sha256(members):
        raise Stage12RehearsalError(f"{context} manifest digest mismatch")
    return content


def _validate_recorded_compiler(value: Any, context: str) -> dict:
    compiler = _require_exact_keys(
        value,
        {
            "command",
            "resolved_path",
            "executable_sha256",
            "version",
            "version_sha256",
            "required_substring",
            "matches_required",
            "arena_gxx_12_2",
        },
        context,
    )
    if type(compiler["command"]) is not str or not compiler["command"]:
        raise Stage12RehearsalError(f"{context}.command must be nonempty")
    resolved = compiler["resolved_path"]
    executable_sha256 = compiler["executable_sha256"]
    if resolved is None:
        if executable_sha256 is not None:
            raise Stage12RehearsalError(
                f"{context} cannot hash an unresolved compiler"
            )
    else:
        if type(resolved) is not str or not resolved:
            raise Stage12RehearsalError(
                f"{context}.resolved_path must be null or nonempty"
            )
        if executable_sha256 is not None:
            _require_sha256(
                executable_sha256, f"{context} executable sha256"
            )
    version = compiler["version"]
    if version is None:
        if compiler["version_sha256"] is not None:
            raise Stage12RehearsalError(
                f"{context} cannot hash a missing compiler version"
            )
    else:
        if type(version) is not str or not version:
            raise Stage12RehearsalError(
                f"{context}.version must be null or nonempty"
            )
        _require_sha256(
            compiler["version_sha256"], f"{context} version sha256"
        )
    required = compiler["required_substring"]
    if required is not None and (type(required) is not str or not required):
        raise Stage12RehearsalError(
            f"{context}.required_substring must be null or nonempty"
        )
    if compiler["matches_required"] is not None and type(
        compiler["matches_required"]
    ) is not bool:
        raise Stage12RehearsalError(
            f"{context}.matches_required must be a bool or null"
        )
    if type(compiler["arena_gxx_12_2"]) is not bool:
        raise Stage12RehearsalError(
            f"{context}.arena_gxx_12_2 must be a bool"
        )
    arena = SR.arena_gxx_12_2_version(version)
    matches = (
        None
        if required is None
        else bool(
            version is not None
            and required in version
            and (required != "12.2" or arena)
        )
    )
    if (
        compiler["arena_gxx_12_2"] is not arena
        or compiler["matches_required"] is not matches
    ):
        raise Stage12RehearsalError(
            f"{context} derived compiler flags do not match the version"
        )
    return compiler


def _validate_compiler_provenance(value: Any, context: str) -> dict:
    compiler = _validate_recorded_compiler(value, context)
    if (
        compiler["required_substring"] != "12.2"
        or compiler["matches_required"] is not True
        or compiler["arena_gxx_12_2"] is not True
        or not SR.arena_gxx_12_2_version(compiler["version"])
    ):
        raise Stage12RehearsalError(
            f"{context} is not strict arena g++ 12.2 provenance"
        )
    return compiler


def _validate_arena_runtime_attestation(
    value: Any, context: str
) -> AA.ArenaRuntimeAttestation:
    try:
        runtime = AA.ArenaRuntimeAttestation.from_dict(value)
    except (AA.ArenaAttestationError, TypeError, ValueError) as error:
        raise Stage12RehearsalError(f"{context} is invalid") from error
    if runtime.to_dict() != value:
        raise Stage12RehearsalError(f"{context} is not canonical")
    return runtime


def validate_benchmark_report(
    path: str | os.PathLike, actor_export_sha256: str
) -> dict[str, Any]:
    document, descriptor = _load_json(path, "Stage 11 benchmark report")
    report = _require_exact_keys(document, _BENCHMARK_KEYS, "benchmark report")
    if report["format"] != "generals-bots.stage11-benchmark":
        raise Stage12RehearsalError("benchmark report format mismatch")
    if type(report["format_version"]) is not int or report["format_version"] != 3:
        raise Stage12RehearsalError("benchmark report version must equal 3")
    if report["agent"] != "run.sh":
        raise Stage12RehearsalError(
            "benchmark agent must be the packaged run.sh"
        )
    runtime_attestation = _validate_arena_runtime_attestation(
        report["arena_attestation"], "benchmark arena attestation"
    )
    if runtime_attestation.passed is not True:
        raise Stage12RehearsalError(
            "benchmark arena attestation did not pass exactly"
        )
    weights = _require_exact_keys(report["weights"], {"path", "sha256"}, "benchmark weights")
    if type(weights["path"]) is not str or not weights["path"]:
        raise Stage12RehearsalError("benchmark weights path must be nonempty")
    benchmark_weight_sha = _require_sha256(weights["sha256"], "benchmark weight sha256")
    expected_weight_sha = _require_sha256(actor_export_sha256, "actor export sha256")
    if benchmark_weight_sha != expected_weight_sha:
        raise Stage12RehearsalError("benchmark weights do not match packaged weights")
    if type(report["seed"]) is not int or not 0 <= report["seed"] <= 0xFFFFFFFF:
        raise Stage12RehearsalError("benchmark seed must be a uint32 integer")
    if _finite_number(
        report["workload_generation_s"], "benchmark workload_generation_s"
    ) < 0:
        raise Stage12RehearsalError(
            "benchmark workload_generation_s must be nonnegative"
        )
    if type(report["modes"]) is not list or type(report["coverage_modes"]) is not list:
        raise Stage12RehearsalError("benchmark modes must be arrays")
    modes = tuple(
        _validate_benchmark_mode(value, f"benchmark modes[{index}]")
        for index, value in enumerate(report["modes"])
    )
    coverage_modes = tuple(
        _validate_benchmark_mode(value, f"benchmark coverage_modes[{index}]")
        for index, value in enumerate(report["coverage_modes"])
    )
    mode_ids = [mode["ensemble"] for mode in modes]
    coverage_ids = [mode["ensemble"] for mode in coverage_modes]
    if (
        len(mode_ids) != len(set(mode_ids))
        or len(coverage_ids) != len(set(coverage_ids))
        or set(mode_ids) != set(coverage_ids)
        or not {1, 8} <= set(mode_ids)
    ):
        raise Stage12RehearsalError(
            "benchmark must contain matching unique one-way and eight-way modes"
        )
    shipping = [mode for mode in modes if mode["ensemble"] == 8]
    shipping_coverage = [mode for mode in coverage_modes if mode["ensemble"] == 8]
    if len(shipping) != 1 or len(shipping_coverage) != 1:
        raise Stage12RehearsalError(
            "benchmark must contain exactly one shipping eight-way mode and coverage mode"
        )
    quiet, coverage = shipping[0], shipping_coverage[0]
    p99 = _finite_number(quiet["steady"]["p99_ms"], "shipping p99_ms")
    quiet_coverage = quiet["coverage"]
    tactical_coverage = coverage["coverage"]
    for name, value in (
        ("shipping coverage", quiet_coverage),
        ("shipping tactical coverage", tactical_coverage),
    ):
        if type(value) is not dict:
            raise Stage12RehearsalError(f"{name} must be an object")
        if (
            value.get("passed") is not True
            or value.get("parity_action_mismatches") != 0
        ):
            raise Stage12RehearsalError(
                f"{name} did not pass exact parity coverage"
            )
    if quiet_coverage["python_tactical_engaged_frames"] != 0:
        raise Stage12RehearsalError(
            "quiet shipping benchmark unexpectedly engaged the tactical layer"
        )
    if (
        type(tactical_coverage.get("cpp_tactical_engaged_frames")) is not int
        or tactical_coverage["cpp_tactical_engaged_frames"] < 1
        or type(tactical_coverage.get("cpp_tactical_override_frames")) is not int
        or tactical_coverage["cpp_tactical_override_frames"] < 1
    ):
        raise Stage12RehearsalError(
            "tactical coverage benchmark must record C++ engagement and override"
        )
    quiet_first = _finite_number(
        quiet["first_reply_ms"], "shipping first reply"
    )
    coverage_first = _finite_number(
        coverage["first_reply_ms"], "shipping coverage first reply"
    )
    if (
        type(report["cpu_core"]) is not int
        or report["cpu_core"] < 0
        or report["dimensions"] != [18, 21]
        or report["build_performed"] is not True
        or type(report["coverage_frames"]) is not int
        or report["coverage_frames"] <= 0
    ):
        raise Stage12RehearsalError(
            "benchmark did not use the pinned 18x21 g++ 12.2 arena profile"
        )
    compiler = _validate_compiler_provenance(
        report["compiler"], "benchmark compiler"
    )
    for mode in modes:
        if not (
            mode["passed"] is True
            and mode["coverage"]["passed"] is True
            and mode["workload"] == "quiet-recorded"
            and mode["frames_completed"] == report["frames"]
            and mode["faults"] == []
            and mode["illegal_actions"] == 0
            and mode["coverage"]["python_tactical_engaged_frames"] == 0
            and mode["coverage"]["parity_action_mismatches"] == 0
            and 0.0 <= float(mode["first_reply_ms"]) <= 10_000.0
            and mode["steady"]["p99_ms"] <= 100.0
            and mode["p99_target_ms"] == 100.0
            and mode["later_deadline_ms"] == 150.0
        ):
            raise Stage12RehearsalError("quiet benchmark mode failed a derived gate")
    for mode in coverage_modes:
        mode_coverage = mode["coverage"]
        if not (
            mode["passed"] is True
            and mode_coverage["passed"] is True
            and mode["workload"] == "deathtouch-coverage"
            and mode["frames_completed"] == report["coverage_frames"]
            and mode["faults"] == []
            and mode["illegal_actions"] == 0
            and type(mode_coverage["cpp_tactical_engaged_frames"]) is int
            and mode_coverage["cpp_tactical_engaged_frames"] >= 1
            and type(mode_coverage["cpp_tactical_override_frames"]) is int
            and mode_coverage["cpp_tactical_override_frames"] >= 1
            and mode_coverage["parity_action_mismatches"] == 0
            and 0.0 <= float(mode["first_reply_ms"]) <= 10_000.0
            and mode["steady"]["p99_ms"] <= 100.0
            and mode["p99_target_ms"] == 100.0
            and mode["later_deadline_ms"] == 150.0
        ):
            raise Stage12RehearsalError("tactical benchmark mode failed a derived gate")
    submission_content = _validate_submission_content(
        report["submission_content"], "benchmark submission_content"
    )
    weights_member = submission_content["members"][
        SR.PRODUCTION_ALLOWLIST.index("weights.bin")
    ]
    if weights_member["sha256"] != benchmark_weight_sha:
        raise Stage12RehearsalError(
            "benchmark submission manifest does not contain the benchmark actor"
        )
    artifacts = _require_exact_keys(
        report["built_artifacts"], {"agent", "parity"}, "benchmark built_artifacts"
    )
    for name, artifact in artifacts.items():
        artifact = _require_exact_keys(
            artifact, {"path", "sha256"}, f"benchmark built_artifacts.{name}"
        )
        if type(artifact["path"]) is not str or not artifact["path"]:
            raise Stage12RehearsalError("benchmark artifact path must be nonempty")
        _require_sha256(artifact["sha256"], f"benchmark {name} sha256")
    passed = bool(
        report["passed"] is True
        and all(mode["passed"] is True for mode in (*modes, *coverage_modes))
        and quiet["passed"] is True
        and coverage["passed"] is True
        and report["frames"] == 1200
        and quiet["workload"] == "quiet-recorded"
        and quiet["frames_completed"] == report["frames"]
        and quiet["faults"] == []
        and quiet["illegal_actions"] == 0
        and 0.0 <= quiet_first <= 10_000.0
        and coverage["workload"] == "deathtouch-coverage"
        and coverage["frames_completed"] == report["coverage_frames"]
        and coverage["faults"] == []
        and coverage["illegal_actions"] == 0
        and 0.0 <= coverage_first <= 10_000.0
        and p99 <= 100.0
        and quiet["p99_target_ms"] == 100.0
        and quiet["later_deadline_ms"] == 150.0
        and runtime_attestation.passed is True
    )
    if not passed:
        raise Stage12RehearsalError("benchmark report does not pass the shipping gate")
    return {
        **descriptor,
        "format": report["format"],
        "version": report["format_version"],
        "passed": True,
        "ensemble": 8,
        "p99_ms": p99,
        "p99_target_ms": 100.0,
        "weight_sha256": benchmark_weight_sha,
        "content_manifest_sha256": submission_content[
            "content_manifest_sha256"
        ],
        "built_agent_sha256": artifacts["agent"]["sha256"],
        "compiler_executable_sha256": compiler["executable_sha256"],
        "arena_attestation_passed": runtime_attestation.passed,
    }


def validate_arena_constraints(
    path: str | os.PathLike, *, now: datetime | None = None
) -> dict[str, Any]:
    document, descriptor = _load_json(path, "arena constraints")
    expected_keys = {"format", "version", "source", "verified_at", *ARENA_VALUES}
    value = _require_exact_keys(document, expected_keys, "arena constraints")
    if (
        value["format"] != ARENA_FORMAT
        or type(value["version"]) is not int
        or value["version"] != ARENA_VERSION
    ):
        raise Stage12RehearsalError("arena constraints format/version mismatch")
    if value["source"] != ARENA_SOURCE:
        raise Stage12RehearsalError("arena constraints must cite the official docs")
    for name, expected in ARENA_VALUES.items():
        if type(value[name]) is not type(expected) or value[name] != expected:
            raise Stage12RehearsalError(
                f"arena constraint {name} must equal {expected!r}"
            )
    if type(value["verified_at"]) is not str:
        raise Stage12RehearsalError("arena verified_at must be an ISO-8601 string")
    try:
        verified = datetime.fromisoformat(value["verified_at"].replace("Z", "+00:00"))
    except ValueError as error:
        raise Stage12RehearsalError("arena verified_at is not ISO-8601") from error
    if verified.tzinfo is None or verified.utcoffset() is None:
        raise Stage12RehearsalError("arena verified_at must include a timezone")
    current = datetime.now(timezone.utc) if now is None else now
    if current.tzinfo is None or current.utcoffset() is None:
        raise Stage12RehearsalError("validation time must include a timezone")
    age = current.astimezone(timezone.utc) - verified.astimezone(timezone.utc)
    if age < -MAX_FUTURE_SKEW or age > MAX_CONSTRAINT_AGE:
        raise Stage12RehearsalError(
            "arena constraints must have been verified within the last seven days"
        )
    return {
        **descriptor,
        "format": value["format"],
        "version": value["version"],
        "source": value["source"],
        "verified_at": value["verified_at"],
        "exact_values": True,
        "fresh": True,
    }


def run_correctness_suite(
    *,
    repository: str | os.PathLike = REPO_ROOT,
    python_executable: str | os.PathLike = sys.executable,
    compiler: str = "g++",
    timeout_s: float = 3600.0,
    run_fn=subprocess.run,
) -> dict[str, Any]:
    """Run the complete suite under one exact compiler and clean commit."""

    root = Path(repository).resolve()
    python = Path(python_executable).resolve()
    if not root.is_dir() or not python.is_file():
        raise Stage12RehearsalError(
            "correctness suite repository and Python must exist"
        )
    if type(timeout_s) not in (int, float) or not math.isfinite(float(timeout_s)):
        raise Stage12RehearsalError("correctness suite timeout must be finite")
    if timeout_s <= 0:
        raise Stage12RehearsalError("correctness suite timeout must be positive")
    compiler_info = SR.compiler_provenance(
        compiler, required_substring="12.2"
    )
    if (
        compiler_info.resolved_path is None
        or compiler_info.executable_sha256 is None
    ):
        raise Stage12RehearsalError(
            "correctness suite requires a resolvable compiler executable"
        )
    compiler_path = Path(compiler_info.resolved_path).resolve()
    compiler_sha256 = compiler_info.executable_sha256
    before = SR.git_provenance(root)
    python_sha256 = SR.file_sha256(python)
    command = [os.fspath(python), "-m", "pytest", "-q", "tests"]
    runtime_before = _validate_arena_runtime_attestation(
        AA.attest_arena_runtime().to_dict(),
        "correctness suite pre-run arena attestation",
    )
    with tempfile.TemporaryDirectory(
        prefix="generals-bots-stage12-compiler-"
    ) as temporary:
        tool_directory = Path(temporary).resolve()
        gxx_link = tool_directory / "g++"
        gxx_link.symlink_to(compiler_path)
        environment = os.environ.copy()
        environment["PATH"] = os.pathsep.join(
            (os.fspath(tool_directory), environment.get("PATH", ""))
        )
        environment["CXX"] = os.fspath(gxx_link)
        discovered = shutil.which("g++", path=environment["PATH"])
        compiler_enforced = bool(
            discovered is not None
            and Path(discovered).resolve() == compiler_path
            and environment["CXX"] == os.fspath(gxx_link)
        )
        compiler_environment = {
            "path_prepend": os.fspath(tool_directory),
            "gxx": os.fspath(gxx_link),
            "cxx": environment["CXX"],
            "symlink_target": os.fspath(compiler_path),
            "executable_sha256": compiler_sha256,
        }
        version = run_fn(
            [os.fspath(python), "--version"],
            cwd=root,
            env=environment,
            capture_output=True,
            text=True,
            timeout=30.0,
            check=False,
        )
        version_text = (version.stdout or version.stderr).strip()
        started = time.monotonic()
        timed_out = False
        try:
            result = run_fn(
                command,
                cwd=root,
                env=environment,
                capture_output=True,
                text=True,
                timeout=float(timeout_s),
                check=False,
            )
            returncode = result.returncode
            stdout = result.stdout or ""
            stderr = result.stderr or ""
        except subprocess.TimeoutExpired as error:
            timed_out = True
            returncode = None
            stdout = error.stdout or ""
            stderr = error.stderr or ""
            if isinstance(stdout, bytes):
                stdout = stdout.decode("utf-8", errors="replace")
            if isinstance(stderr, bytes):
                stderr = stderr.decode("utf-8", errors="replace")
        duration_s = time.monotonic() - started
        compiler_enforced = bool(
            compiler_enforced
            and gxx_link.is_symlink()
            and gxx_link.resolve() == compiler_path
            and SR.file_sha256(compiler_path) == compiler_sha256
        )
    after = SR.git_provenance(root)
    runtime_after = _validate_arena_runtime_attestation(
        AA.attest_arena_runtime().to_dict(),
        "correctness suite post-run arena attestation",
    )
    runtime_requirements_stable = (
        runtime_before.to_dict()["requirements"]
        == runtime_after.to_dict()["requirements"]
    )
    python_unchanged = SR.file_sha256(python) == python_sha256
    compiler_unchanged = SR.file_sha256(compiler_path) == compiler_sha256
    clean_commit = bool(
        before.clean
        and after.clean
        and before.commit == after.commit
        and before.status_sha256 == after.status_sha256
    )
    passed = bool(
        version.returncode == 0
        and version_text
        and not timed_out
        and returncode == 0
        and clean_commit
        and python_unchanged
        and compiler_unchanged
        and compiler_enforced
        and compiler_info.matches_required is True
        and compiler_info.arena_gxx_12_2
        and runtime_before.passed
        and runtime_after.passed
        and runtime_requirements_stable
    )
    report = {
        "format": CORRECTNESS_FORMAT,
        "version": CORRECTNESS_VERSION,
        "command": command,
        "repository": os.fspath(root),
        "git_commit": before.commit,
        "git_status_sha256": before.status_sha256,
        "python": {
            "path": os.fspath(python),
            "sha256": python_sha256,
            "version": version_text,
            "version_returncode": version.returncode,
        },
        "compiler": compiler_info.to_dict(),
        "compiler_environment": compiler_environment,
        "arena_attestation_before": runtime_before.to_dict(),
        "arena_attestation_after": runtime_after.to_dict(),
        "arena_requirements_stable": runtime_requirements_stable,
        "timeout_s": float(timeout_s),
        "timed_out": timed_out,
        "returncode": returncode,
        "duration_s": duration_s,
        "stdout_sha256": hashlib.sha256(stdout.encode("utf-8")).hexdigest(),
        "stderr_sha256": hashlib.sha256(stderr.encode("utf-8")).hexdigest(),
        "clean_commit": clean_commit,
        "python_unchanged": python_unchanged,
        "compiler_unchanged": compiler_unchanged,
        "compiler_enforced": compiler_enforced,
        "passed": passed,
    }
    return validate_correctness_suite_document(report)


def validate_correctness_suite_document(value: Any) -> dict[str, Any]:
    """Validate and recompute compiler-pinned correctness-suite evidence."""

    report = _require_exact_keys(
        value,
        {
            "format",
            "version",
            "command",
            "repository",
            "git_commit",
            "git_status_sha256",
            "python",
            "compiler",
            "compiler_environment",
            "arena_attestation_before",
            "arena_attestation_after",
            "arena_requirements_stable",
            "timeout_s",
            "timed_out",
            "returncode",
            "duration_s",
            "stdout_sha256",
            "stderr_sha256",
            "clean_commit",
            "python_unchanged",
            "compiler_unchanged",
            "compiler_enforced",
            "passed",
        },
        "correctness suite",
    )
    if (
        report["format"] != CORRECTNESS_FORMAT
        or type(report["version"]) is not int
        or report["version"] != CORRECTNESS_VERSION
    ):
        raise Stage12RehearsalError(
            "correctness suite format/version mismatch"
        )
    python = _require_exact_keys(
        report["python"],
        {"path", "sha256", "version", "version_returncode"},
        "correctness suite Python",
    )
    if any(
        type(python[name]) is not str or not python[name]
        for name in ("path", "version")
    ):
        raise Stage12RehearsalError(
            "correctness suite Python path/version must be nonempty"
        )
    _require_sha256(python["sha256"], "correctness suite Python sha256")
    if type(python["version_returncode"]) is not int:
        raise Stage12RehearsalError(
            "correctness suite Python version returncode must be an integer"
        )
    compiler = _validate_recorded_compiler(
        report["compiler"], "correctness suite compiler"
    )
    compiler_environment = _require_exact_keys(
        report["compiler_environment"],
        {"path_prepend", "gxx", "cxx", "symlink_target", "executable_sha256"},
        "correctness suite compiler environment",
    )
    if any(
        type(compiler_environment[name]) is not str
        or not compiler_environment[name]
        for name in ("path_prepend", "gxx", "cxx", "symlink_target")
    ):
        raise Stage12RehearsalError(
            "correctness suite compiler environment paths must be nonempty"
        )
    runtime_before = _validate_arena_runtime_attestation(
        report["arena_attestation_before"],
        "correctness suite pre-run arena attestation",
    )
    runtime_after = _validate_arena_runtime_attestation(
        report["arena_attestation_after"],
        "correctness suite post-run arena attestation",
    )
    runtime_requirements_stable = (
        runtime_before.to_dict()["requirements"]
        == runtime_after.to_dict()["requirements"]
    )
    if (
        type(report["arena_requirements_stable"]) is not bool
        or report["arena_requirements_stable"]
        is not runtime_requirements_stable
    ):
        raise Stage12RehearsalError(
            "correctness suite arena requirement-stability flag mismatch"
        )
    _require_sha256(
        compiler_environment["executable_sha256"],
        "correctness suite compiler environment sha256",
    )
    if (
        compiler_environment["gxx"]
        != os.fspath(Path(compiler_environment["path_prepend"]) / "g++")
        or compiler_environment["cxx"] != compiler_environment["gxx"]
        or compiler_environment["symlink_target"] != compiler["resolved_path"]
        or compiler_environment["executable_sha256"]
        != compiler["executable_sha256"]
    ):
        raise Stage12RehearsalError(
            "correctness suite compiler environment is not cross-bound"
        )
    expected_command = [python["path"], "-m", "pytest", "-q", "tests"]
    if report["command"] != expected_command:
        raise Stage12RehearsalError("correctness suite command mismatch")
    if (
        type(report["repository"]) is not str
        or not report["repository"]
        or type(report["git_commit"]) is not str
        or len(report["git_commit"]) not in (40, 64)
    ):
        raise Stage12RehearsalError(
            "correctness suite repository/commit is invalid"
        )
    try:
        int(report["git_commit"], 16)
    except ValueError as error:
        raise Stage12RehearsalError(
            "correctness suite git commit must be hexadecimal"
        ) from error
    for name in ("git_status_sha256", "stdout_sha256", "stderr_sha256"):
        _require_sha256(report[name], f"correctness suite {name}")
    timeout_s = _finite_number(report["timeout_s"], "correctness suite timeout")
    duration_s = _finite_number(report["duration_s"], "correctness suite duration")
    if timeout_s <= 0 or duration_s < 0:
        raise Stage12RehearsalError(
            "correctness suite timeout/duration is invalid"
        )
    if type(report["timed_out"]) is not bool:
        raise Stage12RehearsalError("correctness suite timed_out must be a bool")
    if report["returncode"] is not None and type(report["returncode"]) is not int:
        raise Stage12RehearsalError(
            "correctness suite returncode must be an integer or null"
        )
    for name in (
        "clean_commit",
        "python_unchanged",
        "compiler_unchanged",
        "compiler_enforced",
        "passed",
    ):
        if type(report[name]) is not bool:
            raise Stage12RehearsalError(f"correctness suite {name} must be a bool")
    derived_passed = bool(
        python["version_returncode"] == 0
        and python["version"]
        and report["timed_out"] is False
        and report["returncode"] == 0
        and report["clean_commit"]
        and report["python_unchanged"]
        and report["compiler_unchanged"]
        and report["compiler_enforced"]
        and compiler["matches_required"] is True
        and compiler["arena_gxx_12_2"] is True
        and runtime_before.passed is True
        and runtime_after.passed is True
        and runtime_requirements_stable
    )
    if report["passed"] is not derived_passed:
        raise Stage12RehearsalError(
            "correctness suite passed flag does not match raw evidence"
        )
    return report


def _copy_regular(source: Path, destination: Path, mode: int) -> None:
    before = SR.file_sha256(source)
    shutil.copyfile(source, destination, follow_symlinks=False)
    destination.chmod(mode)
    if SR.file_sha256(source) != before or SR.file_sha256(destination) != before:
        raise Stage12RehearsalError(f"submission source changed while staging: {source}")


def stage_submission_tree(
    source_directory: str | os.PathLike,
    weights: str | os.PathLike,
    destination: str | os.PathLike,
) -> Path:
    """Stage only the upload allowlist without mutating the repository tree."""
    source_root = Path(source_directory)
    target = Path(destination)
    if target.exists() or target.is_symlink():
        raise Stage12RehearsalError("staging destination must not exist")
    target.mkdir(mode=0o755)
    for name in SR.PRODUCTION_ALLOWLIST:
        source = Path(weights) if name == "weights.bin" else source_root / name
        mode = 0o755 if name in SR.SCRIPT_MEMBERS else 0o644
        _copy_regular(source, target / name, mode)
    return target


def actor_source_from_args(args) -> SR.ActorSourceProvenance:
    if args.checkpoint is not None:
        return SR.verified_checkpoint_actor_source(args.weights, args.checkpoint)
    if args.fixture_seed is not None:
        return SR.verified_fixture_actor_source(args.weights, args.fixture_seed)
    if args.unverified:
        return SR.unverified_actor_source(args.weights)
    raise Stage12RehearsalError("one actor provenance option is required")


def validate_output_paths(args) -> None:
    outputs = (("archive", Path(args.archive)), ("report", Path(args.report)))
    protected = [
        ("weights", Path(args.weights)),
        ("evaluation report", Path(args.evaluation_report)),
        ("benchmark report", Path(args.benchmark_report)),
        ("arena constraints", Path(args.arena_constraints)),
    ]
    if args.checkpoint is not None:
        protected.append(("checkpoint", Path(args.checkpoint)))
    protected.extend(
        (f"submission source {name}", Path(args.source_directory) / name)
        for name in SR.PRODUCTION_ALLOWLIST
    )

    def aliases(left: Path, right: Path) -> bool:
        try:
            return os.path.samefile(left, right)
        except (FileNotFoundError, OSError):
            return left.resolve(strict=False) == right.resolve(strict=False)

    if aliases(outputs[0][1], outputs[1][1]):
        raise Stage12RehearsalError(
            "archive and report outputs must be distinct"
        )
    for output_name, output in outputs:
        if output.is_symlink():
            raise Stage12RehearsalError(
                f"{output_name} output must not be a symlink"
            )
        for input_name, source in protected:
            if aliases(output, source):
                raise Stage12RehearsalError(
                    f"{output_name} output aliases protected {input_name}"
                )


def validate_source_provenance(source_directory: Path, *, quick: bool) -> None:
    """Keep a full rehearsal's source commit tied to this repository tree."""

    if not quick and source_directory.resolve() != DEFAULT_SOURCE_DIRECTORY.resolve():
        raise Stage12RehearsalError(
            "full rehearsal source-directory must be the repository C++ target"
        )


def _reconstruct_actor_source(value: Any) -> SR.ActorSourceProvenance:
    raw = _require_exact_keys(
        value,
        {
            "actor_export_sha256",
            "fixture_seed",
            "kind",
            "source_path",
            "source_sha256",
            "update_step",
            "environment_steps",
            "trained_eligible",
        },
        "rehearsal actor source",
    )
    try:
        source = SR.ActorSourceProvenance(
            raw["kind"],
            raw["actor_export_sha256"],
            source_path=raw["source_path"],
            source_sha256=raw["source_sha256"],
            fixture_seed=raw["fixture_seed"],
            update_step=raw["update_step"],
            environment_steps=raw["environment_steps"],
        )
    except (TypeError, ValueError) as error:
        raise Stage12RehearsalError(
            "rehearsal actor source is invalid"
        ) from error
    if FE.canonical_json_bytes(raw) != FE.canonical_json_bytes(source.to_dict()):
        raise Stage12RehearsalError(
            "rehearsal actor source derived fields mismatch"
        )
    return source


def _expected_actor_metadata() -> dict[str, int]:
    metadata = AE.expected_metadata()
    return {
        field.name: int(getattr(metadata, field.name))
        for field in dataclasses.fields(metadata)
    }


def _reconstruct_archive(value: Any) -> SR.CreatedArchive:
    raw = _require_exact_keys(
        value,
        {
            "actor",
            "actor_source",
            "archive_nbytes",
            "archive_path",
            "archive_sha256",
            "content_manifest_sha256",
            "file_count",
            "members",
            "root",
            "trained_eligible",
            "unpacked_nbytes",
        },
        "rehearsal archive",
    )
    actor = _require_exact_keys(
        raw["actor"], {"metadata", "sha256"}, "rehearsal archive actor"
    )
    actor_sha256 = _require_sha256(
        actor["sha256"], "rehearsal archive actor sha256"
    )
    if actor["metadata"] != _expected_actor_metadata():
        raise Stage12RehearsalError(
            "rehearsal archive actor metadata does not match the frozen ABI"
        )
    if type(raw["members"]) is not list:
        raise Stage12RehearsalError("rehearsal archive members must be an array")
    members: list[SR.MemberRecord] = []
    for index, value in enumerate(raw["members"]):
        member = _require_exact_keys(
            value,
            {"compressed_nbytes", "mode", "nbytes", "path", "sha256"},
            f"rehearsal archive members[{index}]",
        )
        if (
            type(member["mode"]) is not str
            or member["mode"] not in {"0644", "0755"}
            or type(member["compressed_nbytes"]) is not int
            or member["compressed_nbytes"] < 0
        ):
            raise Stage12RehearsalError(
                "rehearsal archive member mode/compressed size is invalid"
            )
        try:
            members.append(
                SR.MemberRecord(
                    member["path"],
                    member["nbytes"],
                    member["sha256"],
                    int(member["mode"], 8),
                    member["compressed_nbytes"],
                )
            )
        except (TypeError, ValueError) as error:
            raise Stage12RehearsalError(
                f"rehearsal archive members[{index}] is invalid"
            ) from error
    if tuple(member.path for member in members) != SR.ARCHIVE_MEMBER_NAMES:
        raise Stage12RehearsalError(
            "rehearsal archive member allowlist/order mismatch"
        )
    weights_member = members[SR.PRODUCTION_ALLOWLIST.index("weights.bin")]
    if (
        weights_member.nbytes != _expected_actor_export_nbytes()
        or weights_member.sha256 != actor_sha256
    ):
        raise Stage12RehearsalError(
            "rehearsal archive weights.bin does not match its actor evidence"
        )
    manifest_sha256 = _require_sha256(
        raw["content_manifest_sha256"],
        "rehearsal archive content manifest sha256",
    )
    if manifest_sha256 != FE.canonical_sha256(
        [member.content_dict() for member in members]
    ):
        raise Stage12RehearsalError(
            "rehearsal archive content manifest mismatch"
        )
    if (
        type(raw["archive_path"]) is not str
        or not raw["archive_path"]
        or type(raw["archive_nbytes"]) is not int
        or not 0 < raw["archive_nbytes"] <= SR.MAX_ARCHIVE_NBYTES
        or type(raw["unpacked_nbytes"]) is not int
        or raw["unpacked_nbytes"] != sum(member.nbytes for member in members)
        or raw["unpacked_nbytes"] > SR.MAX_UNPACKED_NBYTES
        or type(raw["file_count"]) is not int
        or raw["file_count"] != len(members)
        or raw["root"] != SR.SUBMISSION_ROOT
    ):
        raise Stage12RehearsalError(
            "rehearsal archive size/count/root fields mismatch"
        )
    archive_sha256 = _require_sha256(
        raw["archive_sha256"], "rehearsal archive sha256"
    )
    source = _reconstruct_actor_source(raw["actor_source"])
    if source.actor_export_sha256 != actor_sha256:
        raise Stage12RehearsalError(
            "rehearsal archive actor and source digests mismatch"
        )
    if (
        type(raw["trained_eligible"]) is not bool
        or raw["trained_eligible"] is not source.trained_eligible
    ):
        raise Stage12RehearsalError(
            "rehearsal archive trained eligibility mismatch"
        )
    inspection = SR.ArchiveInspection(
        raw["archive_path"],
        raw["archive_nbytes"],
        archive_sha256,
        raw["unpacked_nbytes"],
        tuple(members),
        manifest_sha256,
        actor_sha256,
        dict(actor["metadata"]),
    )
    created = SR.CreatedArchive(inspection, source)
    if FE.canonical_json_bytes(raw) != FE.canonical_json_bytes(created.to_dict()):
        raise Stage12RehearsalError(
            "rehearsal archive does not match reconstructed evidence"
        )
    return created


def _reconstruct_git(value: Any) -> SR.GitProvenance | None:
    if value is None:
        return None
    raw = _require_exact_keys(
        value,
        {"clean", "commit", "repository", "status_lines", "status_sha256"},
        "rehearsal git",
    )
    if (
        type(raw["repository"]) is not str
        or not raw["repository"]
        or type(raw["commit"]) is not str
        or len(raw["commit"]) not in (40, 64)
        or type(raw["status_lines"]) is not list
        or any(type(line) is not str for line in raw["status_lines"])
        or type(raw["clean"]) is not bool
        or raw["clean"] is not (not raw["status_lines"])
    ):
        raise Stage12RehearsalError("rehearsal git fields are invalid")
    try:
        int(raw["commit"], 16)
    except ValueError as error:
        raise Stage12RehearsalError(
            "rehearsal git commit must be hexadecimal"
        ) from error
    status_payload = "".join(f"{line}\n" for line in raw["status_lines"]).encode(
        "utf-8"
    )
    if _require_sha256(raw["status_sha256"], "rehearsal git status sha256") != hashlib.sha256(
        status_payload
    ).hexdigest():
        raise Stage12RehearsalError("rehearsal git status digest mismatch")
    return SR.GitProvenance(
        raw["repository"],
        raw["commit"],
        raw["clean"],
        tuple(raw["status_lines"]),
        raw["status_sha256"],
    )


def _reconstruct_build(value: Any) -> SR.BuildReport:
    raw = _require_exact_keys(
        value,
        {
            "command",
            "returncode",
            "elapsed_s",
            "stdout",
            "stderr",
            "agent_regular",
            "agent_executable",
            "agent_sha256",
            "passed",
        },
        "rehearsal build",
    )
    if (
        raw["command"] != ["./build.sh"]
        or raw["returncode"] is not None
        and type(raw["returncode"]) is not int
        or _finite_number(raw["elapsed_s"], "rehearsal build elapsed_s") < 0
        or type(raw["stdout"]) is not str
        or type(raw["stderr"]) is not str
        or any(
            type(raw[name]) is not bool
            for name in ("agent_regular", "agent_executable", "passed")
        )
    ):
        raise Stage12RehearsalError("rehearsal build fields are invalid")
    agent_sha256 = _nullable_sha256(
        raw["agent_sha256"], "rehearsal built agent sha256"
    )
    if (
        raw["agent_executable"] and not raw["agent_regular"]
        or agent_sha256 is not None and not raw["agent_regular"]
    ):
        raise Stage12RehearsalError(
            "rehearsal built-agent evidence is inconsistent"
        )
    passed = bool(
        raw["returncode"] == 0
        and raw["agent_regular"]
        and raw["agent_executable"]
        and agent_sha256 is not None
    )
    if raw["passed"] is not passed:
        raise Stage12RehearsalError("rehearsal build passed flag mismatch")
    return SR.BuildReport(
        tuple(raw["command"]),
        raw["returncode"],
        float(raw["elapsed_s"]),
        raw["stdout"],
        raw["stderr"],
        raw["agent_regular"],
        raw["agent_executable"],
        agent_sha256,
        passed,
    )


def _reconstruct_eof(value: Any) -> SR.EofSmokeReport | None:
    if value is None:
        return None
    raw = _require_exact_keys(
        value,
        {
            "returncode",
            "stdout",
            "stderr",
            "clean_exit",
            "exact_empty_stdout",
            "elapsed_s",
            "passed",
        },
        "rehearsal EOF smoke",
    )
    if (
        raw["returncode"] is not None
        and type(raw["returncode"]) is not int
        or type(raw["stdout"]) is not str
        or type(raw["stderr"]) is not str
        or _finite_number(raw["elapsed_s"], "rehearsal EOF elapsed_s") < 0
        or any(
            type(raw[name]) is not bool
            for name in ("clean_exit", "exact_empty_stdout", "passed")
        )
    ):
        raise Stage12RehearsalError("rehearsal EOF smoke fields are invalid")
    clean = raw["returncode"] == 0
    exact = raw["stdout"] == ""
    passed = clean and exact
    if (
        raw["clean_exit"] is not clean
        or raw["exact_empty_stdout"] is not exact
        or raw["passed"] is not passed
    ):
        raise Stage12RehearsalError(
            "rehearsal EOF smoke derived fields mismatch"
        )
    return SR.EofSmokeReport(
        raw["returncode"],
        raw["stdout"],
        raw["stderr"],
        clean,
        exact,
        float(raw["elapsed_s"]),
        passed,
    )


def _reconstruct_rehearsal(value: Any) -> SR.RehearsalReport:
    raw = _require_exact_keys(
        value,
        {
            "archive",
            "build",
            "compiler",
            "eof_smoke",
            "final_gate_eligible",
            "format",
            "git",
            "passed",
            "version",
        },
        "rehearsal evidence",
    )
    if (
        raw["format"] != SR.FORMAT
        or type(raw["version"]) is not int
        or raw["version"] != SR.FORMAT_VERSION
    ):
        raise Stage12RehearsalError(
            "rehearsal evidence format/version mismatch"
        )
    archive = _reconstruct_archive(raw["archive"])
    compiler_raw = _validate_recorded_compiler(
        raw["compiler"], "rehearsal compiler"
    )
    compiler = SR.CompilerProvenance(**compiler_raw)
    build = _reconstruct_build(raw["build"])
    eof = _reconstruct_eof(raw["eof_smoke"])
    git = _reconstruct_git(raw["git"])
    passed = bool(build.passed and eof is not None and eof.passed)
    final_gate_eligible = bool(
        passed
        and archive.trained_eligible
        and compiler.matches_required is True
        and compiler.arena_gxx_12_2
        and compiler.executable_sha256 is not None
        and git is not None
        and git.clean
    )
    if (
        type(raw["passed"]) is not bool
        or raw["passed"] is not passed
        or type(raw["final_gate_eligible"]) is not bool
        or raw["final_gate_eligible"] is not final_gate_eligible
    ):
        raise Stage12RehearsalError(
            "rehearsal evidence derived gate mismatch"
        )
    rehearsal = SR.RehearsalReport(
        archive,
        compiler,
        build,
        eof,
        git,
        passed,
        final_gate_eligible,
    )
    if FE.canonical_json_bytes(raw) != FE.canonical_json_bytes(
        rehearsal.to_dict()
    ):
        raise Stage12RehearsalError(
            "rehearsal evidence does not match reconstructed fields"
        )
    return rehearsal


def _validate_summary_descriptor(value: Mapping[str, Any], context: str) -> None:
    if type(value["path"]) is not str or not value["path"]:
        raise Stage12RehearsalError(f"{context} path must be nonempty")
    if type(value["nbytes"]) is not int or value["nbytes"] < 0:
        raise Stage12RehearsalError(f"{context} nbytes must be nonnegative")
    _require_sha256(value["sha256"], f"{context} sha256")
    _require_sha256(
        value["document_sha256"], f"{context} document sha256"
    )


def _nullable_sha256(value: Any, context: str) -> str | None:
    return None if value is None else _require_sha256(value, context)


def _validate_evaluation_summary(value: Any) -> dict[str, Any]:
    summary = _require_exact_keys(
        value,
        {
            "path",
            "nbytes",
            "sha256",
            "document_sha256",
            "format",
            "version",
            "candidate_id",
            "profile",
            "gates_passed",
            "provenance_bound",
            "candidate_actor_export_sha256",
            "candidate_checkpoint_sha256",
            "submission_content_manifest_sha256",
            "cpp_compiler_sha256",
            "cpp_built_agent_sha256",
        },
        "rehearsal evaluation summary",
    )
    _validate_summary_descriptor(summary, "rehearsal evaluation summary")
    if (
        summary["format"] != FE.REPORT_FORMAT
        or type(summary["version"]) is not int
        or summary["version"] != FE.REPORT_VERSION
        or type(summary["candidate_id"]) is not str
        or not summary["candidate_id"]
        or summary["profile"] not in (FE.PROFILE_FULL, FE.PROFILE_QUICK)
        or type(summary["gates_passed"]) is not bool
        or type(summary["provenance_bound"]) is not bool
    ):
        raise Stage12RehearsalError(
            "rehearsal evaluation summary identity/gates are invalid"
        )
    digest_names = (
        "candidate_actor_export_sha256",
        "candidate_checkpoint_sha256",
        "submission_content_manifest_sha256",
        "cpp_compiler_sha256",
        "cpp_built_agent_sha256",
    )
    for name in digest_names:
        _nullable_sha256(summary[name], f"rehearsal evaluation {name}")
    if not summary["provenance_bound"] and any(
        summary[name] is not None for name in digest_names
    ):
        raise Stage12RehearsalError(
            "unbound evaluation summary cannot claim artifact provenance"
        )
    if summary["gates_passed"] and (
        summary["profile"] != FE.PROFILE_FULL
        or not summary["provenance_bound"]
        or any(summary[name] is None for name in digest_names)
    ):
        raise Stage12RehearsalError(
            "passing evaluation summary lacks full provenance"
        )
    return summary


def _validate_benchmark_summary(value: Any) -> dict[str, Any]:
    summary = _require_exact_keys(
        value,
        {
            "path",
            "nbytes",
            "sha256",
            "document_sha256",
            "format",
            "version",
            "passed",
            "ensemble",
            "p99_ms",
            "p99_target_ms",
            "weight_sha256",
            "content_manifest_sha256",
            "built_agent_sha256",
            "compiler_executable_sha256",
            "arena_attestation_passed",
        },
        "rehearsal benchmark summary",
    )
    _validate_summary_descriptor(summary, "rehearsal benchmark summary")
    if (
        summary["format"] != "generals-bots.stage11-benchmark"
        or type(summary["version"]) is not int
        or summary["version"] != 3
        or type(summary["passed"]) is not bool
        or type(summary["arena_attestation_passed"]) is not bool
        or type(summary["ensemble"]) is not int
        or summary["ensemble"] != 8
    ):
        raise Stage12RehearsalError(
            "rehearsal benchmark summary identity/gates are invalid"
        )
    p99 = _finite_number(summary["p99_ms"], "rehearsal benchmark p99")
    target = _finite_number(
        summary["p99_target_ms"], "rehearsal benchmark p99 target"
    )
    if p99 < 0 or target != 100.0 or p99 > target:
        raise Stage12RehearsalError(
            "rehearsal benchmark summary latency is invalid"
        )
    for name in (
        "weight_sha256",
        "content_manifest_sha256",
        "built_agent_sha256",
        "compiler_executable_sha256",
    ):
        _require_sha256(summary[name], f"rehearsal benchmark {name}")
    return summary


def _validate_constraints_summary(value: Any) -> dict[str, Any]:
    summary = _require_exact_keys(
        value,
        {
            "path",
            "nbytes",
            "sha256",
            "document_sha256",
            "format",
            "version",
            "source",
            "verified_at",
            "exact_values",
            "fresh",
        },
        "rehearsal arena-constraints summary",
    )
    _validate_summary_descriptor(
        summary, "rehearsal arena-constraints summary"
    )
    if (
        summary["format"] != ARENA_FORMAT
        or type(summary["version"]) is not int
        or summary["version"] != ARENA_VERSION
        or summary["source"] != ARENA_SOURCE
        or type(summary["verified_at"]) is not str
        or type(summary["exact_values"]) is not bool
        or type(summary["fresh"]) is not bool
    ):
        raise Stage12RehearsalError(
            "rehearsal arena-constraints summary is invalid"
        )
    try:
        verified = datetime.fromisoformat(
            summary["verified_at"].replace("Z", "+00:00")
        )
    except ValueError as error:
        raise Stage12RehearsalError(
            "rehearsal arena verified_at is invalid"
        ) from error
    if verified.tzinfo is None or verified.utcoffset() is None:
        raise Stage12RehearsalError(
            "rehearsal arena verified_at must include a timezone"
        )
    return summary


def _derive_report_gates(
    rehearsal: SR.RehearsalReport,
    evaluation: Mapping[str, Any],
    benchmark: Mapping[str, Any],
    constraints: Mapping[str, Any],
    correctness: Mapping[str, Any] | None,
    *,
    quick: bool,
) -> dict[str, bool]:
    trained = rehearsal.archive.actor_source.trained_eligible
    compiler = bool(
        rehearsal.compiler.matches_required is True
        and rehearsal.compiler.arena_gxx_12_2
        and rehearsal.compiler.executable_sha256 is not None
    )
    clean_git = rehearsal.git is not None and rehearsal.git.clean
    correctness_compiler = (
        None
        if type(correctness) is not dict
        else correctness.get("compiler")
    )
    gates = {
        "full_profile": not quick,
        "trained_weights": trained,
        "rehearsal_passed": rehearsal.passed,
        "compiler_gxx_12_2": compiler,
        "clean_git": clean_git,
        "evaluation_passed": (
            evaluation["profile"] == FE.PROFILE_FULL
            and evaluation["gates_passed"] is True
        ),
        "evaluation_provenance_bound": (
            evaluation["provenance_bound"] is True
        ),
        "evaluation_actor_match": (
            evaluation["candidate_actor_export_sha256"]
            == rehearsal.archive.inspection.actor_export_sha256
        ),
        "evaluation_checkpoint_match": bool(
            trained
            and evaluation["candidate_checkpoint_sha256"]
            == rehearsal.archive.actor_source.source_sha256
        ),
        "evaluation_artifact_match": (
            evaluation["submission_content_manifest_sha256"]
            == rehearsal.archive.inspection.content_manifest_sha256
        ),
        "evaluation_compiler_match": (
            evaluation["cpp_compiler_sha256"]
            == rehearsal.compiler.executable_sha256
        ),
        "benchmark_passed": benchmark["passed"] is True,
        "benchmark_weights_match": (
            benchmark["weight_sha256"]
            == rehearsal.archive.inspection.actor_export_sha256
        ),
        "benchmark_artifact_match": (
            benchmark["content_manifest_sha256"]
            == rehearsal.archive.inspection.content_manifest_sha256
        ),
        "benchmark_compiler_match": (
            benchmark["compiler_executable_sha256"]
            == rehearsal.compiler.executable_sha256
        ),
        "benchmark_arena_attestation": (
            benchmark["arena_attestation_passed"] is True
        ),
        "benchmark_cpp_agent_match": (
            benchmark["built_agent_sha256"]
            == evaluation["cpp_built_agent_sha256"]
        ),
        "rehearsal_agent_match": bool(
            rehearsal.build.agent_sha256 is not None
            and rehearsal.build.agent_sha256
            == benchmark["built_agent_sha256"]
            == evaluation["cpp_built_agent_sha256"]
        ),
        "arena_constraints": (
            constraints["exact_values"] is True
            and constraints["fresh"] is True
        ),
        "correctness_and_parity_suite": bool(
            type(correctness) is dict
            and correctness["passed"] is True
            and correctness["git_commit"]
            == (rehearsal.git.commit if rehearsal.git is not None else None)
        ),
        "correctness_arena_attestation": bool(
            type(correctness) is dict
            and correctness["arena_attestation_before"]["passed"] is True
            and correctness["arena_attestation_after"]["passed"] is True
            and correctness["arena_requirements_stable"] is True
        ),
        "correctness_compiler_match": bool(
            type(correctness_compiler) is dict
            and correctness_compiler.get("resolved_path")
            == rehearsal.compiler.resolved_path
            and correctness_compiler.get("executable_sha256")
            == rehearsal.compiler.executable_sha256
        ),
    }
    gates["passed"] = all(gates.values())
    return gates


def build_report_document(
    rehearsal: SR.RehearsalReport,
    evaluation: Mapping[str, Any],
    benchmark: Mapping[str, Any],
    constraints: Mapping[str, Any],
    correctness: Mapping[str, Any] | None,
    *,
    quick: bool,
) -> dict[str, Any]:
    rehearsal_document = rehearsal.to_dict()
    reconstructed = _reconstruct_rehearsal(rehearsal_document)
    evaluation_summary = _validate_evaluation_summary(dict(evaluation))
    benchmark_summary = _validate_benchmark_summary(dict(benchmark))
    constraints_summary = _validate_constraints_summary(dict(constraints))
    correctness_summary = (
        None
        if correctness is None
        else validate_correctness_suite_document(dict(correctness))
    )
    if quick is not (correctness_summary is None):
        raise Stage12RehearsalError(
            "quick/full profile does not match correctness-suite evidence"
        )
    gates = _derive_report_gates(
        reconstructed,
        evaluation_summary,
        benchmark_summary,
        constraints_summary,
        correctness_summary,
        quick=quick,
    )
    document = {
        "format": REPORT_FORMAT,
        "version": REPORT_VERSION,
        "profile": "quick" if quick else "full",
        "candidate_id": evaluation_summary["candidate_id"],
        "artifact": copy.deepcopy(rehearsal_document["archive"]),
        "actor_provenance": reconstructed.archive.actor_source.to_dict(),
        "abi": dict(reconstructed.archive.inspection.actor_metadata),
        "git": copy.deepcopy(rehearsal_document["git"]),
        "compiler": copy.deepcopy(rehearsal_document["compiler"]),
        "rehearsal": rehearsal_document,
        "evidence": {
            "evaluation": evaluation_summary,
            "benchmark": benchmark_summary,
            "arena_constraints": constraints_summary,
            "correctness_suite": correctness_summary,
        },
        "gates": gates,
    }
    return validate_rehearsal_report_document(document)


def _same_json(left: Any, right: Any) -> bool:
    try:
        return FE.canonical_json_bytes(left) == FE.canonical_json_bytes(right)
    except (TypeError, ValueError):
        return False


def validate_rehearsal_report_document(value: Any) -> dict[str, Any]:
    """Strictly rebuild a Stage 12 report and every derived publication gate."""

    document = _require_exact_keys(
        value,
        {
            "format",
            "version",
            "profile",
            "candidate_id",
            "artifact",
            "actor_provenance",
            "abi",
            "git",
            "compiler",
            "rehearsal",
            "evidence",
            "gates",
        },
        "Stage 12 rehearsal report",
    )
    if (
        document["format"] != REPORT_FORMAT
        or type(document["version"]) is not int
        or document["version"] != REPORT_VERSION
        or document["profile"] not in {"quick", "full"}
        or type(document["candidate_id"]) is not str
        or not document["candidate_id"]
    ):
        raise Stage12RehearsalError(
            "Stage 12 rehearsal report identity is invalid"
        )
    rehearsal = _reconstruct_rehearsal(document["rehearsal"])
    canonical_rehearsal = rehearsal.to_dict()
    aliases = (
        ("artifact", canonical_rehearsal["archive"]),
        ("actor_provenance", rehearsal.archive.actor_source.to_dict()),
        ("abi", dict(rehearsal.archive.inspection.actor_metadata)),
        ("git", canonical_rehearsal["git"]),
        ("compiler", canonical_rehearsal["compiler"]),
    )
    for name, expected in aliases:
        if not _same_json(document[name], expected):
            raise Stage12RehearsalError(
                f"Stage 12 rehearsal report {name} alias mismatch"
            )
    evidence = _require_exact_keys(
        document["evidence"],
        {
            "evaluation",
            "benchmark",
            "arena_constraints",
            "correctness_suite",
        },
        "Stage 12 rehearsal report evidence",
    )
    evaluation = _validate_evaluation_summary(evidence["evaluation"])
    benchmark = _validate_benchmark_summary(evidence["benchmark"])
    constraints = _validate_constraints_summary(evidence["arena_constraints"])
    correctness = (
        None
        if evidence["correctness_suite"] is None
        else validate_correctness_suite_document(evidence["correctness_suite"])
    )
    quick = document["profile"] == "quick"
    if quick is not (correctness is None):
        raise Stage12RehearsalError(
            "Stage 12 report profile does not match correctness-suite evidence"
        )
    if document["candidate_id"] != evaluation["candidate_id"]:
        raise Stage12RehearsalError(
            "Stage 12 report candidate does not match evaluation evidence"
        )
    gates = _require_exact_keys(
        document["gates"], _REPORT_GATE_KEYS, "Stage 12 rehearsal gates"
    )
    if any(type(value) is not bool for value in gates.values()):
        raise Stage12RehearsalError(
            "Stage 12 rehearsal gates must all be booleans"
        )
    derived_gates = _derive_report_gates(
        rehearsal,
        evaluation,
        benchmark,
        constraints,
        correctness,
        quick=quick,
    )
    if not _same_json(gates, derived_gates):
        raise Stage12RehearsalError(
            "Stage 12 rehearsal gates do not match reconstructed evidence"
        )
    return document


def atomic_write_report(path: str | os.PathLike, document: Mapping[str, Any]) -> str:
    destination = Path(path)
    if destination.is_symlink():
        raise Stage12RehearsalError("report destination must not be a symlink")
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = FE.canonical_json_bytes(dict(document))
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        if destination.is_symlink():
            raise Stage12RehearsalError(
                "report destination became a symlink while writing"
            )
        os.replace(temporary, destination)
        temporary = None
        directory = os.open(destination.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()
    return hashlib.sha256(payload).hexdigest()


def _remove_published_report_if_unchanged(
    path: str | os.PathLike, expected_sha256: str
) -> bool:
    destination = Path(path)
    try:
        payload = _read_regular_bytes(destination)
    except (OSError, Stage12RehearsalError):
        return False
    if hashlib.sha256(payload).hexdigest() != expected_sha256:
        return False
    try:
        destination.unlink()
        directory = os.open(destination.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    except OSError:
        return False
    return True


def publish_rehearsal_report(
    report_path: str | os.PathLike,
    document: Mapping[str, Any],
    archive_path: str | os.PathLike,
    expected_inspection: SR.ArchiveInspection,
    *,
    write_fn=atomic_write_report,
    inspect_fn=SR.inspect_submission_archive,
) -> str:
    """Publish only while the rehearsed archive remains byte-for-byte exact."""

    validated = validate_rehearsal_report_document(dict(document))
    expected_document_sha256 = hashlib.sha256(
        FE.canonical_json_bytes(validated)
    ).hexdigest()
    try:
        before = inspect_fn(archive_path)
    except (OSError, RuntimeError, TypeError, ValueError) as error:
        raise Stage12RehearsalError(
            "could not reinspect submission archive before publication"
        ) from error
    if not _same_json(before.to_dict(), expected_inspection.to_dict()):
        raise Stage12RehearsalError(
            "submission archive changed before report publication"
        )
    written_sha256 = write_fn(report_path, validated)
    post_error: Exception | None = None
    try:
        after = inspect_fn(archive_path)
        if not _same_json(after.to_dict(), expected_inspection.to_dict()):
            post_error = Stage12RehearsalError(
                "submission archive changed after report publication"
            )
    except (OSError, RuntimeError, TypeError, ValueError) as error:
        post_error = Stage12RehearsalError(
            "could not reinspect submission archive after publication"
        )
        post_error.__cause__ = error
    if written_sha256 != expected_document_sha256 and post_error is None:
        post_error = Stage12RehearsalError(
            "atomic report writer returned the wrong document digest"
        )
    if post_error is not None:
        _remove_published_report_if_unchanged(
            report_path, expected_document_sha256
        )
        raise post_error
    return written_sha256


def _uint32(raw: str) -> int:
    value = int(raw)
    if not 0 <= value <= 0xFFFFFFFF:
        raise argparse.ArgumentTypeError("must be a uint32 integer")
    return value


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-directory",
        type=Path,
        default=DEFAULT_SOURCE_DIRECTORY,
    )
    parser.add_argument("--weights", type=Path, required=True)
    provenance = parser.add_mutually_exclusive_group(required=True)
    provenance.add_argument("--checkpoint", type=Path)
    provenance.add_argument("--fixture-seed", type=_uint32)
    provenance.add_argument("--unverified", action="store_true")
    parser.add_argument("--evaluation-report", type=Path, required=True)
    parser.add_argument("--benchmark-report", type=Path, required=True)
    parser.add_argument("--arena-constraints", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--compiler", default="g++")
    parser.add_argument("--suite-timeout-s", type=float, default=3600.0)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--require-final-gate", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        validate_source_provenance(args.source_directory, quick=args.quick)
        validate_output_paths(args)
        actor_source = actor_source_from_args(args)
        evaluation = validate_evaluation_report(args.evaluation_report)
        benchmark = validate_benchmark_report(
            args.benchmark_report, actor_source.actor_export_sha256
        )
        constraints = validate_arena_constraints(args.arena_constraints)
        correctness = (
            None
            if args.quick
            else run_correctness_suite(
                compiler=args.compiler,
                timeout_s=args.suite_timeout_s,
            )
        )
        with tempfile.TemporaryDirectory(prefix="generals-bots-stage12-stage-") as temporary:
            staged = stage_submission_tree(
                args.source_directory,
                args.weights,
                Path(temporary) / SR.SUBMISSION_ROOT,
            )
            rehearsal = SR.rehearse_submission(
                staged,
                args.archive,
                actor_source=actor_source,
                repository=REPO_ROOT,
                compiler=args.compiler,
                required_compiler_substring="12.2",
                require_trained=False,
            )
        document = build_report_document(
            rehearsal,
            evaluation,
            benchmark,
            constraints,
            correctness,
            quick=args.quick,
        )
        digest = publish_rehearsal_report(
            args.report,
            document,
            args.archive,
            rehearsal.archive.inspection,
        )
    except (OSError, RuntimeError, TypeError, ValueError) as error:
        print(f"stage12_rehearse: {error}", file=sys.stderr)
        return 2
    print(
        FE.canonical_json(
            {
                "archive": os.fspath(args.archive),
                "archive_sha256": rehearsal.archive.inspection.archive_sha256,
                "final_gate_passed": document["gates"]["passed"],
                "report": os.fspath(args.report),
                "report_sha256": digest,
            }
        )
    )
    if args.require_final_gate and not document["gates"]["passed"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
