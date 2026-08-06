#!/usr/bin/env python3
"""Run the exact Stage 12 C++ subprocess evaluation matrix.

The fast JAX matrix is the statistical evaluation.  This runner replays the
selected held-out boards across the packaged stdin/stdout boundary, with the
candidate in both seats, and emits canonical C++ rows plus immutable file and
runtime provenance.  ``--quick`` is a one-board/one-opponent wiring check and
is always final-gate ineligible.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import hashlib
import json
import math
import os
import re
import shutil
import stat
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, Mapping, Sequence

from competition import action_trace as AT
from competition.submission_fidelity import HarnessConfig
from competition import arena_attestation as AA
from competition.fixed_boards import (
    BOARD_GENERATION_CONTRACT,
    generate_evaluation_board as generate_fixed_board,
)
from competition.submission_rehearsal import (
    ActorSourceProvenance,
    MemberRecord,
    PRODUCTION_ALLOWLIST,
    SCRIPT_MEMBERS,
    SUBMISSION_ROOT,
    arena_gxx_12_2_version,
    unverified_actor_source,
    verified_checkpoint_actor_source,
)
from competition.subprocess_evaluation import (
    ProcessAgent,
    ProcessGameResult,
    play_paired_subprocess_games,
    to_final_evaluation_record,
)
from training import actor_export as AE
from training import final_evaluation as E


RUNNER_VERSION = 3
ENVELOPE_FORMAT = "generals-bots.stage12-cpp-evaluation"
ENVELOPE_VERSION = 3
CATALOG_FORMAT = "generals-bots.stage12-cpp-opponent-catalog"
CATALOG_VERSION = 2
CLEAN_BUILD_METHOD = "clean_temporary_allowlist_build_v1"
WEIGHTS_ENV = "GENBOT_ACTOR_WEIGHTS"
ENSEMBLE_ENV = "GENBOT_D4_ENSEMBLE"
PRODUCTION_RUNTIME_ENV = {
    "GENBOT_RUNTIME_DEADLINE_MS": "150",
    "GENBOT_RUNTIME_ENTER_FRACTION": "0.60",
    "GENBOT_RUNTIME_RECOVERY_FRACTION": "0.45",
    "GENBOT_RUNTIME_EMA_ALPHA": "0.35",
    "GENBOT_RUNTIME_MIN_SAMPLES": "2",
    "GENBOT_RUNTIME_COOLDOWN_FRAMES": "64",
}
RUNTIME_CONTROL_ENV = frozenset(
    {
        *PRODUCTION_RUNTIME_ENV,
        "GENBOT_DISABLE_SIMD",
        WEIGHTS_ENV,
        ENSEMBLE_ENV,
    }
)

# These are deliberately separate from the configured statistical opponent
# IDs. They exercise the actual bundled stdin/stdout implementations and do
# not claim JAX parity.
BUNDLED_REFERENCE_MEMBERS = {
    "expander_cpp": (
        "run.sh",
        "agent",
        "build.sh",
        "main.cpp",
        "agent.hpp",
    ),
    "expander_python": ("run.sh", "main.py", "agent.py"),
    "expander_rust": (
        "run.sh",
        "target/release/agent",
        "build.sh",
        "Cargo.toml",
        "Cargo.lock",
        "src/main.rs",
        "src/agent.rs",
    ),
}
BUNDLED_REFERENCE_IDS = tuple(BUNDLED_REFERENCE_MEMBERS)
_REFERENCE_EXECUTABLE_MEMBERS = frozenset(
    {"run.sh", "build.sh", "agent", "target/release/agent"}
)


def _environment_contract() -> dict[str, Any]:
    return {
        "ambient_variables_removed": sorted(RUNTIME_CONTROL_ENV),
        "candidate_runtime_environment": dict(sorted(PRODUCTION_RUNTIME_ENV.items())),
        "simd_policy": "auto-detect-enabled",
    }


def _clean_string(value: Any, context: str) -> str:
    if type(value) is not str or not value or value.strip() != value:
        raise ValueError(f"{context} must be a nonempty clean string")
    return value


def _reject_constant(token: str):
    raise ValueError(f"JSON contains invalid numeric constant {token}")


def _reject_duplicates(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"JSON contains duplicate key {key!r}")
        result[key] = value
    return result


def load_json(path: str | os.PathLike, context: str) -> Any:
    try:
        with Path(path).open("r", encoding="utf-8") as handle:
            return json.load(
                handle,
                parse_constant=_reject_constant,
                object_pairs_hook=_reject_duplicates,
            )
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"could not read {context}: {path}") from error


def file_sha256(path: str | os.PathLike) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def actor_export_sha256(path: str | os.PathLike) -> str:
    """Strictly parse an actor export and return its embedded payload digest."""

    before = file_sha256(path)
    parsed = AE.load_actor_export(path)
    after = file_sha256(path)
    if before != after:
        raise RuntimeError("actor export changed while it was parsed")
    return parsed.sha256


def _valid_sha256(value: Any) -> bool:
    return bool(
        type(value) is str
        and re.fullmatch(r"[0-9a-f]{64}", value) is not None
    )


def _arena_compiler_eligible(version: Any) -> bool:
    """Return whether a compiler banner identifies the arena g++ 12.2 ABI."""

    return arena_gxx_12_2_version(version)


def _execution_eligible(execution: Any, content_sha256: str) -> bool:
    if not isinstance(execution, Mapping):
        return False
    compiler = execution.get("compiler")
    agent = execution.get("agent")
    build = execution.get("build")
    return bool(
        execution.get("method") == CLEAN_BUILD_METHOD
        and execution.get("passed") is True
        and execution.get("content_manifest_sha256") == content_sha256
        and execution.get("arena_compiler_eligible") is True
        and type(compiler) is dict
        and _valid_sha256(compiler.get("sha256"))
        and type(compiler.get("path")) is str
        and bool(compiler.get("path"))
        and "g++" in Path(compiler.get("path")).name.lower()
        and _arena_compiler_eligible(compiler.get("version"))
        and compiler.get("arena_compatible") is True
        and type(agent) is dict
        and _valid_sha256(agent.get("sha256"))
        and type(agent.get("nbytes")) is int
        and agent.get("nbytes", 0) > 0
        and agent.get("mode") == "0755"
        and type(build) is dict
        and build.get("command") == ["./build.sh"]
        and build.get("returncode") == 0
        and _valid_sha256(build.get("stdout_sha256"))
        and _valid_sha256(build.get("stderr_sha256"))
    )


def _same_path(left: Path, right: Path) -> bool:
    try:
        return os.path.samefile(left, right)
    except (OSError, FileNotFoundError):
        return left.resolve(strict=False) == right.resolve(strict=False)


_AGENT_PROVENANCE_KEYS = {
    "agent_id",
    "run_sh",
    "env",
    "weights",
    "ensemble",
    "actor_source",
    "shipping_eligible",
    "submission_content",
    "execution",
}
_ACTOR_SOURCE_KEYS = {
    "actor_export_sha256",
    "environment_steps",
    "fixture_seed",
    "kind",
    "source_path",
    "source_sha256",
    "trained_eligible",
    "update_step",
}


def _validate_agent_provenance(value: Any, context: str) -> dict[str, Any]:
    if type(value) is not dict or set(value) != _AGENT_PROVENANCE_KEYS:
        raise ValueError(f"{context} fields mismatch")
    _clean_string(value["agent_id"], f"{context}.agent_id")
    run_sh = value["run_sh"]
    if (
        type(run_sh) is not dict
        or set(run_sh) != {"path", "sha256"}
        or type(run_sh["path"]) is not str
        or not run_sh["path"]
        or not _valid_sha256(run_sh["sha256"])
    ):
        raise ValueError(f"{context}.run_sh is invalid")
    if type(value["env"]) is not dict or any(
        type(name) is not str or type(item) is not str
        for name, item in value["env"].items()
    ):
        raise ValueError(f"{context}.env is invalid")
    weights = value["weights"]
    if weights is not None and (
        type(weights) is not dict
        or set(weights) != {"path", "sha256", "actor_export_sha256"}
        or type(weights["path"]) is not str
        or not weights["path"]
        or not _valid_sha256(weights["sha256"])
        or not _valid_sha256(weights["actor_export_sha256"])
    ):
        raise ValueError(f"{context}.weights is invalid")
    _normalize_ensemble(value["ensemble"], f"{context}.ensemble")
    actor_source = value["actor_source"]
    rebuilt_actor_source = None
    if actor_source is not None:
        if type(actor_source) is not dict or set(actor_source) != _ACTOR_SOURCE_KEYS:
            raise ValueError(f"{context}.actor_source fields mismatch")
        try:
            rebuilt_actor_source = ActorSourceProvenance(
                kind=actor_source["kind"],
                actor_export_sha256=actor_source["actor_export_sha256"],
                source_path=actor_source["source_path"],
                source_sha256=actor_source["source_sha256"],
                fixture_seed=actor_source["fixture_seed"],
                update_step=actor_source["update_step"],
                environment_steps=actor_source["environment_steps"],
            )
        except (TypeError, ValueError) as error:
            raise ValueError(f"{context}.actor_source is invalid") from error
        if rebuilt_actor_source.to_dict() != actor_source:
            raise ValueError(f"{context}.actor_source derived fields mismatch")
    if type(value["shipping_eligible"]) is not bool:
        raise ValueError(f"{context}.shipping_eligible must be a bool")
    submission = value["submission_content"]
    if submission is not None:
        if (
            type(submission) is not dict
            or set(submission) != {"content_manifest_sha256", "members"}
            or not _valid_sha256(submission["content_manifest_sha256"])
            or type(submission["members"]) is not list
            or len(submission["members"]) != len(PRODUCTION_ALLOWLIST)
        ):
            raise ValueError(f"{context}.submission_content is invalid")
        rebuilt_members = []
        for index, (name, member) in enumerate(
            zip(PRODUCTION_ALLOWLIST, submission["members"], strict=True)
        ):
            if type(member) is not dict or set(member) != {
                "mode",
                "nbytes",
                "path",
                "sha256",
            }:
                raise ValueError(f"{context}.submission member fields mismatch")
            expected_mode = "0755" if name in SCRIPT_MEMBERS else "0644"
            if member["mode"] != expected_mode:
                raise ValueError(f"{context}.submission member mode mismatch")
            try:
                rebuilt = MemberRecord(
                    path=f"{SUBMISSION_ROOT}/{name}",
                    nbytes=member["nbytes"],
                    sha256=member["sha256"],
                    mode=int(expected_mode, 8),
                ).content_dict()
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"{context}.submission member[{index}] is invalid"
                ) from error
            if rebuilt != member:
                raise ValueError(f"{context}.submission member identity mismatch")
            rebuilt_members.append(rebuilt)
        if submission["content_manifest_sha256"] != E.canonical_sha256(
            rebuilt_members
        ):
            raise ValueError(f"{context}.submission manifest digest mismatch")
    if actor_source is not None:
        if weights is None or submission is None:
            raise ValueError(f"{context}.actor_source is not bound to packaged weights")
        if (
            actor_source["actor_export_sha256"]
            != weights["actor_export_sha256"]
        ):
            raise ValueError(f"{context}.actor-export digest relationship mismatch")
    if submission is not None:
        if weights is None:
            raise ValueError(f"{context}.submission requires explicit weights")
        members_by_path = {
            member["path"]: member for member in submission["members"]
        }
        if (
            members_by_path[f"{SUBMISSION_ROOT}/weights.bin"]["sha256"]
            != weights["sha256"]
            or members_by_path[f"{SUBMISSION_ROOT}/run.sh"]["sha256"]
            != run_sh["sha256"]
        ):
            raise ValueError(f"{context}.submission file relationships mismatch")
    execution = value["execution"]
    if execution is not None:
        if type(execution) is not dict or set(execution) != {
            "method",
            "passed",
            "content_manifest_sha256",
            "arena_compiler_eligible",
            "compiler",
            "build",
            "agent",
        }:
            raise ValueError(f"{context}.execution fields mismatch")
        compiler = execution["compiler"]
        build = execution["build"]
        agent = execution["agent"]
        if (
            type(compiler) is not dict
            or set(compiler)
            != {
                "requested",
                "path",
                "sha256",
                "version",
                "arena_compatible",
            }
            or type(build) is not dict
            or set(build)
            != {"command", "returncode", "stdout_sha256", "stderr_sha256"}
            or type(agent) is not dict
            or set(agent) != {"sha256", "nbytes", "mode"}
        ):
            raise ValueError(f"{context}.execution nested fields mismatch")
        if (
            execution["method"] != CLEAN_BUILD_METHOD
            or execution["passed"] is not True
            or not _valid_sha256(execution["content_manifest_sha256"])
            or type(execution["arena_compiler_eligible"]) is not bool
            or type(compiler["requested"]) is not str
            or not compiler["requested"]
            or type(compiler["path"]) is not str
            or not compiler["path"]
            or not _valid_sha256(compiler["sha256"])
            or type(compiler["version"]) is not str
            or not compiler["version"]
            or type(compiler["arena_compatible"]) is not bool
            or compiler["arena_compatible"]
            != _arena_compiler_eligible(compiler["version"])
            or execution["arena_compiler_eligible"]
            is not compiler["arena_compatible"]
            or build["command"] != ["./build.sh"]
            or build["returncode"] != 0
            or not _valid_sha256(build["stdout_sha256"])
            or not _valid_sha256(build["stderr_sha256"])
            or not _valid_sha256(agent["sha256"])
            or type(agent["nbytes"]) is not int
            or agent["nbytes"] <= 0
            or agent["mode"] != "0755"
        ):
            raise ValueError(f"{context}.execution values are invalid")
    content_sha256 = None if submission is None else submission["content_manifest_sha256"]
    derived_shipping_eligible = bool(
        weights is not None
        and value["ensemble"] == 8
        and rebuilt_actor_source is not None
        and rebuilt_actor_source.trained_eligible
        and submission is not None
        and all(
            value["env"].get(name) == expected
            for name, expected in PRODUCTION_RUNTIME_ENV.items()
        )
        and "GENBOT_DISABLE_SIMD" not in value["env"]
        and _execution_eligible(execution, content_sha256)
    )
    if value["shipping_eligible"] is not derived_shipping_eligible:
        raise ValueError(f"{context}.shipping_eligible derived value mismatch")
    return value


def _validate_input_file_bindings(
    input_files: Mapping[str, Mapping[str, str]],
    candidate: Mapping[str, Any],
    opponents: Sequence[Mapping[str, Any]],
    references: Sequence[Mapping[str, Any]],
) -> None:
    roles = {
        key.split(":", 1)[1]
        for key in input_files
        if ":" in key
    }
    required_roles = {"manifest", "config", "opponent catalog"}
    if not required_roles <= roles:
        raise ValueError(
            "C++ input_files missing core roles: "
            f"{sorted(required_roles - roles)}"
        )
    descriptors = tuple(input_files.values())

    def has_exact(path: Any, sha256: Any) -> bool:
        return any(
            evidence["path"] == path and evidence["sha256"] == sha256
            for evidence in descriptors
        )

    def has_member(path: str, sha256: str) -> bool:
        name = PurePosixPath(path).name
        return any(
            Path(evidence["path"]).name == name
            and evidence["sha256"] == sha256
            for evidence in descriptors
        )

    for context, agent in (
        ("candidate", candidate),
        *(
            (f"opponent {opponent['agent_id']!r}", opponent)
            for opponent in opponents
        ),
    ):
        run_sh = agent["run_sh"]
        if not has_member("run.sh", run_sh["sha256"]):
            raise ValueError(f"C++ input_files do not bind {context} run.sh")
        weights = agent["weights"]
        if weights is not None and not has_exact(
            weights["path"], weights["sha256"]
        ):
            raise ValueError(f"C++ input_files do not bind {context} weights")
        actor_source = agent["actor_source"]
        if (
            actor_source is not None
            and actor_source["source_path"] is not None
            and not has_exact(
                actor_source["source_path"], actor_source["source_sha256"]
            )
        ):
            raise ValueError(f"C++ input_files do not bind {context} checkpoint")
        submission = agent["submission_content"]
        if submission is not None:
            for member in submission["members"]:
                is_weights = PurePosixPath(member["path"]).name == "weights.bin"
                bound = (
                    has_exact(weights["path"], member["sha256"])
                    if is_weights and weights is not None
                    else has_member(member["path"], member["sha256"])
                )
                if not bound:
                    raise ValueError(
                        f"C++ input_files do not bind {context} submission member"
                    )
    for reference in references:
        reference_id = reference["reference_id"]
        for member in reference["members"]:
            if not has_exact(member["path"], member["sha256"]):
                raise ValueError(
                    "C++ input_files do not bind bundled reference "
                    f"{reference_id!r} member {member['relative_path']!r}"
                )


def _validate_provenance(
    provenance: Any, *, profile: str, max_turn: int
) -> dict[str, Any]:
    expected = {
        "arena_runtime",
        "board_generation_contract",
        "candidate",
        "environment_contract",
        "input_files",
        "opponents",
        "opponent_scope",
        "opponent_scope_sha256",
        "references",
        "reference_scope",
        "reference_scope_sha256",
        "profile",
        "runner_version",
        "runtime_config",
    }
    if type(provenance) is not dict:
        raise ValueError("C++ provenance must be an object")
    actual = set(provenance)
    if actual != expected:
        raise ValueError(
            "C++ provenance fields mismatch: "
            f"missing={sorted(expected - actual)}, extra={sorted(actual - expected)}"
        )
    if provenance["board_generation_contract"] != BOARD_GENERATION_CONTRACT:
        raise ValueError("C++ board-generation contract mismatch")
    if provenance["runner_version"] != RUNNER_VERSION:
        raise ValueError("C++ runner version mismatch")
    if provenance["profile"] != profile:
        raise ValueError("C++ provenance profile mismatch")
    if provenance["environment_contract"] != _environment_contract():
        raise ValueError("C++ environment contract mismatch")
    runtime_attestation = AA.ArenaRuntimeAttestation.from_dict(
        provenance["arena_runtime"]
    )
    if runtime_attestation.to_dict() != provenance["arena_runtime"]:
        raise ValueError("C++ arena-runtime attestation is not canonical")
    if provenance["runtime_config"] != _runtime_config(
        HarnessConfig(), max_turn
    ):
        raise ValueError("C++ runtime provenance mismatch")
    _validate_agent_provenance(provenance["candidate"], "C++ candidate provenance")
    opponents = provenance["opponents"]
    if type(opponents) is not list:
        raise ValueError("C++ opponent provenance must be an array")
    for index, opponent in enumerate(opponents):
        _validate_agent_provenance(opponent, f"C++ opponent provenance[{index}]")
    references = provenance["references"]
    if type(references) is not list:
        raise ValueError("C++ bundled reference provenance must be an array")
    for index, reference in enumerate(references):
        _validate_reference_provenance(
            reference, f"C++ bundled reference provenance[{index}]"
        )
    expected_reference_scope = list(
        BUNDLED_REFERENCE_IDS
        if profile == E.PROFILE_FULL
        else BUNDLED_REFERENCE_IDS[:1]
    )
    reference_scope = provenance["reference_scope"]
    if reference_scope != expected_reference_scope:
        raise ValueError(
            "C++ bundled reference scope must cover every required process agent"
        )
    if [reference["reference_id"] for reference in references] != reference_scope:
        raise ValueError("C++ bundled reference provenance does not match its scope")
    if provenance["reference_scope_sha256"] != E.canonical_sha256(reference_scope):
        raise ValueError("C++ bundled reference scope SHA-256 mismatch")
    input_files = provenance["input_files"]
    if type(input_files) is not dict or not input_files:
        raise ValueError("C++ input_files must be a nonempty object")
    for key, evidence in input_files.items():
        if (
            type(key) is not str
            or not key
            or type(evidence) is not dict
            or set(evidence) != {"path", "sha256"}
            or type(evidence["path"]) is not str
            or not evidence["path"]
            or not _valid_sha256(evidence["sha256"])
        ):
            raise ValueError("C++ input_files evidence is invalid")
    _validate_input_file_bindings(
        input_files, provenance["candidate"], opponents, references
    )
    return provenance


def validate_output_path(
    output: str | os.PathLike,
    protected: Iterable[tuple[str, str | os.PathLike]],
) -> None:
    destination = Path(output)
    if destination.is_symlink():
        raise ValueError("C++ evaluation output must not be a symlink")
    for role, path in protected:
        if _same_path(destination, Path(path)):
            raise ValueError(f"C++ evaluation output aliases {role}: {path}")


def atomic_write_json(path: str | os.PathLike, value: Any) -> str:
    destination = Path(path)
    if destination.is_symlink():
        raise ValueError("C++ evaluation output must not be a symlink")
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = E.canonical_json_bytes(value)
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
            raise ValueError("C++ evaluation output became a symlink")
        os.replace(temporary, destination)
        temporary = None
        descriptor = os.open(destination.parent, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()
    return hashlib.sha256(payload).hexdigest()


def _resolve_file(raw: Any, base: Path, context: str) -> Path:
    if type(raw) is not str or not raw:
        raise ValueError(f"{context} must be a nonempty path string")
    path = Path(raw)
    path = path if path.is_absolute() else base / path
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def _normalize_env(raw: Any, context: str) -> dict[str, str]:
    if raw is None:
        return {}
    if type(raw) is not dict:
        raise TypeError(f"{context} env must be an object")
    normalized: dict[str, str] = {}
    for name, value in raw.items():
        if type(name) is not str or not name or "\x00" in name or "=" in name:
            raise ValueError(f"{context} env contains an invalid name")
        if type(value) is not str or "\x00" in value:
            raise ValueError(f"{context} env values must be strings")
        normalized[name] = value
    return dict(sorted(normalized.items()))


def _normalize_ensemble(raw: Any, context: str) -> int | None:
    if raw is None:
        return None
    if type(raw) is not int or raw not in (1, 2, 4, 8):
        raise ValueError(f"{context} ensemble must be one of 1, 2, 4, or 8")
    return raw


def _submission_content_manifest(
    run_sh: Path, weights: Path
) -> dict[str, Any]:
    root = run_sh.parent
    members = []
    files = []
    for name in PRODUCTION_ALLOWLIST:
        path = weights if name == "weights.bin" else root / name
        try:
            info = path.lstat()
        except OSError as error:
            raise ValueError(f"candidate submission member is missing: {path}") from error
        if stat.S_ISLNK(info.st_mode) or not stat.S_ISREG(info.st_mode):
            raise ValueError(f"candidate submission member is not regular: {path}")
        if name == "run.sh" and path.resolve() != run_sh:
            raise ValueError("candidate run_sh must be the packaged run.sh")
        if name in SCRIPT_MEMBERS and not info.st_mode & stat.S_IXUSR:
            raise ValueError(f"candidate submission script is not executable: {path}")
        before = file_sha256(path)
        after_info = path.stat()
        after = file_sha256(path)
        if (
            before != after
            or info.st_ino != after_info.st_ino
            or info.st_mode != after_info.st_mode
            or info.st_size != after_info.st_size
            or info.st_mtime_ns != after_info.st_mtime_ns
        ):
            raise RuntimeError(f"candidate submission member changed while hashing: {path}")
        mode = 0o755 if name in SCRIPT_MEMBERS else 0o644
        member = MemberRecord(
            path=f"{SUBMISSION_ROOT}/{name}",
            nbytes=info.st_size,
            sha256=before,
            mode=mode,
        )
        members.append(member.content_dict())
        files.append((f"candidate submission {name}", path.resolve()))
    return {
        "content_manifest_sha256": E.canonical_sha256(members),
        "members": members,
        "protected_files": files,
    }


@dataclass(frozen=True)
class AgentInput:
    """Resolved process input and the file-bound provenance used to create it."""

    agent_id: str
    run_sh: Path
    env: Mapping[str, str]
    weights: Path | None = None
    ensemble: int | None = None
    actor_source: ActorSourceProvenance | None = None
    execution: Mapping[str, Any] | None = None
    bind_submission: bool = dataclasses.field(
        default=False, repr=False, compare=False
    )
    submission_content: Mapping[str, Any] | None = dataclasses.field(
        default=None, init=False, compare=False
    )

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "agent_id", _clean_string(self.agent_id, "agent_id")
        )
        run_sh = Path(self.run_sh).resolve()
        if not run_sh.is_file():
            raise FileNotFoundError(run_sh)
        object.__setattr__(self, "run_sh", run_sh)
        env = _normalize_env(dict(self.env), f"agent {self.agent_id!r}")
        weights = None if self.weights is None else Path(self.weights).resolve()
        if weights is not None and not weights.is_file():
            raise FileNotFoundError(weights)
        ensemble = _normalize_ensemble(
            self.ensemble, f"agent {self.agent_id!r}"
        )
        if type(self.bind_submission) is not bool:
            raise TypeError("bind_submission must be a bool")
        if self.actor_source is not None or self.bind_submission:
            if "GENBOT_DISABLE_SIMD" in env:
                raise ValueError("bound submission cannot disable runtime SIMD")
            for name, expected in PRODUCTION_RUNTIME_ENV.items():
                configured = env.get(name)
                if configured is not None and configured != expected:
                    raise ValueError(
                        f"bound submission {name} conflicts with production default"
                    )
                env[name] = expected
        if weights is not None:
            configured = env.get(WEIGHTS_ENV)
            if configured is not None and Path(configured).resolve() != weights:
                raise ValueError(
                    f"agent {self.agent_id!r} weights conflicts with env"
                )
            env[WEIGHTS_ENV] = os.fspath(weights)
        if ensemble is not None:
            configured_ensemble = env.get(ENSEMBLE_ENV)
            if configured_ensemble is not None and configured_ensemble != str(ensemble):
                raise ValueError(
                    f"agent {self.agent_id!r} ensemble conflicts with env"
                )
            env[ENSEMBLE_ENV] = str(ensemble)
        object.__setattr__(self, "env", dict(sorted(env.items())))
        object.__setattr__(self, "weights", weights)
        object.__setattr__(self, "ensemble", ensemble)
        if self.actor_source is not None:
            if not isinstance(self.actor_source, ActorSourceProvenance):
                raise TypeError("actor_source must be ActorSourceProvenance")
            if weights is None:
                raise ValueError("actor_source requires an explicit weights file")
            if self.actor_source.actor_export_sha256 != actor_export_sha256(weights):
                raise ValueError(
                    "actor_source digest does not match the explicit weights file"
                )
        if self.actor_source is not None or self.bind_submission:
            if weights is None:
                raise ValueError("bound submission requires an explicit weights file")
            object.__setattr__(
                self,
                "submission_content",
                _submission_content_manifest(run_sh, weights),
            )
        if self.execution is not None and not isinstance(self.execution, Mapping):
            raise TypeError("execution provenance must be a mapping")
        if self.execution is not None:
            object.__setattr__(self, "execution", dict(self.execution))

    @property
    def shipping_eligible(self) -> bool:
        content_sha256 = (
            None
            if self.submission_content is None
            else self.submission_content["content_manifest_sha256"]
        )
        return bool(
            self.weights is not None
            and self.ensemble == 8
            and self.actor_source is not None
            and self.actor_source.trained_eligible
            and self.submission_content is not None
            and content_sha256 is not None
            and all(self.env.get(name) == value for name, value in PRODUCTION_RUNTIME_ENV.items())
            and "GENBOT_DISABLE_SIMD" not in self.env
            and _execution_eligible(self.execution, content_sha256)
        )

    @property
    def process_agent(self) -> ProcessAgent:
        return ProcessAgent(
            self.agent_id,
            self.run_sh,
            self.env,
            tuple(sorted(RUNTIME_CONTROL_ENV)),
        )

    @property
    def protected_files(self) -> tuple[tuple[str, Path], ...]:
        if self.submission_content is None:
            files = [(f"agent {self.agent_id!r} run.sh", self.run_sh)]
            if self.weights is not None:
                files.append((f"agent {self.agent_id!r} weights", self.weights))
        else:
            files = list(self.submission_content["protected_files"])
        if self.actor_source is not None and self.actor_source.source_path is not None:
            files.append(
                (
                    f"agent {self.agent_id!r} checkpoint",
                    Path(self.actor_source.source_path).resolve(),
                )
            )
        return tuple(files)

    def provenance(self) -> dict[str, Any]:
        return {
            "agent_id": self.agent_id,
            "run_sh": {
                "path": os.fspath(self.run_sh),
                "sha256": file_sha256(self.run_sh),
            },
            "env": dict(self.env),
            "weights": (
                None
                if self.weights is None
                else {
                    "path": os.fspath(self.weights),
                    "sha256": file_sha256(self.weights),
                    "actor_export_sha256": actor_export_sha256(self.weights),
                }
            ),
            "ensemble": self.ensemble,
            "actor_source": (
                None if self.actor_source is None else self.actor_source.to_dict()
            ),
            "shipping_eligible": self.shipping_eligible,
            "submission_content": (
                None
                if self.submission_content is None
                else {
                    "content_manifest_sha256": self.submission_content[
                        "content_manifest_sha256"
                    ],
                    "members": self.submission_content["members"],
                }
            ),
            "execution": None if self.execution is None else dict(self.execution),
        }


_REFERENCE_PROVENANCE_KEYS = {
    "reference_id",
    "run_sh",
    "env",
    "content_manifest_sha256",
    "members",
}
_REFERENCE_MEMBER_KEYS = {
    "path",
    "relative_path",
    "sha256",
    "nbytes",
    "mode",
}


def _reference_content_manifest(
    reference_id: str, run_sh: Path
) -> dict[str, Any]:
    """Hash every source/runtime member needed by one bundled reference."""

    if reference_id not in BUNDLED_REFERENCE_MEMBERS:
        raise ValueError(f"unknown bundled reference ID {reference_id!r}")
    root = Path(run_sh).resolve().parent
    if Path(run_sh).resolve() != (root / "run.sh").resolve():
        raise ValueError("bundled reference run_sh must be its root run.sh")
    members = []
    protected = []
    for relative_path in BUNDLED_REFERENCE_MEMBERS[reference_id]:
        path = root / relative_path
        try:
            info = path.lstat()
        except OSError as error:
            raise ValueError(
                f"bundled reference {reference_id!r} member is missing: {path}"
            ) from error
        if stat.S_ISLNK(info.st_mode) or not stat.S_ISREG(info.st_mode):
            raise ValueError(
                f"bundled reference {reference_id!r} member is not regular: {path}"
            )
        executable = relative_path in _REFERENCE_EXECUTABLE_MEMBERS
        if executable and not info.st_mode & stat.S_IXUSR:
            raise ValueError(
                f"bundled reference {reference_id!r} member is not executable: {path}"
            )
        before = file_sha256(path)
        after_info = path.stat()
        after = file_sha256(path)
        if before != after or info.st_ino != after_info.st_ino:
            raise RuntimeError(
                f"bundled reference {reference_id!r} changed while hashing: {path}"
            )
        members.append(
            {
                "path": os.fspath(path.resolve()),
                "relative_path": relative_path,
                "sha256": before,
                "nbytes": info.st_size,
                "mode": f"{stat.S_IMODE(info.st_mode):04o}",
            }
        )
        protected.append(
            (f"bundled reference {reference_id!r} {relative_path}", path.resolve())
        )
    return {
        "content_manifest_sha256": E.canonical_sha256(members),
        "members": members,
        "protected_files": tuple(protected),
    }


def _reference_provenance(reference: AgentInput) -> dict[str, Any]:
    if (
        reference.agent_id not in BUNDLED_REFERENCE_MEMBERS
        or reference.weights is not None
        or reference.ensemble is not None
        or reference.actor_source is not None
        or reference.submission_content is not None
    ):
        raise ValueError("bundled references must be unweighted process agents")
    content = _reference_content_manifest(reference.agent_id, reference.run_sh)
    return {
        "reference_id": reference.agent_id,
        "run_sh": {
            "path": os.fspath(reference.run_sh),
            "sha256": file_sha256(reference.run_sh),
        },
        "env": dict(reference.env),
        "content_manifest_sha256": content["content_manifest_sha256"],
        "members": content["members"],
    }


def _validate_reference_provenance(
    value: Any, context: str
) -> dict[str, Any]:
    if type(value) is not dict or set(value) != _REFERENCE_PROVENANCE_KEYS:
        raise ValueError(f"{context} fields mismatch")
    reference_id = _clean_string(value["reference_id"], f"{context}.reference_id")
    expected_members = BUNDLED_REFERENCE_MEMBERS.get(reference_id)
    if expected_members is None:
        raise ValueError(f"{context} has an unknown bundled reference ID")
    run_sh = value["run_sh"]
    if (
        type(run_sh) is not dict
        or set(run_sh) != {"path", "sha256"}
        or type(run_sh["path"]) is not str
        or not run_sh["path"]
        or not _valid_sha256(run_sh["sha256"])
    ):
        raise ValueError(f"{context}.run_sh is invalid")
    if type(value["env"]) is not dict or any(
        type(name) is not str or type(item) is not str
        for name, item in value["env"].items()
    ):
        raise ValueError(f"{context}.env is invalid")
    members = value["members"]
    if type(members) is not list or len(members) != len(expected_members):
        raise ValueError(f"{context}.members is invalid")
    for relative_path, member in zip(expected_members, members, strict=True):
        executable = relative_path in _REFERENCE_EXECUTABLE_MEMBERS
        mode = member.get("mode") if type(member) is dict else None
        if (
            type(member) is not dict
            or set(member) != _REFERENCE_MEMBER_KEYS
            or member["relative_path"] != relative_path
            or type(member["path"]) is not str
            or not member["path"]
            or not Path(member["path"]).is_absolute()
            or not _valid_sha256(member["sha256"])
            or type(member["nbytes"]) is not int
            or member["nbytes"] <= 0
            or type(mode) is not str
            or len(mode) != 4
            or any(character not in "01234567" for character in mode)
            or bool(int(mode, 8) & stat.S_IXUSR) != executable
        ):
            raise ValueError(f"{context} member {relative_path!r} is invalid")
    first = members[0]
    if (
        first["relative_path"] != "run.sh"
        or first["path"] != run_sh["path"]
        or first["sha256"] != run_sh["sha256"]
    ):
        raise ValueError(f"{context}.run_sh is not bound to its member manifest")
    if value["content_manifest_sha256"] != E.canonical_sha256(members):
        raise ValueError(f"{context} content manifest SHA-256 mismatch")
    return value


_CHECKPOINT_PARITY_CATEGORIES = frozenset(
    {
        E.CATEGORY_LATEST,
        E.CATEGORY_PROTECTED,
        E.CATEGORY_EXPLOITER,
        E.CATEGORY_HARD,
    }
)


def _member_hashes(value: Any) -> dict[str, str] | None:
    if type(value) is not dict or type(value.get("members")) is not list:
        return None
    result: dict[str, str] = {}
    for member in value["members"]:
        if type(member) is not dict:
            return None
        path = member.get("path")
        digest = member.get("sha256")
        if type(path) is not str or not _valid_sha256(digest) or path in result:
            return None
        result[path] = digest
    return result


def _opponents_implementation_bound(
    config: E.EvaluationConfig,
    candidate: Mapping[str, Any],
    opponents: Sequence[Mapping[str, Any]],
) -> bool:
    """Verify one clean binary/source implementation with exact actor swaps."""

    candidate_submission = candidate.get("submission_content")
    candidate_members = _member_hashes(candidate_submission)
    candidate_execution = candidate.get("execution")
    if (
        candidate_members is None
        or type(candidate_execution) is not dict
        or type(candidate_execution.get("agent")) is not dict
        or candidate_execution.get("passed") is not True
    ):
        return False
    candidate_agent_sha = candidate_execution["agent"].get("sha256")
    candidate_compiler = candidate_execution.get("compiler")
    if (
        not _valid_sha256(candidate_agent_sha)
        or type(candidate_compiler) is not dict
        or not _valid_sha256(candidate_compiler.get("sha256"))
    ):
        return False
    expected_ids = []
    seen_actor_digests: set[str] = set()
    for opponent in opponents:
        if type(opponent) is not dict:
            return False
        opponent_id = opponent.get("agent_id")
        if type(opponent_id) is not str or opponent_id not in config.opponent_map:
            return False
        expected_ids.append(opponent_id)
        if config.opponent_map[opponent_id].category not in _CHECKPOINT_PARITY_CATEGORIES:
            return False
        weights = opponent.get("weights")
        submission = opponent.get("submission_content")
        execution = opponent.get("execution")
        members = _member_hashes(submission)
        if (
            type(weights) is not dict
            or opponent.get("ensemble") != 8
            or opponent.get("actor_source") is not None
            or members is None
            or type(execution) is not dict
            or type(execution.get("agent")) is not dict
            or type(execution.get("compiler")) is not dict
            or execution.get("passed") is not True
            or execution["agent"].get("sha256") != candidate_agent_sha
            or execution["compiler"].get("sha256")
            != candidate_compiler.get("sha256")
        ):
            return False
        actor_digest = weights.get("actor_export_sha256")
        if not _valid_sha256(actor_digest) or actor_digest in seen_actor_digests:
            return False
        seen_actor_digests.add(actor_digest)
        expected_env = {
            **PRODUCTION_RUNTIME_ENV,
            WEIGHTS_ENV: weights.get("path"),
            ENSEMBLE_ENV: "8",
        }
        if opponent.get("env") != dict(sorted(expected_env.items())):
            return False
        weight_member = f"{SUBMISSION_ROOT}/weights.bin"
        if (
            members.get(weight_member) != weights.get("sha256")
            or set(members) != set(candidate_members)
            or any(
                members[path] != digest
                for path, digest in candidate_members.items()
                if path != weight_member
            )
        ):
            return False
    return bool(
        expected_ids
        and expected_ids
        == [opponent.get("agent_id") for opponent in opponents]
    )


def _bind_full_opponents(
    candidate: AgentInput,
    opponents: Mapping[str, AgentInput],
    config: E.EvaluationConfig,
) -> dict[str, AgentInput]:
    """Run authenticated network opponents through the candidate implementation."""

    candidate_members = _member_hashes(candidate.submission_content)
    if candidate_members is None:
        raise ValueError("full C++ candidate submission content is missing")
    weight_member = f"{SUBMISSION_ROOT}/weights.bin"
    bound: dict[str, AgentInput] = {}
    for opponent_id, opponent in opponents.items():
        category = config.opponent_map[opponent_id].category
        expected_env = {
            **PRODUCTION_RUNTIME_ENV,
            WEIGHTS_ENV: None
            if opponent.weights is None
            else os.fspath(opponent.weights),
            ENSEMBLE_ENV: "8",
        }
        opponent_members = _member_hashes(opponent.submission_content)
        if (
            category not in _CHECKPOINT_PARITY_CATEGORIES
            or opponent.weights is None
            or opponent.ensemble != 8
            or opponent.actor_source is not None
            or opponent.env != dict(sorted(expected_env.items()))
            or opponent_members is None
            or set(opponent_members) != set(candidate_members)
            or any(
                opponent_members[path] != digest
                for path, digest in candidate_members.items()
                if path != weight_member
            )
        ):
            raise ValueError(
                "full C++ parity opponents must be checkpoint-backed network "
                "actors with the exact candidate sources, explicit eight-way "
                "weights, and no environment overrides"
            )
        bound[opponent_id] = AgentInput(
            opponent_id,
            candidate.run_sh,
            {},
            opponent.weights,
            8,
            execution=candidate.execution,
            bind_submission=True,
        )
    return bound


def validate_export(
    weights: str | os.PathLike,
    checkpoint: str | os.PathLike | None = None,
) -> ActorSourceProvenance:
    """Authenticate an actor export and classify its final-gate eligibility."""

    if checkpoint is None:
        return unverified_actor_source(weights)
    return verified_checkpoint_actor_source(weights, checkpoint)


def _process_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


@contextlib.contextmanager
def clean_built_candidate(
    candidate: AgentInput,
    *,
    compiler: str | os.PathLike = "g++",
    timeout_s: float = 120.0,
    run_fn=None,
):
    """Stage authenticated sources, build once, and run that exact binary.

    The temporary directory receives only the production allowlist.  In
    particular, an ignored or stale ``agent`` beside the original sources can
    never satisfy this attestation.
    """

    if candidate.submission_content is None or candidate.weights is None:
        raise ValueError(
            "clean candidate build requires authenticated submission content"
        )
    if isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float)):
        raise TypeError("build timeout must be numeric")
    if not math.isfinite(float(timeout_s)) or timeout_s <= 0:
        raise ValueError("build timeout must be positive and finite")
    requested_compiler = os.fspath(compiler)
    resolved_raw = shutil.which(requested_compiler)
    if resolved_raw is None:
        raise ValueError(f"candidate compiler was not found: {requested_compiler}")
    resolved_compiler = Path(resolved_raw).resolve()
    if not resolved_compiler.is_file():
        raise ValueError(
            f"candidate compiler is not a regular file: {resolved_compiler}"
        )
    compiler_sha256 = file_sha256(resolved_compiler)
    invoke = subprocess.run if run_fn is None else run_fn
    common = {
        "capture_output": True,
        "text": True,
        "timeout": float(timeout_s),
        "check": False,
    }
    try:
        version_result = invoke([os.fspath(resolved_compiler), "--version"], **common)
    except subprocess.TimeoutExpired as error:
        raise RuntimeError("candidate compiler version check timed out") from error
    version_stdout = _process_text(version_result.stdout)
    version_stderr = _process_text(version_result.stderr)
    if version_result.returncode != 0:
        raise RuntimeError("candidate compiler version check failed")
    compiler_version = (version_stdout or version_stderr).strip()
    if not compiler_version:
        raise RuntimeError("candidate compiler returned an empty version banner")
    arena_compatible = _arena_compiler_eligible(compiler_version)

    with tempfile.TemporaryDirectory(prefix="stage12-cpp-clean-") as temporary:
        staged_root = Path(temporary) / SUBMISSION_ROOT
        staged_root.mkdir(mode=0o755)
        for name in PRODUCTION_ALLOWLIST:
            source = (
                candidate.weights
                if name == "weights.bin"
                else candidate.run_sh.parent / name
            )
            destination = staged_root / name
            shutil.copyfile(source, destination)
            destination.chmod(0o755 if name in SCRIPT_MEMBERS else 0o644)
        staged_run_sh = staged_root / "run.sh"
        staged_weights = staged_root / "weights.bin"
        staged_content = _submission_content_manifest(staged_run_sh, staged_weights)
        expected_content = candidate.submission_content
        if (
            staged_content["content_manifest_sha256"]
            != expected_content["content_manifest_sha256"]
            or staged_content["members"] != expected_content["members"]
        ):
            raise RuntimeError("clean staging changed authenticated submission content")
        staged_agent = staged_root / "agent"
        if staged_agent.exists() or staged_agent.is_symlink():
            raise RuntimeError("clean staging unexpectedly contains a prebuilt agent")
        build_env = os.environ.copy()
        build_env["CXX"] = os.fspath(resolved_compiler)
        try:
            build_result = invoke(
                [os.fspath(staged_root / "build.sh")],
                cwd=staged_root,
                env=build_env,
                **common,
            )
        except subprocess.TimeoutExpired as error:
            raise RuntimeError("clean candidate build timed out") from error
        build_stdout = _process_text(build_result.stdout)
        build_stderr = _process_text(build_result.stderr)
        if build_result.returncode != 0:
            raise RuntimeError(
                "clean candidate build failed "
                f"(stdout_sha256={hashlib.sha256(build_stdout.encode()).hexdigest()}, "
                f"stderr_sha256={hashlib.sha256(build_stderr.encode()).hexdigest()})"
            )
        try:
            agent_info = staged_agent.lstat()
        except OSError as error:
            raise RuntimeError("clean candidate build did not produce agent") from error
        if stat.S_ISLNK(agent_info.st_mode) or not stat.S_ISREG(agent_info.st_mode):
            raise RuntimeError("clean candidate build produced a non-regular agent")
        if not agent_info.st_mode & stat.S_IXUSR:
            raise RuntimeError("clean candidate build produced a non-executable agent")
        staged_agent.chmod(0o755)
        agent_info = staged_agent.stat()
        agent_sha256 = file_sha256(staged_agent)
        if agent_info.st_size <= 0:
            raise RuntimeError("clean candidate build produced an empty agent")
        execution = {
            "method": CLEAN_BUILD_METHOD,
            "passed": True,
            "content_manifest_sha256": staged_content["content_manifest_sha256"],
            "arena_compiler_eligible": arena_compatible,
            "compiler": {
                "requested": requested_compiler,
                "path": os.fspath(resolved_compiler),
                "sha256": compiler_sha256,
                "version": compiler_version,
                "arena_compatible": arena_compatible,
            },
            "build": {
                "command": ["./build.sh"],
                "returncode": build_result.returncode,
                "stdout_sha256": hashlib.sha256(build_stdout.encode()).hexdigest(),
                "stderr_sha256": hashlib.sha256(build_stderr.encode()).hexdigest(),
            },
            "agent": {
                "sha256": agent_sha256,
                "nbytes": agent_info.st_size,
                "mode": f"{stat.S_IMODE(agent_info.st_mode):04o}",
            },
        }
        staged_env = dict(candidate.env)
        staged_env.pop(WEIGHTS_ENV, None)
        staged_env.pop(ENSEMBLE_ENV, None)
        staged_candidate = AgentInput(
            candidate.agent_id,
            staged_run_sh,
            staged_env,
            staged_weights,
            candidate.ensemble,
            candidate.actor_source,
            execution,
        )
        try:
            yield staged_candidate
        finally:
            final_content = _submission_content_manifest(staged_run_sh, staged_weights)
            final_info = staged_agent.stat()
            if (
                final_content["members"] != staged_content["members"]
                or final_content["content_manifest_sha256"]
                != staged_content["content_manifest_sha256"]
                or final_info.st_dev != agent_info.st_dev
                or final_info.st_ino != agent_info.st_ino
                or final_info.st_size != agent_info.st_size
                or stat.S_IMODE(final_info.st_mode) != 0o755
                or file_sha256(staged_agent) != agent_sha256
                or file_sha256(resolved_compiler) != compiler_sha256
            ):
                raise RuntimeError("clean-built candidate changed during evaluation")


def load_catalog(
    path: str | os.PathLike,
    config: E.EvaluationConfig,
    *,
    bind_weighted_submissions: bool = False,
) -> tuple[
    dict[str, AgentInput],
    dict[str, AgentInput],
    tuple[tuple[str, Path], ...],
]:
    if type(bind_weighted_submissions) is not bool:
        raise TypeError("bind_weighted_submissions must be a bool")
    document = load_json(path, "C++ opponent catalog")
    if type(document) is not dict or set(document) != {
        "format",
        "version",
        "opponents",
        "references",
    }:
        raise ValueError("C++ opponent catalog fields mismatch")
    if (
        document["format"] != CATALOG_FORMAT
        or document["version"] != CATALOG_VERSION
    ):
        raise ValueError("C++ opponent catalog format/version mismatch")
    raw_opponents = document["opponents"]
    if type(raw_opponents) is not list or not raw_opponents:
        raise TypeError("C++ opponent catalog opponents must be a nonempty array")
    base = Path(path).resolve().parent
    normalized: dict[str, AgentInput] = {}
    for index, raw in enumerate(raw_opponents):
        if type(raw) is not dict:
            raise TypeError(f"C++ opponent catalog[{index}] must be an object")
        allowed = {"opponent_id", "run_sh", "env", "weights", "ensemble"}
        required = {"opponent_id", "run_sh"}
        if not required <= set(raw) or set(raw) - allowed:
            raise ValueError(
                f"C++ opponent catalog[{index}] fields mismatch: "
                f"missing={sorted(required - set(raw))}, "
                f"extra={sorted(set(raw) - allowed)}"
            )
        opponent_id = _clean_string(
            raw["opponent_id"], f"C++ opponent catalog[{index}].opponent_id"
        )
        if opponent_id in normalized:
            raise ValueError(f"duplicate C++ opponent_id {opponent_id!r}")
        weights = (
            None
            if raw.get("weights") is None
            else _resolve_file(
                raw["weights"], base, f"C++ opponent {opponent_id!r} weights"
            )
        )
        normalized[opponent_id] = AgentInput(
            opponent_id,
            _resolve_file(
                raw["run_sh"], base, f"C++ opponent {opponent_id!r} run_sh"
            ),
            _normalize_env(raw.get("env", {}), f"C++ opponent {opponent_id!r}"),
            weights,
            _normalize_ensemble(
                raw.get("ensemble"), f"C++ opponent {opponent_id!r}"
            ),
            bind_submission=bind_weighted_submissions and weights is not None,
        )
    expected = {opponent.opponent_id for opponent in config.opponents}
    actual = set(normalized)
    if not actual <= expected:
        raise ValueError(
            "C++ opponent catalog contains IDs absent from the evaluation config: "
            f"{sorted(actual - expected)}"
        )
    raw_references = document["references"]
    if type(raw_references) is not list:
        raise TypeError("C++ opponent catalog references must be an array")
    references: dict[str, AgentInput] = {}
    for index, raw in enumerate(raw_references):
        if type(raw) is not dict or not {"reference_id", "run_sh"} <= set(raw):
            raise ValueError(f"C++ reference catalog[{index}] fields mismatch")
        if set(raw) - {"reference_id", "run_sh", "env"}:
            raise ValueError(f"C++ reference catalog[{index}] fields mismatch")
        reference_id = _clean_string(
            raw["reference_id"], f"C++ reference catalog[{index}].reference_id"
        )
        if reference_id in references:
            raise ValueError(f"duplicate C++ reference_id {reference_id!r}")
        if reference_id not in BUNDLED_REFERENCE_MEMBERS:
            raise ValueError(f"unknown bundled reference ID {reference_id!r}")
        references[reference_id] = AgentInput(
            reference_id,
            _resolve_file(
                raw["run_sh"], base, f"C++ reference {reference_id!r} run_sh"
            ),
            _normalize_env(raw.get("env", {}), f"C++ reference {reference_id!r}"),
        )
    if tuple(references) != BUNDLED_REFERENCE_IDS:
        raise ValueError(
            "C++ reference catalog must contain expander_cpp, expander_python, "
            "and expander_rust exactly once in canonical order"
        )
    reference_files = tuple(
        protected_file
        for reference in references.values()
        for protected_file in _reference_content_manifest(
            reference.agent_id, reference.run_sh
        )["protected_files"]
    )
    protected = tuple(
        protected_file
        for opponent in normalized.values()
        for protected_file in opponent.protected_files
    ) + reference_files
    return normalized, references, protected


def _normalized_opponent_scope(
    config: E.EvaluationConfig,
    opponent_ids: Sequence[str] | None,
) -> tuple[E.OpponentSpec, ...]:
    configured = {opponent.opponent_id: opponent for opponent in config.opponents}
    ids = (
        tuple(opponent.opponent_id for opponent in config.opponents)
        if opponent_ids is None
        else tuple(opponent_ids)
    )
    if not ids:
        raise ValueError("C++ opponent scope must be nonempty")
    if any(type(opponent_id) is not str or not opponent_id for opponent_id in ids):
        raise TypeError("C++ opponent scope IDs must be nonempty strings")
    if len(set(ids)) != len(ids):
        raise ValueError("C++ opponent scope contains duplicate IDs")
    unknown = set(ids) - set(configured)
    if unknown:
        raise ValueError(
            f"C++ opponent scope contains unconfigured IDs: {sorted(unknown)}"
        )
    return tuple(configured[opponent_id] for opponent_id in ids)


def _selected_scope(
    manifest: E.HeldOutManifest,
    config: E.EvaluationConfig,
    profile: str,
    opponent_ids: Sequence[str] | None = None,
) -> tuple[tuple[E.BoardCase, ...], tuple[E.OpponentSpec, ...]]:
    opponents = _normalized_opponent_scope(config, opponent_ids)
    if profile == E.PROFILE_FULL:
        return manifest.cases, opponents
    if profile == E.PROFILE_QUICK:
        return (manifest.cases[0],), (opponents[0],)
    raise ValueError(f"evaluation profile must be one of {E.PROFILES}")


def _runtime_config(config: HarnessConfig, max_turn: int) -> dict[str, Any]:
    return {
        "first_deadline_ms": config.first_deadline_s * 1000.0,
        "later_deadline_ms": config.later_deadline_s * 1000.0,
        "fault_limit": config.fault_limit,
        "extra_reply_grace_ms": config.extra_reply_grace_s * 1000.0,
        "max_reply_bytes": config.max_reply_bytes,
        "shutdown_timeout_ms": config.shutdown_timeout_s * 1000.0,
        "turn_limit": max_turn,
    }


def _record_safe(record: E.CppGameRecord, config: E.EvaluationConfig) -> bool:
    return bool(
        record.turns > 0
        and record.action_trace_sha256
        and record.protocol_faults == 0
        and record.illegal_actions == 0
        and not record.forfeited
        and record.clean_eof
        and record.first_reply_ms <= config.maximum_cpp_first_reply_ms
        and record.steady_p99_ms <= config.maximum_cpp_steady_p99_ms
    )


def _to_evidence_record(
    result: ProcessGameResult,
    board: E.BoardCase,
    config: E.EvaluationConfig,
) -> E.CppGameRecord:
    """Preserve failed process outcomes as finite, explicitly unsafe evidence."""

    try:
        record = to_final_evaluation_record(result, board)
    except (TypeError, ValueError):
        synthetic_faults = sum(result.noncanonical_passes)
        trace_digests = result.action_digests
        try:
            trace_valid = bool(
                len(trace_digests) == result.turns
                and trace_digests
                and AT.action_trace_sha256(trace_digests)
            )
        except (TypeError, ValueError):
            trace_valid = False
        if trace_digests and not trace_valid:
            synthetic_faults += 1
        candidate_reply_ms = result.reply_ms[result.candidate_seat :: 2]
        valid = tuple(
            value
            for value in candidate_reply_ms
            if math.isfinite(value) and value >= 0.0
        )
        invalid_latency = len(valid) != len(candidate_reply_ms)
        first_reply_ms = (
            valid[0] if valid else config.maximum_cpp_first_reply_ms + 1.0
        )
        steady = tuple(sorted(valid[1:]))
        steady_p99_ms = (
            steady[-1] if steady else config.maximum_cpp_steady_p99_ms + 1.0
        )
        if invalid_latency:
            first_reply_ms = max(
                first_reply_ms, config.maximum_cpp_first_reply_ms + 1.0
            )
            steady_p99_ms = max(
                steady_p99_ms, config.maximum_cpp_steady_p99_ms + 1.0
            )
            synthetic_faults += 1
        record = E.CppGameRecord(
            candidate_id=result.candidate_id,
            opponent_id=result.opponent_id,
            board=board,
            candidate_seat=result.candidate_seat,
            score=result.score,
            turns=result.turns,
            protocol_faults=len(result.protocol_faults) + synthetic_faults,
            illegal_actions=sum(result.illegal_actions),
            forfeited=any(result.forfeited),
            clean_eof=all(result.clean_eof),
            first_reply_ms=first_reply_ms,
            steady_p99_ms=steady_p99_ms,
            action_digests=trace_digests if trace_valid else (),
        )
    if not result.passed and _record_safe(record, config):
        record = dataclasses.replace(
            record, protocol_faults=record.protocol_faults + 1
        )
    return record


def coverage_report(
    manifest: E.HeldOutManifest,
    config: E.EvaluationConfig,
    records: Iterable[E.CppGameRecord],
    *,
    profile: str,
    max_turn: int,
    shipping_candidate_eligible: bool,
    opponent_implementation_bound: bool,
    arena_runtime_eligible: bool,
    opponent_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    boards, opponents = _selected_scope(
        manifest, config, profile, opponent_ids
    )
    opponent_scope = [opponent.opponent_id for opponent in opponents]
    expected = {
        (board.board_key, opponent.opponent_id, seat)
        for board in boards
        for opponent in opponents
        for seat in (0, 1)
    }
    normalized = tuple(records)
    actual = {record.case_key for record in normalized}
    duplicate_count = len(normalized) - len(actual)
    missing = sorted(expected - actual)
    unexpected = sorted(actual - expected)
    complete_pairs = (
        len(actual) // 2
        if not missing and not unexpected
        else len(
            {
                (board, opponent)
                for board, opponent, _ in actual
                if (board, opponent, 0) in actual
                and (board, opponent, 1) in actual
            }
        )
    )
    runtime_safe = all(_record_safe(record, config) for record in normalized)
    exact = not duplicate_count and not missing and not unexpected
    substantial = complete_pairs >= config.minimum_cpp_board_pairs
    eligible = bool(
        profile == E.PROFILE_FULL
        and max_turn == E.TURN_LIMIT
        and exact
        and substantial
        and runtime_safe
        and shipping_candidate_eligible
        and opponent_implementation_bound
        and arena_runtime_eligible
    )

    def case_dict(key):
        return {
            "board_key": key[0],
            "opponent_id": key[1],
            "candidate_seat": key[2],
        }

    return {
        "expected_rows": len(expected),
        "actual_rows": len(normalized),
        "duplicate_rows": duplicate_count,
        "missing": [case_dict(key) for key in missing],
        "unexpected": [case_dict(key) for key in unexpected],
        "exact_both_seat_coverage": exact,
        "complete_board_opponent_pairs": complete_pairs,
        "minimum_required_pairs": config.minimum_cpp_board_pairs,
        "substantial_coverage": substantial,
        "runtime_safe": runtime_safe,
        "opponent_scope": opponent_scope,
        "opponent_scope_sha256": E.canonical_sha256(opponent_scope),
        "shipping_candidate_eligible": shipping_candidate_eligible,
        "opponent_implementation_bound": opponent_implementation_bound,
        "arena_runtime_eligible": arena_runtime_eligible,
        "turn_limit_exact": max_turn == E.TURN_LIMIT,
        "full_profile": profile == E.PROFILE_FULL,
        "eligible": eligible,
    }


def run_evaluation(
    manifest: E.HeldOutManifest,
    config: E.EvaluationConfig,
    candidate: AgentInput,
    opponents: Mapping[str, AgentInput],
    *,
    profile: str = E.PROFILE_FULL,
    max_turn: int = E.TURN_LIMIT,
    harness_config: HarnessConfig | None = None,
    arena_runtime_eligible: bool = False,
    play_fn=play_paired_subprocess_games,
    board_fn=generate_fixed_board,
    trace_sink=None,
) -> tuple[tuple[E.CppGameRecord, ...], dict[str, Any]]:
    """Play the selected exact matrix and return canonical C++ rows/coverage."""

    if candidate.agent_id != config.candidate_id:
        raise ValueError("candidate agent ID must match evaluation config")
    if type(max_turn) is not int or max_turn <= 0:
        raise ValueError("max_turn must be positive")
    opponent_ids = tuple(opponents)
    selected_specs = _normalized_opponent_scope(config, opponent_ids)
    if any(
        opponents[opponent.opponent_id].agent_id != opponent.opponent_id
        for opponent in selected_specs
    ):
        raise ValueError("opponent map key must match each process agent ID")
    if set(opponents) != {opponent.opponent_id for opponent in selected_specs}:
        raise ValueError("opponent map must contain exactly its configured scope")
    boards, selected_opponents = _selected_scope(
        manifest, config, profile, opponent_ids
    )
    if (
        profile == E.PROFILE_FULL
        and len(boards) * len(selected_opponents) < config.minimum_cpp_board_pairs
    ):
        raise ValueError(
            "full C++ scope cannot meet configured minimum_cpp_board_pairs"
        )
    harness_config = harness_config or HarnessConfig()
    records: list[E.CppGameRecord] = []
    for board in boards:
        initial_state = board_fn(board)
        for opponent_spec in selected_opponents:
            opponent = opponents[opponent_spec.opponent_id]
            results = play_fn(
                initial_state,
                candidate.process_agent,
                opponent.process_agent,
                max_turn=max_turn,
                config=harness_config,
            )
            if type(results) not in (tuple, list) or len(results) != 2:
                raise TypeError("paired subprocess play must return exactly two results")
            if tuple(result.candidate_seat for result in results) != (0, 1):
                raise ValueError("paired subprocess results must be ordered by seats 0, 1")
            for result in results:
                if not isinstance(result, ProcessGameResult):
                    raise TypeError("paired subprocess play returned a non-process result")
                if result.candidate_id != config.candidate_id:
                    raise ValueError("process result candidate_id mismatch")
                if result.opponent_id != opponent_spec.opponent_id:
                    raise ValueError("process result opponent_id mismatch")
                record = _to_evidence_record(result, board, config)
                if trace_sink is not None and record.action_digests:
                    trace_sink(record)
                    record = dataclasses.replace(record, action_digests=())
                records.append(record)
    ordered = tuple(
        sorted(
            records,
            key=lambda record: (
                record.board_key,
                record.opponent_id,
                record.candidate_seat,
            ),
        )
    )
    coverage = coverage_report(
        manifest,
        config,
        ordered,
        profile=profile,
        max_turn=max_turn,
        shipping_candidate_eligible=candidate.shipping_eligible,
        opponent_implementation_bound=_opponents_implementation_bound(
            config,
            candidate.provenance(),
            [opponents[opponent_id].provenance() for opponent_id in opponent_ids],
        ),
        arena_runtime_eligible=arena_runtime_eligible,
        opponent_ids=opponent_ids,
    )
    return ordered, coverage


def _seat_latency(
    result: ProcessGameResult,
    seat: int,
    config: E.EvaluationConfig,
) -> tuple[float, float]:
    values = result.reply_ms[seat::2]
    if not values or any(
        not math.isfinite(value) or value < 0.0 for value in values
    ):
        return (
            config.maximum_cpp_first_reply_ms + 1.0,
            config.maximum_cpp_steady_p99_ms + 1.0,
        )
    ordered = tuple(sorted(values[1:]))
    if not ordered:
        p99 = 0.0
    elif len(ordered) == 1:
        p99 = ordered[0]
    else:
        rank = 0.99 * (len(ordered) - 1)
        low = int(math.floor(rank))
        high = int(math.ceil(rank))
        weight = rank - low
        p99 = ordered[low] * (1.0 - weight) + ordered[high] * weight
    return values[0], p99


def _to_reference_evidence_record(
    result: ProcessGameResult,
    board: E.BoardCase,
    config: E.EvaluationConfig,
) -> E.CppGameRecord:
    """Convert a reference game while gating latency for both processes."""

    record = _to_evidence_record(result, board, config)
    latency = tuple(_seat_latency(result, seat, config) for seat in (0, 1))
    return dataclasses.replace(
        record,
        first_reply_ms=max(item[0] for item in latency),
        steady_p99_ms=max(item[1] for item in latency),
    )


def _expected_reference_ids(profile: str) -> tuple[str, ...]:
    if profile == E.PROFILE_FULL:
        return BUNDLED_REFERENCE_IDS
    if profile == E.PROFILE_QUICK:
        return BUNDLED_REFERENCE_IDS[:1]
    raise ValueError(f"evaluation profile must be one of {E.PROFILES}")


def reference_coverage_report(
    manifest: E.HeldOutManifest,
    config: E.EvaluationConfig,
    records: Iterable[E.CppGameRecord],
    *,
    profile: str,
    max_turn: int,
    reference_ids: Sequence[str],
) -> dict[str, Any]:
    expected_ids = _expected_reference_ids(profile)
    if tuple(reference_ids) != expected_ids:
        raise ValueError("bundled reference scope is incomplete or out of order")
    boards = manifest.cases if profile == E.PROFILE_FULL else manifest.cases[:1]
    expected = {
        (board.board_key, reference_id, seat)
        for board in boards
        for reference_id in expected_ids
        for seat in (0, 1)
    }
    normalized = tuple(records)
    actual = {record.case_key for record in normalized}
    duplicate_count = len(normalized) - len(actual)
    missing = sorted(expected - actual)
    unexpected = sorted(actual - expected)
    exact = not duplicate_count and not missing and not unexpected
    runtime_safe = bool(
        normalized and all(_record_safe(record, config) for record in normalized)
    )
    eligible = bool(
        profile == E.PROFILE_FULL
        and max_turn == E.TURN_LIMIT
        and exact
        and runtime_safe
    )

    def case_dict(key):
        return {
            "board_key": key[0],
            "reference_id": key[1],
            "candidate_seat": key[2],
        }

    return {
        "expected_rows": len(expected),
        "actual_rows": len(normalized),
        "duplicate_rows": duplicate_count,
        "missing": [case_dict(key) for key in missing],
        "unexpected": [case_dict(key) for key in unexpected],
        "exact_both_seat_coverage": exact,
        "runtime_safe": runtime_safe,
        "protocol_legal_latency_no_forfeit": runtime_safe,
        "reference_scope": list(expected_ids),
        "reference_scope_sha256": E.canonical_sha256(list(expected_ids)),
        "jax_parity_required": False,
        "turn_limit_exact": max_turn == E.TURN_LIMIT,
        "full_profile": profile == E.PROFILE_FULL,
        "eligible": eligible,
    }


def run_reference_evaluation(
    manifest: E.HeldOutManifest,
    config: E.EvaluationConfig,
    candidate: AgentInput,
    references: Mapping[str, AgentInput],
    *,
    profile: str = E.PROFILE_FULL,
    max_turn: int = E.TURN_LIMIT,
    harness_config: HarnessConfig | None = None,
    play_fn=play_paired_subprocess_games,
    board_fn=generate_fixed_board,
    trace_sink=None,
) -> tuple[tuple[E.CppGameRecord, ...], dict[str, Any]]:
    """Run real bundled agents separately from checkpoint action parity."""

    if candidate.agent_id != config.candidate_id:
        raise ValueError("candidate agent ID must match evaluation config")
    if type(max_turn) is not int or max_turn <= 0:
        raise ValueError("max_turn must be positive")
    expected_ids = _expected_reference_ids(profile)
    if tuple(references) != expected_ids or any(
        references[reference_id].agent_id != reference_id
        for reference_id in expected_ids
    ):
        raise ValueError("bundled reference map is incomplete or out of order")
    boards = manifest.cases if profile == E.PROFILE_FULL else manifest.cases[:1]
    harness_config = harness_config or HarnessConfig()
    records: list[E.CppGameRecord] = []
    for board in boards:
        initial_state = board_fn(board)
        for reference_id in expected_ids:
            reference = references[reference_id]
            results = play_fn(
                initial_state,
                candidate.process_agent,
                reference.process_agent,
                max_turn=max_turn,
                config=harness_config,
            )
            if type(results) not in (tuple, list) or len(results) != 2:
                raise TypeError("paired subprocess play must return exactly two results")
            if tuple(result.candidate_seat for result in results) != (0, 1):
                raise ValueError("paired subprocess results must be ordered by seats 0, 1")
            for result in results:
                if not isinstance(result, ProcessGameResult):
                    raise TypeError("paired subprocess play returned a non-process result")
                if result.candidate_id != config.candidate_id:
                    raise ValueError("reference process result candidate_id mismatch")
                if result.opponent_id != reference_id:
                    raise ValueError("reference process result opponent_id mismatch")
                record = _to_reference_evidence_record(result, board, config)
                if trace_sink is not None and record.action_digests:
                    trace_sink(record)
                    record = dataclasses.replace(record, action_digests=())
                records.append(record)
    ordered = tuple(
        sorted(
            records,
            key=lambda record: (
                record.board_key,
                record.opponent_id,
                record.candidate_seat,
            ),
        )
    )
    coverage = reference_coverage_report(
        manifest,
        config,
        ordered,
        profile=profile,
        max_turn=max_turn,
        reference_ids=expected_ids,
    )
    return ordered, coverage


def build_envelope(
    manifest: E.HeldOutManifest,
    config: E.EvaluationConfig,
    records: Iterable[E.CppGameRecord],
    provenance: Mapping[str, Any],
    *,
    profile: str,
    reference_records: Iterable[E.CppGameRecord] = (),
    action_trace_sidecar: Mapping[str, Any] | None = None,
    max_turn: int = E.TURN_LIMIT,
) -> dict[str, Any]:
    _validate_provenance(provenance, profile=profile, max_turn=max_turn)
    ordered = tuple(
        sorted(
            records,
            key=lambda record: (
                record.board_key,
                record.opponent_id,
                record.candidate_seat,
            ),
        )
    )
    if any(record.candidate_id != config.candidate_id for record in ordered):
        raise ValueError("C++ records contain an unexpected candidate_id")
    ordered_references = tuple(
        sorted(
            reference_records,
            key=lambda record: (
                record.board_key,
                record.opponent_id,
                record.candidate_seat,
            ),
        )
    )
    if any(
        record.candidate_id != config.candidate_id for record in ordered_references
    ):
        raise ValueError("C++ reference records contain an unexpected candidate_id")
    trace_records = tuple(
        record
        for record in (*ordered, *ordered_references)
        if record.action_trace_sha256
    )
    trace_descriptor = (
        None
        if action_trace_sidecar is None
        else AT.validate_action_trace_sidecar_descriptor(action_trace_sidecar)
    )
    if trace_descriptor is not None and (
        trace_descriptor["record_count"] != len(trace_records)
        or trace_descriptor["index_sha256"]
        != AT.action_trace_record_index_sha256(trace_records)
    ):
        raise ValueError("C++ action-trace sidecar index does not match game rows")
    candidate_provenance = provenance.get("candidate")
    if type(candidate_provenance) is not dict:
        raise ValueError("C++ provenance must contain candidate evidence")
    if candidate_provenance.get("agent_id") != config.candidate_id:
        raise ValueError("C++ candidate provenance ID mismatch")
    raw_scope = provenance.get("opponent_scope")
    if type(raw_scope) is not list:
        raise ValueError("C++ provenance must contain an opponent_scope array")
    scoped_specs = _normalized_opponent_scope(config, raw_scope)
    opponent_scope = [opponent.opponent_id for opponent in scoped_specs]
    if provenance.get("opponent_scope_sha256") != E.canonical_sha256(
        opponent_scope
    ):
        raise ValueError("C++ provenance opponent_scope SHA-256 mismatch")
    opponent_provenance = provenance.get("opponents")
    if (
        type(opponent_provenance) is not list
        or [
            row.get("agent_id") if type(row) is dict else None
            for row in opponent_provenance
        ]
        != opponent_scope
    ):
        raise ValueError("C++ provenance opponents do not match opponent_scope")
    submission_content = candidate_provenance.get("submission_content")
    members = (
        submission_content.get("members", [])
        if type(submission_content) is dict
        else []
    )
    content_manifest_valid = bool(
        type(submission_content) is dict
        and type(members) is list
        and all(type(member) is dict for member in members)
        and submission_content.get("content_manifest_sha256")
        == E.canonical_sha256(members)
        and [member.get("path") for member in members]
        == [f"{SUBMISSION_ROOT}/{name}" for name in PRODUCTION_ALLOWLIST]
        and all(
            set(member) == {"mode", "nbytes", "path", "sha256"}
            and member.get("mode")
            == ("0755" if name in SCRIPT_MEMBERS else "0644")
            and type(member.get("nbytes")) is int
            and member.get("nbytes", -1) >= 0
            and _valid_sha256(member.get("sha256"))
            for name, member in zip(PRODUCTION_ALLOWLIST, members, strict=True)
        )
    )
    member_by_path = {
        member.get("path"): member for member in members if type(member) is dict
    }
    actor_source = candidate_provenance.get("actor_source")
    weights = candidate_provenance.get("weights")
    run_sh = candidate_provenance.get("run_sh")
    content_sha256 = (
        submission_content.get("content_manifest_sha256")
        if type(submission_content) is dict
        else ""
    )
    execution_valid = _execution_eligible(
        candidate_provenance.get("execution"), content_sha256
    )
    runtime_eligible = provenance.get("runtime_config") == _runtime_config(
        HarnessConfig(), E.TURN_LIMIT
    )
    input_files = provenance.get("input_files")
    checkpoint_bound = bool(
        type(actor_source) is dict
        and type(input_files) is dict
        and any(
            type(evidence) is dict
            and evidence.get("path") == actor_source.get("source_path")
            and evidence.get("sha256") == actor_source.get("source_sha256")
            for evidence in input_files.values()
        )
    )
    shipping_candidate_eligible = bool(
        candidate_provenance.get("shipping_eligible") is True
        and type(weights) is dict
        and _valid_sha256(weights.get("sha256"))
        and _valid_sha256(weights.get("actor_export_sha256"))
        and candidate_provenance.get("ensemble") == 8
        and type(actor_source) is dict
        and actor_source.get("trained_eligible") is True
        and actor_source.get("kind") == "checkpoint_verified"
        and type(actor_source.get("source_path")) is str
        and bool(actor_source.get("source_path"))
        and _valid_sha256(actor_source.get("source_sha256"))
        and actor_source.get("actor_export_sha256")
        == weights.get("actor_export_sha256")
        and type(actor_source.get("update_step")) is int
        and actor_source.get("update_step", 0) > 0
        and type(actor_source.get("environment_steps")) is int
        and actor_source.get("environment_steps", 0) > 0
        and checkpoint_bound
        and content_manifest_valid
        and member_by_path.get(f"{SUBMISSION_ROOT}/weights.bin", {}).get("sha256")
        == weights.get("sha256")
        and type(run_sh) is dict
        and member_by_path.get(f"{SUBMISSION_ROOT}/run.sh", {}).get("sha256")
        == run_sh.get("sha256")
        and execution_valid
        and runtime_eligible
        and provenance.get("profile") == profile
    )
    opponent_implementation_bound = _opponents_implementation_bound(
        config,
        candidate_provenance,
        opponent_provenance,
    )
    arena_runtime_eligible = AA.ArenaRuntimeAttestation.from_dict(
        provenance["arena_runtime"]
    ).passed
    coverage = coverage_report(
        manifest,
        config,
        ordered,
        profile=profile,
        max_turn=max_turn,
        shipping_candidate_eligible=shipping_candidate_eligible,
        opponent_implementation_bound=opponent_implementation_bound,
        arena_runtime_eligible=arena_runtime_eligible,
        opponent_ids=opponent_scope,
    )
    reference_scope = provenance["reference_scope"]
    reference_coverage = reference_coverage_report(
        manifest,
        config,
        ordered_references,
        profile=profile,
        max_turn=max_turn,
        reference_ids=reference_scope,
    )
    record_dicts = [record.to_dict() for record in ordered]
    reference_record_dicts = [record.to_dict() for record in ordered_references]
    provenance_dict = dict(provenance)
    return {
        "format": ENVELOPE_FORMAT,
        "version": ENVELOPE_VERSION,
        "profile": profile,
        "eligible": bool(
            coverage["eligible"]
            and reference_coverage["eligible"]
            and trace_descriptor is not None
        ),
        "manifest": manifest.to_dict(),
        "manifest_sha256": manifest.sha256,
        "config": config.to_dict(),
        "config_sha256": E.canonical_sha256(config.to_dict()),
        "records": record_dicts,
        "record_count": len(record_dicts),
        "records_sha256": E.canonical_sha256(record_dicts),
        "coverage": coverage,
        "reference_records": reference_record_dicts,
        "reference_record_count": len(reference_record_dicts),
        "reference_records_sha256": E.canonical_sha256(reference_record_dicts),
        "reference_coverage": reference_coverage,
        "action_trace_sidecar": trace_descriptor,
        "provenance": provenance_dict,
        "provenance_sha256": E.canonical_sha256(provenance_dict),
    }


def validate_envelope(value: dict[str, Any]) -> dict[str, Any]:
    expected = {
        "format",
        "version",
        "profile",
        "eligible",
        "manifest",
        "manifest_sha256",
        "config",
        "config_sha256",
        "records",
        "record_count",
        "records_sha256",
        "coverage",
        "reference_records",
        "reference_record_count",
        "reference_records_sha256",
        "reference_coverage",
        "action_trace_sidecar",
        "provenance",
        "provenance_sha256",
    }
    if type(value) is not dict or set(value) != expected:
        raise ValueError("Stage 12 C++ envelope fields mismatch")
    if value["format"] != ENVELOPE_FORMAT or value["version"] != ENVELOPE_VERSION:
        raise ValueError("Stage 12 C++ envelope format/version mismatch")
    manifest = E.HeldOutManifest.from_dict(value["manifest"])
    config = E.EvaluationConfig.from_dict(value["config"])
    if value["manifest_sha256"] != manifest.sha256:
        raise ValueError("C++ envelope manifest SHA-256 mismatch")
    if value["config_sha256"] != E.canonical_sha256(config.to_dict()):
        raise ValueError("C++ envelope config SHA-256 mismatch")
    if type(value["records"]) is not list:
        raise TypeError("C++ envelope records must be an array")
    records = tuple(E.CppGameRecord.from_dict(row) for row in value["records"])
    if type(value["record_count"]) is not int or value["record_count"] != len(records):
        raise ValueError("C++ envelope record_count mismatch")
    if value["records_sha256"] != E.canonical_sha256(value["records"]):
        raise ValueError("C++ envelope records SHA-256 mismatch")
    if type(value["reference_records"]) is not list:
        raise TypeError("C++ envelope reference_records must be an array")
    reference_records = tuple(
        E.CppGameRecord.from_dict(row) for row in value["reference_records"]
    )
    if (
        type(value["reference_record_count"]) is not int
        or value["reference_record_count"] != len(reference_records)
    ):
        raise ValueError("C++ envelope reference_record_count mismatch")
    if value["reference_records_sha256"] != E.canonical_sha256(
        value["reference_records"]
    ):
        raise ValueError("C++ envelope reference_records SHA-256 mismatch")
    if value["provenance_sha256"] != E.canonical_sha256(value["provenance"]):
        raise ValueError("C++ envelope provenance SHA-256 mismatch")
    runtime = value["provenance"].get("runtime_config")
    if type(runtime) is not dict or type(runtime.get("turn_limit")) is not int:
        raise ValueError("C++ envelope provenance runtime_config is invalid")
    rebuilt = build_envelope(
        manifest,
        config,
        records,
        value["provenance"],
        profile=value["profile"],
        reference_records=reference_records,
        action_trace_sidecar=value["action_trace_sidecar"],
        max_turn=runtime["turn_limit"],
    )
    if E.canonical_json_bytes(value) != E.canonical_json_bytes(rebuilt):
        raise ValueError("Stage 12 C++ envelope does not match raw evidence")
    return rebuilt


def _snapshot_file_hashes(
    protected: Iterable[tuple[str, Path]],
) -> dict[str, dict[str, str]]:
    result: dict[str, dict[str, str]] = {}
    for index, (role, path) in enumerate(protected):
        key = f"{index:04d}:{role}"
        result[key] = {"path": os.fspath(path), "sha256": file_sha256(path)}
    return result


def _assert_file_hashes_unchanged(
    snapshot: Mapping[str, Mapping[str, str]],
) -> None:
    for key, evidence in snapshot.items():
        path = Path(evidence["path"])
        if file_sha256(path) != evidence["sha256"]:
            raise RuntimeError(f"evaluation input changed during C++ run: {key}")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-run-sh", required=True, type=Path)
    parser.add_argument("--candidate-weights", type=Path)
    parser.add_argument(
        "--candidate-checkpoint",
        type=Path,
        help=(
            "canonical checkpoint whose actor must match candidate weights; "
            "required with weights for final shipping eligibility"
        ),
    )
    parser.add_argument("--candidate-ensemble", type=int, choices=(1, 2, 4, 8))
    parser.add_argument(
        "--compiler",
        default="g++",
        help="compiler used for the clean candidate build (arena eligibility is g++ 12.2)",
    )
    parser.add_argument("--build-timeout-s", type=float, default=120.0)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--opponent-catalog", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--action-traces-output",
        type=Path,
        help="streaming JSONL trace sidecar (defaults beside --output)",
    )
    parser.add_argument("--quick", action="store_true")
    parser.add_argument(
        "--require-cpp-gate",
        action="store_true",
        help="exit nonzero unless full exact substantial C++ coverage passes",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    trace_output = (
        args.action_traces_output
        if args.action_traces_output is not None
        else Path(f"{args.output}.action-traces.jsonl")
    )
    profile = E.PROFILE_QUICK if args.quick else E.PROFILE_FULL
    manifest = E.HeldOutManifest.from_dict(load_json(args.manifest, "manifest"))
    config = E.EvaluationConfig.from_dict(load_json(args.config, "config"))
    opponents, references, opponent_files = load_catalog(
        args.opponent_catalog,
        config,
        bind_weighted_submissions=profile == E.PROFILE_FULL,
    )
    if args.candidate_checkpoint is not None and args.candidate_weights is None:
        raise ValueError("--candidate-checkpoint requires --candidate-weights")
    actor_source = (
        None
        if args.candidate_weights is None
        else validate_export(
            args.candidate_weights.resolve(),
            None
            if args.candidate_checkpoint is None
            else args.candidate_checkpoint.resolve(),
        )
    )
    candidate = AgentInput(
        config.candidate_id,
        args.candidate_run_sh,
        {},
        args.candidate_weights,
        args.candidate_ensemble,
        actor_source,
    )
    protected: tuple[tuple[str, Path], ...] = (
        ("manifest", args.manifest.resolve()),
        ("config", args.config.resolve()),
        ("opponent catalog", args.opponent_catalog.resolve()),
        *candidate.protected_files,
        *opponent_files,
    )
    validate_output_path(
        args.output, (*protected, ("action-trace output", trace_output))
    )
    validate_output_path(
        trace_output, (*protected, ("C++ evidence output", args.output))
    )
    file_hashes = _snapshot_file_hashes(protected)
    harness_config = HarnessConfig()
    arena_runtime = AA.attest_arena_runtime()
    evaluation_opponents = (
        opponents
        if profile == E.PROFILE_FULL
        else {next(iter(opponents)): next(iter(opponents.values()))}
    )
    evaluation_references = (
        references
        if profile == E.PROFILE_FULL
        else {next(iter(references)): next(iter(references.values()))}
    )
    opponent_scope = list(evaluation_opponents)
    reference_scope = list(evaluation_references)
    with contextlib.ExitStack() as stack:
        trace_writer = stack.enter_context(AT.ActionTraceSidecarWriter(trace_output))
        evaluation_candidate = candidate
        if profile == E.PROFILE_FULL and candidate.submission_content is not None:
            evaluation_candidate = stack.enter_context(
                clean_built_candidate(
                    candidate,
                    compiler=args.compiler,
                    timeout_s=args.build_timeout_s,
                )
            )
            evaluation_opponents = _bind_full_opponents(
                evaluation_candidate,
                evaluation_opponents,
                config,
            )
        records, coverage = run_evaluation(
            manifest,
            config,
            evaluation_candidate,
            evaluation_opponents,
            profile=profile,
            harness_config=harness_config,
            arena_runtime_eligible=arena_runtime.passed,
            trace_sink=trace_writer.write_record,
        )
        reference_records, reference_coverage = run_reference_evaluation(
            manifest,
            config,
            evaluation_candidate,
            evaluation_references,
            profile=profile,
            harness_config=harness_config,
            trace_sink=trace_writer.write_record,
        )
        trace_descriptor = trace_writer.close()
        _assert_file_hashes_unchanged(file_hashes)
        provenance = {
            "arena_runtime": arena_runtime.to_dict(),
            "board_generation_contract": BOARD_GENERATION_CONTRACT,
            "candidate": evaluation_candidate.provenance(),
            "environment_contract": _environment_contract(),
            "input_files": file_hashes,
            "opponents": [
                opponent.provenance()
                for opponent in evaluation_opponents.values()
            ],
            "opponent_scope": opponent_scope,
            "opponent_scope_sha256": E.canonical_sha256(opponent_scope),
            "references": [
                _reference_provenance(reference)
                for reference in evaluation_references.values()
            ],
            "reference_scope": reference_scope,
            "reference_scope_sha256": E.canonical_sha256(reference_scope),
            "profile": profile,
            "runner_version": RUNNER_VERSION,
            "runtime_config": _runtime_config(harness_config, E.TURN_LIMIT),
        }
        envelope = build_envelope(
            manifest,
            config,
            records,
            provenance,
            profile=profile,
            reference_records=reference_records,
            action_trace_sidecar=trace_descriptor,
        )
        if envelope["coverage"] != coverage:
            raise AssertionError("C++ coverage changed while building envelope")
        if envelope["reference_coverage"] != reference_coverage:
            raise AssertionError(
                "C++ reference coverage changed while building envelope"
            )
        validate_envelope(envelope)
    _assert_file_hashes_unchanged(file_hashes)
    validate_output_path(
        args.output, (*protected, ("action-trace output", trace_output))
    )
    digest = atomic_write_json(args.output, envelope)
    print(
        E.canonical_json(
            {
                "eligible": envelope["eligible"],
                "output": os.fspath(args.output),
                "profile": profile,
                "record_count": envelope["record_count"],
                "reference_record_count": envelope["reference_record_count"],
                "sha256": digest,
                "action_trace_sidecar": envelope["action_trace_sidecar"],
            }
        )
    )
    return int(args.require_cpp_gate and not envelope["eligible"])


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, RuntimeError, TypeError, ValueError) as error:
        print(f"stage12_cpp_evaluate: {error}", file=os.sys.stderr)
        raise SystemExit(2) from error
