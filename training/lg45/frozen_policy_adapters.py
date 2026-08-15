"""Fail-closed public-only adapters for retained frozen opponent policies.

This module is intentionally disconnected from corpus generation.  It can
authenticate and rehearse the exact retained artifacts, but it does not make
them production-eligible or register them with a sampler.

Native policies run behind the competition stdin/stdout boundary.  The LG-45
parent uses the checkpoint's original source-bound public memory/history and
hierarchical greedy action semantics on CPU for parity only.  No adapter
accepts a simulator ``GameState`` or any other privileged input.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import subprocess
import zipfile
from contextlib import AbstractContextManager
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Any, Mapping, Sequence

import jax
import jax.numpy as jnp
import numpy as np

from competition.submission_fidelity import HarnessConfig, SubmissionHarness
from competition.subprocess_evaluation import ProcessAgent
from training import features as F
from training import memory as M
from training import policy as P
from training import wire as W
from training.lg45 import bc as BC
from training.lg45 import checkpoint as K
from training.lg45 import history as H
from training.lg45 import network as N
from training.lg45.spec import DEFAULT_SPEC


FORMAT = "lg45-frozen-policy-adapter-v1"
VERSION = 1
MAX_ARCHIVE_MEMBERS = 32
MAX_ARCHIVE_UNCOMPRESSED_BYTES = 32 << 20
MAX_BUILD_OUTPUT_BYTES = 1 << 20
MAX_BUILD_SECONDS = 600.0
LG45_PARENT_CONTRACT_SHA256 = (
    "efd2ef6d91446a6918b72abd831d8e6b24fcb2ad9d094c87b0ca4ee36e799587"
)


class FrozenPolicyAdapterError(RuntimeError):
    """An artifact, runtime, public frame, or action failed closed."""


@dataclass(frozen=True)
class FrozenPolicySpec:
    policy_id: str
    artifact_path: str
    artifact_sha256: str
    runtime_kind: str
    qualification: str


POLICIES: Mapping[str, FrozenPolicySpec] = MappingProxyType(
    {
        "run3": FrozenPolicySpec(
            "run3",
            "artifacts/generals_arena_run3_20260807/run3_submission.zip",
            "0dbbec6acfb8cfdc26ecf1314d5637340c3df0bee84f85587ff5aba054e66daa",
            "submission-zip-cpp-v1",
            "frozen-local-cpp-e2e; no formal live-field rating",
        ),
        "a9": FrozenPolicySpec(
            "a9",
            "competition/submissions/a9_20260812/atlas-negative-candidate.zip",
            "46af0bf715d54be8b4ce4820539e26ea11c3f0311c1d36e6eb627e012c6cea59",
            "submission-zip-cpp-v1",
            "retained local gates; no fresh-board arena/Elo",
        ),
        "run42": FrozenPolicySpec(
            "run42",
            "artifacts/run42/opening-recovery/submission/native/actor-v2.bin",
            "5565541db98ad6873d653f48da6ac6caa30bf4d7b9aae823517302b268c14638",
            "run4-native-cpp-v2",
            "native-runtime eligible; internal promotion explicitly false",
        ),
        "lg45-parent": FrozenPolicySpec(
            "lg45-parent",
            (
                "artifacts/lg45_bc_depth3_bootstrap_65k_20260813/checkpoints/"
                "milestones/step-00032768-fdbebdd29460.checkpoint"
            ),
            "fdbebdd29460b6d7c9138abf460c5dbb3d5bc80192865e5bc2859994b4f2c353",
            "lg45-checkpoint-depth3-v1",
            "frozen BC parent; RTX deployment benchmark deferred",
        ),
    }
)


SUBMISSION_MEMBERS = (
    "my_bot_cpp/build.sh",
    "my_bot_cpp/run.sh",
    "my_bot_cpp/main.cpp",
    "my_bot_cpp/agent.hpp",
    "my_bot_cpp/memory.hpp",
    "my_bot_cpp/features.hpp",
    "my_bot_cpp/model.hpp",
    "my_bot_cpp/tactical.hpp",
    "my_bot_cpp/sha256.hpp",
    "my_bot_cpp/weights.bin",
)


RUN42_RUNTIME_FILES: Mapping[str, str] = MappingProxyType(
    {
        ".gitignore": "86e187f0e3f7c865aaf8f9e3aa979028e35604b62acaa16b1a6976b1b3b3fc63",
        "README.md": "76138f5a2edb92a64105d079f99fb85c745c0139d12ac6300874c85f48894cf2",
        "agent.hpp": "4e49c16399ce5e2a5244b26febbd0d9e75c7e61586c208f4aaca132758dec845",
        "benchmark.cpp": "617daf6b4eef9bda5aa9874b53e648ffb166cdfe4fdf0bfe4520b0d9ba9ccdc7",
        "build.sh": "5ed06ffdd916da9229488613ee4c9aaccb1fbc88da5390d911ab8504202c27f9",
        "features.hpp": "0f891a3e353b597769a7b7778e7ca16e793727698dd3e61c024e8258bead166a",
        "inspect.cpp": "c8cef0583cb911ff6aca7bce83565fc151c26a3ab0dfe15b53f6f1fa00508cec",
        "main.cpp": "e7c036dce26c314430e086f9d1b61856da86fc4b297d241c70e54723939b6981",
        "model.hpp": "76e35c56ab7d5336d1ed12212dea516209ee5231dcb6b8c6cee74a435a404389",
        "parity.cpp": "c1a8a08a43405ab283aa940479fb57193350e1a976fb871f9f4e3a25e23bcd45",
        "protocol.hpp": "40cd13d9a966d3e93bb8e03d9af15365850c2540dbae29060b8e41673cbd7a02",
        "qualify_latency.sh": "932f3e6772514d7a0440aa97e50957e2dff373c2ef17789c12c02f17b64dc159",
        "run.sh": "1d526e4c9fb0686cf266da1e8bdf989c2798240835e9fe507bdd641124554a60",
        "run4_v2.hpp": "da4114634c22373b80687f16e7026ebc5ac037ed4969ef21445a9467749bcb7b",
        "sha256.hpp": "b64d605fdc2b82dc9141d4df743a5db934cb54aa5d3f369f24885c7f25cb4d89",
        "state.hpp": "b2bb353220dd3de28934fdbadfe6126914ed30f4c32254c220a2b739d937b6fa",
        "tactical.hpp": "5348dafcc646f408bfd3dfff0bb890ef06f3cc0fcda879d553ca62a97272ab6b",
    }
)


LG45_CONTRACT_PATH = "artifacts/lg45_bc_depth3_bootstrap_65k_20260813/contract.json"
LG45_CONTRACT_FILE_SHA256 = (
    "084a0d4a72ea7bf73853ac4c70ff86b795ebd283baf6ebb318dcfcdc7ee1ffda"
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _regular_file(root: Path, relative: str, expected_sha256: str) -> Path:
    path = root / relative
    if path.is_symlink() or not path.is_file():
        raise FrozenPolicyAdapterError(f"required regular file is absent: {relative}")
    actual = _sha256(path)
    if actual != expected_sha256:
        raise FrozenPolicyAdapterError(
            f"SHA-256 mismatch for {relative}: {actual} != {expected_sha256}"
        )
    return path.resolve()


def _spec(policy_id: str) -> FrozenPolicySpec:
    if type(policy_id) is not str:
        raise TypeError("policy_id must be a string")
    try:
        return POLICIES[policy_id]
    except KeyError as error:
        raise ValueError(f"unknown frozen policy {policy_id!r}") from error


def authenticate_policy(repository: str | os.PathLike[str], policy_id: str) -> dict[str, Any]:
    """Authenticate one exact artifact without claiming it is runnable."""

    root = Path(repository).resolve()
    spec = _spec(policy_id)
    artifact = _regular_file(root, spec.artifact_path, spec.artifact_sha256)
    result: dict[str, Any] = {
        "artifact_path": spec.artifact_path,
        "artifact_sha256": spec.artifact_sha256,
        "format": FORMAT,
        "policy_id": spec.policy_id,
        "production_ready": False,
        "production_wired": False,
        "public_input_only": True,
        "qualification": spec.qualification,
        "runtime_kind": spec.runtime_kind,
        "version": VERSION,
    }
    if spec.runtime_kind == "submission-zip-cpp-v1":
        result["archive"] = _audit_submission_archive(artifact)
    elif spec.runtime_kind == "run4-native-cpp-v2":
        result["runtime_sources"] = _audit_run42_sources(root)
    elif spec.runtime_kind == "lg45-checkpoint-depth3-v1":
        result["checkpoint_contract"] = _audit_lg45_contract(root)
    else:  # pragma: no cover - constants are validated by tests
        raise FrozenPolicyAdapterError("unsupported frozen runtime kind")
    return result


def _audit_submission_archive(path: Path) -> dict[str, Any]:
    try:
        with zipfile.ZipFile(path, "r", allowZip64=False) as archive:
            infos = archive.infolist()
            names = [info.filename for info in infos]
            if len(infos) > MAX_ARCHIVE_MEMBERS or len(names) != len(set(names)):
                raise FrozenPolicyAdapterError("submission archive has duplicate/excess members")
            if tuple(names) != SUBMISSION_MEMBERS:
                raise FrozenPolicyAdapterError("submission archive member order/set mismatch")
            if sum(info.file_size for info in infos) > MAX_ARCHIVE_UNCOMPRESSED_BYTES:
                raise FrozenPolicyAdapterError("submission archive exceeds size limit")
            for info in infos:
                pure = PurePosixPath(info.filename)
                mode = info.external_attr >> 16
                if (
                    pure.is_absolute()
                    or ".." in pure.parts
                    or info.is_dir()
                    or info.flag_bits & 0x1
                    or (mode and stat.S_ISLNK(mode))
                ):
                    raise FrozenPolicyAdapterError("submission archive contains unsafe member")
            member_hashes = {
                info.filename: hashlib.sha256(archive.read(info)).hexdigest()
                for info in infos
            }
    except (OSError, zipfile.BadZipFile, RuntimeError) as error:
        if isinstance(error, FrozenPolicyAdapterError):
            raise
        raise FrozenPolicyAdapterError("submission archive is unreadable") from error
    return {
        "member_count": len(SUBMISSION_MEMBERS),
        "members": member_hashes,
        "uncompressed_bytes": sum(info.file_size for info in infos),
    }


def _audit_run42_sources(repository: Path) -> dict[str, Any]:
    runtime = repository / "references/run4_cpp_runtime"
    if runtime.is_symlink() or not runtime.is_dir():
        raise FrozenPolicyAdapterError("Run42 reference runtime directory is absent")
    actual_names = {path.name for path in runtime.iterdir() if path.is_file()}
    if actual_names != set(RUN42_RUNTIME_FILES):
        raise FrozenPolicyAdapterError("Run42 reference runtime file set mismatch")
    for name, expected in RUN42_RUNTIME_FILES.items():
        _regular_file(runtime, name, expected)
    payload = json.dumps(
        dict(RUN42_RUNTIME_FILES), separators=(",", ":"), sort_keys=True
    ).encode("ascii")
    return {
        "file_count": len(RUN42_RUNTIME_FILES),
        "files": dict(RUN42_RUNTIME_FILES),
        "manifest_sha256": hashlib.sha256(payload).hexdigest(),
    }


def _strict_json(path: Path) -> dict[str, Any]:
    def reject_constant(token: str) -> None:
        raise ValueError(f"invalid JSON constant {token}")

    try:
        value = json.loads(path.read_bytes(), parse_constant=reject_constant)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as error:
        raise FrozenPolicyAdapterError(f"invalid strict JSON: {path}") from error
    if type(value) is not dict:
        raise FrozenPolicyAdapterError(f"JSON root is not an object: {path}")
    return value


def _audit_lg45_contract(repository: Path) -> dict[str, Any]:
    contract_path = _regular_file(
        repository, LG45_CONTRACT_PATH, LG45_CONTRACT_FILE_SHA256
    )
    contract = _strict_json(contract_path)
    try:
        validated = K.validate_run_contract(contract)
    except (TypeError, ValueError) as error:
        raise FrozenPolicyAdapterError("LG45 run contract is invalid") from error
    if validated["contract_sha256"] != LG45_PARENT_CONTRACT_SHA256:
        raise FrozenPolicyAdapterError("LG45 run contract identity mismatch")
    source = validated.get("source")
    if type(source) is not dict or type(source.get("files")) is not dict:
        raise FrozenPolicyAdapterError("LG45 run contract lacks source bindings")
    for relative, expected in source["files"].items():
        if type(relative) is not str or type(expected) is not str:
            raise FrozenPolicyAdapterError("LG45 source binding is malformed")
        _regular_file(repository, relative, expected)
    config = BC.BCConfig.from_dict(validated["config"])
    if config.active_depth != 3 or config.sha256 != validated["config_sha256"]:
        raise FrozenPolicyAdapterError("LG45 parent config identity mismatch")
    model = validated.get("model")
    runtime = validated.get("runtime")
    if (
        type(model) is not dict
        or model.get("active_depth") != 3
        or model.get("parameter_count") != DEFAULT_SPEC.parameter_count()
        or type(runtime) is not dict
        or runtime.get("compute_dtype") != "bfloat16"
    ):
        raise FrozenPolicyAdapterError("LG45 parent model/runtime contract mismatch")
    return {
        "active_depth": 3,
        "compute_dtype": "bfloat16",
        "contract_sha256": LG45_PARENT_CONTRACT_SHA256,
        "source_file_count": len(source["files"]),
        "source_sha256": source["source_sha256"],
    }


def _build_environment() -> dict[str, str]:
    return {
        "CXX": "g++",
        "LANG": "C",
        "LC_ALL": "C",
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
    }


def _run_build(runtime: Path, executable: str) -> dict[str, Any]:
    try:
        result = subprocess.run(
            ["bash", "build.sh"],
            cwd=runtime,
            env=_build_environment(),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=MAX_BUILD_SECONDS,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise FrozenPolicyAdapterError("native policy build did not complete") from error
    output = result.stdout + result.stderr
    if len(output) > MAX_BUILD_OUTPUT_BYTES:
        raise FrozenPolicyAdapterError("native policy build output exceeded bound")
    if result.returncode != 0:
        detail = output[-4096:].decode("utf-8", "replace")
        raise FrozenPolicyAdapterError(
            f"native policy build failed with {result.returncode}: {detail}"
        )
    binary = runtime / executable
    if binary.is_symlink() or not binary.is_file() or not os.access(binary, os.X_OK):
        raise FrozenPolicyAdapterError("native policy build omitted its executable")
    compiler = subprocess.run(
        ["g++", "--version"],
        env=_build_environment(),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        timeout=30.0,
        check=False,
    )
    if compiler.returncode != 0 or not compiler.stdout:
        raise FrozenPolicyAdapterError("compiler identity probe failed")
    return {
        "binary_sha256": _sha256(binary),
        "compiler": compiler.stdout.splitlines()[0].decode("utf-8", "replace"),
    }


@dataclass(frozen=True)
class PreparedNativePolicy:
    policy_id: str
    run_sh: Path
    environment: Mapping[str, str]
    unset_environment: tuple[str, ...]
    manifest: Mapping[str, Any]

    def process_agent(self) -> ProcessAgent:
        return ProcessAgent(
            self.policy_id,
            self.run_sh,
            env=dict(self.environment),
            unset_env=self.unset_environment,
        )

    def open_session(
        self,
        *,
        seat: int,
        grid_dims: tuple[int, int],
        config: HarnessConfig | None = None,
    ) -> "NativePublicSession":
        return NativePublicSession(self, seat=seat, grid_dims=grid_dims, config=config)


def prepare_native_policy(
    repository: str | os.PathLike[str],
    policy_id: str,
    destination: str | os.PathLike[str],
) -> PreparedNativePolicy:
    """Clean-build one authenticated native policy in a new destination."""

    root = Path(repository).resolve()
    spec = _spec(policy_id)
    if spec.runtime_kind not in ("submission-zip-cpp-v1", "run4-native-cpp-v2"):
        raise ValueError(f"{policy_id} is not a native policy")
    audit = authenticate_policy(root, policy_id)
    target = Path(destination)
    if target.exists() or target.is_symlink():
        raise FrozenPolicyAdapterError("native build destination must not exist")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.mkdir(mode=0o700)

    if spec.runtime_kind == "submission-zip-cpp-v1":
        artifact = root / spec.artifact_path
        try:
            with zipfile.ZipFile(artifact, "r", allowZip64=False) as archive:
                for name in SUBMISSION_MEMBERS:
                    output = target.joinpath(*PurePosixPath(name).parts)
                    output.parent.mkdir(parents=True, exist_ok=True)
                    with archive.open(name, "r") as source, output.open("xb") as sink:
                        shutil.copyfileobj(source, sink, length=1 << 20)
        except (OSError, zipfile.BadZipFile, RuntimeError) as error:
            raise FrozenPolicyAdapterError("authenticated submission extraction failed") from error
        runtime = target / "my_bot_cpp"
        for name in ("build.sh", "run.sh"):
            (runtime / name).chmod(0o700)
        build = _run_build(runtime, "agent")
        environment: dict[str, str] = {}
        unset: tuple[str, ...] = ()
    else:
        runtime = target / "run4_cpp_runtime"
        runtime.mkdir(mode=0o700)
        source = root / "references/run4_cpp_runtime"
        for name, expected in RUN42_RUNTIME_FILES.items():
            original = _regular_file(source, name, expected)
            output = runtime / name
            shutil.copyfile(original, output)
            output.chmod(0o700 if name.endswith(".sh") else 0o600)
        build = _run_build(runtime, "run4-agent")
        environment = {
            "GENBOT_RUN4_WEIGHTS": str((root / spec.artifact_path).resolve())
        }
        unset = ("GENBOT_RUN4_DISABLE_AVX512", "GENBOT_RUN4_DISABLE_SIMD")

    run_sh = runtime / "run.sh"
    if run_sh.is_symlink() or not run_sh.is_file():
        raise FrozenPolicyAdapterError("prepared runtime lacks run.sh")
    manifest = {
        **audit,
        "build": build,
        "production_ready": False,
        "rehearsal_only": True,
        "run_sh_sha256": _sha256(run_sh),
    }
    return PreparedNativePolicy(
        policy_id=policy_id,
        run_sh=run_sh.resolve(),
        environment=MappingProxyType(environment),
        unset_environment=unset,
        manifest=MappingProxyType(manifest),
    )


def _grid_dims(value: tuple[int, int]) -> tuple[int, int]:
    if (
        type(value) is not tuple
        or len(value) != 2
        or any(type(item) is not int for item in value)
        or any(not 18 <= item <= 21 for item in value)
    ):
        raise ValueError("competition grid_dims must be an integer tuple in 18..21")
    return value


def normalize_public_frame(frame: W.WireFrame, grid_dims: tuple[int, int]) -> W.WireFrame:
    """Validate and crop an exact public frame; reject all other input types."""

    if not isinstance(frame, W.WireFrame):
        raise TypeError("frozen policy adapters accept only WireFrame public inputs")
    height, width = _grid_dims(grid_dims)
    grids: list[np.ndarray] = []
    for name in ("type_grid", "owner_grid", "army_grid"):
        array = np.asarray(jax.device_get(getattr(frame, name)))
        if array.ndim != 2 or array.shape[0] < height or array.shape[1] < width:
            raise FrozenPolicyAdapterError(f"public {name} does not cover grid_dims")
        if array.shape not in ((height, width), (21, 21)):
            raise FrozenPolicyAdapterError(f"public {name} has unsupported shape")
        if not np.issubdtype(array.dtype, np.integer):
            raise FrozenPolicyAdapterError(f"public {name} must be integer")
        grids.append(np.asarray(array[:height, :width], dtype=np.int32))
    type_grid, owner_grid, army_grid = grids
    if (
        np.any((type_grid < W.TYPE_FOG) | (type_grid > W.TYPE_STRUCTURE_IN_FOG))
        or np.any((owner_grid < W.OWNER_NEUTRAL) | (owner_grid > W.OWNER_OPP))
        or np.any(army_grid < 0)
    ):
        raise FrozenPolicyAdapterError("public grid value is outside the wire ABI")
    hidden = (type_grid == W.TYPE_FOG) | (type_grid == W.TYPE_STRUCTURE_IN_FOG)
    if np.any(army_grid[hidden] != 0) or np.any(owner_grid[hidden] != W.OWNER_NEUTRAL):
        raise FrozenPolicyAdapterError("public frame exposes hidden army/owner data")
    scalars: list[np.int32] = []
    for name in ("turn", "my_land", "my_army", "opp_land", "opp_army"):
        value = np.asarray(jax.device_get(getattr(frame, name)))
        if value.shape != () or not np.issubdtype(value.dtype, np.integer):
            raise FrozenPolicyAdapterError(f"public scalar {name} must be integer scalar")
        integer = int(value)
        if integer < 0 or integer > np.iinfo(np.int32).max:
            raise FrozenPolicyAdapterError(f"public scalar {name} is outside int32 range")
        scalars.append(np.int32(integer))
    return W.WireFrame(
        type_grid=jnp.asarray(type_grid),
        owner_grid=jnp.asarray(owner_grid),
        army_grid=jnp.asarray(army_grid),
        turn=jnp.asarray(scalars[0]),
        my_land=jnp.asarray(scalars[1]),
        my_army=jnp.asarray(scalars[2]),
        opp_land=jnp.asarray(scalars[3]),
        opp_army=jnp.asarray(scalars[4]),
    )


def encode_public_frame(frame: W.WireFrame, grid_dims: tuple[int, int]) -> str:
    """Encode the validated WireFrame exactly as the competition protocol."""

    checked = normalize_public_frame(frame, grid_dims)
    lines = [
        f"{int(checked.turn)} {int(checked.my_land)} {int(checked.my_army)} "
        f"{int(checked.opp_land)} {int(checked.opp_army)}"
    ]
    for grid in (checked.type_grid, checked.owner_grid, checked.army_grid):
        host = np.asarray(grid, dtype=np.int32)
        lines.extend(" ".join(str(int(value)) for value in row) for row in host)
    return "\n".join(lines) + "\n"


def _public_action_legal(
    frame: W.WireFrame,
    memory: M.MemoryState,
    seat: int,
    grid_dims: tuple[int, int],
    action: Sequence[int],
) -> bool:
    values = tuple(int(value) for value in action)
    if len(values) != P.ACTION_SIZE:
        return False
    if values[0] == P.ENGINE_KIND_PASS:
        return values == (P.ENGINE_KIND_PASS, 0, 0, 0, 0)
    if values[0] == P.ENGINE_KIND_BUILD and values[3:] != (0, 0):
        return False
    inputs = F.actor_inputs(frame, memory, jnp.int32(seat), grid_dims)
    decoded = P.decode_action(
        jnp.asarray(values, jnp.int32), F.ACTOR_BOARD_SIZE, F.ACTOR_BOARD_SIZE
    )
    if not bool(decoded.valid):
        return False
    index = int(decoded.conditional_index)
    if int(decoded.action_type) == P.TYPE_MOVE:
        return bool(inputs.move_mask8.reshape(-1)[index])
    if int(decoded.action_type) == P.TYPE_BUILD:
        return bool(inputs.build_mask.reshape(-1)[index])
    return False


class NativePublicSession(AbstractContextManager["NativePublicSession"]):
    """One native process session fed exclusively validated public frames."""

    def __init__(
        self,
        prepared: PreparedNativePolicy,
        *,
        seat: int,
        grid_dims: tuple[int, int],
        config: HarnessConfig | None,
    ):
        if seat not in (0, 1):
            raise ValueError("seat must be 0 or 1")
        self.prepared = prepared
        self.seat = seat
        self.grid_dims = _grid_dims(grid_dims)
        self._harness = SubmissionHarness(
            prepared.run_sh,
            player_id=seat,
            height=self.grid_dims[0],
            width=self.grid_dims[1],
            config=config,
            stderr=subprocess.DEVNULL,
            env=prepared.environment,
            unset_env=prepared.unset_environment,
        )
        self._memory: M.MemoryState | None = None
        self._last_turn: int | None = None
        self._closed = False

    def __enter__(self) -> "NativePublicSession":
        return self

    def act(self, frame: W.WireFrame) -> tuple[int, int, int, int, int]:
        if self._closed:
            raise FrozenPolicyAdapterError("native public session is closed")
        checked = normalize_public_frame(frame, self.grid_dims)
        turn = int(checked.turn)
        if self._last_turn is None:
            if turn != 0:
                raise FrozenPolicyAdapterError("a public session must begin at turn zero")
            next_memory = M.init_from_frame(checked)
        else:
            if turn != self._last_turn + 1:
                raise FrozenPolicyAdapterError("public turns must be contiguous")
            assert self._memory is not None
            next_memory = M.update(self._memory, checked)
        outcome = self._harness.request(encode_public_frame(checked, self.grid_dims))
        if outcome.fault is not None or outcome.forfeited:
            self.close()
            raise FrozenPolicyAdapterError(
                "native policy protocol failure: "
                f"fault={outcome.fault!r} forfeit={outcome.forfeit!r}"
            )
        action = tuple(int(value) for value in outcome.action)
        if not _public_action_legal(
            checked, next_memory, self.seat, self.grid_dims, action
        ):
            self.close()
            raise FrozenPolicyAdapterError("native policy emitted a public-illegal action")
        self._memory = next_memory
        self._last_turn = turn
        return action  # type: ignore[return-value]

    def close(self) -> None:
        if not self._closed:
            self._harness.close()
            self._closed = True

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()


@dataclass(frozen=True)
class LG45ParentDecision:
    action: tuple[int, int, int, int, int]
    inputs: H.LG45ActorInputs
    outputs: N.LG45Outputs
    valid: bool


class LG45ParentAdapter:
    """Authenticated depth-3 parent on CPU, not yet a production adapter."""

    def __init__(
        self,
        *,
        params: Any,
        config: BC.BCConfig,
        manifest: Mapping[str, Any],
        cpu_device: Any,
    ):
        self.params = params
        self.config = config
        self.manifest = MappingProxyType(dict(manifest))
        self.cpu_device = cpu_device

        def forward(inputs: H.LG45ActorInputs) -> N.LG45Outputs:
            return N.actor_forward(
                self.params,
                inputs,
                DEFAULT_SPEC,
                active_depth=3,
                compute_dtype=jnp.bfloat16,
            )

        # Parameters and all session inputs are explicitly placed on this CPU.
        # JAX therefore specializes the compiled call for CPU without the
        # deprecated jit(device=...) argument.
        self._forward = jax.jit(forward)

    def open_cpu_session(
        self, *, seat: int, grid_dims: tuple[int, int]
    ) -> "LG45ParentPublicSession":
        return LG45ParentPublicSession(self, seat=seat, grid_dims=grid_dims)


def load_lg45_parent_cpu(
    repository: str | os.PathLike[str],
) -> LG45ParentAdapter:
    """Load the exact parent on CPU after checkpoint/contract/source checks."""

    root = Path(repository).resolve()
    spec = _spec("lg45-parent")
    audit = authenticate_policy(root, spec.policy_id)
    checkpoint = root / spec.artifact_path
    cpu_devices = jax.devices("cpu")
    if len(cpu_devices) != 1:
        raise FrozenPolicyAdapterError("LG45 CPU parity requires exactly one CPU backend")
    cpu = cpu_devices[0]
    try:
        with jax.default_device(cpu):
            state, contract, metadata = K.load(
                checkpoint,
                expected_sha256=spec.artifact_sha256,
                expected_contract_sha256=LG45_PARENT_CONTRACT_SHA256,
            )
    except (OSError, TypeError, ValueError) as error:
        raise FrozenPolicyAdapterError("LG45 parent checkpoint load failed") from error
    if not isinstance(state, BC.BCTrainState):
        raise FrozenPolicyAdapterError("LG45 parent checkpoint state type mismatch")
    disk_contract = _strict_json(root / LG45_CONTRACT_PATH)
    if contract != disk_contract or metadata.get("step") != 32_768:
        raise FrozenPolicyAdapterError("LG45 parent checkpoint metadata/contract mismatch")
    config = BC.BCConfig.from_dict(contract["config"])
    params = jax.device_put(state.params, cpu)
    manifest = {
        **audit,
        "active_depth": 3,
        "compute_backend": "cpu",
        "compute_dtype": "bfloat16",
        "hierarchical_selector": "training.policy.greedy-v1",
        "production_ready": False,
        "rtx_benchmark": "deferred-until-evaluator-source-freeze",
        "tactical_overlay": False,
    }
    return LG45ParentAdapter(
        params=params, config=config, manifest=manifest, cpu_device=cpu
    )


class LG45ParentPublicSession:
    """Sequential public memory/history session for CPU parity and smoke only."""

    def __init__(
        self,
        adapter: LG45ParentAdapter,
        *,
        seat: int,
        grid_dims: tuple[int, int],
    ):
        if seat not in (0, 1):
            raise ValueError("seat must be 0 or 1")
        self.adapter = adapter
        self.seat = seat
        self.grid_dims = _grid_dims(grid_dims)
        self._memory: M.MemoryState | None = None
        self._history: H.LG45HistoryState | None = None
        self._last_turn: int | None = None

    def decide(self, frame: W.WireFrame) -> LG45ParentDecision:
        checked = normalize_public_frame(frame, self.grid_dims)
        checked = jax.device_put(checked, self.adapter.cpu_device)
        turn = int(checked.turn)
        with jax.default_device(self.adapter.cpu_device):
            if self._last_turn is None:
                if turn != 0:
                    raise FrozenPolicyAdapterError("a public session must begin at turn zero")
                next_memory = M.init_from_frame(checked)
                next_history = H.init_from_frame(checked)
            else:
                if turn != self._last_turn + 1:
                    raise FrozenPolicyAdapterError("public turns must be contiguous")
                assert self._memory is not None and self._history is not None
                next_memory = M.update(self._memory, checked)
                next_history = H.update(self._history, checked)
            inputs = H.actor_inputs(
                checked,
                next_memory,
                next_history,
                jnp.int32(self.seat),
                self.grid_dims,
            )
            outputs = self.adapter._forward(inputs)
            finite = all(
                bool(jnp.all(jnp.isfinite(value))) for value in outputs
            )
            distribution = P.make_dist(
                outputs, inputs.move_mask8, inputs.build_mask
            )
            action_array = P.greedy(distribution).astype(jnp.int32)
            legal = bool(jnp.isfinite(P.log_prob(distribution, action_array)))
            action = tuple(int(value) for value in np.asarray(action_array))
        valid = finite and legal and _public_action_legal(
            checked, next_memory, self.seat, self.grid_dims, action
        )
        if not valid:
            raise FrozenPolicyAdapterError("LG45 parent inference failed closed")
        self._memory = next_memory
        self._history = next_history
        self._last_turn = turn
        return LG45ParentDecision(
            action=action,  # type: ignore[arg-type]
            inputs=inputs,
            outputs=outputs,
            valid=True,
        )

    def act(self, frame: W.WireFrame) -> tuple[int, int, int, int, int]:
        return self.decide(frame).action


__all__ = [
    "FORMAT",
    "VERSION",
    "FrozenPolicyAdapterError",
    "FrozenPolicySpec",
    "LG45ParentAdapter",
    "LG45ParentDecision",
    "LG45ParentPublicSession",
    "NativePublicSession",
    "POLICIES",
    "PreparedNativePolicy",
    "RUN42_RUNTIME_FILES",
    "SUBMISSION_MEMBERS",
    "authenticate_policy",
    "encode_public_frame",
    "load_lg45_parent_cpu",
    "normalize_public_frame",
    "prepare_native_policy",
]
