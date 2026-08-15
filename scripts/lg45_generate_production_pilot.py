#!/usr/bin/env python3
"""Guarded staged runner for the authenticated, non-admitted 5M raw pilot.

Stages are deliberately separate:

``dry-plan``
    Rebuild and authenticate the frozen 5M/294-wave plan without writing.
``boards``
    Materialize (or exactly resume) the 1,150 train-only unique boards.
``smoke``
    Run one captured turn in 16 fixed waves covering every native dimension
    and every policy ID.  Smoke traces are validated but never appended.
``collect``
    Execute all 294 complete waves in order and durably append each successful
    wave to the exact-resume raw writer.  A partial-wave prefix is rerun and
    adopted only when its packed payload is byte-semantically identical.
``status``
    Read the runner/board/raw progress without opening a writer or workload.

The command name itself is the stage authorization.  There is no additional
confirmation flag, no configurable target, and no 50M path.  Every durable
artifact remains ``production_admissible=false`` and no admission, interval,
publisher, compactor, training, or deletion work is performed here.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import ctypes
from dataclasses import dataclass
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
from typing import Any, Iterator, Mapping, Sequence


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))


FORMAT = "lg45-production-corpus-pilot-runner"
VERSION = 1
TARGET_ACTOR_TURNS = 5_000_000
EXPECTED_GROUPS = 1_150
EXPECTED_EPISODES = 2_300
EXPECTED_WAVES = 294
EPISODE_HORIZON = 1_200
CPU_WORKERS = 24
MAX_INFLIGHT_WAVES = 1
MAX_WALL_SECONDS = 18 * 60 * 60
SMOKE_WAVE_ORDINALS = (
    2,
    27,
    47,
    49,
    65,
    81,
    105,
    113,
    130,
    150,
    161,
    177,
    203,
    209,
    224,
    240,
)
EXPECTED_TRACE_BRIDGE_SHA256 = (
    "84b29779c446d375db66eb09e9d87d0037ba240b1791149df5215604cc9f2adc"
)
EXPECTED_PILOT_PLAN_SHA256 = (
    "5cc864a4809792d6fc51738b3d5efa2d139095f736f2f3db1ba6e72eef7befa9"
)
REQUIRED_ENVIRONMENT = {
    "CUDA_VISIBLE_DEVICES": "0",
    "JAX_PLATFORMS": "cuda,cpu",
    "LC_ALL": "C.UTF-8",
    "PYTHONDONTWRITEBYTECODE": "1",
    "PYTHONHASHSEED": "0",
    "PYTHONNOUSERSITE": "1",
    "TZ": "UTC",
    "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
}
FORBIDDEN_ENVIRONMENT = (
    "PYTHONHOME",
    "PYTHONPATH",
    "PYTHONSTARTUP",
    "PYTHONUSERBASE",
)
CONTROL_DIRECTORY = "control"
BOARDS_DIRECTORY = "boards"
RAW_DIRECTORY = "raw"
BOARDS_REPORT = "boards.json"
SMOKE_REPORT = "smoke.json"
COLLECT_REPORT = "collect.json"
COLLECT_PROGRESS = "collect-progress.json"
RUNNER_LOCK = ".pilot-runner.lock"
_REPORT_DOMAIN = b"generals-bots-lg45-production-pilot-runner-report-v1\0"
_NVML_LIBRARY = Path("/usr/lib/x86_64-linux-gnu/libnvidia-ml.so.1")
_NVML_SUCCESS = 0
_NVML_ERROR_INSUFFICIENT_SIZE = 7
_NVML_TEMPERATURE_GPU = 0
_NVML_VALUE_NOT_AVAILABLE = (1 << 64) - 1
_NATIVE_EXTERNAL_POLICY_IDS = frozenset(("run3", "a9", "run42"))
_NATIVE_FIRST_ACTOR_SUBSTAGE = "canonical-native-first-bounded-parallel-v3"
_NATIVE_ACTOR_CONCURRENCY = 8


class ProductionPilotRunnerError(RuntimeError):
    """A staged pilot dependency, authorization boundary, or monitor failed."""


@dataclass(frozen=True)
class Layout:
    output: Path
    control: Path
    boards: Path
    raw: Path


def _canonical_json(value: Any) -> bytes:
    try:
        return json.dumps(
            value,
            allow_nan=False,
            ensure_ascii=True,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("ascii")
    except (TypeError, ValueError, UnicodeError) as error:
        raise ProductionPilotRunnerError("runner value is not canonical JSON") from error


def _plain_json(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(name): _plain_json(item) for name, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain_json(item) for item in value]
    if type(value) in (str, int, float, bool) or value is None:
        return value
    raise ProductionPilotRunnerError(
        f"runner authentication contains non-JSON value {type(value).__name__}"
    )


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _file_sha256(path: Path) -> str:
    if path.is_symlink() or not path.is_file():
        raise ProductionPilotRunnerError(f"source/artifact is absent or unsafe: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _layout(output: Path, *, must_exist: bool) -> Layout:
    value = output.expanduser().resolve(strict=False)
    if value in (Path("/"), REPOSITORY_ROOT, REPOSITORY_ROOT.parent):
        raise ProductionPilotRunnerError("pilot output path is dangerously broad")
    if must_exist:
        if value.is_symlink() or not value.is_dir():
            raise ProductionPilotRunnerError("pilot output root is absent or unsafe")
    else:
        if value.exists() or value.is_symlink():
            raise ProductionPilotRunnerError("fresh pilot output root already exists")
        if value.parent.is_symlink() or not value.parent.is_dir():
            raise ProductionPilotRunnerError("pilot output parent is absent or unsafe")
    return Layout(
        output=value,
        control=value / CONTROL_DIRECTORY,
        boards=value / BOARDS_DIRECTORY,
        raw=value / RAW_DIRECTORY,
    )


def _create_fresh_layout(layout: Layout) -> None:
    layout.output.mkdir()
    layout.control.mkdir()


def _validate_existing_layout(layout: Layout) -> None:
    if layout.control.is_symlink() or not layout.control.is_dir():
        raise ProductionPilotRunnerError("pilot control directory is absent or unsafe")
    allowed = {CONTROL_DIRECTORY, BOARDS_DIRECTORY, RAW_DIRECTORY}
    unexpected = sorted(path.name for path in layout.output.iterdir() if path.name not in allowed)
    if unexpected:
        raise ProductionPilotRunnerError(
            f"pilot output contains unexpected root members: {unexpected}"
        )
    allowed_control = {
        RUNNER_LOCK,
        BOARDS_REPORT,
        SMOKE_REPORT,
        COLLECT_PROGRESS,
        COLLECT_REPORT,
    }
    unexpected_control = sorted(
        path.name
        for path in layout.control.iterdir()
        if path.name not in allowed_control
    )
    if unexpected_control:
        raise ProductionPilotRunnerError(
            "pilot control directory contains unexpected members: "
            f"{unexpected_control}"
        )


@contextmanager
def _exclusive_stage_lease(layout: Layout) -> Iterator[None]:
    if layout.control.is_symlink() or not layout.control.is_dir():
        raise ProductionPilotRunnerError("pilot control directory is absent or unsafe")
    path = layout.control / RUNNER_LOCK
    if path.is_symlink():
        raise ProductionPilotRunnerError("pilot runner lock is unsafe")
    lock = path.open("a+b")
    try:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ProductionPilotRunnerError(
                "another pilot stage owns the output root"
            ) from error
        yield
    finally:
        fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
        lock.close()


def _seal_report(stage: str, payload: Mapping[str, Any]) -> dict[str, Any]:
    descriptor = {
        **dict(payload),
        "format": FORMAT,
        "go_for_bulk_generation": False,
        "production_admissible": False,
        "production_ready": False,
        "stage": stage,
        "target_actor_turns": TARGET_ACTOR_TURNS,
        "version": VERSION,
    }
    return {
        **descriptor,
        "report_sha256": _sha256_bytes(
            _REPORT_DOMAIN + _canonical_json(descriptor)
        ),
    }


def _validate_report(value: Any, stage: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ProductionPilotRunnerError(f"{stage} report is not an object")
    descriptor = {name: item for name, item in value.items() if name != "report_sha256"}
    if (
        value.get("format") != FORMAT
        or value.get("version") != VERSION
        or value.get("stage") != stage
        or value.get("target_actor_turns") != TARGET_ACTOR_TURNS
        or value.get("production_admissible") is not False
        or value.get("production_ready") is not False
        or value.get("go_for_bulk_generation") is not False
        or value.get("report_sha256")
        != _sha256_bytes(_REPORT_DOMAIN + _canonical_json(descriptor))
    ):
        raise ProductionPilotRunnerError(f"{stage} report identity changed")
    return value


def _load_json(path: Path) -> Any:
    if path.is_symlink() or not path.is_file():
        raise ProductionPilotRunnerError(f"JSON artifact is absent or unsafe: {path}")
    try:
        with path.open("rb") as handle:
            return json.load(handle)
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ProductionPilotRunnerError(f"cannot read JSON artifact: {path}") from error


def _write_or_adopt_report(modules: SimpleNamespace, path: Path, value: Mapping[str, Any]) -> None:
    if path.exists() or path.is_symlink():
        if _load_json(path) != dict(value):
            raise ProductionPilotRunnerError(f"runner report collision: {path}")
        return
    modules.CF.write_json_atomic(path, dict(value), replace=False)
    if _load_json(path) != dict(value):
        raise ProductionPilotRunnerError(f"reopened runner report changed: {path}")


def _load_modules() -> SimpleNamespace:
    # Imports are intentionally delayed until the environment/interpreter check
    # has run; several of these modules import JAX at module scope.
    import jax

    from training.lg45 import corpus_format as CF
    from training.lg45 import corpus_v2_production_sampler as P
    from training.lg45 import corpus_v2_runtime as RT
    from training.lg45 import parent_rollout_benchmark as B
    from training.lg45 import production_corpus_pilot as RAW
    from training.lg45 import production_rollout_allshape as AS
    from training.lg45 import production_rollout_orchestrator as O
    from training.lg45 import production_rollout_rehearsal as R

    return SimpleNamespace(
        AS=AS,
        B=B,
        CF=CF,
        O=O,
        P=P,
        R=R,
        RAW=RAW,
        RT=RT,
        jax=jax,
    )


def _preflight_environment() -> tuple[SimpleNamespace, dict[str, Any]]:
    # Import only the NumPy/runtime identity module before JAX-heavy modules.
    from training.lg45 import corpus_v2_runtime as RT

    expected_python = RT.expected_python(REPOSITORY_ROOT).resolve()
    if Path(sys.executable).resolve() != expected_python:
        raise ProductionPilotRunnerError("pilot runner is not using exact .venv-train Python")
    changed = {
        name: os.environ.get(name)
        for name, expected in REQUIRED_ENVIRONMENT.items()
        if os.environ.get(name) != expected
    }
    forbidden = {name: os.environ.get(name) for name in FORBIDDEN_ENVIRONMENT if name in os.environ}
    if changed or forbidden:
        raise ProductionPilotRunnerError(
            f"pilot environment changed; required={changed}, forbidden={sorted(forbidden)}"
        )
    if len(os.sched_getaffinity(0)) < CPU_WORKERS:
        raise ProductionPilotRunnerError("pilot runner lacks 24 CPU-affinity lanes")
    try:
        runtime = RT.preflight()
    except RT.CorpusProductionRuntimeError as error:
        raise ProductionPilotRunnerError(f"exact production runtime preflight failed: {error}") from error
    modules = _load_modules()
    trace_source = REPOSITORY_ROOT / "training/lg45/production_rollout_allshape.py"
    if _file_sha256(trace_source) != EXPECTED_TRACE_BRIDGE_SHA256:
        raise ProductionPilotRunnerError("authenticated transition-trace bridge source changed")
    if (
        modules.AS.CPU_WORKERS != CPU_WORKERS
        or modules.P.EPISODE_HORIZON != EPISODE_HORIZON
        or modules.R.DEFAULT_CPU_WORKERS != CPU_WORKERS
        or modules.R.MAX_INFLIGHT_WAVES != 3
    ):
        raise ProductionPilotRunnerError("frozen host/horizon constants changed")
    return modules, runtime


def _plan_bundle(modules: SimpleNamespace) -> tuple[dict[str, Any], dict[str, Any]]:
    plan = modules.RAW.build_pilot_plan(REPOSITORY_ROOT)
    modules.RAW.validate_pilot_plan(plan, repository=REPOSITORY_ROOT)
    allshape = modules.AS.build_allshape_plan(
        REPOSITORY_ROOT, TARGET_ACTOR_TURNS, representative=False
    )
    waves = allshape.get("waves")
    if (
        plan.get("plan_sha256") != EXPECTED_PILOT_PLAN_SHA256
        or
        plan.get("target_actor_turns") != TARGET_ACTOR_TURNS
        or plan.get("group_count") != EXPECTED_GROUPS
        or plan.get("episode_count") != EXPECTED_EPISODES
        or plan.get("wave_count") != EXPECTED_WAVES
        or plan.get("production_admissible") is not False
        or plan.get("production_ready") is not False
        or plan.get("go_for_bulk_generation") is not False
        or plan.get("allshape_plan_sha256") != allshape.get("plan_sha256")
        or not isinstance(waves, list)
        or len(waves) != EXPECTED_WAVES
        or [wave.get("wave_ordinal") for wave in waves]
        != list(range(1, EXPECTED_WAVES + 1))
    ):
        raise ProductionPilotRunnerError("frozen 5M pilot topology changed")
    phases = [wave.get("phase") for wave in waves]
    first_calibration = phases.index("natural-calibration")
    if (
        any(phase != "mixed" for phase in phases[:first_calibration])
        or any(phase != "natural-calibration" for phase in phases[first_calibration:])
    ):
        raise ProductionPilotRunnerError("natural calibration is not last")
    smoke_waves = [waves[ordinal - 1] for ordinal in SMOKE_WAVE_ORDINALS]
    smoke_dims = {tuple(wave["grid_dims"]) for wave in smoke_waves}
    assignment = modules.O.build_production_rollout_manifest(TARGET_ACTOR_TURNS)
    selected_groups = {
        index
        for wave in smoke_waves
        for index in wave["assignment_group_indices"]
    }
    all_policies = {
        policy
        for group in assignment["groups"]
        for member in group["members"]
        for policy in member["policies_by_seat"]
    }
    smoke_policies = {
        policy
        for index in selected_groups
        for member in assignment["groups"][index]["members"]
        for policy in member["policies_by_seat"]
    }
    if (
        smoke_dims != set(modules.AS.ALL_GRID_DIMS)
        or smoke_policies != all_policies
        or len(all_policies) != 29
        or len(selected_groups) != 66
        or sum(wave["game_lanes"] for wave in smoke_waves) != 132
    ):
        raise ProductionPilotRunnerError("fixed one-turn smoke coverage changed")
    return plan, allshape


def _plan_summary(plan: Mapping[str, Any], allshape: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "allshape_plan_sha256": allshape["plan_sha256"],
        "calibration_last": True,
        "episode_count": EXPECTED_EPISODES,
        "group_count": EXPECTED_GROUPS,
        "group_order_sha256": plan["group_order_sha256"],
        "heldout_binding_sha256": plan["heldout_exclusions"]["binding_sha256"],
        "pilot_plan_sha256": plan["plan_sha256"],
        "policy_count": plan["policy_registry"]["policy_count"],
        "smoke_game_lanes": 132,
        "smoke_group_count": 66,
        "smoke_wave_ordinals": list(SMOKE_WAVE_ORDINALS),
        "target_actor_turns": TARGET_ACTOR_TURNS,
        "wave_count": EXPECTED_WAVES,
    }


class _NVMLProcessInfoV2(ctypes.Structure):
    _fields_ = (
        ("pid", ctypes.c_uint),
        ("usedGpuMemory", ctypes.c_ulonglong),
        ("gpuInstanceId", ctypes.c_uint),
        ("computeInstanceId", ctypes.c_uint),
    )


@dataclass(frozen=True)
class NVMLSnapshot:
    monotonic_seconds: float
    processes: tuple[tuple[int, int], ...]
    temperature_c: int
    unix_seconds: float


class SharedNVMLProbe:
    """One process-local NVML handle shared by both exact monitor cadences."""

    def __init__(self) -> None:
        if os.environ.get("CUDA_VISIBLE_DEVICES") != "0":
            raise ProductionPilotRunnerError("NVML probe requires visible GPU index 0")
        if _NVML_LIBRARY.is_symlink():
            library_path = _NVML_LIBRARY.resolve(strict=True)
        else:
            library_path = _NVML_LIBRARY
        if not library_path.is_file():
            raise ProductionPilotRunnerError("exact NVML library is absent")
        try:
            library = ctypes.CDLL(
                str(_NVML_LIBRARY), mode=os.RTLD_LOCAL | os.RTLD_NOW
            )
        except OSError as error:
            raise ProductionPilotRunnerError("cannot load exact NVML library") from error
        library.nvmlInit_v2.argtypes = ()
        library.nvmlInit_v2.restype = ctypes.c_int
        library.nvmlShutdown.argtypes = ()
        library.nvmlShutdown.restype = ctypes.c_int
        library.nvmlErrorString.argtypes = (ctypes.c_int,)
        library.nvmlErrorString.restype = ctypes.c_char_p
        library.nvmlDeviceGetCount_v2.argtypes = (
            ctypes.POINTER(ctypes.c_uint),
        )
        library.nvmlDeviceGetCount_v2.restype = ctypes.c_int
        library.nvmlDeviceGetHandleByIndex_v2.argtypes = (
            ctypes.c_uint,
            ctypes.POINTER(ctypes.c_void_p),
        )
        library.nvmlDeviceGetHandleByIndex_v2.restype = ctypes.c_int
        library.nvmlDeviceGetComputeRunningProcesses_v3.argtypes = (
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint),
            ctypes.POINTER(_NVMLProcessInfoV2),
        )
        library.nvmlDeviceGetComputeRunningProcesses_v3.restype = ctypes.c_int
        library.nvmlDeviceGetTemperature.argtypes = (
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_uint),
        )
        library.nvmlDeviceGetTemperature.restype = ctypes.c_int
        library.nvmlDeviceGetUUID.argtypes = (
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_uint,
        )
        library.nvmlDeviceGetUUID.restype = ctypes.c_int
        self._library = library
        self._lock = threading.Lock()
        self._closed = False
        self._samples = 0
        self.library_path = library_path
        self.library_sha256 = _file_sha256(library_path)
        self._check(library.nvmlInit_v2(), "initialize")
        device_count = ctypes.c_uint()
        handle = ctypes.c_void_p()
        try:
            self._check(
                library.nvmlDeviceGetCount_v2(ctypes.byref(device_count)),
                "count physical devices",
            )
            if device_count.value != 1:
                raise ProductionPilotRunnerError(
                    "NVML expected exactly one physical GPU"
                )
            self._check(
                library.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(handle)),
                "resolve device 0",
            )
            if not handle.value:
                raise ProductionPilotRunnerError("NVML returned a null device handle")
            uuid = ctypes.create_string_buffer(96)
            self._check(
                library.nvmlDeviceGetUUID(handle, uuid, len(uuid)),
                "read device UUID",
            )
        except BaseException:
            library.nvmlShutdown()
            self._closed = True
            raise
        try:
            device_uuid = uuid.value.decode("ascii")
        except UnicodeDecodeError as error:
            library.nvmlShutdown()
            self._closed = True
            raise ProductionPilotRunnerError("NVML device UUID is not ASCII") from error
        if not device_uuid.startswith("GPU-"):
            library.nvmlShutdown()
            self._closed = True
            raise ProductionPilotRunnerError("NVML device UUID changed")
        self._handle = handle
        self.device_uuid = device_uuid

    def _error(self, code: int) -> str:
        try:
            value = self._library.nvmlErrorString(code)
            return value.decode("utf-8", "replace") if value else f"code {code}"
        except BaseException:
            return f"code {code}"

    def _check(self, code: int, operation: str) -> None:
        if code != _NVML_SUCCESS:
            raise ProductionPilotRunnerError(
                f"NVML {operation} failed: {self._error(code)}"
            )

    def _processes(self) -> tuple[tuple[int, int], ...]:
        count = ctypes.c_uint(0)
        code = self._library.nvmlDeviceGetComputeRunningProcesses_v3(
            self._handle, ctypes.byref(count), None
        )
        if code == _NVML_SUCCESS and count.value == 0:
            return ()
        if code not in (_NVML_SUCCESS, _NVML_ERROR_INSUFFICIENT_SIZE):
            self._check(code, "count compute processes")
        capacity = max(8, int(count.value) + 8)
        for _ in range(4):
            entries = (_NVMLProcessInfoV2 * capacity)()
            actual = ctypes.c_uint(capacity)
            code = self._library.nvmlDeviceGetComputeRunningProcesses_v3(
                self._handle, ctypes.byref(actual), entries
            )
            if code == _NVML_ERROR_INSUFFICIENT_SIZE:
                capacity = max(capacity * 2, int(actual.value) + 8)
                continue
            self._check(code, "read compute processes")
            if actual.value > capacity:
                raise ProductionPilotRunnerError(
                    "NVML process count exceeded its returned capacity"
                )
            result: dict[int, int] = {}
            for index in range(actual.value):
                entry = entries[index]
                memory = int(entry.usedGpuMemory)
                if memory == _NVML_VALUE_NOT_AVAILABLE:
                    raise ProductionPilotRunnerError(
                        "NVML process memory is unavailable"
                    )
                pid = int(entry.pid)
                if pid <= 0:
                    raise ProductionPilotRunnerError(
                        "NVML returned an invalid compute PID"
                    )
                mebibytes = (memory + (1 << 20) - 1) >> 20
                result[pid] = result.get(pid, 0) + mebibytes
            return tuple(sorted(result.items()))
        raise ProductionPilotRunnerError(
            "NVML compute-process inventory did not stabilize"
        )

    def sample(self) -> NVMLSnapshot:
        with self._lock:
            if self._closed:
                raise ProductionPilotRunnerError("NVML probe is closed")
            processes = self._processes()
            temperature = ctypes.c_uint()
            self._check(
                self._library.nvmlDeviceGetTemperature(
                    self._handle,
                    _NVML_TEMPERATURE_GPU,
                    ctypes.byref(temperature),
                ),
                "read GPU temperature",
            )
            value = int(temperature.value)
            if not 0 <= value <= 255:
                raise ProductionPilotRunnerError(
                    "NVML GPU temperature is outside uint8 bounds"
                )
            self._samples += 1
            return NVMLSnapshot(
                monotonic_seconds=time.monotonic(),
                processes=processes,
                temperature_c=value,
                unix_seconds=time.time(),
            )

    @property
    def identity(self) -> dict[str, Any]:
        with self._lock:
            return {
                "backend": "ctypes-nvml-v3",
                "device_index": 0,
                "device_uuid": self.device_uuid,
                "physical_device_count": 1,
                "library_path": str(self.library_path),
                "library_sha256": self.library_sha256,
                "samples": self._samples,
            }

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            code = self._library.nvmlShutdown()
            self._closed = True
            self._check(code, "shutdown")


class LocalNVMLGPUMonitor:
    """The prior 10 Hz GPU contract without per-sample fork/exec churn."""

    def __init__(self, probe: SharedNVMLProbe, interval_seconds: float = 0.1):
        if type(probe) is not SharedNVMLProbe or interval_seconds != 0.1:
            raise ProductionPilotRunnerError("local NVML monitor contract changed")
        self.probe = probe
        self.interval_seconds = interval_seconds
        self.pid = os.getpid()
        self._records: list[NVMLSnapshot] = []
        self._sample_lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._inference_start = 0
        self._error: BaseException | None = None
        self._report: dict[str, Any] | None = None

    def _sample(self) -> int:
        with self._sample_lock:
            self._records.append(self.probe.sample())
            return len(self._records) - 1

    def start(self) -> None:
        if self._thread is not None:
            raise ProductionPilotRunnerError("local NVML monitor already started")
        self._sample()
        foreign = sorted(pid for pid, _ in self._records[-1].processes if pid != self.pid)
        if foreign:
            raise ProductionPilotRunnerError(
                f"GPU is not exclusive before launch: {foreign}"
            )
        self._thread = threading.Thread(
            target=self._loop, name="lg45-pilot-nvml", daemon=True
        )
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop.wait(self.interval_seconds):
            try:
                self._sample()
            except BaseException as error:
                self._error = error
                return

    def mark_inference(self) -> None:
        self._inference_start = self._sample()

    def stop(self) -> dict[str, Any]:
        if self._report is not None:
            return self._report
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=10.0)
            if self._thread.is_alive():
                raise ProductionPilotRunnerError(
                    "local NVML monitor thread did not stop"
                )
        self._sample()
        if self._error is not None:
            raise ProductionPilotRunnerError(
                f"local NVML monitor failed: {type(self._error).__name__}: "
                f"{self._error}"
            )
        foreign = sorted(
            {
                pid
                for record in self._records
                for pid, _ in record.processes
                if pid != self.pid
            }
        )
        if foreign:
            raise ProductionPilotRunnerError(
                f"foreign GPU compute processes appeared: {foreign}"
            )
        all_values = [
            dict(record.processes).get(self.pid, 0) for record in self._records
        ]
        inference_values = all_values[self._inference_start :]
        gaps = [
            later.monotonic_seconds - earlier.monotonic_seconds
            for earlier, later in zip(self._records, self._records[1:])
        ]
        self._report = {
            "backend": "ctypes-nvml-v3",
            "foreign_gpu_pids": [],
            "maximum_gpu_temperature_c": max(
                record.temperature_c for record in self._records
            ),
            "maximum_sample_gap_ms": 1000.0 * max(gaps, default=0.0),
            "observed_pids": [self.pid] if any(all_values) else [],
            "peak_end_to_end_mib": max(all_values, default=0),
            "peak_inference_mib": max(inference_values, default=0),
            "probe": self.probe.identity,
            "samples": len(self._records),
            "sampling_interval_ms": 100.0,
        }
        return self._report


class PilotSafetySampler:
    """Synchronous 18-hour hard stops layered over threaded host/GPU monitors."""

    def __init__(
        self,
        modules: SimpleNamespace,
        output: Path,
        probe: SharedNVMLProbe,
    ):
        if output.is_symlink() or not output.is_dir():
            raise ProductionPilotRunnerError("safety output root is unsafe")
        self.modules = modules
        self.output = output
        self.probe = probe
        self.pid = os.getpid()
        self.started = time.monotonic()
        self.lock = threading.Lock()
        self.samples = 0
        self.gpu_samples = 0
        self.last_gpu_sample = float("-inf")
        self.peak_rss = 0
        self.peak_swap = 0
        self.peak_processes = 0
        self.minimum_available: int | None = None
        self.minimum_disk = shutil.disk_usage(output).free
        self.peak_own_gpu_mib = 0
        self.peak_total_gpu_mib = 0
        self.peak_gpu_temperature_c = 0

    def check(self, *, force_gpu: bool = False) -> None:
        AS, R = self.modules.AS, self.modules.R
        with self.lock:
            pids = tuple(R._descendant_pids(self.pid))
            rss = sum(R._proc_status_value(pid, "VmRSS") or 0 for pid in pids)
            swap = sum(R._proc_status_value(pid, "VmSwap") or 0 for pid in pids)
            available = R._meminfo_value("MemAvailable")
            if available is None:
                raise ProductionPilotRunnerError("cannot sample host MemAvailable")
            free = shutil.disk_usage(self.output).free
            now = time.monotonic()
            self.samples += 1
            self.peak_rss = max(self.peak_rss, rss)
            self.peak_swap = max(self.peak_swap, swap)
            self.peak_processes = max(self.peak_processes, len(pids))
            self.minimum_available = (
                available
                if self.minimum_available is None
                else min(self.minimum_available, available)
            )
            self.minimum_disk = min(self.minimum_disk, free)
            if force_gpu or now - self.last_gpu_sample >= 0.5:
                snapshot = self.probe.sample()
                processes = dict(snapshot.processes)
                foreign = sorted(pid for pid in processes if pid != self.pid)
                own = processes.get(self.pid, 0)
                total = sum(processes.values())
                temperature = snapshot.temperature_c
                self.gpu_samples += 1
                self.last_gpu_sample = now
                self.peak_own_gpu_mib = max(self.peak_own_gpu_mib, own)
                self.peak_total_gpu_mib = max(self.peak_total_gpu_mib, total)
                self.peak_gpu_temperature_c = max(
                    self.peak_gpu_temperature_c, temperature
                )
                if foreign:
                    raise ProductionPilotRunnerError(
                        f"foreign GPU compute processes appeared: {foreign}"
                    )
                if own > AS.MAX_GATE_OWN_GPU_MEMORY_MIB:
                    raise ProductionPilotRunnerError("own GPU memory exceeded 4 GiB")
                if total > AS.MAX_GATE_TOTAL_GPU_MEMORY_MIB:
                    raise ProductionPilotRunnerError("total GPU memory exceeded 6 GiB")
                if temperature >= AS.MAX_GATE_GPU_TEMPERATURE_C:
                    raise ProductionPilotRunnerError("GPU temperature reached 85 C")
            if available < AS.MIN_GATE_MEM_AVAILABLE_BYTES:
                raise ProductionPilotRunnerError("host MemAvailable fell below 32 GiB")
            if rss + swap >= AS.MAX_GATE_PROCESS_TREE_FOOTPRINT_BYTES:
                raise ProductionPilotRunnerError(
                    "process-tree RSS+swap reached the 16 GiB stop"
                )
            if swap >= AS.MAX_GATE_PROCESS_TREE_SWAP_BYTES:
                raise ProductionPilotRunnerError("process-tree swap reached the 7 GiB stop")
            if free < AS.MIN_GATE_FREE_DISK_BYTES:
                raise ProductionPilotRunnerError("free disk fell below 5 GiB")
            if len(pids) > AS.MAX_GATE_PROCESS_TREE_COUNT:
                raise ProductionPilotRunnerError("process tree exceeded 64 processes")
            if now - self.started >= MAX_WALL_SECONDS:
                raise ProductionPilotRunnerError("pilot attempt reached its 18-hour stop")

    def telemetry(self) -> dict[str, Any]:
        self.check(force_gpu=True)
        payload = {
            "gpu_samples": self.gpu_samples,
            "maximum_gpu_temperature_c": self.peak_gpu_temperature_c,
            "maximum_own_gpu_memory_mib": self.peak_own_gpu_mib,
            "maximum_process_tree_count": self.peak_processes,
            "maximum_process_tree_footprint_bytes": self.peak_rss + self.peak_swap,
            "maximum_process_tree_rss_bytes": self.peak_rss,
            "maximum_process_tree_swap_bytes": self.peak_swap,
            "maximum_total_gpu_memory_mib": self.peak_total_gpu_mib,
            "minimum_disk_free_bytes": self.minimum_disk,
            "minimum_host_mem_available_bytes": self.minimum_available,
            "samples": self.samples,
            "shared_gpu_probe": self.probe.identity,
            "thresholds": {
                "max_gpu_temperature_c": self.modules.AS.MAX_GATE_GPU_TEMPERATURE_C,
                "max_own_gpu_memory_mib": self.modules.AS.MAX_GATE_OWN_GPU_MEMORY_MIB,
                "max_process_tree_count": self.modules.AS.MAX_GATE_PROCESS_TREE_COUNT,
                "max_process_tree_footprint_bytes": self.modules.AS.MAX_GATE_PROCESS_TREE_FOOTPRINT_BYTES,
                "max_process_tree_swap_bytes": self.modules.AS.MAX_GATE_PROCESS_TREE_SWAP_BYTES,
                "max_total_gpu_memory_mib": self.modules.AS.MAX_GATE_TOTAL_GPU_MEMORY_MIB,
                "max_wall_seconds": MAX_WALL_SECONDS,
                "min_disk_free_bytes": self.modules.AS.MIN_GATE_FREE_DISK_BYTES,
                "min_host_mem_available_bytes": self.modules.AS.MIN_GATE_MEM_AVAILABLE_BYTES,
            },
        }
        return {
            **payload,
            "telemetry_sha256": _sha256_bytes(_canonical_json(payload)),
        }


@dataclass
class MonitorBundle:
    safety: PilotSafetySampler
    host: Any
    gpu: Any
    telemetry: dict[str, Any] | None = None

    def abort_check(self) -> None:
        self.host.raise_if_failed()
        self.safety.check()


class _NativeFirstRoundGate:
    """Runner-local lifetime for one allshape external-actor submission stage."""

    def __init__(
        self,
        prepared: Any,
        expected: tuple[tuple[Any, str], ...],
    ) -> None:
        self.prepared = prepared
        self.expected = expected
        next_native_ordinal = 0
        native_ordinals = []
        for _, policy_id in expected:
            if policy_id in _NATIVE_EXTERNAL_POLICY_IDS:
                native_ordinals.append(next_native_ordinal)
                next_native_ordinal += 1
            else:
                native_ordinals.append(None)
        self.native_ordinals = tuple(native_ordinals)
        self.expected_native = next_native_ordinal
        self.native_finished = tuple(
            threading.Event() for _ in range(self.expected_native)
        )
        self.next_submit = 0
        self.submitted = 0
        self.completed = 0
        self.completed_native = 0
        self.aborted = False
        self.all_submitted = threading.Event()
        self.native_done = threading.Event()
        if self.expected_native == 0:
            self.native_done.set()


def _make_native_first_task_tracker(modules: SimpleNamespace) -> Any:
    """Submit canonically; natives run first under a bounded semaphore, then
    scripts/parent.  Each native session is a distinct subprocess, so bounded
    overlap changes wall-clock scheduling only, never per-session ordering."""

    AS, R = modules.AS, modules.R
    actor_function = AS._call_bound_external_session
    prepared_type = AS.PreparedEngineRound
    owner_thread = threading.get_ident()

    class PilotNativeFirstTaskTracker(R.HostTaskTracker):
        def __init__(self) -> None:
            super().__init__(CPU_WORKERS)
            self._native_gate_lock = threading.Lock()
            self._native_semaphore = threading.BoundedSemaphore(
                _NATIVE_ACTOR_CONCURRENCY
            )
            self._native_gates: dict[int, _NativeFirstRoundGate] = {}
            self._actor_rounds = 0
            self._completed_actor_rounds = 0
            self._native_actor_tasks = 0
            self._script_actor_tasks = 0
            self._gated_script_actor_tasks = 0
            self._aborted_actor_submissions = 0
            self._maximum_native_tasks_per_round = 0
            self._active_native_actor_calls = 0
            self._maximum_active_native_actor_calls = 0
            self._native_call_counts_by_policy = {
                policy_id: 0 for policy_id in sorted(_NATIVE_EXTERNAL_POLICY_IDS)
            }
            self._native_failure_counts_by_policy = {
                policy_id: 0 for policy_id in sorted(_NATIVE_EXTERNAL_POLICY_IDS)
            }
            self._native_max_outer_seconds_by_policy = {
                policy_id: 0.0 for policy_id in sorted(_NATIVE_EXTERNAL_POLICY_IDS)
            }

        def _expected_actor_slots(
            self, prepared: Any
        ) -> tuple[tuple[Any, str], ...]:
            if type(prepared) is not prepared_type:
                raise ProductionPilotRunnerError(
                    "native-first fence received a foreign prepared round"
                )
            expected = []
            for lane in prepared.active_lanes:
                policies = getattr(lane, "policies_by_seat", None)
                if type(policies) is not tuple or len(policies) != 2:
                    raise ProductionPilotRunnerError(
                        "native-first fence lane policy ABI changed"
                    )
                for seat, policy_id in enumerate(policies):
                    if policy_id == "lg45-parent":
                        continue
                    if policy_id not in _NATIVE_EXTERNAL_POLICY_IDS:
                        route = AS._script_route_for_policy_id(policy_id)
                        if route is None:
                            raise ProductionPilotRunnerError(
                                "native-first fence found an unknown external policy"
                            )
                    expected.append(((lane, seat), policy_id))
            if not expected or len(expected) > AS.MAX_STAGE_TASKS_PER_WAVE:
                raise ProductionPilotRunnerError(
                    "native-first fence external actor cardinality changed"
                )
            return tuple(expected)

        def _abort_gate(self, prepared: Any) -> None:
            if type(prepared) is not prepared_type:
                return
            with self._native_gate_lock:
                gate = self._native_gates.get(id(prepared))
                if gate is not None and gate.prepared is prepared:
                    if not gate.aborted:
                        gate.aborted = True
                        self._aborted_actor_submissions += 1
                    gate.all_submitted.set()
                    gate.native_done.set()
                    if gate.completed == gate.submitted:
                        self._native_gates.pop(id(prepared), None)

        def _begin_native_actor(self, gate: _NativeFirstRoundGate) -> None:
            with self._native_gate_lock:
                self._active_native_actor_calls += 1
                self._maximum_active_native_actor_calls = max(
                    self._maximum_active_native_actor_calls,
                    self._active_native_actor_calls,
                )
                if self._active_native_actor_calls > _NATIVE_ACTOR_CONCURRENCY:
                    self._active_native_actor_calls -= 1
                    if not gate.aborted:
                        gate.aborted = True
                        self._aborted_actor_submissions += 1
                    gate.all_submitted.set()
                    gate.native_done.set()
                    raise ProductionPilotRunnerError(
                        "native actor concurrency exceeded the bounded semaphore"
                    )

        def _finish_native_actor(
            self,
            policy_id: str,
            *,
            elapsed: float,
            failed: bool,
        ) -> None:
            with self._native_gate_lock:
                if (
                    policy_id not in self._native_call_counts_by_policy
                    or self._active_native_actor_calls < 1
                    or not isinstance(elapsed, float)
                    or elapsed < 0.0
                ):
                    raise ProductionPilotRunnerError(
                        "bounded native actor telemetry accounting changed"
                    )
                self._active_native_actor_calls -= 1
                self._native_call_counts_by_policy[policy_id] += 1
                if failed:
                    self._native_failure_counts_by_policy[policy_id] += 1
                self._native_max_outer_seconds_by_policy[policy_id] = max(
                    self._native_max_outer_seconds_by_policy[policy_id], elapsed
                )

        @staticmethod
        def _native_failure_note(
            prepared: Any,
            key: Any,
            policy_id: str,
            elapsed: float,
        ) -> str:
            lane = key[0] if type(key) is tuple and len(key) == 2 else None
            seat = key[1] if type(key) is tuple and len(key) == 2 else None
            group_index = getattr(
                lane, "assignment_group_index", getattr(lane, "index", None)
            )
            matched_member = getattr(lane, "matched_member", None)
            return (
                "serial native actor failed: "
                f"policy_id={policy_id} assignment_group_index={group_index} "
                f"matched_member={matched_member} seat={seat} "
                f"round_ordinal={getattr(prepared, 'round_ordinal', None)} "
                f"outer_elapsed_s={elapsed:.9f}"
            )

        def _complete_actor(
            self, gate: _NativeFirstRoundGate, *, native: bool
        ) -> None:
            with self._native_gate_lock:
                if gate.completed >= gate.submitted:
                    gate.aborted = True
                    gate.all_submitted.set()
                    gate.native_done.set()
                    raise ProductionPilotRunnerError(
                        "native-first fence completion accounting changed"
                    )
                gate.completed += 1
                if native:
                    gate.completed_native += 1
                    if gate.completed_native > gate.expected_native:
                        gate.aborted = True
                        gate.all_submitted.set()
                        gate.native_done.set()
                        raise ProductionPilotRunnerError(
                            "native-first fence native accounting changed"
                        )
                    if gate.completed_native == gate.expected_native:
                        gate.native_done.set()
                complete = (
                    gate.completed == gate.submitted
                    and (
                        gate.aborted
                        or gate.submitted == len(gate.expected)
                    )
                )
                if complete:
                    self._native_gates.pop(id(gate.prepared), None)
                    self._completed_actor_rounds += 1

        def submit(self, executor, function, /, *args, **kwargs):
            if AS._call_bound_external_session is not actor_function:
                raise ProductionPilotRunnerError(
                    "allshape actor callsite identity changed"
                )
            if function is not actor_function:
                return super().submit(executor, function, *args, **kwargs)
            prepared = args[1] if len(args) > 1 else None
            try:
                if (
                    threading.get_ident() != owner_thread
                    or kwargs
                    or len(args) != 8
                    or type(prepared) is not prepared_type
                ):
                    raise ProductionPilotRunnerError(
                        "native-first actor submission ABI changed"
                    )
                key = args[2]
                bound = args[3]
                policy_id = getattr(bound, "policy_id", None)
                with self._native_gate_lock:
                    gate = self._native_gates.get(id(prepared))
                    if gate is None:
                        expected = self._expected_actor_slots(prepared)
                        gate = _NativeFirstRoundGate(prepared, expected)
                        self._native_gates[id(prepared)] = gate
                        self._actor_rounds += 1
                        native_count = gate.expected_native
                        script_count = len(expected) - native_count
                        self._native_actor_tasks += native_count
                        self._script_actor_tasks += script_count
                        if native_count:
                            self._gated_script_actor_tasks += script_count
                        self._maximum_native_tasks_per_round = max(
                            self._maximum_native_tasks_per_round, native_count
                        )
                    if (
                        gate.prepared is not prepared
                        or gate.aborted
                        or gate.next_submit >= len(gate.expected)
                        or gate.expected[gate.next_submit] != (key, policy_id)
                    ):
                        raise ProductionPilotRunnerError(
                            "native-first actor canonical submission order changed"
                        )
                    native = policy_id in _NATIVE_EXTERNAL_POLICY_IDS
                    submission_index = gate.next_submit
                    native_ordinal = gate.native_ordinals[submission_index]
                    if (native and type(native_ordinal) is not int) or (
                        not native and native_ordinal is not None
                    ):
                        raise ProductionPilotRunnerError(
                            "native-first actor ordinal changed"
                        )
                    gate.next_submit += 1
                    gate.submitted += 1
                    final_submission = gate.next_submit == len(gate.expected)

                def invoke_actor():
                    if not native:
                        gate.native_done.wait()
                        try:
                            return function(*args)
                        finally:
                            self._complete_actor(gate, native=False)
                    gate.all_submitted.wait()
                    self._native_semaphore.acquire()
                    started = time.perf_counter()
                    failed = False
                    active = False
                    try:
                        self._begin_native_actor(gate)
                        active = True
                        try:
                            return function(*args)
                        except BaseException as error:
                            failed = True
                            elapsed = time.perf_counter() - started
                            if hasattr(error, "add_note"):
                                error.add_note(
                                    self._native_failure_note(
                                        prepared, key, policy_id, elapsed
                                    )
                                )
                            raise
                    finally:
                        elapsed = time.perf_counter() - started
                        try:
                            if active:
                                self._finish_native_actor(
                                    policy_id, elapsed=elapsed, failed=failed
                                )
                        finally:
                            self._native_semaphore.release()
                            gate.native_finished[native_ordinal].set()
                            self._complete_actor(gate, native=True)

                try:
                    future = super().submit(executor, invoke_actor)
                except BaseException:
                    with self._native_gate_lock:
                        gate.submitted -= 1
                        if not gate.aborted:
                            gate.aborted = True
                            self._aborted_actor_submissions += 1
                        gate.all_submitted.set()
                        gate.native_done.set()
                        if gate.completed == gate.submitted:
                            self._native_gates.pop(id(prepared), None)
                    raise
                if final_submission:
                    gate.all_submitted.set()
                    if gate.expected_native:
                        gate.native_done.wait()
                return future
            except BaseException:
                self._abort_gate(prepared)
                raise

        def telemetry(self) -> dict[str, Any]:
            base = super().telemetry()
            with self._native_gate_lock:
                native = {
                    "aborted_actor_submissions": self._aborted_actor_submissions,
                    "active_actor_round_gates": len(self._native_gates),
                    "active_native_actor_calls": self._active_native_actor_calls,
                    "actor_rounds": self._actor_rounds,
                    "completed_actor_rounds": self._completed_actor_rounds,
                    "gated_script_actor_tasks": self._gated_script_actor_tasks,
                    "maximum_active_native_actor_calls": (
                        self._maximum_active_native_actor_calls
                    ),
                    "maximum_native_tasks_per_round": (
                        self._maximum_native_tasks_per_round
                    ),
                    "native_actor_tasks": self._native_actor_tasks,
                    "native_call_counts_by_policy": dict(
                        self._native_call_counts_by_policy
                    ),
                    "native_failure_counts_by_policy": dict(
                        self._native_failure_counts_by_policy
                    ),
                    "native_max_outer_seconds_by_policy": dict(
                        self._native_max_outer_seconds_by_policy
                    ),
                    "policy": _NATIVE_FIRST_ACTOR_SUBSTAGE,
                    "script_actor_tasks": self._script_actor_tasks,
                }
            return {**base, "native_first_actor_substage": native}

    return PilotNativeFirstTaskTracker()


@contextmanager
def _monitored_stage(
    modules: SimpleNamespace, layout: Layout
) -> Iterator[MonitorBundle]:
    probe = SharedNVMLProbe()
    host = modules.R.HostResourceMonitor(layout.output, interval_seconds=0.2)
    gpu = LocalNVMLGPUMonitor(probe, interval_seconds=0.1)
    safety = PilotSafetySampler(modules, layout.output, probe)
    bundle = MonitorBundle(safety=safety, host=host, gpu=gpu)
    host_started = False
    gpu_started = False
    active_error: BaseException | None = None
    try:
        host.start()
        host_started = True
        host.raise_if_failed()
        safety.check(force_gpu=True)
        gpu.start()
        gpu_started = True
        gpu.mark_inference()
        yield bundle
        host.raise_if_failed()
        safety_report = safety.telemetry()
        gpu_report = gpu.stop()
        gpu_started = False
        host_report = host.stop()
        host_started = False
        if host_report.get("hard_stop_triggered") is not None:
            raise ProductionPilotRunnerError(
                "host monitor stopped the stage: "
                + str(host_report["hard_stop_triggered"])
            )
        bundle.telemetry = {
            "gpu": gpu_report,
            "host": host_report,
            "safety": safety_report,
        }
    except BaseException as error:
        active_error = error
        raise
    finally:
        cleanup_errors = []
        if gpu_started:
            try:
                gpu.stop()
            except BaseException as error:
                cleanup_errors.append(
                    f"GPU monitor stop {type(error).__name__}: {error}"
                )
        if host_started:
            try:
                host.stop()
            except BaseException as error:
                cleanup_errors.append(
                    f"host monitor stop {type(error).__name__}: {error}"
                )
        try:
            probe.close()
        except BaseException as error:
            cleanup_errors.append(
                f"NVML probe close {type(error).__name__}: {error}"
            )
        if cleanup_errors:
            if active_error is not None and hasattr(active_error, "add_note"):
                active_error.add_note("; ".join(cleanup_errors))
            elif active_error is None:
                raise ProductionPilotRunnerError("; ".join(cleanup_errors))


@dataclass
class ExecutionRuntime:
    context: Any
    external_registry: Any
    script_runtime: Any
    cpu_device: Any
    executor: ThreadPoolExecutor
    task_tracker: Any
    authentication: dict[str, Any]


def _source_bindings(modules: SimpleNamespace) -> dict[str, str]:
    paths = {
        "runner": Path(__file__).resolve(),
        "raw_pilot": Path(modules.RAW.__file__).resolve(),
        "allshape_trace_bridge": Path(modules.AS.__file__).resolve(),
        "rehearsal_runtime": Path(modules.R.__file__).resolve(),
    }
    return {name: _file_sha256(path) for name, path in paths.items()}


@contextmanager
def _authenticated_execution_runtime(
    modules: SimpleNamespace,
    layout: Layout,
    allshape_plan: Mapping[str, Any],
    catalog: Any,
    monitor: MonitorBundle,
) -> Iterator[ExecutionRuntime]:
    AS, R = modules.AS, modules.R
    cpu_devices = modules.jax.devices("cpu")
    if len(cpu_devices) != 1:
        raise ProductionPilotRunnerError("pilot requires exactly one CPU backend")
    cpu_device = cpu_devices[0]
    if not hasattr(catalog, "production_context_inputs"):
        raise ProductionPilotRunnerError(
            "board catalog lacks the frozen production context bridge"
        )
    group_states, group_records = catalog.production_context_inputs()
    executor: ThreadPoolExecutor | None = None
    with tempfile.TemporaryDirectory(
        prefix="lg45-production-pilot-native-", dir=layout.control
    ) as temporary:
        monitor.abort_check()
        external_registry = AS._prepare_authenticated_external_policy_registry(
            REPOSITORY_ROOT, Path(temporary)
        )
        with external_registry._lock:
            for policy_id in ("run3", "a9", "run42"):
                AS._require_authenticated_external_runtime(
                    external_registry, policy_id
                )
        monitor.abort_check()
        monitor.safety.check(force_gpu=True)
        parent_registry = AS.SerializedShapeDispatcherRegistry.load_authenticated(
            REPOSITORY_ROOT, platform="gpu"
        )
        context = AS.AllShapeExecutionContext.for_production_manifest(
            parent_registry,
            allshape_plan,
            repository=REPOSITORY_ROOT,
            group_states=group_states,
            group_records=group_records,
        )
        monitor.abort_check()
        cpu_prewarm = AS._prewarm_allshape_cpu_kernels(
            context, cpu_device=cpu_device, safety=monitor.safety
        )
        dispatcher = R.SerializedScriptKernelDispatcher(cpu_device)
        script_prewarm = AS._prewarm_allshape_script_kernels(
            context, dispatcher, cpu_device=cpu_device
        )
        script_runtime = AS._authenticate_script_runtime(dispatcher)
        parent_prewarm = AS._prewarm_allshape_parent_executables(
            context, cpu_device=cpu_device, safety=monitor.safety
        )
        monitor.abort_check()
        monitor.safety.check(force_gpu=True)
        task_tracker = _make_native_first_task_tracker(modules)
        executor = ThreadPoolExecutor(
            max_workers=CPU_WORKERS,
            thread_name_prefix="lg45-production-pilot",
        )
        authentication = {
            "context": _plain_json(context.authentication),
            "cpu_prewarm": _plain_json(cpu_prewarm),
            "external_policy_authentication_sha256": (
                external_registry.authentication_sha256
            ),
            "host_execution": {
                "cpu_workers": CPU_WORKERS,
                "external_actor_substaging": _NATIVE_FIRST_ACTOR_SUBSTAGE,
                "max_inflight_waves": MAX_INFLIGHT_WAVES,
                "one_shared_executor": True,
                "ordered_durable_wave_append": True,
            },
            "parent_prewarm": _plain_json(parent_prewarm),
            "script_prewarm": _plain_json(script_prewarm),
            "source_bindings": _source_bindings(modules),
        }
        try:
            yield ExecutionRuntime(
                context=context,
                external_registry=external_registry,
                script_runtime=script_runtime,
                cpu_device=cpu_device,
                executor=executor,
                task_tracker=task_tracker,
                authentication=authentication,
            )
        finally:
            executor.shutdown(wait=True, cancel_futures=False)
            telemetry = task_tracker.telemetry()
            if (
                telemetry["active_tasks"] != 0
                or telemetry["outstanding_tasks"] != 0
                or telemetry["native_first_actor_substage"][
                    "active_actor_round_gates"
                ]
                != 0
                or telemetry["native_first_actor_substage"][
                    "active_native_actor_calls"
                ]
                != 0
                or telemetry["native_first_actor_substage"][
                    "maximum_active_native_actor_calls"
                ]
                > _NATIVE_ACTOR_CONCURRENCY
            ):
                raise ProductionPilotRunnerError(
                    "host executor closed with live or outstanding tasks"
                )


def _execute_captured_wave(
    modules: SimpleNamespace,
    runtime: ExecutionRuntime,
    monitor: MonitorBundle,
    *,
    wave_ordinal: int,
    max_turns: int,
) -> tuple[dict[str, Any], tuple[Any, ...]]:
    coordinator = modules.AS.CompleteEpisodeWave(
        runtime.context,
        wave_ordinal=wave_ordinal,
        max_turns=max_turns,
        execution_role="primary",
        capture_transitions=True,
    )
    result = modules.AS.execute_complete_episode_wave(
        coordinator,
        external_registry=runtime.external_registry,
        script_runtime=runtime.script_runtime,
        cpu_device=runtime.cpu_device,
        executor=runtime.executor,
        task_tracker=runtime.task_tracker,
        abort_check=monitor.abort_check,
    )
    trace = coordinator.transition_trace
    if (
        result.get("all_lanes_complete") is not True
        or result.get("execution_role") != "primary"
        or result.get("opened_external_sessions")
        != result.get("closed_external_sessions")
        or result.get("actor_calls") != result.get("frame_calls")
        or result.get("actor_calls")
        != result.get("state", {}).get("logical_actor_turns")
        or len(trace) != result.get("state", {}).get("ledger_records")
    ):
        raise ProductionPilotRunnerError("captured wave completion/accounting changed")
    for record in trace:
        if modules.AS.validate_engine_transition_trace(record) is not record:
            raise ProductionPilotRunnerError("transition trace validator replaced a record")
    return result, trace


def _trace_root(trace: Sequence[Any]) -> str:
    values = [record.transition_sha256 for record in trace]
    if not values or any(
        not isinstance(value, str) or len(value) != 64 for value in values
    ):
        raise ProductionPilotRunnerError("captured transition digest inventory changed")
    return _sha256_bytes(_canonical_json(values))


def _report_path(layout: Layout, name: str) -> Path:
    path = layout.control / name
    if path.is_symlink():
        raise ProductionPilotRunnerError(f"runner report path is unsafe: {path}")
    return path


def _load_stage_report(
    layout: Layout,
    name: str,
    stage: str,
    plan_summary: Mapping[str, Any],
) -> dict[str, Any]:
    report = _validate_report(_load_json(_report_path(layout, name)), stage)
    if report.get("plan") != dict(plan_summary):
        raise ProductionPilotRunnerError(f"{stage} report plan binding changed")
    return report


def _validate_board_dependency(
    report: Mapping[str, Any],
    *,
    plan_summary: Mapping[str, Any],
    catalog: Any | None = None,
    raw_contract: Mapping[str, Any] | None = None,
) -> None:
    if report.get("plan") != dict(plan_summary):
        raise ProductionPilotRunnerError("board dependency plan binding changed")
    if catalog is not None and report.get("board_catalog_manifest_sha256") != catalog.manifest_sha256:
        raise ProductionPilotRunnerError("board dependency catalog binding changed")
    if (
        raw_contract is not None
        and report.get("raw_contract_sha256") != raw_contract.get("contract_sha256")
    ):
        raise ProductionPilotRunnerError("board dependency raw contract changed")


def _board_payload(
    modules: SimpleNamespace,
    runtime_identity: Mapping[str, Any],
    plan_summary: Mapping[str, Any],
    catalog: Any,
    raw_contract: Mapping[str, Any],
    *,
    monitoring: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "board_catalog_manifest_sha256": catalog.manifest_sha256,
        "complete": True,
        "generation_split": "train",
        "group_count": EXPECTED_GROUPS,
        "monitoring": _plain_json(monitoring),
        "plan": dict(plan_summary),
        "raw_contract_sha256": raw_contract["contract_sha256"],
        "runtime": _plain_json(runtime_identity),
        "source_bindings": _source_bindings(modules),
        "unique_board_per_group": True,
    }


def _write_or_load_board_report(
    modules: SimpleNamespace,
    layout: Layout,
    plan_summary: Mapping[str, Any],
    payload: Mapping[str, Any],
    *,
    allow_existing: bool,
) -> dict[str, Any]:
    path = _report_path(layout, BOARDS_REPORT)
    if path.exists():
        if not allow_existing:
            raise ProductionPilotRunnerError("board report already exists")
        return _load_stage_report(layout, BOARDS_REPORT, "boards", plan_summary)
    report = _seal_report("boards", payload)
    _write_or_adopt_report(modules, path, report)
    return report


def _smoke_payload(
    modules: SimpleNamespace,
    runtime: ExecutionRuntime,
    monitor: MonitorBundle,
    allshape_plan: Mapping[str, Any],
) -> dict[str, Any]:
    records = []
    total_lanes = 0
    total_transitions = 0
    for ordinal in SMOKE_WAVE_ORDINALS:
        monitor.abort_check()
        result, trace = _execute_captured_wave(
            modules,
            runtime,
            monitor,
            wave_ordinal=ordinal,
            max_turns=1,
        )
        wave = allshape_plan["waves"][ordinal - 1]
        game_lanes = wave["game_lanes"]
        state = result["state"]
        if (
            state.get("rounds") != 1
            or state.get("ledger_records") != game_lanes
            or len(trace) != game_lanes
        ):
            raise ProductionPilotRunnerError(
                "one-turn smoke did not horizon-stop every genuine lane"
            )
        records.append(
            {
                "game_lanes": game_lanes,
                "grid_dims": list(wave["grid_dims"]),
                "replay_state_sha256": state["replay_state_sha256"],
                "trace_count": len(trace),
                "trace_root_sha256": _trace_root(trace),
                "wave_execution_sha256": result["wave_execution_sha256"],
                "wave_ordinal": ordinal,
                "wave_sha256": wave["wave_sha256"],
            }
        )
        total_lanes += game_lanes
        total_transitions += len(trace)
        del trace
    if (
        len(records) != len(SMOKE_WAVE_ORDINALS)
        or total_lanes != 132
        or total_transitions != 132
        or {tuple(row["grid_dims"]) for row in records}
        != set(modules.AS.ALL_GRID_DIMS)
    ):
        raise ProductionPilotRunnerError("one-turn smoke aggregate coverage changed")
    payload = {
        "all16_dimensions": True,
        "all29_actual_policy_ids": True,
        "game_lanes": total_lanes,
        "group_count": 66,
        "max_turns": 1,
        "records": records,
        "smoke_gate_passed": True,
        "trace_count": total_transitions,
        "traces_appended_to_raw": False,
        "wave_count": len(records),
    }
    return {**payload, "smoke_execution_sha256": _sha256_bytes(_canonical_json(payload))}


def _write_collect_progress(
    modules: SimpleNamespace,
    layout: Layout,
    plan_summary: Mapping[str, Any],
    writer_status: Mapping[str, Any],
    *,
    appended_entries: int,
    result: Mapping[str, Any],
    trace_root_sha256: str,
    waves_completed_this_attempt: int,
    wave_seconds: float | None = None,
) -> None:
    wave_turns = result.get("actor_calls")
    report = _seal_report(
        "collect-progress",
        {
            "appended_entries": appended_entries,
            "last_trace_root_sha256": trace_root_sha256,
            "last_wave_execution_sha256": result["wave_execution_sha256"],
            "last_wave_actor_turns": wave_turns,
            "last_wave_wall_seconds": (
                None if wave_seconds is None else round(wave_seconds, 3)
            ),
            "last_wave_turns_per_second": (
                round(wave_turns / wave_seconds, 3)
                if isinstance(wave_turns, int) and wave_seconds
                else None
            ),
            "plan": dict(plan_summary),
            "raw_status": _plain_json(writer_status),
            "waves_completed_this_attempt": waves_completed_this_attempt,
        },
    )
    modules.CF.write_json_atomic(
        _report_path(layout, COLLECT_PROGRESS), report, replace=True
    )


def _collect_payload(
    modules: SimpleNamespace,
    layout: Layout,
    runtime: ExecutionRuntime,
    monitor: MonitorBundle,
    plan: Mapping[str, Any],
    plan_summary: Mapping[str, Any],
    catalog: Any,
    *,
    resume: bool,
) -> dict[str, Any]:
    waves_completed = 0
    entries_appended = 0
    last_execution_sha256 = None
    last_trace_root_sha256 = None
    with modules.RAW.open_raw_writer(
        layout.raw, plan, catalog, resume=resume
    ) as writer:
        status_before = _plain_json(writer.status())
        while writer.next_wave_ordinal is not None:
            ordinal = writer.next_wave_ordinal
            wave_started = time.perf_counter()
            result, trace = _execute_captured_wave(
                modules,
                runtime,
                monitor,
                wave_ordinal=ordinal,
                max_turns=EPISODE_HORIZON,
            )
            wave_seconds = time.perf_counter() - wave_started
            trace_root_sha256 = _trace_root(trace)
            entries = writer.append_wave(ordinal, trace)
            waves_completed += 1
            entries_appended += len(entries)
            last_execution_sha256 = result["wave_execution_sha256"]
            last_trace_root_sha256 = trace_root_sha256
            status = _plain_json(writer.status())
            _write_collect_progress(
                modules,
                layout,
                plan_summary,
                status,
                appended_entries=len(entries),
                result=result,
                trace_root_sha256=trace_root_sha256,
                waves_completed_this_attempt=waves_completed,
                wave_seconds=wave_seconds,
            )
            del trace
            monitor.abort_check()
        manifest = _plain_json(writer.complete())
        status_after = _plain_json(writer.status())
    if (
        status_after.get("complete") is not True
        or status_after.get("next_sequence") != EXPECTED_GROUPS
        or status_after.get("next_wave_ordinal") is not None
        or manifest.get("complete") is not True
        or manifest.get("production_admissible") is not False
        or manifest.get("shard_count") != EXPECTED_GROUPS
    ):
        raise ProductionPilotRunnerError("completed raw pilot manifest/status changed")
    return {
        "entries_appended_this_attempt": entries_appended,
        "episode_horizon": EPISODE_HORIZON,
        "last_trace_root_sha256": last_trace_root_sha256,
        "last_wave_execution_sha256": last_execution_sha256,
        "plan": dict(plan_summary),
        "raw_manifest": manifest,
        "raw_status_after": status_after,
        "raw_status_before": status_before,
        "resume": resume,
        "waves_completed_this_attempt": waves_completed,
    }


def _cpu_device(modules: SimpleNamespace) -> Any:
    devices = modules.jax.devices("cpu")
    if len(devices) != 1 or getattr(devices[0], "platform", None) != "cpu":
        raise ProductionPilotRunnerError("pilot requires exactly one CPU backend")
    return devices[0]


def _smoke_report_payload(
    smoke: Mapping[str, Any],
    *,
    plan_summary: Mapping[str, Any],
    board_report: Mapping[str, Any],
    authentication: Mapping[str, Any],
    task_telemetry: Mapping[str, Any],
    monitoring: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        **dict(smoke),
        "board_catalog_manifest_sha256": board_report[
            "board_catalog_manifest_sha256"
        ],
        "plan": dict(plan_summary),
        "raw_contract_sha256": board_report["raw_contract_sha256"],
        "runtime_authentication": _plain_json(authentication),
        "task_telemetry": _plain_json(task_telemetry),
        "monitoring": _plain_json(monitoring),
    }


def _validate_smoke_dependency(
    report: Mapping[str, Any],
    *,
    plan_summary: Mapping[str, Any],
    board_report: Mapping[str, Any],
) -> None:
    if (
        report.get("plan") != dict(plan_summary)
        or report.get("smoke_gate_passed") is not True
        or report.get("traces_appended_to_raw") is not False
        or report.get("wave_count") != len(SMOKE_WAVE_ORDINALS)
        or report.get("trace_count") != 132
        or report.get("board_catalog_manifest_sha256")
        != board_report.get("board_catalog_manifest_sha256")
        or report.get("raw_contract_sha256")
        != board_report.get("raw_contract_sha256")
    ):
        raise ProductionPilotRunnerError("smoke dependency binding changed")


def _run_dry_plan(args: argparse.Namespace) -> dict[str, Any]:
    modules, runtime_identity = _preflight_environment()
    layout = _layout(args.output, must_exist=False)
    plan, allshape = _plan_bundle(modules)
    if layout.output.exists():
        raise ProductionPilotRunnerError("dry-plan output unexpectedly exists")
    return _seal_report(
        "dry-plan",
        {
            "no_files_written": True,
            "output_root": str(layout.output),
            "plan": _plan_summary(plan, allshape),
            "runtime": _plain_json(runtime_identity),
            "source_bindings": _source_bindings(modules),
        },
    )


def _run_boards(args: argparse.Namespace) -> dict[str, Any]:
    modules, runtime_identity = _preflight_environment()
    plan, allshape = _plan_bundle(modules)
    summary = _plan_summary(plan, allshape)
    layout = _layout(args.output, must_exist=args.resume)
    if args.resume:
        _validate_existing_layout(layout)
    else:
        _create_fresh_layout(layout)
    with _exclusive_stage_lease(layout):
        report_path = _report_path(layout, BOARDS_REPORT)
        if report_path.exists():
            if not args.resume:
                raise ProductionPilotRunnerError("fresh boards stage collided")
            return _load_stage_report(layout, BOARDS_REPORT, "boards", summary)
        with _monitored_stage(modules, layout) as monitor:
            board_resume = layout.boards.exists()
            if layout.boards.is_symlink() or (
                board_resume and not layout.boards.is_dir()
            ):
                raise ProductionPilotRunnerError("board root is unsafe")
            catalog = modules.RAW.materialize_or_load_boards(
                layout.boards,
                plan,
                resume=board_resume,
                cpu_device=_cpu_device(modules),
            )
            raw_contract = modules.RAW.build_raw_contract(plan, catalog)
            monitor.abort_check()
        if monitor.telemetry is None:
            raise ProductionPilotRunnerError("board monitors did not seal telemetry")
        payload = _board_payload(
            modules,
            runtime_identity,
            summary,
            catalog,
            raw_contract,
            monitoring=monitor.telemetry,
        )
        return _write_or_load_board_report(
            modules,
            layout,
            summary,
            payload,
            allow_existing=False,
        )


def _run_smoke(args: argparse.Namespace) -> dict[str, Any]:
    modules, runtime_identity = _preflight_environment()
    plan, allshape = _plan_bundle(modules)
    summary = _plan_summary(plan, allshape)
    layout = _layout(args.output, must_exist=True)
    _validate_existing_layout(layout)
    with _exclusive_stage_lease(layout):
        board_report = _load_stage_report(
            layout, BOARDS_REPORT, "boards", summary
        )
        path = _report_path(layout, SMOKE_REPORT)
        if path.exists():
            if not args.resume:
                raise ProductionPilotRunnerError("smoke report already exists")
            report = _load_stage_report(
                layout, SMOKE_REPORT, "smoke", summary
            )
            _validate_smoke_dependency(
                report, plan_summary=summary, board_report=board_report
            )
            return report
        with _monitored_stage(modules, layout) as monitor:
            catalog = modules.RAW.materialize_or_load_boards(
                layout.boards,
                plan,
                resume=True,
                cpu_device=_cpu_device(modules),
            )
            raw_contract = modules.RAW.build_raw_contract(plan, catalog)
            _validate_board_dependency(
                board_report,
                plan_summary=summary,
                catalog=catalog,
                raw_contract=raw_contract,
            )
            with _authenticated_execution_runtime(
                modules, layout, allshape, catalog, monitor
            ) as execution:
                smoke = _smoke_payload(modules, execution, monitor, allshape)
                authentication = execution.authentication
                task_tracker = execution.task_tracker
            task_telemetry = task_tracker.telemetry()
            monitor.abort_check()
        if monitor.telemetry is None:
            raise ProductionPilotRunnerError("smoke monitors did not seal telemetry")
        report = _seal_report(
            "smoke",
            _smoke_report_payload(
                smoke,
                plan_summary=summary,
                board_report=board_report,
                authentication=authentication,
                task_telemetry=task_telemetry,
                monitoring=monitor.telemetry,
            ),
        )
        _write_or_adopt_report(modules, path, report)
        return report


def _run_collect(args: argparse.Namespace) -> dict[str, Any]:
    modules, runtime_identity = _preflight_environment()
    del runtime_identity
    plan, allshape = _plan_bundle(modules)
    summary = _plan_summary(plan, allshape)
    layout = _layout(args.output, must_exist=True)
    _validate_existing_layout(layout)
    with _exclusive_stage_lease(layout):
        board_report = _load_stage_report(
            layout, BOARDS_REPORT, "boards", summary
        )
        smoke_report = _load_stage_report(
            layout, SMOKE_REPORT, "smoke", summary
        )
        _validate_smoke_dependency(
            smoke_report, plan_summary=summary, board_report=board_report
        )
        report_path = _report_path(layout, COLLECT_REPORT)
        if report_path.exists():
            if not args.resume:
                raise ProductionPilotRunnerError("collect report already exists")
            return _load_stage_report(
                layout, COLLECT_REPORT, "collect", summary
            )
        if args.resume:
            if layout.raw.is_symlink() or not layout.raw.is_dir():
                raise ProductionPilotRunnerError("resume raw root is absent or unsafe")
        elif layout.raw.exists() or layout.raw.is_symlink():
            raise ProductionPilotRunnerError("fresh raw root already exists")
        with _monitored_stage(modules, layout) as monitor:
            catalog = modules.RAW.materialize_or_load_boards(
                layout.boards,
                plan,
                resume=True,
                cpu_device=_cpu_device(modules),
            )
            raw_contract = modules.RAW.build_raw_contract(plan, catalog)
            _validate_board_dependency(
                board_report,
                plan_summary=summary,
                catalog=catalog,
                raw_contract=raw_contract,
            )
            with _authenticated_execution_runtime(
                modules, layout, allshape, catalog, monitor
            ) as execution:
                collected = _collect_payload(
                    modules,
                    layout,
                    execution,
                    monitor,
                    plan,
                    summary,
                    catalog,
                    resume=args.resume,
                )
                authentication = execution.authentication
                task_tracker = execution.task_tracker
            task_telemetry = task_tracker.telemetry()
            monitor.abort_check()
        if monitor.telemetry is None:
            raise ProductionPilotRunnerError("collect monitors did not seal telemetry")
        report = _seal_report(
            "collect",
            {
                **collected,
                "monitoring": monitor.telemetry,
                "runtime_authentication": authentication,
                "smoke_report_sha256": smoke_report["report_sha256"],
                "task_telemetry": task_telemetry,
            },
        )
        _write_or_adopt_report(modules, report_path, report)
        return report


def _run_combined(args: argparse.Namespace) -> dict[str, Any]:
    """Fresh/resume boards -> smoke-if-needed -> collection with one runtime."""

    modules, runtime_identity = _preflight_environment()
    plan, allshape = _plan_bundle(modules)
    summary = _plan_summary(plan, allshape)
    layout = _layout(args.output, must_exist=args.resume)
    if args.resume:
        _validate_existing_layout(layout)
    else:
        _create_fresh_layout(layout)
    with _exclusive_stage_lease(layout):
        collect_path = _report_path(layout, COLLECT_REPORT)
        if collect_path.exists():
            if not args.resume:
                raise ProductionPilotRunnerError("fresh combined run collided")
            return _load_stage_report(
                layout, COLLECT_REPORT, "collect", summary
            )
        raw_resume = layout.raw.exists()
        if layout.raw.is_symlink() or (raw_resume and not layout.raw.is_dir()):
            raise ProductionPilotRunnerError("combined raw root is unsafe")
        if raw_resume and not args.resume:
            raise ProductionPilotRunnerError("fresh combined raw root already exists")
        with _monitored_stage(modules, layout) as monitor:
            board_resume = layout.boards.exists()
            if layout.boards.is_symlink() or (
                board_resume and not layout.boards.is_dir()
            ):
                raise ProductionPilotRunnerError("combined board root is unsafe")
            catalog = modules.RAW.materialize_or_load_boards(
                layout.boards,
                plan,
                resume=board_resume,
                cpu_device=_cpu_device(modules),
            )
            raw_contract = modules.RAW.build_raw_contract(plan, catalog)
            boards_path = _report_path(layout, BOARDS_REPORT)
            if boards_path.exists():
                board_report = _load_stage_report(
                    layout, BOARDS_REPORT, "boards", summary
                )
                _validate_board_dependency(
                    board_report,
                    plan_summary=summary,
                    catalog=catalog,
                    raw_contract=raw_contract,
                )
            else:
                board_report = _write_or_load_board_report(
                    modules,
                    layout,
                    summary,
                    _board_payload(
                        modules,
                        runtime_identity,
                        summary,
                        catalog,
                        raw_contract,
                        monitoring={
                            "enclosing_combined_monitor_active": True,
                            "safety_checkpoint": monitor.safety.telemetry(),
                        },
                    ),
                    allow_existing=False,
                )
            with _authenticated_execution_runtime(
                modules, layout, allshape, catalog, monitor
            ) as execution:
                smoke_path = _report_path(layout, SMOKE_REPORT)
                if smoke_path.exists():
                    if not args.resume:
                        raise ProductionPilotRunnerError(
                            "fresh combined smoke report collided"
                        )
                    smoke_report = _load_stage_report(
                        layout, SMOKE_REPORT, "smoke", summary
                    )
                    _validate_smoke_dependency(
                        smoke_report,
                        plan_summary=summary,
                        board_report=board_report,
                    )
                else:
                    smoke = _smoke_payload(
                        modules, execution, monitor, allshape
                    )
                    smoke_report = _seal_report(
                        "smoke",
                        _smoke_report_payload(
                            smoke,
                            plan_summary=summary,
                            board_report=board_report,
                            authentication=execution.authentication,
                            task_telemetry=execution.task_tracker.telemetry(),
                            monitoring={
                                "enclosing_combined_monitor_active": True,
                                "safety_checkpoint": monitor.safety.telemetry(),
                            },
                        ),
                    )
                    _write_or_adopt_report(modules, smoke_path, smoke_report)
                collected = _collect_payload(
                    modules,
                    layout,
                    execution,
                    monitor,
                    plan,
                    summary,
                    catalog,
                    resume=raw_resume,
                )
                authentication = execution.authentication
                task_tracker = execution.task_tracker
            task_telemetry = task_tracker.telemetry()
            monitor.abort_check()
        if monitor.telemetry is None:
            raise ProductionPilotRunnerError("combined monitors did not seal telemetry")
        report = _seal_report(
            "collect",
            {
                **collected,
                "combined_boards_smoke_collect": True,
                "monitoring": monitor.telemetry,
                "runtime_authentication": authentication,
                "smoke_report_sha256": smoke_report["report_sha256"],
                "task_telemetry": task_telemetry,
            },
        )
        _write_or_adopt_report(modules, collect_path, report)
        return report


def _run_status(args: argparse.Namespace) -> dict[str, Any]:
    modules, runtime_identity = _preflight_environment()
    plan, allshape = _plan_bundle(modules)
    summary = _plan_summary(plan, allshape)
    layout = _layout(args.output, must_exist=True)
    _validate_existing_layout(layout)
    reports = {}
    specifications = (
        ("boards", BOARDS_REPORT),
        ("smoke", SMOKE_REPORT),
        ("collect-progress", COLLECT_PROGRESS),
        ("collect", COLLECT_REPORT),
    )
    for stage, name in specifications:
        path = _report_path(layout, name)
        if path.exists():
            report = _validate_report(_load_json(path), stage)
            if report.get("plan") != summary:
                raise ProductionPilotRunnerError(
                    f"{stage} status report plan binding changed"
                )
            reports[stage] = {
                "report_sha256": report["report_sha256"],
                "stage": stage,
            }
    if not hasattr(modules.RAW, "read_raw_status"):
        raise ProductionPilotRunnerError(
            "raw pilot lacks the frozen read-only status API"
        )
    raw_status = _plain_json(modules.RAW.read_raw_status(layout.raw, plan))
    return _seal_report(
        "status",
        {
            "no_files_written": True,
            "output_root": str(layout.output),
            "plan": summary,
            "raw_status": raw_status,
            "reports": reports,
            "runtime": _plain_json(runtime_identity),
            "source_bindings": _source_bindings(modules),
        },
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Guarded exact-resume runner for the non-admitted 5M raw pilot"
        )
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="fresh or exactly resumable pilot output root",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser(
        "dry-plan", help="authenticate the exact plan without writing"
    )
    boards = subparsers.add_parser(
        "boards", help="materialize or exactly resume unique train boards"
    )
    boards.add_argument("--resume", action="store_true")
    smoke = subparsers.add_parser(
        "smoke", help="run the fixed all16/all-policy one-turn smoke only"
    )
    smoke.add_argument("--resume", action="store_true")
    collect = subparsers.add_parser(
        "collect", help="capture and append all 294 complete waves"
    )
    collect.add_argument("--resume", action="store_true")
    combined = subparsers.add_parser(
        "run",
        help=(
            "boards, smoke-if-needed, and collect with one authenticated runtime"
        ),
    )
    combined.add_argument("--resume", action="store_true")
    subparsers.add_parser(
        "status", help="read authenticated reports/progress without a workload"
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    handlers = {
        "boards": _run_boards,
        "collect": _run_collect,
        "dry-plan": _run_dry_plan,
        "run": _run_combined,
        "smoke": _run_smoke,
        "status": _run_status,
    }
    try:
        report = handlers[args.command](args)
    except Exception as error:
        failure = {
            "error": f"{type(error).__name__}: {error}",
            "error_notes": list(getattr(error, "__notes__", ())),
            "format": FORMAT,
            "production_admissible": False,
            "production_ready": False,
            "stage": args.command,
            "status": "failed-closed",
            "version": VERSION,
        }
        print(_canonical_json(failure).decode("ascii"), file=sys.stderr)
        return 78
    print(_canonical_json(report).decode("ascii"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
