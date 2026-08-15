"""Fail-closed homogeneous-shape scheduling for production-v1 rollouts.

The frozen production manifest assigns a board pool slot to every atomic,
seat-swapped group.  ``corpus_pipeline.build_board_pool`` stores those boards
in position-major, dimension-minor order, so ``board_slot % 16`` is the exact
ordered competition dimension.  This module never changes that assignment.

LG45 parent inference is bucketed by native shape.  Complete physical batches
use B16 and each phase/shape remainder uses the sealed B1 path; no dummy lane,
duplicate group, cross-phase carry, or cross-shape padding is permitted.
Nothing here opens the corpus production/admission gate.
"""

from __future__ import annotations

import copy
import gc
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
import fcntl
import hashlib
import os
from pathlib import Path
import secrets
import shutil
import stat
import subprocess
import tempfile
import threading
import time
import weakref
from types import MappingProxyType
from typing import Any, Callable, Mapping, Sequence

import jax
import jax.numpy as jnp
import numpy as np

from competition import fixed_boards as FB
from competition import submission_fidelity as SF
from competition.fixed_boards import generate_fixed_board
from training import features as TF
from training import memory as TM
from training import policy as TP
from training import wire as W
from training.lg45 import corpus_format as CF
from training.lg45 import corpus_pipeline as CP
from training.lg45 import corpus_v2_production_sampler as P
from training.lg45 import corpus_v2_runtime as RT
from training.lg45 import corpus_v2_recoverability_admission_v4 as RA4
from training.lg45 import corpus_v2_recoverability_interval_v4 as I4
from training.lg45 import corpus_v2_recoverability_profile_v4 as RP4
from training.lg45 import corpus_v2_recoverability_schema_v4 as S4
from training.lg45 import frozen_policy_adapters as A
from training.lg45 import parent_rollout_benchmark as B
from training.lg45 import parent_rollout_dynamic_benchmark as D
from training.lg45 import production_rollout_orchestrator as O
from training.lg45 import production_rollout_rehearsal as R
from training.lg45 import recoverability_interval_training_v4 as T4


FORMAT = "lg45-production-v1-allshape-runtime-plan"
VERSION = 1
CURSOR_FORMAT = "lg45-production-v1-allshape-wave-cursor"
CURSOR_VERSION = 1
JOURNAL_FORMAT = "lg45-production-v1-allshape-wave-journal"
JOURNAL_VERSION = 1
RUN_CONTRACT_FORMAT = "lg45-production-v1-allshape-run-contract"
RUN_CONTRACT_VERSION = 1
JOURNAL_PLAN_FILE = "plan.json"
JOURNAL_PROGRESS_PREFIX = "wave-"
JOURNAL_PROGRESS_SUFFIX = ".json"
PARENT_BATCH_SIZE = 16
TAIL_BATCH_SIZE = 1
CPU_WORKERS = 24
MAX_INFLIGHT_WAVES = 3
MAX_STAGE_TASKS_PER_WAVE = 16
LANE_REDERIVE_SAMPLE_STRIDE = 16
SCHEDULER_FORMAT = "lg45-production-v1-allshape-ordered-scheduler"
SCHEDULER_VERSION = 1
PHASES = ("mixed", "natural-calibration")
ALL_GRID_DIMS = tuple(CP.COMPETITION_DIMENSIONS)
GATE_FORMAT = "lg45-production-v1-allshape-dimension-gate"
GATE_VERSION = 1
GATE_BOARD_SEARCH_DOMAIN = "lg45-allshape-gate-board-search-v1"
GATE_BOARD_MAXIMUM_ATTEMPTS = 1024
_AUTHENTICATED_PARENT_REGISTRY = object()
_AUTHENTICATED_EXTERNAL_POLICY_REGISTRY = object()
_EXTERNAL_ACTION_AUTHORITY = object()
_SCRIPT_RUNTIME_AUTHORITY = object()
_TRANSITION_TRACE_AUTHORITY = object()
_FROZEN_SCRIPT_POLICY_ROUTES_OBJECT = O.SCRIPT_POLICY_ROUTES
_FROZEN_SCRIPT_POLICY_ROUTE_ITEMS = tuple(sorted(O.SCRIPT_POLICY_ROUTES.items()))
_FROZEN_CORPUS_SCRIPT_NAMES_OBJECT = O.CR.SCRIPT_NAMES
_FROZEN_CORPUS_SCRIPT_NAMES = tuple(O.CR.SCRIPT_NAMES)
_FROZEN_CORPUS_SCRIPT_ROUTES_OBJECT = O.CR.SCRIPT_ROUTES
_FROZEN_CORPUS_SCRIPT_ROUTE_ITEMS = tuple(sorted(O.CR.SCRIPT_ROUTES.items()))
_FROZEN_SCRIPT_PUBLIC_SESSION_TYPE = O.ScriptPublicSession
_FROZEN_SCRIPT_PUBLIC_SESSION_INIT = O.ScriptPublicSession.__init__
_FROZEN_SCRIPT_PUBLIC_SESSION_ACT = O.ScriptPublicSession.act
_FROZEN_EXACT_POLICY_REGISTRY_TYPE = O.ExactPolicyRegistry
_FROZEN_EXACT_POLICY_REGISTRY_INIT = O.ExactPolicyRegistry.__init__
_FROZEN_INITIAL_SCRIPT_STATE = O.CR.initial_script_state
_FROZEN_SCRIPTED_TRANSITION = O.CR.scripted_transition
_FROZEN_SCRIPT_STATE_TYPE = O.CR.ScriptState
_FROZEN_EXACT_REGISTRY_OPEN_SESSION = O.ExactPolicyRegistry.open_session
_FROZEN_SESSION_SEED = O._session_seed
_FROZEN_CALL_PUBLIC_SESSION = R._call_public_session
_FROZEN_SCRIPT_DISPATCHER_TYPE = R.SerializedScriptKernelDispatcher
_FROZEN_SCRIPT_DISPATCHER_METHODS = MappingProxyType(
    {
        name: getattr(R.SerializedScriptKernelDispatcher, name)
        for name in (
            "__init__",
            "_source_is_frozen",
            "_prepare",
            "_accept",
            "_act_locked",
            "_legal_locked",
            "is_public_action_legal",
            "prewarm",
            "act",
            "telemetry",
        )
    }
)
_FROZEN_SCRIPT_TRANSITION_KERNEL = R._script_transition_kernel
_FROZEN_SCRIPT_LEGALITY_KERNEL = R._script_public_action_legal_kernel
_FROZEN_TREE_ARRAY_ABI = R._tree_array_abi
_FROZEN_PREPARE_NATIVE_POLICY = A.prepare_native_policy
_FROZEN_AUTHENTICATE_NATIVE_POLICY = A.authenticate_policy
_FROZEN_NATIVE_POLICY_SPEC = A._spec
_FROZEN_RUN_NATIVE_BUILD = A._run_build
_FROZEN_PREPARED_NATIVE_TYPE = A.PreparedNativePolicy
_FROZEN_PREPARED_NATIVE_OPEN_SESSION = A.PreparedNativePolicy.open_session
_FROZEN_POLICY_SPECS_OBJECT = A.POLICIES
_FROZEN_NATIVE_PUBLIC_SESSION_TYPE = A.NativePublicSession
_FROZEN_NATIVE_PUBLIC_SESSION_INIT = A.NativePublicSession.__init__
_FROZEN_NATIVE_PUBLIC_SESSION_ACT = A.NativePublicSession.act
_FROZEN_NATIVE_PUBLIC_SESSION_CLOSE = A.NativePublicSession.close
_FROZEN_SUBMISSION_HARNESS_TYPE = A.SubmissionHarness
_FROZEN_SUBMISSION_HARNESS_INIT = A.SubmissionHarness.__init__
_FROZEN_SUBMISSION_HARNESS_REQUEST = A.SubmissionHarness.request
_FROZEN_SUBMISSION_HARNESS_CLOSE = A.SubmissionHarness.close
_FROZEN_SUBMISSION_HARNESS_CLOSED_CLEANLY = (
    A.SubmissionHarness.closed_cleanly.fget
)
_FROZEN_HARNESS_CONFIG_TYPE = A.HarnessConfig
_FROZEN_DEFAULT_HARNESS_CONFIG = A.HarnessConfig()
_FROZEN_GRID_DIMS_VALIDATOR = A._grid_dims
_FROZEN_NORMALIZE_PUBLIC_FRAME = A.normalize_public_frame
_FROZEN_ENCODE_PUBLIC_FRAME = A.encode_public_frame
_FROZEN_MEMORY_INIT_FROM_FRAME = TM.init_from_frame
_FROZEN_MEMORY_UPDATE = TM.update
_FROZEN_MEMORY_STATE_TYPE = TM.MemoryState
_FROZEN_PAD_WIRE_FRAME = TF.pad_wire_frame
_FROZEN_PAD_MEMORY_STATE = TF.pad_memory_state
_FROZEN_SCRIPT_INPUTS_ONE = O.CR._script_inputs_one
_FROZEN_CALL_NATIVE_PUBLIC_SESSION = R._call_native_public_session
_FROZEN_CLOSE_PUBLIC_SESSIONS = R._close_public_sessions
_FROZEN_CLOSE_SESSION = O._close_session
_FROZEN_POPEN_TYPE = subprocess.Popen
_FROZEN_POPEN_POLL = subprocess.Popen.poll
_FROZEN_POPEN_WAIT = subprocess.Popen.wait
_FROZEN_POPEN_TERMINATE = subprocess.Popen.terminate
_FROZEN_POPEN_KILL = subprocess.Popen.kill
_FROZEN_TIMEOUT_EXPIRED_TYPE = subprocess.TimeoutExpired
_FROZEN_GENERATE_FIXED_BOARD = generate_fixed_board
_AUTHENTICATED_EXTERNAL_SESSION = object()
REAL_REHEARSAL_MAX_TURNS = 120
DIMENSION_GATE_RUN_FORMAT = "lg45-production-v1-allshape-dimension-gate-run"
DIMENSION_GATE_RUN_VERSION = 1
DIMENSION_GATE_REPORT_FORMAT = (
    "lg45-production-v1-allshape-dimension-gate-report"
)
DIMENSION_GATE_REPORT_VERSION = 1
DIMENSION_GATE_TARGET_ACTOR_TURNS = P.FULL_ACTOR_TURNS
MIN_GATE_MEM_AVAILABLE_BYTES = 32 * (1 << 30)
MAX_GATE_PROCESS_TREE_FOOTPRINT_BYTES = 16 * (1 << 30)
MAX_GATE_PROCESS_TREE_SWAP_BYTES = 7 * (1 << 30)
MIN_GATE_FREE_DISK_BYTES = 5 * (1 << 30)
MAX_GATE_PROCESS_TREE_COUNT = 64
MAX_GATE_OWN_GPU_MEMORY_MIB = 4 * 1024
MAX_GATE_TOTAL_GPU_MEMORY_MIB = 6 * 1024
MAX_GATE_GPU_TEMPERATURE_C = 85
MAX_GATE_WALL_SECONDS = 2 * 60 * 60
REQUIRED_GATE_ENVIRONMENT = MappingProxyType(
    {
        "CUDA_VISIBLE_DEVICES": "0",
        "JAX_PLATFORMS": "cuda,cpu",
        "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
    }
)

DYNAMIC_REPORT_PATH = (
    "artifacts/lg45_parent_rollout_dynamic_gpu_b1_b16_all16_t3_v1_20260814.json"
)
DYNAMIC_REPORT_FILE_SHA256 = (
    "28869df1fc4b08f14143319e51a67ad4fd85cc8d480a190dea66cd656f81a0f3"
)
DYNAMIC_REPORT_SHA256 = (
    "5e2e370940cbd5f0ef7e009b168ec6485760b55a2165b2a13edb31a86500b317"
)
DYNAMIC_CONTRACT_SHA256 = (
    "77b6f9445622010b074f147005a6c0bb6d3c669e249f5d4b594edf0241356d94"
)
DYNAMIC_SOURCE_SHA256 = (
    "ed8bcc4576ad9ee8d2491f416eb869ed4568e19586e4483c6b34e7d3b8eb7548"
)
DYNAMIC_FIXTURE_SHA256 = (
    "1dd39cb429d7f1cff5b3d62dbe49009412b9229b975156bf3574fdf81df1f636"
)
DYNAMIC_CONFIG_SHA256 = (
    "e569fe7e84ad94707647b22d9132672918700ec1fffa00ac6f5a3b31f98f7e6a"
)
B16_REPLIES_PER_SECOND = 4361.583074701035
B1_REPLIES_PER_SECOND = 385.3169022326677
PINNED_PRODUCTION_MANIFESTS = {
    5_000_000: "9f813ed0d42dc52b8ce0794e1f05e2c66d98a14e2fc3df10030d0a81ac4f0cec",
    50_000_000: "c1ea528210faca869fe1cb8d5a4274e7a76515da79b6e55950bf281c2c8e9ad4",
}
INTERVAL_V4_SCHEMA_SHA256 = "3b309df15310c5d37254213f1ce38c6702c2efb9692b80041753f9664132bc5e"
INTERVAL_V4_TRAINING_CONFIG_SHA256 = "1054b906287357b630cc0a888aacdf5f4929bb2bb41b4b03a22f2f5d1b5307c9"
PINNED_INTERVAL_V4_SOURCES = {
    "training/lg45/corpus_v2_recoverability_interval_v4.py": "a1c9d681a44756354de66d6fb87596c831000f82466639554202e31a9db6c92c",
    "training/lg45/corpus_v2_recoverability_schema_v4.py": "88e33f8c5aece940ca3d8b03af4ff79492b9ab0dd263dfa059e9df407138a57f",
    "training/lg45/corpus_v2_recoverability_profile_v4.py": "8ec2908c188ffd592d31ca97520c7f05d763ff6e38c6b8eafdcacad2274a9dde",
    "training/lg45/corpus_v2_recoverability_admission_v4.py": "a801573fea15c89d220ff9c24b834f58a6e60d31be0a6b8948517cb41f0c0b18",
    "training/lg45/recoverability_interval_training_v4.py": "b6ae22928f650fc6833079d13e618e887760f3f4fdcb9606788443152e768e17",
}

PINNED_SOURCES: Mapping[str, str] = {
    "training/features.py": (
        "b3d26873ab2ad104394ad0d7448cc7bb6b91a009dfe1d41e869f16e05bcffa4f"
    ),
    "training/memory.py": (
        "ebf1f844b9ec940d57758adc4f9197acc39a26927440657d35210ba7492a3c41"
    ),
    "training/policy.py": (
        "ab9320d7aee2139c8f14ea73f3f1e4da60c50bc59ea47410b3d973277782268f"
    ),
    "training/wire.py": (
        "f162a03451a0a07d474e9a523df10aef7094ba496f597b6690306f75f3aa94d1"
    ),
    "training/lg45/corpus_rollout.py": (
        "146f64eee711b8a30a7e6e234a3564c51953cba025422f844f14ef4c7bd9aa6b"
    ),
    "training/lg45/corpus_pipeline.py": (
        "821df27cebe90adc40adc8deb3804684fc4671cd445b4af86cb1f320cc3fa57a"
    ),
    "training/lg45/corpus_v2_production_sampler.py": (
        "7b1365026feb619a5293695e8fef067ffff6a9bdbfc18471d95c3d62fe9c1d66"
    ),
    "training/lg45/parent_rollout_dynamic_benchmark.py": (
        "3f519c45e7623349850f83c73aa64c8228d3347bd6f073fe99c4d24fe0a15ede"
    ),
    "training/lg45/production_rollout_orchestrator.py": (
        "278b24a910c54838e126b48eba59b59eb1f838570a1d90ceb0d70a3bf6ae34f9"
    ),
    "training/lg45/frozen_policy_adapters.py": (
        "d2ea256f08f46d2ebbe2fb29c6a050268f6f4e05bb34b9aa9b40c073012cc6cd"
    ),
    "training/lg45/production_rollout_rehearsal.py": (
        "0519eb4d546dabf9dea1e8d1da0e285b6af4af8c7a615775234eb6f503bf0799"
    ),
    "competition/submission_fidelity.py": (
        "4ae9410812e4a0b34d085bd1b4ebc00d946656b1c03983294111ab291c167c03"
    ),
}

_PLAN_SOURCE_MODULES = MappingProxyType(
    {
        "competition/fixed_boards.py": FB,
        "competition/submission_fidelity.py": SF,
        "training/features.py": TF,
        "training/memory.py": TM,
        "training/policy.py": TP,
        "training/wire.py": W,
        "training/lg45/corpus_pipeline.py": CP,
        "training/lg45/corpus_rollout.py": O.CR,
        "training/lg45/corpus_v2_production_sampler.py": P,
        "training/lg45/frozen_policy_adapters.py": A,
        "training/lg45/parent_rollout_dynamic_benchmark.py": D,
        "training/lg45/production_rollout_orchestrator.py": O,
        "training/lg45/production_rollout_rehearsal.py": R,
    }
)


class AllShapeRuntimeError(RuntimeError):
    """A shape assignment, batch, resume cursor, or source identity failed."""


def identity_sha256(value: Any) -> str:
    return CF.sha256_bytes(CF.canonical_json(value))


# Digest entries hold only weakrefs (~0.5 KB each); trace records keep their
# padded states alive until wave end, so size for a full 1200-turn 16-lane
# wave (~4 digests/transition).  The native-slice memo holds real ~8 KB
# sliced states, so it gets a much smaller cap and degrades to recompute.
_GAME_STATE_DIGEST_CACHE_LIMIT = 131072
_TRACE_NATIVE_STATE_MEMO_LIMIT = 2048
_GAME_STATE_DIGEST_CACHE: dict[int, tuple[tuple[Any, ...], str]] = {}
_TRACE_NATIVE_STATE_MEMO: dict[
    tuple[int, tuple[int, int]], tuple[tuple[Any, ...], Any]
] = {}


def _prune_identity_cache(
    cache: dict[Any, tuple[tuple[Any, ...], Any]], limit: int
) -> None:
    for key, (refs, _) in list(cache.items()):
        if any(ref() is None for ref in refs):
            cache.pop(key, None)
    if len(cache) >= limit:
        cache.clear()


def _game_state_sha256(state: Any) -> str:
    """``R.game_state_sha256`` behind a same-object cache.

    A cached digest is reused only when the queried object is a ``GameState``
    whose every leaf IS (by identity) the leaf that was originally hashed;
    JAX/NumPy leaves are immutable, so identical leaves imply identical bytes.
    A dead or substituted leaf forces a full re-hash, so ``id()`` reuse can
    never resurrect a stale digest.
    """

    key = id(state)
    entry = _GAME_STATE_DIGEST_CACHE.get(key)
    if entry is not None and isinstance(state, R.GameState):
        refs, digest = entry
        if len(refs) == len(state) and all(
            ref() is leaf for ref, leaf in zip(refs, state)
        ):
            return digest
    digest = R.game_state_sha256(state)
    try:
        refs = tuple(weakref.ref(leaf) for leaf in state)
    except TypeError:
        return digest
    if len(_GAME_STATE_DIGEST_CACHE) >= _GAME_STATE_DIGEST_CACHE_LIMIT:
        _prune_identity_cache(
            _GAME_STATE_DIGEST_CACHE, _GAME_STATE_DIGEST_CACHE_LIMIT
        )
    _GAME_STATE_DIGEST_CACHE[key] = (refs, digest)
    return digest


def _drain_allshape_futures(futures: Sequence[Future[Any]]) -> None:
    """Wait for every started/queued task without leaking tracker accounting."""

    for future in futures:
        try:
            future.result()
        except BaseException:
            pass


def _submit_allshape_tracked(
    executor: ThreadPoolExecutor,
    task_tracker: R.HostTaskTracker,
    jobs: Any,
) -> list[Future[Any]]:
    """Submit one stage and drain its captured prefix without cancelling it."""

    futures: list[Future[Any]] = []
    try:
        for function, args in jobs:
            futures.append(task_tracker.submit(executor, function, *args))
    except BaseException:
        _drain_allshape_futures(futures)
        raise
    return futures


def _freeze_json(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze_json(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_json(item) for item in value)
    if value is None or type(value) in (bool, int, float, str):
        return value
    raise AllShapeRuntimeError("authenticated JSON payload contains a non-JSON value")


def _thaw_json(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _thaw_json(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_thaw_json(item) for item in value]
    return value


def _query_gate_gpu_temperature_c() -> int:
    try:
        completed = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=5.0,
        )
        rows = [row.strip() for row in completed.stdout.splitlines() if row.strip()]
        if len(rows) != 1:
            raise ValueError("visible GPU temperature row count changed")
        value = int(rows[0])
    except (OSError, subprocess.SubprocessError, ValueError) as error:
        raise AllShapeRuntimeError("GPU temperature probe failed") from error
    if not 0 <= value <= 120:
        raise AllShapeRuntimeError("GPU temperature probe returned an invalid value")
    return value


class DimensionGateSafetySampler:
    """Synchronous internal stop; an independent watchdog remains mandatory."""

    def __init__(self, output_parent: Path):
        if output_parent.is_symlink() or not output_parent.is_dir():
            raise AllShapeRuntimeError("safety sampler output parent is unsafe")
        self.output_parent = output_parent
        self.pid = os.getpid()
        self.started = time.monotonic()
        self._lock = threading.Lock()
        self._samples = 0
        self._gpu_samples = 0
        self._last_gpu_sample = float("-inf")
        self._peak_rss = 0
        self._peak_swap = 0
        self._peak_footprint = 0
        self._peak_processes = 0
        self._minimum_available: int | None = None
        self._minimum_disk = shutil.disk_usage(output_parent).free
        self._peak_own_gpu_mib = 0
        self._peak_total_gpu_mib = 0
        self._peak_gpu_temperature_c = 0

    def check(self, *, force_gpu: bool = False) -> None:
        with self._lock:
            pids = tuple(R._descendant_pids(self.pid))
            rss = sum(R._proc_status_value(pid, "VmRSS") or 0 for pid in pids)
            swap = sum(R._proc_status_value(pid, "VmSwap") or 0 for pid in pids)
            available = R._meminfo_value("MemAvailable")
            if available is None:
                raise AllShapeRuntimeError("cannot sample host MemAvailable")
            free = shutil.disk_usage(self.output_parent).free
            now = time.monotonic()
            self._samples += 1
            self._peak_rss = max(self._peak_rss, rss)
            self._peak_swap = max(self._peak_swap, swap)
            self._peak_footprint = max(self._peak_footprint, rss + swap)
            self._peak_processes = max(self._peak_processes, len(pids))
            self._minimum_available = (
                available
                if self._minimum_available is None
                else min(self._minimum_available, available)
            )
            self._minimum_disk = min(self._minimum_disk, free)
            if force_gpu or now - self._last_gpu_sample >= 0.5:
                processes = B._query_gpu_processes()
                foreign = sorted(pid for pid in processes if pid != self.pid)
                own = processes.get(self.pid, 0)
                total = sum(processes.values())
                temperature = _query_gate_gpu_temperature_c()
                self._gpu_samples += 1
                self._last_gpu_sample = now
                self._peak_own_gpu_mib = max(self._peak_own_gpu_mib, own)
                self._peak_total_gpu_mib = max(self._peak_total_gpu_mib, total)
                self._peak_gpu_temperature_c = max(
                    self._peak_gpu_temperature_c, temperature
                )
                if foreign:
                    raise AllShapeRuntimeError(
                        f"foreign GPU compute processes appeared: {foreign}"
                    )
                if own > MAX_GATE_OWN_GPU_MEMORY_MIB:
                    raise AllShapeRuntimeError("own GPU memory exceeded 4 GiB")
                if total > MAX_GATE_TOTAL_GPU_MEMORY_MIB:
                    raise AllShapeRuntimeError("total GPU memory exceeded 6 GiB")
                if temperature >= MAX_GATE_GPU_TEMPERATURE_C:
                    raise AllShapeRuntimeError("GPU temperature reached 85 C")
            if available < MIN_GATE_MEM_AVAILABLE_BYTES:
                raise AllShapeRuntimeError("host MemAvailable fell below 32 GiB")
            if rss + swap >= MAX_GATE_PROCESS_TREE_FOOTPRINT_BYTES:
                raise AllShapeRuntimeError(
                    "process-tree RSS+swap reached the 16 GiB stop"
                )
            if swap >= MAX_GATE_PROCESS_TREE_SWAP_BYTES:
                raise AllShapeRuntimeError("process-tree swap reached the 7 GiB stop")
            if free < MIN_GATE_FREE_DISK_BYTES:
                raise AllShapeRuntimeError("free disk fell below 5 GiB")
            if len(pids) > MAX_GATE_PROCESS_TREE_COUNT:
                raise AllShapeRuntimeError("process tree exceeded 64 processes")
            if now - self.started >= MAX_GATE_WALL_SECONDS:
                raise AllShapeRuntimeError("dimension gate reached its 2h stop")

    def telemetry(self) -> dict[str, Any]:
        self.check(force_gpu=True)
        payload = {
            "external_watchdog_required": True,
            "gpu_samples": self._gpu_samples,
            "maximum_gpu_temperature_c": self._peak_gpu_temperature_c,
            "maximum_own_gpu_memory_mib": self._peak_own_gpu_mib,
            "maximum_process_tree_count": self._peak_processes,
            "maximum_process_tree_footprint_bytes": self._peak_footprint,
            "maximum_process_tree_rss_bytes": self._peak_rss,
            "maximum_process_tree_swap_bytes": self._peak_swap,
            "maximum_total_gpu_memory_mib": self._peak_total_gpu_mib,
            "minimum_disk_free_bytes": self._minimum_disk,
            "minimum_host_mem_available_bytes": self._minimum_available,
            "samples": self._samples,
            "thresholds": {
                "max_gpu_temperature_c": MAX_GATE_GPU_TEMPERATURE_C,
                "max_own_gpu_memory_mib": MAX_GATE_OWN_GPU_MEMORY_MIB,
                "max_process_tree_count": MAX_GATE_PROCESS_TREE_COUNT,
                "max_process_tree_footprint_bytes": (
                    MAX_GATE_PROCESS_TREE_FOOTPRINT_BYTES
                ),
                "max_process_tree_swap_bytes": MAX_GATE_PROCESS_TREE_SWAP_BYTES,
                "max_total_gpu_memory_mib": MAX_GATE_TOTAL_GPU_MEMORY_MIB,
                "max_wall_seconds": MAX_GATE_WALL_SECONDS,
                "min_disk_free_bytes": MIN_GATE_FREE_DISK_BYTES,
                "min_host_mem_available_bytes": MIN_GATE_MEM_AVAILABLE_BYTES,
            },
        }
        return {**payload, "safety_telemetry_sha256": identity_sha256(payload)}


def _shape_id(grid_dims: tuple[int, int]) -> str:
    return f"{grid_dims[0]}x{grid_dims[1]}"


def _grid_dims(value: Sequence[int]) -> tuple[int, int]:
    try:
        result = tuple(value)
    except TypeError as error:
        raise AllShapeRuntimeError("grid dimensions are not a sequence") from error
    if result not in ALL_GRID_DIMS:
        raise AllShapeRuntimeError("grid dimensions leave the ordered competition set")
    return result  # type: ignore[return-value]


def _source_identity(repository: Path) -> dict[str, Any]:
    loaded = Path(__file__)
    expected_loaded = repository / "training/lg45/production_rollout_allshape.py"
    if (
        loaded.is_symlink()
        or not loaded.is_file()
        or expected_loaded.is_symlink()
        or not expected_loaded.is_file()
        or loaded.resolve() != expected_loaded.resolve()
        or FB.generate_fixed_board is not _FROZEN_GENERATE_FIXED_BOARD
    ):
        raise AllShapeRuntimeError(
            "loaded all-shape/board runtime left the attested repository"
        )
    names = (
        "training/lg45/production_rollout_allshape.py",
        "competition/fixed_boards.py",
        *PINNED_SOURCES,
    )
    files = {}
    for relative in names:
        path = repository / relative
        module = _PLAN_SOURCE_MODULES.get(relative)
        module_file_value = (
            getattr(module, "__file__", None) if module is not None else None
        )
        module_file = (
            Path(module_file_value)
            if type(module_file_value) is str
            else None
        )
        if (
            path.is_symlink()
            or not path.is_file()
            or (
                module is not None
                and (
                    module_file is None
                    or module_file.is_symlink()
                    or module_file.resolve() != path.resolve()
                )
            )
        ):
            raise AllShapeRuntimeError(f"all-shape source is absent/unsafe: {relative}")
        digest = CF.file_sha256(path)
        expected = PINNED_SOURCES.get(relative)
        if expected is not None and digest != expected:
            raise AllShapeRuntimeError(f"pinned all-shape source changed: {relative}")
        files[relative] = digest
    value = {"algorithm": "sha256", "files": files}
    return {**value, "source_sha256": identity_sha256(value)}


def authenticate_dynamic_evidence(repository: str | Path) -> dict[str, Any]:
    """Authenticate the sealed all-16 B1/B16 action/carry parity evidence."""

    root = Path(repository).resolve()
    if ALL_GRID_DIMS != tuple(D.ALL_GRID_DIMS) or len(ALL_GRID_DIMS) != 16:
        raise AllShapeRuntimeError("pipeline/dynamic ordered dimension sets diverged")
    report_path = root / DYNAMIC_REPORT_PATH
    if (
        report_path.is_symlink()
        or not report_path.is_file()
        or CF.file_sha256(report_path) != DYNAMIC_REPORT_FILE_SHA256
    ):
        raise AllShapeRuntimeError("sealed dynamic report file changed")
    report = B._strict_json(report_path)
    try:
        D.validate_report(report)
    except D.DynamicParentBenchmarkError as error:
        raise AllShapeRuntimeError("sealed dynamic report is invalid") from error
    contract = report["contract"]
    aggregate = report["benchmark"]["aggregate"]
    if (
        report.get("report_sha256") != DYNAMIC_REPORT_SHA256
        or contract.get("contract_sha256") != DYNAMIC_CONTRACT_SHA256
        or contract.get("source", {}).get("source_sha256")
        != DYNAMIC_SOURCE_SHA256
        or contract.get("fixture", {}).get("fixture_sha256")
        != DYNAMIC_FIXTURE_SHA256
        or contract.get("config_sha256") != DYNAMIC_CONFIG_SHA256
        or contract.get("source") != D.source_identity(root)
        or contract.get("config", {}).get("grid_dims")
        != [list(item) for item in ALL_GRID_DIMS]
        or contract.get("config", {}).get("reference_batch_size") != 1
        or contract.get("config", {}).get("target_batch_size") != 16
        or aggregate.get("all_action_and_carry_parity") is not True
        or aggregate.get("illegal_actions") != 0
        or aggregate.get("nonfinite_outputs") != 0
        or aggregate.get("reference_actor_replies_per_second")
        != B1_REPLIES_PER_SECOND
        or aggregate.get("target_actor_replies_per_second")
        != B16_REPLIES_PER_SECOND
        or report.get("gpu_memory", {}).get("foreign_gpu_pids") != []
        or report.get("production_ready") is not False
        or report.get("production_generation_performed") is not False
    ):
        raise AllShapeRuntimeError("sealed dynamic action/carry evidence changed")
    return {
        "config_sha256": DYNAMIC_CONFIG_SHA256,
        "contract_sha256": DYNAMIC_CONTRACT_SHA256,
        "file_sha256": DYNAMIC_REPORT_FILE_SHA256,
        "fixture_sha256": DYNAMIC_FIXTURE_SHA256,
        "report_sha256": DYNAMIC_REPORT_SHA256,
        "source_sha256": DYNAMIC_SOURCE_SHA256,
        "b1_replies_per_second": B1_REPLIES_PER_SECOND,
        "b16_replies_per_second": B16_REPLIES_PER_SECOND,
        "all_action_and_carry_parity": True,
        "illegal_actions": 0,
        "nonfinite_outputs": 0,
    }


def authenticate_runtime(repository: str | Path) -> dict[str, Any]:
    """Bind current runtime/policies plus both fixed and all-shape evidence."""

    root = Path(repository).resolve()
    try:
        fixed = R.authenticate_rehearsal_inputs(root)
    except (R.ProductionRehearsalError, O.ProductionRolloutContractError) as error:
        raise AllShapeRuntimeError("frozen rehearsal/policy authentication failed") from error
    return {
        "dynamic_b1_b16": authenticate_dynamic_evidence(root),
        "fixed_runtime_and_policies": fixed,
        "source": _source_identity(root),
        "production_ready": False,
        "go_for_bulk_generation": False,
    }


def authenticate_interval_v4(repository: str | Path) -> dict[str, Any]:
    root = Path(repository).resolve()
    files = {}
    for relative, expected in PINNED_INTERVAL_V4_SOURCES.items():
        path = root / relative
        if path.is_symlink() or not path.is_file():
            raise AllShapeRuntimeError(f"interval-v4 source is absent/unsafe: {relative}")
        actual = CF.file_sha256(path)
        if actual != expected:
            raise AllShapeRuntimeError(f"interval-v4 source changed: {relative}")
        files[relative] = actual
    schema_manifest = S4.schema_manifest()
    schema_sha256 = S4.schema_sha256()
    training_sha256 = T4.IntervalTrainingConfig(coefficient=1.0).config_sha256
    if (
        schema_sha256 != INTERVAL_V4_SCHEMA_SHA256
        or training_sha256 != INTERVAL_V4_TRAINING_CONFIG_SHA256
        or schema_manifest.get("terminal_outcome_policy") != S4.TERMINAL_OUTCOME_POLICY
        or "fails-closed-before-v4-promotion" not in S4.TERMINAL_OUTCOME_POLICY
        or not callable(I4.build_interval_contract)
        or not callable(S4.bind_v3_pair)
        or not callable(S4.build_sidecar)
        or not callable(RP4.profile_sidecar)
        or not callable(RA4.evaluate_admission)
        or not callable(T4.targets_from_validated_sidecar)
        or not callable(T4.augment_bc_objective)
    ):
        raise AllShapeRuntimeError("interval-v4 live semantic/API identity changed")
    payload = {
        "admission_api": "evaluate_admission",
        "interval_contract_api": "build_interval_contract",
        "provider_oracle_verifier_manifests": None,
        "provider_oracle_verifier_status": "required-not-yet-bound",
        "schema_manifest": schema_manifest,
        "schema_sha256": schema_sha256,
        "source_sha256": files,
        "terminal_outcome_policy": S4.TERMINAL_OUTCOME_POLICY,
        "training_coefficient": 1.0,
        "training_config_sha256": training_sha256,
    }
    return {**payload, "binding_sha256": identity_sha256(payload)}


def authenticate_loaded_board_pool(pool: CP.BoardPool) -> dict[str, Any]:
    """Bind public and privileged dimensions/digests to exact slot order."""

    if not isinstance(pool, CP.BoardPool):
        raise AllShapeRuntimeError("loaded board pool has the wrong type")
    public_dims = np.asarray(pool.grid_dims)
    privileged_dims = np.asarray(jax.device_get(pool.states.grid_dims))
    count = len(pool.digests)
    if (
        count <= 0
        or count % len(ALL_GRID_DIMS)
        or public_dims.shape != (count, 2)
        or privileged_dims.shape != (count, 2)
        or np.dtype(public_dims.dtype) != np.dtype(np.uint8)
        or not np.issubdtype(privileged_dims.dtype, np.integer)
    ):
        raise AllShapeRuntimeError("loaded board pool dimension ABI changed")
    recomputed = []
    for slot in range(count):
        expected = ALL_GRID_DIMS[slot % len(ALL_GRID_DIMS)]
        if (
            tuple(int(value) for value in public_dims[slot]) != expected
            or tuple(int(value) for value in privileged_dims[slot]) != expected
        ):
            raise AllShapeRuntimeError("public/privileged/planned board shape mismatch")
        digest = CP._board_digest(CP._state_at(pool.states, slot))
        if digest != pool.digests[slot]:
            raise AllShapeRuntimeError("privileged/public board digest mismatch")
        recomputed.append(digest)
    payload = {
        "board_count": count,
        "board_digest_root": CF.board_digest_root(tuple(recomputed)),
        "dimension_order": [list(item) for item in ALL_GRID_DIMS],
        "public_attestation": dict(pool.public_attestation),
        "privileged_attestation": dict(pool.privileged_attestation),
    }
    return {**payload, "loaded_pool_sha256": identity_sha256(payload)}


def group_grid_dims(
    manifest: Mapping[str, Any], group_index: int
) -> tuple[int, int]:
    """Return the immutable pool-order dimension for one source group."""

    O.validate_production_rollout_manifest(manifest)
    return _group_grid_dims_validated(manifest, group_index)


def _group_grid_dims_validated(
    manifest: Mapping[str, Any], group_index: int
) -> tuple[int, int]:
    """Fast path after the caller authenticated the complete source manifest."""

    if type(group_index) is not int or not 0 <= group_index < len(manifest["groups"]):
        raise AllShapeRuntimeError("source group index is outside the manifest")
    group = manifest["groups"][group_index]
    root = manifest["roots"][group["root_index"]]
    slot = group["board_slot"]
    if (
        root["root_id"] != group["root_id"]
        or type(root["pool_size"]) is not int
        or root["pool_size"] % len(ALL_GRID_DIMS)
        or type(slot) is not int
        or not 0 <= slot < root["pool_size"]
    ):
        raise AllShapeRuntimeError("source group/root pool binding changed")
    return ALL_GRID_DIMS[slot % len(ALL_GRID_DIMS)]


def _parent_sessions(group: Mapping[str, Any]) -> int:
    members = group["members"]
    if len(members) != 2:
        raise AllShapeRuntimeError("matched group no longer has two members")
    result = sum(
        policy_id == "lg45-parent"
        for member in members
        for policy_id in member["policies_by_seat"]
    )
    if result not in (0, 2, 4):
        raise AllShapeRuntimeError("group parent-session cardinality changed")
    return result


_GRID_FIELDS = ("type_grid", "owner_grid", "army_grid")
_SCALAR_FIELDS = ("turn", "my_land", "my_army", "opp_land", "opp_army")


def _require_sha256(value: Any, label: str) -> str:
    if (
        type(value) is not str
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise AllShapeRuntimeError(f"{label} is not a lowercase SHA-256")
    return value


def _validate_native_frame(frame: Any, grid_dims: tuple[int, int]) -> W.WireFrame:
    if not isinstance(frame, W.WireFrame):
        raise AllShapeRuntimeError("parent shape batch received a non-WireFrame")
    if any(
        tuple(getattr(frame, field).shape) != grid_dims
        or np.dtype(getattr(frame, field).dtype) != np.dtype(np.int32)
        for field in _GRID_FIELDS
    ) or any(
        tuple(getattr(frame, field).shape) != ()
        or np.dtype(getattr(frame, field).dtype) != np.dtype(np.int32)
        for field in _SCALAR_FIELDS
    ):
        raise AllShapeRuntimeError(
            f"parent frame ABI is not native int32 {_shape_id(grid_dims)}"
        )
    return frame


@dataclass(frozen=True, order=True)
class ParentSlotIdentity:
    """One genuine LG45 public session; never a physical padding lane."""

    assignment_namespace: str
    assignment_group_index: int
    sticky_identity_sha256: str
    matched_member: int
    seat: int
    policy_slot: int

    def __post_init__(self) -> None:
        if (
            self.assignment_namespace not in (
                "frozen-production-manifest",
                "dimension-bound-rehearsal-gate",
            )
            or type(self.assignment_group_index) is not int
            or self.assignment_group_index < 0
            or self.matched_member not in (0, 1)
            or self.seat not in (0, 1)
            or self.policy_slot not in (0, 1)
            or self.policy_slot != self.seat ^ self.matched_member
        ):
            raise AllShapeRuntimeError("parent slot seat/member identity changed")
        _require_sha256(self.sticky_identity_sha256, "parent sticky identity")

    @property
    def lane_key(self) -> tuple[int, int]:
        return (self.assignment_group_index, self.matched_member)

    @property
    def key(self) -> tuple[int, int, int]:
        return (*self.lane_key, self.seat)

    def payload(self) -> dict[str, Any]:
        return {
            "assignment_group_index": self.assignment_group_index,
            "assignment_namespace": self.assignment_namespace,
            "matched_member": self.matched_member,
            "policy_slot": self.policy_slot,
            "seat": self.seat,
            "sticky_identity_sha256": self.sticky_identity_sha256,
        }

    @property
    def identity_sha256(self) -> str:
        return identity_sha256(self.payload())


def parent_slots_for_wave(
    manifest: Mapping[str, Any], wave: Mapping[str, Any]
) -> tuple[ParentSlotIdentity, ...]:
    """Derive exact seat-swapped parent sessions in canonical manifest order."""

    result: list[ParentSlotIdentity] = []
    dims = _grid_dims(wave["grid_dims"])
    namespace = wave.get("assignment_namespace")
    for index in wave["assignment_group_indices"]:
        assigned_dims = (
            _group_grid_dims_validated(manifest, index)
            if namespace == "frozen-production-manifest"
            else _grid_dims(manifest["groups"][index]["grid_dims"])
        )
        if assigned_dims != dims:
            raise AllShapeRuntimeError("wave contains a cross-shape source group")
        group = manifest["groups"][index]
        for member_record in group["members"]:
            member = member_record["matched_member"]
            for seat, policy_id in enumerate(member_record["policies_by_seat"]):
                if policy_id == "lg45-parent":
                    result.append(
                        ParentSlotIdentity(
                            assignment_group_index=index,
                            assignment_namespace=namespace,
                            sticky_identity_sha256=group["sticky_identity_sha256"],
                            matched_member=member,
                            seat=seat,
                            policy_slot=seat ^ member,
                        )
                    )
    if len(result) != wave["parent_sessions"] or len(set(result)) != len(result):
        raise AllShapeRuntimeError("wave parent slot derivation changed")
    return tuple(result)


def _freeze_inactive_tree(
    next_value: Any,
    prior_value: Any,
    active: jax.Array,
    batch_size: int,
) -> Any:
    if (
        tuple(active.shape) != (batch_size,)
        or np.dtype(active.dtype) != np.dtype(np.bool_)
    ):
        raise AllShapeRuntimeError("parent active mask ABI changed")

    def select(next_leaf: Any, prior_leaf: Any) -> Any:
        if (
            tuple(next_leaf.shape) != tuple(prior_leaf.shape)
            or np.dtype(next_leaf.dtype) != np.dtype(prior_leaf.dtype)
            or not next_leaf.shape
            or next_leaf.shape[0] != batch_size
        ):
            raise AllShapeRuntimeError("parent public carry ABI changed")
        mask = active.reshape((batch_size,) + (1,) * (next_leaf.ndim - 1))
        return jnp.where(mask, next_leaf, prior_leaf)

    try:
        return jax.tree.map(select, next_value, prior_value)
    except (AttributeError, TypeError, ValueError) as error:
        raise AllShapeRuntimeError("parent public carry trees diverged") from error


def _pack_parent_groups(
    manifest: Mapping[str, Any], indices: Sequence[int]
) -> tuple[list[list[int]], list[int]]:
    """Deterministic optimal packing for weights 2/4 into exact B16 waves."""

    weighted = [(index, _parent_sessions(manifest["groups"][index])) for index in indices]
    if any(weight not in (2, 4) for _, weight in weighted):
        raise AllShapeRuntimeError("parent pack contains a non-parent group")
    # First-fit decreasing is optimal for capacity 16 with item sizes 2 and 4.
    ordered = sorted(weighted, key=lambda item: (-item[1], item[0]))
    bins: list[tuple[list[int], int]] = []
    for index, weight in ordered:
        for position, (items, used) in enumerate(bins):
            if used + weight <= PARENT_BATCH_SIZE:
                bins[position] = ([*items, index], used + weight)
                break
        else:
            bins.append(([index], weight))
    full = [sorted(items) for items, used in bins if used == PARENT_BATCH_SIZE]
    tails = [(items, used) for items, used in bins if used != PARENT_BATCH_SIZE]
    total = sum(weight for _, weight in weighted)
    if (
        len(tails) > 1
        or len(full) != total // PARENT_BATCH_SIZE
        or sum(used for _, used in tails) != total % PARENT_BATCH_SIZE
    ):
        raise AllShapeRuntimeError("parent B16/B1 packing is not exact")
    tail = [] if not tails else sorted(tails[0][0])
    return full, tail


def _wave_record(
    manifest: Mapping[str, Any],
    *,
    phase: str,
    grid_dims: tuple[int, int],
    indices: Sequence[int],
    parent_batch_plan: Sequence[int],
    execution_class: str,
    ordinal: int,
    assignment_namespace: str,
) -> dict[str, Any]:
    groups = [manifest["groups"][index] for index in indices]
    parent_sessions = sum(_parent_sessions(group) for group in groups)
    if sum(parent_batch_plan) != parent_sessions:
        raise AllShapeRuntimeError("wave parent batch plan does not cover its sessions")
    if execution_class == "parent-b16" and tuple(parent_batch_plan) != (16,):
        raise AllShapeRuntimeError("full parent wave is not exact B16")
    if execution_class == "parent-b1-tail" and (
        not parent_batch_plan
        or len(parent_batch_plan) >= 16
        or set(parent_batch_plan) != {1}
    ):
        raise AllShapeRuntimeError("tail wave is not an exact sub-B16 B1 remainder")
    if execution_class == "external-only" and parent_batch_plan:
        raise AllShapeRuntimeError("external-only wave contains parent batches")
    game_lanes = 2 * len(groups)
    actor_sessions = 2 * game_lanes
    external_sessions = actor_sessions - parent_sessions
    if max(game_lanes, external_sessions) > MAX_STAGE_TASKS_PER_WAVE:
        raise AllShapeRuntimeError("wave exceeds the rehearsed host-stage task bound")
    payload = {
        "actor_sessions": actor_sessions,
        "assignment_group_indices": list(indices),
        "assignment_group_ordinals": [
            group["global_group_ordinal"] for group in groups
        ],
        "assignment_namespace": assignment_namespace,
        "assignment_sticky_identity_sha256": [
            group["sticky_identity_sha256"] for group in groups
        ],
        "execution_class": execution_class,
        "external_sessions": external_sessions,
        "game_lanes": game_lanes,
        "grid_dims": list(grid_dims),
        "homogeneous_native_shape": True,
        "parent_batch_plan": list(parent_batch_plan),
        "parent_sessions": parent_sessions,
        "phase": phase,
        "wave_id": (
            f"{phase}:{_shape_id(grid_dims)}:{execution_class}:{ordinal:05d}"
        ),
        "wave_ordinal": ordinal,
    }
    return {**payload, "wave_sha256": identity_sha256(payload)}


def _schedule_waves(
    manifest: Mapping[str, Any],
    selected_indices: Sequence[int],
    *,
    assignment_namespace: str = "frozen-production-manifest",
) -> list[dict[str, Any]]:
    if assignment_namespace not in (
        "frozen-production-manifest",
        "dimension-bound-rehearsal-gate",
    ):
        raise AllShapeRuntimeError("unknown all-shape assignment namespace")
    selected = set(selected_indices)
    buckets: dict[tuple[str, tuple[int, int]], list[int]] = {
        (phase, dims): [] for phase in PHASES for dims in ALL_GRID_DIMS
    }
    for index in selected_indices:
        group = manifest["groups"][index]
        dims = (
            _group_grid_dims_validated(manifest, index)
            if assignment_namespace == "frozen-production-manifest"
            else _grid_dims(group["grid_dims"])
        )
        buckets[(group["phase"], dims)].append(index)
    waves: list[dict[str, Any]] = []

    def append(
        phase: str,
        dims: tuple[int, int],
        indices: Sequence[int],
        batches: Sequence[int],
        kind: str,
    ) -> None:
        waves.append(
            _wave_record(
                manifest,
                phase=phase,
                grid_dims=dims,
                indices=indices,
                parent_batch_plan=batches,
                execution_class=kind,
                ordinal=len(waves) + 1,
                assignment_namespace=assignment_namespace,
            )
        )

    for phase in PHASES:
        for dims in ALL_GRID_DIMS:
            indices = sorted(buckets[(phase, dims)])
            external = [
                index
                for index in indices
                if _parent_sessions(manifest["groups"][index]) == 0
            ]
            external_set = set(external)
            parent = [index for index in indices if index not in external_set]
            for start in range(0, len(external), 4):
                append(phase, dims, external[start : start + 4], (), "external-only")
            full, tail = _pack_parent_groups(manifest, parent) if parent else ([], [])
            for indices_one in full:
                append(phase, dims, indices_one, (16,), "parent-b16")
            if tail:
                tail_sessions = sum(
                    _parent_sessions(manifest["groups"][index]) for index in tail
                )
                append(
                    phase,
                    dims,
                    tail,
                    (1,) * tail_sessions,
                    "parent-b1-tail",
                )
    flattened = [
        index for wave in waves for index in wave["assignment_group_indices"]
    ]
    if len(flattened) != len(selected) or set(flattened) != selected:
        raise AllShapeRuntimeError("physical waves duplicate or omit source groups")
    return waves


def _representative_quotas() -> dict[tuple[str, str], int]:
    quotas: dict[tuple[str, str], int] = {
        (phase, f"{left}-vs-{right}"): 1
        for phase, left, right, _ in P.NATURAL_MATCHUPS
    }
    quotas[("mixed", "lg45-parent-vs-lg45-parent")] = 3
    quotas[("mixed", "lg45-parent-vs-a9")] = 2
    quotas[("natural-calibration", "lg45-parent-vs-a9")] = 5
    quotas[("natural-calibration", "lg45-parent-vs-run3")] = 4
    return quotas


def _dimension_gate_manifest(
    repository: Path, production_manifest: Mapping[str, Any]
) -> dict[str, Any]:
    """Build gate-only identities; none is a frozen bulk source-group identity."""

    if production_manifest["target_actor_turns"] != P.FULL_ACTOR_TURNS:
        raise AllShapeRuntimeError("dimension gate must bind the frozen 50M manifest")
    quotas = _representative_quotas()
    groups = []
    for dims in ALL_GRID_DIMS:
        for phase, left, right, _ in P.NATURAL_MATCHUPS:
            matchup_id = f"{left}-vs-{right}"
            for replica in range(quotas[(phase, matchup_id)]):
                ordinal = len(groups) + 1
                base = {
                    "bulk_source_group_index": None,
                    "gate_group_ordinal": ordinal,
                    "global_group_ordinal": ordinal,
                    "grid_dims": list(dims),
                    "left_policy_id": left,
                    "matched_group_size": 2,
                    "matchup_id": matchup_id,
                    "members": [
                        {
                            "focal_seat": 0,
                            "matched_member": 0,
                            "policies_by_seat": [left, right],
                        },
                        {
                            "focal_seat": 1,
                            "matched_member": 1,
                            "policies_by_seat": [right, left],
                        },
                    ],
                    "phase": phase,
                    "replica": replica,
                    "right_policy_id": right,
                    "stratum": "natural_train",
                }
                preidentity = identity_sha256(base)
                board_search = {
                    "dimension": list(dims),
                    "generator_contract": "stage10_seed_dimension_fold_in_pool16_v1",
                    "identity_sha256": preidentity,
                    "maximum_attempts": GATE_BOARD_MAXIMUM_ATTEMPTS,
                    "require_fresh_turn_zero": True,
                    "require_train_split": True,
                    "require_unique_canonical_board_across_gate": True,
                    "seed_formula": "sha256(domain\0+identity+attempt_u32be)[:4]",
                    "seed_search_domain": GATE_BOARD_SEARCH_DOMAIN,
                }
                payload = {
                    **base,
                    "board_namespace": (
                        f"allshape-gate:{_shape_id(dims)}:{phase}:"
                        f"{matchup_id}:{replica:02d}"
                    ),
                    "board_search": board_search,
                    "gate_only": True,
                    "reset_boundary_before": True,
                }
                groups.append(
                    {**payload, "sticky_identity_sha256": identity_sha256(payload)}
                )
    descriptor = {
        "board_generation_source_sha256": CF.file_sha256(
            repository / "competition/fixed_boards.py"
        ),
        "bulk_output_performed": False,
        "format": GATE_FORMAT,
        "gate_only": True,
        "go_for_bulk_generation": False,
        "group_count": len(groups),
        "groups": groups,
        "production_ready": False,
        "source_production_manifest_sha256": production_manifest["manifest_sha256"],
        "source_sampler_manifest_sha256": production_manifest[
            "sampler_manifest_sha256"
        ],
        "version": GATE_VERSION,
    }
    manifest = {**descriptor, "manifest_sha256": identity_sha256(descriptor)}
    if (
        len(groups) != 352
        or len({group["sticky_identity_sha256"] for group in groups}) != len(groups)
        or any(group["bulk_source_group_index"] is not None for group in groups)
    ):
        raise AllShapeRuntimeError("dimension gate identity cardinality changed")
    return manifest


def _validate_dimension_gate_manifest(manifest: Mapping[str, Any]) -> None:
    if not isinstance(manifest, Mapping):
        raise AllShapeRuntimeError("dimension gate manifest must be a mapping")
    payload = copy.deepcopy(dict(manifest))
    claimed = payload.pop("manifest_sha256", None)
    groups = manifest.get("groups")
    if (
        claimed != identity_sha256(payload)
        or manifest.get("format") != GATE_FORMAT
        or manifest.get("version") != GATE_VERSION
        or manifest.get("gate_only") is not True
        or manifest.get("production_ready") is not False
        or manifest.get("go_for_bulk_generation") is not False
        or manifest.get("bulk_output_performed") is not False
        or manifest.get("source_production_manifest_sha256")
        != PINNED_PRODUCTION_MANIFESTS[P.FULL_ACTOR_TURNS]
        or type(groups) is not list
        or len(groups) != 352
        or manifest.get("group_count") != len(groups)
    ):
        raise AllShapeRuntimeError("dimension gate manifest identity changed")
    identities = []
    for ordinal, group in enumerate(groups, 1):
        item = copy.deepcopy(dict(group))
        identity = item.pop("sticky_identity_sha256", None)
        if (
            identity != identity_sha256(item)
            or group.get("gate_group_ordinal") != ordinal
            or group.get("global_group_ordinal") != ordinal
            or group.get("gate_only") is not True
            or group.get("bulk_source_group_index") is not None
            or _grid_dims(group.get("grid_dims", ()))
            != _grid_dims(group.get("board_search", {}).get("dimension", ()))
        ):
            raise AllShapeRuntimeError("dimension gate group identity changed")
        identities.append(identity)
    if len(set(identities)) != len(identities):
        raise AllShapeRuntimeError("dimension gate reused a group identity")


def _dimension_gate_board_seed(identity_sha256: str, attempt: int) -> int:
    _require_sha256(identity_sha256, "dimension gate board identity")
    if type(attempt) is not int or not 0 <= attempt < GATE_BOARD_MAXIMUM_ATTEMPTS:
        raise AllShapeRuntimeError("dimension gate board attempt is outside its bound")
    digest = hashlib.sha256(
        GATE_BOARD_SEARCH_DOMAIN.encode("ascii")
        + b"\0"
        + bytes.fromhex(identity_sha256)
        + attempt.to_bytes(4, "big")
    ).digest()
    return int.from_bytes(digest[:4], "big")


def materialize_dimension_gate_boards(
    manifest: Mapping[str, Any], *, cpu_device: Any
) -> R.MaterializedBoards:
    """Materialize exact unique gate boards; callers must run before sessions."""

    _validate_dimension_gate_manifest(manifest)
    if getattr(cpu_device, "platform", None) != "cpu":
        raise AllShapeRuntimeError("dimension gate boards require the CPU device")
    states = {}
    descriptors = {}
    seen = set()
    for group in manifest["groups"]:
        sticky = group["sticky_identity_sha256"]
        dims = _grid_dims(group["grid_dims"])
        selected = None
        with jax.default_device(cpu_device):
            for attempt in range(GATE_BOARD_MAXIMUM_ATTEMPTS):
                seed = _dimension_gate_board_seed(
                    group["board_search"]["identity_sha256"], attempt
                )
                state = _FROZEN_GENERATE_FIXED_BOARD(seed, dims)
                jax.block_until_ready(state.armies)
                digest = CP._board_digest(state)
                if digest in seen or CF.split_for_board(digest) != "train":
                    continue
                selected = (attempt, seed, state, digest)
                break
        if selected is None:
            raise AllShapeRuntimeError("dimension gate board search exhausted")
        attempt, seed, state, digest = selected
        if (
            tuple(int(value) for value in np.asarray(state.grid_dims)) != dims
            or int(state.time) != 0
            or int(state.winner) != -1
        ):
            raise AllShapeRuntimeError("dimension gate board state changed")
        seen.add(digest)
        states[sticky] = state
        descriptors[sticky] = {
            "board_canonical_sha256": digest,
            "board_seed": seed,
            "board_seed_attempt": attempt,
            "board_state_sha256": R.game_state_sha256(state),
            "dimension": list(dims),
            "gate_board_namespace": group["board_namespace"],
            "split": "train",
            "sticky_identity_sha256": sticky,
        }
    if len(states) != len(manifest["groups"]) or len(seen) != len(states):
        raise AllShapeRuntimeError("dimension gate board cardinality changed")
    return R.MaterializedBoards(descriptors=descriptors, states=states)


def _topology(
    manifest: Mapping[str, Any],
    selected_indices: Sequence[int],
    waves: Sequence[Mapping[str, Any]],
    *,
    assignment_namespace: str = "frozen-production-manifest",
) -> dict[str, Any]:
    def assigned_dims(index: int) -> tuple[int, int]:
        return (
            _group_grid_dims_validated(manifest, index)
            if assignment_namespace == "frozen-production-manifest"
            else _grid_dims(manifest["groups"][index]["grid_dims"])
        )

    dimension_counts = {
        _shape_id(dims): sum(
            assigned_dims(index) == dims for index in selected_indices
        )
        for dims in ALL_GRID_DIMS
    }
    phase_dimension_counts = {
        phase: {
            _shape_id(dims): sum(
                manifest["groups"][index]["phase"] == phase
                and assigned_dims(index) == dims
                for index in selected_indices
            )
            for dims in ALL_GRID_DIMS
        }
        for phase in PHASES
    }
    parent_sessions = sum(
        _parent_sessions(manifest["groups"][index]) for index in selected_indices
    )
    b16_batches = sum(
        wave["parent_batch_plan"].count(16) for wave in waves
    )
    b1_tail_sessions = sum(
        wave["parent_batch_plan"].count(1) for wave in waves
    )
    b16_sessions = PARENT_BATCH_SIZE * b16_batches
    if b16_sessions + b1_tail_sessions != parent_sessions:
        raise AllShapeRuntimeError("topology parent session accounting diverged")
    actual_seconds = (
        b16_sessions / B16_REPLIES_PER_SECOND
        + b1_tail_sessions / B1_REPLIES_PER_SECOND
    )
    ideal_seconds = (
        0.0 if parent_sessions == 0 else parent_sessions / B16_REPLIES_PER_SECOND
    )
    actor_sessions = 4 * len(selected_indices)
    return {
        "actor_sessions": actor_sessions,
        "b16_batches_per_parent_turn": b16_batches,
        "b16_parent_sessions": b16_sessions,
        "b1_tail_fraction_of_all_actor_sessions": (
            0.0 if actor_sessions == 0 else b1_tail_sessions / actor_sessions
        ),
        "b1_tail_fraction_of_parent_sessions": (
            0.0 if parent_sessions == 0 else b1_tail_sessions / parent_sessions
        ),
        "b1_tail_sessions_per_parent_turn": b1_tail_sessions,
        "dimension_group_counts": dimension_counts,
        "game_lanes": 2 * len(selected_indices),
        "parent_path_projected_effective_replies_per_second": (
            0.0 if actual_seconds == 0 else parent_sessions / actual_seconds
        ),
        "parent_path_projected_slowdown_vs_all_b16": (
            1.0 if ideal_seconds == 0 else actual_seconds / ideal_seconds
        ),
        "parent_sessions": parent_sessions,
        "phase_dimension_group_counts": phase_dimension_counts,
        "selected_groups": len(selected_indices),
        "waves": len(waves),
    }


def _production_dimension_coverage(manifest: Mapping[str, Any]) -> dict[str, Any]:
    row_keys = tuple(
        (phase, f"{left}-vs-{right}")
        for phase, left, right, _ in P.NATURAL_MATCHUPS
    )
    counts = {
        (phase, matchup, dims): 0
        for phase, matchup in row_keys
        for dims in ALL_GRID_DIMS
    }
    for index, group in enumerate(manifest["groups"]):
        key = (group["phase"], group["matchup_id"])
        if key in row_keys and group["stratum"] == "natural_train":
            counts[(*key, _group_grid_dims_validated(manifest, index))] += 1
    cells = [
        {
            "count": counts[(phase, matchup, dims)],
            "grid_dims": list(dims),
            "matchup_id": matchup,
            "phase": phase,
        }
        for phase, matchup in row_keys
        for dims in ALL_GRID_DIMS
    ]
    value = {
        "cells": cells,
        "zero_cells": [cell for cell in cells if cell["count"] == 0],
    }
    return {**value, "coverage_sha256": identity_sha256(value)}


def _build_plan_payload(
    repository: Path,
    manifest: Mapping[str, Any],
    *,
    representative: bool,
) -> dict[str, Any]:
    O.validate_production_rollout_manifest(manifest)
    target = manifest["target_actor_turns"]
    if target not in O.SUPPORTED_TARGETS:
        raise AllShapeRuntimeError("all-shape plan target is not frozen")
    if manifest["manifest_sha256"] != PINNED_PRODUCTION_MANIFESTS[target]:
        raise AllShapeRuntimeError("frozen production manifest identity changed")
    if representative and target != P.FULL_ACTOR_TURNS:
        raise AllShapeRuntimeError("representative topology is bound to the 50M source")
    gate_manifest = (
        _dimension_gate_manifest(repository, manifest) if representative else None
    )
    assignment_manifest = manifest if gate_manifest is None else gate_manifest
    assignment_namespace = (
        "frozen-production-manifest"
        if gate_manifest is None
        else "dimension-bound-rehearsal-gate"
    )
    selected_indices = tuple(range(len(assignment_manifest["groups"])))
    waves = _schedule_waves(
        assignment_manifest,
        selected_indices,
        assignment_namespace=assignment_namespace,
    )
    topology = _topology(
        assignment_manifest,
        selected_indices,
        waves,
        assignment_namespace=assignment_namespace,
    )
    return {
        "authentication": authenticate_runtime(repository),
        "approved_interval_v4_binding": authenticate_interval_v4(repository),
        "approved_interval_v4_binding_status": "semantics-sealed-provider-manifests-required",
        "allshape_extension_mutates_recoverability_or_admission": False,
        "assignment_group_count": len(selected_indices),
        "assignment_group_indices": list(selected_indices),
        "assignment_manifest_sha256": assignment_manifest["manifest_sha256"],
        "assignment_namespace": assignment_namespace,
        "bulk_output_performed": False,
        "dimension_gate_manifest": gate_manifest,
        "execution_contract": {
            "b1_tail_only_for_exact_phase_shape_remainders": True,
            "b16_physical_batch_size": 16,
            "board_dimension_formula": (
                "competition_dimensions[board_slot%16]"
            ),
            "cross_phase_parent_carry": False,
            "cross_shape_padding_or_reinterpretation": False,
            "cpu_workers": CPU_WORKERS,
            "dimension_order": [list(item) for item in ALL_GRID_DIMS],
            "dummy_or_duplicate_parent_slots": False,
            "done_genuine_b16_slots_use_final_native_frame_only": True,
            "done_parent_actions_reach_engine_ledger_or_admission": False,
            "done_parent_public_carry_is_frozen": True,
            "homogeneous_shape_waves": True,
            "max_inflight_waves": MAX_INFLIGHT_WAVES,
            "max_stage_tasks_per_wave": MAX_STAGE_TASKS_PER_WAVE,
            "one_shared_host_executor": True,
            "ordered_append_only_wave_journal": True,
            "per_lane_terminal_or_horizon_completion": True,
            "replay_binds_active_mask_slot_carry_state_and_ledger": True,
            "serialized_dispatch_across_all_shape_executables": True,
            "shape_executable_keys": [
                {"batch_size": batch, "grid_dims": list(dims)}
                for dims in ALL_GRID_DIMS
                for batch in (1, 16)
            ],
        },
        "format": FORMAT,
        "go_for_bulk_generation": False,
        "production_ready": False,
        "production_dimension_coverage": _production_dimension_coverage(manifest),
        "representative": representative,
        "source_group_count": len(manifest["groups"]),
        "source_production_manifest_sha256": manifest["manifest_sha256"],
        "target_actor_turns": target,
        "topology": topology,
        "version": VERSION,
        "waves": waves,
    }


def build_allshape_plan(
    repository: str | Path,
    target_actor_turns: int,
    *,
    representative: bool = False,
) -> dict[str, Any]:
    manifest = O.build_production_rollout_manifest(target_actor_turns)
    payload = _build_plan_payload(
        Path(repository).resolve(), manifest, representative=representative
    )
    plan = {**payload, "plan_sha256": identity_sha256(payload)}
    validate_allshape_plan(plan, repository=repository, source_manifest=manifest)
    return plan


def validate_allshape_plan(
    plan: Mapping[str, Any],
    *,
    repository: str | Path,
    source_manifest: Mapping[str, Any] | None = None,
) -> None:
    if not isinstance(plan, Mapping):
        raise AllShapeRuntimeError("all-shape plan must be a mapping")
    payload = copy.deepcopy(dict(plan))
    claimed = payload.pop("plan_sha256", None)
    if type(claimed) is not str or claimed != identity_sha256(payload):
        raise AllShapeRuntimeError("all-shape plan hash mismatch")
    if (
        plan.get("format") != FORMAT
        or plan.get("version") != VERSION
        or plan.get("production_ready") is not False
        or plan.get("go_for_bulk_generation") is not False
        or plan.get("bulk_output_performed") is not False
        or plan.get("allshape_extension_mutates_recoverability_or_admission") is not False
        or not isinstance(plan.get("approved_interval_v4_binding"), Mapping)
        or plan.get("approved_interval_v4_binding_status")
        != "semantics-sealed-provider-manifests-required"
        or type(plan.get("representative")) is not bool
    ):
        raise AllShapeRuntimeError("all-shape readiness/scope gate changed")
    manifest = (
        O.build_production_rollout_manifest(plan["target_actor_turns"])
        if source_manifest is None
        else copy.deepcopy(dict(source_manifest))
    )
    expected = _build_plan_payload(
        Path(repository).resolve(),
        manifest,
        representative=plan["representative"],
    )
    if payload != expected:
        raise AllShapeRuntimeError("all-shape plan content changed")


class AllShapeCursor:
    """Authenticated wave cursor for ordered append-only progress journals."""

    def __init__(
        self,
        plan: Mapping[str, Any],
        *,
        repository: str | Path,
        snapshot: Mapping[str, Any] | None = None,
    ):
        validate_allshape_plan(plan, repository=repository)
        self.plan = copy.deepcopy(dict(plan))
        self.cursor = 0
        self.digest = hashlib.sha256(
            b"lg45-production-v1-allshape-wave-cursor\0"
            + bytes.fromhex(self.plan["plan_sha256"])
        ).hexdigest()
        if snapshot is not None:
            self._restore(snapshot)

    def current(self) -> Mapping[str, Any] | None:
        if self.cursor == len(self.plan["waves"]):
            return None
        return copy.deepcopy(self.plan["waves"][self.cursor])

    def commit(self, wave_sha256: str) -> None:
        current = self.current()
        if current is None:
            raise AllShapeRuntimeError("all-shape wave cursor is complete")
        if wave_sha256 != current["wave_sha256"]:
            raise AllShapeRuntimeError("all-shape wave journal skipped assignment")
        self.digest = hashlib.sha256(
            bytes.fromhex(self.digest) + bytes.fromhex(wave_sha256)
        ).hexdigest()
        self.cursor += 1

    def snapshot(self) -> dict[str, Any]:
        current = self.current()
        payload = {
            "cursor": self.cursor,
            "cursor_digest": self.digest,
            "format": CURSOR_FORMAT,
            "next_wave_sha256": None if current is None else current["wave_sha256"],
            "plan_sha256": self.plan["plan_sha256"],
            "version": CURSOR_VERSION,
        }
        return {**payload, "snapshot_sha256": identity_sha256(payload)}

    def _restore(self, snapshot: Mapping[str, Any]) -> None:
        if not isinstance(snapshot, Mapping):
            raise AllShapeRuntimeError("all-shape resume snapshot must be a mapping")
        payload = copy.deepcopy(dict(snapshot))
        claimed = payload.pop("snapshot_sha256", None)
        cursor = snapshot.get("cursor")
        if (
            type(claimed) is not str
            or claimed != identity_sha256(payload)
            or snapshot.get("format") != CURSOR_FORMAT
            or snapshot.get("version") != CURSOR_VERSION
            or snapshot.get("plan_sha256") != self.plan["plan_sha256"]
            or type(cursor) is not int
            or not 0 <= cursor <= len(self.plan["waves"])
        ):
            raise AllShapeRuntimeError("all-shape resume snapshot identity changed")
        expected = AllShapeCursor.__new__(AllShapeCursor)
        expected.plan = self.plan
        expected.cursor = 0
        expected.digest = hashlib.sha256(
            b"lg45-production-v1-allshape-wave-cursor\0"
            + bytes.fromhex(self.plan["plan_sha256"])
        ).hexdigest()
        for wave in self.plan["waves"][:cursor]:
            expected.commit(wave["wave_sha256"])
        if (
            snapshot.get("cursor_digest") != expected.digest
            or snapshot.get("next_wave_sha256")
            != expected.snapshot()["next_wave_sha256"]
        ):
            raise AllShapeRuntimeError("all-shape resume assignment changed")
        self.cursor = expected.cursor
        self.digest = expected.digest


def _journal_progress_ordinal(name: str) -> int | None:
    if (
        not name.startswith(JOURNAL_PROGRESS_PREFIX)
        or not name.endswith(JOURNAL_PROGRESS_SUFFIX)
    ):
        return None
    value = name[len(JOURNAL_PROGRESS_PREFIX) : -len(JOURNAL_PROGRESS_SUFFIX)]
    if len(value) != 6 or not value.isascii() or not value.isdigit():
        return None
    ordinal = int(value)
    return ordinal if ordinal > 0 else None


def _write_journal_json_atomic(path: Path, value: Any) -> str:
    """Link a fully synced sibling-stage file into the strict journal root."""

    destination = Path(path)
    root = destination.parent
    if (
        destination.exists()
        or destination.is_symlink()
        or root.is_symlink()
        or not root.is_dir()
        or root.parent.is_symlink()
        or not root.parent.is_dir()
    ):
        raise AllShapeRuntimeError("journal destination is occupied or unsafe")
    payload = CF.canonical_json(value) + b"\n"
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=".lg45-allshape-journal-stage-",
        suffix=".tmp",
        dir=root.parent,
    )
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary_name, destination, follow_symlinks=False)
        CF._fsync_directory(root)
        os.unlink(temporary_name)
        CF._fsync_directory(root.parent)
    except BaseException:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise
    return CF.sha256_bytes(payload)


def _validate_run_contract_envelope(
    contract: Mapping[str, Any], plan: Mapping[str, Any]
) -> None:
    if not isinstance(contract, Mapping):
        raise AllShapeRuntimeError("all-shape run contract is not a mapping")
    value = _thaw_json(contract)
    payload = copy.deepcopy(value)
    claimed = payload.pop("run_contract_sha256", None)
    expected_fields = {
        "assignment_manifest_sha256",
        "context_sha256",
        "external_policy_authentication_sha256",
        "format",
        "go_for_bulk_generation",
        "host_execution",
        "max_turns",
        "parent_execution",
        "plan_sha256",
        "production_ready",
        "script_kernel",
        "source_production_manifest_sha256",
        "version",
        "wave_execution_bindings",
    }
    host = value.get("host_execution")
    parent = value.get("parent_execution")
    script = value.get("script_kernel")
    if (
        set(payload) != expected_fields
        or claimed != identity_sha256(payload)
        or value.get("format") != RUN_CONTRACT_FORMAT
        or value.get("version") != RUN_CONTRACT_VERSION
        or value.get("plan_sha256") != plan.get("plan_sha256")
        or value.get("assignment_manifest_sha256")
        != plan.get("assignment_manifest_sha256")
        or value.get("source_production_manifest_sha256")
        != plan.get("source_production_manifest_sha256")
        or value.get("max_turns") != REAL_REHEARSAL_MAX_TURNS
        or value.get("production_ready") is not False
        or value.get("go_for_bulk_generation") is not False
        or not isinstance(host, Mapping)
        or dict(host) != {
            "calibration_last_submission_fence": True,
            "cpu_workers": CPU_WORKERS,
            "max_inflight_waves": MAX_INFLIGHT_WAVES,
            "max_stage_tasks_per_wave": MAX_STAGE_TASKS_PER_WAVE,
            "one_shared_executor": True,
            "ordered_fsynced_journal": True,
            "primary_then_fresh_replay_per_wave": True,
        }
        or not isinstance(parent, Mapping)
        or dict(parent) != {
            "b1_b16_native_shape_only": True,
            "compiled_executables": 32,
            "dynamic_evidence_report_sha256": DYNAMIC_REPORT_SHA256,
            "one_global_serialized_dispatcher": True,
        }
        or not isinstance(script, Mapping)
        or set(script) != {
            "compiled_kernel_count",
            "dynamic_grid_dims",
            "fixed_padded_grid_dims",
            "prewarm_actions",
            "prewarm_calls",
            "signature_rejections",
            "single_threaded_before_executor",
            "source_file_sha256",
        }
        or script.get("compiled_kernel_count") != 2
        or script.get("dynamic_grid_dims") is not True
        or script.get("fixed_padded_grid_dims") != [21, 21]
        or script.get("prewarm_calls") != 2
        or script.get("signature_rejections") != 0
        or script.get("single_threaded_before_executor") is not True
        or script.get("source_file_sha256")
        != R.EXPECTED_SOURCE_FILES["training/lg45/corpus_rollout.py"]
        or type(script.get("prewarm_actions")) is not list
        or len(script["prewarm_actions"]) != 2
        or any(
            type(action) is not list
            or len(action) != 5
            or any(type(item) is not int for item in action)
            or not R._canonical_action_payload(tuple(action), R.GRID_DIMS)
            for action in script["prewarm_actions"]
        )
    ):
        raise AllShapeRuntimeError("all-shape run contract identity/ABI changed")
    _require_sha256(value.get("context_sha256"), "run context")
    _require_sha256(
        value.get("external_policy_authentication_sha256"),
        "external policy authentication",
    )
    bindings = value.get("wave_execution_bindings")
    waves = plan.get("waves")
    if (
        type(bindings) is not list
        or type(waves) is not list
        or len(bindings) != len(waves)
    ):
        raise AllShapeRuntimeError("run-contract wave bindings changed")
    for ordinal, (binding, wave) in enumerate(
        zip(bindings, waves, strict=True), 1
    ):
        if not isinstance(binding, Mapping):
            raise AllShapeRuntimeError("run-contract wave binding is absent")
        body = copy.deepcopy(dict(binding))
        claimed_binding = body.pop("wave_execution_binding_sha256", None)
        if (
            set(binding)
            != {
                "fresh_initial_state_sha256",
                "ordinal",
                "wave_board_binding_sha256",
                "wave_execution_binding_sha256",
                "wave_sha256",
            }
            or claimed_binding != identity_sha256(body)
            or type(binding.get("ordinal")) is not int
            or binding["ordinal"] != ordinal
            or binding.get("wave_sha256") != wave.get("wave_sha256")
        ):
            raise AllShapeRuntimeError("run-contract wave binding changed")
        _require_sha256(
            binding.get("wave_board_binding_sha256"),
            "run-contract wave board binding",
        )
        _require_sha256(
            binding.get("fresh_initial_state_sha256"),
            "run-contract fresh wave state",
        )


def _execution_parity_projection(result: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(result, Mapping):
        raise AllShapeRuntimeError("wave execution result is not a mapping")
    payload = copy.deepcopy(dict(result))
    claimed = payload.pop("wave_execution_sha256", None)
    required = {
        "actor_calls", "all_lanes_complete", "closed_external_sessions",
        "closure_reports", "execution_instance_nonce", "execution_role",
        "frame_calls", "fresh_initial_state_sha256", "opened_external_sessions",
        "state",
    }
    if set(payload) != required or claimed != identity_sha256(payload):
        raise AllShapeRuntimeError("wave execution result identity changed")
    state = payload["state"]
    if isinstance(state, Mapping):
        state_payload = copy.deepcopy(dict(state))
        replay_state_sha256 = state_payload.pop("replay_state_sha256", None)
    else:
        state_payload = None
        replay_state_sha256 = None
    if (
        not isinstance(state, Mapping)
        or replay_state_sha256 != identity_sha256(state_payload)
        or payload["execution_role"] not in ("primary", "replay")
        or type(state.get("max_turns")) is not int
        or not 1 <= state["max_turns"] <= P.EPISODE_HORIZON
        or state.get("poisoned") is not False
        or state.get("poison_reason") is not None
        or state.get("all_lanes_complete") is not True
        or type(state.get("admission_records_emitted")) is not int
        or state["admission_records_emitted"] != 0
        or payload["all_lanes_complete"] is not True
        or payload["actor_calls"] != payload["frame_calls"]
        or payload["actor_calls"] != state.get("logical_actor_turns")
        or payload["opened_external_sessions"]
        != payload["closed_external_sessions"]
    ):
        raise AllShapeRuntimeError("wave execution did not close cleanly")
    _require_sha256(payload["execution_instance_nonce"], "execution instance nonce")
    _require_sha256(payload["fresh_initial_state_sha256"], "fresh initial state")
    closure_projection = []
    closed_slots = set()
    for item in payload["closure_reports"]:
        if not isinstance(item, Mapping):
            raise AllShapeRuntimeError("closure report is not a mapping")
        closure_payload = copy.deepcopy(dict(item))
        closure_sha256 = closure_payload.pop("closure_sha256", None)
        if closure_sha256 != identity_sha256(closure_payload):
            raise AllShapeRuntimeError("closure report identity changed")
        report = closure_payload.get("report")
        closed = closure_payload.get("closed")
        if (
            not isinstance(report, Mapping)
            or report.get("all_native_processes_closed_cleanly") is not True
            or type(closed) is not list
        ):
            raise AllShapeRuntimeError("closure report is not clean")
        normalized = []
        for slot in closed:
            if not isinstance(slot, Mapping) or set(slot) != {
                "lane_identity_sha256", "policy_id", "seat",
                "session_binding_sha256",
            }:
                raise AllShapeRuntimeError("closed external slot ABI changed")
            key = (slot["lane_identity_sha256"], slot["seat"])
            _require_sha256(key[0], "closed lane identity")
            _require_sha256(
                slot["session_binding_sha256"], "closed session binding"
            )
            if (
                key in closed_slots
                or slot["seat"] not in (0, 1)
                or type(slot["policy_id"]) is not str
                or not slot["policy_id"]
            ):
                raise AllShapeRuntimeError("external session closed twice/invalid")
            closed_slots.add(key)
            normalized.append(dict(slot))
        closure_projection.append(normalized)
    if len(closed_slots) != payload["closed_external_sessions"]:
        raise AllShapeRuntimeError("closure report/session count changed")
    projection = {
        "actor_calls": payload["actor_calls"],
        "closure_slots": closure_projection,
        "context_sha256": state.get("context_sha256"),
        "frame_calls": payload["frame_calls"],
        "fresh_initial_state_sha256": payload["fresh_initial_state_sha256"],
        "max_turns": state["max_turns"],
        "opened_external_sessions": payload["opened_external_sessions"],
        "replay_state_sha256": replay_state_sha256,
        "wave_sha256": state.get("wave_sha256"),
    }
    _require_sha256(projection["replay_state_sha256"], "replay state")
    _require_sha256(projection["wave_sha256"], "executed wave")
    _require_sha256(projection["context_sha256"], "executed context")
    return {**projection, "projection_sha256": identity_sha256(projection)}


def _require_fresh_execution_pair(
    primary: Mapping[str, Any],
    replay: Mapping[str, Any],
    *,
    wave_sha256: str,
) -> None:
    if (
        primary.get("execution_role") != "primary"
        or replay.get("execution_role") != "replay"
        or primary.get("execution_instance_nonce")
        == replay.get("execution_instance_nonce")
        or primary.get("fresh_initial_state_sha256")
        != replay.get("fresh_initial_state_sha256")
        or primary.get("state", {}).get("wave_sha256") != wave_sha256
        or replay.get("state", {}).get("wave_sha256") != wave_sha256
    ):
        raise AllShapeRuntimeError("journal lacks distinct fresh primary/replay runs")
    _require_sha256(
        primary.get("execution_instance_nonce"), "primary execution nonce"
    )
    _require_sha256(
        replay.get("execution_instance_nonce"), "replay execution nonce"
    )


_FINAL_WAVE_STATE_FIELDS = {
    "active_lane_identity_sha256",
    "admission_records_emitted",
    "all_lanes_complete",
    "context_sha256",
    "lanes",
    "ledger_digest",
    "ledger_records",
    "logical_actor_turns",
    "max_turns",
    "parent",
    "poison_reason",
    "poisoned",
    "replay_state_sha256",
    "rounds",
    "wave_board_binding_sha256",
    "wave_sha256",
}


def _expected_fresh_wave_state_sha256(
    wave: Mapping[str, Any],
    assignment: Mapping[str, Any],
    run_contract: Mapping[str, Any],
    *,
    wave_board_binding_sha256: str,
) -> str:
    """Rebuild the exact pre-turn public state without opening a session."""

    lanes = lane_identities_for_wave(assignment, wave)
    parent_slots = parent_slots_for_wave(assignment, wave)
    dims = _grid_dims(wave["grid_dims"])
    batch_states = []
    offset = 0
    for batch_ordinal, batch_size in enumerate(wave["parent_batch_plan"], 1):
        slots = parent_slots[offset : offset + batch_size]
        payload = {
            "batch_size": batch_size,
            "grid_dims": list(dims),
            "initialized": False,
            "physical_turns": 0,
            "slots": [
                {
                    "active": True,
                    "last_logical_action": None,
                    "logical_turns": 0,
                    "public_carry_sha256": None,
                    "slot": slot.payload(),
                    "slot_identity_sha256": slot.identity_sha256,
                    "terminal_state_sha256": None,
                }
                for slot in slots
            ],
            "wave_id": f"{wave['wave_id']}:parent-{batch_ordinal:02d}",
        }
        batch_states.append(
            {**payload, "batch_state_sha256": identity_sha256(payload)}
        )
        offset += batch_size
    if offset != len(parent_slots):
        raise AllShapeRuntimeError("fresh parent batch plan changed")
    parent_payload = {
        "active_slot_identity_sha256": [
            slot.identity_sha256 for slot in parent_slots
        ],
        "batch_states": batch_states,
        "grid_dims": list(dims),
        "mask_action_digest": hashlib.sha256(
            b"lg45-allshape-parent-mask-action\0"
            + bytes.fromhex(wave["wave_sha256"])
        ).hexdigest(),
        "plan_sha256": run_contract["plan_sha256"],
        "rounds": 0,
        "slot_identity_sha256": [
            slot.identity_sha256 for slot in parent_slots
        ],
        "wave_sha256": wave["wave_sha256"],
    }
    parent = {
        **parent_payload,
        "parent_wave_state_sha256": identity_sha256(parent_payload),
    }
    payload = {
        "active_lane_identity_sha256": [
            lane.identity_sha256 for lane in lanes
        ],
        "admission_records_emitted": 0,
        "all_lanes_complete": False,
        "context_sha256": run_contract["context_sha256"],
        "lanes": [
            {
                "active": True,
                "done": None,
                "lane": lane.payload(),
                "lane_identity_sha256": lane.identity_sha256,
                "turns": 0,
            }
            for lane in lanes
        ],
        "ledger_digest": hashlib.sha256(
            b"lg45-allshape-active-before-ledger\0"
            + bytes.fromhex(wave["wave_sha256"])
        ).hexdigest(),
        "ledger_records": 0,
        "logical_actor_turns": 0,
        "max_turns": run_contract["max_turns"],
        "poison_reason": None,
        "poisoned": False,
        "wave_board_binding_sha256": wave_board_binding_sha256,
        "parent": parent,
        "rounds": 0,
        "wave_sha256": wave["wave_sha256"],
    }
    return identity_sha256(payload)


def _validate_wave_execution_coherence(
    result: Mapping[str, Any],
    *,
    wave: Mapping[str, Any],
    assignment: Mapping[str, Any],
    run_contract: Mapping[str, Any],
) -> dict[str, Any]:
    """Reject a self-consistent but non-executable completed-wave record."""

    projection = _execution_parity_projection(result)
    lanes = lane_identities_for_wave(assignment, wave)
    parent_slots = parent_slots_for_wave(assignment, wave)
    dims = _grid_dims(wave["grid_dims"])
    state = result["state"]
    if (
        not isinstance(state, Mapping)
        or set(state) != _FINAL_WAVE_STATE_FIELDS
        or state.get("active_lane_identity_sha256") != []
        or state.get("admission_records_emitted") != 0
        or state.get("all_lanes_complete") is not True
        or state.get("context_sha256") != run_contract["context_sha256"]
        or state.get("max_turns") != run_contract["max_turns"]
        or state.get("poison_reason") is not None
        or state.get("poisoned") is not False
        or state.get("wave_sha256") != wave["wave_sha256"]
        or type(state.get("lanes")) is not list
        or len(state["lanes"]) != len(lanes)
        or len(lanes) != wave["game_lanes"]
    ):
        raise AllShapeRuntimeError("completed wave state schema/coherence changed")
    _require_sha256(state.get("ledger_digest"), "completed ledger")
    board_binding_sha256 = _require_sha256(
        state.get("wave_board_binding_sha256"), "completed wave board binding"
    )
    contract_binding = run_contract["wave_execution_bindings"][
        wave["wave_ordinal"] - 1
    ]
    if (
        contract_binding.get("ordinal") != wave["wave_ordinal"]
        or contract_binding.get("wave_sha256") != wave["wave_sha256"]
        or contract_binding.get("wave_board_binding_sha256")
        != board_binding_sha256
    ):
        raise AllShapeRuntimeError(
            "completed wave changed its run-contract board binding"
        )
    turns_by_key: dict[tuple[int, int], int] = {}
    done_by_key: dict[tuple[int, int], Mapping[str, Any]] = {}
    for lane, record in zip(lanes, state["lanes"], strict=True):
        if (
            not isinstance(record, Mapping)
            or set(record)
            != {"active", "done", "lane", "lane_identity_sha256", "turns"}
            or record.get("active") is not False
            or record.get("lane") != lane.payload()
            or record.get("lane_identity_sha256") != lane.identity_sha256
            or type(record.get("turns")) is not int
            or not 1 <= record["turns"] <= run_contract["max_turns"]
        ):
            raise AllShapeRuntimeError("completed lane schema/order changed")
        done = record.get("done")
        if (
            not isinstance(done, Mapping)
            or set(done) != {"reason", "state_sha256", "turn", "winner"}
            or type(done.get("turn")) is not int
            or done["turn"] != record["turns"]
            or type(done.get("winner")) is not int
            or done["winner"] not in (-1, 0, 1)
        ):
            raise AllShapeRuntimeError("completed lane terminal schema changed")
        _require_sha256(done.get("state_sha256"), "completed lane state")
        reason = done.get("reason")
        if (
            reason not in (
                "authoritative-decisive",
                "authoritative-draw",
                "horizon",
            )
            or (
                reason == "authoritative-decisive"
                and done["winner"] not in (0, 1)
            )
            or (reason == "authoritative-draw" and done["winner"] != -1)
            or (
                reason == "horizon"
                and (
                    done["winner"] != -1
                    or done["turn"] != run_contract["max_turns"]
                )
            )
        ):
            raise AllShapeRuntimeError("completed lane stop reason changed")
        turns_by_key[lane.key] = record["turns"]
        done_by_key[lane.key] = done
    ledger_records = sum(turns_by_key.values())
    rounds = max(turns_by_key.values())
    if (
        type(state.get("rounds")) is not int
        or state["rounds"] != rounds
        or type(state.get("ledger_records")) is not int
        or state["ledger_records"] != ledger_records
        or type(state.get("logical_actor_turns")) is not int
        or state["logical_actor_turns"] != 2 * ledger_records
        or type(result.get("actor_calls")) is not int
        or result["actor_calls"] != 2 * ledger_records
        or type(result.get("frame_calls")) is not int
        or result["frame_calls"] != 2 * ledger_records
    ):
        raise AllShapeRuntimeError("completed wave turn/ledger accounting changed")

    parent = state.get("parent")
    parent_fields = {
        "active_slot_identity_sha256",
        "batch_states",
        "grid_dims",
        "mask_action_digest",
        "parent_wave_state_sha256",
        "plan_sha256",
        "rounds",
        "slot_identity_sha256",
        "wave_sha256",
    }
    if not isinstance(parent, Mapping):
        raise AllShapeRuntimeError("completed parent state is absent")
    parent_payload = copy.deepcopy(dict(parent))
    parent_claimed = parent_payload.pop("parent_wave_state_sha256", None)
    if (
        set(parent) != parent_fields
        or parent_claimed != identity_sha256(parent_payload)
        or parent.get("active_slot_identity_sha256") != []
        or type(parent.get("batch_states")) is not list
        or parent.get("grid_dims") != list(dims)
        or parent.get("plan_sha256") != run_contract["plan_sha256"]
        or type(parent.get("rounds")) is not int
        or parent["rounds"] != rounds
        or parent.get("slot_identity_sha256")
        != [slot.identity_sha256 for slot in parent_slots]
        or parent.get("wave_sha256") != wave["wave_sha256"]
        or len(parent["batch_states"]) != len(wave["parent_batch_plan"])
    ):
        raise AllShapeRuntimeError("completed parent wave schema/coherence changed")
    _require_sha256(parent.get("mask_action_digest"), "parent mask/action ledger")
    offset = 0
    for batch_ordinal, (batch_size, batch) in enumerate(
        zip(
            wave["parent_batch_plan"], parent["batch_states"], strict=True
        ),
        1,
    ):
        expected_slots = parent_slots[offset : offset + batch_size]
        if not isinstance(batch, Mapping):
            raise AllShapeRuntimeError("completed parent batch is absent")
        batch_payload = copy.deepcopy(dict(batch))
        batch_claimed = batch_payload.pop("batch_state_sha256", None)
        if (
            set(batch)
            != {
                "batch_size",
                "batch_state_sha256",
                "grid_dims",
                "initialized",
                "physical_turns",
                "slots",
                "wave_id",
            }
            or batch_claimed != identity_sha256(batch_payload)
            or type(batch.get("batch_size")) is not int
            or batch["batch_size"] != batch_size
            or batch.get("grid_dims") != list(dims)
            or batch.get("initialized") is not True
            or type(batch.get("physical_turns")) is not int
            or type(batch.get("slots")) is not list
            or len(batch["slots"]) != batch_size
            or batch.get("wave_id")
            != f"{wave['wave_id']}:parent-{batch_ordinal:02d}"
        ):
            raise AllShapeRuntimeError("completed parent batch schema changed")
        logical_turns = []
        for slot, slot_record in zip(expected_slots, batch["slots"], strict=True):
            expected_turns = turns_by_key[slot.lane_key]
            expected_done = done_by_key[slot.lane_key]
            if (
                not isinstance(slot_record, Mapping)
                or set(slot_record)
                != {
                    "active",
                    "last_logical_action",
                    "logical_turns",
                    "public_carry_sha256",
                    "slot",
                    "slot_identity_sha256",
                    "terminal_state_sha256",
                }
                or slot_record.get("active") is not False
                or slot_record.get("slot") != slot.payload()
                or slot_record.get("slot_identity_sha256")
                != slot.identity_sha256
                or type(slot_record.get("logical_turns")) is not int
                or slot_record["logical_turns"] != expected_turns
                or slot_record.get("terminal_state_sha256")
                != expected_done["state_sha256"]
                or type(slot_record.get("last_logical_action")) is not list
                or len(slot_record["last_logical_action"]) != 5
                or any(
                    type(value) is not int
                    for value in slot_record["last_logical_action"]
                )
                or not R._canonical_action_payload(
                    tuple(slot_record["last_logical_action"]), dims
                )
            ):
                raise AllShapeRuntimeError("completed parent slot state changed")
            _require_sha256(
                slot_record.get("public_carry_sha256"), "parent public carry"
            )
            logical_turns.append(expected_turns)
        if batch["physical_turns"] != max(logical_turns):
            raise AllShapeRuntimeError("parent physical/logical turn binding changed")
        offset += batch_size
    if offset != len(parent_slots):
        raise AllShapeRuntimeError("completed parent batches changed slot coverage")

    expected_closed = []
    for lane in lanes:
        for seat, policy_id in enumerate(lane.policies_by_seat):
            if policy_id == "lg45-parent":
                continue
            seed = _FROZEN_SESSION_SEED(
                lane.sticky_identity_sha256, lane.matched_member, seat
            )
            binding_payload = _external_session_binding_payload(
                run_contract["context_sha256"],
                wave["wave_sha256"],
                lane,
                seat,
                policy_id,
                seed,
            )
            expected_closed.append(
                {
                    "lane_identity_sha256": lane.identity_sha256,
                    "policy_id": policy_id,
                    "seat": seat,
                    "session_binding_sha256": identity_sha256(binding_payload),
                }
            )
    actual_closed = [
        slot
        for subset in projection["closure_slots"]
        for slot in subset
    ]
    ordering = lambda item: (
        item["lane_identity_sha256"], item["seat"], item["policy_id"]
    )
    if (
        type(result.get("opened_external_sessions")) is not int
        or result["opened_external_sessions"] != wave["external_sessions"]
        or type(result.get("closed_external_sessions")) is not int
        or result["closed_external_sessions"] != wave["external_sessions"]
        or len(expected_closed) != wave["external_sessions"]
        or sorted(actual_closed, key=ordering)
        != sorted(expected_closed, key=ordering)
    ):
        raise AllShapeRuntimeError("completed external session coverage changed")
    expected_fresh = _expected_fresh_wave_state_sha256(
            wave,
            assignment,
            run_contract,
            wave_board_binding_sha256=board_binding_sha256,
        )
    if (
        result.get("fresh_initial_state_sha256") != expected_fresh
        or contract_binding.get("fresh_initial_state_sha256")
        != expected_fresh
    ):
        raise AllShapeRuntimeError("fresh wave initial-state identity changed")
    return projection


class AllShapeJournalLease:
    """Acquire the journal-directory writer lock before any runtime setup."""

    def __init__(self, root: str | Path, *, resume: bool):
        if type(resume) is not bool:
            raise AllShapeRuntimeError("journal lease resume flag changed")
        requested = Path(root)
        if (
            requested.is_symlink()
            or requested.parent.is_symlink()
            or not requested.parent.is_dir()
        ):
            raise AllShapeRuntimeError("journal lease path is absent/unsafe")
        self.root = requested.absolute()
        self.resume = resume
        self._owner_thread = threading.get_ident()
        self._fd: int | None = None
        self._identity: tuple[int, int] | None = None
        self._bound = False
        try:
            if resume:
                if self.root.is_symlink() or not self.root.is_dir():
                    raise AllShapeRuntimeError("resume journal root is absent/unsafe")
            else:
                if self.root.exists() or self.root.is_symlink():
                    raise AllShapeRuntimeError("fresh journal root already exists")
                self.root.mkdir(mode=0o700, parents=False)
                CF._fsync_directory(self.root.parent)
            flags = (
                os.O_RDONLY
                | getattr(os, "O_DIRECTORY", 0)
                | getattr(os, "O_CLOEXEC", 0)
                | getattr(os, "O_NOFOLLOW", 0)
            )
            descriptor = os.open(self.root, flags)
            try:
                fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BaseException:
                os.close(descriptor)
                raise
            info = os.fstat(descriptor)
            if (
                not stat.S_ISDIR(info.st_mode)
                or info.st_uid != os.geteuid()
                or stat.S_IMODE(info.st_mode) != 0o700
            ):
                fcntl.flock(descriptor, fcntl.LOCK_UN)
                os.close(descriptor)
                raise AllShapeRuntimeError(
                    "journal writer lease target is not a directory"
                )
            self._fd = descriptor
            self._identity = (info.st_dev, info.st_ino)
            self.require()
        except AllShapeRuntimeError:
            self.close()
            raise
        except OSError as error:
            self.close()
            raise AllShapeRuntimeError(
                "journal writer lease is already held or unavailable"
            ) from error

    def require(self, *, owner_thread: bool = True) -> None:
        descriptor = self._fd
        if descriptor is None or self._identity is None:
            raise AllShapeRuntimeError("journal writer lease is closed")
        if owner_thread and threading.get_ident() != self._owner_thread:
            raise AllShapeRuntimeError("journal mutation left its owner thread")
        try:
            locked = os.fstat(descriptor)
            current = os.lstat(self.root)
        except OSError as error:
            raise AllShapeRuntimeError(
                "journal root identity is unavailable"
            ) from error
        if (
            stat.S_ISLNK(current.st_mode)
            or not stat.S_ISDIR(current.st_mode)
            or (locked.st_dev, locked.st_ino) != self._identity
            or (current.st_dev, current.st_ino) != self._identity
        ):
            raise AllShapeRuntimeError(
                "journal root changed under its writer lease"
            )

    def claim(self) -> None:
        self.require()
        if self._bound:
            raise AllShapeRuntimeError("journal writer lease was bound twice")
        self._bound = True

    def close(self) -> None:
        descriptor = self._fd
        self._fd = None
        self._identity = None
        if descriptor is not None:
            try:
                fcntl.flock(descriptor, fcntl.LOCK_UN)
            finally:
                os.close(descriptor)

    def __enter__(self) -> "AllShapeJournalLease":
        self.require()
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except BaseException:
            pass


class AllShapeWaveJournal:
    """Numbered file+directory-fsynced primary/replay wave commits."""

    def __init__(
        self,
        root: str | Path,
        plan: Mapping[str, Any],
        *,
        repository: str | Path,
        run_contract: Mapping[str, Any],
        resume: bool = False,
        lease: AllShapeJournalLease | None = None,
    ):
        validate_allshape_plan(plan, repository=repository)
        _validate_run_contract_envelope(run_contract, plan)
        owned = (
            AllShapeJournalLease(root, resume=resume)
            if lease is None
            else lease
        )
        if (
            type(owned) is not AllShapeJournalLease
            or owned.root != Path(root).absolute()
            or owned.resume is not resume
        ):
            raise AllShapeRuntimeError("journal lease/root/resume binding changed")
        self._lease = owned
        try:
            self._lease.claim()
            self.root = owned.root
            self.repository = Path(repository).resolve()
            plan_copy = copy.deepcopy(dict(plan))
            contract_copy = copy.deepcopy(dict(run_contract))
            self._plan = _freeze_json(plan_copy)
            self._run_contract = _freeze_json(contract_copy)
            self._assignment = _freeze_json(
                _thaw_json(_assignment_for_plan(plan_copy, self.repository))
            )
            self._pair_authority = object()
            self._cursor = AllShapeCursor(plan_copy, repository=self.repository)
            self._records: list[Mapping[str, Any]] = []
            members = tuple(self.root.iterdir())
            if members:
                if not resume:
                    raise AllShapeRuntimeError("fresh journal root is not empty")
                self._load_prefix()
            else:
                payload = {
                    "format": JOURNAL_FORMAT,
                    "plan": plan_copy,
                    "plan_sha256": plan_copy["plan_sha256"],
                    "production_ready": False,
                    "run_contract": contract_copy,
                    "run_contract_sha256": contract_copy[
                        "run_contract_sha256"
                    ],
                    "version": JOURNAL_VERSION,
                }
                record = {**payload, "journal_plan_sha256": identity_sha256(payload)}
                _write_journal_json_atomic(
                    self.root / JOURNAL_PLAN_FILE, record
                )
                self._guard_members()
        except BaseException:
            self.close()
            raise

    def _require_writer_lease(self, *, owner_thread: bool = True) -> None:
        self._lease.require(owner_thread=owner_thread)

    def _execution_pair_authority(self) -> Any:
        self._require_writer_lease()
        return self._pair_authority

    def close(self) -> None:
        lease = getattr(self, "_lease", None)
        if lease is not None:
            lease.close()

    def __enter__(self) -> "AllShapeWaveJournal":
        self._require_writer_lease()
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except BaseException:
            pass

    @property
    def plan(self) -> Mapping[str, Any]:
        return self._plan

    @property
    def run_contract(self) -> Mapping[str, Any]:
        return self._run_contract

    @property
    def committed_waves(self) -> int:
        return self._cursor.cursor

    def cursor_snapshot(self) -> dict[str, Any]:
        return self._cursor.snapshot()

    def current_wave(self) -> Mapping[str, Any] | None:
        value = self._cursor.current()
        return None if value is None else _freeze_json(value)

    @property
    def records(self) -> tuple[Mapping[str, Any], ...]:
        return tuple(_freeze_json(record) for record in self._records)

    def _guard_members(self) -> dict[int, Path]:
        self._require_writer_lease()
        if not self.root.is_dir() or self.root.is_symlink():
            raise AllShapeRuntimeError("journal root changed type")
        progress = {}
        saw_plan = False
        for entry in self.root.iterdir():
            if entry.is_symlink() or not entry.is_file():
                raise AllShapeRuntimeError("journal contains a symlink/non-file")
            if entry.name == JOURNAL_PLAN_FILE:
                if saw_plan:
                    raise AllShapeRuntimeError("journal plan file is duplicated")
                saw_plan = True
                continue
            ordinal = _journal_progress_ordinal(entry.name)
            if ordinal is None or ordinal in progress:
                raise AllShapeRuntimeError("journal contains an unexpected member")
            progress[ordinal] = entry
        if not saw_plan:
            raise AllShapeRuntimeError("journal plan file is absent")
        if set(progress) != set(range(1, len(progress) + 1)):
            raise AllShapeRuntimeError("journal progress prefix has a gap")
        return progress

    def _load_prefix(self) -> None:
        progress = self._guard_members()
        plan_record = B._strict_json(self.root / JOURNAL_PLAN_FILE)
        plan_payload = copy.deepcopy(dict(plan_record))
        claimed = plan_payload.pop("journal_plan_sha256", None)
        if (
            claimed != identity_sha256(plan_payload)
            or plan_record.get("format") != JOURNAL_FORMAT
            or plan_record.get("version") != JOURNAL_VERSION
            or plan_record.get("production_ready") is not False
            or plan_record.get("plan_sha256") != self._plan["plan_sha256"]
            or plan_record.get("plan") != _thaw_json(self._plan)
            or plan_record.get("run_contract_sha256")
            != self._run_contract["run_contract_sha256"]
            or plan_record.get("run_contract") != _thaw_json(self._run_contract)
        ):
            raise AllShapeRuntimeError("journal plan binding changed")
        for ordinal in range(1, len(progress) + 1):
            record = B._strict_json(progress[ordinal])
            self._validate_and_advance(record, expected_ordinal=ordinal)
            self._records.append(record)

    def _validate_and_advance(
        self, record: Mapping[str, Any], *, expected_ordinal: int
    ) -> None:
        if not isinstance(record, Mapping):
            raise AllShapeRuntimeError("journal wave record is not a mapping")
        payload = copy.deepcopy(dict(record))
        claimed = payload.pop("record_sha256", None)
        required = {
            "cursor_after", "cursor_before", "exact_replay_parity", "format",
            "ordinal", "plan_sha256", "primary", "primary_projection",
            "production_ready", "replay", "replay_projection",
            "run_contract_sha256", "version", "wave_sha256",
        }
        current = self._cursor.current()
        if (
            set(payload) != required
            or claimed != identity_sha256(payload)
            or record.get("format") != JOURNAL_FORMAT
            or record.get("version") != JOURNAL_VERSION
            or record.get("production_ready") is not False
            or record.get("ordinal") != expected_ordinal
            or record.get("plan_sha256") != self._plan["plan_sha256"]
            or record.get("run_contract_sha256")
            != self._run_contract["run_contract_sha256"]
            or current is None
            or record.get("wave_sha256") != current["wave_sha256"]
            or record.get("cursor_before") != self._cursor.snapshot()
            or record.get("exact_replay_parity") is not True
        ):
            raise AllShapeRuntimeError("journal wave record/cursor changed")
        assignment = _thaw_json(self._assignment)
        run_contract = _thaw_json(self._run_contract)
        primary_projection = _validate_wave_execution_coherence(
            record["primary"],
            wave=current,
            assignment=assignment,
            run_contract=run_contract,
        )
        replay_projection = _validate_wave_execution_coherence(
            record["replay"],
            wave=current,
            assignment=assignment,
            run_contract=run_contract,
        )
        _require_fresh_execution_pair(
            record["primary"], record["replay"], wave_sha256=current["wave_sha256"]
        )
        if (
            primary_projection != replay_projection
            or primary_projection["wave_sha256"] != current["wave_sha256"]
            or primary_projection["max_turns"] != self._run_contract["max_turns"]
            or replay_projection["max_turns"] != self._run_contract["max_turns"]
            or primary_projection["context_sha256"]
            != self._run_contract["context_sha256"]
            or replay_projection["context_sha256"]
            != self._run_contract["context_sha256"]
            or record.get("primary_projection") != primary_projection
            or record.get("replay_projection") != replay_projection
        ):
            raise AllShapeRuntimeError("journal primary/replay parity changed")
        self._cursor.commit(current["wave_sha256"])
        if record.get("cursor_after") != self._cursor.snapshot():
            raise AllShapeRuntimeError("journal cursor-after snapshot changed")

    def _append_execution_pair(
        self, pair: "FreshWaveExecutionPair"
    ) -> Mapping[str, Any]:
        self._require_writer_lease()
        current = self._cursor.current()
        if current is None:
            raise AllShapeRuntimeError("journal is already complete")
        ordinal = self._cursor.cursor + 1
        if (
            type(pair) is not FreshWaveExecutionPair
            or pair._authority is not self._pair_authority
            or pair.wave_ordinal != ordinal
            or pair.wave_sha256 != current["wave_sha256"]
        ):
            raise AllShapeRuntimeError(
                "journal append lacks its scheduler execution capability"
            )
        _validate_fresh_wave_execution_pair(
            pair, current, pair_authority=self._pair_authority
        )
        primary_copy = copy.deepcopy(dict(pair.primary))
        replay_copy = copy.deepcopy(dict(pair.replay))
        assignment = _thaw_json(self._assignment)
        run_contract = _thaw_json(self._run_contract)
        primary_projection = _validate_wave_execution_coherence(
            primary_copy,
            wave=current,
            assignment=assignment,
            run_contract=run_contract,
        )
        replay_projection = _validate_wave_execution_coherence(
            replay_copy,
            wave=current,
            assignment=assignment,
            run_contract=run_contract,
        )
        _require_fresh_execution_pair(
            primary_copy, replay_copy, wave_sha256=current["wave_sha256"]
        )
        if primary_projection != replay_projection:
            raise AllShapeRuntimeError("fresh replay differs from primary wave")
        if (
            primary_projection["max_turns"] != self._run_contract["max_turns"]
            or replay_projection["max_turns"] != self._run_contract["max_turns"]
            or primary_projection["context_sha256"]
            != self._run_contract["context_sha256"]
            or replay_projection["context_sha256"]
            != self._run_contract["context_sha256"]
        ):
            raise AllShapeRuntimeError("wave execution max-turn contract changed")
        before = self._cursor.snapshot()
        next_cursor = AllShapeCursor.__new__(AllShapeCursor)
        next_cursor.plan = self._cursor.plan
        next_cursor.cursor = self._cursor.cursor
        next_cursor.digest = self._cursor.digest
        next_cursor.commit(current["wave_sha256"])
        payload = {
            "cursor_after": next_cursor.snapshot(),
            "cursor_before": before,
            "exact_replay_parity": True,
            "format": JOURNAL_FORMAT,
            "ordinal": ordinal,
            "plan_sha256": self._plan["plan_sha256"],
            "primary": primary_copy,
            "primary_projection": primary_projection,
            "production_ready": False,
            "replay": replay_copy,
            "replay_projection": replay_projection,
            "run_contract_sha256": self._run_contract["run_contract_sha256"],
            "version": JOURNAL_VERSION,
            "wave_sha256": current["wave_sha256"],
        }
        record = {**payload, "record_sha256": identity_sha256(payload)}
        path = self.root / (
            f"{JOURNAL_PROGRESS_PREFIX}{ordinal:06d}{JOURNAL_PROGRESS_SUFFIX}"
        )
        _write_journal_json_atomic(path, record)
        self._guard_members()
        self._cursor = next_cursor
        self._records.append(record)
        return copy.deepcopy(record)


class ShapeExecutableDispatcher:
    """One authenticated B1 or B16 native-shape executable entry."""

    def __init__(
        self,
        registry: "SerializedShapeDispatcherRegistry",
        compiled: D.CompiledShapeBatch,
        *,
        grid_dims: tuple[int, int],
        batch_size: int,
    ):
        if (
            getattr(compiled, "grid_dims", None) != grid_dims
            or getattr(compiled, "batch_size", None) != batch_size
            or batch_size not in (TAIL_BATCH_SIZE, PARENT_BATCH_SIZE)
            or not callable(getattr(compiled, "initialize", None))
            or not callable(getattr(compiled, "update", None))
            or getattr(compiled, "device", None) is None
        ):
            raise AllShapeRuntimeError("compiled parent shape executable ABI changed")
        self.registry = registry
        self.compiled = compiled
        self.grid_dims = grid_dims
        self.batch_size = batch_size
        self.calls = 0

    def new_batch(
        self, slots: Sequence[ParentSlotIdentity], *, wave_id: str
    ) -> "ShapeCarryBatch":
        self.registry._require_dispatcher(
            (self.grid_dims, self.batch_size), self
        )
        return ShapeCarryBatch(self, slots, wave_id=wave_id)

    def dispatch(
        self,
        batch: "ShapeCarryBatch",
        frames: Mapping[ParentSlotIdentity, W.WireFrame],
    ) -> dict[ParentSlotIdentity, tuple[int, int, int, int, int]]:
        return self.registry._dispatch(self, batch, frames)

    def retire(
        self,
        batch: "ShapeCarryBatch",
        terminal: Mapping[ParentSlotIdentity, tuple[W.WireFrame, str]],
    ) -> None:
        with self.registry._lock:
            self.registry._require_batch(self, batch)
            batch._retire_exact(terminal)

    def slot_carry_digests(
        self, batch: "ShapeCarryBatch"
    ) -> dict[str, str]:
        with self.registry._lock:
            self.registry._require_batch(self, batch)
            return batch._slot_carry_digests_exact()

    def batch_state(self, batch: "ShapeCarryBatch") -> dict[str, Any]:
        with self.registry._lock:
            self.registry._require_batch(self, batch)
            return batch._state_exact()


class SerializedShapeDispatcherRegistry:
    """Own all 32 exact shape/batch executables behind one launch lock."""

    def __init__(
        self,
        compiled: Mapping[tuple[tuple[int, int], int], Any],
        *,
        _authentication_token: Any = None,
        parent_authentication: Mapping[str, Any] | None = None,
    ):
        expected = {
            (dims, batch_size)
            for dims in ALL_GRID_DIMS
            for batch_size in (TAIL_BATCH_SIZE, PARENT_BATCH_SIZE)
        }
        if set(compiled) != expected:
            raise AllShapeRuntimeError("shape dispatcher registry is not exact all16 B1+B16")
        self._lock = threading.RLock()
        self._active = 0
        self._calls = 0
        self._maximum_active = 0
        self._authentication_token = _authentication_token
        self.parent_authentication = (
            None
            if parent_authentication is None
            else MappingProxyType(copy.deepcopy(dict(parent_authentication)))
        )
        dispatchers = {
            key: ShapeExecutableDispatcher(
                self,
                value,
                grid_dims=key[0],
                batch_size=key[1],
            )
            for key, value in compiled.items()
        }
        self.dispatchers = MappingProxyType(dispatchers)
        self._dispatcher_attestation = MappingProxyType(
            {
                key: (
                    dispatcher,
                    dispatcher.compiled,
                    dispatcher.compiled.initialize,
                    dispatcher.compiled.update,
                    dispatcher.compiled.device,
                )
                for key, dispatcher in dispatchers.items()
            }
        )

    @classmethod
    def compile(
        cls,
        params: Any,
        *,
        device: Any,
        forward_one: Any = None,
    ) -> "SerializedShapeDispatcherRegistry":
        compiled = {
            (dims, batch_size): D.CompiledShapeBatch(
                params,
                batch_size=batch_size,
                grid_dims=dims,
                device=device,
                forward_one=forward_one,
            )
            for dims in ALL_GRID_DIMS
            for batch_size in (TAIL_BATCH_SIZE, PARENT_BATCH_SIZE)
        }
        return cls(compiled)

    @classmethod
    def load_authenticated(
        cls,
        repository: str | Path,
        *,
        platform: str = "gpu",
    ) -> "SerializedShapeDispatcherRegistry":
        """Load exact checkpoint bytes and keep params inside the compiled registry."""

        if platform != "gpu":
            raise AllShapeRuntimeError("real all-shape parent registry requires the GPU")
        root = Path(repository).resolve()
        try:
            params, _, summary, device = B.load_parent(root, platform=platform)
        except B.ParentRolloutBenchmarkError as error:
            raise AllShapeRuntimeError("authenticated LG45 parent load failed") from error
        if (
            summary.get("checkpoint_sha256")
            != A.POLICIES["lg45-parent"].artifact_sha256
            or summary.get("run_contract_sha256") != A.LG45_PARENT_CONTRACT_SHA256
            or summary.get("config_sha256") != B.PARENT_CONFIG_SHA256
            or summary.get("checkpoint_step") != 32_768
            or getattr(device, "platform", None) != "gpu"
        ):
            raise AllShapeRuntimeError("loaded parent summary/device identity changed")
        compiled = {
            (dims, batch_size): D.CompiledShapeBatch(
                params,
                batch_size=batch_size,
                grid_dims=dims,
                device=device,
            )
            for dims in ALL_GRID_DIMS
            for batch_size in (TAIL_BATCH_SIZE, PARENT_BATCH_SIZE)
        }
        return cls(
            compiled,
            _authentication_token=_AUTHENTICATED_PARENT_REGISTRY,
            parent_authentication=summary,
        )

    @property
    def rehearsal_authenticated(self) -> bool:
        if (
            self._authentication_token is not _AUTHENTICATED_PARENT_REGISTRY
            or self.parent_authentication is None
        ):
            return False
        try:
            for key, dispatcher in self.dispatchers.items():
                self._require_dispatcher(key, dispatcher)
        except AllShapeRuntimeError:
            return False
        return True

    def _require_dispatcher(
        self,
        key: tuple[tuple[int, int], int],
        dispatcher: ShapeExecutableDispatcher,
    ) -> None:
        attested = self._dispatcher_attestation.get(key)
        if (
            attested is None
            or self.dispatchers.get(key) is not dispatcher
            or attested[0] is not dispatcher
            or dispatcher.registry is not self
            or dispatcher.grid_dims != key[0]
            or dispatcher.batch_size != key[1]
            or dispatcher.compiled is not attested[1]
            or dispatcher.compiled.initialize is not attested[2]
            or dispatcher.compiled.update is not attested[3]
            or dispatcher.compiled.device is not attested[4]
            or getattr(dispatcher.compiled, "grid_dims", None) != key[0]
            or getattr(dispatcher.compiled, "batch_size", None) != key[1]
            or getattr(dispatcher.compiled, "device", None) is not attested[4]
        ):
            raise AllShapeRuntimeError(
                "parent dispatcher changed after registry attestation"
            )

    def dispatcher(
        self, grid_dims: Sequence[int], batch_size: int
    ) -> ShapeExecutableDispatcher:
        key = (_grid_dims(grid_dims), batch_size)
        try:
            dispatcher = self.dispatchers[key]
        except KeyError as error:
            raise AllShapeRuntimeError("unregistered parent shape executable") from error
        self._require_dispatcher(key, dispatcher)
        return dispatcher

    def _require_batch(
        self, dispatcher: ShapeExecutableDispatcher, batch: "ShapeCarryBatch"
    ) -> None:
        key = (dispatcher.grid_dims, dispatcher.batch_size)
        self._require_dispatcher(key, dispatcher)
        attested = self._dispatcher_attestation[key]
        if (
            batch.dispatcher is not dispatcher
            or batch.compiled is not attested[1]
            or batch.grid_dims != dispatcher.grid_dims
            or batch.batch_size != dispatcher.batch_size
        ):
            raise AllShapeRuntimeError("parent batch/shape dispatcher identity changed")

    def _dispatch(
        self,
        dispatcher: ShapeExecutableDispatcher,
        batch: "ShapeCarryBatch",
        frames: Mapping[ParentSlotIdentity, W.WireFrame],
    ) -> dict[ParentSlotIdentity, tuple[int, int, int, int, int]]:
        with self._lock:
            self._require_batch(dispatcher, batch)
            self._active += 1
            self._calls += 1
            dispatcher.calls += 1
            self._maximum_active = max(self._maximum_active, self._active)
            if self._active != 1:
                self._active -= 1
                raise AllShapeRuntimeError("concurrent parent shape dispatch attempted")
            try:
                return batch._act_exact(frames)
            finally:
                self._active -= 1

    def telemetry(self) -> dict[str, Any]:
        with self._lock:
            for key, dispatcher in self.dispatchers.items():
                self._require_dispatcher(key, dispatcher)
            return {
                "calls": self._calls,
                "compiled_executables": len(self.dispatchers),
                "maximum_active_calls": self._maximum_active,
                "per_executable_calls": {
                    f"{_shape_id(dims)}-b{batch_size}": dispatcher.calls
                    for (dims, batch_size), dispatcher in sorted(
                        self.dispatchers.items()
                    )
                },
                "serialized_across_all_executables": True,
                "authenticated_parent_registry": self.rehearsal_authenticated,
            }


class ShapeCarryBatch:
    """Fresh public carry for genuine slots of one homogeneous B1/B16 batch."""

    def __init__(
        self,
        dispatcher: ShapeExecutableDispatcher,
        slots: Sequence[ParentSlotIdentity],
        *,
        wave_id: str,
    ):
        if (
            type(wave_id) is not str
            or not wave_id
            or len(slots) != dispatcher.batch_size
            or len(set(slots)) != dispatcher.batch_size
            or any(not isinstance(slot, ParentSlotIdentity) for slot in slots)
        ):
            raise AllShapeRuntimeError("parent batch slots/wave identity changed")
        self.dispatcher = dispatcher
        self.compiled = dispatcher.compiled
        self.grid_dims = dispatcher.grid_dims
        self.batch_size = dispatcher.batch_size
        self.slots = tuple(slots)
        self.wave_id = wave_id
        self.memory = None
        self.history = None
        self.physical_turns = 0
        self.logical_turns = {slot: 0 for slot in self.slots}
        self._last_frames: dict[ParentSlotIdentity, W.WireFrame] = {}
        self._last_actions: dict[
            ParentSlotIdentity, tuple[int, int, int, int, int]
        ] = {}
        self._terminal: dict[ParentSlotIdentity, str] = {}
        self._terminal_carries: dict[ParentSlotIdentity, str] = {}
        self.latencies: list[float] = []
        self.illegal = 0
        self.nonfinite = 0

    @property
    def active_slots(self) -> tuple[ParentSlotIdentity, ...]:
        return tuple(slot for slot in self.slots if slot not in self._terminal)

    def act(
        self, frames: Mapping[ParentSlotIdentity, W.WireFrame]
    ) -> dict[ParentSlotIdentity, tuple[int, int, int, int, int]]:
        if not self.active_slots:
            if frames:
                raise AllShapeRuntimeError("post-terminal parent frames were supplied")
            return {}
        return self.dispatcher.dispatch(self, frames)

    def retire(
        self,
        terminal: Mapping[ParentSlotIdentity, tuple[W.WireFrame, str]],
    ) -> None:
        self.dispatcher.retire(self, terminal)

    def _retire_exact(
        self,
        terminal: Mapping[ParentSlotIdentity, tuple[W.WireFrame, str]],
    ) -> None:
        if self.memory is None or not terminal:
            raise AllShapeRuntimeError("parent slot retired before a logical action")
        active = set(self.active_slots)
        if not set(terminal) <= active:
            raise AllShapeRuntimeError("parent slot retired twice or outside batch")
        validated = {}
        for slot, value in terminal.items():
            if type(value) is not tuple or len(value) != 2:
                raise AllShapeRuntimeError("terminal parent binding is malformed")
            frame, terminal_sha256 = value
            validated[slot] = (
                _validate_native_frame(frame, self.grid_dims),
                _require_sha256(terminal_sha256, "terminal state"),
            )
        carries = self._slot_carry_digests_exact(slots=tuple(validated))
        for slot, (frame, terminal_sha256) in validated.items():
            self._last_frames[slot] = frame
            self._terminal[slot] = terminal_sha256
            self._terminal_carries[slot] = carries[slot.identity_sha256]

    def _act_exact(
        self, frames: Mapping[ParentSlotIdentity, W.WireFrame]
    ) -> dict[ParentSlotIdentity, tuple[int, int, int, int, int]]:
        active_slots = self.active_slots
        if set(frames) != set(active_slots):
            raise AllShapeRuntimeError("parent frames do not equal the logical active mask")
        if self.physical_turns == 0 and len(active_slots) != self.batch_size:
            raise AllShapeRuntimeError("a fresh parent batch cannot start underfilled")
        for slot, frame in frames.items():
            self._last_frames[slot] = _validate_native_frame(frame, self.grid_dims)
        if set(self._last_frames) != set(self.slots):
            raise AllShapeRuntimeError("genuine physical parent slots are incomplete")
        ordered = [self._last_frames[slot] for slot in self.slots]
        batch = R._stack_frames(ordered, self.compiled.device)
        seats = jax.device_put(
            jnp.asarray([slot.seat for slot in self.slots], dtype=jnp.int32),
            self.compiled.device,
        )
        active_host = np.asarray(
            [slot in set(active_slots) for slot in self.slots], dtype=np.bool_
        )
        active_device = jax.device_put(jnp.asarray(active_host), self.compiled.device)
        started = time.perf_counter()
        if self.physical_turns == 0:
            memory, history, actions, legal, finite = self.compiled.initialize(
                batch, seats
            )
        else:
            memory, history, actions, legal, finite = self.compiled.update(
                self.memory, self.history, batch, seats
            )
            memory = _freeze_inactive_tree(
                memory, self.memory, active_device, self.batch_size
            )
            history = _freeze_inactive_tree(
                history, self.history, active_device, self.batch_size
            )
        jax.block_until_ready((memory, history, actions, legal, finite))
        self.latencies.append(time.perf_counter() - started)
        host_actions = np.asarray(jax.device_get(actions))
        host_legal = np.asarray(jax.device_get(legal))
        host_finite = np.asarray(jax.device_get(finite))
        if (
            host_actions.shape != (self.batch_size, 5)
            or np.dtype(host_actions.dtype) != np.dtype(np.int32)
            or host_legal.shape != (self.batch_size,)
            or np.dtype(host_legal.dtype) != np.dtype(np.bool_)
            or host_finite.shape != (self.batch_size,)
            or np.dtype(host_finite.dtype) != np.dtype(np.bool_)
        ):
            raise AllShapeRuntimeError("parent shape executable output ABI changed")
        if any(
            not R._canonical_action_payload(action, self.grid_dims)
            for action in host_actions
        ):
            raise AllShapeRuntimeError("parent shape executable action is noncanonical")
        self.illegal += int(np.count_nonzero(~host_legal))
        self.nonfinite += int(np.count_nonzero(~host_finite))
        if self.illegal or self.nonfinite:
            raise AllShapeRuntimeError("parent selector/nonfinite gate failed")
        self.memory = memory
        self.history = history
        self.physical_turns += 1
        for slot in active_slots:
            self.logical_turns[slot] += 1
        active_actions = {
            slot: tuple(int(value) for value in host_actions[index])
            for index, slot in enumerate(self.slots)
            if active_host[index]
        }
        self._last_actions.update(active_actions)
        return active_actions

    def _slot_carry_digests_exact(
        self, slots: Sequence[ParentSlotIdentity] | None = None
    ) -> dict[str, str]:
        if self.memory is None or self.history is None:
            raise AllShapeRuntimeError("parent batch produced no public carry")
        selected = self.slots if slots is None else tuple(slots)
        if not set(selected) <= set(self.slots):
            raise AllShapeRuntimeError("carry digest request left the physical batch")
        result = {}
        for index, slot in enumerate(self.slots):
            if slot not in selected:
                continue
            memory = jax.tree.map(lambda leaf: leaf[index], self.memory)
            history = jax.tree.map(lambda leaf: leaf[index], self.history)
            result[slot.identity_sha256] = B._tree_digest(memory, history)
        if len(result) != len(selected):
            raise AllShapeRuntimeError("carry digest request repeated a slot")
        return result

    def state(self) -> dict[str, Any]:
        return self.dispatcher.batch_state(self)

    def _state_exact(self) -> dict[str, Any]:
        uninitialized = (
            self.memory is None
            and self.history is None
            and self.physical_turns == 0
            and not self._last_actions
            and not self._last_frames
            and not self._terminal
        )
        if uninitialized:
            carries = {slot.identity_sha256: None for slot in self.slots}
        else:
            if self.memory is None or self.history is None or self.physical_turns <= 0:
                raise AllShapeRuntimeError("parent batch has a partial carry state")
            if set(self._terminal_carries) != set(self._terminal):
                raise AllShapeRuntimeError(
                    "terminal carry digests do not cover terminal slots"
                )
            # The exact public-carry digest is sealed once, at slot retirement
            # (``_freeze_inactive_tree`` keeps retired carries bit-identical
            # afterwards); an active slot reports ``None`` until then, so the
            # per-round state chain no longer hashes the full carry.  A
            # completed wave therefore still binds one exact digest per slot.
            carries = {
                slot.identity_sha256: self._terminal_carries.get(slot)
                for slot in self.slots
            }
        slots = []
        for slot in self.slots:
            if not uninitialized and slot not in self._last_actions:
                raise AllShapeRuntimeError("parent slot has no logical action state")
            slots.append(
                {
                    "active": slot not in self._terminal,
                    "last_logical_action": (
                        None if uninitialized else list(self._last_actions[slot])
                    ),
                    "logical_turns": self.logical_turns[slot],
                    "public_carry_sha256": carries[slot.identity_sha256],
                    "slot": slot.payload(),
                    "slot_identity_sha256": slot.identity_sha256,
                    "terminal_state_sha256": self._terminal.get(slot),
                }
            )
        payload = {
            "batch_size": self.batch_size,
            "grid_dims": list(self.grid_dims),
            "initialized": not uninitialized,
            "physical_turns": self.physical_turns,
            "slots": slots,
            "wave_id": self.wave_id,
        }
        return {**payload, "batch_state_sha256": identity_sha256(payload)}


@dataclass(frozen=True, order=True)
class EpisodeLaneIdentity:
    assignment_namespace: str
    assignment_group_index: int
    sticky_identity_sha256: str
    matched_member: int
    policies_by_seat: tuple[str, str]

    def __post_init__(self) -> None:
        if (
            self.assignment_namespace not in (
                "frozen-production-manifest",
                "dimension-bound-rehearsal-gate",
            )
            or type(self.assignment_group_index) is not int
            or self.assignment_group_index < 0
            or self.matched_member not in (0, 1)
            or len(self.policies_by_seat) != 2
            or any(type(value) is not str or not value for value in self.policies_by_seat)
        ):
            raise AllShapeRuntimeError("episode lane identity changed")
        _require_sha256(self.sticky_identity_sha256, "episode sticky identity")

    @property
    def key(self) -> tuple[int, int]:
        return (self.assignment_group_index, self.matched_member)

    def payload(self) -> dict[str, Any]:
        return {
            "assignment_group_index": self.assignment_group_index,
            "assignment_namespace": self.assignment_namespace,
            "matched_member": self.matched_member,
            "policies_by_seat": list(self.policies_by_seat),
            "sticky_identity_sha256": self.sticky_identity_sha256,
        }

    @property
    def identity_sha256(self) -> str:
        return identity_sha256(self.payload())


def lane_identities_for_wave(
    manifest: Mapping[str, Any], wave: Mapping[str, Any]
) -> tuple[EpisodeLaneIdentity, ...]:
    namespace = wave["assignment_namespace"]
    result = []
    for index in wave["assignment_group_indices"]:
        group = manifest["groups"][index]
        expected = (
            (group["left_policy_id"], group["right_policy_id"]),
            (group["right_policy_id"], group["left_policy_id"]),
        )
        actual = tuple(
            tuple(member["policies_by_seat"]) for member in group["members"]
        )
        if actual != expected:
            raise AllShapeRuntimeError("episode lane seat swap changed")
        for member in group["members"]:
            result.append(
                EpisodeLaneIdentity(
                    assignment_namespace=namespace,
                    assignment_group_index=index,
                    sticky_identity_sha256=group["sticky_identity_sha256"],
                    matched_member=member["matched_member"],
                    policies_by_seat=tuple(member["policies_by_seat"]),
                )
            )
    if len(result) != wave["game_lanes"] or len(set(result)) != len(result):
        raise AllShapeRuntimeError("episode wave lane cardinality changed")
    return tuple(result)


def _assignment_for_plan(
    plan: Mapping[str, Any], repository: str | Path
) -> Mapping[str, Any]:
    validate_allshape_plan(plan, repository=repository)
    if plan["assignment_namespace"] == "dimension-bound-rehearsal-gate":
        assignment = plan["dimension_gate_manifest"]
    else:
        assignment = O.build_production_rollout_manifest(plan["target_actor_turns"])
    if assignment["manifest_sha256"] != plan["assignment_manifest_sha256"]:
        raise AllShapeRuntimeError("plan/assignment manifest identity changed")
    return assignment


class ShapeParentWave:
    """All genuine parent sessions for one authenticated homogeneous wave."""

    def __init__(
        self,
        context: "AllShapeExecutionContext",
        *,
        wave_ordinal: int,
    ):
        if not isinstance(context, AllShapeExecutionContext):
            raise AllShapeRuntimeError("parent wave requires execution context")
        wave = context._wave(wave_ordinal)
        self.context = context
        self.registry = context.registry
        self.plan_sha256 = context.plan_sha256
        self.assignment = context._assignment
        self.wave = wave
        self.grid_dims = _grid_dims(wave["grid_dims"])
        self.slots = parent_slots_for_wave(self.assignment, wave)
        self.batches: list[ShapeCarryBatch] = []
        self._slot_to_batch: dict[ParentSlotIdentity, ShapeCarryBatch] = {}
        offset = 0
        for batch_ordinal, batch_size in enumerate(wave["parent_batch_plan"], 1):
            batch_slots = self.slots[offset : offset + batch_size]
            dispatcher = self.registry.dispatcher(self.grid_dims, batch_size)
            physical = dispatcher.new_batch(
                batch_slots,
                wave_id=f"{wave['wave_id']}:parent-{batch_ordinal:02d}",
            )
            self.batches.append(physical)
            for slot in batch_slots:
                self._slot_to_batch[slot] = physical
            offset += batch_size
        if offset != len(self.slots) or set(self._slot_to_batch) != set(self.slots):
            raise AllShapeRuntimeError("parent physical batches omit or duplicate slots")
        self.rounds = 0
        self._mask_action_digest = hashlib.sha256(
            b"lg45-allshape-parent-mask-action\0"
            + bytes.fromhex(wave["wave_sha256"])
        ).hexdigest()

    @property
    def active_slots(self) -> tuple[ParentSlotIdentity, ...]:
        return tuple(slot for slot in self.slots if slot in self._slot_to_batch[slot].active_slots)

    def act(
        self, frames: Mapping[ParentSlotIdentity, W.WireFrame]
    ) -> dict[ParentSlotIdentity, tuple[int, int, int, int, int]]:
        active_before = self.active_slots
        if set(frames) != set(active_before):
            raise AllShapeRuntimeError("parent wave frames do not equal active-before mask")
        actions = {}
        for batch in self.batches:
            batch_frames = {
                slot: frames[slot] for slot in batch.active_slots
            }
            actions.update(batch.act(batch_frames))
        if set(actions) != set(active_before):
            raise AllShapeRuntimeError("parent wave emitted a post-terminal/missing action")
        event = {
            "actions": [
                {
                    "action": list(actions[slot]),
                    "slot_identity_sha256": slot.identity_sha256,
                }
                for slot in active_before
            ],
            "active_before": [slot.identity_sha256 for slot in active_before],
            "batch_state_sha256": [batch.state()["batch_state_sha256"] for batch in self.batches],
            "round": self.rounds + 1,
        }
        self._mask_action_digest = hashlib.sha256(
            bytes.fromhex(self._mask_action_digest) + CF.canonical_json(event)
        ).hexdigest()
        self.rounds += 1
        return actions

    def retire_lane(
        self,
        lane_key: tuple[int, int],
        final_frames_by_seat: Mapping[int, W.WireFrame],
        *,
        terminal_state_sha256: str,
    ) -> None:
        slots = tuple(slot for slot in self.slots if slot.lane_key == lane_key)
        if not slots:
            if final_frames_by_seat:
                raise AllShapeRuntimeError("non-parent lane supplied terminal parent frames")
            return
        if set(final_frames_by_seat) != {slot.seat for slot in slots}:
            raise AllShapeRuntimeError("terminal parent frames do not cover exact seats")
        _require_sha256(terminal_state_sha256, "terminal lane state")
        by_batch: dict[ShapeCarryBatch, dict[ParentSlotIdentity, tuple[W.WireFrame, str]]] = {}
        for slot in slots:
            if slot not in self.active_slots:
                raise AllShapeRuntimeError("both actor slots must stop exactly once")
            by_batch.setdefault(self._slot_to_batch[slot], {})[slot] = (
                final_frames_by_seat[slot.seat],
                terminal_state_sha256,
            )
        for batch, terminal in by_batch.items():
            batch.retire(terminal)

    def state(self) -> dict[str, Any]:
        batch_states = [batch.state() for batch in self.batches]
        payload = {
            "active_slot_identity_sha256": [
                slot.identity_sha256 for slot in self.active_slots
            ],
            "batch_states": batch_states,
            "grid_dims": list(self.grid_dims),
            "mask_action_digest": self._mask_action_digest,
            "plan_sha256": self.plan_sha256,
            "rounds": self.rounds,
            "slot_identity_sha256": [slot.identity_sha256 for slot in self.slots],
            "wave_sha256": self.wave["wave_sha256"],
        }
        return {**payload, "parent_wave_state_sha256": identity_sha256(payload)}


def _authenticate_dimension_gate_boards(
    manifest: Mapping[str, Any],
    boards: R.MaterializedBoards,
    *,
    cpu_device: Any,
) -> tuple[dict[str, Any], Mapping[int, Any], Mapping[int, Mapping[str, Any]]]:
    """Replay every bounded seed search once before any policy session opens."""

    _validate_dimension_gate_manifest(manifest)
    if (
        not isinstance(boards, R.MaterializedBoards)
        or getattr(cpu_device, "platform", None) != "cpu"
    ):
        raise AllShapeRuntimeError("gate boards require exact materialization and CPU")
    expected = {group["sticky_identity_sha256"] for group in manifest["groups"]}
    if set(boards.states) != expected or set(boards.descriptors) != expected:
        raise AllShapeRuntimeError("gate materialized board set changed")
    descriptor_fields = {
        "board_canonical_sha256", "board_seed", "board_seed_attempt",
        "board_state_sha256", "dimension", "gate_board_namespace", "split",
        "sticky_identity_sha256",
    }
    seen: set[str] = set()
    group_states: dict[int, Any] = {}
    group_records: dict[int, Mapping[str, Any]] = {}
    authenticated = []
    for index, group in enumerate(manifest["groups"]):
        sticky = group["sticky_identity_sha256"]
        dims = _grid_dims(group["grid_dims"])
        descriptor = boards.descriptors[sticky]
        state = boards.states[sticky]
        if not isinstance(descriptor, Mapping):
            raise AllShapeRuntimeError("gate board descriptor ABI changed")
        attempt = descriptor.get("board_seed_attempt")
        if (
            set(descriptor) != descriptor_fields
            or type(attempt) is not int
            or not 0 <= attempt < GATE_BOARD_MAXIMUM_ATTEMPTS
        ):
            raise AllShapeRuntimeError("gate board descriptor ABI changed")
        selected = None
        with jax.default_device(cpu_device):
            for candidate_attempt in range(attempt + 1):
                seed = _dimension_gate_board_seed(
                    group["board_search"]["identity_sha256"], candidate_attempt
                )
                candidate = _FROZEN_GENERATE_FIXED_BOARD(seed, dims)
                jax.block_until_ready(candidate.armies)
                digest = CP._board_digest(candidate)
                eligible = digest not in seen and CF.split_for_board(digest) == "train"
                if eligible:
                    if candidate_attempt != attempt:
                        raise AllShapeRuntimeError(
                            "gate board skipped an earlier eligible seed"
                        )
                    selected = (seed, candidate, digest)
        if selected is None:
            raise AllShapeRuntimeError("gate board selected an ineligible seed")
        seed, expected_state, digest = selected
        expected_state_sha256 = R.game_state_sha256(expected_state)
        if (
            descriptor["board_seed"] != seed
            or descriptor["board_canonical_sha256"] != digest
            or descriptor["board_state_sha256"] != expected_state_sha256
            or descriptor["dimension"] != list(dims)
            or descriptor["gate_board_namespace"] != group["board_namespace"]
            or descriptor["split"] != "train"
            or descriptor["sticky_identity_sha256"] != sticky
            or not isinstance(state, R.GameState)
            or CP._board_digest(state) != digest
            or R.game_state_sha256(state) != expected_state_sha256
            or tuple(int(value) for value in np.asarray(state.grid_dims)) != dims
            or int(state.time) != 0
            or int(state.winner) != -1
        ):
            raise AllShapeRuntimeError("gate board does not match deterministic search")
        seen.add(digest)
        group_states[index] = state
        record = {
            "board_canonical_sha256": digest,
            "board_seed": seed,
            "board_seed_attempt": attempt,
            "board_source": "dimension-bound-rehearsal-gate",
            "board_state_sha256": expected_state_sha256,
            "grid_dims": list(dims),
            "sticky_identity_sha256": sticky,
        }
        group_records[index] = _freeze_json(record)
        authenticated.append(record)
    payload = {
        "assignment_manifest_sha256": manifest["manifest_sha256"],
        "board_count": len(authenticated),
        "records": authenticated,
    }
    return (
        {**payload, "board_set_sha256": identity_sha256(payload)},
        MappingProxyType(group_states),
        MappingProxyType(group_records),
    )


_PRODUCTION_BOARD_RECORD_FIELDS = frozenset(
    {
        "assignment_group_index",
        "assignment_manifest_sha256",
        "board_candidate_index",
        "board_canonical_sha256",
        "board_namespace",
        "board_slot",
        "board_source",
        "board_state_sha256",
        "global_pool_slot",
        "grid_dims",
        "root_id",
        "root_index",
        "split",
        "sticky_identity_sha256",
    }
)


def _validate_padded_production_initial_state(
    state: Any, grid_dims: tuple[int, int]
) -> None:
    """Validate the exact 21x21 turn-zero competition pool state ABI."""

    if not isinstance(state, R.GameState):
        raise AllShapeRuntimeError("production board state has the wrong type")
    height, width = grid_dims
    arrays = {
        name: np.asarray(jax.device_get(getattr(state, name)))
        for name in R.GameState._fields
    }
    grid_fields = (
        "armies",
        "ownership_neutral",
        "generals",
        "castles",
        "mountains",
        "passable",
    )
    if (
        any(arrays[name].shape != (21, 21) for name in grid_fields)
        or arrays["ownership"].shape != (2, 21, 21)
        or arrays["general_positions"].shape != (2, 2)
        or arrays["grid_dims"].shape != (2,)
        or any(arrays[name].shape != () for name in ("time", "winner", "pool_idx"))
        or tuple(int(value) for value in arrays["grid_dims"]) != grid_dims
        or int(arrays["time"]) != 0
        or int(arrays["winner"]) != -1
    ):
        raise AllShapeRuntimeError("production board padded state ABI changed")
    bool_fields = (
        "ownership",
        "ownership_neutral",
        "generals",
        "castles",
        "mountains",
        "passable",
    )
    if (
        not np.issubdtype(arrays["armies"].dtype, np.integer)
        or any(arrays[name].dtype != np.dtype(bool) for name in bool_fields)
        or not np.issubdtype(arrays["general_positions"].dtype, np.integer)
        or not np.issubdtype(arrays["grid_dims"].dtype, np.integer)
    ):
        raise AllShapeRuntimeError("production board padded state dtype changed")
    active = np.zeros((21, 21), dtype=bool)
    active[:height, :width] = True
    padding = ~active
    ownership = arrays["ownership"]
    occupied = np.any(ownership, axis=0)
    positions = arrays["general_positions"]
    if (
        np.any(arrays["armies"][padding] != 0)
        or np.any(ownership[:, padding])
        or np.any(arrays["ownership_neutral"][padding])
        or np.any(arrays["generals"][padding])
        or np.any(arrays["castles"])
        or not np.all(arrays["mountains"][padding])
        or np.any(arrays["passable"][padding])
        or not np.array_equal(arrays["passable"], ~arrays["mountains"])
        or np.any(np.sum(ownership.astype(np.int8), axis=0) > 1)
        or not np.array_equal(
            arrays["ownership_neutral"], arrays["passable"] & ~occupied
        )
        or int(np.sum(arrays["generals"])) != 2
    ):
        raise AllShapeRuntimeError("production board padding/ownership invariant changed")
    expected_generals = np.zeros((21, 21), dtype=bool)
    expected_ownership = np.zeros((2, 21, 21), dtype=bool)
    for seat in (0, 1):
        row, col = (int(value) for value in positions[seat])
        if not (0 <= row < height and 0 <= col < width):
            raise AllShapeRuntimeError("production board general left active rectangle")
        expected_generals[row, col] = True
        expected_ownership[seat, row, col] = True
    expected_armies = expected_generals.astype(arrays["armies"].dtype)
    if (
        not np.array_equal(arrays["generals"], expected_generals)
        or not np.array_equal(ownership, expected_ownership)
        or not np.array_equal(arrays["armies"], expected_armies)
        or np.any(arrays["mountains"] & arrays["generals"])
    ):
        raise AllShapeRuntimeError("production board turn-zero semantic state changed")


def _authenticate_production_group_boards(
    manifest: Mapping[str, Any],
    group_states: Mapping[int, Any],
    group_records: Mapping[int, Mapping[str, Any]],
) -> tuple[dict[str, Any], Mapping[int, Any], Mapping[int, Mapping[str, Any]]]:
    """Bind every dense production group to one exact authenticated pool board."""

    if not isinstance(group_states, Mapping) or not isinstance(group_records, Mapping):
        raise AllShapeRuntimeError("production boards require state/record mappings")
    expected_indices = set(range(len(manifest["groups"])))
    if set(group_states) != expected_indices or set(group_records) != expected_indices:
        raise AllShapeRuntimeError("production boards do not cover every exact group")
    seen_digests: set[str] = set()
    seen_candidates: set[tuple[str, int]] = set()
    checked_states: dict[int, Any] = {}
    checked_records: dict[int, Mapping[str, Any]] = {}
    authenticated = []
    for index, group in enumerate(manifest["groups"]):
        state = group_states[index]
        record = group_records[index]
        dims = _group_grid_dims_validated(manifest, index)
        if not isinstance(record, Mapping) or set(record) != _PRODUCTION_BOARD_RECORD_FIELDS:
            raise AllShapeRuntimeError("production board record ABI changed")
        candidate = record.get("board_candidate_index")
        digest = record.get("board_canonical_sha256")
        state_sha256 = record.get("board_state_sha256")
        _require_sha256(digest, "production board canonical identity")
        _require_sha256(state_sha256, "production board state identity")
        if (
            type(candidate) is not int
            or candidate < 0
            or candidate % len(ALL_GRID_DIMS) != group["board_slot"] % len(ALL_GRID_DIMS)
            or record.get("assignment_group_index") != index
            or record.get("global_pool_slot") != index
            or record.get("assignment_manifest_sha256") != manifest["manifest_sha256"]
            or record.get("root_id") != group["root_id"]
            or record.get("root_index") != group["root_index"]
            or record.get("board_namespace") != group["board_namespace"]
            or record.get("board_slot") != group["board_slot"]
            or record.get("sticky_identity_sha256")
            != group["sticky_identity_sha256"]
            or tuple(record.get("grid_dims", ())) != dims
            or record.get("split") != "train"
            or record.get("board_source") != "frozen-production-board-pool"
        ):
            raise AllShapeRuntimeError("production board record left its assignment")
        _validate_padded_production_initial_state(state, dims)
        if (
            R.game_state_sha256(state) != state_sha256
            or CP._board_digest(state) != digest
            or CF.split_for_board(digest) != "train"
            or digest in seen_digests
            or (group["root_id"], candidate) in seen_candidates
        ):
            raise AllShapeRuntimeError("production board state/digest identity changed")
        seen_digests.add(digest)
        seen_candidates.add((group["root_id"], candidate))
        checked_states[index] = state
        frozen_record = _freeze_json(copy.deepcopy(dict(record)))
        checked_records[index] = frozen_record
        authenticated.append(_thaw_json(frozen_record))
    payload = {
        "assignment_manifest_sha256": manifest["manifest_sha256"],
        "board_count": len(authenticated),
        "board_digest_root": CF.board_digest_root(tuple(
            record["board_canonical_sha256"] for record in authenticated
        )),
        "global_pool_slots_dense": True,
        "production_admission_claimed": False,
        "records": authenticated,
    }
    return (
        {**payload, "board_set_sha256": identity_sha256(payload)},
        MappingProxyType(checked_states),
        MappingProxyType(checked_records),
    )


class AllShapeExecutionContext:
    """One authenticated assignment/board/dispatcher lifetime for all waves."""

    def __init__(self, *args: Any, **kwargs: Any):
        raise AllShapeRuntimeError("use the authenticated execution-context factory")

    @classmethod
    def for_dimension_gate(
        cls,
        registry: SerializedShapeDispatcherRegistry,
        plan: Mapping[str, Any],
        *,
        repository: str | Path,
        boards: R.MaterializedBoards,
        cpu_device: Any,
    ) -> "AllShapeExecutionContext":
        if (
            not isinstance(registry, SerializedShapeDispatcherRegistry)
            or not registry.rehearsal_authenticated
        ):
            raise AllShapeRuntimeError("execution context requires authenticated parent registry")
        validate_allshape_plan(plan, repository=repository)
        try:
            expected_parent = B.parent_identity(Path(repository).resolve())
        except B.ParentRolloutBenchmarkError as error:
            raise AllShapeRuntimeError("live frozen parent identity changed") from error
        parent_summary = registry.parent_authentication
        if (
            parent_summary is None
            or any(parent_summary.get(key) != value for key, value in expected_parent.items())
            or parent_summary.get("checkpoint_step") != 32_768
            or parent_summary.get("device_kind") != "NVIDIA GeForce RTX 3090"
        ):
            raise AllShapeRuntimeError("registry parent/checkpoint/device provenance changed")
        if (
            plan["assignment_namespace"] != "dimension-bound-rehearsal-gate"
            or plan["representative"] is not True
        ):
            raise AllShapeRuntimeError("dimension-gate context received a bulk plan")
        plan_copy = copy.deepcopy(dict(plan))
        assignment_copy = copy.deepcopy(dict(plan["dimension_gate_manifest"]))
        if assignment_copy["manifest_sha256"] != plan_copy["assignment_manifest_sha256"]:
            raise AllShapeRuntimeError("execution assignment/plan identity changed")
        board_auth, group_states, group_records = _authenticate_dimension_gate_boards(
            assignment_copy, boards, cpu_device=cpu_device
        )
        context_payload = {
            "assignment_manifest_sha256": assignment_copy["manifest_sha256"],
            "assignment_namespace": plan_copy["assignment_namespace"],
            "board_authentication": board_auth,
            "parent_authentication": dict(registry.parent_authentication),
            "plan_sha256": plan_copy["plan_sha256"],
            "registry_contract_sha256": DYNAMIC_CONTRACT_SHA256,
            "source_production_manifest_sha256": plan_copy[
                "source_production_manifest_sha256"
            ],
        }
        self = object.__new__(cls)
        self.registry = registry
        self._plan = _freeze_json(plan_copy)
        self._assignment = _freeze_json(assignment_copy)
        self._group_states = group_states
        self._group_records = group_records
        self._token = object()
        self.context_sha256 = identity_sha256(context_payload)
        self.authentication = _freeze_json(
            {**context_payload, "context_sha256": self.context_sha256}
        )
        return self

    @classmethod
    def for_production_manifest(
        cls,
        registry: SerializedShapeDispatcherRegistry,
        plan: Mapping[str, Any],
        *,
        repository: str | Path,
        group_states: Mapping[int, Any],
        group_records: Mapping[int, Mapping[str, Any]],
    ) -> "AllShapeExecutionContext":
        """Authenticate a complete frozen production plan and dense board set."""

        if (
            not isinstance(registry, SerializedShapeDispatcherRegistry)
            or not registry.rehearsal_authenticated
        ):
            raise AllShapeRuntimeError("execution context requires authenticated parent registry")
        validate_allshape_plan(plan, repository=repository)
        try:
            expected_parent = B.parent_identity(Path(repository).resolve())
        except B.ParentRolloutBenchmarkError as error:
            raise AllShapeRuntimeError("live frozen parent identity changed") from error
        parent_summary = registry.parent_authentication
        if (
            parent_summary is None
            or any(parent_summary.get(key) != value for key, value in expected_parent.items())
            or parent_summary.get("checkpoint_step") != 32_768
            or parent_summary.get("device_kind") != "NVIDIA GeForce RTX 3090"
        ):
            raise AllShapeRuntimeError("registry parent/checkpoint/device provenance changed")
        if (
            plan["assignment_namespace"] != "frozen-production-manifest"
            or plan["representative"] is not False
            or plan["target_actor_turns"] not in O.SUPPORTED_TARGETS
        ):
            raise AllShapeRuntimeError("production context received a representative plan")
        plan_copy = copy.deepcopy(dict(plan))
        assignment_copy = copy.deepcopy(
            dict(_assignment_for_plan(plan_copy, repository))
        )
        if (
            assignment_copy["manifest_sha256"]
            != plan_copy["assignment_manifest_sha256"]
            or assignment_copy["manifest_sha256"]
            != plan_copy["source_production_manifest_sha256"]
        ):
            raise AllShapeRuntimeError("execution assignment/plan identity changed")
        board_auth, checked_states, checked_records = (
            _authenticate_production_group_boards(
                assignment_copy, group_states, group_records
            )
        )
        context_payload = {
            "assignment_manifest_sha256": assignment_copy["manifest_sha256"],
            "assignment_namespace": plan_copy["assignment_namespace"],
            "board_authentication": board_auth,
            "parent_authentication": dict(registry.parent_authentication),
            "pilot_trace_capture_only": True,
            "plan_sha256": plan_copy["plan_sha256"],
            "production_admission_claimed": False,
            "registry_contract_sha256": DYNAMIC_CONTRACT_SHA256,
            "source_production_manifest_sha256": plan_copy[
                "source_production_manifest_sha256"
            ],
        }
        self = object.__new__(cls)
        self.registry = registry
        self._plan = _freeze_json(plan_copy)
        self._assignment = _freeze_json(assignment_copy)
        self._group_states = checked_states
        self._group_records = checked_records
        self._token = object()
        self.context_sha256 = identity_sha256(context_payload)
        self.authentication = _freeze_json(
            {**context_payload, "context_sha256": self.context_sha256}
        )
        return self

    @property
    def plan_sha256(self) -> str:
        return self._plan["plan_sha256"]

    @property
    def assignment_manifest_sha256(self) -> str:
        return self._assignment["manifest_sha256"]

    def _wave(self, wave_ordinal: int) -> Mapping[str, Any]:
        if type(wave_ordinal) is not int or not 1 <= wave_ordinal <= len(self._plan["waves"]):
            raise AllShapeRuntimeError("execution wave ordinal is outside the plan")
        wave = self._plan["waves"][wave_ordinal - 1]
        if wave["wave_ordinal"] != wave_ordinal:
            raise AllShapeRuntimeError("execution wave assignment hash changed")
        return wave

    def bind_wave(self, wave_ordinal: int) -> "WaveBoardBinding":
        """Bind one wave in O(groups-in-wave) after one-time board authentication."""

        wave = self._wave(wave_ordinal)
        lanes = lane_identities_for_wave(self._assignment, wave)
        dims = _grid_dims(wave["grid_dims"])
        states: dict[EpisodeLaneIdentity, Any] = {}
        raw_records = []
        for lane in lanes:
            index = lane.assignment_group_index
            state = self._group_states[index]
            base = self._group_records[index]
            if tuple(base["grid_dims"]) != dims:
                raise AllShapeRuntimeError("cached board/wave dimension changed")
            states[lane] = state
            raw_records.append(
                {
                    **_thaw_json(base),
                    "lane": lane.payload(),
                    "lane_identity_sha256": lane.identity_sha256,
                }
            )
        binding_payload = {
            "assignment_manifest_sha256": self.assignment_manifest_sha256,
            "context_sha256": self.context_sha256,
            "plan_sha256": self.plan_sha256,
            "records": raw_records,
            "wave_sha256": wave["wave_sha256"],
        }
        binding = WaveBoardBinding(
            states=MappingProxyType(states),
            records=tuple(_freeze_json(record) for record in raw_records),
            assignment_manifest_sha256=self.assignment_manifest_sha256,
            binding_sha256=identity_sha256(binding_payload),
            context_sha256=self.context_sha256,
            plan_sha256=self.plan_sha256,
            wave_sha256=wave["wave_sha256"],
            _context_token=self._token,
        )
        binding.validate(self, lanes, dims, wave["wave_sha256"])
        return binding


@dataclass(frozen=True)
class WaveBoardBinding:
    states: Mapping[EpisodeLaneIdentity, Any]
    records: tuple[Mapping[str, Any], ...]
    assignment_manifest_sha256: str
    binding_sha256: str
    context_sha256: str
    plan_sha256: str
    wave_sha256: str
    _context_token: Any

    def validate(
        self,
        context: AllShapeExecutionContext,
        lanes: Sequence[EpisodeLaneIdentity],
        grid_dims: tuple[int, int],
        wave_sha256: str,
    ) -> None:
        if (
            not isinstance(context, AllShapeExecutionContext)
            or self._context_token is not context._token
            or self.context_sha256 != context.context_sha256
            or self.plan_sha256 != context.plan_sha256
            or self.assignment_manifest_sha256
            != context.assignment_manifest_sha256
            or self.wave_sha256 != wave_sha256
            or set(self.states) != set(lanes)
            or len(self.records) != len(lanes)
        ):
            raise AllShapeRuntimeError("wave board binding does not cover exact lanes")
        expected_records = []
        by_identity = {record["lane_identity_sha256"]: record for record in self.records}
        for lane in lanes:
            state = self.states[lane]
            record = by_identity.get(lane.identity_sha256)
            if (
                not isinstance(state, R.GameState)
                or record is None
                or _thaw_json(record.get("lane")) != lane.payload()
                or tuple(record.get("grid_dims", ())) != grid_dims
                or record.get("board_state_sha256") != R.game_state_sha256(state)
                or record.get("board_canonical_sha256") != CP._board_digest(state)
                or tuple(int(value) for value in np.asarray(state.grid_dims)) != grid_dims
                or int(state.time) != 0
                or int(state.winner) != -1
            ):
                raise AllShapeRuntimeError("wave board record/state identity changed")
            expected_records.append(_thaw_json(record))
        payload = {
            "assignment_manifest_sha256": self.assignment_manifest_sha256,
            "context_sha256": self.context_sha256,
            "plan_sha256": self.plan_sha256,
            "records": expected_records,
            "wave_sha256": self.wave_sha256,
        }
        if self.binding_sha256 != identity_sha256(payload):
            raise AllShapeRuntimeError("wave board binding hash changed")
        grouped: dict[int, set[str]] = {}
        for record in expected_records:
            grouped.setdefault(record["lane"]["assignment_group_index"], set()).add(
                record["board_state_sha256"]
            )
        if any(len(values) != 1 for values in grouped.values()):
            raise AllShapeRuntimeError("matched members do not share one bound board")


def bind_wave_boards(
    context: AllShapeExecutionContext, *, wave_ordinal: int
) -> WaveBoardBinding:
    if not isinstance(context, AllShapeExecutionContext):
        raise AllShapeRuntimeError("wave boards require authenticated execution context")
    return context.bind_wave(wave_ordinal)


_OUTCOME_FIELDS = {
    "action_authority_sha256",
    "is_done",
    "joint_action_sha256",
    "ledger_record_sha256",
    "next_state_sha256",
    "pre_state_sha256",
    "winner",
}


def _native_public_frame(
    state: Any,
    seat: int,
    grid_dims: tuple[int, int],
    cpu_device: Any,
) -> W.WireFrame:
    if (
        not isinstance(state, R.GameState)
        or seat not in (0, 1)
        or tuple(int(value) for value in np.asarray(state.grid_dims)) != grid_dims
    ):
        raise AllShapeRuntimeError("native public frame state/seat changed")
    with jax.default_device(cpu_device):
        encoded = W.encode_wire(R.game.get_observation(state, seat))
        frame = A.normalize_public_frame(encoded, grid_dims)
        jax.block_until_ready(frame.turn)
    return _validate_native_frame(frame, grid_dims)


@dataclass(frozen=True)
class EngineJointAction:
    lane: EpisodeLaneIdentity
    actions: tuple[
        tuple[int, int, int, int, int], tuple[int, int, int, int, int]
    ]
    prepared_sha256: str | None = None
    action_authority_sha256: str | None = None
    _authority: Any = None


@dataclass(frozen=True)
class BoundExternalSession:
    lane: EpisodeLaneIdentity
    seat: int
    policy_id: str
    seed: int
    session_binding_sha256: str
    _authority: Any


@dataclass(frozen=True)
class ExternalActionReceipt:
    action: tuple[int, int, int, int, int]
    frame_sha256: str
    lane: EpisodeLaneIdentity
    policy_id: str
    receipt_sha256: str
    seat: int
    session_binding_sha256: str
    _authority: Any


def _external_session_binding_payload(
    context_sha256: str,
    wave_sha256: str,
    lane: EpisodeLaneIdentity,
    seat: int,
    policy_id: str,
    seed: int,
) -> dict[str, Any]:
    return {
        "context_sha256": context_sha256,
        "lane_identity_sha256": lane.identity_sha256,
        "policy_id": policy_id,
        "seat": seat,
        "seed": seed,
        "wave_sha256": wave_sha256,
    }


@dataclass(frozen=True)
class EngineDerivedLaneResult:
    lane: EpisodeLaneIdentity
    next_state: Any
    outcome: Mapping[str, Any]
    final_parent_frames: Mapping[int, W.WireFrame]
    build_eligible: tuple[bool, bool] | None = None
    legal_build_counts: tuple[int, int] | None = None


def _pad_game_state_for_trace(
    state: Any, *, cpu_device: Any
) -> tuple[R.GameState, tuple[int, int]]:
    if not isinstance(state, R.GameState) or getattr(cpu_device, "platform", None) != "cpu":
        raise AllShapeRuntimeError("transition trace requires an exact CPU GameState")
    shape = tuple(np.asarray(jax.device_get(state.armies)).shape)
    dims = tuple(int(value) for value in np.asarray(jax.device_get(state.grid_dims)))
    if shape not in (dims, (21, 21)) or dims not in ALL_GRID_DIMS:
        raise AllShapeRuntimeError("transition trace GameState shape changed")
    if shape == (21, 21):
        return state, shape
    height, width = shape
    padding = ((0, 21 - height), (0, 21 - width))
    with jax.default_device(cpu_device):
        padded = state._replace(
            armies=jnp.pad(state.armies, padding, constant_values=0),
            ownership=jnp.pad(
                state.ownership, ((0, 0), *padding), constant_values=False
            ),
            ownership_neutral=jnp.pad(
                state.ownership_neutral, padding, constant_values=False
            ),
            generals=jnp.pad(state.generals, padding, constant_values=False),
            castles=jnp.pad(state.castles, padding, constant_values=False),
            mountains=jnp.pad(state.mountains, padding, constant_values=True),
            passable=jnp.pad(state.passable, padding, constant_values=False),
        )
        jax.block_until_ready(padded.armies)
    return padded, shape


def _trace_native_state(
    state: R.GameState, engine_state_grid_shape: tuple[int, int]
) -> R.GameState:
    if engine_state_grid_shape == (21, 21):
        return state
    height, width = engine_state_grid_shape
    key = (id(state), engine_state_grid_shape)
    entry = _TRACE_NATIVE_STATE_MEMO.get(key)
    if entry is not None:
        refs, native = entry
        if len(refs) == len(state) and all(
            ref() is leaf for ref, leaf in zip(refs, state)
        ):
            return native
    native = state._replace(
        armies=state.armies[:height, :width],
        ownership=state.ownership[:, :height, :width],
        ownership_neutral=state.ownership_neutral[:height, :width],
        generals=state.generals[:height, :width],
        castles=state.castles[:height, :width],
        mountains=state.mountains[:height, :width],
        passable=state.passable[:height, :width],
    )
    try:
        refs = tuple(weakref.ref(leaf) for leaf in state)
    except TypeError:
        return native
    if len(_TRACE_NATIVE_STATE_MEMO) >= _TRACE_NATIVE_STATE_MEMO_LIMIT:
        _prune_identity_cache(
            _TRACE_NATIVE_STATE_MEMO, _TRACE_NATIVE_STATE_MEMO_LIMIT
        )
    _TRACE_NATIVE_STATE_MEMO[key] = (refs, native)
    return native


@dataclass(frozen=True)
class EngineTransitionTrace:
    lane: EpisodeLaneIdentity
    turn: int
    grid_dims: tuple[int, int]
    engine_state_grid_shape: tuple[int, int]
    pre_state: R.GameState
    public_frames: tuple[W.WireFrame, W.WireFrame]
    actions: tuple[
        tuple[int, int, int, int, int], tuple[int, int, int, int, int]
    ]
    build_eligible: tuple[bool, bool]
    legal_build_counts: tuple[int, int]
    next_state: R.GameState
    outcome: Mapping[str, Any]
    prepared_sha256: str
    transition_sha256: str
    _authority: Any


def _engine_transition_trace_payload(record: EngineTransitionTrace) -> dict[str, Any]:
    return {
        "actions": [list(action) for action in record.actions],
        "build_eligible": list(record.build_eligible),
        "engine_state_grid_shape": list(record.engine_state_grid_shape),
        "grid_dims": list(record.grid_dims),
        "lane": record.lane.payload(),
        "lane_identity_sha256": record.lane.identity_sha256,
        "legal_build_counts": list(record.legal_build_counts),
        "next_state_padded_sha256": _game_state_sha256(record.next_state),
        "outcome": _thaw_json(record.outcome),
        "pre_state_padded_sha256": _game_state_sha256(record.pre_state),
        "prepared_sha256": record.prepared_sha256,
        "public_frame_sha256": [
            _native_frame_sha256(frame) for frame in record.public_frames
        ],
        "turn": record.turn,
    }


def validate_engine_transition_trace(
    record: EngineTransitionTrace,
) -> EngineTransitionTrace:
    """Validate one coordinator-minted, padded, non-admission trace record."""

    if (
        type(record) is not EngineTransitionTrace
        or record._authority is not _TRANSITION_TRACE_AUTHORITY
        or not isinstance(record.lane, EpisodeLaneIdentity)
        or type(record.turn) is not int
        or record.turn < 1
        or record.grid_dims not in ALL_GRID_DIMS
        or record.engine_state_grid_shape not in (
            record.grid_dims,
            (21, 21),
        )
        or not isinstance(record.pre_state, R.GameState)
        or not isinstance(record.next_state, R.GameState)
        or type(record.public_frames) is not tuple
        or len(record.public_frames) != 2
        or type(record.actions) is not tuple
        or len(record.actions) != 2
        or type(record.build_eligible) is not tuple
        or len(record.build_eligible) != 2
        or any(type(value) is not bool for value in record.build_eligible)
        or type(record.legal_build_counts) is not tuple
        or len(record.legal_build_counts) != 2
        or any(type(value) is not int or value < 0 for value in record.legal_build_counts)
        or not isinstance(record.outcome, Mapping)
        or set(record.outcome) != _OUTCOME_FIELDS
    ):
        raise AllShapeRuntimeError("transition trace ABI changed")
    _require_sha256(record.prepared_sha256, "transition prepared round")
    _require_sha256(record.transition_sha256, "transition trace")
    height, width = record.grid_dims
    padding = np.ones((21, 21), dtype=bool)
    padding[:height, :width] = False
    for state in (record.pre_state, record.next_state):
        arrays = {
            name: np.asarray(jax.device_get(getattr(state, name)))
            for name in R.GameState._fields
        }
        if (
            arrays["armies"].shape != (21, 21)
            or arrays["ownership"].shape != (2, 21, 21)
            or any(
                arrays[name].shape != (21, 21)
                for name in (
                    "ownership_neutral", "generals", "castles", "mountains", "passable"
                )
            )
            or tuple(int(value) for value in arrays["grid_dims"]) != record.grid_dims
            or np.any(arrays["armies"][padding] != 0)
            or np.any(arrays["ownership"][:, padding])
            or np.any(arrays["ownership_neutral"][padding])
            or np.any(arrays["generals"][padding])
            or np.any(arrays["castles"][padding])
            or not np.all(arrays["mountains"][padding])
            or np.any(arrays["passable"][padding])
        ):
            raise AllShapeRuntimeError("transition trace padded state changed")
    native_pre = _trace_native_state(record.pre_state, record.engine_state_grid_shape)
    native_next = _trace_native_state(record.next_state, record.engine_state_grid_shape)
    if (
        _game_state_sha256(native_pre) != record.outcome["pre_state_sha256"]
        or _game_state_sha256(native_next) != record.outcome["next_state_sha256"]
        or int(np.asarray(native_pre.time)) != record.turn - 1
        or int(np.asarray(native_next.time)) != record.turn
        or int(np.asarray(native_next.winner)) != record.outcome["winner"]
    ):
        raise AllShapeRuntimeError("transition trace native state binding changed")
    for frame in record.public_frames:
        _validate_native_frame(frame, record.grid_dims)
        if int(np.asarray(jax.device_get(frame.turn))) != record.turn - 1:
            raise AllShapeRuntimeError("transition trace public-frame turn changed")
    for action in record.actions:
        if (
            type(action) is not tuple
            or len(action) != 5
            or any(type(value) is not int for value in action)
            or not R._canonical_action_payload(action, record.grid_dims)
        ):
            raise AllShapeRuntimeError("transition trace action ABI changed")
    if R.joint_action_sha256(record.actions) != record.outcome["joint_action_sha256"]:
        raise AllShapeRuntimeError("transition trace joint action changed")
    ledger_payload = {
        "action_authority_sha256": record.outcome["action_authority_sha256"],
        "actions": [list(value) for value in record.actions],
        "build_eligible": list(record.build_eligible),
        "is_done": record.outcome["is_done"],
        "joint_action_sha256": record.outcome["joint_action_sha256"],
        "lane_identity_sha256": record.lane.identity_sha256,
        "legal_build_options": list(record.legal_build_counts),
        "logical_turn": record.turn,
        "next_state_sha256": record.outcome["next_state_sha256"],
        "policies_by_seat": list(record.lane.policies_by_seat),
        "pre_state_sha256": record.outcome["pre_state_sha256"],
        "winner": record.outcome["winner"],
    }
    if (
        identity_sha256(ledger_payload) != record.outcome["ledger_record_sha256"]
        or identity_sha256(_engine_transition_trace_payload(record))
        != record.transition_sha256
    ):
        raise AllShapeRuntimeError("transition trace ledger/digest changed")
    return record


def derive_engine_lane_result(
    turn: EngineJointAction,
    *,
    pre_state: Any,
    logical_turn: int,
    max_turns: int,
    parent_slots: Sequence[ParentSlotIdentity],
    parent_actions: Mapping[
        ParentSlotIdentity, tuple[int, int, int, int, int]
    ],
    cpu_device: Any,
) -> EngineDerivedLaneResult:
    """Derive every replay/ledger identity from the authoritative engine path."""

    if (
        type(turn) is not EngineJointAction
        or not isinstance(turn.lane, EpisodeLaneIdentity)
        or not isinstance(pre_state, R.GameState)
        or getattr(cpu_device, "platform", None) != "cpu"
        or type(logical_turn) is not int
        or not 1 <= logical_turn <= max_turns <= P.EPISODE_HORIZON
        or type(turn.actions) is not tuple
        or len(turn.actions) != 2
    ):
        raise AllShapeRuntimeError("engine-derived lane input ABI changed")
    if (turn.prepared_sha256 is None) != (turn.action_authority_sha256 is None):
        raise AllShapeRuntimeError("engine joint-action authority is partial")
    if turn.action_authority_sha256 is not None:
        _require_sha256(turn.prepared_sha256, "prepared engine round")
        _require_sha256(turn.action_authority_sha256, "joint action authority")
    dims = tuple(int(value) for value in np.asarray(pre_state.grid_dims))
    if dims not in ALL_GRID_DIMS or int(pre_state.winner) >= 0:
        raise AllShapeRuntimeError("engine turn started outside an active competition state")
    actions = []
    for seat, value in enumerate(turn.actions):
        if (
            type(value) is not tuple
            or len(value) != 5
            or any(type(item) is not int for item in value)
            or not R._canonical_action_payload(value, dims)
            or not R.action_is_legal(pre_state, seat, value)
        ):
            raise AllShapeRuntimeError("engine joint action is noncanonical or illegal")
        actions.append(value)
    lane_parent_slots = tuple(
        slot for slot in parent_slots if slot.lane_key == turn.lane.key
    )
    expected_parent = {
        slot: parent_actions[slot]
        for slot in lane_parent_slots
        if slot in parent_actions
    }
    if set(expected_parent) != set(lane_parent_slots) or any(
        actions[slot.seat] != expected_parent[slot] for slot in lane_parent_slots
    ):
        raise AllShapeRuntimeError("LG45 parent action does not occupy its bound seat")
    with jax.default_device(cpu_device):
        counts = R._build_counts(pre_state)
        next_state, info = R._exact_step(
            pre_state, jnp.asarray(actions, dtype=jnp.int32)
        )
        jax.block_until_ready((counts, next_state, info))
    host_counts = np.asarray(jax.device_get(counts))
    if host_counts.shape != (2, 2) or np.dtype(host_counts.dtype) != np.dtype(np.int32):
        raise AllShapeRuntimeError("authoritative build ledger ABI changed")
    is_done = bool(np.asarray(info.is_done))
    winner = int(np.asarray(info.winner))
    next_dims = tuple(int(value) for value in np.asarray(next_state.grid_dims))
    pre_time = int(np.asarray(pre_state.time))
    next_time = int(np.asarray(next_state.time))
    next_winner = int(np.asarray(next_state.winner))
    if (
        next_dims != dims
        or next_time != pre_time + 1
        or next_time != logical_turn
        or winner != next_winner
        or winner not in (-1, 0, 1)
        or (not is_done and winner != -1)
    ):
        raise AllShapeRuntimeError("authoritative transition done/winner pair changed")
    pre_sha256 = _game_state_sha256(pre_state)
    next_sha256 = _game_state_sha256(next_state)
    joint_sha256 = R.joint_action_sha256(tuple(actions))
    ledger_payload = {
        "action_authority_sha256": turn.action_authority_sha256,
        "actions": [list(value) for value in actions],
        "build_eligible": [bool(value) for value in host_counts[:, 0]],
        "is_done": is_done,
        "joint_action_sha256": joint_sha256,
        "lane_identity_sha256": turn.lane.identity_sha256,
        "legal_build_options": [int(value) for value in host_counts[:, 1]],
        "logical_turn": logical_turn,
        "next_state_sha256": next_sha256,
        "policies_by_seat": list(turn.lane.policies_by_seat),
        "pre_state_sha256": pre_sha256,
        "winner": winner,
    }
    outcome = {
        "action_authority_sha256": turn.action_authority_sha256,
        "is_done": is_done,
        "joint_action_sha256": joint_sha256,
        "ledger_record_sha256": identity_sha256(ledger_payload),
        "next_state_sha256": next_sha256,
        "pre_state_sha256": pre_sha256,
        "winner": winner,
    }
    stopping = is_done or logical_turn == max_turns
    final_frames = {}
    if stopping:
        for slot in lane_parent_slots:
            final_frames[slot.seat] = _native_public_frame(
                next_state, slot.seat, dims, cpu_device
            )
    return EngineDerivedLaneResult(
        lane=turn.lane,
        next_state=next_state,
        outcome=outcome,
        final_parent_frames=final_frames,
        build_eligible=tuple(bool(value) for value in host_counts[:, 0]),
        legal_build_counts=tuple(int(value) for value in host_counts[:, 1]),
    )


def _derive_engine_lane_job(
    turn: EngineJointAction,
    pre_state: Any,
    logical_turn: int,
    max_turns: int,
    parent_slots: Sequence[ParentSlotIdentity],
    parent_actions: Mapping[ParentSlotIdentity, tuple[int, int, int, int, int]],
    cpu_device: Any,
) -> EngineDerivedLaneResult:
    return derive_engine_lane_result(
        turn,
        pre_state=pre_state,
        logical_turn=logical_turn,
        max_turns=max_turns,
        parent_slots=parent_slots,
        parent_actions=parent_actions,
        cpu_device=cpu_device,
    )


def _native_frame_sha256(frame: W.WireFrame) -> str:
    return CF.array_payload_sha256(
        {
            field: np.asarray(jax.device_get(getattr(frame, field)))
            for field in (*_GRID_FIELDS, *_SCALAR_FIELDS)
        }
    )


@dataclass(frozen=True)
class PreparedEngineRound:
    active_lanes: tuple[EpisodeLaneIdentity, ...]
    frames: Mapping[
        EpisodeLaneIdentity, tuple[W.WireFrame, W.WireFrame]
    ]
    pre_state_sha256: Mapping[EpisodeLaneIdentity, str]
    prepared_sha256: str
    round_ordinal: int
    _authority: Any


class CompleteEpisodeWave:
    """Authoritative per-lane lifecycle; a wave ends only after every lane stops."""

    def __init__(
        self,
        context: AllShapeExecutionContext,
        *,
        wave_ordinal: int,
        max_turns: int,
        execution_role: str,
        capture_transitions: bool = False,
    ):
        if (
            not isinstance(context, AllShapeExecutionContext)
            or type(max_turns) is not int
            or not 1 <= max_turns <= P.EPISODE_HORIZON
            or execution_role not in ("primary", "replay")
            or type(capture_transitions) is not bool
        ):
            raise AllShapeRuntimeError("episode horizon is outside the frozen bound")
        self.context = context
        self.execution_role = execution_role
        self.execution_instance_nonce = secrets.token_hex(32)
        self.parent = ShapeParentWave(context, wave_ordinal=wave_ordinal)
        self.lanes = lane_identities_for_wave(self.parent.assignment, self.parent.wave)
        board_binding = context.bind_wave(wave_ordinal)
        board_binding.validate(
            context,
            self.lanes,
            self.parent.grid_dims,
            self.parent.wave["wave_sha256"],
        )
        self.board_binding = board_binding
        self._states = MappingProxyType(dict(board_binding.states))
        self.max_turns = max_turns
        self._turns = {lane: 0 for lane in self.lanes}
        self._done: dict[EpisodeLaneIdentity, dict[str, Any]] = {}
        self.rounds = 0
        self.logical_actor_turns = 0
        self.ledger_records = 0
        self._parent_acted = False
        self._prepared: PreparedEngineRound | None = None
        self._parent_actions: dict[
            ParentSlotIdentity, tuple[int, int, int, int, int]
        ] = {}
        self._authorized_turns: Mapping[
            EpisodeLaneIdentity, EngineJointAction
        ] | None = None
        self._receipt_lock = threading.Lock()
        self._external_bindings: Mapping[
            tuple[EpisodeLaneIdentity, int], BoundExternalSession
        ] | None = None
        self._pending_receipts: dict[
            tuple[EpisodeLaneIdentity, int], ExternalActionReceipt
        ] = {}
        self._external_session_authority = object()
        self._commit_authority = object()
        self._poisoned = False
        self._poison_reason: str | None = None
        self._capture_transitions = capture_transitions
        self._transition_trace: list[EngineTransitionTrace] = []
        self._ledger_digest = hashlib.sha256(
            b"lg45-allshape-active-before-ledger\0"
            + bytes.fromhex(self.parent.wave["wave_sha256"])
        ).hexdigest()

    @property
    def active_lanes(self) -> tuple[EpisodeLaneIdentity, ...]:
        return tuple(lane for lane in self.lanes if lane not in self._done)

    @property
    def states(self) -> Mapping[EpisodeLaneIdentity, Any]:
        return self._states

    @property
    def done(self) -> Mapping[EpisodeLaneIdentity, Mapping[str, Any]]:
        return MappingProxyType(
            {lane: _freeze_json(record) for lane, record in self._done.items()}
        )

    @property
    def transition_trace(self) -> tuple[EngineTransitionTrace, ...]:
        """Expose trace data only after one clean, complete opted-in execution."""

        self._require_usable()
        if not self._capture_transitions:
            raise AllShapeRuntimeError("transition trace capture was disabled")
        if (
            self.active_lanes
            or self._prepared is not None
            or self._authorized_turns is not None
            or self._parent_acted
            or len(self._transition_trace) != self.ledger_records
        ):
            raise AllShapeRuntimeError("transition trace is unavailable before clean completion")
        if any(
            type(record) is not EngineTransitionTrace
            or record._authority is not _TRANSITION_TRACE_AUTHORITY
            for record in self._transition_trace
        ):
            raise AllShapeRuntimeError("transition trace authority changed")
        return tuple(self._transition_trace)

    def _require_usable(self) -> None:
        if self._poisoned:
            raise AllShapeRuntimeError("episode wave was poisoned by a prior failure")

    def poison(self, reason: str) -> None:
        if type(reason) is not str or not reason:
            raise AllShapeRuntimeError("poison reason is empty")
        if not self._poisoned:
            self._poisoned = True
            self._poison_reason = reason
        self._prepared = None
        self._authorized_turns = None
        self._transition_trace.clear()
        with self._receipt_lock:
            self._pending_receipts.clear()

    def prepare_engine_round(
        self,
        *,
        cpu_device: Any,
        executor: ThreadPoolExecutor | None = None,
        task_tracker: R.HostTaskTracker | None = None,
    ) -> PreparedEngineRound:
        self._require_usable()
        active_before = self.active_lanes
        if not active_before or self._prepared is not None or self._parent_acted:
            raise AllShapeRuntimeError("public-frame round is complete or duplicated")
        if (executor is None) != (task_tracker is None):
            raise AllShapeRuntimeError("frame executor/tracker must be supplied together")
        with self._receipt_lock:
            if self._pending_receipts:
                raise AllShapeRuntimeError("prior external receipts were not consumed")
        arguments = {
            lane: (lane, self._states[lane], self.parent.grid_dims, cpu_device)
            for lane in active_before
        }
        try:
            if executor is None:
                results = [
                    _native_frames_for_lane_job(*arguments[lane])
                    for lane in active_before
                ]
            else:
                if getattr(executor, "_max_workers", None) != CPU_WORKERS:
                    raise AllShapeRuntimeError("public frames require shared W24 executor")
                futures = _submit_allshape_tracked(
                    executor,
                    task_tracker,
                    ((_native_frames_for_lane_job, arguments[lane]) for lane in active_before),
                )
                results = R._resolve_all(futures)
        except BaseException:
            self.poison("public-frame-preparation-failed")
            raise
        frames = {}
        for expected, result in zip(active_before, results, strict=True):
            lane, pair = result
            if lane != expected or type(pair) is not tuple or len(pair) != 2:
                self.poison("public-frame-order-failed")
                raise AllShapeRuntimeError("native public-frame task order changed")
            frames[lane] = pair
        pre_state = {
            lane: _game_state_sha256(self._states[lane]) for lane in active_before
        }
        payload = {
            "active_lane_identity_sha256": [
                lane.identity_sha256 for lane in active_before
            ],
            "frames": [
                {
                    "lane_identity_sha256": lane.identity_sha256,
                    "seat_frame_sha256": [
                        _native_frame_sha256(frame) for frame in frames[lane]
                    ],
                }
                for lane in active_before
            ],
            "pre_state_sha256": [pre_state[lane] for lane in active_before],
            "round": self.rounds + 1,
            "wave_sha256": self.parent.wave["wave_sha256"],
        }
        prepared = PreparedEngineRound(
            active_lanes=active_before,
            frames=MappingProxyType(frames),
            pre_state_sha256=MappingProxyType(pre_state),
            prepared_sha256=identity_sha256(payload),
            round_ordinal=self.rounds + 1,
            _authority=self._commit_authority,
        )
        self._prepared = prepared
        return prepared

    def _mint_external_session_binding(
        self,
        lane: EpisodeLaneIdentity,
        seat: int,
        policy_id: str,
        *,
        _authority: Any = None,
    ) -> BoundExternalSession:
        try:
            self._require_usable()
            if (
                _authority is not _EXTERNAL_ACTION_AUTHORITY
                or lane not in self.lanes
                or seat not in (0, 1)
                or lane.policies_by_seat[seat] != policy_id
                or policy_id == "lg45-parent"
            ):
                raise AllShapeRuntimeError(
                    "external session binding mint was unauthorized"
                )
            seed = _FROZEN_SESSION_SEED(
                lane.sticky_identity_sha256, lane.matched_member, seat
            )
            payload = _external_session_binding_payload(
                self.context.context_sha256,
                self.parent.wave["wave_sha256"],
                lane,
                seat,
                policy_id,
                seed,
            )
            return BoundExternalSession(
                lane=lane,
                seat=seat,
                policy_id=policy_id,
                seed=seed,
                session_binding_sha256=identity_sha256(payload),
                _authority=self._external_session_authority,
            )
        except BaseException:
            self.poison("external-session-binding-mint-failed")
            raise

    def bind_external_sessions(
        self,
        bindings: Mapping[
            tuple[EpisodeLaneIdentity, int], BoundExternalSession
        ],
    ) -> None:
        try:
            self._bind_external_sessions_exact(bindings)
        except BaseException:
            self.poison("external-session-binding-failed")
            raise

    def _bind_external_sessions_exact(
        self,
        bindings: Mapping[
            tuple[EpisodeLaneIdentity, int], BoundExternalSession
        ],
    ) -> None:
        self._require_usable()
        expected = {
            (lane, seat)
            for lane in self.lanes
            for seat, policy_id in enumerate(lane.policies_by_seat)
            if policy_id != "lg45-parent"
        }
        if self._external_bindings is not None or set(bindings) != expected:
            raise AllShapeRuntimeError("external session bindings do not cover the wave")
        checked = {}
        for key in sorted(bindings, key=lambda item: (item[0].key, item[1])):
            lane, seat = key
            bound = bindings[key]
            policy_id = lane.policies_by_seat[seat]
            seed = _FROZEN_SESSION_SEED(
                lane.sticky_identity_sha256, lane.matched_member, seat
            )
            payload = _external_session_binding_payload(
                self.context.context_sha256,
                self.parent.wave["wave_sha256"],
                lane,
                seat,
                policy_id,
                seed,
            )
            if (
                not isinstance(bound, BoundExternalSession)
                or bound.lane != lane
                or bound.seat != seat
                or bound.policy_id != policy_id
                or bound.seed != seed
                or bound._authority is not self._external_session_authority
                or bound.session_binding_sha256 != identity_sha256(payload)
            ):
                raise AllShapeRuntimeError("external session binding provenance changed")
            checked[key] = bound
        self._external_bindings = MappingProxyType(checked)

    def _register_external_action(
        self,
        prepared: PreparedEngineRound,
        key: tuple[EpisodeLaneIdentity, int],
        bound: BoundExternalSession,
        action: tuple[int, int, int, int, int],
        frame: W.WireFrame,
        *,
        _authority: Any = None,
    ) -> ExternalActionReceipt:
        try:
            self._require_usable()
            if (
                _authority is not _EXTERNAL_ACTION_AUTHORITY
                or self._external_bindings is None
                or key not in self._external_bindings
            ):
                raise AllShapeRuntimeError(
                    "external action registration was unauthorized"
                )
            expected_bound = self._external_bindings[key]
            lane, seat = key
            if (
                prepared is not self._prepared
                or bound is not expected_bound
                or bound._authority is not self._external_session_authority
                or frame is not prepared.frames[lane][seat]
                or type(action) is not tuple
                or len(action) != 5
                or any(type(item) is not int for item in action)
                or not R._canonical_action_payload(action, self.parent.grid_dims)
            ):
                raise AllShapeRuntimeError(
                    "external action registration changed"
                )
            frame_sha256 = _native_frame_sha256(frame)
            payload = {
                "action": list(action),
                "frame_sha256": frame_sha256,
                "lane_identity_sha256": lane.identity_sha256,
                "policy_id": expected_bound.policy_id,
                "seat": seat,
                "session_binding_sha256": expected_bound.session_binding_sha256,
            }
            receipt = ExternalActionReceipt(
                action=action,
                frame_sha256=frame_sha256,
                lane=lane,
                policy_id=expected_bound.policy_id,
                receipt_sha256=identity_sha256(payload),
                seat=seat,
                session_binding_sha256=expected_bound.session_binding_sha256,
                _authority=self._external_session_authority,
            )
            with self._receipt_lock:
                if key in self._pending_receipts:
                    raise AllShapeRuntimeError("external actor slot replied twice")
                self._pending_receipts[key] = receipt
            return receipt
        except BaseException:
            self.poison("external-action-registration-failed")
            raise

    def act_parent(
        self, prepared: PreparedEngineRound
    ) -> dict[ParentSlotIdentity, tuple[int, int, int, int, int]]:
        self._require_usable()
        if (
            prepared is not self._prepared
            or prepared._authority is not self._commit_authority
            or prepared.active_lanes != self.active_lanes
            or prepared.round_ordinal != self.rounds + 1
            or self._parent_acted
            or any(
                prepared.pre_state_sha256[lane]
                != _game_state_sha256(self._states[lane])
                for lane in prepared.active_lanes
            )
        ):
            raise AllShapeRuntimeError("parent actor round is complete or duplicated")
        active_lane_keys = {lane.key for lane in self.active_lanes}
        expected = tuple(
            slot for slot in self.parent.slots if slot.lane_key in active_lane_keys
        )
        if set(expected) != set(self.parent.active_slots):
            raise AllShapeRuntimeError("lane-done and parent active masks diverged")
        lane_by_key = {lane.key: lane for lane in prepared.active_lanes}
        frames = {
            slot: prepared.frames[lane_by_key[slot.lane_key]][slot.seat]
            for slot in expected
        }
        try:
            self._parent_actions = self.parent.act(frames)
        except BaseException:
            self.poison("parent-inference-failed")
            raise
        self._parent_acted = True
        return dict(self._parent_actions)

    def authorize_engine_turns(
        self,
        prepared: PreparedEngineRound,
    ) -> dict[EpisodeLaneIdentity, EngineJointAction]:
        try:
            return self._authorize_engine_turns_exact(prepared)
        except BaseException:
            self.poison("joint-action-authorization-failed")
            raise

    def _authorize_engine_turns_exact(
        self,
        prepared: PreparedEngineRound,
    ) -> dict[EpisodeLaneIdentity, EngineJointAction]:
        self._require_usable()
        if (
            prepared is not self._prepared
            or prepared._authority is not self._commit_authority
            or not self._parent_acted
            or self._authorized_turns is not None
            or self._external_bindings is None
        ):
            raise AllShapeRuntimeError("joint-action authorization lacks prepared fence")
        expected_external = {
            (lane, seat)
            for lane in prepared.active_lanes
            for seat, policy_id in enumerate(lane.policies_by_seat)
            if policy_id != "lg45-parent"
        }
        with self._receipt_lock:
            receipts = dict(self._pending_receipts)
        if set(receipts) != expected_external:
            raise AllShapeRuntimeError("external receipts do not cover exact actor slots")
        receipt_by_lane: dict[EpisodeLaneIdentity, list[ExternalActionReceipt]] = {
            lane: [] for lane in prepared.active_lanes
        }
        actions = {lane: [None, None] for lane in prepared.active_lanes}
        for key in sorted(receipts, key=lambda item: (item[0].key, item[1])):
            lane, seat = key
            receipt = receipts[key]
            policy_id = lane.policies_by_seat[seat]
            expected_bound = self._external_bindings[key]
            if not isinstance(receipt, ExternalActionReceipt):
                raise AllShapeRuntimeError("external action receipt has the wrong type")
            receipt_payload = {
                "action": list(receipt.action),
                "frame_sha256": receipt.frame_sha256,
                "lane_identity_sha256": lane.identity_sha256,
                "policy_id": policy_id,
                "seat": seat,
                "session_binding_sha256": receipt.session_binding_sha256,
            }
            if (
                receipt._authority is not self._external_session_authority
                or receipt.lane != lane
                or receipt.seat != seat
                or receipt.policy_id != policy_id
                or receipt.session_binding_sha256
                != expected_bound.session_binding_sha256
                or receipt.frame_sha256
                != _native_frame_sha256(prepared.frames[lane][seat])
                or receipt.receipt_sha256 != identity_sha256(receipt_payload)
            ):
                raise AllShapeRuntimeError("external action receipt provenance changed")
            actions[lane][seat] = receipt.action
            receipt_by_lane[lane].append(receipt)
        lane_by_key = {lane.key: lane for lane in prepared.active_lanes}
        for slot, action in self._parent_actions.items():
            lane = lane_by_key[slot.lane_key]
            if actions[lane][slot.seat] is not None:
                raise AllShapeRuntimeError("parent/external action slot overlapped")
            actions[lane][slot.seat] = action
        result = {}
        for lane in prepared.active_lanes:
            pair = actions[lane]
            if any(action is None for action in pair):
                raise AllShapeRuntimeError("authorized joint action has a missing seat")
            authority_payload = {
                "actions": [list(action) for action in pair],
                "external_receipt_sha256": [
                    receipt.receipt_sha256 for receipt in receipt_by_lane[lane]
                ],
                "lane_identity_sha256": lane.identity_sha256,
                "parent_actions": [
                    {
                        "action": list(action),
                        "slot_identity_sha256": slot.identity_sha256,
                    }
                    for slot, action in self._parent_actions.items()
                    if slot.lane_key == lane.key
                ],
                "prepared_sha256": prepared.prepared_sha256,
            }
            result[lane] = EngineJointAction(
                lane=lane,
                actions=tuple(pair),
                prepared_sha256=prepared.prepared_sha256,
                action_authority_sha256=identity_sha256(authority_payload),
                _authority=self._commit_authority,
            )
        self._authorized_turns = MappingProxyType(result)
        with self._receipt_lock:
            self._pending_receipts.clear()
        return dict(result)

    def commit_engine_round(
        self,
        prepared: PreparedEngineRound,
        turns: Mapping[EpisodeLaneIdentity, EngineJointAction],
        *,
        cpu_device: Any,
        executor: ThreadPoolExecutor | None = None,
        task_tracker: R.HostTaskTracker | None = None,
    ) -> dict[str, Any]:
        try:
            self._require_usable()
            if (
                prepared is not self._prepared
                or prepared._authority is not self._commit_authority
                or prepared.active_lanes != self.active_lanes
                or prepared.round_ordinal != self.rounds + 1
                or any(
                    prepared.pre_state_sha256[lane]
                    != _game_state_sha256(self._states[lane])
                    for lane in prepared.active_lanes
                )
            ):
                raise AllShapeRuntimeError("engine commit prepared-round fence changed")
            return self._commit_engine_round_exact(
                turns,
                cpu_device=cpu_device,
                executor=executor,
                task_tracker=task_tracker,
            )
        except BaseException:
            self.poison("engine-commit-failed")
            raise

    def _commit_engine_round_exact(
        self,
        turns: Mapping[EpisodeLaneIdentity, EngineJointAction],
        *,
        cpu_device: Any,
        executor: ThreadPoolExecutor | None,
        task_tracker: R.HostTaskTracker | None,
    ) -> dict[str, Any]:
        active_before = self.active_lanes
        if not active_before or not self._parent_acted:
            raise AllShapeRuntimeError("engine commit lacks active lanes/parent actor fence")
        if set(turns) != set(active_before) or any(
            type(turns[lane]) is not EngineJointAction
            or turns[lane].lane != lane
            or self._authorized_turns is None
            or turns[lane] is not self._authorized_turns.get(lane)
            for lane in active_before
        ):
            raise AllShapeRuntimeError("engine turns do not equal active-before lanes")
        arguments = {}
        for lane in active_before:
            lane_parent_actions = {
                slot: action
                for slot, action in self._parent_actions.items()
                if slot.lane_key == lane.key
            }
            arguments[lane] = (
                turns[lane], self._states[lane], self._turns[lane] + 1,
                self.max_turns, self.parent.slots, lane_parent_actions, cpu_device,
            )
        if (executor is None) != (task_tracker is None):
            raise AllShapeRuntimeError("engine executor/tracker must be supplied together")
        if executor is None:
            results = [_derive_engine_lane_job(*arguments[lane]) for lane in active_before]
        else:
            if getattr(executor, "_max_workers", None) != CPU_WORKERS:
                raise AllShapeRuntimeError("engine transitions require the shared W24 executor")
            futures = _submit_allshape_tracked(
                executor,
                task_tracker,
                ((_derive_engine_lane_job, arguments[lane]) for lane in active_before),
            )
            results = R._resolve_all(futures)
        derived = dict(zip(active_before, results, strict=True))
        for lane_ordinal, (lane, result) in enumerate(derived.items()):
            expected_parent_seats = {
                slot.seat
                for slot in self.parent.slots
                if slot.lane_key == lane.key
            }
            outcome = (
                result.outcome
                if type(result) is EngineDerivedLaneResult
                else None
            )
            final_frames = (
                result.final_parent_frames
                if type(result) is EngineDerivedLaneResult
                else None
            )
            next_dims = (
                tuple(int(value) for value in np.asarray(result.next_state.grid_dims))
                if type(result) is EngineDerivedLaneResult
                and isinstance(result.next_state, R.GameState)
                else None
            )
            next_time = (
                int(np.asarray(result.next_state.time))
                if next_dims is not None
                else None
            )
            next_winner = (
                int(np.asarray(result.next_state.winner))
                if next_dims is not None
                else None
            )
            if (
                type(result) is not EngineDerivedLaneResult
                or result.lane != lane
                or not isinstance(result.next_state, R.GameState)
                or not isinstance(outcome, Mapping)
                or set(outcome) != _OUTCOME_FIELDS
                or _game_state_sha256(result.next_state)
                != outcome.get("next_state_sha256")
                or next_dims != self.parent.grid_dims
                or next_time != self._turns[lane] + 1
                or type(outcome.get("winner")) is not int
                or next_winner != outcome["winner"]
                or not isinstance(final_frames, Mapping)
                or (
                    set(final_frames)
                    != (
                        expected_parent_seats
                        if (
                            outcome.get("is_done") is True
                            or self._turns[lane] + 1 == self.max_turns
                        )
                        else set()
                    )
                )
            ):
                raise AllShapeRuntimeError("engine task result identity changed")
            for seat, frame in final_frames.items():
                if seat not in expected_parent_seats:
                    raise AllShapeRuntimeError(
                        "engine result returned an unbound parent frame"
                    )
                _validate_native_frame(frame, self.parent.grid_dims)
                expected_frame = _native_public_frame(
                    result.next_state,
                    seat,
                    self.parent.grid_dims,
                    cpu_device,
                )
                if _native_frame_sha256(frame) != _native_frame_sha256(
                    expected_frame
                ):
                    raise AllShapeRuntimeError(
                        "terminal parent frame does not encode next state"
                    )
            # Deterministic 1-in-LANE_REDERIVE_SAMPLE_STRIDE audit: every lane
            # ordinal is re-derived on a fixed rotating round schedule, so any
            # systematic worker divergence is still caught within one stride
            # window without paying the full duplicate engine step per lane.
            if (self.rounds + lane_ordinal) % LANE_REDERIVE_SAMPLE_STRIDE == 0:
                (
                    expected_turn,
                    expected_pre_state,
                    expected_logical_turn,
                    expected_max_turns,
                    expected_parent_slots,
                    expected_parent_actions,
                    expected_cpu_device,
                ) = arguments[lane]
                expected = derive_engine_lane_result(
                    expected_turn,
                    pre_state=expected_pre_state,
                    logical_turn=expected_logical_turn,
                    max_turns=expected_max_turns,
                    parent_slots=expected_parent_slots,
                    parent_actions=expected_parent_actions,
                    cpu_device=expected_cpu_device,
                )
                expected_outcome = expected.outcome
                if (
                    expected.lane != lane
                    or _game_state_sha256(result.next_state)
                    != _game_state_sha256(expected.next_state)
                    or not isinstance(expected_outcome, Mapping)
                    or set(expected_outcome) != _OUTCOME_FIELDS
                    or any(
                        type(outcome[field]) is not type(expected_outcome[field])
                        or outcome[field] != expected_outcome[field]
                        for field in _OUTCOME_FIELDS
                    )
                    or set(final_frames) != set(expected.final_parent_frames)
                    or any(
                        _native_frame_sha256(final_frames[seat])
                        != _native_frame_sha256(expected.final_parent_frames[seat])
                        for seat in final_frames
                    )
                    or (
                        self._capture_transitions
                        and (
                            result.build_eligible != expected.build_eligible
                            or result.legal_build_counts != expected.legal_build_counts
                        )
                    )
                ):
                    raise AllShapeRuntimeError(
                        "engine task result diverged from coordinator rederivation"
                    )
        outcomes = {lane: result.outcome for lane, result in derived.items()}
        if any(
            result.outcome["pre_state_sha256"]
            != _game_state_sha256(self._states[lane])
            for lane, result in derived.items()
        ):
            raise AllShapeRuntimeError("engine-derived pre-state binding changed")
        pending_trace: list[EngineTransitionTrace] = []
        if self._capture_transitions:
            prepared = self._prepared
            if prepared is None:
                raise AllShapeRuntimeError("transition trace lost its prepared round")
            for lane in active_before:
                result = derived[lane]
                if (
                    result.build_eligible is None
                    or result.legal_build_counts is None
                ):
                    raise AllShapeRuntimeError("transition trace lacks exact build counts")
                pre_state, pre_shape = _pad_game_state_for_trace(
                    self._states[lane], cpu_device=cpu_device
                )
                next_state, next_shape = _pad_game_state_for_trace(
                    result.next_state, cpu_device=cpu_device
                )
                if pre_shape != next_shape:
                    raise AllShapeRuntimeError("transition trace engine shape changed")
                kwargs = {
                    "lane": lane,
                    "turn": self._turns[lane] + 1,
                    "grid_dims": self.parent.grid_dims,
                    "engine_state_grid_shape": pre_shape,
                    "pre_state": pre_state,
                    "public_frames": tuple(prepared.frames[lane]),
                    "actions": turns[lane].actions,
                    "build_eligible": result.build_eligible,
                    "legal_build_counts": result.legal_build_counts,
                    "next_state": next_state,
                    "outcome": _freeze_json(dict(result.outcome)),
                    "prepared_sha256": prepared.prepared_sha256,
                    "_authority": _TRANSITION_TRACE_AUTHORITY,
                }
                draft = EngineTransitionTrace(
                    **kwargs, transition_sha256="0" * 64
                )
                record = EngineTransitionTrace(
                    **kwargs,
                    transition_sha256=identity_sha256(
                        _engine_transition_trace_payload(draft)
                    ),
                )
                pending_trace.append(validate_engine_transition_trace(record))
        final_frames = {
            lane: result.final_parent_frames
            for lane, result in derived.items()
            if result.final_parent_frames
        }
        self._commit_derived_round(
            outcomes,
            final_parent_frames=final_frames,
            _authority=self._commit_authority,
        )
        next_states = dict(self._states)
        for lane, result in derived.items():
            next_states[lane] = result.next_state
        self._states = MappingProxyType(next_states)
        self._transition_trace.extend(pending_trace)
        self._prepared = None
        self._authorized_turns = None
        return self.state()

    def _commit_derived_round(
        self,
        outcomes: Mapping[EpisodeLaneIdentity, Mapping[str, Any]],
        *,
        final_parent_frames: Mapping[
            EpisodeLaneIdentity, Mapping[int, W.WireFrame]
        ],
        _authority: Any = None,
    ) -> None:
        if _authority is not self._commit_authority:
            self.poison("forged-derived-commit")
            raise AllShapeRuntimeError("engine-derived commit lacks coordinator authority")
        active_before = self.active_lanes
        if not active_before or not self._parent_acted:
            raise AllShapeRuntimeError("episode round lacks active lanes/parent actor fence")
        if set(outcomes) != set(active_before):
            raise AllShapeRuntimeError("outcomes do not equal the lane active-before mask")
        validated = []
        stopping: dict[EpisodeLaneIdentity, str] = {}
        for lane in active_before:
            record = outcomes[lane]
            if not isinstance(record, Mapping) or set(record) != _OUTCOME_FIELDS:
                raise AllShapeRuntimeError("lane outcome schema changed")
            for field in (
                "action_authority_sha256",
                "joint_action_sha256",
                "ledger_record_sha256",
                "next_state_sha256",
                "pre_state_sha256",
            ):
                _require_sha256(record[field], field)
            if type(record["is_done"]) is not bool or type(record["winner"]) is not int:
                raise AllShapeRuntimeError("authoritative terminal output type changed")
            if record["winner"] not in (-1, 0, 1) or (
                not record["is_done"] and record["winner"] != -1
            ):
                raise AllShapeRuntimeError("authoritative done/winner pair is invalid")
            coordinator_pre_sha256 = _game_state_sha256(self._states[lane])
            if record["pre_state_sha256"] != coordinator_pre_sha256:
                raise AllShapeRuntimeError("derived outcome does not bind private pre-state")
            next_turn = self._turns[lane] + 1
            if record["is_done"]:
                reason = (
                    "authoritative-draw"
                    if record["winner"] == -1
                    else "authoritative-decisive"
                )
                stopping[lane] = reason
            elif next_turn == self.max_turns:
                stopping[lane] = "horizon"
            validated.append((lane, record, next_turn))
        expected_final = {
            lane
            for lane in stopping
            if any(slot.lane_key == lane.key for slot in self.parent.slots)
        }
        if set(final_parent_frames) != expected_final:
            raise AllShapeRuntimeError("final parent frames do not equal stopping parent lanes")
        for lane in expected_final:
            self.parent.retire_lane(
                lane.key,
                final_parent_frames[lane],
                terminal_state_sha256=outcomes[lane]["next_state_sha256"],
            )
        event_lanes = []
        for lane, record, next_turn in validated:
            self._turns[lane] = next_turn
            parent_actions = [
                {
                    "action": list(action),
                    "slot_identity_sha256": slot.identity_sha256,
                }
                for slot, action in self._parent_actions.items()
                if slot.lane_key == lane.key
            ]
            event = {
                **dict(record),
                "lane": lane.payload(),
                "lane_identity_sha256": lane.identity_sha256,
                "coordinator_next_state_sha256": record["next_state_sha256"],
                "coordinator_pre_state_sha256": record["pre_state_sha256"],
                "parent_actions": parent_actions,
                "stop_reason": stopping.get(lane),
                "turn": next_turn,
            }
            event_lanes.append(event)
            if lane in stopping:
                self._done[lane] = {
                    "reason": stopping[lane],
                    "state_sha256": record["next_state_sha256"],
                    "turn": next_turn,
                    "winner": record["winner"],
                }
        round_event = {
            "active_before": [lane.identity_sha256 for lane in active_before],
            "lanes": event_lanes,
            "round": self.rounds + 1,
        }
        self._ledger_digest = hashlib.sha256(
            bytes.fromhex(self._ledger_digest) + CF.canonical_json(round_event)
        ).hexdigest()
        self.rounds += 1
        self.logical_actor_turns += 2 * len(active_before)
        self.ledger_records += len(active_before)
        self._parent_acted = False
        self._parent_actions = {}
        return None

    def state(self) -> dict[str, Any]:
        lanes = [
            {
                "active": lane not in self._done,
                "done": self._done.get(lane),
                "lane": lane.payload(),
                "lane_identity_sha256": lane.identity_sha256,
                "turns": self._turns[lane],
            }
            for lane in self.lanes
        ]
        payload = {
            "active_lane_identity_sha256": [
                lane.identity_sha256 for lane in self.active_lanes
            ],
            "admission_records_emitted": 0,
            "all_lanes_complete": not self.active_lanes,
            "context_sha256": self.context.context_sha256,
            "lanes": lanes,
            "ledger_digest": self._ledger_digest,
            "ledger_records": self.ledger_records,
            "logical_actor_turns": self.logical_actor_turns,
            "max_turns": self.max_turns,
            "poison_reason": self._poison_reason,
            "poisoned": self._poisoned,
            "wave_board_binding_sha256": self.board_binding.binding_sha256,
            "parent": self.parent.state(),
            "rounds": self.rounds,
            "wave_sha256": self.parent.wave["wave_sha256"],
        }
        return {**payload, "replay_state_sha256": identity_sha256(payload)}


def _native_frames_for_lane_job(
    lane: EpisodeLaneIdentity,
    state: Any,
    grid_dims: tuple[int, int],
    cpu_device: Any,
) -> tuple[EpisodeLaneIdentity, tuple[W.WireFrame, W.WireFrame]]:
    return lane, (
        _native_public_frame(state, 0, grid_dims, cpu_device),
        _native_public_frame(state, 1, grid_dims, cpu_device),
    )


_SCRIPT_CALL_PATH_SOURCES = (
    "competition/submission_fidelity.py",
    "training/features.py",
    "training/memory.py",
    "training/policy.py",
    "training/wire.py",
    "training/lg45/corpus_rollout.py",
    "training/lg45/frozen_policy_adapters.py",
    "training/lg45/production_rollout_orchestrator.py",
    "training/lg45/production_rollout_rehearsal.py",
)
_SCRIPT_CALL_PATH_MODULES = MappingProxyType(
    {
        "competition/submission_fidelity.py": SF,
        "training/features.py": TF,
        "training/memory.py": TM,
        "training/policy.py": TP,
        "training/wire.py": W,
        "training/lg45/corpus_rollout.py": O.CR,
        "training/lg45/frozen_policy_adapters.py": A,
        "training/lg45/production_rollout_orchestrator.py": O,
        "training/lg45/production_rollout_rehearsal.py": R,
    }
)


def _script_route_for_policy_id(policy_id: str) -> str | None:
    """Resolve the two legacy aliases or one exact frozen ``script:`` ID."""

    if type(policy_id) is not str:
        return None
    route = dict(_FROZEN_SCRIPT_POLICY_ROUTE_ITEMS).get(policy_id)
    if route is None and policy_id.startswith("script:"):
        route = policy_id.removeprefix("script:")
        if route not in dict(_FROZEN_CORPUS_SCRIPT_ROUTE_ITEMS):
            raise AllShapeRuntimeError("authenticated script policy route is unknown")
    return route


def _require_frozen_external_call_path_symbols() -> None:
    if (
        O.SCRIPT_POLICY_ROUTES is not _FROZEN_SCRIPT_POLICY_ROUTES_OBJECT
        or tuple(sorted(O.SCRIPT_POLICY_ROUTES.items()))
        != _FROZEN_SCRIPT_POLICY_ROUTE_ITEMS
        or dict(_FROZEN_SCRIPT_POLICY_ROUTE_ITEMS)
        != {"script-expander": "expander", "script-random": "random"}
        or O.CR.SCRIPT_NAMES is not _FROZEN_CORPUS_SCRIPT_NAMES_OBJECT
        or tuple(O.CR.SCRIPT_NAMES) != _FROZEN_CORPUS_SCRIPT_NAMES
        or O.CR.SCRIPT_ROUTES is not _FROZEN_CORPUS_SCRIPT_ROUTES_OBJECT
        or tuple(sorted(O.CR.SCRIPT_ROUTES.items()))
        != _FROZEN_CORPUS_SCRIPT_ROUTE_ITEMS
        or dict(_FROZEN_CORPUS_SCRIPT_ROUTE_ITEMS)
        != {
            name: index + 1
            for index, name in enumerate(_FROZEN_CORPUS_SCRIPT_NAMES)
        }
        or O.ScriptPublicSession is not _FROZEN_SCRIPT_PUBLIC_SESSION_TYPE
        or O.ScriptPublicSession.__init__ is not _FROZEN_SCRIPT_PUBLIC_SESSION_INIT
        or O.ScriptPublicSession.act is not _FROZEN_SCRIPT_PUBLIC_SESSION_ACT
        or O.ExactPolicyRegistry is not _FROZEN_EXACT_POLICY_REGISTRY_TYPE
        or O.ExactPolicyRegistry.__init__
        is not _FROZEN_EXACT_POLICY_REGISTRY_INIT
        or O.CR.initial_script_state is not _FROZEN_INITIAL_SCRIPT_STATE
        or O.CR.scripted_transition is not _FROZEN_SCRIPTED_TRANSITION
        or O.CR.ScriptState is not _FROZEN_SCRIPT_STATE_TYPE
        or O.ExactPolicyRegistry.open_session
        is not _FROZEN_EXACT_REGISTRY_OPEN_SESSION
        or O._session_seed is not _FROZEN_SESSION_SEED
        or R._call_public_session is not _FROZEN_CALL_PUBLIC_SESSION
        or R.SerializedScriptKernelDispatcher
        is not _FROZEN_SCRIPT_DISPATCHER_TYPE
        or any(
            getattr(R.SerializedScriptKernelDispatcher, name) is not method
            for name, method in _FROZEN_SCRIPT_DISPATCHER_METHODS.items()
        )
        or R._script_transition_kernel is not _FROZEN_SCRIPT_TRANSITION_KERNEL
        or R._script_public_action_legal_kernel
        is not _FROZEN_SCRIPT_LEGALITY_KERNEL
        or R._tree_array_abi is not _FROZEN_TREE_ARRAY_ABI
        or A.prepare_native_policy is not _FROZEN_PREPARE_NATIVE_POLICY
        or A.authenticate_policy is not _FROZEN_AUTHENTICATE_NATIVE_POLICY
        or A._spec is not _FROZEN_NATIVE_POLICY_SPEC
        or A._run_build is not _FROZEN_RUN_NATIVE_BUILD
        or A.PreparedNativePolicy is not _FROZEN_PREPARED_NATIVE_TYPE
        or A.PreparedNativePolicy.open_session
        is not _FROZEN_PREPARED_NATIVE_OPEN_SESSION
        or A.POLICIES is not _FROZEN_POLICY_SPECS_OBJECT
        or A.NativePublicSession is not _FROZEN_NATIVE_PUBLIC_SESSION_TYPE
        or A.NativePublicSession.__init__ is not _FROZEN_NATIVE_PUBLIC_SESSION_INIT
        or A.NativePublicSession.act is not _FROZEN_NATIVE_PUBLIC_SESSION_ACT
        or A.NativePublicSession.close is not _FROZEN_NATIVE_PUBLIC_SESSION_CLOSE
        or A.SubmissionHarness is not _FROZEN_SUBMISSION_HARNESS_TYPE
        or SF.SubmissionHarness is not _FROZEN_SUBMISSION_HARNESS_TYPE
        or A.SubmissionHarness.__init__ is not _FROZEN_SUBMISSION_HARNESS_INIT
        or A.SubmissionHarness.request is not _FROZEN_SUBMISSION_HARNESS_REQUEST
        or A.SubmissionHarness.close is not _FROZEN_SUBMISSION_HARNESS_CLOSE
        or A.SubmissionHarness.closed_cleanly.fget
        is not _FROZEN_SUBMISSION_HARNESS_CLOSED_CLEANLY
        or A.HarnessConfig is not _FROZEN_HARNESS_CONFIG_TYPE
        or SF.HarnessConfig is not _FROZEN_HARNESS_CONFIG_TYPE
        or A._grid_dims is not _FROZEN_GRID_DIMS_VALIDATOR
        or A.normalize_public_frame is not _FROZEN_NORMALIZE_PUBLIC_FRAME
        or A.encode_public_frame is not _FROZEN_ENCODE_PUBLIC_FRAME
        or TM.init_from_frame is not _FROZEN_MEMORY_INIT_FROM_FRAME
        or TM.update is not _FROZEN_MEMORY_UPDATE
        or TM.MemoryState is not _FROZEN_MEMORY_STATE_TYPE
        or TF.pad_wire_frame is not _FROZEN_PAD_WIRE_FRAME
        or TF.pad_memory_state is not _FROZEN_PAD_MEMORY_STATE
        or O.CR._script_inputs_one is not _FROZEN_SCRIPT_INPUTS_ONE
        or O.CR is not R.CR
        or R.M is not TM
        or R.F is not TF
        or R.Policy is not TP
        or R.W is not W
        or R.A is not A
        or R.O is not O
        or O.M is not TM
        or O.A is not A
        or A.F is not TF
        or A.M is not TM
        or A.P is not TP
        or A.W is not W
        or R._call_native_public_session is not _FROZEN_CALL_NATIVE_PUBLIC_SESSION
        or R._close_public_sessions is not _FROZEN_CLOSE_PUBLIC_SESSIONS
        or O._close_session is not _FROZEN_CLOSE_SESSION
        or subprocess.Popen is not _FROZEN_POPEN_TYPE
        or subprocess.Popen.poll is not _FROZEN_POPEN_POLL
        or subprocess.Popen.wait is not _FROZEN_POPEN_WAIT
        or subprocess.Popen.terminate is not _FROZEN_POPEN_TERMINATE
        or subprocess.Popen.kill is not _FROZEN_POPEN_KILL
        or subprocess.TimeoutExpired is not _FROZEN_TIMEOUT_EXPIRED_TYPE
    ):
        raise AllShapeRuntimeError("external public call path was monkeypatched")


def _script_attestation_payload(repository: Path) -> dict[str, Any]:
    _require_frozen_external_call_path_symbols()
    sources = {}
    for relative in _SCRIPT_CALL_PATH_SOURCES:
        path = repository / relative
        expected = PINNED_SOURCES[relative]
        module = _SCRIPT_CALL_PATH_MODULES[relative]
        module_path_value = getattr(module, "__file__", None)
        module_path = (
            Path(module_path_value)
            if type(module_path_value) is str
            else None
        )
        if (
            path.is_symlink()
            or not path.is_file()
            or CF.file_sha256(path) != expected
            or module_path is None
            or module_path.is_symlink()
            or module_path.resolve() != path.resolve()
        ):
            raise AllShapeRuntimeError("external public call-path source changed")
        sources[relative] = expected
    return {
        "corpus_script_route_items": [
            [name, route] for name, route in _FROZEN_CORPUS_SCRIPT_ROUTE_ITEMS
        ],
        "policy_route_prefix": "script:",
        "policy_routes": dict(_FROZEN_SCRIPT_POLICY_ROUTE_ITEMS),
        "public_input_only": True,
        "route_ids": dict(_FROZEN_CORPUS_SCRIPT_ROUTE_ITEMS),
        "source_sha256": sources,
        "symbol_contract": (
            "import-time-exact-session+all-frozen-script-routes+"
            "dispatcher+native-call-path-v3"
        ),
    }


@dataclass(frozen=True)
class _AuthenticatedScriptRuntime:
    dispatcher: R.SerializedScriptKernelDispatcher
    cpu_device: Any
    lock: Any
    step_executable: Any
    legality_executable: Any
    step_abi: Any
    legality_abi: Any
    _authority: Any

    def require(self) -> R.SerializedScriptKernelDispatcher:
        _require_frozen_external_call_path_symbols()
        value = self.dispatcher
        if (
            self._authority is not _SCRIPT_RUNTIME_AUTHORITY
            or type(value) is not _FROZEN_SCRIPT_DISPATCHER_TYPE
            or getattr(self.cpu_device, "platform", None) != "cpu"
            or value.cpu_device is not self.cpu_device
            or value._lock is not self.lock
            or value._step_executable is not self.step_executable
            or value._legality_executable is not self.legality_executable
            or value._step_abi is not self.step_abi
            or value._legality_abi is not self.legality_abi
            or not callable(self.step_executable)
            or not callable(self.legality_executable)
            or self.step_abi is None
            or self.legality_abi is None
            or any(
                name in value.__dict__
                for name in _FROZEN_SCRIPT_DISPATCHER_METHODS
            )
            or not value._source_is_frozen()
        ):
            raise AllShapeRuntimeError("authenticated script dispatcher changed")
        telemetry = value.telemetry()
        compile_seconds = telemetry.get("compile_seconds")
        if (
            telemetry.get("compiled_kernel_count") != 2
            or telemetry.get("prewarm_calls") != 2
            or telemetry.get("signature_rejections") != 0
            or telemetry.get("maximum_active_calls", 2) > 1
            or type(compile_seconds) not in (int, float)
            or not np.isfinite(compile_seconds)
            or compile_seconds < 0
        ):
            raise AllShapeRuntimeError(
                "authenticated script dispatcher telemetry failed"
            )
        return value

    def call(self, session: Any, frame: W.WireFrame, cpu_device: Any) -> Any:
        raw = self.require()
        if (
            cpu_device is not self.cpu_device
            or type(session)
            not in (
                _FROZEN_SCRIPT_PUBLIC_SESSION_TYPE,
                _FROZEN_NATIVE_PUBLIC_SESSION_TYPE,
            )
        ):
            raise AllShapeRuntimeError("script runtime CPU device changed")
        try:
            return _FROZEN_CALL_PUBLIC_SESSION(
                session, frame, cpu_device, raw
            )
        finally:
            self.require()

    def telemetry(self) -> dict[str, Any]:
        return self.require().telemetry()


def _authenticate_script_runtime(
    value: R.SerializedScriptKernelDispatcher,
) -> _AuthenticatedScriptRuntime:
    _require_frozen_external_call_path_symbols()
    if type(value) is not _FROZEN_SCRIPT_DISPATCHER_TYPE:
        raise AllShapeRuntimeError("script dispatcher type changed before binding")
    result = _AuthenticatedScriptRuntime(
        dispatcher=value,
        cpu_device=value.cpu_device,
        lock=value._lock,
        step_executable=value._step_executable,
        legality_executable=value._legality_executable,
        step_abi=value._step_abi,
        legality_abi=value._legality_abi,
        _authority=_SCRIPT_RUNTIME_AUTHORITY,
    )
    result.require()
    return result


@dataclass(frozen=True)
class _AuthenticatedExternalSession:
    raw: Any
    bound: BoundExternalSession
    policy_id: str
    seat: int
    grid_dims: tuple[int, int]
    seed: int
    session_binding_sha256: str
    native_prepared: A.PreparedNativePolicy | None
    native_harness: Any
    native_process: Any
    _binding_authority: Any
    _authority: Any

    def require(
        self,
        bound: BoundExternalSession,
        script_runtime: _AuthenticatedScriptRuntime,
    ) -> Any:
        if (
            type(self) is not _AuthenticatedExternalSession
            or type(bound) is not BoundExternalSession
            or self.bound is not bound
            or type(script_runtime) is not _AuthenticatedScriptRuntime
            or self._authority is not _AUTHENTICATED_EXTERNAL_SESSION
            or self._binding_authority is not bound._authority
            or self.policy_id != bound.policy_id
            or self.seat != bound.seat
            or self.seed != bound.seed
            or self.session_binding_sha256
            != bound.session_binding_sha256
            or type(self.seat) is not int
            or self.seat not in (0, 1)
            or type(self.seed) is not int
            or not 0 <= self.seed <= 0xFFFFFFFF
            or self.grid_dims not in ALL_GRID_DIMS
        ):
            raise AllShapeRuntimeError(
                "external raw session changed its authenticated binding"
            )
        script_runtime.require()
        raw = self.raw
        route = _script_route_for_policy_id(self.policy_id)
        if route is not None:
            last_turn = getattr(raw, "_last_turn", None)
            memory = getattr(raw, "_memory", None)
            if (
                type(raw) is not _FROZEN_SCRIPT_PUBLIC_SESSION_TYPE
                or self.native_prepared is not None
                or self.native_harness is not None
                or self.native_process is not None
                or raw.route != route
                or raw.seat != self.seat
                or raw.grid_dims != self.grid_dims
                or type(getattr(raw, "_script_state", None))
                is not _FROZEN_SCRIPT_STATE_TYPE
                or (
                    last_turn is None
                    and memory is not None
                )
                or (
                    last_turn is not None
                    and (
                        type(last_turn) is not int
                        or last_turn < 0
                        or type(memory) is not _FROZEN_MEMORY_STATE_TYPE
                    )
                )
            ):
                raise AllShapeRuntimeError(
                    "authenticated public-script session changed"
                )
            return raw
        if self.policy_id not in ("run3", "a9", "run42"):
            raise AllShapeRuntimeError("authenticated session policy changed")
        prepared = self.native_prepared
        harness = self.native_harness
        process = self.native_process
        last_turn = getattr(raw, "_last_turn", None)
        memory = getattr(raw, "_memory", None)
        expected_turns = (
            0
            if last_turn is None
            else last_turn + 1
            if type(last_turn) is int and last_turn >= 0
            else None
        )
        if (
            type(raw) is not _FROZEN_NATIVE_PUBLIC_SESSION_TYPE
            or type(prepared) is not _FROZEN_PREPARED_NATIVE_TYPE
            or prepared.policy_id != self.policy_id
            or raw.prepared is not prepared
            or raw.seat != self.seat
            or raw.grid_dims != self.grid_dims
            or raw._closed is not False
            or raw._harness is not harness
            or type(harness) is not _FROZEN_SUBMISSION_HARNESS_TYPE
            or "close" in raw.__dict__
            or "request" in harness.__dict__
            or "close" in harness.__dict__
            or harness.process is not process
            or type(process) is not _FROZEN_POPEN_TYPE
            or process.poll() is not None
            or process.stdin is None
            or process.stdout is None
            or process.stdin.closed
            or process.stdout.closed
            or harness.run_sh != prepared.run_sh.resolve()
            or type(harness.config) is not _FROZEN_HARNESS_CONFIG_TYPE
            or harness.config != _FROZEN_DEFAULT_HARNESS_CONFIG
            or type(harness.turns) is not int
            or harness.turns != expected_turns
            or type(harness.faults) is not int
            or harness.faults != 0
            or harness.forfeited is not False
            or harness.forfeit is not None
            or harness._closed is not False
            or harness.shutdown_forced is not False
            or harness.exit_code is not None
            or harness.trailing_stdout is not False
            or (
                harness.peak_rss_bytes is not None
                and (
                    type(harness.peak_rss_bytes) is not int
                    or harness.peak_rss_bytes < 0
                )
            )
            or (
                harness.rss_measurement_error is not None
                and type(harness.rss_measurement_error) is not str
            )
            or harness._stale_debt != 0
            or harness._unsolicited_pending is not False
            or harness._pending_input
            or (
                last_turn is None
                and memory is not None
            )
            or (
                last_turn is not None
                and type(memory) is not _FROZEN_MEMORY_STATE_TYPE
            )
        ):
            raise AllShapeRuntimeError(
                "authenticated native session changed after opening"
            )
        return raw


@dataclass(frozen=True)
class _AuthenticatedExternalPolicyRegistry:
    registry: O.ExactPolicyRegistry
    manifests: Mapping[str, Mapping[str, Any]]
    authentication_sha256: str
    _authority: Any
    _lock: Any
    _prepared_native: Mapping[str, A.PreparedNativePolicy]
    _registry_native: Mapping[str, A.PreparedNativePolicy]
    _runtime_attestation: Mapping[str, tuple[Any, ...]]
    _script_attestation_sha256: str
    _source_root: Path


def _prepare_authenticated_external_policy_registry(
    repository: str | Path, build_root: str | Path
) -> _AuthenticatedExternalPolicyRegistry:
    """Clean-build all three frozen native policies inside one owned lifetime."""

    root = Path(repository).resolve()
    script_attestation = _script_attestation_payload(root)
    requested = Path(build_root)
    if (
        requested.is_symlink()
        or requested.parent.is_symlink()
        or not requested.parent.is_dir()
    ):
        raise AllShapeRuntimeError("native policy build root is absent/unsafe")
    destination = requested.resolve()
    if (
        destination.is_symlink()
        or not destination.is_dir()
        or any(destination.iterdir())
    ):
        raise AllShapeRuntimeError("native policy build root is not fresh/empty")
    prepared = {}
    manifests = {}
    for policy_id in ("run3", "a9", "run42"):
        value = _FROZEN_PREPARE_NATIVE_POLICY(
            root, policy_id, destination / policy_id
        )
        _require_frozen_external_call_path_symbols()
        spec = _FROZEN_POLICY_SPECS_OBJECT[policy_id]
        manifest = copy.deepcopy(dict(value.manifest))
        if (
            type(value) is not _FROZEN_PREPARED_NATIVE_TYPE
            or value.policy_id != policy_id
            or value.run_sh.is_symlink()
            or not value.run_sh.is_file()
            or not value.run_sh.is_relative_to(destination)
            or manifest.get("artifact_sha256") != spec.artifact_sha256
            or manifest.get("public_input_only") is not True
            or manifest.get("production_ready") is not False
            or manifest.get("rehearsal_only") is not True
            or manifest.get("run_sh_sha256") != CF.file_sha256(value.run_sh)
        ):
            raise AllShapeRuntimeError("clean native policy preparation changed")
        prepared[policy_id] = value
        manifests[policy_id] = manifest
    payload = {
        "native_build_root_owned_by_runner": True,
        "policies": manifests,
        "policy_order": ["run3", "a9", "run42"],
        "production_ready": False,
        "script_runtime": script_attestation,
    }
    registry = object.__new__(_FROZEN_EXACT_POLICY_REGISTRY_TYPE)
    _FROZEN_EXACT_POLICY_REGISTRY_INIT(
        registry, prepared_native=prepared
    )
    sealed_native = MappingProxyType(dict(registry._native))
    registry._native = sealed_native
    runtime_attestation = {}
    for policy_id, value in prepared.items():
        binary = value.run_sh.parent / (
            "run4-agent" if policy_id == "run42" else "agent"
        )
        runtime_attestation[policy_id] = (
            value,
            value.run_sh,
            tuple(sorted(dict(value.environment).items())),
            tuple(value.unset_environment),
            binary,
            manifests[policy_id]["run_sh_sha256"],
            manifests[policy_id]["build"]["binary_sha256"],
        )
    return _AuthenticatedExternalPolicyRegistry(
        registry=registry,
        manifests=_freeze_json(manifests),
        authentication_sha256=identity_sha256(payload),
        _authority=_AUTHENTICATED_EXTERNAL_POLICY_REGISTRY,
        _lock=threading.RLock(),
        _prepared_native=MappingProxyType(dict(prepared)),
        _registry_native=sealed_native,
        _runtime_attestation=MappingProxyType(runtime_attestation),
        _script_attestation_sha256=identity_sha256(script_attestation),
        _source_root=root,
    )


def _require_authenticated_external_registry(
    external_registry: _AuthenticatedExternalPolicyRegistry,
) -> None:
    if (
        type(external_registry) is not _AuthenticatedExternalPolicyRegistry
        or external_registry._authority
        is not _AUTHENTICATED_EXTERNAL_POLICY_REGISTRY
        or not isinstance(external_registry._source_root, Path)
    ):
        raise AllShapeRuntimeError(
            "authenticated external policy registry identity changed"
        )
    script_attestation = _script_attestation_payload(
        external_registry._source_root
    )
    authentication_payload = {
        "native_build_root_owned_by_runner": True,
        "policies": _thaw_json(external_registry.manifests),
        "policy_order": ["run3", "a9", "run42"],
        "production_ready": False,
        "script_runtime": script_attestation,
    }
    if (
        type(external_registry.registry) is not _FROZEN_EXACT_POLICY_REGISTRY_TYPE
        or external_registry.registry._lg45_parent is not None
        or set(external_registry.manifests) != {"run3", "a9", "run42"}
        or set(external_registry._prepared_native) != {"run3", "a9", "run42"}
        or set(external_registry._runtime_attestation)
        != {"run3", "a9", "run42"}
        or set(external_registry.registry._native)
        != {"run3", "a9", "run42"}
        or external_registry.registry._native
        is not external_registry._registry_native
        or external_registry._script_attestation_sha256
        != identity_sha256(script_attestation)
        or external_registry.authentication_sha256
        != identity_sha256(authentication_payload)
    ):
        raise AllShapeRuntimeError(
            "authenticated external policy registry identity changed"
        )


def _require_authenticated_external_runtime(
    external_registry: _AuthenticatedExternalPolicyRegistry,
    policy_id: str,
) -> A.PreparedNativePolicy:
    _require_authenticated_external_registry(external_registry)
    if policy_id not in ("run3", "a9", "run42"):
        raise AllShapeRuntimeError("external native policy ID changed")
    prepared = external_registry._prepared_native[policy_id]
    attested = external_registry._runtime_attestation[policy_id]
    manifest = _thaw_json(external_registry.manifests[policy_id])
    run_sh = attested[1]
    binary = attested[4]
    if (
        type(prepared) is not _FROZEN_PREPARED_NATIVE_TYPE
        or external_registry.registry._native.get(policy_id) is not prepared
        or attested[0] is not prepared
        or prepared.policy_id != policy_id
        or prepared.run_sh != run_sh
        or tuple(sorted(dict(prepared.environment).items())) != attested[2]
        or tuple(prepared.unset_environment) != attested[3]
        or dict(prepared.manifest) != manifest
        or run_sh.is_symlink()
        or run_sh.parent.is_symlink()
        or not run_sh.is_file()
        or not os.access(run_sh, os.X_OK)
        or CF.file_sha256(run_sh) != attested[5]
        or binary.is_symlink()
        or binary.parent != run_sh.parent
        or not binary.is_file()
        or not os.access(binary, os.X_OK)
        or CF.file_sha256(binary) != attested[6]
        or manifest.get("run_sh_sha256") != attested[5]
        or manifest.get("build", {}).get("binary_sha256") != attested[6]
        or manifest.get("artifact_sha256")
        != _FROZEN_POLICY_SPECS_OBJECT[policy_id].artifact_sha256
        or "open_session" in prepared.__dict__
    ):
        raise AllShapeRuntimeError(
            "external native runtime changed after authentication"
        )
    if policy_id == "run42":
        environment = dict(prepared.environment)
        weights = Path(environment.get("GENBOT_RUN4_WEIGHTS", ""))
        if (
            weights.is_symlink()
            or not weights.is_file()
            or CF.file_sha256(weights)
            != _FROZEN_POLICY_SPECS_OBJECT[policy_id].artifact_sha256
        ):
            raise AllShapeRuntimeError("Run42 external weights changed")
    return prepared


def _open_authenticated_external_session(
    coordinator: CompleteEpisodeWave,
    external_registry: _AuthenticatedExternalPolicyRegistry,
    bound: BoundExternalSession,
    *,
    grid_dims: tuple[int, int],
    script_runtime: _AuthenticatedScriptRuntime,
) -> _AuthenticatedExternalSession:
    with external_registry._lock:
        _require_authenticated_external_registry(external_registry)
        raw_dispatcher = script_runtime.require()
        if (
            type(coordinator) is not CompleteEpisodeWave
            or type(bound) is not BoundExternalSession
            or bound._authority is not coordinator._external_session_authority
            or bound.lane not in coordinator.lanes
            or bound.seat not in (0, 1)
            or bound.lane.policies_by_seat[bound.seat] != bound.policy_id
            or bound.policy_id == "lg45-parent"
            or type(bound.seed) is not int
            or not 0 <= bound.seed <= 0xFFFFFFFF
            or grid_dims != coordinator.parent.grid_dims
            or grid_dims not in ALL_GRID_DIMS
            or bound.session_binding_sha256
            != identity_sha256(
                _external_session_binding_payload(
                    coordinator.context.context_sha256,
                    coordinator.parent.wave["wave_sha256"],
                    bound.lane,
                    bound.seat,
                    bound.policy_id,
                    bound.seed,
                )
            )
        ):
            raise AllShapeRuntimeError(
                "external session opener binding changed"
            )
        route = _script_route_for_policy_id(bound.policy_id)
        if route is not None:
            session = object.__new__(_FROZEN_SCRIPT_PUBLIC_SESSION_TYPE)
            _FROZEN_SCRIPT_PUBLIC_SESSION_INIT(
                session,
                route=route,
                seat=bound.seat,
                grid_dims=grid_dims,
                seed=bound.seed,
            )
            expected_key = np.asarray(
                jax.device_get(jax.random.PRNGKey(bound.seed)),
                dtype=np.uint32,
            )
            actual_key = np.asarray(jax.device_get(session._rng_key))
            expected_state = _FROZEN_INITIAL_SCRIPT_STATE(())
            actual_leaves, actual_structure = jax.tree_util.tree_flatten(
                session._script_state
            )
            expected_leaves, expected_structure = jax.tree_util.tree_flatten(
                expected_state
            )
            if (
                type(session) is not _FROZEN_SCRIPT_PUBLIC_SESSION_TYPE
                or session.route != route
                or session.seat != bound.seat
                or session.grid_dims != grid_dims
                or session._memory is not None
                or session._last_turn is not None
                or actual_key.shape != expected_key.shape
                or actual_key.dtype != expected_key.dtype
                or not np.array_equal(actual_key, expected_key)
                or actual_structure != expected_structure
                or len(actual_leaves) != len(expected_leaves)
                or any(
                    not np.array_equal(
                        np.asarray(jax.device_get(actual)),
                        np.asarray(jax.device_get(expected)),
                    )
                    for actual, expected in zip(
                        actual_leaves, expected_leaves, strict=True
                    )
                )
            ):
                raise AllShapeRuntimeError(
                    "opened public-script session identity changed"
                )
            wrapper = _AuthenticatedExternalSession(
                raw=session,
                bound=bound,
                policy_id=bound.policy_id,
                seat=bound.seat,
                grid_dims=grid_dims,
                seed=bound.seed,
                session_binding_sha256=bound.session_binding_sha256,
                native_prepared=None,
                native_harness=None,
                native_process=None,
                _binding_authority=bound._authority,
                _authority=_AUTHENTICATED_EXTERNAL_SESSION,
            )
            if (
                wrapper.require(bound, script_runtime) is not session
                or script_runtime.require() is not raw_dispatcher
            ):
                raise AllShapeRuntimeError("script runtime changed while opening")
            _require_authenticated_external_registry(external_registry)
            return wrapper
        prepared = _require_authenticated_external_runtime(
            external_registry, bound.policy_id
        )
        session = None
        try:
            session = _FROZEN_PREPARED_NATIVE_OPEN_SESSION(
                prepared,
                seat=bound.seat,
                grid_dims=grid_dims,
                config=None,
            )
            if type(session) is not _FROZEN_NATIVE_PUBLIC_SESSION_TYPE:
                raise AllShapeRuntimeError(
                    "opened native public session identity changed"
                )
            wrapper = _AuthenticatedExternalSession(
                raw=session,
                bound=bound,
                policy_id=bound.policy_id,
                seat=bound.seat,
                grid_dims=grid_dims,
                seed=bound.seed,
                session_binding_sha256=bound.session_binding_sha256,
                native_prepared=prepared,
                native_harness=session._harness,
                native_process=session._harness.process,
                _binding_authority=bound._authority,
                _authority=_AUTHENTICATED_EXTERNAL_SESSION,
            )
            if wrapper.require(bound, script_runtime) is not session:
                raise AllShapeRuntimeError(
                    "opened native public session identity changed"
                )
            _require_authenticated_external_runtime(
                external_registry, bound.policy_id
            )
            if script_runtime.require() is not raw_dispatcher:
                raise AllShapeRuntimeError(
                    "script runtime changed while opening native session"
                )
            return wrapper
        except BaseException as error:
            if type(session) is _FROZEN_NATIVE_PUBLIC_SESSION_TYPE:
                try:
                    harness = getattr(session, "_harness", None)
                    if type(harness) is _FROZEN_SUBMISSION_HARNESS_TYPE:
                        _FROZEN_SUBMISSION_HARNESS_CLOSE(harness)
                        session._closed = True
                except BaseException as close_error:
                    if hasattr(error, "add_note"):
                        error.add_note(
                            "native open rollback also failed: "
                            f"{type(close_error).__name__}: {close_error}"
                        )
            raise


def _dimension_gate_state_by_shape(
    context: AllShapeExecutionContext,
) -> dict[tuple[int, int], Any]:
    result = {}
    for state in context._group_states.values():
        dims = tuple(int(value) for value in np.asarray(state.grid_dims))
        result.setdefault(dims, state)
    if set(result) != set(ALL_GRID_DIMS):
        raise AllShapeRuntimeError("dimension gate lacks a state for every shape")
    return result


def _prewarm_allshape_cpu_kernels(
    context: AllShapeExecutionContext,
    *,
    cpu_device: Any,
    safety: DimensionGateSafetySampler,
) -> dict[str, Any]:
    """Compile public frames/build masks/transitions for all 16 shapes serially."""

    if getattr(cpu_device, "platform", None) != "cpu":
        raise AllShapeRuntimeError("all-shape CPU prewarm requires the CPU device")
    records = []
    with jax.default_device(cpu_device):
        pass_actions = jnp.asarray(
            ((1, 0, 0, 0, 0), (1, 0, 0, 0, 0)), dtype=jnp.int32
        )
    states = _dimension_gate_state_by_shape(context)
    for dims in ALL_GRID_DIMS:
        state = states[dims]
        safety.check()
        started = time.perf_counter()
        frames = tuple(
            _native_public_frame(state, seat, dims, cpu_device)
            for seat in (0, 1)
        )
        with jax.default_device(cpu_device):
            counts = R._build_counts(state)
            next_state, info = R._exact_step(state, pass_actions)
            jax.block_until_ready((counts, next_state, info))
        host_counts = np.asarray(jax.device_get(counts))
        if (
            host_counts.shape != (2, 2)
            or np.dtype(host_counts.dtype) != np.dtype(np.int32)
            or tuple(int(value) for value in np.asarray(next_state.grid_dims))
            != dims
            or int(np.asarray(next_state.time)) != 1
            or bool(np.asarray(info.is_done)) is not False
            or int(np.asarray(info.winner)) != -1
            or int(np.asarray(next_state.winner)) != -1
        ):
            raise AllShapeRuntimeError("all-shape CPU prewarm ABI changed")
        records.append(
            {
                "build_counts_sha256": CF.array_payload_sha256(
                    {"counts": host_counts}
                ),
                "frame_sha256": [
                    _native_frame_sha256(frame) for frame in frames
                ],
                "grid_dims": list(dims),
                "next_state_sha256": R.game_state_sha256(next_state),
                "seconds": time.perf_counter() - started,
            }
        )
    payload = {
        "all16_shapes": True,
        "records": records,
        "single_threaded_before_executor": True,
    }
    return {**payload, "cpu_prewarm_sha256": identity_sha256(payload)}


def _prewarm_allshape_script_kernels(
    context: AllShapeExecutionContext,
    dispatcher: R.SerializedScriptKernelDispatcher,
    *,
    cpu_device: Any,
) -> dict[str, Any]:
    state = _dimension_gate_state_by_shape(context)[R.GRID_DIMS]
    frame = _native_public_frame(state, 0, R.GRID_DIMS, cpu_device)
    return dispatcher.prewarm(frame)


def _prewarm_allshape_parent_executables(
    context: AllShapeExecutionContext,
    *,
    cpu_device: Any,
    safety: DimensionGateSafetySampler,
) -> dict[str, Any]:
    """Initialize/update each exact native-shape B1/B16 executable serially."""

    plan = _thaw_json(context._plan)
    records = []
    seen = set()
    with jax.default_device(cpu_device):
        pass_actions = jnp.asarray(
            ((1, 0, 0, 0, 0), (1, 0, 0, 0, 0)), dtype=jnp.int32
        )
    for dims in ALL_GRID_DIMS:
        for batch_size in (TAIL_BATCH_SIZE, PARENT_BATCH_SIZE):
            candidates = [
                wave
                for wave in plan["waves"]
                if tuple(wave["grid_dims"]) == dims
                and batch_size in wave["parent_batch_plan"]
            ]
            if not candidates:
                raise AllShapeRuntimeError(
                    "representative plan lacks a parent prewarm executable"
                )
            wave = candidates[0]
            safety.check(force_gpu=True)
            parent = ShapeParentWave(
                context, wave_ordinal=wave["wave_ordinal"]
            )
            binding = context.bind_wave(wave["wave_ordinal"])
            lane_by_key = {lane.key: lane for lane in binding.states}
            frames0 = {
                slot: _native_public_frame(
                    binding.states[lane_by_key[slot.lane_key]],
                    slot.seat,
                    dims,
                    cpu_device,
                )
                for slot in parent.active_slots
            }
            actions0 = parent.act(frames0)
            next_states = {}
            for lane_key in {slot.lane_key for slot in parent.active_slots}:
                lane = lane_by_key[lane_key]
                with jax.default_device(cpu_device):
                    next_state, info = R._exact_step(
                        binding.states[lane], pass_actions
                    )
                    jax.block_until_ready((next_state.time, info))
                if (
                    bool(np.asarray(info.is_done)) is not False
                    or int(np.asarray(info.winner)) != -1
                    or int(np.asarray(next_state.winner)) != -1
                    or tuple(
                        int(value) for value in np.asarray(next_state.grid_dims)
                    )
                    != dims
                    or int(np.asarray(next_state.time)) != 1
                ):
                    raise AllShapeRuntimeError(
                        "parent prewarm PASS unexpectedly terminated a lane"
                    )
                next_states[lane_key] = next_state
            frames1 = {
                slot: _native_public_frame(
                    next_states[slot.lane_key],
                    slot.seat,
                    dims,
                    cpu_device,
                )
                for slot in parent.active_slots
            }
            actions1 = parent.act(frames1)
            key = (dims, batch_size)
            if key in seen:
                raise AllShapeRuntimeError("parent executable was prewarmed twice")
            seen.add(key)
            state = parent.state()
            records.append(
                {
                    "action_sha256": identity_sha256(
                        {
                            "turn0": [
                                list(actions0[slot]) for slot in parent.slots
                            ],
                            "turn1": [
                                list(actions1[slot]) for slot in parent.slots
                            ],
                        }
                    ),
                    "batch_size": batch_size,
                    "grid_dims": list(dims),
                    "parent_wave_state_sha256": state[
                        "parent_wave_state_sha256"
                    ],
                    "physical_batches": len(parent.batches),
                    "source_wave_sha256": wave["wave_sha256"],
                }
            )
            del parent, binding, frames0, frames1, actions0, actions1
            gc.collect()
    if seen != {
        (dims, batch_size)
        for dims in ALL_GRID_DIMS
        for batch_size in (TAIL_BATCH_SIZE, PARENT_BATCH_SIZE)
    }:
        raise AllShapeRuntimeError("all32 parent prewarm coverage changed")
    safety.check(force_gpu=True)
    payload = {
        "all32_executables": True,
        "records": records,
        "sealed_dynamic_evidence_report_sha256": DYNAMIC_REPORT_SHA256,
        "single_threaded_before_executor": True,
    }
    return {**payload, "parent_prewarm_sha256": identity_sha256(payload)}


def _dimension_gate_qa_summary(
    records: Sequence[Mapping[str, Any]], plan: Mapping[str, Any]
) -> dict[str, Any]:
    if len(records) != len(plan["waves"]):
        raise AllShapeRuntimeError("dimension gate QA lacks a complete journal")
    reasons = {
        "authoritative-decisive": 0,
        "authoritative-draw": 0,
        "horizon": 0,
    }
    primary_ledger = 0
    replay_ledger = 0
    episodes = 0
    for ordinal, (record, wave) in enumerate(
        zip(records, plan["waves"], strict=True), 1
    ):
        if (
            record.get("ordinal") != ordinal
            or record.get("wave_sha256") != wave["wave_sha256"]
            or record.get("exact_replay_parity") is not True
        ):
            raise AllShapeRuntimeError("dimension gate QA journal order changed")
        primary = record["primary"]["state"]
        replay = record["replay"]["state"]
        primary_ledger += primary["ledger_records"]
        replay_ledger += replay["ledger_records"]
        episodes += len(primary["lanes"])
        for lane in primary["lanes"]:
            reason = lane["done"]["reason"]
            if reason not in reasons:
                raise AllShapeRuntimeError("dimension gate QA stop reason changed")
            reasons[reason] += 1
    expected_episodes = sum(wave["game_lanes"] for wave in plan["waves"])
    if (
        episodes != expected_episodes
        or episodes != 2 * plan["assignment_group_count"]
        or primary_ledger <= 0
        or primary_ledger != replay_ledger
        or sum(reasons.values()) != episodes
    ):
        raise AllShapeRuntimeError("dimension gate QA episode/ledger totals changed")
    payload = {
        "engine_illegal_actions": 0,
        "episodes": episodes,
        "exact_primary_replay": True,
        "forfeits": 0,
        "parent_nonfinite_outputs": 0,
        "parent_selector_illegal_actions": 0,
        "primary_ledger_records": primary_ledger,
        "protocol_faults": 0,
        "replay_ledger_records": replay_ledger,
        "terminal_reasons": reasons,
    }
    return {**payload, "qa_sha256": identity_sha256(payload)}


def _require_self_hashed_mapping(
    value: Any,
    *,
    digest_field: str,
    payload_fields: set[str],
    label: str,
) -> dict[str, Any]:
    if not isinstance(value, Mapping) or set(value) != payload_fields | {
        digest_field
    }:
        raise AllShapeRuntimeError(f"{label} schema changed")
    payload = copy.deepcopy(dict(value))
    claimed = payload.pop(digest_field, None)
    if claimed != identity_sha256(payload):
        raise AllShapeRuntimeError(f"{label} identity changed")
    return dict(value)


def _finite_nonnegative(value: Any) -> bool:
    return (
        type(value) in (int, float)
        and bool(np.isfinite(value))
        and value >= 0
    )


def validate_dimension_gate_report(report: Mapping[str, Any]) -> None:
    top = _require_self_hashed_mapping(
        report,
        digest_field="report_sha256",
        payload_fields={
            "bulk_output_performed",
            "context_sha256",
            "cpu_prewarm",
            "environment",
            "external_policy_authentication_sha256",
            "external_watchdog_contract",
            "format",
            "go_for_bulk_generation",
            "journal_cursor",
            "journal_record_count",
            "parent_prewarm",
            "plan_sha256",
            "production_ready",
            "qa",
            "resources",
            "run",
            "run_contract_sha256",
            "script_prewarm",
            "version",
            "wave_count",
        },
        label="dimension gate report",
    )
    if (
        top.get("format") != DIMENSION_GATE_REPORT_FORMAT
        or top.get("version") != DIMENSION_GATE_REPORT_VERSION
        or top.get("production_ready") is not False
        or top.get("go_for_bulk_generation") is not False
        or top.get("bulk_output_performed") is not False
        or top.get("environment") != dict(REQUIRED_GATE_ENVIRONMENT)
        or type(top.get("wave_count")) is not int
        or top["wave_count"] != 96
        or type(top.get("journal_record_count")) is not int
        or top["journal_record_count"] != top["wave_count"]
        or top.get("external_watchdog_contract")
        != _dimension_gate_external_watchdog_contract()
    ):
        raise AllShapeRuntimeError("dimension gate report contract failed")
    for field in (
        "context_sha256",
        "external_policy_authentication_sha256",
        "plan_sha256",
        "run_contract_sha256",
    ):
        _require_sha256(top.get(field), f"dimension gate report {field}")

    cursor = _require_self_hashed_mapping(
        top.get("journal_cursor"),
        digest_field="snapshot_sha256",
        payload_fields={
            "cursor",
            "cursor_digest",
            "format",
            "next_wave_sha256",
            "plan_sha256",
            "version",
        },
        label="dimension gate journal cursor",
    )
    if (
        cursor.get("format") != CURSOR_FORMAT
        or cursor.get("version") != CURSOR_VERSION
        or type(cursor.get("cursor")) is not int
        or cursor["cursor"] != top["wave_count"]
        or cursor.get("next_wave_sha256") is not None
        or cursor.get("plan_sha256") != top["plan_sha256"]
    ):
        raise AllShapeRuntimeError("dimension gate journal cursor changed")
    _require_sha256(cursor.get("cursor_digest"), "dimension gate cursor digest")

    qa = _require_self_hashed_mapping(
        top.get("qa"),
        digest_field="qa_sha256",
        payload_fields={
            "engine_illegal_actions",
            "episodes",
            "exact_primary_replay",
            "forfeits",
            "parent_nonfinite_outputs",
            "parent_selector_illegal_actions",
            "primary_ledger_records",
            "protocol_faults",
            "replay_ledger_records",
            "terminal_reasons",
        },
        label="dimension gate QA",
    )
    reasons = qa.get("terminal_reasons")
    zero_fields = (
        "engine_illegal_actions",
        "forfeits",
        "parent_nonfinite_outputs",
        "parent_selector_illegal_actions",
        "protocol_faults",
    )
    if (
        any(type(qa.get(field)) is not int or qa[field] != 0 for field in zero_fields)
        or type(qa.get("episodes")) is not int
        or qa["episodes"] != 704
        or qa.get("exact_primary_replay") is not True
        or type(qa.get("primary_ledger_records")) is not int
        or qa["primary_ledger_records"] <= 0
        or qa.get("replay_ledger_records") != qa["primary_ledger_records"]
        or not isinstance(reasons, Mapping)
        or set(reasons)
        != {"authoritative-decisive", "authoritative-draw", "horizon"}
        or any(type(value) is not int or value < 0 for value in reasons.values())
        or sum(reasons.values()) != qa["episodes"]
    ):
        raise AllShapeRuntimeError("dimension gate QA contract changed")

    cpu_prewarm = _require_self_hashed_mapping(
        top.get("cpu_prewarm"),
        digest_field="cpu_prewarm_sha256",
        payload_fields={"all16_shapes", "records", "single_threaded_before_executor"},
        label="dimension gate CPU prewarm",
    )
    cpu_records = cpu_prewarm.get("records")
    if (
        cpu_prewarm.get("all16_shapes") is not True
        or cpu_prewarm.get("single_threaded_before_executor") is not True
        or type(cpu_records) is not list
        or len(cpu_records) != len(ALL_GRID_DIMS)
    ):
        raise AllShapeRuntimeError("dimension gate CPU prewarm coverage changed")
    for dims, record in zip(ALL_GRID_DIMS, cpu_records, strict=True):
        if (
            not isinstance(record, Mapping)
            or set(record)
            != {
                "build_counts_sha256",
                "frame_sha256",
                "grid_dims",
                "next_state_sha256",
                "seconds",
            }
            or record.get("grid_dims") != list(dims)
            or type(record.get("frame_sha256")) is not list
            or len(record["frame_sha256"]) != 2
            or not _finite_nonnegative(record.get("seconds"))
        ):
            raise AllShapeRuntimeError("dimension gate CPU prewarm record changed")
        _require_sha256(record.get("build_counts_sha256"), "CPU build counts")
        _require_sha256(record.get("next_state_sha256"), "CPU next state")
        for digest in record["frame_sha256"]:
            _require_sha256(digest, "CPU public frame")

    parent_prewarm = _require_self_hashed_mapping(
        top.get("parent_prewarm"),
        digest_field="parent_prewarm_sha256",
        payload_fields={
            "all32_executables",
            "records",
            "sealed_dynamic_evidence_report_sha256",
            "single_threaded_before_executor",
        },
        label="dimension gate parent prewarm",
    )
    parent_records = parent_prewarm.get("records")
    expected_parent_keys = tuple(
        (dims, batch_size)
        for dims in ALL_GRID_DIMS
        for batch_size in (TAIL_BATCH_SIZE, PARENT_BATCH_SIZE)
    )
    if (
        parent_prewarm.get("all32_executables") is not True
        or parent_prewarm.get("single_threaded_before_executor") is not True
        or parent_prewarm.get("sealed_dynamic_evidence_report_sha256")
        != DYNAMIC_REPORT_SHA256
        or type(parent_records) is not list
        or len(parent_records) != len(expected_parent_keys)
    ):
        raise AllShapeRuntimeError("dimension gate parent prewarm coverage changed")
    for (dims, batch_size), record in zip(
        expected_parent_keys, parent_records, strict=True
    ):
        if (
            not isinstance(record, Mapping)
            or set(record)
            != {
                "action_sha256",
                "batch_size",
                "grid_dims",
                "parent_wave_state_sha256",
                "physical_batches",
                "source_wave_sha256",
            }
            or record.get("grid_dims") != list(dims)
            or type(record.get("batch_size")) is not int
            or record["batch_size"] != batch_size
            or type(record.get("physical_batches")) is not int
            or record["physical_batches"] <= 0
        ):
            raise AllShapeRuntimeError("dimension gate parent prewarm record changed")
        for field in (
            "action_sha256",
            "parent_wave_state_sha256",
            "source_wave_sha256",
        ):
            _require_sha256(record.get(field), f"parent prewarm {field}")

    script = top.get("script_prewarm")
    if (
        not isinstance(script, Mapping)
        or set(script)
        != {
            "compiled_kernel_count",
            "dynamic_grid_dims",
            "fixed_padded_grid_dims",
            "prewarm_actions",
            "seconds",
            "single_threaded_before_executor",
            "source_file_sha256",
        }
        or script.get("compiled_kernel_count") != 2
        or script.get("dynamic_grid_dims") is not True
        or script.get("fixed_padded_grid_dims") != [21, 21]
        or script.get("single_threaded_before_executor") is not True
        or script.get("source_file_sha256")
        != R.EXPECTED_SOURCE_FILES["training/lg45/corpus_rollout.py"]
        or not _finite_nonnegative(script.get("seconds"))
        or type(script.get("prewarm_actions")) is not list
        or len(script["prewarm_actions"]) != 2
        or any(
            type(action) is not list
            or len(action) != 5
            or any(type(value) is not int for value in action)
            or not R._canonical_action_payload(tuple(action), R.GRID_DIMS)
            for action in script["prewarm_actions"]
        )
    ):
        raise AllShapeRuntimeError("dimension gate script prewarm changed")

    resources = top.get("resources")
    if not isinstance(resources, Mapping) or set(resources) != {"gpu", "host", "safety"}:
        raise AllShapeRuntimeError("dimension gate resource schema changed")
    gpu = resources["gpu"]
    if (
        not isinstance(gpu, Mapping)
        or set(gpu)
        != {
            "foreign_gpu_pids",
            "observed_pids",
            "peak_end_to_end_mib",
            "peak_inference_mib",
            "samples",
            "sampling_interval_ms",
        }
        or gpu.get("foreign_gpu_pids") != []
        or type(gpu.get("observed_pids")) is not list
        or type(gpu.get("samples")) is not int
        or gpu["samples"] <= 0
        or gpu.get("sampling_interval_ms") != 100.0
        or type(gpu.get("peak_end_to_end_mib")) is not int
        or not 0 <= gpu["peak_end_to_end_mib"] <= MAX_GATE_OWN_GPU_MEMORY_MIB
        or type(gpu.get("peak_inference_mib")) is not int
        or not 0 <= gpu["peak_inference_mib"] <= gpu["peak_end_to_end_mib"]
    ):
        raise AllShapeRuntimeError("dimension gate GPU telemetry changed")
    host = resources["host"]
    host_fields = {
        "affinity_logical_cpus",
        "disk_free_bytes_at_end",
        "disk_free_bytes_minimum",
        "hard_stop_triggered",
        "io_read_bytes_delta",
        "io_write_bytes_delta",
        "minimum_host_mem_available_bytes",
        "mount",
        "peak_load_average_1m",
        "peak_process_tree_count",
        "peak_process_tree_footprint_bytes",
        "peak_process_tree_rss_bytes",
        "peak_process_tree_swap_bytes",
        "samples",
        "sampling_interval_ms",
    }
    if (
        not isinstance(host, Mapping)
        or set(host) != host_fields
        or type(host.get("affinity_logical_cpus")) is not int
        or host["affinity_logical_cpus"] < CPU_WORKERS
        or host.get("hard_stop_triggered") is not None
        or type(host.get("samples")) is not int
        or host["samples"] <= 0
        or host.get("sampling_interval_ms") != 200.0
        or not isinstance(host.get("mount"), Mapping)
        or any(
            type(host.get(field)) is not int or host[field] < 0
            for field in (
                "disk_free_bytes_at_end",
                "disk_free_bytes_minimum",
                "io_read_bytes_delta",
                "io_write_bytes_delta",
                "minimum_host_mem_available_bytes",
                "peak_process_tree_count",
                "peak_process_tree_footprint_bytes",
                "peak_process_tree_rss_bytes",
                "peak_process_tree_swap_bytes",
            )
        )
        or not _finite_nonnegative(host.get("peak_load_average_1m"))
    ):
        raise AllShapeRuntimeError("dimension gate host telemetry changed")
    safety = _require_self_hashed_mapping(
        resources["safety"],
        digest_field="safety_telemetry_sha256",
        payload_fields={
            "external_watchdog_required",
            "gpu_samples",
            "maximum_gpu_temperature_c",
            "maximum_own_gpu_memory_mib",
            "maximum_process_tree_count",
            "maximum_process_tree_footprint_bytes",
            "maximum_process_tree_rss_bytes",
            "maximum_process_tree_swap_bytes",
            "maximum_total_gpu_memory_mib",
            "minimum_disk_free_bytes",
            "minimum_host_mem_available_bytes",
            "samples",
            "thresholds",
        },
        label="dimension gate safety telemetry",
    )
    expected_thresholds = {
        "max_gpu_temperature_c": MAX_GATE_GPU_TEMPERATURE_C,
        "max_own_gpu_memory_mib": MAX_GATE_OWN_GPU_MEMORY_MIB,
        "max_process_tree_count": MAX_GATE_PROCESS_TREE_COUNT,
        "max_process_tree_footprint_bytes": MAX_GATE_PROCESS_TREE_FOOTPRINT_BYTES,
        "max_process_tree_swap_bytes": MAX_GATE_PROCESS_TREE_SWAP_BYTES,
        "max_total_gpu_memory_mib": MAX_GATE_TOTAL_GPU_MEMORY_MIB,
        "max_wall_seconds": MAX_GATE_WALL_SECONDS,
        "min_disk_free_bytes": MIN_GATE_FREE_DISK_BYTES,
        "min_host_mem_available_bytes": MIN_GATE_MEM_AVAILABLE_BYTES,
    }
    if (
        safety.get("external_watchdog_required") is not True
        or safety.get("thresholds") != expected_thresholds
        or type(safety.get("samples")) is not int
        or safety["samples"] <= 0
        or type(safety.get("gpu_samples")) is not int
        or safety["gpu_samples"] <= 0
        or any(
            type(safety.get(field)) is not int or safety[field] < 0
            for field in (
                "maximum_gpu_temperature_c",
                "maximum_own_gpu_memory_mib",
                "maximum_process_tree_count",
                "maximum_process_tree_footprint_bytes",
                "maximum_process_tree_rss_bytes",
                "maximum_process_tree_swap_bytes",
                "maximum_total_gpu_memory_mib",
                "minimum_disk_free_bytes",
                "minimum_host_mem_available_bytes",
            )
        )
        or safety["minimum_host_mem_available_bytes"] < MIN_GATE_MEM_AVAILABLE_BYTES
        or safety["minimum_disk_free_bytes"] < MIN_GATE_FREE_DISK_BYTES
        or safety["maximum_process_tree_footprint_bytes"]
        >= MAX_GATE_PROCESS_TREE_FOOTPRINT_BYTES
        or safety["maximum_process_tree_swap_bytes"]
        >= MAX_GATE_PROCESS_TREE_SWAP_BYTES
        or safety["maximum_process_tree_count"] > MAX_GATE_PROCESS_TREE_COUNT
        or safety["maximum_own_gpu_memory_mib"] > MAX_GATE_OWN_GPU_MEMORY_MIB
        or safety["maximum_total_gpu_memory_mib"] > MAX_GATE_TOTAL_GPU_MEMORY_MIB
        or safety["maximum_gpu_temperature_c"] >= MAX_GATE_GPU_TEMPERATURE_C
        or safety["minimum_host_mem_available_bytes"]
        > host["minimum_host_mem_available_bytes"]
        or safety["minimum_disk_free_bytes"] > host["disk_free_bytes_minimum"]
        or safety["maximum_process_tree_footprint_bytes"]
        < host["peak_process_tree_footprint_bytes"]
        or safety["maximum_process_tree_rss_bytes"]
        < host["peak_process_tree_rss_bytes"]
        or safety["maximum_process_tree_swap_bytes"]
        < host["peak_process_tree_swap_bytes"]
        or safety["maximum_process_tree_count"] < host["peak_process_tree_count"]
        or safety["maximum_own_gpu_memory_mib"] < gpu["peak_end_to_end_mib"]
        or safety["maximum_total_gpu_memory_mib"] < gpu["peak_end_to_end_mib"]
    ):
        raise AllShapeRuntimeError("dimension gate safety threshold contract failed")

    run = _require_self_hashed_mapping(
        top.get("run"),
        digest_field="run_sha256",
        payload_fields={
            "format",
            "production_ready",
            "resumed_complete_journal",
            "scheduler",
            "version",
        },
        label="dimension gate run envelope",
    )
    if (
        run.get("format") != DIMENSION_GATE_RUN_FORMAT
        or run.get("version") != DIMENSION_GATE_RUN_VERSION
        or run.get("production_ready") is not False
        or type(run.get("resumed_complete_journal")) is not bool
        or not isinstance(run.get("scheduler"), Mapping)
    ):
        raise AllShapeRuntimeError("dimension gate run envelope changed")
    scheduler_result = run["scheduler"]
    if run["resumed_complete_journal"]:
        recovery = _require_self_hashed_mapping(
            scheduler_result,
            digest_field="dimension_gate_recovery_sha256",
            payload_fields={
                "context_sha256",
                "journal_was_already_complete",
                "plan_sha256",
                "run_contract_sha256",
            },
            label="dimension gate recovery",
        )
        if (
            recovery.get("journal_was_already_complete") is not True
            or recovery.get("context_sha256") != top["context_sha256"]
            or recovery.get("plan_sha256") != top["plan_sha256"]
            or recovery.get("run_contract_sha256")
            != top["run_contract_sha256"]
        ):
            raise AllShapeRuntimeError("dimension gate recovery binding changed")
        return

    active = _require_self_hashed_mapping(
        scheduler_result,
        digest_field="dimension_gate_run_sha256",
        payload_fields={
            "context_sha256",
            "elapsed_seconds",
            "external_policy_authentication_sha256",
            "go_for_bulk_generation",
            "host_tasks",
            "journal_cursor",
            "max_turns",
            "nested_executor_free_workers",
            "nested_stage_task_bound",
            "parent_dispatcher",
            "plan_sha256",
            "production_ready",
            "run_contract_sha256",
            "scheduler",
            "script_dispatcher",
            "wave_count",
        },
        label="dimension gate active run",
    )
    if (
        active.get("context_sha256") != top["context_sha256"]
        or active.get("external_policy_authentication_sha256")
        != top["external_policy_authentication_sha256"]
        or active.get("plan_sha256") != top["plan_sha256"]
        or active.get("run_contract_sha256") != top["run_contract_sha256"]
        or active.get("journal_cursor") != cursor
        or active.get("go_for_bulk_generation") is not False
        or active.get("production_ready") is not False
        or active.get("max_turns") != REAL_REHEARSAL_MAX_TURNS
        or active.get("nested_executor_free_workers")
        != CPU_WORKERS - MAX_INFLIGHT_WAVES
        or active.get("nested_stage_task_bound") != MAX_STAGE_TASKS_PER_WAVE
        or active.get("wave_count") != top["wave_count"]
        or not _finite_nonnegative(active.get("elapsed_seconds"))
    ):
        raise AllShapeRuntimeError("dimension gate active run binding changed")

    host_tasks = active.get("host_tasks")
    if (
        not isinstance(host_tasks, Mapping)
        or set(host_tasks)
        != {
            "active_tasks",
            "max_workers",
            "maximum_active_tasks",
            "maximum_outstanding_tasks",
            "outstanding_tasks",
            "submitted_tasks",
        }
        or any(type(value) is not int or value < 0 for value in host_tasks.values())
        or host_tasks.get("active_tasks") != 0
        or host_tasks.get("outstanding_tasks") != 0
        or host_tasks.get("max_workers") != CPU_WORKERS
        or host_tasks.get("maximum_active_tasks", CPU_WORKERS + 1) > CPU_WORKERS
        or host_tasks.get("maximum_outstanding_tasks", 49)
        > MAX_INFLIGHT_WAVES * MAX_STAGE_TASKS_PER_WAVE
        or host_tasks.get("submitted_tasks") <= 0
    ):
        raise AllShapeRuntimeError("dimension gate host-task telemetry changed")
    parent = active.get("parent_dispatcher")
    expected_executables = {
        f"{_shape_id(dims)}-b{batch_size}"
        for dims in ALL_GRID_DIMS
        for batch_size in (TAIL_BATCH_SIZE, PARENT_BATCH_SIZE)
    }
    if (
        not isinstance(parent, Mapping)
        or set(parent)
        != {
            "authenticated_parent_registry",
            "calls",
            "compiled_executables",
            "maximum_active_calls",
            "per_executable_calls",
            "serialized_across_all_executables",
        }
        or parent.get("authenticated_parent_registry") is not True
        or parent.get("serialized_across_all_executables") is not True
        or parent.get("compiled_executables") != 32
        or parent.get("maximum_active_calls") != 1
        or type(parent.get("calls")) is not int
        or parent["calls"] <= 0
        or not isinstance(parent.get("per_executable_calls"), Mapping)
        or set(parent["per_executable_calls"]) != expected_executables
        or any(
            type(value) is not int or value <= 0
            for value in parent["per_executable_calls"].values()
        )
        or sum(parent["per_executable_calls"].values()) != parent["calls"]
    ):
        raise AllShapeRuntimeError("dimension gate parent telemetry changed")
    scripts = active.get("script_dispatcher")
    if (
        not isinstance(scripts, Mapping)
        or set(scripts)
        != {
            "calls",
            "canonical_pass_fast_paths",
            "compiled_kernel_count",
            "compile_seconds",
            "legality_calls",
            "maximum_active_calls",
            "prewarm_calls",
            "signature_rejections",
        }
        or scripts.get("compiled_kernel_count") != 2
        or scripts.get("prewarm_calls") != 2
        or scripts.get("maximum_active_calls") != 1
        or scripts.get("signature_rejections") != 0
        or not _finite_nonnegative(scripts.get("compile_seconds"))
        or any(
            type(scripts.get(field)) is not int or scripts[field] < 0
            for field in (
                "calls",
                "canonical_pass_fast_paths",
                "legality_calls",
            )
        )
    ):
        raise AllShapeRuntimeError("dimension gate script telemetry changed")
    ordered = _require_self_hashed_mapping(
        active.get("scheduler"),
        digest_field="scheduler_sha256",
        payload_fields={
            "calibration_first_submission_committed_prefix",
            "calibration_last_fence",
            "collection_order",
            "commit_order",
            "committed_this_run",
            "format",
            "go_for_bulk_generation",
            "max_inflight_waves",
            "mixed_wave_count",
            "peak_pending_plus_completed",
            "production_ready",
            "start_ordinal",
            "submission_order",
            "version",
        },
        label="dimension gate ordered scheduler",
    )
    start = ordered.get("start_ordinal")
    mixed = ordered.get("mixed_wave_count")
    expected_order = (
        list(range(start, top["wave_count"] + 1))
        if type(start) is int and 1 <= start <= top["wave_count"]
        else None
    )
    if (
        ordered.get("format") != SCHEDULER_FORMAT
        or ordered.get("version") != SCHEDULER_VERSION
        or ordered.get("go_for_bulk_generation") is not False
        or ordered.get("production_ready") is not False
        or ordered.get("calibration_last_fence") is not True
        or type(mixed) is not int
        or not 0 < mixed < top["wave_count"]
        or expected_order is None
        or ordered.get("submission_order") != expected_order
        or ordered.get("commit_order") != expected_order
        or type(ordered.get("collection_order")) is not list
        or sorted(ordered["collection_order"]) != expected_order
        or type(ordered.get("committed_this_run")) is not int
        or ordered["committed_this_run"] != len(expected_order)
        or ordered.get("max_inflight_waves") != MAX_INFLIGHT_WAVES
        or type(ordered.get("peak_pending_plus_completed")) is not int
        or not 1 <= ordered["peak_pending_plus_completed"] <= MAX_INFLIGHT_WAVES
        or ordered.get("calibration_first_submission_committed_prefix")
        != max(mixed, start - 1)
    ):
        raise AllShapeRuntimeError("dimension gate ordered scheduler changed")


def _dimension_gate_external_watchdog_contract() -> dict[str, Any]:
    payload = {
        "independent_parent_process": True,
        "sampling_interval_ms": 100,
        "stop_if_foreign_gpu_pid": True,
        "stop_if_gpu_temperature_c_at_least": MAX_GATE_GPU_TEMPERATURE_C,
        "stop_if_host_mem_available_below_bytes": MIN_GATE_MEM_AVAILABLE_BYTES,
        "stop_if_own_gpu_memory_above_mib": MAX_GATE_OWN_GPU_MEMORY_MIB,
        "stop_if_process_tree_count_above": MAX_GATE_PROCESS_TREE_COUNT,
        "stop_if_process_tree_footprint_at_least_bytes": (
            MAX_GATE_PROCESS_TREE_FOOTPRINT_BYTES
        ),
        "stop_if_process_tree_swap_at_least_bytes": (
            MAX_GATE_PROCESS_TREE_SWAP_BYTES
        ),
        "stop_if_total_gpu_memory_above_mib": MAX_GATE_TOTAL_GPU_MEMORY_MIB,
        "stop_if_wall_seconds_at_least": MAX_GATE_WALL_SECONDS,
    }
    return {**payload, "watchdog_contract_sha256": identity_sha256(payload)}


def _conservative_gate_safety_telemetry(
    safety: Mapping[str, Any],
    host: Mapping[str, Any],
    gpu: Mapping[str, Any],
) -> dict[str, Any]:
    payload = copy.deepcopy(dict(safety))
    payload.pop("safety_telemetry_sha256", None)
    payload["minimum_host_mem_available_bytes"] = min(
        payload["minimum_host_mem_available_bytes"],
        host["minimum_host_mem_available_bytes"],
    )
    payload["minimum_disk_free_bytes"] = min(
        payload["minimum_disk_free_bytes"], host["disk_free_bytes_minimum"]
    )
    payload["maximum_process_tree_footprint_bytes"] = max(
        payload["maximum_process_tree_footprint_bytes"],
        host["peak_process_tree_footprint_bytes"],
    )
    payload["maximum_process_tree_rss_bytes"] = max(
        payload["maximum_process_tree_rss_bytes"],
        host["peak_process_tree_rss_bytes"],
    )
    payload["maximum_process_tree_swap_bytes"] = max(
        payload["maximum_process_tree_swap_bytes"],
        host["peak_process_tree_swap_bytes"],
    )
    payload["maximum_process_tree_count"] = max(
        payload["maximum_process_tree_count"],
        host["peak_process_tree_count"],
    )
    payload["maximum_own_gpu_memory_mib"] = max(
        payload["maximum_own_gpu_memory_mib"], gpu["peak_end_to_end_mib"]
    )
    payload["maximum_total_gpu_memory_mib"] = max(
        payload["maximum_total_gpu_memory_mib"], gpu["peak_end_to_end_mib"]
    )
    return {**payload, "safety_telemetry_sha256": identity_sha256(payload)}


def _run_dimension_gate_child_unattested(
    repository: str | Path,
    journal_root: str | Path,
    report_path: str | Path,
    *,
    resume: bool = False,
    confirm_single_dimension_gate: bool = False,
) -> dict[str, Any]:
    """Run one bounded all-shape gate; never produce/admit corpus data."""

    raise AllShapeRuntimeError(
        "unattested dimension-gate child execution is disabled"
    )

    if confirm_single_dimension_gate is not True:
        raise AllShapeRuntimeError(
            "explicit --confirm-single-dimension-gate authorization is required"
        )
    if type(resume) is not bool:
        raise AllShapeRuntimeError("dimension gate resume flag changed")
    repository_path = Path(repository).resolve()
    journal_path = Path(journal_root).absolute()
    report = Path(report_path).absolute()
    if (
        report.is_symlink()
        or report.exists()
        or report.parent.is_symlink()
        or not report.parent.is_dir()
        or report == journal_path
        or report.is_relative_to(journal_path)
    ):
        raise AllShapeRuntimeError("dimension gate report path is occupied/unsafe")
    if Path(os.sys.executable).resolve() != RT.expected_python(
        repository_path
    ).resolve():
        raise AllShapeRuntimeError("dimension gate is not running under .venv-train")
    if any(
        os.environ.get(name) != value
        for name, value in REQUIRED_GATE_ENVIRONMENT.items()
    ):
        raise AllShapeRuntimeError("dimension gate CUDA/JAX environment changed")
    if len(os.sched_getaffinity(0)) < CPU_WORKERS:
        raise AllShapeRuntimeError("dimension gate lacks 24 CPU-affinity lanes")
    available = R._meminfo_value("MemAvailable")
    if available is None or available < MIN_GATE_MEM_AVAILABLE_BYTES:
        raise AllShapeRuntimeError("dimension gate starts below 32 GiB MemAvailable")
    if shutil.disk_usage(report.parent).free < MIN_GATE_FREE_DISK_BYTES:
        raise AllShapeRuntimeError("dimension gate starts below 5 GiB free disk")

    plan = build_allshape_plan(
        repository_path,
        DIMENSION_GATE_TARGET_ACTOR_TURNS,
        representative=True,
    )
    lease = AllShapeJournalLease(journal_path, resume=resume)
    host_monitor: R.HostResourceMonitor | None = None
    gpu_monitor: B.GPUMemoryMonitor | None = None
    try:
        cpu_devices = jax.devices("cpu")
        if len(cpu_devices) != 1:
            raise AllShapeRuntimeError("dimension gate requires one CPU backend")
        cpu_device = cpu_devices[0]
        safety = DimensionGateSafetySampler(report.parent)
        host_monitor = R.HostResourceMonitor(report.parent)
        host_monitor.start()
        host_monitor.raise_if_failed()
        safety.check(force_gpu=True)
        boards = materialize_dimension_gate_boards(
            plan["dimension_gate_manifest"], cpu_device=cpu_device
        )
        host_monitor.raise_if_failed()
        safety.check()
        with tempfile.TemporaryDirectory(
            prefix="lg45-allshape-dimension-gate-", dir="/tmp"
        ) as temporary:
            external_registry = _prepare_authenticated_external_policy_registry(
                repository_path, Path(temporary)
            )
            with external_registry._lock:
                for policy_id in ("run3", "a9", "run42"):
                    _require_authenticated_external_runtime(
                        external_registry, policy_id
                    )
            host_monitor.raise_if_failed()
            safety.check(force_gpu=True)
            gpu_monitor = B.GPUMemoryMonitor(interval_seconds=0.1)
            gpu_monitor.start()
            parent_registry = SerializedShapeDispatcherRegistry.load_authenticated(
                repository_path, platform="gpu"
            )
            host_monitor.raise_if_failed()
            safety.check(force_gpu=True)
            context = AllShapeExecutionContext.for_dimension_gate(
                parent_registry,
                plan,
                repository=repository_path,
                boards=boards,
                cpu_device=cpu_device,
            )
            host_monitor.raise_if_failed()
            safety.check()
            cpu_prewarm = _prewarm_allshape_cpu_kernels(
                context, cpu_device=cpu_device, safety=safety
            )
            script_dispatcher = R.SerializedScriptKernelDispatcher(cpu_device)
            script_prewarm = _prewarm_allshape_script_kernels(
                context, script_dispatcher, cpu_device=cpu_device
            )
            script_runtime = _authenticate_script_runtime(script_dispatcher)
            gpu_monitor.mark_inference()
            parent_prewarm = _prewarm_allshape_parent_executables(
                context, cpu_device=cpu_device, safety=safety
            )
            host_monitor.raise_if_failed()
            safety.check(force_gpu=True)
            run_contract = build_dimension_gate_run_contract(
                context,
                external_registry,
                script_prewarm,
                script_runtime,
                max_turns=REAL_REHEARSAL_MAX_TURNS,
            )
            with AllShapeWaveJournal(
                journal_path,
                plan,
                repository=repository_path,
                run_contract=run_contract,
                resume=resume,
                lease=lease,
            ) as journal:

                def abort_check() -> None:
                    host_monitor.raise_if_failed()
                    safety.check()

                if journal.committed_waves < len(plan["waves"]):
                    scheduler_result = _run_authenticated_dimension_gate_scheduler(
                        context,
                        journal,
                        external_registry,
                        script_runtime,
                        script_prewarm,
                        cpu_device=cpu_device,
                        max_turns=REAL_REHEARSAL_MAX_TURNS,
                        abort_check=abort_check,
                    )
                    resumed_complete = False
                else:
                    _validate_journal_context_prefix(context, journal)
                    scheduler_payload = {
                        "context_sha256": context.context_sha256,
                        "journal_was_already_complete": True,
                        "plan_sha256": context.plan_sha256,
                        "run_contract_sha256": run_contract[
                            "run_contract_sha256"
                        ],
                    }
                    scheduler_result = {
                        **scheduler_payload,
                        "dimension_gate_recovery_sha256": identity_sha256(
                            scheduler_payload
                        ),
                    }
                    resumed_complete = True
                journal_records = journal.records
                journal_cursor = journal.cursor_snapshot()
            run_payload = {
                "format": DIMENSION_GATE_RUN_FORMAT,
                "production_ready": False,
                "resumed_complete_journal": resumed_complete,
                "scheduler": scheduler_result,
                "version": DIMENSION_GATE_RUN_VERSION,
            }
            run_result = {
                **run_payload,
                "run_sha256": identity_sha256(run_payload),
            }
            qa = _dimension_gate_qa_summary(journal_records, plan)
            safety_checkpoint = safety.telemetry()
            gpu_telemetry = gpu_monitor.stop()
            gpu_monitor = None
        host_telemetry = host_monitor.stop()
        host_monitor = None
        safety_telemetry = _conservative_gate_safety_telemetry(
            safety_checkpoint, host_telemetry, gpu_telemetry
        )
        payload = {
            "bulk_output_performed": False,
            "context_sha256": context.context_sha256,
            "cpu_prewarm": cpu_prewarm,
            "environment": dict(REQUIRED_GATE_ENVIRONMENT),
            "external_policy_authentication_sha256": (
                external_registry.authentication_sha256
            ),
            "external_watchdog_contract": (
                _dimension_gate_external_watchdog_contract()
            ),
            "format": DIMENSION_GATE_REPORT_FORMAT,
            "go_for_bulk_generation": False,
            "journal_cursor": journal_cursor,
            "journal_record_count": len(journal_records),
            "parent_prewarm": parent_prewarm,
            "plan_sha256": plan["plan_sha256"],
            "production_ready": False,
            "qa": qa,
            "resources": {
                "gpu": gpu_telemetry,
                "host": host_telemetry,
                "safety": safety_telemetry,
            },
            "run": run_result,
            "run_contract_sha256": run_contract["run_contract_sha256"],
            "script_prewarm": script_prewarm,
            "version": DIMENSION_GATE_REPORT_VERSION,
            "wave_count": len(plan["waves"]),
        }
        sealed = {**payload, "report_sha256": identity_sha256(payload)}
        validate_dimension_gate_report(sealed)
        _write_journal_json_atomic(report, sealed)
        reopened = B._strict_json(report)
        validate_dimension_gate_report(reopened)
        if reopened != sealed:
            raise AllShapeRuntimeError("reopened dimension gate report changed")
        return reopened
    except BaseException as error:
        if gpu_monitor is not None:
            try:
                gpu_monitor.stop()
            except BaseException as stop_error:
                if hasattr(error, "add_note"):
                    error.add_note(
                        "GPU monitor finalization also failed: "
                        f"{type(stop_error).__name__}: {stop_error}"
                    )
        if host_monitor is not None:
            try:
                host_monitor.stop()
            except BaseException as stop_error:
                if hasattr(error, "add_note"):
                    error.add_note(
                        "host monitor finalization also failed: "
                        f"{type(stop_error).__name__}: {stop_error}"
                    )
        raise
    finally:
        lease.close()


def run_dimension_gate_rehearsal(*args: Any, **kwargs: Any) -> dict[str, Any]:
    del args, kwargs
    raise AllShapeRuntimeError(
        "direct dimension-gate execution is disabled; an independently "
        "attested parent watchdog is not yet sealed"
    )


def build_dimension_gate_run_contract(
    context: AllShapeExecutionContext,
    external_registry: _AuthenticatedExternalPolicyRegistry,
    script_prewarm: Mapping[str, Any],
    script_runtime: _AuthenticatedScriptRuntime,
    *,
    max_turns: int = REAL_REHEARSAL_MAX_TURNS,
) -> dict[str, Any]:
    if (
        not isinstance(context, AllShapeExecutionContext)
        or not context.registry.rehearsal_authenticated
        or type(external_registry) is not _AuthenticatedExternalPolicyRegistry
        or external_registry._authority
        is not _AUTHENTICATED_EXTERNAL_POLICY_REGISTRY
        or type(script_runtime) is not _AuthenticatedScriptRuntime
        or not isinstance(script_prewarm, Mapping)
        or max_turns != REAL_REHEARSAL_MAX_TURNS
    ):
        raise AllShapeRuntimeError("run-contract dependencies changed")
    with external_registry._lock:
        for policy_id in ("run3", "a9", "run42"):
            _require_authenticated_external_runtime(
                external_registry, policy_id
            )
    report = copy.deepcopy(dict(script_prewarm))
    telemetry = script_runtime.telemetry()
    if (
        set(report)
        != {
            "compiled_kernel_count",
            "dynamic_grid_dims",
            "fixed_padded_grid_dims",
            "prewarm_actions",
            "seconds",
            "single_threaded_before_executor",
            "source_file_sha256",
        }
        or type(report.get("seconds")) not in (int, float)
        or report["seconds"] < 0
    ):
        raise AllShapeRuntimeError("script prewarm report ABI changed")
    script = {
        "compiled_kernel_count": report["compiled_kernel_count"],
        "dynamic_grid_dims": report["dynamic_grid_dims"],
        "fixed_padded_grid_dims": report["fixed_padded_grid_dims"],
        "prewarm_actions": report["prewarm_actions"],
        "prewarm_calls": telemetry.get("prewarm_calls"),
        "signature_rejections": telemetry.get("signature_rejections"),
        "single_threaded_before_executor": report[
            "single_threaded_before_executor"
        ],
        "source_file_sha256": report["source_file_sha256"],
    }
    plan = _thaw_json(context._plan)
    assignment = _thaw_json(context._assignment)
    identity_contract = {
        "context_sha256": context.context_sha256,
        "max_turns": max_turns,
        "plan_sha256": context.plan_sha256,
    }
    wave_execution_bindings = []
    for wave in plan["waves"]:
        ordinal = wave["wave_ordinal"]
        board_binding_sha256 = context.bind_wave(ordinal).binding_sha256
        binding_payload = {
            "fresh_initial_state_sha256": _expected_fresh_wave_state_sha256(
                wave,
                assignment,
                identity_contract,
                wave_board_binding_sha256=board_binding_sha256,
            ),
            "ordinal": ordinal,
            "wave_board_binding_sha256": board_binding_sha256,
            "wave_sha256": wave["wave_sha256"],
        }
        wave_execution_bindings.append(
            {
                **binding_payload,
                "wave_execution_binding_sha256": identity_sha256(
                    binding_payload
                ),
            }
        )
    payload = {
        "assignment_manifest_sha256": context.assignment_manifest_sha256,
        "context_sha256": context.context_sha256,
        "external_policy_authentication_sha256": (
            external_registry.authentication_sha256
        ),
        "format": RUN_CONTRACT_FORMAT,
        "go_for_bulk_generation": False,
        "host_execution": {
            "calibration_last_submission_fence": True,
            "cpu_workers": CPU_WORKERS,
            "max_inflight_waves": MAX_INFLIGHT_WAVES,
            "max_stage_tasks_per_wave": MAX_STAGE_TASKS_PER_WAVE,
            "one_shared_executor": True,
            "ordered_fsynced_journal": True,
            "primary_then_fresh_replay_per_wave": True,
        },
        "max_turns": max_turns,
        "parent_execution": {
            "b1_b16_native_shape_only": True,
            "compiled_executables": 32,
            "dynamic_evidence_report_sha256": DYNAMIC_REPORT_SHA256,
            "one_global_serialized_dispatcher": True,
        },
        "plan_sha256": context.plan_sha256,
        "production_ready": False,
        "script_kernel": script,
        "source_production_manifest_sha256": plan[
            "source_production_manifest_sha256"
        ],
        "version": RUN_CONTRACT_VERSION,
        "wave_execution_bindings": wave_execution_bindings,
    }
    contract = {**payload, "run_contract_sha256": identity_sha256(payload)}
    _validate_run_contract_envelope(contract, plan)
    return contract


def _call_bound_external_session(
    coordinator: CompleteEpisodeWave,
    prepared: PreparedEngineRound,
    key: tuple[EpisodeLaneIdentity, int],
    bound: BoundExternalSession,
    session: _AuthenticatedExternalSession,
    frame: W.WireFrame,
    cpu_device: Any,
    script_runtime: _AuthenticatedScriptRuntime,
) -> ExternalActionReceipt:
    if (
        type(coordinator) is not CompleteEpisodeWave
        or type(bound) is not BoundExternalSession
        or bound._authority is not coordinator._external_session_authority
        or type(prepared) is not PreparedEngineRound
        or coordinator._prepared is not prepared
        or bound.seat not in (0, 1)
        or key != (bound.lane, bound.seat)
        or bound.lane not in prepared.active_lanes
        or not isinstance(coordinator._external_bindings, Mapping)
        or coordinator._external_bindings.get(key) is not bound
        or bound.lane not in prepared.frames
        or prepared.frames[bound.lane][bound.seat] is not frame
    ):
        raise AllShapeRuntimeError("external session lacks bound provenance")
    raw = session.require(bound, script_runtime)
    action, _, _ = script_runtime.call(raw, frame, cpu_device)
    if session.require(bound, script_runtime) is not raw:
        raise AllShapeRuntimeError("external raw session identity changed")
    if (
        type(action) is not tuple
        or len(action) != 5
        or any(type(value) is not int for value in action)
    ):
        raise AllShapeRuntimeError("external public-session action ABI changed")
    return coordinator._register_external_action(
        prepared,
        key,
        bound,
        action,
        frame,
        _authority=_EXTERNAL_ACTION_AUTHORITY,
    )


def _open_allshape_external_sessions(
    coordinator: CompleteEpisodeWave,
    external_registry: _AuthenticatedExternalPolicyRegistry,
    script_runtime: _AuthenticatedScriptRuntime,
    cpu_device: Any,
    abort_check: Any,
) -> tuple[
    dict[tuple[EpisodeLaneIdentity, int], _AuthenticatedExternalSession],
    dict[tuple[EpisodeLaneIdentity, int], str],
    dict[tuple[EpisodeLaneIdentity, int], BoundExternalSession],
]:
    if (
        type(coordinator) is not CompleteEpisodeWave
        or type(external_registry) is not _AuthenticatedExternalPolicyRegistry
        or external_registry._authority
        is not _AUTHENTICATED_EXTERNAL_POLICY_REGISTRY
        or type(script_runtime) is not _AuthenticatedScriptRuntime
    ):
        raise AllShapeRuntimeError(
            "all-shape executor requires authenticated policy registry"
        )
    _require_authenticated_external_registry(external_registry)
    if (
        script_runtime.require().cpu_device is not cpu_device
        or getattr(cpu_device, "platform", None) != "cpu"
    ):
        raise AllShapeRuntimeError("all-shape script runtime device changed")
    sessions = {}
    policies = {}
    bindings = {}
    try:
        for lane in coordinator.lanes:
            for seat, policy_id in enumerate(lane.policies_by_seat):
                abort_check()
                if policy_id == "lg45-parent":
                    continue
                slot = (lane, seat)
                bound = coordinator._mint_external_session_binding(
                    lane,
                    seat,
                    policy_id,
                    _authority=_EXTERNAL_ACTION_AUTHORITY,
                )
                with jax.default_device(cpu_device):
                    sessions[slot] = _open_authenticated_external_session(
                        coordinator,
                        external_registry,
                        bound,
                        grid_dims=coordinator.parent.grid_dims,
                        script_runtime=script_runtime,
                    )
                policies[slot] = policy_id
                bindings[slot] = bound
                abort_check()
    except BaseException as error:
        try:
            _close_authenticated_external_sessions(
                sessions, policies, bindings, script_runtime
            )
        except BaseException as close_error:
            if hasattr(error, "add_note"):
                error.add_note(
                    "external open rollback also failed: "
                    f"{type(close_error).__name__}: {close_error}"
                )
        raise
    if set(bindings) != set(sessions) or set(policies) != set(sessions):
        _close_authenticated_external_sessions(
            sessions, policies, bindings, script_runtime
        )
        raise AllShapeRuntimeError("external session provenance coverage changed")
    try:
        coordinator.bind_external_sessions(bindings)
    except BaseException:
        _close_authenticated_external_sessions(
            sessions, policies, bindings, script_runtime
        )
        raise
    return sessions, policies, bindings


def _close_authenticated_external_sessions(
    sessions: Mapping[
        tuple[EpisodeLaneIdentity, int], _AuthenticatedExternalSession
    ],
    policies: Mapping[tuple[EpisodeLaneIdentity, int], str],
    bindings: Mapping[
        tuple[EpisodeLaneIdentity, int], BoundExternalSession
    ],
    script_runtime: _AuthenticatedScriptRuntime,
) -> dict[str, Any]:
    """Close only exact authenticated raws and still drain on validation failure."""

    errors = []
    native_peak: dict[str, list[int]] = {}
    if set(sessions) != set(policies) or set(sessions) != set(bindings):
        errors.append("external close maps changed coverage")
    try:
        _require_frozen_external_call_path_symbols()
    except BaseException as error:
        errors.append(f"call path {type(error).__name__}: {error}")
    for slot, wrapped in sessions.items():
        bound = bindings.get(slot)
        policy_id = policies.get(slot)
        raw = (
            wrapped.raw
            if type(wrapped) is _AuthenticatedExternalSession
            else wrapped
            if type(wrapped)
            in (
                _FROZEN_SCRIPT_PUBLIC_SESSION_TYPE,
                _FROZEN_NATIVE_PUBLIC_SESSION_TYPE,
            )
            else None
        )
        try:
            if (
                type(bound) is not BoundExternalSession
                or slot != (bound.lane, bound.seat)
                or policy_id != bound.policy_id
                or type(wrapped) is not _AuthenticatedExternalSession
                or wrapped.require(bound, script_runtime) is not raw
            ):
                raise AllShapeRuntimeError(
                    "external close lost its authenticated binding"
                )
        except BaseException as error:
            errors.append(
                f"{slot}: provenance {type(error).__name__}: {error}"
            )
        stored_harness = (
            wrapped.native_harness
            if type(wrapped) is _AuthenticatedExternalSession
            else None
        )
        stored_process = (
            wrapped.native_process
            if type(wrapped) is _AuthenticatedExternalSession
            else None
        )
        raw_harness = (
            raw._harness
            if type(raw) is _FROZEN_NATIVE_PUBLIC_SESSION_TYPE
            else None
        )
        raw_process = (
            raw_harness.process
            if type(raw_harness) is _FROZEN_SUBMISSION_HARNESS_TYPE
            else None
        )
        harnesses = []
        for label, harness, expected_process in (
            ("stored", stored_harness, stored_process),
            (
                "raw",
                raw_harness,
                raw_process,
            ),
        ):
            if harness is None:
                continue
            if type(harness) is not _FROZEN_SUBMISSION_HARNESS_TYPE:
                errors.append(f"{slot}: {label} native close harness changed")
                continue
            if (
                expected_process is not None
                and harness.process is not expected_process
            ):
                errors.append(
                    f"{slot}: {label} native harness/process binding changed"
                )
            if all(candidate is not harness for candidate in harnesses):
                harnesses.append(harness)

        processes = []
        for process in (
            stored_process,
            *(harness.process for harness in harnesses),
        ):
            if process is None:
                continue
            if type(process) is not _FROZEN_POPEN_TYPE:
                errors.append(f"{slot}: native process identity changed")
                continue
            if all(candidate is not process for candidate in processes):
                processes.append(process)

        for harness in harnesses:
            try:
                _FROZEN_SUBMISSION_HARNESS_CLOSE(harness)
                if (
                    type(raw) is _FROZEN_NATIVE_PUBLIC_SESSION_TYPE
                    and raw._harness is harness
                ):
                    raw._closed = True
            except BaseException as error:
                errors.append(f"{slot}: close {type(error).__name__}: {error}")
            peak = harness.peak_rss_bytes
            if type(peak) is int:
                native_peak.setdefault(str(policy_id), []).append(peak)
            try:
                closed = bool(
                    _FROZEN_SUBMISSION_HARNESS_CLOSED_CLEANLY(harness)
                )
            except BaseException:
                closed = False
            if not closed:
                errors.append(f"{slot}: native process did not close cleanly")

        for process in processes:
            try:
                if _FROZEN_POPEN_POLL(process) is None:
                    errors.append(
                        f"{slot}: native process required direct cleanup"
                    )
                    if process.stdin is not None and not process.stdin.closed:
                        process.stdin.close()
                    try:
                        _FROZEN_POPEN_WAIT(
                            process,
                            timeout=(
                                _FROZEN_DEFAULT_HARNESS_CONFIG.shutdown_timeout_s
                            ),
                        )
                    except _FROZEN_TIMEOUT_EXPIRED_TYPE:
                        _FROZEN_POPEN_TERMINATE(process)
                        try:
                            _FROZEN_POPEN_WAIT(
                                process,
                                timeout=(
                                    _FROZEN_DEFAULT_HARNESS_CONFIG.shutdown_timeout_s
                                ),
                            )
                        except _FROZEN_TIMEOUT_EXPIRED_TYPE:
                            _FROZEN_POPEN_KILL(process)
                            _FROZEN_POPEN_WAIT(process)
            except BaseException as error:
                errors.append(
                    f"{slot}: direct process cleanup "
                    f"{type(error).__name__}: {error}"
                )

        native_expected = (
            type(wrapped) is _AuthenticatedExternalSession
            and wrapped.policy_id in ("run3", "a9", "run42")
        )
        if native_expected:
            if (
                type(raw) is not _FROZEN_NATIVE_PUBLIC_SESSION_TYPE
                or stored_harness is not raw_harness
                or stored_process is not raw_process
                or raw._closed is not True
            ):
                errors.append(
                    f"{slot}: native raw/harness/process close binding changed"
                )
        elif (
            type(raw) is not _FROZEN_SCRIPT_PUBLIC_SESSION_TYPE
            or stored_harness is not None
            or stored_process is not None
        ):
            errors.append(f"{slot}: external raw session type changed")
    try:
        _require_frozen_external_call_path_symbols()
        script_runtime.require()
    except BaseException as error:
        errors.append(f"post-close call path {type(error).__name__}: {error}")
    if errors:
        raise AllShapeRuntimeError("; ".join(errors))
    return {
        "all_native_processes_closed_cleanly": True,
        "native_peak_rss_bytes": {
            policy: {
                "maximum": max(values),
                "sessions": len(values),
                "sum": sum(values),
            }
            for policy, values in sorted(native_peak.items())
        },
    }


def _close_allshape_session_subset(
    sessions: dict[
        tuple[EpisodeLaneIdentity, int], _AuthenticatedExternalSession
    ],
    policies: dict[tuple[EpisodeLaneIdentity, int], str],
    bindings: dict[tuple[EpisodeLaneIdentity, int], BoundExternalSession],
    slots: Sequence[tuple[EpisodeLaneIdentity, int]],
    script_runtime: _AuthenticatedScriptRuntime,
) -> dict[str, Any]:
    """Remove ownership before close so a failed close is never retried."""

    ordered = tuple(slots)
    if (
        len(set(ordered)) != len(ordered)
        or any(
            slot not in sessions or slot not in policies or slot not in bindings
            for slot in ordered
        )
    ):
        raise AllShapeRuntimeError("external close subset changed")
    closing = {slot: sessions.pop(slot) for slot in ordered}
    closing_policies = {slot: policies.pop(slot) for slot in ordered}
    closing_bindings = {slot: bindings.pop(slot) for slot in ordered}
    report = _close_authenticated_external_sessions(
        closing, closing_policies, closing_bindings, script_runtime
    )
    if report.get("all_native_processes_closed_cleanly") is not True:
        raise AllShapeRuntimeError("external session closure was not clean")
    payload = {
        "closed": [
            {
                "lane_identity_sha256": lane.identity_sha256,
                "policy_id": closing_policies[(lane, seat)],
                "seat": seat,
                "session_binding_sha256": closing_bindings[
                    (lane, seat)
                ].session_binding_sha256,
            }
            for lane, seat in ordered
        ],
        "report": report,
    }
    return {**payload, "closure_sha256": identity_sha256(payload)}


def execute_complete_episode_wave(
    coordinator: CompleteEpisodeWave,
    *,
    external_registry: _AuthenticatedExternalPolicyRegistry,
    script_runtime: _AuthenticatedScriptRuntime,
    cpu_device: Any,
    executor: ThreadPoolExecutor,
    task_tracker: R.HostTaskTracker,
    abort_check: Any = None,
) -> dict[str, Any]:
    """Run one fresh wave until every lane terminates or reaches its horizon."""

    if (
        type(coordinator) is not CompleteEpisodeWave
        or type(external_registry) is not _AuthenticatedExternalPolicyRegistry
        or external_registry._authority
        is not _AUTHENTICATED_EXTERNAL_POLICY_REGISTRY
        or type(script_runtime) is not _AuthenticatedScriptRuntime
        or getattr(cpu_device, "platform", None) != "cpu"
        or not isinstance(executor, ThreadPoolExecutor)
        or getattr(executor, "_max_workers", None) != CPU_WORKERS
        or not isinstance(task_tracker, R.HostTaskTracker)
    ):
        if type(coordinator) is CompleteEpisodeWave:
            coordinator.poison("wave-executor-dependency-failed")
        raise AllShapeRuntimeError("all-shape wave executor dependency changed")
    try:
        _require_authenticated_external_registry(external_registry)
        if script_runtime.require().cpu_device is not cpu_device:
            raise AllShapeRuntimeError(
                "all-shape wave script runtime device changed"
            )
    except BaseException:
        coordinator.poison("wave-executor-authentication-failed")
        raise
    initial_state = coordinator.state()
    parent_batches = initial_state.get("parent", {}).get("batch_states", ())
    if (
        initial_state.get("rounds") != 0
        or initial_state.get("logical_actor_turns") != 0
        or initial_state.get("ledger_records") != 0
        or initial_state.get("poisoned") is not False
        or any(batch.get("initialized") is not False for batch in parent_batches)
    ):
        coordinator.poison("nonfresh-execution-start")
        raise AllShapeRuntimeError("wave execution did not start with fresh public carry")
    fresh_initial_state_sha256 = initial_state["replay_state_sha256"]
    check_abort = (lambda: None) if abort_check is None else abort_check
    sessions: dict[
        tuple[EpisodeLaneIdentity, int], _AuthenticatedExternalSession
    ] = {}
    policies: dict[tuple[EpisodeLaneIdentity, int], str] = {}
    bindings: dict[tuple[EpisodeLaneIdentity, int], BoundExternalSession] = {}
    opened_sessions = 0
    closed_sessions = 0
    actor_calls = 0
    frame_calls = 0
    closure_reports = []
    try:
        sessions, policies, bindings = _open_allshape_external_sessions(
            coordinator,
            external_registry,
            script_runtime,
            cpu_device,
            check_abort,
        )
        opened_sessions = len(sessions)
        while coordinator.active_lanes:
            check_abort()
            prepared = coordinator.prepare_engine_round(
                cpu_device=cpu_device,
                executor=executor,
                task_tracker=task_tracker,
            )
            active_before = prepared.active_lanes
            frames = prepared.frames
            frame_calls += 2 * len(active_before)
            active_set = set(active_before)
            external_slots = tuple(
                slot for slot in sessions if slot[0] in active_set
            )
            actor_futures = _submit_allshape_tracked(
                executor,
                task_tracker,
                (
                    (
                        _call_bound_external_session,
                        (
                            coordinator,
                            prepared,
                            slot,
                            bindings[slot],
                            sessions[slot],
                            frames[slot[0]][slot[1]],
                            cpu_device,
                            script_runtime,
                        ),
                    )
                    for slot in external_slots
                ),
            )
            try:
                parent_actions = coordinator.act_parent(prepared)
            except BaseException:
                _drain_allshape_futures(actor_futures)
                raise
            actor_results = R._resolve_all(actor_futures)
            actor_calls += len(parent_actions) + len(actor_results)
            if any(
                not isinstance(receipt, ExternalActionReceipt)
                for receipt in actor_results
            ):
                raise AllShapeRuntimeError("external actor result type changed")
            turns = coordinator.authorize_engine_turns(prepared)
            done_before = set(coordinator.done)
            coordinator.commit_engine_round(
                prepared,
                turns,
                cpu_device=cpu_device,
                executor=executor,
                task_tracker=task_tracker,
            )
            newly_done = set(coordinator.done) - done_before
            closing = tuple(slot for slot in sessions if slot[0] in newly_done)
            if closing:
                closed_sessions += len(closing)
                closure_reports.append(
                    _close_allshape_session_subset(
                        sessions,
                        policies,
                        bindings,
                        closing,
                        script_runtime,
                    )
                )
            check_abort()
        final = coordinator.state()
        if final["poisoned"] or not final["all_lanes_complete"]:
            raise AllShapeRuntimeError("all-shape wave returned before lane completion")
    except BaseException as error:
        coordinator.poison("wave-execution-failed")
        if sessions:
            remaining = tuple(sessions)
            closed_sessions += len(remaining)
            try:
                _close_allshape_session_subset(
                    sessions,
                    policies,
                    bindings,
                    remaining,
                    script_runtime,
                )
            except BaseException as close_error:
                if hasattr(error, "add_note"):
                    error.add_note(
                        "external finalization also failed: "
                        f"{type(close_error).__name__}: {close_error}"
                    )
        raise
    if sessions:
        remaining = tuple(sessions)
        closed_sessions += len(remaining)
        try:
            closure_reports.append(
                _close_allshape_session_subset(
                    sessions,
                    policies,
                    bindings,
                    remaining,
                    script_runtime,
                )
            )
        except BaseException:
            coordinator.poison("final-session-close-failed")
            raise
    if (
        opened_sessions != closed_sessions
        or sessions
        or policies
        or bindings
        or actor_calls != frame_calls
        or actor_calls != coordinator.logical_actor_turns
        or any(
            report.get("report", {}).get("all_native_processes_closed_cleanly")
            is not True
            for report in closure_reports
        )
    ):
        coordinator.poison("wave-accounting-failed")
        raise AllShapeRuntimeError("external session lifetime accounting changed")
    payload = {
        "actor_calls": actor_calls,
        "all_lanes_complete": True,
        "closed_external_sessions": closed_sessions,
        "closure_reports": closure_reports,
        "execution_instance_nonce": coordinator.execution_instance_nonce,
        "execution_role": coordinator.execution_role,
        "frame_calls": frame_calls,
        "fresh_initial_state_sha256": fresh_initial_state_sha256,
        "opened_external_sessions": opened_sessions,
        "state": final,
    }
    return {**payload, "wave_execution_sha256": identity_sha256(payload)}


@dataclass(frozen=True)
class FreshWaveExecutionPair:
    wave_ordinal: int
    wave_sha256: str
    primary: Mapping[str, Any]
    replay: Mapping[str, Any]
    _authority: Any


def _validate_fresh_wave_execution_pair(
    pair: FreshWaveExecutionPair,
    wave: Mapping[str, Any],
    *,
    pair_authority: Any,
) -> None:
    if (
        type(pair) is not FreshWaveExecutionPair
        or type(pair_authority) is not object
        or pair._authority is not pair_authority
        or pair.wave_ordinal != wave.get("wave_ordinal")
        or pair.wave_sha256 != wave.get("wave_sha256")
    ):
        raise AllShapeRuntimeError("fresh wave pair identity changed")
    primary = _execution_parity_projection(pair.primary)
    replay = _execution_parity_projection(pair.replay)
    _require_fresh_execution_pair(
        pair.primary, pair.replay, wave_sha256=pair.wave_sha256
    )
    if primary != replay or primary["wave_sha256"] != pair.wave_sha256:
        raise AllShapeRuntimeError("fresh wave pair replay changed")


def _require_pair_context_binding(
    pair: FreshWaveExecutionPair, context: AllShapeExecutionContext
) -> None:
    if type(pair) is not FreshWaveExecutionPair or not isinstance(
        context, AllShapeExecutionContext
    ):
        raise AllShapeRuntimeError("wave pair/context type changed")
    wave = context._wave(pair.wave_ordinal)
    binding_sha256 = context.bind_wave(
        pair.wave_ordinal
    ).binding_sha256
    if (
        pair.wave_sha256 != wave["wave_sha256"]
        or any(
            not isinstance(result, Mapping)
            or result.get("state", {}).get("wave_board_binding_sha256")
            != binding_sha256
            for result in (pair.primary, pair.replay)
        )
    ):
        raise AllShapeRuntimeError(
            "wave pair is not bound to its authenticated board context"
        )


def _validate_journal_context_prefix(
    context: AllShapeExecutionContext, journal: AllShapeWaveJournal
) -> None:
    """Rebind every resumed record to this exact cached board context."""

    records = journal.records
    if len(records) != journal.committed_waves:
        raise AllShapeRuntimeError("journal record/cursor prefix changed")
    for ordinal, record in enumerate(records, 1):
        wave = context._wave(ordinal)
        binding_sha256 = context.bind_wave(ordinal).binding_sha256
        if (
            record.get("ordinal") != ordinal
            or record.get("wave_sha256") != wave["wave_sha256"]
            or any(
                not isinstance(record.get(role), Mapping)
                or record[role].get("state", {}).get(
                    "wave_board_binding_sha256"
                )
                != binding_sha256
                for role in ("primary", "replay")
            )
        ):
            raise AllShapeRuntimeError(
                "resumed journal changed its authenticated board context"
            )


def _run_ordered_wave_pair_scheduler(
    waves: Sequence[Mapping[str, Any]],
    *,
    start_ordinal: int,
    run_pair: Callable[
        [int, Callable[[], None]], FreshWaveExecutionPair
    ],
    commit_pair: Callable[[FreshWaveExecutionPair], Any],
    executor: ThreadPoolExecutor,
    pair_authority: Any,
    abort_check: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Bound I3 coordinator work and commit completed pairs in plan order."""

    wave_tuple = tuple(waves)
    if (
        not wave_tuple
        or type(start_ordinal) is not int
        or not 1 <= start_ordinal <= len(wave_tuple) + 1
        or not callable(run_pair)
        or not callable(commit_pair)
        or not isinstance(executor, ThreadPoolExecutor)
        or getattr(executor, "_max_workers", None) != CPU_WORKERS
        or type(pair_authority) is not object
    ):
        raise AllShapeRuntimeError("ordered scheduler dependency changed")
    for ordinal, wave in enumerate(wave_tuple, 1):
        if (
            not isinstance(wave, Mapping)
            or wave.get("wave_ordinal") != ordinal
            or wave.get("phase") not in PHASES
        ):
            raise AllShapeRuntimeError("ordered scheduler wave sequence changed")
        _require_sha256(wave.get("wave_sha256"), "scheduled wave")
    phases = tuple(wave["phase"] for wave in wave_tuple)
    mixed_count = phases.count("mixed")
    if (
        mixed_count <= 0
        or mixed_count >= len(phases)
        or phases != ("mixed",) * mixed_count + (
            "natural-calibration",
        ) * (len(phases) - mixed_count)
    ):
        raise AllShapeRuntimeError("calibration-last scheduler phase order changed")

    stop_event = threading.Event()
    abort_lock = threading.Lock()

    def check_abort() -> None:
        if stop_event.is_set():
            raise AllShapeRuntimeError("ordered scheduler was aborted")
        if abort_check is not None:
            with abort_lock:
                abort_check()

    def invoke(ordinal: int) -> FreshWaveExecutionPair:
        check_abort()
        pair = run_pair(ordinal, check_abort)
        check_abort()
        return pair

    next_submit = start_ordinal
    next_commit = start_ordinal
    pending: dict[Future[Any], int] = {}
    completed: dict[int, FreshWaveExecutionPair] = {}
    submission_order: list[int] = []
    collection_order: list[int] = []
    commit_order: list[int] = []
    peak_buffer = 0
    calibration_submission_prefix: int | None = None

    def fill() -> None:
        nonlocal next_submit, peak_buffer, calibration_submission_prefix
        while (
            next_submit <= len(wave_tuple)
            and len(pending) + len(completed) < MAX_INFLIGHT_WAVES
        ):
            # No calibration task may exist before the mixed prefix is durable.
            if next_submit > mixed_count and next_commit - 1 < mixed_count:
                break
            check_abort()
            if next_submit > mixed_count and calibration_submission_prefix is None:
                calibration_submission_prefix = next_commit - 1
                if calibration_submission_prefix < mixed_count:
                    raise AllShapeRuntimeError(
                        "calibration submitted before mixed durable prefix"
                    )
            ordinal = next_submit
            future = executor.submit(invoke, ordinal)
            pending[future] = ordinal
            submission_order.append(ordinal)
            next_submit += 1
            peak_buffer = max(peak_buffer, len(pending) + len(completed))

    try:
        fill()
        while pending or completed:
            while next_commit in completed:
                check_abort()
                pair = completed.pop(next_commit)
                commit_pair(pair)
                commit_order.append(next_commit)
                next_commit += 1
            fill()
            if not pending:
                if completed:
                    raise AllShapeRuntimeError(
                        "ordered scheduler completed buffer has a cursor hole"
                    )
                break
            done, _ = wait(tuple(pending), return_when=FIRST_COMPLETED)
            for future in sorted(done, key=lambda item: pending[item]):
                ordinal = pending.pop(future)
                pair = future.result()
                _validate_fresh_wave_execution_pair(
                    pair,
                    wave_tuple[ordinal - 1],
                    pair_authority=pair_authority,
                )
                if ordinal in completed:
                    raise AllShapeRuntimeError("wave pair completed twice")
                completed[ordinal] = pair
                collection_order.append(ordinal)
            peak_buffer = max(peak_buffer, len(pending) + len(completed))
        if next_submit != len(wave_tuple) + 1 or next_commit != len(wave_tuple) + 1:
            raise AllShapeRuntimeError("ordered scheduler stopped before plan completion")
    except BaseException:
        stop_event.set()
        _drain_allshape_futures(tuple(pending))
        raise

    payload = {
        "calibration_first_submission_committed_prefix": calibration_submission_prefix,
        "calibration_last_fence": (
            calibration_submission_prefix is None
            or calibration_submission_prefix >= mixed_count
        ),
        "commit_order": commit_order,
        "committed_this_run": len(commit_order),
        "collection_order": collection_order,
        "format": SCHEDULER_FORMAT,
        "go_for_bulk_generation": False,
        "max_inflight_waves": MAX_INFLIGHT_WAVES,
        "mixed_wave_count": mixed_count,
        "peak_pending_plus_completed": peak_buffer,
        "production_ready": False,
        "start_ordinal": start_ordinal,
        "submission_order": submission_order,
        "version": SCHEDULER_VERSION,
    }
    if peak_buffer > MAX_INFLIGHT_WAVES:
        raise AllShapeRuntimeError("ordered scheduler exceeded I3")
    return {**payload, "scheduler_sha256": identity_sha256(payload)}


def _execute_fresh_wave_pair(
    context: AllShapeExecutionContext,
    wave_ordinal: int,
    *,
    external_registry: _AuthenticatedExternalPolicyRegistry,
    script_runtime: _AuthenticatedScriptRuntime,
    cpu_device: Any,
    executor: ThreadPoolExecutor,
    task_tracker: R.HostTaskTracker,
    max_turns: int,
    pair_authority: Any,
    abort_check: Callable[[], None],
) -> FreshWaveExecutionPair:
    if (
        not isinstance(context, AllShapeExecutionContext)
        or type(external_registry) is not _AuthenticatedExternalPolicyRegistry
        or external_registry._authority
        is not _AUTHENTICATED_EXTERNAL_POLICY_REGISTRY
        or type(script_runtime) is not _AuthenticatedScriptRuntime
        or type(pair_authority) is not object
    ):
        raise AllShapeRuntimeError("fresh wave pair lacks authenticated policy authority")
    _require_authenticated_external_registry(external_registry)
    if script_runtime.require().cpu_device is not cpu_device:
        raise AllShapeRuntimeError("fresh wave pair script runtime device changed")
    wave = context._wave(wave_ordinal)
    results = {}
    for role in ("primary", "replay"):
        abort_check()
        coordinator = CompleteEpisodeWave(
            context,
            wave_ordinal=wave_ordinal,
            max_turns=max_turns,
            execution_role=role,
        )
        results[role] = execute_complete_episode_wave(
            coordinator,
            external_registry=external_registry,
            script_runtime=script_runtime,
            cpu_device=cpu_device,
            executor=executor,
            task_tracker=task_tracker,
            abort_check=abort_check,
        )
        abort_check()
    pair = FreshWaveExecutionPair(
        wave_ordinal=wave_ordinal,
        wave_sha256=wave["wave_sha256"],
        primary=results["primary"],
        replay=results["replay"],
        _authority=pair_authority,
    )
    _validate_fresh_wave_execution_pair(
        pair, wave, pair_authority=pair_authority
    )
    return pair


def _run_authenticated_dimension_gate_scheduler(
    context: AllShapeExecutionContext,
    journal: AllShapeWaveJournal,
    external_registry: _AuthenticatedExternalPolicyRegistry,
    script_runtime: _AuthenticatedScriptRuntime,
    script_prewarm: Mapping[str, Any],
    *,
    cpu_device: Any,
    max_turns: int = REAL_REHEARSAL_MAX_TURNS,
    abort_check: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Run one authenticated gate context with one W24 executor and I3."""

    expected_run_contract = build_dimension_gate_run_contract(
        context,
        external_registry,
        script_prewarm,
        script_runtime,
        max_turns=max_turns,
    )
    if (
        not isinstance(context, AllShapeExecutionContext)
        or not context.registry.rehearsal_authenticated
        or not isinstance(journal, AllShapeWaveJournal)
        or journal.plan["plan_sha256"] != context.plan_sha256
        or journal.plan["assignment_namespace"]
        != "dimension-bound-rehearsal-gate"
        or journal.plan["representative"] is not True
        or _thaw_json(journal.run_contract) != expected_run_contract
        or type(external_registry) is not _AuthenticatedExternalPolicyRegistry
        or external_registry._authority
        is not _AUTHENTICATED_EXTERNAL_POLICY_REGISTRY
        or set(external_registry.manifests) != {"run3", "a9", "run42"}
        or type(script_runtime) is not _AuthenticatedScriptRuntime
        or getattr(cpu_device, "platform", None) != "cpu"
        or max_turns != REAL_REHEARSAL_MAX_TURNS
        or journal.committed_waves >= len(journal.plan["waves"])
    ):
        raise AllShapeRuntimeError("authenticated dimension-gate scheduler input changed")
    _require_authenticated_external_registry(external_registry)
    if script_runtime.require().cpu_device is not cpu_device:
        raise AllShapeRuntimeError(
            "authenticated dimension-gate script device changed"
        )
    journal._require_writer_lease()
    with external_registry._lock:
        for policy_id in ("run3", "a9", "run42"):
            _require_authenticated_external_runtime(
                external_registry, policy_id
            )
    pair_authority = journal._execution_pair_authority()
    _validate_journal_context_prefix(context, journal)
    if (
        CPU_WORKERS - MAX_INFLIGHT_WAVES < MAX_STAGE_TASKS_PER_WAVE
        or any(
            max(wave["game_lanes"], wave["external_sessions"])
            > MAX_STAGE_TASKS_PER_WAVE
            for wave in journal.plan["waves"]
        )
    ):
        raise AllShapeRuntimeError("nested all-shape executor liveness bound changed")
    before_script = script_runtime.telemetry()
    if (
        before_script.get("compiled_kernel_count") != 2
        or before_script.get("prewarm_calls") != 2
        or before_script.get("signature_rejections") != 0
    ):
        raise AllShapeRuntimeError("script dispatcher was not exactly prewarmed")
    task_tracker = R.HostTaskTracker(CPU_WORKERS)
    started = time.perf_counter()
    with ThreadPoolExecutor(
        max_workers=CPU_WORKERS, thread_name_prefix="lg45-allshape-gate"
    ) as executor:
        def run_pair(
            wave_ordinal: int, check_abort: Callable[[], None]
        ) -> FreshWaveExecutionPair:
            return _execute_fresh_wave_pair(
                context,
                wave_ordinal,
                external_registry=external_registry,
                script_runtime=script_runtime,
                cpu_device=cpu_device,
                executor=executor,
                task_tracker=task_tracker,
                max_turns=max_turns,
                pair_authority=pair_authority,
                abort_check=check_abort,
            )

        def commit_pair(pair: FreshWaveExecutionPair) -> None:
            current = journal.current_wave()
            if (
                current is None
                or journal.committed_waves != pair.wave_ordinal - 1
                or current["wave_ordinal"] != pair.wave_ordinal
                or current["wave_sha256"] != pair.wave_sha256
            ):
                raise AllShapeRuntimeError("journal commit left scheduler order")
            _require_pair_context_binding(pair, context)
            journal._append_execution_pair(pair)
            if journal.committed_waves != pair.wave_ordinal:
                raise AllShapeRuntimeError(
                    "journal commit did not durably advance the scheduler"
                )

        scheduler = _run_ordered_wave_pair_scheduler(
            journal.plan["waves"],
            start_ordinal=journal.committed_waves + 1,
            run_pair=run_pair,
            commit_pair=commit_pair,
            executor=executor,
            pair_authority=pair_authority,
            abort_check=abort_check,
        )
    with external_registry._lock:
        _require_authenticated_external_registry(external_registry)
        for policy_id in ("run3", "a9", "run42"):
            _require_authenticated_external_runtime(
                external_registry, policy_id
            )
    host_tasks = task_tracker.telemetry()
    parent = context.registry.telemetry()
    scripts = script_runtime.telemetry()
    if (
        host_tasks["active_tasks"] != 0
        or host_tasks["outstanding_tasks"] != 0
        or host_tasks["maximum_outstanding_tasks"]
        > MAX_INFLIGHT_WAVES * MAX_STAGE_TASKS_PER_WAVE
        or parent.get("authenticated_parent_registry") is not True
        or parent.get("compiled_executables") != 32
        or parent.get("maximum_active_calls") != 1
        or set(parent.get("per_executable_calls", ()))
        != {
            f"{_shape_id(dims)}-b{batch_size}"
            for dims in ALL_GRID_DIMS
            for batch_size in (TAIL_BATCH_SIZE, PARENT_BATCH_SIZE)
        }
        or any(
            type(calls) is not int or calls <= 0
            for calls in parent["per_executable_calls"].values()
        )
        or scripts.get("compiled_kernel_count") != 2
        or scripts.get("prewarm_calls") != 2
        or scripts.get("maximum_active_calls") != 1
        or scripts.get("signature_rejections") != 0
        or journal.committed_waves != len(journal.plan["waves"])
    ):
        raise AllShapeRuntimeError("dimension-gate scheduler telemetry failed closed")
    payload = {
        "context_sha256": context.context_sha256,
        "elapsed_seconds": time.perf_counter() - started,
        "external_policy_authentication_sha256": (
            external_registry.authentication_sha256
        ),
        "go_for_bulk_generation": False,
        "host_tasks": host_tasks,
        "journal_cursor": journal.cursor_snapshot(),
        "max_turns": max_turns,
        "nested_executor_free_workers": CPU_WORKERS - MAX_INFLIGHT_WAVES,
        "nested_stage_task_bound": MAX_STAGE_TASKS_PER_WAVE,
        "parent_dispatcher": parent,
        "plan_sha256": context.plan_sha256,
        "production_ready": False,
        "run_contract_sha256": expected_run_contract["run_contract_sha256"],
        "scheduler": scheduler,
        "script_dispatcher": scripts,
        "wave_count": len(journal.plan["waves"]),
    }
    return {**payload, "dimension_gate_run_sha256": identity_sha256(payload)}
