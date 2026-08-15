#!/usr/bin/env python3
"""Bounded CPU-only host-memory lifetime profile for the rehearsal engine."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import gc
import os
from pathlib import Path
import resource
import sys
import time

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from training.lg45 import frozen_policy_adapters as A  # noqa: E402
from training.lg45 import corpus_format as CF  # noqa: E402
from training.lg45 import production_rollout_orchestrator as O  # noqa: E402
from training.lg45 import production_rollout_rehearsal as R  # noqa: E402


FORMAT = "lg45-production-rehearsal-cpu-memory-microprofile"
VERSION = 1
DEFAULT_MAX_TURNS = 12


def _source_identity():
    names = (
        "scripts/lg45_profile_production_rehearsal_memory.py",
        "training/features.py",
        "training/memory.py",
        "training/policy.py",
        "training/wire.py",
        "training/lg45/corpus_rollout.py",
        "training/lg45/frozen_policy_adapters.py",
        "training/lg45/production_rollout_orchestrator.py",
        "training/lg45/production_rollout_rehearsal.py",
    )
    files = {name: CF.file_sha256(REPOSITORY_ROOT / name) for name in names}
    value = {"algorithm": "sha256", "files": files}
    return {**value, "source_sha256": R.identity_sha256(value)}


class CanonicalPassSession:
    def __init__(self, grid_dims):
        self.grid_dims = grid_dims
        self.last_turn = None

    def act(self, frame):
        checked = A.normalize_public_frame(frame, self.grid_dims)
        turn = int(checked.turn)
        if self.last_turn is None:
            if turn != 0:
                raise R.ProductionRehearsalError("profile session did not start at zero")
        elif turn != self.last_turn + 1:
            raise R.ProductionRehearsalError("profile session turns are not contiguous")
        self.last_turn = turn
        return (1, 0, 0, 0, 0)


class ProfileRegistry:
    def open_session(self, policy_id, *, seat, grid_dims, seed):
        route = O.SCRIPT_POLICY_ROUTES.get(policy_id)
        if route is not None:
            return O.ScriptPublicSession(
                route=route, seat=seat, grid_dims=grid_dims, seed=seed
            )
        return CanonicalPassSession(grid_dims)


class CanonicalPassB16:
    batch_size = R.PARENT_BATCH_SIZE

    def __init__(self, device):
        self.device = device

    @staticmethod
    def _outputs(memory, history):
        actions = jnp.tile(
            jnp.asarray((1, 0, 0, 0, 0), dtype=jnp.int32), (16, 1)
        )
        valid = jnp.ones((16,), dtype=jnp.bool_)
        return memory, history, actions, valid, valid

    def initialize(self, _frame, _seats):
        carry = jnp.zeros((16, 1), dtype=jnp.int32)
        return self._outputs(carry, carry)

    def update(self, memory, history, _frame, _seats):
        return self._outputs(memory, history)


def _sample(stage, *, started, cursor=None):
    gc.collect()
    pids = tuple(R._descendant_pids(os.getpid()))
    rss = sum(R._proc_status_value(pid, "VmRSS") or 0 for pid in pids)
    swap = sum(R._proc_status_value(pid, "VmSwap") or 0 for pid in pids)
    available = R._meminfo_value("MemAvailable")
    if available is None:
        raise R.ProductionRehearsalError("cannot sample MemAvailable")
    return {
        "cursor": cursor,
        "elapsed_seconds": time.perf_counter() - started,
        "host_mem_available_bytes": available,
        "process_count": len(pids),
        "process_tree_footprint_bytes": rss + swap,
        "process_tree_rss_bytes": rss,
        "process_tree_swap_bytes": swap,
        "stage": stage,
    }


def run_profile(output: Path, *, max_turns: int, cpu_workers: int):
    if os.environ.get("JAX_PLATFORMS") != "cpu":
        raise R.ProductionRehearsalError("microprofile requires JAX_PLATFORMS=cpu")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise R.ProductionRehearsalError("microprofile requires empty CUDA visibility")
    if Path(sys.executable).resolve() != R.R.expected_python(REPOSITORY_ROOT).resolve():
        raise R.ProductionRehearsalError("microprofile requires .venv-train")
    devices = jax.devices()
    if not devices or any(device.platform != "cpu" for device in devices):
        raise R.ProductionRehearsalError("microprofile discovered a non-CPU device")
    if output.exists() or output.is_symlink():
        raise R.ProductionRehearsalError("microprofile output already exists")
    if output.parent.is_symlink() or not output.parent.is_dir():
        raise R.ProductionRehearsalError("microprofile output parent is unsafe")
    if cpu_workers != 24:
        raise R.ProductionRehearsalError("microprofile is frozen at 24 workers")
    if max_turns != DEFAULT_MAX_TURNS:
        raise R.ProductionRehearsalError("microprofile is frozen at 12 turns")

    started = time.perf_counter()
    usage_before = resource.getrusage(resource.RUSAGE_SELF)
    monitor = R.HostResourceMonitor(output.parent)
    samples = []
    try:
        monitor.start()
        monitor.raise_if_failed()
        samples.append(_sample("start", started=started))
        manifest = R.build_rehearsal_manifest(max_turns=max_turns)
        device = devices[0]
        boards = R.materialize_boards(manifest, cpu_device=device)
        monitor.raise_if_failed()
        samples.append(_sample("boards-materialized", started=started))
        warmup = R._warm_cpu_lane_kernels(manifest, boards, cpu_device=device)
        monitor.raise_if_failed()
        samples.append(_sample("cpu-kernels-warm", started=started))

        compiled = CanonicalPassB16(device)
        dispatcher = R.SerializedParentB16Dispatcher(compiled)
        script_dispatcher = R.SerializedScriptKernelDispatcher(device)
        script_warmup = R._warm_script_kernels(
            manifest, boards, script_dispatcher, cpu_device=device
        )
        tracker = R.HostTaskTracker(cpu_workers)

        def checkpoint(state):
            monitor.raise_if_failed()
            samples.append(
                _sample(
                    f"wave-{len(state['waves']):02d}-committed",
                    started=started,
                    cursor=state["complete_cursor"]["cursor"],
                )
            )
            monitor.raise_if_failed()

        with ThreadPoolExecutor(
            max_workers=cpu_workers, thread_name_prefix="lg45-memory-profile"
        ) as executor:
            result = R._run_pass(
                manifest,
                boards,
                ProfileRegistry(),
                compiled,
                cpu_device=device,
                exercise_resume=True,
                executor=executor,
                task_tracker=tracker,
                parent_dispatcher=dispatcher,
                script_dispatcher=script_dispatcher,
                cpu_workers=cpu_workers,
                max_inflight_waves=3,
                abort_check=monitor.raise_if_failed,
                progress_callback=checkpoint,
            )
        monitor.raise_if_failed()
        telemetry = monitor.stop()
        if telemetry["hard_stop_triggered"] is not None:
            raise R.ProductionRehearsalError(
                "resource hard stop: " + telemetry["hard_stop_triggered"]
            )
        wave_samples = [item for item in samples if item["stage"].startswith("wave-")]
        tail = wave_samples[-4:]
        tail_growth = tail[-1]["process_tree_footprint_bytes"] - tail[0][
            "process_tree_footprint_bytes"
        ]
        tail_span = max(item["process_tree_footprint_bytes"] for item in tail) - min(
            item["process_tree_footprint_bytes"] for item in tail
        )
        minimum_available = min(
            min(item["host_mem_available_bytes"] for item in samples),
            telemetry["minimum_host_mem_available_bytes"],
        )
        safe_plateau = (
            len(wave_samples) == 10
            and tail_growth <= (512 << 20)
            and tail_span <= (512 << 20)
            and telemetry["peak_process_tree_footprint_bytes"] < (16 << 30)
            and minimum_available >= (32 << 30)
        )
        usage_after = resource.getrusage(resource.RUSAGE_SELF)
        report = {
            "authorizes_real_rehearsal": False,
            "bulk_output_performed": False,
            "cpu_lane_warmup": warmup,
            "script_kernel_warmup": script_warmup,
            "cpu_seconds": (
                usage_after.ru_utime
                + usage_after.ru_stime
                - usage_before.ru_utime
                - usage_before.ru_stime
            ),
            "format": FORMAT,
            "go_for_bulk_generation": False,
            "manifest_sha256": manifest["manifest_sha256"],
            "max_inflight_waves": 3,
            "max_turns": max_turns,
            "memory_gate": {
                "minimum_host_mem_available_bytes": minimum_available,
                "safe_plateau_observed": safe_plateau,
                "tail_four_wave_footprint_growth_bytes": tail_growth,
                "tail_four_wave_footprint_span_bytes": tail_span,
            },
            "nonproduction_policy_substitutions": {
                "lg45_parent": "canonical-pass-cpu-fake",
                "native_policies": "canonical-pass-public-session",
                "script_row": "exact-script-public-sessions",
            },
            "parallelism": {
                "executor": tracker.telemetry(),
                "parent_dispatcher": dispatcher.telemetry(),
                "script_dispatcher": script_dispatcher.telemetry(),
                "pass": result["parallelism"],
            },
            "production_ready": False,
            "rehearsal_performed": False,
            "resource_telemetry": telemetry,
            "samples": samples,
            "source": _source_identity(),
            "version": VERSION,
            "wall_seconds": time.perf_counter() - started,
            "workers": cpu_workers,
        }
        report["report_sha256"] = R.identity_sha256(report)
        R._write_new_json(output, report)
        return report
    except BaseException as error:
        try:
            telemetry = monitor.stop()
        except BaseException as monitor_error:
            telemetry = {"monitor_stop_error": f"{type(monitor_error).__name__}: {monitor_error}"}
        if not output.exists() and not output.is_symlink():
            failure = {
                "authorizes_real_rehearsal": False,
                "error": f"{type(error).__name__}: {error}",
                "format": FORMAT,
                "go_for_bulk_generation": False,
                "production_ready": False,
                "rehearsal_performed": False,
                "resource_telemetry": telemetry,
                "samples": samples,
                "source": _source_identity(),
                "version": VERSION,
            }
            failure["failure_sha256"] = R.identity_sha256(failure)
            R._write_new_json(output, failure)
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--max-turns", type=int, choices=(DEFAULT_MAX_TURNS,), default=DEFAULT_MAX_TURNS
    )
    parser.add_argument("--cpu-workers", type=int, choices=(24,), default=24)
    parser.add_argument("--confirm-bounded-profile", action="store_true")
    args = parser.parse_args(argv)
    if not args.confirm_bounded_profile:
        raise R.ProductionRehearsalError("--confirm-bounded-profile is required")
    report = run_profile(
        args.output.resolve(), max_turns=args.max_turns, cpu_workers=args.cpu_workers
    )
    print(R.canonical_json({
        "event": "cpu_memory_microprofile_complete",
        "output": str(args.output.resolve()),
        "report_sha256": report["report_sha256"],
        "safe_plateau_observed": report["memory_gate"]["safe_plateau_observed"],
    }).decode("ascii"), flush=True)
    return 0 if report["memory_gate"]["safe_plateau_observed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
