from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import threading
import time
from types import SimpleNamespace

import pytest

from competition import submission_fidelity as SF
from scripts import lg45_generate_production_pilot as S
from training.lg45 import production_rollout_rehearsal as R


SUMMARY = {
    "allshape_plan_sha256": "a" * 64,
    "calibration_last": True,
    "episode_count": S.EXPECTED_EPISODES,
    "group_count": S.EXPECTED_GROUPS,
    "group_order_sha256": "b" * 64,
    "heldout_binding_sha256": "c" * 64,
    "pilot_plan_sha256": S.EXPECTED_PILOT_PLAN_SHA256,
    "policy_count": 29,
    "smoke_game_lanes": 132,
    "smoke_group_count": 66,
    "smoke_wave_ordinals": list(S.SMOKE_WAVE_ORDINALS),
    "target_actor_turns": S.TARGET_ACTOR_TURNS,
    "wave_count": S.EXPECTED_WAVES,
}


def _patch_plan(monkeypatch: pytest.MonkeyPatch, modules: SimpleNamespace) -> None:
    monkeypatch.setattr(S, "_preflight_environment", lambda: (modules, {"exact": True}))
    monkeypatch.setattr(S, "_plan_bundle", lambda _modules: ({"plan": True}, {"shape": True}))
    monkeypatch.setattr(S, "_plan_summary", lambda _plan, _allshape: dict(SUMMARY))
    monkeypatch.setattr(S, "_source_bindings", lambda _modules: {"runner": "d" * 64})


def _root(tmp_path: Path) -> Path:
    root = tmp_path / "pilot"
    root.mkdir()
    (root / S.CONTROL_DIRECTORY).mkdir()
    return root


def test_boards_resume_adopts_identical_report_without_workload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Raw:
        @staticmethod
        def materialize_or_load_boards(*_args, **_kwargs):
            raise AssertionError("adopting a sealed board report must not run a workload")

    modules = SimpleNamespace(RAW=Raw)
    _patch_plan(monkeypatch, modules)
    root = _root(tmp_path)
    report = S._seal_report(
        "boards",
        {
            "board_catalog_manifest_sha256": "e" * 64,
            "plan": SUMMARY,
            "raw_contract_sha256": "f" * 64,
        },
    )
    (root / S.CONTROL_DIRECTORY / S.BOARDS_REPORT).write_text(
        json.dumps(report), encoding="ascii"
    )
    returned = S._run_boards(argparse.Namespace(output=root, resume=True))
    assert returned == report
    assert returned["production_admissible"] is False


def test_status_uses_read_only_raw_api_and_does_not_create_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = []

    class Raw:
        @staticmethod
        def read_raw_status(path, plan):
            calls.append((path, plan))
            return {
                "complete": False,
                "exists": False,
                "next_sequence": 0,
                "next_wave_ordinal": 1,
                "partial_group_prefix": 0,
            }

    modules = SimpleNamespace(RAW=Raw)
    _patch_plan(monkeypatch, modules)
    root = _root(tmp_path)
    before = tuple(root.rglob("*"))
    report = S._run_status(argparse.Namespace(output=root))
    after = tuple(root.rglob("*"))
    assert before == after
    assert calls == [(root / S.RAW_DIRECTORY, {"plan": True})]
    assert report["stage"] == "status"
    assert report["no_files_written"] is True
    assert report["raw_status"]["exists"] is False


def test_parser_has_no_separate_confirmation_flag() -> None:
    parsed = S._parser().parse_args(["--output", "/tmp/pilot", "run"])
    assert parsed.command == "run"
    assert parsed.resume is False
    with pytest.raises(SystemExit):
        S._parser().parse_args(
            ["--output", "/tmp/pilot", "run", "--confirm"]
        )


def test_shared_nvml_probe_spawns_no_children(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if not S._NVML_LIBRARY.exists():
        pytest.skip("exact NVML library is absent")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    before = {
        int(pid)
        for task in (Path("/proc") / str(os.getpid()) / "task").iterdir()
        for pid in (task / "children").read_text(encoding="ascii").split()
    }
    observed: set[int] = set()
    stop = threading.Event()

    def watch_children() -> None:
        while not stop.wait(0.002):
            for task in (Path("/proc") / str(os.getpid()) / "task").iterdir():
                try:
                    children = (task / "children").read_text(encoding="ascii")
                except FileNotFoundError:
                    continue
                observed.update(int(pid) for pid in children.split())

    watcher = threading.Thread(target=watch_children, daemon=True)
    watcher.start()
    try:
        try:
            probe = S.SharedNVMLProbe()
        except S.ProductionPilotRunnerError as error:
            pytest.skip(f"NVML device is unavailable: {error}")
        monitor = S.LocalNVMLGPUMonitor(probe, interval_seconds=0.1)
        try:
            monitor.start()
            monitor.mark_inference()
            time.sleep(0.24)
            report = monitor.stop()
        finally:
            probe.close()
    finally:
        stop.set()
        watcher.join(timeout=1.0)
    after = {
        int(pid)
        for task in (Path("/proc") / str(os.getpid()) / "task").iterdir()
        for pid in (task / "children").read_text(encoding="ascii").split()
    }
    assert observed - before == set()
    assert after == before
    assert report["backend"] == "ctypes-nvml-v3"
    assert report["probe"]["physical_device_count"] == 1
    assert report["sampling_interval_ms"] == 100.0
    assert report["samples"] >= 4


def test_native_reply_deadline_contract_is_unchanged() -> None:
    config = SF.HarnessConfig()
    assert config.first_deadline_s == 10.0
    assert config.later_deadline_s == 0.150


class _FenceLane:
    def __init__(self, index: int, policies: tuple[str, str]):
        self.index = index
        self.policies_by_seat = policies


class _FencePreparedRound:
    def __init__(self, lanes):
        self.active_lanes = tuple(lanes)


class _FenceBound:
    def __init__(self, policy_id: str):
        self.policy_id = policy_id


def _fence_modules(actor):
    def route(policy_id):
        aliases = {"script-expander": "expander", "script-random": "random"}
        return (
            policy_id.removeprefix("script:")
            if policy_id.startswith("script:")
            else aliases.get(policy_id)
        )

    return SimpleNamespace(
        AS=SimpleNamespace(
            MAX_STAGE_TASKS_PER_WAVE=16,
            PreparedEngineRound=_FencePreparedRound,
            _call_bound_external_session=actor,
            _script_route_for_policy_id=route,
        ),
        R=R,
    )


def _wave28_fence_jobs(prepared):
    return tuple(
        ((lane, seat), _FenceBound(policy_id))
        for lane in prepared.active_lanes
        for seat, policy_id in enumerate(lane.policies_by_seat)
    )


def test_native_first_fence_runs_natives_bounded_parallel_before_scripts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lanes = (
        _FenceLane(0, ("a9", "run42")),
        _FenceLane(1, ("run42", "a9")),
        _FenceLane(2, ("script:committed_rush", "script:late_reserve")),
        _FenceLane(3, ("script:late_reserve", "script:committed_rush")),
        _FenceLane(4, ("script-expander", "script-random")),
        _FenceLane(5, ("script-random", "script-expander")),
        _FenceLane(6, ("a9", "run3")),
        _FenceLane(7, ("run3", "a9")),
    )
    prepared = _FencePreparedRound(lanes)
    lock = threading.Lock()
    intervals = []
    submissions = 0
    original_submit = R.HostTaskTracker.submit

    def recording_submit(self, executor, function, /, *args, **kwargs):
        nonlocal submissions
        future = original_submit(self, executor, function, *args, **kwargs)
        with lock:
            submissions += 1
        return future

    def actor(_coordinator, _prepared, key, bound, *_rest):
        with lock:
            submissions_seen = submissions
        started = time.monotonic()
        time.sleep(0.012 if bound.policy_id in S._NATIVE_EXTERNAL_POLICY_IDS else 0.002)
        finished = time.monotonic()
        with lock:
            intervals.append(
                (key, bound.policy_id, started, finished, submissions_seen)
            )
        return bound.policy_id

    monkeypatch.setattr(R.HostTaskTracker, "submit", recording_submit)
    modules = _fence_modules(actor)
    tracker = S._make_native_first_task_tracker(modules)
    jobs = _wave28_fence_jobs(prepared)
    assert [bound.policy_id in S._NATIVE_EXTERNAL_POLICY_IDS for _, bound in jobs] == (
        [True] * 4 + [False] * 8 + [True] * 4
    )
    with ThreadPoolExecutor(max_workers=S.CPU_WORKERS) as executor:
        futures = [
            tracker.submit(
                executor,
                actor,
                None,
                prepared,
                key,
                bound,
                None,
                None,
                None,
                None,
            )
            for key, bound in jobs
        ]
        assert R._resolve_all(futures) == [bound.policy_id for _, bound in jobs]
    native = sorted(
        (row for row in intervals if row[1] in S._NATIVE_EXTERNAL_POLICY_IDS),
        key=lambda row: row[2],
    )
    scripts = [row for row in intervals if row[1] not in S._NATIVE_EXTERNAL_POLICY_IDS]
    assert len(native) == len(scripts) == 8
    assert sorted(row[1] for row in native) == sorted(
        ["a9", "run42", "run42", "a9", "a9", "run3", "run3", "a9"]
    )
    # Natives may overlap up to the bounded semaphore, and every native still
    # finishes before any script starts.
    peak_overlap = max(
        sum(
            1
            for other in native
            if other[2] <= row[2] < other[3] or other is row
        )
        for row in native
    )
    assert 2 <= peak_overlap <= S._NATIVE_ACTOR_CONCURRENCY
    assert max(row[3] for row in native) <= min(row[2] for row in scripts)
    assert all(row[4] == len(jobs) for row in intervals)
    telemetry = tracker.telemetry()
    assert telemetry["active_tasks"] == telemetry["outstanding_tasks"] == 0
    native_stage = telemetry["native_first_actor_substage"]
    timing = native_stage.pop("native_max_outer_seconds_by_policy")
    assert set(timing) == S._NATIVE_EXTERNAL_POLICY_IDS
    assert all(type(value) is float and value > 0.0 for value in timing.values())
    maximum_active = native_stage.pop("maximum_active_native_actor_calls")
    assert 2 <= maximum_active <= S._NATIVE_ACTOR_CONCURRENCY
    assert native_stage == {
        "aborted_actor_submissions": 0,
        "active_actor_round_gates": 0,
        "active_native_actor_calls": 0,
        "actor_rounds": 1,
        "completed_actor_rounds": 1,
        "gated_script_actor_tasks": 8,
        "maximum_native_tasks_per_round": 8,
        "native_actor_tasks": 8,
        "native_call_counts_by_policy": {"a9": 4, "run3": 2, "run42": 2},
        "native_failure_counts_by_policy": {"a9": 0, "run3": 0, "run42": 0},
        "policy": S._NATIVE_FIRST_ACTOR_SUBSTAGE,
        "script_actor_tasks": 8,
    }


def test_native_first_failure_releases_scripts_and_preserves_first_error() -> None:
    lanes = (
        _FenceLane(0, ("a9", "run42")),
        _FenceLane(1, ("script-expander", "script-random")),
        _FenceLane(2, ("run3", "a9")),
    )
    prepared = _FencePreparedRound(lanes)
    calls = []
    lock = threading.Lock()

    class FirstNativeFailure(RuntimeError):
        pass

    def actor(_coordinator, _prepared, key, bound, *_rest):
        with lock:
            calls.append((key, bound.policy_id))
        time.sleep(0.004)
        if key == (lanes[0], 0):
            raise FirstNativeFailure("canonical-native-failure")
        return bound.policy_id

    modules = _fence_modules(actor)
    tracker = S._make_native_first_task_tracker(modules)
    jobs = _wave28_fence_jobs(prepared)
    with ThreadPoolExecutor(max_workers=S.CPU_WORKERS) as executor:
        futures = [
            tracker.submit(
                executor,
                actor,
                None,
                prepared,
                key,
                bound,
                None,
                None,
                None,
                None,
            )
            for key, bound in jobs
        ]
        with pytest.raises(
            FirstNativeFailure, match="canonical-native-failure"
        ) as caught:
            R._resolve_all(futures)
    assert sorted(calls, key=lambda item: (item[0][0].index, item[0][1])) == [
        (key, bound.policy_id) for key, bound in jobs
    ]
    notes = list(getattr(caught.value, "__notes__", ()))
    assert len(notes) == 1
    assert "policy_id=a9" in notes[0]
    assert "assignment_group_index=0" in notes[0]
    assert "seat=0" in notes[0]
    assert "outer_elapsed_s=" in notes[0]
    telemetry = tracker.telemetry()
    assert telemetry["active_tasks"] == telemetry["outstanding_tasks"] == 0
    native_stage = telemetry["native_first_actor_substage"]
    assert native_stage["active_actor_round_gates"] == 0
    assert (
        1
        <= native_stage["maximum_active_native_actor_calls"]
        <= S._NATIVE_ACTOR_CONCURRENCY
    )
    assert native_stage["native_call_counts_by_policy"] == {
        "a9": 2,
        "run3": 1,
        "run42": 1,
    }
    assert native_stage["native_failure_counts_by_policy"] == {
        "a9": 1,
        "run3": 0,
        "run42": 0,
    }


def test_final_native_submit_rejection_atomically_releases_script_waiters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lanes = (
        _FenceLane(0, ("a9", "run42")),
        _FenceLane(1, ("run42", "a9")),
        _FenceLane(2, ("script:committed_rush", "script:late_reserve")),
        _FenceLane(3, ("script:late_reserve", "script:committed_rush")),
        _FenceLane(4, ("script-expander", "script-random")),
        _FenceLane(5, ("script-random", "script-expander")),
        _FenceLane(6, ("a9", "run3")),
        _FenceLane(7, ("run3", "a9")),
    )
    prepared = _FencePreparedRound(lanes)
    calls = []
    lock = threading.Lock()

    def actor(_coordinator, _prepared, key, bound, *_rest):
        with lock:
            calls.append((key, bound.policy_id))
        return bound.policy_id

    original_submit = R.HostTaskTracker.submit
    submissions = 0

    class FinalSubmitRejected(RuntimeError):
        pass

    def rejecting_submit(self, executor, function, /, *args, **kwargs):
        nonlocal submissions
        submissions += 1
        if submissions == 16:
            time.sleep(0.02)
            raise FinalSubmitRejected("final-native-submit-rejected")
        return original_submit(self, executor, function, *args, **kwargs)

    monkeypatch.setattr(R.HostTaskTracker, "submit", rejecting_submit)
    modules = _fence_modules(actor)
    tracker = S._make_native_first_task_tracker(modules)
    futures = []
    with ThreadPoolExecutor(max_workers=S.CPU_WORKERS) as executor:
        with pytest.raises(FinalSubmitRejected, match="final-native-submit-rejected"):
            for key, bound in _wave28_fence_jobs(prepared):
                futures.append(
                    tracker.submit(
                        executor,
                        actor,
                        None,
                        prepared,
                        key,
                        bound,
                        None,
                        None,
                        None,
                        None,
                    )
                )
        assert len(futures) == 15
        assert [future.result(timeout=1.0) for future in futures]
    assert len(calls) == 15
    telemetry = tracker.telemetry()
    assert telemetry["active_tasks"] == telemetry["outstanding_tasks"] == 0
    native_stage = telemetry["native_first_actor_substage"]
    assert native_stage["aborted_actor_submissions"] == 1
    assert native_stage["active_actor_round_gates"] == 0
    assert native_stage["active_native_actor_calls"] == 0
    assert native_stage["maximum_active_native_actor_calls"] == 1
    assert native_stage["native_call_counts_by_policy"] == {
        "a9": 3,
        "run3": 2,
        "run42": 2,
    }


def test_early_native_submit_rejection_releases_first_native_waiter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lanes = (
        _FenceLane(0, ("a9", "run42")),
        _FenceLane(1, ("script-expander", "script-random")),
    )
    prepared = _FencePreparedRound(lanes)
    calls = []

    def actor(_coordinator, _prepared, key, bound, *_rest):
        calls.append((key, bound.policy_id))
        return bound.policy_id

    original_submit = R.HostTaskTracker.submit
    submissions = 0

    class EarlyNativeSubmitRejected(RuntimeError):
        pass

    def rejecting_submit(self, executor, function, /, *args, **kwargs):
        nonlocal submissions
        submissions += 1
        if submissions == 2:
            raise EarlyNativeSubmitRejected("second-native-submit-rejected")
        return original_submit(self, executor, function, *args, **kwargs)

    monkeypatch.setattr(R.HostTaskTracker, "submit", rejecting_submit)
    modules = _fence_modules(actor)
    tracker = S._make_native_first_task_tracker(modules)
    futures = []
    with ThreadPoolExecutor(max_workers=S.CPU_WORKERS) as executor:
        with pytest.raises(
            EarlyNativeSubmitRejected, match="second-native-submit-rejected"
        ):
            for key, bound in _wave28_fence_jobs(prepared):
                futures.append(
                    tracker.submit(
                        executor,
                        actor,
                        None,
                        prepared,
                        key,
                        bound,
                        None,
                        None,
                        None,
                        None,
                    )
                )
        assert len(futures) == 1
        assert futures[0].result(timeout=1.0) == "a9"
    assert calls == [((lanes[0], 0), "a9")]
    telemetry = tracker.telemetry()
    native_stage = telemetry["native_first_actor_substage"]
    assert telemetry["active_tasks"] == telemetry["outstanding_tasks"] == 0
    assert native_stage["aborted_actor_submissions"] == 1
    assert native_stage["active_actor_round_gates"] == 0
    assert native_stage["active_native_actor_calls"] == 0
    assert native_stage["maximum_active_native_actor_calls"] == 1
    assert native_stage["native_call_counts_by_policy"] == {
        "a9": 1,
        "run3": 0,
        "run42": 0,
    }


def test_native_fence_covers_wave137_s8_n4_s4_topology() -> None:
    lanes = (
        _FenceLane(0, ("script-expander", "script-random")),
        _FenceLane(1, ("script-random", "script-expander")),
        _FenceLane(2, ("script:recontact_scout", "script:hard_draw_staller")),
        _FenceLane(3, ("script:hard_draw_staller", "script:recontact_scout")),
        _FenceLane(4, ("a9", "run42")),
        _FenceLane(5, ("run42", "a9")),
        _FenceLane(6, ("script:castle_hub_capture", "script:castle_hub_defender")),
        _FenceLane(7, ("script:castle_hub_defender", "script:castle_hub_capture")),
    )
    prepared = _FencePreparedRound(lanes)
    intervals = []
    lock = threading.Lock()

    def actor(_coordinator, _prepared, key, bound, *_rest):
        started = time.monotonic()
        time.sleep(0.006 if bound.policy_id in S._NATIVE_EXTERNAL_POLICY_IDS else 0.001)
        finished = time.monotonic()
        with lock:
            intervals.append((key, bound.policy_id, started, finished))
        return bound.policy_id

    modules = _fence_modules(actor)
    tracker = S._make_native_first_task_tracker(modules)
    jobs = _wave28_fence_jobs(prepared)
    assert [bound.policy_id in S._NATIVE_EXTERNAL_POLICY_IDS for _, bound in jobs] == (
        [False] * 8 + [True] * 4 + [False] * 4
    )
    with ThreadPoolExecutor(max_workers=S.CPU_WORKERS) as executor:
        futures = [
            tracker.submit(
                executor,
                actor,
                None,
                prepared,
                key,
                bound,
                None,
                None,
                None,
                None,
            )
            for key, bound in jobs
        ]
        assert R._resolve_all(futures) == [bound.policy_id for _, bound in jobs]
    native = sorted(
        (row for row in intervals if row[1] in S._NATIVE_EXTERNAL_POLICY_IDS),
        key=lambda row: row[2],
    )
    scripts = [row for row in intervals if row[1] not in S._NATIVE_EXTERNAL_POLICY_IDS]
    assert sorted(row[1] for row in native) == ["a9", "a9", "run42", "run42"]
    assert max(row[3] for row in native) <= min(row[2] for row in scripts)
    native_stage = tracker.telemetry()["native_first_actor_substage"]
    assert (
        1
        <= native_stage["maximum_active_native_actor_calls"]
        <= S._NATIVE_ACTOR_CONCURRENCY
    )
    assert native_stage["active_actor_round_gates"] == 0


def test_final_script_submit_rejection_releases_wave137_waiters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lanes = (
        _FenceLane(0, ("script-expander", "script-random")),
        _FenceLane(1, ("script-random", "script-expander")),
        _FenceLane(2, ("script:recontact_scout", "script:hard_draw_staller")),
        _FenceLane(3, ("script:hard_draw_staller", "script:recontact_scout")),
        _FenceLane(4, ("a9", "run42")),
        _FenceLane(5, ("run42", "a9")),
        _FenceLane(6, ("script:castle_hub_capture", "script:castle_hub_defender")),
        _FenceLane(7, ("script:castle_hub_defender", "script:castle_hub_capture")),
    )
    prepared = _FencePreparedRound(lanes)
    calls = []
    lock = threading.Lock()

    def actor(_coordinator, _prepared, key, bound, *_rest):
        with lock:
            calls.append((key, bound.policy_id))
        return bound.policy_id

    original_submit = R.HostTaskTracker.submit
    submissions = 0

    class FinalScriptSubmitRejected(RuntimeError):
        pass

    def rejecting_submit(self, executor, function, /, *args, **kwargs):
        nonlocal submissions
        submissions += 1
        if submissions == 16:
            raise FinalScriptSubmitRejected("final-script-submit-rejected")
        return original_submit(self, executor, function, *args, **kwargs)

    monkeypatch.setattr(R.HostTaskTracker, "submit", rejecting_submit)
    modules = _fence_modules(actor)
    tracker = S._make_native_first_task_tracker(modules)
    futures = []
    with ThreadPoolExecutor(max_workers=S.CPU_WORKERS) as executor:
        with pytest.raises(FinalScriptSubmitRejected, match="final-script-submit-rejected"):
            for key, bound in _wave28_fence_jobs(prepared):
                futures.append(
                    tracker.submit(
                        executor,
                        actor,
                        None,
                        prepared,
                        key,
                        bound,
                        None,
                        None,
                        None,
                        None,
                    )
                )
        assert len(futures) == 15
        assert [future.result(timeout=1.0) for future in futures]
    assert len(calls) == 15
    telemetry = tracker.telemetry()
    native_stage = telemetry["native_first_actor_substage"]
    assert telemetry["active_tasks"] == telemetry["outstanding_tasks"] == 0
    assert native_stage["aborted_actor_submissions"] == 1
    assert native_stage["active_actor_round_gates"] == 0
    assert native_stage["active_native_actor_calls"] == 0
    assert native_stage["maximum_active_native_actor_calls"] == 1


def test_main_failure_envelope_preserves_native_diagnostic_notes(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    def fail_status(_args):
        error = RuntimeError("native-timeout")
        error.add_note("policy_id=run42 outer_elapsed_s=0.151000000")
        error.add_note("assignment_group_index=198 seat=1 round_ordinal=417")
        raise error

    monkeypatch.setattr(S, "_run_status", fail_status)
    assert S.main(["--output", str(tmp_path), "status"]) == 78
    captured = capsys.readouterr()
    assert captured.out == ""
    payload = json.loads(captured.err)
    assert payload == {
        "error": "RuntimeError: native-timeout",
        "error_notes": [
            "policy_id=run42 outer_elapsed_s=0.151000000",
            "assignment_group_index=198 seat=1 round_ordinal=417",
        ],
        "format": S.FORMAT,
        "production_admissible": False,
        "production_ready": False,
        "stage": "status",
        "status": "failed-closed",
        "version": S.VERSION,
    }
