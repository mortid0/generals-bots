from __future__ import annotations

import copy
from concurrent.futures import ThreadPoolExecutor
import os
import threading
import time

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from training import wire as W
from training.lg45 import production_rollout_rehearsal as R


class _SchedulerCompiled:
    batch_size = R.PARENT_BATCH_SIZE


def _fake_wave_result(wave):
    ordinal = wave["wave_ordinal"]
    return {
        "deterministic": {
            "action_payload_sha256": f"{ordinal:064x}",
            "wave_id": wave["wave_id"],
        }
    }


def _run_fake_pass(
    manifest,
    *,
    cpu_workers,
    exercise_resume=True,
    progress_callback=None,
    initial_progress=None,
):
    compiled = _SchedulerCompiled()
    tracker = R.HostTaskTracker(cpu_workers)
    dispatcher = R.SerializedParentB16Dispatcher(compiled)
    with ThreadPoolExecutor(max_workers=cpu_workers) as executor:
        result = R._run_pass(
            manifest,
            object(),
            object(),
            compiled,
            cpu_device=None,
            exercise_resume=exercise_resume,
            executor=executor,
            task_tracker=tracker,
            parent_dispatcher=dispatcher,
            script_dispatcher=object(),
            cpu_workers=cpu_workers,
            progress_callback=progress_callback,
            initial_progress=initial_progress,
        )
    return result, tracker


@pytest.fixture(scope="module")
def manifest():
    return R.build_rehearsal_manifest(max_turns=3)


def test_manifest_covers_all_rows_rounds_and_remains_no_go(manifest):
    assert manifest["group_count"] == 48
    assert manifest["game_lanes"] == 96
    assert manifest["logical_actor_sessions"] == 192
    assert manifest["logical_actor_sessions"] <= manifest["max_rehearsal_lanes"]
    assert manifest["production_ready"] is False
    assert manifest["go_for_bulk_generation"] is False
    assert manifest["bulk_output_performed"] is False
    assert manifest["production_dimension_gate"] == {
        "production_dimensions": [
            [height, width]
            for height in range(18, 22)
            for width in range(18, 22)
        ],
        "rehearsal_covers_all_production_dimensions": False,
        "status": "open-blocker-homogeneous-b16-only",
    }
    rows = {}
    for wrapper in manifest["groups"]:
        group = wrapper["source_group"]
        rows.setdefault((group["phase"], group["matchup_id"]), []).append(
            group["episode_sequence"]
        )
    assert len(rows) == 12
    assert all(len(values) == 4 for values in rows.values())
    assert all(
        values == ([0, 1, 2, 3] if phase == "mixed" else [0, 0, 0, 0])
        for (phase, _), values in rows.items()
    )
    phases = [item["source_group"]["phase"] for item in manifest["groups"]]
    assert phases == sorted(phases, key=lambda value: value == "natural-calibration")


def test_waves_are_b16_exact_without_padding(manifest):
    assert len(manifest["waves"]) == 10
    assert sum(item["game_lanes"] for item in manifest["waves"]) == 96
    assert max(item["actor_sessions"] for item in manifest["waves"]) == 32
    parent = [item for item in manifest["waves"] if item["parent_batch_size"]]
    assert len(parent) == 3
    assert all(item["parent_batch_size"] == 16 for item in parent)
    assert sum(item["parent_batch_size"] for item in parent) == 48
    assert all(
        item["parent_batch_size"] in (0, 16) for item in manifest["waves"]
    )


def test_groups_preserve_atomic_stickiness_and_exact_seat_swap(manifest):
    sticky = set()
    boards = set()
    for wrapper in manifest["groups"]:
        group = wrapper["source_group"]
        assert group["sticky_scope"] == R.O.STICKY_SCOPE
        assert group["reset_boundary_before"] is True
        assert group["members"][0]["policies_by_seat"] == group["members"][1][
            "policies_by_seat"
        ][::-1]
        sticky.add(group["sticky_identity_sha256"])
        boards.add((group["root_id"], group["board_slot"]))
    assert len(sticky) == len(boards) == 48


def test_cursor_restart_reproduces_next_assignment(manifest):
    cursor = R.RehearsalCursor(manifest)
    for wrapper in manifest["groups"][:28]:
        cursor.commit(wrapper["source_group"]["sticky_identity_sha256"])
    snapshot = cursor.snapshot()
    restored = R.RehearsalCursor(manifest, snapshot=snapshot)
    assert restored.snapshot() == snapshot
    assert restored.cursor == 28
    assert restored.current()["rehearsal_group_ordinal"] == 29
    assert restored.current()["source_group"]["phase"] == "natural-calibration"


def test_cursor_and_dimension_gate_fail_closed(manifest):
    cursor = R.RehearsalCursor(manifest)
    with pytest.raises(R.ProductionRehearsalError, match="cannot skip"):
        cursor.commit("0" * 64)
    snapshot = cursor.snapshot()
    snapshot["cursor"] = 1
    with pytest.raises(R.ProductionRehearsalError, match="hash mismatch"):
        R.RehearsalCursor(manifest, snapshot=snapshot)
    changed = copy.deepcopy(manifest)
    changed["production_dimension_gate"][
        "rehearsal_covers_all_production_dimensions"
    ] = True
    changed.pop("manifest_sha256")
    changed["manifest_sha256"] = R.identity_sha256(changed)
    with pytest.raises(R.ProductionRehearsalError, match="blocker was weakened"):
        R.validate_rehearsal_manifest(changed)


def test_board_seed_is_group_bound_and_deterministic(manifest):
    left = manifest["groups"][0]["source_group"]["sticky_identity_sha256"]
    right = manifest["groups"][1]["source_group"]["sticky_identity_sha256"]
    assert R._board_seed(left, 0) == R._board_seed(left, 0)
    assert R._board_seed(left, 0) != R._board_seed(left, 1)
    assert R._board_seed(left, 0) != R._board_seed(right, 0)


def test_external_call_boundary_accepts_only_wire_frame():
    class Session:
        def act(self, frame):
            assert isinstance(frame, W.WireFrame)
            return (1, 0, 0, 0, 0)

    zeros = jnp.zeros((18, 19), dtype=jnp.int32)
    frame = W.WireFrame(
        type_grid=zeros,
        owner_grid=zeros,
        army_grid=zeros,
        turn=jnp.int32(0),
        my_land=jnp.int32(1),
        my_army=jnp.int32(1),
        opp_land=jnp.int32(1),
        opp_army=jnp.int32(1),
    )
    action, started, finished = R._call_public_session(
        Session(), frame, jnp.zeros(()).device
    )
    assert action == (1, 0, 0, 0, 0)
    assert finished >= started


def test_shared_public_boundary_crops_padded_engine_cells_for_all_actor_paths(
    monkeypatch,
):
    type_grid = jnp.full((21, 21), 77, dtype=jnp.int32)
    owner_grid = jnp.full((21, 21), 88, dtype=jnp.int32)
    army_grid = jnp.full((21, 21), 99, dtype=jnp.int32)
    type_grid = type_grid.at[:18, :19].set(W.TYPE_PLAIN)
    owner_grid = owner_grid.at[:18, :19].set(W.OWNER_NEUTRAL)
    army_grid = army_grid.at[:18, :19].set(0)
    padded = W.WireFrame(
        type_grid=type_grid,
        owner_grid=owner_grid,
        army_grid=army_grid,
        turn=jnp.int32(0),
        my_land=jnp.int32(1),
        my_army=jnp.int32(1),
        opp_land=jnp.int32(1),
        opp_army=jnp.int32(1),
    )
    monkeypatch.setattr(R.game, "get_observation", lambda _state, _seat: object())
    monkeypatch.setattr(R.W, "encode_wire", lambda _observation: padded)
    device = jnp.zeros(()).device
    frame = R._public_frame(object(), 0, device)
    for name in ("type_grid", "owner_grid", "army_grid"):
        value = getattr(frame, name)
        assert value.shape == R.GRID_DIMS
        assert value.dtype == jnp.int32
    assert not bool(jnp.any(frame.type_grid == 77))
    assert not bool(jnp.any(frame.owner_grid == 88))
    assert not bool(jnp.any(frame.army_grid == 99))

    class Session:
        def act(self, public_frame):
            assert all(
                getattr(public_frame, name).shape == R.GRID_DIMS
                for name in ("type_grid", "owner_grid", "army_grid")
            )
            return (1, 0, 0, 0, 0)

    action, _, _ = R._call_public_session(Session(), frame, device)
    assert action == (1, 0, 0, 0, 0)

    compiled = _FakeB16Compiled()
    dispatcher = R.SerializedParentB16Dispatcher(compiled)
    slots = tuple((index, index % 2) for index in range(16))
    parent = R.ParentB16Wave(
        compiled, slots, dispatcher=dispatcher, wave_id="cropped-public-frame"
    )
    actions = parent.act(
        {slot: frame for slot in slots}, wave_id="cropped-public-frame"
    )
    assert len(actions) == 16
    assert compiled.calls == 1


def test_replay_gate_rejects_one_action_digest_change():
    first = {
        "waves": [
            {
                "deterministic": {
                    "action_payload_sha256": "1" * 64,
                    "wave_id": "one",
                }
            }
        ]
    }
    second = copy.deepcopy(first)
    second["waves"][0]["deterministic"]["action_payload_sha256"] = "2" * 64
    with pytest.raises(R.ProductionRehearsalError, match="exact replay mismatch"):
        R._exact_replay_gate(first, second)


def test_gpu_preflight_allows_only_own_context(monkeypatch):
    monkeypatch.setattr(R.B, "_query_gpu_processes", lambda: {os.getpid(): 886})
    assert R._require_no_foreign_gpu_processes() == {os.getpid(): 886}
    monkeypatch.setattr(
        R.B, "_query_gpu_processes", lambda: {os.getpid(): 886, 123456: 20}
    )
    with pytest.raises(R.ProductionRehearsalError, match="123456"):
        R._require_no_foreign_gpu_processes()


def test_serial_1_8_24_scheduler_parity(manifest, monkeypatch):
    monkeypatch.setattr(
        R,
        "_run_wave_once",
        lambda _manifest, wave, *_args, **_kwargs: _fake_wave_result(wave),
    )
    reports = [
        _run_fake_pass(manifest, cpu_workers=workers)[0]
        for workers in R.CPU_WORKER_CHOICES
    ]
    expected = {
        name: reports[0][name]
        for name in ("complete_cursor", "restart_resume", "waves")
    }
    for workers, report in zip(R.CPU_WORKER_CHOICES, reports, strict=True):
        assert {
            name: report[name]
            for name in ("complete_cursor", "restart_resume", "waves")
        } == expected
        assert report["parallelism"]["cpu_workers"] == workers
        assert report["parallelism"]["peak_buffered_waves"] <= 3


def test_out_of_order_completion_keeps_manifest_commit_order(manifest, monkeypatch):
    later_started = threading.Event()

    def fake(_manifest, wave, *_args, **_kwargs):
        if wave["wave_ordinal"] == 1:
            assert later_started.wait(timeout=2.0)
            time.sleep(0.03)
        elif wave["wave_ordinal"] == 2:
            later_started.set()
        return _fake_wave_result(wave)

    monkeypatch.setattr(R, "_run_wave_once", fake)
    report, _ = _run_fake_pass(
        manifest, cpu_workers=8, exercise_resume=False
    )
    assert report["parallelism"]["completion_order"][0] != manifest["waves"][0][
        "wave_id"
    ]
    assert [item["deterministic"]["wave_id"] for item in report["waves"]] == [
        wave["wave_id"] for wave in manifest["waves"]
    ]
    assert report["complete_cursor"]["cursor"] == 48


def test_calibration_waits_for_authenticated_resume_fence(manifest, monkeypatch):
    fence_committed = threading.Event()

    def fake(_manifest, wave, *_args, **_kwargs):
        if wave["wave_ordinal"] >= 7:
            assert fence_committed.is_set()
        return _fake_wave_result(wave)

    def checkpoint(state):
        if state["complete_cursor"]["cursor"] == 28:
            assert state["restart_resume"]["restored_next_group_ordinal"] == 29
            fence_committed.set()

    monkeypatch.setattr(R, "_run_wave_once", fake)
    report, _ = _run_fake_pass(
        manifest, cpu_workers=24, progress_callback=checkpoint
    )
    assert fence_committed.is_set()
    assert report["restart_resume"]["mixed_groups_committed"] == 28


def test_crash_journal_resume_is_exact_and_has_no_cursor_hole(
    manifest, monkeypatch, tmp_path
):
    progress = tmp_path / "progress"
    progress.mkdir()
    prefix_three_committed = threading.Event()

    def crash(_manifest, wave, *_args, **_kwargs):
        if wave["wave_ordinal"] == 4:
            assert prefix_three_committed.wait(timeout=2.0)
            raise RuntimeError("injected wave crash")
        return _fake_wave_result(wave)

    def checkpoint(state):
        R._write_pass_progress(progress, "primary", manifest, state)
        if state["complete_cursor"]["cursor"] == 12:
            prefix_three_committed.set()

    monkeypatch.setattr(R, "_run_wave_once", crash)
    with pytest.raises(RuntimeError, match="injected wave crash"):
        _run_fake_pass(
            manifest, cpu_workers=8, progress_callback=checkpoint
        )
    restored = R._load_pass_progress(progress, "primary", manifest)
    assert restored is not None
    assert len(restored["waves"]) == 3
    assert restored["complete_cursor"]["cursor"] == 12
    cursor = R.RehearsalCursor(
        manifest, snapshot=restored["complete_cursor"]
    )
    assert cursor.current()["rehearsal_group_ordinal"] == 13

    resumed_calls = []

    def finish(_manifest, wave, *_args, **_kwargs):
        resumed_calls.append(wave["wave_ordinal"])
        return _fake_wave_result(wave)

    monkeypatch.setattr(R, "_run_wave_once", finish)
    resumed, _ = _run_fake_pass(
        manifest,
        cpu_workers=24,
        progress_callback=checkpoint,
        initial_progress=restored,
    )
    assert min(resumed_calls) == 4
    assert resumed["parallelism"]["resumed_waves"] == 3
    assert resumed["complete_cursor"]["cursor"] == 48
    loaded_complete = R._load_pass_progress(progress, "primary", manifest)
    assert loaded_complete is not None
    assert loaded_complete["waves"] == resumed["waves"]

    tampered = R._pass_progress_record("primary", manifest, loaded_complete)
    tampered["wave_results"][0]["deterministic"]["wave_id"] = "tampered"
    payload = copy.deepcopy(tampered)
    payload.pop("progress_sha256")
    tampered["progress_sha256"] = R.identity_sha256(payload)
    with pytest.raises(R.ProductionRehearsalError, match="wave prefix"):
        R._validate_pass_progress(tampered, "primary", manifest)

    fake_fence = R._pass_progress_record("primary", manifest, loaded_complete)
    fake_fence["restart_resume"]["restored_next_group_ordinal"] = 30
    payload = copy.deepcopy(fake_fence)
    payload.pop("progress_sha256")
    fake_fence["progress_sha256"] = R.identity_sha256(payload)
    with pytest.raises(R.ProductionRehearsalError, match="resume fence content"):
        R._validate_pass_progress(fake_fence, "primary", manifest)


def test_shared_executor_task_and_wave_bounds(manifest, monkeypatch):
    def fake(_manifest, wave, *_args, **kwargs):
        tracker = kwargs["task_tracker"]
        executor = kwargs["executor"]
        tasks = [
            tracker.submit(executor, time.sleep, 0.003) for _ in range(16)
        ]
        R._resolve_all(tasks)
        return _fake_wave_result(wave)

    monkeypatch.setattr(R, "_run_wave_once", fake)
    report, tracker = _run_fake_pass(
        manifest, cpu_workers=24, exercise_resume=False
    )
    telemetry = tracker.telemetry()
    assert report["parallelism"]["peak_buffered_waves"] <= 3
    assert telemetry["maximum_active_tasks"] <= 24
    assert telemetry["maximum_outstanding_tasks"] <= 51
    assert telemetry["active_tasks"] == telemetry["outstanding_tasks"] == 0


def _parent_frame(shape=(18, 19), *, grid_dtype=jnp.int32, scalar_shape=()):
    grid = jnp.zeros(shape, dtype=grid_dtype)
    scalar = jnp.zeros(scalar_shape, dtype=jnp.int32)
    return W.WireFrame(
        type_grid=grid,
        owner_grid=grid,
        army_grid=grid,
        turn=scalar,
        my_land=scalar,
        my_army=scalar,
        opp_land=scalar,
        opp_army=scalar,
    )


class _FakeB16Compiled:
    batch_size = R.PARENT_BATCH_SIZE

    def __init__(
        self,
        *,
        action=(1, 0, 0, 0, 0),
        action_dtype=jnp.int32,
        legal_shape=(16,),
        legal_dtype=jnp.bool_,
        finite_shape=(16,),
        finite_dtype=jnp.bool_,
    ):
        self.device = jnp.zeros(()).device
        self.calls = 0
        self.action = action
        self.action_dtype = action_dtype
        self.legal_shape = legal_shape
        self.legal_dtype = legal_dtype
        self.finite_shape = finite_shape
        self.finite_dtype = finite_dtype

    def initialize(self, frame, seats):
        self.calls += 1
        time.sleep(0.01)
        assert frame.type_grid.shape == (16, 18, 19)
        assert seats.shape == (16,)
        carry = jnp.zeros((16, 1), dtype=jnp.int32)
        actions = jnp.tile(
            jnp.asarray(self.action, dtype=self.action_dtype), (16, 1)
        )
        legal = jnp.ones(self.legal_shape, dtype=self.legal_dtype)
        finite = jnp.ones(self.finite_shape, dtype=self.finite_dtype)
        return carry, carry, actions, legal, finite

    def update(self, memory, history, frame, seats):
        return self.initialize(frame, seats)


def _script_frame(grid_dims=(18, 19), *, turn=0):
    height, width = grid_dims
    row, column = height // 2, width // 2
    type_grid = jnp.full(grid_dims, W.TYPE_PLAIN, dtype=jnp.int32)
    owner_grid = jnp.full(grid_dims, W.OWNER_NEUTRAL, dtype=jnp.int32)
    army_grid = jnp.zeros(grid_dims, dtype=jnp.int32)
    type_grid = type_grid.at[row, column].set(W.TYPE_GENERAL)
    owner_grid = owner_grid.at[row, column].set(W.OWNER_ME)
    owner_grid = owner_grid.at[2, 2].set(W.OWNER_ME)
    army_grid = army_grid.at[row, column].set(8)
    army_grid = army_grid.at[2, 2].set(100)
    return W.WireFrame(
        type_grid=type_grid,
        owner_grid=owner_grid,
        army_grid=army_grid,
        turn=jnp.asarray(turn, dtype=jnp.int32),
        my_land=jnp.int32(2),
        my_army=jnp.int32(108),
        opp_land=jnp.int32(0),
        opp_army=jnp.int32(0),
    )


def _assert_tree_exact(left, right):
    left_leaves = jax.tree.leaves(left)
    right_leaves = jax.tree.leaves(right)
    assert len(left_leaves) == len(right_leaves)
    assert all(
        np.array_equal(np.asarray(a), np.asarray(b))
        for a, b in zip(left_leaves, right_leaves, strict=True)
    )


@pytest.fixture(scope="module")
def script_kernel_dispatcher():
    device = jax.devices("cpu")[0]
    dispatcher = R.SerializedScriptKernelDispatcher(device)
    warmup = dispatcher.prewarm(_script_frame())
    assert warmup["compiled_kernel_count"] == 2
    assert warmup["fixed_padded_grid_dims"] == [21, 21]
    assert warmup["dynamic_grid_dims"] is True
    assert dispatcher.telemetry()["prewarm_calls"] == 2
    return device, dispatcher


def test_script_dispatcher_requires_one_explicit_prewarm(script_kernel_dispatcher):
    device, warmed = script_kernel_dispatcher
    cold = R.SerializedScriptKernelDispatcher(device)
    session = R.O.ScriptPublicSession(
        route="expander", seat=0, grid_dims=R.GRID_DIMS, seed=7
    )
    with pytest.raises(R.ProductionRehearsalError, match="not prewarmed"):
        cold.act(session, _script_frame())
    with pytest.raises(R.ProductionRehearsalError, match="prewarmed twice"):
        warmed.prewarm(_script_frame())


def test_script_dispatcher_uses_two_fixed_executables_across_all16_shapes(
    script_kernel_dispatcher,
):
    _, dispatcher = script_kernel_dispatcher
    before = dispatcher.telemetry()["calls"]
    for index, grid_dims in enumerate(R.PRODUCTION_GRID_DIMS):
        session = R.O.ScriptPublicSession(
            route="expander", seat=index % 2, grid_dims=grid_dims, seed=index
        )
        action = dispatcher.act(session, _script_frame(grid_dims))
        assert R._canonical_action_payload(action, grid_dims)
    telemetry = dispatcher.telemetry()
    assert telemetry["calls"] == before + len(R.PRODUCTION_GRID_DIMS)
    assert telemetry["compiled_kernel_count"] == 2
    assert telemetry["prewarm_calls"] == 2
    assert telemetry["signature_rejections"] == 0


@pytest.mark.parametrize("route", ("expander", "random"))
def test_compiled_script_matches_eager_late_nonpass_action_and_every_carry(
    script_kernel_dispatcher, route
):
    _, dispatcher = script_kernel_dispatcher
    frame_zero = _script_frame(turn=0)
    late_frame = _script_frame(turn=110)
    reference = R.O.ScriptPublicSession(
        route=route, seat=0, grid_dims=R.GRID_DIMS, seed=123
    )
    compiled = R.O.ScriptPublicSession(
        route=route, seat=0, grid_dims=R.GRID_DIMS, seed=123
    )
    memory = R.M.init_from_frame(frame_zero)
    for session in (reference, compiled):
        session._last_turn = 109
        session._memory = memory
    expected = reference.act(late_frame)
    actual = dispatcher.act(compiled, late_frame)
    assert actual == expected
    if route == "expander":
        assert actual[0] == R.Policy.ENGINE_KIND_MOVE
    assert compiled._last_turn == reference._last_turn == 110
    _assert_tree_exact(compiled._rng_key, reference._rng_key)
    _assert_tree_exact(compiled._script_state, reference._script_state)
    _assert_tree_exact(compiled._memory, reference._memory)


def test_compiled_legality_matches_frozen_reference_for_malformed_and_all_kinds(
    script_kernel_dispatcher,
):
    _, dispatcher = script_kernel_dispatcher
    frame = _script_frame()
    memory = R.M.init_from_frame(frame)
    row, column = R.GRID_DIMS[0] // 2, R.GRID_DIMS[1] // 2
    actions = (
        (1, 0, 0, 0, 0),
        (1, 0, 0, 1, 0),
        (0, row, column, 0, 0),
        (0, 0, 0, 0, 0),
        (2, 2, 2, 0, 0),
        (2, 2, 2, 1, 0),
        (0, -1, 0, 0, 0),
        (0, 999, 999, 9, 9),
        (9, 0, 0, 0, 0),
        (1, 0),
        (),
    )
    before_fast = dispatcher.telemetry()["canonical_pass_fast_paths"]
    for action in actions:
        expected = R.A._public_action_legal(
            frame, memory, 0, R.GRID_DIMS, action
        )
        actual = dispatcher.is_public_action_legal(
            frame, memory, R.GRID_DIMS, action
        )
        assert actual is expected
    telemetry = dispatcher.telemetry()
    assert telemetry["canonical_pass_fast_paths"] >= before_fast + 2
    assert telemetry["compiled_kernel_count"] == 2
    assert telemetry["signature_rejections"] == 0


def test_script_dispatcher_serializes_concurrent_sessions(script_kernel_dispatcher):
    _, dispatcher = script_kernel_dispatcher
    sessions = [
        R.O.ScriptPublicSession(
            route=("expander" if index % 2 == 0 else "random"),
            seat=index % 2,
            grid_dims=R.GRID_DIMS,
            seed=index + 1000,
        )
        for index in range(8)
    ]
    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = [
            executor.submit(dispatcher.act, session, _script_frame())
            for session in sessions
        ]
        assert all(R._canonical_action_payload(future.result()) for future in futures)
    telemetry = dispatcher.telemetry()
    assert telemetry["maximum_active_calls"] == 1
    assert telemetry["compiled_kernel_count"] == 2
    assert telemetry["signature_rejections"] == 0


def test_native_real_callsite_matches_frozen_session_and_closes_on_illegal(
    script_kernel_dispatcher,
):
    device, dispatcher = script_kernel_dispatcher
    frame = _script_frame()
    row, column = R.GRID_DIMS[0] // 2, R.GRID_DIMS[1] // 2

    class Outcome:
        def __init__(self, action):
            self.action = action
            self.fault = None
            self.forfeit = None
            self.forfeited = False

    class Harness:
        def __init__(self, action):
            self.action = action
            self.closed = False
            self.requests = []

        def request(self, payload):
            self.requests.append(payload)
            return Outcome(self.action)

        def close(self):
            self.closed = True

    def native(action):
        session = object.__new__(R.A.NativePublicSession)
        session.seat = 0
        session.grid_dims = R.GRID_DIMS
        session._memory = None
        session._last_turn = None
        session._closed = False
        session._harness = Harness(action)
        return session

    legal_action = (0, row, column, 0, 0)
    reference = native(legal_action)
    compiled = native(legal_action)
    expected = reference.act(frame)
    actual, started, finished = R._call_public_session(
        compiled, frame, device, dispatcher
    )
    assert actual == expected == legal_action
    assert finished >= started
    assert compiled._harness.requests == reference._harness.requests
    assert compiled._last_turn == reference._last_turn == 0
    _assert_tree_exact(compiled._memory, reference._memory)
    assert not compiled._closed and not reference._closed

    illegal_action = (2, 2, 2, 1, 0)
    reference_bad = native(illegal_action)
    compiled_bad = native(illegal_action)
    with pytest.raises(R.A.FrozenPolicyAdapterError, match="public-illegal"):
        reference_bad.act(frame)
    with pytest.raises(R.A.FrozenPolicyAdapterError, match="public-illegal"):
        R._call_public_session(compiled_bad, frame, device, dispatcher)
    assert reference_bad._closed and compiled_bad._closed
    assert reference_bad._harness.closed and compiled_bad._harness.closed
    assert reference_bad._memory is None and compiled_bad._memory is None
    assert reference_bad._last_turn is None and compiled_bad._last_turn is None


def test_mixed_script_wave_t12_is_exact_at_w1_and_w24(
    script_kernel_dispatcher,
):
    device, script_dispatcher = script_kernel_dispatcher
    manifest = R.build_rehearsal_manifest(max_turns=12)
    boards = R.materialize_boards(manifest, cpu_device=device)
    wave = next(
        item for item in manifest["waves"] if item["wave_id"] == "mixed-scripts"
    )

    class Registry:
        def open_session(self, policy_id, *, seat, grid_dims, seed):
            route = R.O.SCRIPT_POLICY_ROUTES.get(policy_id)
            if route is None:
                raise AssertionError(f"unexpected mixed-script policy {policy_id}")
            return R.O.ScriptPublicSession(
                route=route,
                seat=seat,
                grid_dims=grid_dims,
                seed=seed,
            )

    def run(workers):
        compiled_parent = _SchedulerCompiled()
        parent_dispatcher = R.SerializedParentB16Dispatcher(compiled_parent)
        tracker = R.HostTaskTracker(workers)
        with ThreadPoolExecutor(max_workers=workers) as executor:
            result = R._run_wave_once(
                manifest,
                wave,
                boards,
                Registry(),
                compiled_parent,
                cpu_device=device,
                executor=executor,
                task_tracker=tracker,
                parent_dispatcher=parent_dispatcher,
                script_dispatcher=script_dispatcher,
            )
        return result, tracker.telemetry()

    serial, serial_tasks = run(1)
    parallel, parallel_tasks = run(24)
    for name in (
        "deterministic",
        "engine_illegal_actions",
        "forfeits",
        "matchup_action_ledgers",
        "parent_nonfinite_outputs",
        "parent_selector_illegal_actions",
        "protocol_faults",
        "session_shutdown",
        "stratum_action_ledgers",
        "terminal_games",
    ):
        assert parallel[name] == serial[name]
    assert serial["deterministic"]["turns"] == 12
    assert parallel["deterministic"]["turns"] == 12
    assert serial_tasks["active_tasks"] == serial_tasks["outstanding_tasks"] == 0
    assert parallel_tasks["active_tasks"] == parallel_tasks["outstanding_tasks"] == 0
    telemetry = script_dispatcher.telemetry()
    assert telemetry["compiled_kernel_count"] == 2
    assert telemetry["maximum_active_calls"] == 1
    assert telemetry["signature_rejections"] == 0


def test_b16_rejects_shape_slot_dtype_and_cross_wave_before_inference():
    compiled = _FakeB16Compiled()
    dispatcher = R.SerializedParentB16Dispatcher(compiled)
    slots = tuple((index, index % 2) for index in range(16))
    with pytest.raises(R.ProductionRehearsalError, match="16 unique"):
        R.ParentB16Wave(
            compiled,
            slots[:-1],
            dispatcher=dispatcher,
            wave_id="wave-a",
        )
    with pytest.raises(R.ProductionRehearsalError, match="16 unique"):
        R.ParentB16Wave(
            compiled,
            ((0, 0),) * 16,
            dispatcher=dispatcher,
            wave_id="wave-a",
        )
    malformed = list(slots)
    malformed[0] = (0, 2)
    with pytest.raises(R.ProductionRehearsalError, match="16 unique"):
        R.ParentB16Wave(
            compiled,
            malformed,
            dispatcher=dispatcher,
            wave_id="wave-a",
        )

    parent = R.ParentB16Wave(
        compiled, slots, dispatcher=dispatcher, wave_id="wave-a"
    )
    frames = {slot: _parent_frame() for slot in slots}
    missing = dict(frames)
    missing.pop(slots[-1])
    with pytest.raises(R.ProductionRehearsalError, match="slot set"):
        parent.act(missing, wave_id="wave-a")
    with pytest.raises(R.ProductionRehearsalError, match="cross-wave"):
        parent.act(frames, wave_id="wave-b")
    wrong_shape = dict(frames)
    wrong_shape[slots[0]] = _parent_frame((17, 19))
    with pytest.raises(R.ProductionRehearsalError, match="int32 18x19"):
        parent.act(wrong_shape, wave_id="wave-a")
    wrong_dtype = dict(frames)
    wrong_dtype[slots[0]] = _parent_frame(grid_dtype=jnp.float32)
    with pytest.raises(R.ProductionRehearsalError, match="int32 18x19"):
        parent.act(wrong_dtype, wave_id="wave-a")
    wrong_scalar = dict(frames)
    wrong_scalar[slots[0]] = _parent_frame(scalar_shape=(1,))
    with pytest.raises(R.ProductionRehearsalError, match="scalar int32"):
        parent.act(wrong_scalar, wave_id="wave-a")
    assert compiled.calls == 0


def test_b16_dispatcher_serializes_two_independent_wave_carries():
    compiled = _FakeB16Compiled()
    dispatcher = R.SerializedParentB16Dispatcher(compiled)
    slots = tuple((index, index % 2) for index in range(16))
    frames = {slot: _parent_frame() for slot in slots}
    parents = [
        R.ParentB16Wave(
            compiled,
            slots,
            dispatcher=dispatcher,
            wave_id=f"wave-{index}",
        )
        for index in range(2)
    ]
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [
            executor.submit(
                parent.act, frames, wave_id=f"wave-{index}"
            )
            for index, parent in enumerate(parents)
        ]
        assert all(len(future.result()) == 16 for future in futures)
    assert compiled.calls == 2
    assert dispatcher.telemetry()["maximum_active_calls"] == 1


def test_host_monitor_fires_process_footprint_hard_stop(monkeypatch, tmp_path):
    monkeypatch.setattr(R, "_descendant_pids", lambda _pid: {123})
    monkeypatch.setattr(R, "_proc_io", lambda _pids: (0, 0))
    monkeypatch.setattr(R, "_meminfo_value", lambda _name: 32 << 30)
    monkeypatch.setattr(
        R,
        "_proc_status_value",
        lambda _pid, name: (46 << 30) if name == "VmRSS" else 0,
    )
    monitor = R.HostResourceMonitor(tmp_path)
    monitor._sample()
    with pytest.raises(R.ProductionRehearsalError, match="45 GiB"):
        monitor.raise_if_failed()
    telemetry = monitor.stop()
    assert telemetry["hard_stop_triggered"] == "process-tree RSS+swap reached 45 GiB"


@pytest.mark.parametrize(
    "compiled,match",
    [
        (_FakeB16Compiled(action_dtype=jnp.float32), "output ABI"),
        (_FakeB16Compiled(legal_shape=(16, 1)), "output ABI"),
        (_FakeB16Compiled(finite_dtype=jnp.int32), "output ABI"),
        (_FakeB16Compiled(action=(1, 0, 0, 1, 0)), "noncanonical"),
        (_FakeB16Compiled(action=(2, 0, 0, 1, 0)), "noncanonical"),
    ],
)
def test_b16_rejects_raw_output_abi_and_noncanonical_actions(compiled, match):
    dispatcher = R.SerializedParentB16Dispatcher(compiled)
    slots = tuple((index, index % 2) for index in range(16))
    parent = R.ParentB16Wave(
        compiled, slots, dispatcher=dispatcher, wave_id="wave-a"
    )
    frames = {slot: _parent_frame() for slot in slots}
    with pytest.raises(R.ProductionRehearsalError, match=match):
        parent.act(frames, wave_id="wave-a")
    assert compiled.calls == 1


def test_partial_stage_submission_is_cancelled_and_drained():
    completed = threading.Event()

    def task():
        time.sleep(0.02)
        completed.set()

    class FailingTracker(R.HostTaskTracker):
        def __init__(self):
            super().__init__(8)
            self.attempts = 0

        def submit(self, executor, function, /, *args, **kwargs):
            self.attempts += 1
            if self.attempts == 2:
                raise RuntimeError("injected submit failure")
            return super().submit(executor, function, *args, **kwargs)

    tracker = FailingTracker()
    with ThreadPoolExecutor(max_workers=8) as executor:
        with pytest.raises(RuntimeError, match="injected submit failure"):
            R._submit_tracked(
                executor,
                tracker,
                ((task, ()), (task, ())),
            )
    assert completed.is_set()
    assert tracker.telemetry()["outstanding_tasks"] == 0


def test_abort_after_session_open_closes_partial_session_set():
    closed = []

    class Session:
        def close(self):
            closed.append(True)

    class Registry:
        def open_session(self, *_args, **_kwargs):
            return Session()

    checks = 0

    def abort():
        nonlocal checks
        checks += 1
        if checks == 3:
            raise R.ProductionRehearsalError("injected resource hard stop")

    lanes = [
        {
            "matched_member": 0,
            "policies_by_seat": ("run3", "a9"),
            "sticky_identity_sha256": "1" * 64,
        }
    ]
    with pytest.raises(R.ProductionRehearsalError, match="resource hard stop"):
        R._open_external_sessions(
            lanes, Registry(), None, abort_check=abort
        )
    assert closed == [True]
