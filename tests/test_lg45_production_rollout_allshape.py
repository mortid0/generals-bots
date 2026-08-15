from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import copy
from pathlib import Path
import threading
import time
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from generals.core import game
from training import wire as W
from training.lg45 import network as N
from training.lg45 import production_rollout_allshape as S


REPOSITORY = Path(__file__).resolve().parents[1]
PASS = (1, 0, 0, 0, 0)


@pytest.fixture(scope="module")
def plan5():
    return S.build_allshape_plan(REPOSITORY, 5_000_000)


@pytest.fixture(scope="module")
def plan50():
    return S.build_allshape_plan(REPOSITORY, 50_000_000)


@pytest.fixture(scope="module")
def gate_plan():
    return S.build_allshape_plan(REPOSITORY, 50_000_000, representative=True)


@pytest.fixture(scope="module")
def real_cpu_script_runtime():
    """One genuine 18x19 CPU prewarm shared by all script-route tests."""

    cpu_device = jax.devices("cpu")[0]
    assert cpu_device.platform == "cpu"
    state = _initial_state(dims=(18, 19), seed=8801)
    frame = S._native_public_frame(state, 0, (18, 19), cpu_device)
    dispatcher = S.R.SerializedScriptKernelDispatcher(cpu_device)
    prewarm = dispatcher.prewarm(frame)
    runtime = S._authenticate_script_runtime(dispatcher)
    assert runtime.require() is dispatcher
    assert runtime.telemetry()["prewarm_calls"] == 2
    return SimpleNamespace(
        cpu_device=cpu_device,
        dispatcher=dispatcher,
        prewarm=prewarm,
        runtime=runtime,
    )


def _phase_counts(plan, phase):
    waves = [wave for wave in plan["waves"] if wave["phase"] == phase]
    return (
        sum(wave["game_lanes"] // 2 for wave in waves),
        sum(wave["parent_sessions"] for wave in waves),
        sum(wave["parent_batch_plan"].count(16) for wave in waves),
        sum(wave["parent_batch_plan"].count(1) for wave in waves),
        len(waves),
    )


def test_literal_full_topologies_and_tail_costs(plan5, plan50):
    assert _phase_counts(plan5, "mixed") == (1045, 584, 29, 120, 254)
    assert _phase_counts(plan5, "natural-calibration") == (105, 64, 0, 64, 40)
    assert _phase_counts(plan50, "mixed") == (10356, 5832, 359, 88, 2393)
    assert _phase_counts(plan50, "natural-calibration") == (1042, 624, 31, 128, 231)
    assert plan5["topology"]["waves"] == 294
    assert plan50["topology"]["waves"] == 2624
    assert plan5["topology"]["dimension_group_counts"] == {
        f"{h}x{w}": (73 if index < 9 else 71 if index < 12 else 70)
        for index, (h, w) in enumerate(S.ALL_GRID_DIMS)
    }
    assert plan50["topology"]["dimension_group_counts"] == {
        f"{h}x{w}": (715 if index < 2 else 713 if index < 4 else 712 if index < 14 else 711)
        for index, (h, w) in enumerate(S.ALL_GRID_DIMS)
    }
    assert plan5["topology"]["b1_tail_fraction_of_parent_sessions"] == pytest.approx(184 / 648)
    assert plan5["topology"]["b1_tail_fraction_of_all_actor_sessions"] == pytest.approx(184 / 4600)
    assert plan5["topology"]["parent_path_projected_effective_replies_per_second"] == pytest.approx(1109.7554958559238)
    assert plan5["topology"]["parent_path_projected_slowdown_vs_all_b16"] == pytest.approx(3.9302198466132094)
    assert plan50["topology"]["b1_tail_fraction_of_parent_sessions"] == pytest.approx(216 / 6456)
    assert plan50["topology"]["b1_tail_fraction_of_all_actor_sessions"] == pytest.approx(216 / 45592)
    assert plan50["topology"]["parent_path_projected_effective_replies_per_second"] == pytest.approx(3242.183362951586)
    assert plan50["topology"]["parent_path_projected_slowdown_vs_all_b16"] == pytest.approx(1.3452610745403313)


def test_gate_is_separate_all16_all12_assignment(gate_plan):
    gate = gate_plan["dimension_gate_manifest"]
    assert gate_plan["assignment_namespace"] == "dimension-bound-rehearsal-gate"
    assert gate_plan["source_production_manifest_sha256"] == S.PINNED_PRODUCTION_MANIFESTS[50_000_000]
    assert gate["source_production_manifest_sha256"] == gate_plan["source_production_manifest_sha256"]
    assert all(group["bulk_source_group_index"] is None for group in gate["groups"])
    assert _phase_counts(gate_plan, "mixed") == (160, 288, 16, 32, 48)
    assert _phase_counts(gate_plan, "natural-calibration") == (192, 288, 16, 32, 48)
    assert gate_plan["topology"]["selected_groups"] == 352
    assert gate_plan["topology"]["game_lanes"] == 704
    assert gate_plan["topology"]["actor_sessions"] == 1408
    assert gate_plan["topology"]["parent_sessions"] == 576
    assert gate_plan["topology"]["waves"] == 96
    for dims in S.ALL_GRID_DIMS:
        groups = [group for group in gate["groups"] if tuple(group["grid_dims"]) == dims]
        assert len(groups) == 22
        assert len({(group["phase"], group["matchup_id"]) for group in groups}) == 12
        assert sum(group["phase"] == "mixed" for group in groups) == 10
        assert sum(group["phase"] == "natural-calibration" for group in groups) == 12
    interval = gate_plan["approved_interval_v4_binding"]
    assert interval["schema_sha256"] == S.INTERVAL_V4_SCHEMA_SHA256
    assert interval["training_config_sha256"] == S.INTERVAL_V4_TRAINING_CONFIG_SHA256
    assert interval["provider_oracle_verifier_manifests"] is None
    assert interval["provider_oracle_verifier_status"] == "required-not-yet-bound"
    assert gate_plan["production_ready"] is False
    assert gate_plan["go_for_bulk_generation"] is False


def test_true_frozen_50m_coverage_gaps_are_recorded(plan50):
    zero = {
        (cell["phase"], cell["matchup_id"], tuple(cell["grid_dims"]))
        for cell in plan50["production_dimension_coverage"]["zero_cells"]
    }
    assert zero == {
        ("natural-calibration", "a9-vs-run42", (18, 18)),
        ("natural-calibration", "a9-vs-run42", (19, 21)),
        *(("natural-calibration", "lg45-parent-vs-run3", (20, width)) for width in range(18, 22)),
        *(("natural-calibration", "lg45-parent-vs-a9", (21, width)) for width in range(18, 22)),
    }


@pytest.mark.parametrize("fixture_name", ["plan5", "plan50", "gate_plan"])
def test_waves_are_lossless_homogeneous_and_phase_ordered(request, fixture_name):
    plan = request.getfixturevalue(fixture_name)
    assignment = (
        plan["dimension_gate_manifest"]
        if plan["representative"]
        else S.O.build_production_rollout_manifest(plan["target_actor_turns"])
    )
    flattened = []
    phases = []
    for wave in plan["waves"]:
        phases.append(wave["phase"])
        flattened.extend(wave["assignment_group_indices"])
        assert wave["homogeneous_native_shape"] is True
        assert max(wave["game_lanes"], wave["external_sessions"]) <= 16
        for index in wave["assignment_group_indices"]:
            dims = (
                S._group_grid_dims_validated(assignment, index)
                if wave["assignment_namespace"] == "frozen-production-manifest"
                else tuple(assignment["groups"][index]["grid_dims"])
            )
            assert dims == tuple(wave["grid_dims"])
    assert len(flattened) == len(set(flattened))
    assert set(flattened) == set(range(plan["assignment_group_count"]))
    assert phases == sorted(phases, key=S.PHASES.index)


def test_ordered_cursor_resume_and_tamper_fail_closed(plan5):
    cursor = S.AllShapeCursor(plan5, repository=REPOSITORY)
    for wave in plan5["waves"][:3]:
        cursor.commit(wave["wave_sha256"])
    snapshot = cursor.snapshot()
    resumed = S.AllShapeCursor(plan5, repository=REPOSITORY, snapshot=snapshot)
    assert resumed.snapshot() == snapshot
    assert resumed.current()["wave_sha256"] == plan5["waves"][3]["wave_sha256"]
    with pytest.raises(S.AllShapeRuntimeError, match="skipped"):
        resumed.commit(plan5["waves"][4]["wave_sha256"])
    bad = copy.deepcopy(snapshot)
    bad["cursor_digest"] = "0" * 64
    with pytest.raises(S.AllShapeRuntimeError, match="snapshot"):
        S.AllShapeCursor(plan5, repository=REPOSITORY, snapshot=bad)


def _fake_forward(inputs):
    del inputs
    return N.LG45Outputs(
        move_logits=jnp.zeros((8, 21, 21), jnp.float32),
        build_logits=jnp.zeros((21, 21), jnp.float32),
        type_logits=jnp.asarray((-20.0, -20.0, 20.0), jnp.float32),
        value_logits=jnp.zeros((128,), jnp.float32),
        value=jnp.float32(0.0),
    )


def _frame(dims, turn=0):
    return W.WireFrame(
        type_grid=jnp.ones(dims, dtype=jnp.int32),
        owner_grid=jnp.zeros(dims, dtype=jnp.int32),
        army_grid=jnp.zeros(dims, dtype=jnp.int32),
        turn=jnp.asarray(turn, dtype=jnp.int32),
        my_land=jnp.asarray(0, dtype=jnp.int32),
        my_army=jnp.asarray(0, dtype=jnp.int32),
        opp_land=jnp.asarray(0, dtype=jnp.int32),
        opp_army=jnp.asarray(0, dtype=jnp.int32),
    )


def _slot(index):
    member = index % 2
    seat = (index // 2) % 2
    return S.ParentSlotIdentity(
        assignment_namespace="dimension-bound-rehearsal-gate",
        assignment_group_index=index,
        sticky_identity_sha256=S.identity_sha256(["slot", index]),
        matched_member=member,
        seat=seat,
        policy_slot=seat ^ member,
    )


class _Activity:
    def __init__(self):
        self.lock = threading.Lock()
        self.active = 0
        self.maximum = 0

    def enter(self):
        with self.lock:
            self.active += 1
            self.maximum = max(self.maximum, self.active)

    def leave(self):
        with self.lock:
            self.active -= 1


class _FakeCompiled:
    def __init__(self, dims, batch_size, device, activity=None):
        self.grid_dims = dims
        self.batch_size = batch_size
        self.device = device
        self.activity = activity
        self.calls = 0
        # Production compiled entries expose stable per-instance callables.
        self.initialize = self.initialize
        self.update = self.update

    def _result(self, frame, seats, memory=None, history=None):
        if self.activity is not None:
            self.activity.enter()
            time.sleep(0.01)
        try:
            self.calls += 1
            turn = frame.turn.astype(jnp.int32).reshape(self.batch_size, 1)
            seat = seats.astype(jnp.int32).reshape(self.batch_size, 1)
            memory = {"value": turn if memory is None else memory["value"] + turn + 1}
            history = {"value": seat if history is None else history["value"] + seat + 1}
            actions = jnp.tile(jnp.asarray(PASS, dtype=jnp.int32), (self.batch_size, 1))
            health = jnp.ones((self.batch_size,), dtype=jnp.bool_)
            return memory, history, actions, health, health
        finally:
            if self.activity is not None:
                self.activity.leave()

    def initialize(self, frame, seats):
        return self._result(frame, seats)

    def update(self, memory, history, frame, seats):
        return self._result(frame, seats, memory, history)


def _fake_registry(activity=None, *, authenticated=False):
    device = jax.devices("cpu")[0]
    return S.SerializedShapeDispatcherRegistry(
        {
            (dims, batch): _FakeCompiled(dims, batch, device, activity)
            for dims in S.ALL_GRID_DIMS
            for batch in (1, 16)
        },
        _authentication_token=(
            S._AUTHENTICATED_PARENT_REGISTRY if authenticated else None
        ),
        parent_authentication=(
            {"test_authenticated_parent": True} if authenticated else None
        ),
    )


def _lane(index=0, member=0):
    return S.EpisodeLaneIdentity(
        assignment_namespace="dimension-bound-rehearsal-gate",
        assignment_group_index=index,
        sticky_identity_sha256=S.identity_sha256(["lane", index]),
        matched_member=member,
        policies_by_seat=("run3", "a9"),
    )


def _initial_state(dims=(18, 18), seed=7301):
    device = jax.devices("cpu")[0]
    with jax.default_device(device):
        state = S.generate_fixed_board(seed, dims)
        jax.block_until_ready(state.armies)
    return state


class _NoParentWave:
    def __init__(self, dims=(18, 18)):
        self.grid_dims = dims
        self.slots = ()
        self.wave = {"wave_sha256": S.identity_sha256(["bare-wave", dims])}
        self.rounds = 0

    @property
    def active_slots(self):
        return ()

    def act(self, frames):
        assert frames == {}
        self.rounds += 1
        return {}

    def retire_lane(self, lane_key, final_frames_by_seat, *, terminal_state_sha256):
        assert final_frames_by_seat == {}

    def state(self):
        payload = {"rounds": self.rounds, "wave_sha256": self.wave["wave_sha256"]}
        return {**payload, "parent_wave_state_sha256": S.identity_sha256(payload)}


class _OneParentWave:
    def __init__(self, lane, dims=(18, 18)):
        self.grid_dims = dims
        self.wave = {"wave_sha256": S.identity_sha256(["one-parent-wave", dims])}
        self.slots = (
            S.ParentSlotIdentity(
                assignment_namespace=lane.assignment_namespace,
                assignment_group_index=lane.assignment_group_index,
                sticky_identity_sha256=lane.sticky_identity_sha256,
                matched_member=lane.matched_member,
                seat=0,
                policy_slot=lane.matched_member,
            ),
        )
        self.rounds = 0
        self.retired = False

    @property
    def active_slots(self):
        return () if self.retired else self.slots

    def act(self, frames):
        assert set(frames) == set(self.active_slots)
        self.rounds += 1
        return {slot: PASS for slot in self.active_slots}

    def retire_lane(self, lane_key, final_frames_by_seat, *, terminal_state_sha256):
        assert lane_key == self.slots[0].lane_key
        assert set(final_frames_by_seat) == {0}
        assert len(terminal_state_sha256) == 64
        self.retired = True

    def state(self):
        payload = {
            "active_slot_identity_sha256": [
                slot.identity_sha256 for slot in self.active_slots
            ],
            "rounds": self.rounds,
            "wave_sha256": self.wave["wave_sha256"],
        }
        return {**payload, "parent_wave_state_sha256": S.identity_sha256(payload)}


def _bare_coordinator(
    *, lanes, states, max_turns, parent=None, capture_transitions=False
):
    coordinator = object.__new__(S.CompleteEpisodeWave)
    coordinator.context = SimpleNamespace(context_sha256=S.identity_sha256("context"))
    coordinator.execution_role = "primary"
    coordinator.execution_instance_nonce = S.identity_sha256("bare-instance")
    coordinator.parent = _NoParentWave() if parent is None else parent
    coordinator.lanes = tuple(lanes)
    coordinator.board_binding = SimpleNamespace(binding_sha256=S.identity_sha256("boards"))
    coordinator._states = S.MappingProxyType(dict(zip(lanes, states, strict=True)))
    coordinator.max_turns = max_turns
    coordinator._turns = {lane: 0 for lane in lanes}
    coordinator._done = {}
    coordinator.rounds = 0
    coordinator.logical_actor_turns = 0
    coordinator.ledger_records = 0
    coordinator._parent_acted = False
    coordinator._prepared = None
    coordinator._parent_actions = {}
    coordinator._authorized_turns = None
    coordinator._commit_authority = object()
    coordinator._receipt_lock = threading.Lock()
    coordinator._external_bindings = None
    coordinator._pending_receipts = {}
    coordinator._external_session_authority = object()
    coordinator._poisoned = False
    coordinator._poison_reason = None
    coordinator._capture_transitions = capture_transitions
    coordinator._transition_trace = []
    coordinator._ledger_digest = S.hashlib.sha256(
        b"lg45-allshape-active-before-ledger\0"
        + bytes.fromhex(coordinator.parent.wave["wave_sha256"])
    ).hexdigest()
    return coordinator


def test_opt_in_transition_trace_is_padded_and_only_exposed_after_clean_completion():
    device = jax.devices("cpu")[0]
    lane = _lane(710)
    coordinator = _bare_coordinator(
        lanes=(lane,),
        states=(_initial_state(dims=(18, 19), seed=9710),),
        max_turns=1,
        parent=_NoParentWave((18, 19)),
        capture_transitions=True,
    )
    with pytest.raises(S.AllShapeRuntimeError, match="clean completion"):
        _ = coordinator.transition_trace
    prepared = coordinator.prepare_engine_round(cpu_device=device)
    assert coordinator.act_parent(prepared) == {}
    turn = S.EngineJointAction(
        lane=lane,
        actions=(PASS, PASS),
        prepared_sha256=prepared.prepared_sha256,
        action_authority_sha256=S.identity_sha256(["trace-authority", lane.identity_sha256]),
        _authority=coordinator._commit_authority,
    )
    coordinator._authorized_turns = S.MappingProxyType({lane: turn})
    final = coordinator.commit_engine_round(
        prepared, {lane: turn}, cpu_device=device
    )
    assert final["all_lanes_complete"] is True
    trace = coordinator.transition_trace
    assert len(trace) == coordinator.ledger_records == 1
    record = S.validate_engine_transition_trace(trace[0])
    assert record.lane == lane
    assert record.turn == 1
    assert record.grid_dims == (18, 19)
    assert record.engine_state_grid_shape == (21, 21)
    assert record.pre_state.armies.shape == (21, 21)
    assert record.next_state.ownership.shape == (2, 21, 21)
    assert tuple(frame.type_grid.shape for frame in record.public_frames) == (
        (18, 19),
        (18, 19),
    )
    assert record.actions == (PASS, PASS)
    counts = np.asarray(S.R._build_counts(_initial_state(dims=(18, 19), seed=9710)))
    assert record.build_eligible == tuple(bool(value) for value in counts[:, 0])
    assert record.legal_build_counts == tuple(int(value) for value in counts[:, 1])
    assert record.outcome["is_done"] is False
    assert final["admission_records_emitted"] == 0

    disabled = _bare_coordinator(
        lanes=(_lane(711),),
        states=(_initial_state(seed=9711),),
        max_turns=1,
    )
    with pytest.raises(S.AllShapeRuntimeError, match="disabled"):
        _ = disabled.transition_trace


def _fake_execution_result(
    wave_sha256, *, replay_tag="same", role="primary", nonce_tag=None
):
    state_payload = {
        "active_lane_identity_sha256": [],
        "admission_records_emitted": 0,
        "all_lanes_complete": True,
        "context_sha256": S.identity_sha256("context"),
        "lanes": [],
        "ledger_digest": S.identity_sha256(["ledger", replay_tag]),
        "ledger_records": 0,
        "logical_actor_turns": 0,
        "max_turns": S.REAL_REHEARSAL_MAX_TURNS,
        "poison_reason": None,
        "poisoned": False,
        "wave_board_binding_sha256": S.identity_sha256("boards"),
        "parent": {},
        "rounds": 0,
        "wave_sha256": wave_sha256,
    }
    state = {
        **state_payload,
        "replay_state_sha256": S.identity_sha256(state_payload),
    }
    payload = {
        "actor_calls": 0,
        "all_lanes_complete": True,
        "closed_external_sessions": 0,
        "closure_reports": [],
        "execution_instance_nonce": S.identity_sha256(
            ["execution", role, replay_tag, nonce_tag]
        ),
        "execution_role": role,
        "frame_calls": 0,
        "fresh_initial_state_sha256": S.identity_sha256(
            ["fresh", wave_sha256]
        ),
        "opened_external_sessions": 0,
        "state": state,
    }
    return {**payload, "wave_execution_sha256": S.identity_sha256(payload)}


def _fake_run_contract(plan, *, context_tag="context"):
    context_sha256 = S.identity_sha256(context_tag)
    identity_contract = {
        "context_sha256": context_sha256,
        "max_turns": S.REAL_REHEARSAL_MAX_TURNS,
        "plan_sha256": plan["plan_sha256"],
    }
    assignment = S._assignment_for_plan(plan, REPOSITORY)
    wave_execution_bindings = []
    for wave in plan["waves"]:
        board_binding_sha256 = S.identity_sha256(
            ["coherent-board-binding", wave["wave_sha256"]]
        )
        binding_payload = {
            "fresh_initial_state_sha256": (
                S._expected_fresh_wave_state_sha256(
                    wave,
                    assignment,
                    identity_contract,
                    wave_board_binding_sha256=board_binding_sha256,
                )
            ),
            "ordinal": wave["wave_ordinal"],
            "wave_board_binding_sha256": board_binding_sha256,
            "wave_sha256": wave["wave_sha256"],
        }
        wave_execution_bindings.append(
            {
                **binding_payload,
                "wave_execution_binding_sha256": S.identity_sha256(
                    binding_payload
                ),
            }
        )
    payload = {
        "assignment_manifest_sha256": plan["assignment_manifest_sha256"],
        "context_sha256": context_sha256,
        "external_policy_authentication_sha256": S.identity_sha256("native"),
        "format": S.RUN_CONTRACT_FORMAT,
        "go_for_bulk_generation": False,
        "host_execution": {
            "calibration_last_submission_fence": True,
            "cpu_workers": S.CPU_WORKERS,
            "max_inflight_waves": S.MAX_INFLIGHT_WAVES,
            "max_stage_tasks_per_wave": S.MAX_STAGE_TASKS_PER_WAVE,
            "one_shared_executor": True,
            "ordered_fsynced_journal": True,
            "primary_then_fresh_replay_per_wave": True,
        },
        "max_turns": S.REAL_REHEARSAL_MAX_TURNS,
        "parent_execution": {
            "b1_b16_native_shape_only": True,
            "compiled_executables": 32,
            "dynamic_evidence_report_sha256": S.DYNAMIC_REPORT_SHA256,
            "one_global_serialized_dispatcher": True,
        },
        "plan_sha256": plan["plan_sha256"],
        "production_ready": False,
        "script_kernel": {
            "compiled_kernel_count": 2,
            "dynamic_grid_dims": True,
            "fixed_padded_grid_dims": [21, 21],
            "prewarm_actions": [list(PASS), list(PASS)],
            "prewarm_calls": 2,
            "signature_rejections": 0,
            "single_threaded_before_executor": True,
            "source_file_sha256": S.R.EXPECTED_SOURCE_FILES[
                "training/lg45/corpus_rollout.py"
            ],
        },
        "source_production_manifest_sha256": plan[
            "source_production_manifest_sha256"
        ],
        "version": S.RUN_CONTRACT_VERSION,
        "wave_execution_bindings": wave_execution_bindings,
    }
    return {**payload, "run_contract_sha256": S.identity_sha256(payload)}


def _coherent_execution_result(
    wave,
    assignment,
    run_contract,
    *,
    role,
    nonce_tag,
    state_tag="same",
):
    dims = tuple(wave["grid_dims"])
    lanes = S.lane_identities_for_wave(assignment, wave)
    parent_slots = S.parent_slots_for_wave(assignment, wave)
    turns = run_contract["max_turns"]
    done_by_lane = {
        lane.key: {
            "reason": "horizon",
            "state_sha256": S.identity_sha256(
                ["coherent-terminal", wave["wave_sha256"], lane.identity_sha256]
            ),
            "turn": turns,
            "winner": -1,
        }
        for lane in lanes
    }
    lane_records = [
        {
            "active": False,
            "done": done_by_lane[lane.key],
            "lane": lane.payload(),
            "lane_identity_sha256": lane.identity_sha256,
            "turns": turns,
        }
        for lane in lanes
    ]

    batch_states = []
    offset = 0
    for batch_ordinal, batch_size in enumerate(wave["parent_batch_plan"], 1):
        slots = parent_slots[offset : offset + batch_size]
        batch_payload = {
            "batch_size": batch_size,
            "grid_dims": list(dims),
            "initialized": True,
            "physical_turns": turns,
            "slots": [
                {
                    "active": False,
                    "last_logical_action": list(PASS),
                    "logical_turns": turns,
                    "public_carry_sha256": S.identity_sha256(
                        [
                            "coherent-public-carry",
                            wave["wave_sha256"],
                            slot.identity_sha256,
                            state_tag,
                        ]
                    ),
                    "slot": slot.payload(),
                    "slot_identity_sha256": slot.identity_sha256,
                    "terminal_state_sha256": done_by_lane[slot.lane_key][
                        "state_sha256"
                    ],
                }
                for slot in slots
            ],
            "wave_id": f"{wave['wave_id']}:parent-{batch_ordinal:02d}",
        }
        batch_states.append(
            {
                **batch_payload,
                "batch_state_sha256": S.identity_sha256(batch_payload),
            }
        )
        offset += batch_size
    assert offset == len(parent_slots)

    parent_payload = {
        "active_slot_identity_sha256": [],
        "batch_states": batch_states,
        "grid_dims": list(dims),
        "mask_action_digest": S.identity_sha256(
            ["coherent-mask-action", wave["wave_sha256"], state_tag]
        ),
        "plan_sha256": run_contract["plan_sha256"],
        "rounds": turns,
        "slot_identity_sha256": [
            slot.identity_sha256 for slot in parent_slots
        ],
        "wave_sha256": wave["wave_sha256"],
    }
    parent = {
        **parent_payload,
        "parent_wave_state_sha256": S.identity_sha256(parent_payload),
    }
    contract_binding = run_contract["wave_execution_bindings"][
        wave["wave_ordinal"] - 1
    ]
    assert contract_binding["ordinal"] == wave["wave_ordinal"]
    assert contract_binding["wave_sha256"] == wave["wave_sha256"]
    wave_board_binding_sha256 = contract_binding[
        "wave_board_binding_sha256"
    ]
    ledger_records = len(lanes) * turns
    state_payload = {
        "active_lane_identity_sha256": [],
        "admission_records_emitted": 0,
        "all_lanes_complete": True,
        "context_sha256": run_contract["context_sha256"],
        "lanes": lane_records,
        "ledger_digest": S.identity_sha256(
            ["coherent-ledger", wave["wave_sha256"], state_tag]
        ),
        "ledger_records": ledger_records,
        "logical_actor_turns": 2 * ledger_records,
        "max_turns": turns,
        "parent": parent,
        "poison_reason": None,
        "poisoned": False,
        "rounds": turns,
        "wave_board_binding_sha256": wave_board_binding_sha256,
        "wave_sha256": wave["wave_sha256"],
    }
    state = {
        **state_payload,
        "replay_state_sha256": S.identity_sha256(state_payload),
    }

    closed = []
    for lane in lanes:
        for seat, policy_id in enumerate(lane.policies_by_seat):
            if policy_id == "lg45-parent":
                continue
            seed = S.O._session_seed(
                lane.sticky_identity_sha256, lane.matched_member, seat
            )
            binding = S._external_session_binding_payload(
                run_contract["context_sha256"],
                wave["wave_sha256"],
                lane,
                seat,
                policy_id,
                seed,
            )
            closed.append(
                {
                    "lane_identity_sha256": lane.identity_sha256,
                    "policy_id": policy_id,
                    "seat": seat,
                    "session_binding_sha256": S.identity_sha256(binding),
                }
            )
    closure_reports = []
    if closed:
        closure_payload = {
            "closed": closed,
            "report": {"all_native_processes_closed_cleanly": True},
        }
        closure_reports.append(
            {
                **closure_payload,
                "closure_sha256": S.identity_sha256(closure_payload),
            }
        )
    payload = {
        "actor_calls": 2 * ledger_records,
        "all_lanes_complete": True,
        "closed_external_sessions": len(closed),
        "closure_reports": closure_reports,
        "execution_instance_nonce": S.identity_sha256(
            ["coherent-execution", role, nonce_tag]
        ),
        "execution_role": role,
        "frame_calls": 2 * ledger_records,
        "fresh_initial_state_sha256": contract_binding[
            "fresh_initial_state_sha256"
        ],
        "opened_external_sessions": len(closed),
        "state": state,
    }
    return {**payload, "wave_execution_sha256": S.identity_sha256(payload)}


def _coherent_pair(
    plan,
    run_contract,
    ordinal,
    authority,
    *,
    replay_state_tag="same",
):
    wave = plan["waves"][ordinal - 1]
    assignment = S._assignment_for_plan(plan, REPOSITORY)
    return S.FreshWaveExecutionPair(
        wave_ordinal=ordinal,
        wave_sha256=wave["wave_sha256"],
        primary=_coherent_execution_result(
            wave,
            assignment,
            run_contract,
            role="primary",
            nonce_tag=f"primary-{ordinal}",
        ),
        replay=_coherent_execution_result(
            wave,
            assignment,
            run_contract,
            role="replay",
            nonce_tag=f"replay-{ordinal}",
            state_tag=replay_state_tag,
        ),
        _authority=authority,
    )


def _fake_sealed_external_registry(root):
    root.mkdir()
    prepared = {}
    manifests = {}
    runtime_attestation = {}
    for policy_id in ("run3", "a9", "run42"):
        runtime = root / policy_id
        runtime.mkdir()
        run_sh = runtime / "run.sh"
        run_sh.write_bytes(b"#!/bin/sh\nexit 0\n")
        run_sh.chmod(0o700)
        binary = runtime / (
            "run4-agent" if policy_id == "run42" else "agent"
        )
        binary.write_bytes(f"test-{policy_id}-binary".encode())
        binary.chmod(0o700)
        manifest = {
            "artifact_sha256": S.A.POLICIES[policy_id].artifact_sha256,
            "build": {"binary_sha256": S.CF.file_sha256(binary)},
            "production_ready": False,
            "public_input_only": True,
            "rehearsal_only": True,
            "run_sh_sha256": S.CF.file_sha256(run_sh),
        }
        value = S.A.PreparedNativePolicy(
            policy_id=policy_id,
            run_sh=run_sh,
            environment={},
            unset_environment=(),
            manifest=manifest,
        )
        prepared[policy_id] = value
        manifests[policy_id] = manifest
        runtime_attestation[policy_id] = (
            value,
            run_sh,
            (),
            (),
            binary,
            manifest["run_sh_sha256"],
            manifest["build"]["binary_sha256"],
        )
    exact = S.O.ExactPolicyRegistry(prepared_native=prepared)
    sealed_native = S.MappingProxyType(dict(exact._native))
    exact._native = sealed_native
    script_attestation = S._script_attestation_payload(REPOSITORY)
    authentication_payload = {
        "native_build_root_owned_by_runner": True,
        "policies": manifests,
        "policy_order": ["run3", "a9", "run42"],
        "production_ready": False,
        "script_runtime": script_attestation,
    }
    return S._AuthenticatedExternalPolicyRegistry(
        registry=exact,
        manifests=S._freeze_json(manifests),
        authentication_sha256=S.identity_sha256(authentication_payload),
        _authority=S._AUTHENTICATED_EXTERNAL_POLICY_REGISTRY,
        _lock=threading.RLock(),
        _prepared_native=S.MappingProxyType(dict(prepared)),
        _registry_native=sealed_native,
        _runtime_attestation=S.MappingProxyType(runtime_attestation),
        _script_attestation_sha256=S.identity_sha256(script_attestation),
        _source_root=REPOSITORY,
    )


def _slot_states(batch):
    return {
        item["slot_identity_sha256"]: item
        for item in batch.state()["slots"]
    }


def test_registry_is_exact_all32_and_rejects_prelaunch_abi():
    device = jax.devices("cpu")[0]
    compiled = {
        (dims, batch): _FakeCompiled(dims, batch, device)
        for dims in S.ALL_GRID_DIMS
        for batch in (1, 16)
    }
    bad = dict(compiled)
    bad.pop(((21, 21), 16))
    with pytest.raises(S.AllShapeRuntimeError, match="all16"):
        S.SerializedShapeDispatcherRegistry(bad)
    registry = S.SerializedShapeDispatcherRegistry(compiled)
    batch = registry.dispatcher((18, 18), 1).new_batch([_slot(0)], wave_id="abi")
    calls = compiled[((18, 18), 1)].calls
    with pytest.raises(S.AllShapeRuntimeError, match="native"):
        batch.act({_slot(0): _frame((18, 19))})
    assert compiled[((18, 18), 1)].calls == calls
    malformed = _frame((18, 18))._replace(
        type_grid=jnp.ones((18, 18), dtype=jnp.int16)
    )
    with pytest.raises(S.AllShapeRuntimeError, match="native"):
        batch.act({_slot(0): malformed})
    assert compiled[((18, 18), 1)].calls == calls
    with pytest.raises(S.AllShapeRuntimeError, match="active mask"):
        S._freeze_inactive_tree(
            {"x": jnp.zeros((1, 1), dtype=jnp.int32)},
            {"x": jnp.zeros((1, 1), dtype=jnp.int32)},
            jnp.ones((1,), dtype=jnp.int32),
            1,
        )


def test_parent_registry_rejects_mapping_and_compiled_substitutions_pre_call():
    dims = (18, 18)
    key = (dims, 1)
    slot = _slot(0)

    registry = _fake_registry(authenticated=True)
    dispatcher = registry.dispatcher(*key)
    original = dispatcher.compiled
    assert registry.rehearsal_authenticated is True
    with pytest.raises(TypeError):
        registry.dispatchers[key] = dispatcher
    dispatcher.compiled = _FakeCompiled(dims, 1, original.device)
    with pytest.raises(S.AllShapeRuntimeError, match="attestation"):
        registry.dispatcher(*key)
    assert original.calls == 0
    assert dispatcher.compiled.calls == 0
    assert registry.rehearsal_authenticated is False

    initialize_registry = _fake_registry(authenticated=True)
    initialize_dispatcher = initialize_registry.dispatcher(*key)
    initialize_batch = initialize_dispatcher.new_batch(
        [slot], wave_id="initialize-substitution"
    )
    initialize_calls = []

    def substituted_initialize(*args, **kwargs):
        initialize_calls.append((args, kwargs))
        raise AssertionError("substituted compiled initialize was called")

    initialize_dispatcher.compiled.initialize = substituted_initialize
    with pytest.raises(S.AllShapeRuntimeError, match="attestation"):
        initialize_batch.act({slot: _frame(dims)})
    assert initialize_calls == []
    assert initialize_dispatcher.compiled.calls == 0
    assert initialize_registry.rehearsal_authenticated is False

    batch_registry = _fake_registry(authenticated=True)
    batch_dispatcher = batch_registry.dispatcher(*key)
    batch = batch_dispatcher.new_batch([slot], wave_id="batch-substitution")
    substituted = _FakeCompiled(dims, 1, batch_dispatcher.compiled.device)
    batch.compiled = substituted
    with pytest.raises(S.AllShapeRuntimeError, match="identity"):
        batch.act({slot: _frame(dims)})
    assert batch_dispatcher.compiled.calls == 0
    assert substituted.calls == 0


def test_external_native_mapping_is_read_only(tmp_path):
    sealed = _fake_sealed_external_registry(tmp_path / "sealed")
    prepared = sealed.registry._native["run3"]
    with pytest.raises(TypeError):
        sealed.registry._native["run3"] = prepared
    assert S._require_authenticated_external_runtime(sealed, "run3") is prepared


@pytest.mark.parametrize(
    "substitution", ("registry-mapping", "prepared", "runtime-file")
)
def test_external_runtime_substitutions_rejected_before_open(
    tmp_path, monkeypatch, substitution, real_cpu_script_runtime
):
    sealed = _fake_sealed_external_registry(tmp_path / substitution)
    prepared = sealed._prepared_native["run3"]
    if substitution == "registry-mapping":
        sealed.registry._native = dict(sealed.registry._native)
    elif substitution == "prepared":
        replacement = S.A.PreparedNativePolicy(
            policy_id=prepared.policy_id,
            run_sh=prepared.run_sh,
            environment=dict(prepared.environment),
            unset_environment=prepared.unset_environment,
            manifest=dict(prepared.manifest),
        )
        replaced = dict(sealed._prepared_native)
        replaced["run3"] = replacement
        object.__setattr__(
            sealed, "_prepared_native", S.MappingProxyType(replaced)
        )
    elif substitution == "runtime-file":
        prepared.run_sh.write_bytes(b"#!/bin/sh\nexit 99\n")
    else:
        raise AssertionError(substitution)

    opened = []
    possible_target = sealed._prepared_native["run3"]

    def open_session(*, seat, grid_dims, config=None):
        opened.append((possible_target, seat, grid_dims, config))
        raise AssertionError("substituted external runtime was opened")

    object.__setattr__(possible_target, "open_session", open_session)
    try:
        lane = _lane()
        coordinator = _bare_coordinator(
            lanes=(lane,),
            states=(_initial_state(),),
            max_turns=1,
        )
        bound = coordinator._mint_external_session_binding(
            lane,
            0,
            "run3",
            _authority=S._EXTERNAL_ACTION_AUTHORITY,
        )
        with pytest.raises(S.AllShapeRuntimeError, match="registry|runtime"):
            S._open_authenticated_external_session(
                coordinator,
                sealed,
                bound,
                grid_dims=(18, 18),
                script_runtime=real_cpu_script_runtime.runtime,
            )
    finally:
        object.__delattr__(possible_target, "open_session")
    assert opened == []


def test_b16_equals_sixteen_b1_and_staggered_terminal_slots_freeze():
    registry = _fake_registry()
    dims = (18, 18)
    slots = tuple(_slot(index) for index in range(16))
    b16 = registry.dispatcher(dims, 16).new_batch(slots, wave_id="b16")
    b1 = [
        registry.dispatcher(dims, 1).new_batch([slot], wave_id=f"b1-{index}")
        for index, slot in enumerate(slots)
    ]
    for logical_turn in (0, 1):
        frames = {slot: _frame(dims, logical_turn) for slot in slots}
        actions16 = b16.act(frames)
        actions1 = {}
        for slot, batch in zip(slots, b1, strict=True):
            actions1.update(batch.act({slot: frames[slot]}))
        assert actions16 == actions1
        states16 = _slot_states(b16)
        carries16 = b16.dispatcher.slot_carry_digests(b16)
        for slot, batch in zip(slots, b1, strict=True):
            one = next(iter(_slot_states(batch).values()))
            # Active slots defer their exact carry digest to retirement.
            assert one["public_carry_sha256"] is None
            assert states16[slot.identity_sha256]["public_carry_sha256"] is None
            carry1 = batch.dispatcher.slot_carry_digests(batch)
            assert carry1[slot.identity_sha256] == carries16[slot.identity_sha256]
    retired = slots[:3]
    terminal_sha = {slot: S.identity_sha256(["terminal", slot.key]) for slot in retired}
    b16.retire({slot: (_frame(dims, 99), terminal_sha[slot]) for slot in retired})
    for slot, batch in zip(slots, b1, strict=True):
        if slot in retired:
            batch.retire({slot: (_frame(dims, 99), terminal_sha[slot])})
    before16 = _slot_states(b16)
    before1 = {slot: next(iter(_slot_states(batch).values())) for slot, batch in zip(slots, b1, strict=True)}
    active = slots[3:]
    actions16 = b16.act({slot: _frame(dims, 2) for slot in active})
    actions1 = {}
    for slot, batch in zip(slots, b1, strict=True):
        actions1.update(batch.act({} if slot in retired else {slot: _frame(dims, 2)}))
    assert set(actions16) == set(actions1) == set(active)
    after16 = _slot_states(b16)
    live16 = b16.dispatcher.slot_carry_digests(b16)
    for slot, batch in zip(slots, b1, strict=True):
        after1 = next(iter(_slot_states(batch).values()))
        assert after1["public_carry_sha256"] == after16[slot.identity_sha256]["public_carry_sha256"]
        live1 = batch.dispatcher.slot_carry_digests(batch)
        assert live1[slot.identity_sha256] == live16[slot.identity_sha256]
        if slot in retired:
            assert after16[slot.identity_sha256] == before16[slot.identity_sha256]
            assert after1 == before1[slot]
            assert after16[slot.identity_sha256]["active"] is False
            assert after16[slot.identity_sha256]["terminal_state_sha256"] == terminal_sha[slot]
            # The digest sealed at retirement must equal a live recompute
            # after a later physical act: the frozen carry stayed bit-exact.
            assert after16[slot.identity_sha256]["public_carry_sha256"] == live16[slot.identity_sha256]
        else:
            assert after16[slot.identity_sha256]["public_carry_sha256"] is None
    assert registry.telemetry()["maximum_active_calls"] == 1


def test_all_shape_executables_share_one_serial_launch_lock():
    activity = _Activity()
    registry = _fake_registry(activity)
    batches = [
        registry.dispatcher(dims, 1).new_batch([_slot(index)], wave_id=f"shape-{index}")
        for index, dims in enumerate(((18, 18), (21, 21)))
    ]
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [
            executor.submit(batch.act, {batch.slots[0]: _frame(batch.grid_dims)})
            for batch in batches
        ]
        [future.result() for future in futures]
    assert activity.maximum == 1
    assert registry.telemetry()["maximum_active_calls"] == 1


@pytest.fixture(scope="module")
def real_cpu_registry():
    return S.SerializedShapeDispatcherRegistry.compile(
        None, device=jax.devices("cpu")[0], forward_one=_fake_forward
    )


@pytest.mark.parametrize("dims", [(18, 18), (21, 21)])
def test_real_cpu_dynamic_compiled_b1_b16_action_and_carry(dims, real_cpu_registry):
    slots = tuple(_slot(index) for index in range(16))
    frames = {slot: _frame(dims) for slot in slots}
    b16 = real_cpu_registry.dispatcher(dims, 16).new_batch(slots, wave_id=f"real-{dims}-b16")
    actions16 = b16.act(frames)
    digests16 = b16.dispatcher.slot_carry_digests(b16)
    actions1 = {}
    digests1 = {}
    for index, slot in enumerate(slots):
        batch = real_cpu_registry.dispatcher(dims, 1).new_batch([slot], wave_id=f"real-{dims}-b1-{index}")
        actions1.update(batch.act({slot: frames[slot]}))
        digests1.update(batch.dispatcher.slot_carry_digests(batch))
        assert all(
            item["public_carry_sha256"] is None
            for item in _slot_states(batch).values()
        )
    assert actions1 == actions16
    assert digests1 == digests16


def test_context_rejects_fake_registry_raw_pool_path_and_nested_mutation(gate_plan, plan5):
    with pytest.raises(S.AllShapeRuntimeError, match="authenticated parent registry"):
        S.AllShapeExecutionContext.for_dimension_gate(
            _fake_registry(),
            gate_plan,
            repository=REPOSITORY,
            boards=object(),
            cpu_device=jax.devices("cpu")[0],
        )
    with pytest.raises(S.AllShapeRuntimeError, match="execution context"):
        S.bind_wave_boards(plan5, wave_ordinal=1)
    frozen = S._freeze_json({"outer": [{"value": 1}]})
    with pytest.raises(TypeError):
        frozen["outer"][0]["value"] = 2


def test_full_production_group_board_record_is_dense_padded_and_assignment_bound():
    device = jax.devices("cpu")[0]
    dims = (18, 18)
    selected = None
    for seed in range(9900, 10_500):
        state, _ = S._pad_game_state_for_trace(
            _initial_state(dims=dims, seed=seed), cpu_device=device
        )
        digest = S.CP._board_digest(state)
        if S.CF.split_for_board(digest) == "train":
            selected = state, digest
            break
    assert selected is not None
    state, digest = selected
    manifest_sha256 = S.identity_sha256(["tiny-production-board-manifest"])
    sticky = S.identity_sha256(["tiny-production-board-group"])
    manifest = {
        "manifest_sha256": manifest_sha256,
        "roots": [{"root_id": "mixed-tiny", "pool_size": 16}],
        "groups": [
            {
                "board_namespace": "mixed-tiny:000000",
                "board_slot": 0,
                "root_id": "mixed-tiny",
                "root_index": 0,
                "sticky_identity_sha256": sticky,
            }
        ],
    }
    record = {
        "assignment_group_index": 0,
        "assignment_manifest_sha256": manifest_sha256,
        "board_candidate_index": 0,
        "board_canonical_sha256": digest,
        "board_namespace": "mixed-tiny:000000",
        "board_slot": 0,
        "board_source": "frozen-production-board-pool",
        "board_state_sha256": S.R.game_state_sha256(state),
        "global_pool_slot": 0,
        "grid_dims": list(dims),
        "root_id": "mixed-tiny",
        "root_index": 0,
        "split": "train",
        "sticky_identity_sha256": sticky,
    }
    auth, states, records = S._authenticate_production_group_boards(
        manifest, {0: state}, {0: record}
    )
    assert auth["board_count"] == 1
    assert auth["global_pool_slots_dense"] is True
    assert auth["production_admission_claimed"] is False
    assert states[0] is state
    assert records[0]["global_pool_slot"] == 0
    forged = dict(record)
    forged["global_pool_slot"] = 1
    with pytest.raises(S.AllShapeRuntimeError, match="assignment"):
        S._authenticate_production_group_boards(
            manifest, {0: state}, {0: forged}
        )


def test_gate_board_auth_replays_first_eligible_seed(monkeypatch, gate_plan):
    group = copy.deepcopy(gate_plan["dimension_gate_manifest"]["groups"][0])
    manifest = {
        "groups": [group],
        "manifest_sha256": S.identity_sha256(["tiny-gate"]),
    }
    monkeypatch.setattr(S, "_validate_dimension_gate_manifest", lambda value: None)
    dims = tuple(group["grid_dims"])
    device = jax.devices("cpu")[0]
    selected = None
    with jax.default_device(device):
        for attempt in range(S.GATE_BOARD_MAXIMUM_ATTEMPTS):
            seed = S._dimension_gate_board_seed(
                group["board_search"]["identity_sha256"], attempt
            )
            state = S.generate_fixed_board(seed, dims)
            jax.block_until_ready(state.armies)
            digest = S.CP._board_digest(state)
            if S.CF.split_for_board(digest) == "train":
                selected = attempt, seed, state, digest
                break
    assert selected is not None
    attempt, seed, state, digest = selected
    sticky = group["sticky_identity_sha256"]
    descriptor = {
        "board_canonical_sha256": digest,
        "board_seed": seed,
        "board_seed_attempt": attempt,
        "board_state_sha256": S.R.game_state_sha256(state),
        "dimension": list(dims),
        "gate_board_namespace": group["board_namespace"],
        "split": "train",
        "sticky_identity_sha256": sticky,
    }
    boards = S.R.MaterializedBoards(
        descriptors={sticky: descriptor}, states={sticky: state}
    )
    auth, states, records = S._authenticate_dimension_gate_boards(
        manifest, boards, cpu_device=device
    )
    assert auth["board_count"] == 1
    assert states[0] is state
    assert records[0]["board_seed_attempt"] == attempt
    forged = copy.deepcopy(descriptor)
    forged["board_seed_attempt"] = attempt + 1
    forged["board_seed"] = S._dimension_gate_board_seed(
        group["board_search"]["identity_sha256"], attempt + 1
    )
    with pytest.raises(S.AllShapeRuntimeError, match="earlier eligible"):
        S._authenticate_dimension_gate_boards(
            manifest,
            S.R.MaterializedBoards(
                descriptors={sticky: forged}, states={sticky: state}
            ),
            cpu_device=device,
        )


def test_authoritative_engine_horizon_draw_decisive_and_transition_mismatches(monkeypatch):
    device = jax.devices("cpu")[0]
    state = _initial_state()
    lane = _lane()
    turn = S.EngineJointAction(lane, (PASS, PASS))
    horizon = S.derive_engine_lane_result(
        turn,
        pre_state=state,
        logical_turn=1,
        max_turns=1,
        parent_slots=(),
        parent_actions={},
        cpu_device=device,
    )
    assert horizon.outcome["is_done"] is False
    assert int(horizon.next_state.time) == 1
    original = S.R._exact_step

    def terminal(winner):
        def step(pre_state, actions):
            next_state, info = original(pre_state, actions)
            return (
                next_state._replace(winner=jnp.asarray(winner, dtype=jnp.int32)),
                info._replace(
                    is_done=jnp.asarray(True, dtype=jnp.bool_),
                    winner=jnp.asarray(winner, dtype=jnp.int32),
                ),
            )
        return step

    for winner in (-1, 0):
        monkeypatch.setattr(S.R, "_exact_step", terminal(winner))
        result = S.derive_engine_lane_result(
            turn,
            pre_state=state,
            logical_turn=1,
            max_turns=2,
            parent_slots=(),
            parent_actions={},
            cpu_device=device,
        )
        assert result.outcome["is_done"] is True
        assert result.outcome["winner"] == winner

    def mismatched(kind):
        def step(pre_state, actions):
            next_state, info = original(pre_state, actions)
            if kind == "dims":
                next_state = next_state._replace(
                    grid_dims=jnp.asarray((18, 19), dtype=jnp.int32)
                )
            elif kind == "time":
                next_state = next_state._replace(
                    time=next_state.time + jnp.asarray(1, dtype=jnp.int32)
                )
            else:
                info = info._replace(winner=jnp.asarray(0, dtype=jnp.int32))
            return next_state, info
        return step

    for kind in ("dims", "time", "winner"):
        monkeypatch.setattr(S.R, "_exact_step", mismatched(kind))
        with pytest.raises(S.AllShapeRuntimeError, match="done/winner"):
            S.derive_engine_lane_result(
                turn,
                pre_state=state,
                logical_turn=1,
                max_turns=2,
                parent_slots=(),
                parent_actions={},
                cpu_device=device,
            )
    with pytest.raises(S.AllShapeRuntimeError, match="state/seat"):
        S._native_public_frame(state, 0, (18, 19), device)


def test_all16_cpu_native_frames_and_authoritative_pass_transition():
    device = jax.devices("cpu")[0]
    assert device.platform == "cpu"
    covered = []
    for index, dims in enumerate(S.ALL_GRID_DIMS):
        state = _initial_state(dims=dims, seed=8400 + index)
        pre_time = int(np.asarray(state.time))
        assert tuple(int(value) for value in np.asarray(state.grid_dims)) == dims
        assert int(np.asarray(state.winner)) == -1
        initial_frames = tuple(
            S._native_public_frame(state, seat, dims, device)
            for seat in (0, 1)
        )
        for frame in initial_frames:
            assert S._validate_native_frame(frame, dims) is frame
            assert tuple(frame.type_grid.shape) == dims
            assert tuple(frame.owner_grid.shape) == dims
            assert tuple(frame.army_grid.shape) == dims
            assert int(np.asarray(frame.turn)) == pre_time

        lane = S.EpisodeLaneIdentity(
            assignment_namespace="dimension-bound-rehearsal-gate",
            assignment_group_index=index,
            sticky_identity_sha256=S.identity_sha256(
                ["all16-pass", index, list(dims)]
            ),
            matched_member=0,
            policies_by_seat=("run3", "a9"),
        )
        result = S.derive_engine_lane_result(
            S.EngineJointAction(lane, (PASS, PASS)),
            pre_state=state,
            logical_turn=pre_time + 1,
            max_turns=S.REAL_REHEARSAL_MAX_TURNS,
            parent_slots=(),
            parent_actions={},
            cpu_device=device,
        )
        next_state = result.next_state
        assert tuple(int(value) for value in np.asarray(next_state.grid_dims)) == dims
        assert int(np.asarray(next_state.time)) == pre_time + 1
        assert int(np.asarray(next_state.winner)) == -1
        assert result.outcome["is_done"] is False
        assert result.outcome["winner"] == -1
        assert result.outcome["pre_state_sha256"] == S.R.game_state_sha256(state)
        assert result.outcome["next_state_sha256"] == S.R.game_state_sha256(
            next_state
        )
        assert result.final_parent_frames == {}

        returned_lane, recomputed = S._native_frames_for_lane_job(
            lane, next_state, dims, device
        )
        assert returned_lane == lane
        for seat, frame in enumerate(recomputed):
            assert S._validate_native_frame(frame, dims) is frame
            assert int(np.asarray(frame.turn)) == pre_time + 1
            direct = S._native_public_frame(next_state, seat, dims, device)
            assert S._native_frame_sha256(frame) == S._native_frame_sha256(
                direct
            )
        covered.append(dims)
    assert tuple(covered) == S.ALL_GRID_DIMS


def test_coordinator_private_state_horizon_and_forged_commit_poison():
    device = jax.devices("cpu")[0]
    lanes = (_lane(0), _lane(1))
    coordinator = _bare_coordinator(
        lanes=lanes,
        states=(_initial_state(seed=8101), _initial_state(seed=8102)),
        max_turns=1,
    )
    with pytest.raises(TypeError):
        coordinator.states[lanes[0]] = _initial_state(seed=8103)
    prepared = coordinator.prepare_engine_round(cpu_device=device)
    assert set(prepared.frames) == set(lanes)
    assert coordinator.act_parent(prepared) == {}
    turns = {
        lane: S.EngineJointAction(
            lane=lane,
            actions=(PASS, PASS),
            prepared_sha256=prepared.prepared_sha256,
            action_authority_sha256=S.identity_sha256(
                ["test-private-authority", lane.identity_sha256]
            ),
            _authority=coordinator._commit_authority,
        )
        for lane in lanes
    }
    coordinator._authorized_turns = S.MappingProxyType(turns)
    forged_turns = dict(turns)
    forged_lane = lanes[0]
    original_turn = forged_turns[forged_lane]
    forged_turns[forged_lane] = S.EngineJointAction(
        lane=forged_lane,
        actions=original_turn.actions,
        prepared_sha256=original_turn.prepared_sha256,
        action_authority_sha256=original_turn.action_authority_sha256,
        _authority=original_turn._authority,
    )
    with pytest.raises(S.AllShapeRuntimeError, match="engine turns"):
        coordinator._commit_engine_round_exact(
            forged_turns,
            cpu_device=device,
            executor=None,
            task_tracker=None,
        )
    final = coordinator.commit_engine_round(
        prepared,
        turns,
        cpu_device=device,
    )
    assert final["all_lanes_complete"] is True
    assert {item["done"]["reason"] for item in final["lanes"]} == {"horizon"}
    forged = _bare_coordinator(
        lanes=(_lane(2),), states=(_initial_state(seed=8104),), max_turns=1
    )
    with pytest.raises(S.AllShapeRuntimeError, match="authority"):
        forged._commit_derived_round({}, final_parent_frames={})
    assert forged.state()["poisoned"] is True


def test_external_authority_rejects_raw_registry_binding_and_receipt():
    device = jax.devices("cpu")[0]
    lane = _lane(20)

    unauthorized = _bare_coordinator(
        lanes=(lane,), states=(_initial_state(seed=8120),), max_turns=1
    )
    with pytest.raises(S.AllShapeRuntimeError, match="unauthorized"):
        unauthorized._mint_external_session_binding(
            lane, 0, "run3", _authority=object()
        )
    assert unauthorized.state()["poisoned"] is True

    forged_binding = _bare_coordinator(
        lanes=(lane,), states=(_initial_state(seed=8121),), max_turns=1
    )
    bindings = {}
    for seat, policy_id in enumerate(lane.policies_by_seat):
        seed = S.O._session_seed(
            lane.sticky_identity_sha256, lane.matched_member, seat
        )
        payload = S._external_session_binding_payload(
            forged_binding.context.context_sha256,
            forged_binding.parent.wave["wave_sha256"],
            lane,
            seat,
            policy_id,
            seed,
        )
        bindings[(lane, seat)] = S.BoundExternalSession(
            lane=lane,
            seat=seat,
            policy_id=policy_id,
            seed=seed,
            session_binding_sha256=S.identity_sha256(payload),
            _authority=object(),
        )
    with pytest.raises(S.AllShapeRuntimeError, match="provenance"):
        forged_binding.bind_external_sessions(bindings)
    assert forged_binding.state()["poisoned"] is True

    forged_receipt = _bare_coordinator(
        lanes=(lane,), states=(_initial_state(seed=8122),), max_turns=1
    )
    exact_bindings = {
        (lane, seat): forged_receipt._mint_external_session_binding(
            lane,
            seat,
            policy_id,
            _authority=S._EXTERNAL_ACTION_AUTHORITY,
        )
        for seat, policy_id in enumerate(lane.policies_by_seat)
    }
    forged_receipt.bind_external_sessions(exact_bindings)
    prepared = forged_receipt.prepare_engine_round(cpu_device=device)
    assert forged_receipt.act_parent(prepared) == {}
    for key, bound in exact_bindings.items():
        receipt_lane, seat = key
        frame_sha256 = S._native_frame_sha256(
            prepared.frames[receipt_lane][seat]
        )
        payload = {
            "action": list(PASS),
            "frame_sha256": frame_sha256,
            "lane_identity_sha256": receipt_lane.identity_sha256,
            "policy_id": bound.policy_id,
            "seat": seat,
            "session_binding_sha256": bound.session_binding_sha256,
        }
        forged_receipt._pending_receipts[key] = S.ExternalActionReceipt(
            action=PASS,
            frame_sha256=frame_sha256,
            lane=receipt_lane,
            policy_id=bound.policy_id,
            receipt_sha256=S.identity_sha256(payload),
            seat=seat,
            session_binding_sha256=bound.session_binding_sha256,
            _authority=object(),
        )
    with pytest.raises(S.AllShapeRuntimeError, match="provenance"):
        forged_receipt.authorize_engine_turns(prepared)
    assert forged_receipt.state()["poisoned"] is True

    raw_registry = _bare_coordinator(
        lanes=(lane,), states=(_initial_state(seed=8123),), max_turns=1
    )
    with pytest.raises(S.AllShapeRuntimeError, match="dependency"):
        S.execute_complete_episode_wave(
            raw_registry,
            external_registry=S.O.ExactPolicyRegistry(),
            script_runtime=object(),
            cpu_device=device,
            executor=object(),
            task_tracker=object(),
        )
    assert raw_registry.state()["poisoned"] is True


def test_engine_task_result_next_state_substitution_poisoned_before_commit(
    monkeypatch,
):
    device = jax.devices("cpu")[0]
    lane = _lane(30)
    initial = _initial_state(seed=8130)
    coordinator = _bare_coordinator(
        lanes=(lane,), states=(initial,), max_turns=1
    )
    original_state_sha256 = S.R.game_state_sha256(initial)
    prepared = coordinator.prepare_engine_round(cpu_device=device)
    assert coordinator.act_parent(prepared) == {}
    turn = S.EngineJointAction(
        lane=lane,
        actions=(PASS, PASS),
        prepared_sha256=prepared.prepared_sha256,
        action_authority_sha256=S.identity_sha256(
            ["test-private-authority", lane.identity_sha256]
        ),
        _authority=coordinator._commit_authority,
    )
    coordinator._authorized_turns = S.MappingProxyType({lane: turn})
    original_job = S._derive_engine_lane_job
    replacement = _initial_state(seed=8131)

    def substitute(*args):
        result = original_job(*args)
        return S.EngineDerivedLaneResult(
            lane=result.lane,
            next_state=replacement,
            outcome=result.outcome,
            final_parent_frames=result.final_parent_frames,
        )

    monkeypatch.setattr(S, "_derive_engine_lane_job", substitute)
    with pytest.raises(S.AllShapeRuntimeError, match="result identity"):
        coordinator.commit_engine_round(prepared, {lane: turn}, cpu_device=device)
    assert coordinator.state()["poisoned"] is True
    assert coordinator.rounds == coordinator.ledger_records == 0
    assert S.R.game_state_sha256(coordinator.states[lane]) == original_state_sha256


@pytest.mark.parametrize(
    ("substitution", "error_match"),
    (
        ("terminal-frame", "terminal parent frame"),
        ("next-time", "result identity"),
        ("next-dims", "result identity"),
        ("next-winner", "result identity"),
    ),
)
def test_engine_result_semantic_substitutions_poison_before_state_mutation(
    monkeypatch, substitution, error_match
):
    device = jax.devices("cpu")[0]
    sticky = S.identity_sha256(["one-parent-lane", substitution])
    lane = S.EpisodeLaneIdentity(
        assignment_namespace="dimension-bound-rehearsal-gate",
        assignment_group_index=31,
        sticky_identity_sha256=sticky,
        matched_member=0,
        policies_by_seat=("lg45-parent", "a9"),
    )
    initial = _initial_state(seed=8200)
    parent = _OneParentWave(lane)
    coordinator = _bare_coordinator(
        lanes=(lane,), states=(initial,), max_turns=1, parent=parent
    )
    original_state_sha256 = S.R.game_state_sha256(initial)
    prepared = coordinator.prepare_engine_round(cpu_device=device)
    parent_actions = coordinator.act_parent(prepared)
    assert set(parent_actions) == set(parent.slots)
    turn = S.EngineJointAction(
        lane=lane,
        actions=(PASS, PASS),
        prepared_sha256=prepared.prepared_sha256,
        action_authority_sha256=S.identity_sha256(
            ["semantic-substitution", substitution, lane.identity_sha256]
        ),
        _authority=coordinator._commit_authority,
    )
    coordinator._authorized_turns = S.MappingProxyType({lane: turn})
    original_job = S._derive_engine_lane_job

    def substitute(*args):
        result = original_job(*args)
        if substitution == "terminal-frame":
            wrong = S._native_public_frame(initial, 0, parent.grid_dims, device)
            assert S._native_frame_sha256(wrong) != S._native_frame_sha256(
                result.final_parent_frames[0]
            )
            return S.EngineDerivedLaneResult(
                lane=result.lane,
                next_state=result.next_state,
                outcome=result.outcome,
                final_parent_frames={0: wrong},
            )

        next_state = result.next_state
        if substitution == "next-time":
            next_state = next_state._replace(time=next_state.time + 1)
        elif substitution == "next-dims":
            next_state = next_state._replace(
                grid_dims=jnp.asarray((18, 19), dtype=next_state.grid_dims.dtype)
            )
        elif substitution == "next-winner":
            next_state = next_state._replace(
                winner=jnp.asarray(0, dtype=next_state.winner.dtype)
            )
        else:
            raise AssertionError(substitution)
        outcome = {
            **result.outcome,
            "next_state_sha256": S.R.game_state_sha256(next_state),
        }
        return S.EngineDerivedLaneResult(
            lane=result.lane,
            next_state=next_state,
            outcome=outcome,
            final_parent_frames=result.final_parent_frames,
        )

    monkeypatch.setattr(S, "_derive_engine_lane_job", substitute)
    with pytest.raises(S.AllShapeRuntimeError, match=error_match):
        coordinator.commit_engine_round(prepared, {lane: turn}, cpu_device=device)
    final = coordinator.state()
    assert final["poisoned"] is True
    assert coordinator.rounds == coordinator.ledger_records == 0
    assert coordinator.logical_actor_turns == 0
    assert coordinator._turns[lane] == 0
    assert parent.retired is False
    assert S.R.game_state_sha256(coordinator.states[lane]) == original_state_sha256


@pytest.mark.parametrize(
    "substitution",
    ("authority", "joint", "ledger", "ongoing-to-draw"),
)
def test_engine_result_outcome_substitutions_fail_coordinator_rederivation(
    monkeypatch, substitution
):
    device = jax.devices("cpu")[0]
    lane = _lane(32)
    initial = _initial_state(seed=8232)
    coordinator = _bare_coordinator(
        lanes=(lane,), states=(initial,), max_turns=2
    )
    original_state_sha256 = S.R.game_state_sha256(initial)
    prepared = coordinator.prepare_engine_round(cpu_device=device)
    assert coordinator.act_parent(prepared) == {}
    turn = S.EngineJointAction(
        lane=lane,
        actions=(PASS, PASS),
        prepared_sha256=prepared.prepared_sha256,
        action_authority_sha256=S.identity_sha256(
            ["outcome-substitution", lane.identity_sha256]
        ),
        _authority=coordinator._commit_authority,
    )
    coordinator._authorized_turns = S.MappingProxyType({lane: turn})
    original_job = S._derive_engine_lane_job

    def substitute(*args):
        result = original_job(*args)
        outcome = dict(result.outcome)
        if substitution == "ongoing-to-draw":
            assert outcome["is_done"] is False
            assert outcome["winner"] == -1
            assert result.final_parent_frames == {}
            outcome["is_done"] = True
            outcome["winner"] = -1
        else:
            field = {
                "authority": "action_authority_sha256",
                "joint": "joint_action_sha256",
                "ledger": "ledger_record_sha256",
            }[substitution]
            replacement = S.identity_sha256(
                ["forged-engine-outcome", substitution]
            )
            assert replacement != outcome[field]
            outcome[field] = replacement
        return S.EngineDerivedLaneResult(
            lane=result.lane,
            next_state=result.next_state,
            outcome=outcome,
            final_parent_frames=result.final_parent_frames,
        )

    monkeypatch.setattr(S, "_derive_engine_lane_job", substitute)
    with pytest.raises(S.AllShapeRuntimeError, match="coordinator rederivation"):
        coordinator.commit_engine_round(prepared, {lane: turn}, cpu_device=device)
    final = coordinator.state()
    assert final["poisoned"] is True
    assert final["poison_reason"] == "engine-commit-failed"
    assert coordinator.rounds == coordinator.ledger_records == 0
    assert coordinator.logical_actor_turns == 0
    assert coordinator._turns[lane] == 0
    assert coordinator.done == {}
    assert S.R.game_state_sha256(coordinator.states[lane]) == original_state_sha256


def test_journal_append_resume_replay_mismatch_and_strict_members(tmp_path, plan5):
    root = tmp_path / "allshape-journal"
    run_contract = _fake_run_contract(plan5)
    journal = S.AllShapeWaveJournal(
        root,
        plan5,
        repository=REPOSITORY,
        run_contract=run_contract,
    )
    authority = journal._execution_pair_authority()
    pair = _coherent_pair(plan5, run_contract, 1, authority)
    duplicate = S.FreshWaveExecutionPair(
        wave_ordinal=pair.wave_ordinal,
        wave_sha256=pair.wave_sha256,
        primary=pair.primary,
        replay=copy.deepcopy(pair.primary),
        _authority=authority,
    )
    initial_snapshot = journal.cursor_snapshot()
    with pytest.raises(S.AllShapeRuntimeError, match="distinct fresh"):
        journal._append_execution_pair(duplicate)
    assert journal.cursor_snapshot() == initial_snapshot
    assert not (root / "wave-000001.json").exists()

    synthetic = S.FreshWaveExecutionPair(
        wave_ordinal=1,
        wave_sha256=pair.wave_sha256,
        primary=_fake_execution_result(
            pair.wave_sha256, role="primary", nonce_tag="synthetic-p"
        ),
        replay=_fake_execution_result(
            pair.wave_sha256, role="replay", nonce_tag="synthetic-r"
        ),
        _authority=authority,
    )
    with pytest.raises(S.AllShapeRuntimeError, match="schema/coherence"):
        journal._append_execution_pair(synthetic)
    assert journal.cursor_snapshot() == initial_snapshot
    assert not (root / "wave-000001.json").exists()

    record = journal._append_execution_pair(pair)
    assert record["ordinal"] == 1
    assert journal.committed_waves == 1
    prefix_bytes = (root / "wave-000001.json").read_bytes()
    with pytest.raises(S.AllShapeRuntimeError, match="writer lease"):
        S.AllShapeWaveJournal(
            root,
            plan5,
            repository=REPOSITORY,
            run_contract=run_contract,
            resume=True,
        )
    assert (root / "wave-000001.json").read_bytes() == prefix_bytes
    snapshot = journal.cursor_snapshot()
    journal.close()
    resumed = S.AllShapeWaveJournal(
        root,
        plan5,
        repository=REPOSITORY,
        run_contract=run_contract,
        resume=True,
    )
    assert resumed.cursor_snapshot() == snapshot
    mismatch = _coherent_pair(
        plan5,
        run_contract,
        2,
        resumed._execution_pair_authority(),
        replay_state_tag="mismatch",
    )
    mismatch_snapshot = resumed.cursor_snapshot()
    with pytest.raises(S.AllShapeRuntimeError, match="replay changed"):
        resumed._append_execution_pair(mismatch)
    assert resumed.cursor_snapshot() == mismatch_snapshot
    assert not (root / "wave-000002.json").exists()
    resumed.close()
    with pytest.raises(S.AllShapeRuntimeError, match="journal plan binding"):
        S.AllShapeWaveJournal(
            root,
            plan5,
            repository=REPOSITORY,
            run_contract=_fake_run_contract(plan5, context_tag="different"),
            resume=True,
        )
    S.CF.write_json_atomic(root / "unexpected.json", {"unexpected": True})
    with pytest.raises(S.AllShapeRuntimeError, match="unexpected member"):
        S.AllShapeWaveJournal(
            root,
            plan5,
            repository=REPOSITORY,
            run_contract=run_contract,
            resume=True,
        )


def test_journal_rejects_foreign_stale_and_swapped_pair_capabilities(
    tmp_path, plan5
):
    run_contract = _fake_run_contract(plan5)
    root_a = tmp_path / "capability-a"
    root_b = tmp_path / "capability-b"
    journal_a = S.AllShapeWaveJournal(
        root_a,
        plan5,
        repository=REPOSITORY,
        run_contract=run_contract,
    )
    journal_b = S.AllShapeWaveJournal(
        root_b,
        plan5,
        repository=REPOSITORY,
        run_contract=run_contract,
    )
    authority_a = journal_a._execution_pair_authority()
    pair_a = _coherent_pair(plan5, run_contract, 1, authority_a)
    foreign = S.FreshWaveExecutionPair(
        wave_ordinal=pair_a.wave_ordinal,
        wave_sha256=pair_a.wave_sha256,
        primary=pair_a.primary,
        replay=pair_a.replay,
        _authority=object(),
    )
    with pytest.raises(S.AllShapeRuntimeError, match="execution capability"):
        journal_a._append_execution_pair(foreign)
    assert journal_a.committed_waves == 0
    assert not (root_a / "wave-000001.json").exists()

    with pytest.raises(S.AllShapeRuntimeError, match="execution capability"):
        journal_b._append_execution_pair(pair_a)
    assert journal_b.committed_waves == 0
    assert not (root_b / "wave-000001.json").exists()
    journal_b.close()

    journal_a.close()
    resumed_a = S.AllShapeWaveJournal(
        root_a,
        plan5,
        repository=REPOSITORY,
        run_contract=run_contract,
        resume=True,
    )
    with pytest.raises(S.AllShapeRuntimeError, match="execution capability"):
        resumed_a._append_execution_pair(pair_a)
    assert resumed_a.committed_waves == 0
    assert not (root_a / "wave-000001.json").exists()
    resumed_a.close()


def test_journal_rejects_tampered_record_gap_and_symlink(tmp_path, plan5):
    run_contract = _fake_run_contract(plan5)

    tampered_root = tmp_path / "tampered"
    journal = S.AllShapeWaveJournal(
        tampered_root,
        plan5,
        repository=REPOSITORY,
        run_contract=run_contract,
    )
    pair = _coherent_pair(
        plan5, run_contract, 1, journal._execution_pair_authority()
    )
    journal._append_execution_pair(pair)
    journal.close()
    path = tampered_root / "wave-000001.json"
    record = S.CF.load_json(path)
    record["primary"]["actor_calls"] = 1
    S.CF.write_json_atomic(path, record)
    with pytest.raises(S.AllShapeRuntimeError, match="record"):
        S.AllShapeWaveJournal(
            tampered_root,
            plan5,
            repository=REPOSITORY,
            run_contract=run_contract,
            resume=True,
        )

    gap_root = tmp_path / "gap"
    gap_journal = S.AllShapeWaveJournal(
        gap_root,
        plan5,
        repository=REPOSITORY,
        run_contract=run_contract,
    )
    gap_journal.close()
    S.CF.write_json_atomic(gap_root / "wave-000002.json", {})
    with pytest.raises(S.AllShapeRuntimeError, match="gap"):
        S.AllShapeWaveJournal(
            gap_root,
            plan5,
            repository=REPOSITORY,
            run_contract=run_contract,
            resume=True,
        )

    symlink_root = tmp_path / "symlink"
    symlink_journal = S.AllShapeWaveJournal(
        symlink_root,
        plan5,
        repository=REPOSITORY,
        run_contract=run_contract,
    )
    symlink_journal.close()
    (symlink_root / "alias.json").symlink_to(symlink_root / "plan.json")
    with pytest.raises(S.AllShapeRuntimeError, match="symlink"):
        S.AllShapeWaveJournal(
            symlink_root,
            plan5,
            repository=REPOSITORY,
            run_contract=run_contract,
            resume=True,
        )


def _tiny_scheduler_waves():
    return tuple(
        {
            "phase": "mixed" if ordinal <= 3 else "natural-calibration",
            "wave_ordinal": ordinal,
            "wave_sha256": S.identity_sha256(["tiny-wave", ordinal]),
        }
        for ordinal in range(1, 7)
    )


def _tiny_pair(waves, ordinal, authority):
    wave_sha256 = waves[ordinal - 1]["wave_sha256"]
    return S.FreshWaveExecutionPair(
        wave_ordinal=ordinal,
        wave_sha256=wave_sha256,
        primary=_fake_execution_result(
            wave_sha256, role="primary", nonce_tag=f"p{ordinal}"
        ),
        replay=_fake_execution_result(
            wave_sha256, role="replay", nonce_tag=f"r{ordinal}"
        ),
        _authority=authority,
    )


def test_ordered_scheduler_i3_out_of_order_and_calibration_fence():
    waves = _tiny_scheduler_waves()
    pair_authority = object()
    committed = []
    started_after_prefix = {}
    lock = threading.Lock()

    def run_pair(ordinal, check_abort):
        check_abort()
        with lock:
            started_after_prefix[ordinal] = len(committed)
        if ordinal == 1:
            time.sleep(0.08)
        elif ordinal == 2:
            time.sleep(0.005)
        elif ordinal == 3:
            time.sleep(0.12)
        return _tiny_pair(waves, ordinal, pair_authority)

    def commit_pair(pair):
        committed.append(pair.wave_ordinal)

    with ThreadPoolExecutor(max_workers=S.CPU_WORKERS) as executor:
        report = S._run_ordered_wave_pair_scheduler(
            waves,
            start_ordinal=1,
            run_pair=run_pair,
            commit_pair=commit_pair,
            executor=executor,
            pair_authority=pair_authority,
        )
    assert committed == list(range(1, 7))
    assert report["submission_order"] == list(range(1, 7))
    assert report["commit_order"] == list(range(1, 7))
    assert report["collection_order"][0] == 2
    assert report["peak_pending_plus_completed"] == 3
    assert report["calibration_first_submission_committed_prefix"] == 3
    assert started_after_prefix[4] == 3
    assert report["calibration_last_fence"] is True


def test_ordered_scheduler_crash_drains_without_cancel_and_resumes_prefix():
    waves = _tiny_scheduler_waves()
    pair_authority = object()
    committed = []
    first_committed = threading.Event()
    returned = []
    lock = threading.Lock()

    def failing_pair(ordinal, check_abort):
        if ordinal == 2:
            assert first_committed.wait(timeout=5)
            raise RuntimeError("injected-wave-failure")
        time.sleep(0.02 if ordinal > 1 else 0.0)
        pair = _tiny_pair(waves, ordinal, pair_authority)
        with lock:
            returned.append(ordinal)
        check_abort()
        return pair

    def commit_pair(pair):
        committed.append(pair.wave_ordinal)
        if pair.wave_ordinal == 1:
            first_committed.set()

    with ThreadPoolExecutor(max_workers=S.CPU_WORKERS) as executor:
        with pytest.raises(RuntimeError, match="injected-wave-failure"):
            S._run_ordered_wave_pair_scheduler(
                waves,
                start_ordinal=1,
                run_pair=failing_pair,
                commit_pair=commit_pair,
                executor=executor,
                pair_authority=pair_authority,
            )
    assert committed == [1]
    assert 1 in returned

    def resumed_pair(ordinal, check_abort):
        check_abort()
        return _tiny_pair(waves, ordinal, pair_authority)

    with ThreadPoolExecutor(max_workers=S.CPU_WORKERS) as executor:
        report = S._run_ordered_wave_pair_scheduler(
            waves,
            start_ordinal=2,
            run_pair=resumed_pair,
            commit_pair=commit_pair,
            executor=executor,
            pair_authority=pair_authority,
        )
    assert committed == list(range(1, 7))
    assert report["start_ordinal"] == 2
    assert report["calibration_first_submission_committed_prefix"] == 3


def test_allshape_partial_submit_drains_tracker_without_cancellation(monkeypatch):
    tracker = S.R.HostTaskTracker(S.CPU_WORKERS)
    original = tracker.submit
    calls = 0

    def submit(executor, function, *args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("injected-submit-failure")
        return original(executor, function, *args, **kwargs)

    monkeypatch.setattr(tracker, "submit", submit)
    with ThreadPoolExecutor(max_workers=S.CPU_WORKERS) as executor:
        with pytest.raises(RuntimeError, match="injected-submit-failure"):
            S._submit_allshape_tracked(
                executor,
                tracker,
                ((lambda value: value, (value,)) for value in range(3)),
            )
    telemetry = tracker.telemetry()
    assert telemetry["submitted_tasks"] == 1
    assert telemetry["active_tasks"] == 0
    assert telemetry["outstanding_tasks"] == 0


def _script_route_lane(*, mixed_parent=False):
    return S.EpisodeLaneIdentity(
        assignment_namespace="dimension-bound-rehearsal-gate",
        assignment_group_index=91 if mixed_parent else 90,
        sticky_identity_sha256=S.identity_sha256(
            ["script-route-wave", "mixed" if mixed_parent else "script-only"]
        ),
        matched_member=0,
        policies_by_seat=(
            ("lg45-parent", "script-expander")
            if mixed_parent
            else ("script-expander", "script-random")
        ),
    )


def test_every_frozen_production_script_route_opens_authenticated(
    tmp_path, real_cpu_script_runtime
):
    external_registry = _fake_sealed_external_registry(
        tmp_path / "all-frozen-script-routes"
    )
    attestation = S._script_attestation_payload(REPOSITORY)
    assert attestation["route_ids"] == dict(S.O.CR.SCRIPT_ROUTES)
    assert attestation["policy_route_prefix"] == "script:"
    assert S._script_route_for_policy_id("script-expander") == "expander"
    assert S._script_route_for_policy_id("script-random") == "random"
    for index, route in enumerate(S.O.CR.SCRIPT_ROUTES):
        policy_id = f"script:{route}"
        assert S._script_route_for_policy_id(policy_id) == route
        lane = S.EpisodeLaneIdentity(
            assignment_namespace="frozen-production-manifest",
            assignment_group_index=800 + index,
            sticky_identity_sha256=S.identity_sha256(
                ["authenticated-full-script-route", route]
            ),
            matched_member=0,
            policies_by_seat=(policy_id, policy_id),
        )
        coordinator = _bare_coordinator(
            lanes=(lane,),
            states=(_initial_state(dims=(18, 19), seed=9800 + index),),
            max_turns=1,
            parent=_NoParentWave((18, 19)),
        )
        bound = coordinator._mint_external_session_binding(
            lane,
            0,
            policy_id,
            _authority=S._EXTERNAL_ACTION_AUTHORITY,
        )
        opened = S._open_authenticated_external_session(
            coordinator,
            external_registry,
            bound,
            grid_dims=(18, 19),
            script_runtime=real_cpu_script_runtime.runtime,
        )
        assert opened.policy_id == policy_id
        assert opened.raw.route == route
        assert opened.require(bound, real_cpu_script_runtime.runtime) is opened.raw
    with pytest.raises(S.AllShapeRuntimeError, match="unknown"):
        S._script_route_for_policy_id("script:not-frozen")


def _run_one_turn_script_route_wave(
    lane,
    *,
    role,
    external_registry,
    real_cpu_script_runtime,
    executor,
    task_tracker,
    mixed_parent=False,
):
    dims = (18, 19)
    parent = _OneParentWave(lane, dims) if mixed_parent else _NoParentWave(dims)
    coordinator = _bare_coordinator(
        lanes=(lane,),
        states=(_initial_state(dims=dims, seed=8811),),
        max_turns=1,
        parent=parent,
    )
    coordinator.execution_role = role
    coordinator.execution_instance_nonce = S.identity_sha256(
        ["script-route-execution", role, lane.identity_sha256]
    )
    return S.execute_complete_episode_wave(
        coordinator,
        external_registry=external_registry,
        script_runtime=real_cpu_script_runtime.runtime,
        cpu_device=real_cpu_script_runtime.cpu_device,
        executor=executor,
        task_tracker=task_tracker,
    )


def _assert_one_turn_script_wave(result, expected_policies):
    assert result["all_lanes_complete"] is True
    assert result["opened_external_sessions"] == len(expected_policies)
    assert result["closed_external_sessions"] == len(expected_policies)
    assert result["actor_calls"] == result["frame_calls"] == 2
    assert len(result["closure_reports"]) == 1
    closure = result["closure_reports"][0]
    assert [item["policy_id"] for item in closure["closed"]] == list(
        expected_policies
    )
    assert closure["report"] == {
        "all_native_processes_closed_cleanly": True,
        "native_peak_rss_bytes": {},
    }
    state = result["state"]
    assert state["rounds"] == 1
    assert state["ledger_records"] == 1
    assert state["logical_actor_turns"] == 2
    assert state["lanes"][0]["done"]["reason"] == "horizon"
    assert state["lanes"][0]["done"]["turn"] == 1


def test_real_script_routes_and_parent_script_lane_complete_with_fresh_replay(
    tmp_path, real_cpu_script_runtime
):
    external_registry = _fake_sealed_external_registry(
        tmp_path / "script-route-registry"
    )
    task_tracker = S.R.HostTaskTracker(S.CPU_WORKERS)
    before_calls = real_cpu_script_runtime.dispatcher.telemetry()["calls"]
    with ThreadPoolExecutor(max_workers=S.CPU_WORKERS) as executor:
        script_lane = _script_route_lane()
        script_primary = _run_one_turn_script_route_wave(
            script_lane,
            role="primary",
            external_registry=external_registry,
            real_cpu_script_runtime=real_cpu_script_runtime,
            executor=executor,
            task_tracker=task_tracker,
        )
        script_replay = _run_one_turn_script_route_wave(
            script_lane,
            role="replay",
            external_registry=external_registry,
            real_cpu_script_runtime=real_cpu_script_runtime,
            executor=executor,
            task_tracker=task_tracker,
        )
        mixed_lane = _script_route_lane(mixed_parent=True)
        mixed_primary = _run_one_turn_script_route_wave(
            mixed_lane,
            role="primary",
            external_registry=external_registry,
            real_cpu_script_runtime=real_cpu_script_runtime,
            executor=executor,
            task_tracker=task_tracker,
            mixed_parent=True,
        )
        mixed_replay = _run_one_turn_script_route_wave(
            mixed_lane,
            role="replay",
            external_registry=external_registry,
            real_cpu_script_runtime=real_cpu_script_runtime,
            executor=executor,
            task_tracker=task_tracker,
            mixed_parent=True,
        )

    _assert_one_turn_script_wave(
        script_primary, ("script-expander", "script-random")
    )
    _assert_one_turn_script_wave(
        script_replay, ("script-expander", "script-random")
    )
    _assert_one_turn_script_wave(mixed_primary, ("script-expander",))
    _assert_one_turn_script_wave(mixed_replay, ("script-expander",))
    assert S._execution_parity_projection(
        script_primary
    ) == S._execution_parity_projection(script_replay)
    assert S._execution_parity_projection(
        mixed_primary
    ) == S._execution_parity_projection(mixed_replay)
    assert script_primary["execution_instance_nonce"] != script_replay[
        "execution_instance_nonce"
    ]
    assert mixed_primary["execution_instance_nonce"] != mixed_replay[
        "execution_instance_nonce"
    ]
    assert (
        real_cpu_script_runtime.dispatcher.telemetry()["calls"] - before_calls
        == 6
    )
    tracker = task_tracker.telemetry()
    assert tracker["active_tasks"] == 0
    assert tracker["outstanding_tasks"] == 0


class _NoCallScriptExecutable:
    def __init__(self):
        self.calls = 0

    def __call__(self, *args, **kwargs):
        self.calls += 1
        raise AssertionError("mutated script executable was called")


@pytest.mark.parametrize(
    "mutation",
    (
        "policy-route",
        "corpus-route",
        "runtime-authority",
        "dispatcher-device",
        "dispatcher-method",
        "step-executable",
        "script-source",
    ),
)
def test_script_runtime_mutations_fail_before_dispatch(
    mutation, real_cpu_script_runtime
):
    runtime = real_cpu_script_runtime.runtime
    dispatcher = real_cpu_script_runtime.dispatcher
    cpu_device = real_cpu_script_runtime.cpu_device
    session = S.O.ScriptPublicSession(
        route="expander", seat=0, grid_dims=(18, 19), seed=23
    )
    frame = S._native_public_frame(
        _initial_state(dims=(18, 19), seed=8821),
        0,
        (18, 19),
        cpu_device,
    )
    candidate_runtime = runtime
    no_call = _NoCallScriptExecutable()
    restore = lambda: None

    if mutation == "policy-route":
        original = S.O.SCRIPT_POLICY_ROUTES["script-expander"]
        S.O.SCRIPT_POLICY_ROUTES["script-expander"] = "random"
        restore = lambda: S.O.SCRIPT_POLICY_ROUTES.__setitem__(
            "script-expander", original
        )
    elif mutation == "corpus-route":
        original = S.O.CR.SCRIPT_ROUTES["expander"]
        S.O.CR.SCRIPT_ROUTES["expander"] = 999
        restore = lambda: S.O.CR.SCRIPT_ROUTES.__setitem__("expander", original)
    elif mutation == "runtime-authority":
        candidate_runtime = copy.copy(runtime)
        object.__setattr__(candidate_runtime, "_authority", object())
    elif mutation == "dispatcher-device":
        original = dispatcher.cpu_device
        dispatcher.cpu_device = object()
        restore = lambda: setattr(dispatcher, "cpu_device", original)
    elif mutation == "dispatcher-method":
        dispatcher.act = no_call
        restore = lambda: dispatcher.__dict__.pop("act")
    elif mutation == "step-executable":
        original = dispatcher._step_executable
        dispatcher._step_executable = no_call
        restore = lambda: setattr(dispatcher, "_step_executable", original)
    elif mutation == "script-source":
        original = S.O.CR.scripted_transition
        S.O.CR.scripted_transition = no_call
        restore = lambda: setattr(S.O.CR, "scripted_transition", original)
    else:
        raise AssertionError(mutation)

    before = dispatcher.telemetry()
    try:
        with pytest.raises(S.AllShapeRuntimeError, match="script|call path"):
            candidate_runtime.call(session, frame, cpu_device)
    finally:
        restore()
    after = dispatcher.telemetry()
    assert after["calls"] == before["calls"]
    assert after["legality_calls"] == before["legality_calls"]
    assert no_call.calls == 0
    assert runtime.require() is dispatcher


def test_opened_script_wrappers_reject_swapped_bindings_policies_and_seats(
    tmp_path, real_cpu_script_runtime
):
    lane = _script_route_lane()
    coordinator = _bare_coordinator(
        lanes=(lane,),
        states=(_initial_state(dims=(18, 19), seed=8831),),
        max_turns=1,
        parent=_NoParentWave((18, 19)),
    )
    external_registry = _fake_sealed_external_registry(
        tmp_path / "bound-script-registry"
    )
    runtime = real_cpu_script_runtime.runtime
    dispatcher = real_cpu_script_runtime.dispatcher
    before = dispatcher.telemetry()
    sessions, policies, bindings = S._open_allshape_external_sessions(
        coordinator,
        external_registry,
        runtime,
        real_cpu_script_runtime.cpu_device,
        lambda: None,
    )
    slots = tuple(sessions)
    assert slots == ((lane, 0), (lane, 1))
    assert [policies[slot] for slot in slots] == [
        "script-expander",
        "script-random",
    ]
    assert all(
        type(sessions[slot]) is S._AuthenticatedExternalSession
        and sessions[slot].require(bindings[slot], runtime)
        is sessions[slot].raw
        for slot in slots
    )

    first, second = slots
    with pytest.raises(S.AllShapeRuntimeError, match="binding"):
        sessions[first].require(bindings[second], runtime)
    with pytest.raises(S.AllShapeRuntimeError, match="binding"):
        sessions[second].require(bindings[first], runtime)

    swapped_sessions = {
        first: sessions[second],
        second: sessions[first],
    }
    for slot in slots:
        with pytest.raises(S.AllShapeRuntimeError, match="binding"):
            swapped_sessions[slot].require(bindings[slot], runtime)

    swapped_policies = {
        first: policies[second],
        second: policies[first],
    }
    with pytest.raises(S.AllShapeRuntimeError, match="binding"):
        S._close_authenticated_external_sessions(
            sessions, swapped_policies, bindings, runtime
        )

    jointly_swapped_sessions = {
        first: sessions[second],
        second: sessions[first],
    }
    jointly_swapped_bindings = {
        first: bindings[second],
        second: bindings[first],
    }
    with pytest.raises(S.AllShapeRuntimeError, match="binding"):
        S._close_authenticated_external_sessions(
            jointly_swapped_sessions,
            swapped_policies,
            jointly_swapped_bindings,
            runtime,
        )
    prepared = coordinator.prepare_engine_round(
        cpu_device=real_cpu_script_runtime.cpu_device
    )
    action_calls_before = dispatcher.telemetry()["calls"]
    with pytest.raises(S.AllShapeRuntimeError, match="bound provenance"):
        S._call_bound_external_session(
            coordinator,
            prepared,
            first,
            jointly_swapped_bindings[first],
            jointly_swapped_sessions[first],
            prepared.frames[lane][0],
            real_cpu_script_runtime.cpu_device,
            runtime,
        )
    assert dispatcher.telemetry()["calls"] == action_calls_before
    assert coordinator._pending_receipts == {}

    wrong_seat = copy.copy(sessions[first])
    object.__setattr__(wrong_seat, "seat", 1)
    with pytest.raises(S.AllShapeRuntimeError, match="binding"):
        wrong_seat.require(bindings[first], runtime)

    wrong_raw = copy.copy(sessions[first])
    object.__setattr__(wrong_raw, "raw", sessions[second].raw)
    with pytest.raises(S.AllShapeRuntimeError, match="public-script"):
        wrong_raw.require(bindings[first], runtime)

    closure = S._close_allshape_session_subset(
        sessions,
        policies,
        bindings,
        slots,
        runtime,
    )
    assert closure["report"] == {
        "all_native_processes_closed_cleanly": True,
        "native_peak_rss_bytes": {},
    }
    assert [item["policy_id"] for item in closure["closed"]] == [
        "script-expander",
        "script-random",
    ]
    assert sessions == policies == bindings == {}
    after = dispatcher.telemetry()
    assert after["calls"] == before["calls"]
    assert after["legality_calls"] == before["legality_calls"]


class _ForgedSessionWithAct:
    def __init__(self):
        self.calls = 0

    def act(self, frame):
        del frame
        self.calls += 1
        raise AssertionError("forged public session was called")


def test_script_runtime_rejects_forged_act_session_before_call(
    real_cpu_script_runtime,
):
    forged = _ForgedSessionWithAct()
    dispatcher = real_cpu_script_runtime.dispatcher
    before = dispatcher.telemetry()
    frame = S._native_public_frame(
        _initial_state(dims=(18, 19), seed=8832),
        0,
        (18, 19),
        real_cpu_script_runtime.cpu_device,
    )
    with pytest.raises(S.AllShapeRuntimeError, match="script runtime"):
        real_cpu_script_runtime.runtime.call(
            forged, frame, real_cpu_script_runtime.cpu_device
        )
    after = dispatcher.telemetry()
    assert forged.calls == 0
    assert after["calls"] == before["calls"]
    assert after["legality_calls"] == before["legality_calls"]


@pytest.mark.parametrize(
    "substitution",
    (
        "memory-init",
        "memory-update",
        "pad-wire-frame",
        "pad-memory-state",
        "script-inputs-one",
        "submission-request",
    ),
)
def test_transitive_external_call_path_substitutions_fail_before_open_or_dispatch(
    tmp_path, substitution, real_cpu_script_runtime
):
    targets = {
        "memory-init": (S.TM, "init_from_frame"),
        "memory-update": (S.TM, "update"),
        "pad-wire-frame": (S.TF, "pad_wire_frame"),
        "pad-memory-state": (S.TF, "pad_memory_state"),
        "script-inputs-one": (S.O.CR, "_script_inputs_one"),
        "submission-request": (S.A.SubmissionHarness, "request"),
    }
    target, attribute = targets[substitution]
    original = getattr(target, attribute)
    no_call = _NoCallScriptExecutable()
    lane = _script_route_lane()
    coordinator = _bare_coordinator(
        lanes=(lane,),
        states=(_initial_state(dims=(18, 19), seed=8833),),
        max_turns=1,
        parent=_NoParentWave((18, 19)),
    )
    external_registry = _fake_sealed_external_registry(
        tmp_path / f"transitive-{substitution}"
    )
    runtime = real_cpu_script_runtime.runtime
    dispatcher = real_cpu_script_runtime.dispatcher
    raw = S.O.ScriptPublicSession(
        route="expander", seat=0, grid_dims=(18, 19), seed=29
    )
    frame = S._native_public_frame(
        _initial_state(dims=(18, 19), seed=8834),
        0,
        (18, 19),
        real_cpu_script_runtime.cpu_device,
    )
    before = dispatcher.telemetry()
    setattr(target, attribute, no_call)
    try:
        with pytest.raises(S.AllShapeRuntimeError, match="call path"):
            runtime.call(raw, frame, real_cpu_script_runtime.cpu_device)
        with pytest.raises(S.AllShapeRuntimeError, match="call path"):
            S._open_allshape_external_sessions(
                coordinator,
                external_registry,
                runtime,
                real_cpu_script_runtime.cpu_device,
                lambda: None,
            )
    finally:
        setattr(target, attribute, original)
    after = dispatcher.telemetry()
    assert no_call.calls == 0
    assert coordinator._external_bindings is None
    assert coordinator._pending_receipts == {}
    assert after["calls"] == before["calls"]
    assert after["legality_calls"] == before["legality_calls"]
    assert runtime.require() is dispatcher


class _CompleteEpisodeWaveSubclass(S.CompleteEpisodeWave):
    pass


def test_complete_episode_wave_subclass_rejected_before_open_or_dispatch(
    tmp_path, real_cpu_script_runtime
):
    lane = _script_route_lane()
    exact = _bare_coordinator(
        lanes=(lane,),
        states=(_initial_state(dims=(18, 19), seed=8841),),
        max_turns=1,
        parent=_NoParentWave((18, 19)),
    )
    subclass = object.__new__(_CompleteEpisodeWaveSubclass)
    subclass.__dict__.update(exact.__dict__)
    external_registry = _fake_sealed_external_registry(
        tmp_path / "subclass-registry"
    )
    dispatcher = real_cpu_script_runtime.dispatcher
    before = dispatcher.telemetry()
    with pytest.raises(S.AllShapeRuntimeError, match="authenticated policy"):
        S._open_allshape_external_sessions(
            subclass,
            external_registry,
            real_cpu_script_runtime.runtime,
            real_cpu_script_runtime.cpu_device,
            lambda: None,
        )
    tracker = S.R.HostTaskTracker(S.CPU_WORKERS)
    with ThreadPoolExecutor(max_workers=S.CPU_WORKERS) as executor:
        with pytest.raises(S.AllShapeRuntimeError, match="dependency"):
            S.execute_complete_episode_wave(
                subclass,
                external_registry=external_registry,
                script_runtime=real_cpu_script_runtime.runtime,
                cpu_device=real_cpu_script_runtime.cpu_device,
                executor=executor,
                task_tracker=tracker,
            )
    after = dispatcher.telemetry()
    assert subclass._external_bindings is None
    assert subclass._pending_receipts == {}
    assert after["calls"] == before["calls"]
    assert after["legality_calls"] == before["legality_calls"]
    assert tracker.telemetry()["submitted_tasks"] == 0


@pytest.mark.parametrize(
    "substitution",
    ("allshape-module-file", "fixed-board-module-file", "fixed-board-generator"),
)
def test_plan_source_identity_rejects_loaded_module_and_board_substitutions(
    substitution,
):
    no_call = _NoCallScriptExecutable()
    if substitution == "allshape-module-file":
        target, attribute, replacement = S, "__file__", "/tmp/forged-allshape.py"
    elif substitution == "fixed-board-module-file":
        target, attribute, replacement = (
            S.FB,
            "__file__",
            "/tmp/forged-fixed-boards.py",
        )
    elif substitution == "fixed-board-generator":
        target, attribute, replacement = S.FB, "generate_fixed_board", no_call
    else:
        raise AssertionError(substitution)
    original = getattr(target, attribute)
    setattr(target, attribute, replacement)
    try:
        with pytest.raises(S.AllShapeRuntimeError, match="runtime|source|repository"):
            S._source_identity(REPOSITORY)
        with pytest.raises(S.AllShapeRuntimeError, match="runtime|source|repository"):
            S.build_allshape_plan(REPOSITORY, 5_000_000)
    finally:
        setattr(target, attribute, original)
    assert no_call.calls == 0


@pytest.mark.parametrize(
    "substitution", ("run-build", "authenticate-policy", "policy-spec")
)
def test_native_build_transitive_substitutions_rejected_before_prepare_call(
    tmp_path, substitution
):
    targets = {
        "run-build": "_run_build",
        "authenticate-policy": "authenticate_policy",
        "policy-spec": "_spec",
    }
    attribute = targets[substitution]
    original = getattr(S.A, attribute)
    no_call = _NoCallScriptExecutable()
    build_root = tmp_path / f"native-build-{substitution}"
    build_root.mkdir()
    setattr(S.A, attribute, no_call)
    try:
        with pytest.raises(S.AllShapeRuntimeError, match="call path"):
            S._prepare_authenticated_external_policy_registry(
                REPOSITORY, build_root
            )
    finally:
        setattr(S.A, attribute, original)
    assert no_call.calls == 0
    assert list(build_root.iterdir()) == []


def test_session_seed_substitution_cannot_change_coordinator_or_journal(
    tmp_path, plan5
):
    run_contract = _fake_run_contract(plan5)
    journal = S.AllShapeWaveJournal(
        tmp_path / "frozen-session-seed-journal",
        plan5,
        repository=REPOSITORY,
        run_contract=run_contract,
    )
    pair = _coherent_pair(
        plan5,
        run_contract,
        1,
        journal._execution_pair_authority(),
    )
    lane = _lane(92)
    coordinator = _bare_coordinator(
        lanes=(lane,),
        states=(_initial_state(seed=8842),),
        max_turns=1,
    )
    original = S.O._session_seed
    substituted = _NoCallScriptExecutable()
    S.O._session_seed = substituted
    try:
        bindings = {
            (lane, seat): coordinator._mint_external_session_binding(
                lane,
                seat,
                policy_id,
                _authority=S._EXTERNAL_ACTION_AUTHORITY,
            )
            for seat, policy_id in enumerate(lane.policies_by_seat)
        }
        coordinator.bind_external_sessions(bindings)
        record = journal._append_execution_pair(pair)
    finally:
        S.O._session_seed = original
        journal.close()
    assert substituted.calls == 0
    for (bound_lane, seat), bound in bindings.items():
        assert bound_lane == lane
        assert bound.seed == S._FROZEN_SESSION_SEED(
            lane.sticky_identity_sha256, lane.matched_member, seat
        )
    assert record["ordinal"] == 1
    assert journal.committed_waves == 1


@pytest.mark.parametrize(
    "runner_name",
    ("run_dimension_gate_rehearsal", "_run_dimension_gate_child_unattested"),
)
def test_direct_dimension_gate_entrypoints_fail_before_plan_or_path_mutation(
    tmp_path, monkeypatch, runner_name
):
    calls = []

    def forbidden_plan(*args, **kwargs):
        calls.append((args, kwargs))
        raise AssertionError("disabled runner reached plan construction")

    monkeypatch.setattr(S, "build_allshape_plan", forbidden_plan)
    journal_root = tmp_path / "journal-must-not-exist"
    report_path = tmp_path / "report-must-not-exist.json"
    runner = getattr(S, runner_name)
    with pytest.raises(S.AllShapeRuntimeError, match="disabled|unattested"):
        runner(
            REPOSITORY,
            journal_root,
            report_path,
            resume=False,
            confirm_single_dimension_gate=True,
        )
    assert calls == []
    assert not journal_root.exists()
    assert not report_path.exists()
