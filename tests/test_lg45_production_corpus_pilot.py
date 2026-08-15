from __future__ import annotations

from pathlib import Path

import jax
import numpy as np
import pytest

from training.lg45 import corpus_format as CF
from training.lg45 import corpus_v2_episode_compactor as E
from training.lg45 import corpus_v2_strata as G
from training.lg45 import production_corpus_pilot as C
from training.lg45 import production_rollout_allshape as AS
from training.lg45 import production_rollout_orchestrator as O


REPOSITORY = Path(__file__).resolve().parents[1]
PASS = (1, 0, 0, 0, 0)
PLAN_SHA256 = "92c1c677c930e951aee4d78c47b66a5b14364a179046355aa343bc5bc8552e29"


@pytest.fixture(scope="module")
def pilot_plan():
    return C.build_pilot_plan(REPOSITORY)


def _tiny_trace_fixture(plan):
    cpu = jax.devices("cpu")[0]
    manifest = O.build_production_rollout_manifest(C.TARGET_ACTOR_TURNS)
    executions = plan["execution_groups"][:2]
    group_indices = {item["assignment_group_index"] for item in executions}
    assert group_indices == {0, 4}
    dims = (18, 18)
    with jax.default_device(cpu):
        state = AS.generate_fixed_board(7301, dims)
        jax.block_until_ready(state.armies)
    assert state.armies.shape == (21, 21)

    record_count = max(group_indices) + 1
    records = [
        {
            "assignment_group_index": index,
            "sticky_identity_sha256": "0" * 64,
        }
        for index in range(record_count)
    ]
    for execution in executions:
        group_index = execution["assignment_group_index"]
        records[group_index] = {
            "assignment_group_index": group_index,
            "sticky_identity_sha256": manifest["groups"][group_index][
                "sticky_identity_sha256"
            ],
        }
    catalog_manifest_payload = {
        "pilot_plan_sha256": plan["plan_sha256"],
        "production_manifest_sha256": plan["production_manifest_sha256"],
    }
    catalog = C.BoardCatalog(
        root=REPOSITORY,
        contract={},
        manifest={
            **catalog_manifest_payload,
            "manifest_sha256": C._sha(catalog_manifest_payload),
        },
        records=tuple(records),
        states=C.CP._stack_states([state] * record_count),
        digests=tuple(C.CP._board_digest(state) for _ in range(record_count)),
        candidate_indices=np.arange(record_count, dtype=np.uint64),
        grid_dims=np.tile(np.asarray(dims, dtype=np.uint8), (record_count, 1)),
    )

    lanes = tuple(
        lane
        for lane in AS.lane_identities_for_wave(manifest, plan["waves"][0])
        if lane.assignment_group_index in group_indices
    )
    frames = tuple(AS._native_public_frame(state, seat, dims, cpu) for seat in (0, 1))
    trace = []
    for lane in lanes:
        result = AS.derive_engine_lane_result(
            AS.EngineJointAction(lane, (PASS, PASS)),
            pre_state=state,
            logical_turn=1,
            max_turns=1,
            parent_slots=(),
            parent_actions={},
            cpu_device=cpu,
        )
        kwargs = {
            "lane": lane,
            "turn": 1,
            "grid_dims": dims,
            "engine_state_grid_shape": (21, 21),
            "pre_state": state,
            "public_frames": frames,
            "actions": (PASS, PASS),
            "build_eligible": result.build_eligible,
            "legal_build_counts": result.legal_build_counts,
            "next_state": result.next_state,
            "outcome": AS._freeze_json(dict(result.outcome)),
            "prepared_sha256": AS.identity_sha256(
                ["pilot-test-prepared", lane.identity_sha256]
            ),
            "_authority": AS._TRANSITION_TRACE_AUTHORITY,
        }
        draft = AS.EngineTransitionTrace(**kwargs, transition_sha256="0" * 64)
        record = AS.EngineTransitionTrace(
            **kwargs,
            transition_sha256=AS.identity_sha256(
                AS._engine_transition_trace_payload(draft)
            ),
        )
        trace.append(AS.validate_engine_transition_trace(record))
    return manifest, executions, catalog, tuple(trace)


def test_frozen_plan_and_root_producer_resume_contract(pilot_plan):
    plan = pilot_plan
    assert plan["plan_sha256"] == PLAN_SHA256
    assert (plan["group_count"], plan["episode_count"], plan["wave_count"]) == (
        1_150,
        2_300,
        294,
    )
    assert len(plan["heldout_exclusions"]["board_digests"]) == 32
    assert len(plan["policy_registry"]["entries"]) == 29
    assert plan["production_admissible"] is False
    assert plan["production_ready"] is False
    assert plan["go_for_bulk_generation"] is False
    assert [item["assignment_group_index"] for item in plan["execution_groups"][:4]] == [
        0,
        4,
        12,
        16,
    ]

    default = O.CR.ProducerSpec()
    configs = [C._root_config(root, (), ()) for root in plan["roots"]]
    assert [item.producer.num_envs for item in configs] == [128, 96, 128]
    assert configs[0].producer == default
    assert all(item.pool_size >= item.producer.num_envs for item in configs)


def test_authenticated_trace_packs_exact_e_group_and_stratum_routes(pilot_plan):
    manifest, executions, catalog, trace = _tiny_trace_fixture(pilot_plan)
    contract = C.build_raw_contract(pilot_plan, catalog, episode_horizon=1)
    index = C._index_wave_trace(trace, {0, 4})
    arrays = C._pack_group(
        pilot_plan, catalog, contract, executions[0], index, None
    )

    assert set(arrays) == set(C.RAW_DTYPES) | {
        E.METADATA_MEMBER,
        E.EPISODES_MEMBER,
        E.OFFSETS_MEMBER,
    }
    assert np.array_equal(arrays[E.OFFSETS_MEMBER], np.asarray([0, 1, 2]))
    for name, dtype in C.RAW_DTYPES.items():
        assert arrays[name].dtype == np.dtype(dtype)
        assert arrays[name].shape == (2, *C.RAW_TAIL_SHAPES[name])
    assert arrays["wire_type"].shape == (2, 2, 21, 21)
    assert np.array_equal(arrays["truncated"], np.asarray([1, 1]))
    assert not np.any(arrays["terminated"])
    assert np.array_equal(arrays["pool_slot"], np.asarray([0, 0]))

    group = manifest["groups"][0]
    spec = G.BY_ID[group["stratum_id"]]
    routes = [G.ROUTE_IDS[spec.focal_route], G.ROUTE_IDS[spec.opponent_route]]
    assert np.array_equal(
        arrays["behavior_route_id"], np.asarray([routes, routes[::-1]])
    )
    policy_ids = {
        row["policy_id"]: row["behavior_policy_id"]
        for row in contract["policy_registry"]["entries"]
    }
    expected_policies = [
        [policy_ids[value] for value in member["policies_by_seat"]]
        for member in group["members"]
    ]
    assert np.array_equal(arrays["behavior_policy_id"], expected_policies)

    episodes = CF.decode_metadata(arrays[E.EPISODES_MEMBER])["episodes"]
    assert len(episodes) == 2
    assert all(set(item["source"]) == E._EPISODE_FIELDS for item in episodes)
    ledger = G.build_ledger(
        [
            {
                "behavior_route_id": item["source"]["behavior_route_id"],
                "board_id": item["source"]["pool_slot"],
                "episode_id": item["episode_id"],
                "focal_seat": item["source"]["generation_focal_seat"],
                "matched_group_id": item["source"]["generation_matched_group_id"],
                "matched_member": item["source"]["generation_matched_member"],
                "provenance_id": item["source"]["generation_provenance_id"],
                "split": "train",
                "stratum_id": item["source"]["generation_stratum_id"][0],
            }
            for item in episodes
        ],
        require_complete_groups=True,
    )
    assert ledger["authenticated_group_count"] == 1
    assert ledger["authenticated_episode_count"] == 2


def test_raw_writer_exact_resume_and_read_only_status(tmp_path, pilot_plan):
    _, executions, catalog, trace = _tiny_trace_fixture(pilot_plan)
    contract = C.build_raw_contract(pilot_plan, catalog, episode_horizon=1)
    index = C._index_wave_trace(trace, {0, 4})
    raw_root = tmp_path / "raw"
    absent = C.read_raw_status(raw_root, pilot_plan)
    assert absent["exists"] is False
    assert absent["next_sequence"] == 0

    arrays0 = C._pack_group(
        pilot_plan, catalog, contract, executions[0], index, None
    )
    with C.open_raw_writer(
        raw_root, pilot_plan, catalog, resume=False, episode_horizon=1
    ) as writer:
        first = writer._writer.append(0, arrays0)
        assert writer.next_wave_ordinal == 1
        assert writer.partial_group_prefix == 1

    mid = C.read_raw_status(
        raw_root, pilot_plan, catalog, episode_horizon=1
    )
    assert (mid["next_sequence"], mid["next_wave_ordinal"], mid["partial_group_prefix"]) == (
        1,
        1,
        1,
    )

    with C.open_raw_writer(
        raw_root, pilot_plan, catalog, resume=True, episode_horizon=1
    ) as writer:
        assert writer._writer.last_entry_sha256 == first["entry_sha256"]
        arrays1 = C._pack_group(
            pilot_plan,
            catalog,
            contract,
            executions[1],
            index,
            writer._writer.last_entry_sha256,
        )
        second = writer._writer.append(1, arrays1)
        assert second["previous_entry_sha256"] == first["entry_sha256"]
        assert writer.partial_group_prefix == 2

    status = C.read_raw_status(
        raw_root, pilot_plan, catalog, episode_horizon=1
    )
    assert status["archive_payloads_rehashed"] is False
    assert status["production_admissible"] is False
    assert status["complete"] is False
    assert status["next_sequence"] == 2
    assert status["partial_group_prefix"] == 2
    assert status["episode_count"] == 4
    assert status["transition_count"] == 4
    assert status["actor_turns"] == 8
