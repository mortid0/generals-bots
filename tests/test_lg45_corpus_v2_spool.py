"""Focused exact-resume tests for the LG-45 complete-episode spool."""

from __future__ import annotations

import copy

import numpy as np
import pytest

from training.lg45 import corpus_format as CF
from training.lg45 import corpus_v2_admission as A
from training.lg45 import corpus_v2_labels as L
from training.lg45 import corpus_v2_materializer as M
from training.lg45 import corpus_v2_oracle as O
from training.lg45 import corpus_v2_publisher as P
from training.lg45 import corpus_v2_source as V2S
from training.lg45 import corpus_v2_spool as S
from training.lg45 import corpus_v2_strata as G


def _contract() -> dict[str, object]:
    return S.build_spool_contract(
        chunk_steps=4,
        lanes=2,
        max_episode_steps=8,
        producer_contract_sha256="1" * 64,
        production_contract_sha256="2" * 64,
        generation_split="train",
        stratum_registry_sha256=G.registry_sha256(),
    )


def _chunk(sequence: int) -> dict[str, np.ndarray]:
    """Two asynchronous lanes; source shard zero becomes ready after shard one."""

    lane = np.broadcast_to(
        np.arange(2, dtype=np.uint16)[None, :], (4, 2)
    ).copy()
    if sequence == 0:
        episode_sequence = np.asarray(
            [[0, 0], [0, 0], [0, 0], [0, 1]], dtype=np.uint32
        )
        step = np.asarray(
            [[0, 0], [1, 1], [2, 2], [3, 0]], dtype=np.uint16
        )
        terminated = np.asarray(
            [[0, 0], [0, 0], [0, 1], [0, 0]], dtype=np.uint8
        )
        truncated = np.zeros((4, 2), dtype=np.uint8)
        winner = np.asarray(
            [[-1, -1], [-1, -1], [-1, 0], [-1, -1]], dtype=np.int8
        )
        pool = np.asarray(
            [[0, 1], [0, 1], [0, 1], [0, 2]], dtype=np.uint32
        )
        route_lane1 = np.asarray([2, 2, 2, 4], dtype=np.uint16)
    elif sequence == 1:
        episode_sequence = np.asarray(
            [[0, 1], [0, 1], [0, 1], [0, 2]], dtype=np.uint32
        )
        step = np.asarray(
            [[4, 1], [5, 2], [6, 3], [7, 0]], dtype=np.uint16
        )
        terminated = np.asarray(
            [[0, 0], [0, 0], [0, 1], [0, 0]], dtype=np.uint8
        )
        truncated = np.asarray(
            [[0, 0], [0, 0], [0, 0], [1, 0]], dtype=np.uint8
        )
        winner = np.asarray(
            [[-1, -1], [-1, -1], [-1, 1], [-1, -1]], dtype=np.int8
        )
        pool = np.asarray(
            [[0, 2], [0, 2], [0, 2], [0, 3]], dtype=np.uint32
        )
        route_lane1 = np.asarray([4, 4, 4, 5], dtype=np.uint16)
    elif sequence == 2:
        episode_sequence = np.asarray(
            [[1, 2], [1, 2], [1, 2], [2, 3]], dtype=np.uint32
        )
        step = np.asarray(
            [[0, 1], [1, 2], [2, 3], [0, 0]], dtype=np.uint16
        )
        terminated = np.asarray(
            [[0, 0], [0, 0], [1, 1], [0, 0]], dtype=np.uint8
        )
        truncated = np.zeros((4, 2), dtype=np.uint8)
        winner = np.asarray(
            [[-1, -1], [-1, -1], [1, 0], [-1, -1]], dtype=np.int8
        )
        pool = np.asarray(
            [[1, 3], [1, 3], [1, 3], [2, 1]], dtype=np.uint32
        )
        route_lane1 = np.asarray([5, 5, 5, 6], dtype=np.uint16)
    else:
        raise ValueError(sequence)
    reset = (step == 0).astype(np.uint8)
    routes = np.zeros((4, 2, 2), dtype=np.uint16)
    if sequence < 2:
        routes[:, 0] = np.asarray([1, 2], dtype=np.uint16)
    else:
        routes[:3, 0] = np.asarray([6, 7], dtype=np.uint16)
        routes[3, 0] = np.asarray([8, 9], dtype=np.uint16)
    routes[:, 1, 0] = route_lane1
    routes[:, 1, 1] = route_lane1 + 10
    # Policy and stratum IDs are distinct schema fields even when this fixture
    # assigns the same pair throughout each episode.
    stratum = np.full(routes.shape, 4, dtype=np.uint16)
    return {
        "episode_lane": lane,
        "episode_sequence": episode_sequence,
        "episode_step": step,
        "episode_reset": reset,
        "pool_slot": pool,
        "behavior_policy_id": routes.copy(),
        "behavior_route_id": routes.copy(),
        "generation_stratum_id": stratum,
        "generation_matched_group_id": G.matched_group_ids(
            episode_sequence, lanes=2
        ),
        "generation_matched_member": np.broadcast_to(
            np.asarray([0, 1], dtype=np.uint8), (4, 2)
        ).copy(),
        "generation_focal_seat": np.broadcast_to(
            np.asarray([0, 1], dtype=np.uint8), (4, 2)
        ).copy(),
        "generation_provenance_id": np.full((4, 2), 2, dtype=np.uint8),
        "terminated": terminated,
        "truncated": truncated,
        "winner": winner,
    }


def test_complete_episode_watermark_capture_window_and_release(tmp_path):
    root = tmp_path / "spool"
    contract = _contract()
    with S.CompleteEpisodeSpool(root, contract, resume=False) as spool:
        first = spool.append_chunk(0, _chunk(0))
        assert first["ready_through"] == -1
        assert spool.ready_through == -1
        second = spool.append_chunk(1, _chunk(1))
        assert second["complete_episodes"] == 2
        assert spool.ready_through == 0
        assert spool.complete_window_sequences(0) == (0, 1)
        assert len(spool.source_window_sha256(0)) == 64
        capture = spool.capture_labels(0)
        for horizon in L.CAPTURE_HORIZONS:
            assert np.all(capture[f"capture_within_{horizon}_valid"] == 1)
        assert capture["capture_within_4"][0, 1, 1] == 1
        assert capture["capture_within_4"][3, 1, 0] == 1
        spool.acknowledge_materialized(0, production_pair_sha256="3" * 64)
        assert not (root / S.CHUNK_DIRECTORY / S.chunk_name(0)).exists()

    with S.CompleteEpisodeSpool(root, contract, resume=True) as resumed:
        assert resumed.next_sequence == 2
        assert resumed.ready_through == 0
        assert resumed.materialized_through == 0
        with pytest.raises(S.SpoolContractError, match="released"):
            resumed.load_chunk(0)


def test_spool_recovers_chunk_write_before_index(tmp_path, monkeypatch):
    root = tmp_path / "spool"
    contract = _contract()
    original = CF.write_json_atomic
    with S.CompleteEpisodeSpool(root, contract, resume=False) as spool:
        def fail_index(path, value, **kwargs):
            if str(path).endswith(S.index_name(0)):
                raise RuntimeError("injected after raw write")
            return original(path, value, **kwargs)

        monkeypatch.setattr(CF, "write_json_atomic", fail_index)
        with pytest.raises(RuntimeError, match="after raw write"):
            spool.append_chunk(0, _chunk(0))
    monkeypatch.setattr(CF, "write_json_atomic", original)

    with S.CompleteEpisodeSpool(root, contract, resume=True) as resumed:
        assert resumed.next_sequence == 1
        assert resumed.index_descriptor(0)["index"] == 0


def test_spool_recovers_index_write_before_progress(tmp_path, monkeypatch):
    root = tmp_path / "spool"
    contract = _contract()
    with S.CompleteEpisodeSpool(root, contract, resume=False) as spool:
        def fail_commit(*_args, **_kwargs):
            raise RuntimeError("injected after index write")

        monkeypatch.setattr(spool, "_commit_index", fail_commit)
        with pytest.raises(RuntimeError, match="after index write"):
            spool.append_chunk(0, _chunk(0))

    with S.CompleteEpisodeSpool(root, contract, resume=True) as resumed:
        assert resumed.next_sequence == 1
        assert resumed.progress["last_index_sha256"] == CF.file_sha256(
            root / S.INDEX_DIRECTORY / S.index_name(0)
        )


def test_spool_rejects_progress_tail_not_bound_by_index_chain(tmp_path):
    root = tmp_path / "spool"
    contract = _contract()
    with S.CompleteEpisodeSpool(root, contract, resume=False) as spool:
        spool.append_chunk(0, _chunk(0))

    progress = CF.load_json(root / S.PROGRESS_FILE)
    progress["tail"]["episode_step"][0] += 1
    CF.write_json_atomic(root / S.PROGRESS_FILE, progress)
    with pytest.raises(S.SpoolContractError, match="authenticated index chain"):
        S.CompleteEpisodeSpool(root, contract, resume=True).__enter__()


def test_spool_rejects_provenance_change_and_contract_mismatch_without_mutation(
    tmp_path,
):
    root = tmp_path / "spool"
    contract = _contract()
    with S.CompleteEpisodeSpool(root, contract, resume=False) as spool:
        invalid = _chunk(0)
        invalid["generation_stratum_id"][1, 0] += 1
        with pytest.raises(S.SpoolContractError, match="stratum changed"):
            spool.append_chunk(0, invalid)

    different = copy.deepcopy(contract)
    different["contract_sha256"] = "f" * 64
    with pytest.raises(S.SpoolContractError, match="digest"):
        S.CompleteEpisodeSpool(root, different, resume=True)
    with S.CompleteEpisodeSpool(root, contract, resume=True) as resumed:
        assert resumed.next_sequence == 0


def test_generated_stratum_route_adapter_is_authenticated_before_write(tmp_path):
    raw = _chunk(0)
    raw["generation_provenance_id"].fill(G.PROVENANCE_GENERATED)
    raw["generation_stratum_id"].fill(
        G.BY_NAME["security_ordinary_expansion"].id
    )
    raw["behavior_route_id"][:, 0] = np.asarray(
        [G.ROUTE_IDS["expander"], G.ROUTE_IDS["security"]],
        dtype=np.uint16,
    )
    raw["behavior_route_id"][:, 1] = np.asarray(
        [G.ROUTE_IDS["security"], G.ROUTE_IDS["expander"]],
        dtype=np.uint16,
    )
    with S.CompleteEpisodeSpool(
        tmp_path / "accepted", _contract(), resume=False
    ) as spool:
        spool.append_chunk(0, raw)
        assert spool.next_sequence == 1

    tampered = _chunk(0)
    tampered.update(
        {
            name: value.copy()
            for name, value in raw.items()
            if name.startswith("generation_") or name == "behavior_route_id"
        }
    )
    tampered["behavior_route_id"][0, 0, 0] = G.ROUTE_IDS["pass"]
    with S.CompleteEpisodeSpool(
        tmp_path / "rejected", _contract(), resume=False
    ) as spool:
        with pytest.raises(S.SpoolContractError, match="stratum adapter"):
            spool.append_chunk(0, tampered)
        assert spool.next_sequence == 0


def _oracle_episode() -> dict[str, np.ndarray]:
    return {
        "episode_sequence": np.zeros((3, 1), dtype=np.uint32),
        "state_time": np.arange(3, dtype=np.uint16)[:, None],
        "terminated": np.asarray([[0], [0], [1]], dtype=np.uint8),
        "truncated": np.zeros((3, 1), dtype=np.uint8),
    }


def test_explicit_absent_oracle_is_canonical_and_non_certifying():
    targets = O.recoverability_targets(
        O.AbsentCounterfactualOracle(), _oracle_episode()
    )
    assert np.all(targets["latest_recoverable_tick"] == L.RECOVERABLE_UNKNOWN)
    assert np.count_nonzero(targets["latest_recoverable_tick_valid"]) == 0
    assert O.oracle_interface_manifest()["requirements"][
        "route_heuristic_is_not_a_certificate"
    ] is True
    assert len(O.oracle_interface_sha256()) == 64


def test_versioned_oracle_certificates_reduce_only_complete_suffixes():
    class FakeOracle:
        oracle_id = f"test-bounded-v1:{'4' * 64}"

        def certify_episode(self, episode):
            recoverable = np.zeros((3, 1, 2), dtype=bool)
            recoverable[1, 0, 0] = True
            return O.CounterfactualCertificates(
                recoverable=recoverable,
                valid=np.ones_like(recoverable),
            )

    targets = O.recoverability_targets(FakeOracle(), _oracle_episode())
    assert targets["latest_recoverable_tick_valid"][:, 0, 0].tolist() == [1, 1, 1]
    assert targets["latest_recoverable_tick"][:2, 0, 0].tolist() == [1, 1]

    incomplete = _oracle_episode()
    incomplete["terminated"].fill(0)
    invalid = O.recoverability_targets(FakeOracle(), incomplete)
    assert np.count_nonzero(invalid["latest_recoverable_tick_valid"]) == 0


def _board_table(table_sha256: str) -> M.BoardTruthTable:
    general_positions = np.asarray(
        [
            [[0, 0], [4, 4]],
            [[0, 1], [4, 3]],
            [[1, 0], [3, 4]],
            [[1, 1], [3, 3]],
        ],
        dtype=np.int16,
    )
    return M.BoardTruthTable(
        mountains=np.zeros((4, 21, 21), dtype=bool),
        general_positions=general_positions,
        grid_dims=np.full((4, 2), 5, dtype=np.int16),
        table_sha256=table_sha256,
    )


def _full_chunk(sequence: int, board: M.BoardTruthTable) -> dict[str, np.ndarray]:
    result = _chunk(sequence)
    steps, lanes = result["episode_step"].shape
    seat_shape = (steps, lanes, 2)
    grid_shape = (steps, lanes, 21, 21)
    seat_grid_shape = seat_shape + (21, 21)
    pool = result["pool_slot"]
    generals = np.asarray(board.general_positions)[pool]

    state_armies = np.zeros(grid_shape, dtype=np.int32)
    state_ownership = np.zeros(seat_grid_shape, dtype=bool)
    wire_type = np.full(seat_grid_shape, L.TYPE_PLAIN, dtype=np.uint8)
    wire_owner = np.zeros(seat_grid_shape, dtype=np.uint8)
    wire_army = np.zeros(seat_grid_shape, dtype=np.int32)
    for tick in range(steps):
        for lane in range(lanes):
            for seat in range(2):
                row, column = (int(x) for x in generals[tick, lane, seat])
                state_armies[tick, lane, row, column] = 5
                state_ownership[tick, lane, seat, row, column] = True
                # Public perspectives encode the acting seat as OWNER_ME.
                wire_type[tick, lane, seat, row, column] = L.TYPE_GENERAL
                wire_owner[tick, lane, seat, row, column] = L.OWNER_ME
                wire_army[tick, lane, seat, row, column] = 5
    if sequence == 0:
        wire_owner[2, 0, 0, 2, 2] = L.OWNER_OPP
        wire_army[2, 0, 0, 2, 2] = 3
    elif sequence == 1:
        wire_owner[1, 0, 0, 2, 2] = L.OWNER_OPP
        wire_army[1, 0, 0, 2, 2] = 3
    actions = np.broadcast_to(
        np.asarray([L.KIND_PASS, 0, 0, 0, 0], dtype=np.int16),
        seat_shape + (5,),
    ).copy()
    result.update(
        {
            "wire_type": wire_type,
            "wire_owner": wire_owner,
            "wire_army": wire_army,
            "wire_turn": np.broadcast_to(
                result["episode_step"][..., None], seat_shape
            ).copy(),
            "wire_my_land": np.ones(seat_shape, dtype=np.uint16),
            "wire_my_army": np.full(seat_shape, 5, dtype=np.int32),
            "wire_opp_land": np.ones(seat_shape, dtype=np.uint16),
            "wire_opp_army": np.full(seat_shape, 5, dtype=np.int32),
            "actions": actions,
            "behavior_log_probability": np.zeros(
                seat_shape, dtype=np.float32
            ),
            "behavior_value": np.zeros(seat_shape, dtype=np.float32),
            "behavior_value_valid": np.zeros(seat_shape, dtype=np.uint8),
            "build_eligible": np.zeros(seat_shape, dtype=np.uint8),
            "legal_build_count": np.zeros(seat_shape, dtype=np.uint16),
            "state_armies": state_armies,
            "state_ownership": state_ownership,
            "state_castles": np.zeros(grid_shape, dtype=bool),
            "state_general_positions": generals.astype(np.int16),
            "state_grid_dims": np.asarray(board.grid_dims)[pool].astype(
                np.int16
            ),
            "state_time": result["episode_step"].copy(),
            "state_winner": np.full(
                (steps, lanes), -1, dtype=np.int8
            ),
            "next_armies": state_armies.copy(),
            "next_ownership": state_ownership.copy(),
            "next_castles": np.zeros(grid_shape, dtype=bool),
        }
    )
    # The carry is a pre-action state immediately following the final row.
    if sequence < 2:
        following = _chunk(sequence + 1)
        carry_pool = following["pool_slot"][0]
        carry_time = following["episode_step"][0]
    else:
        carry_pool = pool[-1]
        carry_time = result["episode_step"][-1] + 1
    carry_generals = np.asarray(board.general_positions)[carry_pool]
    carry_armies = np.zeros((lanes, 21, 21), dtype=np.int32)
    carry_ownership = np.zeros((lanes, 2, 21, 21), dtype=bool)
    for lane in range(lanes):
        for seat in range(2):
            row, column = (int(x) for x in carry_generals[lane, seat])
            carry_armies[lane, row, column] = 5
            carry_ownership[lane, seat, row, column] = True
    result.update(
        {
            "carry_state_armies": carry_armies,
            "carry_state_ownership": carry_ownership,
            "carry_state_castles": np.zeros(
                (lanes, 21, 21), dtype=bool
            ),
            "carry_state_time": np.asarray(carry_time, dtype=np.uint16),
            "carry_state_winner": np.full((lanes,), -1, dtype=np.int8),
        }
    )
    return result


def _engineering_evidence(
    contract: dict[str, object],
    pairs: list[dict[str, object]],
    *,
    unfinished_lane_count: int,
) -> dict[str, object]:
    ledger = {
        name: sum(pair["ledger"][name] for pair in pairs)
        for name in pairs[0]["ledger"]
    }
    return {
        "actor_turns": ledger["actor_turns"],
        "behavior_registry_sha256": contract["behavior_registry_sha256"],
        "board_exclusion_sha256": contract["board_exclusion_sha256"],
        "board_overlap_count": 0,
        "board_payloads_authenticated": True,
        "board_table_sha256": contract["board_table_sha256"],
        "build_eligible": ledger["build_eligible"],
        "builds": ledger["builds"],
        "capture_invalid_count": ledger["capture_invalid_count"],
        "complete_episodes": ledger["complete_episodes"],
        "contract_sha256": contract["contract_sha256"],
        "counterfactual_oracle_id": A.ORACLE_ABSENT,
        "development_split_sha256": "8" * 64,
        "final_split_sha256": "9" * 64,
        "label_schema_sha256": contract["label_schema_sha256"],
        "pair_count": len(pairs),
        "pairs_authenticated": True,
        "recoverability_invalid_count": ledger[
            "recoverability_invalid_count"
        ],
        "rules_sha256": contract["rules_sha256"],
        "source_binding_sha256": contract["source_binding_sha256"],
        "split_manifest_sha256": "a" * 64,
        "strata_counts": {name: 0 for name in A.REQUIRED_STRATA},
        "strata_ledger_sha256": "b" * 64,
        "stratum_registry_sha256": contract["stratum_registry_sha256"],
        "unfinished_lane_count": unfinished_lane_count,
    }


def test_oracle_absent_complete_episode_engineering_materialization_smoke(
    tmp_path,
):
    board_sha = "3" * 64
    publisher_contract = P.build_run_contract(
        behavior_registry_sha256="1" * 64,
        board_exclusion_sha256="2" * 64,
        board_table_sha256=board_sha,
        counterfactual_oracle_id=A.ORACLE_ABSENT,
        rules_sha256="5" * 64,
        source_binding_sha256="6" * 64,
        stratum_registry_sha256="7" * 64,
    )
    spool_contract = S.build_spool_contract(
        chunk_steps=4,
        lanes=2,
        max_episode_steps=8,
        producer_contract_sha256="c" * 64,
        production_contract_sha256=publisher_contract["contract_sha256"],
        generation_split="train",
        stratum_registry_sha256=G.registry_sha256(),
    )
    board = _board_table(board_sha)
    spool_root = tmp_path / "source"
    output_root = tmp_path / "output"
    with S.CompleteEpisodeSpool(
        spool_root, spool_contract, resume=False
    ) as spool:
        spool.append_chunk(0, _full_chunk(0, board))
        spool.append_chunk(1, _full_chunk(1, board))
        spool.append_chunk(2, _full_chunk(2, board))
        assert spool.ready_through == 1
        materialized_zero = M.materialize_ready_chunk(
            spool,
            0,
            board_table=board,
            publisher_contract=publisher_contract,
            public_carry=None,
            oracle=O.AbsentCounterfactualOracle(),
        )
        materialized_one = M.materialize_ready_chunk(
            spool,
            1,
            board_table=board,
            publisher_contract=publisher_contract,
            public_carry=materialized_zero.next_public_carry,
            oracle=O.AbsentCounterfactualOracle(),
        )
        assert materialized_zero.complete_labels is False
        assert materialized_one.complete_labels is False
        assert np.all(
            materialized_zero.privileged[
                "latest_recoverable_tick_valid"
            ]
            == 0
        )
        assert materialized_zero.public["first_contact"][2, 0, 0] == 1
        assert materialized_one.public["recontact"][1, 0, 0] == 1
        assert all(
            np.all(
                materialized_zero.privileged[
                    f"capture_within_{horizon}_valid"
                ]
                == 1
            )
            for horizon in L.CAPTURE_HORIZONS
        )

        with P.ProductionPublisher(
            output_root, publisher_contract, resume=False
        ) as publisher:
            pairs = []
            for sequence, materialized in enumerate(
                (materialized_zero, materialized_one)
            ):
                publisher.stage_pair(
                    sequence,
                    materialized.public,
                    materialized.privileged,
                    complete_labels=False,
                )
                pairs.append(publisher.publish_next())
            manifest = publisher.finalize(
                _engineering_evidence(
                    publisher_contract,
                    pairs,
                    unfinished_lane_count=1,
                )
            )
            assert manifest["admission"]["production_admissible"] is False
            assert any(
                "oracle" in reason.lower()
                for reason in manifest["admission"]["reasons"]
            )

        # Engineering smoke retains its exact raw source and future suffix.
        assert (spool_root / S.CHUNK_DIRECTORY / S.chunk_name(0)).is_file()
        assert (spool_root / S.CHUNK_DIRECTORY / S.chunk_name(1)).is_file()
        assert (spool_root / S.CHUNK_DIRECTORY / S.chunk_name(2)).is_file()

    with S.CompleteEpisodeSpool(
        spool_root, spool_contract, resume=True
    ) as resumed_spool:
        assert resumed_spool.source_window_sha256(0) == (
            materialized_zero.raw_source_sha256
        )
        assert resumed_spool.source_window_sha256(1) == (
            materialized_one.raw_source_sha256
        )
    with P.ProductionPublisher(
        output_root, publisher_contract, resume=True
    ) as resumed_output:
        assert resumed_output.progress["complete"] is True


def test_proven_rollout_source_adapter_requires_explicit_route_and_stratum():
    board = _board_table("3" * 64)
    raw = _full_chunk(0, board)
    routes = raw.pop("behavior_route_id")
    raw.pop("generation_stratum_id")
    raw.pop("episode_reset")
    raw["carry_rng_keys"] = np.zeros((2, 2, 2), dtype=np.uint32)
    for name in (
        "behavior_policy_id",
        "episode_lane",
        "episode_sequence",
        "episode_step",
        "pool_slot",
        "state_general_positions",
        "state_grid_dims",
        "state_time",
        "wire_turn",
    ):
        raw[name] = raw[name].astype(np.int32)
    adapted = V2S.adapt_rollout_raw(
        raw,
        behavior_route_id=routes[0],
        generation_stratum_id=np.ones((2, 2), dtype=np.int32),
        generation_matched_group_id=G.matched_group_ids(
            raw["episode_sequence"], lanes=2
        ),
        generation_matched_member=np.asarray([0, 1], dtype=np.int32),
        generation_focal_seat=np.asarray([0, 1], dtype=np.int32),
        generation_provenance_id=np.full((2,), 2, dtype=np.int32),
        generation_split="train",
    )
    assert adapted["episode_reset"].dtype == np.uint8
    assert adapted["state_time"].dtype == np.uint16
    assert adapted["behavior_route_id"].shape == (4, 2, 2)
    assert np.all(adapted["generation_stratum_id"] == 1)
    assert "carry_rng_keys" in adapted
    adapted["episode_step"][0, 0] = 7
    assert raw["episode_step"][0, 0] == 0

    with pytest.raises(V2S.SourceAdapterError, match="reserved"):
        V2S.adapt_rollout_raw(
            raw,
            behavior_route_id=routes[0],
            generation_stratum_id=np.zeros((2, 2), dtype=np.int32),
            generation_matched_group_id=G.matched_group_ids(
                raw["episode_sequence"], lanes=2
            ),
            generation_matched_member=np.asarray([0, 1], dtype=np.int32),
            generation_focal_seat=np.asarray([0, 1], dtype=np.int32),
            generation_provenance_id=np.full((2,), 2, dtype=np.int32),
            generation_split="train",
        )
