"""Exact production-strata registry and admission-ledger tests."""

from __future__ import annotations

import copy

import numpy as np
import pytest

from scripts import lg45_strata_contract_pilot as CLI
from training.lg45 import corpus_format as CF
from training.lg45 import corpus_rollout as CR
from training.lg45 import corpus_v2_admission as A
from training.lg45 import corpus_v2_strata as G


def _records() -> list[dict]:
    result = []
    group_id = 0
    for spec in G.STRATA:
        group_id += 1
        board_id = 10_000 + group_id
        routes = [
            G.ROUTE_IDS[spec.focal_route],
            G.ROUTE_IDS[spec.opponent_route],
        ]
        for member in (0, 1):
            result.append(
                {
                    "behavior_route_id": routes if member == 0 else routes[::-1],
                    "board_id": board_id,
                    "episode_id": CF.sha256_bytes(
                        f"{spec.name}/{member}".encode("utf-8")
                    ),
                    "focal_seat": member,
                    "matched_group_id": group_id,
                    "matched_member": member,
                    "provenance_id": G.PROVENANCE_GENERATED,
                    "split": spec.split,
                    "stratum_id": spec.id,
                }
            )
    return result


def test_registry_is_exact_dense_28_and_binds_append_only_route_ids():
    assert G.REGISTRY_CARDINALITY == 28
    assert len(G.STRATA) == 28
    assert {item.name for item in G.STRATA} == set(A.REQUIRED_STRATA)
    assert [item.id for item in G.STRATA] == list(range(1, 29))
    assert G.ROUTE_IDS == CR.SCRIPT_ROUTES
    manifest = G.registry_manifest()
    assert manifest["cardinality"] == 28
    assert G.registry_sha256() == CF.sha256_bytes(CF.canonical_json(manifest))


def test_lane_schedule_is_board_pairable_and_exactly_seat_swapped():
    train = G.strata_for_split("train")
    schedule = G.lane_schedule(
        split="train", lanes=2 * len(train), route_ids=CR.SCRIPT_ROUTES
    )
    for pair, spec in enumerate(train):
        left, right = 2 * pair, 2 * pair + 1
        assert schedule["stratum_ids"][left:right + 1] == (spec.id, spec.id)
        assert schedule["matched_members"][left:right + 1] == (0, 1)
        assert schedule["focal_seats"][left:right + 1] == (0, 1)
        assert schedule["routes"][right] == schedule["routes"][left][::-1]

    development = G.lane_schedule(
        split="development", lanes=2, route_ids=CR.SCRIPT_ROUTES
    )
    final = G.lane_schedule(split="final", lanes=2, route_ids=CR.SCRIPT_ROUTES)
    assert development["stratum_ids"] == (
        G.BY_NAME["natural_development"].id,
    ) * 2
    assert final["stratum_ids"] == (G.BY_NAME["natural_final"].id,) * 2


def test_group_ids_are_stable_across_asynchronous_lane_completion():
    sequence = np.asarray([[0, 0, 0, 0], [1, 0, 4, 4]], dtype=np.uint32)
    groups = G.matched_group_ids(sequence, lanes=4)
    assert groups.dtype == np.uint64
    assert groups[0].tolist() == [1, 1, 2, 2]
    assert groups[1, 2] == groups[1, 3]
    assert groups[1, 0] != groups[1, 1]


def test_full_synthetic_coverage_ledger_counts_only_generated_matched_pairs():
    records = _records()
    ledger = G.build_ledger(records, require_complete_groups=True)
    assert ledger["authenticated_episode_count"] == 56
    assert ledger["authenticated_group_count"] == 28
    assert ledger["episode_record_count"] == 56
    assert len(ledger["episode_records_sha256"]) == 64
    assert ledger["incomplete_episode_count"] == 0
    assert ledger["inferred_episode_count"] == 0
    assert set(ledger["strata_counts"]) == set(A.REQUIRED_STRATA)
    assert set(ledger["strata_counts"].values()) == {2}

    boards = {
        "train": ["1" * 64],
        "development": ["2" * 64],
        "audit": ["4" * 64],
        "final": ["3" * 64],
    }
    assert len(G.assert_split_board_disjoint(boards)) == 64
    overlapping = copy.deepcopy(boards)
    overlapping["final"] = overlapping["development"]
    with pytest.raises(G.StratumContractError, match="overlap"):
        G.assert_split_board_disjoint(overlapping)


def test_inference_incomplete_pairs_and_board_mismatch_fail_closed():
    records = _records()[:2]
    inferred = copy.deepcopy(records[:1])
    inferred[0]["provenance_id"] = G.PROVENANCE_INFERRED
    ledger = G.build_ledger(inferred, require_complete_groups=False)
    assert ledger["authenticated_episode_count"] == 0
    assert ledger["inferred_episode_count"] == 1
    with pytest.raises(G.StratumContractError, match="complete generated"):
        G.build_ledger(inferred, require_complete_groups=True)

    missing = records[:1]
    ledger = G.build_ledger(missing, require_complete_groups=False)
    assert ledger["incomplete_episode_count"] == 1
    with pytest.raises(G.StratumContractError, match="complete generated"):
        G.build_ledger(missing, require_complete_groups=True)

    mismatched = copy.deepcopy(records)
    mismatched[1]["board_id"] += 1
    with pytest.raises(G.StratumContractError, match="board"):
        G.build_ledger(mismatched, require_complete_groups=False)


def test_generated_route_adapter_tampering_is_rejected_by_ledger():
    records = _records()
    records[0]["behavior_route_id"][0] = G.ROUTE_IDS["pass"]
    with pytest.raises(G.StratumContractError, match="routes"):
        G.build_ledger(records, require_complete_groups=False)


def test_synthetic_contract_pilot_is_guarded_exact_resumable_and_nonadmissible(
    tmp_path,
):
    root = tmp_path / "pilot"
    arguments = [
        "--output", str(root),
        "--synthetic-nonproduction-ack", CLI.ACK,
    ]
    assert CLI.main(arguments) == 0
    manifest = CF.load_json(root / CLI.MANIFEST_FILE)
    run = CF.load_json(root / CLI.RUN_FILE)
    ledger = CF.load_json(root / CLI.LEDGER_FILE)
    assert manifest["production_admissible"] is False
    assert run["raw_spool_exercised"] is False
    assert run["synthetic_episode_records"] == 56
    assert run["synthetic_actor_turn_equivalent"] == 112
    assert set(ledger["strata_counts"].values()) == {2}
    assert CLI.main([*arguments, "--resume"]) == 0

    with pytest.raises(SystemExit, match="pass exact"):
        CLI.main(
            [
                "--output", str(tmp_path / "bad"),
                "--synthetic-nonproduction-ack", "wrong",
            ]
        )
