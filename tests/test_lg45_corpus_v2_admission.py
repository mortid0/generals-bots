"""Production-v2 corpus admission is strict, separate, and chronological."""

from __future__ import annotations

import copy
import json
import os

import numpy as np
import pytest

from training.lg45 import corpus_format as CF
from training.lg45 import corpus_v2_admission as A
from training.lg45 import corpus_v2_labels as L
from training.lg45 import corpus_v2_publisher as P


def _metadata(
    kind: str,
    *,
    time_steps: int,
    shard_index: int = 0,
    oracle_id: str | None = None,
) -> np.ndarray:
    contract = "a" * 64
    raw = chr(ord("b") + shard_index) * 64
    common = {
        "action_abi_version": 1,
        "axis_order": ["time", "lane", "seat"],
        "behavior_registry_sha256": "c" * 64,
        "board_table_sha256": "d" * 64,
        "contract_sha256": contract,
        "format": A.FORMAT,
        "history_abi_version": 1,
        "kind": kind,
        "label_schema_sha256": A.label_schema_sha256(),
        "lanes": 1,
        "memory_abi_version": 1,
        "pair_sha256": A.production_pair_sha256(contract, shard_index, raw),
        "production_admissible": False,
        "production_candidate": True,
        "raw_source_sha256": raw,
        "rules_sha256": "e" * 64,
        "schema_profile": A.SCHEMA_PROFILE,
        "shard_index": shard_index,
        "source_binding_sha256": "f" * 64,
        "stratum_registry_sha256": "0" * 64,
        "time_steps": time_steps,
        "version": A.FORMAT_VERSION,
        "wire_abi_version": 1,
    }
    if kind == "public":
        common["coverage"] = {}
    else:
        common["counterfactual_oracle_id"] = (
            oracle_id
            if oracle_id is not None
            else f"lg45-bounded-counterfactual-v1:{'1' * 64}"
        )
        common["counterfactual_semantics"] = "pinned bounded continuation"
    return CF.metadata_array(common)


def _candidate(time_steps: int = 2) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    shape = (time_steps, 1, 2)
    grid_shape = shape + (21, 21)
    wire_type = np.full(grid_shape, L.TYPE_PLAIN, dtype=np.uint8)
    wire_owner = np.zeros(grid_shape, dtype=np.uint8)
    wire_army = np.zeros(grid_shape, dtype=np.int32)
    wire_type[..., 0, 0] = L.TYPE_GENERAL
    wire_owner[..., 0, 0] = L.OWNER_ME
    wire_army[..., 0, 0] = 5
    actions = np.broadcast_to(
        np.asarray([L.KIND_PASS, 0, 0, 0, 0], dtype=np.int16),
        shape + (5,),
    ).copy()
    steps = np.arange(time_steps, dtype=np.uint16)[:, None]
    truncated = np.zeros((time_steps, 1), dtype=np.uint8)
    truncated[-1, 0] = 1
    label_inputs = {
        "wire_type": wire_type,
        "wire_owner": wire_owner,
        "wire_army": wire_army,
        "wire_turn": np.broadcast_to(steps[..., None], shape).copy(),
        "wire_opp_land": np.zeros(shape, dtype=np.uint16),
        "wire_opp_army": np.zeros(shape, dtype=np.int32),
        "actions": actions,
        "episode_sequence": np.zeros((time_steps, 1), dtype=np.uint32),
        "episode_step": steps,
        "truncated": truncated,
    }
    labels, _ = L.label_public_chunk(
        label_inputs, np.asarray([[21, 21]], dtype=np.uint8)
    )
    terminal_result = np.full(shape, -2, dtype=np.int8)
    terminal_result[-1].fill(0)
    public = {
        "metadata_json": _metadata("public", time_steps=time_steps),
        "wire_type": wire_type,
        "wire_owner": wire_owner,
        "wire_army": wire_army,
        "wire_turn": label_inputs["wire_turn"],
        "wire_my_land": np.ones(shape, dtype=np.uint16),
        "wire_my_army": np.full(shape, 5, dtype=np.int32),
        "wire_opp_land": label_inputs["wire_opp_land"],
        "wire_opp_army": label_inputs["wire_opp_army"],
        "actions": actions,
        "behavior_policy_id": np.ones(shape, dtype=np.uint16),
        "behavior_route_id": np.ones(shape, dtype=np.uint16),
        "generation_stratum_id": np.ones(shape, dtype=np.uint16),
        "behavior_log_probability": np.zeros(shape, dtype=np.float32),
        "behavior_value": np.zeros(shape, dtype=np.float32),
        "behavior_value_valid": np.zeros(shape, dtype=np.uint8),
        "terminal_result": terminal_result,
        "episode_lane": np.zeros((time_steps, 1), dtype=np.uint16),
        "episode_sequence": label_inputs["episode_sequence"],
        "episode_step": steps,
        "episode_reset": (steps == 0).astype(np.uint8),
        "pool_slot": np.zeros((time_steps, 1), dtype=np.uint32),
        "build_eligible": np.zeros(shape, dtype=np.uint8),
        "build_taken": np.zeros(shape, dtype=np.uint8),
        "legal_build_count": np.zeros(shape, dtype=np.uint16),
        "terminated": np.zeros((time_steps, 1), dtype=np.uint8),
        "truncated": truncated,
        "winner": np.full((time_steps, 1), -1, dtype=np.int8),
        **labels,
    }

    state_armies = np.zeros((time_steps, 1, 21, 21), dtype=np.int32)
    state_armies[..., 0, 0] = 5
    state_ownership = np.full((time_steps, 1, 21, 21), -1, dtype=np.int8)
    state_ownership[..., 0, 0] = 0
    privileged_labels = {
        f"capture_within_{horizon}": np.zeros(shape, dtype=np.uint8)
        for horizon in L.CAPTURE_HORIZONS
    }
    privileged_labels.update(
        {
            f"capture_within_{horizon}_valid": np.ones(shape, dtype=np.uint8)
            for horizon in L.CAPTURE_HORIZONS
        }
    )
    privileged_labels.update(
        {
            "terrain_aware_hostile_arrival": np.full(
                shape, L.DISTANCE_UNREACHABLE, dtype=np.uint16
            ),
            "attack_mass_after_attrition": np.zeros(shape, dtype=np.int32),
            "friendly_first_arrival_mass": np.zeros(shape, dtype=np.int32),
            "latest_recoverable_tick": np.full(
                shape, L.RECOVERABLE_UNKNOWN, dtype=np.uint16
            ),
            "latest_recoverable_tick_valid": np.ones(shape, dtype=np.uint8),
        }
    )
    terminal_indices = np.asarray([[time_steps - 1, 0]], dtype=np.int32)
    privileged = {
        "metadata_json": _metadata("privileged", time_steps=time_steps),
        "state_armies": state_armies,
        "state_ownership": state_ownership,
        "state_castles": np.zeros_like(state_armies, dtype=np.uint8),
        "state_time": steps.copy(),
        "state_winner": np.full((time_steps, 1), -1, dtype=np.int8),
        "terminal_indices": terminal_indices,
        "terminal_armies": state_armies[-1].copy(),
        "terminal_ownership": state_ownership[-1].copy(),
        "terminal_castles": np.zeros((1, 21, 21), dtype=np.uint8),
        "tail_armies": state_armies[-1].copy(),
        "tail_ownership": state_ownership[-1].copy(),
        "tail_castles": np.zeros((1, 21, 21), dtype=np.uint8),
        "tail_time": np.asarray([time_steps], dtype=np.uint16),
        "tail_winner": np.asarray([-1], dtype=np.int8),
        "priv_next_army": np.zeros(shape, dtype=np.int32),
        "priv_next_land": np.zeros(shape, dtype=np.int16),
        "cf_unilateral_army_swing": np.zeros(shape, dtype=np.int32),
        "cf_unilateral_land_delta": np.zeros(shape, dtype=np.int8),
        "cf_general_capture": np.zeros(shape, dtype=np.uint8),
        "cf_build_cost": np.zeros(shape, dtype=np.int16),
        **privileged_labels,
    }
    return public, privileged


def test_production_pair_is_separate_complete_and_chronological():
    public, privileged = _candidate()
    metadata, tail = A.validate_shard_pair(
        public, privileged, require_initial_start=True
    )
    assert metadata["public"]["schema_profile"] == A.SCHEMA_PROFILE
    assert tail.boundary.tolist() == [True]
    assert not (set(public) & {"state_armies", "latest_recoverable_tick"})
    assert not (set(privileged) & {"wire_type", "actions"})


def test_sticky_routes_and_exact_members_fail_closed():
    public, privileged = _candidate()
    public["behavior_route_id"][1, 0, 0] = 2
    with pytest.raises(A.ProductionContractError, match="route changed"):
        A.validate_shard_pair(public, privileged, require_initial_start=True)


def test_contact_v2_is_public_threat_consistent_and_fails_closed():
    public, privileged = _candidate(time_steps=3)
    # Persistent visible enemy territory, with a movable stack that disappears
    # for one frame and returns.  No simulator truth participates.
    public["wire_owner"][:, 0, 0, 0, 1] = L.OWNER_OPP
    public["wire_army"][:, 0, 0, 0, 1] = [2, 1, 2]
    label_inputs = {
        name: public[name]
        for name in (
            "wire_type", "wire_owner", "wire_army", "wire_turn",
            "wire_opp_land", "wire_opp_army", "actions",
            "episode_sequence", "episode_step", "truncated",
        )
    }
    labels, _ = L.label_public_chunk(
        label_inputs, np.asarray([[21, 21]], dtype=np.uint8)
    )
    public.update(labels)
    A.validate_shard_pair(public, privileged, require_initial_start=True)
    assert public["territory_contact"][:, 0, 0].tolist() == [1, 1, 1]
    assert public["first_contact"][:, 0, 0].tolist() == [1, 0, 0]
    assert public["recontact"][:, 0, 0].tolist() == [0, 0, 1]

    changed = copy.deepcopy(public)
    changed["territory_contact"][1, 0, 0] = 0
    with pytest.raises(A.ProductionContractError, match="territory_contact"):
        A.validate_shard_pair(changed, privileged, require_initial_start=True)

    changed = copy.deepcopy(public)
    changed["security_min_visible_threat_distance"][0, 0, 0] = (
        L.DISTANCE_UNREACHABLE
    )
    with pytest.raises(A.ProductionContractError, match="visible-threat"):
        A.validate_shard_pair(changed, privileged, require_initial_start=True)

    changed = copy.deepcopy(public)
    changed["recontact"][1, 0, 0] = 1
    with pytest.raises(A.ProductionContractError, match="lacks a visible"):
        A.validate_shard_pair(changed, privileged, require_initial_start=True)

    public, privileged = _candidate()
    public["state_leak"] = np.zeros((1,), dtype=np.uint8)
    with pytest.raises(A.ProductionContractError, match="members mismatch"):
        A.validate_shard_pair(public, privileged, require_initial_start=True)


def test_absent_oracle_is_explicitly_invalid_and_never_admissible():
    public, privileged = _candidate()
    privileged["metadata_json"] = _metadata(
        "privileged", time_steps=2, oracle_id=A.ORACLE_ABSENT
    )
    privileged["latest_recoverable_tick_valid"].fill(0)
    A.validate_shard_pair(
        public,
        privileged,
        require_initial_start=True,
        require_complete_labels=False,
    )
    with pytest.raises(A.ProductionContractError, match="requires a manifest-bound"):
        A.validate_shard_pair(
            public, privileged, require_initial_start=True, require_complete_labels=True
        )
    privileged["latest_recoverable_tick_valid"][0, 0, 0] = 1
    with pytest.raises(A.ProductionContractError, match="all certificates to be invalid"):
        A.validate_shard_pair(
            public,
            privileged,
            require_initial_start=True,
            require_complete_labels=False,
        )


def _admission_evidence() -> dict[str, object]:
    return {
        "actor_turns": 50_000_000,
        "behavior_registry_sha256": "2" * 64,
        "board_exclusion_sha256": "1" * 64,
        "board_overlap_count": 0,
        "board_payloads_authenticated": True,
        "board_table_sha256": "3" * 64,
        "build_eligible": 100_000,
        "builds": 10_000,
        "capture_invalid_count": 0,
        "complete_episodes": 100,
        "contract_sha256": "4" * 64,
        "counterfactual_oracle_id": f"lg45-bounded-counterfactual-v1:{'5' * 64}",
        "development_split_sha256": "6" * 64,
        "final_split_sha256": "7" * 64,
        "label_schema_sha256": A.label_schema_sha256(),
        "pair_count": 10,
        "pairs_authenticated": True,
        "recoverability_invalid_count": 0,
        "rules_sha256": "8" * 64,
        "source_binding_sha256": "9" * 64,
        "stratum_registry_sha256": A.PRODUCTION_STRATUM_REGISTRY_SHA256,
        "split_manifest_sha256": "a" * 64,
        "strata_counts": {name: 1 for name in A.REQUIRED_STRATA},
        "strata_ledger_sha256": "b" * 64,
        "unfinished_lane_count": 0,
    }


def test_admission_ledger_requires_scale_coverage_and_complete_tail():
    _, tail = A.validate_public_payload(_candidate()[0], require_initial_start=True)
    evidence = _admission_evidence()
    decision = A.evaluate_admission(evidence, final_tail=tail)
    assert decision.admitted
    assert not decision.reasons

    wrong_registry = copy.deepcopy(evidence)
    wrong_registry["stratum_registry_sha256"] = "c" * 64
    rejected_registry = A.evaluate_admission(wrong_registry, final_tail=tail)
    assert not rejected_registry.admitted
    assert any("exact 28-name" in reason for reason in rejected_registry.reasons)

    undersized = copy.deepcopy(evidence)
    undersized["actor_turns"] = 49_999_999
    undersized["strata_counts"]["hard_draw"] = 0
    rejected = A.evaluate_admission(undersized, final_tail=tail)
    assert not rejected.admitted
    assert any("50M" in reason for reason in rejected.reasons)
    assert any("hard_draw" in reason for reason in rejected.reasons)


def test_production_schema_is_stable_json_and_not_bootstrap_v1():
    schema = A.corpus_schema_manifest()
    encoded = json.dumps(
        schema, allow_nan=False, ensure_ascii=True, sort_keys=True, separators=(",", ":")
    )
    assert encoded == json.dumps(
        A.corpus_schema_manifest(),
        allow_nan=False,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    )
    assert schema["schema_profile"] != CF.SCHEMA_PROFILE
    assert "latest_recoverable_tick" in schema["privileged_required"]
    assert "behavior_route_id" in schema["public_required"]
    assert "generation_stratum_id" in schema["public_required"]
    assert "territory_contact" in schema["public_required"]
    assert schema["version"] == 2


def _publisher_contract(oracle_id: str | None = None) -> dict[str, object]:
    return P.build_run_contract(
        behavior_registry_sha256="1" * 64,
        board_exclusion_sha256="2" * 64,
        board_table_sha256="3" * 64,
        counterfactual_oracle_id=(
            oracle_id
            if oracle_id is not None
            else f"lg45-bounded-counterfactual-v1:{'4' * 64}"
        ),
        rules_sha256="5" * 64,
        source_binding_sha256="6" * 64,
        stratum_registry_sha256="7" * 64,
    )


def _publisher_candidate(
    contract: dict[str, object], sequence: int
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    public, privileged = _candidate()
    public["episode_sequence"].fill(sequence)
    raw_sha256 = f"{sequence + 1:064x}"
    pair_sha256 = A.production_pair_sha256(
        contract["contract_sha256"], sequence, raw_sha256
    )
    bindings = {
        "behavior_registry_sha256": contract["behavior_registry_sha256"],
        "board_table_sha256": contract["board_table_sha256"],
        "contract_sha256": contract["contract_sha256"],
        "label_schema_sha256": contract["label_schema_sha256"],
        "pair_sha256": pair_sha256,
        "raw_source_sha256": raw_sha256,
        "rules_sha256": contract["rules_sha256"],
        "shard_index": sequence,
        "source_binding_sha256": contract["source_binding_sha256"],
        "stratum_registry_sha256": contract["stratum_registry_sha256"],
    }
    public_metadata = CF.decode_metadata(public["metadata_json"])
    public_metadata.update(bindings)
    public_metadata["coverage"] = {
        "actor_turns": 4,
        "build_eligible": 0,
        "builds": 0,
        "complete_episodes": 1,
    }
    public["metadata_json"] = CF.metadata_array(public_metadata)
    privileged_metadata = CF.decode_metadata(privileged["metadata_json"])
    privileged_metadata.update(bindings)
    privileged_metadata["counterfactual_oracle_id"] = contract[
        "counterfactual_oracle_id"
    ]
    privileged["metadata_json"] = CF.metadata_array(privileged_metadata)
    return public, privileged


def _publisher_evidence(
    contract: dict[str, object], *, pairs: int
) -> dict[str, object]:
    return {
        "actor_turns": 4 * pairs,
        "behavior_registry_sha256": contract["behavior_registry_sha256"],
        "board_exclusion_sha256": contract["board_exclusion_sha256"],
        "board_overlap_count": 0,
        "board_payloads_authenticated": True,
        "board_table_sha256": contract["board_table_sha256"],
        "build_eligible": 0,
        "builds": 0,
        "capture_invalid_count": 0,
        "complete_episodes": pairs,
        "contract_sha256": contract["contract_sha256"],
        "counterfactual_oracle_id": contract["counterfactual_oracle_id"],
        "development_split_sha256": "8" * 64,
        "final_split_sha256": "9" * 64,
        "label_schema_sha256": contract["label_schema_sha256"],
        "pair_count": pairs,
        "pairs_authenticated": True,
        "recoverability_invalid_count": 0,
        "rules_sha256": contract["rules_sha256"],
        "source_binding_sha256": contract["source_binding_sha256"],
        "split_manifest_sha256": "a" * 64,
        "strata_counts": {name: 1 for name in A.REQUIRED_STRATA},
        "strata_ledger_sha256": "b" * 64,
        "stratum_registry_sha256": contract["stratum_registry_sha256"],
        "unfinished_lane_count": 0,
    }


def test_publisher_exact_resume_and_nonadmitted_engineering_manifest(tmp_path):
    root = tmp_path / "v2"
    contract = _publisher_contract()
    with P.ProductionPublisher(root, contract, resume=False) as publisher:
        public, privileged = _publisher_candidate(contract, 0)
        publisher.stage_pair(0, public, privileged, complete_labels=True)
        entry = publisher.publish_next()
        assert entry["ledger"]["actor_turns"] == 4
        manifest = publisher.finalize(_publisher_evidence(contract, pairs=1))
        assert manifest["admission"]["production_admissible"] is False
        assert any("50M" in reason for reason in manifest["admission"]["reasons"])

    with P.ProductionPublisher(root, contract, resume=True) as resumed:
        assert resumed.next_sequence == 1
        assert resumed.progress["complete"] is True
        assert resumed.tail.boundary.tolist() == [True]


def test_publisher_recovers_one_file_moved_before_progress(tmp_path):
    root = tmp_path / "v2"
    contract = _publisher_contract()
    with P.ProductionPublisher(root, contract, resume=False) as publisher:
        public, privileged = _publisher_candidate(contract, 0)
        publisher.stage_pair(0, public, privileged, complete_labels=True)
        staged = root / P.STAGED_DIRECTORY / "000000" / P.public_name(0)
        final = root / P.PUBLIC_DIRECTORY / P.public_name(0)
        os.replace(staged, final)
        CF._fsync_directory(final.parent)

    with P.ProductionPublisher(root, contract, resume=True) as resumed:
        resumed.publish_next()
        assert resumed.next_sequence == 1


def test_publisher_recovers_progress_before_staging_cleanup(tmp_path, monkeypatch):
    root = tmp_path / "v2"
    contract = _publisher_contract()
    with P.ProductionPublisher(root, contract, resume=False) as publisher:
        public, privileged = _publisher_candidate(contract, 0)
        publisher.stage_pair(0, public, privileged, complete_labels=True)

        def injected_crash(_staging):
            raise RuntimeError("injected after progress")

        monkeypatch.setattr(publisher, "_clean_one_staging", injected_crash)
        with pytest.raises(RuntimeError, match="injected after progress"):
            publisher.publish_next()
        assert CF.load_json(root / P.PROGRESS_FILE)["shards"][0]["index"] == 0

    with P.ProductionPublisher(root, contract, resume=True) as resumed:
        assert resumed.next_sequence == 1
        assert not (root / P.STAGED_DIRECTORY / "000000").exists()


def test_publisher_stages_out_of_order_but_publishes_in_order_and_keeps_two_tails(
    tmp_path,
):
    root = tmp_path / "v2"
    contract = _publisher_contract()
    with P.ProductionPublisher(root, contract, resume=False) as publisher:
        candidates = {
            sequence: _publisher_candidate(contract, sequence)
            for sequence in range(3)
        }
        for sequence in (2, 1, 0):
            publisher.stage_pair(
                sequence, *candidates[sequence], complete_labels=True
            )
        for sequence in range(3):
            assert publisher.publish_next()["index"] == sequence
        assert sorted(path.name for path in (root / P.TAIL_DIRECTORY).iterdir()) == [
            P.tail_name(2),
            P.tail_name(3),
        ]

    with P.ProductionPublisher(root, contract, resume=True) as resumed:
        assert resumed.next_sequence == 3
        assert resumed.tail.episode_sequence.tolist() == [2]


def test_publisher_validates_contract_before_cleanup_and_releases_failed_lock(
    tmp_path,
):
    root = tmp_path / "v2"
    contract = _publisher_contract()
    with P.ProductionPublisher(root, contract, resume=False):
        stale = root / P.WORKING_DIRECTORY / "000000-stale"
        stale.mkdir()
        (stale / "worker.tmp").write_bytes(b"inspectable")

    different = _publisher_contract(
        oracle_id=f"different-bounded-v1:{'8' * 64}"
    )
    with pytest.raises(P.PublisherError, match="differs from the persisted"):
        with P.ProductionPublisher(root, different, resume=True):
            pass
    assert (stale / "worker.tmp").read_bytes() == b"inspectable"

    # The failed __enter__ released its flock; the matching run can reopen and
    # only then authorize cleanup of the stale worker namespace.
    with P.ProductionPublisher(root, contract, resume=True) as resumed:
        assert resumed.next_sequence == 0
        assert not stale.exists()


def test_publisher_inventory_rejects_unbound_final_and_unknown_staged_member(
    tmp_path,
):
    root = tmp_path / "v2"
    contract = _publisher_contract()
    with P.ProductionPublisher(root, contract, resume=False):
        (root / P.PUBLIC_DIRECTORY / P.public_name(0)).write_bytes(b"unbound")
    with pytest.raises(P.PublisherError, match="unexpected final inventory"):
        with P.ProductionPublisher(root, contract, resume=True):
            pass

    clean = tmp_path / "clean"
    with P.ProductionPublisher(clean, contract, resume=False) as publisher:
        public, privileged = _publisher_candidate(contract, 0)
        publisher.stage_pair(0, public, privileged, complete_labels=True)
        (clean / P.STAGED_DIRECTORY / "000000" / "unexpected.bin").write_bytes(
            b"collision"
        )
    with pytest.raises(P.PublisherError, match="unexpected staged payload"):
        with P.ProductionPublisher(clean, contract, resume=True):
            pass
