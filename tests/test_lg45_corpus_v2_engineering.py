"""Contract tests for the real-generator complete-episode v2 runner."""

from __future__ import annotations

import pytest

from training.lg45 import corpus_format as CF
from training.lg45 import corpus_v2_admission as A
from training.lg45 import corpus_v2_engineering as E


def _config(tmp_path) -> E.EngineeringConfig:
    split = tmp_path / "split.json"
    CF.write_json_atomic(
        split,
        {
            "records": [
                {
                    "canonical_initial_board_sha256": "1" * 64,
                    "split": "development",
                },
                {
                    "canonical_initial_board_sha256": "2" * 64,
                    "split": "final",
                },
            ]
        },
        replace=False,
    )
    excluded, sources = CF.extract_excluded_board_digests([split])
    return E.EngineeringConfig(
        seed=47,
        excluded_board_digests=excluded,
        exclusion_sources=sources,
        split_manifest_paths=(str(split.resolve()),),
        pool_size=16,
        num_envs=2,
        rollout_length=2,
        max_source_chunks=2,
        output_shards=1,
        requested_platform="cpu",
    )


def test_engineering_request_binds_source_rules_splits_and_absent_oracle(tmp_path):
    config = _config(tmp_path)
    request = config.request_contract()
    assert request == config.request_contract()
    assert request["request_sha256"] == CF.sha256_bytes(
        CF.canonical_json(
            {name: value for name, value in request.items() if name != "request_sha256"}
        )
    )
    assert request["counterfactual_oracle"]["requirements"][
        "manifest_bound_implementation"
    ] is True
    assert request["split_evidence"]["development_split_sha256"] != (
        request["split_evidence"]["final_split_sha256"]
    )
    assert request["source_binding"]["source_sha256"][
        "training/lg45/corpus_v2_engineering.py"
    ] == CF.file_sha256(E.Path(E.__file__))

    persisted = tmp_path / "request.json"
    CF.write_json_atomic(persisted, request, replace=False)
    restored = CF.load_json(persisted)
    assert restored != request  # JSON normalized tuple-valued config members.
    assert E._same_json_descriptor(restored, request)
    changed = dict(restored)
    changed["request_sha256"] = "f" * 64
    assert not E._same_json_descriptor(changed, request)


def test_component_contracts_are_oracle_absent_and_hash_chained(tmp_path):
    request = _config(tmp_path).request_contract()
    board_attestation = {
        "privileged": {"payload_sha256": "3" * 64},
    }
    components = E._component_contracts(request, board_attestation)
    assert components["publisher"]["counterfactual_oracle_id"] == A.ORACLE_ABSENT
    assert components["spool"]["production_contract_sha256"] == (
        components["publisher"]["contract_sha256"]
    )
    assert components["carry"]["spool_contract_sha256"] == (
        components["spool"]["contract_sha256"]
    )


def test_engineering_config_rejects_noncompetition_horizon_and_missing_ack(tmp_path):
    config = _config(tmp_path)
    with pytest.raises(ValueError, match="horizon 1200"):
        E.EngineeringConfig(
            **{
                **config.__dict__,
                "episode_horizon": 32,
            }
        )
    with pytest.raises(ValueError, match="100,000"):
        E.EngineeringConfig(
            **{
                **config.__dict__,
                "num_envs": 128,
                "pool_size": 128,
                "rollout_length": 32,
                "max_source_chunks": 40,
            }
        )
    with pytest.raises(ValueError, match="cannot exceed"):
        E.EngineeringConfig(
            **{
                **config.__dict__,
                "minimum_source_chunks": 3,
            }
        )
    with pytest.raises(ValueError, match="custom route_pairs"):
        E.EngineeringConfig(
            **{
                **config.__dict__,
                "route_pairs": (("pass", "pass"),),
            }
        )
    with pytest.raises(ValueError, match="reserved audit"):
        E.EngineeringConfig(
            **{
                **config.__dict__,
                "split": "audit",
            }
        )


def test_minimum_source_chunks_are_bound_independently_of_output_shards(tmp_path):
    config = E.EngineeringConfig(
        **{
            **_config(tmp_path).__dict__,
            "minimum_source_chunks": 2,
        }
    )
    request = config.request_contract()
    assert request["configuration"]["minimum_source_chunks"] == 2
    assert request["configuration"]["output_shards"] == 1


def test_board_round_capacity_binds_unique_per_pair_episode_slots(tmp_path):
    config = E.EngineeringConfig(
        **{
            **_config(tmp_path).__dict__,
            "board_round_capacity": 3,
        }
    )
    schedule = config.request_contract()["generation_schedule"]
    assert schedule["board_round_capacity"] == 3
    assert schedule["initial_pool_slot"] == [0, 0]
    assert schedule["board_slot_formula"] == (
        "pair*board_round_capacity+episode_sequence"
    )


def test_board_round_capacity_rejects_pool_that_would_reuse_group_boards(tmp_path):
    with pytest.raises(ValueError, match="unique matched-group"):
        E.EngineeringConfig(
            **{
                **_config(tmp_path).__dict__,
                "num_envs": 4,
                "board_round_capacity": 9,
            }
        )
