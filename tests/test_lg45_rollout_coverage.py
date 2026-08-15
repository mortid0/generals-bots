from __future__ import annotations

import numpy as np
import pytest

from training import policy as P
from training import wire as W
from training.lg45 import corpus_format as CF
from training.lg45 import corpus_pipeline as CP
from training.lg45 import corpus_rollout as CR
from training.lg45 import rollout_coverage as RC


def _public_fixture():
    shape = (3, 1, 2)
    types = np.full((*shape, 21, 21), W.TYPE_PLAIN, dtype=np.uint8)
    owners = np.full_like(types, W.OWNER_NEUTRAL)
    for time in range(3):
        types[time, 0, 0, 1, 1] = W.TYPE_GENERAL
        owners[time, 0, 0, 1, 1] = W.OWNER_ME
        types[time, 0, 1, 19, 19] = W.TYPE_GENERAL
        owners[time, 0, 1, 19, 19] = W.OWNER_ME
    types[2, 0, 0, 19, 19] = W.TYPE_GENERAL
    owners[2, 0, 0, 19, 19] = W.OWNER_OPP

    actions = np.zeros((*shape, 5), dtype=np.int16)
    actions[0, 0, 0] = [P.ENGINE_KIND_MOVE, 1, 1, 3, 0]
    actions[0, 0, 1] = [P.ENGINE_KIND_MOVE, 19, 19, 2, 0]
    actions[1, 0, 0] = [P.ENGINE_KIND_BUILD, 1, 8, 0, 0]
    actions[1, 0, 1] = [P.ENGINE_KIND_PASS, 0, 0, 0, 0]
    actions[2, 0, 0] = [P.ENGINE_KIND_MOVE, 19, 18, 3, 0]
    actions[2, 0, 1] = [P.ENGINE_KIND_PASS, 0, 0, 0, 0]
    routes = np.asarray(
        [
            [[CR.SCRIPT_ROUTES["frontier_sweep"], CR.SCRIPT_ROUTES["collector"]]],
            [[CR.SCRIPT_ROUTES["builder_seed"], CR.SCRIPT_ROUTES["builder_chain"]]],
            [[CR.SCRIPT_ROUTES["touch_finisher"], CR.SCRIPT_ROUTES["security"]]],
        ],
        dtype=np.uint8,
    )
    turns = np.broadcast_to(np.asarray([0, 120, 800])[:, None, None], shape)
    return {
        "actions": actions,
        "behavior_policy_id": routes,
        "wire_turn": turns,
        "wire_type": types,
        "wire_owner": owners,
        "episode_lane": np.zeros((3, 1), dtype=np.uint16),
        "episode_sequence": np.zeros((3, 1), dtype=np.uint32),
        "episode_step": np.asarray([[0], [1], [2]], dtype=np.uint16),
        "terminated": np.asarray([[0], [0], [1]], dtype=np.uint8),
        "winner": np.asarray([[-1], [-1], [0]], dtype=np.int8),
    }


def test_public_lane_metrics_and_every_manifest_gate():
    metrics = RC.audit_public_shards([_public_fixture()])
    assert metrics["frontier"]["move_rate"] == 1.0
    assert metrics["builders"]["pass_rate"] == 0.5
    assert metrics["builders"]["builds_per_million"] == 500_000.0
    assert metrics["first_builds"]["turn_110_180_fraction"] == 1.0
    assert metrics["first_builds"]["distance_6_9_fraction"] == 1.0
    assert metrics["first_builds"]["median_distance"] == 7.0
    assert metrics["terminations"]["count"] == 1
    assert metrics["terminations"]["visible_general_touch_count"] == 1
    evaluation = RC.evaluate_coverage_gates(metrics, RC.CoverageGates())
    assert evaluation["passed"] is True
    assert set(evaluation["checks"]) == {
        "frontier_move_rate",
        "builder_pass_rate",
        "builder_builds_per_million",
        "first_build_turn_110_180_fraction",
        "first_build_distance_6_9_fraction",
        "terminations_per_million",
        "deathtouch_terminations_per_million",
    }


def test_raw_and_producer_state_v1_fail_clearly():
    raw = {
        "metadata_json": CF.metadata_array(
            {"contract_sha256": "a" * 64, "format": CP.RAW_FORMAT, "sequence": 0, "version": 1}
        )
    }
    with pytest.raises(CF.CorpusFormatError, match="raw rollout format/version mismatch"):
        CP._raw_metadata(raw)
    with pytest.raises(CF.CorpusFormatError, match="producer state format/version mismatch"):
        CP._validate_producer_state_metadata(
            {"contract_sha256": "a" * 64, "format": "lg45-producer-state", "version": 1},
            "a" * 64,
        )


def test_contract_binds_route_table_state_schema_versions_and_gates():
    config = CP.CorpusConfig(
        seed=2,
        split="train",
        target_actor_turns=2,
        pool_size=16,
        producer=CR.ProducerSpec(num_envs=1, rollout_length=1, episode_horizon=1),
        topology=CP.ResourceTopology(0, 1, 1),
        smoke=True,
        requested_platform="cpu",
    )
    contract = config.contract()
    assert contract["rollout_version"] == CR.ROLLOUT_VERSION == 2
    assert contract["raw_rollout_version"] == CP.RAW_VERSION == 2
    assert contract["producer_state_version"] == CP.PRODUCER_STATE_VERSION == 2
    assert contract["script_routes"] == CR.SCRIPT_ROUTES
    assert contract["script_state_fields"] == list(CR.ScriptState._fields)
    assert contract["coverage_gates"] == {
        name: getattr(config.coverage_gates, name)
        for name in config.coverage_gates.__dataclass_fields__
    }


def test_finalize_emits_metrics_gates_and_evaluation(tmp_path):
    config = CP.CorpusConfig(
        seed=3,
        split="train",
        target_actor_turns=2,
        pool_size=16,
        producer=CR.ProducerSpec(num_envs=1, rollout_length=1, episode_horizon=1),
        topology=CP.ResourceTopology(0, 1, 1),
        smoke=True,
        requested_platform="cpu",
    )
    (tmp_path / "public").mkdir()
    public_path = tmp_path / "public" / "fixture.npz"
    attestation = CF.write_archive_atomic(public_path, _public_fixture())
    CF.write_json_atomic(tmp_path / CP.BOARDS_FILE, {})
    entry = {
        "coverage": CF.Coverage().to_dict(),
        "index": 0,
        "pair_sha256": "b" * 64,
        "public": {**attestation, "path": "public/fixture.npz"},
        "privileged": {},
        "raw_sha256": "c" * 64,
    }
    run = CP.CorpusRun(tmp_path, config, resume=True)
    run.progress = {
        "complete": False,
        "contract_sha256": config.contract_sha256,
        "coverage": CF.Coverage().to_dict(),
        "format": CF.FORMAT,
        "run_binding_sha256": "d" * 64,
        "shards": [entry],
        "version": CF.FORMAT_VERSION,
    }
    manifest = run.finalize({"test": True})
    assert manifest["lane_coverage"]["metrics"]["actor_turns"] == 6
    assert manifest["lane_coverage"]["gates"] == config.contract()["coverage_gates"]
    assert manifest["lane_coverage"]["evaluation"]["passed"] is True

