"""Production-bound prospective witness interval engineering tests."""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest

from training.lg45 import corpus_format as CF
from training.lg45 import corpus_v2_production_witness as V
from training.lg45 import production_rollout_orchestrator as O


@pytest.fixture(scope="module")
def source():
    manifest = O.build_production_rollout_manifest(V.TARGET_ACTOR_TURNS)
    return V.materialize_production_group(manifest)


@pytest.fixture(scope="module")
def bundle(source):
    group = V.collect_materialized_group(source)
    profile = V.profile_h4_intervals(source, group)
    arrays = V.pilot_archive_arrays(source, group, profile)
    return group, profile, arrays


def test_exact_production_board_preserves_fixed_shared_prefix(source, bundle):
    group, _, _ = bundle
    board = source.binding_descriptor["board_materialization"]
    assert source.binding_descriptor["board_materialization_bound"] is True
    assert board["board_canonical_sha256"] == (
        "d608c1d973004e14eb9afe18c89c9927ef2598f52a3fce699eb12756f7f209f1"
    )
    assert board["board_dimensions"] == [18, 18]
    assert group.decision_tick == V.DECISION_TICK
    assert len(group.defender_public_history) == V.SHARED_PREFIX_FRAMES
    assert all(row["valid"] and not row["recoverable"] for row in group.horizon_results)


def test_per_tick_interval_endpoints_reconcile_and_remain_nonadmissible(bundle):
    _, profile, arrays = bundle
    summary = profile.summary
    counts = summary["classification_counts"]
    assert sum(counts.values()) == V.SHARED_PREFIX_FRAMES
    assert counts == {
        "ambiguous": 116,
        "decisive_negative": 13,
        "decisive_positive": 0,
        "endpoint_invalid": 0,
    }
    assert summary["latest_recoverable_tick_interval"] == {
        "collapsed": False,
        "lower_inclusive": -1,
        "upper_inclusive": 115,
        "width": 116,
    }
    assert np.all(arrays["interval_upper_search_valid"] == 1)
    assert arrays["interval_upper_bound"][-13:].tolist() == [0] * 13
    assert profile.endpoint_contract["binary_v3_admission_unchanged"] is True


def test_archive_exact_replay_and_noop_resume(tmp_path: Path, source):
    path = tmp_path / "pilot.npz"
    first = V.write_pilot_archive(path, source, resume=False)
    before = (CF.file_sha256(path), path.stat().st_mtime_ns)
    resumed = V.write_pilot_archive(path, source, resume=True)
    after = (CF.file_sha256(path), path.stat().st_mtime_ns)
    assert before == after
    assert first["archive_sha256"] == resumed["archive_sha256"]
    assert resumed["metadata"]["board_materialization_bound"] is True
    assert resumed["metadata"]["engineering_nonadmissible"] is True
    report = V.build_pilot_report(
        resumed,
        source,
        runtime={
            "cpu_affinity": [4, 5],
            "max_rss_kib": 1,
            "wall_seconds": 1.0,
        },
    )
    assert V.validate_pilot_report(report, resumed, source) == report
    descriptor = {
        name: copy.deepcopy(value)
        for name, value in report.items()
        if name != "report_sha256"
    }
    descriptor["source_binding_sha256"] = "0" * 64
    resealed = {**descriptor, "report_sha256": V._sha(descriptor)}
    with pytest.raises(V.ProductionWitnessError, match="report identity"):
        V.validate_pilot_report(resealed, resumed, source)


def test_resealed_action_tamper_fails_exact_replay(
    tmp_path: Path, source, bundle
):
    _, _, arrays = bundle
    tampered = {name: value.copy() for name, value in arrays.items()}
    tampered["defender_actions"][0, 0] ^= np.int32(1)
    path = tmp_path / "action-tamper.npz"
    CF.write_archive_atomic(path, tampered)
    with pytest.raises(V.ProductionWitnessError, match="defender_actions.*replay"):
        V.validate_pilot_archive(path, source)


def test_resealed_board_binding_tamper_fails_before_replay(
    tmp_path: Path, source, bundle
):
    _, _, arrays = bundle
    tampered = {name: value.copy() for name, value in arrays.items()}
    metadata = CF.decode_metadata(tampered[V.METADATA_MEMBER])
    descriptor = {
        name: copy.deepcopy(value)
        for name, value in metadata.items()
        if name != "metadata_sha256"
    }
    descriptor["source"]["board_materialization"]["board_canonical_sha256"] = "0" * 64
    metadata = {**descriptor, "metadata_sha256": V._sha(descriptor)}
    tampered[V.METADATA_MEMBER] = CF.metadata_array(metadata)
    path = tmp_path / "binding-tamper.npz"
    CF.write_archive_atomic(path, tampered)
    with pytest.raises(V.ProductionWitnessError, match="metadata identity"):
        V.validate_pilot_archive(path, source)


def test_resume_missing_and_collision_fail_closed(tmp_path: Path, source):
    path = tmp_path / "missing.npz"
    with pytest.raises(V.ProductionWitnessError, match="archive is absent"):
        V.write_pilot_archive(path, source, resume=True)
    V.write_pilot_archive(path, source, resume=False)
    with pytest.raises(V.ProductionWitnessError, match="already exists"):
        V.write_pilot_archive(path, source, resume=False)
