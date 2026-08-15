"""Fail-closed tests for the nonpublishing interval diagnostic profiler."""

from __future__ import annotations

import copy

import numpy as np
import pytest

from tests.test_lg45_corpus_v2_exact_subset_oracle import _truth_episode
from training.lg45 import corpus_format as CF
from training.lg45 import corpus_v2_exact_subset_oracle as X
from training.lg45 import corpus_v2_interval_profiler as I
from training.lg45 import corpus_v2_labels as L
from training.lg45 import corpus_v2_parallel_labels as P


def _task(*, near_hidden_threat: bool) -> P.EpisodeLabelTask:
    size = 5
    generals = np.asarray(
        [[2, 2], [0, 0]] if near_hidden_threat else [[0, 0], [4, 4]],
        dtype=np.int16,
    )
    armies = np.zeros((size, size), dtype=np.int32)
    ownership = np.zeros((2, size, size), dtype=bool)
    for seat, (row, column) in enumerate(generals):
        armies[row, column] = 5
        ownership[seat, row, column] = True
    expanded = _truth_episode(
        armies=armies,
        ownership=ownership,
        mountains=np.zeros((size, size), dtype=bool),
        generals=generals,
    )
    arrays = {
        name: np.ascontiguousarray(np.asarray(value)[:, 0])
        for name, value in expanded.items()
    }
    count = arrays["episode_step"].size
    arrays["actions"] = np.broadcast_to(
        np.asarray([L.KIND_PASS, 0, 0, 0, 0], dtype=np.int16),
        (count, 2, 5),
    ).copy()
    arrays["winner"] = np.full((count,), -1, dtype=np.int8)
    return P.EpisodeLabelTask(
        index=0,
        episode_id="1" * 64,
        arrays=arrays,
        mountains=np.zeros((size, size), dtype=bool),
        oracle_worker_spec=X.worker_spec(
            X.ExactSubsetConfig(horizon=2, max_transitions_per_certificate=64)
        ),
    )


def test_interval_worker_partitions_every_actor_turn_without_binary_output():
    result = I._profile_episode(_task(near_hidden_threat=True))
    counts = result.counts
    assert counts["actor_turns"] == 4
    assert counts["invariant_violations"] == 0
    assert counts["upper_valid"] == 4
    assert counts["endpoint_invalid"] == 0
    assert (
        counts["collapsed_intervals"]
        + counts["ambiguous_intervals"]
        == counts["actor_turns"]
    )
    assert counts["lower_bound_true"] + counts["lower_bound_false"] == 4
    assert CF.SHA256_RE.fullmatch(result.payload_sha256)


def test_actual_witness_public_consistency_is_mechanically_checked():
    task = _task(near_hidden_threat=False)
    changed = copy.deepcopy(task.arrays)
    changed["wire_opp_army"] = changed["wire_opp_army"].copy()
    changed["wire_opp_army"][0, 0] += 1
    tampered = P.EpisodeLabelTask(
        index=task.index,
        episode_id=task.episode_id,
        arrays=changed,
        mountains=task.mountains,
        oracle_worker_spec=task.oracle_worker_spec,
    )
    with pytest.raises(I.IntervalProfileError, match="public scalar"):
        I._profile_episode(tampered)


def test_report_declares_nonproduction_and_resealed_partition_tamper_fails():
    result = I._profile_episode(_task(near_hidden_threat=True))
    contract = {
        "contract_sha256": "2" * 64,
        "source_archive": {"sha256": "3" * 64},
        "source_entry_sha256": "4" * 64,
        "source_sequence": 0,
    }
    report = I._report_value(
        contract,
        (result,),
        elapsed_seconds=1.0,
        rss={
            "peak_aggregate_child_rss_kib": 0,
            "peak_child_rss_kib": 0,
            "peak_parent_rss_kib": 1,
            "rss_sample_count": 0,
        },
        runtime_start={},
        runtime_stop={},
    )
    assert I.validate_report(report, contract=contract) == report
    assert report["engineering_nonadmissible"] is True
    assert report["corpus_labels_written"] is False
    assert report["public_history_total_provider"] is False

    descriptor = {
        name: copy.deepcopy(value)
        for name, value in report.items()
        if name != "report_sha256"
    }
    descriptor["counts"]["ambiguous_intervals"] += 1
    tampered = I._bind_report(descriptor)
    with pytest.raises(I.IntervalProfileError, match="partition"):
        I.validate_report(tampered, contract=contract)

