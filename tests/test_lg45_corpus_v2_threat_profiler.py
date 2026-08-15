"""Focused tests for the nonadmissible public threat profiler."""

from __future__ import annotations

import numpy as np
import pytest

from tests.test_lg45_corpus_v2_threat_witness import _wire_history
from tests.test_lg45_corpus_v2_sampler_support import _prospective_negative_group
from training.lg45 import corpus_format as CF
from training.lg45 import corpus_v2_episode_compactor as E
from training.lg45 import corpus_v2_threat_profiler as P
from training.lg45 import corpus_v2_threat_witness as T


def _public_arrays():
    _, _, _, _, _, own, public, _ = _prospective_negative_group()
    base = _wire_history(public, own)
    frames = base.frames
    values = {
        name: np.stack([getattr(base, name), getattr(base, name)], axis=1)
        for name in (
            "wire_type",
            "wire_owner",
            "wire_army",
            "wire_turn",
            "wire_my_land",
            "wire_my_army",
            "wire_opp_land",
            "wire_opp_army",
        )
    }
    values["actions"] = np.zeros((frames, 2, 5), dtype=np.int32)
    values["actions"][:-1, 0] = own
    values["episode_offsets"] = np.asarray([0, frames], dtype=np.int64)
    return values, base


def _target(base):
    return P.ThreatTarget(
        selection_index=0,
        episode_index=0,
        episode_id="public-only",
        start=0,
        stop=base.frames,
        defender_seat=0,
        tick=base.frames - 1,
        phase=T.phase_for_turn(base.frames - 1),
        public_payload_sha256=base.public_payload_sha256(),
    )


def test_worker_projection_discards_opponent_action_column_and_future():
    arrays, base = _public_arrays()
    target = _target(base)
    first = P._history_from_loaded(arrays, target, source_sha256="a" * 64)
    arrays["actions"][:, 1] = np.arange(base.frames * 5).reshape((-1, 5))
    arrays["wire_army"][-1, 1, 0, 0] += 7
    second = P._history_from_loaded(arrays, target, source_sha256="a" * 64)
    assert first.public_payload_sha256() == second.public_payload_sha256()
    assert np.array_equal(first.own_actions, second.own_actions)


def test_report_digest_fails_closed_on_resealed_result_tamper():
    descriptor = {
        "binary_v3_admission_unchanged": True,
        "complete": True,
        "contract": {},
        "corpus_labels_written": 0,
        "engineering_nonadmissible": True,
        "format": P.FORMAT,
        "phase_metrics": {},
        "results": [],
        "runtime": {},
        "shard_decisive_floor": {},
        "source_public_attestation_sha256": "a" * 64,
        "version": P.VERSION,
    }
    report = {
        **descriptor,
        "report_sha256": CF.sha256_bytes(
            P.REPORT_DOMAIN + CF.canonical_json(descriptor)
        ),
    }
    assert P.validate_report(report) == report
    report["results"] = [{"upper_zero": True}]
    with pytest.raises(P.ThreatProfileError, match="digest"):
        P.validate_report(report)


def test_exact_resume_is_byte_identical_and_contract_bound(tmp_path, monkeypatch):
    arrays, _ = _public_arrays()
    source = tmp_path / "source"
    shard_dir = source / E.SHARD_DIRECTORY
    shard_dir.mkdir(parents=True)
    shard = shard_dir / E.shard_name(0)
    shard.write_bytes(b"authenticated fixture")
    archive_sha = CF.file_sha256(shard)
    run = {"contract_sha256": "1" * 64}
    manifest = {"content_root_sha256": "2" * 64}
    entry = {
        "archive": {
            "bytes": shard.stat().st_size,
            "path": E.shard_name(0),
            "payload_sha256": "3" * 64,
            "sha256": archive_sha,
        },
        "entry_sha256": "4" * 64,
        "episode_count": 1,
        "episode_ids": ["episode"],
    }
    monkeypatch.setattr(
        P.O,
        "_validate_source_metadata",
        lambda root: (run, manifest, {"entries": [entry]}),
    )
    monkeypatch.setattr(P, "_load_selected_members", lambda path: arrays)
    monkeypatch.setattr(
        P,
        "_scan_candidates",
        lambda *args, **kwargs: ({phase: 0 for phase in P.PHASES}, ()),
    )
    output = tmp_path / "report.json"
    config = T.ThreatSearchConfig(
        max_initial_worlds=2,
        max_transition_nodes_per_step=8,
        max_frontier=2,
        hostile_action_branch=2,
        horizon=1,
        max_route_candidates=2,
    )
    first = P.profile_shard0(
        source,
        output,
        config=config,
        workers=1,
        max_targets_per_phase=1,
        lower_positive_count=1,
        lower_denominator=2,
    )
    before = CF.file_sha256(output)
    resumed = P.profile_shard0(
        source,
        output,
        config=config,
        workers=1,
        max_targets_per_phase=1,
        lower_positive_count=1,
        lower_denominator=2,
        resume=True,
    )
    assert resumed == first
    assert CF.file_sha256(output) == before
    with pytest.raises(P.ThreatProfileError, match="contract"):
        P.profile_shard0(
            source,
            output,
            config=config,
            workers=1,
            max_targets_per_phase=1,
            lower_positive_count=0,
            lower_denominator=2,
            resume=True,
        )
