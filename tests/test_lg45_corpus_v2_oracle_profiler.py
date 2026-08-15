"""Exact-subset oracle profiler accounting and durable-resume regressions."""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest

from tests.test_lg45_corpus_v2_episode_publisher import _raw_pair
from training.lg45 import corpus_format as CF
from training.lg45 import corpus_v2_exact_subset_oracle as X
from training.lg45 import corpus_v2_labels as L
from training.lg45 import corpus_v2_oracle_profiler as O
from training.lg45 import corpus_v2_parallel_labels as P


def _profile_result() -> O.OracleEpisodeProfile:
    _, raw, _, _, _ = _raw_pair()
    raw["wire_type"][:, :, 2, 2] = L.TYPE_FOG
    raw["wire_owner"][:, :, 2, 2] = L.OWNER_NEUTRAL
    raw["wire_army"][:, :, 2, 2] = 0
    board = {"state_mountains": np.zeros((1, 5, 5), dtype=bool)}
    spec = X.worker_spec(
        X.ExactSubsetConfig(horizon=1, max_transitions_per_certificate=32)
    )
    task = P.tasks_from_compacted_arrays(
        raw, board, oracle_worker_spec=spec
    )[0]
    return O._profile_episode(task)


def _contract(*, stop: int = 1) -> dict:
    spec = X.worker_spec(
        X.ExactSubsetConfig(horizon=1, max_transitions_per_certificate=32)
    )
    fanout = O._fanout_contract(spec)
    rejection = O._rejection_contract()
    descriptor = {
        "board_archive_payload_sha256": "1" * 64,
        "board_archive_sha256": "2" * 64,
        "counterfactual_oracle_id": spec["oracle_id"],
        "engineering_nonadmissible": True,
        "fanout_contract": fanout,
        "fanout_contract_sha256": fanout["fanout_contract_sha256"],
        "format": O.FORMAT,
        "max_inflight": 1,
        "oracle_worker_spec": spec,
        "oracle_worker_spec_sha256": spec["worker_spec_sha256"],
        "provider_manifest_sha256": spec["provider_manifest"]["manifest_sha256"],
        "rejection_contract": rejection,
        "rejection_contract_sha256": rejection["rejection_contract_sha256"],
        "source_code_sha256": O._source_hashes(),
        "source_compaction_content_root_sha256": "3" * 64,
        "source_compaction_contract_sha256": "4" * 64,
        "source_compaction_manifest_sha256": "5" * 64,
        "source_compaction_progress_sha256": "6" * 64,
        "source_interval_entry_root_sha256": "7" * 64,
        "source_sequence_start": 0,
        "source_sequence_stop": stop,
        "topology": {
            "affinity": sorted(O.os.sched_getaffinity(0)),
            "affinity_logical_cpus": len(O.os.sched_getaffinity(0)),
            "available_worker_cpus": len(O.os.sched_getaffinity(0)),
            "reserved_cpus": 0,
            "workers": 1,
        },
        "version": O.VERSION,
    }
    return {
        **descriptor,
        "contract_sha256": CF.sha256_bytes(CF.canonical_json(descriptor)),
    }


def test_profile_worker_reconciles_provider_rejections_and_payload():
    result = _profile_result()
    statistics = result.certification_statistics
    assert statistics["attempted_certificates"] == 6
    assert sum(result.qualification_counts.values()) == 6
    assert statistics["unsupported_certificates"] == result.qualification_counts[
        "unsupported_certificates"
    ]
    assert (
        statistics["valid_certificates"]
        + statistics["unsupported_certificates"]
        + statistics["rejected_negative_certificates"]
        + statistics["transition_budget_exhausted_certificates"]
        == 6
    )
    assert CF.SHA256_RE.fullmatch(result.certificate_payload_sha256)


def test_profile_adopts_manifest_ahead_crash_and_noop_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    root = tmp_path / "profile"
    contract = _contract()
    result = _profile_result()
    source_entry = {"archive": {"sha256": "8" * 64}, "sequence": 0}
    original = CF.write_json_atomic
    with O.ProfileWriter(root, contract, resume=False) as writer:
        writer.append(source_entry, (result,), 1.0)

        def fail_complete_progress(path, value, *, replace=True):
            if Path(path).name == O.PROGRESS_FILE and value.get("complete") is True:
                raise RuntimeError("injected after manifest")
            return original(path, value, replace=replace)

        monkeypatch.setattr(CF, "write_json_atomic", fail_complete_progress)
        with pytest.raises(RuntimeError, match="after manifest"):
            writer.complete()
    monkeypatch.setattr(CF, "write_json_atomic", original)
    with O.ProfileWriter(root, contract, resume=True) as writer:
        assert writer.progress["complete"] is True
        manifest = writer.complete()
    before = (root / O.PROGRESS_FILE).read_bytes()
    with O.ProfileWriter(root, contract, resume=True) as writer:
        assert writer.complete() == manifest
    assert (root / O.PROGRESS_FILE).read_bytes() == before


def test_profile_resume_rejects_rehashed_counter_tamper(tmp_path: Path):
    root = tmp_path / "profile"
    contract = _contract(stop=2)
    result = _profile_result()
    with O.ProfileWriter(root, contract, resume=False) as writer:
        writer.append(
            {"archive": {"sha256": "8" * 64}, "sequence": 0},
            (result,),
            1.0,
        )
    progress = CF.load_json(root / O.PROGRESS_FILE)
    changed = copy.deepcopy(progress)
    changed["entries"][0]["delta"]["certificate_valid"] += 1
    descriptor = {
        name: value
        for name, value in changed["entries"][0].items()
        if name != "entry_sha256"
    }
    changed["entries"][0]["entry_sha256"] = CF.sha256_bytes(
        O.ENTRY_DOMAIN + CF.canonical_json(descriptor)
    )
    changed["aggregate"]["certificate_valid"] += 1
    CF.write_json_atomic(root / O.PROGRESS_FILE, changed)
    with pytest.raises(O.OracleProfileError, match="counters do not reconcile"):
        O.ProfileWriter(root, contract, resume=True)
