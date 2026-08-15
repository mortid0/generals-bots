"""Focused fail-closed tests for external replay candidate curation."""

from __future__ import annotations

import json
from pathlib import Path
from unittest import mock

import pytest

from tests.test_lg45_replay_discovery import _replay
from training.lg45 import corpus_format as CF
from training.lg45 import replay_discovery as D
from training.lg45 import replay_quarantine_curation as C


class _InlinePool:
    def __init__(self, *, max_workers, mp_context):
        assert max_workers == 1
        assert mp_context.get_start_method() == "spawn"

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def map(self, function, tasks, chunksize):
        return map(function, tasks)


def _ambiguous_replay() -> dict:
    replay = _replay()
    replay["ticks"] = replay["ticks"][:2]
    replay["total_ticks"] = 1
    for tick in replay["ticks"]:
        tick["owners"][1][2] = 0
        tick["owners"][1][3] = 0
    replay["ticks"][0]["armies"][1][2] = 2
    replay["ticks"][0]["armies"][1][3] = 1
    replay["ticks"][1]["armies"][1][2] = 1
    replay["ticks"][1]["armies"][1][3] = 2
    return replay


def _quarantine(tmp_path: Path, replay: dict | None = None) -> Path:
    source = tmp_path / "external-source"
    source.mkdir()
    (source / "candidate.json").write_bytes(
        D.canonical_json(replay if replay is not None else _ambiguous_replay())
    )
    sources = [D.Source("external-alias", source)]
    with mock.patch.object(D.concurrent.futures, "ProcessPoolExecutor", _InlinePool):
        index, _ = D.discover(sources, workers=1)
    quarantine = tmp_path / "quarantine"
    D.preserve_quarantine(index, sources, quarantine)
    return quarantine


def _heldout(tmp_path: Path, digest: str) -> tuple[Path, str]:
    path = tmp_path / f"heldout-{digest[:8]}.json"
    CF.write_json_atomic(path, {"board_digests": [digest]}, replace=False)
    return path, CF.board_digest_root([digest])


def _reseal_file(quarantine: Path, relative: str, value: dict) -> None:
    payload = CF.canonical_json(value) + b"\n"
    (quarantine / relative).write_bytes(payload)
    manifest = json.loads((quarantine / "MANIFEST.json").read_bytes())
    for entry in manifest["files"]:
        if entry["path"] == relative:
            entry["bytes"] = len(payload)
            entry["sha256"] = CF.sha256_bytes(payload)
            break
    else:
        raise AssertionError(f"missing manifest file: {relative}")
    if relative == "action_attestations.json":
        manifest["roots"]["action_attestations_sha256"] = CF.sha256_bytes(
            CF.canonical_json(value["entries"])
        )
    manifest["roots"]["artifact_file_inventory_sha256"] = CF.sha256_bytes(
        CF.canonical_json(manifest["files"])
    )
    (quarantine / "MANIFEST.json").write_bytes(
        CF.canonical_json(manifest) + b"\n"
    )


def _curate(
    quarantine: Path,
    heldout: Path,
    heldout_root: str,
) -> dict:
    return C.curate_quarantine(
        quarantine,
        heldout_manifests=[heldout],
        workers=1,
        expected_heldout_count=1,
        expected_heldout_root=heldout_root,
        expected_heldout_source_count=1,
    )


def test_dry_manifest_carries_exact_mask_and_separates_row_definitions(tmp_path):
    quarantine = _quarantine(tmp_path)
    heldout, heldout_root = _heldout(tmp_path, "f" * 64)

    manifest = _curate(quarantine, heldout, heldout_root)

    assert C.validate_manifest(manifest) == manifest
    assert manifest["candidate_only"] is True
    assert manifest["origin_authenticated"] is False
    assert manifest["rights_authenticated"] is False
    assert manifest["training_use_authorized"] is False
    assert manifest["training_corpus_admitted"] is False
    assert manifest["source_network_claim_made"] is False
    assert manifest["counts"]["quarantine_unique_payloads"] == 1
    assert manifest["counts"]["diagnostic_candidate_payloads"] == 1
    assert manifest["counts"]["transition_seat_rows"] == 2
    assert manifest["counts"]["action_candidate_rows"] == 2
    assert manifest["counts"]["seat_observation_rows"] == 4
    assert manifest["counts"]["ambiguous_action_rows"] == 1
    assert manifest["counts"]["unambiguous_action_rows"] == 1
    entry = manifest["entries"][0]
    source_action = json.loads(
        (quarantine / "action_attestations.json").read_bytes()
    )["entries"][0]
    assert entry["action_attestation"] == source_action
    assert entry["action_attestation"]["ambiguity_seat_mask_rle"] == [[0, 1, 1]]
    assert manifest["integrity"]["missing_or_ambiguous_actions_inferred"] is False
    assert manifest["eligibility"]["behavioral_cloning"]["training_eligible"] is False

    destination = tmp_path / "dry-manifest.json"
    file_sha = C.write_manifest_atomic(destination, manifest)
    assert file_sha == CF.file_sha256(destination)
    with pytest.raises(C.ReplayCurationError, match="already exists"):
        C.write_manifest_atomic(destination, manifest)


def test_heldout_overlap_is_excluded_not_selected(tmp_path):
    replay = _ambiguous_replay()
    quarantine = _quarantine(tmp_path, replay)
    parsed = D.validate_replay(replay)
    digest = CF.canonical_board_sha256(
        parsed.mountains, parsed.generals, (parsed.height, parsed.width)
    )
    heldout, heldout_root = _heldout(tmp_path, digest)

    manifest = _curate(quarantine, heldout, heldout_root)

    assert manifest["counts"]["exact_rule_compatible_unique_payloads"] == 1
    assert manifest["counts"]["heldout_overlap_excluded_payloads"] == 1
    assert manifest["counts"]["diagnostic_candidate_payloads"] == 0
    assert manifest["heldout_exclusion"]["overlap_selected_payloads"] == 0
    assert manifest["entries"] == []


def test_consistently_resealed_forged_ambiguity_mask_is_rejected(tmp_path):
    quarantine = _quarantine(tmp_path)
    heldout, heldout_root = _heldout(tmp_path, "f" * 64)
    actions = json.loads((quarantine / "action_attestations.json").read_bytes())
    actions["entries"][0]["ambiguity_seat_mask_rle"] = []
    actions["entries"][0]["ambiguous_actor_actions"] = 0
    actions["entry_root_sha256"] = CF.sha256_bytes(
        CF.canonical_json(actions["entries"])
    )
    _reseal_file(quarantine, "action_attestations.json", actions)
    assert D.verify_quarantine(quarantine)["unique_payloads"] == 1

    with pytest.raises(C.ReplayCurationError, match="deep action/mask attestation mismatch"):
        _curate(quarantine, heldout, heldout_root)


def test_provenance_promotion_is_rejected_even_when_resealed(tmp_path):
    quarantine = _quarantine(tmp_path)
    heldout, heldout_root = _heldout(tmp_path, "f" * 64)
    status = json.loads((quarantine / "STATUS.json").read_bytes())
    status["origin_authenticated"] = True
    _reseal_file(quarantine, "STATUS.json", status)
    assert D.verify_quarantine(quarantine)["unique_payloads"] == 1

    with pytest.raises(C.ReplayCurationError, match="origin_authenticated"):
        _curate(quarantine, heldout, heldout_root)


def test_full_heldout_contract_fails_closed_on_partial_union(tmp_path):
    quarantine = _quarantine(tmp_path)
    heldout, _ = _heldout(tmp_path, "f" * 64)

    with pytest.raises(C.ReplayCurationError, match="heldout union count mismatch"):
        C.curate_quarantine(
            quarantine,
            heldout_manifests=[heldout],
            workers=1,
        )


def test_non_exact_rule_payload_is_diagnostic_excluded(tmp_path):
    replay = _ambiguous_replay()
    replay["castles"] = [[2, 2]]
    quarantine = _quarantine(tmp_path, replay)
    heldout, heldout_root = _heldout(tmp_path, "f" * 64)

    manifest = _curate(quarantine, heldout, heldout_root)

    assert manifest["counts"]["quarantine_unique_payloads"] == 1
    assert manifest["counts"]["non_exact_excluded_payloads"] == 1
    assert manifest["counts"]["exact_rule_compatible_unique_payloads"] == 0
    assert manifest["entries"] == []


def test_digest_or_blocker_tampering_invalidates_dry_manifest(tmp_path):
    quarantine = _quarantine(tmp_path)
    heldout, heldout_root = _heldout(tmp_path, "f" * 64)
    manifest = _curate(quarantine, heldout, heldout_root)

    forged = dict(manifest)
    forged["training_use_authorized"] = True
    with pytest.raises(C.ReplayCurationError, match="training_use_authorized"):
        C.validate_manifest(forged)
    forged = dict(manifest)
    forged["counts"] = {**manifest["counts"], "diagnostic_candidate_payloads": 9}
    with pytest.raises(C.ReplayCurationError, match="digest mismatch"):
        C.validate_manifest(forged)
