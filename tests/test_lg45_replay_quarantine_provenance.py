"""Focused fail-closed tests for replay-quarantine provenance candidates."""

from __future__ import annotations

import copy
import hashlib

import pytest

from training.lg45 import replay_quarantine_provenance as P


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _attestation(source: str, name: str, index: int) -> dict:
    digest = _digest(f"{source}-payload-{index}")
    return {
        "compression": "gzip" if source == "sprint" else "none",
        "name": name,
        "payload_bytes": 100 + index,
        "payload_sha256": digest,
        "source": source,
        "stored_bytes": 50 + index,
        "stored_file_sha256": _digest(f"{source}-stored-{index}"),
    }


def test_live_mapping_recovers_exact_official_url_and_identity():
    catalog = {
        "matches": [
            {
                "a_name": "ResBot",
                "b_name": "Opponent",
                "created_at": "2026-08-13T00:00:00.000Z",
                "id": "205694",
                "replay": "/api/leaderboard?replay=205694",
            }
        ]
    }
    attestations = {"205694.json": _attestation("live", "205694.json", 0)}
    rows = P._live_url_map(catalog, attestations, source_directory=None)
    assert rows[0]["alias"] == "205694.json"
    assert rows[0]["replay_url"] == "https://www.generals.bot/api/leaderboard?replay=205694"
    assert rows[0]["payload_sha256"] == attestations["205694.json"]["payload_sha256"]


def test_live_mapping_rejects_catalog_alias_divergence():
    catalog = {
        "matches": [
            {
                "a_name": "ResBot",
                "b_name": "Opponent",
                "created_at": "2026-08-13T00:00:00.000Z",
                "id": "205694",
                "replay": "/api/leaderboard?replay=other",
            }
        ]
    }
    attestations = {"205694.json": _attestation("live", "205694.json", 0)}
    with pytest.raises(P.ReplayProvenanceError, match="replay path mismatch"):
        P._live_url_map(catalog, attestations, source_directory=None)


def test_sprint_mapping_preserves_script_selection_index_filename():
    matches = [{"p0_name": "A", "p1_name": "B"} for _ in range(P.EXPECTED_SPRINT_MATCH_COUNT)]
    matches[17] = {
        "p0_name": "ResBot",
        "p1_name": "Kubic",
        "pair": "resbot|kubic",
        "replay_gz": f"https://{P.EXPECTED_SPRINT_BLOB_HOST}/sprint-replays/resbot%7Ckubic/123-0.json.gz",
        "seed": 123,
        "stage": "final",
    }
    catalog = {
        "generated_at": "2026-08-10T13:02:28.796Z",
        "matches": matches,
        "replays": {
            "count": P.EXPECTED_SPRINT_MATCH_COUNT,
            "encoding": "gzip",
            "prefix": "sprint-replays",
            "store": "blob",
        },
        "schema": P.EXPECTED_SPRINT_SCHEMA,
        "tourney_id": P.EXPECTED_SPRINT_EVENT_ID,
    }
    attestations = {"final-0000.json.gz": _attestation("sprint", "final-0000.json.gz", 0)}
    rows, event = P._sprint_url_map(catalog, attestations, source_directory=None)
    assert rows[0]["alias"] == "final-0000.json.gz"
    assert rows[0]["catalog_index"] == 17
    assert rows[0]["selection_index"] == 0
    assert event["event_id"] == "sprint-2026-08-08"


def _report() -> dict:
    live = [
        {
            "alias": f"{200000 + index}.json",
            "payload_sha256": _digest(f"live-{index}"),
            "replay_url": f"https://www.generals.bot/api/leaderboard?replay={200000 + index}",
            "source": "live",
        }
        for index in range(P.EXPECTED_ALIAS_COUNTS["live"])
    ]
    sprint = [
        {
            "alias": f"final-{index:04d}.json.gz",
            "payload_sha256": _digest(f"sprint-{index % P.EXPECTED_UNIQUE_PAYLOAD_COUNTS['sprint']}"),
            "replay_url": f"https://{P.EXPECTED_SPRINT_BLOB_HOST}/sprint-replays/x/{index}.json.gz",
            "source": "sprint",
        }
        for index in range(P.EXPECTED_ALIAS_COUNTS["sprint"])
    ]
    sources = [
        {"source": "live", "url_map_entries": live, "url_map_root_sha256": P._url_map_root("live", live)},
        {"source": "sprint", "url_map_entries": sprint, "url_map_root_sha256": P._url_map_root("sprint", sprint)},
    ]
    descriptor = {
        "authorization": {
            "explicit_replay_training_grant_located": False,
            "remaining_user_attestation_requirements": P._attestation_requirements(),
            "repository_mit_scope_inference": "Software MIT does not authenticate replay rights.",
            "status": "blocked",
            "training_eligible": False,
        },
        "candidate_only": True,
        "curation_manifest": {
            "file_sha256": "0" * 64,
            "manifest_sha256": "1" * 64,
            "unchanged_by_provenance_audit": True,
        },
        "format": P.FORMAT,
        "mode": P.MODE,
        "no_downloads_or_external_mutations_performed": True,
        "origin_authenticated": False,
        "public_access_inferred_as_authorization": False,
        "quarantine": {
            "alias_count": P.EXPECTED_QUARANTINE_ALIAS_COUNT,
            "unique_payload_count": P.EXPECTED_QUARANTINE_UNIQUE_PAYLOAD_COUNT,
        },
        "rights_authenticated": False,
        "source_network_claim_made": False,
        "sources": sources,
        "training_corpus_admitted": False,
        "training_use_authorized": False,
        "version": P.VERSION,
    }
    return P.bind_report(descriptor)


def test_report_is_digest_bound_and_permanently_non_authorizing():
    report = P.validate_report(_report())
    ids = {row["id"] for row in report["authorization"]["remaining_user_attestation_requirements"]}
    assert {"organizer_replay_grant", "both_seats_participant_coverage", "server_origin_authentication"} <= ids
    assert report["training_use_authorized"] is False
    assert report["origin_authenticated"] is False
    assert report["rights_authenticated"] is False

    promoted = {key: value for key, value in report.items() if key != "report_sha256"}
    promoted["training_use_authorized"] = True
    with pytest.raises(P.ReplayProvenanceError, match="training_use_authorized"):
        P.validate_report(P.bind_report(promoted))


def test_resealed_url_mapping_tamper_fails_closed():
    report = _report()
    descriptor = {key: copy.deepcopy(value) for key, value in report.items() if key != "report_sha256"}
    descriptor["sources"][0]["url_map_entries"][0]["replay_url"] += "&tampered=1"
    with pytest.raises(P.ReplayProvenanceError, match="URL-map root mismatch"):
        P.validate_report(P.bind_report(descriptor))
