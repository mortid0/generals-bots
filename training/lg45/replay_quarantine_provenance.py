"""Fail-closed provenance candidates for the external replay quarantine.

This module performs no network access.  It binds locally preserved acquisition
evidence to exact replay URLs and records a manually reviewed set of first-party
web citations.  Neither byte identity nor public accessibility is treated as a
license, origin authentication, or authorization for model training.
"""

from __future__ import annotations

from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
from typing import Any, Mapping, Sequence
from urllib.parse import urlparse

from training.lg45 import corpus_format as CF
from training.lg45 import replay_quarantine_curation as C


FORMAT = "generals-bots.lg45-replay-quarantine-provenance-candidate"
VERSION = 1
DOMAIN = b"generals-bots-lg45-replay-quarantine-provenance-candidate-v1\0"
URL_MAP_DOMAIN = b"generals-bots-lg45-replay-source-url-map-v1\0"
MODE = "candidate-only-no-authorization"

LIVE_CATALOG_URL = (
    "https://www.generals.bot/api/leaderboard?matches=1&player=ResBot"
)
SPRINT_CATALOG_URL = "https://www.generals.bot/assets/sprint-2026-08-08.json"
OFFICIAL_REPOSITORY_URL = "https://github.com/strakam/generals-bots"
OFFICIAL_LICENSE_URL = (
    "https://github.com/strakam/generals-bots/blob/master/LICENSE"
)
SPRINT_EVENT_URL = "https://www.generals.bot/sprint"

EXPECTED_ACQUISITION_SCRIPT_SHA256 = (
    "a12b7807fbbe0a818280b07c470e2b9728495b230e10563ecef0b205854ec77e"
)
EXPECTED_LIVE_CATALOG_SHA256 = (
    "b7e8a6345a2154170b3382d66ac3b4f3ef099604c052a2737b58dd8d859b729b"
)
EXPECTED_SPRINT_CATALOG_SHA256 = (
    "3754431e2c043291d735f099f41ba3928abfce856d6445c04f44058676565c8e"
)
EXPECTED_SESSION_SHA256 = (
    "773ca45d8177f5e6359c6fee60f4e416c0d33f137fc809c6f82831244b187c61"
)

LIVE_CATALOG_COMMAND = (
    "curl -sS --max-time 30 -o /tmp/resbot_matches.json "
    "'https://www.generals.bot/api/leaderboard?matches=1&player=ResBot'"
)
SPRINT_CATALOG_COMMAND = (
    "curl -sS --max-time 60 -o /tmp/sprint-2026-08-08.json "
    "https://www.generals.bot/assets/sprint-2026-08-08.json"
)
SCRIPT_CREATION_MARKER = "Add File: /tmp/fetch_resbot_replays.py"

EXPECTED_ALIAS_COUNTS = {"live": 348, "sprint": 340}
EXPECTED_UNIQUE_PAYLOAD_COUNTS = {"live": 348, "sprint": 290}
EXPECTED_QUARANTINE_ALIAS_COUNT = 688
EXPECTED_QUARANTINE_UNIQUE_PAYLOAD_COUNT = 638
EXPECTED_SPRINT_MATCH_COUNT = 1_650
EXPECTED_SPRINT_EVENT_ID = "sprint-2026-08-08"
EXPECTED_SPRINT_SCHEMA = "sprint-results/1"
EXPECTED_SPRINT_BLOB_HOST = "vw73zsxrbe113bh0.public.blob.vercel-storage.com"

FALSE_FIELDS = (
    "origin_authenticated",
    "rights_authenticated",
    "training_use_authorized",
    "training_corpus_admitted",
    "source_network_claim_made",
)


class ReplayProvenanceError(RuntimeError):
    """Local evidence cannot support the requested provenance candidate."""


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha(value: Any, name: str) -> str:
    if not isinstance(value, str) or CF.SHA256_RE.fullmatch(value) is None:
        raise ReplayProvenanceError(f"{name} is not a lowercase SHA-256")
    return value


def _integer(value: Any, name: str, *, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ReplayProvenanceError(f"{name} must be an integer >= {minimum}")
    return value


def _read_regular(path: Path, name: str) -> bytes:
    if path.is_symlink() or not path.is_file():
        raise ReplayProvenanceError(f"{name} is missing, not regular, or a symlink")
    try:
        return path.read_bytes()
    except OSError as error:
        raise ReplayProvenanceError(f"cannot read {name}: {error}") from error


def _read_json(path: Path, name: str) -> tuple[Any, bytes]:
    payload = _read_regular(path, name)
    try:
        return json.loads(payload), payload
    except (UnicodeError, json.JSONDecodeError) as error:
        raise ReplayProvenanceError(f"{name} is not valid JSON") from error


def _descriptor(path: Path, payload: bytes) -> dict[str, Any]:
    return {
        "bytes": len(payload),
        "path": os.fspath(path.resolve()),
        "sha256": _sha256(payload),
    }


def _expect_file(
    path: Path,
    name: str,
    expected_sha256: str,
) -> tuple[bytes, dict[str, Any]]:
    payload = _read_regular(path, name)
    descriptor = _descriptor(path, payload)
    if descriptor["sha256"] != expected_sha256:
        raise ReplayProvenanceError(
            f"{name} SHA-256 mismatch: {descriptor['sha256']} != {expected_sha256}"
        )
    return payload, descriptor


def _source_entries(authenticated: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    source_document = authenticated["documents"]["source_directory_attestations.json"]
    for source in source_document["sources"]:
        name = source["name"]
        if name in result:
            raise ReplayProvenanceError("duplicate quarantine source name")
        result[name] = {entry["name"]: dict(entry) for entry in source["entries"]}
        if len(result[name]) != len(source["entries"]):
            raise ReplayProvenanceError("duplicate quarantine source alias")
    if set(result) != {"live", "sprint"}:
        raise ReplayProvenanceError("quarantine source set is not exactly live+sprint")
    return result


def _verify_local_source_file(
    directory: Path,
    name: str,
    attestation: Mapping[str, Any],
) -> None:
    if directory.is_symlink() or not directory.is_dir():
        raise ReplayProvenanceError("acquisition source directory is unavailable or unsafe")
    target = directory / name
    payload = _read_regular(target, f"acquired source file {name}")
    if len(payload) != _integer(attestation.get("stored_bytes"), "stored bytes", minimum=1):
        raise ReplayProvenanceError(f"acquired source file size mismatch: {name}")
    if _sha256(payload) != _sha(attestation.get("stored_file_sha256"), "stored file SHA-256"):
        raise ReplayProvenanceError(f"acquired source file digest mismatch: {name}")


def _alias_common(
    source: str,
    name: str,
    attestation: Mapping[str, Any],
) -> dict[str, Any]:
    if attestation.get("source") != source or attestation.get("name") != name:
        raise ReplayProvenanceError("quarantine source attestation identity mismatch")
    return {
        "alias": name,
        "compression": attestation["compression"],
        "payload_bytes": _integer(attestation["payload_bytes"], "payload bytes", minimum=1),
        "payload_sha256": _sha(attestation["payload_sha256"], "payload SHA-256"),
        "source": source,
        "stored_bytes": _integer(attestation["stored_bytes"], "stored bytes", minimum=1),
        "stored_file_sha256": _sha(
            attestation["stored_file_sha256"], "stored file SHA-256"
        ),
    }


def _live_url_map(
    catalog: Any,
    attestations: Mapping[str, Mapping[str, Any]],
    *,
    source_directory: Path | None,
) -> list[dict[str, Any]]:
    if not isinstance(catalog, dict) or set(catalog) != {"matches"}:
        raise ReplayProvenanceError("live catalog schema mismatch")
    matches = catalog["matches"]
    if not isinstance(matches, list):
        raise ReplayProvenanceError("live catalog matches are invalid")
    rows: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for catalog_index, match in enumerate(matches):
        if not isinstance(match, dict):
            raise ReplayProvenanceError("live match is not an object")
        match_id = match.get("id")
        if not isinstance(match_id, str) or re.fullmatch(r"[0-9]+", match_id) is None:
            raise ReplayProvenanceError("live match ID is invalid")
        if match_id in seen_ids:
            raise ReplayProvenanceError("live catalog has duplicate match IDs")
        seen_ids.add(match_id)
        name = f"{match_id}.json"
        expected_replay = f"/api/leaderboard?replay={match_id}"
        if match.get("replay") != expected_replay:
            raise ReplayProvenanceError(f"live replay path mismatch for {match_id}")
        if "ResBot" not in (match.get("a_name"), match.get("b_name")):
            raise ReplayProvenanceError(f"live catalog row does not include ResBot: {match_id}")
        attestation = attestations.get(name)
        if attestation is None:
            raise ReplayProvenanceError(f"live catalog alias missing from quarantine: {name}")
        if source_directory is not None:
            _verify_local_source_file(source_directory, name, attestation)
        rows.append(
            {
                **_alias_common("live", name, attestation),
                "catalog_index": catalog_index,
                "created_at": match.get("created_at"),
                "event": "live leaderboard match archive",
                "match_id": match_id,
                "players": [match.get("a_name"), match.get("b_name")],
                "replay_url": "https://www.generals.bot" + expected_replay,
            }
        )
    if set(attestations) != {row["alias"] for row in rows}:
        raise ReplayProvenanceError("live catalog and quarantine alias sets differ")
    return sorted(rows, key=lambda row: row["alias"])


def _sprint_url_map(
    catalog: Any,
    attestations: Mapping[str, Mapping[str, Any]],
    *,
    source_directory: Path | None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if not isinstance(catalog, dict):
        raise ReplayProvenanceError("Sprint catalog is not an object")
    if catalog.get("schema") != EXPECTED_SPRINT_SCHEMA:
        raise ReplayProvenanceError("Sprint catalog schema mismatch")
    if catalog.get("tourney_id") != EXPECTED_SPRINT_EVENT_ID:
        raise ReplayProvenanceError("Sprint event ID mismatch")
    matches = catalog.get("matches")
    if not isinstance(matches, list) or len(matches) != EXPECTED_SPRINT_MATCH_COUNT:
        raise ReplayProvenanceError("Sprint match inventory mismatch")
    replay_storage = catalog.get("replays")
    if replay_storage != {
        "store": "blob",
        "prefix": "sprint-replays",
        "encoding": "gzip",
        "count": EXPECTED_SPRINT_MATCH_COUNT,
    }:
        raise ReplayProvenanceError("Sprint replay-storage descriptor mismatch")
    selected = [
        (match_index, match)
        for match_index, match in enumerate(matches)
        if isinstance(match, dict)
        and (match.get("p0_name") == "ResBot" or match.get("p1_name") == "ResBot")
    ]
    rows: list[dict[str, Any]] = []
    for selection_index, (match_index, match) in enumerate(selected):
        replay_url = match.get("replay_gz") or match.get("replay")
        if not isinstance(replay_url, str) or not replay_url:
            raise ReplayProvenanceError("Sprint ResBot match has no replay URL")
        parsed = urlparse(replay_url)
        if (
            parsed.scheme != "https"
            or parsed.hostname != EXPECTED_SPRINT_BLOB_HOST
            or not parsed.path.startswith("/sprint-replays/")
            or not parsed.path.endswith(".json.gz")
        ):
            raise ReplayProvenanceError("Sprint replay URL is outside the frozen blob layout")
        stage = match.get("stage")
        if stage not in ("final", "qualifier"):
            raise ReplayProvenanceError("Sprint ResBot match has an unknown stage")
        name = f"{stage}-{selection_index:04d}.json.gz"
        attestation = attestations.get(name)
        if attestation is None:
            raise ReplayProvenanceError(f"Sprint alias missing from quarantine: {name}")
        if source_directory is not None:
            _verify_local_source_file(source_directory, name, attestation)
        rows.append(
            {
                **_alias_common("sprint", name, attestation),
                "catalog_index": match_index,
                "event": EXPECTED_SPRINT_EVENT_ID,
                "pair": match.get("pair"),
                "players": [match.get("p0_name"), match.get("p1_name")],
                "replay_url": replay_url,
                "seed": match.get("seed"),
                "selection_index": selection_index,
                "stage": stage,
            }
        )
    if set(attestations) != {row["alias"] for row in rows}:
        raise ReplayProvenanceError("Sprint catalog and quarantine alias sets differ")
    event = {
        "catalog_generated_at": catalog.get("generated_at"),
        "catalog_match_count": len(matches),
        "event_id": EXPECTED_SPRINT_EVENT_ID,
        "replay_storage": replay_storage,
        "selected_resbot_matches": len(rows),
        "stage_counts": [
            {"count": count, "stage": stage}
            for stage, count in sorted(Counter(row["stage"] for row in rows).items())
        ],
    }
    return sorted(rows, key=lambda row: row["alias"]), event


def _url_map_root(source: str, entries: Sequence[Mapping[str, Any]]) -> str:
    return CF.sha256_bytes(URL_MAP_DOMAIN + source.encode("utf-8") + b"\0" + CF.canonical_json(list(entries)))


def _authoritative_web_review() -> list[dict[str, Any]]:
    accessed = "2026-08-14"
    return [
        {
            "accessed_date": accessed,
            "claim": "The competition is presented by Equilibre and UFAL and includes an August 8 Sprint.",
            "kind": "first-party competition identity",
            "title": "Generals Competition",
            "url": "https://www.generals.bot/",
        },
        {
            "accessed_date": accessed,
            "claim": "The official docs link strakam/generals-bots and describe its training interface and competition ruleset.",
            "kind": "first-party documentation",
            "title": "Docs — Generals Competition",
            "url": "https://www.generals.bot/docs",
        },
        {
            "accessed_date": accessed,
            "claim": "The page defines the exact competition gameplay and match constraints, but supplies no replay-data reuse grant.",
            "kind": "first-party rules",
            "title": "Game rules — Generals Competition",
            "url": "https://www.generals.bot/rules",
        },
        {
            "accessed_date": accessed,
            "claim": "The page identifies archived Sprint checkpoints played head-to-head on the same maps from both sides.",
            "kind": "first-party event",
            "title": "Sprint Tournament — Generals Competition",
            "url": SPRINT_EVENT_URL,
        },
        {
            "accessed_date": accessed,
            "claim": "The official repository linked by the competition docs provides the competition engine and training software.",
            "kind": "official source repository",
            "title": "strakam/generals-bots",
            "url": OFFICIAL_REPOSITORY_URL,
        },
        {
            "accessed_date": accessed,
            "claim": "The repository license is MIT and expressly describes its subject as software and associated documentation files.",
            "kind": "official repository license",
            "title": "generals-bots/LICENSE",
            "url": OFFICIAL_LICENSE_URL,
        },
        {
            "accessed_date": accessed,
            "claim": "The public registration flow displayed no replay-data or ML-training license in the reviewed page content.",
            "kind": "first-party account flow reviewed for displayed terms",
            "title": "Create account — Generals Competition",
            "url": "https://www.generals.bot/register",
        },
    ]


def _attestation_requirements() -> list[dict[str, Any]]:
    return [
        {
            "id": "organizer_replay_grant",
            "required_evidence": (
                "An organizer-issued agreement or archived terms version, identified by URL/version/effective date and retained as immutable evidence, explicitly permitting replay retention, analysis, and ML/model training for these exact catalog or payload hashes."
            ),
        },
        {
            "id": "both_seats_participant_coverage",
            "required_evidence": (
                "Confirmation that the organizer grant covers action/state traces contributed by both seats and every represented participant; otherwise permission from ResBot's controller and each opponent controller. ResBot-only authority is insufficient."
            ),
        },
        {
            "id": "intended_use_scope",
            "required_evidence": (
                "A scope statement covering internal competition training and derivative model weights, plus separate permission for any replay redistribution, model publication, or commercial use that is intended."
            ),
        },
        {
            "id": "attester_identity_and_authority",
            "required_evidence": (
                "Attester name, legal entity, role, date, contact, and the basis on which the attester can bind the organizer, training operator, and any participant whose separate permission is relied upon."
            ),
        },
        {
            "id": "server_origin_authentication",
            "required_evidence": (
                "Organizer-issued signed checksums/catalogs or authenticated server records tying each local stored-file SHA-256 to its reported source URL. Local HTTPS fetch logs and post-fetch hashes alone do not authenticate server origin."
            ),
        },
        {
            "id": "terms_snapshot_and_conflicts",
            "required_evidence": (
                "The exact terms effective for the August 8–13, 2026 acquisition window, including any submission agreement or conflicting restriction not visible on the reviewed public pages."
            ),
        },
    ]


def bind_report(descriptor: Mapping[str, Any]) -> dict[str, Any]:
    if "report_sha256" in descriptor:
        raise ReplayProvenanceError("unsigned descriptor cannot contain report_sha256")
    normalized = dict(descriptor)
    digest = CF.sha256_bytes(DOMAIN + CF.canonical_json(normalized))
    return {**normalized, "report_sha256": digest}


def validate_report(value: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ReplayProvenanceError("provenance report must be a JSON object")
    report = dict(value)
    if (
        report.get("format") != FORMAT
        or report.get("version") != VERSION
        or report.get("mode") != MODE
    ):
        raise ReplayProvenanceError("provenance report identity mismatch")
    if report.get("candidate_only") is not True:
        raise ReplayProvenanceError("provenance report must remain candidate-only")
    for field in FALSE_FIELDS:
        if report.get(field) is not False:
            raise ReplayProvenanceError(f"{field} must remain explicitly false")
    if report.get("public_access_inferred_as_authorization") is not False:
        raise ReplayProvenanceError("public accessibility cannot imply authorization")
    authorization = report.get("authorization")
    if not isinstance(authorization, dict):
        raise ReplayProvenanceError("authorization section is missing")
    if authorization.get("status") != "blocked" or authorization.get("training_eligible") is not False:
        raise ReplayProvenanceError("authorization status must remain blocked")
    if authorization.get("explicit_replay_training_grant_located") is not False:
        raise ReplayProvenanceError("report cannot claim a replay training grant")
    requirements = authorization.get("remaining_user_attestation_requirements")
    required_ids = {row["id"] for row in _attestation_requirements()}
    if not isinstance(requirements, list) or {
        row.get("id") for row in requirements if isinstance(row, dict)
    } != required_ids:
        raise ReplayProvenanceError("remaining attestation requirements are incomplete")
    sources = report.get("sources")
    if not isinstance(sources, list) or {row.get("source") for row in sources if isinstance(row, dict)} != {"live", "sprint"}:
        raise ReplayProvenanceError("source provenance set is incomplete")
    all_aliases: list[dict[str, Any]] = []
    seen_aliases: set[tuple[str, str]] = set()
    for source in sources:
        entries = source.get("url_map_entries")
        if not isinstance(entries, list) or not entries:
            raise ReplayProvenanceError("source URL map is empty")
        source_name = source["source"]
        if len(entries) != EXPECTED_ALIAS_COUNTS[source_name]:
            raise ReplayProvenanceError("source URL-map alias count mismatch")
        payloads: set[str] = set()
        for entry in entries:
            if not isinstance(entry, dict) or entry.get("source") != source_name:
                raise ReplayProvenanceError("source URL-map entry identity mismatch")
            alias = entry.get("alias")
            if not isinstance(alias, str) or not alias:
                raise ReplayProvenanceError("source URL-map alias is invalid")
            key = (source_name, alias)
            if key in seen_aliases:
                raise ReplayProvenanceError("source URL-map alias is duplicated")
            seen_aliases.add(key)
            payloads.add(_sha(entry.get("payload_sha256"), "URL-map payload SHA-256"))
            replay_url = entry.get("replay_url")
            if not isinstance(replay_url, str) or not replay_url.startswith("https://"):
                raise ReplayProvenanceError("source replay URL is not HTTPS")
        if len(payloads) != EXPECTED_UNIQUE_PAYLOAD_COUNTS[source_name]:
            raise ReplayProvenanceError("source URL-map unique-payload count mismatch")
        if source.get("url_map_root_sha256") != _url_map_root(source["source"], entries):
            raise ReplayProvenanceError("source URL-map root mismatch")
        all_aliases.extend(entries)
    if len(all_aliases) != EXPECTED_QUARANTINE_ALIAS_COUNT:
        raise ReplayProvenanceError("provenance URL-map alias count mismatch")
    quarantine = report.get("quarantine")
    if not isinstance(quarantine, dict) or (
        quarantine.get("alias_count") != EXPECTED_QUARANTINE_ALIAS_COUNT
        or quarantine.get("unique_payload_count") != EXPECTED_QUARANTINE_UNIQUE_PAYLOAD_COUNT
    ):
        raise ReplayProvenanceError("quarantine count binding mismatch")
    curation = report.get("curation_manifest")
    if not isinstance(curation, dict) or curation.get("unchanged_by_provenance_audit") is not True:
        raise ReplayProvenanceError("curation immutability binding is missing")
    _sha(curation.get("file_sha256"), "curation file SHA-256")
    _sha(curation.get("manifest_sha256"), "curation manifest SHA-256")
    if report.get("no_downloads_or_external_mutations_performed") is not True:
        raise ReplayProvenanceError("provenance report must attest no external mutation")
    expected = _sha(report.get("report_sha256"), "provenance report SHA-256")
    descriptor = {key: item for key, item in report.items() if key != "report_sha256"}
    actual = CF.sha256_bytes(DOMAIN + CF.canonical_json(descriptor))
    if actual != expected:
        raise ReplayProvenanceError("provenance report digest mismatch")
    return report


def build_report(
    quarantine_root: str | os.PathLike[str],
    *,
    curation_manifest: str | os.PathLike[str],
    acquisition_script: str | os.PathLike[str],
    live_catalog: str | os.PathLike[str],
    sprint_catalog: str | os.PathLike[str],
    acquisition_session_log: str | os.PathLike[str],
    verify_local_source_bytes: bool = True,
) -> dict[str, Any]:
    """Build a deterministic, non-authorizing provenance candidate."""

    try:
        authenticated = C._authenticate_quarantine(Path(quarantine_root))
    except (OSError, ValueError, TypeError, C.ReplayCurationError) as error:
        raise ReplayProvenanceError(f"quarantine authentication failed: {error}") from error
    curation_value, curation_bytes = _read_json(Path(curation_manifest), "curation manifest")
    try:
        curation = C.validate_manifest(curation_value)
    except C.ReplayCurationError as error:
        raise ReplayProvenanceError(f"curation manifest is invalid: {error}") from error
    quarantine = curation.get("quarantine", {})
    if quarantine.get("manifest_file_sha256") != authenticated["verification"]["manifest_sha256"]:
        raise ReplayProvenanceError("curation and quarantine manifests are not the same snapshot")
    if (
        quarantine.get("source_directory_attestations_root_sha256")
        != authenticated["manifest"]["roots"]["source_directory_attestations_sha256"]
    ):
        raise ReplayProvenanceError("curation and quarantine source attestations differ")
    if curation.get("counts", {}).get("quarantine_source_aliases") != EXPECTED_QUARANTINE_ALIAS_COUNT:
        raise ReplayProvenanceError("curation quarantine alias count mismatch")
    if curation.get("counts", {}).get("quarantine_unique_payloads") != EXPECTED_QUARANTINE_UNIQUE_PAYLOAD_COUNT:
        raise ReplayProvenanceError("curation quarantine payload count mismatch")

    script_bytes, script_descriptor = _expect_file(
        Path(acquisition_script), "acquisition script", EXPECTED_ACQUISITION_SCRIPT_SHA256
    )
    live_bytes, live_descriptor = _expect_file(
        Path(live_catalog), "live catalog", EXPECTED_LIVE_CATALOG_SHA256
    )
    sprint_bytes, sprint_descriptor = _expect_file(
        Path(sprint_catalog), "Sprint catalog", EXPECTED_SPRINT_CATALOG_SHA256
    )
    session_bytes, session_descriptor = _expect_file(
        Path(acquisition_session_log),
        "acquisition session log",
        EXPECTED_SESSION_SHA256,
    )
    for marker in (LIVE_CATALOG_COMMAND, SPRINT_CATALOG_COMMAND, SCRIPT_CREATION_MARKER):
        if marker.encode("utf-8") not in session_bytes:
            raise ReplayProvenanceError(f"acquisition session lacks marker: {marker}")
    if b"https://www.generals.bot\" + m[\"replay\"]" not in script_bytes:
        raise ReplayProvenanceError("acquisition script no longer proves live URL construction")
    if b"m.get(\"replay_gz\") or m.get(\"replay\")" not in script_bytes:
        raise ReplayProvenanceError("acquisition script no longer proves Sprint URL selection")

    try:
        live_value = json.loads(live_bytes)
        sprint_value = json.loads(sprint_bytes)
    except (UnicodeError, json.JSONDecodeError) as error:
        raise ReplayProvenanceError("authenticated source catalog is invalid JSON") from error
    entries_by_source = _source_entries(authenticated)
    source_document = authenticated["documents"]["source_directory_attestations.json"]
    directories = {
        source["name"]: Path(source["directory"])
        for source in source_document["sources"]
    }
    live_rows = _live_url_map(
        live_value,
        entries_by_source["live"],
        source_directory=directories["live"] if verify_local_source_bytes else None,
    )
    sprint_rows, sprint_event = _sprint_url_map(
        sprint_value,
        entries_by_source["sprint"],
        source_directory=directories["sprint"] if verify_local_source_bytes else None,
    )
    for source, rows in (("live", live_rows), ("sprint", sprint_rows)):
        if len(rows) != EXPECTED_ALIAS_COUNTS[source]:
            raise ReplayProvenanceError(f"{source} alias count mismatch")
        if len({row["payload_sha256"] for row in rows}) != EXPECTED_UNIQUE_PAYLOAD_COUNTS[source]:
            raise ReplayProvenanceError(f"{source} unique-payload count mismatch")
    if not any(row["alias"] == "205694.json" for row in live_rows):
        raise ReplayProvenanceError("live provenance example 205694.json is missing")

    live_times = [row["created_at"] for row in live_rows]
    sources = [
        {
            "acquisition_method": {
                "catalog_fetch": LIVE_CATALOG_COMMAND,
                "payload_fetch": "serial urllib.request GET using ResBot-research/1.0; 90-second timeout; 0.35-second delay",
                "reconstruction_confidence": "high",
            },
            "alias_count": len(live_rows),
            "catalog_url": LIVE_CATALOG_URL,
            "event": {
                "created_at_max": max(live_times),
                "created_at_min": min(live_times),
                "description": "post-Sprint live leaderboard match archive containing ResBot",
            },
            "license_or_terms": {
                "applicable_replay_terms_identified": False,
                "conclusion": "No replay-data or ML-training grant was located in the reviewed first-party pages.",
                "public_access_is_not_authorization": True,
            },
            "official_repository_url": OFFICIAL_REPOSITORY_URL,
            "origin_candidate_confidence": "high-but-unsigned",
            "source": "live",
            "unique_payloads": len({row["payload_sha256"] for row in live_rows}),
            "url_map_entries": live_rows,
            "url_map_root_sha256": _url_map_root("live", live_rows),
        },
        {
            "acquisition_method": {
                "catalog_fetch": SPRINT_CATALOG_COMMAND,
                "payload_fetch": "serial urllib.request GET of replay_gz (falling back to replay) using ResBot-research/1.0; 90-second timeout; 0.35-second delay",
                "reconstruction_confidence": "high",
            },
            "alias_count": len(sprint_rows),
            "catalog_url": SPRINT_CATALOG_URL,
            "event": sprint_event,
            "event_url": SPRINT_EVENT_URL,
            "license_or_terms": {
                "applicable_replay_terms_identified": False,
                "conclusion": "No replay-data or ML-training grant was located in the reviewed first-party pages.",
                "public_access_is_not_authorization": True,
            },
            "official_repository_url": OFFICIAL_REPOSITORY_URL,
            "origin_candidate_confidence": "high-but-unsigned",
            "source": "sprint",
            "unique_payloads": len({row["payload_sha256"] for row in sprint_rows}),
            "url_map_entries": sprint_rows,
            "url_map_root_sha256": _url_map_root("sprint", sprint_rows),
        },
    ]
    report = bind_report(
        {
            "acquisition_evidence": {
                "catalogs": [live_descriptor, sprint_descriptor],
                "local_source_bytes_verified": verify_local_source_bytes,
                "no_http_response_archive_or_headers_preserved": True,
                "no_server_signature_present": True,
                "script": script_descriptor,
                "session_log": {
                    **session_descriptor,
                    "evidence_only": True,
                    "embedded_or_redistributed": False,
                    "matched_markers": [
                        "live catalog fetch command",
                        "Sprint catalog fetch command",
                        "acquisition script creation",
                    ],
                },
            },
            "authorization": {
                "explicit_replay_training_grant_located": False,
                "remaining_user_attestation_requirements": _attestation_requirements(),
                "repository_mit_scope_inference": (
                    "The cited MIT text grants rights in the repository's software and associated documentation. The reviewed evidence does not establish that it covers separately hosted competition replay payloads."
                ),
                "status": "blocked",
                "training_eligible": False,
            },
            "authoritative_web_review": _authoritative_web_review(),
            "candidate_only": True,
            "curation_manifest": {
                "file_bytes": len(curation_bytes),
                "file_sha256": _sha256(curation_bytes),
                "manifest_sha256": curation["manifest_sha256"],
                "path": os.fspath(Path(curation_manifest).resolve()),
                "unchanged_by_provenance_audit": True,
            },
            "format": FORMAT,
            "mode": MODE,
            "no_downloads_or_external_mutations_performed": True,
            "origin_authenticated": False,
            "origin_blocker": (
                "Exact URL mappings are strongly reconstructed from hash-bound local catalogs, logs, scripts, and bytes, but none is signed by the source service and no authenticated response archive was retained."
            ),
            "public_access_inferred_as_authorization": False,
            "quarantine": {
                "alias_count": EXPECTED_QUARANTINE_ALIAS_COUNT,
                "manifest_file_sha256": authenticated["verification"]["manifest_sha256"],
                "root": os.fspath(authenticated["root"]),
                "source_directory_attestations_root_sha256": authenticated["manifest"]["roots"]["source_directory_attestations_sha256"],
                "unique_payload_count": EXPECTED_QUARANTINE_UNIQUE_PAYLOAD_COUNT,
            },
            "rights_authenticated": False,
            "source_network_claim_made": False,
            "sources": sources,
            "training_corpus_admitted": False,
            "training_use_authorized": False,
            "version": VERSION,
        }
    )
    return validate_report(report)


def write_report_atomic(path: str | os.PathLike[str], report: Mapping[str, Any]) -> str:
    checked = validate_report(report)
    destination = Path(path)
    if destination.exists() or destination.is_symlink():
        raise ReplayProvenanceError(f"provenance report already exists: {destination}")
    try:
        CF.write_json_atomic(destination, checked, replace=False)
    except (OSError, ValueError, CF.CollisionError) as error:
        raise ReplayProvenanceError(f"cannot publish provenance report: {error}") from error
    return CF.file_sha256(destination)


__all__ = [
    "FORMAT",
    "MODE",
    "ReplayProvenanceError",
    "VERSION",
    "bind_report",
    "build_report",
    "validate_report",
    "write_report_atomic",
]
