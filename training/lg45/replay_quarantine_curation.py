"""Fail-closed, candidate-only curation of preserved external replays.

This module is intentionally outside every corpus producer and admission path.
It authenticates an immutable replay quarantine, independently replays the
transition solver to check the persisted seat-ambiguity masks, excludes the
complete held-out board union, and emits only a dry candidate manifest.

Content hashes establish byte identity, not origin, rights, or authorization.
Accordingly every output is permanently marked candidate-only and cannot claim
training-corpus admission or source-network provenance.
"""

from __future__ import annotations

from collections import Counter
import concurrent.futures
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from training.lg45 import corpus_format as CF
from training.lg45 import replay_discovery as D


FORMAT = "generals-bots.lg45-replay-quarantine-curation-dry"
VERSION = 1
DOMAIN = b"generals-bots-lg45-replay-quarantine-curation-dry-v1\0"
MODE = "dry-candidate-only"
MAX_WORKERS = 4
EXPECTED_HELDOUT_BOARD_COUNT = 22_291
EXPECTED_HELDOUT_BOARD_ROOT = (
    "bb6c60615accdfcbaac03b7746bc8ac50f1271a5f6103c44ee5c68db0c29f1ae"
)
EXPECTED_HELDOUT_SOURCE_COUNT = 4
PHASE_LABELS = (
    "0-49",
    "50-199",
    "200-499",
    "500-799",
    "800-1199",
)


class ReplayCurationError(RuntimeError):
    """Evidence cannot support a safe dry candidate manifest."""


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha(value: Any, name: str) -> str:
    if not isinstance(value, str) or CF.SHA256_RE.fullmatch(value) is None:
        raise ReplayCurationError(f"{name} is not a lowercase SHA-256")
    return value


def _integer(value: Any, name: str, *, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ReplayCurationError(f"{name} must be an integer >= {minimum}")
    return value


def _canonical_document(path: Path, name: str) -> tuple[dict[str, Any], bytes]:
    if path.is_symlink() or not path.is_file():
        raise ReplayCurationError(f"{name} is missing, not regular, or a symlink")
    payload = path.read_bytes()
    try:
        value = json.loads(payload)
    except (UnicodeError, json.JSONDecodeError) as error:
        raise ReplayCurationError(f"{name} is not valid JSON") from error
    if not isinstance(value, dict):
        raise ReplayCurationError(f"{name} must be a JSON object")
    if payload != CF.canonical_json(value) + b"\n":
        raise ReplayCurationError(f"{name} is not canonical JSON")
    return value, payload


def _safe_relative(value: Any, name: str) -> Path:
    if not isinstance(value, str) or not value:
        raise ReplayCurationError(f"{name} must be a nonempty relative path")
    path = Path(value)
    if path.is_absolute() or ".." in path.parts:
        raise ReplayCurationError(f"{name} is unsafe")
    return path


def _false(value: Mapping[str, Any], name: str) -> None:
    if value.get(name) is not False:
        raise ReplayCurationError(f"{name} must remain explicitly false")


def _encode_mask_rle(values: Sequence[int]) -> list[list[int]]:
    result: list[list[int]] = []
    start: int | None = None
    current = 0
    for index, raw in enumerate((*values, 0)):
        value = int(raw)
        if value not in (0, 1, 2, 3):
            raise ReplayCurationError("ambiguity masks must use exactly two seat bits")
        if value == current:
            continue
        if current:
            assert start is not None
            result.append([start, index - start, current])
        start = index if value else None
        current = value
    return result


def _decode_mask_rle(value: Any, total_ticks: int) -> tuple[int, ...]:
    if not isinstance(value, list):
        raise ReplayCurationError("ambiguity_seat_mask_rle must be a list")
    result = [0] * total_ticks
    previous_end = 0
    for run in value:
        if not (
            isinstance(run, list)
            and len(run) == 3
            and all(type(item) is int for item in run)
        ):
            raise ReplayCurationError("ambiguity mask run is invalid")
        start, length, mask = run
        if start < previous_end or length <= 0 or start + length > total_ticks:
            raise ReplayCurationError("ambiguity mask runs overlap or exceed the replay")
        if mask not in (1, 2, 3):
            raise ReplayCurationError("ambiguity mask run has an invalid seat bitmask")
        result[start:start + length] = [mask] * length
        previous_end = start + length
    if _encode_mask_rle(result) != value:
        raise ReplayCurationError("ambiguity mask RLE is not canonical")
    return tuple(result)


def _action_attestation(
    payload_sha256: str,
    total_ticks: int,
    exact_rule_compatible: bool,
    metrics: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "ambiguity_mask_encoding": metrics["ambiguity_mask_encoding"],
        "ambiguity_seat_mask_rle": metrics["ambiguity_seat_mask_rle"],
        "ambiguous_actor_actions": metrics["ambiguous_actor_actions"],
        "build_events": metrics["build_events"],
        "build_event_source": "ticks[*].built validated against state transitions",
        "exact_rule_compatible": exact_rule_compatible,
        "payload_sha256": payload_sha256,
        "total_ticks": total_ticks,
        "unexplained_tick_indices": metrics["unexplained_tick_indices"],
    }


def _authenticate_quarantine(root: Path) -> dict[str, Any]:
    unresolved_root = Path(root)
    if unresolved_root.is_symlink() or not unresolved_root.is_dir():
        raise ReplayCurationError("quarantine root is missing, not a directory, or a symlink")
    root = unresolved_root.resolve()
    try:
        verification = D.verify_quarantine(root)
    except (OSError, ValueError, KeyError, TypeError, D.ReplayDiscoveryError) as error:
        raise ReplayCurationError(f"quarantine byte authentication failed: {error}") from error

    names = (
        "MANIFEST.json",
        "STATUS.json",
        "payload_inventory.json",
        "source_directory_attestations.json",
        "action_attestations.json",
        "candidate_dossier.json",
        "index.json",
    )
    documents: dict[str, dict[str, Any]] = {}
    document_bytes: dict[str, bytes] = {}
    for name in names:
        documents[name], document_bytes[name] = _canonical_document(root / name, name)

    manifest = documents["MANIFEST.json"]
    status = documents["STATUS.json"]
    source_document = documents["source_directory_attestations.json"]
    if manifest.get("format") != D.QUARANTINE_FORMAT or manifest.get("version") != D.QUARANTINE_VERSION:
        raise ReplayCurationError("quarantine format/version mismatch")
    for document in (manifest, status):
        if document.get("admission_status") != D.QUARANTINE_STATUS:
            raise ReplayCurationError("quarantine admission status is unsafe")
        for field in ("origin_authenticated", "rights_authenticated", "training_use_authorized"):
            _false(document, field)
    _false(source_document, "origin_authenticated")
    _false(source_document, "rights_authenticated")
    if status.get("content_hashes_authenticate_bytes_only") is not True:
        raise ReplayCurationError("quarantine status must limit content hashes to byte identity")

    files = manifest.get("files")
    if not isinstance(files, list):
        raise ReplayCurationError("quarantine file inventory is invalid")
    inventory_paths: set[str] = set()
    for entry in files:
        if not isinstance(entry, dict) or set(entry) != {"bytes", "path", "sha256"}:
            raise ReplayCurationError("quarantine file descriptor schema mismatch")
        relative = _safe_relative(entry["path"], "quarantine file path")
        if entry["path"] in inventory_paths:
            raise ReplayCurationError("quarantine file inventory contains duplicate paths")
        inventory_paths.add(entry["path"])
        _integer(entry["bytes"], "quarantine file bytes")
        _sha(entry["sha256"], "quarantine file SHA-256")
        target = root / relative
        if target.is_symlink() or not target.is_file():
            raise ReplayCurationError(f"manifested quarantine file is not regular: {relative}")
    actual_paths: set[str] = set()
    for path in root.rglob("*"):
        if path.is_symlink():
            raise ReplayCurationError(f"quarantine contains a symlink: {path.relative_to(root)}")
        if path.is_file():
            actual_paths.add(path.relative_to(root).as_posix())
    expected_paths = inventory_paths | {"MANIFEST.json"}
    if actual_paths != expected_paths:
        raise ReplayCurationError("quarantine contains missing or unmanifested files")

    payload_document = documents["payload_inventory.json"]
    if payload_document.get("format") != "generals-bots.lg45-quarantine-payload-inventory" or payload_document.get("version") != 1:
        raise ReplayCurationError("payload inventory identity mismatch")
    payload_entries = payload_document.get("entries")
    if not isinstance(payload_entries, list):
        raise ReplayCurationError("payload inventory entries are invalid")
    payloads: dict[str, dict[str, Any]] = {}
    for entry in payload_entries:
        if not isinstance(entry, dict) or set(entry) != {"bytes", "path", "payload_sha256"}:
            raise ReplayCurationError("payload descriptor schema mismatch")
        digest = _sha(entry["payload_sha256"], "payload SHA-256")
        if digest in payloads:
            raise ReplayCurationError("payload inventory is not content-unique")
        _integer(entry["bytes"], "payload bytes", minimum=1)
        relative = _safe_relative(entry["path"], "payload path")
        if relative.as_posix() != f"payloads/sha256/{digest[:2]}/{digest}.json":
            raise ReplayCurationError("payload path is not content-addressed")
        payloads[digest] = dict(entry)

    index = documents["index.json"]
    if index.get("format") != D.FORMAT or index.get("version") != D.VERSION:
        raise ReplayCurationError("discovery index identity mismatch")
    records_value = index.get("records")
    if not isinstance(records_value, list):
        raise ReplayCurationError("discovery records are invalid")
    records: dict[str, dict[str, Any]] = {}
    indexed_aliases: dict[tuple[str, str], dict[str, Any]] = {}
    for value in records_value:
        if not isinstance(value, dict):
            raise ReplayCurationError("discovery record is not an object")
        digest = _sha(value.get("payload_sha256"), "record payload SHA-256")
        if digest in records:
            raise ReplayCurationError("discovery index has duplicate payload records")
        aliases = value.get("aliases")
        if not isinstance(aliases, list) or not aliases:
            raise ReplayCurationError("discovery record has no source aliases")
        for alias in aliases:
            if not isinstance(alias, dict):
                raise ReplayCurationError("source alias is invalid")
            key = (alias.get("source"), alias.get("name"))
            if not all(isinstance(item, str) and item for item in key):
                raise ReplayCurationError("source alias identity is invalid")
            if key in indexed_aliases:
                raise ReplayCurationError("source alias is not unique")
            indexed_aliases[key] = {**alias, "payload_sha256": digest}
        records[digest] = dict(value)
    if set(records) != set(payloads):
        raise ReplayCurationError("discovery records and payload inventory differ")

    action_document = documents["action_attestations.json"]
    if action_document.get("format") != "generals-bots.lg45-quarantine-action-attestations" or action_document.get("version") != 1:
        raise ReplayCurationError("action attestation identity mismatch")
    if action_document.get("admission_status") != D.QUARANTINE_STATUS:
        raise ReplayCurationError("action attestations claim an unsafe status")
    action_entries = action_document.get("entries")
    if not isinstance(action_entries, list):
        raise ReplayCurationError("action attestation entries are invalid")
    actions: dict[str, dict[str, Any]] = {}
    for value in action_entries:
        if not isinstance(value, dict):
            raise ReplayCurationError("action attestation is not an object")
        digest = _sha(value.get("payload_sha256"), "action payload SHA-256")
        if digest in actions:
            raise ReplayCurationError("action attestations contain duplicate payloads")
        ticks = _integer(value.get("total_ticks"), "action total_ticks", minimum=1)
        masks = _decode_mask_rle(value.get("ambiguity_seat_mask_rle"), ticks)
        if value.get("ambiguity_mask_encoding") != "nonzero-runs-[start,length,seat-bitmask]":
            raise ReplayCurationError("action ambiguity-mask encoding mismatch")
        if sum(int(mask).bit_count() for mask in masks) != value.get("ambiguous_actor_actions"):
            raise ReplayCurationError("action ambiguity count differs from its exact mask")
        actions[digest] = dict(value)
    if set(actions) != set(payloads):
        raise ReplayCurationError("action attestations and payload inventory differ")

    source_names: set[str] = set()
    source_aliases: dict[tuple[str, str], dict[str, Any]] = {}
    sources = source_document.get("sources")
    if not isinstance(sources, list):
        raise ReplayCurationError("source directory attestations are invalid")
    for source in sources:
        if not isinstance(source, dict):
            raise ReplayCurationError("source directory attestation is invalid")
        name = source.get("name")
        entries = source.get("entries")
        if not isinstance(name, str) or not name or name in source_names or not isinstance(entries, list):
            raise ReplayCurationError("source directory identity is invalid")
        source_names.add(name)
        if _sha256(CF.canonical_json(entries)) != source.get("entry_root_sha256"):
            raise ReplayCurationError("per-source entry root mismatch")
        for entry in entries:
            if not isinstance(entry, dict) or entry.get("source") != name:
                raise ReplayCurationError("source entry identity mismatch")
            key = (name, entry.get("name"))
            if not isinstance(key[1], str) or not key[1] or key in source_aliases:
                raise ReplayCurationError("source entry alias is invalid or duplicated")
            source_aliases[key] = dict(entry)
    if set(source_aliases) != set(indexed_aliases):
        raise ReplayCurationError("source attestation aliases differ from the discovery index")
    for key, source_entry in source_aliases.items():
        alias = indexed_aliases[key]
        if (
            source_entry.get("payload_sha256") != alias["payload_sha256"]
            or source_entry.get("stored_file_sha256") != alias.get("file_sha256")
            or source_entry.get("stored_bytes") != alias.get("bytes")
        ):
            raise ReplayCurationError("source alias byte identity differs across attestations")

    counts = manifest.get("counts")
    if not isinstance(counts, dict) or (
        counts.get("unique_payloads") != len(payloads)
        or counts.get("action_attestations") != len(actions)
        or counts.get("source_aliases") != len(source_aliases)
    ):
        raise ReplayCurationError("quarantine manifest counts are not exact")
    if index.get("counts", {}).get("unique_payloads") != len(payloads):
        raise ReplayCurationError("discovery unique-payload count is not exact")

    return {
        "actions": actions,
        "documents": documents,
        "document_bytes": document_bytes,
        "index": index,
        "manifest": manifest,
        "payloads": payloads,
        "records": records,
        "root": root,
        "source_aliases": source_aliases,
        "verification": verification,
    }


def _deep_validate_one(task: tuple[str, dict[str, Any], dict[str, Any], dict[str, Any]]) -> dict[str, Any]:
    root_value, inventory, record, action = task
    root = Path(root_value)
    digest = record["payload_sha256"]
    path = root / inventory["path"]
    if path.is_symlink() or not path.is_file():
        raise ReplayCurationError(f"payload is not a regular file: {digest}")
    payload = path.read_bytes()
    if len(payload) != inventory["bytes"] or _sha256(payload) != digest:
        raise ReplayCurationError(f"payload bytes changed during deep validation: {digest}")
    try:
        value = json.loads(payload)
    except (UnicodeError, json.JSONDecodeError) as error:
        raise ReplayCurationError(f"payload JSON cannot be decoded: {digest}") from error
    if not isinstance(value, dict):
        raise ReplayCurationError(f"payload is not a JSON object: {digest}")
    try:
        parsed = D.validate_replay(value)
        reconstruction = D.reconstruct_actions(parsed)
        metrics = D._strategy_metrics(parsed, reconstruction)
        exact = D._is_exact_rule_shape(value, parsed) and reconstruction.unexplained_ticks == 0 and reconstruction.build_disagreement_ticks == 0
        discovery_board = D.canonical_board_sha256(value)
        heldout_board = CF.canonical_board_sha256(
            parsed.mountains,
            np.asarray(parsed.generals, dtype=np.int64),
            (parsed.height, parsed.width),
        )
    except (ValueError, TypeError, D.ReplayDiscoveryError) as error:
        raise ReplayCurationError(f"replay deep validation failed for {digest}: {error}") from error

    expected_record_fields = {
        "all_action_tuples_unique": exact and reconstruction.ambiguous_ticks == 0,
        "board_sha256": discovery_board,
        "dimensions": [parsed.height, parsed.width],
        "exact_rule_compatible": exact,
        "payload_bytes": len(payload),
        "players": list(parsed.players),
        "reconstruction_ambiguous_actor_actions": reconstruction.ambiguous_actor_actions,
        "reconstruction_ambiguous_ticks": reconstruction.ambiguous_ticks,
        "reconstruction_build_disagreement_ticks": reconstruction.build_disagreement_ticks,
        "reconstruction_max_action_pair_solutions": reconstruction.max_action_pair_solutions,
        "reconstruction_unexplained_ticks": reconstruction.unexplained_ticks,
        "seed": parsed.seed,
        "strategy": metrics,
        "total_ticks": parsed.total_ticks,
        "valid": True,
        "winner": parsed.winner,
    }
    for name, expected in expected_record_fields.items():
        if record.get(name) != expected:
            raise ReplayCurationError(f"deep replay field mismatch for {digest}: {name}")
    expected_action = _action_attestation(digest, parsed.total_ticks, exact, metrics)
    if action != expected_action:
        raise ReplayCurationError(f"deep action/mask attestation mismatch for {digest}")
    return {
        "discovery_board_sha256": discovery_board,
        "exact_rule_compatible": exact,
        "heldout_board_sha256": heldout_board,
        "payload_bytes": len(payload),
        "payload_sha256": digest,
    }


def _deep_validate(authenticated: Mapping[str, Any], workers: int) -> dict[str, dict[str, Any]]:
    if type(workers) is not int or not 1 <= workers <= MAX_WORKERS:
        raise ReplayCurationError(f"workers must be in 1..{MAX_WORKERS}")
    tasks = [
        (
            os.fspath(authenticated["root"]),
            authenticated["payloads"][digest],
            authenticated["records"][digest],
            authenticated["actions"][digest],
        )
        for digest in sorted(authenticated["payloads"])
    ]
    if workers == 1:
        rows = map(_deep_validate_one, tasks)
        return {row["payload_sha256"]: row for row in rows}
    context = multiprocessing.get_context("spawn")
    try:
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=workers, mp_context=context
        ) as executor:
            rows = list(executor.map(_deep_validate_one, tasks, chunksize=1))
    except ReplayCurationError:
        raise
    except BaseException as error:
        raise ReplayCurationError(f"deep replay worker failed: {error}") from error
    return {row["payload_sha256"]: row for row in rows}


def _counter_rows(counter: Counter[Any], name: str) -> list[dict[str, Any]]:
    return [
        {name: key, "count": int(value)}
        for key, value in sorted(counter.items(), key=lambda item: str(item[0]))
    ]


def _phase(tick: int) -> int:
    return min(
        len(D.PHASE_BOUNDS) - 2,
        max(0, int(np.searchsorted(D.PHASE_BOUNDS, tick, side="right") - 1)),
    )


def _coverage(entries: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    rare = Counter()
    dimensions = Counter()
    winners = Counter()
    costs = Counter()
    distances = Counter()
    source_aliases = Counter()
    source_payloads = Counter()
    source_action_rows = Counter()
    players: dict[str, Counter[str]] = {}
    candidate_by_phase = [0] * len(PHASE_LABELS)
    ambiguous_by_phase = [0] * len(PHASE_LABELS)
    builds_by_phase = [0] * len(PHASE_LABELS)
    strategy = Counter()
    build_payloads = 0
    build_events = 0
    for entry in entries:
        metrics = entry["strategy"]
        action = entry["action_attestation"]
        dimensions[f"{entry['dimensions'][0]}x{entry['dimensions'][1]}"] += 1
        winners[str(entry["winner"])] += 1
        for tag in metrics["tags"]:
            rare[tag] += 1
        for name in ("moves", "passes", "half_moves", "public_recontacts"):
            strategy[name] += int(metrics[name])
        strategy["payloads_with_first_contact"] += int(metrics["first_contact_tick"] is not None)
        strategy["early_general_pressure_payloads"] += int(metrics["early_pressure_tick"] is not None and metrics["early_pressure_min_distance"] is not None and metrics["early_pressure_min_distance"] <= 4)
        strategy["deathtouch_candidate_payloads"] += int(metrics["deathtouch_candidate"])
        strategy["hard_draw_candidate_payloads"] += int(metrics["hard_draw_candidate"])
        for phase_index, count in enumerate(metrics["labelled_actor_turns_by_phase"]):
            candidate_by_phase[phase_index] += int(count)
        for phase_index, count in enumerate(metrics["builds_by_phase"]):
            builds_by_phase[phase_index] += int(count)
        masks = _decode_mask_rle(
            action["ambiguity_seat_mask_rle"], entry["total_ticks"]
        )
        for tick, mask in enumerate(masks):
            ambiguous_by_phase[_phase(tick)] += int(mask).bit_count()
        events = action["build_events"]
        build_payloads += int(bool(events))
        build_events += len(events)
        for event in events:
            costs[int(event["cost"])] += 1
            distances[int(event["general_manhattan"])] += 1
        unique_sources = {alias["source"] for alias in entry["source_aliases_not_origin"]}
        for alias in entry["source_aliases_not_origin"]:
            source_aliases[alias["source"]] += 1
        for source in unique_sources:
            source_payloads[source] += 1
            source_action_rows[source] += int(entry["row_ledger"]["action_candidate_rows"])
        for seat, player in enumerate(entry["players"]):
            ledger = players.setdefault(player, Counter())
            ledger["appearances"] += 1
            if entry["winner"] == -1:
                ledger["draws"] += 1
            elif entry["winner"] == seat:
                ledger["wins"] += 1
            else:
                ledger["losses"] += 1

    phase_rows = []
    for index, label in enumerate(PHASE_LABELS):
        ambiguous = ambiguous_by_phase[index]
        candidate = candidate_by_phase[index]
        if ambiguous > candidate:
            raise ReplayCurationError("phase ambiguity exceeds candidate action rows")
        phase_rows.append(
            {
                "action_candidate_rows": candidate,
                "ambiguous_action_rows": ambiguous,
                "build_events": builds_by_phase[index],
                "phase": label,
                "unambiguous_action_rows": candidate - ambiguous,
            }
        )
    player_rows = [
        {
            "appearances": ledger["appearances"],
            "draws": ledger["draws"],
            "losses": ledger["losses"],
            "player": player,
            "wins": ledger["wins"],
        }
        for player, ledger in sorted(players.items())
    ]
    source_rows = [
        {
            "action_candidate_rows": source_action_rows[source],
            "aliases": source_aliases[source],
            "source": source,
            "unique_payloads": source_payloads[source],
        }
        for source in sorted(source_payloads)
    ]
    return {
        "build": {
            "cost_histogram": _counter_rows(costs, "cost"),
            "events": build_events,
            "general_manhattan_histogram": _counter_rows(distances, "distance"),
            "payloads_with_builds": build_payloads,
        },
        "dimensions": _counter_rows(dimensions, "dimensions"),
        "phase": phase_rows,
        "player": player_rows,
        "rare_play": _counter_rows(rare, "tag"),
        "source": source_rows,
        "strategy": {name: int(value) for name, value in sorted(strategy.items())},
        "winner": _counter_rows(winners, "winner"),
    }


def bind_manifest(descriptor: Mapping[str, Any]) -> dict[str, Any]:
    if "manifest_sha256" in descriptor:
        raise ReplayCurationError("unsigned descriptor cannot contain manifest_sha256")
    normalized = dict(descriptor)
    digest = CF.sha256_bytes(DOMAIN + CF.canonical_json(normalized))
    return {**normalized, "manifest_sha256": digest}


def validate_manifest(value: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ReplayCurationError("curation manifest must be a JSON object")
    manifest = dict(value)
    if manifest.get("format") != FORMAT or manifest.get("version") != VERSION or manifest.get("mode") != MODE:
        raise ReplayCurationError("curation manifest identity mismatch")
    for field in (
        "origin_authenticated",
        "rights_authenticated",
        "training_use_authorized",
        "training_corpus_admitted",
        "source_network_claim_made",
    ):
        _false(manifest, field)
    if manifest.get("candidate_only") is not True:
        raise ReplayCurationError("curation manifest must remain candidate-only")
    expected = _sha(manifest.get("manifest_sha256"), "curation manifest SHA-256")
    descriptor = {name: item for name, item in manifest.items() if name != "manifest_sha256"}
    actual = CF.sha256_bytes(DOMAIN + CF.canonical_json(descriptor))
    if actual != expected:
        raise ReplayCurationError("curation manifest digest mismatch")
    heldout = manifest.get("heldout_exclusion")
    if not isinstance(heldout, dict) or heldout.get("overlap_selected_payloads") != 0:
        raise ReplayCurationError("curation manifest does not prove zero selected heldout overlap")
    return manifest


def curate_quarantine(
    quarantine_root: str | os.PathLike[str],
    *,
    heldout_manifests: Sequence[str | os.PathLike[str]],
    workers: int = MAX_WORKERS,
    expected_heldout_count: int = EXPECTED_HELDOUT_BOARD_COUNT,
    expected_heldout_root: str = EXPECTED_HELDOUT_BOARD_ROOT,
    expected_heldout_source_count: int = EXPECTED_HELDOUT_SOURCE_COUNT,
) -> dict[str, Any]:
    """Authenticate all evidence and return a deterministic dry manifest."""

    if not heldout_manifests:
        raise ReplayCurationError("heldout manifests are required")
    authenticated = _authenticate_quarantine(Path(quarantine_root))
    try:
        heldout_values, heldout_sources = CF.extract_excluded_board_digests(
            heldout_manifests
        )
    except (OSError, ValueError, TypeError, CF.CorpusFormatError) as error:
        raise ReplayCurationError(f"heldout manifests cannot be authenticated: {error}") from error
    actual_heldout_root = CF.board_digest_root(heldout_values)
    if len(heldout_values) != expected_heldout_count:
        raise ReplayCurationError(
            f"heldout union count mismatch: {len(heldout_values)} != {expected_heldout_count}"
        )
    if actual_heldout_root != _sha(expected_heldout_root, "expected heldout root"):
        raise ReplayCurationError("heldout union root mismatch")
    if len(heldout_sources) != expected_heldout_source_count:
        raise ReplayCurationError("heldout manifest source count mismatch")
    if len({source["path"] for source in heldout_sources}) != len(heldout_sources):
        raise ReplayCurationError("heldout manifest sources are duplicated")
    heldout = frozenset(heldout_values)

    deep = _deep_validate(authenticated, workers)
    records = authenticated["records"]
    actions = authenticated["actions"]
    payloads = authenticated["payloads"]
    exact = [digest for digest in sorted(deep) if deep[digest]["exact_rule_compatible"]]
    overlap = [digest for digest in exact if deep[digest]["heldout_board_sha256"] in heldout]
    selected = [digest for digest in exact if digest not in set(overlap)]
    entries: list[dict[str, Any]] = []
    for digest in selected:
        record = records[digest]
        action = actions[digest]
        transition_rows = int(record["total_ticks"]) * 2
        observation_rows = (int(record["total_ticks"]) + 1) * 2
        action_rows = int(record["strategy"]["labelled_actor_turns"])
        terminal_non_action = 2 if int(record["winner"]) >= 0 else 0
        if transition_rows - terminal_non_action != action_rows:
            raise ReplayCurationError("transition/action row ledger is inconsistent")
        ambiguity_rows = int(action["ambiguous_actor_actions"])
        entries.append(
            {
                "action_attestation": action,
                "board": {
                    "discovery_domain_sha256": deep[digest]["discovery_board_sha256"],
                    "heldout_exclusion_domain_sha256": deep[digest]["heldout_board_sha256"],
                },
                "diagnostic_candidate": True,
                "dimensions": record["dimensions"],
                "payload_bytes": payloads[digest]["bytes"],
                "payload_path": payloads[digest]["path"],
                "payload_sha256": digest,
                "players": record["players"],
                "preference_candidate": int(record["winner"]) >= 0,
                "row_ledger": {
                    "action_candidate_rows": action_rows,
                    "ambiguous_action_rows": ambiguity_rows,
                    "seat_observation_rows": observation_rows,
                    "terminal_non_action_rows": terminal_non_action,
                    "transition_seat_rows": transition_rows,
                    "unambiguous_action_rows": action_rows - ambiguity_rows,
                },
                "source_aliases_not_origin": [
                    {
                        "name": alias["name"],
                        "source": alias["source"],
                        "stored_bytes": alias["bytes"],
                        "stored_file_sha256": alias["file_sha256"],
                    }
                    for alias in record["aliases"]
                ],
                "strategy": record["strategy"],
                "total_ticks": record["total_ticks"],
                "winner": record["winner"],
            }
        )

    discovery_all_boards = {record["board_sha256"] for record in records.values()}
    discovery_exact_boards = {deep[digest]["discovery_board_sha256"] for digest in exact}
    selected_discovery_boards = {deep[digest]["discovery_board_sha256"] for digest in selected}
    selected_heldout_domain_boards = {deep[digest]["heldout_board_sha256"] for digest in selected}
    forward: dict[str, set[str]] = {}
    reverse: dict[str, set[str]] = {}
    for digest in selected:
        discovery_digest = deep[digest]["discovery_board_sha256"]
        heldout_digest = deep[digest]["heldout_board_sha256"]
        forward.setdefault(discovery_digest, set()).add(heldout_digest)
        reverse.setdefault(heldout_digest, set()).add(discovery_digest)
    cross_domain_bijective = (
        all(len(values) == 1 for values in forward.values())
        and all(len(values) == 1 for values in reverse.values())
        and len(forward) == len(reverse)
    )
    if not cross_domain_bijective:
        raise ReplayCurationError("board equivalence is not bijective across digest domains")

    transition_rows = sum(entry["row_ledger"]["transition_seat_rows"] for entry in entries)
    action_rows = sum(entry["row_ledger"]["action_candidate_rows"] for entry in entries)
    observation_rows = sum(entry["row_ledger"]["seat_observation_rows"] for entry in entries)
    terminal_non_action = sum(entry["row_ledger"]["terminal_non_action_rows"] for entry in entries)
    ambiguous_rows = sum(entry["row_ledger"]["ambiguous_action_rows"] for entry in entries)
    decisive = sum(int(entry["winner"] >= 0) for entry in entries)
    preference = sum(int(entry["preference_candidate"]) for entry in entries)
    if terminal_non_action != decisive * 2 or transition_rows - terminal_non_action != action_rows:
        raise ReplayCurationError("aggregate row ledger is inconsistent")

    verification = authenticated["verification"]
    manifest = bind_manifest(
        {
            "board_domains": {
                "cross_domain_mapping_bijective_on_selected_castle_free_payloads": True,
                "discovery_domain": "replay-discovery-v1 includes castles and has its own serialization",
                "discovery_unique_boards_all_valid_payloads": len(discovery_all_boards),
                "discovery_unique_boards_exact_payloads": len(discovery_exact_boards),
                "discovery_unique_boards_selected": len(selected_discovery_boards),
                "heldout_domain": "corpus_format.BOARD_DIGEST_DOMAIN over mountains/generals",
                "heldout_domain_unique_boards_selected": len(selected_heldout_domain_boards),
                "raw_digest_strings_are_not_cross_domain_comparable": True,
            },
            "candidate_only": True,
            "counts": {
                "action_candidate_rows": action_rows,
                "ambiguous_action_rows": ambiguous_rows,
                "decisive_payloads": decisive,
                "diagnostic_candidate_payloads": len(entries),
                "exact_rule_compatible_unique_payloads": len(exact),
                "heldout_overlap_excluded_payloads": len(overlap),
                "non_exact_excluded_payloads": len(deep) - len(exact),
                "preference_candidate_payloads": preference,
                "quarantine_source_aliases": len(authenticated["source_aliases"]),
                "quarantine_unique_payloads": len(payloads),
                "seat_observation_rows": observation_rows,
                "selected_payload_bytes": sum(entry["payload_bytes"] for entry in entries),
                "terminal_non_action_rows": terminal_non_action,
                "transition_seat_rows": transition_rows,
                "unambiguous_action_rows": action_rows - ambiguous_rows,
            },
            "coverage": _coverage(entries),
            "eligibility": {
                "behavioral_cloning": {
                    "action_labels_materialized": False,
                    "ambiguous_rows_must_be_masked": True,
                    "candidate_action_rows": action_rows,
                    "training_eligible": False,
                    "unambiguous_candidate_rows": action_rows - ambiguous_rows,
                },
                "preference": {
                    "candidate_eligible_payloads": preference,
                    "criterion": "exact-rule, heldout-safe, declared decisive winner",
                    "training_eligible": False,
                },
                "public_diagnostic": {
                    "candidate_eligible_payloads": len(entries),
                    "criterion": "content-unique, exact-rule, heldout-safe",
                    "training_eligible": False,
                },
            },
            "entries": entries,
            "format": FORMAT,
            "heldout_exclusion": {
                "board_count": len(heldout_values),
                "board_root_sha256": actual_heldout_root,
                "digest_domain": "training.lg45.corpus_format.BOARD_DIGEST_DOMAIN",
                "manifest_sources": list(heldout_sources),
                "overlap_exact_payloads": len(overlap),
                "overlap_payload_sha256": overlap,
                "overlap_selected_payloads": 0,
            },
            "integrity": {
                "action_masks_deep_equal": len(deep),
                "all_quarantine_payload_bytes_verified": True,
                "deep_validated_payloads": len(deep),
                "payload_bytes_deep_validated": sum(row["payload_bytes"] for row in deep.values()),
                "selected_masks_are_carried_from_authenticated_attestations": True,
                "missing_or_ambiguous_actions_inferred": False,
            },
            "mode": MODE,
            "origin_authenticated": False,
            "quarantine": {
                "action_attestations_root_sha256": authenticated["manifest"]["roots"]["action_attestations_sha256"],
                "artifact_file_inventory_sha256": verification["artifact_file_inventory_sha256"],
                "discovery_index_sha256": authenticated["manifest"]["roots"]["discovery_index_sha256"],
                "files_verified": verification["files_verified"],
                "manifest_file_sha256": verification["manifest_sha256"],
                "payload_inventory_root_sha256": authenticated["manifest"]["roots"]["payload_inventory_sha256"],
                "root": os.fspath(authenticated["root"]),
                "source_directory_attestations_root_sha256": authenticated["manifest"]["roots"]["source_directory_attestations_sha256"],
                "verified_bytes": verification["verified_bytes"],
            },
            "rights_authenticated": False,
            "row_definitions": {
                "action_candidate_rows": "seat decisions reconstructed exactly; excludes both seats on decisive terminal ownership-transfer transitions",
                "seat_observation_rows": "two seat views for every stored state, including the initial and terminal states (T+1)",
                "terminal_non_action_rows": "two seat rows per decisive replay terminal transfer; never action labels",
                "transition_seat_rows": "two seat rows for every stored state transition (T); not interchangeable with action rows",
            },
            "source_network_claim_made": False,
            "training_corpus_admitted": False,
            "training_use_authorized": False,
            "version": VERSION,
        }
    )
    return validate_manifest(manifest)


def write_manifest_atomic(
    path: str | os.PathLike[str], manifest: Mapping[str, Any]
) -> str:
    checked = validate_manifest(manifest)
    destination = Path(path)
    if destination.exists() or destination.is_symlink():
        raise ReplayCurationError(f"curation manifest already exists: {destination}")
    try:
        CF.write_json_atomic(destination, checked, replace=False)
    except (OSError, ValueError, CF.CollisionError) as error:
        raise ReplayCurationError(f"cannot publish curation manifest: {error}") from error
    return CF.file_sha256(destination)


__all__ = [
    "EXPECTED_HELDOUT_BOARD_COUNT",
    "EXPECTED_HELDOUT_BOARD_ROOT",
    "EXPECTED_HELDOUT_SOURCE_COUNT",
    "FORMAT",
    "MAX_WORKERS",
    "MODE",
    "ReplayCurationError",
    "VERSION",
    "bind_manifest",
    "curate_quarantine",
    "validate_manifest",
    "write_manifest_atomic",
]
