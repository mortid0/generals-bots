"""Atomic matched-group episode source for LG-45 production corpora.

The accelerator rollout spool is deliberately a non-production replay stream:
independent lane resets can leave a completed fast-lane episode without its
seat-swapped mate.  This module turns a frozen replay snapshot into a distinct
production-bound raw source.  The target episode rounds are fixed in the run
contract before publication, and a group becomes visible only when both exact
terminal episodes are present.  One archive is one complete two-member group;
there is no state in which member zero is committed without member one.

Every replay terminal is authenticated.  Terminals outside the predeclared
target rounds are retained in a separately hashed scratch ledger and are never
silently counted as production examples.  The matched source can then be
identity-compacted into the existing episode-major raw format; that conversion
must preserve every matched-source episode exactly once.
"""

from __future__ import annotations

from contextlib import AbstractContextManager
from dataclasses import replace
import fcntl
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from training.lg45 import corpus_format as CF
from training.lg45 import corpus_v2_episode_compactor as E
from training.lg45 import corpus_v2_spool as S
from training.lg45 import corpus_v2_strata as G


FORMAT = "lg45-matched-group-episode-source"
VERSION = 1
SOURCE_KIND = "matched-group-episode-major-v1"
SCHEMA_PROFILE = "lg45-plan-v2-matched-group-raw-source-v1"
ORDER = "target-episode-sequence-then-lane-pair-then-member"
RUN_FILE = "run.json"
PROGRESS_FILE = "progress.json"
MANIFEST_FILE = "manifest.json"
LOCK_FILE = ".matched-source.lock"
GROUP_DIRECTORY = "groups"
GROUP_PREFIX = "matched-group-"
ARCHIVE_SUFFIX = ".npz"
SOURCE_METADATA_MEMBER = "matched_source_metadata_json"
CONTENT_DOMAIN = b"generals-bots-lg45-matched-source-content-v1\0"
ENTRY_DOMAIN = b"generals-bots-lg45-matched-source-entry-v1\0"
SNAPSHOT_DOMAIN = b"generals-bots-lg45-matched-source-snapshot-v1\0"
SOURCE_CODE_DOMAIN = b"generals-bots-lg45-matched-source-code-v1\0"


class MatchedSourceError(RuntimeError):
    """A replay terminal, matched group, or durable commit is inconsistent."""


def group_name(sequence: int) -> str:
    return f"{GROUP_PREFIX}{sequence:06d}{ARCHIVE_SUFFIX}"


def _sha(value: Any, name: str) -> str:
    if not isinstance(value, str) or CF.SHA256_RE.fullmatch(value) is None:
        raise MatchedSourceError(f"{name} must be a SHA-256")
    return value


def _episode_record(item: E.EpisodeRef) -> dict[str, Any]:
    source = item.descriptor
    return {
        "behavior_route_id": list(source["behavior_route_id"]),
        "end_sequence": item.end_sequence,
        "end_tick": item.end_tick,
        "episode_id": item.episode_id,
        "episode_sequence": item.episode_sequence,
        "focal_seat": int(source["generation_focal_seat"]),
        "lane": item.lane,
        "matched_group_id": int(source["generation_matched_group_id"]),
        "matched_member": int(source["generation_matched_member"]),
        "pool_slot": item.pool_slot,
        "provenance_id": int(source["generation_provenance_id"]),
        "source_descriptor_sha256": CF.sha256_bytes(CF.canonical_json(source)),
        "start_sequence": item.start_sequence,
        "start_tick": item.start_tick,
        "stratum_id": int(source["generation_stratum_id"][0]),
        "terminal_kind": item.terminal_kind,
        "transitions": item.transitions,
        "winner": item.winner,
    }


def _source_hashes() -> dict[str, str]:
    root = Path(__file__).resolve().parents[2]
    names = (
        "scripts/lg45_commit_matched_source.py",
        "training/lg45/corpus_format.py",
        "training/lg45/corpus_v2_episode_compactor.py",
        "training/lg45/corpus_v2_matched_source.py",
        "training/lg45/corpus_v2_spool.py",
        "training/lg45/corpus_v2_strata.py",
    )
    return {name: CF.file_sha256(root / name) for name in names}


def source_schema_manifest() -> dict[str, Any]:
    """Return the immutable matched-source archive ABI."""

    return {
        "catalog_member": E.EPISODES_MEMBER,
        "catalog_exhaustive": True,
        "commit_unit": "one whole two-member matched group",
        "format": FORMAT,
        "metadata_member": SOURCE_METADATA_MEMBER,
        "offset_member": E.OFFSETS_MEMBER,
        "profile": SCHEMA_PROFILE,
        "source_kind": SOURCE_KIND,
        "version": VERSION,
    }


def source_schema_sha256() -> str:
    return CF.sha256_bytes(CF.canonical_json(source_schema_manifest()))


def _replay_attestation(
    spool: S.CompleteEpisodeSpool, episodes: Sequence[E.EpisodeRef]
) -> dict[str, Any]:
    terminals = [_episode_record(item) for item in episodes]
    chunk_chain = [
        {
            "chunk_payload_sha256": entry["chunk_payload_sha256"],
            "chunk_sha256": entry["chunk_sha256"],
            "index_sha256": entry["index_sha256"],
            "sequence": entry["sequence"],
        }
        for entry in spool.progress["indexes"]
    ]
    descriptor = {
        "chunk_chain": chunk_chain,
        "complete_episode_count": len(terminals),
        "contract_sha256": spool.contract["contract_sha256"],
        "format": S.SPOOL_FORMAT,
        "generation_split": spool.contract["generation_split"],
        "index_root_sha256": CF.sha256_bytes(CF.canonical_json(chunk_chain)),
        "last_index_sha256": spool.progress["last_index_sha256"],
        "next_sequence": spool.next_sequence,
        "progress_sha256": CF.sha256_bytes(CF.canonical_json(spool.progress)),
        "replay_is_nonproduction": True,
        "terminal_catalog": terminals,
        "terminal_catalog_sha256": CF.sha256_bytes(
            CF.canonical_json(terminals)
        ),
        "version": S.SPOOL_VERSION,
    }
    return {
        **descriptor,
        "snapshot_sha256": CF.sha256_bytes(
            SNAPSHOT_DOMAIN + CF.canonical_json(descriptor)
        ),
    }


_PRODUCTION_CONTEXT_FIELDS = frozenset(
    {
        "production_contract_sha256",
        "rules_sha256",
        "source_binding_sha256",
    }
)


def _validate_production_context(value: Mapping[str, Any]) -> dict[str, str]:
    if not isinstance(value, Mapping) or set(value) != _PRODUCTION_CONTEXT_FIELDS:
        raise MatchedSourceError("production context fields mismatch")
    result = dict(value)
    for name in sorted(_PRODUCTION_CONTEXT_FIELDS):
        _sha(result[name], f"production_context.{name}")
    return result


def production_context_from_replay_root(
    replay_root: Path | str, spool_contract: Mapping[str, Any]
) -> dict[str, str]:
    """Bind the matched source to its parent engineering production contract."""

    replay = Path(replay_root)
    parent_run = CF.load_json(replay.parent / "run.json")
    components = parent_run.get("component_contracts")
    if not isinstance(components, dict) or components.get("spool") != dict(
        spool_contract
    ):
        raise MatchedSourceError("parent run does not bind this replay spool")
    publisher = components.get("publisher")
    if not isinstance(publisher, dict):
        raise MatchedSourceError("parent run lacks its production publisher contract")
    return _validate_production_context(
        {
            "production_contract_sha256": publisher.get("contract_sha256"),
            "rules_sha256": publisher.get("rules_sha256"),
            "source_binding_sha256": publisher.get("source_binding_sha256"),
        }
    )


def _validate_group(
    left: E.EpisodeRef,
    right: E.EpisodeRef,
    *,
    episode_sequence: int,
    pair: int,
    split: str,
) -> None:
    expected_group = episode_sequence * 0  # overwritten below for type clarity
    lanes = max(left.lane, right.lane) + 1
    del lanes
    if left.lane != 2 * pair or right.lane != 2 * pair + 1:
        raise MatchedSourceError("matched source lanes are not an adjacent pair")
    if left.episode_sequence != episode_sequence or right.episode_sequence != episode_sequence:
        raise MatchedSourceError("matched source episode sequence differs from target")
    lsrc, rsrc = left.descriptor, right.descriptor
    expected_group = int(lsrc["generation_matched_group_id"])
    if (
        expected_group != int(rsrc["generation_matched_group_id"])
        or int(lsrc["generation_matched_member"]) != 0
        or int(rsrc["generation_matched_member"]) != 1
        or int(lsrc["generation_focal_seat"]) != 0
        or int(rsrc["generation_focal_seat"]) != 1
        or left.pool_slot != right.pool_slot
    ):
        raise MatchedSourceError("matched source group/member/board identity differs")
    if (
        int(lsrc["generation_provenance_id"]) != G.PROVENANCE_GENERATED
        or int(rsrc["generation_provenance_id"]) != G.PROVENANCE_GENERATED
    ):
        raise MatchedSourceError("matched source requires generated provenance")
    left_stratum = int(lsrc["generation_stratum_id"][0])
    right_stratum = int(rsrc["generation_stratum_id"][0])
    spec = G.BY_ID.get(left_stratum)
    if spec is None or spec.split != split or right_stratum != left_stratum:
        raise MatchedSourceError("matched source stratum identity differs")
    normal = [G.ROUTE_IDS[spec.focal_route], G.ROUTE_IDS[spec.opponent_route]]
    if lsrc["behavior_route_id"] != normal or rsrc["behavior_route_id"] != normal[::-1]:
        raise MatchedSourceError("matched source routes are not the registry seat swap")


def build_contract(
    spool: S.CompleteEpisodeSpool,
    *,
    target_episode_sequences: Sequence[int],
    production_context: Mapping[str, Any],
) -> tuple[dict[str, Any], tuple[tuple[E.EpisodeRef, E.EpisodeRef], ...], tuple[str, ...]]:
    """Authenticate replay terminals and freeze the atomic target-group catalog."""

    lanes = int(spool.contract["lanes"])
    if lanes <= 0 or lanes % 2:
        raise MatchedSourceError("matched source requires an even positive lane count")
    target = tuple(int(value) for value in target_episode_sequences)
    if (
        not target
        or any(type(raw) is not int or raw < 0 for raw in target_episode_sequences)
        or target != tuple(sorted(set(target)))
    ):
        raise MatchedSourceError(
            "target episode sequences must be sorted unique nonnegative integers"
        )
    episodes = E.episode_catalog(spool)
    by_identity = {(item.lane, item.episode_sequence): item for item in episodes}
    if len(by_identity) != len(episodes):
        raise MatchedSourceError("replay catalog duplicates a lane episode")
    groups: list[tuple[E.EpisodeRef, E.EpisodeRef]] = []
    selected_ids: set[str] = set()
    groups_per_round = lanes // 2
    split = spool.contract["generation_split"]
    context = _validate_production_context(production_context)
    for episode_sequence in target:
        for pair in range(groups_per_round):
            left = by_identity.get((2 * pair, episode_sequence))
            right = by_identity.get((2 * pair + 1, episode_sequence))
            if left is None or right is None:
                missing = 0 if left is None else 1
                raise MatchedSourceError(
                    "target matched group lacks an exact terminal member: "
                    f"episode_sequence={episode_sequence},pair={pair},member={missing}"
                )
            expected_group = episode_sequence * groups_per_round + pair + 1
            if (
                int(left.descriptor["generation_matched_group_id"]) != expected_group
                or int(right.descriptor["generation_matched_group_id"]) != expected_group
            ):
                raise MatchedSourceError("matched group ID differs from the lane schedule")
            _validate_group(
                left,
                right,
                episode_sequence=episode_sequence,
                pair=pair,
                split=split,
            )
            groups.append((left, right))
            selected_ids.update((left.episode_id, right.episode_id))
    committed_records = []
    required_schedule = []
    for group_index, (left, right) in enumerate(groups):
        member_records = [_episode_record(left), _episode_record(right)]
        schedule = {
            "board_id": left.pool_slot,
            "episode_sequence": target[group_index // groups_per_round],
            "generation_split": split,
            "group_id": int(left.descriptor["generation_matched_group_id"]),
            "members": [
                {
                    "behavior_route_id": item["behavior_route_id"],
                    "focal_seat": item["focal_seat"],
                    "lane": item["lane"],
                    "matched_member": item["matched_member"],
                }
                for item in member_records
            ],
            "pair": group_index % groups_per_round,
            "stratum_id": member_records[0]["stratum_id"],
        }
        required_schedule.append(schedule)
        committed_records.append(
            {
                **schedule,
                "terminal_members": member_records,
            }
        )
    scratch = [
        _episode_record(item) for item in episodes if item.episode_id not in selected_ids
    ]
    replay = _replay_attestation(spool, episodes)
    replay_records = replay["terminal_catalog"]
    committed_terminal_records = [
        member
        for group in committed_records
        for member in group["terminal_members"]
    ]
    if replay_records != sorted(
        [*committed_terminal_records, *scratch],
        key=lambda item: (item["end_sequence"], item["end_tick"], item["lane"]),
    ):
        # E.episode_catalog has a stronger deterministic order than the compact
        # projection above; set equality and disjointness are the real invariant.
        replay_ids = {item["episode_id"] for item in replay_records}
        committed_ids = {item["episode_id"] for item in committed_terminal_records}
        scratch_ids = {item["episode_id"] for item in scratch}
        if (
            len(replay_ids) != len(replay_records)
            or len(committed_ids) != len(committed_terminal_records)
            or len(scratch_ids) != len(scratch)
            or committed_ids & scratch_ids
            or replay_ids != committed_ids | scratch_ids
        ):
            raise MatchedSourceError(
                "replay terminals are not the committed/scratch disjoint union"
            )
    schema, transition_names = E._transition_schema(spool)
    source_hashes = _source_hashes()
    descriptor = {
        "catalog_exhaustive": True,
        "committed_episode_count": 2 * len(groups),
        "committed_group_catalog": committed_records,
        "committed_group_catalog_sha256": CF.sha256_bytes(
            CF.canonical_json(committed_records)
        ),
        "committed_group_count": len(groups),
        "commit_unit": "one archive containing members 0 and 1",
        "format": FORMAT,
        "generation_split": split,
        "group_schedule": {
            "groups_per_round": groups_per_round,
            "lane_pairing": "adjacent lanes 2p/2p+1",
            "matched_group_formula": "episode_sequence*groups_per_round+pair+1",
            "target_episode_sequences": list(target),
        },
        "no_episode_splitting": True,
        "no_padding": True,
        "production_contract_sha256": context["production_contract_sha256"],
        "replay_attestation": replay,
        "replay_terminal_catalog_sha256": replay["terminal_catalog_sha256"],
        "replay_terminal_count": len(replay_records),
        "required_group_count": len(required_schedule),
        "required_group_schedule": required_schedule,
        "required_group_schedule_sha256": CF.sha256_bytes(
            CF.canonical_json(required_schedule)
        ),
        "rules_sha256": context["rules_sha256"],
        "schema_profile": SCHEMA_PROFILE,
        "schema_sha256": source_schema_sha256(),
        "scratch_terminal_catalog": scratch,
        "scratch_terminal_catalog_sha256": CF.sha256_bytes(
            CF.canonical_json(scratch)
        ),
        "scratch_terminal_count": len(scratch),
        "source_binding_sha256": context["source_binding_sha256"],
        "source_code_root_sha256": CF.sha256_bytes(
            SOURCE_CODE_DOMAIN + CF.canonical_json(source_hashes)
        ),
        "source_code_sha256": source_hashes,
        "source_kind": SOURCE_KIND,
        "stratum_registry_sha256": spool.contract["stratum_registry_sha256"],
        "target_episode_sequences": list(target),
        "transition_schema": schema,
        "version": VERSION,
    }
    contract = {
        **descriptor,
        "contract_sha256": CF.sha256_bytes(CF.canonical_json(descriptor)),
    }
    return validate_run_contract(contract), tuple(groups), transition_names


_CONTRACT_FIELDS = frozenset(
    {
        "catalog_exhaustive",
        "commit_unit",
        "committed_episode_count",
        "committed_group_catalog",
        "committed_group_catalog_sha256",
        "committed_group_count",
        "contract_sha256",
        "format",
        "generation_split",
        "group_schedule",
        "no_episode_splitting",
        "no_padding",
        "production_contract_sha256",
        "replay_attestation",
        "replay_terminal_catalog_sha256",
        "replay_terminal_count",
        "required_group_count",
        "required_group_schedule",
        "required_group_schedule_sha256",
        "rules_sha256",
        "schema_profile",
        "schema_sha256",
        "scratch_terminal_catalog",
        "scratch_terminal_catalog_sha256",
        "scratch_terminal_count",
        "source_binding_sha256",
        "source_code_root_sha256",
        "source_code_sha256",
        "source_kind",
        "stratum_registry_sha256",
        "target_episode_sequences",
        "transition_schema",
        "version",
    }
)


def validate_run_contract(value: Mapping[str, Any]) -> dict[str, Any]:
    """Validate the immutable ABI without opening a lock or mutating files."""

    if not isinstance(value, Mapping) or set(value) != _CONTRACT_FIELDS:
        raise MatchedSourceError("matched source contract fields mismatch")
    result = dict(value)
    unsigned = {name: item for name, item in result.items() if name != "contract_sha256"}
    if result["contract_sha256"] != CF.sha256_bytes(CF.canonical_json(unsigned)):
        raise MatchedSourceError("matched source contract digest mismatch")
    target = result["target_episode_sequences"]
    if (
        result["format"] != FORMAT
        or result["version"] != VERSION
        or result["source_kind"] != SOURCE_KIND
        or result["schema_profile"] != SCHEMA_PROFILE
        or result["schema_sha256"] != source_schema_sha256()
        or result["catalog_exhaustive"] is not True
        or result["no_episode_splitting"] is not True
        or result["no_padding"] is not True
        or not isinstance(target, list)
        or not target
        or any(type(item) is not int or item < 0 for item in target)
        or target != sorted(set(target))
    ):
        raise MatchedSourceError("matched source contract identity/semantics mismatch")
    for name in (
        "contract_sha256",
        "production_contract_sha256",
        "replay_terminal_catalog_sha256",
        "required_group_schedule_sha256",
        "rules_sha256",
        "schema_sha256",
        "scratch_terminal_catalog_sha256",
        "source_binding_sha256",
        "source_code_root_sha256",
        "stratum_registry_sha256",
    ):
        _sha(result[name], name)
    code = result["source_code_sha256"]
    if not isinstance(code, dict) or not code:
        raise MatchedSourceError("matched source code ledger is empty")
    for name, digest in code.items():
        if not isinstance(name, str) or not name:
            raise MatchedSourceError("matched source code path is invalid")
        _sha(digest, f"source_code_sha256.{name}")
    if result["source_code_root_sha256"] != CF.sha256_bytes(
        SOURCE_CODE_DOMAIN + CF.canonical_json(code)
    ):
        raise MatchedSourceError("matched source code root mismatch")
    if code != _source_hashes():
        raise MatchedSourceError("matched source code changed from its contract")
    replay = result["replay_attestation"]
    expected_replay = {
        "chunk_chain",
        "complete_episode_count",
        "contract_sha256",
        "format",
        "generation_split",
        "index_root_sha256",
        "last_index_sha256",
        "next_sequence",
        "progress_sha256",
        "replay_is_nonproduction",
        "snapshot_sha256",
        "terminal_catalog",
        "terminal_catalog_sha256",
        "version",
    }
    if not isinstance(replay, dict) or set(replay) != expected_replay:
        raise MatchedSourceError("replay attestation fields mismatch")
    replay_unsigned = {
        name: item for name, item in replay.items() if name != "snapshot_sha256"
    }
    if replay["snapshot_sha256"] != CF.sha256_bytes(
        SNAPSHOT_DOMAIN + CF.canonical_json(replay_unsigned)
    ):
        raise MatchedSourceError("replay snapshot digest mismatch")
    chain = replay["chunk_chain"]
    if not isinstance(chain, list) or replay["index_root_sha256"] != CF.sha256_bytes(
        CF.canonical_json(chain)
    ):
        raise MatchedSourceError("replay index root mismatch")
    replay_catalog = replay["terminal_catalog"]
    scratch = result["scratch_terminal_catalog"]
    committed = result["committed_group_catalog"]
    required = result["required_group_schedule"]
    if not all(isinstance(item, list) for item in (replay_catalog, scratch, committed, required)):
        raise MatchedSourceError("matched source catalogs must be lists")
    if (
        replay["terminal_catalog_sha256"]
        != CF.sha256_bytes(CF.canonical_json(replay_catalog))
        or result["replay_terminal_catalog_sha256"]
        != replay["terminal_catalog_sha256"]
        or result["scratch_terminal_catalog_sha256"]
        != CF.sha256_bytes(CF.canonical_json(scratch))
        or result["committed_group_catalog_sha256"]
        != CF.sha256_bytes(CF.canonical_json(committed))
        or result["required_group_schedule_sha256"]
        != CF.sha256_bytes(CF.canonical_json(required))
    ):
        raise MatchedSourceError("matched source catalog digest mismatch")
    integer_counts = {
        "committed_episode_count": result["committed_episode_count"],
        "committed_group_count": result["committed_group_count"],
        "replay_terminal_count": result["replay_terminal_count"],
        "required_group_count": result["required_group_count"],
        "scratch_terminal_count": result["scratch_terminal_count"],
    }
    if any(type(item) is not int or item < 0 for item in integer_counts.values()):
        raise MatchedSourceError("matched source catalog count is invalid")
    if (
        result["required_group_count"] != len(required)
        or result["committed_group_count"] != len(committed)
        or result["committed_group_count"] != result["required_group_count"]
        or result["committed_episode_count"] != 2 * len(committed)
        or result["replay_terminal_count"] != len(replay_catalog)
        or replay["complete_episode_count"] != len(replay_catalog)
        or result["scratch_terminal_count"] != len(scratch)
    ):
        raise MatchedSourceError("matched source catalog count mismatch")
    schedule_projection = [
        {name: item for name, item in group.items() if name != "terminal_members"}
        for group in committed
    ]
    if schedule_projection != required:
        raise MatchedSourceError("committed catalog differs from required group schedule")
    schedule = result["group_schedule"]
    groups_per_round = (
        schedule.get("groups_per_round") if isinstance(schedule, dict) else None
    )
    if (
        not isinstance(schedule, dict)
        or schedule.get("target_episode_sequences") != target
        or type(groups_per_round) is not int
        or groups_per_round <= 0
        or groups_per_round * len(target) != len(required)
    ):
        raise MatchedSourceError("matched source group schedule summary mismatch")
    expected_episode_sequences = [
        episode_sequence
        for episode_sequence in target
        for _ in range(groups_per_round)
    ]
    expected_pairs = [
        pair for _ in target for pair in range(groups_per_round)
    ]
    expected_group_ids = [
        episode_sequence * groups_per_round + pair + 1
        for episode_sequence in target
        for pair in range(groups_per_round)
    ]
    group_ids = [item.get("group_id") for item in required]
    if (
        group_ids != expected_group_ids
        or [item.get("episode_sequence") for item in required]
        != expected_episode_sequences
        or [item.get("pair") for item in required] != expected_pairs
        or any(item.get("generation_split") != result["generation_split"] for item in required)
    ):
        raise MatchedSourceError("required matched-group schedule is not canonical")
    committed_terminals = [
        member
        for group in committed
        for member in group.get("terminal_members", [])
    ]
    replay_ids = [item.get("episode_id") for item in replay_catalog]
    committed_ids = [item.get("episode_id") for item in committed_terminals]
    scratch_ids = [item.get("episode_id") for item in scratch]
    for label, values in (
        ("replay", replay_ids),
        ("committed", committed_ids),
        ("scratch", scratch_ids),
    ):
        if (
            any(not isinstance(item, str) or CF.SHA256_RE.fullmatch(item) is None for item in values)
            or len(values) != len(set(values))
        ):
            raise MatchedSourceError(f"{label} terminal catalog IDs are invalid")
    if set(committed_ids) & set(scratch_ids) or set(replay_ids) != set(committed_ids) | set(scratch_ids):
        raise MatchedSourceError(
            "replay terminals are not the committed/scratch disjoint union"
        )
    replay_by_id = {item["episode_id"]: item for item in replay_catalog}
    if any(replay_by_id[item["episode_id"]] != item for item in [*committed_terminals, *scratch]):
        raise MatchedSourceError("terminal catalog partition changes a replay record")
    transition_schema = result["transition_schema"]
    if not isinstance(transition_schema, dict) or not transition_schema:
        raise MatchedSourceError("matched source transition schema is empty")
    return result


def validate_group_archive(
    arrays: Mapping[str, Any],
    contract: Mapping[str, Any],
    *,
    sequence: int,
    previous_entry_sha256: str | None,
) -> dict[str, Any]:
    """Validate one whole-group archive without opening a writer or lock."""

    bound = validate_run_contract(contract)
    if type(sequence) is not int or not 0 <= sequence < bound["required_group_count"]:
        raise MatchedSourceError("matched group archive sequence is out of range")
    if previous_entry_sha256 is not None:
        _sha(previous_entry_sha256, "previous_entry_sha256")
    expected_names = set(bound["transition_schema"]) | {
        SOURCE_METADATA_MEMBER,
        E.EPISODES_MEMBER,
        E.OFFSETS_MEMBER,
    }
    if set(arrays) != expected_names:
        raise MatchedSourceError("matched group archive members differ from schema")
    metadata = CF.decode_metadata(np.asarray(arrays[SOURCE_METADATA_MEMBER]))
    expected_group = bound["committed_group_catalog"][sequence]
    expected_metadata = {
        "actor_turns": 2 * int(metadata.get("transitions", -1)),
        "board_id": expected_group["board_id"],
        "catalog_exhaustive": True,
        "contract_sha256": bound["contract_sha256"],
        "episode_count": 2,
        "episode_ids": [
            item["episode_id"] for item in expected_group["terminal_members"]
        ],
        "format": FORMAT,
        "generation_matched_group_id": expected_group["group_id"],
        "generation_split": bound["generation_split"],
        "no_padding": True,
        "previous_entry_sha256": previous_entry_sha256,
        "sequence": sequence,
        "source_kind": SOURCE_KIND,
        "stratum_id": expected_group["stratum_id"],
        "transitions": metadata.get("transitions"),
        "version": VERSION,
    }
    if metadata != expected_metadata:
        raise MatchedSourceError("matched group archive metadata mismatch")
    transitions = metadata["transitions"]
    if type(transitions) is not int or transitions <= 0:
        raise MatchedSourceError("matched group transition count is invalid")
    offsets = np.asarray(arrays[E.OFFSETS_MEMBER])
    if (
        offsets.dtype != np.dtype(np.uint32)
        or offsets.ndim != 1
        or offsets.size != 3
        or int(offsets[0]) != 0
        or not 0 < int(offsets[1]) < int(offsets[2]) == transitions
    ):
        raise MatchedSourceError("matched group offsets are not two exact episodes")
    descriptors = CF.decode_metadata(np.asarray(arrays[E.EPISODES_MEMBER])).get(
        "episodes"
    )
    if not isinstance(descriptors, list) or len(descriptors) != 2:
        raise MatchedSourceError("matched group descriptor count is not two")
    scratch_ids = {
        item["episode_id"] for item in bound["scratch_terminal_catalog"]
    }
    for member, (descriptor, terminal) in enumerate(
        zip(descriptors, expected_group["terminal_members"], strict=True)
    ):
        expected_descriptor_fields = {
            "episode_id",
            "ordinal",
            "source",
            "transition_payload_sha256",
            "transition_start",
            "transition_stop",
        }
        if not isinstance(descriptor, dict) or set(descriptor) != expected_descriptor_fields:
            raise MatchedSourceError("matched episode descriptor fields mismatch")
        start, stop = int(offsets[member]), int(offsets[member + 1])
        source = descriptor["source"]
        if (
            descriptor["episode_id"] != terminal["episode_id"]
            or descriptor["episode_id"] in scratch_ids
            or descriptor["ordinal"] != 2 * sequence + member
            or descriptor["transition_start"] != start
            or descriptor["transition_stop"] != stop
            or not isinstance(source, dict)
            or CF.sha256_bytes(CF.canonical_json(source))
            != terminal["source_descriptor_sha256"]
        ):
            raise MatchedSourceError("matched episode descriptor differs from replay terminal")
        direct_checks = {
            "episode_lane": terminal["lane"],
            "episode_sequence": terminal["episode_sequence"],
            "generation_focal_seat": member,
            "generation_matched_group_id": expected_group["group_id"],
            "generation_matched_member": member,
            "generation_provenance_id": G.PROVENANCE_GENERATED,
            "pool_slot": expected_group["board_id"],
        }
        for name, expected in direct_checks.items():
            if np.any(np.asarray(arrays[name])[start:stop] != expected):
                raise MatchedSourceError(f"matched episode {name} is not sticky")
        if np.any(
            np.asarray(arrays["behavior_route_id"])[start:stop]
            != np.asarray(terminal["behavior_route_id"])
        ):
            raise MatchedSourceError("matched episode route differs from schedule")
        if np.any(
            np.asarray(arrays["generation_stratum_id"])[start:stop]
            != terminal["stratum_id"]
        ):
            raise MatchedSourceError("matched episode stratum differs from schedule")
        steps = np.asarray(arrays["episode_step"])[start:stop]
        reset = np.asarray(arrays["episode_reset"])[start:stop]
        terminated = np.asarray(arrays["terminated"], dtype=bool)[start:stop]
        truncated = np.asarray(arrays["truncated"], dtype=bool)[start:stop]
        winner = np.asarray(arrays["winner"])[start:stop]
        if (
            not np.array_equal(steps.astype(np.int64), np.arange(stop - start))
            or int(reset[0]) != 1
            or np.any(reset[1:] != 0)
            or np.any((terminated | truncated)[:-1])
            or not bool((terminated | truncated)[-1])
            or np.any(terminated & truncated)
            or bool(terminated[-1]) != (terminal["terminal_kind"] == "terminated")
            or int(winner[-1]) != terminal["winner"]
        ):
            raise MatchedSourceError("matched episode chronology/terminal mismatch")
        payload = {
            name: np.ascontiguousarray(np.asarray(arrays[name])[start:stop])
            for name in bound["transition_schema"]
        }
        if descriptor["transition_payload_sha256"] != CF.array_payload_sha256(payload):
            raise MatchedSourceError("matched episode transition payload digest mismatch")
    for name, schema in bound["transition_schema"].items():
        value = np.asarray(arrays[name])
        if (
            value.shape != (transitions, *schema["tail_shape"])
            or value.dtype.newbyteorder("<").str != schema["dtype"]
        ):
            raise MatchedSourceError(f"matched transition schema differs for {name}")
    return metadata


def _entry_descriptor(
    arrays: Mapping[str, np.ndarray],
    attestation: Mapping[str, Any],
    *,
    contract: Mapping[str, Any],
    sequence: int,
    previous_entry_sha256: str | None,
) -> dict[str, Any]:
    metadata = validate_group_archive(
        arrays,
        contract,
        sequence=sequence,
        previous_entry_sha256=previous_entry_sha256,
    )
    descriptor = {
        "actor_turns": metadata["actor_turns"],
        "archive": dict(attestation),
        "board_id": metadata["board_id"],
        "contract_sha256": metadata["contract_sha256"],
        "episode_ids": metadata["episode_ids"],
        "generation_split": metadata["generation_split"],
        "generation_matched_group_id": metadata["generation_matched_group_id"],
        "previous_entry_sha256": metadata["previous_entry_sha256"],
        "sequence": metadata["sequence"],
        "stratum_id": metadata["stratum_id"],
        "transitions": metadata["transitions"],
    }
    return {
        **descriptor,
        "entry_sha256": CF.sha256_bytes(ENTRY_DOMAIN + CF.canonical_json(descriptor)),
    }


_PROGRESS_FIELDS = frozenset(
    {
        "complete",
        "content_root_sha256",
        "contract_sha256",
        "entries",
        "format",
        "version",
    }
)


def _content_root(
    contract: Mapping[str, Any], entries: Sequence[Mapping[str, Any]]
) -> str:
    content = CF.sha256_bytes(
        CONTENT_DOMAIN + contract["contract_sha256"].encode("ascii")
    )
    for entry in entries:
        content = CF.sha256_bytes(
            CONTENT_DOMAIN
            + content.encode("ascii")
            + entry["entry_sha256"].encode("ascii")
        )
    return content


def _expected_manifest(
    contract: Mapping[str, Any], entries: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    descriptor = {
        "actor_turns": sum(int(item["actor_turns"]) for item in entries),
        "catalog_exhaustive": True,
        "committed_group_catalog_sha256": contract[
            "committed_group_catalog_sha256"
        ],
        "complete": True,
        "content_root_sha256": _content_root(contract, entries),
        "contract_sha256": contract["contract_sha256"],
        "episode_count": 2 * len(entries),
        "format": FORMAT,
        "group_count": len(entries),
        "no_padding": True,
        "production_admissible": False,
        "replay_snapshot_sha256": contract["replay_attestation"][
            "snapshot_sha256"
        ],
        "replay_terminal_catalog_sha256": contract[
            "replay_terminal_catalog_sha256"
        ],
        "replay_terminal_count": contract["replay_terminal_count"],
        "required_group_count": contract["required_group_count"],
        "required_group_schedule_sha256": contract[
            "required_group_schedule_sha256"
        ],
        "scratch_terminal_catalog_sha256": contract[
            "scratch_terminal_catalog_sha256"
        ],
        "scratch_terminal_count": contract["scratch_terminal_count"],
        "source_kind": SOURCE_KIND,
        "transitions": sum(int(item["transitions"]) for item in entries),
        "version": VERSION,
    }
    return {
        **descriptor,
        "manifest_sha256": CF.sha256_bytes(CF.canonical_json(descriptor)),
    }


def validate_manifest(
    value: Mapping[str, Any],
    contract: Mapping[str, Any],
    entries: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Validate a complete manifest against its authenticated entry chain."""

    bound = validate_run_contract(contract)
    expected = _expected_manifest(bound, entries)
    if not isinstance(value, Mapping) or dict(value) != expected:
        raise MatchedSourceError("matched source manifest differs from its entry chain")
    if (
        expected["group_count"] != bound["required_group_count"]
        or expected["episode_count"] != bound["committed_episode_count"]
    ):
        raise MatchedSourceError("matched source manifest is not catalog exhaustive")
    return expected


def _validate_progress_value(
    value: Mapping[str, Any], contract: Mapping[str, Any]
) -> dict[str, Any]:
    if not isinstance(value, Mapping) or set(value) != _PROGRESS_FIELDS:
        raise MatchedSourceError("matched source progress fields mismatch")
    progress = dict(value)
    if (
        progress["format"] != FORMAT
        or progress["version"] != VERSION
        or progress["contract_sha256"] != contract["contract_sha256"]
        or type(progress["complete"]) is not bool
        or not isinstance(progress["entries"], list)
        or len(progress["entries"]) > contract["required_group_count"]
    ):
        raise MatchedSourceError("matched source progress identity/count mismatch")
    if progress["complete"] and len(progress["entries"]) != contract[
        "required_group_count"
    ]:
        raise MatchedSourceError("complete matched source omits a required group")
    return progress


def _validate_inventory(root: Path, *, next_sequence: int, complete: bool) -> None:
    directory = root / GROUP_DIRECTORY
    if not directory.is_dir() or directory.is_symlink():
        raise MatchedSourceError("matched source group directory is missing or unsafe")
    files = list(directory.iterdir())
    if not all(path.is_file() and not path.is_symlink() for path in files):
        raise MatchedSourceError("matched source inventory contains an unsafe member")
    expected = {group_name(index) for index in range(next_sequence)}
    actual = {path.name for path in files}
    allowed = expected if complete else expected | {group_name(next_sequence)}
    if not expected <= actual or not actual <= allowed:
        raise MatchedSourceError("unexpected matched source archive inventory")


def _authenticate_entries(
    root: Path,
    contract: Mapping[str, Any],
    entries: Sequence[Mapping[str, Any]],
) -> str:
    prior: str | None = None
    for sequence, entry in enumerate(entries):
        if not isinstance(entry, Mapping):
            raise MatchedSourceError("matched source entry is not an object")
        if entry.get("sequence") != sequence or entry.get(
            "previous_entry_sha256"
        ) != prior:
            raise MatchedSourceError("matched source entry chain is broken")
        archive = entry.get("archive")
        if not isinstance(archive, Mapping):
            raise MatchedSourceError("matched source archive attestation is missing")
        path = root / GROUP_DIRECTORY / group_name(sequence)
        arrays = CF.load_archive(path, expected_sha256=archive.get("sha256"))
        if CF.array_payload_sha256(arrays) != archive.get("payload_sha256"):
            raise MatchedSourceError("matched source archive payload hash mismatch")
        rebuilt = _entry_descriptor(
            arrays,
            archive,
            contract=contract,
            sequence=sequence,
            previous_entry_sha256=prior,
        )
        if dict(entry) != rebuilt:
            raise MatchedSourceError("matched source entry differs from its archive")
        prior = rebuilt["entry_sha256"]
    return _content_root(contract, entries)


def validate_progress(
    root: Path | str,
    contract: Mapping[str, Any] | None = None,
    *,
    require_complete: bool | None = None,
) -> dict[str, Any]:
    """Authenticate a source snapshot read-only, without taking its writer lock."""

    source = Path(root)
    if not source.is_dir() or source.is_symlink():
        raise MatchedSourceError("matched source root is missing or unsafe")
    persisted = validate_run_contract(CF.load_json(source / RUN_FILE))
    if contract is not None and persisted != validate_run_contract(contract):
        raise MatchedSourceError("matched source contract differs from requested contract")
    progress = _validate_progress_value(
        CF.load_json(source / PROGRESS_FILE), persisted
    )
    if require_complete is not None and progress["complete"] is not require_complete:
        raise MatchedSourceError("matched source completion state differs from request")
    content = _authenticate_entries(source, persisted, progress["entries"])
    _validate_inventory(
        source,
        next_sequence=len(progress["entries"]),
        complete=progress["complete"],
    )
    expected_content = content if progress["complete"] else None
    if progress["content_root_sha256"] != expected_content:
        raise MatchedSourceError("matched source content root mismatch")
    manifest_path = source / MANIFEST_FILE
    if progress["complete"]:
        if not manifest_path.is_file() or manifest_path.is_symlink():
            raise MatchedSourceError("complete matched source lacks its manifest")
        validate_manifest(CF.load_json(manifest_path), persisted, progress["entries"])
    elif manifest_path.exists() or manifest_path.is_symlink():
        raise MatchedSourceError("incomplete matched source has a manifest")
    return progress


def source_snapshot_descriptor(root: Path | str) -> dict[str, Any]:
    """Return the canonical immutable descriptor for a complete matched source."""

    source = Path(root)
    contract = validate_run_contract(CF.load_json(source / RUN_FILE))
    progress = validate_progress(source, contract, require_complete=True)
    manifest = validate_manifest(
        CF.load_json(source / MANIFEST_FILE), contract, progress["entries"]
    )
    descriptor = {
        "actor_turns": manifest["actor_turns"],
        "committed_group_catalog_sha256": contract[
            "committed_group_catalog_sha256"
        ],
        "content_root_sha256": manifest["content_root_sha256"],
        "contract_sha256": contract["contract_sha256"],
        "episode_count": manifest["episode_count"],
        "format": FORMAT,
        "generation_split": contract["generation_split"],
        "manifest_sha256": manifest["manifest_sha256"],
        "required_group_count": contract["required_group_count"],
        "source_kind": SOURCE_KIND,
        "stratum_registry_sha256": contract["stratum_registry_sha256"],
        "transitions": manifest["transitions"],
        "version": VERSION,
    }
    return {
        **descriptor,
        "snapshot_sha256": CF.sha256_bytes(
            SNAPSHOT_DOMAIN + CF.canonical_json(descriptor)
        ),
    }


class MatchedSourceWriter(AbstractContextManager["MatchedSourceWriter"]):
    """Hash-chained writer whose only append unit is a two-member group."""

    def __init__(self, root: Path | str, contract: Mapping[str, Any], *, resume: bool):
        self.root = Path(root)
        self.contract = validate_run_contract(contract)
        if resume:
            if not self.root.is_dir() or self.root.is_symlink():
                raise MatchedSourceError("matched source resume root is missing or unsafe")
        else:
            if self.root.exists() or self.root.is_symlink():
                raise MatchedSourceError("fresh matched source root already exists")
            self.root.mkdir(parents=True)
            (self.root / GROUP_DIRECTORY).mkdir()
        self._lock = open(self.root / LOCK_FILE, "a+b")
        try:
            fcntl.flock(self._lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            if resume:
                if validate_run_contract(CF.load_json(self.root / RUN_FILE)) != self.contract:
                    raise MatchedSourceError("matched source resume contract mismatch")
                self.progress = CF.load_json(self.root / PROGRESS_FILE)
            else:
                CF.write_json_atomic(self.root / RUN_FILE, self.contract, replace=False)
                self.progress = {
                    "complete": False,
                    "content_root_sha256": None,
                    "contract_sha256": self.contract["contract_sha256"],
                    "entries": [],
                    "format": FORMAT,
                    "version": VERSION,
                }
                CF.write_json_atomic(self.root / PROGRESS_FILE, self.progress, replace=False)
            self._authenticate()
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        if getattr(self, "_lock", None) is not None:
            fcntl.flock(self._lock.fileno(), fcntl.LOCK_UN)
            self._lock.close()
            self._lock = None

    def __exit__(self, *_args) -> None:
        self.close()

    @property
    def next_sequence(self) -> int:
        return len(self.progress["entries"])

    @property
    def last_entry_sha256(self) -> str | None:
        if not self.progress["entries"]:
            return None
        return self.progress["entries"][-1]["entry_sha256"]

    def _path(self, sequence: int) -> Path:
        return self.root / GROUP_DIRECTORY / group_name(sequence)

    def _authenticate(self) -> None:
        self.progress = _validate_progress_value(self.progress, self.contract)
        content = _authenticate_entries(
            self.root, self.contract, self.progress["entries"]
        )
        manifest = self.root / MANIFEST_FILE
        if not self.progress["complete"] and manifest.exists():
            # complete() intentionally publishes the immutable manifest first.
            # A crash in that window is adopted only when every required entry,
            # the exact inventory, and the byte-identical manifest authenticate.
            if manifest.is_symlink() or self.next_sequence != self.contract[
                "required_group_count"
            ]:
                raise MatchedSourceError("incomplete matched source has an early manifest")
            _validate_inventory(
                self.root, next_sequence=self.next_sequence, complete=True
            )
            validate_manifest(
                CF.load_json(manifest), self.contract, self.progress["entries"]
            )
            self.progress = {
                **self.progress,
                "complete": True,
                "content_root_sha256": content,
            }
            CF.write_json_atomic(self.root / PROGRESS_FILE, self.progress)
        _validate_inventory(
            self.root,
            next_sequence=self.next_sequence,
            complete=self.progress["complete"],
        )
        expected_content = content if self.progress["complete"] else None
        if self.progress["content_root_sha256"] != expected_content:
            raise MatchedSourceError("matched source content root mismatch")
        if self.progress["complete"]:
            if not manifest.is_file() or manifest.is_symlink():
                raise MatchedSourceError("complete matched source lacks its manifest")
            validate_manifest(
                CF.load_json(manifest), self.contract, self.progress["entries"]
            )
        elif manifest.exists() or manifest.is_symlink():
            raise MatchedSourceError("incomplete matched source has a manifest")

    def append(self, sequence: int, arrays: Mapping[str, np.ndarray]) -> dict[str, Any]:
        if self.progress["complete"]:
            raise MatchedSourceError("cannot append to a complete matched source")
        if sequence != self.next_sequence:
            raise MatchedSourceError("matched groups must commit consecutively")
        offsets = np.asarray(arrays.get(E.OFFSETS_MEMBER))
        descriptors = CF.decode_metadata(np.asarray(arrays[E.EPISODES_MEMBER])).get("episodes")
        if offsets.ndim != 1 or offsets.dtype != np.dtype(np.uint32) or offsets.size != 3:
            raise MatchedSourceError("matched group must contain exactly two offsets")
        if not isinstance(descriptors, list) or len(descriptors) != 2:
            raise MatchedSourceError("matched group must contain exactly two descriptors")
        sources = [item.get("source") for item in descriptors]
        if (
            any(not isinstance(item, dict) for item in sources)
            or [int(item["generation_matched_member"]) for item in sources] != [0, 1]
            or len({int(item["generation_matched_group_id"]) for item in sources}) != 1
        ):
            raise MatchedSourceError("matched archive is not an atomic member0/member1 pair")
        expected_payload = CF.array_payload_sha256(arrays)
        path = self._path(sequence)
        if path.exists() or path.is_symlink():
            packed = CF.load_archive(path)
            if CF.array_payload_sha256(packed) != expected_payload:
                raise MatchedSourceError("uncommitted matched group collision")
            arrays = packed
            attestation = {
                "bytes": path.stat().st_size,
                "path": path.name,
                "payload_sha256": expected_payload,
                "sha256": CF.file_sha256(path),
            }
        else:
            attestation = CF.write_archive_atomic(path, arrays, compress=False)
        entry = _entry_descriptor(
            arrays,
            attestation,
            contract=self.contract,
            sequence=sequence,
            previous_entry_sha256=self.last_entry_sha256,
        )
        self.progress = {**self.progress, "entries": [*self.progress["entries"], entry]}
        CF.write_json_atomic(self.root / PROGRESS_FILE, self.progress)
        return entry

    def complete(self) -> dict[str, Any]:
        expected_groups = int(self.contract["required_group_count"])
        if self.next_sequence != expected_groups:
            raise MatchedSourceError("cannot complete before every target group commits")
        entries = self.progress["entries"]
        manifest = _expected_manifest(self.contract, entries)
        path = self.root / MANIFEST_FILE
        if path.exists() or path.is_symlink():
            if path.is_symlink() or CF.load_json(path) != manifest:
                raise MatchedSourceError("matched source manifest collision")
        else:
            CF.write_json_atomic(path, manifest, replace=False)
        self.progress = {
            **self.progress,
            "complete": True,
            "content_root_sha256": manifest["content_root_sha256"],
        }
        CF.write_json_atomic(self.root / PROGRESS_FILE, self.progress)
        return manifest


def _materialize_group(
    spool: S.CompleteEpisodeSpool,
    pair: tuple[E.EpisodeRef, E.EpisodeRef],
    *,
    contract: Mapping[str, Any],
    transition_names: Sequence[str],
    sequence: int,
    previous_entry_sha256: str | None,
) -> dict[str, np.ndarray]:
    canonical_pair = tuple(
        replace(item, ordinal=2 * sequence + member)
        for member, item in enumerate(pair)
    )
    plan = E.EpisodeShardPlan(
        sequence=sequence,
        episodes=canonical_pair,
        transitions=sum(item.transitions for item in canonical_pair),
    )
    compatibility = {
        "contract_sha256": contract["contract_sha256"],
        "source_snapshot": {
            "snapshot_sha256": contract["replay_attestation"]["snapshot_sha256"]
        },
        "transition_schema": contract["transition_schema"],
    }
    arrays = E.materialize_plan(
        spool,
        plan,
        contract=compatibility,
        transition_names=transition_names,
        previous_entry_sha256=previous_entry_sha256,
    )
    arrays = dict(arrays)
    arrays.pop(E.METADATA_MEMBER)
    expected_group = contract["committed_group_catalog"][sequence]
    arrays[SOURCE_METADATA_MEMBER] = CF.metadata_array(
        {
            "actor_turns": 2 * plan.transitions,
            "board_id": expected_group["board_id"],
            "catalog_exhaustive": True,
            "contract_sha256": contract["contract_sha256"],
            "episode_count": 2,
            "episode_ids": [item.episode_id for item in canonical_pair],
            "format": FORMAT,
            "generation_matched_group_id": expected_group["group_id"],
            "generation_split": contract["generation_split"],
            "no_padding": True,
            "previous_entry_sha256": previous_entry_sha256,
            "sequence": sequence,
            "source_kind": SOURCE_KIND,
            "stratum_id": expected_group["stratum_id"],
            "transitions": plan.transitions,
            "version": VERSION,
        }
    )
    return arrays


def commit_matched_source(
    replay_root: Path | str,
    destination: Path | str,
    *,
    target_episode_sequences: Sequence[int] = (0,),
    production_context: Mapping[str, Any] | None = None,
    resume: bool,
) -> dict[str, Any]:
    """Commit or exactly resume the predeclared target matched groups."""

    replay_root = Path(replay_root)
    spool_contract = CF.load_json(replay_root / S.RUN_FILE)
    with S.CompleteEpisodeSpool(replay_root, spool_contract, resume=True) as spool:
        context = (
            production_context_from_replay_root(replay_root, spool.contract)
            if production_context is None
            else _validate_production_context(production_context)
        )
        contract, groups, names = build_contract(
            spool,
            target_episode_sequences=target_episode_sequences,
            production_context=context,
        )
        with MatchedSourceWriter(destination, contract, resume=resume) as writer:
            if writer.progress["complete"]:
                if writer.next_sequence != len(groups):
                    raise MatchedSourceError("completed matched source group count mismatch")
                return CF.load_json(Path(destination) / MANIFEST_FILE)
            while writer.next_sequence < len(groups):
                sequence = writer.next_sequence
                arrays = _materialize_group(
                    spool,
                    groups[sequence],
                    contract=contract,
                    transition_names=names,
                    sequence=sequence,
                    previous_entry_sha256=writer.last_entry_sha256,
                )
                writer.append(sequence, arrays)
            return writer.complete()


__all__ = [
    "FORMAT",
    "GROUP_DIRECTORY",
    "LOCK_FILE",
    "MANIFEST_FILE",
    "MatchedSourceError",
    "MatchedSourceWriter",
    "PROGRESS_FILE",
    "RUN_FILE",
    "SOURCE_METADATA_MEMBER",
    "SOURCE_KIND",
    "VERSION",
    "build_contract",
    "commit_matched_source",
    "group_name",
    "production_context_from_replay_root",
    "source_schema_manifest",
    "source_schema_sha256",
    "source_snapshot_descriptor",
    "validate_group_archive",
    "validate_manifest",
    "validate_progress",
    "validate_run_contract",
]
