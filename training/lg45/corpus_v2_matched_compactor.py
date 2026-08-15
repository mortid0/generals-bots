"""Identity compaction from the atomic matched source to episode-major shards.

The matched source is the production provenance boundary.  This adapter does
not select, pad, reorder, or rewrite transitions: group ``N`` becomes episode
compaction shard ``N`` with the same two descriptors, offsets, and transition
payload.  Only the container metadata changes to the established episode-major
ABI consumed by the label publisher.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from training.lg45 import corpus_format as CF
from training.lg45 import corpus_v2_episode_compactor as E
from training.lg45 import corpus_v2_matched_source as M


ORDER = "matched-source-group-sequence-then-member"


class MatchedCompactionError(RuntimeError):
    """The matched source cannot be converted without changing its catalog."""


def _catalog_and_plans(
    root: Path,
    contract: Mapping[str, Any],
    progress: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
    catalog: list[dict[str, Any]] = []
    plans: list[dict[str, Any]] = []
    maximum = 0
    for sequence, entry in enumerate(progress["entries"]):
        path = root / M.GROUP_DIRECTORY / M.group_name(sequence)
        arrays = CF.load_archive(path, expected_sha256=entry["archive"]["sha256"])
        M.validate_group_archive(
            arrays,
            contract,
            sequence=sequence,
            previous_entry_sha256=entry["previous_entry_sha256"],
        )
        descriptors = CF.decode_metadata(arrays[E.EPISODES_MEMBER])["episodes"]
        catalog.extend(
            {
                "episode_id": item["episode_id"],
                "ordinal": item["ordinal"],
                "source": item["source"],
            }
            for item in descriptors
        )
        transitions = int(entry["transitions"])
        maximum = max(maximum, transitions)
        plans.append(
            {
                "episode_ids": [item["episode_id"] for item in descriptors],
                "sequence": sequence,
                "transitions": transitions,
            }
        )
    return catalog, plans, maximum


def build_compaction_contract(
    source_root: Path | str,
) -> tuple[dict[str, Any], tuple[str, ...]]:
    """Bind the exhaustive matched snapshot and its one-group-per-shard plan."""

    source = Path(source_root)
    matched = M.validate_run_contract(CF.load_json(source / M.RUN_FILE))
    progress = M.validate_progress(source, matched, require_complete=True)
    snapshot = M.source_snapshot_descriptor(source)
    catalog, plans, maximum = _catalog_and_plans(source, matched, progress)
    expected_ids = [
        member["episode_id"]
        for group in matched["committed_group_catalog"]
        for member in group["terminal_members"]
    ]
    if [item["episode_id"] for item in catalog] != expected_ids:
        raise MatchedCompactionError(
            "matched compaction catalog differs from the committed source catalog"
        )
    descriptor = {
        "catalog_sha256": CF.sha256_bytes(CF.canonical_json(catalog)),
        "compactor_source_sha256": CF.file_sha256(Path(__file__).resolve()),
        "episode_count": len(catalog),
        "episode_order": ORDER,
        "format": E.FORMAT,
        "max_transitions_per_shard": maximum,
        "no_episode_splitting": True,
        "no_padding": True,
        "plan_sha256": CF.sha256_bytes(CF.canonical_json(plans)),
        "schema_profile": E.SCHEMA_PROFILE,
        "source_snapshot": snapshot,
        "transition_schema": matched["transition_schema"],
        "version": E.VERSION,
    }
    contract = {
        **descriptor,
        "contract_sha256": CF.sha256_bytes(CF.canonical_json(descriptor)),
    }
    return contract, tuple(sorted(matched["transition_schema"]))


def _materialize(
    source_root: Path,
    matched_contract: Mapping[str, Any],
    matched_entry: Mapping[str, Any],
    *,
    compaction_contract: Mapping[str, Any],
    transition_names: Sequence[str],
    sequence: int,
    previous_entry_sha256: str | None,
) -> dict[str, np.ndarray]:
    path = source_root / M.GROUP_DIRECTORY / M.group_name(sequence)
    source = CF.load_archive(
        path, expected_sha256=matched_entry["archive"]["sha256"]
    )
    metadata = M.validate_group_archive(
        source,
        matched_contract,
        sequence=sequence,
        previous_entry_sha256=matched_entry["previous_entry_sha256"],
    )
    result = {
        name: np.ascontiguousarray(np.asarray(source[name]))
        for name in transition_names
    }
    result[E.OFFSETS_MEMBER] = np.ascontiguousarray(
        np.asarray(source[E.OFFSETS_MEMBER])
    )
    result[E.EPISODES_MEMBER] = np.ascontiguousarray(
        np.asarray(source[E.EPISODES_MEMBER])
    )
    result[E.METADATA_MEMBER] = CF.metadata_array(
        {
            "actor_turns": metadata["actor_turns"],
            "contract_sha256": compaction_contract["contract_sha256"],
            "episode_count": 2,
            "episode_order": ORDER,
            "format": E.FORMAT,
            "no_padding": True,
            "previous_entry_sha256": previous_entry_sha256,
            "schema_profile": E.SCHEMA_PROFILE,
            "sequence": sequence,
            "source_snapshot_sha256": compaction_contract["source_snapshot"][
                "snapshot_sha256"
            ],
            "transitions": metadata["transitions"],
            "version": E.VERSION,
        }
    )
    return result


def compact_matched_source(
    source_root: Path | str,
    destination: Path | str,
    *,
    resume: bool,
) -> dict[str, Any]:
    """Identity-compact or exactly resume one immutable matched snapshot."""

    source = Path(source_root)
    matched = M.validate_run_contract(CF.load_json(source / M.RUN_FILE))
    matched_progress = M.validate_progress(source, matched, require_complete=True)
    contract, names = build_compaction_contract(source)
    with E.EpisodeMajorWriter(destination, contract, resume=resume) as writer:
        if writer.progress["complete"]:
            if writer.next_sequence != len(matched_progress["entries"]):
                raise MatchedCompactionError(
                    "complete matched compaction omits a source group"
                )
            return CF.load_json(Path(destination) / E.MANIFEST_FILE)
        while writer.next_sequence < len(matched_progress["entries"]):
            sequence = writer.next_sequence
            arrays = _materialize(
                source,
                matched,
                matched_progress["entries"][sequence],
                compaction_contract=contract,
                transition_names=names,
                sequence=sequence,
                previous_entry_sha256=writer.last_entry_sha256,
            )
            writer.append(sequence, arrays)
        manifest = writer.complete(plan_count=len(matched_progress["entries"]))
        if (
            manifest["episode_count"] != matched["committed_episode_count"]
            or manifest["transitions"]
            != M.source_snapshot_descriptor(source)["transitions"]
        ):
            raise MatchedCompactionError(
                "matched compaction totals differ from its exhaustive source"
            )
        return manifest


__all__ = [
    "MatchedCompactionError",
    "ORDER",
    "build_compaction_contract",
    "compact_matched_source",
]
