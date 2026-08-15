"""Bounded shard-zero profiling for public threat witnesses.

This module is deliberately outside every corpus/admission path.  It opens only
the public members of one authenticated episode-major archive, gives each
worker one defender prefix and that defender's own past-action column, and
discards all search states after emitting aggregate engineering evidence.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
import multiprocessing
import os
from pathlib import Path
import resource
import time
from typing import Any, Mapping, Sequence

import numpy as np

from training.lg45 import corpus_format as CF
from training.lg45 import corpus_v2_episode_compactor as E
from training.lg45 import corpus_v2_oracle_profiler as O
from training.lg45 import corpus_v2_threat_witness as T


FORMAT = "lg45-public-threat-witness-shard-profile"
VERSION = 1
REPORT_DOMAIN = b"generals-bots-lg45-public-threat-witness-profile-v1\0"
PUBLIC_ARCHIVE_MEMBERS = (
    "actions",
    "episode_offsets",
    "wire_army",
    "wire_my_army",
    "wire_my_land",
    "wire_opp_army",
    "wire_opp_land",
    "wire_owner",
    "wire_turn",
    "wire_type",
)
SEARCH_PUBLIC_MEMBERS = tuple(
    name for name in PUBLIC_ARCHIVE_MEMBERS if name != "episode_offsets"
)
PHASES = (
    "turns_0_49",
    "turns_50_199",
    "turns_200_499",
    "turns_500_799",
    "turns_800_1199",
)


class ThreatProfileError(RuntimeError):
    """An authenticated source, public selector, or bounded search failed."""


@dataclass(frozen=True)
class ThreatTarget:
    selection_index: int
    episode_index: int
    episode_id: str
    start: int
    stop: int
    defender_seat: int
    tick: int
    phase: str
    public_payload_sha256: str

    def descriptor(self) -> dict[str, Any]:
        return asdict(self)


def _source_hashes() -> dict[str, str]:
    root = Path(__file__).resolve().parents[2]
    names = (
        "scripts/lg45_profile_threat_witness.py",
        "training/lg45/corpus_format.py",
        "training/lg45/corpus_v2_bounded_oracle.py",
        "training/lg45/corpus_v2_exact_subset_oracle.py",
        "training/lg45/corpus_v2_generals_oracle.py",
        "training/lg45/corpus_v2_public_witness.py",
        "training/lg45/corpus_v2_sampler_support.py",
        "training/lg45/corpus_v2_threat_profiler.py",
        "training/lg45/corpus_v2_threat_witness.py",
    )
    return {name: CF.file_sha256(root / name) for name in names}


def _load_selected_members(path: Path) -> dict[str, np.ndarray]:
    try:
        with np.load(path, allow_pickle=False) as archive:
            if not set(PUBLIC_ARCHIVE_MEMBERS) <= set(archive.files):
                raise ThreatProfileError("source shard lacks the public profiler ABI")
            # NpzFile is lazy.  No privileged member is indexed here.
            return {
                name: np.ascontiguousarray(archive[name])
                for name in PUBLIC_ARCHIVE_MEMBERS
            }
    except (OSError, ValueError) as error:
        raise ThreatProfileError(f"public shard load failed: {error}") from error


def _history_from_loaded(
    arrays: Mapping[str, np.ndarray],
    target: ThreatTarget,
    *,
    source_sha256: str,
) -> T.DefenderPublicHistory:
    end = target.start + target.tick + 1
    seat = target.defender_seat
    values = {
        name: np.asarray(arrays[name])[target.start:end, seat].copy()
        for name in SEARCH_PUBLIC_MEMBERS
        if name != "actions"
    }
    # Only this defender's own past-action column survives the archive loader.
    values["own_actions"] = np.asarray(arrays["actions"])[
        target.start : end - 1, seat
    ].copy()
    return T.DefenderPublicHistory(
        **values,
        defender_seat=seat,
        episode_id=target.episode_id,
        source_public_sha256=source_sha256,
    )


def _scan_candidates(
    arrays: Mapping[str, np.ndarray],
    *,
    episode_ids: Sequence[str],
    source_sha256: str,
    horizon: int,
    max_targets_per_phase: int,
) -> tuple[dict[str, int], tuple[ThreatTarget, ...]]:
    offsets = np.asarray(arrays["episode_offsets"])
    if (
        offsets.ndim != 1
        or len(offsets) != len(episode_ids) + 1
        or int(offsets[0]) != 0
        or np.any(np.diff(offsets) <= 0)
    ):
        raise ThreatProfileError("episode offsets differ from source catalog")
    candidates: dict[str, list[dict[str, Any]]] = {phase: [] for phase in PHASES}
    for episode_index, episode_id in enumerate(episode_ids):
        start, stop = int(offsets[episode_index]), int(offsets[episode_index + 1])
        for seat in (0, 1):
            values = {
                name: np.asarray(arrays[name])[start:stop, seat].copy()
                for name in SEARCH_PUBLIC_MEMBERS
                if name != "actions"
            }
            values["own_actions"] = np.asarray(arrays["actions"])[
                start : stop - 1, seat
            ].copy()
            full = T.DefenderPublicHistory(
                **values,
                defender_seat=seat,
                episode_id=episode_id,
                source_public_sha256=source_sha256,
            )
            for tick in range(full.frames):
                if not T.public_threat_eligible(full, tick, horizon):
                    continue
                phase = T.phase_for_turn(int(full.wire_turn[tick]))
                payload = full.public_payload_sha256(tick)
                candidates[phase].append(
                    {
                        "episode_index": episode_index,
                        "episode_id": episode_id,
                        "start": start,
                        "stop": stop,
                        "defender_seat": seat,
                        "tick": tick,
                        "phase": phase,
                        "public_payload_sha256": payload,
                    }
                )
    counts = {phase: len(candidates[phase]) for phase in PHASES}
    selected = []
    for phase in PHASES:
        rows = sorted(
            candidates[phase],
            key=lambda row: (
                row["public_payload_sha256"],
                row["tick"],
                row["defender_seat"],
                row["episode_index"],
            ),
        )[:max_targets_per_phase]
        for row in rows:
            selected.append(
                ThreatTarget(selection_index=len(selected), **row)
            )
    return counts, tuple(selected)


def _worker(task: Mapping[str, Any]) -> dict[str, Any]:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["JAX_PLATFORMS"] = "cpu"
    started_wall = time.monotonic()
    started_cpu = time.process_time()
    target = ThreatTarget(**task["target"])
    config = T.ThreatSearchConfig(**task["config"])
    arrays = _load_selected_members(Path(task["shard_path"]))
    history = _history_from_loaded(
        arrays, target, source_sha256=task["source_sha256"]
    )
    if history.frames != target.tick + 1:
        raise ThreatProfileError("worker received a frame after its decision tick")
    worlds = T.synthesize_initial_worlds(
        history, max_worlds=config.max_initial_worlds
    )
    frontier = T.initial_frontier(worlds)
    attempted = 0
    public_matches = 0
    exhausted_steps = 0
    death_edge = None
    for tick in range(target.tick):
        frontier, stats = T.advance_frontier(
            frontier,
            history,
            tick=tick,
            decision_tick=target.tick,
            config=config,
        )
        attempted += stats.attempted_transitions
        public_matches += stats.public_matches
        exhausted_steps += int(stats.budget_exhausted)
        if not frontier:
            death_edge = tick
            break
    result = None
    witness_rows = []
    if frontier:
        result = T.find_tick_witnesses(
            frontier, history, tick=target.tick, config=config
        )
        for witness in result.policy_witnesses:
            tape = (
                np.stack(witness.node.hostile_actions)
                if witness.node.hostile_actions
                else np.empty((0, 5), dtype=np.int32)
            )
            witness_rows.append(
                {
                    "defender_policy_id": witness.defender_policy_id,
                    "hostile_action_payload_sha256": CF.array_payload_sha256(
                        {"actions": tape}
                    ),
                    "initial_state_sha256": witness.node.world.state_sha256,
                    "route_policy_id": witness.route_policy.policy_id,
                    "route_policy_manifest_sha256": witness.route_policy.policy_manifest[
                        "manifest_sha256"
                    ],
                    "transitions": witness.transitions,
                }
            )
    return {
        "budget_exhausted_steps": exhausted_steps,
        "candidate": target.descriptor(),
        "catalog_binding_sha256": (
            None
            if result is None or result.verified_catalog is None
            else result.verified_catalog.catalog_binding_sha256
        ),
        "cpu_seconds": time.process_time() - started_cpu,
        "frontier_death_edge": death_edge,
        "frontier_survived": bool(frontier),
        "initial_world_count": len(worlds),
        "max_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "policy_witness_count": len(witness_rows),
        "policy_witnesses": witness_rows,
        "public_matches": public_matches,
        "route_attempts": 0 if result is None else result.route_attempts,
        "search_transitions": 0 if result is None else result.search_transitions,
        "transition_nodes": attempted,
        "upper_zero": False if result is None else result.upper_zero,
        "upper_zero_valid": False if result is None else result.upper_zero_valid,
        "wall_seconds": time.monotonic() - started_wall,
    }


def _contract(
    source_root: Path,
    *,
    source_run: Mapping[str, Any],
    source_manifest: Mapping[str, Any],
    source_entry: Mapping[str, Any],
    config: T.ThreatSearchConfig,
    workers: int,
    max_targets_per_phase: int,
    lower_positive_count: int,
    lower_denominator: int,
    candidate_counts: Mapping[str, int],
    selected: Sequence[ThreatTarget],
) -> dict[str, Any]:
    descriptor = {
        "binary_v3_admission_unchanged": True,
        "engineering_nonadmissible": True,
        "extractor_manifest": T.extractor_manifest(config),
        "forbidden_episode_inputs": list(T.FORBIDDEN_INPUTS),
        "format": FORMAT,
        "lower_baseline": {
            "denominator": lower_denominator,
            "positive_count": lower_positive_count,
            "semantics": "externally supplied sound shard0 lower refinement",
        },
        "max_targets_per_phase": max_targets_per_phase,
        "public_archive_members_opened": list(PUBLIC_ARCHIVE_MEMBERS),
        "public_candidate_counts": dict(candidate_counts),
        "public_selection_root_sha256": CF.sha256_bytes(
            CF.canonical_json([target.descriptor() for target in selected])
        ),
        "selection_semantics": (
            "per phase, canonical public-prefix payload SHA-256 then tick/seat/episode "
            "tie breaks; extractor receives exactly frames 0..decision and own actions"
        ),
        "source_archive": dict(source_entry["archive"]),
        "source_compaction_content_root_sha256": source_manifest[
            "content_root_sha256"
        ],
        "source_compaction_contract_sha256": source_run["contract_sha256"],
        "source_entry_sha256": source_entry["entry_sha256"],
        "source_root": os.fspath(source_root.resolve()),
        "source_sequence": 0,
        "source_sha256": _source_hashes(),
        "version": VERSION,
        "worker_count": workers,
    }
    return {
        **descriptor,
        "contract_sha256": CF.sha256_bytes(CF.canonical_json(descriptor)),
    }


def profile_shard0(
    source_root: Path | str,
    output_path: Path | str,
    *,
    config: T.ThreatSearchConfig,
    workers: int,
    max_targets_per_phase: int,
    lower_positive_count: int,
    lower_denominator: int,
    dry_run: bool = False,
    resume: bool = False,
) -> dict[str, Any]:
    source = Path(source_root)
    output = Path(output_path)
    if (
        type(workers) is not int
        or workers <= 0
        or workers > max(1, len(os.sched_getaffinity(0)))
        or type(max_targets_per_phase) is not int
        or max_targets_per_phase <= 0
        or type(lower_positive_count) is not int
        or type(lower_denominator) is not int
        or not 0 <= lower_positive_count <= lower_denominator
    ):
        raise ThreatProfileError("profile topology/selection/baseline is invalid")
    run, manifest, progress = O._validate_source_metadata(source)
    entries = progress["entries"]
    if not entries:
        raise ThreatProfileError("source compaction has no shard zero")
    entry = entries[0]
    shard = source / E.SHARD_DIRECTORY / entry["archive"]["path"]
    if CF.file_sha256(shard) != entry["archive"]["sha256"]:
        raise ThreatProfileError("shard-zero file SHA-256 differs from progress")
    arrays = _load_selected_members(shard)
    if len(entry["episode_ids"]) != entry["episode_count"]:
        raise ThreatProfileError("source episode catalog count mismatch")
    candidate_counts, selected = _scan_candidates(
        arrays,
        episode_ids=entry["episode_ids"],
        source_sha256=entry["archive"]["sha256"],
        horizon=config.horizon,
        max_targets_per_phase=max_targets_per_phase,
    )
    contract = _contract(
        source,
        source_run=run,
        source_manifest=manifest,
        source_entry=entry,
        config=config,
        workers=workers,
        max_targets_per_phase=max_targets_per_phase,
        lower_positive_count=lower_positive_count,
        lower_denominator=lower_denominator,
        candidate_counts=candidate_counts,
        selected=selected,
    )
    if dry_run:
        return {
            "contract": contract,
            "selected_targets": [target.descriptor() for target in selected],
        }
    if output.exists():
        if not resume:
            raise ThreatProfileError("profile output already exists; use exact resume")
        existing = validate_report(CF.load_json(output))
        if existing.get("contract") != contract:
            raise ThreatProfileError("resume contract/source/config identity changed")
        return existing
    tasks = [
        {
            "config": config.descriptor(),
            "shard_path": os.fspath(shard),
            "source_sha256": entry["archive"]["sha256"],
            "target": target.descriptor(),
        }
        for target in selected
    ]
    started = time.monotonic()
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=context,
    ) as pool:
        results = list(pool.map(_worker, tasks, chunksize=1))
    results.sort(key=lambda row: row["candidate"]["selection_index"])
    phases = {}
    for phase in PHASES:
        rows = [row for row in results if row["candidate"]["phase"] == phase]
        phases[phase] = {
            "budget_exhausted_steps": sum(row["budget_exhausted_steps"] for row in rows),
            "candidate_pool": candidate_counts[phase],
            "frontier_survived": sum(row["frontier_survived"] for row in rows),
            "initial_worlds": sum(row["initial_world_count"] for row in rows),
            "policy_witnesses": sum(row["policy_witness_count"] for row in rows),
            "public_matches": sum(row["public_matches"] for row in rows),
            "selected": len(rows),
            "transition_nodes": sum(row["transition_nodes"] for row in rows),
            "upper_zero": sum(row["upper_zero"] for row in rows),
            "worker_cpu_seconds": sum(row["cpu_seconds"] for row in rows),
            "worker_max_rss_kib": max((row["max_rss_kib"] for row in rows), default=0),
            "worker_wall_seconds": sum(row["wall_seconds"] for row in rows),
        }
    elapsed = time.monotonic() - started
    u0 = sum(row["upper_zero"] for row in results)
    nodes = sum(row["transition_nodes"] for row in results)
    descriptor = {
        "binary_v3_admission_unchanged": True,
        "complete": True,
        "contract": contract,
        "corpus_labels_written": 0,
        "engineering_nonadmissible": True,
        "format": FORMAT,
        "phase_metrics": phases,
        "results": results,
        "runtime": {
            "affinity": sorted(os.sched_getaffinity(0)),
            "coordinator_max_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "elapsed_seconds": elapsed,
            "gpu_visible": False,
            "transition_nodes_per_second": 0.0 if elapsed == 0 else nodes / elapsed,
            "worker_cpu_seconds": sum(row["cpu_seconds"] for row in results),
            "worker_max_rss_kib": max((row["max_rss_kib"] for row in results), default=0),
        },
        "shard_decisive_floor": {
            "added_sound_negative_decisions": u0,
            "combined_count": lower_positive_count + u0,
            "combined_fraction": (lower_positive_count + u0) / lower_denominator,
            "denominator": lower_denominator,
            "lower_positive_count": lower_positive_count,
            "sampled_only_not_an_extrapolation": True,
        },
        "source_public_attestation_sha256": CF.array_payload_sha256(arrays),
        "version": VERSION,
    }
    report = {
        **descriptor,
        "report_sha256": CF.sha256_bytes(
            REPORT_DOMAIN + CF.canonical_json(descriptor)
        ),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    CF.write_json_atomic(output, report)
    return report


def validate_report(value: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ThreatProfileError("profile report is not an object")
    report = dict(value)
    unsigned = {name: item for name, item in report.items() if name != "report_sha256"}
    if (
        report.get("format") != FORMAT
        or report.get("version") != VERSION
        or report.get("complete") is not True
        or report.get("engineering_nonadmissible") is not True
        or report.get("binary_v3_admission_unchanged") is not True
        or report.get("corpus_labels_written") != 0
        or report.get("report_sha256")
        != CF.sha256_bytes(REPORT_DOMAIN + CF.canonical_json(unsigned))
    ):
        raise ThreatProfileError("profile report identity/digest mismatch")
    return report


__all__ = [
    "FORMAT",
    "PHASES",
    "PUBLIC_ARCHIVE_MEMBERS",
    "ThreatProfileError",
    "ThreatTarget",
    "VERSION",
    "profile_shard0",
    "validate_report",
]
