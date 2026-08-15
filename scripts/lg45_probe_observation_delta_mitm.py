#!/usr/bin/env python3
"""Compare one public-prefix MITM probe with a recorded zero-yield beam."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import resource
import sys
import time


os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, os.fspath(ROOT))

from training.lg45 import corpus_format as CF  # noqa: E402
from training.lg45 import corpus_v2_episode_compactor as E  # noqa: E402
from training.lg45 import corpus_v2_observation_delta_mitm as M  # noqa: E402
from training.lg45 import corpus_v2_oracle_profiler as O  # noqa: E402
from training.lg45 import corpus_v2_threat_profiler as P  # noqa: E402
from training.lg45 import corpus_v2_threat_witness as T  # noqa: E402


REPORT_DOMAIN = b"generals-bots-lg45-public-observation-delta-mitm-probe-v1\0"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--baseline-report", type=Path, required=True)
    parser.add_argument("--baseline-result-index", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    try:
        baseline = P.validate_report(CF.load_json(args.baseline_report))
        if not 0 <= args.baseline_result_index < len(baseline["results"]):
            raise M.ObservationDeltaMITMError("baseline result index is invalid")
        baseline_row = baseline["results"][args.baseline_result_index]
        config = T.ThreatSearchConfig(
            **baseline["contract"]["extractor_manifest"]["config"]
        )
        source_run, source_manifest, source_progress = O._validate_source_metadata(
            args.source_root
        )
        entry = source_progress["entries"][0]
        if (
            source_run["contract_sha256"]
            != baseline["contract"]["source_compaction_contract_sha256"]
            or source_manifest["content_root_sha256"]
            != baseline["contract"]["source_compaction_content_root_sha256"]
            or entry["entry_sha256"]
            != baseline["contract"]["source_entry_sha256"]
        ):
            raise M.ObservationDeltaMITMError(
                "source compaction differs from recorded baseline"
            )
        shard = args.source_root / E.SHARD_DIRECTORY / entry["archive"]["path"]
        if CF.file_sha256(shard) != entry["archive"]["sha256"]:
            raise M.ObservationDeltaMITMError("source shard SHA-256 changed")
        arrays = P._load_selected_members(shard)
        target = P.ThreatTarget(**baseline_row["candidate"])
        history = P._history_from_loaded(
            arrays, target, source_sha256=entry["archive"]["sha256"]
        )
        if history.public_payload_sha256() != target.public_payload_sha256:
            raise M.ObservationDeltaMITMError(
                "fixed public prefix differs from recorded selection"
            )
        manifest = M.extractor_manifest(config)
        contract_descriptor = {
            "baseline_report_sha256": baseline["report_sha256"],
            "baseline_result_index": args.baseline_result_index,
            "binary_v3_admission_unchanged": True,
            "config": config.descriptor(),
            "corpus_labels_written": 0,
            "engineering_nonadmissible": True,
            "extractor_manifest": manifest,
            "fixed_target": target.descriptor(),
            "public_archive_members_opened": list(P.PUBLIC_ARCHIVE_MEMBERS),
            "source_archive": dict(entry["archive"]),
            "source_compaction_content_root_sha256": source_manifest[
                "content_root_sha256"
            ],
            "source_compaction_contract_sha256": source_run["contract_sha256"],
            "source_entry_sha256": entry["entry_sha256"],
        }
        contract = {
            **contract_descriptor,
            "contract_sha256": CF.sha256_bytes(
                CF.canonical_json(contract_descriptor)
            ),
        }
        if args.output.exists():
            if not args.resume:
                raise M.ObservationDeltaMITMError(
                    "output exists; use exact resume"
                )
            existing = CF.load_json(args.output)
            if existing.get("contract") != contract:
                raise M.ObservationDeltaMITMError(
                    "resume contract differs from existing report"
                )
            print(json.dumps(existing, sort_keys=True))
            return 0

        started_wall = time.monotonic()
        started_cpu = time.process_time()
        worlds = T.synthesize_initial_worlds(
            history, max_worlds=config.max_initial_worlds
        )
        result = M.search_certified_prefix(
            worlds, history, config=config
        )
        verified = None
        policy = None
        if result.frontier:
            verified = M.verify_search_result(result, history)
            policy = T.find_tick_witnesses(
                result.frontier,
                history,
                tick=history.frames - 1,
                config=config,
            )
        edge_rows = [
            {
                "attempted_transitions": row.attempted_transitions,
                "budget_exhausted": row.budget_exhausted,
                "inverse_joined_candidates": row.inverse_joined_candidates,
                "public_matches": row.public_matches,
                "retained_nodes": row.retained_nodes,
                "scalar_matches": row.scalar_matches,
                "tick": tick,
            }
            for tick, row in enumerate(result.edge_stats)
        ]
        descriptor = {
            "binary_v3_admission_unchanged": True,
            "complete": True,
            "contract": contract,
            "corpus_labels_written": 0,
            "engineering_nonadmissible": True,
            "format": "lg45-public-observation-delta-mitm-fixed-prefix-probe",
            "recorded_forward_beam": {
                "budget_exhausted_steps": baseline_row[
                    "budget_exhausted_steps"
                ],
                "death_edge": baseline_row["frontier_death_edge"],
                "frontier_survived": baseline_row["frontier_survived"],
                "initial_world_count": baseline_row["initial_world_count"],
                "policy_witness_count": baseline_row["policy_witness_count"],
                "public_matches": baseline_row["public_matches"],
                "transition_nodes": baseline_row["transition_nodes"],
                "upper_zero": baseline_row["upper_zero"],
            },
            "result": {
                "budget_exhausted_steps": sum(
                    int(row.budget_exhausted) for row in result.edge_stats
                ),
                "catalog_binding_sha256": (
                    None if verified is None else verified.catalog_binding_sha256
                ),
                "death_edge": result.death_edge,
                "edge_stats": edge_rows,
                "frontier_count": len(result.frontier),
                "frontier_survived": bool(result.frontier),
                "initial_world_count": len(worlds),
                "policy_witness_count": (
                    0 if policy is None else len(policy.policy_witnesses)
                ),
                "public_matches": result.public_matches,
                "replay_verified_scenarios": (
                    0 if verified is None else len(verified.catalog.records)
                ),
                "route_attempts": 0 if policy is None else policy.route_attempts,
                "transition_nodes": result.attempted_transitions,
                "upper_zero": False if policy is None else policy.upper_zero,
                "upper_zero_valid": (
                    False if policy is None else policy.upper_zero_valid
                ),
            },
            "runtime": {
                "affinity": sorted(os.sched_getaffinity(0)),
                "cpu_seconds": time.process_time() - started_cpu,
                "gpu_visible": False,
                "max_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                "wall_seconds": time.monotonic() - started_wall,
            },
            "version": 1,
        }
        report = {
            **descriptor,
            "report_sha256": CF.sha256_bytes(
                REPORT_DOMAIN + CF.canonical_json(descriptor)
            ),
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        CF.write_json_atomic(args.output, report)
        print(
            json.dumps(
                {
                    "output": os.fspath(args.output.resolve()),
                    "report_sha256": report["report_sha256"],
                    "result": report["result"],
                },
                sort_keys=True,
            )
        )
        return 0
    except (
        M.ObservationDeltaMITMError,
        O.OracleProfileError,
        P.ThreatProfileError,
        T.ThreatWitnessError,
        OSError,
        ValueError,
    ) as error:
        print(f"LG45 observation-delta MITM probe failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
