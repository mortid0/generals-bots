#!/usr/bin/env python3
"""Create an exact, resumable synthetic coverage ledger for LG-45 strata.

This is deliberately not game data.  It proves registry cardinality, split
disjointness, generated-vs-inferred admission behavior, route pairing, and
seat balance before spending accelerator time.  The manifest says so
explicitly and can never be mistaken for a production corpus.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from training.lg45 import corpus_format as CF
from training.lg45 import corpus_v2_strata as G


FORMAT = "lg45-production-strata-synthetic-contract-pilot"
VERSION = 1
ACK = "I_UNDERSTAND_THIS_IS_SYNTHETIC_NOT_TRAINING_DATA"
RUN_FILE = "run.json"
MANIFEST_FILE = "manifest.json"
REGISTRY_FILE = "registry.json"
RECORDS_FILE = "episode-records.json"
LEDGER_FILE = "strata-ledger.json"
BOARDS_FILE = "board-ledger.json"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--synthetic-nonproduction-ack", required=True)
    return parser


def _payload() -> dict[str, Any]:
    records = []
    boards: dict[str, list[str]] = {split: [] for split in CF.SPLIT_NAMES}
    for group_id, spec in enumerate(G.STRATA, 1):
        board_digest = CF.sha256_bytes(
            f"lg45-strata-pilot/{spec.split}/{group_id}".encode("utf-8")
        )
        boards[spec.split].append(board_digest)
        routes = [
            G.ROUTE_IDS[spec.focal_route], G.ROUTE_IDS[spec.opponent_route]
        ]
        for member in (0, 1):
            records.append(
                {
                    "behavior_route_id": routes if member == 0 else routes[::-1],
                    "board_id": group_id,
                    "episode_id": CF.sha256_bytes(
                        f"lg45-strata-pilot/{spec.name}/{member}".encode("utf-8")
                    ),
                    "focal_seat": member,
                    "matched_group_id": group_id,
                    "matched_member": member,
                    "provenance_id": G.PROVENANCE_GENERATED,
                    "split": spec.split,
                    "stratum_id": spec.id,
                }
            )
    # Audit boards are reserved evaluation evidence, never a generation
    # stratum.  Include one deterministic digest so four-way disjointness is
    # still mechanically checked.
    boards["audit"].append(
        CF.sha256_bytes(b"lg45-strata-pilot/audit/reserved")
    )
    board_ledger = {
        "boards": {name: sorted(values) for name, values in boards.items()},
        "disjoint_sha256": G.assert_split_board_disjoint(boards),
    }
    ledger = G.build_ledger(records, require_complete_groups=True)
    if set(ledger["strata_counts"].values()) != {2}:
        raise RuntimeError("synthetic pilot did not cover every exact stratum twice")
    return {
        "board_ledger": board_ledger,
        "ledger": ledger,
        "records": records,
        "registry": G.registry_manifest(),
    }


def _expected() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    payload = _payload()
    root = Path(__file__).resolve().parents[1]
    descriptor = {
        "format": FORMAT,
        "purpose": "synthetic registry/coverage contract test; not game data",
        "production_admissible": False,
        "raw_observations_present": False,
        "raw_spool_exercised": False,
        "registry_sha256": G.registry_sha256(),
        "source_sha256": {
            "scripts/lg45_strata_contract_pilot.py": CF.file_sha256(
                root / "scripts/lg45_strata_contract_pilot.py"
            ),
            "training/lg45/corpus_v2_strata.py": CF.file_sha256(
                root / "training/lg45/corpus_v2_strata.py"
            ),
        },
        "synthetic_actor_turn_equivalent": 2 * len(payload["records"]),
        "synthetic_episode_records": len(payload["records"]),
        "version": VERSION,
    }
    run = {
        **descriptor,
        "contract_sha256": CF.sha256_bytes(CF.canonical_json(descriptor)),
    }
    manifest_descriptor = {
        "board_ledger_sha256": CF.sha256_bytes(
            CF.canonical_json(payload["board_ledger"])
        ),
        "complete": True,
        "contract_sha256": run["contract_sha256"],
        "episode_records_sha256": CF.sha256_bytes(
            CF.canonical_json({"records": payload["records"]})
        ),
        "format": FORMAT,
        "ledger_sha256": payload["ledger"]["ledger_sha256"],
        "production_admissible": False,
        "registry_sha256": G.registry_sha256(),
        "version": VERSION,
    }
    manifest = {
        **manifest_descriptor,
        "manifest_sha256": CF.sha256_bytes(
            CF.canonical_json(manifest_descriptor)
        ),
    }
    return run, manifest, payload


def main(argv: list[str] | None = None) -> int:
    arguments = _parser().parse_args(argv)
    if arguments.synthetic_nonproduction_ack != ACK:
        raise SystemExit(f"pass exact --synthetic-nonproduction-ack {ACK!r}")
    output = arguments.output.resolve()
    run, manifest, payload = _expected()
    if arguments.resume:
        if not output.is_dir() or output.is_symlink():
            raise SystemExit("resume output must be a regular directory")
        expected_files = {
            RUN_FILE: run,
            MANIFEST_FILE: manifest,
            REGISTRY_FILE: payload["registry"],
            RECORDS_FILE: {"records": payload["records"]},
            LEDGER_FILE: payload["ledger"],
            BOARDS_FILE: payload["board_ledger"],
        }
        actual = {path.name for path in output.iterdir()}
        if actual != set(expected_files):
            raise SystemExit("resume inventory differs from the exact pilot")
        for name, value in expected_files.items():
            if CF.load_json(output / name) != value:
                raise SystemExit(f"resume content differs: {name}")
        print(CF.canonical_json(manifest).decode("utf-8"))
        return 0
    if output.exists() or output.is_symlink():
        raise SystemExit("fresh output already exists")
    output.mkdir(parents=True)
    CF.write_json_atomic(output / RUN_FILE, run, replace=False)
    CF.write_json_atomic(output / REGISTRY_FILE, payload["registry"], replace=False)
    CF.write_json_atomic(
        output / RECORDS_FILE, {"records": payload["records"]}, replace=False
    )
    CF.write_json_atomic(output / LEDGER_FILE, payload["ledger"], replace=False)
    CF.write_json_atomic(output / BOARDS_FILE, payload["board_ledger"], replace=False)
    CF.write_json_atomic(output / MANIFEST_FILE, manifest, replace=False)
    print(CF.canonical_json(manifest).decode("utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
