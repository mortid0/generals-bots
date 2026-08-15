#!/usr/bin/env python3
"""Materialize a bound complete-episode compaction into separated v2 pairs."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from training.lg45 import corpus_format as CF
from training.lg45 import corpus_v2_admission as A
from training.lg45 import corpus_v2_episode_compactor as E
from training.lg45 import corpus_v2_episode_materializer as M
from training.lg45 import corpus_v2_episode_publisher as W
from training.lg45 import corpus_v2_parallel_labels as P


LARGE_ACK_ENV = "LG45_V2_MATERIALIZE_OVER_100K_ACK"
LARGE_ACK_VALUE = "I_ACKNOWLEDGE_BOUND_SOURCE_MATERIALIZATION"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "CPU-label and publish complete episode-major LG45 shards. "
            "Absent and exact truthful-subset oracle modes are both explicitly "
            "nonadmissible: the latter certifies only its manifest-bound public "
            "subset and finite policy family."
        )
    )
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--board-archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rules-sha256", required=True)
    parser.add_argument("--source-binding-sha256", required=True)
    parser.add_argument(
        "--counterfactual-oracle",
        "--counterfactual-oracle-id",
        dest="counterfactual_oracle",
        choices=[A.ORACLE_ABSENT, "exact-subset"],
        required=True,
        help=(
            "oracle mode; --counterfactual-oracle-id absent remains a legacy "
            "alias for existing engineering commands"
        ),
    )
    parser.add_argument(
        "--engineering-nonadmissible-oracle-ack",
        "--engineering-absent-oracle-ack",
        dest="engineering_nonadmissible_oracle_ack",
        action="store_true",
        help=(
            "acknowledge that absent and exact-subset output are explicitly "
            "nonadmissible engineering data"
        ),
    )
    parser.add_argument("--exact-subset-horizon", type=int)
    parser.add_argument(
        "--exact-subset-max-transitions-per-certificate", type=int
    )
    parser.add_argument("--workers", type=int)
    parser.add_argument(
        "--reserved-cpus", type=int, default=P.DEFAULT_RESERVED_CPUS
    )
    parser.add_argument("--max-inflight", type=int)
    parser.add_argument("--max-new-shards", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-compress", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def _event(name: str, **values: Any) -> None:
    print(
        json.dumps(
            {"event": name, **values},
            allow_nan=False,
            separators=(",", ":"),
            sort_keys=True,
        ),
        flush=True,
    )


def _requested_actor_turns(
    source_progress: dict[str, Any], *, start: int, count: int | None
) -> int:
    entries = source_progress["entries"]
    stop = len(entries) if count is None else min(len(entries), start + count)
    return sum(int(entry["actor_turns"]) for entry in entries[start:stop])


def _oracle_binding(
    arguments: argparse.Namespace,
) -> tuple[str, dict[str, Any] | None, str]:
    if arguments.counterfactual_oracle == A.ORACLE_ABSENT:
        if (
            arguments.exact_subset_horizon is not None
            or arguments.exact_subset_max_transitions_per_certificate is not None
        ):
            raise SystemExit(
                "exact-subset configuration cannot be used with the absent oracle"
            )
        return (
            A.ORACLE_ABSENT,
            None,
            "engineering absent oracle; bounded recoverability unknown and invalid",
        )
    from training.lg45 import corpus_v2_exact_subset_oracle as X

    defaults = X.ExactSubsetConfig()
    try:
        config = X.ExactSubsetConfig(
            horizon=(
                defaults.horizon
                if arguments.exact_subset_horizon is None
                else arguments.exact_subset_horizon
            ),
            max_transitions_per_certificate=(
                defaults.max_transitions_per_certificate
                if arguments.exact_subset_max_transitions_per_certificate is None
                else arguments.exact_subset_max_transitions_per_certificate
            ),
        )
    except ValueError as error:
        raise SystemExit(f"invalid exact-subset configuration: {error}") from error
    spec = X.worker_spec(config)
    return spec["oracle_id"], spec, X.counterfactual_semantics(spec)


def main(argv: list[str] | None = None) -> int:
    arguments = _parser().parse_args(argv)
    if not arguments.engineering_nonadmissible_oracle_ack:
        raise SystemExit(
            "--engineering-nonadmissible-oracle-ack is required; this command "
            "never marks partial or absent oracle output production-admissible"
        )
    oracle_id, oracle_worker_spec, oracle_semantics = _oracle_binding(arguments)
    source_run = CF.load_json(arguments.source_root / E.RUN_FILE)
    source_manifest = CF.load_json(arguments.source_root / E.MANIFEST_FILE)
    source_progress = CF.load_json(arguments.source_root / E.PROGRESS_FILE)
    board = CF.load_archive(arguments.board_archive)
    board_payload = CF.array_payload_sha256(board)
    materializer = M.build_contract(
        compaction_contract_sha256=source_run["contract_sha256"],
        board_table_sha256=board_payload,
        rules_sha256=arguments.rules_sha256,
        source_binding_sha256=arguments.source_binding_sha256,
        counterfactual_oracle_id=oracle_id,
        generation_split=source_run["source_snapshot"]["generation_split"],
        stratum_registry_sha256=source_run["source_snapshot"][
            "stratum_registry_sha256"
        ],
        production_complete_labels=False,
        counterfactual_semantics=oracle_semantics,
        counterfactual_oracle_worker_spec=oracle_worker_spec,
    )
    publisher = W.build_run_contract(
        materializer,
        source_run,
        source_manifest,
        compress=not arguments.no_compress,
    )
    available = max(1, P.affinity_cpu_count() - arguments.reserved_cpus)
    workers = arguments.workers if arguments.workers is not None else min(16, available)
    topology = P.validate_worker_topology(
        workers, reserved_cpus=arguments.reserved_cpus
    )
    start = 0
    if arguments.resume:
        persisted = CF.load_json(arguments.output / W.PROGRESS_FILE)
        start = len(persisted["entries"])
    selected_actor_turns = _requested_actor_turns(
        source_progress, start=start, count=arguments.max_new_shards
    )
    preflight = {
        "board_payload_sha256": board_payload,
        "materializer_contract_sha256": materializer["contract_sha256"],
        "counterfactual_oracle_id": oracle_id,
        "counterfactual_oracle_mode": arguments.counterfactual_oracle,
        "counterfactual_oracle_worker_spec_sha256": (
            None
            if oracle_worker_spec is None
            else oracle_worker_spec["worker_spec_sha256"]
        ),
        "output": str(arguments.output.resolve()),
        "production_admissible": False,
        "publisher_contract_sha256": publisher["contract_sha256"],
        "requested_actor_turns": selected_actor_turns,
        "source_content_root_sha256": publisher["source_content_root_sha256"],
        "source_root": str(arguments.source_root.resolve()),
        "start_shard": start,
        "topology": topology,
    }
    _event("preflight", **preflight)
    if arguments.dry_run:
        return 0
    if selected_actor_turns > 100_000 and os.environ.get(LARGE_ACK_ENV) != LARGE_ACK_VALUE:
        raise SystemExit(
            f"refusing {selected_actor_turns} actor-turns without "
            f"{LARGE_ACK_ENV}={LARGE_ACK_VALUE}"
        )
    started = time.perf_counter()
    result = W.materialize_compaction(
        arguments.source_root,
        arguments.board_archive,
        arguments.output,
        materializer_contract=materializer,
        workers=workers,
        reserved_cpus=arguments.reserved_cpus,
        max_inflight=arguments.max_inflight,
        compress=not arguments.no_compress,
        resume=arguments.resume,
        max_new_shards=arguments.max_new_shards,
        on_event=lambda value: _event("published_shard", **dict(value)),
        oracle_worker_spec=oracle_worker_spec,
    )
    elapsed = time.perf_counter() - started
    _event(
        "complete" if result["manifest"] is not None else "bounded_stop",
        elapsed_seconds=elapsed,
        manifest=result["manifest"],
        next_sequence=len(result["progress"]["entries"]),
        publisher_contract_sha256=publisher["contract_sha256"],
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (CF.CorpusFormatError, M.EpisodeMaterializationError, P.ParallelLabelError, W.EpisodePublisherError) as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(2) from error
