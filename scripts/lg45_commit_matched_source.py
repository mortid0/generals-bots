"""Guarded CLI for the LG-45 atomic matched-group source boundary."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from training.lg45 import corpus_format as CF
from training.lg45 import corpus_v2_matched_compactor as C
from training.lg45 import corpus_v2_matched_source as M
from training.lg45 import corpus_v2_spool as S


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    source = subparsers.add_parser("source", help="commit whole matched groups")
    source.add_argument("--replay-root", type=Path, required=True)
    source.add_argument("--destination", type=Path, required=True)
    source.add_argument(
        "--target-episode-sequence",
        action="append",
        type=int,
        dest="target_episode_sequences",
        help=(
            "complete episode round to commit; repeat in sorted order "
            "(default: 0)"
        ),
    )
    mode = source.add_mutually_exclusive_group(required=True)
    mode.add_argument("--fresh", action="store_true")
    mode.add_argument("--resume", action="store_true")
    source.add_argument("--dry-run", action="store_true")
    compact = subparsers.add_parser(
        "compact", help="identity-compact a complete matched source"
    )
    compact.add_argument("--source-root", type=Path, required=True)
    compact.add_argument("--destination", type=Path, required=True)
    compact_mode = compact.add_mutually_exclusive_group(required=True)
    compact_mode.add_argument("--fresh", action="store_true")
    compact_mode.add_argument("--resume", action="store_true")
    compact.add_argument("--dry-run", action="store_true")
    return parser


def _target_episode_sequences(raw: Sequence[int] | None) -> tuple[int, ...]:
    target = (0,) if raw is None else tuple(raw)
    if (
        not target
        or any(type(item) is not int or item < 0 for item in target)
        or target != tuple(sorted(set(target)))
    ):
        raise ValueError(
            "--target-episode-sequence values must be sorted unique nonnegative integers"
        )
    return target


def _source_preflight(
    replay_root: Path, target_episode_sequences: Sequence[int] = (0,)
) -> dict:
    spool_contract = CF.load_json(replay_root / S.RUN_FILE)
    with S.CompleteEpisodeSpool(
        replay_root, spool_contract, resume=True
    ) as spool:
        context = M.production_context_from_replay_root(replay_root, spool.contract)
        contract, groups, _ = M.build_contract(
            spool,
            target_episode_sequences=target_episode_sequences,
            production_context=context,
        )
    return {
        "contract_sha256": contract["contract_sha256"],
        "generation_split": contract["generation_split"],
        "replay_snapshot_sha256": contract["replay_attestation"][
            "snapshot_sha256"
        ],
        "replay_terminal_count": contract["replay_terminal_count"],
        "required_group_count": len(groups),
        "scratch_terminal_count": contract["scratch_terminal_count"],
        "source_kind": M.SOURCE_KIND,
        "target_episode_sequences": list(target_episode_sequences),
    }


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "source":
        target_episode_sequences = _target_episode_sequences(
            args.target_episode_sequences
        )
        preflight = _source_preflight(
            args.replay_root, target_episode_sequences
        )
        if args.dry_run:
            print(json.dumps({"dry_run": True, **preflight}, sort_keys=True))
            return 0
        manifest = M.commit_matched_source(
            args.replay_root,
            args.destination,
            target_episode_sequences=target_episode_sequences,
            resume=args.resume,
        )
        print(json.dumps({"preflight": preflight, "result": manifest}, sort_keys=True))
        return 0
    contract, _ = C.build_compaction_contract(args.source_root)
    preflight = {
        "contract_sha256": contract["contract_sha256"],
        "episode_count": contract["episode_count"],
        "source_snapshot_sha256": contract["source_snapshot"]["snapshot_sha256"],
    }
    if args.dry_run:
        print(json.dumps({"dry_run": True, **preflight}, sort_keys=True))
        return 0
    manifest = C.compact_matched_source(
        args.source_root, args.destination, resume=args.resume
    )
    print(json.dumps({"preflight": preflight, "result": manifest}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
