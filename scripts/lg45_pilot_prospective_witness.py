#!/usr/bin/env python3
"""Run one CPU-only, non-admissible prospective public-witness group."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
import resource
import sys
import time
from typing import Any, Sequence
import zlib

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, os.fspath(ROOT))

import jax  # noqa: E402
import jaxlib  # noqa: E402
import numpy as np  # noqa: E402

from training.lg45 import corpus_format as CF  # noqa: E402
from training.lg45 import corpus_v2_generals_oracle as G  # noqa: E402
from training.lg45 import corpus_v2_prospective_witness as P  # noqa: E402
from training.lg45 import production_rollout_orchestrator as O  # noqa: E402


FORMAT = "lg45-prospective-public-witness-pilot"
VERSION = 1
REPORT_FILE = "report.json"
GROUP_FILE = "group-000000.npz"
REPORT_DOMAIN = b"generals-bots-lg45-prospective-witness-pilot-v1\0"
TARGET_ACTOR_TURNS = 5_000_000
EXPECTED_ORCHESTRATOR_SHA256 = (
    "278b24a910c54838e126b48eba59b59eb1f838570a1d90ceb0d70a3bf6ae34f9"
)


class PilotError(RuntimeError):
    """The bounded pilot preflight, replay, archive, or report fails closed."""


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--source-group-index", type=int, default=0)
    parser.add_argument("--baseline-repetitions", type=int, default=10)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    return parser


def _sources() -> dict[str, str]:
    names = (
        "scripts/lg45_pilot_prospective_witness.py",
        "training/lg45/corpus_v2_prospective_witness.py",
        "training/lg45/production_rollout_orchestrator.py",
    )
    return {name: CF.file_sha256(ROOT / name) for name in names}


def _affinity() -> list[int]:
    try:
        return sorted(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        return []


def _preflight(args: argparse.Namespace):
    if args.seed != 0:
        raise PilotError("the bounded pilot accepts only the pretested seed zero")
    if args.source_group_index != 0:
        raise PilotError("the bounded pilot accepts only source group zero")
    if not 1 <= args.baseline_repetitions <= 100:
        raise PilotError("baseline repetitions must lie in 1..100")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or os.environ.get(
        "JAX_PLATFORMS"
    ) != "cpu":
        raise PilotError("CPU-only environment guard was not applied")
    if jax.default_backend() != "cpu" or any(
        device.platform != "cpu" for device in jax.devices()
    ):
        raise PilotError("JAX initialized a non-CPU backend")
    orchestrator_sha = CF.file_sha256(
        ROOT / "training/lg45/production_rollout_orchestrator.py"
    )
    if orchestrator_sha != EXPECTED_ORCHESTRATOR_SHA256:
        raise PilotError("frozen production rollout orchestrator digest changed")
    manifest = O.build_production_rollout_manifest(TARGET_ACTOR_TURNS)
    O.validate_production_rollout_manifest(manifest)
    source = P.SourceGroupBinding.from_manifest(
        manifest, args.source_group_index
    )
    initial, certificate = P.generated_competition_fixture(args.seed)
    schedule = P.build_diamond_threat_schedule(source, initial, certificate)
    return manifest, source, schedule


def _baseline_replay(group: P.CollectedProspectiveGroup, repetitions: int) -> dict:
    game = G.ExactCompetitionContinuationGame()
    transitions = 0
    started = time.monotonic()
    for _ in range(repetitions):
        for index, candidate in enumerate(group.schedule.candidates):
            state = candidate.initial_state
            for own, hostile in zip(
                group.defender_actions,
                group.hostile_action_tapes[index],
                strict=True,
            ):
                game.public_observation(state, 0)
                game.public_observation(state, 1)
                pair: list[Any] = [None, None]
                pair[group.schedule.defender_seat] = own
                pair[1 - group.schedule.defender_seat] = hostile
                state = game.step(state, (pair[0], pair[1]))
                transitions += 1
            np.asarray(state.state.armies)
    elapsed = time.monotonic() - started
    return {
        "elapsed_seconds": elapsed,
        "repetitions": repetitions,
        "transitions": transitions,
        "transitions_per_second": transitions / elapsed,
    }


def _bind_report(descriptor: dict[str, Any]) -> dict[str, Any]:
    return {
        **descriptor,
        "report_sha256": CF.sha256_bytes(
            REPORT_DOMAIN + CF.canonical_json(descriptor)
        ),
    }


def _validate_report(
    root: Path,
    report: Any,
    *,
    source: P.SourceGroupBinding,
) -> dict[str, Any]:
    if not isinstance(report, dict):
        raise PilotError("pilot report is not an object")
    unsigned = {
        name: value for name, value in report.items() if name != "report_sha256"
    }
    archive = root / GROUP_FILE
    if (
        report.get("format") != FORMAT
        or report.get("version") != VERSION
        or report.get("engineering_nonadmissible") is not True
        or report.get("production_admission_claimed") is not False
        or report.get("bulk_generation_performed") is not False
        or report.get("gpu_used") is not False
        or report.get("attempt_count") != 1
        or report.get("report_sha256")
        != CF.sha256_bytes(REPORT_DOMAIN + CF.canonical_json(unsigned))
        or report.get("source_sha256") != _sources()
        or report.get("source_binding_sha256") != source.binding_sha256
        or not archive.is_file()
        or report.get("archive", {}).get("sha256") != CF.file_sha256(archive)
    ):
        raise PilotError("pilot report identity or non-production gate mismatch")
    authenticated = P.validate_group_archive(
        archive, expected_source_binding_sha256=source.binding_sha256
    )
    if (
        report["archive"]["payload_sha256"]
        != authenticated["archive_payload_sha256"]
        or report["group_sha256"] != authenticated["group_sha256"]
        or report.get("matched_group_count") != 1
        or report.get("u0_group_count") != 1
    ):
        raise PilotError("pilot report differs from authenticated group archive")
    return report


def _summary(root: Path, report: dict[str, Any], *, resumed: bool) -> dict[str, Any]:
    return {
        "archive_sha256": report["archive"]["sha256"],
        "candidate_member_transitions": report["candidate_member_transitions"],
        "engineering_nonadmissible": True,
        "matched_group_count": report["matched_group_count"],
        "output_root": os.fspath(root),
        "report_sha256": report["report_sha256"],
        "resumed_noop": resumed,
        "u0_group_count": report["u0_group_count"],
    }


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    root = Path(args.output_root).resolve()
    try:
        manifest, source, schedule = _preflight(args)
        dry = {
            "cpu_affinity": _affinity(),
            "engineering_nonadmissible": True,
            "gpu_used": False,
            "maximum_steps": schedule.maximum_steps,
            "minimum_decision_tick": schedule.minimum_decision_tick,
            "orchestrator_sha256": EXPECTED_ORCHESTRATOR_SHA256,
            "schedule_sha256": schedule.schedule_sha256,
            "source_binding_sha256": source.binding_sha256,
            "source_group_sticky_identity_sha256": source.source_group[
                "sticky_identity_sha256"
            ],
            "source_manifest_sha256": manifest["manifest_sha256"],
        }
        if args.dry_run:
            print(json.dumps(dry, sort_keys=True, separators=(",", ":")))
            return 0
        if root.is_symlink():
            raise PilotError("output root cannot be a symlink")
        if not root.exists():
            if args.resume:
                raise PilotError("resume output root does not exist")
            root.mkdir(parents=True)
        elif not root.is_dir():
            raise PilotError("output root is not a directory")
        elif not args.resume:
            raise PilotError("fresh output root already exists")
        expected_names = {GROUP_FILE, REPORT_FILE}
        unexpected = {path.name for path in root.iterdir()} - expected_names
        if unexpected:
            raise PilotError("output root contains unexpected inventory")
        report_path = root / REPORT_FILE
        if report_path.exists():
            report = _validate_report(
                root, CF.load_json(report_path), source=source
            )
            print(
                json.dumps(
                    _summary(root, report, resumed=True),
                    sort_keys=True,
                    separators=(",", ":"),
                )
            )
            return 0

        total_started = time.monotonic()
        attempt = P.collect_prospective_group(schedule)
        if not attempt.accepted or attempt.group is None:
            raise PilotError(f"prospective group rejected: {attempt.reason}")
        baseline = _baseline_replay(
            attempt.group, args.baseline_repetitions
        )
        archive_started = time.monotonic()
        archive = P.write_group_atomic(
            root / GROUP_FILE, attempt.group, resume=args.resume
        )
        archive_seconds = time.monotonic() - archive_started
        prospective_per_transition = (
            attempt.elapsed_seconds / attempt.transition_count
        )
        baseline_per_transition = (
            baseline["elapsed_seconds"] / baseline["transitions"]
        )
        descriptor = {
            "archive": archive,
            "archive_write_and_authenticate_seconds": archive_seconds,
            "attempt_count": 1,
            "baseline_exact_replay": baseline,
            "bulk_generation_performed": False,
            "candidate_count": attempt.candidate_count,
            "candidate_member_transitions": attempt.transition_count,
            "cpu_affinity": _affinity(),
            "decision_tick": attempt.group.decision_tick,
            "engineering_nonadmissible": True,
            "format": FORMAT,
            "gpu_used": False,
            "group_sha256": P._group_metadata(attempt.group)["group_sha256"],
            "horizon_results": list(attempt.group.horizon_results),
            "match_yield": 1.0,
            "matched_group_count": 1,
            "matched_public_prefix_frames": attempt.matched_prefix_steps,
            "overhead_ratio_vs_exact_replay_per_transition": (
                prospective_per_transition / baseline_per_transition
            ),
            "policy_witnesses": list(attempt.group.policy_witnesses),
            "production_admission_claimed": False,
            "prospective_collection_seconds": attempt.elapsed_seconds,
            "prospective_member_transitions_per_second": (
                attempt.transition_count / attempt.elapsed_seconds
            ),
            "rss_max_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "runtime": {
                "jax": jax.__version__,
                "jaxlib": jaxlib.__version__,
                "numpy": np.__version__,
                "platform": platform.platform(),
                "python": platform.python_version(),
                "zlib": zlib.ZLIB_RUNTIME_VERSION,
            },
            "schedule_sha256": schedule.schedule_sha256,
            "seed": args.seed,
            "source_binding_sha256": source.binding_sha256,
            "source_group_index": args.source_group_index,
            "source_group_sticky_identity_sha256": source.source_group[
                "sticky_identity_sha256"
            ],
            "source_manifest_sha256": manifest["manifest_sha256"],
            "source_sha256": _sources(),
            "total_fresh_wall_seconds": time.monotonic() - total_started,
            "u0_group_count": 1,
            "u0_yield": 1.0,
            "version": VERSION,
        }
        report = _bind_report(descriptor)
        CF.write_json_atomic(report_path, report)
        report = _validate_report(root, CF.load_json(report_path), source=source)
        print(
            json.dumps(
                _summary(root, report, resumed=False),
                sort_keys=True,
                separators=(",", ":"),
            )
        )
        return 0
    except (
        CF.CorpusFormatError,
        O.ProductionRolloutContractError,
        P.ProspectiveWitnessError,
        PilotError,
        OSError,
        TypeError,
        ValueError,
    ) as error:
        print(f"LG45 prospective witness pilot failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
