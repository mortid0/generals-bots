#!/usr/bin/env python3
"""Run bounded Stage 10 population PPO from a Stage 9 checkpoint."""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import sys
import time
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

DEFAULT_CHECKPOINT = Path("artifacts/checkpoints/stage10_latest.checkpoint")
DEFAULT_CHECKPOINT_INTERVAL = 10
DEFAULT_LOG_INTERVAL = 1
LOG_SCHEMA_VERSION = 2


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return parsed


def _nonnegative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be nonnegative")
    return parsed


def _unit_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or not 0.0 <= parsed <= 1.0:
        raise argparse.ArgumentTypeError("must be finite and in [0, 1]")
    return parsed


def _failure_score(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or not -1.0 <= parsed <= 0.0:
        raise argparse.ArgumentTypeError("must be finite and in [-1, 0]")
    return parsed


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--platform",
        choices=("cpu", "gpu", "tpu"),
        help="force a JAX platform before importing the training stack",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_CHECKPOINT,
        help="atomic Stage 10 output checkpoint",
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--source-checkpoint",
        type=Path,
        help="validated Stage 9 checkpoint for a new Stage 10 run",
    )
    source.add_argument(
        "--resume",
        action="store_true",
        help="resume the Stage 10 checkpoint at --checkpoint",
    )
    source.add_argument(
        "--resume-from",
        type=Path,
        help="resume this Stage 10 checkpoint and write to --checkpoint",
    )
    manifest = parser.add_mutually_exclusive_group()
    manifest.add_argument(
        "--archive-manifest",
        type=Path,
        help=(
            "external opponent archive manifest (required for a new run; "
            "an immutable equality assertion on resume)"
        ),
    )
    manifest.add_argument(
        "--rebind-archive-manifest",
        type=Path,
        help=(
            "on resume, atomically adopt a strict immutable expansion of the "
            "checkpointed opponent archive while preserving training state"
        ),
    )
    parser.add_argument(
        "--archive-root",
        type=Path,
        required=True,
        help="base directory for immutable archived checkpoint paths",
    )
    parser.add_argument(
        "--matchup-stats",
        type=Path,
        help="optional initial exact JSON array of archive W/L/D records for PFSP",
    )
    parser.add_argument(
        "--training-profile",
        choices=("population", "exploiter"),
        help=(
            "new-run profile; exploiter requires one frozen champion and uses "
            "a 0/1/0 latest/historical/scripted mixture"
        ),
    )
    parser.add_argument("--latest-fraction", type=_unit_float)
    parser.add_argument("--historical-fraction", type=_unit_float)
    parser.add_argument("--scripted-fraction", type=_unit_float)
    parser.add_argument("--archive-capacity", type=_positive_int)
    parser.add_argument("--promotion-min-entries", type=_positive_int)
    parser.add_argument("--hard-seed-capacity", type=_positive_int)
    parser.add_argument("--failure-capacity", type=_positive_int)
    parser.add_argument("--hard-seed-target-fraction", type=_unit_float)
    parser.add_argument("--failure-target-fraction", type=_unit_float)
    parser.add_argument("--failure-min-turn", type=_nonnegative_int)
    parser.add_argument("--failure-score-threshold", type=_failure_score)
    parser.add_argument(
        "--script",
        action="append",
        dest="scripts",
        help=(
            "scripted opponent adapter; repeat "
            "(default: expander, harvester, hunter)"
        ),
    )
    parser.add_argument(
        "--target-updates",
        type=_nonnegative_int,
        required=True,
        help="absolute completed PPO-update target",
    )
    parser.add_argument(
        "--checkpoint-interval",
        type=_positive_int,
        default=DEFAULT_CHECKPOINT_INTERVAL,
    )
    parser.add_argument(
        "--pfsp-replan-interval",
        type=_positive_int,
        help=(
            "checkpoint-bound PPO updates between in-run PFSP re-plans "
            "(new-run default: --checkpoint-interval)"
        ),
    )
    parser.add_argument(
        "--log-interval", type=_positive_int, default=DEFAULT_LOG_INTERVAL
    )
    parser.add_argument("--log-path", type=Path)
    parser.add_argument(
        "--overwrite-checkpoint",
        action="store_true",
        help="allow a new or branched run to replace --checkpoint",
    )
    return parser.parse_args(argv)


def _reject_duplicate_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _reject_nonfinite(token: str):
    raise ValueError(f"invalid JSON value {token}")


def _load_matchup_stats(path, OP):
    if path is None:
        return ()
    raw = json.loads(
        path.read_bytes(),
        object_pairs_hook=_reject_duplicate_keys,
        parse_constant=_reject_nonfinite,
    )
    if type(raw) is not list:
        raise ValueError("matchup stats must be a JSON array")
    expected = {"checkpoint_id", "wins", "losses", "draws"}
    result = []
    for index, value in enumerate(raw):
        if type(value) is not dict or set(value) != expected:
            raise ValueError(
                f"matchup stats[{index}] must contain exactly {sorted(expected)}"
            )
        result.append(OP.MatchupStats(**value))
    checkpoint_ids = tuple(value.checkpoint_id for value in result)
    if len(checkpoint_ids) != len(set(checkpoint_ids)):
        raise ValueError("matchup stats checkpoint IDs must be unique")
    return tuple(sorted(result, key=lambda value: value.checkpoint_id))


_MIXTURE_OVERRIDES = (
    ("latest_fraction", "latest_fraction"),
    ("historical_fraction", "historical_fraction"),
    ("scripted_fraction", "scripted_fraction"),
    ("archive_capacity", "archive_capacity"),
    ("promotion_min_entries", "promotion_min_entries"),
)
_HARD_OVERRIDES = (
    ("hard_seed_capacity", "hard_seed_capacity"),
    ("failure_capacity", "failure_capacity"),
    ("hard_seed_target_fraction", "hard_seed_target_lane_fraction"),
    ("failure_target_fraction", "failure_target_lane_fraction"),
    ("failure_min_turn", "failure_min_turn"),
    ("failure_score_threshold", "failure_score_threshold"),
)


def _overrides(args, fields) -> dict[str, object]:
    return {
        config_name: value
        for argument_name, config_name in fields
        if (value := getattr(args, argument_name, None)) is not None
    }


def _require_exploiter_manifest(manifest, OP) -> None:
    if len(manifest.entries) != 1:
        raise ValueError("the exploiter profile requires a one-entry archive")
    if manifest.entries[0].role != OP.ROLE_CHAMPION:
        raise ValueError("the exploiter profile archive entry must be a champion")


def _requested_configs(
    args,
    manifest,
    OP,
    HS,
    *,
    base_mixture=None,
    base_hard=None,
):
    """Resolve explicit new-run configs or immutable resume assertions."""
    mixture_values = _overrides(args, _MIXTURE_OVERRIDES)
    hard_values = _overrides(args, _HARD_OVERRIDES)
    profile = getattr(args, "training_profile", None)
    mixture_requested = bool(mixture_values) or profile == "exploiter"
    hard_requested = bool(hard_values)

    mixture = None
    if mixture_requested:
        starting_mixture = (
            OP.OpponentMixtureConfig()
            if base_mixture is None
            else base_mixture
        )
        if profile == "exploiter":
            _require_exploiter_manifest(manifest, OP)
            exploiter_fractions = {
                "latest_fraction": 0.0,
                "historical_fraction": 1.0,
                "scripted_fraction": 0.0,
            }
            for name, expected in exploiter_fractions.items():
                supplied = mixture_values.get(name, expected)
                if float(supplied) != expected:
                    raise ValueError(
                        f"the exploiter profile requires {name}={expected}"
                    )
                mixture_values[name] = expected
        mixture = dataclasses.replace(starting_mixture, **mixture_values)

    hard = None
    if hard_requested:
        starting_hard = HS.HardStateConfig() if base_hard is None else base_hard
        hard = dataclasses.replace(starting_hard, **hard_values)
    return mixture, hard, mixture_requested, hard_requested


def _assert_resume_configuration(args, session, OP, HS) -> None:
    del HS
    if getattr(args, "training_profile", None) == "exploiter":
        _require_exploiter_manifest(session.archive_manifest, OP)
        expected = (0.0, 1.0, 0.0)
        actual = (
            session.mixture_config.latest_fraction,
            session.mixture_config.historical_fraction,
            session.mixture_config.scripted_fraction,
        )
        if actual != expected:
            raise ValueError(
                "requested exploiter profile differs from resumed checkpoint"
            )
    for argument_name, config_name in _MIXTURE_OVERRIDES:
        value = getattr(args, argument_name, None)
        if value is not None and value != getattr(session.mixture_config, config_name):
            raise ValueError(
                "requested opponent mixture differs from resumed checkpoint"
            )
    for argument_name, config_name in _HARD_OVERRIDES:
        value = getattr(args, argument_name, None)
        if value is not None and value != getattr(session.hard_config, config_name):
            raise ValueError(
                "requested hard-state config differs from resumed checkpoint"
            )
    replan_interval = getattr(args, "pfsp_replan_interval", None)
    if (
        replan_interval is not None
        and replan_interval != session.pfsp_replan_interval_updates
    ):
        raise ValueError("requested PFSP replan interval differs from checkpoint")


def _counter_record(session, L):
    import jax
    import numpy as np

    learner = session.base.learner_state
    return {
        "update_step": int(np.asarray(jax.device_get(learner.update_step))),
        "optimizer_step": int(
            np.asarray(jax.device_get(learner.optimizer_state.step))
        ),
        "environment_steps": L.environment_steps_to_int(
            learner.environment_steps
        ),
    }


def _checkpoint_reason(
    update_step: int,
    checkpoint_interval: int,
    *,
    replanned: bool,
) -> str | None:
    if type(update_step) is not int or update_step < 0:
        raise ValueError("update_step must be a nonnegative integer")
    if type(checkpoint_interval) is not int or checkpoint_interval <= 0:
        raise ValueError("checkpoint_interval must be a positive integer")
    if type(replanned) is not bool:
        raise TypeError("replanned must be a bool")
    periodic = update_step % checkpoint_interval == 0
    if periodic and replanned:
        return "periodic+pfsp_replan"
    if replanned:
        return "pfsp_replan"
    if periodic:
        return "periodic"
    return None


def _resume_source(args) -> Path | None:
    if args.resume:
        return args.checkpoint
    return args.resume_from


def _training_source(args) -> Path:
    source = _resume_source(args)
    if source is not None:
        return Path(source)
    if args.source_checkpoint is None:
        raise ValueError("a Stage 9 or Stage 10 source checkpoint is required")
    return Path(args.source_checkpoint)


def _require_source_sha256(source, expected: str, OP, context: str) -> None:
    if OP.file_sha256(source) != expected:
        raise ValueError(f"training source checkpoint changed {context}")


def _locked_training_source(args, locks) -> Path:
    """Return a stable descriptor path for the source inode held by its lock."""
    source_lock = locks.lock_for(_training_source(args))
    descriptor = source_lock._data_descriptor
    if descriptor is None:
        raise RuntimeError("training source lock has no data descriptor")
    expected = os.fstat(descriptor)
    for descriptor_root in (Path("/proc/self/fd"), Path("/dev/fd")):
        candidate = descriptor_root / str(descriptor)
        try:
            actual = candidate.stat()
        except OSError:
            continue
        if (actual.st_dev, actual.st_ino) == (expected.st_dev, expected.st_ino):
            return candidate
    raise RuntimeError("this platform cannot expose the locked source descriptor")


def _same_named_path(left: Path, right: Path) -> bool:
    """Compare path names without treating distinct hard links as one target."""
    return Path(os.path.abspath(left)) == Path(os.path.abspath(right))


def _in_place_resume(args) -> bool:
    source = _resume_source(args)
    return source is not None and _same_named_path(args.checkpoint, source)


def _archive_member_paths(manifest, archive_root) -> tuple[tuple[str, Path], ...]:
    """Resolve immutable members while enforcing the checkpoint containment rule."""
    root = Path(archive_root)
    if not root.is_dir():
        raise FileNotFoundError(f"archive_root is not a directory: {root}")
    resolved_root = root.resolve()
    result = []
    for entry in manifest.entries:
        relative = Path(entry.path)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("archive entry paths must remain inside archive_root")
        resolved = (resolved_root / relative).resolve()
        if resolved_root != resolved and resolved_root not in resolved.parents:
            raise ValueError("archive entry path escapes archive_root")
        result.append((f"archive checkpoint {entry.checkpoint_id!r}", resolved))
    return tuple(result)


def _preflight_manifest(args, OP, S10K):
    """Discover the immutable dependency set before canonical lock acquisition."""
    source = _resume_source(args)
    if source is None:
        if args.archive_manifest is None:
            raise ValueError("--archive-manifest is required with --source-checkpoint")
        return OP.load_manifest(args.archive_manifest)
    return S10K.inspect_archive_manifest(source)


def _preflight_archive_manifests(args, OP, S10K):
    """Return the checkpointed and requested active manifests before locking."""

    rebind_path = getattr(args, "rebind_archive_manifest", None)
    if rebind_path is not None and _resume_source(args) is None:
        raise ValueError(
            "--rebind-archive-manifest requires --resume or --resume-from"
        )
    checkpointed = _preflight_manifest(args, OP, S10K)
    if rebind_path is None:
        return checkpointed, checkpointed
    return checkpointed, OP.load_manifest(rebind_path)


def _protected_inputs(
    args,
    manifest,
    *,
    checkpointed_manifest=None,
) -> tuple[tuple[str, Path], ...]:
    result = []
    source = _resume_source(args)
    if source is not None:
        result.append(("resume checkpoint", Path(source)))
    elif args.source_checkpoint is not None:
        result.append(("Stage 9 source checkpoint", Path(args.source_checkpoint)))
    if args.archive_manifest is not None:
        result.append(("archive manifest", Path(args.archive_manifest)))
    rebind_path = getattr(args, "rebind_archive_manifest", None)
    if rebind_path is not None:
        result.append(("archive rebind manifest", Path(rebind_path)))
    if args.matchup_stats is not None:
        result.append(("matchup statistics", Path(args.matchup_stats)))
    archive_paths = {}
    manifests = (
        (manifest,)
        if checkpointed_manifest is None
        else (checkpointed_manifest, manifest)
    )
    for candidate in manifests:
        for role, path in _archive_member_paths(candidate, args.archive_root):
            archive_paths.setdefault(path, (role, path))
    result.extend(archive_paths.values())
    return tuple(result)


def _validate_path_aliases(args, protected_paths, S6) -> None:
    """Reject checkpoint/log aliases before any write-capable descriptor opens."""
    if args.checkpoint.is_symlink():
        raise ValueError("output checkpoint must not be a symbolic link")
    in_place = _in_place_resume(args)
    for role, path in protected_paths:
        same_output = S6._paths_refer_to_same_file(args.checkpoint, path)
        allowed_resume = (
            in_place
            and role == "resume checkpoint"
            and _same_named_path(args.checkpoint, path)
        )
        if same_output and not allowed_resume:
            raise ValueError(f"output checkpoint aliases {role}: {path}")
        if args.log_path is not None and S6._paths_refer_to_same_file(
            args.log_path, path
        ):
            raise ValueError(f"log path aliases {role}: {path}")
    if args.log_path is not None and S6._paths_refer_to_same_file(
        args.log_path, args.checkpoint
    ):
        raise ValueError("log path aliases output checkpoint")


def _validate_output_policy(args) -> None:
    if (
        args.checkpoint.exists()
        and not _in_place_resume(args)
        and not args.overwrite_checkpoint
    ):
        raise FileExistsError(
            "output checkpoint exists; use --resume or --overwrite-checkpoint"
        )


class _CheckpointPublisher:
    """Publish the first output without replacement unless explicitly allowed."""

    def __init__(self, path, output_lock, *, allow_initial_overwrite: bool):
        if type(allow_initial_overwrite) is not bool:
            raise TypeError("allow_initial_overwrite must be a bool")
        self.path = Path(path)
        self.output_lock = output_lock
        self._may_overwrite = allow_initial_overwrite

    def save(self, session, S10K) -> None:
        try:
            S10K.save_checkpoint(
                self.path,
                session,
                replacement_guard=self.output_lock.replacement_guard,
                overwrite=self._may_overwrite,
            )
            self._may_overwrite = True
        except BaseException:
            identity = self.output_lock._data_identity
            if (
                not self._may_overwrite
                and identity is not None
                and self.output_lock._target_has_identity(identity)
            ):
                # replacement_guard adopts the temporary inode when link/replace
                # commits before an asynchronous exception.  A retry may replace
                # exactly that checkpoint; an unrelated late file is never adopted.
                self._may_overwrite = True
            raise
        self.output_lock.refresh_data_file()


def _load_or_initialize(
    args,
    K,
    OP,
    S10K,
    ST,
    *,
    expected_source_sha256=None,
    source_path=None,
):
    source = _training_source(args) if source_path is None else Path(source_path)
    rebind_path = getattr(args, "rebind_archive_manifest", None)
    if rebind_path is not None and args.source_checkpoint is not None:
        raise ValueError(
            "--rebind-archive-manifest requires --resume or --resume-from"
        )
    if expected_source_sha256 is not None:
        _require_source_sha256(
            source, expected_source_sha256, OP, "before the locked load"
        )
    if args.resume:
        session = S10K.load_checkpoint(
            source, archive_root=args.archive_root
        )
    elif args.resume_from is not None:
        session = S10K.load_checkpoint(
            source, archive_root=args.archive_root
        )
    else:
        if args.archive_manifest is None:
            raise ValueError("--archive-manifest is required with --source-checkpoint")
        base = K.load_checkpoint(source)
        manifest = OP.load_manifest(args.archive_manifest)
        stats = _load_matchup_stats(args.matchup_stats, OP)
        mixture_config, hard_config, _, _ = _requested_configs(
            args,
            manifest,
            OP,
            ST.HS,
        )
        session = ST.initialize_session(
            base,
            manifest,
            archive_root=args.archive_root,
            mixture_config=mixture_config,
            scripted_opponents=(
                ("expander", "harvester", "hunter")
                if args.scripts is None
                else tuple(args.scripts)
            ),
            matchup_stats=stats,
            hard_config=hard_config,
            pfsp_replan_interval_updates=(
                args.checkpoint_interval
                if args.pfsp_replan_interval is None
                else args.pfsp_replan_interval
            ),
        )

    if expected_source_sha256 is not None:
        _require_source_sha256(
            source, expected_source_sha256, OP, "during the locked load"
        )

    if rebind_path is not None:
        expanded_manifest = OP.load_manifest(rebind_path)
        session = ST.rebind_archive(
            session,
            expanded_manifest,
            archive_root=args.archive_root,
        )

    if args.archive_manifest is not None and args.source_checkpoint is None:
        asserted = OP.load_manifest(args.archive_manifest)
        if OP.manifest_sha256(asserted) != OP.manifest_sha256(
            session.archive_manifest
        ):
            raise ValueError("--archive-manifest differs from resumed checkpoint")
    if args.matchup_stats is not None and args.source_checkpoint is None:
        asserted_stats = _load_matchup_stats(args.matchup_stats, OP)
        if asserted_stats != session.matchup_stats:
            raise ValueError("--matchup-stats differs from resumed checkpoint")
    if args.scripts is not None and args.source_checkpoint is None:
        if tuple(sorted(args.scripts)) != session.scripted_opponents:
            raise ValueError("--script values differ from resumed checkpoint")
    if args.source_checkpoint is None:
        _assert_resume_configuration(args, session, OP, getattr(ST, "HS", None))
    return session


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.platform is not None:
        os.environ["JAX_PLATFORMS"] = args.platform

    from scripts import stage6_train as S6
    from training import checkpoint as K
    from training import learner as L
    from training import opponent_population as OP
    from training import stage10_checkpoint as S10K
    from training import stage10_training as ST

    output = args.checkpoint
    source = _training_source(args)
    source_sha256 = OP.file_sha256(source)
    (
        checkpointed_preflight_manifest,
        preflight_manifest,
    ) = _preflight_archive_manifests(args, OP, S10K)
    archive_rebound = OP.manifest_sha256(
        checkpointed_preflight_manifest
    ) != OP.manifest_sha256(preflight_manifest)
    _require_source_sha256(source, source_sha256, OP, "during preflight")
    protected_paths = _protected_inputs(
        args,
        preflight_manifest,
        checkpointed_manifest=checkpointed_preflight_manifest,
    )
    _validate_path_aliases(args, protected_paths, S6)
    _validate_output_policy(args)
    lock_paths = [output]
    lock_paths.extend(path for _, path in protected_paths)
    lifetime_paths = [output]
    if args.log_path is not None:
        lock_paths.append(args.log_path)
        lifetime_paths.append(args.log_path)

    with S6.CheckpointRunLocks(
        lock_paths,
        output_path=output,
        lifetime_paths=lifetime_paths,
    ) as locks:
        _validate_path_aliases(args, protected_paths, S6)
        _validate_output_policy(args)
        identity_paths = [("output checkpoint before replace", output)]
        identity_paths.extend(protected_paths)
        with S6.PreservedPathIdentities(identity_paths) as preserved:
            locked_source = _locked_training_source(args, locks)
            session = _load_or_initialize(
                args,
                K,
                OP,
                S10K,
                ST,
                expected_source_sha256=source_sha256,
                source_path=locked_source,
            )
            if OP.manifest_sha256(session.archive_manifest) != OP.manifest_sha256(
                preflight_manifest
            ):
                raise ValueError(
                    "opponent archive changed before its dependency locks were acquired"
                )
            actual_protected = _protected_inputs(
                args,
                session.archive_manifest,
                checkpointed_manifest=checkpointed_preflight_manifest,
            )
            expected_archive_paths = tuple(
                path
                for role, path in protected_paths
                if role.startswith("archive checkpoint ")
            )
            actual_archive_paths = tuple(
                path
                for role, path in actual_protected
                if role.startswith("archive checkpoint ")
            )
            if actual_archive_paths != expected_archive_paths:
                raise ValueError(
                    "an archive checkpoint path changed during lock acquisition"
                )
            _validate_path_aliases(args, actual_protected, S6)
            counters = _counter_record(session, L)
            if args.target_updates < counters["update_step"]:
                raise ValueError("--target-updates is behind the checkpoint counter")
            executables = ST.build_executables(
                session, archive_root=args.archive_root
            )
            output_lock = locks.lock_for(output)
            publisher = _CheckpointPublisher(
                output,
                output_lock,
                allow_initial_overwrite=(
                    _in_place_resume(args) or args.overwrite_checkpoint
                ),
            )
            log_lock = (
                None
                if args.log_path is None
                else locks.lock_for(args.log_path)
            )
            logger_protected = [("output checkpoint", output)]
            logger_protected.extend(actual_protected)
            with S6.JsonlLogger(
                args.log_path,
                protected_paths=logger_protected,
                protected_descriptors=preserved.descriptors,
                held_lock=log_lock,
            ) as logger:
                preserved.close()
                logger.emit(
                    {
                        "schema_version": LOG_SCHEMA_VERSION,
                        "event": "run_start",
                        "program": "stage10_train",
                        "target_updates": args.target_updates,
                        "checkpoint": str(output),
                        "archive_rebound": archive_rebound,
                        "checkpointed_archive_manifest_sha256": (
                            OP.manifest_sha256(
                                checkpointed_preflight_manifest
                            )
                        ),
                        "archive_manifest_sha256": OP.manifest_sha256(
                            session.archive_manifest
                        ),
                        "group_plan_sha256": session.group_plan.sha256,
                        "opponent_lane_counts": session.group_plan.category_counts,
                        "pfsp_replan_interval_updates": (
                            session.pfsp_replan_interval_updates
                        ),
                        "last_pfsp_replan_update": (
                            session.last_pfsp_replan_update
                        ),
                        **counters,
                    }
                )
                last_saved_update = None
                if archive_rebound:
                    start = time.perf_counter()
                    publisher.save(session, S10K)
                    logger.emit(
                        {
                            "schema_version": LOG_SCHEMA_VERSION,
                            "event": "checkpoint",
                            "reason": "archive_rebind",
                            "path": str(output),
                            "bytes": output.stat().st_size,
                            "checkpoint_seconds": time.perf_counter() - start,
                            "previous_archive_manifest_sha256": (
                                OP.manifest_sha256(
                                    checkpointed_preflight_manifest
                                )
                            ),
                            "archive_manifest_sha256": OP.manifest_sha256(
                                session.archive_manifest
                            ),
                            "group_plan_sha256": session.group_plan.sha256,
                            **counters,
                        }
                    )
                    last_saved_update = counters["update_step"]
                try:
                    while (
                        _counter_record(session, L)["update_step"]
                        < args.target_updates
                    ):
                        next_step = _counter_record(session, L)["update_step"] + 1
                        materialize = (
                            next_step % args.log_interval == 0
                            or next_step >= args.target_updates
                        )
                        result = ST.run_update(
                            session,
                            executables,
                            materialize_metrics=materialize,
                        )
                        session = result.session
                        counters = _counter_record(session, L)
                        if materialize:
                            try:
                                logger.emit(
                                    {
                                        "schema_version": LOG_SCHEMA_VERSION,
                                        "event": "update",
                                        **counters,
                                        **result.metrics,
                                    }
                                )
                            except Exception:
                                publisher.save(session, S10K)
                                raise
                        checkpoint_reason = _checkpoint_reason(
                            counters["update_step"],
                            args.checkpoint_interval,
                            replanned=result.replanned,
                        )
                        if checkpoint_reason is not None:
                            start = time.perf_counter()
                            publisher.save(session, S10K)
                            logger.emit(
                                {
                                    "schema_version": LOG_SCHEMA_VERSION,
                                    "event": "checkpoint",
                                    "reason": checkpoint_reason,
                                    "path": str(output),
                                    "bytes": output.stat().st_size,
                                    "checkpoint_seconds": (
                                        time.perf_counter() - start
                                    ),
                                    "group_plan_sha256": session.group_plan.sha256,
                                    "matchup_stats": [
                                        value.to_dict()
                                        for value in session.matchup_stats
                                    ],
                                    **counters,
                                }
                            )
                            last_saved_update = counters["update_step"]
                            if (
                                result.replanned
                                and counters["update_step"] < args.target_updates
                            ):
                                executables = ST.refresh_executables(
                                    session,
                                    executables,
                                    archive_root=args.archive_root,
                                )
                    counters = _counter_record(session, L)
                    if last_saved_update != counters["update_step"]:
                        start = time.perf_counter()
                        publisher.save(session, S10K)
                        logger.emit(
                            {
                                "schema_version": LOG_SCHEMA_VERSION,
                                "event": "checkpoint",
                                "reason": "final",
                                "path": str(output),
                                "bytes": output.stat().st_size,
                                "checkpoint_seconds": time.perf_counter() - start,
                                **counters,
                            }
                        )
                except KeyboardInterrupt:
                    publisher.save(session, S10K)
                    logger.emit(
                        {
                            "schema_version": LOG_SCHEMA_VERSION,
                            "event": "run_stop",
                            "reason": "interrupted",
                            **_counter_record(session, L),
                        }
                    )
                    return 130
                logger.emit(
                    {
                        "schema_version": LOG_SCHEMA_VERSION,
                        "event": "run_stop",
                        "reason": "target_updates",
                        **_counter_record(session, L),
                    }
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
