#!/usr/bin/env python3
"""Run resumable Stage 6 self-play PPO training.

The driver is intentionally a thin orchestration layer.  The collector owns
rollout continuation, the learner owns optimizer/RNG/counter state, and
``training.checkpoint`` owns the only persistent state format.  Checkpoints
are written only at update boundaries and can therefore resume with the exact
next collect-and-update result.

The production defaults use the selected Stage 6 shape: 1,024 environments,
64 rollout steps, four epochs, 64 minibatches, and BF16 compute.  Every new
run uses the competition reset pool, which covers all ordered 18..21 board
dimensions equally.  At least one absolute stopping target is required so an
accidental invocation cannot train indefinitely.
"""
from __future__ import annotations

import argparse
import dataclasses
from contextlib import contextmanager
import errno
import fcntl
import hashlib
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, TextIO


REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import jax  # noqa: E402
import jax.random as jrandom  # noqa: E402
import numpy as np  # noqa: E402


# Load the training stack only after main has applied --platform.  Tests and
# other scripts may call this idempotent helper before using the importable API.
BM = BR = C = CU = DM = DR = F = K = L = N = OM = P = R = None

LOG_SCHEMA_VERSION = 1
DEFAULT_SEED = 20260803
DEFAULT_POOL_SIZE = 1024
DEFAULT_BATCH_SIZE = 1024
DEFAULT_ROLLOUT_LENGTH = 64
DEFAULT_NUM_EPOCHS = 4
DEFAULT_NUM_MINIBATCHES = 64
DEFAULT_COMPUTE_DTYPE = "bfloat16"
DEFAULT_DECAY_ENVIRONMENT_STEPS = 100_000_000
DEFAULT_CHECKPOINT_INTERVAL = 10
DEFAULT_LOG_INTERVAL = 1
DEFAULT_CHECKPOINT = Path("artifacts/checkpoints/stage6_latest.checkpoint")
DEFAULT_CURRICULUM_FACTORY = None
PROGRAM_NAME = "stage6_train"
REQUIRED_CURRICULUM_STAGE = None
REQUIRED_CURRICULUM_VALIDATOR = None


@dataclass(frozen=True)
class TrainExecutables:
    """Compiled-on-first-use collector and learner functions for one session."""

    collect: Callable
    update: Callable


@dataclass(frozen=True)
class UpdateResult:
    """One completed update boundary plus its inspectable rollout evidence."""

    session: Any
    chunk: Any
    diagnostics: Any
    metrics: dict[str, Any]


@dataclass(frozen=True)
class RunResult:
    """Summary returned by the bounded multi-update API."""

    session: Any
    updates_executed: int
    last_update: UpdateResult | None
    stop_reason: str


class JsonlLogger:
    """Flush each standards-compliant JSON event to stdout and an optional file."""

    def __init__(
        self,
        path: str | os.PathLike | None = None,
        *,
        stream: TextIO | None = None,
        fsync: bool = True,
        protected_paths=(),
        protected_descriptors=(),
        held_lock=None,
    ):
        self.path = None if path is None else Path(path)
        self.stream = sys.stdout if stream is None else stream
        self.fsync = fsync
        self.protected_paths = tuple(
            (role, Path(protected_path))
            for role, protected_path in protected_paths
        )
        self.protected_descriptors = tuple(
            (role, Path(protected_path), descriptor)
            for role, protected_path, descriptor in protected_descriptors
        )
        self.held_lock = held_lock
        self._sidecar_lock = None
        self._file: TextIO | None = None

    def _release_sidecar(self) -> None:
        if self._sidecar_lock is not None:
            lock = self._sidecar_lock
            self._sidecar_lock = None
            lock.__exit__(None, None, None)


    def __enter__(self):
        if self.path is None:
            return self

        if self.held_lock is None:
            sidecar = CheckpointRunLock(self.path)
            sidecar.__enter__()
            self._sidecar_lock = sidecar
            active_lock = sidecar
        else:
            expected_lock_path = CheckpointRunLock(self.path).path
            if (
                self.held_lock.path != expected_lock_path
                or self.held_lock._file is None
            ):
                raise ValueError("held_lock must own the active log sidecar")
            active_lock = self.held_lock
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        except BaseException:
            self._release_sidecar()
            raise
        flags = (
            os.O_WRONLY
            | os.O_CREAT
            | os.O_APPEND
            | os.O_CLOEXEC
            | os.O_NOFOLLOW
        )
        try:
            descriptor = os.open(self.path, flags, 0o666)
        except OSError as error:
            self._release_sidecar()
            if error.errno == errno.ELOOP:
                raise ValueError(
                    "log path must not be a symbolic link"
                ) from error
            raise
        try:
            active_lock.attach_data_descriptor(descriptor)
            opened = os.fstat(descriptor)
            for (
                role,
                protected_path,
                protected_descriptor,
            ) in self.protected_descriptors:
                protected = os.fstat(protected_descriptor)
                if (opened.st_dev, opened.st_ino) == (
                    protected.st_dev,
                    protected.st_ino,
                ):
                    raise ValueError(
                        f"opened log path aliases {role}: {protected_path}"
                    )
            for role, protected_path in self.protected_paths:
                try:
                    protected = protected_path.stat()
                except FileNotFoundError:
                    continue
                if (opened.st_dev, opened.st_ino) == (
                    protected.st_dev,
                    protected.st_ino,
                ):
                    raise ValueError(
                        f"opened log path aliases {role}: {protected_path}"
                    )
            self._file = os.fdopen(
                descriptor, "a", encoding="utf-8", closefd=True
            )
        except BaseException:
            try:
                os.close(descriptor)
            except OSError:
                pass
            self._release_sidecar()
            raise
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        del exc_type, exc_value, traceback
        try:
            if self._file is not None:
                self._file.close()
                self._file = None
        finally:
            self._release_sidecar()

    def emit(self, event: dict[str, Any]) -> None:
        payload = json.dumps(
            event,
            allow_nan=False,
            ensure_ascii=True,
            separators=(",", ":"),
            sort_keys=True,
        )
        self.stream.write(payload + "\n")
        self.stream.flush()
        if self._file is not None:
            self._file.write(payload + "\n")
            self._file.flush()
            if self.fsync:
                os.fsync(self._file.fileno())


class TrainingLockError(RuntimeError):
    """Another training driver owns a required checkpoint lock."""


class CheckpointRunLock:
    """Nonblocking process-lifetime lock adjacent to a checkpoint.

    The lock inode deliberately persists after release.  ``flock`` ownership,
    rather than file existence, is the authoritative exclusion signal.
    """

    def __init__(
        self,
        checkpoint_path: str | os.PathLike,
    ):
        destination = Path(checkpoint_path).resolve(strict=False)
        if destination.name in ("", ".", ".."):
            raise ValueError("checkpoint path must name a file")
        self.target_path = destination
        self.path = destination.with_name(f".{destination.name}.lock")
        self._file: Any = None
        self._data_descriptor: int | None = None
        self._data_identity: tuple[int, int] | None = None

    def _prepare_data_descriptor(self, descriptor: int):
        try:
            identity_stat = os.fstat(descriptor)
        except BaseException:
            os.close(descriptor)
            raise
        identity = (identity_stat.st_dev, identity_stat.st_ino)
        if identity == self._data_identity:
            os.close(descriptor)
            return None
        try:
            fcntl.flock(
                descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB
            )
        except BlockingIOError as error:
            os.close(descriptor)
            raise TrainingLockError(
                f"another training driver holds data inode for {self.target_path}"
            ) from error
        return descriptor, identity

    def _adopt_locked_data_descriptor(
        self, descriptor: int, identity: tuple[int, int]
    ) -> None:
        previous = self._data_descriptor
        self._data_descriptor = descriptor
        self._data_identity = identity
        if previous is not None:
            fcntl.flock(previous, fcntl.LOCK_UN)
            os.close(previous)

    def refresh_data_file(self) -> None:
        flags = (
            os.O_RDONLY
            | os.O_CLOEXEC
            | os.O_NOFOLLOW
        )
        try:
            descriptor = os.open(self.target_path, flags)
        except FileNotFoundError:
            return
        prepared = self._prepare_data_descriptor(descriptor)
        if prepared is not None:
            self._adopt_locked_data_descriptor(*prepared)

    def attach_data_descriptor(self, descriptor: int) -> None:
        prepared = self._prepare_data_descriptor(os.dup(descriptor))
        if prepared is not None:
            self._adopt_locked_data_descriptor(*prepared)

    def _target_has_identity(self, identity: tuple[int, int]) -> bool:
        flags = os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW
        try:
            descriptor = os.open(self.target_path, flags)
        except OSError:
            return False
        try:
            target = os.fstat(descriptor)
            return (target.st_dev, target.st_ino) == identity
        finally:
            os.close(descriptor)

    @contextmanager
    def replacement_guard(self, temporary_path):
        if self._file is None:
            raise RuntimeError("replacement guard requires an active lock")
        flags = (
            os.O_RDONLY
            | os.O_CLOEXEC
            | os.O_NOFOLLOW
        )
        descriptor = os.open(temporary_path, flags)
        prepared = self._prepare_data_descriptor(descriptor)
        if prepared is None:
            raise RuntimeError("replacement temporary inode is not new")
        descriptor, identity = prepared
        try:
            yield
        except BaseException:
            # ``os.replace`` may commit and then surface an asynchronous
            # exception before the checkpoint writer can report success.  In
            # that case the temporary path has disappeared, but its already
            # locked descriptor is now the live checkpoint inode and must be
            # adopted before the old checkpoint lock is released.
            if self._target_has_identity(identity):
                self._adopt_locked_data_descriptor(descriptor, identity)
            else:
                fcntl.flock(descriptor, fcntl.LOCK_UN)
                os.close(descriptor)
            raise
        else:
            self._adopt_locked_data_descriptor(descriptor, identity)

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        handle = self.path.open("a+b")
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            handle.close()
            raise TrainingLockError(
                f"another training driver holds {self.path}"
            ) from error
        self._file = handle
        try:
            self.refresh_data_file()
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        del exc_type, exc_value, traceback
        if self._data_descriptor is not None:
            fcntl.flock(self._data_descriptor, fcntl.LOCK_UN)
            os.close(self._data_descriptor)
            self._data_descriptor = None
            self._data_identity = None
        if self._file is not None:
            fcntl.flock(self._file.fileno(), fcntl.LOCK_UN)
            self._file.close()
            self._file = None


class CheckpointRunLocks:
    """Acquire distinct checkpoint locks in canonical path order."""

    def __init__(
        self, checkpoint_paths, *, output_path=None, lifetime_paths=()
    ):
        self.output_path = (
            None
            if output_path is None
            else Path(os.path.abspath(os.fspath(output_path)))
        )
        self.output_lock_path = (
            None if output_path is None else CheckpointRunLock(output_path).path
        )
        self.retained_lock_paths = set()
        if self.output_lock_path is not None:
            self.retained_lock_paths.add(self.output_lock_path)
        for lifetime_path in lifetime_paths:
            self.retained_lock_paths.add(CheckpointRunLock(lifetime_path).path)
        locks_by_path = {}
        for checkpoint_path in checkpoint_paths:
            lock = CheckpointRunLock(checkpoint_path)
            locks_by_path[lock.path] = lock
        if not self.retained_lock_paths <= locks_by_path.keys():
            raise ValueError("lifetime paths must be included in checkpoint_paths")
        self.locks = tuple(
            locks_by_path[path] for path in sorted(locks_by_path, key=str)
        )
        self._acquired = []

    def __enter__(self):
        try:
            for lock in self.locks:
                lock.__enter__()
                self._acquired.append(lock)
            if self.output_path is not None and self.output_path.is_symlink():
                raise ValueError(
                    "output checkpoint path must not be a symbolic link"
                )
        except Exception:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        del exc_type, exc_value, traceback
        for lock in reversed(self._acquired):
            lock.__exit__(None, None, None)
        self._acquired.clear()

    def lock_for(self, target_path) -> CheckpointRunLock:
        canonical_lock_path = CheckpointRunLock(target_path).path
        for lock in self._acquired:
            if lock.path == canonical_lock_path:
                return lock
        raise RuntimeError(
            f"checkpoint lock is not held: {canonical_lock_path}"
        )

    def release_source_locks(self) -> None:
        """Release resume-source-only locks; retain output and log locks."""
        if self.output_lock_path is None:
            raise RuntimeError("output_path is required to release source locks")
        for lock in reversed(self._acquired):
            if lock.path not in self.retained_lock_paths:
                lock.__exit__(None, None, None)
        self._acquired = [
            lock for lock in self._acquired if lock.path in self.retained_lock_paths
        ]


class PreservedPathIdentities:
    """Keep checkpoint inodes alive across atomic path replacement."""

    def __init__(self, protected_paths):
        self.protected_paths = tuple(
            (role, Path(protected_path))
            for role, protected_path in protected_paths
        )
        self.descriptors = []

    def capture(self, role: str, protected_path) -> None:
        flags = getattr(os, "O_PATH", os.O_RDONLY) | os.O_CLOEXEC
        try:
            descriptor = os.open(protected_path, flags)
        except FileNotFoundError:
            return
        self.descriptors.append((role, Path(protected_path), descriptor))

    def __enter__(self):
        try:
            for role, protected_path in self.protected_paths:
                self.capture(role, protected_path)
        except BaseException:
            self.close()
            raise
        return self

    def close(self) -> None:
        descriptors = self.descriptors
        self.descriptors = []
        for _, _, descriptor in descriptors:
            os.close(descriptor)

    def __exit__(self, exc_type, exc_value, traceback):
        del exc_type, exc_value, traceback
        self.close()


def load_training_stack() -> None:
    """Import Stage 6 modules once, after any platform override is installed."""
    global BM, BR, C, CU, DM, DR, F, K, L, N, OM, P, R

    if L is not None:
        return
    from training import (
        build_metrics,
        build_reservoir,
        checkpoint,
        collector,
        critic,
        curriculum,
        deathtouch_metrics,
        deathtouch_reservoir,
        features,
        learner,
        network,
        opening_metrics,
        policy,
    )

    BM = build_metrics
    BR = build_reservoir
    C = critic
    CU = curriculum
    DM = deathtouch_metrics
    DR = deathtouch_reservoir
    F = features
    K = checkpoint
    L = learner
    N = network
    OM = opening_metrics
    P = policy
    R = collector


def _require_stack() -> None:
    if L is None:
        load_training_stack()


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return parsed


def nonnegative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be nonnegative")
    return parsed


def uint32_seed(value: str) -> int:
    parsed = int(value)
    if not 0 <= parsed < (1 << 32):
        raise argparse.ArgumentTypeError("must be in [0, 2^32)")
    return parsed


def finite_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed):
        raise argparse.ArgumentTypeError("must be finite")
    return parsed


def positive_float(value: str) -> float:
    parsed = finite_float(value)
    if parsed <= 0.0:
        raise argparse.ArgumentTypeError("must be positive")
    return parsed


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--platform",
        choices=("cpu", "gpu", "tpu"),
        help="force a JAX platform before importing the training stack",
    )
    parser.add_argument(
        "--checkpoint", type=Path, default=DEFAULT_CHECKPOINT,
        help="atomic output checkpoint path",
    )
    resume_group = parser.add_mutually_exclusive_group()
    resume_group.add_argument(
        "--resume",
        action="store_true",
        help="resume from --checkpoint",
    )
    resume_group.add_argument(
        "--resume-from",
        type=Path,
        help="resume from this checkpoint and write to --checkpoint",
    )
    parser.add_argument(
        "--overwrite-checkpoint",
        action="store_true",
        help="allow a new run or branched resume to replace an existing output",
    )
    parser.add_argument(
        "--checkpoint-interval",
        type=positive_int,
        default=DEFAULT_CHECKPOINT_INTERVAL,
        help="save on completed-update multiples (the final state is always saved)",
    )
    parser.add_argument(
        "--log-path", type=Path, help="append structured JSON Lines here"
    )
    parser.add_argument(
        "--log-interval",
        type=positive_int,
        default=DEFAULT_LOG_INTERVAL,
        help="emit update records on completed-update multiples",
    )
    parser.add_argument(
        "--target-updates",
        "--updates",
        dest="target_updates",
        type=positive_int,
        help="absolute completed PPO-update target",
    )
    parser.add_argument(
        "--target-environment-steps",
        "--environment-steps",
        dest="target_environment_steps",
        type=positive_int,
        help="absolute logical environment-step target",
    )

    # New-run settings default to None so resume can distinguish an omitted
    # option from an explicit compatibility assertion.
    parser.add_argument("--seed", type=uint32_seed)
    parser.add_argument("--pool-size", type=positive_int)
    parser.add_argument("--batch-size", type=positive_int)
    parser.add_argument("--rollout-length", type=positive_int)
    parser.add_argument(
        "--num-epochs", "--epochs", dest="num_epochs", type=positive_int
    )
    parser.add_argument(
        "--num-minibatches",
        "--minibatches",
        dest="num_minibatches",
        type=positive_int,
    )
    parser.add_argument(
        "--compute-dtype", choices=("float32", "bfloat16")
    )
    parser.add_argument("--gamma", type=finite_float)
    parser.add_argument("--learning-rate", type=finite_float)
    parser.add_argument("--actor-max-grad-norm", type=positive_float)
    parser.add_argument("--critic-max-grad-norm", type=positive_float)
    parser.add_argument("--warmup-gradient-steps", type=nonnegative_int)
    decay_group = parser.add_mutually_exclusive_group()
    decay_group.add_argument(
        "--decay-environment-steps",
        type=positive_int,
        help="derive the cosine horizon from this intended environment budget",
    )
    decay_group.add_argument(
        "--decay-gradient-steps",
        type=nonnegative_int,
        help="explicit cosine horizon override in optimizer steps",
    )
    return parser.parse_args(argv)


def _batch_size(session) -> int:
    return int(session.collector_state.game_state.armies.shape[0])


def _pool_size(session) -> int:
    return int(session.pool.armies.shape[0])


def _update_step(session) -> int:
    return int(np.asarray(jax.device_get(session.learner_state.update_step)))


def _optimizer_step(session) -> int:
    return int(
        np.asarray(
            jax.device_get(session.learner_state.optimizer_state.step)
        )
    )


def _environment_steps(session) -> int:
    return L.environment_steps_to_int(session.learner_state.environment_steps)


def _validate_training_shape(
    *,
    pool_size: int,
    batch_size: int,
    config,
    require_competition_pool: bool = False,
) -> None:
    _require_stack()
    dimension_count = len(R.COMPETITION_DIMENSIONS)
    if require_competition_pool and (
        pool_size < dimension_count or pool_size % dimension_count
    ):
        raise ValueError(
            "pool size must be at least 16 and divisible by the 16 ordered "
            "competition dimensions"
        )
    if not 0 < batch_size <= pool_size:
        raise ValueError("batch size must be in 1..pool_size")
    sample_count = batch_size * config.rollout_length * R.NUM_PLAYERS
    if sample_count % config.num_minibatches:
        raise ValueError(
            f"{sample_count} two-seat PPO samples must divide evenly into "
            f"{config.num_minibatches} minibatches"
        )


def _build_seed_policy(_params, inputs, _key):
    """Feed one general-adjacent tile until a legal build is available."""
    build_available = jax.numpy.any(inputs.build_mask)
    own_general = (
        inputs.planes[F.CHANNELS.index("own_general")] > 0.5
    )
    feed_mask = inputs.move_mask8[: P.NUM_DIRECTIONS] & own_general[None]
    feed = P.encode_action(
        P.TYPE_MOVE,
        jax.numpy.argmax(feed_mask.reshape(-1)),
        F.ACTOR_BOARD_SIZE,
        F.ACTOR_BOARD_SIZE,
    )
    passed = P.encode_action(
        P.TYPE_PASS,
        0,
        F.ACTOR_BOARD_SIZE,
        F.ACTOR_BOARD_SIZE,
    )
    action = jax.numpy.where(
        ~build_available & jax.numpy.any(feed_mask), feed, passed
    )
    return action, jax.numpy.float32(0.0)


def _build_seed_critic(_params, _inputs):
    """Avoid compiling the production critic for discarded seed rollouts."""
    zero = jax.numpy.float32(0.0)
    return C.CriticOutputs(full_value=zero, opening_value=zero)


def _seed_build_reservoir(session, build_config):
    """Create a discarded deterministic funnel and capture exact boundaries."""
    if not isinstance(build_config, BR.BuildOpportunityConfig):
        raise TypeError("build_config must be a BuildOpportunityConfig")
    if not session.env.build_castles:
        raise ValueError("Stage 8 requires build_castles to be enabled")

    opening_config = CU.config_from_curriculum_state(
        session.curriculum_state
    )
    scheduled_runtime = CU.runtime_for_environment_steps(
        opening_config, 0, session.config.gamma
    )
    # The seed source must be full games even for a custom Stage 8 schedule,
    # while all other frozen episode metadata must match production. In
    # particular, injected continuations retain the scheduled PBRS scale.
    runtime = CU.CurriculumRuntime(
        opening_probability=jax.numpy.float32(0.0),
        pbrs_scale=scheduled_runtime.pbrs_scale,
        gamma=scheduled_runtime.gamma,
    )
    seed_key = jrandom.fold_in(
        jrandom.PRNGKey(session.run_provenance.initial_seed),
        0x4255494C,
    )
    seed_state = R.initialize_from_pool(
        session.pool,
        seed_key,
        num_envs=_batch_size(session),
        curriculum_config=opening_config,
        runtime=runtime,
        full_horizon=session.env.truncation,
    )
    seed_step = R.make_rollout_chunk(
        session.env,
        1,
        policy_apply=_build_seed_policy,
        critic_apply=_build_seed_critic,
        truncation_bootstrap_capacity=(
            session.config.truncation_bootstrap_capacity
        ),
        curriculum_config=opening_config,
    )
    target_size = min(
        _batch_size(session),
        max(
            build_config.seed_min_size,
            math.ceil(
                build_config.target_lane_fraction * _batch_size(session)
            ),
        ),
    )
    if target_size > build_config.capacity:
        raise ValueError(
            "build reservoir capacity is smaller than the initial mixture "
            f"requirement: need {target_size}, got {build_config.capacity}"
        )
    reservoir = BR.BuildReservoir(snapshot=None, eligible_seen=0)
    best_eligible = 0
    for step in range(build_config.seed_max_steps + 1):
        eligible = np.asarray(
            jax.device_get(
                BR.eligibility_by_lane(seed_state, session.env)
            ),
            dtype=bool,
        )
        best_eligible = max(best_eligible, int(np.count_nonzero(eligible)))
        if best_eligible >= target_size:
            reservoir = BR.update_from_state(
                reservoir,
                seed_state,
                session.pool,
                session.env,
                build_config,
                seed=session.run_provenance.initial_seed,
                update_step=0,
            )
            if reservoir.size >= target_size:
                return reservoir
        if step == build_config.seed_max_steps:
            break
        seed_chunk = seed_step(
            None,
            None,
            seed_state,
            session.pool,
            runtime,
        )
        jax.block_until_ready(seed_chunk)
        seed_state = seed_chunk.final_state
        del seed_chunk
    raise RuntimeError(
        "Stage 8 build-opportunity funnel failed to seed the reservoir: "
        f"needed {target_size}, observed {best_eligible} eligible lanes in "
        f"{build_config.seed_max_steps} steps"
    )


def _deathtouch_seed_policy(_params, inputs, _key):
    """Preserve a genuine full game until the Stage 9 continuation window."""
    return (
        P.encode_action(
            P.TYPE_PASS,
            0,
            inputs.build_mask.shape[0],
            inputs.build_mask.shape[1],
        ),
        jax.numpy.float32(0.0),
    )


def _seed_deathtouch_reservoir(session, deathtouch_config):
    """Roll discarded pass trajectories to the window and snapshot them.

    A bounded scan chunk is reused so the default turn-750 seed does not
    materialize one enormous rollout.  The final short chunk lands exactly on
    ``window_start`` for custom configurations rather than skipping over it.
    """
    if not isinstance(
        deathtouch_config, DR.DeathtouchCurriculumConfig
    ):
        raise TypeError(
            "deathtouch_config must be a DeathtouchCurriculumConfig"
        )
    if session.env.deathtouch_turn is None:
        raise ValueError("Stage 9 requires deathtouch to be enabled")
    if not (
        deathtouch_config.window_start
        <= session.env.deathtouch_turn
        <= deathtouch_config.window_end
    ):
        raise ValueError(
            "Stage 9 window must contain the environment deathtouch turn"
        )

    opening_config = CU.config_from_curriculum_state(
        session.curriculum_state
    )
    scheduled_runtime = CU.runtime_for_environment_steps(
        opening_config, 0, session.config.gamma
    )
    runtime = CU.CurriculumRuntime(
        opening_probability=jax.numpy.float32(0.0),
        pbrs_scale=scheduled_runtime.pbrs_scale,
        gamma=scheduled_runtime.gamma,
    )
    seed_key = jrandom.fold_in(
        jrandom.PRNGKey(session.run_provenance.initial_seed),
        0x44454144,
    )
    seed_state = R.initialize_from_pool(
        session.pool,
        seed_key,
        num_envs=_batch_size(session),
        curriculum_config=opening_config,
        runtime=runtime,
        full_horizon=session.env.truncation,
    )
    target_size = min(
        _batch_size(session),
        max(
            deathtouch_config.seed_min_size,
            math.ceil(
                deathtouch_config.target_lane_fraction
                * _batch_size(session)
            ),
        ),
    )
    if target_size > deathtouch_config.capacity:
        raise ValueError(
            "deathtouch reservoir capacity is smaller than the initial "
            f"mixture requirement: need {target_size}, got "
            f"{deathtouch_config.capacity}"
        )

    reservoir = DR.DeathtouchReservoir(snapshot=None, eligible_seen=0)
    seed_steps: dict[int, Callable] = {}
    while True:
        eligible = np.asarray(
            jax.device_get(
                DR.eligibility_by_lane(seed_state, deathtouch_config)
            ),
            dtype=bool,
        )
        eligible_lanes = np.flatnonzero(eligible).astype(
            np.int64, copy=False
        )
        if int(eligible_lanes.size) >= target_size:
            # Retain exactly the bounded bootstrap requirement, rather than
            # accidentally ingesting every eligible lane in a large batch.
            seed_candidates = R.select_collector_lanes(
                seed_state, eligible_lanes[:target_size]
            )
            reservoir = DR.update_from_state(
                reservoir,
                seed_candidates,
                session.pool,
                session.env,
                deathtouch_config,
                seed=session.run_provenance.initial_seed,
                update_step=0,
            )
            if reservoir.size >= target_size:
                if reservoir.size != target_size:
                    raise RuntimeError(
                        "Stage 9 pass funnel captured more than its bounded "
                        "bootstrap target"
                    )
                return DR.DeathtouchReservoir(
                    snapshot=reservoir.snapshot,
                    eligible_seen=0,
                    injected_lanes=reservoir.injected_lanes,
                    discarded_attributions=(
                        reservoir.discarded_attributions
                    ),
                    bootstrap_lanes=reservoir.size,
                )

        turns = np.asarray(
            jax.device_get(seed_state.game_state.time), dtype=np.int64
        )
        minimum_turn = int(np.min(turns))
        maximum_turn = int(np.max(turns))
        if maximum_turn > deathtouch_config.window_end:
            raise RuntimeError(
                "Stage 9 pass funnel crossed the continuation window "
                f"without seeding {target_size} lanes"
            )
        remaining = max(deathtouch_config.window_start - minimum_turn, 1)
        step_count = min(deathtouch_config.seed_chunk_steps, remaining)
        if step_count not in seed_steps:
            seed_steps[step_count] = R.make_rollout_chunk(
                session.env,
                step_count,
                policy_apply=_deathtouch_seed_policy,
                critic_apply=_build_seed_critic,
                truncation_bootstrap_capacity=(
                    session.config.truncation_bootstrap_capacity
                ),
                curriculum_config=opening_config,
            )
        seed_chunk = seed_steps[step_count](
            None,
            None,
            seed_state,
            session.pool,
            runtime,
        )
        jax.block_until_ready(seed_chunk)
        seed_state = seed_chunk.final_state
        del seed_chunk


def initialize_session(
    *,
    seed: int,
    batch_size: int,
    pool_size: int,
    config,
    curriculum_state: Any = None,
    opponent_archive_metadata: Any = None,
):
    """Create a complete new competition-pool checkpoint bundle."""
    _require_stack()
    if type(seed) is not int or not 0 <= seed < (1 << 32):
        raise ValueError("seed must be an integer in [0, 2^32)")
    if not isinstance(config, L.PPOConfig):
        raise TypeError("config must be a PPOConfig")
    _validate_training_shape(
        pool_size=pool_size,
        batch_size=batch_size,
        config=config,
        require_competition_pool=True,
    )
    pool_key, actor_key, critic_key, collector_key, learner_key = jrandom.split(
        jrandom.PRNGKey(seed), 5
    )
    env, pool = R.create_competition_pool(pool_key, pool_size)
    learner_state = L.init_learner_state(
        N.init_actor(actor_key), C.init_critic(critic_key), learner_key
    )
    if curriculum_state is None:
        if DEFAULT_CURRICULUM_FACTORY is None:
            curriculum_state = {
                "version": 1,
                "stage": 6,
                "phase": 0,
                "enabled": False,
            }
        else:
            curriculum_state = DEFAULT_CURRICULUM_FACTORY()
    curriculum_config = CU.config_from_curriculum_state(curriculum_state)
    build_config = BR.config_from_curriculum_state(curriculum_state)
    deathtouch_config = DR.config_from_curriculum_state(curriculum_state)
    runtime = CU.runtime_for_environment_steps(
        curriculum_config, 0, config.gamma
    )
    collector_state = R.initialize_from_pool(
        pool,
        collector_key,
        num_envs=batch_size,
        curriculum_config=curriculum_config,
        runtime=runtime,
        full_horizon=env.truncation,
    )
    if opponent_archive_metadata is None:
        opponent_archive_metadata = []
    session = K.CheckpointBundle(
        learner_state=learner_state,
        collector_state=collector_state,
        pool=pool,
        env=env,
        config=config,
        run_provenance=K.RunProvenance(initial_seed=seed),
        curriculum_state=curriculum_state,
        opponent_archive_metadata=opponent_archive_metadata,
        build_reservoir=(
            None
            if build_config is None
            else BR.BuildReservoir(snapshot=None, eligible_seen=0)
        ),
        deathtouch_reservoir=(
            None
            if deathtouch_config is None
            else DR.DeathtouchReservoir(snapshot=None, eligible_seen=0)
        ),
    )
    if build_config is not None:
        session = dataclasses.replace(
            session,
            build_reservoir=_seed_build_reservoir(session, build_config),
        )
    if deathtouch_config is not None:
        session = dataclasses.replace(
            session,
            deathtouch_reservoir=_seed_deathtouch_reservoir(
                session, deathtouch_config
            ),
        )
    jax.block_until_ready((pool, learner_state, collector_state))
    return session


def load_session(path: str | os.PathLike):
    """Load and fully validate an exact update-boundary continuation."""
    _require_stack()
    return K.load_checkpoint(path)


def checkpoint_session(
    path: str | os.PathLike, session, *, replacement_guard=None
) -> None:
    """Atomically persist a session through the canonical checkpoint format."""
    _require_stack()
    K.save_checkpoint(
        path,
        session.learner_state,
        session.collector_state,
        session.pool,
        session.env,
        session.config,
        session.run_provenance,
        session.curriculum_state,
        session.opponent_archive_metadata,
        build_reservoir=session.build_reservoir,
        deathtouch_reservoir=session.deathtouch_reservoir,
        replacement_guard=replacement_guard,
    )

def build_executables(session) -> TrainExecutables:
    """Build the two jitted functions used by every update in a session."""
    _require_stack()
    _validate_training_shape(
        pool_size=_pool_size(session),
        batch_size=_batch_size(session),
        config=session.config,
    )
    curriculum_config = CU.config_from_curriculum_state(
        session.curriculum_state
    )
    collect = R.make_rollout_chunk(
        session.env,
        session.config.rollout_length,
        policy_apply=L.make_policy_apply(session.config),
        critic_apply=L.make_critic_apply(session.config),
        truncation_bootstrap_capacity=(
            session.config.truncation_bootstrap_capacity
        ),
        curriculum_config=curriculum_config,
    )
    return TrainExecutables(
        collect=collect,
        update=L.make_ppo_update(session.config),
    )


def _diagnostics_record(diagnostics) -> dict[str, float]:
    result = {}
    for name, value in zip(diagnostics._fields, diagnostics):
        array = np.asarray(jax.device_get(value))
        if array.shape != ():
            raise ValueError(f"PPO diagnostic {name} must be scalar")
        scalar = float(array)
        if not math.isfinite(scalar):
            raise FloatingPointError(
                f"PPO diagnostic {name} is non-finite: {scalar}"
            )
        result[name] = scalar
    return result


def _rollout_record(
    chunk, *, include_opening_diagnostics: bool = False
) -> dict[str, Any]:
    """Materialize the canonical host-side rollout summary once."""
    return OM.summarize_rollout(
        chunk,
        include_opening_diagnostics=include_opening_diagnostics,
    )


def run_update(
    session,
    executables: TrainExecutables | None = None,
    *,
    materialize_metrics: bool = True,
) -> UpdateResult:
    """Collect one rollout and complete one PPO update at an exact boundary."""
    if type(materialize_metrics) is not bool:
        raise TypeError("materialize_metrics must be a bool")
    if executables is None:
        executables = build_executables(session)
    environment_steps = _batch_size(session) * session.config.rollout_length
    curriculum_config = CU.config_from_curriculum_state(
        session.curriculum_state
    )
    build_config = BR.config_from_curriculum_state(
        session.curriculum_state
    )
    deathtouch_config = DR.config_from_curriculum_state(
        session.curriculum_state
    )
    runtime = CU.runtime_for_environment_steps(
        curriculum_config,
        _environment_steps(session),
        session.config.gamma,
    )
    total_start = time.perf_counter()
    collect_start = time.perf_counter()
    collector_state = session.collector_state
    build_reservoir = session.build_reservoir
    deathtouch_reservoir = session.deathtouch_reservoir
    mixture_metrics = None
    deathtouch_mixture_metrics = None
    completed_update = _update_step(session)
    if deathtouch_config is not None:
        if type(deathtouch_reservoir) is not DR.DeathtouchReservoir:
            raise ValueError(
                "Stage 9 session is missing its deathtouch reservoir"
            )
        (
            collector_state,
            deathtouch_reservoir,
            deathtouch_mixture_metrics,
        ) = DR.mix_into_state(
            deathtouch_reservoir,
            collector_state,
            session.pool,
            session.env,
            deathtouch_config,
            seed=session.run_provenance.initial_seed,
            update_step=completed_update,
        )
    if build_config is not None:
        if type(build_reservoir) is not BR.BuildReservoir:
            raise ValueError(
                "Stage 8 session is missing its build opportunity reservoir"
            )
        build_mix_kwargs = {
            "seed": session.run_provenance.initial_seed,
            "update_step": completed_update,
        }
        if deathtouch_config is not None:
            build_mix_kwargs["protected_lanes"] = DR.eligibility_by_lane(
                collector_state, deathtouch_config
            )
        (
            collector_state,
            build_reservoir,
            mixture_metrics,
        ) = BR.mix_into_state(
            build_reservoir,
            collector_state,
            session.pool,
            session.env,
            build_config,
            **build_mix_kwargs,
        )
    chunk = executables.collect(
        session.learner_state.actor_params,
        session.learner_state.critic_params,
        collector_state,
        session.pool,
        runtime,
    )
    jax.block_until_ready(chunk)
    if build_config is not None:
        build_reservoir = BR.update_from_state(
            build_reservoir,
            chunk.final_state,
            session.pool,
            session.env,
            build_config,
            seed=session.run_provenance.initial_seed,
            update_step=completed_update,
        )
    if deathtouch_config is not None:
        deathtouch_reservoir = DR.update_from_state(
            deathtouch_reservoir,
            chunk.final_state,
            session.pool,
            session.env,
            deathtouch_config,
            seed=session.run_provenance.initial_seed,
            update_step=completed_update,
        )
    collector_seconds = time.perf_counter() - collect_start

    learner_start = time.perf_counter()
    learner_state, diagnostics = executables.update(
        session.learner_state, chunk
    )
    jax.block_until_ready((learner_state, diagnostics))
    learner_seconds = time.perf_counter() - learner_start
    total_seconds = time.perf_counter() - total_start
    # This scalar-only host check is the per-update numerical tripwire. Only
    # the much larger rollout summary is deferred to a logging boundary.
    diagnostic_values = _diagnostics_record(diagnostics)
    next_session = dataclasses.replace(
        session,
        learner_state=learner_state,
        collector_state=chunk.final_state,
        build_reservoir=build_reservoir,
        deathtouch_reservoir=deathtouch_reservoir,
    )
    metrics = {
        "environment_steps_this_update": environment_steps,
        "collector_seconds": collector_seconds,
        "learner_seconds": learner_seconds,
        "total_seconds": total_seconds,
        "environment_steps_per_second": environment_steps / total_seconds,
        "curriculum": {
            "opening_probability": float(runtime.opening_probability),
            "pbrs_scale": float(runtime.pbrs_scale),
            "gamma": float(runtime.gamma),
        },
    }
    if materialize_metrics:
        metrics["rollout"] = _rollout_record(
            chunk, include_opening_diagnostics=curriculum_config is not None
        )
        metrics["diagnostics"] = diagnostic_values
        if build_config is not None:
            metrics["build"] = BM.summarize_build_rollout(
                chunk,
                learner_diagnostics=diagnostics,
                mixture_metrics=mixture_metrics,
            )
        if deathtouch_config is not None:
            metrics["deathtouch"] = DM.summarize_deathtouch_rollout(
                chunk,
                mixture_metrics=deathtouch_mixture_metrics,
                window_start=deathtouch_config.window_start,
                window_end=deathtouch_config.window_end,
            )
    return UpdateResult(
        session=next_session,
        chunk=chunk,
        diagnostics=diagnostics,
        metrics=metrics,
    )


def run_updates(
    session,
    num_updates: int,
    *,
    executables: TrainExecutables | None = None,
    callback: Callable[[UpdateResult], None] | None = None,
) -> RunResult:
    """Run an exact number of updates without retaining old rollout chunks."""
    if type(num_updates) is not int or num_updates < 0:
        raise ValueError("num_updates must be a nonnegative integer")
    if executables is None:
        executables = build_executables(session)
    last = None
    for index in range(num_updates):
        result = run_update(session, executables)
        session = result.session
        if callback is not None:
            callback(result)
        if index + 1 == num_updates:
            last = result
        else:
            del result
    return RunResult(
        session=session,
        updates_executed=num_updates,
        last_update=last,
        stop_reason="update_count",
    )


def _counter_record(session) -> dict[str, int]:
    return {
        "update_step": _update_step(session),
        "optimizer_step": _optimizer_step(session),
        "environment_steps": _environment_steps(session),
    }


def _validate_training_targets(
    session,
    *,
    target_updates: int | None,
    target_environment_steps: int | None,
) -> None:
    if target_updates is None and target_environment_steps is None:
        raise ValueError("at least one absolute training target is required")
    for name, value in (
        ("target_updates", target_updates),
        ("target_environment_steps", target_environment_steps),
    ):
        if value is not None and (
            type(value) is not int or value < 0
        ):
            raise ValueError(f"{name} must be a nonnegative integer")
    current_update = _update_step(session)
    current_environment_steps = _environment_steps(session)
    if target_updates is not None and target_updates < current_update:
        raise ValueError("target_updates is behind the checkpoint counter")
    if (
        target_environment_steps is not None
        and target_environment_steps < current_environment_steps
    ):
        raise ValueError(
            "target_environment_steps is behind the checkpoint counter"
        )


def _stop_reason(
    session,
    *,
    target_updates: int | None,
    target_environment_steps: int | None,
) -> str | None:
    if target_updates is not None and _update_step(session) >= target_updates:
        return "target_updates"
    if (
        target_environment_steps is not None
        and _environment_steps(session) >= target_environment_steps
    ):
        return "target_environment_steps"
    return None


def _should_materialize_next_update(
    session,
    *,
    log_interval: int,
    target_updates: int | None,
    target_environment_steps: int | None,
) -> bool:
    """Return whether the next boundary will be logged or stop the run."""
    next_update = _update_step(session) + 1
    next_environment_steps = _environment_steps(session) + (
        _batch_size(session) * session.config.rollout_length
    )
    return (
        next_update % log_interval == 0
        or (
            target_updates is not None
            and next_update >= target_updates
        )
        or (
            target_environment_steps is not None
            and next_environment_steps >= target_environment_steps
        )
    )


def _checkpoint_event(
    path: Path,
    session,
    *,
    reason: str,
    seconds: float,
) -> dict[str, Any]:
    return {
        "schema_version": LOG_SCHEMA_VERSION,
        "event": "checkpoint",
        "reason": reason,
        "path": str(path),
        "bytes": path.stat().st_size,
        "checkpoint_seconds": seconds,
        **_counter_record(session),
    }


def _checkpoint_and_refresh(path, session, output_lock=None) -> None:
    if output_lock is None:
        checkpoint_session(path, session)
        return
    checkpoint_session(
        path,
        session,
        replacement_guard=output_lock.replacement_guard,
    )
    output_lock.refresh_data_file()


def _save_and_log(
    path: Path,
    session,
    logger: JsonlLogger,
    *,
    reason: str,
    output_lock=None,
) -> None:
    start = time.perf_counter()
    _checkpoint_and_refresh(path, session, output_lock)
    seconds = time.perf_counter() - start
    logger.emit(
        _checkpoint_event(path, session, reason=reason, seconds=seconds)
    )


def run_training(
    session,
    *,
    checkpoint_path: str | os.PathLike,
    checkpoint_interval: int,
    log_interval: int,
    target_updates: int | None,
    target_environment_steps: int | None,
    logger: JsonlLogger,
    output_lock=None,
) -> RunResult:
    """Run to the first absolute target, checkpointing only exact boundaries."""
    if type(checkpoint_interval) is not int or checkpoint_interval <= 0:
        raise ValueError("checkpoint_interval must be positive")
    if type(log_interval) is not int or log_interval <= 0:
        raise ValueError("log_interval must be positive")
    _validate_training_targets(
        session,
        target_updates=target_updates,
        target_environment_steps=target_environment_steps,
    )

    checkpoint_path = Path(checkpoint_path)
    executables = build_executables(session)
    logger.emit(
        {
            "schema_version": LOG_SCHEMA_VERSION,
            "event": "run_start",
            "batch_size": _batch_size(session),
            "pool_size": _pool_size(session),
            "grid_min": session.env.min_grid_size,
            "grid_max": session.env.max_grid_size,
            "target_updates": target_updates,
            "target_environment_steps": target_environment_steps,
            "ppo_config": session.config.to_dict(),
            "curriculum_state": session.curriculum_state,
            "resolved_decay_gradient_steps": (
                L.resolve_decay_gradient_steps(
                    session.config, _batch_size(session)
                )
            ),
            **_counter_record(session),
        }
    )

    updates_executed = 0
    last_result = None
    last_checkpoint_update = None
    reason = _stop_reason(
        session,
        target_updates=target_updates,
        target_environment_steps=target_environment_steps,
    )
    try:
        while reason is None:
            materialize_metrics = _should_materialize_next_update(
                session,
                log_interval=log_interval,
                target_updates=target_updates,
                target_environment_steps=target_environment_steps,
            )
            result = run_update(
                session,
                executables,
                materialize_metrics=materialize_metrics,
            )
            session = result.session
            updates_executed += 1
            update_step = _update_step(session)
            reason = _stop_reason(
                session,
                target_updates=target_updates,
                target_environment_steps=target_environment_steps,
            )
            if update_step % log_interval == 0 or reason is not None:
                try:
                    logger.emit(
                        {
                            "schema_version": LOG_SCHEMA_VERSION,
                            "event": "update",
                            **_counter_record(session),
                            **result.metrics,
                        }
                    )
                except Exception:
                    _checkpoint_and_refresh(checkpoint_path, session, output_lock)
                    raise
            if update_step % checkpoint_interval == 0:
                _save_and_log(
                    checkpoint_path,
                    session,
                    logger,
                    reason="periodic",
                    output_lock=output_lock,
                )
                last_checkpoint_update = update_step
            if reason is not None:
                last_result = result
            else:
                del result
        if last_checkpoint_update != _update_step(session):
            _save_and_log(
                checkpoint_path, session, logger, reason="final",
                output_lock=output_lock,
            )
    except KeyboardInterrupt:
        _save_and_log(
            checkpoint_path,
            session,
            logger,
            reason="interrupted",
            output_lock=output_lock,
        )
        logger.emit(
            {
                "schema_version": LOG_SCHEMA_VERSION,
                "event": "run_stop",
                "reason": "interrupted",
                **_counter_record(session),
            }
        )
        raise

    logger.emit(
        {
            "schema_version": LOG_SCHEMA_VERSION,
            "event": "run_stop",
            "reason": reason,
            "updates_executed": updates_executed,
            **_counter_record(session),
        }
    )
    return RunResult(
        session=session,
        updates_executed=updates_executed,
        last_update=last_result,
        stop_reason=reason,
    )


def _resolved_new_shape(args) -> tuple[int, int, int, int, int, str]:
    return (
        DEFAULT_POOL_SIZE if args.pool_size is None else args.pool_size,
        DEFAULT_BATCH_SIZE if args.batch_size is None else args.batch_size,
        (
            DEFAULT_ROLLOUT_LENGTH
            if args.rollout_length is None
            else args.rollout_length
        ),
        DEFAULT_NUM_EPOCHS if args.num_epochs is None else args.num_epochs,
        (
            DEFAULT_NUM_MINIBATCHES
            if args.num_minibatches is None
            else args.num_minibatches
        ),
        (
            DEFAULT_COMPUTE_DTYPE
            if args.compute_dtype is None
            else args.compute_dtype
        ),
    )


def _config_for_new_run(args):
    base = L.PPOConfig()
    _, batch_size, rollout_length, num_epochs, num_minibatches, compute_dtype = (
        _resolved_new_shape(args)
    )
    target_budgets = []
    if args.target_environment_steps is not None:
        target_budgets.append(args.target_environment_steps)
    if args.target_updates is not None:
        target_budgets.append(
            args.target_updates * batch_size * rollout_length
        )
    inferred_budget = (
        min(target_budgets)
        if target_budgets
        else DEFAULT_DECAY_ENVIRONMENT_STEPS
    )
    decay_environment_steps = (
        inferred_budget
        if args.decay_environment_steps is None
        else args.decay_environment_steps
    )
    replacements = {
        "rollout_length": rollout_length,
        "num_epochs": num_epochs,
        "num_minibatches": num_minibatches,
        "compute_dtype": compute_dtype,
        "decay_gradient_steps": args.decay_gradient_steps,
        "decay_environment_steps": decay_environment_steps,
    }
    optional = {
        "gamma": args.gamma,
        "learning_rate": args.learning_rate,
        "actor_max_grad_norm": args.actor_max_grad_norm,
        "critic_max_grad_norm": args.critic_max_grad_norm,
        "warmup_gradient_steps": args.warmup_gradient_steps,
    }
    replacements.update(
        {name: value for name, value in optional.items() if value is not None}
    )
    return dataclasses.replace(base, **replacements)


def _validate_resume_options(args, session) -> None:
    if args.seed is not None:
        raise ValueError("--seed is valid only when starting a new run")
    assertions = {
        "pool_size": (_pool_size(session), args.pool_size),
        "batch_size": (_batch_size(session), args.batch_size),
        "rollout_length": (
            session.config.rollout_length,
            args.rollout_length,
        ),
        "num_epochs": (session.config.num_epochs, args.num_epochs),
        "num_minibatches": (
            session.config.num_minibatches,
            args.num_minibatches,
        ),
        "compute_dtype": (
            session.config.compute_dtype,
            args.compute_dtype,
        ),
        "gamma": (session.config.gamma, args.gamma),
        "learning_rate": (
            session.config.learning_rate,
            args.learning_rate,
        ),
        "actor_max_grad_norm": (
            session.config.actor_max_grad_norm,
            args.actor_max_grad_norm,
        ),
        "critic_max_grad_norm": (
            session.config.critic_max_grad_norm,
            args.critic_max_grad_norm,
        ),
        "warmup_gradient_steps": (
            session.config.warmup_gradient_steps,
            args.warmup_gradient_steps,
        ),
        "decay_gradient_steps": (
            session.config.decay_gradient_steps,
            args.decay_gradient_steps,
        ),
    }
    if args.decay_environment_steps is not None:
        actual_environment_schedule = (
            session.config.decay_environment_steps
            if session.config.decay_gradient_steps is None
            else "checkpoint uses --decay-gradient-steps"
        )
        assertions["decay_environment_steps"] = (
            actual_environment_schedule,
            args.decay_environment_steps,
        )
    mismatches = {
        name: {"checkpoint": actual, "requested": requested}
        for name, (actual, requested) in assertions.items()
        if requested is not None and actual != requested
    }
    if mismatches:
        raise ValueError(
            "resume options conflict with checkpoint-bound state: "
            + json.dumps(mismatches, sort_keys=True)
        )


def _prepare_session(args):
    resume_path = args.resume_from
    if args.resume:
        resume_path = args.checkpoint
    if resume_path is not None:
        if not resume_path.is_file():
            raise FileNotFoundError(f"resume checkpoint not found: {resume_path}")
        session = load_session(resume_path)
        _validate_resume_options(args, session)
        if (
            args.checkpoint != resume_path
            and args.checkpoint.exists()
            and not args.overwrite_checkpoint
        ):
            raise FileExistsError(
                f"output checkpoint already exists: {args.checkpoint}; "
                "pass --overwrite-checkpoint to replace it"
            )
        return session, "resume"

    if args.checkpoint.exists() and not args.overwrite_checkpoint:
        raise FileExistsError(
            f"checkpoint already exists: {args.checkpoint}; pass --resume or "
            "--overwrite-checkpoint"
        )
    pool_size, batch_size, _, _, _, _ = _resolved_new_shape(args)
    config = _config_for_new_run(args)
    seed = DEFAULT_SEED if args.seed is None else args.seed
    return (
        initialize_session(
            seed=seed,
            batch_size=batch_size,
            pool_size=pool_size,
            config=config,
        ),
        "new",
    )


def _file_sha256(path: str | os.PathLike) -> str:
    """Hash a checkpoint with bounded host memory."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            payload = handle.read(1 << 20)
            if not payload:
                break
            digest.update(payload)
    return digest.hexdigest()


def _paths_refer_to_same_file(left: Path, right: Path) -> bool:
    """Recognize lexical, symlink, and hard-link aliases without requiring files."""
    try:
        return os.path.samefile(left, right)
    except FileNotFoundError:
        pass
    except OSError:
        pass
    try:
        return left.resolve(strict=False) == right.resolve(strict=False)
    except OSError as error:
        raise ValueError("cannot resolve checkpoint and log paths safely") from error


def _validate_cli(args) -> None:
    if args.target_updates is None and args.target_environment_steps is None:
        raise ValueError(
            "at least one training target is required: use "
            "--target-updates or --target-environment-steps"
        )
    if args.checkpoint.is_symlink():
        raise ValueError(
            "output checkpoint path must not be a symbolic link"
        )
    if args.log_path is not None:
        protected_paths = [("output checkpoint", args.checkpoint)]
        if args.resume_from is not None:
            protected_paths.append(("resume checkpoint", args.resume_from))
        for role, path in protected_paths:
            if _paths_refer_to_same_file(args.log_path, path):
                raise ValueError(
                    f"log path and {role} path must be different"
                )


def _cli_lock_paths(args) -> tuple[Path, ...]:
    """Return source/output/log targets; aliases are deduplicated later."""
    paths = [args.checkpoint]
    resume_source = args.resume_from
    if args.resume:
        resume_source = args.checkpoint
    if resume_source is not None:
        paths.append(resume_source)
    if args.log_path is not None:
        paths.append(args.log_path)
    return tuple(paths)


def _run_locked(args, *, locks: CheckpointRunLocks | None = None) -> None:
    resume_source = args.resume_from
    if args.resume:
        resume_source = args.checkpoint
    identity_paths = [("output checkpoint before replace", args.checkpoint)]
    if resume_source is not None:
        identity_paths.append(
            ("resume checkpoint before replace", resume_source)
        )
    with PreservedPathIdentities(identity_paths) as preserved:
        _run_with_preserved(
            args, locks=locks, preserved=preserved
        )


def _validate_required_curriculum_state(curriculum_state) -> None:
    if REQUIRED_CURRICULUM_STAGE is not None:
        curriculum_config = CU.config_from_curriculum_state(
            curriculum_state
        )
        if (
            curriculum_config is None
            or curriculum_state.get("stage") != REQUIRED_CURRICULUM_STAGE
        ):
            raise ValueError(
                f"{PROGRAM_NAME} requires an enabled Stage "
                f"{REQUIRED_CURRICULUM_STAGE} curriculum checkpoint; "
                "start a new run or provide an explicitly upgraded checkpoint"
            )
    if REQUIRED_CURRICULUM_VALIDATOR is not None:
        REQUIRED_CURRICULUM_VALIDATOR(curriculum_state)


def _run_with_preserved(args, *, locks, preserved) -> None:
    session, mode = _prepare_session(args)
    _validate_required_curriculum_state(session.curriculum_state)
    _validate_training_targets(
        session,
        target_updates=args.target_updates,
        target_environment_steps=args.target_environment_steps,
    )
    seed = session.run_provenance.initial_seed
    resume_source = (
        None if mode == "new" else args.resume_from or args.checkpoint
    )
    source_checkpoint_sha256 = (
        None
        if resume_source is None
        else _file_sha256(resume_source)
    )
    output_lock = (
        None if locks is None else locks.lock_for(args.checkpoint)
    )
    log_lock = (
        None if locks is None or args.log_path is None
        else locks.lock_for(args.log_path)
    )
    if args.checkpoint.is_symlink():
        raise ValueError(
            "output checkpoint path must not be a symbolic link"
        )
    checkpoint_start = time.perf_counter()
    _checkpoint_and_refresh(args.checkpoint, session, output_lock)
    checkpoint_seconds = time.perf_counter() - checkpoint_start
    preserved.capture(
        "committed output checkpoint", args.checkpoint
    )
    protected_paths = [("output checkpoint", args.checkpoint)]
    if resume_source is not None:
        protected_paths.append(
            ("resume checkpoint", resume_source)
        )
    with JsonlLogger(
        args.log_path,
        protected_paths=protected_paths,
        protected_descriptors=preserved.descriptors,
        held_lock=log_lock,
    ) as logger:
        preserved.close()
        if locks is not None:
            locks.release_source_locks()
        logger.emit(
            {
                "schema_version": LOG_SCHEMA_VERSION,
                "event": "session",
                "mode": mode,
                "checkpoint": str(args.checkpoint),
                "seed": seed,
                "resume_source": (
                    None if resume_source is None else str(resume_source)
                ),
                "source_checkpoint_sha256": source_checkpoint_sha256,
                "backend": jax.default_backend(),
            }
        )
        logger.emit(
            _checkpoint_event(
                args.checkpoint,
                session,
                reason="initial",
                seconds=checkpoint_seconds,
            )
        )
        run_training(
            session,
            checkpoint_path=args.checkpoint,
            checkpoint_interval=args.checkpoint_interval,
            log_interval=args.log_interval,
            target_updates=args.target_updates,
            target_environment_steps=args.target_environment_steps,
            logger=logger,
            output_lock=output_lock,
        )


def main(argv=None) -> int:
    args = parse_args(argv)
    try:
        _validate_cli(args)
        if args.platform is not None:
            jax.config.update("jax_platform_name", args.platform)
        load_training_stack()
        with CheckpointRunLocks(
            _cli_lock_paths(args),
            output_path=args.checkpoint,
            lifetime_paths=(
                () if args.log_path is None else (args.log_path,)
            ),
        ) as locks:
            _run_locked(args, locks=locks)
    except KeyboardInterrupt:
        return 130
    except (
        FileExistsError,
        FileNotFoundError,
        TrainingLockError,
        TypeError,
        ValueError,
    ) as error:
        print(f"{PROGRAM_NAME}: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
