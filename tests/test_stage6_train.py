"""Stage 6 training-driver orchestration and exact-resume coverage."""
from __future__ import annotations

import dataclasses
import hashlib
import io
import json
import os
from pathlib import Path

import jax
import numpy as np
import pytest

from scripts import stage6_smoke as S6
from scripts import stage6_train as T
from training import checkpoint as K


def _assert_trees_equal(actual, expected):
    assert jax.tree.structure(actual) == jax.tree.structure(expected)
    for actual_leaf, expected_leaf in zip(
        jax.tree.leaves(actual), jax.tree.leaves(expected)
    ):
        if jax.dtypes.issubdtype(actual_leaf.dtype, jax.dtypes.prng_key):
            assert jax.dtypes.issubdtype(
                expected_leaf.dtype, jax.dtypes.prng_key
            )
            actual_leaf = jax.random.key_data(actual_leaf)
            expected_leaf = jax.random.key_data(expected_leaf)
        np.testing.assert_array_equal(actual_leaf, expected_leaf)


def _assert_resumed_learner_equal(actual, expected):
    """Keep CPU exactness while bounding accelerator reduction-order drift."""
    if jax.default_backend() == "cpu":
        _assert_trees_equal(actual, expected)
        return
    assert jax.tree.structure(actual) == jax.tree.structure(expected)
    for actual_leaf, expected_leaf in zip(
        jax.tree.leaves(actual), jax.tree.leaves(expected)
    ):
        if jax.dtypes.issubdtype(actual_leaf.dtype, jax.dtypes.prng_key):
            actual_leaf = jax.random.key_data(actual_leaf)
            expected_leaf = jax.random.key_data(expected_leaf)
        actual_array = np.asarray(actual_leaf)
        expected_array = np.asarray(expected_leaf)
        if np.issubdtype(actual_array.dtype, np.floating):
            np.testing.assert_allclose(
                actual_array, expected_array, rtol=1.0e-5, atol=1.0e-10
            )
        else:
            np.testing.assert_array_equal(actual_array, expected_array)


def _session(context):
    return K.CheckpointBundle(
        learner_state=context.learner_state,
        collector_state=context.chunk.final_state,
        pool=context.pool,
        env=context.env,
        config=context.config,
        run_provenance=K.RunProvenance(initial_seed=S6.SEED),
        curriculum_state={
            "version": 1,
            "stage": 6,
            "phase": 0,
            "enabled": False,
        },
        opponent_archive_metadata=[],
    )


@pytest.fixture(scope="module")
def context():
    T.load_training_stack()
    return S6.make_smoke_context()


def test_host_metrics_can_be_deferred_to_the_next_log_boundary(
    context, monkeypatch
):
    session = _session(context)
    current_update = T._update_step(session)
    current_environment_steps = T._environment_steps(session)
    environment_steps_per_update = (
        T._batch_size(session) * session.config.rollout_length
    )
    next_update = current_update + 1

    assert not T._should_materialize_next_update(
        session,
        log_interval=next_update + 1,
        target_updates=next_update + 10,
        target_environment_steps=None,
    )
    assert T._should_materialize_next_update(
        session,
        log_interval=next_update + 1,
        target_updates=next_update,
        target_environment_steps=None,
    )
    assert T._should_materialize_next_update(
        session,
        log_interval=next_update + 1,
        target_updates=None,
        target_environment_steps=(
            current_environment_steps + environment_steps_per_update
        ),
    )
    assert T._should_materialize_next_update(
        session,
        log_interval=next_update,
        target_updates=next_update + 10,
        target_environment_steps=None,
    )

    def unexpected_rollout_materialization(_):
        raise AssertionError("host metrics were materialized")

    diagnostic_calls = 0
    real_diagnostics_record = T._diagnostics_record

    def checked_diagnostics(diagnostics):
        nonlocal diagnostic_calls
        diagnostic_calls += 1
        return real_diagnostics_record(diagnostics)

    monkeypatch.setattr(
        T, "_rollout_record", unexpected_rollout_materialization
    )
    monkeypatch.setattr(T, "_diagnostics_record", checked_diagnostics)
    result = T.run_update(
        session,
        T.build_executables(session),
        materialize_metrics=False,
    )
    assert "rollout" not in result.metrics
    assert "diagnostics" not in result.metrics
    assert diagnostic_calls == 1

    nonfinite = result.diagnostics._replace(total_loss=np.float32(np.nan))
    with pytest.raises(FloatingPointError, match="total_loss.*non-finite"):
        T._diagnostics_record(nonfinite)

    with pytest.raises(TypeError, match="materialize_metrics"):
        T.run_update(session, materialize_metrics=1)


def test_cli_requires_a_bounded_target_and_has_production_defaults():
    missing = T.parse_args([])
    with pytest.raises(ValueError, match="training target"):
        T._validate_cli(missing)

    args = T.parse_args(["--updates", "3"])
    T._validate_cli(args)
    assert args.target_updates == 3
    assert T._resolved_new_shape(args) == (
        1024,
        1024,
        64,
        4,
        64,
        "bfloat16",
    )

    T.load_training_stack()
    config = T._config_for_new_run(args)
    assert config.decay_gradient_steps is None
    assert config.decay_environment_steps == 3 * 1024 * 64
    assert T.L.resolve_decay_gradient_steps(config, 1024) == 3 * 4 * 64

    budget_args = T.parse_args(
        ["--target-environment-steps", "100000000"]
    )
    budget_config = T._config_for_new_run(budget_args)
    assert budget_config.decay_environment_steps == 100_000_000
    assert T.L.resolve_decay_gradient_steps(
        budget_config, 1024
    ) == 390_625


def test_cli_rejects_log_path_aliasing_any_checkpoint(tmp_path):
    output = tmp_path / "output.checkpoint"
    args = T.parse_args(
        [
            "--updates",
            "1",
            "--checkpoint",
            str(output),
            "--log-path",
            str(output),
        ]
    )
    with pytest.raises(ValueError, match="output checkpoint"):
        T._validate_cli(args)

    source = tmp_path / "source.checkpoint"
    source.write_bytes(b"checkpoint placeholder")
    source_alias = tmp_path / "source-hardlink.checkpoint"
    source_alias.hardlink_to(source)
    args = T.parse_args(
        [
            "--updates",
            "1",
            "--resume-from",
            str(source),
            "--checkpoint",
            str(output),
            "--log-path",
            str(source_alias),
        ]
    )
    with pytest.raises(ValueError, match="resume checkpoint"):
        T._validate_cli(args)


def test_jsonl_logger_is_standards_compliant_and_durable(tmp_path):
    stream = io.StringIO()
    path = tmp_path / "training.jsonl"
    event = {"schema_version": 1, "event": "test", "value": 1.25}
    with T.JsonlLogger(path, stream=stream) as logger:
        logger.emit(event)
    assert json.loads(stream.getvalue()) == event
    assert json.loads(path.read_text(encoding="utf-8")) == event

    with T.JsonlLogger(stream=io.StringIO()) as logger:
        with pytest.raises(ValueError):
            logger.emit({"not_finite": float("nan")})


def test_log_open_rejects_post_validation_hardlink_and_symlink_aliases(tmp_path):
    checkpoint = tmp_path / "protected.checkpoint"
    original_bytes = b"checkpoint must not receive log bytes"
    checkpoint.write_bytes(original_bytes)
    log_path = tmp_path / "training.jsonl"
    log_path.write_bytes(b"initial distinct log")
    args = T.parse_args(
        [
            "--updates",
            "1",
            "--checkpoint",
            str(checkpoint),
            "--log-path",
            str(log_path),
        ]
    )
    T._validate_cli(args)

    log_path.unlink()
    log_path.hardlink_to(checkpoint)
    protected = (("checkpoint", checkpoint),)
    with pytest.raises(ValueError, match="opened log path aliases"):
        with T.JsonlLogger(
            log_path,
            stream=io.StringIO(),
            protected_paths=protected,
        ):
            pass
    assert checkpoint.read_bytes() == original_bytes

    log_path.unlink()
    log_path.symlink_to(checkpoint)
    with pytest.raises(ValueError, match="symbolic link"):
        with T.JsonlLogger(
            log_path,
            stream=io.StringIO(),
            protected_paths=protected,
        ):
            pass
    assert checkpoint.read_bytes() == original_bytes


def test_log_sidecar_excludes_logger_and_checkpoint_roles(tmp_path):
    log_path = tmp_path / "training.jsonl"
    with T.JsonlLogger(log_path, stream=io.StringIO()):
        with pytest.raises(T.TrainingLockError):
            with T.JsonlLogger(log_path, stream=io.StringIO()):
                pass
        with pytest.raises(T.TrainingLockError):
            with T.CheckpointRunLock(log_path):
                pass

    with T.CheckpointRunLock(log_path):
        with pytest.raises(T.TrainingLockError):
            with T.JsonlLogger(log_path, stream=io.StringIO()):
                pass

    with T.JsonlLogger(log_path, stream=io.StringIO()):
        pass


def test_data_inode_excludes_differently_named_hardlink_roles(tmp_path):
    checkpoint = tmp_path / "active.checkpoint"
    checkpoint.write_bytes(b"checkpoint bytes must remain unchanged")
    log_alias = tmp_path / "alias.jsonl"
    log_alias.hardlink_to(checkpoint)
    original = checkpoint.read_bytes()

    with T.CheckpointRunLock(checkpoint):
        with pytest.raises(T.TrainingLockError, match="data inode"):
            with T.JsonlLogger(log_alias, stream=io.StringIO()):
                pass
    assert checkpoint.read_bytes() == original

    with T.JsonlLogger(log_alias, stream=io.StringIO()):
        with pytest.raises(T.TrainingLockError, match="data inode"):
            with T.CheckpointRunLock(checkpoint):
                pass
    assert checkpoint.read_bytes() == original


def test_checkpoint_sha256_is_streamed_exactly(tmp_path):
    payload = (b"stage6-checkpoint" * 100_000) + b"tail"
    path = tmp_path / "source.checkpoint"
    path.write_bytes(payload)
    assert T._file_sha256(path) == hashlib.sha256(payload).hexdigest()


def test_multilock_releases_partial_acquisition_and_persists_inodes(tmp_path):
    earlier = tmp_path / "a.checkpoint"
    later = tmp_path / "z.checkpoint"

    with T.CheckpointRunLock(later):
        with pytest.raises(T.TrainingLockError):
            with T.CheckpointRunLocks(
                (later, earlier), output_path=later
            ):
                pass
        with T.CheckpointRunLock(earlier):
            pass

    with T.CheckpointRunLock(later):
        pass
    assert T.CheckpointRunLock(earlier).path.is_file()
    assert T.CheckpointRunLock(later).path.is_file()


def test_source_lock_is_released_after_initial_commit_scope(tmp_path):
    source = tmp_path / "source.checkpoint"
    output = tmp_path / "output.checkpoint"
    log_path = tmp_path / "training.jsonl"

    with T.CheckpointRunLocks(
        (source, output, log_path),
        output_path=output,
        lifetime_paths=(log_path,),
    ) as locks:
        assert len(locks._acquired) == 3
        with pytest.raises(T.TrainingLockError):
            with T.CheckpointRunLock(source):
                pass
        with T.JsonlLogger(
            log_path,
            stream=io.StringIO(),
            held_lock=locks.lock_for(log_path),
        ) as logger:
            logger.emit({"schema_version": 1, "event": "held-lock"})
        with pytest.raises(T.TrainingLockError):
            with T.CheckpointRunLock(log_path):
                pass
        locks.release_source_locks()
        assert len(locks._acquired) == 2
        with T.CheckpointRunLock(source):
            pass
        with pytest.raises(T.TrainingLockError):
            with T.CheckpointRunLock(log_path):
                pass
        with pytest.raises(T.TrainingLockError):
            with T.CheckpointRunLock(output):
                pass

    with T.CheckpointRunLock(output):
        pass


def test_output_checkpoint_symlink_is_rejected_before_mutation(tmp_path):
    target = tmp_path / "target.checkpoint"
    target.write_bytes(b"preserve me")
    output = tmp_path / "output.checkpoint"
    output.symlink_to(target)
    args = T.parse_args(
        ["--updates", "1", "--checkpoint", str(output)]
    )
    with pytest.raises(ValueError, match="symbolic link"):
        T._validate_cli(args)
    with pytest.raises(ValueError, match="symbolic link"):
        with T.CheckpointRunLocks((output,), output_path=output):
            pass
    assert target.read_bytes() == b"preserve me"


def test_three_updates_periodic_final_and_branch_resume(context, tmp_path):
    initial = _session(context)
    initial = dataclasses.replace(
        initial,
        config=dataclasses.replace(
            context.config,
            decay_gradient_steps=None,
            decay_environment_steps=64,
        ),
    )
    initial_update = int(initial.learner_state.update_step)
    checkpoint = tmp_path / "stage6-train.checkpoint"
    stream = io.StringIO()
    with T.JsonlLogger(stream=stream, fsync=False) as logger:
        run = T.run_training(
            initial,
            checkpoint_path=checkpoint,
            checkpoint_interval=2,
            log_interval=1,
            target_updates=initial_update + 3,
            target_environment_steps=None,
            logger=logger,
        )

    assert run.updates_executed == 3
    assert run.stop_reason == "target_updates"
    assert checkpoint.is_file()
    events = [json.loads(line) for line in stream.getvalue().splitlines()]
    assert [event["event"] for event in events] == [
        "run_start",
        "update",
        "update",
        "checkpoint",
        "update",
        "checkpoint",
        "run_stop",
    ]
    update_event = events[4]
    assert update_event["update_step"] == initial_update + 3
    assert update_event["optimizer_step"] == (
        int(initial.learner_state.optimizer_state.step)
        + 3 * context.config.num_epochs * context.config.num_minibatches
    )
    assert update_event["environment_steps"] == (
        T.L.environment_steps_to_int(
            initial.learner_state.environment_steps
        )
        + 3 * context.config.rollout_length
    )
    assert update_event["rollout"]["episode_completions"] >= 0
    assert len(update_event["rollout"]["reward_sum_by_seat"]) == 2
    assert all(
        np.isfinite(value)
        for value in update_event["diagnostics"].values()
    )
    required_diagnostics = {
        "approximate_kl",
        "max_approximate_kl",
        "eligible_build_probability",
        "actor_gradient_norm",
        "critic_gradient_norm",
        "max_actor_gradient_norm",
        "max_critic_gradient_norm",
    }
    assert required_diagnostics <= update_event["diagnostics"].keys()
    assert events[3]["reason"] == "periodic"
    assert events[5]["reason"] == "final"

    loaded = T.load_session(checkpoint)
    assert loaded.run_provenance == initial.run_provenance
    assert loaded.config.decay_gradient_steps is None
    assert loaded.config.decay_environment_steps == 64
    assert T.L.resolve_decay_gradient_steps(loaded.config, 1) == 64
    _assert_trees_equal(loaded.learner_state, run.session.learner_state)
    _assert_trees_equal(loaded.collector_state, run.session.collector_state)

    # The checkpoint sits before the next collection.  Running that next
    # update from the in-memory and fresh-load branches must be bit-identical.
    continuous = T.run_update(
        run.session, T.build_executables(run.session)
    )
    branch_checkpoint = tmp_path / "stage6-branch.checkpoint"
    branch_stream = io.StringIO()
    with T.JsonlLogger(stream=branch_stream, fsync=False) as logger:
        resumed_run = T.run_training(
            loaded,
            checkpoint_path=branch_checkpoint,
            checkpoint_interval=2,
            log_interval=1,
            target_updates=initial_update + 4,
            target_environment_steps=None,
            logger=logger,
        )
    assert resumed_run.updates_executed == 1
    assert resumed_run.last_update is not None
    branch_events = [
        json.loads(line) for line in branch_stream.getvalue().splitlines()
    ]
    assert [event["event"] for event in branch_events] == [
        "run_start",
        "update",
        "checkpoint",
        "run_stop",
    ]
    assert branch_events[2]["reason"] == "periodic"
    resumed = resumed_run.last_update
    _assert_trees_equal(continuous.chunk, resumed.chunk)
    _assert_trees_equal(continuous.diagnostics, resumed.diagnostics)
    _assert_resumed_learner_equal(
        continuous.session.learner_state,
        resumed.session.learner_state,
    )
    _assert_trees_equal(
        continuous.session.collector_state,
        resumed.session.collector_state,
    )


def test_logger_failure_after_update_saves_exact_boundary(
    context, tmp_path, monkeypatch
):
    initial = _session(context)
    checkpoint = tmp_path / "logger-failure.checkpoint"
    saved_sessions = []
    real_checkpoint_session = T.checkpoint_session

    def recording_checkpoint(path, session):
        saved_sessions.append(session)
        real_checkpoint_session(path, session)

    class FailingLogger:
        def emit(self, event):
            if event["event"] == "update":
                raise RuntimeError("injected logger failure")

    monkeypatch.setattr(T, "checkpoint_session", recording_checkpoint)
    with pytest.raises(RuntimeError, match="injected logger failure"):
        T.run_training(
            initial,
            checkpoint_path=checkpoint,
            checkpoint_interval=10,
            log_interval=1,
            target_updates=T._update_step(initial) + 1,
            target_environment_steps=None,
            logger=FailingLogger(),
        )

    assert len(saved_sessions) == 1
    loaded = T.load_session(checkpoint)
    assert loaded.run_provenance == initial.run_provenance
    _assert_trees_equal(loaded.learner_state, saved_sessions[0].learner_state)
    _assert_trees_equal(loaded.collector_state, saved_sessions[0].collector_state)


def test_keyboard_interrupt_during_final_save_retries_exact_boundary(
    context, tmp_path, monkeypatch
):
    initial = _session(context)
    checkpoint = tmp_path / "interrupt-final.checkpoint"
    saved_sessions = []
    real_checkpoint_session = T.checkpoint_session

    def interrupt_then_save(path, session):
        saved_sessions.append(session)
        if len(saved_sessions) == 1:
            raise KeyboardInterrupt
        real_checkpoint_session(path, session)

    monkeypatch.setattr(T, "checkpoint_session", interrupt_then_save)
    stream = io.StringIO()
    target_update = T._update_step(initial) + 1
    with T.JsonlLogger(stream=stream, fsync=False) as logger:
        with pytest.raises(KeyboardInterrupt):
            T.run_training(
                initial,
                checkpoint_path=checkpoint,
                checkpoint_interval=target_update + 1,
                log_interval=1,
                target_updates=target_update,
                target_environment_steps=None,
                logger=logger,
            )

    assert len(saved_sessions) == 2
    loaded = T.load_session(checkpoint)
    assert loaded.run_provenance == initial.run_provenance
    _assert_trees_equal(loaded.learner_state, saved_sessions[0].learner_state)
    _assert_trees_equal(loaded.collector_state, saved_sessions[0].collector_state)
    _assert_trees_equal(saved_sessions[0].learner_state, saved_sessions[1].learner_state)
    _assert_trees_equal(saved_sessions[0].collector_state, saved_sessions[1].collector_state)
    events = [json.loads(line) for line in stream.getvalue().splitlines()]
    assert events[-2]["event"] == "checkpoint"
    assert events[-2]["reason"] == "interrupted"
    assert events[-1]["event"] == "run_stop"
    assert events[-1]["reason"] == "interrupted"


def test_resume_rejects_explicit_behavior_mismatch(context):
    args = T.parse_args(
        ["--target-updates", "2", "--rollout-length", "2"]
    )
    with pytest.raises(ValueError, match="rollout_length"):
        T._validate_resume_options(args, _session(context))


@pytest.mark.parametrize("bad_target", [float("nan"), float("inf"), 1.5, True, -1])
@pytest.mark.parametrize("field", ["target_updates", "target_environment_steps"])
def test_public_training_targets_are_strict_nonnegative_ints(
    context, field, bad_target
):
    targets = {"target_updates": 0, "target_environment_steps": None}
    targets[field] = bad_target
    with pytest.raises(ValueError, match="nonnegative integer"):
        T._validate_training_targets(_session(context), **targets)


def test_run_locked_rejects_log_hardlink_to_pre_replace_output(
    context, tmp_path, monkeypatch
):
    session = _session(context)
    output = tmp_path / "existing-output.checkpoint"
    T.checkpoint_session(output, session)
    original_bytes = output.read_bytes()
    log_path = tmp_path / "training.jsonl"
    log_path.write_bytes(b"initial distinct log")
    args = T.parse_args(
        [
            "--target-updates",
            str(T._update_step(session) + 1),
            "--checkpoint",
            str(output),
            "--overwrite-checkpoint",
            "--log-path",
            str(log_path),
        ]
    )
    T._validate_cli(args)

    monkeypatch.setattr(
        T, "_prepare_session", lambda _: (session, "new")
    )
    with T.CheckpointRunLocks(
        T._cli_lock_paths(args),
        output_path=output,
        lifetime_paths=(log_path,),
    ) as locks:
        # Swap after the original inodes and canonical sidecars are locked.
        log_path.unlink()
        log_path.hardlink_to(output)
        with pytest.raises(ValueError, match="before replace"):
            T._run_locked(args, locks=locks)

    assert log_path.read_bytes() == original_bytes
    loaded = T.load_session(output)
    assert loaded.run_provenance == session.run_provenance
    _assert_trees_equal(loaded.learner_state, session.learner_state)
    _assert_trees_equal(loaded.collector_state, session.collector_state)


def test_replacement_guard_adopts_committed_inode_when_replace_raises(
    context, tmp_path, monkeypatch
):
    session = _session(context)
    output = tmp_path / "post-commit-interrupt.checkpoint"
    T.checkpoint_session(output, session)
    real_replace = K.os.replace

    def commit_then_interrupt(source, destination):
        real_replace(source, destination)
        if Path(destination) == output:
            raise KeyboardInterrupt

    with T.CheckpointRunLock(output) as output_lock:
        previous_identity = output_lock._data_identity
        monkeypatch.setattr(K.os, "replace", commit_then_interrupt)
        with pytest.raises(KeyboardInterrupt):
            T.checkpoint_session(
                output,
                session,
                replacement_guard=output_lock.replacement_guard,
            )

        committed = output.stat()
        assert output_lock._data_identity == (
            committed.st_dev, committed.st_ino
        )
        assert output_lock._data_identity != previous_identity
        alias = tmp_path / "committed-hardlink.checkpoint"
        alias.hardlink_to(output)
        with pytest.raises(T.TrainingLockError, match="data inode"):
            with T.CheckpointRunLock(alias):
                pass

    loaded = T.load_session(output)
    assert loaded.run_provenance == session.run_provenance
    _assert_trees_equal(loaded.learner_state, session.learner_state)
    _assert_trees_equal(loaded.collector_state, session.collector_state)


def test_run_locked_behind_target_preserves_overwrite_output(
    context, tmp_path, monkeypatch
):
    session = dataclasses.replace(
        _session(context),
        learner_state=context.learner_state._replace(
            update_step=np.asarray(3, dtype=np.int32)
        ),
    )
    output = tmp_path / "existing-output.checkpoint"
    original_bytes = b"must remain byte-identical"
    output.write_bytes(original_bytes)
    args = T.parse_args(
        [
            "--target-updates",
            "2",
            "--checkpoint",
            str(output),
            "--overwrite-checkpoint",
        ]
    )
    monkeypatch.setattr(T, "_prepare_session", lambda _: (session, "resume"))
    with pytest.raises(ValueError, match="behind"):
        T._run_locked(args)
    assert output.read_bytes() == original_bytes


def test_target_behind_checkpoint_is_rejected_without_an_update(context):
    session = dataclasses.replace(
        _session(context),
        learner_state=context.learner_state._replace(
            update_step=np.asarray(3, dtype=np.int32)
        ),
    )
    with T.JsonlLogger(stream=io.StringIO(), fsync=False) as logger:
        with pytest.raises(ValueError, match="behind"):
            T.run_training(
                session,
                checkpoint_path=Path("unused.checkpoint"),
                checkpoint_interval=1,
                log_interval=1,
                target_updates=2,
                target_environment_steps=None,
                logger=logger,
            )
