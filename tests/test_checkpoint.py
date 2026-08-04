"""Portable and fail-closed Stage 6 checkpoint coverage."""
from __future__ import annotations

import copy
import hashlib
import json
import os
import struct
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import NamedTuple

import jax
import numpy as np
import pytest

from scripts import stage6_smoke as S6
from training import checkpoint as K
from training import collector as R
from training import learner as L


ROOT = Path(__file__).parents[1]


_SEMANTIC_LEARNER_CASES = (
    ("learner.actor_params", float("nan"), "finite values"),
    ("learner.critic_params", float("inf"), "finite values"),
    ("optimizer.actor_m", float("-inf"), "finite values"),
    ("optimizer.actor_v", float("nan"), "finite values"),
    ("optimizer.critic_m", float("inf"), "finite values"),
    ("optimizer.critic_v", float("-inf"), "finite values"),
    ("optimizer.actor_v", -1.0, "non-negative"),
    ("optimizer.critic_v", -1.0, "non-negative"),
    ("optimizer.step", -1, "non-negative"),
    ("learner.update_step", -1, "non-negative"),
)


class CheckpointCase(NamedTuple):
    context: S6.SmokeContext
    learner_state: L.LearnerState
    path: Path
    run_provenance: K.RunProvenance
    curriculum_state: dict
    opponent_archive_metadata: list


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


def _json_bytes(value) -> bytes:
    return json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


def _read_archive(path: Path) -> dict[str, bytes]:
    with zipfile.ZipFile(path) as archive:
        return {name: archive.read(name) for name in archive.namelist()}


def _write_archive(path: Path, members: dict[str, bytes]) -> None:
    with zipfile.ZipFile(
        path, mode="w", compression=zipfile.ZIP_STORED
    ) as archive:
        for name, payload in members.items():
            archive.writestr(name, payload)


def _replace_manifest(
    members: dict[str, bytes], manifest: dict
) -> dict[str, bytes]:
    updated = dict(members)
    manifest_payload = _json_bytes(manifest)
    updated["manifest.json"] = manifest_payload
    updated["manifest.sha256"] = hashlib.sha256(
        manifest_payload
    ).hexdigest().encode("ascii")
    return updated


def _replace_numeric_leaf_value(
    members: dict[str, bytes], leaf_prefix: str, replacement
) -> dict[str, bytes]:
    manifest = json.loads(members["manifest.json"])
    entry = next(
        leaf
        for leaf in manifest["leaves"]
        if leaf["name"] == leaf_prefix
        or leaf["name"].startswith(f"{leaf_prefix}.")
    )
    updated = dict(members)
    storage = np.frombuffer(
        updated[entry["member"]],
        dtype=np.dtype(entry["storage_dtype"]),
    ).copy()
    storage.reshape(-1)[0] = replacement
    payload = storage.tobytes(order="C")
    updated[entry["member"]] = payload
    entry["sha256"] = hashlib.sha256(payload).hexdigest()
    return _replace_manifest(updated, manifest)


def _replace_first_tree_leaf(tree, replacement):
    leaves, treedef = jax.tree.flatten(tree)
    array = np.asarray(jax.device_get(leaves[0])).copy()
    array.reshape(-1)[0] = replacement
    leaves[0] = array
    return jax.tree.unflatten(treedef, leaves)


def _invalid_learner_state(
    learner_state: L.LearnerState,
    leaf_prefix: str,
    replacement,
) -> L.LearnerState:
    if leaf_prefix == "learner.update_step":
        counter = np.asarray(replacement, dtype=np.int32)
        return learner_state._replace(update_step=counter)
    if leaf_prefix.startswith("learner."):
        field = leaf_prefix.split(".", 1)[1]
        tree = _replace_first_tree_leaf(
            getattr(learner_state, field), replacement
        )
        return learner_state._replace(**{field: tree})
    field = leaf_prefix.split(".", 1)[1]
    optimizer = learner_state.optimizer_state
    if field == "step":
        replacement_value = np.asarray(replacement, dtype=np.int32)
    else:
        replacement_value = _replace_first_tree_leaf(
            getattr(optimizer, field), replacement
        )
    return learner_state._replace(
        optimizer_state=optimizer._replace(
            **{field: replacement_value}
        )
    )


def _manifest_only(path: Path, manifest: dict) -> None:
    payload = _json_bytes(manifest)
    _write_archive(
        path,
        {
            "manifest.json": payload,
            "manifest.sha256": hashlib.sha256(payload).hexdigest().encode(
                "ascii"
            ),
        },
    )


def _tree_digest(tree) -> str:
    digest = hashlib.sha256()
    leaves = jax.tree.leaves(tree)
    digest.update(struct.pack("<Q", len(leaves)))
    for leaf in leaves:
        if jax.dtypes.issubdtype(leaf.dtype, jax.dtypes.prng_key):
            digest.update(str(leaf.dtype).encode("ascii"))
            digest.update(str(jax.random.key_impl(leaf)).encode("ascii"))
            leaf = jax.random.key_data(leaf)
        array = np.asarray(jax.device_get(leaf))
        dtype = array.dtype
        if dtype.byteorder != "|":
            dtype = dtype.newbyteorder("<")
        array = np.ascontiguousarray(
            array.astype(dtype, copy=False)
        ).reshape(array.shape)
        digest.update(dtype.str.encode("ascii"))
        digest.update(struct.pack("<Q", array.ndim))
        for dimension in array.shape:
            digest.update(struct.pack("<Q", int(dimension)))
        digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def _next_collect_and_update_fingerprint(
    bundle: K.CheckpointBundle,
) -> dict[str, str]:
    collect = R.make_rollout_chunk(
        bundle.env,
        bundle.config.rollout_length,
        policy_apply=L.make_policy_apply(bundle.config),
        critic_apply=L.make_critic_apply(bundle.config),
        truncation_bootstrap_capacity=(
            bundle.config.truncation_bootstrap_capacity
        ),
    )
    chunk = collect(
        bundle.learner_state.actor_params,
        bundle.learner_state.critic_params,
        bundle.collector_state,
        bundle.pool,
    )
    update = L.make_ppo_update(bundle.config)
    next_learner, diagnostics = update(bundle.learner_state, chunk)
    jax.block_until_ready((chunk, next_learner, diagnostics))
    return {
        "chunk": _tree_digest(chunk),
        "collector_state": _tree_digest(chunk.final_state),
        "learner_state": _tree_digest(next_learner),
        "diagnostics": _tree_digest(diagnostics),
    }


def _save_case(path: Path, case: CheckpointCase, **kwargs) -> None:
    K.save_checkpoint(
        path,
        case.learner_state,
        case.context.chunk.final_state,
        case.context.pool,
        case.context.env,
        case.context.config,
        case.run_provenance,
        case.curriculum_state,
        case.opponent_archive_metadata,
        **kwargs,
    )


@pytest.fixture(scope="module")
def checkpoint_case(tmp_path_factory) -> CheckpointCase:
    context = S6.make_smoke_context()
    typed_initial = context.learner_state._replace(
        rng_key=jax.random.key(S6.SEED + 1)
    )
    update = L.make_ppo_update(context.config)
    learner_state, _ = update(typed_initial, context.chunk)
    jax.block_until_ready(learner_state)

    run_provenance = K.RunProvenance(initial_seed=S6.SEED)
    curriculum_state = {
        "version": 1,
        "stage": 6,
        "phase": 0,
        "enabled": False,
    }
    opponent_archive_metadata = [
        {
            "checkpoint_id": "initial-v1",
            "actor_sha256": "0" * 64,
            "protected": True,
        }
    ]
    directory = tmp_path_factory.mktemp("stage6-checkpoint")
    path = directory / "learner.checkpoint"
    K.save_checkpoint(
        path,
        learner_state,
        context.chunk.final_state,
        context.pool,
        context.env,
        context.config,
        run_provenance,
        curriculum_state,
        opponent_archive_metadata,
    )
    return CheckpointCase(
        context,
        learner_state,
        path,
        run_provenance,
        curriculum_state,
        opponent_archive_metadata,
    )


@pytest.fixture(scope="module")
def checkpoint_members(checkpoint_case) -> dict[str, bytes]:
    return _read_archive(checkpoint_case.path)


def test_complete_real_state_round_trip_including_typed_rng(checkpoint_case):
    loaded = K.load_checkpoint(checkpoint_case.path)
    _assert_trees_equal(loaded.learner_state, checkpoint_case.learner_state)
    _assert_trees_equal(
        loaded.collector_state,
        checkpoint_case.context.chunk.final_state,
    )
    _assert_trees_equal(loaded.pool, checkpoint_case.context.pool)
    assert jax.dtypes.issubdtype(
        loaded.learner_state.rng_key.dtype, jax.dtypes.prng_key
    )
    assert loaded.config == checkpoint_case.context.config
    assert loaded.config.rollout_length == 1
    assert (
        loaded.config.truncation_bootstrap_capacity
        == R.TRUNCATION_BOOTSTRAP_CAPACITY
    )
    assert loaded.run_provenance == checkpoint_case.run_provenance
    assert loaded.curriculum_state == checkpoint_case.curriculum_state
    assert (
        loaded.opponent_archive_metadata
        == checkpoint_case.opponent_archive_metadata
    )
    assert R._environment_signature(loaded.env) == R._environment_signature(
        checkpoint_case.context.env
    )
    assert loaded.learner_state.environment_steps.shape == (2,)
    assert loaded.learner_state.environment_steps.dtype == np.dtype(np.uint32)

    with zipfile.ZipFile(checkpoint_case.path) as archive:
        manifest_payload = archive.read("manifest.json")
        manifest = json.loads(manifest_payload)
        assert archive.read("manifest.sha256").decode("ascii") == hashlib.sha256(
            manifest_payload
        ).hexdigest()
        assert manifest["format"] == K.FORMAT_NAME
        assert manifest["format_version"] == K.FORMAT_VERSION
        assert manifest["versions"] == K._versions()
        assert manifest["run_provenance"] == {
            "version": K.RUN_PROVENANCE_VERSION,
            "initial_seed": S6.SEED,
        }
        assert manifest["config"]["rollout_length"] == 1
        assert (
            manifest["config"]["truncation_bootstrap_capacity"]
            == R.TRUNCATION_BOOTSTRAP_CAPACITY
        )
        environment_steps = next(
            leaf
            for leaf in manifest["leaves"]
            if leaf["name"] == "learner.environment_steps"
        )
        assert environment_steps["shape"] == [2]
        assert environment_steps["dtype"] == "<u4"
        assert all(
            info.compress_type == zipfile.ZIP_STORED
            for info in archive.infolist()
        )
        assert not any(
            name.endswith((".pkl", ".pickle"))
            for name in archive.namelist()
        )


def test_manifest_checksum_rejects_tampering(
    tmp_path, checkpoint_members
):
    members = dict(checkpoint_members)
    payload = bytearray(members["manifest.json"])
    payload[-2] ^= 1
    members["manifest.json"] = bytes(payload)
    path = tmp_path / "bad-manifest-checksum.checkpoint"
    _write_archive(path, members)

    with pytest.raises(K.CheckpointFormatError, match="manifest checksum"):
        K.load_checkpoint(path)


def test_manifest_requires_an_exact_root_schema(
    tmp_path, checkpoint_members
):
    manifest = json.loads(checkpoint_members["manifest.json"])
    manifest["unexpected"] = None
    path = tmp_path / "extra-root-field.checkpoint"
    _manifest_only(path, manifest)

    with pytest.raises(K.CheckpointFormatError, match="fields mismatch"):
        K.load_checkpoint(path)


def test_run_provenance_schema_is_exact(tmp_path, checkpoint_members):
    cases = (
        ({}, "fields mismatch"),
        ({"version": 1, "initial_seed": 0, "extra": None}, "fields mismatch"),
        ({"version": 2, "initial_seed": 0}, "version mismatch"),
        ({"version": 1, "initial_seed": -1}, "uint32"),
        ({"version": 1, "initial_seed": 1 << 32}, "uint32"),
        ({"version": 1, "initial_seed": True}, "must be an integer"),
    )
    for index, (replacement, message) in enumerate(cases):
        manifest = json.loads(checkpoint_members["manifest.json"])
        manifest["run_provenance"] = replacement
        path = tmp_path / f"bad-run-provenance-{index}.checkpoint"
        _write_archive(path, _replace_manifest(checkpoint_members, manifest))

        with pytest.raises(K.CheckpointFormatError, match=message):
            K.load_checkpoint(path)


def test_rechecksummed_curriculum_schema_fails_closed(
    tmp_path, checkpoint_members
):
    manifest = json.loads(checkpoint_members["manifest.json"])
    manifest["curriculum_state"] = {"enabled": False}
    path = tmp_path / "bad-curriculum.checkpoint"
    _write_archive(path, _replace_manifest(checkpoint_members, manifest))

    with pytest.raises(
        K.CheckpointFormatError, match="disabled.*fields mismatch"
    ):
        K.load_checkpoint(path)


@pytest.mark.parametrize(
    ("field", "replacement", "message"),
    (
        ("name", "learner.actor_params.not-a-parameter", "must be named"),
        ("shape", [1], "schema mismatch|shape mismatch"),
        ("dtype", "<f8", "schema mismatch|dtype mismatch"),
        ("unexpected", None, "fields mismatch"),
    ),
)
def test_numeric_leaf_schema_is_exact(
    tmp_path,
    checkpoint_members,
    field,
    replacement,
    message,
):
    manifest = json.loads(checkpoint_members["manifest.json"])
    first = manifest["leaves"][0]
    if field == "unexpected":
        first[field] = replacement
    else:
        first[field] = replacement
    members = _replace_manifest(checkpoint_members, manifest)
    path = tmp_path / f"bad-leaf-{field}.checkpoint"
    _write_archive(path, members)

    with pytest.raises(K.CheckpointFormatError, match=message):
        K.load_checkpoint(path)


def test_numeric_leaf_checksum_rejects_corruption(
    tmp_path, checkpoint_members
):
    manifest = json.loads(checkpoint_members["manifest.json"])
    member = manifest["leaves"][0]["member"]
    members = dict(checkpoint_members)
    payload = bytearray(members[member])
    payload[0] ^= 0xFF
    members[member] = bytes(payload)
    path = tmp_path / "bad-leaf-checksum.checkpoint"
    _write_archive(path, members)

    with pytest.raises(K.CheckpointFormatError, match="checksum mismatch"):
        K.load_checkpoint(path)


@pytest.mark.parametrize(
    ("leaf_prefix", "replacement", "message"),
    _SEMANTIC_LEARNER_CASES,
)
def test_rechecksummed_invalid_learner_values_fail_closed(
    tmp_path,
    checkpoint_members,
    leaf_prefix,
    replacement,
    message,
):
    members = _replace_numeric_leaf_value(
        checkpoint_members, leaf_prefix, replacement
    )
    path = tmp_path / "invalid-learner-value.checkpoint"
    _write_archive(path, members)

    with pytest.raises(K.CheckpointFormatError, match=message):
        K.load_checkpoint(path)


def test_huge_manifest_leaf_dimension_fails_closed(
    tmp_path, checkpoint_members
):
    manifest = json.loads(checkpoint_members["manifest.json"])
    manifest["leaves"][0]["shape"] = [2**100]
    path = tmp_path / "huge-leaf-dimension.checkpoint"
    _write_archive(path, _replace_manifest(checkpoint_members, manifest))

    with pytest.raises(K.CheckpointFormatError, match="shape is invalid"):
        K.load_checkpoint(path)


@pytest.mark.parametrize(
    "version_name",
    tuple(
        name
        for name in K._versions()
        if name not in K._PROVENANCE_VERSIONS
    ),
)
def test_every_compatibility_version_fails_closed(
    tmp_path,
    checkpoint_members,
    version_name,
):
    manifest = json.loads(checkpoint_members["manifest.json"])
    manifest["versions"][version_name] += 1
    path = tmp_path / f"bad-{version_name}.checkpoint"
    _manifest_only(path, manifest)

    with pytest.raises(K.CheckpointFormatError, match=f"{version_name} mismatch"):
        K.load_checkpoint(path)


def test_future_positive_initialization_versions_load(
    tmp_path, checkpoint_members
):
    manifest = json.loads(checkpoint_members["manifest.json"])
    assert K._PROVENANCE_VERSIONS == {
        "actor_initialization_version",
        "critic_initialization_version",
    }
    for version_name in K._PROVENANCE_VERSIONS:
        manifest["versions"][version_name] += 100
    path = tmp_path / "future-initialization-versions.checkpoint"
    _write_archive(path, _replace_manifest(checkpoint_members, manifest))

    K.load_checkpoint(path)


@pytest.mark.parametrize("version_name", tuple(K._PROVENANCE_VERSIONS))
@pytest.mark.parametrize(
    ("replacement", "message"),
    [
        (0, "must be positive"),
        (-1, "must be positive"),
        ("future", "must be an integer"),
    ],
)
def test_initialization_versions_reject_nonpositive_and_noninteger_values(
    tmp_path,
    checkpoint_members,
    version_name,
    replacement,
    message,
):
    manifest = json.loads(checkpoint_members["manifest.json"])
    manifest["versions"][version_name] = replacement
    path = tmp_path / f"bad-{version_name}-{replacement}.checkpoint"
    _manifest_only(path, manifest)

    with pytest.raises(K.CheckpointFormatError, match=message):
        K.load_checkpoint(path)


def test_outer_format_version_fails_closed(tmp_path, checkpoint_members):
    manifest = json.loads(checkpoint_members["manifest.json"])
    manifest["format_version"] += 1
    path = tmp_path / "bad-format-version.checkpoint"
    _manifest_only(path, manifest)

    with pytest.raises(K.CheckpointFormatError, match="unsupported.*version"):
        K.load_checkpoint(path)


def test_corrupt_but_rechecksummed_pool_fails_collector_resume(
    tmp_path, checkpoint_members
):
    manifest = json.loads(checkpoint_members["manifest.json"])
    entry = next(
        leaf for leaf in manifest["leaves"] if leaf["name"] == "pool.armies"
    )
    members = dict(checkpoint_members)
    armies = np.frombuffer(
        members[entry["member"]], dtype=np.dtype(entry["storage_dtype"])
    ).copy()
    armies[0] += 1
    payload = armies.tobytes()
    members[entry["member"]] = payload
    entry["sha256"] = hashlib.sha256(payload).hexdigest()
    members = _replace_manifest(members, manifest)
    path = tmp_path / "changed-pool.checkpoint"
    _write_archive(path, members)

    with pytest.raises(
        K.CheckpointFormatError,
        match="collector resume validation failed:.*reset-pool contents mismatch",
    ):
        K.load_checkpoint(path)


def test_changed_rules_metadata_fails_collector_resume(
    tmp_path, checkpoint_members
):
    manifest = json.loads(checkpoint_members["manifest.json"])
    manifest["environment"]["truncation"] += 1
    members = _replace_manifest(checkpoint_members, manifest)
    path = tmp_path / "changed-rules.checkpoint"
    _write_archive(path, members)

    with pytest.raises(
        K.CheckpointFormatError,
        match="collector resume validation failed:.*environment/rules mismatch",
    ):
        K.load_checkpoint(path)


@pytest.mark.parametrize(
    ("leaf_prefix", "replacement", "message"),
    _SEMANTIC_LEARNER_CASES,
)
def test_save_rejects_invalid_learner_values(
    tmp_path,
    checkpoint_case,
    leaf_prefix,
    replacement,
    message,
):
    learner_state = _invalid_learner_state(
        checkpoint_case.learner_state,
        leaf_prefix,
        replacement,
    )
    with pytest.raises(TypeError, match=message):
        K.save_checkpoint(
            tmp_path / "invalid-learner-value.checkpoint",
            learner_state,
            checkpoint_case.context.chunk.final_state,
            checkpoint_case.context.pool,
            checkpoint_case.context.env,
            checkpoint_case.context.config,
            checkpoint_case.run_provenance,
            checkpoint_case.curriculum_state,
            checkpoint_case.opponent_archive_metadata,
        )


@pytest.mark.parametrize(
    "bad_metadata",
    (
        {"tuple-is-not-json": (1, 2)},
        {"nan-is-not-json": float("nan")},
    ),
)
def test_save_rejects_non_json_curriculum_metadata(
    tmp_path, checkpoint_case, bad_metadata
):
    with pytest.raises(TypeError, match="JSON-compatible|non-finite"):
        K.save_checkpoint(
            tmp_path / "invalid-metadata.checkpoint",
            checkpoint_case.learner_state,
            checkpoint_case.context.chunk.final_state,
            checkpoint_case.context.pool,
            checkpoint_case.context.env,
            checkpoint_case.context.config,
            checkpoint_case.run_provenance,
            bad_metadata,
            [],
        )


def test_failed_atomic_overwrite_preserves_previous_checkpoint(
    tmp_path, checkpoint_case, monkeypatch
):
    path = tmp_path / "atomic.checkpoint"
    K.save_checkpoint(
        path,
        checkpoint_case.learner_state,
        checkpoint_case.context.chunk.final_state,
        checkpoint_case.context.pool,
        checkpoint_case.context.env,
        checkpoint_case.context.config,
        checkpoint_case.run_provenance,
        checkpoint_case.curriculum_state,
        checkpoint_case.opponent_archive_metadata,
    )
    previous = path.read_bytes()
    real_replace = K.os.replace

    def fail_final_replace(source, destination):
        if Path(destination) == path:
            raise OSError("injected final checkpoint replace failure")
        return real_replace(source, destination)

    monkeypatch.setattr(K.os, "replace", fail_final_replace)
    with pytest.raises(OSError, match="injected final checkpoint replace failure"):
        K.save_checkpoint(
            path,
            checkpoint_case.learner_state,
            checkpoint_case.context.chunk.final_state,
            checkpoint_case.context.pool,
            checkpoint_case.context.env,
            checkpoint_case.context.config,
            checkpoint_case.run_provenance,
            checkpoint_case.curriculum_state,
            checkpoint_case.opponent_archive_metadata,
        )

    assert path.read_bytes() == previous
    assert not list(tmp_path.glob(".atomic.checkpoint.*"))


def test_replacement_guard_wraps_replace_after_temp_fsync(
    tmp_path, checkpoint_case, monkeypatch
):
    path = tmp_path / "guard-order.checkpoint"
    events = []
    guarded_temporary: Path | None = None
    real_fsync = K._fsync
    real_replace = K.os.replace

    def tracked_fsync(target):
        target = Path(target)
        event = "parent-fsync" if target == tmp_path else "temporary-fsync"
        events.append(event)
        return real_fsync(target)

    class Guard:
        def __init__(self, temporary):
            self.temporary = temporary

        def __enter__(self):
            events.append("guard-enter")
            assert self.temporary.exists()
            return self

        def __exit__(self, exc_type, _exc, _traceback):
            events.append("guard-exit")
            assert exc_type is None
            assert not self.temporary.exists()
            assert path.exists()

    def replacement_guard(temporary):
        nonlocal guarded_temporary
        guarded_temporary = Path(temporary)
        events.append("guard-created")
        return Guard(guarded_temporary)

    def tracked_replace(source, destination):
        if Path(destination) != path:
            return real_replace(source, destination)
        events.append("replace")
        assert guarded_temporary is not None
        assert Path(source) == guarded_temporary
        assert Path(destination) == path
        return real_replace(source, destination)

    monkeypatch.setattr(K, "_fsync", tracked_fsync)
    monkeypatch.setattr(K.os, "replace", tracked_replace)
    _save_case(
        path,
        checkpoint_case,
        replacement_guard=replacement_guard,
    )

    assert events == [
        "temporary-fsync",
        "guard-created",
        "guard-enter",
        "replace",
        "guard-exit",
        "parent-fsync",
    ]
    assert guarded_temporary is not None
    K.load_checkpoint(path)


def test_replacement_guard_enter_failure_preserves_checkpoint(
    tmp_path, checkpoint_case
):
    path = tmp_path / "guard-enter.checkpoint"
    _save_case(path, checkpoint_case)
    previous = path.read_bytes()
    received = []

    class FailingGuard:
        def __enter__(self):
            raise RuntimeError("injected guard enter failure")

        def __exit__(self, _exc_type, _exc, _traceback):
            pytest.fail("__exit__ must not run when __enter__ fails")

    def replacement_guard(temporary):
        received.append(Path(temporary))
        return FailingGuard()

    with pytest.raises(RuntimeError, match="injected guard enter failure"):
        _save_case(
            path,
            checkpoint_case,
            replacement_guard=replacement_guard,
        )

    assert len(received) == 1
    assert not received[0].exists()
    assert path.read_bytes() == previous
    assert not list(tmp_path.glob(".guard-enter.checkpoint.*"))


def test_replacement_failure_inside_guard_preserves_checkpoint(
    tmp_path, checkpoint_case, monkeypatch
):
    path = tmp_path / "guarded-replace.checkpoint"
    _save_case(path, checkpoint_case)
    previous = path.read_bytes()
    events = []
    real_replace = K.os.replace

    class Guard:
        def __enter__(self):
            events.append("guard-enter")
            return self

        def __exit__(self, exc_type, _exc, _traceback):
            events.append("guard-exit")
            assert exc_type is OSError

    def replacement_guard(_temporary):
        return Guard()

    def fail_final_replace(source, destination):
        if Path(destination) == path:
            events.append("replace")
            raise OSError("injected guarded replace failure")
        return real_replace(source, destination)

    monkeypatch.setattr(K.os, "replace", fail_final_replace)
    with pytest.raises(OSError, match="injected guarded replace failure"):
        _save_case(
            path,
            checkpoint_case,
            replacement_guard=replacement_guard,
        )

    assert events == ["guard-enter", "replace", "guard-exit"]
    assert path.read_bytes() == previous
    assert not list(tmp_path.glob(".guarded-replace.checkpoint.*"))


def test_fresh_process_next_collection_and_update_match_uninterrupted(
    checkpoint_case,
):
    uninterrupted = K.CheckpointBundle(
        learner_state=checkpoint_case.learner_state,
        collector_state=checkpoint_case.context.chunk.final_state,
        pool=checkpoint_case.context.pool,
        env=checkpoint_case.context.env,
        config=checkpoint_case.context.config,
        run_provenance=checkpoint_case.run_provenance,
        curriculum_state=checkpoint_case.curriculum_state,
        opponent_archive_metadata=checkpoint_case.opponent_archive_metadata,
    )
    expected = _next_collect_and_update_fingerprint(uninterrupted)

    program = """
import json
import sys
from tests.test_checkpoint import _next_collect_and_update_fingerprint
from training import checkpoint as K

bundle = K.load_checkpoint(sys.argv[1])
print(json.dumps(_next_collect_and_update_fingerprint(bundle), sort_keys=True))
"""
    environment = os.environ.copy()
    environment["JAX_PLATFORMS"] = "cpu"
    environment["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    result = subprocess.run(
        [sys.executable, "-c", program, str(checkpoint_case.path)],
        cwd=ROOT,
        env=environment,
        check=True,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert json.loads(result.stdout) == expected
