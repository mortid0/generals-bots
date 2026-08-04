"""Fail-closed checkpoint coverage for the Stage 8 build reservoir."""
from __future__ import annotations

import hashlib
import io
import json
import zipfile
from dataclasses import dataclass
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from generals.core import game
from generals.core.env import GeneralsEnv
from training import build_reservoir as BR
from training import checkpoint as K
from training import collector as R
from training import critic as C
from training import curriculum as CU
from training import learner as L
from training import network as N


@dataclass(frozen=True)
class Stage8CheckpointCase:
    learner_state: L.LearnerState
    collector_state: R.CollectorState
    pool: game.GameState
    env: GeneralsEnv
    config: L.PPOConfig
    run_provenance: K.RunProvenance
    curriculum_state: dict
    reservoir: BR.BuildReservoir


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
    payload = _json_bytes(manifest)
    updated["manifest.json"] = payload
    updated["manifest.sha256"] = hashlib.sha256(payload).hexdigest().encode(
        "ascii"
    )
    return updated


def _assert_trees_equal(actual, expected) -> None:
    assert jax.tree.structure(actual) == jax.tree.structure(expected)
    for actual_leaf, expected_leaf in zip(
        jax.tree.leaves(actual), jax.tree.leaves(expected)
    ):
        np.testing.assert_array_equal(actual_leaf, expected_leaf)


def _eligible_pool() -> game.GameState:
    """One real 4x4 state with a legal build for each physical seat."""
    grid = jnp.zeros((4, 4), dtype=jnp.int32)
    grid = grid.at[0, 0].set(1).at[3, 3].set(2)
    state = game.create_initial_state(grid)
    state = state._replace(
        armies=state.armies.at[0, 1].set(80).at[3, 2].set(80),
        ownership=(
            state.ownership.at[0, 0, 1].set(True).at[1, 3, 2].set(True)
        ),
        ownership_neutral=(
            state.ownership_neutral.at[0, 1].set(False).at[3, 2].set(False)
        ),
    )
    return jax.tree.map(lambda value: value[None], state)


@pytest.fixture(scope="module")
def stage8_case() -> Stage8CheckpointCase:
    pool = _eligible_pool()
    env = GeneralsEnv(
        grid_dims=(4, 4),
        pool_size=1,
        truncation=20,
        build_castles=True,
        deathtouch_turn=None,
    )
    actor_key, critic_key, learner_key, collector_key = jax.random.split(
        jax.random.PRNGKey(20260804), 4
    )
    learner_state = L.init_learner_state(
        N.init_actor(actor_key),
        C.init_critic(critic_key),
        learner_key,
    )
    collector_state = R.initialize_from_pool(
        pool,
        collector_key,
        num_envs=1,
        symmetries=jnp.asarray([5], dtype=jnp.int32),
    )
    config = L.PPOConfig(
        compute_dtype="float32",
        num_epochs=1,
        num_minibatches=1,
        rollout_length=1,
        learning_rate=1.0e-6,
        warmup_gradient_steps=0,
        decay_gradient_steps=0,
        end_learning_rate_fraction=1.0,
        value_clip_epsilon=None,
    )
    curriculum_state = BR.default_stage8_curriculum_state()
    build_config = BR.config_from_curriculum_state(curriculum_state)
    assert build_config is not None
    assert bool(BR.eligibility_by_lane(collector_state, env)[0])
    captured = BR.update_from_state(
        BR.BuildReservoir(snapshot=None, eligible_seen=0),
        collector_state,
        pool,
        env,
        build_config,
        seed=0xB017D,
        update_step=11,
    )
    reservoir = BR.BuildReservoir(
        snapshot=captured.snapshot,
        eligible_seen=captured.eligible_seen,
        injected_lanes=7,
        discarded_attributions=5,
    )
    BR.validate_reservoir(reservoir, build_config, pool, env)
    return Stage8CheckpointCase(
        learner_state=learner_state,
        collector_state=collector_state,
        pool=pool,
        env=env,
        config=config,
        run_provenance=K.RunProvenance(initial_seed=20260804),
        curriculum_state=curriculum_state,
        reservoir=reservoir,
    )


def _save(
    path: Path,
    case: Stage8CheckpointCase,
    *,
    curriculum_state=None,
    reservoir=...,
) -> None:
    if curriculum_state is None:
        curriculum_state = case.curriculum_state
    if reservoir is ...:
        reservoir = case.reservoir
    K.save_checkpoint(
        path,
        case.learner_state,
        case.collector_state,
        case.pool,
        case.env,
        case.config,
        case.run_provenance,
        curriculum_state,
        [],
        build_reservoir=reservoir,
    )


@pytest.fixture
def populated_checkpoint(tmp_path, stage8_case) -> Path:
    path = tmp_path / "stage8.checkpoint"
    _save(path, stage8_case)
    return path


def test_save_streams_build_reservoir_sidecar_without_reading_it_whole(
    tmp_path, stage8_case, monkeypatch
):
    """The capacity-scale payload must not be copied into one Python bytes."""
    original_read_bytes = Path.read_bytes

    def guarded_read_bytes(path):
        if ".build-reservoir." in path.name:
            raise AssertionError(
                "build reservoir sidecar was materialized as one bytes value"
            )
        return original_read_bytes(path)

    monkeypatch.setattr(Path, "read_bytes", guarded_read_bytes)
    checkpoint = tmp_path / "streamed-stage8.checkpoint"
    _save(checkpoint, stage8_case)

    loaded = K.load_checkpoint(checkpoint)
    assert loaded.build_reservoir is not None
    assert (
        loaded.build_reservoir.discarded_attributions
        == stage8_case.reservoir.discarded_attributions
    )


def test_populated_build_reservoir_round_trips_exact_context_and_counters(
    populated_checkpoint, stage8_case
):
    loaded = K.load_checkpoint(populated_checkpoint)
    reservoir = loaded.build_reservoir
    assert isinstance(reservoir, BR.BuildReservoir)
    assert reservoir.size == stage8_case.reservoir.size == 1
    assert reservoir.eligible_seen == stage8_case.reservoir.eligible_seen == 1
    assert reservoir.injected_lanes == stage8_case.reservoir.injected_lanes == 7
    assert (
        reservoir.discarded_attributions
        == stage8_case.reservoir.discarded_attributions == 5
    )
    assert reservoir.snapshot is not None
    assert stage8_case.reservoir.snapshot is not None
    assert reservoir.snapshot.pool_size == stage8_case.reservoir.snapshot.pool_size
    assert (
        reservoir.snapshot.pool_sha256
        == stage8_case.reservoir.snapshot.pool_sha256
    )
    assert (
        reservoir.snapshot.environment_signature
        == stage8_case.reservoir.snapshot.environment_signature
    )
    _assert_trees_equal(
        reservoir.snapshot,
        stage8_case.reservoir.snapshot,
    )
    BR.validate_reservoir(
        reservoir,
        BR.config_from_curriculum_state(loaded.curriculum_state),
        loaded.pool,
        loaded.env,
    )

    members = _read_archive(populated_checkpoint)
    manifest = json.loads(members["manifest.json"])
    descriptor = manifest["build_reservoir"]
    assert descriptor == {
        "version": BR.BUILD_RESERVOIR_VERSION,
        "eligible_seen": 1,
        "injected_lanes": 7,
        "member": "build_reservoir.snapshot",
        "discarded_attributions": 5,
        "nbytes": len(members["build_reservoir.snapshot"]),
        "sha256": hashlib.sha256(
            members["build_reservoir.snapshot"]
        ).hexdigest(),
    }


def test_empty_stage8_reservoir_round_trips_canonically(tmp_path, stage8_case):
    path = tmp_path / "empty-stage8.checkpoint"
    _save(
        path,
        stage8_case,
        reservoir=BR.BuildReservoir(snapshot=None, eligible_seen=0),
    )

    loaded = K.load_checkpoint(path)
    assert loaded.build_reservoir == BR.BuildReservoir(
        snapshot=None, eligible_seen=0, injected_lanes=0
    )
    members = _read_archive(path)
    manifest = json.loads(members["manifest.json"])
    assert manifest["build_reservoir"] == {
        "version": BR.BUILD_RESERVOIR_VERSION,
        "eligible_seen": 0,
        "injected_lanes": 0,
        "member": None,
        "discarded_attributions": 0,
        "nbytes": 0,
        "sha256": None,
    }
    assert "build_reservoir.snapshot" not in members


@pytest.mark.parametrize(
    "curriculum_state",
    [
        {"version": 1, "stage": 6, "phase": 0, "enabled": False},
        CU.default_curriculum_state(),
    ],
    ids=["stage6", "stage7"],
)
def test_stage6_and_stage7_save_reject_unexpected_build_reservoir(
    tmp_path, stage8_case, curriculum_state
):
    path = tmp_path / f"stage{curriculum_state['stage']}.checkpoint"
    with pytest.raises(ValueError, match="requires Stage 8"):
        _save(
            path,
            stage8_case,
            curriculum_state=curriculum_state,
        )
    assert not path.exists()


@pytest.mark.parametrize(
    "curriculum_state",
    [
        {"version": 1, "stage": 6, "phase": 0, "enabled": False},
        CU.default_curriculum_state(),
    ],
    ids=["stage6", "stage7"],
)
def test_stage6_and_stage7_load_reject_unexpected_build_descriptor(
    tmp_path, populated_checkpoint, curriculum_state
):
    members = _read_archive(populated_checkpoint)
    manifest = json.loads(members["manifest.json"])
    manifest["curriculum_state"] = curriculum_state
    path = tmp_path / f"stage{curriculum_state['stage']}-with-build.checkpoint"
    _write_archive(path, _replace_manifest(members, manifest))

    with pytest.raises(K.CheckpointFormatError, match="requires Stage 8"):
        K.load_checkpoint(path)


def test_stage8_save_and_load_require_a_reservoir(
    tmp_path, populated_checkpoint, stage8_case
):
    path = tmp_path / "missing-at-save.checkpoint"
    with pytest.raises(TypeError, match="require a BuildReservoir"):
        _save(path, stage8_case, reservoir=None)
    assert not path.exists()

    members = _read_archive(populated_checkpoint)
    manifest = json.loads(members["manifest.json"])
    manifest["build_reservoir"] = None
    members.pop("build_reservoir.snapshot")
    path = tmp_path / "missing-at-load.checkpoint"
    _write_archive(path, _replace_manifest(members, manifest))
    with pytest.raises(K.CheckpointFormatError, match="missing its build reservoir"):
        K.load_checkpoint(path)


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda descriptor: descriptor.update(extra=None), "fields mismatch"),
        (
            lambda descriptor: descriptor.__setitem__(
                "version", BR.BUILD_RESERVOIR_VERSION + 1
            ),
            "version mismatch",
        ),
        (
            lambda descriptor: descriptor.__setitem__(
                "member", "other.snapshot"
            ),
            "member name",
        ),
        (
            lambda descriptor: descriptor.__setitem__(
                "nbytes", descriptor["nbytes"] + 1
            ),
            "byte count mismatch",
        ),
        (
            lambda descriptor: descriptor.__setitem__("sha256", "0" * 64),
            "checksum mismatch",
        ),
        (
            lambda descriptor: descriptor.__setitem__("eligible_seen", 0),
            "eligible_seen must be at least",
        ),
        (
            lambda descriptor: descriptor.__setitem__(
                "discarded_attributions", -1
            ),
            "discarded_attributions must be a uint64",
        ),
    ],
    ids=[
        "extra-field",
        "version",
        "member-name",
        "byte-count",
        "checksum",
        "counter",
        "discarded-counter",
    ],
)
def test_build_reservoir_descriptor_corruption_fails_closed(
    tmp_path, populated_checkpoint, mutate, message
):
    members = _read_archive(populated_checkpoint)
    manifest = json.loads(members["manifest.json"])
    mutate(manifest["build_reservoir"])
    path = tmp_path / "bad-build-descriptor.checkpoint"
    _write_archive(path, _replace_manifest(members, manifest))

    with pytest.raises(K.CheckpointFormatError, match=message):
        K.load_checkpoint(path)


def test_missing_and_corrupt_build_reservoir_members_fail_closed(
    tmp_path, populated_checkpoint
):
    members = _read_archive(populated_checkpoint)
    missing = dict(members)
    missing.pop("build_reservoir.snapshot")
    missing_path = tmp_path / "missing-build-member.checkpoint"
    _write_archive(missing_path, missing)
    with pytest.raises(K.CheckpointFormatError, match="member is missing"):
        K.load_checkpoint(missing_path)

    corrupt = dict(members)
    payload = bytearray(corrupt["build_reservoir.snapshot"])
    payload[len(payload) // 2] ^= 1
    corrupt["build_reservoir.snapshot"] = bytes(payload)
    corrupt_path = tmp_path / "corrupt-build-member.checkpoint"
    _write_archive(corrupt_path, corrupt)
    with pytest.raises(K.CheckpointFormatError, match="checksum mismatch"):
        K.load_checkpoint(corrupt_path)


def test_nested_reservoir_snapshot_integrity_is_independently_checked(
    tmp_path, populated_checkpoint
):
    members = _read_archive(populated_checkpoint)
    reservoir_payload = members["build_reservoir.snapshot"]
    with zipfile.ZipFile(io.BytesIO(reservoir_payload)) as archive:
        nested = {name: archive.read(name) for name in archive.namelist()}
    nested_manifest = bytearray(nested["manifest.json"])
    nested_manifest[len(nested_manifest) // 2] ^= 1
    nested["manifest.json"] = bytes(nested_manifest)
    buffer = io.BytesIO()
    with zipfile.ZipFile(
        buffer, mode="w", compression=zipfile.ZIP_STORED
    ) as archive:
        for name, payload in nested.items():
            archive.writestr(name, payload)
    corrupt_payload = buffer.getvalue()

    members["build_reservoir.snapshot"] = corrupt_payload
    manifest = json.loads(members["manifest.json"])
    manifest["build_reservoir"]["nbytes"] = len(corrupt_payload)
    manifest["build_reservoir"]["sha256"] = hashlib.sha256(
        corrupt_payload
    ).hexdigest()
    path = tmp_path / "bad-nested-snapshot.checkpoint"
    _write_archive(path, _replace_manifest(members, manifest))

    with pytest.raises(
        K.CheckpointFormatError,
        match="build reservoir snapshot is invalid.*manifest checksum",
    ):
        K.load_checkpoint(path)
