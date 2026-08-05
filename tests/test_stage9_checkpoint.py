"""Fail-closed checkpoint coverage for the Stage 9 turn-window reservoir."""
from __future__ import annotations

import hashlib
import io
import json
import subprocess
import sys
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
from training import deathtouch_reservoir as DR
from training import learner as L
from training import network as N


@dataclass(frozen=True)
class Stage9CheckpointCase:
    learner_state: L.LearnerState
    collector_state: R.CollectorState
    pool: game.GameState
    env: GeneralsEnv
    config: L.PPOConfig
    run_provenance: K.RunProvenance
    curriculum_state: dict
    build_reservoir: BR.BuildReservoir
    deathtouch_reservoir: DR.DeathtouchReservoir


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


def _canonical_v2_members(members: dict[str, bytes]) -> dict[str, bytes]:
    """Convert a Stage 6--8 v3 archive to the exact historical v2 schema."""
    manifest = json.loads(members["manifest.json"])
    assert manifest["format_version"] == K.FORMAT_VERSION
    assert manifest["deathtouch_reservoir"] is None
    assert "deathtouch_reservoir.snapshot" not in members
    manifest["format_version"] = K.LEGACY_FORMAT_VERSION
    manifest.pop("deathtouch_reservoir")
    for name in (
        "tactical_version",
        "deathtouch_curriculum_version",
        "deathtouch_reservoir_version",
    ):
        manifest["versions"].pop(name)
    assert manifest["versions"] == K._legacy_v2_versions()
    return _replace_manifest(members, manifest)


def _assert_trees_equal(actual, expected) -> None:
    assert jax.tree.structure(actual) == jax.tree.structure(expected)
    for actual_leaf, expected_leaf in zip(
        jax.tree.leaves(actual), jax.tree.leaves(expected)
    ):
        np.testing.assert_array_equal(actual_leaf, expected_leaf)


def _stage9_pool() -> game.GameState:
    """One exact turn-800 continuation with legal builds for both seats."""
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
        time=jnp.int32(800),
    )
    return jax.tree.map(lambda value: value[None], state)


@pytest.fixture(scope="module")
def stage9_case() -> Stage9CheckpointCase:
    pool = _stage9_pool()
    env = GeneralsEnv(
        grid_dims=(4, 4),
        pool_size=1,
        truncation=1_200,
        build_castles=True,
        deathtouch_turn=800,
    )
    actor_key, critic_key, learner_key, collector_key = jax.random.split(
        jax.random.PRNGKey(20260805), 4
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
        symmetries=jnp.asarray([6], dtype=jnp.int32),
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
    curriculum_state = DR.default_stage9_curriculum_state()
    build_config = BR.config_from_curriculum_state(curriculum_state)
    deathtouch_config = DR.config_from_curriculum_state(curriculum_state)
    assert build_config is not None
    assert deathtouch_config is not None

    captured_build = BR.update_from_state(
        BR.BuildReservoir(snapshot=None, eligible_seen=0),
        collector_state,
        pool,
        env,
        build_config,
        seed=0xB017D,
        update_step=11,
    )
    captured_deathtouch = DR.update_from_state(
        DR.DeathtouchReservoir(snapshot=None, eligible_seen=0),
        collector_state,
        pool,
        env,
        deathtouch_config,
        seed=0xDEA7,
        update_step=11,
    )
    build_reservoir = BR.BuildReservoir(
        snapshot=captured_build.snapshot,
        eligible_seen=captured_build.eligible_seen,
        injected_lanes=7,
        discarded_attributions=5,
    )
    deathtouch_reservoir = DR.DeathtouchReservoir(
        snapshot=captured_deathtouch.snapshot,
        eligible_seen=0,
        injected_lanes=9,
        discarded_attributions=4,
        bootstrap_lanes=1,
    )
    BR.validate_reservoir(
        build_reservoir, build_config, pool, env
    )
    DR.validate_reservoir(
        deathtouch_reservoir, deathtouch_config, pool, env
    )
    return Stage9CheckpointCase(
        learner_state=learner_state,
        collector_state=collector_state,
        pool=pool,
        env=env,
        config=config,
        run_provenance=K.RunProvenance(initial_seed=20260805),
        curriculum_state=curriculum_state,
        build_reservoir=build_reservoir,
        deathtouch_reservoir=deathtouch_reservoir,
    )


def _save(
    path: Path,
    case: Stage9CheckpointCase,
    *,
    curriculum_state=None,
    build_reservoir=...,
    deathtouch_reservoir=...,
) -> None:
    if curriculum_state is None:
        curriculum_state = case.curriculum_state
    if build_reservoir is ...:
        build_reservoir = case.build_reservoir
    if deathtouch_reservoir is ...:
        deathtouch_reservoir = case.deathtouch_reservoir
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
        build_reservoir=build_reservoir,
        deathtouch_reservoir=deathtouch_reservoir,
    )


@pytest.fixture
def populated_checkpoint(tmp_path, stage9_case) -> Path:
    path = tmp_path / "stage9.checkpoint"
    _save(path, stage9_case)
    return path


def test_populated_stage9_reservoir_round_trips_exactly(
    populated_checkpoint, stage9_case
):
    loaded = K.load_checkpoint(populated_checkpoint)
    reservoir = loaded.deathtouch_reservoir
    assert K.FORMAT_VERSION == 3
    assert isinstance(reservoir, DR.DeathtouchReservoir)
    assert reservoir.size == stage9_case.deathtouch_reservoir.size == 1
    assert reservoir.eligible_seen == 0
    assert reservoir.bootstrap_lanes == 1
    assert reservoir.injected_lanes == 9
    assert reservoir.discarded_attributions == 4
    assert reservoir.snapshot is not None
    _assert_trees_equal(
        reservoir.snapshot,
        stage9_case.deathtouch_reservoir.snapshot,
    )
    DR.validate_reservoir(
        reservoir,
        DR.config_from_curriculum_state(loaded.curriculum_state),
        loaded.pool,
        loaded.env,
    )
    assert isinstance(loaded.build_reservoir, BR.BuildReservoir)

    members = _read_archive(populated_checkpoint)
    manifest = json.loads(members["manifest.json"])
    assert manifest["versions"]["deathtouch_curriculum_version"] == 1
    assert manifest["versions"]["deathtouch_reservoir_version"] == 1
    assert manifest["deathtouch_reservoir"] == {
        "version": DR.DEATHTOUCH_RESERVOIR_VERSION,
        "eligible_seen": 0,
        "bootstrap_lanes": 1,
        "injected_lanes": 9,
        "discarded_attributions": 4,
        "member": "deathtouch_reservoir.snapshot",
        "nbytes": len(members["deathtouch_reservoir.snapshot"]),
        "sha256": hashlib.sha256(
            members["deathtouch_reservoir.snapshot"]
        ).hexdigest(),
    }


def test_resumed_reservoir_keeps_the_next_mixture_stream(
    populated_checkpoint, stage9_case
):
    loaded = K.load_checkpoint(populated_checkpoint)
    config = DR.config_from_curriculum_state(stage9_case.curriculum_state)
    carrier = stage9_case.collector_state._replace(
        opening_episode=jnp.ones((1,), dtype=jnp.bool_)
    )

    expected = DR.mix_into_state(
        stage9_case.deathtouch_reservoir,
        carrier,
        stage9_case.pool,
        stage9_case.env,
        config,
        seed=20260805,
        update_step=12,
    )
    actual = DR.mix_into_state(
        loaded.deathtouch_reservoir,
        carrier,
        loaded.pool,
        loaded.env,
        config,
        seed=20260805,
        update_step=12,
    )
    _assert_trees_equal(actual[0], expected[0])
    _assert_trees_equal(actual[1].snapshot, expected[1].snapshot)
    assert actual[1].injected_lanes == expected[1].injected_lanes
    assert actual[2] == expected[2]


def test_save_streams_deathtouch_sidecar(
    tmp_path, stage9_case, monkeypatch
):
    original_read_bytes = Path.read_bytes

    def guarded_read_bytes(path):
        if ".deathtouch-reservoir." in path.name:
            raise AssertionError(
                "deathtouch reservoir was materialized as one bytes value"
            )
        return original_read_bytes(path)

    monkeypatch.setattr(Path, "read_bytes", guarded_read_bytes)
    path = tmp_path / "streamed-stage9.checkpoint"
    _save(path, stage9_case)
    assert K.load_checkpoint(path).deathtouch_reservoir is not None


def test_empty_stage9_reservoir_round_trips_canonically(
    tmp_path, stage9_case
):
    path = tmp_path / "empty-stage9.checkpoint"
    empty = DR.DeathtouchReservoir(snapshot=None, eligible_seen=0)
    _save(path, stage9_case, deathtouch_reservoir=empty)

    loaded = K.load_checkpoint(path)
    assert loaded.deathtouch_reservoir == empty
    members = _read_archive(path)
    manifest = json.loads(members["manifest.json"])
    assert manifest["deathtouch_reservoir"] == {
        "version": DR.DEATHTOUCH_RESERVOIR_VERSION,
        "eligible_seen": 0,
        "bootstrap_lanes": 0,
        "injected_lanes": 0,
        "discarded_attributions": 0,
        "member": None,
        "nbytes": 0,
        "sha256": None,
    }
    assert "deathtouch_reservoir.snapshot" not in members


def test_stage9_save_and_load_require_deathtouch_reservoir(
    tmp_path, populated_checkpoint, stage9_case
):
    save_path = tmp_path / "missing-at-save.checkpoint"
    with pytest.raises(TypeError, match="require a DeathtouchReservoir"):
        _save(save_path, stage9_case, deathtouch_reservoir=None)
    assert not save_path.exists()

    members = _read_archive(populated_checkpoint)
    manifest = json.loads(members["manifest.json"])
    manifest["deathtouch_reservoir"] = None
    members.pop("deathtouch_reservoir.snapshot")
    load_path = tmp_path / "missing-at-load.checkpoint"
    _write_archive(load_path, _replace_manifest(members, manifest))
    with pytest.raises(
        K.CheckpointFormatError,
        match="missing its deathtouch reservoir",
    ):
        K.load_checkpoint(load_path)


def test_checkpoint_save_rejects_swapped_reservoir_types(
    tmp_path, stage9_case
):
    with pytest.raises(TypeError, match="require a BuildReservoir"):
        _save(
            tmp_path / "death-as-build.checkpoint",
            stage9_case,
            build_reservoir=stage9_case.deathtouch_reservoir,
        )
    with pytest.raises(TypeError, match="require a DeathtouchReservoir"):
        _save(
            tmp_path / "build-as-death.checkpoint",
            stage9_case,
            deathtouch_reservoir=stage9_case.build_reservoir,
        )


def test_prior_stages_preserve_null_deathtouch_contract(
    tmp_path, stage9_case
):
    stage8 = BR.default_stage8_curriculum_state()
    stage8_path = tmp_path / "stage8.checkpoint"
    _save(
        stage8_path,
        stage9_case,
        curriculum_state=stage8,
        deathtouch_reservoir=None,
    )
    loaded = K.load_checkpoint(stage8_path)
    assert loaded.build_reservoir is not None
    assert loaded.deathtouch_reservoir is None
    manifest = json.loads(_read_archive(stage8_path)["manifest.json"])
    assert manifest["deathtouch_reservoir"] is None

    with pytest.raises(ValueError, match="requires Stage 9"):
        _save(
            tmp_path / "stage8-with-stage9-reservoir.checkpoint",
            stage9_case,
            curriculum_state=stage8,
        )


@pytest.mark.parametrize(
    ("curriculum_state", "has_build_reservoir"),
    [
        (
            {"version": 1, "stage": 6, "phase": 0, "enabled": False},
            False,
        ),
        (CU.default_curriculum_state(), False),
        (BR.default_stage8_curriculum_state(), True),
    ],
    ids=("stage6", "stage7", "stage8"),
)
def test_exact_format_v2_stage6_through_stage8_archives_remain_readable(
    tmp_path, stage9_case, curriculum_state, has_build_reservoir
):
    current_path = tmp_path / "current.checkpoint"
    _save(
        current_path,
        stage9_case,
        curriculum_state=curriculum_state,
        build_reservoir=(
            stage9_case.build_reservoir if has_build_reservoir else None
        ),
        deathtouch_reservoir=None,
    )
    legacy_path = tmp_path / "legacy-v2.checkpoint"
    legacy_members = _canonical_v2_members(_read_archive(current_path))
    _write_archive(legacy_path, legacy_members)

    manifest = json.loads(legacy_members["manifest.json"])
    assert manifest["format_version"] == K.LEGACY_FORMAT_VERSION
    assert "deathtouch_reservoir" not in manifest
    assert manifest["versions"] == K._legacy_v2_versions()

    loaded = K.load_checkpoint(legacy_path)
    assert loaded.curriculum_state == curriculum_state
    assert (loaded.build_reservoir is not None) is has_build_reservoir
    assert loaded.deathtouch_reservoir is None
    _assert_trees_equal(loaded.learner_state, stage9_case.learner_state)
    _assert_trees_equal(loaded.collector_state, stage9_case.collector_state)

    if has_build_reservoir:
        migrated_path = tmp_path / "migrated-v3.checkpoint"
        K.save_checkpoint(
            migrated_path,
            loaded.learner_state,
            loaded.collector_state,
            loaded.pool,
            loaded.env,
            loaded.config,
            loaded.run_provenance,
            loaded.curriculum_state,
            loaded.opponent_archive_metadata,
            build_reservoir=loaded.build_reservoir,
            deathtouch_reservoir=None,
        )
        migrated_manifest = json.loads(
            _read_archive(migrated_path)["manifest.json"]
        )
        assert migrated_manifest["format_version"] == K.FORMAT_VERSION
        assert migrated_manifest["versions"] == K._versions()
        assert migrated_manifest["deathtouch_reservoir"] is None

        reloaded = K.load_checkpoint(migrated_path)
        assert type(reloaded.build_reservoir) is BR.BuildReservoir
        assert reloaded.deathtouch_reservoir is None
        assert (
            reloaded.build_reservoir.eligible_seen
            == loaded.build_reservoir.eligible_seen
        )
        assert (
            reloaded.build_reservoir.injected_lanes
            == loaded.build_reservoir.injected_lanes
        )
        assert (
            reloaded.build_reservoir.discarded_attributions
            == loaded.build_reservoir.discarded_attributions
        )
        _assert_trees_equal(
            reloaded.build_reservoir.snapshot,
            loaded.build_reservoir.snapshot,
        )
        _assert_trees_equal(reloaded.learner_state, loaded.learner_state)
        _assert_trees_equal(reloaded.collector_state, loaded.collector_state)
        _assert_trees_equal(reloaded.pool, loaded.pool)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda manifest: manifest.update(deathtouch_reservoir=None),
        lambda manifest: manifest["versions"].update(tactical_version=1),
        lambda manifest: manifest.pop("build_reservoir"),
    ],
    ids=("v3-root-field", "v3-version-field", "missing-v2-root-field"),
)
def test_format_v2_schema_hybrids_fail_closed(
    tmp_path, stage9_case, mutate
):
    current_path = tmp_path / "current-stage8.checkpoint"
    _save(
        current_path,
        stage9_case,
        curriculum_state=BR.default_stage8_curriculum_state(),
        deathtouch_reservoir=None,
    )
    members = _canonical_v2_members(_read_archive(current_path))
    manifest = json.loads(members["manifest.json"])
    mutate(manifest)
    legacy_path = tmp_path / "hybrid-v2.checkpoint"
    _write_archive(legacy_path, _replace_manifest(members, manifest))

    with pytest.raises(K.CheckpointFormatError, match="fields mismatch"):
        K.load_checkpoint(legacy_path)


def test_format_v2_member_corruption_fails_closed(tmp_path, stage9_case):
    current_path = tmp_path / "current-stage8.checkpoint"
    _save(
        current_path,
        stage9_case,
        curriculum_state=BR.default_stage8_curriculum_state(),
        deathtouch_reservoir=None,
    )
    members = _canonical_v2_members(_read_archive(current_path))
    payload = bytearray(members["collector.snapshot"])
    payload[len(payload) // 2] ^= 1
    members["collector.snapshot"] = bytes(payload)
    legacy_path = tmp_path / "corrupt-v2.checkpoint"
    _write_archive(legacy_path, members)

    with pytest.raises(K.CheckpointFormatError, match="collector checksum"):
        K.load_checkpoint(legacy_path)


def test_format_v2_rejects_stage9_curriculum(
    tmp_path, populated_checkpoint
):
    members = _read_archive(populated_checkpoint)
    manifest = json.loads(members["manifest.json"])
    manifest["format_version"] = K.LEGACY_FORMAT_VERSION
    manifest.pop("deathtouch_reservoir")
    for name in (
        "tactical_version",
        "deathtouch_curriculum_version",
        "deathtouch_reservoir_version",
    ):
        manifest["versions"].pop(name)
    members.pop("deathtouch_reservoir.snapshot")
    path = tmp_path / "stage9-in-v2.checkpoint"
    _write_archive(path, _replace_manifest(members, manifest))

    with pytest.raises(
        K.CheckpointFormatError,
        match="format 2 cannot contain Stage 9",
    ):
        K.load_checkpoint(path)


def test_checkpoint_import_does_not_import_tactical_module():
    repository = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; import training.checkpoint; "
                "assert 'training.tactical' not in sys.modules"
            ),
        ],
        cwd=repository,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_stage8_manifest_rejects_deathtouch_descriptor(
    tmp_path, populated_checkpoint
):
    members = _read_archive(populated_checkpoint)
    manifest = json.loads(members["manifest.json"])
    manifest["curriculum_state"] = BR.default_stage8_curriculum_state()
    path = tmp_path / "stage8-with-deathtouch.checkpoint"
    _write_archive(path, _replace_manifest(members, manifest))

    with pytest.raises(K.CheckpointFormatError, match="requires Stage 9"):
        K.load_checkpoint(path)


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda descriptor: descriptor.update(extra=None), "fields mismatch"),
        (
            lambda descriptor: descriptor.__setitem__(
                "version", DR.DEATHTOUCH_RESERVOIR_VERSION + 1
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
            lambda descriptor: descriptor.__setitem__("bootstrap_lanes", 2),
            "bootstrap_lanes must not exceed",
        ),
        (
            lambda descriptor: descriptor.__setitem__("bootstrap_lanes", -1),
            "bootstrap_lanes must be a uint64",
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
        "bootstrap-size",
        "bootstrap-counter",
        "discarded-counter",
    ],
)
def test_deathtouch_descriptor_corruption_fails_closed(
    tmp_path, populated_checkpoint, mutate, message
):
    members = _read_archive(populated_checkpoint)
    manifest = json.loads(members["manifest.json"])
    mutate(manifest["deathtouch_reservoir"])
    path = tmp_path / "bad-deathtouch-descriptor.checkpoint"
    _write_archive(path, _replace_manifest(members, manifest))

    with pytest.raises(K.CheckpointFormatError, match=message):
        K.load_checkpoint(path)


def test_missing_and_corrupt_deathtouch_members_fail_closed(
    tmp_path, populated_checkpoint
):
    members = _read_archive(populated_checkpoint)
    missing = dict(members)
    missing.pop("deathtouch_reservoir.snapshot")
    missing_path = tmp_path / "missing-deathtouch-member.checkpoint"
    _write_archive(missing_path, missing)
    with pytest.raises(K.CheckpointFormatError, match="member is missing"):
        K.load_checkpoint(missing_path)

    corrupt = dict(members)
    payload = bytearray(corrupt["deathtouch_reservoir.snapshot"])
    payload[len(payload) // 2] ^= 1
    corrupt["deathtouch_reservoir.snapshot"] = bytes(payload)
    corrupt_path = tmp_path / "corrupt-deathtouch-member.checkpoint"
    _write_archive(corrupt_path, corrupt)
    with pytest.raises(K.CheckpointFormatError, match="checksum mismatch"):
        K.load_checkpoint(corrupt_path)


def test_nested_deathtouch_snapshot_integrity_is_checked(
    tmp_path, populated_checkpoint
):
    members = _read_archive(populated_checkpoint)
    reservoir_payload = members["deathtouch_reservoir.snapshot"]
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

    members["deathtouch_reservoir.snapshot"] = corrupt_payload
    manifest = json.loads(members["manifest.json"])
    manifest["deathtouch_reservoir"]["nbytes"] = len(corrupt_payload)
    manifest["deathtouch_reservoir"]["sha256"] = hashlib.sha256(
        corrupt_payload
    ).hexdigest()
    path = tmp_path / "bad-nested-deathtouch.checkpoint"
    _write_archive(path, _replace_manifest(members, manifest))

    with pytest.raises(
        K.CheckpointFormatError,
        match="deathtouch reservoir snapshot is invalid.*manifest checksum",
    ):
        K.load_checkpoint(path)
