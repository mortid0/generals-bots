from __future__ import annotations

import dataclasses
import hashlib
import json
import warnings
import zipfile
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import jax
import numpy as np
import pytest

from scripts import stage6_smoke as S6
from scripts import stage6_train as S6T
from scripts import stage10_train as S10T
from training import checkpoint as K
from training import collector as R
from training import hard_state_reservoir as HS
from training import opponent_population as OP
from training import stage10_checkpoint as S10


def _assert_trees_equal(actual, expected):
    assert jax.tree.structure(actual) == jax.tree.structure(expected)
    for actual_leaf, expected_leaf in zip(
        jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True
    ):
        if jax.dtypes.issubdtype(actual_leaf.dtype, jax.dtypes.prng_key):
            actual_leaf = jax.random.key_data(actual_leaf)
            expected_leaf = jax.random.key_data(expected_leaf)
        np.testing.assert_array_equal(actual_leaf, expected_leaf)


def _json_bytes(value):
    return json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


def _read_members(path: Path) -> dict[str, bytes]:
    with zipfile.ZipFile(path) as archive:
        return {name: archive.read(name) for name in archive.namelist()}


def _write_members(
    path: Path,
    members,
    *,
    compression=zipfile.ZIP_STORED,
):
    items = members.items() if isinstance(members, dict) else members
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        with zipfile.ZipFile(path, mode="w", compression=compression) as archive:
            for name, payload in items:
                archive.writestr(name, payload)


def _replace_manifest(members: dict[str, bytes], manifest) -> dict[str, bytes]:
    updated = dict(members)
    payload = _json_bytes(manifest)
    updated["manifest.json"] = payload
    updated["manifest.sha256"] = hashlib.sha256(payload).hexdigest().encode(
        "ascii"
    )
    return updated


def _save_base(path: Path, base: K.CheckpointBundle):
    K.save_checkpoint(
        path,
        base.learner_state,
        base.collector_state,
        base.pool,
        base.env,
        base.config,
        base.run_provenance,
        base.curriculum_state,
        base.opponent_archive_metadata,
        build_reservoir=base.build_reservoir,
        deathtouch_reservoir=base.deathtouch_reservoir,
    )


@dataclass(frozen=True)
class CheckpointCase:
    bundle: S10.Stage10CheckpointBundle
    path: Path
    archive_root: Path
    archive_checkpoint: Path


@pytest.fixture(scope="module")
def stage10_case(tmp_path_factory) -> CheckpointCase:
    directory = tmp_path_factory.mktemp("stage10-checkpoint")
    archive_root = directory / "archive"
    archive_root.mkdir()
    context = S6.make_smoke_context()
    base = K.CheckpointBundle(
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
    archive_checkpoint = archive_root / "champion.checkpoint"
    _save_base(archive_checkpoint, base)
    entry = OP.archive_entry_from_checkpoint(
        archive_checkpoint,
        checkpoint_id="champion-0",
        protected=True,
        stored_path="champion.checkpoint",
    )
    archive_manifest = OP.OpponentArchiveManifest(entries=(entry,))
    mixture_config = OP.OpponentMixtureConfig()
    matchup_stats = (OP.MatchupStats("champion-0", wins=1, draws=1),)
    scripts = ("pass",)
    plan = OP.plan_opponent_groups(
        1,
        archive_manifest,
        scripts,
        matchup_stats=matchup_stats,
        config=mixture_config,
    )
    snapshot = R.snapshot(base.collector_state, base.pool, base.env)
    hard_config = HS.HardStateConfig(
        hard_seed_capacity=2,
        failure_capacity=2,
        hard_seed_target_lane_fraction=0.25,
        failure_target_lane_fraction=0.25,
        failure_min_turn=0,
        failure_score_threshold=0.0,
    )
    hard_seed = HS.HardSeedReservoir(
        snapshot=snapshot,
        eligible_seen=1,
        source_opponent_ids=(OP.LATEST_ACTOR_ID,),
        source_learner_seats=(-1,),
    )
    failure = HS.FailureContinuationReservoir(
        snapshot=snapshot,
        eligible_seen=1,
        source_opponent_ids=(OP.LATEST_ACTOR_ID,),
        source_learner_seats=(-1,),
    )
    bundle = S10.Stage10CheckpointBundle(
        base=base,
        archive_manifest=archive_manifest,
        mixture_config=mixture_config,
        group_plan=plan,
        scripted_opponents=scripts,
        matchup_stats=matchup_stats,
        hard_config=hard_config,
        hard_seed=hard_seed,
        failure=failure,
        pending_matchup_stats=(
            OP.MatchupStats("champion-0", losses=2, draws=3),
        ),
        pfsp_replan_interval_updates=10,
        last_pfsp_replan_update=0,
    )
    bundle = S10.bind_base_metadata(bundle)
    path = directory / "stage10.checkpoint"
    S10.save_checkpoint(path, bundle)
    return CheckpointCase(bundle, path, archive_root, archive_checkpoint)


def test_exact_round_trip_preserves_base_plan_and_both_reservoirs(stage10_case):
    assert K.FORMAT_VERSION == 3
    loaded = S10.load_checkpoint(
        stage10_case.path, archive_root=stage10_case.archive_root
    )
    expected = stage10_case.bundle

    _assert_trees_equal(loaded.base.learner_state, expected.base.learner_state)
    _assert_trees_equal(loaded.base.collector_state, expected.base.collector_state)
    _assert_trees_equal(loaded.base.pool, expected.base.pool)
    assert loaded.base.config == expected.base.config
    assert loaded.base.run_provenance == expected.base.run_provenance
    assert loaded.base.opponent_archive_metadata == S10.base_metadata(loaded)
    assert loaded.archive_manifest == expected.archive_manifest
    assert loaded.mixture_config == expected.mixture_config
    assert loaded.group_plan.sha256 == expected.group_plan.sha256
    np.testing.assert_array_equal(
        loaded.group_plan.trainable_mask, expected.group_plan.trainable_mask
    )
    assert loaded.scripted_opponents == ("pass",)
    assert loaded.matchup_stats == expected.matchup_stats
    assert loaded.pending_matchup_stats == expected.pending_matchup_stats
    assert loaded.pfsp_replan_interval_updates == 10
    assert loaded.last_pfsp_replan_update == 0
    assert loaded.hard_config == expected.hard_config
    assert loaded.hard_seed.to_metadata() == expected.hard_seed.to_metadata()
    assert loaded.failure.to_metadata() == expected.failure.to_metadata()
    _assert_trees_equal(
        loaded.hard_seed.snapshot.state, expected.hard_seed.snapshot.state
    )
    _assert_trees_equal(
        loaded.failure.snapshot.state, expected.failure.snapshot.state
    )

    with zipfile.ZipFile(stage10_case.path) as archive:
        assert set(archive.namelist()) == {
            "manifest.json",
            "manifest.sha256",
            "base.checkpoint",
            "hard_seed.snapshot",
            "failure_continuation.snapshot",
        }
        assert all(
            info.compress_type == zipfile.ZIP_STORED
            for info in archive.infolist()
        )
        manifest_payload = archive.read("manifest.json")
        assert manifest_payload == _json_bytes(json.loads(manifest_payload))
        manifest = json.loads(manifest_payload)
        assert manifest["pending_matchup_stats"] == [
            {
                "checkpoint_id": "champion-0",
                "wins": 0,
                "losses": 2,
                "draws": 3,
            }
        ]
        assert manifest["pfsp_replan"] == {
            "interval_updates": 10,
            "last_update": 0,
        }
        assert archive.read("manifest.sha256").decode("ascii") == hashlib.sha256(
            manifest_payload
        ).hexdigest()
        embedded_base = archive.read("base.checkpoint")
    embedded_path = stage10_case.path.parent / "embedded-base.checkpoint"
    embedded_path.write_bytes(embedded_base)
    try:
        with zipfile.ZipFile(embedded_path) as archive:
            base_manifest = json.loads(archive.read("manifest.json"))
        assert base_manifest["format"] == K.FORMAT_NAME
        assert base_manifest["format_version"] == K.FORMAT_VERSION
    finally:
        embedded_path.unlink()


def test_optional_empty_reservoirs_omit_sidecars(stage10_case, tmp_path):
    empty = dataclasses.replace(
        stage10_case.bundle,
        hard_seed=HS.HardSeedReservoir(snapshot=None, eligible_seen=0),
        failure=HS.FailureContinuationReservoir(snapshot=None, eligible_seen=0),
    )
    empty = S10.bind_base_metadata(empty)
    path = tmp_path / "empty.checkpoint"
    S10.save_checkpoint(path, empty)
    with zipfile.ZipFile(path) as archive:
        assert "hard_seed.snapshot" not in archive.namelist()
        assert "failure_continuation.snapshot" not in archive.namelist()
        manifest = json.loads(archive.read("manifest.json"))
        assert manifest["members"]["hard_seed"] is None
        assert manifest["members"]["failure"] is None
    loaded = S10.load_checkpoint(path, archive_root=stage10_case.archive_root)
    assert loaded.hard_seed.snapshot is None
    assert loaded.failure.snapshot is None


def test_new_bundle_rejects_archive_paths_that_cannot_resume(stage10_case):
    entry = dataclasses.replace(
        stage10_case.bundle.archive_manifest.entries[0],
        path="../outside.checkpoint",
    )
    manifest = OP.OpponentArchiveManifest(entries=(entry,))
    with pytest.raises(ValueError, match="relative.*archive_root"):
        dataclasses.replace(
            stage10_case.bundle,
            archive_manifest=manifest,
        )


def test_save_requires_explicit_base_binding_and_atomic_guard(
    stage10_case, tmp_path
):
    unbound = dataclasses.replace(
        stage10_case.bundle,
        base=dataclasses.replace(
            stage10_case.bundle.base, opponent_archive_metadata=[]
        ),
    )
    with pytest.raises(ValueError, match="bind_base_metadata"):
        S10.save_checkpoint(tmp_path / "unbound.checkpoint", unbound)

    destination = tmp_path / "atomic.checkpoint"
    S10.save_checkpoint(destination, stage10_case.bundle)
    before = destination.read_bytes()

    class RejectReplacement:
        def __enter__(self):
            raise OSError("injected replacement failure")

        def __exit__(self, *_args):
            return False

    with pytest.raises(OSError, match="replacement failure"):
        S10.save_checkpoint(
            destination,
            stage10_case.bundle,
            replacement_guard=lambda _path: RejectReplacement(),
        )
    assert destination.read_bytes() == before
    assert not tuple(tmp_path.glob(".atomic.checkpoint.*.tmp"))


def test_checkpoint_run_lock_adopts_replacement_inode(stage10_case, tmp_path):
    destination = tmp_path / "run-locked.checkpoint"
    S10.save_checkpoint(destination, stage10_case.bundle)

    with S6T.CheckpointRunLock(destination) as output_lock:
        previous_identity = output_lock._data_identity
        S10.save_checkpoint(
            destination,
            stage10_case.bundle,
            replacement_guard=output_lock.replacement_guard,
        )
        committed = destination.stat()
        assert output_lock._data_identity == (committed.st_dev, committed.st_ino)
        assert output_lock._data_identity != previous_identity

    loaded = S10.load_checkpoint(
        destination, archive_root=stage10_case.archive_root
    )
    assert loaded.group_plan.sha256 == stage10_case.bundle.group_plan.sha256


def test_cli_publisher_never_replaces_late_first_output_without_authority(
    stage10_case, tmp_path
):
    destination = tmp_path / "late-output.checkpoint"
    with S6T.CheckpointRunLock(destination) as output_lock:
        publisher = S10T._CheckpointPublisher(
            destination,
            output_lock,
            allow_initial_overwrite=False,
        )
        destination.write_bytes(b"concurrent output")
        with pytest.raises(FileExistsError):
            publisher.save(stage10_case.bundle, S10)
        assert destination.read_bytes() == b"concurrent output"

        destination.unlink()
        publisher.save(stage10_case.bundle, S10)
        first_identity = output_lock._data_identity
        publisher.save(stage10_case.bundle, S10)
        assert output_lock._data_identity != first_identity
    loaded = S10.load_checkpoint(
        destination, archive_root=stage10_case.archive_root
    )
    assert loaded.group_plan.sha256 == stage10_case.bundle.group_plan.sha256


def test_cli_publisher_recovers_when_interrupt_follows_first_link_commit(
    stage10_case, tmp_path, monkeypatch
):
    destination = tmp_path / "interrupted-first-output.checkpoint"
    original_link = S10.os.link

    def link_then_interrupt(source, target):
        original_link(source, target)
        raise KeyboardInterrupt

    with S6T.CheckpointRunLock(destination) as output_lock:
        publisher = S10T._CheckpointPublisher(
            destination,
            output_lock,
            allow_initial_overwrite=False,
        )
        monkeypatch.setattr(S10.os, "link", link_then_interrupt)
        with pytest.raises(KeyboardInterrupt):
            publisher.save(stage10_case.bundle, S10)
        assert destination.is_file()
        assert publisher._may_overwrite is True
        assert output_lock._target_has_identity(output_lock._data_identity)

        monkeypatch.setattr(S10.os, "link", original_link)
        publisher.save(stage10_case.bundle, S10)
    loaded = S10.load_checkpoint(
        destination, archive_root=stage10_case.archive_root
    )
    assert loaded.group_plan.sha256 == stage10_case.bundle.group_plan.sha256


@pytest.mark.parametrize(
    "mutation, message",
    (
        ("missing", "members mismatch"),
        ("extra", "members mismatch"),
        ("duplicate", "duplicate members"),
        ("compressed", "must be uncompressed"),
        ("corrupt", "SHA-256 mismatch"),
    ),
)
def test_container_rejects_missing_extra_duplicate_compressed_and_corrupt_members(
    stage10_case, tmp_path, mutation, message
):
    members = _read_members(stage10_case.path)
    path = tmp_path / f"{mutation}.checkpoint"
    if mutation == "missing":
        del members["base.checkpoint"]
        _write_members(path, members)
    elif mutation == "extra":
        members["unexpected.bin"] = b"unexpected"
        _write_members(path, members)
    elif mutation == "duplicate":
        items = list(members.items())
        items.append(("base.checkpoint", members["base.checkpoint"]))
        _write_members(path, items)
    elif mutation == "compressed":
        _write_members(path, members, compression=zipfile.ZIP_DEFLATED)
    else:
        payload = bytearray(members["base.checkpoint"])
        payload[len(payload) // 2] ^= 0x01
        members["base.checkpoint"] = bytes(payload)
        _write_members(path, members)
    with pytest.raises(S10.Stage10CheckpointError, match=message):
        S10.load_checkpoint(path, archive_root=stage10_case.archive_root)


@pytest.mark.parametrize(
    "mutate, message",
    (
        (
            lambda manifest: manifest["versions"].__setitem__(
                "stage10_training_version", 999
            ),
            "stage10_training_version mismatch",
        ),
        (
            lambda manifest: manifest["versions"].__setitem__(
                "population_ppo_objective_version", 999
            ),
            "population_ppo_objective_version mismatch",
        ),
        (
            lambda manifest: manifest["group_plan"].__setitem__(
                "sha256", "0" * 64
            ),
            "group plan SHA-256 mismatch",
        ),
        (
            lambda manifest: manifest["archive"].__setitem__(
                "sha256", "0" * 64
            ),
            "archive manifest SHA-256 mismatch",
        ),
        (
            lambda manifest: manifest["hard_state"]["reservoirs"][
                "hard_seed"
            ].__setitem__("eligible_seen", 0),
            "eligible_seen",
        ),
        (
            lambda manifest: manifest["pfsp_replan"].__setitem__(
                "interval_updates", 0
            ),
            "interval_updates must be at least 1",
        ),
        (
            lambda manifest: manifest["pfsp_replan"].__setitem__(
                "last_update", 999
            ),
            "last PFSP replan update is ahead",
        ),
        (
            lambda manifest: manifest["pending_matchup_stats"][0].__setitem__(
                "checkpoint_id", "unknown"
            ),
            "unknown checkpoint IDs",
        ),
    ),
)
def test_manifest_version_plan_archive_and_reservoir_mismatches_fail_closed(
    stage10_case, tmp_path, mutate, message
):
    members = _read_members(stage10_case.path)
    manifest = json.loads(members["manifest.json"])
    mutate(manifest)
    path = tmp_path / f"manifest-{hash(message)}.checkpoint"
    _write_members(path, _replace_manifest(members, manifest))
    with pytest.raises(S10.Stage10CheckpointError, match=message):
        S10.load_checkpoint(path, archive_root=stage10_case.archive_root)


def test_embedded_base_metadata_binding_is_validated_on_load(stage10_case, tmp_path):
    members = _read_members(stage10_case.path)
    wrong_base = dataclasses.replace(
        stage10_case.bundle.base, opponent_archive_metadata=[]
    )
    wrong_path = tmp_path / "wrong-base.checkpoint"
    _save_base(wrong_path, wrong_base)
    payload = wrong_path.read_bytes()
    members["base.checkpoint"] = payload
    manifest = json.loads(members["manifest.json"])
    manifest["members"]["base"] = {
        "name": "base.checkpoint",
        "nbytes": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }
    outer = tmp_path / "wrong-binding.stage10"
    _write_members(outer, _replace_manifest(members, manifest))
    with pytest.raises(S10.Stage10CheckpointError, match="binding mismatch"):
        S10.load_checkpoint(outer, archive_root=stage10_case.archive_root)


def test_external_archive_root_and_checkpoint_hash_are_mandatory(
    stage10_case, tmp_path
):
    with pytest.raises(FileNotFoundError, match="archive_root"):
        S10.load_checkpoint(
            stage10_case.path, archive_root=tmp_path / "does-not-exist"
        )

    tampered_root = tmp_path / "tampered-archive"
    tampered_root.mkdir()
    payload = bytearray(stage10_case.archive_checkpoint.read_bytes())
    payload[len(payload) // 2] ^= 0x01
    (tampered_root / "champion.checkpoint").write_bytes(payload)
    with pytest.raises(OP.ArchiveFormatError, match="checkpoint SHA-256 mismatch"):
        S10.load_checkpoint(stage10_case.path, archive_root=tampered_root)


def test_external_archive_symlink_cannot_escape_root(stage10_case, tmp_path):
    linked_root = tmp_path / "linked-archive"
    linked_root.mkdir()
    (linked_root / "champion.checkpoint").symlink_to(
        stage10_case.archive_checkpoint
    )
    with pytest.raises(OP.ArchiveFormatError, match="escapes archive_root"):
        S10.load_checkpoint(stage10_case.path, archive_root=linked_root)


def test_archive_entry_cannot_escape_explicit_root(stage10_case):
    entry = dataclasses.replace(
        stage10_case.bundle.archive_manifest.entries[0],
        path="../champion.checkpoint",
    )
    manifest = OP.OpponentArchiveManifest(entries=(entry,))
    with pytest.raises(ValueError, match="relative.*inside archive_root"):
        dataclasses.replace(stage10_case.bundle, archive_manifest=manifest)


def test_bundle_replacement_is_shallow_but_explicit_validation_is_full(
    stage10_case, monkeypatch
):
    calls = []
    original = HS.validate_reservoirs

    def counted(*args, **kwargs):
        calls.append((args, kwargs))
        return original(*args, **kwargs)

    monkeypatch.setattr(HS, "validate_reservoirs", counted)
    replaced = dataclasses.replace(stage10_case.bundle)
    rebound = S10.bind_base_metadata(replaced)
    assert calls == []

    S10.validate_bundle(rebound)
    assert len(calls) == 1


def test_full_validation_rejects_failure_snapshot_that_shallow_checks_allow(
    stage10_case,
):
    strict = dataclasses.replace(
        stage10_case.bundle.hard_config,
        failure_min_turn=10**9,
    )
    invalid = dataclasses.replace(stage10_case.bundle, hard_config=strict)
    assert invalid.failure.size == 1
    with pytest.raises(ValueError, match="every stored failure continuation"):
        S10.validate_bundle(invalid)


def test_archive_manifest_inspection_does_not_deserialize_base_or_actors(
    stage10_case, monkeypatch
):
    def unexpected_load(*_args, **_kwargs):
        raise AssertionError("lightweight inspection deserialized a checkpoint")

    monkeypatch.setattr(K, "load_checkpoint", unexpected_load)
    monkeypatch.setattr(OP, "validate_archive_root", unexpected_load)
    inspected = S10.inspect_archive_manifest(stage10_case.path)
    assert inspected == stage10_case.bundle.archive_manifest


def test_real_checkpoint_load_uses_locked_source_inode_after_path_replacement(
    stage10_case, tmp_path
):
    source = tmp_path / "source.stage10"
    S10.save_checkpoint(source, stage10_case.bundle)
    args = SimpleNamespace(
        resume=True,
        resume_from=None,
        checkpoint=source,
        source_checkpoint=None,
    )
    replacement = tmp_path / "replacement.stage10"
    replacement.write_bytes(b"not the locked checkpoint")
    with S6T.CheckpointRunLocks((source,)) as locks:
        stable_source = S10T._locked_training_source(args, locks)
        replacement.replace(source)
        loaded = S10.load_checkpoint(
            stable_source,
            archive_root=stage10_case.archive_root,
        )
    assert loaded.group_plan.sha256 == stage10_case.bundle.group_plan.sha256
    assert source.read_bytes() == b"not the locked checkpoint"
