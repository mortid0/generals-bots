"""Stage 10 opponent archive, PFSP, and homogeneous-group contracts."""
from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from generals.core import game
from generals.core.env import GeneralsEnv
from training import checkpoint as K
from training import collector as R
from training import critic as C
from training import curriculum as CU
from training import learner as L
from training import network as N
from training import opponent_population as O


@dataclass(frozen=True)
class RealCheckpointCase:
    path: Path
    learner_state: L.LearnerState


def _assert_trees_equal(actual, expected) -> None:
    assert jax.tree.structure(actual) == jax.tree.structure(expected)
    for actual_leaf, expected_leaf in zip(
        jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True
    ):
        np.testing.assert_array_equal(actual_leaf, expected_leaf)


def _entry(
    index: int,
    *,
    checkpoint_id: str | None = None,
    protected: bool = False,
    update_step: int | None = None,
    environment_steps: int | None = None,
) -> O.OpponentArchiveEntry:
    if checkpoint_id is None:
        checkpoint_id = f"champion-{index:02d}"
    return O.OpponentArchiveEntry(
        checkpoint_id=checkpoint_id,
        role=O.ROLE_CHAMPION,
        path=f"{checkpoint_id}.checkpoint",
        checkpoint_sha256=f"{index + 1:064x}",
        actor_sha256=f"{index + 1001:064x}",
        update_step=index if update_step is None else update_step,
        environment_steps=(
            index * 100 if environment_steps is None else environment_steps
        ),
        protected=protected,
        abi=O.current_actor_abi(),
    )


def _manifest(size: int = 8) -> O.OpponentArchiveManifest:
    return O.OpponentArchiveManifest(
        entries=tuple(_entry(index) for index in range(size))
    )


def _small_pool():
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
def real_checkpoint(tmp_path_factory) -> RealCheckpointCase:
    directory = tmp_path_factory.mktemp("opponent-population-checkpoint")
    path = directory / "learner.checkpoint"
    pool = _small_pool()
    env = GeneralsEnv(
        grid_dims=(4, 4),
        pool_size=1,
        truncation=20,
        build_castles=True,
        deathtouch_turn=None,
    )
    actor_key, critic_key, learner_key, collector_key = jax.random.split(
        jax.random.PRNGKey(20260805), 4
    )
    learner_state = L.init_learner_state(
        N.init_actor(actor_key),
        C.init_critic(critic_key),
        learner_key,
    )
    learner_state = learner_state._replace(
        update_step=jnp.asarray(7, dtype=jnp.int32),
        environment_steps=L.increment_environment_steps(
            learner_state.environment_steps, 12_345
        ),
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
    )
    K.save_checkpoint(
        path,
        learner_state,
        collector_state,
        pool,
        env,
        config,
        K.RunProvenance(initial_seed=20260805),
        {
            "version": CU.CURRICULUM_VERSION,
            "stage": 6,
            "phase": 0,
            "enabled": False,
        },
        [],
    )
    return RealCheckpointCase(path=path, learner_state=learner_state)


def test_default_config_freezes_the_initial_mixture_and_versions():
    config = O.OpponentMixtureConfig()
    assert config.fractions == (0.65, 0.25, 0.10)
    assert config.archive_capacity == 16
    assert config.promotion_min_entries == 8
    assert config.version == O.OPPONENT_POPULATION_VERSION
    assert O.OpponentMixtureConfig.from_dict(config.to_dict()) == config


@pytest.mark.parametrize(
    "replacements",
    (
        {"latest_fraction": 0.60},
        {"latest_fraction": -0.1, "historical_fraction": 1.0},
        {"latest_fraction": float("nan")},
        {"latest_fraction": True},
        {"archive_capacity": 17},
        {"archive_capacity": 7},
        {"promotion_min_entries": 7},
        {"version": 2},
    ),
)
def test_config_rejects_invalid_values(replacements):
    with pytest.raises((TypeError, ValueError)):
        O.OpponentMixtureConfig(**replacements)


def test_config_from_dict_requires_the_exact_schema():
    payload = O.OpponentMixtureConfig().to_dict()
    payload["unknown"] = 1
    with pytest.raises(O.ArchiveFormatError, match="fields mismatch"):
        O.OpponentMixtureConfig.from_dict(payload)


def test_largest_remainder_allocation_is_exact_at_production_shape():
    counts = O.largest_remainder_allocation(1024, (0.65, 0.25, 0.10))
    assert counts == (666, 256, 102)
    assert sum(counts) == 1024
    assert O.largest_remainder_allocation(
        1024,
        {"latest": 0.65, "historical": 0.25, "scripted": 0.10},
    ) == {"latest": 666, "historical": 256, "scripted": 102}
    # Equal 0.5 remainders are resolved by the frozen input order.
    assert O.largest_remainder_allocation(10, (0.65, 0.25, 0.10)) == (
        7,
        2,
        1,
    )


@pytest.mark.parametrize(
    ("total", "weights"),
    ((-1, (1.0,)), (1, (0.0, 0.0)), (1, (1.0, float("inf")))),
)
def test_largest_remainder_rejects_invalid_inputs(total, weights):
    with pytest.raises((TypeError, ValueError)):
        O.largest_remainder_allocation(total, weights)


def test_pfsp_draw_scoring_cold_start_and_extremes():
    cold = O.MatchupStats("champion-00")
    draws = O.MatchupStats("champion-00", draws=10)
    balanced = O.MatchupStats("champion-00", wins=5, losses=5)
    always_win = O.MatchupStats("champion-00", wins=10)
    always_lose = O.MatchupStats("champion-00", losses=10)

    assert cold.score_rate is None
    assert draws.score_rate == 0.5
    assert balanced.score_rate == 0.5
    assert O.pfsp_difficulty(cold) == 1.0
    assert O.pfsp_difficulty(draws) == 1.0
    assert O.pfsp_difficulty(balanced) == 1.0
    assert O.pfsp_difficulty(always_win) == 0.0
    assert O.pfsp_difficulty(always_lose) == 0.0

    entries = _manifest(3).entries
    assert O.pfsp_probabilities(entries) == pytest.approx((1 / 3,) * 3)
    probabilities = O.pfsp_probabilities(
        entries,
        (
            O.MatchupStats(entries[0].checkpoint_id, wins=10),
            O.MatchupStats(entries[1].checkpoint_id, draws=10),
            O.MatchupStats(entries[2].checkpoint_id, losses=10),
        ),
    )
    assert probabilities == pytest.approx((0.0, 1.0, 0.0))
    assert O.pfsp_probabilities(
        entries[:2],
        (
            O.MatchupStats(entries[0].checkpoint_id, wins=10),
            O.MatchupStats(entries[1].checkpoint_id, losses=10),
        ),
    ) == pytest.approx((0.5, 0.5))


def test_pfsp_rejects_unknown_or_duplicate_matchup_ids():
    entries = _manifest(2).entries
    with pytest.raises(ValueError, match="unknown checkpoint"):
        O.pfsp_probabilities(
            entries, (O.MatchupStats("unknown", draws=1),)
        )
    with pytest.raises(ValueError, match="duplicate matchup"):
        O.pfsp_probabilities(
            entries,
            (
                O.MatchupStats(entries[0].checkpoint_id),
                O.MatchupStats(entries[0].checkpoint_id),
            ),
        )


def test_matchup_stats_merge_is_canonical_known_and_overflow_checked():
    merged = O.merge_matchup_stats(
        (
            O.MatchupStats("zeta", wins=2, draws=1),
            O.MatchupStats("alpha", losses=3),
        ),
        (
            O.MatchupStats("alpha", wins=5),
            O.MatchupStats("zeta", losses=4, draws=2),
        ),
        known_checkpoint_ids=("alpha", "zeta"),
    )
    assert merged == (
        O.MatchupStats("alpha", wins=5, losses=3),
        O.MatchupStats("zeta", wins=2, losses=4, draws=3),
    )
    with pytest.raises(ValueError, match="unknown checkpoint"):
        O.merge_matchup_stats(
            (),
            (O.MatchupStats("unknown", wins=1),),
            known_checkpoint_ids=("alpha",),
        )
    with pytest.raises(OverflowError, match="wins.*overflow"):
        O.merge_matchup_stats(
            (O.MatchupStats("alpha", wins=(1 << 64) - 1),),
            (O.MatchupStats("alpha", wins=1),),
        )


def test_accumulated_matchups_change_the_next_historical_allocation():
    manifest = _manifest(2)
    initial = O.plan_opponent_groups(40, manifest, ("pass",))
    first_id, second_id = (
        entry.checkpoint_id for entry in manifest.entries
    )
    updated = O.plan_opponent_groups(
        40,
        manifest,
        ("pass",),
        matchup_stats=(O.MatchupStats(first_id, wins=10),),
    )

    def historical_counts(plan):
        return {
            checkpoint_id: sum(
                group.lane_count
                for group in plan.groups
                if group.kind == O.KIND_HISTORICAL
                and group.opponent_id == checkpoint_id
            )
            for checkpoint_id in (first_id, second_id)
        }

    assert historical_counts(initial) == {first_id: 5, second_id: 5}
    assert historical_counts(updated) == {first_id: 0, second_id: 10}


@pytest.mark.parametrize("checkpoint_id", (O.LATEST_ACTOR_ID, "pass"))
def test_archive_ids_cannot_collide_with_population_routes(checkpoint_id):
    entry = dataclasses.replace(
        _entry(70), checkpoint_id=checkpoint_id, path=f"{checkpoint_id}.checkpoint"
    )
    manifest = O.OpponentArchiveManifest(entries=(entry,))
    with pytest.raises(ValueError, match="reserved population IDs"):
        O.plan_opponent_groups(40, manifest, ("pass",))


def test_group_plan_is_homogeneous_balanced_masked_and_deterministic():
    manifest = _manifest(8)
    first = O.plan_opponent_groups(
        1024, manifest, ("hunter", "expander")
    )
    second = O.plan_opponent_groups(
        1024, manifest, ("expander", "hunter")
    )

    assert first.groups == second.groups
    np.testing.assert_array_equal(first.trainable_mask, second.trainable_mask)
    assert first.sha256 == second.sha256
    assert first.category_counts == {
        O.KIND_LATEST: 666,
        O.KIND_HISTORICAL: 256,
        O.KIND_SCRIPTED: 102,
    }
    assert first.learner_seat_counts == (179, 179)
    assert first.trainable_mask.shape == (1024, 2)
    assert first.trainable_mask.dtype == np.bool_
    assert not first.trainable_mask.flags.writeable
    with pytest.raises(ValueError):
        first.trainable_mask[0, 0] = False

    cursor = 0
    opponent_seat_counts: dict[tuple[str, str], list[int]] = {}
    for group in first.groups:
        assert group.lane_start == cursor
        cursor = group.lane_stop
        expected = np.broadcast_to(
            np.asarray(group.trainable_seats), (group.lane_count, 2)
        )
        np.testing.assert_array_equal(
            first.trainable_mask[group.lane_start:group.lane_stop], expected
        )
        if group.kind == O.KIND_LATEST:
            assert group.actor_params_mode == O.ACTOR_PARAMS_SHARED
            assert group.seat_actor_ids == ("latest", "latest")
            assert group.trainable_seats == (True, True)
            continue

        assert group.learner_seat in (0, 1)
        assert sum(group.trainable_seats) == 1
        assert group.trainable_seats[group.learner_seat]
        assert group.seat_actor_ids[group.learner_seat] == "latest"
        expected_mode = (
            O.ACTOR_PARAMS_PER_SEAT
            if group.kind == O.KIND_HISTORICAL
            else O.ACTOR_PARAMS_SCRIPTED_ADAPTER
        )
        assert group.actor_params_mode == expected_mode
        key = (group.kind, group.opponent_id)
        counts = opponent_seat_counts.setdefault(key, [0, 0])
        counts[group.learner_seat] += group.lane_count

    assert cursor == first.batch_size
    assert all(
        abs(counts[0] - counts[1]) <= 1
        for counts in opponent_seat_counts.values()
    )
    assert int(np.sum(first.trainable_mask)) == 2 * 666 + 256 + 102
    assert any(
        group.group_id == "historical.champion-00.seat0"
        for group in first.groups
    )
    assert any(
        group.group_id == "scripted.expander.seat0"
        for group in first.groups
    )


def test_maximal_opponent_ids_use_stable_digest_group_ids_only_on_overflow():
    archive_id = "a" * 128
    scripted_id = "s" * 128
    manifest = O.OpponentArchiveManifest(
        (_entry(80, checkpoint_id=archive_id),)
    )
    first = O.plan_opponent_groups(64, manifest, (scripted_id,))
    second = O.plan_opponent_groups(64, manifest, (scripted_id,))

    assert first.groups == second.groups
    assert first.sha256 == second.sha256
    nonself = [group for group in first.groups if group.kind != O.KIND_LATEST]
    assert nonself
    assert all(len(group.group_id) <= 128 for group in nonself)
    assert all(group.opponent_id in (archive_id, scripted_id) for group in nonself)
    assert all(group.opponent_id not in group.group_id for group in nonself)
    assert all(".seat" in group.group_id for group in nonself)


def test_manifest_is_strict_canonical_and_has_an_eight_entry_gate(tmp_path):
    manifest = _manifest(8)
    path = tmp_path / "opponents.json"
    O.save_manifest(path, manifest)
    expected = json.dumps(
        manifest.to_dict(),
        allow_nan=False,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    assert path.read_bytes() == expected
    assert O.load_manifest(path) == manifest
    assert O.manifest_sha256(manifest) == O.file_sha256(path)
    assert O.promotion_ready(manifest)
    assert not O.promotion_ready(_manifest(7))

    reversed_entries = tuple(reversed(manifest.entries))
    with pytest.raises(ValueError, match="sorted"):
        O.OpponentArchiveManifest(reversed_entries)
    with pytest.raises(ValueError, match="1..16"):
        O.OpponentArchiveManifest(())
    with pytest.raises(ValueError, match="1..16"):
        O.OpponentArchiveManifest(
            tuple(_entry(index) for index in range(17))
        )


def test_manifest_load_rejects_corruption_unknown_fields_and_bad_digests(
    tmp_path,
):
    path = tmp_path / "opponents.json"
    path.write_bytes(b"{")
    with pytest.raises(O.ArchiveFormatError, match="valid JSON"):
        O.load_manifest(path)

    payload = _manifest(1).to_dict()
    payload["unknown"] = 1
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(O.ArchiveFormatError, match="fields mismatch"):
        O.load_manifest(path)

    payload.pop("unknown")
    payload["entries"][0]["actor_sha256"] = "F" * 64
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(O.ArchiveFormatError, match="lowercase SHA-256"):
        O.load_manifest(path)


def test_real_checkpoint_promotes_round_trips_and_loads_full_actor(
    tmp_path, real_checkpoint
):
    archive = tmp_path / "archive"
    manifest_path = tmp_path / "opponents.json"
    result = O.promote_checkpoint(
        real_checkpoint.path,
        archive,
        checkpoint_id="champion-real",
        protected=True,
        manifest_path=manifest_path,
    )
    assert result.evicted is None
    assert result.entry.update_step == 7
    assert result.entry.environment_steps == 12_345
    assert result.entry.protected is True
    assert not Path(result.entry.path).is_absolute()
    assert O.load_manifest(manifest_path) == result.manifest

    loaded = O.load_archived_checkpoint(result.entry, archive)
    _assert_trees_equal(
        loaded.learner_state.actor_params,
        real_checkpoint.learner_state.actor_params,
    )
    loaded_actor = O.load_archived_actor(result.entry, archive)
    assert O.actor_tree_sha256(loaded_actor) == result.entry.actor_sha256
    copied = archive / result.entry.path
    assert O.file_sha256(copied) == result.entry.checkpoint_sha256


def test_immutable_copy_never_overwrites_a_racing_destination(
    tmp_path, real_checkpoint, monkeypatch
):
    destination = tmp_path / "archive" / "racing.checkpoint"
    original_link = O.os.link

    def publish_after_other_writer(source, target):
        Path(target).write_bytes(b"concurrent different checkpoint")
        return original_link(source, target)

    monkeypatch.setattr(O.os, "link", publish_after_other_writer)
    expected = O.file_sha256(real_checkpoint.path)
    with pytest.raises(FileExistsError, match="appeared with other bytes"):
        O._copy_checkpoint_immutable(
            real_checkpoint.path,
            destination,
            expected,
        )
    assert destination.read_bytes() == b"concurrent different checkpoint"
    assert not tuple(destination.parent.glob(".*.tmp"))


def test_immutable_copy_rejects_racing_symlink_and_existing_hardlink(
    tmp_path, real_checkpoint, monkeypatch
):
    destination = tmp_path / "archive" / "racing.checkpoint"
    original_link = O.os.link

    def publish_symlink_before_link(source, target):
        Path(target).symlink_to(real_checkpoint.path)
        return original_link(source, target)

    monkeypatch.setattr(O.os, "link", publish_symlink_before_link)
    expected = O.file_sha256(real_checkpoint.path)
    with pytest.raises(ValueError, match="must not be a symlink"):
        O._copy_checkpoint_immutable(
            real_checkpoint.path,
            destination,
            expected,
        )
    assert destination.is_symlink()
    assert not tuple(destination.parent.glob(".*.tmp"))

    monkeypatch.setattr(O.os, "link", original_link)
    destination.unlink()
    destination.hardlink_to(real_checkpoint.path)
    with pytest.raises(FileExistsError, match="single-link regular file"):
        O._copy_checkpoint_immutable(
            real_checkpoint.path,
            destination,
            expected,
        )


def test_promotion_rejects_source_that_differs_from_locked_digest(
    tmp_path, real_checkpoint
):
    archive = tmp_path / "archive"
    with pytest.raises(O.ArchiveFormatError, match="locked expectation"):
        O.promote_checkpoint(
            real_checkpoint.path,
            archive,
            checkpoint_id="replaced-source",
            expected_checkpoint_sha256="0" * 64,
        )
    assert not archive.exists()


def test_validate_archive_root_loads_contained_actors_and_rejects_escapes(
    tmp_path, real_checkpoint
):
    archive = tmp_path / "archive"
    result = O.promote_checkpoint(
        real_checkpoint.path,
        archive,
        checkpoint_id="safe-root",
    )
    (loaded_actor,) = O.validate_archive_root(result.manifest, archive)
    _assert_trees_equal(loaded_actor, real_checkpoint.learner_state.actor_params)

    with pytest.raises(FileNotFoundError, match="archive_root"):
        O.validate_archive_root(result.manifest, tmp_path / "missing")

    outside_entry = O.archive_entry_from_checkpoint(
        real_checkpoint.path,
        checkpoint_id="outside",
        stored_path="linked.checkpoint",
    )
    (archive / outside_entry.path).symlink_to(real_checkpoint.path)
    linked_manifest = O.OpponentArchiveManifest((outside_entry,))
    with pytest.raises(O.ArchiveFormatError, match="escapes archive_root"):
        O.validate_archive_root(linked_manifest, archive)

    for unsafe_path in (str(real_checkpoint.path), "../learner.checkpoint"):
        unsafe = dataclasses.replace(outside_entry, path=unsafe_path)
        with pytest.raises(O.ArchiveFormatError, match="relative to archive_root"):
            O.validate_archive_root(O.OpponentArchiveManifest((unsafe,)), archive)


def test_archived_checkpoint_load_fails_closed_on_file_and_metadata_tamper(
    tmp_path, real_checkpoint
):
    archive = tmp_path / "archive"
    result = O.promote_checkpoint(
        real_checkpoint.path,
        archive,
        checkpoint_id="tamper-target",
    )
    copied = archive / result.entry.path
    copied.write_bytes(copied.read_bytes() + b"tamper")
    with pytest.raises(O.ArchiveFormatError, match="SHA-256 mismatch"):
        O.load_archived_checkpoint(result.entry, archive)

    clean_archive = tmp_path / "clean-archive"
    clean = O.promote_checkpoint(
        real_checkpoint.path,
        clean_archive,
        checkpoint_id="metadata-target",
    ).entry
    with pytest.raises(O.ArchiveFormatError, match="update_step mismatch"):
        O.load_archived_checkpoint(
            dataclasses.replace(clean, update_step=clean.update_step + 1),
            clean_archive,
        )
    with pytest.raises(O.ArchiveFormatError, match="actor SHA-256 mismatch"):
        O.load_archived_checkpoint(
            dataclasses.replace(clean, actor_sha256="0" * 64),
            clean_archive,
        )
    incompatible = dataclasses.replace(
        clean.abi,
        actor_weight_abi_version=clean.abi.actor_weight_abi_version + 1,
    )
    with pytest.raises(O.ArchiveFormatError, match="ABI provenance mismatch"):
        O.load_archived_checkpoint(
            dataclasses.replace(clean, abi=incompatible), clean_archive
        )


@pytest.mark.parametrize("duplicate_kind", ("id", "checkpoint", "actor"))
def test_promotion_rejects_duplicate_ids_and_hashes(
    tmp_path, real_checkpoint, duplicate_kind
):
    candidate = O.archive_entry_from_checkpoint(
        real_checkpoint.path, checkpoint_id="candidate"
    )
    existing = _entry(90, checkpoint_id="existing")
    promoted_id = "candidate-new"
    if duplicate_kind == "id":
        existing = dataclasses.replace(existing, checkpoint_id=promoted_id)
    elif duplicate_kind == "checkpoint":
        existing = dataclasses.replace(
            existing, checkpoint_sha256=candidate.checkpoint_sha256
        )
    else:
        existing = dataclasses.replace(
            existing, actor_sha256=candidate.actor_sha256
        )
    manifest = O.OpponentArchiveManifest((existing,))
    with pytest.raises(ValueError, match="duplicate|already present"):
        O.promote_checkpoint(
            real_checkpoint.path,
            tmp_path / duplicate_kind,
            checkpoint_id=promoted_id,
            manifest=manifest,
        )


def test_promotion_evicts_oldest_unprotected_and_never_protected(
    tmp_path, real_checkpoint
):
    protected = _entry(
        40,
        checkpoint_id="protected",
        protected=True,
        update_step=0,
        environment_steps=0,
    )
    oldest = _entry(
        41,
        checkpoint_id="oldest",
        update_step=1,
        environment_steps=10,
    )
    newer = _entry(
        42,
        checkpoint_id="newer",
        update_step=2,
        environment_steps=20,
    )
    manifest = O.OpponentArchiveManifest(
        tuple(sorted((protected, oldest, newer), key=lambda item: item.checkpoint_id))
    )
    result = O.promote_checkpoint(
        real_checkpoint.path,
        tmp_path / "eviction",
        checkpoint_id="promoted",
        manifest=manifest,
        capacity=3,
    )
    assert result.evicted == oldest
    remaining = {entry.checkpoint_id for entry in result.manifest.entries}
    assert remaining == {"protected", "newer", "promoted"}

    all_protected = O.OpponentArchiveManifest(
        tuple(
            sorted(
                (
                    dataclasses.replace(oldest, protected=True),
                    dataclasses.replace(newer, protected=True),
                ),
                key=lambda item: item.checkpoint_id,
            )
        )
    )
    with pytest.raises(ValueError, match="every entry is protected"):
        O.promote_checkpoint(
            real_checkpoint.path,
            tmp_path / "all-protected",
            checkpoint_id="cannot-promote",
            manifest=all_protected,
            capacity=2,
        )
