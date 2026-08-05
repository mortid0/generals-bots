"""Stage 10 training CLI filesystem-safety regressions."""
from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import stage6_train as S6
from scripts import stage10_train as CLI
from training import hard_state_reservoir as HS
from training import opponent_population as OP


def _args(
    checkpoint: Path,
    *,
    source: Path | None = None,
    resume: bool = False,
    resume_from: Path | None = None,
    log_path: Path | None = None,
    overwrite: bool = False,
    rebind_manifest: Path | None = None,
):
    return SimpleNamespace(
        checkpoint=checkpoint,
        source_checkpoint=source,
        resume=resume,
        resume_from=resume_from,
        archive_manifest=None,
        rebind_archive_manifest=rebind_manifest,
        archive_root=checkpoint.parent,
        matchup_stats=None,
        scripts=None,
        log_path=log_path,
        overwrite_checkpoint=overwrite,
    )


def _configuration_args(**overrides):
    values = {
        "training_profile": None,
        "latest_fraction": None,
        "historical_fraction": None,
        "scripted_fraction": None,
        "archive_capacity": None,
        "promotion_min_entries": None,
        "hard_seed_capacity": None,
        "failure_capacity": None,
        "hard_seed_target_fraction": None,
        "failure_target_fraction": None,
        "failure_min_turn": None,
        "failure_score_threshold": None,
        "pfsp_replan_interval": None,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _manifest(*roles):
    return SimpleNamespace(
        entries=tuple(SimpleNamespace(role=role) for role in roles)
    )


def test_output_symlink_is_rejected_before_resolution(tmp_path):
    target = tmp_path / "target.checkpoint"
    target.write_bytes(b"checkpoint")
    output = tmp_path / "output.checkpoint"
    output.symlink_to(target)
    args = _args(output, source=tmp_path / "stage9.checkpoint")

    with pytest.raises(ValueError, match="symbolic link"):
        CLI._validate_path_aliases(args, (), S6)


def test_output_and_log_hardlinks_cannot_alias_immutable_inputs(tmp_path):
    archive = tmp_path / "champion.checkpoint"
    archive.write_bytes(b"immutable")
    output = tmp_path / "output.checkpoint"
    os.link(archive, output)
    args = _args(output, source=tmp_path / "stage9.checkpoint", overwrite=True)

    with pytest.raises(ValueError, match="output checkpoint aliases archive"):
        CLI._validate_path_aliases(
            args, (("archive checkpoint 'champion-0'", archive),), S6
        )

    output.unlink()
    log_path = tmp_path / "run.jsonl"
    os.link(archive, log_path)
    args = _args(
        output,
        source=tmp_path / "stage9.checkpoint",
        log_path=log_path,
    )
    with pytest.raises(ValueError, match="log path aliases archive"):
        CLI._validate_path_aliases(
            args, (("archive checkpoint 'champion-0'", archive),), S6
        )


def test_in_place_resume_is_the_only_allowed_output_input_alias(tmp_path):
    checkpoint = tmp_path / "stage10.checkpoint"
    checkpoint.write_bytes(b"stage10")
    args = _args(checkpoint, resume=True)
    protected = (("resume checkpoint", checkpoint),)
    CLI._validate_path_aliases(args, protected, S6)
    CLI._validate_output_policy(args)

    log_alias = tmp_path / "run.jsonl"
    os.link(checkpoint, log_alias)
    args = _args(checkpoint, resume=True, log_path=log_alias)
    with pytest.raises(ValueError, match="log path aliases resume checkpoint"):
        CLI._validate_path_aliases(args, protected, S6)


def test_archive_resolution_rejects_symlink_escape(tmp_path):
    archive_root = tmp_path / "archive"
    archive_root.mkdir()
    outside = tmp_path / "outside.checkpoint"
    outside.write_bytes(b"outside")
    (archive_root / "champion.checkpoint").symlink_to(outside)
    entry = SimpleNamespace(
        path="champion.checkpoint", checkpoint_id="champion-0"
    )
    manifest = SimpleNamespace(entries=(entry,))

    with pytest.raises(ValueError, match="escapes archive_root"):
        CLI._archive_member_paths(manifest, archive_root)


def test_existing_branch_output_requires_explicit_overwrite(tmp_path):
    output = tmp_path / "stage10.checkpoint"
    output.write_bytes(b"existing")
    args = _args(
        output,
        resume_from=tmp_path / "source.stage10",
        overwrite=False,
    )
    with pytest.raises(FileExistsError, match="overwrite"):
        CLI._validate_output_policy(args)

    allowed = _args(
        output,
        resume_from=tmp_path / "source.stage10",
        overwrite=True,
    )
    CLI._validate_output_policy(allowed)


def test_resume_preflight_uses_manifest_inspection_not_full_load(tmp_path):
    checkpoint = tmp_path / "source.stage10"
    args = _args(tmp_path / "output.stage10", resume_from=checkpoint)
    expected = object()

    def inspect(path):
        assert path == checkpoint
        return expected

    def unexpected_load(*_args, **_kwargs):
        raise AssertionError("preflight performed a full checkpoint load")

    stage10_checkpoint = SimpleNamespace(
        inspect_archive_manifest=inspect,
        load_checkpoint=unexpected_load,
    )
    opponent_population = SimpleNamespace(load_manifest=unexpected_load)
    assert (
        CLI._preflight_manifest(args, opponent_population, stage10_checkpoint)
        is expected
    )


def test_rebind_preflight_locks_checkpointed_and_expanded_archives(tmp_path):
    archive_root = tmp_path / "archive"
    archive_root.mkdir()
    incumbent_path = archive_root / "incumbent.checkpoint"
    challenger_path = archive_root / "challenger.checkpoint"
    incumbent_path.write_bytes(b"incumbent")
    challenger_path.write_bytes(b"challenger")
    incumbent = SimpleNamespace(
        checkpoint_id="incumbent", path=incumbent_path.name
    )
    challenger = SimpleNamespace(
        checkpoint_id="challenger", path=challenger_path.name
    )
    checkpointed = SimpleNamespace(entries=(incumbent,))
    expanded = SimpleNamespace(entries=(challenger, incumbent))
    rebind_path = tmp_path / "expanded.json"
    rebind_path.write_bytes(b"manifest")
    source = tmp_path / "source.stage10"
    source.write_bytes(b"checkpoint")
    args = _args(
        tmp_path / "output.stage10",
        resume_from=source,
        rebind_manifest=rebind_path,
    )
    args.archive_root = archive_root
    stage10_checkpoint = SimpleNamespace(
        inspect_archive_manifest=lambda path: checkpointed
    )
    opponent_population = SimpleNamespace(
        load_manifest=lambda path: expanded
    )

    before, after = CLI._preflight_archive_manifests(
        args, opponent_population, stage10_checkpoint
    )
    assert before is checkpointed
    assert after is expanded
    protected = CLI._protected_inputs(
        args,
        after,
        checkpointed_manifest=before,
    )
    assert ("resume checkpoint", source) in protected
    assert ("archive rebind manifest", rebind_path) in protected
    archive_members = {
        path
        for role, path in protected
        if role.startswith("archive checkpoint ")
    }
    assert archive_members == {
        incumbent_path.resolve(),
        challenger_path.resolve(),
    }

    new_run = _args(
        tmp_path / "new.stage10",
        source=tmp_path / "stage9.checkpoint",
        rebind_manifest=rebind_path,
    )
    with pytest.raises(ValueError, match="requires --resume"):
        CLI._preflight_archive_manifests(
            new_run, opponent_population, stage10_checkpoint
        )


def test_resume_load_invokes_strict_archive_rebind(tmp_path):
    source = tmp_path / "source.stage10"
    source.write_bytes(b"checkpoint")
    rebind_path = tmp_path / "expanded.json"
    rebind_path.write_bytes(b"manifest")
    args = _args(source, resume=True, rebind_manifest=rebind_path)
    checkpointed = SimpleNamespace(
        archive_manifest=object(),
        matchup_stats=(),
        scripted_opponents=("expander", "random"),
        mixture_config=SimpleNamespace(),
        hard_config=SimpleNamespace(),
        pfsp_replan_interval_updates=10,
    )
    expanded = object()
    rebound = SimpleNamespace(
        archive_manifest=expanded,
        matchup_stats=(),
        scripted_opponents=("expander", "random"),
        mixture_config=SimpleNamespace(),
        hard_config=SimpleNamespace(),
        pfsp_replan_interval_updates=10,
    )
    calls = []
    stage10_checkpoint = SimpleNamespace(
        load_checkpoint=lambda path, *, archive_root: checkpointed
    )
    opponent_population = SimpleNamespace(
        load_manifest=lambda path: expanded
    )
    stage10_training = SimpleNamespace(
        rebind_archive=lambda session, manifest, *, archive_root: (
            calls.append((session, manifest, archive_root)) or rebound
        )
    )

    result = CLI._load_or_initialize(
        args,
        SimpleNamespace(),
        opponent_population,
        stage10_checkpoint,
        stage10_training,
    )
    assert result is rebound
    assert calls == [(checkpointed, expanded, args.archive_root)]


def test_locked_source_descriptor_survives_path_replacement(tmp_path):
    source = tmp_path / "source.stage10"
    source.write_bytes(b"original checkpoint bytes")
    original_sha256 = OP.file_sha256(source)
    replacement = tmp_path / "replacement.stage10"
    replacement.write_bytes(b"different checkpoint bytes")
    args = _args(source, resume=True)
    loaded = object()

    class StableLoader:
        @staticmethod
        def load_checkpoint(path, *, archive_root):
            assert archive_root == args.archive_root
            assert Path(path).read_bytes() == b"original checkpoint bytes"
            return loaded

    with S6.CheckpointRunLocks((source,)) as locks:
        stable_source = CLI._locked_training_source(args, locks)
        replacement.replace(source)
        assert (
            CLI._load_or_initialize(
                args,
                SimpleNamespace(),
                OP,
                StableLoader,
                SimpleNamespace(),
                expected_source_sha256=original_sha256,
                source_path=stable_source,
            )
            is loaded
        )
    assert source.read_bytes() == b"different checkpoint bytes"


def test_matchup_stats_are_canonicalized_and_duplicate_ids_rejected(tmp_path):
    path = tmp_path / "matchups.json"
    path.write_text(
        json.dumps(
            [
                {"checkpoint_id": "zeta", "wins": 1, "losses": 0, "draws": 0},
                {"checkpoint_id": "alpha", "wins": 0, "losses": 1, "draws": 0},
            ]
        ),
        encoding="utf-8",
    )
    stats = CLI._load_matchup_stats(path, OP)
    assert tuple(value.checkpoint_id for value in stats) == ("alpha", "zeta")

    duplicate = [value.to_dict() for value in stats]
    duplicate[1]["checkpoint_id"] = "alpha"
    path.write_text(json.dumps(duplicate), encoding="utf-8")
    with pytest.raises(ValueError, match="must be unique"):
        CLI._load_matchup_stats(path, OP)


def test_exploiter_profile_builds_frozen_champion_best_response_mixture():
    args = _configuration_args(training_profile="exploiter")
    mixture, hard, mixture_requested, hard_requested = CLI._requested_configs(
        args,
        _manifest(OP.ROLE_CHAMPION),
        OP,
        HS,
    )
    assert mixture_requested
    assert not hard_requested
    assert hard is None
    assert mixture is not None
    assert (
        mixture.latest_fraction,
        mixture.historical_fraction,
        mixture.scripted_fraction,
    ) == (0.0, 1.0, 0.0)

    with pytest.raises(ValueError, match="one-entry"):
        CLI._requested_configs(
            args,
            _manifest(OP.ROLE_CHAMPION, OP.ROLE_CHAMPION),
            OP,
            HS,
        )
    with pytest.raises(ValueError, match="must be a champion"):
        CLI._requested_configs(
            args,
            _manifest(OP.ROLE_EXPLOITER),
            OP,
            HS,
        )


def test_cli_mixture_and_hard_state_overrides_cover_complete_configs():
    args = _configuration_args(
        latest_fraction=0.5,
        historical_fraction=0.4,
        scripted_fraction=0.1,
        archive_capacity=12,
        promotion_min_entries=10,
        hard_seed_capacity=512,
        failure_capacity=768,
        hard_seed_target_fraction=0.2,
        failure_target_fraction=0.3,
        failure_min_turn=75,
        failure_score_threshold=-0.25,
    )
    mixture, hard, mixture_requested, hard_requested = CLI._requested_configs(
        args,
        _manifest(OP.ROLE_CHAMPION),
        OP,
        HS,
    )
    assert mixture_requested and hard_requested
    assert mixture == OP.OpponentMixtureConfig(
        latest_fraction=0.5,
        historical_fraction=0.4,
        scripted_fraction=0.1,
        archive_capacity=12,
        promotion_min_entries=10,
    )
    assert hard == HS.HardStateConfig(
        hard_seed_capacity=512,
        failure_capacity=768,
        hard_seed_target_lane_fraction=0.2,
        failure_target_lane_fraction=0.3,
        failure_min_turn=75,
        failure_score_threshold=-0.25,
    )


def test_resume_config_flags_are_assertions_not_mutations():
    mixture = OP.OpponentMixtureConfig(
        latest_fraction=0.5,
        historical_fraction=0.4,
        scripted_fraction=0.1,
    )
    hard = HS.HardStateConfig(failure_min_turn=75)
    session = SimpleNamespace(
        archive_manifest=_manifest(OP.ROLE_CHAMPION),
        mixture_config=mixture,
        hard_config=hard,
        pfsp_replan_interval_updates=10,
    )
    CLI._assert_resume_configuration(
        _configuration_args(latest_fraction=0.5, failure_min_turn=75),
        session,
        OP,
        HS,
    )
    with pytest.raises(ValueError, match="opponent mixture differs"):
        CLI._assert_resume_configuration(
            _configuration_args(latest_fraction=0.6),
            session,
            OP,
            HS,
        )
    with pytest.raises(ValueError, match="hard-state config differs"):
        CLI._assert_resume_configuration(
            _configuration_args(failure_min_turn=76),
            session,
            OP,
            HS,
        )
    with pytest.raises(ValueError, match="PFSP replan interval differs"):
        CLI._assert_resume_configuration(
            _configuration_args(pfsp_replan_interval=11),
            session,
            OP,
            HS,
        )


def test_cli_rejects_out_of_range_fraction_and_failure_score():
    base = [
        "--source-checkpoint",
        "stage9.checkpoint",
        "--archive-root",
        "archive",
        "--target-updates",
        "1",
    ]
    with pytest.raises(SystemExit):
        CLI.parse_args([*base, "--latest-fraction", "1.1"])
    with pytest.raises(SystemExit):
        CLI.parse_args([*base, "--failure-score-threshold", "0.1"])


def test_pfsp_replan_forces_and_coalesces_checkpoint_boundaries():
    assert CLI._checkpoint_reason(9, 10, replanned=False) is None
    assert CLI._checkpoint_reason(10, 10, replanned=False) == "periodic"
    assert CLI._checkpoint_reason(9, 10, replanned=True) == "pfsp_replan"
    assert (
        CLI._checkpoint_reason(10, 10, replanned=True)
        == "periodic+pfsp_replan"
    )
