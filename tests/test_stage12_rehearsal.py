from __future__ import annotations

import os
import shutil
import stat
import warnings
import zipfile
from pathlib import Path
from types import SimpleNamespace

import jax.numpy as jnp
import jax.random as jrandom
import pytest

from competition import submission_rehearsal as R
from training import actor_export as AE
from training import checkpoint as K
from training import network as N


ROOT = Path(__file__).resolve().parents[1]
CPP_SOURCE = ROOT / "competition" / "agents" / "my_bot_cpp"


@pytest.fixture(scope="module")
def fixture_weights(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("stage12-weights") / "weights.bin"
    AE.save_actor_export(path, N.init_actor(jrandom.PRNGKey(12)))
    return path


def _source_tree(tmp_path: Path, weights: Path) -> Path:
    source = tmp_path / "my_bot_cpp"
    source.mkdir(parents=True)
    for name in R.PRODUCTION_ALLOWLIST:
        if name == "weights.bin":
            shutil.copy2(weights, source / name)
        else:
            shutil.copy2(CPP_SOURCE / name, source / name)
    # Development outputs are present in the real tree and must not leak into
    # the production archive.
    (source / "parity.cpp").write_text("development only\n", encoding="utf-8")
    (source / "agent").write_bytes(b"development binary")
    return source


def _copy_zip(source: Path, target: Path, mutate) -> None:
    with zipfile.ZipFile(source) as original, zipfile.ZipFile(
        target, "w", compression=zipfile.ZIP_DEFLATED
    ) as changed:
        for index, info in enumerate(original.infolist()):
            replacement = zipfile.ZipInfo(info.filename, info.date_time)
            replacement.create_system = info.create_system
            replacement.compress_type = info.compress_type
            replacement.external_attr = info.external_attr
            replacement = mutate(index, replacement)
            changed.writestr(replacement, original.read(info))


def test_archive_is_deterministic_allowlisted_and_fixture_ineligible(
    tmp_path: Path, fixture_weights: Path
):
    source = _source_tree(tmp_path, fixture_weights)
    provenance = R.verified_fixture_actor_source(fixture_weights, 12)
    first = R.create_submission_archive(
        source, tmp_path / "first.zip", actor_source=provenance
    )
    second = R.create_submission_archive(
        source, tmp_path / "second.zip", actor_source=provenance
    )

    assert (tmp_path / "first.zip").read_bytes() == (tmp_path / "second.zip").read_bytes()
    assert first.inspection.archive_sha256 == second.inspection.archive_sha256
    assert tuple(member.path for member in first.inspection.members) == R.ARCHIVE_MEMBER_NAMES
    assert first.trained_eligible is False
    assert first.actor_source.to_dict()["trained_eligible"] is False
    assert first.inspection.actor_export_sha256 == provenance.actor_export_sha256
    assert first.inspection.actor_metadata["format_version"] == AE.FORMAT_VERSION
    modes = {Path(member.path).name: member.mode for member in first.inspection.members}
    assert modes["run.sh"] == modes["build.sh"] == 0o755
    assert all(
        modes[name] == 0o644
        for name in R.PRODUCTION_ALLOWLIST
        if name not in R.SCRIPT_MEMBERS
    )
    assert "agent" not in modes and "parity.cpp" not in modes

    with pytest.raises(R.SubmissionRehearsalError, match="checkpoint-verified"):
        R.create_submission_archive(
            source,
            tmp_path / "forbidden.zip",
            actor_source=provenance,
            require_trained=True,
        )


def test_source_rejects_missing_symlink_nonregular_and_nonexecutable(
    tmp_path: Path, fixture_weights: Path
):
    missing = _source_tree(tmp_path / "missing-case", fixture_weights)
    (missing / "model.hpp").unlink()
    with pytest.raises(R.SubmissionRehearsalError, match="absent"):
        R.create_submission_archive(missing, tmp_path / "missing.zip")

    linked = _source_tree(tmp_path / "link-case", fixture_weights)
    (linked / "model.hpp").unlink()
    (linked / "model.hpp").symlink_to(CPP_SOURCE / "model.hpp")
    with pytest.raises(R.SubmissionRehearsalError, match="symlink"):
        R.create_submission_archive(linked, tmp_path / "linked.zip")

    directory = _source_tree(tmp_path / "directory-case", fixture_weights)
    (directory / "model.hpp").unlink()
    (directory / "model.hpp").mkdir()
    with pytest.raises(R.SubmissionRehearsalError, match="regular"):
        R.create_submission_archive(directory, tmp_path / "directory.zip")

    mode = _source_tree(tmp_path / "mode-case", fixture_weights)
    (mode / "run.sh").chmod(0o644)
    with pytest.raises(R.SubmissionRehearsalError, match="owner-executable"):
        R.create_submission_archive(mode, tmp_path / "mode.zip")

    alias = _source_tree(tmp_path / "alias-case", fixture_weights)
    original = (alias / "run.sh").read_bytes()
    with pytest.raises(R.SubmissionRehearsalError, match="aliases.*run.sh"):
        R.create_submission_archive(alias, alias / "run.sh")
    assert (alias / "run.sh").read_bytes() == original


def test_invalid_actor_and_mismatched_provenance_fail_closed(
    tmp_path: Path, fixture_weights: Path
):
    source = _source_tree(tmp_path, fixture_weights)
    payload = bytearray((source / "weights.bin").read_bytes())
    payload[-1] ^= 1
    (source / "weights.bin").write_bytes(payload)
    with pytest.raises(R.SubmissionRehearsalError, match="valid actor export"):
        R.create_submission_archive(source, tmp_path / "corrupt.zip")

    valid = _source_tree(tmp_path / "valid-case", fixture_weights)
    wrong = R.ActorSourceProvenance("unverified", "0" * 64)
    with pytest.raises(R.SubmissionRehearsalError, match="does not match"):
        R.create_submission_archive(
            valid, tmp_path / "wrong-provenance.zip", actor_source=wrong
        )


def test_checkpoint_provenance_rejects_zero_training_progress(
    tmp_path: Path, fixture_weights: Path, monkeypatch
):
    checkpoint = tmp_path / "zero-step.checkpoint"
    checkpoint.write_bytes(b"test checkpoint identity")
    learner_state = SimpleNamespace(
        actor_params=N.init_actor(jrandom.PRNGKey(12)),
        update_step=jnp.int32(0),
        environment_steps=jnp.zeros((2,), dtype=jnp.uint32),
    )
    monkeypatch.setattr(
        K,
        "load_checkpoint",
        lambda path: SimpleNamespace(learner_state=learner_state),
    )

    with pytest.raises(R.SubmissionRehearsalError, match="training progress"):
        R.verified_checkpoint_actor_source(fixture_weights, checkpoint)


def test_inspection_rejects_traversal_duplicates_symlinks_and_extra_members(
    tmp_path: Path, fixture_weights: Path
):
    source = _source_tree(tmp_path, fixture_weights)
    valid = tmp_path / "valid.zip"
    R.create_submission_archive(source, valid)

    traversal = tmp_path / "traversal.zip"
    _copy_zip(
        valid,
        traversal,
        lambda index, info: (
            zipfile.ZipInfo("../escape", info.date_time) if index == 0 else info
        ),
    )
    with pytest.raises(R.SubmissionRehearsalError, match="unsafe ZIP member"):
        R.inspect_submission_archive(traversal)

    symlink = tmp_path / "symlink.zip"

    def make_symlink(index, info):
        if index == 0:
            info.create_system = 3
            info.external_attr = (stat.S_IFLNK | 0o777) << 16
        return info

    _copy_zip(valid, symlink, make_symlink)
    with pytest.raises(R.SubmissionRehearsalError, match="symlink"):
        R.inspect_submission_archive(symlink)

    duplicate = tmp_path / "duplicate.zip"
    shutil.copy2(valid, duplicate)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        with zipfile.ZipFile(duplicate, "a") as archive:
            info = zipfile.ZipInfo(R.ARCHIVE_MEMBER_NAMES[0], R._ZIP_TIMESTAMP)
            info.create_system = 3
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = (stat.S_IFREG | 0o755) << 16
            archive.writestr(info, b"duplicate")
    with pytest.raises(R.SubmissionRehearsalError, match="duplicate"):
        R.inspect_submission_archive(duplicate)

    extra = tmp_path / "extra.zip"
    shutil.copy2(valid, extra)
    with zipfile.ZipFile(extra, "a") as archive:
        info = zipfile.ZipInfo(f"{R.SUBMISSION_ROOT}/extra.txt", R._ZIP_TIMESTAMP)
        info.create_system = 3
        info.compress_type = zipfile.ZIP_DEFLATED
        info.external_attr = (stat.S_IFREG | 0o644) << 16
        archive.writestr(info, b"extra")
    with pytest.raises(R.SubmissionRehearsalError, match="allowlist mismatch"):
        R.inspect_submission_archive(extra)


def test_inspection_enforces_all_three_arena_size_limits(
    tmp_path: Path, fixture_weights: Path, monkeypatch: pytest.MonkeyPatch
):
    source = _source_tree(tmp_path, fixture_weights)
    archive = tmp_path / "valid.zip"
    result = R.create_submission_archive(source, archive)

    monkeypatch.setattr(R, "MAX_ARCHIVE_NBYTES", result.inspection.archive_nbytes - 1)
    with pytest.raises(R.SubmissionRehearsalError, match="submission ZIP exceeds"):
        R.inspect_submission_archive(archive)
    monkeypatch.setattr(R, "MAX_ARCHIVE_NBYTES", 50 * 1024 * 1024)
    monkeypatch.setattr(R, "MAX_UNPACKED_NBYTES", result.inspection.unpacked_nbytes - 1)
    with pytest.raises(R.SubmissionRehearsalError, match="unpacked bytes"):
        R.inspect_submission_archive(archive)
    monkeypatch.setattr(R, "MAX_UNPACKED_NBYTES", 512 * 1024 * 1024)
    monkeypatch.setattr(R, "MAX_FILE_COUNT", len(R.PRODUCTION_ALLOWLIST) - 1)
    with pytest.raises(R.SubmissionRehearsalError, match="files"):
        R.inspect_submission_archive(archive)


def test_extraction_rejects_archive_replacement_between_snapshots(
    tmp_path: Path, fixture_weights: Path, monkeypatch
):
    first_source = _source_tree(tmp_path / "first-source", fixture_weights)
    first = tmp_path / "first.zip"
    R.create_submission_archive(first_source, first)
    second_source = _source_tree(tmp_path / "second-source", fixture_weights)
    with (second_source / "main.cpp").open("ab") as handle:
        handle.write(b"\n// replacement fixture\n")
    second = tmp_path / "second.zip"
    R.create_submission_archive(second_source, second)
    original_snapshot = R._archive_snapshot
    snapshots = [original_snapshot(first), original_snapshot(second)]

    def swapped_snapshot(path):
        return snapshots.pop(0)

    monkeypatch.setattr(R, "_archive_snapshot", swapped_snapshot)
    with pytest.raises(R.SubmissionRehearsalError, match="changed between"):
        R.extract_submission_archive(first, tmp_path / "extracted")


def test_extract_build_and_harness_eof_smoke_the_exact_archive(
    tmp_path: Path, fixture_weights: Path
):
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ is unavailable")
    source = _source_tree(tmp_path, fixture_weights)
    created = R.create_submission_archive(source, tmp_path / "submission.zip")
    extracted = R.extract_submission_archive(
        created.inspection.archive_path, tmp_path / "clean"
    )
    assert sorted(path.name for path in extracted.directory.iterdir()) == sorted(
        R.PRODUCTION_ALLOWLIST
    )
    assert os.access(extracted.directory / "run.sh", os.X_OK)

    build = R.build_extracted_submission(extracted.directory, compiler=compiler)
    assert build.passed, build.stderr
    assert build.agent_sha256 == R.file_sha256(extracted.directory / "agent")
    smoke = R.run_eof_smoke(extracted.directory)
    assert smoke.passed, smoke.to_dict()
    assert smoke.clean_exit is True
    assert smoke.exact_empty_stdout is True
    assert smoke.stdout == ""

    with pytest.raises(R.SubmissionRehearsalError, match="must not exist"):
        R.extract_submission_archive(
            created.inspection.archive_path, tmp_path / "clean"
        )


def test_provenance_helpers_record_source_manifest_compiler_and_git(
    tmp_path: Path, fixture_weights: Path
):
    source = _source_tree(tmp_path, fixture_weights)
    created = R.create_submission_archive(source, tmp_path / "submission.zip")
    assert len(created.inspection.content_manifest_sha256) == 64
    assert len(created.inspection.archive_sha256) == 64

    compiler = R.compiler_provenance("g++", required_substring="definitely-absent")
    if compiler.resolved_path is not None:
        assert compiler.version
        assert len(compiler.executable_sha256 or "") == 64
        assert len(compiler.version_sha256 or "") == 64
        assert compiler.matches_required is False

    assert R.arena_gxx_12_2_version("g++ (Debian 12.2.0) 12.2.0")
    assert not R.arena_gxx_12_2_version("clang wrapper 12.2")
    assert not R.arena_gxx_12_2_version("g++ 13.2.0")

    git = R.git_provenance(ROOT)
    assert len(git.commit) in (40, 64)
    assert len(git.status_sha256) == 64
    assert git.clean is (not git.status_lines)
