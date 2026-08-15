"""Guard and exact-resume tests for the one-group prospective pilot CLI."""

from __future__ import annotations

from scripts import lg45_pilot_prospective_witness as C
from training.lg45 import corpus_format as CF


def _inventory(root):
    return {
        path.name: CF.file_sha256(path)
        for path in root.iterdir()
        if path.is_file()
    }


def test_dry_run_reports_contract_without_creating_output(tmp_path, capsys):
    root = tmp_path / "dry"
    assert C.main(["--output-root", str(root), "--dry-run"]) == 0
    assert not root.exists()
    output = capsys.readouterr().out
    assert C.EXPECTED_ORCHESTRATOR_SHA256 in output
    assert '"engineering_nonadmissible":true' in output


def test_fresh_one_group_then_exact_noop_resume(tmp_path, capsys):
    root = tmp_path / "pilot"
    args = [
        "--output-root",
        str(root),
        "--baseline-repetitions",
        "1",
    ]
    assert C.main(args) == 0
    capsys.readouterr()
    before = _inventory(root)
    assert set(before) == {C.GROUP_FILE, C.REPORT_FILE}
    assert C.main([*args, "--resume"]) == 0
    output = capsys.readouterr().out
    assert '"resumed_noop":true' in output
    assert _inventory(root) == before


def test_nonpretested_seed_fails_before_output(tmp_path, capsys):
    root = tmp_path / "invalid"
    assert C.main(["--output-root", str(root), "--seed", "1"]) == 1
    assert not root.exists()
    assert "only the pretested seed zero" in capsys.readouterr().err
