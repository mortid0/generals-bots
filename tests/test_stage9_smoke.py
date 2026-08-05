"""Executable acceptance coverage for the Stage 9 CPU smoke."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from scripts import stage9_smoke as S9


ROOT = Path(__file__).parents[1]


def test_stage9_smoke_is_compact_deterministic_and_passes():
    environment = os.environ.copy()
    environment["JAX_PLATFORMS"] = "cpu"
    environment["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    completed = subprocess.run(
        [sys.executable, "scripts/stage9_smoke.py"],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert completed.returncode == 0, completed.stderr or completed.stdout
    assert completed.stderr == ""
    assert completed.stdout.count("\n") == 1
    report = json.loads(completed.stdout)

    assert report["passed"] is True
    assert report["features"] == {
        "abi_frozen": True,
        "active": [0, 1, 1],
        "countdown": [-0.01, 0.0, 1.0],
        "enemy_touch": 1,
        "own_touch": 1,
        "passed": True,
    }
    assert report["reservoir"] == {
        "continued_turn": 4,
        "continuation_exact": True,
        "genuine_boundary": True,
        "injected_lanes": 1,
        "mix_exact": True,
        "passed": True,
        "reservoir_size": 1,
        "snapshot_exact": True,
        "source_turn": 2,
    }
    assert report["tactical"] == {
        "defense_action": [0, 1, 1, 0, 0],
        "defended_outcome": 2,
        "engine_parity": True,
        "legal": True,
        "mutual_outcome": 1,
        "passed": True,
        "worst_outcome": 2,
    }


def test_main_returns_nonzero_when_any_contract_mismatches(monkeypatch, capsys):
    monkeypatch.setattr(S9, "run_smoke", lambda: {"passed": False})
    assert S9.main() == 1
    assert json.loads(capsys.readouterr().out) == {"passed": False}
