"""Closed-loop evidence for the deployed Stage 11 process boundary."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import jax
import jax.numpy as jnp
import jax.random as jrandom

from scripts import stage11_closed_loop as C
from training import actor_export as AE
from training import network as N


ROOT = Path(__file__).resolve().parents[1]
CPP_SOURCE = ROOT / "competition" / "agents" / "my_bot_cpp"


def test_live_state_legality_covers_move_build_pass_and_malformed_actions():
    state, build_site = C._build_probe_state(18, 21)
    state = C._give(state, 0, 2, 2, 3)

    assert C.action_is_legal(state, 0, C.PASS)
    assert C.action_is_legal(state, 0, (0, 2, 2, 3, 0))
    assert C.action_is_legal(state, 0, (2, *build_site, 0, 0))
    assert not C.action_is_legal(state, 0, (0, -1, 2, 3, 0))
    assert not C.action_is_legal(state, 0, (0, 2, 2, 9, 0))
    assert not C.action_is_legal(state, 0, (0, 2, 2, 3, 7))
    assert not C.action_is_legal(state, 0, (9, 2, 2, 0, 0))


def _build_cpp_agent(tmp_path: Path) -> Path:
    directory = tmp_path / "my_bot_cpp"
    directory.mkdir()
    for source in CPP_SOURCE.iterdir():
        if source.suffix in {".cpp", ".hpp"}:
            shutil.copy2(source, directory / source.name)
    result = subprocess.run(
        (
            "g++",
            "-O3",
            "-std=c++17",
            "-Wall",
            "-Wextra",
            "-Wpedantic",
            "-Wconversion",
            "-Wshadow",
            "-Werror",
            "-o",
            "agent",
            "main.cpp",
        ),
        cwd=directory,
        text=True,
        capture_output=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stderr == ""
    run_sh = directory / "run.sh"
    run_sh.write_text("#!/usr/bin/env bash\nexec ./agent\n", encoding="utf-8")
    return run_sh


def _build_preferring_weights(tmp_path: Path) -> Path:
    # Build wins whenever it is legal, move wins otherwise, and pass remains
    # the policy's only available type when neither conditional head has a
    # legal site.  Zero spatial logits make the selected legal site stable.
    params = jax.tree.map(
        jnp.zeros_like, N.init_actor(jrandom.PRNGKey(20260805))
    )
    params["type_mlp"]["out"]["b"] = jnp.asarray(
        [50.0, 100.0, -100.0], dtype=jnp.float32
    )
    weights = tmp_path / "build-preferring.bin"
    AE.save_actor_export(weights, params)
    return weights


def test_cpp_bot_actions_advance_live_state_under_fidelity_deadlines(tmp_path):
    run_sh = _build_cpp_agent(tmp_path)
    weights = _build_preferring_weights(tmp_path)

    report = C.run_suite(
        run_sh,
        weights,
        seed=32,
        height=18,
        width=21,
        turns=8,
        ensemble=8,
        require_build=True,
    )

    assert report["passed"]
    league = report["league"]
    assert league["turns_completed"] == 8
    assert league["bot_effect_frames"] > 0
    assert league["bot"]["action_counts"]["move"] > 0
    assert league["bot"]["protocol_faults"] == []
    assert league["bot"]["illegal_actions"] == 0
    assert not league["bot"]["forfeited"]

    build = report["build_probe"]
    assert build["built"]
    assert build["bot_action"][:3] == [2, 9, 10]
    assert build["bot_effect_frames"] == 1

    contact = report["deathtouch_probe"]
    assert contact["python_oracle_engaged"]
    assert contact["python_oracle_worst_outcome"] == 3
    assert contact["action_matches_oracle"]
    assert contact["bot_action"] == [0, 2, 3, 3, 0]
    assert contact["won"]
    assert contact["winner"] == 0
