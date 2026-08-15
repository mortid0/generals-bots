"""Exact Stage 12 paired-seat subprocess evaluation contracts."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import jax.numpy as jnp

from competition.action_trace import joint_action_sha256
from competition.fixed_boards import generate_fixed_board
from competition.submission_fidelity import HarnessConfig
from competition.subprocess_evaluation import (
    ProcessAgent,
    action_is_legal,
    play_paired_subprocess_games,
    to_final_evaluation_record,
)
from generals.core import game
from training import final_evaluation as FE


def _pass_agent(tmp_path: Path, name: str) -> Path:
    directory = tmp_path / name
    directory.mkdir()
    (directory / "main.py").write_text(
        """import os
import sys

handshake = sys.stdin.readline()
if handshake:
    _, height, _ = map(int, handshake.split())
    while True:
        if not sys.stdin.readline():
            break
        for _ in range(3 * height):
            if not sys.stdin.readline():
                raise SystemExit(2)
        print(os.environ.get("STAGE12_TEST_ACTION", "1 0 0 0 0"), flush=True)
if os.environ.get("STAGE12_TEST_EOF_EXTRA"):
    print("1 0 0 0 0", flush=True)
""",
        encoding="utf-8",
    )
    run_sh = directory / "run.sh"
    run_sh.write_text(
        "#!/usr/bin/env bash\nset -euo pipefail\ncd \"$(dirname \"$0\")\"\n"
        "exec python main.py\n",
        encoding="utf-8",
    )
    run_sh.chmod(0o755)
    return run_sh


def _last_turn_state():
    grid = jnp.zeros((18, 19), dtype=jnp.int32)
    grid = grid.at[2, 2].set(1).at[15, 16].set(2)
    return game.create_initial_state(grid, grid_dims=(18, 19))._replace(
        time=jnp.int32(1199)
    )


def test_joint_action_digest_canonicalizes_pass_payloads():
    canonical = ((1, 0, 0, 0, 0), (1, 0, 0, 0, 0))

    assert joint_action_sha256(((1, 9, 8, 7, 6), canonical[1])) == (
        joint_action_sha256(canonical)
    )
    assert joint_action_sha256((canonical[0], (1, -1, 99, -99, 42))) == (
        joint_action_sha256(canonical)
    )


def test_paired_subprocess_games_use_same_board_both_seats_and_clean_eof(tmp_path):
    candidate = ProcessAgent("candidate", _pass_agent(tmp_path, "candidate"))
    opponent = ProcessAgent("reference", _pass_agent(tmp_path, "reference"))
    config = HarnessConfig(extra_reply_grace_s=0.0)

    results = play_paired_subprocess_games(
        _last_turn_state(),
        candidate,
        opponent,
        config=config,
    )

    assert tuple(result.candidate_seat for result in results) == (0, 1)
    assert all(result.score == 0 for result in results)
    assert all(result.turns == 1 for result in results)
    assert all(not result.terminal for result in results)
    assert all(result.dimension == (18, 19) for result in results)
    assert all(result.clean_eof == (True, True) for result in results)
    assert all(all(value is not None and value > 0 for value in result.peak_rss_bytes) for result in results)
    assert all(
        result.rss_measurement_errors == (None, None) for result in results
    )
    assert all(
        result.action_digests
        == (joint_action_sha256(((1, 0, 0, 0, 0),) * 2),)
        for result in results
    )
    assert results[0].action_digests == (
        "82287026a9e3ca1506f9340b4abff0accb526e5246531a0a6d1af9090c902083",
    )
    assert "action_digests" not in results[0].to_dict()
    assert results[0].to_dict()["action_trace_sha256"]
    assert all(result.passed for result in results)
    assert not dataclasses.replace(results[0], reply_ms=()).passed
    assert not dataclasses.replace(results[0], reply_ms=results[0].reply_ms[:-1]).passed
    assert not dataclasses.replace(results[0], action_digests=()).passed
    records = tuple(
        to_final_evaluation_record(
            result, FE.BoardCase(17, 18, 19)
        )
        for result in results
    )
    assert tuple(record.candidate_seat for record in records) == (0, 1)
    assert all(record.protocol_faults == 0 for record in records)
    assert all(record.illegal_actions == 0 for record in records)
    assert all(record.clean_eof for record in records)
    assert all(record.action_digests == results[0].action_digests for record in records)
    assert all("action_digests" not in record.to_dict() for record in records)


def test_padded_fixed_board_sends_only_the_active_wire_rectangle(tmp_path):
    candidate = ProcessAgent("candidate", _pass_agent(tmp_path, "candidate"))
    opponent = ProcessAgent("reference", _pass_agent(tmp_path, "reference"))
    state = generate_fixed_board(17, (18, 19))._replace(time=jnp.int32(1199))
    assert state.armies.shape == (21, 21)

    results = play_paired_subprocess_games(
        state,
        candidate,
        opponent,
        config=HarnessConfig(extra_reply_grace_s=0.0),
    )

    assert all(result.dimension == (18, 19) for result in results)
    assert all(result.turns == 1 and result.passed for result in results)


def test_process_environment_is_per_agent_and_noncanonical_pass_fails_gate(tmp_path):
    candidate = ProcessAgent(
        "candidate",
        _pass_agent(tmp_path, "candidate"),
        env={"STAGE12_TEST_ACTION": "1 9 8 7 6"},
    )
    opponent = ProcessAgent("reference", _pass_agent(tmp_path, "reference"))

    result = play_paired_subprocess_games(
        _last_turn_state(),
        candidate,
        opponent,
        config=HarnessConfig(extra_reply_grace_s=0.0),
    )[0]

    assert result.noncanonical_passes == (1, 0)
    assert not result.passed
    record = to_final_evaluation_record(result, FE.BoardCase(17, 18, 19))
    assert record.protocol_faults == 1


def test_process_environment_can_remove_ambient_switches(tmp_path, monkeypatch):
    monkeypatch.setenv("STAGE12_TEST_ACTION", "1 9 8 7 6")
    candidate = ProcessAgent(
        "candidate",
        _pass_agent(tmp_path, "candidate"),
        unset_env=("STAGE12_TEST_ACTION",),
    )
    opponent = ProcessAgent(
        "reference",
        _pass_agent(tmp_path, "reference"),
        unset_env=("STAGE12_TEST_ACTION",),
    )

    result = play_paired_subprocess_games(
        _last_turn_state(),
        candidate,
        opponent,
        config=HarnessConfig(extra_reply_grace_s=0.0),
    )[0]

    assert result.noncanonical_passes == (0, 0)
    assert result.passed


def test_legality_uses_active_dimensions_and_rejects_bad_move_fields():
    state = _last_turn_state()._replace(
        ownership=_last_turn_state().ownership.at[0, 2, 3].set(True),
        ownership_neutral=_last_turn_state().ownership_neutral.at[2, 3].set(False),
        armies=_last_turn_state().armies.at[2, 3].set(3),
    )

    assert action_is_legal(state, 0, (1, 999, 999, 999, 999))
    assert action_is_legal(state, 0, (0, 2, 3, 3, 0))
    assert not action_is_legal(state, 0, (0, 2, 3, 4, 0))
    assert not action_is_legal(state, 0, (0, 2, 3, 3, 2))
    assert not action_is_legal(state, 0, (0, 18, 3, 0, 0))


def test_output_after_last_accepted_reply_makes_eof_unclean(tmp_path):
    candidate = ProcessAgent(
        "candidate",
        _pass_agent(tmp_path, "candidate"),
        env={"STAGE12_TEST_EOF_EXTRA": "1"},
    )
    opponent = ProcessAgent("reference", _pass_agent(tmp_path, "reference"))

    result = play_paired_subprocess_games(
        _last_turn_state(),
        candidate,
        opponent,
        config=HarnessConfig(extra_reply_grace_s=0.0),
    )[0]

    assert result.clean_eof == (False, True)
    assert not result.passed
    assert not to_final_evaluation_record(
        result, FE.BoardCase(17, 18, 19)
    ).clean_eof
