"""Submission-fidelity tests for Stage 11's subprocess boundary."""

from __future__ import annotations

import shlex
import sys
import textwrap
import time
from pathlib import Path

import pytest

from competition.submission_fidelity import (
    CANONICAL_PASS,
    FaultKind,
    ForfeitKind,
    HarnessConfig,
    SubmissionHarness,
    iter_observation_frames,
    parse_action_line,
)


FRAME = "0 1 1 1 1\n1\n1\n1\n"


def _agent(tmp_path: Path, turn_body: str) -> Path:
    """Create a 1x1 wire agent whose loop executes ``turn_body``."""

    agent_dir = tmp_path / "agent"
    agent_dir.mkdir()
    source = textwrap.dedent("""
        import sys
        import time

        if not sys.stdin.readline():
            raise SystemExit(0)
        turn = 0
        while True:
            if not sys.stdin.readline():
                raise SystemExit(0)
            for _ in range(3):
                if not sys.stdin.readline():
                    raise SystemExit(0)
            turn += 1
    """)
    source += textwrap.indent(textwrap.dedent(turn_body), " " * 4)
    (agent_dir / "agent.py").write_text(source)
    (agent_dir / "run.sh").write_text(
        "#!/usr/bin/env bash\n" f"exec {shlex.quote(sys.executable)} -u agent.py\n"
    )
    return agent_dir / "run.sh"


def _nonreading_agent(tmp_path: Path) -> Path:
    agent_dir = tmp_path / "agent"
    agent_dir.mkdir()
    (agent_dir / "agent.py").write_text("import time\ntime.sleep(5)\n")
    (agent_dir / "run.sh").write_text(
        "#!/usr/bin/env bash\n" f"exec {shlex.quote(sys.executable)} -u agent.py\n"
    )
    return agent_dir / "run.sh"


def _config(**overrides) -> HarnessConfig:
    values = {
        "first_deadline_s": 0.5,
        "later_deadline_s": 0.2,
        "fault_limit": 50,
        "extra_reply_grace_s": 0.02,
        "shutdown_timeout_s": 0.05,
    }
    values.update(overrides)
    return HarnessConfig(**values)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("first_deadline_s", float("nan")),
        ("first_deadline_s", float("inf")),
        ("later_deadline_s", float("-inf")),
        ("extra_reply_grace_s", float("nan")),
        ("extra_reply_grace_s", float("inf")),
        ("shutdown_timeout_s", float("inf")),
    ],
)
def test_timing_configuration_must_be_finite(field, value):
    with pytest.raises(ValueError, match="finite"):
        HarnessConfig(**{field: value})


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        (b"1 0 0 0 0", (1, 0, 0, 0, 0)),
        ("  +2\t10 -3 0 1\r", (2, 10, -3, 0, 1)),
        (b"0 2147483647 -2147483648 3 1", (0, 2147483647, -2147483648, 3, 1)),
    ],
)
def test_strict_action_grammar_accepts_exactly_five_ascii_int32(line, expected):
    assert parse_action_line(line) == expected


@pytest.mark.parametrize(
    "line",
    [
        b"",
        b"1 0 0 0",
        b"1 0 0 0 0 7",
        b"1 0 nope 0 0",
        b"1 0 0 0 0\n",
        "1 0 0 0 \N{ARABIC-INDIC DIGIT ZERO}",
        b"1 0 0 0 2147483648",
    ],
)
def test_strict_action_grammar_rejects_malformed_lines(line):
    with pytest.raises(ValueError):
        parse_action_line(line)


def test_valid_replies_use_first_then_later_deadline(tmp_path):
    run_sh = _agent(tmp_path, "print('0 0 0 3 1', flush=True)\n")
    with SubmissionHarness(
        run_sh, player_id=1, height=1, width=1, config=_config(first_deadline_s=0.4, later_deadline_s=0.1)
    ) as harness:
        first = harness.request(FRAME)
        second = harness.request(FRAME)

    assert first.action == (0, 0, 0, 3, 1)
    assert second.action == first.action
    assert first.deadline_s == 0.4
    assert second.deadline_s == 0.1
    assert first.faults == second.faults == 0


def test_malformed_reply_is_a_pass_and_fault(tmp_path):
    run_sh = _agent(tmp_path, "print('1 0 0 0', flush=True)\n")
    with SubmissionHarness(run_sh, player_id=0, height=1, width=1, config=_config()) as harness:
        outcome = harness.request(FRAME)

    assert outcome.action == CANONICAL_PASS
    assert outcome.fault is FaultKind.MALFORMED
    assert outcome.faults == 1
    assert not outcome.forfeited


def test_two_reply_lines_are_discarded_as_one_extra_reply_fault(tmp_path):
    run_sh = _agent(
        tmp_path,
        """
        print('0 0 0 0 0')
        print('0 0 0 1 0', flush=True)
        """,
    )
    with SubmissionHarness(run_sh, player_id=0, height=1, width=1, config=_config()) as harness:
        outcome = harness.request(FRAME)

    assert outcome.action == CANONICAL_PASS
    assert outcome.fault is FaultKind.EXTRA
    assert outcome.faults == 1


def test_missing_reply_times_out_without_hanging(tmp_path):
    run_sh = _agent(tmp_path, "time.sleep(1.0)\n")
    config = _config(first_deadline_s=0.03, extra_reply_grace_s=0.0)
    started = time.monotonic()
    with SubmissionHarness(run_sh, player_id=0, height=1, width=1, config=config) as harness:
        outcome = harness.request(FRAME)
    elapsed = time.monotonic() - started

    assert outcome.action == CANONICAL_PASS
    assert outcome.fault is FaultKind.TIMEOUT
    assert outcome.faults == 1
    assert elapsed < 0.5


def test_nonreading_agent_cannot_block_an_observation_pipe_write(tmp_path):
    run_sh = _nonreading_agent(tmp_path)
    config = _config(first_deadline_s=0.03, extra_reply_grace_s=0.0, shutdown_timeout_s=0.02)
    with SubmissionHarness(run_sh, player_id=0, height=1, width=1, config=config) as harness:
        started = time.monotonic()
        outcome = harness.request(b"x" * 2_000_000)
        elapsed = time.monotonic() - started
        stale_replies_due = harness.stale_replies_due

    assert outcome.action == CANONICAL_PASS
    assert outcome.fault is FaultKind.TIMEOUT
    assert "write did not complete" in outcome.detail
    assert stale_replies_due == 1
    assert elapsed < 0.5


def test_late_reply_pays_timeout_debt_without_a_second_fault(tmp_path):
    run_sh = _agent(
        tmp_path,
        """
        if turn == 1:
            time.sleep(0.08)
        print('0 0 0 0 0', flush=True)
        """,
    )
    config = _config(first_deadline_s=0.02, later_deadline_s=0.2, extra_reply_grace_s=0.0)
    with SubmissionHarness(run_sh, player_id=0, height=1, width=1, config=config) as harness:
        late = harness.request(FRAME)
        time.sleep(0.10)  # let the timed-out reply become pre-observation output
        current = harness.request(FRAME)

    assert late.fault is FaultKind.TIMEOUT
    assert current.action == (0, 0, 0, 0, 0)
    assert current.fault is None
    assert current.faults == 1
    assert harness.stale_replies_due == 0


def test_timeout_debt_discards_old_tagged_action_after_next_send(tmp_path):
    run_sh = _agent(
        tmp_path,
        """
        if turn == 1:
            continue
        if turn == 2:
            print('0 0 0 0 0')  # old turn; must pay debt
            print('0 0 0 3 1', flush=True)  # current turn
        """,
    )
    config = _config(first_deadline_s=0.02, later_deadline_s=0.2, extra_reply_grace_s=0.0)
    with SubmissionHarness(run_sh, player_id=0, height=1, width=1, config=config) as harness:
        timed_out = harness.request(FRAME)
        current = harness.request(FRAME)

    assert timed_out.fault is FaultKind.TIMEOUT
    assert current.action == (0, 0, 0, 3, 1)
    assert current.fault is None
    assert current.faults == 1
    assert harness.stale_replies_due == 0


def test_absent_stale_reply_debt_carries_across_the_next_timeout(tmp_path):
    run_sh = _agent(
        tmp_path,
        """
        if turn == 1:
            continue
        print('0 0 0 3 1', flush=True)
        """,
    )
    config = _config(first_deadline_s=0.02, later_deadline_s=0.03, extra_reply_grace_s=0.0)
    with SubmissionHarness(run_sh, player_id=0, height=1, width=1, config=config) as harness:
        first = harness.request(FRAME)
        second = harness.request(FRAME)
        stale_replies_due = harness.stale_replies_due

    assert first.fault is FaultKind.TIMEOUT
    assert second.action == CANONICAL_PASS
    assert second.fault is FaultKind.TIMEOUT
    assert second.faults == 2
    assert stale_replies_due == 1


def test_unsolicited_output_without_timeout_debt_is_still_a_stale_fault(tmp_path):
    run_sh = _agent(
        tmp_path,
        """
        print('0 0 0 3 1', flush=True)
        if turn == 1:
            time.sleep(0.03)
            print('0 0 0 0 0', flush=True)
        """,
    )
    config = _config(extra_reply_grace_s=0.0)
    with SubmissionHarness(run_sh, player_id=0, height=1, width=1, config=config) as harness:
        first = harness.request(FRAME)
        time.sleep(0.06)
        stale = harness.request(FRAME)

    assert first.action == (0, 0, 0, 3, 1)
    assert stale.action == CANONICAL_PASS
    assert stale.fault is FaultKind.STALE
    assert stale.faults == 1


def test_process_exit_forfeits_immediately_without_waiting_for_fault_limit(tmp_path):
    run_sh = _agent(tmp_path, "raise SystemExit(7)\n")
    with SubmissionHarness(run_sh, player_id=0, height=1, width=1, config=_config()) as harness:
        outcome = harness.request(FRAME)

    assert outcome.action == CANONICAL_PASS
    assert outcome.forfeited
    assert outcome.forfeit is ForfeitKind.CRASH
    assert outcome.fault is None
    assert outcome.faults == 0


def test_fault_limit_forfeits_on_threshold(tmp_path):
    run_sh = _agent(tmp_path, "print('garbage', flush=True)\n")
    config = _config(fault_limit=2)
    with SubmissionHarness(run_sh, player_id=0, height=1, width=1, config=config) as harness:
        first = harness.request(FRAME)
        second = harness.request(FRAME)
        with pytest.raises(RuntimeError, match="already forfeited"):
            harness.request(FRAME)

    assert not first.forfeited
    assert second.forfeited
    assert second.forfeit is ForfeitKind.FAULT_LIMIT
    assert second.faults == 2


def test_frame_iterator_rejects_truncation():
    from io import StringIO

    assert list(iter_observation_frames(StringIO(FRAME + FRAME), height=1)) == [FRAME, FRAME]
    with pytest.raises(ValueError, match="truncated"):
        list(iter_observation_frames(StringIO("0 1 1 1 1\n1\n1\n"), height=1))
