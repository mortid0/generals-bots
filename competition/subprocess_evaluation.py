"""Exact paired-seat competition games across the submission process boundary.

This module is the Stage 12 counterpart to the open-loop latency replay.  Each
accepted subprocess reply is legality-checked and applied to the live engine
before the next observation is produced.  The same immutable initial state is
played twice so the evaluated submission occupies both seats.
"""

from __future__ import annotations

import math
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping, Sequence

import jax.numpy as jnp

from competition.action_trace import (
    ACTION_TRACE_CONTRACT,
    ACTION_TRACE_SUMMARY_CONTRACT,
    action_trace_sha256,
    joint_action_sha256,
)
from competition import protocol
from competition.submission_fidelity import (
    CANONICAL_PASS,
    Action,
    HarnessConfig,
    SubmissionHarness,
    TurnOutcome,
)
from generals.core import game
from generals.modifiers import build_castles as BC
from generals.modifiers import deathtouch as DT


TURN_LIMIT = 1200


@dataclass(frozen=True)
class ProcessAgent:
    """One runnable submission plus a process-local environment overlay."""

    agent_id: str
    run_sh: Path
    env: Mapping[str, str] = field(default_factory=dict)
    unset_env: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if (
            type(self.agent_id) is not str
            or not self.agent_id
            or self.agent_id.strip() != self.agent_id
        ):
            raise ValueError("agent_id must be a nonempty clean string")
        run_sh = Path(self.run_sh).resolve()
        if not run_sh.is_file():
            raise FileNotFoundError(run_sh)
        object.__setattr__(self, "run_sh", run_sh)
        if not isinstance(self.env, Mapping):
            raise TypeError("agent env must be a mapping")
        normalized: dict[str, str] = {}
        for name, value in self.env.items():
            if type(name) is not str or not name or "\x00" in name or "=" in name:
                raise ValueError("agent environment names must be nonempty strings")
            if type(value) is not str or "\x00" in value:
                raise ValueError("agent environment values must be strings")
            normalized[name] = value
        object.__setattr__(self, "env", normalized)
        if type(self.unset_env) is not tuple or any(
            type(name) is not str or not name or "\x00" in name or "=" in name
            for name in self.unset_env
        ):
            raise ValueError("agent unset_env must contain valid names")


@dataclass(frozen=True)
class ProcessGameResult:
    """Auditable outcome from one exact subprocess game."""

    candidate_id: str
    opponent_id: str
    candidate_seat: int
    winner: int
    score: int
    turns: int
    terminal: bool
    dimension: tuple[int, int]
    protocol_faults: tuple[tuple[int, int, str, str], ...]
    illegal_actions: tuple[int, int]
    noncanonical_passes: tuple[int, int]
    forfeited: tuple[bool, bool]
    forfeit_kinds: tuple[str | None, str | None]
    clean_eof: tuple[bool, bool]
    reply_ms: tuple[float, ...]
    action_digests: tuple[str, ...] = ()
    peak_rss_bytes: tuple[int | None, int | None] = (None, None)
    rss_measurement_errors: tuple[str | None, str | None] = (None, None)

    @property
    def action_trace_sha256(self) -> str:
        return action_trace_sha256(self.action_digests) if self.action_digests else ""

    @property
    def passed(self) -> bool:
        return bool(
            self.turns > 0
            and not self.protocol_faults
            and self.illegal_actions == (0, 0)
            and self.noncanonical_passes == (0, 0)
            and self.forfeited == (False, False)
            and self.clean_eof == (True, True)
            and len(self.reply_ms) == 2 * self.turns
            and len(self.action_digests) == self.turns
            and all(math.isfinite(value) and value >= 0.0 for value in self.reply_ms)
        )

    def latency_summary(
        self, *, candidate_only: bool = False
    ) -> dict[str, float | int | None]:
        selected = (
            self.reply_ms[self.candidate_seat :: 2]
            if candidate_only
            else self.reply_ms
        )
        first = selected[0] if selected else None
        ordered = tuple(sorted(selected[1:] if candidate_only else selected))

        def percentile(fraction: float) -> float:
            if not ordered:
                return 0.0
            if len(ordered) == 1:
                return ordered[0]
            rank = fraction * (len(ordered) - 1)
            low = int(math.floor(rank))
            high = int(math.ceil(rank))
            weight = rank - low
            return ordered[low] * (1.0 - weight) + ordered[high] * weight

        return {
            "samples": len(selected),
            "first_reply_ms": first,
            "steady_samples": len(ordered),
            "median_ms": percentile(0.50),
            "p95_ms": percentile(0.95),
            "p99_ms": percentile(0.99),
            "maximum_ms": ordered[-1] if ordered else 0.0,
        }

    def to_dict(self) -> dict[str, object]:
        return {
            "candidate_id": self.candidate_id,
            "opponent_id": self.opponent_id,
            "candidate_seat": self.candidate_seat,
            "winner": self.winner,
            "score": self.score,
            "turns": self.turns,
            "terminal": self.terminal,
            "dimension": list(self.dimension),
            "protocol_faults": [
                {"seat": seat, "turn": turn, "kind": kind, "detail": detail}
                for seat, turn, kind, detail in self.protocol_faults
            ],
            "illegal_actions": list(self.illegal_actions),
            "noncanonical_passes": list(self.noncanonical_passes),
            "forfeited": list(self.forfeited),
            "forfeit_kinds": list(self.forfeit_kinds),
            "clean_eof": list(self.clean_eof),
            "peak_rss_bytes": list(self.peak_rss_bytes),
            "rss_measurement_errors": list(self.rss_measurement_errors),
            "latency": self.latency_summary(),
            "candidate_latency": self.latency_summary(candidate_only=True),
            "action_trace_contract": ACTION_TRACE_CONTRACT,
            "action_trace_summary_contract": ACTION_TRACE_SUMMARY_CONTRACT,
            "action_trace_sha256": self.action_trace_sha256,
            "passed": self.passed,
        }


def action_is_legal(state: game.GameState, seat: int, action: Action) -> bool:
    """Check one wire action against the authoritative active rectangle."""

    kind, row, col, direction, split = action
    if kind == 1:
        return True
    height, width = (int(value) for value in state.grid_dims)
    if not (0 <= row < height and 0 <= col < width):
        return False
    if kind == BC.BUILD:
        return bool(BC.legal_build_mask(state, seat)[row, col])
    if kind != 0 or direction not in range(4) or split not in range(2):
        return False
    dr, dc = ((-1, 0), (1, 0), (0, -1), (0, 1))[direction]
    dest_row, dest_col = row + dr, col + dc
    if not (0 <= dest_row < height and 0 <= dest_col < width):
        return False
    return bool(
        state.winner < 0
        and state.ownership[seat, row, col]
        and state.armies[row, col] > 1
        and state.passable[dest_row, dest_col]
    )


def transition(
    state: game.GameState, actions: Sequence[Action]
) -> tuple[game.GameState, game.GameInfo]:
    """Apply the frozen competition build/deathtouch composition."""

    if len(actions) != 2:
        raise ValueError("a transition requires exactly two actions")
    action_array = jnp.asarray(actions, dtype=jnp.int32)
    built_state, rewritten = BC.apply_build_actions(state, action_array)
    return DT.step(built_state, rewritten, DT.DEATHTOUCH_TURN)


def _fault(
    seat: int, turn: int, outcome: TurnOutcome
) -> tuple[int, int, str, str] | None:
    if outcome.fault is None:
        return None
    return (seat, turn, outcome.fault.value, outcome.detail)


def play_subprocess_game(
    initial_state: game.GameState,
    candidate: ProcessAgent,
    opponent: ProcessAgent,
    *,
    candidate_seat: int,
    max_turn: int = TURN_LIMIT,
    config: HarnessConfig | None = None,
) -> ProcessGameResult:
    """Play until terminal or the absolute turn horizon under arena deadlines."""

    if candidate_seat not in (0, 1):
        raise ValueError("candidate_seat must be 0 or 1")
    if type(max_turn) is not int or max_turn <= 0:
        raise ValueError("max_turn must be positive")
    if int(initial_state.time) >= max_turn:
        raise ValueError("initial state must precede max_turn")
    dimensions = tuple(int(value) for value in initial_state.grid_dims)
    if len(dimensions) != 2 or any(not 18 <= value <= 21 for value in dimensions):
        raise ValueError("competition dimensions must each lie in 18..21")
    config = config or HarnessConfig()
    by_seat = (candidate, opponent)
    if candidate_seat == 1:
        by_seat = (opponent, candidate)

    harnesses: list[SubmissionHarness] = []
    state = initial_state
    faults: list[tuple[int, int, str, str]] = []
    illegal = [0, 0]
    noncanonical = [0, 0]
    reply_ms: list[float] = []
    action_digests: list[str] = []
    turns = 0
    winner = -1
    terminal = False
    try:
        for seat, spec in enumerate(by_seat):
            harnesses.append(
                SubmissionHarness(
                    spec.run_sh,
                    player_id=seat,
                    height=dimensions[0],
                    width=dimensions[1],
                    config=config,
                    stderr=subprocess.DEVNULL,
                    env=spec.env,
                    unset_env=spec.unset_env,
                )
            )
        while int(state.time) < max_turn:
            outcomes = tuple(
                harnesses[seat].request(
                    protocol.encode_observation(
                        game.get_observation(state, seat),
                        (dimensions[0], dimensions[1]),
                    )
                )
                for seat in (0, 1)
            )
            for seat, outcome in enumerate(outcomes):
                reply_ms.append(outcome.elapsed_s * 1000.0)
                record = _fault(seat, turns, outcome)
                if record is not None:
                    faults.append(record)
                if outcome.action[0] == 1 and outcome.action != CANONICAL_PASS:
                    noncanonical[seat] += 1

            forfeited = tuple(outcome.forfeited for outcome in outcomes)
            if any(forfeited):
                if forfeited == (True, False):
                    winner = 1
                    terminal = True
                elif forfeited == (False, True):
                    winner = 0
                    terminal = True
                break

            actions: list[Action] = []
            for seat, outcome in enumerate(outcomes):
                legal = action_is_legal(state, seat, outcome.action)
                illegal[seat] += int(not legal)
                if legal and outcome.action[0] != 1:
                    actions.append(outcome.action)
                else:
                    actions.append(CANONICAL_PASS)
            action_digests.append(joint_action_sha256(actions))
            state, info = transition(state, actions)
            turns += 1
            if bool(info.is_done):
                terminal = True
                winner = int(info.winner)
                break
    finally:
        for harness in harnesses:
            harness.close()

    score = 0
    if terminal and winner >= 0:
        score = 1 if winner == candidate_seat else -1
    return ProcessGameResult(
        candidate_id=candidate.agent_id,
        opponent_id=opponent.agent_id,
        candidate_seat=candidate_seat,
        winner=winner,
        score=score,
        turns=turns,
        terminal=terminal,
        dimension=(dimensions[0], dimensions[1]),
        protocol_faults=tuple(faults),
        illegal_actions=(illegal[0], illegal[1]),
        noncanonical_passes=(noncanonical[0], noncanonical[1]),
        forfeited=(
            harnesses[0].forfeited,
            harnesses[1].forfeited,
        ),
        forfeit_kinds=tuple(
            None if harness.forfeit is None else harness.forfeit.value
            for harness in harnesses
        ),
        clean_eof=(
            harnesses[0].closed_cleanly,
            harnesses[1].closed_cleanly,
        ),
        reply_ms=tuple(reply_ms),
        action_digests=tuple(action_digests),
        peak_rss_bytes=(
            harnesses[0].peak_rss_bytes,
            harnesses[1].peak_rss_bytes,
        ),
        rss_measurement_errors=(
            harnesses[0].rss_measurement_error,
            harnesses[1].rss_measurement_error,
        ),
    )


def play_paired_subprocess_games(
    initial_state: game.GameState,
    candidate: ProcessAgent,
    opponent: ProcessAgent,
    *,
    max_turn: int = TURN_LIMIT,
    config: HarnessConfig | None = None,
) -> tuple[ProcessGameResult, ProcessGameResult]:
    """Play the same board with the candidate in seat 0 and then seat 1."""

    return tuple(
        play_subprocess_game(
            initial_state,
            candidate,
            opponent,
            candidate_seat=seat,
            max_turn=max_turn,
            config=config,
        )
        for seat in (0, 1)
    )


def to_final_evaluation_record(result: ProcessGameResult, board):
    """Convert a process result into the canonical Stage 12 C++ row."""

    from training import final_evaluation as FE

    if not isinstance(board, FE.BoardCase):
        raise TypeError("board must be a final-evaluation BoardCase")
    if result.dimension != (board.height, board.width):
        raise ValueError("process result dimensions do not match board case")
    latency = result.latency_summary(candidate_only=True)
    return FE.CppGameRecord(
        candidate_id=result.candidate_id,
        opponent_id=result.opponent_id,
        board=board,
        candidate_seat=result.candidate_seat,
        score=result.score,
        turns=result.turns,
        # A pass with nonzero ignored fields is syntactically valid, but it
        # violates the frozen exactly-one canonical action contract. Preserve
        # that failure instead of letting conversion erase the subprocess
        # verdict.
        protocol_faults=(
            len(result.protocol_faults) + sum(result.noncanonical_passes)
        ),
        illegal_actions=sum(result.illegal_actions),
        forfeited=any(result.forfeited),
        clean_eof=all(result.clean_eof),
        first_reply_ms=float(latency["first_reply_ms"] or 0.0),
        steady_p99_ms=float(latency["p99_ms"] or 0.0),
        action_digests=result.action_digests,
    )
