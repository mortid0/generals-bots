"""Strict long-lived protocol stress for the random-weight LG-45 C++ actor."""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from competition.submission_fidelity import HarnessConfig, SubmissionHarness


BOARD = 21
PASS = (1, 0, 0, 0, 0)


@dataclass(frozen=True)
class Frame:
    turn: int
    types: tuple[tuple[int, ...], ...]
    owners: tuple[tuple[int, ...], ...]
    armies: tuple[tuple[int, ...], ...]

    def wire(self) -> str:
        my_land = sum(value == 1 for row in self.owners for value in row)
        opp_land = sum(value == 2 for row in self.owners for value in row)
        my_army = sum(
            self.armies[row][col]
            for row in range(BOARD)
            for col in range(BOARD)
            if self.owners[row][col] == 1
        )
        opp_army = sum(
            self.armies[row][col]
            for row in range(BOARD)
            for col in range(BOARD)
            if self.owners[row][col] == 2
        )
        lines = [
            f"{self.turn} {my_land} {my_army} {opp_land} {opp_army}"
        ]
        for grid in (self.types, self.owners, self.armies):
            lines.extend(" ".join(map(str, row)) for row in grid)
        return "\n".join(lines) + "\n"

    def action_is_legal(self, action: tuple[int, int, int, int, int]) -> bool:
        kind, row, col, direction, split = action
        if kind == 1:
            return True
        if not (0 <= row < BOARD and 0 <= col < BOARD):
            return False
        if kind == 2:
            if self.owners[row][col] != 1 or self.types[row][col] != 1:
                return False
            cost = 35
            for rr in range(max(0, row - 6), min(BOARD, row + 7)):
                for cc in range(max(0, col - 6), min(BOARD, col + 7)):
                    if self.owners[rr][cc] == 1 and self.types[rr][cc] in (3, 4):
                        cost += max(0, 14 - 2 * (abs(rr - row) + abs(cc - col)))
            return self.armies[row][col] >= cost
        if kind != 0 or direction not in range(4) or split not in range(2):
            return False
        if self.owners[row][col] != 1 or self.armies[row][col] < 2:
            return False
        if split == 1 and self.armies[row][col] <= 2:
            return False
        dr = (-1, 1, 0, 0)
        dc = (0, 0, -1, 1)
        rr, cc = row + dr[direction], col + dc[direction]
        return (
            0 <= rr < BOARD
            and 0 <= cc < BOARD
            and self.types[rr][cc] != 2
        )


def make_frame(turn: int, *, tactical: bool = False) -> Frame:
    types = [[0] * BOARD for _ in range(BOARD)]
    owners = [[0] * BOARD for _ in range(BOARD)]
    armies = [[0] * BOARD for _ in range(BOARD)]
    radius = 4 if turn < 50 else 11 if turn < 600 else 20
    for row in range(BOARD):
        for col in range(BOARD):
            mountain = (row * 7 + col * 11) % 41 == 0 and (row, col) != (2, 2)
            visible = turn == 0 or row + col <= radius or (
                turn >= 400 and row >= 11 and col >= 9
            )
            if mountain:
                types[row][col] = 2
            elif visible:
                types[row][col] = 1
                if row < min(18, 3 + turn // 130):
                    owners[row][col] = 1
                    armies[row][col] = 2 + (row * 13 + col * 17 + turn // 10) % 97
                elif turn >= 300 and row > 15:
                    owners[row][col] = 2
                    armies[row][col] = 2 + (row * 19 + col * 5 + turn // 7) % 97
    types[2][2], owners[2][2], armies[2][2] = 4, 1, max(2, 15 + turn // 25)
    if turn >= 700:
        types[18][18], owners[18][18], armies[18][18] = 4, 2, 25 + turn // 40
    if tactical:
        # Both players can touch the opposing general on the same >=800 turn.
        # This forces the retained resolver's mutual-deathtouch branch.
        types[2][2] = 1
        types[18][18] = 1
        for row, col in ((10, 9), (10, 10), (10, 11), (10, 12)):
            types[row][col] = 1
        types[10][10], owners[10][10], armies[10][10] = 4, 1, 20
        types[10][12], owners[10][12], armies[10][12] = 4, 2, 20
        owners[10][11], armies[10][11] = 1, 8
        owners[10][9], armies[10][9] = 2, 8
    return Frame(
        turn,
        tuple(map(tuple, types)),
        tuple(map(tuple, owners)),
        tuple(map(tuple, armies)),
    )


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    return ordered[max(0, math.ceil(fraction * len(ordered)) - 1)]


def proc_memory(pid: int) -> dict[str, int]:
    result: dict[str, int] = {}
    for line in Path(f"/proc/{pid}/status").read_text().splitlines():
        name, _, tail = line.partition(":")
        if name in {"VmRSS", "VmHWM"}:
            result[name.lower() + "_bytes"] = int(tail.split()[0]) * 1024
    return result


def summarize(values: list[float]) -> dict[str, float | int]:
    return {
        "n": len(values),
        "p50_ms": percentile(values, 0.50),
        "p95_ms": percentile(values, 0.95),
        "p99_ms": percentile(values, 0.99),
        "max_ms": max(values),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--run-sh",
        type=Path,
        default=Path("competition/agents/lg45_cpp/run.sh"),
    )
    parser.add_argument("--exit", type=int, choices=(7, 9, 11), default=7)
    parser.add_argument(
        "--kernel", choices=("auto", "avx512", "avx2", "scalar"), default="auto"
    )
    parser.add_argument("--turns", type=int, default=1200)
    parser.add_argument("--tactical-turn800", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.turns <= 1200:
        parser.error("--turns must be in 1..1200")

    stages: dict[str, list[float]] = {
        "opening_steady": [],
        "mid": [],
        "turn800": [],
        "end": [],
    }
    checkpoints: dict[int, float] = {}
    memory: dict[int, dict[str, int]] = {}
    illegal = 0
    config = HarnessConfig(
        first_deadline_s=10.0,
        later_deadline_s=0.150,
        extra_reply_grace_s=0.0,
    )
    harness = SubmissionHarness(
        args.run_sh,
        player_id=0,
        height=BOARD,
        width=BOARD,
        config=config,
        env={"LG45_EXIT": str(args.exit), "LG45_KERNEL": args.kernel},
    )
    with harness:
        for request_index in range(args.turns):
            turn = request_index
            tactical = args.tactical_turn800 and request_index > 0
            if tactical:
                turn = 800 + (request_index - 1) % 51
            frame = make_frame(turn, tactical=tactical)
            outcome = harness.request(frame.wire())
            if outcome.fault is not None or outcome.forfeited:
                break
            illegal += not frame.action_is_legal(outcome.action)
            elapsed = outcome.elapsed_s * 1000.0
            if 1 <= turn < 50:
                stages["opening_steady"].append(elapsed)
            if 350 <= turn < 450:
                stages["mid"].append(elapsed)
            if 795 <= turn <= 850:
                stages["turn800"].append(elapsed)
            if 1100 <= turn < 1200:
                stages["end"].append(elapsed)
            if turn in {0, 1, 49, 400, 795, 800, 850, 1199}:
                checkpoints[turn] = elapsed
                memory[turn] = proc_memory(harness.process.pid)

    payload = {
        "format": "generals-bots.lg45-protocol-stress",
        "version": 1,
        "exit_blocks": args.exit,
        "kernel": args.kernel,
        "tactical_turn800": args.tactical_turn800,
        "requested_turns": args.turns,
        "answered_turns": harness.turns,
        "faults": harness.faults,
        "forfeited": harness.forfeited,
        "illegal_actions": illegal,
        "first_response_ms": checkpoints.get(0),
        "checkpoints_ms": checkpoints,
        "stages": {name: summarize(values) for name, values in stages.items() if values},
        "memory_checkpoints": memory,
        "peak_rss_bytes": harness.peak_rss_bytes,
        "rss_measurement_error": harness.rss_measurement_error,
        "clean_eof": harness.exit_code == 0 and not harness.trailing_stdout,
    }
    print(json.dumps(payload, sort_keys=True))
    return int(
        harness.faults != 0
        or harness.forfeited
        or illegal != 0
        or harness.turns != args.turns
        or not payload["clean_eof"]
    )


if __name__ == "__main__":
    raise SystemExit(main())
