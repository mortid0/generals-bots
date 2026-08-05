"""Deterministic tests for the Stage 11 C++ runtime fail-safes."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
CPP_SOURCE = ROOT / "competition" / "agents" / "my_bot_cpp"
ACTION_LINE = re.compile(r"-?\d+ -?\d+ -?\d+ -?\d+ -?\d+")


@dataclass(frozen=True)
class RuntimeBuild:
    directory: Path
    agent: Path
    guard_harness: Path


def _copy_cpp_tree(destination: Path) -> None:
    destination.mkdir()
    for source in CPP_SOURCE.iterdir():
        if source.suffix in {".cpp", ".hpp", ".sh"}:
            shutil.copy2(source, destination / source.name)


def _compile(directory: Path, output: str, source: str) -> Path:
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
            output,
            source,
        ),
        cwd=directory,
        text=True,
        capture_output=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stderr == ""
    return directory / output


@pytest.fixture(scope="module")
def runtime_build(tmp_path_factory) -> RuntimeBuild:
    directory = tmp_path_factory.mktemp("stage11-runtime") / "my_bot_cpp"
    _copy_cpp_tree(directory)
    agent = _compile(directory, "agent", "main.cpp")

    harness_source = directory / "runtime_guard_harness.cpp"
    harness_source.write_text(
        r'''
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <vector>

#include "agent.hpp"

struct FakeClock {
  using TimePoint = std::chrono::steady_clock::time_point;
  std::vector<int> frame_milliseconds{60, 60, 1, 1, 20, 10};
  TimePoint current{};
  std::size_t frame = 0;
  bool starting = true;

  TimePoint now() {
    if (starting) {
      starting = false;
      return current;
    }
    current += std::chrono::milliseconds(frame_milliseconds.at(frame));
    ++frame;
    starting = true;
    return current;
  }
};

int main() {
  genbot::RuntimeBudgetConfig config;
  config.deadline_ms = 100.0;
  config.enter_fraction = 0.50;
  config.recovery_fraction = 0.25;
  config.ema_alpha = 1.0;
  config.minimum_full_samples = 2;
  config.cooldown_frames = 2;

  auto fake = std::make_shared<FakeClock>();
  genbot::Agent agent(
      0, 2, 3, "/definitely/not/a/weight/file", config,
      [fake] { return fake->now(); });
  std::cout << "ENSEMBLE " << agent.ensemble_size() << '\n';

  genbot::Observation frame;
  frame.player_id = 0;
  frame.height = 2;
  frame.width = 3;
  frame.turn = 850;
  frame.my_land = 2;
  frame.my_army = 25;
  frame.opp_land = 1;
  frame.opp_army = 1;
  frame.type_grid = {genbot::kTypeGeneral, genbot::kTypePlain,
                     genbot::kTypeGeneral, genbot::kTypePlain,
                     genbot::kTypePlain, genbot::kTypePlain};
  frame.owner_grid = {genbot::kOwnerMe, genbot::kOwnerMe,
                      genbot::kOwnerOpp, genbot::kOwnerNeutral,
                      genbot::kOwnerNeutral, genbot::kOwnerNeutral};
  frame.army_grid = {5, 20, 1, 0, 0, 0};

  for (int index = 0; index < 6; ++index) {
    const genbot::Evaluation result = agent.evaluate(frame);
    std::cout << index << ' ' << result.budget_bypassed << ' '
              << result.budget_recovery_probe << ' '
              << result.budget_guard_active << ' '
              << result.tactical.engaged << ' ' << result.elapsed_ms << ' '
              << result.final_action.kind << ' ' << result.final_action.row
              << ' ' << result.final_action.col << ' '
              << result.final_action.direction << ' '
              << result.final_action.split << '\n';
  }
  std::cout << "CLOCK_FRAMES " << fake->frame << '\n';
  return 0;
}
'''.lstrip(),
        encoding="utf-8",
    )
    guard_harness = _compile(
        directory, "runtime_guard_harness", harness_source.name
    )
    return RuntimeBuild(directory, agent, guard_harness)


def _frame(turn: int = 0) -> str:
    return "\n".join(
        (
            f"{turn} 1 9 0 0",
            "4 1",
            "1 1",
            "1 0",
            "0 0",
            "9 0",
            "0 0",
        )
    )


def _broken_grid_line(line_index: int, replacement: str) -> str:
    lines = _frame().splitlines()
    lines[line_index] = replacement
    return "\n".join(lines)


def _run_agent(agent: Path, body: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        (str(agent),),
        input="0 2 2\n" + body,
        cwd=agent.parent,
        text=True,
        capture_output=True,
        timeout=20,
        check=False,
    )


def _assert_guard_frame_action_is_legal(fields: list[str]) -> None:
    kind, row, col, direction, split = (int(value) for value in fields)
    if kind == 1:
        assert (kind, row, col, direction, split) == (1, 0, 0, 0, 0)
        return
    assert kind == 0
    assert (row, col) in {(0, 0), (0, 1)}
    assert direction in range(4)
    assert split in range(2)
    delta_row = (-1, 1, 0, 0)[direction]
    delta_col = (0, 0, -1, 1)[direction]
    assert 0 <= row + delta_row < 2
    assert 0 <= col + delta_col < 3


@pytest.mark.parametrize(
    "broken_frame",
    (
        lambda: "bad scalar line\n" + "\n".join(_frame().splitlines()[1:]),
        lambda: _broken_grid_line(1, "4 broken"),
        lambda: _broken_grid_line(3, "7 0"),
        lambda: _broken_grid_line(5, "-1 0"),
    ),
    ids=("scalar", "type-grid", "owner-grid", "army-grid"),
)
def test_malformed_frame_emits_pass_and_recovers(
    runtime_build: RuntimeBuild, broken_frame
):
    result = _run_agent(
        runtime_build.agent, broken_frame() + "\n" + _frame(turn=1) + "\n"
    )
    assert result.returncode == 0, result.stderr
    lines = result.stdout.splitlines()
    assert len(lines) == 2
    assert lines[0] == "1 0 0 0 0"
    assert all(ACTION_LINE.fullmatch(line) for line in lines)
    assert "malformed or incomplete observation frame" in result.stderr
    assert "[genbot]" not in result.stdout


def test_incomplete_frame_emits_one_pass_then_exits_cleanly(
    runtime_build: RuntimeBuild,
):
    result = _run_agent(runtime_build.agent, "0 1 9 0 0\n4 1\n")
    assert result.returncode == 0
    assert result.stdout == "1 0 0 0 0\n"
    assert "incomplete observation frame" in result.stderr


def test_runtime_guard_transitions_and_recovers_without_sleep(
    runtime_build: RuntimeBuild,
):
    result = subprocess.run(
        (str(runtime_build.guard_harness),),
        cwd=runtime_build.directory,
        text=True,
        capture_output=True,
        timeout=20,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    lines = result.stdout.splitlines()
    assert lines[0] == "ENSEMBLE 8"
    rows = [line.split() for line in lines[1:7]]
    assert [row[1] for row in rows] == ["0", "0", "1", "1", "0", "0"]
    assert [row[2] for row in rows] == ["0", "0", "0", "0", "1", "0"]
    assert [row[3] for row in rows] == ["0", "1", "1", "1", "0", "0"]
    # The guard skips only model inference. Forced tactical finishes remain
    # active even on the two cheap heuristic-bypass frames.
    assert [row[4] for row in rows] == ["1", "1", "1", "1", "1", "1"]
    assert [float(row[5]) for row in rows] == [
        60.0,
        60.0,
        1.0,
        1.0,
        20.0,
        10.0,
    ]
    for row in rows:
        _assert_guard_frame_action_is_legal(row[6:11])
    assert lines[7] == "CLOCK_FRAMES 6"


@pytest.mark.parametrize(
    ("configured", "expected"),
    (
        ("1", 1),
        ("2", 2),
        ("4", 4),
        ("8", 8),
        ("3", 8),
        ("0", 8),
        ("eight", 8),
    ),
)
def test_d4_ensemble_environment_accepts_only_supported_counts(
    runtime_build: RuntimeBuild, configured: str, expected: int
):
    environment = os.environ.copy()
    environment["GENBOT_D4_ENSEMBLE"] = configured
    result = subprocess.run(
        (str(runtime_build.guard_harness),),
        cwd=runtime_build.directory,
        env=environment,
        text=True,
        capture_output=True,
        timeout=20,
        check=False,
    )
    assert result.returncode == 0
    assert result.stdout.splitlines()[0] == f"ENSEMBLE {expected}"
    assert "[genbot]" not in result.stdout
    if configured not in {"1", "2", "4", "8"}:
        assert "must be 1, 2, 4, or 8" in result.stderr


def test_launcher_builds_missing_agent_then_executes(tmp_path: Path):
    directory = tmp_path / "my_bot_cpp"
    _copy_cpp_tree(directory)
    agent = directory / "agent"
    assert not agent.exists()

    result = subprocess.run(
        ("./run.sh",),
        input="0 2 2\n",
        cwd=directory,
        text=True,
        capture_output=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert agent.is_file()
    assert os.access(agent, os.X_OK)
    assert result.stdout == ""
    assert "[genbot]" not in result.stdout
