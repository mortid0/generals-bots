#!/usr/bin/env python3
"""Run deterministic Stage 11 closed-loop submission-fidelity evidence.

Unlike the latency benchmark's intentionally open-loop replay, every action in
this suite is applied to the live competition engine before the next
observation is produced.  The deployed C++ bot plays the tracked Python
expander on a generated competition board, then receives one funded-build
position and one deathtouch contact position.  The latter is required to match
the Python tactical oracle and finish through the real engine transition.

The build probe is observational by default because a trained policy is free
to prefer a move.  ``--require-build`` is useful with a build-preferring test
export and turns that observation into a gate.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import jax.numpy as jnp
import jax.random as jrandom
import numpy as np


REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from competition import protocol  # noqa: E402
from competition.submission_fidelity import (  # noqa: E402
    HarnessConfig,
    SubmissionHarness,
    TurnOutcome,
)
from generals.core import game  # noqa: E402
from generals.core.env import GeneralsEnv  # noqa: E402
from generals.core.grid import generate_grid  # noqa: E402
from generals.modifiers import build_castles as BC  # noqa: E402
from generals.modifiers import deathtouch as DT  # noqa: E402
from training import deployment as D  # noqa: E402
from training import memory as M  # noqa: E402
from training import tactical as T  # noqa: E402
from training import wire as W  # noqa: E402


DEFAULT_AGENT = REPO_ROOT / "competition" / "agents" / "my_bot_cpp" / "run.sh"
DEFAULT_OPPONENT = (
    REPO_ROOT / "competition" / "agents" / "expander_python" / "run.sh"
)
PASS = (1, 0, 0, 0, 0)
_PASS_ARRAY = jnp.asarray(PASS, dtype=jnp.int32)
_RUNTIME_ENV = {
    "GENBOT_RUNTIME_DEADLINE_MS": "150",
    "GENBOT_RUNTIME_ENTER_FRACTION": "0.60",
    "GENBOT_RUNTIME_RECOVERY_FRACTION": "0.45",
    "GENBOT_RUNTIME_EMA_ALPHA": "0.35",
    "GENBOT_RUNTIME_MIN_SAMPLES": "2",
    "GENBOT_RUNTIME_COOLDOWN_FRAMES": "64",
}


@dataclass(frozen=True)
class _GameRun:
    report: dict[str, object]
    final_state: game.GameState
    bot_actions: tuple[tuple[int, int, int, int, int], ...]
    opponent_actions: tuple[tuple[int, int, int, int, int], ...]


def _positive_int(raw: str) -> int:
    value = int(raw)
    if value <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return value


@contextmanager
def _temporary_environment(values: dict[str, str]):
    previous = {name: os.environ.get(name) for name in values}
    os.environ.update(values)
    try:
        yield
    finally:
        for name, prior in previous.items():
            if prior is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = prior


def _competition_initial_state(seed: int, height: int, width: int) -> game.GameState:
    """Generate one exact-size board under the competition map contract."""

    env = GeneralsEnv(mode="competition", pool_size=1)
    grid = generate_grid(
        jrandom.PRNGKey(seed),
        grid_dims=(height, width),
        pad_to=env.pad_to,
        mountain_density_range=env.mountain_density_range,
        num_castles_range=env.num_castles_range,
        min_generals_distance=env.min_generals_distance,
        max_generals_distance=env.max_generals_distance,
        castle_val_range=env.castle_val_range,
    )
    grid = BC.strip_neutral_castles(grid)[:height, :width]
    return game.create_initial_state(
        grid.astype(jnp.int32), grid_dims=(height, width)
    )


def _transition(
    state: game.GameState, actions: jnp.ndarray
) -> tuple[game.GameState, game.GameInfo]:
    """Apply the exact build-before-deathtouch competition composition."""

    built_state, rewritten = BC.apply_build_actions(state, actions)
    return DT.step(built_state, rewritten, DT.DEATHTOUCH_TURN)


def action_is_legal(
    state: game.GameState,
    player: int,
    action: tuple[int, int, int, int, int],
) -> bool:
    """Check the protocol action against the authoritative live state."""

    kind, row, col, direction, split = action
    if kind == 1:
        return True

    height, width = (int(value) for value in state.armies.shape)
    if not (0 <= row < height and 0 <= col < width):
        return False
    if kind == BC.BUILD:
        return bool(BC.legal_build_mask(state, player)[row, col])
    if kind != 0 or direction not in range(4) or split not in range(2):
        return False

    dr, dc = ((-1, 0), (1, 0), (0, -1), (0, 1))[direction]
    dest_row, dest_col = row + dr, col + dc
    if not (0 <= dest_row < height and 0 <= dest_col < width):
        return False
    return bool(
        state.winner < 0
        and state.ownership[player, row, col]
        and state.armies[row, col] > 1
        and state.passable[dest_row, dest_col]
    )


def _engine_action(
    state: game.GameState,
    player: int,
    action: tuple[int, int, int, int, int],
) -> tuple[int, int, int, int, int]:
    """Canonicalize passes and fail illegal replies closed before JAX indexing."""

    if not action_is_legal(state, player, action) or action[0] == 1:
        return PASS
    return action


def _board_state_equal(left: game.GameState, right: game.GameState) -> bool:
    """Compare action-sensitive state, deliberately excluding the turn clock."""

    fields = ("armies", "ownership", "ownership_neutral", "castles", "winner")
    return all(
        np.array_equal(np.asarray(getattr(left, name)), np.asarray(getattr(right, name)))
        for name in fields
    )


def _fault_record(turn: int, outcome: TurnOutcome) -> dict[str, object] | None:
    if outcome.fault is None:
        return None
    return {
        "turn": turn,
        "kind": outcome.fault.value,
        "detail": outcome.detail,
    }


def _player_report(
    outcomes: list[TurnOutcome],
    faults: list[dict[str, object]],
    illegal_actions: int,
    actions: list[tuple[int, int, int, int, int]],
) -> dict[str, object]:
    counts = {"move": 0, "build": 0, "pass": 0}
    noncanonical_passes = 0
    for action in actions:
        name = {0: "move", 1: "pass", 2: "build"}.get(action[0])
        if name is not None:
            counts[name] += 1
        if action[0] == 1 and action != PASS:
            noncanonical_passes += 1
    last = outcomes[-1] if outcomes else None
    return {
        "protocol_faults": faults,
        "forfeited": bool(last is not None and last.forfeited),
        "forfeit": (
            None
            if last is None or last.forfeit is None
            else last.forfeit.value
        ),
        "illegal_actions": illegal_actions,
        "noncanonical_passes": noncanonical_passes,
        "action_counts": counts,
        "maximum_reply_ms": (
            None
            if not outcomes
            else max(outcome.elapsed_s for outcome in outcomes) * 1000.0
        ),
    }


def _play_game(
    state: game.GameState,
    *,
    bot_run_sh: Path,
    opponent_run_sh: Path,
    turns: int,
) -> _GameRun:
    """Drive both subprocesses and feed their actions back into the engine."""

    height, width = (int(value) for value in state.armies.shape)
    config = HarnessConfig(
        first_deadline_s=10.0,
        later_deadline_s=0.150,
        fault_limit=50,
        extra_reply_grace_s=0.0,
    )
    bot_outcomes: list[TurnOutcome] = []
    opponent_outcomes: list[TurnOutcome] = []
    bot_faults: list[dict[str, object]] = []
    opponent_faults: list[dict[str, object]] = []
    bot_actions: list[tuple[int, int, int, int, int]] = []
    opponent_actions: list[tuple[int, int, int, int, int]] = []
    bot_illegal = 0
    opponent_illegal = 0
    bot_effect_frames = 0
    turns_completed = 0

    with SubmissionHarness(
        bot_run_sh,
        player_id=0,
        height=height,
        width=width,
        config=config,
        stderr=subprocess.DEVNULL,
    ) as bot, SubmissionHarness(
        opponent_run_sh,
        player_id=1,
        height=height,
        width=width,
        config=config,
        stderr=subprocess.DEVNULL,
    ) as opponent:
        for turn_index in range(turns):
            bot_observation = game.get_observation(state, 0)
            opponent_observation = game.get_observation(state, 1)
            bot_outcome = bot.request(protocol.encode_observation(bot_observation))
            opponent_outcome = opponent.request(
                protocol.encode_observation(opponent_observation)
            )
            bot_outcomes.append(bot_outcome)
            opponent_outcomes.append(opponent_outcome)
            bot_actions.append(bot_outcome.action)
            opponent_actions.append(opponent_outcome.action)
            if (record := _fault_record(turn_index, bot_outcome)) is not None:
                bot_faults.append(record)
            if (record := _fault_record(turn_index, opponent_outcome)) is not None:
                opponent_faults.append(record)

            if bot_outcome.forfeited or opponent_outcome.forfeited:
                break

            bot_legal = action_is_legal(state, 0, bot_outcome.action)
            opponent_legal = action_is_legal(state, 1, opponent_outcome.action)
            bot_illegal += int(not bot_legal)
            opponent_illegal += int(not opponent_legal)
            bot_action = _engine_action(state, 0, bot_outcome.action)
            opponent_action = _engine_action(state, 1, opponent_outcome.action)
            actions = jnp.asarray(
                (bot_action, opponent_action), dtype=jnp.int32
            )

            if bot_action[0] != 1:
                counterfactual, _ = _transition(
                    state,
                    jnp.asarray((PASS, opponent_action), dtype=jnp.int32),
                )
            else:
                counterfactual = None
            next_state, info = _transition(state, actions)
            if counterfactual is not None and not _board_state_equal(
                next_state, counterfactual
            ):
                bot_effect_frames += 1
            state = next_state
            turns_completed += 1
            if bool(info.is_done):
                break

    bot_report = _player_report(
        bot_outcomes, bot_faults, bot_illegal, bot_actions
    )
    opponent_report = _player_report(
        opponent_outcomes,
        opponent_faults,
        opponent_illegal,
        opponent_actions,
    )
    passed = bool(
        turns_completed > 0
        and not bot_report["protocol_faults"]
        and not opponent_report["protocol_faults"]
        and not bot_report["forfeited"]
        and not opponent_report["forfeited"]
        and bot_illegal == 0
        and opponent_illegal == 0
    )
    return _GameRun(
        report={
            "turns_requested": turns,
            "turns_completed": turns_completed,
            "winner": int(state.winner),
            "bot_effect_frames": bot_effect_frames,
            "bot": bot_report,
            "opponent": opponent_report,
            "passed": passed,
        },
        final_state=state,
        bot_actions=tuple(bot_actions),
        opponent_actions=tuple(opponent_actions),
    )


def _open_state(height: int, width: int, *, time: int) -> game.GameState:
    grid = jnp.zeros((height, width), dtype=jnp.int32)
    grid = grid.at[2, 2].set(1).at[height - 3, width - 3].set(2)
    return game.create_initial_state(
        grid, grid_dims=(height, width)
    )._replace(time=jnp.int32(time))


def _give(
    state: game.GameState,
    player: int,
    row: int,
    col: int,
    army: int,
) -> game.GameState:
    return state._replace(
        armies=state.armies.at[row, col].set(army),
        ownership=state.ownership.at[player, row, col].set(True),
        ownership_neutral=state.ownership_neutral.at[row, col].set(False),
    )


def _build_probe_state(height: int, width: int) -> tuple[game.GameState, tuple[int, int]]:
    state = _open_state(height, width, time=100)
    site = (height // 2, width // 2)
    state = _give(state, 0, *site, 100)
    return state, site


def _contact_probe_state(height: int, width: int) -> game.GameState:
    grid = jnp.zeros((height, width), dtype=jnp.int32)
    grid = grid.at[2, 2].set(1).at[2, 4].set(2)
    state = game.create_initial_state(
        grid, grid_dims=(height, width)
    )._replace(time=jnp.int32(T.DEATHTOUCH_TURN))
    state = _give(state, 0, 2, 2, 3)
    state = _give(state, 0, 2, 3, 7)
    state = _give(state, 1, 2, 4, 500)
    return state


def run_suite(
    bot_run_sh: Path,
    weights: Path,
    *,
    opponent_run_sh: Path = DEFAULT_OPPONENT,
    seed: int = 32,
    height: int = 18,
    width: int = 21,
    turns: int = 250,
    ensemble: int = 8,
    require_build: bool = False,
) -> dict[str, object]:
    """Run generated-match, build, and tactical closed-loop scenarios."""

    if ensemble not in (1, 2, 4, 8):
        raise ValueError("ensemble must be one of 1, 2, 4, or 8")
    if not (18 <= height <= 21 and 18 <= width <= 21):
        raise ValueError("competition dimensions must each lie in 18..21")
    for path in (bot_run_sh, opponent_run_sh, weights):
        if not Path(path).is_file():
            raise FileNotFoundError(path)

    environment = {
        "GENBOT_ACTOR_WEIGHTS": str(Path(weights).resolve()),
        "GENBOT_D4_ENSEMBLE": str(ensemble),
        **_RUNTIME_ENV,
    }
    with _temporary_environment(environment):
        league = _play_game(
            _competition_initial_state(seed, height, width),
            bot_run_sh=bot_run_sh,
            opponent_run_sh=opponent_run_sh,
            turns=turns,
        )

        build_state, build_site = _build_probe_state(height, width)
        build = _play_game(
            build_state,
            bot_run_sh=bot_run_sh,
            opponent_run_sh=opponent_run_sh,
            turns=1,
        )
        build_action = build.bot_actions[0] if build.bot_actions else PASS
        built = bool(
            build_action[0] == BC.BUILD
            and tuple(build_action[1:3]) == build_site
            and build.final_state.castles[build_site]
        )

        contact_state = _contact_probe_state(height, width)
        contact_observation = game.get_observation(contact_state, 0)
        contact_frame = W.encode_wire(contact_observation)
        contact_memory = M.init_from_frame(contact_frame)
        oracle = D.resolve_wire_tactical_action(
            contact_frame, contact_memory, 0, _PASS_ARRAY
        )
        expected_action = tuple(int(value) for value in np.asarray(oracle.action))
        contact = _play_game(
            contact_state,
            bot_run_sh=bot_run_sh,
            opponent_run_sh=opponent_run_sh,
            turns=1,
        )
        contact_action = contact.bot_actions[0] if contact.bot_actions else PASS
        action_matches_oracle = contact_action == expected_action
        contact_won = int(contact.final_state.winner) == 0

    league_complete = bool(
        league.report["turns_completed"] == turns
        or int(league.report["winner"]) >= 0
    )
    league_passed = bool(
        league.report["passed"]
        and league_complete
        and int(league.report["bot_effect_frames"]) > 0
    )
    build_passed = bool(build.report["passed"] and (built or not require_build))
    contact_passed = bool(
        contact.report["passed"]
        and bool(oracle.engaged)
        and int(oracle.worst_outcome) == T.WIN
        and action_matches_oracle
        and contact_won
    )
    return {
        "schema": "stage11-closed-loop-v1",
        "ruleset": {
            "build_castles": True,
            "deathtouch_turn": T.DEATHTOUCH_TURN,
            "first_deadline_ms": 10_000,
            "later_deadline_ms": 150,
            "fault_limit": 50,
        },
        "league": {**league.report, "passed": league_passed},
        "build_probe": {
            **build.report,
            "eligible_site": list(build_site),
            "bot_action": list(build_action),
            "built": built,
            "required": require_build,
            "passed": build_passed,
        },
        "deathtouch_probe": {
            **contact.report,
            "python_oracle_engaged": bool(oracle.engaged),
            "python_oracle_worst_outcome": int(oracle.worst_outcome),
            "expected_action": list(expected_action),
            "bot_action": list(contact_action),
            "action_matches_oracle": action_matches_oracle,
            "won": contact_won,
            "passed": contact_passed,
        },
        "passed": bool(league_passed and build_passed and contact_passed),
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agent", type=Path, default=DEFAULT_AGENT)
    parser.add_argument("--opponent", type=Path, default=DEFAULT_OPPONENT)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=32)
    parser.add_argument("--height", type=_positive_int, default=18)
    parser.add_argument("--width", type=_positive_int, default=21)
    parser.add_argument("--turns", type=_positive_int, default=250)
    parser.add_argument("--ensemble", type=int, choices=(1, 2, 4, 8), default=8)
    parser.add_argument("--require-build", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        report = run_suite(
            args.agent,
            args.weights,
            opponent_run_sh=args.opponent,
            seed=args.seed,
            height=args.height,
            width=args.width,
            turns=args.turns,
            ensemble=args.ensemble,
            require_build=args.require_build,
        )
    except (OSError, RuntimeError, ValueError) as error:
        print(f"stage11_closed_loop: {error}", file=sys.stderr)
        return 2
    print(json.dumps(report, allow_nan=False, separators=(",", ":"), sort_keys=True))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
