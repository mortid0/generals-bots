"""Exact competition transition adapter for bounded counterfactual search.

This module is intentionally separate from the NumPy-only publisher workers.
It binds the oracle's finite-game callback to the same build-before-moves,
deathtouch-wrapped, deterministic simultaneous-action resolution used by the
competition environment, but never invokes environment auto-reset.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jax.numpy as jnp
import numpy as np

from generals.core import game
from generals.modifiers import build_castles
from generals.modifiers import deathtouch
from training.lg45 import corpus_format as CF


FORMAT = "lg45-exact-competition-continuation-game"
VERSION = 1
DEATHTOUCH_TURN = 800
PASS_ACTION = np.asarray([1, 0, 0, 0, 0], dtype=np.int32)


class ExactGameContractError(ValueError):
    """A state or action cannot be passed to the exact competition adapter."""


@dataclass(frozen=True)
class CompetitionContinuationState:
    """Game state plus terminal-draw status absent from ``GameState.winner``."""

    state: game.GameState
    terminal: bool
    terminal_winner: int


def _source_descriptor() -> dict[str, str]:
    root = Path(__file__).resolve().parents[2]
    files = (
        "generals/core/game.py",
        "generals/core/observation.py",
        "generals/modifiers/build_castles.py",
        "generals/modifiers/deathtouch.py",
        "training/lg45/corpus_v2_generals_oracle.py",
    )
    return {name: CF.file_sha256(root / name) for name in files}


def exact_game_manifest() -> dict[str, Any]:
    descriptor = {
        "action_encoding": "[kind,row,column,direction,split] int32",
        "build_castles": True,
        "build_phase": "both builds before deterministic move resolution",
        "deathtouch_turn": DEATHTOUCH_TURN,
        "format": FORMAT,
        "no_auto_reset": True,
        "observation": "generals.core.game.get_observation fog-of-war",
        "simultaneous_choice": True,
        "source_sha256": _source_descriptor(),
        "terminal_draw": "deathtouch GameInfo.is_done=true,winner=-1",
        "version": VERSION,
    }
    return {
        **descriptor,
        "manifest_sha256": CF.sha256_bytes(CF.canonical_json(descriptor)),
    }


def _as_bool(value: Any) -> bool:
    return bool(np.asarray(value).item())


def _as_int(value: Any) -> int:
    return int(np.asarray(value).item())


def continuation_state(
    *,
    armies: Any,
    ownership: Any,
    castles: Any,
    mountains: Any,
    general_positions: Any,
    grid_dims: Any,
    time: int,
    winner: int = -1,
    pool_idx: int = 0,
    terminal: bool | None = None,
) -> CompetitionContinuationState:
    """Build and validate an exact no-reset continuation state from truth arrays."""

    army = np.asarray(armies)
    own = np.asarray(ownership)
    castle = np.asarray(castles)
    mountain = np.asarray(mountains)
    positions = np.asarray(general_positions)
    dims = np.asarray(grid_dims)
    if army.ndim != 2 or army.dtype.kind not in "iu":
        raise ExactGameContractError("armies must be a two-dimensional integer array")
    height, width = army.shape
    if own.shape != (2, height, width) or own.dtype != np.dtype(bool):
        raise ExactGameContractError("ownership must use bool shape (2,H,W)")
    if castle.shape != (height, width) or castle.dtype != np.dtype(bool):
        raise ExactGameContractError("castles must use bool shape (H,W)")
    if mountain.shape != (height, width) or mountain.dtype != np.dtype(bool):
        raise ExactGameContractError("mountains must use bool shape (H,W)")
    if positions.shape != (2, 2) or positions.dtype.kind not in "iu":
        raise ExactGameContractError("general_positions must use integer shape (2,2)")
    if dims.shape != (2,) or dims.dtype.kind not in "iu":
        raise ExactGameContractError("grid_dims must use integer shape (2,)")
    active_height, active_width = (int(x) for x in dims)
    if not (1 <= active_height <= height and 1 <= active_width <= width):
        raise ExactGameContractError("grid_dims leave the state canvas")
    if type(time) is not int or time < 0:
        raise ExactGameContractError("time must be a nonnegative integer")
    if type(winner) is not int or winner not in (-1, 0, 1):
        raise ExactGameContractError("winner must be -1, zero, or one")
    if type(pool_idx) is not int or pool_idx < 0:
        raise ExactGameContractError("pool_idx must be a nonnegative integer")
    if terminal is None:
        terminal = winner >= 0
    if type(terminal) is not bool or (winner >= 0 and not terminal):
        raise ExactGameContractError("winner and terminal status disagree")
    if np.any(own[0] & own[1]):
        raise ExactGameContractError("players cannot jointly own a cell")
    active = np.zeros((height, width), dtype=bool)
    active[:active_height, :active_width] = True
    passable = active & ~mountain
    if np.any(own & ~passable[None, ...]) or np.any(castle & ~passable):
        raise ExactGameContractError("owned/castle cells must be active and passable")
    generals = np.zeros((height, width), dtype=bool)
    for seat, (row, column) in enumerate(positions):
        row, column = int(row), int(column)
        if not (0 <= row < active_height and 0 <= column < active_width):
            raise ExactGameContractError("general position leaves the active board")
        if not passable[row, column] or not own[seat, row, column]:
            raise ExactGameContractError("each general must occupy its owner's land")
        generals[row, column] = True
    if np.any(castle & generals):
        raise ExactGameContractError("a cell cannot be both a castle and general")
    neutral = passable & ~np.any(own, axis=0)
    state = game.GameState(
        armies=jnp.asarray(army, dtype=jnp.int32),
        ownership=jnp.asarray(own, dtype=jnp.bool_),
        ownership_neutral=jnp.asarray(neutral, dtype=jnp.bool_),
        generals=jnp.asarray(generals, dtype=jnp.bool_),
        castles=jnp.asarray(castle, dtype=jnp.bool_),
        mountains=jnp.asarray(mountain, dtype=jnp.bool_),
        passable=jnp.asarray(passable, dtype=jnp.bool_),
        general_positions=jnp.asarray(positions, dtype=jnp.int32),
        grid_dims=jnp.asarray(dims, dtype=jnp.int32),
        time=jnp.int32(time),
        winner=jnp.int32(winner),
        pool_idx=jnp.int32(pool_idx),
    )
    return CompetitionContinuationState(
        state=state,
        terminal=terminal,
        terminal_winner=winner,
    )


class ExactCompetitionContinuationGame:
    """Public-information game callback backed by exact competition rules."""

    def __init__(self) -> None:
        self._manifest = exact_game_manifest()
        self._game_id = (
            f"lg45-exact-competition-game-v1:{self._manifest['manifest_sha256']}"
        )

    @property
    def game_id(self) -> str:
        return self._game_id

    def manifest(self) -> dict[str, Any]:
        return {
            **self._manifest,
            "source_sha256": dict(self._manifest["source_sha256"]),
        }

    def _require_state(self, value: Any) -> CompetitionContinuationState:
        if not isinstance(value, CompetitionContinuationState):
            raise ExactGameContractError(
                "exact game requires CompetitionContinuationState"
            )
        return value

    def public_observation(
        self, state: CompetitionContinuationState, seat: int
    ) -> tuple[np.ndarray, ...]:
        current = self._require_state(state)
        if seat not in (0, 1):
            raise ExactGameContractError("seat must be zero or one")
        observation = game.get_observation(current.state, seat)
        return tuple(
            np.ascontiguousarray(np.asarray(value)) for value in observation
        )

    def observation_key(self, observation: Any) -> bytes:
        if not isinstance(observation, tuple) or len(observation) != 14:
            raise ExactGameContractError("exact public observation has 14 fields")
        payload = {
            f"field_{index:02d}": np.asarray(value)
            for index, value in enumerate(observation)
        }
        return CF.array_payload_sha256(payload).encode("ascii")

    def is_legal(
        self, state: CompetitionContinuationState, seat: int, action: Any
    ) -> bool:
        current = self._require_state(state)
        if seat not in (0, 1) or current.terminal:
            return False
        value = np.asarray(action)
        if value.shape != (5,) or value.dtype.kind not in "iu":
            return False
        kind, row, column, direction, split = (int(x) for x in value)
        if kind == 1:
            return bool(np.array_equal(value.astype(np.int64), PASS_ACTION))
        game_state = current.state
        dims = np.asarray(game_state.grid_dims)
        height, width = (int(x) for x in dims)
        if not (0 <= row < height and 0 <= column < width):
            return False
        if kind == build_castles.BUILD:
            if direction != 0 or split != 0:
                return False
            mask = np.asarray(build_castles.legal_build_mask(game_state, seat))
            return bool(mask[row, column])
        if kind != 0 or direction not in range(4) or split not in (0, 1):
            return False
        offsets = ((-1, 0), (1, 0), (0, -1), (0, 1))
        dr, dc = offsets[direction]
        destination = row + dr, column + dc
        if not (0 <= destination[0] < height and 0 <= destination[1] < width):
            return False
        return bool(
            np.asarray(game_state.ownership)[seat, row, column]
            and np.asarray(game_state.armies)[row, column] >= 2
            and np.asarray(game_state.passable)[destination]
        )

    def step(
        self,
        state: CompetitionContinuationState,
        actions: tuple[Any, Any],
    ) -> CompetitionContinuationState:
        current = self._require_state(state)
        if current.terminal:
            return current
        if not isinstance(actions, tuple) or len(actions) != 2:
            raise ExactGameContractError("actions must be a simultaneous pair")
        if not all(self.is_legal(current, seat, action) for seat, action in enumerate(actions)):
            raise ExactGameContractError("exact game received an illegal action")
        packed = jnp.asarray(np.stack(actions), dtype=jnp.int32)
        built, rewritten = build_castles.apply_build_actions(current.state, packed)
        successor, info = deathtouch.step(
            built, rewritten, turn=DEATHTOUCH_TURN
        )
        terminal = _as_bool(info.is_done)
        winner = _as_int(info.winner)
        if winner not in (-1, 0, 1) or (winner >= 0 and not terminal):
            raise ExactGameContractError("exact simulator returned invalid terminal status")
        return CompetitionContinuationState(
            state=successor,
            terminal=terminal,
            terminal_winner=winner,
        )

    def is_terminal(self, state: CompetitionContinuationState) -> bool:
        return self._require_state(state).terminal

    def winner(self, state: CompetitionContinuationState) -> int:
        return self._require_state(state).terminal_winner


__all__ = [
    "CompetitionContinuationState",
    "DEATHTOUCH_TURN",
    "ExactCompetitionContinuationGame",
    "ExactGameContractError",
    "continuation_state",
    "exact_game_manifest",
]
