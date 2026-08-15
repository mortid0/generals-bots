"""Core JAX simulator API used by LG-45 training."""

from generals.core.action import compute_valid_move_mask, create_action
from generals.core.env import GeneralsEnv
from generals.core.game import GameInfo, GameState, create_initial_state, get_observation, step
from generals.core.grid import generate_grid
from generals.core.observation import Observation

__all__ = [
    "GeneralsEnv",
    "GameState",
    "GameInfo",
    "Observation",
    "create_initial_state",
    "step",
    "get_observation",
    "compute_valid_move_mask",
    "create_action",
    "generate_grid",
]
