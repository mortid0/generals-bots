"""Canonical fixed competition-board generation shared by evaluation stages."""

from __future__ import annotations

from typing import Any, Sequence

import jax.random as jrandom

from generals.core.env import GeneralsEnv


BOARD_GENERATION_CONTRACT = "stage10_seed_dimension_fold_in_pool16_v1"


def _exact_int(
    value: Any,
    context: str,
    *,
    minimum: int | None = None,
    maximum: int | None = None,
) -> int:
    if type(value) is not int:
        raise TypeError(f"{context} must be an integer")
    if minimum is not None and value < minimum:
        raise ValueError(f"{context} must be at least {minimum}")
    if maximum is not None and value > maximum:
        raise ValueError(f"{context} must be at most {maximum}")
    return value


def _dimension(value: Sequence[int]) -> tuple[int, int]:
    if type(value) not in (tuple, list) or len(value) != 2:
        raise ValueError("dimension must contain height and width")
    return (
        _exact_int(value[0], "dimension height", minimum=1),
        _exact_int(value[1], "dimension width", minimum=1),
    )


def generate_fixed_board(
    seed: int,
    dimension: tuple[int, int],
    *,
    env: GeneralsEnv | None = None,
):
    """Generate the frozen seed+ordered-dimension competition board."""

    seed = _exact_int(seed, "board seed", minimum=0, maximum=0xFFFFFFFF)
    height, width = _dimension(dimension)
    env = GeneralsEnv(mode="competition", pool_size=16) if env is None else env
    if env.mode != "competition" or env.pool_size != 16:
        raise ValueError(
            "fixed evaluation boards require competition mode and pool_size=16"
        )
    if not (
        env.min_grid_size <= height <= env.max_grid_size
        and env.min_grid_size <= width <= env.max_grid_size
    ):
        raise ValueError(
            "fixed evaluation dimensions must lie inside the competition size range"
        )
    board_key = jrandom.fold_in(
        jrandom.PRNGKey(seed),
        height * 32 + width,
    )
    return env._make_single_state_fixed(board_key, height, width)


def generate_evaluation_board(board, *, env: GeneralsEnv | None = None):
    """Generate a board from the typed Stage 12 final-evaluation case."""

    # Keep the low-level generator independent of the evidence schema while
    # retaining the Stage 12 API's exact type boundary.
    from training.final_evaluation import BoardCase

    if not isinstance(board, BoardCase):
        raise TypeError("board must be a final-evaluation BoardCase")
    return generate_fixed_board(
        board.seed,
        (board.height, board.width),
        env=env,
    )
