"""Fresh deterministic pool shards and collision-free reset allocation."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from generals.core import game
from training.run4.config import CurriculumStage
from training.run4.curriculum import make_stage_environment
from training.run4 import pool as P


def _board(height=8, width=8, *, first=(0, 0), second=(7, 7), wall=()):
    grid = jnp.zeros((height, width), dtype=jnp.int32)
    for row, col in wall:
        grid = grid.at[row, col].set(-2)
    grid = grid.at[first].set(1).at[second].set(2)
    return game.create_initial_state(grid, grid_dims=(height, width))


def _padded_competition_state(height, width, *, adjacent=False):
    second = (0, 1) if adjacent else (height - 1, width - 1)
    grid = jnp.zeros((height, width), dtype=jnp.int32)
    grid = grid.at[0, 0].set(1).at[second].set(2)
    grid = jnp.pad(
        grid,
        ((0, 21 - height), (0, 21 - width)),
        constant_values=-2,
    )
    return game.create_initial_state(grid, grid_dims=(height, width))


def test_independent_bfs_walks_around_wall_and_band_is_inclusive():
    wall = tuple((row, 3) for row in range(7))
    state = _board(
        height=8,
        width=8,
        first=(0, 0),
        second=(0, 7),
        wall=wall,
    )

    assert P.independent_spawn_distance(state) == 21
    assert P.validate_spawn_band(state, CurriculumStage(21, 21)) == 21
    with pytest.raises(P.SpawnBandViolation, match="outside"):
        P.validate_spawn_band(state, CurriculumStage(2, 20))
    with pytest.raises(P.SpawnBandViolation, match="outside"):
        P.validate_spawn_band(state, CurriculumStage(22, None))


def test_generated_shard_is_deterministic_balanced_unique_and_in_band():
    stage = CurriculumStage(2, 6)
    env = make_stage_environment(stage, pool_size=16)
    kwargs = dict(
        seed=20260812,
        stage=stage,
        stage_index=0,
        refresh_index=0,
        pool_size=16,
        max_attempts=4,
        env=env,
    )
    first = P.generate_pool_shard(**kwargs)
    second = P.generate_pool_shard(**kwargs)

    assert first.metadata == second.metadata
    assert first.metadata.shard_id == second.metadata.shard_id
    assert first.board_digests == second.board_digests
    assert len(set(first.board_digests)) == 16
    assert first.metadata.dimension_counts == tuple(
        (height, width, 1) for height, width in P.COMPETITION_DIMENSIONS
    )
    assert first.metadata.rejected_duplicates == 0
    assert first.metadata.rejected_out_of_band == 0
    for index in range(16):
        state = jax.tree.map(lambda value: value[index], first.pool)
        distance = P.independent_spawn_distance(state)
        assert distance is not None and 2 <= distance <= 6
        assert not bool(state.castles.any())

    assert P.PoolShardMetadata.from_dict(first.metadata.to_dict()) == first.metadata


def test_refresh_key_domain_changes_shard_but_repeats_exactly():
    slots = (0, 1, 17)
    first = P._derive_keys(7, 2, 3, 0, slots)
    repeated = P._derive_keys(7, 2, 3, 0, slots)
    refreshed = P._derive_keys(7, 2, 4, 0, slots)

    np.testing.assert_array_equal(jax.random.key_data(first), jax.random.key_data(repeated))
    assert not np.array_equal(jax.random.key_data(first), jax.random.key_data(refreshed))
    assert [P.refresh_index_for_update(step, 20) for step in (0, 19, 20, 39, 40)] == [
        0,
        0,
        1,
        1,
        2,
    ]


def test_generator_fallback_outside_band_is_rejected(monkeypatch):
    stage = CurriculumStage(17, 28)
    env = make_stage_environment(stage, pool_size=16)

    def adjacent_batch(_env, keys, height, width):
        state = _padded_competition_state(height, width, adjacent=True)
        return jax.tree.map(
            lambda value: jnp.broadcast_to(value, (keys.shape[0],) + value.shape),
            state,
        )

    monkeypatch.setattr(P, "_generate_candidate_batch", adjacent_batch)
    with pytest.raises(P.PoolGenerationError, match="out_of_band=32"):
        P.generate_pool_shard(
            seed=1,
            stage=stage,
            stage_index=4,
            refresh_index=0,
            pool_size=16,
            max_attempts=2,
            env=env,
        )


def test_duplicate_candidates_are_rejected_not_silently_reused(monkeypatch):
    stage = CurriculumStage(2, None)
    env = make_stage_environment(stage, pool_size=32)

    def repeated_batch(_env, keys, height, width):
        state = _padded_competition_state(height, width)
        return jax.tree.map(
            lambda value: jnp.broadcast_to(value, (keys.shape[0],) + value.shape),
            state,
        )

    monkeypatch.setattr(P, "_generate_candidate_batch", repeated_batch)
    with pytest.raises(P.PoolGenerationError, match="duplicates=32"):
        P.generate_pool_shard(
            seed=2,
            stage=stage,
            stage_index=0,
            refresh_index=0,
            pool_size=32,
            max_attempts=2,
            env=env,
        )


def test_sequential_allocator_never_wraps_or_cross_lane_reuses():
    initial = P.initial_pool_allocation(num_lanes=3, pool_size=8)
    np.testing.assert_array_equal(initial.indices, [0, 1, 2])
    assert int(initial.next_cursor) == 3
    assert not bool(initial.overflow)

    allocate = jax.jit(
        lambda mask, cursor: P.allocate_sequential_reset_indices(mask, cursor, 8)
    )
    first = allocate(jnp.array([True, False, True]), initial.next_cursor)
    second = allocate(jnp.array([False, True, True]), first.next_cursor)
    np.testing.assert_array_equal(first.indices, [3, -1, 4])
    np.testing.assert_array_equal(second.indices, [-1, 5, 6])
    used = {0, 1, 2, 3, 4, 5, 6}
    assert len(used) == 7
    assert not bool(second.overflow)
    assert not bool(second.needs_refresh)

    exact = allocate(jnp.array([True, False, False]), second.next_cursor)
    np.testing.assert_array_equal(exact.indices, [7, -1, -1])
    assert bool(exact.needs_refresh) and not bool(exact.overflow)

    overflow = allocate(jnp.array([True, False, False]), exact.next_cursor)
    assert bool(overflow.overflow)
    assert int(overflow.indices[0]) == 8  # never wraps back to board zero


def test_pool_request_validation_fails_before_generation():
    stage = CurriculumStage(2, 6)
    with pytest.raises(ValueError, match="divisible"):
        P.generate_pool_shard(
            seed=0,
            stage=stage,
            stage_index=0,
            refresh_index=0,
            pool_size=17,
        )
    with pytest.raises(ValueError, match="cannot exceed"):
        P.initial_pool_allocation(17, 16)
