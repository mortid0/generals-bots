"""Fast contract tests for the Stage 0 competition configuration."""

import jax
import jax.numpy as jnp
import jax.random as jrandom

from generals.core import env as env_module
from generals.core.env import GeneralsEnv
from generals.core.game import create_initial_state
from generals.core.grid import generate_grid


PASS = jnp.asarray([1, 0, 0, 0, 0], dtype=jnp.int32)


def test_generator_does_not_clip_density_ceiling_to_twenty_five_percent():
    grid = generate_grid(
        jrandom.PRNGKey(2600),
        grid_dims=(10, 10),
        pad_to=10,
        mountain_density_range=(0.26, 0.26),
        num_castles_range=(0, 0),
        min_generals_distance=3,
    )

    assert int((grid == -2).sum()) == 26


def test_competition_pool_enumerates_all_dimension_pairs(monkeypatch):
    """Exercise reset's dimension scheduler without compiling 16 generators."""
    env = GeneralsEnv(mode="competition", pool_size=16)
    calls = []

    def fake_batch(keys, h, w):
        calls.append((h, w, len(keys)))
        tag = h * 100 + w
        dims = jnp.broadcast_to(jnp.asarray([h, w], dtype=jnp.int32), (len(keys), 2))
        return {
            "tag": jnp.full((len(keys), 1), tag, dtype=jnp.int32),
            "grid_dims": dims,
        }

    def fake_single(_key, h, w):
        return {
            "tag": jnp.asarray([h * 100 + w], dtype=jnp.int32),
            "grid_dims": jnp.asarray([h, w], dtype=jnp.int32),
        }

    monkeypatch.setattr(env, "_make_pool_batch", fake_batch)
    monkeypatch.setattr(env, "_make_single_state_fixed", fake_single)

    pool, _ = env.reset(jrandom.PRNGKey(0))
    expected = {(h, w) for h in range(18, 22) for w in range(18, 22)}

    assert {(h, w) for h, w, _ in calls} == expected
    assert all(count == 1 for _, _, count in calls)
    assert {int(tag) for tag in pool["tag"][:, 0]} == {h * 100 + w for h, w in expected}
    assert {tuple(int(dim) for dim in dims) for dims in pool["grid_dims"]} == expected


def test_auto_reset_carries_selected_pool_entry_dimensions():
    env = GeneralsEnv(grid_dims=(4, 4), truncation=1, pool_size=1)

    current_grid = jnp.zeros((4, 4), dtype=jnp.int32)
    current_grid = current_grid.at[0, 0].set(1).at[3, 3].set(2)
    current = create_initial_state(current_grid, grid_dims=(4, 4))

    pooled_grid = jnp.zeros((4, 4), dtype=jnp.int32).at[3, :].set(-2)
    pooled_grid = pooled_grid.at[0, 0].set(1).at[2, 3].set(2)
    pooled = create_initial_state(pooled_grid, grid_dims=(3, 4))
    pool = jax.tree.map(lambda value: value[None], pooled)

    timestep, next_state = env.step(current, jnp.stack([PASS, PASS]), pool)

    assert bool(timestep.truncated)
    assert tuple(int(dim) for dim in timestep.last_state.grid_dims) == (4, 4)
    assert tuple(int(dim) for dim in next_state.grid_dims) == (3, 4)


def test_step_truncation_override_applies_only_to_that_call():
    env = GeneralsEnv(grid_dims=(4, 4), truncation=5, pool_size=1)
    grid = jnp.zeros((4, 4), dtype=jnp.int32)
    grid = grid.at[0, 0].set(1).at[3, 3].set(2)
    current = create_initial_state(grid, grid_dims=(4, 4))
    pool = jax.tree.map(lambda value: value[None], current)
    actions = jnp.stack([PASS, PASS])

    default_timestep, default_next = env.step(current, actions, pool)
    override_timestep, override_next = env.step(
        current,
        actions,
        pool,
        truncation_override=jnp.int32(1),
    )

    assert not bool(default_timestep.truncated)
    assert int(default_next.time) == 1
    assert bool(override_timestep.truncated)
    assert int(override_timestep.last_state.time) == 1
    assert int(override_next.time) == 0
    assert env.truncation == 5


def test_competition_generation_strips_castles_for_every_dimension(monkeypatch):
    """Every scheduled rectangle starts castle-free under build-castles."""
    env = GeneralsEnv(mode="competition")

    def fake_grid(_key, *, grid_dims, pad_to, **_kwargs):
        h, w = grid_dims
        grid = jnp.zeros((pad_to, pad_to), dtype=jnp.int32)
        grid = grid.at[0, 0].set(1).at[h - 1, w - 1].set(2)
        grid = grid.at[h // 2, w // 2].set(23)
        return grid

    monkeypatch.setattr(env_module, "generate_grid", fake_grid)

    for h in range(18, 22):
        for w in range(18, 22):
            state = env._make_single_state_fixed(jrandom.PRNGKey(h * 100 + w), h, w)
            assert tuple(int(dim) for dim in state.grid_dims) == (h, w)
            assert not bool(state.castles.any()), (h, w)
            assert int(state.generals.sum()) == 2
