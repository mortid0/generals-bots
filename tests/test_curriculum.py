"""Stage 7 opening-curriculum and PBRS contract tests."""
from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp
import jax.random as jrandom
import numpy as np
import pytest

from generals.core import game
from training import curriculum as U


def _state(size=6, *, p0=(0, 0), p1=(5, 5), time=0):
    grid = jnp.zeros((size, size), dtype=jnp.int32)
    grid = grid.at[p0].set(1).at[p1].set(2)
    return game.create_initial_state(grid)._replace(time=jnp.int32(time))


def _give(state, seat, row, col):
    return state._replace(
        ownership=state.ownership.at[seat, row, col].set(True),
        ownership_neutral=state.ownership_neutral.at[row, col].set(False),
    )


def test_curriculum_json_roundtrip_and_validation():
    config = U.OpeningCurriculumConfig(
        opening_heavy_environment_steps=10,
        transition_environment_steps=20,
    )
    metadata = U.default_curriculum_state(config)
    assert metadata == {
        "version": U.CURRICULUM_VERSION,
        "stage": 7,
        "enabled": True,
        "config": config.to_dict(),
    }
    assert U.config_from_curriculum_state(metadata) == config
    assert U.config_from_curriculum_state(
        {"version": 1, "stage": 6, "phase": 0, "enabled": False}
    ) is None

    with pytest.raises(ValueError, match="80..100"):
        U.OpeningCurriculumConfig(opening_horizon_min=79)
    with pytest.raises(ValueError, match="must not increase"):
        U.OpeningCurriculumConfig(
            opening_probability_initial=0.2,
            opening_probability_final=0.3,
        )
    malformed = dict(metadata)
    malformed["future"] = 1
    with pytest.raises(ValueError, match="fields mismatch"):
        U.config_from_curriculum_state(malformed)
    with pytest.raises(ValueError, match="disabled.*fields mismatch"):
        U.config_from_curriculum_state({"enabled": False})


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("opening_probability", jnp.float32(-0.1), r"\[0, 1\]"),
        ("opening_probability", jnp.float32(1.1), r"\[0, 1\]"),
        ("pbrs_scale", jnp.float32(-0.1), "nonnegative"),
        ("gamma", jnp.float32(0.0), r"\(0, 1\]"),
        ("gamma", jnp.float32(jnp.inf), "finite"),
    ],
)
def test_runtime_validation_fails_closed(field, value, message):
    values = {
        "opening_probability": jnp.float32(0.5),
        "pbrs_scale": jnp.float32(0.25),
        "gamma": jnp.float32(0.999),
    }
    values[field] = value
    with pytest.raises(ValueError, match=message):
        U.validate_runtime(U.CurriculumRuntime(**values))


def test_schedule_is_opening_heavy_then_smoothly_becomes_full_game_low_pbrs():
    config = U.OpeningCurriculumConfig(
        opening_heavy_environment_steps=10,
        transition_environment_steps=20,
        opening_probability_initial=0.8,
        opening_probability_final=0.0,
        pbrs_scale_initial=1.0,
        pbrs_scale_final=0.1,
    )
    start = U.runtime_for_environment_steps(config, 0, gamma=0.999)
    boundary = U.runtime_for_environment_steps(config, 10, gamma=0.999)
    middle = U.runtime_for_environment_steps(config, 20, gamma=0.999)
    end = U.runtime_for_environment_steps(config, 30, gamma=0.999)
    late = U.runtime_for_environment_steps(config, 10_000, gamma=0.999)

    np.testing.assert_allclose(start.opening_probability, 0.8)
    np.testing.assert_array_equal(start, boundary)
    np.testing.assert_allclose(middle.opening_probability, 0.4)
    np.testing.assert_allclose(middle.pbrs_scale, 0.55)
    np.testing.assert_allclose(end.opening_probability, 0.0)
    np.testing.assert_allclose(end.pbrs_scale, 0.1)
    np.testing.assert_array_equal(end, late)
    assert float(end.pbrs_scale) > 0.0

    disabled = U.runtime_for_environment_steps(None, 5, gamma=0.9)
    np.testing.assert_array_equal(disabled.opening_probability, 0.0)
    np.testing.assert_array_equal(disabled.pbrs_scale, 0.0)


def test_contact_event_is_shared_monotone_and_records_the_first_turn():
    state = _state(time=7)
    initial = U.update_contact(False, -1, state)
    assert not bool(initial.ever_contact)
    assert int(initial.contact_turn) == -1

    # Chebyshev-adjacent owned scouts make both perspectives share one event.
    contacted = _give(_give(state, 0, 2, 2), 1, 3, 3)
    event = U.update_contact(initial.ever_contact, initial.contact_turn, contacted)
    assert bool(U.detect_contact(contacted))
    assert bool(event.ever_contact)
    assert int(event.contact_turn) == 7

    separated = contacted._replace(
        ownership=contacted.ownership.at[1, 3, 3].set(False),
        ownership_neutral=contacted.ownership_neutral.at[3, 3].set(True),
        time=jnp.int32(20),
    )
    persisted = U.update_contact(
        event.ever_contact, event.contact_turn, separated
    )
    assert bool(persisted.ever_contact)
    assert int(persisted.contact_turn) == 7


def test_potential_uses_real_playable_cells_and_is_exactly_zero_sum():
    grid = jnp.zeros((5, 5), dtype=jnp.int32)
    grid = grid.at[0, 0].set(1).at[2, 3].set(2)
    # One real mountain and synthetic bottom/right padding.
    grid = grid.at[1, 1].set(-2)
    grid = grid.at[3:, :].set(-2).at[:, 4].set(-2)
    state = game.create_initial_state(grid, grid_dims=(3, 4))
    state = _give(_give(state, 0, 0, 1), 0, 1, 0)
    config = U.OpeningCurriculumConfig(potential_alpha=0.5)

    assert int(U.playable_cell_count(state)) == 11
    phi = U.land_potential(state, False, -1, config)
    # P0 has three active cells and P1 one: 0.5 * (2 / 11).
    np.testing.assert_allclose(phi[0], 1.0 / 11.0, rtol=1e-6, atol=0)
    np.testing.assert_array_equal(phi[1], -phi[0])
    score = U.opening_score(state)
    np.testing.assert_allclose(score[0], 2.0 / 11.0, rtol=1e-6, atol=0)
    np.testing.assert_array_equal(score[1], -score[0])


def test_weight_decays_smoothly_and_contact_accelerates_shared_decay():
    config = U.OpeningCurriculumConfig(
        time_half_life=100.0,
        contact_half_life=10.0,
    )
    before = U.potential_weight(20, False, -1, config)
    at_contact = U.potential_weight(20, True, 20, config)
    after = U.potential_weight(30, True, 20, config)
    ordinary_after = U.potential_weight(30, False, -1, config)

    np.testing.assert_allclose(at_contact, before, rtol=1e-6, atol=0)
    assert float(after) < float(ordinary_after) < float(before)
    np.testing.assert_allclose(
        after / ordinary_after, 0.5, rtol=1e-6, atol=0
    )


def test_zero_sum_pbrs_telescopes_to_the_boundary_term():
    gamma = np.float32(0.9)
    phi = jnp.asarray(
        [[0.2, -0.2], [0.5, -0.5], [-0.1, 0.1], [0.3, -0.3]],
        dtype=jnp.float32,
    )
    deltas = jax.vmap(
        lambda current, successor: U.pbrs_delta(
            current, successor, gamma
        )
    )(phi[:-1], phi[1:])
    discounts = gamma ** np.arange(3, dtype=np.float32)
    discounted = np.sum(np.asarray(deltas) * discounts[:, None], axis=0)
    expected = -np.asarray(phi[0]) + gamma**3 * np.asarray(phi[-1])
    np.testing.assert_allclose(discounted, expected, rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(deltas.sum(axis=-1), 0.0, rtol=0, atol=1e-7)

    boundary = U.pbrs_delta(phi[-2], phi[-1], gamma, boundary=True)
    np.testing.assert_array_equal(boundary, -phi[-2])


def test_episode_sampling_respects_mode_and_inclusive_horizon_bounds():
    config = U.OpeningCurriculumConfig(
        opening_horizon_min=80,
        opening_horizon_max=100,
    )
    runtime = U.CurriculumRuntime(
        opening_probability=jnp.float32(1.0),
        pbrs_scale=jnp.float32(1.0),
        gamma=jnp.float32(0.999),
    )
    keys = jrandom.split(jrandom.PRNGKey(123), 4096)
    sampled = jax.vmap(lambda key: U.sample_episode(key, runtime, config, 1200))(
        keys
    )
    assert bool(jnp.all(sampled.opening_episode))
    assert int(jnp.min(sampled.horizon)) == 80
    assert int(jnp.max(sampled.horizon)) == 100
    counts = np.bincount(
        np.asarray(sampled.horizon) - config.opening_horizon_min,
        minlength=21,
    )
    # jax.random.randint is uniform over all 21 inclusive horizons. These
    # broad deterministic bounds catch endpoint-only or biased samplers without
    # turning the test into a fragile statistical hypothesis test.
    assert counts.shape == (21,)
    assert int(counts.min()) > 120
    assert int(counts.max()) < 280

    full = dataclasses.replace(config)
    assignment = U.sample_episode(
        jrandom.PRNGKey(1), U.disabled_runtime(0.999), full, 1200
    )
    assert not bool(assignment.opening_episode)
    assert int(assignment.horizon) == 1200
