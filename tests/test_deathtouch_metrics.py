"""Stage 9 pre/transition/post compact rollout diagnostics."""
from __future__ import annotations

import dataclasses
import json
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest

from training import deathtouch_metrics as DM
from training import policy as P


MOVE = [P.ENGINE_KIND_MOVE, 0, 0, 3, 0]
BUILD = [P.ENGINE_KIND_BUILD, 0, 0, 0, 0]
PASS = [P.ENGINE_KIND_PASS, 0, 0, 0, 0]


class _ForbiddenSpatialState:
    """A sentinel that would fail if a reducer tried to traverse it."""

    def __getattribute__(self, name):
        raise AssertionError(f"spatial state must not be read: {name}")


def _chunk(
    turns,
    *,
    actions=None,
    rewards=None,
    environment_rewards=None,
    terminated=None,
    winners=None,
):
    turns = np.asarray(turns, dtype=np.int32)
    if turns.ndim == 1:
        turns = turns[:, None]
    if turns.ndim != 2:
        raise ValueError("test helper turns must have shape (T,B)")
    time_steps, batch_size = turns.shape
    base = (time_steps, batch_size)

    if actions is None:
        action = np.asarray([[MOVE, PASS]], dtype=np.int32)
        actions = np.broadcast_to(action, base + (2, 5)).copy()
    if rewards is None:
        rewards = np.zeros(base + (2,), dtype=np.float32)
    if environment_rewards is None:
        environment_rewards = np.zeros(base + (2,), dtype=np.float32)
    if terminated is None:
        terminated = np.zeros(base, dtype=bool)
    if winners is None:
        winners = np.full(base, -1, dtype=np.int32)

    steps = SimpleNamespace(
        observations=SimpleNamespace(
            turn=jnp.asarray(np.repeat(turns[..., None], 2, axis=-1))
        ),
        actions=jnp.asarray(actions),
        rewards=jnp.asarray(rewards),
        environment_rewards=jnp.asarray(environment_rewards),
        terminated=jnp.asarray(terminated),
        winners=jnp.asarray(winners),
        game_state=_ForbiddenSpatialState(),
    )
    return SimpleNamespace(steps=steps)


def test_boundaries_are_inclusive_and_regimes_partition_every_transition():
    chunk = _chunk([749, 750, 799, 800, 850, 851])

    result = DM.summarize_deathtouch_rollout(chunk)

    assert result["window"] == {
        "start_inclusive": 750,
        "end_inclusive": 850,
    }
    assert {
        name: regime["transitions"]
        for name, regime in result["regimes"].items()
    } == {"pre": 1, "transition": 4, "post": 1}
    assert sum(
        regime["transitions"] for regime in result["regimes"].values()
    ) == 6


def test_reports_per_seat_action_rates_rewards_and_terminal_wdl():
    turns = np.asarray([[749, 800], [850, 851]], dtype=np.int32)
    actions = np.asarray(
        [
            [[MOVE, PASS], [BUILD, MOVE]],
            [[PASS, BUILD], [MOVE, PASS]],
        ],
        dtype=np.int32,
    )
    rewards = np.asarray(
        [
            [[1.0, -1.0], [0.25, -0.25]],
            [[0.5, -0.5], [-2.0, 2.0]],
        ],
        dtype=np.float32,
    )
    environment_rewards = np.asarray(
        [
            [[1.0, -1.0], [0.0, 0.0]],
            [[0.0, 0.0], [-1.0, 1.0]],
        ],
        dtype=np.float32,
    )
    terminated = np.asarray([[True, True], [True, True]], dtype=bool)
    winners = np.asarray([[0, -1], [1, 1]], dtype=np.int32)

    result = DM.summarize_deathtouch_rollout(
        _chunk(
            turns,
            actions=actions,
            rewards=rewards,
            environment_rewards=environment_rewards,
            terminated=terminated,
            winners=winners,
        )
    )["regimes"]

    pre = result["pre"]
    assert pre["transitions"] == 1
    assert pre["action_counts_by_seat"] == {
        "move": [1, 0],
        "build": [0, 0],
        "pass": [0, 1],
    }
    assert pre["action_rates_by_seat"] == {
        "move": [1.0, 0.0],
        "build": [0.0, 0.0],
        "pass": [0.0, 1.0],
    }
    assert pre["reward_sum_by_seat"] == [1.0, -1.0]
    assert pre["mean_environment_reward_by_seat"] == [1.0, -1.0]
    assert pre["terminal_outcomes_by_seat"] == {
        "wins": [1, 0],
        "draws": [0, 0],
        "losses": [0, 1],
    }

    transition = result["transition"]
    assert transition["transitions"] == 2
    assert transition["action_counts_by_seat"] == {
        "move": [0, 1],
        "build": [1, 1],
        "pass": [1, 0],
    }
    assert transition["action_rates_by_seat"] == {
        "move": [0.0, 0.5],
        "build": [0.5, 0.5],
        "pass": [0.5, 0.0],
    }
    assert transition["reward_sum_by_seat"] == [0.75, -0.75]
    assert transition["mean_reward_by_seat"] == [0.375, -0.375]
    assert transition["terminal_episodes"] == 2
    assert transition["terminal_outcomes_by_seat"] == {
        "wins": [0, 1],
        "draws": [1, 1],
        "losses": [1, 0],
    }

    post = result["post"]
    assert post["terminal_outcomes_by_seat"] == {
        "wins": [0, 1],
        "draws": [0, 0],
        "losses": [1, 0],
    }


def test_terminal_draw_requires_termination_not_winner_minus_one_alone():
    terminated = np.asarray([[False], [True]], dtype=bool)
    winners = np.asarray([[-1], [-1]], dtype=np.int32)

    transition = DM.summarize_deathtouch_rollout(
        _chunk([800, 801], terminated=terminated, winners=winners)
    )["regimes"]["transition"]

    assert transition["terminal_episodes"] == 1
    assert transition["terminal_outcomes_by_seat"] == {
        "wins": [0, 0],
        "draws": [1, 1],
        "losses": [0, 0],
    }


def test_empty_regimes_keep_complete_finite_zero_schema():
    result = DM.summarize_deathtouch_rollout(_chunk([800]))

    for name in ("pre", "post"):
        empty = result["regimes"][name]
        assert empty["transitions"] == 0
        assert empty["decisions_by_seat"] == [0, 0]
        assert empty["reward_sum_by_seat"] == [0.0, 0.0]
        assert empty["mean_reward_by_seat"] == [0.0, 0.0]
        assert empty["environment_reward_sum_by_seat"] == [0.0, 0.0]
        assert empty["mean_environment_reward_by_seat"] == [0.0, 0.0]
        assert empty["terminal_episodes"] == 0
        assert empty["terminal_outcomes_by_seat"] == {
            "wins": [0, 0],
            "draws": [0, 0],
            "losses": [0, 0],
        }
        assert all(
            rates == [0.0, 0.0]
            for rates in empty["action_rates_by_seat"].values()
        )

    encoded = json.dumps(result, allow_nan=False)
    assert "NaN" not in encoded and "Infinity" not in encoded


def test_custom_single_turn_window_and_mixture_metrics_are_json_safe():
    mixture = {
        "injected_lanes": np.int64(3),
        "post_mix_window_fraction": jnp.float32(0.25),
        "nested": {"enabled": np.bool_(True)},
    }
    result = DM.summarize_deathtouch_rollout(
        _chunk([9, 10, 11]),
        mixture_metrics=mixture,
        window_start=10,
        window_end=10,
    )

    assert [
        result["regimes"][name]["transitions"]
        for name in ("pre", "transition", "post")
    ] == [1, 1, 1]
    assert result["mixture"] == {
        "injected_lanes": 3,
        "post_mix_window_fraction": pytest.approx(0.25),
        "nested": {"enabled": True},
    }
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize(
    ("start", "end", "error", "message"),
    [
        (True, 850, TypeError, "window_start"),
        (750, False, TypeError, "window_end"),
        (-1, 850, ValueError, "nonnegative"),
        (851, 850, ValueError, "at least"),
    ],
)
def test_window_validation_fails_closed(start, end, error, message):
    with pytest.raises(error, match=message):
        DM.summarize_deathtouch_rollout(
            _chunk([800]), window_start=start, window_end=end
        )


@pytest.mark.parametrize(
    ("field", "value", "error", "message"),
    [
        (
            "turn",
            jnp.zeros((1, 1), dtype=jnp.int32),
            ValueError,
            r"shape \(T,B,2\)",
        ),
        (
            "turn",
            jnp.asarray([[[800, 801]]], dtype=jnp.int32),
            ValueError,
            "same pre-action turn",
        ),
        (
            "actions",
            jnp.zeros((1, 1, 2, 4), dtype=jnp.int32),
            ValueError,
            "actions must have shape",
        ),
        (
            "actions",
            jnp.asarray([[[[9, 0, 0, 0, 0], PASS]]], dtype=jnp.int32),
            ValueError,
            "unknown action kind",
        ),
        (
            "rewards",
            jnp.zeros((1, 1), dtype=jnp.float32),
            ValueError,
            "rewards must have shape",
        ),
        (
            "environment_rewards",
            jnp.asarray([[[jnp.inf, 0.0]]], dtype=jnp.float32),
            ValueError,
            "must be finite",
        ),
        (
            "terminated",
            jnp.zeros((1, 1), dtype=jnp.int32),
            TypeError,
            "must be boolean",
        ),
        (
            "winners",
            jnp.asarray([[2]], dtype=jnp.int32),
            ValueError,
            "only -1, 0, or 1",
        ),
    ],
)
def test_compact_schema_rejects_bad_shapes_dtypes_and_values(
    field, value, error, message
):
    chunk = _chunk([800])
    if field == "turn":
        chunk.steps.observations.turn = value
    else:
        setattr(chunk.steps, field, value)
    with pytest.raises(error, match=message):
        DM.summarize_deathtouch_rollout(chunk)


def test_nonterminal_transition_cannot_name_a_winner():
    with pytest.raises(ValueError, match="nonterminal"):
        DM.summarize_deathtouch_rollout(
            _chunk([800], terminated=[[False]], winners=[[0]])
        )


@pytest.mark.parametrize(
    ("mixture", "error", "message"),
    [
        ([], TypeError, "mapping"),
        ({1: 2}, TypeError, "keys must be strings"),
        ({"bad": [1, float("nan")]}, ValueError, "must be finite"),
        ({"bad": np.zeros((2,), dtype=np.int32)}, ValueError, "only scalars"),
    ],
)
def test_mixture_schema_fails_closed(mixture, error, message):
    with pytest.raises(error, match=message):
        DM.summarize_deathtouch_rollout(
            _chunk([800]), mixture_metrics=mixture
        )


def test_missing_compact_fields_fail_before_any_spatial_access():
    with pytest.raises(TypeError, match="chunk with steps"):
        DM.summarize_deathtouch_rollout(SimpleNamespace())
    with pytest.raises(ValueError, match="observations.turn"):
        DM.summarize_deathtouch_rollout(
            SimpleNamespace(steps=SimpleNamespace(observations=object()))
        )
    with pytest.raises(ValueError, match="environment_rewards"):
        steps = _chunk([800]).steps
        del steps.environment_rewards
        DM.summarize_deathtouch_rollout(SimpleNamespace(steps=steps))
