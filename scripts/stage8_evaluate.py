#!/usr/bin/env python3
"""Paired held-out Stage 8 full-game evaluation against a no-build actor."""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import NamedTuple


REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import jax.random as jrandom  # noqa: E402
import numpy as np  # noqa: E402

from generals.core import game  # noqa: E402
from generals.core.env import GeneralsEnv  # noqa: E402
from generals.modifiers import build_castles as BC  # noqa: E402
from generals.modifiers import deathtouch as DT  # noqa: E402
from training import build_reservoir as BR  # noqa: E402
from training import checkpoint as K  # noqa: E402
from training import collector as R  # noqa: E402
from training import features as F  # noqa: E402
from training import memory as M  # noqa: E402
from training import network as N  # noqa: E402
from training import policy as P  # noqa: E402
from training import symmetry as S  # noqa: E402
from training import wire as W  # noqa: E402


DEFAULT_NONINFERIORITY_TOLERANCE = 0.05
DEFAULT_SEEDS = 8
DEFAULT_HORIZON = 1_200
MIN_INDEPENDENT_BOARDS_PER_GATE_BUCKET = 8
MAX_SELECTIVE_BUILD_RATE = 0.95
MIN_NONCOLLAPSED_BUILD_PROBABILITY = 0.005
BASELINE_CONTRACT = "same_checkpoint_build_mask_forced_empty"
SCORE_CONTRACT = "win_loss_else_normalized_land_margin"

# Exact two-sided 95% Student-t critical values for 1..30 degrees of freedom.
# The conservative tail table avoids adding SciPy to the evaluation runtime.
_T_CRITICAL_95 = (
    12.706204736,
    4.302652730,
    3.182446305,
    2.776445105,
    2.570581836,
    2.446911851,
    2.364624252,
    2.306004135,
    2.262157163,
    2.228138852,
    2.200985160,
    2.178812830,
    2.160368656,
    2.144786688,
    2.131449546,
    2.119905299,
    2.109815578,
    2.100922040,
    2.093024054,
    2.085963447,
    2.079613845,
    2.073873068,
    2.068657610,
    2.063898562,
    2.059538553,
    2.055529439,
    2.051830516,
    2.048407142,
    2.045229642,
    2.042272456,
)
_T_CRITICAL_95_TAIL = (
    (40, 2.021075390),
    (60, 2.000297822),
    (80, 1.990063421),
    (100, 1.983971519),
    (120, 1.979930405),
    (200, 1.971896224),
    (500, 1.964719838),
    (1_000, 1.962339081),
    (10_000, 1.960201240),
    (100_000, 1.959987708),
)


class ActorDecision(NamedTuple):
    """Greedy action plus the natural and effective build diagnostics."""

    action: jnp.ndarray
    build_eligible: jnp.ndarray
    natural_build_type_probability: jnp.ndarray
    effective_build_type_probability: jnp.ndarray
    effective_type_logp: jnp.ndarray


def _policy_distributions(outputs, move_mask8, build_mask, no_build):
    """Return natural and effective distributions for the paired policy.

    The ablation is performed at the same policy boundary used for training:
    its build mask is exactly empty and :func:`training.policy.make_dist`
    re-normalizes the remaining move/pass type probabilities.  When building
    was already unavailable, the two distributions are exactly equal.
    """
    build_mask = jnp.asarray(build_mask, dtype=jnp.bool_)
    natural = P.make_dist(outputs, move_mask8, build_mask)
    no_build = jnp.asarray(no_build, dtype=jnp.bool_)
    effective_build_mask = build_mask & ~no_build
    effective = P.make_dist(outputs, move_mask8, effective_build_mask)
    return natural, effective


def _policy_decision(outputs, move_mask8, build_mask, no_build):
    natural, effective = _policy_distributions(
        outputs, move_mask8, build_mask, no_build
    )
    canonical = P.greedy(effective)
    natural_probability = jnp.where(
        natural.build_any,
        jnp.exp(natural.type_logp[P.TYPE_BUILD]),
        jnp.float32(0.0),
    )
    effective_probability = jnp.where(
        effective.build_any,
        jnp.exp(effective.type_logp[P.TYPE_BUILD]),
        jnp.float32(0.0),
    )
    return ActorDecision(
        action=canonical,
        build_eligible=natural.build_any,
        natural_build_type_probability=natural_probability,
        effective_build_type_probability=effective_probability,
        effective_type_logp=effective.type_logp,
    )


def _actor_decision(
    params,
    frame,
    memory,
    seat,
    grid_dims,
    symmetry,
    no_build,
):
    inputs = F.actor_inputs(frame, memory, seat, grid_dims)
    canonical_inputs = S.transform_spatial_tree_dynamic(inputs, symmetry)
    outputs = N.actor_forward(params, canonical_inputs)
    decision = _policy_decision(
        outputs,
        canonical_inputs.move_mask8,
        canonical_inputs.build_mask,
        no_build,
    )
    action = S.transform_action_dynamic(
        decision.action,
        S.INVERSE_ARR[symmetry],
        F.ACTOR_BOARD_SIZE,
        F.ACTOR_BOARD_SIZE,
    )
    return decision._replace(action=action)


def _actor_action(
    params,
    frame,
    memory,
    seat,
    grid_dims,
    symmetry,
    no_build=False,
):
    """Compatibility helper returning only the ablated or natural action."""
    return _actor_decision(
        params,
        frame,
        memory,
        seat,
        grid_dims,
        symmetry,
        no_build,
    ).action


_ACTOR_DECISION = jax.jit(_actor_decision)
_ACTOR_ACTION = jax.jit(_actor_action)


def _transition(env, state, actions):
    if env.build_castles:
        state, actions = BC.apply_build_actions(state, actions)
    if env.deathtouch_turn is not None:
        return DT.step(state, actions, env.deathtouch_turn)
    return game.step(state, actions)


def _active_mask(state):
    rows = jnp.arange(state.armies.shape[0])[:, None]
    cols = jnp.arange(state.armies.shape[1])[None, :]
    return (rows < state.grid_dims[0]) & (cols < state.grid_dims[1])


def _land(state):
    active = _active_mask(state)
    return np.asarray(
        jnp.sum(state.ownership & active[None, :, :], axis=(-2, -1)),
        dtype=np.int64,
    )


def _playable(state) -> int:
    return int(jnp.sum(_active_mask(state) & state.passable))


def _topology(state) -> tuple[str, ...]:
    height, width = map(int, np.asarray(state.grid_dims))
    active = np.asarray(_active_mask(state))
    mountains = np.asarray(state.mountains)
    mountain_fraction = float(np.mean(mountains[active], dtype=np.float64))
    aspect = (
        "square"
        if height == width
        else ("portrait" if height > width else "landscape")
    )
    obstacle = (
        "open"
        if mountain_fraction < 0.22
        else ("mixed" if mountain_fraction < 0.27 else "dense")
    )
    return (
        f"dimension:{height}x{width}",
        f"aspect:{aspect}",
        f"obstacles:{obstacle}",
    )


def _build_would_execute(env, state, seat: int, action) -> bool:
    """Use the authoritative pre-move engine predicate for attribution."""
    action = np.asarray(action, dtype=np.int32)
    if not env.build_castles or int(action[0]) != P.ENGINE_KIND_BUILD:
        return False
    row, col = int(action[1]), int(action[2])
    height, width = map(int, np.asarray(state.grid_dims))
    if not (0 <= row < height and 0 <= col < width):
        return False
    legal = BC.legal_build_mask(state, seat)
    return bool(legal[row, col])


def _score_for_seat(state, seat: int) -> float:
    winner = int(state.winner)
    if winner < 0:
        return 0.0
    return 1.0 if winner == seat else -1.0


def play_game(
    env,
    initial_state,
    actor_params,
    *,
    normal_seat: int,
    symmetry: int,
    horizon: int,
) -> dict:
    """Play one deterministic normal-vs-no-build full game."""
    if normal_seat not in (0, 1):
        raise ValueError("normal_seat must be 0 or 1")
    if type(horizon) is not int or horizon <= 0:
        raise ValueError("horizon must be a positive integer")

    state = initial_state
    memories = [None, None]
    eligible_build_states = 0
    build_probability_sum = 0.0
    selected_builds = 0
    executed_builds = 0
    no_build_eligible_states = 0
    no_build_effective_probability_sum = 0.0
    no_build_selected_builds = 0
    no_build_executed_builds = 0
    turns = 0

    for _ in range(horizon):
        decisions = [None, None]
        for seat in (0, 1):
            observation = (
                game.get_full_observation(state, seat)
                if env.perfect_info
                else game.get_observation(state, seat)
            )
            frame = W.encode_wire(observation)
            memory = memories[seat]
            memories[seat] = (
                M.init_from_frame(frame)
                if memory is None
                else M.update(memory, frame)
            )
            decisions[seat] = _ACTOR_DECISION(
                actor_params,
                frame,
                memories[seat],
                jnp.int32(seat),
                state.grid_dims,
                jnp.int32(symmetry),
                jnp.bool_(seat != normal_seat),
            )

        normal = decisions[normal_seat]
        ablated_seat = 1 - normal_seat
        ablated = decisions[ablated_seat]
        normal_eligible = bool(normal.build_eligible)
        ablated_eligible = bool(ablated.build_eligible)
        normal_selected = int(np.asarray(normal.action)[0]) == P.ENGINE_KIND_BUILD
        ablated_selected = (
            int(np.asarray(ablated.action)[0]) == P.ENGINE_KIND_BUILD
        )
        normal_executed = _build_would_execute(
            env, state, normal_seat, normal.action
        )
        ablated_executed = _build_would_execute(
            env, state, ablated_seat, ablated.action
        )

        eligible_build_states += int(normal_eligible)
        if normal_eligible:
            build_probability_sum += float(
                normal.natural_build_type_probability
            )
        selected_builds += int(normal_selected)
        executed_builds += int(normal_executed)
        no_build_eligible_states += int(ablated_eligible)
        if ablated_eligible:
            no_build_effective_probability_sum += float(
                ablated.effective_build_type_probability
            )
        no_build_selected_builds += int(ablated_selected)
        no_build_executed_builds += int(ablated_executed)
        if ablated_executed:
            raise RuntimeError(
                "no-build ablation executed a build despite its empty mask"
            )

        actions = jnp.stack([decision.action for decision in decisions])
        state, info = _transition(env, state, actions)
        turns += 1
        if bool(info.is_done):
            break

    land = _land(state)
    playable = max(_playable(initial_state), 1)
    land_margin = float(
        (land[normal_seat] - land[1 - normal_seat]) / playable
    )
    score = (
        _score_for_seat(state, normal_seat)
        if int(state.winner) >= 0
        else land_margin
    )
    return {
        "score": score,
        "winner": int(state.winner),
        "turns": turns,
        "truncated": bool(int(state.winner) < 0 and turns >= horizon),
        "normal_seat": normal_seat,
        "symmetry": symmetry,
        "final_land_margin": land_margin,
        "eligible_build_states": eligible_build_states,
        "build_probability_sum": build_probability_sum,
        "mean_build_probability_when_eligible": (
            build_probability_sum / eligible_build_states
            if eligible_build_states
            else 0.0
        ),
        "selected_builds": selected_builds,
        "executed_builds": executed_builds,
        "no_build_eligible_states": no_build_eligible_states,
        "no_build_effective_probability_sum": (
            no_build_effective_probability_sum
        ),
        "no_build_selected_builds": no_build_selected_builds,
        "no_build_executed_builds": no_build_executed_builds,
        "topology": (*_topology(initial_state), f"d4:{symmetry}"),
    }


def _student_t_critical_95(degrees_of_freedom: int) -> float:
    if degrees_of_freedom < 1:
        raise ValueError("Student-t confidence interval requires positive df")
    if degrees_of_freedom <= len(_T_CRITICAL_95):
        return _T_CRITICAL_95[degrees_of_freedom - 1]
    critical = _T_CRITICAL_95[-1]
    for tabulated_df, candidate in _T_CRITICAL_95_TAIL:
        if degrees_of_freedom < tabulated_df:
            return critical
        critical = candidate
    return critical


def _confidence_interval(values) -> tuple[float, float, float]:
    values = np.asarray(values, dtype=np.float64)
    if values.size and not np.isfinite(values).all():
        raise ValueError("confidence interval values must be finite")
    mean = float(np.mean(values)) if values.size else 0.0
    if values.size <= 1:
        return mean, mean, mean
    critical = _student_t_critical_95(values.size - 1)
    half_width = (
        critical * float(np.std(values, ddof=1)) / math.sqrt(values.size)
    )
    return mean, mean - half_width, mean + half_width


def _clustered_values(indexed_results):
    """Average all seat/D4 repeats before board-level inference."""
    clusters = defaultdict(list)
    for index, result in indexed_results:
        cluster = result.get("case_id", f"result:{index}")
        clusters[cluster].append(float(result["score"]))
    return [float(np.mean(values)) for values in clusters.values()]


def _dimension_label(result) -> str:
    if "dimension" in result:
        height, width = result["dimension"]
        return f"dimension:{int(height)}x{int(width)}"
    return next(
        label
        for label in result["topology"]
        if label.startswith("dimension:")
    )


def _symmetry_value(result) -> int:
    if "symmetry" in result:
        return int(result["symmetry"])
    label = next(
        label for label in result["topology"] if label.startswith("d4:")
    )
    return int(label.split(":", 1)[1])


def _normal_seat(result) -> int:
    if "normal_seat" in result:
        return int(result["normal_seat"])
    return int(result["actor_seat"])


def _normal_build_metrics(result) -> tuple[int, float, int, int]:
    eligible = int(result.get("eligible_build_states", 0))
    probability_sum = result.get("build_probability_sum")
    if probability_sum is None:
        probability_sum = (
            float(result.get("mean_build_probability_when_eligible", 0.0))
            * eligible
        )
    return (
        eligible,
        float(probability_sum),
        int(result.get("selected_builds", 0)),
        int(result.get("executed_builds", 0)),
    )


def _no_build_metrics(result) -> tuple[int, int, float]:
    return (
        int(result.get("no_build_selected_builds", 0)),
        int(result.get("no_build_executed_builds", 0)),
        float(result.get("no_build_effective_probability_sum", 0.0)),
    )


def _bucket_summary(selected, min_independent_boards: int) -> dict:
    values = _clustered_values(selected)
    mean, low, high = _confidence_interval(values)
    return {
        "games": len(selected),
        "independent_boards": len(values),
        "mean_score_vs_no_build": mean,
        "score_ci95": [low, high],
        "gate_sample_sufficient": (
            len(values) >= min_independent_boards
        ),
    }


def summarize(
    results,
    *,
    expected_dimensions=None,
    expected_symmetries=None,
    expected_seats=(0, 1),
    noninferiority_tolerance=DEFAULT_NONINFERIORITY_TOLERANCE,
    min_independent_boards=MIN_INDEPENDENT_BOARDS_PER_GATE_BUCKET,
) -> dict:
    """Summarize paired games with board-clustered Student-t inference."""
    if not results:
        raise ValueError("full-game evaluation requires at least one result")
    if type(min_independent_boards) is not int or min_independent_boards <= 0:
        raise ValueError("min_independent_boards must be a positive integer")
    if (
        not math.isfinite(noninferiority_tolerance)
        or noninferiority_tolerance < 0.0
    ):
        raise ValueError(
            "noninferiority_tolerance must be finite and nonnegative"
        )

    indexed = list(enumerate(results))
    clustered_scores = _clustered_values(indexed)
    mean, low, high = _confidence_interval(clustered_scores)

    if expected_dimensions is None:
        dimension_labels = sorted({_dimension_label(result) for result in results})
    else:
        dimension_labels = [
            f"dimension:{int(height)}x{int(width)}"
            for height, width in expected_dimensions
        ]
    if expected_symmetries is None:
        symmetry_values = sorted({_symmetry_value(result) for result in results})
    else:
        symmetry_values = [int(value) for value in expected_symmetries]
    if expected_seats is None:
        seat_values = sorted({_normal_seat(result) for result in results})
    else:
        seat_values = [int(value) for value in expected_seats]

    dimensions = defaultdict(list)
    symmetries = defaultdict(list)
    seats = defaultdict(list)
    dimension_d4 = defaultdict(list)
    dimension_d4_seat = defaultdict(list)
    for index, result in indexed:
        dimension = _dimension_label(result)
        symmetry = _symmetry_value(result)
        seat = _normal_seat(result)
        item = (index, result)
        dimensions[dimension].append(item)
        symmetries[f"d4:{symmetry}"].append(item)
        seats[f"normal_seat:{seat}"].append(item)
        dimension_d4[f"{dimension}|d4:{symmetry}"].append(item)
        dimension_d4_seat[
            f"{dimension}|d4:{symmetry}|normal_seat:{seat}"
        ].append(item)

    dimension_summary = {
        label: _bucket_summary(selected, min_independent_boards)
        for label, selected in sorted(dimensions.items())
    }
    symmetry_summary = {
        label: _bucket_summary(selected, min_independent_boards)
        for label, selected in sorted(symmetries.items())
    }
    seat_summary = {
        label: _bucket_summary(selected, min_independent_boards)
        for label, selected in sorted(seats.items())
    }
    dimension_d4_summary = {
        label: _bucket_summary(selected, min_independent_boards)
        for label, selected in sorted(dimension_d4.items())
    }
    combination_summary = {
        label: _bucket_summary(selected, min_independent_boards)
        for label, selected in sorted(dimension_d4_seat.items())
    }

    symmetry_labels = [f"d4:{value}" for value in symmetry_values]
    seat_labels = [f"normal_seat:{value}" for value in seat_values]
    combination_labels = [
        f"{dimension}|d4:{symmetry}|normal_seat:{seat}"
        for dimension in dimension_labels
        for symmetry in symmetry_values
        for seat in seat_values
    ]
    missing_dimensions = [
        label for label in dimension_labels if label not in dimension_summary
    ]
    missing_symmetries = [
        label for label in symmetry_labels if label not in symmetry_summary
    ]
    missing_seats = [label for label in seat_labels if label not in seat_summary]
    missing_combinations = [
        label for label in combination_labels if label not in combination_summary
    ]
    coverage_complete = not (
        missing_dimensions
        or missing_symmetries
        or missing_seats
        or missing_combinations
    )

    undersampled_dimensions = [
        label
        for label in dimension_labels
        if label in dimension_summary
        and not dimension_summary[label]["gate_sample_sufficient"]
    ]
    undersampled_symmetries = [
        label
        for label in symmetry_labels
        if label in symmetry_summary
        and not symmetry_summary[label]["gate_sample_sufficient"]
    ]
    undersampled_seats = [
        label
        for label in seat_labels
        if label in seat_summary
        and not seat_summary[label]["gate_sample_sufficient"]
    ]
    undersampled_combinations = [
        label
        for label in combination_labels
        if label in combination_summary
        and not combination_summary[label]["gate_sample_sufficient"]
    ]
    overall_sample_sufficient = (
        len(clustered_scores) >= min_independent_boards
    )
    all_gate_samples_sufficient = (
        overall_sample_sufficient
        and coverage_complete
        and not undersampled_dimensions
        and not undersampled_symmetries
        and not undersampled_seats
        and not undersampled_combinations
    )

    eligible_states = 0
    probability_sum = 0.0
    selected_builds = 0
    executed_builds = 0
    no_build_selected = 0
    no_build_executed = 0
    no_build_probability_sum = 0.0
    for result in results:
        eligible, probability, selected, executed = _normal_build_metrics(result)
        eligible_states += eligible
        probability_sum += probability
        selected_builds += selected
        executed_builds += executed
        ablated_selected, ablated_executed, ablated_probability = (
            _no_build_metrics(result)
        )
        no_build_selected += ablated_selected
        no_build_executed += ablated_executed
        no_build_probability_sum += ablated_probability

    mean_build_probability = (
        probability_sum / eligible_states if eligible_states else 0.0
    )
    selected_rate = (
        selected_builds / eligible_states if eligible_states else 0.0
    )
    executed_rate = (
        executed_builds / eligible_states if eligible_states else 0.0
    )
    probability_noncollapsed = (
        eligible_states > 0
        and math.isfinite(mean_build_probability)
        and mean_build_probability >= MIN_NONCOLLAPSED_BUILD_PROBABILITY
    )
    selective_building = (
        0.0 < selected_rate < MAX_SELECTIVE_BUILD_RATE
        and 0.0 < executed_rate < MAX_SELECTIVE_BUILD_RATE
    )
    no_build_zero_executed = no_build_executed == 0
    no_build_mask_enforced = (
        no_build_selected == 0
        and no_build_zero_executed
        and no_build_probability_sum == 0.0
    )

    decisive_games = 0
    truncated_games = 0
    normal_wins = 0
    normal_losses = 0
    turns_played = 0
    for result in results:
        winner = int(result.get("winner", -1))
        truncated = bool(result.get("truncated", False))
        if winner not in (-1, 0, 1):
            raise ValueError("evaluation result winner must be -1, 0, or 1")
        if winner >= 0 and truncated:
            raise ValueError(
                "evaluation result cannot be both decisive and truncated"
            )
        if winner >= 0:
            decisive_games += 1
            if winner == _normal_seat(result):
                normal_wins += 1
            else:
                normal_losses += 1
        elif truncated:
            truncated_games += 1
        turns_played += int(result.get("turns", 0))
    unresolved_games = len(results) - decisive_games - truncated_games
    score_composition = {
        "decisive_games": decisive_games,
        "decisive_game_fraction": decisive_games / len(results),
        "normal_wins": normal_wins,
        "normal_losses": normal_losses,
        "truncated_land_margin_games": truncated_games,
        "truncated_land_margin_fraction": truncated_games / len(results),
        "unresolved_games": unresolved_games,
        "turns_played": turns_played,
        "mean_turns_per_game": turns_played / len(results),
    }
    superiority = overall_sample_sufficient and low > 0.0
    noninferiority = (
        overall_sample_sufficient
        and low >= -noninferiority_tolerance
    )

    build_diagnostics = {
        "eligible_states": eligible_states,
        "eligible_build_type_probability": mean_build_probability,
        "selected_builds": selected_builds,
        "executed_builds": executed_builds,
        "selected_rate_given_eligible": selected_rate,
        "executed_rate_given_eligible": executed_rate,
        "probability_noncollapsed": probability_noncollapsed,
        "minimum_noncollapsed_probability": (
            MIN_NONCOLLAPSED_BUILD_PROBABILITY
        ),
        "selective_building": selective_building,
        "selectivity_bounds": [0.0, MAX_SELECTIVE_BUILD_RATE],
    }
    no_build_diagnostics = {
        "selected_builds": no_build_selected,
        "executed_builds": no_build_executed,
        "effective_build_probability_sum": no_build_probability_sum,
        "zero_executed_builds": no_build_zero_executed,
        "mask_enforced": no_build_mask_enforced,
    }
    return {
        "games": len(results),
        "independent_boards": len(clustered_scores),
        "mean_score_vs_no_build": mean,
        "score_ci95": [low, high],
        "noninferiority_tolerance": noninferiority_tolerance,
        "superiority_demonstrated": superiority,
        "noninferiority_demonstrated": noninferiority,
        "score_composition": score_composition,
        "coverage_complete": coverage_complete,
        "missing_dimensions": missing_dimensions,
        "missing_d4_orientations": missing_symmetries,
        "missing_normal_seats": missing_seats,
        "missing_dimension_d4_seat_buckets": missing_combinations,
        "sample_sufficiency": {
            "minimum_independent_boards_per_gate_bucket": (
                min_independent_boards
            ),
            "overall_sample_sufficient": overall_sample_sufficient,
            "undersampled_dimensions": undersampled_dimensions,
            "undersampled_d4_orientations": undersampled_symmetries,
            "undersampled_normal_seats": undersampled_seats,
            "undersampled_dimension_d4_seat_buckets": (
                undersampled_combinations
            ),
            "all_gate_samples_sufficient": all_gate_samples_sufficient,
        },
        # The flat fields are convenient for compact automated gate readers;
        # the nested objects retain counts and definitions for audit reports.
        "eligible_build_type_probability": mean_build_probability,
        "selected_build_rate_given_eligible": selected_rate,
        "executed_build_rate_given_eligible": executed_rate,
        "selective_building": selective_building,
        "no_build_executed_builds": no_build_executed,
        "no_build_zero_executed_builds": no_build_zero_executed,
        "build_diagnostics": build_diagnostics,
        "no_build_ablation": no_build_diagnostics,
        "dimension_buckets": dimension_summary,
        "d4_buckets": symmetry_summary,
        "normal_seat_buckets": seat_summary,
        "dimension_d4_buckets": dimension_d4_summary,
        "dimension_d4_seat_buckets": combination_summary,
    }


def evaluate(bundle, *, seeds, symmetries, horizon):
    """Evaluate every dimension, held-out board, D4, and seat assignment."""
    seeds = tuple(int(seed) for seed in seeds)
    symmetries = tuple(int(symmetry) for symmetry in symmetries)
    if not seeds:
        raise ValueError("evaluation requires at least one held-out seed")
    if not symmetries:
        raise ValueError("evaluation requires at least one D4 orientation")
    if any(not 0 <= symmetry < S.NUM_SYMS for symmetry in symmetries):
        raise ValueError("D4 orientations must lie in [0, 7]")
    if any(seed == bundle.run_provenance.initial_seed for seed in seeds):
        raise ValueError("held-out seeds must exclude the training initial seed")

    env = GeneralsEnv(mode="competition", pool_size=16)
    results = []
    for height, width in R.COMPETITION_DIMENSIONS:
        for seed in seeds:
            board_key = jrandom.fold_in(
                jrandom.PRNGKey(seed), height * 32 + width
            )
            initial = env._make_single_state_fixed(board_key, height, width)
            case_id = f"{height}x{width}:{seed}"
            for symmetry in symmetries:
                for normal_seat in (0, 1):
                    result = play_game(
                        env,
                        initial,
                        bundle.learner_state.actor_params,
                        normal_seat=normal_seat,
                        symmetry=symmetry,
                        horizon=horizon,
                    )
                    result["seed"] = seed
                    result["dimension"] = [height, width]
                    result["case_id"] = case_id
                    results.append(result)
    return results


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--seed-start", type=int, default=40_000_000)
    parser.add_argument("--seeds", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--horizon", type=int, default=DEFAULT_HORIZON)
    parser.add_argument(
        "--quick",
        action="store_true",
        help=(
            "evaluate one seed and identity D4 for a wiring check; this "
            "profile is explicitly ineligible for the Stage 8 exit gate"
        ),
    )
    parser.add_argument("--details", action="store_true")
    parser.add_argument(
        "--require-exit-gate",
        action="store_true",
        help="exit nonzero unless every Stage 8 evaluation gate passes",
    )
    parser.add_argument(
        "--noninferiority-tolerance",
        type=float,
        default=DEFAULT_NONINFERIORITY_TOLERANCE,
        help="maximum tolerated normal-vs-no-build score deficit",
    )
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.seeds <= 0:
        raise ValueError("--seeds must be positive")
    if args.horizon <= 0:
        raise ValueError("--horizon must be positive")
    if (
        not math.isfinite(args.noninferiority_tolerance)
        or args.noninferiority_tolerance < 0.0
    ):
        raise ValueError(
            "--noninferiority-tolerance must be finite and nonnegative"
        )

    seed_count = 1 if args.quick else args.seeds
    seeds = tuple(range(args.seed_start, args.seed_start + seed_count))
    symmetries = (0,) if args.quick else tuple(range(S.NUM_SYMS))
    bundle = K.load_checkpoint(args.checkpoint)
    if BR.config_from_curriculum_state(bundle.curriculum_state) is None:
        raise ValueError(
            "Stage 8 evaluation requires a Stage 8 build-curriculum checkpoint"
        )
    results = evaluate(
        bundle,
        seeds=seeds,
        symmetries=symmetries,
        horizon=args.horizon,
    )
    summary = summarize(
        results,
        expected_dimensions=R.COMPETITION_DIMENSIONS,
        expected_symmetries=symmetries,
        expected_seats=(0, 1),
        noninferiority_tolerance=args.noninferiority_tolerance,
    )
    profile_eligible = not args.quick and args.horizon >= DEFAULT_HORIZON
    gate = {
        "profile_eligible": profile_eligible,
        "coverage_complete": summary["coverage_complete"],
        "sample_sufficient": summary["sample_sufficiency"][
            "all_gate_samples_sufficient"
        ],
        "eligible_build_probability_noncollapsed": summary[
            "build_diagnostics"
        ]["probability_noncollapsed"],
        "selective_building": summary["selective_building"],
        "no_build_mask_enforced": summary["no_build_ablation"][
            "mask_enforced"
        ],
        "performance_noninferiority": summary[
            "noninferiority_demonstrated"
        ],
    }
    gate["passed"] = all(gate.values())
    report = {
        "checkpoint": str(args.checkpoint),
        "evaluation_profile": "quick" if args.quick else "full",
        "exit_gate_eligible": profile_eligible,
        "held_out_seeds": list(seeds),
        "dimensions": [list(value) for value in R.COMPETITION_DIMENSIONS],
        "d4_orientations": list(symmetries),
        "normal_seats": [0, 1],
        "horizon": args.horizon,
        "deterministic_policy": "greedy_joint_argmax",
        "baseline_contract": BASELINE_CONTRACT,
        "score_contract": SCORE_CONTRACT,
        "summary": summary,
        "stage8_exit_gate": gate,
    }
    if args.details:
        report["games"] = results
    print(json.dumps(report, sort_keys=True))
    return int(args.require_exit_gate and not gate["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
