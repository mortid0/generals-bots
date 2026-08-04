#!/usr/bin/env python3
"""Held-out, seat-swapped Stage 7 opening evaluation against ExpanderAgent."""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path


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
from training import checkpoint as K  # noqa: E402
from training import collector as R  # noqa: E402
from training import features as F  # noqa: E402
from training import learner as L  # noqa: E402
from training import memory as M  # noqa: E402
from training import network as N  # noqa: E402
from training import policy as P  # noqa: E402
from training import symmetry as S  # noqa: E402
from training import wire as W  # noqa: E402


MILESTONES = (25, 50, 75, 100)
DEFAULT_RETENTION_TOLERANCE = 0.05
DEFAULT_SEEDS = 8
MIN_INDEPENDENT_BOARDS_PER_GATE_BUCKET = 8
BASELINE_CONTRACT = "bundled_cpp_python_expander"

# Exact two-sided 95% Student-t critical values for 1..30 degrees of
# freedom. Evaluations normally use eight seeds (df=7); the tail entries make
# the helper useful for larger user-selected samples without adding SciPy to
# the training environment.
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


def _actor_action(params, frame, memory, seat, grid_dims, symmetry):
    inputs = F.actor_inputs(frame, memory, seat, grid_dims)
    inputs = S.transform_spatial_tree_dynamic(inputs, symmetry)
    outputs = N.actor_forward(params, inputs)
    distribution = P.make_dist(outputs, inputs.move_mask8, inputs.build_mask)
    canonical = P.greedy(distribution)
    return S.transform_action_dynamic(
        canonical,
        S.INVERSE_ARR[symmetry],
        F.ACTOR_BOARD_SIZE,
        F.ACTOR_BOARD_SIZE,
    )


_ACTOR_ACTION = jax.jit(_actor_action)


def _transition(env, state, actions):
    if env.build_castles:
        state, actions = BC.apply_build_actions(state, actions)
    if env.deathtouch_turn is not None:
        return DT.step(state, actions, env.deathtouch_turn)
    return game.step(state, actions)


def _bundled_expander_action(frame, grid_dims):
    """Mirror the frozen deterministic Python/C++ expander contract."""
    height, width = map(int, np.asarray(grid_dims))
    type_grid = np.asarray(frame.type_grid)
    owner_grid = np.asarray(frame.owner_grid)
    army_grid = np.asarray(frame.army_grid)
    best_score = -1.0
    best_action = None
    first_valid = None
    directions = ((-1, 0), (1, 0), (0, -1), (0, 1))

    for row in range(height):
        for col in range(width):
            if owner_grid[row, col] != W.OWNER_ME:
                continue
            source_army = int(army_grid[row, col])
            if source_army <= 1:
                continue
            for direction, (delta_row, delta_col) in enumerate(directions):
                next_row = row + delta_row
                next_col = col + delta_col
                if not (0 <= next_row < height and 0 <= next_col < width):
                    continue
                destination_type = int(type_grid[next_row, next_col])
                if destination_type in (
                    W.TYPE_MOUNTAIN,
                    W.TYPE_STRUCTURE_IN_FOG,
                ):
                    continue
                action = (P.ENGINE_KIND_MOVE, row, col, direction, 0)
                if first_valid is None:
                    first_valid = action
                destination_army = int(army_grid[next_row, next_col])
                if source_army <= destination_army + 1:
                    continue
                destination_owner = int(owner_grid[next_row, next_col])
                opponent = destination_owner == W.OWNER_OPP
                visible_neutral = (
                    destination_owner == W.OWNER_NEUTRAL
                    and destination_type not in (
                        W.TYPE_FOG,
                        W.TYPE_STRUCTURE_IN_FOG,
                    )
                )
                score = float(source_army)
                if opponent or visible_neutral:
                    score *= 10.0
                if opponent:
                    score *= 2.0
                if score > best_score:
                    best_score = score
                    best_action = action

    selected = best_action if best_action is not None else first_valid
    if selected is None:
        selected = (P.ENGINE_KIND_PASS, 0, 0, 0, 0)
    return jnp.asarray(selected, dtype=jnp.int32)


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


def _move_metadata(state, seat: int, action) -> tuple[bool, bool, tuple, tuple]:
    action = np.asarray(action, dtype=np.int32)
    if int(action[0]) != P.ENGINE_KIND_MOVE:
        return False, False, (-1, -1), (-1, -1)
    source = (int(action[1]), int(action[2]))
    direction = int(action[3])
    offset = np.asarray(game.DIRECTIONS[direction])
    destination = (source[0] + int(offset[0]), source[1] + int(offset[1]))
    height, width = state.armies.shape
    reinforcement = (
        0 <= destination[0] < height
        and 0 <= destination[1] < width
        and bool(state.ownership[seat, destination[0], destination[1]])
    )
    return True, reinforcement, source, destination


def _topology(state) -> tuple[str, ...]:
    height, width = map(int, np.asarray(state.grid_dims))
    mountain_fraction = float(
        np.mean(np.asarray(state.mountains[:height, :width]), dtype=np.float64)
    )
    aspect = "square" if height == width else (
        "portrait" if height > width else "landscape"
    )
    obstacle = "open" if mountain_fraction < 0.22 else (
        "mixed" if mountain_fraction < 0.23 else "dense"
    )
    return (
        f"dimension:{height}x{width}",
        f"aspect:{aspect}",
        f"obstacles:{obstacle}",
    )


def play_opening(
    env,
    initial_state,
    actor_params,
    *,
    actor_seat: int,
    symmetry: int,
    horizon: int,
) -> dict:
    state = initial_state
    memory = None
    previous_edge = None
    land_at_turn = {}
    actions_taken = moves = passes = reinforcements = reversals = new_cells = 0

    for turn in range(horizon):
        observations = [game.get_observation(state, seat) for seat in range(2)]
        actor_observation = observations[actor_seat]
        frame = W.encode_wire(actor_observation)
        if memory is None:
            memory = M.init_from_frame(frame)
        else:
            memory = M.update(memory, frame)
        actor_action = _ACTOR_ACTION(
            actor_params,
            frame,
            memory,
            jnp.int32(actor_seat),
            state.grid_dims,
            jnp.int32(symmetry),
        )
        baseline_seat = 1 - actor_seat
        baseline_frame = W.encode_wire(observations[baseline_seat])
        baseline_action = _bundled_expander_action(
            baseline_frame, state.grid_dims
        )
        actions = [None, None]
        actions[actor_seat] = actor_action
        actions[baseline_seat] = baseline_action
        actions = jnp.stack(actions)

        actions_taken += 1
        moved, reinforcing, source, destination = _move_metadata(
            state, actor_seat, actor_action
        )
        destination_was_owned = False
        if moved:
            row, col = destination
            if (
                0 <= row < state.armies.shape[0]
                and 0 <= col < state.armies.shape[1]
            ):
                destination_was_owned = bool(
                    state.ownership[actor_seat, row, col]
                )
        if moved:
            moves += 1
            reinforcements += int(reinforcing)
            if previous_edge == (destination, source):
                reversals += 1
            previous_edge = (source, destination)
        else:
            passes += int(np.asarray(actor_action)[0] == P.ENGINE_KIND_PASS)
            previous_edge = None

        state, info = _transition(env, state, actions)
        after = _land(state)
        if moved:
            row, col = destination
            if (
                0 <= row < state.armies.shape[0]
                and 0 <= col < state.armies.shape[1]
            ):
                new_cells += int(
                    not destination_was_owned
                    and bool(state.ownership[actor_seat, row, col])
                )
        current_turn = int(state.time)
        if current_turn in MILESTONES:
            land_at_turn[str(current_turn)] = int(after[actor_seat])
        if bool(info.is_done):
            break

    final_land = _land(state)
    for milestone in MILESTONES:
        land_at_turn.setdefault(str(milestone), int(final_land[actor_seat]))
    playable = max(_playable(initial_state), 1)
    score = float(
        (final_land[actor_seat] - final_land[1 - actor_seat]) / playable
    )
    return {
        "score": score,
        "actor_seat": actor_seat,
        "symmetry": symmetry,
        "land_at_turn": land_at_turn,
        "new_cells_per_move": new_cells / max(moves, 1),
        "pass_rate": passes / max(actions_taken, 1),
        "reinforcement_rate": reinforcements / max(moves, 1),
        "reinforcement_loop_rate": reversals / max(moves, 1),
        "topology": (*_topology(initial_state), f"d4:{symmetry}"),
    }


def _student_t_critical_95(degrees_of_freedom: int) -> float:
    if degrees_of_freedom < 1:
        raise ValueError("Student-t confidence interval requires positive df")
    if degrees_of_freedom <= len(_T_CRITICAL_95):
        return _T_CRITICAL_95[degrees_of_freedom - 1]

    # Between tabulated values, use the next-smaller df. Its larger critical
    # value is a conservative interpolation for the confidence gate.
    critical = _T_CRITICAL_95[-1]
    for tabulated_df, candidate in _T_CRITICAL_95_TAIL:
        if degrees_of_freedom < tabulated_df:
            return critical
        critical = candidate
    return critical


def _confidence_interval(values) -> tuple[float, float, float]:
    values = np.asarray(values, dtype=np.float64)
    mean = float(np.mean(values)) if values.size else 0.0
    if values.size <= 1:
        return mean, mean, mean
    critical = _student_t_critical_95(values.size - 1)
    half_width = (
        critical * float(np.std(values, ddof=1)) / math.sqrt(values.size)
    )
    return mean, mean - half_width, mean + half_width


def _clustered_values(indexed_results):
    clusters = defaultdict(list)
    for index, result in indexed_results:
        cluster = result.get("case_id", f"result:{index}")
        clusters[cluster].append(result["score"])
    return [float(np.mean(values)) for values in clusters.values()]


def summarize(
    results,
    *,
    expected_dimensions=None,
    expected_symmetries=None,
    min_independent_boards=MIN_INDEPENDENT_BOARDS_PER_GATE_BUCKET,
) -> dict:
    if not results:
        raise ValueError("opening evaluation requires at least one result")
    if (
        type(min_independent_boards) is not int
        or min_independent_boards <= 0
    ):
        raise ValueError("min_independent_boards must be a positive integer")
    indexed = list(enumerate(results))
    clustered_scores = _clustered_values(indexed)
    mean, low, high = _confidence_interval(clustered_scores)
    topology = defaultdict(list)
    dimension_d4 = defaultdict(list)
    for index, result in indexed:
        dimension = next(
            bucket
            for bucket in result["topology"]
            if bucket.startswith("dimension:")
        )
        symmetry = next(
            bucket
            for bucket in result["topology"]
            if bucket.startswith("d4:")
        )
        dimension_d4[f"{dimension}|{symmetry}"].append((index, result))
        for bucket in result["topology"]:
            topology[bucket].append((index, result))
    topology_summary = {}
    for bucket, selected in sorted(topology.items()):
        values = _clustered_values(selected)
        bucket_mean, bucket_low, bucket_high = _confidence_interval(values)
        topology_summary[bucket] = {
            "openings": len(selected),
            "independent_boards": len(values),
            "mean_score": bucket_mean,
            "ci95": [bucket_low, bucket_high],
            "gate_sample_sufficient": (
                len(values) >= min_independent_boards
            ),
        }
    dimension_d4_summary = {}
    for bucket, selected in sorted(dimension_d4.items()):
        values = _clustered_values(selected)
        bucket_mean, bucket_low, bucket_high = _confidence_interval(values)
        dimension_d4_summary[bucket] = {
            "openings": len(selected),
            "independent_boards": len(values),
            "mean_score": bucket_mean,
            "ci95": [bucket_low, bucket_high],
            "gate_sample_sufficient": (
                len(values) >= min_independent_boards
            ),
        }

    if expected_dimensions is None:
        dimension_labels = sorted(
            label for label in topology if label.startswith("dimension:")
        )
    else:
        dimension_labels = [
            f"dimension:{height}x{width}"
            for height, width in expected_dimensions
        ]
    if expected_symmetries is None:
        symmetry_labels = sorted(
            label for label in topology if label.startswith("d4:")
        )
    else:
        symmetry_labels = [f"d4:{int(value)}" for value in expected_symmetries]
    missing_dimensions = [
        label for label in dimension_labels if label not in topology_summary
    ]
    missing_symmetries = [
        label for label in symmetry_labels if label not in topology_summary
    ]
    combination_labels = [
        f"{dimension}|{symmetry}"
        for dimension in dimension_labels
        for symmetry in symmetry_labels
    ]
    missing_combinations = [
        label
        for label in combination_labels
        if label not in dimension_d4_summary
    ]
    undersampled_dimensions = [
        label
        for label in dimension_labels
        if label in topology_summary
        and not topology_summary[label]["gate_sample_sufficient"]
    ]
    undersampled_symmetries = [
        label
        for label in symmetry_labels
        if label in topology_summary
        and not topology_summary[label]["gate_sample_sufficient"]
    ]
    undersampled_combinations = [
        label
        for label in combination_labels
        if label in dimension_d4_summary
        and not dimension_d4_summary[label]["gate_sample_sufficient"]
    ]
    overall_sample_sufficient = (
        len(clustered_scores) >= min_independent_boards
    )
    dimension_gate = not missing_dimensions and all(
        topology_summary[label]["gate_sample_sufficient"]
        and topology_summary[label]["ci95"][0] > 0.0
        for label in dimension_labels
    )
    symmetry_gate = not missing_symmetries and all(
        topology_summary[label]["gate_sample_sufficient"]
        and topology_summary[label]["ci95"][0] > 0.0
        for label in symmetry_labels
    )
    combination_gate = not missing_combinations and all(
        dimension_d4_summary[label]["gate_sample_sufficient"]
        and dimension_d4_summary[label]["ci95"][0] > 0.0
        for label in combination_labels
    )
    coverage_complete = not (
        missing_dimensions or missing_symmetries or missing_combinations
    )
    return {
        "openings": len(results),
        "independent_boards": len(clustered_scores),
        "mean_score_vs_expander": mean,
        "score_ci95": [low, high],
        "coverage_complete": coverage_complete,
        "missing_dimensions": missing_dimensions,
        "missing_d4_orientations": missing_symmetries,
        "missing_dimension_d4_buckets": missing_combinations,
        "sample_sufficiency": {
            "minimum_independent_boards_per_gate_bucket": (
                min_independent_boards
            ),
            "overall_sample_sufficient": overall_sample_sufficient,
            "undersampled_dimensions": undersampled_dimensions,
            "undersampled_d4_orientations": undersampled_symmetries,
            "undersampled_dimension_d4_buckets": undersampled_combinations,
            "all_gate_samples_sufficient": (
                overall_sample_sufficient
                and coverage_complete
                and not undersampled_dimensions
                and not undersampled_symmetries
                and not undersampled_combinations
            ),
        },
        "all_dimension_buckets_positive": dimension_gate,
        "all_d4_buckets_positive": symmetry_gate,
        "all_dimension_d4_buckets_positive": combination_gate,
        "materially_exceeds_expander": (
            overall_sample_sufficient
            and low > 0.0
            and dimension_gate
            and symmetry_gate
            and combination_gate
        ),
        "land_at_turn": {
            str(milestone): float(
                np.mean(
                    [result["land_at_turn"][str(milestone)] for result in results]
                )
            )
            for milestone in MILESTONES
        },
        "new_cells_per_move": float(
            np.mean([result["new_cells_per_move"] for result in results])
        ),
        "pass_rate": float(np.mean([result["pass_rate"] for result in results])),
        "reinforcement_rate": float(
            np.mean([result["reinforcement_rate"] for result in results])
        ),
        "reinforcement_loop_rate": float(
            np.mean([result["reinforcement_loop_rate"] for result in results])
        ),
        "topology_buckets": topology_summary,
        "dimension_d4_buckets": dimension_d4_summary,
    }


def evaluate(bundle, *, seeds, symmetries, horizon):
    if any(seed == bundle.run_provenance.initial_seed for seed in seeds):
        raise ValueError("held-out seeds must exclude the training initial seed")
    env = GeneralsEnv(mode="competition", pool_size=16)
    results = []
    for height, width in R.COMPETITION_DIMENSIONS:
        for seed in seeds:
            board_key = jrandom.fold_in(jrandom.PRNGKey(seed), height * 32 + width)
            initial = env._make_single_state_fixed(board_key, height, width)
            for symmetry in symmetries:
                for actor_seat in (0, 1):
                    result = play_opening(
                        env,
                        initial,
                        bundle.learner_state.actor_params,
                        actor_seat=actor_seat,
                        symmetry=symmetry,
                        horizon=horizon,
                    )
                    result["seed"] = seed
                    result["dimension"] = [height, width]
                    result["case_id"] = f"{height}x{width}:{seed}"
                    results.append(result)
    return results


def _validate_retention_reference(current, reference) -> tuple[int, int]:
    """Require an earlier checkpoint from the same immutable run lineage."""
    comparisons = (
        ("run provenance", current.run_provenance, reference.run_provenance),
        ("PPO config", current.config, reference.config),
        (
            "curriculum state",
            current.curriculum_state,
            reference.curriculum_state,
        ),
    )
    mismatched = [
        name for name, current_value, reference_value in comparisons
        if current_value != reference_value
    ]
    if mismatched:
        raise ValueError(
            "reference checkpoint must share the current run lineage: "
            + ", ".join(mismatched)
        )
    current_steps = L.environment_steps_to_int(
        current.learner_state.environment_steps
    )
    reference_steps = L.environment_steps_to_int(
        reference.learner_state.environment_steps
    )
    if reference_steps >= current_steps:
        raise ValueError(
            "reference checkpoint must be strictly earlier than the current "
            f"checkpoint: reference={reference_steps}, current={current_steps}"
        )
    return current_steps, reference_steps


def _summarize_retention(results, reference_results, tolerance) -> dict:
    """Return clustered paired noninferiority evidence for two evaluations."""
    clustered_deltas = defaultdict(list)
    try:
        paired = zip(results, reference_results, strict=True)
        for current, previous in paired:
            if current["case_id"] != previous["case_id"]:
                raise RuntimeError("reference evaluation case order mismatch")
            clustered_deltas[current["case_id"]].append(
                current["score"] - previous["score"]
            )
    except ValueError as error:
        raise RuntimeError("reference evaluation result count mismatch") from error
    deltas = [float(np.mean(values)) for values in clustered_deltas.values()]
    delta_mean, delta_low, delta_high = _confidence_interval(deltas)
    sample_sufficient = (
        len(deltas) >= MIN_INDEPENDENT_BOARDS_PER_GATE_BUCKET
    )
    result = {
        "independent_boards": len(deltas),
        "noninferiority_tolerance": tolerance,
        "mean_score_delta": delta_mean,
        "delta_ci95": [delta_low, delta_high],
        "minimum_independent_boards": (
            MIN_INDEPENDENT_BOARDS_PER_GATE_BUCKET
        ),
        "sample_sufficient": sample_sufficient,
        "retention_demonstrated": (
            sample_sufficient and delta_low >= -tolerance
        ),
        "catastrophic_erasure": (
            sample_sufficient and delta_high < -tolerance
        ),
    }
    result["inconclusive"] = not (
        result["retention_demonstrated"] or result["catastrophic_erasure"]
    )
    return result


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--reference-checkpoint", type=Path)
    parser.add_argument("--seed-start", type=int, default=30_000_000)
    parser.add_argument("--seeds", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--horizon", type=int, choices=range(80, 101), default=100)
    parser.add_argument(
        "--quick",
        action="store_true",
        help=(
            "evaluate one seed and identity D4 for a fast wiring check; "
            "this profile is intentionally ineligible for the exit gate"
        ),
    )
    parser.add_argument("--details", action="store_true")
    parser.add_argument(
        "--require-exit-gate",
        action="store_true",
        help="exit nonzero unless gameplay and retention gates both pass",
    )
    parser.add_argument(
        "--retention-tolerance",
        type=float,
        default=DEFAULT_RETENTION_TOLERANCE,
        help="maximum tolerated normalized-land-score regression",
    )
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.seeds <= 0:
        raise ValueError("--seeds must be positive")
    if (
        not math.isfinite(args.retention_tolerance)
        or args.retention_tolerance < 0.0
    ):
        raise ValueError("--retention-tolerance must be finite and nonnegative")
    seed_count = 1 if args.quick else args.seeds
    seeds = tuple(range(args.seed_start, args.seed_start + seed_count))
    symmetries = (0,) if args.quick else tuple(range(S.NUM_SYMS))
    bundle = K.load_checkpoint(args.checkpoint)
    results = evaluate(
        bundle, seeds=seeds, symmetries=symmetries, horizon=args.horizon
    )
    report = {
        "checkpoint": str(args.checkpoint),
        "evaluation_profile": "quick" if args.quick else "full",
        "held_out_seeds": list(seeds),
        "dimensions": [list(value) for value in R.COMPETITION_DIMENSIONS],
        "d4_orientations": list(symmetries),
        "horizon": args.horizon,
        "baseline_contract": BASELINE_CONTRACT,
        "summary": summarize(
            results,
            expected_dimensions=R.COMPETITION_DIMENSIONS,
            expected_symmetries=symmetries,
        ),
    }
    if args.reference_checkpoint is not None:
        reference = K.load_checkpoint(args.reference_checkpoint)
        current_steps, reference_steps = _validate_retention_reference(
            bundle, reference
        )
        reference_results = evaluate(
            reference,
            seeds=seeds,
            symmetries=symmetries,
            horizon=args.horizon,
        )
        report["fine_tuning_retention"] = {
            "reference_checkpoint": str(args.reference_checkpoint),
            "current_environment_steps": current_steps,
            "reference_environment_steps": reference_steps,
            **_summarize_retention(
                results, reference_results, args.retention_tolerance
            ),
        }
    report["stage7_exit_gate"] = {
        "gameplay": report["summary"]["materially_exceeds_expander"],
        "retention_evaluated": "fine_tuning_retention" in report,
        "retention": report.get("fine_tuning_retention", {}).get(
            "retention_demonstrated", False
        ),
    }
    report["stage7_exit_gate"]["passed"] = all(
        report["stage7_exit_gate"].values()
    )
    if args.details:
        report["openings"] = results
    print(json.dumps(report, sort_keys=True))
    return int(
        args.require_exit_gate and not report["stage7_exit_gate"]["passed"]
    )


if __name__ == "__main__":
    raise SystemExit(main())
