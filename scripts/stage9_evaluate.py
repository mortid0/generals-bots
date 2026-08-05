#!/usr/bin/env python3
"""Paired held-out Stage 9 evaluation of resolver-on versus policy-only.

Each held-out board is advanced by deterministic same-checkpoint self-play to
an exact pre-action continuation. That complete physical/wire/memory context
is reused for every D4 orientation and both resolver seat assignments. The
opponent always uses the same checkpoint without the tactical layer.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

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
from training import deathtouch_reservoir as DR  # noqa: E402
from training import features as F  # noqa: E402
from training import memory as M  # noqa: E402
from training import network as N  # noqa: E402
from training import policy as P  # noqa: E402
from training import symmetry as S  # noqa: E402
from training import tactical as T  # noqa: E402
from training import wire as W  # noqa: E402

DEFAULT_SEED_START = 50_000_000
DEFAULT_SEEDS = 8
DEFAULT_SEED_ATTEMPT_MULTIPLIER = 8
DEFAULT_START_TURN = 750
DEFAULT_END_TURN = 900
DEFAULT_IMPROVEMENT_MARGIN = 0.05
DEFAULT_MIN_INDEPENDENT_BOARDS = 8

BASELINE_CONTRACT = "same_checkpoint_policy_without_tactical_resolver"
CONTINUATION_CONTRACT = "identity_d4_policy_self_play_exact_wire_memory"
SCORE_CONTRACT = "terminal_win_loss_draw_else_normalized_land_margin"
SEED_SELECTION_CONTRACT = (
    "ordered_dimension_consecutive_uint32_scan_excluding_training_seed"
)

_T_CRITICAL_95 = (
    12.706204736, 4.302652730, 3.182446305, 2.776445105, 2.570581836,
    2.446911851, 2.364624252, 2.306004135, 2.262157163, 2.228138852,
    2.200985160, 2.178812830, 2.160368656, 2.144786688, 2.131449546,
    2.119905299, 2.109815578, 2.100922040, 2.093024054, 2.085963447,
    2.079613845, 2.073873068, 2.068657610, 2.063898562, 2.059538553,
    2.055529439, 2.051830516, 2.048407142, 2.045229642, 2.042272456,
)
_T_CRITICAL_95_TAIL = (
    (40, 2.021075390), (60, 2.000297822), (80, 1.990063421),
    (100, 1.983971519), (120, 1.979930405), (200, 1.971896224),
    (500, 1.964719838), (1_000, 1.962339081),
    (10_000, 1.960201240), (100_000, 1.959987708),
)

RESULT_FIELDS = frozenset(
    {
        "case_id", "continuation_sha256", "seed", "dimension", "symmetry",
        "resolver_seat", "continuation_turn", "evaluation_end_turn", "score",
        "winner", "is_done", "terminal_draw", "truncated", "turns_played",
        "final_land_margin", "resolver_engagements", "resolver_overrides",
        "resolver_override_rate", "resolver_action_legal",
    }
)
SEED_SELECTION_FIELDS = frozenset(
    {
        "dimension",
        "requested_qualifying_continuations",
        "candidate_seed_start",
        "max_attempts",
        "attempted_seeds",
        "selected_seeds",
        "rejected_seeds",
        "quota_filled",
        "exhaustion_reason",
    }
)
REJECTED_SEED_FIELDS = frozenset({"seed", "reason", "reached_turn"})
REJECTION_TRAINING_SEED = "training_seed_excluded"
REJECTION_TERMINATED_EARLY = "terminated_before_continuation"


@dataclass(frozen=True)
class Continuation:
    """Exact post-observation context at one held-out pre-action turn."""

    state: Any
    frames: tuple[Any, Any]
    memories: tuple[Any, Any]
    turn: int
    sha256: str


@dataclass(frozen=True)
class EvaluationBatch:
    """Completed paired games and deterministic seed-selection records."""

    results: list[dict[str, Any]]
    seed_selection: list[dict[str, Any]]


class ContinuationUnavailable(RuntimeError):
    def __init__(self, reached_turn: int, message: str):
        super().__init__(message)
        self.reached_turn = int(reached_turn)


def _actor_action(params, frame, memory, seat, grid_dims, symmetry):
    inputs = F.actor_inputs(frame, memory, seat, grid_dims)
    canonical_inputs = S.transform_spatial_tree_dynamic(inputs, symmetry)
    outputs = N.actor_forward(params, canonical_inputs)
    dist = P.make_dist(
        outputs, canonical_inputs.move_mask8, canonical_inputs.build_mask
    )
    canonical = P.greedy(dist)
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


def _active_mask(state):
    rows = jnp.arange(state.armies.shape[0])[:, None]
    cols = jnp.arange(state.armies.shape[1])[None, :]
    return (rows < state.grid_dims[0]) & (cols < state.grid_dims[1])


def _known_mask(frame, state):
    visible = (frame.type_grid != W.TYPE_FOG) & (
        frame.type_grid != W.TYPE_STRUCTURE_IN_FOG
    )
    return visible & _active_mask(state)


def _observe(env, state, seat: int, memory):
    observation = (
        game.get_full_observation(state, seat)
        if env.perfect_info
        else game.get_observation(state, seat)
    )
    frame = W.encode_wire(observation)
    memory = M.init_from_frame(frame) if memory is None else M.update(memory, frame)
    return frame, memory


def _context_sha256(state, frames, memories) -> str:
    """Fingerprint the complete paired continuation context."""
    digest = hashlib.sha256(b"stage9-held-out-continuation-v1\0")
    for leaf in jax.tree.leaves((state, frames, memories)):
        value = np.asarray(jax.device_get(leaf))
        dtype = value.dtype.str.encode("ascii")
        digest.update(struct.pack("<I", len(dtype)))
        digest.update(dtype)
        digest.update(struct.pack("<I", value.ndim))
        for extent in value.shape:
            digest.update(struct.pack("<Q", int(extent)))
        digest.update(np.ascontiguousarray(value).tobytes(order="C"))
    return digest.hexdigest()


def generate_continuation(
    env, initial_state, actor_params, *, start_turn: int
) -> Continuation:
    """Advance genuine policy-only self-play, stopping before start-turn acts."""
    state = initial_state
    memories = [None, None]
    while True:
        frames = [None, None]
        for seat in (0, 1):
            frames[seat], memories[seat] = _observe(
                env, state, seat, memories[seat]
            )
        current_turn = int(state.time)
        if current_turn == start_turn:
            frame_pair = (frames[0], frames[1])
            memory_pair = (memories[0], memories[1])
            return Continuation(
                state=state,
                frames=frame_pair,
                memories=memory_pair,
                turn=current_turn,
                sha256=_context_sha256(state, frame_pair, memory_pair),
            )
        if current_turn > start_turn:
            raise RuntimeError("continuation generation skipped its target turn")
        actions = jnp.stack(
            [
                _ACTOR_ACTION(
                    actor_params,
                    frames[seat],
                    memories[seat],
                    jnp.int32(seat),
                    state.grid_dims,
                    jnp.int32(0),
                )
                for seat in (0, 1)
            ]
        )
        state, info = _transition(env, state, actions)
        if bool(info.is_done):
            raise ContinuationUnavailable(
                current_turn,
                "policy-only trajectory terminated before the continuation turn",
            )


def _land(state) -> np.ndarray:
    active = _active_mask(state)
    return np.asarray(
        jnp.sum(state.ownership & active[None, :, :], axis=(-2, -1)),
        dtype=np.int64,
    )


def _playable(state) -> int:
    return int(jnp.sum(_active_mask(state) & state.passable))


def _score_for_seat(
    *, winner: int, is_done: bool, land_margin: float, seat: int
) -> float:
    """Terminal draws score zero; land margin is only a horizon fallback."""
    if is_done:
        if winner < 0:
            return 0.0
        return 1.0 if winner == seat else -1.0
    return float(land_margin)


def play_continuation(
    env,
    continuation: Continuation,
    actor_params,
    *,
    resolver_seat: int,
    symmetry: int,
    end_turn: int,
) -> dict[str, Any]:
    """Play resolver-on against policy-only from an exact continuation."""
    if resolver_seat not in (0, 1):
        raise ValueError("resolver_seat must be 0 or 1")
    if not 0 <= symmetry < S.NUM_SYMS:
        raise ValueError("symmetry must lie in [0, 7]")
    if end_turn < continuation.turn:
        raise ValueError("end_turn must not precede the continuation turn")

    state = continuation.state
    frames = [continuation.frames[0], continuation.frames[1]]
    memories = [continuation.memories[0], continuation.memories[1]]
    initial_playable = max(_playable(state), 1)
    engagements = overrides = turns_played = 0
    final_info = None

    while int(state.time) <= end_turn:
        actions = []
        for seat in (0, 1):
            fallback = _ACTOR_ACTION(
                actor_params,
                frames[seat],
                memories[seat],
                jnp.int32(seat),
                state.grid_dims,
                jnp.int32(symmetry),
            )
            if not bool(
                T.is_action_legal(
                    state, seat, fallback, build_enabled=env.build_castles
                )
            ):
                raise RuntimeError("policy emitted an illegal action")
            action = fallback
            if seat == resolver_seat:
                decision = T.resolve_tactical_action(
                    state,
                    jnp.int32(seat),
                    fallback,
                    known_mask=_known_mask(frames[seat], state),
                    enemy_general_known=jnp.any(
                        memories[seat].enemy_general
                    ),
                    deathtouch_turn=(
                        T.DEATHTOUCH_TURN
                        if env.deathtouch_turn is None
                        else env.deathtouch_turn
                    ),
                    build_enabled=env.build_castles,
                )
                action = decision.action
                engagements += int(decision.engaged)
                overrides += int(decision.overrode_fallback)
                if not bool(
                    T.is_action_legal(
                        state, seat, action, build_enabled=env.build_castles
                    )
                ):
                    raise RuntimeError(
                        "tactical resolver emitted an illegal action"
                    )
            actions.append(action)

        state, final_info = _transition(env, state, jnp.stack(actions))
        turns_played += 1
        if bool(final_info.is_done) or int(state.time) > end_turn:
            break
        for seat in (0, 1):
            frames[seat], memories[seat] = _observe(
                env, state, seat, memories[seat]
            )

    if final_info is None:
        raise RuntimeError("evaluation executed no continuation transition")
    is_done = bool(final_info.is_done)
    winner = int(final_info.winner) if is_done else -1
    land = _land(state)
    land_margin = float(
        (land[resolver_seat] - land[1 - resolver_seat]) / initial_playable
    )
    score = _score_for_seat(
        winner=winner,
        is_done=is_done,
        land_margin=land_margin,
        seat=resolver_seat,
    )
    return {
        "score": score,
        "winner": winner,
        "is_done": is_done,
        "terminal_draw": bool(is_done and winner < 0),
        "truncated": not is_done,
        "turns_played": turns_played,
        "final_land_margin": land_margin,
        "resolver_engagements": engagements,
        "resolver_overrides": overrides,
        "resolver_override_rate": (
            overrides / engagements if engagements else 0.0
        ),
        "resolver_action_legal": True,
    }


def evaluate(
    bundle,
    *,
    seed_start: int,
    requested_seed_count: int,
    max_seed_attempts: int,
    symmetries,
    start_turn: int = DEFAULT_START_TURN,
    end_turn: int = DEFAULT_END_TURN,
) -> EvaluationBatch:
    """Select qualifying held-out continuations and evaluate exact pairs."""
    symmetries = tuple(int(symmetry) for symmetry in symmetries)
    for name, value in (
        ("seed_start", seed_start),
        ("requested_seed_count", requested_seed_count),
        ("max_seed_attempts", max_seed_attempts),
    ):
        if type(value) is not int:
            raise TypeError(f"{name} must be an integer")
    if requested_seed_count <= 0:
        raise ValueError("requested_seed_count must be positive")
    if max_seed_attempts <= 0:
        raise ValueError("max_seed_attempts must be positive")
    if seed_start < 0 or seed_start > 0xFFFFFFFF:
        raise ValueError("held-out candidate seed_start must fit uint32")
    if not symmetries or len(set(symmetries)) != len(symmetries):
        raise ValueError("evaluation requires unique D4 orientations")
    if any(not 0 <= symmetry < S.NUM_SYMS for symmetry in symmetries):
        raise ValueError("D4 orientations must lie in [0, 7]")
    if type(start_turn) is not int or type(end_turn) is not int:
        raise TypeError("start_turn and end_turn must be integers")
    if start_turn < 0 or end_turn < start_turn:
        raise ValueError("evaluation requires 0 <= start_turn <= end_turn")

    training_seed = _exact_int(
        bundle.run_provenance.initial_seed, "checkpoint training seed"
    )
    if not 0 <= training_seed <= 0xFFFFFFFF:
        raise ValueError("checkpoint training seed must fit uint32")
    env = GeneralsEnv(mode="competition", pool_size=16)
    results: list[dict[str, Any]] = []
    seed_selection: list[dict[str, Any]] = []
    for height, width in R.COMPETITION_DIMENSIONS:
        attempted: list[int] = []
        selected: list[int] = []
        rejected: list[dict[str, Any]] = []
        seed = seed_start
        while (
            len(selected) < requested_seed_count
            and len(attempted) < max_seed_attempts
            and seed <= 0xFFFFFFFF
        ):
            if seed == training_seed:
                rejected.append(
                    {
                        "seed": seed,
                        "reason": REJECTION_TRAINING_SEED,
                        "reached_turn": None,
                    }
                )
                seed += 1
                continue
            attempted.append(seed)
            board_key = jrandom.fold_in(
                jrandom.PRNGKey(seed), height * 32 + width
            )
            initial = env._make_single_state_fixed(board_key, height, width)
            case_id = f"{height}x{width}:{seed}"
            try:
                continuation = generate_continuation(
                    env,
                    initial,
                    bundle.learner_state.actor_params,
                    start_turn=start_turn,
                )
            except ContinuationUnavailable as error:
                rejected.append(
                    {
                        "seed": seed,
                        "reason": REJECTION_TERMINATED_EARLY,
                        "reached_turn": error.reached_turn,
                    }
                )
                seed += 1
                continue
            selected.append(seed)
            for symmetry in symmetries:
                for resolver_seat in (0, 1):
                    result = play_continuation(
                        env,
                        continuation,
                        bundle.learner_state.actor_params,
                        resolver_seat=resolver_seat,
                        symmetry=symmetry,
                        end_turn=end_turn,
                    )
                    result.update(
                        {
                            "case_id": case_id,
                            "continuation_sha256": continuation.sha256,
                            "seed": seed,
                            "dimension": [height, width],
                            "symmetry": symmetry,
                            "resolver_seat": resolver_seat,
                            "continuation_turn": continuation.turn,
                            "evaluation_end_turn": end_turn,
                        }
                    )
                    results.append(result)
            seed += 1
        quota_filled = len(selected) == requested_seed_count
        seed_selection.append(
            {
                "dimension": [height, width],
                "requested_qualifying_continuations": requested_seed_count,
                "candidate_seed_start": seed_start,
                "max_attempts": max_seed_attempts,
                "attempted_seeds": attempted,
                "selected_seeds": selected,
                "rejected_seeds": rejected,
                "quota_filled": quota_filled,
                "exhaustion_reason": (
                    None
                    if quota_filled
                    else (
                        "uint32_exhausted"
                        if seed > 0xFFFFFFFF
                        else "attempt_limit"
                    )
                ),
            }
        )
    return EvaluationBatch(results, seed_selection)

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
    if values.ndim != 1:
        raise ValueError("confidence interval values must be one-dimensional")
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


def _finite_number(value, context: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise TypeError(f"{context} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{context} must be finite")
    return result


def _exact_int(value, context: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, np.integer)
    ):
        raise TypeError(f"{context} must be an integer")
    return int(value)


def _exact_bool(value, context: str) -> bool:
    if not isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{context} must be a bool")
    return bool(value)


def validate_seed_selection(
    seed_selection,
    *,
    expected_dimensions,
    requested_seed_count: int,
    seed_start: int,
    max_seed_attempts: int,
    training_seed: int,
    start_turn: int,
):
    """Validate the auditable seed scan and return its exact board manifest."""
    if type(seed_selection) is not list:
        raise TypeError("seed_selection must be a list")
    for name, value in (
        ("requested_seed_count", requested_seed_count),
        ("seed_start", seed_start),
        ("max_seed_attempts", max_seed_attempts),
        ("training_seed", training_seed),
        ("start_turn", start_turn),
    ):
        if type(value) is not int:
            raise TypeError(f"{name} must be an integer")
    if requested_seed_count <= 0 or max_seed_attempts <= 0:
        raise ValueError("seed quota and attempt bound must be positive")
    if not 0 <= seed_start <= 0xFFFFFFFF:
        raise ValueError("seed_start must fit uint32")
    if not 0 <= training_seed <= 0xFFFFFFFF:
        raise ValueError("training_seed must fit uint32")
    if start_turn < 0:
        raise ValueError("start_turn must be nonnegative")

    dimensions = []
    for value in expected_dimensions:
        if type(value) not in (list, tuple) or len(value) != 2:
            raise ValueError("each expected dimension must contain two integers")
        dimensions.append(
            tuple(_exact_int(item, "expected dimension") for item in value)
        )
    dimensions = tuple(dimensions)
    if not dimensions or len(set(dimensions)) != len(dimensions):
        raise ValueError("expected dimensions must be nonempty and unique")
    if len(seed_selection) != len(dimensions):
        raise ValueError("seed_selection must contain every ordered dimension")

    expected_cases = []
    rejected_total = 0
    for index, (record, expected_dimension) in enumerate(
        zip(seed_selection, dimensions, strict=True)
    ):
        context = f"seed_selection[{index}]"
        if type(record) is not dict:
            raise TypeError(f"{context} must be an object")
        actual_fields = set(record)
        if actual_fields != SEED_SELECTION_FIELDS:
            raise ValueError(
                f"{context} fields mismatch: "
                f"missing={sorted(SEED_SELECTION_FIELDS - actual_fields)}, "
                f"extra={sorted(actual_fields - SEED_SELECTION_FIELDS)}"
            )
        dimension_value = record["dimension"]
        if type(dimension_value) is not list or len(dimension_value) != 2:
            raise ValueError(f"{context}.dimension must be a two-integer list")
        dimension = tuple(
            _exact_int(item, f"{context}.dimension")
            for item in dimension_value
        )
        if dimension != expected_dimension:
            raise ValueError(
                "seed_selection dimensions must use canonical ordered coverage"
            )
        for field, expected in (
            ("requested_qualifying_continuations", requested_seed_count),
            ("candidate_seed_start", seed_start),
            ("max_attempts", max_seed_attempts),
        ):
            if _exact_int(record[field], f"{context}.{field}") != expected:
                raise ValueError(f"{context}.{field} does not match evaluation")

        attempted_value = record["attempted_seeds"]
        selected_value = record["selected_seeds"]
        rejected_value = record["rejected_seeds"]
        if type(attempted_value) is not list or type(selected_value) is not list:
            raise TypeError(f"{context} attempted/selected seeds must be lists")
        if type(rejected_value) is not list:
            raise TypeError(f"{context}.rejected_seeds must be a list")
        attempted = [
            _exact_int(value, f"{context}.attempted_seeds")
            for value in attempted_value
        ]
        selected = [
            _exact_int(value, f"{context}.selected_seeds")
            for value in selected_value
        ]
        if any(
            not 0 <= seed <= 0xFFFFFFFF for seed in attempted + selected
        ):
            raise ValueError(f"{context} seeds must fit uint32")
        if len(attempted) > max_seed_attempts:
            raise ValueError(f"{context} exceeded its generation-attempt bound")
        if training_seed in attempted or training_seed in selected:
            raise ValueError("the training seed must never be attempted or selected")
        if (
            len(set(attempted)) != len(attempted)
            or attempted != sorted(attempted)
            or len(set(selected)) != len(selected)
            or selected != sorted(selected)
        ):
            raise ValueError(f"{context} seed lists must be unique and ascending")

        rejected = []
        for rejection_index, rejection in enumerate(rejected_value):
            rejection_context = (
                f"{context}.rejected_seeds[{rejection_index}]"
            )
            if type(rejection) is not dict:
                raise TypeError(f"{rejection_context} must be an object")
            if set(rejection) != REJECTED_SEED_FIELDS:
                raise ValueError(f"{rejection_context} fields mismatch")
            rejected_seed = _exact_int(
                rejection["seed"], f"{rejection_context}.seed"
            )
            if not 0 <= rejected_seed <= 0xFFFFFFFF:
                raise ValueError(f"{rejection_context}.seed must fit uint32")
            reason = rejection["reason"]
            if type(reason) is not str:
                raise TypeError(f"{rejection_context}.reason must be a string")
            reached_turn = rejection["reached_turn"]
            if reason == REJECTION_TRAINING_SEED:
                if rejected_seed != training_seed or reached_turn is not None:
                    raise ValueError(
                        "training-seed exclusion must identify the checkpoint seed"
                    )
                if rejected_seed in attempted:
                    raise ValueError("the training seed must never be attempted")
            elif reason == REJECTION_TERMINATED_EARLY:
                reached_turn = _exact_int(
                    reached_turn, f"{rejection_context}.reached_turn"
                )
                if rejected_seed == training_seed:
                    raise ValueError("the training seed must never be attempted")
                if not 0 <= reached_turn < start_turn:
                    raise ValueError(
                        "early termination must precede the continuation turn"
                    )
            else:
                raise ValueError(f"{rejection_context} has an unknown reason")
            rejected.append((rejected_seed, reason))

        rejected_seeds = [seed for seed, _reason in rejected]
        if (
            len(set(rejected_seeds)) != len(rejected_seeds)
            or rejected_seeds != sorted(rejected_seeds)
        ):
            raise ValueError(f"{context} rejected seeds must be unique and ascending")
        terminal_rejections = [
            seed
            for seed, reason in rejected
            if reason == REJECTION_TERMINATED_EARLY
        ]
        training_skips = [
            seed
            for seed, reason in rejected
            if reason == REJECTION_TRAINING_SEED
        ]
        selected_set = set(selected)
        terminal_set = set(terminal_rejections)
        if selected_set & terminal_set:
            raise ValueError(f"{context} selected and rejected seeds overlap")
        if selected != [seed for seed in attempted if seed not in terminal_set]:
            raise ValueError(
                f"{context} selected seeds do not reconcile with attempts"
            )
        if terminal_rejections != [
            seed for seed in attempted if seed not in selected_set
        ]:
            raise ValueError(
                f"{context} rejected seeds do not reconcile with attempts"
            )
        considered = sorted(attempted + training_skips)
        if not considered or any(
            seed != seed_start + offset
            for offset, seed in enumerate(considered)
        ):
            raise ValueError(
                f"{context} must scan consecutive candidates from seed_start"
            )

        quota_filled = _exact_bool(
            record["quota_filled"], f"{context}.quota_filled"
        )
        if quota_filled != (len(selected) == requested_seed_count):
            raise ValueError(f"{context}.quota_filled does not match selection")
        if len(selected) > requested_seed_count:
            raise ValueError(f"{context} selected more than its requested quota")
        exhaustion_reason = record["exhaustion_reason"]
        if quota_filled:
            if exhaustion_reason is not None or considered[-1] != selected[-1]:
                raise ValueError(
                    f"{context} continued scanning after filling its quota"
                )
        else:
            expected_exhaustion = (
                "uint32_exhausted"
                if considered[-1] == 0xFFFFFFFF
                else "attempt_limit"
            )
            if exhaustion_reason != expected_exhaustion:
                raise ValueError(
                    f"{context}.exhaustion_reason does not match the scan"
                )
            if (
                exhaustion_reason == "attempt_limit"
                and len(attempted) != max_seed_attempts
            ):
                raise ValueError(f"{context} did not exhaust its attempt bound")
        expected_cases.extend((dimension, seed) for seed in selected)
        rejected_total += len(rejected)

    return {
        "expected_cases": tuple(expected_cases),
        "all_dimension_quotas_complete": all(
            record["quota_filled"] for record in seed_selection
        ),
        "selected_continuations": len(expected_cases),
        "rejected_candidates": rejected_total,
    }


def _validate_result(
    result,
    *,
    expected_dimensions,
    expected_seeds,
    expected_symmetries,
    expected_seats,
    expected_start_turn,
    expected_end_turn,
):
    if type(result) is not dict:
        raise TypeError("each Stage 9 evaluation result must be an object")
    actual_fields = set(result)
    if actual_fields != RESULT_FIELDS:
        raise ValueError(
            "Stage 9 result fields mismatch: "
            f"missing={sorted(RESULT_FIELDS - actual_fields)}, "
            f"extra={sorted(actual_fields - RESULT_FIELDS)}"
        )
    case_id = result["case_id"]
    if type(case_id) is not str or not case_id:
        raise TypeError("result case_id must be a nonempty string")
    sha256 = result["continuation_sha256"]
    if type(sha256) is not str or len(sha256) != 64:
        raise ValueError("continuation_sha256 must be 64 lowercase hex digits")
    try:
        int(sha256, 16)
    except ValueError as error:
        raise ValueError(
            "continuation_sha256 must be 64 lowercase hex digits"
        ) from error
    if sha256 != sha256.lower():
        raise ValueError("continuation_sha256 must be 64 lowercase hex digits")

    seed = _exact_int(result["seed"], "result seed")
    dimension_value = result["dimension"]
    if (
        type(dimension_value) not in (list, tuple)
        or len(dimension_value) != 2
    ):
        raise ValueError("result dimension must be a two-integer sequence")
    dimension = tuple(
        _exact_int(value, "result dimension") for value in dimension_value
    )
    symmetry = _exact_int(result["symmetry"], "result symmetry")
    seat = _exact_int(result["resolver_seat"], "result resolver_seat")
    if dimension not in expected_dimensions:
        raise ValueError(f"unexpected evaluation dimension {dimension}")
    if seed not in expected_seeds:
        raise ValueError(f"unexpected held-out seed {seed}")
    if symmetry not in expected_symmetries:
        raise ValueError(f"unexpected D4 orientation {symmetry}")
    if seat not in expected_seats:
        raise ValueError(f"unexpected resolver seat {seat}")
    expected_case_id = f"{dimension[0]}x{dimension[1]}:{seed}"
    if case_id != expected_case_id:
        raise ValueError(
            f"result case_id {case_id!r} does not match {expected_case_id!r}"
        )
    if (
        _exact_int(result["continuation_turn"], "continuation_turn")
        != expected_start_turn
    ):
        raise ValueError("result continuation_turn does not match evaluation")
    if (
        _exact_int(result["evaluation_end_turn"], "evaluation_end_turn")
        != expected_end_turn
    ):
        raise ValueError("result evaluation_end_turn does not match evaluation")

    score = _finite_number(result["score"], "result score")
    margin = _finite_number(
        result["final_land_margin"], "result final_land_margin"
    )
    if not -1.0 <= score <= 1.0:
        raise ValueError("result score must lie in [-1, 1]")
    if not -1.0 <= margin <= 1.0:
        raise ValueError("result final_land_margin must lie in [-1, 1]")
    winner = _exact_int(result["winner"], "result winner")
    if winner not in (-1, 0, 1):
        raise ValueError("result winner must be -1, 0, or 1")
    is_done = _exact_bool(result["is_done"], "result is_done")
    terminal_draw = _exact_bool(
        result["terminal_draw"], "result terminal_draw"
    )
    truncated = _exact_bool(result["truncated"], "result truncated")
    if truncated == is_done:
        raise ValueError("exactly one of result is_done/truncated must be true")
    if terminal_draw != (is_done and winner < 0):
        raise ValueError("terminal_draw must equal is_done and winner == -1")
    if not is_done and winner != -1:
        raise ValueError("a truncated evaluation cannot name a winner")
    expected_score = _score_for_seat(
        winner=winner, is_done=is_done, land_margin=margin, seat=seat
    )
    if not math.isclose(score, expected_score, rel_tol=0.0, abs_tol=1e-7):
        raise ValueError("result score violates the Stage 9 score contract")

    turns = _exact_int(result["turns_played"], "result turns_played")
    maximum_turns = expected_end_turn - expected_start_turn + 1
    if not 1 <= turns <= maximum_turns:
        raise ValueError(
            f"result turns_played must lie in [1, {maximum_turns}]"
        )
    engagements = _exact_int(
        result["resolver_engagements"], "resolver_engagements"
    )
    overrides = _exact_int(
        result["resolver_overrides"], "resolver_overrides"
    )
    if not 0 <= overrides <= engagements <= turns:
        raise ValueError(
            "resolver counts must satisfy 0 <= overrides <= engagements <= turns"
        )
    override_rate = _finite_number(
        result["resolver_override_rate"], "resolver_override_rate"
    )
    expected_rate = overrides / engagements if engagements else 0.0
    if not math.isclose(
        override_rate, expected_rate, rel_tol=0.0, abs_tol=1e-12
    ):
        raise ValueError("resolver_override_rate does not match its counts")
    if not _exact_bool(
        result["resolver_action_legal"], "resolver_action_legal"
    ):
        raise ValueError("every resolver action must be exact-legal")
    return {
        "case_id": case_id,
        "sha256": sha256,
        "dimension": dimension,
        "seed": seed,
        "symmetry": symmetry,
        "seat": seat,
        "score": score,
        "winner": winner,
        "is_done": is_done,
        "terminal_draw": terminal_draw,
        "truncated": truncated,
        "turns": turns,
        "engagements": engagements,
        "overrides": overrides,
    }


def _bucket_summary(rows, key):
    grouped = defaultdict(list)
    for row in rows:
        grouped[key(row)].append(row)
    result = {}
    for label, bucket in sorted(grouped.items(), key=lambda item: str(item[0])):
        cases = defaultdict(list)
        for row in bucket:
            cases[row["case_id"]].append(row["score"])
        board_scores = [
            float(np.mean(values, dtype=np.float64))
            for values in cases.values()
        ]
        mean, low, high = _confidence_interval(board_scores)
        result[str(label)] = {
            "games": len(bucket),
            "independent_boards": len(board_scores),
            "score_ci95": [mean, low, high],
        }
    return result


def summarize(
    results,
    *,
    expected_cases,
    expected_symmetries,
    expected_seats=(0, 1),
    expected_start_turn: int = DEFAULT_START_TURN,
    expected_end_turn: int = DEFAULT_END_TURN,
    improvement_margin: float = DEFAULT_IMPROVEMENT_MARGIN,
    min_independent_boards: int = DEFAULT_MIN_INDEPENDENT_BOARDS,
    selection_quota_complete: bool = True,
) -> dict[str, Any]:
    """Validate coverage and compute board-clustered resolver advantage."""
    if not isinstance(results, (list, tuple)):
        raise TypeError("results must be a list or tuple")
    if not isinstance(expected_cases, (list, tuple)):
        raise TypeError("expected_cases must be a list or tuple")
    normalized_cases = []
    for value in expected_cases:
        if type(value) not in (list, tuple) or len(value) != 2:
            raise ValueError(
                "each expected case must contain a dimension and seed"
            )
        dimension_value, seed_value = value
        if type(dimension_value) not in (list, tuple) or len(dimension_value) != 2:
            raise ValueError("each expected case dimension must contain two integers")
        dimension = tuple(
            _exact_int(item, "expected case dimension")
            for item in dimension_value
        )
        seed = _exact_int(seed_value, "expected case seed")
        if not 0 <= seed <= 0xFFFFFFFF:
            raise ValueError("expected case seeds must fit uint32")
        normalized_cases.append((dimension, seed))
    expected_cases = tuple(normalized_cases)
    if len(set(expected_cases)) != len(expected_cases):
        raise ValueError("expected cases must be unique")
    expected_dimensions = tuple(dict.fromkeys(case[0] for case in expected_cases))
    expected_seeds = tuple(dict.fromkeys(case[1] for case in expected_cases))
    expected_symmetries = tuple(
        int(symmetry) for symmetry in expected_symmetries
    )
    expected_seats = tuple(int(seat) for seat in expected_seats)
    for name, values in (("symmetries", expected_symmetries), ("seats", expected_seats)):
        if not values or len(set(values)) != len(values):
            raise ValueError(f"expected {name} must be nonempty and unique")
    selection_quota_complete = _exact_bool(
        selection_quota_complete, "selection_quota_complete"
    )
    if type(expected_start_turn) is not int or type(expected_end_turn) is not int:
        raise TypeError("expected turns must be integers")
    if expected_start_turn < 0 or expected_end_turn < expected_start_turn:
        raise ValueError("expected turns must satisfy 0 <= start <= end")
    improvement_margin = _finite_number(
        improvement_margin, "improvement_margin"
    )
    if improvement_margin < 0.0:
        raise ValueError("improvement_margin must be nonnegative")
    if (
        type(min_independent_boards) is not int
        or min_independent_boards <= 0
    ):
        raise ValueError("min_independent_boards must be a positive integer")

    rows = [
        _validate_result(
            result,
            expected_dimensions=expected_dimensions,
            expected_seeds=expected_seeds,
            expected_symmetries=expected_symmetries,
            expected_seats=expected_seats,
            expected_start_turn=expected_start_turn,
            expected_end_turn=expected_end_turn,
        )
        for result in results
    ]
    combinations = [
        (row["dimension"], row["seed"], row["symmetry"], row["seat"])
        for row in rows
    ]
    if len(set(combinations)) != len(combinations):
        raise ValueError("Stage 9 evaluation contains a duplicate pairing")
    expected_combinations = {
        (dimension, seed, symmetry, seat)
        for dimension, seed in expected_cases
        for symmetry in expected_symmetries
        for seat in expected_seats
    }
    observed_combinations = set(combinations)
    missing = sorted(expected_combinations - observed_combinations)
    if observed_combinations - expected_combinations:
        raise ValueError("Stage 9 evaluation contains an unexpected pairing")

    hashes = defaultdict(set)
    for row in rows:
        hashes[row["case_id"]].add(row["sha256"])
    inconsistent = sorted(
        case_id for case_id, values in hashes.items() if len(values) != 1
    )
    if inconsistent:
        raise ValueError(
            "paired evaluations used different continuation contexts: "
            + ", ".join(inconsistent)
        )

    clusters = defaultdict(list)
    for row in rows:
        clusters[row["case_id"]].append(row["score"])
    board_scores = [
        float(np.mean(values, dtype=np.float64))
        for values in clusters.values()
    ]
    mean, low, high = _confidence_interval(board_scores)
    independent_boards = len(board_scores)
    sample_sufficient = independent_boards >= min_independent_boards
    coverage_complete = not missing
    actions_legal = all(
        bool(result["resolver_action_legal"]) for result in results
    )
    positive_lower_bound = low > 0.0
    substantial = (
        coverage_complete
        and selection_quota_complete
        and sample_sufficient
        and actions_legal
        and low > improvement_margin
    )

    wins = sum(
        row["is_done"] and row["winner"] == row["seat"] for row in rows
    )
    losses = sum(
        row["is_done"]
        and row["winner"] >= 0
        and row["winner"] != row["seat"]
        for row in rows
    )
    draws = sum(row["terminal_draw"] for row in rows)
    truncated = sum(row["truncated"] for row in rows)
    engagements = sum(row["engagements"] for row in rows)
    overrides = sum(row["overrides"] for row in rows)
    return {
        "games": len(rows),
        "independent_boards": independent_boards,
        "score_ci95": [mean, low, high],
        "improvement_margin": improvement_margin,
        "positive_lower_confidence_bound": positive_lower_bound,
        "substantial_improvement_demonstrated": substantial,
        "coverage_complete": coverage_complete,
        "selection_quota_complete": selection_quota_complete,
        "missing_pairings": [
            {
                "dimension": list(dimension),
                "seed": seed,
                "symmetry": symmetry,
                "resolver_seat": seat,
            }
            for dimension, seed, symmetry, seat in missing
        ],
        "continuation_pairing_exact": True,
        "sample_sufficiency": {
            "required_independent_boards": min_independent_boards,
            "observed_independent_boards": independent_boards,
            "sufficient": sample_sufficient,
        },
        "resolver_actions_legal": actions_legal,
        "outcomes": {
            "wins": int(wins),
            "draws": int(draws),
            "losses": int(losses),
            "truncated": int(truncated),
        },
        "resolver_engagements": engagements,
        "resolver_overrides": overrides,
        "resolver_override_rate": (
            overrides / engagements if engagements else 0.0
        ),
        "dimension_buckets": _bucket_summary(
            rows, lambda row: f"{row['dimension'][0]}x{row['dimension'][1]}"
        ),
        "d4_buckets": _bucket_summary(rows, lambda row: row["symmetry"]),
        "resolver_seat_buckets": _bucket_summary(
            rows, lambda row: row["seat"]
        ),
    }


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--seed-start", type=int, default=DEFAULT_SEED_START)
    parser.add_argument(
        "--seeds",
        type=int,
        default=DEFAULT_SEEDS,
        help="qualifying continuation quota per ordered dimension",
    )
    parser.add_argument(
        "--max-seed-attempts",
        type=int,
        default=None,
        help=(
            "continuation-generation attempt cap per dimension; "
            "defaults to eight times the effective seed quota"
        ),
    )
    parser.add_argument("--start-turn", type=int, default=DEFAULT_START_TURN)
    parser.add_argument("--end-turn", type=int, default=DEFAULT_END_TURN)
    parser.add_argument(
        "--improvement-margin",
        type=float,
        default=DEFAULT_IMPROVEMENT_MARGIN,
    )
    parser.add_argument(
        "--min-independent-boards",
        type=int,
        default=DEFAULT_MIN_INDEPENDENT_BOARDS,
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="one seed and identity D4; always exit-gate ineligible",
    )
    parser.add_argument("--details", action="store_true")
    parser.add_argument("--require-exit-gate", action="store_true")
    return parser.parse_args(argv)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main(argv=None) -> int:
    args = parse_args(argv)
    if not args.checkpoint.is_file():
        raise FileNotFoundError(f"Stage 9 checkpoint not found: {args.checkpoint}")
    if args.seeds <= 0:
        raise ValueError("--seeds must be positive")
    if args.seed_start < 0 or args.seed_start > 0xFFFFFFFF:
        raise ValueError("--seed-start must fit uint32")
    if args.max_seed_attempts is not None and args.max_seed_attempts <= 0:
        raise ValueError("--max-seed-attempts must be positive")
    if args.start_turn < 0 or args.end_turn < args.start_turn:
        raise ValueError("evaluation requires 0 <= start-turn <= end-turn")
    if (
        not math.isfinite(args.improvement_margin)
        or args.improvement_margin < 0.0
    ):
        raise ValueError("--improvement-margin must be finite and nonnegative")
    if args.min_independent_boards <= 0:
        raise ValueError("--min-independent-boards must be positive")

    seed_count = 1 if args.quick else args.seeds
    max_seed_attempts = (
        seed_count * DEFAULT_SEED_ATTEMPT_MULTIPLIER
        if args.max_seed_attempts is None
        else args.max_seed_attempts
    )
    symmetries = (0,) if args.quick else tuple(range(S.NUM_SYMS))
    bundle = K.load_checkpoint(args.checkpoint)
    config = DR.config_from_curriculum_state(bundle.curriculum_state)
    if config is None:
        raise ValueError(
            "Stage 9 evaluation requires a Stage 9 curriculum checkpoint"
        )
    if bundle.deathtouch_reservoir is None:
        raise ValueError(
            "Stage 9 checkpoint is missing its deathtouch reservoir artifact"
        )
    if not config.window_start <= args.start_turn <= config.window_end:
        raise ValueError(
            "evaluation start-turn must lie in the checkpoint continuation window"
        )

    batch = evaluate(
        bundle,
        seed_start=args.seed_start,
        requested_seed_count=seed_count,
        max_seed_attempts=max_seed_attempts,
        symmetries=symmetries,
        start_turn=args.start_turn,
        end_turn=args.end_turn,
    )
    training_seed = _exact_int(
        bundle.run_provenance.initial_seed, "checkpoint training seed"
    )
    selection_audit = validate_seed_selection(
        batch.seed_selection,
        expected_dimensions=R.COMPETITION_DIMENSIONS,
        requested_seed_count=seed_count,
        seed_start=args.seed_start,
        max_seed_attempts=max_seed_attempts,
        training_seed=training_seed,
        start_turn=args.start_turn,
    )
    summary = summarize(
        batch.results,
        expected_cases=selection_audit["expected_cases"],
        expected_symmetries=symmetries,
        expected_seats=(0, 1),
        expected_start_turn=args.start_turn,
        expected_end_turn=args.end_turn,
        improvement_margin=args.improvement_margin,
        min_independent_boards=args.min_independent_boards,
        selection_quota_complete=selection_audit[
            "all_dimension_quotas_complete"
        ],
    )
    profile_eligible = (
        not args.quick
        and seed_count == DEFAULT_SEEDS
        and args.start_turn == DEFAULT_START_TURN
        and args.end_turn == DEFAULT_END_TURN
        and args.improvement_margin >= DEFAULT_IMPROVEMENT_MARGIN
    )
    gate = {
        "profile_eligible": profile_eligible,
        "dimension_quotas_complete": selection_audit[
            "all_dimension_quotas_complete"
        ],
        "coverage_complete": summary["coverage_complete"],
        "sample_sufficient": summary["sample_sufficiency"]["sufficient"],
        "resolver_actions_legal": summary["resolver_actions_legal"],
        "positive_lower_confidence_bound": summary[
            "positive_lower_confidence_bound"
        ],
        "substantial_improvement": summary[
            "substantial_improvement_demonstrated"
        ],
    }
    gate["passed"] = all(gate.values())
    report = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": _file_sha256(args.checkpoint),
        "evaluation_profile": "quick" if args.quick else "full",
        "exit_gate_eligible": profile_eligible,
        "dimensions": [list(value) for value in R.COMPETITION_DIMENSIONS],
        "d4_orientations": list(symmetries),
        "resolver_seats": [0, 1],
        "continuation_turn": args.start_turn,
        "evaluation_end_turn": args.end_turn,
        "deterministic_policy": "greedy_joint_argmax",
        "continuation_contract": CONTINUATION_CONTRACT,
        "baseline_contract": BASELINE_CONTRACT,
        "score_contract": SCORE_CONTRACT,
        "seed_scan": {
            "contract": SEED_SELECTION_CONTRACT,
            "candidate_seed_start": args.seed_start,
            "requested_qualifying_continuations_per_dimension": seed_count,
            "max_generation_attempts_per_dimension": max_seed_attempts,
            "checkpoint_training_seed": training_seed,
            "all_dimension_quotas_complete": selection_audit[
                "all_dimension_quotas_complete"
            ],
            "selected_continuations": selection_audit[
                "selected_continuations"
            ],
            "rejected_candidates": selection_audit["rejected_candidates"],
            "ordered_dimensions": batch.seed_selection,
        },
        "summary": summary,
        "stage9_exit_gate": gate,
    }
    if args.details:
        report["games"] = batch.results
    print(json.dumps(report, allow_nan=False, sort_keys=True))
    return int(args.require_exit_gate and not gate["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
