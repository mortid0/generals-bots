#!/usr/bin/env python3
"""Deterministic full-game Stage 10 promotion evaluation.

The runner evaluates one Stage 10 candidate against an explicit latest
incumbent, every opponent in the candidate's immutable archive, and every
script configured by the candidate checkpoint.  Every frozen board is played
with the evaluated actor in both seats.  Archive and script games are paired
with an incumbent game on the identical board and seat.

``--quick`` intentionally selects one board, one archive opponent, and one
script.  Its report is labelled ``quick`` and can never satisfy the promotion
gate.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence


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
from training import features as F  # noqa: E402
from training import memory as M  # noqa: E402
from training import network as N  # noqa: E402
from training import opponent_population as OP  # noqa: E402
from training import policy as P  # noqa: E402
from training import population_collector as PC  # noqa: E402
from training import promotion as PR  # noqa: E402
from training import stage10_checkpoint as S10K  # noqa: E402
from training import symmetry as S  # noqa: E402
from training import tactical as T  # noqa: E402
from training import wire as W  # noqa: E402


EVALUATION_FORMAT = "generals-bots.stage10-evaluation"
EVALUATION_VERSION = 1
EVALUATION_RUNNER_VERSION = 2
EVALUATION_FIELDS = frozenset(
    {
        "format",
        "version",
        "candidate_id",
        "profile",
        "evaluation_complete",
        "seed_manifest",
        "promotion_config",
        "seed_evidence",
        "overrides",
        "result_count",
        "results",
        "promotion_report",
        "promotion_report_sha256",
        "provenance",
    }
)
TURN_LIMIT = 1200
IDENTITY_SYMMETRY = 0

POLICY_NETWORK = "network"
POLICY_SCRIPT = "script"
POLICY_KINDS = (POLICY_NETWORK, POLICY_SCRIPT)

_VIOLATION_NONE = 0
_VIOLATION_NETWORK_FALLBACK = 1
_VIOLATION_NETWORK_RESOLVED = 2
_VIOLATION_SCRIPT = 3


def _nonempty_string(value: Any, context: str) -> str:
    if type(value) is not str or not value or value.strip() != value:
        raise ValueError(f"{context} must be a nonempty clean string")
    return value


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


def _normalize_seed_evidence(
    value: Mapping[str, Iterable[int]],
) -> dict[str, tuple[int, ...]]:
    if not isinstance(value, Mapping):
        raise TypeError("seed evidence must be an object")
    normalized: dict[str, tuple[int, ...]] = {}
    for raw_name in sorted(value):
        name = _nonempty_string(raw_name, "seed evidence domain")
        raw_seeds = value[raw_name]
        if isinstance(raw_seeds, (str, bytes)):
            raise TypeError(f"seed evidence domain {name!r} must be a sequence")
        seeds = tuple(
            _exact_int(
                seed,
                f"seed evidence {name}[{index}]",
                minimum=0,
                maximum=0xFFFFFFFF,
            )
            for index, seed in enumerate(raw_seeds)
        )
        if len(seeds) != len(set(seeds)):
            raise ValueError(f"seed evidence domain {name!r} has duplicates")
        normalized[name] = tuple(sorted(seeds))
    return normalized


def _normalize_overrides(
    values: Iterable[PR.PromotionOverride | Mapping[str, Any]],
) -> tuple[PR.PromotionOverride, ...]:
    if isinstance(values, (str, bytes)):
        raise TypeError("promotion overrides must be a sequence")
    normalized = tuple(
        value
        if isinstance(value, PR.PromotionOverride)
        else PR.PromotionOverride.from_dict(dict(value))
        for value in values
    )
    override_ids = tuple(value.override_id for value in normalized)
    if len(override_ids) != len(set(override_ids)):
        raise ValueError("promotion override IDs must be unique")
    identities = tuple(value.identity for value in normalized)
    if len(identities) != len(set(identities)):
        raise ValueError("only one override may target each opponent")
    return tuple(sorted(normalized, key=lambda value: value.override_id))


@dataclass(frozen=True)
class EvaluationPolicy:
    """One concrete network actor or bundled scripted policy."""

    policy_id: str
    kind: str
    actor_params: Any = None
    script_name: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "policy_id", _nonempty_string(self.policy_id, "policy_id")
        )
        if self.kind not in POLICY_KINDS:
            raise ValueError(f"policy kind must be one of {POLICY_KINDS}")
        if self.kind == POLICY_NETWORK:
            if self.actor_params is None:
                raise ValueError("network policy requires actor_params")
            if self.script_name is not None:
                raise ValueError("network policy cannot name a script")
        else:
            if self.actor_params is not None:
                raise ValueError("script policy cannot contain actor_params")
            if self.script_name not in PC.SCRIPT_NAMES:
                raise ValueError(
                    "script policy must name one of "
                    f"{sorted(PC.SCRIPT_NAMES)}"
                )

    @classmethod
    def network(cls, policy_id: str, actor_params: Any) -> "EvaluationPolicy":
        return cls(
            policy_id=policy_id,
            kind=POLICY_NETWORK,
            actor_params=actor_params,
        )

    @classmethod
    def script(cls, name: str) -> "EvaluationPolicy":
        return cls(policy_id=name, kind=POLICY_SCRIPT, script_name=name)


@dataclass(frozen=True)
class GameOutcome:
    """Terminal W/L/D score for one requested seat."""

    score: int
    winner: int
    turns: int
    terminal: bool

    def __post_init__(self) -> None:
        if type(self.score) is not int or self.score not in (-1, 0, 1):
            raise ValueError("game score must be -1, 0, or 1")
        if type(self.winner) is not int or self.winner not in (-1, 0, 1):
            raise ValueError("game winner must be -1, 0, or 1")
        _exact_int(self.turns, "game turns", minimum=0)
        if type(self.terminal) is not bool:
            raise TypeError("game terminal flag must be a bool")


@dataclass(frozen=True)
class EvaluationRun:
    """Raw game rows and their fail-closed promotion report."""

    candidate_id: str
    profile: str
    manifest: PR.PromotionSeedManifest
    config: PR.PromotionConfig
    results: tuple[PR.MatchupResult, ...]
    report: Mapping[str, Any]
    seed_evidence: Mapping[str, Iterable[int]]
    overrides: tuple[PR.PromotionOverride, ...] = ()
    evaluation_complete: bool = True

    def __post_init__(self) -> None:
        _nonempty_string(self.candidate_id, "candidate_id")
        if self.profile not in PR.EVALUATION_PROFILES:
            raise ValueError("invalid evaluation profile")
        if not isinstance(self.manifest, PR.PromotionSeedManifest):
            raise TypeError("manifest must be PromotionSeedManifest")
        if not isinstance(self.config, PR.PromotionConfig):
            raise TypeError("config must be PromotionConfig")
        if not self.results or any(
            not isinstance(result, PR.MatchupResult) for result in self.results
        ):
            raise TypeError("results must contain MatchupResult values")
        object.__setattr__(
            self,
            "seed_evidence",
            _normalize_seed_evidence(self.seed_evidence),
        )
        object.__setattr__(
            self,
            "overrides",
            _normalize_overrides(self.overrides),
        )
        if type(self.evaluation_complete) is not bool:
            raise TypeError("evaluation_complete must be a bool")
        PR.validate_promotion_report(self.report)

    def to_document(
        self, *, provenance: Mapping[str, Any] | None = None
    ) -> dict[str, Any]:
        """Return the canonical outer document including every raw row."""
        document = {
            "format": EVALUATION_FORMAT,
            "version": EVALUATION_VERSION,
            "candidate_id": self.candidate_id,
            "profile": self.profile,
            "evaluation_complete": self.evaluation_complete,
            "seed_manifest": self.manifest.to_dict(),
            "promotion_config": self.config.to_dict(),
            "seed_evidence": {
                name: list(seeds)
                for name, seeds in self.seed_evidence.items()
            },
            "overrides": [override.to_dict() for override in self.overrides],
            "result_count": len(self.results),
            "results": [result.to_dict() for result in self.results],
            "promotion_report": dict(self.report),
            "promotion_report_sha256": PR.promotion_report_sha256(self.report),
            "provenance": {} if provenance is None else dict(provenance),
        }
        validate_evaluation_document(document)
        return document


def validate_evaluation_document(value: Mapping[str, Any]) -> None:
    """Validate raw rows and their binding to the inner promotion report."""
    if type(value) is not dict:
        raise TypeError("evaluation document must be an object")
    actual_fields = set(value)
    if actual_fields != EVALUATION_FIELDS:
        raise ValueError(
            "evaluation document fields mismatch: "
            f"missing={sorted(EVALUATION_FIELDS - actual_fields)}, "
            f"extra={sorted(actual_fields - EVALUATION_FIELDS)}"
        )
    if value["format"] != EVALUATION_FORMAT:
        raise ValueError("evaluation document format mismatch")
    if type(value["version"]) is not int or value["version"] != EVALUATION_VERSION:
        raise ValueError("evaluation document version mismatch")
    candidate_id = _nonempty_string(value["candidate_id"], "candidate_id")
    profile = value["profile"]
    if profile not in PR.EVALUATION_PROFILES:
        raise ValueError("evaluation document profile is invalid")
    evaluation_complete = value["evaluation_complete"]
    if type(evaluation_complete) is not bool:
        raise TypeError("evaluation document evaluation_complete must be a bool")

    raw_manifest = value["seed_manifest"]
    if type(raw_manifest) is not dict:
        raise TypeError("evaluation document seed_manifest must be an object")
    manifest = PR.PromotionSeedManifest.from_dict(raw_manifest)
    if raw_manifest != manifest.to_dict():
        raise ValueError("evaluation document seed manifest is not canonical")
    raw_config = value["promotion_config"]
    if type(raw_config) is not dict:
        raise TypeError("evaluation document promotion_config must be an object")
    config = PR.PromotionConfig.from_dict(raw_config)
    if raw_config != config.to_dict():
        raise ValueError("evaluation document promotion config is not canonical")

    raw_seed_evidence = value["seed_evidence"]
    if type(raw_seed_evidence) is not dict or any(
        type(seeds) is not list for seeds in raw_seed_evidence.values()
    ):
        raise TypeError(
            "evaluation document seed_evidence must map domains to arrays"
        )
    seed_evidence = _normalize_seed_evidence(raw_seed_evidence)
    canonical_seed_evidence = {
        name: list(seeds) for name, seeds in seed_evidence.items()
    }
    if raw_seed_evidence != canonical_seed_evidence:
        raise ValueError("evaluation document seed evidence is not canonical")

    raw_overrides = value["overrides"]
    if type(raw_overrides) is not list or any(
        type(override) is not dict for override in raw_overrides
    ):
        raise TypeError("evaluation document overrides must be an array of objects")
    overrides = _normalize_overrides(raw_overrides)
    if raw_overrides != [override.to_dict() for override in overrides]:
        raise ValueError("evaluation document overrides are not canonical")

    raw_results = value["results"]
    if type(raw_results) is not list or not raw_results:
        raise ValueError("evaluation document results must be a nonempty array")
    results = tuple(PR.MatchupResult.from_dict(result) for result in raw_results)
    result_count = _exact_int(value["result_count"], "result_count", minimum=1)
    if result_count != len(results):
        raise ValueError("evaluation document result_count mismatch")
    if any(result.candidate_id != candidate_id for result in results):
        raise ValueError("evaluation document contains another candidate ID")
    competition = GeneralsEnv(mode="competition", pool_size=16)
    if any(
        not (
            competition.min_grid_size <= height <= competition.max_grid_size
            and competition.min_grid_size <= width <= competition.max_grid_size
        )
        for height, width in manifest.dimensions
    ):
        raise ValueError(
            "evaluation document dimensions must lie inside the competition range"
        )
    opponent_ids = {opponent.opponent_id for opponent in config.opponents}
    if candidate_id in opponent_ids:
        raise ValueError(
            "evaluation candidate_id must differ from every opponent ID"
        )
    if any(not 1 <= result.turns <= TURN_LIMIT for result in results):
        raise ValueError(
            "evaluation result turns must lie inside the competition horizon"
        )
    if any(result.replicate_id != "default" for result in results):
        raise ValueError(
            "evaluation documents require exactly the default runner replicate"
        )
    for result in results:
        paired = result.incumbent_score is not None
        if result.opponent_category == PR.CATEGORY_LATEST and paired:
            raise ValueError("latest evaluation rows must not carry incumbent scores")
        if result.opponent_category != PR.CATEGORY_LATEST and not paired:
            raise ValueError(
                "archive and script evaluation rows require incumbent scores"
            )
    expected_result_count = (
        manifest.board_count * len(config.opponents) * 2
    )
    if len(results) > expected_result_count or (
        evaluation_complete and len(results) != expected_result_count
    ):
        raise ValueError(
            "evaluation document result count differs from the exact runner matrix"
        )

    report = value["promotion_report"]
    if type(report) is not dict:
        raise TypeError("evaluation document promotion_report must be an object")
    rebuilt_report = PR.build_promotion_report(
        candidate_id,
        manifest,
        results,
        config,
        profile=profile,
        evaluation_complete=evaluation_complete,
        other_seed_sets=seed_evidence,
        overrides=overrides,
    )
    if report != rebuilt_report:
        raise ValueError(
            "evaluation document promotion report does not match raw evidence"
        )
    if value["promotion_report_sha256"] != PR.promotion_report_sha256(report):
        raise ValueError("evaluation document promotion report SHA-256 mismatch")
    if type(value["provenance"]) is not dict:
        raise TypeError("evaluation document provenance must be an object")
    PR.canonical_json_bytes(value)


def _actor_action(params, frame, memory, seat, grid_dims, symmetry):
    """Stage 9's exact greedy wire/memory actor path."""
    inputs = F.actor_inputs(frame, memory, seat, grid_dims)
    canonical_inputs = S.transform_spatial_tree_dynamic(inputs, symmetry)
    outputs = N.actor_forward(params, canonical_inputs)
    dist = P.make_dist(
        outputs,
        canonical_inputs.move_mask8,
        canonical_inputs.build_mask,
    )
    canonical = P.greedy(dist)
    return S.transform_action_dynamic(
        canonical,
        S.INVERSE_ARR[symmetry],
        F.ACTOR_BOARD_SIZE,
        F.ACTOR_BOARD_SIZE,
    )


_ACTOR_ACTION = jax.jit(_actor_action)


def _transition(env: GeneralsEnv, state, actions):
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


def _observe(env: GeneralsEnv, state, seat: int, memory):
    observation = (
        game.get_full_observation(state, seat)
        if env.perfect_info
        else game.get_observation(state, seat)
    )
    frame = W.encode_wire(observation)
    memory = M.init_from_frame(frame) if memory is None else M.update(memory, frame)
    return frame, memory


def script_action_key(
    seed: int,
    dimension: tuple[int, int],
    turn: int,
    seat: int,
):
    """Derive a script key solely from frozen board, turn, and seat."""
    seed = _exact_int(seed, "script seed", minimum=0, maximum=0xFFFFFFFF)
    height, width = _normalize_dimension(dimension)
    turn = _exact_int(turn, "script turn", minimum=0)
    seat = _exact_int(seat, "script seat", minimum=0, maximum=1)
    return _script_action_key_device(seed, (height, width), turn, seat)


def _script_action_key_device(seed, dimension, turn, seat):
    """Traceable form of :func:`script_action_key` after host validation."""
    height, width = dimension
    key = jrandom.fold_in(jrandom.PRNGKey(seed), height * 32 + width)
    key = jrandom.fold_in(key, turn)
    return jrandom.fold_in(key, seat)


def _normalize_dimension(value: Sequence[int]) -> tuple[int, int]:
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
    """Generate Stage 9's exact competition board for one manifest case."""
    seed = _exact_int(seed, "board seed", minimum=0, maximum=0xFFFFFFFF)
    height, width = _normalize_dimension(dimension)
    env = GeneralsEnv(mode="competition", pool_size=16) if env is None else env
    if env.mode != "competition" or env.pool_size != 16:
        raise ValueError("promotion boards require competition mode and pool_size=16")
    if not (
        env.min_grid_size <= height <= env.max_grid_size
        and env.min_grid_size <= width <= env.max_grid_size
    ):
        raise ValueError(
            "promotion dimensions must lie inside the competition size range"
        )
    board_key = jrandom.fold_in(
        jrandom.PRNGKey(seed),
        height * 32 + width,
    )
    return env._make_single_state_fixed(board_key, height, width)


def _script_action(
    policy: EvaluationPolicy,
    frame,
    memory,
    state,
    seat: int,
    *,
    seed: int,
    dimension: tuple[int, int],
):
    inputs = F.actor_inputs(frame, memory, jnp.int32(seat), state.grid_dims)
    if policy.script_name not in PC.SCRIPT_NAMES:
        raise RuntimeError(f"unknown script policy {policy.script_name!r}")
    action, _, valid = PC.scripted_action_by_name(
        policy.script_name,
        inputs,
        _script_action_key_device(seed, dimension, state.time, seat),
    )
    if not bool(valid):
        raise RuntimeError(
            f"script policy {policy.policy_id!r} emitted an illegal action"
        )
    return action


def _network_action(
    env: GeneralsEnv,
    policy: EvaluationPolicy,
    frame,
    memory,
    state,
    seat: int,
    *,
    symmetry: int,
):
    action, violation = _network_action_device(
        env,
        policy.actor_params,
        frame,
        memory,
        state,
        seat,
        symmetry,
    )
    violation = int(violation)
    if violation == _VIOLATION_NETWORK_FALLBACK:
        raise RuntimeError(f"network policy {policy.policy_id!r} emitted an illegal action")
    if violation == _VIOLATION_NETWORK_RESOLVED:
        raise RuntimeError(
            f"tactical resolver for {policy.policy_id!r} emitted an illegal action"
        )
    return action


def _network_action_device(
    env: GeneralsEnv,
    actor_params,
    frame,
    memory,
    state,
    seat,
    symmetry,
):
    """Return a resolved network action and a device-side violation code."""
    fallback = _ACTOR_ACTION(
        actor_params,
        frame,
        memory,
        jnp.int32(seat),
        state.grid_dims,
        jnp.int32(symmetry),
    )
    fallback_legal = T.is_action_legal(
        state,
        seat,
        fallback,
        build_enabled=env.build_castles,
    )
    decision = T.resolve_tactical_action(
        state,
        jnp.int32(seat),
        fallback,
        known_mask=_known_mask(frame, state),
        enemy_general_known=jnp.any(memory.enemy_general),
        deathtouch_turn=(
            T.DEATHTOUCH_TURN
            if env.deathtouch_turn is None
            else env.deathtouch_turn
        ),
        build_enabled=env.build_castles,
    )
    action = decision.action
    resolved_legal = T.is_action_legal(
        state,
        seat,
        action,
        build_enabled=env.build_castles,
    )
    violation = jnp.where(
        fallback_legal,
        jnp.where(
            resolved_legal,
            jnp.int32(_VIOLATION_NONE),
            jnp.int32(_VIOLATION_NETWORK_RESOLVED),
        ),
        jnp.int32(_VIOLATION_NETWORK_FALLBACK),
    )
    return action, violation


def _routed_action_device(
    env: GeneralsEnv,
    actor_params,
    route,
    frame,
    memory,
    state,
    seat,
    seed,
    dimension,
    symmetry,
    script_name,
):
    """Route one traced action and retain fail-closed legality evidence."""
    inputs = F.actor_inputs(frame, memory, jnp.int32(seat), state.grid_dims)

    def network_action(_):
        return _network_action_device(
            env,
            actor_params,
            frame,
            memory,
            state,
            seat,
            symmetry,
        )

    def script_action(_):
        key = _script_action_key_device(
            seed,
            dimension,
            state.time,
            seat,
        )
        action, _, adapter_legal = PC.scripted_action_by_name(
            script_name, inputs, key
        )
        engine_legal = T.is_action_legal(
            state,
            seat,
            action,
            build_enabled=env.build_castles,
        )
        route_legal = route == PC.SCRIPT_NAMES[script_name]
        return action, jnp.where(
            route_legal & adapter_legal & engine_legal,
            jnp.int32(_VIOLATION_NONE),
            jnp.int32(_VIOLATION_SCRIPT),
        )

    if script_name is None:
        return network_action(None)
    if script_name not in PC.SCRIPT_NAMES:
        raise ValueError(f"unknown scripted opponent {script_name!r}")
    return jax.lax.cond(
        route == 0,
        network_action,
        script_action,
        operand=None,
    )


def _select_active(active, new, old):
    mask = active
    for _ in range(new.ndim - active.ndim):
        mask = mask[..., None]
    return jnp.where(mask, new, old)


def _advance_game_status(
    *,
    active,
    next_times,
    info_done,
    info_winner,
    max_turn,
    invalid_games,
    finished,
    turn_counts,
    recorded_winners,
    recorded_terminal,
):
    """Advance terminal bookkeeping without inferring done from winner."""
    ended = active & info_done
    recorded_winners = jnp.where(
        ended,
        info_winner,
        recorded_winners,
    )
    recorded_terminal = recorded_terminal | ended
    turn_counts = turn_counts + active.astype(jnp.int32)
    reached_horizon = active & (next_times >= max_turn)
    finished = finished | ended | reached_horizon | invalid_games
    return finished, turn_counts, recorded_winners, recorded_terminal


def _play_games_device(
    env: GeneralsEnv,
    seat0_params,
    seat1_params,
    seat0_routes,
    seat1_routes,
    initial_states,
    seeds,
    dimensions,
    max_turn,
    symmetry,
    script_name,
):
    """Play both seat orientations over every board without host callbacks."""
    states = jax.tree.map(
        lambda value: jnp.stack((value, value), axis=0),
        initial_states,
    )

    def initial_observations(orientation_states, seat):
        return jax.vmap(
            lambda state: _observe(env, state, seat, None)
        )(orientation_states)

    frames0, memories0 = jax.vmap(
        lambda orientation_states: initial_observations(
            orientation_states, 0
        )
    )(states)
    frames1, memories1 = jax.vmap(
        lambda orientation_states: initial_observations(
            orientation_states, 1
        )
    )(states)

    done = states.time >= max_turn
    turns = jnp.zeros_like(states.time, dtype=jnp.int32)
    winners = jnp.full_like(states.winner, -1, dtype=jnp.int32)
    terminal = jnp.zeros_like(done, dtype=bool)
    violations = jnp.zeros((*done.shape, 2), dtype=jnp.int32)
    violation_turns = jnp.full_like(violations, -1, dtype=jnp.int32)

    def condition(carry):
        return jnp.any(~carry[5])

    def body(carry):
        (
            state,
            frame0,
            memory0,
            frame1,
            memory1,
            finished,
            turn_counts,
            recorded_winners,
            recorded_terminal,
            recorded_violations,
            recorded_violation_turns,
        ) = carry
        active = ~finished

        def orientation_actions(
            params,
            route,
            frames,
            memories,
            orientation_states,
            seat,
        ):
            return jax.vmap(
                lambda frame, memory, game_state, seed, dimension: (
                    _routed_action_device(
                        env,
                        params,
                        route,
                        frame,
                        memory,
                        game_state,
                        seat,
                        seed,
                        dimension,
                        symmetry,
                        script_name,
                    )
                )
            )(frames, memories, orientation_states, seeds, dimensions)

        actions0, violations0 = jax.vmap(
            lambda params, route, frames, memories, orientation_states: (
                orientation_actions(
                    params,
                    route,
                    frames,
                    memories,
                    orientation_states,
                    0,
                )
            )
        )(seat0_params, seat0_routes, frame0, memory0, state)
        actions1, violations1 = jax.vmap(
            lambda params, route, frames, memories, orientation_states: (
                orientation_actions(
                    params,
                    route,
                    frames,
                    memories,
                    orientation_states,
                    1,
                )
            )
        )(seat1_params, seat1_routes, frame1, memory1, state)
        actions = jnp.stack((actions0, actions1), axis=2)
        step_violations = jnp.stack((violations0, violations1), axis=2)
        newly_invalid = active[..., None] & (
            step_violations != _VIOLATION_NONE
        )
        first_invalid = newly_invalid & (
            recorded_violations == _VIOLATION_NONE
        )
        recorded_violations = jnp.where(
            first_invalid,
            step_violations,
            recorded_violations,
        )
        recorded_violation_turns = jnp.where(
            first_invalid,
            state.time[..., None],
            recorded_violation_turns,
        )

        pass_action = jnp.asarray([1, 0, 0, 0, 0], dtype=jnp.int32)
        actions = jnp.where(
            (step_violations == _VIOLATION_NONE)[..., None],
            actions,
            pass_action,
        )

        def transition_orientation(orientation_states, orientation_actions):
            return jax.vmap(
                lambda game_state, game_actions: _transition(
                    env, game_state, game_actions
                )
            )(orientation_states, orientation_actions)

        advanced_state, info = jax.vmap(transition_orientation)(
            state, actions
        )
        advanced_state = jax.tree.map(
            lambda old, new: _select_active(active, new, old),
            state,
            advanced_state,
        )
        (
            finished,
            turn_counts,
            recorded_winners,
            recorded_terminal,
        ) = _advance_game_status(
            active=active,
            next_times=advanced_state.time,
            info_done=info.is_done,
            info_winner=info.winner,
            max_turn=max_turn,
            invalid_games=jnp.any(newly_invalid, axis=-1),
            finished=finished,
            turn_counts=turn_counts,
            recorded_winners=recorded_winners,
            recorded_terminal=recorded_terminal,
        )

        def next_observations(
            orientation_states,
            orientation_memories,
            seat,
        ):
            return jax.vmap(
                lambda game_state, memory: _observe(
                    env, game_state, seat, memory
                )
            )(orientation_states, orientation_memories)

        next_frames0, next_memories0 = jax.vmap(
            lambda orientation_states, orientation_memories: (
                next_observations(
                    orientation_states,
                    orientation_memories,
                    0,
                )
            )
        )(advanced_state, memory0)
        next_frames1, next_memories1 = jax.vmap(
            lambda orientation_states, orientation_memories: (
                next_observations(
                    orientation_states,
                    orientation_memories,
                    1,
                )
            )
        )(advanced_state, memory1)
        next_frames0 = jax.tree.map(
            lambda old, new: _select_active(active, new, old),
            frame0,
            next_frames0,
        )
        next_memories0 = jax.tree.map(
            lambda old, new: _select_active(active, new, old),
            memory0,
            next_memories0,
        )
        next_frames1 = jax.tree.map(
            lambda old, new: _select_active(active, new, old),
            frame1,
            next_frames1,
        )
        next_memories1 = jax.tree.map(
            lambda old, new: _select_active(active, new, old),
            memory1,
            next_memories1,
        )
        return (
            advanced_state,
            next_frames0,
            next_memories0,
            next_frames1,
            next_memories1,
            finished,
            turn_counts,
            recorded_winners,
            recorded_terminal,
            recorded_violations,
            recorded_violation_turns,
        )

    (
        _,
        _,
        _,
        _,
        _,
        _,
        turns,
        winners,
        terminal,
        violations,
        violation_turns,
    ) = jax.lax.while_loop(
        condition,
        body,
        (
            states,
            frames0,
            memories0,
            frames1,
            memories1,
            done,
            turns,
            winners,
            terminal,
            violations,
            violation_turns,
        ),
    )
    perspectives = jnp.arange(2, dtype=jnp.int32)[:, None]
    scores = jnp.where(
        terminal & (winners >= 0),
        jnp.where(winners == perspectives, 1, -1),
        0,
    ).astype(jnp.int32)
    return scores, winners, turns, terminal, violations, violation_turns


_PLAY_GAMES_DEVICE = jax.jit(_play_games_device, static_argnums=(0, 10))


def _stack_orientation_params(first, second):
    if jax.tree.structure(first) != jax.tree.structure(second):
        raise TypeError("evaluation network actor trees must match")

    def stack(left, right):
        left = jnp.asarray(left)
        right = jnp.asarray(right)
        if left.shape != right.shape:
            raise ValueError("evaluation network actor leaves must match shapes")
        if left.dtype != right.dtype:
            raise TypeError("evaluation network actor leaves must match dtypes")
        return jnp.stack((left, right), axis=0)

    return jax.tree.map(stack, first, second)


def _policy_route(policy: EvaluationPolicy) -> int:
    if policy.kind == POLICY_NETWORK:
        return 0
    if policy.script_name not in PC.SCRIPT_NAMES:
        raise RuntimeError(f"unknown script policy {policy.script_name!r}")
    return PC.SCRIPT_NAMES[policy.script_name]


def play_games_batched(
    env: GeneralsEnv,
    initial_states: Sequence[Any],
    evaluated_policy: EvaluationPolicy,
    opponent_policy: EvaluationPolicy,
    *,
    seeds: Sequence[int],
    dimensions: Sequence[tuple[int, int]],
    max_turn: int = TURN_LIMIT,
    symmetry: int = IDENTITY_SYMMETRY,
) -> tuple[tuple[GameOutcome, ...], tuple[GameOutcome, ...]]:
    """Play every board in both seats through one compiled device loop."""
    if not isinstance(evaluated_policy, EvaluationPolicy):
        raise TypeError("evaluated_policy must be an EvaluationPolicy")
    if not isinstance(opponent_policy, EvaluationPolicy):
        raise TypeError("opponent_policy must be an EvaluationPolicy")
    if evaluated_policy.kind != POLICY_NETWORK:
        raise ValueError("batched evaluated policy must be a network actor")
    states = tuple(initial_states)
    if not states:
        raise ValueError("batched evaluation requires at least one board")
    if any(not isinstance(state, game.GameState) for state in states):
        raise TypeError("batched initial_states must contain GameState values")
    normalized_seeds = tuple(
        _exact_int(seed, f"batch seed[{index}]", minimum=0, maximum=0xFFFFFFFF)
        for index, seed in enumerate(seeds)
    )
    normalized_dimensions = tuple(
        _normalize_dimension(dimension) for dimension in dimensions
    )
    if len(states) != len(normalized_seeds) or len(states) != len(
        normalized_dimensions
    ):
        raise ValueError("batched states, seeds, and dimensions must align")
    max_turn = _exact_int(max_turn, "max_turn", minimum=1)
    symmetry = _exact_int(
        symmetry,
        "symmetry",
        minimum=0,
        maximum=S.NUM_SYMS - 1,
    )
    stacked_states = jax.tree.map(lambda *values: jnp.stack(values), *states)
    actual_dimensions, initial_times, initial_winners = jax.device_get(
        (
            stacked_states.grid_dims,
            stacked_states.time,
            stacked_states.winner,
        )
    )
    if tuple(map(tuple, np.asarray(actual_dimensions).tolist())) != normalized_dimensions:
        raise ValueError("batched initial_state grid_dims do not match dimensions")
    if np.any(np.asarray(initial_times) > max_turn):
        raise ValueError("batched initial state is beyond the game horizon")
    if np.any(np.asarray(initial_winners) >= 0):
        raise ValueError("batched initial states must be ongoing")

    opponent_params = (
        opponent_policy.actor_params
        if opponent_policy.kind == POLICY_NETWORK
        else evaluated_policy.actor_params
    )
    seat0_params = _stack_orientation_params(
        evaluated_policy.actor_params,
        opponent_params,
    )
    seat1_params = _stack_orientation_params(
        opponent_params,
        evaluated_policy.actor_params,
    )
    opponent_route = _policy_route(opponent_policy)
    seat0_routes = jnp.asarray((0, opponent_route), dtype=jnp.int32)
    seat1_routes = jnp.asarray((opponent_route, 0), dtype=jnp.int32)
    device_outputs = _PLAY_GAMES_DEVICE(
        env,
        seat0_params,
        seat1_params,
        seat0_routes,
        seat1_routes,
        stacked_states,
        jnp.asarray(normalized_seeds, dtype=jnp.uint32),
        jnp.asarray(normalized_dimensions, dtype=jnp.int32),
        jnp.int32(max_turn),
        jnp.int32(symmetry),
        opponent_policy.script_name,
    )
    (
        scores,
        winners,
        turns,
        terminal,
        violations,
        violation_turns,
    ) = (np.asarray(value) for value in jax.device_get(device_outputs))
    invalid_locations = np.argwhere(violations != _VIOLATION_NONE)
    if invalid_locations.size:
        evaluated_seat, board_index, acting_seat = map(
            int, invalid_locations[0]
        )
        policy = _seat_policies(
            evaluated_policy,
            opponent_policy,
            evaluated_seat,
        )[acting_seat]
        code = int(violations[evaluated_seat, board_index, acting_seat])
        seed = normalized_seeds[board_index]
        height, width = normalized_dimensions[board_index]
        turn = int(violation_turns[evaluated_seat, board_index, acting_seat])
        if code == _VIOLATION_NETWORK_RESOLVED:
            source = f"tactical resolver for {policy.policy_id!r}"
        else:
            source = f"{policy.kind} policy {policy.policy_id!r}"
        raise RuntimeError(
            f"{source} emitted an illegal action on {height}x{width}:{seed}, "
            f"evaluated_seat={evaluated_seat}, acting_seat={acting_seat}, "
            f"turn={turn}"
        )

    return tuple(
        tuple(
            GameOutcome(
                score=int(scores[evaluated_seat, board_index]),
                winner=int(winners[evaluated_seat, board_index]),
                turns=int(turns[evaluated_seat, board_index]),
                terminal=bool(terminal[evaluated_seat, board_index]),
            )
            for board_index in range(len(states))
        )
        for evaluated_seat in (0, 1)
    )


def play_game(
    env: GeneralsEnv,
    initial_state,
    seat_policies: Sequence[EvaluationPolicy],
    *,
    perspective_seat: int,
    seed: int,
    dimension: tuple[int, int],
    max_turn: int = TURN_LIMIT,
    symmetry: int = IDENTITY_SYMMETRY,
) -> GameOutcome:
    """Play one complete competition game, scoring turn 1200 as a draw."""
    if type(seat_policies) not in (tuple, list) or len(seat_policies) != 2:
        raise ValueError("seat_policies must contain exactly two policies")
    if any(not isinstance(policy, EvaluationPolicy) for policy in seat_policies):
        raise TypeError("seat_policies must contain EvaluationPolicy values")
    perspective_seat = _exact_int(
        perspective_seat,
        "perspective_seat",
        minimum=0,
        maximum=1,
    )
    max_turn = _exact_int(max_turn, "max_turn", minimum=1)
    symmetry = _exact_int(
        symmetry,
        "symmetry",
        minimum=0,
        maximum=S.NUM_SYMS - 1,
    )
    dimension = _normalize_dimension(dimension)
    state_dimension = (
        int(initial_state.grid_dims[0]),
        int(initial_state.grid_dims[1]),
    )
    if state_dimension != dimension:
        raise ValueError("initial_state grid_dims do not match dimension")
    if int(initial_state.time) > max_turn:
        raise ValueError("initial state is beyond the game horizon")

    state = initial_state
    memories = [None, None]
    turns = 0
    winner = -1
    terminal = False
    while int(state.time) < max_turn:
        frames = [None, None]
        for seat in (0, 1):
            frames[seat], memories[seat] = _observe(
                env,
                state,
                seat,
                memories[seat],
            )

        actions = []
        for seat in (0, 1):
            policy = seat_policies[seat]
            if policy.kind == POLICY_NETWORK:
                action = _network_action(
                    env,
                    policy,
                    frames[seat],
                    memories[seat],
                    state,
                    seat,
                    symmetry=symmetry,
                )
            else:
                action = _script_action(
                    policy,
                    frames[seat],
                    memories[seat],
                    state,
                    seat,
                    seed=seed,
                    dimension=dimension,
                )
                if not bool(
                    T.is_action_legal(
                        state,
                        seat,
                        action,
                        build_enabled=env.build_castles,
                    )
                ):
                    raise RuntimeError(
                        f"script policy {policy.policy_id!r} emitted an illegal action"
                    )

            actions.append(action)

        state, info = _transition(env, state, jnp.stack(actions))
        turns += 1
        if bool(info.is_done):
            terminal = True
            winner = int(info.winner)
            break

    score = 0
    if terminal and winner >= 0:
        score = 1 if winner == perspective_seat else -1
    return GameOutcome(
        score=score,
        winner=winner,
        turns=turns,
        terminal=terminal,
    )


def _seat_policies(
    evaluated: EvaluationPolicy,
    opponent: EvaluationPolicy,
    evaluated_seat: int,
) -> tuple[EvaluationPolicy, EvaluationPolicy]:
    evaluated_seat = _exact_int(
        evaluated_seat,
        "evaluated_seat",
        minimum=0,
        maximum=1,
    )
    policies = [opponent, opponent]
    policies[evaluated_seat] = evaluated
    return policies[0], policies[1]


def _selected_inputs(
    manifest: PR.PromotionSeedManifest,
    archive_policies: Mapping[str, EvaluationPolicy],
    scripted_opponents: Sequence[str],
    *,
    quick: bool,
) -> tuple[
    PR.PromotionSeedManifest,
    dict[str, EvaluationPolicy],
    tuple[str, ...],
]:
    archive = dict(sorted(archive_policies.items()))
    scripts = tuple(scripted_opponents)
    if not archive:
        raise ValueError("evaluation requires at least one archive opponent")
    if scripts != tuple(sorted(set(scripts))) or not scripts:
        raise ValueError("scripted opponents must be sorted, unique, and nonempty")
    if any(name not in PC.SCRIPT_NAMES for name in scripts):
        raise ValueError("evaluation contains an unknown scripted opponent")
    for checkpoint_id, policy in archive.items():
        if checkpoint_id != policy.policy_id or policy.kind != POLICY_NETWORK:
            raise ValueError("archive policies must be keyed by network policy_id")

    if not quick:
        return manifest, archive, scripts
    quick_manifest = PR.PromotionSeedManifest(
        name=f"{manifest.name}-quick",
        seeds=(manifest.seeds[0],),
        dimensions=(manifest.dimensions[0],),
    )
    first_archive_id = next(iter(archive))
    return (
        quick_manifest,
        {first_archive_id: archive[first_archive_id]},
        (scripts[0],),
    )


def run_evaluation(
    *,
    candidate_id: str,
    candidate_policy: EvaluationPolicy,
    latest_policy: EvaluationPolicy,
    archive_policies: Mapping[str, EvaluationPolicy],
    protected_archive_ids: Iterable[str],
    scripted_opponents: Sequence[str],
    seed_manifest: PR.PromotionSeedManifest,
    other_seed_sets: Mapping[str, Iterable[int]] | None = None,
    overrides: Iterable[PR.PromotionOverride | Mapping[str, Any]] = (),
    quick: bool = False,
    min_independent_boards: int = PR.MIN_PRODUCTION_INDEPENDENT_BOARDS,
    latest_superiority_margin: float = 0.0,
    nonregression_tolerance: float = 0.05,
    max_turn: int = TURN_LIMIT,
    play_fn: Callable[..., GameOutcome] | None = None,
) -> EvaluationRun:
    """Run the complete deterministic matrix and build its promotion report."""
    candidate_id = _nonempty_string(candidate_id, "candidate_id")
    if not isinstance(seed_manifest, PR.PromotionSeedManifest):
        raise TypeError("seed_manifest must be PromotionSeedManifest")
    if candidate_policy.kind != POLICY_NETWORK:
        raise ValueError("candidate policy must be a network actor")
    if latest_policy.kind != POLICY_NETWORK:
        raise ValueError("latest policy must be a network actor")
    if candidate_policy.policy_id != candidate_id:
        raise ValueError("candidate_id must match candidate policy_id")
    seed_evidence = _normalize_seed_evidence(
        {} if other_seed_sets is None else other_seed_sets
    )
    normalized_overrides = _normalize_overrides(overrides)
    max_turn = _exact_int(max_turn, "max_turn", minimum=1)
    min_independent_boards = _exact_int(
        min_independent_boards,
        "min_independent_boards",
        minimum=2,
    )

    selected_manifest, archive, scripts = _selected_inputs(
        seed_manifest,
        archive_policies,
        scripted_opponents,
        quick=quick,
    )
    opponent_ids = {latest_policy.policy_id, *archive, *scripts}
    if candidate_id in opponent_ids:
        raise ValueError("candidate_id must differ from every opponent ID")
    protected_archive = tuple(sorted(set(protected_archive_ids)))
    unknown_protected = set(protected_archive) - set(archive_policies)
    if unknown_protected:
        raise ValueError(
            "protected archive IDs are not loaded: "
            f"{sorted(unknown_protected)}"
        )
    selected_protected = tuple(
        checkpoint_id
        for checkpoint_id in protected_archive
        if checkpoint_id in archive
    )
    config = PR.PromotionConfig.from_categories(
        latest=(latest_policy.policy_id,),
        archive=tuple(archive),
        scripts=scripts,
        protected=selected_protected + scripts,
        min_independent_boards=min_independent_boards,
        latest_superiority_margin=latest_superiority_margin,
        nonregression_tolerance=nonregression_tolerance,
        minimum_archive_opponents=PR.MIN_FULL_ARCHIVE_OPPONENTS,
    )
    profile = PR.PROFILE_QUICK if quick else PR.PROFILE_FULL
    env = GeneralsEnv(mode="competition", pool_size=16)
    board_cases = tuple(
        (seed, dimension)
        for dimension in selected_manifest.dimensions
        for seed in selected_manifest.seeds
    )
    boards = {
        (seed, dimension): generate_fixed_board(seed, dimension, env=env)
        for seed, dimension in board_cases
    }
    board_indices = {
        board_case: index for index, board_case in enumerate(board_cases)
    }
    batched_outcomes: dict[
        tuple[str, str],
        tuple[tuple[GameOutcome, ...], tuple[GameOutcome, ...]],
    ] = {}

    results: list[PR.MatchupResult] = []

    def play_score(
        evaluated: EvaluationPolicy,
        opponent: EvaluationPolicy,
        evaluated_seat: int,
        seed: int,
        dimension: tuple[int, int],
    ) -> GameOutcome:
        if play_fn is None:
            matchup = (evaluated.policy_id, opponent.policy_id)
            if matchup not in batched_outcomes:
                batched_outcomes[matchup] = play_games_batched(
                    env,
                    tuple(boards[board_case] for board_case in board_cases),
                    evaluated,
                    opponent,
                    seeds=tuple(seed for seed, _ in board_cases),
                    dimensions=tuple(
                        board_dimension for _, board_dimension in board_cases
                    ),
                    max_turn=max_turn,
                )
            return batched_outcomes[matchup][evaluated_seat][
                board_indices[(seed, dimension)]
            ]
        outcome = play_fn(
            env,
            boards[(seed, dimension)],
            _seat_policies(evaluated, opponent, evaluated_seat),
            perspective_seat=evaluated_seat,
            seed=seed,
            dimension=dimension,
            max_turn=max_turn,
        )
        if not isinstance(outcome, GameOutcome):
            raise TypeError("play_fn must return GameOutcome")
        return outcome

    for dimension in selected_manifest.dimensions:
        for seed in selected_manifest.seeds:
            for candidate_seat in (0, 1):
                latest = play_score(
                    candidate_policy,
                    latest_policy,
                    candidate_seat,
                    seed,
                    dimension,
                )
                results.append(
                    PR.MatchupResult(
                        candidate_id=candidate_id,
                        opponent_id=latest_policy.policy_id,
                        opponent_category=PR.CATEGORY_LATEST,
                        seed=seed,
                        dimension=dimension,
                        candidate_seat=candidate_seat,
                        candidate_score=latest.score,
                        incumbent_score=None,
                        turns=latest.turns,
                    )
                )

                for opponent_id, opponent in archive.items():
                    candidate_outcome = play_score(
                        candidate_policy,
                        opponent,
                        candidate_seat,
                        seed,
                        dimension,
                    )
                    incumbent_outcome = play_score(
                        latest_policy,
                        opponent,
                        candidate_seat,
                        seed,
                        dimension,
                    )
                    results.append(
                        PR.MatchupResult(
                            candidate_id=candidate_id,
                            opponent_id=opponent_id,
                            opponent_category=PR.CATEGORY_ARCHIVE,
                            seed=seed,
                            dimension=dimension,
                            candidate_seat=candidate_seat,
                            candidate_score=candidate_outcome.score,
                            incumbent_score=incumbent_outcome.score,
                            turns=candidate_outcome.turns,
                        )
                    )

                for script_name in scripts:
                    opponent = EvaluationPolicy.script(script_name)
                    candidate_outcome = play_score(
                        candidate_policy,
                        opponent,
                        candidate_seat,
                        seed,
                        dimension,
                    )
                    incumbent_outcome = play_score(
                        latest_policy,
                        opponent,
                        candidate_seat,
                        seed,
                        dimension,
                    )
                    results.append(
                        PR.MatchupResult(
                            candidate_id=candidate_id,
                            opponent_id=script_name,
                            opponent_category=PR.CATEGORY_SCRIPTS,
                            seed=seed,
                            dimension=dimension,
                            candidate_seat=candidate_seat,
                            candidate_score=candidate_outcome.score,
                            incumbent_score=incumbent_outcome.score,
                            turns=candidate_outcome.turns,
                        )
                    )

    report = PR.build_promotion_report(
        candidate_id,
        selected_manifest,
        results,
        config,
        profile=profile,
        evaluation_complete=True,
        other_seed_sets=seed_evidence,
        overrides=normalized_overrides,
    )
    return EvaluationRun(
        candidate_id=candidate_id,
        profile=profile,
        manifest=selected_manifest,
        config=config,
        results=tuple(results),
        report=report,
        seed_evidence=seed_evidence,
        overrides=normalized_overrides,
        evaluation_complete=True,
    )


def _reject_nonfinite_json(token: str):
    raise ValueError(f"JSON contains invalid numeric value {token}")


def _reject_duplicate_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"JSON contains duplicate key {key!r}")
        result[key] = value
    return result


def _load_json(path: str | os.PathLike, context: str) -> Any:
    try:
        with Path(path).open("r", encoding="utf-8") as handle:
            return json.load(
                handle,
                parse_constant=_reject_nonfinite_json,
                object_pairs_hook=_reject_duplicate_keys,
            )
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"could not read {context} JSON: {path}") from error


def load_seed_manifest(path: str | os.PathLike) -> PR.PromotionSeedManifest:
    return PR.PromotionSeedManifest.from_dict(
        _load_json(path, "promotion seed manifest")
    )


def load_seed_evidence(path: str | os.PathLike) -> dict[str, tuple[int, ...]]:
    value = _load_json(path, "seed evidence")
    if type(value) is not dict:
        raise TypeError("seed evidence must be an object")
    result: dict[str, tuple[int, ...]] = {}
    for raw_name, raw_seeds in value.items():
        name = _nonempty_string(raw_name, "seed evidence domain")
        if type(raw_seeds) is not list:
            raise TypeError(f"seed evidence domain {name!r} must be an array")
        seeds = tuple(
            _exact_int(
                seed,
                f"seed evidence {name}[{index}]",
                minimum=0,
                maximum=0xFFFFFFFF,
            )
            for index, seed in enumerate(raw_seeds)
        )
        if len(seeds) != len(set(seeds)):
            raise ValueError(f"seed evidence domain {name!r} has duplicates")
        result[name] = seeds
    return result


def load_overrides(path: str | os.PathLike) -> tuple[PR.PromotionOverride, ...]:
    value = _load_json(path, "promotion overrides")
    if type(value) is not list or any(type(item) is not dict for item in value):
        raise TypeError("promotion overrides JSON must be an array of objects")
    return _normalize_overrides(value)


def merge_training_seed_evidence(
    evidence: Mapping[str, Iterable[int]],
    discovered_training_seeds: Iterable[int],
) -> dict[str, tuple[int, ...]]:
    normalized: dict[str, tuple[int, ...]] = {}
    for raw_name, raw_values in evidence.items():
        name = _nonempty_string(raw_name, "seed evidence domain")
        values = tuple(raw_values)
        if len(values) != len(set(values)):
            raise ValueError(f"seed evidence domain {name!r} has duplicates")
        normalized[name] = tuple(
            _exact_int(
                seed,
                f"seed evidence {name}[{index}]",
                minimum=0,
                maximum=0xFFFFFFFF,
            )
            for index, seed in enumerate(values)
        )
    discovered = tuple(
        _exact_int(seed, "discovered training seed", minimum=0, maximum=0xFFFFFFFF)
        for seed in discovered_training_seeds
    )
    normalized["training"] = tuple(
        sorted(set(normalized.get("training", ())).union(discovered))
    )
    return normalized


def atomic_write_json(path: str | os.PathLike, value: Any) -> str:
    """Atomically write one canonical JSON document and return its SHA-256."""
    destination = Path(path)
    if destination.is_symlink():
        raise ValueError("evaluation output must not be a symbolic link")
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = PR.canonical_json_bytes(value)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        if destination.is_symlink():
            raise ValueError("evaluation output became a symbolic link")
        os.replace(temporary, destination)
        directory_fd = os.open(destination.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()
    return PR.canonical_sha256(value)


def _paths_refer_to_same_file(left: Path, right: Path) -> bool:
    try:
        return os.path.samefile(left, right)
    except (FileNotFoundError, OSError):
        return left.resolve(strict=False) == right.resolve(strict=False)


def validate_output_path(
    output: str | os.PathLike,
    protected_inputs: Iterable[tuple[str, str | os.PathLike]],
) -> None:
    """Reject output aliases before a long evaluation can replace an input."""
    destination = Path(output)
    if destination.is_symlink():
        raise ValueError("evaluation output must not be a symbolic link")
    for role, raw_path in protected_inputs:
        source = Path(raw_path)
        if _paths_refer_to_same_file(destination, source):
            raise ValueError(f"evaluation output aliases {role}: {source}")


def _training_seed(bundle, context: str) -> int:
    return _exact_int(
        bundle.run_provenance.initial_seed,
        f"{context} initial training seed",
        minimum=0,
        maximum=0xFFFFFFFF,
    )


def _load_cli_inputs(args):
    candidate_path = Path(args.candidate_checkpoint)
    latest_path = Path(args.latest_checkpoint)
    archive_root = Path(args.archive_root)
    candidate_sha256 = OP.file_sha256(candidate_path)
    candidate = S10K.load_checkpoint(candidate_path, archive_root=archive_root)
    if OP.file_sha256(candidate_path) != candidate_sha256:
        raise RuntimeError("candidate checkpoint changed while loading")
    latest_sha256 = OP.file_sha256(latest_path)
    incumbent = K.load_checkpoint(latest_path)
    if OP.file_sha256(latest_path) != latest_sha256:
        raise RuntimeError("latest incumbent checkpoint changed while loading")
    candidate_id = args.candidate_id or candidate_path.stem
    candidate_policy = EvaluationPolicy.network(
        candidate_id,
        candidate.base.learner_state.actor_params,
    )
    latest_policy = EvaluationPolicy.network(
        args.latest_id,
        incumbent.learner_state.actor_params,
    )

    archive_policies: dict[str, EvaluationPolicy] = {}
    discovered_training_seeds = [
        _training_seed(candidate.base, "candidate"),
        _training_seed(incumbent, "latest incumbent"),
    ]
    for entry in candidate.archive_manifest.entries:
        archive_bundle = OP.load_archived_checkpoint(entry, archive_root)
        archive_policies[entry.checkpoint_id] = EvaluationPolicy.network(
            entry.checkpoint_id,
            archive_bundle.learner_state.actor_params,
        )
        discovered_training_seeds.append(
            _training_seed(archive_bundle, f"archive {entry.checkpoint_id}")
        )
    protected = tuple(
        entry.checkpoint_id
        for entry in candidate.archive_manifest.entries
        if entry.protected
    )
    evidence = (
        {}
        if args.seed_evidence is None
        else load_seed_evidence(args.seed_evidence)
    )
    evidence = merge_training_seed_evidence(
        evidence,
        discovered_training_seeds,
    )
    return (
        candidate,
        candidate_policy,
        latest_policy,
        archive_policies,
        protected,
        evidence,
        (candidate_sha256, latest_sha256),
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Play the deterministic Stage 10 promotion matrix and write raw "
            "MatchupResult rows plus the fail-closed promotion report."
        )
    )
    parser.add_argument(
        "--candidate-checkpoint",
        required=True,
        help="Stage 10 candidate checkpoint envelope",
    )
    parser.add_argument(
        "--archive-root",
        required=True,
        help="Root for the candidate checkpoint's external archive",
    )
    parser.add_argument(
        "--latest-checkpoint",
        required=True,
        help="Explicit base training.checkpoint incumbent",
    )
    parser.add_argument(
        "--seed-manifest",
        required=True,
        help="Frozen PromotionSeedManifest JSON",
    )
    parser.add_argument(
        "--seed-evidence",
        help=(
            "JSON object mapping hard_mining/final evaluation domains to "
            "uint32 seed arrays; checkpoint training seeds are added automatically"
        ),
    )
    parser.add_argument(
        "--overrides",
        help=(
            "Optional exact JSON array of explicit PromotionOverride records; "
            "unused or ineligible records fail the override audit"
        ),
    )
    parser.add_argument("--output", required=True, help="Canonical JSON output path")
    parser.add_argument(
        "--candidate-id",
        help="Candidate report ID (defaults to the checkpoint filename stem)",
    )
    parser.add_argument(
        "--latest-id",
        default="latest-incumbent",
        help="Unique opponent ID for the explicit incumbent",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help=(
            "Run one board, one archive opponent, and one script; this profile "
            "can never promote"
        ),
    )
    parser.add_argument(
        "--min-independent-boards",
        type=int,
        default=PR.MIN_PRODUCTION_INDEPENDENT_BOARDS,
        help=(
            "Independent-board minimum per opponent and seat "
            f"(default: {PR.MIN_PRODUCTION_INDEPENDENT_BOARDS})"
        ),
    )
    parser.add_argument(
        "--latest-superiority-margin",
        type=float,
        default=0.0,
        help="Required lower confidence bound versus latest",
    )
    parser.add_argument(
        "--nonregression-tolerance",
        type=float,
        default=0.05,
        help="Allowed lower-bound regression versus archive/scripts",
    )
    parser.add_argument(
        "--require-promotion-gate",
        action="store_true",
        help="Exit nonzero after writing if the promotion gate did not pass",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    protected_inputs = [
        ("candidate checkpoint", args.candidate_checkpoint),
        ("latest checkpoint", args.latest_checkpoint),
        ("seed manifest", args.seed_manifest),
    ]
    if args.seed_evidence is not None:
        protected_inputs.append(("seed evidence", args.seed_evidence))
    if args.overrides is not None:
        protected_inputs.append(("promotion overrides", args.overrides))
    validate_output_path(args.output, protected_inputs)
    manifest = load_seed_manifest(args.seed_manifest)
    overrides = () if args.overrides is None else load_overrides(args.overrides)
    (
        candidate,
        candidate_policy,
        latest_policy,
        archive_policies,
        protected,
        evidence,
        checkpoint_sha256,
    ) = _load_cli_inputs(args)
    archive_root = Path(args.archive_root).resolve()
    protected_inputs.extend(
        (
            f"archive checkpoint {entry.checkpoint_id!r}",
            (archive_root / entry.path).resolve(),
        )
        for entry in candidate.archive_manifest.entries
    )
    validate_output_path(args.output, protected_inputs)
    run = run_evaluation(
        candidate_id=candidate_policy.policy_id,
        candidate_policy=candidate_policy,
        latest_policy=latest_policy,
        archive_policies=archive_policies,
        protected_archive_ids=protected,
        scripted_opponents=candidate.scripted_opponents,
        seed_manifest=manifest,
        other_seed_sets=evidence,
        overrides=overrides,
        quick=args.quick,
        min_independent_boards=args.min_independent_boards,
        latest_superiority_margin=args.latest_superiority_margin,
        nonregression_tolerance=args.nonregression_tolerance,
    )
    candidate_sha256, latest_sha256 = checkpoint_sha256
    if OP.file_sha256(args.candidate_checkpoint) != candidate_sha256:
        raise RuntimeError("candidate checkpoint changed during evaluation")
    if OP.file_sha256(args.latest_checkpoint) != latest_sha256:
        raise RuntimeError("latest incumbent checkpoint changed during evaluation")
    provenance = {
        "candidate_checkpoint": {
            "path": os.fspath(Path(args.candidate_checkpoint)),
            "sha256": candidate_sha256,
        },
        "latest_checkpoint": {
            "path": os.fspath(Path(args.latest_checkpoint)),
            "sha256": latest_sha256,
        },
        "archive_manifest_sha256": OP.manifest_sha256(
            candidate.archive_manifest
        ),
        "script_policy_version": PC.SCRIPT_POLICY_VERSION,
        "evaluation_runner_version": EVALUATION_RUNNER_VERSION,
        "turn_limit": TURN_LIMIT,
        "actor_symmetry": IDENTITY_SYMMETRY,
    }
    document = run.to_document(provenance=provenance)
    validate_output_path(args.output, protected_inputs)
    document_sha256 = atomic_write_json(args.output, document)
    print(
        PR.canonical_json(
            {
                "output": os.fspath(Path(args.output)),
                "sha256": document_sha256,
                "passed": run.report["gates"]["passed"],
                "profile": run.profile,
                "results": len(run.results),
            }
        )
    )
    if args.require_promotion_gate and not run.report["gates"]["passed"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
