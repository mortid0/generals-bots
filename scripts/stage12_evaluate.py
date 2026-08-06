#!/usr/bin/env python3
"""Run the canonical Stage 12 JAX held-out evaluation matrix.

The runner uses the shipping eight-view policy and wire-only tactical adapter,
not the privileged Stage 10 tactical path.  Every selected board/opponent pair
is played in both seats inside one JIT-compiled live-engine loop per opponent.
The output envelope keeps execution provenance separate from the reconstructible
``training.final_evaluation`` evidence document.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence


REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import jax
import jax.numpy as jnp
import jax.random as jrandom
import numpy as np

from competition import action_trace as AT
from competition.action_trace import joint_action_sha256
from competition.fixed_boards import (
    BOARD_GENERATION_CONTRACT,
    generate_evaluation_board as generate_fixed_board,
)
from generals.core import game
from generals.core.env import GeneralsEnv
from generals.modifiers import build_castles as BC
from generals.modifiers import deathtouch as DT
from training import actor_export as AE
from training import checkpoint as K
from training import deployed_policy as DP
from training import deployment as D
from training import features as F
from training import final_evaluation as E
from training import memory as M
from training import network as N
from training import policy as P
from training import population_collector as PC
from training import tactical as T
from training import tactical_version as TV
from training import wire as W


RUNNER_VERSION = 3
ENVELOPE_FORMAT = "generals-bots.stage12-evaluation"
ENVELOPE_VERSION = 3
CATALOG_FORMAT = "generals-bots.stage12-opponent-catalog"
CATALOG_VERSION = 1
POLICY_NETWORK = "network"
POLICY_SCRIPT = "script"
POLICY_KINDS = (POLICY_NETWORK, POLICY_SCRIPT)
PASS_ACTION = jnp.asarray((1, 0, 0, 0, 0), dtype=jnp.int32)


def _clean_string(value: Any, context: str) -> str:
    if type(value) is not str or not value or value.strip() != value:
        raise ValueError(f"{context} must be a nonempty clean string")
    return value


@dataclass(frozen=True)
class JaxPolicy:
    """One network variant or bundled wire-only script."""

    policy_id: str
    kind: str
    actor_params: Any = None
    variant: DP.DeployedPolicyVariant | None = None
    script_name: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "policy_id", _clean_string(self.policy_id, "policy_id"))
        if self.kind not in POLICY_KINDS:
            raise ValueError(f"policy kind must be one of {POLICY_KINDS}")
        if self.kind == POLICY_NETWORK:
            if self.actor_params is None or self.script_name is not None:
                raise ValueError("network policy requires params and cannot name a script")
            object.__setattr__(
                self,
                "variant",
                DP.resolve_variant(DP.FULL if self.variant is None else self.variant),
            )
        else:
            if self.actor_params is not None or self.variant is not None:
                raise ValueError("script policy cannot contain network state")
            if self.script_name not in PC.SCRIPT_NAMES:
                raise ValueError(
                    f"script policy must name one of {tuple(sorted(PC.SCRIPT_NAMES))}"
                )

    @classmethod
    def network(
        cls,
        policy_id: str,
        actor_params: Any,
        variant: DP.DeployedPolicyVariant = DP.FULL,
    ) -> "JaxPolicy":
        return cls(policy_id, POLICY_NETWORK, actor_params, variant, None)

    @classmethod
    def script(cls, policy_id: str, script_name: str) -> "JaxPolicy":
        return cls(policy_id, POLICY_SCRIPT, None, None, script_name)


@dataclass(frozen=True)
class JaxOutcome:
    score: int
    turns: int
    winner: int
    terminal: bool
    action_digests: tuple[str, ...] = ()


@dataclass(frozen=True)
class LoadedCppEvidence:
    """Canonical C++ rows plus their authenticated source, when available."""

    records: tuple[E.CppGameRecord, ...]
    source_path: str
    source_sha256: str
    envelope: dict[str, Any] | None = None

    @property
    def kind(self) -> str:
        return "envelope" if self.envelope is not None else "raw_quick_rows"

    def provenance_reference(self) -> dict[str, Any]:
        reference = {
            "kind": self.kind,
            "eligible": bool(self.envelope is not None and self.envelope["eligible"]),
            "path": self.source_path,
            "sha256": self.source_sha256,
            "record_count": len(self.records),
            "records_sha256": E.canonical_sha256(
                [record.to_dict() for record in self.records]
            ),
        }
        if self.envelope is not None:
            reference["envelope"] = self.envelope
            reference["envelope_sha256"] = E.canonical_sha256(self.envelope)
            if self.envelope["profile"] == E.PROFILE_FULL:
                candidate = self.envelope["provenance"]["candidate"]
                actor_source = candidate.get("actor_source") or {}
                submission = candidate.get("submission_content") or {}
                reference["candidate_actor_export_sha256"] = actor_source.get(
                    "actor_export_sha256"
                )
                reference["candidate_checkpoint_sha256"] = actor_source.get("source_sha256")
                reference["submission_content_manifest_sha256"] = submission.get("content_manifest_sha256")
        return reference

    def scan_action_traces(self, case_keys, entry_sink) -> int:
        if self.envelope is None:
            raise ValueError("raw quick C++ rows do not provide an action-trace sidecar")
        descriptor = self.envelope.get("action_trace_sidecar")
        if descriptor is None:
            raise ValueError("C++ evidence does not provide an action-trace sidecar")
        return AT.scan_action_trace_sidecar(
            descriptor,
            entry_sink,
            case_keys=case_keys,
            runner=E.RUNNER_CPP,
            candidate_id=self.envelope["config"]["candidate_id"],
        )


def _transition(env: GeneralsEnv, state, actions):
    if env.build_castles:
        state, actions = BC.apply_build_actions(state, actions)
    if env.deathtouch_turn is not None:
        return DT.step(state, actions, env.deathtouch_turn)
    return game.step(state, actions)


def _observe(env: GeneralsEnv, state, seat, memory):
    observation = (
        game.get_full_observation(state, seat)
        if env.perfect_info
        else game.get_observation(state, seat)
    )
    frame = W.encode_wire(observation)
    memory = M.init_from_frame(frame) if memory is None else M.update(memory, frame)
    return frame, memory


def _script_key(seed, dimension, turn, seat):
    height, width = dimension
    key = jrandom.fold_in(jrandom.PRNGKey(seed), height * 32 + width)
    key = jrandom.fold_in(key, turn)
    return jrandom.fold_in(key, seat)


def _network_action(params, variant, frame, memory, state, seat):
    decision = DP.deployed_policy_decision(
        params, frame, memory, seat, state.grid_dims, variant
    )
    engine_legal = T.is_action_legal(
        state, seat, decision.final_action, build_enabled=True
    )
    return decision.final_action, decision.valid & engine_legal


def _script_action(script_name, frame, memory, state, seat, seed, dimension):
    inputs = F.actor_inputs(frame, memory, seat, state.grid_dims)
    action, _, adapter_valid = PC.scripted_action_by_name(
        script_name,
        inputs,
        _script_key(seed, dimension, state.time, seat),
    )
    engine_legal = T.is_action_legal(state, seat, action, build_enabled=True)
    inputs_finite = jnp.all(jnp.isfinite(inputs.planes)) & jnp.all(
        jnp.isfinite(inputs.scalars)
    )
    return action.astype(jnp.int32), adapter_valid & engine_legal & inputs_finite


def _select_active(active, new, old):
    mask = active
    for _ in range(new.ndim - active.ndim):
        mask = mask[..., None]
    return jnp.where(mask, new, old)


def _play_games_device(
    env: GeneralsEnv,
    candidate_params,
    opponent_params,
    initial_states,
    seeds,
    dimensions,
    max_turn,
    opponent_kind: str,
    opponent_variant: DP.DeployedPolicyVariant,
    script_name: str | None,
):
    """Play a complete opponent pairing over boards and candidate seat swaps."""

    states = jax.tree.map(
        lambda value: jnp.stack((value, value), axis=0), initial_states
    )

    def initial_observations(orientation_states, seat):
        return jax.vmap(lambda state: _observe(env, state, seat, None))(
            orientation_states
        )

    frames0, memories0 = jax.vmap(
        lambda orientation_states: initial_observations(orientation_states, 0)
    )(states)
    frames1, memories1 = jax.vmap(
        lambda orientation_states: initial_observations(orientation_states, 1)
    )(states)
    finished = states.time >= max_turn
    turns = jnp.zeros_like(states.time, dtype=jnp.int32)
    winners = jnp.full_like(states.winner, -1, dtype=jnp.int32)
    terminal = jnp.zeros_like(finished, dtype=jnp.bool_)
    violations = jnp.zeros((*finished.shape, 2), dtype=jnp.bool_)
    violation_turns = jnp.full(violations.shape, -1, dtype=jnp.int32)
    action_trace = jnp.zeros(
        (E.TURN_LIMIT, *finished.shape, 2, 5), dtype=jnp.int32
    )
    trace_index = jnp.int32(0)

    def condition(carry):
        return jnp.any(~carry[5])

    def body(carry):
        (
            state,
            frame0,
            memory0,
            frame1,
            memory1,
            done,
            turn_counts,
            recorded_winners,
            recorded_terminal,
            recorded_violations,
            recorded_violation_turns,
            recorded_actions,
            recorded_trace_index,
        ) = carry
        active = ~done

        def actions_for_seat(frames, memories, orientation_states, seat):
            # The orientation axis is exactly the two candidate seat swaps and
            # is therefore known while tracing.  Keep policy selection on this
            # Python-static axis: a traced ``lax.cond(index == seat, ...)`` under
            # ``vmap`` lowers to a select and evaluates both networks for both
            # orientations.
            orientation_outputs = []
            for orientation in (0, 1):
                orient_frames = jax.tree.map(
                    lambda value: value[orientation], frames
                )
                orient_memories = jax.tree.map(
                    lambda value: value[orientation], memories
                )
                orient_states = jax.tree.map(
                    lambda value: value[orientation], orientation_states
                )
                if orientation == seat:
                    one_action = lambda frame, memory, state, seed, dimension: (
                        _network_action(
                            candidate_params,
                            DP.FULL,
                            frame,
                            memory,
                            state,
                            seat,
                        )
                    )
                elif opponent_kind == POLICY_NETWORK:
                    one_action = lambda frame, memory, state, seed, dimension: (
                        _network_action(
                            opponent_params,
                            opponent_variant,
                            frame,
                            memory,
                            state,
                            seat,
                        )
                    )
                else:
                    one_action = lambda frame, memory, state, seed, dimension: (
                        _script_action(
                            script_name,
                            frame,
                            memory,
                            state,
                            seat,
                            seed,
                            dimension,
                        )
                    )
                orientation_outputs.append(
                    jax.vmap(one_action)(
                        orient_frames,
                        orient_memories,
                        orient_states,
                        seeds,
                        dimensions,
                    )
                )
            return jax.tree.map(
                lambda *values: jnp.stack(values, axis=0),
                *orientation_outputs,
            )

        actions0, valid0 = actions_for_seat(frame0, memory0, state, 0)
        actions1, valid1 = actions_for_seat(frame1, memory1, state, 1)
        actions = jnp.stack((actions0, actions1), axis=2)
        valid = jnp.stack((valid0, valid1), axis=2)
        invalid = active[..., None] & ~valid
        first_invalid = invalid & ~recorded_violations
        recorded_violations = recorded_violations | invalid
        recorded_violation_turns = jnp.where(
            first_invalid, state.time[..., None], recorded_violation_turns
        )
        actions = jnp.where(valid[..., None], actions, PASS_ACTION)
        recorded_actions = recorded_actions.at[recorded_trace_index].set(actions)
        recorded_trace_index = recorded_trace_index + jnp.int32(1)

        advanced, info = jax.vmap(
            lambda orientation_states, orientation_actions: jax.vmap(
                lambda one_state, two_actions: _transition(
                    env, one_state, two_actions
                )
            )(orientation_states, orientation_actions)
        )(state, actions)
        advanced = jax.tree.map(
            lambda old, new: _select_active(active, new, old), state, advanced
        )
        ended = active & info.is_done
        recorded_winners = jnp.where(ended, info.winner, recorded_winners)
        recorded_terminal = recorded_terminal | ended
        turn_counts = turn_counts + active.astype(jnp.int32)
        done = done | ended | (active & (advanced.time >= max_turn)) | jnp.any(
            invalid, axis=-1
        )

        def next_observations(orientation_states, orientation_memories, seat):
            return jax.vmap(
                lambda one_state, one_memory: _observe(
                    env, one_state, seat, one_memory
                )
            )(orientation_states, orientation_memories)

        next_frames0, next_memories0 = jax.vmap(
            lambda orientation_states, orientation_memories: next_observations(
                orientation_states, orientation_memories, 0
            )
        )(advanced, memory0)
        next_frames1, next_memories1 = jax.vmap(
            lambda orientation_states, orientation_memories: next_observations(
                orientation_states, orientation_memories, 1
            )
        )(advanced, memory1)
        frame0 = jax.tree.map(
            lambda old, new: _select_active(active, new, old), frame0, next_frames0
        )
        memory0 = jax.tree.map(
            lambda old, new: _select_active(active, new, old), memory0, next_memories0
        )
        frame1 = jax.tree.map(
            lambda old, new: _select_active(active, new, old), frame1, next_frames1
        )
        memory1 = jax.tree.map(
            lambda old, new: _select_active(active, new, old), memory1, next_memories1
        )
        return (
            advanced,
            frame0,
            memory0,
            frame1,
            memory1,
            done,
            turn_counts,
            recorded_winners,
            recorded_terminal,
            recorded_violations,
            recorded_violation_turns,
            recorded_actions,
            recorded_trace_index,
        )

    outputs = jax.lax.while_loop(
        condition,
        body,
        (
            states,
            frames0,
            memories0,
            frames1,
            memories1,
            finished,
            turns,
            winners,
            terminal,
            violations,
            violation_turns,
            action_trace,
            trace_index,
        ),
    )
    turns, winners, terminal, violations, violation_turns = outputs[6:11]
    action_trace = outputs[11]
    candidate_seats = jnp.arange(2, dtype=jnp.int32)[:, None]
    scores = jnp.where(
        terminal & (winners >= 0),
        jnp.where(winners == candidate_seats, 1, -1),
        0,
    ).astype(jnp.int32)
    return (
        scores,
        turns,
        winners,
        terminal,
        violations,
        violation_turns,
        action_trace,
    )


_PLAY_GAMES_DEVICE = jax.jit(
    _play_games_device, static_argnums=(0, 7, 8, 9)
)


def play_games_batched(
    initial_states: Sequence[game.GameState],
    candidate: JaxPolicy,
    opponent: JaxPolicy,
    *,
    boards: Sequence[E.BoardCase],
    max_turn: int = E.TURN_LIMIT,
    env: GeneralsEnv | None = None,
) -> tuple[tuple[JaxOutcome, ...], tuple[JaxOutcome, ...]]:
    """Play one opponent matrix with both candidate seats on device."""

    if candidate.kind != POLICY_NETWORK or candidate.variant != DP.FULL:
        raise ValueError("evaluated candidate must be the full deployed network")
    states = tuple(initial_states)
    cases = tuple(boards)
    if not states or len(states) != len(cases):
        raise ValueError("initial states and board cases must align and be nonempty")
    if type(max_turn) is not int or not 1 <= max_turn <= E.TURN_LIMIT:
        raise ValueError(f"max_turn must lie in 1..{E.TURN_LIMIT}")
    env = GeneralsEnv(mode="competition", pool_size=16) if env is None else env
    stacked = jax.tree.map(lambda *values: jnp.stack(values), *states)
    actual_dims = tuple(
        map(tuple, np.asarray(jax.device_get(stacked.grid_dims)).tolist())
    )
    expected_dims = tuple((case.height, case.width) for case in cases)
    if actual_dims != expected_dims:
        raise ValueError("initial state dimensions do not match board cases")
    opponent_params = (
        opponent.actor_params
        if opponent.kind == POLICY_NETWORK
        else candidate.actor_params
    )
    variant = opponent.variant if opponent.variant is not None else DP.FULL
    raw = _PLAY_GAMES_DEVICE(
        env,
        candidate.actor_params,
        opponent_params,
        stacked,
        jnp.asarray([case.seed for case in cases], dtype=jnp.uint32),
        jnp.asarray(expected_dims, dtype=jnp.int32),
        jnp.int32(max_turn),
        opponent.kind,
        variant,
        opponent.script_name,
    )
    scores, turns, winners, terminal, violations, violation_turns, action_trace = (
        np.asarray(value) for value in jax.device_get(raw)
    )
    locations = np.argwhere(violations)
    if locations.size:
        orientation, board_index, acting_seat = map(int, locations[0])
        raise RuntimeError(
            "non-finite or illegal Stage 12 action on "
            f"{cases[board_index].board_key}, opponent={opponent.policy_id!r}, "
            f"candidate_seat={orientation}, acting_seat={acting_seat}, "
            f"turn={int(violation_turns[orientation, board_index, acting_seat])}"
        )
    return tuple(
        tuple(
            JaxOutcome(
                int(scores[seat, index]),
                int(turns[seat, index]),
                int(winners[seat, index]),
                bool(terminal[seat, index]),
                tuple(
                    joint_action_sha256(action_trace[turn, seat, index])
                    for turn in range(int(turns[seat, index]))
                ),
            )
            for index in range(len(cases))
        )
        for seat in (0, 1)
    )


def _selected_scope(manifest, config, profile):
    keys = E.expected_jax_case_keys(manifest, config, profile)
    board_keys = {key[0] for key in keys}
    opponent_ids = {key[1] for key in keys}
    return (
        tuple(board for board in manifest.cases if board.board_key in board_keys),
        tuple(
            opponent
            for opponent in config.opponents
            if opponent.opponent_id in opponent_ids
        ),
    )


def run_evaluation(
    manifest: E.HeldOutManifest,
    config: E.EvaluationConfig,
    seed_evidence: E.SeedEvidence,
    candidate: JaxPolicy,
    policies: Mapping[str, JaxPolicy],
    *,
    profile: str = E.PROFILE_FULL,
    max_turn: int = E.TURN_LIMIT,
    cpp_records: Sequence[E.CppGameRecord] = (),
    play_fn=play_games_batched,
    trace_sink=None,
) -> dict[str, Any]:
    """Run the selected profile and return strict final-evaluation evidence."""

    if type(max_turn) is not int or max_turn != E.TURN_LIMIT:
        raise ValueError(
            f"Stage 12 evaluation turn limit must equal {E.TURN_LIMIT}"
        )

    if candidate.policy_id != config.candidate_id:
        raise ValueError("candidate policy ID must match evaluation config")
    boards, opponents = _selected_scope(manifest, config, profile)
    required = {opponent.opponent_id for opponent in opponents}
    if set(policies) != {opponent.opponent_id for opponent in config.opponents}:
        raise ValueError("policy map must contain exactly every configured opponent")
    env = GeneralsEnv(mode="competition", pool_size=16)
    initial = tuple(generate_fixed_board(board, env=env) for board in boards)
    records: list[E.JaxGameRecord] = []
    for opponent_spec in opponents:
        policy = policies[opponent_spec.opponent_id]
        outcomes = play_fn(
            initial,
            candidate,
            policy,
            boards=boards,
            max_turn=max_turn,
            env=env,
        )
        for candidate_seat in (0, 1):
            for board, outcome in zip(boards, outcomes[candidate_seat], strict=True):
                record = E.JaxGameRecord(
                    config.candidate_id,
                    opponent_spec.opponent_id,
                    board,
                    candidate_seat,
                    outcome.score,
                    outcome.turns,
                    action_digests=outcome.action_digests,
                )
                if trace_sink is not None and record.action_digests:
                    trace_sink(record)
                    record = dataclasses.replace(record, action_digests=())
                records.append(record)
    assert required
    return E.build_evaluation_document(
        manifest,
        config,
        seed_evidence,
        (*records, *cpp_records),
        profile=profile,
    )


def localize_action_trace_mismatches(
    evaluation: Mapping[str, Any],
    jax_scanner,
    cpp_scanner,
) -> tuple[dict[str, Any], ...]:
    """Open detailed traces only when compact JAX/C++ roots actually differ."""

    mismatches = evaluation["coverage"]["cpp"][
        "jax_action_parity_mismatches"
    ]
    keys = tuple(
        sorted(
            (
                item["board_key"],
                item["opponent_id"],
                item["candidate_seat"],
            )
            for item in mismatches
            if item["reason"] == "action_trace_mismatch"
        )
    )
    if not keys:
        return ()
    key_set = set(keys)
    if len(key_set) != len(keys):
        raise ValueError("duplicate action-trace mismatch case key")
    expected = {
        (row["runner"], row["board_key"], row["opponent_id"], row["candidate_seat"]): row
        for row in evaluation["records"]
        if row["runner"] in (E.RUNNER_JAX, E.RUNNER_CPP)
        and (row["board_key"], row["opponent_id"], row["candidate_seat"])
        in key_set
    }
    expected_keys = {
        (runner, *key)
        for runner in (E.RUNNER_JAX, E.RUNNER_CPP)
        for key in keys
    }
    if set(expected) != expected_keys:
        raise ValueError("compact report is missing action-trace mismatch rows")

    def validate_entry(entry, runner):
        if not isinstance(entry, AT.ActionTraceEntry):
            raise TypeError("action-trace scanner produced an invalid entry")
        row = expected.get((runner, *entry.case_key))
        if row is None or entry.runner != runner:
            raise ValueError(f"unexpected {runner} action-trace sidecar row")
        if (
            entry.candidate_id != row["candidate_id"]
            or entry.turns != row["turns"]
            or entry.action_trace_sha256 != row["action_trace_sha256"]
        ):
            raise ValueError(
                f"{runner} action-trace sidecar does not match compact row"
            )
        return row

    jax_offsets: dict[tuple[str, str, int], tuple[int, int]] = {}
    cpp_seen: set[tuple[str, str, int]] = set()
    diagnostics: list[dict[str, Any]] = []
    with tempfile.TemporaryFile(mode="w+b") as packed_jax:
        def accept_jax(entry):
            validate_entry(entry, E.RUNNER_JAX)
            if entry.case_key in jax_offsets:
                raise ValueError("duplicate JAX action-trace sidecar row")
            offset = packed_jax.tell()
            payload = b"".join(
                bytes.fromhex(digest) for digest in entry.action_digests
            )
            packed_jax.write(payload)
            jax_offsets[entry.case_key] = (offset, len(payload))

        jax_scanner(keys, accept_jax)
        if set(jax_offsets) != key_set:
            raise ValueError("jax action-trace sidecar is missing mismatch rows")

        def accept_cpp(entry):
            validate_entry(entry, E.RUNNER_CPP)
            if entry.case_key in cpp_seen:
                raise ValueError("duplicate C++ action-trace sidecar row")
            cpp_seen.add(entry.case_key)
            offset, length = jax_offsets[entry.case_key]
            packed_jax.seek(offset)
            payload = packed_jax.read(length)
            if len(payload) != length or length % 32:
                raise RuntimeError("packed JAX action trace is truncated")
            jax_row = expected[(E.RUNNER_JAX, *entry.case_key)]
            jax_entry = AT.ActionTraceEntry(
                jax_row["candidate_id"],
                E.RUNNER_JAX,
                entry.board_key,
                entry.opponent_id,
                entry.candidate_seat,
                tuple(
                    payload[index : index + 32].hex()
                    for index in range(0, length, 32)
                ),
            )
            if jax_entry.action_trace_sha256 != jax_row["action_trace_sha256"]:
                raise RuntimeError("packed JAX action trace hash mismatch")
            localized = AT.localize_action_trace_mismatches(
                (jax_entry,), (entry,)
            )
            if len(localized) != 1:
                raise ValueError("action-trace mismatch unexpectedly localized equal")
            diagnostics.extend(localized)

        cpp_scanner(keys, accept_cpp)
    if cpp_seen != key_set:
        raise ValueError("cpp action-trace sidecar is missing mismatch rows")
    if {(
        item["board_key"], item["opponent_id"], item["candidate_seat"]
    ) for item in diagnostics} != set(keys):
        raise ValueError("action-trace localization did not cover every mismatch")
    return tuple(
        sorted(
            diagnostics,
            key=lambda item: (
                item["board_key"],
                item["opponent_id"],
                item["candidate_seat"],
            ),
        )
    )


def _reject_constant(token: str):
    raise ValueError(f"JSON contains invalid numeric constant {token}")


def _reject_duplicates(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"JSON contains duplicate key {key!r}")
        result[key] = value
    return result


def load_json(path: str | os.PathLike, context: str) -> Any:
    try:
        with Path(path).open("r", encoding="utf-8") as handle:
            return json.load(
                handle,
                parse_constant=_reject_constant,
                object_pairs_hook=_reject_duplicates,
            )
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"could not read {context}: {path}") from error


def _cpp_runner_module():
    try:
        from scripts import stage12_cpp_evaluate as cpp_runner
    except ModuleNotFoundError as error:
        if error.name != "scripts":
            raise
        import stage12_cpp_evaluate as cpp_runner
    return cpp_runner


def load_cpp_evidence(
    path: str | os.PathLike,
    manifest: E.HeldOutManifest,
    config: E.EvaluationConfig,
    profile: str,
) -> LoadedCppEvidence:
    """Load canonical C++ evidence; raw rows are quick-profile only."""

    value = load_json(path, "C++ records")
    envelope = None
    if type(value) is list:
        if profile != E.PROFILE_QUICK:
            raise ValueError("raw C++ record arrays are quick-profile only")
        records = tuple(E.CppGameRecord.from_dict(row) for row in value)
    elif type(value) is dict:
        envelope = _cpp_runner_module().validate_envelope(value)
        if envelope["manifest_sha256"] != manifest.sha256:
            raise ValueError("C++ envelope manifest does not match JAX evaluation")
        if envelope["config_sha256"] != E.canonical_sha256(config.to_dict()):
            raise ValueError("C++ envelope config does not match JAX evaluation")
        if envelope["profile"] != profile:
            raise ValueError("C++ envelope profile does not match JAX evaluation")
        if envelope["provenance"]["runtime_config"]["turn_limit"] != E.TURN_LIMIT:
            raise ValueError("C++ envelope must use the full 1200-turn horizon")
        records = tuple(
            E.CppGameRecord.from_dict(row) for row in envelope["records"]
        )
    else:
        raise TypeError("C++ records must be a JSON array or C++ evidence envelope")
    # Require the exact representation that the source digest authenticates.
    if Path(path).read_bytes() != E.canonical_json_bytes(value):
        raise ValueError("C++ records file must be canonical JSON")
    resolved = Path(path).resolve()
    return LoadedCppEvidence(
        records,
        os.fspath(resolved),
        file_sha256(resolved),
        envelope,
    )


def file_sha256(path: str | os.PathLike) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write_json(path: str | os.PathLike, value: Any) -> str:
    destination = Path(path)
    if destination.is_symlink():
        raise ValueError("evaluation output must not be a symlink")
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = E.canonical_json_bytes(value)
    temporary = None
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
            raise ValueError("evaluation output became a symlink")
        os.replace(temporary, destination)
        temporary = None
        descriptor = os.open(destination.parent, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()
    return hashlib.sha256(payload).hexdigest()


def _same_path(left: Path, right: Path) -> bool:
    try:
        return os.path.samefile(left, right)
    except (OSError, FileNotFoundError):
        return left.resolve(strict=False) == right.resolve(strict=False)


def validate_output_path(
    output: str | os.PathLike, protected: Sequence[tuple[str, str | os.PathLike]]
) -> None:
    destination = Path(output)
    if destination.is_symlink():
        raise ValueError("evaluation output must not be a symlink")
    for role, path in protected:
        if _same_path(destination, Path(path)):
            raise ValueError(f"evaluation output aliases {role}: {path}")


def load_catalog(
    path: str | os.PathLike, config: E.EvaluationConfig
) -> tuple[dict[str, dict[str, Any]], tuple[Path, ...]]:
    document = load_json(path, "opponent catalog")
    if type(document) is not dict or set(document) != {"format", "version", "opponents"}:
        raise ValueError("opponent catalog fields mismatch")
    if document["format"] != CATALOG_FORMAT or document["version"] != CATALOG_VERSION:
        raise ValueError("opponent catalog format/version mismatch")
    raw = document["opponents"]
    if type(raw) is not dict:
        raise TypeError("opponent catalog opponents must be an object")
    expected = {
        opponent.opponent_id
        for opponent in config.opponents
        if opponent.category != E.CATEGORY_ABLATION
    }
    if set(raw) != expected:
        raise ValueError(
            "opponent catalog IDs mismatch: "
            f"missing={sorted(expected - set(raw))}, extra={sorted(set(raw) - expected)}"
        )
    base = Path(path).resolve().parent
    normalized: dict[str, dict[str, Any]] = {}
    checkpoints = []
    for opponent_id in sorted(raw):
        spec = raw[opponent_id]
        if type(spec) is not dict or "kind" not in spec:
            raise TypeError(f"catalog opponent {opponent_id!r} must be an object")
        category = config.opponent_map[opponent_id].category
        if spec["kind"] == POLICY_SCRIPT:
            if set(spec) != {"kind", "script"} or spec["script"] not in PC.SCRIPT_NAMES:
                raise ValueError(f"invalid script catalog entry {opponent_id!r}")
            normalized[opponent_id] = dict(spec)
            if category != E.CATEGORY_BUNDLED:
                raise ValueError("only CATEGORY_BUNDLED entries may use scripts")
        elif spec["kind"] == "checkpoint":
            if set(spec) != {"kind", "path"} or type(spec["path"]) is not str:
                raise ValueError(f"invalid checkpoint catalog entry {opponent_id!r}")
            checkpoint = Path(spec["path"])
            if category == E.CATEGORY_BUNDLED:
                raise ValueError("CATEGORY_BUNDLED entries must use bundled scripts")
            checkpoint = checkpoint if checkpoint.is_absolute() else base / checkpoint
            checkpoint = checkpoint.resolve()
            normalized[opponent_id] = {"kind": "checkpoint", "path": os.fspath(checkpoint)}
            checkpoints.append(checkpoint)
        else:
            raise ValueError(f"unknown catalog policy kind for {opponent_id!r}")
    bundled_scripts = tuple(
        normalized[opponent.opponent_id].get("script")
        for opponent in config.opponents
        if opponent.category == E.CATEGORY_BUNDLED
    )
    if sorted(bundled_scripts, key=lambda item: "" if item is None else item) != sorted(
        PC.SCRIPT_NAMES
    ):
        raise ValueError(
            "CATEGORY_BUNDLED must represent every bundled script exactly once: "
            f"expected={sorted(PC.SCRIPT_NAMES)}, got={sorted(map(str, bundled_scripts))}"
        )
    return normalized, tuple(checkpoints)


def _checkpoint_policy(path: Path, policy_id: str):
    before = file_sha256(path)
    bundle = K.load_checkpoint(path)
    after = file_sha256(path)
    if before != after:
        raise RuntimeError(f"checkpoint changed while loading: {path}")
    policy = JaxPolicy.network(policy_id, bundle.learner_state.actor_params)
    actor = AE.parse_actor_export(AE.serialize_actor(policy.actor_params))
    training_seed = bundle.run_provenance.initial_seed
    if type(training_seed) is not int or not 0 <= training_seed <= 0xFFFFFFFF:
        raise ValueError("checkpoint training seed must fit uint32")
    return policy, before, actor.sha256, training_seed


def load_policies(
    candidate_checkpoint: str | os.PathLike,
    config: E.EvaluationConfig,
    catalog: Mapping[str, Mapping[str, Any]],
):
    candidate_path = Path(candidate_checkpoint).resolve()
    (
        candidate,
        candidate_hash,
        candidate_actor_hash,
        candidate_training_seed,
    ) = _checkpoint_policy(
        candidate_path, config.candidate_id
    )
    checkpoint_owners = {candidate_hash: config.candidate_id}
    policies: dict[str, JaxPolicy] = {}
    provenance = []
    for opponent in config.opponents:
        opponent_id = opponent.opponent_id
        if opponent.category == E.CATEGORY_ABLATION:
            variant = DP.resolve_variant(opponent_id)
            policies[opponent_id] = JaxPolicy.network(
                opponent_id, candidate.actor_params, variant
            )
            provenance.append(
                {"opponent_id": opponent_id, "kind": "candidate_ablation", "variant": variant.name}
            )
            continue
        spec = catalog[opponent_id]
        if spec["kind"] == POLICY_SCRIPT:
            policies[opponent_id] = JaxPolicy.script(opponent_id, spec["script"])
            provenance.append(
                {"opponent_id": opponent_id, "kind": POLICY_SCRIPT, "script": spec["script"]}
            )
        else:
            policy, digest, actor_digest, _ = _checkpoint_policy(
                Path(spec["path"]), opponent_id
            )
            policies[opponent_id] = policy
            previous = checkpoint_owners.get(digest)
            if previous is not None:
                raise ValueError(
                    "checkpoint digest reused by distinct policy IDs: "
                    f"{previous!r} and {opponent_id!r}"
                )
            checkpoint_owners[digest] = opponent_id
            provenance.append(
                {
                    "opponent_id": opponent_id,
                    "kind": "checkpoint",
                    "path": spec["path"],
                    "sha256": digest,
                    "actor_export_sha256": actor_digest,
                }
            )
    return candidate, policies, {
        "candidate_checkpoint": {
            "path": os.fspath(candidate_path),
            "sha256": candidate_hash,
        },
        "candidate_actor_export_sha256": candidate_actor_hash,
        "candidate_training_seed": candidate_training_seed,
        "opponents": provenance,
    }


def _assert_policy_hashes_unchanged(provenance: Mapping[str, Any]) -> None:
    files = [("candidate checkpoint", provenance["candidate_checkpoint"])]
    files.extend(
        (f"opponent checkpoint {entry['opponent_id']!r}", entry)
        for entry in provenance["opponents"]
        if entry["kind"] == "checkpoint"
    )
    for role, evidence in files:
        if file_sha256(evidence["path"]) != evidence["sha256"]:
            raise RuntimeError(f"{role} changed during evaluation")


def _version_provenance() -> dict[str, int]:
    return {
        "action_abi_version": P.ACTION_ABI_VERSION,
        "actor_export_format_version": AE.FORMAT_VERSION,
        "channel_abi_version": F.CHANNEL_ABI_VERSION,
        "deployed_policy_version": DP.DEPLOYED_POLICY_VERSION,
        "deployment_tactical_adapter_version": D.DEPLOYMENT_TACTICAL_ADAPTER_VERSION,
        "memory_abi_version": M.MEMORY_ABI_VERSION,
        "scalar_abi_version": F.SCALAR_ABI_VERSION,
        "script_policy_version": PC.SCRIPT_POLICY_VERSION,
        "tactical_version": TV.TACTICAL_VERSION,
        "weight_abi_version": N.WEIGHT_ABI_VERSION,
        "wire_abi_version": W.WIRE_ABI_VERSION,
    }


def _require_exact_object(
    value: Any, fields: set[str], context: str
) -> dict[str, Any]:
    if type(value) is not dict or set(value) != fields:
        raise ValueError(f"{context} fields mismatch")
    return value


def _validate_sha256(value: Any, context: str) -> str:
    if (
        type(value) is not str
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{context} must be a lowercase SHA-256 digest")
    return value


def _validate_file_descriptor(value: Any, context: str) -> dict[str, Any]:
    descriptor = _require_exact_object(value, {"path", "sha256"}, context)
    _clean_string(descriptor["path"], f"{context} path")
    if not Path(descriptor["path"]).is_absolute():
        raise ValueError(f"{context} path must be absolute")
    _validate_sha256(descriptor["sha256"], f"{context} sha256")
    return descriptor


def _validate_policy_inputs(
    evaluation: Mapping[str, Any], value: Any
) -> dict[str, Any]:
    policy_inputs = _require_exact_object(
        value,
        {
            "candidate_checkpoint",
            "candidate_actor_export_sha256",
            "candidate_training_seed",
            "opponents",
            "seed_evidence",
        },
        "outer policy_inputs",
    )
    candidate_checkpoint = _validate_file_descriptor(
        policy_inputs["candidate_checkpoint"],
        "outer candidate checkpoint",
    )
    _validate_sha256(
        policy_inputs["candidate_actor_export_sha256"],
        "outer candidate actor export",
    )
    training_seed = policy_inputs["candidate_training_seed"]
    if type(training_seed) is not int or not 0 <= training_seed <= 0xFFFFFFFF:
        raise ValueError("outer candidate training seed must fit uint32")
    seed_evidence = E.SeedEvidence.from_dict(policy_inputs["seed_evidence"])
    manifest = E.HeldOutManifest.from_dict(evaluation["manifest"])
    expected_seed_report = seed_evidence.validate_disjoint(manifest)
    if evaluation["seed_disjointness"] != expected_seed_report:
        raise ValueError("outer seed evidence does not reconstruct the seed report")
    if training_seed not in seed_evidence.domain_map["training"]:
        raise ValueError(
            "candidate checkpoint training seed is absent from training seed evidence"
        )
    entries = policy_inputs["opponents"]
    if type(entries) is not list:
        raise TypeError("outer policy_inputs opponents must be an array")
    config = E.EvaluationConfig.from_dict(evaluation["config"])
    if len(entries) != len(config.opponents):
        raise ValueError("outer policy_inputs opponent count mismatch")

    checkpoint_digests = {candidate_checkpoint["sha256"]}
    bundled_scripts: list[str] = []
    for opponent, entry in zip(config.opponents, entries, strict=True):
        context = f"outer policy opponent {opponent.opponent_id!r}"
        if type(entry) is not dict or entry.get("opponent_id") != opponent.opponent_id:
            raise ValueError(f"{context} identity/order mismatch")
        if opponent.category == E.CATEGORY_ABLATION:
            _require_exact_object(
                entry,
                {"opponent_id", "kind", "variant"},
                context,
            )
            expected_variant = DP.resolve_variant(opponent.opponent_id).name
            if (
                entry["kind"] != "candidate_ablation"
                or entry["variant"] != expected_variant
            ):
                raise ValueError(f"{context} ablation descriptor mismatch")
        elif opponent.category == E.CATEGORY_BUNDLED:
            _require_exact_object(
                entry,
                {"opponent_id", "kind", "script"},
                context,
            )
            if entry["kind"] != POLICY_SCRIPT or entry["script"] not in PC.SCRIPT_NAMES:
                raise ValueError(f"{context} bundled-script descriptor mismatch")
            bundled_scripts.append(entry["script"])
        else:
            _require_exact_object(
                entry,
                {
                    "opponent_id",
                    "kind",
                    "path",
                    "sha256",
                    "actor_export_sha256",
                },
                context,
            )
            if entry["kind"] != "checkpoint":
                raise ValueError(f"{context} must be a checkpoint descriptor")
            _clean_string(entry["path"], f"{context} path")
            if not Path(entry["path"]).is_absolute():
                raise ValueError(f"{context} path must be absolute")
            digest = _validate_sha256(entry["sha256"], f"{context} sha256")
            _validate_sha256(
                entry["actor_export_sha256"],
                f"{context} actor export sha256",
            )
            if digest in checkpoint_digests:
                raise ValueError("outer policy checkpoint digests must be unique")
            checkpoint_digests.add(digest)
    if sorted(bundled_scripts) != sorted(PC.SCRIPT_NAMES):
        raise ValueError(
            "outer policy inputs must represent every bundled script exactly once"
        )
    return policy_inputs


def _validate_outer_provenance(
    evaluation: Mapping[str, Any], provenance: Any
) -> dict[str, Any]:
    provenance = _require_exact_object(
        provenance,
        {
            "action_trace_sidecar",
            "board_generation_contract",
            "cpp_evidence",
            "inputs",
            "jax_version",
            "policy_inputs",
            "profile",
            "runner_version",
            "shipping_variant",
            "turn_limit",
            "versions",
        },
        "outer provenance",
    )
    if provenance["board_generation_contract"] != BOARD_GENERATION_CONTRACT:
        raise ValueError("outer board-generation contract mismatch")
    if provenance["profile"] != evaluation["profile"]:
        raise ValueError("evaluation and provenance profiles mismatch")
    if (
        type(provenance["runner_version"]) is not int
        or provenance["runner_version"] != RUNNER_VERSION
    ):
        raise ValueError("outer runner version mismatch")
    if (
        type(provenance["turn_limit"]) is not int
        or provenance["turn_limit"] != E.TURN_LIMIT
    ):
        raise ValueError(f"outer turn limit must equal {E.TURN_LIMIT}")
    if provenance["jax_version"] != jax.__version__:
        raise ValueError("outer JAX version mismatch")

    expected_variant = {
        "name": DP.FULL.name,
        "ensemble": DP.FULL.ensemble,
        "build_enabled": DP.FULL.build_enabled,
        "tactical_enabled": DP.FULL.tactical_enabled,
    }
    if (
        type(provenance["shipping_variant"]) is not dict
        or E.canonical_json_bytes(provenance["shipping_variant"])
        != E.canonical_json_bytes(expected_variant)
    ):
        raise ValueError("outer shipping variant mismatch")
    expected_versions = _version_provenance()
    if (
        type(provenance["versions"]) is not dict
        or E.canonical_json_bytes(provenance["versions"])
        != E.canonical_json_bytes(expected_versions)
    ):
        raise ValueError("outer ABI/version provenance mismatch")

    raw_trace_descriptor = provenance["action_trace_sidecar"]
    trace_descriptor = (
        None
        if raw_trace_descriptor is None
        else AT.validate_action_trace_sidecar_descriptor(raw_trace_descriptor)
    )
    trace_records = tuple(
        E.game_record_from_dict(row)
        for row in evaluation["records"]
        if row["runner"] == E.RUNNER_JAX and row["action_trace_sha256"]
    )
    if trace_descriptor is not None and (
        trace_descriptor["record_count"] != len(trace_records)
        or trace_descriptor["index_sha256"]
        != AT.action_trace_record_index_sha256(trace_records)
    ):
        raise ValueError("outer action-trace sidecar index does not match JAX rows")
    if evaluation["gates"]["passed"] is True and trace_descriptor is None:
        raise ValueError("a passing final report requires a JAX action-trace sidecar")

    reference = provenance["cpp_evidence"]
    if reference is not None and type(reference) is not dict:
        raise TypeError("outer cpp_evidence must be an object or null")
    expected_input_roles = {
        "manifest",
        "config",
        "seed evidence",
        "opponent catalog",
    }
    if reference is not None:
        expected_input_roles.add("C++ records")
    inputs = provenance["inputs"]
    if type(inputs) is not dict or set(inputs) != expected_input_roles:
        raise ValueError("outer input descriptor roles mismatch")
    for role in sorted(expected_input_roles):
        _validate_file_descriptor(inputs[role], f"outer input {role!r}")
    if reference is not None and (
        inputs["C++ records"]["path"] != reference.get("path")
        or inputs["C++ records"]["sha256"] != reference.get("sha256")
    ):
        raise ValueError("outer C++ input descriptor mismatch")

    _validate_policy_inputs(evaluation, provenance["policy_inputs"])
    _validate_cpp_reference(evaluation, provenance)
    return provenance


def _validate_cpp_candidate_binding(
    cpp_envelope: Mapping[str, Any],
    policy_provenance: Mapping[str, Any],
    candidate_id: str,
) -> None:
    candidate = cpp_envelope["provenance"].get("candidate")
    if type(candidate) is not dict or candidate.get("agent_id") != candidate_id:
        raise ValueError("C++ envelope candidate identity mismatch")
    actor_source = candidate.get("actor_source")
    weights = candidate.get("weights")
    if (
        candidate.get("shipping_eligible") is not True
        or candidate.get("ensemble") != DP.FULL.ensemble
        or type(actor_source) is not dict
        or actor_source.get("kind") != "checkpoint_verified"
        or actor_source.get("trained_eligible") is not True
        or type(actor_source.get("update_step")) is not int
        or actor_source["update_step"] <= 0
        or type(actor_source.get("environment_steps")) is not int
        or actor_source["environment_steps"] <= 0
        or type(weights) is not dict
    ):
        raise ValueError("C++ envelope does not identify the shipping trained actor")
    actor_digest = policy_provenance.get("candidate_actor_export_sha256")
    checkpoint = policy_provenance.get("candidate_checkpoint")
    if type(checkpoint) is not dict:
        raise ValueError("JAX candidate checkpoint provenance is missing")
    if actor_source.get("actor_export_sha256") != actor_digest:
        raise ValueError("C++ and JAX candidate actor-export digests mismatch")
    if weights.get("actor_export_sha256") != actor_digest:
        raise ValueError("C++ weights actor-export digest mismatch")
    if actor_source.get("source_sha256") != checkpoint.get("sha256"):
        raise ValueError("C++ and JAX candidate checkpoint digests mismatch")
    submission = candidate.get("submission_content")
    execution = candidate.get("execution")
    if (
        type(submission) is not dict
        or type(submission.get("content_manifest_sha256")) is not str
        or type(execution) is not dict
        or execution.get("passed") is not True
        or execution.get("content_manifest_sha256")
        != submission.get("content_manifest_sha256")
    ):
        raise ValueError("C++ envelope candidate execution/content evidence is invalid")


def _validate_cpp_opponent_binding(
    cpp_envelope: Mapping[str, Any],
    policy_provenance: Mapping[str, Any],
    evaluation: Mapping[str, Any],
) -> None:
    """Bind every C++ parity opponent to its exact JAX actor and implementation."""

    coverage = cpp_envelope.get("coverage")
    if (
        type(coverage) is not dict
        or coverage.get("opponent_implementation_bound") is not True
        or coverage.get("arena_runtime_eligible") is not True
    ):
        raise ValueError("C++ opponent implementation/runtime evidence is ineligible")
    entries = policy_provenance.get("opponents")
    if type(entries) is not list:
        raise ValueError("JAX opponent policy provenance is missing")
    jax_by_id = {
        entry.get("opponent_id"): entry
        for entry in entries
        if type(entry) is dict
    }
    cpp_opponents = cpp_envelope["provenance"].get("opponents")
    if type(cpp_opponents) is not list:
        raise ValueError("C++ opponent provenance is missing")
    config = E.EvaluationConfig.from_dict(evaluation["config"])
    allowed_categories = {
        E.CATEGORY_LATEST,
        E.CATEGORY_PROTECTED,
        E.CATEGORY_EXPLOITER,
        E.CATEGORY_HARD,
    }
    for cpp_opponent in cpp_opponents:
        if type(cpp_opponent) is not dict:
            raise ValueError("C++ opponent provenance entry is invalid")
        opponent_id = cpp_opponent.get("agent_id")
        if (
            type(opponent_id) is not str
            or opponent_id not in config.opponent_map
            or config.opponent_map[opponent_id].category not in allowed_categories
        ):
            raise ValueError("C++ parity scope contains a non-checkpoint opponent")
        jax_opponent = jax_by_id.get(opponent_id)
        weights = cpp_opponent.get("weights")
        if (
            type(jax_opponent) is not dict
            or jax_opponent.get("kind") != "checkpoint"
            or type(weights) is not dict
            or cpp_opponent.get("ensemble") != DP.FULL.ensemble
            or weights.get("actor_export_sha256")
            != jax_opponent.get("actor_export_sha256")
        ):
            raise ValueError(
                f"C++ and JAX opponent actor identity mismatch for {opponent_id!r}"
            )


def _validate_cpp_reference(
    evaluation: Mapping[str, Any], provenance: Mapping[str, Any]
) -> None:
    if provenance.get("profile") != evaluation["profile"]:
        raise ValueError("evaluation and provenance profiles mismatch")
    policy_provenance = provenance.get("policy_inputs")
    if type(policy_provenance) is not dict:
        raise ValueError("outer provenance policy_inputs is missing")
    reference = provenance.get("cpp_evidence")
    cpp_rows = [
        row for row in evaluation["records"] if row["runner"] == E.RUNNER_CPP
    ]
    if reference is None:
        if cpp_rows:
            raise ValueError("C++ rows require an authenticated evidence reference")
        if evaluation["gates"]["passed"]:
            raise ValueError("a passing final report requires C++ envelope evidence")
        return
    if type(reference) is not dict:
        raise TypeError("cpp_evidence provenance must be an object or null")
    common = {
        "kind",
        "eligible",
        "path",
        "sha256",
        "record_count",
        "records_sha256",
    }
    if reference.get("record_count") != len(cpp_rows):
        raise ValueError("C++ evidence reference record_count mismatch")
    if reference.get("records_sha256") != E.canonical_sha256(cpp_rows):
        raise ValueError("C++ evidence reference records SHA-256 mismatch")
    if reference.get("kind") == "raw_quick_rows":
        if set(reference) != common or evaluation["profile"] != E.PROFILE_QUICK:
            raise ValueError("raw C++ rows are valid only for quick-profile evidence")
        if reference["sha256"] != reference["records_sha256"]:
            raise ValueError("raw C++ source SHA-256 mismatch")
        return
    envelope_fields = common | {
        "envelope",
        "envelope_sha256",
    }
    if evaluation["profile"] == E.PROFILE_FULL:
        envelope_fields |= {
            "candidate_actor_export_sha256",
            "candidate_checkpoint_sha256",
            "submission_content_manifest_sha256",
        }
    if reference.get("kind") != "envelope" or set(reference) != envelope_fields:
        raise ValueError("C++ evidence reference fields mismatch")
    cpp_envelope = _cpp_runner_module().validate_envelope(reference["envelope"])
    if reference["envelope_sha256"] != E.canonical_sha256(cpp_envelope):
        raise ValueError("embedded C++ envelope SHA-256 mismatch")
    if reference["eligible"] is not cpp_envelope["eligible"]:
        raise ValueError("C++ evidence eligibility reference mismatch")
    if reference["sha256"] != reference["envelope_sha256"]:
        raise ValueError("C++ envelope source SHA-256 mismatch")
    if cpp_envelope["records"] != cpp_rows:
        raise ValueError("embedded C++ records do not match final-evaluation rows")
    if cpp_envelope["manifest_sha256"] != evaluation["manifest_sha256"]:
        raise ValueError("embedded C++ manifest mismatch")
    if cpp_envelope["config"] != evaluation["config"]:
        raise ValueError("embedded C++ config mismatch")
    if cpp_envelope["profile"] != evaluation["profile"]:
        raise ValueError("embedded C++ profile mismatch")
    if cpp_envelope["provenance"]["runtime_config"]["turn_limit"] != E.TURN_LIMIT:
        raise ValueError("embedded C++ envelope turn limit mismatch")
    if evaluation["profile"] == E.PROFILE_FULL:
        candidate = cpp_envelope["provenance"]["candidate"]
        actor_source = candidate.get("actor_source") or {}
        submission = candidate.get("submission_content") or {}
        if reference["candidate_actor_export_sha256"] != actor_source.get("actor_export_sha256"):
            raise ValueError("C++ actor digest reference mismatch")
        if reference["candidate_checkpoint_sha256"] != actor_source.get("source_sha256"):
            raise ValueError("C++ checkpoint digest reference mismatch")
        if reference["submission_content_manifest_sha256"] != submission.get("content_manifest_sha256"):
            raise ValueError("C++ submission-content digest reference mismatch")
        if cpp_envelope["eligible"] is True:
            _validate_cpp_candidate_binding(
                cpp_envelope, policy_provenance, evaluation["candidate_id"]
            )
            _validate_cpp_opponent_binding(
                cpp_envelope, policy_provenance, evaluation
            )
        elif evaluation["gates"]["passed"]:
            raise ValueError("passing final report conflicts with ineligible C++ evidence")


def build_provenance(
    evaluation: Mapping[str, Any],
    *,
    inputs: dict[str, Any],
    policy_inputs: dict[str, Any],
    cpp_evidence: dict[str, Any] | None,
    action_trace_sidecar: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Reconstruct and validate every outer execution-provenance field."""

    E.validate_evaluation_document(evaluation)  # type: ignore[arg-type]
    provenance = {
        "action_trace_sidecar": (
            None
            if action_trace_sidecar is None
            else AT.validate_action_trace_sidecar_descriptor(action_trace_sidecar)
        ),
        "board_generation_contract": BOARD_GENERATION_CONTRACT,
        "cpp_evidence": cpp_evidence,
        "inputs": inputs,
        "jax_version": jax.__version__,
        "policy_inputs": policy_inputs,
        "profile": evaluation["profile"],
        "runner_version": RUNNER_VERSION,
        "shipping_variant": {
            "name": DP.FULL.name,
            "ensemble": DP.FULL.ensemble,
            "build_enabled": DP.FULL.build_enabled,
            "tactical_enabled": DP.FULL.tactical_enabled,
        },
        "turn_limit": E.TURN_LIMIT,
        "versions": _version_provenance(),
    }
    return _validate_outer_provenance(evaluation, provenance)


def build_envelope(
    evaluation: dict[str, Any], provenance: dict[str, Any]
) -> dict[str, Any]:
    E.validate_evaluation_document(evaluation)
    _validate_outer_provenance(evaluation, provenance)
    envelope = {
        "format": ENVELOPE_FORMAT,
        "version": ENVELOPE_VERSION,
        "evaluation": evaluation,
        "evaluation_sha256": E.evaluation_document_sha256(evaluation),
        "provenance": provenance,
        "provenance_sha256": E.canonical_sha256(provenance),
    }
    return envelope


def validate_envelope(value: dict[str, Any]) -> None:
    if type(value) is not dict or set(value) != {
        "format", "version", "evaluation", "evaluation_sha256", "provenance", "provenance_sha256"
    }:
        raise ValueError("Stage 12 evaluation envelope fields mismatch")
    if value["format"] != ENVELOPE_FORMAT or value["version"] != ENVELOPE_VERSION:
        raise ValueError("Stage 12 evaluation envelope format/version mismatch")
    E.validate_evaluation_document(value["evaluation"])
    _validate_outer_provenance(value["evaluation"], value["provenance"])
    if value["evaluation_sha256"] != E.evaluation_document_sha256(value["evaluation"]):
        raise ValueError("evaluation SHA-256 mismatch")
    if value["provenance_sha256"] != E.canonical_sha256(value["provenance"]):
        raise ValueError("provenance SHA-256 mismatch")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-checkpoint", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--seed-evidence", required=True, type=Path)
    parser.add_argument("--opponent-catalog", required=True, type=Path)
    parser.add_argument(
        "--cpp-records",
        type=Path,
        help="canonical C++ row array or strict stage12_cpp_evaluate envelope",
    )
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--action-traces-output",
        type=Path,
        help="streaming JSONL trace sidecar (defaults beside --output)",
    )
    parser.add_argument("--quick", action="store_true")
    parser.add_argument(
        "--require-jax-gate",
        action="store_true",
        help="fail unless the full-profile seed/coverage/minimum-baseline JAX gates pass",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    trace_output = (
        args.action_traces_output
        if args.action_traces_output is not None
        else Path(f"{args.output}.action-traces.jsonl")
    )
    manifest = E.HeldOutManifest.from_dict(load_json(args.manifest, "manifest"))
    config = E.EvaluationConfig.from_dict(load_json(args.config, "config"))
    evidence = E.SeedEvidence.from_dict(load_json(args.seed_evidence, "seed evidence"))
    catalog, checkpoint_paths = load_catalog(args.opponent_catalog, config)
    protected = [
        ("candidate checkpoint", args.candidate_checkpoint),
        ("manifest", args.manifest),
        ("config", args.config),
        ("seed evidence", args.seed_evidence),
        ("opponent catalog", args.opponent_catalog),
        *([] if args.cpp_records is None else [("C++ records", args.cpp_records)]),
        *[("opponent checkpoint", path) for path in checkpoint_paths],
    ]
    validate_output_path(
        args.output, (*protected, ("action-trace output", trace_output))
    )
    validate_output_path(
        trace_output, (*protected, ("evaluation output", args.output))
    )
    profile = E.PROFILE_QUICK if args.quick else E.PROFILE_FULL
    cpp_evidence = None
    cpp_records = ()
    output_protected = list(protected)
    if args.cpp_records is not None:
        cpp_evidence = load_cpp_evidence(
            args.cpp_records, manifest, config, profile
        )
        cpp_records = cpp_evidence.records
        if cpp_evidence.envelope is not None:
            output_protected.append(
                (
                    "C++ action-trace sidecar",
                    cpp_evidence.envelope["action_trace_sidecar"]["path"],
                )
            )
        validate_output_path(
            args.output,
            (*output_protected, ("action-trace output", trace_output)),
        )
        validate_output_path(
            trace_output,
            (*output_protected, ("evaluation output", args.output)),
        )
    input_hashes = {
        role: {"path": os.fspath(Path(path).resolve()), "sha256": file_sha256(path)}
        for role, path in protected
        if role != "candidate checkpoint" and role != "opponent checkpoint"
    }
    candidate, policies, policy_provenance = load_policies(
        args.candidate_checkpoint, config, catalog
    )
    policy_provenance = {
        **policy_provenance,
        "seed_evidence": evidence.to_dict(),
    }
    if cpp_evidence is not None:
        if profile == E.PROFILE_FULL and cpp_evidence.envelope["eligible"] is True:
            assert cpp_evidence.envelope is not None
            _validate_cpp_candidate_binding(
                cpp_evidence.envelope, policy_provenance, config.candidate_id
            )
    with AT.ActionTraceSidecarWriter(trace_output) as trace_writer:
        evaluation = run_evaluation(
            manifest,
            config,
            evidence,
            candidate,
            policies,
            profile=profile,
            cpp_records=cpp_records,
            trace_sink=trace_writer.write_record,
        )
    trace_descriptor = trace_writer.descriptor
    if cpp_evidence is not None and cpp_evidence.envelope is not None:
        diagnostics = localize_action_trace_mismatches(
            evaluation,
            lambda keys, sink: AT.scan_action_trace_sidecar(
                trace_descriptor,
                sink,
                case_keys=keys,
                runner=E.RUNNER_JAX,
                candidate_id=config.candidate_id,
            ),
            cpp_evidence.scan_action_traces,
        )
        for diagnostic in diagnostics:
            print(
                f"stage12_evaluate: action trace divergence "
                f"{E.canonical_json(diagnostic)}",
                file=sys.stderr,
            )
    _assert_policy_hashes_unchanged(policy_provenance)
    for role, path in protected:
        if role not in {"candidate checkpoint", "opponent checkpoint"}:
            if file_sha256(path) != input_hashes[role]["sha256"]:
                raise RuntimeError(f"{role} changed during evaluation")
    provenance = build_provenance(
        evaluation,
        inputs=input_hashes,
        policy_inputs=policy_provenance,
        cpp_evidence=(
            None
            if cpp_evidence is None
            else cpp_evidence.provenance_reference()
        ),
        action_trace_sidecar=trace_descriptor,
    )
    envelope = build_envelope(evaluation, provenance)
    validate_envelope(envelope)
    validate_output_path(
        args.output,
        (*output_protected, ("action-trace output", trace_output)),
    )
    digest = atomic_write_json(args.output, envelope)
    jax_gate = bool(
        profile == E.PROFILE_FULL
        and evaluation["gates"]["seed_disjointness"]
        and evaluation["gates"]["seed_domains_nonempty"]
        and evaluation["gates"]["final_policy_lock"]
        and evaluation["gates"]["exact_jax_coverage"]
        and evaluation["gates"]["jax_action_traces_complete"]
        and evaluation["gates"]["minimum_baselines"]
    )
    print(
        E.canonical_json(
            {
                "evaluation_sha256": envelope["evaluation_sha256"],
                "jax_gate_passed": jax_gate,
                "output": os.fspath(args.output),
                "profile": profile,
                "record_count": evaluation["record_count"],
                "sha256": digest,
                "action_trace_sidecar": trace_descriptor,
            }
        )
    )
    return int(args.require_jax_gate and not jax_gate)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, RuntimeError, TypeError, ValueError) as error:
        print(f"stage12_evaluate: {error}", file=os.sys.stderr)
        raise SystemExit(2) from error
