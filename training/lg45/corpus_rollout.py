"""Batched exact-rule rollout producer for the LG-45 sequential corpus.

One compiled ``vmap``/``lax.scan`` keeps the competition state, two public
observations, actor memory, route assignment, RNG streams, board slot, and
episode chronology on the accelerator.  The scan records the pre-action
instant and the exact ``TimeStep.last_state`` successor, so auto-reset never
silently substitutes a new board for the terminal state.

The bundled scripts consume only public wire data, public actor memory, and
public actor legality masks.  Existing route IDs are append-only so persisted
corpora retain their meaning.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp
import jax.random as jrandom
import numpy as np

from generals.core import game
from generals.core.env import GeneralsEnv
from generals.core.game import GameState
from training import features as F
from training import memory as M
from training import policy as P
from training import wire as W


ROLLOUT_FORMAT = "lg45-raw-rollout"
ROLLOUT_VERSION = 2
NUM_PLAYERS = 2
SCRIPT_NAMES = (
    "expander",
    "random",
    "pass",
    "hunter",
    "harvester",
    "build_economy",
    "security",
    "collector",
    "builder_seed",
    "builder_chain",
    "frontier_sweep",
    "touch_finisher",
    "banker",
    "committed_rush",
    "feint_rush",
    "aborted_rush",
    "interceptor",
    "late_reserve",
    "castle_raider",
    "castle_hub_defender",
    "castle_hub_capture",
    "recontact_scout",
    "hard_draw_staller",
    "collector_attack",
    "collector_defense",
    "collector_reroute",
    "collector_recall",
)
SCRIPT_ROUTES = {name: index + 1 for index, name in enumerate(SCRIPT_NAMES)}


class ScriptInputs(NamedTuple):
    memory: M.MemoryState
    frame: W.WireFrame
    move_mask8: jnp.ndarray
    build_mask: jnp.ndarray

    build_cost: jnp.ndarray
    active: jnp.ndarray

class ScriptState(NamedTuple):
    """Public-only persistent state for deterministic scripted curricula."""

    baton_row: jnp.ndarray
    baton_col: jnp.ndarray
    baton_direction: jnp.ndarray
    build_count: jnp.ndarray
    next_build_turn: jnp.ndarray
    target_row: jnp.ndarray
    target_col: jnp.ndarray




class ProducerCarry(NamedTuple):
    """Exactly resumable accelerator state at a pre-action instant."""

    game_state: GameState
    observations: W.WireFrame
    memories: M.MemoryState
    rng_keys: jnp.ndarray
    script_states: ScriptState
    lane_ids: jnp.ndarray
    episode_sequences: jnp.ndarray
    episode_steps: jnp.ndarray
    pool_slots: jnp.ndarray


class DynamicState(NamedTuple):
    armies: jnp.ndarray
    ownership: jnp.ndarray
    castles: jnp.ndarray
    general_positions: jnp.ndarray
    grid_dims: jnp.ndarray
    time: jnp.ndarray
    winner: jnp.ndarray


class RawStep(NamedTuple):
    state: DynamicState
    successor: DynamicState
    observations: W.WireFrame
    actions: jnp.ndarray
    behavior_policy_id: jnp.ndarray
    behavior_log_probability: jnp.ndarray
    behavior_value: jnp.ndarray
    behavior_value_valid: jnp.ndarray
    lane_ids: jnp.ndarray
    episode_sequences: jnp.ndarray
    episode_steps: jnp.ndarray
    pool_slots: jnp.ndarray
    build_eligible: jnp.ndarray
    legal_build_count: jnp.ndarray
    terminated: jnp.ndarray
    truncated: jnp.ndarray
    winner: jnp.ndarray


class RawRolloutChunk(NamedTuple):
    final_carry: ProducerCarry
    steps: RawStep


@dataclass(frozen=True)
class ProducerSpec:
    num_envs: int = 128
    rollout_length: int = 32
    episode_horizon: int = 1200

    def __post_init__(self) -> None:
        if type(self.num_envs) is not int or self.num_envs <= 0:
            raise ValueError("num_envs must be a positive integer")
        if type(self.rollout_length) is not int or self.rollout_length <= 0:
            raise ValueError("rollout_length must be a positive integer")
        if type(self.episode_horizon) is not int or not 1 <= self.episode_horizon <= 1200:
            raise ValueError("episode_horizon must be an integer in 1..1200")

    @property
    def actor_turns_per_chunk(self) -> int:
        return self.num_envs * self.rollout_length * NUM_PLAYERS


def _observe_both(states: GameState) -> W.WireFrame:
    def one(state: GameState):
        observations = (
            game.get_observation(state, 0),
            game.get_observation(state, 1),
        )
        stacked = jax.tree.map(lambda left, right: jnp.stack((left, right)), *observations)
        return W.encode_wire(stacked)

    return jax.vmap(one)(states)


def initial_script_state(shape: tuple[int, ...]) -> ScriptState:
    """Fresh public-only curriculum state; no simulator truth is retained."""

    size = int(np.prod(shape, dtype=np.int64))
    indices = jnp.arange(size, dtype=jnp.int32).reshape(shape)
    missing = jnp.full(shape, -1, dtype=jnp.int32)
    return ScriptState(
        baton_row=missing,
        baton_col=missing,
        baton_direction=missing,
        build_count=jnp.zeros(shape, dtype=jnp.int32),
        next_build_turn=jnp.int32(110) + (indices * jnp.int32(37)) % jnp.int32(71),
        target_row=missing,
        target_col=missing,
    )




def initialize_from_pool(
    pool: GameState,
    key,
    *,
    num_envs: int,
    initial_pool_slots: jnp.ndarray | None = None,
) -> ProducerCarry:
    """Initialize lanes from a pre-generated competition board pool.

    The default remains one distinct board per lane.  Production strata pass
    adjacent duplicate slots so each focal policy also runs in the opposite
    seat on the exact same board; identical ``pool_idx`` values preserve that
    pairing across later asynchronous episode resets.
    """

    if not isinstance(pool, GameState) or pool.armies.ndim != 3:
        raise TypeError("pool must be a batched GameState")
    pool_size = int(pool.armies.shape[0])
    if type(num_envs) is not int or not 0 < num_envs <= pool_size:
        raise ValueError(f"num_envs must lie in 1..{pool_size}")
    if initial_pool_slots is None:
        slots = jnp.arange(num_envs, dtype=jnp.int32)
    else:
        raw_slots = np.asarray(initial_pool_slots)
        if (
            raw_slots.shape != (num_envs,)
            or raw_slots.dtype.kind not in "iu"
            or np.any((raw_slots < 0) | (raw_slots >= pool_size))
        ):
            raise ValueError("initial_pool_slots must be integer (num_envs,) pool IDs")
        slots = jnp.asarray(raw_slots, dtype=jnp.int32)
    states = jax.tree.map(lambda value: value[slots], pool)
    next_indices = (slots + 1) % pool_size
    states = states._replace(pool_idx=next_indices)
    observations = _observe_both(states)
    memories = M.init_from_frame(observations)
    return ProducerCarry(
        game_state=states,
        observations=observations,
        memories=memories,
        rng_keys=jrandom.split(key, num_envs * NUM_PLAYERS).reshape(
            num_envs, NUM_PLAYERS, -1
        ),
        lane_ids=jnp.arange(num_envs, dtype=jnp.int32),
        script_states=initial_script_state((num_envs, NUM_PLAYERS)),
        episode_sequences=jnp.zeros((num_envs,), dtype=jnp.int32),
        episode_steps=jnp.zeros((num_envs,), dtype=jnp.int32),
        pool_slots=slots,
    )


def _script_inputs_one(frame: W.WireFrame, memory: M.MemoryState, grid_dims) -> ScriptInputs:
    active = F.active_mask_from_dims(grid_dims)
    cost = F.build_cost_grid(frame, active)
    build = F.legal_build_mask(frame, active, cost)
    move4 = F.legal_move_mask(frame, memory, active)
    return ScriptInputs(
        frame=frame,
        move_mask8=P.move_mask_to_channels(move4, frame.army_grid),
        build_mask=build,
        memory=memory,
        build_cost=cost,
        active=active,
    )


def _destination(value, direction: int, fill):
    offsets = ((-1, 0), (1, 0), (0, -1), (0, 1))
    row, column = offsets[direction]
    return F._shift(value, -row, -column, fill)


def _pass(inputs: ScriptInputs) -> jnp.ndarray:
    height, width = inputs.build_mask.shape
    return P.encode_action(P.TYPE_PASS, 0, height, width)


def _encode_best_move(scores: jnp.ndarray, legal: jnp.ndarray, inputs: ScriptInputs) -> jnp.ndarray:
    """Choose a row/column/direction-scored move with deterministic ties."""

    height, width = inputs.build_mask.shape
    scored = jnp.where(legal, scores, -jnp.inf).reshape(-1)
    any_legal = jnp.any(legal)
    selected_row_major = jnp.argmax(scored)
    direction = selected_row_major % P.NUM_DIRECTIONS
    site = selected_row_major // P.NUM_DIRECTIONS
    conditional = direction * (height * width) + site
    move = P.encode_action(P.TYPE_MOVE, conditional, height, width)
    return jnp.where(any_legal, move, _pass(inputs))


def _expander_action(inputs: ScriptInputs) -> jnp.ndarray:
    frame = inputs.frame
    move = inputs.move_mask8[: P.NUM_DIRECTIONS]
    owner_me = frame.owner_grid == W.OWNER_ME
    owner_opp = frame.owner_grid == W.OWNER_OPP
    neutral = frame.owner_grid == W.OWNER_NEUTRAL
    hidden_structure = frame.type_grid == W.TYPE_STRUCTURE_IN_FOG
    scores = []
    legal = []
    for direction in range(P.NUM_DIRECTIONS):
        destination_me = _destination(owner_me, direction, False)
        destination_opp = _destination(owner_opp, direction, False)
        destination_neutral = _destination(neutral, direction, False)
        destination_army = _destination(frame.army_grid, direction, jnp.int32(0))
        destination_hidden = _destination(hidden_structure, direction, False)
        direction_legal = move[direction] & ~destination_hidden
        captures = frame.army_grid > destination_army + 1
        expansion = ~destination_me & (destination_opp | destination_neutral)
        score = frame.army_grid.astype(jnp.float32)
        score = jnp.where(expansion, score * 10.0, score)
        score = jnp.where(destination_opp, score * 2.0, score)
        legal.append(direction_legal)
        scores.append(jnp.where(captures, score, -1.0))
    return _encode_best_move(
        jnp.stack(scores, axis=-1), jnp.stack(legal, axis=-1), inputs
    )


def _random_action(inputs: ScriptInputs, key) -> jnp.ndarray:
    legal = inputs.move_mask8.reshape(-1)
    count = jnp.sum(legal, dtype=jnp.int32)
    safe = legal | ((count == 0) & (jnp.arange(legal.size) == 0))
    selected = jrandom.categorical(key, jnp.where(safe, 0.0, -jnp.inf)).astype(jnp.int32)
    move = P.encode_action(
        P.TYPE_MOVE, selected, inputs.build_mask.shape[0], inputs.build_mask.shape[1]
    )
    return jnp.where(count > 0, move, _pass(inputs))


def _hunter_action(inputs: ScriptInputs) -> jnp.ndarray:
    frame = inputs.frame
    move = inputs.move_mask8[: P.NUM_DIRECTIONS]
    scores = []
    for direction in range(P.NUM_DIRECTIONS):
        opponent = _destination(frame.owner_grid == W.OWNER_OPP, direction, False)
        army = _destination(frame.army_grid, direction, jnp.int32(0))
        captures = frame.army_grid > army + 1
        score = frame.army_grid.astype(jnp.float32) + opponent.astype(jnp.float32) * 10_000.0
        scores.append(jnp.where(captures, score, -1.0))
    return _encode_best_move(jnp.stack(scores, -1), jnp.moveaxis(move, 0, -1), inputs)


def _harvester_action(inputs: ScriptInputs) -> jnp.ndarray:
    frame = inputs.frame
    move = inputs.move_mask8[: P.NUM_DIRECTIONS]
    scores = []
    for direction in range(P.NUM_DIRECTIONS):
        neutral = _destination(frame.owner_grid == W.OWNER_NEUTRAL, direction, False)
        opponent = _destination(frame.owner_grid == W.OWNER_OPP, direction, False)
        army = _destination(frame.army_grid, direction, jnp.int32(0))
        captures = frame.army_grid > army + 1
        score = frame.army_grid.astype(jnp.float32)
        score += neutral.astype(jnp.float32) * 1_000.0
        score += opponent.astype(jnp.float32) * 2_000.0
        scores.append(jnp.where(captures, score, -1.0))
    return _encode_best_move(jnp.stack(scores, -1), jnp.moveaxis(move, 0, -1), inputs)


def _collector_move(inputs: ScriptInputs, source_mask: jnp.ndarray | None = None) -> jnp.ndarray:
    frame = inputs.frame
    move = inputs.move_mask8[: P.NUM_DIRECTIONS]
    if source_mask is None:
        source_mask = frame.owner_grid == W.OWNER_ME
    scores = []
    legal = []
    for direction in range(P.NUM_DIRECTIONS):
        destination_me = _destination(frame.owner_grid == W.OWNER_ME, direction, False)
        direction_legal = move[direction] & destination_me & source_mask
        scores.append(frame.army_grid.astype(jnp.float32))
        legal.append(direction_legal)
    return _encode_best_move(jnp.stack(scores, -1), jnp.stack(legal, -1), inputs)



def _one_hot_cell(row, col, shape: tuple[int, int]) -> jnp.ndarray:
    rows = jnp.arange(shape[0], dtype=jnp.int32)[:, None]
    cols = jnp.arange(shape[1], dtype=jnp.int32)[None, :]
    valid = (row >= 0) & (row < shape[0]) & (col >= 0) & (col < shape[1])
    return valid & (rows == row) & (cols == col)


def _visible_enemy_near(inputs: ScriptInputs, radius: int) -> jnp.ndarray:
    reached = (inputs.frame.owner_grid == W.OWNER_OPP) & inputs.active
    for _ in range(radius):
        expanded = reached
        for direction in range(P.NUM_DIRECTIONS):
            expanded |= _destination(reached, direction, False)
        reached = expanded & inputs.active
    return reached


def _own_general_distance(inputs: ScriptInputs) -> jnp.ndarray:
    own_general = (
        (inputs.frame.type_grid == W.TYPE_GENERAL)
        & (inputs.frame.owner_grid == W.OWNER_ME)
    )
    passable = inputs.active & ~inputs.memory.initial_mountains
    normalized = F.geodesic_distance(own_general, passable)
    return jnp.rint(normalized * jnp.float32(F.DISTANCE_HORIZON)).astype(jnp.int32)


def _builder_target(inputs: ScriptInputs, state: ScriptState) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    owner_me = inputs.frame.owner_grid == W.OWNER_ME
    plain = inputs.frame.type_grid == W.TYPE_PLAIN
    distance = _own_general_distance(inputs)
    friendly_degree = jnp.zeros_like(inputs.frame.army_grid)
    for direction in range(P.NUM_DIRECTIONS):
        friendly_degree += _destination(owner_me, direction, False).astype(jnp.int32)
    safe = (
        inputs.active
        & owner_me
        & plain
        & (friendly_degree >= 2)
        & ~_visible_enemy_near(inputs, 3)
    )
    first_build = state.build_count == 0
    desired = safe & jnp.where(first_build, (distance >= 6) & (distance <= 9), distance >= 6)
    remembered = _one_hot_cell(state.target_row, state.target_col, inputs.build_mask.shape)
    keep = jnp.any(remembered & desired)
    score = (
        inputs.frame.army_grid.astype(jnp.float32) * 4.0
        + friendly_degree.astype(jnp.float32) * 8.0
        - jnp.abs(distance.astype(jnp.float32) - 7.0) * 3.0
        - inputs.build_cost.astype(jnp.float32) * 0.1
    )
    selected = jnp.argmax(jnp.where(desired, score, -jnp.inf).reshape(-1))
    selected_mask = (jnp.arange(desired.size).reshape(desired.shape) == selected) & jnp.any(desired)
    target = jnp.where(keep, remembered, selected_mask)
    rows = jnp.arange(target.shape[0], dtype=jnp.int32)[:, None]
    cols = jnp.arange(target.shape[1], dtype=jnp.int32)[None, :]
    target_row = jnp.where(jnp.any(target), jnp.sum(rows * target, dtype=jnp.int32), -1)
    target_col = jnp.where(jnp.any(target), jnp.sum(cols * target, dtype=jnp.int32), -1)
    return target, target_row, target_col


def _frontier_sweep_action(
    inputs: ScriptInputs,
    state: ScriptState,
    blocked_sources: jnp.ndarray | None = None,
    blocked_destinations: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """Persistent full-stack frontier motion from public wire/memory only."""

    frame = inputs.frame
    move = inputs.move_mask8[: P.NUM_DIRECTIONS]
    owner_me = frame.owner_grid == W.OWNER_ME
    owner_opp = frame.owner_grid == W.OWNER_OPP
    visible_general = (frame.type_grid == W.TYPE_GENERAL) & owner_opp
    baton_source = _one_hot_cell(state.baton_row, state.baton_col, inputs.build_mask.shape)
    blocked = jnp.zeros_like(owner_me) if blocked_sources is None else blocked_sources
    destination_blocked = (
        jnp.zeros_like(owner_me)
        if blocked_destinations is None
        else blocked_destinations
    )
    reverse = (1, 0, 3, 2)
    scores = []
    legal = []
    for direction in range(P.NUM_DIRECTIONS):
        destination_me = _destination(owner_me, direction, False)
        destination_opp = _destination(owner_opp, direction, False)
        destination_general = _destination(visible_general, direction, False)
        destination_army = _destination(frame.army_grid, direction, jnp.int32(0))
        destination_unseen = _destination(~inputs.memory.ever_seen, direction, False)
        destination_age = _destination(inputs.memory.turns_since_seen, direction, jnp.int32(0))
        captures = frame.army_grid > destination_army + 1
        touch = destination_general & (frame.turn >= 800)
        profitable = ~destination_opp | captures | touch
        direction_legal = (
            move[direction]
            & ~blocked
            & ~_destination(destination_blocked, direction, False)
            & profitable
        )
        persistent = baton_source.astype(jnp.float32) * 5_000.0
        persistent += jnp.where(state.baton_direction == direction, 1_000.0, 0.0)
        persistent -= jnp.where(state.baton_direction == reverse[direction], 2_000.0, 0.0)
        score = frame.army_grid.astype(jnp.float32) * 4.0
        score += _destination(frame.army_grid, direction, jnp.int32(0)).astype(jnp.float32)
        score += (~destination_me).astype(jnp.float32) * 500.0
        score += destination_opp.astype(jnp.float32) * 1_000.0
        score += destination_unseen.astype(jnp.float32) * 750.0
        score += jnp.minimum(destination_age, 1200).astype(jnp.float32) * 0.25
        score += destination_general.astype(jnp.float32) * jnp.where(frame.turn >= 800, 1_000_000.0, 5_000.0)
        scores.append(score + persistent)
        legal.append(direction_legal)
    return _encode_best_move(jnp.stack(scores, -1), jnp.stack(legal, -1), inputs)


def _collector_action(inputs: ScriptInputs, state: ScriptState) -> jnp.ndarray:
    """Consolidate, but keep an established public-state frontier baton moving."""

    baton_source = _one_hot_cell(
        state.baton_row, state.baton_col, inputs.build_mask.shape
    )
    persistent = _frontier_sweep_action(
        inputs, state, blocked_sources=~baton_source
    )
    collect = _collector_move(inputs)
    fallback = _frontier_sweep_action(inputs, state)
    return jnp.where(
        persistent[0] == P.ENGINE_KIND_MOVE,
        persistent,
        jnp.where(collect[0] == P.ENGINE_KIND_MOVE, collect, fallback),
    )


def _consolidate_to_target(inputs: ScriptInputs, target: jnp.ndarray) -> jnp.ndarray:
    move = inputs.move_mask8[: P.NUM_DIRECTIONS]
    scores = []
    legal = []
    for direction in range(P.NUM_DIRECTIONS):
        destination_target = _destination(target, direction, False)
        legal.append(move[direction] & destination_target)
        scores.append(inputs.frame.army_grid.astype(jnp.float32))
    return _encode_best_move(jnp.stack(scores, -1), jnp.stack(legal, -1), inputs)


def _builder_action(inputs: ScriptInputs, state: ScriptState, *, chain: bool) -> jnp.ndarray:
    height, width = inputs.build_mask.shape
    target, _, _ = _builder_target(inputs, state)
    first_build = state.build_count == 0
    build_window = (inputs.frame.turn >= state.next_build_turn) & (
        ~first_build | (inputs.frame.turn <= 180)
    )
    may_build = build_window & (first_build | chain)
    legal_build = inputs.build_mask & target
    build_index = jnp.argmax(
        jnp.where(
            legal_build,
            (inputs.frame.army_grid - inputs.build_cost).astype(jnp.float32),
            -jnp.inf,
        ).reshape(-1)
    )
    build = P.encode_action(P.TYPE_BUILD, build_index, height, width)
    consolidate = _consolidate_to_target(inputs, target)
    sweep = _frontier_sweep_action(inputs, state, blocked_sources=target)
    preparing = first_build & (inputs.frame.turn >= 70)
    chain_due = (~first_build) & chain & (inputs.frame.turn >= state.next_build_turn)
    consolidation_is_move = consolidate[0] == 0
    motion = jnp.where((preparing | chain_due) & consolidation_is_move, consolidate, sweep)
    return jnp.where(may_build & jnp.any(legal_build), build, motion)


def _build_economy_action(inputs: ScriptInputs, state: ScriptState) -> jnp.ndarray:
    return _builder_action(inputs, state, chain=True)


def _touch_finisher_action(inputs: ScriptInputs, state: ScriptState) -> jnp.ndarray:
    """Touch a visible enemy general after turn 800; require capture before it."""

    frame = inputs.frame
    move = inputs.move_mask8[: P.NUM_DIRECTIONS]
    visible_general = (
        (frame.type_grid == W.TYPE_GENERAL) & (frame.owner_grid == W.OWNER_OPP)
    )
    scores = []
    legal = []
    for direction in range(P.NUM_DIRECTIONS):
        destination_general = _destination(visible_general, direction, False)
        destination_army = _destination(frame.army_grid, direction, jnp.int32(0))
        capture_margin = frame.army_grid > destination_army + 1
        allowed = (frame.turn >= 800) | capture_margin
        scores.append(
            frame.army_grid.astype(jnp.float32)
            + destination_general.astype(jnp.float32) * 1_000_000.0
        )
        legal.append(move[direction] & destination_general & allowed)
    finish = _encode_best_move(
        jnp.stack(scores, -1), jnp.stack(legal, -1), inputs
    )
    sweep = _frontier_sweep_action(inputs, state)
    return jnp.where(finish[0] == P.ENGINE_KIND_MOVE, finish, sweep)


def _security_action(inputs: ScriptInputs) -> jnp.ndarray:
    frame = inputs.frame
    own_general = (
        (frame.type_grid == W.TYPE_GENERAL) & (frame.owner_grid == W.OWNER_ME)
    )
    danger = jnp.zeros_like(own_general)
    enemy = (frame.owner_grid == W.OWNER_OPP) & (frame.army_grid >= 2)
    for direction in range(P.NUM_DIRECTIONS):
        danger |= own_general & _destination(enemy, direction, False)
    reinforce = _collector_move(inputs)
    return jnp.where(jnp.any(danger), reinforce, _hunter_action(inputs))


def _toward_target_action(
    inputs: ScriptInputs,
    target: jnp.ndarray,
    *,
    source_mask: jnp.ndarray | None = None,
    avoid_enemy: bool = False,
    blocked_destinations: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """Move a public stack down a public-topology geodesic gradient."""

    frame = inputs.frame
    move = inputs.move_mask8[: P.NUM_DIRECTIONS]
    passable = inputs.active & ~inputs.memory.initial_mountains
    distance = F.geodesic_distance(target & passable, passable)
    sources = (
        (frame.owner_grid == W.OWNER_ME)
        if source_mask is None
        else source_mask
    )
    blocked = (
        jnp.zeros_like(sources)
        if blocked_destinations is None
        else blocked_destinations
    )
    scores = []
    legal = []
    for direction in range(P.NUM_DIRECTIONS):
        destination_distance = _destination(
            distance, direction, jnp.float32(1.0)
        )
        destination_enemy = _destination(
            frame.owner_grid == W.OWNER_OPP, direction, False
        )
        destination_army = _destination(
            frame.army_grid, direction, jnp.int32(0)
        )
        capture = frame.army_grid > destination_army + 1
        allowed = (~destination_enemy | capture) & ~_destination(
            blocked, direction, False
        )
        if avoid_enemy:
            allowed &= ~destination_enemy
        progress = destination_distance < distance
        legal.append(
            move[direction] & sources & allowed & progress & jnp.any(target)
        )
        score = frame.army_grid.astype(jnp.float32) * 4.0
        score -= destination_distance.astype(jnp.float32) * 20_000.0
        score += destination_enemy.astype(jnp.float32) * 2_000.0
        scores.append(score)
    return _encode_best_move(jnp.stack(scores, -1), jnp.stack(legal, -1), inputs)


def _home_target(inputs: ScriptInputs) -> jnp.ndarray:
    return (
        (inputs.frame.type_grid == W.TYPE_GENERAL)
        & (inputs.frame.owner_grid == W.OWNER_ME)
    )


def _public_center_target(inputs: ScriptInputs) -> jnp.ndarray:
    """Choose the passable public-topology cell nearest the active-board center."""

    passable = inputs.active & ~inputs.memory.initial_mountains
    rows = jnp.arange(passable.shape[0], dtype=jnp.int32)[:, None]
    cols = jnp.arange(passable.shape[1], dtype=jnp.int32)[None, :]
    height = jnp.sum(jnp.any(inputs.active, axis=1), dtype=jnp.int32)
    width = jnp.sum(jnp.any(inputs.active, axis=0), dtype=jnp.int32)
    center_distance = jnp.abs(2 * rows - (height - 1)) + jnp.abs(
        2 * cols - (width - 1)
    )
    selected = jnp.argmin(
        jnp.where(passable, center_distance, jnp.iinfo(jnp.int32).max).reshape(-1)
    )
    return (
        jnp.arange(passable.size).reshape(passable.shape) == selected
    ) & jnp.any(passable)


def _own_hub_target(inputs: ScriptInputs) -> jnp.ndarray:
    own = inputs.frame.owner_grid == W.OWNER_ME
    structure = (inputs.frame.type_grid == W.TYPE_CASTLE) | (
        inputs.frame.type_grid == W.TYPE_GENERAL
    )
    return own & structure


def _enemy_hub_target(inputs: ScriptInputs) -> jnp.ndarray:
    opponent = inputs.frame.owner_grid == W.OWNER_OPP
    structure = (inputs.frame.type_grid == W.TYPE_CASTLE) | (
        inputs.frame.type_grid == W.TYPE_GENERAL
    )
    return opponent & structure


def _enemy_castle_target(inputs: ScriptInputs) -> jnp.ndarray:
    return (inputs.frame.owner_grid == W.OWNER_OPP) & (
        inputs.frame.type_grid == W.TYPE_CASTLE
    )


def _banker_action(inputs: ScriptInputs, state: ScriptState) -> jnp.ndarray:
    """Create an explicit public banking motif before releasing a reserve."""

    homeward = _toward_target_action(inputs, _home_target(inputs), avoid_enemy=True)
    release = _frontier_sweep_action(inputs, state)
    bank = (inputs.frame.turn < 90) & ~jnp.any(
        (inputs.frame.owner_grid == W.OWNER_OPP) & inputs.active
    )
    return jnp.where(
        bank,
        jnp.where(homeward[0] == P.ENGINE_KIND_MOVE, homeward, _pass(inputs)),
        release,
    )


def _committed_rush_action(inputs: ScriptInputs, state: ScriptState) -> jnp.ndarray:
    visible = inputs.frame.owner_grid == W.OWNER_OPP
    attack = _toward_target_action(inputs, visible)
    center = _toward_target_action(inputs, _public_center_target(inputs))
    sweep = _frontier_sweep_action(inputs, state)
    return jnp.where(
        attack[0] == P.ENGINE_KIND_MOVE,
        attack,
        jnp.where(center[0] == P.ENGINE_KIND_MOVE, center, sweep),
    )


def _feint_rush_action(inputs: ScriptInputs, state: ScriptState) -> jnp.ndarray:
    outward = _committed_rush_action(inputs, state)
    recall = _toward_target_action(inputs, _home_target(inputs), avoid_enemy=True)
    retreat_window = (inputs.frame.turn % 180 >= 70) & (
        inputs.frame.turn % 180 < 125
    )
    return jnp.where(
        retreat_window & (recall[0] == P.ENGINE_KIND_MOVE), recall, outward
    )


def _aborted_rush_action(inputs: ScriptInputs, state: ScriptState) -> jnp.ndarray:
    opponent_visible = jnp.any(inputs.frame.owner_grid == W.OWNER_OPP)
    abort = opponent_visible | (inputs.frame.turn >= 120)
    recall = _toward_target_action(inputs, _home_target(inputs), avoid_enemy=True)
    rush = _committed_rush_action(inputs, state)
    return jnp.where(abort & (recall[0] == P.ENGINE_KIND_MOVE), recall, rush)


def _interceptor_action(inputs: ScriptInputs, state: ScriptState) -> jnp.ndarray:
    opponent = inputs.frame.owner_grid == W.OWNER_OPP
    intercept = _toward_target_action(inputs, opponent)
    fallback = _security_action(inputs)
    sweep = _frontier_sweep_action(inputs, state)
    return jnp.where(
        intercept[0] == P.ENGINE_KIND_MOVE,
        intercept,
        jnp.where(fallback[0] == P.ENGINE_KIND_MOVE, fallback, sweep),
    )


def _late_reserve_action(inputs: ScriptInputs, state: ScriptState) -> jnp.ndarray:
    reserve = _toward_target_action(inputs, _own_hub_target(inputs), avoid_enemy=True)
    visible_threat = (
        (inputs.frame.owner_grid == W.OWNER_OPP)
        & (inputs.frame.army_grid >= 2)
        & inputs.active
    )
    # Keep the reserve deployed until a genuinely movable public threat is
    # visible.  The former unconditional turn-650 recall put every stack home
    # before contact and therefore produced no evacuation examples at all.
    evacuate = (inputs.frame.turn >= 400) & jnp.any(visible_threat)
    center = _toward_target_action(inputs, _public_center_target(inputs))
    sweep = _frontier_sweep_action(inputs, state)
    quiet = jnp.where(center[0] == P.ENGINE_KIND_MOVE, center, sweep)
    return jnp.where(
        evacuate & (reserve[0] == P.ENGINE_KIND_MOVE), reserve, quiet
    )


def _castle_raider_action(inputs: ScriptInputs, state: ScriptState) -> jnp.ndarray:
    enemy_general = (
        (inputs.frame.owner_grid == W.OWNER_OPP)
        & (inputs.frame.type_grid == W.TYPE_GENERAL)
    )
    enemy_castle = _enemy_castle_target(inputs)
    raid = _toward_target_action(
        inputs,
        enemy_castle,
        blocked_destinations=enemy_general,
    )
    raid_window = inputs.frame.turn >= 180
    scout = _frontier_sweep_action(
        inputs,
        state,
        blocked_destinations=enemy_general | jnp.where(
            raid_window, jnp.zeros_like(enemy_castle), enemy_castle
        ),
    )
    return jnp.where(
        raid_window & (raid[0] == P.ENGINE_KIND_MOVE), raid, scout
    )


def _castle_hub_defender_action(
    inputs: ScriptInputs, state: ScriptState
) -> jnp.ndarray:
    # A defender must first create the production hub named by this route.
    # Reusing the public-only builder keeps the hub inside the audited first-
    # build window and terrain-distance band.  Once built, the route switches
    # permanently to reinforcement/security behavior through ``build_count``.
    seed_hub = _builder_action(inputs, state, chain=False)
    defend = _toward_target_action(inputs, _own_hub_target(inputs), avoid_enemy=True)
    security = _security_action(inputs)
    established = jnp.where(
        defend[0] == P.ENGINE_KIND_MOVE,
        defend,
        jnp.where(
            security[0] == P.ENGINE_KIND_MOVE,
            security,
            _frontier_sweep_action(inputs, state),
        ),
    )
    return jnp.where(state.build_count == 0, seed_hub, established)


def _recontact_scout_action(inputs: ScriptInputs, state: ScriptState) -> jnp.ndarray:
    stale = inputs.memory.ever_seen & (inputs.memory.turns_since_seen >= 8)
    scout = _toward_target_action(inputs, stale)
    sweep = _frontier_sweep_action(inputs, state)
    return jnp.where(scout[0] == P.ENGINE_KIND_MOVE, scout, sweep)


def _hard_draw_staller_action(inputs: ScriptInputs, state: ScriptState) -> jnp.ndarray:
    recall = _toward_target_action(inputs, _own_hub_target(inputs), avoid_enemy=True)
    should_stall = (inputs.frame.turn >= 700) | jnp.any(
        inputs.frame.owner_grid == W.OWNER_OPP
    )
    return jnp.where(
        should_stall & (recall[0] == P.ENGINE_KIND_MOVE),
        recall,
        jnp.where(should_stall, _pass(inputs), _collector_action(inputs, state)),
    )


def _collector_attack_action(inputs: ScriptInputs, state: ScriptState) -> jnp.ndarray:
    attack = _committed_rush_action(inputs, state)
    collect = _collector_action(inputs, state)
    return jnp.where(attack[0] == P.ENGINE_KIND_MOVE, attack, collect)


def _collector_defense_action(inputs: ScriptInputs, state: ScriptState) -> jnp.ndarray:
    danger = jnp.any(_visible_enemy_near(inputs, 5))
    recall = _toward_target_action(inputs, _home_target(inputs), avoid_enemy=True)
    collect = _collector_action(inputs, state)
    return jnp.where(danger & (recall[0] == P.ENGINE_KIND_MOVE), recall, collect)


def _collector_reroute_action(inputs: ScriptInputs, state: ScriptState) -> jnp.ndarray:
    danger = _visible_enemy_near(inputs, 2)
    reroute = _frontier_sweep_action(inputs, state, blocked_sources=danger)
    collect = _collector_move(inputs, source_mask=~danger)
    return jnp.where(
        reroute[0] == P.ENGINE_KIND_MOVE,
        reroute,
        jnp.where(collect[0] == P.ENGINE_KIND_MOVE, collect, _pass(inputs)),
    )


def _collector_recall_action(inputs: ScriptInputs, state: ScriptState) -> jnp.ndarray:
    recall = _toward_target_action(inputs, _home_target(inputs), avoid_enemy=True)
    collect = _collector_action(inputs, state)
    return jnp.where(recall[0] == P.ENGINE_KIND_MOVE, recall, collect)


def _checked(action: jnp.ndarray, inputs: ScriptInputs) -> jnp.ndarray:
    height, width = inputs.build_mask.shape
    decoded = P.decode_action(action, height, width)
    move = inputs.move_mask8.reshape(-1)
    build = inputs.build_mask.reshape(-1)
    legal = decoded.valid & jnp.where(
        decoded.action_type == P.TYPE_MOVE,
        move[decoded.conditional_index],
        jnp.where(
            decoded.action_type == P.TYPE_BUILD,
            build[decoded.conditional_index],
            decoded.action_type == P.TYPE_PASS,
        ),
    )
    canonical = jnp.where(decoded.action_type == P.TYPE_PASS, _pass(inputs), action)
    return jnp.where(legal, canonical, _pass(inputs))


def scripted_transition(
    route, inputs: ScriptInputs, state: ScriptState, key
) -> tuple[jnp.ndarray, ScriptState]:
    """Select one public-only action and advance its deterministic script state."""

    route = jnp.asarray(route, dtype=jnp.int32)
    valid = (route >= 1) & (route <= len(SCRIPT_NAMES))
    index = jnp.clip(route - 1, 0, len(SCRIPT_NAMES) - 1)
    action_key, state_key = jrandom.split(key)
    action = jax.lax.switch(
        index,
        (
            lambda operand: _expander_action(operand[0]),
            lambda operand: _random_action(operand[0], operand[2]),
            lambda operand: _pass(operand[0]),
            lambda operand: _hunter_action(operand[0]),
            lambda operand: _harvester_action(operand[0]),
            lambda operand: _build_economy_action(operand[0], operand[1]),
            lambda operand: _security_action(operand[0]),
            lambda operand: _collector_action(operand[0], operand[1]),
            lambda operand: _builder_action(operand[0], operand[1], chain=False),
            lambda operand: _builder_action(operand[0], operand[1], chain=True),
            lambda operand: _frontier_sweep_action(operand[0], operand[1]),
            lambda operand: _touch_finisher_action(operand[0], operand[1]),
            lambda operand: _banker_action(operand[0], operand[1]),
            lambda operand: _committed_rush_action(operand[0], operand[1]),
            lambda operand: _feint_rush_action(operand[0], operand[1]),
            lambda operand: _aborted_rush_action(operand[0], operand[1]),
            lambda operand: _interceptor_action(operand[0], operand[1]),
            lambda operand: _late_reserve_action(operand[0], operand[1]),
            lambda operand: _castle_raider_action(operand[0], operand[1]),
            lambda operand: _castle_hub_defender_action(operand[0], operand[1]),
            lambda operand: _castle_raider_action(operand[0], operand[1]),
            lambda operand: _recontact_scout_action(operand[0], operand[1]),
            lambda operand: _hard_draw_staller_action(operand[0], operand[1]),
            lambda operand: _collector_attack_action(operand[0], operand[1]),
            lambda operand: _collector_defense_action(operand[0], operand[1]),
            lambda operand: _collector_reroute_action(operand[0], operand[1]),
            lambda operand: _collector_recall_action(operand[0], operand[1]),
        ),
        (inputs, state, action_key),
    )
    checked = jnp.where(valid, _checked(action, inputs), _pass(inputs))

    is_move = checked[0] == P.ENGINE_KIND_MOVE
    safe_direction = jnp.clip(checked[3], 0, P.NUM_DIRECTIONS - 1)
    destination = (
        jnp.stack((checked[1], checked[2])) + game.DIRECTIONS[safe_direction]
    )
    next_state = state._replace(
        baton_row=jnp.where(is_move, destination[0], state.baton_row),
        baton_col=jnp.where(is_move, destination[1], state.baton_col),
        baton_direction=jnp.where(is_move, safe_direction, state.baton_direction),
    )

    is_builder = (
        (route == SCRIPT_ROUTES["build_economy"])
        | (route == SCRIPT_ROUTES["builder_seed"])
        | (route == SCRIPT_ROUTES["builder_chain"])
        | (route == SCRIPT_ROUTES["castle_hub_defender"])
    )
    _, target_row, target_col = _builder_target(inputs, state)
    next_state = next_state._replace(
        target_row=jnp.where(is_builder, target_row, next_state.target_row),
        target_col=jnp.where(is_builder, target_col, next_state.target_col),
    )
    is_build = is_builder & (checked[0] == P.ENGINE_KIND_BUILD)
    next_state = next_state._replace(
        build_count=jnp.where(is_build, state.build_count + 1, state.build_count),
        next_build_turn=jnp.where(
            is_build,
            inputs.frame.turn + jrandom.randint(state_key, (), 20, 61),
            state.next_build_turn,
        ),
        target_row=jnp.where(is_build, jnp.int32(-1), next_state.target_row),
        target_col=jnp.where(is_build, jnp.int32(-1), next_state.target_col),
    )
    return checked, next_state


def scripted_action(route, inputs: ScriptInputs, key) -> jnp.ndarray:
    """Stateless compatibility wrapper for callers that need only one action."""

    action, _ = scripted_transition(route, inputs, initial_script_state(()), key)
    return action


def _dynamic(state: GameState) -> DynamicState:
    return DynamicState(
        armies=state.armies,
        ownership=state.ownership,
        castles=state.castles,
        general_positions=state.general_positions,
        grid_dims=state.grid_dims,
        time=state.time,
        winner=state.winner,
    )


def make_rollout_producer(env: GeneralsEnv, spec: ProducerSpec):
    """Build one JIT-compiled exact competition rollout executable."""

    if not isinstance(env, GeneralsEnv) or env.mode != "competition":
        raise ValueError("LG-45 corpus rollout requires GeneralsEnv(mode='competition')")
    if not env.build_castles or env.deathtouch_turn != 800 or env.truncation != 1200:
        raise ValueError("competition build/deathtouch/truncation rules are not exact")

    def rollout(carry: ProducerCarry, pool: GameState, routes: jnp.ndarray):
        def scan_step(current: ProducerCarry, _):
            inputs = jax.vmap(
                lambda frames, memories, dims: jax.vmap(
                    lambda frame, memory: _script_inputs_one(frame, memory, dims)
                )(frames, memories)
            )(current.observations, current.memories, current.game_state.grid_dims)
            split_keys = jax.vmap(
                lambda pair: jax.vmap(lambda key: jrandom.split(key, 2))(pair)
            )(current.rng_keys)
            next_rng = split_keys[:, :, 0]
            action_keys = split_keys[:, :, 1]
            actions, next_script_states = jax.vmap(
                lambda game_routes, game_inputs, game_states, game_keys: jax.vmap(
                    scripted_transition
                )(game_routes, game_inputs, game_states, game_keys)
            )(routes, inputs, current.script_states, action_keys)
            legal_move_count = jnp.sum(
                inputs.move_mask8, axis=(-3, -2, -1), dtype=jnp.int32
            )
            behavior_log_probability = jnp.where(
                (routes == SCRIPT_ROUTES["random"]) & (legal_move_count > 0),
                -jnp.log(legal_move_count.astype(jnp.float32)),
                jnp.float32(0.0),
            )
            build_eligible = jnp.any(inputs.build_mask, axis=(-2, -1))
            legal_build_count = jnp.sum(inputs.build_mask, axis=(-2, -1), dtype=jnp.int16)
            next_slots = current.game_state.pool_idx % env.pool_size
            timestep, next_state = jax.vmap(
                lambda state, player_actions: env.step(
                    state,
                    player_actions,
                    pool,
                    truncation_override=spec.episode_horizon,
                )
            )(current.game_state, actions)
            reset = timestep.terminated | timestep.truncated
            next_observations = W.encode_wire(timestep.observation)
            reset_memories = M.init_from_frame(next_observations)
            seat_reset = jnp.broadcast_to(reset[:, None], (reset.shape[0], NUM_PLAYERS))
            next_memories = M.reset_or_update(
                reset_memories, current.memories, next_observations, seat_reset
            )
            fresh_script_states = initial_script_state((spec.num_envs, NUM_PLAYERS))
            next_script_states = jax.tree.map(
                lambda fresh, continued: jnp.where(seat_reset, fresh, continued),
                fresh_script_states,
                next_script_states,
            )
            output = RawStep(
                state=_dynamic(current.game_state),
                successor=_dynamic(timestep.last_state),
                observations=current.observations,
                actions=actions,
                behavior_policy_id=routes,
                behavior_log_probability=behavior_log_probability,
                behavior_value=jnp.zeros_like(behavior_log_probability),
                behavior_value_valid=jnp.zeros_like(routes, dtype=jnp.bool_),
                lane_ids=current.lane_ids,
                episode_sequences=current.episode_sequences,
                episode_steps=current.episode_steps,
                pool_slots=current.pool_slots,
                build_eligible=build_eligible,
                legal_build_count=legal_build_count,
                terminated=timestep.terminated,
                truncated=timestep.truncated,
                winner=timestep.info.winner,
            )
            following = ProducerCarry(
                game_state=next_state,
                observations=next_observations,
                memories=next_memories,
                rng_keys=next_rng,
                script_states=next_script_states,
                lane_ids=current.lane_ids,
                episode_sequences=current.episode_sequences + reset.astype(jnp.int32),
                episode_steps=jnp.where(reset, 0, current.episode_steps + 1),
                pool_slots=jnp.where(reset, next_slots, current.pool_slots),
            )
            return following, output

        final_carry, steps = jax.lax.scan(
            scan_step, carry, xs=None, length=spec.rollout_length
        )
        return RawRolloutChunk(final_carry=final_carry, steps=steps)

    compiled = jax.jit(rollout)
    return compiled


def validate_routes(routes: np.ndarray, num_envs: int) -> np.ndarray:
    routes = np.asarray(routes)
    if routes.shape != (num_envs, NUM_PLAYERS) or routes.dtype.kind not in "iu":
        raise ValueError(f"routes must be an integer ({num_envs},2) array")
    if np.any((routes < 1) | (routes > len(SCRIPT_NAMES))):
        raise ValueError("routes contain an unknown script ID")
    return np.asarray(routes, dtype=np.int32)
