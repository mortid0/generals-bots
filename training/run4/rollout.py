"""Isolated Run4 self-play rollout collection.

Run4 deliberately does not use :meth:`GeneralsEnv.step`'s legacy modulo reset
cursor.  The physical transition is still the exact competition environment
step, but completed lanes are replaced afterwards from one central,
non-wrapping shard cursor.  A board can therefore be assigned at most once in
one shard, including across different collector lanes.

Pool generation and refresh are host operations.  A compiled rollout segment
preflights enough room for the worst case (every lane resets on every step),
then uses ``lax.scan`` without a host callback.  Long rollouts should be made
from bounded segments; the host may install a fresh deterministic shard
between segments while all ongoing games remain untouched.

The competition turn-1200 cap is a real draw.  It is recorded separately from
an artificial segment boundary and always receives a zero bootstrap.  Only an
unfinished tail may use ``final_bootstrap``.
"""

from __future__ import annotations

from typing import Callable, NamedTuple

import jax
import jax.numpy as jnp
import jax.random as jrandom
import numpy as np

from generals.core import game
from generals.core.env import GeneralsEnv
from generals.core.game import GameState
from training import memory as M
from training import policy as P
from training import symmetry as S
from training import wire as W
from training.run4 import history as H
from training.run4 import network as N
from training.run4.config import Run4ModelConfig
from training.run4.curriculum import competition_rule_signature
from training.run4.pool import allocate_sequential_reset_indices


NUM_PLAYERS = 2
HARD_DRAW_TURN = 1200
DEFAULT_SEGMENT_LENGTH = 32

ModelApply = Callable[[object, H.Run4ActorInputs, Run4ModelConfig], N.Run4Outputs]


class PoolCapacityError(RuntimeError):
    """The current immutable shard cannot safely cover a rollout segment."""


class CollectorState(NamedTuple):
    """Exactly resumable device carry at one pre-action instant.

    Leading axes are ``B`` for games and ``2`` for seats.  ``pool_cursor`` is
    the next never-before-assigned board in the current immutable shard.
    """

    game_state: GameState
    observations: W.WireFrame
    memories: M.MemoryState
    histories: H.Run4HistoryState
    rng_keys: jnp.ndarray
    symmetries: jnp.ndarray
    episode_ids: jnp.ndarray
    episode_steps: jnp.ndarray
    pool_cursor: jnp.ndarray


class RolloutBatch(NamedTuple):
    """Time-major PPO data for both seats of every self-play game.

    Float input leaves are stored as BF16; exact masks remain boolean.
    ``restore_actor_inputs`` converts a selected learner minibatch back to the
    FP32 input ABI required by :func:`training.run4.network.actor_forward`.
    """

    inputs: H.Run4ActorInputs
    actions: jnp.ndarray
    behavior_log_probs: jnp.ndarray
    values: jnp.ndarray
    rewards: jnp.ndarray
    terminated: jnp.ndarray
    hard_draw_truncated: jnp.ndarray
    episode_ids: jnp.ndarray
    episode_starts: jnp.ndarray
    final_bootstrap: jnp.ndarray


class TrainState(NamedTuple):
    """Portable exact-resume container used by the Run4 checkpoint schema."""

    learner: object
    collector: CollectorState
    pool: GameState
    curriculum_stage_index: jnp.ndarray
    curriculum_advancements: jnp.ndarray
    pool_seed: jnp.ndarray
    pool_stage_index: jnp.ndarray
    pool_refresh_index: jnp.ndarray
    segment_index: jnp.ndarray


class _RolloutStep(NamedTuple):
    inputs: H.Run4ActorInputs
    actions: jnp.ndarray
    behavior_log_probs: jnp.ndarray
    values: jnp.ndarray
    rewards: jnp.ndarray
    terminated: jnp.ndarray
    hard_draw_truncated: jnp.ndarray
    episode_ids: jnp.ndarray
    episode_starts: jnp.ndarray


def _pool_size(pool: GameState) -> int:
    if not isinstance(pool, GameState) or pool.armies.ndim != 3:
        raise TypeError("Run4 reset pool must be a batched GameState")
    size = pool.armies.shape[0]
    if size <= 0:
        raise ValueError("Run4 reset pool must not be empty")
    for name in pool._fields:
        if getattr(pool, name).shape[0] != size:
            raise ValueError(
                "every Run4 pool leaf must share its leading axis; "
                f"{name} has shape {getattr(pool, name).shape}"
            )
    return size


def _validate_environment_pool(env: GeneralsEnv, pool: GameState) -> int:
    if not isinstance(env, GeneralsEnv):
        raise TypeError("Run4 collector env must be a GeneralsEnv")
    size = _pool_size(pool)
    if type(env.pool_size) is not int or env.pool_size != size:
        raise ValueError(
            "Run4 environment pool_size must match the shard: "
            f"got {env.pool_size!r} and {size}"
        )
    reference = GeneralsEnv(mode="competition", pool_size=size)
    if competition_rule_signature(env) != competition_rule_signature(reference):
        raise ValueError("Run4 collector changed a non-spawn competition rule")
    if env.truncation != HARD_DRAW_TURN:
        raise ValueError("Run4 collector requires the exact turn-1200 hard draw")
    return size


def _batch_size(state: CollectorState) -> int:
    if not isinstance(state, CollectorState):
        raise TypeError("state must be a Run4 CollectorState")
    if not isinstance(state.game_state, GameState) or state.game_state.armies.ndim != 3:
        raise ValueError("collector game_state must have shape (B,H,W)")
    batch_size = state.game_state.armies.shape[0]
    if batch_size <= 0:
        raise ValueError("collector batch must not be empty")
    if state.observations.type_grid.shape[:2] != (batch_size, NUM_PLAYERS):
        raise ValueError("collector observations must lead with (B,2)")
    if state.memories.initial_mountains.shape[:2] != (batch_size, NUM_PLAYERS):
        raise ValueError("collector memories must lead with (B,2)")
    if state.histories.last_own_army.shape[:2] != (batch_size, NUM_PLAYERS):
        raise ValueError("collector histories must lead with (B,2)")
    for name in ("symmetries", "episode_ids", "episode_steps"):
        if getattr(state, name).shape != (batch_size,):
            raise ValueError(f"collector {name} must have shape ({batch_size},)")
    if state.symmetries.dtype != jnp.int32:
        raise TypeError("collector symmetries must use int32")
    if state.episode_ids.dtype != jnp.int32 or state.episode_steps.dtype != jnp.int32:
        raise TypeError("collector episode counters must use int32")
    if state.rng_keys.shape[0] != batch_size:
        raise ValueError("collector rng_keys must have one key per game")
    if state.pool_cursor.shape != () or not jnp.issubdtype(
        state.pool_cursor.dtype, jnp.integer
    ):
        raise TypeError("collector pool_cursor must be an integer scalar")
    return batch_size


def _observe_both(states: GameState) -> W.WireFrame:
    """Encode the exact public fog frame for both absolute seats."""

    def one_game(state):
        player0 = game.get_observation(state, 0)
        player1 = game.get_observation(state, 1)
        return jax.tree.map(lambda left, right: jnp.stack((left, right)), player0, player1)

    return W.encode_wire(jax.vmap(one_game)(states))


def initialize_from_pool(
    pool: GameState,
    key,
    *,
    num_envs: int,
    config: Run4ModelConfig | None = None,
    symmetries: jnp.ndarray | None = None,
) -> CollectorState:
    """Assign distinct frame-zero boards and initialize memory/history once."""

    config = Run4ModelConfig() if config is None else config
    if not isinstance(config, Run4ModelConfig):
        raise TypeError("config must be a Run4ModelConfig or None")
    pool_size = _pool_size(pool)
    if type(num_envs) is not int or not 0 < num_envs <= pool_size:
        raise ValueError(f"num_envs must be an integer in 1..{pool_size}")
    states = jax.tree.map(lambda value: value[:num_envs], pool)
    board_indices = jnp.arange(num_envs, dtype=jnp.int32)
    states = states._replace(pool_idx=board_indices)
    observations = _observe_both(states)
    memories = M.init_from_frame(observations)
    histories = H.init_from_frame(observations, config)

    action_key, symmetry_key = jrandom.split(key)
    rng_keys = jrandom.split(action_key, num_envs)
    if symmetries is None:
        symmetries = jrandom.randint(
            symmetry_key,
            (num_envs,),
            minval=0,
            maxval=S.NUM_SYMS,
            dtype=jnp.int32,
        )
    else:
        symmetries = jnp.asarray(symmetries)
        if symmetries.shape != (num_envs,) or symmetries.dtype != jnp.int32:
            raise TypeError(f"symmetries must have shape ({num_envs},) and dtype int32")

    state = CollectorState(
        game_state=states,
        observations=observations,
        memories=memories,
        histories=histories,
        rng_keys=rng_keys,
        symmetries=symmetries,
        episode_ids=jnp.zeros((num_envs,), dtype=jnp.int32),
        episode_steps=jnp.zeros((num_envs,), dtype=jnp.int32),
        pool_cursor=jnp.asarray(num_envs, dtype=jnp.int32),
    )
    _batch_size(state)
    return state


def install_fresh_pool(state: CollectorState, pool: GameState) -> CollectorState:
    """Bind an unconsumed shard without changing any ongoing game carry.

    Pool identity and deterministic refresh metadata live in ``TrainState``;
    this function only resets the central allocation cursor.  The host must
    pass the same fresh pool to the next segment.
    """

    _batch_size(state)
    _pool_size(pool)
    return state._replace(pool_cursor=jnp.asarray(0, dtype=jnp.int32))


def remaining_pool_capacity(state: CollectorState, pool: GameState) -> int:
    """Return concrete unassigned boards at a host segment boundary."""

    _batch_size(state)
    size = _pool_size(pool)
    if isinstance(state.pool_cursor, jax.core.Tracer):
        raise TypeError("pool capacity is a concrete host-boundary operation")
    cursor = int(np.asarray(jax.device_get(state.pool_cursor)))
    if not 0 <= cursor <= size:
        raise PoolCapacityError(
            f"Run4 pool cursor {cursor} is outside shard size {size}"
        )
    return size - cursor


def preflight_segment_capacity(
    state: CollectorState,
    pool: GameState,
    segment_length: int,
) -> int:
    """Reserve the worst-case reset demand and return available capacity."""

    if type(segment_length) is not int or segment_length <= 0:
        raise ValueError("segment_length must be a positive Python int")
    batch_size = _batch_size(state)
    remaining = remaining_pool_capacity(state, pool)
    required = batch_size * segment_length
    if remaining < required:
        raise PoolCapacityError(
            "Run4 shard lacks worst-case reset capacity for this segment: "
            f"remaining={remaining}, required={required} "
            f"({batch_size} lanes x {segment_length} steps); install a fresh "
            "validated shard or use a shorter segment"
        )
    return remaining


def _actor_inputs(
    state: CollectorState,
    config: Run4ModelConfig,
) -> H.Run4ActorInputs:
    seats = jnp.arange(NUM_PLAYERS, dtype=jnp.int32)

    def one_game(frames, memories, histories, grid_dims, symmetry):
        player_dims = jnp.broadcast_to(grid_dims[None, :], (NUM_PLAYERS, 2))
        inputs = jax.vmap(
            lambda frame, memory, history, seat, dims: H.actor_inputs(
                frame,
                memory,
                history,
                seat,
                dims,
                config,
            )
        )(frames, memories, histories, seats, player_dims)
        return jax.vmap(
            lambda one: H.transform_actor_inputs_dynamic(one, symmetry)
        )(inputs)

    return jax.vmap(one_game)(
        state.observations,
        state.memories,
        state.histories,
        state.game_state.grid_dims,
        state.symmetries,
    )


def _default_model_apply(
    params,
    inputs: H.Run4ActorInputs,
    config: Run4ModelConfig,
) -> N.Run4Outputs:
    return N.actor_forward(params, inputs, config)


def _infer_and_sample(
    params,
    inputs: H.Run4ActorInputs,
    action_keys,
    config: Run4ModelConfig,
    model_apply: ModelApply,
):
    def one_player(one_inputs, key):
        outputs = model_apply(params, one_inputs, config)
        if not isinstance(outputs, N.Run4Outputs):
            raise TypeError("Run4 model_apply must return Run4Outputs")
        distribution = P.make_dist(
            outputs.actor,
            one_inputs.move_mask8,
            one_inputs.build_mask,
        )
        action, log_probability = P.sample(key, distribution)
        return action, log_probability, outputs.value

    return jax.vmap(jax.vmap(one_player))(inputs, action_keys)


def _inverse_actions(actions, symmetries):
    return jax.vmap(
        lambda player_actions, symmetry: jax.vmap(
            lambda action: S.transform_action_dynamic(
                action,
                S.INVERSE_ARR[symmetry],
                H=21,
                W=21,
            )
        )(player_actions)
    )(actions, symmetries)


def _compress_actor_inputs(inputs: H.Run4ActorInputs) -> H.Run4ActorInputs:
    return inputs._replace(
        planes=inputs.planes.astype(jnp.bfloat16),
        scalars=inputs.scalars.astype(jnp.bfloat16),
        temporal=inputs.temporal.astype(jnp.bfloat16),
        temporal_valid=inputs.temporal_valid.astype(jnp.bool_),
        move_mask8=inputs.move_mask8.astype(jnp.bool_),
        build_mask=inputs.build_mask.astype(jnp.bool_),
        active=inputs.active.astype(jnp.bool_),
    )


def restore_actor_inputs(inputs: H.Run4ActorInputs) -> H.Run4ActorInputs:
    """Restore stored BF16 rollout features to the network's FP32 input ABI."""

    if not isinstance(inputs, H.Run4ActorInputs):
        raise TypeError("inputs must be Run4ActorInputs")
    return inputs._replace(
        planes=inputs.planes.astype(jnp.float32),
        scalars=inputs.scalars.astype(jnp.float32),
        temporal=inputs.temporal.astype(jnp.float32),
        temporal_valid=inputs.temporal_valid.astype(jnp.bool_),
        move_mask8=inputs.move_mask8.astype(jnp.bool_),
        build_mask=inputs.build_mask.astype(jnp.bool_),
        active=inputs.active.astype(jnp.bool_),
    )


def _select_pool_states(pool: GameState, indices, reset_mask) -> GameState:
    safe_indices = jnp.clip(indices, 0, pool.armies.shape[0] - 1)
    selected = jax.tree.map(lambda value: value[safe_indices], pool)
    selected = selected._replace(pool_idx=safe_indices.astype(jnp.int32))

    def choose(fresh, ongoing):
        condition = reset_mask.reshape(
            reset_mask.shape + (1,) * (fresh.ndim - reset_mask.ndim)
        )
        return jnp.where(condition, fresh, ongoing)

    return selected, choose


def _collector_step_impl(
    env: GeneralsEnv,
    online_params,
    pool: GameState,
    state: CollectorState,
    config: Run4ModelConfig,
    model_apply: ModelApply,
) -> tuple[CollectorState, _RolloutStep]:
    inputs = _actor_inputs(state, config)
    split_keys = jax.vmap(lambda key: jrandom.split(key, 4))(state.rng_keys)
    next_rng_keys = split_keys[:, 0]
    symmetry_keys = split_keys[:, 1]
    action_keys = split_keys[:, 2:4]
    actions, behavior_log_probs, values = _infer_and_sample(
        online_params,
        inputs,
        action_keys,
        config,
        model_apply,
    )
    env_actions = _inverse_actions(actions, state.symmetries)

    timestep, engine_next_state = jax.vmap(
        lambda physical, player_actions: env.step(
            physical,
            player_actions,
            pool,
        )
    )(state.game_state, env_actions)
    reset = timestep.terminated | timestep.truncated
    allocation = allocate_sequential_reset_indices(
        reset,
        state.pool_cursor,
        pool.armies.shape[0],
    )
    selected, choose_reset = _select_pool_states(pool, allocation.indices, reset)
    next_game_state = jax.tree.map(choose_reset, selected, engine_next_state)
    next_observations = _observe_both(next_game_state)

    reset_players = jnp.broadcast_to(reset[:, None], (reset.shape[0], NUM_PLAYERS))
    fresh_memories = M.init_from_frame(next_observations)
    next_memories = M.reset_or_update(
        fresh_memories,
        state.memories,
        next_observations,
        reset_players,
    )
    next_histories = H.reset_or_update(
        state.histories,
        next_observations,
        reset_players,
    )
    sampled_symmetries = jax.vmap(
        lambda key: jrandom.randint(
            key,
            (),
            minval=0,
            maxval=S.NUM_SYMS,
            dtype=jnp.int32,
        )
    )(symmetry_keys)
    next_symmetries = jnp.where(reset, sampled_symmetries, state.symmetries)
    next_state = CollectorState(
        game_state=next_game_state,
        observations=next_observations,
        memories=next_memories,
        histories=next_histories,
        rng_keys=next_rng_keys,
        symmetries=next_symmetries,
        episode_ids=state.episode_ids + reset.astype(jnp.int32),
        episode_steps=jnp.where(
            reset,
            jnp.int32(0),
            state.episode_steps + jnp.int32(1),
        ),
        pool_cursor=allocation.next_cursor,
    )
    boundary_shape = (reset.shape[0], NUM_PLAYERS)
    terminated = jnp.broadcast_to(timestep.terminated[:, None], boundary_shape)
    hard_draw = jnp.broadcast_to(timestep.truncated[:, None], boundary_shape)
    episode_ids = jnp.broadcast_to(state.episode_ids[:, None], boundary_shape)
    episode_starts = jnp.broadcast_to(
        (state.episode_steps == 0)[:, None], boundary_shape
    )
    scanned = _RolloutStep(
        inputs=_compress_actor_inputs(inputs),
        actions=actions,
        behavior_log_probs=behavior_log_probs.astype(jnp.float32),
        values=values.astype(jnp.float32),
        rewards=timestep.reward.astype(jnp.float32),
        terminated=terminated,
        hard_draw_truncated=hard_draw,
        episode_ids=episode_ids,
        episode_starts=episode_starts,
    )
    return next_state, scanned


def collector_step(
    env: GeneralsEnv,
    online_params,
    pool: GameState,
    state: CollectorState,
    *,
    config: Run4ModelConfig | None = None,
    model_apply: ModelApply = _default_model_apply,
) -> tuple[CollectorState, _RolloutStep]:
    """Collect one exact transition after host-side worst-case preflight."""

    config = Run4ModelConfig() if config is None else config
    if not isinstance(config, Run4ModelConfig):
        raise TypeError("config must be a Run4ModelConfig or None")
    _validate_environment_pool(env, pool)
    preflight_segment_capacity(state, pool, 1)
    return _collector_step_impl(
        env,
        online_params,
        pool,
        state,
        config,
        model_apply,
    )


def _evaluate_values(
    params,
    state: CollectorState,
    config: Run4ModelConfig,
    model_apply: ModelApply,
) -> jnp.ndarray:
    inputs = _actor_inputs(state, config)

    def one_player(one_inputs):
        outputs = model_apply(params, one_inputs, config)
        if not isinstance(outputs, N.Run4Outputs):
            raise TypeError("Run4 model_apply must return Run4Outputs")
        return outputs.value

    return jax.vmap(jax.vmap(one_player))(inputs).astype(jnp.float32)


def make_rollout_segment(
    env: GeneralsEnv,
    segment_length: int = DEFAULT_SEGMENT_LENGTH,
    *,
    config: Run4ModelConfig | None = None,
    model_apply: ModelApply = _default_model_apply,
):
    """Return a jitted bounded ``lax.scan`` collector.

    The returned callable has signature ``(online_params, state, pool)`` and
    performs a concrete host preflight before entering compiled code.  This is
    intentionally a bounded segment rather than an unrefreshable 512-step
    monolith; callers concatenate batches across segments and may swap in a
    fresh deterministic shard between calls.
    """

    if not isinstance(env, GeneralsEnv):
        raise TypeError("env must be a GeneralsEnv")
    if type(segment_length) is not int or segment_length <= 0:
        raise ValueError("segment_length must be a positive Python int")
    config = Run4ModelConfig() if config is None else config
    if not isinstance(config, Run4ModelConfig):
        raise TypeError("config must be a Run4ModelConfig or None")
    if not callable(model_apply):
        raise TypeError("model_apply must be callable")

    def rollout(online_params, state, pool):
        def scan_step(carry, _):
            return _collector_step_impl(
                env,
                online_params,
                pool,
                carry,
                config,
                model_apply,
            )

        final_state, steps = jax.lax.scan(
            scan_step,
            state,
            xs=None,
            length=segment_length,
        )
        tail_values = _evaluate_values(
            online_params,
            final_state,
            config,
            model_apply,
        )
        tail_boundary = steps.terminated[-1] | steps.hard_draw_truncated[-1]
        final_bootstrap = jnp.where(
            tail_boundary,
            jnp.float32(0.0),
            tail_values,
        )
        return final_state, RolloutBatch(
            inputs=steps.inputs,
            actions=steps.actions,
            behavior_log_probs=steps.behavior_log_probs,
            values=steps.values,
            rewards=steps.rewards,
            terminated=steps.terminated,
            hard_draw_truncated=steps.hard_draw_truncated,
            episode_ids=steps.episode_ids,
            episode_starts=steps.episode_starts,
            final_bootstrap=final_bootstrap,
        )

    compiled = jax.jit(rollout)

    def collect(online_params, state, pool):
        _validate_environment_pool(env, pool)
        preflight_segment_capacity(state, pool, segment_length)
        return compiled(online_params, state, pool)

    def lower(online_params, state, pool):
        _validate_environment_pool(env, pool)
        preflight_segment_capacity(state, pool, segment_length)
        return compiled.lower(online_params, state, pool)

    collect.lower = lower
    collect.segment_length = segment_length
    return collect


# Familiar name for callers migrating from the legacy collector.  The bounded
# semantics are intentional; host orchestration may refresh between chunks.
make_rollout_chunk = make_rollout_segment
