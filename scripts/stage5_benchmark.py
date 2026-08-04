#!/usr/bin/env python3
"""Benchmark the Stage 5 batched rollout collector on competition maps.

The default sweep covers batches 512..8192 and rollout lengths 32, 64, and
128.  Each successful configuration reports compilation, first execution,
steady environment steps/s, observed completed games/hour, observed completed
episode length, logical trajectory bytes, and GPU allocator statistics.

``--desynchronized`` stress-tests sparse truncation bootstrapping.  It starts
an exact fraction of lanes at deterministic random episode ages under a
shorter benchmark-only truncation horizon, and repeats every timing invocation
from that same injected carry.  This preserves the truncation distribution
instead of allowing one warmup or sample to chain it away.

``--components`` additionally measures minimal-storage scans for raw engine
stepping, distance fields, complete wire/memory/actor features, actor plus
features and sampling, and critic features plus inference at one reference
configuration.  It also times materialized actor-network and critic-network
forwards over prebuilt two-seat inputs.  These are ablations, so differences
and isolated-forward ratios are estimates rather than additive profiler
intervals through XLA fusion.
"""
from __future__ import annotations

import argparse
import gc
import itertools
import shlex
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import jax.random as jrandom  # noqa: E402


R = C = CF = F = M = N = P = W = None

DEFAULT_BATCH_SIZES = (512, 1024, 2048, 4096, 8192)
DEFAULT_ROLLOUT_LENGTHS = (32, 64, 128)
OOM_MARKERS = (
    "out of memory",
    "cannot allocate memory",
    "resource_exhausted",
    "resource exhausted",
    "failed to allocate",
    "memory allocation",
    "cuda_error_out_of_memory",
    "allocator ran out",
    "bad_alloc",
)


def load_training_stack() -> None:
    global R, C, CF, F, M, N, P, W

    from training import (
        collector,
        critic,
        critic_features,
        features,
        memory,
        network,
        policy,
        wire,
    )

    R = collector
    C = critic
    CF = critic_features
    F = features
    M = memory
    N = network
    P = policy
    W = wire


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return parsed


def positive_float(value: str) -> float:
    parsed = float(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return parsed


def fraction(value: str) -> float:
    parsed = float(value)
    if not 0.0 <= parsed <= 1.0:
        raise argparse.ArgumentTypeError("must be between 0 and 1 inclusive")
    return parsed


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--batch-sizes",
        nargs="+",
        type=positive_int,
        default=list(DEFAULT_BATCH_SIZES),
        metavar="N",
    )
    parser.add_argument(
        "--rollout-lengths",
        nargs="+",
        type=positive_int,
        default=list(DEFAULT_ROLLOUT_LENGTHS),
        metavar="T",
    )
    parser.add_argument("--samples", type=positive_int, default=3)
    parser.add_argument(
        "--min-sample-seconds", type=positive_float, default=0.5
    )
    parser.add_argument("--seed", type=int, default=20260803)
    parser.add_argument(
        "--platform", choices=("cpu", "gpu", "tpu"), default=None
    )
    parser.add_argument(
        "--components",
        action="store_true",
        help="run minimal-storage component scans at the reference shape",
    )
    parser.add_argument(
        "--component-batch-size", type=positive_int, default=1024
    )
    parser.add_argument(
        "--component-rollout-length", type=positive_int, default=32
    )
    parser.add_argument(
        "--skip-sweep",
        action="store_true",
        help="skip full-history sweep (useful with --components)",
    )
    parser.add_argument(
        "--desynchronized",
        "--desync",
        action="store_true",
        help=(
            "benchmark full collector calls from a fixed carry with "
            "deterministically desynchronized episode ages"
        ),
    )
    parser.add_argument(
        "--desync-truncation-fraction",
        type=fraction,
        default=0.20,
        metavar="F",
        help=(
            "fraction of lanes assigned truncation-age exposure "
            "(default: 0.20)"
        ),
    )
    parser.add_argument(
        "--desync-horizon",
        "--desync-truncation-horizon",
        "--desync-mean-length",
        dest="desync_horizon",
        type=positive_int,
        default=400,
        metavar="T",
        help=(
            "benchmark-only truncation horizon / modeled mean length "
            "(default: 400)"
        ),
    )
    return parser.parse_args(argv)


def block_until_ready(tree):
    return jax.block_until_ready(tree)


def is_memory_failure(error: Exception) -> bool:
    if isinstance(error, MemoryError):
        return True
    message = f"{type(error).__name__}: {error}".lower()
    return any(marker in message for marker in OOM_MARKERS)


def release_compilation_cache() -> None:
    gc.collect()
    clear_caches = getattr(jax, "clear_caches", None)
    if clear_caches is not None:
        clear_caches()
    gc.collect()


def tree_nbytes(tree) -> int:
    return sum(
        int(value.size) * int(value.dtype.itemsize)
        for value in jax.tree.leaves(tree)
    )


def history_bytes_per_env(state) -> int:
    """Exact RolloutStep bytes for one lane, excluding final carry/value."""
    batch_size = state.game_state.armies.shape[0]
    canonical = (
        tree_nbytes(state.game_state)
        + tree_nbytes(state.observations)
        + tree_nbytes(state.observed_memories)
    ) // batch_size

    players = 2
    action_bytes = players * P.ACTION_SIZE * jnp.dtype(jnp.int32).itemsize
    float_pair = players * jnp.dtype(jnp.float32).itemsize
    extra = (
        3 * jnp.dtype(jnp.int32).itemsize  # symmetry, episode id, episode step
        + jnp.dtype(jnp.bool_).itemsize  # episode start
        + 2 * action_bytes  # sampled and inverse-D4 engine actions
        + 2 * float_pair  # behavior logp and reward
        + 4 * float_pair  # two value heads and two bootstrap heads
        + 3 * jnp.dtype(jnp.bool_).itemsize  # terminated/truncated/reset
        + 2 * jnp.dtype(jnp.int32).itemsize  # winner/completed length
    )
    return int(canonical + extra)


def allocator_stats() -> dict[str, int]:
    stats = jax.devices()[0].memory_stats() or {}
    return {
        name: int(stats.get(name, 0) or 0)
        for name in (
            "bytes_in_use",
            "peak_bytes_in_use",
            "bytes_reserved",
            "peak_bytes_reserved",
            "bytes_limit",
        )
    }


def split_step_keys(keys):
    split = jax.vmap(lambda key: jrandom.split(key, 4))(keys)
    return split[:, 0], split[:, 1], split[:, 2:]


def sample_reset_symmetries(keys):
    return jax.vmap(
        lambda key: jrandom.randint(
            key,
            (),
            minval=0,
            maxval=R.S.NUM_SYMS,
            dtype=jnp.int32,
        )
    )(keys)


def desynchronized_episode_ages(
    batch_size: int,
    rollout_length: int,
    truncation_fraction: float,
    horizon: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return reproducible per-lane ages and the truncation-exposed mask.

    Exposed lanes are uniformly distributed over the stationary ages
    ``[0, horizon)``. Other lanes receive random ages that cannot reach the
    horizon during this scan. Consequently, a lane can contribute truncation
    pressure only if it belongs to the requested exposed fraction. Requiring
    a scan shorter than the horizon also prevents a reset lane from truncating
    a second time in the same invocation.

    The helper is NumPy-only so its distribution and edge cases can be tested
    without compiling or importing the training stack.
    """
    if type(batch_size) is not int or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")
    if type(rollout_length) is not int or rollout_length <= 0:
        raise ValueError("rollout_length must be a positive integer")
    if type(horizon) is not int or horizon <= rollout_length:
        raise ValueError(
            "desynchronized horizon must be an integer greater than the "
            f"rollout length; got horizon={horizon}, length={rollout_length}"
        )
    if not 0.0 <= truncation_fraction <= 1.0:
        raise ValueError("truncation_fraction must be between 0 and 1")

    # Separate shape fields in the seed avoid correlated age schedules across
    # sweep configurations while preserving bit-for-bit repeatability.
    seed_sequence = np.random.SeedSequence(
        [int(seed) & 0xFFFFFFFF, batch_size, rollout_length, horizon]
    )
    rng = np.random.default_rng(seed_sequence)
    exposed_count = int(round(batch_size * truncation_fraction))
    exposed = np.zeros(batch_size, dtype=np.bool_)
    exposed[rng.permutation(batch_size)[:exposed_count]] = True

    ages = np.empty(batch_size, dtype=np.int32)
    if exposed_count:
        ages[exposed] = rng.integers(
            0, horizon, size=exposed_count, dtype=np.int32
        )
    safe_count = batch_size - exposed_count
    if safe_count:
        ages[~exposed] = rng.integers(
            0,
            horizon - rollout_length,
            size=safe_count,
            dtype=np.int32,
        )
    return ages, exposed


def truncation_pressure(
    truncated: np.ndarray, capacity: int
) -> dict[str, float]:
    """Summarize scan-level pressure on sparse truncation bootstrapping."""
    truncated = np.asarray(truncated, dtype=np.bool_)
    if truncated.ndim != 2 or truncated.shape[0] <= 0:
        raise ValueError("truncated must have non-empty shape (T,B)")
    if type(capacity) is not int or capacity < 0:
        raise ValueError("capacity must be a non-negative integer")
    counts = truncated.sum(axis=1, dtype=np.int64)
    return {
        "any_truncation_step_fraction": float(np.mean(counts > 0)),
        "mean_truncations_per_step": float(np.mean(counts)),
        "full_fallback_step_fraction": float(np.mean(counts > capacity)),
    }


def inject_desynchronized_state(
    state,
    *,
    rollout_length: int,
    truncation_fraction: float,
    horizon: int,
    seed: int,
):
    """Inject ages and atomically rebuild observation/memory turn bindings."""
    batch_size = int(state.game_state.armies.shape[0])
    ages, exposed = desynchronized_episode_ages(
        batch_size,
        rollout_length,
        truncation_fraction,
        horizon,
        seed,
    )
    device_ages = jnp.asarray(ages, dtype=jnp.int32)
    game_state = state.game_state._replace(time=device_ages)
    observations = W.encode_wire(R._observe_both(game_state))
    memories = M.init_from_frame(observations)
    injected = state._replace(
        game_state=game_state,
        observations=observations,
        observed_memories=CF.ObservedMemories(
            memory=memories,
            observed_turns=observations.turn,
        ),
        episode_steps=device_ages,
    )
    return injected, exposed


def advance_collector_state(
    env, state, actions, pool, next_rng_keys, reset_symmetries
):
    timestep, next_game_state = jax.vmap(
        env.step, in_axes=(0, 0, None)
    )(state.game_state, actions, pool)
    observations = W.encode_wire(timestep.observation)
    reset = timestep.terminated | timestep.truncated
    reset_players = jnp.broadcast_to(reset[:, None], reset.shape + (2,))
    fresh = M.init_from_frame(observations)
    memories = M.reset_or_update(
        fresh,
        state.observed_memories.memory,
        observations,
        reset_players,
    )
    completed_lengths = jnp.where(
        reset, state.episode_steps + jnp.int32(1), jnp.int32(0)
    )
    successor_contacts = jax.vmap(R.CU.update_contact)(
        state.ever_contact,
        state.contact_turn,
        timestep.last_state,
    )
    reset_contacts = jax.vmap(R.CU.update_contact)(
        jnp.zeros_like(state.ever_contact),
        jnp.full_like(state.contact_turn, -1),
        next_game_state,
    )
    next_state = R.CollectorState(
        game_state=next_game_state,
        observations=observations,
        observed_memories=R.CF.ObservedMemories(
            memory=memories,
            observed_turns=observations.turn,
        ),
        rng_keys=next_rng_keys,
        symmetries=jnp.where(reset, reset_symmetries, state.symmetries),
        episode_ids=state.episode_ids + reset.astype(jnp.int32),
        episode_steps=jnp.where(
            reset, 0, state.episode_steps + jnp.int32(1)
        ).astype(jnp.int32),
        ever_contact=jnp.where(
            reset,
            reset_contacts.ever_contact,
            successor_contacts.ever_contact,
        ),
        contact_turn=jnp.where(
            reset,
            reset_contacts.contact_turn,
            successor_contacts.contact_turn,
        ),
        opening_episode=jnp.where(
            reset, jnp.bool_(False), state.opening_episode
        ),
        episode_horizon=jnp.where(
            reset, jnp.int32(env.truncation), state.episode_horizon
        ),
        episode_pbrs_scale=jnp.where(
            reset, jnp.float32(0.0), state.episode_pbrs_scale
        ),
        build_tracker=state.build_tracker,
    )
    return next_state, reset, completed_lengths


def pass_actions(batch_size):
    passed = jnp.asarray([P.ENGINE_KIND_PASS, 0, 0, 0, 0], jnp.int32)
    return jnp.broadcast_to(passed, (batch_size, 2, P.ACTION_SIZE))


def distance_checksum_one_game(frames, memories, grid_dims):
    def one_player(frame, memory):
        active = F.active_mask_from_dims(grid_dims)
        passable = active & ~memory.initial_mountains
        own_general = (
            (frame.type_grid == W.TYPE_GENERAL)
            & (frame.owner_grid == W.OWNER_ME)
            & active
        )
        own_castles = (
            (frame.type_grid == W.TYPE_CASTLE)
            & (frame.owner_grid == W.OWNER_ME)
            & active
        )
        return (
            F.geodesic_distance(own_general | own_castles, passable).sum()
            + F.geodesic_distance(own_general, passable).sum()
            + F.geodesic_distance(memory.enemy_general, passable).sum()
        )

    return jax.vmap(one_player)(frames, memories).sum()


def make_component_scan(env, rollout_length: int, name: str):
    if name == "environment":
        def workload(_actor_params, _critic_params, game_state, pool):
            batch_size = game_state.armies.shape[0]
            actions = pass_actions(batch_size)

            def step(carry, _):
                current, checksum = carry
                timestep, next_state = jax.vmap(
                    env.step, in_axes=(0, 0, None)
                )(current, actions, pool)
                checksum = checksum + timestep.info.time.astype(jnp.float32).sum()
                return (next_state, checksum), None

            (final_state, checksum), _ = jax.lax.scan(
                step,
                (game_state, jnp.float32(0.0)),
                xs=None,
                length=rollout_length,
            )
            return final_state, checksum

        return jax.jit(workload)

    if name not in {"distances", "features", "actor", "critic"}:
        raise ValueError(f"unknown component {name!r}")

    def workload(actor_params, critic_params, collector_state, pool):
        def step(carry, _):
            current, checksum = carry
            batch_size = current.game_state.armies.shape[0]
            next_keys, symmetry_keys, action_keys = split_step_keys(
                current.rng_keys
            )
            reset_symmetries = sample_reset_symmetries(symmetry_keys)

            if name == "distances":
                value = jax.vmap(distance_checksum_one_game)(
                    current.observations,
                    current.observed_memories.memory,
                    current.game_state.grid_dims,
                ).sum()
                actions = pass_actions(batch_size)
            elif name in {"features", "actor"}:
                inputs = jax.vmap(R._actor_inputs_one_game)(
                    current.observations,
                    current.observed_memories.memory,
                    current.game_state.grid_dims,
                )
                value = (
                    inputs.planes.sum()
                    + inputs.scalars.sum()
                    + inputs.move_mask8.astype(jnp.float32).sum()
                    + inputs.build_mask.astype(jnp.float32).sum()
                )
                if name == "features":
                    actions = pass_actions(batch_size)
                else:
                    inputs = jax.vmap(R._transform_spatial_dynamic)(
                        inputs, current.symmetries
                    )
                    sampled, log_probs = jax.vmap(
                        lambda one_inputs, keys: R._policy_one_game(
                            R._default_policy_apply,
                            actor_params,
                            one_inputs,
                            keys,
                            R.ACTOR_PARAMS_SHARED,
                        )
                    )(inputs, action_keys)
                    actions = jax.vmap(
                        lambda player_actions, symmetry: jax.vmap(
                            lambda action: R._inverse_action_dynamic(
                                action, symmetry
                            )
                        )(player_actions)
                    )(sampled, current.symmetries)
                    value = value + log_probs.sum()
            else:
                values = R._critic_values(
                    C.critic_forward,
                    critic_params,
                    current.game_state,
                    current.observed_memories,
                    current.symmetries,
                )
                value = values.full_value.sum() + values.opening_value.sum()
                actions = pass_actions(batch_size)

            next_state, reset, completed = advance_collector_state(
                env,
                current,
                actions,
                pool,
                next_rng_keys=next_keys,
                reset_symmetries=reset_symmetries,
            )
            checksum = (
                checksum
                + value
                + reset.astype(jnp.float32).sum()
                + completed.astype(jnp.float32).sum()
            )
            return (next_state, checksum), None

        (final_state, checksum), _ = jax.lax.scan(
            step,
            (collector_state, jnp.float32(0.0)),
            xs=None,
            length=rollout_length,
        )
        return final_state, checksum

    return jax.jit(workload)


def actor_network_inputs(state):
    """Build untimed two-seat actor inputs for isolated network inference."""
    seats = jnp.arange(2, dtype=jnp.int32)

    def one_game(frames, memories, grid_dims):
        dims = jnp.broadcast_to(grid_dims[None, :], (2, 2))
        return jax.vmap(F.actor_inputs, in_axes=(0, 0, 0, 0))(
            frames, memories, seats, dims
        )

    return jax.vmap(one_game)(
        state.observations,
        state.observed_memories.memory,
        state.game_state.grid_dims,
    )


def critic_network_inputs(state):
    """Build untimed two-seat privileged inputs for isolated inference."""
    seats = jnp.arange(2, dtype=jnp.int32)

    def one_game(game_state, observed_memories):
        return jax.vmap(
            lambda seat: CF.critic_inputs(
                game_state, observed_memories, seat
            )
        )(seats)

    return jax.vmap(one_game)(state.game_state, state.observed_memories)


def make_network_forward(name: str):
    """Return a public-model-only two-seat inference kernel."""
    if name == "actor_network_forward":
        def forward(actor_params, _critic_params, inputs):
            return jax.vmap(
                lambda game_inputs: jax.vmap(
                    N.actor_forward, in_axes=(None, 0)
                )(actor_params, game_inputs)
            )(inputs)
    elif name == "critic_network_forward":
        def forward(_actor_params, critic_params, inputs):
            return jax.vmap(
                lambda game_inputs: jax.vmap(
                    C.critic_forward, in_axes=(None, 0)
                )(critic_params, game_inputs)
            )(inputs)
    else:
        raise ValueError(f"unknown network component {name!r}")
    return jax.jit(forward)


def compile_executable(function, arguments):
    start = time.perf_counter()
    executable = function.lower(*arguments).compile()
    return executable, time.perf_counter() - start


def prepare(args):
    requested_batches = list(args.batch_sizes)
    if args.components:
        requested_batches.append(args.component_batch_size)
    pool_size = max(requested_batches)
    if any(batch % 16 for batch in requested_batches):
        raise ValueError("every competition batch size must be divisible by 16")
    if pool_size % 16:
        raise ValueError("maximum pool size must be divisible by 16")
    if args.desynchronized and not args.skip_sweep:
        too_long = [
            length
            for length in args.rollout_lengths
            if length >= args.desync_horizon
        ]
        if too_long:
            raise ValueError(
                "desynchronized rollout lengths must be shorter than "
                f"horizon {args.desync_horizon}; got {too_long}"
            )

    start = time.perf_counter()
    env, pool = R.create_competition_pool(
        jrandom.PRNGKey(args.seed), pool_size
    )
    competition_truncation = env.truncation
    if args.desynchronized:
        env.truncation = args.desync_horizon
    actor_params = N.init_actor(jrandom.PRNGKey(args.seed + 1))
    critic_params = C.init_critic(jrandom.PRNGKey(args.seed + 2))
    block_until_ready((pool, actor_params, critic_params))
    return {
        "env": env,
        "pool": pool,
        "actor_params": actor_params,
        "critic_params": critic_params,
        "pool_size": pool_size,
        "competition_truncation": competition_truncation,
        "setup_seconds": time.perf_counter() - start,
    }


def initial_state(workload, batch_size: int, seed: int):
    return R.initialize_from_pool(
        workload["pool"],
        jrandom.PRNGKey(seed + 10_000 + batch_size),
        num_envs=batch_size,
    )


def measure_full(args, workload, batch_size: int, rollout_length: int):
    state = initial_state(workload, batch_size, args.seed)
    exposed = None
    if args.desynchronized:
        state, exposed = inject_desynchronized_state(
            state,
            rollout_length=rollout_length,
            truncation_fraction=args.desync_truncation_fraction,
            horizon=args.desync_horizon,
            seed=args.seed,
        )
    bytes_per_step = history_bytes_per_env(state)
    logical_bytes = bytes_per_step * batch_size * rollout_length
    function = R.make_rollout_chunk(workload["env"], rollout_length)
    arguments = (
        workload["actor_params"],
        workload["critic_params"],
        state,
        workload["pool"],
    )
    executable, compile_seconds = compile_executable(function, arguments)

    start = time.perf_counter()
    warm = executable(*arguments)
    block_until_ready(warm)
    warmup_seconds = time.perf_counter() - start
    pressure = None
    capacity = int(getattr(R, "TRUNCATION_BOOTSTRAP_CAPACITY", 32))
    if args.desynchronized:
        pressure = truncation_pressure(
            np.asarray(warm.steps.truncated), capacity
        )
        carry = state
    else:
        carry = warm.final_state
    del warm

    sample_seconds = []
    repetitions = []
    rates = []
    completed_games = 0
    completed_length_sum = 0
    measured_seconds = 0.0
    for _ in range(args.samples):
        start = time.perf_counter()
        repeats = 0
        sample_games = 0
        sample_length_sum = 0
        while True:
            output = executable(
                workload["actor_params"],
                workload["critic_params"],
                carry,
                workload["pool"],
            )
            block_until_ready(output)
            if not args.desynchronized:
                carry = output.final_state
            sample_games += int(np.asarray(output.steps.reset).sum())
            sample_length_sum += int(
                np.asarray(output.steps.completed_lengths).sum()
            )
            del output
            repeats += 1
            elapsed = time.perf_counter() - start
            if elapsed >= args.min_sample_seconds:
                break
        env_steps = batch_size * rollout_length * repeats
        sample_seconds.append(elapsed)
        repetitions.append(repeats)
        rates.append(env_steps / elapsed)
        completed_games += sample_games
        completed_length_sum += sample_length_sum
        measured_seconds += elapsed

    memory = allocator_stats()
    result = {
        "batch_size": batch_size,
        "desynchronized": args.desynchronized,
        "rollout_length": rollout_length,
        "compile_seconds": compile_seconds,
        "warmup_seconds": warmup_seconds,
        "logical_bytes": logical_bytes,
        "bytes_per_env_step": bytes_per_step,
        "sample_seconds": sample_seconds,
        "repetitions": repetitions,
        "rates": rates,
        "completed_games": completed_games,
        "games_per_hour": (
            completed_games * 3600.0 / measured_seconds
            if completed_games
            else float("nan")
        ),
        "average_episode_length": (
            completed_length_sum / completed_games
            if completed_games
            else float("nan")
        ),
        **memory,
    }
    if args.desynchronized:
        assert exposed is not None and pressure is not None
        result.update(
            {
                "desync_horizon": args.desync_horizon,
                "requested_truncation_fraction": args.desync_truncation_fraction,
                "exposed_lane_fraction": float(np.mean(exposed)),
                "truncation_bootstrap_capacity": capacity,
                **pressure,
            }
        )
    del carry, executable, function, state
    return result


def measure_component(args, workload, name: str):
    batch_size = args.component_batch_size
    rollout_length = args.component_rollout_length
    collector_state = initial_state(workload, batch_size, args.seed)
    initial = (
        collector_state.game_state if name == "environment" else collector_state
    )
    function = make_component_scan(workload["env"], rollout_length, name)
    arguments = (
        workload["actor_params"],
        workload["critic_params"],
        initial,
        workload["pool"],
    )
    executable, compile_seconds = compile_executable(function, arguments)
    start = time.perf_counter()
    warm = executable(*arguments)
    block_until_ready(warm)
    warmup_seconds = time.perf_counter() - start
    carry = warm[0]

    sample_seconds = []
    repetitions = []
    rates = []
    for _ in range(args.samples):
        start = time.perf_counter()
        repeats = 0
        while True:
            output = executable(
                workload["actor_params"],
                workload["critic_params"],
                carry,
                workload["pool"],
            )
            block_until_ready(output)
            carry = output[0]
            repeats += 1
            elapsed = time.perf_counter() - start
            if elapsed >= args.min_sample_seconds:
                break
        rates.append(batch_size * rollout_length * repeats / elapsed)
        sample_seconds.append(elapsed)
        repetitions.append(repeats)

    result = {
        "name": name,
        "batch_size": batch_size,
        "rollout_length": rollout_length,
        "compile_seconds": compile_seconds,
        "warmup_seconds": warmup_seconds,
        "sample_seconds": sample_seconds,
        "repetitions": repetitions,
        "rates": rates,
        **allocator_stats(),
    }
    del carry, warm, executable, function, collector_state
    return result


def measure_network_component(args, workload, name: str):
    """Measure one materialized model forward for both seats of every game.

    Input construction is reported but excluded from the steady inference
    rate. One invocation evaluates both seats once, matching the network-call
    count of one full-collector environment step.
    """
    batch_size = args.component_batch_size
    collector_state = initial_state(workload, batch_size, args.seed)

    input_start = time.perf_counter()
    if name == "actor_network_forward":
        inputs = jax.jit(actor_network_inputs)(collector_state)
    elif name == "critic_network_forward":
        inputs = jax.jit(critic_network_inputs)(collector_state)
    else:
        raise ValueError(f"unknown network component {name!r}")
    block_until_ready(inputs)
    input_seconds = time.perf_counter() - input_start

    function = make_network_forward(name)
    arguments = (
        workload["actor_params"],
        workload["critic_params"],
        inputs,
    )
    executable, compile_seconds = compile_executable(function, arguments)
    start = time.perf_counter()
    warm = executable(*arguments)
    block_until_ready(warm)
    warmup_seconds = time.perf_counter() - start
    output_bytes = tree_nbytes(warm)
    del warm

    sample_seconds = []
    repetitions = []
    rates = []
    for _ in range(args.samples):
        start = time.perf_counter()
        repeats = 0
        while True:
            output = executable(*arguments)
            block_until_ready(output)
            del output
            repeats += 1
            elapsed = time.perf_counter() - start
            if elapsed >= args.min_sample_seconds:
                break
        rates.append(batch_size * repeats / elapsed)
        sample_seconds.append(elapsed)
        repetitions.append(repeats)

    result = {
        "name": name,
        "batch_size": batch_size,
        "rollout_length": 1,
        "reference_rollout_length": args.component_rollout_length,
        "input_seconds": input_seconds,
        "output_bytes": output_bytes,
        "compile_seconds": compile_seconds,
        "warmup_seconds": warmup_seconds,
        "sample_seconds": sample_seconds,
        "repetitions": repetitions,
        "rates": rates,
        **allocator_stats(),
    }
    del executable, function, inputs, collector_state
    return result


def fmt_optional(value, format_spec: str) -> str:
    return "n/a" if not np.isfinite(value) else format(value, format_spec)


def print_full(result):
    rates = result["rates"]
    median_rate = statistics.median(rates)
    label = "FULL-DESYNC" if result["desynchronized"] else "FULL"
    machine_extra = ""
    if result["desynchronized"]:
        machine_extra = (
            "|mode=desynchronized"
            f"|desync_horizon={result['desync_horizon']}"
            "|requested_truncation_fraction="
            f"{result['requested_truncation_fraction']:.6f}"
            f"|exposed_lane_fraction={result['exposed_lane_fraction']:.6f}"
            "|truncation_bootstrap_capacity="
            f"{result['truncation_bootstrap_capacity']}"
            "|any_truncation_step_fraction="
            f"{result['any_truncation_step_fraction']:.6f}"
            f"|mean_truncations_per_step={result['mean_truncations_per_step']:.6f}"
            "|full_fallback_step_fraction="
            f"{result['full_fallback_step_fraction']:.6f}"
        )
    print(
        f"{label} batch={result['batch_size']:,} length={result['rollout_length']}: "
        f"{median_rate:,.0f} env steps/s"
    )
    print(
        f"  compile={result['compile_seconds']:.3f}s; "
        f"first={result['warmup_seconds']:.3f}s; "
        f"logical={result['logical_bytes'] / 2**30:.3f} GiB "
        f"({result['bytes_per_env_step']:,} bytes/env-step)"
    )
    print(
        f"  games/hour={fmt_optional(result['games_per_hour'], ',.1f')}; "
        "average completed length="
        f"{fmt_optional(result['average_episode_length'], '.1f')}; "
        f"completed={result['completed_games']}"
    )
    print(
        f"  allocator current/peak/limit="
        f"{result['bytes_in_use'] / 2**30:.3f}/"
        f"{result['peak_bytes_in_use'] / 2**30:.3f}/"
        f"{result['bytes_limit'] / 2**30:.3f} GiB"
    )
    print(
        "  samples: seconds="
        + ",".join(f"{value:.6f}" for value in result["sample_seconds"])
        + "; repetitions="
        + ",".join(str(value) for value in result["repetitions"])
    )
    if result["desynchronized"]:
        print(
            "  desync: exposed lanes="
            f"{result['exposed_lane_fraction']:.2%}; "
            f"horizon={result['desync_horizon']}"
        )
        print(
            "  truncation pressure: any-step="
            f"{result['any_truncation_step_fraction']:.2%}; "
            f"mean/step={result['mean_truncations_per_step']:.3f}; "
            f"full-fallback(>{result['truncation_bootstrap_capacity']})="
            f"{result['full_fallback_step_fraction']:.2%}"
        )
    print(
        "RESULT|kind=full"
        f"{machine_extra}"
        f"|batch={result['batch_size']}"
        f"|length={result['rollout_length']}"
        f"|compile_s={result['compile_seconds']:.6f}"
        f"|first_s={result['warmup_seconds']:.6f}"
        f"|env_steps_s={median_rate:.6f}"
        f"|logical_bytes={result['logical_bytes']}"
        f"|bytes_per_env_step={result['bytes_per_env_step']}"
        f"|completed_games={result['completed_games']}"
        f"|games_hour={result['games_per_hour']:.6f}"
        f"|average_episode_length={result['average_episode_length']:.6f}"
        f"|peak_bytes={result['peak_bytes_in_use']}"
        f"|limit_bytes={result['bytes_limit']}"
    )


def print_component(result):
    median_rate = statistics.median(result["rates"])
    extra = ""
    machine_extra = ""
    if "input_seconds" in result:
        extra = (
            f"; excluded input prep={result['input_seconds']:.3f}s; "
            f"materialized output={result['output_bytes'] / 2**20:.3f} MiB"
        )
        machine_extra = (
            f"|input_prep_s={result['input_seconds']:.6f}"
            f"|materialized_output_bytes={result['output_bytes']}"
        )
    print(
        f"COMPONENT {result['name']}: {median_rate:,.0f} env-step "
        "equivalents/s; "
        f"compile={result['compile_seconds']:.3f}s; "
        f"first={result['warmup_seconds']:.3f}s{extra}"
    )
    print(
        "RESULT|kind=component"
        f"|name={result['name']}"
        f"|batch={result['batch_size']}"
        f"|length={result['rollout_length']}"
        f"|compile_s={result['compile_seconds']:.6f}"
        f"|first_s={result['warmup_seconds']:.6f}"
        f"|env_steps_s={median_rate:.6f}"
        f"|peak_bytes={result['peak_bytes_in_use']}"
        f"{machine_extra}"
    )


def describe(args, workload):
    try:
        import jaxlib

        jaxlib_version = jaxlib.__version__
    except (ImportError, AttributeError):
        jaxlib_version = "unknown"
    devices = "; ".join(
        f"id={device.id}, platform={device.platform}, "
        f"kind={getattr(device, 'device_kind', 'unknown')}"
        for device in jax.devices()
    )
    print("=" * 80)
    print("Stage 5 full batched rollout collector benchmark")
    print("=" * 80)
    print(f"timestamp_utc: {datetime.now(timezone.utc).isoformat()}")
    print(f"command: {shlex.join(sys.argv)}")
    print(f"jax/jaxlib: {jax.__version__}/{jaxlib_version}")
    print(f"backend: {jax.default_backend()}")
    print(f"devices: {devices}")
    print(f"setup/map generation: {workload['setup_seconds']:.3f} s")
    print(f"pool_size: {workload['pool_size']:,}")
    print(
        "versions: "
        f"collector={R.COLLECTOR_STATE_VERSION}, wire={W.WIRE_ABI_VERSION}, "
        f"memory={M.MEMORY_ABI_VERSION}, actor={N.WEIGHT_ABI_VERSION}, "
        f"critic={C.CRITIC_MODEL_VERSION}"
    )
    print(f"distance_horizon: {F.DISTANCE_HORIZON} (frozen)")
    if args.desynchronized:
        print(
            "method: full results materialize canonical state/wire/memory histories; "
            "every timed call starts from the same desynchronized injected carry"
        )
        print(
            "desync method: competition maps/rules are unchanged except truncation "
            f"horizon {workload['competition_truncation']} -> {args.desync_horizon}; "
            f"exposed lane fraction={args.desync_truncation_fraction:.2%}; "
            "compile and first execution are excluded"
        )
    else:
        print(
            "method: full results materialize canonical state/wire/memory histories; "
            "timed calls chain final carries; compile and first execution are excluded"
        )
    if args.components:
        print(
            "component method: broad scans are fused path ablations; "
            "actor_network_forward and critic_network_forward use prebuilt "
            "inputs and materialize public model outputs, with input prep excluded"
        )
    print(
        "allocator note: peak_bytes is the process high-water mark and is not "
        "reset between configurations"
    )


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.platform is not None:
        jax.config.update("jax_platform_name", args.platform)
    load_training_stack()
    workload = prepare(args)
    describe(args, workload)

    full_results = []
    if not args.skip_sweep:
        configs = sorted(
            set(itertools.product(args.batch_sizes, args.rollout_lengths)),
            key=lambda pair: (pair[0] * pair[1], pair[0], pair[1]),
        )
        for batch_size, rollout_length in configs:
            try:
                result = measure_full(
                    args, workload, batch_size, rollout_length
                )
            except Exception as error:  # noqa: BLE001
                if not is_memory_failure(error):
                    raise
                logical = (
                    29_783 * batch_size * rollout_length
                )
                print(
                    "SKIP|kind=full"
                    f"|batch={batch_size}|length={rollout_length}"
                    f"|logical_bytes_21={logical}"
                    f"|reason=memory|error={type(error).__name__}:{error}"
                )
            else:
                print_full(result)
                full_results.append(result)
            finally:
                release_compilation_cache()

    if args.components:
        component_results = {}
        for name in ("environment", "distances", "features", "actor", "critic"):
            result = measure_component(args, workload, name)
            print_component(result)
            component_results[name] = result
            release_compilation_cache()
        for name in ("actor_network_forward", "critic_network_forward"):
            result = measure_network_component(args, workload, name)
            print_component(result)
            component_results[name] = result
            release_compilation_cache()

        full_match = next(
            (
                result
                for result in full_results
                if result["batch_size"] == args.component_batch_size
                and result["rollout_length"] == args.component_rollout_length
            ),
            None,
        )
        if full_match is not None:
            rates = {
                name: statistics.median(result["rates"])
                for name, result in component_results.items()
            }
            full_rate = statistics.median(full_match["rates"])
            actor_path_seconds = max(
                0.0, 1.0 / rates["actor"] - 1.0 / rates["features"]
            )
            critic_path_seconds = max(
                0.0,
                1.0 / rates["critic"] - 1.0 / rates["environment"],
            )
            actor_network_seconds = 1.0 / rates["actor_network_forward"]
            critic_network_seconds = 1.0 / rates["critic_network_forward"]
            full_seconds = 1.0 / full_rate
            print(
                "ESTIMATE|reference_batch="
                f"{args.component_batch_size}"
                f"|reference_length={args.component_rollout_length}"
                "|actor_policy_path_marginal_share_estimate="
                f"{actor_path_seconds / full_seconds:.6f}"
                "|critic_path_over_env_marginal_share_estimate="
                f"{critic_path_seconds / full_seconds:.6f}"
                "|actor_network_inference_share_estimate="
                f"{actor_network_seconds / full_seconds:.6f}"
                "|critic_network_inference_share_estimate="
                f"{critic_network_seconds / full_seconds:.6f}"
                f"|distance_rate={rates['distances']:.6f}"
            )

    if not full_results and not args.components:
        raise RuntimeError("every requested full collector configuration failed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
