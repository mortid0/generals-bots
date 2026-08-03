#!/usr/bin/env python3
"""Benchmark both V1 actors inside a competition environment rollout.

This is deliberately a bounded Stage 3 measurement harness, not the reusable
collector planned for Stage 5. Every measured environment turn performs, for
both seats, wire encoding, memory maintenance, Stage 2 preprocessing, actor
inference, policy construction, greedy action selection, and environment
stepping. Selected actions drive the next state, preventing actor work from
being dead-code eliminated.
"""
from __future__ import annotations

import argparse
import gc
import shlex
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import jax.random as jrandom  # noqa: E402

# Loaded only after ``--platform`` is applied. Some training modules create
# JAX constants during import, which may otherwise initialize the wrong backend.
game = GeneralsEnv = F = M = N = P = W = None

DEFAULT_BATCH_SIZES = (512, 1024, 2048, 4096, 8192)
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


def load_actor_stack() -> None:
    global game, GeneralsEnv, F, M, N, P, W

    from generals.core import game as game_module
    from generals.core.env import GeneralsEnv as env_class
    from training import features, memory, network, policy, wire

    game = game_module
    GeneralsEnv = env_class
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


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--batch-sizes",
        nargs="+",
        type=positive_int,
        default=list(DEFAULT_BATCH_SIZES),
        metavar="N",
    )
    parser.add_argument("--scan-length", type=positive_int, default=32)
    parser.add_argument("--samples", type=positive_int, default=3)
    parser.add_argument("--min-sample-seconds", type=positive_float, default=0.5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--platform",
        choices=("cpu", "gpu", "tpu"),
        help="force a JAX platform before the first device is initialized",
    )
    return parser.parse_args(argv)


def block_until_ready(tree):
    return jax.tree.map(
        lambda value: (
            value.block_until_ready()
            if hasattr(value, "block_until_ready")
            else value
        ),
        tree,
    )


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


def _observe_both(states):
    def one_state(state):
        player0 = game.get_observation(state, 0)
        player1 = game.get_observation(state, 1)
        return jax.tree.map(
            lambda left, right: jnp.stack([left, right]),
            player0,
            player1,
        )

    return jax.vmap(one_state)(states)


def _act_one(params, wire_frame, memory, seat, grid_dims):
    inputs = F.actor_inputs(
        wire_frame,
        memory,
        seat=seat,
        grid_dims=grid_dims,
    )
    output = N.actor_forward(params, inputs)
    distribution = P.make_dist(
        output, inputs.move_mask8, inputs.build_mask
    )
    return P.greedy(distribution)


def _act_game(params, frames, memories, grid_dims):
    seats = jnp.asarray([0, 1], dtype=jnp.int32)
    player_dims = jnp.broadcast_to(grid_dims[None, :], (2, 2))
    return jax.vmap(_act_one, in_axes=(None, 0, 0, 0, 0))(
        params,
        frames,
        memories,
        seats,
        player_dims,
    )


def make_rollout(env: GeneralsEnv, scan_length: int):
    """Build one fixed-length, full two-player rollout function."""

    def rollout(params, state, frames, memories, pool):
        def step(carry, _):
            current_state, current_frames, current_memories = carry
            actions = jax.vmap(
                _act_game, in_axes=(None, 0, 0, 0)
            )(
                params,
                current_frames,
                current_memories,
                current_state.grid_dims,
            )
            timestep, next_state = jax.vmap(
                env.step, in_axes=(0, 0, None)
            )(current_state, actions, pool)
            next_frames = W.encode_wire(timestep.observation)
            fresh_memories = M.init_from_frame(next_frames)
            reset = timestep.terminated | timestep.truncated
            reset_both = jnp.broadcast_to(
                reset[:, None], reset.shape + (2,)
            )
            next_memories = M.reset_or_update(
                fresh_memories,
                current_memories,
                next_frames,
                reset_both,
            )
            next_carry = (next_state, next_frames, next_memories)
            # Materialize actions and terminal flags as scan output in addition
            # to their causal effect on the next state.
            history = (actions, timestep.terminated, timestep.truncated)
            return next_carry, history

        return jax.lax.scan(
            step,
            (state, frames, memories),
            xs=None,
            length=scan_length,
        )

    return jax.jit(rollout)


def prepare_batch(batch_size: int, seed: int):
    if batch_size % 16:
        raise ValueError(
            "competition pool batches must be divisible by the 16 H/W pairs"
        )
    env = GeneralsEnv(mode="competition", pool_size=batch_size)
    pool, _ = env.reset(jrandom.PRNGKey(seed))
    block_until_ready(pool)
    if int(pool.armies.shape[0]) != batch_size:
        raise RuntimeError(
            f"requested batch {batch_size}, generated {pool.armies.shape[0]}"
        )

    # Every generated pool member is a valid independent initial state. The
    # same pool remains available to env.step for rare scan-time auto-resets.
    next_pool_offsets = (
        jnp.arange(batch_size, dtype=jnp.int32) + jnp.int32(1)
    ) % jnp.int32(batch_size)
    state = pool._replace(pool_idx=next_pool_offsets)
    observations = jax.jit(_observe_both)(state)
    frames = W.encode_wire(observations)
    memories = M.init_from_frame(frames)
    params = N.init_actor(jrandom.PRNGKey(seed + 1))
    block_until_ready((frames, memories, params))
    return env, params, state, frames, memories, pool


def measure_batch(args, batch_size: int):
    setup_start = time.perf_counter()
    env, params, state, frames, memories, pool = prepare_batch(
        batch_size, args.seed
    )
    setup_seconds = time.perf_counter() - setup_start
    compiled_rollout = make_rollout(env, args.scan_length)

    compile_start = time.perf_counter()
    warm = compiled_rollout(params, state, frames, memories, pool)
    block_until_ready(warm)
    compile_seconds = time.perf_counter() - compile_start
    del warm

    rates = []
    sample_seconds = []
    repetitions = []
    env_steps_per_run = batch_size * args.scan_length
    for _ in range(args.samples):
        start = time.perf_counter()
        repeats = 0
        while True:
            block_until_ready(
                compiled_rollout(params, state, frames, memories, pool)
            )
            repeats += 1
            elapsed = time.perf_counter() - start
            if elapsed >= args.min_sample_seconds:
                break
        sample_seconds.append(elapsed)
        repetitions.append(repeats)
        rates.append(env_steps_per_run * repeats / elapsed)

    return {
        "batch_size": batch_size,
        "setup_seconds": setup_seconds,
        "compile_seconds": compile_seconds,
        "sample_seconds": sample_seconds,
        "repetitions": repetitions,
        "env_steps_per_second": rates,
    }


def describe_runtime(args):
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
    parameter_count = sum(
        int(value.size)
        for value in jax.tree.leaves(
            N.init_actor(jrandom.PRNGKey(args.seed + 1))
        )
    )
    print("=" * 80)
    print("Stage 3 two-player actor-in-rollout benchmark")
    print("=" * 80)
    print(f"timestamp_utc: {datetime.now(timezone.utc).isoformat()}")
    print(f"command: {shlex.join(sys.argv)}")
    print(f"jax: {jax.__version__}")
    print(f"jaxlib: {jaxlib_version}")
    print(f"backend: {jax.default_backend()}")
    print(f"devices: {devices}")
    print(f"weight_abi_version: {N.WEIGHT_ABI_VERSION}")
    print(
        f"parameters: {parameter_count:,} float32 "
        f"({4 * parameter_count / 2**20:.3f} MiB)"
    )
    print(
        "method: each environment turn includes two complete wire/memory/"
        "feature/actor/policy decisions followed by env.step; compile/warmup "
        "is reported separately and excluded from steady rates"
    )
    print(
        f"benchmark: batch_sizes={sorted(set(args.batch_sizes))}, "
        f"scan_length={args.scan_length}, samples={args.samples}, "
        f"min_sample_seconds={args.min_sample_seconds}, seed={args.seed}"
    )


def print_result(result):
    rates = result["env_steps_per_second"]
    median_rate = statistics.median(rates)
    minimum_rate = min(rates)
    maximum_rate = max(rates)
    print(f"{result['batch_size']:,} parallel games")
    print(f"  setup/map generation: {result['setup_seconds']:.3f} s")
    print(f"  compile + first rollout: {result['compile_seconds']:.3f} s")
    print(
        f"  steady environment steps/s: {median_rate:,.0f} "
        f"({minimum_rate:,.0f}-{maximum_rate:,.0f})"
    )
    print(
        f"  steady actor decisions/s: {2 * median_rate:,.0f} "
        f"({2 * minimum_rate:,.0f}-{2 * maximum_rate:,.0f})"
    )
    print(
        "  samples: seconds="
        + ",".join(f"{value:.6f}" for value in result["sample_seconds"])
        + "; repetitions="
        + ",".join(str(value) for value in result["repetitions"])
    )
    print(
        "RESULT"
        f"|batch={result['batch_size']}"
        f"|setup_s={result['setup_seconds']:.6f}"
        f"|compile_s={result['compile_seconds']:.6f}"
        f"|env_steps_s={median_rate:.6f}"
        f"|actor_decisions_s={2 * median_rate:.6f}"
        "|sample_seconds="
        f"{','.join(f'{value:.6f}' for value in result['sample_seconds'])}"
        "|sample_repetitions="
        f"{','.join(str(value) for value in result['repetitions'])}"
        f"|sample_env_steps_s={','.join(f'{rate:.6f}' for rate in rates)}"
    )


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.platform is not None:
        jax.config.update("jax_platform_name", args.platform)
    load_actor_stack()
    describe_runtime(args)

    completed = 0
    for batch_size in sorted(set(args.batch_sizes)):
        try:
            result = measure_batch(args, batch_size)
        except Exception as error:  # noqa: BLE001
            if not is_memory_failure(error):
                raise
            print(
                f"SKIP|batch={batch_size}|reason=memory|"
                f"error={type(error).__name__}:{error}"
            )
        else:
            print_result(result)
            completed += 1
        finally:
            release_compilation_cache()

    if completed == 0:
        raise RuntimeError("every requested Stage 3 benchmark batch failed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
