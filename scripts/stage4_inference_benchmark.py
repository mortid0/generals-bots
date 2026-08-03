#!/usr/bin/env python3
"""Measure isolated two-seat actor and centralized-critic inference cost.

The benchmark builds one competition pool, observes both seats, and constructs
the actor and critic inputs once.  Timed actor and critic kernels therefore do
only their respective model forwards over the same number of seat evaluations.
An optional fused measurement includes privileged critic feature construction
as well as the critic forward, approximating the work a Stage 5 collector must
add when it records values.

Compilation and one explicit warmup call are timed separately and excluded
from all steady-state measurements.  Every measured invocation is blocked on
its complete output tree.  This is a bounded component benchmark, not an
end-to-end collector throughput claim.
"""
from __future__ import annotations

import argparse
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

# Import the training stack only after ``--platform`` is applied.  Several
# modules define JAX constants at import time and can otherwise initialize a
# backend before the requested platform is selected.
game = GeneralsEnv = C = CF = F = M = N = W = None

DEFAULT_BATCH_SIZE = 1024
SEAT_VALUES = (0, 1)


def load_training_stack() -> None:
    global game, GeneralsEnv, C, CF, F, M, N, W

    from generals.core import game as game_module
    from generals.core.env import GeneralsEnv as env_class
    from training import critic, critic_features, features, memory, network, wire

    game = game_module
    GeneralsEnv = env_class
    C = critic
    CF = critic_features
    F = features
    M = memory
    N = network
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
        "--batch-size",
        type=positive_int,
        default=DEFAULT_BATCH_SIZE,
        help=(
            "parallel competition states (default: 1024); every state is "
            "evaluated from both learner seats"
        ),
    )
    parser.add_argument("--samples", type=positive_int, default=5)
    parser.add_argument(
        "--min-sample-seconds",
        type=positive_float,
        default=0.25,
        help="minimum synchronized wall time accumulated per sample",
    )
    parser.add_argument("--seed", type=int, default=20260803)
    parser.add_argument(
        "--include-fused",
        action="store_true",
        help="also time critic feature construction fused with its forward",
    )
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


def parameter_count(params) -> int:
    return sum(int(value.size) for value in jax.tree.leaves(params))


def _observe_both(states):
    def one_state(state):
        observation0 = game.get_observation(state, 0)
        observation1 = game.get_observation(state, 1)
        return jax.tree.map(
            lambda left, right: jnp.stack([left, right]),
            observation0,
            observation1,
        )

    return jax.vmap(one_state)(states)


def _stack_observed_pair(frames, memories):
    frame0 = jax.tree.map(lambda value: value[0], frames)
    frame1 = jax.tree.map(lambda value: value[1], frames)
    memory0 = jax.tree.map(lambda value: value[0], memories)
    memory1 = jax.tree.map(lambda value: value[1], memories)
    return CF.stack_observed_memories(frame0, memory0, frame1, memory1)


def _actor_pair_inputs(frames, memories, grid_dims):
    seats = jnp.asarray(SEAT_VALUES, dtype=jnp.int32)
    return jax.vmap(
        lambda frame, memory, seat: F.actor_inputs(
            frame,
            memory,
            seat=seat,
            grid_dims=grid_dims,
        )
    )(frames, memories, seats)


def _critic_pair_inputs(state, observed_memories):
    seats = jnp.asarray(SEAT_VALUES, dtype=jnp.int32)
    return jax.vmap(
        lambda seat: CF.critic_inputs(state, observed_memories, seat)
    )(seats)


def _actor_pair_forward(params, inputs):
    return jax.vmap(N.actor_forward, in_axes=(None, 0))(params, inputs)


def _critic_pair_forward(params, inputs):
    return jax.vmap(C.critic_forward, in_axes=(None, 0))(params, inputs)


def actor_batch_forward(params, inputs):
    return jax.vmap(_actor_pair_forward, in_axes=(None, 0))(params, inputs)


def critic_batch_forward(params, inputs):
    return jax.vmap(_critic_pair_forward, in_axes=(None, 0))(params, inputs)


def fused_critic_batch_forward(params, states, observed_memories):
    def one_state(state, observed):
        inputs = _critic_pair_inputs(state, observed)
        return _critic_pair_forward(params, inputs)

    return jax.vmap(one_state)(states, observed_memories)


def prepare_workload(batch_size: int, seed: int):
    if batch_size % 16:
        raise ValueError(
            "--batch-size must be divisible by the competition pool's 16 "
            "height/width combinations"
        )

    setup_start = time.perf_counter()
    env = GeneralsEnv(mode="competition", pool_size=batch_size)
    states, _ = env.reset(jrandom.PRNGKey(seed))
    actual_batch = int(states.armies.shape[0])
    if actual_batch != batch_size:
        raise RuntimeError(
            f"requested {batch_size} states, generated {actual_batch}"
        )

    observations = jax.jit(_observe_both)(states)
    frames = W.encode_wire(observations)
    memories = M.init_from_frame(frames)
    observed_memories = jax.jit(jax.vmap(_stack_observed_pair))(
        frames, memories
    )
    actor_inputs = jax.jit(jax.vmap(_actor_pair_inputs))(
        frames, memories, states.grid_dims
    )
    critic_inputs = jax.jit(jax.vmap(_critic_pair_inputs))(
        states, observed_memories
    )
    actor_params = N.init_actor(jrandom.PRNGKey(seed + 1))
    critic_params = C.init_critic(jrandom.PRNGKey(seed + 2))
    block_until_ready(
        (
            states,
            observed_memories,
            actor_inputs,
            critic_inputs,
            actor_params,
            critic_params,
        )
    )
    setup_seconds = time.perf_counter() - setup_start
    return {
        "states": states,
        "observed_memories": observed_memories,
        "actor_inputs": actor_inputs,
        "critic_inputs": critic_inputs,
        "actor_params": actor_params,
        "critic_params": critic_params,
        "setup_seconds": setup_seconds,
    }


def compile_and_warm(name, function, arguments):
    compile_start = time.perf_counter()
    executable = jax.jit(function).lower(*arguments).compile()
    compile_seconds = time.perf_counter() - compile_start

    warmup_start = time.perf_counter()
    block_until_ready(executable(*arguments))
    warmup_seconds = time.perf_counter() - warmup_start
    return {
        "name": name,
        "executable": executable,
        "arguments": arguments,
        "compile_seconds": compile_seconds,
        "warmup_seconds": warmup_seconds,
        "sample_seconds": [],
        "repetitions": [],
    }


def measure_one(benchmark, minimum_seconds: float) -> None:
    start = time.perf_counter()
    repetitions = 0
    while True:
        output = benchmark["executable"](*benchmark["arguments"])
        block_until_ready(output)
        repetitions += 1
        elapsed = time.perf_counter() - start
        if elapsed >= minimum_seconds:
            break
    benchmark["sample_seconds"].append(elapsed)
    benchmark["repetitions"].append(repetitions)


def sample_benchmarks(benchmarks, samples: int, minimum_seconds: float) -> None:
    # Reverse alternate samples so one model does not systematically inherit
    # the same cache/temperature position in every comparison.
    for sample_index in range(samples):
        ordered = benchmarks if sample_index % 2 == 0 else reversed(benchmarks)
        for benchmark in ordered:
            measure_one(benchmark, minimum_seconds)


def summarize(benchmark, evaluations_per_run: int):
    per_run_seconds = [
        elapsed / repetitions
        for elapsed, repetitions in zip(
            benchmark["sample_seconds"], benchmark["repetitions"]
        )
    ]
    evaluations_per_second = [
        evaluations_per_run / value for value in per_run_seconds
    ]
    return {
        "median_seconds": statistics.median(per_run_seconds),
        "minimum_seconds": min(per_run_seconds),
        "maximum_seconds": max(per_run_seconds),
        "median_evaluations_per_second": statistics.median(
            evaluations_per_second
        ),
        "minimum_evaluations_per_second": min(evaluations_per_second),
        "maximum_evaluations_per_second": max(evaluations_per_second),
    }


def print_runtime(args, workload) -> None:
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
    print("Stage 4 isolated two-seat actor/critic inference benchmark")
    print("=" * 80)
    print(f"timestamp_utc: {datetime.now(timezone.utc).isoformat()}")
    print(f"command: {shlex.join(sys.argv)}")
    print(f"jax: {jax.__version__}")
    print(f"jaxlib: {jaxlib_version}")
    print(f"backend: {jax.default_backend()}")
    print(f"devices: {devices}")
    print(f"actor_weight_abi_version: {N.WEIGHT_ABI_VERSION}")
    print(f"critic_model_version: {C.CRITIC_MODEL_VERSION}")
    print(f"actor_parameters: {parameter_count(workload['actor_params']):,}")
    print(f"critic_parameters: {parameter_count(workload['critic_params']):,}")
    print(f"setup/input construction: {workload['setup_seconds']:.3f} s")
    print(
        "method: one competition pool with both learner seats; actor and "
        "critic use prebuilt inputs, while --include-fused additionally "
        "measures privileged feature construction plus critic forward; "
        "compile and explicit warmup are reported separately and excluded"
    )
    print(
        f"benchmark: batch_states={args.batch_size}, "
        f"seat_evaluations_per_run={2 * args.batch_size}, "
        f"samples={args.samples}, "
        f"min_sample_seconds={args.min_sample_seconds}, seed={args.seed}"
    )


def print_benchmark(benchmark, summary) -> None:
    name = benchmark["name"]
    print(name)
    print(f"  lower + compile: {benchmark['compile_seconds']:.3f} s")
    print(f"  explicit warmup: {benchmark['warmup_seconds']:.3f} s")
    print(
        f"  median batch: {1e3 * summary['median_seconds']:.3f} ms "
        f"({1e3 * summary['minimum_seconds']:.3f}-"
        f"{1e3 * summary['maximum_seconds']:.3f})"
    )
    print(
        "  median seat evaluations/s: "
        f"{summary['median_evaluations_per_second']:,.0f} "
        f"({summary['minimum_evaluations_per_second']:,.0f}-"
        f"{summary['maximum_evaluations_per_second']:,.0f})"
    )
    print(
        "  samples: seconds="
        + ",".join(f"{value:.6f}" for value in benchmark["sample_seconds"])
        + "; repetitions="
        + ",".join(str(value) for value in benchmark["repetitions"])
    )


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.platform is not None:
        jax.config.update("jax_platform_name", args.platform)
    load_training_stack()

    workload = prepare_workload(args.batch_size, args.seed)
    benchmarks = [
        compile_and_warm(
            "actor_forward",
            actor_batch_forward,
            (workload["actor_params"], workload["actor_inputs"]),
        ),
        compile_and_warm(
            "critic_forward",
            critic_batch_forward,
            (workload["critic_params"], workload["critic_inputs"]),
        ),
    ]
    if args.include_fused:
        benchmarks.append(
            compile_and_warm(
                "critic_features_plus_forward",
                fused_critic_batch_forward,
                (
                    workload["critic_params"],
                    workload["states"],
                    workload["observed_memories"],
                ),
            )
        )

    sample_benchmarks(benchmarks, args.samples, args.min_sample_seconds)
    evaluations_per_run = 2 * args.batch_size
    summaries = {
        benchmark["name"]: summarize(benchmark, evaluations_per_run)
        for benchmark in benchmarks
    }

    print_runtime(args, workload)
    for benchmark in benchmarks:
        print_benchmark(benchmark, summaries[benchmark["name"]])

    actor_seconds = summaries["actor_forward"]["median_seconds"]
    critic_seconds = summaries["critic_forward"]["median_seconds"]
    critic_actor_ratio = critic_seconds / actor_seconds
    print(f"critic/actor median batch-time ratio: {critic_actor_ratio:.4f}x")

    fields = [
        "RESULT",
        f"batch_states={args.batch_size}",
        f"seat_evaluations={evaluations_per_run}",
        f"actor_compile_s={benchmarks[0]['compile_seconds']:.6f}",
        f"actor_median_ms={1e3 * actor_seconds:.6f}",
        "actor_evaluations_s="
        f"{summaries['actor_forward']['median_evaluations_per_second']:.6f}",
        f"critic_compile_s={benchmarks[1]['compile_seconds']:.6f}",
        f"critic_median_ms={1e3 * critic_seconds:.6f}",
        "critic_evaluations_s="
        f"{summaries['critic_forward']['median_evaluations_per_second']:.6f}",
        f"critic_actor_time_ratio={critic_actor_ratio:.6f}",
        f"seed={args.seed}",
        f"backend={jax.default_backend()}",
    ]
    if args.include_fused:
        fused = summaries["critic_features_plus_forward"]
        fused_ratio = fused["median_seconds"] / actor_seconds
        print(
            "fused critic/actor median batch-time ratio: "
            f"{fused_ratio:.4f}x"
        )
        fields.extend(
            [
                f"fused_compile_s={benchmarks[2]['compile_seconds']:.6f}",
                f"fused_median_ms={1e3 * fused['median_seconds']:.6f}",
                "fused_evaluations_s="
                f"{fused['median_evaluations_per_second']:.6f}",
                f"fused_actor_time_ratio={fused_ratio:.6f}",
            ]
        )
    print("|".join(fields))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
