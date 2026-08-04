#!/usr/bin/env python3
"""Benchmark the production Stage 6 collect-and-PPO-update loop.

Compilation and one first execution of each executable are measured separately
and excluded from the steady-state samples.  Every steady sample collects one
real competition rollout, then updates the actor and critic from that exact
chunk.  Collector carries, learner parameters, optimizer state, and RNG state
advance between samples just as they do in a training loop.

The default 64x8 shape is deliberately modest while still covering all 16
competition board dimensions and producing 1,024 two-seat PPO samples.  The
frozen Stage 5 collector shape is available with::

    python scripts/stage6_benchmark.py \
        --batch-size 1024 --rollout-length 64

Increase ``--num-minibatches`` if the resulting learner minibatch is too large
for the target accelerator.  The report written to stdout is strict JSON;
progress messages go to stderr.

Pass ``--stage7-curriculum`` to benchmark the enabled initial Stage 7
curriculum.  That path supplies the dynamic runtime as a fifth compiled
collector argument, so XLA cannot specialize away opening assignment or PBRS
work as it can for the four-argument Stage 6 compatibility surface.
"""
from __future__ import annotations

import argparse
import json
import math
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
import jax.random as jrandom  # noqa: E402


# Import the training stack only after ``--platform`` has been applied.  Some
# training modules construct JAX constants at import time.
C = CU = L = N = R = None

DEFAULT_BATCH_SIZE = 64
DEFAULT_ROLLOUT_LENGTH = 8
DEFAULT_NUM_MINIBATCHES = 8
DEFAULT_NUM_EPOCHS = 4
DEFAULT_SAMPLES = 3
DEFAULT_SEED = 20260803


def load_training_stack() -> None:
    global C, CU, L, N, R

    from training import collector, critic, curriculum, learner, network

    C = critic
    CU = curriculum
    L = learner
    N = network
    R = collector


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return parsed


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--platform",
        choices=("cpu", "gpu", "tpu"),
        help="force a JAX platform before the training stack is imported",
    )
    parser.add_argument(
        "--batch-size", type=positive_int, default=DEFAULT_BATCH_SIZE
    )
    parser.add_argument(
        "--rollout-length", type=positive_int, default=DEFAULT_ROLLOUT_LENGTH
    )
    parser.add_argument(
        "--num-minibatches",
        "--minibatches",
        dest="num_minibatches",
        type=positive_int,
        default=DEFAULT_NUM_MINIBATCHES,
    )
    parser.add_argument(
        "--num-epochs",
        "--epochs",
        dest="num_epochs",
        type=positive_int,
        default=DEFAULT_NUM_EPOCHS,
    )
    parser.add_argument("--samples", type=positive_int, default=DEFAULT_SAMPLES)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--compute-dtype",
        choices=("float32", "bfloat16"),
        default="bfloat16",
    )
    parser.add_argument(
        "--stage7-curriculum",
        action="store_true",
        help=(
            "enable the initial Stage 7 opening/PBRS runtime instead of the "
            "Stage 6 disabled compatibility runtime"
        ),
    )
    return parser.parse_args(argv)


def block_until_ready(tree):
    return jax.block_until_ready(tree)


def allocator_stats() -> dict[str, int | None]:
    """Return allocator counters, preserving unavailable values as ``None``."""
    stats = jax.devices()[0].memory_stats()
    names = (
        "bytes_in_use",
        "peak_bytes_in_use",
        "bytes_reserved",
        "peak_bytes_reserved",
        "bytes_limit",
    )
    if not stats:
        return {name: None for name in names}
    return {
        name: int(stats[name]) if stats.get(name) is not None else None
        for name in names
    }


def _compile_executable(function, arguments):
    start = time.perf_counter()
    executable = function.lower(*arguments).compile()
    return executable, time.perf_counter() - start


def _diagnostics_to_host(diagnostics) -> tuple[dict[str, float | None], bool]:
    values = {}
    all_finite = True
    for name, value in zip(diagnostics._fields, diagnostics):
        scalar = float(np.asarray(jax.device_get(value)))
        finite = math.isfinite(scalar)
        all_finite = all_finite and finite
        # ``allow_nan=False`` below guarantees standards-compliant JSON even
        # when this diagnostic is reporting a failed numerical run.
        values[name] = scalar if finite else None
    return values, all_finite


def _runtime_description() -> dict:
    try:
        import jaxlib

        jaxlib_version = jaxlib.__version__
    except (AttributeError, ImportError):
        jaxlib_version = "unknown"
    devices = [
        {
            "id": device.id,
            "platform": device.platform,
            "kind": getattr(device, "device_kind", "unknown"),
        }
        for device in jax.devices()
    ]
    return {
        "backend": jax.default_backend(),
        "jax_version": jax.__version__,
        "jaxlib_version": jaxlib_version,
        "devices": devices,
    }


def _validate_shape(args) -> int:
    dimension_count = len(R.COMPETITION_DIMENSIONS)
    if args.batch_size < dimension_count or args.batch_size % dimension_count:
        raise ValueError(
            "batch size must be at least 16 and divisible by the 16 "
            "competition H/W pairs"
        )
    ppo_samples = args.batch_size * args.rollout_length * R.NUM_PLAYERS
    if ppo_samples % args.num_minibatches:
        raise ValueError(
            f"{ppo_samples} two-seat PPO samples must divide evenly into "
            f"{args.num_minibatches} minibatches"
        )
    return ppo_samples


def _prepare(args):
    ppo_samples = _validate_shape(args)
    setup_start = time.perf_counter()
    (
        pool_key,
        actor_key,
        critic_key,
        collector_key,
        learner_key,
    ) = jrandom.split(jrandom.PRNGKey(args.seed), 5)
    env, pool = R.create_competition_pool(pool_key, args.batch_size)
    actor_params = N.init_actor(actor_key)
    critic_params = C.init_critic(critic_key)
    learner_state = L.init_learner_state(
        actor_params, critic_params, learner_key
    )
    config = L.PPOConfig(
        num_epochs=args.num_epochs,
        num_minibatches=args.num_minibatches,
        rollout_length=args.rollout_length,
        compute_dtype=args.compute_dtype,
    )
    curriculum_config = (
        CU.OpeningCurriculumConfig() if args.stage7_curriculum else None
    )
    runtime = CU.runtime_for_environment_steps(
        curriculum_config, 0, config.gamma
    )
    collector_state = R.initialize_from_pool(
        pool,
        collector_key,
        num_envs=args.batch_size,
        curriculum_config=curriculum_config,
        runtime=runtime,
        full_horizon=env.truncation,
    )
    collect = R.make_rollout_chunk(
        env,
        config.rollout_length,
        policy_apply=L.make_policy_apply(config),
        critic_apply=L.make_critic_apply(config),
        truncation_bootstrap_capacity=config.truncation_bootstrap_capacity,
        curriculum_config=curriculum_config,
    )
    update = L.make_ppo_update(config)
    block_until_ready((pool, learner_state, collector_state))
    return {
        "config": config,
        "env": env,
        "pool": pool,
        "learner_state": learner_state,
        "collector_state": collector_state,
        "collect": collect,
        "update": update,
        "curriculum_config": curriculum_config,
        "curriculum_runtime": runtime,
        "ppo_samples": ppo_samples,
        "setup_seconds": time.perf_counter() - setup_start,
    }


def _compile_and_warm(workload):
    collector_arguments = (
        workload["learner_state"].actor_params,
        workload["learner_state"].critic_params,
        workload["collector_state"],
        workload["pool"],
    )
    if workload["curriculum_config"] is not None:
        collector_arguments += (workload["curriculum_runtime"],)
    collector_executable, collector_compile_seconds = _compile_executable(
        workload["collect"], collector_arguments
    )

    start = time.perf_counter()
    warm_chunk = collector_executable(*collector_arguments)
    block_until_ready(warm_chunk)
    collector_first_execution_seconds = time.perf_counter() - start

    learner_arguments = (workload["learner_state"], warm_chunk)
    learner_executable, learner_compile_seconds = _compile_executable(
        workload["update"], learner_arguments
    )
    start = time.perf_counter()
    warm_learner_state, warm_diagnostics = learner_executable(
        *learner_arguments
    )
    block_until_ready((warm_learner_state, warm_diagnostics))
    learner_first_execution_seconds = time.perf_counter() - start

    del warm_chunk, warm_learner_state, warm_diagnostics
    return {
        "collector_executable": collector_executable,
        "learner_executable": learner_executable,
        "collector_compile_seconds": collector_compile_seconds,
        "learner_compile_seconds": learner_compile_seconds,
        "collector_first_execution_seconds": (
            collector_first_execution_seconds
        ),
        "learner_first_execution_seconds": learner_first_execution_seconds,
    }


def _median_rate(environment_steps: int, seconds: list[float]) -> float:
    return environment_steps / statistics.median(seconds)


def run_benchmark(args) -> dict:
    """Run the benchmark and return its JSON-serializable report."""
    workload = _prepare(args)
    print(
        "Compiling collector and learner (excluded from steady timing)...",
        file=sys.stderr,
        flush=True,
    )
    compiled = _compile_and_warm(workload)
    print(
        f"Running {args.samples} steady collect+update samples...",
        file=sys.stderr,
        flush=True,
    )

    collector_state = workload["collector_state"]
    learner_state = workload["learner_state"]
    environment_steps = args.batch_size * args.rollout_length
    collector_seconds = []
    learner_seconds = []
    train_loop_seconds = []
    samples = []
    every_diagnostic_finite = True
    collector_runtime_arguments = (
        (workload["curriculum_runtime"],)
        if workload["curriculum_config"] is not None
        else ()
    )

    for sample_index in range(args.samples):
        loop_start = time.perf_counter()
        start = time.perf_counter()
        chunk = compiled["collector_executable"](
            learner_state.actor_params,
            learner_state.critic_params,
            collector_state,
            workload["pool"],
            *collector_runtime_arguments,
        )
        block_until_ready(chunk)
        collect_elapsed = time.perf_counter() - start

        start = time.perf_counter()
        next_learner_state, diagnostics = compiled["learner_executable"](
            learner_state, chunk
        )
        block_until_ready((next_learner_state, diagnostics))
        learn_elapsed = time.perf_counter() - start
        loop_elapsed = time.perf_counter() - loop_start

        diagnostic_values, diagnostics_finite = _diagnostics_to_host(
            diagnostics
        )
        every_diagnostic_finite &= diagnostics_finite
        collector_seconds.append(collect_elapsed)
        learner_seconds.append(learn_elapsed)
        train_loop_seconds.append(loop_elapsed)
        samples.append(
            {
                "index": sample_index,
                "collector_seconds": collect_elapsed,
                "collector_env_steps_per_second": (
                    environment_steps / collect_elapsed
                ),
                "learner_update_seconds": learn_elapsed,
                "learner_rollout_equivalent_env_steps_per_second": (
                    environment_steps / learn_elapsed
                ),
                "total_train_loop_seconds": loop_elapsed,
                "total_train_loop_env_steps_per_second": (
                    environment_steps / loop_elapsed
                ),
                "diagnostics": diagnostic_values,
                "diagnostics_all_finite": diagnostics_finite,
            }
        )
        collector_state = chunk.final_state
        learner_state = next_learner_state
        del chunk, next_learner_state, diagnostics

    collector_rate = _median_rate(environment_steps, collector_seconds)
    median_learner_seconds = statistics.median(learner_seconds)
    learner_rate = environment_steps / median_learner_seconds
    total_rate = _median_rate(environment_steps, train_loop_seconds)
    allocator = allocator_stats()
    timing_values = collector_seconds + learner_seconds + train_loop_seconds
    timings_finite = all(
        math.isfinite(value) and value > 0.0 for value in timing_values
    )
    all_finite = every_diagnostic_finite and timings_finite

    runtime = _runtime_description()
    report = {
        "benchmark": (
            "stage7_production_collect_ppo_update"
            if args.stage7_curriculum
            else "stage6_production_collect_ppo_update"
        ),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "command": shlex.join(sys.argv),
        "runtime": runtime,
        "configuration": {
            "platform": runtime["backend"],
            "batch_size": args.batch_size,
            "rollout_length": args.rollout_length,
            "environment_steps_per_rollout": environment_steps,
            "two_seat_ppo_samples": workload["ppo_samples"],
            "minibatch_size": (
                workload["ppo_samples"] // args.num_minibatches
            ),
            "num_minibatches": args.num_minibatches,
            "num_epochs": args.num_epochs,
            "gradient_steps_per_update": (
                args.num_minibatches * args.num_epochs
            ),
            "samples": args.samples,
            "seed": args.seed,
            "compute_dtype": args.compute_dtype,
            "competition_pool_size": args.batch_size,
            "competition_dimension_count": len(R.COMPETITION_DIMENSIONS),
            "curriculum_mode": (
                "stage7_initial" if args.stage7_curriculum else "disabled"
            ),
            "curriculum_runtime": {
                name: float(np.asarray(jax.device_get(value)))
                for name, value in zip(
                    CU.CurriculumRuntime._fields,
                    workload["curriculum_runtime"],
                )
            },
            "curriculum_config": (
                workload["curriculum_config"].to_dict()
                if workload["curriculum_config"] is not None
                else None
            ),
            "ppo_config": workload["config"].to_dict(),
        },
        "versions": {
            "curriculum": CU.CURRICULUM_VERSION,
            "collector_state": R.COLLECTOR_STATE_VERSION,
            "learner_state": L.LEARNER_STATE_VERSION,
            "optimizer_state": L.OPTIMIZER_STATE_VERSION,
            "ppo_objective": L.PPO_OBJECTIVE_VERSION,
            "mixed_precision_policy": L.MIXED_PRECISION_POLICY_VERSION,
            "actor_weight": N.WEIGHT_ABI_VERSION,
            "critic_model": C.CRITIC_MODEL_VERSION,
        },
        "setup_seconds": workload["setup_seconds"],
        "compilation": {
            "collector_seconds": compiled["collector_compile_seconds"],
            "learner_seconds": compiled["learner_compile_seconds"],
            "total_seconds": (
                compiled["collector_compile_seconds"]
                + compiled["learner_compile_seconds"]
            ),
            "collector_first_execution_seconds": compiled[
                "collector_first_execution_seconds"
            ],
            "learner_first_execution_seconds": compiled[
                "learner_first_execution_seconds"
            ],
            "excluded_from_steady_measurements": True,
        },
        "collector_env_steps_per_second": collector_rate,
        "learner_update_seconds": median_learner_seconds,
        "learner_rollout_equivalent_env_steps_per_second": learner_rate,
        "total_train_loop_env_steps_per_second": total_rate,
        "allocator_peak_bytes": allocator["peak_bytes_in_use"],
        "allocator": allocator,
        "diagnostics": {
            "all_samples_finite": every_diagnostic_finite,
            "last": samples[-1]["diagnostics"],
        },
        "all_finite": all_finite,
        "steady_state": {
            "collector_median_seconds": statistics.median(
                collector_seconds
            ),
            "learner_median_update_seconds": median_learner_seconds,
            "total_train_loop_median_seconds": statistics.median(
                train_loop_seconds
            ),
            "samples": samples,
        },
        "allocator_note": (
            "Allocator peaks are process high-water marks and include setup, "
            "compilation, first executions, and steady samples. Null means "
            "the backend did not expose that counter."
        ),
    }
    return report


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.platform is not None:
        jax.config.update("jax_platform_name", args.platform)
    load_training_stack()
    report = run_benchmark(args)
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    return 0 if report["all_finite"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
