#!/usr/bin/env python3
"""Benchmark the production Stage 8 collect/reservoir/PPO update path.

Steady samples call :func:`scripts.stage6_train.run_update`, so wall time
includes reservoir validation and mixing, final-state Algorithm-R capture, the
compiled collector and learner, and the scalar numerical tripwire. Large
rollout logging reductions remain excluded, as between production log points.

The default discarded setup fills the reservoir to capacity by repeating
valid whole-context funnel continuations. This measures mature-run cost and
memory without requiring a long training run. Pass ``--reservoir-fill seeded``
to measure only the initial funnel. Setup, compilation, and first execution
are reported separately and excluded from steady-state rates. Stdout is strict
JSON; progress messages go to stderr.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import resource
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

from scripts import stage6_benchmark as B  # noqa: E402
from scripts import stage6_train as T  # noqa: E402
from scripts import stage8_train as S8  # noqa: E402


DEFAULT_BATCH_SIZE = B.DEFAULT_BATCH_SIZE
DEFAULT_ROLLOUT_LENGTH = B.DEFAULT_ROLLOUT_LENGTH
DEFAULT_NUM_MINIBATCHES = B.DEFAULT_NUM_MINIBATCHES
DEFAULT_NUM_EPOCHS = B.DEFAULT_NUM_EPOCHS
DEFAULT_SAMPLES = B.DEFAULT_SAMPLES
DEFAULT_SEED = B.DEFAULT_SEED


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--platform",
        choices=("cpu", "gpu", "tpu"),
        help="force a JAX platform before the training stack is imported",
    )
    parser.add_argument(
        "--batch-size", type=B.positive_int, default=DEFAULT_BATCH_SIZE
    )
    parser.add_argument(
        "--rollout-length", type=B.positive_int, default=DEFAULT_ROLLOUT_LENGTH
    )
    parser.add_argument(
        "--num-minibatches",
        "--minibatches",
        dest="num_minibatches",
        type=B.positive_int,
        default=DEFAULT_NUM_MINIBATCHES,
    )
    parser.add_argument(
        "--num-epochs",
        "--epochs",
        dest="num_epochs",
        type=B.positive_int,
        default=DEFAULT_NUM_EPOCHS,
    )
    parser.add_argument("--samples", type=B.positive_int, default=DEFAULT_SAMPLES)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--compute-dtype",
        choices=("float32", "bfloat16"),
        default="bfloat16",
    )
    parser.add_argument(
        "--reservoir-fill",
        choices=("capacity", "seeded"),
        default="capacity",
        help=(
            "benchmark a mature capacity-full reservoir (default), or only "
            "the deterministic funnel's initial seed"
        ),
    )
    return parser.parse_args(argv)


def _validate_shape(args) -> int:
    dimension_count = 16
    if args.batch_size < dimension_count or args.batch_size % dimension_count:
        raise ValueError(
            "batch size must be at least 16 and divisible by the 16 "
            "competition H/W pairs"
        )
    ppo_samples = args.batch_size * args.rollout_length * 2
    if ppo_samples % args.num_minibatches:
        raise ValueError(
            f"{ppo_samples} two-seat PPO samples must divide evenly into "
            f"{args.num_minibatches} minibatches"
        )
    return ppo_samples


def _snapshot_payload_bytes(snapshot) -> int:
    """Return raw array bytes, including physical words of typed PRNG keys."""
    total = 0
    for leaf in jax.tree.leaves(snapshot.state):
        if jax.dtypes.issubdtype(leaf.dtype, jax.dtypes.prng_key):
            leaf = jax.random.key_data(leaf)
        total += int(leaf.size) * int(np.dtype(leaf.dtype).itemsize)
    return total


def _peak_rss_bytes() -> int:
    peak = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return peak * 1024 if sys.platform.startswith("linux") else peak


def _saturate_reservoir(session):
    reservoir = session.build_reservoir
    build_config = T.BR.config_from_curriculum_state(session.curriculum_state)
    if reservoir is None or reservoir.snapshot is None or build_config is None:
        raise RuntimeError("Stage 8 benchmark requires a seeded reservoir")
    if reservoir.size == build_config.capacity:
        return session

    source = T.R.resume(reservoir.snapshot, session.pool, session.env)
    repeated_lanes = np.arange(build_config.capacity, dtype=np.int64)
    repeated_lanes %= reservoir.size
    # Duplicate selection is intentionally forbidden by the production lane
    # APIs. This discarded benchmark-only setup repeats the entire pytree in
    # one uniform transform; training capture/injection still uses only the
    # checked whole-context APIs.
    filled_state = jax.tree.map(
        lambda value: value[repeated_lanes], source
    )
    T.R._validate_collector_state(filled_state)
    filled_snapshot = dataclasses.replace(reservoir.snapshot, state=filled_state)
    filled = dataclasses.replace(
        reservoir,
        snapshot=filled_snapshot,
        eligible_seen=max(reservoir.eligible_seen, build_config.capacity),
    )
    T.BR.validate_reservoir(filled, build_config, session.pool, session.env)
    return dataclasses.replace(session, build_reservoir=filled)


def _prepare(args):
    ppo_samples = _validate_shape(args)
    T.load_training_stack()
    setup_start = time.perf_counter()
    config = T.L.PPOConfig(
        num_epochs=args.num_epochs,
        num_minibatches=args.num_minibatches,
        rollout_length=args.rollout_length,
        compute_dtype=args.compute_dtype,
    )
    session = T.initialize_session(
        seed=args.seed,
        batch_size=args.batch_size,
        pool_size=args.batch_size,
        config=config,
        curriculum_state=S8._default_curriculum_state(),
    )
    seeded_reservoir_size = session.build_reservoir.size
    if args.reservoir_fill == "capacity":
        session = _saturate_reservoir(session)
    executables = T.build_executables(session)
    jax.block_until_ready(
        (
            session.pool,
            session.learner_state,
            session.collector_state,
            session.build_reservoir.snapshot.state,
        )
    )
    return {
        "session": session,
        "executables": executables,
        "ppo_samples": ppo_samples,
        "seeded_reservoir_size": seeded_reservoir_size,
        "setup_seconds": time.perf_counter() - setup_start,
    }


def _compile_and_warm(workload):
    session = workload["session"]
    build_config = T.BR.config_from_curriculum_state(session.curriculum_state)
    curriculum_config = T.CU.config_from_curriculum_state(
        session.curriculum_state
    )
    runtime = T.CU.runtime_for_environment_steps(
        curriculum_config, 0, session.config.gamma
    )

    preparation_start = time.perf_counter()
    mixed_state, _, _ = T.BR.mix_into_state(
        session.build_reservoir,
        session.collector_state,
        session.pool,
        session.env,
        build_config,
        seed=session.run_provenance.initial_seed,
        update_step=0,
    )
    jax.block_until_ready(mixed_state)
    preparation_seconds = time.perf_counter() - preparation_start

    collector_arguments = (
        session.learner_state.actor_params,
        session.learner_state.critic_params,
        mixed_state,
        session.pool,
        runtime,
    )
    collector_executable, collector_compile_seconds = B._compile_executable(
        workload["executables"].collect, collector_arguments
    )
    start = time.perf_counter()
    warm_chunk = collector_executable(*collector_arguments)
    jax.block_until_ready(warm_chunk)
    collector_first_execution_seconds = time.perf_counter() - start

    learner_arguments = (session.learner_state, warm_chunk)
    learner_executable, learner_compile_seconds = B._compile_executable(
        workload["executables"].update, learner_arguments
    )
    start = time.perf_counter()
    warm_learner_state, warm_diagnostics = learner_executable(*learner_arguments)
    jax.block_until_ready((warm_learner_state, warm_diagnostics))
    learner_first_execution_seconds = time.perf_counter() - start

    executables = T.TrainExecutables(
        collect=collector_executable, update=learner_executable
    )
    start = time.perf_counter()
    warm_result = T.run_update(session, executables, materialize_metrics=False)
    jax.block_until_ready(
        (
            warm_result.session.learner_state,
            warm_result.session.collector_state,
            warm_result.session.build_reservoir.snapshot.state,
        )
    )
    full_path_first_execution_seconds = time.perf_counter() - start
    del warm_chunk, warm_learner_state, warm_diagnostics, warm_result
    return {
        "executables": executables,
        "boundary_preparation_seconds": preparation_seconds,
        "collector_compile_seconds": collector_compile_seconds,
        "learner_compile_seconds": learner_compile_seconds,
        "collector_first_execution_seconds": collector_first_execution_seconds,
        "learner_first_execution_seconds": learner_first_execution_seconds,
        "full_path_first_execution_seconds": full_path_first_execution_seconds,
    }


def run_benchmark(args) -> dict:
    """Run the mature-reservoir benchmark and return a strict-JSON report."""
    workload = _prepare(args)
    print(
        "Compiling and warming the Stage 8 update path (excluded)...",
        file=sys.stderr,
        flush=True,
    )
    compiled = _compile_and_warm(workload)
    print(
        f"Running {args.samples} steady Stage 8 updates...",
        file=sys.stderr,
        flush=True,
    )

    session = workload["session"]
    timed_reservoir_size = session.build_reservoir.size
    environment_steps = args.batch_size * args.rollout_length
    total_seconds = []
    collector_seconds = []
    learner_seconds = []
    samples = []
    every_diagnostic_finite = True
    for sample_index in range(args.samples):
        before = session.build_reservoir
        start = time.perf_counter()
        result = T.run_update(
            session, compiled["executables"], materialize_metrics=False
        )
        jax.block_until_ready(
            (
                result.session.learner_state,
                result.session.collector_state,
                result.session.build_reservoir.snapshot.state,
            )
        )
        elapsed = time.perf_counter() - start
        diagnostics, diagnostics_finite = B._diagnostics_to_host(
            result.diagnostics
        )
        every_diagnostic_finite &= diagnostics_finite
        after = result.session.build_reservoir
        samples.append(
            {
                "index": sample_index,
                "collector_and_reservoir_seconds": result.metrics[
                    "collector_seconds"
                ],
                "learner_update_seconds": result.metrics["learner_seconds"],
                "total_train_loop_seconds": elapsed,
                "total_train_loop_env_steps_per_second": (
                    environment_steps / elapsed
                ),
                "reservoir_size_before": before.size,
                "reservoir_size_after": after.size,
                "eligible_seen_delta": (
                    after.eligible_seen - before.eligible_seen
                ),
                "injected_lanes_delta": (
                    after.injected_lanes - before.injected_lanes
                ),
                "discarded_attributions_delta": (
                    after.discarded_attributions
                    - before.discarded_attributions
                ),
                "diagnostics": diagnostics,
                "diagnostics_all_finite": diagnostics_finite,
            }
        )
        total_seconds.append(elapsed)
        collector_seconds.append(result.metrics["collector_seconds"])
        learner_seconds.append(result.metrics["learner_seconds"])
        session = result.session
        del result

    timing_values = total_seconds + collector_seconds + learner_seconds
    timings_finite = all(
        math.isfinite(value) and value > 0.0 for value in timing_values
    )
    all_finite = every_diagnostic_finite and timings_finite
    runtime = B._runtime_description()
    allocator = B.allocator_stats()
    build_config = T.BR.config_from_curriculum_state(session.curriculum_state)
    opening_config = T.CU.config_from_curriculum_state(session.curriculum_state)
    reservoir_bytes = _snapshot_payload_bytes(session.build_reservoir.snapshot)
    median_total = statistics.median(total_seconds)
    report = {
        "benchmark": "stage8_production_collect_reservoir_ppo_update",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "command": shlex.join(sys.argv),
        "runtime": runtime,
        "configuration": {
            "platform": runtime["backend"],
            "batch_size": args.batch_size,
            "rollout_length": args.rollout_length,
            "environment_steps_per_rollout": environment_steps,
            "two_seat_ppo_samples": workload["ppo_samples"],
            "minibatch_size": workload["ppo_samples"] // args.num_minibatches,
            "num_minibatches": args.num_minibatches,
            "num_epochs": args.num_epochs,
            "gradient_steps_per_update": args.num_minibatches * args.num_epochs,
            "samples": args.samples,
            "seed": args.seed,
            "compute_dtype": args.compute_dtype,
            "competition_pool_size": args.batch_size,
            "competition_dimension_count": len(T.R.COMPETITION_DIMENSIONS),
            "reservoir_fill_mode": args.reservoir_fill,
            "seeded_reservoir_size": workload["seeded_reservoir_size"],
            "timed_reservoir_size": timed_reservoir_size,
            "final_reservoir_size": session.build_reservoir.size,
            "build_opportunity_config": build_config.to_dict(),
            "opening_curriculum_config": opening_config.to_dict(),
            "ppo_config": session.config.to_dict(),
        },
        "versions": {
            "build_curriculum": T.BR.BUILD_CURRICULUM_VERSION,
            "build_reservoir": T.BR.BUILD_RESERVOIR_VERSION,
            "curriculum": T.CU.CURRICULUM_VERSION,
            "collector_state": T.R.COLLECTOR_STATE_VERSION,
            "learner_state": T.L.LEARNER_STATE_VERSION,
            "optimizer_state": T.L.OPTIMIZER_STATE_VERSION,
            "ppo_objective": T.L.PPO_OBJECTIVE_VERSION,
            "mixed_precision_policy": T.L.MIXED_PRECISION_POLICY_VERSION,
            "actor_weight": T.N.WEIGHT_ABI_VERSION,
            "critic_model": T.C.CRITIC_MODEL_VERSION,
        },
        "setup_seconds": workload["setup_seconds"],
        "compilation": {
            "boundary_preparation_seconds": compiled[
                "boundary_preparation_seconds"
            ],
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
            "full_path_first_execution_seconds": compiled[
                "full_path_first_execution_seconds"
            ],
            "excluded_from_steady_measurements": True,
        },
        "collector_and_reservoir_median_seconds": statistics.median(
            collector_seconds
        ),
        "learner_median_update_seconds": statistics.median(learner_seconds),
        "total_train_loop_median_seconds": median_total,
        "total_train_loop_env_steps_per_second": environment_steps / median_total,
        "reservoir_snapshot_payload_bytes": reservoir_bytes,
        "reservoir_snapshot_bytes_per_lane": (
            reservoir_bytes / session.build_reservoir.size
        ),
        "allocator_peak_bytes": allocator["peak_bytes_in_use"],
        "allocator": allocator,
        "process_peak_rss_bytes": _peak_rss_bytes(),
        "diagnostics": {
            "all_samples_finite": every_diagnostic_finite,
            "last": samples[-1]["diagnostics"],
        },
        "all_finite": all_finite,
        "steady_state": {"samples": samples},
        "measurement_notes": [
            "Reservoir filling, setup, compilation, and first executions are excluded from steady timing.",
            "Capacity fill repeats valid whole-context seed continuations only in discarded benchmark setup.",
            "Collector-and-reservoir time includes mixing, both reservoir validations, final-state capture, and collection.",
            "Allocator peaks are process high-water marks and include excluded phases; null means unavailable.",
            "Large rollout/build logging reductions are excluded, matching non-log production updates.",
        ],
    }
    return report


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.platform is not None:
        jax.config.update("jax_platform_name", args.platform)
    report = run_benchmark(args)
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    return 0 if report["all_finite"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
