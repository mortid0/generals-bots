"""Stage 0 benchmark for the competition environment.

The default run sweeps map-pool generation and batched environment stepping at
512, 1024, 2048, 4096, and 8192 boards. Each size reports its first
compile/warmup separately from adaptive steady-state samples. Machine-readable
``RESULT`` lines are suitable for copying into ``V1_PLAN.md`` or a benchmark
artifact.

The step benchmark passes actions as a dynamic JIT argument and materializes
the complete ``TimeStep`` history returned by ``lax.scan``. This deliberately
uses more memory than a state-only microbenchmark so observation, reward, info,
and last-state work cannot be removed as dead code.

Examples:

    python bench.py
    python bench.py --map-sizes 512 1024 --batch-sizes 512 1024
    python bench.py --scan-length 32 --samples 3 --min-sample-seconds 0.5
    python bench.py --platform cpu --seed 7
"""

from __future__ import annotations

import argparse
import gc
import shlex
import statistics
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable, Sequence

import jax
import jax.numpy as jnp
import jax.random as jrandom


DEFAULT_SWEEP_SIZES = (512, 1024, 2048, 4096, 8192)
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


@dataclass(frozen=True)
class SampleStats:
    seconds: tuple[float, ...]
    repeats: tuple[int, ...]
    rates: tuple[float, ...]

    @property
    def total_repeats(self) -> int:
        return sum(self.repeats)

    @property
    def median_rate(self) -> float:
        return statistics.median(self.rates)

    @property
    def min_rate(self) -> float:
        return min(self.rates)

    @property
    def max_rate(self) -> float:
        return max(self.rates)


@dataclass(frozen=True)
class MapResult:
    requested_pool_size: int
    actual_pool_size: int
    compile_warmup_seconds: float
    samples: SampleStats
    pool_mebibytes: float


@dataclass(frozen=True)
class StepResult:
    batch_size: int
    scan_length: int
    compile_warmup_seconds: float
    samples: SampleStats
    timestep_history_mebibytes: float


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError(f"expected a positive integer, got {value!r}")
    return parsed


def competition_pool_size(value: str) -> int:
    parsed = positive_int(value)
    if parsed < 16:
        raise argparse.ArgumentTypeError(
            "competition map-pool sizes must be at least 16 so every H/W pair is represented"
        )
    return parsed


def positive_float(value: str) -> float:
    parsed = float(value)
    if parsed <= 0.0:
        raise argparse.ArgumentTypeError(f"expected a positive number, got {value!r}")
    return parsed


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--map-sizes",
        nargs="+",
        type=competition_pool_size,
        default=list(DEFAULT_SWEEP_SIZES),
        metavar="N",
        help="competition map-pool sizes to sweep (default: %(default)s)",
    )
    parser.add_argument(
        "--batch-sizes",
        nargs="+",
        type=positive_int,
        default=list(DEFAULT_SWEEP_SIZES),
        metavar="N",
        help="batched env.step sizes to sweep (default: %(default)s)",
    )
    parser.add_argument(
        "--scan-length",
        type=positive_int,
        default=64,
        help="environment steps in each compiled scan (default: %(default)s)",
    )
    parser.add_argument(
        "--samples",
        type=positive_int,
        default=3,
        help="steady-state samples per size (default: %(default)s)",
    )
    parser.add_argument(
        "--min-sample-seconds",
        type=positive_float,
        default=0.5,
        help="minimum wall time for every steady sample (default: %(default)s)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="deterministic PRNG seed (default: %(default)s)",
    )
    parser.add_argument(
        "--platform",
        choices=("cpu", "gpu", "tpu"),
        help="force a JAX platform; by default JAX selects its normal backend",
    )
    return parser.parse_args(argv)


def block_until_ready(tree: Any) -> Any:
    """Block on every array in a pytree and return the same tree structure."""
    return jax.tree.map(
        lambda value: value.block_until_ready() if hasattr(value, "block_until_ready") else value,
        tree,
    )


def tree_nbytes(tree: Any) -> int:
    return sum(int(value.nbytes) for value in jax.tree.leaves(tree) if hasattr(value, "nbytes"))


def is_memory_failure(error: BaseException) -> bool:
    if isinstance(error, MemoryError):
        return True
    message = f"{type(error).__name__}: {error}".lower()
    return any(marker in message for marker in OOM_MARKERS)


def release_compilation_cache() -> None:
    """Drop executables between independent sizes to preserve memory headroom."""
    gc.collect()
    clear_caches = getattr(jax, "clear_caches", None)
    if clear_caches is not None:
        clear_caches()
    gc.collect()


def unique_sorted(values: Sequence[int]) -> list[int]:
    return sorted(set(values))


def pipe_join(values: Sequence[int | float], precision: int | None = None) -> str:
    if precision is None:
        return "|".join(str(value) for value in values)
    return "|".join(f"{float(value):.{precision}f}" for value in values)


def collect_samples(
    run_once: Callable[[], None],
    *,
    units_per_repeat: int,
    sample_count: int,
    min_sample_seconds: float,
) -> SampleStats:
    """Collect synchronized samples, extending each until its time floor."""
    seconds: list[float] = []
    repeats: list[int] = []
    rates: list[float] = []

    for _ in range(sample_count):
        start = time.perf_counter()
        actual_repeats = 0
        while True:
            # run_once blocks on all output buffers. Besides making wall time
            # honest, this bounds memory when a full TimeStep history is large.
            run_once()
            actual_repeats += 1
            elapsed = time.perf_counter() - start
            if elapsed >= min_sample_seconds:
                break
        seconds.append(elapsed)
        repeats.append(actual_repeats)
        rates.append(units_per_repeat * actual_repeats / elapsed)

    return SampleStats(tuple(seconds), tuple(repeats), tuple(rates))


def describe_runtime(args: argparse.Namespace, env: Any) -> None:
    try:
        import jaxlib

        jaxlib_version = jaxlib.__version__
    except (ImportError, AttributeError):
        jaxlib_version = "unknown"

    devices = jax.devices()
    device_descriptions = []
    for device in devices:
        device_descriptions.append(
            f"id={device.id}, platform={device.platform}, "
            f"kind={getattr(device, 'device_kind', 'unknown')}"
        )

    print("=" * 80)
    print("Stage 0 competition environment benchmark")
    print("=" * 80)
    print(f"timestamp_utc: {datetime.now(timezone.utc).isoformat()}")
    print(f"command: {shlex.join(sys.argv)}")
    print(f"seed: {args.seed}")
    print(f"jax: {jax.__version__}")
    print(f"jaxlib: {jaxlib_version}")
    print(f"backend: {jax.default_backend()}")
    print(f"devices: {'; '.join(device_descriptions)}")
    print(
        "competition: "
        f"H/W={env.min_grid_size}..{env.max_grid_size}, pad_to={env.pad_to}, "
        f"truncation={env.truncation}, deathtouch_turn={env.deathtouch_turn}, "
        f"mountain_density={env.mountain_density_range}, "
        f"generated_castles={env.num_castles_range}, build_castles={env.build_castles}"
    )
    print(
        "benchmark: "
        f"map_sizes={unique_sorted(args.map_sizes)}, "
        f"batch_sizes={unique_sorted(args.batch_sizes)}, scan_length={args.scan_length}, "
        f"samples={args.samples}, min_sample_seconds={args.min_sample_seconds}"
    )
    print(
        "memory methodology: every step scan returns and synchronizes the full "
        "TimeStep history before it is discarded; individual sizes that exhaust "
        "memory are reported as skips"
    )


def benchmark_map_generation(
    env: Any,
    key: jax.Array,
    *,
    requested_pool_size: int,
    sample_count: int,
    min_sample_seconds: float,
) -> tuple[MapResult, Any]:
    """Benchmark one full competition-pool size and return its latest pool."""
    key_index = 0

    def generate_pool() -> tuple[Any, Any]:
        nonlocal key_index
        pool_and_init = env.reset(jrandom.fold_in(key, key_index))
        key_index += 1
        block_until_ready(pool_and_init)
        return pool_and_init

    compile_start = time.perf_counter()
    pool, init_state = generate_pool()
    compile_warmup_seconds = time.perf_counter() - compile_start
    del init_state

    actual_pool_size = int(pool.armies.shape[0])
    if actual_pool_size == 0:
        raise RuntimeError("competition map pool is empty")

    castle_count = int(jnp.sum(pool.castles).block_until_ready())
    if castle_count != 0:
        raise RuntimeError(f"competition pool unexpectedly contains {castle_count} castles")

    latest_pool = pool

    def run_once() -> None:
        nonlocal latest_pool
        latest_pool, init = generate_pool()
        del init

    samples = collect_samples(
        run_once,
        units_per_repeat=actual_pool_size,
        sample_count=sample_count,
        min_sample_seconds=min_sample_seconds,
    )
    result = MapResult(
        requested_pool_size=requested_pool_size,
        actual_pool_size=actual_pool_size,
        compile_warmup_seconds=compile_warmup_seconds,
        samples=samples,
        pool_mebibytes=tree_nbytes(latest_pool) / (1024**2),
    )
    return result, latest_pool


def print_map_result(result: MapResult) -> None:
    print(f"{result.requested_pool_size:>5,} requested pool boards")
    print(f"  compile + first pool: {result.compile_warmup_seconds:.3f} s")
    if result.requested_pool_size != result.actual_pool_size:
        print(
            f"  actual pool: {result.actual_pool_size:,} boards "
            "(rounded down across 16 H/W pairs)"
        )
    print(
        f"  steady boards/s median {result.samples.median_rate:,.0f} "
        f"(min {result.samples.min_rate:,.0f}, max {result.samples.max_rate:,.0f})"
    )
    print(
        f"  samples: seconds={pipe_join(result.samples.seconds, 3)} "
        f"repeats={pipe_join(result.samples.repeats)}; "
        f"pool={result.pool_mebibytes:.1f} MiB; initial_castles=0"
    )
    print(
        "RESULT map_generation "
        f"requested_pool_size={result.requested_pool_size} "
        f"pool_size={result.actual_pool_size} "
        f"compile_warmup_s={result.compile_warmup_seconds:.6f} "
        f"samples={len(result.samples.seconds)} "
        f"sample_seconds={pipe_join(result.samples.seconds, 6)} "
        f"sample_repeats={pipe_join(result.samples.repeats)} "
        f"total_repeats={result.samples.total_repeats} "
        f"boards_per_s_median={result.samples.median_rate:.3f} "
        f"boards_per_s_min={result.samples.min_rate:.3f} "
        f"boards_per_s_max={result.samples.max_rate:.3f} "
        f"pool_mib={result.pool_mebibytes:.3f} status=ok"
    )


def repeated_pool_states(pool: Any, batch_size: int) -> Any:
    """Build a deterministic state batch by cycling through the map pool."""
    pool_size = int(pool.armies.shape[0])
    indices = jnp.arange(batch_size, dtype=jnp.int32) % pool_size
    return jax.tree.map(lambda value: value[indices], pool)


def benchmark_env_steps(
    env: Any,
    pool: Any,
    *,
    batch_size: int,
    scan_length: int,
    sample_count: int,
    min_sample_seconds: float,
) -> StepResult:
    """Benchmark batched competition steps while retaining every TimeStep."""
    states = repeated_pool_states(pool, batch_size)
    pass_action = jnp.array([1, 0, 0, 0, 0], dtype=jnp.int32)
    actions = jnp.broadcast_to(pass_action, (batch_size, 2, 5))

    @jax.jit
    def scan_env_step(current_states: Any, step_actions: Any, reset_pool: Any) -> tuple[Any, Any]:
        def body(carry: Any, _: None) -> tuple[Any, Any]:
            timesteps, next_states = jax.vmap(
                lambda state, action: env.step(state, action, reset_pool)
            )(carry, step_actions)
            return next_states, timesteps

        # Returning scan_ys is load-bearing: it materializes observation,
        # reward, termination flags, info, and last_state for every scan step.
        final_states, scan_ys = jax.lax.scan(body, current_states, xs=None, length=scan_length)
        return final_states, scan_ys

    compile_start = time.perf_counter()
    states, timestep_history = scan_env_step(states, actions, pool)
    block_until_ready((states, timestep_history))
    compile_warmup_seconds = time.perf_counter() - compile_start
    timestep_history_mebibytes = tree_nbytes(timestep_history) / (1024**2)
    del timestep_history

    def run_once() -> None:
        nonlocal states
        states, history = scan_env_step(states, actions, pool)
        block_until_ready((states, history))
        # Discard only after synchronization, keeping peak memory bounded to one
        # full scan history rather than accumulating histories across repeats.
        del history

    samples = collect_samples(
        run_once,
        units_per_repeat=batch_size * scan_length,
        sample_count=sample_count,
        min_sample_seconds=min_sample_seconds,
    )
    return StepResult(
        batch_size=batch_size,
        scan_length=scan_length,
        compile_warmup_seconds=compile_warmup_seconds,
        samples=samples,
        timestep_history_mebibytes=timestep_history_mebibytes,
    )


def print_step_result(result: StepResult) -> None:
    print(f"{result.batch_size:>5,} environments x {result.scan_length} scan steps")
    print(f"  compile + first full scan: {result.compile_warmup_seconds:.3f} s")
    print(
        f"  steady env steps/s median {result.samples.median_rate:,.0f} "
        f"(min {result.samples.min_rate:,.0f}, max {result.samples.max_rate:,.0f})"
    )
    print(
        f"  samples: seconds={pipe_join(result.samples.seconds, 3)} "
        f"repeats={pipe_join(result.samples.repeats)}; "
        f"one full TimeStep history={result.timestep_history_mebibytes:.1f} MiB"
    )
    print(
        "RESULT env_step "
        f"batch_size={result.batch_size} scan_length={result.scan_length} "
        f"compile_warmup_s={result.compile_warmup_seconds:.6f} "
        f"samples={len(result.samples.seconds)} "
        f"sample_seconds={pipe_join(result.samples.seconds, 6)} "
        f"sample_repeats={pipe_join(result.samples.repeats)} "
        f"total_repeats={result.samples.total_repeats} "
        f"steps_per_s_median={result.samples.median_rate:.3f} "
        f"steps_per_s_min={result.samples.min_rate:.3f} "
        f"steps_per_s_max={result.samples.max_rate:.3f} "
        f"timestep_history_mib={result.timestep_history_mebibytes:.3f} "
        "actions=dynamic status=ok"
    )


def print_memory_skip(kind: str, size_name: str, size: int, error: BaseException) -> None:
    print(f"{size:>5,} {size_name}: SKIP (memory failure: {error})")
    print(
        f"RESULT {kind} {size_name}={size} status=skipped "
        "reason=memory_failure"
    )


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.platform is not None:
        # This must happen before the first backend/device query.
        jax.config.update("jax_platform_name", args.platform)

    # Import after platform selection so --platform takes effect predictably.
    from generals import GeneralsEnv

    map_sizes = unique_sorted(args.map_sizes)
    batch_sizes = unique_sorted(args.batch_sizes)
    base_key = jrandom.PRNGKey(args.seed)
    descriptor_env = GeneralsEnv(mode="competition", pool_size=map_sizes[0])
    describe_runtime(args, descriptor_env)
    del descriptor_env

    print("\nMap generation sweep (all 16 competition H/W pairs per pool)")
    print("-" * 80)
    map_successes = 0
    retained_env = None
    retained_pool = None

    for pool_size in map_sizes:
        env = GeneralsEnv(mode="competition", pool_size=pool_size)
        size_key = jrandom.fold_in(base_key, pool_size)
        try:
            result, pool = benchmark_map_generation(
                env,
                size_key,
                requested_pool_size=pool_size,
                sample_count=args.samples,
                min_sample_seconds=args.min_sample_seconds,
            )
        except Exception as error:
            if not is_memory_failure(error):
                raise
            print_memory_skip("map_generation", "requested_pool_size", pool_size, error)
        else:
            map_successes += 1
            print_map_result(result)
            # Sizes are sorted, so retaining the first success minimizes the
            # reset-pool footprint during the env.step sweep.
            if retained_pool is None:
                retained_env = env
                retained_pool = pool
            else:
                del pool
        finally:
            release_compilation_cache()

    if map_successes == 0 or retained_env is None or retained_pool is None:
        print("\nBenchmark failed: no map-generation size succeeded.", file=sys.stderr)
        print(
            f"RESULT summary map_successes={map_successes} step_successes=0 "
            "status=failed reason=no_map_size_succeeded"
        )
        return 1

    print("\nBatched competition env.step sweep (dynamic pass actions, full TimeStep ys)")
    print("-" * 80)
    step_successes = 0
    for batch_size in batch_sizes:
        try:
            result = benchmark_env_steps(
                retained_env,
                retained_pool,
                batch_size=batch_size,
                scan_length=args.scan_length,
                sample_count=args.samples,
                min_sample_seconds=args.min_sample_seconds,
            )
        except Exception as error:
            if not is_memory_failure(error):
                raise
            print_memory_skip("env_step", "batch_size", batch_size, error)
        else:
            step_successes += 1
            print_step_result(result)
        finally:
            release_compilation_cache()

    if step_successes == 0:
        print("\nBenchmark failed: no env.step batch size succeeded.", file=sys.stderr)
        print(
            f"RESULT summary map_successes={map_successes} step_successes=0 "
            "status=failed reason=no_step_size_succeeded"
        )
        return 1

    print("\nBenchmark complete.")
    print(
        f"Successful sizes: map_generation={map_successes}/{len(map_sizes)}, "
        f"env_step={step_successes}/{len(batch_sizes)}. "
        "Compile/warmup is excluded from every steady-state statistic."
    )
    print(
        f"RESULT summary map_successes={map_successes} "
        f"step_successes={step_successes} status=ok"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
