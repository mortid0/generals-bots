"""Bounded memory/throughput rehearsal for the production-v1 sampler plan.

The rehearsal executes one in-memory exact-competition simulator chunk and
writes no corpus.  Retained frozen policies do not yet have rollout adapters,
so natural lanes use an explicitly labelled expander/random mechanics proxy.
The resulting rate is not a learned-policy production throughput claim.
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import time
from pathlib import Path
from typing import Any, Sequence


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lanes", type=int, default=520)
    parser.add_argument("--rollout-length", type=int, default=32)
    parser.add_argument("--seed", type=int, default=47)
    parser.add_argument("--split", choices=("train",), default="train")
    parser.add_argument(
        "--phase", choices=("mixed", "natural-calibration"), default="mixed"
    )
    parser.add_argument("--platform", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument("--audit-opponents", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def _rss_bytes() -> int:
    # Linux reports ru_maxrss in KiB; this repository's production host is
    # Linux and the platform is recorded in every emitted result.
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024


def _thread_environment() -> dict[str, str | None]:
    return {
        name: os.environ.get(name)
        for name in (
            "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS",
            "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "XLA_FLAGS",
        )
    }


def _preflight(args: argparse.Namespace) -> tuple[dict[str, Any], Any, Any, Any]:
    from training.lg45 import corpus_rollout as CR
    from training.lg45 import corpus_v2_production_sampler as PS

    if not 1 <= args.rollout_length <= 32:
        raise ValueError("rollout-length must lie in 1..32 for the bounded rehearsal")
    schedule = PS.scripted_rehearsal_schedule(
        lanes=args.lanes, phase=args.phase, route_ids=CR.SCRIPT_ROUTES
    )
    target_episode_sequences = (0, 1)
    pool_size = PS.minimum_pool_size(
        lanes=args.lanes,
        target_episode_sequences=target_episode_sequences,
    )
    board_groups = PS.board_group_schedule(
        lanes=args.lanes,
        target_episode_sequences=target_episode_sequences,
        pool_size=pool_size,
    )
    initial_slots = PS.initial_pool_slots(
        lanes=args.lanes,
        target_episode_sequences=target_episode_sequences,
    )
    manifest = PS.production_manifest()
    preflight = {
        "actor_turns": args.lanes * args.rollout_length * 2,
        "board_group_count_checked": len(board_groups),
        "corpus_writes": False,
        "dry_run": args.dry_run,
        "episode_horizon": args.rollout_length,
        "frozen_policy_inference_included": False,
        "lanes": args.lanes,
        "max_lanes": PS.MAX_REHEARSAL_LANES,
        "natural_policy_proxy": "script-expander-vs-script-random",
        "phase": args.phase,
        "pool_size": pool_size,
        "production_go_for_bulk_generation": manifest["go_for_bulk_generation"],
        "production_manifest_sha256": manifest["manifest_sha256"],
        "rollout_length": args.rollout_length,
        "sampler_pair_counts": schedule["pair_counts"],
        "target_episode_sequences_checked": list(target_episode_sequences),
        "throughput_scope": "exact simulator plus public scripted policies only",
    }
    return preflight, schedule, initial_slots, manifest


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    requested = "cuda" if args.platform == "gpu" else "cpu"
    existing = os.environ.get("JAX_PLATFORMS")
    if existing is not None and existing != requested:
        raise RuntimeError(
            "explicit --platform conflicts with pre-set JAX_PLATFORMS: "
            f"requested {requested!r}, found {existing!r}"
        )
    os.environ["JAX_PLATFORMS"] = requested

    preflight, schedule, initial_slots, manifest = _preflight(args)
    if args.audit_opponents:
        from training.lg45 import corpus_v2_production_sampler as PS

        repository = Path(__file__).resolve().parents[1]
        preflight["frozen_policy_audit"] = list(
            PS.audit_frozen_policies(repository)
        )
    print(json.dumps({"event": "preflight", **preflight}, sort_keys=True))
    if args.dry_run:
        return 0

    import jax
    import jax.numpy as jnp
    import numpy as np

    from training.lg45 import corpus_pipeline as CP
    from training.lg45 import corpus_rollout as CR

    expected_backend = "gpu" if args.platform == "gpu" else "cpu"
    if jax.default_backend() != expected_backend or not jax.devices(expected_backend):
        raise RuntimeError(f"requested {args.platform!r} but JAX backend differs")
    spec = CR.ProducerSpec(
        num_envs=args.lanes,
        rollout_length=args.rollout_length,
        episode_horizon=args.rollout_length,
    )
    config = CP.CorpusConfig(
        seed=args.seed,
        split=args.split,
        target_actor_turns=spec.actor_turns_per_chunk,
        pool_size=preflight["pool_size"],
        producer=spec,
        topology=CP.ResourceTopology(
            reserved_logical_cpus=0,
            worker_processes=1,
            queue_depth=1,
            producer_devices=1,
        ),
        smoke=True,
        requested_platform=args.platform,
    )
    baseline_rss = _rss_bytes()
    board_started = time.monotonic()
    env, pool, digests, _, dimensions = CP.build_board_pool(config)
    jax.block_until_ready(pool.armies)
    board_seconds = time.monotonic() - board_started
    if len(digests) != preflight["pool_size"] or len(set(digests)) != len(digests):
        raise RuntimeError("rehearsal board pool is incomplete or duplicated")
    carry = CR.initialize_from_pool(
        pool,
        jax.random.fold_in(jax.random.PRNGKey(args.seed), np.uint32(0x50525631)),
        num_envs=args.lanes,
        initial_pool_slots=initial_slots,
    )
    routes = jnp.asarray(schedule["routes"], dtype=jnp.int32)
    CR.validate_routes(np.asarray(schedule["routes"], dtype=np.int32), args.lanes)
    producer = CR.make_rollout_producer(env, spec)
    compile_started = time.monotonic()
    compiled = producer.lower(carry, pool, routes).compile()
    compile_seconds = time.monotonic() - compile_started
    execute_started = time.monotonic()
    chunk = compiled(carry, pool, routes)
    jax.block_until_ready(chunk.steps.actions)
    execute_seconds = time.monotonic() - execute_started

    final_slots = np.asarray(jax.device_get(chunk.final_carry.pool_slots))
    expected_final_slots = np.asarray(initial_slots, dtype=np.int32) + 1
    final_sequences = np.asarray(
        jax.device_get(chunk.final_carry.episode_sequences)
    )
    if not np.array_equal(final_slots, expected_final_slots):
        raise RuntimeError("episode reset did not advance to the pair's unique next board")
    if not np.all(final_sequences == 1):
        raise RuntimeError("bounded horizon did not complete exactly one episode round")
    if not np.array_equal(final_slots[0::2], final_slots[1::2]):
        raise RuntimeError("seat-swapped members lost board pairing after reset")
    leaves = jax.tree.leaves(chunk.steps)
    output_bytes = sum(int(item.size) * int(item.dtype.itemsize) for item in leaves)
    actions = np.asarray(jax.device_get(chunk.steps.actions))
    result = {
        "actor_turns": spec.actor_turns_per_chunk,
        "backend": jax.default_backend(),
        "board_generation_seconds": board_seconds,
        "compile_seconds": compile_seconds,
        "corpus_writes": False,
        "cpu_affinity_count": (
            len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None
        ),
        "device_kinds": [device.device_kind for device in jax.devices()],
        "dimensions": sorted({tuple(map(int, item)) for item in dimensions}),
        "event": "complete",
        "execute_actor_turns_per_second": (
            spec.actor_turns_per_chunk / max(execute_seconds, 1e-9)
        ),
        "execute_seconds": execute_seconds,
        "final_episode_sequence": 1,
        "frozen_policy_inference_included": False,
        "initial_rss_bytes": baseline_rss,
        "lane_count": args.lanes,
        "max_rss_bytes": _rss_bytes(),
        "natural_policy_proxy": preflight["natural_policy_proxy"],
        "output_tensor_bytes": output_bytes,
        "policy_build_actions": int(np.count_nonzero(actions[..., 0] == 2)),
        "pool_size": preflight["pool_size"],
        "production_blockers": manifest["blockers"],
        "production_manifest_sha256": manifest["manifest_sha256"],
        "thread_environment": _thread_environment(),
        "throughput_scope": preflight["throughput_scope"],
        "unique_board_routing_verified": True,
    }
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
