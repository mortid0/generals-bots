"""Exact-boundary Stage 10 population training orchestration.

This module composes the already-versioned collector, learner, curriculum,
population, and hard-state contracts. Opponent assignments are fixed between
explicit, checkpointed PFSP re-planning boundaries. Episode-source injection
may replace a lane's physical continuation, but it never changes that target
assignment within one rollout chunk.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Callable

import jax
import numpy as np

from training import build_metrics as BM
from training import build_reservoir as BR
from training import collector as R
from training import curriculum as CU
from training import deathtouch_metrics as DM
from training import deathtouch_reservoir as DR
from training import hard_state_reservoir as HS
from training import learner as L
from training import opening_metrics as OM
from training import opponent_population as OP
from training import population_collector as PC
from training import stage10_checkpoint as S10K


STAGE10_TRAINING_VERSION = S10K.STAGE10_TRAINING_VERSION
DEFAULT_PFSP_REPLAN_INTERVAL_UPDATES = 10


@dataclass(frozen=True)
class Stage10Executables:
    """Compiled-on-first-use functions and validated external actor trees."""

    collect: PC.GroupedCollectorExecutables
    update: Callable
    archived_params: Mapping[str, Any]
    callable_contract_sha256: str
    group_plan_sha256: str
    archive_manifest_sha256: str
    runtime_session_sha256: str


@dataclass(frozen=True)
class Stage10UpdateResult:
    """One exact population collect-and-update boundary."""

    session: S10K.Stage10CheckpointBundle
    rollout: PC.PopulationRollout
    diagnostics: Any
    metrics: dict[str, Any]
    replanned: bool


@dataclass(frozen=True)
class Stage10RunResult:
    session: S10K.Stage10CheckpointBundle
    updates_executed: int
    last_update: Stage10UpdateResult | None


def _batch_size(base) -> int:
    return int(base.collector_state.game_state.armies.shape[0])


def _update_step(base) -> int:
    return int(np.asarray(jax.device_get(base.learner_state.update_step)))


def _environment_steps(base) -> int:
    return L.environment_steps_to_int(base.learner_state.environment_steps)


def _parameter_schema(tree, context: str) -> list[dict[str, Any]]:
    from training import checkpoint as K

    result = []
    for name, value in K._named_tree_leaves(tree):
        if not hasattr(value, "shape") or not hasattr(value, "dtype"):
            raise TypeError(f"{context} parameter {name!r} must be an array")
        result.append(
            {
                "name": name,
                "shape": list(value.shape),
                "dtype": np.dtype(value.dtype).str,
            }
        )
    if not result:
        raise ValueError(f"{context} parameter tree must not be empty")
    return result


def _pool_schema(pool) -> list[dict[str, Any]]:
    if not hasattr(pool, "_fields"):
        raise TypeError("reset pool must be a named array tree")
    return [
        {
            "name": name,
            "shape": list(getattr(pool, name).shape),
            "dtype": np.dtype(getattr(pool, name).dtype).str,
        }
        for name in pool._fields
    ]


def runtime_session_sha256(session: S10K.Stage10CheckpointBundle) -> str:
    """Fingerprint every static input captured by Stage 10 executables."""
    from training import checkpoint as K

    if type(session) is not S10K.Stage10CheckpointBundle:
        raise TypeError("session must be a Stage10CheckpointBundle")
    base = session.base
    metadata = {
        "format": "generals-bots.stage10-runtime-session",
        "version": STAGE10_TRAINING_VERSION,
        "runtime_versions": {
            "actor_abi": OP.current_actor_abi().to_dict(),
            "collector_state_version": R.COLLECTOR_STATE_VERSION,
            "population_collector_version": PC.POPULATION_COLLECTOR_VERSION,
            "population_ppo_objective_version": L.POPULATION_PPO_OBJECTIVE_VERSION,
            "script_policy_version": PC.SCRIPT_POLICY_VERSION,
        },
        "environment": K._environment_metadata(base.env),
        "ppo_config": base.config.to_dict(),
        "curriculum_state": base.curriculum_state,
        "run_provenance": base.run_provenance.to_dict(),
        "batch_size": _batch_size(base),
        "pool_schema": _pool_schema(base.pool),
        "actor_parameter_schema": _parameter_schema(
            base.learner_state.actor_params, "actor"
        ),
        "critic_parameter_schema": _parameter_schema(
            base.learner_state.critic_params, "critic"
        ),
        "archive_manifest_sha256": OP.manifest_sha256(session.archive_manifest),
        "mixture_config": session.mixture_config.to_dict(),
        "group_plan_sha256": session.group_plan.sha256,
        "scripted_opponents": list(session.scripted_opponents),
        "matchup_stats": [value.to_dict() for value in session.matchup_stats],
        "pfsp_replan": {
            "interval_updates": session.pfsp_replan_interval_updates,
            "last_update": session.last_pfsp_replan_update,
        },
        "hard_state_config": session.hard_config.to_dict(),
    }
    payload = json.dumps(
        metadata,
        allow_nan=False,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    digest = hashlib.sha256(b"generals-bots.stage10-runtime-session-v2\0")
    digest.update(payload)
    return digest.hexdigest()


def callable_contract_sha256(
    session: S10K.Stage10CheckpointBundle,
) -> str:
    """Fingerprint only inputs captured by the JIT callable closures.

    PFSP statistics, group allocation, and archived actor values are runtime
    bindings. Keeping them out of this contract lets a re-plan retain the
    existing JIT wrappers and their per-shape compilation caches. A changed
    group lane count may still compile lazily when that shape is first used.
    """
    from training import checkpoint as K

    if type(session) is not S10K.Stage10CheckpointBundle:
        raise TypeError("session must be a Stage10CheckpointBundle")
    curriculum_config = CU.config_from_curriculum_state(
        session.base.curriculum_state
    )
    metadata = {
        "format": "generals-bots.stage10-callable-contract",
        "version": 1,
        "runtime_versions": {
            "actor_abi": OP.current_actor_abi().to_dict(),
            "collector_state_version": R.COLLECTOR_STATE_VERSION,
            "population_collector_version": PC.POPULATION_COLLECTOR_VERSION,
            "population_ppo_objective_version": (
                L.POPULATION_PPO_OBJECTIVE_VERSION
            ),
            "script_policy_version": PC.SCRIPT_POLICY_VERSION,
        },
        "environment": K._environment_metadata(session.base.env),
        "ppo_config": session.base.config.to_dict(),
        "curriculum_config": (
            None
            if curriculum_config is None
            else curriculum_config.to_dict()
        ),
    }
    payload = json.dumps(
        metadata,
        allow_nan=False,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    digest = hashlib.sha256(b"generals-bots.stage10-callable-contract-v1\0")
    digest.update(payload)
    return digest.hexdigest()


def _normalize_scripts(values: Sequence[str]) -> tuple[str, ...]:
    if isinstance(values, (str, bytes)):
        raise TypeError("scripted_opponents must be a finite sequence")
    scripts = tuple(sorted(values))
    if not scripts:
        raise ValueError("at least one scripted opponent is required")
    if len(set(scripts)) != len(scripts):
        raise ValueError("scripted opponent names must be unique")
    unsupported = sorted(set(scripts) - set(PC.SCRIPT_NAMES))
    if unsupported:
        raise ValueError(f"unsupported scripted opponents: {unsupported}")
    return scripts


def _normalize_stats(
    values: Sequence[OP.MatchupStats] | None,
) -> tuple[OP.MatchupStats, ...]:
    if values is None:
        return ()
    if isinstance(values, (str, bytes)):
        raise TypeError("matchup_stats must be a finite sequence")
    result = tuple(sorted(values, key=lambda value: value.checkpoint_id))
    if any(type(value) is not OP.MatchupStats for value in result):
        raise TypeError("matchup_stats must contain MatchupStats values")
    identifiers = tuple(value.checkpoint_id for value in result)
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("matchup_stats contains duplicate checkpoint IDs")
    return result


def population_assignments(
    plan: OP.OpponentGroupPlan,
) -> tuple[tuple[str, ...], np.ndarray]:
    """Expand a fixed group plan to one target assignment per lane."""
    if not isinstance(plan, OP.OpponentGroupPlan):
        raise TypeError("plan must be an OpponentGroupPlan")
    opponent_ids = [""] * plan.batch_size
    learner_seats = np.full((plan.batch_size,), -2, dtype=np.int8)
    for group in plan.groups:
        lane_slice = slice(group.lane_start, group.lane_stop)
        if group.kind == OP.KIND_LATEST:
            opponent_ids[lane_slice] = [OP.LATEST_ACTOR_ID] * group.lane_count
            learner_seats[lane_slice] = -1
        else:
            assert group.opponent_id is not None
            assert group.learner_seat in (0, 1)
            opponent_ids[lane_slice] = [group.opponent_id] * group.lane_count
            learner_seats[lane_slice] = group.learner_seat
    if any(not value for value in opponent_ids) or np.any(learner_seats == -2):
        raise RuntimeError("opponent group plan did not cover every lane")
    return tuple(opponent_ids), learner_seats


def _require_stage9_base(base) -> None:
    curriculum = base.curriculum_state
    if type(curriculum) is not dict:
        raise ValueError("Stage 10 requires versioned Stage 9 curriculum state")
    stage = curriculum.get("stage")
    if type(stage) is not int or stage != 9:
        raise ValueError("Stage 10 must start from a Stage 9 curriculum session")
    build_config = BR.config_from_curriculum_state(curriculum)
    deathtouch_config = DR.config_from_curriculum_state(curriculum)
    if build_config is None or type(base.build_reservoir) is not BR.BuildReservoir:
        raise ValueError("Stage 10 requires the Stage 8 build reservoir")
    if (
        deathtouch_config is None
        or type(base.deathtouch_reservoir) is not DR.DeathtouchReservoir
    ):
        raise ValueError("Stage 10 requires the Stage 9 deathtouch reservoir")
    BR.validate_reservoir(base.build_reservoir, build_config, base.pool, base.env)
    DR.validate_reservoir(
        base.deathtouch_reservoir,
        deathtouch_config,
        base.pool,
        base.env,
    )


def initialize_session(
    base,
    archive_manifest: OP.OpponentArchiveManifest,
    *,
    archive_root,
    mixture_config: OP.OpponentMixtureConfig | None = None,
    scripted_opponents: Sequence[str] = (
        "expander",
        "harvester",
        "hunter",
    ),
    matchup_stats: Sequence[OP.MatchupStats] | None = None,
    hard_config: HS.HardStateConfig | None = None,
    pfsp_replan_interval_updates: int = DEFAULT_PFSP_REPLAN_INTERVAL_UPDATES,
) -> S10K.Stage10CheckpointBundle:
    """Upgrade Stage 9 into a session fixed until its first PFSP boundary."""
    from training import checkpoint as K

    if type(base) is not K.CheckpointBundle:
        raise TypeError("base must be a training.checkpoint.CheckpointBundle")
    _require_stage9_base(base)
    if not isinstance(archive_manifest, OP.OpponentArchiveManifest):
        raise TypeError("archive_manifest must be an OpponentArchiveManifest")
    if mixture_config is None:
        mixture_config = OP.OpponentMixtureConfig()
    if not isinstance(mixture_config, OP.OpponentMixtureConfig):
        raise TypeError("mixture_config must be an OpponentMixtureConfig")
    if hard_config is None:
        hard_config = HS.HardStateConfig()
    if not isinstance(hard_config, HS.HardStateConfig):
        raise TypeError("hard_config must be a HardStateConfig")
    scripts = _normalize_scripts(scripted_opponents)
    stats = _normalize_stats(matchup_stats)
    known_archive_ids = {entry.checkpoint_id for entry in archive_manifest.entries}
    unknown_stats = sorted(
        {value.checkpoint_id for value in stats} - known_archive_ids
    )
    if unknown_stats:
        raise ValueError(f"matchup stats reference unknown archive IDs: {unknown_stats}")

    # Validate every immutable external actor before accepting the session.
    OP.validate_archive_root(archive_manifest, archive_root)
    plan = OP.plan_opponent_groups(
        _batch_size(base),
        archive_manifest,
        scripts,
        matchup_stats=stats,
        config=mixture_config,
    )
    hard_seed = HS.HardSeedReservoir(snapshot=None, eligible_seen=0)
    failure = HS.FailureContinuationReservoir(snapshot=None, eligible_seen=0)
    bundle = S10K.Stage10CheckpointBundle(
        base=base,
        archive_manifest=archive_manifest,
        mixture_config=mixture_config,
        group_plan=plan,
        scripted_opponents=scripts,
        matchup_stats=stats,
        hard_config=hard_config,
        hard_seed=hard_seed,
        failure=failure,
        pending_matchup_stats=(),
        pfsp_replan_interval_updates=pfsp_replan_interval_updates,
        last_pfsp_replan_update=_update_step(base),
    )
    bundle = S10K.bind_base_metadata(bundle)
    validate_session(bundle)
    return bundle


def rebind_archive(
    session: S10K.Stage10CheckpointBundle,
    archive_manifest: OP.OpponentArchiveManifest,
    *,
    archive_root,
) -> S10K.Stage10CheckpointBundle:
    """Adopt a strict immutable archive expansion at an update boundary.

    Rebinding is deliberately monotonic: every previously bound entry must
    remain byte-for-byte identical and at least one new checkpoint ID must be
    added. This keeps every hard-state provenance record valid. Existing
    committed and pending matchup counters remain unchanged, while omitted
    records for newly added IDs give them the ordinary PFSP cold-start weight.
    The group allocation is refreshed immediately without moving the periodic
    PFSP replan clock.
    """

    if type(session) is not S10K.Stage10CheckpointBundle:
        raise TypeError("session must be a Stage10CheckpointBundle")
    if not isinstance(archive_manifest, OP.OpponentArchiveManifest):
        raise TypeError("archive_manifest must be an OpponentArchiveManifest")
    validate_session(session)

    previous = {
        entry.checkpoint_id: entry for entry in session.archive_manifest.entries
    }
    expanded = {
        entry.checkpoint_id: entry for entry in archive_manifest.entries
    }
    removed = sorted(set(previous) - set(expanded))
    if removed:
        raise ValueError(
            "archive rebind may not remove checkpoint IDs: " + repr(removed)
        )
    changed = sorted(
        checkpoint_id
        for checkpoint_id, entry in previous.items()
        if expanded[checkpoint_id] != entry
    )
    if changed:
        raise ValueError(
            "archive rebind may not replace or mutate existing entries: "
            + repr(changed)
        )
    added = sorted(set(expanded) - set(previous))
    if not added:
        raise ValueError("archive rebind must add at least one new checkpoint ID")
    if len(archive_manifest.entries) > session.mixture_config.archive_capacity:
        raise ValueError("expanded archive exceeds mixture config capacity")

    # This authenticates every old and new actor under the same confined root.
    # Since the old entries are exact members of the new manifest, validating
    # the expansion also revalidates the complete previously bound archive.
    OP.validate_archive_root(archive_manifest, archive_root)
    group_plan = OP.plan_opponent_groups(
        _batch_size(session.base),
        archive_manifest,
        session.scripted_opponents,
        matchup_stats=session.matchup_stats,
        config=session.mixture_config,
    )
    rebound = dataclasses.replace(
        session,
        archive_manifest=archive_manifest,
        group_plan=group_plan,
    )
    rebound = S10K.bind_base_metadata(rebound)
    validate_session(rebound)
    return rebound


def validate_session(
    session: S10K.Stage10CheckpointBundle,
    *,
    archive_root=None,
) -> None:
    """Validate all in-memory bindings and optionally all external actors."""
    if type(session) is not S10K.Stage10CheckpointBundle:
        raise TypeError("session must be a Stage10CheckpointBundle")
    _require_stage9_base(session.base)
    scripts = _normalize_scripts(session.scripted_opponents)
    stats = _normalize_stats(session.matchup_stats)
    pending = _normalize_stats(session.pending_matchup_stats)
    if (
        scripts != session.scripted_opponents
        or stats != session.matchup_stats
        or pending != session.pending_matchup_stats
    ):
        raise ValueError("Stage 10 scripts and matchup stats must be canonical")
    expected_plan = OP.plan_opponent_groups(
        _batch_size(session.base),
        session.archive_manifest,
        scripts,
        matchup_stats=stats,
        config=session.mixture_config,
    )
    if (
        session.group_plan.groups != expected_plan.groups
        or session.group_plan.version != expected_plan.version
        or session.group_plan.sha256 != expected_plan.sha256
        or not np.array_equal(
            session.group_plan.trainable_mask, expected_plan.trainable_mask
        )
    ):
        raise ValueError("checkpointed opponent group plan is not reproducible")
    known = {
        OP.LATEST_ACTOR_ID,
        *(entry.checkpoint_id for entry in session.archive_manifest.entries),
        *session.scripted_opponents,
    }
    HS.validate_reservoirs(
        session.hard_seed,
        session.failure,
        session.hard_config,
        session.base.pool,
        session.base.env,
        known_opponent_ids=known,
    )
    if session.base.opponent_archive_metadata != S10K.base_metadata(session):
        raise ValueError("base checkpoint Stage 10 metadata binding is stale")
    if archive_root is not None:
        OP.validate_archive_root(session.archive_manifest, archive_root)


def build_executables(
    session: S10K.Stage10CheckpointBundle,
    *,
    archive_root,
) -> Stage10Executables:
    """Build the grouped collector and masked learner for one fixed session."""
    validate_session(session)
    archived_trees = OP.validate_archive_root(
        session.archive_manifest, archive_root
    )
    archived_params = {
        entry.checkpoint_id: tree
        for entry, tree in zip(
            session.archive_manifest.entries, archived_trees, strict=True
        )
    }
    curriculum_config = CU.config_from_curriculum_state(
        session.base.curriculum_state
    )
    return Stage10Executables(
        collect=PC.make_grouped_collector(
            session.base.env,
            session.base.config.rollout_length,
            session.base.config,
            curriculum_config=curriculum_config,
        ),
        update=L.make_population_ppo_update(session.base.config),
        archived_params=MappingProxyType(archived_params),
        callable_contract_sha256=callable_contract_sha256(session),
        group_plan_sha256=session.group_plan.sha256,
        archive_manifest_sha256=OP.manifest_sha256(session.archive_manifest),
        runtime_session_sha256=runtime_session_sha256(session),
    )


def refresh_executables(
    session: S10K.Stage10CheckpointBundle,
    executables: Stage10Executables,
    *,
    archive_root,
) -> Stage10Executables:
    """Refresh plan/archive bindings while preserving compiled callables.

    This is the boundary operation for PFSP re-plans and compatible archive
    growth. It rejects any change to closure-captured inputs; callers must use
    :func:`build_executables` when that static contract changes.
    """
    if type(executables) is not Stage10Executables:
        raise TypeError("executables must be Stage10Executables")
    validate_session(session)
    expected_contract = callable_contract_sha256(session)
    if executables.callable_contract_sha256 != expected_contract:
        raise ValueError(
            "Stage 10 callable contract changed; rebuild executables"
        )
    archive_digest = OP.manifest_sha256(session.archive_manifest)
    if executables.archive_manifest_sha256 == archive_digest:
        archived_params = executables.archived_params
    else:
        archived_trees = OP.validate_archive_root(
            session.archive_manifest, archive_root
        )
        archived_params = MappingProxyType(
            {
                entry.checkpoint_id: tree
                for entry, tree in zip(
                    session.archive_manifest.entries,
                    archived_trees,
                    strict=True,
                )
            }
        )
    return dataclasses.replace(
        executables,
        archived_params=archived_params,
        group_plan_sha256=session.group_plan.sha256,
        archive_manifest_sha256=archive_digest,
        runtime_session_sha256=runtime_session_sha256(session),
    )


def _scalar_diagnostics(diagnostics) -> dict[str, float]:
    result = {}
    for name, value in zip(diagnostics._fields, diagnostics, strict=True):
        array = np.asarray(jax.device_get(value))
        if array.shape != ():
            raise ValueError(f"PPO diagnostic {name} must be scalar")
        scalar = float(array)
        if not math.isfinite(scalar):
            raise FloatingPointError(
                f"PPO diagnostic {name} is non-finite: {scalar}"
            )
        result[name] = scalar
    return result


def matchup_delta_from_rollout(
    rollout: PC.PopulationRollout,
    archive_manifest: OP.OpponentArchiveManifest,
) -> tuple[OP.MatchupStats, ...]:
    """Aggregate completed full-game historical outcomes on the device.

    W/L/D is from the learner-controlled seat. Opening-curriculum cutoffs,
    latest self-play, and scripts are excluded. Outcomes are attributed to the
    historical assignment controlling the completion transition. Because the
    Stage 8--10 curricula deliberately rebind injected continuations, these
    are population-training outcomes rather than clean whole-game evaluation
    evidence; promotion continues to use its separate full-game runner.
    """

    if not isinstance(rollout, PC.PopulationRollout):
        raise TypeError("rollout must be a PopulationRollout")
    if not isinstance(archive_manifest, OP.OpponentArchiveManifest):
        raise TypeError("archive_manifest must be an OpponentArchiveManifest")
    entries = archive_manifest.entries
    archive_index = {
        entry.checkpoint_id: index for index, entry in enumerate(entries)
    }
    batch_size = len(rollout.opponent_ids)
    seats = np.asarray(rollout.learner_seats)
    if seats.shape != (batch_size,) or seats.dtype != np.dtype(np.int8):
        raise TypeError("rollout learner_seats must be an int8 batch vector")
    if len(entries) == 0:
        return ()

    lane_entry = np.asarray(
        [archive_index.get(value, -1) for value in rollout.opponent_ids],
        dtype=np.int32,
    )
    historical = lane_entry >= 0
    if np.any(historical & ~np.isin(seats, (0, 1))):
        raise ValueError("historical rollout lanes require learner seat 0 or 1")

    steps = rollout.chunk.steps
    reset = steps.reset
    opening = steps.opening_episode
    winners = steps.winners
    if reset.ndim != 2:
        raise ValueError("rollout reset must have shape (T, B)")
    expected_shape = (reset.shape[0], batch_size)
    if reset.shape != expected_shape:
        raise ValueError("rollout reset must have shape (T, B)")
    if opening.shape != expected_shape or winners.shape != expected_shape:
        raise ValueError("rollout outcome fields must share shape (T, B)")
    if reset.dtype != jax.numpy.bool_ or opening.dtype != jax.numpy.bool_:
        raise TypeError("rollout reset/opening_episode must have bool dtype")
    if not jax.numpy.issubdtype(winners.dtype, jax.numpy.integer):
        raise TypeError("rollout winners must have integer dtype")
    if reset.size > np.iinfo(np.int32).max:
        raise OverflowError("rollout is too large for exact int32 aggregation")

    lane_entry_device = jax.numpy.asarray(lane_entry, dtype=jax.numpy.int32)
    historical_device = lane_entry_device >= jax.numpy.int32(0)
    seats_device = jax.numpy.asarray(seats, dtype=jax.numpy.int32)
    completed = reset & ~opening & historical_device[None, :]
    valid_winner = (
        (winners == jax.numpy.int32(-1))
        | (winners == jax.numpy.int32(0))
        | (winners == jax.numpy.int32(1))
    )
    invalid_count = jax.numpy.sum(
        completed & ~valid_winner, dtype=jax.numpy.int32
    )
    outcome_by_lane = jax.numpy.stack(
        (
            jax.numpy.sum(
                completed & (winners == seats_device[None, :]),
                axis=0,
                dtype=jax.numpy.int32,
            ),
            jax.numpy.sum(
                completed & (winners == (1 - seats_device)[None, :]),
                axis=0,
                dtype=jax.numpy.int32,
            ),
            jax.numpy.sum(
                completed & (winners == jax.numpy.int32(-1)),
                axis=0,
                dtype=jax.numpy.int32,
            ),
        ),
        axis=1,
    )
    weights = jax.nn.one_hot(
        jax.numpy.maximum(lane_entry_device, 0),
        len(entries),
        dtype=jax.numpy.int32,
    ) * historical_device[:, None].astype(jax.numpy.int32)
    counts, invalid = jax.device_get(
        (weights.T @ outcome_by_lane, invalid_count)
    )
    if int(np.asarray(invalid)):
        raise ValueError("a completed historical game has an invalid winner")

    result = []
    for entry, (wins, losses, draws) in zip(
        entries, np.asarray(counts), strict=True
    ):
        values = (int(wins), int(losses), int(draws))
        if any(values):
            result.append(OP.MatchupStats(entry.checkpoint_id, *values))
    return tuple(result)


def _advance_matchup_plan(
    session: S10K.Stage10CheckpointBundle,
    delta: tuple[OP.MatchupStats, ...],
    completed_update: int,
):
    """Return exact next PFSP metadata for one completed update boundary."""

    known_ids = tuple(
        entry.checkpoint_id for entry in session.archive_manifest.entries
    )
    pending = OP.merge_matchup_stats(
        session.pending_matchup_stats,
        delta,
        known_checkpoint_ids=known_ids,
    )
    elapsed = completed_update - session.last_pfsp_replan_update
    interval = session.pfsp_replan_interval_updates
    if elapsed <= 0 or elapsed > interval:
        raise RuntimeError("completed update crossed the PFSP replan schedule")
    if elapsed < interval:
        return (
            session.matchup_stats,
            pending,
            session.group_plan,
            session.last_pfsp_replan_update,
            False,
        )

    committed = OP.merge_matchup_stats(
        session.matchup_stats,
        pending,
        known_checkpoint_ids=known_ids,
    )
    plan = OP.plan_opponent_groups(
        _batch_size(session.base),
        session.archive_manifest,
        session.scripted_opponents,
        matchup_stats=committed,
        config=session.mixture_config,
    )
    return committed, (), plan, completed_update, True


def _protected_episode_sources(base, state, build_config, death_config):
    protected = np.zeros((_batch_size(base),), dtype=np.bool_)
    if death_config is not None:
        protected |= np.asarray(
            jax.device_get(DR.eligibility_by_lane(state, death_config)),
            dtype=np.bool_,
        )
    if build_config is not None:
        build_eligible = np.asarray(
            jax.device_get(BR.eligibility_by_lane(state, base.env)),
            dtype=np.bool_,
        )
        if build_config.full_game_only:
            build_eligible = build_eligible & ~np.asarray(
                jax.device_get(state.opening_episode), dtype=np.bool_
            )
        protected |= build_eligible
    return protected


def run_update(
    session: S10K.Stage10CheckpointBundle,
    executables: Stage10Executables | None = None,
    *,
    archive_root=None,
    materialize_metrics: bool = True,
) -> Stage10UpdateResult:
    """Collect grouped opponents, mine continuations, and run masked PPO."""
    if type(materialize_metrics) is not bool:
        raise TypeError("materialize_metrics must be a bool")
    if executables is None:
        if archive_root is None:
            raise ValueError("archive_root is required when building executables")
        executables = build_executables(session, archive_root=archive_root)
    if type(executables) is not Stage10Executables:
        raise TypeError("executables must be Stage10Executables")
    if executables.group_plan_sha256 != session.group_plan.sha256:
        raise ValueError("executables were built for another opponent plan")
    if (
        executables.archive_manifest_sha256
        != OP.manifest_sha256(session.archive_manifest)
    ):
        raise ValueError("executables were built for another opponent archive")
    if executables.runtime_session_sha256 != runtime_session_sha256(session):
        raise ValueError("executables were built for another Stage 10 runtime session")

    base = session.base
    completed_update = _update_step(base)
    curriculum_config = CU.config_from_curriculum_state(base.curriculum_state)
    build_config = BR.config_from_curriculum_state(base.curriculum_state)
    death_config = DR.config_from_curriculum_state(base.curriculum_state)
    runtime = CU.runtime_for_environment_steps(
        curriculum_config, _environment_steps(base), base.config.gamma
    )
    opponent_ids, learner_seats = population_assignments(session.group_plan)

    total_start = time.perf_counter()
    collect_start = time.perf_counter()
    collector_state = base.collector_state
    build_reservoir = base.build_reservoir
    death_reservoir = base.deathtouch_reservoir
    build_mix_metrics = None
    death_mix_metrics = None

    # Preserve the Stage 9 then Stage 8 precedence used by the existing driver.
    assert death_config is not None and type(death_reservoir) is DR.DeathtouchReservoir
    collector_state, death_reservoir, death_mix_metrics = DR.mix_into_state(
        death_reservoir,
        collector_state,
        base.pool,
        base.env,
        death_config,
        seed=base.run_provenance.initial_seed,
        update_step=completed_update,
    )
    assert build_config is not None and type(build_reservoir) is BR.BuildReservoir
    collector_state, build_reservoir, build_mix_metrics = BR.mix_into_state(
        build_reservoir,
        collector_state,
        base.pool,
        base.env,
        build_config,
        seed=base.run_provenance.initial_seed,
        update_step=completed_update,
        protected_lanes=DR.eligibility_by_lane(collector_state, death_config),
    )
    protected = _protected_episode_sources(
        base, collector_state, build_config, death_config
    )
    hard_prepare_start = time.perf_counter()
    hard_prepared = HS.prepare_hard_state_update(
        session.hard_seed,
        session.failure,
        session.hard_config,
        base.pool,
        base.env,
        known_opponent_ids={
            OP.LATEST_ACTOR_ID,
            *(entry.checkpoint_id for entry in session.archive_manifest.entries),
            *session.scripted_opponents,
        },
    )
    hard_prepare_seconds = time.perf_counter() - hard_prepare_start
    (
        collector_state,
        rebound_ids,
        rebound_seats,
        hard_seed,
        failure,
        hard_mix_metrics,
    ) = HS.mix_into_state(
        session.hard_seed,
        session.failure,
        collector_state,
        base.pool,
        base.env,
        session.hard_config,
        opponent_ids=opponent_ids,
        learner_seats=learner_seats,
        seed=base.run_provenance.initial_seed,
        update_step=completed_update,
        protected_lanes=protected,
        prepared=hard_prepared,
    )
    if rebound_ids != opponent_ids or not np.array_equal(
        rebound_seats, learner_seats
    ):
        raise RuntimeError("hard-state replay changed fixed opponent assignments")
    rollout_start = collector_state
    grouped_collect_start = time.perf_counter()
    rollout = PC.collect_population_rollout(
        executables.collect,
        session.group_plan,
        learner_params=base.learner_state.actor_params,
        archived_params=executables.archived_params,
        critic_params=base.learner_state.critic_params,
        collector_state=rollout_start,
        pool=base.pool,
        runtime=runtime,
    )
    jax.block_until_ready(rollout.chunk)
    grouped_collector_seconds = time.perf_counter() - grouped_collect_start
    collector_seconds = time.perf_counter() - collect_start

    build_reservoir = BR.update_from_state(
        build_reservoir,
        rollout.chunk.final_state,
        base.pool,
        base.env,
        build_config,
        seed=base.run_provenance.initial_seed,
        update_step=completed_update,
    )
    death_reservoir = DR.update_from_state(
        death_reservoir,
        rollout.chunk.final_state,
        base.pool,
        base.env,
        death_config,
        seed=base.run_provenance.initial_seed,
        update_step=completed_update,
    )
    hard_mining_start = time.perf_counter()
    hard_seed, failure, mining_metrics = HS.mine_from_rollout(
        hard_seed,
        failure,
        rollout_start,
        rollout.chunk,
        base.pool,
        base.env,
        session.hard_config,
        opponent_ids=opponent_ids,
        learner_seats=learner_seats,
        seed=base.run_provenance.initial_seed,
        update_step=completed_update,
        prepared=hard_prepared,
    )
    hard_mining_seconds = time.perf_counter() - hard_mining_start

    learner_start = time.perf_counter()
    learner_state, diagnostics = executables.update(
        base.learner_state,
        rollout.chunk,
        rollout.actor_training_mask,
    )
    jax.block_until_ready((learner_state, diagnostics))
    learner_seconds = time.perf_counter() - learner_start
    diagnostic_values = _scalar_diagnostics(diagnostics)

    next_base = dataclasses.replace(
        base,
        learner_state=learner_state,
        collector_state=rollout.chunk.final_state,
        build_reservoir=build_reservoir,
        deathtouch_reservoir=death_reservoir,
    )
    next_update = _update_step(next_base)
    if next_update != completed_update + 1:
        raise RuntimeError("population PPO must complete exactly one update")
    matchup_delta = matchup_delta_from_rollout(
        rollout, session.archive_manifest
    )
    (
        matchup_stats,
        pending_matchup_stats,
        next_group_plan,
        last_pfsp_replan_update,
        replanned,
    ) = _advance_matchup_plan(session, matchup_delta, next_update)
    next_session = dataclasses.replace(
        session,
        base=next_base,
        hard_seed=hard_seed,
        failure=failure,
        matchup_stats=matchup_stats,
        pending_matchup_stats=pending_matchup_stats,
        group_plan=next_group_plan,
        last_pfsp_replan_update=last_pfsp_replan_update,
    )
    next_session = S10K.bind_base_metadata(next_session)
    total_seconds = time.perf_counter() - total_start
    environment_steps = _batch_size(base) * base.config.rollout_length
    counts = session.group_plan.category_counts
    trainable_per_seat = np.sum(
        session.group_plan.trainable_mask, axis=0, dtype=np.int64
    )
    group_lane_counts = [int(group["lanes"]) for group in rollout.groups]
    small_group_lanes = sum(count for count in group_lane_counts if count < 32)
    metrics: dict[str, Any] = {
        "version": STAGE10_TRAINING_VERSION,
        "environment_steps_this_update": environment_steps,
        "collector_seconds": collector_seconds,
        "grouped_collector_seconds": grouped_collector_seconds,
        "episode_source_seconds": grouped_collect_start - collect_start,
        "hard_state_prepare_seconds": hard_prepare_seconds,
        "hard_state_mining_seconds": hard_mining_seconds,
        "learner_seconds": learner_seconds,
        "total_seconds": total_seconds,
        "environment_steps_per_second": environment_steps / total_seconds,
        "population": {
            "group_plan_sha256": session.group_plan.sha256,
            "archive_manifest_sha256": OP.manifest_sha256(
                session.archive_manifest
            ),
            "category_lane_counts": counts,
            "category_lane_fractions": {
                name: count / session.group_plan.batch_size
                for name, count in counts.items()
            },
            "trainable_lanes_by_seat": [
                int(trainable_per_seat[0]), int(trainable_per_seat[1])
            ],
            "actor_samples": int(
                np.sum(session.group_plan.trainable_mask)
                * base.config.rollout_length
            ),
            "collector_invocations": len(group_lane_counts),
            "group_lane_counts": group_lane_counts,
            "distinct_group_lane_counts": sorted(set(group_lane_counts)),
            "minimum_group_lanes": min(group_lane_counts),
            "maximum_group_lanes": max(group_lane_counts),
            "lanes_in_groups_below_32": small_group_lanes,
            "fraction_in_groups_below_32": (
                small_group_lanes / session.group_plan.batch_size
            ),
            "groups": list(rollout.groups),
        },
        "matchup": {
            "delta": [value.to_dict() for value in matchup_delta],
            "pending": [
                value.to_dict() for value in next_session.pending_matchup_stats
            ],
            "committed": [
                value.to_dict() for value in next_session.matchup_stats
            ],
            "replanned": replanned,
            "replan_interval_updates": (
                next_session.pfsp_replan_interval_updates
            ),
            "last_replan_update": next_session.last_pfsp_replan_update,
            "previous_group_plan_sha256": session.group_plan.sha256,
            "next_group_plan_sha256": next_session.group_plan.sha256,
            "pfsp_probabilities": list(
                OP.pfsp_probabilities(
                    next_session.archive_manifest.entries,
                    next_session.matchup_stats,
                )
            ),
        },
        "hard_state_mix": hard_mix_metrics,
        "hard_state_mining": mining_metrics,
        "curriculum": {
            "opening_probability": float(runtime.opening_probability),
            "pbrs_scale": float(runtime.pbrs_scale),
            "gamma": float(runtime.gamma),
        },
    }
    if materialize_metrics:
        metrics["rollout"] = OM.summarize_rollout(
            rollout.chunk, include_opening_diagnostics=True
        )
        metrics["diagnostics"] = diagnostic_values
        metrics["build"] = BM.summarize_build_rollout(
            rollout.chunk,
            learner_diagnostics=diagnostics,
            mixture_metrics=build_mix_metrics,
        )
        metrics["deathtouch"] = DM.summarize_deathtouch_rollout(
            rollout.chunk,
            mixture_metrics=death_mix_metrics,
            window_start=death_config.window_start,
            window_end=death_config.window_end,
        )
    return Stage10UpdateResult(
        session=next_session,
        rollout=rollout,
        diagnostics=diagnostics,
        metrics=metrics,
        replanned=replanned,
    )


def run_updates(
    session: S10K.Stage10CheckpointBundle,
    num_updates: int,
    *,
    executables: Stage10Executables | None = None,
    archive_root=None,
    callback: Callable[[Stage10UpdateResult], None] | None = None,
) -> Stage10RunResult:
    if type(num_updates) is not int or num_updates < 0:
        raise ValueError("num_updates must be a nonnegative integer")
    updates_until_replan = session.pfsp_replan_interval_updates - (
        _update_step(session.base) - session.last_pfsp_replan_update
    )
    if num_updates > updates_until_replan:
        raise ValueError(
            "run_updates cannot cross a PFSP replan boundary; stop at the "
            "boundary and refresh Stage10Executables"
        )
    if executables is None:
        if archive_root is None:
            raise ValueError("archive_root is required when building executables")
        executables = build_executables(session, archive_root=archive_root)
    last = None
    for index in range(num_updates):
        result = run_update(session, executables)
        session = result.session
        if callback is not None:
            callback(result)
        if index + 1 == num_updates:
            last = result
        else:
            del result
    return Stage10RunResult(
        session=session,
        updates_executed=num_updates,
        last_update=last,
    )
