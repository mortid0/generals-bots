"""Stage 8 build-opportunity continuation reservoir.

The reservoir is deliberately a host-boundary facility.  Qualifying lanes are
captured only from a complete :class:`training.collector.CollectorState` with
``snapshot_lanes`` and are mixed back only with ``inject_snapshot_lanes``.
Consequently physical state, both observations and memories, collector RNG,
D4, episode metadata, and diagnostic trackers remain one indivisible context.

Reservoir replacement is ordinary Algorithm R.  Its random choices and lane
mixing permutations come from a small SHA-256 based sampler domain-separated
by the immutable run seed, completed update number, operation, and stream
index.  It consumes neither collector action keys nor the learner's update
key, and replaying an update from an exact checkpoint makes the same choices.
"""
from __future__ import annotations

import dataclasses
import hashlib
import math
import struct
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from generals.core.env import GeneralsEnv
from generals.core.game import GameState
from training import collector as R
from training import curriculum as CU
from training import features as F
from training import memory as M
from training import wire as W


BUILD_CURRICULUM_VERSION = 1
BUILD_RESERVOIR_VERSION = 1

_NUM_PLAYERS = 2
_MAX_UINT64 = (1 << 64) - 1
_RANDOM_DOMAIN = b"generals-bots-build-reservoir-v1\0"
_ALGORITHM_R_DOMAIN = b"algorithm-r\0"
_MIX_SOURCE_DOMAIN = b"mix-source\0"
_MIX_TARGET_DOMAIN = b"mix-target\0"


@dataclass(frozen=True)
class BuildOpportunityConfig:
    """Checkpoint-bound Stage 8 reservoir and seeding configuration."""

    capacity: int = 4096
    target_lane_fraction: float = 0.15
    full_game_only: bool = True
    seed_min_size: int = 128
    seed_max_steps: int = 160

    def __post_init__(self) -> None:
        for name in ("capacity", "seed_min_size", "seed_max_steps"):
            value = getattr(self, name)
            if type(value) is not int:
                raise TypeError(f"{name} must be an integer")
            if value <= 0:
                raise ValueError(f"{name} must be positive")
        if self.seed_min_size > self.capacity:
            raise ValueError("seed_min_size must not exceed reservoir capacity")
        if type(self.target_lane_fraction) not in (int, float):
            raise TypeError("target_lane_fraction must be a finite number")
        target = float(self.target_lane_fraction)
        if not math.isfinite(target):
            raise ValueError("target_lane_fraction must be finite")
        if not 0.0 < target <= 1.0:
            raise ValueError("target_lane_fraction must be in (0, 1]")
        if type(self.full_game_only) is not bool:
            raise TypeError("full_game_only must be a bool")

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, value: dict) -> "BuildOpportunityConfig":
        if type(value) is not dict:
            raise TypeError("build opportunity config must be an object")
        expected = {field.name for field in dataclasses.fields(cls)}
        actual = set(value)
        if actual != expected:
            raise ValueError(
                "build opportunity config fields mismatch: "
                f"missing={sorted(expected - actual)}, "
                f"extra={sorted(actual - expected)}"
            )
        return cls(**value)


@dataclass(frozen=True)
class BuildReservoir:
    """A bounded batch of exact collector continuations and stream counters."""

    snapshot: R.CollectorSnapshot | None
    eligible_seen: int
    injected_lanes: int = 0
    discarded_attributions: int = 0

    def __post_init__(self) -> None:
        if self.snapshot is not None and not isinstance(
            self.snapshot, R.CollectorSnapshot
        ):
            raise TypeError("reservoir snapshot must be a CollectorSnapshot or None")
        for name in (
            "eligible_seen",
            "injected_lanes",
            "discarded_attributions",
        ):
            value = getattr(self, name)
            if type(value) is not int:
                raise TypeError(f"reservoir {name} must be an integer")
            if not 0 <= value <= _MAX_UINT64:
                raise ValueError(f"reservoir {name} must be a uint64")

        if self.snapshot is None:
            if (
                self.eligible_seen != 0
                or self.injected_lanes != 0
                or self.discarded_attributions != 0
            ):
                raise ValueError(
                    "an empty reservoir must have zero counters"
                )
            return

        size = R._validate_collector_state(self.snapshot.state)
        if self.eligible_seen < size:
            raise ValueError(
                "reservoir eligible_seen must be at least its snapshot size"
            )
        versions = {
            "snapshot": (
                self.snapshot.snapshot_version,
                R.SNAPSHOT_VERSION,
            ),
            "collector state": (
                self.snapshot.collector_state_version,
                R.COLLECTOR_STATE_VERSION,
            ),
            "wire ABI": (
                self.snapshot.wire_abi_version,
                W.WIRE_ABI_VERSION,
            ),
            "memory ABI": (
                self.snapshot.memory_abi_version,
                M.MEMORY_ABI_VERSION,
            ),
        }
        for name, (actual, expected) in versions.items():
            if type(actual) is not int or actual != expected:
                raise ValueError(
                    f"reservoir {name} version mismatch: "
                    f"got {actual!r}, expected {expected}"
                )

    @property
    def size(self) -> int:
        if self.snapshot is None:
            return 0
        return int(self.snapshot.state.game_state.armies.shape[0])


def default_stage8_curriculum_state(
    opening_config: CU.OpeningCurriculumConfig | None = None,
) -> dict:
    """Return canonical Stage 8 curriculum metadata with default build config."""
    if opening_config is None:
        opening_config = CU.OpeningCurriculumConfig()
    if not isinstance(opening_config, CU.OpeningCurriculumConfig):
        raise TypeError("opening_config must be an OpeningCurriculumConfig")
    return {
        "version": CU.CURRICULUM_VERSION,
        "stage": 8,
        "enabled": True,
        "config": opening_config.to_dict(),
        "build": {
            "version": BUILD_CURRICULUM_VERSION,
            "config": BuildOpportunityConfig().to_dict(),
        },
    }


def config_from_curriculum_state(value) -> BuildOpportunityConfig | None:
    """Validate curriculum metadata and return its Stage 8 build config.

    Canonical Stage 6 and Stage 7 metadata remain valid but have no build
    reservoir component, so they return ``None``.
    """
    if type(value) is not dict:
        raise TypeError("curriculum_state must be an object")
    stage = value.get("stage")
    if type(stage) is not int:
        raise TypeError("curriculum_state.stage must be an integer")
    if stage in (6, 7):
        CU.config_from_curriculum_state(value)
        return None
    if stage not in (8, 9):
        raise ValueError(
            f"build curriculum stage must be 6, 7, 8, or 9; got {stage}"
        )

    expected = {"version", "stage", "enabled", "config", "build"}
    if stage == 9:
        expected.add("deathtouch")
    actual = set(value)
    if actual != expected:
        raise ValueError(
            "Stage 8 curriculum_state fields mismatch: "
            f"missing={sorted(expected - actual)}, "
            f"extra={sorted(actual - expected)}"
        )
    if type(value["version"]) is not int or value["version"] != CU.CURRICULUM_VERSION:
        raise ValueError(
            "curriculum version mismatch: "
            f"got {value['version']!r}, expected {CU.CURRICULUM_VERSION}"
        )
    if type(value["enabled"]) is not bool or not value["enabled"]:
        raise ValueError(
            f"Stage {stage} curriculum_state.enabled must be true"
        )
    CU.OpeningCurriculumConfig.from_dict(value["config"])

    build = value["build"]
    if type(build) is not dict:
        raise TypeError("curriculum_state.build must be an object")
    expected_build = {"version", "config"}
    actual_build = set(build)
    if actual_build != expected_build:
        raise ValueError(
            "Stage 8 build curriculum fields mismatch: "
            f"missing={sorted(expected_build - actual_build)}, "
            f"extra={sorted(actual_build - expected_build)}"
        )
    if (
        type(build["version"]) is not int
        or build["version"] != BUILD_CURRICULUM_VERSION
    ):
        raise ValueError(
            "build curriculum version mismatch: "
            f"got {build['version']!r}, expected {BUILD_CURRICULUM_VERSION}"
        )
    return BuildOpportunityConfig.from_dict(build["config"])


def _validate_env(env: GeneralsEnv) -> None:
    if not isinstance(env, GeneralsEnv):
        raise TypeError("build reservoir environment must be a GeneralsEnv")
    if type(env.build_castles) is not bool:
        raise TypeError("environment build_castles must be a bool")


def eligibility_by_seat(
    state: R.CollectorState,
    env: GeneralsEnv,
) -> jnp.ndarray:
    """Return ``(B, 2)`` legal-build availability from exact actor context."""
    batch_size = R._validate_collector_state(state)
    _validate_env(env)
    if not env.build_castles:
        return jnp.zeros((batch_size, _NUM_PLAYERS), dtype=jnp.bool_)

    memories = state.observed_memories.memory
    seats = jnp.arange(_NUM_PLAYERS, dtype=jnp.int32)

    def one_game(frames, game_memories, grid_dims):
        return jax.vmap(
            lambda frame, memory, seat: jnp.any(
                F.actor_inputs(frame, memory, seat, grid_dims).build_mask
            )
        )(frames, game_memories, seats)

    return jax.vmap(one_game)(
        state.observations,
        memories,
        state.game_state.grid_dims,
    ).astype(jnp.bool_)


def eligibility_by_lane(
    state: R.CollectorState,
    env: GeneralsEnv,
) -> jnp.ndarray:
    """Return ``(B,)`` whether either actor has at least one legal build."""
    return jnp.any(eligibility_by_seat(state, env), axis=1)


def _qualifying_lanes(
    state: R.CollectorState,
    env: GeneralsEnv,
    config: BuildOpportunityConfig,
) -> jnp.ndarray:
    eligible = eligibility_by_lane(state, env)
    if config.full_game_only:
        eligible = eligible & ~state.opening_episode
    return eligible


def _validate_seed_and_step(seed: int, update_step: int) -> None:
    if type(seed) is not int:
        raise TypeError("reservoir seed must be an integer")
    if not 0 <= seed < (1 << 32):
        raise ValueError("reservoir seed must be a uint32")
    if type(update_step) is not int:
        raise TypeError("reservoir update_step must be an integer")
    if not 0 <= update_step <= _MAX_UINT64:
        raise ValueError("reservoir update_step must be a uint64")


def _random_digest(
    seed: int,
    update_step: int,
    domain: bytes,
    stream_index: int,
    rejection: int,
) -> int:
    digest = hashlib.sha256()
    digest.update(_RANDOM_DOMAIN)
    digest.update(domain)
    digest.update(struct.pack("<IQQ", seed, update_step, stream_index))
    digest.update(struct.pack("<Q", rejection))
    return int.from_bytes(digest.digest(), "little")


def _uniform_below(
    upper: int,
    *,
    seed: int,
    update_step: int,
    domain: bytes,
    stream_index: int,
) -> int:
    """Return an unbiased deterministic integer in ``[0, upper)``."""
    if type(upper) is not int or not 0 < upper <= _MAX_UINT64:
        raise ValueError("random upper bound must be in 1..2^64-1")
    limit = (1 << 256) - ((1 << 256) % upper)
    rejection = 0
    while True:
        candidate = _random_digest(
            seed,
            update_step,
            domain,
            stream_index,
            rejection,
        )
        if candidate < limit:
            return candidate % upper
        rejection += 1


def _sample_without_replacement(
    population_size: int,
    sample_size: int,
    *,
    seed: int,
    update_step: int,
    domain: bytes,
) -> np.ndarray:
    if type(population_size) is not int or population_size < 0:
        raise ValueError("population_size must be a nonnegative integer")
    if type(sample_size) is not int or not 0 <= sample_size <= population_size:
        raise ValueError("sample_size must be in 0..population_size")
    values = np.arange(population_size, dtype=np.int64)
    for index in range(sample_size):
        offset = _uniform_below(
            population_size - index,
            seed=seed,
            update_step=update_step,
            domain=domain,
            stream_index=index,
        )
        selected = index + offset
        values[index], values[selected] = values[selected], values[index]
    return values[:sample_size]


def _concatenate_states(
    left: R.CollectorState | None,
    right: R.CollectorState,
) -> R.CollectorState:
    """Concatenate complete contexts, never reconstructing individual fields."""
    right_size = R._validate_collector_state(right)
    if right_size <= 0:
        raise ValueError("right collector state must contain at least one lane")
    if left is None:
        return right
    R._validate_collector_state(left)
    if jax.tree.structure(left) != jax.tree.structure(right):
        raise TypeError("collector state structures must match")

    def concatenate_leaf(left_value, right_value):
        if left_value.shape[1:] != right_value.shape[1:]:
            raise ValueError(
                "collector states must have matching trailing shapes: "
                f"got {left_value.shape} and {right_value.shape}"
            )
        if left_value.dtype != right_value.dtype:
            raise TypeError(
                "collector states must preserve dtypes: "
                f"got {left_value.dtype} and {right_value.dtype}"
            )
        return jnp.concatenate((left_value, right_value), axis=0)

    combined = jax.tree.map(concatenate_leaf, left, right)
    R._validate_collector_state(combined)
    return combined


def _copy_snapshot_with_state(
    saved: R.CollectorSnapshot,
    state: R.CollectorState,
) -> R.CollectorSnapshot:
    R._validate_collector_state(state)
    return dataclasses.replace(saved, state=state)


def _validated_reservoir_state(
    reservoir: BuildReservoir,
    config: BuildOpportunityConfig,
    pool: GameState,
    env: GeneralsEnv,
) -> R.CollectorState | None:
    # Exact identity is intentional: Stage 9's deathtouch reservoir has the
    # same core fields, but the two streams have different eligibility and
    # replacement invariants and must never be accepted interchangeably.
    if type(reservoir) is not BuildReservoir:
        raise TypeError("reservoir must be a BuildReservoir")
    if not isinstance(config, BuildOpportunityConfig):
        raise TypeError("config must be a BuildOpportunityConfig")
    if reservoir.size > config.capacity:
        raise ValueError("reservoir snapshot exceeds configured capacity")
    if reservoir.snapshot is None:
        return None
    if reservoir.size < config.capacity and reservoir.eligible_seen != reservoir.size:
        raise ValueError(
            "a reservoir below capacity must contain every eligible lane seen"
        )
    state = R.resume(reservoir.snapshot, pool, env)
    qualifying = np.asarray(jax.device_get(_qualifying_lanes(state, env, config)))
    if qualifying.shape != (reservoir.size,) or not np.all(qualifying):
        raise ValueError(
            "every reservoir continuation must be an eligible build opportunity"
        )
    return state


def validate_reservoir(
    reservoir: BuildReservoir,
    config: BuildOpportunityConfig,
    pool: GameState,
    env: GeneralsEnv,
) -> None:
    """Fail closed on capacity, binding, and opportunity eligibility."""
    _validated_reservoir_state(reservoir, config, pool, env)


def update_from_state(
    reservoir: BuildReservoir,
    state: R.CollectorState,
    pool: GameState,
    env: GeneralsEnv,
    config: BuildOpportunityConfig,
    *,
    seed: int,
    update_step: int,
) -> BuildReservoir:
    """Feed qualifying boundary lanes through deterministic Algorithm R."""
    _validate_seed_and_step(seed, update_step)
    R._validate_collector_state(state)
    existing_state = _validated_reservoir_state(
        reservoir, config, pool, env
    )
    qualifying = np.asarray(
        jax.device_get(_qualifying_lanes(state, env, config)), dtype=bool
    )
    candidate_lanes = np.flatnonzero(qualifying).astype(np.int64, copy=False)
    candidate_count = int(candidate_lanes.size)
    if candidate_count == 0:
        return reservoir
    if reservoir.eligible_seen > _MAX_UINT64 - candidate_count:
        raise OverflowError("reservoir eligible_seen would overflow uint64")

    old_size = reservoir.size
    current_size = old_size
    final_slot_sources: dict[int, int] = {}
    for offset, lane in enumerate(candidate_lanes):
        total_seen = reservoir.eligible_seen + offset + 1
        if current_size < config.capacity:
            slot = current_size
            current_size += 1
        else:
            slot = _uniform_below(
                total_seen,
                seed=seed,
                update_step=update_step,
                domain=_ALGORITHM_R_DOMAIN,
                stream_index=reservoir.eligible_seen + offset,
            )
            if slot >= config.capacity:
                continue
        # A later candidate may correctly replace a slot accepted earlier in
        # the same Algorithm-R stream. Only the final occupant is materialized.
        final_slot_sources[int(slot)] = int(lane)

    new_seen = reservoir.eligible_seen + candidate_count
    if not final_slot_sources:
        return BuildReservoir(
            snapshot=reservoir.snapshot,
            eligible_seen=new_seen,
            injected_lanes=reservoir.injected_lanes,
            discarded_attributions=reservoir.discarded_attributions,
        )

    ordered_slots = np.asarray(sorted(final_slot_sources), dtype=np.int64)
    ordered_sources = np.asarray(
        [final_slot_sources[int(slot)] for slot in ordered_slots],
        dtype=np.int64,
    )
    captured = R.snapshot_lanes(state, ordered_sources, pool, env)
    captured_state = captured.state

    append_mask = ordered_slots >= old_size
    append_positions = np.flatnonzero(append_mask).astype(np.int64, copy=False)
    if append_positions.size:
        append_state = R.select_collector_lanes(
            captured_state, append_positions
        )
        updated_state = _concatenate_states(existing_state, append_state)
    else:
        if existing_state is None:
            raise RuntimeError("non-append replacement requires an existing reservoir")
        updated_state = existing_state

    replace_positions = np.flatnonzero(~append_mask).astype(np.int64, copy=False)
    if replace_positions.size:
        replacement_slots = ordered_slots[replace_positions]
        replacement_state = R.select_collector_lanes(
            captured_state, replace_positions
        )
        updated_state = R.replace_collector_lanes(
            updated_state,
            replacement_slots,
            replacement_state,
        )

    if int(updated_state.game_state.armies.shape[0]) != current_size:
        raise RuntimeError("reservoir update produced an inconsistent size")
    binding = reservoir.snapshot if reservoir.snapshot is not None else captured
    updated_snapshot = _copy_snapshot_with_state(binding, updated_state)
    return BuildReservoir(
        snapshot=updated_snapshot,
        eligible_seen=new_seen,
        injected_lanes=reservoir.injected_lanes,
        discarded_attributions=reservoir.discarded_attributions,
    )


def mix_into_state(
    reservoir: BuildReservoir,
    state: R.CollectorState,
    pool: GameState,
    env: GeneralsEnv,
    config: BuildOpportunityConfig,
    *,
    seed: int,
    update_step: int,
    protected_lanes: jnp.ndarray | np.ndarray | None = None,
) -> tuple[R.CollectorState, BuildReservoir, dict[str, int | float]]:
    """Inject only the shortfall to the configured eligible-lane target.

    Natural eligibility is measured on the untouched incoming carry. Sources
    and targets are both sampled without replacement, and untargeted lanes are
    left bit-exact by ``inject_snapshot_lanes``.
    """
    _validate_seed_and_step(seed, update_step)
    batch_size = R._validate_collector_state(state)
    reservoir_state = _validated_reservoir_state(
        reservoir, config, pool, env
    )
    natural_mask = np.asarray(
        jax.device_get(_qualifying_lanes(state, env, config)), dtype=bool
    )
    if protected_lanes is None:
        protected = np.zeros((batch_size,), dtype=bool)
    else:
        protected = np.asarray(
            jax.device_get(protected_lanes), dtype=bool
        )
        if protected.shape != (batch_size,):
            raise ValueError(
                "protected_lanes must have shape "
                f"({batch_size},), got {protected.shape}"
            )
    natural_count = int(np.count_nonzero(natural_mask))
    target_count = min(
        batch_size,
        int(math.ceil(config.target_lane_fraction * batch_size)),
    )
    shortfall = max(target_count - natural_count, 0)
    ineligible_targets = np.flatnonzero(~natural_mask & ~protected).astype(
        np.int64, copy=False
    )
    actual = min(shortfall, reservoir.size, int(ineligible_targets.size))

    mixed_state = state
    discarded_attributions = 0
    if actual:
        if reservoir_state is None or reservoir.snapshot is None:
            raise RuntimeError("a nonempty reservoir must carry a snapshot")
        source_order = _sample_without_replacement(
            reservoir.size,
            actual,
            seed=seed,
            update_step=update_step,
            domain=_MIX_SOURCE_DOMAIN,
        )
        target_order = _sample_without_replacement(
            int(ineligible_targets.size),
            actual,
            seed=seed,
            update_step=update_step,
            domain=_MIX_TARGET_DOMAIN,
        )
        target_lanes = ineligible_targets[target_order]
        occupied = np.asarray(
            jax.device_get(state.build_tracker.occupied), dtype=bool
        )
        discarded_attributions = int(
            np.count_nonzero(occupied[target_lanes])
        )
        source_state = R.select_collector_lanes(
            reservoir_state, source_order
        )
        source_snapshot = _copy_snapshot_with_state(
            reservoir.snapshot, source_state
        )
        mixed_state = R.inject_snapshot_lanes(
            state,
            target_lanes,
            source_snapshot,
            pool,
            env,
        )

    if reservoir.injected_lanes > _MAX_UINT64 - actual:
        raise OverflowError("reservoir injected_lanes would overflow uint64")
    if (
        reservoir.discarded_attributions
        > _MAX_UINT64 - discarded_attributions
    ):
        raise OverflowError(
            "reservoir discarded_attributions would overflow uint64"
        )
    updated_reservoir = BuildReservoir(
        snapshot=reservoir.snapshot,
        eligible_seen=reservoir.eligible_seen,
        injected_lanes=reservoir.injected_lanes + actual,
        discarded_attributions=(
            reservoir.discarded_attributions + discarded_attributions
        ),
    )
    post_count = natural_count + actual
    metrics: dict[str, int | float] = {
        "reservoir_size": reservoir.size,
        "eligible_seen": reservoir.eligible_seen,
        "natural_eligible_lanes": natural_count,
        "natural_eligible_fraction": natural_count / batch_size,
        "target_eligible_lanes": target_count,
        "requested_injected_lanes": shortfall,
        "injected_lanes": actual,
        "discarded_attributions": discarded_attributions,
        "post_mix_eligible_lanes": post_count,
        "post_mix_eligible_fraction": post_count / batch_size,
        "cumulative_injected_lanes": updated_reservoir.injected_lanes,
        "cumulative_discarded_attributions": (
            updated_reservoir.discarded_attributions
        ),
    }
    if protected_lanes is not None:
        metrics["protected_lanes"] = int(np.count_nonzero(protected))
        metrics["available_injection_targets"] = int(
            ineligible_targets.size
        )
    return mixed_state, updated_reservoir, metrics
