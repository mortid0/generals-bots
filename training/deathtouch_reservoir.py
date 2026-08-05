"""Stage 9 turn-window continuation curriculum.

The deathtouch reservoir stores complete collector lanes captured from genuine
full-game trajectories whose pre-action turn lies in the configured window.
Like the Stage 8 build reservoir, it is deliberately host-boundary code:
captures use :func:`training.collector.snapshot_lanes` and mixtures use
:func:`training.collector.inject_snapshot_lanes`, so physical state, both
actors' wire/memory state, RNG, D4, episode metadata, and lifecycle trackers
remain indivisible.

Discarded pass-policy bootstrap lanes are an explicit snapshot prefix and are
retired deterministically by genuine learned-policy continuations. Replacement
then becomes ordinary Algorithm R. The small host sampler is shared with
:mod:`training.build_reservoir`, but every Stage 9 operation has a separate
domain so adding this curriculum consumes neither collector keys nor Stage 8's
deterministic random stream.
"""
from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from generals.core.env import GeneralsEnv
from generals.core.game import GameState
from training import build_reservoir as BR
from training import collector as R
from training import curriculum as CU
from training import memory as M
from training import wire as W


DEATHTOUCH_CURRICULUM_VERSION = 1
DEATHTOUCH_RESERVOIR_VERSION = 1

_MAX_UINT64 = (1 << 64) - 1
_ALGORITHM_R_DOMAIN = b"stage9-deathtouch-algorithm-r-v1\0"
_MIX_SOURCE_DOMAIN = b"stage9-deathtouch-mix-source-v1\0"
_MIX_TARGET_DOMAIN = b"stage9-deathtouch-mix-target-v1\0"


@dataclass(frozen=True)
class DeathtouchCurriculumConfig:
    """Checkpoint-bound turn-window sampling configuration.

    ``window_start`` and ``window_end`` are inclusive pre-action game turns.
    The default 750..850 interval gives the policy fifty turns on either side
    of the competition deathtouch threshold at turn 800.
    """

    capacity: int = 4096
    target_lane_fraction: float = 0.15
    window_start: int = 750
    window_end: int = 850
    full_game_only: bool = True
    seed_min_size: int = 128
    seed_chunk_steps: int = 50

    def __post_init__(self) -> None:
        for name in (
            "capacity",
            "window_start",
            "window_end",
            "seed_min_size",
            "seed_chunk_steps",
        ):
            value = getattr(self, name)
            if type(value) is not int:
                raise TypeError(f"{name} must be an integer")
        if self.capacity <= 0:
            raise ValueError("capacity must be positive")
        if self.window_start < 0:
            raise ValueError("window_start must be nonnegative")
        if self.window_end < self.window_start:
            raise ValueError("window_end must be at least window_start")
        if self.seed_min_size <= 0:
            raise ValueError("seed_min_size must be positive")
        if self.seed_min_size > self.capacity:
            raise ValueError("seed_min_size must not exceed capacity")
        if self.seed_chunk_steps <= 0:
            raise ValueError("seed_chunk_steps must be positive")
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
    def from_dict(cls, value: dict) -> "DeathtouchCurriculumConfig":
        if type(value) is not dict:
            raise TypeError("deathtouch curriculum config must be an object")
        expected = {field.name for field in dataclasses.fields(cls)}
        actual = set(value)
        if actual != expected:
            raise ValueError(
                "deathtouch curriculum config fields mismatch: "
                f"missing={sorted(expected - actual)}, "
                f"extra={sorted(actual - expected)}"
            )
        return cls(**value)


@dataclass(frozen=True)
class DeathtouchReservoir:
    """Exact turn-window continuations with explicit bootstrap provenance.

    ``eligible_seen`` counts only genuine learned-policy continuations.  The
    discarded pass-policy funnel is tracked separately by ``bootstrap_lanes``
    and occupies a contiguous prefix of the snapshot.  Genuine updates retire
    that prefix from the end before ordinary Algorithm R begins, ensuring no
    bootstrap lane survives merely because the reservoir is below capacity.
    """

    snapshot: R.CollectorSnapshot | None
    eligible_seen: int
    injected_lanes: int = 0
    discarded_attributions: int = 0
    bootstrap_lanes: int = 0

    def __post_init__(self) -> None:
        if self.snapshot is not None and not isinstance(
            self.snapshot, R.CollectorSnapshot
        ):
            raise TypeError(
                "deathtouch reservoir snapshot must be a "
                "CollectorSnapshot or None"
            )
        for name in (
            "eligible_seen",
            "injected_lanes",
            "discarded_attributions",
            "bootstrap_lanes",
        ):
            value = getattr(self, name)
            if type(value) is not int:
                raise TypeError(
                    f"deathtouch reservoir {name} must be an integer"
                )
            if not 0 <= value <= _MAX_UINT64:
                raise ValueError(
                    f"deathtouch reservoir {name} must be a uint64"
                )

        if self.snapshot is None:
            if any(
                (
                    self.eligible_seen,
                    self.injected_lanes,
                    self.discarded_attributions,
                    self.bootstrap_lanes,
                )
            ):
                raise ValueError(
                    "an empty deathtouch reservoir must have zero counters"
                )
            return

        size = R._validate_collector_state(self.snapshot.state)
        if self.bootstrap_lanes > size:
            raise ValueError(
                "deathtouch reservoir bootstrap_lanes must not exceed its "
                "snapshot size"
            )
        if self.eligible_seen < size - self.bootstrap_lanes:
            raise ValueError(
                "deathtouch reservoir eligible_seen must cover every stored "
                "genuine lane"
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
                    f"deathtouch reservoir {name} version mismatch: "
                    f"got {actual!r}, expected {expected}"
                )

    @property
    def size(self) -> int:
        if self.snapshot is None:
            return 0
        return int(self.snapshot.state.game_state.armies.shape[0])


def default_stage9_curriculum_state(
    opening_config: CU.OpeningCurriculumConfig | None = None,
    build_config: BR.BuildOpportunityConfig | None = None,
    deathtouch_config: DeathtouchCurriculumConfig | None = None,
) -> dict:
    """Return canonical Stage 9 metadata, retaining the Stage 8 source."""
    if opening_config is None:
        opening_config = CU.OpeningCurriculumConfig()
    if build_config is None:
        build_config = BR.BuildOpportunityConfig()
    if deathtouch_config is None:
        deathtouch_config = DeathtouchCurriculumConfig()
    if not isinstance(opening_config, CU.OpeningCurriculumConfig):
        raise TypeError("opening_config must be an OpeningCurriculumConfig")
    if not isinstance(build_config, BR.BuildOpportunityConfig):
        raise TypeError("build_config must be a BuildOpportunityConfig")
    if not isinstance(deathtouch_config, DeathtouchCurriculumConfig):
        raise TypeError(
            "deathtouch_config must be a DeathtouchCurriculumConfig"
        )
    return {
        "version": CU.CURRICULUM_VERSION,
        "stage": 9,
        "enabled": True,
        "config": opening_config.to_dict(),
        "build": {
            "version": BR.BUILD_CURRICULUM_VERSION,
            "config": build_config.to_dict(),
        },
        "deathtouch": {
            "version": DEATHTOUCH_CURRICULUM_VERSION,
            "config": deathtouch_config.to_dict(),
        },
    }


def config_from_curriculum_state(
    value,
) -> DeathtouchCurriculumConfig | None:
    """Validate metadata and return its Stage 9 deathtouch configuration."""
    if type(value) is not dict:
        raise TypeError("curriculum_state must be an object")
    stage = value.get("stage")
    if type(stage) is not int:
        raise TypeError("curriculum_state.stage must be an integer")
    if stage in (6, 7, 8):
        BR.config_from_curriculum_state(value)
        return None
    if stage != 9:
        raise ValueError(
            f"deathtouch curriculum stage must be 6, 7, 8, or 9; got {stage}"
        )

    expected = {
        "version",
        "stage",
        "enabled",
        "config",
        "build",
        "deathtouch",
    }
    actual = set(value)
    if actual != expected:
        raise ValueError(
            "Stage 9 curriculum_state fields mismatch: "
            f"missing={sorted(expected - actual)}, "
            f"extra={sorted(actual - expected)}"
        )
    # The opening and retained build schemas are independently authoritative.
    CU.config_from_curriculum_state(value)
    BR.config_from_curriculum_state(value)
    if type(value["enabled"]) is not bool or not value["enabled"]:
        raise ValueError("Stage 9 curriculum_state.enabled must be true")

    deathtouch = value["deathtouch"]
    if type(deathtouch) is not dict:
        raise TypeError("curriculum_state.deathtouch must be an object")
    expected_deathtouch = {"version", "config"}
    actual_deathtouch = set(deathtouch)
    if actual_deathtouch != expected_deathtouch:
        raise ValueError(
            "Stage 9 deathtouch curriculum fields mismatch: "
            f"missing={sorted(expected_deathtouch - actual_deathtouch)}, "
            f"extra={sorted(actual_deathtouch - expected_deathtouch)}"
        )
    if (
        type(deathtouch["version"]) is not int
        or deathtouch["version"] != DEATHTOUCH_CURRICULUM_VERSION
    ):
        raise ValueError(
            "deathtouch curriculum version mismatch: "
            f"got {deathtouch['version']!r}, "
            f"expected {DEATHTOUCH_CURRICULUM_VERSION}"
        )
    return DeathtouchCurriculumConfig.from_dict(deathtouch["config"])


def eligibility_by_lane(
    state: R.CollectorState,
    config: DeathtouchCurriculumConfig,
) -> jnp.ndarray:
    """Return ``(B,)`` for genuine pre-action turns in the target window."""
    R._validate_collector_state(state)
    if not isinstance(config, DeathtouchCurriculumConfig):
        raise TypeError("config must be a DeathtouchCurriculumConfig")
    turn = state.game_state.time
    eligible = (turn >= config.window_start) & (turn <= config.window_end)
    if config.full_game_only:
        eligible = eligible & ~state.opening_episode
    return eligible.astype(jnp.bool_)


def _validated_reservoir_state(
    reservoir: DeathtouchReservoir,
    config: DeathtouchCurriculumConfig,
    pool: GameState,
    env: GeneralsEnv,
) -> R.CollectorState | None:
    if type(reservoir) is not DeathtouchReservoir:
        raise TypeError("reservoir must be a DeathtouchReservoir")
    if not isinstance(config, DeathtouchCurriculumConfig):
        raise TypeError("config must be a DeathtouchCurriculumConfig")
    if not isinstance(env, GeneralsEnv):
        raise TypeError("deathtouch reservoir environment must be a GeneralsEnv")
    if env.deathtouch_turn is None:
        raise ValueError("deathtouch reservoir requires deathtouch to be enabled")
    if not (
        config.window_start <= env.deathtouch_turn <= config.window_end
    ):
        raise ValueError(
            "deathtouch reservoir window must contain the environment threshold"
        )
    if reservoir.size > config.capacity:
        raise ValueError("deathtouch reservoir exceeds configured capacity")
    if reservoir.snapshot is None:
        return None
    stored_genuine = reservoir.size - reservoir.bootstrap_lanes
    if reservoir.bootstrap_lanes:
        if reservoir.eligible_seen != stored_genuine:
            raise ValueError(
                "while bootstrap lanes remain, every genuine continuation "
                "seen must be stored"
            )
    elif (
        reservoir.size < config.capacity
        and reservoir.eligible_seen != reservoir.size
    ):
        raise ValueError(
            "a reservoir below capacity must contain every eligible lane seen"
        )
    state = R.resume(reservoir.snapshot, pool, env)
    qualifying = np.asarray(
        jax.device_get(eligibility_by_lane(state, config)), dtype=bool
    )
    if qualifying.shape != (reservoir.size,) or not np.all(qualifying):
        raise ValueError(
            "every deathtouch continuation must lie in the configured window"
        )
    return state


def validate_reservoir(
    reservoir: DeathtouchReservoir,
    config: DeathtouchCurriculumConfig,
    pool: GameState,
    env: GeneralsEnv,
) -> None:
    """Fail closed on capacity, binding, rules, and turn eligibility."""
    _validated_reservoir_state(reservoir, config, pool, env)


def update_from_state(
    reservoir: DeathtouchReservoir,
    state: R.CollectorState,
    pool: GameState,
    env: GeneralsEnv,
    config: DeathtouchCurriculumConfig,
    *,
    seed: int,
    update_step: int,
) -> DeathtouchReservoir:
    """Feed qualifying boundary lanes through deterministic Algorithm R."""
    BR._validate_seed_and_step(seed, update_step)
    R._validate_collector_state(state)
    existing_state = _validated_reservoir_state(
        reservoir, config, pool, env
    )
    qualifying = np.asarray(
        jax.device_get(eligibility_by_lane(state, config)), dtype=bool
    )
    candidate_lanes = np.flatnonzero(qualifying).astype(np.int64, copy=False)
    candidate_count = int(candidate_lanes.size)
    if candidate_count == 0:
        return reservoir
    if reservoir.eligible_seen > _MAX_UINT64 - candidate_count:
        raise OverflowError("reservoir eligible_seen would overflow uint64")

    old_size = reservoir.size
    current_size = old_size
    bootstrap_lanes = reservoir.bootstrap_lanes
    final_slot_sources: dict[int, int] = {}
    for offset, lane in enumerate(candidate_lanes):
        total_seen = reservoir.eligible_seen + offset + 1
        if bootstrap_lanes:
            # Bootstrap lanes are a prefix. Retiring from its end keeps the
            # remaining prefix explicit and checkpoint-verifiable while each
            # genuine candidate deterministically displaces one seed lane.
            slot = bootstrap_lanes - 1
            bootstrap_lanes -= 1
        elif current_size < config.capacity:
            slot = current_size
            current_size += 1
        else:
            slot = BR._uniform_below(
                total_seen,
                seed=seed,
                update_step=update_step,
                domain=_ALGORITHM_R_DOMAIN,
                stream_index=reservoir.eligible_seen + offset,
            )
            if slot >= config.capacity:
                continue
        final_slot_sources[int(slot)] = int(lane)

    new_seen = reservoir.eligible_seen + candidate_count
    if not final_slot_sources:
        return DeathtouchReservoir(
            snapshot=reservoir.snapshot,
            eligible_seen=new_seen,
            injected_lanes=reservoir.injected_lanes,
            discarded_attributions=reservoir.discarded_attributions,
            bootstrap_lanes=bootstrap_lanes,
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
        append_state = R.select_collector_lanes(captured_state, append_positions)
        updated_state = BR._concatenate_states(existing_state, append_state)
    else:
        if existing_state is None:
            raise RuntimeError("replacement requires an existing reservoir")
        updated_state = existing_state

    replace_positions = np.flatnonzero(~append_mask).astype(np.int64, copy=False)
    if replace_positions.size:
        replacement_state = R.select_collector_lanes(
            captured_state, replace_positions
        )
        updated_state = R.replace_collector_lanes(
            updated_state,
            ordered_slots[replace_positions],
            replacement_state,
        )

    if int(updated_state.game_state.armies.shape[0]) != current_size:
        raise RuntimeError("reservoir update produced an inconsistent size")
    binding = reservoir.snapshot if reservoir.snapshot is not None else captured
    return DeathtouchReservoir(
        snapshot=BR._copy_snapshot_with_state(binding, updated_state),
        eligible_seen=new_seen,
        injected_lanes=reservoir.injected_lanes,
        discarded_attributions=reservoir.discarded_attributions,
        bootstrap_lanes=bootstrap_lanes,
    )


def mix_into_state(
    reservoir: DeathtouchReservoir,
    state: R.CollectorState,
    pool: GameState,
    env: GeneralsEnv,
    config: DeathtouchCurriculumConfig,
    *,
    seed: int,
    update_step: int,
) -> tuple[R.CollectorState, DeathtouchReservoir, dict[str, int | float]]:
    """Inject only the shortfall to the configured turn-window lane target."""
    BR._validate_seed_and_step(seed, update_step)
    batch_size = R._validate_collector_state(state)
    reservoir_state = _validated_reservoir_state(
        reservoir, config, pool, env
    )
    natural_mask = np.asarray(
        jax.device_get(eligibility_by_lane(state, config)), dtype=bool
    )
    natural_count = int(np.count_nonzero(natural_mask))
    target_count = min(
        batch_size,
        int(math.ceil(config.target_lane_fraction * batch_size)),
    )
    shortfall = max(target_count - natural_count, 0)
    ineligible_targets = np.flatnonzero(~natural_mask).astype(
        np.int64, copy=False
    )
    actual = min(shortfall, reservoir.size, int(ineligible_targets.size))

    mixed_state = state
    discarded_attributions = 0
    bootstrap_injected_lanes = 0
    if actual:
        if reservoir_state is None or reservoir.snapshot is None:
            raise RuntimeError("a nonempty reservoir must carry a snapshot")
        source_order = BR._sample_without_replacement(
            reservoir.size,
            actual,
            seed=seed,
            update_step=update_step,
            domain=_MIX_SOURCE_DOMAIN,
        )
        bootstrap_injected_lanes = int(
            np.count_nonzero(source_order < reservoir.bootstrap_lanes)
        )
        target_order = BR._sample_without_replacement(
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
        discarded_attributions = int(np.count_nonzero(occupied[target_lanes]))
        source_state = R.select_collector_lanes(reservoir_state, source_order)
        source_snapshot = BR._copy_snapshot_with_state(
            reservoir.snapshot, source_state
        )
        mixed_state = R.inject_snapshot_lanes(
            state, target_lanes, source_snapshot, pool, env
        )

    if reservoir.injected_lanes > _MAX_UINT64 - actual:
        raise OverflowError("reservoir injected_lanes would overflow uint64")
    if reservoir.discarded_attributions > _MAX_UINT64 - discarded_attributions:
        raise OverflowError(
            "reservoir discarded_attributions would overflow uint64"
        )
    updated = DeathtouchReservoir(
        snapshot=reservoir.snapshot,
        eligible_seen=reservoir.eligible_seen,
        injected_lanes=reservoir.injected_lanes + actual,
        discarded_attributions=(
            reservoir.discarded_attributions + discarded_attributions
        ),
        bootstrap_lanes=reservoir.bootstrap_lanes,
    )
    post_count = natural_count + actual
    metrics: dict[str, int | float] = {
        "reservoir_size": reservoir.size,
        "eligible_seen": reservoir.eligible_seen,
        "bootstrap_lanes_remaining": reservoir.bootstrap_lanes,
        "bootstrap_lane_fraction": (
            reservoir.bootstrap_lanes / reservoir.size
            if reservoir.size
            else 0.0
        ),
        "bootstrap_injected_lanes": bootstrap_injected_lanes,
        "natural_window_lanes": natural_count,
        "natural_window_fraction": natural_count / batch_size,
        "target_window_lanes": target_count,
        "requested_injected_lanes": shortfall,
        "injected_lanes": actual,
        "discarded_attributions": discarded_attributions,
        "post_mix_window_lanes": post_count,
        "post_mix_window_fraction": post_count / batch_size,
        "cumulative_injected_lanes": updated.injected_lanes,
        "cumulative_discarded_attributions": updated.discarded_attributions,
    }
    return mixed_state, updated, metrics
