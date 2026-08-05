"""Stage 10 hard-state mining and exact continuation replay.

The two streams in this module deliberately retain different semantics:

``HardSeedReservoir``
    Stores rollout-start contexts whose starting episode later produced a
    decisive loss for a trainable seat.

``FailureContinuationReservoir``
    Stores ongoing final-boundary contexts where the privileged land/army
    score is already poor from the trainable perspective.

Every stored unit is an exact :class:`training.collector.CollectorSnapshot`
lane.  External loads fully resume and validate those snapshots.  A prepared
in-memory update reuses that validation and selects/replaces complete collector
lanes directly, avoiding repeated reset-pool hashing without weakening the
public trust boundary.  Opponent identity and learner-seat assignment are
parallel host metadata: they describe the source trajectory, but replay
intentionally keeps the target lane's current population assignment.
Source/target differences are counted so this rebinding is visible rather
than accidental.

The module owns no files.  ``to_metadata``/``from_metadata`` helpers expose
strict JSON-compatible descriptors while checkpoint code remains responsible
for serializing the snapshot sidecars.
"""
from __future__ import annotations

import dataclasses
import hashlib
import math
import struct
from dataclasses import dataclass
from typing import Any, Collection, Iterable

import jax
import jax.numpy as jnp
import numpy as np

from generals.core.env import GeneralsEnv
from generals.core.game import GameState
from training import collector as R
from training import memory as M
from training import wire as W


HARD_STATE_CURRICULUM_VERSION = 1
HARD_STATE_RESERVOIR_VERSION = 1

_MAX_UINT64 = (1 << 64) - 1
_RANDOM_DOMAIN = b"generals-bots-hard-state-reservoir-v1\0"
_HARD_ALGORITHM_R_DOMAIN = b"hard-seed-algorithm-r\0"
_FAILURE_ALGORITHM_R_DOMAIN = b"failure-continuation-algorithm-r\0"
_FAILURE_MIX_SOURCE_DOMAIN = b"failure-mix-source\0"
_FAILURE_MIX_TARGET_DOMAIN = b"failure-mix-target\0"
_HARD_MIX_SOURCE_DOMAIN = b"hard-seed-mix-source\0"
_HARD_MIX_TARGET_DOMAIN = b"hard-seed-mix-target\0"
_VALID_LEARNER_SEATS = frozenset((-1, 0, 1))
_PREPARED_UPDATE_TOKEN = object()


@dataclass(frozen=True)
class HardStateConfig:
    """Checkpoint-bound capacities, mixture rates, and failure predicate."""

    hard_seed_capacity: int = 4096
    failure_capacity: int = 4096
    hard_seed_target_lane_fraction: float = 0.05
    failure_target_lane_fraction: float = 0.10
    failure_min_turn: int = 100
    failure_score_threshold: float = -0.15

    def __post_init__(self) -> None:
        for name in (
            "hard_seed_capacity",
            "failure_capacity",
            "failure_min_turn",
        ):
            value = getattr(self, name)
            if type(value) is not int:
                raise TypeError(f"{name} must be an integer")
        if self.hard_seed_capacity <= 0:
            raise ValueError("hard_seed_capacity must be positive")
        if self.failure_capacity <= 0:
            raise ValueError("failure_capacity must be positive")
        if self.failure_min_turn < 0:
            raise ValueError("failure_min_turn must be nonnegative")

        fractions = (
            "hard_seed_target_lane_fraction",
            "failure_target_lane_fraction",
        )
        for name in fractions:
            value = getattr(self, name)
            if type(value) not in (int, float):
                raise TypeError(f"{name} must be a finite number")
            normalized = float(value)
            if not math.isfinite(normalized):
                raise ValueError(f"{name} must be finite")
            if not 0.0 < normalized <= 1.0:
                raise ValueError(f"{name} must be in (0, 1]")
        if (
            float(self.hard_seed_target_lane_fraction)
            + float(self.failure_target_lane_fraction)
            > 1.0
        ):
            raise ValueError(
                "hard-seed and failure target fractions must sum to at most 1"
            )

        threshold = self.failure_score_threshold
        if type(threshold) not in (int, float):
            raise TypeError("failure_score_threshold must be a finite number")
        threshold = float(threshold)
        if not math.isfinite(threshold):
            raise ValueError("failure_score_threshold must be finite")
        if not -1.0 <= threshold <= 0.0:
            raise ValueError("failure_score_threshold must be in [-1, 0]")

    def to_dict(self) -> dict[str, int | float]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "HardStateConfig":
        if type(value) is not dict:
            raise TypeError("hard-state config must be an object")
        expected = {field.name for field in dataclasses.fields(cls)}
        actual = set(value)
        if actual != expected:
            raise ValueError(
                "hard-state config fields mismatch: "
                f"missing={sorted(expected - actual)}, "
                f"extra={sorted(actual - expected)}"
            )
        return cls(**value)


# Descriptive alias for callers that name every source configuration after its
# storage role.  It is one contract, not a second schema.
HardStateReservoirConfig = HardStateConfig


def config_metadata(config: HardStateConfig) -> dict[str, Any]:
    """Return the canonical JSON-compatible hard-state config descriptor."""
    if not isinstance(config, HardStateConfig):
        raise TypeError("config must be a HardStateConfig")
    return {
        "version": HARD_STATE_CURRICULUM_VERSION,
        "config": config.to_dict(),
    }


def config_from_metadata(value: dict[str, Any]) -> HardStateConfig:
    """Load the exact config descriptor, rejecting schema/version hybrids."""
    if type(value) is not dict:
        raise TypeError("hard-state metadata must be an object")
    expected = {"version", "config"}
    actual = set(value)
    if actual != expected:
        raise ValueError(
            "hard-state metadata fields mismatch: "
            f"missing={sorted(expected - actual)}, "
            f"extra={sorted(actual - expected)}"
        )
    if (
        type(value["version"]) is not int
        or value["version"] != HARD_STATE_CURRICULUM_VERSION
    ):
        raise ValueError(
            "hard-state curriculum version mismatch: "
            f"got {value['version']!r}, "
            f"expected {HARD_STATE_CURRICULUM_VERSION}"
        )
    return HardStateConfig.from_dict(value["config"])


def _normalize_opponent_ids(
    values: Iterable[str],
    *,
    expected_size: int | None = None,
    context: str = "opponent_ids",
) -> tuple[str, ...]:
    if isinstance(values, (str, bytes)):
        raise TypeError(f"{context} must be a one-dimensional sequence")
    if isinstance(values, np.ndarray) and values.ndim != 1:
        raise ValueError(f"{context} must have shape (B,), got {values.shape}")
    try:
        normalized = tuple(values)
    except TypeError as error:
        raise TypeError(f"{context} must be a one-dimensional sequence") from error
    if expected_size is not None and len(normalized) != expected_size:
        raise ValueError(
            f"{context} must have length {expected_size}, got {len(normalized)}"
        )
    for index, value in enumerate(normalized):
        if type(value) is not str:
            raise TypeError(f"{context}[{index}] must be a string")
        if not value.strip():
            raise ValueError(f"{context}[{index}] must be nonempty")
    return normalized


def _normalize_learner_seats(
    values: Iterable[int],
    *,
    expected_size: int | None = None,
    context: str = "learner_seats",
) -> tuple[int, ...]:
    if isinstance(values, (str, bytes)):
        raise TypeError(f"{context} must be a one-dimensional integer sequence")
    array = np.asarray(values)
    if array.ndim != 1:
        raise ValueError(f"{context} must have shape (B,), got {array.shape}")
    if expected_size is not None and array.shape != (expected_size,):
        raise ValueError(
            f"{context} must have shape ({expected_size},), got {array.shape}"
        )
    normalized: list[int] = []
    for index, value in enumerate(array.tolist()):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise TypeError(f"{context}[{index}] must be an integer")
        seat = int(value)
        if seat not in _VALID_LEARNER_SEATS:
            raise ValueError(f"{context}[{index}] must be -1, 0, or 1")
        normalized.append(seat)
    return tuple(normalized)


def validate_population_assignments(
    opponent_ids: Iterable[str],
    learner_seats: Iterable[int],
    batch_size: int,
    *,
    context: str = "population assignments",
) -> tuple[tuple[str, ...], tuple[int, ...]]:
    """Validate and normalize one host assignment per collector lane.

    Learner seat ``-1`` denotes latest-self, where both seats are trainable.
    Seats ``0`` and ``1`` identify the sole trainable seat against a frozen or
    scripted opponent.
    """
    if type(batch_size) is not int or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")
    ids = _normalize_opponent_ids(
        opponent_ids,
        expected_size=batch_size,
        context=f"{context}.opponent_ids",
    )
    seats = _normalize_learner_seats(
        learner_seats,
        expected_size=batch_size,
        context=f"{context}.learner_seats",
    )
    return ids, seats


_COUNTER_FIELDS = (
    "eligible_seen",
    "injected_lanes",
    "discarded_attributions",
    "source_opponent_mismatches",
    "source_learner_seat_mismatches",
)


def _validate_snapshot_versions(snapshot: R.CollectorSnapshot, label: str) -> int:
    size = R._validate_collector_state(snapshot.state)
    versions = {
        "snapshot": (snapshot.snapshot_version, R.SNAPSHOT_VERSION),
        "collector state": (
            snapshot.collector_state_version,
            R.COLLECTOR_STATE_VERSION,
        ),
        "wire ABI": (snapshot.wire_abi_version, W.WIRE_ABI_VERSION),
        "memory ABI": (snapshot.memory_abi_version, M.MEMORY_ABI_VERSION),
    }
    for name, (actual, expected) in versions.items():
        if type(actual) is not int or actual != expected:
            raise ValueError(
                f"{label} {name} version mismatch: "
                f"got {actual!r}, expected {expected}"
            )
    return size


def _validate_reservoir_fields(value: Any, label: str) -> None:
    snapshot = value.snapshot
    if snapshot is not None and not isinstance(snapshot, R.CollectorSnapshot):
        raise TypeError(f"{label} snapshot must be a CollectorSnapshot or None")
    for name in _COUNTER_FIELDS:
        counter = getattr(value, name)
        if type(counter) is not int:
            raise TypeError(f"{label} {name} must be an integer")
        if not 0 <= counter <= _MAX_UINT64:
            raise ValueError(f"{label} {name} must be a uint64")

    ids = _normalize_opponent_ids(
        value.source_opponent_ids,
        context=f"{label}.source_opponent_ids",
    )
    seats = _normalize_learner_seats(
        value.source_learner_seats,
        context=f"{label}.source_learner_seats",
    )
    object.__setattr__(value, "source_opponent_ids", ids)
    object.__setattr__(value, "source_learner_seats", seats)

    if snapshot is None:
        if ids or seats:
            raise ValueError(f"an empty {label} must have empty provenance")
        if any(getattr(value, name) for name in _COUNTER_FIELDS):
            raise ValueError(f"an empty {label} must have zero counters")
        return

    size = _validate_snapshot_versions(snapshot, label)
    if len(ids) != size or len(seats) != size:
        raise ValueError(
            f"{label} provenance must have one entry per snapshot lane: "
            f"snapshot={size}, opponent_ids={len(ids)}, learner_seats={len(seats)}"
        )
    if value.eligible_seen < size:
        raise ValueError(f"{label} eligible_seen must cover every stored lane")


def _reservoir_metadata(value: Any, stream: str) -> dict[str, Any]:
    return {
        "version": HARD_STATE_RESERVOIR_VERSION,
        "stream": stream,
        "eligible_seen": value.eligible_seen,
        "injected_lanes": value.injected_lanes,
        "discarded_attributions": value.discarded_attributions,
        "source_opponent_mismatches": value.source_opponent_mismatches,
        "source_learner_seat_mismatches": (
            value.source_learner_seat_mismatches
        ),
        "source_opponent_ids": list(value.source_opponent_ids),
        "source_learner_seats": list(value.source_learner_seats),
    }


_RESERVOIR_METADATA_FIELDS = {
    "version",
    "stream",
    "eligible_seen",
    "injected_lanes",
    "discarded_attributions",
    "source_opponent_mismatches",
    "source_learner_seat_mismatches",
    "source_opponent_ids",
    "source_learner_seats",
}


def _reservoir_from_metadata(
    cls,
    stream: str,
    snapshot: R.CollectorSnapshot | None,
    value: dict[str, Any],
):
    if type(value) is not dict:
        raise TypeError(f"{stream} reservoir metadata must be an object")
    actual = set(value)
    if actual != _RESERVOIR_METADATA_FIELDS:
        raise ValueError(
            f"{stream} reservoir metadata fields mismatch: "
            f"missing={sorted(_RESERVOIR_METADATA_FIELDS - actual)}, "
            f"extra={sorted(actual - _RESERVOIR_METADATA_FIELDS)}"
        )
    if (
        type(value["version"]) is not int
        or value["version"] != HARD_STATE_RESERVOIR_VERSION
    ):
        raise ValueError(
            f"{stream} reservoir version mismatch: "
            f"got {value['version']!r}, expected {HARD_STATE_RESERVOIR_VERSION}"
        )
    if type(value["stream"]) is not str or value["stream"] != stream:
        raise ValueError(
            f"reservoir stream mismatch: got {value['stream']!r}, expected {stream!r}"
        )
    return cls(
        snapshot=snapshot,
        eligible_seen=value["eligible_seen"],
        source_opponent_ids=value["source_opponent_ids"],
        source_learner_seats=value["source_learner_seats"],
        injected_lanes=value["injected_lanes"],
        discarded_attributions=value["discarded_attributions"],
        source_opponent_mismatches=value["source_opponent_mismatches"],
        source_learner_seat_mismatches=(
            value["source_learner_seat_mismatches"]
        ),
    )


@dataclass(frozen=True)
class HardSeedReservoir:
    """Exact rollout-start contexts whose starting episode was lost."""

    snapshot: R.CollectorSnapshot | None
    eligible_seen: int
    source_opponent_ids: tuple[str, ...] = ()
    source_learner_seats: tuple[int, ...] = ()
    injected_lanes: int = 0
    discarded_attributions: int = 0
    source_opponent_mismatches: int = 0
    source_learner_seat_mismatches: int = 0

    def __post_init__(self) -> None:
        _validate_reservoir_fields(self, "hard-seed reservoir")

    @property
    def size(self) -> int:
        if self.snapshot is None:
            return 0
        return int(self.snapshot.state.game_state.armies.shape[0])

    def to_metadata(self) -> dict[str, Any]:
        return _reservoir_metadata(self, "hard_seed")

    @classmethod
    def from_metadata(
        cls,
        snapshot: R.CollectorSnapshot | None,
        value: dict[str, Any],
    ) -> "HardSeedReservoir":
        return _reservoir_from_metadata(cls, "hard_seed", snapshot, value)


@dataclass(frozen=True)
class FailureContinuationReservoir:
    """Exact ongoing low-score contexts captured at a rollout boundary."""

    snapshot: R.CollectorSnapshot | None
    eligible_seen: int
    source_opponent_ids: tuple[str, ...] = ()
    source_learner_seats: tuple[int, ...] = ()
    injected_lanes: int = 0
    discarded_attributions: int = 0
    source_opponent_mismatches: int = 0
    source_learner_seat_mismatches: int = 0

    def __post_init__(self) -> None:
        _validate_reservoir_fields(self, "failure-continuation reservoir")

    @property
    def size(self) -> int:
        if self.snapshot is None:
            return 0
        return int(self.snapshot.state.game_state.armies.shape[0])

    def to_metadata(self) -> dict[str, Any]:
        return _reservoir_metadata(self, "failure_continuation")

    @classmethod
    def from_metadata(
        cls,
        snapshot: R.CollectorSnapshot | None,
        value: dict[str, Any],
    ) -> "FailureContinuationReservoir":
        return _reservoir_from_metadata(
            cls, "failure_continuation", snapshot, value
        )


# Short alias for callers whose surrounding field already says continuation.
FailureReservoir = FailureContinuationReservoir


@dataclass(frozen=True, eq=False)
class PreparedHardStateUpdate:
    """Fully validated reservoir states reusable within one update boundary.

    Instances are created only by :func:`prepare_hard_state_update`.
    Injection changes only audit counters, so the same preparation remains
    valid for the subsequent mining call.  Mining changes snapshots,
    eligibility counters, or provenance and therefore ends its lifetime.
    """

    source_hard_seed: HardSeedReservoir
    source_failure: FailureContinuationReservoir
    hard_seed_state: R.CollectorState | None
    failure_state: R.CollectorState | None
    config: HardStateConfig
    pool: GameState
    env: GeneralsEnv
    _validation_token: object = dataclasses.field(repr=False)


def reservoirs_metadata(
    hard_seed: HardSeedReservoir,
    failure: FailureContinuationReservoir,
) -> dict[str, Any]:
    """Return both sidecar descriptors under one exact-key JSON object."""
    if type(hard_seed) is not HardSeedReservoir:
        raise TypeError("hard_seed must be a HardSeedReservoir")
    if type(failure) is not FailureContinuationReservoir:
        raise TypeError("failure must be a FailureContinuationReservoir")
    return {
        "version": HARD_STATE_RESERVOIR_VERSION,
        "hard_seed": hard_seed.to_metadata(),
        "failure_continuation": failure.to_metadata(),
    }


def reservoirs_from_metadata(
    value: dict[str, Any],
    *,
    hard_seed_snapshot: R.CollectorSnapshot | None,
    failure_snapshot: R.CollectorSnapshot | None,
) -> tuple[HardSeedReservoir, FailureContinuationReservoir]:
    if type(value) is not dict:
        raise TypeError("hard-state reservoir metadata must be an object")
    expected = {"version", "hard_seed", "failure_continuation"}
    actual = set(value)
    if actual != expected:
        raise ValueError(
            "hard-state reservoir metadata fields mismatch: "
            f"missing={sorted(expected - actual)}, "
            f"extra={sorted(actual - expected)}"
        )
    if (
        type(value["version"]) is not int
        or value["version"] != HARD_STATE_RESERVOIR_VERSION
    ):
        raise ValueError(
            "hard-state reservoir version mismatch: "
            f"got {value['version']!r}, expected {HARD_STATE_RESERVOIR_VERSION}"
        )
    return (
        HardSeedReservoir.from_metadata(
            hard_seed_snapshot, value["hard_seed"]
        ),
        FailureContinuationReservoir.from_metadata(
            failure_snapshot, value["failure_continuation"]
        ),
    )


def _validate_seed_and_step(seed: int, update_step: int) -> None:
    if type(seed) is not int:
        raise TypeError("hard-state seed must be an integer")
    if not 0 <= seed < (1 << 32):
        raise ValueError("hard-state seed must be a uint32")
    if type(update_step) is not int:
        raise TypeError("hard-state update_step must be an integer")
    if not 0 <= update_step <= _MAX_UINT64:
        raise ValueError("hard-state update_step must be a uint64")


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
    if type(upper) is not int or not 0 < upper <= _MAX_UINT64:
        raise ValueError("random upper bound must be in 1..2^64-1")
    limit = (1 << 256) - ((1 << 256) % upper)
    rejection = 0
    while True:
        candidate = _random_digest(
            seed, update_step, domain, stream_index, rejection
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
    """Concatenate whole contexts without rebuilding any collector field."""
    right_size = R._validate_collector_state(right)
    if right_size <= 0:
        raise ValueError("right collector state must contain at least one lane")
    if left is None:
        return right
    R._validate_collector_state(left)
    if jax.tree.structure(left) != jax.tree.structure(right):
        raise TypeError("collector state structures must match")

    def concatenate(left_value, right_value):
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

    combined = jax.tree.map(concatenate, left, right)
    R._validate_collector_state(combined)
    return combined


def _copy_snapshot_with_state(
    saved: R.CollectorSnapshot,
    state: R.CollectorState,
) -> R.CollectorSnapshot:
    """Reuse a validated immutable binding with a new exact device carry."""
    if not isinstance(saved, R.CollectorSnapshot):
        raise TypeError("saved must be a CollectorSnapshot")
    R._validate_collector_state(state)
    return dataclasses.replace(saved, state=state)


def _validate_pool_and_env(pool: GameState, env: GeneralsEnv) -> None:
    if not isinstance(pool, GameState):
        raise TypeError("hard-state reset pool must be a GameState")
    if not isinstance(env, GeneralsEnv):
        raise TypeError("hard-state environment must be a GeneralsEnv")
    if R._pool_size(pool) != env.pool_size:
        raise ValueError("hard-state reset pool size must match the environment")


def _validate_known_opponents(
    opponent_ids: tuple[str, ...],
    known_opponent_ids: Collection[str] | None,
    label: str,
) -> None:
    if known_opponent_ids is None:
        return
    known = _normalize_opponent_ids(
        known_opponent_ids, context="known_opponent_ids"
    )
    known_set = set(known)
    missing = sorted(set(opponent_ids) - known_set)
    if missing:
        raise ValueError(f"{label} references unknown opponents: {missing}")


def _validated_reservoir_state(
    reservoir: HardSeedReservoir | FailureContinuationReservoir,
    config: HardStateConfig,
    pool: GameState,
    env: GeneralsEnv,
    *,
    known_opponent_ids: Collection[str] | None = None,
) -> R.CollectorState | None:
    if not isinstance(config, HardStateConfig):
        raise TypeError("config must be a HardStateConfig")
    _validate_pool_and_env(pool, env)
    if type(reservoir) is HardSeedReservoir:
        capacity = config.hard_seed_capacity
        label = "hard-seed reservoir"
    elif type(reservoir) is FailureContinuationReservoir:
        capacity = config.failure_capacity
        label = "failure-continuation reservoir"
    else:
        raise TypeError(
            "reservoir must be a HardSeedReservoir or "
            "FailureContinuationReservoir"
        )
    if reservoir.size > capacity:
        raise ValueError(f"{label} exceeds configured capacity")
    _validate_known_opponents(
        reservoir.source_opponent_ids, known_opponent_ids, label
    )
    if reservoir.snapshot is None:
        return None
    if reservoir.size < capacity and reservoir.eligible_seen != reservoir.size:
        raise ValueError(
            f"a {label} below capacity must contain every eligible lane seen"
        )
    state = R.resume(reservoir.snapshot, pool, env)
    if type(reservoir) is FailureContinuationReservoir:
        eligible = np.asarray(
            jax.device_get(
                failure_eligibility_by_lane(
                    state,
                    reservoir.source_learner_seats,
                    config,
                )
            ),
            dtype=bool,
        )
        if eligible.shape != (reservoir.size,) or not np.all(eligible):
            raise ValueError(
                "every stored failure continuation must be ongoing, old "
                "enough, and below the configured privileged score threshold"
            )
    return state


def prepare_hard_state_update(
    hard_seed: HardSeedReservoir,
    failure: FailureContinuationReservoir,
    config: HardStateConfig,
    pool: GameState,
    env: GeneralsEnv,
    *,
    known_opponent_ids: Collection[str] | None = None,
) -> PreparedHardStateUpdate:
    """Fully validate both streams once for one mix-then-mine update."""
    if type(hard_seed) is not HardSeedReservoir:
        raise TypeError("hard_seed must be a HardSeedReservoir")
    if type(failure) is not FailureContinuationReservoir:
        raise TypeError("failure must be a FailureContinuationReservoir")
    hard_seed_state = _validated_reservoir_state(
        hard_seed,
        config,
        pool,
        env,
        known_opponent_ids=known_opponent_ids,
    )
    failure_state = _validated_reservoir_state(
        failure,
        config,
        pool,
        env,
        known_opponent_ids=known_opponent_ids,
    )
    return PreparedHardStateUpdate(
        source_hard_seed=hard_seed,
        source_failure=failure,
        hard_seed_state=hard_seed_state,
        failure_state=failure_state,
        config=config,
        pool=pool,
        env=env,
        _validation_token=_PREPARED_UPDATE_TOKEN,
    )


def _same_prepared_stream(current, source) -> bool:
    """Allow injection-only counter changes, but no stored-stream mutation."""
    return (
        type(current) is type(source)
        and current.snapshot is source.snapshot
        and current.eligible_seen == source.eligible_seen
        and current.source_opponent_ids == source.source_opponent_ids
        and current.source_learner_seats == source.source_learner_seats
    )


def _prepared_reservoir_states(
    prepared: PreparedHardStateUpdate,
    hard_seed: HardSeedReservoir,
    failure: FailureContinuationReservoir,
    config: HardStateConfig,
    pool: GameState,
    env: GeneralsEnv,
) -> tuple[R.CollectorState | None, R.CollectorState | None]:
    if type(prepared) is not PreparedHardStateUpdate:
        raise TypeError("prepared must be a PreparedHardStateUpdate")
    if prepared._validation_token is not _PREPARED_UPDATE_TOKEN:
        raise ValueError("prepared hard-state context was not validated")
    if prepared.config != config:
        raise ValueError("prepared hard-state config does not match this update")
    if prepared.pool is not pool or prepared.env is not env:
        raise ValueError("prepared hard-state pool/environment does not match")
    if not _same_prepared_stream(hard_seed, prepared.source_hard_seed):
        raise ValueError("prepared hard-seed stream is stale")
    if not _same_prepared_stream(failure, prepared.source_failure):
        raise ValueError("prepared failure-continuation stream is stale")
    return prepared.hard_seed_state, prepared.failure_state


def validate_hard_seed_reservoir(
    reservoir: HardSeedReservoir,
    config: HardStateConfig,
    pool: GameState,
    env: GeneralsEnv,
    *,
    known_opponent_ids: Collection[str] | None = None,
) -> None:
    if type(reservoir) is not HardSeedReservoir:
        raise TypeError("reservoir must be a HardSeedReservoir")
    _validated_reservoir_state(
        reservoir,
        config,
        pool,
        env,
        known_opponent_ids=known_opponent_ids,
    )


def validate_failure_reservoir(
    reservoir: FailureContinuationReservoir,
    config: HardStateConfig,
    pool: GameState,
    env: GeneralsEnv,
    *,
    known_opponent_ids: Collection[str] | None = None,
) -> None:
    if type(reservoir) is not FailureContinuationReservoir:
        raise TypeError("reservoir must be a FailureContinuationReservoir")
    _validated_reservoir_state(
        reservoir,
        config,
        pool,
        env,
        known_opponent_ids=known_opponent_ids,
    )


def validate_reservoirs(
    hard_seed: HardSeedReservoir,
    failure: FailureContinuationReservoir,
    config: HardStateConfig,
    pool: GameState,
    env: GeneralsEnv,
    *,
    known_opponent_ids: Collection[str] | None = None,
) -> None:
    validate_hard_seed_reservoir(
        hard_seed,
        config,
        pool,
        env,
        known_opponent_ids=known_opponent_ids,
    )
    validate_failure_reservoir(
        failure,
        config,
        pool,
        env,
        known_opponent_ids=known_opponent_ids,
    )


def privileged_failure_scores(
    state: R.CollectorState,
    learner_seats: Iterable[int],
) -> jnp.ndarray:
    """Return bounded privileged land/army scores for trainable perspectives.

    The land component is the owned-cell difference divided by playable cells.
    The army component is the owned-army difference divided by total owned
    army.  Their mean lies in ``[-1, 1]``.  Latest-self lanes (seat ``-1``)
    use the worse of the two trainable perspectives.
    """
    batch_size = R._validate_collector_state(state)
    seats = _normalize_learner_seats(
        learner_seats,
        expected_size=batch_size,
        context="learner_seats",
    )
    game_state = state.game_state
    height, width = game_state.armies.shape[-2:]
    rows = jnp.arange(height, dtype=jnp.int32)[None, :, None]
    cols = jnp.arange(width, dtype=jnp.int32)[None, None, :]
    active = (
        (rows < game_state.grid_dims[:, 0, None, None])
        & (cols < game_state.grid_dims[:, 1, None, None])
    )
    playable = active & game_state.passable
    owned = game_state.ownership & playable[:, None, :, :]
    land = jnp.sum(owned, axis=(-2, -1), dtype=jnp.float32)
    army = jnp.sum(
        jnp.where(
            owned,
            game_state.armies[:, None, :, :].astype(jnp.float32),
            jnp.float32(0.0),
        ),
        axis=(-2, -1),
        dtype=jnp.float32,
    )
    playable_count = jnp.maximum(
        jnp.sum(playable, axis=(-2, -1), dtype=jnp.float32),
        jnp.float32(1.0),
    )
    land_zero = (land[:, 0] - land[:, 1]) / playable_count
    army_denominator = jnp.maximum(
        army[:, 0] + army[:, 1], jnp.float32(1.0)
    )
    army_zero = (army[:, 0] - army[:, 1]) / army_denominator
    seat_zero = jnp.float32(0.5) * (land_zero + army_zero)
    by_seat = jnp.stack((seat_zero, -seat_zero), axis=1)
    seat_array = jnp.asarray(seats, dtype=jnp.int32)
    selected = jnp.take_along_axis(
        by_seat, jnp.maximum(seat_array, 0)[:, None], axis=1
    )[:, 0]
    worse = jnp.min(by_seat, axis=1)
    return jnp.where(seat_array == -1, worse, selected).astype(jnp.float32)


def failure_eligibility_by_lane(
    state: R.CollectorState,
    learner_seats: Iterable[int],
    config: HardStateConfig,
    *,
    just_reset: jnp.ndarray | np.ndarray | None = None,
) -> jnp.ndarray:
    """Return ongoing, sufficiently late, low-score final-boundary lanes."""
    if not isinstance(config, HardStateConfig):
        raise TypeError("config must be a HardStateConfig")
    batch_size = R._validate_collector_state(state)
    scores = privileged_failure_scores(state, learner_seats)
    eligible = (
        (state.game_state.winner == jnp.int32(-1))
        & (state.game_state.time >= jnp.int32(config.failure_min_turn))
        & (state.episode_steps > jnp.int32(0))
        & (scores <= jnp.float32(config.failure_score_threshold))
    )
    if just_reset is not None:
        reset = np.asarray(jax.device_get(just_reset))
        if reset.shape != (batch_size,):
            raise ValueError(
                f"just_reset must have shape ({batch_size},), got {reset.shape}"
            )
        if reset.dtype != np.dtype(np.bool_):
            raise TypeError("just_reset must have dtype bool")
        eligible = eligible & ~jnp.asarray(reset, dtype=jnp.bool_)
    return eligible.astype(jnp.bool_)


def _validate_chunk(chunk: R.RolloutChunk) -> tuple[int, int]:
    if not isinstance(chunk, R.RolloutChunk):
        raise TypeError("chunk must be a RolloutChunk")
    final_batch = R._validate_collector_state(chunk.final_state)
    terminated = chunk.steps.terminated
    winners = chunk.steps.winners
    resets = chunk.steps.reset
    episode_ids = chunk.steps.episode_ids
    if terminated.ndim != 2 or terminated.shape[1] != final_batch:
        raise ValueError(
            "rollout terminated must have shape (T,B); "
            f"got {terminated.shape}"
        )
    if terminated.shape[0] <= 0:
        raise ValueError("rollout must contain at least one step")
    expected = terminated.shape
    for name, value in (
        ("winners", winners),
        ("reset", resets),
        ("episode_ids", episode_ids),
    ):
        if value.shape != expected:
            raise ValueError(
                f"rollout {name} must have shape {expected}, got {value.shape}"
            )
    if terminated.dtype != jnp.bool_ or resets.dtype != jnp.bool_:
        raise TypeError("rollout terminated and reset must have dtype bool")
    if not jnp.issubdtype(winners.dtype, jnp.integer):
        raise TypeError("rollout winners must have an integer dtype")
    return expected


@jax.jit
def _rollout_start_mismatch_flags(rollout_start, steps):
    """Compare large start trees on device and return one Boolean per leaf."""
    checks = []
    comparisons = (
        (rollout_start.game_state, steps.game_state),
        (rollout_start.observations, steps.observations),
        (rollout_start.observed_memories, steps.observed_memories),
    )
    for expected, time_major in comparisons:
        for expected_leaf, actual_leaf in zip(
            jax.tree.leaves(expected),
            jax.tree.leaves(time_major),
            strict=True,
        ):
            checks.append(jnp.any(actual_leaf[0] != expected_leaf))
    for name in (
        "symmetries",
        "episode_ids",
        "episode_steps",
        "opening_episode",
        "ever_contact",
        "contact_turn",
    ):
        checks.append(
            jnp.any(getattr(steps, name)[0] != getattr(rollout_start, name))
        )
    return jnp.stack(checks).astype(jnp.bool_)


def _assert_rollout_start(
    rollout_start: R.CollectorState,
    chunk: R.RolloutChunk,
) -> None:
    batch_size = R._validate_collector_state(rollout_start)
    _, chunk_batch = _validate_chunk(chunk)
    if batch_size != chunk_batch:
        raise ValueError(
            "rollout_start batch must match chunk batch: "
            f"got {batch_size} and {chunk_batch}"
        )
    comparisons = (
        ("game_state", rollout_start.game_state, chunk.steps.game_state),
        ("observations", rollout_start.observations, chunk.steps.observations),
        (
            "observed_memories",
            rollout_start.observed_memories,
            chunk.steps.observed_memories,
        ),
    )
    mismatch_labels = []
    for label, expected, time_major in comparisons:
        if jax.tree.structure(expected) != jax.tree.structure(time_major):
            raise TypeError(f"rollout-start {label} structure mismatch")
        for expected_leaf, actual_leaf in zip(
            jax.tree.leaves(expected),
            jax.tree.leaves(time_major),
            strict=True,
        ):
            if actual_leaf.shape[1:] != expected_leaf.shape:
                raise ValueError(
                    f"rollout-start {label} trailing shape mismatch: "
                    f"got {actual_leaf.shape[1:]} and {expected_leaf.shape}"
                )
            if expected_leaf.dtype != actual_leaf.dtype:
                raise TypeError(f"rollout-start {label} dtype mismatch")
            mismatch_labels.append(label)
    scalar_fields = (
        "symmetries",
        "episode_ids",
        "episode_steps",
        "opening_episode",
        "ever_contact",
        "contact_turn",
    )
    for name in scalar_fields:
        actual = getattr(chunk.steps, name)[0]
        expected = getattr(rollout_start, name)
        if actual.shape != expected.shape:
            raise ValueError(
                f"rollout-start {name} trailing shape mismatch: "
                f"got {actual.shape} and {expected.shape}"
            )
        if actual.dtype != expected.dtype:
            raise TypeError(f"rollout-start {name} dtype mismatch")
        mismatch_labels.append(name)

    mismatches = np.asarray(
        jax.device_get(_rollout_start_mismatch_flags(rollout_start, chunk.steps)),
        dtype=bool,
    )
    if mismatches.shape != (len(mismatch_labels),):
        raise RuntimeError("rollout-start comparison returned the wrong shape")
    for label, mismatch in zip(mismatch_labels, mismatches, strict=True):
        if mismatch:
            raise ValueError(
                f"rollout_start does not match chunk's first {label}"
            )


def hard_seed_loss_mask(
    rollout_start: R.CollectorState,
    chunk: R.RolloutChunk,
    learner_seats: Iterable[int],
) -> jnp.ndarray:
    """Identify starting episodes that produced a decisive learner loss."""
    _assert_rollout_start(rollout_start, chunk)
    batch_size = R._validate_collector_state(rollout_start)
    seats = _normalize_learner_seats(
        learner_seats,
        expected_size=batch_size,
        context="learner_seats",
    )
    seat_array = jnp.asarray(seats, dtype=jnp.int32)
    start_episode = rollout_start.episode_ids
    same_episode = chunk.steps.episode_ids == start_episode[None, :]
    decisive = (
        chunk.steps.terminated
        & (chunk.steps.winners >= jnp.int32(0))
        & (chunk.steps.winners < jnp.int32(R.NUM_PLAYERS))
        & same_episode
    )
    sole_learner_lost = chunk.steps.winners == (jnp.int32(1) - seat_array)[None, :]
    loss = decisive & (
        (seat_array[None, :] == jnp.int32(-1)) | sole_learner_lost
    )
    return jnp.any(loss, axis=0).astype(jnp.bool_)


def _checked_add(counter: int, increment: int, context: str) -> int:
    if type(increment) is not int or increment < 0:
        raise ValueError(f"{context} increment must be nonnegative")
    if counter > _MAX_UINT64 - increment:
        raise OverflowError(f"{context} would overflow uint64")
    return counter + increment


def _algorithm_r_update(
    reservoir: HardSeedReservoir | FailureContinuationReservoir,
    state: R.CollectorState,
    eligible_mask: jnp.ndarray | np.ndarray,
    pool: GameState,
    env: GeneralsEnv,
    config: HardStateConfig,
    *,
    opponent_ids: Iterable[str],
    learner_seats: Iterable[int],
    seed: int,
    update_step: int,
    domain: bytes,
    existing_state: R.CollectorState | None,
):
    _validate_seed_and_step(seed, update_step)
    batch_size = R._validate_collector_state(state)
    ids, seats = validate_population_assignments(
        opponent_ids, learner_seats, batch_size, context="source assignments"
    )
    mask = np.asarray(jax.device_get(eligible_mask))
    if mask.shape != (batch_size,):
        raise ValueError(
            f"eligible_mask must have shape ({batch_size},), got {mask.shape}"
        )
    if mask.dtype != np.dtype(np.bool_):
        raise TypeError("eligible_mask must have dtype bool")
    candidate_lanes = np.flatnonzero(mask).astype(np.int64, copy=False)
    candidate_count = int(candidate_lanes.size)
    if candidate_count == 0:
        return reservoir
    new_seen = _checked_add(
        reservoir.eligible_seen, candidate_count, "eligible_seen"
    )

    if type(reservoir) is HardSeedReservoir:
        capacity = config.hard_seed_capacity
    elif type(reservoir) is FailureContinuationReservoir:
        capacity = config.failure_capacity
    else:
        raise TypeError("unsupported hard-state reservoir type")

    old_size = reservoir.size
    if (old_size == 0) != (existing_state is None):
        raise RuntimeError("prepared reservoir state does not match its size")
    if existing_state is not None:
        existing_size = R._validate_collector_state(existing_state)
        if existing_size != old_size:
            raise RuntimeError("prepared reservoir state has the wrong size")
    current_size = old_size
    selected_ids = list(reservoir.source_opponent_ids)
    selected_seats = list(reservoir.source_learner_seats)
    final_slot_sources: dict[int, int] = {}
    for offset, lane_value in enumerate(candidate_lanes):
        lane = int(lane_value)
        total_seen = reservoir.eligible_seen + offset + 1
        if current_size < capacity:
            slot = current_size
            current_size += 1
            selected_ids.append("")
            selected_seats.append(-1)
        else:
            slot = _uniform_below(
                total_seen,
                seed=seed,
                update_step=update_step,
                domain=domain,
                stream_index=reservoir.eligible_seen + offset,
            )
            if slot >= capacity:
                continue
        final_slot_sources[int(slot)] = lane
        selected_ids[int(slot)] = ids[lane]
        selected_seats[int(slot)] = seats[lane]

    if not final_slot_sources:
        return dataclasses.replace(reservoir, eligible_seen=new_seen)

    ordered_slots = np.asarray(sorted(final_slot_sources), dtype=np.int64)
    ordered_sources = np.asarray(
        [final_slot_sources[int(slot)] for slot in ordered_slots],
        dtype=np.int64,
    )
    captured_state = R.select_collector_lanes(state, ordered_sources)

    append_mask = ordered_slots >= old_size
    append_positions = np.flatnonzero(append_mask).astype(np.int64, copy=False)
    expected_appends = current_size - old_size
    if append_positions.size != expected_appends:
        raise RuntimeError("Algorithm R lost an appended reservoir slot")
    if append_positions.size:
        append_slots = ordered_slots[append_positions]
        if not np.array_equal(
            append_slots,
            np.arange(old_size, current_size, dtype=np.int64),
        ):
            raise RuntimeError("Algorithm R append slots are not contiguous")
        append_state = R.select_collector_lanes(
            captured_state, append_positions
        )
        updated_state = _concatenate_states(existing_state, append_state)
    else:
        if existing_state is None:
            raise RuntimeError("reservoir replacement needs an existing state")
        updated_state = existing_state

    replace_positions = np.flatnonzero(~append_mask).astype(
        np.int64, copy=False
    )
    if replace_positions.size:
        replacement_state = R.select_collector_lanes(
            captured_state, replace_positions
        )
        updated_state = R.replace_collector_lanes(
            updated_state,
            ordered_slots[replace_positions],
            replacement_state,
        )
    if R._validate_collector_state(updated_state) != current_size:
        raise RuntimeError("Algorithm R produced an inconsistent reservoir size")

    if reservoir.snapshot is None:
        snapshot = R.snapshot(updated_state, pool, env)
    else:
        snapshot = _copy_snapshot_with_state(reservoir.snapshot, updated_state)
    return dataclasses.replace(
        reservoir,
        snapshot=snapshot,
        eligible_seen=new_seen,
        source_opponent_ids=tuple(selected_ids),
        source_learner_seats=tuple(selected_seats),
    )


def mine_hard_seeds(
    reservoir: HardSeedReservoir,
    rollout_start: R.CollectorState,
    chunk: R.RolloutChunk,
    pool: GameState,
    env: GeneralsEnv,
    config: HardStateConfig,
    *,
    opponent_ids: Iterable[str],
    learner_seats: Iterable[int],
    seed: int,
    update_step: int,
) -> HardSeedReservoir:
    """Mine exact rollout-start lanes whose starting episode was lost."""
    if type(reservoir) is not HardSeedReservoir:
        raise TypeError("reservoir must be a HardSeedReservoir")
    eligible = hard_seed_loss_mask(rollout_start, chunk, learner_seats)
    existing_state = _validated_reservoir_state(
        reservoir, config, pool, env
    )
    return _algorithm_r_update(
        reservoir,
        rollout_start,
        eligible,
        pool,
        env,
        config,
        opponent_ids=opponent_ids,
        learner_seats=learner_seats,
        seed=seed,
        update_step=update_step,
        domain=_HARD_ALGORITHM_R_DOMAIN,
        existing_state=existing_state,
    )


def mine_failure_continuations(
    reservoir: FailureContinuationReservoir,
    chunk: R.RolloutChunk,
    pool: GameState,
    env: GeneralsEnv,
    config: HardStateConfig,
    *,
    opponent_ids: Iterable[str],
    learner_seats: Iterable[int],
    seed: int,
    update_step: int,
) -> FailureContinuationReservoir:
    """Mine poor but ongoing final-boundary lanes from the real rollout."""
    if type(reservoir) is not FailureContinuationReservoir:
        raise TypeError("reservoir must be a FailureContinuationReservoir")
    _validate_chunk(chunk)
    eligible = failure_eligibility_by_lane(
        chunk.final_state,
        learner_seats,
        config,
        just_reset=chunk.steps.reset[-1],
    )
    existing_state = _validated_reservoir_state(
        reservoir, config, pool, env
    )
    return _algorithm_r_update(
        reservoir,
        chunk.final_state,
        eligible,
        pool,
        env,
        config,
        opponent_ids=opponent_ids,
        learner_seats=learner_seats,
        seed=seed,
        update_step=update_step,
        domain=_FAILURE_ALGORITHM_R_DOMAIN,
        existing_state=existing_state,
    )


def mine_from_rollout(
    hard_seed: HardSeedReservoir,
    failure: FailureContinuationReservoir,
    rollout_start: R.CollectorState,
    chunk: R.RolloutChunk,
    pool: GameState,
    env: GeneralsEnv,
    config: HardStateConfig,
    *,
    opponent_ids: Iterable[str],
    learner_seats: Iterable[int],
    seed: int,
    update_step: int,
    prepared: PreparedHardStateUpdate | None = None,
) -> tuple[HardSeedReservoir, FailureContinuationReservoir, dict[str, int]]:
    """Update both independently sampled streams from one rollout.

    A context from :func:`prepare_hard_state_update` may be reused after the
    matching mix call because mixing changes audit counters but not stored
    lanes.  Without one, both streams are fully validated here.
    """
    hard_mask = hard_seed_loss_mask(rollout_start, chunk, learner_seats)
    failure_mask = failure_eligibility_by_lane(
        chunk.final_state,
        learner_seats,
        config,
        just_reset=chunk.steps.reset[-1],
    )
    if prepared is None:
        prepared = prepare_hard_state_update(
            hard_seed, failure, config, pool, env
        )
    hard_seed_state, failure_state = _prepared_reservoir_states(
        prepared, hard_seed, failure, config, pool, env
    )
    hard_before = hard_seed.size
    failure_before = failure.size
    updated_hard = _algorithm_r_update(
        hard_seed,
        rollout_start,
        hard_mask,
        pool,
        env,
        config,
        opponent_ids=opponent_ids,
        learner_seats=learner_seats,
        seed=seed,
        update_step=update_step,
        domain=_HARD_ALGORITHM_R_DOMAIN,
        existing_state=hard_seed_state,
    )
    updated_failure = _algorithm_r_update(
        failure,
        chunk.final_state,
        failure_mask,
        pool,
        env,
        config,
        opponent_ids=opponent_ids,
        learner_seats=learner_seats,
        seed=seed,
        update_step=update_step,
        domain=_FAILURE_ALGORITHM_R_DOMAIN,
        existing_state=failure_state,
    )
    return updated_hard, updated_failure, {
        "hard_seed_candidates": int(
            np.count_nonzero(np.asarray(jax.device_get(hard_mask)))
        ),
        "failure_candidates": int(
            np.count_nonzero(np.asarray(jax.device_get(failure_mask)))
        ),
        "hard_seed_size_before": hard_before,
        "hard_seed_size_after": updated_hard.size,
        "failure_size_before": failure_before,
        "failure_size_after": updated_failure.size,
    }


def _protected_mask(
    protected_lanes: jnp.ndarray | np.ndarray | None,
    batch_size: int,
) -> np.ndarray:
    if protected_lanes is None:
        return np.zeros((batch_size,), dtype=bool)
    protected = np.asarray(jax.device_get(protected_lanes))
    if protected.shape != (batch_size,):
        raise ValueError(
            f"protected_lanes must have shape ({batch_size},), got {protected.shape}"
        )
    if protected.dtype != np.dtype(np.bool_):
        raise TypeError("protected_lanes must have dtype bool")
    return protected.copy()


def _inject_stream(
    reservoir: HardSeedReservoir | FailureContinuationReservoir,
    reservoir_state: R.CollectorState | None,
    state: R.CollectorState,
    target_opponent_ids: tuple[str, ...],
    target_learner_seats: tuple[int, ...],
    protected: np.ndarray,
    *,
    target_fraction: float,
    source_domain: bytes,
    target_domain: bytes,
    seed: int,
    update_step: int,
):
    batch_size = R._validate_collector_state(state)
    available = np.flatnonzero(~protected).astype(np.int64, copy=False)
    requested = min(batch_size, int(math.ceil(target_fraction * batch_size)))
    actual = min(requested, reservoir.size, int(available.size))
    mixed = state
    target_lanes = np.empty((0,), dtype=np.int64)
    opponent_mismatches = 0
    seat_mismatches = 0
    discarded_attributions = 0
    if actual:
        if reservoir_state is None:
            raise RuntimeError("a nonempty hard-state reservoir needs a snapshot")
        source_lanes = _sample_without_replacement(
            reservoir.size,
            actual,
            seed=seed,
            update_step=update_step,
            domain=source_domain,
        )
        target_order = _sample_without_replacement(
            int(available.size),
            actual,
            seed=seed,
            update_step=update_step,
            domain=target_domain,
        )
        target_lanes = available[target_order]
        source_state = R.select_collector_lanes(
            reservoir_state, source_lanes
        )
        occupied = np.asarray(
            jax.device_get(state.build_tracker.occupied), dtype=bool
        )
        discarded_attributions = int(
            np.count_nonzero(occupied[target_lanes])
        )
        for source, target in zip(source_lanes.tolist(), target_lanes.tolist()):
            opponent_mismatches += int(
                reservoir.source_opponent_ids[source]
                != target_opponent_ids[target]
            )
            seat_mismatches += int(
                reservoir.source_learner_seats[source]
                != target_learner_seats[target]
            )
        # Population assignments are intentionally not replaced here.  The
        # injected physical/wire/memory continuation is rebound to the target
        # opponent and learner seat selected for this update.
        mixed = R.replace_collector_lanes(
            state, target_lanes, source_state
        )
        protected[target_lanes] = True

    updated = dataclasses.replace(
        reservoir,
        injected_lanes=_checked_add(
            reservoir.injected_lanes, actual, "injected_lanes"
        ),
        discarded_attributions=_checked_add(
            reservoir.discarded_attributions,
            discarded_attributions,
            "discarded_attributions",
        ),
        source_opponent_mismatches=_checked_add(
            reservoir.source_opponent_mismatches,
            opponent_mismatches,
            "source_opponent_mismatches",
        ),
        source_learner_seat_mismatches=_checked_add(
            reservoir.source_learner_seat_mismatches,
            seat_mismatches,
            "source_learner_seat_mismatches",
        ),
    )
    metrics = {
        "reservoir_size": reservoir.size,
        "eligible_seen": reservoir.eligible_seen,
        "requested_injected_lanes": requested,
        "available_targets": int(available.size),
        "injected_lanes": actual,
        "discarded_attributions": discarded_attributions,
        "source_opponent_mismatches": opponent_mismatches,
        "source_learner_seat_mismatches": seat_mismatches,
        "cumulative_injected_lanes": updated.injected_lanes,
        "cumulative_discarded_attributions": updated.discarded_attributions,
        "cumulative_source_opponent_mismatches": (
            updated.source_opponent_mismatches
        ),
        "cumulative_source_learner_seat_mismatches": (
            updated.source_learner_seat_mismatches
        ),
    }
    return mixed, updated, protected, metrics


def mix_into_state(
    hard_seed: HardSeedReservoir,
    failure: FailureContinuationReservoir,
    state: R.CollectorState,
    pool: GameState,
    env: GeneralsEnv,
    config: HardStateConfig,
    *,
    opponent_ids: Iterable[str],
    learner_seats: Iterable[int],
    seed: int,
    update_step: int,
    protected_lanes: jnp.ndarray | np.ndarray | None = None,
    prepared: PreparedHardStateUpdate | None = None,
) -> tuple[
    R.CollectorState,
    tuple[str, ...],
    np.ndarray,
    HardSeedReservoir,
    FailureContinuationReservoir,
    dict[str, int | float],
]:
    """Inject failure then hard-start contexts into disjoint target lanes.

    The returned opponent IDs and learner seats are the validated target
    assignments unchanged.  This is the deliberate population rebinding
    contract; source assignments remain stored only as reservoir provenance.
    A context from :func:`prepare_hard_state_update` avoids validating the same
    stored lanes again during the subsequent mining call.  Without one, both
    streams are fully validated here.
    """
    _validate_seed_and_step(seed, update_step)
    if type(hard_seed) is not HardSeedReservoir:
        raise TypeError("hard_seed must be a HardSeedReservoir")
    if type(failure) is not FailureContinuationReservoir:
        raise TypeError("failure must be a FailureContinuationReservoir")
    if not isinstance(config, HardStateConfig):
        raise TypeError("config must be a HardStateConfig")
    batch_size = R._validate_collector_state(state)
    ids, seats = validate_population_assignments(
        opponent_ids, learner_seats, batch_size, context="target assignments"
    )
    protected = _protected_mask(protected_lanes, batch_size)
    original_protected_count = int(np.count_nonzero(protected))
    if prepared is None:
        prepared = prepare_hard_state_update(
            hard_seed, failure, config, pool, env
        )
    hard_seed_state, failure_state = _prepared_reservoir_states(
        prepared, hard_seed, failure, config, pool, env
    )

    after_failure, updated_failure, protected, failure_metrics = _inject_stream(
        failure,
        failure_state,
        state,
        ids,
        seats,
        protected,
        target_fraction=float(config.failure_target_lane_fraction),
        source_domain=_FAILURE_MIX_SOURCE_DOMAIN,
        target_domain=_FAILURE_MIX_TARGET_DOMAIN,
        seed=seed,
        update_step=update_step,
    )
    after_hard, updated_hard, protected, hard_metrics = _inject_stream(
        hard_seed,
        hard_seed_state,
        after_failure,
        ids,
        seats,
        protected,
        target_fraction=float(config.hard_seed_target_lane_fraction),
        source_domain=_HARD_MIX_SOURCE_DOMAIN,
        target_domain=_HARD_MIX_TARGET_DOMAIN,
        seed=seed,
        update_step=update_step,
    )

    metrics: dict[str, int | float] = {
        "protected_lanes": original_protected_count,
        "post_mix_protected_lanes": int(np.count_nonzero(protected)),
        "total_injected_lanes": (
            failure_metrics["injected_lanes"] + hard_metrics["injected_lanes"]
        ),
        "total_source_opponent_mismatches": (
            failure_metrics["source_opponent_mismatches"]
            + hard_metrics["source_opponent_mismatches"]
        ),
        "total_source_learner_seat_mismatches": (
            failure_metrics["source_learner_seat_mismatches"]
            + hard_metrics["source_learner_seat_mismatches"]
        ),
    }
    metrics.update(
        {f"failure_{name}": value for name, value in failure_metrics.items()}
    )
    metrics.update(
        {f"hard_seed_{name}": value for name, value in hard_metrics.items()}
    )
    return (
        after_hard,
        ids,
        np.asarray(seats, dtype=np.int8),
        updated_hard,
        updated_failure,
        metrics,
    )


# Explicit update-style names make the two public mining operations easy to
# discover alongside Stage 8/9's ``update_from_state`` APIs.
update_hard_seed_reservoir = mine_hard_seeds
update_failure_reservoir = mine_failure_continuations
