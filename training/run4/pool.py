"""Deterministic, validated, fresh-map shards for Run4.

The legacy collector cycles a finite pool independently in every lane, which
can make one lane reset onto a board another lane is already playing.  Run4
uses a central sequential allocator and refreshes the entire immutable shard
before its cursor wraps.  Consequently every episode in a shard receives one
unique board.

Generation is fail-closed.  The engine's map generator is total and may fall
back to the farthest reachable spawn when a requested distance band is
unsatisfiable.  Every candidate here is checked by an independent host-side
BFS over the final, castle-stripped board; fallback violations are rejected
and regenerated with a deterministic attempt key.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import struct
from collections import Counter, deque
from dataclasses import dataclass
from typing import Any, NamedTuple, Sequence

import jax
import jax.numpy as jnp
import jax.random as jrandom
import numpy as np

from generals.core.env import GeneralsEnv
from generals.core.game import GameState
from training.run4.config import CurriculumStage
from training.run4.curriculum import (
    competition_rule_signature,
    make_stage_environment,
    spawn_rule_signature,
)


POOL_SHARD_FORMAT = "generals-bots.run4-pool-shard"
POOL_SHARD_VERSION = 1
POOL_KEY_DOMAIN = 0x5234504C  # ASCII-ish "R4PL", folded into every JAX key.
COMPETITION_DIMENSIONS = tuple(
    (height, width)
    for height in range(18, 22)
    for width in range(18, 22)
)
_BOARD_DIGEST_DOMAIN = b"generals-bots-run4-board-v1\0"
_POOL_DIGEST_DOMAIN = b"generals-bots-run4-pool-v1\0"
_SHARD_ID_DOMAIN = b"generals-bots-run4-shard-id-v1\0"


class PoolGenerationError(RuntimeError):
    """A requested unique, in-band shard could not be generated."""


class SpawnBandViolation(ValueError):
    """A generated board lies outside the requested curriculum band."""


def _exact_nonnegative_int(value: Any, name: str, *, maximum: int | None = None) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    if maximum is not None and value > maximum:
        raise ValueError(f"{name} must be at most {maximum}")
    return value


def _update_bytes(digest: Any, payload: bytes | memoryview) -> None:
    payload = memoryview(payload).cast("B")
    digest.update(struct.pack("<Q", len(payload)))
    digest.update(payload)


def _canonical_array(value: Any) -> np.ndarray:
    array = np.asarray(jax.device_get(value))
    if array.dtype.hasobject:
        raise TypeError("pool state cannot contain object arrays")
    canonical_dtype = array.dtype.newbyteorder("<")
    return np.ascontiguousarray(array.astype(canonical_dtype, copy=False))


def board_digest(state: GameState) -> str:
    """Hash one initial board, excluding reset-cursor bookkeeping."""

    if not isinstance(state, GameState):
        raise TypeError("state must be a GameState")
    digest = hashlib.sha256(_BOARD_DIGEST_DOMAIN)
    for name in (
        "armies",
        "ownership",
        "ownership_neutral",
        "generals",
        "castles",
        "mountains",
        "passable",
        "general_positions",
        "grid_dims",
        "time",
        "winner",
    ):
        array = _canonical_array(getattr(state, name))
        _update_bytes(digest, name.encode("ascii"))
        _update_bytes(digest, array.dtype.str.encode("ascii"))
        digest.update(struct.pack("<Q", array.ndim))
        for dimension in array.shape:
            digest.update(struct.pack("<Q", int(dimension)))
        _update_bytes(digest, array)
    return digest.hexdigest()


def pool_digest(pool: GameState) -> str:
    """Hash an ordered pool independently of any legacy checkpoint helper."""

    if not isinstance(pool, GameState) or pool.armies.ndim != 3:
        raise TypeError("pool must be a batched GameState")
    digest = hashlib.sha256(_POOL_DIGEST_DOMAIN)
    for name in pool._fields:
        array = _canonical_array(getattr(pool, name))
        _update_bytes(digest, name.encode("ascii"))
        _update_bytes(digest, array.dtype.str.encode("ascii"))
        digest.update(struct.pack("<Q", array.ndim))
        for dimension in array.shape:
            digest.update(struct.pack("<Q", int(dimension)))
        _update_bytes(digest, array)
    return digest.hexdigest()


def independent_spawn_distance(state: GameState) -> int | None:
    """Shortest general-to-general path using a plain Python BFS.

    This intentionally does not call ``generals.core.grid`` distance helpers,
    so validation can catch a generator/distance-field defect rather than
    comparing one implementation with itself.
    """

    if not isinstance(state, GameState):
        raise TypeError("state must be a GameState")
    dimensions = np.asarray(jax.device_get(state.grid_dims))
    if dimensions.shape != (2,):
        raise ValueError("state.grid_dims must have shape (2,)")
    height, width = (int(value) for value in dimensions)
    if not (1 <= height <= state.passable.shape[0] and 1 <= width <= state.passable.shape[1]):
        raise ValueError("state.grid_dims exceed the physical board")
    positions = np.asarray(jax.device_get(state.general_positions), dtype=np.int64)
    if positions.shape != (2, 2):
        raise ValueError("state.general_positions must have shape (2,2)")
    start = tuple(int(value) for value in positions[0])
    goal = tuple(int(value) for value in positions[1])
    passable = np.asarray(jax.device_get(state.passable), dtype=bool)[:height, :width]
    for name, position in (("first", start), ("second", goal)):
        row, col = position
        if not (0 <= row < height and 0 <= col < width and passable[row, col]):
            raise ValueError(f"{name} general position is not passable and in bounds")

    distances = {start: 0}
    queue = deque([start])
    while queue:
        row, col = queue.popleft()
        if (row, col) == goal:
            return distances[(row, col)]
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            neighbor = (row + dr, col + dc)
            nr, nc = neighbor
            if (
                0 <= nr < height
                and 0 <= nc < width
                and passable[nr, nc]
                and neighbor not in distances
            ):
                distances[neighbor] = distances[(row, col)] + 1
                queue.append(neighbor)
    return None


def validate_spawn_band(state: GameState, stage: CurriculumStage) -> int:
    """Return the independent distance or reject a generator fallback."""

    if not isinstance(stage, CurriculumStage):
        raise TypeError("stage must be a CurriculumStage")
    distance = independent_spawn_distance(state)
    in_band = distance is not None and distance >= stage.min_distance
    if stage.max_distance is not None:
        in_band = in_band and distance <= stage.max_distance
    if not in_band:
        upper = "null" if stage.max_distance is None else str(stage.max_distance)
        raise SpawnBandViolation(
            f"generated spawn distance {distance!r} lies outside "
            f"[{stage.min_distance}, {upper}]"
        )
    return int(distance)


def _derive_keys(
    seed: int,
    stage_index: int,
    refresh_index: int,
    attempt: int,
    slots: Sequence[int],
):
    key = jrandom.PRNGKey(seed)
    for value in (POOL_KEY_DOMAIN, stage_index, refresh_index, attempt):
        key = jrandom.fold_in(key, value)
    slot_values = jnp.asarray(tuple(slots), dtype=jnp.uint32)
    return jax.vmap(lambda slot: jrandom.fold_in(key, slot))(slot_values)


def _generate_candidate_batch(
    env: GeneralsEnv,
    keys,
    height: int,
    width: int,
) -> GameState:
    """One replaceable seam used by tests to exercise rejection paths."""

    return env._make_pool_batch(keys, height, width)


def _state_at(batch: GameState, index: int) -> GameState:
    return jax.tree.map(lambda value: value[index], batch)


def _validate_initial_competition_state(state: GameState) -> None:
    height, width = (int(value) for value in np.asarray(state.grid_dims))
    if (height, width) not in COMPETITION_DIMENSIONS:
        raise ValueError(f"invalid competition dimensions {(height, width)}")
    if int(np.asarray(state.time)) != 0 or int(np.asarray(state.winner)) != -1:
        raise ValueError("pool candidates must be live turn-zero states")
    if bool(np.asarray(state.castles).any()):
        raise ValueError("competition maps must not contain initial castles")
    generals = np.asarray(state.generals)
    if int(generals.sum()) != 2:
        raise ValueError("competition maps must contain exactly two generals")
    rows = np.arange(state.mountains.shape[0])[:, None]
    cols = np.arange(state.mountains.shape[1])[None, :]
    padding = (rows >= height) | (cols >= width)
    if not bool(np.all(~padding | np.asarray(state.mountains))):
        raise ValueError("inactive competition padding must be mountains")


def _ordered_digest_root(digests: Sequence[str]) -> str:
    digest = hashlib.sha256(_POOL_DIGEST_DOMAIN)
    for value in digests:
        if type(value) is not str or len(value) != 64:
            raise ValueError("board digests must be SHA-256 hex strings")
        digest.update(bytes.fromhex(value))
    return digest.hexdigest()


@dataclass(frozen=True)
class PoolShardMetadata:
    """Small exact-resume identity for one immutable pool shard."""

    seed: int
    stage_index: int
    refresh_index: int
    pool_size: int
    min_distance: int
    max_distance: int | None
    max_attempts: int
    candidates_generated: int
    rejected_out_of_band: int
    rejected_duplicates: int
    dimension_counts: tuple[tuple[int, int, int], ...]
    board_digest_root: str
    pool_sha256: str
    format: str = POOL_SHARD_FORMAT
    version: int = POOL_SHARD_VERSION

    def __post_init__(self) -> None:
        _exact_nonnegative_int(self.seed, "seed", maximum=0xFFFFFFFF)
        for name in (
            "stage_index",
            "refresh_index",
            "pool_size",
            "min_distance",
            "max_attempts",
            "candidates_generated",
            "rejected_out_of_band",
            "rejected_duplicates",
        ):
            _exact_nonnegative_int(getattr(self, name), name)
        if self.pool_size <= 0 or self.min_distance <= 0 or self.max_attempts <= 0:
            raise ValueError("pool_size, min_distance, and max_attempts must be positive")
        if self.max_distance is not None:
            _exact_nonnegative_int(self.max_distance, "max_distance")
            if self.max_distance < self.min_distance:
                raise ValueError("max_distance must be at least min_distance")
        if self.format != POOL_SHARD_FORMAT or self.version != POOL_SHARD_VERSION:
            raise ValueError("pool shard format/version mismatch")
        if tuple((h, w) for h, w, _ in self.dimension_counts) != COMPETITION_DIMENSIONS:
            raise ValueError("dimension_counts must cover all competition dimensions in order")
        if sum(count for _, _, count in self.dimension_counts) != self.pool_size:
            raise ValueError("dimension counts must sum to pool_size")
        for name in ("board_digest_root", "pool_sha256"):
            value = getattr(self, name)
            if type(value) is not str or len(value) != 64:
                raise ValueError(f"{name} must be a SHA-256 hex string")
            try:
                bytes.fromhex(value)
            except ValueError as exc:
                raise ValueError(f"{name} must be hexadecimal") from exc

    @property
    def shard_id(self) -> str:
        canonical = json.dumps(
            self.to_dict(), sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        digest = hashlib.sha256(_SHARD_ID_DOMAIN)
        digest.update(canonical)
        return digest.hexdigest()

    def to_dict(self) -> dict[str, Any]:
        value = dataclasses.asdict(self)
        value["dimension_counts"] = [list(row) for row in self.dimension_counts]
        return value

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "PoolShardMetadata":
        if type(value) is not dict:
            raise TypeError("pool shard metadata must be an object")
        expected = {field.name for field in dataclasses.fields(cls)}
        if set(value) != expected:
            raise ValueError(
                "pool shard metadata fields mismatch: "
                f"missing={sorted(expected - set(value))}, "
                f"extra={sorted(set(value) - expected)}"
            )
        payload = dict(value)
        counts = payload.pop("dimension_counts")
        if type(counts) not in (list, tuple):
            raise TypeError("dimension_counts must be an array")
        payload["dimension_counts"] = tuple(tuple(row) for row in counts)
        return cls(**payload)


@dataclass(frozen=True)
class ValidatedPoolShard:
    env: GeneralsEnv
    pool: GameState
    metadata: PoolShardMetadata
    board_digests: tuple[str, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.env, GeneralsEnv):
            raise TypeError("shard env must be a GeneralsEnv")
        if not isinstance(self.pool, GameState) or self.pool.armies.ndim != 3:
            raise TypeError("shard pool must be a batched GameState")
        if not isinstance(self.metadata, PoolShardMetadata):
            raise TypeError("shard metadata must be PoolShardMetadata")
        if self.pool.armies.shape[0] != self.metadata.pool_size:
            raise ValueError("shard pool size does not match metadata")
        if len(self.board_digests) != self.metadata.pool_size:
            raise ValueError("board digest count does not match metadata")
        if len(set(self.board_digests)) != len(self.board_digests):
            raise ValueError("pool shard contains duplicate board digests")
        if _ordered_digest_root(self.board_digests) != self.metadata.board_digest_root:
            raise ValueError("pool shard board digest root mismatch")
        if pool_digest(self.pool) != self.metadata.pool_sha256:
            raise ValueError("pool shard checksum mismatch")


def generate_pool_shard(
    *,
    seed: int,
    stage: CurriculumStage,
    stage_index: int,
    refresh_index: int,
    pool_size: int,
    max_attempts: int = 4,
    env: GeneralsEnv | None = None,
) -> ValidatedPoolShard:
    """Generate an ordered, unique and independently spawn-validated shard.

    Reuse ``env`` for refreshes within one stage.  Creating a fresh environment
    per refresh would cause JAX to treat a new ``self`` object as a new static
    argument and needlessly rebuild all sixteen map-generation executables.
    """

    seed = _exact_nonnegative_int(seed, "seed", maximum=0xFFFFFFFF)
    stage_index = _exact_nonnegative_int(stage_index, "stage_index")
    refresh_index = _exact_nonnegative_int(refresh_index, "refresh_index")
    if not isinstance(stage, CurriculumStage):
        raise TypeError("stage must be a CurriculumStage")
    if type(pool_size) is not int or pool_size <= 0:
        raise ValueError("pool_size must be a positive integer")
    if pool_size % len(COMPETITION_DIMENSIONS):
        raise ValueError("pool_size must be divisible by all 16 competition dimensions")
    if type(max_attempts) is not int or max_attempts <= 0:
        raise ValueError("max_attempts must be a positive integer")

    expected_env = make_stage_environment(stage, pool_size=pool_size)
    if env is None:
        env = expected_env
    else:
        if not isinstance(env, GeneralsEnv):
            raise TypeError("env must be a GeneralsEnv or None")
        if env.pool_size != pool_size:
            raise ValueError("reused environment pool_size does not match request")
        if competition_rule_signature(env) != competition_rule_signature(expected_env):
            raise ValueError("reused environment changed a competition rule")
        if spawn_rule_signature(env) != (stage.min_distance, stage.max_distance):
            raise ValueError("reused environment has the wrong spawn band")

    per_dimension = pool_size // len(COMPETITION_DIMENSIONS)
    dimensions = tuple(
        COMPETITION_DIMENSIONS[slot % len(COMPETITION_DIMENSIONS)]
        for slot in range(pool_size)
    )
    accepted: list[GameState | None] = [None] * pool_size
    accepted_digests: list[str | None] = [None] * pool_size
    seen_digests: set[str] = set()
    generated = 0
    out_of_band = 0
    duplicates = 0

    for attempt in range(max_attempts):
        for height, width in COMPETITION_DIMENSIONS:
            slots = tuple(
                slot
                for slot, dimension in enumerate(dimensions)
                if dimension == (height, width) and accepted[slot] is None
            )
            if not slots:
                continue
            keys = _derive_keys(
                seed, stage_index, refresh_index, attempt, slots
            )
            batch = jax.device_get(
                _generate_candidate_batch(env, keys, height, width)
            )
            generated += len(slots)
            # Candidate acceptance is deliberately slot-ordered.  If a round
            # somehow contains two identical maps, the earlier slot wins and
            # the later one receives its deterministic next-attempt key.
            for batch_index, slot in enumerate(slots):
                state = _state_at(batch, batch_index)
                _validate_initial_competition_state(state)
                try:
                    validate_spawn_band(state, stage)
                except SpawnBandViolation:
                    out_of_band += 1
                    continue
                digest = board_digest(state)
                if digest in seen_digests:
                    duplicates += 1
                    continue
                seen_digests.add(digest)
                accepted[slot] = state
                accepted_digests[slot] = digest
        if all(state is not None for state in accepted):
            break

    missing = tuple(index for index, state in enumerate(accepted) if state is None)
    if missing:
        raise PoolGenerationError(
            "could not generate a unique in-band Run4 pool after "
            f"{max_attempts} attempts per slot; missing={missing[:16]!r}, "
            f"out_of_band={out_of_band}, duplicates={duplicates}"
        )

    concrete_states = tuple(state for state in accepted if state is not None)
    concrete_digests = tuple(
        digest for digest in accepted_digests if digest is not None
    )
    pool = jax.tree.map(lambda *values: jnp.stack(values), *concrete_states)
    # Reset cursor belongs to the collector allocator, not immutable board
    # identity.  Every stored initial state therefore starts from the same zero.
    pool = pool._replace(pool_idx=jnp.zeros((pool_size,), dtype=jnp.int32))
    counts = Counter(dimensions)
    dimension_counts = tuple(
        (height, width, counts[(height, width)])
        for height, width in COMPETITION_DIMENSIONS
    )
    if any(count != per_dimension for _, _, count in dimension_counts):
        raise RuntimeError("Run4 pool dimension balancing failed")

    metadata = PoolShardMetadata(
        seed=seed,
        stage_index=stage_index,
        refresh_index=refresh_index,
        pool_size=pool_size,
        min_distance=stage.min_distance,
        max_distance=stage.max_distance,
        max_attempts=max_attempts,
        candidates_generated=generated,
        rejected_out_of_band=out_of_band,
        rejected_duplicates=duplicates,
        dimension_counts=dimension_counts,
        board_digest_root=_ordered_digest_root(concrete_digests),
        pool_sha256=pool_digest(pool),
    )
    return ValidatedPoolShard(
        env=env,
        pool=pool,
        metadata=metadata,
        board_digests=concrete_digests,
    )


def refresh_index_for_update(update_step: int, refresh_every: int) -> int:
    """Deterministic shard number for a zero-based completed-update count."""

    update_step = _exact_nonnegative_int(update_step, "update_step")
    if type(refresh_every) is not int or refresh_every <= 0:
        raise ValueError("refresh_every must be a positive integer")
    return update_step // refresh_every


class ResetAllocation(NamedTuple):
    """One centralized allocation result; ``-1`` marks lanes not resetting."""

    indices: jnp.ndarray
    next_cursor: jnp.ndarray
    allocated: jnp.ndarray
    overflow: jnp.ndarray
    needs_refresh: jnp.ndarray


def allocate_sequential_reset_indices(
    reset_mask,
    cursor,
    pool_size: int,
) -> ResetAllocation:
    """Assign globally unique pool indices to the resetting lanes.

    This pure JAX helper is suitable for a jitted collector.  It never wraps:
    ``overflow`` means the caller must discard the allocation and install the
    next deterministic shard.  ``needs_refresh`` also becomes true when the
    allocation consumed the shard exactly, allowing a refresh before the next
    episode boundary.
    """

    if type(pool_size) is not int or pool_size <= 0:
        raise ValueError("pool_size must be a positive integer")
    mask = jnp.asarray(reset_mask)
    if mask.ndim != 1:
        raise ValueError("reset_mask must be a one-dimensional lane mask")
    if mask.dtype != jnp.bool_:
        raise TypeError("reset_mask must have boolean dtype")
    cursor = jnp.asarray(cursor)
    if cursor.shape != ():
        raise ValueError("cursor must be a scalar")
    if cursor.dtype == jnp.bool_ or not jnp.issubdtype(cursor.dtype, jnp.integer):
        raise TypeError("cursor must use an integer dtype")
    cursor = cursor.astype(jnp.int32)

    ranks = jnp.cumsum(mask.astype(jnp.int32)) - jnp.int32(1)
    allocated = jnp.sum(mask, dtype=jnp.int32)
    indices = jnp.where(mask, cursor + ranks, jnp.int32(-1))
    next_cursor = cursor + allocated
    size = jnp.int32(pool_size)
    return ResetAllocation(
        indices=indices,
        next_cursor=next_cursor,
        allocated=allocated,
        overflow=next_cursor > size,
        needs_refresh=next_cursor >= size,
    )


def initial_pool_allocation(num_lanes: int, pool_size: int) -> ResetAllocation:
    """Allocate distinct initial boards and return the next central cursor."""

    if type(num_lanes) is not int or num_lanes <= 0:
        raise ValueError("num_lanes must be a positive integer")
    if type(pool_size) is not int or pool_size <= 0:
        raise ValueError("pool_size must be a positive integer")
    if num_lanes > pool_size:
        raise ValueError("num_lanes cannot exceed pool_size")
    return allocate_sequential_reset_indices(
        jnp.ones((num_lanes,), dtype=jnp.bool_),
        jnp.int32(0),
        pool_size,
    )
