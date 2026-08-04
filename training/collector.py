"""Jitted, batched self-play rollout collection for the competition rules.

The collector keeps the physical engine state, both wire observations, both
post-observation actor memories, PRNG state, D4 assignment, and episode
bookkeeping on device.  One compiled chunk vmaps complete games and scans over
time.  Its history is deliberately canonical and compact: actor/critic inputs
are derived in the hot path but are not duplicated in storage.

Boundary handling is load-bearing.  ``GeneralsEnv.step`` returns observations
from the post-reset state, while ``TimeStep.last_state`` is the pre-reset
successor.  A truncation therefore evaluates its bootstrap from separately
observed ``last_state`` plus the old episode's updated memories.  A true
termination always bootstraps zero.  The next carry independently initializes
fresh memory from the reset frame.

D4 is episode augmentation, not engine state. Each environment receives one
symmetry at initialization and samples a fresh one only after an episode reset.
The exact canonical action returned by policy sampling is stored; a separately
inverse-transformed action is sent to the engine.
"""
from __future__ import annotations

import hashlib
import struct
from dataclasses import dataclass
from typing import Callable, NamedTuple

import jax
import jax.numpy as jnp
import jax.random as jrandom
import numpy as np

from generals.core import game
from generals.core.env import GeneralsEnv
from generals.core.game import GameState
from training import critic as C
from training import critic_features as CF
from training import features as F
from training import memory as M
from training import network as N
from training import policy as P
from training import symmetry as S
from training import wire as W


COLLECTOR_STATE_VERSION = 2
SNAPSHOT_VERSION = 2
NUM_PLAYERS = 2
TRUNCATION_BOOTSTRAP_CAPACITY = 32
ACTOR_PARAMS_SHARED = "shared"
ACTOR_PARAMS_PER_SEAT = "per_seat"
_ACTOR_PARAMS_MODES = (ACTOR_PARAMS_SHARED, ACTOR_PARAMS_PER_SEAT)
COMPETITION_DIMENSIONS = tuple(
    (height, width)
    for height in range(18, 22)
    for width in range(18, 22)
)

# These are the complete ``GeneralsEnv`` constructor-derived fields that can
# affect either pool provenance or subsequent transition/reset semantics. The
# values are copied into static snapshot metadata, never into the device carry.
_ENVIRONMENT_BINDING_FIELDS = (
    "mode",
    "_fixed_dims",
    "min_grid_size",
    "max_grid_size",
    "pad_to",
    "truncation",
    "mountain_density_range",
    "num_castles_range",
    "min_generals_distance",
    "max_generals_distance",
    "pool_size",
    "castle_val_range",
    "perfect_info",
    "build_castles",
    "deathtouch_turn",
)
_POOL_FINGERPRINT_DOMAIN = b"generals-bots-reset-pool-v1\0"

PolicyApply = Callable[
    [object, F.ActorInputs, jnp.ndarray],
    tuple[jnp.ndarray, jnp.ndarray],
]
CriticApply = Callable[[object, C.CriticInputs], C.CriticOutputs]


class CollectorState(NamedTuple):
    """Device-resident state at one pre-action instant.

    Leading shapes are ``B`` for games and ``2`` for absolute player order.
    ``observed_memories`` is atomically tagged with the turns of
    ``observations``. ``symmetries`` is fixed within an episode and changes
    only when that lane auto-resets.
    """

    game_state: GameState
    observations: W.WireFrame
    observed_memories: CF.ObservedMemories
    rng_keys: jnp.ndarray
    symmetries: jnp.ndarray
    episode_ids: jnp.ndarray
    episode_steps: jnp.ndarray


class RolloutStep(NamedTuple):
    """One time-major rollout record after stacking with ``lax.scan``."""

    game_state: GameState
    observations: W.WireFrame
    observed_memories: CF.ObservedMemories
    symmetries: jnp.ndarray
    episode_ids: jnp.ndarray
    episode_steps: jnp.ndarray
    episode_starts: jnp.ndarray
    actions: jnp.ndarray
    env_actions: jnp.ndarray
    behavior_log_probs: jnp.ndarray
    rewards: jnp.ndarray
    values: C.CriticOutputs
    bootstrap_values: C.CriticOutputs
    terminated: jnp.ndarray
    truncated: jnp.ndarray
    reset: jnp.ndarray
    winners: jnp.ndarray
    completed_lengths: jnp.ndarray


class _ScannedStep(NamedTuple):
    """Scan output before shifted/tail bootstrap values are assembled."""

    game_state: GameState
    observations: W.WireFrame
    observed_memories: CF.ObservedMemories
    symmetries: jnp.ndarray
    episode_ids: jnp.ndarray
    episode_steps: jnp.ndarray
    episode_starts: jnp.ndarray
    actions: jnp.ndarray
    env_actions: jnp.ndarray
    behavior_log_probs: jnp.ndarray
    rewards: jnp.ndarray
    values: C.CriticOutputs
    truncation_values: C.CriticOutputs
    terminated: jnp.ndarray
    truncated: jnp.ndarray
    reset: jnp.ndarray
    winners: jnp.ndarray
    completed_lengths: jnp.ndarray


class RolloutChunk(NamedTuple):
    """A complete time-major rollout plus the exactly resumable tail."""

    final_state: CollectorState
    steps: RolloutStep
    final_values: C.CriticOutputs


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True, eq=False)
class CollectorSnapshot:
    """Versioned continuation snapshot; the reset pool remains external.

    The reset pool's SHA-256 and the complete environment/rules signature are
    immutable host metadata. They bind the saved ``pool_idx`` cursor without
    copying the full pool into every snapshot. Snapshot and resume are host
    boundary operations: computing the content digest intentionally transfers
    the pool to the host and must not occur inside a jitted rollout.
    """

    state: CollectorState
    pool_size: int
    pool_sha256: str
    environment_signature: tuple
    snapshot_version: int = SNAPSHOT_VERSION
    collector_state_version: int = COLLECTOR_STATE_VERSION
    wire_abi_version: int = W.WIRE_ABI_VERSION
    memory_abi_version: int = M.MEMORY_ABI_VERSION

    def tree_flatten(self):
        children = (self.state,)
        metadata = (
            self.pool_size,
            self.pool_sha256,
            self.environment_signature,
            self.snapshot_version,
            self.collector_state_version,
            self.wire_abi_version,
            self.memory_abi_version,
        )
        return children, metadata

    @classmethod
    def tree_unflatten(cls, metadata, children):
        (
            pool_size,
            pool_sha256,
            environment_signature,
            snapshot_version,
            collector_state_version,
            wire_abi_version,
            memory_abi_version,
        ) = metadata
        (state,) = children
        return cls(
            state=state,
            pool_size=pool_size,
            pool_sha256=pool_sha256,
            environment_signature=environment_signature,
            snapshot_version=snapshot_version,
            collector_state_version=collector_state_version,
            wire_abi_version=wire_abi_version,
            memory_abi_version=memory_abi_version,
        )


def _pool_size(pool: GameState) -> int:
    if not isinstance(pool, GameState):
        raise TypeError("collector pool must be a batched GameState")
    if pool.armies.ndim != 3:
        raise ValueError(
            "collector pool armies must have shape (pool,H,W); "
            f"got {pool.armies.shape}"
        )
    size = pool.armies.shape[0]
    if size <= 0:
        raise ValueError("collector pool must contain at least one state")
    for name in pool._fields:
        if getattr(pool, name).shape[0] != size:
            raise ValueError(
                "every collector pool leaf must share its leading axis; "
                f"{name} has shape {getattr(pool, name).shape}"
            )
    return size


def _normalize_environment_value(value):
    """Return hashable, process-stable host metadata for one env field."""
    if isinstance(value, np.generic):
        value = value.item()
    if value is None or type(value) in (bool, int, float, str):
        return value
    if isinstance(value, tuple):
        return tuple(_normalize_environment_value(item) for item in value)
    raise TypeError(
        "collector environment metadata must contain only scalar/tuple "
        f"values; got {type(value).__name__}"
    )


def _environment_signature(env: GeneralsEnv) -> tuple:
    """Return the complete immutable rules/pool-provenance signature."""
    if not isinstance(env, GeneralsEnv):
        raise TypeError("snapshot environment must be a GeneralsEnv")
    return tuple(
        (
            name,
            _normalize_environment_value(getattr(env, name)),
        )
        for name in _ENVIRONMENT_BINDING_FIELDS
    )


def _update_fingerprint(digest, payload) -> None:
    payload = memoryview(payload).cast("B")
    digest.update(struct.pack("<Q", len(payload)))
    digest.update(payload)


def _pool_sha256(pool: GameState) -> str:
    """Hash all reset-pool fields canonically at the host boundary.

    This deliberately synchronizes and transfers the immutable pool to host
    memory. It belongs in snapshot persistence/restore code, never in a jitted
    collector step.
    """
    _pool_size(pool)
    digest = hashlib.sha256()
    digest.update(_POOL_FINGERPRINT_DOMAIN)
    for name in pool._fields:
        value = getattr(pool, name)
        if isinstance(value, jax.core.Tracer):
            raise TypeError(
                "reset-pool fingerprinting is a host operation and cannot "
                "run on traced values"
            )
        array = np.asarray(jax.device_get(value))
        if array.dtype.hasobject:
            raise TypeError(
                f"reset-pool field {name} cannot use object dtype"
            )
        canonical_dtype = array.dtype.newbyteorder("<")
        array = np.ascontiguousarray(
            array.astype(canonical_dtype, copy=False)
        )
        _update_fingerprint(digest, name.encode("utf-8"))
        _update_fingerprint(digest, array.dtype.str.encode("ascii"))
        digest.update(struct.pack("<Q", array.ndim))
        for dimension in array.shape:
            digest.update(struct.pack("<Q", int(dimension)))
        _update_fingerprint(digest, array)
    return digest.hexdigest()


def _validate_environment_pool(env: GeneralsEnv, pool: GameState) -> int:
    """Validate the external reset context before hashing or resuming."""
    if not isinstance(env, GeneralsEnv):
        raise TypeError("snapshot environment must be a GeneralsEnv")
    pool_size = _pool_size(pool)
    if type(env.pool_size) is not int or env.pool_size != pool_size:
        raise ValueError(
            "snapshot environment pool size must match the reset pool: "
            f"got {env.pool_size!r} and {pool_size}"
        )
    return pool_size


def create_competition_pool(key, pool_size: int) -> tuple[GeneralsEnv, GameState]:
    """Pre-generate an equal-size pool over all 16 competition rectangles."""
    if type(pool_size) is not int or pool_size < len(COMPETITION_DIMENSIONS):
        raise ValueError(
            "competition pool_size must be an integer of at least 16"
        )
    if pool_size % len(COMPETITION_DIMENSIONS):
        raise ValueError(
            "competition pool_size must be divisible by the 16 H/W pairs"
        )
    env = GeneralsEnv(mode="competition", pool_size=pool_size)
    pool, _ = env.reset(key)
    actual_size = _pool_size(pool)
    if actual_size != pool_size:
        raise RuntimeError(
            f"requested {pool_size} competition maps, generated {actual_size}"
        )
    return env, pool


def _observe_both(states: GameState):
    def observe_one(state):
        player0 = game.get_observation(state, 0)
        player1 = game.get_observation(state, 1)
        return jax.tree.map(
            lambda left, right: jnp.stack([left, right]),
            player0,
            player1,
        )

    return jax.vmap(observe_one)(states)


def _validate_collector_state(state: CollectorState) -> int:
    if not isinstance(state, CollectorState):
        raise TypeError("collector state must be a CollectorState")
    if not isinstance(state.game_state, GameState):
        raise TypeError("collector game_state must be a batched GameState")
    if state.game_state.armies.ndim != 3:
        raise ValueError(
            "collector game_state armies must have shape (B,H,W); "
            f"got {state.game_state.armies.shape}"
        )
    batch_size, height, width = state.game_state.armies.shape
    if batch_size <= 0:
        raise ValueError("collector batch must contain at least one game")

    for name in state.game_state._fields:
        if getattr(state.game_state, name).shape[0] != batch_size:
            raise ValueError(
                "every game-state leaf must share the batch axis; "
                f"{name} has shape {getattr(state.game_state, name).shape}"
            )

    frame_grid_shape = (batch_size, NUM_PLAYERS, height, width)
    for name in ("type_grid", "owner_grid", "army_grid"):
        value = getattr(state.observations, name)
        if value.shape != frame_grid_shape:
            raise ValueError(
                f"collector observation {name} must have shape "
                f"{frame_grid_shape}, got {value.shape}"
            )
    for name in ("turn", "my_land", "my_army", "opp_land", "opp_army"):
        value = getattr(state.observations, name)
        if value.shape != (batch_size, NUM_PLAYERS):
            raise ValueError(
                f"collector observation {name} must have shape "
                f"{(batch_size, NUM_PLAYERS)}, got {value.shape}"
            )

    memories = state.observed_memories
    if not isinstance(memories, CF.ObservedMemories):
        raise TypeError("collector memories must be ObservedMemories")
    if memories.observed_turns.shape != (batch_size, NUM_PLAYERS):
        raise ValueError(
            "observed memory turns must have shape (B,2); got "
            f"{memories.observed_turns.shape}"
        )
    for name in memories.memory._fields:
        value = getattr(memories.memory, name)
        if value.shape != frame_grid_shape:
            raise ValueError(
                f"collector memory {name} must have shape "
                f"{frame_grid_shape}, got {value.shape}"
            )

    rng_keys = state.rng_keys
    if rng_keys.ndim == 0 or rng_keys.shape[0] != batch_size:
        raise ValueError("collector rng_keys must have leading shape B")
    if jax.dtypes.issubdtype(rng_keys.dtype, jax.dtypes.prng_key):
        expected_rng_shape = (batch_size,)
        rng_kind = "typed"
    else:
        if rng_keys.dtype != jnp.uint32:
            raise TypeError(
                "collector legacy rng_keys must have dtype uint32"
            )
        expected_rng_shape = (batch_size, 2)
        rng_kind = "legacy"
    if rng_keys.shape != expected_rng_shape:
        raise ValueError(
            f"collector {rng_kind} rng_keys must have shape "
            f"{expected_rng_shape}, got {rng_keys.shape}"
        )
    vector_fields = {
        "symmetries": state.symmetries,
        "episode_ids": state.episode_ids,
        "episode_steps": state.episode_steps,
    }
    for name, value in vector_fields.items():
        if value.shape != (batch_size,):
            raise ValueError(
                f"collector {name} must have shape ({batch_size},), "
                f"got {value.shape}"
            )
    if state.symmetries.dtype != jnp.int32:
        raise TypeError("collector symmetries must have dtype int32")
    if not isinstance(state.symmetries, jax.core.Tracer):
        concrete_symmetries = np.asarray(jax.device_get(state.symmetries))
        invalid_symmetries = (concrete_symmetries < 0) | (
            concrete_symmetries >= S.NUM_SYMS
        )
        if np.any(invalid_symmetries):
            raise ValueError("collector symmetries must contain values in [0, 7]")
    if state.episode_ids.dtype != jnp.int32:
        raise TypeError("collector episode_ids must have dtype int32")
    if state.episode_steps.dtype != jnp.int32:
        raise TypeError("collector episode_steps must have dtype int32")
    return batch_size


def initialize_from_pool(
    pool: GameState,
    key,
    *,
    num_envs: int | None = None,
    symmetries: jnp.ndarray | None = None,
) -> CollectorState:
    """Create independent frame-zero collector lanes from pool members.

    Pool members themselves are the initial states; the extra scalar state
    returned by ``GeneralsEnv.reset`` must not be used for a mixed-size batch.
    Reset cursors are staggered so every lane does not restart from pool[0].
    """
    pool_size = _pool_size(pool)
    if num_envs is None:
        num_envs = pool_size
    if type(num_envs) is not int or not 0 < num_envs <= pool_size:
        raise ValueError(
            f"num_envs must be an integer in 1..{pool_size}, got {num_envs!r}"
        )

    states = jax.tree.map(lambda value: value[:num_envs], pool)
    next_pool_indices = (
        jnp.arange(num_envs, dtype=jnp.int32) + jnp.int32(1)
    ) % jnp.int32(pool_size)
    states = states._replace(pool_idx=next_pool_indices)

    observations = W.encode_wire(_observe_both(states))
    memories = M.init_from_frame(observations)
    observed_memories = CF.ObservedMemories(
        memory=memories,
        observed_turns=observations.turn,
    )

    action_key, symmetry_key = jrandom.split(key)
    rng_keys = jrandom.split(action_key, num_envs)
    if symmetries is None:
        symmetries = jrandom.randint(
            symmetry_key,
            (num_envs,),
            minval=0,
            maxval=S.NUM_SYMS,
            dtype=jnp.int32,
        )
    else:
        symmetries = jnp.asarray(symmetries)
        if symmetries.shape != (num_envs,):
            raise ValueError(
                f"symmetries must have shape ({num_envs},), "
                f"got {symmetries.shape}"
            )
        if symmetries.dtype != jnp.int32:
            raise TypeError("symmetries must have dtype int32")

    collector_state = CollectorState(
        game_state=states,
        observations=observations,
        observed_memories=observed_memories,
        rng_keys=rng_keys,
        symmetries=symmetries,
        episode_ids=jnp.zeros((num_envs,), dtype=jnp.int32),
        episode_steps=jnp.zeros((num_envs,), dtype=jnp.int32),
    )
    _validate_collector_state(collector_state)
    return collector_state


def snapshot(
    state: CollectorState,
    pool: GameState,
    env: GeneralsEnv,
) -> CollectorSnapshot:
    """Capture a continuation and bind its external reset context.

    This is a host persistence operation: hashing the pool synchronizes and
    transfers it from the device. The saved frame/memory pair is not observed
    again, and the device carry itself is preserved exactly.
    """
    _validate_collector_state(state)
    pool_size = _validate_environment_pool(env, pool)
    return CollectorSnapshot(
        state=state,
        pool_size=pool_size,
        pool_sha256=_pool_sha256(pool),
        environment_signature=_environment_signature(env),
    )


def resume(
    saved: CollectorSnapshot,
    pool: GameState,
    env: GeneralsEnv,
) -> CollectorState:
    """Validate all host bindings and return the exact saved device carry.

    Resume is intentionally outside the jitted hot path because validating the
    immutable reset pool requires a host-side content digest.
    """
    if not isinstance(saved, CollectorSnapshot):
        raise TypeError("resume requires a CollectorSnapshot")
    static_versions = {
        "snapshot": (saved.snapshot_version, SNAPSHOT_VERSION),
        "collector state": (
            saved.collector_state_version,
            COLLECTOR_STATE_VERSION,
        ),
        "wire ABI": (saved.wire_abi_version, W.WIRE_ABI_VERSION),
        "memory ABI": (saved.memory_abi_version, M.MEMORY_ABI_VERSION),
    }
    for name, (actual, expected) in static_versions.items():
        if type(actual) is not int or actual != expected:
            raise ValueError(
                f"snapshot {name} version mismatch: got {actual!r}, "
                f"expected {expected}"
            )

    if (
        type(saved.pool_sha256) is not str
        or len(saved.pool_sha256) != hashlib.sha256().digest_size * 2
    ):
        raise ValueError("snapshot reset-pool fingerprint is invalid")
    if type(saved.environment_signature) is not tuple:
        raise ValueError("snapshot environment/rules signature is invalid")

    actual_pool_size = _validate_environment_pool(env, pool)
    if type(saved.pool_size) is not int or saved.pool_size != actual_pool_size:
        raise ValueError(
            "snapshot reset-pool size mismatch: "
            f"got {saved.pool_size!r}, expected {actual_pool_size}"
        )

    actual_environment_signature = _environment_signature(env)
    if saved.environment_signature != actual_environment_signature:
        raise ValueError(
            "snapshot environment/rules mismatch: "
            f"got {actual_environment_signature!r}, "
            f"expected {saved.environment_signature!r}"
        )

    actual_pool_sha256 = _pool_sha256(pool)
    if saved.pool_sha256 != actual_pool_sha256:
        raise ValueError(
            "snapshot reset-pool contents mismatch: "
            f"got {actual_pool_sha256}, expected {saved.pool_sha256}"
        )

    _validate_collector_state(saved.state)
    return saved.state


def _concrete_lane_indices(indices, batch_size: int, *, name: str):
    """Validate host-boundary lane indices and return device int32 indices."""
    if isinstance(indices, jax.core.Tracer):
        raise TypeError(f"{name} must be concrete at the between-chunk boundary")
    values = np.asarray(jax.device_get(indices))
    if values.ndim != 1:
        raise ValueError(f"{name} must have shape (K,), got {values.shape}")
    if values.size == 0:
        raise ValueError(f"{name} must contain at least one lane")
    if not np.issubdtype(values.dtype, np.integer):
        raise TypeError(f"{name} must have an integer dtype")
    normalized = values.astype(np.int64, copy=False)
    if np.any((normalized < 0) | (normalized >= batch_size)):
        raise ValueError(f"{name} must contain values in [0, {batch_size})")
    if np.unique(normalized).size != normalized.size:
        raise ValueError(f"{name} must not contain duplicate lanes")
    return jnp.asarray(normalized, dtype=jnp.int32)


def select_collector_lanes(
    state: CollectorState,
    lane_indices,
) -> CollectorState:
    """Select complete continuation lanes for a reservoir snapshot.

    Selection is a host-boundary operation between rollout chunks. Every
    physical-state, observation, memory, RNG, D4, and episode field is retained.
    """
    batch_size = _validate_collector_state(state)
    indices = _concrete_lane_indices(
        lane_indices, batch_size, name="lane_indices"
    )
    selected = jax.tree.map(lambda value: value[indices], state)
    _validate_collector_state(selected)
    return selected


def snapshot_lanes(
    state: CollectorState,
    lane_indices,
    pool: GameState,
    env: GeneralsEnv,
) -> CollectorSnapshot:
    """Capture selected lanes with the same pool/rules binding as a full batch."""
    return snapshot(select_collector_lanes(state, lane_indices), pool, env)


def replace_collector_lanes(
    state: CollectorState,
    lane_indices,
    replacements: CollectorState,
) -> CollectorState:
    """Replace complete lanes without re-observing or altering their context."""
    batch_size = _validate_collector_state(state)
    replacement_size = _validate_collector_state(replacements)
    indices = _concrete_lane_indices(
        lane_indices, batch_size, name="lane_indices"
    )
    if indices.shape[0] != replacement_size:
        raise ValueError(
            "replacement batch must match lane_indices length: "
            f"got {replacement_size} and {indices.shape[0]}"
        )
    if jax.tree.structure(state) != jax.tree.structure(replacements):
        raise TypeError("replacement collector state structure must match target")

    def replace_leaf(target, replacement):
        if target.shape[1:] != replacement.shape[1:]:
            raise ValueError(
                "replacement collector leaves must match trailing shapes: "
                f"got {target.shape} and {replacement.shape}"
            )
        if target.dtype != replacement.dtype:
            raise TypeError(
                "replacement collector leaves must preserve dtypes: "
                f"got {target.dtype} and {replacement.dtype}"
            )
        return target.at[indices].set(replacement)

    updated = jax.tree.map(replace_leaf, state, replacements)
    _validate_collector_state(updated)
    return updated


def inject_snapshot_lanes(
    state: CollectorState,
    lane_indices,
    saved: CollectorSnapshot,
    pool: GameState,
    env: GeneralsEnv,
) -> CollectorState:
    """Validate a reservoir snapshot and inject its complete continuation lanes."""
    replacements = resume(saved, pool, env)
    return replace_collector_lanes(state, lane_indices, replacements)


def _transform_spatial_dynamic(tree, symmetry):
    return S.transform_spatial_tree_dynamic(tree, symmetry)


def _inverse_action_dynamic(action, symmetry):
    return S.transform_action_dynamic(
        action,
        S.INVERSE_ARR[symmetry],
        F.ACTOR_BOARD_SIZE,
        F.ACTOR_BOARD_SIZE,
    )


def _default_policy_apply(params, inputs, key):
    outputs = N.actor_forward(params, inputs)
    distribution = P.make_dist(
        outputs,
        inputs.move_mask8,
        inputs.build_mask,
    )
    return P.sample(key, distribution)


def _actor_inputs_one_game(frames, memories, grid_dims):
    seats = jnp.arange(NUM_PLAYERS, dtype=jnp.int32)
    player_dims = jnp.broadcast_to(
        grid_dims[None, :], (NUM_PLAYERS, grid_dims.shape[0])
    )
    return jax.vmap(F.actor_inputs, in_axes=(0, 0, 0, 0))(
        frames,
        memories,
        seats,
        player_dims,
    )


def _validate_actor_params_mode(actor_params_mode: str) -> None:
    if actor_params_mode not in _ACTOR_PARAMS_MODES:
        raise ValueError(
            "actor_params_mode must be 'shared' or 'per_seat', "
            f"got {actor_params_mode!r}"
        )


def _policy_one_game(
    policy_apply,
    params,
    inputs,
    keys,
    actor_params_mode: str,
):
    params_in_axes = None if actor_params_mode == ACTOR_PARAMS_SHARED else 0
    return jax.vmap(policy_apply, in_axes=(params_in_axes, 0, 0))(
        params,
        inputs,
        keys,
    )


def _critic_inputs_one_game(state, observed_memories):
    seats = jnp.arange(NUM_PLAYERS, dtype=jnp.int32)
    return jax.vmap(
        lambda seat: CF.critic_inputs(state, observed_memories, seat)
    )(seats)


def _critic_one_game(critic_apply, params, inputs):
    return jax.vmap(critic_apply, in_axes=(None, 0))(params, inputs)


def _critic_values(
    critic_apply,
    params,
    states,
    observed_memories,
    symmetries,
):
    inputs = jax.vmap(_critic_inputs_one_game)(states, observed_memories)
    transformed = jax.vmap(_transform_spatial_dynamic)(inputs, symmetries)
    return jax.vmap(
        lambda one_inputs: _critic_one_game(
            critic_apply, params, one_inputs
        )
    )(transformed)


def collector_step(
    env: GeneralsEnv,
    actor_params,
    critic_params,
    pool: GameState,
    state: CollectorState,
    *,
    policy_apply: PolicyApply = _default_policy_apply,
    critic_apply: CriticApply = C.critic_forward,
    actor_params_mode: str = ACTOR_PARAMS_SHARED,
    truncation_bootstrap_capacity: int = TRUNCATION_BOOTSTRAP_CAPACITY,
) -> tuple[CollectorState, _ScannedStep]:
    """Pure one-turn transition shared by the jitted and Python collectors."""
    _validate_actor_params_mode(actor_params_mode)
    if (
        type(truncation_bootstrap_capacity) is not int
        or truncation_bootstrap_capacity <= 0
    ):
        raise ValueError("truncation_bootstrap_capacity must be a positive int")
    _validate_collector_state(state)
    actual_pool_size = _pool_size(pool)
    if actual_pool_size != env.pool_size:
        raise ValueError(
            "collector pool size must match GeneralsEnv.pool_size: "
            f"got {actual_pool_size} and {env.pool_size}"
        )
    current_memories = state.observed_memories.memory

    actor_inputs = jax.vmap(_actor_inputs_one_game)(
        state.observations,
        current_memories,
        state.game_state.grid_dims,
    )
    actor_inputs = jax.vmap(_transform_spatial_dynamic)(
        actor_inputs, state.symmetries
    )

    split_keys = jax.vmap(lambda key: jrandom.split(key, 4))(state.rng_keys)
    next_rng_keys = split_keys[:, 0]
    symmetry_keys = split_keys[:, 1]
    action_keys = split_keys[:, 2:]
    actions, behavior_log_probs = jax.vmap(
        lambda inputs, keys: _policy_one_game(
            policy_apply,
            actor_params,
            inputs,
            keys,
            actor_params_mode,
        )
    )(actor_inputs, action_keys)

    # ``actions`` is the exact canonical sample and is the PPO behavior action.
    # Only the separate inverse-D4 copy enters the physical engine.
    env_actions = jax.vmap(
        lambda player_actions, symmetry: jax.vmap(
            lambda action: _inverse_action_dynamic(action, symmetry)
        )(player_actions)
    )(actions, state.symmetries)

    values = _critic_values(
        critic_apply,
        critic_params,
        state.game_state,
        state.observed_memories,
        state.symmetries,
    )
    timestep, next_game_state = jax.vmap(
        env.step, in_axes=(0, 0, None)
    )(state.game_state, env_actions, pool)

    # Only truncations need the old episode's post-action value. Sparse,
    # desynchronized truncations are compacted into a small static critic batch.
    # A correctness-preserving full-batch branch handles synchronized overflow.
    zero_values = jax.tree.map(jnp.zeros_like, values)
    truncation_count = jnp.sum(timestep.truncated, dtype=jnp.int32)
    sparse_capacity = min(
        truncation_bootstrap_capacity, state.game_state.armies.shape[0]
    )

    def evaluate_last_states(last_states, old_memories, symmetries):
        last_observations = W.encode_wire(_observe_both(last_states))
        last_memories = M.update(old_memories, last_observations)
        last_observed_memories = CF.ObservedMemories(
            memory=last_memories,
            observed_turns=last_observations.turn,
        )
        return _critic_values(
            critic_apply,
            critic_params,
            last_states,
            last_observed_memories,
            symmetries,
        )

    def evaluate_full_batch(_):
        last_values = evaluate_last_states(
            timestep.last_state,
            current_memories,
            state.symmetries,
        )
        mask = timestep.truncated[:, None]
        return jax.tree.map(
            lambda value: jnp.where(mask, value, 0.0), last_values
        )

    def evaluate_sparse_batch(_):
        indices = jnp.nonzero(
            timestep.truncated,
            size=sparse_capacity,
            fill_value=0,
        )[0]
        last_states = jax.tree.map(
            lambda value: value[indices], timestep.last_state
        )
        old_memories = jax.tree.map(
            lambda value: value[indices], current_memories
        )
        sparse_values = evaluate_last_states(
            last_states,
            old_memories,
            state.symmetries[indices],
        )
        valid = jnp.arange(sparse_capacity) < truncation_count
        sparse_values = jax.tree.map(
            lambda value: jnp.where(valid[:, None], value, 0.0),
            sparse_values,
        )
        return jax.tree.map(
            lambda output, sparse: output.at[indices].add(sparse),
            zero_values,
            sparse_values,
        )

    def evaluate_nonempty(_):
        return jax.lax.cond(
            truncation_count <= sparse_capacity,
            evaluate_sparse_batch,
            evaluate_full_batch,
            operand=None,
        )

    truncation_values = jax.lax.cond(
        truncation_count > 0,
        evaluate_nonempty,
        lambda _: zero_values,
        operand=None,
    )

    next_observations = W.encode_wire(timestep.observation)
    reset = timestep.terminated | timestep.truncated
    reset_symmetries = jax.vmap(
        lambda key: jrandom.randint(
            key,
            (),
            minval=0,
            maxval=S.NUM_SYMS,
            dtype=jnp.int32,
        )
    )(symmetry_keys)
    next_symmetries = jnp.where(reset, reset_symmetries, state.symmetries)
    reset_players = jnp.broadcast_to(
        reset[:, None], reset.shape + (NUM_PLAYERS,)
    )
    # Fresh candidates for ongoing lanes are discarded. Zero only their turn
    # tags so eager checks still validate every frame that actually resets.
    fresh_observations = next_observations._replace(
        turn=jnp.where(reset_players, next_observations.turn, jnp.int32(0))
    )
    fresh_memories = M.init_from_frame(fresh_observations)
    next_memories = M.reset_or_update(
        fresh_memories,
        current_memories,
        next_observations,
        reset_players,
    )
    next_observed_memories = CF.ObservedMemories(
        memory=next_memories,
        observed_turns=next_observations.turn,
    )

    completed_lengths = jnp.where(
        reset, state.episode_steps + jnp.int32(1), jnp.int32(0)
    )
    next_state = CollectorState(
        game_state=next_game_state,
        observations=next_observations,
        observed_memories=next_observed_memories,
        rng_keys=next_rng_keys,
        # Augmentation is fixed within an episode and refreshed at reset.
        symmetries=next_symmetries,
        episode_ids=state.episode_ids + reset.astype(jnp.int32),
        episode_steps=jnp.where(
            reset,
            jnp.int32(0),
            state.episode_steps + jnp.int32(1),
        ),
    )
    scanned = _ScannedStep(
        game_state=state.game_state,
        observations=state.observations,
        observed_memories=state.observed_memories,
        symmetries=state.symmetries,
        episode_ids=state.episode_ids,
        episode_steps=state.episode_steps,
        episode_starts=state.episode_steps == 0,
        actions=actions,
        env_actions=env_actions,
        behavior_log_probs=behavior_log_probs,
        rewards=timestep.reward,
        values=values,
        truncation_values=truncation_values,
        terminated=timestep.terminated,
        truncated=timestep.truncated,
        reset=reset,
        winners=timestep.info.winner,
        completed_lengths=completed_lengths,
    )
    return next_state, scanned


def _finish_chunk(
    final_state: CollectorState,
    scanned: _ScannedStep,
    final_values: C.CriticOutputs,
) -> RolloutChunk:
    def bootstrap(value, truncation_value, tail_value):
        shifted = jnp.concatenate([value[1:], tail_value[None]], axis=0)
        terminated = scanned.terminated[..., None]
        truncated = scanned.truncated[..., None]
        return jnp.where(
            terminated,
            0.0,
            jnp.where(truncated, truncation_value, shifted),
        )

    bootstrap_values = C.CriticOutputs(
        full_value=bootstrap(
            scanned.values.full_value,
            scanned.truncation_values.full_value,
            final_values.full_value,
        ),
        opening_value=bootstrap(
            scanned.values.opening_value,
            scanned.truncation_values.opening_value,
            final_values.opening_value,
        ),
    )
    steps = RolloutStep(
        game_state=scanned.game_state,
        observations=scanned.observations,
        observed_memories=scanned.observed_memories,
        symmetries=scanned.symmetries,
        episode_ids=scanned.episode_ids,
        episode_steps=scanned.episode_steps,
        episode_starts=scanned.episode_starts,
        actions=scanned.actions,
        env_actions=scanned.env_actions,
        behavior_log_probs=scanned.behavior_log_probs,
        rewards=scanned.rewards,
        values=scanned.values,
        bootstrap_values=bootstrap_values,
        terminated=scanned.terminated,
        truncated=scanned.truncated,
        reset=scanned.reset,
        winners=scanned.winners,
        completed_lengths=scanned.completed_lengths,
    )
    return RolloutChunk(
        final_state=final_state,
        steps=steps,
        final_values=final_values,
    )


def make_rollout_chunk(
    env: GeneralsEnv,
    rollout_length: int,
    *,
    policy_apply: PolicyApply = _default_policy_apply,
    critic_apply: CriticApply = C.critic_forward,
    actor_params_mode: str = ACTOR_PARAMS_SHARED,
    truncation_bootstrap_capacity: int = TRUNCATION_BOOTSTRAP_CAPACITY,
):
    """Return one ``jax.jit``-compiled ``vmap``/``lax.scan`` rollout chunk."""
    if not isinstance(env, GeneralsEnv):
        raise TypeError("env must be a GeneralsEnv")
    if type(rollout_length) is not int or rollout_length <= 0:
        raise ValueError("rollout_length must be a positive Python int")
    _validate_actor_params_mode(actor_params_mode)
    if (
        type(truncation_bootstrap_capacity) is not int
        or truncation_bootstrap_capacity <= 0
    ):
        raise ValueError("truncation_bootstrap_capacity must be a positive int")

    def rollout(actor_params, critic_params, state, pool):
        def scan_step(carry, _):
            return collector_step(
                env,
                actor_params,
                critic_params,
                pool,
                carry,
                policy_apply=policy_apply,
                critic_apply=critic_apply,
                actor_params_mode=actor_params_mode,
                truncation_bootstrap_capacity=truncation_bootstrap_capacity,
            )

        final_state, scanned = jax.lax.scan(
            scan_step,
            state,
            xs=None,
            length=rollout_length,
        )
        final_values = _critic_values(
            critic_apply,
            critic_params,
            final_state.game_state,
            final_state.observed_memories,
            final_state.symmetries,
        )
        return _finish_chunk(final_state, scanned, final_values)

    return jax.jit(rollout)


def _reference_step(
    env: GeneralsEnv,
    actor_params,
    critic_params,
    pool: GameState,
    state: CollectorState,
    *,
    policy_apply: PolicyApply,
    critic_apply: CriticApply,
    actor_params_mode: str,
) -> tuple[CollectorState, _ScannedStep]:
    """Independent eager sequencing oracle for one collector transition.

    This deliberately duplicates the production step's orchestration instead
    of calling :func:`collector_step`. It shares leaf feature/model helpers,
    but independently sequences RNG, action transforms, the environment,
    truncation bootstrap, and reset memory. The reference path always
    evaluates the old-episode successor critic and masks it afterwards; the
    production path's device conditional is therefore also covered by parity.
    """
    _validate_collector_state(state)
    actual_pool_size = _pool_size(pool)
    if actual_pool_size != env.pool_size:
        raise ValueError(
            "collector pool size must match GeneralsEnv.pool_size: "
            f"got {actual_pool_size} and {env.pool_size}"
        )

    current_memories = state.observed_memories.memory
    actor_inputs = jax.vmap(_actor_inputs_one_game)(
        state.observations,
        current_memories,
        state.game_state.grid_dims,
    )
    actor_inputs = jax.vmap(_transform_spatial_dynamic)(
        actor_inputs, state.symmetries
    )

    split_keys = jax.vmap(lambda key: jrandom.split(key, 4))(state.rng_keys)
    next_rng_keys = split_keys[:, 0]
    symmetry_keys = split_keys[:, 1]
    action_keys = split_keys[:, 2:]
    actions, behavior_log_probs = jax.vmap(
        lambda inputs, keys: _policy_one_game(
            policy_apply,
            actor_params,
            inputs,
            keys,
            actor_params_mode,
        )
    )(actor_inputs, action_keys)
    env_actions = jax.vmap(
        lambda player_actions, symmetry: jax.vmap(
            lambda action: _inverse_action_dynamic(action, symmetry)
        )(player_actions)
    )(actions, state.symmetries)

    values = _critic_values(
        critic_apply,
        critic_params,
        state.game_state,
        state.observed_memories,
        state.symmetries,
    )
    timestep, next_game_state = jax.vmap(
        env.step, in_axes=(0, 0, None)
    )(state.game_state, env_actions, pool)

    last_observations = W.encode_wire(_observe_both(timestep.last_state))
    last_memories = M.update(current_memories, last_observations)
    last_observed_memories = CF.ObservedMemories(
        memory=last_memories,
        observed_turns=last_observations.turn,
    )
    last_values = _critic_values(
        critic_apply,
        critic_params,
        timestep.last_state,
        last_observed_memories,
        state.symmetries,
    )
    truncation_mask = timestep.truncated[:, None]
    truncation_values = jax.tree.map(
        lambda value: jnp.where(truncation_mask, value, 0.0),
        last_values,
    )

    next_observations = W.encode_wire(timestep.observation)
    reset = timestep.terminated | timestep.truncated
    reset_symmetries = jax.vmap(
        lambda key: jrandom.randint(
            key,
            (),
            minval=0,
            maxval=S.NUM_SYMS,
            dtype=jnp.int32,
        )
    )(symmetry_keys)
    next_symmetries = jnp.where(reset, reset_symmetries, state.symmetries)
    reset_players = jnp.broadcast_to(
        reset[:, None], reset.shape + (NUM_PLAYERS,)
    )
    # Match production while keeping the eager oracle valid under JAX checks.
    fresh_observations = next_observations._replace(
        turn=jnp.where(reset_players, next_observations.turn, jnp.int32(0))
    )
    fresh_memories = M.init_from_frame(fresh_observations)
    next_memories = M.reset_or_update(
        fresh_memories,
        current_memories,
        next_observations,
        reset_players,
    )
    next_observed_memories = CF.ObservedMemories(
        memory=next_memories,
        observed_turns=next_observations.turn,
    )
    completed_lengths = jnp.where(
        reset, state.episode_steps + jnp.int32(1), jnp.int32(0)
    )
    next_state = CollectorState(
        game_state=next_game_state,
        observations=next_observations,
        observed_memories=next_observed_memories,
        rng_keys=next_rng_keys,
        symmetries=next_symmetries,
        episode_ids=state.episode_ids + reset.astype(jnp.int32),
        episode_steps=jnp.where(
            reset,
            jnp.int32(0),
            state.episode_steps + jnp.int32(1),
        ),
    )
    scanned = _ScannedStep(
        game_state=state.game_state,
        observations=state.observations,
        observed_memories=state.observed_memories,
        symmetries=state.symmetries,
        episode_ids=state.episode_ids,
        episode_steps=state.episode_steps,
        episode_starts=state.episode_steps == 0,
        actions=actions,
        env_actions=env_actions,
        behavior_log_probs=behavior_log_probs,
        rewards=timestep.reward,
        values=values,
        truncation_values=truncation_values,
        terminated=timestep.terminated,
        truncated=timestep.truncated,
        reset=reset,
        winners=timestep.info.winner,
        completed_lengths=completed_lengths,
    )
    return next_state, scanned


def collect_reference(
    env: GeneralsEnv,
    rollout_length: int,
    actor_params,
    critic_params,
    state: CollectorState,
    pool: GameState,
    *,
    policy_apply: PolicyApply = _default_policy_apply,
    critic_apply: CriticApply = C.critic_forward,
    actor_params_mode: str = ACTOR_PARAMS_SHARED,
    truncation_bootstrap_capacity: int = TRUNCATION_BOOTSTRAP_CAPACITY,
) -> RolloutChunk:
    """Non-jitted Python-loop oracle with independent step sequencing."""
    if type(rollout_length) is not int or rollout_length <= 0:
        raise ValueError("rollout_length must be a positive Python int")
    _validate_actor_params_mode(actor_params_mode)
    if (
        type(truncation_bootstrap_capacity) is not int
        or truncation_bootstrap_capacity <= 0
    ):
        raise ValueError("truncation_bootstrap_capacity must be a positive int")
    scanned_steps = []
    carry = state
    for _ in range(rollout_length):
        carry, scanned = _reference_step(
            env,
            actor_params,
            critic_params,
            pool,
            carry,
            policy_apply=policy_apply,
            critic_apply=critic_apply,
            actor_params_mode=actor_params_mode,
        )
        scanned_steps.append(scanned)
    stacked = jax.tree.map(
        lambda *values: jnp.stack(values),
        *scanned_steps,
    )
    final_values = _critic_values(
        critic_apply,
        critic_params,
        carry.game_state,
        carry.observed_memories,
        carry.symmetries,
    )
    return _finish_chunk(carry, stacked, final_values)
