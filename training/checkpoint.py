"""Portable, fail-closed learner checkpoints through Stage 9.

One checkpoint is one atomically replaced ZIP file.  The outer container owns
the learner, optimizer, reset-pool, configuration, run provenance, curriculum, and opponent
archive schemas.  The collector continuation remains in its existing portable
format: saving creates it with :mod:`training.collector_persistence`, and
loading passes it through that module before the mandatory pool/rules-bound
``collector.resume`` validation.

The format deliberately uses no pickle.  Every numeric leaf has a fixed name,
dtype, shape, byte count, and SHA-256 digest.  The JSON manifest is itself
checksummed, rejects non-finite numbers, and has exact-key schemas throughout.
Writes use format 3; the exact format-2 Stage 6--8 schema remains readable.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
import zipfile
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, ContextManager

import jax
import jax.numpy as jnp
import numpy as np

from generals.core.env import GeneralsEnv
from generals.core.game import GameState
from training import build_reservoir as BR
from training import build_tracking as BT
from training import collector as R
from training import collector_persistence as CP
from training import critic as C
from training import critic_features as CF
from training import curriculum as CU
from training import deathtouch_reservoir as DR
from training import features as F
from training import learner as L
from training import memory as M
from training import network as N
from training import policy as P
from training import tactical_version as TV
from training import wire as W


FORMAT_NAME = "generals-bots.learner-checkpoint"
FORMAT_VERSION = 3
LEGACY_FORMAT_VERSION = 2
RUN_PROVENANCE_VERSION = 1
_MANIFEST_MEMBER = "manifest.json"
_MANIFEST_DIGEST_MEMBER = "manifest.sha256"
_COLLECTOR_MEMBER = "collector.snapshot"
_BUILD_RESERVOIR_MEMBER = "build_reservoir.snapshot"
_DEATHTOUCH_RESERVOIR_MEMBER = "deathtouch_reservoir.snapshot"
_MAX_ARRAY_DIMENSION = (1 << 31) - 1
_MAX_LEAF_NBYTES = (1 << 63) - 1
_FINITE_LEARNER_TREE_PREFIXES = (
    "learner.actor_params",
    "learner.critic_params",
    "optimizer.actor_m",
    "optimizer.actor_v",
    "optimizer.critic_m",
    "optimizer.critic_v",
)
_NONNEGATIVE_LEARNER_TREE_PREFIXES = (
    "optimizer.actor_v",
    "optimizer.critic_v",
)
_NONNEGATIVE_COUNTERS = frozenset(
    {"optimizer.step", "learner.update_step"}
)
_FINITE_LEARNER_LEAF_PREFIXES = tuple(
    f"{prefix}." for prefix in _FINITE_LEARNER_TREE_PREFIXES
)
_NONNEGATIVE_LEARNER_LEAF_PREFIXES = tuple(
    f"{prefix}." for prefix in _NONNEGATIVE_LEARNER_TREE_PREFIXES
)

# Public aliases make the complete checkpoint compatibility contract easy to
# inspect without duplicating ownership of the learner-side version numbers.
LEARNER_STATE_VERSION = L.LEARNER_STATE_VERSION
OPTIMIZER_STATE_VERSION = L.OPTIMIZER_STATE_VERSION
PPO_OBJECTIVE_VERSION = L.PPO_OBJECTIVE_VERSION
MIXED_PRECISION_POLICY_VERSION = L.MIXED_PRECISION_POLICY_VERSION

_PROVENANCE_VERSIONS = frozenset(
    {
        "actor_initialization_version",
        "critic_initialization_version",
    }
)

_POOL_BOOL_FIELDS = {
    "ownership",
    "ownership_neutral",
    "generals",
    "castles",
    "mountains",
    "passable",
}
_POOL_DTYPES = {
    field: np.dtype(np.bool_ if field in _POOL_BOOL_FIELDS else np.int32)
    for field in GameState._fields
}
_ENVIRONMENT_FIELDS = (
    "mode",
    "fixed_grid_dims",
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


class CheckpointFormatError(ValueError):
    """The checkpoint is corrupt, malformed, or incompatible."""


@dataclass(frozen=True)
class RunProvenance:
    """Immutable identity of the run that created a checkpoint lineage."""

    initial_seed: int
    version: int = RUN_PROVENANCE_VERSION

    def __post_init__(self):
        if (
            type(self.version) is not int
            or self.version != RUN_PROVENANCE_VERSION
        ):
            raise ValueError(
                "run provenance version must equal "
                f"{RUN_PROVENANCE_VERSION}"
            )
        if (
            type(self.initial_seed) is not int
            or not 0 <= self.initial_seed < (1 << 32)
        ):
            raise ValueError("run provenance initial_seed must be a uint32")

    def to_dict(self) -> dict[str, int]:
        return {
            "version": self.version,
            "initial_seed": self.initial_seed,
        }


@dataclass(frozen=True)
class CheckpointBundle:
    """Complete state needed to continue at an update boundary."""

    learner_state: L.LearnerState
    collector_state: R.CollectorState
    pool: GameState
    env: GeneralsEnv
    config: L.PPOConfig
    run_provenance: RunProvenance
    curriculum_state: Any
    opponent_archive_metadata: Any
    build_reservoir: BR.BuildReservoir | None = None
    deathtouch_reservoir: DR.DeathtouchReservoir | None = None


def _json_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


def _reject_nonfinite_json(token: str):
    raise CheckpointFormatError(
        f"checkpoint manifest contains invalid JSON value {token}"
    )


def _reject_duplicate_json_keys(pairs):
    value = {}
    for key, item in pairs:
        if key in value:
            raise CheckpointFormatError(
                f"checkpoint manifest contains duplicate object key {key!r}"
            )
        value[key] = item
    return value


def _require_exact_keys(value: Any, expected, context: str) -> dict:
    if type(value) is not dict:
        raise CheckpointFormatError(f"checkpoint {context} must be an object")
    actual_keys = set(value)
    expected_keys = set(expected)
    if actual_keys != expected_keys:
        missing = sorted(expected_keys - actual_keys)
        extra = sorted(actual_keys - expected_keys)
        raise CheckpointFormatError(
            f"checkpoint {context} fields mismatch: "
            f"missing={missing}, extra={extra}"
        )
    return value


def _require_int(value: Any, context: str) -> int:
    if type(value) is not int:
        raise CheckpointFormatError(f"checkpoint {context} must be an integer")
    return value


def _require_optional_int(value: Any, context: str) -> int | None:
    if value is not None and type(value) is not int:
        raise CheckpointFormatError(
            f"checkpoint {context} must be an integer or null"
        )
    return value


def _load_run_provenance(value: Any) -> RunProvenance:
    descriptor = _require_exact_keys(
        value,
        ("version", "initial_seed"),
        "run provenance",
    )
    version = _require_int(
        descriptor["version"], "run provenance version"
    )
    if version != RUN_PROVENANCE_VERSION:
        raise CheckpointFormatError(
            "checkpoint run provenance version mismatch: "
            f"got {version}, expected {RUN_PROVENANCE_VERSION}"
        )
    initial_seed = _require_int(
        descriptor["initial_seed"],
        "run provenance initial_seed",
    )
    if not 0 <= initial_seed < (1 << 32):
        raise CheckpointFormatError(
            "checkpoint run provenance initial_seed must be a uint32"
        )
    return RunProvenance(
        initial_seed=initial_seed,
        version=version,
    )


def _validate_json_metadata(value: Any, context: str) -> Any:
    """Return a detached value composed only of strict JSON data types."""
    if value is None or type(value) in (bool, int, str):
        return value
    if type(value) is float:
        if not math.isfinite(value):
            raise TypeError(f"{context} contains a non-finite float")
        return value
    if type(value) is list:
        return [
            _validate_json_metadata(item, f"{context}[{index}]")
            for index, item in enumerate(value)
        ]
    if type(value) is dict:
        normalized = {}
        for key, item in value.items():
            if type(key) is not str:
                raise TypeError(f"{context} object keys must be strings")
            normalized[key] = _validate_json_metadata(
                item, f"{context}.{key}"
            )
        return normalized
    raise TypeError(
        f"{context} must contain only JSON-compatible values, "
        f"got {type(value).__name__}"
    )


def _versions() -> dict[str, int]:
    return {
        "wire_abi_version": W.WIRE_ABI_VERSION,
        "memory_abi_version": M.MEMORY_ABI_VERSION,
        "actor_channel_abi_version": F.CHANNEL_ABI_VERSION,
        "actor_scalar_abi_version": F.SCALAR_ABI_VERSION,
        "action_abi_version": P.ACTION_ABI_VERSION,
        "tactical_version": TV.TACTICAL_VERSION,
        "actor_weight_abi_version": N.WEIGHT_ABI_VERSION,
        "actor_initialization_version": N.INITIALIZATION_VERSION,
        "critic_input_abi_version": CF.CRITIC_INPUT_ABI_VERSION,
        "critic_model_version": C.CRITIC_MODEL_VERSION,
        "critic_initialization_version": C.CRITIC_INITIALIZATION_VERSION,
        "curriculum_version": CU.CURRICULUM_VERSION,
        "build_curriculum_version": BR.BUILD_CURRICULUM_VERSION,
        "build_reservoir_version": BR.BUILD_RESERVOIR_VERSION,
        "deathtouch_curriculum_version": DR.DEATHTOUCH_CURRICULUM_VERSION,
        "deathtouch_reservoir_version": DR.DEATHTOUCH_RESERVOIR_VERSION,
        "build_tracker_version": BT.BUILD_TRACKER_VERSION,
        "collector_state_version": R.COLLECTOR_STATE_VERSION,
        "collector_snapshot_version": R.SNAPSHOT_VERSION,
        "collector_persistence_format_version": CP.FORMAT_VERSION,
        "learner_state_version": L.LEARNER_STATE_VERSION,
        "optimizer_state_version": L.OPTIMIZER_STATE_VERSION,
        "ppo_objective_version": L.PPO_OBJECTIVE_VERSION,
        "mixed_precision_policy_version": L.MIXED_PRECISION_POLICY_VERSION,
    }


def _legacy_v2_versions() -> dict[str, int]:
    """Return the exact version schema written by format-v2 checkpoints."""
    return {
        "wire_abi_version": W.WIRE_ABI_VERSION,
        "memory_abi_version": M.MEMORY_ABI_VERSION,
        "actor_channel_abi_version": F.CHANNEL_ABI_VERSION,
        "actor_scalar_abi_version": F.SCALAR_ABI_VERSION,
        "action_abi_version": P.ACTION_ABI_VERSION,
        "actor_weight_abi_version": N.WEIGHT_ABI_VERSION,
        "actor_initialization_version": N.INITIALIZATION_VERSION,
        "critic_input_abi_version": CF.CRITIC_INPUT_ABI_VERSION,
        "critic_model_version": C.CRITIC_MODEL_VERSION,
        "critic_initialization_version": C.CRITIC_INITIALIZATION_VERSION,
        "curriculum_version": CU.CURRICULUM_VERSION,
        "build_curriculum_version": BR.BUILD_CURRICULUM_VERSION,
        "build_reservoir_version": BR.BUILD_RESERVOIR_VERSION,
        "build_tracker_version": BT.BUILD_TRACKER_VERSION,
        "collector_state_version": R.COLLECTOR_STATE_VERSION,
        "collector_snapshot_version": R.SNAPSHOT_VERSION,
        "collector_persistence_format_version": CP.FORMAT_VERSION,
        "learner_state_version": L.LEARNER_STATE_VERSION,
        "optimizer_state_version": L.OPTIMIZER_STATE_VERSION,
        "ppo_objective_version": L.PPO_OBJECTIVE_VERSION,
        "mixed_precision_policy_version": L.MIXED_PRECISION_POLICY_VERSION,
    }


def _validate_versions(value: Any, expected: dict[str, int]) -> None:
    versions = _require_exact_keys(value, expected, "versions")
    for name, expected_value in expected.items():
        actual = _require_int(versions[name], f"version {name}")
        if name in _PROVENANCE_VERSIONS:
            if actual <= 0:
                raise CheckpointFormatError(
                    f"checkpoint version {name} must be positive"
                )
            continue
        if actual != expected_value:
            raise CheckpointFormatError(
                f"checkpoint {name} mismatch: got {actual}, "
                f"expected {expected_value}"
            )


def _host_array(value: Any, context: str) -> np.ndarray:
    if isinstance(value, jax.core.Tracer):
        raise TypeError(f"{context} must be concrete at the checkpoint boundary")
    try:
        array = np.asarray(jax.device_get(value))
    except (TypeError, ValueError) as error:
        raise TypeError(f"{context} must be an array") from error
    if array.dtype.hasobject:
        raise TypeError(f"{context} cannot use object dtype")
    return array


def _canonical_storage(array: np.ndarray) -> np.ndarray:
    shape = array.shape
    dtype = array.dtype
    if dtype.byteorder != "|":
        dtype = dtype.newbyteorder("<")
    return np.ascontiguousarray(array.astype(dtype, copy=False)).reshape(shape)


def _raw_entry(
    name: str,
    value: Any,
    member: str,
    *,
    expected_shape: tuple[int, ...],
    expected_dtype: np.dtype,
    require_finite: bool = False,
    require_nonnegative: bool = False,
) -> tuple[dict, bytes]:
    array = _host_array(value, name)
    expected_dtype = np.dtype(expected_dtype)
    if tuple(array.shape) != tuple(expected_shape):
        raise TypeError(
            f"checkpoint leaf {name} must have shape {expected_shape}, "
            f"got {array.shape}"
        )
    if np.dtype(array.dtype) != expected_dtype:
        raise TypeError(
            f"checkpoint leaf {name} must have dtype {expected_dtype}, "
            f"got {array.dtype}"
        )
    if require_finite and not bool(np.all(np.isfinite(array))):
        raise TypeError(
            f"checkpoint leaf {name} must contain only finite values"
        )
    if require_nonnegative and bool(np.any(array < 0)):
        raise TypeError(f"checkpoint leaf {name} must be non-negative")
    storage = _canonical_storage(array)
    payload = storage.tobytes(order="C")
    entry = {
        "name": name,
        "member": member,
        "encoding": "raw",
        "dtype": storage.dtype.str,
        "shape": list(storage.shape),
        "storage_dtype": storage.dtype.str,
        "storage_shape": list(storage.shape),
        "nbytes": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }
    return entry, payload


def _prng_entry(name: str, value: Any, member: str) -> tuple[dict, bytes]:
    if isinstance(value, jax.core.Tracer):
        raise TypeError(f"{name} must be concrete at the checkpoint boundary")
    if not hasattr(value, "dtype") or not hasattr(value, "shape"):
        raise TypeError(f"{name} must be a JAX PRNG key")
    if jax.dtypes.issubdtype(value.dtype, jax.dtypes.prng_key):
        if tuple(value.shape) != ():
            raise TypeError(
                f"checkpoint learner RNG key must be scalar, got {value.shape}"
            )
        storage = _canonical_storage(
            np.asarray(jax.device_get(jax.random.key_data(value)))
        )
        payload = storage.tobytes(order="C")
        entry = {
            "name": name,
            "member": member,
            "encoding": "jax_prng_key",
            "dtype": str(value.dtype),
            "shape": [],
            "storage_dtype": storage.dtype.str,
            "storage_shape": list(storage.shape),
            "nbytes": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
            "prng_impl": str(jax.random.key_impl(value)),
        }
        return entry, payload
    return _raw_entry(
        name,
        value,
        member,
        expected_shape=(2,),
        expected_dtype=np.dtype(np.uint32),
    )


def _named_tree_leaves(value: Any, path: tuple[str, ...] = ()):
    if type(value) is dict:
        if any(type(key) is not str for key in value):
            raise TypeError("checkpoint parameter dictionaries require string keys")
        for key in sorted(value):
            yield from _named_tree_leaves(value[key], (*path, key))
        return
    if type(value) is list:
        for index, child in enumerate(value):
            yield from _named_tree_leaves(child, (*path, str(index)))
        return
    yield ".".join(path), value


def _validate_tree_structure(actual: Any, template: Any, context: str) -> None:
    if type(template) is dict:
        if type(actual) is not dict or set(actual) != set(template):
            actual_keys = sorted(actual) if type(actual) is dict else None
            raise TypeError(
                f"{context} dictionary structure mismatch: "
                f"got {actual_keys}, expected {sorted(template)}"
            )
        for key in sorted(template):
            _validate_tree_structure(
                actual[key], template[key], f"{context}.{key}"
            )
        return
    if type(template) is list:
        if type(actual) is not list or len(actual) != len(template):
            actual_length = len(actual) if type(actual) is list else None
            raise TypeError(
                f"{context} list structure mismatch: got length "
                f"{actual_length}, expected {len(template)}"
            )
        for index, (actual_child, template_child) in enumerate(
            zip(actual, template)
        ):
            _validate_tree_structure(
                actual_child, template_child, f"{context}.{index}"
            )
        return
    if type(actual) in (dict, list):
        raise TypeError(f"{context} must be an array leaf")


def _actor_template() -> dict:
    return N.init_actor(jax.random.PRNGKey(0))


def _critic_template() -> dict:
    return C.init_critic(jax.random.PRNGKey(0))


def _append_tree(
    entries: list[dict],
    payloads: list[tuple[str, bytes]],
    prefix: str,
    value: Any,
    template: Any,
) -> None:
    _validate_tree_structure(value, template, prefix)
    actual_leaves = tuple(_named_tree_leaves(value))
    template_leaves = tuple(_named_tree_leaves(template))
    if tuple(name for name, _ in actual_leaves) != tuple(
        name for name, _ in template_leaves
    ):
        raise TypeError(f"{prefix} named parameter schema mismatch")
    for (path, actual), (_, expected) in zip(actual_leaves, template_leaves):
        name = f"{prefix}.{path}"
        member = f"leaves/{len(entries):04d}.bin"
        entry, payload = _raw_entry(
            name,
            actual,
            member,
            expected_shape=tuple(expected.shape),
            expected_dtype=np.dtype(expected.dtype),
            require_finite=prefix in _FINITE_LEARNER_TREE_PREFIXES,
            require_nonnegative=(
                prefix in _NONNEGATIVE_LEARNER_TREE_PREFIXES
            ),
        )
        entries.append(entry)
        payloads.append((member, payload))


def _counter_entry(name: str, value: Any, member: str) -> tuple[dict, bytes]:
    if type(value) is int:
        if not np.iinfo(np.int32).min <= value <= np.iinfo(np.int32).max:
            raise TypeError(f"checkpoint counter {name} is outside int32 range")
        value = np.asarray(value, dtype=np.int32)
    entry, payload = _raw_entry(
        name,
        value,
        member,
        expected_shape=(),
        expected_dtype=np.dtype(np.int32),
        require_nonnegative=name in _NONNEGATIVE_COUNTERS,
    )
    return entry, payload


def _pool_expected_shapes(pool: GameState) -> dict[str, tuple[int, ...]]:
    if not isinstance(pool, GameState):
        raise TypeError("checkpoint reset pool must be a GameState")
    armies = _host_array(pool.armies, "checkpoint reset pool armies")
    if armies.ndim != 3:
        raise TypeError(
            "checkpoint reset pool armies must have shape (P,H,W), "
            f"got {armies.shape}"
        )
    pool_size, height, width = armies.shape
    if pool_size <= 0 or height <= 0 or width <= 0:
        raise TypeError("checkpoint reset pool dimensions must be positive")
    return {
        "armies": (pool_size, height, width),
        "ownership": (pool_size, 2, height, width),
        "ownership_neutral": (pool_size, height, width),
        "generals": (pool_size, height, width),
        "castles": (pool_size, height, width),
        "mountains": (pool_size, height, width),
        "passable": (pool_size, height, width),
        "general_positions": (pool_size, 2, 2),
        "grid_dims": (pool_size, 2),
        "time": (pool_size,),
        "winner": (pool_size,),
        "pool_idx": (pool_size,),
    }


def _append_pool(
    entries: list[dict],
    payloads: list[tuple[str, bytes]],
    pool: GameState,
) -> None:
    shapes = _pool_expected_shapes(pool)
    for field in GameState._fields:
        name = f"pool.{field}"
        member = f"leaves/{len(entries):04d}.bin"
        entry, payload = _raw_entry(
            name,
            getattr(pool, field),
            member,
            expected_shape=shapes[field],
            expected_dtype=_POOL_DTYPES[field],
        )
        entries.append(entry)
        payloads.append((member, payload))


def _environment_metadata(env: GeneralsEnv) -> dict[str, Any]:
    if not isinstance(env, GeneralsEnv):
        raise TypeError("checkpoint environment must be a GeneralsEnv")

    def pair(value, context: str, element_type: type) -> list:
        if type(value) is not tuple or len(value) != 2 or any(
            type(item) is not element_type for item in value
        ):
            raise TypeError(f"checkpoint environment {context} is invalid")
        return list(value)

    fixed_dims = env._fixed_dims
    if fixed_dims is not None:
        fixed_dims = pair(fixed_dims, "fixed_grid_dims", int)
    mode = env.mode
    if mode is not None and type(mode) is not str:
        raise TypeError("checkpoint environment mode must be a string or None")
    scalar_ints = (
        "min_grid_size",
        "max_grid_size",
        "pad_to",
        "truncation",
        "min_generals_distance",
        "pool_size",
    )
    for field in scalar_ints:
        if type(getattr(env, field)) is not int:
            raise TypeError(f"checkpoint environment {field} must be an integer")
    for field in ("max_generals_distance", "deathtouch_turn"):
        value = getattr(env, field)
        if value is not None and type(value) is not int:
            raise TypeError(
                f"checkpoint environment {field} must be an integer or None"
            )
    for field in ("perfect_info", "build_castles"):
        if type(getattr(env, field)) is not bool:
            raise TypeError(f"checkpoint environment {field} must be boolean")
    return {
        "mode": mode,
        "fixed_grid_dims": fixed_dims,
        "min_grid_size": env.min_grid_size,
        "max_grid_size": env.max_grid_size,
        "pad_to": env.pad_to,
        "truncation": env.truncation,
        "mountain_density_range": pair(
            env.mountain_density_range, "mountain_density_range", float
        ),
        "num_castles_range": pair(
            env.num_castles_range, "num_castles_range", int
        ),
        "min_generals_distance": env.min_generals_distance,
        "max_generals_distance": env.max_generals_distance,
        "pool_size": env.pool_size,
        "castle_val_range": pair(
            env.castle_val_range, "castle_val_range", int
        ),
        "perfect_info": env.perfect_info,
        "build_castles": env.build_castles,
        "deathtouch_turn": env.deathtouch_turn,
    }


def _validate_pair(
    value: Any,
    context: str,
    element_type: type,
) -> tuple:
    if type(value) is not list or len(value) != 2 or any(
        type(item) is not element_type for item in value
    ):
        raise CheckpointFormatError(
            f"checkpoint environment {context} must be a two-element array"
        )
    return tuple(value)


def _reconstruct_environment(value: Any) -> GeneralsEnv:
    metadata = _require_exact_keys(
        value, _ENVIRONMENT_FIELDS, "environment"
    )
    mode = metadata["mode"]
    if mode is not None and type(mode) is not str:
        raise CheckpointFormatError(
            "checkpoint environment mode must be a string or null"
        )
    fixed_dims_value = metadata["fixed_grid_dims"]
    fixed_dims = None
    if fixed_dims_value is not None:
        fixed_dims = _validate_pair(fixed_dims_value, "fixed_grid_dims", int)
    int_fields = (
        "min_grid_size",
        "max_grid_size",
        "pad_to",
        "truncation",
        "min_generals_distance",
        "pool_size",
    )
    for field in int_fields:
        _require_int(metadata[field], f"environment {field}")
    for field in ("max_generals_distance", "deathtouch_turn"):
        _require_optional_int(metadata[field], f"environment {field}")
    for field in ("perfect_info", "build_castles"):
        if type(metadata[field]) is not bool:
            raise CheckpointFormatError(
                f"checkpoint environment {field} must be boolean"
            )
    mountain_density_range = _validate_pair(
        metadata["mountain_density_range"],
        "mountain_density_range",
        float,
    )
    num_castles_range = _validate_pair(
        metadata["num_castles_range"], "num_castles_range", int
    )
    castle_val_range = _validate_pair(
        metadata["castle_val_range"], "castle_val_range", int
    )
    kwargs = {
        "truncation": metadata["truncation"],
        "mountain_density_range": mountain_density_range,
        "num_castles_range": num_castles_range,
        "min_generals_distance": metadata["min_generals_distance"],
        "max_generals_distance": metadata["max_generals_distance"],
        "pool_size": metadata["pool_size"],
        "castle_val_range": castle_val_range,
        "pad_to": metadata["pad_to"],
        "perfect_info": metadata["perfect_info"],
        "build_castles": metadata["build_castles"],
        "deathtouch_turn": metadata["deathtouch_turn"],
        "mode": mode,
    }
    if fixed_dims is None:
        kwargs["min_grid_size"] = metadata["min_grid_size"]
        kwargs["max_grid_size"] = metadata["max_grid_size"]
    else:
        kwargs["grid_dims"] = fixed_dims
    try:
        env = GeneralsEnv(**kwargs)
    except (AssertionError, TypeError, ValueError) as error:
        raise CheckpointFormatError(
            f"checkpoint environment cannot be reconstructed: {error}"
        ) from error
    try:
        reconstructed = _environment_metadata(env)
    except TypeError as error:
        raise CheckpointFormatError(str(error)) from error
    if reconstructed != metadata:
        raise CheckpointFormatError(
            "checkpoint environment constructor metadata is incompatible "
            "with this runtime"
        )
    return env


def _fsync(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _validate_learner_state(learner_state: L.LearnerState) -> None:
    if not isinstance(learner_state, L.LearnerState):
        raise TypeError("save_checkpoint requires a LearnerState")
    if not isinstance(learner_state.optimizer_state, L.AdamState):
        raise TypeError("learner optimizer_state must be an AdamState")


def _encode_learner_and_pool(
    learner_state: L.LearnerState,
    pool: GameState,
) -> tuple[list[dict], list[tuple[str, bytes]]]:
    _validate_learner_state(learner_state)
    actor_template = _actor_template()
    critic_template = _critic_template()
    optimizer = learner_state.optimizer_state
    entries: list[dict] = []
    payloads: list[tuple[str, bytes]] = []
    for prefix, value, template in (
        ("learner.actor_params", learner_state.actor_params, actor_template),
        ("learner.critic_params", learner_state.critic_params, critic_template),
        ("optimizer.actor_m", optimizer.actor_m, actor_template),
        ("optimizer.actor_v", optimizer.actor_v, actor_template),
        ("optimizer.critic_m", optimizer.critic_m, critic_template),
        ("optimizer.critic_v", optimizer.critic_v, critic_template),
    ):
        _append_tree(entries, payloads, prefix, value, template)

    for name, value in (
        ("optimizer.step", optimizer.step),
        ("learner.update_step", learner_state.update_step),
    ):
        member = f"leaves/{len(entries):04d}.bin"
        entry, payload = _counter_entry(name, value, member)
        entries.append(entry)
        payloads.append((member, payload))

    environment_member = f"leaves/{len(entries):04d}.bin"
    environment_entry, environment_payload = _raw_entry(
        "learner.environment_steps",
        learner_state.environment_steps,
        environment_member,
        expected_shape=(2,),
        expected_dtype=np.dtype(np.uint32),
    )
    entries.append(environment_entry)
    payloads.append((environment_member, environment_payload))

    rng_member = f"leaves/{len(entries):04d}.bin"
    rng_entry, rng_payload = _prng_entry(
        "learner.rng_key", learner_state.rng_key, rng_member
    )
    entries.append(rng_entry)
    payloads.append((rng_member, rng_payload))
    _append_pool(entries, payloads, pool)
    return entries, payloads


def _collector_descriptor(payload: bytes) -> dict[str, Any]:
    return {
        "member": _COLLECTOR_MEMBER,
        "nbytes": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }


def _file_nbytes_and_sha256(path: Path) -> tuple[int, str]:
    """Hash a sidecar incrementally without retaining another full copy."""
    digest = hashlib.sha256()
    nbytes = 0
    with path.open("rb") as handle:
        while payload := handle.read(1024 * 1024):
            digest.update(payload)
            nbytes += len(payload)
    return nbytes, digest.hexdigest()


def _build_reservoir_descriptor(
    reservoir: BR.BuildReservoir,
    *,
    nbytes: int = 0,
    sha256: str | None = None,
) -> dict[str, Any]:
    has_snapshot = reservoir.snapshot is not None
    return {
        "version": BR.BUILD_RESERVOIR_VERSION,
        "eligible_seen": reservoir.eligible_seen,
        "injected_lanes": reservoir.injected_lanes,
        "discarded_attributions": reservoir.discarded_attributions,
        "member": _BUILD_RESERVOIR_MEMBER if has_snapshot else None,
        "nbytes": nbytes,
        "sha256": sha256,
    }


def _deathtouch_reservoir_descriptor(
    reservoir: DR.DeathtouchReservoir,
    *,
    nbytes: int = 0,
    sha256: str | None = None,
) -> dict[str, Any]:
    has_snapshot = reservoir.snapshot is not None
    return {
        "version": DR.DEATHTOUCH_RESERVOIR_VERSION,
        "eligible_seen": reservoir.eligible_seen,
        "bootstrap_lanes": reservoir.bootstrap_lanes,
        "injected_lanes": reservoir.injected_lanes,
        "discarded_attributions": reservoir.discarded_attributions,
        "member": _DEATHTOUCH_RESERVOIR_MEMBER if has_snapshot else None,
        "nbytes": nbytes,
        "sha256": sha256,
    }


def save_checkpoint(
    path: str | os.PathLike,
    learner_state: L.LearnerState,
    collector_state: R.CollectorState,
    pool: GameState,
    env: GeneralsEnv,
    config: L.PPOConfig,
    run_provenance: RunProvenance,
    curriculum_state: Any,
    opponent_archive_metadata: Any,
    *,
    build_reservoir: BR.BuildReservoir | None = None,
    deathtouch_reservoir: DR.DeathtouchReservoir | None = None,
    replacement_guard: Callable[[Path], ContextManager[Any]] | None = None,
) -> None:
    """Atomically save a complete update-boundary continuation."""
    if not isinstance(config, L.PPOConfig):
        raise TypeError("save_checkpoint requires a PPOConfig")
    if type(run_provenance) is not RunProvenance:
        raise TypeError(
            "save_checkpoint requires an immutable RunProvenance"
        )
    config_metadata = _validate_json_metadata(
        config.to_dict(), "PPOConfig.to_dict()"
    )
    curriculum_metadata = _validate_json_metadata(
        curriculum_state, "curriculum_state"
    )
    CU.config_from_curriculum_state(curriculum_metadata)
    build_config = BR.config_from_curriculum_state(curriculum_metadata)
    deathtouch_config = DR.config_from_curriculum_state(curriculum_metadata)
    archive_metadata = _validate_json_metadata(
        opponent_archive_metadata, "opponent_archive_metadata"
    )
    environment_metadata = _environment_metadata(env)
    entries, payloads = _encode_learner_and_pool(learner_state, pool)

    # Constructing the snapshot here guarantees current collector versions and
    # binds this exact pool and environment before any checkpoint is committed.
    saved_collector = R.snapshot(collector_state, pool, env)
    if build_config is None:
        if build_reservoir is not None:
            raise ValueError(
                "a build reservoir requires Stage 8 or Stage 9 "
                "curriculum metadata"
            )
    else:
        if type(build_reservoir) is not BR.BuildReservoir:
            raise TypeError(
                f"Stage {curriculum_metadata['stage']} checkpoints require "
                "a BuildReservoir"
            )
        BR.validate_reservoir(build_reservoir, build_config, pool, env)
    if deathtouch_config is None:
        if deathtouch_reservoir is not None:
            raise ValueError(
                "a deathtouch reservoir requires Stage 9 curriculum metadata"
            )
    else:
        if type(deathtouch_reservoir) is not DR.DeathtouchReservoir:
            raise TypeError(
                "Stage 9 checkpoints require a DeathtouchReservoir"
            )
        DR.validate_reservoir(
            deathtouch_reservoir, deathtouch_config, pool, env
        )

    destination = Path(path)
    if destination.name in ("", ".", ".."):
        raise ValueError("checkpoint path must name a file")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    sidecar: Path | None = None
    reservoir_sidecar: Path | None = None
    deathtouch_reservoir_sidecar: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix=f".{destination.name}.collector.",
            suffix=".snapshot",
            dir=destination.parent,
            delete=False,
        ) as handle:
            sidecar = Path(handle.name)
        CP.save_snapshot(sidecar, saved_collector)
        collector_payload = sidecar.read_bytes()

        reservoir_nbytes = 0
        reservoir_sha256: str | None = None
        if build_reservoir is not None and build_reservoir.snapshot is not None:
            with tempfile.NamedTemporaryFile(
                prefix=f".{destination.name}.build-reservoir.",
                suffix=".snapshot",
                dir=destination.parent,
                delete=False,
            ) as handle:
                reservoir_sidecar = Path(handle.name)
            CP.save_snapshot(reservoir_sidecar, build_reservoir.snapshot)
            reservoir_nbytes, reservoir_sha256 = _file_nbytes_and_sha256(
                reservoir_sidecar
            )

        deathtouch_reservoir_nbytes = 0
        deathtouch_reservoir_sha256: str | None = None
        if (
            deathtouch_reservoir is not None
            and deathtouch_reservoir.snapshot is not None
        ):
            with tempfile.NamedTemporaryFile(
                prefix=f".{destination.name}.deathtouch-reservoir.",
                suffix=".snapshot",
                dir=destination.parent,
                delete=False,
            ) as handle:
                deathtouch_reservoir_sidecar = Path(handle.name)
            CP.save_snapshot(
                deathtouch_reservoir_sidecar,
                deathtouch_reservoir.snapshot,
            )
            (
                deathtouch_reservoir_nbytes,
                deathtouch_reservoir_sha256,
            ) = _file_nbytes_and_sha256(deathtouch_reservoir_sidecar)

        manifest = {
            "format": FORMAT_NAME,
            "format_version": FORMAT_VERSION,
            "versions": _versions(),
            "config": config_metadata,
            "run_provenance": run_provenance.to_dict(),
            "curriculum_state": curriculum_metadata,
            "opponent_archive_metadata": archive_metadata,
            "environment": environment_metadata,
            "collector": _collector_descriptor(collector_payload),
            "build_reservoir": (
                None
                if build_reservoir is None
                else _build_reservoir_descriptor(
                    build_reservoir,
                    nbytes=reservoir_nbytes,
                    sha256=reservoir_sha256,
                )
            ),
            "deathtouch_reservoir": (
                None
                if deathtouch_reservoir is None
                else _deathtouch_reservoir_descriptor(
                    deathtouch_reservoir,
                    nbytes=deathtouch_reservoir_nbytes,
                    sha256=deathtouch_reservoir_sha256,
                )
            ),
            "leaves": entries,
        }
        manifest_payload = _json_bytes(manifest)
        manifest_digest = hashlib.sha256(manifest_payload).hexdigest().encode(
            "ascii"
        )

        with tempfile.NamedTemporaryFile(
            prefix=f".{destination.name}.",
            suffix=".tmp",
            dir=destination.parent,
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
        with zipfile.ZipFile(
            temporary, mode="w", compression=zipfile.ZIP_STORED
        ) as archive:
            archive.writestr(_MANIFEST_MEMBER, manifest_payload)
            archive.writestr(_MANIFEST_DIGEST_MEMBER, manifest_digest)
            archive.writestr(_COLLECTOR_MEMBER, collector_payload)
            if reservoir_sidecar is not None:
                archive.write(
                    reservoir_sidecar,
                    arcname=_BUILD_RESERVOIR_MEMBER,
                    compress_type=zipfile.ZIP_STORED,
                )
            if deathtouch_reservoir_sidecar is not None:
                archive.write(
                    deathtouch_reservoir_sidecar,
                    arcname=_DEATHTOUCH_RESERVOIR_MEMBER,
                    compress_type=zipfile.ZIP_STORED,
                )
            for member, payload in payloads:
                archive.writestr(member, payload)
        _fsync(temporary)
        guard = (
            nullcontext()
            if replacement_guard is None
            else replacement_guard(temporary)
        )
        with guard:
            os.replace(temporary, destination)
            temporary = None
        _fsync(destination.parent)
    finally:
        for artifact in (
            temporary,
            sidecar,
            reservoir_sidecar,
            deathtouch_reservoir_sidecar,
        ):
            if artifact is not None:
                try:
                    artifact.unlink()
                except FileNotFoundError:
                    pass


def _read_manifest(archive: zipfile.ZipFile) -> tuple[dict, list[str]]:
    names = archive.namelist()
    if len(names) != len(set(names)):
        raise CheckpointFormatError("checkpoint contains duplicate members")
    try:
        manifest_info = archive.getinfo(_MANIFEST_MEMBER)
        digest_info = archive.getinfo(_MANIFEST_DIGEST_MEMBER)
    except KeyError as error:
        raise CheckpointFormatError(
            f"checkpoint is missing {error.args[0]}"
        ) from error
    if (
        manifest_info.compress_type != zipfile.ZIP_STORED
        or digest_info.compress_type != zipfile.ZIP_STORED
    ):
        raise CheckpointFormatError("checkpoint metadata members must be stored")
    manifest_payload = archive.read(_MANIFEST_MEMBER)
    expected_digest = archive.read(_MANIFEST_DIGEST_MEMBER)
    actual_digest = hashlib.sha256(manifest_payload).hexdigest().encode("ascii")
    if expected_digest != actual_digest:
        raise CheckpointFormatError("checkpoint manifest checksum mismatch")
    try:
        manifest = json.loads(
            manifest_payload,
            parse_constant=_reject_nonfinite_json,
            object_pairs_hook=_reject_duplicate_json_keys,
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise CheckpointFormatError(
            "checkpoint manifest is not valid JSON"
        ) from error
    return manifest, names


def _validate_manifest(manifest: Any) -> int:
    if type(manifest) is not dict:
        raise CheckpointFormatError("checkpoint manifest must be an object")
    format_version = _require_int(
        manifest.get("format_version"), "format version"
    )
    if format_version not in (LEGACY_FORMAT_VERSION, FORMAT_VERSION):
        raise CheckpointFormatError(
            f"unsupported checkpoint format version {format_version}"
        )
    root_fields = (
        "format",
        "format_version",
        "versions",
        "config",
        "run_provenance",
        "curriculum_state",
        "opponent_archive_metadata",
        "environment",
        "collector",
        "build_reservoir",
        "leaves",
    )
    if format_version == FORMAT_VERSION:
        root_fields += ("deathtouch_reservoir",)
    _require_exact_keys(manifest, root_fields, "manifest")
    if manifest["format"] != FORMAT_NAME:
        raise CheckpointFormatError(
            f"unknown checkpoint format {manifest['format']!r}"
        )
    expected_versions = (
        _versions()
        if format_version == FORMAT_VERSION
        else _legacy_v2_versions()
    )
    _validate_versions(manifest["versions"], expected_versions)
    _load_run_provenance(manifest["run_provenance"])
    try:
        _validate_json_metadata(manifest["config"], "checkpoint config")
        _validate_json_metadata(
            manifest["curriculum_state"], "checkpoint curriculum_state"
        )
        CU.config_from_curriculum_state(manifest["curriculum_state"])
        build_config = BR.config_from_curriculum_state(
            manifest["curriculum_state"]
        )
        if (
            format_version == LEGACY_FORMAT_VERSION
            and manifest["curriculum_state"].get("stage") == 9
        ):
            raise ValueError(
                "checkpoint format 2 cannot contain Stage 9 curriculum metadata"
            )
        deathtouch_config = (
            DR.config_from_curriculum_state(manifest["curriculum_state"])
            if format_version == FORMAT_VERSION
            else None
        )
        deathtouch_descriptor = (
            manifest["deathtouch_reservoir"]
            if format_version == FORMAT_VERSION
            else None
        )
        if build_config is None and manifest["build_reservoir"] is not None:
            raise ValueError(
                "checkpoint build reservoir requires Stage 8 or Stage 9 "
                "curriculum metadata"
            )
        if build_config is not None and manifest["build_reservoir"] is None:
            raise ValueError(
                "Stage 8 or Stage 9 checkpoint is missing its build reservoir"
            )
        if (
            deathtouch_config is None
            and deathtouch_descriptor is not None
        ):
            raise ValueError(
                "checkpoint deathtouch reservoir requires Stage 9 "
                "curriculum metadata"
            )
        if (
            deathtouch_config is not None
            and deathtouch_descriptor is None
        ):
            raise ValueError(
                "Stage 9 checkpoint is missing its deathtouch reservoir"
            )
        _validate_json_metadata(
            manifest["opponent_archive_metadata"],
            "checkpoint opponent_archive_metadata",
        )
    except (TypeError, ValueError) as error:
        raise CheckpointFormatError(str(error)) from error
    return format_version


def _validate_collector_member(
    archive: zipfile.ZipFile,
    value: Any,
) -> bytes:
    descriptor = _require_exact_keys(
        value, ("member", "nbytes", "sha256"), "collector descriptor"
    )
    if descriptor["member"] != _COLLECTOR_MEMBER:
        raise CheckpointFormatError("checkpoint collector member name is invalid")
    nbytes = _require_int(descriptor["nbytes"], "collector byte count")
    if nbytes < 0:
        raise CheckpointFormatError("checkpoint collector byte count is negative")
    digest = descriptor["sha256"]
    if type(digest) is not str or len(digest) != 64:
        raise CheckpointFormatError("checkpoint collector checksum is invalid")
    try:
        int(digest, 16)
        info = archive.getinfo(_COLLECTOR_MEMBER)
    except ValueError as error:
        raise CheckpointFormatError(
            "checkpoint collector checksum is invalid"
        ) from error
    except KeyError as error:
        raise CheckpointFormatError("checkpoint collector member is missing") from error
    if info.compress_type != zipfile.ZIP_STORED:
        raise CheckpointFormatError("checkpoint collector member must be stored")
    if info.file_size != nbytes:
        raise CheckpointFormatError("checkpoint collector byte count mismatch")
    payload = archive.read(_COLLECTOR_MEMBER)
    if hashlib.sha256(payload).hexdigest() != digest:
        raise CheckpointFormatError("checkpoint collector checksum mismatch")
    return payload


def _validate_build_reservoir_member(
    archive: zipfile.ZipFile,
    value: Any,
) -> tuple[bytes | None, int, int, int]:
    descriptor = _require_exact_keys(
        value,
        (
            "version",
            "eligible_seen",
            "injected_lanes",
            "discarded_attributions",
            "member",
            "nbytes",
            "sha256",
        ),
        "build reservoir descriptor",
    )
    version = _require_int(
        descriptor["version"], "build reservoir version"
    )
    if version != BR.BUILD_RESERVOIR_VERSION:
        raise CheckpointFormatError(
            "checkpoint build reservoir version mismatch: "
            f"got {version}, expected {BR.BUILD_RESERVOIR_VERSION}"
        )
    eligible_seen = _require_int(
        descriptor["eligible_seen"], "build reservoir eligible_seen"
    )
    injected_lanes = _require_int(
        descriptor["injected_lanes"], "build reservoir injected_lanes"
    )
    discarded_attributions = _require_int(
        descriptor["discarded_attributions"],
        "build reservoir discarded_attributions",
    )
    for name, counter in (
        ("eligible_seen", eligible_seen),
        ("injected_lanes", injected_lanes),
        ("discarded_attributions", discarded_attributions),
    ):
        if not 0 <= counter < (1 << 64):
            raise CheckpointFormatError(
                f"checkpoint build reservoir {name} must be a uint64"
            )

    member = descriptor["member"]
    nbytes = _require_int(
        descriptor["nbytes"], "build reservoir byte count"
    )
    digest = descriptor["sha256"]
    if member is None:
        if (
            nbytes != 0
            or digest is not None
            or eligible_seen != 0
            or injected_lanes != 0
            or discarded_attributions != 0
        ):
            raise CheckpointFormatError(
                "checkpoint empty build reservoir descriptor is invalid"
            )
        return None, eligible_seen, injected_lanes, discarded_attributions
    if member != _BUILD_RESERVOIR_MEMBER:
        raise CheckpointFormatError(
            "checkpoint build reservoir member name is invalid"
        )
    if nbytes < 0:
        raise CheckpointFormatError(
            "checkpoint build reservoir byte count is negative"
        )
    if type(digest) is not str or len(digest) != 64:
        raise CheckpointFormatError(
            "checkpoint build reservoir checksum is invalid"
        )
    try:
        int(digest, 16)
        info = archive.getinfo(_BUILD_RESERVOIR_MEMBER)
    except ValueError as error:
        raise CheckpointFormatError(
            "checkpoint build reservoir checksum is invalid"
        ) from error
    except KeyError as error:
        raise CheckpointFormatError(
            "checkpoint build reservoir member is missing"
        ) from error
    if info.compress_type != zipfile.ZIP_STORED:
        raise CheckpointFormatError(
            "checkpoint build reservoir member must be stored"
        )
    if info.file_size != nbytes:
        raise CheckpointFormatError(
            "checkpoint build reservoir byte count mismatch"
        )
    payload = archive.read(_BUILD_RESERVOIR_MEMBER)
    if hashlib.sha256(payload).hexdigest() != digest:
        raise CheckpointFormatError(
            "checkpoint build reservoir checksum mismatch"
        )
    return (
        payload,
        eligible_seen,
        injected_lanes,
        discarded_attributions,
    )


def _validate_deathtouch_reservoir_member(
    archive: zipfile.ZipFile,
    value: Any,
) -> tuple[bytes | None, int, int, int, int]:
    descriptor = _require_exact_keys(
        value,
        (
            "version",
            "eligible_seen",
            "bootstrap_lanes",
            "injected_lanes",
            "discarded_attributions",
            "member",
            "nbytes",
            "sha256",
        ),
        "deathtouch reservoir descriptor",
    )
    version = _require_int(
        descriptor["version"], "deathtouch reservoir version"
    )
    if version != DR.DEATHTOUCH_RESERVOIR_VERSION:
        raise CheckpointFormatError(
            "checkpoint deathtouch reservoir version mismatch: "
            f"got {version}, expected {DR.DEATHTOUCH_RESERVOIR_VERSION}"
        )
    eligible_seen = _require_int(
        descriptor["eligible_seen"],
        "deathtouch reservoir eligible_seen",
    )
    bootstrap_lanes = _require_int(
        descriptor["bootstrap_lanes"],
        "deathtouch reservoir bootstrap_lanes",
    )
    injected_lanes = _require_int(
        descriptor["injected_lanes"],
        "deathtouch reservoir injected_lanes",
    )
    discarded_attributions = _require_int(
        descriptor["discarded_attributions"],
        "deathtouch reservoir discarded_attributions",
    )
    for name, counter in (
        ("eligible_seen", eligible_seen),
        ("bootstrap_lanes", bootstrap_lanes),
        ("injected_lanes", injected_lanes),
        ("discarded_attributions", discarded_attributions),
    ):
        if not 0 <= counter < (1 << 64):
            raise CheckpointFormatError(
                f"checkpoint deathtouch reservoir {name} must be a uint64"
            )

    member = descriptor["member"]
    nbytes = _require_int(
        descriptor["nbytes"], "deathtouch reservoir byte count"
    )
    digest = descriptor["sha256"]
    if member is None:
        if (
            nbytes != 0
            or digest is not None
            or eligible_seen != 0
            or bootstrap_lanes != 0
            or injected_lanes != 0
            or discarded_attributions != 0
        ):
            raise CheckpointFormatError(
                "checkpoint empty deathtouch reservoir descriptor is invalid"
            )
        return (
            None,
            eligible_seen,
            bootstrap_lanes,
            injected_lanes,
            discarded_attributions,
        )
    if member != _DEATHTOUCH_RESERVOIR_MEMBER:
        raise CheckpointFormatError(
            "checkpoint deathtouch reservoir member name is invalid"
        )
    if nbytes < 0:
        raise CheckpointFormatError(
            "checkpoint deathtouch reservoir byte count is negative"
        )
    if type(digest) is not str or len(digest) != 64:
        raise CheckpointFormatError(
            "checkpoint deathtouch reservoir checksum is invalid"
        )
    try:
        int(digest, 16)
        info = archive.getinfo(_DEATHTOUCH_RESERVOIR_MEMBER)
    except ValueError as error:
        raise CheckpointFormatError(
            "checkpoint deathtouch reservoir checksum is invalid"
        ) from error
    except KeyError as error:
        raise CheckpointFormatError(
            "checkpoint deathtouch reservoir member is missing"
        ) from error
    if info.compress_type != zipfile.ZIP_STORED:
        raise CheckpointFormatError(
            "checkpoint deathtouch reservoir member must be stored"
        )
    if info.file_size != nbytes:
        raise CheckpointFormatError(
            "checkpoint deathtouch reservoir byte count mismatch"
        )
    payload = archive.read(_DEATHTOUCH_RESERVOIR_MEMBER)
    if hashlib.sha256(payload).hexdigest() != digest:
        raise CheckpointFormatError(
            "checkpoint deathtouch reservoir checksum mismatch"
        )
    return (
        payload,
        eligible_seen,
        bootstrap_lanes,
        injected_lanes,
        discarded_attributions,
    )


def _validate_dimensions(value: Any, context: str) -> tuple[int, ...]:
    if type(value) is not list or any(
        type(dimension) is not int
        or dimension < 0
        or dimension > _MAX_ARRAY_DIMENSION
        for dimension in value
    ):
        raise CheckpointFormatError(f"checkpoint {context} is invalid")
    return tuple(value)


def _checked_leaf_nbytes(
    shape: tuple[int, ...],
    itemsize: int,
    context: str,
) -> int:
    """Compute a bounded byte count using only Python integer arithmetic."""
    elements = 1
    for dimension in shape:
        if dimension and elements > _MAX_LEAF_NBYTES // dimension:
            raise CheckpointFormatError(f"checkpoint {context} is too large")
        elements *= dimension
    if itemsize and elements > _MAX_LEAF_NBYTES // itemsize:
        raise CheckpointFormatError(f"checkpoint {context} is too large")
    return elements * itemsize


def _decode_leaf(
    archive: zipfile.ZipFile,
    entry: Any,
    index: int,
    expected_name: str,
    *,
    expected_shape: tuple[int, ...] | None,
    expected_dtype: np.dtype | None,
    allow_prng: bool = False,
    require_finite: bool = False,
    require_nonnegative: bool = False,
):
    common_fields = (
        "name",
        "member",
        "encoding",
        "dtype",
        "shape",
        "storage_dtype",
        "storage_shape",
        "nbytes",
        "sha256",
    )
    if type(entry) is not dict:
        raise CheckpointFormatError(
            f"checkpoint leaf {index} must be an object"
        )
    encoding = entry.get("encoding")
    expected_fields = common_fields + (
        ("prng_impl",) if encoding == "jax_prng_key" else ()
    )
    _require_exact_keys(entry, expected_fields, f"leaf {index}")
    if entry["name"] != expected_name:
        raise CheckpointFormatError(
            f"checkpoint leaf {index} must be named {expected_name!r}, "
            f"got {entry['name']!r}"
        )
    member = f"leaves/{index:04d}.bin"
    if entry["member"] != member:
        raise CheckpointFormatError(
            f"checkpoint leaf {expected_name} has invalid member name"
        )
    if encoding not in ("raw", "jax_prng_key"):
        raise CheckpointFormatError(
            f"checkpoint leaf {expected_name} has unknown encoding {encoding!r}"
        )
    if encoding == "jax_prng_key" and not allow_prng:
        raise CheckpointFormatError(
            f"checkpoint leaf {expected_name} cannot be a PRNG key"
        )
    shape = _validate_dimensions(
        entry["shape"], f"leaf {expected_name} shape"
    )
    storage_shape = _validate_dimensions(
        entry["storage_shape"],
        f"leaf {expected_name} storage_shape",
    )
    nbytes = _require_int(entry["nbytes"], f"leaf {expected_name} nbytes")
    if nbytes < 0:
        raise CheckpointFormatError(
            f"checkpoint leaf {expected_name} has negative nbytes"
        )
    digest = entry["sha256"]
    if type(digest) is not str or len(digest) != 64:
        raise CheckpointFormatError(
            f"checkpoint leaf {expected_name} has invalid checksum"
        )
    try:
        int(digest, 16)
        storage_dtype = np.dtype(entry["storage_dtype"])
    except (TypeError, ValueError) as error:
        raise CheckpointFormatError(
            f"checkpoint leaf {expected_name} has invalid dtype/checksum"
        ) from error
    if storage_dtype.hasobject:
        raise CheckpointFormatError(
            f"checkpoint leaf {expected_name} cannot use object dtype"
        )
    expected_nbytes = _checked_leaf_nbytes(
        storage_shape,
        int(storage_dtype.itemsize),
        f"leaf {expected_name}",
    )
    if nbytes != expected_nbytes:
        raise CheckpointFormatError(
            f"checkpoint leaf {expected_name} byte count is inconsistent"
        )
    try:
        info = archive.getinfo(member)
    except KeyError as error:
        raise CheckpointFormatError(
            f"checkpoint leaf {expected_name} member is missing"
        ) from error
    if info.compress_type != zipfile.ZIP_STORED:
        raise CheckpointFormatError(
            f"checkpoint leaf {expected_name} member must be stored"
        )
    if info.file_size != nbytes:
        raise CheckpointFormatError(
            f"checkpoint leaf {expected_name} archive size mismatch"
        )
    payload = archive.read(member)
    if hashlib.sha256(payload).hexdigest() != digest:
        raise CheckpointFormatError(
            f"checkpoint leaf {expected_name} checksum mismatch"
        )
    try:
        storage = np.frombuffer(payload, dtype=storage_dtype).reshape(
            storage_shape
        ).copy()
    except ValueError as error:
        raise CheckpointFormatError(
            f"checkpoint leaf {expected_name} payload shape is invalid"
        ) from error

    if encoding == "jax_prng_key":
        if shape != ():
            raise CheckpointFormatError(
                "checkpoint learner RNG key must be scalar"
            )
        try:
            value = jax.random.wrap_key_data(
                storage, impl=entry["prng_impl"]
            )
        except (TypeError, ValueError) as error:
            raise CheckpointFormatError(
                "checkpoint learner RNG key metadata is invalid"
            ) from error
        if str(value.dtype) != entry["dtype"] or tuple(value.shape) != shape:
            raise CheckpointFormatError(
                "checkpoint learner RNG key dtype/shape mismatch"
            )
        return value

    try:
        logical_dtype = np.dtype(entry["dtype"])
    except (TypeError, ValueError) as error:
        raise CheckpointFormatError(
            f"checkpoint leaf {expected_name} has invalid logical dtype"
        ) from error
    if logical_dtype != storage_dtype or shape != storage_shape:
        raise CheckpointFormatError(
            f"checkpoint leaf {expected_name} logical/storage schema mismatch"
        )
    if expected_shape is not None and shape != tuple(expected_shape):
        raise CheckpointFormatError(
            f"checkpoint leaf {expected_name} shape mismatch: "
            f"got {shape}, expected {expected_shape}"
        )
    if expected_dtype is not None:
        canonical_expected = np.dtype(expected_dtype)
        if canonical_expected.byteorder != "|":
            canonical_expected = canonical_expected.newbyteorder("<")
        if logical_dtype != canonical_expected:
            raise CheckpointFormatError(
                f"checkpoint leaf {expected_name} dtype mismatch: "
                f"got {logical_dtype}, expected {canonical_expected}"
            )
    if require_finite and not bool(np.all(np.isfinite(storage))):
        raise CheckpointFormatError(
            f"checkpoint leaf {expected_name} must contain only finite values"
        )
    if require_nonnegative and bool(np.any(storage < 0)):
        raise CheckpointFormatError(
            f"checkpoint leaf {expected_name} must be non-negative"
        )
    value = jnp.asarray(storage)
    if tuple(value.shape) != shape or np.dtype(value.dtype) != np.dtype(
        logical_dtype
    ):
        raise CheckpointFormatError(
            f"checkpoint leaf {expected_name} dtype is unsupported by this JAX runtime"
        )
    return value


def _tree_leaf_specs(prefix: str, template: Any):
    for path, value in _named_tree_leaves(template):
        yield (
            f"{prefix}.{path}",
            tuple(value.shape),
            np.dtype(value.dtype),
        )


def _rebuild_tree(template: Any, prefix: str, values: dict[str, Any]):
    def rebuild(node: Any, path: tuple[str, ...]):
        if type(node) is dict:
            return {
                key: rebuild(node[key], (*path, key))
                for key in node
            }
        if type(node) is list:
            return [
                rebuild(child, (*path, str(index)))
                for index, child in enumerate(node)
            ]
        return values[f"{prefix}.{'.'.join(path)}"]

    return rebuild(template, ())


def _decode_leaves(
    archive: zipfile.ZipFile,
    leaves: Any,
) -> tuple[L.LearnerState, GameState, set[str]]:
    if type(leaves) is not list:
        raise CheckpointFormatError("checkpoint leaves must be an array")
    actor_template = _actor_template()
    critic_template = _critic_template()
    fixed_specs = []
    for prefix, template in (
        ("learner.actor_params", actor_template),
        ("learner.critic_params", critic_template),
        ("optimizer.actor_m", actor_template),
        ("optimizer.actor_v", actor_template),
        ("optimizer.critic_m", critic_template),
        ("optimizer.critic_v", critic_template),
    ):
        fixed_specs.extend(_tree_leaf_specs(prefix, template))
    fixed_specs.extend(
        (
            ("optimizer.step", (), np.dtype(np.int32)),
            ("learner.update_step", (), np.dtype(np.int32)),
            ("learner.environment_steps", (2,), np.dtype(np.uint32)),
        )
    )
    expected_count = len(fixed_specs) + 1 + len(GameState._fields)
    if len(leaves) != expected_count:
        raise CheckpointFormatError(
            f"checkpoint must contain {expected_count} leaves, got {len(leaves)}"
        )

    values: dict[str, Any] = {}
    expected_members = {
        _MANIFEST_MEMBER,
        _MANIFEST_DIGEST_MEMBER,
        _COLLECTOR_MEMBER,
    }
    index = 0
    for name, shape, dtype in fixed_specs:
        values[name] = _decode_leaf(
            archive,
            leaves[index],
            index,
            name,
            expected_shape=shape,
            expected_dtype=dtype,
            require_finite=name.startswith(_FINITE_LEARNER_LEAF_PREFIXES),
            require_nonnegative=(
                name in _NONNEGATIVE_COUNTERS
                or name.startswith(_NONNEGATIVE_LEARNER_LEAF_PREFIXES)
            ),
        )
        expected_members.add(f"leaves/{index:04d}.bin")
        index += 1
    rng_name = "learner.rng_key"
    rng_entry = leaves[index]
    values[rng_name] = _decode_leaf(
        archive,
        rng_entry,
        index,
        rng_name,
        expected_shape=None,
        expected_dtype=None,
        allow_prng=True,
    )
    if rng_entry["encoding"] == "raw":
        rng_value = values[rng_name]
        if tuple(rng_value.shape) != (2,) or rng_value.dtype != jnp.uint32:
            raise CheckpointFormatError(
                "checkpoint legacy learner RNG key must be uint32[2]"
            )
    expected_members.add(f"leaves/{index:04d}.bin")
    index += 1

    pool_values = {}
    for field in GameState._fields:
        name = f"pool.{field}"
        pool_values[field] = _decode_leaf(
            archive,
            leaves[index],
            index,
            name,
            expected_shape=None,
            expected_dtype=_POOL_DTYPES[field],
        )
        expected_members.add(f"leaves/{index:04d}.bin")
        index += 1
    pool = GameState(**pool_values)
    try:
        expected_pool_shapes = _pool_expected_shapes(pool)
    except TypeError as error:
        raise CheckpointFormatError(str(error)) from error
    for field, expected_shape in expected_pool_shapes.items():
        if tuple(getattr(pool, field).shape) != expected_shape:
            raise CheckpointFormatError(
                f"checkpoint reset pool {field} shape mismatch: "
                f"got {getattr(pool, field).shape}, expected {expected_shape}"
            )

    actor_params = _rebuild_tree(
        actor_template, "learner.actor_params", values
    )
    critic_params = _rebuild_tree(
        critic_template, "learner.critic_params", values
    )
    optimizer = L.AdamState(
        actor_m=_rebuild_tree(actor_template, "optimizer.actor_m", values),
        actor_v=_rebuild_tree(actor_template, "optimizer.actor_v", values),
        critic_m=_rebuild_tree(critic_template, "optimizer.critic_m", values),
        critic_v=_rebuild_tree(critic_template, "optimizer.critic_v", values),
        step=values["optimizer.step"],
    )
    learner_state = L.LearnerState(
        actor_params=actor_params,
        critic_params=critic_params,
        optimizer_state=optimizer,
        rng_key=values["learner.rng_key"],
        update_step=values["learner.update_step"],
        environment_steps=values["learner.environment_steps"],
    )
    return learner_state, pool, expected_members


def _load_config(value: Any) -> L.PPOConfig:
    try:
        config = L.PPOConfig.from_dict(value)
        round_trip = _validate_json_metadata(
            config.to_dict(), "PPOConfig.to_dict()"
        )
    except (KeyError, TypeError, ValueError) as error:
        raise CheckpointFormatError(
            f"checkpoint PPO config is invalid: {error}"
        ) from error
    if round_trip != value:
        raise CheckpointFormatError(
            "checkpoint PPO config is not canonical or has unknown fields"
        )
    return config


def _load_collector_snapshot(
    payload: bytes, *, context: str = "collector"
) -> R.CollectorSnapshot:
    sidecar: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix=f"generals-bots-checkpoint-{context.replace(' ', '-')}.",
            suffix=".snapshot",
            delete=False,
        ) as handle:
            sidecar = Path(handle.name)
            handle.write(payload)
        try:
            return CP.load_snapshot(sidecar)
        except (CP.SnapshotFormatError, TypeError, ValueError) as error:
            raise CheckpointFormatError(
                f"checkpoint {context} snapshot is invalid: {error}"
            ) from error
    finally:
        if sidecar is not None:
            try:
                sidecar.unlink()
            except FileNotFoundError:
                pass


def load_checkpoint(path: str | os.PathLike) -> CheckpointBundle:
    """Load, fully validate, and resume a complete learner checkpoint."""
    try:
        with zipfile.ZipFile(Path(path), mode="r") as archive:
            manifest, archive_names = _read_manifest(archive)
            format_version = _validate_manifest(manifest)
            collector_payload = _validate_collector_member(
                archive, manifest["collector"]
            )
            build_payload: bytes | None = None
            build_counters: tuple[int, int, int] | None = None
            if manifest["build_reservoir"] is not None:
                (
                    build_payload,
                    eligible_seen,
                    injected_lanes,
                    discarded_attributions,
                ) = _validate_build_reservoir_member(
                    archive, manifest["build_reservoir"]
                )
                build_counters = (
                    eligible_seen,
                    injected_lanes,
                    discarded_attributions,
                )
            deathtouch_payload: bytes | None = None
            deathtouch_counters: tuple[int, int, int, int] | None = None
            deathtouch_descriptor = (
                manifest["deathtouch_reservoir"]
                if format_version == FORMAT_VERSION
                else None
            )
            if deathtouch_descriptor is not None:
                (
                    deathtouch_payload,
                    eligible_seen,
                    bootstrap_lanes,
                    injected_lanes,
                    discarded_attributions,
                ) = _validate_deathtouch_reservoir_member(
                    archive, deathtouch_descriptor
                )
                deathtouch_counters = (
                    eligible_seen,
                    bootstrap_lanes,
                    injected_lanes,
                    discarded_attributions,
                )
            learner_state, pool, expected_members = _decode_leaves(
                archive, manifest["leaves"]
            )
            if build_payload is not None:
                expected_members.add(_BUILD_RESERVOIR_MEMBER)
            if deathtouch_payload is not None:
                expected_members.add(_DEATHTOUCH_RESERVOIR_MEMBER)
            if set(archive_names) != expected_members:
                actual_members = set(archive_names)
                raise CheckpointFormatError(
                    "checkpoint archive members mismatch: "
                    f"missing={sorted(expected_members - actual_members)}, "
                    f"extra={sorted(actual_members - expected_members)}"
                )
    except (zipfile.BadZipFile, RuntimeError, EOFError) as error:
        raise CheckpointFormatError("checkpoint archive is corrupt") from error

    config = _load_config(manifest["config"])
    env = _reconstruct_environment(manifest["environment"])
    loaded_collector = _load_collector_snapshot(collector_payload)
    try:
        collector_state = R.resume(loaded_collector, pool, env)
    except (TypeError, ValueError) as error:
        raise CheckpointFormatError(
            f"checkpoint collector resume validation failed: {error}"
        ) from error
    build_reservoir = None
    if build_counters is not None:
        build_snapshot = (
            None
            if build_payload is None
            else _load_collector_snapshot(
                build_payload, context="build reservoir"
            )
        )
        try:
            build_reservoir = BR.BuildReservoir(
                snapshot=build_snapshot,
                eligible_seen=build_counters[0],
                injected_lanes=build_counters[1],
                discarded_attributions=build_counters[2],
            )
            if type(build_reservoir) is not BR.BuildReservoir:
                raise TypeError("loaded build reservoir has the wrong type")
            build_config = BR.config_from_curriculum_state(
                manifest["curriculum_state"]
            )
            if build_config is None:
                raise ValueError(
                    "build reservoir requires Stage 8 curriculum metadata"
                )
            BR.validate_reservoir(
                build_reservoir, build_config, pool, env
            )
        except (TypeError, ValueError) as error:
            raise CheckpointFormatError(
                "checkpoint build reservoir validation failed: "
                f"{error}"
            ) from error
    deathtouch_reservoir = None
    if deathtouch_counters is not None:
        deathtouch_snapshot = (
            None
            if deathtouch_payload is None
            else _load_collector_snapshot(
                deathtouch_payload, context="deathtouch reservoir"
            )
        )
        try:
            deathtouch_reservoir = DR.DeathtouchReservoir(
                snapshot=deathtouch_snapshot,
                eligible_seen=deathtouch_counters[0],
                bootstrap_lanes=deathtouch_counters[1],
                injected_lanes=deathtouch_counters[2],
                discarded_attributions=deathtouch_counters[3],
            )
            if type(deathtouch_reservoir) is not DR.DeathtouchReservoir:
                raise TypeError("loaded deathtouch reservoir has the wrong type")
            deathtouch_config = DR.config_from_curriculum_state(
                manifest["curriculum_state"]
            )
            if deathtouch_config is None:
                raise ValueError(
                    "deathtouch reservoir requires Stage 9 curriculum metadata"
                )
            DR.validate_reservoir(
                deathtouch_reservoir,
                deathtouch_config,
                pool,
                env,
            )
        except (TypeError, ValueError) as error:
            raise CheckpointFormatError(
                "checkpoint deathtouch reservoir validation failed: "
                f"{error}"
            ) from error
    return CheckpointBundle(
        learner_state=learner_state,
        collector_state=collector_state,
        pool=pool,
        env=env,
        config=config,
        run_provenance=_load_run_provenance(manifest["run_provenance"]),
        curriculum_state=manifest["curriculum_state"],
        opponent_archive_metadata=manifest["opponent_archive_metadata"],
        build_reservoir=build_reservoir,
        deathtouch_reservoir=deathtouch_reservoir,
    )
