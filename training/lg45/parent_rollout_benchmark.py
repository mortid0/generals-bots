"""Bounded, public-only batching benchmark for the frozen LG-45 parent.

This module is deliberately isolated from corpus generation and the production
rollout orchestrator.  It authenticates the frozen depth-3 parent, replays a
small manifest-bound collection of public ``WireFrame`` values, and compares
one physical sample per model call with bounded batches.  Every recurrent
memory/history lane is independent and every replay starts from fresh state.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import resource
import shutil
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import jax
import jax.numpy as jnp
import numpy as np

from competition.fixed_boards import generate_fixed_board
from competition.subprocess_evaluation import CANONICAL_PASS, transition
from generals.core import game
from training import memory as M
from training import policy as P
from training import wire as W
from training.lg45 import bc as BC
from training.lg45 import checkpoint as K
from training.lg45 import frozen_policy_adapters as A
from training.lg45 import history as H
from training.lg45 import network as N
from training.lg45.spec import DEFAULT_SPEC


SOURCE_FORMAT = "generals-bots.lg45-parent-rollout-benchmark-source"
SOURCE_VERSION = 1
SOURCE_FILES = (
    "training/lg45/parent_rollout_benchmark.py",
    "scripts/lg45_benchmark_parent_rollout.py",
    "training/lg45/frozen_policy_adapters.py",
    "training/lg45/history.py",
    "training/lg45/network.py",
    "training/lg45/spec.py",
    "training/memory.py",
    "training/policy.py",
    "training/wire.py",
    "competition/fixed_boards.py",
    "competition/subprocess_evaluation.py",
)
FIXTURE_FORMAT = "generals-bots.lg45-parent-public-replay-fixture"
FIXTURE_VERSION = 1
CONFIG_FORMAT = "generals-bots.lg45-parent-rollout-benchmark-config"
CONFIG_VERSION = 1
CONTRACT_FORMAT = "generals-bots.lg45-parent-rollout-benchmark-contract"
CONTRACT_VERSION = 1
REPORT_FORMAT = "generals-bots.lg45-parent-rollout-benchmark-report"
REPORT_VERSION = 1
COMPARISON_FORMAT = "generals-bots.lg45-parent-rollout-benchmark-comparison"
COMPARISON_VERSION = 1

GRID_DIMS = (18, 19)
ALLOWED_BATCH_SIZES = (1, 2, 4, 8, 16)
DEFAULT_BOARD_SEEDS = (2026081401, 2026081402, 2026081403, 2026081404)
PARENT_CONFIG_SHA256 = (
    "b5f43ccc6d470859a02a76e8ee9ca42feb617853196de4192611cbda69853196"
)
PARENT_SOURCE_SHA256 = (
    "8a9a40e4f06ad6ef28a2ec67d18b0b4e83f874b22e19ddb0de1e6963a879c3e9"
)
MODEL_CONFIG_SHA256 = (
    "e38f59f1bdcaac58fec26f2ade24338924874f0a4c32dc02bd9fe5a49d681124"
)
_FIXTURE_FIELDS = (
    "army_grid",
    "build_member",
    "my_army",
    "my_land",
    "opp_army",
    "opp_land",
    "owner_grid",
    "policy_slot",
    "seat",
    "turn",
    "type_grid",
)


class ParentRolloutBenchmarkError(RuntimeError):
    """A benchmark input, lineage, public replay, or result failed closed."""


def canonical_json(value: Any) -> bytes:
    return json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


def identity_sha256(value: Any) -> str:
    return hashlib.sha256(canonical_json(value)).hexdigest()


def file_sha256(path: str | os.PathLike[str]) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _require_sha(value: Any, name: str) -> str:
    if (
        type(value) is not str
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ParentRolloutBenchmarkError(f"{name} is not a lowercase SHA-256")
    return value


def _strict_json(path: Path) -> dict[str, Any]:
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ParentRolloutBenchmarkError(
                    f"{path} contains duplicate key {key!r}"
                )
            result[key] = value
        return result

    try:
        payload = path.read_bytes()
        value = json.loads(
            payload,
            object_pairs_hook=pairs,
            parse_constant=lambda token: (_ for _ in ()).throw(
                ParentRolloutBenchmarkError(
                    f"{path} contains invalid constant {token}"
                )
            ),
        )
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ParentRolloutBenchmarkError(f"{path} is not strict JSON") from error
    if type(value) is not dict or payload != canonical_json(value) + b"\n":
        raise ParentRolloutBenchmarkError(f"{path} is not canonical JSON")
    return value


def source_identity(root: str | os.PathLike[str]) -> dict[str, Any]:
    repository = Path(root).resolve()
    files = {}
    for relative in SOURCE_FILES:
        path = repository / relative
        if path.is_symlink() or not path.is_file():
            raise ParentRolloutBenchmarkError(
                f"benchmark source file is absent or unsafe: {relative}"
            )
        files[relative] = file_sha256(path)
    value = {
        "format": SOURCE_FORMAT,
        "version": SOURCE_VERSION,
        "algorithm": "sha256",
        "files": files,
    }
    value["source_sha256"] = identity_sha256(value)
    return value


@dataclass(frozen=True)
class BenchmarkConfig:
    platform: str
    batch_size: int
    warmup_updates: int
    measured_updates: int
    parity_updates: int = 2

    def __post_init__(self) -> None:
        if self.platform not in ("cpu", "gpu"):
            raise ValueError("platform must be cpu or gpu")
        if type(self.batch_size) is not int or self.batch_size not in ALLOWED_BATCH_SIZES:
            raise ValueError(f"batch_size must be one of {ALLOWED_BATCH_SIZES}")
        for name in ("warmup_updates", "measured_updates", "parity_updates"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": CONFIG_FORMAT,
            "version": CONFIG_VERSION,
            "platform": self.platform,
            "batch_size": self.batch_size,
            "warmup_updates": self.warmup_updates,
            "measured_updates": self.measured_updates,
            "parity_updates": self.parity_updates,
            "active_depth": 3,
            "compute_dtype": "bfloat16",
            "grid_dims": list(GRID_DIMS),
            "model_calls": "bounded-static-physical-batch",
            "history_update": "one-public-frame-per-independent-lane",
            "selector": "hierarchical-greedy-v1",
            "timing_scope": (
                "validated-WireFrame-stack+device-transfer+memory/history+"
                "actor-input+forward+greedy+legality+host-action"
            ),
            "production_ready": False,
            "corpus_output": False,
        }

    @property
    def sha256(self) -> str:
        return identity_sha256(self.to_dict())


@dataclass(frozen=True)
class PublicReplayFixture:
    path: Path
    manifest: Mapping[str, Any]
    arrays: Mapping[str, np.ndarray]

    @property
    def turns(self) -> int:
        return int(self.manifest["turns"])

    @property
    def lanes(self) -> int:
        return int(self.manifest["logical_sessions"])

    @property
    def sha256(self) -> str:
        return str(self.manifest["fixture_sha256"])

    def frame(self, turn: int, order: np.ndarray) -> W.WireFrame:
        if type(turn) is not int or not 0 <= turn < self.turns:
            raise IndexError("fixture turn is outside the replay")
        if order.shape != (self.lanes,) or order.dtype.kind not in "iu":
            raise ValueError("fixture lane order is malformed")
        return W.WireFrame(
            type_grid=jnp.asarray(self.arrays["type_grid"][turn, order]),
            owner_grid=jnp.asarray(self.arrays["owner_grid"][turn, order]),
            army_grid=jnp.asarray(self.arrays["army_grid"][turn, order]),
            turn=jnp.asarray(self.arrays["turn"][turn, order]),
            my_land=jnp.asarray(self.arrays["my_land"][turn, order]),
            my_army=jnp.asarray(self.arrays["my_army"][turn, order]),
            opp_land=jnp.asarray(self.arrays["opp_land"][turn, order]),
            opp_army=jnp.asarray(self.arrays["opp_army"][turn, order]),
        )

    def seats(self, order: np.ndarray) -> jnp.ndarray:
        return jnp.asarray(self.arrays["seat"][order], dtype=jnp.int32)


def _lane_records(board_seeds: Sequence[int]) -> list[dict[str, int]]:
    records = []
    for board_index, seed in enumerate(board_seeds):
        for member in (0, 1):
            for policy_slot in (0, 1):
                records.append(
                    {
                        "board_index": board_index,
                        "board_seed": int(seed),
                        "matched_member": member,
                        "policy_slot": policy_slot,
                        "seat": policy_slot ^ member,
                    }
                )
    return records


def _normal_frame(frame: W.WireFrame) -> dict[str, np.ndarray]:
    checked = A.normalize_public_frame(frame, GRID_DIMS)
    return {
        name: np.asarray(jax.device_get(getattr(checked, name)), dtype=np.int32)
        for name in W.WireFrame._fields
    }


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def prepare_public_fixture(
    output: str | os.PathLike[str],
    *,
    root: str | os.PathLike[str],
    board_seeds: Sequence[int] = DEFAULT_BOARD_SEEDS,
    turns: int,
) -> dict[str, Any]:
    """Create one fresh, public-only replay fixture without corpus output."""

    destination = Path(output)
    if os.path.lexists(destination) or os.path.lexists(f"{destination}.claim"):
        raise FileExistsError(f"fixture target/claim already exists: {destination}")
    if destination.parent.is_symlink() or not destination.parent.is_dir():
        raise ParentRolloutBenchmarkError("fixture parent must be a safe directory")
    seeds = tuple(board_seeds)
    if (
        not seeds
        or len(seeds) > 4
        or len(set(seeds)) != len(seeds)
        or any(type(seed) is not int or not 0 <= seed <= 0xFFFFFFFF for seed in seeds)
    ):
        raise ValueError("board_seeds must contain one to four distinct uint32 values")
    if type(turns) is not int or not 3 <= turns <= 64:
        raise ValueError("fixture turns must lie in 3..64")

    lanes = _lane_records(seeds)
    by_field: dict[str, list[np.ndarray]] = {name: [] for name in W.WireFrame._fields}
    states = [generate_fixed_board(seed, GRID_DIMS) for seed in seeds]
    for expected_turn in range(turns):
        per_board: list[tuple[dict[str, np.ndarray], dict[str, np.ndarray]]] = []
        for state in states:
            if int(state.time) != expected_turn:
                raise ParentRolloutBenchmarkError("fixture simulator turn changed")
            per_board.append(
                tuple(
                    _normal_frame(W.encode_wire(game.get_observation(state, seat)))
                    for seat in (0, 1)
                )
            )
        for name in W.WireFrame._fields:
            by_field[name].append(
                np.stack(
                    [per_board[item["board_index"]][item["seat"]][name] for item in lanes]
                ).astype(np.int32)
            )
        if expected_turn + 1 < turns:
            next_states = []
            for state in states:
                updated, _ = transition(state, (CANONICAL_PASS, CANONICAL_PASS))
                next_states.append(updated)
            states = next_states

    arrays = {name: np.stack(values) for name, values in by_field.items()}
    arrays["seat"] = np.asarray([item["seat"] for item in lanes], dtype=np.int32)
    arrays["build_member"] = np.asarray(
        [item["matched_member"] for item in lanes], dtype=np.int32
    )
    arrays["policy_slot"] = np.asarray(
        [item["policy_slot"] for item in lanes], dtype=np.int32
    )
    source = source_identity(root)
    claim = Path(f"{destination}.claim")
    os.mkdir(claim, 0o700)
    try:
        if os.path.lexists(destination):
            raise FileExistsError(f"fixture target appeared after claim: {destination}")
        archive_path = claim / "frames.npz"
        with archive_path.open("wb") as handle:
            np.savez(handle, **{name: arrays[name] for name in _FIXTURE_FIELDS})
            handle.flush()
            os.fsync(handle.fileno())
        payload_sha = file_sha256(archive_path)
        manifest = {
            "format": FIXTURE_FORMAT,
            "version": FIXTURE_VERSION,
            "board_generation": "stage10_seed_dimension_fold_in_pool16_v1",
            "board_seeds": list(seeds),
            "grid_dims": list(GRID_DIMS),
            "turns": turns,
            "logical_sessions": len(lanes),
            "lane_factorization": {
                "boards": len(seeds),
                "matched_members": 2,
                "policy_slots": 2,
                "formula": "seat=policy_slot-xor-matched_member",
            },
            "lanes": lanes,
            "trajectory_actions": "canonical-pass-for-both-engine-seats",
            "policy_input": "WireFrame-only",
            "corpus_output": False,
            "production_ready": False,
            "payload_member": "frames.npz",
            "payload_bytes": archive_path.stat().st_size,
            "payload_sha256": payload_sha,
            "source": source,
        }
        manifest["fixture_sha256"] = identity_sha256(manifest)
        manifest_path = claim / "manifest.json"
        with manifest_path.open("wb") as handle:
            handle.write(canonical_json(manifest) + b"\n")
            handle.flush()
            os.fsync(handle.fileno())
        _fsync_directory(claim)
        os.rename(claim, destination)
        _fsync_directory(destination.parent)
    except BaseException:
        if claim.exists():
            shutil.rmtree(claim)
        raise
    return manifest


def open_public_fixture(path: str | os.PathLike[str]) -> PublicReplayFixture:
    root = Path(path).resolve()
    if root.is_symlink() or not root.is_dir():
        raise ParentRolloutBenchmarkError("fixture root is absent or unsafe")
    if {item.name for item in root.iterdir()} != {"frames.npz", "manifest.json"}:
        raise ParentRolloutBenchmarkError("fixture contains unexpected entries")
    manifest = _strict_json(root / "manifest.json")
    declared = manifest.get("fixture_sha256")
    body = dict(manifest)
    body.pop("fixture_sha256", None)
    if (
        manifest.get("format") != FIXTURE_FORMAT
        or manifest.get("version") != FIXTURE_VERSION
        or declared != identity_sha256(body)
        or manifest.get("grid_dims") != list(GRID_DIMS)
        or manifest.get("policy_input") != "WireFrame-only"
        or manifest.get("corpus_output") is not False
        or manifest.get("production_ready") is not False
    ):
        raise ParentRolloutBenchmarkError("fixture manifest identity differs")
    archive = root / "frames.npz"
    if (
        archive.is_symlink()
        or not archive.is_file()
        or archive.stat().st_size != manifest.get("payload_bytes")
        or file_sha256(archive) != manifest.get("payload_sha256")
    ):
        raise ParentRolloutBenchmarkError("fixture payload identity differs")
    with np.load(archive, allow_pickle=False) as payload:
        if set(payload.files) != set(_FIXTURE_FIELDS):
            raise ParentRolloutBenchmarkError("fixture payload fields differ")
        arrays = {name: np.array(payload[name], copy=True) for name in _FIXTURE_FIELDS}
    turns = manifest.get("turns")
    lanes = manifest.get("logical_sessions")
    if type(turns) is not int or type(lanes) is not int:
        raise ParentRolloutBenchmarkError("fixture dimensions are malformed")
    grid_shape = (turns, lanes, *GRID_DIMS)
    scalar_shape = (turns, lanes)
    for name in ("type_grid", "owner_grid", "army_grid"):
        if arrays[name].shape != grid_shape or arrays[name].dtype != np.dtype("int32"):
            raise ParentRolloutBenchmarkError(f"fixture {name} ABI differs")
    for name in ("turn", "my_land", "my_army", "opp_land", "opp_army"):
        if arrays[name].shape != scalar_shape or arrays[name].dtype != np.dtype("int32"):
            raise ParentRolloutBenchmarkError(f"fixture {name} ABI differs")
    for name in ("seat", "build_member", "policy_slot"):
        if arrays[name].shape != (lanes,) or arrays[name].dtype != np.dtype("int32"):
            raise ParentRolloutBenchmarkError(f"fixture {name} ABI differs")
    expected_turns = np.broadcast_to(
        np.arange(turns, dtype=np.int32)[:, None], scalar_shape
    )
    if not np.array_equal(arrays["turn"], expected_turns):
        raise ParentRolloutBenchmarkError("fixture public turns are not contiguous")
    expected_lanes = _lane_records(manifest.get("board_seeds", ()))
    if manifest.get("lanes") != expected_lanes or len(expected_lanes) != lanes:
        raise ParentRolloutBenchmarkError("fixture lane factorization differs")
    if (
        not np.array_equal(arrays["seat"], [item["seat"] for item in expected_lanes])
        or not np.array_equal(
            arrays["build_member"], [item["matched_member"] for item in expected_lanes]
        )
        or not np.array_equal(
            arrays["policy_slot"], [item["policy_slot"] for item in expected_lanes]
        )
    ):
        raise ParentRolloutBenchmarkError("fixture lane arrays differ")
    if (
        np.any((arrays["type_grid"] < W.TYPE_FOG) | (arrays["type_grid"] > W.TYPE_STRUCTURE_IN_FOG))
        or np.any((arrays["owner_grid"] < W.OWNER_NEUTRAL) | (arrays["owner_grid"] > W.OWNER_OPP))
        or np.any(arrays["army_grid"] < 0)
    ):
        raise ParentRolloutBenchmarkError("fixture public values are invalid")
    hidden = (arrays["type_grid"] == W.TYPE_FOG) | (
        arrays["type_grid"] == W.TYPE_STRUCTURE_IN_FOG
    )
    if np.any(arrays["army_grid"][hidden] != 0) or np.any(
        arrays["owner_grid"][hidden] != W.OWNER_NEUTRAL
    ):
        raise ParentRolloutBenchmarkError("fixture leaks hidden information")
    return PublicReplayFixture(root, manifest, arrays)


def parent_identity(root: str | os.PathLike[str]) -> dict[str, Any]:
    repository = Path(root).resolve()
    audit = A.authenticate_policy(repository, "lg45-parent")
    contract = _strict_json(repository / A.LG45_CONTRACT_PATH)
    if (
        audit["artifact_sha256"] != A.POLICIES["lg45-parent"].artifact_sha256
        or contract.get("contract_sha256") != A.LG45_PARENT_CONTRACT_SHA256
        or contract.get("config_sha256") != PARENT_CONFIG_SHA256
        or contract.get("source", {}).get("source_sha256") != PARENT_SOURCE_SHA256
        or contract.get("source", {}).get("files", {}).get(
            "configs/lg45/model.json"
        )
        != MODEL_CONFIG_SHA256
    ):
        raise ParentRolloutBenchmarkError("frozen parent identity differs")
    return {
        "adapter": audit,
        "checkpoint_sha256": A.POLICIES["lg45-parent"].artifact_sha256,
        "run_contract_sha256": A.LG45_PARENT_CONTRACT_SHA256,
        "config_sha256": PARENT_CONFIG_SHA256,
        "training_source_sha256": PARENT_SOURCE_SHA256,
        "model_config_sha256": MODEL_CONFIG_SHA256,
        "parameter_count": DEFAULT_SPEC.parameter_count(),
        "active_depth": 3,
        "compute_dtype": "bfloat16",
    }


def bind_contract(
    *,
    config: BenchmarkConfig,
    fixture: PublicReplayFixture,
    root: str | os.PathLike[str],
) -> dict[str, Any]:
    if fixture.lanes % config.batch_size:
        raise ParentRolloutBenchmarkError(
            "batch_size must divide the fixture logical-session count"
        )
    needed = 1 + max(
        config.parity_updates,
        config.warmup_updates + config.measured_updates,
    )
    if fixture.turns < needed:
        raise ParentRolloutBenchmarkError(
            f"fixture has {fixture.turns} turns but benchmark needs {needed}"
        )
    live_source = source_identity(root)
    if fixture.manifest.get("source") != live_source:
        raise ParentRolloutBenchmarkError(
            "fixture source identity differs from the live benchmark source"
        )
    value = {
        "format": CONTRACT_FORMAT,
        "version": CONTRACT_VERSION,
        "config": config.to_dict(),
        "config_sha256": config.sha256,
        "fixture": {
            "path": os.fspath(fixture.path),
            "manifest_file_sha256": file_sha256(fixture.path / "manifest.json"),
            "fixture_sha256": fixture.sha256,
            "payload_sha256": fixture.manifest["payload_sha256"],
            "turns": fixture.turns,
            "logical_sessions": fixture.lanes,
            "lane_factorization": fixture.manifest["lane_factorization"],
        },
        "parent": parent_identity(root),
        "source": live_source,
        "requirements": {
            "exact_action_parity_across_batch_sizes": True,
            "exact_public_carry_parity_across_batch_sizes": True,
            "fresh_state_per_logical_session": True,
            "group_boundary_physical_slot_reset": True,
            "seat_swap_order_invariant": True,
            "foreign_gpu_processes_allowed": False,
            "maximum_batch_size": max(ALLOWED_BATCH_SIZES),
            "gpu_device_kind": "NVIDIA GeForce RTX 3090",
            "gpu_preallocation": False,
            "production_generation": False,
        },
    }
    value["contract_sha256"] = identity_sha256(value)
    return value


def load_parent(
    root: str | os.PathLike[str], *, platform: str
) -> tuple[Any, BC.BCConfig, dict[str, Any], Any]:
    identity = parent_identity(root)
    devices = jax.devices(platform)
    if len(devices) != 1:
        raise ParentRolloutBenchmarkError(
            f"benchmark requires exactly one {platform} device"
        )
    device = devices[0]
    if platform == "gpu" and getattr(device, "device_kind", None) != (
        "NVIDIA GeForce RTX 3090"
    ):
        raise ParentRolloutBenchmarkError("benchmark GPU is not the RTX 3090")
    checkpoint = Path(root).resolve() / A.POLICIES["lg45-parent"].artifact_path
    with jax.default_device(device):
        state, contract, metadata = K.load(
            checkpoint,
            expected_sha256=identity["checkpoint_sha256"],
            expected_contract_sha256=identity["run_contract_sha256"],
        )
    if not isinstance(state, BC.BCTrainState) or metadata.get("step") != 32_768:
        raise ParentRolloutBenchmarkError("parent checkpoint state/clock differs")
    config = BC.BCConfig.from_dict(contract["config"])
    if config.sha256 != PARENT_CONFIG_SHA256 or config.active_depth != 3:
        raise ParentRolloutBenchmarkError("parent training config differs")
    if N.parameter_count(state.params) != DEFAULT_SPEC.parameter_count():
        raise ParentRolloutBenchmarkError("parent parameter count differs")
    params = jax.device_put(state.params, device)
    summary = {
        **identity,
        "checkpoint_step": int(np.asarray(jax.device_get(state.step))),
        "examples_seen": int(np.asarray(jax.device_get(state.examples_seen))),
        "sampler_epoch": int(np.asarray(jax.device_get(state.sampler_epoch))),
        "sampler_cursor": int(np.asarray(jax.device_get(state.sampler_cursor))),
        "device_kind": getattr(device, "device_kind", str(device)),
    }
    del state
    return params, config, summary, device


def _finite_outputs(outputs: N.LG45Outputs) -> jnp.ndarray:
    result = jnp.bool_(True)
    for value in outputs:
        result = result & jnp.all(jnp.isfinite(value))
    return result


def _selector(outputs: N.LG45Outputs, inputs: H.LG45ActorInputs):
    distribution = P.make_dist(outputs, inputs.move_mask8, inputs.build_mask)
    action = P.greedy(distribution).astype(jnp.int32)
    legal = jnp.isfinite(P.log_prob(distribution, action))
    return action, legal, _finite_outputs(outputs)


class CompiledParentBatch:
    """One fixed-shape physical batch with independent public carries."""

    def __init__(
        self,
        params: Any,
        *,
        batch_size: int,
        device: Any,
        forward_one: Callable[[H.LG45ActorInputs], N.LG45Outputs] | None = None,
    ):
        if batch_size not in ALLOWED_BATCH_SIZES:
            raise ValueError("unsupported physical batch size")
        self.batch_size = batch_size
        self.device = device
        if forward_one is None:
            forward_one = lambda item: N.actor_forward(
                params,
                item,
                DEFAULT_SPEC,
                active_depth=3,
                compute_dtype=jnp.bfloat16,
            )

        def infer(frame, memory, history, seats):
            inputs = jax.vmap(
                lambda f, m, h, s: H.actor_inputs(f, m, h, s, GRID_DIMS)
            )(frame, memory, history, seats)
            outputs = jax.vmap(forward_one)(inputs)
            actions, legal, finite = jax.vmap(_selector)(outputs, inputs)
            return actions, legal, finite

        def initialize(frame, seats):
            memory = M.init_from_frame(frame)
            history = H.init_from_frame(frame)
            actions, legal, finite = infer(frame, memory, history, seats)
            return memory, history, actions, legal, finite

        def update(memory, history, frame, seats):
            next_memory = M.update(memory, frame)
            next_history = H.update(history, frame)
            actions, legal, finite = infer(
                frame, next_memory, next_history, seats
            )
            return next_memory, next_history, actions, legal, finite

        self.initialize = jax.jit(initialize)
        self.update = jax.jit(update)


def _slice_frame(frame: W.WireFrame, start: int, end: int) -> W.WireFrame:
    return jax.tree.map(lambda value: value[start:end], frame)


def _tree_digest(memory: M.MemoryState, history: H.LG45HistoryState) -> str:
    digest = hashlib.sha256()
    for tree_name, tree in (("memory", memory), ("history", history)):
        for index, value in enumerate(jax.tree.leaves(tree)):
            array = np.asarray(jax.device_get(value))
            digest.update(tree_name.encode("ascii"))
            digest.update(index.to_bytes(4, "little"))
            digest.update(str(array.dtype).encode("ascii"))
            digest.update(canonical_json(list(array.shape)))
            digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def _canonicalize_tree(tree: Any, inverse: np.ndarray) -> Any:
    return jax.tree.map(lambda value: value[inverse], tree)


def _percentile(values: Sequence[float], percent: float) -> float:
    if not values:
        return 0.0
    return float(np.percentile(np.asarray(values, dtype=np.float64), percent))


def _member_swap_order(fixture: PublicReplayFixture) -> np.ndarray:
    lanes = fixture.manifest["lanes"]
    return np.asarray(
        sorted(
            range(len(lanes)),
            key=lambda index: (
                lanes[index]["board_index"],
                lanes[index]["policy_slot"],
                1 - lanes[index]["matched_member"],
            ),
        ),
        dtype=np.int32,
    )


def _run_order(
    compiled: CompiledParentBatch,
    fixture: PublicReplayFixture,
    config: BenchmarkConfig,
    order: np.ndarray,
    *,
    turns: int,
    collect_timing: bool,
) -> dict[str, Any]:
    lanes = fixture.lanes
    if order.shape != (lanes,) or set(order.tolist()) != set(range(lanes)):
        raise ParentRolloutBenchmarkError("run lane order is not a permutation")
    batch = config.batch_size
    if lanes % batch:
        raise ParentRolloutBenchmarkError("physical batch does not divide lanes")
    inverse = np.argsort(order)
    seats = fixture.seats(order)
    carries: list[tuple[M.MemoryState, H.LG45HistoryState]] = []
    actions_by_turn: list[np.ndarray] = []
    turn_seconds: list[float] = []
    invocation_seconds: list[float] = []
    parity_carry_sha = None
    illegal = 0
    nonfinite = 0
    for turn in range(turns):
        frame = fixture.frame(turn, order)
        started_turn = time.perf_counter()
        output_actions = []
        next_carries = []
        for start in range(0, lanes, batch):
            end = start + batch
            one_frame = _slice_frame(frame, start, end)
            one_seat = seats[start:end]
            started_call = time.perf_counter()
            if turn == 0:
                memory, history, actions, legal, finite = compiled.initialize(
                    one_frame, one_seat
                )
            else:
                memory, history, actions, legal, finite = compiled.update(
                    *carries[start // batch], one_frame, one_seat
                )
            jax.block_until_ready(actions)
            elapsed_call = time.perf_counter() - started_call
            host_actions = np.asarray(jax.device_get(actions), dtype=np.int32)
            host_legal = np.asarray(jax.device_get(legal), dtype=np.bool_)
            host_finite = np.asarray(jax.device_get(finite), dtype=np.bool_)
            if host_actions.shape != (batch, P.ACTION_SIZE):
                raise ParentRolloutBenchmarkError("batched action ABI differs")
            illegal += int(np.count_nonzero(~host_legal))
            nonfinite += int(np.count_nonzero(~host_finite))
            output_actions.append(host_actions)
            next_carries.append((memory, history))
            if collect_timing:
                invocation_seconds.append(elapsed_call)
        carries = next_carries
        canonical_actions = np.concatenate(output_actions, axis=0)[inverse]
        actions_by_turn.append(canonical_actions)
        if collect_timing:
            turn_seconds.append(time.perf_counter() - started_turn)
        if turn == config.parity_updates:
            memory = jax.tree.map(
                lambda *parts: jnp.concatenate(parts, axis=0),
                *(item[0] for item in carries),
            )
            history = jax.tree.map(
                lambda *parts: jnp.concatenate(parts, axis=0),
                *(item[1] for item in carries),
            )
            parity_carry_sha = _tree_digest(
                _canonicalize_tree(memory, inverse),
                _canonicalize_tree(history, inverse),
            )
    memory = jax.tree.map(
        lambda *parts: jnp.concatenate(parts, axis=0),
        *(item[0] for item in carries),
    )
    history = jax.tree.map(
        lambda *parts: jnp.concatenate(parts, axis=0),
        *(item[1] for item in carries),
    )
    canonical_memory = _canonicalize_tree(memory, inverse)
    canonical_history = _canonicalize_tree(history, inverse)
    action_array = np.stack(actions_by_turn)
    return {
        "actions": action_array,
        "action_sha256": hashlib.sha256(action_array.tobytes(order="C")).hexdigest(),
        "carry_sha256": _tree_digest(canonical_memory, canonical_history),
        "parity_carry_sha256": parity_carry_sha,
        "illegal_actions": illegal,
        "nonfinite_outputs": nonfinite,
        "turn_seconds": turn_seconds,
        "invocation_seconds": invocation_seconds,
    }


def runtime_identity(platform: str, device: Any) -> dict[str, Any]:
    import jaxlib

    return {
        "requested_platform": platform,
        "backend": jax.default_backend(),
        "device_count": len(jax.devices(platform)),
        "device_kind": getattr(device, "device_kind", str(device)),
        "jax_version": jax.__version__,
        "jaxlib_version": jaxlib.__version__,
        "jax_enable_x64": bool(jax.config.jax_enable_x64),
        "gpu_preallocation_env": os.environ.get("XLA_PYTHON_CLIENT_PREALLOCATE"),
        "process_pid": os.getpid(),
    }


def run_benchmark(
    *,
    params: Any,
    fixture: PublicReplayFixture,
    config: BenchmarkConfig,
    device: Any,
    forward_one: Callable[[H.LG45ActorInputs], N.LG45Outputs] | None = None,
) -> dict[str, Any]:
    """Run one bounded fixed-batch replay and exact reset/order checks."""

    contract_turns = 1 + config.warmup_updates + config.measured_updates
    if fixture.turns < max(contract_turns, 1 + config.parity_updates):
        raise ParentRolloutBenchmarkError("fixture is too short for benchmark")
    if fixture.lanes % config.batch_size:
        raise ParentRolloutBenchmarkError("fixture lanes are not batch divisible")
    compiled = CompiledParentBatch(
        params,
        batch_size=config.batch_size,
        device=device,
        forward_one=forward_one,
    )
    natural = np.arange(fixture.lanes, dtype=np.int32)
    primary = _run_order(
        compiled,
        fixture,
        config,
        natural,
        turns=contract_turns,
        collect_timing=True,
    )
    parity_turns = 1 + config.parity_updates
    reset = _run_order(
        compiled,
        fixture,
        config,
        natural,
        turns=parity_turns,
        collect_timing=False,
    )
    swapped = _run_order(
        compiled,
        fixture,
        config,
        _member_swap_order(fixture),
        turns=parity_turns,
        collect_timing=False,
    )
    expected_prefix = primary["actions"][:parity_turns]
    reset_action_equal = np.array_equal(expected_prefix, reset["actions"])
    swap_action_equal = np.array_equal(expected_prefix, swapped["actions"])
    reset_carry_equal = primary["parity_carry_sha256"] == reset["carry_sha256"]
    swap_carry_equal = primary["parity_carry_sha256"] == swapped["carry_sha256"]
    illegal = sum(
        item["illegal_actions"] for item in (primary, reset, swapped)
    )
    nonfinite = sum(
        item["nonfinite_outputs"] for item in (primary, reset, swapped)
    )
    if not all(
        (
            reset_action_equal,
            swap_action_equal,
            reset_carry_equal,
            swap_carry_equal,
            illegal == 0,
            nonfinite == 0,
        )
    ):
        raise ParentRolloutBenchmarkError("reset/seat-swap/parity gate failed")
    measured_turns = primary["turn_seconds"][
        1 + config.warmup_updates : contract_turns
    ]
    measured_calls = primary["invocation_seconds"][
        (1 + config.warmup_updates) * (fixture.lanes // config.batch_size) :
    ]
    elapsed = sum(measured_turns)
    replies = config.measured_updates * fixture.lanes
    if len(measured_turns) != config.measured_updates or elapsed <= 0.0:
        raise ParentRolloutBenchmarkError("steady timing window differs")
    return {
        "logical_sessions": fixture.lanes,
        "physical_batch_size": config.batch_size,
        "model_invocations_per_turn": fixture.lanes // config.batch_size,
        "compile_and_initialize_seconds": primary["turn_seconds"][0],
        "warmup_update_seconds": sum(
            primary["turn_seconds"][1 : 1 + config.warmup_updates]
        ),
        "steady": {
            "updates": config.measured_updates,
            "actor_replies": replies,
            "elapsed_seconds": elapsed,
            "actor_replies_per_second": replies / elapsed,
            "turn_p50_ms": 1000.0 * _percentile(measured_turns, 50),
            "turn_p95_ms": 1000.0 * _percentile(measured_turns, 95),
            "turn_p99_ms": 1000.0 * _percentile(measured_turns, 99),
            "turn_max_ms": 1000.0 * max(measured_turns),
            "invocation_p50_ms": 1000.0 * _percentile(measured_calls, 50),
            "invocation_p95_ms": 1000.0 * _percentile(measured_calls, 95),
            "invocation_p99_ms": 1000.0 * _percentile(measured_calls, 99),
            "invocation_max_ms": 1000.0 * max(measured_calls),
        },
        "parity": {
            "action_sha256": primary["action_sha256"],
            "final_public_carry_sha256": primary["carry_sha256"],
            "parity_public_carry_sha256": primary["parity_carry_sha256"],
            "reset_action_equal": reset_action_equal,
            "reset_public_carry_equal": reset_carry_equal,
            "seat_swap_order_action_equal": swap_action_equal,
            "seat_swap_order_public_carry_equal": swap_carry_equal,
            "illegal_actions": illegal,
            "nonfinite_outputs": nonfinite,
            "first_actions": primary["actions"][0].tolist(),
            "last_actions": primary["actions"][-1].tolist(),
        },
        "process_peak_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        * 1024,
    }


def _query_gpu_processes() -> dict[int, int]:
    try:
        completed = subprocess.run(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,used_gpu_memory",
                "--format=csv,noheader,nounits",
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=5.0,
        )
    except (OSError, subprocess.SubprocessError) as error:
        raise ParentRolloutBenchmarkError("nvidia-smi query failed") from error
    result = {}
    for line in completed.stdout.splitlines():
        if not line.strip():
            continue
        fields = [item.strip() for item in line.split(",")]
        if len(fields) != 2:
            raise ParentRolloutBenchmarkError("nvidia-smi output is malformed")
        result[int(fields[0])] = int(fields[1])
    return result


class GPUMemoryMonitor:
    """Sample every visible compute PID and reject benchmark contention."""

    def __init__(self, interval_seconds: float = 0.1):
        self.interval_seconds = interval_seconds
        self.pid = os.getpid()
        self._records: list[tuple[float, dict[int, int]]] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._inference_start = 0

    def start(self) -> None:
        initial = _query_gpu_processes()
        foreign = sorted(pid for pid in initial if pid != self.pid)
        if foreign:
            raise ParentRolloutBenchmarkError(
                f"GPU is not exclusive before launch: {foreign}"
            )
        # Importing JAX with the CUDA backend selected may establish this
        # process's CUDA context before the benchmark monitor starts. Preserve
        # that exact baseline while still rejecting every other compute PID.
        self._records.append((time.time(), initial))
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _sample(self) -> None:
        self._records.append((time.time(), _query_gpu_processes()))

    def _loop(self) -> None:
        while not self._stop.wait(self.interval_seconds):
            try:
                self._sample()
            except BaseException:
                self._records.append((time.time(), {-1: -1}))
                return

    def mark_inference(self) -> None:
        self._sample()
        self._inference_start = len(self._records) - 1

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=10.0)
        self._sample()
        foreign = sorted(
            pid
            for _, row in self._records
            for pid in row
            if pid not in (self.pid,)
        )
        if foreign:
            raise ParentRolloutBenchmarkError(
                f"foreign/error GPU PIDs observed: {foreign}"
            )
        all_values = [row.get(self.pid, 0) for _, row in self._records]
        inference_values = [
            row.get(self.pid, 0)
            for _, row in self._records[self._inference_start :]
        ]
        return {
            "sampling_interval_ms": 1000.0 * self.interval_seconds,
            "samples": len(self._records),
            "observed_pids": [self.pid] if any(all_values) else [],
            "peak_end_to_end_mib": max(all_values, default=0),
            "peak_inference_mib": max(inference_values, default=0),
            "foreign_gpu_pids": [],
        }


def bind_report(
    *,
    contract: Mapping[str, Any],
    runtime: Mapping[str, Any],
    parent: Mapping[str, Any],
    benchmark: Mapping[str, Any],
    gpu_memory: Mapping[str, Any] | None,
) -> dict[str, Any]:
    value = {
        "format": REPORT_FORMAT,
        "version": REPORT_VERSION,
        "contract": dict(contract),
        "runtime": dict(runtime),
        "parent_state": dict(parent),
        "benchmark": dict(benchmark),
        "gpu_memory": None if gpu_memory is None else dict(gpu_memory),
        "production_ready": False,
        "production_generation_performed": False,
    }
    value["report_sha256"] = identity_sha256(value)
    return value


def validate_report(value: Any) -> dict[str, Any]:
    if type(value) is not dict:
        raise ParentRolloutBenchmarkError("benchmark report must be an object")
    declared = value.get("report_sha256")
    body = dict(value)
    body.pop("report_sha256", None)
    if (
        value.get("format") != REPORT_FORMAT
        or value.get("version") != REPORT_VERSION
        or declared != identity_sha256(body)
        or value.get("production_ready") is not False
        or value.get("production_generation_performed") is not False
    ):
        raise ParentRolloutBenchmarkError("benchmark report digest/contract differs")
    return value


def write_json_atomic(path: str | os.PathLike[str], value: Mapping[str, Any]) -> None:
    destination = Path(path)
    if os.path.lexists(destination):
        raise FileExistsError(f"fresh report already exists: {destination}")
    if destination.parent.is_symlink() or not destination.parent.is_dir():
        raise ParentRolloutBenchmarkError("report parent is not a safe directory")
    payload = canonical_json(dict(value)) + b"\n"
    descriptor, temporary = tempfile.mkstemp(
        dir=destination.parent,
        prefix=f".{destination.name}.",
        suffix=".tmp",
    )
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        if os.path.lexists(destination):
            raise FileExistsError(f"report target appeared: {destination}")
        os.replace(temporary, destination)
        _fsync_directory(destination.parent)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def compare_reports(reports: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    checked = [validate_report(dict(value)) for value in reports]
    if not checked:
        raise ValueError("at least one report is required")
    fixture = checked[0]["contract"]["fixture"]
    parent = checked[0]["contract"]["parent"]
    source = checked[0]["contract"]["source"]
    for report in checked[1:]:
        contract = report["contract"]
        if (
            contract["fixture"] != fixture
            or contract["parent"] != parent
            or contract["source"] != source
        ):
            raise ParentRolloutBenchmarkError("benchmark comparison identity differs")
    by_platform_batch = {}
    for report in checked:
        config = report["contract"]["config"]
        key = f"{config['platform']}-b{config['batch_size']}"
        if key in by_platform_batch:
            raise ParentRolloutBenchmarkError("duplicate platform/batch report")
        by_platform_batch[key] = report
    gpu_b1 = by_platform_batch.get("gpu-b1")
    reference = gpu_b1 or checked[0]
    reference_parity = reference["benchmark"]["parity"]
    rows = []
    all_parity = True
    for key in sorted(by_platform_batch):
        report = by_platform_batch[key]
        parity = report["benchmark"]["parity"]
        equal = (
            parity["action_sha256"] == reference_parity["action_sha256"]
            and parity["final_public_carry_sha256"]
            == reference_parity["final_public_carry_sha256"]
            and parity["illegal_actions"] == 0
            and parity["nonfinite_outputs"] == 0
        )
        all_parity &= equal
        steady = report["benchmark"]["steady"]
        rows.append(
            {
                "key": key,
                "report_sha256": report["report_sha256"],
                "contract_sha256": report["contract"]["contract_sha256"],
                "action_and_carry_parity": equal,
                "actor_replies_per_second": steady["actor_replies_per_second"],
                "turn_p50_ms": steady["turn_p50_ms"],
                "turn_p99_ms": steady["turn_p99_ms"],
                "peak_inference_mib": (
                    None
                    if report["gpu_memory"] is None
                    else report["gpu_memory"]["peak_inference_mib"]
                ),
            }
        )
    value = {
        "format": COMPARISON_FORMAT,
        "version": COMPARISON_VERSION,
        "fixture": fixture,
        "parent": parent,
        "source": source,
        "reference": (
            "gpu-b1" if gpu_b1 is not None else rows[0]["key"]
        ),
        "rows": rows,
        "all_action_and_carry_parity": all_parity,
        "production_ready": False,
        "production_generation_performed": False,
    }
    value["comparison_sha256"] = identity_sha256(value)
    return value


__all__ = [
    "ALLOWED_BATCH_SIZES",
    "BenchmarkConfig",
    "CompiledParentBatch",
    "DEFAULT_BOARD_SEEDS",
    "GPUMemoryMonitor",
    "GRID_DIMS",
    "ParentRolloutBenchmarkError",
    "PublicReplayFixture",
    "bind_contract",
    "bind_report",
    "canonical_json",
    "compare_reports",
    "file_sha256",
    "identity_sha256",
    "load_parent",
    "open_public_fixture",
    "parent_identity",
    "prepare_public_fixture",
    "run_benchmark",
    "runtime_identity",
    "source_identity",
    "validate_report",
    "write_json_atomic",
]
