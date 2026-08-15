"""Digest-bound native-shape B1/B16 benchmark for the frozen LG-45 parent.

The sealed fixed-shape benchmark remains immutable. Every invocation here is
one homogeneous native-shape bucket; shapes are never padded/reinterpreted to
mix dimensions. The actor's own fixed 21x21 feature canvas remains its ABI.
"""
from __future__ import annotations

import gc
import os
import resource
import shutil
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
from training import wire as W
from training.lg45 import frozen_policy_adapters as A
from training.lg45 import history as H
from training.lg45 import network as N
from training.lg45 import parent_rollout_benchmark as B
from training.lg45.spec import DEFAULT_SPEC

SOURCE_FORMAT = "generals-bots.lg45-parent-dynamic-benchmark-source"
SOURCE_VERSION = 1
SOURCE_FILES = tuple(dict.fromkeys((
    "training/lg45/parent_rollout_dynamic_benchmark.py",
    "scripts/lg45_benchmark_parent_rollout_dynamic.py", *B.SOURCE_FILES,
)))
FIXTURE_FORMAT = "generals-bots.lg45-parent-dynamic-public-replay-fixture"
FIXTURE_VERSION = 1
CONFIG_FORMAT = "generals-bots.lg45-parent-dynamic-benchmark-config"
CONFIG_VERSION = 1
CONTRACT_FORMAT = "generals-bots.lg45-parent-dynamic-benchmark-contract"
CONTRACT_VERSION = 1
REPORT_FORMAT = "generals-bots.lg45-parent-dynamic-benchmark-report"
REPORT_VERSION = 1
ALL_GRID_DIMS = tuple((h, w) for h in range(18, 22) for w in range(18, 22))
DEFAULT_BOARD_SEEDS = B.DEFAULT_BOARD_SEEDS
LOGICAL_SESSIONS = 16
REFERENCE_BATCH_SIZE = 1
TARGET_BATCH_SIZE = 16
FIXED_BASELINE_PATH = "artifacts/lg45_parent_rollout_benchmark_gpu_compare_v2_20260814.json"
FIXED_BASELINE_FILE_SHA256 = "b26521f02dc0a9f4fe9093875e53efb38a1aae3cff92681a2896f0ea999aab72"
FIXED_BASELINE_SHA256 = "75d9107ae4096fdd1c77276d41c24f64d0723f789faf4c7513b8bd672a9b62fa"
FIXED_BASELINE_SOURCE_SHA256 = "94a82060589a04ae0109aa05ab967325f03249e3a41afa7a7d302a9d9ee5c1a8"
FIXED_BASELINE_FIXTURE_SHA256 = "daa534d0de860eec3fa5058f85e2b2efcb430e64d538f5bf57f639a0d71ce116"
_FRAME_FIELDS = tuple(W.WireFrame._fields)
_LANE_FIELDS = ("seat", "build_member", "policy_slot")

class DynamicParentBenchmarkError(RuntimeError):
    pass

def _shape_id(dims):
    return f"{dims[0]}x{dims[1]}"

def _array_key(dims, field):
    return f"{_shape_id(dims)}__{field}"

def source_identity(root):
    repository = Path(root).resolve()
    files = {}
    for relative in SOURCE_FILES:
        path = repository / relative
        if path.is_symlink() or not path.is_file():
            raise DynamicParentBenchmarkError(f"unsafe source: {relative}")
        files[relative] = B.file_sha256(path)
    value = {"format": SOURCE_FORMAT, "version": SOURCE_VERSION,
             "algorithm": "sha256", "files": files}
    value["source_sha256"] = B.identity_sha256(value)
    return value

def _lane_records(seeds: Sequence[int]):
    return [{"board_index": i, "board_seed": int(seed),
             "matched_member": member, "policy_slot": slot,
             "seat": slot ^ member}
            for i, seed in enumerate(seeds) for member in (0, 1)
            for slot in (0, 1)]

def _normal_frame(frame, dims):
    checked = A.normalize_public_frame(frame, dims)
    return {name: np.asarray(jax.device_get(getattr(checked, name)),
                             dtype=np.int32) for name in _FRAME_FIELDS}

@dataclass(frozen=True)
class ShapeReplayBucket:
    grid_dims: tuple[int, int]
    turns: int
    lanes: int
    arrays: Mapping[str, np.ndarray]
    manifest: Mapping[str, Any]
    def frame(self, turn, order):
        if type(turn) is not int or not 0 <= turn < self.turns:
            raise IndexError("turn outside dynamic fixture")
        if order.shape != (self.lanes,) or order.dtype.kind not in "iu":
            raise ValueError("lane order malformed")
        for name in ("type_grid", "owner_grid", "army_grid"):
            if self.arrays[name].shape[2:] != self.grid_dims:
                raise DynamicParentBenchmarkError("padded/reinterpreted bucket")
        return W.WireFrame(**{name: jnp.asarray(self.arrays[name][turn, order])
                             for name in _FRAME_FIELDS})
    def seats(self, order):
        return jnp.asarray(self.arrays["seat"][order], dtype=jnp.int32)

@dataclass(frozen=True)
class DynamicPublicReplayFixture:
    path: Path
    manifest: Mapping[str, Any]
    arrays: Mapping[str, np.ndarray]
    @property
    def turns(self): return int(self.manifest["turns"])
    @property
    def lanes(self): return int(self.manifest["logical_sessions_per_shape"])
    @property
    def sha256(self): return str(self.manifest["fixture_sha256"])
    def bucket(self, dims):
        if dims not in ALL_GRID_DIMS:
            raise ValueError("dims outside canonical sweep")
        values = {name: self.arrays[_array_key(dims, name)]
                  for name in _FRAME_FIELDS}
        values.update({name: self.arrays[name] for name in _LANE_FIELDS})
        return ShapeReplayBucket(dims, self.turns, self.lanes, values,
                                 self.manifest)

def prepare_public_fixture(output, *, root, board_seeds=DEFAULT_BOARD_SEEDS,
                           turns: int):
    destination = Path(output)
    claim = Path(f"{destination}.claim")
    if os.path.lexists(destination) or os.path.lexists(claim):
        raise FileExistsError(f"dynamic fixture target/claim exists: {destination}")
    if destination.parent.is_symlink() or not destination.parent.is_dir():
        raise DynamicParentBenchmarkError("unsafe fixture parent")
    seeds = tuple(board_seeds)
    if (len(seeds) != 4 or len(set(seeds)) != 4 or
            any(type(x) is not int or not 0 <= x <= 0xffffffff for x in seeds)):
        raise ValueError("four distinct uint32 seeds required")
    if type(turns) is not int or not 3 <= turns <= 8:
        raise ValueError("turns must lie in 3..8")
    lanes = _lane_records(seeds)
    arrays = {}
    for dims in ALL_GRID_DIMS:
        by_field = {name: [] for name in _FRAME_FIELDS}
        states = [generate_fixed_board(seed, dims) for seed in seeds]
        for expected_turn in range(turns):
            per_board = []
            for state in states:
                if int(state.time) != expected_turn:
                    raise DynamicParentBenchmarkError("simulator turn changed")
                per_board.append(tuple(
                    _normal_frame(W.encode_wire(game.get_observation(state, seat)),
                                  dims) for seat in (0, 1)))
            for name in _FRAME_FIELDS:
                by_field[name].append(np.stack([
                    per_board[item["board_index"]][item["seat"]][name]
                    for item in lanes]).astype(np.int32))
            if expected_turn + 1 < turns:
                states = [transition(state, (CANONICAL_PASS, CANONICAL_PASS))[0]
                          for state in states]
        for name, values in by_field.items():
            arrays[_array_key(dims, name)] = np.stack(values)
    arrays["seat"] = np.asarray([x["seat"] for x in lanes], np.int32)
    arrays["build_member"] = np.asarray(
        [x["matched_member"] for x in lanes], np.int32)
    arrays["policy_slot"] = np.asarray(
        [x["policy_slot"] for x in lanes], np.int32)
    os.mkdir(claim, 0o700)
    try:
        if os.path.lexists(destination):
            raise FileExistsError("fixture target appeared after claim")
        archive = claim / "frames.npz"
        with archive.open("wb") as handle:
            np.savez(handle, **arrays)
            handle.flush(); os.fsync(handle.fileno())
        manifest = {
            "format": FIXTURE_FORMAT, "version": FIXTURE_VERSION,
            "board_generation": "stage10_seed_dimension_fold_in_pool16_v1",
            "board_seeds": list(seeds),
            "grid_dims": [list(x) for x in ALL_GRID_DIMS],
            "shape_order": "height-major-then-width", "turns": turns,
            "logical_sessions_per_shape": len(lanes),
            "lane_factorization": {"boards": 4, "matched_members": 2,
                "policy_slots": 2,
                "formula": "seat=policy_slot-xor-matched_member"},
            "lanes": lanes,
            "trajectory_actions": "canonical-pass-for-both-engine-seats",
            "policy_input": "native-shape-WireFrame-only",
            "batch_bucketing": "exact-homogeneous-grid-dims",
            "cross_shape_padding_or_reinterpretation": False,
            "payload_member": "frames.npz", "payload_array_count": len(arrays),
            "payload_bytes": archive.stat().st_size,
            "payload_sha256": B.file_sha256(archive),
            "source": source_identity(root), "corpus_output": False,
            "production_ready": False,
        }
        manifest["fixture_sha256"] = B.identity_sha256(manifest)
        with (claim / "manifest.json").open("wb") as handle:
            handle.write(B.canonical_json(manifest) + b"\n")
            handle.flush(); os.fsync(handle.fileno())
        B._fsync_directory(claim)
        os.rename(claim, destination)
        B._fsync_directory(destination.parent)
    except BaseException:
        if claim.exists(): shutil.rmtree(claim)
        raise
    return manifest

def _expected_payload_keys():
    return {*(_array_key(dims, name) for dims in ALL_GRID_DIMS
              for name in _FRAME_FIELDS), *_LANE_FIELDS}

def open_public_fixture(path):
    root = Path(path).resolve()
    if root.is_symlink() or not root.is_dir():
        raise DynamicParentBenchmarkError("unsafe fixture root")
    if {x.name for x in root.iterdir()} != {"frames.npz", "manifest.json"}:
        raise DynamicParentBenchmarkError("fixture entries differ")
    manifest = B._strict_json(root / "manifest.json")
    declared = manifest.get("fixture_sha256")
    body = dict(manifest); body.pop("fixture_sha256", None)
    if (manifest.get("format") != FIXTURE_FORMAT or
            manifest.get("version") != FIXTURE_VERSION or
            declared != B.identity_sha256(body) or
            manifest.get("grid_dims") != [list(x) for x in ALL_GRID_DIMS] or
            manifest.get("shape_order") != "height-major-then-width" or
            manifest.get("policy_input") != "native-shape-WireFrame-only" or
            manifest.get("batch_bucketing") != "exact-homogeneous-grid-dims" or
            manifest.get("cross_shape_padding_or_reinterpretation") is not False or
            manifest.get("corpus_output") is not False or
            manifest.get("production_ready") is not False):
        raise DynamicParentBenchmarkError("fixture identity differs")
    archive = root / "frames.npz"
    if (archive.is_symlink() or not archive.is_file() or
            archive.stat().st_size != manifest.get("payload_bytes") or
            B.file_sha256(archive) != manifest.get("payload_sha256")):
        raise DynamicParentBenchmarkError("fixture payload differs")
    with np.load(archive, allow_pickle=False) as payload:
        if set(payload.files) != _expected_payload_keys():
            raise DynamicParentBenchmarkError("fixture array set differs")
        arrays = {name: np.array(payload[name], copy=True)
                  for name in payload.files}
    turns, lanes = manifest.get("turns"), manifest.get("logical_sessions_per_shape")
    if type(turns) is not int or lanes != LOGICAL_SESSIONS or len(arrays) != manifest.get("payload_array_count"):
        raise DynamicParentBenchmarkError("fixture dimensions/count differ")
    expected_lanes = _lane_records(manifest.get("board_seeds", ()))
    if manifest.get("lanes") != expected_lanes or len(expected_lanes) != lanes:
        raise DynamicParentBenchmarkError("lane records differ")
    for name, expected in (("seat", [x["seat"] for x in expected_lanes]),
            ("build_member", [x["matched_member"] for x in expected_lanes]),
            ("policy_slot", [x["policy_slot"] for x in expected_lanes])):
        if (arrays[name].shape != (lanes,) or arrays[name].dtype != np.dtype("int32") or
                not np.array_equal(arrays[name], expected)):
            raise DynamicParentBenchmarkError(f"lane {name} differs")
    scalar_shape = (turns, lanes)
    expected_turns = np.broadcast_to(np.arange(turns, dtype=np.int32)[:, None], scalar_shape)
    for dims in ALL_GRID_DIMS:
        for name in ("type_grid", "owner_grid", "army_grid"):
            value = arrays[_array_key(dims, name)]
            if value.shape != (turns, lanes, *dims) or value.dtype != np.dtype("int32"):
                raise DynamicParentBenchmarkError(f"{dims} {name} shape differs")
        for name in ("turn", "my_land", "my_army", "opp_land", "opp_army"):
            value = arrays[_array_key(dims, name)]
            if value.shape != scalar_shape or value.dtype != np.dtype("int32") or np.any(value < 0):
                raise DynamicParentBenchmarkError(f"{dims} {name} differs")
            if name == "turn" and not np.array_equal(value, expected_turns):
                raise DynamicParentBenchmarkError("turns differ")
        types, owners, armies = (arrays[_array_key(dims, x)]
            for x in ("type_grid", "owner_grid", "army_grid"))
        if (np.any((types < W.TYPE_FOG) | (types > W.TYPE_STRUCTURE_IN_FOG)) or
                np.any((owners < W.OWNER_NEUTRAL) | (owners > W.OWNER_OPP)) or np.any(armies < 0)):
            raise DynamicParentBenchmarkError("grid value differs")
        hidden = (types == W.TYPE_FOG) | (types == W.TYPE_STRUCTURE_IN_FOG)
        if np.any(armies[hidden] != 0) or np.any(owners[hidden] != W.OWNER_NEUTRAL):
            raise DynamicParentBenchmarkError("hidden state leaked")
    return DynamicPublicReplayFixture(root, manifest, arrays)

@dataclass(frozen=True)
class DynamicBenchmarkConfig:
    platform: str
    target_batch_size: int
    warmup_updates: int
    measured_updates: int
    parity_updates: int
    grid_dims: tuple[tuple[int, int], ...] = ALL_GRID_DIMS
    def __post_init__(self):
        if self.platform not in ("cpu", "gpu"):
            raise ValueError("platform must be cpu or gpu")
        if self.target_batch_size != TARGET_BATCH_SIZE:
            raise ValueError("dynamic gate requires B16")
        for name in ("warmup_updates", "measured_updates", "parity_updates"):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.grid_dims != ALL_GRID_DIMS:
            raise ValueError("all 16 shapes in canonical order required")
    def to_dict(self):
        return {"format": CONFIG_FORMAT, "version": CONFIG_VERSION,
            "platform": self.platform,
            "reference_batch_size": REFERENCE_BATCH_SIZE,
            "target_batch_size": self.target_batch_size,
            "warmup_updates": self.warmup_updates,
            "measured_updates": self.measured_updates,
            "parity_updates": self.parity_updates,
            "grid_dims": [list(x) for x in self.grid_dims],
            "shape_order": "height-major-then-width", "active_depth": 3,
            "compute_dtype": "bfloat16", "selector": "hierarchical-greedy-v1",
            "bucket_transport": "native-shape-only-no-cross-shape-padding",
            "model_canvas": "frozen-actor-internal-21x21",
            "timing_scope": B.BenchmarkConfig(self.platform,
                self.target_batch_size, self.warmup_updates,
                self.measured_updates, self.parity_updates).to_dict()["timing_scope"],
            "production_ready": False, "corpus_output": False}
    @property
    def sha256(self): return B.identity_sha256(self.to_dict())

def fixed_baseline_identity(root):
    path = Path(root).resolve() / FIXED_BASELINE_PATH
    if path.is_symlink() or not path.is_file() or B.file_sha256(path) != FIXED_BASELINE_FILE_SHA256:
        raise DynamicParentBenchmarkError("sealed fixed baseline file differs")
    value = B._strict_json(path)
    body = dict(value); declared = body.pop("comparison_sha256", None)
    rows = value.get("rows")
    if (value.get("format") != B.COMPARISON_FORMAT or
            value.get("version") != B.COMPARISON_VERSION or
            declared != FIXED_BASELINE_SHA256 or declared != B.identity_sha256(body) or
            value.get("all_action_and_carry_parity") is not True or
            value.get("source", {}).get("source_sha256") != FIXED_BASELINE_SOURCE_SHA256 or
            value.get("fixture", {}).get("fixture_sha256") != FIXED_BASELINE_FIXTURE_SHA256 or
            type(rows) is not list or {x.get("key") for x in rows} !=
            {"gpu-b1", "gpu-b2", "gpu-b4", "gpu-b8", "gpu-b16"}):
        raise DynamicParentBenchmarkError("sealed fixed baseline identity differs")
    return {"path": FIXED_BASELINE_PATH,
            "file_sha256": FIXED_BASELINE_FILE_SHA256,
            "comparison_sha256": FIXED_BASELINE_SHA256,
            "source_sha256": FIXED_BASELINE_SOURCE_SHA256,
            "fixture_sha256": FIXED_BASELINE_FIXTURE_SHA256}

def bind_contract(*, config, fixture, root):
    needed = 1 + max(config.parity_updates,
                     config.warmup_updates + config.measured_updates)
    if fixture.turns < needed or fixture.lanes != LOGICAL_SESSIONS:
        raise DynamicParentBenchmarkError("fixture timing/lanes differ")
    if fixture.manifest.get("grid_dims") != [list(x) for x in config.grid_dims]:
        raise DynamicParentBenchmarkError("fixture shape set differs")
    live_source = source_identity(root)
    if fixture.manifest.get("source") != live_source:
        raise DynamicParentBenchmarkError("fixture source differs")
    value = {"format": CONTRACT_FORMAT, "version": CONTRACT_VERSION,
        "config": config.to_dict(), "config_sha256": config.sha256,
        "fixture": {"path": os.fspath(fixture.path),
            "manifest_file_sha256": B.file_sha256(fixture.path / "manifest.json"),
            "fixture_sha256": fixture.sha256,
            "payload_sha256": fixture.manifest["payload_sha256"],
            "turns": fixture.turns,
            "grid_dims": [list(x) for x in config.grid_dims],
            "logical_sessions_per_shape": fixture.lanes,
            "lane_factorization": fixture.manifest["lane_factorization"]},
        "parent": B.parent_identity(root),
        "sealed_fixed_shape_baseline": fixed_baseline_identity(root),
        "source": live_source,
        "requirements": {"all_16_competition_shapes": True,
            "exact_action_parity_b1_vs_b16": True,
            "exact_public_carry_parity_b1_vs_b16": True,
            "fresh_state_per_logical_session": True,
            "group_boundary_physical_slot_reset": True,
            "seat_swap_order_invariant": True,
            "homogeneous_shape_buckets_only": True,
            "cross_shape_padding_or_reinterpretation": False,
            "foreign_gpu_processes_allowed": False,
            "gpu_device_kind": "NVIDIA GeForce RTX 3090",
            "gpu_preallocation": False, "production_generation": False}}
    value["contract_sha256"] = B.identity_sha256(value)
    return value

class CompiledShapeBatch:
    def __init__(self, params, *, batch_size, grid_dims, device,
                 forward_one=None):
        if batch_size not in (REFERENCE_BATCH_SIZE, TARGET_BATCH_SIZE):
            raise ValueError("physical batch must be B1 or B16")
        if grid_dims not in ALL_GRID_DIMS:
            raise ValueError("grid_dims outside sweep")
        self.batch_size, self.grid_dims, self.device = batch_size, grid_dims, device
        if forward_one is None:
            forward_one = lambda item: N.actor_forward(
                params, item, DEFAULT_SPEC, active_depth=3,
                compute_dtype=jnp.bfloat16)
        def infer(frame, memory, history, seats):
            if frame.type_grid.shape[-2:] != grid_dims:
                raise ValueError("compiled bucket shape reinterpreted")
            inputs = jax.vmap(lambda f, m, h, s:
                H.actor_inputs(f, m, h, s, grid_dims))(
                    frame, memory, history, seats)
            outputs = jax.vmap(forward_one)(inputs)
            actions, legal, finite = jax.vmap(B._selector)(outputs, inputs)
            return actions, legal, finite
        def initialize(frame, seats):
            memory, history = M.init_from_frame(frame), H.init_from_frame(frame)
            actions, legal, finite = infer(frame, memory, history, seats)
            return memory, history, actions, legal, finite
        def update(memory, history, frame, seats):
            memory, history = M.update(memory, frame), H.update(history, frame)
            actions, legal, finite = infer(frame, memory, history, seats)
            return memory, history, actions, legal, finite
        self.initialize, self.update = jax.jit(initialize), jax.jit(update)

@dataclass(frozen=True)
class _RunConfig:
    batch_size: int
    warmup_updates: int
    measured_updates: int
    parity_updates: int

def _run_one_batch(*, params, bucket, config, batch_size, device,
                   forward_one):
    rc = _RunConfig(batch_size, config.warmup_updates,
                    config.measured_updates, config.parity_updates)
    compiled = CompiledShapeBatch(params, batch_size=batch_size,
        grid_dims=bucket.grid_dims, device=device, forward_one=forward_one)
    turns = 1 + config.warmup_updates + config.measured_updates
    natural = np.arange(bucket.lanes, dtype=np.int32)
    primary = B._run_order(compiled, bucket, rc, natural, turns=turns,
                           collect_timing=True)
    parity_turns = 1 + config.parity_updates
    reset = B._run_order(compiled, bucket, rc, natural, turns=parity_turns,
                         collect_timing=False)
    swapped = B._run_order(compiled, bucket, rc,
        B._member_swap_order(bucket), turns=parity_turns,
        collect_timing=False)
    prefix = primary["actions"][:parity_turns]
    gates = {"reset_action_equal": np.array_equal(prefix, reset["actions"]),
        "reset_public_carry_equal": primary["parity_carry_sha256"] == reset["carry_sha256"],
        "seat_swap_order_action_equal": np.array_equal(prefix, swapped["actions"]),
        "seat_swap_order_public_carry_equal": primary["parity_carry_sha256"] == swapped["carry_sha256"]}
    illegal = sum(x["illegal_actions"] for x in (primary, reset, swapped))
    nonfinite = sum(x["nonfinite_outputs"] for x in (primary, reset, swapped))
    if not all(gates.values()) or illegal or nonfinite:
        raise DynamicParentBenchmarkError(
            f"{bucket.grid_dims} B{batch_size} reset/health failed")
    measured_turns = primary["turn_seconds"][1 + config.warmup_updates:turns]
    measured_calls = primary["invocation_seconds"][(1 + config.warmup_updates)
        * (bucket.lanes // batch_size):]
    elapsed = sum(measured_turns)
    replies = config.measured_updates * bucket.lanes
    if len(measured_turns) != config.measured_updates or elapsed <= 0:
        raise DynamicParentBenchmarkError("steady timing window differs")
    return {"_actions": primary["actions"],
        "physical_batch_size": batch_size,
        "model_invocations_per_turn": bucket.lanes // batch_size,
        "compile_and_initialize_seconds": primary["turn_seconds"][0],
        "warmup_update_seconds": sum(primary["turn_seconds"][
            1:1 + config.warmup_updates]),
        "steady": {"updates": config.measured_updates,
            "actor_replies": replies, "elapsed_seconds": elapsed,
            "actor_replies_per_second": replies / elapsed,
            "turn_p50_ms": 1000 * B._percentile(measured_turns, 50),
            "turn_p99_ms": 1000 * B._percentile(measured_turns, 99),
            "invocation_p50_ms": 1000 * B._percentile(measured_calls, 50),
            "invocation_p99_ms": 1000 * B._percentile(measured_calls, 99)},
        "parity": {"action_sha256": primary["action_sha256"],
            "final_public_carry_sha256": primary["carry_sha256"],
            "parity_public_carry_sha256": primary["parity_carry_sha256"],
            **gates, "illegal_actions": illegal,
            "nonfinite_outputs": nonfinite}}

def run_dynamic_benchmark(*, params, fixture, config, device,
                          forward_one=None, progress=None):
    rows, action_map, carry_map = [], {}, {}
    ref_elapsed = target_elapsed = 0.0
    ref_replies = target_replies = 0
    for index, dims in enumerate(config.grid_dims):
        bucket = fixture.bucket(dims)
        reference = _run_one_batch(params=params, bucket=bucket,
            config=config, batch_size=REFERENCE_BATCH_SIZE, device=device,
            forward_one=forward_one)
        gc.collect()
        target = _run_one_batch(params=params, bucket=bucket,
            config=config, batch_size=config.target_batch_size, device=device,
            forward_one=forward_one)
        action_equal = np.array_equal(reference["_actions"], target["_actions"])
        carry_equal = (reference["parity"]["final_public_carry_sha256"] ==
            target["parity"]["final_public_carry_sha256"] and
            reference["parity"]["parity_public_carry_sha256"] ==
            target["parity"]["parity_public_carry_sha256"])
        del reference["_actions"], target["_actions"]
        if not action_equal or not carry_equal:
            raise DynamicParentBenchmarkError(f"{dims} B1/B16 parity failed")
        shape = _shape_id(dims)
        action_map[shape] = reference["parity"]["action_sha256"]
        carry_map[shape] = reference["parity"]["final_public_carry_sha256"]
        ref_elapsed += reference["steady"]["elapsed_seconds"]
        target_elapsed += target["steady"]["elapsed_seconds"]
        ref_replies += reference["steady"]["actor_replies"]
        target_replies += target["steady"]["actor_replies"]
        rows.append({"grid_dims": list(dims), "native_grid_shape": list(dims),
            "homogeneous_bucket": True,
            "cross_shape_padding_or_reinterpretation": False,
            "exact_action_parity": True, "exact_public_carry_parity": True,
            "reference": reference, "target": target})
        if progress is not None:
            progress({"shape_index": index + 1, "shape_count": len(config.grid_dims),
                      "grid_dims": list(dims), "exact_parity": True,
                      "target_replies_per_second": target["steady"]["actor_replies_per_second"]})
    if len(rows) != len(ALL_GRID_DIMS):
        raise DynamicParentBenchmarkError("shape sweep incomplete")
    ref_rate, target_rate = ref_replies / ref_elapsed, target_replies / target_elapsed
    return {"shape_count": len(rows), "shape_rows": rows,
        "aggregate": {"reference_actor_replies": ref_replies,
            "reference_elapsed_seconds": ref_elapsed,
            "reference_actor_replies_per_second": ref_rate,
            "target_actor_replies": target_replies,
            "target_elapsed_seconds": target_elapsed,
            "target_actor_replies_per_second": target_rate,
            "target_speedup_vs_reference": target_rate / ref_rate,
            "worst_target_turn_p99_ms": max(
                x["target"]["steady"]["turn_p99_ms"] for x in rows),
            "all_action_and_carry_parity": True,
            "illegal_actions": 0, "nonfinite_outputs": 0,
            "action_map_sha256": B.identity_sha256(action_map),
            "carry_map_sha256": B.identity_sha256(carry_map)},
        "process_peak_rss_bytes": int(resource.getrusage(
            resource.RUSAGE_SELF).ru_maxrss) * 1024,
        "production_generation_performed": False}

def bind_report(*, contract, runtime, parent, benchmark, gpu_memory):
    value = {"format": REPORT_FORMAT, "version": REPORT_VERSION,
        "contract": dict(contract), "runtime": dict(runtime),
        "parent_state": dict(parent), "benchmark": dict(benchmark),
        "gpu_memory": None if gpu_memory is None else dict(gpu_memory),
        "production_ready": False, "production_generation_performed": False}
    value["report_sha256"] = B.identity_sha256(value)
    return value

def validate_report(value):
    if type(value) is not dict:
        raise DynamicParentBenchmarkError("report must be an object")
    body = dict(value); declared = body.pop("report_sha256", None)
    benchmark = value.get("benchmark")
    contract = value.get("contract")
    contract = contract if type(contract) is dict else {}
    contract_body = dict(contract)
    contract_declared = contract_body.pop("contract_sha256", None)
    config = contract.get("config")
    rows = benchmark.get("shape_rows") if type(benchmark) is dict else None
    rows_valid = (type(rows) is list and len(rows) == len(ALL_GRID_DIMS) and
        [row.get("grid_dims") for row in rows] == [list(d) for d in ALL_GRID_DIMS] and
        all(row.get("native_grid_shape") == row.get("grid_dims") and
            row.get("homogeneous_bucket") is True and
            row.get("cross_shape_padding_or_reinterpretation") is False and
            row.get("exact_action_parity") is True and
            row.get("exact_public_carry_parity") is True and
            all(run.get("parity", {}).get("illegal_actions") == 0 and
                run.get("parity", {}).get("nonfinite_outputs") == 0 and
                run.get("parity", {}).get("reset_action_equal") is True and
                run.get("parity", {}).get("reset_public_carry_equal") is True and
                run.get("parity", {}).get("seat_swap_order_action_equal") is True and
                run.get("parity", {}).get("seat_swap_order_public_carry_equal") is True
                for run in (row.get("reference", {}), row.get("target", {})))
            for row in rows))
    if (value.get("format") != REPORT_FORMAT or
            value.get("version") != REPORT_VERSION or
            declared != B.identity_sha256(body) or
            contract.get("format") != CONTRACT_FORMAT or
            contract.get("version") != CONTRACT_VERSION or
            contract_declared != B.identity_sha256(contract_body) or
            type(config) is not dict or
            contract.get("config_sha256") != B.identity_sha256(config) or
            config.get("grid_dims") != [list(x) for x in ALL_GRID_DIMS] or
            config.get("reference_batch_size") != REFERENCE_BATCH_SIZE or
            config.get("target_batch_size") != TARGET_BATCH_SIZE or
            value.get("production_ready") is not False or
            value.get("production_generation_performed") is not False or
            type(benchmark) is not dict or
            benchmark.get("shape_count") != len(ALL_GRID_DIMS) or
            not rows_valid or
            benchmark.get("aggregate", {}).get("all_action_and_carry_parity") is not True or
            benchmark.get("aggregate", {}).get("illegal_actions") != 0 or
            benchmark.get("aggregate", {}).get("nonfinite_outputs") != 0):
        raise DynamicParentBenchmarkError("report identity/health differs")
    return value

__all__ = ["ALL_GRID_DIMS", "CompiledShapeBatch", "DEFAULT_BOARD_SEEDS",
    "DynamicBenchmarkConfig", "DynamicParentBenchmarkError",
    "DynamicPublicReplayFixture", "LOGICAL_SESSIONS", "REFERENCE_BATCH_SIZE",
    "ShapeReplayBucket", "TARGET_BATCH_SIZE", "bind_contract", "bind_report",
    "fixed_baseline_identity", "open_public_fixture", "prepare_public_fixture",
    "run_dynamic_benchmark", "source_identity", "validate_report"]
