"""Public-wire replay reconstruction and a sharded Run4 BC feature cache.

The compact replay archive contains omniscient engine states because that is
what the public replay service publishes.  This module has one deliberately
narrow privilege boundary: an omniscient state may be materialised only long
enough to call ``game.get_observation``.  Memory, temporal history, masks and
actor features are then advanced from the resulting wire frame exactly as in
the live Run4 collector.

Cached examples contain actor inputs, an expert action, and offline metadata;
they never contain owners, armies, generals, or any other hidden engine state.
"""
from __future__ import annotations

import hashlib
import functools
import contextlib
import errno
import fcntl
import json
import math
import os
import re
import stat
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

import jax
import jax.numpy as jnp
import numpy as np

from generals.core import game
from training import features as F
from training import memory as M
from training import policy as P
from training import symmetry as S
from training import wire as W
from training.run4 import history as H
from training.run4.config import Run4ModelConfig


COMPACT_VERSION = 1
SPLIT_FORMAT = "generals-bots.atlas-bc-split"
CACHE_FORMAT = "generals-bots.run4-bc-cache"
CACHE_VERSION = 2
CACHE_PROGRESS_FORMAT = "generals-bots.run4-bc-cache-progress"
CACHE_PROGRESS_VERSION = 2
CACHE_LOCK_MEMBER = ".build.lock"
PHASE_BOUNDS = ((0, 50), (50, 200), (200, 500), (500, 800), (800, 1200))
TRAINABLE_SPLITS = frozenset(("train", "development"))


class ReplayFormatError(ValueError):
    """Replay, split, or cache data violated its authenticated contract."""


@contextlib.contextmanager
def _cache_build_lock(destination: Path):
    """Hold one process-exclusive lock for a cache build or resume.

    ``flock`` locks belong to the open descriptor, so a hard-killed builder
    cannot strand the lock. The inert lock member remains in the directory and
    is the only non-artifact name admitted by cache construction.
    """

    destination.mkdir(parents=True, exist_ok=True)
    lock_path = destination / CACHE_LOCK_MEMBER
    flags = os.O_RDWR | os.O_CREAT
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    try:
        descriptor = os.open(lock_path, flags, 0o600)
    except OSError as error:
        raise ReplayFormatError("BC cache build lock is not a regular file") from error
    try:
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            raise ReplayFormatError("BC cache build lock is not a regular file")
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            if error.errno in (errno.EACCES, errno.EAGAIN):
                raise ReplayFormatError(
                    "another process already owns the BC cache build lock"
                ) from error
            raise
        yield
    finally:
        os.close(descriptor)


def _discard_uncommitted_shard_temporaries(
    destination: Path, next_member: str
) -> tuple[str, ...]:
    """Remove only mkstemp residues for the next uncommitted shard."""

    pattern = re.compile(
        rf"\.{re.escape(next_member)}\.[a-z0-9_]{{8}}\.npz\Z"
    )
    removed = []
    for item in destination.iterdir():
        if pattern.fullmatch(item.name) is None:
            continue
        # Unlink removes the directory entry and never follows a possible
        # symlink. This exact name cannot be a committed cache artifact.
        item.unlink()
        removed.append(item.name)
    return tuple(sorted(removed))


def validate_phase_sampling(value: Any) -> dict[str, Any]:
    """Validate and canonicalize the split's preregistered phase exposure."""

    if type(value) is not dict:
        raise ReplayFormatError("BC split has no phase-sampling contract")
    repeats = value.get("max_example_repeats_per_epoch")
    phases = value.get("phases")
    if type(repeats) is not int or repeats <= 0:
        raise ReplayFormatError("BC phase repeat cap must be a positive integer")
    if type(phases) is not list or len(phases) != len(PHASE_BOUNDS):
        raise ReplayFormatError("BC phase-sampling contract must contain five phases")
    canonical = []
    total = 0.0
    for index, (item, bounds) in enumerate(zip(phases, PHASE_BOUNDS, strict=True)):
        if type(item) is not dict:
            raise ReplayFormatError("BC phase-sampling entry must be an object")
        start, stop = bounds
        exposure = item.get("exposure")
        if (item.get("start") != start or item.get("stop") != stop
                or type(item.get("name")) is not str
                or type(exposure) not in (int, float)
                or not math.isfinite(exposure) or exposure <= 0):
            raise ReplayFormatError(f"BC phase-sampling entry {index} is invalid")
        total += float(exposure)
        canonical.append({"name": item["name"], "start": start, "stop": stop,
                          "exposure": float(exposure)})
    if not math.isclose(total, 1.0, rel_tol=0.0, abs_tol=1.0e-9):
        raise ReplayFormatError("BC phase exposures must sum to one")
    return {"max_example_repeats_per_epoch": repeats, "phases": canonical}


def file_sha256(path: str | os.PathLike) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_json(value: Any) -> bytes:
    return json.dumps(
        value, allow_nan=False, ensure_ascii=True, separators=(",", ":"), sort_keys=True
    ).encode("utf-8")


def phase_for_tick(tick: int) -> int:
    if type(tick) is not int or tick < 0 or tick >= 1200:
        raise ValueError("tick must be an integer in 0..1199")
    for index, (start, stop) in enumerate(PHASE_BOUNDS):
        if start <= tick < stop:
            return index
    raise AssertionError("unreachable phase")


def load_split_manifest(
    path: str | os.PathLike, *, extra_excluded_boards: Sequence[str] = ()
) -> dict[str, Any]:
    """Load the Atlas split manifest and prove canonical-board isolation."""

    source = Path(path)
    try:
        value = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ReplayFormatError("BC split manifest is not readable JSON") from error
    if type(value) is not dict or value.get("format") != SPLIT_FORMAT:
        raise ReplayFormatError("BC split manifest format mismatch")
    declared = value.get("payload_sha256")
    unhashed = dict(value)
    unhashed.pop("payload_sha256", None)
    actual = hashlib.sha256(_canonical_json(unhashed)).hexdigest()
    if declared != actual:
        raise ReplayFormatError("BC split manifest payload digest mismatch")
    value["_phase_sampling"] = validate_phase_sampling(value.get("phase_sampling"))
    records = value.get("records")
    if type(records) is not list or not records:
        raise ReplayFormatError("BC split manifest has no records")

    boards: dict[str, set[str]] = {}
    record_ids: set[str] = set()
    for record in records:
        if type(record) is not dict:
            raise ReplayFormatError("BC split record is not an object")
        split = record.get("split")
        board = record.get("canonical_initial_board_sha256")
        record_id = record.get("record_id")
        if type(split) is not str or type(board) is not str or len(board) != 64:
            raise ReplayFormatError("BC split record identity is invalid")
        if type(record_id) is not str or record_id in record_ids:
            raise ReplayFormatError("BC split record ids must be unique")
        record_ids.add(record_id)
        boards.setdefault(split, set()).add(board)
    split_names = sorted(boards)
    for left_index, left in enumerate(split_names):
        for right in split_names[left_index + 1 :]:
            overlap = boards[left] & boards[right]
            if overlap:
                raise ReplayFormatError(
                    f"canonical boards overlap across {left}/{right}: {sorted(overlap)[:3]}"
                )
    excluded = set(extra_excluded_boards)
    if any(type(item) is not str or len(item) != 64 for item in excluded):
        raise TypeError("excluded board digests must be 64-character strings")
    overlap = set().union(*boards.values()) & excluded
    if overlap:
        raise ReplayFormatError(
            "split manifest overlaps an excluded DAgger/arena board: "
            f"{sorted(overlap)[0]}"
        )
    ratings_contract = value.get("ratings")
    if type(ratings_contract) is not dict:
        raise ReplayFormatError("BC split manifest has no ratings attestation")
    ratings_path_value = ratings_contract.get("path")
    ratings_sha256 = ratings_contract.get("sha256")
    if type(ratings_path_value) is not str or type(ratings_sha256) is not str:
        raise ReplayFormatError("BC split ratings attestation is invalid")
    ratings_path = Path(ratings_path_value)
    if not ratings_path.is_absolute():
        ratings_path = source.parent / ratings_path
    try:
        actual_ratings_sha256 = file_sha256(ratings_path)
        ratings_payload = json.loads(ratings_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ReplayFormatError("BC ratings source is unreadable") from error
    if actual_ratings_sha256 != ratings_sha256:
        raise ReplayFormatError("BC ratings source digest mismatch")
    elo = ratings_payload.get("elo") if type(ratings_payload) is dict else None
    if type(elo) is not dict or any(
        type(player) is not str
        or type(rating) not in (int, float)
        or not np.isfinite(rating)
        for player, rating in (elo.items() if type(elo) is dict else ())
    ):
        raise ReplayFormatError("BC ratings source has an invalid Elo mapping")
    value["_file_sha256"] = file_sha256(source)
    value["_ratings_path"] = os.fspath(ratings_path.resolve())
    value["_ratings"] = {player: float(rating) for player, rating in elo.items()}
    return value


def opening_quality_for_record(
    record: Mapping[str, Any], compact: Mapping[str, Any], ratings: Mapping[str, float]
) -> dict[str, Any]:
    """Return privileged training-only quality metadata for one trajectory.

    These values are deliberately kept out of encoded shards and actor inputs.
    A game without a state at tick 50, or a demonstrator absent from the bound
    ratings file, remains eligible only for the ordinary opening stratum.
    """

    seat = int(record["seat"])
    height, width = int(compact["height"]), int(compact["width"])
    demonstrator = record.get("demonstrator")
    elo = ratings.get(demonstrator) if type(demonstrator) is str else None
    # Tick 50 must be a nonterminal rehearsal checkpoint; trajectories ending
    # on or before it do not provide a meaningful continuation-quality label.
    available = len(compact["armies"]) > 51
    land = army = None
    if available:
        owned = np.asarray(compact["owners"])[50] == seat
        land = int(np.count_nonzero(owned))
        army = int(np.asarray(compact["armies"])[50][owned].sum(dtype=np.int64))
    return {
        "reference_tick": 50,
        "available": bool(available),
        "land": land,
        "army": army,
        "height": height,
        "width": width,
        "demonstrator_elo": elo,
        "strong": False,
    }


def _opening_quality_contract(
    manifest: Mapping[str, Any], *, land_quantile: float, army_quantile: float,
    min_demonstrator_elo: float,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Derive fixed thresholds exclusively from authenticated train records."""

    train_records = [record for record in manifest["records"] if record["split"] == "train"]
    if not train_records:
        raise ReplayFormatError("opening-quality thresholds require train records")
    metadata: dict[str, dict[str, Any]] = {}
    for record in train_records:
        compact_path = Path(record["compact_path"])
        if file_sha256(compact_path) != record["compact_sha256"]:
            raise ReplayFormatError(f"compact digest mismatch for {compact_path}")
        metadata[record["record_id"]] = opening_quality_for_record(
            record, load_compact(compact_path), manifest["_ratings"]
        )
    available = [item for item in metadata.values() if item["available"]]
    land_threshold = (
        int(np.quantile([item["land"] for item in available], land_quantile, method="higher"))
        if available else None
    )
    army_threshold = (
        int(np.quantile([item["army"] for item in available], army_quantile, method="higher"))
        if available else None
    )
    strong = 0
    for item in metadata.values():
        item["strong"] = bool(
            item["available"]
            and item["demonstrator_elo"] is not None
            and land_threshold is not None
            and army_threshold is not None
            and item["land"] >= land_threshold
            and item["army"] >= army_threshold
            and item["demonstrator_elo"] >= min_demonstrator_elo
        )
        strong += int(item["strong"])
    contract = {
        "version": 1,
        "reference_tick": 50,
        "threshold_source_split": "train",
        "quantile_method": "higher",
        "land_quantile": land_quantile,
        "army_quantile": army_quantile,
        "min_demonstrator_elo": min_demonstrator_elo,
        "realized_land_threshold": land_threshold,
        "realized_army_threshold": army_threshold,
        "train_records": len(train_records),
        "train_available": len(available),
        "train_strong": strong,
        "missing_or_short_fallback": "ordinary",
        "actor_input_fields": [],
    }
    return contract, metadata


def load_compact(path: str | os.PathLike) -> dict[str, Any]:
    """Load one historical compact game without allowing pickle objects."""

    try:
        with np.load(path, allow_pickle=False) as handle:
            if "meta" not in handle.files:
                raise ReplayFormatError("compact game is missing metadata")
            meta = json.loads(handle["meta"].tobytes().decode("utf-8"))
            compact = {key: handle[key] for key in handle.files if key != "meta"}
    except (OSError, ValueError, UnicodeDecodeError, json.JSONDecodeError) as error:
        if isinstance(error, ReplayFormatError):
            raise
        raise ReplayFormatError("compact game is unreadable") from error
    compact.update(meta)
    if compact.get("version") != COMPACT_VERSION:
        raise ReplayFormatError("compact game version mismatch")
    required = {
        "height", "width", "players", "winner", "armies", "owners",
        "mountains", "generals", "castle_builds", "actions", "labelled",
    }
    if not required <= set(compact):
        raise ReplayFormatError(
            f"compact game fields missing: {sorted(required - set(compact))}"
        )
    ticks = len(compact["armies"])
    height, width = int(compact["height"]), int(compact["width"])
    if compact["armies"].shape != (ticks, height, width):
        raise ReplayFormatError("compact army history shape mismatch")
    if compact["owners"].shape != (ticks, height, width):
        raise ReplayFormatError("compact owner history shape mismatch")
    if compact["actions"].shape != (ticks, 2, P.ACTION_SIZE):
        raise ReplayFormatError("compact action history shape mismatch")
    if compact["labelled"].shape != (ticks, 2):
        raise ReplayFormatError("compact label mask shape mismatch")
    return compact


def castles_at(compact: Mapping[str, Any], tick: int) -> np.ndarray:
    mask = np.zeros((int(compact["height"]), int(compact["width"])), bool)
    for built_at, _, row, col, _ in np.asarray(compact["castle_builds"]).reshape(-1, 5):
        if int(built_at) < tick:
            mask[int(row), int(col)] = True
    return mask


def game_state(compact: Mapping[str, Any], tick: int):
    """Materialise the privileged state used only to request a public view."""

    height, width = int(compact["height"]), int(compact["width"])
    armies = np.asarray(compact["armies"][tick], np.int32)
    owners = np.asarray(compact["owners"][tick], np.int8)
    mountains = np.asarray(compact["mountains"], bool)
    generals = np.asarray(compact["generals"], np.int32)
    general_mask = np.zeros((height, width), bool)
    for row, col in generals:
        general_mask[int(row), int(col)] = True
    terminal = tick == len(compact["armies"]) - 1
    return game.GameState(
        armies=jnp.asarray(armies),
        ownership=jnp.asarray(np.stack((owners == 0, owners == 1))),
        ownership_neutral=jnp.asarray((owners == -1) & ~mountains),
        generals=jnp.asarray(general_mask),
        castles=jnp.asarray(castles_at(compact, tick)),
        mountains=jnp.asarray(mountains),
        passable=jnp.asarray(~mountains),
        general_positions=jnp.asarray(generals),
        grid_dims=jnp.asarray((height, width), jnp.int32),
        time=jnp.int32(tick),
        winner=jnp.int32(compact["winner"] if terminal else -1),
        pool_idx=jnp.int32(0),
    )


def _label_is_legal(inputs: H.Run4ActorInputs, action: np.ndarray) -> bool:
    kind, row, col, direction, split = (int(item) for item in action)
    if kind == P.ENGINE_KIND_PASS:
        return True
    if not (0 <= row < 21 and 0 <= col < 21):
        return False
    if kind == P.ENGINE_KIND_MOVE:
        return (
            0 <= direction < P.NUM_DIRECTIONS
            and split in (0, 1)
            and bool(np.asarray(inputs.move_mask8)[direction + 4 * split, row, col])
        )
    if kind == P.ENGINE_KIND_BUILD:
        return bool(np.asarray(inputs.build_mask)[row, col])
    return False


@functools.lru_cache(maxsize=8)
def _public_feature_functions(config: Run4ModelConfig):
    """Compile the live public transition once for each model/board shape."""

    import jax

    @jax.jit
    def first(state, seat, dims):
        frame = W.encode_wire(game.get_observation(state, seat))
        memory = M.init_from_frame(frame)
        history = H.init_from_frame(frame, config)
        inputs = H.actor_inputs(frame, memory, history, seat, dims, config)
        return inputs, memory, history

    @jax.jit
    def step(state, memory, history, seat, dims):
        frame = W.encode_wire(game.get_observation(state, seat))
        memory = M.update(memory, frame)
        history = H.update(history, frame)
        inputs = H.actor_inputs(frame, memory, history, seat, dims, config)
        return inputs, memory, history

    return first, step


def iter_public_samples(
    compact: Mapping[str, Any],
    seat: int,
    *,
    config: Run4ModelConfig,
    ticks: Sequence[int] | None = None,
    symmetry: int = 0,
) -> Iterator[tuple[H.Run4ActorInputs, jnp.ndarray, int, int]]:
    """Yield sequential ``(inputs, action, tick, outcome)`` public examples."""

    if seat not in (0, 1):
        raise ValueError("seat must be zero or one")
    if not isinstance(config, Run4ModelConfig):
        raise TypeError("config must be Run4ModelConfig")
    if symmetry not in range(S.NUM_SYMS):
        raise ValueError("symmetry must lie in 0..7")
    wanted = None if ticks is None else {int(tick) for tick in ticks}
    if wanted is not None and any(tick < 0 for tick in wanted):
        raise ValueError("wanted ticks must be nonnegative")
    total = len(compact["armies"])
    stop = total - 1 if wanted is None else (min(total - 1, max(wanted) + 1) if wanted else 0)
    dims = jnp.asarray((int(compact["height"]), int(compact["width"])), jnp.int32)
    memory = history = None
    first, step = _public_feature_functions(config)
    labelled = np.asarray(compact["labelled"], bool)
    actions = np.asarray(compact["actions"], np.int32)
    winner = int(compact["winner"])
    outcome = 0 if winner not in (0, 1) else (1 if winner == seat else -1)

    for tick in range(stop):
        # Privileged values end at this call. Every persistent quantity below
        # is updated solely from the perspective-baked public wire frame.
        if memory is None:
            inputs, memory, history = first(
                game_state(compact, tick), jnp.int32(seat), dims
            )
        else:
            inputs, memory, history = step(
                game_state(compact, tick), memory, history, jnp.int32(seat), dims
            )
        if wanted is not None and tick not in wanted:
            continue
        if not labelled[tick, seat]:
            continue
        action = jnp.asarray(actions[tick, seat], jnp.int32)
        if symmetry:
            inputs = H.transform_actor_inputs(inputs, symmetry)
            action = S.transform_action(action, symmetry, 21, 21)
        if not _label_is_legal(inputs, np.asarray(action)):
            raise ReplayFormatError(
                f"expert label is illegal under public masks at tick {tick}, seat {seat}"
            )
        yield inputs, action, tick, outcome


def _pack(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, bool)
    return np.packbits(values.reshape(values.shape[0], -1), axis=-1, bitorder="little")


def _unpack(values: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    count = int(np.prod(shape))
    flat = np.unpackbits(values, axis=-1, count=count, bitorder="little")
    return flat.reshape((values.shape[0],) + shape).astype(bool)


def encode_shard(samples: Sequence[tuple[H.Run4ActorInputs, Any, int, int, int]]) -> dict[str, np.ndarray]:
    """Encode canonical samples; the final tuple field is manifest record index."""

    if not samples:
        raise ValueError("cannot encode an empty BC shard")
    inputs = [item[0] for item in samples]
    return {
        "planes": np.stack([np.asarray(item.planes, np.float16) for item in inputs]),
        "scalars": np.stack([np.asarray(item.scalars, np.float16) for item in inputs]),
        "temporal": np.stack([np.asarray(item.temporal, np.float16) for item in inputs]),
        "temporal_valid": _pack(np.stack([np.asarray(item.temporal_valid) for item in inputs])),
        "move_mask8": _pack(np.stack([np.asarray(item.move_mask8) for item in inputs])),
        "build_mask": _pack(np.stack([np.asarray(item.build_mask) for item in inputs])),
        "active": _pack(np.stack([np.asarray(item.active) for item in inputs])),
        "actions": np.stack([np.asarray(item[1], np.int16) for item in samples]),
        "ticks": np.asarray([item[2] for item in samples], np.uint16),
        "phase": np.asarray([phase_for_tick(int(item[2])) for item in samples], np.uint8),
        "outcomes": np.asarray([item[3] for item in samples], np.int8),
        "record_indices": np.asarray([item[4] for item in samples], np.uint32),
    }


def decode_shard_host(
    payload: Mapping[str, np.ndarray], config: Run4ModelConfig
) -> dict[str, Any]:
    """Decode one authenticated shard into host NumPy storage."""

    count = int(np.asarray(payload["actions"]).shape[0])
    expected = {
        "planes", "scalars", "temporal", "temporal_valid", "move_mask8",
        "build_mask", "active", "actions", "ticks", "phase", "outcomes",
        "record_indices",
    }
    if set(payload) != expected:
        raise ReplayFormatError("BC cache shard fields mismatch")
    planes = np.asarray(payload["planes"])
    if planes.shape != (count, H.num_input_planes(config), 21, 21):
        raise ReplayFormatError("BC cache plane shape mismatch")
    result = {
        "inputs": H.Run4ActorInputs(
            planes=np.asarray(planes, np.float32),
            scalars=np.asarray(payload["scalars"], np.float32),
            temporal=np.asarray(payload["temporal"], np.float32),
            temporal_valid=_unpack(payload["temporal_valid"], (config.temporal_window,)),
            move_mask8=_unpack(payload["move_mask8"], (8, 21, 21)),
            build_mask=_unpack(payload["build_mask"], (21, 21)),
            active=_unpack(payload["active"], (21, 21)),
        ),
        "actions": np.asarray(payload["actions"], np.int32),
        "ticks": np.asarray(payload["ticks"], np.int32),
        "phase": np.asarray(payload["phase"], np.int32),
        "outcomes": np.asarray(payload["outcomes"], np.float32),
        "record_indices": np.asarray(payload["record_indices"], np.int64),
    }
    return result


def decode_shard(payload: Mapping[str, np.ndarray], config: Run4ModelConfig) -> dict[str, Any]:
    """Decode one shard to accelerator-compatible JAX arrays."""

    host = decode_shard_host(payload, config)
    return {
        "inputs": jax.tree.map(jnp.asarray, host["inputs"]),
        "actions": jnp.asarray(host["actions"]),
        "ticks": host["ticks"],
        "phase": host["phase"],
        "outcomes": jnp.asarray(host["outcomes"]),
        "record_indices": host["record_indices"],
    }


def atomic_save_npz(path: Path, payload: Mapping[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".npz")
    os.close(descriptor)
    try:
        np.savez_compressed(temporary, **payload)
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def atomic_save_json(path: Path, value: Mapping[str, Any]) -> None:
    """Durably replace strict JSON in the destination directory."""

    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.", suffix=".json"
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(value, handle, allow_nan=False, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def _write_progress(path: Path, value: Mapping[str, Any]) -> dict[str, Any]:
    payload = dict(value)
    payload.pop("payload_sha256", None)
    payload["payload_sha256"] = hashlib.sha256(_canonical_json(payload)).hexdigest()
    atomic_save_json(path, payload)
    return payload


def _load_progress(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ReplayFormatError("BC cache progress is unreadable") from error
    if (
        type(value) is not dict
        or value.get("format") != CACHE_PROGRESS_FORMAT
        or value.get("version") != CACHE_PROGRESS_VERSION
    ):
        raise ReplayFormatError("BC cache progress format/version mismatch")
    declared = value.get("payload_sha256")
    unhashed = dict(value)
    unhashed.pop("payload_sha256", None)
    if hashlib.sha256(_canonical_json(unhashed)).hexdigest() != declared:
        raise ReplayFormatError("BC cache progress digest mismatch")
    return value


@dataclass(frozen=True)
class CacheBuildResult:
    manifest_path: Path
    manifest_sha256: str
    samples: int
    shards: int


def _build_cache_locked(
    split_manifest_path: str | os.PathLike,
    output_dir: str | os.PathLike,
    *,
    split: str = "train",
    config: Run4ModelConfig,
    shard_size: int = 2048,
    limit_records: int | None = None,
    limit_samples: int | None = None,
    extra_excluded_boards: Sequence[str] = (),
    opening_land_quantile: float = 0.50,
    opening_army_quantile: float = 0.50,
    opening_min_demonstrator_elo: float = 2000.0,
    resume: bool = False,
) -> CacheBuildResult:
    """Build an authenticated public feature cache with exact shard resume.

    Progress advances only after a complete shard is durably installed. A
    crash may leave the next uncommitted shard name behind; resume atomically
    overwrites that one name after deterministically reconstructing it from
    the last committed record/tick cursor.
    """

    if split not in TRAINABLE_SPLITS:
        raise ValueError("cache building is restricted to train/development splits")
    if type(shard_size) is not int or shard_size <= 0:
        raise ValueError("shard_size must be positive")
    if type(resume) is not bool:
        raise TypeError("resume must be bool")
    if limit_samples is not None and (
        type(limit_samples) is not int or limit_samples <= 0
    ):
        raise ValueError("limit_samples must be positive")
    for name, value in (
        ("opening_land_quantile", opening_land_quantile),
        ("opening_army_quantile", opening_army_quantile),
    ):
        if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"{name} must be finite and in [0,1]")
    if (
        type(opening_min_demonstrator_elo) not in (int, float)
        or not math.isfinite(opening_min_demonstrator_elo)
    ):
        raise ValueError("opening_min_demonstrator_elo must be finite")
    manifest = load_split_manifest(
        split_manifest_path, extra_excluded_boards=extra_excluded_boards
    )
    records = [record for record in manifest["records"] if record["split"] == split]
    if limit_records is not None:
        if type(limit_records) is not int or limit_records <= 0:
            raise ValueError("limit_records must be positive")
        records = records[:limit_records]
    if not records:
        raise ReplayFormatError(f"split {split!r} contains no records")
    quality_contract, quality_by_record = _opening_quality_contract(
        manifest,
        land_quantile=float(opening_land_quantile),
        army_quantile=float(opening_army_quantile),
        min_demonstrator_elo=float(opening_min_demonstrator_elo),
    )
    # Development (and any future train subset) is classified using the exact
    # thresholds above; it never contributes to their estimation.
    for record in records:
        if record["record_id"] in quality_by_record:
            continue
        compact_path = Path(record["compact_path"])
        if file_sha256(compact_path) != record["compact_sha256"]:
            raise ReplayFormatError(f"compact digest mismatch for {compact_path}")
        item = opening_quality_for_record(
            record, load_compact(compact_path), manifest["_ratings"]
        )
        land_threshold = quality_contract["realized_land_threshold"]
        army_threshold = quality_contract["realized_army_threshold"]
        item["strong"] = bool(
            item["available"]
            and item["demonstrator_elo"] is not None
            and land_threshold is not None
            and army_threshold is not None
            and item["land"] >= land_threshold
            and item["army"] >= army_threshold
            and item["demonstrator_elo"] >= opening_min_demonstrator_elo
        )
        quality_by_record[record["record_id"]] = item

    destination = Path(output_dir)
    model_contract = {
        "board_size": config.board_size,
        "history_size": config.history_size,
        "temporal_window": config.temporal_window,
        "input_planes": H.num_input_planes(config),
    }
    source_contract = {
        "manifest_path": os.fspath(Path(split_manifest_path).resolve()),
        "manifest_file_sha256": manifest["_file_sha256"],
        "manifest_payload_sha256": manifest["payload_sha256"],
        "ratings_path": manifest["_ratings_path"],
        "ratings_file_sha256": manifest["ratings"]["sha256"],
    }
    record_contract = [
        {
            "record_id": record["record_id"],
            "compact_sha256": record["compact_sha256"],
            "seat": int(record["seat"]),
        }
        for record in records
    ]
    build_contract = {
        "split": split,
        "model": model_contract,
        "source": source_contract,
        "records_sha256": hashlib.sha256(
            _canonical_json(record_contract)
        ).hexdigest(),
        "record_count": len(records),
        "shard_size": shard_size,
        "limit_records": limit_records,
        "limit_samples": limit_samples,
        "excluded_boards_sha256": hashlib.sha256(
            _canonical_json(sorted(extra_excluded_boards))
        ).hexdigest(),
        "opening_quality": quality_contract,
        "phase_sampling": manifest["_phase_sampling"],
    }
    manifest_path = destination / "manifest.json"
    if manifest_path.exists():
        if not resume:
            raise ValueError("cache output already contains a completed manifest")
        completed = load_cache_manifest(manifest_path, require_split=split)
        if completed.get("build_contract") != build_contract:
            raise ReplayFormatError("completed BC cache build contract mismatch")
        return CacheBuildResult(
            manifest_path,
            completed["_file_sha256"],
            int(completed["samples"]),
            len(completed["shards"]),
        )

    progress_path = destination / "progress.json"
    if progress_path.exists():
        if not resume:
            raise ValueError("cache output contains progress; pass resume=True")
        progress = _load_progress(progress_path)
        if progress.get("build_contract") != build_contract:
            raise ReplayFormatError("BC cache resume build contract mismatch")
    else:
        existing = [
            item for item in destination.iterdir()
            if item.name != CACHE_LOCK_MEMBER
        ]
        if existing:
            raise ValueError("cache output is nonempty but has no authenticated progress")
        progress = _write_progress(
            progress_path,
            {
                "format": CACHE_PROGRESS_FORMAT,
                "version": CACHE_PROGRESS_VERSION,
                "build_contract": build_contract,
                "next_record": 0,
                "next_tick": 0,
                "samples": 0,
                "shards": [],
            },
        )

    buffer: list[tuple[H.Run4ActorInputs, Any, int, int, int]] = []
    shard_records = list(progress.get("shards", ()))
    emitted = int(progress.get("samples", -1))
    next_record = int(progress.get("next_record", -1))
    next_tick = int(progress.get("next_tick", -1))
    if not 0 <= next_record <= len(records) or next_tick < 0 or emitted < 0:
        raise ReplayFormatError("BC cache progress cursor is invalid")
    if sum(int(shard.get("samples", -1)) for shard in shard_records) != emitted:
        raise ReplayFormatError("BC cache progress sample ledger mismatch")
    for index, shard in enumerate(shard_records):
        if shard.get("member") != f"shard-{index:05d}.npz":
            raise ReplayFormatError("BC cache progress shard order mismatch")
        if file_sha256(destination / shard["member"]) != shard.get("sha256"):
            raise ReplayFormatError("BC cache progress shard digest mismatch")
    recorded_names = {shard["member"] for shard in shard_records}
    # One uncommitted shard can remain if the process died after atomic shard
    # install and before atomic progress install. It is safe to reconstruct.
    next_member = f"shard-{len(shard_records):05d}.npz"
    _discard_uncommitted_shard_temporaries(destination, next_member)
    allowed_names = {
        CACHE_LOCK_MEMBER,
        progress_path.name,
        *recorded_names,
        next_member,
    }
    extras = {item.name for item in destination.iterdir()} - allowed_names
    if extras:
        raise ReplayFormatError(
            f"BC cache directory contains untracked files: {sorted(extras)}"
        )

    def flush(cursor_record: int, cursor_tick: int) -> None:
        nonlocal buffer, progress
        if not buffer:
            return
        index = len(shard_records)
        shard_path = destination / f"shard-{index:05d}.npz"
        encoded = encode_shard(buffer)
        atomic_save_npz(shard_path, encoded)
        shard_records.append(
            {
                "member": shard_path.name,
                "samples": len(buffer),
                "sha256": file_sha256(shard_path),
                "phase_counts": [int(np.count_nonzero(encoded["phase"] == phase)) for phase in range(5)],
                "outcome_counts": [int(np.count_nonzero(encoded["outcomes"] == value)) for value in (-1, 0, 1)],
                "opening_quality_counts": {
                    "strong": int(sum(
                        int(encoded["ticks"][row]) < 50
                        and quality_by_record[records[int(record_index)]["record_id"]]["strong"]
                        for row, record_index in enumerate(encoded["record_indices"])
                    )),
                    "ordinary": int(sum(
                        int(encoded["ticks"][row]) < 50
                        and not quality_by_record[records[int(record_index)]["record_id"]]["strong"]
                        for row, record_index in enumerate(encoded["record_indices"])
                    )),
                },
            }
        )
        buffer = []
        progress = _write_progress(
            progress_path,
            {
                "format": CACHE_PROGRESS_FORMAT,
                "version": CACHE_PROGRESS_VERSION,
                "build_contract": build_contract,
                "next_record": cursor_record,
                "next_tick": cursor_tick,
                "samples": emitted,
                "shards": shard_records,
            },
        )

    cursor_after = (next_record, next_tick)
    hit_limit = limit_samples is not None and emitted >= limit_samples
    for record_index in range(next_record, len(records)):
        if hit_limit:
            break
        record = records[record_index]
        compact_path = Path(record["compact_path"])
        if file_sha256(compact_path) != record["compact_sha256"]:
            raise ReplayFormatError(f"compact digest mismatch for {compact_path}")
        compact = load_compact(compact_path)
        seat = int(record["seat"])
        start_tick = next_tick if record_index == next_record else 0
        tick_filter = range(start_tick, len(compact["armies"]) - 1)
        for inputs, action, tick, outcome in iter_public_samples(
            compact, seat, config=config, ticks=tick_filter
        ):
            buffer.append((inputs, action, tick, outcome, record_index))
            emitted += 1
            cursor_after = (record_index, tick + 1)
            if len(buffer) >= shard_size:
                flush(*cursor_after)
            if limit_samples is not None and emitted >= limit_samples:
                hit_limit = True
                break
        next_tick = 0
    final_cursor = cursor_after if hit_limit else (len(records), 0)
    flush(*final_cursor)
    if not buffer:
        # Also marks completion when the last example landed exactly on a
        # shard boundary, without rewriting any immutable shard.
        progress = _write_progress(
            progress_path,
            {
                "format": CACHE_PROGRESS_FORMAT,
                "version": CACHE_PROGRESS_VERSION,
                "build_contract": build_contract,
                "next_record": final_cursor[0],
                "next_tick": final_cursor[1],
                "samples": emitted,
                "shards": shard_records,
            },
        )
    if emitted == 0:
        raise ReplayFormatError("cache build emitted no labelled examples")

    cache_manifest = {
        "format": CACHE_FORMAT,
        "version": CACHE_VERSION,
        "split": split,
        "samples": emitted,
        "model": model_contract,
        "source": source_contract,
        "opening_quality_contract": quality_contract,
        "phase_sampling_contract": manifest["_phase_sampling"],
        "build_contract": build_contract,
        "records": [
            {
                "record_id": record["record_id"],
                "canonical_initial_board_sha256": record["canonical_initial_board_sha256"],
                "compact_sha256": record["compact_sha256"],
                "seat": int(record["seat"]),
                "demonstrator": record["demonstrator"],
                "opening_quality": quality_by_record[record["record_id"]],
            }
            for record in records
        ],
        "shards": shard_records,
    }
    payload_sha = hashlib.sha256(_canonical_json(cache_manifest)).hexdigest()
    cache_manifest["payload_sha256"] = payload_sha
    atomic_save_json(manifest_path, cache_manifest)
    return CacheBuildResult(manifest_path, file_sha256(manifest_path), emitted, len(shard_records))


def build_cache(
    split_manifest_path: str | os.PathLike,
    output_dir: str | os.PathLike,
    *,
    split: str = "train",
    config: Run4ModelConfig,
    shard_size: int = 2048,
    limit_records: int | None = None,
    limit_samples: int | None = None,
    extra_excluded_boards: Sequence[str] = (),
    opening_land_quantile: float = 0.50,
    opening_army_quantile: float = 0.50,
    opening_min_demonstrator_elo: float = 2000.0,
    resume: bool = False,
) -> CacheBuildResult:
    """Build one authenticated cache while excluding concurrent writers."""

    destination = Path(output_dir)
    with _cache_build_lock(destination):
        return _build_cache_locked(
            split_manifest_path,
            destination,
            split=split,
            config=config,
            shard_size=shard_size,
            limit_records=limit_records,
            limit_samples=limit_samples,
            extra_excluded_boards=extra_excluded_boards,
            opening_land_quantile=opening_land_quantile,
            opening_army_quantile=opening_army_quantile,
            opening_min_demonstrator_elo=opening_min_demonstrator_elo,
            resume=resume,
        )


def load_cache_manifest(path: str | os.PathLike, *, require_split: str | None = None) -> dict[str, Any]:
    source = Path(path)
    try:
        value = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ReplayFormatError("BC cache manifest is unreadable") from error
    if type(value) is not dict or value.get("format") != CACHE_FORMAT or value.get("version") != CACHE_VERSION:
        raise ReplayFormatError("BC cache format/version mismatch")
    declared = value.get("payload_sha256")
    unhashed = dict(value)
    unhashed.pop("payload_sha256", None)
    if hashlib.sha256(_canonical_json(unhashed)).hexdigest() != declared:
        raise ReplayFormatError("BC cache manifest digest mismatch")
    if require_split is not None and value.get("split") != require_split:
        raise ReplayFormatError(
            f"BC cache split is {value.get('split')!r}, required {require_split!r}"
        )
    root = source.parent
    total = 0
    for shard in value.get("shards", ()):
        member = shard.get("member")
        if type(member) is not str or Path(member).name != member:
            raise ReplayFormatError("BC cache shard member is invalid")
        shard_path = root / member
        if file_sha256(shard_path) != shard.get("sha256"):
            raise ReplayFormatError(f"BC cache shard digest mismatch: {member}")
        total += int(shard.get("samples", -1))
    if total != value.get("samples"):
        raise ReplayFormatError("BC cache sample count mismatch")
    value["_file_sha256"] = file_sha256(source)
    value["_path"] = os.fspath(source.resolve())
    return value
