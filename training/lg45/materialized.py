"""Disposable, digest-bound LG-45 public-input materialization cache.

Compact chronological trajectories remain authoritative. This cache contains
only perspective-baked actor inputs and labels derived from one deterministic
epoch plan. Every shard is whole-file hashed and the final manifest binds the
corpus, plan, public-state ABIs, model input ABI, and source identity.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import jax
import jax.numpy as jnp
import numpy as np

from training import memory as M
from training import policy as P
from training import symmetry as S
from training import wire as W
from training.lg45 import history as H
from training.lg45 import network as N
from training.lg45 import replay as R


CACHE_FORMAT = "generals-bots.lg45-materialized-epoch"
CACHE_VERSION = 1
DEFAULT_SHARD_SIZE = 256

_SHARD_FIELDS = {
    "planes": ((57, 21, 21), np.dtype(np.float32)),
    "history": ((2, 2400), np.dtype(np.float32)),
    "move_mask8": ((8, 21, 21), np.dtype(bool)),
    "build_mask": ((21, 21), np.dtype(bool)),
    "active": ((21, 21), np.dtype(bool)),
    "actions": ((P.ACTION_SIZE,), np.dtype(np.int32)),
    "outcomes": ((), np.dtype(np.float32)),
    "phases": ((), np.dtype(np.int32)),
    "is_build": ((), np.dtype(bool)),
    "record_indices": ((), np.dtype(np.int32)),
    "ticks": ((), np.dtype(np.int32)),
}


class MaterializedCacheError(ValueError):
    """A disposable cache failed its digest-bound contract."""


def _canonical_json(value: Any) -> bytes:
    return json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()

def _validate_shard_archive(path: Path, samples: int) -> None:
    try:
        with np.load(path, allow_pickle=False) as archive:
            if set(archive.files) != set(_SHARD_FIELDS):
                raise MaterializedCacheError("cache shard fields mismatch")
            for name, (tail_shape, dtype) in _SHARD_FIELDS.items():
                value = archive[name]
                if value.shape != (samples, *tail_shape):
                    raise MaterializedCacheError(
                        f"cache shard {name} shape mismatch"
                    )
                if value.dtype != dtype:
                    raise MaterializedCacheError(
                        f"cache shard {name} dtype mismatch"
                    )
    except MaterializedCacheError:
        raise
    except (OSError, ValueError, EOFError) as error:
        raise MaterializedCacheError("cache shard is unreadable") from error


def cache_contract(
    dataset: R.AuthenticatedDataset,
    plan: R.EpochPlan,
    *,
    source_sha256: str,
    shard_size: int,
) -> dict[str, Any]:
    if not isinstance(dataset, R.AuthenticatedDataset):
        raise TypeError("dataset must be AuthenticatedDataset")
    if not isinstance(plan, R.EpochPlan):
        raise TypeError("plan must be EpochPlan")
    if type(source_sha256) is not str or len(source_sha256) != 64:
        raise TypeError("source_sha256 must be a 64-character digest")
    if type(shard_size) is not int or shard_size <= 0:
        raise ValueError("cache shard size must be positive")
    attestation = dataset.attestation
    value = {
        "format": CACHE_FORMAT,
        "version": CACHE_VERSION,
        "disposable": True,
        "authority": "authenticated-compact-chronology",
        "split": dataset.split,
        "epoch": int(plan.epoch),
        "plan_sha256": plan.sha256,
        "samples": len(plan),
        "shard_size": shard_size,
        "source_sha256": source_sha256,
        "corpus": {
            "split_manifest_sha256": attestation["split_manifest_sha256"],
            "split_payload_sha256": attestation["split_payload_sha256"],
            "corpus_content_sha256": attestation["corpus_content_sha256"],
            "payload_set_sha256": attestation["payload_set_sha256"],
            "sample_index_sha256": attestation["sample_index_sha256"],
        },
        "abi": {
            "wire": W.WIRE_ABI_VERSION,
            "memory": M.MEMORY_ABI_VERSION,
            "history": H.HISTORY_ABI_VERSION,
            "weight": N.WEIGHT_ABI_VERSION,
            "planes": 57,
            "history_shape": [2, 2400],
            "board_size": 21,
            "action_size": P.ACTION_SIZE,
        },
        "storage": {
            "planes": "float32",
            "history": "float32",
            "masks": "bool",
            "actions": "int32",
            "outcomes": "float32",
        },
    }
    value["contract_sha256"] = hashlib.sha256(_canonical_json(value)).hexdigest()
    return value


@jax.jit
def _transform_many(inputs, actions, symmetries):
    return (
        jax.vmap(H.transform_actor_inputs_dynamic)(inputs, symmetries),
        jax.vmap(lambda action, symmetry: S.transform_action_dynamic(
            action, symmetry, 21, 21
        ))(actions, symmetries),
    )


def _empty_host(count: int) -> dict[str, np.ndarray]:
    return {
        "planes": np.empty((count, 57, 21, 21), np.float32),
        "history": np.empty((count, 2, 2400), np.float32),
        "move_mask8": np.empty((count, 8, 21, 21), bool),
        "build_mask": np.empty((count, 21, 21), bool),
        "active": np.empty((count, 21, 21), bool),
        "actions": np.empty((count, P.ACTION_SIZE), np.int32),
        "outcomes": np.empty((count,), np.float32),
        "phases": np.empty((count,), np.int32),
        "is_build": np.empty((count,), bool),
        "record_indices": np.empty((count,), np.int32),
        "ticks": np.empty((count,), np.int32),
    }


def _atomic_save_npz(path: Path, payload: Mapping[str, np.ndarray]) -> None:
    descriptor, temporary = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
    )
    try:
        with os.fdopen(descriptor, "wb") as handle:
            np.savez(handle, **payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def _atomic_save_json(path: Path, value: Mapping[str, Any]) -> None:
    descriptor, temporary = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
    )
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(_canonical_json(dict(value)) + b"\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def _fill_group(
    storage: dict[str, np.ndarray],
    positions: np.ndarray,
    dataset: R.AuthenticatedDataset,
    plan: R.EpochPlan,
    record_index: int,
) -> None:
    record = dataset.records[record_index]
    compact = dataset._compact_for_record(record_index)
    seat = int(record["seat"])
    sample_indices = plan.sample_indices[positions]
    ticks = dataset.ticks[sample_indices].astype(np.int32, copy=False)
    unique_ticks = sorted({int(tick) for tick in ticks})
    canonical_by_tick: dict[int, tuple[np.ndarray, ...]] = {}

    for start in range(0, len(unique_ticks), R.MATERIALIZE_MAX_SLOTS):
        selected = unique_ticks[start : start + R.MATERIALIZE_MAX_SLOTS]
        canonical = R.materialize_canonical_ticks(compact, seat, selected)
        host_leaves = tuple(
            np.asarray(value) for value in jax.device_get(jax.tree.leaves(canonical))
        )
        for row, tick in enumerate(selected):
            canonical_by_tick[tick] = tuple(value[row] for value in host_leaves)

    canonical_rows = [
        H.LG45ActorInputs(*canonical_by_tick[int(tick)]) for tick in ticks
    ]
    batched = jax.tree.map(lambda *values: jnp.stack(values), *canonical_rows)
    actions = jnp.asarray(
        np.asarray(compact["actions"], np.int32)[ticks, seat]
    )
    transformed, transformed_actions = _transform_many(
        batched,
        actions,
        jnp.asarray(plan.symmetries[positions], jnp.int32),
    )
    transformed, transformed_actions = jax.device_get(
        (transformed, transformed_actions)
    )
    for name, values in zip(
        ("planes", "history", "move_mask8", "build_mask", "active"),
        jax.tree.leaves(transformed),
        strict=True,
    ):
        storage[name][positions] = np.asarray(values)
    storage["actions"][positions] = np.asarray(transformed_actions, np.int32)

    winner = int(compact["winner"])
    outcome = 0.0 if winner not in (0, 1) else (1.0 if winner == seat else -1.0)
    storage["outcomes"][positions] = outcome
    storage["phases"][positions] = dataset.phases[sample_indices]
    storage["is_build"][positions] = dataset.is_build[sample_indices]
    storage["record_indices"][positions] = dataset.record_indices[sample_indices]
    storage["ticks"][positions] = ticks

    for local, position in enumerate(positions):
        inputs = H.LG45ActorInputs(
            storage["planes"][position],
            storage["history"][position],
            storage["move_mask8"][position],
            storage["build_mask"][position],
            storage["active"][position],
        )
        if not R.label_is_legal(inputs, storage["actions"][position]):
            raise MaterializedCacheError(
                f"transformed label is illegal at cache row {int(position)}"
            )


def build_epoch_cache(
    path: str | os.PathLike[str],
    dataset: R.AuthenticatedDataset,
    plan: R.EpochPlan,
    *,
    source_sha256: str,
    shard_size: int = DEFAULT_SHARD_SIZE,
) -> "MaterializedEpoch":
    """Build and atomically install one disposable epoch cache."""

    destination = Path(path)
    contract = cache_contract(
        dataset, plan, source_sha256=source_sha256, shard_size=shard_size
    )
    if destination.is_symlink():
        raise MaterializedCacheError("cache destination must not be a symlink")
    if destination.exists():
        return MaterializedEpoch.open(
            destination, expected_contract_sha256=contract["contract_sha256"]
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(
        tempfile.mkdtemp(
            dir=destination.parent, prefix=f".{destination.name}.building-"
        )
    )
    try:
        storage = _empty_host(len(plan))
        grouped: dict[int, list[int]] = {}
        for position, sample_index in enumerate(plan.sample_indices):
            record_index = int(dataset.record_indices[int(sample_index)])
            grouped.setdefault(record_index, []).append(position)
        for record_index in sorted(grouped):
            _fill_group(
                storage,
                np.asarray(grouped[record_index], np.int64),
                dataset,
                plan,
                record_index,
            )

        shards = []
        for index, start in enumerate(range(0, len(plan), shard_size)):
            end = min(start + shard_size, len(plan))
            member = f"shard-{index:05d}.npz"
            shard_path = temporary / member
            _atomic_save_npz(
                shard_path,
                {name: values[start:end] for name, values in storage.items()},
            )
            shards.append(
                {
                    "member": member,
                    "start": start,
                    "samples": end - start,
                    "sha256": _file_sha256(shard_path),
                    "bytes": shard_path.stat().st_size,
                }
            )
        manifest = {
            "format": CACHE_FORMAT,
            "version": CACHE_VERSION,
            "contract": contract,
            "samples": len(plan),
            "shards": shards,
        }
        manifest["payload_sha256"] = hashlib.sha256(
            _canonical_json(manifest)
        ).hexdigest()
        _atomic_save_json(temporary / "manifest.json", manifest)
        directory_fd = os.open(temporary, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
        os.replace(temporary, destination)
        parent_fd = os.open(destination.parent, os.O_RDONLY)
        try:
            os.fsync(parent_fd)
        finally:
            os.close(parent_fd)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return MaterializedEpoch.open(
        destination, expected_contract_sha256=contract["contract_sha256"]
    )


@dataclass
class MaterializedEpoch:
    path: Path
    manifest: dict[str, Any]
    _loaded_index: int = -1
    _loaded_payload: dict[str, np.ndarray] | None = None

    @classmethod
    def open(
        cls,
        path: str | os.PathLike[str],
        *,
        expected_contract_sha256: str,
    ) -> "MaterializedEpoch":
        root = Path(path)
        manifest_path = root / "manifest.json"
        if root.is_symlink() or not root.is_dir():
            raise MaterializedCacheError("cache root is missing or unsafe")
        if manifest_path.is_symlink() or not manifest_path.is_file():
            raise MaterializedCacheError("cache manifest is missing or unsafe")
        try:
            value = json.loads(manifest_path.read_bytes())
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
            raise MaterializedCacheError("cache manifest is unreadable") from error
        if (
            type(value) is not dict
            or value.get("format") != CACHE_FORMAT
            or value.get("version") != CACHE_VERSION
        ):
            raise MaterializedCacheError("cache format/version mismatch")
        if set(value) != {
            "format",
            "version",
            "contract",
            "samples",
            "shards",
            "payload_sha256",
        }:
            raise MaterializedCacheError("cache manifest fields mismatch")
        declared = value.get("payload_sha256")
        unhashed = dict(value)
        unhashed.pop("payload_sha256", None)
        if declared != hashlib.sha256(_canonical_json(unhashed)).hexdigest():
            raise MaterializedCacheError("cache manifest digest mismatch")
        contract = value.get("contract")
        if type(contract) is not dict:
            raise MaterializedCacheError("cache contract mismatch")
        contract_body = dict(contract)
        declared_contract = contract_body.pop("contract_sha256", None)
        computed_contract = hashlib.sha256(
            _canonical_json(contract_body)
        ).hexdigest()
        if declared_contract != computed_contract:
            raise MaterializedCacheError("cache contract digest mismatch")
        if declared_contract != expected_contract_sha256:
            raise MaterializedCacheError("cache contract mismatch")
        if type(value.get("samples")) is not int or value["samples"] <= 0:
            raise MaterializedCacheError("cache sample total mismatch")
        shards = value.get("shards")
        if type(shards) is not list or not shards:
            raise MaterializedCacheError("cache shard ledger mismatch")
        total = 0
        expected_entries = {"manifest.json"}
        for index, shard in enumerate(shards):
            if type(shard) is not dict or set(shard) != {
                "member", "start", "samples", "sha256", "bytes"
            }:
                raise MaterializedCacheError("cache shard ledger mismatch")
            member = shard.get("member")
            if member != f"shard-{index:05d}.npz":
                raise MaterializedCacheError("cache shard order mismatch")
            expected_entries.add(member)
            shard_path = root / member
            if shard_path.is_symlink() or not shard_path.is_file():
                raise MaterializedCacheError("cache shard is missing or unsafe")
            if (
                type(shard.get("start")) is not int
                or type(shard.get("samples")) is not int
                or shard["start"] != total
                or shard["samples"] <= 0
            ):
                raise MaterializedCacheError("cache shard ledger mismatch")
            if (
                type(shard.get("bytes")) is not int
                or type(shard.get("sha256")) is not str
                or shard_path.stat().st_size != shard.get("bytes")
                or _file_sha256(shard_path) != shard.get("sha256")
            ):
                raise MaterializedCacheError("cache shard digest mismatch")
            _validate_shard_archive(shard_path, shard["samples"])
            total += int(shard["samples"])
        if total != value.get("samples"):
            raise MaterializedCacheError("cache sample total mismatch")
        try:
            actual_entries = {entry.name for entry in root.iterdir()}
        except OSError as error:
            raise MaterializedCacheError("cache root is unreadable") from error
        if actual_entries != expected_entries:
            raise MaterializedCacheError("cache root has unexpected entries")
        return cls(root, value)

    def _load_shard(self, index: int) -> dict[str, np.ndarray]:
        if self._loaded_index == index and self._loaded_payload is not None:
            return self._loaded_payload
        shard = self.manifest["shards"][index]
        shard_path = self.path / shard["member"]
        _validate_shard_archive(shard_path, shard["samples"])
        with np.load(shard_path, allow_pickle=False) as archive:
            payload = {
                name: np.array(archive[name], copy=True) for name in _SHARD_FIELDS
            }
        self._loaded_index = index
        self._loaded_payload = payload
        return payload

    def batch(self, start: int, count: int) -> R.BCBatch:
        if type(start) is not int or type(count) is not int:
            raise TypeError("cache batch start/count must be Python integers")
        total = int(self.manifest["samples"])
        if start < 0 or count <= 0 or start + count > total:
            raise IndexError("cache batch lies outside the epoch")
        shard_size = int(self.manifest["contract"]["shard_size"])
        parts: dict[str, list[np.ndarray]] = {}
        cursor = start
        remaining = count
        while remaining:
            shard_index = cursor // shard_size
            shard = self.manifest["shards"][shard_index]
            payload = self._load_shard(shard_index)
            local = cursor - int(shard["start"])
            take = min(remaining, int(shard["samples"]) - local)
            for name, values in payload.items():
                parts.setdefault(name, []).append(values[local : local + take])
            cursor += take
            remaining -= take
        merged = {
            name: values[0] if len(values) == 1 else np.concatenate(values)
            for name, values in parts.items()
        }
        inputs = H.LG45ActorInputs(
            planes=jnp.asarray(merged["planes"]),
            history=jnp.asarray(merged["history"]),
            move_mask8=jnp.asarray(merged["move_mask8"]),
            build_mask=jnp.asarray(merged["build_mask"]),
            active=jnp.asarray(merged["active"]),
        )
        return R.BCBatch(
            inputs=inputs,
            actions=jnp.asarray(merged["actions"], jnp.int32),
            outcomes=jnp.asarray(merged["outcomes"], jnp.float32),
            phases=jnp.asarray(merged["phases"], jnp.int32),
            is_build=jnp.asarray(merged["is_build"], jnp.bool_),
            record_indices=jnp.asarray(merged["record_indices"], jnp.int32),
            ticks=jnp.asarray(merged["ticks"], jnp.int32),
        )


__all__ = [
    "CACHE_FORMAT",
    "CACHE_VERSION",
    "DEFAULT_SHARD_SIZE",
    "MaterializedCacheError",
    "MaterializedEpoch",
    "build_epoch_cache",
    "cache_contract",
]
