"""Epoch-invariant canonical sample store and asynchronous batch stream.

The bootstrap trainer materialized every epoch into a plan-specific cache
with D4 baked into the stored planes, so no byte survived an epoch change
and one Python thread rebuilt ~124 KB/sample from scratch each epoch.  This
module replaces that with:

* A canonical store: perspective-baked public inputs, expert labels, and
  privileged auxiliary targets for every labelled tick, stored once in the
  identity orientation, grouped per record.  D4 selectors come from the
  epoch plan and are applied on-device inside the jitted step, so the same
  bytes serve every epoch of every run over the same split.
* A multi-process builder: records are independent, so worker processes
  (CPU JAX) replay whole games with 256-slot scan groups and write group
  files atomically; an interrupted build resumes by structural validation.
* An ordered asynchronous batch stream: assembly threads gather plan rows
  from an LRU of verified group payloads a few batches ahead of the device.

Batch content is a pure function of (store, plan, cursor); thread and
worker scheduling never influence bytes, so exact resume semantics are
unchanged from the synchronous path.
"""

from __future__ import annotations

import hashlib
import json
import os
import queue
import tempfile
import threading
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Mapping

import numpy as np

from training import memory as M
from training import policy as P
from training import wire as W
from training.lg45 import bc_aux_labels as AL
from training.lg45 import history as H
from training.lg45 import network as N
from training.lg45 import replay as R


STORE_FORMAT = "generals-bots.lg45-canonical-sample-store"
STORE_VERSION = 1
DEFAULT_GROUP_SLOTS = 256
DEFAULT_GROUP_CACHE = 96
DEFAULT_ASSEMBLY_THREADS = 3
DEFAULT_PREFETCH_BATCHES = 6

_INPUT_FIELDS = {
    "planes": ((57, 21, 21), np.dtype(np.float32)),
    "history": ((2, 2400), np.dtype(np.float32)),
    "move_mask8": ((8, 21, 21), np.dtype(bool)),
    "build_mask": ((21, 21), np.dtype(bool)),
    "active": ((21, 21), np.dtype(bool)),
    "actions": ((P.ACTION_SIZE,), np.dtype(np.int32)),
    "outcomes": ((), np.dtype(np.float32)),
    "ticks": ((), np.dtype(np.int32)),
}
GROUP_FIELDS: dict[str, tuple[tuple[int, ...], np.dtype]] = {
    **_INPUT_FIELDS,
    **AL.AUX_TARGET_FIELDS,
}


class CanonicalStoreError(ValueError):
    """A canonical store violated its digest-bound contract."""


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


def store_contract(
    dataset: R.AuthenticatedDataset, *, source_sha256: str
) -> dict[str, Any]:
    """Bind the epoch-independent store identity: corpus, ABIs, aux version."""

    if not isinstance(dataset, R.AuthenticatedDataset):
        raise TypeError("dataset must be AuthenticatedDataset")
    if type(source_sha256) is not str or len(source_sha256) != 64:
        raise TypeError("source_sha256 must be a 64-character digest")
    attestation = dataset.attestation
    value = {
        "format": STORE_FORMAT,
        "version": STORE_VERSION,
        "disposable": True,
        "authority": "authenticated-compact-chronology",
        "orientation": "canonical-d4-on-device",
        "split": dataset.split,
        "samples": len(dataset),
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
            "aux_labels": AL.AUX_LABELS_VERSION,
            "planes": 57,
            "history_shape": [2, 2400],
            "board_size": 21,
            "action_size": P.ACTION_SIZE,
        },
    }
    value["contract_sha256"] = hashlib.sha256(_canonical_json(value)).hexdigest()
    return value


def _group_member(record_index: int) -> str:
    return f"group-{record_index:06d}.npz"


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


def _validate_group_payload(
    payload: Mapping[str, np.ndarray], expected_ticks: np.ndarray, context: str
) -> None:
    if set(payload) != set(GROUP_FIELDS):
        raise CanonicalStoreError(f"{context} fields mismatch")
    count = int(expected_ticks.size)
    for name, (tail, dtype) in GROUP_FIELDS.items():
        value = payload[name]
        if value.shape != (count, *tail) or value.dtype != dtype:
            raise CanonicalStoreError(f"{context} field {name} shape/dtype mismatch")
    if not np.array_equal(np.asarray(payload["ticks"], np.int32), expected_ticks):
        raise CanonicalStoreError(f"{context} tick coverage mismatch")


def _materialize_slots(requested: int) -> tuple[int, dict[str, Any]]:
    """Honor the sealed 32-slot materializer API when max_slots is absent.

    The frozen depth-3 parent contract seals replay.py; this keeps the store
    builder correct under both the sealed module and the extended one.
    """

    import inspect

    parameters = inspect.signature(R.materialize_canonical_ticks).parameters
    if "max_slots" in parameters:
        return requested, {"max_slots": requested}
    return min(requested, R.MATERIALIZE_MAX_SLOTS), {}


def _build_group_payload(
    compact: Mapping[str, Any],
    seat: int,
    ticks: np.ndarray,
    *,
    group_slots: int,
) -> dict[str, np.ndarray]:
    """Materialize one record's canonical samples plus auxiliary targets."""

    ordered = [int(tick) for tick in ticks]
    count = len(ordered)
    payload = {
        name: np.empty((count, *tail), dtype)
        for name, (tail, dtype) in _INPUT_FIELDS.items()
    }
    import jax

    slot_count, slot_kwargs = _materialize_slots(group_slots)
    for start in range(0, count, slot_count):
        selected = ordered[start : start + slot_count]
        canonical = R.materialize_canonical_ticks(
            compact, seat, selected, **slot_kwargs
        )
        leaves = [
            np.asarray(value) for value in jax.device_get(jax.tree.leaves(canonical))
        ]
        for name, values in zip(
            ("planes", "history", "move_mask8", "build_mask", "active"),
            leaves,
            strict=True,
        ):
            payload[name][start : start + len(selected)] = values

    actions = np.asarray(compact["actions"], np.int32)[ordered, seat]
    winner = int(compact["winner"])
    outcome = 0.0 if winner not in (0, 1) else (1.0 if winner == seat else -1.0)
    payload["actions"] = actions.astype(np.int32, copy=True)
    payload["outcomes"] = np.full((count,), outcome, np.float32)
    payload["ticks"] = np.asarray(ordered, np.int32)

    for row in range(count):
        inputs = H.LG45ActorInputs(
            payload["planes"][row],
            payload["history"][row],
            payload["move_mask8"][row],
            payload["build_mask"][row],
            payload["active"][row],
        )
        if not R.label_is_legal(inputs, payload["actions"][row]):
            raise CanonicalStoreError(
                f"canonical expert label is illegal at tick {ordered[row]}"
            )

    aux = AL.compute_aux_targets(compact, seat, ordered)
    AL.validate_aux_targets(aux, count)
    payload.update(aux)
    return payload


def _worker_initializer() -> None:
    os.environ["JAX_PLATFORMS"] = "cpu"


def _worker_build_group(task: dict[str, Any]) -> dict[str, Any]:
    """Build one group file in a CPU-only worker process."""

    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    from training.lg45 import bc_stream as Z

    compact_path = Path(task["compact_path"])
    if Z._file_sha256(compact_path) != task["compact_sha256"]:
        raise CanonicalStoreError("compact payload changed during store build")
    compact = R._load_compact(compact_path)
    ticks = np.asarray(task["ticks"], np.int32)
    payload = Z._build_group_payload(
        compact,
        int(task["seat"]),
        ticks,
        group_slots=int(task["group_slots"]),
    )
    destination = Path(task["destination"])
    Z._atomic_save_npz(destination, payload)
    return {
        "member": destination.name,
        "record_index": int(task["record_index"]),
        "samples": int(ticks.size),
        "sha256": Z._file_sha256(destination),
        "bytes": destination.stat().st_size,
    }


def _record_ticks(dataset: R.AuthenticatedDataset) -> dict[int, np.ndarray]:
    grouped: dict[int, np.ndarray] = {}
    for record_index in np.unique(dataset.record_indices):
        mask = dataset.record_indices == record_index
        grouped[int(record_index)] = np.sort(dataset.ticks[mask]).astype(np.int32)
    return grouped


def build_canonical_store(
    path: str | os.PathLike[str],
    dataset: R.AuthenticatedDataset,
    *,
    source_sha256: str,
    workers: int = 1,
    group_slots: int = DEFAULT_GROUP_SLOTS,
    record_indices=None,
    progress=None,
) -> "CanonicalSampleStore":
    """Build or extend the store to cover the requested records, verified.

    ``record_indices=None`` covers the whole split.  Passing the records one
    epoch plan actually touches turns the store into an incrementally grown
    cache: the first epoch pays only for what it samples and later epochs
    extend coverage, so pilot runs never front-load a whole-split
    materialization.  Existing group files are structurally revalidated and
    reused; the manifest is atomically rewritten after each extension.  One
    writer per store root at a time.
    """

    if type(workers) is not int or workers <= 0:
        raise ValueError("store build workers must be positive")
    if type(group_slots) is not int or group_slots <= 0:
        raise ValueError("group_slots must be positive")
    destination = Path(path)
    contract = store_contract(dataset, source_sha256=source_sha256)
    manifest_path = destination / "manifest.json"
    if destination.is_symlink():
        raise CanonicalStoreError("store destination must not be a symlink")
    groups_dir = destination / "groups"
    groups_dir.mkdir(parents=True, exist_ok=True)

    grouped = _record_ticks(dataset)
    if record_indices is not None:
        requested = {int(index) for index in np.asarray(record_indices).ravel()}
        unknown = requested - set(grouped)
        if unknown:
            raise CanonicalStoreError(
                f"requested records missing from the dataset: {sorted(unknown)[:4]}"
            )
        grouped = {index: grouped[index] for index in sorted(requested)}

    entries: dict[int, dict[str, Any]] = {}
    if manifest_path.exists():
        existing_store = CanonicalSampleStore.open(
            destination, expected_contract_sha256=contract["contract_sha256"]
        )
        entries.update(existing_store.entries_by_record)
        grouped = {
            index: ticks
            for index, ticks in grouped.items()
            if index not in entries
        }
        if not grouped:
            return existing_store

    pending: list[dict[str, Any]] = []
    for record_index, ticks in grouped.items():
        record = dataset.records[record_index]
        member = _group_member(record_index)
        group_path = groups_dir / member
        if group_path.is_file() and not group_path.is_symlink():
            try:
                with np.load(group_path, allow_pickle=False) as archive:
                    payload = {name: archive[name] for name in archive.files}
                _validate_group_payload(payload, ticks, f"existing group {member}")
                entries[record_index] = {
                    "member": member,
                    "record_index": record_index,
                    "samples": int(ticks.size),
                    "sha256": _file_sha256(group_path),
                    "bytes": group_path.stat().st_size,
                }
                continue
            except (CanonicalStoreError, OSError, ValueError, EOFError):
                group_path.unlink()
        pending.append(
            {
                "record_index": record_index,
                "compact_path": record["_compact_path"],
                "compact_sha256": record["compact_sha256"],
                "seat": int(record["seat"]),
                "ticks": [int(tick) for tick in ticks],
                "group_slots": group_slots,
                "destination": os.fspath(group_path),
            }
        )

    total = len(grouped)
    completed = total - len(pending)
    if pending:
        if workers == 1:
            for task in pending:
                entry = _worker_build_group(task)
                entries[entry["record_index"]] = entry
                completed += 1
                if progress is not None:
                    progress(completed, total, entry)
        else:
            # Spawned children snapshot the parent environment, and merely
            # unpickling the worker function imports modules with jnp.array
            # constants — initializing a backend BEFORE any initializer runs.
            # Scrub accelerator visibility around pool startup so a CUDA
            # parent cannot leak one CUDA context per worker onto the GPU.
            saved_env = {
                name: os.environ.get(name)
                for name in ("JAX_PLATFORMS", "CUDA_VISIBLE_DEVICES")
            }
            os.environ["JAX_PLATFORMS"] = "cpu"
            os.environ["CUDA_VISIBLE_DEVICES"] = ""
            try:
                context = __import__("multiprocessing").get_context("spawn")
                with ProcessPoolExecutor(
                    max_workers=workers,
                    mp_context=context,
                    initializer=_worker_initializer,
                ) as pool:
                    for entry in pool.map(_worker_build_group, pending, chunksize=1):
                        entries[entry["record_index"]] = entry
                        completed += 1
                        if progress is not None:
                            progress(completed, total, entry)
            finally:
                for name, value in saved_env.items():
                    if value is None:
                        os.environ.pop(name, None)
                    else:
                        os.environ[name] = value

    ordered_entries = [entries[index] for index in sorted(entries)]
    manifest = {
        "format": STORE_FORMAT,
        "version": STORE_VERSION,
        "contract": contract,
        "samples": int(sum(entry["samples"] for entry in ordered_entries)),
        "groups": ordered_entries,
    }
    manifest["payload_sha256"] = hashlib.sha256(_canonical_json(manifest)).hexdigest()
    descriptor, temporary = tempfile.mkstemp(
        dir=destination, prefix=".manifest.", suffix=".tmp"
    )
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(_canonical_json(manifest) + b"\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, manifest_path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise
    return CanonicalSampleStore.open(
        destination, expected_contract_sha256=contract["contract_sha256"]
    )


@dataclass
class CanonicalSampleStore:
    """Verified handle on one canonical store; group bytes verify lazily."""

    path: Path
    manifest: dict[str, Any]
    entries_by_record: dict[int, dict[str, Any]]

    @classmethod
    def open(
        cls,
        path: str | os.PathLike[str],
        *,
        expected_contract_sha256: str,
    ) -> "CanonicalSampleStore":
        root = Path(path)
        manifest_path = root / "manifest.json"
        if root.is_symlink() or not root.is_dir():
            raise CanonicalStoreError("store root is missing or unsafe")
        if manifest_path.is_symlink() or not manifest_path.is_file():
            raise CanonicalStoreError("store manifest is missing or unsafe")
        try:
            value = json.loads(manifest_path.read_bytes())
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
            raise CanonicalStoreError("store manifest is unreadable") from error
        if (
            type(value) is not dict
            or value.get("format") != STORE_FORMAT
            or value.get("version") != STORE_VERSION
            or set(value)
            != {"format", "version", "contract", "samples", "groups", "payload_sha256"}
        ):
            raise CanonicalStoreError("store manifest fields mismatch")
        declared = value.get("payload_sha256")
        unhashed = dict(value)
        unhashed.pop("payload_sha256", None)
        if declared != hashlib.sha256(_canonical_json(unhashed)).hexdigest():
            raise CanonicalStoreError("store manifest digest mismatch")
        contract = value.get("contract")
        if type(contract) is not dict:
            raise CanonicalStoreError("store contract mismatch")
        body = dict(contract)
        declared_contract = body.pop("contract_sha256", None)
        if declared_contract != hashlib.sha256(_canonical_json(body)).hexdigest():
            raise CanonicalStoreError("store contract digest mismatch")
        if declared_contract != expected_contract_sha256:
            raise CanonicalStoreError("store contract mismatch")
        groups = value.get("groups")
        if type(groups) is not list or not groups:
            raise CanonicalStoreError("store group ledger mismatch")
        entries: dict[int, dict[str, Any]] = {}
        total = 0
        for entry in groups:
            if type(entry) is not dict or set(entry) != {
                "member",
                "record_index",
                "samples",
                "sha256",
                "bytes",
            }:
                raise CanonicalStoreError("store group ledger mismatch")
            record_index = entry["record_index"]
            if type(record_index) is not int or record_index in entries:
                raise CanonicalStoreError("store group ledger mismatch")
            if entry["member"] != _group_member(record_index):
                raise CanonicalStoreError("store group naming mismatch")
            member_path = root / "groups" / entry["member"]
            if member_path.is_symlink() or not member_path.is_file():
                raise CanonicalStoreError(f"store group {entry['member']} is missing")
            if member_path.stat().st_size != entry["bytes"]:
                raise CanonicalStoreError(f"store group {entry['member']} size mismatch")
            entries[record_index] = entry
            total += int(entry["samples"])
        if total != value.get("samples"):
            raise CanonicalStoreError("store sample total mismatch")
        return cls(root, value, entries)

    def load_group(self, record_index: int) -> dict[str, np.ndarray]:
        """Digest-verify and load one group's full payload."""

        entry = self.entries_by_record.get(int(record_index))
        if entry is None:
            raise CanonicalStoreError(f"store has no group for record {record_index}")
        member_path = self.path / "groups" / entry["member"]
        if _file_sha256(member_path) != entry["sha256"]:
            raise CanonicalStoreError(f"store group {entry['member']} digest mismatch")
        with np.load(member_path, allow_pickle=False) as archive:
            payload = {name: np.array(archive[name], copy=True) for name in archive.files}
        ticks = np.asarray(payload.get("ticks", np.empty(0)), np.int32)
        _validate_group_payload(payload, ticks, f"group {entry['member']}")
        return payload


@dataclass(frozen=True)
class PlanIndex:
    """Vectorized (group, row) lookup for every sample of one epoch plan."""

    record_indices: np.ndarray
    group_rows: np.ndarray
    symmetries: np.ndarray

    def __len__(self) -> int:
        return int(self.record_indices.size)


def plan_index(
    dataset: R.AuthenticatedDataset,
    store: CanonicalSampleStore,
    plan: R.EpochPlan,
) -> PlanIndex:
    """Resolve plan samples to (record group, row) pairs against the store."""

    sample_indices = np.asarray(plan.sample_indices, np.int64)
    record_indices = dataset.record_indices[sample_indices].astype(np.int64)
    ticks = dataset.ticks[sample_indices].astype(np.int32)
    rows = np.empty(sample_indices.size, np.int64)
    for record_index in np.unique(record_indices):
        entry = store.entries_by_record.get(int(record_index))
        if entry is None:
            raise CanonicalStoreError(
                f"plan references record {int(record_index)} missing from the store"
            )
        mask = record_indices == record_index
        group_ticks = np.sort(
            dataset.ticks[dataset.record_indices == record_index]
        ).astype(np.int32)
        if int(entry["samples"]) != int(group_ticks.size):
            raise CanonicalStoreError("store group sample count mismatch")
        positions = np.searchsorted(group_ticks, ticks[mask])
        if np.any(positions >= group_ticks.size) or np.any(
            group_ticks[positions] != ticks[mask]
        ):
            raise CanonicalStoreError("plan tick missing from its store group")
        rows[mask] = positions
    return PlanIndex(
        record_indices=record_indices,
        group_rows=rows,
        symmetries=np.asarray(plan.symmetries, np.uint8).copy(),
    )


class _GroupCache:
    """Thread-safe LRU of verified group payloads with single-flight loads."""

    def __init__(self, store: CanonicalSampleStore, capacity: int) -> None:
        if capacity <= 0:
            raise ValueError("group cache capacity must be positive")
        self._store = store
        self._capacity = capacity
        self._lock = threading.Lock()
        self._loading: dict[int, threading.Event] = {}
        self._payloads: OrderedDict[int, dict[str, np.ndarray]] = OrderedDict()

    def update_store(self, store: CanonicalSampleStore) -> None:
        """Swap in an extended store handle; cached payloads stay valid."""

        with self._lock:
            self._store = store

    def get(self, record_index: int) -> dict[str, np.ndarray]:
        record_index = int(record_index)
        while True:
            with self._lock:
                cached = self._payloads.get(record_index)
                if cached is not None:
                    self._payloads.move_to_end(record_index)
                    return cached
                pending = self._loading.get(record_index)
                if pending is None:
                    event = threading.Event()
                    self._loading[record_index] = event
                    break
            pending.wait()
        try:
            payload = self._store.load_group(record_index)
        except BaseException:
            with self._lock:
                self._loading.pop(record_index, None)
            event.set()
            raise
        with self._lock:
            self._payloads[record_index] = payload
            self._payloads.move_to_end(record_index)
            while len(self._payloads) > self._capacity:
                self._payloads.popitem(last=False)
            self._loading.pop(record_index, None)
        event.set()
        return payload


def assemble_batch(
    cache: _GroupCache,
    index: PlanIndex,
    start: int,
    count: int,
) -> dict[str, np.ndarray]:
    """Gather one canonical host batch in plan order."""

    if start < 0 or count <= 0 or start + count > len(index):
        raise IndexError("batch slice lies outside the epoch plan")
    stop = start + count
    records = index.record_indices[start:stop]
    rows = index.group_rows[start:stop]
    batch = {
        name: np.empty((count, *tail), dtype)
        for name, (tail, dtype) in GROUP_FIELDS.items()
        if name != "ticks"
    }
    for record_index in np.unique(records):
        payload = cache.get(int(record_index))
        mask = records == record_index
        source_rows = rows[mask]
        for name in batch:
            batch[name][mask] = payload[name][source_rows]
    batch["symmetries"] = index.symmetries[start:stop].astype(np.int32)
    return batch


class EpochBatchStream:
    """Ordered background assembly of one epoch's global batches."""

    def __init__(
        self,
        cache: _GroupCache,
        index: PlanIndex,
        *,
        batch_size: int,
        start_cursor: int = 0,
        threads: int = DEFAULT_ASSEMBLY_THREADS,
        prefetch_batches: int = DEFAULT_PREFETCH_BATCHES,
    ) -> None:
        if batch_size <= 0 or len(index) % batch_size:
            raise ValueError("plan length must be divisible by the global batch")
        if start_cursor < 0 or start_cursor % batch_size or start_cursor >= len(index) + batch_size:
            raise ValueError("stream start cursor is not on a batch boundary")
        if threads <= 0 or prefetch_batches <= 0:
            raise ValueError("stream threads and prefetch depth must be positive")
        self._cache = cache
        self._index = index
        self._batch_size = batch_size
        self._starts = list(range(start_cursor, len(index), batch_size))
        self._threads = threads
        self._depth = prefetch_batches

    def __len__(self) -> int:
        return len(self._starts)

    def __iter__(self) -> Iterator[tuple[int, dict[str, np.ndarray]]]:
        if not self._starts:
            return
        results: dict[int, Any] = {}
        condition = threading.Condition()
        position = {"next_submit": 0, "next_yield": 0}
        stop = threading.Event()

        def work() -> None:
            while not stop.is_set():
                with condition:
                    while (
                        position["next_submit"] - position["next_yield"] >= self._depth
                        and not stop.is_set()
                    ):
                        condition.wait(timeout=0.1)
                    if stop.is_set() or position["next_submit"] >= len(self._starts):
                        return
                    task = position["next_submit"]
                    position["next_submit"] += 1
                try:
                    value = assemble_batch(
                        self._cache,
                        self._index,
                        self._starts[task],
                        self._batch_size,
                    )
                except BaseException as error:  # propagate to the consumer
                    value = error
                with condition:
                    results[task] = value
                    condition.notify_all()

        workers = [
            threading.Thread(target=work, name=f"lg45-batch-{i}", daemon=True)
            for i in range(self._threads)
        ]
        for worker in workers:
            worker.start()
        try:
            for task in range(len(self._starts)):
                with condition:
                    while task not in results:
                        condition.wait(timeout=0.1)
                    value = results.pop(task)
                    position["next_yield"] += 1
                    condition.notify_all()
                if isinstance(value, BaseException):
                    raise value
                yield self._starts[task], value
        finally:
            stop.set()
            with condition:
                condition.notify_all()
            for worker in workers:
                worker.join(timeout=5.0)


__all__ = [
    "CanonicalSampleStore",
    "CanonicalStoreError",
    "DEFAULT_ASSEMBLY_THREADS",
    "DEFAULT_GROUP_CACHE",
    "DEFAULT_GROUP_SLOTS",
    "DEFAULT_PREFETCH_BATCHES",
    "EpochBatchStream",
    "GROUP_FIELDS",
    "PlanIndex",
    "_GroupCache",
    "assemble_batch",
    "build_canonical_store",
    "plan_index",
    "store_contract",
]
