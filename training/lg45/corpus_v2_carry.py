"""Durable exact-resume journal for LG-45 public-label carry state.

The production publisher authenticates output chronology, while public tags
also require a larger rolling state (contact history, scoreboard windows, and
route continuation).  This NumPy-only journal binds each post-shard carry to
the already-published pair SHA-256.  State bytes precede the progress commit,
so a crash at either boundary is recovered without relabeling ambiguity.
"""

from __future__ import annotations

import fcntl
import os
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from training.lg45 import corpus_format as CF
from training.lg45 import corpus_v2_labels as L


FORMAT = "lg45-public-carry-journal"
VERSION = 2
RUN_FILE = "run.json"
PROGRESS_FILE = "progress.json"
LOCK_FILE = ".carry.lock"
STATE_DIRECTORY = "state"
STATE_PREFIX = "public-carry-"
STATE_SUFFIX = ".npz"
METADATA_MEMBER = "journal_metadata_json"


class CarryJournalError(RuntimeError):
    """The public-label continuation cannot be resumed safely."""


def state_name(next_sequence: int) -> str:
    return f"{STATE_PREFIX}{next_sequence:06d}{STATE_SUFFIX}"


def _require_sha(value: Any, name: str) -> str:
    if not isinstance(value, str) or CF.SHA256_RE.fullmatch(value) is None:
        raise CarryJournalError(f"{name} must be a lowercase SHA-256")
    return value


def build_contract(
    *,
    lanes: int,
    height: int,
    width: int,
    publisher_contract_sha256: str,
    spool_contract_sha256: str,
) -> dict[str, Any]:
    for name, value in (("lanes", lanes), ("height", height), ("width", width)):
        if type(value) is not int or value <= 0:
            raise CarryJournalError(f"{name} must be a positive integer")
    descriptor = {
        "format": FORMAT,
        "height": height,
        "lanes": lanes,
        "label_schema_sha256": CF.sha256_bytes(
            CF.canonical_json(L.label_schema_manifest())
        ),
        "publisher_contract_sha256": _require_sha(
            publisher_contract_sha256, "publisher_contract_sha256"
        ),
        "spool_contract_sha256": _require_sha(
            spool_contract_sha256, "spool_contract_sha256"
        ),
        "version": VERSION,
        "width": width,
    }
    descriptor["contract_sha256"] = CF.sha256_bytes(
        CF.canonical_json(descriptor)
    )
    return _validate_contract(descriptor)


def _validate_contract(contract: Mapping[str, Any]) -> dict[str, Any]:
    expected = {
        "contract_sha256",
        "format",
        "height",
        "label_schema_sha256",
        "lanes",
        "publisher_contract_sha256",
        "spool_contract_sha256",
        "version",
        "width",
    }
    if not isinstance(contract, Mapping) or set(contract) != expected:
        raise CarryJournalError("carry-journal contract fields mismatch")
    if contract["format"] != FORMAT or contract["version"] != VERSION:
        raise CarryJournalError("carry-journal format/version mismatch")
    for name in ("lanes", "height", "width"):
        if type(contract[name]) is not int or contract[name] <= 0:
            raise CarryJournalError(f"carry-journal {name} is invalid")
    for name in (
        "contract_sha256",
        "label_schema_sha256",
        "publisher_contract_sha256",
        "spool_contract_sha256",
    ):
        _require_sha(contract[name], name)
    expected_label = CF.sha256_bytes(
        CF.canonical_json(L.label_schema_manifest())
    )
    if contract["label_schema_sha256"] != expected_label:
        raise CarryJournalError("carry-journal label schema mismatch")
    bound = {name: value for name, value in contract.items() if name != "contract_sha256"}
    if contract["contract_sha256"] != CF.sha256_bytes(CF.canonical_json(bound)):
        raise CarryJournalError("carry-journal digest does not bind its descriptor")
    return dict(contract)


def _carry_payload(
    carry: L.PublicTagCarry,
    *,
    contract: Mapping[str, Any],
    sequence: int,
    pair_sha256: str,
) -> dict[str, np.ndarray]:
    arrays = L.public_carry_arrays(carry)
    restored = L.public_carry_from_arrays(arrays)
    if (
        restored.initialized.shape != (contract["lanes"],)
        or restored.mountains.shape
        != (contract["lanes"], contract["height"], contract["width"])
    ):
        raise CarryJournalError("public carry dimensions differ from the journal")
    return {
        **arrays,
        METADATA_MEMBER: CF.metadata_array(
            {
                "contract_sha256": contract["contract_sha256"],
                "format": FORMAT,
                "next_sequence": sequence + 1,
                "pair_sha256": _require_sha(pair_sha256, "pair_sha256"),
                "sequence": sequence,
                "version": VERSION,
            }
        ),
    }


def _decode_state(
    packed: Mapping[str, Any],
    *,
    contract: Mapping[str, Any],
    next_sequence: int,
) -> tuple[dict[str, Any], L.PublicTagCarry]:
    if METADATA_MEMBER not in packed:
        raise CarryJournalError("carry state lacks journal metadata")
    metadata = CF.decode_metadata(np.asarray(packed[METADATA_MEMBER]))
    expected = {
        "contract_sha256",
        "format",
        "next_sequence",
        "pair_sha256",
        "sequence",
        "version",
    }
    if not isinstance(metadata, dict) or set(metadata) != expected:
        raise CarryJournalError("carry-state metadata fields mismatch")
    if (
        metadata["format"] != FORMAT
        or metadata["version"] != VERSION
        or metadata["contract_sha256"] != contract["contract_sha256"]
        or metadata["next_sequence"] != next_sequence
        or metadata["sequence"] != next_sequence - 1
    ):
        raise CarryJournalError("carry-state identity mismatch")
    _require_sha(metadata["pair_sha256"], "pair_sha256")
    try:
        carry = L.public_carry_from_arrays(
            {name: value for name, value in packed.items() if name != METADATA_MEMBER}
        )
    except L.LabelContractError as error:
        raise CarryJournalError(str(error)) from error
    if (
        carry.initialized.shape != (contract["lanes"],)
        or carry.mountains.shape
        != (contract["lanes"], contract["height"], contract["width"])
    ):
        raise CarryJournalError("persisted public carry dimensions mismatch")
    return metadata, carry


class PublicCarryJournal:
    """Locked hash-bound continuation state, retaining two verified states."""

    def __init__(
        self,
        root: str | os.PathLike[str],
        contract: Mapping[str, Any],
        *,
        resume: bool,
    ) -> None:
        self.root = Path(root)
        self.contract = _validate_contract(contract)
        self.resume = resume
        self.lock_handle = None
        self.progress: dict[str, Any] | None = None

    def __enter__(self) -> "PublicCarryJournal":
        if self.resume:
            if not self.root.is_dir() or self.root.is_symlink():
                raise CarryJournalError("resume journal root must be a regular directory")
        else:
            if self.root.exists() or self.root.is_symlink():
                raise CarryJournalError("new journal root must not already exist")
            self.root.mkdir(parents=True)
        self.lock_handle = open(self.root / LOCK_FILE, "a+b")
        try:
            fcntl.flock(self.lock_handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            self._resume() if self.resume else self._create()
        except BaseException:
            if self.lock_handle is not None:
                try:
                    fcntl.flock(self.lock_handle.fileno(), fcntl.LOCK_UN)
                finally:
                    self.lock_handle.close()
                    self.lock_handle = None
            raise
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        if self.lock_handle is not None:
            fcntl.flock(self.lock_handle.fileno(), fcntl.LOCK_UN)
            self.lock_handle.close()
            self.lock_handle = None

    @property
    def next_sequence(self) -> int:
        if self.progress is None:
            raise CarryJournalError("carry journal is not open")
        return len(self.progress["records"])

    def _create(self) -> None:
        (self.root / STATE_DIRECTORY).mkdir()
        CF.write_json_atomic(self.root / RUN_FILE, self.contract, replace=False)
        self.progress = {
            "contract_sha256": self.contract["contract_sha256"],
            "format": FORMAT,
            "records": [],
            "version": VERSION,
        }
        CF.write_json_atomic(self.root / PROGRESS_FILE, self.progress, replace=False)
        self._guard_inventory()

    def _resume(self) -> None:
        self._guard_root()
        persisted = _validate_contract(CF.load_json(self.root / RUN_FILE))
        if persisted != self.contract:
            raise CarryJournalError("resume contract differs from persisted journal")
        progress = CF.load_json(self.root / PROGRESS_FILE)
        if not isinstance(progress, dict) or set(progress) != {
            "contract_sha256", "format", "records", "version"
        }:
            raise CarryJournalError("carry-journal progress fields mismatch")
        if (
            progress["contract_sha256"] != self.contract["contract_sha256"]
            or progress["format"] != FORMAT
            or progress["version"] != VERSION
            or not isinstance(progress["records"], list)
        ):
            raise CarryJournalError("carry-journal progress identity mismatch")
        self.progress = progress
        self._authenticate_records()
        self._recover_uncommitted()
        self._rotate_states()
        self._guard_inventory()

    def _guard_root(self) -> None:
        allowed = {LOCK_FILE, RUN_FILE, PROGRESS_FILE, STATE_DIRECTORY}
        if not self.root.is_dir() or self.root.is_symlink():
            raise CarryJournalError("carry-journal root must be a regular directory")
        unknown = sorted(path.name for path in self.root.iterdir() if path.name not in allowed)
        if unknown:
            raise CarryJournalError(f"unknown carry-journal members: {unknown}")

    def _state_path(self, next_sequence: int) -> Path:
        return self.root / STATE_DIRECTORY / state_name(next_sequence)

    def _load_state(
        self, next_sequence: int, *, expected_sha256: str | None = None
    ) -> tuple[dict[str, Any], L.PublicTagCarry, dict[str, np.ndarray]]:
        packed = CF.load_archive(
            self._state_path(next_sequence), expected_sha256=expected_sha256
        )
        metadata, carry = _decode_state(
            packed, contract=self.contract, next_sequence=next_sequence
        )
        return metadata, carry, packed

    def _authenticate_records(self) -> None:
        if self.progress is None:
            raise CarryJournalError("carry-journal progress is unavailable")
        count = len(self.progress["records"])
        for sequence, record in enumerate(self.progress["records"]):
            if not isinstance(record, dict) or set(record) != {
                "next_sequence", "pair_sha256", "payload_sha256", "sequence", "sha256"
            }:
                raise CarryJournalError(f"carry-journal record {sequence} fields mismatch")
            if record["sequence"] != sequence or record["next_sequence"] != sequence + 1:
                raise CarryJournalError("carry-journal records are not consecutive")
            _require_sha(record["pair_sha256"], "pair_sha256")
            _require_sha(record["payload_sha256"], "payload_sha256")
            _require_sha(record["sha256"], "sha256")
            if sequence >= count - 2:
                metadata, _, packed = self._load_state(
                    sequence + 1, expected_sha256=record["sha256"]
                )
                if metadata["pair_sha256"] != record["pair_sha256"]:
                    raise CarryJournalError("carry-state pair binding mismatch")
                if CF.array_payload_sha256(packed) != record["payload_sha256"]:
                    raise CarryJournalError("carry-state payload hash mismatch")

    def _recover_uncommitted(self) -> None:
        if self.progress is None:
            raise CarryJournalError("carry-journal progress is unavailable")
        path = self._state_path(self.next_sequence + 1)
        if not path.exists() and not path.is_symlink():
            return
        if not path.is_file() or path.is_symlink():
            raise CarryJournalError("uncommitted carry state is unsafe")
        metadata, _, packed = self._load_state(self.next_sequence + 1)
        attestation = {
            "next_sequence": self.next_sequence + 1,
            "pair_sha256": metadata["pair_sha256"],
            "payload_sha256": CF.array_payload_sha256(packed),
            "sequence": self.next_sequence,
            "sha256": CF.file_sha256(path),
        }
        self.progress = {
            **self.progress,
            "records": [*self.progress["records"], attestation],
        }
        CF.write_json_atomic(self.root / PROGRESS_FILE, self.progress)

    def _rotate_states(self) -> None:
        if self.progress is None:
            raise CarryJournalError("carry-journal progress is unavailable")
        remove_through = len(self.progress["records"]) - 2
        for next_sequence in range(1, remove_through + 1):
            path = self._state_path(next_sequence)
            if not path.exists() and not path.is_symlink():
                continue
            record = self.progress["records"][next_sequence - 1]
            if not path.is_file() or path.is_symlink() or CF.file_sha256(path) != record["sha256"]:
                raise CarryJournalError("old carry state is unsafe or corrupt")
            path.unlink()
        CF._fsync_directory(self.root / STATE_DIRECTORY)

    def _guard_inventory(self) -> None:
        self._guard_root()
        if self.progress is None:
            raise CarryJournalError("carry-journal progress is unavailable")
        state_root = self.root / STATE_DIRECTORY
        if not state_root.is_dir() or state_root.is_symlink():
            raise CarryJournalError("carry state must be a regular directory")
        members = list(state_root.iterdir())
        if not all(path.is_file() and not path.is_symlink() for path in members):
            raise CarryJournalError("carry-state inventory contains an unsafe member")
        count = self.next_sequence
        keep_from = max(1, count - 1)
        expected = {state_name(index) for index in range(keep_from, count + 1)}
        if {path.name for path in members} != expected:
            raise CarryJournalError("unexpected carry-state inventory")

    def latest(self) -> L.PublicTagCarry | None:
        if self.next_sequence == 0:
            return None
        record = self.progress["records"][-1]
        metadata, carry, packed = self._load_state(
            self.next_sequence, expected_sha256=record["sha256"]
        )
        if (
            metadata["pair_sha256"] != record["pair_sha256"]
            or CF.array_payload_sha256(packed) != record["payload_sha256"]
        ):
            raise CarryJournalError("latest carry differs from its progress record")
        return carry

    def append(
        self,
        sequence: int,
        *,
        pair_sha256: str,
        carry: L.PublicTagCarry,
    ) -> dict[str, Any]:
        if self.progress is None:
            raise CarryJournalError("carry journal is not open")
        pair_sha = _require_sha(pair_sha256, "pair_sha256")
        if type(sequence) is not int or sequence < 0:
            raise CarryJournalError("carry sequence must be nonnegative")
        if sequence < self.next_sequence:
            record = self.progress["records"][sequence]
            if record["pair_sha256"] != pair_sha:
                raise CarryJournalError("repeated carry sequence has another pair")
            return record
        if sequence != self.next_sequence:
            raise CarryJournalError("carry records must be appended consecutively")
        packed = _carry_payload(
            carry,
            contract=self.contract,
            sequence=sequence,
            pair_sha256=pair_sha,
        )
        attestation = CF.write_archive_atomic(
            self._state_path(sequence + 1), packed, compress=False
        )
        record = {
            "next_sequence": sequence + 1,
            "pair_sha256": pair_sha,
            "payload_sha256": attestation["payload_sha256"],
            "sequence": sequence,
            "sha256": attestation["sha256"],
        }
        self.progress = {
            **self.progress,
            "records": [*self.progress["records"], record],
        }
        CF.write_json_atomic(self.root / PROGRESS_FILE, self.progress)
        self._rotate_states()
        self._guard_inventory()
        return record
