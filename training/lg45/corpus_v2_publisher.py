"""Exact-resume publisher for validated LG-45 plan-v2 shard pairs.

The rollout/label workers may finish out of order, but publication is strictly
consecutive. Live worker directories, finalized staging directories, and the
public/privileged destinations are disjoint namespaces. A crash after either
final file is moved but before progress is committed is recovered from the
authenticated staged descriptor; existing data is never overwritten.

This module owns storage only. It never computes public tags, opens simulator
truth on behalf of actor inputs, or invents missing oracle labels.
"""

from __future__ import annotations

from dataclasses import asdict
import fcntl
import os
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from training.lg45 import corpus_format as CF
from training.lg45 import corpus_v2_admission as A
from training.lg45 import corpus_v2_labels as L


RUN_FILE = "run.json"
PROGRESS_FILE = "progress.json"
MANIFEST_FILE = "manifest.json"
PUBLIC_DIRECTORY = "public"
PRIVILEGED_DIRECTORY = "privileged"
STAGED_DIRECTORY = "queue/staged"
WORKING_DIRECTORY = "queue/working"
TAIL_DIRECTORY = "state"
LOCK_FILE = ".publication.lock"
PUBLIC_PREFIX = "public-v2-"
PRIVILEGED_PREFIX = "privileged-v2-"
TAIL_PREFIX = "chronology-tail-"
ARCHIVE_SUFFIX = ".npz"
PUBLISHER_FORMAT = "lg45-production-publisher"
PUBLISHER_VERSION = 1


class PublisherError(RuntimeError):
    """The durable production publisher cannot safely proceed."""


def public_name(sequence: int) -> str:
    return f"{PUBLIC_PREFIX}{sequence:06d}{ARCHIVE_SUFFIX}"


def privileged_name(sequence: int) -> str:
    return f"{PRIVILEGED_PREFIX}{sequence:06d}{ARCHIVE_SUFFIX}"


def tail_name(next_sequence: int) -> str:
    return f"{TAIL_PREFIX}{next_sequence:06d}{ARCHIVE_SUFFIX}"


def _tail_arrays(tail: A.ChronologyTail) -> dict[str, np.ndarray]:
    return {
        name: np.ascontiguousarray(np.asarray(value).copy())
        for name, value in asdict(tail).items()
    }


def _tail_from_arrays(arrays: Mapping[str, Any]) -> A.ChronologyTail:
    expected = set(A.ChronologyTail.__dataclass_fields__)
    if set(arrays) != expected:
        raise PublisherError(
            "chronology tail members mismatch; "
            f"missing={sorted(expected - set(arrays))}, "
            f"extra={sorted(set(arrays) - expected)}"
        )
    return A.ChronologyTail(
        **{
            name: np.ascontiguousarray(np.asarray(arrays[name]).copy())
            for name in A.ChronologyTail.__dataclass_fields__
        }
    )


def _same_tail(left: A.ChronologyTail, right: A.ChronologyTail) -> bool:
    return all(
        np.array_equal(np.asarray(getattr(left, name)), np.asarray(getattr(right, name)))
        for name in A.ChronologyTail.__dataclass_fields__
    )


def _require_sha(value: Any, name: str) -> str:
    if not isinstance(value, str) or A.SHA256_RE.fullmatch(value) is None:
        raise PublisherError(f"{name} must be a lowercase SHA-256")
    return value


def _validate_run_contract(contract: Mapping[str, Any]) -> dict[str, Any]:
    expected = {
        "behavior_registry_sha256",
        "board_exclusion_sha256",
        "board_table_sha256",
        "contract_sha256",
        "counterfactual_oracle_id",
        "format",
        "label_schema_sha256",
        "rules_sha256",
        "schema_profile",
        "source_binding_sha256",
        "stratum_registry_sha256",
        "version",
    }
    if set(contract) != expected:
        raise PublisherError(
            "run contract fields mismatch; "
            f"missing={sorted(expected - set(contract))}, "
            f"extra={sorted(set(contract) - expected)}"
        )
    fixed = {
        "format": PUBLISHER_FORMAT,
        "version": PUBLISHER_VERSION,
        "schema_profile": A.SCHEMA_PROFILE,
        "label_schema_sha256": A.label_schema_sha256(),
    }
    for name, expected_value in fixed.items():
        if contract[name] != expected_value:
            raise PublisherError(f"run contract {name} mismatch")
    for name in expected - {
        "counterfactual_oracle_id", "format", "version", "schema_profile"
    }:
        _require_sha(contract[name], name)
    oracle_id = contract["counterfactual_oracle_id"]
    if not isinstance(oracle_id, str) or (
        oracle_id != A.ORACLE_ABSENT and A.ORACLE_ID_RE.fullmatch(oracle_id) is None
    ):
        raise PublisherError("run contract counterfactual oracle ID is invalid")
    bound = {name: value for name, value in contract.items() if name != "contract_sha256"}
    if contract["contract_sha256"] != CF.sha256_bytes(CF.canonical_json(bound)):
        raise PublisherError("run contract digest does not bind its descriptor")
    return dict(contract)


def build_run_contract(
    *,
    behavior_registry_sha256: str,
    board_exclusion_sha256: str,
    board_table_sha256: str,
    counterfactual_oracle_id: str,
    rules_sha256: str,
    source_binding_sha256: str,
    stratum_registry_sha256: str,
) -> dict[str, Any]:
    descriptor = {
        "behavior_registry_sha256": _require_sha(
            behavior_registry_sha256, "behavior_registry_sha256"
        ),
        "board_exclusion_sha256": _require_sha(
            board_exclusion_sha256, "board_exclusion_sha256"
        ),
        "board_table_sha256": _require_sha(board_table_sha256, "board_table_sha256"),
        "counterfactual_oracle_id": counterfactual_oracle_id,
        "format": PUBLISHER_FORMAT,
        "label_schema_sha256": A.label_schema_sha256(),
        "rules_sha256": _require_sha(rules_sha256, "rules_sha256"),
        "schema_profile": A.SCHEMA_PROFILE,
        "source_binding_sha256": _require_sha(
            source_binding_sha256, "source_binding_sha256"
        ),
        "stratum_registry_sha256": _require_sha(
            stratum_registry_sha256, "stratum_registry_sha256"
        ),
        "version": PUBLISHER_VERSION,
    }
    descriptor["contract_sha256"] = CF.sha256_bytes(CF.canonical_json(descriptor))
    return _validate_run_contract(descriptor)


def _pair_ledger(
    public: Mapping[str, Any], privileged: Mapping[str, Any]
) -> dict[str, int]:
    actions = np.asarray(public["actions"])
    done = np.asarray(public["terminated"], dtype=bool) | np.asarray(
        public["truncated"], dtype=bool
    )
    capture_invalid = 0
    for horizon in L.CAPTURE_HORIZONS:
        capture_invalid += int(
            np.count_nonzero(
                np.asarray(privileged[f"capture_within_{horizon}_valid"]) == 0
            )
        )
    return {
        "actor_turns": int(np.prod(actions.shape[:3], dtype=np.int64)),
        "build_eligible": int(np.count_nonzero(public["build_eligible"])),
        "builds": int(np.count_nonzero(public["build_taken"])),
        "capture_invalid_count": capture_invalid,
        "complete_episodes": int(np.count_nonzero(done)),
        "recoverability_invalid_count": int(
            np.count_nonzero(privileged["latest_recoverable_tick_valid"] == 0)
        ),
    }


class ProductionPublisher:
    """Locked production-candidate root with exact resume and authentication."""

    def __init__(
        self,
        root: str | os.PathLike[str],
        contract: Mapping[str, Any],
        *,
        resume: bool,
    ) -> None:
        self.root = Path(root)
        self.contract = _validate_run_contract(contract)
        self.resume = resume
        self.lock_handle = None
        self.progress: dict[str, Any] | None = None
        self.tail: A.ChronologyTail | None = None

    def __enter__(self) -> "ProductionPublisher":
        if self.resume:
            if not self.root.is_dir() or self.root.is_symlink():
                raise PublisherError("resume root must be an existing regular directory")
        else:
            if self.root.exists() or self.root.is_symlink():
                raise PublisherError("new publisher root must not already exist")
            self.root.mkdir(parents=True)
        self.lock_handle = open(self.root / LOCK_FILE, "a+b")
        try:
            fcntl.flock(
                self.lock_handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB
            )
        except BlockingIOError as error:
            self.lock_handle.close()
            self.lock_handle = None
            raise PublisherError("publisher root is already locked") from error
        try:
            if self.resume:
                self._resume()
            else:
                self._create()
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
            raise PublisherError("publisher is not open")
        return len(self.progress["shards"])

    def _allowed_root_members(self) -> set[str]:
        return {
            LOCK_FILE,
            RUN_FILE,
            PROGRESS_FILE,
            MANIFEST_FILE,
            PUBLIC_DIRECTORY,
            PRIVILEGED_DIRECTORY,
            "queue",
            TAIL_DIRECTORY,
        }

    def _guard_root(self) -> None:
        unknown = sorted(
            path.name
            for path in self.root.iterdir()
            if path.name not in self._allowed_root_members()
        )
        if unknown:
            raise PublisherError(f"unknown publisher-root members: {unknown}")

    def _create(self) -> None:
        for name in (
            PUBLIC_DIRECTORY,
            PRIVILEGED_DIRECTORY,
            STAGED_DIRECTORY,
            WORKING_DIRECTORY,
            TAIL_DIRECTORY,
        ):
            (self.root / name).mkdir(parents=True)
        CF.write_json_atomic(
            self.root / RUN_FILE, self.contract, replace=False
        )
        self.progress = {
            "complete": False,
            "contract_sha256": self.contract["contract_sha256"],
            "format": PUBLISHER_FORMAT,
            "shards": [],
            "version": PUBLISHER_VERSION,
        }
        CF.write_json_atomic(
            self.root / PROGRESS_FILE, self.progress, replace=False
        )
        self._guard_root()

    def _resume(self) -> None:
        self._guard_root()
        persisted = _validate_run_contract(CF.load_json(self.root / RUN_FILE))
        if persisted != self.contract:
            raise PublisherError("resume contract differs from the persisted run")
        progress = CF.load_json(self.root / PROGRESS_FILE)
        if set(progress) != {
            "complete", "contract_sha256", "format", "shards", "version"
        }:
            raise PublisherError("progress fields mismatch")
        if (
            progress["format"] != PUBLISHER_FORMAT
            or progress["version"] != PUBLISHER_VERSION
            or progress["contract_sha256"] != self.contract["contract_sha256"]
            or not isinstance(progress["shards"], list)
            or type(progress["complete"]) is not bool
        ):
            raise PublisherError("progress run identity mismatch")
        self.progress = progress
        self._authenticate_published()
        # Cleanup is authorized only after the immutable run and persisted
        # progress have both matched the caller's requested contract.
        self._clean_stale_working()
        self._clean_old_tail_states()
        self._clean_verified_committed_staging()
        self._guard_inventory()

    def _entry_paths(self, sequence: int) -> tuple[Path, Path, Path]:
        return (
            self.root / PUBLIC_DIRECTORY / public_name(sequence),
            self.root / PRIVILEGED_DIRECTORY / privileged_name(sequence),
            self.root / TAIL_DIRECTORY / tail_name(sequence + 1),
        )

    def _authenticate_published(self) -> None:
        if self.progress is None:
            raise PublisherError("publisher progress is unavailable")
        prior: A.ChronologyTail | None = None
        for sequence, entry in enumerate(self.progress["shards"]):
            expected_keys = {
                "complete_labels",
                "coverage",
                "index",
                "ledger",
                "pair_sha256",
                "privileged",
                "public",
                "raw_source_sha256",
                "tail",
            }
            if not isinstance(entry, dict) or set(entry) != expected_keys:
                raise PublisherError(f"published entry {sequence} fields mismatch")
            if entry["index"] != sequence or type(entry["complete_labels"]) is not bool:
                raise PublisherError(f"published entry {sequence} identity mismatch")
            public_path, privileged_path, tail_path = self._entry_paths(sequence)
            public = CF.load_archive(
                public_path, expected_sha256=entry["public"]["sha256"]
            )
            privileged = CF.load_archive(
                privileged_path, expected_sha256=entry["privileged"]["sha256"]
            )
            metadata, computed_tail = A.validate_shard_pair(
                public,
                privileged,
                prior=prior,
                require_initial_start=sequence == 0,
                require_complete_labels=entry["complete_labels"],
            )
            self._require_pair_matches_run(metadata)
            if metadata["public"]["pair_sha256"] != entry["pair_sha256"]:
                raise PublisherError(f"published entry {sequence} pair mismatch")
            if metadata["public"]["raw_source_sha256"] != entry["raw_source_sha256"]:
                raise PublisherError(f"published entry {sequence} raw binding mismatch")
            if metadata["public"]["coverage"] != entry["coverage"]:
                raise PublisherError(f"published entry {sequence} coverage mismatch")
            if _pair_ledger(public, privileged) != entry["ledger"]:
                raise PublisherError(f"published entry {sequence} ledger mismatch")
            if (
                CF.array_payload_sha256(_tail_arrays(computed_tail))
                != entry["tail"]["payload_sha256"]
            ):
                raise PublisherError(f"published entry {sequence} tail payload mismatch")
            if sequence >= len(self.progress["shards"]) - 2:
                persisted_tail = _tail_from_arrays(
                    CF.load_archive(
                        tail_path, expected_sha256=entry["tail"]["sha256"]
                    )
                )
                if not _same_tail(computed_tail, persisted_tail):
                    raise PublisherError(f"published entry {sequence} tail mismatch")
            elif tail_path.exists() or tail_path.is_symlink():
                persisted_tail = _tail_from_arrays(
                    CF.load_archive(
                        tail_path, expected_sha256=entry["tail"]["sha256"]
                    )
                )
                if not _same_tail(computed_tail, persisted_tail):
                    raise PublisherError(f"stale chronology tail mismatch: {tail_path}")
            prior = computed_tail
        self.tail = prior

    def _require_pair_matches_run(self, metadata: Mapping[str, Any]) -> None:
        public = metadata["public"]
        privileged = metadata["privileged"]
        expected = {
            "behavior_registry_sha256": self.contract["behavior_registry_sha256"],
            "board_table_sha256": self.contract["board_table_sha256"],
            "contract_sha256": self.contract["contract_sha256"],
            "label_schema_sha256": self.contract["label_schema_sha256"],
            "rules_sha256": self.contract["rules_sha256"],
            "source_binding_sha256": self.contract["source_binding_sha256"],
            "stratum_registry_sha256": self.contract["stratum_registry_sha256"],
        }
        for name, value in expected.items():
            if public[name] != value or privileged[name] != value:
                raise PublisherError(f"pair {name} differs from the run contract")
        if (
            privileged["counterfactual_oracle_id"]
            != self.contract["counterfactual_oracle_id"]
        ):
            raise PublisherError("pair oracle ID differs from the run contract")

    def stage_pair(
        self,
        sequence: int,
        public: Mapping[str, Any],
        privileged: Mapping[str, Any],
        *,
        complete_labels: bool,
    ) -> dict[str, Any]:
        """Validate and durably stage one pair; workers may call out of order."""

        if self.progress is None or self.progress["complete"]:
            raise PublisherError("cannot stage into a finalized publisher root")
        if type(sequence) is not int or sequence < self.next_sequence:
            raise PublisherError("staged sequence precedes committed progress")
        if type(complete_labels) is not bool:
            raise PublisherError("complete_labels must be a boolean")
        metadata, computed_tail = A.validate_shard_pair(
            public,
            privileged,
            prior=self.tail if sequence == self.next_sequence else None,
            require_initial_start=sequence == 0,
            require_complete_labels=complete_labels,
        )
        self._require_pair_matches_run(metadata)
        public_metadata = metadata["public"]
        if public_metadata["shard_index"] != sequence:
            raise PublisherError("pair shard index differs from staging sequence")

        final_staging = self.root / STAGED_DIRECTORY / f"{sequence:06d}"
        if final_staging.exists() or final_staging.is_symlink():
            raise PublisherError(f"staged sequence already exists: {sequence}")
        working = self.root / WORKING_DIRECTORY / f"{sequence:06d}-{os.getpid()}"
        if working.exists() or working.is_symlink():
            raise PublisherError(f"working sequence collision: {working}")
        working.mkdir()
        try:
            public_attestation = CF.write_archive_atomic(
                working / public_name(sequence), public
            )
            privileged_attestation = CF.write_archive_atomic(
                working / privileged_name(sequence), privileged
            )
            tail_attestation = CF.write_archive_atomic(
                working / tail_name(sequence + 1), _tail_arrays(computed_tail)
            )
            descriptor = {
                "complete_labels": complete_labels,
                "contract_sha256": self.contract["contract_sha256"],
                "coverage": public_metadata["coverage"],
                "index": sequence,
                "ledger": _pair_ledger(public, privileged),
                "pair_sha256": public_metadata["pair_sha256"],
                "privileged": privileged_attestation,
                "public": public_attestation,
                "raw_source_sha256": public_metadata["raw_source_sha256"],
                "tail": tail_attestation,
            }
            CF.write_json_atomic(
                working / "descriptor.json", descriptor, replace=False
            )
            os.replace(working, final_staging)
            CF._fsync_directory(final_staging.parent)
            return descriptor
        except BaseException:
            # Leave an authenticated-or-inspectable working directory in place;
            # only resume under the exclusive lock is allowed to clean it.
            raise

    def publish_next(self) -> dict[str, Any]:
        """Publish the next consecutive staged pair, recovering partial moves."""

        if self.progress is None or self.progress["complete"]:
            raise PublisherError("cannot publish into a finalized publisher root")
        sequence = self.next_sequence
        staging = self.root / STAGED_DIRECTORY / f"{sequence:06d}"
        if not staging.is_dir() or staging.is_symlink():
            raise PublisherError(f"next staged sequence is unavailable: {sequence}")
        descriptor = CF.load_json(staging / "descriptor.json")
        expected_descriptor_keys = {
            "complete_labels",
            "contract_sha256",
            "coverage",
            "index",
            "ledger",
            "pair_sha256",
            "privileged",
            "public",
            "raw_source_sha256",
            "tail",
        }
        if set(descriptor) != expected_descriptor_keys:
            raise PublisherError("staged descriptor fields mismatch")
        if (
            descriptor["index"] != sequence
            or descriptor["contract_sha256"] != self.contract["contract_sha256"]
            or type(descriptor["complete_labels"]) is not bool
        ):
            raise PublisherError("staged descriptor identity mismatch")
        final_public, final_privileged, final_tail = self._entry_paths(sequence)
        staged_public = staging / public_name(sequence)
        staged_privileged = staging / privileged_name(sequence)
        staged_tail = staging / tail_name(sequence + 1)

        def available(staged: Path, final: Path, attestation: Mapping[str, Any]) -> Path:
            if final.is_file() and not final.is_symlink():
                if CF.file_sha256(final) != attestation["sha256"]:
                    raise PublisherError(f"partially published file collision: {final}")
                return final
            if not staged.is_file() or staged.is_symlink():
                raise PublisherError(f"staged file is missing: {staged}")
            if CF.file_sha256(staged) != attestation["sha256"]:
                raise PublisherError(f"staged file hash mismatch: {staged}")
            return staged

        public_source = available(staged_public, final_public, descriptor["public"])
        privileged_source = available(
            staged_privileged, final_privileged, descriptor["privileged"]
        )
        tail_source = available(staged_tail, final_tail, descriptor["tail"])
        public = CF.load_archive(
            public_source, expected_sha256=descriptor["public"]["sha256"]
        )
        privileged = CF.load_archive(
            privileged_source, expected_sha256=descriptor["privileged"]["sha256"]
        )
        metadata, computed_tail = A.validate_shard_pair(
            public,
            privileged,
            prior=self.tail,
            require_initial_start=sequence == 0,
            require_complete_labels=descriptor["complete_labels"],
        )
        self._require_pair_matches_run(metadata)
        persisted_tail = _tail_from_arrays(
            CF.load_archive(
                tail_source, expected_sha256=descriptor["tail"]["sha256"]
            )
        )
        if not _same_tail(computed_tail, persisted_tail):
            raise PublisherError("staged chronology tail mismatch")
        if (
            metadata["public"]["shard_index"] != sequence
            or metadata["public"]["pair_sha256"] != descriptor["pair_sha256"]
            or metadata["public"]["raw_source_sha256"]
            != descriptor["raw_source_sha256"]
            or metadata["public"]["coverage"] != descriptor["coverage"]
            or _pair_ledger(public, privileged) != descriptor["ledger"]
        ):
            raise PublisherError("staged descriptor does not bind the pair payload")

        for staged, final, attestation in (
            (staged_public, final_public, descriptor["public"]),
            (staged_privileged, final_privileged, descriptor["privileged"]),
            (staged_tail, final_tail, descriptor["tail"]),
        ):
            if final.exists():
                if final.is_symlink() or CF.file_sha256(final) != attestation["sha256"]:
                    raise PublisherError(f"final publication collision: {final}")
            else:
                os.replace(staged, final)
                CF._fsync_directory(final.parent)
        entry = {
            "complete_labels": descriptor["complete_labels"],
            "coverage": descriptor["coverage"],
            "index": sequence,
            "ledger": descriptor["ledger"],
            "pair_sha256": descriptor["pair_sha256"],
            "privileged": {
                **descriptor["privileged"],
                "path": f"{PRIVILEGED_DIRECTORY}/{privileged_name(sequence)}",
            },
            "public": {
                **descriptor["public"],
                "path": f"{PUBLIC_DIRECTORY}/{public_name(sequence)}",
            },
            "raw_source_sha256": descriptor["raw_source_sha256"],
            "tail": {
                **descriptor["tail"],
                "path": f"{TAIL_DIRECTORY}/{tail_name(sequence + 1)}",
            },
        }
        if self.progress is None:
            raise PublisherError("publisher progress is unavailable")
        self.progress = {
            **self.progress,
            "shards": [*self.progress["shards"], entry],
        }
        CF.write_json_atomic(self.root / PROGRESS_FILE, self.progress)
        self.tail = persisted_tail
        self._clean_one_staging(staging)
        self._rotate_tail_states()
        return entry

    def _clean_stale_working(self) -> None:
        root = self.root / WORKING_DIRECTORY
        if not root.is_dir() or root.is_symlink():
            raise PublisherError("working queue must be a regular directory")
        for directory in sorted(root.iterdir()):
            if not directory.is_dir() or directory.is_symlink():
                raise PublisherError(f"unexpected working-queue member: {directory}")
            for member in directory.iterdir():
                if not member.is_file() or member.is_symlink():
                    raise PublisherError(f"unsafe stale working member: {member}")
                member.unlink()
            directory.rmdir()
        CF._fsync_directory(root)

    def _clean_one_staging(self, staging: Path) -> None:
        if not staging.is_dir() or staging.is_symlink():
            raise PublisherError(f"staging cleanup target is unsafe: {staging}")
        members = list(staging.iterdir())
        if len(members) != 1 or members[0].name != "descriptor.json":
            raise PublisherError(
                f"committed staging contains unexpected members: {staging}"
            )
        if not members[0].is_file() or members[0].is_symlink():
            raise PublisherError("staged descriptor is not a regular file")
        members[0].unlink()
        staging.rmdir()
        CF._fsync_directory(staging.parent)

    def _clean_verified_committed_staging(self) -> None:
        if self.progress is None:
            raise PublisherError("publisher progress is unavailable")
        root = self.root / STAGED_DIRECTORY
        if not root.is_dir() or root.is_symlink():
            raise PublisherError("staged queue must be a regular directory")
        for staging in sorted(root.iterdir()):
            if not staging.is_dir() or staging.is_symlink():
                raise PublisherError(f"unexpected staged-queue member: {staging}")
            try:
                sequence = int(staging.name)
            except ValueError as error:
                raise PublisherError(f"invalid staged sequence directory: {staging}") from error
            if sequence >= self.next_sequence:
                continue
            entry = self.progress["shards"][sequence]
            descriptor = CF.load_json(staging / "descriptor.json")
            for kind in ("public", "privileged", "tail"):
                if descriptor.get(kind, {}).get("sha256") != entry[kind]["sha256"]:
                    raise PublisherError(
                        f"committed staged descriptor differs at {sequence}/{kind}"
                    )
            self._clean_one_staging(staging)

    def _guard_inventory(self, *, require_quiescent: bool = False) -> None:
        """Reject unknown files and authenticate a partially moved next pair."""

        if self.progress is None:
            raise PublisherError("publisher progress is unavailable")
        directories = {
            PUBLIC_DIRECTORY: self.root / PUBLIC_DIRECTORY,
            PRIVILEGED_DIRECTORY: self.root / PRIVILEGED_DIRECTORY,
            STAGED_DIRECTORY: self.root / STAGED_DIRECTORY,
            WORKING_DIRECTORY: self.root / WORKING_DIRECTORY,
            TAIL_DIRECTORY: self.root / TAIL_DIRECTORY,
        }
        for label, path in directories.items():
            if not path.is_dir() or path.is_symlink():
                raise PublisherError(f"{label} must be a regular directory")
        queue = self.root / "queue"
        if (
            not queue.is_dir()
            or queue.is_symlink()
            or {path.name for path in queue.iterdir()} != {"staged", "working"}
        ):
            raise PublisherError("publisher queue inventory mismatch")
        working = list(directories[WORKING_DIRECTORY].iterdir())
        if working:
            raise PublisherError("working queue is not empty after resume")

        published = self.next_sequence
        expected_public = {public_name(sequence) for sequence in range(published)}
        expected_privileged = {
            privileged_name(sequence) for sequence in range(published)
        }
        keep_from = max(0, published - 2)
        expected_tails = {
            tail_name(sequence + 1)
            for sequence in range(keep_from, published)
        }
        staged_root = directories[STAGED_DIRECTORY]
        staged_by_sequence: dict[int, Path] = {}
        for staging in staged_root.iterdir():
            if not staging.is_dir() or staging.is_symlink():
                raise PublisherError(
                    f"unexpected staged-queue member: {staging}"
                )
            try:
                sequence = int(staging.name)
            except ValueError as error:
                raise PublisherError(
                    f"invalid staged sequence directory: {staging}"
                ) from error
            if staging.name != f"{sequence:06d}" or sequence < published:
                raise PublisherError(
                    f"invalid staged sequence directory: {staging}"
                )
            staged_by_sequence[sequence] = staging
        if require_quiescent and staged_by_sequence:
            raise PublisherError("cannot finalize with staged shard pairs")

        partial_descriptor = None
        next_staging = staged_by_sequence.get(published)
        if next_staging is not None:
            partial_descriptor = CF.load_json(next_staging / "descriptor.json")
            expected_descriptor_keys = {
                "complete_labels",
                "contract_sha256",
                "coverage",
                "index",
                "ledger",
                "pair_sha256",
                "privileged",
                "public",
                "raw_source_sha256",
                "tail",
            }
            if (
                set(partial_descriptor) != expected_descriptor_keys
                or partial_descriptor["index"] != published
                or partial_descriptor["contract_sha256"]
                != self.contract["contract_sha256"]
            ):
                raise PublisherError("next staged descriptor identity mismatch")

        final_specs = (
            (
                directories[PUBLIC_DIRECTORY],
                expected_public,
                public_name(published),
                None if partial_descriptor is None else partial_descriptor["public"],
            ),
            (
                directories[PRIVILEGED_DIRECTORY],
                expected_privileged,
                privileged_name(published),
                (
                    None
                    if partial_descriptor is None
                    else partial_descriptor["privileged"]
                ),
            ),
            (
                directories[TAIL_DIRECTORY],
                expected_tails,
                tail_name(published + 1),
                None if partial_descriptor is None else partial_descriptor["tail"],
            ),
        )
        for directory, expected, partial_name, attestation in final_specs:
            members = list(directory.iterdir())
            if not all(path.is_file() and not path.is_symlink() for path in members):
                raise PublisherError(
                    f"unsafe final inventory member in {directory}"
                )
            actual = {path.name for path in members}
            allowed = set(expected)
            if attestation is not None:
                allowed.add(partial_name)
            if actual - allowed or expected - actual:
                raise PublisherError(
                    f"unexpected final inventory in {directory}"
                )
            partial_path = directory / partial_name
            if partial_path.exists():
                if (
                    attestation is None
                    or CF.file_sha256(partial_path) != attestation["sha256"]
                ):
                    raise PublisherError(
                        f"partially moved final is not descriptor-bound: {partial_path}"
                    )

        for sequence, staging in staged_by_sequence.items():
            descriptor = CF.load_json(staging / "descriptor.json")
            expected_names = {
                "descriptor.json",
                public_name(sequence),
                privileged_name(sequence),
                tail_name(sequence + 1),
            }
            members = list(staging.iterdir())
            if not all(path.is_file() and not path.is_symlink() for path in members):
                raise PublisherError(f"unsafe staged member: {staging}")
            actual_names = {path.name for path in members}
            if sequence == published:
                # A missing staged payload is legal only when the exact file
                # has already moved into its final namespace.
                for kind, name, directory in (
                    ("public", public_name(sequence), directories[PUBLIC_DIRECTORY]),
                    (
                        "privileged",
                        privileged_name(sequence),
                        directories[PRIVILEGED_DIRECTORY],
                    ),
                    ("tail", tail_name(sequence + 1), directories[TAIL_DIRECTORY]),
                ):
                    staged_path = staging / name
                    final_path = directory / name
                    candidates = [
                        path
                        for path in (staged_path, final_path)
                        if path.is_file() and not path.is_symlink()
                    ]
                    if len(candidates) != 1 or CF.file_sha256(
                        candidates[0]
                    ) != descriptor[kind]["sha256"]:
                        raise PublisherError(
                            f"staged/final payload is not descriptor-bound: {name}"
                        )
                if actual_names - expected_names:
                    raise PublisherError(
                        f"unexpected staged payload member: {staging}"
                    )
            elif actual_names != expected_names:
                raise PublisherError(
                    f"out-of-order staged pair is incomplete: {staging}"
                )

    def _rotate_tail_states(self) -> None:
        if self.progress is None:
            raise PublisherError("publisher progress is unavailable")
        published = len(self.progress["shards"])
        if published <= 2:
            return
        old_next_sequence = published - 2
        old_path = self.root / TAIL_DIRECTORY / tail_name(old_next_sequence)
        old_entry = self.progress["shards"][old_next_sequence - 1]
        if not old_path.is_file() or old_path.is_symlink():
            raise PublisherError(f"old chronology tail is unavailable: {old_path}")
        if CF.file_sha256(old_path) != old_entry["tail"]["sha256"]:
            raise PublisherError(f"old chronology tail hash mismatch: {old_path}")
        old_path.unlink()
        CF._fsync_directory(old_path.parent)

    def _clean_old_tail_states(self) -> None:
        if self.progress is None:
            raise PublisherError("publisher progress is unavailable")
        keep_from = max(0, len(self.progress["shards"]) - 2)
        for sequence, entry in enumerate(self.progress["shards"][:keep_from]):
            path = self.root / TAIL_DIRECTORY / tail_name(sequence + 1)
            if not path.exists() and not path.is_symlink():
                continue
            if not path.is_file() or path.is_symlink():
                raise PublisherError(f"unsafe old chronology tail: {path}")
            if CF.file_sha256(path) != entry["tail"]["sha256"]:
                raise PublisherError(f"old chronology tail hash mismatch: {path}")
            path.unlink()
        CF._fsync_directory(self.root / TAIL_DIRECTORY)

    def _aggregate_ledger(self) -> dict[str, int]:
        if self.progress is None:
            raise PublisherError("publisher progress is unavailable")
        names = {
            "actor_turns",
            "build_eligible",
            "builds",
            "capture_invalid_count",
            "complete_episodes",
            "recoverability_invalid_count",
        }
        result = {name: 0 for name in names}
        for entry in self.progress["shards"]:
            if set(entry["ledger"]) != names:
                raise PublisherError("published ledger fields mismatch")
            for name in names:
                value = entry["ledger"][name]
                if type(value) is not int or value < 0:
                    raise PublisherError(f"published ledger {name} is invalid")
                result[name] += value
        return result

    def finalize(self, evidence: Mapping[str, Any]) -> dict[str, Any]:
        """Authenticate all bytes and publish an admitted or rejected manifest."""

        if self.progress is None:
            raise PublisherError("publisher progress is unavailable")
        self._authenticate_published()
        self._guard_inventory(require_quiescent=True)
        aggregate = self._aggregate_ledger()
        expected_evidence = {
            **aggregate,
            "pair_count": len(self.progress["shards"]),
            "unfinished_lane_count": (
                0
                if self.tail is None
                else int(np.count_nonzero(~np.asarray(self.tail.boundary, dtype=bool)))
            ),
        }
        for name, value in expected_evidence.items():
            if evidence.get(name) != value:
                raise PublisherError(
                    f"admission evidence {name}={evidence.get(name)!r} "
                    f"does not match authenticated value {value}"
                )
        contract_evidence = {
            "behavior_registry_sha256": "behavior_registry_sha256",
            "board_exclusion_sha256": "board_exclusion_sha256",
            "board_table_sha256": "board_table_sha256",
            "contract_sha256": "contract_sha256",
            "counterfactual_oracle_id": "counterfactual_oracle_id",
            "label_schema_sha256": "label_schema_sha256",
            "rules_sha256": "rules_sha256",
            "source_binding_sha256": "source_binding_sha256",
            "stratum_registry_sha256": "stratum_registry_sha256",
        }
        for evidence_name, contract_name in contract_evidence.items():
            if evidence.get(evidence_name) != self.contract[contract_name]:
                raise PublisherError(
                    f"admission evidence {evidence_name} differs from the run contract"
                )
        if self.tail is None:
            raise PublisherError("cannot finalize an empty corpus")
        decision = A.evaluate_admission(evidence, final_tail=self.tail)
        if decision.admitted and not all(
            entry["complete_labels"] for entry in self.progress["shards"]
        ):
            raise PublisherError("admission cannot include incomplete-label shards")
        manifest = {
            "admission": {
                "production_admissible": decision.admitted,
                "reasons": list(decision.reasons),
            },
            "content_root": CF.content_root(self.progress["shards"]),
            "contract": self.contract,
            "evidence": dict(evidence),
            "format": PUBLISHER_FORMAT,
            "schema": A.corpus_schema_manifest(),
            "shards": self.progress["shards"],
            "version": PUBLISHER_VERSION,
        }
        manifest_path = self.root / MANIFEST_FILE
        if manifest_path.exists():
            if CF.load_json(manifest_path) != manifest:
                raise PublisherError("existing final manifest differs from authenticated state")
        else:
            CF.write_json_atomic(manifest_path, manifest, replace=False)
        self.progress = {**self.progress, "complete": True}
        CF.write_json_atomic(self.root / PROGRESS_FILE, self.progress)
        return manifest
