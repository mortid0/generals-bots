"""Durable strict-order publisher for flat complete-episode shard pairs.

The accelerator-facing spool and its episode-major compaction remain immutable.
For each authenticated compacted shard this component publishes exactly one
public archive and one separately authenticated privileged archive.  Progress
is committed only after both deterministic archives are durable.  If a crash
leaves either archive for the next sequence, exact resume recomputes the pair
from the bound source and adopts the file only when its canonical payload is
identical.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import fcntl
from pathlib import Path
import platform
import time
from typing import Any, Callable, Mapping
import zlib

import numpy as np

from training.lg45 import corpus_format as CF
from training.lg45 import corpus_v2_episode_compactor as E
from training.lg45 import corpus_v2_episode_materializer as M
from training.lg45 import corpus_v2_episode_schema as S
from training.lg45 import corpus_v2_labels as L
from training.lg45 import corpus_v2_parallel_labels as P
from training.lg45 import corpus_v2_strata as G


FORMAT = "lg45-episode-major-pair-publisher"
VERSION = 3
RUN_FILE = "run.json"
PROGRESS_FILE = "progress.json"
MANIFEST_FILE = "manifest.json"
LOCK_FILE = ".episode-pair-publication.lock"
PUBLIC_DIRECTORY = "public"
PRIVILEGED_DIRECTORY = "privileged"
PUBLIC_PREFIX = "public-episode-v3-"
PRIVILEGED_PREFIX = "privileged-episode-v3-"
ARCHIVE_SUFFIX = ".npz"
ENTRY_DOMAIN = b"generals-bots-lg45-episode-pair-entry-v3\0"
CONTENT_DOMAIN = b"generals-bots-lg45-episode-pair-content-v3\0"


class EpisodePublisherError(RuntimeError):
    """The source, output inventory, or exact-resume state is inconsistent."""


def public_name(sequence: int) -> str:
    return f"{PUBLIC_PREFIX}{sequence:06d}{ARCHIVE_SUFFIX}"


def privileged_name(sequence: int) -> str:
    return f"{PRIVILEGED_PREFIX}{sequence:06d}{ARCHIVE_SUFFIX}"


def _sha(value: Any, name: str) -> str:
    if not isinstance(value, str) or CF.SHA256_RE.fullmatch(value) is None:
        raise EpisodePublisherError(f"{name} must be a SHA-256")
    return value


def build_run_contract(
    materializer_contract: Mapping[str, Any],
    source_run: Mapping[str, Any],
    source_manifest: Mapping[str, Any],
    *,
    compress: bool,
) -> dict[str, Any]:
    materializer = M.validate_contract(materializer_contract)
    if source_run.get("format") != E.FORMAT or source_run.get("version") != E.VERSION:
        raise EpisodePublisherError("source compaction run identity mismatch")
    source_bound = {
        name: value for name, value in source_run.items() if name != "contract_sha256"
    }
    if source_run.get("contract_sha256") != CF.sha256_bytes(
        CF.canonical_json(source_bound)
    ):
        raise EpisodePublisherError("source compaction contract digest mismatch")
    expected_manifest = {
        "actor_turns",
        "complete",
        "content_root_sha256",
        "contract_sha256",
        "episode_count",
        "format",
        "manifest_sha256",
        "no_padding",
        "production_admissible",
        "purpose",
        "shard_count",
        "source_snapshot_sha256",
        "transitions",
        "version",
    }
    if not isinstance(source_manifest, Mapping) or set(source_manifest) != expected_manifest:
        raise EpisodePublisherError("source compaction manifest fields mismatch")
    manifest_bound = {
        name: value for name, value in source_manifest.items() if name != "manifest_sha256"
    }
    if (
        source_manifest["format"] != E.FORMAT
        or source_manifest["version"] != E.VERSION
        or source_manifest["complete"] is not True
        or source_manifest["no_padding"] is not True
        or source_manifest["contract_sha256"] != source_run["contract_sha256"]
        or source_manifest["manifest_sha256"]
        != CF.sha256_bytes(CF.canonical_json(manifest_bound))
    ):
        raise EpisodePublisherError("source compaction manifest identity mismatch")
    if materializer["compaction_contract_sha256"] != source_run["contract_sha256"]:
        raise EpisodePublisherError("materializer is bound to another compaction")
    source_snapshot = source_run.get("source_snapshot")
    if not isinstance(source_snapshot, Mapping):
        raise EpisodePublisherError("source compaction lacks a source snapshot")
    if (
        materializer["generation_split"] != source_snapshot.get("generation_split")
        or materializer["stratum_registry_sha256"]
        != source_snapshot.get("stratum_registry_sha256")
    ):
        raise EpisodePublisherError(
            "materializer stratum registry/split differs from compacted source"
        )
    integer_names = ("actor_turns", "episode_count", "shard_count", "transitions")
    if any(
        type(source_manifest[name]) is not int or source_manifest[name] < 0
        for name in integer_names
    ):
        raise EpisodePublisherError("source compaction totals are invalid")
    if type(compress) is not bool:
        raise EpisodePublisherError("compress must be boolean")
    root = Path(__file__).resolve().parents[2]
    descriptor = {
        "compress": compress,
        "counterfactual_oracle_id": materializer["counterfactual_oracle_id"],
        "expected_actor_turns": source_manifest["actor_turns"],
        "expected_episode_count": source_manifest["episode_count"],
        "expected_shard_count": source_manifest["shard_count"],
        "expected_transitions": source_manifest["transitions"],
        "format": FORMAT,
        "generation_split": materializer["generation_split"],
        "materializer_contract": materializer,
        "materializer_contract_sha256": materializer["contract_sha256"],
        "production_admissible": materializer["production_complete_labels"],
        "runtime": {
            "numpy": np.__version__,
            "platform": "cpu",
            "python": platform.python_version(),
            "python_implementation": platform.python_implementation(),
            "zlib_compile": zlib.ZLIB_VERSION,
            "zlib_runtime": zlib.ZLIB_RUNTIME_VERSION,
        },
        "schema_sha256": S.schema_sha256(),
        "source_sha256": {
            name: CF.file_sha256(root / name)
            for name in (
                "training/lg45/corpus_format.py",
                "training/lg45/corpus_v2_episode_publisher.py",
                "training/lg45/corpus_v2_strata.py",
            )
        },
        "source_compaction_contract_sha256": source_run["contract_sha256"],
        "source_content_root_sha256": _sha(
            source_manifest["content_root_sha256"], "source_content_root_sha256"
        ),
        "source_manifest_sha256": _sha(
            source_manifest["manifest_sha256"], "source_manifest_sha256"
        ),
        "source_snapshot_sha256": _sha(
            source_manifest["source_snapshot_sha256"], "source_snapshot_sha256"
        ),
        "stratum_registry_sha256": materializer["stratum_registry_sha256"],
        "version": VERSION,
    }
    return {
        **descriptor,
        "contract_sha256": CF.sha256_bytes(CF.canonical_json(descriptor)),
    }


def validate_run_contract(value: Mapping[str, Any]) -> dict[str, Any]:
    expected = {
        "compress",
        "contract_sha256",
        "counterfactual_oracle_id",
        "expected_actor_turns",
        "expected_episode_count",
        "expected_shard_count",
        "expected_transitions",
        "format",
        "generation_split",
        "materializer_contract",
        "materializer_contract_sha256",
        "production_admissible",
        "runtime",
        "schema_sha256",
        "source_sha256",
        "source_compaction_contract_sha256",
        "source_content_root_sha256",
        "source_manifest_sha256",
        "source_snapshot_sha256",
        "stratum_registry_sha256",
        "version",
    }
    if not isinstance(value, Mapping) or set(value) != expected:
        raise EpisodePublisherError("episode publisher contract fields mismatch")
    result = dict(value)
    if result["format"] != FORMAT or result["version"] != VERSION:
        raise EpisodePublisherError("episode publisher contract identity mismatch")
    try:
        materializer = M.validate_contract(result["materializer_contract"])
    except M.EpisodeMaterializationError as error:
        raise EpisodePublisherError(
            f"embedded materializer contract is invalid: {error}"
        ) from error
    if (
        materializer["contract_sha256"]
        != result["materializer_contract_sha256"]
        or materializer["counterfactual_oracle_id"]
        != result["counterfactual_oracle_id"]
        or materializer["production_complete_labels"]
        != result["production_admissible"]
    ):
        raise EpisodePublisherError(
            "embedded materializer identity differs from publisher binding"
        )
    for name in (
        "contract_sha256",
        "materializer_contract_sha256",
        "schema_sha256",
        "source_compaction_contract_sha256",
        "source_content_root_sha256",
        "source_manifest_sha256",
        "source_snapshot_sha256",
        "stratum_registry_sha256",
    ):
        _sha(result[name], name)
    expected_sources = {
        "training/lg45/corpus_format.py",
        "training/lg45/corpus_v2_episode_publisher.py",
        "training/lg45/corpus_v2_strata.py",
    }
    if (
        not isinstance(result["source_sha256"], dict)
        or set(result["source_sha256"]) != expected_sources
    ):
        raise EpisodePublisherError("publisher source hash fields mismatch")
    for name, digest in result["source_sha256"].items():
        _sha(digest, f"source_sha256[{name}]")
        root = Path(__file__).resolve().parents[2]
        if CF.file_sha256(root / name) != digest:
            raise EpisodePublisherError(f"publisher source hash changed: {name}")
    expected_runtime = {
        "numpy",
        "platform",
        "python",
        "python_implementation",
        "zlib_compile",
        "zlib_runtime",
    }
    if (
        not isinstance(result["runtime"], dict)
        or set(result["runtime"]) != expected_runtime
        or result["runtime"]["platform"] != "cpu"
        or any(not isinstance(item, str) or not item for item in result["runtime"].values())
    ):
        raise EpisodePublisherError("publisher runtime descriptor mismatch")
    current_runtime = {
        "numpy": np.__version__,
        "platform": "cpu",
        "python": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "zlib_compile": zlib.ZLIB_VERSION,
        "zlib_runtime": zlib.ZLIB_RUNTIME_VERSION,
    }
    if result["runtime"] != current_runtime:
        raise EpisodePublisherError("publisher runtime changed from its contract")
    for name in (
        "expected_actor_turns",
        "expected_episode_count",
        "expected_shard_count",
        "expected_transitions",
    ):
        if type(result[name]) is not int or result[name] < 0:
            raise EpisodePublisherError(f"{name} must be nonnegative")
    if type(result["compress"]) is not bool or type(result["production_admissible"]) is not bool:
        raise EpisodePublisherError("publisher Boolean contract field is invalid")
    if result["generation_split"] not in CF.SPLIT_NAMES:
        raise EpisodePublisherError("publisher generation split is invalid")
    if (
        result["generation_split"] != materializer["generation_split"]
        or result["stratum_registry_sha256"]
        != materializer["stratum_registry_sha256"]
    ):
        raise EpisodePublisherError("publisher stratum binding differs from materializer")
    bound = {name: item for name, item in result.items() if name != "contract_sha256"}
    if result["contract_sha256"] != CF.sha256_bytes(CF.canonical_json(bound)):
        raise EpisodePublisherError("episode publisher contract digest mismatch")
    return result


def _metadata(arrays: Mapping[str, Any]) -> dict[str, Any]:
    try:
        return CF.decode_metadata(np.asarray(arrays["metadata_json"]))
    except (KeyError, CF.CorpusFormatError, TypeError, ValueError) as error:
        raise EpisodePublisherError(f"invalid pair metadata: {error}") from error


def _ledger(public: Mapping[str, Any], privileged: Mapping[str, Any]) -> dict[str, int]:
    result = {
        "actor_turns": 2 * int(np.asarray(public["actions"]).shape[0]),
        "build_eligible": int(np.count_nonzero(public["build_eligible"])),
        "builds": int(np.count_nonzero(public["build_taken"])),
        "complete_episodes": int(np.asarray(public["episode_offsets"]).size - 1),
        "terminated_episodes": int(np.count_nonzero(public["terminated"])),
        "transitions": int(np.asarray(public["actions"]).shape[0]),
        "truncated_episodes": int(np.count_nonzero(public["truncated"])),
    }
    for name in (
        "territory_contact",
        "first_contact",
        "recontact",
        "deathtouch",
        "hard_draw",
        "security_opponent_banking_signal",
        "conversion_intercepts",
        "conversion_recalls",
    ):
        result[name] = int(np.count_nonzero(public[name]))
    for horizon in L.CAPTURE_HORIZONS:
        result[f"capture_within_{horizon}"] = int(
            np.count_nonzero(privileged[f"capture_within_{horizon}"])
        )
        result[f"capture_within_{horizon}_valid"] = int(
            np.count_nonzero(privileged[f"capture_within_{horizon}_valid"])
        )
    result["recoverability_valid"] = int(
        np.count_nonzero(privileged["latest_recoverable_tick_valid"])
    )
    return result


def _label_payload(public: Mapping[str, Any], privileged: Mapping[str, Any]) -> str:
    arrays = {
        **{f"public/{name}": public[name] for name in L.PUBLIC_LABEL_DTYPES},
        **{f"privileged/{name}": privileged[name] for name in L.PRIVILEGED_LABEL_DTYPES},
        **{
            f"privileged/{name}": privileged[name]
            for name in (
                "cf_unilateral_army_swing",
                "cf_unilateral_land_delta",
                "cf_general_capture",
                "cf_build_cost",
            )
        },
    }
    return CF.array_payload_sha256(arrays)


def _stratum_records(
    public: Mapping[str, Any], *, generation_split: str
) -> list[dict[str, Any]]:
    offsets = np.asarray(public["episode_offsets"], dtype=np.uint32)
    identifiers = np.asarray(public["episode_ids"], dtype=np.uint8)
    result: list[dict[str, Any]] = []
    for episode in range(offsets.size - 1):
        start = int(offsets[episode])
        stratum = np.asarray(public["generation_stratum_id"])[start]
        result.append(
            {
                "behavior_route_id": [
                    int(item)
                    for item in np.asarray(public["behavior_route_id"])[start]
                ],
                "board_id": int(np.asarray(public["pool_slot"])[start]),
                "episode_id": bytes(identifiers[episode]).hex(),
                "focal_seat": int(
                    np.asarray(public["generation_focal_seat"])[start]
                ),
                "matched_group_id": int(
                    np.asarray(public["generation_matched_group_id"])[start]
                ),
                "matched_member": int(
                    np.asarray(public["generation_matched_member"])[start]
                ),
                "provenance_id": int(
                    np.asarray(public["generation_provenance_id"])[start]
                ),
                "split": generation_split,
                "stratum_id": int(stratum[0]),
            }
        )
    return result


def _entry_descriptor(
    public: Mapping[str, Any],
    privileged: Mapping[str, Any],
    public_archive: Mapping[str, Any],
    privileged_archive: Mapping[str, Any],
    *,
    previous_entry_sha256: str | None,
) -> dict[str, Any]:
    metadata = _metadata(public)
    stratum_records = _stratum_records(
        public, generation_split=metadata["generation_split"]
    )
    descriptor = {
        "actor_turns": metadata["actor_turns"],
        "complete_labels": metadata["production_admissible"],
        "coverage": metadata["coverage"],
        "episode_count": metadata["episode_count"],
        "index": metadata["shard_index"],
        "label_payload_sha256": _label_payload(public, privileged),
        "ledger": _ledger(public, privileged),
        "pair_sha256": metadata["pair_sha256"],
        "previous_entry_sha256": previous_entry_sha256,
        "privileged": dict(privileged_archive),
        "public": dict(public_archive),
        "raw_compaction_payload_sha256": metadata[
            "raw_compaction_payload_sha256"
        ],
        "raw_compaction_sha256": metadata["raw_compaction_sha256"],
        "transitions": metadata["transition_count"],
        "stratum_records": stratum_records,
        "stratum_records_sha256": CF.sha256_bytes(
            CF.canonical_json(stratum_records)
        ),
    }
    return {
        **descriptor,
        "entry_sha256": CF.sha256_bytes(
            ENTRY_DOMAIN + CF.canonical_json(descriptor)
        ),
    }


class EpisodePairWriter:
    """Hash-chained, exact-resumable public/privileged pair writer."""

    def __init__(
        self,
        root: Path | str,
        contract: Mapping[str, Any],
        *,
        resume: bool,
    ) -> None:
        self.root = Path(root)
        self.contract = validate_run_contract(contract)
        if resume:
            if not self.root.is_dir() or self.root.is_symlink():
                raise EpisodePublisherError("resume output root is missing or unsafe")
        else:
            if self.root.exists() or self.root.is_symlink():
                raise EpisodePublisherError("fresh output root already exists")
            self.root.mkdir(parents=True)
            (self.root / PUBLIC_DIRECTORY).mkdir()
            (self.root / PRIVILEGED_DIRECTORY).mkdir()
        self._lock = open(self.root / LOCK_FILE, "a+b")
        try:
            fcntl.flock(self._lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            self._lock.close()
            raise EpisodePublisherError("episode publisher root is already locked") from error
        try:
            if resume:
                if CF.load_json(self.root / RUN_FILE) != self.contract:
                    raise EpisodePublisherError("resume publisher contract mismatch")
                self.progress = CF.load_json(self.root / PROGRESS_FILE)
            else:
                CF.write_json_atomic(self.root / RUN_FILE, self.contract, replace=False)
                self.progress = {
                    "complete": False,
                    "content_root_sha256": None,
                    "contract_sha256": self.contract["contract_sha256"],
                    "entries": [],
                    "format": FORMAT,
                    "version": VERSION,
                }
                CF.write_json_atomic(
                    self.root / PROGRESS_FILE, self.progress, replace=False
                )
            self._authenticate()
        except BaseException:
            self.close()
            raise

    def __enter__(self) -> "EpisodePairWriter":
        return self

    def __exit__(self, *_args: Any) -> None:
        self.close()

    def close(self) -> None:
        if getattr(self, "_lock", None) is not None:
            fcntl.flock(self._lock.fileno(), fcntl.LOCK_UN)
            self._lock.close()
            self._lock = None

    @property
    def next_sequence(self) -> int:
        return len(self.progress["entries"])

    @property
    def last_entry_sha256(self) -> str | None:
        if not self.progress["entries"]:
            return None
        return self.progress["entries"][-1]["entry_sha256"]

    def _paths(self, sequence: int) -> tuple[Path, Path]:
        return (
            self.root / PUBLIC_DIRECTORY / public_name(sequence),
            self.root / PRIVILEGED_DIRECTORY / privileged_name(sequence),
        )

    def _validate_pair(
        self,
        public: Mapping[str, Any],
        privileged: Mapping[str, Any],
        sequence: int,
    ) -> None:
        try:
            S.validate_pair(
                public,
                privileged,
                require_complete_labels=self.contract["production_admissible"],
            )
        except S.EpisodeSchemaError as error:
            raise EpisodePublisherError(str(error)) from error
        public_meta = _metadata(public)
        privileged_meta = _metadata(privileged)
        if (
            public_meta["contract_sha256"]
            != self.contract["materializer_contract_sha256"]
            or privileged_meta["contract_sha256"]
            != self.contract["materializer_contract_sha256"]
            or public_meta["shard_index"] != sequence
        ):
            raise EpisodePublisherError("pair differs from publisher run binding")

    def _authenticate(self) -> None:
        expected_progress = {
            "complete",
            "content_root_sha256",
            "contract_sha256",
            "entries",
            "format",
            "version",
        }
        if not isinstance(self.progress, dict) or set(self.progress) != expected_progress:
            raise EpisodePublisherError("episode publisher progress fields mismatch")
        if (
            self.progress["format"] != FORMAT
            or self.progress["version"] != VERSION
            or self.progress["contract_sha256"] != self.contract["contract_sha256"]
            or type(self.progress["complete"]) is not bool
            or not isinstance(self.progress["entries"], list)
        ):
            raise EpisodePublisherError("episode publisher progress identity mismatch")
        prior = None
        content = CF.sha256_bytes(
            CONTENT_DOMAIN + self.contract["contract_sha256"].encode("ascii")
        )
        for sequence, entry in enumerate(self.progress["entries"]):
            if (
                not isinstance(entry, dict)
                or entry.get("index") != sequence
                or entry.get("previous_entry_sha256") != prior
            ):
                raise EpisodePublisherError("episode publisher entry chain is broken")
            public_path, privileged_path = self._paths(sequence)
            public = CF.load_archive(
                public_path, expected_sha256=entry["public"]["sha256"]
            )
            privileged = CF.load_archive(
                privileged_path, expected_sha256=entry["privileged"]["sha256"]
            )
            self._validate_pair(public, privileged, sequence)
            rebuilt = _entry_descriptor(
                public,
                privileged,
                entry["public"],
                entry["privileged"],
                previous_entry_sha256=prior,
            )
            if rebuilt != entry:
                raise EpisodePublisherError("published pair differs from progress")
            prior = entry["entry_sha256"]
            content = CF.sha256_bytes(
                CONTENT_DOMAIN + content.encode("ascii") + prior.encode("ascii")
            )
        if self.next_sequence > self.contract["expected_shard_count"]:
            raise EpisodePublisherError("published more pairs than the source contains")
        if self.progress["content_root_sha256"] != (
            content if self.progress["complete"] else None
        ):
            raise EpisodePublisherError("episode publisher content root mismatch")
        self._guard_inventory()
        manifest_path = self.root / MANIFEST_FILE
        if self.progress["complete"]:
            expected = self._manifest(content)
            if CF.load_json(manifest_path) != expected:
                raise EpisodePublisherError("complete publisher manifest mismatch")
        elif manifest_path.exists() or manifest_path.is_symlink():
            if self.next_sequence != self.contract["expected_shard_count"]:
                raise EpisodePublisherError("premature publisher manifest")
            if CF.load_json(manifest_path) != self._manifest(content):
                raise EpisodePublisherError("uncommitted publisher manifest mismatch")

    def _guard_inventory(self) -> None:
        allowed_root = {
            LOCK_FILE,
            RUN_FILE,
            PROGRESS_FILE,
            MANIFEST_FILE,
            PUBLIC_DIRECTORY,
            PRIVILEGED_DIRECTORY,
        }
        unknown = {path.name for path in self.root.iterdir()} - allowed_root
        if unknown:
            raise EpisodePublisherError(f"unexpected publisher-root members: {sorted(unknown)}")
        for kind, directory, name_fn in (
            ("public", self.root / PUBLIC_DIRECTORY, public_name),
            ("privileged", self.root / PRIVILEGED_DIRECTORY, privileged_name),
        ):
            if not directory.is_dir() or directory.is_symlink():
                raise EpisodePublisherError(f"{kind} directory is missing or unsafe")
            members = list(directory.iterdir())
            if not all(path.is_file() and not path.is_symlink() for path in members):
                raise EpisodePublisherError(f"unsafe {kind} inventory member")
            committed = {name_fn(sequence) for sequence in range(self.next_sequence)}
            allowed = set(committed)
            if not self.progress["complete"] and self.next_sequence < self.contract["expected_shard_count"]:
                allowed.add(name_fn(self.next_sequence))
            actual = {path.name for path in members}
            if not committed <= actual or not actual <= allowed:
                raise EpisodePublisherError(f"unexpected {kind} archive inventory")

    def _archive(
        self, path: Path, arrays: Mapping[str, Any]
    ) -> dict[str, Any]:
        payload = CF.array_payload_sha256(arrays)
        if path.exists() or path.is_symlink():
            if path.is_symlink() or not path.is_file():
                raise EpisodePublisherError(f"unsafe next archive collision: {path}")
            existing = CF.load_archive(path)
            if CF.array_payload_sha256(existing) != payload:
                raise EpisodePublisherError(f"next archive payload collision: {path}")
            return {
                "bytes": path.stat().st_size,
                "path": path.name,
                "payload_sha256": payload,
                "sha256": CF.file_sha256(path),
            }
        return CF.write_archive_atomic(
            path, arrays, compress=self.contract["compress"]
        )

    def append(
        self,
        sequence: int,
        public: Mapping[str, Any],
        privileged: Mapping[str, Any],
        *,
        expected_raw_sha256: str,
        expected_raw_payload_sha256: str,
    ) -> dict[str, Any]:
        if self.progress["complete"]:
            raise EpisodePublisherError("cannot append to a complete publisher")
        if sequence != self.next_sequence:
            raise EpisodePublisherError("episode pairs must commit strictly in order")
        self._validate_pair(public, privileged, sequence)
        metadata = _metadata(public)
        if (
            metadata["raw_compaction_sha256"]
            != _sha(expected_raw_sha256, "expected_raw_sha256")
            or metadata["raw_compaction_payload_sha256"]
            != _sha(expected_raw_payload_sha256, "expected_raw_payload_sha256")
        ):
            raise EpisodePublisherError("pair differs from authenticated compacted source")
        public_path, privileged_path = self._paths(sequence)
        # The two namespaces are disjoint, and deterministic ZIP construction
        # is independent, so compression may safely use two CPU threads.
        with ThreadPoolExecutor(max_workers=2) as executor:
            public_future = executor.submit(self._archive, public_path, public)
            privileged_future = executor.submit(
                self._archive, privileged_path, privileged
            )
            public_archive = public_future.result()
            privileged_archive = privileged_future.result()
        entry = _entry_descriptor(
            public,
            privileged,
            public_archive,
            privileged_archive,
            previous_entry_sha256=self.last_entry_sha256,
        )
        self.progress = {
            **self.progress,
            "entries": [*self.progress["entries"], entry],
        }
        CF.write_json_atomic(self.root / PROGRESS_FILE, self.progress)
        return entry

    def _aggregate(self) -> dict[str, int]:
        result: dict[str, int] = {}
        for entry in self.progress["entries"]:
            for name, value in entry["ledger"].items():
                if type(value) is not int or value < 0:
                    raise EpisodePublisherError(f"invalid ledger value {name}")
                result[name] = result.get(name, 0) + value
        return result

    def _strata_ledger(self) -> dict[str, Any]:
        records = [
            record
            for entry in self.progress["entries"]
            for record in entry["stratum_records"]
        ]
        try:
            return G.build_ledger(
                records,
                require_complete_groups=self.contract["production_admissible"],
            )
        except G.StratumContractError as error:
            raise EpisodePublisherError(str(error)) from error

    def _manifest(self, content_root_sha256: str) -> dict[str, Any]:
        aggregate = self._aggregate()
        strata = self._strata_ledger()
        descriptor = {
            "complete": True,
            "content_root_sha256": content_root_sha256,
            "contract_sha256": self.contract["contract_sha256"],
            "counterfactual_oracle_id": self.contract["counterfactual_oracle_id"],
            "format": FORMAT,
            "ledger": aggregate,
            "strata_ledger": strata,
            "strata_ledger_sha256": strata["ledger_sha256"],
            "stratum_registry_sha256": self.contract[
                "stratum_registry_sha256"
            ],
            "no_padding": True,
            "production_admissible": self.contract["production_admissible"],
            "public_privileged_separation": True,
            "shard_count": self.next_sequence,
            "source_content_root_sha256": self.contract[
                "source_content_root_sha256"
            ],
            "version": VERSION,
        }
        return {
            **descriptor,
            "manifest_sha256": CF.sha256_bytes(CF.canonical_json(descriptor)),
        }

    def complete(self) -> dict[str, Any]:
        if self.progress["complete"]:
            return CF.load_json(self.root / MANIFEST_FILE)
        if self.next_sequence != self.contract["expected_shard_count"]:
            raise EpisodePublisherError("cannot complete before all source shards")
        aggregate = self._aggregate()
        for ledger_name, contract_name in (
            ("actor_turns", "expected_actor_turns"),
            ("complete_episodes", "expected_episode_count"),
            ("transitions", "expected_transitions"),
        ):
            if aggregate.get(ledger_name, 0) != self.contract[contract_name]:
                raise EpisodePublisherError(f"aggregate {ledger_name} differs from source")
        content = CF.sha256_bytes(
            CONTENT_DOMAIN + self.contract["contract_sha256"].encode("ascii")
        )
        for entry in self.progress["entries"]:
            content = CF.sha256_bytes(
                CONTENT_DOMAIN
                + content.encode("ascii")
                + entry["entry_sha256"].encode("ascii")
            )
        manifest = self._manifest(content)
        manifest_path = self.root / MANIFEST_FILE
        if manifest_path.exists() or manifest_path.is_symlink():
            if manifest_path.is_symlink() or CF.load_json(manifest_path) != manifest:
                raise EpisodePublisherError("publisher manifest collision")
        else:
            CF.write_json_atomic(manifest_path, manifest, replace=False)
        self.progress = {
            **self.progress,
            "complete": True,
            "content_root_sha256": content,
        }
        CF.write_json_atomic(self.root / PROGRESS_FILE, self.progress)
        return manifest


def materialize_compaction(
    source_root: Path | str,
    board_archive_path: Path | str,
    destination: Path | str,
    *,
    materializer_contract: Mapping[str, Any],
    workers: int,
    reserved_cpus: int,
    max_inflight: int | None,
    compress: bool,
    resume: bool,
    max_new_shards: int | None = None,
    on_event: Callable[[Mapping[str, Any]], None] | None = None,
    oracle_worker_spec: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Label and publish a bound complete compaction without regenerating it."""

    source_root = Path(source_root)
    source_run = CF.load_json(source_root / E.RUN_FILE)
    source_manifest = CF.load_json(source_root / E.MANIFEST_FILE)
    source_progress = CF.load_json(source_root / E.PROGRESS_FILE)
    contract = build_run_contract(
        materializer_contract, source_run, source_manifest, compress=compress
    )
    if (
        source_progress.get("complete") is not True
        or source_progress.get("contract_sha256") != source_run["contract_sha256"]
        or source_progress.get("content_root_sha256")
        != source_manifest["content_root_sha256"]
        or not isinstance(source_progress.get("entries"), list)
        or len(source_progress["entries"]) != source_manifest["shard_count"]
    ):
        raise EpisodePublisherError("source compaction progress is incomplete or mismatched")
    if max_new_shards is not None and (
        type(max_new_shards) is not int or max_new_shards < 0
    ):
        raise EpisodePublisherError("max_new_shards must be nonnegative or None")
    board_arrays = CF.load_archive(board_archive_path)
    board_payload = CF.array_payload_sha256(board_arrays)
    bound_materializer = M.validate_contract(materializer_contract)
    if board_payload != bound_materializer["board_table_sha256"]:
        raise EpisodePublisherError("board archive payload differs from materializer")
    if bound_materializer["counterfactual_oracle_id"] == "absent":
        if oracle_worker_spec is not None:
            raise EpisodePublisherError("absent oracle cannot receive a worker spec")
    else:
        if oracle_worker_spec is None:
            raise EpisodePublisherError("named oracle requires a worker spec")
        if dict(oracle_worker_spec) != bound_materializer[
            "counterfactual_oracle_worker_spec"
        ]:
            raise EpisodePublisherError(
                "oracle worker spec differs from materializer binding"
            )
        from training.lg45 import corpus_v2_exact_subset_oracle as X

        mountains = np.asarray(board_arrays.get("state_mountains"))
        if mountains.ndim != 3 or mountains.shape[0] <= 0:
            raise EpisodePublisherError("board archive lacks oracle mountains")
        oracle = X.oracle_from_worker_spec(
            oracle_worker_spec, mountains[:1]
        )
        if oracle.oracle_id != bound_materializer["counterfactual_oracle_id"]:
            raise EpisodePublisherError("oracle worker spec differs from materializer")
    telemetry: list[dict[str, Any]] = []
    with EpisodePairWriter(destination, contract, resume=resume) as writer:
        stop = contract["expected_shard_count"]
        if max_new_shards is not None:
            stop = min(stop, writer.next_sequence + max_new_shards)
        loaded: dict[int, dict[str, Any]] = {}

        def task_groups():
            for sequence in range(writer.next_sequence, stop):
                shard_started = time.perf_counter()
                source_entry = source_progress["entries"][sequence]
                if source_entry.get("sequence") != sequence:
                    raise EpisodePublisherError(
                        "source progress is not strictly ordered"
                    )
                source_archive = source_entry.get("archive")
                if not isinstance(source_archive, dict):
                    raise EpisodePublisherError(
                        "source archive attestation is missing"
                    )
                raw_path = (
                    source_root / E.SHARD_DIRECTORY / E.shard_name(sequence)
                )
                raw = CF.load_archive(
                    raw_path, expected_sha256=source_archive["sha256"]
                )
                raw_payload = CF.array_payload_sha256(raw)
                if raw_payload != source_archive["payload_sha256"]:
                    raise EpisodePublisherError(
                        "source archive payload hash mismatch"
                    )
                loaded_at = time.perf_counter()
                tasks = P.tasks_from_compacted_arrays(
                    raw,
                    board_arrays,
                    oracle_worker_spec=oracle_worker_spec,
                )
                loaded[sequence] = {
                    "loaded_at": loaded_at,
                    "raw": raw,
                    "shard_started": shard_started,
                    "source_archive": source_archive,
                    "source_bytes": raw_path.stat().st_size,
                }
                yield sequence, tasks

        if writer.next_sequence < stop:
            grouped = P.label_task_groups(
                task_groups(),
                workers=workers,
                reserved_cpus=reserved_cpus,
                max_inflight=max_inflight,
            )
            with closing(grouped):
                for sequence, results in grouped:
                    if sequence != writer.next_sequence:
                        raise EpisodePublisherError(
                            "label scheduler returned a shard out of order"
                        )
                    retained = loaded.pop(sequence, None)
                    if retained is None:
                        raise EpisodePublisherError(
                            "label scheduler returned an unknown shard"
                        )
                    raw = retained["raw"]
                    source_archive = retained["source_archive"]
                    shard_started = retained["shard_started"]
                    loaded_at = retained["loaded_at"]
                    labeled_at = time.perf_counter()
                    pair = M.assemble_engineering_pair(
                        raw,
                        results,
                        contract=bound_materializer,
                        raw_compaction_sha256=source_archive["sha256"],
                        raw_compaction_payload_sha256=source_archive[
                            "payload_sha256"
                        ],
                        shard_index=sequence,
                    )
                    assembled_at = time.perf_counter()
                    entry = writer.append(
                        sequence,
                        pair.public,
                        pair.privileged,
                        expected_raw_sha256=source_archive["sha256"],
                        expected_raw_payload_sha256=source_archive[
                            "payload_sha256"
                        ],
                    )
                    published_at = time.perf_counter()
                    event = {
                        "actor_turns": pair.actor_turns,
                        "assemble_seconds": assembled_at - labeled_at,
                        "elapsed_seconds": published_at - shard_started,
                        "episode_count": pair.episode_count,
                        "index": sequence,
                        "label_payload_sha256": entry[
                            "label_payload_sha256"
                        ],
                        "label_seconds": labeled_at - loaded_at,
                        "label_worker_cpu_seconds": sum(
                            result.elapsed_seconds for result in results
                        ),
                        "label_worker_root_sha256": pair.label_root_sha256,
                        "load_seconds": loaded_at - shard_started,
                        "output_bytes": entry["public"]["bytes"]
                        + entry["privileged"]["bytes"],
                        "pair_sha256": pair.pair_sha256,
                        "persistent_worker_pool": True,
                        "publish_seconds": published_at - assembled_at,
                        "recoverability_valid": int(
                            np.count_nonzero(
                                pair.privileged[
                                    "latest_recoverable_tick_valid"
                                ]
                            )
                        ),
                        "scheduler_version": P.VERSION,
                        "source_bytes": retained["source_bytes"],
                        "throughput_actor_turns_per_second": pair.actor_turns
                        / (published_at - shard_started),
                        "transitions": pair.transitions,
                    }
                    telemetry.append(event)
                    if on_event is not None:
                        on_event(event)
        if loaded:
            raise EpisodePublisherError(
                "label scheduler left authenticated raw shards buffered"
            )
        manifest = (
            writer.complete()
            if writer.next_sequence == contract["expected_shard_count"]
            else None
        )
        progress = dict(writer.progress)
    return {
        "contract": contract,
        "manifest": manifest,
        "progress": progress,
        "telemetry": telemetry,
    }


__all__ = [
    "EpisodePairWriter",
    "EpisodePublisherError",
    "FORMAT",
    "VERSION",
    "build_run_contract",
    "materialize_compaction",
    "privileged_name",
    "public_name",
    "validate_run_contract",
]
