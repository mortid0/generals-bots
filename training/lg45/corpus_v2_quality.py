"""Read-only, fail-closed quality audit for LG-45 production-v2 corpora.

The rollout spool, no-padding compactor, and episode-pair publisher are durable
writers.  This module is deliberately not another writer: it opens none of
their locks, adopts no crash files, acknowledges no source chunks, and never
repairs an input.  It authenticates their persisted contracts and hash chains,
deep-validates only the requested immutable shard scope, and writes one
separate digest-bound JSON report.

The three supported scopes are:

* ``shard``: one publisher/compaction shard and all source chunks it cites;
* ``million``: consecutive shards covering at least one million actor-turns;
* ``final``: every shard in one or more complete split publishers.

Only ``final`` is allowed to claim a production admission result.  Missing
evidence is never inferred.  In particular, the behavior-registry digest must
be supplied explicitly for the frozen admission evaluator.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
import os
from pathlib import Path
import resource
import sys
import time
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from training.lg45 import corpus_format as CF
from training.lg45 import corpus_v2_admission as A
from training.lg45 import corpus_v2_episode_compactor as E
from training.lg45 import corpus_v2_episode_publisher as P
from training.lg45 import corpus_v2_episode_schema as ES
from training.lg45 import corpus_v2_labels as L
from training.lg45 import corpus_v2_matched_compactor as MC
from training.lg45 import corpus_v2_matched_source as M
from training.lg45 import corpus_v2_spool as S
from training.lg45 import corpus_v2_strata as G


REPORT_FORMAT = "lg45-production-v2-quality-report"
REPORT_VERSION = 3
REPORT_MODES = frozenset({"shard", "million", "final"})
MILLION_ACTOR_TURNS = 1_000_000
PROJECTION_TURNS = (5_000_000, 10_000_000, 50_000_000)
REPORT_DOMAIN = b"generals-bots-lg45-quality-report-v3\0"
AGGREGATE_DOMAIN = b"generals-bots-lg45-quality-aggregate-v1\0"

_DIRECTIONS = np.asarray(((-1, 0), (1, 0), (0, -1), (0, 1)), dtype=np.int16)
_BOARD_STATE_FIELDS = (
    "armies",
    "ownership",
    "ownership_neutral",
    "generals",
    "castles",
    "mountains",
    "passable",
    "general_positions",
    "grid_dims",
    "time",
    "winner",
    "pool_idx",
)
_BOARD_PUBLIC_MEMBERS = frozenset(
    {"metadata_json", "pool_slot", "board_sha256", "candidate_index", "grid_dims"}
)
_BOARD_PRIVILEGED_MEMBERS = frozenset(
    {"metadata_json", *{f"state_{name}" for name in _BOARD_STATE_FIELDS}}
)
_SHA_FIELDS = frozenset(
    {
        "label_schema_sha256",
        "rules_sha256",
        "source_binding_sha256",
        "stratum_registry_sha256",
    }
)
_DRIFT_RATE_FIELDS = (
    "move_rate",
    "pass_rate",
    "build_rate",
    "build_eligible_rate",
    "termination_rate",
    "truncation_rate",
    "territory_contact_rate",
    "first_contact_rate",
    "recontact_rate",
    "deathtouch_frame_rate",
    "visible_general_touch_rate",
)
_ADVISORY_GATES = {
    "frontier_move_rate": (">=", 0.75),
    "builder_pass_rate": ("<=", 0.50),
    "builder_builds_per_million": (">=", 500.0),
    "first_build_turn_110_180_fraction": (">=", 0.60),
    "first_build_distance_6_9_fraction": (">=", 0.60),
    "terminations_per_million": (">=", 10.0),
    "deathtouch_terminations_per_million": (">=", 5.0),
}


class CorpusQualityError(RuntimeError):
    """An input cannot support the requested quality claim."""


@dataclass(frozen=True)
class PipelinePaths:
    """Four immutable roots comprising one generated split pipeline."""

    source_root: Path
    compaction_root: Path
    publisher_root: Path
    board_root: Path

    @classmethod
    def from_values(
        cls,
        source_root: str | os.PathLike[str],
        compaction_root: str | os.PathLike[str],
        publisher_root: str | os.PathLike[str],
        board_root: str | os.PathLike[str],
    ) -> "PipelinePaths":
        return cls(
            Path(source_root).resolve(),
            Path(compaction_root).resolve(),
            Path(publisher_root).resolve(),
            Path(board_root).resolve(),
        )

    def to_dict(self) -> dict[str, str]:
        return {
            "board_root": str(self.board_root),
            "compaction_root": str(self.compaction_root),
            "publisher_root": str(self.publisher_root),
            "source_root": str(self.source_root),
        }


@dataclass(frozen=True)
class BoardTable:
    root: Path
    split: str
    digests: tuple[str, ...]
    mountains: np.ndarray
    general_positions: np.ndarray
    grid_dims: np.ndarray
    payload_sha256: str
    archive_bytes: int
    attestation: dict[str, Any]
    metadata_bytes: int = 0


@dataclass(frozen=True)
class PublisherHeader:
    root: Path
    contract: dict[str, Any]
    progress: dict[str, Any]


def _regular_directory(path: Path, name: str) -> Path:
    if not path.is_dir() or path.is_symlink():
        raise CorpusQualityError(f"{name} is missing, not a directory, or a symlink: {path}")
    return path


def _regular_file(path: Path, name: str) -> Path:
    if not path.is_file() or path.is_symlink():
        raise CorpusQualityError(f"{name} is missing, not a file, or a symlink: {path}")
    return path


def _sha(value: Any, name: str) -> str:
    if not isinstance(value, str) or CF.SHA256_RE.fullmatch(value) is None:
        raise CorpusQualityError(f"{name} is not a lowercase SHA-256")
    return value


def _nonnegative(value: Any, name: str) -> int:
    if type(value) is not int or value < 0:
        raise CorpusQualityError(f"{name} must be a nonnegative integer")
    return value


def _diskstats() -> dict[str, dict[str, int]]:
    """Read Linux NVMe counters without invoking or changing the I/O stack."""

    path = Path("/proc/diskstats")
    if not path.is_file():
        return {}
    result: dict[str, dict[str, int]] = {}
    try:
        lines = path.read_text(encoding="ascii").splitlines()
    except OSError:
        return {}
    for line in lines:
        fields = line.split()
        if len(fields) < 14:
            continue
        device = fields[2]
        if not device.startswith("nvme") or "p" in device:
            continue
        try:
            result[device] = {
                "completed_reads": int(fields[3]),
                "completed_writes": int(fields[7]),
                "in_flight": int(fields[11]),
                "io_milliseconds": int(fields[12]),
                "read_sectors": int(fields[5]),
                "weighted_io_milliseconds": int(fields[13]),
                "write_sectors": int(fields[9]),
            }
        except ValueError:
            continue
    return result


def _sensor_values() -> dict[str, Any]:
    temperatures: dict[str, float] = {}
    for path in sorted(Path("/sys/class/thermal").glob("thermal_zone*/temp")):
        try:
            raw = int(path.read_text(encoding="ascii").strip())
            type_path = path.parent / "type"
            label = (
                type_path.read_text(encoding="ascii").strip()
                if type_path.is_file()
                else path.parent.name
            )
            temperatures[f"{path.parent.name}:{label}"] = raw / 1000.0
        except (OSError, UnicodeError, ValueError):
            continue
    for path in sorted(Path("/sys/class/hwmon").glob("hwmon*/temp*_input")):
        try:
            raw = int(path.read_text(encoding="ascii").strip())
            label_path = path.with_name(path.name.replace("_input", "_label"))
            label = (
                label_path.read_text(encoding="ascii").strip()
                if label_path.is_file()
                else path.stem
            )
            temperatures[f"{path.parent.name}:{label}"] = raw / 1000.0
        except (OSError, UnicodeError, ValueError):
            continue
    throttle: dict[str, int] = {}
    throttle_root = Path("/sys/devices/system/cpu")
    for path in sorted(throttle_root.glob("cpu*/thermal_throttle/*throttle_count")):
        try:
            throttle[str(path.relative_to(throttle_root))] = int(
                path.read_text(encoding="ascii").strip()
            )
        except (OSError, UnicodeError, ValueError):
            continue
    return {
        "temperatures_celsius": temperatures or None,
        "thermal_throttle_counts": throttle or None,
    }


def _runtime_start() -> dict[str, Any]:
    try:
        affinity = sorted(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        affinity = None
    return {
        "affinity": affinity,
        "disk": _diskstats(),
        "monotonic": time.perf_counter(),
        "sensors": _sensor_values(),
    }


def _runtime_finish(start: Mapping[str, Any], actor_turns: int) -> dict[str, Any]:
    elapsed = max(0.0, time.perf_counter() - float(start["monotonic"]))
    disk_after = _diskstats()
    disk_delta: dict[str, Any] = {}
    for device in sorted(set(start["disk"]) | set(disk_after)):
        before = start["disk"].get(device, {})
        after = disk_after.get(device, {})
        disk_delta[device] = {
            name: int(after.get(name, 0) - before.get(name, 0))
            for name in sorted(set(before) | set(after))
            if name != "in_flight"
        }
        disk_delta[device]["in_flight_start"] = before.get("in_flight")
        disk_delta[device]["in_flight_end"] = after.get("in_flight")
    usage = resource.getrusage(resource.RUSAGE_SELF)
    return {
        "cpu_affinity": start["affinity"],
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "elapsed_seconds": float(elapsed),
        "gpu_used": False,
        "jax_platforms": os.environ.get("JAX_PLATFORMS"),
        "jax_runtime_imported": any(
            name == "jax"
            or name.startswith("jax.")
            or name == "jaxlib"
            or name.startswith("jaxlib.")
            for name in sys.modules
        ),
        "max_rss_bytes": int(usage.ru_maxrss * 1024),
        "nvme_diskstats_delta": disk_delta or None,
        "observed_workers": 1,
        "sensors_at_end": _sensor_values(),
        "sensors_at_start": start["sensors"],
        "thread_environment": {
            name: os.environ.get(name)
            for name in (
                "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS",
            )
        },
        "throughput_actor_turns_per_second": float(actor_turns / elapsed)
        if elapsed > 0
        else None,
    }


def _evaluate_advisory(coverage: Mapping[str, Any]) -> dict[str, Any]:
    operands = {
        "frontier_move_rate": coverage["frontier"]["move_rate"],
        "builder_pass_rate": coverage["builders"]["pass_rate"],
        "builder_builds_per_million": coverage["builders"]["builds_per_million"],
        "first_build_turn_110_180_fraction": coverage["first_builds"][
            "turn_110_180_fraction"
        ],
        "first_build_distance_6_9_fraction": coverage["first_builds"][
            "distance_6_9_fraction"
        ],
        "terminations_per_million": coverage["terminations"][
            "per_million_actor_turns"
        ],
        "deathtouch_terminations_per_million": coverage["terminations"][
            "visible_general_touch_per_million_actor_turns"
        ],
    }
    checks: dict[str, Any] = {}
    for name, actual in operands.items():
        operator, threshold = _ADVISORY_GATES[name]
        passed = actual >= threshold if operator == ">=" else actual <= threshold
        checks[name] = {
            "actual": float(actual),
            "operator": operator,
            "passed": bool(passed),
            "threshold": float(threshold),
        }
    return {
        "advisory": True,
        "checks": checks,
        "passed": all(value["passed"] for value in checks.values()),
    }


def _descriptor_digest(value: Mapping[str, Any], field: str, *, domain: bytes = b"") -> None:
    expected = _sha(value.get(field), field)
    descriptor = {name: item for name, item in value.items() if name != field}
    actual = CF.sha256_bytes(domain + CF.canonical_json(descriptor))
    if actual != expected:
        raise CorpusQualityError(f"{field} does not bind its descriptor")


def bind_report(descriptor: Mapping[str, Any]) -> dict[str, Any]:
    """Return a canonical self-authenticating report object."""

    if "report_sha256" in descriptor:
        raise CorpusQualityError("an unsigned report descriptor cannot contain report_sha256")
    normalized = dict(descriptor)
    digest = CF.sha256_bytes(REPORT_DOMAIN + CF.canonical_json(normalized))
    return {**normalized, "report_sha256": digest}


def validate_report(value: Mapping[str, Any]) -> dict[str, Any]:
    """Authenticate a prior digest-bound QA report before reading its metrics."""

    if not isinstance(value, Mapping):
        raise CorpusQualityError("prior QA report must be a JSON object")
    report = dict(value)
    if report.get("format") != REPORT_FORMAT or report.get("version") != REPORT_VERSION:
        raise CorpusQualityError("prior QA report identity mismatch")
    expected = _sha(report.get("report_sha256"), "prior report_sha256")
    descriptor = {name: item for name, item in report.items() if name != "report_sha256"}
    actual = CF.sha256_bytes(REPORT_DOMAIN + CF.canonical_json(descriptor))
    if actual != expected:
        raise CorpusQualityError("prior QA report digest mismatch")
    return report


def write_report_atomic(
    path: str | os.PathLike[str], report: Mapping[str, Any]
) -> str:
    """Write exactly one immutable report outside the audited corpus roots."""

    checked = validate_report(report)
    destination = Path(path)
    if destination.exists() or destination.is_symlink():
        raise CorpusQualityError(f"QA report destination already exists: {destination}")
    CF.write_json_atomic(destination, checked, replace=False)
    return CF.file_sha256(destination)


def _load_publisher_header(root: Path) -> PublisherHeader:
    _regular_directory(root, "publisher root")
    try:
        contract = P.validate_run_contract(CF.load_json(_regular_file(root / P.RUN_FILE, "publisher run")))
    except (CF.CorpusFormatError, P.EpisodePublisherError, OSError, ValueError) as error:
        raise CorpusQualityError(f"publisher contract authentication failed: {error}") from error
    progress = CF.load_json(_regular_file(root / P.PROGRESS_FILE, "publisher progress"))
    expected = {
        "complete",
        "content_root_sha256",
        "contract_sha256",
        "entries",
        "format",
        "version",
    }
    if not isinstance(progress, dict) or set(progress) != expected:
        raise CorpusQualityError("publisher progress fields mismatch")
    if (
        progress["format"] != P.FORMAT
        or progress["version"] != P.VERSION
        or progress["contract_sha256"] != contract["contract_sha256"]
        or type(progress["complete"]) is not bool
        or not isinstance(progress["entries"], list)
    ):
        raise CorpusQualityError("publisher progress identity mismatch")
    return PublisherHeader(root, contract, progress)


def select_scope(
    headers: Sequence[PublisherHeader],
    *,
    mode: str,
    shard_index: int | None,
    start_shard: int,
) -> tuple[tuple[int, ...], ...]:
    """Choose a deterministic deep-validation scope from authenticated ledgers."""

    if mode not in REPORT_MODES:
        raise CorpusQualityError(f"unknown QA mode {mode!r}")
    if type(start_shard) is not int or start_shard < 0:
        raise CorpusQualityError("start_shard must be a nonnegative integer")
    if mode in ("shard", "million") and len(headers) != 1:
        raise CorpusQualityError(f"{mode} mode requires exactly one pipeline")
    if mode == "shard":
        if type(shard_index) is not int or shard_index < 0:
            raise CorpusQualityError("shard mode requires a nonnegative shard_index")
        entries = headers[0].progress["entries"]
        if shard_index >= len(entries):
            raise CorpusQualityError("requested shard has not been committed")
        return ((shard_index,),)
    if shard_index is not None:
        raise CorpusQualityError("shard_index is valid only in shard mode")
    if mode == "million":
        entries = headers[0].progress["entries"]
        if start_shard >= len(entries):
            raise CorpusQualityError("million-mode start shard has not been committed")
        selected: list[int] = []
        turns = 0
        for index in range(start_shard, len(entries)):
            entry = entries[index]
            selected.append(index)
            turns += _nonnegative(entry.get("actor_turns"), f"publisher entry {index} actor_turns")
            if turns >= MILLION_ACTOR_TURNS:
                break
        return (tuple(selected),)
    if start_shard != 0:
        raise CorpusQualityError("final mode does not accept start_shard")
    return tuple(tuple(range(len(header.progress["entries"]))) for header in headers)


def authenticate_board_table(
    root: Path,
    *,
    expected_payload_sha256: str,
    generation_split: str,
    heldout_digests: frozenset[str],
) -> BoardTable:
    """Authenticate a public/privileged board pair and recompute every digest."""

    _regular_directory(root, "board root")
    attestation_path = _regular_file(root / "boards.json", "board attestation")
    attestation = CF.load_json(attestation_path)
    expected_attestation = {
        "board_count",
        "board_digest_root",
        "pair_sha256",
        "privileged",
        "public",
    }
    if not isinstance(attestation, dict) or set(attestation) != expected_attestation:
        raise CorpusQualityError("board attestation fields mismatch")
    count = _nonnegative(attestation["board_count"], "board_count")
    for kind in ("public", "privileged"):
        item = attestation[kind]
        if not isinstance(item, dict) or set(item) != {"bytes", "path", "payload_sha256", "sha256"}:
            raise CorpusQualityError(f"board {kind} archive attestation fields mismatch")
        _nonnegative(item["bytes"], f"board {kind} bytes")
        _sha(item["payload_sha256"], f"board {kind} payload_sha256")
        _sha(item["sha256"], f"board {kind} sha256")
    public_path = _regular_file(root / attestation["public"]["path"], "public board archive")
    privileged_path = _regular_file(
        root / attestation["privileged"]["path"], "privileged board archive"
    )
    if public_path.parent != root or privileged_path.parent != root:
        raise CorpusQualityError("board archive path escapes the board root")
    if public_path.name != "boards-public.npz" or privileged_path.name != "boards-privileged.npz":
        raise CorpusQualityError("board attestation names differ from board-format v1")
    public = CF.load_archive(public_path, expected_sha256=attestation["public"]["sha256"])
    privileged = CF.load_archive(
        privileged_path, expected_sha256=attestation["privileged"]["sha256"]
    )
    for kind, arrays in (("public", public), ("privileged", privileged)):
        actual_payload = CF.array_payload_sha256(arrays)
        if actual_payload != attestation[kind]["payload_sha256"]:
            raise CorpusQualityError(f"board {kind} payload digest mismatch")
    if CF.array_payload_sha256(privileged) != _sha(
        expected_payload_sha256, "materializer board_table_sha256"
    ):
        raise CorpusQualityError("board table differs from the materializer contract")
    if set(public) != set(_BOARD_PUBLIC_MEMBERS) or set(privileged) != set(
        _BOARD_PRIVILEGED_MEMBERS
    ):
        raise CorpusQualityError("board archive members differ from board-format v1")
    public_meta = CF.decode_metadata(public["metadata_json"])
    private_meta = CF.decode_metadata(privileged["metadata_json"])
    common = {
        "contract_sha256": public_meta.get("contract_sha256"),
        "format": CF.BOARD_FORMAT,
        "pair_sha256": attestation["pair_sha256"],
        "version": CF.BOARD_FORMAT_VERSION,
    }
    if public_meta != {**common, "kind": "public"} or private_meta != {
        **common,
        "kind": "privileged",
    }:
        raise CorpusQualityError("board archive metadata binding mismatch")
    pool_slot = np.asarray(public["pool_slot"])
    digests_raw = np.asarray(public["board_sha256"])
    dims_public = np.asarray(public["grid_dims"])
    if (
        pool_slot.dtype != np.uint32
        or pool_slot.shape != (count,)
        or not np.array_equal(pool_slot, np.arange(count, dtype=np.uint32))
        or digests_raw.dtype.kind != "S"
        or digests_raw.shape != (count,)
        or dims_public.dtype != np.uint8
        or dims_public.shape != (count, 2)
    ):
        raise CorpusQualityError("public board table axes/dtypes are invalid")
    digests = tuple(value.decode("ascii") for value in digests_raw)
    if len(set(digests)) != count or any(CF.SHA256_RE.fullmatch(value) is None for value in digests):
        raise CorpusQualityError("board digests are invalid or duplicated")
    mountains = np.asarray(privileged["state_mountains"])
    generals = np.asarray(privileged["state_general_positions"])
    dims = np.asarray(privileged["state_grid_dims"])
    if (
        mountains.dtype != bool
        or mountains.ndim != 3
        or mountains.shape[0] != count
        or generals.dtype.kind not in "iu"
        or generals.shape != (count, 2, 2)
        or dims.dtype.kind not in "iu"
        or dims.shape != (count, 2)
        or not np.array_equal(dims.astype(np.uint8), dims_public)
    ):
        raise CorpusQualityError("privileged board truth axes/dtypes are invalid")
    if np.asarray(privileged["state_passable"]).dtype != bool or not np.array_equal(
        np.asarray(privileged["state_passable"]), ~mountains
    ):
        raise CorpusQualityError("board passable mask differs from mountains")
    general_mask = np.asarray(privileged["state_generals"])
    if general_mask.dtype != bool or general_mask.shape != mountains.shape:
        raise CorpusQualityError("board general mask is invalid")
    recomputed: list[str] = []
    for index in range(count):
        height, width = (int(value) for value in dims[index])
        if not (1 <= height <= mountains.shape[1] and 1 <= width <= mountains.shape[2]):
            raise CorpusQualityError("board active dimensions leave the stored canvas")
        expected_general = np.zeros(mountains.shape[1:], dtype=bool)
        for row, column in generals[index]:
            if not (0 <= int(row) < height and 0 <= int(column) < width):
                raise CorpusQualityError("board general lies outside its active rectangle")
            expected_general[int(row), int(column)] = True
        if not np.array_equal(general_mask[index], expected_general):
            raise CorpusQualityError("board general mask differs from positions")
        recomputed.append(
            CF.canonical_board_sha256(mountains[index], generals[index], dims[index])
        )
    if tuple(recomputed) != digests:
        raise CorpusQualityError("canonical board digests differ from privileged truth")
    if CF.board_digest_root(digests) != attestation["board_digest_root"]:
        raise CorpusQualityError("board digest root mismatch")
    if any(CF.split_for_board(value) != generation_split for value in digests):
        raise CorpusQualityError("board table crosses its declared natural split")
    overlap = sorted(set(digests) & set(heldout_digests))
    if overlap:
        raise CorpusQualityError(
            f"board table overlaps the held-out union ({len(overlap)} boards)"
        )
    return BoardTable(
        root=root,
        split=generation_split,
        digests=digests,
        mountains=np.ascontiguousarray(mountains),
        general_positions=np.ascontiguousarray(generals),
        grid_dims=np.ascontiguousarray(dims),
        payload_sha256=expected_payload_sha256,
        archive_bytes=int(attestation["public"]["bytes"] + attestation["privileged"]["bytes"]),
        attestation=dict(attestation),
        metadata_bytes=attestation_path.stat().st_size,
    )


def _authenticate_replay_source(root: Path) -> dict[str, Any]:
    """Authenticate a non-production replay spool for diagnostic use only."""

    _regular_directory(root, "source spool root")
    try:
        contract = S._validate_contract(CF.load_json(_regular_file(root / S.RUN_FILE, "source run")))
    except (CF.CorpusFormatError, S.SpoolContractError, OSError, ValueError) as error:
        raise CorpusQualityError(f"source contract authentication failed: {error}") from error
    progress = CF.load_json(_regular_file(root / S.PROGRESS_FILE, "source progress"))
    expected_progress = {
        "complete_episodes",
        "contract_sha256",
        "format",
        "indexes",
        "last_index_sha256",
        "materializations",
        "ready_through",
        "tail",
        "version",
    }
    if not isinstance(progress, dict) or set(progress) != expected_progress:
        raise CorpusQualityError("source progress fields mismatch")
    if (
        progress["format"] != S.SPOOL_FORMAT
        or progress["version"] != S.SPOOL_VERSION
        or progress["contract_sha256"] != contract["contract_sha256"]
        or not isinstance(progress["indexes"], list)
        or not isinstance(progress["materializations"], list)
    ):
        raise CorpusQualityError("source progress identity mismatch")
    _nonnegative(progress["complete_episodes"], "source complete_episodes")
    if type(progress["ready_through"]) is not int:
        raise CorpusQualityError("source ready_through must be an integer")
    try:
        S._tail_from_json(progress["tail"], contract["lanes"])
    except S.SpoolContractError as error:
        raise CorpusQualityError(f"source tail is invalid: {error}") from error
    previous: str | None = None
    completed = 0
    expected_tail = S._tail_to_json(S.SpoolTail.empty(contract["lanes"]))
    descriptors: list[dict[str, Any]] = []
    archive_bytes = 0
    for sequence, entry in enumerate(progress["indexes"]):
        expected_entry = {
            "chunk_payload_sha256",
            "chunk_sha256",
            "complete_episodes",
            "index_sha256",
            "ready_through",
            "sequence",
        }
        if not isinstance(entry, dict) or set(entry) != expected_entry or entry["sequence"] != sequence:
            raise CorpusQualityError("source progress index chain fields/order mismatch")
        index_path = _regular_file(
            root / S.INDEX_DIRECTORY / S.index_name(sequence),
            f"source index {sequence}",
        )
        if CF.file_sha256(index_path) != _sha(entry["index_sha256"], "source index_sha256"):
            raise CorpusQualityError(f"source index hash mismatch at {sequence}")
        descriptor = CF.load_json(index_path)
        expected_descriptor = {
            "chunk",
            "complete_episodes",
            "contract_sha256",
            "format",
            "index",
            "previous_index_sha256",
            "ready_through",
            "tail",
            "version",
        }
        if not isinstance(descriptor, dict) or set(descriptor) != expected_descriptor:
            raise CorpusQualityError(f"source index descriptor fields mismatch at {sequence}")
        if (
            descriptor["format"] != S.SPOOL_FORMAT
            or descriptor["version"] != S.SPOOL_VERSION
            or descriptor["contract_sha256"] != contract["contract_sha256"]
            or descriptor["index"] != sequence
            or descriptor["previous_index_sha256"] != previous
            or not isinstance(descriptor["complete_episodes"], list)
            or type(descriptor["ready_through"]) is not int
        ):
            raise CorpusQualityError(f"source index identity/hash chain mismatch at {sequence}")
        chunk = descriptor["chunk"]
        if not isinstance(chunk, dict) or set(chunk) != {"bytes", "path", "payload_sha256", "sha256"}:
            raise CorpusQualityError(f"source chunk attestation fields mismatch at {sequence}")
        archive_bytes += _nonnegative(chunk["bytes"], "source chunk bytes")
        if chunk["path"] != f"{S.CHUNK_DIRECTORY}/{S.chunk_name(sequence)}":
            raise CorpusQualityError(f"source chunk path differs from sequence {sequence}")
        if (
            chunk["sha256"] != entry["chunk_sha256"]
            or chunk["payload_sha256"] != entry["chunk_payload_sha256"]
            or descriptor["ready_through"] != entry["ready_through"]
            or len(descriptor["complete_episodes"]) != entry["complete_episodes"]
        ):
            raise CorpusQualityError(f"source progress/index binding mismatch at {sequence}")
        chunk_path = root / chunk["path"]
        materialized_through = len(progress["materializations"]) - 1
        if sequence > materialized_through:
            _regular_file(chunk_path, f"retained source chunk {sequence}")
        completed += len(descriptor["complete_episodes"])
        expected_tail = descriptor["tail"]
        previous = entry["index_sha256"]
        descriptors.append(descriptor)
    if progress["last_index_sha256"] != previous or progress["tail"] != expected_tail:
        raise CorpusQualityError("source progress tail/last-index binding mismatch")
    if progress["complete_episodes"] != completed:
        raise CorpusQualityError("source complete-episode ledger mismatch")
    expected_ready = -1 if not progress["indexes"] else progress["indexes"][-1]["ready_through"]
    if progress["ready_through"] != expected_ready:
        raise CorpusQualityError("source ready watermark mismatch")
    for sequence, item in enumerate(progress["materializations"]):
        if (
            not isinstance(item, dict)
            or set(item) != {"production_pair_sha256", "sequence"}
            or item["sequence"] != sequence
        ):
            raise CorpusQualityError("source materialization ledger is not consecutive")
        _sha(item["production_pair_sha256"], "source production_pair_sha256")
    if len(progress["materializations"]) - 1 > progress["ready_through"]:
        raise CorpusQualityError("source materialization exceeds its ready watermark")
    snapshot_descriptor = {
        "chunks": [
            {
                "chunk_payload_sha256": entry["chunk_payload_sha256"],
                "chunk_sha256": entry["chunk_sha256"],
                "index_sha256": entry["index_sha256"],
                "sequence": entry["sequence"],
            }
            for entry in progress["indexes"]
        ],
        "complete_episodes": progress["complete_episodes"],
        "last_index_sha256": progress["last_index_sha256"],
        "materialized_through": len(progress["materializations"]) - 1,
        "next_sequence": len(progress["indexes"]),
        "spool_contract_sha256": contract["contract_sha256"],
        "generation_split": contract["generation_split"],
        "stratum_registry_sha256": contract["stratum_registry_sha256"],
    }
    snapshot = {
        **snapshot_descriptor,
        "snapshot_sha256": CF.sha256_bytes(CF.canonical_json(snapshot_descriptor)),
    }
    return {
        "archive_bytes": archive_bytes,
        "contract": contract,
        "descriptors": descriptors,
        "manifest": None,
        "production_bound": False,
        "progress": progress,
        "raw_actor_turns": 2
        * contract["chunk_steps"]
        * contract["lanes"]
        * len(progress["indexes"]),
        "root": root,
        "snapshot": snapshot,
        "source_kind": S.SPOOL_FORMAT,
    }


def _authenticate_matched_source(root: Path) -> dict[str, Any]:
    """Authenticate the exhaustive atomic production source without locking it."""

    _regular_directory(root, "matched source root")
    try:
        contract = M.validate_run_contract(
            CF.load_json(_regular_file(root / M.RUN_FILE, "matched source run"))
        )
        progress = M.validate_progress(root, contract, require_complete=True)
        manifest = M.validate_manifest(
            CF.load_json(_regular_file(root / M.MANIFEST_FILE, "matched source manifest")),
            contract,
            progress["entries"],
        )
        snapshot = M.source_snapshot_descriptor(root)
    except (CF.CorpusFormatError, M.MatchedSourceError, KeyError, OSError, TypeError, ValueError) as error:
        raise CorpusQualityError(f"matched source authentication failed: {error}") from error
    return {
        "archive_bytes": sum(int(entry["archive"]["bytes"]) for entry in progress["entries"]),
        "contract": contract,
        "descriptors": list(progress["entries"]),
        "manifest": manifest,
        "production_bound": True,
        "progress": progress,
        "raw_actor_turns": int(manifest["actor_turns"]),
        "root": root,
        "snapshot": snapshot,
        "source_kind": M.SOURCE_KIND,
    }


def authenticate_source(root: Path, *, require_production: bool = False) -> dict[str, Any]:
    """Dispatch source authentication and reject replay/scratch when required."""

    _regular_directory(root, "source root")
    try:
        run = CF.load_json(_regular_file(root / "run.json", "source run"))
    except (CF.CorpusFormatError, OSError, ValueError) as error:
        raise CorpusQualityError(f"source identity read failed: {error}") from error
    if not isinstance(run, dict):
        raise CorpusQualityError("source run is not an object")
    if run.get("format") == M.FORMAT:
        result = _authenticate_matched_source(root)
    elif run.get("format") == S.SPOOL_FORMAT:
        result = _authenticate_replay_source(root)
    else:
        raise CorpusQualityError("source kind/format is not recognized")
    if require_production and (result["source_kind"] != M.SOURCE_KIND or result["production_bound"] is not True):
        raise CorpusQualityError("production QA cannot cite a replay, scratch, or legacy spool source")
    return result


def authenticate_source_chunks(
    root: Path,
    source: Mapping[str, Any],
    sequences: Iterable[int],
) -> dict[str, Any]:
    """Deep-check cited raw chunks, including chronology against their index tails."""

    if source.get("source_kind") == M.SOURCE_KIND:
        entries = source["progress"]["entries"]
        checked = sorted(set(int(value) for value in sequences))
        if any(not 0 <= sequence < len(entries) for sequence in checked):
            raise CorpusQualityError("compaction cites a matched group outside its source snapshot")
        metadata_bytes = int((root / M.RUN_FILE).stat().st_size + (root / M.PROGRESS_FILE).stat().st_size + (root / M.MANIFEST_FILE).stat().st_size)
        return {
            "deep_validated_chunk_count": len(checked),
            "deep_validated_chunks": checked,
            "deep_validated_group_count": len(checked),
            "deep_validated_groups": checked,
            "selected_archive_bytes": sum(int(entries[sequence]["archive"]["bytes"]) for sequence in checked),
            "selected_metadata_bytes": metadata_bytes,
        }
    if source.get("source_kind") != S.SPOOL_FORMAT:
        raise CorpusQualityError("source deep validation has an unknown source kind")
    contract = source["contract"]
    descriptors = source["descriptors"]
    checked: list[int] = []
    selected_archive_bytes = 0
    selected_metadata_bytes = int(
        (root / S.RUN_FILE).stat().st_size + (root / S.PROGRESS_FILE).stat().st_size
    )
    for sequence in sorted(set(int(value) for value in sequences)):
        if not 0 <= sequence < len(descriptors):
            raise CorpusQualityError(f"compaction cites source chunk outside snapshot: {sequence}")
        descriptor = descriptors[sequence]
        selected_archive_bytes += int(descriptor["chunk"]["bytes"])
        selected_metadata_bytes += int(
            (root / S.INDEX_DIRECTORY / S.index_name(sequence)).stat().st_size
        )
        chunk_path = _regular_file(root / descriptor["chunk"]["path"], f"source chunk {sequence}")
        arrays = CF.load_archive(
            chunk_path, expected_sha256=descriptor["chunk"]["sha256"]
        )
        if CF.array_payload_sha256(arrays) != descriptor["chunk"]["payload_sha256"]:
            raise CorpusQualityError(f"source chunk payload mismatch at {sequence}")
        try:
            S._decode_metadata(arrays, contract, sequence)
            raw = {name: value for name, value in arrays.items() if name != S.SOURCE_METADATA_MEMBER}
            S._validate_source(raw, contract)
            prior_tail = (
                S.SpoolTail.empty(contract["lanes"])
                if sequence == 0
                else S._tail_from_json(descriptors[sequence - 1]["tail"], contract["lanes"])
            )
            tail, completed, ready = S._advance_tail(
                raw,
                prior_tail,
                source_sequence=sequence,
                contract=contract,
            )
        except S.SpoolContractError as error:
            raise CorpusQualityError(f"source chunk {sequence} schema/chronology failed: {error}") from error
        if (
            S._tail_to_json(tail) != descriptor["tail"]
            or completed != descriptor["complete_episodes"]
            or ready != descriptor["ready_through"]
        ):
            raise CorpusQualityError(f"source chunk {sequence} differs from its index transition")
        checked.append(sequence)
    return {
        "deep_validated_chunk_count": len(checked),
        "deep_validated_chunks": checked,
        "selected_archive_bytes": selected_archive_bytes,
        "selected_metadata_bytes": selected_metadata_bytes,
    }


def _authenticated_source_episode_catalog(
    source: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Rebuild the exact complete-episode catalog from authenticated indexes."""

    if source.get("source_kind") == M.SOURCE_KIND:
        catalog = [
            {"episode_id": member["episode_id"], "episode_sequence": member["episode_sequence"], "lane": member["lane"]}
            for group in source["contract"]["committed_group_catalog"]
            for member in group["terminal_members"]
        ]
        if len(catalog) != source["contract"]["committed_episode_count"]:
            raise CorpusQualityError("matched source episode catalog count differs from its contract")
        return catalog
    if source.get("source_kind") != S.SPOOL_FORMAT:
        raise CorpusQualityError("source catalog has an unknown source kind")
    contract = source["contract"]
    progress = source["progress"]
    candidates: list[
        tuple[tuple[int, int, int, int, str], dict[str, Any]]
    ] = []
    seen: set[tuple[int, int]] = set()
    intervals: dict[int, list[tuple[int, int]]] = {
        lane: [] for lane in range(contract["lanes"])
    }
    for end_sequence, index in enumerate(source["descriptors"]):
        index_sha256 = progress["indexes"][end_sequence]["index_sha256"]
        for raw in index["complete_episodes"]:
            try:
                descriptor = E._validate_episode_descriptor(
                    raw,
                    end_sequence=end_sequence,
                    chunk_steps=contract["chunk_steps"],
                    lanes=contract["lanes"],
                    max_episode_steps=contract["max_episode_steps"],
                )
            except E.EpisodeCompactionError as error:
                raise CorpusQualityError(
                    f"source completed-episode descriptor is invalid: {error}"
                ) from error
            key = (descriptor["lane"], descriptor["episode_sequence"])
            if key in seen:
                raise CorpusQualityError(
                    "source catalog duplicates a completed episode"
                )
            seen.add(key)
            start = (
                descriptor["start_sequence"] * contract["chunk_steps"]
                + descriptor["start_tick"]
            )
            end = (
                descriptor["end_sequence"] * contract["chunk_steps"]
                + descriptor["end_tick"]
            )
            intervals[descriptor["lane"]].append((start, end))
            episode_id = E._episode_identity(
                descriptor,
                spool_contract_sha256=contract["contract_sha256"],
                end_index_sha256=index_sha256,
            )
            order = (
                end,
                descriptor["lane"],
                descriptor["episode_sequence"],
                start,
                episode_id,
            )
            candidates.append(
                (
                    order,
                    {
                        "episode_id": episode_id,
                        "episode_sequence": descriptor["episode_sequence"],
                        "lane": descriptor["lane"],
                    },
                )
            )
    for lane, values in intervals.items():
        prior_end = -1
        for start, end in sorted(values):
            if start <= prior_end:
                raise CorpusQualityError(
                    f"source completed episodes overlap in lane {lane}"
                )
            prior_end = end
    catalog = [record for _, record in sorted(candidates)]
    if len(catalog) != progress["complete_episodes"]:
        raise CorpusQualityError("source catalog count differs from progress")
    for lane in range(contract["lanes"]):
        sequences = sorted(
            item["episode_sequence"]
            for item in catalog
            if item["lane"] == lane
        )
        if sequences != list(range(len(sequences))):
            raise CorpusQualityError(
                f"source completed episode sequence has a hole in lane {lane}"
            )
    return catalog


def _validate_compaction_archive(
    arrays: Mapping[str, np.ndarray],
    *,
    contract: Mapping[str, Any],
    source_contract: Mapping[str, Any],
    source_progress: Mapping[str, Any],
    entry: Mapping[str, Any],
) -> tuple[set[int], list[dict[str, Any]]]:
    expected_members = set(contract["transition_schema"]) | {
        E.METADATA_MEMBER,
        E.EPISODES_MEMBER,
        E.OFFSETS_MEMBER,
    }
    if set(arrays) != expected_members:
        raise CorpusQualityError("compaction archive members differ from its transition schema")
    metadata = CF.decode_metadata(np.asarray(arrays[E.METADATA_MEMBER]))
    expected_metadata = {
        "actor_turns",
        "contract_sha256",
        "episode_count",
        "episode_order",
        "format",
        "no_padding",
        "previous_entry_sha256",
        "schema_profile",
        "sequence",
        "source_snapshot_sha256",
        "transitions",
        "version",
    }
    if not isinstance(metadata, dict) or set(metadata) != expected_metadata:
        raise CorpusQualityError("compaction shard metadata fields mismatch")
    for name in ("actor_turns", "episode_count", "sequence", "transitions"):
        _nonnegative(metadata[name], f"compaction metadata {name}")
    if (
        metadata["format"] != E.FORMAT
        or metadata["version"] != E.VERSION
        or metadata["schema_profile"] != E.SCHEMA_PROFILE
        or metadata["episode_order"] != contract["episode_order"]
        or metadata["no_padding"] is not True
        or metadata["contract_sha256"] != contract["contract_sha256"]
        or metadata["source_snapshot_sha256"] != contract["source_snapshot"]["snapshot_sha256"]
        or metadata["sequence"] != entry["sequence"]
        or metadata["previous_entry_sha256"] != entry["previous_entry_sha256"]
        or metadata["actor_turns"] != 2 * metadata["transitions"]
    ):
        raise CorpusQualityError("compaction shard metadata binding mismatch")
    transitions = metadata["transitions"]
    episodes = metadata["episode_count"]
    offsets = np.asarray(arrays[E.OFFSETS_MEMBER])
    if (
        offsets.dtype != np.uint32
        or offsets.shape != (episodes + 1,)
        or int(offsets[0]) != 0
        or int(offsets[-1]) != transitions
        or np.any(offsets[1:] <= offsets[:-1])
    ):
        raise CorpusQualityError("compaction episode offsets are not strict/no-padding")
    for name, schema in contract["transition_schema"].items():
        value = np.asarray(arrays[name])
        expected_shape = (transitions, *schema["tail_shape"])
        if value.shape != expected_shape or value.dtype.newbyteorder("<").str != schema["dtype"]:
            raise CorpusQualityError(f"compaction transition {name} shape/dtype mismatch")
    episode_payload = CF.decode_metadata(np.asarray(arrays[E.EPISODES_MEMBER]))
    if not isinstance(episode_payload, dict) or set(episode_payload) != {"episodes"}:
        raise CorpusQualityError("compaction episode descriptor envelope mismatch")
    descriptors = episode_payload["episodes"]
    if not isinstance(descriptors, list) or len(descriptors) != episodes:
        raise CorpusQualityError("compaction episode descriptor count mismatch")
    source_sequences: set[int] = set()
    episode_ids: list[str] = []
    terminal_records: list[dict[str, Any]] = []
    transition_names = tuple(contract["transition_schema"])
    for ordinal, descriptor in enumerate(descriptors):
        if not isinstance(descriptor, dict) or set(descriptor) != {
            "episode_id",
            "ordinal",
            "source",
            "transition_payload_sha256",
            "transition_start",
            "transition_stop",
        }:
            raise CorpusQualityError("compaction episode record fields mismatch")
        start, stop = int(offsets[ordinal]), int(offsets[ordinal + 1])
        if (
            descriptor["transition_start"] != start
            or descriptor["transition_stop"] != stop
            or type(descriptor["ordinal"]) is not int
        ):
            raise CorpusQualityError("compaction episode record offsets mismatch")
        matched_source = source_contract.get("source_kind") == M.SOURCE_KIND
        if matched_source:
            sequence = int(entry["sequence"])
            if (contract.get("episode_order") != MC.ORDER or len(descriptors) != 2 or not 0 <= sequence < len(source_contract["committed_group_catalog"])):
                raise CorpusQualityError("matched compaction is not one exact group per shard")
            terminal = source_contract["committed_group_catalog"][sequence]["terminal_members"][ordinal]
            source_descriptor = descriptor["source"]
            if (
                not isinstance(source_descriptor, dict)
                or CF.sha256_bytes(CF.canonical_json(source_descriptor)) != terminal["source_descriptor_sha256"]
                or descriptor["ordinal"] != 2 * sequence + ordinal
                or descriptor["episode_id"] != terminal["episode_id"]
                or terminal["transitions"] != stop - start
            ):
                raise CorpusQualityError("matched compaction descriptor differs from committed terminal")
            expected_episode_id = terminal["episode_id"]
            source_sequences.add(sequence)
        else:
            source_descriptor = E._validate_episode_descriptor(
                descriptor["source"],
                end_sequence=descriptor["source"]["end_sequence"],
                chunk_steps=source_contract["chunk_steps"],
                lanes=source_contract["lanes"],
                max_episode_steps=source_contract["max_episode_steps"],
            )
            if source_descriptor["actor_turns"] != 2 * (stop - start):
                raise CorpusQualityError("compaction episode length differs from source descriptor")
            end_sequence = source_descriptor["end_sequence"]
            expected_episode_id = E._episode_identity(
                source_descriptor,
                spool_contract_sha256=source_contract["contract_sha256"],
                end_index_sha256=source_progress["indexes"][end_sequence]["index_sha256"],
            )
            source_sequences.update(range(source_descriptor["start_sequence"], source_descriptor["end_sequence"] + 1))
        record = {
            name: np.ascontiguousarray(np.asarray(arrays[name])[start:stop])
            for name in transition_names
        }
        payload = CF.array_payload_sha256(record)
        if payload != _sha(descriptor["transition_payload_sha256"], "episode transition payload"):
            raise CorpusQualityError("compaction episode transition payload mismatch")
        episode_id = _sha(descriptor["episode_id"], "compaction episode_id")
        if episode_id != expected_episode_id:
            raise CorpusQualityError("compaction episode ID differs from its authenticated source binding")
        episode_ids.append(episode_id)
        steps = np.asarray(record["episode_step"])
        reset = np.asarray(record["episode_reset"])
        boundary = np.asarray(record["terminated"], dtype=bool) | np.asarray(
            record["truncated"], dtype=bool
        )
        if (
            not np.array_equal(steps.astype(np.int64), np.arange(stop - start))
            or int(reset[0]) != 1
            or np.any(reset[1:] != 0)
            or np.any(boundary[:-1])
            or not bool(boundary[-1])
        ):
            raise CorpusQualityError("compaction episode chronology is invalid")
        episode = E.EpisodeRef(
            ordinal=descriptor["ordinal"],
            episode_id=episode_id,
            lane=source_descriptor["lane"],
            episode_sequence=source_descriptor["episode_sequence"],
            pool_slot=source_descriptor["pool_slot"],
            start_sequence=source_descriptor["start_sequence"],
            start_tick=source_descriptor["start_tick"],
            end_sequence=source_descriptor["end_sequence"],
            end_tick=source_descriptor["end_tick"],
            transitions=stop - start,
            terminal_kind=source_descriptor["terminal_kind"],
            winner=source_descriptor["winner"],
            descriptor=source_descriptor,
        )
        try:
            E._validate_episode_arrays(record, episode)
        except E.EpisodeCompactionError as error:
            raise CorpusQualityError(
                f"compaction episode differs from its source descriptor: {error}"
            ) from error
        terminal_records.append(
            {
                "behavior_policy_id": [
                    int(value) for value in record["behavior_policy_id"][-1]
                ],
                "behavior_route_id": [
                    int(value) for value in record["behavior_route_id"][-1]
                ],
                "boundary": bool(boundary[-1]),
                "episode_id": episode_id,
                "episode_lane": int(record["episode_lane"][-1]),
                "episode_sequence": int(record["episode_sequence"][-1]),
                "episode_step": int(steps[-1]),
                "generation_stratum_id": [
                    int(value)
                    for value in record["generation_stratum_id"][-1]
                ],
                "pool_slot": int(record["pool_slot"][-1]),
                "terminal_kind": source_descriptor["terminal_kind"],
            }
        )
    if episode_ids != entry["episode_ids"]:
        raise CorpusQualityError("compaction progress episode IDs differ from archive")
    return source_sequences, terminal_records


def authenticate_compaction(
    root: Path,
    *,
    source: Mapping[str, Any],
    selected_indices: Sequence[int],
) -> dict[str, Any]:
    """Authenticate a compaction manifest/hash chain and selected archives."""

    _regular_directory(root, "compaction root")
    run = CF.load_json(_regular_file(root / E.RUN_FILE, "compaction run"))
    if not isinstance(run, dict) or run.get("format") != E.FORMAT or run.get("version") != E.VERSION:
        raise CorpusQualityError("compaction run identity mismatch")
    _descriptor_digest(run, "contract_sha256")
    if source.get("source_kind") == M.SOURCE_KIND:
        try:
            expected_run, _ = MC.build_compaction_contract(source["root"])
        except (CF.CorpusFormatError, M.MatchedSourceError, MC.MatchedCompactionError, KeyError, OSError, TypeError, ValueError) as error:
            raise CorpusQualityError(
                f"matched compaction contract reconstruction failed: {error}"
            ) from error
        if run != expected_run:
            raise CorpusQualityError(
                "compaction contract differs from the exhaustive matched-source plan"
            )
    elif source.get("source_kind") != S.SPOOL_FORMAT:
        raise CorpusQualityError("compaction cites an unknown source kind")
    if run.get("source_snapshot") != source["snapshot"]:
        raise CorpusQualityError("compaction source snapshot differs from the authenticated spool")
    progress = CF.load_json(_regular_file(root / E.PROGRESS_FILE, "compaction progress"))
    expected_progress = {
        "complete",
        "content_root_sha256",
        "contract_sha256",
        "entries",
        "format",
        "version",
    }
    if not isinstance(progress, dict) or set(progress) != expected_progress:
        raise CorpusQualityError("compaction progress fields mismatch")
    if (
        progress["format"] != E.FORMAT
        or progress["version"] != E.VERSION
        or progress["contract_sha256"] != run["contract_sha256"]
        or type(progress["complete"]) is not bool
        or not isinstance(progress["entries"], list)
    ):
        raise CorpusQualityError("compaction progress identity mismatch")
    prior: str | None = None
    content = CF.sha256_bytes(E.CONTENT_DOMAIN + run["contract_sha256"].encode("ascii"))
    archive_bytes = 0
    progress_episode_ids: list[str] = []
    for sequence, entry in enumerate(progress["entries"]):
        expected_entry_fields = {
            "actor_turns",
            "archive",
            "contract_sha256",
            "entry_sha256",
            "episode_count",
            "episode_ids",
            "previous_entry_sha256",
            "sequence",
            "transitions",
        }
        if (
            not isinstance(entry, dict)
            or set(entry) != expected_entry_fields
            or entry.get("sequence") != sequence
            or entry.get("previous_entry_sha256") != prior
            or entry.get("contract_sha256") != run["contract_sha256"]
        ):
            raise CorpusQualityError("compaction entry chain is broken")
        actor_turns = _nonnegative(
            entry["actor_turns"], "compaction entry actor_turns"
        )
        transitions = _nonnegative(
            entry["transitions"], "compaction entry transitions"
        )
        episode_count = _nonnegative(
            entry["episode_count"], "compaction entry episode_count"
        )
        episode_ids = entry["episode_ids"]
        if (
            actor_turns != 2 * transitions
            or not isinstance(episode_ids, list)
            or len(episode_ids) != episode_count
        ):
            raise CorpusQualityError(
                "compaction entry counts/episode IDs disagree"
            )
        checked_ids = [
            _sha(value, "compaction progress episode_id")
            for value in episode_ids
        ]
        if len(set(checked_ids)) != len(checked_ids):
            raise CorpusQualityError(
                "compaction entry duplicates an episode ID"
            )
        progress_episode_ids.extend(checked_ids)
        expected_digest = CF.sha256_bytes(
            E.ENTRY_DOMAIN
            + CF.canonical_json({name: item for name, item in entry.items() if name != "entry_sha256"})
        )
        if entry.get("entry_sha256") != expected_digest:
            raise CorpusQualityError(f"compaction entry digest mismatch at {sequence}")
        archive = entry.get("archive")
        if not isinstance(archive, dict) or set(archive) != {"bytes", "path", "payload_sha256", "sha256"}:
            raise CorpusQualityError("compaction archive attestation fields mismatch")
        archive_bytes += _nonnegative(archive["bytes"], "compaction archive bytes")
        if archive["path"] != E.shard_name(sequence):
            raise CorpusQualityError("compaction archive path differs from sequence")
        _regular_file(root / E.SHARD_DIRECTORY / E.shard_name(sequence), f"compaction shard {sequence}")
        prior = entry["entry_sha256"]
        content = CF.sha256_bytes(E.CONTENT_DOMAIN + content.encode("ascii") + prior.encode("ascii"))
    if progress["content_root_sha256"] != (content if progress["complete"] else None):
        raise CorpusQualityError("compaction content root mismatch")
    if len(set(progress_episode_ids)) != len(progress_episode_ids):
        raise CorpusQualityError("compaction progress duplicates an episode ID")
    source_catalog = _authenticated_source_episode_catalog(source)
    source_catalog_ids = [record["episode_id"] for record in source_catalog]
    if progress["complete"] and progress_episode_ids != source_catalog_ids:
        raise CorpusQualityError(
            "complete compaction does not cover the authenticated source "
            "episode catalog exactly once and in order"
        )
    manifest_path = root / E.MANIFEST_FILE
    manifest: dict[str, Any] | None = None
    if progress["complete"]:
        manifest = CF.load_json(_regular_file(manifest_path, "compaction manifest"))
        _descriptor_digest(manifest, "manifest_sha256")
        expected_manifest = {
            "actor_turns": sum(int(entry["actor_turns"]) for entry in progress["entries"]),
            "complete": True,
            "content_root_sha256": content,
            "contract_sha256": run["contract_sha256"],
            "episode_count": sum(int(entry["episode_count"]) for entry in progress["entries"]),
            "format": E.FORMAT,
            "no_padding": True,
            "production_admissible": False,
            "purpose": "authenticated complete-episode raw source compaction",
            "shard_count": len(progress["entries"]),
            "source_snapshot_sha256": run["source_snapshot"]["snapshot_sha256"],
            "transitions": sum(int(entry["transitions"]) for entry in progress["entries"]),
            "version": E.VERSION,
        }
        if {name: item for name, item in manifest.items() if name != "manifest_sha256"} != expected_manifest:
            raise CorpusQualityError("compaction manifest differs from progress/run")
    elif manifest_path.exists() or manifest_path.is_symlink():
        raise CorpusQualityError("incomplete compaction unexpectedly has a manifest")
    source_sequences: set[int] = set()
    selected_archive_bytes = 0
    terminal_records: list[dict[str, Any]] = []
    for sequence in selected_indices:
        if not 0 <= sequence < len(progress["entries"]):
            raise CorpusQualityError(f"publisher cites absent compaction shard {sequence}")
        entry = progress["entries"][sequence]
        selected_archive_bytes += int(entry["archive"]["bytes"])
        archive_path = _regular_file(
            root / E.SHARD_DIRECTORY / E.shard_name(sequence),
            f"compaction shard {sequence}",
        )
        arrays = CF.load_archive(archive_path, expected_sha256=entry["archive"]["sha256"])
        if CF.array_payload_sha256(arrays) != entry["archive"]["payload_sha256"]:
            raise CorpusQualityError(f"compaction archive payload mismatch at {sequence}")
        shard_sequences, shard_terminals = _validate_compaction_archive(
            arrays,
            contract=run,
            source_contract=source["contract"],
            source_progress=source["progress"],
            entry=entry,
        )
        source_sequences.update(shard_sequences)
        terminal_records.extend(shard_terminals)
    return {
        "archive_bytes": archive_bytes,
        "contract": run,
        "deep_validated_shards": list(selected_indices),
        "manifest": manifest,
        "progress": progress,
        "selected_archive_bytes": selected_archive_bytes,
        "selected_metadata_bytes": int(
            (root / E.RUN_FILE).stat().st_size
            + (root / E.PROGRESS_FILE).stat().st_size
            + ((root / E.MANIFEST_FILE).stat().st_size if manifest is not None else 0)
        ),
        "source_catalog_count": len(source_catalog),
        "source_catalog_sha256": CF.sha256_bytes(
            CF.canonical_json(source_catalog)
        ),
        "source_sequences": sorted(source_sequences),
        "terminal_records": terminal_records,
        "terminal_records_sha256": CF.sha256_bytes(
            CF.canonical_json(terminal_records)
        ),
        "deep_validated_episode_count": len(terminal_records),
    }


class _Metrics:
    def __init__(self) -> None:
        self.counts: dict[str, int] = {
            name: 0
            for name in (
                "actor_turns",
                "transitions",
                "complete_episodes",
                "move_actions",
                "pass_actions",
                "build_actions",
                "build_eligible",
                "terminated_episodes",
                "truncated_episodes",
                "territory_contact",
                "first_contact",
                "recontact",
                "deathtouch_frames",
                "hard_draw",
                "visible_general_touches",
                "capture_invalid",
                "capture_mismatch",
                "recoverability_invalid",
            )
        }
        self.frontier = {"actor_turns": 0, "move_actions": 0, "pass_actions": 0, "build_actions": 0}
        self.builders = {"actor_turns": 0, "move_actions": 0, "pass_actions": 0, "build_actions": 0}
        self.first_build_turns: list[int] = []
        self.first_build_distances: list[int] = []
        self.first_build_distance_unknown = 0
        self.stratum_records: list[dict[str, Any]] = []

    @staticmethod
    def _action_counter(target: dict[str, int], kinds: np.ndarray) -> None:
        target["actor_turns"] += int(kinds.size)
        target["move_actions"] += int(np.count_nonzero(kinds == L.KIND_MOVE))
        target["pass_actions"] += int(np.count_nonzero(kinds == L.KIND_PASS))
        target["build_actions"] += int(np.count_nonzero(kinds == L.KIND_BUILD))

    def add_pair(
        self,
        public: Mapping[str, np.ndarray],
        privileged: Mapping[str, np.ndarray],
        board: BoardTable,
    ) -> None:
        actions = np.asarray(public["actions"])
        kinds = actions[..., 0]
        transitions = actions.shape[0]
        offsets = np.asarray(public["episode_offsets"], dtype=np.uint32)
        self.counts["actor_turns"] += int(kinds.size)
        self.counts["transitions"] += transitions
        self.counts["complete_episodes"] += offsets.size - 1
        self.counts["move_actions"] += int(np.count_nonzero(kinds == L.KIND_MOVE))
        self.counts["pass_actions"] += int(np.count_nonzero(kinds == L.KIND_PASS))
        self.counts["build_actions"] += int(np.count_nonzero(kinds == L.KIND_BUILD))
        self.counts["build_eligible"] += int(np.count_nonzero(public["build_eligible"]))
        self.counts["terminated_episodes"] += int(np.count_nonzero(public["terminated"]))
        self.counts["truncated_episodes"] += int(np.count_nonzero(public["truncated"]))
        for source, target in (
            ("territory_contact", "territory_contact"),
            ("first_contact", "first_contact"),
            ("recontact", "recontact"),
            ("deathtouch", "deathtouch_frames"),
            ("hard_draw", "hard_draw"),
        ):
            self.counts[target] += int(np.count_nonzero(public[source]))
        routes = np.asarray(public["behavior_route_id"])
        frontier_ids = (G.ROUTE_IDS["collector"], G.ROUTE_IDS["frontier_sweep"])
        builder_ids = (
            G.ROUTE_IDS["build_economy"],
            G.ROUTE_IDS["builder_seed"],
            G.ROUTE_IDS["builder_chain"],
        )
        self._action_counter(self.frontier, kinds[np.isin(routes, frontier_ids)])
        self._action_counter(self.builders, kinds[np.isin(routes, builder_ids)])
        self._capture_check(public, privileged)
        self._legality_check(public, privileged, board)
        self._episode_metrics(public, board)
        metadata = CF.decode_metadata(np.asarray(public["metadata_json"]))
        self.stratum_records.extend(
            P._stratum_records(public, generation_split=metadata["generation_split"])
        )

    def _capture_check(
        self,
        public: Mapping[str, np.ndarray],
        privileged: Mapping[str, np.ndarray],
    ) -> None:
        offsets = np.asarray(public["episode_offsets"], dtype=np.uint32)
        terminated = np.asarray(public["terminated"], dtype=bool)
        winner = np.asarray(public["winner"])
        actor_turns = int(np.asarray(public["actions"]).shape[0] * 2)
        for horizon in L.CAPTURE_HORIZONS:
            label = np.asarray(privileged[f"capture_within_{horizon}"])
            valid = np.asarray(privileged[f"capture_within_{horizon}_valid"])
            self.counts["capture_invalid"] += int(np.count_nonzero(valid == 0))
            expected = np.zeros_like(label)
            for episode in range(offsets.size - 1):
                start, stop = int(offsets[episode]), int(offsets[episode + 1])
                if terminated[stop - 1]:
                    capture_start = max(start, stop - horizon)
                    expected[capture_start:stop, 1 - int(winner[stop - 1])] = 1
            self.counts["capture_mismatch"] += int(np.count_nonzero(label != expected))
            if valid.size != actor_turns:
                raise CorpusQualityError("capture validity axes differ from actor turns")
        recoverable_valid = np.asarray(privileged["latest_recoverable_tick_valid"])
        self.counts["recoverability_invalid"] += int(
            np.count_nonzero(recoverable_valid == 0)
        )

    def _legality_check(
        self,
        public: Mapping[str, np.ndarray],
        privileged: Mapping[str, np.ndarray],
        board: BoardTable,
    ) -> None:
        actions = np.asarray(public["actions"])
        ownership = np.asarray(privileged["state_ownership"])
        armies = np.asarray(privileged["state_armies"])
        castles = np.asarray(privileged["state_castles"], dtype=bool)
        pools = np.asarray(public["pool_slot"], dtype=np.int64)
        if np.any(pools < 0) or np.any(pools >= len(board.digests)):
            raise CorpusQualityError("published pair references a board outside its table")
        build_eligible = np.asarray(public["build_eligible"], dtype=bool)
        legal_build_count = np.asarray(public["legal_build_count"])
        if not np.array_equal(build_eligible, legal_build_count > 0):
            raise CorpusQualityError("build_eligible differs from legal_build_count")
        state_winner = np.asarray(privileged["state_winner"])
        board_context: dict[int, tuple[int, int, np.ndarray, np.ndarray, np.ndarray]] = {}
        for board_index in np.unique(pools):
            height, width = (
                int(value) for value in board.grid_dims[int(board_index)]
            )
            rows, columns = np.ogrid[:height, :width]
            board_context[int(board_index)] = (
                height,
                width,
                self._general_mask(board, int(board_index))[:height, :width],
                rows,
                columns,
            )
        for transition in range(actions.shape[0]):
            board_index = int(pools[transition])
            height, width, general_mask, rows, columns = board_context[board_index]
            for seat in range(2):
                owned = ownership[transition, :height, :width] == seat
                active_castles = castles[transition, :height, :width]
                structures = (active_castles | general_mask) & owned
                build_cost = np.full((height, width), 35, dtype=np.int32)
                for structure_row, structure_column in np.argwhere(structures):
                    distance = (
                        np.abs(rows - int(structure_row))
                        + np.abs(columns - int(structure_column))
                    )
                    build_cost += np.maximum(0, 14 - 2 * distance)
                exact_build_mask = (
                    owned
                    & ~active_castles
                    & ~general_mask
                    & (
                        armies[transition, :height, :width]
                        >= build_cost
                    )
                    & (state_winner[transition] < 0)
                )
                exact_build_count = int(np.count_nonzero(exact_build_mask))
                if int(legal_build_count[transition, seat]) != exact_build_count:
                    raise CorpusQualityError(
                        "legal_build_count differs from exact dynamic-price legality"
                    )
                action = actions[transition, seat]
                kind, row, column, direction, split = (int(value) for value in action)
                if kind == L.KIND_PASS:
                    if (row, column, direction, split) != (0, 0, 0, 0):
                        raise CorpusQualityError("noncanonical pass action")
                    continue
                if not (0 <= row < height and 0 <= column < width):
                    raise CorpusQualityError("action source/build coordinate leaves active board")
                if kind == L.KIND_MOVE:
                    if direction not in range(4) or split not in (0, 1):
                        raise CorpusQualityError("move direction/split is invalid")
                    destination = np.asarray((row, column)) + _DIRECTIONS[direction]
                    dr, dc = int(destination[0]), int(destination[1])
                    legal = (
                        0 <= dr < height
                        and 0 <= dc < width
                        and ownership[transition, row, column] == seat
                        and armies[transition, row, column] >= 2
                        and not bool(board.mountains[board_index, dr, dc])
                    )
                    if not legal:
                        raise CorpusQualityError("selected move is illegal under exact pre-action state")
                elif kind == L.KIND_BUILD:
                    if direction != 0 or split != 0:
                        raise CorpusQualityError("build action has noncanonical direction/split")
                    legal = bool(exact_build_mask[row, column])
                    if not legal or not build_eligible[transition, seat]:
                        raise CorpusQualityError("selected build is illegal under exact dynamic price")
                else:
                    raise CorpusQualityError("action kind is outside move/pass/build")

    @staticmethod
    def _general_mask(board: BoardTable, board_index: int) -> np.ndarray:
        mask = np.zeros(board.mountains.shape[1:], dtype=bool)
        for row, column in board.general_positions[board_index]:
            mask[int(row), int(column)] = True
        return mask

    @staticmethod
    def _terrain_distance(
        mountains: np.ndarray, dims: np.ndarray, source: tuple[int, int], target: tuple[int, int]
    ) -> int | None:
        height, width = (int(value) for value in dims)
        queue: deque[tuple[int, int, int]] = deque([(source[0], source[1], 0)])
        seen = {source}
        while queue:
            row, column, distance = queue.popleft()
            if (row, column) == target:
                return distance
            for dr, dc in _DIRECTIONS:
                nxt = row + int(dr), column + int(dc)
                if (
                    0 <= nxt[0] < height
                    and 0 <= nxt[1] < width
                    and nxt not in seen
                    and not bool(mountains[nxt])
                ):
                    seen.add(nxt)
                    queue.append((nxt[0], nxt[1], distance + 1))
        return None

    def _episode_metrics(self, public: Mapping[str, np.ndarray], board: BoardTable) -> None:
        offsets = np.asarray(public["episode_offsets"], dtype=np.uint32)
        actions = np.asarray(public["actions"])
        routes = np.asarray(public["behavior_route_id"])
        turns = np.asarray(public["wire_turn"])
        types = np.asarray(public["wire_type"])
        owners = np.asarray(public["wire_owner"])
        pools = np.asarray(public["pool_slot"], dtype=np.int64)
        terminated = np.asarray(public["terminated"], dtype=bool)
        winner = np.asarray(public["winner"])
        builder_ids = {
            G.ROUTE_IDS["build_economy"],
            G.ROUTE_IDS["builder_seed"],
            G.ROUTE_IDS["builder_chain"],
        }
        for episode in range(offsets.size - 1):
            start, stop = int(offsets[episode]), int(offsets[episode + 1])
            board_index = int(pools[start])
            for seat in range(2):
                candidates = np.flatnonzero(
                    (actions[start:stop, seat, 0] == L.KIND_BUILD)
                    & np.isin(routes[start:stop, seat], tuple(builder_ids))
                )
                if candidates.size:
                    index = start + int(candidates[0])
                    self.first_build_turns.append(int(turns[index, seat]))
                    target = (int(actions[index, seat, 1]), int(actions[index, seat, 2]))
                    source = tuple(int(value) for value in board.general_positions[board_index, seat])
                    distance = self._terrain_distance(
                        board.mountains[board_index], board.grid_dims[board_index], source, target
                    )
                    if distance is None:
                        self.first_build_distance_unknown += 1
                    else:
                        self.first_build_distances.append(distance)
            if terminated[stop - 1] and int(turns[stop - 1, 0]) >= L.DEATHTOUCH_TURN:
                touched = False
                for seat in range(2):
                    action = actions[stop - 1, seat]
                    if int(action[0]) != L.KIND_MOVE or int(action[3]) not in range(4):
                        continue
                    destination = np.asarray(action[1:3], dtype=np.int16) + _DIRECTIONS[int(action[3])]
                    row, column = int(destination[0]), int(destination[1])
                    if (
                        0 <= row < types.shape[-2]
                        and 0 <= column < types.shape[-1]
                        and types[stop - 1, seat, row, column] == L.TYPE_GENERAL
                        and owners[stop - 1, seat, row, column] == L.OWNER_OPP
                        and int(winner[stop - 1]) in (seat, -1)
                    ):
                        touched = True
                self.counts["visible_general_touches"] += int(touched)

    @staticmethod
    def _route_rates(counter: Mapping[str, int]) -> dict[str, int | float]:
        turns = max(int(counter["actor_turns"]), 1)
        return {
            **{name: int(value) for name, value in counter.items()},
            "move_rate": float(counter["move_actions"] / turns),
            "pass_rate": float(counter["pass_actions"] / turns),
            "builds_per_million": float(counter["build_actions"] * 1_000_000 / turns),
        }

    def finish(self) -> dict[str, Any]:
        actor_turns = max(self.counts["actor_turns"], 1)
        episodes = max(self.counts["complete_episodes"], 1)
        first_count = len(self.first_build_turns)
        known_count = len(self.first_build_distances)
        distributions = {
            **self.counts,
            "move_rate": self.counts["move_actions"] / actor_turns,
            "pass_rate": self.counts["pass_actions"] / actor_turns,
            "build_rate": self.counts["build_actions"] / actor_turns,
            "build_eligible_rate": self.counts["build_eligible"] / actor_turns,
            "termination_rate": self.counts["terminated_episodes"] / episodes,
            "truncation_rate": self.counts["truncated_episodes"] / episodes,
            "territory_contact_rate": self.counts["territory_contact"] / actor_turns,
            "first_contact_rate": self.counts["first_contact"] / actor_turns,
            "recontact_rate": self.counts["recontact"] / actor_turns,
            "deathtouch_frame_rate": self.counts["deathtouch_frames"] / actor_turns,
            "visible_general_touch_rate": self.counts["visible_general_touches"] / episodes,
        }
        coverage = {
            "actor_turns": self.counts["actor_turns"],
            "frontier": self._route_rates(self.frontier),
            "builders": self._route_rates(self.builders),
            "first_builds": {
                "count": first_count,
                "turn_110_180_count": int(sum(110 <= value <= 180 for value in self.first_build_turns)),
                "turn_110_180_fraction": float(
                    sum(110 <= value <= 180 for value in self.first_build_turns) / max(first_count, 1)
                ),
                "median_turn": float(np.median(self.first_build_turns)) if first_count else None,
                "distance_known_count": known_count,
                "distance_unknown_count": self.first_build_distance_unknown,
                "distance_6_9_count": int(sum(6 <= value <= 9 for value in self.first_build_distances)),
                "distance_6_9_fraction": float(
                    sum(6 <= value <= 9 for value in self.first_build_distances) / max(known_count, 1)
                ),
                "median_distance": float(np.median(self.first_build_distances)) if known_count else None,
            },
            "terminations": {
                "count": self.counts["terminated_episodes"],
                "per_million_actor_turns": float(
                    self.counts["terminated_episodes"] * 1_000_000 / actor_turns
                ),
                "visible_general_touch_count": self.counts["visible_general_touches"],
                "visible_general_touch_per_million_actor_turns": float(
                    self.counts["visible_general_touches"] * 1_000_000 / actor_turns
                ),
            },
        }
        advisory = _evaluate_advisory(coverage)
        return {"advisory": advisory, "coverage": coverage, "distributions": distributions}


def authenticate_publisher(
    header: PublisherHeader,
    *,
    compaction: Mapping[str, Any],
    board: BoardTable,
    selected_indices: Sequence[int],
    metrics: _Metrics,
) -> dict[str, Any]:
    """Authenticate the publisher chain/manifest and deep-check selected pairs."""

    root, contract, progress = header.root, header.contract, header.progress
    compaction_manifest = compaction["manifest"]
    if compaction_manifest is None:
        raise CorpusQualityError("publisher source compaction is incomplete")
    if (
        contract["source_compaction_contract_sha256"] != compaction["contract"]["contract_sha256"]
        or contract["source_content_root_sha256"] != compaction_manifest["content_root_sha256"]
        or contract["source_manifest_sha256"] != compaction_manifest["manifest_sha256"]
        or contract["source_snapshot_sha256"] != compaction_manifest["source_snapshot_sha256"]
    ):
        raise CorpusQualityError("publisher contract is not bound to the authenticated compaction")
    if contract["materializer_contract"]["board_table_sha256"] != board.payload_sha256:
        raise CorpusQualityError("publisher materializer differs from authenticated board table")
    prior: str | None = None
    content = CF.sha256_bytes(P.CONTENT_DOMAIN + contract["contract_sha256"].encode("ascii"))
    archive_bytes = 0
    selected_archive_bytes = 0
    all_records: list[dict[str, Any]] = []
    aggregate: dict[str, int] = {}
    compaction_entries = compaction["progress"]["entries"]
    for sequence, entry in enumerate(progress["entries"]):
        expected_entry_fields = {
            "actor_turns",
            "complete_labels",
            "coverage",
            "entry_sha256",
            "episode_count",
            "index",
            "label_payload_sha256",
            "ledger",
            "pair_sha256",
            "previous_entry_sha256",
            "privileged",
            "public",
            "raw_compaction_payload_sha256",
            "raw_compaction_sha256",
            "stratum_records",
            "stratum_records_sha256",
            "transitions",
        }
        if (
            not isinstance(entry, dict)
            or set(entry) != expected_entry_fields
            or entry.get("index") != sequence
            or entry.get("previous_entry_sha256") != prior
        ):
            raise CorpusQualityError("publisher entry chain is broken")
        descriptor = {name: item for name, item in entry.items() if name != "entry_sha256"}
        if entry.get("entry_sha256") != CF.sha256_bytes(P.ENTRY_DOMAIN + CF.canonical_json(descriptor)):
            raise CorpusQualityError(f"publisher entry digest mismatch at {sequence}")
        for kind in ("public", "privileged"):
            archive = entry.get(kind)
            if not isinstance(archive, dict) or set(archive) != {"bytes", "path", "payload_sha256", "sha256"}:
                raise CorpusQualityError(f"publisher {kind} attestation fields mismatch")
            archive_bytes += _nonnegative(archive["bytes"], f"publisher {kind} bytes")
            expected_name = P.public_name(sequence) if kind == "public" else P.privileged_name(sequence)
            if archive["path"] != expected_name:
                raise CorpusQualityError(f"publisher {kind} path differs from sequence")
            directory = P.PUBLIC_DIRECTORY if kind == "public" else P.PRIVILEGED_DIRECTORY
            _regular_file(root / directory / archive["path"], f"publisher {kind} shard {sequence}")
        if sequence >= len(compaction_entries):
            raise CorpusQualityError("publisher has more entries than compaction")
        raw_entry = compaction_entries[sequence]
        if (
            entry["raw_compaction_sha256"] != raw_entry["archive"]["sha256"]
            or entry["raw_compaction_payload_sha256"] != raw_entry["archive"]["payload_sha256"]
            or entry["actor_turns"] != raw_entry["actor_turns"]
            or entry["transitions"] != raw_entry["transitions"]
            or entry["episode_count"] != raw_entry["episode_count"]
        ):
            raise CorpusQualityError(f"publisher pair {sequence} differs from compaction archive")
        if entry.get("stratum_records_sha256") != CF.sha256_bytes(
            CF.canonical_json(entry.get("stratum_records"))
        ):
            raise CorpusQualityError("publisher stratum-record digest mismatch")
        all_records.extend(entry["stratum_records"])
        for name, value in entry["ledger"].items():
            aggregate[name] = aggregate.get(name, 0) + _nonnegative(value, f"publisher ledger {name}")
        prior = entry["entry_sha256"]
        content = CF.sha256_bytes(P.CONTENT_DOMAIN + content.encode("ascii") + prior.encode("ascii"))
    if len(progress["entries"]) > contract["expected_shard_count"]:
        raise CorpusQualityError("publisher has more pairs than its source contract")
    if progress["content_root_sha256"] != (content if progress["complete"] else None):
        raise CorpusQualityError("publisher content root mismatch")
    strata = G.build_ledger(
        all_records, require_complete_groups=contract["production_admissible"]
    )
    manifest: dict[str, Any] | None = None
    if progress["complete"]:
        manifest = CF.load_json(_regular_file(root / P.MANIFEST_FILE, "publisher manifest"))
        descriptor = {
            "complete": True,
            "content_root_sha256": content,
            "contract_sha256": contract["contract_sha256"],
            "counterfactual_oracle_id": contract["counterfactual_oracle_id"],
            "format": P.FORMAT,
            "ledger": aggregate,
            "strata_ledger": strata,
            "strata_ledger_sha256": strata["ledger_sha256"],
            "stratum_registry_sha256": contract["stratum_registry_sha256"],
            "no_padding": True,
            "production_admissible": contract["production_admissible"],
            "public_privileged_separation": True,
            "shard_count": len(progress["entries"]),
            "source_content_root_sha256": contract["source_content_root_sha256"],
            "version": P.VERSION,
        }
        expected = {
            **descriptor,
            "manifest_sha256": CF.sha256_bytes(CF.canonical_json(descriptor)),
        }
        if manifest != expected:
            raise CorpusQualityError("publisher manifest differs from authenticated chain")
    elif (root / P.MANIFEST_FILE).exists() or (root / P.MANIFEST_FILE).is_symlink():
        raise CorpusQualityError("incomplete publisher unexpectedly has a manifest")
    for sequence in selected_indices:
        if not 0 <= sequence < len(progress["entries"]):
            raise CorpusQualityError(f"selected publisher shard is absent: {sequence}")
        entry = progress["entries"][sequence]
        selected_archive_bytes += int(entry["public"]["bytes"] + entry["privileged"]["bytes"])
        public_path = _regular_file(
            root / P.PUBLIC_DIRECTORY / P.public_name(sequence), f"public pair {sequence}"
        )
        private_path = _regular_file(
            root / P.PRIVILEGED_DIRECTORY / P.privileged_name(sequence),
            f"privileged pair {sequence}",
        )
        public = CF.load_archive(public_path, expected_sha256=entry["public"]["sha256"])
        privileged = CF.load_archive(private_path, expected_sha256=entry["privileged"]["sha256"])
        if (
            CF.array_payload_sha256(public) != entry["public"]["payload_sha256"]
            or CF.array_payload_sha256(privileged) != entry["privileged"]["payload_sha256"]
        ):
            raise CorpusQualityError(f"publisher pair payload mismatch at {sequence}")
        try:
            ES.validate_pair(
                public,
                privileged,
                require_complete_labels=contract["production_admissible"],
            )
        except ES.EpisodeSchemaError as error:
            raise CorpusQualityError(f"publisher pair {sequence} schema failed: {error}") from error
        published_episode_ids = [
            np.asarray(row, dtype=np.uint8).tobytes().hex()
            for row in np.asarray(public["episode_ids"])
        ]
        if published_episode_ids != compaction_entries[sequence]["episode_ids"]:
            raise CorpusQualityError(
                f"publisher pair {sequence} episode IDs differ from compaction"
            )
        rebuilt = P._entry_descriptor(
            public,
            privileged,
            entry["public"],
            entry["privileged"],
            previous_entry_sha256=entry["previous_entry_sha256"],
        )
        if rebuilt != entry:
            raise CorpusQualityError(f"publisher pair {sequence} differs from progress")
        metrics.add_pair(public, privileged, board)
    return {
        "archive_bytes": archive_bytes,
        "contract": contract,
        "deep_validated_shards": list(selected_indices),
        "manifest": manifest,
        "progress": progress,
        "selected_archive_bytes": selected_archive_bytes,
        "selected_metadata_bytes": int(
            (root / P.RUN_FILE).stat().st_size
            + (root / P.PROGRESS_FILE).stat().st_size
            + ((root / P.MANIFEST_FILE).stat().st_size if manifest is not None else 0)
        ),
        "stratum_records": all_records,
    }


def storage_projection(
    pipeline_results: Sequence[Mapping[str, Any]], *, actor_turns: int
) -> dict[str, Any]:
    """Project retained raw+compacted+published bytes using measured payloads."""

    archive_stages = {"board_tables": 0, "source_spool": 0, "compaction": 0, "publisher": 0}
    metadata_stages = {"board_tables": 0, "source_spool": 0, "compaction": 0, "publisher": 0}
    for result in pipeline_results:
        archive_stages["board_tables"] += int(result["board"]["archive_bytes"])
        archive_stages["source_spool"] += int(result["source"]["deep"]["selected_archive_bytes"])
        archive_stages["compaction"] += int(result["compaction"]["selected_archive_bytes"])
        archive_stages["publisher"] += int(result["publisher"]["selected_archive_bytes"])
        metadata_stages["board_tables"] += int(result["board"].get("metadata_bytes", 0))
        metadata_stages["source_spool"] += int(result["source"]["deep"].get("selected_metadata_bytes", 0))
        metadata_stages["compaction"] += int(result["compaction"].get("selected_metadata_bytes", 0))
        metadata_stages["publisher"] += int(result["publisher"].get("selected_metadata_bytes", 0))
    archive_total = sum(archive_stages.values())
    metadata_total = sum(metadata_stages.values())
    retained = archive_total + metadata_total
    denominator = max(actor_turns, 1)
    bytes_per_turn = retained / denominator
    return {
        "authenticated_archive_bytes": archive_total,
        "authenticated_metadata_bytes": metadata_total,
        "authenticated_total_bytes": retained,
        "bytes_per_audited_actor_turn": float(bytes_per_turn),
        "projection_basis_actor_turns": actor_turns,
        "projection_caveat": (
            "shard/million scopes can overstate linear growth when selected "
            "publisher shards share upstream raw chunks; use final mode for "
            "capacity planning"
        ),
        "projections": {
            str(turns): {
                "bytes": int(math.ceil(bytes_per_turn * turns)),
                "gibibytes": float(bytes_per_turn * turns / (1024**3)),
            }
            for turns in PROJECTION_TURNS
        },
        "stages": {
            name: {
                "archive_bytes": archive_stages[name],
                "metadata_bytes": metadata_stages[name],
                "total_bytes": archive_stages[name] + metadata_stages[name],
            }
            for name in archive_stages
        },
        "scope": "retaining authenticated board, raw spool, compaction, and published archives",
    }


def compare_drift(current: Mapping[str, Any], prior: Mapping[str, Any] | None) -> dict[str, Any]:
    """Compare compatible signed reports and require review for large rate drift."""

    if prior is None:
        return {"compared": False, "passed": True, "reason": "no prior report supplied"}
    checked = validate_report(prior)
    prior_metrics = checked.get("metrics", {}).get("distributions")
    current_metrics = current.get("distributions")
    if not isinstance(prior_metrics, Mapping) or not isinstance(current_metrics, Mapping):
        raise CorpusQualityError("prior/current report lacks drift distributions")
    prior_identities = checked.get("identities")
    current_identities = current.get("identities")
    identity_changes = []
    if not isinstance(prior_identities, Mapping) or not isinstance(current_identities, Mapping):
        raise CorpusQualityError("prior/current report lacks identity ledger")
    for name in sorted(_SHA_FIELDS | {"counterfactual_oracle_id"}):
        if prior_identities.get(name) != current_identities.get(name):
            identity_changes.append(name)
    rates: dict[str, Any] = {}
    flagged: list[str] = []
    for name in _DRIFT_RATE_FIELDS:
        old = float(prior_metrics.get(name, 0.0))
        new = float(current_metrics.get(name, 0.0))
        absolute = new - old
        relative = None if old == 0 else absolute / abs(old)
        tolerance = max(0.005, abs(old) * 0.50)
        changed = abs(absolute) > tolerance
        if changed:
            flagged.append(name)
        rates[name] = {
            "absolute_delta": float(absolute),
            "current": new,
            "flagged": changed,
            "prior": old,
            "relative_delta": None if relative is None else float(relative),
            "tolerance": float(tolerance),
        }
    storage_old = float(checked.get("storage", {}).get("bytes_per_audited_actor_turn", 0.0))
    storage_new = float(current.get("storage", {}).get("bytes_per_audited_actor_turn", 0.0))
    storage_relative = None if storage_old == 0 else (storage_new - storage_old) / storage_old
    storage_flagged = storage_relative is not None and abs(storage_relative) > 0.25
    if storage_flagged:
        flagged.append("storage_bytes_per_turn")
    passed = not identity_changes and not flagged
    return {
        "compared": True,
        "identity_changes": identity_changes,
        "passed": passed,
        "prior_report_sha256": checked["report_sha256"],
        "rate_drift": rates,
        "review_required": not passed,
        "review_triggers": sorted(flagged),
        "storage": {
            "current_bytes_per_turn": storage_new,
            "flagged": storage_flagged,
            "prior_bytes_per_turn": storage_old,
            "relative_delta": None if storage_relative is None else float(storage_relative),
            "tolerance": 0.25,
        },
    }


def _common_identity(values: Sequence[Mapping[str, Any]], name: str) -> Any:
    observed = {value[name] for value in values}
    if len(observed) != 1:
        raise CorpusQualityError(f"pipelines disagree on {name}")
    return next(iter(observed))


def derive_completion_certificate(
    pipeline_results: Sequence[Mapping[str, Any]],
    *,
    metrics: Mapping[str, Any],
    require_complete: bool,
) -> tuple[dict[str, Any], A.ChronologyTail]:
    """Bind admission chronology to real compacted episode terminals."""

    terminal_records: list[dict[str, Any]] = []
    bindings: list[dict[str, Any]] = []
    trailing_by_pipeline: list[dict[str, Any]] = []
    excluded_replay_scratch_terminal_count = 0
    source_catalog_count = 0
    compaction_manifest_count = 0
    publisher_manifest_count = 0
    for pipeline, result in enumerate(pipeline_results):
        source = result["source"]
        compaction = result["compaction"]
        publisher = result["publisher"]
        for raw in compaction["terminal_records"]:
            terminal_records.append({"pipeline": pipeline, **raw})
        source_catalog_count += int(compaction["source_catalog_count"])
        compaction_manifest = compaction["manifest"]
        publisher_manifest = publisher["manifest"]
        if require_complete and (
            compaction_manifest is None or publisher_manifest is None
        ):
            raise CorpusQualityError(
                "complete chronology certificate requires final manifests"
            )
        if compaction_manifest is not None:
            compaction_manifest_count += int(
                compaction_manifest["episode_count"]
            )
        if publisher_manifest is not None:
            publisher_manifest_count += int(
                publisher_manifest["ledger"]["complete_episodes"]
            )
        if source["source_kind"] == M.SOURCE_KIND:
            source_contract = source["contract"]
            scratch_count = int(source_contract["scratch_terminal_count"])
            excluded_replay_scratch_terminal_count += scratch_count
            committed_members = [
                member
                for group in source_contract["committed_group_catalog"]
                for member in group["terminal_members"]
            ]
            trailing = sum(
                member.get("terminal_kind") not in ("terminated", "truncated")
                for member in committed_members
            )
            if (
                len(committed_members)
                != source_contract["committed_episode_count"]
                or trailing
            ):
                raise CorpusQualityError(
                    "matched production source contains an unfinished member"
                )
            trailing_by_pipeline.append(
                {
                    "excluded_replay_scratch_terminal_count": scratch_count,
                    "pipeline": pipeline,
                    "source_kind": M.SOURCE_KIND,
                    "trailing_partial_lane_count": trailing,
                }
            )
            source_binding = {
                "source_committed_group_catalog_sha256": source_contract[
                    "committed_group_catalog_sha256"
                ],
                "source_content_root_sha256": source["progress"][
                    "content_root_sha256"
                ],
                "source_contract_sha256": source_contract["contract_sha256"],
                "source_kind": M.SOURCE_KIND,
                "source_manifest_sha256": source["manifest"][
                    "manifest_sha256"
                ],
                "source_replay_snapshot_sha256": source_contract[
                    "replay_attestation"
                ]["snapshot_sha256"],
                "source_replay_terminal_catalog_sha256": source_contract[
                    "replay_terminal_catalog_sha256"
                ],
                "source_required_group_schedule_sha256": source_contract[
                    "required_group_schedule_sha256"
                ],
                "source_scratch_terminal_catalog_sha256": source_contract[
                    "scratch_terminal_catalog_sha256"
                ],
                "source_snapshot_sha256": source["snapshot"]["snapshot_sha256"],
            }
        elif source["source_kind"] == S.SPOOL_FORMAT:
            try:
                source_tail = S._tail_from_json(
                    source["progress"]["tail"], source["contract"]["lanes"]
                )
            except S.SpoolContractError as error:
                raise CorpusQualityError(
                    f"source tail cannot support completion certificate: {error}"
                ) from error
            trailing = int(
                np.count_nonzero(
                    np.asarray(source_tail.initialized, dtype=bool)
                    & ~np.asarray(source_tail.boundary, dtype=bool)
                )
            )
            trailing_by_pipeline.append(
                {
                    "pipeline": pipeline,
                    "source_kind": S.SPOOL_FORMAT,
                    "trailing_partial_lane_count": trailing,
                }
            )
            source_binding = {
                "source_contract_sha256": source["contract"][
                    "contract_sha256"
                ],
                "source_kind": S.SPOOL_FORMAT,
                "source_progress_tail_sha256": CF.sha256_bytes(
                    CF.canonical_json(source["progress"]["tail"])
                ),
                "source_snapshot_sha256": source["snapshot"][
                    "snapshot_sha256"
                ],
            }
        else:
            raise CorpusQualityError(
                "completion certificate encountered an unknown source kind"
            )
        bindings.append(
            {
                "compaction_content_root_sha256": compaction["progress"][
                    "content_root_sha256"
                ],
                "compaction_contract_sha256": compaction["contract"][
                    "contract_sha256"
                ],
                "compaction_manifest_sha256": None
                if compaction_manifest is None
                else compaction_manifest["manifest_sha256"],
                "pipeline": pipeline,
                "publisher_content_root_sha256": publisher["progress"][
                    "content_root_sha256"
                ],
                "publisher_contract_sha256": publisher["contract"][
                    "contract_sha256"
                ],
                "publisher_manifest_sha256": None
                if publisher_manifest is None
                else publisher_manifest["manifest_sha256"],
                **source_binding,
            }
        )
    terminal_records.sort(
        key=lambda item: (
            item["pipeline"],
            item["episode_lane"],
            item["episode_sequence"],
            item["episode_id"],
        )
    )
    keys = [
        (item["pipeline"], item["episode_lane"], item["episode_sequence"])
        for item in terminal_records
    ]
    if len(set(keys)) != len(keys):
        raise CorpusQualityError(
            "completion certificate duplicates a pipeline/lane/sequence"
        )
    by_lane: dict[tuple[int, int], list[dict[str, Any]]] = {}
    for record in terminal_records:
        by_lane.setdefault(
            (record["pipeline"], record["episode_lane"]), []
        ).append(record)
    latest: list[dict[str, Any]] = []
    for lane_key in sorted(by_lane):
        records = sorted(
            by_lane[lane_key], key=lambda item: item["episode_sequence"]
        )
        if require_complete:
            sequences = [item["episode_sequence"] for item in records]
            if sequences != list(range(sequences[-1] + 1)):
                raise CorpusQualityError(
                    "completion certificate episode sequence is not a "
                    f"consecutive prefix for pipeline/lane {lane_key}"
                )
        latest.append(records[-1])
    if any(not record["boundary"] for record in terminal_records):
        raise CorpusQualityError(
            "completion certificate contains a nonterminal boundary"
        )
    distribution = metrics["distributions"]
    metric_episode_count = int(distribution["complete_episodes"])
    if require_complete:
        counts = {
            len(terminal_records),
            source_catalog_count,
            compaction_manifest_count,
            publisher_manifest_count,
            metric_episode_count,
        }
        if len(counts) != 1:
            raise CorpusQualityError(
                "source/compaction/publisher/metrics complete-episode "
                "counts differ"
            )
    if len(latest) > np.iinfo(np.uint16).max:
        raise CorpusQualityError(
            "completion certificate exceeds uint16 remapped lanes"
        )
    lane_ids = np.arange(len(latest), dtype=np.uint16)
    tail = A.ChronologyTail(
        lane=lane_ids,
        episode_sequence=np.asarray(
            [item["episode_sequence"] for item in latest], dtype=np.uint32
        ),
        episode_step=np.asarray(
            [item["episode_step"] for item in latest], dtype=np.uint16
        ),
        boundary=np.asarray(
            [item["boundary"] for item in latest], dtype=bool
        ),
        pool_slot=np.asarray(
            [item["pool_slot"] for item in latest], dtype=np.uint32
        ),
        behavior_policy_id=np.asarray(
            [item["behavior_policy_id"] for item in latest], dtype=np.uint16
        ).reshape((-1, 2)),
        behavior_route_id=np.asarray(
            [item["behavior_route_id"] for item in latest], dtype=np.uint16
        ).reshape((-1, 2)),
        generation_stratum_id=np.asarray(
            [item["generation_stratum_id"] for item in latest],
            dtype=np.uint16,
        ).reshape((-1, 2)),
    )
    unfinished = int(np.count_nonzero(~np.asarray(tail.boundary)))
    descriptor = {
        "authenticated_terminal_episode_count": len(terminal_records),
        "basis": (
            "latest authenticated compacted complete-episode terminal per "
            "pipeline/raw lane"
        ),
        "bindings": bindings,
        "capture_horizon_drain_authenticated": bool(
            int(distribution["capture_invalid"])
            + int(distribution["capture_mismatch"])
            == 0
        ),
        "complete_scope_verified": require_complete,
        "derivation_source_sha256": CF.file_sha256(Path(__file__).resolve()),
        "excluded_replay_scratch_terminal_count": (
            excluded_replay_scratch_terminal_count
        ),
        "latest_compacted_lane_count": len(latest),
        "latest_lane_terminals_sha256": CF.sha256_bytes(
            CF.canonical_json(latest)
        ),
        "recoverability_complete": bool(
            int(distribution["recoverability_invalid"]) == 0
        ),
        "source_trailing_partial_lane_count": sum(
            item["trailing_partial_lane_count"]
            for item in trailing_by_pipeline
        ),
        "source_trailing_partial_lanes_by_pipeline": trailing_by_pipeline,
        "terminal_records_sha256": CF.sha256_bytes(
            CF.canonical_json(terminal_records)
        ),
        "unfinished_lane_count": unfinished,
    }
    return {
        **descriptor,
        "certificate_sha256": CF.sha256_bytes(CF.canonical_json(descriptor)),
    }, tail


def _admission(
    *,
    mode: str,
    metrics: Mapping[str, Any],
    pipeline_results: Sequence[Mapping[str, Any]],
    strata: Mapping[str, Any],
    boards_by_split: Mapping[str, Sequence[str]],
    heldout_digests: Sequence[str],
    behavior_registry_sha256: str | None,
    completion_certificate: Mapping[str, Any],
    final_tail: A.ChronologyTail,
) -> dict[str, Any]:
    if behavior_registry_sha256 is None:
        return {
            "admitted": False,
            "available": False,
            "reasons": ["explicit behavior_registry_sha256 was not supplied; missing evidence is not inferred"],
        }
    behavior = _sha(behavior_registry_sha256, "behavior_registry_sha256")
    contracts = [result["publisher"]["contract"] for result in pipeline_results]
    materializers = [value["materializer_contract"] for value in contracts]
    distribution = metrics["distributions"]
    split_manifest = G.assert_split_board_disjoint(boards_by_split)
    aggregate_contract = CF.sha256_bytes(
        AGGREGATE_DOMAIN
        + CF.canonical_json([value["contract_sha256"] for value in contracts])
    )
    board_table = CF.sha256_bytes(
        AGGREGATE_DOMAIN
        + CF.canonical_json([result["board"]["payload_sha256"] for result in pipeline_results])
    )
    evidence = {
        "actor_turns": int(distribution["actor_turns"]),
        "behavior_registry_sha256": behavior,
        "board_exclusion_sha256": CF.board_digest_root(heldout_digests),
        "board_overlap_count": 0,
        "board_payloads_authenticated": True,
        "board_table_sha256": board_table,
        "build_eligible": int(distribution["build_eligible"]),
        "builds": int(distribution["build_actions"]),
        "capture_invalid_count": int(distribution["capture_invalid"] + distribution["capture_mismatch"]),
        "complete_episodes": int(distribution["complete_episodes"]),
        "contract_sha256": aggregate_contract,
        "counterfactual_oracle_id": _common_identity(contracts, "counterfactual_oracle_id"),
        "development_split_sha256": CF.board_digest_root(boards_by_split["development"]),
        "final_split_sha256": CF.board_digest_root(boards_by_split["final"]),
        "label_schema_sha256": _common_identity(materializers, "label_schema_sha256"),
        "pair_count": sum(len(result["publisher"]["deep_validated_shards"]) for result in pipeline_results),
        "pairs_authenticated": True,
        "recoverability_invalid_count": int(distribution["recoverability_invalid"]),
        "rules_sha256": _common_identity(materializers, "rules_sha256"),
        "source_binding_sha256": _common_identity(materializers, "source_binding_sha256"),
        "split_manifest_sha256": split_manifest,
        "strata_counts": dict(strata["strata_counts"]),
        "strata_ledger_sha256": strata["ledger_sha256"],
        "stratum_registry_sha256": _common_identity(contracts, "stratum_registry_sha256"),
        "unfinished_lane_count": int(
            completion_certificate["unfinished_lane_count"]
        ),
    }
    decision = A.evaluate_admission(evidence, final_tail=final_tail)
    reasons = list(decision.reasons)
    if mode != "final":
        reasons.insert(0, "only final mode may claim production admission")
    admitted = decision.admitted and mode == "final"
    return {
        "admitted": admitted,
        "available": True,
        "evidence": evidence,
        "reasons": reasons,
    }


def audit_corpus(
    pipelines: Sequence[PipelinePaths],
    *,
    heldout_manifests: Sequence[str | os.PathLike[str]],
    mode: str,
    shard_index: int | None = None,
    start_shard: int = 0,
    behavior_registry_sha256: str | None = None,
    prior_report: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Run one CPU-only read-only audit and return a digest-bound report."""

    runtime_start = _runtime_start()
    inputs = {
        "behavior_registry_sha256": behavior_registry_sha256,
        "heldout_manifests": [str(Path(path).resolve()) for path in heldout_manifests],
        "mode": mode,
        "pipelines": [value.to_dict() for value in pipelines],
        "shard_index": shard_index,
        "start_shard": start_shard,
    }
    try:
        if not pipelines:
            raise CorpusQualityError("at least one pipeline is required")
        if not heldout_manifests:
            raise CorpusQualityError("at least one held-out manifest is required")
        heldout, heldout_sources = CF.extract_excluded_board_digests(heldout_manifests)
        if not heldout:
            raise CorpusQualityError("held-out manifests contain no explicitly board-named digests")
        heldout_set = frozenset(heldout)
        headers = tuple(_load_publisher_header(value.publisher_root) for value in pipelines)
        selections = select_scope(
            headers, mode=mode, shard_index=shard_index, start_shard=start_shard
        )
        metrics_accumulator = _Metrics()
        results: list[dict[str, Any]] = []
        boards_by_split: dict[str, list[str]] = {name: [] for name in CF.SPLIT_NAMES}
        for paths, header, selected in zip(pipelines, headers, selections, strict=True):
            contract = header.contract
            board = authenticate_board_table(
                paths.board_root,
                expected_payload_sha256=contract["materializer_contract"]["board_table_sha256"],
                generation_split=contract["generation_split"],
                heldout_digests=heldout_set,
            )
            boards_by_split[board.split].extend(board.digests)
            source = authenticate_source(
                paths.source_root, require_production=True
            )
            materializer = contract["materializer_contract"]
            source_contract = source["contract"]
            if (
                source_contract["generation_split"] != contract["generation_split"]
                or source_contract["stratum_registry_sha256"]
                != contract["stratum_registry_sha256"]
                or source_contract["rules_sha256"] != materializer["rules_sha256"]
                or source_contract["source_binding_sha256"]
                != materializer["source_binding_sha256"]
            ):
                raise CorpusQualityError(
                    "matched source split/strata/rules/binding differs from publisher"
                )
            compaction = authenticate_compaction(
                paths.compaction_root, source=source, selected_indices=selected
            )
            source_deep = authenticate_source_chunks(
                paths.source_root,
                source,
                range(len(source["descriptors"]))
                if mode == "final"
                else compaction["source_sequences"],
            )
            publisher = authenticate_publisher(
                header,
                compaction=compaction,
                board=board,
                selected_indices=selected,
                metrics=metrics_accumulator,
            )
            results.append(
                {
                    "board": {
                        "archive_bytes": board.archive_bytes,
                        "metadata_bytes": board.metadata_bytes,
                        "board_count": len(board.digests),
                        "board_digest_root": CF.board_digest_root(board.digests),
                        "payload_sha256": board.payload_sha256,
                        "split": board.split,
                    },
                    "compaction": compaction,
                    "paths": paths.to_dict(),
                    "publisher": publisher,
                    "source": {**source, "deep": source_deep},
                }
            )
        split_ledger_sha256 = G.assert_split_board_disjoint(boards_by_split)
        metrics = metrics_accumulator.finish()
        if metrics["distributions"]["capture_mismatch"]:
            raise CorpusQualityError("capture targets differ from exact complete-episode horizons")
        selected_turns = int(metrics["distributions"]["actor_turns"])
        million_reached = mode != "million" or selected_turns >= MILLION_ACTOR_TURNS
        if not million_reached:
            raise CorpusQualityError(
                f"million mode selected only {selected_turns} actor-turns; the 1M checkpoint is not complete"
            )
        if mode == "final":
            if any(result["publisher"]["manifest"] is None for result in results):
                raise CorpusQualityError("final audit requires complete publisher manifests")
            expected = sum(
                result["publisher"]["contract"]["expected_shard_count"] for result in results
            )
            actual = sum(len(result["publisher"]["deep_validated_shards"]) for result in results)
            if actual != expected:
                raise CorpusQualityError("final audit did not deep-validate every publisher shard")
        completion_certificate, final_tail = derive_completion_certificate(
            results,
            metrics=metrics,
            require_complete=mode == "final",
        )
        all_records = [
            record
            for result in results
            for index in result["publisher"]["deep_validated_shards"]
            for record in result["publisher"]["progress"]["entries"][index]["stratum_records"]
        ]
        strata = G.build_ledger(all_records, require_complete_groups=mode == "final")
        storage = storage_projection(results, actor_turns=selected_turns)
        materializers = [result["publisher"]["contract"]["materializer_contract"] for result in results]
        identities = {
            "counterfactual_oracle_id": _common_identity(
                [result["publisher"]["contract"] for result in results],
                "counterfactual_oracle_id",
            ),
            "label_schema_sha256": _common_identity(materializers, "label_schema_sha256"),
            "rules_sha256": _common_identity(materializers, "rules_sha256"),
            "source_binding_sha256": _common_identity(materializers, "source_binding_sha256"),
            "stratum_registry_sha256": _common_identity(
                [result["publisher"]["contract"] for result in results],
                "stratum_registry_sha256",
            ),
        }
        admission = _admission(
            mode=mode,
            metrics=metrics,
            pipeline_results=results,
            strata=strata,
            boards_by_split=boards_by_split,
            heldout_digests=heldout,
            behavior_registry_sha256=behavior_registry_sha256,
            completion_certificate=completion_certificate,
            final_tail=final_tail,
        )
        drift_input = {**metrics, "identities": identities, "storage": storage}
        drift = compare_drift(drift_input, prior_report)
        quality_passed = bool(drift["passed"])
        report_descriptor = {
            "admission": admission,
            "completion_certificate": completion_certificate,
            "deep_validation": {
                "authenticated_terminal_episode_count": completion_certificate[
                    "authenticated_terminal_episode_count"
                ],
                "completion_certificate_sha256": completion_certificate[
                    "certificate_sha256"
                ],
                "million_target_reached": million_reached,
                "pipeline_count": len(results),
                "selected_actor_turns": selected_turns,
                "selected_shards": [list(value) for value in selections],
            },
            "drift": drift,
            "errors": [],
            "format": REPORT_FORMAT,
            "heldout": {
                "board_count": len(heldout),
                "board_digest_root": CF.board_digest_root(heldout),
                "overlap_count": 0,
                "sources": list(heldout_sources),
            },
            "identities": identities,
            "inputs": inputs,
            "integrity_passed": True,
            "metrics": metrics,
            "mode": mode,
            "pipeline_attestations": [
                {
                    "board": result["board"],
                    "compaction": {
                        "contract_sha256": result["compaction"]["contract"]["contract_sha256"],
                        "deep_validated_shards": result["compaction"]["deep_validated_shards"],
                        "manifest_sha256": result["compaction"]["manifest"]["manifest_sha256"],
                    },
                    "paths": result["paths"],
                    "publisher": {
                        "contract_sha256": result["publisher"]["contract"]["contract_sha256"],
                        "deep_validated_shards": result["publisher"]["deep_validated_shards"],
                        "manifest_sha256": None
                        if result["publisher"]["manifest"] is None
                        else result["publisher"]["manifest"]["manifest_sha256"],
                    },
                    "source": {
                        "committed_group_catalog_sha256": result["source"][
                            "contract"
                        ]["committed_group_catalog_sha256"],
                        "content_root_sha256": result["source"]["progress"][
                            "content_root_sha256"
                        ],
                        "contract_sha256": result["source"]["contract"]["contract_sha256"],
                        "deep_validated_chunks": result["source"]["deep"]["deep_validated_chunks"],
                        "deep_validated_groups": result["source"]["deep"][
                            "deep_validated_groups"
                        ],
                        "manifest_sha256": result["source"]["manifest"][
                            "manifest_sha256"
                        ],
                        "production_bound": result["source"]["production_bound"],
                        "replay_terminal_catalog_sha256": result["source"][
                            "contract"
                        ]["replay_terminal_catalog_sha256"],
                        "replay_terminal_count": result["source"]["contract"][
                            "replay_terminal_count"
                        ],
                        "required_group_schedule_sha256": result["source"][
                            "contract"
                        ]["required_group_schedule_sha256"],
                        "scratch_terminal_catalog_sha256": result["source"][
                            "contract"
                        ]["scratch_terminal_catalog_sha256"],
                        "scratch_terminal_count": result["source"]["contract"][
                            "scratch_terminal_count"
                        ],
                        "snapshot_sha256": result["source"]["snapshot"]["snapshot_sha256"],
                        "source_kind": result["source"]["source_kind"],
                    },
                }
                for result in results
            ],
            "quality_passed": quality_passed,
            "recurring_cadence": {
                "final": "full manifest, every shard, all splits, admission seal",
                "million": "each consecutive >=1M actor-turn checkpoint",
                "shard": "after every newly committed publisher pair",
            },
            "runtime": {
                **_runtime_finish(runtime_start, selected_turns),
                "audit_failure_count": 0,
            },
            "split_ledger": {
                "board_counts": {name: len(set(values)) for name, values in boards_by_split.items()},
                "sha256": split_ledger_sha256,
            },
            "storage": storage,
            "strata": strata,
            "version": REPORT_VERSION,
        }
        return bind_report(report_descriptor)
    except Exception as error:
        if isinstance(error, CorpusQualityError):
            message = str(error)
        else:
            message = f"{type(error).__name__}: {error}"
        return bind_report(
            {
                "admission": {"admitted": False, "available": False, "reasons": [message]},
                "completion_certificate": None,
                "deep_validation": None,
                "drift": {"compared": False, "passed": False, "reason": "audit failed before drift comparison"},
                "errors": [message],
                "format": REPORT_FORMAT,
                "heldout": None,
                "identities": None,
                "inputs": inputs,
                "integrity_passed": False,
                "metrics": None,
                "mode": mode,
                "pipeline_attestations": [],
                "quality_passed": False,
                "recurring_cadence": {
                    "final": "full manifest, every shard, all splits, admission seal",
                    "million": "each consecutive >=1M actor-turn checkpoint",
                    "shard": "after every newly committed publisher pair",
                },
                "runtime": {
                    **_runtime_finish(runtime_start, 0),
                    "audit_failure_count": 1,
                },
                "split_ledger": None,
                "storage": None,
                "strata": None,
                "version": REPORT_VERSION,
            }
        )


__all__ = [
    "CorpusQualityError",
    "MILLION_ACTOR_TURNS",
    "PipelinePaths",
    "REPORT_FORMAT",
    "REPORT_VERSION",
    "audit_corpus",
    "authenticate_board_table",
    "authenticate_compaction",
    "authenticate_publisher",
    "authenticate_source",
    "authenticate_source_chunks",
    "bind_report",
    "compare_drift",
    "derive_completion_certificate",
    "select_scope",
    "storage_projection",
    "validate_report",
    "write_report_atomic",
]
