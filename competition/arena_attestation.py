"""Fail-closed attestation of the current competition runtime.

The competition service promises one CPU, at most 2 GiB of memory, no
network, and no accelerator.  This module records the kernel evidence visible
to the current process and evaluates those promises conservatively.  It does
not attempt to configure or sandbox the process.

The probe boundary is injectable so callers can test every failure mode.  A
probe exception or a value that does not satisfy the exact probe schema is
reported as unavailable evidence and can never pass the attestation.
"""

from __future__ import annotations

import dataclasses
import os
import re
import resource
import socket
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any


FORMAT = "generals-bots.arena-runtime-attestation"
FORMAT_VERSION = 1
MAX_MEMORY_BYTES = 2 * 1024 * 1024 * 1024
LOOPBACK_ARPHRD_TYPE = 772
ACCELERATOR_DEVICE_PATTERNS = (
    "/dev/nvidia*",
    "/dev/dri/renderD*",
    "/dev/kfd",
)

# cgroup v1 represents an unlimited page counter with a page-aligned value
# close to LONG_MAX.  Values this large cannot satisfy the 2 GiB gate in any
# case, and treating them as infinity makes the evidence semantics explicit.
_CGROUP_V1_UNLIMITED_THRESHOLD = 1 << 60
_MOUNT_ESCAPE_RE = re.compile(r"\\(040|011|012|134)")
_MOUNT_ESCAPES = {"040": " ", "011": "\t", "012": "\n", "134": "\\"}


class ArenaAttestationError(ValueError):
    """Raised when typed probe evidence violates its schema."""


def _require_exact_int(value: object, context: str, *, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ArenaAttestationError(f"{context} must be an integer >= {minimum}")
    return value


def _require_optional_limit(value: object, context: str) -> int | None:
    if value is None:
        return None
    return _require_exact_int(value, context)


def _probe_error(error: Exception) -> str:
    detail = str(error).strip()
    return type(error).__name__ + (f": {detail}" if detail else "")


def _require_document(
    value: object, expected_keys: frozenset[str], context: str
) -> dict[str, Any]:
    if type(value) is not dict:
        raise ArenaAttestationError(f"{context} must be a dictionary")
    keys = frozenset(value)
    if keys != expected_keys:
        missing = sorted(expected_keys - keys)
        extra = sorted(keys - expected_keys)
        raise ArenaAttestationError(
            f"{context} keys mismatch: missing={missing}, extra={extra}"
        )
    return value


def _require_stored_pass(value: object, expected: bool, context: str) -> None:
    if type(value) is not bool or value is not expected:
        raise ArenaAttestationError(f"{context} passed value is inconsistent")


@dataclass(frozen=True)
class MemoryLimitProbe:
    """Normalized cgroup and RLIMIT_AS values returned by the memory probe.

    ``None`` means that the corresponding kernel limit is unlimited.  The
    cgroup's original text is retained alongside the normalized value.
    """

    cgroup_version: int
    cgroup_limit_path: str
    cgroup_raw_limit: str
    cgroup_limit_bytes: int | None
    rlimit_as_soft_bytes: int | None
    rlimit_as_hard_bytes: int | None

    def __post_init__(self) -> None:
        if type(self.cgroup_version) is not int or self.cgroup_version not in {1, 2}:
            raise ArenaAttestationError("cgroup version must be 1 or 2")
        if (
            type(self.cgroup_limit_path) is not str
            or not self.cgroup_limit_path.startswith("/")
        ):
            raise ArenaAttestationError("cgroup limit path must be absolute")
        if type(self.cgroup_raw_limit) is not str or not self.cgroup_raw_limit:
            raise ArenaAttestationError("cgroup raw limit must be nonempty text")
        _require_optional_limit(self.cgroup_limit_bytes, "cgroup limit")
        soft = _require_optional_limit(self.rlimit_as_soft_bytes, "RLIMIT_AS soft")
        hard = _require_optional_limit(self.rlimit_as_hard_bytes, "RLIMIT_AS hard")
        if soft is not None and hard is not None and soft > hard:
            raise ArenaAttestationError("RLIMIT_AS soft limit exceeds hard limit")

        if self.cgroup_version == 2:
            if self.cgroup_raw_limit == "max":
                expected = None
            elif self.cgroup_raw_limit.isascii() and self.cgroup_raw_limit.isdecimal():
                expected = int(self.cgroup_raw_limit)
            else:
                raise ArenaAttestationError("malformed cgroup v2 memory.max value")
        else:
            if not (
                self.cgroup_raw_limit.isascii()
                and self.cgroup_raw_limit.isdecimal()
            ):
                raise ArenaAttestationError(
                    "malformed cgroup v1 memory.limit_in_bytes value"
                )
            raw_value = int(self.cgroup_raw_limit)
            expected = (
                None
                if raw_value >= _CGROUP_V1_UNLIMITED_THRESHOLD
                else raw_value
            )
        if self.cgroup_limit_bytes != expected:
            raise ArenaAttestationError(
                "normalized cgroup limit does not match its raw value"
            )


@dataclass(frozen=True)
class NetworkInterfaceProbe:
    """One interface visible in the process's current network namespace."""

    index: int
    name: str
    arphrd_type: int

    def __post_init__(self) -> None:
        _require_exact_int(self.index, "interface index", minimum=1)
        if (
            type(self.name) is not str
            or not self.name
            or "/" in self.name
            or "\x00" in self.name
        ):
            raise ArenaAttestationError("interface name is malformed")
        _require_exact_int(self.arphrd_type, "interface ARPHRD type")

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclass(frozen=True)
class ArenaProbeSet:
    """Injectable boundary for all operating-system observations."""

    affinity_cpus: Callable[[], tuple[int, ...]]
    memory_limits: Callable[[], MemoryLimitProbe]
    network_interfaces: Callable[[], tuple[NetworkInterfaceProbe, ...]]
    accelerator_devices: Callable[[], tuple[str, ...]]

    def __post_init__(self) -> None:
        for field in dataclasses.fields(self):
            if not callable(getattr(self, field.name)):
                raise ArenaAttestationError(f"probe {field.name} must be callable")


@dataclass(frozen=True)
class AffinityEvidence:
    available: bool
    cpus: tuple[int, ...]
    error: str | None
    passed: bool = dataclasses.field(init=False)

    def __post_init__(self) -> None:
        if type(self.available) is not bool:
            raise ArenaAttestationError("affinity availability must be a bool")
        if type(self.cpus) is not tuple or any(
            type(cpu) is not int or cpu < 0 for cpu in self.cpus
        ):
            raise ArenaAttestationError(
                "affinity CPUs must be a nonnegative integer tuple"
            )
        if tuple(sorted(set(self.cpus))) != self.cpus:
            raise ArenaAttestationError("affinity CPUs must be unique and sorted")
        if self.available:
            if self.error is not None or not self.cpus:
                raise ArenaAttestationError("available affinity evidence is incomplete")
        elif type(self.error) is not str or not self.error:
            raise ArenaAttestationError("unavailable affinity evidence needs an error")
        elif self.cpus:
            raise ArenaAttestationError(
                "unavailable affinity evidence cannot carry partial values"
            )
        object.__setattr__(self, "passed", self.available and len(self.cpus) == 1)

    def to_dict(self) -> dict[str, Any]:
        return {
            "available": self.available,
            "cpus": list(self.cpus),
            "error": self.error,
            "passed": self.passed,
        }


@dataclass(frozen=True)
class MemoryEvidence:
    available: bool
    cgroup_version: int | None
    cgroup_limit_path: str | None
    cgroup_raw_limit: str | None
    cgroup_limit_bytes: int | None
    rlimit_as_soft_bytes: int | None
    rlimit_as_hard_bytes: int | None
    effective_limit_bytes: int | None
    error: str | None
    passed: bool = dataclasses.field(init=False)

    def __post_init__(self) -> None:
        if type(self.available) is not bool:
            raise ArenaAttestationError("memory availability must be a bool")
        if self.available:
            if self.error is not None:
                raise ArenaAttestationError("available memory evidence has an error")
            probe = MemoryLimitProbe(
                cgroup_version=self.cgroup_version,  # type: ignore[arg-type]
                cgroup_limit_path=self.cgroup_limit_path,  # type: ignore[arg-type]
                cgroup_raw_limit=self.cgroup_raw_limit,  # type: ignore[arg-type]
                cgroup_limit_bytes=self.cgroup_limit_bytes,
                rlimit_as_soft_bytes=self.rlimit_as_soft_bytes,
                rlimit_as_hard_bytes=self.rlimit_as_hard_bytes,
            )
            finite_hard_limits = tuple(
                limit
                for limit in (
                    probe.cgroup_limit_bytes,
                    probe.rlimit_as_hard_bytes,
                )
                if limit is not None
            )
            expected_effective = min(finite_hard_limits) if finite_hard_limits else None
            if self.effective_limit_bytes != expected_effective:
                raise ArenaAttestationError("effective memory limit is inconsistent")
        else:
            if type(self.error) is not str or not self.error:
                raise ArenaAttestationError("unavailable memory evidence needs an error")
            if any(
                value is not None
                for value in (
                    self.cgroup_version,
                    self.cgroup_limit_path,
                    self.cgroup_raw_limit,
                    self.cgroup_limit_bytes,
                    self.rlimit_as_soft_bytes,
                    self.rlimit_as_hard_bytes,
                    self.effective_limit_bytes,
                )
            ):
                raise ArenaAttestationError(
                    "unavailable memory evidence cannot carry partial values"
                )
        object.__setattr__(
            self,
            "passed",
            self.available
            and self.effective_limit_bytes is not None
            and self.effective_limit_bytes <= MAX_MEMORY_BYTES,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "available": self.available,
            "cgroup_limit_bytes": self.cgroup_limit_bytes,
            "cgroup_limit_path": self.cgroup_limit_path,
            "cgroup_raw_limit": self.cgroup_raw_limit,
            "cgroup_version": self.cgroup_version,
            "effective_limit_bytes": self.effective_limit_bytes,
            "error": self.error,
            "passed": self.passed,
            "rlimit_as_hard_bytes": self.rlimit_as_hard_bytes,
            "rlimit_as_soft_bytes": self.rlimit_as_soft_bytes,
        }


@dataclass(frozen=True)
class NetworkEvidence:
    available: bool
    interfaces: tuple[NetworkInterfaceProbe, ...]
    error: str | None
    passed: bool = dataclasses.field(init=False)

    def __post_init__(self) -> None:
        if type(self.available) is not bool:
            raise ArenaAttestationError("network availability must be a bool")
        if type(self.interfaces) is not tuple or any(
            type(interface) is not NetworkInterfaceProbe for interface in self.interfaces
        ):
            raise ArenaAttestationError("network interfaces have an invalid schema")
        keys = tuple((interface.index, interface.name) for interface in self.interfaces)
        indices = tuple(interface.index for interface in self.interfaces)
        names = tuple(interface.name for interface in self.interfaces)
        if (
            len(set(indices)) != len(indices)
            or len(set(names)) != len(names)
            or tuple(sorted(keys)) != keys
        ):
            raise ArenaAttestationError("network interfaces must be unique and sorted")
        if self.available:
            if self.error is not None or not self.interfaces:
                raise ArenaAttestationError("available network evidence is incomplete")
        elif type(self.error) is not str or not self.error:
            raise ArenaAttestationError("unavailable network evidence needs an error")
        elif self.interfaces:
            raise ArenaAttestationError(
                "unavailable network evidence cannot carry partial values"
            )
        object.__setattr__(
            self,
            "passed",
            self.available
            and len(self.interfaces) == 1
            and self.interfaces[0].name == "lo"
            and self.interfaces[0].arphrd_type == LOOPBACK_ARPHRD_TYPE,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "available": self.available,
            "error": self.error,
            "interfaces": [interface.to_dict() for interface in self.interfaces],
            "passed": self.passed,
        }


@dataclass(frozen=True)
class AcceleratorEvidence:
    available: bool
    checked_patterns: tuple[str, ...]
    device_paths: tuple[str, ...]
    error: str | None
    passed: bool = dataclasses.field(init=False)

    def __post_init__(self) -> None:
        if type(self.available) is not bool:
            raise ArenaAttestationError("accelerator availability must be a bool")
        if self.checked_patterns != ACCELERATOR_DEVICE_PATTERNS:
            raise ArenaAttestationError("accelerator patterns do not match the contract")
        if type(self.device_paths) is not tuple or any(
            type(path) is not str for path in self.device_paths
        ):
            raise ArenaAttestationError("accelerator device paths must be a tuple")
        if tuple(sorted(set(self.device_paths))) != self.device_paths:
            raise ArenaAttestationError(
                "accelerator device paths must be unique and sorted"
            )
        if any(not _matches_accelerator_pattern(path) for path in self.device_paths):
            raise ArenaAttestationError("unexpected accelerator device path")
        if self.available:
            if self.error is not None:
                raise ArenaAttestationError("available accelerator evidence has an error")
        elif type(self.error) is not str or not self.error:
            raise ArenaAttestationError(
                "unavailable accelerator evidence needs an error"
            )
        elif self.device_paths:
            raise ArenaAttestationError(
                "unavailable accelerator evidence cannot carry partial values"
            )
        object.__setattr__(
            self, "passed", self.available and not self.device_paths
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "available": self.available,
            "checked_patterns": list(self.checked_patterns),
            "device_paths": list(self.device_paths),
            "error": self.error,
            "passed": self.passed,
        }


@dataclass(frozen=True)
class ArenaRuntimeAttestation:
    """Strict, serializable evidence for all four arena constraints."""

    process_id: int
    affinity: AffinityEvidence
    memory: MemoryEvidence
    network: NetworkEvidence
    accelerators: AcceleratorEvidence
    passed: bool = dataclasses.field(init=False)

    def __post_init__(self) -> None:
        _require_exact_int(self.process_id, "process ID", minimum=1)
        expected_types = (
            (self.affinity, AffinityEvidence),
            (self.memory, MemoryEvidence),
            (self.network, NetworkEvidence),
            (self.accelerators, AcceleratorEvidence),
        )
        if any(type(value) is not expected for value, expected in expected_types):
            raise ArenaAttestationError("attestation component has an invalid type")
        object.__setattr__(
            self,
            "passed",
            all(value.passed for value, _ in expected_types),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "accelerators": self.accelerators.to_dict(),
            "affinity": self.affinity.to_dict(),
            "format": FORMAT,
            "format_version": FORMAT_VERSION,
            "memory": self.memory.to_dict(),
            "network": self.network.to_dict(),
            "passed": self.passed,
            "process_id": self.process_id,
            "requirements": {
                "accelerator_device_patterns": list(ACCELERATOR_DEVICE_PATTERNS),
                "affinity_cpu_count": 1,
                "loopback_arphrd_type": LOOPBACK_ARPHRD_TYPE,
                "max_memory_bytes": MAX_MEMORY_BYTES,
                "network_interfaces": ["lo"],
            },
        }

    @classmethod
    def from_dict(cls, value: object) -> ArenaRuntimeAttestation:
        """Validate and rebuild a serialized attestation.

        Key sets and scalar types are exact. Requirement constants and every
        derived ``passed`` field are recomputed, so stored evidence cannot
        weaken the policy or turn a failed component into a pass.
        """

        document = _require_document(
            value,
            frozenset(
                {
                    "accelerators",
                    "affinity",
                    "format",
                    "format_version",
                    "memory",
                    "network",
                    "passed",
                    "process_id",
                    "requirements",
                }
            ),
            "arena attestation",
        )
        if type(document["format"]) is not str or document["format"] != FORMAT:
            raise ArenaAttestationError("arena attestation format is unsupported")
        if (
            type(document["format_version"]) is not int
            or document["format_version"] != FORMAT_VERSION
        ):
            raise ArenaAttestationError(
                "arena attestation format version is unsupported"
            )

        raw_affinity = _require_document(
            document["affinity"],
            frozenset({"available", "cpus", "error", "passed"}),
            "affinity evidence",
        )
        if type(raw_affinity["cpus"]) is not list:
            raise ArenaAttestationError("affinity CPUs must be a list")
        affinity = AffinityEvidence(
            available=raw_affinity["available"],
            cpus=tuple(raw_affinity["cpus"]),
            error=raw_affinity["error"],
        )
        _require_stored_pass(
            raw_affinity["passed"], affinity.passed, "affinity evidence"
        )

        raw_memory = _require_document(
            document["memory"],
            frozenset(
                {
                    "available",
                    "cgroup_limit_bytes",
                    "cgroup_limit_path",
                    "cgroup_raw_limit",
                    "cgroup_version",
                    "effective_limit_bytes",
                    "error",
                    "passed",
                    "rlimit_as_hard_bytes",
                    "rlimit_as_soft_bytes",
                }
            ),
            "memory evidence",
        )
        memory = MemoryEvidence(
            available=raw_memory["available"],
            cgroup_version=raw_memory["cgroup_version"],
            cgroup_limit_path=raw_memory["cgroup_limit_path"],
            cgroup_raw_limit=raw_memory["cgroup_raw_limit"],
            cgroup_limit_bytes=raw_memory["cgroup_limit_bytes"],
            rlimit_as_soft_bytes=raw_memory["rlimit_as_soft_bytes"],
            rlimit_as_hard_bytes=raw_memory["rlimit_as_hard_bytes"],
            effective_limit_bytes=raw_memory["effective_limit_bytes"],
            error=raw_memory["error"],
        )
        _require_stored_pass(
            raw_memory["passed"], memory.passed, "memory evidence"
        )

        raw_network = _require_document(
            document["network"],
            frozenset({"available", "error", "interfaces", "passed"}),
            "network evidence",
        )
        if type(raw_network["interfaces"]) is not list:
            raise ArenaAttestationError("network interfaces must be a list")
        interfaces: list[NetworkInterfaceProbe] = []
        for index, value in enumerate(raw_network["interfaces"]):
            raw_interface = _require_document(
                value,
                frozenset({"arphrd_type", "index", "name"}),
                f"network interface {index}",
            )
            interfaces.append(
                NetworkInterfaceProbe(
                    index=raw_interface["index"],
                    name=raw_interface["name"],
                    arphrd_type=raw_interface["arphrd_type"],
                )
            )
        network = NetworkEvidence(
            available=raw_network["available"],
            interfaces=tuple(interfaces),
            error=raw_network["error"],
        )
        _require_stored_pass(
            raw_network["passed"], network.passed, "network evidence"
        )

        raw_accelerators = _require_document(
            document["accelerators"],
            frozenset(
                {
                    "available",
                    "checked_patterns",
                    "device_paths",
                    "error",
                    "passed",
                }
            ),
            "accelerator evidence",
        )
        if type(raw_accelerators["checked_patterns"]) is not list:
            raise ArenaAttestationError("accelerator patterns must be a list")
        if type(raw_accelerators["device_paths"]) is not list:
            raise ArenaAttestationError("accelerator device paths must be a list")
        accelerators = AcceleratorEvidence(
            available=raw_accelerators["available"],
            checked_patterns=tuple(raw_accelerators["checked_patterns"]),
            device_paths=tuple(raw_accelerators["device_paths"]),
            error=raw_accelerators["error"],
        )
        _require_stored_pass(
            raw_accelerators["passed"],
            accelerators.passed,
            "accelerator evidence",
        )

        requirements = _require_document(
            document["requirements"],
            frozenset(
                {
                    "accelerator_device_patterns",
                    "affinity_cpu_count",
                    "loopback_arphrd_type",
                    "max_memory_bytes",
                    "network_interfaces",
                }
            ),
            "arena requirements",
        )
        expected_requirements = {
            "accelerator_device_patterns": list(ACCELERATOR_DEVICE_PATTERNS),
            "affinity_cpu_count": 1,
            "loopback_arphrd_type": LOOPBACK_ARPHRD_TYPE,
            "max_memory_bytes": MAX_MEMORY_BYTES,
            "network_interfaces": ["lo"],
        }
        if (
            type(requirements["accelerator_device_patterns"]) is not list
            or type(requirements["affinity_cpu_count"]) is not int
            or type(requirements["loopback_arphrd_type"]) is not int
            or type(requirements["max_memory_bytes"]) is not int
            or type(requirements["network_interfaces"]) is not list
            or requirements != expected_requirements
        ):
            raise ArenaAttestationError("arena requirements do not match the contract")

        rebuilt = cls(
            process_id=document["process_id"],
            affinity=affinity,
            memory=memory,
            network=network,
            accelerators=accelerators,
        )
        _require_stored_pass(
            document["passed"], rebuilt.passed, "arena attestation"
        )
        return rebuilt


def _unescape_mount_field(value: str) -> str:
    return _MOUNT_ESCAPE_RE.sub(lambda match: _MOUNT_ESCAPES[match.group(1)], value)


def _resolve_cgroup_path(
    mount_root: str, mount_point: str, hierarchy_path: str, filename: str
) -> Path:
    root = PurePosixPath(mount_root)
    hierarchy = PurePosixPath(hierarchy_path)
    if not root.is_absolute() or not hierarchy.is_absolute():
        raise ArenaAttestationError("cgroup paths must be absolute")
    if hierarchy == root:
        relative = PurePosixPath(".")
    else:
        try:
            relative = hierarchy.relative_to(root)
        except ValueError as error:
            raise ArenaAttestationError(
                "cgroup hierarchy is outside its mounted root"
            ) from error
    point = Path(mount_point)
    if not point.is_absolute():
        raise ArenaAttestationError("cgroup mount point must be absolute")
    return point.joinpath(*relative.parts, filename)


def _find_cgroup_limit_path(cgroup_text: str, mountinfo_text: str) -> tuple[int, Path]:
    cgroups: list[tuple[str, tuple[str, ...], str]] = []
    for raw_line in cgroup_text.splitlines():
        fields = raw_line.split(":", 2)
        if len(fields) != 3 or not fields[0].isdigit() or not fields[2].startswith("/"):
            raise ArenaAttestationError("malformed /proc/self/cgroup evidence")
        cgroups.append((fields[0], tuple(filter(None, fields[1].split(","))), fields[2]))
    if not cgroups:
        raise ArenaAttestationError("empty /proc/self/cgroup evidence")

    mounts: list[tuple[str, str, str, tuple[str, ...]]] = []
    for raw_line in mountinfo_text.splitlines():
        fields = raw_line.split()
        try:
            separator = fields.index("-")
        except ValueError as error:
            raise ArenaAttestationError("malformed /proc/self/mountinfo evidence") from error
        if separator < 6 or len(fields) < separator + 4:
            raise ArenaAttestationError("malformed /proc/self/mountinfo evidence")
        filesystem = fields[separator + 1]
        if filesystem not in {"cgroup", "cgroup2"}:
            continue
        mounts.append(
            (
                filesystem,
                _unescape_mount_field(fields[3]),
                _unescape_mount_field(fields[4]),
                tuple(fields[separator + 3].split(",")),
            )
        )

    unified = [entry for entry in cgroups if entry[0] == "0" and not entry[1]]
    unified_mounts = [mount for mount in mounts if mount[0] == "cgroup2"]
    if unified:
        if len(unified) != 1 or len(unified_mounts) != 1:
            raise ArenaAttestationError("ambiguous cgroup v2 evidence")
        _, mount_root, mount_point, _ = unified_mounts[0]
        return 2, _resolve_cgroup_path(
            mount_root, mount_point, unified[0][2], "memory.max"
        )

    memory_groups = [entry for entry in cgroups if "memory" in entry[1]]
    memory_mounts = [
        mount
        for mount in mounts
        if mount[0] == "cgroup" and "memory" in mount[3]
    ]
    if len(memory_groups) != 1 or len(memory_mounts) != 1:
        raise ArenaAttestationError("unavailable or ambiguous cgroup v1 memory evidence")
    _, mount_root, mount_point, _ = memory_mounts[0]
    return 1, _resolve_cgroup_path(
        mount_root,
        mount_point,
        memory_groups[0][2],
        "memory.limit_in_bytes",
    )


def _normalize_rlimit(value: int) -> int | None:
    if type(value) is not int:
        raise ArenaAttestationError("RLIMIT_AS value is not an integer")
    if value == resource.RLIM_INFINITY:
        return None
    return _require_exact_int(value, "RLIMIT_AS value")


def _default_affinity_cpus() -> tuple[int, ...]:
    cpus = os.sched_getaffinity(0)
    return tuple(sorted(cpus))


def _default_memory_limits() -> MemoryLimitProbe:
    cgroup_text = Path("/proc/self/cgroup").read_text(encoding="ascii")
    mountinfo_text = Path("/proc/self/mountinfo").read_text(encoding="ascii")
    version, limit_path = _find_cgroup_limit_path(cgroup_text, mountinfo_text)
    raw_limit = limit_path.read_text(encoding="ascii").strip()
    if version == 2:
        if raw_limit == "max":
            cgroup_limit = None
        elif raw_limit.isascii() and raw_limit.isdecimal():
            cgroup_limit = int(raw_limit)
        else:
            raise ArenaAttestationError("malformed cgroup v2 memory.max value")
    else:
        if not (raw_limit.isascii() and raw_limit.isdecimal()):
            raise ArenaAttestationError(
                "malformed cgroup v1 memory.limit_in_bytes value"
            )
        raw_value = int(raw_limit)
        cgroup_limit = (
            None if raw_value >= _CGROUP_V1_UNLIMITED_THRESHOLD else raw_value
        )
    soft, hard = resource.getrlimit(resource.RLIMIT_AS)
    return MemoryLimitProbe(
        cgroup_version=version,
        cgroup_limit_path=str(limit_path),
        cgroup_raw_limit=raw_limit,
        cgroup_limit_bytes=cgroup_limit,
        rlimit_as_soft_bytes=_normalize_rlimit(soft),
        rlimit_as_hard_bytes=_normalize_rlimit(hard),
    )


def _default_network_interfaces() -> tuple[NetworkInterfaceProbe, ...]:
    interfaces: list[NetworkInterfaceProbe] = []
    for index, name in socket.if_nameindex():
        if "/" in name or "\x00" in name:
            raise ArenaAttestationError("kernel returned a malformed interface name")
        raw_type = Path("/sys/class/net", name, "type").read_text(
            encoding="ascii"
        ).strip()
        if not (raw_type.isascii() and raw_type.isdecimal()):
            raise ArenaAttestationError(f"malformed ARPHRD type for interface {name!r}")
        interfaces.append(NetworkInterfaceProbe(index, name, int(raw_type)))
    return tuple(sorted(interfaces, key=lambda interface: (interface.index, interface.name)))


def _matches_accelerator_pattern(path: str) -> bool:
    candidate = PurePosixPath(path)
    return (
        candidate == PurePosixPath("/dev/kfd")
        or (candidate.parent == PurePosixPath("/dev") and candidate.name.startswith("nvidia"))
        or (
            candidate.parent == PurePosixPath("/dev/dri")
            and candidate.name.startswith("renderD")
        )
    )


def _default_accelerator_devices() -> tuple[str, ...]:
    found: list[str] = []
    with os.scandir("/dev") as entries:
        for entry in entries:
            if entry.name == "kfd" or entry.name.startswith("nvidia"):
                found.append(f"/dev/{entry.name}")

    try:
        with os.scandir("/dev/dri") as entries:
            for entry in entries:
                if entry.name.startswith("renderD"):
                    found.append(f"/dev/dri/{entry.name}")
    except FileNotFoundError:
        # A missing DRI directory is positive evidence that it exposes no
        # render nodes.  Other errors (including permission denial) propagate.
        pass
    return tuple(sorted(set(found)))


def default_probe_set() -> ArenaProbeSet:
    """Return probes that observe the current Linux process namespaces."""

    return ArenaProbeSet(
        affinity_cpus=_default_affinity_cpus,
        memory_limits=_default_memory_limits,
        network_interfaces=_default_network_interfaces,
        accelerator_devices=_default_accelerator_devices,
    )


def _attest_affinity(probe: Callable[[], tuple[int, ...]]) -> AffinityEvidence:
    try:
        cpus = probe()
        if type(cpus) is not tuple:
            raise ArenaAttestationError("affinity probe did not return a tuple")
        return AffinityEvidence(True, cpus, None)
    except Exception as error:  # noqa: BLE001 - probe failures are evidence
        return AffinityEvidence(False, (), _probe_error(error))


def _attest_memory(probe: Callable[[], MemoryLimitProbe]) -> MemoryEvidence:
    try:
        value = probe()
        if type(value) is not MemoryLimitProbe:
            raise ArenaAttestationError("memory probe returned an invalid type")
        finite_hard_limits = tuple(
            limit
            for limit in (value.cgroup_limit_bytes, value.rlimit_as_hard_bytes)
            if limit is not None
        )
        effective = min(finite_hard_limits) if finite_hard_limits else None
        return MemoryEvidence(
            available=True,
            cgroup_version=value.cgroup_version,
            cgroup_limit_path=value.cgroup_limit_path,
            cgroup_raw_limit=value.cgroup_raw_limit,
            cgroup_limit_bytes=value.cgroup_limit_bytes,
            rlimit_as_soft_bytes=value.rlimit_as_soft_bytes,
            rlimit_as_hard_bytes=value.rlimit_as_hard_bytes,
            effective_limit_bytes=effective,
            error=None,
        )
    except Exception as error:  # noqa: BLE001 - probe failures are evidence
        return MemoryEvidence(False, None, None, None, None, None, None, None, _probe_error(error))


def _attest_network(
    probe: Callable[[], tuple[NetworkInterfaceProbe, ...]],
) -> NetworkEvidence:
    try:
        interfaces = probe()
        if type(interfaces) is not tuple:
            raise ArenaAttestationError("network probe did not return a tuple")
        return NetworkEvidence(True, interfaces, None)
    except Exception as error:  # noqa: BLE001 - probe failures are evidence
        return NetworkEvidence(False, (), _probe_error(error))


def _attest_accelerators(
    probe: Callable[[], tuple[str, ...]],
) -> AcceleratorEvidence:
    try:
        paths = probe()
        if type(paths) is not tuple:
            raise ArenaAttestationError("accelerator probe did not return a tuple")
        return AcceleratorEvidence(
            True, ACCELERATOR_DEVICE_PATTERNS, paths, None
        )
    except Exception as error:  # noqa: BLE001 - probe failures are evidence
        return AcceleratorEvidence(
            False, ACCELERATOR_DEVICE_PATTERNS, (), _probe_error(error)
        )


def attest_arena_runtime(probes: ArenaProbeSet | None = None) -> ArenaRuntimeAttestation:
    """Collect and evaluate current-runtime arena evidence.

    A supplied :class:`ArenaProbeSet` is useful for deterministic tests and
    alternate low-level collectors.  Regardless of the collector, malformed
    or unavailable evidence is represented in the result and makes
    ``passed`` false.
    """

    selected = default_probe_set() if probes is None else probes
    if type(selected) is not ArenaProbeSet:
        raise ArenaAttestationError("probes must be an ArenaProbeSet")
    return ArenaRuntimeAttestation(
        process_id=os.getpid(),
        affinity=_attest_affinity(selected.affinity_cpus),
        memory=_attest_memory(selected.memory_limits),
        network=_attest_network(selected.network_interfaces),
        accelerators=_attest_accelerators(selected.accelerator_devices),
    )
