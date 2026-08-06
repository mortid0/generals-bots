from __future__ import annotations

import copy
from collections.abc import Callable

import pytest

from competition import arena_attestation as A


GIB = 1024 * 1024 * 1024


def _memory(
    cgroup_bytes: int | None = 2 * GIB,
    *,
    hard_bytes: int | None = None,
    soft_bytes: int | None = None,
) -> A.MemoryLimitProbe:
    raw = "max" if cgroup_bytes is None else str(cgroup_bytes)
    return A.MemoryLimitProbe(
        cgroup_version=2,
        cgroup_limit_path="/sys/fs/cgroup/memory.max",
        cgroup_raw_limit=raw,
        cgroup_limit_bytes=cgroup_bytes,
        rlimit_as_soft_bytes=soft_bytes,
        rlimit_as_hard_bytes=hard_bytes,
    )


def _probes(
    *,
    affinity: Callable[[], tuple[int, ...]] | None = None,
    memory: Callable[[], A.MemoryLimitProbe] | None = None,
    network: Callable[[], tuple[A.NetworkInterfaceProbe, ...]] | None = None,
    accelerators: Callable[[], tuple[str, ...]] | None = None,
) -> A.ArenaProbeSet:
    return A.ArenaProbeSet(
        affinity_cpus=affinity or (lambda: (7,)),
        memory_limits=memory or _memory,
        network_interfaces=network
        or (lambda: (A.NetworkInterfaceProbe(1, "lo", 772),)),
        accelerator_devices=accelerators or (lambda: ()),
    )


def test_valid_runtime_records_strict_evidence_and_passes(monkeypatch):
    monkeypatch.setattr(A.os, "getpid", lambda: 1234)

    result = A.attest_arena_runtime(_probes())

    assert result.passed is True
    assert result.to_dict() == {
        "accelerators": {
            "available": True,
            "checked_patterns": [
                "/dev/nvidia*",
                "/dev/dri/renderD*",
                "/dev/kfd",
            ],
            "device_paths": [],
            "error": None,
            "passed": True,
        },
        "affinity": {
            "available": True,
            "cpus": [7],
            "error": None,
            "passed": True,
        },
        "format": A.FORMAT,
        "format_version": 1,
        "memory": {
            "available": True,
            "cgroup_limit_bytes": 2 * GIB,
            "cgroup_limit_path": "/sys/fs/cgroup/memory.max",
            "cgroup_raw_limit": str(2 * GIB),
            "cgroup_version": 2,
            "effective_limit_bytes": 2 * GIB,
            "error": None,
            "passed": True,
            "rlimit_as_hard_bytes": None,
            "rlimit_as_soft_bytes": None,
        },
        "network": {
            "available": True,
            "error": None,
            "interfaces": [{"arphrd_type": 772, "index": 1, "name": "lo"}],
            "passed": True,
        },
        "passed": True,
        "process_id": 1234,
        "requirements": {
            "accelerator_device_patterns": [
                "/dev/nvidia*",
                "/dev/dri/renderD*",
                "/dev/kfd",
            ],
            "affinity_cpu_count": 1,
            "loopback_arphrd_type": 772,
            "max_memory_bytes": 2 * GIB,
            "network_interfaces": ["lo"],
        },
    }
    assert A.ArenaRuntimeAttestation.from_dict(result.to_dict()) == result


@pytest.mark.parametrize(
    ("mutate", "match"),
    [
        (lambda value: value["affinity"].update(passed=False), "passed"),
        (lambda value: value.update(passed=False), "passed"),
        (
            lambda value: value["requirements"].update(max_memory_bytes=4 * GIB),
            "requirements",
        ),
        (lambda value: value.update(unexpected=True), "keys mismatch"),
        (lambda value: value["network"].pop("error"), "keys mismatch"),
        (lambda value: value["affinity"].update(cpus=[-1]), "nonnegative"),
    ],
)
def test_serialized_attestation_rejects_tampering_and_schema_drift(mutate, match):
    document = copy.deepcopy(A.attest_arena_runtime(_probes()).to_dict())
    mutate(document)

    with pytest.raises(A.ArenaAttestationError, match=match):
        A.ArenaRuntimeAttestation.from_dict(document)


@pytest.mark.parametrize(
    ("override", "component"),
    [
        ({"affinity": lambda: (0, 1)}, "affinity"),
        ({"memory": lambda: _memory(2 * GIB + 1)}, "memory"),
        (
            {
                "network": lambda: (
                    A.NetworkInterfaceProbe(1, "lo", 772),
                    A.NetworkInterfaceProbe(2, "eth0", 1),
                )
            },
            "network",
        ),
        ({"accelerators": lambda: ("/dev/nvidia0",)}, "accelerators"),
        ({"accelerators": lambda: ("/dev/dri/renderD128",)}, "accelerators"),
        ({"accelerators": lambda: ("/dev/kfd",)}, "accelerators"),
    ],
)
def test_each_violated_constraint_fails_the_whole_attestation(override, component):
    result = A.attest_arena_runtime(_probes(**override))

    assert result.passed is False
    assert getattr(result, component).available is True
    assert getattr(result, component).passed is False


def test_effective_memory_cap_uses_cgroup_and_raiseable_rlimit_hard_limit():
    cgroup_wins = A.attest_arena_runtime(
        _probes(memory=lambda: _memory(2 * GIB, hard_bytes=None))
    )
    rlimit_wins = A.attest_arena_runtime(
        _probes(memory=lambda: _memory(4 * GIB, hard_bytes=2 * GIB))
    )
    raiseable_soft_limit = A.attest_arena_runtime(
        _probes(
            memory=lambda: _memory(
                None,
                soft_bytes=2 * GIB,
                hard_bytes=None,
            )
        )
    )

    assert cgroup_wins.memory.effective_limit_bytes == 2 * GIB
    assert cgroup_wins.memory.passed is True
    assert rlimit_wins.memory.effective_limit_bytes == 2 * GIB
    assert rlimit_wins.memory.passed is True
    assert raiseable_soft_limit.memory.effective_limit_bytes is None
    assert raiseable_soft_limit.memory.passed is False


def _raises(error: Exception):
    def probe():
        raise error

    return probe


@pytest.mark.parametrize(
    ("override", "component"),
    [
        ({"affinity": _raises(OSError("affinity unavailable"))}, "affinity"),
        ({"memory": _raises(PermissionError("cgroup denied"))}, "memory"),
        ({"network": _raises(OSError("namespace unavailable"))}, "network"),
        (
            {"accelerators": _raises(PermissionError("device scan denied"))},
            "accelerators",
        ),
    ],
)
def test_probe_exceptions_are_recorded_and_fail_closed(override, component):
    result = A.attest_arena_runtime(_probes(**override))
    evidence = getattr(result, component)

    assert result.passed is False
    assert evidence.available is False
    assert evidence.passed is False
    assert "unavailable" in evidence.error or "denied" in evidence.error


@pytest.mark.parametrize(
    ("override", "component"),
    [
        ({"affinity": lambda: [0]}, "affinity"),
        ({"affinity": lambda: (True,)}, "affinity"),
        ({"memory": lambda: {"cgroup_limit_bytes": 2 * GIB}}, "memory"),
        ({"network": lambda: [A.NetworkInterfaceProbe(1, "lo", 772)]}, "network"),
        ({"network": lambda: ("lo",)}, "network"),
        ({"accelerators": lambda: []}, "accelerators"),
        ({"accelerators": lambda: ("/tmp/fake-gpu",)}, "accelerators"),
    ],
)
def test_malformed_probe_values_are_unavailable_and_fail_closed(override, component):
    result = A.attest_arena_runtime(_probes(**override))
    evidence = getattr(result, component)

    assert result.passed is False
    assert evidence.available is False
    assert evidence.passed is False
    assert "ArenaAttestationError" in evidence.error


def test_memory_probe_rejects_inconsistent_raw_and_normalized_values():
    with pytest.raises(A.ArenaAttestationError, match="does not match"):
        A.MemoryLimitProbe(
            cgroup_version=2,
            cgroup_limit_path="/sys/fs/cgroup/memory.max",
            cgroup_raw_limit=str(2 * GIB),
            cgroup_limit_bytes=GIB,
            rlimit_as_soft_bytes=None,
            rlimit_as_hard_bytes=None,
        )

    v1_unlimited = A.MemoryLimitProbe(
        cgroup_version=1,
        cgroup_limit_path="/sys/fs/cgroup/memory/memory.limit_in_bytes",
        cgroup_raw_limit=str(1 << 60),
        cgroup_limit_bytes=None,
        rlimit_as_soft_bytes=None,
        rlimit_as_hard_bytes=None,
    )
    assert v1_unlimited.cgroup_limit_bytes is None


def test_cgroup_path_resolution_supports_v2_and_v1_mounts():
    v2 = A._find_cgroup_limit_path(
        "0::/arena/job\n",
        "29 23 0:26 / /sys/fs/cgroup rw - cgroup2 cgroup rw\n",
    )
    v1 = A._find_cgroup_limit_path(
        "5:cpu:/arena/job\n4:memory:/arena/job\n",
        "30 23 0:27 / /sys/fs/cgroup/memory rw - cgroup cgroup rw,memory\n",
    )

    assert v2 == (2, A.Path("/sys/fs/cgroup/arena/job/memory.max"))
    assert v1 == (
        1,
        A.Path(
            "/sys/fs/cgroup/memory/arena/job/memory.limit_in_bytes"
        ),
    )


def test_live_probe_returns_strict_evidence_without_claiming_this_host_is_arena():
    result = A.attest_arena_runtime()
    document = result.to_dict()

    assert type(result.passed) is bool
    assert document["format"] == A.FORMAT
    assert document["passed"] == all(
        document[name]["passed"]
        for name in ("affinity", "memory", "network", "accelerators")
    )
