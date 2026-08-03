#!/usr/bin/env python3
"""Print the runtime facts needed to validate a JAX training environment.

The report intentionally uses both JAX and ``nvidia-smi``. JAX proves which
backend the process can actually use; ``nvidia-smi`` supplies the physical GPU
memory and driver version even when the JAX plugin is misconfigured.
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
from typing import Any


def _nvidia_smi() -> list[dict[str, str]]:
    command = [
        "nvidia-smi",
        "--query-gpu=name,memory.total,driver_version",
        "--format=csv,noheader,nounits",
    ]
    try:
        result = subprocess.run(command, check=True, capture_output=True, text=True)
    except (FileNotFoundError, subprocess.CalledProcessError):
        return []

    gpus = []
    for line in result.stdout.splitlines():
        fields = [field.strip() for field in line.split(",")]
        if len(fields) == 3:
            name, memory_mib, driver = fields
            gpus.append({"name": name, "memory_mib": memory_mib, "driver": driver})
    return gpus


def collect_report() -> tuple[dict[str, Any], bool]:
    report: dict[str, Any] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "nvidia_smi": _nvidia_smi(),
    }

    try:
        import jax
        import jaxlib
    except ImportError as error:
        report["jax_error"] = str(error)
        return report, False

    devices = []
    for device in jax.devices():
        memory_stats = device.memory_stats() or {}
        devices.append(
            {
                "id": device.id,
                "platform": device.platform,
                "kind": device.device_kind,
                "allocator_limit_bytes": memory_stats.get("bytes_limit"),
            }
        )

    backend = jax.default_backend()
    report.update(
        {
            "jax": jax.__version__,
            "jaxlib": jaxlib.__version__,
            "backend": backend,
            "devices": devices,
        }
    )
    has_gpu = backend == "gpu" and any(device["platform"] == "gpu" for device in devices)
    return report, has_gpu


def _print_human(report: dict[str, Any]) -> None:
    print(f"Python: {report['python']}")
    print(f"Platform: {report['platform']}")
    if "jax_error" in report:
        print(f"JAX: unavailable ({report['jax_error']})")
    else:
        print(f"JAX: {report['jax']}")
        print(f"jaxlib: {report['jaxlib']}")
        print(f"Backend: {report['backend']}")
        for device in report["devices"]:
            memory = device["allocator_limit_bytes"]
            memory_text = "unknown" if memory is None else f"{memory / 2**30:.2f} GiB"
            print(
                f"JAX device {device['id']}: platform={device['platform']} "
                f"kind={device['kind']} allocator_limit={memory_text}"
            )
    for index, gpu in enumerate(report["nvidia_smi"]):
        print(
            f"NVIDIA GPU {index}: {gpu['name']}, {gpu['memory_mib']} MiB, "
            f"driver {gpu['driver']}"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    parser.add_argument(
        "--require-gpu",
        action="store_true",
        help="return non-zero unless JAX is actually using a GPU backend",
    )
    args = parser.parse_args()

    report, has_gpu = collect_report()
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        _print_human(report)

    if args.require_gpu and not has_gpu:
        print("error: JAX is not using a GPU backend", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
