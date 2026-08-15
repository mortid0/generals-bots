"""Exact fail-before-work runtime contract for the LG-45 corpus pipeline.

The retained routes-v4 episode publisher was sealed under CPython 3.12.10,
NumPy 2.4.6, and zlib 1.3.1.  The interactive shell currently resolves
``python3`` to a different interpreter, so production commands must enter
through the companion launcher and its single ``.venv-train`` environment.

This module is standard-library-only until ``current_identity`` explicitly
imports NumPy.  It never initializes a JAX backend, opens a corpus output, or
authorizes bulk generation.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import sys
import sysconfig
from types import MappingProxyType
from typing import Any, Mapping, Sequence
import zlib


FORMAT = "lg45-corpus-production-runtime"
VERSION = 1
PREFLIGHT_FORMAT = "lg45-corpus-production-runtime-preflight"
ENVIRONMENT_DIRECTORY = ".venv-train"

SEALED_PUBLISHER_RUN = (
    "artifacts/"
    "lg45_v2_real_strata_gate_fullatlas_contactv2_routesv4_train_"
    "published_20260814/run.json"
)
SEALED_PUBLISHER_RUN_SHA256 = (
    "e6c9df29d78057a79d0dc8676b9f5d2968a03398e5978f09bb72c27653b9bdde"
)
SEALED_PUBLISHER_CONTRACT_SHA256 = (
    "56d03dd26c09f89fd0015843ae87fde4a0417cd9933ca2039e4a24d739fc649a"
)
SEALED_PUBLISHER_RUNTIME: Mapping[str, str] = MappingProxyType(
    {
        "numpy": "2.4.6",
        "platform": "cpu",
        "python": "3.12.10",
        "python_implementation": "CPython",
        "zlib_compile": "1.3.1",
        "zlib_runtime": "1.3.1",
    }
)

EXPECTED_DISTRIBUTIONS: Mapping[str, Mapping[str, str]] = MappingProxyType(
    {
        "numpy": MappingProxyType(
            {
                "record_sha256": (
                    "ee5089590979ab98d534e98f6a7e198f7160738424dd609045ba1dea968d0f35"
                ),
                "version": "2.4.6",
            }
        ),
        "jax": MappingProxyType(
            {
                "record_sha256": (
                    "c077f9f90259816655818c4dade74b0469025e59150308776aa79c36214f9594"
                ),
                "version": "0.11.0",
            }
        ),
        "jaxlib": MappingProxyType(
            {
                "record_sha256": (
                    "a6ac7f8cc692594ac167e6de2014fdec932189bd0e5b56003930c92459891751"
                ),
                "version": "0.11.0",
            }
        ),
        "jax-cuda13-pjrt": MappingProxyType(
            {
                "record_sha256": (
                    "eaf11603ea7eb02f6d816f476d95d13b4a74d6a47237c5edf7a6725f9f861b73"
                ),
                "version": "0.11.0",
            }
        ),
        "jax-cuda13-plugin": MappingProxyType(
            {
                "record_sha256": (
                    "1da984a30661d3f30aff885cb83d5c1f80f50bca713d19b2fdea1da10adc419f"
                ),
                "version": "0.11.0",
            }
        ),
    }
)

EXPECTED_IDENTITY: Mapping[str, Any] = MappingProxyType(
    {
        "byteorder": "little",
        "distributions": EXPECTED_DISTRIBUTIONS,
        "libc_name": "glibc",
        "libc_version": "2.39",
        "machine": "x86_64",
        "numpy_runtime": "2.4.6",
        "pyvenv_cfg_sha256": (
            "33a17fb438b64220f1161e91c779296bfd2f2e4b3c4e45ee71a8c8087c7dfa1e"
        ),
        "python_binary_sha256": (
            "bb51835a056505237a67178912a78185ce18a378d65cc3a97f2bc1ed1629010c"
        ),
        "python_cache_tag": "cpython-312",
        "python_executable": ".venv-train/bin/python",
        "python_implementation": "CPython",
        "python_prefix": ".venv-train",
        "python_version": "3.12.10",
        "system": "Linux",
        "sysconfig_platform": "linux-x86_64",
        "zlib_compile": "1.3.1",
        "zlib_runtime": "1.3.1",
    }
)

SOURCE_BINDINGS: Mapping[str, str] = MappingProxyType(
    {
        "scripts/lg45_audit_v2_corpus.py": (
            "a17bbbf579d6159202e48e28ca80fcbea0ce24214cb7ea0cf2a964f4a25ecae9"
        ),
        "scripts/lg45_commit_matched_source.py": (
            "e34284453f859aec0dd267cfc1f0defc362fd99c0b6ade3e23b903a288886be3"
        ),
        "scripts/lg45_generate_v2_engineering.py": (
            "642c0fe7e8993fa91739db76252891e1c7a77f6bf70db4d302004255bf4f36e8"
        ),
        "scripts/lg45_materialize_v2_episode_corpus.py": (
            "488078043453d20c5a22e642a089640597059751634dbc16a876d49dd748cc20"
        ),
        "scripts/lg45_run_v2_production.py": (
            "8f20f9f3b7fe497ad6024fd4e31371c1213a2ae38747163863b3f44f08f726b8"
        ),
        "training/lg45/corpus_v2_episode_compactor.py": (
            "0206e285fd2c475057e69d4f375e02b173d90c7863f807949202360715f4d608"
        ),
        "training/lg45/corpus_v2_episode_publisher.py": (
            "af4aed7deacf950f1ecc28b7ff79f63675809b156c51514d4833a6396c335998"
        ),
        "training/lg45/corpus_v2_matched_compactor.py": (
            "9b879351f4700eff2e7cb00bd7ea0e978626c3a88f358bc06c1105fd25fdcffa"
        ),
        "training/lg45/corpus_v2_matched_source.py": (
            "5bf7a6d8bce7836d0cd920eccfb58fbef8970931a93ab36d16259e6a8d201bde"
        ),
    }
)

STAGES: Mapping[str, Mapping[str, Any]] = MappingProxyType(
    {
        "generator": MappingProxyType(
            {
                "arguments_prefix": ("--platform", "gpu"),
                "entrypoint": "scripts/lg45_generate_v2_engineering.py",
                "platform": "gpu",
            }
        ),
        "matched-source": MappingProxyType(
            {
                "arguments_prefix": ("source",),
                "entrypoint": "scripts/lg45_commit_matched_source.py",
                "platform": "cpu",
            }
        ),
        "compactor": MappingProxyType(
            {
                "arguments_prefix": ("compact",),
                "entrypoint": "scripts/lg45_commit_matched_source.py",
                "platform": "cpu",
            }
        ),
        "publisher": MappingProxyType(
            {
                "arguments_prefix": (),
                "entrypoint": "scripts/lg45_materialize_v2_episode_corpus.py",
                "platform": "cpu",
            }
        ),
        "qa": MappingProxyType(
            {
                "arguments_prefix": (),
                "entrypoint": "scripts/lg45_audit_v2_corpus.py",
                "platform": "cpu",
            }
        ),
    }
)

_COMMON_ENVIRONMENT: Mapping[str, str] = MappingProxyType(
    {
        "LC_ALL": "C.UTF-8",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONHASHSEED": "0",
        "PYTHONNOUSERSITE": "1",
        "TZ": "UTC",
    }
)
_REMOVED_ENVIRONMENT = (
    "PYTHONHOME",
    "PYTHONPATH",
    "PYTHONSTARTUP",
    "PYTHONUSERBASE",
)


class CorpusProductionRuntimeError(RuntimeError):
    """The process or source tree differs from the exact production runtime."""


def repository_root() -> Path:
    return Path(__file__).resolve().parents[2]


def expected_python(repository: Path | None = None) -> Path:
    root = repository_root() if repository is None else Path(repository).resolve()
    return root / ENVIRONMENT_DIRECTORY / "bin/python"


def validate_environment_bootstrap(repository: Path | None = None) -> dict[str, str]:
    """Authenticate the interpreter bytes before executing the venv."""

    root = repository_root() if repository is None else Path(repository).resolve()
    python = expected_python(root)
    resolved = python.resolve()
    config = root / ENVIRONMENT_DIRECTORY / "pyvenv.cfg"
    if not python.is_file() or not resolved.is_file():
        raise CorpusProductionRuntimeError("exact production Python is absent")
    if config.is_symlink() or not config.is_file():
        raise CorpusProductionRuntimeError("exact production pyvenv.cfg is absent or unsafe")
    binary_sha256 = _file_sha256(resolved)
    config_sha256 = _file_sha256(config)
    if binary_sha256 != EXPECTED_IDENTITY["python_binary_sha256"]:
        raise CorpusProductionRuntimeError("exact production Python binary hash changed")
    if config_sha256 != EXPECTED_IDENTITY["pyvenv_cfg_sha256"]:
        raise CorpusProductionRuntimeError("exact production pyvenv.cfg hash changed")
    return {
        "python_binary_sha256": binary_sha256,
        "pyvenv_cfg_sha256": config_sha256,
    }


def _canonical_json(value: Any) -> bytes:
    return json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("ascii")


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(8 << 20), b""):
                digest.update(block)
    except OSError as error:
        raise CorpusProductionRuntimeError(f"cannot hash required file: {path}") from error
    return digest.hexdigest()


def _distribution_identity(name: str) -> dict[str, str]:
    try:
        distribution = importlib.metadata.distribution(name)
    except importlib.metadata.PackageNotFoundError as error:
        raise CorpusProductionRuntimeError(f"required distribution is absent: {name}") from error
    files = distribution.files
    if files is None:
        raise CorpusProductionRuntimeError(f"distribution has no installed file manifest: {name}")
    records = [item for item in files if str(item).endswith(".dist-info/RECORD")]
    if len(records) != 1:
        raise CorpusProductionRuntimeError(f"distribution RECORD is ambiguous: {name}")
    record = Path(distribution.locate_file(records[0]))
    if record.is_symlink() or not record.is_file():
        raise CorpusProductionRuntimeError(f"distribution RECORD is unsafe: {name}")
    return {
        "record_sha256": _file_sha256(record),
        "version": distribution.version,
    }


def _relative_process_path(path: str | os.PathLike[str], root: Path) -> str:
    value = Path(path).absolute()
    try:
        return value.relative_to(root).as_posix()
    except ValueError:
        return str(value)


def current_identity(repository: Path | None = None) -> dict[str, Any]:
    """Inspect exact interpreter/package/ABI identity without initializing JAX."""

    root = repository_root() if repository is None else Path(repository).resolve()
    try:
        numpy = importlib.import_module("numpy")
    except (ImportError, OSError) as error:
        raise CorpusProductionRuntimeError("NumPy cannot be imported") from error
    libc_name, libc_version = platform.libc_ver()
    return {
        "byteorder": sys.byteorder,
        "distributions": {
            name: _distribution_identity(name) for name in EXPECTED_DISTRIBUTIONS
        },
        "libc_name": libc_name,
        "libc_version": libc_version,
        "machine": platform.machine(),
        "numpy_runtime": str(numpy.__version__),
        "pyvenv_cfg_sha256": _file_sha256(
            root / ENVIRONMENT_DIRECTORY / "pyvenv.cfg"
        ),
        "python_binary_sha256": _file_sha256(Path(sys.executable).resolve()),
        "python_cache_tag": sys.implementation.cache_tag,
        "python_executable": _relative_process_path(sys.executable, root),
        "python_implementation": platform.python_implementation(),
        "python_prefix": _relative_process_path(sys.prefix, root),
        "python_version": platform.python_version(),
        "system": platform.system(),
        "sysconfig_platform": sysconfig.get_platform(),
        "zlib_compile": zlib.ZLIB_VERSION,
        "zlib_runtime": zlib.ZLIB_RUNTIME_VERSION,
    }


def _plain_expected_identity() -> dict[str, Any]:
    return {
        **{key: value for key, value in EXPECTED_IDENTITY.items() if key != "distributions"},
        "distributions": {
            name: dict(value) for name, value in EXPECTED_DISTRIBUTIONS.items()
        },
    }


def validate_identity(value: Mapping[str, Any]) -> dict[str, Any]:
    expected = _plain_expected_identity()
    if not isinstance(value, Mapping) or dict(value) != expected:
        differences = []
        actual = dict(value) if isinstance(value, Mapping) else {}
        for name in sorted(set(expected) | set(actual)):
            if expected.get(name) != actual.get(name):
                differences.append(name)
        raise CorpusProductionRuntimeError(
            "production runtime identity mismatch: " + ", ".join(differences)
        )
    return expected


def validate_source_bindings(repository: Path | None = None) -> dict[str, str]:
    root = repository_root() if repository is None else Path(repository).resolve()
    result = {}
    for relative, expected in SOURCE_BINDINGS.items():
        path = root / relative
        if path.is_symlink() or not path.is_file():
            raise CorpusProductionRuntimeError(f"bound production source is unsafe: {relative}")
        actual = _file_sha256(path)
        if actual != expected:
            raise CorpusProductionRuntimeError(f"bound production source changed: {relative}")
        result[relative] = actual
    return result


def validate_sealed_publisher_anchor(repository: Path | None = None) -> dict[str, Any]:
    root = repository_root() if repository is None else Path(repository).resolve()
    path = root / SEALED_PUBLISHER_RUN
    if path.is_symlink() or not path.is_file():
        raise CorpusProductionRuntimeError("sealed publisher runtime anchor is absent or unsafe")
    if _file_sha256(path) != SEALED_PUBLISHER_RUN_SHA256:
        raise CorpusProductionRuntimeError("sealed publisher runtime anchor hash changed")
    try:
        value = json.loads(path.read_bytes())
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise CorpusProductionRuntimeError("sealed publisher runtime anchor is invalid JSON") from error
    if (
        not isinstance(value, dict)
        or value.get("format") != "lg45-episode-major-pair-publisher"
        or value.get("version") != 3
        or value.get("contract_sha256") != SEALED_PUBLISHER_CONTRACT_SHA256
        or value.get("runtime") != dict(SEALED_PUBLISHER_RUNTIME)
    ):
        raise CorpusProductionRuntimeError("sealed publisher runtime anchor identity changed")
    return {
        "contract_sha256": SEALED_PUBLISHER_CONTRACT_SHA256,
        "path": SEALED_PUBLISHER_RUN,
        "runtime": dict(SEALED_PUBLISHER_RUNTIME),
        "sha256": SEALED_PUBLISHER_RUN_SHA256,
    }


def runtime_contract() -> dict[str, Any]:
    descriptor = {
        "environment_directory": ENVIRONMENT_DIRECTORY,
        "expected_identity": _plain_expected_identity(),
        "format": FORMAT,
        "removed_environment": list(_REMOVED_ENVIRONMENT),
        "required_environment": dict(_COMMON_ENVIRONMENT),
        "sealed_publisher_anchor": {
            "contract_sha256": SEALED_PUBLISHER_CONTRACT_SHA256,
            "path": SEALED_PUBLISHER_RUN,
            "runtime": dict(SEALED_PUBLISHER_RUNTIME),
            "sha256": SEALED_PUBLISHER_RUN_SHA256,
        },
        "source_bindings": dict(SOURCE_BINDINGS),
        "stages": {
            name: {
                "arguments_prefix": list(value["arguments_prefix"]),
                "entrypoint": value["entrypoint"],
                "platform": value["platform"],
            }
            for name, value in STAGES.items()
        },
        "version": VERSION,
    }
    return {
        **descriptor,
        "contract_sha256": hashlib.sha256(_canonical_json(descriptor)).hexdigest(),
    }


def stage_environment(
    stage: str | None, base: Mapping[str, str] | None = None
) -> dict[str, str]:
    if stage is not None and stage not in STAGES:
        raise CorpusProductionRuntimeError(f"unknown production stage {stage!r}")
    result = dict(os.environ if base is None else base)
    for name in _REMOVED_ENVIRONMENT:
        result.pop(name, None)
    result.update(_COMMON_ENVIRONMENT)
    if stage is not None:
        if STAGES[stage]["platform"] == "gpu":
            result["CUDA_VISIBLE_DEVICES"] = "0"
            result["JAX_PLATFORMS"] = "cuda"
        else:
            result["CUDA_VISIBLE_DEVICES"] = ""
            result["JAX_PLATFORMS"] = "cpu"
    return result


def _without_generator_platform(arguments: Sequence[str]) -> tuple[str, ...]:
    result = []
    index = 0
    while index < len(arguments):
        item = arguments[index]
        if item == "--platform":
            if index + 1 >= len(arguments):
                raise CorpusProductionRuntimeError("--platform requires a value")
            if arguments[index + 1] != "gpu":
                raise CorpusProductionRuntimeError("production generator platform is pinned to gpu")
            index += 2
            continue
        if item.startswith("--platform="):
            if item != "--platform=gpu":
                raise CorpusProductionRuntimeError("production generator platform is pinned to gpu")
            index += 1
            continue
        result.append(item)
        index += 1
    return tuple(result)


def stage_command(
    stage: str,
    arguments: Sequence[str],
    *,
    repository: Path | None = None,
) -> tuple[str, ...]:
    if stage not in STAGES:
        raise CorpusProductionRuntimeError(f"unknown production stage {stage!r}")
    if isinstance(arguments, (str, bytes)) or any(type(item) is not str for item in arguments):
        raise TypeError("stage arguments must be a sequence of strings")
    root = repository_root() if repository is None else Path(repository).resolve()
    validate_environment_bootstrap(root)
    python = expected_python(root)
    spec = STAGES[stage]
    forwarded = tuple(arguments)
    if stage == "generator":
        forwarded = _without_generator_platform(forwarded)
    module = spec["entrypoint"].removesuffix(".py").replace("/", ".")
    return (
        str(python),
        "-m",
        module,
        *spec["arguments_prefix"],
        *forwarded,
    )


def needs_interpreter_bootstrap(repository: Path | None = None) -> bool:
    root = repository_root() if repository is None else Path(repository).resolve()
    return (
        Path(sys.executable).absolute() != expected_python(root).absolute()
        or Path(sys.prefix).absolute() != (root / ENVIRONMENT_DIRECTORY).absolute()
    )


def preflight(stage: str | None = None) -> dict[str, Any]:
    if stage is not None and stage not in STAGES:
        raise CorpusProductionRuntimeError(f"unknown production stage {stage!r}")
    identity = current_identity()
    validate_identity(identity)
    source = validate_source_bindings()
    anchor = validate_sealed_publisher_anchor()
    contract = runtime_contract()
    return {
        "authorizes_bulk_generation": False,
        "format": PREFLIGHT_FORMAT,
        "identity": identity,
        "production_runtime_compatible": True,
        "runtime_contract_sha256": contract["contract_sha256"],
        "sealed_publisher_anchor": anchor,
        "source_binding_sha256": hashlib.sha256(
            _canonical_json(source)
        ).hexdigest(),
        "stage": stage,
        "stage_environment": (
            None
            if stage is None
            else {
                "CUDA_VISIBLE_DEVICES": stage_environment(stage, {})[
                    "CUDA_VISIBLE_DEVICES"
                ],
                "JAX_PLATFORMS": stage_environment(stage, {})["JAX_PLATFORMS"],
            }
        ),
        "version": VERSION,
    }


__all__ = [
    "ENVIRONMENT_DIRECTORY",
    "EXPECTED_DISTRIBUTIONS",
    "EXPECTED_IDENTITY",
    "FORMAT",
    "PREFLIGHT_FORMAT",
    "SEALED_PUBLISHER_RUNTIME",
    "SOURCE_BINDINGS",
    "STAGES",
    "VERSION",
    "CorpusProductionRuntimeError",
    "current_identity",
    "expected_python",
    "needs_interpreter_bootstrap",
    "preflight",
    "repository_root",
    "runtime_contract",
    "stage_command",
    "stage_environment",
    "validate_identity",
    "validate_environment_bootstrap",
    "validate_sealed_publisher_anchor",
    "validate_source_bindings",
]
