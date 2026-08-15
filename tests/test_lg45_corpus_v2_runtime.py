"""Exact single-runtime preflight and launcher tests for corpus production."""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from training.lg45 import corpus_v2_runtime as R


REPOSITORY = Path(__file__).resolve().parents[1]
LAUNCHER = REPOSITORY / "scripts/lg45_run_v2_production.py"
EXACT_PYTHON = REPOSITORY / ".venv-train/bin/python"
CPU_PYTHON = REPOSITORY / ".venv-cpu/bin/python"


def _run(*arguments: str, executable: Path | None = None):
    return subprocess.run(
        [str(sys.executable if executable is None else executable), str(LAUNCHER), *arguments],
        cwd=REPOSITORY,
        env=os.environ.copy(),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=60.0,
        check=False,
    )


def test_runtime_contract_pins_one_venv_and_all_five_stage_platforms():
    contract = R.runtime_contract()

    assert contract["format"] == R.FORMAT
    assert contract["version"] == 1
    assert contract["environment_directory"] == ".venv-train"
    assert contract["expected_identity"]["python_version"] == "3.12.10"
    assert contract["expected_identity"]["numpy_runtime"] == "2.4.6"
    assert contract["expected_identity"]["zlib_compile"] == "1.3.1"
    assert contract["expected_identity"]["zlib_runtime"] == "1.3.1"
    assert contract["expected_identity"]["system"] == "Linux"
    assert contract["expected_identity"]["machine"] == "x86_64"
    assert R.validate_environment_bootstrap() == {
        "python_binary_sha256": contract["expected_identity"][
            "python_binary_sha256"
        ],
        "pyvenv_cfg_sha256": contract["expected_identity"][
            "pyvenv_cfg_sha256"
        ],
    }
    assert set(contract["stages"]) == {
        "generator",
        "matched-source",
        "compactor",
        "publisher",
        "qa",
    }
    assert contract["stages"]["generator"]["platform"] == "gpu"
    assert {
        value["platform"]
        for name, value in contract["stages"].items()
        if name != "generator"
    } == {"cpu"}
    assert contract["sealed_publisher_anchor"]["runtime"] == {
        "numpy": "2.4.6",
        "platform": "cpu",
        "python": "3.12.10",
        "python_implementation": "CPython",
        "zlib_compile": "1.3.1",
        "zlib_runtime": "1.3.1",
    }


def test_identity_and_source_contracts_fail_closed_on_mutation():
    expected = copy.deepcopy(R.runtime_contract()["expected_identity"])
    assert R.validate_identity(expected) == expected
    expected["python_version"] = "3.13.11"
    with pytest.raises(R.CorpusProductionRuntimeError, match="python_version"):
        R.validate_identity(expected)

    assert R.validate_source_bindings() == dict(R.SOURCE_BINDINGS)
    anchor = R.validate_sealed_publisher_anchor()
    assert anchor["sha256"] == R.SEALED_PUBLISHER_RUN_SHA256
    assert anchor["runtime"] == dict(R.SEALED_PUBLISHER_RUNTIME)


def test_stage_environments_remove_python_contamination_and_pin_platform():
    contaminated = {
        "PATH": "/usr/bin",
        "PYTHONHOME": "/wrong",
        "PYTHONPATH": "/wrong",
        "PYTHONSTARTUP": "/wrong",
        "PYTHONUSERBASE": "/wrong",
    }
    cpu = R.stage_environment("publisher", contaminated)
    gpu = R.stage_environment("generator", contaminated)

    for name in ("PYTHONHOME", "PYTHONPATH", "PYTHONSTARTUP", "PYTHONUSERBASE"):
        assert name not in cpu and name not in gpu
    assert cpu["CUDA_VISIBLE_DEVICES"] == ""
    assert cpu["JAX_PLATFORMS"] == "cpu"
    assert gpu["CUDA_VISIBLE_DEVICES"] == "0"
    assert gpu["JAX_PLATFORMS"] == "cuda"
    assert cpu["PYTHONHASHSEED"] == gpu["PYTHONHASHSEED"] == "0"
    assert cpu["PYTHONNOUSERSITE"] == gpu["PYTHONNOUSERSITE"] == "1"


def test_stage_commands_route_existing_clis_and_pin_generator_gpu():
    generator = R.stage_command("generator", ("--dry-run",))
    matched = R.stage_command("matched-source", ("--dry-run",))
    compact = R.stage_command("compactor", ("--dry-run",))

    assert Path(generator[0]).absolute() == EXACT_PYTHON.absolute()
    assert generator[1:3] == ("-m", "scripts.lg45_generate_v2_engineering")
    assert generator[3:5] == ("--platform", "gpu")
    assert generator[-1] == "--dry-run"
    assert matched[1:3] == ("-m", "scripts.lg45_commit_matched_source")
    assert matched[3] == "source"
    assert compact[3] == "compact"
    assert R.stage_command("generator", ("--platform", "gpu", "--dry-run")) == generator
    with pytest.raises(R.CorpusProductionRuntimeError, match="pinned to gpu"):
        R.stage_command("generator", ("--platform", "cpu", "--dry-run"))


def test_launcher_bootstraps_default_python_before_runtime_preflight():
    result = _run("preflight", "qa")

    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["event"] == "runtime_preflight"
    assert payload["production_runtime_compatible"] is True
    assert payload["authorizes_bulk_generation"] is False
    assert payload["identity"]["python_executable"] == ".venv-train/bin/python"
    assert payload["identity"]["python_version"] == "3.12.10"
    assert payload["identity"]["zlib_runtime"] == "1.3.1"
    assert payload["stage_environment"] == {
        "CUDA_VISIBLE_DEVICES": "",
        "JAX_PLATFORMS": "cpu",
    }


@pytest.mark.parametrize(
    "stage,needle",
    (
        ("generator", "--board-round-capacity"),
        ("matched-source", "--target-episode-sequence"),
        ("compactor", "--source-root"),
        ("publisher", "--counterfactual-oracle"),
        ("qa", "--heldout-manifest"),
    ),
)
def test_launcher_preflights_then_routes_help_without_corpus_work(stage, needle):
    result = _run(stage, "--", "--help")

    assert result.returncode == 0, result.stderr
    assert needle in result.stdout
    event = json.loads(result.stderr.splitlines()[0])
    assert event["event"] == "runtime_preflight"
    assert event["stage"] == stage
    assert event["authorizes_bulk_generation"] is False


def test_launcher_rejects_cpu_generator_before_target_cli_runs():
    result = _run("generator", "--", "--platform", "cpu", "--dry-run")

    assert result.returncode == 78
    assert "production generator platform is pinned to gpu" in result.stderr
    assert "request_contract_summary" not in result.stdout


def test_cpu_only_venv_is_not_the_single_pipeline_runtime():
    if not CPU_PYTHON.is_file():
        pytest.skip("local .venv-cpu is absent")
    command = (
        "from training.lg45 import corpus_v2_runtime as R; "
        "R.validate_identity(R.current_identity())"
    )
    result = subprocess.run(
        [str(CPU_PYTHON), "-c", command],
        cwd=REPOSITORY,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=30.0,
        check=False,
    )

    assert result.returncode != 0
    assert (
        "required distribution is absent: jax-cuda13-pjrt" in result.stderr
        or "production runtime identity mismatch" in result.stderr
    )


def test_exact_runtime_accepts_retained_publisher_contract_read_only():
    command = (
        "from training.lg45 import corpus_format as C; "
        "from training.lg45 import corpus_v2_episode_publisher as P; "
        f"value=C.load_json({R.SEALED_PUBLISHER_RUN!r}); "
        "P.validate_run_contract(value); print(value['contract_sha256'])"
    )
    result = subprocess.run(
        [str(EXACT_PYTHON), "-c", command],
        cwd=REPOSITORY,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=30.0,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == R.SEALED_PUBLISHER_CONTRACT_SHA256
