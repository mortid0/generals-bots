#!/usr/bin/env python3
"""Launch every corpus stage through the single exact .venv-train runtime.

This wrapper intentionally leaves the sealed generator, matched-source,
compactor, publisher, and QA entrypoints unchanged.  It bootstraps itself into
the repository's authenticated interpreter, performs the runtime/source
preflight, and only then replaces itself with the selected existing CLI.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
from typing import Sequence

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from training.lg45 import corpus_v2_runtime as R  # noqa: E402


BOOTSTRAP_MARKER = "LG45_CORPUS_RUNTIME_BOOTSTRAPPED"
USAGE = """usage:
  scripts/lg45_run_v2_production.py preflight [STAGE]
  scripts/lg45_run_v2_production.py generator [-- STAGE_ARGS...]
  scripts/lg45_run_v2_production.py matched-source [-- STAGE_ARGS...]
  scripts/lg45_run_v2_production.py compactor [-- STAGE_ARGS...]
  scripts/lg45_run_v2_production.py publisher [-- STAGE_ARGS...]
  scripts/lg45_run_v2_production.py qa [-- STAGE_ARGS...]

STAGE is one of: generator, matched-source, compactor, publisher, qa.
The runtime preflight is necessary but never sufficient bulk authorization.
"""


def _parse(arguments: Sequence[str]) -> tuple[bool, str | None, tuple[str, ...]]:
    if not arguments or arguments[0] in ("-h", "--help"):
        return True, None, ()
    command = arguments[0]
    if command == "preflight":
        if len(arguments) > 2:
            raise R.CorpusProductionRuntimeError(
                "preflight accepts at most one stage name"
            )
        stage = None if len(arguments) == 1 else arguments[1]
        if stage is not None and stage not in R.STAGES:
            raise R.CorpusProductionRuntimeError(
                f"unknown production stage {stage!r}"
            )
        return True, stage, ()
    if command not in R.STAGES:
        raise R.CorpusProductionRuntimeError(
            f"unknown production command {command!r}"
        )
    forwarded = tuple(arguments[1:])
    if forwarded[:1] == ("--",):
        forwarded = forwarded[1:]
    return False, command, forwarded


def _bootstrap(
    original_arguments: Sequence[str],
    *,
    stage: str | None,
    environment: dict[str, str],
) -> None:
    if not R.needs_interpreter_bootstrap():
        return
    if environment.get(BOOTSTRAP_MARKER) == "1":
        raise R.CorpusProductionRuntimeError(
            "exact interpreter bootstrap did not converge"
        )
    R.validate_environment_bootstrap()
    python = R.expected_python()
    environment[BOOTSTRAP_MARKER] = "1"
    script = str(Path(__file__).resolve())
    os.execve(
        str(python),
        (str(python), script, *original_arguments),
        environment,
    )


def _event(name: str, value: dict) -> str:
    return json.dumps(
        {"event": name, **value},
        allow_nan=False,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    )


def main(argv: Sequence[str] | None = None) -> int:
    arguments = tuple(sys.argv[1:] if argv is None else argv)
    check_only, stage, forwarded = _parse(arguments)
    if check_only and not arguments:
        print(USAGE, end="")
        return 0
    if check_only and arguments[0] in ("-h", "--help"):
        print(USAGE, end="")
        return 0

    environment = R.stage_environment(stage)
    _bootstrap(arguments, stage=stage, environment=environment)
    report = R.preflight(stage)
    if check_only:
        print(_event("runtime_preflight", report))
        return 0

    assert stage is not None
    command = R.stage_command(stage, forwarded)
    print(
        _event(
            "runtime_preflight",
            {
                **report,
                "entrypoint": R.STAGES[stage]["entrypoint"],
            },
        ),
        file=sys.stderr,
        flush=True,
    )
    environment.pop(BOOTSTRAP_MARKER, None)
    os.chdir(REPOSITORY_ROOT)
    os.execve(command[0], command, environment)
    raise AssertionError("os.execve unexpectedly returned")


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except R.CorpusProductionRuntimeError as error:
        print(f"LG45 production runtime preflight failed: {error}", file=sys.stderr)
        raise SystemExit(78) from error
