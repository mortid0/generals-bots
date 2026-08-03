#!/usr/bin/env python3
"""Build and run the reference C++ agent from a tracked-only clean export."""

from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
CPP_AGENT = Path("competition/agents/expander_cpp")
PYTHON_RUN = REPO_ROOT / "competition/agents/expander_python/run.sh"
MATCHUP = REPO_ROOT / "competition/matchup.py"


def run(command: list[str], *, cwd: Path, stdout=None) -> None:
    print(f"[stage0] $ {shlex.join(command)}", file=sys.stderr)
    subprocess.run(command, cwd=cwd, stdout=stdout, check=True)


def export_agent(destination: Path, treeish: str) -> Path:
    archive = destination / "agent.tar"
    with archive.open("wb") as output:
        run(
            ["git", "archive", "--format=tar", treeish, str(CPP_AGENT)],
            cwd=REPO_ROOT,
            stdout=output,
        )
    with tarfile.open(archive) as source:
        source.extractall(destination, filter="data")
    return destination / CPP_AGENT


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-only", action="store_true", help="build but do not run matches")
    parser.add_argument("--seed", type=int, default=0, help="deterministic competition seed")
    parser.add_argument(
        "--treeish",
        default="HEAD",
        help="Git tree-ish to export (default: HEAD; uncommitted files are excluded)",
    )
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(prefix="generals-stage0-") as temporary:
        root = Path(temporary)
        agent_dir = export_agent(root, args.treeish)
        cpp_run = agent_dir / "run.sh"

        if args.build_only:
            run(["bash", "build.sh"], cwd=agent_dir)
            print(f"[stage0] clean C++17 build passed from {args.treeish}")
            return 0

        matchups = (
            (cpp_run, PYTHON_RUN),
            (PYTHON_RUN, cpp_run),
        )
        for player0, player1 in matchups:
            run(
                [
                    sys.executable,
                    str(MATCHUP),
                    str(player0),
                    str(player1),
                    "--mode",
                    "competition",
                    "--seed",
                    str(args.seed),
                ],
                cwd=REPO_ROOT,
            )

    print(f"[stage0] clean, seat-swapped seed {args.seed} baseline passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
