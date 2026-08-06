"""Pure-Python identities for the bundled scripted opponent catalog."""

from __future__ import annotations


SCRIPT_EXPANDER = 1
SCRIPT_RANDOM = 2
SCRIPT_PASS = 3
SCRIPT_HUNTER = 4
SCRIPT_HARVESTER = 5

SCRIPT_NAMES = {
    "expander": SCRIPT_EXPANDER,
    "harvester": SCRIPT_HARVESTER,
    "hunter": SCRIPT_HUNTER,
    "random": SCRIPT_RANDOM,
    "pass": SCRIPT_PASS,
}


__all__ = [
    "SCRIPT_EXPANDER",
    "SCRIPT_HARVESTER",
    "SCRIPT_HUNTER",
    "SCRIPT_NAMES",
    "SCRIPT_PASS",
    "SCRIPT_RANDOM",
]
