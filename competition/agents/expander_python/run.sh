#!/usr/bin/env bash
# Ignore ambient Python controls/site packages and never read or write the
# untracked local bytecode cache. Stage 12 hashes main.py and agent.py directly.
exec python -E -S -B -X pycache_prefix=/dev/null -u main.py
