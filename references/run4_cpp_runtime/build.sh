#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
flags=(-O3 -std=c++17 -Wall -Wextra -Wpedantic -Wconversion -Wshadow -Werror)
g++ "${flags[@]}" -o run4-agent main.cpp
g++ "${flags[@]}" -o run4-inspect inspect.cpp
g++ "${flags[@]}" -o run4-parity parity.cpp
g++ "${flags[@]}" -o run4-benchmark benchmark.cpp
echo "[build] Run4 v2 agent, inspector, parity harness, and benchmark built" >&2
