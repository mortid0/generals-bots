#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
# -ffp-contract=off keeps float epilogues bit-identical between the baseline
# and the AVX2/VNNI function-multiversioned kernels (no FMA contraction).
flags=(-O3 -DNDEBUG -std=c++20 -ffp-contract=off -Wall -Wextra -Wpedantic -Wconversion -Wshadow -Werror)
g++ "${flags[@]}" -o lg45-benchmark benchmark.cpp
g++ "${flags[@]}" -o lg45-generate-weights generate_weights.cpp
g++ "${flags[@]}" -o lg45-agent agent.cpp
