#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

CXX_BIN="${CXX:-g++}"
# Production deliberately omits -Werror: intake compiler warnings must not turn
# a portable, valid build into a forfeit. Strict warning enforcement stays in CI.
COMMON=(-O3 -std=c++17 -Wall -Wextra -Wpedantic -Wconversion -Wshadow)

if [[ "${1:-}" == "parity" ]]; then
  "$CXX_BIN" "${COMMON[@]}" -o parity parity.cpp
else
  "$CXX_BIN" "${COMMON[@]}" -o agent main.cpp
fi
