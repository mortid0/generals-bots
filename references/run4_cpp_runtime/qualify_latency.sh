#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 || $# -gt 3 ]]; then
  echo "usage: qualify_latency.sh ACTOR_V2.bin [iterations] [warmup]" >&2
  exit 2
fi
cd "$(dirname "$0")"
actor="$1"
iterations="${2:-1000}"
warmup="${3:-50}"
core="${GENBOT_RUN4_BENCHMARK_CORE:-0}"
if command -v taskset >/dev/null 2>&1; then
  exec taskset -c "$core" ./run4-benchmark "$actor" "$iterations" "$warmup"
fi
exec ./run4-benchmark "$actor" "$iterations" "$warmup"
