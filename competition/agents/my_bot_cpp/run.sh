#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
[[ -x ./agent ]] || ./build.sh
exec ./agent
