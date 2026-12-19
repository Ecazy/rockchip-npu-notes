#!/bin/bash
# Offline-only build of the profile_ops host harness.  This does not touch the
# NPU device; it only compiles and links against the installed host library.
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../../.." && pwd)"
INCLUDE_DEFAULT="$ROOT/research/rk182x-re/refs/rknn3-toolkit/rknn3-runtime/rknn3-api/include"
INCLUDE="${RKNN3_API_INCLUDE:-$INCLUDE_DEFAULT}"
OUT="${1:-/tmp/rknn3_profile_ops_runner}"
LIB="${RKNN3_API_LIB:-/usr/lib/librknn3_api.so}"

if [[ ! -f "$INCLUDE/rknn3_api.h" ]]; then
  echo "missing rknn3_api.h under $INCLUDE" >&2
  exit 2
fi
if [[ ! -f "$LIB" ]]; then
  echo "missing host runtime library: $LIB" >&2
  exit 2
fi

g++ -std=c++17 -O2 -Wall -Wextra \
  -I"$INCLUDE" \
  "$HERE/rknn3_profile_ops_runner.cpp" \
  "$LIB" -Wl,-rpath,"$(dirname "$LIB")" \
  -o "$OUT"

echo "built: $OUT"
printf 'include=%s\nlib=%s\n' "$INCLUDE" "$LIB"
sha256sum "$OUT"
