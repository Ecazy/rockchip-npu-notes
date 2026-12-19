#!/bin/bash
# Offline-only build of the dump_features host harness (no device access).
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../../.." && pwd)"
INCLUDE_DEFAULT="$ROOT/research/rk182x-re/refs/rknn3-toolkit/rknn3-runtime/rknn3-api/include"
INCLUDE="${RKNN3_API_INCLUDE:-$INCLUDE_DEFAULT}"
OUT="${1:-/tmp/rknn3_dump_features_runner}"
LIB="${RKNN3_API_LIB:-/usr/lib/librknn3_api.so}"

if [[ ! -f "$INCLUDE/rknn3_api.h" ]]; then
  echo "missing header: $INCLUDE/rknn3_api.h" >&2
  exit 1
fi
if [[ ! -f "$LIB" ]]; then
  echo "missing host library: $LIB" >&2
  exit 1
fi

g++ -std=c++17 -O2 -Wall -Wextra \
    -I"$INCLUDE" \
    "$HERE/rknn3_dump_features_runner.cpp" \
    -o "$OUT" \
    -L"$(dirname "$LIB")" -l:$(basename "$LIB") \
    -Wl,-rpath,"$(dirname "$LIB")"

echo "built: $OUT"
sha256sum "$OUT"