#!/bin/bash
# Offline build only; no RKNN API calls or device enumeration.
set -euo pipefail
generic_here="$(cd "$(dirname "$0")" && pwd)"
generic_repo="$(cd "$generic_here/../../.." && pwd)"
generic_include="${RKNN3_API_INCLUDE:-$generic_repo/research/rk182x-re/refs/rknn3-toolkit/rknn3-runtime/rknn3-api/include}"
generic_library="${RKNN3_API_LIB:-/usr/lib/librknn3_api.so}"
generic_output="${1:-/tmp/rknn3_generic_runner}"
test -f "$generic_include/rknn3_api.h"
test -f "$generic_library"
"${CXX:-g++}" -std=c++17 -O2 -Wall -Wextra -Werror \
  -I"$generic_include" "$generic_here/rknn3_generic_runner.cpp" \
  "$generic_library" -Wl,-rpath,"$(dirname "$generic_library")" -o "$generic_output"
sha256sum "$generic_output"
