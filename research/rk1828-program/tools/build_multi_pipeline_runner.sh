#!/bin/bash
# Offline build only; no RKNN API calls or device enumeration.
set -euo pipefail
pipeline_here="$(cd "$(dirname "$0")" && pwd)"
pipeline_repo="$(cd "$pipeline_here/../../.." && pwd)"
pipeline_include="${RKNN3_API_INCLUDE:-$pipeline_repo/research/rk182x-re/refs/rknn3-toolkit/rknn3-runtime/rknn3-api/include}"
pipeline_library="${RKNN3_API_LIB:-/usr/lib/librknn3_api.so}"
pipeline_output="${1:-/tmp/rknn3_multi_pipeline_runner}"
test -f "$pipeline_include/rknn3_api.h"
test -f "$pipeline_library"
"${CXX:-g++}" -std=c++17 -O2 -Wall -Wextra -Werror \
  -I"$pipeline_include" "$pipeline_here/rknn3_multi_pipeline_runner.cpp" \
  "$pipeline_library" -Wl,-rpath,"$(dirname "$pipeline_library")" -o "$pipeline_output"
sha256sum "$pipeline_output"
