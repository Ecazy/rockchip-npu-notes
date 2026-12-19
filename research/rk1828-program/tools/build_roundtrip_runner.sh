#!/usr/bin/env bash
set -euo pipefail
if [ "$#" != 2 ]; then
    echo "usage: $0 /path/to/rknn3_api.h /path/to/output" >&2
    exit 2
fi
rk_roundtrip_tools=$(cd "$(dirname "$0")" && pwd)
"${CXX:-g++}" -std=c++17 -O2 -Wall -Wextra -Werror -I"$(dirname "$1")" \
    "$rk_roundtrip_tools/rknn3_roundtrip_runner.cpp" -lrknn3_api -o "$2"
