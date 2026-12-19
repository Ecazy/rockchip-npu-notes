#!/usr/bin/env bash
# Run one WO-3 R steady capture inside a temporary privileged container.
# Usage: results/2026-12-15-host-r/scripts/run_steady_container.sh 1
set -euo pipefail
N="${1:?usage: $0 1|2}"
REPO="/home/maoyu/Documents/code/rockchip-npu-notes/research/rk1828-program"
OUT="$REPO/results/2026-12-15-host-r/steady-$N"
mkdir -p "$OUT"
docker run --rm --privileged --pid=host --network=host \
  -v /:/host:ro -v "$REPO:/repo:rw" -v /tmp:/hosttmp:rw -v /dev:/dev -v /sys:/sys -v /proc:/proc \
  -e RUN_ID="$N" -e OUTDIR="$OUT" \
  --entrypoint /bin/sh environment-main:latest \
  /repo/results/2026-12-15-host-r/scripts/container_entry.sh
