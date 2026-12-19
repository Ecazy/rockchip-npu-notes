#!/usr/bin/env bash
set -euo pipefail
ID="${1:?id}"
RUNNER="${2:-p2_runner_v6.py}"
MODE_PREFIX="${3:-WO-3a D4-1 traced-runner}"
NAME="wo3a-d4-$ID"
REPO="/home/maoyu/Documents/code/rockchip-npu-notes/research/rk1828-program"
OUT="$REPO/results/2026-12-15-host-r/$ID"
mkdir -p "$OUT"
docker rm -f "$NAME" >/dev/null 2>&1 || true
docker run -d --name "$NAME" --privileged --pid=host --network=host \
  -v /:/host:ro -v "$REPO:/repo:rw" -v /tmp:/hosttmp:rw -v /dev:/dev -v /sys:/sys -v /proc:/proc \
  -e RUN_ID="$ID" -e OUTDIR="$OUT" -e D4_RUNNER="$RUNNER" -e D4_MODE_PREFIX="$MODE_PREFIX" \
  --entrypoint /bin/sh environment-main:latest \
  /repo/results/2026-12-15-host-r/scripts_wo3a/container_entry_d4.sh
