#!/usr/bin/env bash
set -euo pipefail
ID="${1:?id}"
REPO="/home/maoyu/Documents/code/rockchip-npu-notes/research/rk1828-program"
OUT="$REPO/results/2026-12-15-host-r/$ID"
mkdir -p "$OUT"
docker run --rm --privileged --pid=host --network=host \
  -v /:/host:ro -v "$REPO:/repo:rw" -v /tmp:/hosttmp:rw -v /dev:/dev -v /sys:/sys -v /proc:/proc \
  -e RUN_ID="$ID" -e OUTDIR="$OUT" \
  --entrypoint /bin/sh environment-main:latest \
  /repo/results/2026-12-15-host-r/scripts_wo3a/container_entry_d1.sh
