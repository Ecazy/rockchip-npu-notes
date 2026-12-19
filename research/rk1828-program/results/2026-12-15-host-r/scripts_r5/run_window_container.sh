#!/usr/bin/env bash
set -euo pipefail
MODE="${1:?cold|steady}"; ID="${2:?id}"; FULLMAP="${3:-0}"
REPO="/home/maoyu/Documents/code/rockchip-npu-notes/research/rk1828-program"
OUT="$REPO/results/2026-12-15-host-r/$MODE-$ID"
mkdir -p "$OUT"
docker run --rm --privileged --pid=host --network=host \
  -v /:/host:ro -v "$REPO:/repo:rw" -v /tmp:/hosttmp:rw -v /dev:/dev -v /sys:/sys -v /proc:/proc \
  -e MODE="$MODE" -e RUN_ID="$ID" -e OUTDIR="$OUT" -e FULLMAP="$FULLMAP" \
  --entrypoint /bin/sh environment-main:latest \
  /repo/results/2026-12-15-host-r/scripts_r5/container_entry.sh
