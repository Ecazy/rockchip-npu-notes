#!/usr/bin/env bash
set -euo pipefail
ID="${1:-t4-1}"
NAME="wo3b-t4-$ID"
if [ "$(ps -u yanghuan --no-headers 2>/dev/null | wc -l)" -ne 0 ]; then
  echo "ERROR: shared user yanghuan has active processes; refusing to preempt." >&2
  exit 2
fi
if docker ps --format "{{.Names}}" | grep -qx "$NAME"; then
  echo "ERROR: container $NAME is already running (likely in HOLD); refusing to touch." >&2
  exit 2
fi
REPO="/home/maoyu/Documents/code/rockchip-npu-notes/research/rk1828-program"
OUT="$REPO/results/2026-12-15-host-r/$ID"
mkdir -p "$OUT"
docker run -d --name "$NAME" --privileged --pid=host --network=host \
  -v /:/host:ro -v "$REPO:/repo:rw" -v /tmp:/hosttmp:rw -v /dev:/dev -v /sys:/sys -v /proc:/proc \
  -e RUN_ID="$ID" -e OUTDIR="$OUT" \
  -e INNER_SCRIPT="$REPO/results/2026-12-15-host-r/scripts_wo3b/inner_t4_cold.sh" \
  --entrypoint /bin/sh environment-main:latest \
  /repo/results/2026-12-15-host-r/scripts_wo3b/container_entry_wo3b.sh
