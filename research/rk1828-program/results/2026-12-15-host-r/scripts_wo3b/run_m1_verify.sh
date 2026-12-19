#!/usr/bin/env bash
set -euo pipefail
ID="${1:-m1-batch-1}"
NAME="wo3-m1-$ID"
if [ "$(ps -u yanghuan --no-headers 2>/dev/null | wc -l)" -ne 0 ]; then
  echo "ERROR: shared user yanghuan has active processes; refusing to preempt." >&2
  exit 2
fi
if docker ps -a --format "{{.Names}}" | grep -qx "$NAME"; then
  echo "ERROR: container $NAME already exists; refusing to touch." >&2
  exit 2
fi
REPO="/home/maoyu/Documents/code/rockchip-npu-notes/research/rk1828-program"
OUT="$REPO/results/2026-12-15-host-r/$ID"
mkdir -p "$OUT"
docker run -d --name "$NAME" --privileged --pid=host --network=host \
  -v /:/host:ro -v "$REPO:/repo:rw" -v /tmp:/hosttmp:rw -v /dev:/dev -v /sys:/sys -v /proc:/proc \
  -e RUN_ID="$ID" -e OUTDIR="$OUT" \
  -e INNER_SCRIPT="$REPO/results/2026-12-15-host-r/scripts_wo3b/inner_m1_verify.sh" \
  --entrypoint /bin/sh environment-main:latest \
  /repo/results/2026-12-15-host-r/scripts_wo3b/container_entry_wo3b.sh >/dev/null

for _ in $(seq 1 180); do
  if [ -f "$OUT/hold.json" ]; then
    echo "CONTAINER_ENTERED_HOLD"
    cat "$OUT/runner.log" || true
    exit 99
  fi
  STATE=$(docker inspect -f "{{.State.Running}}" "$NAME" 2>/dev/null || echo "false")
  if [ "$STATE" = "false" ]; then
    RC=$(docker inspect -f "{{.State.ExitCode}}" "$NAME")
    cat "$OUT/runner.log" || true
    docker rm "$NAME" >/dev/null
    exit "$RC"
  fi
  sleep 0.5
done
echo "TIMEOUT waiting for $NAME"
cat "$OUT/runner.log" || true
exit 124
