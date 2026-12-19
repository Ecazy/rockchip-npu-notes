#!/usr/bin/env bash
set -euo pipefail
ID="${1:-2026-12-16-wo3c-d2-c-cold}"
NAME="wo3c-d2c-$ID"
YH_ACTIVE=$(ps -u yanghuan -o args= 2>/dev/null | grep -Ev '^(/usr/lib/systemd/systemd --user|\(sd-pam\)|/usr/bin/(pipewire|wireplumber|dbus-daemon)|/usr/libexec/xdg-|/snap/snapd-desktop-integration/)' || true)
if [ -n "$YH_ACTIVE" ]; then
  echo "ERROR: shared user yanghuan has active non-desktop processes; refusing to preempt:" >&2
  echo "$YH_ACTIVE" >&2
  exit 2
fi
if docker ps -a --format "{{.Names}}" | grep -qx "$NAME"; then
  echo "ERROR: container $NAME already exists; refusing to touch." >&2
  exit 2
fi
REPO="/home/maoyu/Documents/code/rockchip-npu-notes/research/rk1828-program"
OUT="$REPO/results/$ID"
mkdir -p "$OUT"

# Mandatory Rule 8 / B4 pre-hardware offline gate before any hardware container launch
"$REPO/.venv/bin/python" "$REPO/tools/rk1828_device_gate.py" \
  --extra-script "$REPO/results/2026-12-15-host-r/scripts_wo3b/d2_c_cold_verify.py" \
  --extra-script "$REPO/results/2026-12-15-host-r/scripts_wo3b/gdb_d2_startup.py" \
  --extra-script "$REPO/results/2026-12-15-host-r/scripts_wo3b/inner_d2_c_cold.sh" \
  --extra-script "$REPO/results/2026-12-15-host-r/scripts_wo3b/run_d2_c_cold.sh" \
  --archive "$OUT/device_gate.json"

docker run -d --name "$NAME" --privileged --pid=host --network=host \
  -v /:/host:ro -v "$REPO:/repo:rw" -v /tmp:/hosttmp:rw -v /dev:/dev -v /sys:/sys -v /proc:/proc \
  -e RUN_ID="$ID" -e OUTDIR="$OUT" \
  -e INNER_SCRIPT="$REPO/results/2026-12-15-host-r/scripts_wo3b/inner_d2_c_cold.sh" \
  --entrypoint /bin/sh environment-main:latest \
  /repo/results/2026-12-15-host-r/scripts_wo3b/container_entry_wo3b.sh >/dev/null

for _ in $(seq 1 480); do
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
