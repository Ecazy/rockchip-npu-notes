#!/usr/bin/env bash
set -euo pipefail
ID="${1:-2026-12-16-final-acceptance}"
EF_REF_ID="${2:-2026-12-16-wo3c-ef-steady-v6}"
PRIOR_FW_REPORT="${3:-}"
NAME="wo3c-d4h-$ID"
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
EF_REF="$REPO/results/$EF_REF_ID"
if [ ! -f "$EF_REF/ef_summary.json" ]; then
  echo "ERROR: missing Stage E+F reference summary $EF_REF/ef_summary.json" >&2
  exit 2
fi
mkdir -p "$OUT"

"$REPO/.venv/bin/python" "$REPO/tools/rk1828_device_gate.py" \
  --archive "$OUT/device_gate.json"

docker run -d --name "$NAME" --privileged --pid=host --network=host \
  -v /:/host:ro -v "$REPO:/repo:rw" -v /tmp:/hosttmp:rw -v /dev:/dev -v /sys:/sys -v /proc:/proc \
  -e RUN_ID="$ID" -e OUTDIR="$OUT" -e EF_REF_DIR="$EF_REF" -e PRIOR_FW_REPORT="$PRIOR_FW_REPORT" \
  -e INNER_SCRIPT="$REPO/results/2026-12-15-host-r/scripts_wo3b/inner_d4_h_cold.sh" \
  --entrypoint /bin/sh environment-main:latest \
  /repo/results/2026-12-15-host-r/scripts_wo3b/container_entry_wo3b.sh >/dev/null

for _ in $(seq 1 900); do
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
