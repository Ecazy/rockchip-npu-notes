#!/bin/bash
set -euo pipefail
REPO="/home/maoyu/Documents/code/rockchip-npu-notes/research/rk1828-program"
MODE="WO-3c D2+C cold-boot verification $RUN_ID"
mount -t tracefs tracefs /sys/kernel/tracing 2>/dev/null || true
cd "$REPO"
rc=0
.venv/bin/python tools/rk1828_device_lock.py --purpose "$MODE" --wait 180 -- \
  .venv/bin/python results/2026-12-15-host-r/scripts_wo3b/d2_c_cold_verify.py \
  --outdir "$OUTDIR" --purpose "$MODE" > "$OUTDIR/runner.log" 2>&1 || rc=$?
chown -R maoyu:maoyu "$OUTDIR" /tmp/rk1828-device.lock 2>/dev/null || true
chmod 664 /tmp/rk1828-device.lock 2>/dev/null || true
exit "$rc"
