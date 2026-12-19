#!/bin/bash
set -euo pipefail
REPO="/home/maoyu/Documents/code/rockchip-npu-notes/research/rk1828-program"
MODE="WO-3c Stage E+F steady-state verification $RUN_ID"
cd "$REPO"
rc=0
.venv/bin/python tools/rk1828_device_lock.py --purpose "$MODE" --wait 180 -- \
  .venv/bin/python results/2026-12-15-host-r/scripts_wo3b/ef_steady_verify.py \
  --outdir "$OUTDIR" --purpose "$MODE" > "$OUTDIR/runner.log" 2>&1 || rc=$?
chown -R maoyu:maoyu "$OUTDIR" /tmp/rk1828-device.lock /tmp/rk1828-host-client.lock 2>/dev/null || true
chmod 664 /tmp/rk1828-device.lock /tmp/rk1828-host-client.lock 2>/dev/null || true
exit "$rc"
