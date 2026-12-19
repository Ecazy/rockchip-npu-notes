#!/bin/bash
set -euo pipefail
REPO="/home/maoyu/Documents/code/rockchip-npu-notes/research/rk1828-program"
MODE="WO-3b T3 steady-state CA probe $RUN_ID"
cd "$REPO"
rc=0
.venv/bin/python tools/rk1828_device_lock.py --purpose "$MODE" --wait 180 -- \
  .venv/bin/python results/2026-12-15-host-r/scripts_wo3b/probe_t3_ca.py \
  --run-id "$RUN_ID" --outdir "$OUTDIR" --purpose "$MODE" || rc=$?
chown -R maoyu:maoyu "$OUTDIR" /tmp/rk1828-device.lock 2>/dev/null || true
chmod 664 /tmp/rk1828-device.lock 2>/dev/null || true
exit "$rc"
