#!/bin/bash
set -euo pipefail
REPO="/home/maoyu/Documents/code/rockchip-npu-notes/research/rk1828-program"
MODE="WO-3c Stage D4+H cold-boot acceptance $RUN_ID"
cd "$REPO"
EXTRA_ARGS=()
if [ -n "${PRIOR_FW_REPORT:-}" ]; then
  EXTRA_ARGS+=(--prior-same-boot-fw-report "$PRIOR_FW_REPORT")
fi
rc=0
.venv/bin/python tools/rk1828_device_lock.py --purpose "$MODE" --wait 180 -- \
  .venv/bin/python results/2026-12-15-host-r/scripts_wo3b/d4_h_cold_verify.py \
  --outdir "$OUTDIR" --purpose "$MODE" --ef-ref-dir "$EF_REF_DIR" "${EXTRA_ARGS[@]}" > "$OUTDIR/runner.log" 2>&1 || rc=$?
chown -R maoyu:maoyu "$OUTDIR" /tmp/rk1828-device.lock /tmp/rk1828-host-client.lock 2>/dev/null || true
chmod 664 /tmp/rk1828-device.lock /tmp/rk1828-host-client.lock 2>/dev/null || true
exit "$rc"
