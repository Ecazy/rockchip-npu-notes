#!/bin/bash
set -euo pipefail
REPO="/home/maoyu/Documents/code/rockchip-npu-notes/research/rk1828-program"
MODE="WO-3a D2 traced-runner $RUN_ID"
cd "$REPO"
exec .venv/bin/python tools/rk1828_device_lock.py --purpose "$MODE" --wait 180 -- \
  .venv/bin/python results/2026-12-15-host-r/scripts_wo3a/capture_d2.py \
  --run-id "$RUN_ID" --outdir "$OUTDIR" --purpose "$MODE"
