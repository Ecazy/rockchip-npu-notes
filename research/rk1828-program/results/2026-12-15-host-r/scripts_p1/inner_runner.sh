#!/bin/bash
set -euo pipefail
REPO="/home/maoyu/Documents/code/rockchip-npu-notes/research/rk1828-program"
MODE="WO-3 P1 steady-replay $RUN_ID"
cd "$REPO"
exec .venv/bin/python tools/rk1828_device_lock.py --purpose "$MODE" --wait 180 -- \
  .venv/bin/python results/2026-12-15-host-r/scripts_p1/p1_runner.py \
  --run-id "$RUN_ID" --outdir "$OUTDIR" --purpose "$MODE"
