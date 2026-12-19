#!/bin/bash
set -euo pipefail
REPO="/home/maoyu/Documents/code/rockchip-npu-notes/research/rk1828-program"
cd "$REPO"
exec .venv/bin/python tools/rk1828_device_lock.py --purpose "WO-3 R $MODE-$RUN_ID" --wait 180 -- \
  .venv/bin/python results/2026-12-15-host-r/scripts_v4/capture_runner.py \
  --run-id "$MODE-$RUN_ID" --outdir "$OUTDIR" --purpose "WO-3 R $MODE-$RUN_ID" --mode "$MODE"
