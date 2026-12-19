#!/usr/bin/env bash
# A3 第四步（只读）：产出"排空证据"——任务跑完后 DMA 通道持续空闲。
#
# 前置结论（2026-11-23 @110 kHz 实测）：驱动那条 IS_STOP(ctrl_lo) && xfersize==0
# 判据在这个窗口上**是**活信号：
#   CTRL_LO  0x04000068 = 停, 0x04000008 = 在跑
#   XFERSIZE 最大 0x00040000 = 256 KiB 一个块
# 12 Hz 采样看不到这些电平，曾让我误判"判据不成立"——那是采样问题，不是寄存器问题。
#
#   sudo bash research/rk1828-program/scripts/a3-drain.sh
set -u
set -o pipefail
REPO="$(cd "$(dirname "$0")/../../.." && pwd)"
RK="$REPO/research/rk1828-program"
MODEL="$REPO/research/rk182x-re/refs/models/mobilenet_v2_v120.rknn"
WEIGHT="$REPO/research/rk182x-re/refs/models/mobilenet_v2_v120.weight"
INPUT="$RK/results/2026-11-20-hw/input-fixed-20261120.npy"
ORACLE="0x15ad8318e64ce586"
OUT="$RK/results/$(date +%F)-a3-drain"
APPROVAL="user approved read-only BAR4 drain check on 2026-11-23"

[ "$(id -u)" -eq 0 ] || { echo "需要 root: sudo bash $0"; exit 2; }
for f in "$MODEL" "$WEIGHT" "$INPUT"; do [ -f "$f" ] || { echo "缺少: $f"; exit 2; }; done
mkdir -p "$OUT"; chown -R "${SUDO_USER:-root}" "$OUT" 2>/dev/null || true
LOG="$OUT/run.log"; say() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }

say "输出 $OUT"
say "======== 排空检查（后台起，10s 超时）========"
OBS_RC_FILE="$OUT/.observer.rc"
rm -f "$OBS_RC_FILE" "$OUT/drain.log"
rm -f "$OUT/drain.log"
python3 "$RK/tools/rkep_dma_state.py" --drain --window 0.2 --timeout 10 \
    --approval "$APPROVAL" --json "$OUT/drain.json" >"$OUT/drain.log" 2>&1 &
P=$!
# 就绪握手：观察器打出授权行才说明已成功 mmap，不用裸 sleep 猜
ready=0
for _ in $(seq 1 50); do
  if grep -q "READY_BAR4_MAPPED" "$OUT/drain.log" 2>/dev/null; then ready=1; break; fi
  if ! kill -0 "$P" 2>/dev/null; then break; fi
  sleep 0.1
done
if [ "$ready" -ne 1 ]; then
  say "FAIL: 观察器未就绪（未成功打开/映射 BAR4），不发起基线任务"
  wait "$P" 2>/dev/null; say "观察器 rc=$?"
  exit 4
fi
say "观察器就绪"
rknn3_model_test "$MODEL" "$WEIGHT" 0x1 "$INPUT" "" 0 1 0 path none 1 >"$OUT/baseline.log" 2>&1
BASE_RC=$?
say "基线 rc=$BASE_RC"
wait "$P"; OBS_RC=$?; echo "$OBS_RC" > "$OBS_RC_FILE"
say "排空检查 rc=$OBS_RC"
if [ "$BASE_RC" -ne 0 ]; then
  say "FAIL: 基线进程非零退出（rc=$BASE_RC）；checksum 出现也不代表成功完成"
  exit 5
fi
if [ "$OBS_RC" -ne 0 ]; then
  say "FAIL: 观察器非零退出（rc=$OBS_RC）"
  exit 6
fi
sum=$(grep -o 'baseline checksum: 0x[0-9a-f]*' "$OUT/baseline.log" | head -1 | awk '{print $3}')
say "checksum=${sum:-NONE}（期望 $ORACLE）"
cat "$OUT/drain.log" | tee -a "$LOG"
python3 - "$OUT/drain.json" "$sum" "$ORACLE" <<'PYX'
import json,sys
d=json.load(open(sys.argv[1]))
if "dma_quiescent_observation" not in d:
    print("REJECT: old-format output (dma_quiescent); that reading was withdrawn")
    sys.exit(3)
if d.get("reclaim_authorized") is not False:
    print("REJECT: observation must not authorise reclaiming")
    sys.exit(3)
print("samples %d busy_seen %s idle_seen %s tail %.3fs max_gap %.4fs"
      % (d.get("samples",0), d.get("seen_busy"), d.get("seen_idle"),
         d.get("trailing_idle_s",0), d.get("max_sample_gap_s",0)))
print("observation =", d.get("observation"), "| scope =", d.get("scope"))
print(d.get("why"))
if sys.argv[2] != sys.argv[3]:
    print("REJECT: baseline checksum != oracle"); sys.exit(2)
if d.get("observation") != "busy_then_idle":
    print("REJECT: observation is not busy_then_idle"); sys.exit(1)
print("observation holds (observation only; NOT a reclaim licence)")
sys.exit(0)
PYX
rc=$?
if [ "$rc" -eq 0 ]; then
  say "观察结论：所选 DMA 通道在基线期间忙、之后持续空闲（observation only）"
  say "注意：不绑定任务/资源/完成事件，不授权回收任何资源"
  say "产物：$OUT/drain.json"
  exit 0
fi
say "FAIL: 判定未通过（rc=$rc），见上；不宣布任何成立"
say "产物：$OUT/drain.json"
exit 7
