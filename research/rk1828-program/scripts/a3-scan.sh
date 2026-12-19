#!/usr/bin/env bash
# A3 覆盖性判定（修正版）：扫描整个 BAR4 窗口，找出"跑基线时到底哪些寄存器在动"。
#
# 为什么重做：第一版判据问的是"有没有通道看起来不空闲"，结果两个恒为 0 的通道寄存器
# 被当成"忙"，60 帧全部计为忙（120 次），得出了假通过。
# 一个**从不变化**的寄存器不可能在观测传输。正确的判据是"哪些偏移动过"。
#
# 用法（只需跑一次，只读）：
#   sudo bash research/rk1828-program/scripts/a3-scan.sh
set -u
set -o pipefail

REPO="$(cd "$(dirname "$0")/../../.." && pwd)"
RK="$REPO/research/rk1828-program"
MODEL="$REPO/research/rk182x-re/refs/models/mobilenet_v2_v120.rknn"
WEIGHT="$REPO/research/rk182x-re/refs/models/mobilenet_v2_v120.weight"
INPUT="$RK/results/2026-11-20-hw/input-fixed-20261120.npy"
ORACLE="0x15ad8318e64ce586"
OUT="$RK/results/$(date +%F)-a3-scan"
APPROVAL="user approved read-only BAR4 scan on 2026-11-23"

[ "$(id -u)" -eq 0 ] || { echo "需要 root: sudo bash $0"; exit 2; }
for f in "$MODEL" "$WEIGHT" "$INPUT"; do
  [ -f "$f" ] || { echo "缺少: $f"; exit 2; }
done

mkdir -p "$OUT"
chown -R "${SUDO_USER:-root}" "$OUT" 2>/dev/null || true
LOG="$OUT/run.log"
say() { echo "[$(date +%H:%M:%S)] $*" ; }

say "输出 $OUT"
# 400 帧 @10ms ≈ 4 s，覆盖基线（约 1.3 s）前后
say "======== 后台扫描 BAR4 [0x0,0x2000) ×400 帧 ========"
rm -f "$OUT/scan.log"
python3 "$RK/tools/rkep_dma_state.py" --scan --span 0x2000 --frames 400 \
    --interval 0.01 --approval "$APPROVAL" --json "$OUT/scan.json" \
    >"$OUT/scan.log" 2>&1 &
SCAN=$!
ready=0
for _ in $(seq 1 50); do
  if grep -q "READY_BAR4_MAPPED" "$OUT/scan.log" 2>/dev/null; then ready=1; break; fi
  sleep 0.1
done
if [ "$ready" -ne 1 ]; then echo "FAIL: observer never became ready"; exit 4; fi
say "======== 跑一次冻结基线 ========"
rknn3_model_test "$MODEL" "$WEIGHT" 0x1 "$INPUT" "" 0 1 0 path none 1 \
    >"$OUT/baseline.log" 2>&1
rc=$?
wait "$SCAN"; OBS_RC=$?
say "基线 rc=$rc，扫描器 rc=$OBS_RC"
[ "$rc" -eq 0 ] || { say "FAIL: 基线非零退出（rc=$rc）"; exit 5; }
[ "$OBS_RC" -eq 0 ] || { say "FAIL: 扫描器非零退出（rc=$OBS_RC）"; exit 6; }
sum=$(grep -o 'baseline checksum: 0x[0-9a-f]*' "$OUT/baseline.log" | head -1 | awk '{print $3}')
say "基线 checksum=${sum:-NONE}（期望 $ORACLE）"

python3 - "$OUT/scan.json" "$sum" "$ORACLE" <<'PY' 
import json, sys
scan = json.load(open(sys.argv[1]))
changed, checksum, oracle = scan.get("changing_offsets", {}), sys.argv[2], sys.argv[3]
print("读取偏移数: %d，帧数: %d" % (scan.get("offsets_read", 0), scan.get("frames", 0)))
if not changed:
    print("结论：窗口内**没有任何偏移变化** —— BAR4 这个窗口不观测这次负载。")
    print("      => A3 谓词不覆盖真实流量，A3 仍未解决。")
    sys.exit(1)
print("窗口内发生变化的偏移（%d 个）:" % len(changed))
for off, info in sorted(changed.items()):
    print("  %s  %s  first_change_frame=%d"
          % (off, " -> ".join(info["values"][:6]), info["first_change_frame"]))
print("结论：BAR4 在真实负载期间是活的，可用于后续 DMA 证据设计。")
sys.exit(0 if checksum == oracle else 2)
PY
res=$?
say "-------"
if [ "$res" -eq 0 ]; then
  say "扫描判定：BAR4 活跃；基线 checksum 正常。"
  say "下一步需要把这些变化偏移映射到真实 DMA 状态位（仍为只读分析）。"
else
  say "扫描判定：未得到\"BAR4 活跃\"的结论（rc=$res），见上。"
fi
say "产物：$OUT/scan.json"
exit "$res"
