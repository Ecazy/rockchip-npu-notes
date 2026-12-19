#!/usr/bin/env bash
# A3 第三步（只读）：紧循环高频轮询 DMA 电平寄存器，判定"到底有没有可用的忙碌/剩余位"。
#
# 已知（2026-11-23 scan）：跑基线时只有 4 个偏移在动，正好是
#   chn0-WR 的 SAR/DAR (0x20c/0x214) 与 chn1-RD 的 SAR/DAR (0x50c/0x514)。
# 但 CTRL_LO 恒为 0x04000068（按驱动的 IS_STOP 测试恒判"已停"），XFERSIZE 恒 0，
# INT_STATUS 恒 0 —— 也就是说在 ~12Hz 采样下看不到任何"在飞"的电平。
# 本脚本用紧循环（无 sleep）重测，确定这是"采样太慢"还是"寄存器本就不维护电平"。
#
#   sudo bash research/rk1828-program/scripts/a3-poll.sh
set -u
set -o pipefail
REPO="$(cd "$(dirname "$0")/../../.." && pwd)"
RK="$REPO/research/rk1828-program"
MODEL="$REPO/research/rk182x-re/refs/models/mobilenet_v2_v120.rknn"
WEIGHT="$REPO/research/rk182x-re/refs/models/mobilenet_v2_v120.weight"
INPUT="$RK/results/2026-11-20-hw/input-fixed-20261120.npy"
ORACLE="0x15ad8318e64ce586"
OUT="$RK/results/$(date +%F)-a3-poll"
APPROVAL="user approved read-only BAR4 poll on 2026-11-23"

[ "$(id -u)" -eq 0 ] || { echo "需要 root: sudo bash $0"; exit 2; }
for f in "$MODEL" "$WEIGHT" "$INPUT"; do [ -f "$f" ] || { echo "缺少: $f"; exit 2; }; done
mkdir -p "$OUT"; chown -R "${SUDO_USER:-root}" "$OUT" 2>/dev/null || true
LOG="$OUT/run.log"; say() { echo "[$(date +%H:%M:%S)] $*" ; }

say "输出 $OUT"
say "======== 紧循环轮询 8s（覆盖基线）========"
rm -f "$OUT/poll.log"
python3 "$RK/tools/rkep_dma_state.py" --poll --seconds 8 --approval "$APPROVAL" \
    --json "$OUT/poll.json" >"$OUT/poll.log" 2>&1 &
P=$!
ready=0
for _ in $(seq 1 50); do
  if grep -q "READY_BAR4_MAPPED" "$OUT/poll.log" 2>/dev/null; then ready=1; break; fi
  if ! kill -0 "$P" 2>/dev/null; then break; fi
  sleep 0.1
done
if [ "$ready" -ne 1 ]; then
  say "FAIL: 轮询器未就绪（未成功映射 BAR4），不发起基线任务"
  wait "$P" 2>/dev/null; say "轮询器 rc=$?"
  exit 4
fi
say "轮询器就绪"
rknn3_model_test "$MODEL" "$WEIGHT" 0x1 "$INPUT" "" 0 1 0 path none 1 >"$OUT/baseline.log" 2>&1
BASE_RC=$?
say "基线 rc=$BASE_RC"
[ "$BASE_RC" -eq 0 ] || { say "FAIL: 基线非零退出（rc=$BASE_RC）"; exit 5; }
wait "$P"; OBS_RC=$?; say "轮询 rc=$OBS_RC"
[ "$OBS_RC" -eq 0 ] || { say "FAIL: 轮询器非零退出（rc=$OBS_RC）"; exit 5; }
sum=$(grep -o 'baseline checksum: 0x[0-9a-f]*' "$OUT/baseline.log" | head -1 | awk '{print $3}')
say "checksum=${sum:-NONE}（期望 $ORACLE）"
python3 - "$OUT/poll.json" <<'PY' 
import json,sys
d=json.load(open(sys.argv[1]))
print("轮询速率约 %.0f Hz，时长 %.1f s" % (d["rate_hz"], d["seconds"]))
live=[]
print("%-8s %-8s %-6s %-11s %-11s %s" % ("off","samples","distinct","min","max","判读"))
for off,info in sorted(d["registers"].items()):
    if info["ever_changed"]:
        verdict="电平/指针在变 -> 可用于判活"
        live.append(off)
    elif info["ever_nonzero"]:
        verdict="恒非零常量 -> 不是活信号"
    else:
        verdict="恒零 -> 未实现或未使用"
    print("%-8s %-8d %-6d %-11s %-11s %s" % (off,info["samples"],info["distinct"],info["min"],info["max"],verdict))
print()
xf=[o for o in ("0x208","0x508") if o in d["registers"] and d["registers"][o]["ever_nonzero"]]
if xf:
    print("结论：XFERSIZE 出现过非零（%s）-> 有【剩余字节】电平可用" % ",".join(xf))
    sys.exit(0)
print("结论：XFERSIZE 全程为 0，CTRL_LO/INT_STATUS 无电平变化。")
print("      => 这些寄存器只反映【传输动作发生过】，不提供【是否有在飞】的电平，")
print("         不能单独作为 A3 的静止判据。")
sys.exit(1)
PY
rc=$?
say "-------"
[ "$rc" -eq 0 ] && say "有可用电平方位，A3 可继续设计。" || say "无可用电平方位，A3 需换证据源（见 docs/archive/A1-A3-DESIGN.md §6）。"
say "产物：$OUT/poll.json"
exit "$rc"
