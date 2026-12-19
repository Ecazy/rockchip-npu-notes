#!/usr/bin/env bash
# A1/A3 verification: E1 (fd pinning) -> E2 (BAR4 readability) -> E3 (coverage).
#
# 需要 root：/dev/pcie-rkep-* 是 crw------- root root。
# 用法（在你自己的终端里跑，一次即可）：
#
#   sudo bash research/rk1828-program/scripts/a1-a3-verify.sh
#
# 全部是只读实验：不写任何设备寄存器、不发 DMA 请求、不 unbind/reset、
# 不重刷固件、不重启服务。E3 会跑一次已知良好的冻结基线。
#
# 设计约束（来自前几轮评审）：
#   * 不用外部 timeout 去杀进程；超时只观察、不终止；
#   * 每步检查状态，失败即停（exit 非零，不继续下一步）；
#   * 输出直接写文件，不经管道；最后产出带哈希的 manifest。
set -u

REPO="$(cd "$(dirname "$0")/../../.." && pwd)"
RK="$REPO/research/rk1828-program"
MODEL="$REPO/research/rk182x-re/refs/models/mobilenet_v2_v120.rknn"
WEIGHT="$REPO/research/rk182x-re/refs/models/mobilenet_v2_v120.weight"
INPUT="$RK/results/2026-11-20-hw/input-fixed-20261120.npy"
ORACLE="0x15ad8318e64ce586"
OUT="$RK/results/$(date +%F)-a1-a3"
APPROVAL="user approved E1+E2+E3 on 2026-11-23"

[ "$(id -u)" -eq 0 ] || { echo "需要 root: sudo bash $0"; exit 2; }
for f in "$MODEL" "$WEIGHT" "$INPUT"; do
  [ -f "$f" ] || { echo "缺少: $f"; exit 2; }
done

mkdir -p "$OUT"
chown -R "${SUDO_USER:-root}" "$OUT" 2>/dev/null || true
LOG="$OUT/run.log"
say() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }

say "仓库 $REPO"
say "输出 $OUT"

# ---------------------------------------------------------------- E1
# 可续跑：若上一次已经 PASS，就不重复开设备
if grep -qs '"verdict": "PASS"' "$OUT/e1-lifecycle.json"; then
  say "======== E1: 已有 PASS 记录，跳过（$OUT/e1-lifecycle.json）========"
else
say "======== E1: A1 生命周期（open/hold/close，不分配任何缓冲区）========"
python3 "$RK/tools/rkep_hold.py" --verify-lifecycle --approval "$APPROVAL" \
    >"$OUT/e1-lifecycle.json" 2>&1
rc=$?
say "E1 rc=$rc"
if [ "$rc" -ne 0 ]; then
  say "FAIL: E1 未通过（holder 的引用没能在子进程被杀后存活）"
  say "停止，不继续 E2/E3"
  exit 3
fi
grep -q '"verdict": "PASS"' "$OUT/e1-lifecycle.json" || {
  say "FAIL: E1 输出里没有 PASS"; exit 3; }
say "E1 PASS"
fi

# ---------------------------------------------------------------- E2
say "======== E2: A3 谓词可读性（只读 mmap BAR4）========"
rm -f "$OUT/e2-idle.log"
python3 "$RK/tools/rkep_dma_state.py" --read --samples 3 --interval 1 \
    --approval "$APPROVAL" --json "$OUT/e2-idle.json" >"$OUT/e2-idle.log" 2>&1
rc=$?
say "E2 rc=$rc"
if [ "$rc" -ne 0 ]; then
  say "FAIL: E2 读取失败"; exit 4
fi
if grep -q '"dma_quiescent": null' "$OUT/e2-idle.json"; then
  say "FAIL: E2 有寄存器缺失（BAR4 映射或偏移不对），谓词无法求值"
  exit 4
fi
say "E2 读出寄存器，见 e2-idle.log"

# ---------------------------------------------------------------- E3
say "======== E3: A3 覆盖性（扫描 BAR4，看哪些偏移在动）========"
# 注意：第一版判据问"有没有通道看起来不空闲"，被两个恒为 0 的寄存器骗出假通过。
# 恒不变化的寄存器不可能在观测传输，所以判据是"哪些偏移动过"。
rm -f "$OUT/scan.log"
python3 "$RK/tools/rkep_dma_state.py" --scan --span 0x2000 --frames 400 \
    --interval 0.01 --approval "$APPROVAL" --json "$OUT/e3-scan.json" \
    >"$OUT/e3-scan.log" 2>&1 &
SAMPLER=$!
sleep 0.5
say "  基线开始"
rknn3_model_test "$MODEL" "$WEIGHT" 0x1 "$INPUT" "" 0 1 0 path none 1 \
    >"$OUT/e3-baseline.log" 2>&1
rc=$?
say "  基线 rc=$rc"
wait "$SAMPLER"; OBS_RC=$?
say "  扫描器 rc=$OBS_RC"
[ "$OBS_RC" -eq 0 ] || { say "FAIL: 扫描器非零退出（rc=$OBS_RC）"; exit 5; }

sum=$(grep -o 'baseline checksum: 0x[0-9a-f]*' "$OUT/e3-baseline.log" | head -1 | awk '{print $3}')
say "  基线 checksum=${sum:-NONE}（期望 $ORACLE）"

changed=$(python3 - "$OUT/e3-scan.json" <<'PYX'
import json,sys
d=json.load(open(sys.argv[1]))
print(len(d.get("changing_offsets",{})))
PYX
)
say "  BAR4 窗口内发生变化的偏移数: $changed"

FAIL=0
[ "$sum" = "$ORACLE" ] || { say "FAIL: 基线 checksum 与 oracle 不符"; FAIL=1; }
[ "$changed" -gt 0 ] || { say "FAIL: BAR4 窗口内没有任何偏移变化 -> 该窗口不观测本负载，A3 谓词不覆盖真实流量"; FAIL=1; }

# ---------------------------------------------------------------- manifest
python3 - "$OUT" "$REPO" "$changed" "$sum" <<'PY' >"$OUT/manifest.json"
import hashlib, json, os, subprocess, sys
out, repo = sys.argv[1], sys.argv[2]
busy, checksum = int(sys.argv[3]), sys.argv[4]
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()
files = {}
for name in sorted(os.listdir(out)):
    p = os.path.join(out, name)
    if os.path.isfile(p) and name != "manifest.json":
        files[name] = sha(p)
rec = {
 "date": "2026-11-23", "kind": "A1/A3 device verification (E1+E2+E3)",
 "user_approval": "E1+E2+E3 approved 2026-11-23 in session",
 "device_actions": ["open()/close() the rkep device node",
                    "ioctl SET_MMAP_RESOURCE(BAR4)", "mmap(PROT_READ) BAR4",
                    "read 15 u32 DMA status registers", "one frozen baseline run"],
 "not_done": ["no device register writes", "no PCIE_EP_DMA_XFER_BLOCK",
              "no unbind/reset", "no firmware flash", "no service restart"],
 "bar4_changing_offsets": busy,
 "baseline_checksum": checksum,
 "files": files,
}
print(json.dumps(rec, indent=1))
PY

say "======== 结果 ========"
cat "$OUT/manifest.json" >> "$LOG"
if [ "$FAIL" -ne 0 ]; then
  say "结论：A1/A3 未全部成立，见上方具体失败项"
  exit 6
fi
say "结论：E1/E2/E3 全部通过 —— A1 机制真机成立；BAR4 在真实负载期间活跃"
say "请把这个文件发回：$OUT/manifest.json"
exit 0
