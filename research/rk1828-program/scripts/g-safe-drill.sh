#!/usr/bin/env bash
# G-safe 恢复演练：RK1828 (M.2, 02:00.0 [1d87:182a])
#
# 目的：在**任何**地址重定向或指令修改实验之前，证明设备能从坏状态恢复，
#       且恢复后官方基线仍逐位可复现（checksum 必须等于冻结 oracle）。
# 依据：research/rk1828-program/docs/archive/PLAN.md 的 G-safe 门禁。
#
# 用法：
#   bash g-safe-drill.sh --check           # 自检（不需要 root），确认路径与固件哈希
#   sudo bash g-safe-drill.sh 3            # 正式演练 3 轮
#
# 恢复分两级（每轮交替，覆盖"软"与"硬"两条路径）：
#   soft  systemctl restart rknn3.service
#         —— 该 unit 的 ExecStartPre 就是 rknn3_startup，它会用
#            `pcie_upgrade_tool -s <addr> uf <firmware> -reset` 重刷固件并复位
#   hard  stop → 停 proxy → modprobe -r → rescan + modprobe → rknn3_startup → start
#         —— 覆盖设备已卡死、驱动需重新枚举的情形
#
# 若两级都恢复不了，需要**断电/重插 M.2**，那是人工操作，脚本不代做；
# 因此"最坏恢复时间"必须由人工断电那一档单独记录。
#
# 关键约束：
#   - 固件以只读源 + 哈希固定，哈希不符立即拒绝开始
#   - 单次请求超时后**禁止重试**，直接进入恢复
#   - 设备状态未确认静止前，不得杀死持有设备文件的进程后立刻复用它指向的内存：
#     pcie_rkep_release 会直接 dma_free_coherent
set -u

ROUNDS="${1:-3}"
CHECK_ONLY=0
[ "${1:-}" = "--check" ] && { CHECK_ONLY=1; ROUNDS=0; }

# sudo 会把 $HOME 变成 /root；用户侧路径必须从 SUDO_USER 解析
USER_HOME=$(getent passwd "${SUDO_USER:-$(id -un)}" | cut -d: -f6)
[ -n "$USER_HOME" ] && [ -d "$USER_HOME" ] || { echo "无法解析用户 HOME"; exit 2; }

DEV="02:00.0"
DEVPATH="/dev/pcie-rkep-0000:02:00.0"
FW=/lib/firmware/rknn3_rk1820.img
FW_SRC="$USER_HOME/rk1828-build/out/fw_m2_v120.img"
FW_SHA_EXPECT="fb911b6d9c33f8fbe74600ab66a28a8fb1e34ef924787cb080273b30fb9da7e5"
MODEL="$USER_HOME/Documents/code/rockchip-npu-notes/research/rk182x-re/refs/models/mobilenet_v2_v120.rknn"
WEIGHT="$USER_HOME/Documents/code/rockchip-npu-notes/research/rk182x-re/refs/models/mobilenet_v2_v120.weight"
INPUT="$USER_HOME/Documents/code/rockchip-npu-notes/research/rk1828-program/results/2026-11-20-hw/input-fixed-20261120.npy"
ORACLE="0x15ad8318e64ce586"
OUT="$USER_HOME/Documents/code/rockchip-npu-notes/research/rk1828-program/results/$(date +%F)-g-safe"
DEV_TIMEOUT=120
RUN_TIMEOUT=180

mkdir -p "$OUT" 2>/dev/null || true
# 证据目录必须归用户所有，否则跑完 root 拥有的目录里实现方无法补注 README
if [ -n "${SUDO_USER:-}" ] && [ -d "$OUT" ]; then
  chown -R "$SUDO_USER":"$(id -gn "$SUDO_USER" 2>/dev/null || echo "$SUDO_USER")" "$OUT" 2>/dev/null || true
fi
log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$OUT/drill.log"; }
fail() { log "FAIL: $*"; log "恢复未通过 —— 按 PLAN 规定进入 no-go，禁止开始任何注入实验"; exit 2; }

echo "== 前置检查 =="
echo "  用户 HOME      : $USER_HOME"
echo "  固件源         : $FW_SRC"
echo "  证据目录       : $OUT"
for f in "$FW_SRC" "$MODEL" "$WEIGHT" "$INPUT"; do
  [ -f "$f" ] || { echo "  缺少: $f"; fail "前置文件缺失 $f"; }
done
sha_src=$(sha256sum "$FW_SRC" | cut -d' ' -f1)
echo "  固件源哈希     : $sha_src"
[ "$sha_src" = "$FW_SHA_EXPECT" ] || fail "固件源哈希不符（期望 $FW_SHA_EXPECT）"
for t in pcie_upgrade_tool rknn3_startup modprobe systemctl; do
  command -v "$t" >/dev/null || fail "缺少工具 $t"
done
echo "  工具链         : pcie_upgrade_tool / rknn3_startup / modprobe / systemctl 均存在"

if [ "$CHECK_ONLY" -eq 1 ]; then
  echo "  ✓ --check 通过：路径、固件哈希、工具链都正确，可以用 sudo 正式跑"
  exit 0
fi
[ "$(id -u)" -eq 0 ] || { echo "需要 root: sudo bash $0 $ROUNDS   （先跑 $0 --check）"; exit 1; }

record_state() {
  {
    echo "### $1"
    lspci -nn -s "$DEV"
    sha256sum "$FW"
    lsmod | grep -E '^pcie_rkep' || echo "pcie_rkep NOT loaded"
    ls -l "$DEVPATH" 2>/dev/null || echo "no $DEVPATH"
    systemctl is-active rknn3.service 2>/dev/null
    pgrep -a rknn3_transfer_proxy | head -3 || echo "no proxy"
    journalctl -u rknn3.service -n 6 --no-pager 2>/dev/null | sed 's/^/    /'
  } >> "$OUT/drill.log" 2>&1
}

device_ready() {
  timeout 20 rknn3_model_info "$MODEL" >/dev/null 2>&1
}

wait_device() {
  local t=0
  while [ $t -lt $DEV_TIMEOUT ]; do
    if device_ready; then return 0; fi
    sleep 3; t=$((t+3))
  done
  return 1
}

recover_soft() {
  systemctl restart rknn3.service 2>&1 | tee -a "$OUT/drill.log" || return 1
}

recover_hard() {
  # 恢复命令的输出必须进证据文件：上一次跑发现 pcie_upgrade_tool 的
  # "check ddr load addr request failed" 只出现在终端，drill.log 里没有。
  local rc=0
  systemctl stop rknn3.service 2>&1 | tee -a "$OUT/drill.log"
  sleep 2                       # 先让在飞任务结束，再动驱动
  modprobe -r pcie_rkep 2>&1 | tee -a "$OUT/drill.log" || true
  sleep 1
  echo 1 > /sys/bus/pci/rescan 2>/dev/null || true
  modprobe pcie_rkep 2>&1 | tee -a "$OUT/drill.log" || return 1
  rknn3_startup 2>&1 | tee -a "$OUT/drill.log" || rc=1   # 重刷固件 + -reset
  systemctl start rknn3.service 2>&1 | tee -a "$OUT/drill.log" || return 1
  return $rc
}

run_baseline() {
  local out rc sum
  out=$(timeout "$RUN_TIMEOUT" rknn3_model_test "$MODEL" "$WEIGHT" 0x1 "$INPUT" "" 0 1 0 path none 1 2>&1)
  rc=$?
  echo "$out" >> "$OUT/drill.log"
  [ $rc -eq 124 ] && { log "baseline TIMEOUT (rc=124)，禁止重试"; return 124; }
  sum=$(echo "$out" | sed -n 's/.*baseline checksum: \(0x[0-9a-f]*\).*/\1/p' | head -1)
  log "baseline checksum=${sum:-NONE} expect=$ORACLE"
  [ "$sum" = "$ORACLE" ]
}

declare -a TIMES=()
for r in $(seq 1 "$ROUNDS"); do
  if [ $((r % 2)) -eq 1 ]; then LEVEL=soft; else LEVEL=hard; fi
  log "======== 第 $r/$ROUNDS 轮（恢复级别：$LEVEL）========"
  record_state "round $r before ($LEVEL)"

  # 让设备处于"需要恢复"的状态：先重刷固件（等价于一次固件级重启）
  install -m 644 "$FW_SRC" "$FW"
  [ "$(sha256sum "$FW" | cut -d' ' -f1)" = "$FW_SHA_EXPECT" ] || fail "刷入后固件哈希不符"

  t0=$(date +%s)
  log "恢复中（$LEVEL）…"
  if [ "$LEVEL" = soft ]; then recover_soft || log "  soft 恢复命令返回非零，仍尝试等待设备"; 
  else recover_hard || log "  hard 恢复命令返回非零，仍尝试等待设备"; fi

  wait_device || { record_state "round $r device-missing"; fail "设备在 ${DEV_TIMEOUT}s 内未恢复（$LEVEL，第 $r 轮）"; }
  t1=$(date +%s); dt=$((t1-t0)); TIMES+=("$dt")
  log "恢复耗时 $dt s"

  log "官方基线（位级对照）"
  run_baseline || { record_state "round $r baseline-failed"; fail "第 $r 轮基线未复现 oracle"; }
  record_state "round $r after"
  log "第 $r 轮 PASS（$LEVEL 恢复 ${dt}s + 基线位级通过）"
done

worst=0; for x in "${TIMES[@]}"; do [ "$x" -gt "$worst" ] && worst=$x; done
log "全部 $ROUNDS 轮通过；最坏自动化恢复时间 ${worst}s"
log "注意：人工断电/重插 M.2 这一档未在此脚本内，需单独记录后才能宣称最坏恢复时间。"
