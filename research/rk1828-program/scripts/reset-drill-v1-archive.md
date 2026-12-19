# 归档：`reset-drill.sh` v1 正文（**禁止运行**）

这是 2026-11-21 那版脚本的逐字正文，保留它只是为了追溯
`results/2026-11-23-reset-drill/` 等既有归档日志是怎么产生的。

**为什么不能跑**：

1. 用外部 `timeout` 启动 `rknn3_model_test` / `rknn3_model_info`，超时会终止
   可能仍持有设备资源的进程，违反 A1「资源持有者不可被强杀」约束；
2. `--stop-service` 分支把 `systemctl start` 挂在 `EXIT` trap 上，失败后仍会自动追加动作；
3. 脚本里多处把 `rknn-smi reset` 的退出码当作失败归因（"249 = 锁超时"、
   "非零 ⇒ 设备未被复位"），这两种判读均已撤回——退出码是操作返回值与 deinit
   返回值的**按位或**。

现行入口 `scripts/reset-drill.sh` 已删除全部设备路径，只接受 `--check`。

```bash
#!/usr/bin/env bash
# 验证 vendor 文档给出的设备复位路径：rknn-smi reset -d 0
#
# 依据：Rockchip_RK182X_Linux_x86_64_DEB_Deployment_Guide_CN.pdf §12.4
#   sudo env TMPDIR=/run/rknn3 rknn-smi reset -d 0
#   原文：“设备重置会中断当前任务”
#
# 本脚本只做三件事：复位前基线 → 执行复位 → 复位后基线与重新枚举确认。
# 它不释放任何资源、不 kill 任何进程，只记录事实。
#
# 用法：
#   bash reset-drill.sh --check     # 自检（不需要 root）
#   sudo bash reset-drill.sh        # 正式执行
set -u

CHECK=0
DRYRUN=0
STOPSVC=0
# 默认拒绝一切设备执行路径。仅在 --check（纯静态检查）时不拒绝。
REFUSE=1
[ "${1:-}" = "--check" ] && CHECK=1
[ "${1:-}" = "--dry-run" ] && DRYRUN=1
[ "${1:-}" = "--stop-service" ] && STOPSVC=1

if [ "$CHECK" -eq 0 ]; then
  cat >&2 <<'MSG'
========================================================================
本脚本已封存，默认拒绝执行任何设备动作（含 dry-run 的基线运行）。

原因（见 results/2026-11-23-pci-bus-reset/README.md 与
      results/2026-11-21-admission/reset-rootcause.json）：
  * 本脚本使用外部 timeout 启动 rknn3_model_test / rknn3_model_info，
    超时会终止可能持有设备资源的进程，与 A1/DMA 生命周期约束冲突；
  * unbind → reset → bind 的顺序会在 reset 前拆除驱动资源，
    不能用于 DMA 状态未知的设备；
  * 早先"249 = 锁超时""非零退出码 ⇒ 未复位"的判读均已撤回。

未来若要做恢复实验，必须另行设计：进程跟踪、仅观察不终止的超时、
失败即停、不自动重启服务，并先通过无设备模拟验证与明确审批。
========================================================================
MSG
  exit 7
fi
USER_HOME=$(getent passwd "${SUDO_USER:-$(id -un)}" | cut -d: -f6)
DEV=02:00.0
MODEL="$USER_HOME/Documents/code/rockchip-npu-notes/research/rk182x-re/refs/models/mobilenet_v2_v120.rknn"
WEIGHT="$USER_HOME/Documents/code/rockchip-npu-notes/research/rk182x-re/refs/models/mobilenet_v2_v120.weight"
INPUT="$USER_HOME/Documents/code/rockchip-npu-notes/research/rk1828-program/results/2026-11-20-hw/input-fixed-20261120.npy"
ORACLE="0x15ad8318e64ce586"
OUT="$USER_HOME/Documents/code/rockchip-npu-notes/research/rk1828-program/results/$(date +%F)-reset-drill"
WAIT_TIMEOUT=120

echo "== 前置检查 =="
for f in "$MODEL" "$WEIGHT" "$INPUT"; do
  [ -f "$f" ] || { echo "缺少: $f"; exit 2; }
done
command -v rknn-smi >/dev/null || { echo "缺少 rknn-smi"; exit 2; }
command -v rknn3_model_test >/dev/null || { echo "缺少 rknn3_model_test"; exit 2; }
echo "  模型/权重/输入: OK"
echo "  rknn-smi      : $(command -v rknn-smi)"

if [ "$CHECK" -eq 1 ]; then
  echo "  ✓ --check 通过（仅表示路径与工具存在；本脚本已封存，不可执行设备动作）"
  exit 0
fi

if [ "$DRYRUN" -eq 0 ]; then
  [ "$(id -u)" -eq 0 ] || { echo "需要 root: sudo bash $0   （或先跑: bash $0 --dry-run）"; exit 1; }
fi

mkdir -p "$OUT"
chown -R "${SUDO_USER:-root}" "$OUT" 2>/dev/null || true
LOG="$OUT/reset-drill.log"
say() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }

baseline() {   # $1 = tag ; 输出该次运行的 checksum（无则打印 NONE）
  local tag
  tag="$1"
  local f
  f="$OUT/baseline-$tag.log"
  timeout 180 rknn3_model_test "$MODEL" "$WEIGHT" 0x1 "$INPUT" "" 0 1 0 path none 1 \
      >"$f" 2>&1
  local rc=$?
  local sum
  sum=$(grep -o 'baseline checksum: 0x[0-9a-f]*' "$f" | head -1 | awk '{print $3}')
  echo "rc=$rc sum=${sum:-NONE}" >> "$LOG"
  printf '%s' "${sum:-NONE}"
}

device_visible() {
  lspci -s "$DEV" >/dev/null 2>&1 && timeout 60 env TMPDIR=/run/rknn3 rknn3_model_info "$MODEL" >/dev/null 2>&1
}

if [ "$DRYRUN" -eq 1 ]; then
  # 只跑复位前基线，不碰设备状态（不加 sudo 也能跑）
  OUT="/tmp/reset-drill-dryrun"; mkdir -p "$OUT"; LOG="$OUT/log"; : > "$LOG"
  echo "== dry-run：只验证基线读取与 oracle 比对，不执行复位 =="
  s=$(baseline dryrun)
  echo "checksum=$s （期望 $ORACLE）"
  [ "$s" = "$ORACLE" ] && { echo "✓ dry-run 通过：真实复位将以此为前提"; exit 0; }
  echo "✗ dry-run 失败：基线未复现 oracle"; exit 3
fi

say "======== 1) 复位前状态 ========"
lspci -nn -s "$DEV" | tee -a "$LOG"
timeout 30 rknn-smi info >> "$LOG" 2>&1 || true
pre=$(baseline pre)
say "复位前 checksum: $pre （期望 $ORACLE）"
[ "$pre" = "$ORACLE" ] || { say "FAIL: 复位前基线未复现 oracle，保守起见中止，不做复位"; exit 3; }

say "======== 2) 执行 vendor 文档的复位命令 ========"
if [ "$STOPSVC" -eq 1 ]; then
  say "  --stop-service：先停 rknn3.service 释放 SMI 锁（会中断所有推理）"
  systemctl stop rknn3.service 2>&1 | tee -a "$LOG"
  sleep 3
  # 无论后面成败，退出时都把服务拉回来
  trap 'say "恢复：启动 rknn3.service"; systemctl start rknn3.service 2>&1 | tee -a "$LOG"' EXIT
fi
t0=$(date +%s)
timeout 60 env TMPDIR=/run/rknn3 rknn-smi reset -d 0 2>&1 | tee -a "$LOG"
rc_reset=${PIPESTATUS[0]}
say "reset 退出码=$rc_reset"

if [ "$rc_reset" -ne 0 ]; then
  say "FAIL: 复位命令报告失败（退出码 $rc_reset）。"
  say "注意：退出码为操作返回值与 deinit 返回值的按位或，**不能**据此判断复位是否发生或失败层级。"
  say "本次【不构成】任何恢复能力证据；不做进一步设备动作。"
  exit 6
fi

say "======== 3) 等待设备重新枚举（上限 ${WAIT_TIMEOUT}s）========"
ok=0; waited=0
while [ $waited -lt $WAIT_TIMEOUT ]; do
  sleep 5; waited=$((waited+5))
  if device_visible; then ok=1; break; fi
  say "  …已等待 ${waited}s，设备尚不可用"
done
t1=$(date +%s)
say "重新可用: $([ $ok -eq 1 ] && echo YES || echo NO)，复位到可用耗时 $((t1-t0)) s"
lspci -nn -s "$DEV" | tee -a "$LOG"

if [ $ok -eq 0 ]; then
  say "FAIL: 设备在 ${WAIT_TIMEOUT}s 内未恢复。不要 kill 进程、不要关闭 fd；保持现状并人工处置。"
  exit 4
fi

say "======== 4) 复位后基线 ========"
post=$(baseline post)
say "复位后 checksum: $post （期望 $ORACLE）"

say "======== 5) 结论 ========"
if [ "$post" = "$ORACLE" ]; then
  say "PASS: 复位路径可用，且复位后基线位级复现 oracle"
  say "注意：这只证明设备能从复位恢复；【不能】据此宣称 DMA 已静止或授权资源回收"
  exit 0
else
  say "FAIL: 复位后基线未复现 oracle"
  exit 5
fi
```
