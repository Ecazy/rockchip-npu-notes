#!/usr/bin/env bash
# 已封存：本脚本**不再包含任何设备执行路径**。
#
# 历史：它原本做"复位前基线 → rknn-smi reset -d 0 → 复位后基线"。
# 该做法有三个不可接受的缺陷，因此整段设备代码被删除，而不是加开关保护：
#
#   1. 用外部 `timeout` 启动 rknn3_model_test / rknn3_model_info ——
#      超时会终止可能仍持有设备资源的进程，违反 A1「资源持有者不可被强杀」约束；
#   2. `--stop-service` 分支把 `systemctl start` 挂在 EXIT trap 上 ——
#      失败后仍会自动追加动作，不满足"失败即停"；
#   3. `rknn-smi reset` 的退出码是 操作返回值 与 deinit 返回值 的**按位或**
#      （0x3ad9 / 0x3ae1），既不能归因失败层级，也不能反推"是否复位"。
#      早先"249 = SMI 锁超时""非零退出码 ⇒ 设备未被复位"两种判读均已撤回。
#
# 原始脚本正文保留在 reset-drill-v1-archive.md，仅供追溯既有归档日志，
# 不得复制回来运行。
#
# 用法：
#   bash reset-drill.sh --check   # 纯静态自检；这是唯一被接受的参数
set -u

if [ "${1:-}" != "--check" ]; then
  cat >&2 <<'MSG'
========================================================================
本脚本已封存：不接受任何设备执行路径（包括 --dry-run，它会启动基线运行）。

为什么不是"加开关"而是删除：见脚本头部注释与
  results/2026-11-21-admission/reset-rootcause.json
  results/2026-11-23-pci-bus-reset/README.md

未来的恢复实验必须另行设计（进程跟踪、仅观察的超时、失败即停、
不自动重启服务），并先通过无设备模拟验证与明确审批。
========================================================================
MSG
  exit 7
fi

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
fail=0
for f in "$ROOT/results/2026-11-21-admission/reset-rootcause.json" \
         "$ROOT/results/2026-11-23-pci-bus-reset/README.md" \
         "$ROOT/RESET-PATH-STATIC-REVIEW.md" \
         "$ROOT/scripts/reset-drill-v1-archive.md"; do
  if [ -f "$f" ]; then
    echo "  ✓ $(basename "$f") 存在"
  else
    echo "  ✗ 缺少 $f"; fail=1
  fi
done

if grep -qE '^\s*(timeout|systemctl|rknn-smi|rknn3_model_test)\b' "$0"; then
  echo "  ✗ 本脚本里仍出现设备执行命令"; fail=1
else
  echo "  ✓ 本脚本不含任何设备执行命令（timeout/systemctl/rknn-smi/rknn3_model_test）"
fi

[ "$fail" -eq 0 ] && { echo "  ✓ --check 通过（仅静态检查，未接触设备）"; exit 0; }
echo "  ✗ --check 失败"; exit 2
