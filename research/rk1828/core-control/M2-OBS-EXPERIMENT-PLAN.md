# M2-OBS-EXPERIMENT-PLAN — 条件性最小观测验证（未准入）

日期：2026-11-28。本文件是计划，不是设备授权；M2-OBS 结论是 PARTIAL，当前不启动。

## 0. 准入门槛

不能进入 M2-B：

- 没有已可用、可验证的物理 Core 观测器；
- 候选观测器未解决可达性/语义；
- 不能用 mask、PlanCore、local_core_id、allocation core_id 或 Runtime 日志替代；
- 不修改固件/驱动，不恢复旧 carrier。

## 1. 候选观测器与最小验证

### O1：node2 ulog IRQ/submit 行

来源：CORE1-OBSERVATION-SOURCES-R2.md:368-375；rk1828_log_capture.py 解析器。

潜在字段：

- IRQ for core %d, task %d ...
- task %d submit to core %d ...
- Task %d timeout ... reset core %d ...
- RKNPU registered interrupt for core %d, IRQ=%d

最小验证（若未来日志通道被只读修复并冻结）：

1. 使用同一 C-160 model/command/weight/input/reference；
2. mask0x1 与 mask0x2 各一次/多次；
3. 仅记录同 run 窗口的日志；
4. 检查是否出现与 task/core 对应的 IRQ/submit 行；
5. 同时记录 host runtime core_id（仅附带证据，不作物理结论）；
6. 若日志为空、丢行、跨 run 混合或只有 runtime core_id，判 INCONCLUSIVE。

当前阻塞：C-175 rknn-smi log 255/0B；console dmesg permission denied。不能在本轮重试。

### O2：profile_ops per-op core/task

来源：rknn3_api.h:1851；CORE1-OBSERVATION-SOURCES-R2.md:447-500。

潜在字段：

- NPU core:%d task:%d ... time/cycles
- Total(core %d) ... NPU_Cycles
- Task %d core_mask: 0x%x, local_core_id: %d

限制：

- layer-by-layer execution，不是 fused C-174；
- C-178 vendor core2-3op No-profile model，无记录；
- 本轮禁止重跑 profile_ops；
- 需要能对目标 carrier 产生 profile 元数据；不能新增算子/模型。

最小验证（只有当已有 profile-capable carrier 且获授权）：

- 同一 carrier 单核 mask 基线 + 目标 mask；
- 记录 per-op core/task、time/cycles；
- 必须同时有 fused 数值参考和逐层声明；否则只能证明逐层，不得外推到 C-174。

当前阻塞：无 profile 元数据，不能重跑，无法证明 fused。

### O3：node2 rknpu3_load_test per-core load

来源：CORE1-OBSERVATION-SOURCES-R2.md:290-300,410-418。

限制：

- 命令在 node2_os，VUART msh 在 subsoc_os，默认不可达；
- 只有 node2 shell/control(cmd=7) 才可能读 68B per-core load；
- load 不等于 task/core 完成，需要同 run 时间对齐。

当前阻塞：无 node2 入口。不能通过 uart_irq_set_owner 等未验证方式绕过。

### O4：CSR 0x7d0 / CORE MMIO

不能作为物理 Core 观测器：CSR 只有自身 task busy/idle/fault，无 core id；MMIO 是 compute config，无已证 core status。无需设计实验。

## 2. 如果未来观测器可用，最小实验模板

- Control A：C-160 model/command/weight/input/reference，mask0x1。
- Candidate B：完全相同，mask0x2。
- 唯一变量：run_core_mask。
- 观测：O1 或 O2 的 per-core/task 原始数据 + host core_id（附带）+ 输出数值。
- 判定：
  - 观测器出现 core0/core1 对应事件，且与同 run/task 对齐；数值 PASS；才能作为观测器候选验证；
  - 只有 host core_id/mask 变化，判 runtime-level，不升级物理；
  - 日志/记录缺失或不唯一，判 INCONCLUSIVE。
- 健康/停止：health oracle、单次失败不重试、timeout/wedge 停止、不刷固件、不写未知 MMIO、不恢复旧 carrier。

## 3. 当前结论

不生成 freeze；不运行 M2-B。先解决 O1/O2/O3 的可达性和语义，或证明存在另一个独立硬件观测器。否则 M2-B 无法验收物理 Core。
