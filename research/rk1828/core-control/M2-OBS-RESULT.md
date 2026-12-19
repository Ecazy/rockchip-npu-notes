# M2-OBS-RESULT — 物理 Core 执行观测能力审查

日期：2026-11-28。范围：只读已有代码、头文件、历史实验和文档；无设备调用、无新 FBS、无固件/驱动/Runtime 逆向。保留 B1 PASS、B2 BLOCKED、B2-FEASIBILITY Result C、M2-A PARTIAL。

## 0. 结论

**PARTIAL。**

没有找到一个已安装、可访问、已证明能区分物理 Core0/Core1 的独立观测器。存在若干硬件/固件候选，但当前都不能作为物理 Core 观测器使用：

- node2 ulog 的 IRQ/submit/task-core 行：潜在物理关联，但日志捕获失败/权限失败，且 ringbuffer 会丢；
- profile_ops 的 per-op core/task：逐层执行，不能外推到 fused C-174；当前 vendor 模型 No-profile；
- node2 rknpu3_load_test：per-core load 存在，但当前无 node2 入口；
- CSR 0x7d0：RV32 自身 task busy/idle/fault，不是 core identity；
- CORE/DPU MMIO：compute config，没有已证 core-status 寄存器；
- 所有 Runtime core_id/PlanCore/local_core_id/allocation 信息：软件元数据，明确不能当物理证据。

因此：M2-OBS = PARTIAL，不是 OBSERVER_READY；不启动 M2-B 设备实验。

## 1. 候选来源

详见 M2-OBS-HARDWARE-STATUS.md、M2-OBS-RESOURCE-ISOLATION.md、M2-OBS-RUNTIME-OBSERVABILITY.md、M2-OBS-CANDIDATES.json。

| 候选 | 来源 | 物理 Core 区分 | 证据等级 | 当前可用 |
|---|---|---|---|---|
| node2 IRQ/submit ulog | 固件字符串 + 解析器 | 潜在，行含 core id | PARTIAL/UNKNOWN | 否，capture 255/0B、console permission denied |
| profile_ops per-op core/task | node2 profiler 日志 | 逐层可区分，fused 不可外推 | PARTIAL/UNKNOWN | 否，C-178 No-profile；本轮不重跑 |
| node2 load test | node2 control(cmd=7) | 潜在 per-core load | PARTIAL/UNKNOWN | 否，node2 不可达 |
| rknn3_profile_mem | host API | per-core 资源占用，不是执行 | PARTIAL | 未运行；仅拓扑 |
| CSR 0x7d0 | RV32 command | 自身 task busy/idle/fault，无 core id | PARTIAL/UNKNOWN | 已在 C-174 内使用，不能作物理身份 |
| CORE/DPU MMIO | RV32 writes | 计算配置，无已证 core status | UNKNOWN | 已有写路径，无观察器 |
| Runtime core_id / allocation | host runtime | 否 | REJECT | 有日志，但不能升级 |
| PlanCore/local_core_id | FBS/runtime | 否 | REJECT | 有字段，但不能升级 |
| SMI 28B | host SMI | 否，无 per-core | REJECT | 已有数据，但不含 per-core |
| 旧 barrier/low 0/4 | 旧 core0 诊断 | 否 | REJECT | 不恢复 |

## 2. 是否独立于软件 Core ID？

没有。现有已读到的值都是以下之一：

- Runtime allocation/selection 元数据；
- FBS planning 字段；
- RV32 从 runtime exec_params 读取的字段；
- 当前 task 的 completion/busy 状态；
- 旧 core0 软件 sentinel。

没有任何一个已经证明来自某个物理 Core 的执行身份/计数/IRQ。

## 3. 是否能与 C-174 结合？

潜在可以结合的只有只读 log/profile 观察：

- 若 node2 ulog 可读，可在 C-174 单 Core run 的同窗口抓 IRQ for core %d, task %d、submit to core %d；这是最接近实际 task-core 关联的候选。
- 若 profile_ops 有 profile metadata，可观察逐层 core/task；但它是 layer-by-layer，不能证明 C-174 fused run 的 core 归属。
- 当前两个通道都不可用/未验证，不能形成 C-174 的物理 Core 观测。

## 4. 最小验证实验是否可冻结？

**当前不能。** 没有可信观测器时，不能冻结一个仅凭 mask/Runtime core_id 判断物理 Core 的实验。M2-OBS-EXPERIMENT-PLAN.md 只给出条件性草案和准入门槛，不生成 freeze。

## 5. 十个问题

1. 是否找到独立于 Runtime Core ID 的物理 Core 观测器？  
   否。只有候选，没有已可用、已验证的观测器。

2. 哪些候选来自真实硬件状态？  
   CSR 0x7d0（自身 task 状态）、node2 IRQ/submit ulog（固件/硬件事件）、node2 per-core load、profile_ops per-op core/task（逐层）。

3. 哪些只是软件层元数据？  
   run_core_mask、Task/Tensor PlanCore、allocation core、exec_params.local_core_id/core_mask、Runtime core_id 日志、SMI util%。

4. 是否存在 Core-specific status、counter、IRQ 或资源观测？  
   静态候选存在（node2 IRQ/load、profile_ops、profile_mem），但没有一个当前可访问并证明物理 Core 区分。

5. 是否能区分物理 Core0 与 Core1？  
   当前不能。候选需要先解决日志/profile 可达性，并验证其值不是软件计划/分配。

6. 是否需要修改固件、驱动或设备侧程序？  
   若使用现有 node2 log/profile，原则上不需要改固件；但当前日志通道失败、profile 模型无元数据，不能执行。CSR/MMIO 新设备侧代码只会产生更多未知，不在本轮。

7. 是否可以与 C-174 结合？  
   只有在只读 node2 ulog 可用时可尝试同 run 关联；profile_ops 是逐层，不能替代 fused C-174。当前不可用。

8. 是否存在可冻结的最小观测实验？  
   否。没有可信观测器；不生成 freeze，不启动设备。

9. 推进了 M2 的哪部分？  
   完成了观测器候选分类，明确排除了软件元数据，识别了 node2 ulog/profile_ops/node2 load 三个候选及其可达性缺口。

10. 最终结论？  
    **PARTIAL**。不是 OBSERVER_READY；不是 BLOCKED，因为仍存在有来源的候选；不是 INCONCLUSIVE，因为已能明确列出候选和阻塞点。

## 6. 下一步

- 不启动 M2-B/双 Core。
- 若继续 M2-OBS，只允许先做只读日志/profile 可达性修复与验证，且必须另行冻结/授权。
- 在观测器可读且能排除软件元数据前，任何 mask0x1/0x2 对照只能是 runtime-level，不能判物理 Core。
