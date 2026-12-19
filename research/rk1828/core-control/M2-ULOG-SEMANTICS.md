# M2-ULOG-SEMANTICS — node2 ulog 的 Core/Task 语义审查

日期：2026-11-28。只读静态审查；没有成功读取任何真实 node2 ulog，因此以下语义均为 PARTIAL/INFERRED/UNKNOWN，不是运行时证据。

## 0. 结论

- submit to core / IRQ for core / timeout-reset 的字符串和潜在 core/task 关联存在；
- 没有原始日志可以证明这些 core 参数来自硬件执行状态；
- submit 更可能是软件目标队列/提交参数；
- IRQ for core 可能是 IRQ 源映射或当前队列 core，但缺少调用上下文和实际记录；
- 没有时间戳、run-id 或 task-id 关联证据，不能和 C-174 同次运行绑定；
- 物理 Core0/Core1 区分：UNKNOWN。

## 1. 证据基础

来源：

- CORE1-OBSERVATION-SOURCES-R2.md:368-375 的 node2 字符串表；
- rk1828_task_path_static.py:89-103 的 string/xref anchors；
- rk1828_log_capture.py 的 IRQ/NPU core/Task/timeout/reset 解析器；
- C-175 log capture 失败记录；
- console dmesg permission denied 记录。

边界：

- 这些是静态字符串/解析器和失败记录，不是成功日志；
- 没有完整 call graph、变量赋值、core 映射表或 IRQ 号到物理 core 的已验证关系；
- 不从文本含 core 推断物理执行。

## 2. 逐条语义

### 2.1 submit to core %d

字符串示例：

- task %d submit to core %d failed with ret %d, will be removed from queue
- core %d is busy, task %d will be retried in next schedule
- rknpu_tasks_submit: push task: %d to core: %d failed, ret: %d

可确认：

- 这是提交/调度路径的日志格式；
- core 参数来自调度队列/目标 core 变量（INFERRED，未见完整赋值链）；
- 它发生在任务提交前后，不是 IRQ 到达后的硬件状态读取。

不能确认：

- 该 core 是否等于物理 Core0/Core1；
- 是否发生迁移/重映射；
- runtime 是否在提交成功后改派。

判定：submit to core 只能证明软件尝试向某个 core 提交；单独不能证明物理执行。

### 2.2 IRQ for core %d, task %d

字符串示例：

- Info: IRQ for core %d, task %d was in READY state, updating to RUNNING first
- Warning: IRQ for core %d but no current task
- Warning: IRQ for core %d but task %d in unexpected state
- Failed to submit next task %d to core %d in IRQ handler

可确认：

- 文本位于 IRQ handler 相关路径；
- core/task 关联可能比 submit 更接近硬件中断上下文（INFERRED）；
- 仍需确认 core 变量来自 IRQ 源映射、寄存器状态还是软件队列索引。

不能确认：

- IRQ 对应哪个硬件中断源；
- 是否每个物理 core 有独立 IRQ；
- core id 是否由硬件状态读取；
- 是否可能来自软件当前队列/预期 core。

判定：IRQ for core 是比 submit 更强的候选，但在没有原始日志、IRQ 映射和调用上下文时仍是 PARTIAL/INFERRED，不是物理 Core 证据。

### 2.3 timeout/reset

字符串示例：

- Task %d timeout, binAddr: %lx, reset core %d, task state: %d
- Core %d reset: base_addr: 0x%lx, entry_point: 0x%x, pc: 0x%x, raw_status: 0x%x
- RKNPU registered interrupt for core %d, IRQ=%d

可确认：

- reset/timeout 路径带有 core、pc、raw_status 等更硬件化的字段；
- 但只在 timeout/reset 出现，不是正常执行观测；
- 没有成功日志，不能证明当前设备会产生这些行或能被 host 读取。

不能确认：

- core 参数与物理 core 的映射；
- raw_status/pc 的完整语义；
- reset 是否由软件选择目标 core 触发。

判定：只能作为异常路径候选，不能作正常运行观测。

### 2.4 profiler 行

- NPU core:%d task:%d blk:%d sub:%d inter_sub:%d op:%s time:%llu us cycles:%llu
- Total(core %d) ... NPU_Cycles

这些是 profile_ops/逐层执行输出；C-178 No-profile，不能用 fused C-174 外推。不是 node2 ulog 普通 dmesg 证据。

## 3. 运行关联能力

即使未来读到日志，当前静态语义还缺少：

- 可对齐的 host/设备时间戳；
- 稳定 run-id；
- task-id 与 C-174 command/run manifest 的映射；
- submit/执行/IRQ/完成阶段的明确边界；
- 并发任务隔离；
- 历史 ringbuffer 与新 run 的区分。

仅出现 core/task 数字不足以关联 C-174 同次运行，也不足以证明物理 Core。

## 4. 结论

| 检查对象 | 结论 |
|---|---|
| ulog 生产者 | PARTIAL：字符串/路径存在，完整 call graph 未追踪 |
| ulog 写入位置 | PARTIAL：ulog ringbuffer/dmesg 提示存在，容量/初始化未知 |
| ulog 通道初始化 | UNKNOWN |
| Host 读取路径 | PARTIAL：rknn-smi/VUART 工具存在但不可读 |
| 当前设备可达性 | BLOCKED：/dev 600 root、/var/log 644 root、无成功日志 |
| Core 参数来源 | INFERRED/UNKNOWN：submit 偏软件队列；IRQ 可能有硬件上下文但未验证 |
| submit 与 IRQ 语义 | PARTIAL/INFERRED |
| 物理 Core 关联能力 | UNKNOWN |
| C-174 同次运行关联能力 | UNKNOWN/无原始日志 |

M2-ULOG 语义结论：不是 OBSERVER_CONFIRMED，也不是 OBSERVER_CANDIDATE；最多是静态语义 PARTIAL，访问上 BLOCKED。
