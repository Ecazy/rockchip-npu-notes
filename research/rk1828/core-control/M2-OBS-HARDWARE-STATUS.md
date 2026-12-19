# M2-OBS-HARDWARE-STATUS — 硬件状态观测候选

日期：2026-11-28。范围：只读代码/文档/历史资产；无设备调用、无新固件/驱动/Runtime 逆向。

## 0. 结论

没有找到一个已安装、可访问、已证明能区分物理 Core0/Core1 的硬件状态观测器。

最接近的硬件/固件候选是：

- RV32 自身的 CSR 0x7d0 完成轮询；
- node2 固件的 submit/IRQ/task-core ulog；
- rknn3_profile_ops 的逐层 per-op core/task 记录；
- node2 rknpu3_load_test 的 per-core load。

它们都不是当前可直接使用的物理核心观测器：CSR 无 core id，ulog 捕获失败/权限失败，profile_ops 是逐层执行且当前模型 No-profile，load test 无 node2 入口。

## 1. 已检查的硬件状态候选

| 候选 | 地址/接口 | 宽度/读取 | 数据来源 | 能区分 Core0/1？ | 证据等级 | 结论 |
|---|---|---|---|---|---|---|
| CSR 0x7d0 | CSR 0x7d0 | RV32 csrr；word | 当前执行 core 的 task/busy/fault 状态 | 否，只有 busy/idle/fault，没有 core id | PARTIAL/UNKNOWN | 只能做自身 task completion poll；不能做物理 Core 归属 |
| PC+0x60 completion | 0xfff00000+0x60 | RV32 store | 当前 task 完成门 | 否 | CONFIRMED completion, not core | 不能区分 core |
| CORE/CNA/DPU/DPU_RDMA/DDMA | 0xfff03000 等 | RV32 MMIO write | 计算/搬运配置 | 否（没有已证 core-id 寄存器） | UNKNOWN | 现有 emitter 只有写；没有已证 core select/status |
| barrier low 0/4 | 低地址 0/4 | RV32 read/write; old core0 carrier | 软件 sentinel/counter/barrier | 否 | REJECT | 旧 core0 诊断，不是 per-core 硬件状态 |
| node2 submit/IRQ ulog | 固件 ulog 字符串 | 日志行 | IRQ/submit handler | 潜在可区分（行含 core id） | PARTIAL/UNKNOWN | 无成功捕获；ringbuffer 会丢；缺失不等于未发生 |
| profile_ops per-op | node2 profiler 日志 | host profile log | 逐层 op core/task/cycles | 逐层可区分，fused 不可外推 | PARTIAL/UNKNOWN | C-178 No-profile；本轮禁止重跑 |
| rknpu3_load_test | node2 control(cmd=7) | 68B per-core load | node2 sampler | 潜在可区分 | PARTIAL/UNKNOWN | 只有 node2 内部入口；VUART msh 是 subsoc，不可达 |
| rknn3_profile_mem | host API | per-core memory sizes | allocation | 否（资源不是执行） | PARTIAL | 只能证明 per-core 内存存在 |
| SMI 28B | host SMI | 28B | 频率表 + 单芯片 util% | 否 | REJECT | 无 per-core 字段 |

## 2. CSR 0x7d0 的边界

- 现有 command 用 csrr 0x7d0 轮询自身 task 完成；raw 0 = idle，masked busy=0x80000000，非 busy 非零 = fault path。
- 这是当前执行 task 的本地状态，不是 core identity、不是 per-core counter，也没有 host 读回。
- 若把 raw 值写到输出，只是 command 诊断，仍不能证明物理 core。
- 不把 CSR 0x7d0 升级为物理 Core 观测器。

## 3. MMIO 的边界

- rk1828_emit_minconv.py:80-81 定义 PC/CNA/CORE/DPU/DPU_RDMA/DDMA block。
- 这些写主要是 CNA/DPU/DDMA 几何、地址和搬运配置。
- rk1828_core_dpu_decode.py 解码的是 compute group/geometry 字段，不产生 core-id/status。
- 没有已确认的 core-select/status/IRQ 寄存器地址、宽度、读权限或硬件语义。
- 不按地址排列或命名猜寄存器。

## 4. 固件/日志候选

CORE1-OBSERVATION-SOURCES-R2.md:368-375 记录 node2 固件中唯一把 task 与 core 写在一起的格式：

- IRQ for core %d, task %d ...
- task %d submit to core %d ...
- Task %d timeout ... reset core %d ...
- RKNPU registered interrupt for core %d, IRQ=%d

这些是潜在的物理核心/任务关联来源，但：

- C-175 rknn-smi log 返回 255、0B、无文件；
- console dmesg 打开 /dev/pcie-rkep-0000:02:00.0 permission denied；
- ulog 是 ringbuffer，可能丢；
- 没有已成功读取的 event。

因此状态是 PARTIAL/UNKNOWN，不是可用观测器。

## 5. 结论

- 独立物理 Core 观测器：未找到可用者。
- 有潜在硬件/固件候选，但都未在当前可访问接口上验证。
- 最终 M2-OBS 判 PARTIAL，不是 OBSERVER_READY。
