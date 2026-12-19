# M2-A-RESULT — RK1828 Core 控制入口审查与实验准入

日期：2026-11-28。范围：只读历史证据复核、代码审查、当前资产分析；无新设备调用、无新 FBS、无 Runtime/固件逆向。保留 B1 PASS、B2 BLOCKED、B2-FEASIBILITY Result C。

## 0. 结论

**PARTIAL。**

已找到明确 Host Core 控制入口：rknn3_config.run_core_mask，且同一 C-160 模型在 mask0x1/0x2 下数值 PASS、host runtime 日志 core_id 分别为 0/1。

但没有独立于 mask/software core id 的物理 Core 执行观测：

- C-160 的“physical core1”实际证据是 host mask 0x2 + host runtime 日志 core_id=1 + 数值 PASS；
- 没有 per-core IRQ、counter、status、总线痕迹或可区分物理内存效应；
- 因此不能把 C-160 继续称为“物理 Core1 PASS”；
- 当前没有 READY_FOR_M2_B 所需的物理 Core 观测方法。

M2-A 的贡献是：把 Core 控制路径拆清，确认 Host mask 是明确入口，并把历史 Core1 结论降级为 runtime-level PARTIAL。

## 1. 历史 C-160 复核

详见 M2-A-HISTORICAL-CORE1-AUDIT.md。

- 模型：m1-single-core0-mask1.rknn sha c8499ebc…，Header npu=1，npu_per_vrv=1，Task/output/internal/allocation core0。
- 运行：core_mask=0x2；output checksum f599d26075461f71；out sha 8218edee…；max_abs_diff 0.000668…；health oracle。
- 对照：Stage1 S0 同一模型/权重/输入，core_mask=0x1，同一 out sha。
- Host log：mask0x2 → core_id=1；mask0x1 → core_id=0。
- 结论：host runtime Core id 变化是 CONFIRMED；物理 Core 执行是 UNKNOWN。
- 原始“physical core1 PASS”应降级为“logical core0 / mask0x2 / runtime core_id=1 numeric PASS”。

## 2. Core 控制路径

详见 M2-A-CORE-PATH.json 与 M2-A-EVIDENCE.json。

### CONFIRMED

- Host API：rknn3_config.run_core_mask；rknn3_core_mask 明确列出 CORE_0=1<<0、CORE_1=1<<1、AUTO=0。
- Host 校验：rknn3_model_test 要求 popcount(core_mask)==RKNN3_QUERY_CORE_NUMBER，再在 rknn3_model_init 前写 config.run_core_mask。
- Host runtime 日志：C-160 mask0x2 的 Core 1 / core_id=1；S0 mask0x1 的 Core 0 / core_id=0；来源于 RKNN3_QUERY_ALLOCATION_INFO。
- C-174/C-160 command：E43 自主 command 数值 PASS；command 从 exec_params 读取 io/const/internal/local_core_id。
- C-160/S0 数值：两 mask 同一输出、同一 reference、health oracle。

### PARTIAL

- FBS Task.PlanCoreId、Tensor.PlanCoreId、allocation core 是静态规划/资源字段，但未独立证明物理执行。
- exec_params.local_core_id 是 runtime 填充；command 用它选 internal_addr 槽（+0x10+8*id），不是写 core-select。
- exec_params.core_mask 在 +0x50 存在，但我们的 command 不读它，不能当控制入口。
- C-160 C-158 逻辑 core1 载体：C-158 是 Header npu=2/invalid for mask0x2，未运行；C-169/C-170/C-171 marker 结果不能提供物理 Core 证据。

### UNKNOWN

- 物理 Core 执行身份。
- 是否有 RV32 可写 core-select MMIO 或 task submit/wait 入口。
- host runtime 是否可能在 mask/plan core 之后重新映射/覆盖实际执行 core。
- 物理 Core1 独立观测方法。

## 3. 候选与 M2-B

首选候选：同一 C-160 模型/command/权重/输入/reference，唯一变量 host run_core_mask 0x1 vs 0x2。

为什么是候选：

- 供应商 API 明确定义 CORE_0/CORE_1 bit 和 model execution core mask；
- host runtime 日志在 mask0x1/0x2 下分别为 core_id0/1；
- 模型/command/权重/输入/reference 可以完全不变。

不能升级的原因：

- host core_id 是 runtime allocation/selection 元数据；
- 没有物理 Core 观测；
- 同一输出正确不能区分两个 mask 实际是否由两个物理 core 执行。

次要候选：新建 Header npu=1、Task/Tensor/allocation core1、mask0x2 的单 Task 载体。它同时改变 Task/Tensor PlanCore 和 allocation/buffer 地址域，不是单变量；即使数值 PASS 也只能证明逻辑 binding 可用，不能证明物理 Core。

## 4. 十个问题

1. 历史单 Task 逻辑 core0 / 物理 core1 PASS 的原始证据是什么？  
   C-160 模型/权重/输入/reference/command、mask0x2 单次数值 PASS、health oracle；host 日志 core_id=1。没有物理 Core 观测。

2. 当时究竟通过什么机制选择或控制物理 Core？  
   只确认 host run_core_mask=0x2 和 runtime core_id=1；物理选择机制未被观察到。

3. 该机制是否可以复用到 C-174？  
   Host mask 可以原样复用到同一 C-160 模型/command；但不能复用为物理 Core1 证明。

4. 当前 Core 控制链中哪些部分已经确认？  
   Host run_core_mask API、popcount 校验、mask0x1/0x2 数值可执行、host runtime core_id 0/1 日志。

5. 哪些部分仍然只是推断？  
   Task/Tensor PlanCore 到物理执行的传递；local_core_id 的物理语义；runtime 是否覆盖 mask；CORE/DPU MMIO 是否包含 core-select。

6. 是否存在 RV32 可以使用的 Core 控制入口？  
   当前未发现。RV32 只读 local_core_id/internal_addr，未写 core-select；没有已确认 submit/start 接口。

7. 是否有独立于软件 Core ID 的物理执行观测方法？  
   当前没有。Host core_id 仍是 runtime 软件元数据；per-core IRQ/counter/status 未建立。

8. 是否有一个可以冻结的 M2-B 单变量实验？  
   有“mask0x1 vs 0x2”单变量候选，但它只能验证 runtime-level 控制，不能验收物理 Core；因此不是 READY_FOR_M2_B 的物理验收候选。

9. 当前结果推进了 M2 的哪一部分？  
   明确了 Host mask 控制入口和 runtime core_id 变化；把 C-160 的物理 Core1 结论降级为 PARTIAL；列出物理观测缺口。

10. 最终结论？  
    PARTIAL。不是 READY_FOR_M2_B；不是 BLOCKED，因为 host mask 候选真实存在；不能是 PASS，因为物理 Core 执行未证明。

## 5. 下一步

- 不启动 M2-B 设备实验。
- 若继续 M2，需先定义并冻结一个独立物理 Core 观测：per-core IRQ/status/counter、可区分 core-local memory effect，或其他非软件 core-id 的观测。
- 在没有该观测前，mask0x1/0x2 只能作 runtime-level 控制实验，结论上限为 INCONCLUSIVE/PARTIAL。
- 不恢复旧 marker carrier、不重开 Q1/profile_ops、不扩 Runtime 逆向。

## 6. 交付

- M2-A-HISTORICAL-CORE1-AUDIT.md
- M2-A-CORE-PATH.json
- M2-A-EVIDENCE.json
- M2-A-CANDIDATES.json
- M2-A-EXPERIMENT-PLAN.md
- M2-A-MANIFEST.json
- CLAIMS.md C-190
