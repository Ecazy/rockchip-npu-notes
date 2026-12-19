# M2-A-HISTORICAL-CORE1-AUDIT — 历史单 Task 逻辑 core0 / 物理 core1 PASS 复核

日期：2026-11-28。范围：只读复核 C-160/C-174 原始资产与日志；无设备调用、无新 FBS、无 Runtime 逆向。

## 0. 结论

历史 C-160 应降级表述为：

> 单 Task、逻辑 core0、Header npu=1、allocation core0 的载体，在 host run_core_mask=0x2 下数值 PASS；host runtime 日志报告 core_id=1。

它不能继续被称为物理 Core1 真实计算 PASS 的完整证明，因为缺少独立于 mask/software core id 的物理执行观测。

原始证据足以证明：

- 模型/command/权重/输入/输出/reference 的静态与数值链；
- host core_mask=0x2 被接受；
- host runtime 的 allocation/core 日志显示 core_id=1；
- 同一模型在 mask0x1 下日志 core_id=0，且输出逐位相同。

原始证据不足：

- core_id=1 是 host runtime allocation/selection 的日志，不是硬件物理 core ID 观测；
- C-160 没有 marker、IRQ、per-core counter、per-core status 或总线级执行痕迹；
- 无法排除 mask 位只影响 runtime 逻辑编号、实际执行仍由同一物理 core 完成。

## 1. 原始资产

| 项 | 值 |
|---|---|
| 模型 | results/2026-11-27-m1-dualcore/m1-single-core0-mask1.rknn sha c8499ebc… |
| 权重 | m1-single-core0-mask1.weight sha 582b459c…（variant） |
| 输入 | results/2026-11-24-minconv/e43-blind20x14/input-a.npy sha ebadb2c3… |
| reference | results/2026-11-27-m1-dualcore/reference-a-variant.npy sha 1ae3f82b… |
| freeze | freeze-single-core0-mask1.json sha b121abc8…（历史） |
| command | E43 自主 command sha 0cc09357… |
| 运行 | run-single-core0-mask1/m1/（checksum f599d26075461f71，out sha 8218edee…） |
| 审计 | audit-single-core-command.json / C-174 PASS |
| 对照 S0 | run-core-mask-s0/s0/（mask0x1，同 out sha 8218edee…） |

## 2. 实验条件

- 模型 Header npu=1、SubModel npu_per_vrv=1。
- Task plan_core=0，output/internal plan_core=0，唯一 allocation core0。
- 算子/几何：E43 20×14 FP16、8→16、k3s1p1；input-a、variant 权重、reference-a-variant。
- 设备固件：V1.2.0，sha fb911b6d…（项目基线）。
- 运行入口：rk1828_m1_serial_entry → serial_calib.run_one → rk1828_run_ours/rknn3_model_test。
- C-160 使用 core_mask=0x2；Stage1 S0 使用同一模型/权重/输入，core_mask=0x1。
- 与基准相比，C-160/S0 的唯一 host 控制变量是 run_core_mask（0x2 vs 0x1）；模型/command/权重/输入/reference 相同。

## 3. 控制路径

### 3.1 Host

- rknn3_api.h:209-221 定义 RKNN3_NPU_CORE_0=1<<0、CORE_1=1<<1、AUTO=0。
- rknn3_api.h:512 定义 rknn3_config.run_core_mask 为 model execution core mask。
- rknn3_model_test.cpp:1098-1160 读取 CLI mask，检查 popcount(mask)==RKNN3_QUERY_CORE_NUMBER，写入 config.run_core_mask 后调用 rknn3_model_init。
- 证据等级：Host 接口 CONFIRMED；到实际物理 Core 的传递 PARTIAL。

### 3.2 Host runtime 日志

- C-160 mask0x2 日志（run-single-core0-mask1/m1/ours-m1.log:21-25）：
  - Core number: 1
  - KV cache page info: core_id=1
  - Core 1 allocation info
- S0 mask0x1 日志（run-core-mask-s0/s0/ours-s0.log:21-25）：
  - Core number: 1
  - KV cache page info: core_id=0
  - Core 0 allocation info
- 来源：rknn3_test_utils.cpp:32-45 通过 RKNN3_QUERY_ALLOCATION_INFO 读取 alloc_infos[i].core_id 并打印。
- 证据等级：CONFIRMED host runtime 日志；不是物理执行观测。

### 3.3 RV32 command

- 我们的 command 从 exec_params 读取 const_addr、io_addr0/io_addr1、local_core_id、internal_addr。
- local_core_id 被用于选择 internal_addr[local_core_id]（exec_params+0x10+8*id），不是写 core-select 寄存器。
- command 写 PC/CNA/CORE/DPU/DPU_RDMA/DDMA MMIO，但没有已发现的 core-select 寄存器。
- 证据等级：command 代码/字节 CONFIRMED；core-select 能力 UNKNOWN。

### 3.4 固件/runtime

- 静态资料中有 node2 rknpu_tasks_submit/wait 字符串和 task input/output/internal 更新路径。
- 没有 RV32 可调用地址、ABI、权限或调用时序。
- 证据等级：INFERRED/UNKNOWN；不能据此构造 supervisor。

## 4. 物理执行证据审查

| 证据 | 能证明 | 不能证明 |
|---|---|---|
| core_mask=0x2 | host 请求执行 mask 0x2 | 哪个物理 core 实际执行 |
| host log Core 1 / core_id=1 | runtime 当前选择/分配 core1 | 物理 core1 执行 |
| Header npu=1/allocation core0 | 软件模型单 core 声明/single allocation | 物理 core 绑定 |
| output 数值正确 | 该 command 在某个执行单元上正确 | 执行单元身份 |
| C-169 mask0x1 core_id0 marker 可见 | 同逻辑 core0 的 marker/数据写出 | 物理 core 区分 |
| C-170/C-171 双核 marker task1 不可见 | 旧 carrier 观测失败 | task1 未执行/未完成/物理 core1 不存在 |
| S0/S1 同输出 | 两 mask 都能驱动同一 command | 两 mask 落到两个不同物理 core |

物理 Core1 结论：UNKNOWN。旧报告中的 physical core1 应降级为 host runtime core_id=1 under mask0x2。

## 5. 其他历史 Core 资产

- m1-core1-variant.rknn（C-158）：
  - Header npu=2、npu_per_vrv=2、Task/output/internal plan_core=1、allocation core1。
  - freeze-core1-single.json 标记 executable=false；CORE1-SINGLE-PREDICTION-R2 说明 R39 因 mask0x2 popcount 只有1位、Header npu=2 判不可执行。
  - 这是单 Task 逻辑 core1 的静态载体，但不是可用的当前 mask0x2 单核载体，也未设备运行。
- C-169 同 core0 双 Task marker mask0x1：两个 marker 可见，host core_id=0；证明同 core0 调度/写出，不证明物理 core1。
- C-170/C-171 双 core marker：task1 marker 不可见；不能反推物理执行，也不作为新候选。

## 6. 可复用性

可以原样复用：

- C-160 模型/权重/输入/reference/command；
- C-174 单 Core command audit；
- host model_test/health/serial/freeze 机制；
- mask0x1/mask0x2 host 控制入口；
- host runtime core_id 日志采集。

需要修改/注意：

- 若 M2-B 只改 mask，模型/command/权重/输入/reference 可完全不变；
- 若改 Task/Tensor/allocation plan_core 到逻辑 core1，FBS 和 buffer/地址分配会同时变化，不是单变量；
- 若要证明物理 Core，必须增加独立观测；现有 host 日志不足。

不可复用/不可宣称：

- 不能把 C-160 直接称为物理 core1 PASS；
- 不能把 C-158 invalid carrier 重跑或当成 M2-B 基准；
- 不能重跑 R3/R4、C-170/C-171 marker、profile_ops 或 B2 依赖分支。

## 7. 最终判断

C-160 的数值结果与 host mask/core_id 证据应保留为 PARTIAL Core 控制证据：

- host mask 0x2 → runtime core_id 1；
- host mask 0x1 → runtime core_id 0；
- 同一 command 在两种 mask 下数值一致且正确。

但它没有独立物理 Core 观测，不能升级为物理 Core1 PASS。M2-A 因此不能给出完整物理 Core 执行结论。
