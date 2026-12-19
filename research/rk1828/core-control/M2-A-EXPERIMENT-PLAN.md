# M2-A-EXPERIMENT-PLAN — M2-B 单变量 Core 对照（条件性，未准入）

日期：2026-11-28。本文件是计划，不是设备授权；M2-A 结论为 PARTIAL，当前不启动 M2-B。

## 0. 准入状态

**不满足 READY_FOR_M2_B。**

已满足：

- 找到具体 Host Core 控制入口：rknn3_config.run_core_mask；
- 同一模型/command/权重/输入/reference 可只改 mask；
- mask0x1/0x2 在历史 Stage1 中数值 PASS，host core_id 日志分别 0/1；
- 可冻结、可审计。

未满足：

- 没有独立于软件 core id 的物理 Core 观测；
- 不能排除 mask 位只影响 runtime 选择/分配，而实际执行仍由同一物理 core 完成；
- 没有 per-core IRQ/status/counter 或可区分 core-local memory effect。

因此本计划只能作为 **runtime-level Core 控制实验草稿**；不能作为物理 Core 验收。

## 1. 首选候选：Mask differential

- Control A：C-160 m1-single-core0-mask1.rknn / variant weight / input-a / reference-a-variant，run_core_mask=0x1。
- Candidate B：完全相同的模型/command/权重/输入/reference，run_core_mask=0x2。
- 唯一变量：config.run_core_mask。
- 不变：FBS、command、weight、input、output layout、header npu、npu_per_vrv、allocation、reference。
- 预期：两者数值 PASS；host runtime core_id 日志 0 vs 1。

需要观测：

1. 输出 checksum/sha/数值 max_abs_diff；
2. host log 的 Core number / KV cache core_id / Core N allocation；
3. 运行时间、health before/after、serial/freeze；
4. 每个 mask 至少 3 次独立运行（计划值，尚未冻结）。

判定：

- 数值都 PASS 且 core_id 0/1：**runtime-level mask control PASS**；
- 物理 Core 执行：仍为 **UNKNOWN/PARTIAL**，除非增加独立观测；
- 任一数值 FAIL、health FAIL、timeout/wedge：停止，不重试。

## 2. 次选候选：逻辑 core1 binding

- 新建 Header npu=1、Task/Tensor PlanCore=1、allocation core1、mask0x2 的单 Task 载体。
- 同一 command/weight/input/reference。
- 这会同时改变 Task/Tensor plan_core、allocation、internal/address domains；不是单变量。
- 即使数值 PASS，只证明逻辑 core1 binding 可用；仍不能证明物理 core1。
- 当前不做；未来只有在物理观测和单变量隔离方案明确后才考虑。

## 3. 物理观测缺口

当前不可用/不足的观测：

- host RKNN3_QUERY_ALLOCATION_INFO core_id：runtime 元数据，不是物理执行；
- host log Core N：同上；
- local_core_id：runtime 填充字段，command 只用它选 internal_addr；
- C-160 marker/checksum：证明数值，不证明物理 core；
- C-170/C-171 task1 marker 不可见：旧 carrier 观测失败，不能反推物理执行；
- SMI/log/profile_ops/VUART：既有尝试无 per-core 可靠记录或不可用；本计划不重跑。

若未来增加独立观测，必须先证明其与物理 core 的绑定，不得用软件字段循环论证。

## 4. Freeze 草案字段（未生成）

若未来准入，freeze 应绑定：

- model/weight/input/reference sha；
- command/emitter/runner/serial/health sha；
- control A mask 0x1；candidate B mask 0x2；
- 每个条件重复次数、超时、health oracle；
- 数值预算和输出 hash 预期；
- host core_id 日志预期（仅作附带 runtime 证据，不作物理证据）；
- 物理观测器路径、hash、单次采集规则；
- stop conditions：hash mismatch、popcount mismatch、health fail、timeout、wedge、输出缺失/NaN/超预算、物理观测器缺失。

本 M2-A 不生成 freeze，因为物理观测器尚未定义。

## 5. 安全停止条件

- 任一 health before/after 非 0x15ad8318e64ce586：停止。
- 任一 timeout/wedge/掉电：停止，等待人工复位。
- mask popcount != Header npu：拒绝启动。
- 输出缺失/非有限/形状不符/超预算：FAIL，不重试。
- 运行后修改判据：禁止。
- 不重跑旧 carrier、不扩双 Core 并行、不扩 task submit/wait ABI。

## 6. 建议

先完成“独立物理 Core 观测”设计并冻结，再决定 M2-B 是否执行。否则最多做 runtime-level mask 对照，并明确写 INCONCLUSIVE/PARTIAL，不能声称物理 Core1。
