# M2-OBS-RUNTIME-OBSERVABILITY — Runtime/驱动可观测性

日期：2026-11-28。只读；无设备调用。

## 0. 结论

现有 Host Runtime 查询接口不返回实际执行 Core、per-core 执行计数、per-core busy/idle、per-core IRQ 或 completion：

- RKNN3_QUERY_CORE_NUMBER：核数量；
- RKNN3_QUERY_CORE_MEM_SIZE：每核 weight/internal 大小；
- RKNN3_QUERY_ALLOCATION_INFO：分配信息/core_id；
- RKNN3_QUERY_DEVICE_MEM_INFO：设备内存；
- 没有 execution core/status/counter 查询。

rknn3_model_test 的 Core N allocation / KV core_id 来自 RKNN3_QUERY_ALLOCATION_INFO，是 runtime 元数据。

## 1. Host API 表

| 信息 | 能否证明物理 Core | 说明 |
|---|---|---|
| run_core_mask | 否 | 执行请求/配置 |
| Task.PlanCoreId | 否 | FBS 计划 |
| Tensor.PlanCoreId | 否 | 资源/计划 |
| exec_params.local_core_id | 否 | runtime 字段 |
| RKNN3_QUERY_ALLOCATION_INFO | 否 | allocation/core id |
| Runtime core_id 日志 | 否 | runtime metadata |
| Core-specific 硬件状态 | 需验证 | 当前无可用接口 |
| 独立硬件执行计数器 | 需验证 | 未找到 |
| 经验证的 Core-local 硬件效果 | 需验证 | 未找到 |

## 2. 现有可能提供 per-core 信息的通道

- rknn3_profile_ops：逐层执行，打印 NPU core:%d task:%d ... 和 Total(core %d)；C-178 vendor core2-3op 返回 No-profile model，无记录；本轮禁止重跑；逐层 core 归属不能外推到 fused C-174 run。
- rknn3_dump_features：逐层 dump 中间 tensor；需要 host 程序，执行形态改变，未验证。
- rknn3_profile_mem：每核内存占用；只证明资源存在，不是 task 执行。
- node2 ulog submit to core / IRQ for core：潜在硬件/固件事件；log capture 255/0B，console dmesg permission denied，没有成功记录。
- node2 rknpu3_load_test：per-core load 采样；node2-only，VUART msh 是 subsoc，当前无入口。
- SMI 28B：单芯片 util% + 频率表，无 per-core；不要再用 SMI 找 per-core。

## 3. 日志现状

- rk1828_log_capture.py 已有 request/core、NPU core/task、IRQ for core/task 等解析器；
- 但 C-175 的 rknn-smi log -t collect 返回 255、0B、无文件；
- console dmesg 权限失败；
- 缺失不等于未发生，不能把空日志当负向证据。

## 4. 结论

Runtime 现有可访问接口没有物理 Core 观测器。profile/log/node2 load 是候选，但分别受逐层执行、No-profile、日志不可达、node2 入口缺失限制。结论 PARTIAL/UNKNOWN。
