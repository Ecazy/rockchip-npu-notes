# RK1828 MoE Layer 1 验证与跨层成本研究计划

2026-12-20 · 执行计划。承接 [跨语料与跨层复核](moe-corpus-layer-plan.md)、[执行契约](../EXECUTION-CONTRACT.md) 与 [台账](../CLAIMS.md) C-1954–C-1955。当前优先级按用户修订执行：先完成 P0、P1，再进入 P2、P3；P4 视 P3 结果决定；专家放置、负载均衡与动态调度算法开发继续保持暂缓。

## P0：修正 Layer 0 统计口径（已完成，离线）

- 主样本外口径固定为 9 篇留出文档（每域 3 篇，排除 3 篇开发文档），并同时保留全 12 篇口径。
- 明确区分两种文档计数：
  - `docs_positive_both_sessions`：同一文档两场 p50 均大于 0；
  - `docs_mean_positive`：同一文档两场 p50 的平均大于 0。
- 修正 [CLAIMS.md](../CLAIMS.md) C-1954、Layer 0 `README.md`/`DECISION.md`/`result_summary.json` 中的混用表述；不重新上机。
- 结论不变：默认路径保持 `m4_bucket`（B）；`m4_bucket_chain2`（C）作为高 T / 大任务数可选优化；T8 不启用链式。

## P1：Layer 1 独立数值验证（离线 + 单层设备）

1. 以固定版本 `config.json`、`modeling_qwen4_moe.py`、`model.safetensors.index.json` 为准，离线计算 Layer 0 完整 BF16 块（routed + shared + gate + MLP 注入），保留 4 路 hyper-connection 残差。
2. 运行 Layer 1（`layer_idx=1`，`ple_layer_ids=[2]` 对应零起算第 1 层，`layer_type=linear_attention`）的 PLE 残差相加、attention hyper connection、GatedDeltaNet、attention 注入、MLP hyper connection，冻结进入 Layer 1 MoE 的 `mixed_input`（BF16 + FP16）。
3. PLE 行映射按 pinned 版本公式和 checkpoint buffers 校验：128 个 n-gram 权重张量位于 11 个物理文件；每个张量形状 `[1250028,128]` BF16，拼接后 vocab `160003584`（有效 `160003086` + 498 padding）。按需用 HTTP Range 取有界行，严格校验 HTTP 206、Content-Range、长度、行偏移、dtype 与 SHA256；相邻行合并 Range；缓存绑定模型修订与文件。
4. 独立准备 Layer 1 Router、256 个 routed experts、共享专家与门控；核验层号、形状、SHA256 与 Layer 0 权重不同。冻结同一 B2 预算与独立 CPU 参考（converted-FP16 FP32 sequential）。
5. 复用现有设备执行器，依次验证 Layer 1 单专家、全专家覆盖和完整子层；设备前后健康 oracle `0x15ad8318e64ce586`，泄漏/错误事件清零。只验证单层 MoE 请求，不声明两层串行上卡或完整模型吞吐。

## P2：跨层同条件性能复核

- 沿用同一 12 篇文档、60 个窗口、A/B/C 三路同组配对、两场独立进程与相同预热/正式组数；流水账目与两场文档反序合同不变。
- 分别报告活跃专家数、专家激活频率、每核任务数、M4/M8 使用比例、Router/FFN/DMA/提交耗时、B−C 与 A−B 配对差和胜负。
- 使用 Layer 0 开发的成本模型先盲测 Layer 1，再在开发集重新拟合、留出集评分；旧模型与重校准模型分开保留。
- 统计口径沿用 P0：全 12 篇与留出 9 篇分别列出，`both sessions` 与 `two-session mean` 分开。

## P3：多层权重驻留与连续执行（研究）

- 回答两层 512 个 routed experts 是否能同时在每核 1 GiB 本地窗口驻留：纯 routed 每核 768 MiB，剩余约 256 MiB 需容纳 scratch、描述符与执行器状态。
- 评估两层描述符与临时缓冲区能否复用；容量不足时部分驻留与按需换权的权重搬运、描述符编译和同步成本；静态/动态换权按复用次数摊销。
- 保持权重与层号独立校验；任何设备驻留实验沿用设备锁、健康 oracle、泄漏与停止条件。

## P4：权重搬运与计算重叠（暂列）

- 仅在 P3 显示容量不足且换权成本成为主要瓶颈后，提交单变量重叠实验提案；不先实施。

## 暂缓

- 专家放置、负载均衡、动态调度算法开发：按 C-1955 结论及两层评审门槛，暂不立项；仅在 P2 两层结果满足跨层持续偏斜与 5% 保守净收益门槛后再提交单变量验证提案。
