# 两Core资源声明的独立RV32管线

结论与证据等级以 [CLAIMS C-212/C-213](../CLAIMS.md) 为准。这里组合 [单RV32 PIPE工具](rv32-pipeline.md) 与C-200已通过的local IO载体；不会生成固件多Task submit ABI或一个跨Core RV32 supervisor。

每个Core资源声明包含一段完整PIPE command、本地weight region和独立workspace/input/output。两个Task各自内部执行多阶段依赖，runtime在同一Host run中调度它们。当前合成器要求两个Task使用同一已构建程序和同一权重序列，允许各自不同输入/软件失败selector。

| 字段 | Task0 | Task1 |
|---|---|---|
| plan_core | 0 | 1 |
| inputs / outputs | local[0] / local[1] | local[0] / local[1] |
| internals | global[2] | global[5] |
| command | perCore `[0,127488]` | perCore `[0,127488]` |
| N3 weights | perCore `[512,30208]` | perCore `[512,30208]` |
| N3 internal / output capacity | 46592 / 27136 B | 46592 / 27136 B |

平铺command与weight流按Core顺序分别串接两份。合成器拒绝不同IO索引域、别名Core allocation、不同tensor顺序或command容量，保留输入/输出唯一名称和plan_core。运行器使用公开native API按attr.core_id分配1/2对真实I/O，输出全容量poison，每个Task单独验证完整阶段参考/基线、PIPE状态、输入与未用padding。

离线构建示例，从research/rk1828-program执行：

```bash
bash tools/build_multi_pipeline_runner.sh /tmp/rknn3_multi_pipeline_runner

/tmp/rk3env/bin/python tools/rk1828_dual_pipeline.py \
  --source-model results/2026-11-29-core-io-contract/dual-local.rknn \
  --pipeline-build results/2026-11-29-pipeline-tool/model3/build.json \
  --out-dir /tmp/rk1828-dual-pipeline
```

本批完整freeze示例在 `results/2026-11-29-dual-pipeline/freeze-*.json`，含两个pipeline各自raw_input/expected/baselines/stages/completion/injection。新的实验须先声明判据、使用新freeze及新尝试目录，不覆盖旧记录。

```bash
/tmp/rk3env/bin/python tools/rk1828_multi_pipeline_entry.py \
  --freeze results/2026-11-29-dual-pipeline/freeze-dual_ab.json \
  --out-root /tmp/rk1828-dual-pipeline-attempts --tag new_ab --dry-run
```

实际执行由同一entry去掉dry-run，通过既有serial gate；逐项SHA检查、每次pre/posthealth固定oracle0x15ad8318e64ce586，health失败退出86且不解析。多个Task的PIPE由Host汇总，`complete_all_pipelines_inference_PASS`只有两条正常管线均数值通过才为true；一条预声明软件失败时可以通过预期失败验收，但总体数值明确记为FAIL_EXPECTED_APPLICATION_FAILURE。

不同Core上下文中掩码后的地址可以数值相同，不能跨域当作同一全局pointer；本批以A/B完整数值、输入敏感性及失败隔离验证功能。runtime core_id是配置/分配metadata，软件位图不是HW IRQ。本批未预登记新负载时序门槛，不新增并发结论；跨Core数据通信/依赖、设备全局completion merge与精确物理Core身份仍未认证。
