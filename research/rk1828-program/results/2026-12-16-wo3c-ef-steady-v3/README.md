<!-- claims-header -->
> 结论以 `research/rk1828-program/CLAIMS.md` 为准；本目录保留第三轮稳态回归尝试原始记录。

# 2026-12-16-wo3c-ef-steady-v3（第三轮稳态回归尝试：E1 全部 5 模型与 E2 单核掩码逐字节一致，发现 `core_mask` 连续位与核数匹配约束）

- `Pre-Health`（`0x15ad8318e64ce586`）、Stage E1 全部 5 个异构厂商编译容器（含 `> 256 KiB` 多槽响应、3 输入、3 输出、`7.37 MiB` 权重）以及 Stage E2 单核掩码（`0x1 / 0x2 / 0x4 / 0x8`）均与厂商运行时逐字节一致。
- 在向 1 核编译容器传入 `core_mask = 0x3` 时，厂商 `librknn3_api.so`（`rknn3_model_init`）在主机侧返回 `-2`（`core_mask 3 is not match with npu core number 1!`）。反汇编确认 `rknn3_model_init`（`0x8af14..0x8af2d`、`0x8b37f..0x8b3ac`）要求 `core_mask` 置位必须连续且 `popcount(core_mask) == npu_core_number`。
- 已在 `tools/rk1828_host_client.py` 同步该主机侧前置校验，并在 `2026-12-16-wo3c-ef-steady-v4` 中分别对 1 核容器（`0x1/0x2/0x4/0x8`）、2 核容器 `dual_pipeline`（`0x3/0x6/0xc`）以及非法/非连续组合（`0x3/0x5/0xf`）验证与厂商行为完全一致。
