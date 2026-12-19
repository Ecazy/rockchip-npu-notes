<!-- claims-header -->
> 结论以 `research/rk1828-program/CLAIMS.md` 为准；本目录保留第五轮稳态回归尝试原始记录。

# 2026-12-16-wo3c-ef-steady-v5（第五轮稳态回归尝试：诊断 `vid=1` 历史已消费孤儿槽序号特征，0 次 BAR 写）

- `Pre-Health` 厂商基准健康检查通过（`0x15ad8318e64ce586`，在 `vid=1` `slot[1..2]` 正常推进至 `seq = 582,881`）。
- 只读转储 `BAR0 + 0x5A000` 确认 `v4` 热身阶段 `< 100 us` 切换使 `slot[0]`（`seq = 582,821 < 582,881`）保留历史 `+0x38 == 1`，而固件早已推进 `60` 个序号。将 `vid=1` 在途判定升级为基于 `seq_counter > max_consumed_seq` 的精确判定并为 `vendor_bench` 增加退出后 `10 ms` 排空保护后，在 `2026-12-16-wo3c-ef-steady-v6` 重跑。
