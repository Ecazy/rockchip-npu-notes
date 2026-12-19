<!-- claims-header -->
# 路线 2 计算基线冻结记录（2026-12-17）

**冻结基线的最终状态：计算主线交付通过；完整 Gate 验收部分未通过。** 本目录冻结当前路线 2 计算主线版本，并登记全部成功、失败与未验证证据；不追加任何实机实验。

## 最终状态

| 项目 | 冻结状态 |
|---|---|
| 路线 2 计算主线 | ✅ 交付通过 |
| Gate 1 冷启动/DMA/四核 L0 | ✅ 既有 PASS |
| Gate 2 超时软复位与恢复 | ✅ 既有 PASS |
| Gate 3 多核异步 Copy/GEMM | ✅ 既有 PASS |
| Gate 4A S0 Golden | ✅ 既有 PASS |
| Gate 4B DRAM 算子 | ✅ 既有 PASS（未改变） |
| Gate 4B 原 node2_sram RoPE | ❌ 历史失败保留（`../2026-12-17-gate4b-layer0/`） |
| Gate 4B-NBUF 独立 RoPE 备选 | ✅ PASS（`../2026-12-17-gate4b-nbuf-independent/`） |
| NBUF RoPE 实机计算 | ✅ PASS（copy35k/multiply/full 三层独立归档） |
| 同偏移 DRAM 别名隔离 | ⏳ 未验证（`same_offset_alias_isolation=unverified`；原 R3 同偏移标准不替代，N3 原状态 `provisional_assumed`） |
| Gate 4C NoC 带宽统计 | ⏸ 已暂停/未完成（fail-closed `all_zero_table` 归档保留） |

## 冻结的性能与数值基线

- copy35k：26.833 µs，35,840 B 逐字节一致，guard 前后不变。
- NBUF double multiply（含 staging）：35.000 µs，p_cos max_abs=0.0007600784301757812，p_sin max_abs=0.00048828125。
- 完整 NBUF RoPE（含 staging）：41.417 µs，output max_abs=0.0017113685607910156（容差 0.03）。
- 先前 DRAM RoPE 参考 23.333 µs；NBUF full 约 1.775×，不声称性能收益，性能优化需另行立项。

## 冻结策略

- 保留全部成功、失败和未验证证据；不重写任何历史归档。
- 暂停 Gate 4C，不再追加实机实验；Gate 4C 遥测研究或性能优化后续另行立项。
- 计算主线成果可独立交付；完整 Gate 验收状态如实保留为部分未通过（Gate 4C 未完成、同偏移别名隔离未验证）。
- 未修改默认提交路径、固件磁盘文件、地址掩码或 Gate 条件。

## 证据索引

- `status.json`：基线状态、性能、冻结策略与证据目录清单。
- `manifest.json`：所有冻结证据文件与关键实现/规范/测试文件的 SHA256（含证据文件总数）。
- 总验收报告：`../2026-12-17-route2-final-acceptance/`。
- Gate 4B-NBUF 独立验收：`../2026-12-17-gate4b-nbuf-independent/`。
- NBUF RoPE 实机：`../2026-12-17-p2e-live-rope-{copy35k,multiply,full}/`。
- Gate 4C fail-closed 记录：`../2026-12-17-gate4c-noc-telemetry/`。
- 规范与 claims：`specs/raw-direct-firmware-abi.md` §3.15、`CLAIMS.md` C-1919。
