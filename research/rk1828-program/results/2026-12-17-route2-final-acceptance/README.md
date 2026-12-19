<!-- claims-header -->
# 路线 2（NBUF 片上计算）总验收报告

日期：2026-12-17  
交付结论：**计算主线已完成并可独立交付；Gate 4C 遥测项未完成，整体 Gate 状态如实保留为部分未完成。** 本报告汇总既有实机证据，不新增 NBUF 研究阶段，不修改默认提交路径/固件磁盘/地址掩码/Gate 条件。

## 1. 验收状态总表

| 验收项 | 状态 | 证据/说明 |
|---|---|---|
| Gate 1 冷启动、DMA、四核 L0 | ✅ PASS | 既有 Gate 1 验收记录 |
| Gate 2 超时软复位与恢复 | ✅ PASS | 既有 Gate 2 验收记录 |
| Gate 3 多核异步 Copy/GEMM | ✅ PASS | 既有 Gate 3 验收记录 |
| Gate 4A S0 Golden | ✅ PASS | `results/2026-12-17-gate4a-s0/` |
| Gate 4B DRAM 算子 | ✅ PASS | 既有 DRAM 算子验收记录（未改变） |
| Gate 4B 原 `node2_sram` RoPE | ❌ 保留历史失败 | `results/2026-12-17-gate4b-layer0/` 原样保留，`RoPE(cbuf_staged) max_abs=2.03203` |
| **Gate 4B-NBUF 独立替代方案** | ✅ PASS | `results/2026-12-17-gate4b-nbuf-independent/` |
| **NBUF RoPE 实机计算** | ✅ PASS | copy35k / multiply / full 三层独立实机归档 |
| 同偏移 DRAM 别名隔离 | ⏳ 未验证 | 所有 NBUF 解耦路径保留 `same_offset_alias_isolation=unverified`；原 R3 同偏移标准未替代 |
| Gate 4C NoC 带宽统计 | ❌ 未完成（fail-closed） | `results/2026-12-17-gate4c-noc-telemetry/`：发现表全零 `all_zero_table`，健康前后通过 |

## 2. NBUF RoPE 实机结果与性能

| 验证项 | 归档 | 卡上耗时 | 最大绝对误差 | 结果 |
|---|---|---:|---:|---|
| 35 KiB 跨 bank 往返搬运 | `../2026-12-17-p2e-live-rope-copy35k/` | 26.833 µs | 逐字节一致 | ✅ |
| NBUF 双 Multiply（含 staging） | `../2026-12-17-p2e-live-rope-multiply/` | 35.000 µs | 0.000760 | ✅ |
| 完整 NBUF RoPE（含 staging） | `../2026-12-17-p2e-live-rope-full/` | 41.417 µs | 0.001711 | ✅ |

- 完整 RoPE 误差 `0.0017113685607910156` 为容差 `0.03` 的 5.7%，与 P2-C 离线参考一致。
- 之前 DRAM RoPE 参考 23.333 µs；当前 NBUF 版本含额外 staging，约 1.78×。当前证明片上计算正确性，不声称性能收益；性能提升需后续数据复用验证。
- 前置数据路径实机归档：`N0`（23.042 µs）、`N2-D`（44.042 µs）、`N1-D`（50.167 µs）、`N3-D`（47.833 µs）全部 PASS；每项独立目录 `results/2026-12-17-p2e-live-*/`。

## 3. 已验证能力

- 原厂/直控基础能力：Gate 1～Gate 3 与 Gate 4A、Gate 4B DRAM 算子子集按既有验收状态保持通过。
- NBUF 数据路径（实机）：DRAM 基准 Copy（N0）；LSU path3 NBUF 读写（N2-D）；`WR_DPU` 写 NBUF + LSU 回读（N1-D）；`RD_DPU` 读 NBUF → DRAM（N3-D）。
- **完整 NBUF RoPE 同域布局实机计算**：Input/Cos/Sin 共 105 KiB 驻留 NBUF（偏移 `0/0x8c00/0x11800`），两个 multiply 的 RD_DPU 同域读取 NBUF、WR_DPU 写 DRAM，rotation_add 保持 DRAM baseline；35 KiB 跨 bank 搬运与 guard 完整性通过，multiply 中间结果和完整 RoPE 输出均在 FP32 参考容差内。
- 所有实机调用：设备锁 + 前后健康 oracle `0x15ad8318e64ce586` 命中 + 默认 HOLD 保护；无提交异常；资源 `released`。

## 4. 未验证能力与保留边界

- **同偏移 DRAM 别名隔离（unverified）**：P2-F 解耦 shadow 的独立高地址 DRAM shadow 只能验证数据完整性，不能证明地址扩展失效时未访问 DRAM `test_offset` 同偏移；原始 R3 N1/N2/N3 同偏移验收标准不降低、未追认，N3 原同偏移资产状态仍 `provisional_assumed`。
- **Gate 4C NoC 遥测未完成**：本次实机尝试在 `probe.start()` 发现阶段读取 26 个 `probe_sys` u64 全为 0，按 `NocProbeUnavailable(all_zero_table)` fail-closed 停止；未 arm/采样、无伪造遥测；失败诊断在 close 前持久化，健康后检查通过（详见 Gate 4C 归档）。Gate 4C 判据/白名单/HOLD 保护未改变。
- **明确未扩展**：CNA 权重/激活 NBUF 驻留（N5/N6）、混合域 DPU 读取（N4）、多核 NBUF 归属/并发、NBUF RoPE 性能优化/数据复用。本报告不把这些列为已验证能力。

## 5. 归档与证据

- Gate 4B-NBUF 独立验收：`results/2026-12-17-gate4b-nbuf-independent/`（`acceptance.json`、`manifest.json`、`README.md`）。
- NBUF RoPE 三层实机：`results/2026-12-17-p2e-live-rope-{copy35k,multiply,full}/`。
- NBUF 数据路径：`results/2026-12-17-p2e-live-{N0,N2-D,N1-D,N3-D}/`；失败尝试保留于 `N0-attempt1/attempt2`。
- Gate 4B 原始失败记录：`results/2026-12-17-gate4b-layer0/`（原样保留）。
- Gate 4C fail-closed 记录：`results/2026-12-17-gate4c-noc-telemetry/`。
- 规范与证据条目：`specs/raw-direct-firmware-abi.md` §3.14/§3.15、`specs/p2f-shadow-decoupling.md` §7、`CLAIMS.md` C-1914～C-1918。

即使 Gate 4C 最终无法通过，计算主线成果可独立交付；完整验收状态如实保留 Gate 4C 未完成及同偏移别名隔离未验证。
