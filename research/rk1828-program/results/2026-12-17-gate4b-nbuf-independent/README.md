<!-- claims-header -->
# Gate 4B-NBUF 独立替代方案验收归档

本目录是路线 2 的 Gate 4B-NBUF 独立验收结果归档：**NBUF RoPE 替代方案通过（PASS_NBUF_ALTERNATIVE）**，复用已完成的三层实机证据与 N0/N2-D/N1-D/N3-D 前置实机数据路径证据；**不改变原始 Gate 4B 验收条件，也不把原始 Gate 4B 追认为 PASS**。

## 原始 Gate 4B 失败记录

- 原始失败归档 `results/2026-12-17-gate4b-layer0/` 保持原样，不覆盖、不改写。
- 原始失败项：`RoPE(cbuf_staged) max_abs=2.0320305824279785`（`node2_sram`/CBUF 路线）。
- Gate 4B 的 DRAM 算子子集沿用既有通过记录；本归档不重新定义原 Gate 4B 的聚合 PASS 条件。

## NBUF RoPE 独立替代方案实机结果（复用现有归档）

| 层次 | 归档 | 卡上耗时 | 数值/数据结果 | 健康前后 |
|---|---|---:|---|---|
| 35 KiB 跨 bank 搬运 | `results/2026-12-17-p2e-live-rope-copy35k/` | 26.833 µs | 35,840 B 逐字节一致；前后 256 B guard 保持不变 | PASS/PASS |
| NBUF 双 Multiply（含 staging） | `results/2026-12-17-p2e-live-rope-multiply/` | 35.000 µs | p_cos max_abs=0.0007600784301757812；p_sin=0.00048828125（容差 0.03） | PASS/PASS |
| 完整 NBUF RoPE（含 staging） | `results/2026-12-17-p2e-live-rope-full/` | 41.417 µs | output max_abs=0.0017113685607910156（容差 0.03，finite；与 P2-C 离线参考一致） | PASS/PASS |

- 布局：Input/Cos/Sin 在 NBUF 偏移 `0/0x8c00/0x11800`（合计 105 KiB，未触及 bank 9～11 保留区）；`p_cos`/`p_sin`/`r_wt`/`output` 在 DRAM；rotation_add 保持 DRAM 基线路径。
- 前置实机数据路径：`N0`、`N2-D`、`N1-D`、`N3-D` 独立归档见 `../2026-12-17-p2e-live-*/`，均通过且健康前后一致。
- 性能口径：完整 NBUF RoPE 含额外 staging，耗时 41.417 µs；之前 DRAM RoPE 参考为 23.333 µs，约 1.78×。当前证明正确性，不声称性能收益；后续需通过数据复用验证。
- 健康保护：所有实机调用均在设备锁内，前后厂商共存健康 oracle 均命中 `0x15ad8318e64ce586`；默认 HOLD 保护保留；资源均 `released`。
- **证据边界**：所有 NBUF 结果保留 `same_offset_alias_isolation=unverified`；独立高地址 shadow 验证数据路径，不证明未发生 DRAM 同偏移别名访问；原始 R3 N1/N2/N3 同偏移验收标准不降低/未追认；N3 原同偏移状态仍 `provisional_assumed`。
- `acceptance.json` 记录层级指标、性能、前置检查与证据文件 SHA256；`manifest.json` 记录本目录文件哈希。

证据条目：`CLAIMS.md` C-1916；总验收报告：`results/2026-12-17-route2-final-acceptance/`。
