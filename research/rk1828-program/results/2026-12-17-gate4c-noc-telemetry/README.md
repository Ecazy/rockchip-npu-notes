<!-- claims-header -->
# Gate 4C NoC 遥测：实机 fail-closed 尝试归档（未通过）

本目录记录 2026-12-17 对剩余独立遥测项 Gate 4C 的唯一一次实机尝试；**Gate 4C 未通过，状态保持未完成**，不改变 Gate 4C 的任何 fail-closed 发现表、MMIO 白名单、判据或 HOLD 保护。

## 结果

- 运行环境：设备锁内、实机、`run_gate4c(live=True)`；运行前后厂商共存健康 oracle 均命中 `0x15ad8318e64ce586`（`health_before.json` / `health_after.json`）。
- 失败位置：`probe.start()` → `discover_from_firmware()`；读取 26 个 u64 `probe_sys` 发现表项全部为 `0x0000000000000000`，被 `validate_noc_discovery_values()` 以 `NocProbeUnavailable(reason="all_zero_table")` 拒绝。
- 副作用边界：失败发生在 probe arm/go 配置与采样之前，未向 PacketProbe 发出配置写，未产生带宽遥测数据。
- HOLD/留证：`RawNpuDevice` 使用默认 `hold_on_unconfirmed_destroy=True`；`failure_diagnostic.json` 在 `close()` 前持久化（`persisted_before_close=true`）；`device_phase_trace.jsonl` 记录 discover 批量读、拒绝与 close 释放；健康后检查仍通过，设备未 wedged。
- 归档文件：`stage_metadata.json`、`failure_diagnostic.json`、`device_phase_trace.jsonl`、`health_before.json`、`health_after.json`、`gate4c_attempt_summary.json`。

## 结论

- Gate 4C 的 NoC PacketProbe 发现前缀在本次实机固件状态下为空，按设计 fail-closed 停止，未伪造遥测或绕过白名单。
- 该结果不影响路线 2 计算主线的独立交付；Gate 4C 作为独立遥测验收项继续保留为**未完成**，不纳入 NBUF RoPE/Gate 4B-NBUF 通过结论。
- 证据条目：`CLAIMS.md` C-1917；总验收见 `results/2026-12-17-route2-final-acceptance/`。
