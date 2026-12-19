<!-- claims-header -->
> 结论以 `research/rk1828-program/CLAIMS.md` 为准；本目录保留首次稳态回归尝试原始记录。

# 2026-12-16-wo3c-ef-steady（首轮稳态回归尝试：未初始化 BAR0 页假阳性中止，0 次 BAR 写 / 0 次 DMA）

- `Pre-Health` 厂商基准健康检查通过（`0x15ad8318e64ce586`）。
- 随后 `rk1828_host_client.py` 在分配任何一致性 DMA 缓冲区或写任何 BAR0 字节之前，于 `_check_no_conflicting_active_channel()` 检测到 `BAR0 + 0x60000`（`vid = 7`）首字节为 `0x01` 并主动退出。
- 只读诊断确认固件 `subsoc_os` 启动时不会清零未使用的 `BAR0 + 0x59000..0x60fff` 页，`0x60000` 为残留 RISC-V 指令字节（`01a00100 13000000 7d157dfd 82800000`），其 `n_send / send_buf_size` 并非已初始化环头。修复为 `is_initialized_ring_header` 结构化判定后保留本目录并在 `2026-12-16-wo3c-ef-steady-v2` 重跑。
