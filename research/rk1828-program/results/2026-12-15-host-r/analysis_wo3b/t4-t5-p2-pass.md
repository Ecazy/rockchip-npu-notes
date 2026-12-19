<!-- claims-header -->

# WO-3b T4/T5 冷启动单变量验证通过与 P2（G1/G2）实测记录（`t4-2`）

日期：2026-12-16。范围：第 3 次整机断电后的新冷启动（`2026-12-16 08:56:26`）首客户端单变量实验 `t4-2`（`p2_runner_v9b.py`），在同一进程内连续完成 T4 会话创建确认与 T5（WO-3 P2）38 笔 DMA 传输、23 个回包关联及 MobileNet 基线输出校验。结论登记见 `CLAIMS.md` 的 `C-1866`（关联前序记录 `C-1844`、`C-1846`、`C-1861`～`C-1865`）。

## 1. 冷启动前置核查与单变量落地

- **冷启动环境**：`last -x` 记录 `2026-12-16 08:55`～`08:56` 整机断电停机，新冷启动 `uptime -s` 为 `2026-12-16 08:56:26`；`08:56:37` `pcie-rkep` 枚举为 `gen2x1`，无 PCIe AER 错误；共享用户 `yanghuan` 0 进程；`rknn3_transfer_proxy_e8b2b4e1`（pid `1879`）在 `t4-2` 启动前持有 `0` 段 `pcie-rkep` 映射（`proxy_pcie_maps_before = 0`）。前置健康门为上一稳态 boot 的 `t3-1/health-post.log`（`0x15ad8318e64ce586`，`C-1864`）。
- **单变量核对**：`p2_runner_v9b.py` 直接由 `d4-3` 的 `p2_runner_v8.py` 派生，保留全部 8 个 `ioctl` 常量与预 `RAISE` 的 4,145 个 `BAR0` 写入、14 块 `256 KiB` 连续 DMA 缓冲分配（`recv` 物理地址 `0xfffc0000..0xffe40000`、`send` 物理地址 `0xffe00000..0xffc80000`，`expected_addrs_match = true`）；移除宽读 `BAR4` 快照子进程，并在两条控制消息（`type = 1` 与 `type = 3`）写完 `BAR0 + 0x5a40c = 1` 后、`ioctl(RAISE_IRQ_USER, 0)` 前执行配置空间 `0xe10`（硬件锁）+ `0xe20`（消息标志第 1 位 `0x2`）握手。

## 2. T4 会话创建（`create_ack`）与无错误事件实测数据

`t4-2/p2.json` 关键实测指标如下：

| 指标 | 实测值 | 对照说明 |
|---|---|---|
| 首条消息 ELBI 握手（`type = 1`） | `0xe10 <- 0x1`（1 次轮询），`0xe20: 0x0 -> 0x2`（1 次轮询），耗时 `44.45 us` | 与厂商 `0x45766a` 序列一致 |
| `BAR0 + 0x5a001 == 1`（`create_ack`） | **`true`**，等待耗时 **`35.095 ms`**（`0.035095 s`） | 与厂商冷启动约 `37 ms` 出 ACK 一致 |
| 创建后固件清零核查 | `cfg_0xe10 = 0x0`、`cfg_0xe20 = 0x0`、`BAR0 + 0x5a40c = 0` | 证实固件 `0xd3b0` 消费消息并经 `0xdf70` 释放 `0xe20` 与 `0xe10` |
| 卡侧填回的 14 个 EP 缓冲地址 | `send_ep = 0x5409daac0..0x540b5ad00`、`recv_ep = 0x540b9ad40..0x540d1af40`，长度全为 `0x40000` | 与厂商黄金快照 `d1-2` 14 个地址及长度逐项全等 |
| 第二条消息握手与消费（`type = 3`） | `0xe10 <- 0x1`、`0xe20: 0x0 -> 0x2`（`37.06 us`）；`RAISE` 后 **`36 us`** 内 `0x5a40c`、`0xe20`、`0xe10` 全部清零 | 固件 `rknn3rt_srv` 通道回调完成挂载 |
| `err_event`（创建后与运行结束） | 32 字节全 `0`（`err_0x19_ca = 0`、`err_0x1a_ct = 0`、`err_0x1b_poll = 0`） | 移除 `BAR4` 宽读快照后全程 0 次 CA、0 次未命中消息超时，与厂商 D1 全等 |

## 3. T5（WO-3 P2）传输、回包关联（G1）与基线推理（G2）结果

- **38 笔传输与 23 个关联回包（G1）**：使用我方进程自己分配并登记给卡的 14 块主机 DMA 缓冲（完全不经厂商 `librknn3_api` 与 `rknn3_transfer_proxy`），按 `send0_ep = 0x5409daac0` 发送全部 24 组共 38 笔 DMA 传输；前 23 组全部收到新鲜 `SEND` 回包且逐组满足 `header.session == 0`、`header.msg_id == gi`、`body_index == gi + 1`（`assoc_ok = true` 共 23/23），第 24 组（`total_len = 0`）按预期无回包且无多余标志（`G1 = true`）。
- **厂商 MobileNet 基线输出（G2）**：`replies/group_19.bin` 偏移 `0x200..0x600`（`1,024 B`）的 SHA256 为 `fc474f327f094446e5137e2a603498802e8b9ae8c74436048b3fa241035693e7`，与参考量化输出逐字节全等（`byte_equal_expected_q = true`），自定义初值 FNV-1a64 校验和为 **`0x15ad8318e64ce586`**（`oracle_match = true`，`G2 = true`）。
- **HOLD 状态与跑后健康门安排**：进程已完成证据 `fsync` 并进入 HOLD（容器 `wo3b-t4-t4-2` 保持存活并持有 `fd`、14 块缓冲及 `/tmp/rk1828-device.lock`）。按硬性规则第 2 条与第 3 条，须经下一次整机断电释放 `t4-2` HOLD 后立即在新进程执行跑后厂商 oracle 健康检查（`t4-2-post-health`），以闭合本窗口的跑后健康门，再进入 WO-3 阶段 M（删减与协议说明）和阶段 C（独立最小客户端与 G3 验收）。

## 4. 第 4 次整机断电与 `t4-2` 跑后健康门闭合（`t4-2-post-health`）

- **断电与上电记录**：`2026-12-16 09:24`～`09:25` 整机断电释放 `wo3b-t4-t4-2` HOLD，新启动 `uptime -s` 为 `2026-12-16 09:25:06`，内核枚举 `gen2x1` 正常、无 PCIe AER 错误，`yanghuan` 0 进程。
- **跑后健康检查（`t4-2-post-health/result.json`）**：在 `tools/rk1828_device_lock.py` 持锁下以新进程运行 `rknn3_model_test`，`exit_code = 0`，耗时 `1.168 s`，baseline checksum 命中 `0x15ad8318e64ce586`，锁释放后状态为 `free`。至此 `t4-2`（P2：G1 与 G2）的前后健康门全部闭合（见 `C-1866`、`C-1867`）。
