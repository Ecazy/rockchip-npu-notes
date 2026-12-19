<!-- claims-header -->
> 结论以 `research/rk1828-program/CLAIMS.md`（`C-1876`）为准；本目录保留第 2 次断电冷启动合并执行 `Stage D2 + Stage C` 及 `D3 vs D2` 逐笔核对产物。

# 2026-12-16-wo3c-d2-c-cold-v3（冷启动无代理 Stage D2 + Stage C 全部通过 + D3 vs D2 零失配）

- **冷启动零厂商守护进程**：`rknn3.service` 为 `disabled` / `inactive`，`Stage C2` 全程无任何厂商主机进程。
- **阶段 D2 实录与 D3 逐笔核对**：`d2_startup/` 捕获冷启动 MaskROM -> MiniLoader -> RAMDisk 全程 `36` 笔 `BAR0` 写、`71` 笔 `BAR0` 读及 `28` 对 `RC_TO_EP` 写入 + `EP_TO_RC` 读回校验（`56` 次 `DMA_XFER_BLOCK`），`transfer_addr = 0x1200040000`、`flash_sectors = 0x20000`、`flash_storage = 8`；`d3_vs_d2_verify.json` 验证 `ok = true`、`bar_mismatches = []`、`dma_mismatches = []`。
- **阶段 C（首客户端 `vid = 1`、`other_vid = 0` 销毁屏障）**：MobileNet 基线（`0x15ad8318e64ce586`）、自产 S0 容器（`X1.bin`、`X2.bin` 逐字节等于厂商）及连续 `20 / 20` 次新进程运行全部命中 `vid = 1` 且逐字节一致；退出后 `0` 残留句柄、`BAR0` `vid = 1` `init == ack == 0`、`err_event` 32 字节全 `0`；随后 `C3` 直接启动 `rknn3_transfer_proxy` 完成跑后健康检查命中 `0x15ad8318e64ce586`。
