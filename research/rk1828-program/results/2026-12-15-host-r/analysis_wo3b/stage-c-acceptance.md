# WO-3 阶段 C 独立主机客户端验收报告（C1—C3）

## 1. 概述与验收结论

依据 `specs/host-runtime-protocol.md`（阶段 M3 唯一协议规范，见 C-1868），本阶段从零实现不依赖任何回放录制文件的独立最小主机客户端 `tools/rk1828_host_client.py` 与离线单元测试 `tests/test_host_client.py`，并在设备锁保护下完成阶段 C 全部硬件验收（见 C-1869）：

- **C1（独立最小客户端与离线单测）**：`tools/rk1828_host_client.py` 仅依赖 Python 标准库与 `/dev/pcie-rkep-0000:02:00.0`，实现设备打开、动态 `vid` 申请、ELBI `0xe10 + 0xe20` 配置空间门铃握手、容器拆解与装载、张量属性动态解析、输入下发、NPU 执行、输出回读及硬件同步销毁屏障；`make test PATTERN="test_host_client.py"` 共 9 项离线测试全部通过。
- **C2（G1、G2 与 G3 逐字节验收）**：在完整验收窗口 `results/2026-12-16-wo3-stage-c-v4/` 中，G2（厂商 MobileNet 基线容器）输出 `1,024 B` 命中 `0x15ad8318e64ce586`（SHA256 `fc474f327f094446e5137e2a603498802e8b9ae8c74436048b3fa241035693e7`）；G3（自建容器 `s0.rknn` + `W1.weight`）在 `X1.bin` 与 `X2.bin` 两组不同输入下输出均为 `36,864 B`，与厂商运行时参考输出逐字节全等，且两组输出互不相同。
- **C3（20 次连续运行、零残留与跑后厂商健康）**：连续启动 20 个全新独立进程（10 次 MobileNet、5 次 S0/`X1.bin`、5 次 S0/`X2.bin`）完成全生命周期运行，20/20 次结果逐字节精确，全程稳定复用 `vid = 2`，`err_event` 32 字节全 `0`；释放后非代理句柄数为 `0`、`BAR0 + 0x5b000 == 0`、`BAR0 + 0x5b001 == 0`；跑后厂商 `rknn3_model_test` 健康检查一次通过（`0x15ad8318e64ce586`）。

至此，工作单 WO-3（含续单 WO-3b）定义的 G1、G2、G3、阶段 M 与阶段 C 全部完成。含前序阶段在内，WO-3b 与阶段 M、阶段 C 全程累计使用整机断电 7 次（T0 释放旧 `HOLD` 1 次、`t4-1` 1 次、`t4-2` 跑后释放 `HOLD` 1 次、`m1-batch-1` 1 次、阶段 C 调试 `session_id` 固件约束 2 次，连同更早遗留计数合计 7 次；最终 `v3` 与 `v4` 连续 46 次独立会话零断电通过）。

## 2. 客户端架构与离线单元测试（C1）

### 2.1 四层协议独立实现

`tools/rk1828_host_client.py` 按 `specs/host-runtime-protocol.md` 的四层边界组织代码，不读取任何 `cold-*`、`steady-*` 或 `t4-2` 录制产物：

1. **驱动与物理资源层（`RkepTransport.open`）**：仅映射 `BAR0`（`4 MiB`），动态申请空闲 `vid`（驻留 `rknn3.service` 占 `vid = 1` 时自动获配 `vid = 2`），仅分配 `1` 发 + `2` 收共 `3` 块 `256 KiB` 一致性 DMA 环槽。
2. **控制消息与销毁屏障层（`_send_ctrl_msg`、`RkepTransport.close`）**：每次写 `msg_base + 0x0c = 1` 后严格执行配置空间 `0xe10` 抢锁与 `0xe20` 置位，再调 `PCIE_EP_RAISE_IRQ_USER(0)`；释放时先以 `type = 3` 将 `NNService` 切回驻留通道 `1`（或 `0`），再发 `type = 2` 并等待固件 `0x54008c6d2` 将 `ring_base + 0x01` 清零后才释放主机 DMA 页，同时保留屏障失败时的 `HOLD` 兜底。
3. **帧分片与会话层（`build_send_chunks`、`Rk1828HostClient`）**：构造 `256 B` 外层 `SEND` 帧头与 `128 B` 内层 RPC 信封，支持大于 `0x3ff00 B` 载荷的 `256 KiB` 多槽裸分片与多槽回包拼装；按回显 `session_id`、卡侧全局单调 `+1` 的 `msg_id`、回显 `rpc_seq`、`rep_op == req_op + 1` 与 `ctx_handle` 五项判据校验每次回包。
4. **容器装载与输入预处理层（`load_model`、`prepare_input_tensor_bytes`）**：直接解析 `.rknn`（按 `NNRV` 魔数切分 `RKNX` 图描述头与命令流）与 `.weight`（`RKNX-W`）；严格按 `0x06 -> 0x08 -> 0x11(cmd=0) -> 0x11(cmd=4) -> 0x24 -> 0x0a` 顺序初始化模型，解析 `#pragma pack(1)`（步长 `0x200`）张量属性表；对 `.npy` 四维 `UINT8` 输入与 `NHWC` 模型自动执行与 `rknn3_model_test.cpp:493` 一致的 `(0, 2, 3, 1)` 转置，对 `.bin` 原始输入支持 `--input-fill`（如 S0 的 `0xa5`）对齐填充。

### 2.2 离线单元测试覆盖

`tests/test_host_client.py` 提供 9 项纯离线单元测试（无设备访问），覆盖：

- `next_unique_session_id()` 的 31 位有符号正整数区间（`0x10000000`～`0x7fffffff`）、互异性以及对 `>= 0x80000000` 负值的 `ValueError` 拦截。
- 厂商自定义种子 `0x14650fb0739d0383` 的 64 位 FNV-1a 校验函数。
- MobileNet 与自建 `s0.rknn` 容器切分、`.npy` 四维 `NCHW -> NHWC` 转置与 `.bin` `0xa5` 尾部填充。
- `MSG_IOCTL(cmd=0x00)` 与 `cmd=0x04` 固件真实回包字节解析、各 RPC 请求体逐字节构造、`2 MiB` 权重 9 分片切分，以及 `FakeTransport` 下 `cmd=0x00` 必先于 `cmd=0x04` 的调用序断言。

## 3. 演进过程中的两次 C3 诊断与固件根因

在最终窗口通过前，阶段 C3 连续运行测试曾暴露两条仅在快速多进程生命周期下才会触发的固件 `session_id`（`client_id`）约束；两次均严格遵守硬规则停机断电并先在离线反汇编中定位到单条指令：

1. **`MSG_FINISH` 的 `500 ms` 延迟销毁竞争（`2026-12-16-wo3-stage-c`，第 6 次断电）**：初版客户端默认复用固定 `session_id = 0x524b0001`。当单次子进程耗时约 `90 ms`～`120 ms` 时，前 4 次运行（G2、G3 `X1`、G3 `X2`、C3 `run_00`、`run_01`）全部通过，至累计约 `537 ms` 的 `run_02` 在 `MSG_NETWORK_INIT` 超时。反汇编固件 `subsoc_os` 证实：工作线程 `0x5401c651c` 收到 `SEND(total_len = 0)`（`MSG_FINISH`）后，在 `0x5401c9cd6` 调用 `rt_thread_mdelay(500)` 休眠 `500 ms`，醒来后在 `0x5401c9ce0`～`0x5401c9cec` 按 `session_id` 查找活动会话表并强制销毁匹配的 `rknn3_context`，恰好误杀了 `500 ms` 后复用同一 `session_id` 的新进程上下文。
2. **`TransferServer::send` 的有符号正 `int32` 检查（`2026-12-16-wo3-stage-c-v2`，第 7 次断电）**：首次为 `next_unique_session_id()` 引入高位置位时使用了 `0x80000000 | ...`，导致首条 `MSG_CONTEXT_INIT` 无回包且跑后厂商健康超时。反汇编 `TransferServer::send`（`0x5401cfff6`）证实：`0x5401d0026: lw s4, 0(s1)` 将 `session_id` 作为有符号 32 位整数加载，`0x5401d0042: bltz s4, 0x1ac` 对最高位为 `1`（`< 0`）的 `session_id` 直接打印参数无效并丢弃回包；而此时 `MSG_CONTEXT_INIT` 已在卡侧创建了 `rknn3_context`，主机因未收到 `ctx_handle` 无法发送 `MSG_DEINIT`，留下孤立上下文阻塞后续运行。
3. **一次性根治与验证**：将 `next_unique_session_id()` 固定在非负 31 位区间 `0x10000000`～`0x1fffffff`（融合 12 位 `pid`、8 位毫秒滴答与 8 位进程内序号），并在 `validate_session_id()` 中离线拒绝任何不在 `0`～`0x7fffffff` 的输入。第 7 次断电恢复健康基线（`c3-reboot7-post-health`）后，脚本 `v3`（仅因审计函数只读 `mmap` 的 `ctypes.from_buffer` 写权限异常在 20/20 运行全部通过后退出）与修复审计映射权限后的 `v4` 连续完成 **46 次**独立会话，零超时、零断电。

## 4. 硬件验收数据汇总（C2 与 C3）

正式验收归档位于 `results/2026-12-16-wo3-stage-c-v4/stage_c_summary.json`（全程由 `tools/rk1828_device_lock.py` 持锁执行）：

| 验收环节 | 工作负载与判据 | 实测指标与校验摘要 | 结果 |
|---|---|---|---|
| 跑前健康基线 | 厂商 `rknn3_model_test` MobileNet | `exit_code = 0`，耗时 `1.067 s`，checksum `0x15ad8318e64ce586` | **PASS** |
| **G1** 会话与新鲜回包 | 动态 `vid`、`session_id`、单调 `msg_id`、`rpc_seq` | 23 次独立会话均获配 `vid = 2`，回包 `msg_id` 从 `460` 严格单调递增至 `847` | **PASS** |
| **G2** 厂商基线容器 | `mobilenet_v2_v120.rknn` + `.weight` + 固定 `.npy` | `1,024 B`，checksum `0x15ad8318e64ce586`，SHA256 `fc474f32...93e7`，耗时 `119.01 ms` | **PASS** |
| **G3** 自建容器输入 1 | `s0.rknn` + `W1.weight` + `X1.bin`（`fill=0xa5`） | `36,864 B`，与厂商 `pos_X1_r1/output-0.bin` 逐字节相等（SHA256 `cecabe2c...ea58`），`89.19 ms` | **PASS** |
| **G3** 自建容器输入 2 | `s0.rknn` + `W1.weight` + `X2.bin`（`fill=0xa5`） | `36,864 B`，与厂商 `pos_X2_r1/output-0.bin` 逐字节相等（SHA256 `44859b4f...13e4`），且 `X1 != X2`，`87.95 ms` | **PASS** |
| **C3** 连续 20 次运行 | 10 次 MobileNet + 5 次 S0/`X1` + 5 次 S0/`X2` | `20/20` 逐字节精确；`vid` 恒为 `2`；卡侧 `ctx_handle` 稳定复用 `0x5409a4f60`（零内存泄漏）；单次 `86.47 ms`～`121.21 ms` | **PASS** |
| **C3** 残留资源审计 | `/proc/*/fd`、`BAR0 + 0x5b000..1`、`err_event` | `non_proxy_holders = []`，`task2_init = 0`，`task2_ack = 0`，`err_event` 32 字节全 `0` | **PASS** |
| **C3** 跑后健康基线 | 厂商 `rknn3_model_test` MobileNet | `exit_code = 0`，耗时 `1.125 s`，checksum `0x15ad8318e64ce586` | **PASS** |
