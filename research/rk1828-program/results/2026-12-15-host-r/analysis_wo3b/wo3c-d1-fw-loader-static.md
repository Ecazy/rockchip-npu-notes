<!-- claims-header -->

# WO-3c 阶段 B 固件分支核查与阶段 D1 固件装载流程离线静态分析

对应结论台账条目：`C-1870`（关联前序条目 `C-1856`、`C-1863`、`C-1868`、`C-1869`）。本阶段全部为纯离线只读分析与门禁测试，零次触卡、零次断电。

## 1. 无驻留代理时 `type = 3` 传 `other_vid = 0` 的固件指令级证明（消解响应不确定项 2.1）

反汇编 `/lib/firmware/rknn3_rk1820.img` 内 `subsoc_os`（文件偏移 `0x231ed`，装载基址 `0x540080000`）证实：

1. **`NNService` 控制消息分发（`0x5401beb76`）**：
   - `cmd = 1`（`MSG_INIT_SRV_SERVER`，`0x5401bebb0`）：在 `0x5401bebb6: lbu s3, 8(s0)` 读取 `target_vid`（无符号字节 `0..7`），在 `0x5401bebbc: sw s3, 0xc8(a5)` 更新 `nn_service->task_id = target_vid`，在 `0x5401bebc2: jal 0x5401d03c2` 同步 `TransferServer->task_id = target_vid`。若 `recvThread` 尚未创建（`+0xa8 == 0`）则调 `0x5401be9a6` 创建并启动线程，否则调 `0x540155450` 保持线程唤醒态，对 `target_vid = 0` 不报错、不销毁线程。
   - `cmd = 2`（`MSG_DEINIT_SRV_SERVER`，`0x5401bec16`）：若 `payload[8] == nn_service->task_id`，调 `0x5401bea22` 删除 `TransferServer`、销毁工作线程池并调 `rt_thread_delete`（`0x5401bea42`）彻底杀死 `recvThread`。此即硬规则第 5 条必须在客户端代码中硬拦截 `cmd = 2` 的固件根因（已在 `tools/rk1828_host_client.py` 的 `validate_ctrl_msg` 中强制抛出 `PermissionError` 并由 `tests/test_device_gate.py` 单测覆盖）。
2. **`recvThread` 在 `task_id = 0` 下的安全空转（`0x5401c8186 -> 0x54008c8a0`）**：
   - `recvThread` 每轮以 `a0 = nn_service->task_id`、`a1 = 1` 调用 `cc_cmp_pcie_get_recv_buf`（`0x54008a940 -> 0x54008c8a0`）。
   - `0x54008c8c4: bltu a5(7), a0` 允许 `task_id = 0..7`；当 `task_id = 0` 时，槽 `0`（`BAR0 + 0x59000`）从未建连，`0x54008c918: lw a5, 0x129(s4)` 读出 `n_recv_bufs == 0`，在 `0x54008c924: beqz a5` 立即释锁返回 `NULL`。
   - `recvThread` 在 `0x5401c81aa: beqz a0, 0x5401c83f8` 进入 `1 ms` 休眠循环，完全脱离正在执行 `cc_cmp_pcie_task_destroy(1)` 的 `vid = 1`（`BAR0 + 0x5a000`）；待下一进程建连并发来 `type = 3 <2, 1, 1>` 后即无损切回 `vid = 1`。

## 2. 固件镜像格式与启动脚本调用链（D1）

### 2.1 启动脚本与工具链形态

- `/usr/bin/rknn3_startup`（符号链接至 `/usr/lib/rknn3-rk182x/rknn3_startup`）为 POSIX shell 脚本：定位固件镜像 `/lib/firmware/rknn3_rk1820.img`，先执行 `pcie_upgrade_tool ld` 枚举 `Addr=0000:02:00.0`，再执行：
  ```bash
  /usr/bin/pcie_upgrade_tool -s 0000:02:00.0 uf /lib/firmware/rknn3_rk1820.img -reset
  ```
- `/usr/bin/pcie_upgrade_tool` 为 `x86-64` 静态链接且**保留完整符号表（not stripped）**的 ELF 可执行文件，`uf` 子命令对应函数 `download_emmc_firmware`（`0x408eb8`）。

### 2.2 `/lib/firmware/rknn3_rk1820.img` 精确分层布局

镜像总长 `3,205,649 B`（`0x30ea11 B`），SHA256 为 `fb911b6d9c33f8fbe74600ab66a28a8fb1e34ef924787cb080273b30fb9da7e5`：

| 层级与名称 | 文件偏移 | 字节长度 | 内容与用途 |
|---|---|---|---|
| 外层 `RKFW` 头 | `0x000000` | `0x66`（`102 B`） | 魔数 `RKFW`，指明 `boot` 段与 `RKAF` 固件包偏移长度 |
| 一级引导 `LDR` | `0x000066` | `0x21987`（`137,607 B`） | 魔数 `LDR `，含 `471`（DDR 初始化）与 `472`（PCIe MiniLoader，内置 `RAMDiskInit` 与 `MemBoot`，末尾带 `CRC32`） |
| 二级包头 `RKAF` | `0x0219ed` | `0x2ed000`（`3,067,904 B`） | 魔数 `RKAF`，机型 `RK1820`，包含 4 个分区项 |
| `item[0]` `parameter` | `0x0221ed`（包内 `+0x800`） | `0x1f8`（`504 B`） | GPT 分区表定义：`loader` `@0x0`、`subsoc_os` `@0x2000`、`node2_os` `@0x6000`、`node4_os` `@0xa000`（扇区单位 `512 B`） |
| `item[1]` `subsoc_os` | `0x0229ed`（包内 `+0x1000`） | `0x231c20`（`2,300,960 B`） | 主控核 RT-Thread 固件（`RKNS` 头 `0x800 B` + `0x231400 B` 载荷 + 签名尾，运行基址 `0x540080000`） |
| `item[2]` `node2_os` | `0x2549ed`（包内 `+0x233000`） | `0x9a820`（`632,864 B`） | 节点 2 RT-Thread 固件 |
| `item[3]` `node4_os` | `0x2ef9ed`（包内 `+0x2ce000`） | `0x1ea20`（`125,472 B`） | 节点 4 RT-Thread 固件 |
| 外层校验尾 | `0x30e9ed` | `0x24`（`36 B`） | `RKAF` 尾 `4 B` + `RKFW` 32 字节 MD5 摘要 |

## 3. 纯 RAM 两阶段固件下载与启动握手协议（无板载非易失写入）

结合 `pcie_upgrade_tool` 反汇编、`LDR` 字符串表（`RAMDiskInit`、`MemBoot`、`ram boot...`）与冷启动 `journalctl -u rknn3.service -b` 实测日志，RK1828 板卡每次冷启动均回到芯片 MaskROM，**全程仅在卡上 SRAM 与 DDR 的 `RAMDisk` 中完成装载与引导，不触碰任何非易失存储**：

1. **上电初始态（MaskROM 态）**：
   - `BAR0`（`4 MiB`）映射卡侧 SRAM `0x1040000000`（`bar0_reserved = 0`），请求邮箱默认位于 **`BAR0 + 0x7ffc0`**（`[0x5291f0] = 0x7ffc0`）。
   - `get_device_boot_state`（`0x403519`）读取 `*(u32*)(BAR0 + 0x7ffc0)`：低 16 位为 `0x0000` 或 `0x5045`（`"EP"`）判定为 MaskROM（`state = 1`）；低 16 位为 `0x4c42`（`"BL"`）判定为 MiniLoader（`state = 2`）。
2. **阶段一：经 `BAR0` MMIO 下载 `471` 与 `472` 并切入 MiniLoader**：
   - 经 `cc_cmp_pcie_set_fw_info`（`0x41153c`，`memcpy_toio`）依次将 `LDR` 中的 `471` 数据项与 `472` 数据项写入 `BAR0 + 0x0`（若 `ELBI` 报告了非零数据段偏移则写该偏移）。
   - 每写完一项，调 `fill_up_pcie_ep_request`（`0x403b24`）构造 `64 B` 请求块（`+0x00 = u16 0x4b52` `"RK"`，`+0x0c = addr_lo`，`+0x10 = size`，`+0x14 = addr_hi`，`+0x1e = u16 cmd` 分别为 `0x0471` 与 `0x0472`）写入 `BAR0 + 0x7ffc0`，并轮询 `BAR0 + 0x7ffdc`（`+0x1c` 状态字：`bit 0 == 1` 且高 29 位为 `0` 表示完成）。
   - `0x0472` 完成后，轮询 `BAR0 + 0x7ffc0` 直至读出 **`0x00004c42`（`"BL"`）**，表明 `472` MiniLoader 已接管并在 DDR 中完成 `RAMDiskInit`。
3. **阶段二：重初始化 DMA 缓冲并经 `PCIE_EP_DMA_XFER_BLOCK` 写入 DDR RAMDisk**：
   - 关闭并重开 `/dev/pcie-rkep-0000:02:00.0`，分配一致性 DMA 缓冲（`PCIE_EP_CONTINUOUS_BUFFER_ALLOC`）。
   - 以 `"BL"`（`+0x00 = 0x4c42`）请求字写入 `BAR0 + 0x7ffc0` 依次握手：
     - `cmd = 0xffa9`：从 `BAR0 + 0x7ffa0..0x7ffa8` 读取传输因子与卡侧 DDR 暂存物理地址（期望 ACK 标签 `0xffa9`）；
     - `cmd = 0xffa4` / `0xffa8`：查询虚拟块设备扇区总数与存储类型；
     - 对 RC4 编码后的 `idb`（LBA `0x40`）、由 `parameter` 生成的主备 GPT（LBA `0x0` 共 `0x22` 扇区，末尾 `total - 0x21` 共 `0x21` 扇区）、`subsoc_os`（LBA `0x2000`）、`node2_os`（LBA `0x6000`）与 `node4_os`（LBA `0xa000`）：每次先调 `cc_cmp_pcie_boot_download_firmware`（`0x4141d0` -> `PCIE_DMA_CACHE_FLUSH` + `PCIE_EP_DMA_XFER_BLOCK` 写往卡侧 DDR 暂存地址），再向 `BAR0 + 0x7ffc0` 发 `cmd = 0xffa5`（`+0x0c/+0x14 = start_lba`，`+0x10 = n_sectors`）并轮询 `BAR0 + 0x7ffdc` 完成位。
4. **阶段三：触发 RAM 启动与就绪判据**：
   - 向 `BAR0 + 0x7ffc0` 发送 `"BL"` 请求 `cmd = 0xffff`（`size = 0, addr = 0`），轮询 `BAR0 + 0x7ffdc` 返回成功后关闭 `fd`（总耗时约 `283 ms`）。
   - MiniLoader 执行 `MemBoot` 拉起 `subsoc_os`、`node2_os` 与 `node4_os`；`subsoc_os` 重配 EP Inbound ATU 将 `BAR0` 切至 `0x1200058000`、`BAR2` 切至 `0x1200000000`，并在 **`BAR0 + 0x58000`** 写入 `obj_info`（`magic = 0x524b4550`、`version = 2`、`devmode.mode = 4`、`devmode.submode = 0x20` `RKEP_SMODE_APPRDY`），同时在 **`BAR2 + 0x40014`** 初始化 `ulog` 环形日志（魔数 `0x52424248`）。

## 4. 关键预防性发现：厂商 `pcie_upgrade_tool` 在固件已运行态下的非幂等越界缺陷

反汇编 `cc_cmp_pcie_boot_init`（`0x410b2c`）、`get_device_boot_state`（`0x403597`）与 `cc_cmp_pcie_set_fw_info`（`0x411552`）发现厂商工具存在一处严重非幂等缺陷：

- 当 `subsoc_os` 已经运行时，`BAR0 + 0x58000` 报告 `bar0_reserved = 0x58000`（保存在 `handle->bar0_reserved` 即 `[rbx + 0x58]`），同时因 RK1828 存在 `BAR4`（`[rbx + 0x28] != 0`），`cc_cmp_pcie_boot_init` 置 `[rbx + 0x4ec0] = 1` 并**跳过了 `0x410cd0` 的 `0x524b4550` 模式检查**。
- 随后 `get_device_boot_state` 读取 `*(u32*)(bar0_va + 0x7ffc0 - 0x58000)`（即 `BAR0 + 0x27fc0`），在 `subsoc_os` 运行态下读到 `0x00000000`，被 `0x403597: and edx, 0xffff; sete bpl` **误判为 MaskROM 态（`state = 1`）**。
- 紧接着 `cc_cmp_pcie_set_fw_info` 计算写入目标地址 `bar0_va + 0 - 0x58000`，发生无符号/指针下溢，越界写入紧邻 `bar0_va` 下方的映射区（如 `BAR1` 对应的卡侧活动 DDR `0x1200110000`）并向 `BAR0 + 0x27fc0` 写入 `64 B` `"RK"` 请求块。

**工程对策**：
1. 在 C 阶段跑后恢复厂商代理做健康检查（C3）时，由于同一 boot 内固件已处于运行态，不能盲目触发 `ExecStartPre=-rknn3_startup` 对活卡重复执行 `pcie_upgrade_tool uf`；应直接拉起与 `rknn3.service` 相同环境变量的 `/usr/bin/rknn3_transfer_proxy` 完成 C3 厂商健康检查，并执行 `systemctl enable rknn3.service` 恢复下次冷启动自启（或配合开机前 `ConditionPathExists` / 先检查 `BAR0 + 0x58000 == 0x524b4550`）。
2. 在 D3 实现我方 `tools/rk1828_fw_loader.py` 时，入口第一步先只读检查 `BAR0 + 0x58000`：若已满足 `magic == 0x524b4550` 且 `submode == 0x20`，立即幂等返回成功，绝不向已运行固件写入任何字节。
