# WO-3a 20:02 复审勘误与离线语义分析 — `obj_info.err_event`

日期：2026-12-15。范围：仅离线分析，未执行任何设备操作，也未改变当前 `d4-3` HOLD 状态或设备锁。输入为运行固件 `/lib/firmware/rknn3_rk1820.img`（sha256 `fb911b6d9c33f8fbe74600ab66a28a8fb1e34ef924787cb080273b30fb9da7e5`，`subsoc_os` payload sha256 `cd05dcf881cc69aef48e27cd39b4e68c067c27a142ab8e831171195392f55963`）、厂商主机库 `/usr/lib/librknnsmi.so` 与既有 D1/D2/D4 快照。

## 1. 撤回此前误判与偏移校正

### 1.1 撤回内容

D4-1/2/3 报告以及 D2.md §8 把 `0x58045`、`0x58047` 的 pre→50 ms→3 s 变化称为“固件动态计数/时序字节，不是动作差异字段”。该判断撤回。两字节都在 `struct pcie_ep_obj_info` 的 `err_event[0x20]` 字段内；厂商成功运行 D1 的三时点始终全 0，我们 4 次失败运行（D2、D4-1、D4-2、D4-3）都出现非零，且由同一套固件错误事件读取与回写路径产生（见 §2～§4）。D2.md §2 把它仅记为时点读数的表述不完整，后续以本报告为准。

### 1.2 结构偏移校正

`research/rk182x-re/refs/rk182x-board-v1.1.0/x86/usr/src/pcie-rkep-3.3.1/rk-pcie-ep.h` 中 `struct pcie_ep_obj_info` 的字段偏移为：

| 字段 | 偏移（十进制） | 偏移（十六进制） |
|---|---:|---:|
| `magic` | 0 | `0x00` |
| `version` | 4 | `0x04` |
| `devmode` | 8 | `0x08` |
| `msi_data[8]` | 12 | `0x0c` |
| `err_event[0x20]` | **44** | **`0x2c`** |
| `rsvd0[4]` | 76 | `0x4c` |
| `ep_bar0_phy_addr` | 80 | `0x50` |

因此，BAR0 页 `0x58000`（`obj_info` 基址）中的 `err_event` 区间是 `0x5802c..0x5804b`。此前评审提到的“起始偏移 0x44”是十进制 44 误写成十六进制；厂商主机库也直接使用 `0x2c` 验证了这一点：`cc_cmp_pcie_get_ep_err_event_count_for_user`（`/usr/lib/librknnsmi.so` `0x1f49e`）执行 `add rsi, 0x2c`，从 `[ctx+0x10]+0x2c` 复制 `0x1c` 字节（`0x1f4bf..0x1f4cc`）。

所以 `0x58044..0x58063` 这个范围并不全是 `err_event`：`0x58044..0x5804b` 是 `err_event` 的尾部，`0x5804c..0x58063` 属于 `rsvd0` 和 `ep_bar0_phy_addr`。本报告观测到的两个非零字节仍为：

- `0x58045`：`err_event[0x19]`（index 25）；
- `0x58047`：`err_event[0x1b]`（index 27）。

### 1.3 三时点快照精确值

以下仅列非零字节，其余 `err_event[0..31]` 全 0：

| 运行 | `pre_raise` | `raise_plus_50ms` | `raise_plus_3s` |
|---|---|---|---|
| D1（`d1-2`，厂商成功） | 全 0 | 全 0 | 全 0 |
| D2（`d2-1`，失败） | 全 0 | 全 0 | `[0x19]=0x04`、`[0x1b]=0x1d`（29） |
| D4-1（`d4-1`，失败） | 全 0 | `[0x19]=0x02` | `[0x19]=0x04`、`[0x1b]=0x1e`（30） |
| D4-2（`d4-2`，失败） | 全 0 | `[0x19]=0x02` | `[0x19]=0x04`、`[0x1b]=0x1e`（30） |
| D4-3（`d4-3`，失败） | 全 0 | `[0x19]=0x02` | `[0x19]=0x04`、`[0x1b]=0x1e`（30） |

三时点中 `err_event[0x1a]`（`0x58046`）始终为 `0x00`。另 `0x58208` 的 `0→2` 不在 `err_event` 内，它是 `obj_info.irq_type_ep`（结构偏移 `0x208`），由主机内核驱动在 `RAISE_IRQ_USER` ioctl 中写成 `OBJ_IRQ_USER=2`，不属于本报告对象。

## 2. 厂商主机库对 `err_event` 的解读

`/usr/lib/librknnsmi.so`（BuildID `713c017e6952e0d0849044c449c2a43464a45f82`）中的相关符号与路径：

1. `cc_cmp_pcie_get_ep_err_event_count_for_user`（`0x1f49e`）：检查 `ctx`、输出指针、`[ctx+0x4eb4]` 非 0 后，以 `cc_memcpy_fromio(out, [ctx+0x10]+0x2c, 0x1c)` 读取 `obj_info.err_event` 的 28 字节；它只负责搬运，不解释字段含义。
2. `cc_core_pcie_get_err_event`（`0x2837d`）调用 `cc_core_pcie_config_get_err_event`；在 `/usr/lib/librknnsmi.so` 中后者（`0x27901`）是返回 0 的平台桩，日志文本为 `%s not support`（`.rodata` `0x34c17`）。主机侧真正解释这 28 字节的是 `pcie_get_ep_err_even_count`（`0xdeb0`）：它经 `rk_pcie_get_ep_err_event_count`（`0x1b3d2`）取得缓冲，再把结果按 27 个 8 位字段打印。
3. `rknnsmi_get_pcie_err_event_count`（`0x133a0`）→ `rk_pcie_get_ep_err_event_count` 是同一条用户路径。
4. `pcie_get_ep_err_even_count` 的格式串位于 `.rodata` `0x2dcf8` 起，字段顺序为：
   `ebuf_overflow`、`ebuf_under_run`、`decode_error`、`running_disparity_error`、`skp_os_parity_error`、`sync_header_error`、`ctl_skp_os_parity_error`、`detect_ei_infer`、`receiver_error`、`rx_recovery_request`、`n_fts_timeout`、`framing_error`、`deskew_error`、`bad_tlp`、`lrc_error`、`bad_dllp`、`replay_number_rollover`、`replay_timeout`、`rx_nak_dllp`、`tx_nak_dllp`、`retry_tlp`、`fc_timeout`、`poisoned_tlp`、`ecr_error`、`unsupported_request`、`completer_abort`、`completion_timeout`。
5. 实际取字节指令顺序为 `[rbx+0x1b]`、`[rbx]`、`[rbx+0x19]`…`[rbx+0x03]`、`[rbx+0x02]`、`[rbx+0x01]`。也就是说，它读取 `bytes[0x00..0x19]` 共 26 个字段，再跳过 `bytes[0x1a]`，把 `bytes[0x1b]` 当作第 27 个字段 `completion_timeout`。

按该映射，`err_event[0x19]` 是 `completer_abort`；`err_event[0x1b]` 被主机库打印为 `completion_timeout`。但固件侧实际写入位置与主机库读取位置存在 1 字节错位（见 §3），需要以固件写入位置为准。

## 3. 固件镜像中写 `obj_info.err_event` 的代码路径

固件链接基址按 D0 核对为 `0x540080000`；下文给出 payload 文件偏移（VA = `0x540080000` + 偏移）。反汇编使用厂商工具链 `llvm-objdump`（LLVM 23.1.0，`--triple=riscv64 --mattr=+m,+a,+f,+c,+v,+zicsr,+b`）。

### 3.1 共享读取函数 `cc_core_pcie_config_get_err_event`

函数入口：文件偏移 `0xe6a0`，VA `0x54008e6a0`。其薄包装在文件偏移 `0xe0f0`（VA `0x54008e0f0`），通过 `ld a5, 0x70(a0); ld a0, 0(a5); jalr` 把上下文首字段传给 `0xe6a0`。

`0xe6a0` 的步骤如下：

1. 取表首地址 `0x54029b2b8`（payload 偏移 `0x21b2b8`），结束地址为 `+0x1b0`，步长 `0x10`，共 **27 项**（`0xe6c6..0xe6ea`）。
2. 每项为 `{char *label; u32 selector;}`。实测表项尾部如下；完整 27 项与 §2 字段顺序一一对应：

| 表项序号 | selector | label |
|---:|---|---|
| 0 | `0x0` | `EBUF Overflow: ` |
| 1 | `0x10000` | `EBUF Under-run: ` |
| 25 | `0x3040000` | `Completer Abort: ` |
| 26 | `0x3050000` | `Completion Timeout: ` |

3. 循环体 `0xe700..0xe738` 使用两个 Zba 指令计算寄存器地址：`add.uw a1, s0, a1`（`0xe70a`）和 `add.uw a0, a5, a0`（`0xe718`）。它把 selector 通过 `0x126d0`（`sw a0, 0(a1)`）写到控制/索引地址，再从数据寄存器 `+0xc` 处通过 `0x126f0`（`lw a0, 0(a0)`）读出 32 位计数值；随后 `zext.b a5, a0`（`0xe71e`，即 `andi 0xff`）并 `sb a5, 0(s8)`（`0xe722`）顺序写到输出缓冲。
4. 输出指针每次 +1（`0xe730`），因此本函数写入的是 **27 个字节，偏移 `0x00..0x1a`**，不是在 `0x1b` 放 `completion_timeout`。任一字节非零时把返回值 `s6` 置 1（`0xe72c`），并仅当第三个参数 `a2!=0` 时用 `"%s 0x%x"` 打印 label 与值（`0xe740..0xe75c`）；全零时返回 0。
5. 其全部 27 项定义与固件 shell 命令 `ep_err_event`（文件偏移 `0x19480`）show 路径打印的 `EBUF Overflow: `、`Completer Abort: `、`Completion Timeout: ` 等名称一致，说明这些是 PCIe 控制器的硬件错误事件计数器。

### 3.2 启动初始化写路径（writer A）

调用链：

- 板级初始化函数 `rt_hw_chips_connect_init`（入口 payload 偏移 `0x13280`，调用点在 `0x132b6`）调用包装 `0xa880`，参数为 7；
- `0xa880` 调用 `cc_cmp_pcie_device_init`（入口 `0xb210`）；
- `0xb264` 调用 `cc_core_pcie_dev_init`（入口 `0x114c0`）；
- `0x1168c` 调用 `cc_core_pcie_dma_init`（入口 `0x10340`）；
- `cc_core_pcie_dma_init` 在 `0x106fa` 调用包装 `0xe0f0`：设置 `a0=ctx(0x5402a6748)`、`a1=[ctx+0x70]->+0x38 + 0x2c`、`a2=1`。`[ctx+0x70]->+0x38` 在 `0x1045a` 由 `[ctx+8]` 写入。
- `[ctx+8]` 是 `obj_info` 基址。`cc_core_pcie_dev_init` 在 `0x1163e` 保存资源映射返回值，随后 `0x11644` 装入 `0x58000`，`0x1165c` 执行 `add.uw a4, a4, a0`，`0x11660` 把 `base + 0x58000` 写回 `ctx+8`；同一函数还在 `0x11650` 把 `0x58000` 写到 `ctx+0x58`。
- 身份核对：`cc_core_pcie_dma_init` 在 `0x104bc` 对 `[dma+0x38]+0x304` 写入 `0x30300`，主机快照读 `0x58304=0x30300`；`cc_cmp_pcie_device_init` 在 `0xb4cc` 对 `[ctx+0x4698]+8` 写入 `0x00200004`，快照读 `0x58008=04 00 20 00`。

因此，启动阶段 `cc_core_pcie_config_get_err_event` 用 `a2=1` 把 27 个硬件计数低字节写到 `obj_info.err_event[0x00..0x1a]`。此时若硬件计数全 0，则 `err_event` 保持全 0；D1/D2/D4 的 `pre_raise` 快照均为全 0，与此一致。

另外，`cc_cmp_pcie_device_init` 在 `0xb400` 读取 `[ctx+8]`（`obj_info` 基址），在 `0xb412` 把它写入 `[ctx+0x4698]`；在 `0xb4ce` 把初始化标志 `[ctx+0x46d8]` 置 1。这两个字段分别是后续消息线程取 `obj_info` 指针与判断是否初始化的来源。

### 3.3 消息轮询/超时路径回写（writer B）

固件启动时 `rt_hw_chips_connect_init`（`0x13280`）创建名为 `"cc_msg"` 的线程（`0x1331a..0x1333c`，入口函数文件偏移 `0x13440`）。该线程主循环在 `0x13506..0x13514`：

- 先以信号量参数调用 `0xd4760`；
- 然后 `a0=msgbuf`、`a1=0x64`（100），经包装 `0xaa30` 调用 `cc_cmp_pcie_get_msg_for_bus`（入口文件偏移 `0xd3b0`，VA `0x54008d3b0`）。

`cc_cmp_pcie_get_msg_for_bus` 的关键分支在 `0xd3b0..0xd5bc`：

1. `0xd3b6` 取上下文本体 `ctx=0x5402a6748`，检查 `[ctx+0x46d8]`；未初始化时打印 `"please initialize the device first."` 并返回 `-0x42`。
2. `0xd3da` 调用 `0xdee0(ctx)`。该函数扫描 8 组、每组 32 位标志，返回第一个置位位对应的编号；没有置位时返回 `-6`（`0xdf38..0xdf46`）。
3. 若 `0xdee0` 返回 `-6`，执行 `0xd440`：把 `s4`（即调用者传入的 `0x64`）与原参数组成 12 字节结构，调用 `0xe040`（通过 `0x70(ctx)` 的 `+0x10` 回调最终调用 `0x12050`）。
4. 若 `0xe040` 返回非 0，跳到 `0xd4c4`：
   - `0xd4c4..0xd4d6` 调用包装 `0xe0f0`，`a0=s1=ctx`（`-6` 路径未经过正常 id 分支的 `0xd406 addi s1, s1, 0x7ff`，`s3` 仍为 `ctx+0x4000`）、`a1=sp+0x20`（输出缓冲）、`a2=0`；
   - `0xd4da..0xd4e8` 把 28 字节（`a2=0x1c`）从 `sp+0x20` 复制到 `sp`；
   - `0xd4d2` 重新装入 `s1 = [ctx+0x4000+0x698] = [ctx+0x4698] = obj_info`（即 `0xb412` 保存的指针）；
   - `0xd4ea` 判断前一次 reader 返回值 `s0`：若 `s0==0` 直接走 `0xd4ec` 返回 `-8`，不写 `obj_info`；若 `s0!=0` 跳到 `0xd594`；
   - `0xd594..0xd5a4` 把 28 字节复制到 `s1+0x2c`，即 `obj_info+0x2c`（`memcpy` 目标为 `0x11d00`，长度 `0x1c`）；
   - `0xd5a6..0xd5b8` 取其后 `0x5402a6740`（即 `ctx-8`）处的 8 位全局字节 `lbu`，写到 `obj_info+0x47`（`err_event[0x1b]`），再 `addiw 1` 并写回该全局字节；随后返回 `-8`。
5. 若 `0xdee0` 返回的是 0..7，且槽位 `+0xc` 字节等于 1，则走 `0xd478` 的正常收消息路径（清零缓冲区、复制消息、`0xd4c0` 置返回 0，然后经 `0xd416` 调用 `0xdf70` 返回）。该路径不写 `err_event`。
6. 若 `0xdee0` 返回值大于 7，走 `0xd526` 分支：打印 `"task id: %d error, free elbi"`（文本位于文件偏移 `0x1952c0`，引用处 `0xd530`），再调用 `0xdf70(ctx, id)` 清理；这条路径也不写 `err_event`。

由此得到两个关键事实：

- `err_event[0x00..0x1a]` 来自共享读取函数；其中 `0x19` 是 `Completer Abort` 硬件事件计数的低 8 位，`0x1a` 是 `Completion Timeout` 硬件事件计数的低 8 位。
- `err_event[0x1b]`（`0x58047`）不是硬件 `Completion Timeout` 字段，而是 writer B 在 reader 返回非零后写入的一个 8 位滚动计数：每次进入该超时/无消息分支时，先把 `ctx-8` 的旧值放进 `obj_info+0x47`，再把全局值加 1。主机库跳过 `0x1a` 去读 `0x1b`，所以把该滚动计数显示成了 `completion_timeout`。

### 3.4 与 `create` 字符串的对应关系

固件中三条相关日志的引用位置如下：

- `ep create success`（文件偏移 `0x195128`）在 `cc_cmp_pcie_task_create`（入口 `0xb8e0`）成功路径的 `0xbf92` 引用。该任务创建包装为 `0xa8e0`，由 `cc_msg` 线程在收到 type=1 消息时于 `0x134e6` 调用（消息 id 来自消息体 `+4`）。
- `[%s] task: %d create fail\n`（文件偏移 `0x196600`）在 `cc_msg` 线程的 `0x135d2` 引用；触发条件是 `cc_cmp_pcie_task_create` 返回值非 0。此时 `a1="cc_task_create"`，`a2=任务 id`。
- `task id: %d error, free elbi`（文件偏移 `0x1952c0`）在 `cc_cmp_pcie_get_msg_for_bus` 的 `0xd530` 引用，属于 `0xdee0` 返回值大于 7 的非法 id 分支；该分支调用 `0xdf70` 释放/清理，不写 `err_event`。

`cc_core_pcie_config_get_err_event` 本身不在 `cc_cmp_pcie_task_create` 内调用；它的两个调用点是启动时的 `cc_core_pcie_dma_init`（`0x106fa`，`a2=1`）和消息轮询 `cc_cmp_pcie_get_msg_for_bus` 的报错/超时分支（`0xd4c4`，`a2=0`）。因此 `err_event` 不是 create 流程中某个步骤专用的错误码，而是固件把硬件 PCIe 错误事件计数映射到 `obj_info` 的通用字段；只有 writer B 取到非零的 27 字节结果时才回写，并同时推进 `obj_info+0x47` 的轮询计数。

## 4. 值 `2`、`4`、`0x1d`／`0x1e` 的结论

- `0x58045`（`err_event[0x19]`，`Completer Abort`）：来自固件 `0xe6a0` 循环的第 25 项（selector `0x3040000`），保存 32 位硬件事件计数的低 8 位。D4-1/2/3 在 `raise_plus_50ms` 读到低字节 `0x02`，在 `raise_plus_3s` 读到 `0x04`；D2 在 50 ms 时为 0、3 s 时为 `0x04`。D1 三时点始终为 0。由于只复制低 8 位，这里只能确认低字节分别为 2、4，无法从快照恢复完整 32 位计数值。
- `0x58047`（`err_event[0x1b]`）：不是 Completion Timeout 错误值，而是 `ctx-8` 全局字节在超时/错误分支中的旧值；每次该分支执行先写入、再加 1。D2 的 `0x1d`=29、D4 的 `0x1e`=30 与 `cc_msg` 线程大约每 100 ms 一次的等待超时周期（参数 `0x64`）在 3 s 内执行的次数相近；D4-1/2/3 的 `+50ms` 读数为 0 说明当时该分支仅执行了至少一次而全局值尚未增加或刚刚进入计数起点。
- `0x58046`（`err_event[0x1a]`，固件定义的 `Completion Timeout` 字节）：在三时点及 5 次运行中均为 0，说明这几次运行中该硬件计数的低字节为 0。主机库 `pcie_get_ep_err_even_count` 跳过 `0x1a` 而打印 `0x1b`，是把轮询计数误显示为 `completion_timeout`。
- 时间顺序：D1/D2/D4 的 `pre_raise` 快照全部为 0；非零值最早出现在 RAISE 之后的 `raise_plus_50ms`（D4）或 `raise_plus_3s`（D2）。因此 `err_event` 不是 pre-RAISE 前已存在的差异，而是 RAISE 之后、无 ACK 等待期间由固件消息线程回写的状态。`Completer Abort` 计数的硬件触发源（RAISE 路径、ELBI 配置访问或主机轮询流量）未能在离线证据中区分，需另设单变量设备实验并由用户批准断电预算后再验证。

## 5. 当前状态与预算

本步仅进行离线反汇编、快照比对和报告/台账勘误；未执行设备调用，未申请或使用新的断电，未启动 D3a。当前 boot 上的 `d4-3` HOLD 状态和容器保持不变；释放仍需整机断电。后续若需要上卡验证 §4 中未区分的 `Completer Abort` 触发源，或执行此前预注册的 D3a，需先经用户明确批准新的断电预算。

## 6. 证据与复现命令

- 快照原文件：`results/2026-12-15-host-r/{d1-2,d2-1,d4-1,d4-2,d4-3}/snapshots/snap_*_bar0_0x58000.bin`。
- 厂商库：`/usr/lib/librknnsmi.so`；关键符号地址 `cc_cmp_pcie_get_ep_err_event_count_for_user=0x1f49e`、`rk_pcie_get_ep_err_event_count=0x1b3d2`、`pcie_get_ep_err_even_count=0xdeb0`、`rknnsmi_get_pcie_err_event_count=0x133a0`。
- 固件反汇编：将 `/lib/firmware/rknn3_rk1820.img` 的 `subsoc_os` payload 按偏移映射到基址 `0x540080000`，使用厂商工具链 `llvm-objdump` 的上述 `--mattr` 选项检查 `0xb210`、`0xb400`、`0xb412`、`0xb4cc`、`0xb8e0`、`0xbf92`、`0xd3b0`、`0xd4c4..0xd5bc`、`0xdee0`、`0xe040`、`0xe6a0..0xe780`、`0x10340..0x10770`、`0x114c0..0x11770`、`0x13280`、`0x13440..0x135ee`、`0x19480`、`0x21b2b8..0x21b468` 等区段。
