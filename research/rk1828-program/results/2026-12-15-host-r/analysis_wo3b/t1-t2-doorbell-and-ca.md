<!-- claims-header -->

# WO-3b T0 现场核对与 T1/T2 离线溯源数据记录

日期：2026-12-15。范围：T0 只读现场核对、T1 固件门铃与消息标志离线反汇编溯源、T2 `Completer Abort`（完成者中止，以下简称 CA）离线指令级归因及 T3 稳态探针预注册。本阶段未执行任何触卡操作，未触碰 `d4-3` 既有 HOLD 进程或设备锁，也未改动 `git stash@{0}`。结论登记见 `CLAIMS.md` 的 `C-1863`（关联前序记录 `C-1844`、`C-1846`、`C-1856`～`C-1862`）。

## 1. T0 只读现场核对记录

主机 `10.8.1.14` 现场核对结果与工作单第 0 节逐项一致：

- **启动时间与内核日志**：`uptime -s` 为 `2026-12-15 19:48:22`。`journalctl -k -b` 显示 `19:48:33` `pcie-rkep` 正常枚举（`gen2x1`），`19:54:48` 打印 `update magic=524b4550, ver=2`，无 PCIe AER（高级错误报告）或链路异常。
- **遗留 HOLD 与设备锁**：容器 `wo3a-d4-d4-3`（`e73d8e7433f0`）持续存活；进程 `10068`（`rk1828_device_lock.py`）、`10088`（`capture_d2.py`）、`10091` 与 `10121`（`p2_runner_v8.py` 及其快照子进程）保持 HOLD。`/tmp/rk1828-device.lock` 内容为 `pid=10068 purpose=WO-3a D4-3 traced-runner d4-3 at=2026-12-15T19:54:47`。
- **服务与共享检查**：`systemctl is-active rknn3.service` 为 `active`（`rknn3_transfer_proxy` 进程 `1702`、`1868`）。`ps -u yanghuan` 返回 0 个进程，无其他用户占卡。
- **仓库状态**：分支 `feature/rk1828-rv32-migration`，`HEAD` 为 `cf56aeb`，`git status` 工作区干净；`stash@{0}`（`review 20:02: unrelated pre-existing worktree edits (not WO-3a, 16:51-17:00)`）原样保留未动。

## 2. T1 固件门铃到消息标志路径的离线反汇编与快照比对

本节输入为运行固件 `/lib/firmware/rknn3_rk1820.img`（`subsoc_os` 载荷 `0x231400 B`，SHA256 `cd05dcf881cc69aef48e27cd39b4e68c067c27a142ab8e831171195392f55963`，装载基址 `0x540080000`）、主机 `/usr/bin/rknn3_transfer_proxy`、驱动 `/usr/src/pcie-rkep-3.3.1/pcie-rkep.c` 以及 `d1-2`、`d2-1`、`d4-1`、`d4-2`、`d4-3` 归档快照。以下固件偏移均记为相对 `0x540080000` 的文件内虚拟偏移。

### 2.1 固件侧：ELBI 中断服务程序、等待队列与 `0xdee0` 标志数组

反汇编确认，固件侧门铃唤醒链路与消息标志位扫描链路分属两套不同的寄存器与内存结构：

- **任务槽位与 BAR0 布局（`cc_cmp_pcie_device_init`，`0xb276..0xb2d2`）**：全局上下文 `ctx = 0x5402a6748`，`[ctx + 8]` 保存 `BAR0 + 0x58000`（`obj_info`）。对 `task = 0..7`（`ctx` 步幅 `0x8c0`，BAR0 步幅 `0x1000`），`[ctx + task*0x8c0 + 0x8e0]` 指向 `BAR0 + 0x59000 + task*0x1000`。当 `task = 1`（首个客户端 `REQVID` 返回 `virtual_id = 1`）时，环表基址为 `BAR0 + 0x5a000`，主机发往 EP 的消息槽 `[+0x8f8]` 为 `BAR0 + 0x5a400`，EP 发往主机的消息槽 `[+0x900]` 为 `BAR0 + 0x5aa00`。
- **硬件 ELBI 中断服务程序（`0x19050`，于 `0x1a020` 注册）**：调用 `0xa1f50(pcie, 0)` 读取 `DBI + 0x200e00`（即 PCIe 配置空间 `0xe00` 的本地门铃状态），并写回 `status << 16` 清中断。当第 0 位有效时（`0x1906e -> 0x19198`），读取 `obj_info->irq_type_ep`（`BAR0 + 0x58208`）并核对值等于 `2`（`OBJ_IRQ_USER`，此处不清除 `0x58208`），再读 `s0 = obj_info->irq_user_data_ep`（`BAR0 + 0x58218`，值为 `0`）。随后在 `0x19278..0x192a6` 置位固件堆结构 `rkep + 0x170`（256 位 `virtual_id_irq_bitmap`）的第 `0` 位，在 `0x1910e -> 0xc1f00` 唤醒等待队列 `rkep + 0x130`，并置 `*(u8*)(rkep + 0x158) = 1`。**该 ISR 全程不读写 `DBI + 0x200e20..0x200e3c`。**
- **`0xdee0` 扫描的 8×32 位标志数组地址**：`0xdee0(ctx)` 循环 `group = 0..7`，调用 `0xe240`（`cc_core_pcie_config_elbi_read`）。`0xe240` 计算偏移 `(group + 8) * 4` 并读取 **`DBI + 0x200e20..0x200e3c`**，对应主机侧 **PCIe 配置空间 `0xe20..0xe3f`（`ELBI USER8..USER15`，共 8 个 32 位寄存器、256 个虚通道标志位）**。若存在非零位，`0xdee0` 返回 `group * 32 + bit_index`（`task = 1` 对应 `0xe20` 的第 1 位，即 `0x2`）；若 8 个寄存器全 0，则返回 `-6`。
- **`0xe040 -> 0x12050` 等待回调与唤醒后的二次扫描**：当 `0xdee0` 返回 `-6` 时，`0xd440..0xd456` 构造 `{timeout_ms = 100, sync = 0, virtual_id = 0, poll_status = 0}`，经 `0xe040 -> 0x12050`（`cc_kernel_api_poll_irq_user_obj`）调用 `rt_device_control`（命令 `0x40105013`）进入 `0x1a1d0`，在 `rkep + 0x130` 上睡眠等待 `rkep + 0x170` 的第 `0` 位（最长 `100 ms`）。
  - 若 `100 ms` 超时，`0xe040` 返回非零（`a0 != 0`），`0xd458`（`bnez a0, 0xd4c4`）跳入 `0xd4c4 -> 0xd594`（`writer B`），将 `err_event[0x00..0x1a]` 与滚动计数 `ctx - 8`（`0x5402a6740`）回写到 `BAR0 + 0x5802c..0x58047`，返回 `-8`。
  - 若收到主机 `RAISE_IRQ_USER(0)`，`0x19050` 立即唤醒 `0x1a1d0`，`0xe040` 返回 `0`（`a0 == 0`）。此时 `0xd458` **不进入 `0xd4c4`**，而是在 `0xd464` **再次调用 `0xdee0` 扫描 `0xe20..0xe3f`**。若 `0xe20` 仍为 `0`，`0xdee0` 再次返回 `-6`，`0xd468..0xd476` 直接返回 `-6`（本轮唤醒被消耗且不触发 `writer B` 回写）。
  - 若 `0xdee0` 读到 `0xe20` 第 1 位为 `1`，`0xd3f8..0xd4c2` 读取 `BAR0 + 0x5a400` 消息头，核对 `0x5a40c == 1` 后清零 `0x5a40c = 0`，调用 `0xdf70(ctx, 1)` 清除 `0xe20` 第 1 位（`0xe190`）并向 **`DBI + 0x200e10`（PCIe 配置空间 `0xe10`，`ELBI USER4`）写 `0`**（`0xe130`，释放硬件互斥锁）。随后 `cc_msg` 线程（`0x134e6 -> 0xa8e0 -> 0xb8e0`，`cc_cmp_pcie_task_create(1)`）填充 `BAR0 + 0x5a000` 的 14 个端点并在 `0xbf9a` 执行 `sb a6, 1(a3)`，将 **`BAR0 + 0x5a001` 置为 `1`**。
- **`cc_msg` 稳态空闲轮询活性验证**：`cc_msg`（`0x13440`）在每次循环顶部 `0x13506` 获取信号量 `s2 + 0x148`（初值 `1`），无论 `get_msg_for_bus` 返回 `0`、`-6` 或 `-8`，都在 `0x134f8` 无条件释放该信号量。因此会话建立后的稳态空闲期，`cc_msg` 仍以约 `100 ms` 周期持续轮询并执行 `writer B` 回写，满足 T3 在稳态 boot 上直接观测 `err_event` 的前提。

### 2.2 主机侧：厂商 `rknn3_transfer_proxy` 发送前缺失的 ELBI 配置空间握手

反汇编 `/usr/bin/rknn3_transfer_proxy` 的 `cc_cmp_pcie_send_msg`（`0x44b534..0x44b710`）定位到 R 阶段追踪遗漏的主机动作：

1. `0x44b65e..0x44b68b`：向 `BAR0 + 0x5a400` 写入 `{type = 1, task_id = 1, size = 0, msg_ready = 1}`。
2. `0x44b6ce`：在调用 `RAISE_IRQ_USER` 之前，先调用 `0x45766a`（`cc_core_pcie_rc_set_data_elbi_irq_by_virtual_id(ctx, virtual_id = 1)`）：
   - 获取主机互斥锁（`0x4534fb`）；
   - 调用 `0x456b98(dev, 1)`：经 `0x4521ad` 对设备 `fd` 执行 `lseek(fd, 0xe10, SEEK_SET)` + `read(fd, &val, 4)`，自旋等待 PCIe 配置空间 `0xe10`（`ELBI USER4`）变为 `0`；随后经 `0x452139` 执行 `lseek(fd, 0xe10, SEEK_SET)` + `write(fd, &vid, 4)` + `fsync(fd)` 写入 `1`，并回读确认 `0xe10 == 1`；
   - 计算 `group = vid >> 5`（`0`）、`bit = 1 << (vid & 0x1f)`（`0x2`）；
   - 调用 `0x456c27(dev, 0, &cur)` 读取配置空间 `0xe20`（`ELBI USER8`）；若第 1 位尚未清零则最多重试 `1,000` 次（每次 `1 ms`）；
   - 调用 `0x456c0a(dev, 0, cur | 0x2)` 经 `lseek + write + fsync` 将 `cur | 0x2` 写入配置空间 **`0xe20`**；
   - 释放主机互斥锁（`0x45353a`）。
3. `0x44b6db`：调用 `0x4577c7 -> 0x452341`，执行 `ioctl(fd, PCIE_EP_RAISE_IRQ_USER, &0)`。

**R 阶段漏记原因**：内核驱动 `pcie-rkep.c:734..897` 将字符设备上的 `read`/`write` 实现为 `pcie_rkep_read`/`pcie_rkep_write`（直接读写 PCIe 配置空间），而 `scripts/trace_kernel.bt` 仅挂载了 `open`、`release`、`mmap`、`ioctl` 与本地 DMA 函数，未挂载 `pcie_rkep_read`/`pcie_rkep_write`；用户态 `gdb` 也仅拦截了 `ioctl@plt` 与 `BAR0` 页故障，未拦截 `lseek`/`read`/`write`。因此我们此前所有 runner 都只发了 `RAISE_IRQ_USER(0)`，从未写过配置空间 `0xe10` 与 `0xe20`。

### 2.3 BAR 与配置空间可观测性映射及既有快照核对

按 T1.2～T1.4 要求，将各关键结构换算至主机可见窗口：

| 固件/协议对象 | 固件侧地址 | 主机侧可见窗口 | 可观测性 | 既有快照核对结果 |
|---|---|---|---|---|
| `obj_info.irq_type_ep` / `irq_user_data_ep` | `BAR0 + 0x58208` / `0x58218` | `BAR0` 页 `0x58000` | 可观测 | D1、D2、D4 全部在 `pre_raise` 为 `0/0`，`+50 ms` 与 `+3 s` 变为 `2/0`，证明门铃写值均已落盘且被固件看到 |
| ELBI 硬件锁寄存器 `USER4` | `DBI + 0x200e10` | PCIe 配置空间 `0xe10`（`snap_*_config.bin`） | 可观测 | D2/D4 三时点恒为 `0x0`；D1 因慢快照期间已被 `0xdf70` 释放，导出时也为 `0x0` |
| `0xdee0` 扫描的 8×32 位标志数组 | `DBI + 0x200e20..0x200e3c` | PCIe 配置空间 `0xe20..0xe3f`（`snap_*_config.bin`） | 可观测 | D2/D4 三时点恒为全 `0`，同时 `0x5a40c` 恒为 `1`，证实 `0xe20` 第 1 位从未被置位 |
| `task = 1` 消息头与 ACK 字节 | `BAR0 + 0x5a400..0x5a40f`、`0x5a001` | `BAR0` 页 `0x5a000` | 可观测 | D2/D4 三时点 `0x5a400..0x5a40f` 恒为 `(1, 1, 0, 1)`、`0x5a001` 恒为 `0`；D1 `pre_raise` 已变为 `(1, 1, 0, 0)` 且 `0x5a001 = 1` |
| `ctx` 全局结构及 `ctx - 8` 计数 | `0x5402a6748`、`0x5402a6740` | 不在 BAR0/1/2/4/5 映射范围 | **不可观测** | 仅其拷贝输出 `err_event[0x1b]` 在 `BAR0 + 0x58047` 可见 |
| `rkep->virtual_id_irq_bitmap` 与等待队列 | `0x540...` 固件 DDR 堆（`rkep + 0x170`、`+0x130`） | 不在 BAR0/1/2/4/5 映射范围 | **不可观测** | 不做直接值猜测，仅由固件分支条件约束 |

**对 D1（`d1-2`）`pre_raise` 快照已出现 `0x5a001 = 1` 的同步解释**：D1 的 `gdb` 断点设在 `ioctl@plt`（过滤 `RAISE_IRQ_USER`），此时厂商 `0x45766a` **已经完成 `0xe10 = 1` 与 `0xe20 = 0x2` 的写入**。在随后的 `411.75 ms` 慢导出窗口内（`RAISE_IRQ_USER` 尚未执行），固件 `cc_msg` 自身的 `100 ms` 周期轮询超时返回并重进循环顶部 `0xdee0`，读到 `0xe20 == 0x2`，当场执行 `task_create(1)` 置 `0x5a001 = 1`，并经 `0xdf70` 将 `0x5a40c`、`0xe20`、`0xe10` 清零。这与 `C-1857` 记录的 `411.75 ms` 窗口现象完全闭合。

## 3. T2 `Completer Abort` 离线归因与时序核验

### 3.1 快照读访问方式与指令级对比（D2/D4 vs D1）

驱动 `pcie-rkep.c:313..321` 注释与资源映射表明，`BAR4` 映射的是 EP 侧 DesignWare PCIe DBI（数据总线接口）寄存器从口，该硬件从口仅接受单双字（`<= 4 B`）读写；多双字突发读会返回 PCIe **Completer Abort（CA）**，x86 根复合体对失败读完成包填充全 `0xff`。`BAR0` 与 `BAR2` 则经 iATU（内部地址转换单元）映射至 EP 侧 AXI SRAM/DDR（`0x1200000000..`），支持宽突发读而不产生 CA。

在主机 `10.8.1.14`（`i9-13900KF`，glibc `__memcpy_avx_unaligned_erms`，`__x86_rep_movsb_threshold = 0x840`）上对两套快照路径做指令级核对：

| 对比维度 | D2/D4 fork 快照子进程（`p2_runner_v5..v8.py`） | D1 厂商进程内导出（`gdb_d1_raise.py`） |
|---|---|---|
| 调用方式 | 用户态 `bytes(maps[which][off:off + size])`（`PyBytes_FromStringAndSize`） | `gdb` 在厂商进程内调用内核系统调用 `write(snap_fd, va, size)` |
| 拷贝实现 | glibc `__memcpy_avx_unaligned_erms`（`size = 4,096 > 0x840` 走 ERMS 分支） | Linux 内核 `copy_page_from_iter_atomic`（内核态禁用 AVX/YMM） |
| `BAR4 + 0x2000` 首 `64 B` 指令 | `<+13>` `vmovdqu (%rsi), %ymm0`（`32 B` = 8-DW 读）与 `<+749>` `vmovdqu 0x20(%rsi), %ymm1`（`32 B` = 8-DW 读） | 从偏移 `0` 起执行 `rep movsb`，在 `UC-`（不可缓存）映射上按 `1 B` 单双字读 |
| `BAR4 + 0x2040..0x2fff` 指令 | `<+775>` `rep movsb`，在 `UC-` 映射上退化为 `1 B` 单双字读 | 同上，`1 B` 单双字读 |
| 单次快照对 `BAR4` 产生的 CA 数 | 首 `64 B` 两条 `32 B` `vmovdqu` 精确触发 **`+2` 次 CA**；后续 `4,032 B` 触发 `0` 次 CA | 全页 `4,096 B` 触发 **`0` 次 CA** |
| `snap_*_bar4_0x2000.bin` 首 `64 B` | 两条 CA 返回全 `0xff`，故 `[0x00..0x3f]` **64 字节全为 `0xff`** | 正常返回 DBI 寄存器值（仅 `+0x10..0x11` 为 `0xffff`，其余 **62 字节全 `0x00`**） |

这一机制同时解释了 `err_event[0x19]` 的增量单位（每次快照 `+2`）以及 `C-1858` 遗留的“`bar4_0x2000` 首 `64 B` 与 D1 差 `62 B` 全 `0xff`”现象。

### 3.2 四次失败运行与一次成功运行的毫秒级时序核验

`SNAP_FIXED_SEGMENTS` 的读取顺序固定为：先读 `bar0_0x58000`（含 `err_event`，约在 `t_req` 时刻），再读 `bar0_0x59000`、`bar0_0x5a000` 与 `96 KiB` 的 `bar2_0x40000_0x58000`（耗时约 `115 ms`），**最后在约 `t_resp - 5 ms` 才读 `bar4_0x2000`**。因此，**每一次快照自身触发的 `+2` 次 CA，都发生在该次快照读完 `err_event` 之后约 `115 ms`**，只能在下一次快照中被看到。

同时，按 §2.1 反汇编结果，`t_raise`（`= 0 ms`）时刻的 `RAISE_IRQ_USER(0)` 会提前唤醒 `0xe040`（返回 `a0 == 0`），**跳过当轮 `writer B` 回写**，并将下一次 `100 ms` 超时回写重置到 `t_raise + 100 ms` 附近。五次运行实测时间戳（相对各自 `t_raise`）与字段值如下：

| 运行 | `pre_raise` `t_req` / `t_resp` | `+50 ms` `t_req` / `t_resp` | `+3 s` `t_req` / `t_resp` | `pre` → `+50 ms` → `+3 s` 的 `err_event[0x19]`（CA） | `pre` → `+50 ms` → `+3 s` 的 `err_event[0x1b]`（轮询计数） | 时序闭合解释 |
|---|---|---|---|---|---|---|
| `d1-2` | `-476.56 ms` / `-64.81 ms` | `+62.84 ms` / `+315.76 ms` | `+3,018.68 ms` / `+3,236.24 ms` | `0 → 0 → 0` | `0 → 0 → 0` | 内核 `write()` 读 `BAR4` 无宽读（0 次 CA）；会话已建立，无未消费消息超时 |
| `d2-1` | `-183.53 ms` / `-62.30 ms` | `+56.96 ms` / `+178.42 ms` | `+3,016.72 ms` / `+3,136.11 ms` | `0 → 0 → 4` | `0 → 0 → 29`（`0x1d`） | `pre` 末尾（约 `-67 ms`）产生 `CA = 2`；在 `-67 ms～0 ms` 的 `67 ms` 窗口内 `100 ms` 定时器**尚未到期**，随后 `RAISE` 重置定时器至 `+100 ms`，故 `+56.96 ms` 时仍为 `0/0`；`+50 ms` 末尾（约 `+173 ms`）再加 2 得 `CA = 4`；`0 ms～+3,016.72 ms` 共触发 **30 次** `writer B`（`ctx - 8` 从 `0` 增至 `30`，第 30 次写入旧值 **`29`**） |
| `d4-1` | `-173.50 ms` / `-53.53 ms` | `+55.40 ms` / `+175.03 ms` | `+3,015.03 ms` / `+3,135.08 ms` | `0 → 2 → 4` | `0 → 0 → 30`（`0x1e`） | `pre` 末尾（约 `-58 ms`）产生 `CA = 2`；在 `-58 ms～0 ms` 窗口内 `cc_msg` 固有 `100 ms` 相位**恰好到期 1 次**，回写 `[0x19] = 2`、`[0x1b] = 0`（旧值 `0`，并将 `ctx - 8` 增至 `1`）；`RAISE` 重置定时器后，`+55.40 ms` 读到 `2/0`，末尾再加 2 得 `CA = 4`；随后 `3,015.03 ms` 内再触发 **30 次** `writer B`（第 30 次写入旧值 **`30`**） |
| `d4-2` | `-184.94 ms` / `-64.40 ms` | `+57.30 ms` / `+177.92 ms` | `+3,017.46 ms` / `+3,137.73 ms` | `0 → 2 → 4` | `0 → 0 → 30`（`0x1e`） | 同 `d4-1`：`pre` 后至 `RAISE` 前到期 1 次（`ctx - 8: 0 → 1`），`RAISE` 后 `3,017.46 ms` 到期 30 次，写入旧值 `30` 且 `[0x19] = 4` |
| `d4-3` | `-171.62 ms` / `-51.74 ms` | `+55.26 ms` / `+176.07 ms` | `+3,015.57 ms` / `+3,135.21 ms` | `0 → 2 → 4` | `0 → 0 → 30`（`0x1e`） | 同 `d4-1`：`pre` 后至 `RAISE` 前到期 1 次（`ctx - 8: 0 → 1`），`RAISE` 后 `3,015.57 ms` 到期 30 次，写入旧值 `30` 且 `[0x19] = 4` |

由此，“每次 D2/D4 快照在末尾读 `BAR4` 时加 2 次 CA，并在后续约 `100 ms` 周期由 `writer B` 回写”不仅解释了全部 4 次失败运行的 `err_event[0x19]`（`d2-1` 的 `0 → 4` 与 `d4-1/2/3` 的 `2 → 4`），还与 `err_event[0x1b]` 的 1 次计数差（`d2-1` 为 `29` vs `d4-1/2/3` 为 `30`）严格互锁。按工作单第 0 节与 T2/T3 规则，在完成 T3 稳态上卡实测前，仍将该归因作为待 T3 硬件确认项管理。

## 4. T3 稳态无断电归因探针预注册

在 T0 申请的 1 次整机断电完成且上电后新进程厂商 oracle 健康检查通过（建立稳态会话，命中 `0x15ad8318e64ce586`）后，在同一稳态 boot 上通过 `tools/rk1828_device_lock.py` 持锁运行只读探针 `scripts_wo3b/probe_t3_ca.py`：

1. **只读与观测约束**：对 `BAR0`、`BAR2`、`BAR4` 全部使用 `mmap.PROT_READ` 只读映射；不分配缓冲、不调 `REQVID`、不写任何 BAR 或配置空间、**绝不发送 `RAISE_IRQ_USER`**。每次动作前后仅以 8 次 4 字节对齐 `c_uint32` 读取 `BAR0 + 0x5802c..0x5804b`（`err_event[0x00..0x1f]`），动作后固定等待 `0.6 s`（大于 `0.5 s` 下限，覆盖约 6 个 `100 ms` 回写周期），并同时核对 `err_event[0x1b]` 的增量（`delta_0x1b_mod256 >= 4`）以确认 `writer B` 在该窗口内确实执行了回写。
2. **分步实验序列**：
   - **步骤 1（空闲基线 `10 s`）**：静置 `10.0 s`，前后读 `err_event`；
   - **步骤 2（仅运行 D2/D4 快照子进程）**：调用 `p2_runner_v8.py` 同款 `read_snapshot_helper` 一次，不做 `RAISE`；
   - **步骤 3（仅读 sysfs 配置空间）**：读取 `/sys/bus/pci/devices/0000:02:00.0/config`（`4,096 B`）一次；
   - **步骤 4a（仅读 `BAR2` 日志窗口）**：执行 `bytes(bar2[0x40000:0x58000])` 切片读一次；
   - **步骤 4b（仅以 4 字节对齐宽度读 `BAR4 0x2000` 页）**：以 `1,024` 次 `c_uint32` 读取 `BAR4 + 0x2000..0x2fff`；
   - **步骤 4c（仅以 Python 切片宽读 `BAR4 0x2000` 页）**：执行 `bytes(bar4[0x2000:0x3000])` 宽读一次；
   - **步骤 5（跑后健康门禁）**：关闭探针 `fd` 后，用新进程运行厂商 `rknn3_model_test` oracle，核对退出码 `0` 与 checksum `0x15ad8318e64ce586`。
3. **预注册判读准则**：
   - **分支 A（确认快照伪影）**：步骤 1、3、4a、4b 的 `delta_0x19 == 0`（且步骤 4b 读回的首 `64 B` 仅 2 字节 `0xff`，与 D1 一致），而步骤 2 与步骤 4c 各自产生 `delta_0x19 == +2`（且首 `64 B` 全为 `0xff`），步骤 5 健康通过。则硬件证实 `err_event[0x19]` 完全由快照对 `BAR4` 的 AVX `32 B` 宽读引起，与无 ACK 无关；后续 T4 冷启动实验移除宽读快照，按 T1 已定位的缺失配置空间握手（`0xe10` + `0xe20`）预注册单变量修正。
   - **分支 B（非快照伪影）**：若步骤 1～4 均不产生 `delta_0x19` 变化，则 CA 与 `RAISE` 或冷启动 create 流程相关，转入 T4 设计冷启动单变量归因。
   - **异常停止**：若步骤 5 健康检查失败或设备掉线，立即按硬性规则第 3 条停止一切工作并报告用户。
