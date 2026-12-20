# pcie-rkep 用户态契约（源码分析，2026-12-11）

来源：`/usr/src/pcie-rkep-3.3.1/`（本机安装的驱动源码，dkms 版本 3.3.1）。
本文只做**静态阅读**，不含实机操作；实机计划见最后一节。

## 1. 分层与边界

```
librknn3_api_rkcp.so --(unix socket, protocol fingerprint)--> rknn3_transfer_proxy
rknn3_transfer_proxy --(open/mmap/ioctl)--> /dev/pcie-rkep-0000:02:00.0
                                              --> pcie_rkep (misc 驱动) --> PCIe 端点 02:00.0
```

- PCIe 访问**不在** `librknn3_api_rkcp.so` 里：它只用 `connect()` 找 proxy；
- `rknn3_transfer_proxy` 才是打开 `/dev/pcie-rkep`、mmap BAR、发 DMA 的那一层；
- 因此"自写 loader"= 自己完成 proxy 的工作（或复用它）。驱动契约是公开源码，**不需要逆向**。

## 2. 设备节点与打开

- 驱动 `DRV_NAME = "pcie-rkep"`，misc 设备名 = `pcie-rkep-<pci_dev_name>`；
- 本机实际节点：`/dev/pcie-rkep-0000:02:00.0`（root, minor 262）；
- `open()` 走 `pcie_rkep_open`，每个 file 一个 `pcie_file` 上下文（独立的虚拟 id 位图与缓冲链表）。

## 3. ioctl 全表（摘自 rk-pcie-ep.h + pcie-rkep.c）

| 编号 | 名称 | 结构 | 语义 |
|---|---|---|---|
| 0x10 | PCIE_EP_REQUEST_VIRTUAL_ID | int（返回）| 从 256 位图取一个空闲 id；按 file 记录 |
| 0x11 | PCIE_EP_RELEASE_VIRTUAL_ID | int | 归还 |
| 0x30 | PCIE_EP_CONTINUOUS_BUFFER_ALLOC | {u64 dma_addr; u32 size} | `dma_alloc_coherent`；**返回 dma_addr** |
| 0x31 | PCIE_EP_CONTINUOUS_BUFFER_FREE | 同上 | 需 `(dma_addr,size)` 同时匹配才释放 |
| 0x32 | SET_MMAP_RESOURCE_CONTINUOUS_BUFFER | 同上 | 之后 `mmap` 映射该缓冲（`dma_mmap_coherent`）|
| 0x06 | PCIE_EP_SET_MMAP_RESOURCE | int（enum）| 选择下次 mmap 的资源 |
| 0x20 | PCIE_EP_DMA_XFER_BLOCK | {u16 vir_id; u8 chn; u8 wr; u32 flag; {u64 bus_paddr; u64 local_paddr; u32 size}} | 块 DMA |
| 0x01/0x02 | PCIE_DMA_CACHE_INVALIDE / FLUSH | {…} | 缓存同步 |
| 0x04 | PCIE_EP_RAISE_MSI | int | 主动触发 MSI |
| 0x13 | PCIE_EP_POLL_IRQ_USER | {…} | 轮询用户中断 |
| 0x15 | PCIE_EP_DMA_MSI_DETECT | int | DMA 完成 MSI 检测 |

### 3.1 DMA 方向与地址语义（关键）

`rkep_ep_dma_xfer()` 的分派：

```
wr = 1 : pcie_dw_wired_dma_tobus_block(obj, chn, bus_paddr, local_paddr, size)   // 主机 -> 卡
wr = 0 : pcie_dw_wired_dma_frombus_block(obj, chn, local_paddr, bus_paddr, size) // 卡 -> 主机

**实装模块（7.0.0-44）里这一层是死代码**：`pcie_dw_wired_dma_{to,from}bus_block` 在 `pcie-rkep.ko` 里 **callers=0**，`pcie_rkep_ioctl` 在 `0x4adf` / `0x4d24` 直接调 `rk_pcie_local_dma_{from,to}bus_block`（`dma->wr != 0` / `== 0`）。⇒ **kprobe 必须挂 `rk_pcie_local_dma_*`；挂 `wired_*` 会 0 命中**（C-1811）。
```

- `local_paddr` = **主机侧** DMA 地址（`CONTINUOUS_BUFFER_ALLOC` 返回的那个；厂商打印为 `rc_phy`，如 `0xffe00000` / `0xffdc0000`）；
- `bus_paddr` = **卡侧**地址，厂商 proxy 自己打印为 `ep_phy`（本配置 `0x5409daac0` / `0x540a1ab40` / `0x540a5ab80`，相邻间隔 `0x400080`）；早先 dump 到的 `0x4_007d1000` 属于**我们自己**缓冲的地址段，不是厂商用的段（C-1812）；
- 通道最多 **2** 个，每通道有独立的读/写互斥与完成量，传输是**阻塞等待完成**的；
- 支持链表模式，`PCIE_DMA_LL_MAX_NUM = 1024`。
- 2026-12-20 实测补充（C-1967）：`PCIE_EP_DMA_XFER_BLOCK` 6 MiB 单次阻塞传输约 `15.77 ms`（`399 MB/s`），读取约 `13.68 ms`（`460 MB/s`）；链路为 Gen2 x1（`5.0 GT/s × 1`，原始 500 MB/s），DMA 传输本身是上传主导瓶颈。`pcie-rkep.c` 默认 `dmatest_irq=false`，等待采用 `usleep_range` + 轮询；host coherent copy/flush 只占约 1.2 ms/0.01 ms。

### 3.2 mmap 目标（由 SET_MMAP_RESOURCE 选择）

| enum | 映射方式 | 用途 |
|---|---|---|
| BAR0 / BAR1 / BAR2 / BAR4 / BAR5 | `remap_pfn_range` + `pgprot_noncached` | 直接读写 BAR 寄存器（uncached）|
| CONTINUOUS_BUFFER | `dma_mmap_coherent` | 把已分配缓冲给用户态写 |
| USER_MEM | 预分配 4 MB（`RKEP_USER_MEM_SIZE`）窗口 | 小块共享内存 |
| DBI / RK3568_RC_DBI / RK3588_RC_DBI | `remap_pfn_range` | 端点 DBI 寄存器 |

### 3.3 一个容易踩的点

`read()`/`write()` 作用在 **PCI 配置空间**（`dev->cfg_size`），**不是 BAR**；
访问 BAR 必须走 `mmap`。

## 4. 对自写 loader 的直接意义

| 步骤 | 用什么 | 已知程度 |
|---|---|---|
| 打开设备 | `open("/dev/pcie-rkep-0000:02:00.0")` | 源码已给 |
| 取虚拟 id | ioctl 0x10 | 源码已给（256 个，按 file 隔离）|
| 分配主机缓冲 | ioctl 0x30 → dma_addr | 源码已给（coherent，按 file 跟踪）|
| 用户态写缓冲 | ioctl 0x32 + mmap | 源码已给 |
| 推镜像/权重上卡 | ioctl 0x20（wr=1，bus_paddr=卡侧目标）| 源码已给；**卡侧目标地址怎么定待定** |
| 触发执行 | mmap BAR + 写门铃/寄存器 | 我们已掌握程序侧（NNRV 头、exec_params、mailbox、kick）|
| 等完成 | ioctl 0x13/0x15 或读 BAR 状态 | 部分已知 |

## 5. 仍未解（实机前要补）

1. **单次 DMA 的 size 上限**：驱动里没看到显式守卫，实际受 DMA 引擎寄存器限制，需实测或查 `pcie-dw-dmatest.c` 的通道配置；
2. **卡侧目标地址的确定**：`0x4_007d1000`（internal）、`0x4_00dd2000`（io0）、`0x4_00e22000`（io1）、`0x000d4c00`（const）——这些是运行时分给我们的；
   自写 loader 要自己决定"镜像放哪、权重放哪、exec_params 指向哪"，需要一次实验确认卡侧地址空间的可用范围；
3. **virtual id 是否必需**：proxy 一定用；我们单客户端或许可以用 0，但传输请求里带 vir_id，语义未验证；
4. **完成上报**：proxy 用 MSI/中断 + socket 事件；我们打算用 BAR 轮询（程序侧已有 polling 语义）。

## 6. 实机计划（按风险递增）

| 步 | 动作 | 判据 |
|---|---|---|
| P1 | open 设备 + REQUEST_VIRTUAL_ID + 立即释放 | 返回 0..255 的 id，无副作用 |
| P2 | CONTINUOUS_BUFFER_ALLOC 4 KB → mmap → 写入魔数 → 读回 | 用户态能读写该缓冲 |
| P3 | SET_MMAP_RESOURCE(BAR2) + mmap 64 MB → 读若干寄存器 | 读值稳定且不炸（与厂商 runtime 空闲时的值一致）|
| P4 | DMA_XFER_BLOCK：把 4 KB 从主机缓冲推到卡侧某个安全地址再读回 | 往返一致（地址需先与 runtime 的地址空间对齐）|

P1/P2 不改动卡上任何状态，风险最低；P3 只读；P4 才真正写卡，需要先确认目标地址。

## 7. 复核注记（读码后补的两点）

1. 方向包装：pcie_dw_wired_dma_tobus_block(obj, chn, bus_paddr, local_paddr, size) 内部直接转调
   rk_pcie_local_dma_frombus_block(...)；而从 frombus 包装则把两个地址对调后转调同一个 helper。
   所以"方向"由包装决定，底层 helper 的参数顺序以源码为准——实现时不要按函数名猜参数。
2. 大小上限：pcie-dw-dmatest.c 里没有对 size 的显式守卫（只有轮询/睡眠的启发式），
   因此单次传输上限取决于 DMA 引擎配置与卡侧地址空间，属实测项，不能从代码断言。

这两点直接影响 P4 实机的写法与判据，先记在此。

## 8. 2026-12-11 实机前置：权限闸门（当前唯一阻塞）

探针工具已写好：tools/rk1828_pcie_probe.py（--stage 1/2/3，--check 校验 ioctl 号）。

| 检查 | 结果 |
|---|---|
| ioctl 号与编译期头文件 dump 对比 | 全一致（REQUEST 0x80045010、ALLOC 0xc0105030、XFER 0x40205020 等）|
| 打开设备 | **Permission denied (errno 13)** |
| 节点权限 | crw------- root root（/dev/pcie-rkep-0000:02:00.0）|
| 当前身份 | uid 1000 (maoyu)，组 root/video/plugdev |
| sudo | 被 no-new-privileges 标志挡住，无法提权 |

结论：P1/P2/P3 **不是知识阻塞，是权限阻塞**。厂商 runtime 之所以能用，是因为 rknn3_transfer_proxy 以 root 运行。

解锁方式（任一，需 root）：

1. 直接给节点放宽权限：chmod 666 /dev/pcie-rkep-0000:02:00.0（重启后失效）；
2. 加 udev 规则（持久）：SUBSYSTEM=="misc", KERNEL=="pcie-rkep-*", MODE="0666"；
3. 由 root 直接跑一次探针：
   python3 tools/rk1828_pcie_probe.py --stage 1

解锁后我可以在锁内一次跑完 P1 -> P2 -> P3（前两步不改卡上状态，第三步只读 BAR）。

## 9. 2026-12-11 实机 P1/P2/P3 全部通过

前置：用户执行 chmod 666 /dev/pcie-rkep-0000:02:00.0；此外当前会话的文件沙箱会拦 ioctl，
需要一次性 full-access 才能对设备 fd 发 ioctl。全程持锁，前后各跑一次厂商基线。

| 步 | 结果 |
|---|---|
| 健康基线 | 前 pass（0xce78e20b…, ratio 1.07）；后 pass（同 checksum, ratio 1.07）|
| **P1** REQUEST/RELEASE_VIRTUAL_ID | 拿到 **vid = 2**，释放成功 |
| **P2** ALLOC 4096B -> mmap -> 写读 -> FREE | dma_addr = 0xffc7f000；写入 RKEP-PROBE-1234 读回一致；释放成功 |
| **P3** BAR2 mmap 只读 | 读出 8 个字：0x1ea01ea1 0x11f8c3c6 0x8011b8a0 0x00000004 0x40000130 0x00000010 0x4001ffd0 0x00000010 |

要点：

1. **vid = 2 说明我们与厂商 proxy 并存**（0/1 已被占用），驱动按虚拟 id 隔离，不互相踩；
2. **dma_addr = 0xffc7f000 是主机侧地址**（物理/DMA 视角），与卡侧 0x4_xxxxxxxx 完全不同——
   这正是第 7 节提醒的 bus/local 区别，实机确认；
3. BAR2 只读访问成功且**没有扰动在跑的 runtime**（前后基线 checksum 不变），说明 mmap 只读是安全的；
4. 用户态能直接读写自己分配的 DMA 缓冲，**P4（把数据推上卡）的准备工作已就绪**。

仍未做：P4 需要先确定卡侧目标地址（见第 5 节第 2 条），以及单次 DMA 大小上限的实测。

## 10. 2026-12-11 P4a：我们自己的 DMA 读通了，而且读回了模型输出

### 10.1 只读 DMA 探测（不写卡上任何地址）

| 目标地址 | 结果 | 说明 |
|---|---|---|
| 0x4007d1000（internal）| 4 KiB 中 725 字节非零 | 读到卡侧缓冲内容 |
| 0x400dd2000（io_addr[0]）| 1 KiB 中 1022 字节非零 | 形如 fp16 张量数据 |

### 10.2 决定性验证：读回的就是模型输出

步骤：先跑一次厂商基线（把输出写进 io1），再用我们自己的只读 DMA 从 0x400e22000（io_addr[1]）读 2 KiB。

| 来源 | 前 8 个 fp16 字 |
|---|---|
| 厂商导出的 out.npy | 0x305c 0x4026 0xa82a 0x3efd 0x32aa 0x4046 0xbb02 0xbdee |
| 我们的 DMA 读回 | 完全相同（逐字节）|

结论：

1. io_addr[1] = 0x400e22000 确实是输出张量所在，地址语义确认；
2. 我们的代码可以不经厂商 runtime 直接读到模型输出（这条链路第一次由我们自己走通）；
3. 全程只读 + 前后基线 checksum 不变（0xce78e20b…），对在跑的 runtime 无扰动。

### 10.3 现在自写 loader 已经具备的能力

| 能力 | 状态 |
|---|---|
| 打开设备 / 取虚拟 id | 已通（vid=2，与 proxy 并存）|
| 分配 DMA 缓冲 + 用户态读写 | 已通 |
| mmap BAR（uncached，只读）| 已通 |
| DMA 从卡侧读（from-bus）| 已通，且读回内容与厂商导出逐字节一致 |
| DMA 向卡侧写（to-bus）| 未做（需要先确定安全目标地址）|
| 触发执行 | 程序侧已掌握（NNRV/entry/exec_params/mailbox/kick），装载侧未做 |

### 10.4 下一步

1. 写路径：先用"主机缓冲 A -> 主机缓冲 B"的 to-bus 传输验证方向语义（两端都是我们自己的缓冲，零风险）；
2. 再选一个确认无人使用的卡侧地址段做写入测试（例如 internal arena 尾部，需先读到该处内容作为对照）；
3. 最后才谈"推镜像 + 触发执行"。

## 11. 2026-12-11 P4b/P4c：写方向也已打通（内容中性的写法）

### 11.1 失败的先尝试（有信息量）

先试"主机缓冲 A -> 主机缓冲 B"的 to-bus（两端都是我们自己的 dma_addr）：**ioctl 返回 EFAULT（errno 14）**。
驱动里 -EFAULT 有两个来源：copy_from_user 失败，或 rkep_ep_dma_xfer 返回非零。结合 P4a 的 from-bus 正常，
结论是：**to-bus 的 bus_paddr 必须是卡侧地址，不能是主机 dma_addr**。

### 11.2 内容中性的写入验证（P4c）

做法：读卡侧 0x4007d1000 的 4 KiB，**把同一份字节原样写回**，再读一遍比对——写路径得到验证，而内容不变。

| 步骤 | 结果 |
|---|---|
| read 0x4007d1000 | 725/4096 非零（与 P4a 一致，可复现）|
| write-back 同 4096 字节 | **ok（to-bus 成功）** |
| 再读比对 | **identical = True（内容未变）** |
| 前后基线 | checksum 均 0xce78e20b…，ratio 1.04 / 1.06 |

### 11.3 传输层能力已完整

| 能力 | 状态 |
|---|---|
| 打开设备 + 虚拟 id | 已通（vid=2，与 proxy 并存）|
| 分配 DMA 缓冲 + 用户态读写 | 已通 |
| mmap BAR（uncached）| 已通（只读验证）|
| from-bus 读卡侧 | 已通，且读回的模型输出与厂商导出**逐字节一致** |
| **to-bus 写卡侧** | **已通（内容中性写法验证）** |

### 11.4 距离"自写 loader 真正启动一个任务"还差什么

1. **决定卡侧放置**：镜像/权重/exec_params 放哪（0x4007d1000 起的 internal arena、0x400dd2000 的 io 区都已被厂商占用，需另找或复用其定义）；
2. **把镜像推上去**：用已验证的 to-bus 分块写入；
3. **触发执行**：mmap BAR 后按程序侧已知的 mailbox/kick 序列驱动（exec_params 用第 16 节的供给清单填）；
4. **收结果**：已证明可直接 from-bus 读回。

四步都有已验证的原语，剩下的是"把地址规划想清楚 + 不踩到厂商正在用的区域"。

## 12. 2026-12-11 地址空间测绘：卡侧窗口在哪

### 12.1 只读扫描（128 个 64 KiB 块，从 internal 基址起 8 MiB）

  0x4007d1000  1111111111111111111111111111117#####84452735########626446274452
  0x400bd1000  7355273552######################################################

图例：. 全零 / 1-9 部分非零 / # 90%+ 非零。**整段 8 MiB 都被占用**，没有明显的空洞。

### 12.2 缓冲落点：驱动与厂商走的是两套分配器

| 分配者 | 返回地址 |
|---|---|
| 我们的连续缓冲（rkep ioctl 0x30）| 4096 B -> 0xffc7f000；6 MiB -> **0xff000000** |
| 厂商 runtime 的缓冲（exec_params 里给的）| **0x4_007d1000 / 0x4_00dd2000 / 0x4_00e22000** |

厂商 API 库里出现过 /dev/dma_heap/system、/dev/ion、Alloc Buffer-Id / dma_buffer_fd 等字符串，
说明**它的缓冲来自 dma-heap/ION，而不是 rkep 驱动的 dma_alloc_coherent**。两者给出的物理地址落在不同区间（0x4_ vs 0xff）。

### 12.3 由此解释 P4b 的 EFAULT

to-bus 的目标必须是**卡能寻址的窗口**（0x4_00xxxxxx 这一族）；我们自己的 0xffxxxxxx 缓冲不在窗口内，
所以 ioctl 直接返回 EFAULT。而 P4c 之所以成功，正是因为目标 0x4007d1000 在窗口内。

### 12.4 对 loader 的直接结论

1. 传输原语已齐（读/写窗口内地址都已验证）；
2. **要放我们自己的镜像，必须先拿到一块"0x4_ 窗口内"的缓冲**——目前不知道 rkep 是否提供这种分配；
3. 候选路径：a) 用 dma-heap 分配并取得其物理地址（用户态拿 phys 通常需要导出方支持）；
   b) 查 rkep 是否有把外部 dma-buf 映射进窗口的接口；c) 复用 runtime 已分配的缓冲（但那就不是自写装载了）。

这是当前唯一挡在"自写装载"前面的具体问题。

## 13. 2026-12-11 关键：厂商如何把缓冲变成"卡能寻址的地址"

### 13.1 证据链（全部来自二进制里的可见字符串）

librknn3_api_rkcp.so：

  /dev/dma_heap/system, system-dma32, system-uncached, system-uncached-dma32
  Alloc Buffer-Id=0x%lx dma_buffer_fd=%d size=%zu alloc_fds_.size()=%zu
  Try allocate from dma_buf_heap failed, fallback to ion.

rknn3_transfer_proxy：

  fd-pass sendmsg / fd-pass recvmsg       （把 dma-buf 的 fd 传给 proxy）
  fill_sgt_from_pagemap                   （用 pagemap 把用户页翻成物理页）
  Failed to open /proc/self/pagemap. Root needed!
  phys_descs=0x%llx / tobus ... bus_phys=0x%llx / frombus ... src_phys dst_phys
  virtual_to_physical / phys_mm_alloc / pcie_dma_buf

### 13.2 归纳出的完整链条

  1. api 侧用 dma-heap 分配缓冲（拿 fd）
  2. fd 经 unix socket 传给 proxy（SCM_RIGHTS）
  3. proxy 用 /proc/self/pagemap 把该缓冲翻成物理页表（fill_sgt_from_pagemap）
  4. 物理地址直接作为 bus_paddr / local_paddr 交给 rkep 的 DMA ioctl

⇒ **所谓"卡侧地址 0x4_xxxxxxxx"就是 dma-heap 缓冲的物理地址**；
   我们的 rkep 连续缓冲落在 0xffxxxxxx，是因为它来自驱动自己的 dma_alloc_coherent（另一个 zone），
   而 EP 的可寻址窗口只覆盖 0x4_ 那一段——这就是 P4b 报 EFAULT 的真正原因。

### 13.3 对我们 loader 的结论

| 事项 | 结论 |
|---|---|
| 需要在窗口内放镜像 | 必须用 dma-heap（或等价的、落在 0x4_ zone 的）缓冲 |
| 如何拿到它的物理地址 | /proc/self/pagemap —— **需要 root** |
| 我们当前身份 | 非 root，所以这一步做不了 |
| 可行路径 | loader 以 root 运行（与 vendor proxy 同权限模型），其余原语我们已全部验证 |

也就是说：**自写 loader 的技术路线已经完全清楚，唯一门槛是"以 root 运行 + pagemap 取物理页"，
而这正是厂商 proxy 自己的做法**。

## 14. 2026-12-11 收尾：可达窗口是有界的；pagemap 路线走不通

### 14.1 dma-heap + pagemap 不行

按第 13 节的推断试了 dma-heap 路线：分配成功、mmap 成功（fd_flags 必须是 O_RDWR），
但 **pagemap 对该映射报 not present**：

  raw entry for va 0x7e1ab0a7f000 = 0x0080000000000000   （bit55 soft-dirty，bit63 present=0）

dma-buf 的映射不是普通匿名页，pagemap 拿不到 PFN（踩页也无效）。所以"用户态自己把 dma-heap 缓冲翻成物理地址"这条路**不通**。

### 14.2 可达窗口有边界（决定性）

| 地址 | from-bus 读 |
|---|---|
| 0x4007d1000（internal）| 成功 |
| 0x400e22000（io1）| 成功（读回模型输出，逐字节一致）|
| 0x400fd1000 | 成功 |
| **0x4010b000** | **EFAULT（不可达）** |

而写方向同理：向 0xffxxxxxx（主机本地 dma_addr，P4b）与向窗口外地址都会 EFAULT。

⇒ **卡能 DMA 到的地址区间由运行时/固件建立，不是整个 0x4_ 空间**；"扫描找空闲卡内存"这条路走不通（窗口外直接不可达）。

> **2026-12-13 收窄（C-1812）**：上表只说明**我们自己的** `CONTINUOUS_BUFFER_ALLOC` 缓冲落不到 `0x4_` 窗口外，**不是卡的地址空间边界**。厂商实际使用的卡侧地址在 `0x5_40xxxxxx`（`ep_phy = 0x5409daac0` / `0x540a1ab40`），且是固定常量。因此"卡侧内存不可达"这个措辞过强：准确说法是"**我们拿不到一块属于自己、且卡侧愿意接受的卡内存**"，而不是"卡侧地址不可达"。

### 14.3 结论：自写装载还差"卡侧内存的分配权"

| 已有 | 缺的 |
|---|---|
| 打开设备、虚拟 id、DMA 缓冲分配、BAR mmap | **一块属于我们、且在可达窗口内的卡内存** |
| from-bus 读（含读回模型输出）| 获取它的途径（见下）|
| to-bus 写（内容中性验证）| |

获取路径只有三条：

1. **复用 vendor 已分配的缓冲**（我们能读能写，P4c 已验证）——但要知道哪块空闲、哪块在用；
2. **走 proxy/固件的分配协议**：二进制里可见 rkep_mem_coherent_alloc / cc_kernel_api_get_rkep_mem / MSG_MEM_DESTROY(device_mem=0x%llx)，
   说明卡内存是固件分配的，需要实现这份协议（工作量与风险都大）；
3. **换更大的 BAR 窗口或重配 EP inbound**：驱动源码里没有现成接口，需改驱动/固件。

### 14.4 当前最现实的下一步

把 vendor 已分配的块**测绘清楚**（internal arena 6 MB 里哪些页在某次运行期间被写过），再挑一块"两次运行之间始终为零"的页做镜像存放试点——
这仍属"复用 vendor 分配"，但能在不改固件的前提下把"推镜像 + 触发"这条链走通。
