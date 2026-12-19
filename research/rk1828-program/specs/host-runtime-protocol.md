# RK1828 主机运行时协议说明

本文定义主机直接驱动 RK1828 PCIe 加速卡的最小完备协议。客户端无需依赖厂商 `librknn3_api.so` 与 `rknn3_transfer_proxy`，仅经 `/dev/pcie-rkep-*` 字符设备即可完成建连、装载、执行、回读与释放。

本文全部字段均经固件 `subsoc_os`（加载基址 `0x540080000`）、内核驱动 `pcie-rkep` 3.3.1 源码及硬件删减实验（`t4-2`、`m1-batch-2`）交叉核实。

## 1. 协议分层与架构边界

主机与板卡之间的运行时交互划分为四个正交层次。下层仅提供字节通道与同步原语，上层承载远程过程调用（RPC）与模型容器语义。

1. **驱动与内存映射层**：通过 `/dev/pcie-rkep-0000:02:00.0` 执行 `BAR0` 映射、虚拟通道号分配、一致性直接内存访问（DMA）缓冲管理、配置空间读写与块传输。
2. **任务环与门铃控制层**：通过 `BAR0` 任务页维护发送槽与接收槽描述符，结合 PCIe 配置空间外部本地总线接口（ELBI）握手触发固件 `cc_msg` 线程处理控制消息。
3. **传输帧与信封层**：在 `256 KiB` 环槽之上封装 `256 B` 外层 `SEND` 帧头与多槽分片，帧体内部承载 `128 B` 通用 RPC 信封。
4. **模型生命周期层**：通过 10 类最小必要操作码，依次完成会话握手、容器头加载、片上内存查询与灌装、网络初始化、输入输出张量读写、执行触发与会话释放。

## 2. 驱动与内存映射层契约

### 2.1 最小必要系统调用与映射

阶段 M1 实测（`M1-C1`）证明，主机仅需打开 `/dev/pcie-rkep-0000:02:00.0`（`O_RDWR`）并映射 `BAR0`（资源号 `1`，长度 `4 MiB` = `0x400000`）。

`BAR1`、`BAR2`、`BAR4`、`BAR5` 映射均非运行必需。其中 `BAR4` 映射端点 DesignWare DBI 从口，仅支持 `1 B`～`4 B` 单双字访问；对其执行 `32 B` AVX 宽读会触发 PCIe Completer Abort（`err_event[0x19]` 递增，见 `C-1863`、`C-1864`），客户端禁止映射或宽读 `BAR4`。

设备文件上的 `lseek + read/write` 由驱动 `pcie_rkep_read` 与 `pcie_rkep_write` 直接转发至 PCIe 配置空间。因 `pcie_rkep_fops.fsync` 为空指针，配置空间写后无需调用 `fsync`。

### 2.2 最小必要 ioctl 集合

客户端全生命周期仅使用以下 8 个 `ioctl` 命令，`GET_VERSION`（`0x80045000`）与 `OBJ_INFO_SYNC`（`0x40045014`）均已实测删去：

| 命令名称 | 十六进制编号 | 参数结构（小端） | 最小协议用途 |
|---|---|---|---|
| `PCIE_EP_SET_MMAP_RESOURCE` | `0x40045006` | `i32 res_id`（固定传 `1`） | 指定下一次 `mmap` 映射 `BAR0` |
| `PCIE_EP_REQUEST_VIRTUAL_ID` | `0x80045010` | `i32 vid`（入参 `-1`，返回 `1`～`7`） | 申请空闲虚拟任务号 `vid` |
| `PCIE_EP_RELEASE_VIRTUAL_ID` | `0x40045011` | `i32 vid` | 在卡侧任务销毁确认后归还 `vid` |
| `PCIE_EP_CONTINUOUS_BUFFER_ALLOC` | `0xc0105030` | `{u64 dma_addr; u32 size; u32 pad}` | 分配 `256 KiB` 主机一致性 DMA 缓冲 |
| `SET_MMAP_RESOURCE_CONTINUOUS_BUFFER` | `0x40105032` | `{u64 dma_addr; u32 size; u32 pad}` | 指定下一次 `mmap` 映射该 DMA 缓冲 |
| `PCIE_EP_CONTINUOUS_BUFFER_FREE` | `0x40105031` | `{u64 dma_addr; u32 size; u32 pad}` | 在卡侧任务销毁确认后释放 DMA 缓冲 |
| `PCIE_EP_RAISE_IRQ_USER` | `0x40045012` | `i32 irq_idx`（固定传 `0`） | 在 ELBI 置位完成后唤醒卡侧消息线程 |
| `PCIE_EP_DMA_XFER_BLOCK` | `0x40205020` | `{u16 vir; u8 chn; u8 wr; u32 flag; u64 bus; u64 local; u32 size; u32 pad}` | 主机向卡侧发送槽执行块 DMA（`chn=1, wr=1`） |

## 3. 任务环与门铃控制层

### 3.1 BAR0 多通道几何与环描述符布局

固件 `cc_cmp_pcie` 模块支持 `vid = 1`～`7` 共 7 个独立任务通道。每个 `vid` 独占 `BAR0` 中一页（`4 KiB`）：

- **任务环基址**：`ring_base = 0x59000 + vid * 0x1000`（冷启动首客户端 `vid = 1` 对应 `0x5a000`；厂商后台代理驻留 `vid = 1` 时，自写客户端获配 `vid = 2`，对应 `0x5b000`）。
- **发送环数组**：`send_ring = ring_base + 0x20`，共 `n_send` 项，每项 `0x40 B`。
- **接收环数组**：`recv_ring = ring_base + 0x20 + n_send * 0x40`（固件 `0x54008bb64` 动态计算），共 `n_recv` 项，每项 `0x40 B`。
- **控制消息槽**：`msg_base = ring_base + 0x400`。

阶段 M1 实测（`M1-C2`）证明，将环槽从厂商默认的 `7 + 7 = 14` 块缩减为 **`n_send = 1`、`n_recv = 2`（共 3 块 `256 KiB` 缓冲，合计 `768 KiB`）** 即可稳定承载全部单槽与跨槽大回包（如 `0x40200 B` 的张量属性回包）。

环头（`ring_base + 0x00`～`0x1f`）与每个 `0x40 B` 槽描述符的字段定义如下：

| 结构与偏移 | 宽度 | 字段名 | 读写方与协议语义 |
|---|---|---|---|
| `ring_base + 0x00` | `u8` | `init` | 主机建连前写 `1`，任务销毁完成后清 `0` |
| `ring_base + 0x01` | `u8` | `ack` | 卡侧 `task_create` 完成写 `1`（`0x54008bf9a`），`task_destroy` 完成写 `0`（`0x54008c6d2`） |
| `ring_base + 0x03` | `u8` | `mode_flags` | 主机保持 `0`（主机侧分配一致性缓冲模式） |
| `ring_base + 0x08` | `u32` | `n_send` | 发送槽数量（最小 `1`） |
| `ring_base + 0x0c` | `u32` | `n_recv` | 接收槽数量（最小 `2`） |
| `ring_base + 0x10` | `u64` | `send_buf_size` | 单发送槽字节容量（固定 `0x40000`） |
| `ring_base + 0x18` | `u64` | `recv_buf_size` | 单接收槽字节容量（固定 `0x40000`） |
| `slot + 0x00` | `u64` | `rc_virt` | 主机虚拟地址，卡侧不读取，可保持 `0`（`M1-C2` 实测） |
| `slot + 0x08` | `u64` | `rc_phy` | 主机一致性缓冲 `dma_addr`，建连前由主机写入 |
| `slot + 0x10` | `u32` | `rc_size` | 接收槽由卡侧写入本次回包字节数 `used_len`；发送槽卡侧不读，无需写入 |
| `slot + 0x20` | `u64` | `ep_phy` | 卡侧缓冲总线地址（如 `0x5409daac0`），`task_create` 时由卡侧回填 |
| `slot + 0x28` | `u32` | `ep_size` | 发送槽由主机在每次块 DMA 后写入本次载荷字节数（卡侧 `0x54008c9b0` 读取） |
| `slot + 0x30` | `u32` | `seq_counter` | 发送槽单调递增序号 `0, 1, 2, ⋯⋯`（卡侧 `0x54008c94c` 严格校验） |
| `slot + 0x38` | `u8` | `state_flag` | 状态位：`0` 空闲，`2` 传输中，`1` 就绪待对端消费 |

### 3.2 ELBI 配置空间门铃握手与控制消息

固件硬件中断服务程序 `0x540099050` 仅唤醒等待队列，不置位消息标志数组；`cc_msg` 线程在 `0x54008dee0` 扫描的是 PCIe 配置空间 `0xe20`～`0xe3f`（映射至卡侧 `DBI + 0x200e20`）。因此主机每次向 `msg_base` 投递控制消息，必须按以下顺序执行：

1. 将消息载荷逐字节写入 `msg_base + 0x0d` 起的位置（注意载荷起始偏移为非对齐的 `+0x0d`），再写入 `+0x00 = u32 type`、`+0x04 = u32 vid`、`+0x08 = u32 payload_len`，最后写 `+0x0c = u8 1`（就绪标志）。
2. **获取 ELBI 硬件互斥锁**：经设备 `fd` 轮询读取配置空间 `0xe10` 直至为 `0`，写入 `u32 vid`，并回读确认 `0xe10 == vid`。
3. **置位通道标志位**：读取配置空间 `reg = 0xe20 + 4 * (vid >> 5)`，确认 `bit = 1 << (vid & 0x1f)` 为 `0` 后写回 `cur | bit`。
4. 调用 `ioctl(fd, PCIE_EP_RAISE_IRQ_USER, &0)` 唤醒卡侧，随后轮询等待 `msg_base + 0x0c == 0` 且配置空间 `reg` 的 `bit` 位清零（卡侧 `0x54008df70` 消费后自动清零标志位并向 `0xe10` 写 `0` 释锁）。

客户端仅使用以下 3 条控制消息，**严禁发送 `service_id = 2, cmd = 2`（`MSG_DEINIT_SRV_SERVER`）**——静态反汇编证实该命令会调用 `0x54008b6b0`（`cc_cmp_pcie_deinit`），关闭卡侧整个 PCIe 子系统直至整机断电：

- **创建任务（`type = 1`）**：载荷长度 `0`，额外等待 `ring_base + 0x01 == 1`，随后从 `send_ring + 0x20` 读取卡侧回填的 `send0_ep_phy`。
- **绑定或切换 `NNService` 通道（`type = 3`）**：载荷为 `12 B` 小端 `{u32 service_id = 2, u32 cmd = 1, u32 target_vid}`。固件 `NNService`（`0x5401beb76`）为单例接收线程 `recvThread`（`0x5401c8186`），每轮非阻塞轮询当前 `task_id`；建连后传 `target_vid = vid` 即可将接收线程切换至当前通道。
- **硬件同步销毁任务（`type = 2`）**：会话结束时，先发 `type = 3` 将 `NNService` 切回驻留通道（若 `BAR0 + 0x5a000 == 1` 且 `0x5a008 > 0` 则传 `1`，否则传空通道 `0`）并等待 `20 ms`；再将 `ring_base + 0x01` 置 `1`，发送 `type = 2`（载荷长度 `0`），**等待 `ring_base + 0x01` 被固件 `0x54008c6d2` 清零为 `0`**。仅在该硬件屏障确认后，才允许清零 `ring_base + 0x00`、调用 `CONTINUOUS_BUFFER_FREE` 与 `RELEASE_VIRTUAL_ID` 并关闭 `fd`；若屏障超时，进程必须进入 `HOLD` 保活，禁止提前释放已登记的 DMA 缓冲。

## 4. 传输帧与 RPC 信封层

### 4.1 外层 SEND 帧与多槽分片

每条应用消息由 `256 B`（`0x100 B`）外层 `SEND` 帧头与长度 `total_len` 的帧体组成（固件构造函数位于 `0x5401d0084`）：

| 偏移 | 宽度 | 字段名 | 取值与校验规则 |
|---|---|---|---|
| `+0x00` | `4 B` | `magic_str` | 固定 `b"SEND"`（小端 `0x444e4553`） |
| `+0x04` | `i32` | `session_id` | 非负 31 位有符号会话标识，取值范围 `0`～`0x7fffffff`（固件 `TransferServer::send` 在 `0x5401d0026: lw` 与 `0x5401d0042: bltz` 拒绝最高位为 `1` 的负值，并在 `0x5401d00ae` 原样回显）；**每次新建会话必须分配新值，500 ms 内严禁复用**（`0x5401c9cd6` 收到 `MSG_FINISH` 后休眠 `500 ms` 再按 `session_id` 销毁活动上下文） |
| `+0x08` | `u32` | `hdr_magic` | 固定 `0x000caffe` |
| `+0x0c` | `u32` | `total_len` | 内部 RPC 帧体总字节数；`0` 表示 `MSG_FINISH` 会话关闭通知（无回包） |
| `+0x10` | `u32` | `checksum` | 未启用校验时固定为 `0` |
| `+0x14` | `u32` | `inv_magic` | 固定 `0xbbb1baac`（即 `~0x444e4553`，`0x5401d0104: not`） |
| `+0x18` | `u64` | `msg_id` | 发送方单调帧计数：主机从 `0` 递增；**固件回包取自卡侧全局静态计数器 `0x540328968`（跨会话单调递增 `+1`，非主机 `msg_id` 回显）** |
| `+0x20` | `u32` | `flags` | 固定 `0` |
| `+0x24` | `u32` | `first_slice_len` | 首槽携带的帧体字节数 `min(total_len, 0x3ff00)` |
| `+0x28`～`+0xff` | `216 B` | `reserved` | 全 `0` 填充 |

当 `total_len > 0x3ff00`（例如 `2 MiB` 权重块，`total_len = 0x200100`）时：首笔块 DMA 发送 `0x100 B` 帧头 + 前 `0x3ff00 B` 帧体（满 `0x40000 B`）；剩余帧体按每笔至多 `0x40000 B` 连续执行裸数据块 DMA，**续传分片不重复 `256 B` 帧头**。每笔发送须写 `state_flag = 2` -> 执行 `DMA_XFER_BLOCK` -> 写 `ep_size` 与 `seq_counter` -> 写 `state_flag = 1` -> 等待卡侧将 `state_flag` 清零后再复用 `send_slot[0]`。

回包按相同规则在 `recv_ring[0..n_recv-1]` 上顺序拼装：当某槽 `state_flag == 1` 时读取前 `rc_size` 字节并将 `state_flag` 清 `0`，直至累计字节数达到 `0x100 + rep_total_len`。

### 4.2 内层通用 RPC 信封

所有 `total_len > 0` 的帧体均以 `128 B`（`0x80 B`）RPC 信封起始（`librknn3_api.so` `0xc4f07`，固件校验点 `0x5401c81fa`）：

- `+0x00`（`u32`）：`rpc_magic = 0x05019d62`。
- `+0x04`（`u32`）：`proto_ver = 0x01352891`。
- `+0x08`（`u64`）：`ctx_handle`。首条 `MSG_CONTEXT_INIT` 请求填 `0xffffffffffffffff`，后续所有请求填入首条回包 `+0x08` 返回的卡侧上下文指针，回包亦原样回显该句柄。
- `+0x24`（`u32`）：`rpc_seq`。会话内从 `1` 递增的调用序号，固件回包在 `+0x24` 原样回显。
- `+0x30`（`u32`）：`sub_ver = 0x01352891`。
- `+0x34`（`u32`）：`opcode`。固件回包恒满足 `rep_opcode == req_opcode + 1`。
- `+0x38`（`u64`）：`body_len`，等于外层 `SEND` 头的 `total_len`。
- 其余字节（`+0x10`～`+0x23`、`+0x28`～`+0x2f`、`+0x40`～`+0x7f`）全 `0`。

## 5. 模型装载与执行生命周期

### 5.1 容器拆分规则

RK1828 模型由 `.rknn` 与 `.weight` 两个现成容器文件组成：

- **`.rknn` 容器**：首 `4 B` 为 `b"RKNX"`，偏移 `+0x40` 处的 `u64` 为头部长度 `hdr_len`（如 MobileNet 为 `0x9e0`，自建 S0 容器为 `0x898`）。`rknn[:hdr_len]` 为网络描述头，经 `MSG_LOAD_NETWORK` 下发；`rknn[hdr_len:]` 以 `b"NNRV"` 起始，为 NPU 指令流，经 `MSG_MEM` 写入卡侧 `cmd_mem_handle`。
- **`.weight` 容器**：首 `6 B` 为 `b"RKNX-W"`，整文件按每块至多 `2 MiB`（`0x200000 B`）经 `MSG_MEM` 顺序写入卡侧 `weight_mem_handle`。

### 5.2 最小必要 RPC 序列

阶段 M1 实测（`M1-C3` 通过、`M1-C4` 阴性边界阻断）确定了不可再删的 10 类报文（9 个 RPC 操作码 + `MSG_FINISH`）。其中 **步骤 4 `MSG_IOCTL(cmd = 0x00)` 必须在步骤 5 `MSG_IOCTL(cmd = 0x04)` 之前执行**：固件在 `0x5401c6b4e`～`0x5401c6b5a` 处初始化上下文输入输出计数，若跳过步骤 4（`M1-C4`），后续 `MSG_MEM` 快速路径 `0x5401bedec` 返回错误并在 `0x5401c8488` 跳过发送槽释放。

1. **`0x00` `MSG_CONTEXT_INIT`（`body_len = 0x100`）**：`+0x80` 写入 `16 B` 协议指纹 `a2ee7986fc0801d14ecb8ad42c2ed9fa`（固件 `0x5401c97ee` 校验），`+0x90` 写入以 `\0` 结尾的客户端版本串。回包 `0x01`：`+0x80` 处 `i32 status == 0`，从 `+0x08` 提取 `u64 ctx_handle`。
2. **`0x06` `MSG_LOAD_NETWORK`（`body_len = 0xff + hdr_len`）**：`+0xc0` 写 `u32 hdr_len`，`+0xd0` 起写入 `rknn[:hdr_len]`，末尾保留 `0x2f B` 零填充。回包 `0x07`：`+0x80` 处 `i32 status == 0`。
3. **`0x08` `MSG_SETUP_MODEL_MEMORY`（`body_len = 0xc0`）**：`+0x80` 写 `i32 priority = 0`，`+0x84` 写 `u32 timeout = 0`，`+0x88` 写 `u32 core_mask`（单核传 `0x1`），`+0x8f` 写 `u8 1`。回包 `0x09`：`+0x80` 处 `i32 status == 0`。
4. **`0x11` `MSG_IOCTL(cmd = 0x00)`（查询张量属性并完成固件 IO 状态初始化，`body_len = 0xc0`）**：`+0x80` 写 `u32 0`。回包 `0x12`（`body_len = 0x40100`，跨 2 个接收槽到达）：`+0x80` 为 `i32 status == 0`，`+0x94` 为 `u32 n_inputs`，`+0x98` 为 `u32 n_outputs`。输入项基址 `0xa4 + i * 0x200`，输出项基址 `0x200a4 + j * 0x200`（固件 `0x5401c6f60` 按 `#pragma pack(1)` 序列化）：`entry + 0x04` 为 `256 B` 名称，`+0x104` 为 `u8 n_dims`，`+0x105` 为 `16 × u32 shape`，**`+0x145` 为 `u64 aligned_size`**，`+0x14d` 为 `u32 n_stride`，`+0x151` 为 `16 × u32 stride`，**`+0x199` 为 `i32 core_id`**，`+0x19d` 为 `u8 layout`（`0` 未定义、`1` NCHW、`2` NHWC、`3` NC1HWC2），`+0x19e` 为 `u8 dtype`（`0` FP32、`1` FP16、`2` INT8、`3` UINT8），`+0x19f` 为 `u8 qnt_type`，`+0x1a0` 为 `f32 scale`，`+0x1a4` 为 `i32 zero_point`。
5. **`0x11` `MSG_IOCTL(cmd = 0x04)`（查询卡侧指令与权重内存句柄，`body_len = 0xc0`）**：`+0x80` 写 `u32 4`。回包 `0x12`：`+0x80` 为 `i32 status == 0`，`+0x90` 为 `u32 n_cores`；每核步长 `0x80`（首核基址 `+0x9c`），依次为 `u64 cmd_mem_handle`（`+0x9c`）、`u64 cmd_mem_size`（`+0xa4`）、`u64 weight_mem_handle`（`+0xac`）、`u64 weight_mem_size`（`+0xb4`）。
6. **`0x24` `MSG_MEM` 写入（`mode = 1`，`body_len = 0x100 + chunk_len`）**：`+0x80` 写 `u64 host_tag`，`+0x88` 写 `u64 dev_mem_handle`，`+0xa0` 写 `u64 chunk_len`（`<= 0x200000`），`+0xa8` 写 `u64 dst_offset`，`+0xb0` 写 `u32 1`，`+0x100` 起写入原始字节。回包 `0x25`（`body_len = 0x100`）。依次灌装 `rknn[hdr_len:]` 与 `.weight`。
7. **`0x0a` `MSG_NETWORK_INIT`（`body_len = 0x80`）**：仅信封头。回包 `0x0b`：`+0x80` 处 `i32 status == 0`。
8. **`0x20` `MSG_MEM_CREATE`（`body_len = 0xc0`）**：按步骤 4 取得的每个输入、输出张量，在 `+0x80` 写 `u64 aligned_size`、`+0x88` 写 `u64 host_tag`、`+0x90` 写 `u32 flags = 1`、`+0x94` 写 `i32 core_id`。回包 `0x21`（`body_len = 0x100`）：`+0x98` 处 `i32 status == 0`，`+0x88` 返回 `u64 dev_mem_handle`。随后通过步骤 6 的 `0x24`（`mode = 1`）写入输入张量字节。
9. **`0x0f` `MSG_RUN`（`body_len = 0xbf + 8 * (n_inputs + n_outputs)`）与输出回读**：`+0x88` 写 `u32 n_inputs`，`+0x8c` 写 `u32 n_outputs`，`+0x90` 写 `i32 shape_id = 0`，`+0xa0` 起连续写入全部输入、输出 `u64 dev_mem_handle`。回包 `0x10`：`+0x80` 处 `i32 status == 0`。随后发送 `0x24` `MSG_MEM` 读取（`mode = 2`，`body_len = 0x100`，`+0x88 = out_handle`、`+0xa0 = chunk_len`、`+0xa8 = src_offset`、`+0xb0 = u32 2`），从回包 `0x25` 的 `rep_body[0x100 : 0x100 + chunk_len]` 取出输出字节。
10. **资源释放序列**：对每个自建张量缓冲发送 `0x22` `MSG_MEM_DESTROY`（`body_len = 0x100`，`+0x80 = dev_mem_handle`，回包 `0x23` `+0x80 == 0`）；发送 `0x02` `MSG_DEINIT`（`body_len = 0x80`，回包 `0x03` `+0x80 == 0`）；发送外层 `SEND(total_len = 0)`（`MSG_FINISH`，无回包）；最后执行第 3.2 节的 `type = 3` 通道归位与 `type = 2` 任务销毁硬件屏障。

已实测证明可安全删去的 6 条厂商附加 RPC 为：`0x15`（查询固件 SDK 版本串）、`0x11/cmd=0x0c`（查询板卡内存统计）、`0x11/cmd=0x09`（查询性能统计）、`0x11/cmd=0x0a`（查询权重内存统计）、`0x11/cmd=0x10`（查询扩展属性）及 `0x2e`（自定义算子插件检查）。

### 5.3 多输入、大回包、多核与单客户端互斥扩展契约

针对泛化容器与长跑健壮性要求，客户端补充以下四项静态核实契约：

1. **多输入 `0x0f` `MSG_RUN` 前缀偏移表**：静态反汇编 `librknn3_api.so`（`rknn3_run` `0x7e560`～`0x7e585`）证实，在 `+0xa0` 连续写入 `(n_inputs + n_outputs)` 个 `u64 dev_mem_handle` 之后，`+0xa0 + 8 * (n_inputs + n_outputs)` 起还需依次写入 `n_inputs` 个 `u32` 输入累计字节偏移（第 `0` 项为 `0`，第 `i` 项为前 `i` 个输入张量 `aligned_size` 之和）。当 `n_inputs >= 2` 时，报文总长为 `0xbf + 8 * (n_inputs + n_outputs) + 4 * n_inputs`。
2. **跨槽大回包（`> 256 KiB`）严格序号保序**：静态反汇编 `cc_cmp_pcie_get_buff`（`0x4134e7`）证实，卡侧向多个接收槽并发回写大包时，会在 `recv_ring + sl * 0x40 + 0x30` 写入单调递增的 `u32 recv_seq`（`0, 1, 2, ⋯⋯`）。客户端默认配置 `n_recv = 7`（突发接收窗口 `1.75 MiB`，单次 `MSG_MEM` 读块上限 `1.5 MiB`），每次仅消费 `state_flag == 1` 且 `slot_seq == expected_recv_seq` 的槽位，避免环形回绕时乱序拼接。
3. **多核 `core_mask` 指令与权重切分**：`0x08` `MSG_SETUP_MODEL_MEMORY` 的 `+0x88` 支持传入 `0x1`、`0x2`、`0x4`、`0x8` 及其位掩码组合。当 `MSG_IOCTL(cmd = 0x04)` 返回 `n_cores > 1` 且多核 `cmd_mem_size` 之和覆盖完整指令流时，客户端按各核 `cmd_mem_size` 与 `weight_mem_size` 顺序切分并分别写入对应核句柄。
4. **单客户端互斥与超时排空**：因固件 `NNService` 接收线程为单例，客户端在分配一致性缓冲前必须先获取主机非阻塞文件锁 `/tmp/rk1828-host-client.lock`，并扫描 `BAR0` 确认无活跃的 `vid >= 2` 通道；若 RPC 等待发生超时，关闭前须排空滞后回包，再执行 `MSG_MEM_DESTROY` 与 `type = 2` 硬件销毁屏障。

## 6. 最小必要集合语义与证据等级表（M2）

下表汇总最小必要协议集合中全部要素的语义解释、已排除冗余对照及证据等级（仅采用“实测”与“静态”两级硬证据，无悬空“推断”项）：

| 协议要素 | 精确位置或编号 | 语义解释与不可删原因 | 已验证删去的冗余对照 | 证据等级与出处 |
|---|---|---|---|---|
| `BAR0` 映射 | `SETRES(1)` + `mmap(4 MiB)` | 承载任务环、控制消息槽与 `err_event` 状态区 | 删去 `BAR1`、`BAR2`、`BAR4`、`BAR5` 映射（`M1-C1`） | 实测（`m1-batch-2` `M1-C1`）+ 静态（`pcie-rkep.c`） |
| `obj_info` 内核基址同步与环槽 | `OBJSYNC`、`REQVID`、`ALLOC`、`SETCONT`（`1` 发 + `2` 收） | `pcie-rkep.c:1578` 上电默认 `obj_info = bar0 + 0`，冷启动无代理时须调一次 `OBJSYNC`（`pcie-rkep.c:1018` 读 `ELBI USER5` 切至 `bar0 + 0x58000`），否则 `RAISE_IRQ_USER` 写错偏移；稳态下因代理已调过故幂等 | 删去 `GETVER`，将 `7+7` 槽缩至 `1+2` 槽（`M1-C2`） | 静态（`pcie-rkep.c:376,1018,1371,1578`）+ 实测（`t4-2`、`m1-batch-2`） |
| 环槽关键字段 | `init=1`、`rc_phy`、`ep_size(+0x28)`、`seq_counter(+0x30)`、`state_flag(+0x38)` | 卡侧按 `seq_counter` 严格保序，从 `+0x28` 取收包长度并做缓存失效 | 删去 `4,096` 次单字节清零、`rc_virt(+0x00)` 与发送槽 `rc_size(+0x10)` 双写 | 实测（`m1-batch-2` `M1-C2`）+ 静态（`0x54008c94c`、`0x54008c9b0`） |
| ELBI 配置空间门铃握手 | `fd` 读写 `0xe10`（锁）+ `0xe20`（位图）+ `RAISE(0)` | `0x54008dee0` 仅扫描 `0xe20..0xe3f`；缺此步导致 7 次 `NO_CREATE_ACK` | 删去配置空间写后的无效 `fsync(fd)`（`M1-C1`） | 实测（`t4-2`、`m1-batch-2`）+ 静态（`0x45766a`、`0x54008dee0`） |
| 控制消息建连与绑定 | `msg_base` `type=1`（create）+ `type=3 <2,1,vid>` | 分配卡侧 `ep_phy` 并切换 `NNService` 单例 `recvThread` 轮询 `vid` | 无需重启 `rknn3.service`，与驻留 `vid=1` 代理无冲突共存 | 实测（`m1-batch-2` 连续切换）+ 静态（`0x5401bebb0`、`0x5401c819c`） |
| 硬件同步销毁屏障 | `type=3 <2,1,other>` + `type=2` 等 `ring_base+1 == 0` | 固件 `0x54008c6d2` 释放卡侧缓冲后清零 `+0x01`，防止主机提前释放 DMA 页；严禁发 `cmd=2`（`0x54008b6b0` 关停整卡 PCIe） | 替代冷启动一次性 `HOLD`，实现零断电重复运行与厂商健康回归 | 实测（`m1-batch-2` 5 轮释放 + post-health）+ 静态（`0x54008c520`） |
| 外层 `SEND` 帧与相关性 | `0x000caffe`、`0xbbb1baac`、`session_id`、全局单调 `msg_id` | 承载 `256 KiB` 多槽分片；回包原样回显 `session_id`，`msg_id` 由卡侧全局单调递增 `+1` | 无需填充主机侧未初始化栈尾部字节 | 实测（`m1-batch-1/2`）+ 静态（`0x5401d0084`、`0x540328968`） |
| 内层 RPC 信封 | `0x05019d62`、`0x01352891`、`ctx_handle`、`rpc_seq`、`opcode` | 卡侧校验魔数与上下文指针，回包满足 `rep_seq == req_seq` 且 `rep_op == req_op + 1` | 无冗余头字段 | 实测（`t4-2`、`m1-batch-2`）+ 静态（`0x5401c81fa`、`0xc4f07`） |
| 模型装载前置属性查询 | `0x00 -> 0x06 -> 0x08 -> 0x11(cmd=0) -> 0x11(cmd=4) -> 0x24 -> 0x0a` | `cmd=0` 除返回 `#pragma pack(1)` 张量属性外，还在固件内初始化 IO 计数；删去即在 `0x24` 阻塞 | 删去 `0x15`、`0x11(0x0c/0x09/0x0a/0x10)`、`0x2e` 共 6 类诊断查询（`M1-C3`） | 实测（`M1-C3` 通过 vs `M1-C4` 阻断）+ 静态（`0x5401c6b4e`、`0x5401c8488`） |
| 推理、回读与会话收尾 | `0x20 -> 0x24(写) -> 0x0f -> 0x24(读) -> 0x22 -> 0x02 -> SEND(0)` | 分配卡侧张量内存、触发 NPU 执行、回读结果并归还卡侧会话与内存句柄 | 单次推理总报文组数由 `24` 组压缩至 `18` 组（单权重块模型为 `17` 组） | 实测（`m1-batch-2` `M1-C3` 命中 `0x15ad8318e64ce586`） |

## 7. 两阶段 PCIe RAM 固件装载协议

冷启动上电后，RK1828 板卡停留在片上 MaskROM，必须由主机通过两阶段 RAM 启动协议将未修改的固件镜像 `/lib/firmware/rknn3_rk1820.img`（总长 `3,205,649 B`，`SHA256 = fb911b6d9c33f8fbe74600ab66a28a8fb1e34ef924787cb080273b30fb9da7e5`）装入卡侧 DDR 并启动 RT-Thread，全程不触碰卡上非易失存储。

### 7.1 镜像结构与前置幂等保护

外层 `RKFW` 头（`0x00`～`0x65`）封装两段载荷：

- **`LDR` 引导段**（偏移 `0x66`，长度 `0x21987 B`，`rc4_flag = 1`）：含 2 个 `471` 项（`UsbHead` `2,048 B`、`rk1820_ram_boot_ddr_` `79,872 B`）、`0` 个 `472` 项及 3 个 `Loader` 项（`FlashHead` `2,048 B`、`FlashData` `28,672 B`、`FlashBoot` `24,576 B`）。
- **`RKAF` 分区包**（偏移 `0x219ed`，长度 `0x2ed004 B`）：含 `parameter`（`504 B`）、`subsoc_os`（LBA `0x2000`，`2,300,960 B`）、`node2_os`（LBA `0x6000`，`632,864 B`）与 `node4_os`（LBA `0xa000`，`125,472 B`）。

厂商 `pcie_upgrade_tool` 在固件已就绪时直接读取 `0x7ffc0 - 0x58000 = 0x27fc0` 而缺乏前置检查（见 `C-1870`）。自写装载器 `tools/rk1828_fw_loader.py` 在打开设备后优先读取 `BAR0 + 0x58000`：若 `magic == 0x524b4550` 且 `(devmode >> 16) == 0x20`（`RKEP_SMODE_APPRDY`），则同步 `PCIE_EP_OBJ_INFO_SYNC` 并校验 `BAR2 + 0x40000` 启动日志后直接幂等返回，零 `BAR0` 写入、零 DMA 分配。

### 7.2 阶段一（MaskROM 至 MiniLoader）与阶段二（RAMDisk DMA 至就绪）

当板卡处于 MaskROM（`BAR0 + 0x7ffc0` 低 16 位为 `0x0000` 或 `0x5045`，且 RK1828 上 ELBI `tag == 0x0000` 走非 ELBI 分支）时，装载序列如下：

1. **阶段一（`0x0471` 装载）**：依次将 `UsbHead` 与 `rk1820_ram_boot_ddr_` 写入 `BAR0 + 0x1000`，并向 `BAR0 + 0x7ffc0` 写入 `64 B` 请求包（魔数 `0x4b52` `“RK”`，`addr = (0x1200000000 + 0x1000) >> 8 = 0x12000010`，`size = item_len`，`cmd = 0x0471`），每次轮询 `BAR0 + 0x7ffdc` 直至 `bit 0 == 1` 且 `val >> 3 == 0`。两项发完后轮询 `BAR0 + 0x7ffc0` 低 16 位变为 `0x4c42`（`“BL”`），随后关闭描述符。
2. **阶段二握手与缓冲分配**：重新打开设备并分配 1 块 `1 MiB` 一致性 DMA 缓冲（由 `finally` 块保证 `munmap` 与 `CONTINUOUS_BUFFER_FREE`）。向 `BAR0 + 0x7ffc0` 发送魔数 `0x4c42`（`“BL”`）命令 `0xffa7`，校验 `BAR0 + 0x7ffa0` 低 16 位 `ack_tag == 0xffa7`，从 `BAR0 + 0x7ffb0` 读取 64 位卡侧接收物理地址 `transfer_addr`（单块上限 `128 KiB`）；再发 `0xffa4` 读取 `flash_storage`。
3. **IDB、GPT 与三核固件流式 DMA（`0xffa5`）**：因 `LDR` 的 `rc4_flag == 1`，对 3 个 `Loader` 项按每扇区 `512 B` 执行密钥 `7c4e0304550509072d2c7b38170d1711` 的 RC4 变换得到 `55,296 B` 明文 `idb`（首 `4 B` 为 `b"RKNS"`），向 LBA `0x40` 与备份 LBA `0x440` 各写入一份；随后发送 `0xffa4` 从 `BAR0 + 0x7ffa8` 读取总扇区数，依据 `parameter` 生成与 `pcie_upgrade_tool` 逐字节一致的主 GPT（LBA `0x0`，`34` 扇区 = `17,408 B`）和备份 GPT（LBA `total - 33`，`33` 扇区 = `16,896 B`）；最后按每块 `128 KiB`（尾块零填充对齐 `512 B` 扇区）依次灌装 `subsoc_os`、`node2_os`、`node4_os`。每块均先调 `PCIE_DMA_CACHE_FLUSH`，再调 `PCIE_EP_DMA_XFER_BLOCK`（`chn = 1, wr = 1, block.bus_paddr = transfer_addr, block.local_paddr = coherent_phys`），随后发 `cmd = 0xffa5` 提交目标 LBA 与扇区数。
4. **内存启动复位与就绪握手（`0xffff`）**：发送 `cmd = 0xffff` 触发卡侧 `MemBoot` 启动，释放 `1 MiB` 一致性缓冲并关闭会话；重开只读观测会话，轮询 `BAR0 + 0x58000` 直至 `magic == 0x524b4550` 且 `submode == 0x20`，调用 `PCIE_EP_OBJ_INFO_SYNC` 同步内核 `obj_info` 指针，并校验 `BAR2 + 0x40000` 的 `ulog`（`magic == 0x52424248` `“HBBR”` 且存在非空启动日志）。

### 7.3 未初始化 BAR0 通道页、`core_mask` 与冷启动 `NNService` 时序约束

- **未初始化 `BAR0` 通道页**：上电实测表明固件 `subsoc_os` 启动时不会清零未使用的 `BAR0 + 0x59000 + vid * 0x1000` 页（例如未使用页可残留启动 DDR 字符串或首字节为 `0x01` 的指令字）。只有满足 `1 <= n_send <= 7`、`1 <= n_recv <= 7` 且 `send_buf_size == recv_buf_size == 0x40000` 的页才代表本轮启动后由主机初始化过的任务环；客户端在建连时必须先对本通道环头、描述符与 `msg_base` 执行 32 位写清零，防止残留字节污染 `mode_flags(+0x03)`。
- **`core_mask` 连续位与核数一致性**：`librknn3_api.so` 的 `rknn3_model_init`（`0x8af14`～`0x8af2d`、`0x8b37f`～`0x8b3ac`）要求 `core_mask` 非零、置位比特连续（`shifted = core_mask / (core_mask & -core_mask)` 满足 `(shifted & (shifted + 1)) == 0`），且 `popcount(core_mask)` 严格等于 `RKNX` FlatBuffers 头部 `HardwareDescription.npu_core_number`。
- **冷启动 `APPRDY` 与 `fs_mount_oneshot` 阻塞 `NNService` 注册时序**：`BAR2 + 0x40000` 的 `ulog` 实测时间戳证实，冷启动 `MemBoot` 后卡侧 `rknnsmi_init_thread_entry` 在 `0.670 s` 即置位 `BAR0 + 0x58008 = 0x00200004`（`submode == 0x20` `APPRDY`），而主线程同时在 `00:00.668` 进入 SD 卡挂载等待，直至 `00:05.668` 触发 `5.000 s` 超时（`wait sd for mount timeout`、`fs_mount_oneshot -116`）后才启动 `NNService` 注册 `service_id = 2`。因此 `rk1828_fw_loader.py` 在冷装载首次观测到 `APPRDY` 后轮询 `BAR2 + 0x40000` 的 `ulog` 直至 `fs_mount_oneshot` 结束并附加 `500 ms` 静置（幂等二次调用零等待），同时 `RkepTransport.send_chunks` 在 `send_seq == 0` 首包等待期间按 `10.0 s` 上限每 `500 ms` 周期重发 `type = 3 <2, 1, vid>` 绑定消息。
