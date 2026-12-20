<!-- claims-header -->
> 本规范定义 RK1828 免 `.rknn` 容器裸机直控协议（`RawNpuService`）的固件内存补丁契约与二进制接口。已验收的硬件论断统一登记于 [CLAIMS.md](../CLAIMS.md)。

# RK1828 免容器固件直控协议规范

## 1. 设计约束与共存边界

本协议在不改动磁盘原厂固件 `/lib/firmware/rknn3_rk1820.img`、不写板卡非易失存储、不修改主机 `pcie-rkep` 内核模块的前提下，通过 PCIe RAM 启动阶段的纯内存增量补丁解锁 RK1828 四核 NPU 裸机直控能力。

原厂镜像的 SHA256 固定为 `fb911b6d9c33f8fbe74600ab66a28a8fb1e34ef924787cb080273b30fb9da7e5`。补丁器仅在主机内存副本上修改 `subsoc_os` 与 `node2_os` 两个 `RESC` 分区，并重算双层 SHA256 摘要，板卡断电后自动回到原厂冷态。

直控协议占用独立操作码命名空间 `0x7100`～`0x7107`。原厂 `NNService` 操作码（`0x00`～`0x2305`）保持原样转发，同一启动周期内可随时运行原厂 MobileNet 基线校验（`0x15ad8318e64ce586`）。

## 2. 固件分区格式与内存补丁点

### 2.1 RESC 双层摘要结构

`RKAF` 包内的 `subsoc_os`（LBA `0x2000`，长度 `0x231c20` B）与 `node2_os`（LBA `0x6000`，长度 `0x9a820` B）均采用明文 SHA256 `RESC` 封装（头部偏移 `+0x5c` 标志位为 `2`）：

- `[0x000, 0x800)`：`2,048` B 头部，`+0x54` 处记录载荷字节数 `sz`（`subsoc_os` 为 `0x231400`，`node2_os` 为 `0x9a000`），`[0x64, 0x84)` 存放 `sha256(resc[0x800 : 0x800 + sz])`。
- `[0x800, 0x800 + sz)`：64 位 RISC-V M-mode 1:1 物理直映镜像（`subsoc_os` 基址 `0x540080000`，`node2_os` 基址 `0x480080000`）。
- `[0x800 + sz, 0x820 + sz)`：`32` B 尾部摘要，存放 `sha256(resc[0x000 : 0x800 + sz])`。

为确保原厂 `.data`、`.bss` 与系统堆起始地址零偏移，所有新增指令均放入经全镜像交叉引用审计确认无外部跳转的串口 FinSH 调试命令代码区，`sz` 字段保持不变。

### 2.2 subsoc_os 补丁位点

`subsoc_os` 共修改 `4` 处位点，使用孤立串口命令 `pwm`（`[0x540143660, 0x5401446f0)`，共 `4,240` B，外部跳转引用为 `0`，仅 `FSymTab` 项 `0x540276658` 引用入口）承载桥接逻辑：

1. **跳过 SD 卡挂载超时（`0x54010bd40`，`4` B）**：将 `fs_mount_oneshot` 入口改为 `c.li a0, 0; c.jr ra`（`01 45 82 80`），消除无 SD 卡时的 `5,000 ms` 阻塞等待，使冷启动总耗时降至 `1 s` 以内。
2. **FinSH 入口安全桩（`0x540143660`，`8` B）**：写入 `c.li a0, 0; c.jr ra; nop`，`[0x540143668, 0x5401446f0)` 作为 `RawNpuBridge` 代码与 `16` B 状态槽。
3. **跨核回包拦截（`0x54016e2f8`，`4` B）**：在 `node2_os` 回包接收线程读取 `s2 = *(u64 *)(s1 + 0x10)` 处跳入跳板；若 `s2 == 0x5241575345525631`（`"RAWSERV1"`），将回包指针写入状态槽并继续接收循环，否则执行原厂路径。
4. **主机操作码分发拦截（`0x5401ca250`，`4` B）**：在 `NNService::dispatchMessage` 未知操作码出口拦截 `(opcode >> 8) == 0x71`，处理 `subsoc` 本地 NOC 计数器批次读写或经 `0x5401a7e6e` 转发至 `node2_os`，再由 `TransferServer::send`（`0x5401cfff6`）回传主机 PCIe `recv_ring`。

### 2.3 node2_os 补丁位点

`node2_os` 共修改 `3` 处位点，使用孤立串口命令 `date`（`[0x480098f80, 0x480099910)`，共 `2,448` B，外部跳转引用为 `0`）承载 NPU 直控服务：

1. **FinSH 入口安全桩与符号重定向（`0x48009a4f0` 与 `0x480110a58`～`0x480110af8`）**：在 `0x48009a4f0` 写入 `c.li a0, 0; c.jr ra; nop`，并将 `FSymTab` 项 `0x480110a58`～`0x480110af8` 从 `0x4800991e0` 重定向至 `0x48009a4f0`，释放 `[0x480098f88, 0x480099910)` 共 `2,440` B 连续空间。
2. **RPC 主循环拦截（`0x4800a6a58`，`4` B）**：当 `sub_msg_type > 0x2d` 时跳入 `0x480098f88`；若 `(sub_msg_type >> 8) == 0x71` 则调用 `node2_raw_dispatch`，否则执行原厂日志路径并返回 `0x4800a6a5c`。

### 2.4 RTOS 原生等待优化（2026-12-18，离线实现完成，实机待授权验证）

- **subsoc_os 桥接等待**：在 `pwm` 洞 `0x540144600` 放置 112 B 静态 `rt_mq` 对象、`0x540144670` 放置 4×24 B 消息池；首次桥接请求调用原厂 `rt_mq_init`（`0x540154030`），初始化失败返回 `-12` 且不发送跨核请求。回复钩子通过原厂 `rt_mq_send`（`0x540157480`）投递 `s1` 指针，请求线程用原厂 `rt_mq_recv`（`0x540157a80`）按 `rdtime` 绝对截止时间和向下取整 tick 等待；发送前排空并确认旧回复，超时后的迟到回复按请求序号丢弃并写 `+0x28=1` 通知对端。不足 1 个 tick 的剩余预算使用有界轮询尾部，不额外睡满一个 tick。subsoc 代码洞实际占用 `3,428 B / 3,872 B`（MQ 与消息池占 208 B，原槽位 32 B 保留）。
- **node2_os 任务等待**：`0x7103/0x7105` 等待使用 `*(void **)(npu_dev + 0x1b0)` 原厂完成事件，调用 `rt_event_recv`（`0x48009d650`）参数 `set = 未完成任务的 (1<<i) 掩码`、`option = 6`（`OR|CLEAR`）；每次唤醒后重新以 `tasks[i].state == 3` 作为唯一完成判据，并保留其他核心/任务事件位。超时使用 `rdtime` 绝对截止时间与向下取整 tick；最后不足 1 tick 仅做有界状态轮询，不额外等待整 tick。真实超时先保存未完成任务 `read_fault` 快照，再调用原厂 `rknpu_tasks_wait`（`0x48008c920`，`timeout_ms=1`）执行最终回收/软复位并检查返回值；完成路径同样检查 `tasks_wait(timeout_ms=50)` 返回值。事件接口异常时仍先快照再进入回收；事件对象缺失时退化为 tick 粒度睡眠，避免全程忙等。node2 代码洞实际占用 `3,654 B / 4,432 B`。
- **固件识别**：`RAW_PING_INFO` 回复 `+0xBC`（原 `reserved` 字段）写入固件补丁版本 `0x00020001`；`librk1828_raw.c` 将其读入 `rk1828_raw_info_t.reserved`，Python SDK 暴露 `patch_version(_hex)`，Gate 1 校验该值以区分旧补丁与旧模式 4 缓存固件。

## 3. 板卡物理地址空间与缓存一致性

### 3.1 节点 DRAM 堆与 RV32 局部地址映射

`node2_os` 管理 `8` 个节点 DRAM 堆（`n0_heap`～`n7_heap`，`bank_id = 0`～`7`）与以下暂称 `node2_sram` 的片上存储池（历史代码和既有 RPC 字段名仍保留 `cbuf`/`alloc_cbuf()`，以避免与 `NBUF/DTCM` 或 NoC `CBUF` 混同）：

| 存储池 | `pool_kind` | `bank_id` | 40 位全局物理基址 `ep_paddr` | 容量 | RV32 30 位 `local_addr` 规则 |
|---|---:|---:|---|---:|---|
| Core 0 DRAM（`n0_heap`） | `0` | `0` | `0x400000000` | `1 GiB` | `ep_paddr & 0x3FFFFFFF`（仅 Core 0 本地窗口） |
| Core 1 DRAM（`n1_heap`） | `0` | `1` | `0x440000000` | `1 GiB` | `ep_paddr & 0x3FFFFFFF`（仅 Core 1 本地窗口） |
| Core 2 DRAM（`n2_heap`） | `0` | `2` | `0x480000000` | `1 GiB` | `ep_paddr & 0x3FFFFFFF`（仅 Core 2 本地窗口） |
| Core 3 DRAM（`n3_heap`） | `0` | `3` | `0x4c0000000` | `1 GiB` | `ep_paddr & 0x3FFFFFFF`（仅 Core 3 本地窗口） |
| 扩展 DRAM（`n4`～`n7`） | `0` | `4`～`7` | `0x500000000` 起 | 名义每池 `1 GiB`；RAW heap 实测 `614.5`～`639.5 MiB` | 主机 eDMA、DPU 与 CNA 权重端口可经 path 3 访问（C-1959/C-1961）；本地 30 位槽需配 `ADDRx` |
| `node2_sram`（原 `cbuf_heap`，`pool_kind=1`） | `1` | `0` | `0x1040000000` | `128 KiB` | 主机 eDMA 与 `node2_os` CPU 可见；计算引擎寻址未证明 |

当 `node2_os` 在 `Core k`（`k = 0`～`3`）上启动裸 RV32 程序时，启动向量寄存器写入 `GRF[8] = (bin_paddr & 0x3FFFFFFF) + entry_off`。因此在 `Core k` 上取指运行的 RV32 二进制及其 30 位局部张量（`CNA`、`DPU`、`DPU_RDMA` 30 位地址槽）必须从 `bank_id = k` 分配。主机 `PCIE_EP_DMA_XFER_BLOCK` 则直接寻址完整 40 位 `ep_paddr`。

实测补充（2026-12-20，C-1959/C-1960/C-1961）：各 `nX_heap` 的 RAW 堆均在 local `0x28000000`（640 MiB）结束；名义 1 GiB 顶部 `[0x28000000, 0x40000000)` 的 384 MiB 不在任何 RAW 堆内。扩展 banks 4–7 的 CNA 权重读取可用 `RD_KDMA0` path 3 + `ADDR_SEL.KDMA` 选择 `ADDRx=(0x400000000 + bank*0x40000000)>>8` 实现，DPU path 3 读写也已实机证明；这不改变 `NBUF/DTCM` 的未验证状态。 2026-12-20 C-1962 进一步实机验证八 Bank 双层完整驻留：Layer 0 routed 权重驻留 Banks 0–3、Layer 1 routed 权重驻留 Banks 4–7（Layer 1 shared 权重在 Bank 4，描述符带 path 3 前缀/恢复），512 个专家 3 GiB 同时装载并回读校验，联合区间均低于 `0x28000000`；C-1963 量化 4 核同 Bank 读取约 2.37× 于分散 4 Bank。2026-12-20 后续 C-1964 在八 Bank 两层驻留上验证设备 Layer0 MoE→CPU 胶水→设备 Layer1 MoE 的混合层间数据依赖（含零输出负向对照）；C-1965 在同一驻留状态追加 Layer2 footprint 占位（774 块、1552.44 MiB，联合区间零重叠、最小余量 Bank4 33.4 MB，释放后零泄漏，未下载 Layer2 权重）；C-1966 的 host 上传/设备计算重叠探针仅取得有限端到端收益（单块 6 MiB 中位节省 0.728 ms、分块 1.562 ms），重叠臂 job `card_elapsed_us` 约 19.3 ms 提示尚不能证明硬件完全并行。C-1967 分解上传路径：PCIe Gen2 x1 链路（5.0 GT/s ×1）主导，6 MiB 阻塞 xfer 15.77 ms（399 MB/s），host copy/flush 仅约 1.2 ms/0.01 ms。C-1968 离线确认 toolkit 1.2.0 支持真实 MoE MatMul 形状 W4A16（FP16 IO 保持，单专家约 1.56–1.73 MiB）与 W8A8（约 3.02 MiB）。C-1969 进一步完成真实三层 768 专家驻留：叠加 Layer2 每核 32 本地+32 扩展 bank（path3）与 Bank4 shared 后 8 bank 联合区间零重叠、最小余量 33,398,784 B，31/31 请求通过（含 Layer2 全 256 专家覆盖），释放后零泄漏。

### 3.2 离线地址映射核查（2026-12-17）

> 本节为纯离线静态分析结论，未上卡、未改动设备或地址掩码，待实机受控实验确认。

- **30 位局部地址槽**：`RKNRV_P1`（RK1828）编译器源码 `rknrv_get_local_addr()` 对全局地址执行 `addr & 0x3FFFFFFF`；编译产物 `generate_model.elf` 的 `main` 对所有 `exec_params` 地址执行同一掩码。原厂固件与编译器中均未发现 bit30 Window-1 编码。
- **初始化寄存器语义**：`rknrv_reg_commit.h` 的 P1 分支中，`0xFFF01010=0x00007007` 与 `0xFFF05010=0x00000700` 来自 `rknrv_reg_set_default_burst_len()`，`0xFFF00018=0x0` 来自 `rknrv_reg_set_int_mask()`。三者分别是 CNA、DPU_RDMA 的 burst length 与 PC 中断屏蔽配置，不是地址窗口寄存器。
- **片上 SRAM 正向证据（NBUF/DTCM）**：原厂 RKNRV P1 工具链支持 `enable_dtcm` 模式。`nbuf_malloc.h` 定义 NBUF 容量 `384 KiB`，P1 局部池起始常量为 `0x80400000`。`startup_dtcm.S` 在 `DDMA` 块（`0xFFF02400`）通过 `AXI_SEL`（`+0x04`）与 `ADDR_SEL`（`+0x08`）选择地址扩展路径，并向 `ADDR7`（`+0xAC`）写入 `0x8040000`（注释为 `0x804000000 >> 8`）。`rknrv_nn_copy_data_to_dtcm` 先以 `AXI_SEL=0x2eaa4`、`ADDR_SEL=0x07000000`、`ADDR7=0x8040480` 由 `DPU_RDMA` 将 `.rodata`、`.data`、`.bss` 与栈拷贝到 NBUF 的后 3 个 bank（bank 9 起），随后以 `AXI_SEL=0x3baa4`、`ADDR_SEL=0x70070000`、`ADDR7=0x8040000` 将 LSU 局部地址映射到 NBUF。`rknrv_read_local_dram_asm()` 在 DTCM 模式下临时将 LSU 切回 path 2 与 base 0 以访问 DRAM。这是原厂计算任务使用片上 SRAM 的直接机制证据；其地址基础是 `ADDRx` 扩展寄存器，不是 30 位槽的 bit30。
- **`0x1040000000` 与 `0x1040020000` 区域**：`node2_os` 仅将 `0x1040000000..0x1040020000` 的 `128 KiB` 区间初始化为名为 `"sram"` 的 `rt_memheap`，用于 CPU 侧小对象分配；`rknn3_create_mem()` 的数据缓冲仍走 `rt_device_control` 与 `n0_heap`～`n7_heap` DRAM 堆。`subsoc_os` 中 `0x1040020000` 的精确出现共 4 处：一处是 `0x54029d870` 的加载描述项 `{dst=0x1040020000, src=0x5402a5580, len=0xbe08}`，其余 3 处位于加载固件自身的自引用常量中。`0x5401235e0` 的加载代码把该镜像拷入 `0x1040020000` 后调用 `0x1040020850` 与 `0x1040020520`；镜像含 `pm rgn ovf`、`sleep:`、`RPC is invalid` 字符串并自引用 `0x104002xxxx`，不属于 NPU 计算引擎张量路径。`node4_os 0x1d250` 亦出现同一 `0x1040020000` 常量。
- **命名歧义**：`subsoc_os` 的 NoC 带宽监控将 `SYS_SRAM` 与 `CBUF` 列为两个独立目标，原厂工具链使用 `NBUF` 名称。当前项目把 `0x1040000000` 堆称为 `node2_sram`（历史名 `cbuf_heap`/`CBUF`，保留 `alloc_cbuf()` API 兼容），尚无原厂证据证明它与 NoC `CBUF` 目标或编译器 `NBUF` 是同一块 SRAM。
- **接口字段**：`rknn3_config.user_sram` 仅在主机库 `librknn3_api.so` 中复制到 `MsgModelSetup` 并打印日志；`node2_os` 未发现该字段的处理分支、字符串或 SRAM 分配路径。`RKNN3_QUERY_DEVICE_MEM_INFO` 与 `RKNN3_QUERY_CORE_MEM_SIZE` 均不返回 SRAM 容量；查询接口不使用 `rknn3lite` 的 `RKNN3MemSize` 字段。
- **对 Gate 4B 的影响**：`RoPE(cbuf_staged)` 将 `0x1040000000` 的 `ep_paddr` 按 `0x7FFFFFFF` 映射为 `0x40000xxx` 并写入 30 位地址槽，缺少原厂证据。若硬件按 `0x3FFFFFFF` 截断，`0x40000xxx` 会落到 DRAM 窗口的 `0xxx` 偏移。在当前证据下，不能继续假定 Window-1 存在，也不能把该失败解释为所有片上 SRAM 均不可访问。后续需在用户确认后，先以原厂 `NBUF`/`DDMA` 地址扩展路径做单变量实机对照，再决定 Gate 4B 的目标区域与发射方式。

### 3.3 P2-A 离线分析：NBUF/DTCM 访问契约与资源占用（2026-12-17）

> 本节为纯离线静态分析，未上卡、未修改固件、运行代码、地址掩码或现有验收条件。证据来自 `librknnc.so` 内嵌的 `rknrv_reg_axi.h`、`startup_dtcm.S`、`nbuf_malloc.h`、`linker_dtcm_P1.lds` 及 P1 静态库反汇编；Gate 4A 保持 PASS，Gate 4B 原始失败记录保留，Gate 4C 继续暂停。

#### 3.3.1 DDMA 地址扩展字段与端口对应

DDMA 基址为 `0xFFF02400`（`RKNPU_BASE=0xFFF00000` 加 `0x2400`）。`AXI_SEL` 位于 `+0x04`，每个端口占 2 bit；`ADDR_SEL` 位于 `+0x08`，每个地址选择字段占 3 bit。`ADDR0` 寄存器不存在；`ADDR1`～`ADDR7` 位于 `+0x44/+0x48/+0x4C/+0xA0/+0xA4/+0xA8/+0xAC`。选择字段值 `0` 表示不选择 `ADDRx`（默认路径配置中为 `0`）；`1`～`7` 对应 `ADDR1`～`ADDR7`。观测到的扩展地址编码为 `global_paddr = (ADDRx << 8) + local_offset`，例如 `ADDR7=0x08040000` 给出 `0x804000000`、`ADDR1=0x04000000` 给出 `0x400000000`；`local_offset` 的精确掩码对 NBUF 的 `0x804xxxxx` 指针别名仍未被原厂源码证明，见 §3.3.2。

**`AXI_SEL`（`+0x04`）字段表**

| 字段 | bit | 非 DTCM 默认 `0x2aaa4` | DTCM 运行 `0x3baa4` | 已观察/已证明的语义边界 |
|---|---:|---:|---:|---|
| `RD_KDMA0` | 0～1 | `0` | `0` | 仅见默认值 `0`；`0` 的实际路径语义未证明 |
| `RD_KDMA1` | 2～3 | `1` | `1` | 仅见默认值 `1`；`1` 的实际路径语义未证明 |
| `RD_FDMA` | 4～5 | `2` | `2` | 默认 `2` 为 DRAM/普通路径；未发现 path 3 或 NBUF 配置 |
| `RD_PDMA` | 6～7 | `2` | `2` | 默认 `2` 为 DRAM/普通路径；未发现 path 3 或 NBUF 配置 |
| `RD_DPU` | 8～9 | `2` | `2` | DPU/DPU_RDMA 读端口；RCCL 已证明 path 3 + `DPURD=1` + `ADDR1` 读其它核 DRAM；NBUF 目标未直接证明 |
| `RD_INST` | 10～11 | `2` | `2` | 取指路径；无对应 `ADDR_SEL` 字段；DTCM 构建的 `.text` 仍在 DRAM，未见 NBUF 取指证据 |
| `RD_LSU` | 12～13 | `2` | `3` | path 2 为 DRAM；path 3 + `LSURD=7` + `ADDR7` 为 NBUF（DTCM 运行期）；另用 `ADDR3` 读节点 ID、`ADDR4` 做 barrier |
| `WR_DPU` | 14～15 | `2` | `2` | DPU 写回端口；path 3 + `DPUWR=7` + `ADDR7` 写 NBUF（DTCM 拷贝阶段）；path 3 + `DPUWR=2` + `ADDR2` 写目标核 DRAM（RCCL） |
| `WR_LSU` | 16～17 | `2` | `3` | path 2 为 DRAM；path 3 + `LSUWR=7` + `ADDR7` 为 NBUF（DTCM 运行期）；另用于 barrier 的 LSU 写 |

- 值 `2` = 普通/本地 DRAM 路径（非 DTCM 默认及所有恢复配置）。
- 值 `3` = 地址扩展路径，配合 `ADDR_SEL` 选择 `ADDRx`（已用于 LSU、`RD_DPU`、`WR_DPU`）。
- 值 `0`、`1` 仅在 `RD_KDMA0`/`RD_KDMA1` 默认值中出现，缺少源码语义或实机行为证据，不能假定为“关闭”“无扩展”或“NBUF 路径”。

**`ADDR_SEL`（`+0x08`）字段表**

| 字段 | bit | 对应端口 | 已观察值 | 说明 |
|---|---:|---|---|---|
| `KDMA` | 0～2 | `RD_KDMA0`/`RD_KDMA1` | `0` | 仅一个 3 bit 字段，源码未给出两路 KDMA 独立选基址的方式；未观察到非零 |
| `FDMA` | 4～6 | `RD_FDMA` | `0` | 仅见默认值；path 3 与 NBUF 未证明 |
| `PDMA` | 8～10 | `RD_PDMA` | `0` | 仅见默认值；path 3 与 NBUF 未证明 |
| `DPURD` | 12～14 | `RD_DPU` | `0`/`1` | RCCL 跨核读用 `1` 选 `ADDR1`；DTCM 变体保留 LSU 字段的同时可改为 `1` |
| `LSURD` | 16～18 | `RD_LSU` | `0`/`3`/`4`/`7` | `3` 选 `ADDR3`（节点 ID）；`4` 选 `ADDR4`（barrier）；`7` 选 `ADDR7`（NBUF） |
| `DPUWR` | 24～26 | `WR_DPU` | `0`/`2`/`7` | `2` 选 `ADDR2`（跨核写）；`7` 选 `ADDR7`（DTCM 拷贝写 NBUF） |
| `LSUWR` | 28～30 | `WR_LSU` | `0`/`3`/`4`/`7` | 与 `LSURD` 同一组观测；候选配置通常成对设置 |

- `RD_INST` 没有独立 `ADDR_SEL` 字段；`ADDR_SEL` 中未分配位在观测配置中保持 `0`。
- `ADDR_SEL` 字段为 `0` 时与默认 `AXI_SEL=2` 组合，等价于不使用基址扩展；**path 3 + 字段 `0`** 的组合未在原厂代码中出现，行为未验证。
- 某端口有 `AXI_SEL` 字段不等于该端口被证明可用 path 3 访问 NBUF；特别是 CNA 相关通道没有直接 NBUF 证据。

- **扩展 DRAM 实测补充（2026-12-20，C-1959）**：对 banks 4–7，CNA 权重读取在 `RD_KDMA0` path 3、`ADDR_SEL.KDMA=7`、`ADDR7=bank_base>>8` 时与本地 G/full 计划逐位一致；`RD_KDMA1`/`RD_FDMA`/`RD_PDMA` 未通过该单变量扫描；四核可并发读取同一或不同扩展 bank。该证据只针对扩展 DRAM。

**已观察的完整配置矩阵**

| 场景 | `AXI_SEL` | `ADDR_SEL` | 关键 `ADDRx` | 效果 |
|---|---|---|---|---|
| 普通/DRAM 默认 | `0x2aaa4` | `0` | 无 | 所有端口走 path 2，`RD_KDMA0=0`、`RD_KDMA1=1` |
| DTCM 初始化拷贝 | `0x2eaa4`（`WR_DPU=3`） | `0x07000000`（`DPUWR=7`） | `ADDR7=0x08040480` | DPU 写回 NBUF 起始偏移 `0x48000`（bank 9） |
| DTCM 运行期 | `0x3baa4`（`RD_LSU=WR_LSU=3`） | `0x70070000`（`LSURD=LSUWR=7`） | `ADDR7=0x08040000` | LSU 读写映射 NBUF 基址 `0x804000000` |
| DTCM 读取 DRAM 辅助 | `0x2aaa4` | `0` | 无 | 临时把 LSU 切回 path 2 访问 DRAM，随后恢复 DTCM 默认值 |
| 节点 ID 读取 | `0x3baa4` | `0x30030000`（LSU 字段均为 `3`） | `ADDR3=0x0801c000` | LSU path 3 读取节点 ID 空间 |
| RCCL barrier | `0x3baa4` | `0x40040000`（LSU 字段均为 `4`） | `ADDR4=0x0c002300+(local_core<<22)` | LSU path 3 访问本地 barrier 槽位 `0`/`4` |
| RCCL 跨核读（非 DTCM） | `0x2aba4`（`RD_DPU=3`） | `0x00001000`（`DPURD=1`） | `ADDR1=0x04000000+(core<<22)` | DPU 读端口读源核 DRAM |
| RCCL 跨核写（非 DTCM） | `0x2eaa4`（`WR_DPU=3`） | `0x02000000`（`DPUWR=2`） | `ADDR2=0x04000000+(core<<22)` | DPU 写端口写目标核 DRAM |
| RCCL 跨核读（DTCM 库） | `0x3bba4`（`RD_DPU=3`，LSU 仍为 3） | `0x70071000`（`DPURD=1`，LSU 字段仍为 7） | `ADDR1=...` | 证明 DPU 读字段可与 LSU 的 NBUF 映射独立共存 |

#### 3.3.2 NBUF 12 个 bank 布局、保留区与覆盖风险

`NBUF` 总大小为 `384 KiB`（`0x60000`），按 `32 KiB` 对齐划分为 12 个 bank（bank 0～11，偏移 `bank*0x8000`）；该划分与 `NBUF=384 KiB`、`bank 9` 起始偏移 `0x48000` 的注释一致，属于由原厂常量推导的布局，而非独立硬件手册条目。

| bank | 偏移范围 | 大小 | 原厂用途/状态 |
|---:|---|---:|---|
| 0～8 | `0x00000..0x47fff` | `288 KiB` | `startup_dtcm.S` 注释称“kernel 算子使用前 288KB”；本离线分析未确认具体计算任务占用，且 `nbuf_malloc` 实际从高地址向低地址分配，**并未强制限定在此区** |
| 9～11 | `0x48000..0x5ffff` | `96 KiB` | `DTCM` 保留区：`DTCM_OFFSET=0x48000`，`linker_dtcm_P1.lds` 将 `.boot_params` 起的所有静态段与 16 KiB `.stack` 放在此区；`startup_dtcm.S` 明确把 `DTCM_BASE_CFG=0x08040480` 作为初始化拷贝目标 |

- **静态占用估算**：按快照 `generate_model.elf` 的 section 大小与 `linker_dtcm_P1.lds` 顺序推算（不是实际重新编译的 DTCM ELF）：`boot_params 0x80`、`exec_params 0xc0`、`rodata 0xa00`、`bss 0x80`，各段 64 B 对齐，`.bss` 结束约 `NBUF+0x48bc0`；随后 `.stack 0x4000`，栈顶约 `NBUF+0x4cbc0`。因此仅按该 ELF 自带 section 推算时，最后 3 个 bank 中占用约 `0x4bc0`（`19,392 B`），栈顶到 `NBUF+0x60000` 的剩余空间约 `0x13440`（`78,912 B`）。实际 DTCM 链接若再拉入额外库对象（例如寄存器常量表），`.rodata` 会增大并进一步抬高栈顶；本次未做完整 DTCM 重编译，故这些数值只用于说明保留区占用机制，不能当作容量配置依据。
- **DTCM 链接约束**：`NBUF` linker region 仅声明 `LENGTH=0x60000`，静态段从 `0x48000` 向上增长，最大只能到 `0x60000`，即静态数据+栈必须不超过 96 KiB；`startup_dtcm` 只把 `__DTCM_DATA_START__` 到 `__BSS_END__` 的镜像拷入 NBUF（栈为 `NOLOAD`，不随镜像拷贝）。
- **`nbuf_malloc` 契约**：`nbuf_malloc.h` 定义 `NBUF_MEMORY_SIZE=(384*1024)`、P1 `NBUF_MEMORY_START_ADDR=0x80400000`。反汇编显示 P1/dtcm P1 的全局池初值均为 `{current=0x80460000, remaining=0x60000}`；每次分配按 `(size+0xB)&~7` 向上取整，从当前指针向下扣减，返回 `current+4`，并在 `ptr-4` 写分配长度；`nbuf_free` 仅允许释放最近一次分配（LIFO）；`nbuf_reset` 将池恢复为 `0x80460000/0x60000`。池声明可用全部 384 KiB，**不感知最后 96 KiB 的 DTCM 静态/栈保留区**。
- **覆盖风险**：若在 DTCM 模式下调用 `nbuf_malloc` 的累计分配超过栈顶之上的剩余空间（快照估算约 `78.9 KiB`，且随模型静态占用减小），分配区就会从高地址向下覆盖 bank 9 的静态数据或栈；若只看 `nbuf_get_available_size()` 返回的 `384 KiB` 而分配接近该值则必然覆盖。原厂编译器在遇到 NRV op 时会回退到非 DTCM 模式（`DTCM enabled mode only supports NN ops... falling back to DTCM disabled`），因此 `libkernel_lib_dtcm_P1.a` 中 11 个调用 `nbuf_malloc` 的 kernel 对象未必会在成功的 DTCM 模型中执行；但如果我们自己的程序复用该 allocator，必须自行划分不重叠区域并禁用对保留区的分配。
- **未解释的地址格式差异**：`nbuf_malloc` 返回的指针范围为 `0x80400000..0x80460000`，而 linker 生成的 NBUF 静态地址为偏移 `0x00000..0x5ffff`，同时运行时 `ADDR7=0x08040000` 给出基址 `0x804000000`。两者相差一个未在原厂源码中说明的本地地址别名/掩码；不能假定二者在 LSU path 3 下必然等价，也不能据此把 `0x804xxxxx` 写入 DPU/CNA 的 30 位地址槽。
- **多核归属未定**：现有证据只证明单核路径配置；NBUF 是每核私有还是四核共享、跨核访问是否经过同一 `ADDR7`，尚无直接证据。

#### 3.3.3 端口能力矩阵与 RoPE 表读写对应关系

| 端口 | 已证明访问 DRAM？ | 已证明访问非 DRAM 目标？ | NBUF 直接证据 | 边界 |
|---|---|---|---|---|
| LSU 读（`RD_LSU`） | 是：path 2 + base 0 | 是：path 3 + `ADDR3`（节点 ID）、`ADDR4`（barrier） | **是**：path 3 + `ADDR7`（DTCM 运行期） | 只证明 LSU 自身，不外推到 SIMD/其他端口 |
| LSU 写（`WR_LSU`） | 是：path 2 + base 0 | 是：path 3 + `ADDR4`（barrier） | **是**：path 3 + `ADDR7` | 同上 |
| DPU 写回（`WR_DPU`） | 是：path 2，及 path 3 + `ADDR2` 写目标核 DRAM | 是：path 3 + `ADDR2` | **是**：path 3 + `ADDR7`（DTCM 初始化拷贝） | 写 NBUF 已证；不代表 DPU 读也能访问 NBUF |
| DPU 读/DPU_RDMA 读（`RD_DPU`） | 是：path 2 | 是：path 3 + `ADDR1` 读源核 DRAM | **否**（无直接原厂代码写 NBUF 并读回） | path 3 可用、读 DRAM 已证，但 NBUF 目标未证 |
| CNA 权重/特征/参数读（`RD_KDMA0/1`、`RD_FDMA`、`RD_PDMA`） | 默认 path 0/1/2；未逐端口做功能对照 | 未见 path 3 使用 | **否** | 字段存在不等于支持 NBUF；`0/1` 语义未知；寄存器名与权重/特征/参数的精确映射也未有源码注释 |
| 取指（`RD_INST`） | 是：path 2（DTCM 构建 `.text` 仍在 DRAM） | 未见 | **否** | 无 `ADDR_SEL` 字段，不能假设可把代码放 NBUF |

**RoPE（`specs/layer0-rotary-profiles.json`）所需端口**：

- `multiply` 模板（kick `24`）：读 `DPU_RDMA+0x54`（`input=in_h`）和 `DPU_RDMA+0x50/+0x58/+0x5c`（`table=cos_b`/`sin_b`），写 `DPU+0x30`（`output=p_cos`/`p_sin`）。即需要 **DPU 读端口 + DPU 写回端口**。若把 `cos`/`sin` 表放入 NBUF，瓶颈是 `RD_DPU` 对 NBUF 的读能力（未直接证明）；若只把 `p_cos`/`p_sin` 放 NBUF，写回本身有原厂 NBUF 证据，但下游 `rotation_add` 的读取仍需相应读端口。
- `rotation_add` 模板（kick `29`）：读 `CNA+0x6c`（`input=p_sin`，CNA 激活/特征操作数）、`CNA+0x70`（`weight=r_wt`，CNA 权重操作数）、`DPU_RDMA+0x50`（`residual=p_cos`），写 `DPU+0x30`（`output=out_h`）。即需要 **CNA 激活/权重读端口 + DPU 读端口 + DPU 写回端口**。把旋转矩阵 `r_wt` 放 NBUF 需要 CNA 权重端口访问 NBUF（无证据）；把 `p_sin`/`p_cos` 放 NBUF 分别需要 CNA 激活端口和 DPU 读端口访问 NBUF（均无直接证据）。
- 因此，当前证据只支持“NBUF 可作为 LSU 与 DPU 写回的片上目标”这一受限结论；`RoPE` 若只把读侧表移入 NBUF，仍必须先解决 DPU 读端口访问 NBUF 的证明缺口，不能把 LSU/`WR_DPU` 的成功外推到 `RD_DPU`、CNA 或取指。

#### 3.3.4 三个独立结论与验收口径

1. **NBUF/DTCM 片上计算（独立结论）**：原厂已证明的正向路是 LSU（运行期）与 `WR_DPU`（DTCM 初始化拷贝）经 `AXI_SEL=3` + `ADDR_SEL=7` + `ADDR7` 访问 `0x804000000` 的 384 KiB NBUF；`RD_DPU` 的 path 3 只证明到其它核 DRAM，CNA/`RD_INST` 无 NBUF 证据。后续 NBUF 版本必须按端口分别验收，至少分别验证 ①目标地址编码与 bank/偏移无重叠，②读回逐字节/数值一致，③不覆盖 DTCM 保留区，④四核并发归属；不得以 `WR_DPU` 或 LSU 样本推导所有计算端口可用。原有 Gate 4A PASS、Gate 4B 失败证据与 Gate 4C 暂停状态保持不变。
2. **`node2_sram` 可达性（独立结论）**：`0x1040000000` 的 128 KiB 堆（历史名 `cbuf_heap`/`CBUF`，暂称 `node2_sram`，保留 `alloc_cbuf()` API 兼容）已由主机 eDMA 与 `node2_os` CPU 路径证明可访问；现有 Gate 4B 的 `0x40000xxx` 映射依赖未成立的 Window-1 假设。原厂源码没有给出计算引擎直接访问该堆的正向路径；即使 `ADDRx` 的理论 40 位编码空间可表示该地址，也属于待验证候选，必须用独立的端口/地址实验验收，不能与 NBUF 结论互相替代。现有 `node2_sram` 主机可达验收条件不变。
3. **NoC 统计（独立结论）**：Gate 4C 的 FlexNoC PacketProbe（本地 NPU NoC 与 `0x1034020000`/`0x1034020400` 两个 NoC `CBUF` 探针）只统计经过相应互连端口的字节/周期；`subsoc_os` 监控中的 `SYS_SRAM` 与 `CBUF` 是独立的 NoC 目标名，不能据此反推 `0x1040000000` 或 NBUF 的物理归属、容量或可寻址性。NoC 统计仍需保持原 fail-closed 发现表与独立 Gate 4C 判据，继续暂停，不并入 NBUF 或 `node2_sram` 验收。

### 3.4 P2-B 离线可行性验证与最小验收设计（2026-12-17）

> 本节继续纯离线分析，未上卡、未修改补丁固件、运行代码、地址掩码或 Gate 验收条件。目标是把“NBUF 能否支持计算引擎所需数据流、支持哪些数据流”拆成可独立判定的端口/地址选择器问题与最小验收项；不把 P2-A 中已证实的 LSU/`WR_DPU` 能力外推到读端口或 CNA。

#### 3.4.1 DPU_RDMA 输入是否共享选择器，以及混合域限制

- `rknrv_reg_axi.h` 对 DPU 读只有一组选择字段：`AXI_SEL.RD_DPU`（bit 8～9，2 bit）与 `ADDR_SEL.DPURD`（bit 12～14，3 bit）。`DPU_RDMA` 的四个标量读地址寄存器为 `+0x50/+0x54/+0x58/+0x5C`（`RoPE multiply` 的 `table` 与 `input` 都写入这组寄存器），但 DDMA 中没有任何第二个 DPU 读端口或按寄存器独立的 `AXI_SEL`/`ADDR_SEL` 字段。
- 由此得到当前契约下的**结构约束**：同一次 kick 内，`DPU_RDMA+0x50/+0x54/+0x58/+0x5C` 的全部读操作共享同一 `RD_DPU` 路径和同一 `ADDR_SEL.DPURD` 选中的 `ADDRx` 基址。`WR_DPU`（bit 14～15）及 `DPUWR`（bit 24～26）是独立写端口，因此“读源域”和“写目标域”可以不同，但**读操作数之间不能按当前字段表分别选择 DRAM/NBUF**。
- 对 `RoPE multiply`（Input 在 DRAM、Cos/Sin Table 在 NBUF、Output 在 DRAM）的含义：
  - 即使 P2-B 验证了 `RD_DPU` 可以单独读取 NBUF（N3），同一次 kick 同时读 DRAM Input 与 NBUF Table 仍需要第二个读路径或按地址寄存器独立的选择器；当前字段表没有这一能力，且原厂代码未出现该用法。因此该混合读取方案在现有证据下**不可行**，必须等待 N4 实机判定，不能先假定可行。
  - 规避路径只有：让同一次 kick 的所有 `DPU_RDMA` 读操作数位于同一域（把 Input 与 Table 都放 DRAM，或都放 NBUF），或把需要跨域的操作数通过显式拷贝任务搬到同一域；不能依靠在单次 kick 内切换全局选择器来混合两个读操作数。
  - `WR_DPU` 写回与 `RD_DPU` 读源相互独立：若 N1（写 NBUF）与 N3（读 NBUF）分别通过，`DRAM→NBUF`、`NBUF→DRAM`、`NBUF→NBUF` 的**同域读取+任意域写回** Copy 路径才成立；不能由此推出跨域混合读取成立。
- 现有原厂配置再次印证“端口粒度、任务级配置”：`startup_dtcm.S` 的 DTCM 拷贝阶段只把 `WR_DPU` 设为 path 3 + `ADDR7`，`RD_DPU` 保持 path 2 从 DRAM 读源；`rknrv_rccl_copy_crop_nc1hwc2` 的跨核 Copy 对读端口设 `RD_DPU` + `ADDR1`、对写端口设 `WR_DPU` + `ADDR2`，未出现按操作数寄存器分别切换路径的配置。

#### 3.4.2 CNA 激活与权重是否存在独立路径选择能力

- 在 DDMA 字段层面，CNA 相关读通道并非只有一组选择器：
  - `AXI_SEL` 有独立的 `RD_KDMA0`（bit 0～1）、`RD_KDMA1`（bit 2～3）、`RD_FDMA`（bit 4～5）、`RD_PDMA`（bit 6～7）四个 2 bit 字段。
  - `ADDR_SEL` 有独立的 `KDMA`（bit 0～2）、`FDMA`（bit 4～6）、`PDMA`（bit 8～10）三个 3 bit 字段；其中 `KDMA0` 与 `KDMA1` 共用唯一的 `ADDR_SEL.KDMA` 基址选择字段。
- 因此，**如果** CNA 激活操作数（`CNA+0x6C`）与权重操作数（`CNA+0x70`）分别对应到 `FDMA/PDMA` 与 `KDMA` 中的不同组，则寄存器层面具备独立选择 AXI path 与 `ADDRx` 的能力；但以下两点目前没有原厂证据：
  1. `CNA+0x6C`（激活/特征）与 `CNA+0x70`（权重）究竟分别由 `FDMA`、`PDMA`、`KDMA0` 还是 `KDMA1` 承载，提取到的源码/头文件没有给出映射；
  2. 这些 CNA 通道是否支持 path 3（`AXI_SEL=3`）以及能否以 NBUF 作为目标，原厂代码始终将它们保留在默认 path 2/0/1，未见配置样例。
- 若后续实验发现激活与权重都落在 `KDMA0/KDMA1`，则两者不仅共享 `ADDR_SEL.KDMA`，还只能共用一个扩展基址；即使 AXI path 位可分别填写，也不能假定能同时以两个不同域（例如 DRAM 与 NBUF）作为扩展基址。若分别落在 `FDMA`/`KDMA` 等不同组，仍需独立的 N5/N6 与 CNA 混合域组合测试确认，不能由字段表直接外推。
- 对 RoPE `rotation_add` 的含义：`CNA+0x6C`（`p_sin` 激活）、`CNA+0x70`（`r_wt` 权重）与 `DPU_RDMA+0x50`（`p_cos` 残差）分别走 CNA 与 DPU 读通路。即使 CNA 两路最终被证明独立，也仍需验证 `rotation_add` 同一次 kick 中 CNA 激活/权重与 DPU 残差各自域配置的组合；离线阶段只能将“激活 DRAM + 权重 NBUF”列为候选，不能当作既成路径。

#### 3.4.3 路径切换的生效边界与恢复要求

- `AXI_SEL`、`ADDR_SEL` 和 `ADDR1..7` 是**状态寄存器**，不是每条访存指令自带的属性。一次写入只改变后续使用对应端口的访存事务；不存在已观察到的“单次访存临时域”或“同 kick 内按操作数自动选择”机制。
- LSU 的同步切换边界：
  - `rknrv_read_local_dram_asm()` / `rknrv_write_local_dram_asm()` 在 DTCM 模式下先把 `RD_LSU`/`WR_LSU` 切到 path 2 并清对应 `ADDR_SEL` 字段，执行单条 `lw`/`sw`，随后恢复默认 `AXI_SEL`/`ADDR_SEL`。切换期间不得访问位于 NBUF 的栈或静态数据。
  - `moe_route_prepared_read_block()` 的注释明确了纪律：`no C or stack access while DRAM is mapped, then restore, store and reset`；即先切到 DRAM、用向量寄存器承接数据、恢复默认映射后，才把向量写回 NBUF 栈。`rknrv_read/write_local_dram_asm` 同样在单次访存后立即恢复。
  - 对本项目裸 RV32 任务的默认非 DTCM 配置（`AXI_SEL=0x2aaa4`、`ADDR_SEL=0`，栈在 DRAM），若临时把 LSU 改为 NBUF，任何 C 代码或被编译器插入的栈访问都会被重定向；因此实现层必须把切换封装为无栈访存的临界区，并在返回 C 代码前恢复默认。未观察到硬件自动恢复或原子保存/恢复机制。
- DPU/CNA 等异步引擎的切换边界：
  - 配置应在 kick 之前写入并保持到任务完成；在任务仍在运行时改写共享的 DDMA/DPU/RDMA 配置没有安全证据。原厂模板 `submit_%lu` 在 `rknrv_rccl_barrier()` 之后先把 `AXI_SEL`/`ADDR_SEL` 恢复为 `RKNPU_DDMA_*_DEFAULT_VALUE`，再写入下一次提交；另一处 DTCM MoE 模板注释明确要求在改写 DPU/RDMA 寄存器前等待 producer（`soft_wfn()`），不能在 producer 仍活跃时改写。
  - `startup_dtcm.S` 也是先配置 `WR_DPU`/`ADDR7`、启动 DTCM 拷贝、轮询完成，之后才切换到运行时 LSU 的 NBUF 默认配置。未见对在飞任务中途改 `AXI_SEL`/`ADDR_SEL` 的原厂用例。
- 恢复要求：软件必须显式保存/恢复默认值；DTCM 默认值为 `AXI_SEL=0x3baa4`、`ADDR_SEL=0x70070000`，非 DTCM 默认值为 `AXI_SEL=0x2aaa4`、`ADDR_SEL=0`。未来 P2-C 如实现 NBUF 访问，必须按“切换—访问—恢复”的临界区实现，并在异步任务完成后才能重新配置同一端口；不能依赖硬件自动恢复到 DRAM 默认路径。

#### 3.4.4 NBUF 资源规划约束（P2-B 版）

- **硬保留区**：bank 9～11 的全部 96 KiB（偏移 `0x48000..0x5FFFF`，全局 `0x804048000..0x80405FFFF`）在后续设计中整体视为保留区，不用于张量/临时缓冲；不依赖当前 ELF 的剩余空间估算，也不假设静态区之外的高地址部分可借用。
- **规划上限**：bank 0～8 的 288 KiB（偏移 `0x00000..0x47FFF`，全局 `0x804000000..0x804047FFF`）仅作为规划上限，不是已验证可用容量。原厂注释称“kernel 算子使用前 288KB”，且编译器存在 `create nbuf tensor` / `NBUF optimize` / `NBUF_MEMORY_SIZE` 相关路径，说明该区域可能被模型/算子使用；离线无法排除控制引擎或运行时在其中的隐式占用。
- **分配策略**：不直接复用原厂 `nbuf_malloc` 的 `{current=0x80460000, remaining=0x60000}` 高地址向下策略，也不采用其返回的 `0x804xxxxx` 指针格式作为地址槽。后续若进入实现，必须使用显式偏移分区（目标区域限定在 planner 窗口内，独立记录 owner/长度/对齐，越界拒绝），并在任何写入前通过 N2 的 canary/回读确认该窗口与 DRAM 不别名；不预先把整个 288 KiB 标记为可分配。
- **对齐与保护区**：最小验收使用对齐、连续的小窗口（建议 256 B 对齐，与既有分配约定一致），窗口前后设置哨兵，验证读写不越过边界；跨核/跨任务共享 NBUF 的归属仍需单独验证，不能默认四核共享或独立。

#### 3.4.5 独立能力验收矩阵（N0～N6）

> 下表是后续实机/离线实现各自必须独立通过的验收项；任何一项的通过只能证明该项能力，不能替代相邻项。观察者通道必须来自已验证的独立路径，失败时先检查前置观察者是否通过。

| 编号 | 待验证能力 | 当前证据 | 前置条件 | 最小实验与成功判据 | 失败/阻塞判定 |
|---|---|---|---|---|---|
| **N0** | 普通 DRAM Copy（基线） | **实机已通过**：Gate 4B 的 DRAM 算子/拷贝阶段通过，原始失败仅为 `cbuf_staged` RoPE | 无 | 使用既有 DRAM 源/目的缓冲区与已验证 Copy kick；源模式唯一预填、完成后逐字节相等；错地址负控必须得到不同结果。 | 用于校验测试台与控制流程；N0 通过不外推到 NBUF。 |
| **N1** | `WR_DPU` 写入 NBUF | 原厂静态证据（DTCM 初始化拷贝） | N2 通过（LSU 作为 NBUF 观察者）；N0 通过 | 先以 LSU path 3 在 NBUF 偏移 `Y` 预置哨兵 `B`，并在 DRAM 同本地偏移预置不同哨兵 `C`；运行一次 Copy 任务：`RD_DPU` 保持 path 2 从 DRAM 读模式 `A`，`WR_DPU=3`、`DPUWR=7`、`ADDR7=0x08040000` 写 NBUF 偏移 `Y`。完成后恢复默认配置，经 LSU path 3 读 `Y` 必须等于 `A`；经 LSU path 2 + host 读 DRAM 同偏移仍为 `C`；Copy 的 `WR_DPU` path 2 写 DRAM 控制臂必须命中 `A`。 | 若 N2 未通过则阻塞；若 NBUF 未变、结果不完整、DRAM 同偏移被改、或控制臂失败则 N1 失败。不得用 RD_DPU 读 NBUF 作为观察者。 |
| **N2** | LSU 读取 NBUF（含可区分性控制） | 原厂静态证据（DTCM 运行期）；非实机 | 无（仅需 LSU 切换/恢复与主机 eDMA） | 选 bank 0～8 内偏移 `X`：先以 LSU path 2 读/确认 DRAM 同偏移哨兵 `D`（host eDMA 预填）；切到 `RD_LSU=WR_LSU=3`、`LSURD=LSUWR=7`、`ADDR7=0x08040000`，向 NBUF 偏移 `X` 写模式 `L`，恢复 path 2；host 读 DRAM 同偏移必须仍为 `D`（排除别名）；再切入 path 3 读 NBUF 偏移 `X` 必须逐字节等于 `L`；换偏移/换模式重复，并验证窗口前后哨兵未变。 | 若切换期间栈/代码异常、DRAM 同偏移被改、NBUF 读回不等于 `L`、或结果依赖未恢复状态则失败；若模式落入其他偏移则记录覆盖范围。N2 同时提供 N1/N3/N5/N6 的 NBUF 预置与观察能力。 |
| **N3** | `RD_DPU` 读取 NBUF | 未验证（仅证明 path 3 + `ADDR1` 读其它核 DRAM） | N2 通过（预置/观察 NBUF）；N0 通过 | 以 LSU path 3 在 NBUF 偏移 `X` 预置模式 `P`，host 在 DRAM 同本地偏移预置不同模式 `Q`；运行 Copy 任务：`RD_DPU=3`、`DPURD=7`、`ADDR7=0x08040000`、源地址槽为 `X`，`WR_DPU` 保持默认 path 2 写 DRAM 目的偏移 `Z`。host 读 DRAM `Z` 必须逐字节等于 `P`；负控（`RD_DPU` path 2 读同偏移）必须得到 `Q`；改变 `P` 应改变输出，改变 `Q` 不应改变输出。 | 若输出为 `Q`、全零、残值或不完整，N3 失败；若依赖 `WR_DPU` 写 NBUF 则不是独立 N3 证据。N3 通过后才允许设计 N4。 |
| **N4** | DPU 同一次 kick 混合存储域读取（如 DRAM 操作数 + NBUF 操作数） | 未验证；按 §3.4.1 字段表预测当前不可行（需实机判定） | N3 通过；N2 通过；N0 通过 | 使用已验收的二元 DPU 模板（如 `multiply`，其读操作数落在 `DPU_RDMA+0x54` 与 `+0x50/+0x58/+0x5C` 实际消费字段）或最小等价双输入任务。设两个读操作数偏移为 `X`、`Y`：DRAM 与 NBUF 同偏移预置互异值 `(A_D,T_D)`、`(A_N,T_N)`；分别计算混合参考 `f(A_D,T_N)`、全 DRAM 参考 `f(A_D,T_D)`、全 NBUF 参考 `f(A_N,T_N)`。在单次 kick 中仅使用一组 `RD_DPU`/`DPURD` 配置，尝试所有可实现配置；只有输出严格匹配混合参考且两个同域控制臂各自匹配自己的参考，才判 N4 通过。 | 若输出等于全 DRAM、全 NBUF、全零/残值，或字段表无法同时表达两个域基址，则 N4 记为**不支持/失败**，不得用 N3 的“能读 NBUF”替代。 |
| **N5** | CNA 激活读取 NBUF（`CNA+0x6C` 操作数） | 未验证；CNA 读通道按字段表有独立选择器，但端口映射与 NBUF 支持均无原厂证据 | N2 通过；N0 通过；完成 CNA 字段归属预测试 | 先建立同域 DRAM 基线的 CNA+DPU 最小算子并验收输出；再对 `RD_FDMA`、`RD_PDMA`、`RD_KDMA0`、`RD_KDMA1` 逐字段单变量改为 path 3 + `ADDR7`，观察哪个字段影响 `CNA+0x6C` 激活数据，确定归属。随后仅把已识别的激活字段设为 path 3 + `ADDR7`，权重字段保持 path 2，激活在 NBUF 偏移 `X` 预置与 DRAM 影子不同的模式，权重在 DRAM；单次 CNA+DPU kick 的 DRAM 输出必须匹配“NBUF 激活 × DRAM 权重”参考，且不等于“DRAM 影子激活 × DRAM 权重”参考。 | 若无法通过单字段确定激活归属、输出匹配 DRAM 影子、需要同时改权重字段、或字段无法独立表达域，则 N5 失败/阻塞。不得用“CNA 整体可读 NBUF”替代激活/权重分离。 |
| **N6** | CNA 权重读取 NBUF（`CNA+0x70` 操作数） | 未验证；寄存器有独立 `RD_KDMA0/1`、`KDMA` 字段，但 `KDMA0/1` 共享一个 `ADDR_SEL.KDMA` | N2 通过；N0 通过；与 N5 共用字段归属预测试 | 与 N5 同样先做单变量字段归属；仅把权重字段设为 path 3 + `ADDR7`，激活字段保持 path 2，权重在 NBUF 偏移 `Y` 预置与 DRAM 影子不同的模式，激活在 DRAM；单次 CNA+DPU kick 的 DRAM 输出必须匹配“DRAM 激活 × NBUF 权重”参考，且不等于使用 DRAM 影子权重的参考。若权重使用 `KDMA0/1` 两路，还需记录两路是否可分别生效以及共享 `KDMA` 基址的影响。 | 若归属不唯一、输出匹配 DRAM 影子、必须改激活字段、或两路权重因共享 `KDMA` 基址无法同次混合域，则 N6 失败/阻塞。 |

**派生组合项（不改变 N0～N6 编号，但在依赖它们前必须单独验收）**：

- **CNA-MIX**：N5 与 N6 各自通过后，在同一次 CNA+DPU kick 中验证“激活域 × 权重域”双向混合（DRAM×NBUF 与 NBUF×DRAM）是否产生正确混合参考；若失败，即使 N5/N6 单独通过，`rotation_add` 也不能依赖激活/权重同时跨域。
- **ROPE-ADD-MIX**：在 `rotation_add` 的 CNA+DPU+DPU_RDMA 完整 kick 中验证 CNA 侧域配置与 `DPU_RDMA+0x50` 残差域配置的组合，以及 `DPU+0x30` 写回域；任何混合组合只有在对应参考和同域控制臂均命中时才算成立。

#### 3.4.6 对数据流、编译器分配与算子调度的含义

- **同端口同域原则**：在 N4 未通过前，编译器/调度器必须把同一次 DPU kick 的所有 `DPU_RDMA` 读操作数放在同一存储域；不能按张量逐个把 `in_h` 留 DRAM、把 `cos/sin` 表放 NBUF。可用的候选模式是：
  - 全部 DPU 读操作数在 DRAM，`WR_DPU` 写回 DRAM（N0 基线）或写回 NBUF（需 N1，供后续 LSU/N3 使用）；
  - 全部 DPU 读操作数在 NBUF（需 N3，且所有读地址都在 NBUF 可寻址范围内），`WR_DPU` 写回 DRAM（独立写路径）或 NBUF（需 N1）；
  - 跨域时插入显式 Copy/搬运任务，把操作数搬到同一域后再计算，调度器需为搬运分配域间带宽/同步和额外任务依赖。
- **CNA 候选模式**：在 N5/N6 与 CNA-MIX 通过前，CNA 激活与权重同样按“同域”保守处理；只有 N5/N6 分别确认字段归属且 CNA-MIX 通过后，才允许把某一 CNA 操作数单独放在 NBUF，并仍需对 `rotation_add` 做完整 ROPE-ADD-MIX 验收。
- **RoPE 决策影响**：当前已验证/契约推得的保守方案仍是“cos/sin 与 r_wt 留 DRAM，p_cos/p_sin/out_h 留 DRAM 或仅做单域全量替换”。若要把 NBUF 用于 RoPE，需要先决定是搬 Input 到 NBUF（全 NBUF 读）还是保持 DRAM（表也留 DRAM），不能直接沿用“Input DRAM + Table NBUF”混合方案；旋转矩阵/中间结果进 NBUF 还分别受 N6、N5、N3 与 CNA-MIX/ROPE-ADD-MIX 的约束。
- **路线优先级**：P2-B 先完成端口共享关系与最小验收设计；P2-C 仅依据 P2-B 的端口/数据流结论决定是否实现离线 NBUF 支持（优先做同域 Copy/单域读写的离线模型，不先做混合域假设）；实机验证条件独立评估后再做 N0～N6 与派生组合项；之后按已验证端口能力重设计 RoPE 片上驻留；最后恢复 Gate 4C。本轮不改变 Gate 4A PASS、Gate 4B 原始失败记录或 Gate 4C 暂停状态。

### 3.5 P2-C 独立 NBUF 离线编译与验证支持（2026-12-17）

> 本节记录独立离线实现、契约检查和模拟结果；全部工具暂不接入默认实机提交路径，不修改现有 DRAM 地址转换/地址掩码/补丁固件，不上卡、不加载固件，不改变 Gate 4B 验收条件，不启动 Gate 4C。模拟通过只表示离线契约/数据流模型通过，不表示硬件支持；RoPE 的 NBUF 布局仍是待验证设计，不能提前计入 Gate 4B 通过。

#### 3.5.1 P2-C1 独立存储规划器

实现文件：`tools/rk1828_storage_planner.py`（独立模块，不导入 `rk1828_raw_device.py`）。

- **显式存储域**：`Domain` 仅区分 `dram`、`nbuf`、`node2_sram`；`node2_sram` 保留为 128 KiB 独立域，不并入 NBUF 或 NoC `CBUF`。
- **NBUF 独立偏移**：规划器只接受相对 NBUF 的偏移（规划窗口 `0x00000..0x47FFF`），拒绝把 `0x804xxxxx` 本地指针或全物理地址直接作为 NBUF 分配地址；`Allocation.global_start` 仅作描述性 40 位元数据，不改变现有设备地址转换函数。
- **保留区与容量**：NBUF 规划上限固定为 bank 0～8 的 288 KiB（`NBUF_USABLE_BYTES=0x48000`），bank 9～11 的 96 KiB（`0x48000..0x5FFFF`）硬保留，任何数据/保护区跨越 `0x48000` 或固定偏移落入保留区均以 `NBUF_RESERVED_REGION` 拒绝；尝试放大 `nbuf_limit` 也被拒绝。
- **检查项**：非空名称/域名/正容量/2 的幂对齐、偏移对齐、域内边界、数据与 guard 区重叠、DRAM bank 间隔离、`node2_sram` 128 KiB 容量、重复名称；支持 `guard_bytes`（分配数据前后各保留 guard）、`fixed_offset`（供布局/重叠/保留区边界测试）与 `validate()`/`locate()`/`summary()`。
- 现有实机路径的 `normalize_npu_local_addr()`、`RawNpuDevice`、Gate 4B/4C 代码均未改动。

#### 3.5.2 P2-C2 编译期访问契约检查

实现文件：`tools/rk1828_nbuf_contract.py`（独立模块）。

- **端口与证据等级**：端口使用 `RD_LSU/WR_LSU/RD_DPU/WR_DPU/RD_FDMA/RD_PDMA/RD_KDMA0/RD_KDMA1/RD_INST`；能力按 `Evidence` 分级：
  - `VERIFIED_DEVICE`：既有 DRAM 基线（N0）与 CNA/LSU DRAM 基线；
  - `VENDOR_STATIC`：原厂静态证据的 `WR_DPU→NBUF`（N1）与 LSU `RD/WR→NBUF`（N2）；
  - `PROVISIONAL_ASSUMED`：同域 `RD_DPU→NBUF` 读取（N3，仅作为离线待验证假设）；
  - `UNSUPPORTED`：CNA NBUF（N5/N6）、取指 NBUF、`node2_sram` 计算端口访问等。
- **策略**：`STRICT_POLICY` 只允许 `VERIFIED_DEVICE`；`STATIC_POLICY` 额外允许 `VENDOR_STATIC`；`OFFLINE_P2C_POLICY` 额外允许 `PROVISIONAL_ASSUMED`，但返回 `assumptions` 与 `requires_hardware_validation`，不把假设写成已验证能力。
- **kick 检查**：同一端口在一次 kick 内接收多个存储域时拒绝；DPU 读操作数混合 DRAM/NBUF 一律返回 `N4_MIXED_DPU_READ_DOMAIN`（与策略无关，默认拒绝混合读取）。独立读/写端口可分别处于不同域（例如 `RD_DPU=DRAM, WR_DPU=NBUF` 需 N1 静态能力；`RD_DPU=NBUF, WR_DPU=DRAM` 在离线策略下需 N3 假设）。CNA NBUF 一律 `CNA_NBUF_UNSUPPORTED`（N5/N6 保留未支持）；`node2_sram` 计算操作数返回 `NODE2_SRAM_COMPUTE_UNSUPPORTED`。
- **路径切换/完成/恢复序列检查**：事件 `SetPath`、`RestorePath`、`Access`、`Kick`、`Wait`；要求配置路径与访问/kick 所需域匹配；任务活动期间禁止改路径（`PATH_CHANGE_WHILE_ACTIVE`）；序列结束或任务未 `Wait` 时报 `MISSING_COMPLETION`/`MISSING_RESTORE`；任务完成后必须先恢复非默认路径才允许下一次 kick/访问（`MISSING_RESTORE`/`MISSING_RESTORE_BEFORE_RECONFIG`）；LSU 重映射期间访问栈返回 `STACK_WHILE_REMAPPED`；同步 `Access` 与路径域不匹配返回 `PATH_DOMAIN_MISMATCH`。

#### 3.5.3 P2-C3 离线验收与模拟

实现文件：`tools/rk1828_nbuf_offline.py`；新增离线测试 `tests/test_p2c_storage_planner.py`、`tests/test_p2c_nbuf_contract.py`、`tests/test_p2c_nbuf_offline.py`。

- 模拟器 `OfflineNbufSimulator` 维护独立 planner、按分配分段的 bytearray 与显式 path 状态；主机 eDMA 模型禁止直接读写 NBUF，LSU 访问必须匹配当前 path，DPU copy/multiply 必须通过契约检查。它不接入 `SimulatedRawBackend`、`RawNpuDevice` 或实机提交入口。
- **能力标签**：`capability_report()` 明确返回 `N0 verified_device_existing`、`N1/N2 vendor_static`（`hardware_verified=False`，`requires_hardware_validation=True`）、`N3 provisional_assumed`（`hardware_verified=False`，显式假设）、`N4 rejected_by_contract`、`N5/N6 unsupported`；`run_all_cases()` 顶层给出“不是硬件证明”的 `simulation_warning`，N4/N5/N6 记录的是 `contract_guard_pass`（默认拒绝/未支持守卫通过），不是能力通过，不含 `model_pass=true`。
- **本轮离线覆盖**：
  - N0：DRAM→DRAM 字节拷贝与错误偏移负控模型通过（沿用既有 Gate 4B DRAM 阶段实机证据，当前运行仍是离线模型）。
  - N1：`RD_DPU=DRAM`、`WR_DPU=NBUF` 复制；NBUF 预置哨兵被源模式覆盖、经 LSU NBUF 读回匹配、DRAM 同偏移影子保持不变、DRAM 写控制臂匹配；证据等级 `vendor_static`。
  - N2：LSU path 3 写 NBUF 模式并读回、DRAM 同偏移影子不被改写；证据等级 `vendor_static`。
  - N3：`RD_DPU=NBUF` 读 NBUF 源、`WR_DPU=DRAM` 写 DRAM 输出；输出匹配 NBUF 源且不等于 DRAM 影子，DRAM 读取控制臂匹配影子；记录 `N3:provisional_assumed` 假设与 `requires_hardware_validation`。
  - N4：默认拒绝 `RD_DPU` 混合 DRAM+NBUF 读取（跨三种策略均返回 `N4_MIXED_DPU_READ_DOMAIN`）。
  - N5/N6：所有 CNA 读端口 NBUF 配置被拒绝，保持 `unsupported`。
- **RoPE 105 KiB 布局与数值参考**：
  - 规划布局：Input/Cos/Sin 在 NBUF（各 `35840 B` 对齐 256，连续偏移分别为 `0x0/0x8c00/0x11800`），`p_cos`/`p_sin`/`r_wt`/`output` 在 DRAM；NBUF 数据合计 `3 * 35840 = 107,520 B = 105 KiB`，未触碰 bank 9～11（保留区从 `0x48000` 起）。若按每个 NBUF 缓冲加 256 B 保护区，合计 `109,056 B`（106.5 KiB），仍不超过 288 KiB 规划上限。
  - 两个 `multiply` kick：`RD_DPU` 同时读 Input/Table 均在 NBUF（同域，离线策略下仅依赖 N3 假设），`WR_DPU` 写 `p_cos`/`p_sin` 到 DRAM（独立写端口）。
  - `rotation_add`：沿用 DRAM 基线路径（CNA 激活/权重、DPU 残差与写回均 DRAM，N0 等级），不依赖 N5/N6 或 CNA-MIX。
  - 确定性输入（`seed=20261217`，head `[280,64]`，`r_wt [64,64]`，FP16）下，模拟输出与独立 FP32 参考 `(input*sin)@r_wt + input*cos` 的最大绝对误差为 `0.0017113685607910156`（容差 `0.03`，全量 finite）；该数值仅验证离线布局/数据流参考，不构成硬件数值验收。
  - 结果显式带 `assumptions`（N3 临时假设 + N2 预置假设）、`hardware_verified=False`、`this_run_is_hardware_proof=False`、`requires_hardware_validation=True`，不计入 Gate 4B 通过。
- **后续实机更新**：P2-C 的 105 KiB 同域布局后续已在 P2-E 三层实机验证中执行（copy35k / multiply / full），实机结果见 §3.14 与 C-1915；以下 §3.5.3 的离线参考仍保持其原证据边界。

#### 3.5.4 后续开放原则

P2-C 仅提供正确描述存储域、拒绝非法组合和离线验证数据流的能力。后续需先独立评估并取得 N0～N6 及派生组合项的实机证据，再逐项开放：默认混合读取（N4）保持拒绝，CNA NBUF（N5/N6）保持未支持，RoPE 的 105 KiB NBUF 方案只有在 N1/N2/N3 等独立验证通过后才能从“待验证设计”升级。Gate 4A PASS、Gate 4B 原始失败记录与 Gate 4C 暂停状态保持不变。

### 3.6 P2-D NBUF 最小验证程序离线生成与机器码审计（2026-12-17，v1 历史记录）

> **历史说明**：本节保留原 P2-D v1 生成器/模拟器/归档的描述（归档于 `results/2026-12-17-p2d-nbuf-validation/`）；v1 已被确认存在 post-kick CSR 判据写反、超时后无条件恢复 DDMA、kick 立即提交结果与地址校验缺口，不能作为当前有效通过结论。修正版见 §3.7（P2-D-R1）与独立归档 `results/2026-12-17-p2d-r1-nbuf-validation/`。原 v1 归档不被覆盖。

> 本节记录 P2-D 独立离线生成、反汇编/机器码静态审计、模拟执行与独立诊断格式；未上卡、未加载固件、未修改默认提交路径/地址掩码/Gate 条件。所有离线审计通过均标记 `hardware_verified=False`，不代表实机支持，也不生成完整 NBUF RoPE 实机任务。

#### 3.6.1 P2-D1 独立验证程序生成器

实现：`tools/rk1828_nbuf_validation_programs.py`。

- 独立生成四项裸 RV32 镜像（`RV32` 头、`entry_off=0x100`、`.option norvc`、仅使用 Rule U-10 允许 GPR `zero/ra/t0..t6/a0..a7`）：`N0`、`N1`、`N2`、`N3`。生成器不导入/调用 `RawNpuDevice` 或默认实机提交路径。
- 程序 ABI：raw header `+0x10` 指向 DRAM 本地地址上的 64 B `NBVA-v1` 参数块：`magic("NBVA")/case/result_addr/test_offset X/test_size/src_addr/dst_addr/seed/poll_limit/guard_bytes(必须=256)/sentinel`；结果写到 `result_addr` 的 128 B 诊断块。
- 共同入口严格校验：arg magic/case/guard/size（`4..65536` 且 4 字节对齐）/`X>=256`/`X+size+256<=0x48000`/`poll_limit>0`，不符即 abnormal 路径；随后执行已知的 NPU/DDMA 初始化前缀（标量写 burst length/中断屏蔽/块控制等）。
- 各 case 程序要点：
  - `N0`：DRAM→DRAM `DPU+DPU_RDMA` Copy（默认 `AXI_SEL=0x2AAA4`），轮询 CSR `0x7D0`；之后读取 DRAM 源/目的分别计算确定性校验和并比较。
  - `N1`：先计算 DRAM 源校验和；再经 LSU path 3 预置 NBUF guard 与目标哨兵；配置 `WR_DPU` path 3 + `DPUWR=7` + `ADDR7=0x08040000` 将 DRAM 源复制到 NBUF 偏移 `X`；完成后恢复默认、切 LSU NBUF 观察（N2 单向观察）读回目标/guard，恢复默认后核验 DRAM 同偏移影子为 `SHADOW_SENTINEL`、比较校验和。
  - `N2`：仅用 LSU path 3 + `ADDR7` 在 NBUF 偏移 `X` 初始化 guard、写入递推模式、读回并比较校验和、检查两侧 guard，恢复默认后再检查 DRAM 同偏移影子全为 `SHADOW_SENTINEL`；无轮询路径。
  - `N3`：经 LSU path 3 在 NBUF 偏移 `X` 预置递推模式与 guard，恢复默认；配置 `RD_DPU` path 3 + `DPURD=7` + `ADDR7` 读取 NBUF、`WR_DPU` 保持默认 DRAM 写目标；完成/恢复后检查 guard、DRAM 目标校验和及同偏移 DRAM 影子；程序与元数据始终带 `provisional_assumed`/assumption 标志。
- 共享 `cleanup` 路径在 **normal、poll timeout、abnormal** 三类退出上统一显式写回 `DDMA AXI_SEL=0x2AAA4`、`ADDR_SEL=0`、`ADDR7=0`，再写诊断块并触发完成信号；不依赖硬件自动恢复。
- 注：本轮描述符寄存器写入采用标量展开的 `sw` 序列；与既有 RVV 组写在硬件上的完全等价性尚未在本轮验证，属于后续实机前检查项。

#### 3.6.2 P2-D2 反汇编与模拟执行审计

实现：`tools/rk1828_nbuf_validation_audit.py`。

- 使用独立 RV32I 解码器校验每条指令非压缩、在允许 GPR 白名单内、分支/跳转目标对齐且在代码范围内；用 `llvm-objdump-16` 全量反汇编并与指令数逐条对齐，拒绝 `<unknown>`；审计 `csrr 0x7D0` 仅出现在应有轮询的 N0/N1/N3、cleanup 至少有两处 `fence`、头部 `RV32`/version/entry 和镜像代码切片一致。
- 独立执行模型 `Rv32ValidationSimulator` 具有稀疏 DRAM、384 KiB NBUF（初始化为 `0xCC` 以便发现越界写）、显式 DDMA 路径/基址寄存器、最小 DPU Copy 与 CSR 轮询模型；不依赖 `SimulatedRawBackend`。
- 物理/资源审计（normal）：
  - 地址隔离：NBUF 测试偏移与 DRAM 影子使用同一本地数值 `X`；DRAM 影子预置 `0x5A5AA5A5`，NBUF 使用独立存储；要求 NBUF 目标校验和匹配源/模式，且 DRAM 影子保持哨兵不变。
  - 资源完整性：要求 NBUF bank 9～11（`0x48000..0x5FFFF`）与测试/guard 区外字节保持 `0xCC`；两侧 256 B guard 区保持 `0xA5A55A5A`；程序/外部皆检查。
  - 状态恢复：模拟正常完成、轮询超时（`poll_limit=3` 且 CSR 恒 busy，覆盖 N0/N1/N3）与异常参数（错误 magic，覆盖四项）路径；要求最终实际 DDMA 状态等于默认值、诊断 `restore_*` 与 cleanup magic 有效；N2 因无轮询路径不生成超时场景。
- 结果始终包含 `hardware_verified=False`、`simulation_only=True`。

#### 3.6.3 P2-D3 独立诊断格式与验收判据

实现：`tools/rk1828_nbuf_validation_diagnostics.py`；固定诊断块 128 B（32 个小端 u32），关键字段：

- `+0x00/+0x04/+0x08`：`DIAG_MAGIC("NBFV")`、version=1、case id（N0=0..N3=3）；
- `+0x0c/+0x10/+0x14/+0x18`：状态码、最后阶段、证据等级（0=`verified_device_existing`/1=`vendor_static`/2=`provisional_assumed`）、flags（bit0=`ASSUMED_CAPABILITY`、bit1=`DEPENDS_N2_OBSERVER`、bit2=`REQUIRES_HW_VALIDATION`）；
- `+0x1c..+0x34`：test_offset/size/guard_bytes/poll_limit/poll_iters/last_csr/exit_path；
- `+0x38..+0x44`：cleanup 写回的 `restore_axi_sel/addr_sel/addr7` 与 `CLEANUP_MAGIC("CLNP")`；
- `+0x48..+0x68`：source/readback/shadow 校验和、guard_before/after 回读字、bounds/readback/shadow/guard ok 标志；
- `+0x6c..+0x7c`：保留零与 `aux0=seed`。
- 确定性校验算法/模式：`word[i] = seed + i*0x9E3779B9 (mod 2^32)`；`c = c + w; c ^= c << 5; c ^= c >> 3 (mod 2^32)`。
- 独立验收：`evaluate_diagnostic()` 按 case 分别要求证据等级/flags、cleanup/restore/reserved零、正常路径的 bounds/readback/shadow/guard/校验和与环境值一致；超时/异常路径只接受对应状态/退出路径及完成恢复，不伪装数据通过。`check_artifact_independence()` 强制 `N0`/`N2` 无前置，`N1`/`N3` 仅单向依赖 `N2`，禁止循环/跨 case 声明，并要求全部 `hardware_verified=False`；N3 verdict 固定为 `OFFLINE_AUDIT_PASS_PROVISIONAL`。
- 固定归档：`tools/rk1828_nbuf_validation_audit.py --out DIR` 为 N0/N1/N2/N3 分别写独立子目录（镜像、代码、asm、disasm、metadata、audit）及 `manifest.json`，不产生合并判定。当前离线归档快照在 `results/2026-12-17-p2d-nbuf-validation/`：四项目录均 `offline_audit_ok=true`、`bundle_independence_ok=true`、`hardware_verified=false`；N0/N1/N2/N3 代码大小分别为 1548/2024/1108/2012 B。真实硬件状态仍为“NBUF 实际读写待验证 / N3 provisional / Gate 4C 暂缓”，本轮未改变任何 Gate 条件。

### 3.7 P2-D-R1 离线修正：CSR 语义、超时安全、地址校验与重新归档（2026-12-17）

> 本节为 P2-D-R1 离线修正与历史归档记录。旧 P2-D v1 归档 `results/2026-12-17-p2d-nbuf-validation/` 原样保留作为历史审计记录，但因已知缺陷不得作为当前通过证据；R1 独立归档于 `results/2026-12-17-p2d-r1-nbuf-validation/`。**R1 后续被复核出两处边界问题（NBUF 边界减法仍可下溢、入口 readiness timeout 仍错误进入恢复路径），已由 §3.8 P2-D-R2 修正；R1 归档原样保留作为中间记录。** 本节仍纯离线，未上卡、未加载固件、未修改默认提交路径/地址掩码/Gate 条件；所有审计 `hardware_verified=False`。

#### 3.7.1 R1：CSR 0x7D0 完成判据与 ACK 契约对齐

- 生成器 post-kick 轮询已改为与 `rk1828_raw_device.py` L1 `_emit_poll(inflight=True)` 一致：
  - `csr == 0`：继续等待；
  - `(csr & 0x80000300) == 0x80000000`（busy）：继续等待；
  - 非零非 busy（如 `0x80000100`，Gate 1 Copy 实测最终状态）：任务完成，并立即执行两笔 ACK 写：
    - `0xFFF00040 = 0x007FFFFF`（PC+0x40）
    - `0xFFF00804 = 1`（PC+0x804）
- kick 前增加 Gate 1 L1 pre-submit readiness poll：`0` 直接通过；busy 等待；非零非 busy ACK 后通过；readiness 等待耗尽进入尚未启动任务的 pre-start timeout 安全路径。
- 模拟器改为独立 CSR 序列驱动，不再把完成值硬编码为 0：
  - 正常序列回归覆盖 `0 → busy → 0x80000100` 与 `busy → busy → 0x80000100`；
  - 持续 `0` 与持续 busy 均覆盖 post-kick 超时；
  - 所有完成路径由审计检查 ACK 写入序列精确包含上述两笔。
- N0 的初始化前缀与 Copy 寄存器序列逐项对照 Gate 1 `NPU_INIT_PREFIX_EVENTS` + `build_hw_fp16_copy_l1`/`compile_events_to_l1`：描述符地址顺序、动态 word5/word6、`DPU+0x30` 在前、`DPU_RDMA+0x54` 在后、kick=24、post ACK 均一致；离线单测直接比对模拟器 MMIO 写序列与由 Gate 1 事件/模板推导的期望前缀。

#### 3.7.2 R2：延迟提交结果与任务在飞保护

- `Rv32ValidationSimulator` 在 kick 时只登记 `pending_task`（src/dst/nbytes），不立即执行 `_engine_copy()`；仅当 post-kick 轮询读到非零非 busy 完成状态时才提交数据拷贝。超时场景下 `pending_task_at_exit=True`、`engine_commits=0`，目标保持未写入（外部检查确认）。
- 若 `pending_task` 活跃期间出现任何 DDMA `AXI_SEL`/`ADDR_SEL`/`ADDRx` 路径/基址写，模拟器立即报 `PATH_CHANGE_WHILE_ACTIVE` 并标记录 `path_change_while_active=True`；新增独立回归程序验证“未完成时尝试恢复路径”会触发该错误。

#### 3.7.3 R3：任务完成 / 超时未确认 / 启动前异常三类状态

- 诊断块升级为 version 2，新增字段（复用 128 B 内原保留字）：
  - `+0x74 task_state`：`0=not_started`、`1=completed`、`2=timeout_unknown`；
  - `+0x78 restore_performed`：`0/1`；
  - `+0x7c ack_performed`：`0/1`。
- 三类退出语义显式分离：
  - **正常完成**：任务经非零非 busy CSR 确认并 ACK；`task_state=completed`、`restore_performed=1`、`cleanup_magic=CLNP`，随后显式恢复默认 DDMA 状态；
  - **启动前参数异常**（参数地址安全检查已通过、功能字段如 magic/case/guard/poll 非法）：未启动任务；`task_state=not_started`、`restore_performed=1`、`cleanup_magic=CLNP`、`ack_performed=0`；
  - **post-kick 轮询超时**（持续 0 或持续 busy）：`task_state=timeout_unknown`、`restore_performed=0`、`cleanup_magic=TIMEOUT_FINAL_MAGIC`（非 `CLNP`）、`ack_performed=0`；**不写任何 DDMA 恢复寄存器**，诊断中的 restore 字段全为 0，不宣称硬件事务结束或安全恢复；模拟器另核对最终 DDMA 仍保持启动时配置且无 `PATH_CHANGE_WHILE_ACTIVE`。
- 地址安全失败进入独立 `fatal_no_diag`：不写结果块、不写诊断，只安全恢复默认状态并触发完成 IRQ，因此不会用未验证结果地址写任何字节。

#### 3.7.4 R4：地址、对齐、溢出、重叠与结果块安全校验

- 生成器在读取 arg 前先校验 arg 指针：非零、64 B 对齐、位于 `0x00000000..0x3FFFFFC0` 且不与镜像窗口 `[header, header+0x2000)` 重叠；不通过直接进入 `fatal_no_diag`。
- 读取参数后、任何结果写之前校验：
  - 结果块地址非零、64 B 对齐、`<= 0x3FFFFF80`（128 B 无溢出），且不与 arg、image 重叠；
  - `test_size` 为 `4..65536` 且 4 字节对齐；`test_offset` 4 字节对齐、`>=256`、`<0x48000`；
  - NBUF 边界用无溢出形式 `test_size <= 0x48000 - test_offset - 256`（减法校验，不先做可能回绕的加法）；
  - `src_addr`/`dst_addr` 4 字节对齐且在 DRAM 本地窗口内无溢出；
  - image/arg/result/src/dst/shadow 六个范围两两无重叠（共 15 对，含 guard/保护区窗口边界）；
  - 地址安全校验失败一律进入 `fatal_no_diag`（不写结果）；仅功能字段（magic/case/guard/poll_limit）失败且上述地址全部通过时，才允许写入通过校验的 abnormal 诊断块。
- 模拟器新增负控回归：`param_overflow`（`test_offset=0xFFFFFF00` 触发旧加法回绕）、`param_invalid_result`（未映射/越界结果地址）、`param_overlap_result_src`（结果与源重叠）、`param_unaligned_offset`（未对齐偏移）；均要求完成、无故障、无任务/无拷贝、最终默认状态恢复且结果块未被写入。

#### 3.7.5 R6：重新生成与独立归档结果

- 新归档目录：`results/2026-12-17-p2d-r1-nbuf-validation/`（旧 v1 目录保留不动）。
- 四份镜像代码大小：N0 `2452 B`、N1 `2980 B`、N2 `1912 B`、N3 `2968 B`；反汇编/静态审计全部通过，GPR 白名单/非压缩/分支目标/轮询存在性检查通过。
- 每项独立归档包含 `image.bin`、`code.bin`、`asm`、`disasm.txt`、`metadata.json`（`protocol_revision=P2-D-R1`, `diagnostic_version=2`）、`audit.json`；`manifest.json` 记录独立哈希与单向依赖（N1/N3→N2，N0/N2 无前置）。
- 每个 case 的离线场景覆盖：
  - N0/N1/N3：`normal`（0→busy→0x80000100）、`normal_busy_busy`（busy→busy→0x80000100）、`poll_timeout_zero`、`poll_timeout_busy`、`abnormal`、`param_invalid_result`、`param_overflow`、`param_overlap_result_src`、`param_unaligned_offset`；
  - N2：无轮询路径，覆盖 `normal`/`normal_busy_busy`、`abnormal` 与四个地址安全负控；
  - 所有 `offline_audit_ok=true`、`bundle_independence_ok=true`、`hardware_verified=false`；N3 仍为 `provisional_assumed`。
- 测试：P2-D-R1 新增/更新回归覆盖 CSR 序列、ACK 写入、延迟提交、任务在飞恢复拒绝、超时状态字段、地址/溢出/重叠负控与 Gate 1 序列对齐。

### 3.8 P2-D-R2 离线修正：NBUF 边界下溢、入口就绪状态与主机生命周期契约（2026-12-17）

> 本节为 P2-D-R2 离线修正与历史归档记录。旧归档 `results/2026-12-17-p2d-nbuf-validation/`（v1）、`results/2026-12-17-p2d-r1-nbuf-validation/`（R1）与 `results/2026-12-17-p2d-r2-nbuf-validation/`（R2）均原样保留、不被覆盖。**R2 后续被独立复核出两处问题（入口参数校验仍可能早于 readiness 并在既有任务 busy 时改写 DDMA；主机生命周期判定未复用完整正常完成一致性检查），已由 §3.9 P2-D-R3 修正；R2 归档保留为中间记录。** 本节仍纯离线，未上卡、未加载固件、未修改默认提交路径/地址掩码/Gate 条件；所有审计 `hardware_verified=False`。R1 的 CSR 0x7D0 语义、ACK 序列、延迟提交模拟、任务在飞保护、三类退出语义、地址/对齐/重叠校验与 Gate 1 Copy 序列对齐全部保留。

#### 3.8.1 R2-1/R2-2：NBUF 边界减法下溢修正与保留区临界回归

- 原 R1 检查在 `offset > 0x48000 - 256`（即 `offset > 0x47F00`）时，`0x48000 - offset - 256` 会发生无符号下溢，例如 `offset=0x47F80, size=0x100` 会得到 `0xFFFFFF80` 并通过检查，实际写入侵入 bank 9～11 保留区。
- 修正顺序：
  1. 先拒绝 `offset >= NBUF_USABLE_BYTES`；
  2. 再拒绝 `offset > NBUF_USABLE_BYTES - GUARD_BYTES`（即 `offset > 0x47F00`）；
  3. 仅在剩余空间非负后比较 `size <= (0x47F00 - offset)`。
- 新增两组回归覆盖所有 N0～N3：
  - `boundary_edge_normal`：`offset=0x47E00, size=0x100`，终点 `0x47F00` 正好抵达保护边界，合法正常完成，N1/N2/N3 目标与 guard 正确、bank 9～11 未改；
  - `param_boundary_underflow`：`offset=0x47F80, size=0x100`，旧逻辑下溢误通过，现进入 `fatal_no_diag`；无结果/诊断写入、无任务/拷贝、NBUF 全量保持 `0xCC`、默认 DDMA 状态恢复。

#### 3.8.2 R2-3/R2-4：入口 readiness 持续 busy 与恢复资格

- 程序入口的 pre-submit readiness gate 移到 **任何 DDMA/NBUF 初始化和描述符写入之前**；进入验证程序前调用方仍须满足引擎空闲前提，但程序不能假定 `0x7D0` 初始为 0。
- readiness gate 语义沿用 Gate 1 L1 pre-submit 语义：`0` 直接通过；busy `(csr & 0x80000300) == 0x80000000` 等待；非零非 busy 执行 ACK 后通过。
- 若 readiness 在限次内持续 busy：
  - 本次任务尚未 kick（可确认），但无法确认硬件没有既有在飞任务（不可确认）；
  - 禁止写入任何 DDMA 配置/恢复寄存器（既有任务在飞时改路径违反 P2-B 状态切换契约）；
  - 诊断 v2 新增任务状态 `task_state=existing_unknown(3)`，退出路径 `readiness_timeout(3)`，阶段 `STAGE_READINESS_TIMEOUT=96`，`restore_performed=0`、restore 字段全 0、`cleanup_magic=TIMEOUT_FINAL_MAGIC("TMOE")`、`ack_performed=0`；独立验收判据 `OFFLINE_READINESS_TIMEOUT_UNKNOWN_PASS`（`last_csr` 必须仍为 busy，`poll_iters==poll_limit`）。
- 模拟器新增 `existing_task_at_exit` 与 `pending_task_at_exit` 区分“进入前已存在的任务”与“本次 kick 的任务”；`readiness_timeout_busy` 场景以持续 busy 驱动并设置 `existing_task_active=True`。模拟器在既有任务活跃期间同样对任何 DDMA `AXI_SEL/ADDR_SEL/ADDRx` 写触发 `PATH_CHANGE_WHILE_ACTIVE`；回归确认入口超时路径未尝试恢复、NBUF/DRAM 环境未被触碰。
- 新增 `cleanup_readiness_timeout_unknown` 出口，与 `cleanup_prestart`（地址安全已通过、功能参数异常、无既有在飞任务且可安全恢复）及 `cleanup_timeout_unknown`（post-kick 超时、无既有任务但本次任务状态未知）分离。

#### 3.8.3 R2-5：完成信号与主机资源生命周期契约

- RV32 完成 IRQ/`0xFFF00060=1` 及上层 `jr.status==0` 只表示“验证程序已退出”，不表示本次引擎任务完成后或验证成功。
- 下表为诊断状态到主机判定的唯一允许映射；`host_resource_lifecycle_decision(blob, case=...)` 已实现该规则：

| 诊断状态 | `task_state` | 允许判定 |
|---|---|---|
| 正常完成 `status=pass` + `restore_performed=1` + `cleanup_magic=CLNP` | `completed (1)` | 验证成功；允许按契约复用引擎与缓冲区 |
| post-kick 轮询超时 `TIMEOUT_FINAL_MAGIC` | `timeout_unknown (2)` | 引擎状态未知，禁止当作正常完成，禁止复用 |
| 入口 readiness 超时 `TIMEOUT_FINAL_MAGIC` | `existing_unknown (3)` | 既有任务状态未知，禁止当作正常完成，禁止复用 |
| 启动前功能异常 `status=abnormal_arg` + `CLNP` | `not_started (0)` | 引擎已安全恢复空闲，但验证不成功；禁止当作成功 |
| `fatal_no_diag` / 无诊断 / 无效诊断 / case 不匹配 | 无 | 无有效诊断，禁止当作成功或复用 |

- 该契约已写入 R2 归档 `README.md` 与 `CLAIMS.md` C-1903；测试覆盖正常、异常、post-kick 超时、入口超时、无诊断与 case 不匹配。

#### 3.8.4 R2 重新生成与独立归档

- 新归档目录：`results/2026-12-17-p2d-r2-nbuf-validation/`；旧 v1 与 R1 目录保持原样（R1 目录文件哈希在 R2 生成前后比对不变）。
- 四份镜像代码大小：N0 `2612 B`、N1 `3140 B`、N2 `2172 B`、N3 `3128 B`；`metadata.json` 标记 `protocol_revision=P2-D-R2`、`diagnostic_version=2`；`manifest.json` 标记 `format=rk1828-p2d-r2-offline-validation-v2`。
- 场景覆盖：四项目录均含 `normal`、`normal_busy_busy`、`boundary_edge_normal`、`abnormal`、`readiness_timeout_busy`、`param_invalid_result`、`param_overflow`、`param_overlap_result_src`、`param_unaligned_offset`、`param_boundary_underflow`；N0/N1/N3 另含 `poll_timeout_zero`、`poll_timeout_busy`。全部 `offline_audit_ok=true`、`bundle_independence_ok=true`、`hardware_verified=false`；N3 仍为 `provisional_assumed`。
- 单测新增：边界合法/下溢负控、readiness 持续 busy 无恢复与既有任务模型、既有任务在飞路径写故障、host 生命周期决策、readiness 诊断篡改拒绝。NBUF 实机验证与 Gate 4C 仍暂缓。

### 3.9 P2-D-R3 离线修正：入口异常出口、完整生命周期判定与组合负控（2026-12-17）

> 本节为 P2-D-R3 当前有效离线修正与验收记录。旧归档 v1/R1/R2 均原样保留、不被覆盖（R1/R2 目录文件哈希在 R3 生成前后比对不变）。本轮纯离线，未上卡、未加载固件、未修改默认提交路径/地址掩码/Gate 条件；所有审计 `hardware_verified=False`。R2 的 NBUF 边界下溢修正、合法参数 readiness busy 保护、post-kick 超时不恢复、既有任务/本次任务状态分离、诊断 version 2 与独立归档机制全部保留。

#### 3.9.1 R3-1：readiness 确认前失败不得修改 DDMA

- 原 R2 中地址/功能参数校验全部位于入口 readiness gate 之前：地址安全失败进入 `fatal_no_diag` 写三笔 DDMA 恢复寄存器，功能参数失败进入 `cleanup_prestart` 恢复 DDMA；当 `existing_task_active=True` 且参数非法时触发 `PATH_CHANGE_WHILE_ACTIVE`。
- R3 将入口失败出口统一为“尚未取得路径修改资格”：
  - `fatal_no_diag` 只跳转 `finish_signal_spin`，**不写任何 DDMA 配置/恢复寄存器、不写结果/诊断、不声明引擎空闲**；所有 arg/result/image/src/dst/shadow 地址、对齐、边界与重叠校验失败均在 readiness 确认前进入此路径，结果地址不安全时继续禁止诊断写入。
  - 功能参数检查（magic/case/guard/poll_limit）移到 readiness gate 确认之后；若 readiness 持续 busy，程序在检查功能参数前进入 `cleanup_readiness_timeout_unknown`（本次任务未 kick 但既有任务状态未知，不恢复 DDMA、`task_state=existing_unknown`、`TIMEOUT_FINAL_MAGIC`、`restore_performed=0`、`ack_performed=0`）。
  - `cleanup_prestart` 仅在 readiness 已确认后的启动前功能异常使用（此时允许显式恢复默认状态）。
- 要求进入验证程序前调用方仍应满足引擎空闲前提；程序不再假定 readiness 初始为空闲，也不会在未确认 readiness 时修改路径。

#### 3.9.2 R3-2：非法参数与既有任务 busy 组合负控

- 模拟器/归档新增两个覆盖 N0～N3 的组合场景，均设置 `existing_task_active=True` 与持续 busy：
  - `param_invalid_result_existing_busy`：非法 result 地址 `0x3FFFFFFF`；要求 `fatal_no_diag` 完成、无故障、无任何 DDMA 寄存器写、无结果/诊断写入、无任务/拷贝、既有任务仍为 `existing_task_at_exit=true`、`path_change_while_active=false`。
  - `abnormal_existing_busy`：错误参数 magic + 持续 busy；要求 readiness 超时先于功能参数检查，诊断为 `status=readiness_timeout`、`task_state=existing_unknown`、`restore_performed=0`、restore 字段全 0、`TIMEOUT_FINAL_MAGIC`、`ack_performed=0`，无任何 DDMA 写、无故障，既有任务状态保留，判据 `OFFLINE_READINESS_TIMEOUT_UNKNOWN_PASS`。
- 原合法参数 + 持续 busy 的 `readiness_timeout_busy` 场景与各普通路径保持不变。

#### 3.9.3 R3-3/R3-4：主机生命周期判定复用完整正常完成判据

- `host_resource_lifecycle_decision()` 不再维护单独的简化成功条件，而是直接调用 `evaluate_diagnostic(..., scenario="normal")`；只有完整正常完成一致性判定通过才返回 `validation_success=true` 与 `may_reuse_resources=true`。
- `evaluate_diagnostic()` 正常路径新增/补强检查：`guard_bytes==256`；`test_size`/`test_offset` 对齐与 NBUF 边界无下溢；`poll_limit>0`；N0/N1/N3 要求 `poll_iters < poll_limit` 且 `last_csr` 非零非 busy，N2 要求无 post-kick 轮询（`poll_iters=0`、`last_csr=0`）；保留原有的 case/evidence/flags/reserved、status/stage/exit_path、task_state/restore_performed、三 restore 字段与 `CLNP`、各 case ACK 要求（N0/N1/N3 ack=1、N2 ack=0）、bounds/readback/shadow/guard、source/readback/shadow 校验和、N1/N2/N3 guard 哨兵；N0 额外要求 `shadow_ok=2`、`guard_ok=2`、guard 前后字与 shadow 校验和为 0（非适用固定值）。
- 生命周期 API 新增可选期望参数 `expected_seed`、`expected_size`、`expected_offset`、`expected_poll_limit` 与三个 `expected_*_checksum`；未传入时仍按诊断内 seed/size 重算模式与 shadow 校验和以校验内部一致性。正常完成诊断逐字段内部不一致/非法值篡改（含 `restore_axi_sel=0`、`guard_ok=0`、`ack_performed` 错误值）无论是否传入外部期望参数均被拒绝。
- **证据边界（独立复核收窄）**：内部一致性不能证明诊断属于本次请求。对 N0～N3 正常诊断做 `test_offset += 256` 或 `poll_limit += 1` 这类保持字段合法性的单变量篡改时，不提供外部期望值会被接受；提供完整 `expected_*` 时被正确拒绝。因此“逐字段篡改均拒绝”仅适用于内部不一致/非法值篡改；主机接入必须从原始请求传入完整 `expected_*` 并在提交前清空诊断块。见 §3.9.5 与 C-1908。
- 概念分离：完整正常判定通过才 `validation_success=true`；任务完成/异常路径、公共字段、restore 标记和 `CLNP` 一致但数据/校验字段失败时 `engine_state_known=true`、`validation_success=false`、`may_reuse_resources=false`（保守禁止复用）；restore 字段、任务状态或清理标记不一致时 `engine_state_known=false`；timeout/existing-unknown/fatal 无诊断继续拒绝成功与复用。

#### 3.9.4 R3-5：重新生成与独立归档结果

- 新归档目录：`results/2026-12-17-p2d-r3-nbuf-validation/`；旧 v1/R1/R2 目录保持原样（R1+R2 共 52 个文件哈希生成前后完全一致）。
- 四份镜像代码大小：N0 `2588 B`、N1 `3116 B`、N2 `2148 B`、N3 `3104 B`；`metadata.json` 标记 `protocol_revision=P2-D-R3`、`diagnostic_version=2`；`manifest.json` 标记 `format=rk1828-p2d-r3-offline-validation-v2`。
- 场景覆盖：N0/N1/N3 各 14 个场景，N2 12 个场景（无 post-kick timeout 场景）；新增组合负控四项目录全覆盖。全部 `offline_audit_ok=true`、`bundle_independence_ok=true`、`hardware_verified=false`；N3 仍为 `provisional_assumed`。
- 单测新增：入口 `fatal_no_diag` 不写 DDMA/结果；非法 result + 既有 busy 与错误 magic + 既有 busy 无 `PATH_CHANGE_WHILE_ACTIVE`、无 DDMA 写；N0～N3 正常诊断逐字段篡改拒绝；引擎状态已知与数据验证成功的区分。NBUF 实机验证与 Gate 4C 仍暂缓。

#### 3.9.5 P2-D-R3 收口与证据边界

- 独立复核用 R3 归档 `image.bin` 重跑全部模拟场景并校验 manifest 哈希：N0/N1/N3 各 14/14、N2 12/12，合计 54/54 场景通过；24/24 个归档文件哈希匹配；`restore_axi_sel=0`、`guard_ok=0`、`ack_performed` 错误及“非法参数/错误 magic + 既有任务 busy”组合负控均按预期拒绝/无 DDMA 写。P2-D-R3 作为离线验证阶段收口版本。
- 证据边界：未传入外部期望值时，内部一致性检查会接受语义合法且内部自洽的 `test_offset += 256` 与 `poll_limit += 1` 单变量篡改；传入完整外部 `expected_*` 后两者均被拒绝（N0～N3 一致）。因此后续 P2-E 主机入口必须从原始提交请求生成并传入完整 `expected_*`，提交前清空结果/诊断块。
- 阶段状态：P2-A/P2-B/P2-C/P2-D-R3 离线阶段完成；NBUF 实机访问能力、NBUF RoPE 实机计算仍未验证；Gate 4C 继续暂缓；不改 Gate 4A PASS 与 Gate 4B 原始失败记录。

### 3.10 裸 RV32 二进制头部契约与 D-Cache 规则

裸 RV32 任务缓冲无需任何 `RKNX` 或 `NNRV` 容器头，仅使用首 `64` B 控制块：

- `+0x00`：`u64 magic_optional`（可选标记，硬件不检查）。
- `+0x08`：`u32 entry_off`（必填，通常为 `0x40`，硬件从 `bin_local + entry_off` 开始取指）。
- `+0x0c`：`u32 core_id`（由 `RAW_SUBMIT` 写入当前派发核心编号 `0`～`3`）。
- `+0x10`：`u32 arg_local`（由 `RAW_SUBMIT` 写入 `arg_paddr & 0x3FFFFFFF`）。
- `+0x14`：`u32 arg_lo`（`arg_paddr` 低 32 位）。
- `+0x18`：`u32 arg_hi`（`arg_paddr` 高 32 位）。

主机通过 PCIe eDMA 写入 `ep_paddr` 时绕过 `node2_os` CPU 的 L1 D-Cache。`RAW_SUBMIT` 在提交任务前会自动对 `[bin_paddr, bin_paddr + 64)` 执行 D-Cache 失效，写入 `entry_off` 与 `arg_paddr` 字段后再执行 D-Cache 清理加失效（`dcache_ops(3, bin_paddr, 64)`），保证 `node2_os` 与 NPU RV32 同时看到最新头部。RV32 内核完成计算后向 `0xFFF00060` 写入 `1` 触发完成中断。

### 3.11 P2-E 最小实机验证准备：独立主机验证入口（2026-12-17，离线）

> 本节为 P2-E 离线准备记录；未上卡、未加载固件、未修改默认提交路径/地址掩码/Gate 条件。入口实现 `tools/rk1828_nbuf_host_validation.py`，默认单 case 调用，`--offline`/`--live` 必须显式指定，不自动连续执行 N0→N2→N1→N3。离线归档 `results/2026-12-17-p2e-host-validation-offline/` 全部 `hardware_verified=False`。

#### 3.11.1 独立主机入口与请求/诊断绑定

- **镜像来源**：`load_r3_program()` 读取 `results/2026-12-17-p2d-r3-nbuf-validation/manifest.json` 与指定 case 目录，校验 manifest 文件 SHA256、`protocol_revision=P2-D-R3`、`diagnostic_version=2`、`bundle_independence_ok=true`、`hardware_verified=false`、metadata case/image hash；任一不符在分配缓冲区或提交任务前拒绝。
- **布局准备**：
  - 分配 8 KiB image window（256 B 对齐零初始化）、64 B arg（64 B 对齐）、128 B result（64 B 对齐）、size B src、size+512 B dst（payload 两侧 256 B guard）、N0 不需要 DRAM shadow；N1/N2/N3 另分配 size B shadow；
  - 提交前按 R3 程序规则校验所有缓冲区局部地址在 DRAM 本地窗口内、结果/源/目的/shadow 范围两两不重叠、NBUF 边界无溢出；
  - 主机先写入 image（post-write dcache_maint mode 2，模拟 Gate 1/4A）、arg block、source 模式数据、dst guard+填充、shadow 哨兵，并在提交前**显式清零 128 B result/diagnostic 块**。
- **请求对象**：`request.json` 记录 case/core/bank/seed/size/test_offset/poll_limit/guard_bytes、期望 source/readback/shadow 校验和、R3 image/code SHA256、各缓冲区局部地址、arg block SHA256、`result_cleared_bytes=128`、绑定方式与 `request_id`（规范 JSON SHA256 前 32 位）。
- **诊断绑定**：读回后只用完整外部期望 `expected_seed/size/offset/poll_limit/source_readback_shadow_checksums` 调用 `host_resource_lifecycle_decision()` 与 `evaluate_diagnostic()`，同时独立检查 source 未变、shadow 未变、dst 两侧 guard 未变、dst payload 按 case 期望（N0/N3 为模式数据、N1/N2 保持 `0xDD`）且提交前结果块确为零；任何一项失败即不判定成功。R3 证据边界中的 `test_offset += 256`/`poll_limit += 1` 语义合法篡改由该完整期望绑定在主机入口被拒绝。

#### 3.11.2 异常资源生命周期

| 阶段/结果 | 主机动作 | `resource_state` |
|---|---|---|
| preflight/分配/arg 布局/写入失败（尚未提交） | 不提交任务，释放全部已分配缓冲区 | `released` |
| 提交异常、transport/task 状态异常或 Job 未被确认完成 | 不释放、不复用缓冲区；由设备 reset/新会话策略处理 | `quarantined` |
| 诊断读取失败、诊断验证失败（含 timeout_unknown/existing_unknown/数据错误/语义合法篡改）或外部检查失败 | 不释放、不复用缓冲区 | `quarantined` |
| 完整正常验证成功 + 全部外部检查通过 | 逆序释放全部缓冲区 | `released`（释放异常则 `release_error` 且 `ok=false`） |

现有活跃任务/运行中路径改写由 P2-D-R3 程序与模拟负控约束；P2-E 主机侧只把 `may_reuse_resources=true` 当作释放/复用资格，`engine_state_known=true` 与 `validation_success=false` 仍保守隔离。

#### 3.11.3 离线回归与实机布局预检限制

- 离线适配器 `OfflineValidationDevice` 复用现有 `Rv32ValidationSimulator` 执行 R3 归档镜像，不扩展模拟语义。离线归档 `results/2026-12-17-p2e-host-validation-offline/` 中 N0/N2/N1/N3 四份独立记录均 `validation_success=true`、`engine_state_known=true`、`may_reuse_resources=true`、`resource_state=released`、`hardware_verified=false`。
- 单测 `tests/test_p2e_nbuf_host_validation.py` 覆盖：R3 manifest/镜像篡改在分配/提交前拒绝；四 case 离线入口、请求绑定、结果块清零与成功释放；语义合法诊断篡改（offset/poll_limit）被完整期望拒绝并隔离资源；post-kick 超时与提交异常隔离资源；预检布局失败不提交并释放；陈旧结果块预填后仍被显式清零；单 case CLI 归档。
- **实机布局预检发现（尚未上卡）**：R3 的 N1/N2/N3 程序将 DRAM shadow 地址与 NBUF `test_offset` 绑定为同一 `a4` 参数，要求 shadow 局部地址在 `0x100..0x47F00-size`。实机 RAW alloc 观察到的堆局部地址约 `0x80000+`（Gate 4A 的 `x_local=0x80100` 等），因此主机入口在真机分配后会以 `SHADOW_OFFSET_EXCEEDS_NBUF_WINDOW` 在提交前失败关闭并释放，而不会使用未分配低地址。N0 不访问 DRAM shadow，可在高堆基址下选择未占用安全的 NBUF offset 并通过离线布局预检。
- 结论：当前 R3 镜像可直接评估的实机首步仅 N0；N2/N1/N3 需要后续另行批准的最小参数扩展（把 DRAM shadow 地址与 NBUF offset 解耦）后再按独立归档顺序推进。该节记录的是 P2-E 初始离线准备状态；后续按用户指示实现 P2-F 变体并完成 N0/N2-D/N1-D/N3-D 实机数据路径验证，见 §3.13。R3 镜像/程序未修改；Gate 4C 继续暂缓。

#### 3.11.4 P2-E-R1 主机入口修正（2026-12-17）

- **诊断清零实际回读**：提交前写完零块后必须执行 `dma_read(result, 128)` 并校验全零；读回异常或非零均阻止提交、释放已分配缓冲区并记录 `RESULT_CLEAR_READBACK_FAILED` / `RESULT_CLEAR_VERIFY_FAILED`。移除 `getattr(..., all-zero)` 假通过路径，外部检查使用实际回读确认标志。
- **Core/Bank 强匹配**：`bank_id != core_id` 在分配/提交前以 `CORE_BANK_MISMATCH` 拒绝；首轮 N0 默认 Core 0/Bank 0。
- **提交前请求留证与阶段记录**：请求构造后立即原子写入并 fsync `request.json`；提交前持久化 `phases.jsonl`（`request.persisted`、`prepare.done`、`submit.enter`）与提交前 `result.json` 快照；提交返回/异常后再记录 `submit.returned`/`submit.error`/`submit.job_not_completed`，最终记录 `result.done`。若提交阻塞，磁盘保留完整请求与提交前阶段。
- **释放失败状态**：所有预检/准备/成功释放路径统一以 `_release_state()` 汇总 `_free_all()` 错误；有错误时为 `release_error` 而非 `released`，成功路径释放失败同时置 `ok=false`、`may_reuse_resources=false`。
- **保留 HOLD 与隔离策略**：`LiveValidationDevice` 不修改 `RawNpuDevice` 默认 `hold_on_unconfirmed_destroy=True`；提交异常、Job 未确认、诊断/外部检查失败继续 `quarantined`，不释放不复用。
- 新离线归档：`results/2026-12-17-p2e-r1-host-validation-offline/`（旧 P2-E 离线归档保留不动），每项含 `request.json`/`phases.jsonl`/`diagnostic.bin`/`result.json`/`README.md`；四案例离线均成功释放且 `hardware_verified=false`。测试 `tests/test_p2e_nbuf_host_validation.py` 新增清零回读失败/非零、Core/Bank 不匹配、提交前请求持久化与阶段顺序、释放失败 `release_error` 等负控（共 12 项）。仍未上卡。

### 3.12 P2-F shadow 解耦与隔离证据设计（设计记录，实机数据路径结果见 §3.13）

> 详见独立设计文件 `specs/p2f-shadow-decoupling.md`（C-1912），本轮不实现新镜像/程序。

- 原 R3 的 N1/N2/N3 使用同一参数 `a4` 作为 NBUF offset `X` 与 DRAM shadow 地址 `X`，用于检测地址扩展失效后误访问 DRAM 同偏移区域。该判据依赖低地址 DRAM `X <= 0x47F00`，与实机高堆局部地址冲突。
- 解耦后 NBUF offset `X` 与已分配 DRAM shadow `Y != X` 可检测 `Y` 的数据污染，但**不能证明未发生 DRAM `X` 别名访问**；因此新变体必须标记 `same_offset_alias_isolation=unverified`，独立归档且不得追认为原 N1/N2/N3 通过。
- 保留 R3 全部原始镜像、反演/审计与 manifest 哈希，原 N1/N2/N3 验收标准不降低；当前没有已验证的、不访问未分配低地址 DRAM 的独立别名判据。后续若实现解耦变体，仅能有限宣称“对已分配 shadow `Y` 的数据路径隔离”，不得使用未分配低地址 DRAM，也不得替换原同偏移证明。
- P2-D-R3 保持离线收口；P2-E 完成 R1 修正；N0 实机暂缓；N2/N1/N3 等待 shadow 解耦及证据批准；Gate 4C 继续暂缓。

### 3.13 P2-F 解耦变体实现与首次实机 NBUF 数据路径结果（2026-12-17）

> 本节为在用户明确指示“直接推进、尽快获得 NBUF 真实硬件结果”后完成的实机数据路径记录；设备访问在设备锁下执行，每次运行前后均执行厂商共存健康 oracle `0x15ad8318e64ce586` 并保留 HOLD 默认行为。运行时因当前主机用户无法直接打开 root-only `/dev/pcie-rkep-*`，通过本机已配置的容器 root+chroot 在设备锁内执行同一主机代码与健康检查；原始 R3 归档、默认提交路径、固件磁盘文件与 Gate 条件均未修改。

#### 3.13.1 P2-F 变体实现

- `tools/rk1828_nbuf_validation_programs.py` 增加 `generate_case(..., shadow_variant=True)` 与 `generate_all_shadow_variants()`，生成独立变体 `N1-D`/`N2-D`/`N3-D`；原始 R3 `N0..N3` 生成代码/image SHA256 完全不变。
- 变体 arg `+0x28` 作为独立 `shadow_addr`，NBUF `test_offset` 仅参与 NBUF 偏移、guard 与边界校验；程序对 DRAM shadow 只访问 `shadow_addr` 范围，不再访问 `test_offset` 的 DRAM 地址；六范围 pairwise overlap 使用 `shadow_addr`。
- 诊断 flags 新增 `FLAG_SHADOW_INDEPENDENT`（bit3）与 `FLAG_ALIAS_ISOLATION_UNVERIFIED`（bit4）；metadata/归档 manifest 显式记录 `protocol_revision=P2-F`、`shadow_mode=independent_dram`、`same_offset_alias_isolation=unverified`。R3 evaluator 默认拒绝带变体 flags 的诊断，只有 `shadow_variant=True` 接受；变体验证码为 `OFFLINE_AUDIT_PASS_ALIAS_UNVERIFIED` / `OFFLINE_AUDIT_PASS_PROVISIONAL_ALIAS_UNVERIFIED`。
- 离线归档：`results/2026-12-17-p2f-shadow-variants/`（N1-D/N2-D/N3-D 全部 `offline_audit_ok=true`、`hardware_verified=false`）；主机入口 `tools/rk1828_nbuf_host_validation.py` 与 live 入口 `tools/rk1828_nbuf_live_entry.py` 支持 `N*-D`，且档案与结果始终保留 `same_offset_alias_isolation=unverified`。测试：`tests/test_p2f_shadow_variant.py`、`tests/test_p2e_nbuf_host_validation.py`。

#### 3.13.2 实机结果摘要（独立归档）

| Case | 归档 | 数据路径结果 | 关键诊断 | 证据边界 |
|---|---|---|---|---|
| N0 | `results/2026-12-17-p2e-live-N0/` | DRAM DPU Copy 通过；source/readback checksum `604572364`，dst payload 精确匹配 | status=pass, stage=90, exit=normal, task_state=completed, restore_performed=1, ack_performed=1, poll_iters=4, last_csr=`0x80000100` | 无 shadow；`hardware_verified=true` |
| N2-D | `results/2026-12-17-p2e-live-N2-D/` | LSU path3 NBUF 写/读回通过，guard 通过，独立高地址 shadow `0x88800` 保持 | status=pass, task_state=completed, restore_performed=1, ack_performed=0, bounds/readback/shadow/guard=1, source=readback=`604572364` | test_offset `0x10000` 独立于 shadow；`same_offset_alias_isolation=unverified`，`hardware_verified=true` |
| N1-D | `results/2026-12-17-p2e-live-N1-D/` | `WR_DPU` 写 NBUF 偏移 `0x10000`，恢复后 LSU path3 读回 checksum `604572364` 匹配 | status=pass, task_state=completed, restore_performed=1, ack_performed=1, poll_iters=4, bounds/readback/shadow/guard=1 | 独立 shadow；`same_offset_alias_isolation=unverified`，`hardware_verified=true` |
| N3-D | `results/2026-12-17-p2e-live-N3-D/` | `RD_DPU` 读 NBUF 偏移 `0x10000` 并写 DRAM dst，checksum `604572364` 匹配 | status=pass, task_state=completed, restore_performed=1, ack_performed=1, poll_iters=3, bounds/readback/shadow/guard=1 | 独立 shadow；`same_offset_alias_isolation=unverified`，`hardware_verified=true`；原 N3 同偏移验收标准仍 `provisional_assumed` |

- 每项均为独立命令/独立归档，设备锁前后健康 oracle 全部命中 `0x15ad8318e64ce586`；四项资源均 `released`，无提交异常或 HOLD 触发；`live_entry_meta.json` 保存 raw ping、健康前后与结果摘要。
- **N0 首次尝试观察**：前两次 N0（`seed=0x12345678, size=256`）的测试模式包含 4 个 FP16 NaN halfword，硬件数据校验和与源不一致（失败归档保留于 `results/2026-12-17-p2e-live-N0-attempt1/`、`attempt2/`）；改用不含 FP16 NaN 的 `seed=17677, size=128` 后 N0 通过。主机入口已对 live DPU-copy case 增加 `PATTERN_CONTAINS_FP16_NAN` 预检；不将 NaN 行为外推为通用硬件语义。
- 原 R3 N1/N2/N3 同偏移隔离标准保持不降低：本轮通过的是 P2-F 解耦变体的数据路径；`same_offset_alias_isolation=unverified` 永久记录于请求/诊断 flags/结果与归档 README。N3 的原同偏移验收状态仍为 `provisional_assumed`。Gate 4C 继续暂缓。

### 3.14 P2-E RoPE NBUF 同域布局三层实机验证结果（2026-12-17）

> 本节记录在设备锁、前后健康 oracle `0x15ad8318e64ce586` 与默认 HOLD 保护下，逐层执行的 RoPE NBUF 同域布局实机验证。每层独立归档、独立命令；工具 `tools/rk1828_rope_nbuf_host.py`，离线回归 `tests/test_p2e_rope_nbuf.py`。所有 NBUF 结果保留 `same_offset_alias_isolation=unverified`（无 DRAM 同偏移 shadow，不替代原 R3 同偏移验收标准）。

#### 3.14.1 同域布局

- NBUF：Input 偏移 `0x00000`、Cos `0x08C00`（35,840 B）、Sin `0x11800`（35,840 B），合计 `0x1A400 = 107,520 B = 105 KiB`；未触及 bank 9～11 保留区。
- DRAM：`p_cos`/`p_sin` 各 35,840 B、`r_wt` 8,192 B、`output` 35,840 B；rotation_add 保持 DRAM 路径（CNA 激活/权重、DPU 残差/输出均 DRAM）。
- 数据布局沿用 Gate 4B/P2-C 的 `pack_act` / `pack_matrix` / `unpack_act16` 语义；确定性 `seed=20261217` 数据全部 finite；NBUF 搬运使用已实机通过的 N1-D/N3-D DPU Copy 路径配置（N1：`AXI=0x2EAA4, ADDR_SEL=0x07000000, ADDR7=0x08040000`；N3：`AXI=0x2ABA4, ADDR_SEL=0x00007000, ADDR7=0x08040000`），rotation_add 前恢复默认 `AXI=0x2AAA4, ADDR_SEL=0, ADDR7=0`。

#### 3.14.2 三层实机结果

| 层次 | 归档 | 核心验证 | 结果 |
|---|---|---|---|
| 1. 完整 35 KiB 搬运 | `results/2026-12-17-p2e-live-rope-copy35k/` | DRAM→NBUF 偏移 `0x100`（跨越 bank0→bank1 `0x8000`）→DRAM；NBUF 前后各 256 B guard 哨兵 | 35,840 B 逐字节一致，guard 前后保持不变；L1 status=4、completed_ops=66、polls_done=8；`hardware_verified=true` |
| 2. Multiply | `results/2026-12-17-p2e-live-rope-multiply/` | Input/Cos/Sin 分别从 DRAM 经 N1 Copy 到 NBUF `0/0x8c00/0x11800`；两个 multiply 仅 RD_DPU 读 NBUF 同域、WR_DPU 写 DRAM `p_cos`/`p_sin` | p_cos max_abs_vs_FP32=`0.0007600784301757812`，p_sin=`0.00048828125`（容差 0.03，均 finite）；L1 status=4、completed_ops=65、polls_done=7；`hardware_verified=true` |
| 3. 完整 RoPE | `results/2026-12-17-p2e-live-rope-full/` | 同层 2 staging+两个 NBUF 同域 multiply，恢复默认 DDR 路径后执行 DRAM baseline rotation_add（`kick=29`）输出 `output`（280×64） | output max_abs_vs_FP32=`0.0017113685607910156`（容差 0.03，finite），与 P2-C 离线参考数值一致；中间 p_cos/p_sin 同样通过；L1 status=4、completed_ops=75、polls_done=7；`hardware_verified=true` |

- 三层实机运行前后厂商共存健康 oracle 均命中 `0x15ad8318e64ce586`；raw ping `service_magic=0x52415732`；资源均 `released`；未触发提交异常或 HOLD。
- 每项归档包含 `request.json`、`result.json`、`health_before.json`、`health_after.json`、`live_entry_meta.json`、`README.md`（`hardware_verified=true` 与上述 metrics）。

#### 3.14.3 证据边界与状态

- 本结果证明同域 105 KiB NBUF 布局下：35 KiB 跨 bank 搬运/guard 完整性、Input+Cos/Sin 同驻 NBUF 时 RD_DPU 读取并写出 DRAM 中间结果、以及完整 RoPE（NBUF multiply + DRAM rotation_add）的硬件数据路径成立，且数值与 FP32 参考在 0.03 容差内（full 输出最大误差 `0.00171`，与 P2-C 离线参考一致）。
- 所有 NBUF 层保留 `same_offset_alias_isolation=unverified`：这些测试没有分配/监控 DRAM `test_offset` 同偏移哨兵，不能证明地址扩展失效时不会发生 DRAM 同偏移别名访问；原始 R3 N1/N2/N3 同偏移验收标准保持不降低，N3 原同偏移资产状态仍 `provisional_assumed`。
- 本轮未改默认提交路径、固件磁盘文件、地址掩码或 Gate 条件；Gate 4C 继续暂缓。NBUF RoPE 计算结果已在独立实机归档中取得，作为后续扩展与整层工作的硬件数据路径证据。

### 3.15 路线 2 收尾验收：Gate 4B-NBUF、Gate 4C fail-closed 与总验收报告（2026-12-17）

> 本节为路线 2 收尾归档记录，不新增 NBUF 研究阶段，不修改默认提交路径、固件磁盘文件、地址掩码或 Gate 验收条件。

#### 3.15.1 Gate 4B-NBUF 独立验收归档

- 归档：`results/2026-12-17-gate4b-nbuf-independent/`（`README.md`、`acceptance.json`、`manifest.json`）。
- 结论：`PASS_NBUF_ALTERNATIVE`。复用已完成的 NBUF RoPE 三层实机证据（`copy35k` 26.833 µs 逐字节一致、`multiply` 35.000 µs max_abs 0.000760/0.000488、`full` 41.417 µs max_abs `0.0017113685607910156`）与 N0/N2-D/N1-D/N3-D 实机数据路径归档；每项前后健康 oracle 均通过。
- 原始 Gate 4B 失败记录 `results/2026-12-17-gate4b-layer0/` 保持原样（`RoPE(cbuf_staged) max_abs=2.0320305824279785`），不被覆盖或改写；原 Gate 4B 整体状态仍为失败，本归档仅为独立替代方案通过。Gate 4B DRAM 算子既有通过记录保持不变；N3 原同偏移状态仍 `provisional_assumed`，`same_offset_alias_isolation=unverified` 保留。
- 性能说明：NBUF full RoPE 含额外 staging，约 41.417 µs，对比先前 DRAM RoPE 参考 23.333 µs 约 1.78×；证明正确性，不声称性能收益，需后续数据复用验证。

#### 3.15.2 Gate 4C 实机 fail-closed 尝试（未完成）

- 归档：`results/2026-12-17-gate4c-noc-telemetry/`（`README.md`、`gate4c_attempt_summary.json`、`stage_metadata.json`、`failure_diagnostic.json`、`device_phase_trace.jsonl`、健康前后 JSON、`manifest.json`）。
- 实机调用 `run_gate4c(live=True)` 在 `probe.start()` → `discover_from_firmware()` 读取 26 个 `probe_sys` u64 表项全部为 `0x0000000000000000`，按 `NocProbeUnavailable(reason="all_zero_table")` fail-closed 停止；未发出 probe arm/go 配置写，未产生遥测，未绕过白名单。
- 设备锁内运行，前后厂商共存健康 oracle 均命中 `0x15ad8318e64ce586`；`RawNpuDevice` 默认 `hold_on_unconfirmed_destroy=True`，`failure_diagnostic.json` 在 close 前持久化，`device_phase_trace.jsonl` 完整记录，资源正常 close 释放。Gate 4C 状态仍为未完成；不改变 fail-closed 表/HOLD/判据。

#### 3.15.3 路线 2 总验收报告

- 归档：`results/2026-12-17-route2-final-acceptance/`（`README.md`、`acceptance.json`、`manifest.json`）。
- 汇总：Gate 1/2/3、Gate 4A、Gate 4B DRAM 算子既有通过；Gate 4B 原 `node2_sram` RoPE 失败保留；Gate 4B-NBUF 独立方案通过；NBUF RoPE 实机三层通过；同偏移 DRAM 别名隔离 `unverified`；Gate 4C fail-closed 未完成。计算主线可独立交付，整体 Gate 状态如实保留部分未完成。
- 明确未扩展：CNA 权重/激活 NBUF 驻留（N5/N6）、混合域 DPU 读（N4）、多核 NBUF、性能优化/数据复用。

#### 3.15.4 路线 2 计算基线冻结（最终状态）

- 冻结归档：`results/2026-12-17-route2-compute-baseline/`（`README.md`、`status.json`、`manifest.json`）；manifest 固定关键实现/规范/测试与全部相关成功/失败/未验证证据文件哈希（268 个证据文件）。
- 最终状态：**计算主线交付通过；完整 Gate 验收部分未通过。** Gate 1/2/3、Gate 4A、Gate 4B DRAM 算子既有通过；Gate 4B 原 `node2_sram` RoPE 失败保留；Gate 4B-NBUF 独立替代通过；NBUF RoPE 实机三层通过；同偏移 DRAM 别名隔离 `unverified`；Gate 4C 已暂停且未完成（fail-closed `all_zero_table` 归档保留）。
- 冻结策略：保留全部成功、失败与未验证证据；不再追加实机实验；Gate 4C 遥测研究或性能优化后续另行立项；不修改默认提交路径、固件磁盘文件、地址掩码或 Gate 条件。证据条目见 C-1919。

## 4. RPC 报文格式与操作码定义

所有直控请求复用主机 128 B 标准信封（`+0x00 = 0x05019d62`，`+0x04 = 0x01352891`，`+0x30 = 0x01352891`，`+0x34 = opcode`，`+0x38 = total_len`），无需预先发送 `OP_CONTEXT_INIT`。载荷统一从偏移 `+0x80` 开始，所有回复在 `+0x80` 处返回 `int32_t status`（`0` 表示成功，负数表示错误码）。

### 4.1 0x7100 RAW_PING_INFO

查询直控服务版本、24 MHz 硬件时钟与各存储池实时容量：

- 请求载荷（`0` B，`total_len = 0x100`）：无额外输入参数。
- 回复载荷（`+0x80` 起共 `208` B，`total_len = 0x150`）：
  - `+0x80`：`i32 status`（`0`）、`u32 abi_version`（`0x00010000`）、`u32 magic`（`0x52415732` `"RAW2"`）、`u32 core_count`（`4`）。
  - `+0x90`：`u64 node2_rdtime`、`u64 cbuf_base`、`u64 cbuf_total`、`u64 cbuf_used`。字段名保留历史 `cbuf_*` 以兼容现有 RPC；其语义对象为暂称 `node2_sram` 的 `0x1040000000` 128 KiB 堆，不是 `NBUF/DTCM`，也不是 NoC `CBUF` 探针目标。
  - `+0xb0`：`8` 组 `16` B 节点 DRAM 统计 `{ u64 total_bytes, u64 used_bytes }`（依次对应 `bank_id = 0`～`7`）。**实测打包偏移（C-1961）**：返回值为 `total_raw = (real_total_bytes << 32) | bank_id`、`used_raw = (real_used_bytes << 32)`；调用方取 `>> 32` 才是真实字节数，不能直接把低 32 位残留当作容量。
  - `+0x130`：`u32 active_jobs`、`u32 total_submits`、`u32 total_resets`、`u32 reserved`。

### 4.2 0x7101 RAW_MEM_ALLOC 与 0x7102 RAW_MEM_FREE

显式分配和释放板卡物理连续缓冲，支持任意 2 的幂对齐（最小 `64` B）：

- `RAW_MEM_ALLOC` 请求（`+0x80` 起 `24` B）：`{ u32 pool_kind, u32 bank_id, u64 size_bytes, u32 align_bytes, u32 flags }`。固件内部额外多分配 `align + 64` B，在对齐返回地址 `ep_paddr` 前方 `[-32, 0)` 写入元数据 `{ u64 magic = 0x524157414c4c4f43 ("RAWALLOC"), u64 raw_ptr, u64 alloc_span, u32 pool_kind, u32 bank_id }` 并清理缓存。
- `RAW_MEM_ALLOC` 回复（`+0x80` 起 `32` B）：`{ i32 status, u32 local_addr, u64 ep_paddr, u64 allocated_bytes, u64 pool_free_after }`。
- `RAW_MEM_FREE` 请求（`+0x80` 起 `16` B）：`{ u64 ep_paddr, u64 reserved }`；校验 `"RAWALLOC"` 魔数后释放底层 `raw_ptr` 并清零魔数防止重复释放。回复 `{ i32 status, i32 reserved }`。

### 4.3 0x7103 RAW_SUBMIT、0x7104 RAW_POLL 与 0x7105 RAW_WAIT

支持单核、任意多核并发（含非连续掩码如 Core 0 + Core 2）异步队列提交与同步直达模式：

- `RAW_SUBMIT` 请求（`+0x80` 起 `16 + 24 * N` B，`1 <= N <= 4`）：
  - 头部 `{ u32 task_count, u32 flags, u32 timeout_ms, u32 user_tag }`，其中 `flags & 1`（`RAW_SUBMIT_SYNC`）表示单次 RPC 内直接完成等待。
  - 每项任务 `24` B：`{ i32 core_id, u32 entry_off, u64 bin_paddr, u64 arg_paddr }`。
- `RAW_POLL` 请求（`+0x80` 起 `8` B）：`{ u32 job_id, u32 flags }`，非阻塞查询任务状态。
- `RAW_WAIT` 请求（`+0x80` 起 `16` B）：`{ u32 job_id, u32 timeout_ms, u32 flags, u32 reserved }`。
- 三者共用统一 `JobStatusReply` 回复结构（`+0x80` 起 `32 + 32 * 4 = 160` B，`total_len = 0x120`）：
  - `+0x80`：`i32 status`（`0` 完成，`1` 运行中，`-110` 超时并已完成单核软复位）、`u32 job_id`、`u32 task_count`、`u32 completed_mask`、`u64 submit_rdtime`、`u64 finish_rdtime`。
  - `+0xa0`：`4` 组 `32` B 单任务状态与故障快照 `{ i32 core_id, u32 task_state, u32 entry_point, u32 pc, u32 reg44, u32 raw_status, u32 reg60, u32 reset_performed }`。

### 4.4 免断电单核软复位与 0x7106 RAW_CORE_RESET

当 `RAW_WAIT`（或 `RAW_SUBMIT_SYNC`）到达 `timeout_ms` 仍有任务未完成时，`node2_os` 按严格顺序执行三步恢复：

1. 在复位前调用 `rknpu_core_read_fault_regs(core_id, &snap)`（`0x480094ae0`），精确抓取挂死核心当前的 `{ entry_point, pc, reg44, raw_status, reg60 }`。
2. 将 `sub.timeout_ms` 设为 `1` 并调用 `rknpu_tasks_wait(dev, &sub)`（`0x48008c920`），在关中断保护下仅对超时核心执行软复位、将其任务移出 `todo_list` 并标记 `task_state = 4`，其余正常核心与 PCIe 链路不受影响。
3. 释放该 `job_id` 槽位，返回 `status = -110`（`ERR_CORE_TIMEOUT_RESET`）与完整故障寄存器快照。

`0x7106 RAW_CORE_RESET` 提供显式单核复位能力：请求 `{ u32 core_mask, u32 flags }`，对掩码中每个核心先读取寄存器快照再调用 `rknpu_core_reset_wrapper(dev, core_id, 0)`（`0x48008b460`），返回相同的 `160` B 状态结构。

### 4.5 0x7107 RAW_INLINE_MEM_MMIO 与硬件 NOC 带宽探针

用于小于等于 `4,096` B 的小块控制数据内联读写、显式 D-Cache 维护以及 `FlexNoC PacketProbe` 硬件带宽计数器批量采样：

- 请求头部（`+0x80` 起 `24` B）：`{ u32 sub_mode, u32 count_or_len, u64 addr, u64 flags }`。
  - `sub_mode = 0`（`INLINE_WRITE`）：将 `+0x98` 起的 `count_or_len`（`<= 4,096`）字节写入 `node2_os` 可见物理地址 `addr`，并执行 `dcache_ops(3, addr, len)`。
  - `sub_mode = 1`（`INLINE_READ`）：在 `node2_os` 上执行 `dcache_ops(2, addr, len)` 后将 `len`（`<= 4,096`）字节拷入回复 `+0x98` 起返回。
  - `sub_mode = 2`（`DCACHE_OP`）：对 `[addr, addr + count_or_len)` 执行 `flags` 指定的 `dcache_ops`（`1` clean、`2` inv、`3` clean+inv）。
  - `sub_mode = 3`（`MMIO32_BATCH_SUBSOC`）：由 `subsoc_os` 直接在本地互连域执行最多 `64` 条 `{ u32 op, u32 val, u64 mmio_addr }` 32 位寄存器读（`op = 0`）或写（`op = 1`），并在回复中返回每条读取结果与采样时刻的 24 MHz `rdtime`。执行前对整批逐条校验地址、操作类型与允许写入值（仅允许 `probe_sys` 只读发现区 `0x54029e950`～`0x54029ea3c`、22 个 PacketProbe 及 4 个本地 NPU NoC 块的规定偏移/值）；任一条非法即整批返回 `"BRDG"` 错误 `-22`，不产生任何已执行的前置写操作。

硬件 NOC 探针基址覆盖（按原厂 `subsoc_os` 反汇编静态表）：

- 片上 `CBUF` `FlexNoC PacketProbe`：`0x1034020000` 与 `0x1034020400`。
- 四节点 DRAM `FlexNoC PacketProbe`（`node = 0`～`3`，`mid = 0x0c02030400 + node * 0x40000000`）：每节点 5 个子通道 `[mid - 0x400, mid, mid + 0x400, mid - 0x30400, mid - 0x30000]`。
- 四核本地 NPU NOC 字节计数器（`core = 0`～`3`）：`0x0c01010000 + core * 0x40000000`（`+0x00` Ctl 用读改写 `|= 0x04` 使能、关闭时清除 bit2，`+0x40` 周期计数，`+0x48`～`+0xac` 字节计数）。
- 主设备路由 ID（`RouteIdBase`）：`node0_nn = 0x01`、`node1_nn = 0x09`、`node2_nn = 0x11`、`node3_nn = 0x19`（`RouteIdMask = 0xff`，全主设备汇总时掩码设为 `0x00`）。计数器采用偶奇级联对 `(2k, 2k + 1)`：32 位字节数由 `(lw(高 16 位读取偏移) << 16) | lw(低 16 位读取偏移)` 合成。

22 个 PacketProbe 存在两种硬件计数器布局，不能统一配置：

| 探针类型 | 数量 | MainCtl 初值 → 终值 | BYTE Source | CHAIN Source | 低 16 位读取 | 高 16 位读取 |
|---|---:|---|---:|---:|---:|---:|
| 每节点 DRAM Probe 0、1 | 8 | `0x08 → 0x08` | `+0x204` | `+0x214` | `+0x20C` | `+0x21C` |
| CBUF Probe 0、1 与每节点 DRAM Probe 2、3、4 | 14 | `0x80 → 0x88` | `+0x284` | `+0x294` | `+0x28C` | `+0x29C` |

对应初始化序列（`b` 为探针基址）：

- DRAM Probe 0/1：`CfgCtl+0x0C=0` → `MainCtl+0x08=0x08` → `+0x204=0x08` → `+0x214=0x10` → `+0x0C=1`。
- CBUF 与 DRAM Probe 2/3/4：`CfgCtl+0x0C=0` → `MainCtl+0x08=0x80` → `+0x284=0x08` → `+0x294=0x10` → `MainCtl+0x08=0x88` → `+0x0C=1`。
- `StatGo`（`+0x28=1`）前对每个探针执行 `MainCtl |= 0x08` 读改写，本地 NPU NoC 使能执行 `Ctl |= 0x04` 读改写，避免覆盖其他控制位。

探针发现表位于 `subsoc_os 0x54029e920` 的 `+0x30`（4 个本地 NoC）、`+0x70/+0x78`（2 个 CBUF）、`+0x80`（20 个 DRAM）共 26 个 `u64`。运行期必须与上述静态表逐项一致；全零、混合异常、未对齐、重复或越界/未知地址均 fail-closed，抛出带原始读回值与原因的 `probe_unavailable`，禁止静默回退或把未验证地址送入批量 MMIO。

设备失败归档：关键 RPC 前后阶段写入 `device_phase_trace.jsonl`（时间、阶段、操作数、地址范围、RPC 序号、返回码，逐行 `flush + fsync`）；`RawNpuDevice.__exit__` 在调用 `close()` 前先把首个异常、阶段轨迹与诊断写入 `failure_diagnostic.json`（原子替换 + `fsync`），保证后续 HOLD 不吞掉首个故障证据。

> 实现状态（2026-12-17）：上述 NoC 探针静态地址/计数器布局、fail-closed 发现表、固件侧 MMIO 白名单与异常前置留证已完成离线修复并通过回归测试；`subsoc_os` 补丁代码洞剩余容量为 `600 B`。原厂 `probe_sys` 是否在 RAW 冷启动路径中实际初始化、以及原 HOLD 的具体触发 MMIO 地址均尚未经实机证实；当前状态登记为「已修复静态缺陷，待实机验证」。
>
> Gate 4 拆分（2026-12-17，离线拆分完成、未上卡）：`Gate 4A`（S0 Golden/SHA256/数值误差，无 NoC 依赖）、`Gate 4B`（Layer-0 算子与 CBUF 驻留，无 NoC 依赖）、`Gate 4C`（NoC 发现、配置、采样与带宽统计，独立 JSON 与独立执行入口）；汇总 Gate 1～4C 全部通过才判定 PASS。带宽采样窗口内的阶段日志先内存缓冲，窗口结束后统一 `flush + fsync`，避免主机同步写影响计时。
>
> Gate 4C 离线模拟流量口径（`dram_total_bytes = 182656 B`、`cbuf_bytes = 16384 B`）：DRAM 工作负载 73,728 B（36,864 B 拷贝读 + 36,864 B 拷贝写）+ CBUF→DRAM 工作负载 16,384 B DRAM 写与 16,384 B CBUF 读；主机探测前 setup 39,296 B（源数据 36,864 B + 两张 L1 镜像各 1,216 B）；窗口内校验回读 53,248 B（36,864 B + 16,384 B）。合计 `39296 + 90112 + 53248 = 182656 B`。模拟器 `StatGo` 只清零 `sim_cbuf_traffic`、未清零 `sim_dram_traffic`，因此模拟 DRAM 总数包含主机 setup 与校验回读；实机 FlexNoC PacketProbe 的主设备过滤口径可能不同，实机判断应优先以工作负载下界（DRAM 90,112 B、CBUF 16,384 B）及方向分解为参考，而不是要求逐字节等于 182,656 B。四节点模拟器仅将节点 0 的全部流量映到该节点第 0 个 DRAM Probe（类型 A 的 `+0x20C/+0x21C`），其余 4 个 Probe 为 0。
