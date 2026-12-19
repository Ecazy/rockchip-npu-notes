<!-- claims-header -->

# WO-3b T0 断电后健康检查、T3 稳态归因实测与 T4 冷启动单变量预注册

日期：2026-12-16。范围：第 1 次整机断电后的 T0 厂商 oracle 健康检查（`t0-post-health`）、同一稳态 boot 上的 T3 `Completer Abort`（CA）只读归因探针（`t3-1`），以及按工作单第 4 节 T4 第一分支预注册的冷启动单变量实验（`p2_runner_v9.py`）。结论登记见 `CLAIMS.md` 的 `C-1864`（关联前序记录 `C-1861`～`C-1863`）。

## 1. 第 1 次整机断电与 T0 跑后健康检查数据

- **整机断电与上电时间**：`last -x` 记录 `2026-12-16 08:37`～`08:39` 整机断电停机，新冷启动 `uptime -s` 为 `2026-12-16 08:39:21`。（补充记录：在此之前，共享用户 `yanghuan` 曾于 `02:10:14` 执行过一次 `systemd-reboot` 热重启并在 `02:13:57`～`05:23:22` 使用过卡；`08:37` 整机断电前已核实 `yanghuan` 0 进程、设备锁空闲。）
- **内核与服务状态**：`08:39:33` `pcie-rkep` 正常枚举为 `gen2x1`，无 PCIe AER 或链路异常，`rknn3.service` 处于 `active`。
- **T0 跑后厂商健康门禁（`t0-post-health/result.json`）**：在 `tools/rk1828_device_lock.py` 持锁下以新进程运行 `rknn3_model_test`，`exit_code = 0`，耗时 `1.168 s`，baseline checksum 命中 `0x15ad8318e64ce586`，锁释放后状态为 `free`。该次运行同时在当前 boot 上建立了厂商稳态会话（`rknn3_transfer_proxy_e8b2b4e1` 进程 `1908` 持有 19 段 `pcie-rkep` 映射）。

## 2. T3 稳态无断电归因探针实测结果（`t3-1`）

在同一稳态 boot 上，经 `rk1828_device_lock.py` 持锁运行 `scripts_wo3b/probe_t3_ca.py`（`BAR0`、`BAR2`、`BAR4` 全程 `mmap.PROT_READ` 只读映射；不调 `REQVID`、不分配缓冲、不写任何 BAR 或配置空间、不发 `RAISE_IRQ_USER`；`err_event` 仅以 8 次 4 字节对齐 `c_uint32` 读取，每步动作后静置 `0.6 s`）：

| 步骤 | 探针动作 | 耗时 | `err_event[0x19]`（CA）前 → 后（增量） | `err_event[0x1b]`（轮询计数）前 → 后（增量） | `BAR4 0x2000` 首 `64 B` 中 `0xff` 字节数与整页 SHA256 |
|---|---|---:|---|---|---|
| 步骤 1 | 空闲基线静置 `10.0 s` | `10,000.44 ms` | `0 → 0`（**`+0`**） | `0 → 0`（`+0`） | 未读 `BAR4` |
| 步骤 2 | 运行 D2/D4 同款 `read_snapshot_helper` 1 次（无 `RAISE`） | `720.15 ms`（含 `119.97 ms` 读取 + `0.6 s` 静置） | `0 → 2`（**`+2`**） | `0 → 5`（`+5`） | **`64 / 64`** 全 `0xff`（`+0x2104 = 0xc0000000`） |
| 步骤 3 | 读取 sysfs `config`（`4,096 B`）1 次 | `601.66 ms` | `2 → 2`（**`+0`**） | `11 → 17`（`+6`） | 未读 `BAR4`（`0xe10 = 0x0`、`0xe20 = 0x0`） |
| 步骤 4a | Python 切片读 `BAR2 [0x40000, 0x58000)`（`98,304 B`） | `702.76 ms` | `2 → 2`（**`+0`**） | `23 → 30`（`+7`） | 未读 `BAR4` |
| 步骤 4b | **4 字节 `c_uint32` 对齐读** `BAR4 0x2000` 页（`1,024` 次） | `601.72 ms` | `2 → 2`（**`+0`**） | `36 → 42`（`+6`） | **`2 / 64`**（仅 `+0x10..0x11 = 0xffff`），SHA256 `053178aa⋯⋯`，**与 D1 `d1-2` 逐字节全等** |
| 步骤 4c | **Python 切片宽读** `bytes(bar4[0x2000:0x3000])` | `604.15 ms` | `2 → 4`（**`+2`**） | `48 → 54`（`+6`） | **`64 / 64`** 全 `0xff`，SHA256 `1ee1eca1⋯⋯`，**与 D2 `d2-1` 逐字节全等** |
| 步骤 5 | 关闭探针 `fd` 后新进程跑厂商 oracle 健康检查 | `1,118.00 ms` | — | — | `exit_code = 0`，checksum `0x15ad8318e64ce586`，`ok = true` |

### 2.1 对照预注册准则的实测判定

1. **精确命中 T3 预注册分支 A（`branch_a_artifact_confirmed = true`）**：步骤 1、3、4a、4b 的 `delta_0x19` 全为 `0`，唯独包含 `BAR4` Python 切片宽读的步骤 2 与步骤 4c 各自精确产生 `delta_0x19 = +2`，且步骤 4b（4 字节对齐读）与步骤 4c（AVX `32 B` 宽读）在无 `RAISE` 稳态下分别逐字节复现了 D1（`053178aa⋯⋯`）与 D2/D4（`1ee1eca1⋯⋯`）的 `bar4_0x2000` 快照文件。
2. **`writer B` 触发门限同步验证**：步骤 1 空闲 `10 s` 期间 `CA == 0`，固件 `0x10040`（`reader`）返回 `0`，`0xd4c4` 不跳入 `0xd594`（`writer B`），故 `err_event[0x1b]` 保持 `0`（与 D1 三时点全 `0` 一致）；一旦步骤 2 产生首次 CA（`CA = 2`），`reader` 返回非零，此后每个 `0.6 s` 静置窗口内 `err_event[0x1b]` 稳定递增 `5`～`7` 次（约 `100 ms` 一次），排除了“步骤 3、4a、4b 未写回导致假阴性”的可能。
3. **结论归档**：`err_event[0x19]`（Completer Abort）已由硬件实测确认为 D2/D4 快照对 `BAR4` 宽读造成的观测伪影，排除其作为 `NO_CREATE_ACK` 原因的可能（见 `C-1864`）。

## 3. T4 冷启动单变量实验预注册（`p2_runner_v9.py`）

结合 T1 离线定位（`C-1863`）与 T3 硬件排除伪影（`C-1864`），按工作单第 4 节 T4 第一条与第四条规则预注册冷启动单变量实验 `t4-1`：

1. **前置健康门与冷启动要求**：当前 boot 的 T3 步骤 5 跑后健康检查（`t3-1/health-post.log`，`0x15ad8318e64ce586`）作为下一次冷启动的前置健康门。申请第 2 次整机断电，在新冷启动上确保 `rknn3_transfer_proxy` 尚未建立 `pcie-rkep` 映射（`proxy_pcie_maps_before == 0`），由 `p2_runner_v9.py` 作为首个客户端运行。
2. **相对 `p2_runner_v8.py`（`d4-3`）的唯一协议变量**：
   - 保持 `RAISE` 之前的全部 `ioctl` 与 `BAR0` 读写序列（4,145 个逻辑写、14 块连续 DMA 缓冲分配与环表发布）不变；
   - 在每次主机控制消息写完 `BAR0 + 0x5a40c = 1` 后、调用 `ioctl(fd, PCIE_EP_RAISE_IRQ_USER, &0)` 前，补入厂商 `0x45766a` 同款配置空间握手 `set_data_elbi_irq_by_virtual_id(fd, vid = 1)`：经字符设备 `fd` 的 `lseek + read/write`（对应驱动 `pcie_rkep_read/write`）先自旋等待 PCIe 配置空间 `0xe10 == 0`，写入 `1` 并回读确认 `0xe10 == 1`，再读取配置空间 `0xe20` 确认第 1 位为 `0` 后写入 `cur | 0x2`（对驱动未实现 `.fsync` 返回的 `EINVAL` 与厂商 C 代码一致忽略）；覆盖首条 `type = 1`（`task_create`）及收到 ACK 后的第二条 `type = 3`（通道参数配置）。
3. **移除观测扰动**：删除 fork 宽读快照子进程，且不挂 `gdb` 页陷阱；仅在等待结束后用 T3 已验证零扰动的 4 字节对齐 `c_uint32` 读取 `err_event` 与端点表字段。
4. **预注册判读与 T5 衔接**：
   - **正分支（出现 `BAR0 + 0x5a001 == 1`）**：确认缺失配置空间 `0xe10 + 0xe20` 握手是此前 7 次 `NO_CREATE_ACK` 的根因；同一进程当场衔接 **T5（恢复 P2）**，清零 `0x5a001`、发送 `type = 3` 消息并确认 `0x5a40c` 与 `0xe20` 清零，随后使用卡侧填回的 `send0_ep`（核对 `0x5409daac0`）发送全部 38 笔 DMA 传输、收集 23 个回包，校验 **G1**（回包 `session == 0`、`msg_id == gi`、`body_index == gi + 1`）与 **G2**（`group_19[0x200:0x600]` 与量化参考逐字节相等且自定义 FNV-1a64 等于 `0x15ad8318e64ce586`），落盘 `fsync` 后按硬性规则第 2 条进入 **HOLD** 直至下次整机断电。
   - **负分支（`3.0 s` 内仍未出现 `0x5a001 == 1`）**：记录 `post_create_config_check`（`0xe10`、`0xe20`、`0x5a40c` 是否被固件清零）与 `err_event`，区分“固件已消费 `0xe20` 但 `task_create` 失败”与“固件仍未扫描到 `0xe20`”，进入 HOLD 后汇报并决定第 2 次冷启动预算用途。

## 4. `t4-1` 工具常量笔误记录与 `p2_runner_v9b.py` 修正（追加记录）

- **`t4-1` 现象（`2026-12-16 08:50:41` 冷启动）**：`p2_runner_v9.py` 在完成 `GETVER`、`REQVID = 1` 与 `BAR0 + 0x5a000` 页头初始化后，首次调用 `ALLOC` 即报 `RuntimeError('ALLOC returned dma_addr=0')`；此时尚未分配任何连续 DMA 缓冲，也**尚未到达 `set_data_elbi_irq_by_virtual_id` 或 `RAISE_IRQ_USER`**。因 `w32(0x58300, 0x30301)` 已置 `armed = True`，进程严格遵守硬性规则第 2 条进入 HOLD（容器 `wo3b-t4-t4-1` 保持存活并持有 `/tmp/rk1828-device.lock`，未做任何 `kill` 或解锁操作）。
- **工具缺陷根因**：手写 `p2_runner_v9.py` 时将 `rk-pcie-ep.h` 中 `ALLOC`（十进制 `48` = `0x30`）与 `SETCONT`（十进制 `50` = `0x32`）误写为 `0x22` 与 `0x24`，导致内核 `pcie_rkep_ioctl` 未命中分配分支。该次失败属于预 `RAISE` 工具缺陷，不构成对 `0xe10 + 0xe20` 协议假设的正向或反向判定（见 `C-1865`）。
- **修正与离线自检（`p2_runner_v9b.py`）**：直接由 `scripts_wo3a/p2_runner_v8.py` 派生 `scripts_wo3b/p2_runner_v9b.py`，经 `diff -u` 逐行核对仅改动单变量握手与移除宽读快照，离线自检断言全部 8 个 `ioctl` 十六进制常量与 `cold-2/gdb_ioctl.jsonl` 完全一致（含 `ALLOC = 0xc0105030`、`SETCONT = 0x40105032`）。申请第 3 次整机断电释放 `t4-1` HOLD 并运行 `t4-2`。
