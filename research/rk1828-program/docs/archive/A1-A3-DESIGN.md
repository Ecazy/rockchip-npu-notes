# A1 / A3 解决方案与最小设备实验方案

状态（2026-11-23 复审后收紧）：
**A1 = 引用保留原语已验证，受控持有协议未完成**（`--run` 已关闭）；
**A3 = 所选 DMA 通道的采样观察，不是 task-bound 排空证据，不授权回收**。
本文件同时是 reviewer 要求的"具体实验方案"——在执行任何设备命令前需要你逐条批准。

产物：`tools/rkep_hold.py`（A1）、`tools/rkep_dma_state.py`（A3）、
`tests/test_a1_a3.py`（23 项离线测试，全部通过）。

---

## 1. A1：为什么原来"做不到"，现在怎么解决

### 1.1 危险点的准确位置

不是"终止子进程很危险"这种笼统说法。真正的一行在驱动里
（`/usr/src/pcie-rkep-3.3.1/pcie-rkep.c`，DKMS 3.3.1，`pcie_rkep_release()`）：

```c
static int pcie_rkep_release(struct inode *inode, struct file *file)
{
        ...
        list_for_each_entry_safe(buffer_req, tmp, &pcie_file->cont_buffer_list, ...) {
                dma_free_coherent(&pcie_rkep->pdev->dev, buffer_req->size,
                                  buffer_req->vir_addr, buffer_req->dma_addr);
                list_del(&buffer_req->cont_buffer_list);
                kfree(buffer_req);
        }
```

**没有**设备侧停止、**没有**等待、**没有**任何静止检查。所以"进程退出/崩溃/被杀"
与"把仍在 DMA 目标里的内存还给分配器"是同一件事。

### 1.2 关键事实：`->release` 只在 `f_count` 归零时被调用

这是 Linux VFS 的语义，不是我们的推断。因此只要有**第二个引用**存在，
`pcie_rkep_release()` 就不会运行 —— 无论探针进程怎么死。

```text
holder   --open(device)-->  fd H                        (holder 自己的引用)
probe    --SCM_RIGHTS-->    fd P                        (dup，持同一 file 对象)
probe 被 SIGKILL  -->  P 的引用消失，f_count = 1  -->  release() 不执行
holder 显式 close(H) --> f_count = 0 --> release() 执行 --> dma_free_coherent()
```

这就是 A1 需要的"受控资源持有者"：**把资源生命周期从探针进程里拿出来，交给一个
不会因为探针出错而关闭 fd 的进程**。它把"崩溃边界"从无法控制的探针
（自带 `rknn3_destroy`、会 `exit()`）转移到一个我们自己写、且**故意不退出**的 holder。

### 1.3 释放闸门（fail-closed）

`rkep_hold.decide()` 是纯函数，只有**全部**条件为真是才允许 `close()`：

| 条件 | 不满足时 |
|---|---|
| 有人显式请求释放 | 默认不放 |
| 探针进程**正常退出**（`rc == 0`） | 非零/被信号杀掉 → 不放（它可能写了完成标记后崩了，标记不可信） |
| 有 task-bound 完成证据（completion token） | `None`/`False` → 不放 |
| A3 谓词为**真**（见 §2） | `None`/`False` → 不放 |
| DMA 错误/中断状态位全清 | 有置位 → 不放 |

任何一条拿不到 → `HOLD`，并且 holder **驻留不退出**。
`SIGTERM`/`SIGINT`/`SIGHUP` 被捕获并记为"拒绝"——防止 `systemctl stop`
或误发的 `kill` 变成一次释放。

### 1.4 仍然存在的三个洞（如实列出）

| 洞 | 说明 | 缓解 |
|---|---|---|
| `SIGKILL` | 不可捕获。杀 holder 就是执行释放 | 文档+拒绝信息明示；只有人能做，且需知情 |
| `unbind` / 驱动卸载 | `pcie_rkep_remove()` 会走另一条拆除路径 | holder 存在期间禁止 unbind；`reset-drill.sh` 已封存 |
| `PCIE_EP_CONTINUOUS_BUFFER_FREE` ioctl | 显式释放单个缓冲区 | holder 不调用；探针拿到的 fd 有同样权限（**未消除**，见 §4 风险） |

第三条是真实的残余风险：SCM_RIGHTS 传的是同一个 file 对象，
探针仍能自己调 `CONTINUOUS_BUFFER_FREE`。这一点无法在用户态消除，
只能靠"探针是我们自己写的、不含该 ioctl"来保证——属于**代码审查级**而非**内核级**保证。

### 1.5 已验证到什么程度

- **机制层（已完成，离线）**：`rkep_hold.py --selftest` 用普通文件演示
  "子进程被 SIGKILL 后，holder 的引用仍在且仍可读"——`PASS`。
  这验证的是 `f_count` 语义在真实内核上的行为，与设备无关。
- **驱动层（已完成，静态）**：`pcie_rkep_release()` 是本文件唯一调用
  `dma_free_coherent()` 的每文件路径（另两处在 ioctl FREE 与 `remove`）。
- **设备层（未做）**：需要在真机上确认"holder 持 fd 时杀掉探针，`/proc/<holder>/fd`
  仍指向设备、且 `/dev/pcie-rkep-*` 未被释放"。

---

## 2. A3：DMA 静止从"无法回答"变成"可读的硬件谓词"

### 2.1 关键发现：厂商驱动自己就有一个硬件级完成判据

`pcie_rkep_get_dma_status()`（同一个 `pcie-rkep.c`）：

```c
ctrl1 = pcie_rkep_readl_dbi(pcie_rkep, ctr_off + PCIE_DMA_WR_CTRL_LO);
left  = pcie_rkep_readl_dbi(pcie_rkep, ctr_off + PCIE_DMA_WR_XFERSIZE);
if (PCIE_DMA_IS_STOP(ctrl1) && left == 0)
        ret = 1;                      /* 这次传输完成了 */
```

其中 `PCIE_DMA_IS_STOP(ctrl1) = ((ctrl1 & 0x60) == 0x60)`，
`ctr_off = chn * 0x200`，`PCIE_DMA_CHANEL_MAX_NUM = 2`。

**这正是 A1 危险点所需要的那个谓词**：`dma_free_coherent()` 之所以危险，是因为
某个 DW DMA 通道可能仍有描述符指向那块主机内存。通道"已停止且剩余字节为 0"
就是"没有描述符还在跑"的硬件陈述，不是间接指标。

### 2.2 为什么用户态能读

`pcie_rkep_readl_dbi()` 实际是 `readl(pcie_rkep->bar4 + reg)`；
而 BAR4 可以通过 `PCIE_EP_SET_MMAP_RESOURCE` + `mmap` 暴露给用户态
（`pcie_rkep_mmap` 的 `PCIE_EP_MMAP_RESOURCE_BAR4` 分支）。
所以**同一个谓词可以在用户态、只读地求值**，不需要任何写操作。

寄存器偏移（`chn ∈ {0,1}`，通道基址 `chn*0x200`）：

| 寄存器 | chn0 | chn1 | 含义 |
|---|---|---|---|
| WR ctrl_lo | `0x200` | `0x400` | bit5&6 全 1 = 已停止 |
| WR xfersize | `0x208` | `0x408` | 剩余字节 |
| RD ctrl_lo | `0x300` | `0x500` | 同上 |
| RD xfersize | `0x308` | `0x508` | 同上 |
| WR int_status / mask | `0x4c` / `0x54` | — | 完成/abort 位 |
| RD int_status / mask | `0xa0` / `0xa8` | — | 同上 |
| WR err / RD err_lo / err_hi | `0x5c` / `0xb8` / `0xbc` | — | 错误 |

判据（`rkep_dma_state.decode()`）：

```text
dma_quiescent = 所有通道 × {WR,RD} 都满足 IS_STOP(ctrl_lo) ∧ xfersize == 0
                且 (int_status & int_mask) == 0 且 err 状态为 0
缺失任何寄存器 → unknown（绝不返回 True）
```

再加一条**持续性**要求（`stability()`）：单帧空闲不算证据，要在一段时间窗内
连续采样、寄存器逐帧完全一致才算。

### 2.3 这个谓词证明什么、不证明什么

| 结论 | 是否支持 |
|---|---|
| **主机↔设备 DW DMA 引擎没有在飞/待发传输** | **是**（这是谓词的定义） |
| 因此那批 `dma_free_coherent` 目标内存不再被 DW 引擎引用 | **是**，前提是流量确实走这些引擎 |
| 设备/NPU 内部向自身 DDR 的 DMA | **否** |
| 一个"没跑完"的任务在设备侧仍在工作 | **否**——引擎可以空闲而 NPU 仍在算 |

最后一条是必须写死的边界：**空闲的 DMA 引擎 ≠ 设备静止**。
所以本方案里 A3 只用于"**已完成任务**的资源回收"，
不用于"挂起任务可以回收"。

### 2.4 一个可证伪的预测（这是判据有效性的检验）

如果厂商的数据通路真的走这两个 DW 通道，那么在一段**已知正在传输**的时间窗内
（跑基线时的权重/输入/输出搬运），`ctrl_lo` 必须出现非空闲，或 `xfersize` 非 0。

- 若观察到 → 谓词覆盖真实流量，A3 对该流量类成立；
- 若始终观察不到 → 传输走的是设备侧引擎，**本谓词不覆盖**，A3 仍未解决。

这个检验是 A3 从"设计"变成"证据"的唯一一步，且只需**只读采样**。

---

## 3. 最小设备实验方案（已获批准，一条命令跑完）

一键入口：`scripts/a1-a3-verify.sh`（需要 root，因为 `/dev/pcie-rkep-*` 是 `crw------- root root`）。
它按 E1→E2→E3 顺序执行，**每步失败即停**，最后写出带 sha256 的 `manifest.json`。

```sh
sudo bash research/rk1828-program/scripts/a1-a3-verify.sh
# 产物：research/rk1828-program/results/<日期>-a1-a3/manifest.json
```

脚本的硬约束：不用外部 `timeout` 杀进程、不写任何设备寄存器、不发
`PCIE_EP_DMA_XFER_BLOCK`、不 unbind/reset、不重刷固件、不重启服务。

离线已验证的部分：`bash -n` 语法通过；非 root 时以 rc=2 拒绝；E3 的"非空闲样本计数"
判定与 manifest 生成用合成数据跑通。

### 三级细节

分三级，风险递增。**任何一级都不写设备寄存器、不写 sysfs、不发 ioctl 改变设备状态。**

### E1 — A1 生命周期确认（仅 open/hold/close）

```sh
python3 tools/rkep_hold.py --run --approval "..."   # 打开设备 fd 并持有
# 另开终端：kill -9 <probe child>
ls -l /proc/<holder_pid>/fd/            # 期望仍指向 /dev/pcie-rkep-0000:02:00.0
```

- 涉及的设备动作：`open()`（驱动里只有 `kzalloc`，不碰硬件）+ `close()`。
- 判据：子进程被杀后 holder 的 fd 仍在 → A1 机制在真机上成立。
- 若失败：`/proc/<holder>/fd` 消失（说明引用未共享），A1 退回设计阶段。

### E2 — A3 谓词可读性（只读 MMIO）

```sh
python3 tools/rkep_dma_state.py --read --samples 3 --interval 1 \
    --approval "..." --json results/<date>-a3/idle.json
```

- 涉及的设备动作：`ioctl(SET_MMAP_RESOURCE, BAR4)` + `mmap(PROT_READ)` + 读 15 个 32 位寄存器 + `close()`。
- 判据：能读出非全零/非全 F 的合理值，且 3 帧一致 → 谓词可在用户态求值。
- 若读回全 `0xffffffff`（BAR 未映射）或全 0 → 该路径不可用，A3 退回。

### E3 — A3 覆盖性检验（跑一次已知良好的基线，同时只读采样）

```sh
# 终端 1：10 Hz 采样 BAR4
python3 tools/rkep_dma_state.py --read --samples 60 --interval 0.1 --approval "..." --json .../during.json &
# 终端 2：跑冻结基线（已知良好路径，此前多次执行）
```

- 判据：采样窗内**必须**出现非空闲（`stopped=False` 或 `bytes_left≠0`）。
  否则 §2.4 的预测被否证，A3 不成立。
- 附带判据：基线 checksum 仍为 `0x15ad8318e64ce586`。

### 不做的事

- 不写任何 DMA 控制寄存器（`CTRL_OFF`/`WR_CTRL_LO` 等一律只读）；
- 不发 `PCIE_EP_DMA_XFER_BLOCK`；
- 不做 `q_trigger` 故意挂起；
- 不做 unbind/reset；
- 不重刷固件。

---

## 4. 批准后 A1/A3 的状态会变成什么

| 项 | 现在 | E1–E3 通过后（**修订：不足**） |
|---|---|---|
| A1 | 仅 fd 引用保留**原语**已验证（离线 + E1 真机） | **仍不满足**——E1–E3 只证明"多一个引用能阻止 `release`"。受控持有者所需的资源分配、真实探针交接、完成协议、非退出式 HOLD **一项都没实现**（`--run` 已关闭）。它是设计目标，不是已具备的能力 |
| A3 | 谓词已实现；覆盖性未检验 | **仍不满足**——通过 E1–E3 只证明"能观测到忙闲"，不产生任何任务/资源绑定。要成为许可，必须另行完成 §7 末尾列出的证明义务 |
| 挂起任务能否回收 | 否 | **仍然否**——A3 不外推到未完成任务 |
| C 是否开放 | 否 | 仍**不**自动开放：还需要"挂起后的处置路径"这一独立问题 |

**诚实的结论预期**：本方案能解决"正常完成/正常失败的任务"的资源生命周期与静止确认；
它**不能**解决"设备卡死"时的回收——那需要单独的复位域验证，
而且复位域至今未知（见 `RESET-PATH-STATIC-REVIEW.md` §7）。

---

## 5. 残余风险

1. 探针仍可调用 `CONTINUOUS_BUFFER_FREE`（同一 file 对象），这是代码级而非内核级保证；
2. `SIGKILL` 掉 holder 即等于执行释放；
3. A3 谓词不覆盖设备内部 DMA，不能从"引擎空闲"推出"设备静止"；
4. BAR4 映射与驱动共用同一 BAR，只读访问预期无害，但**没有任何厂商文档**
   声明用户态 mmap BAR4 是受支持用法；
5. E3 会跑一次基线——这是已知良好路径，但仍是一次设备执行。


---

## 6. 真机实测结果（2026-11-23 11:27，用户终端执行）

产物：`results/2026-11-23-a1-a3/`。

### E1 — **PASS**（A1 机制在真机成立）

```json
{"child_saw": "/dev/pcie-rkep-0000:02:00.0",
 "child_exit": -9,
 "holder_fd_after": "/dev/pcie-rkep-0000:02:00.0",
 "holder_fd_survived": true,
 "child_fd_gone": true,
 "verdict": "PASS"}
```

子进程被 SIGKILL 后，holder 的引用仍在。`pcie_rkep_release()` 没有被调用。

### E2 — 能读，但**读到的窗口是冻结的**

15 个寄存器全部读出且解码成功。但 3 帧逐位相同，且：

```text
0x054 = 0x00030003   (WR_INT_MASK, 常量)
0x0a8 = 0x00030003   (RD_INT_MASK, 常量)
0x200 = 0x04000068   (chn0 wr ctrl_lo —— 停)
0x300 = 0x00000000   (chn0 rd ctrl_lo —— 0)
0x400 = 0x00000000   (chn1 wr ctrl_lo —— 0)
0x500 = 0x04000068   (chn1 rd ctrl_lo —— 停)
其余 err/int_status 全 0
```

对角线形状（chn0-wr 与 chn1-rd 非零，chn0-rd 与 chn1-wr 恰为 0）不像一个真实 DMA 通道阵列。

### E3 — 预测**被否证**

判据（事先写死）：跑基线期间采样，若通道从未出现忙，则谓词不覆盖真实流量。
实测：**60 帧全部 15 个寄存器逐位相同**，包括基线运行的那 1.3 s 窗口内。
`changing offsets = 0`。

**结论：BAR4 这个窗口不观测本次负载，A3 谓词不覆盖真实数据通路。**

### 我犯的一个错误（必须记下来）

第一版 E3 判据是"有没有 `stopped == False` 的方向"，结果两个**恒为 0** 的通道寄存器
被算成"忙"，60 帧得出 120 次"非空闲"，脚本打印了"全部通过"。

恒不变化的寄存器不可能在观测传输。判据已改为"**哪些偏移发生了变化**"
（`rkep_dma_state.scan_changes()`，3 项回归测试钉住）。
教训与之前"把工具缺陷当成样本性质"是同一类：**判据本身没被检验，就会给出假通过**。

### E3 修正后：BAR4 **是活的**（2026-11-23 11:31 扫描）

`scripts/a3-scan.sh` 在跑基线时以约 12 Hz 扫 `[0x0,0x2000)` 共 400 帧，
**2047 个偏移里恰好 4 个在动**，而且正好是两个通道的地址指针：

| 偏移 | 驱动里的名字 | 值（前几帧） |
|---|---|---|
| `0x20c` | chn0 **WR** SAR_LO | `0x40b9af00 → 0x40b9af40 → 0x40b9b340` |
| `0x214` | chn0 **WR** DAR_LO | `0xfff80200 → 0xfffc01c0 → 0xfffc05c0` |
| `0x50c` | chn1 **RD** SAR_LO | `0xffcc0000 → 0xffdc0200 → 0xffe001c3` |
| `0x514` | chn1 **RD** DAR_LO | `0x409dabc0 → 0x409dac40 → 0x409dacf0` |

首帧变化都在 118–119，与基线开始时刻吻合。地址方向也对得上：
chn0-WR 从主机物理地址（`0x40b9xxxx`）写到设备地址（`0xfff8xxxx`），
chn1-RD 反过来 —— **这就是真实数据通路**，`BAR4` 确实能观测到它。

### 初判"判据不成立"——**又错了，仍然是采样问题**

> 下面这段是我的**第二次误判**，保留下来当反面记录。
> 12 Hz 采样时 CTRL_LO/XFERSIZE 看起来冻结，我据此写了"厂商判据不是活信号"。
> 把采样提到 **110 kHz**（`scripts/a3-poll.sh`，885,561 帧）后结论完全反转。

#### 12 Hz 下的样子（误导）

同一批样本里：

```text
0x200 (chn0 WR CTRL_LO)  恒为 0x04000068   ← 而该通道正在传输！
0x500 (chn1 RD CTRL_LO)  恒为 0x04000068   ← 同上
0x208 / 0x508 (XFERSIZE) 恒为 0x00000000
0x04c / 0x0a0 (INT_STATUS) 恒为 0x00000000
```

按驱动的 `IS_STOP(ctrl_lo) = ((ctrl & 0x60) == 0x60)`，`0x04000068 & 0x60 == 0x60`
**恒判"已停止"**——包括通道正在搬数据的时候。

也就是说：**厂商驱动的那条 `IS_STOP && left==0` 判据在这个窗口上不是活信号**，
把它当 A3 谓词会给出"安全的假阴性"（该报忙的时候报空闲）。
驱动实际走的是另一条分支：`WR_INT_MASK = 0x00030003`，bit0/bit1 置位 →
`mask & BIT(chn)` 为真 → 使用 INT_STATUS 的 done/abort 位（W1C 事件，不是电平）。

#### 110 kHz 下的样子（真实）

| 偏移 | distinct | min | max | 含义 |
|---|---|---|---|---|
| `0x200` chn0 WR CTRL_LO | **3** | `0x04000008` | `0x04000068` | `0x68`=停，`0x08`=**在跑** |
| `0x208` chn0 WR XFERSIZE | **6** | `0x00000000` | `0x00040000` | 剩余字节，单块最大 **256 KiB** |
| `0x500` chn1 RD CTRL_LO | 3 | `0x04000008` | `0x04000068` | 同上 |
| `0x508` chn1 RD XFERSIZE | 6 | `0` | `0x00040000` | 同上 |
| `0x04c` WR INT_STATUS | 1 | 0 | 0 | 本配置未用 |
| `0x0a0` RD INT_STATUS | 2 | 0 | `0x00000002` | 有事件位 |

**结论：驱动那条 `IS_STOP(ctrl_lo) && xfersize == 0` 判据在这个窗口上是活信号**，
`0x04000068 & 0x60 == 0x60`（停）与 `0x04000008 & 0x60 == 0`（跑）都实测出现过。
之前"恒为 0x04000068"是因为 12 Hz 恰好只采到块与块之间的空隙。

### A3 当前的真实状态

| 候选证据源 | 状态 |
|---|---|
| BAR4 DW DMA 通道寄存器 | **否证**——窗口冻结，不观测本负载 |
| BAR0 `obj_info.dma_status_rc` 位图 | 未测；`irq_type_rc` 需为 `OBJ_IRQ_DMA` 才有意义 |
| 运行时同步语义（`rknn3_run` 返回即完成） | 只能覆盖成功路径，且不针对具体资源 |
| 复位路径 | 复位域未知，未验证；且未在故障态试过 |

### A3 判据（定稿）与双重 fail-closed

```text
busy(chn) = !IS_STOP(ctrl_lo) || xfersize != 0     # 厂商完成测试取反
quiescent = 见过 busy  且  见过 idle  且  尾部连续 idle ≥ window
```

前两条是**必须**的，因为这两种假结论都实际发生过：

| 假结论 | 原因 | 守卫 |
|---|---|---|
| "全都空闲"（假通过） | 12 Hz 采样只采到块间空隙 | 必须**见过 busy**，否则返回 `unknown` 而非 `True` |
| "120 次忙"（假通过） | 恒为 0 的寄存器被当成"未停止" | 只有 `busy` 出现在**变化过**的寄存器上才算 |

实现：`rkep_dma_state.drain_check()`（5 项回归测试钉住上面两种情形）。
产出证据：`scripts/a3-drain.sh` —— 起一个 10 s 排空检查，同时跑一次冻结基线，
要求"跑的时候见过忙、跑完后尾部持续空闲 0.2 s"。

### E4 — 原始采样记录（**结论已撤回**，2026-11-23 13:48）

`scripts/a3-drain.sh`：起一个 10 s 排空检查，同时跑一次冻结基线。

```json
{"samples": 2614518,
 "seen_busy": true,
 "seen_idle": true,
 "trailing_idle_s": 8.2605,
 "dma_quiescent": true,
 "why": "busy was observed (predicate tracks the workload) and the last 8.261s were idle"}
```

基线 checksum 仍为 `0x15ad8318e64ce586`。

三个条件同时满足：**跑的时候见过忙**（证明判据确实在跟踪这份负载）、
**之后见过闲**、**尾部连续空闲 8.26 s ≫ 0.2 s 门槛**。
> **撤回**：上面这段曾写成"这就是 task-bound drain 证据"。**它不成立。**
> 该次采样与基线只是**并行运行**，没有任务 id、没有完成事件、没有提交封闭边界，
> 而且当时工具还没有采样空洞与错误状态检查（3 个样本就能伪造出"空闲 99 秒"）。
> 正确的读法是：**在基线运行期间与之后，所选两个 DW DMA 通道出现了忙→闲的采样记录**。
> 原始 JSON 保留为历史输出，不得被现行工具或脚本当作安全许可消费
> （现行判定会直接拒绝旧格式）。

### 仍未解决的部分

即使排空检查通过，解决的也只是**已完成任务**的 DMA 排空；
一个**挂起**的任务可能 DMA 空闲而 NPU 仍在算（或者反之）。
"挂起后能否安全回收"仍需复位域验证，与 A3 是两件事。


---

## 7. 复审后的收紧（2026-11-23 第二轮评审）

评审指出四项，全部成立，已修：

| # | 问题 | 修法 |
|---|---|---|
| P1 | `rkep_hold.py --run` 根本没执行传入的探针（子进程只是建个 socket 就退出），且 HOLD 分支 `return 7` 会让进程退出 → 退出即释放 | `--run` **在打开设备前直接拒绝**（rc=6），原函数标为 UNIMPLEMENTED；A1 状态改为"原语已验证，协议未完成" |
| P1 | `drain_check` 把"见过忙、见过闲"直接判成 `dma_quiescent=true`；3 个样本（忙、闲、隔 99 s 再闲）就能得出"连续空闲 99 秒" | 增加**采样空洞检测**（`max_sample_gap_s`）、**错误状态检查**、**任务/资源/完成 token 绑定**；`reclaim_authorized` 硬编码 `False`；无绑定则 `scope=observation_only` |
| P2 | `a3-drain.sh` 忽略基线/观察器退出码，最终恒 `exit 0` | 逐步检查并返回 4/5/6/7；观察器改为 **`READY_BAR4_MAPPED` 就绪握手**（原先裸 `sleep`，且 mock 发现它会把**上次的旧日志**当成就绪） |
| P3 | 综合 manifest 里 `A1-A3-DESIGN.md` 的哈希失配（生成后我又改了文档） | 所有改动完成后重新生成 |

### 现在的准确说法

- **A1**：`f_count` 引用保留**原语**已在真机验证（E1）；但"受控持有者"还需要
  资源分配 + 探针交接 + 完成协议 + 不退出式 HOLD，这些**都没做**。
- **A3**：我们**能观测**所选 DW DMA 通道的忙闲（110 kHz 实测有电平），
  但**不能**由此宣称某个任务的资源可回收——没有任务绑定，也没有完成事件。
- **C 仍为条件性 no-go**，未因本节改变。

### 尚未决定的设计问题（需要人定）

最小算子运行时到底怎么定义"完成"：由运行时返回、由设备完成字、还是由
虚拟 id 的 MSI 事件？三者的证据强度不同，选定后才能把 A3 从"观察"变成"许可"。


---

## 8. 完成事件：三个候选的真实排序（2026-11-23 评审后修正）

我曾把"虚拟 id MSI"写成"天然是每任务完成令牌"，**这个推断被评审否掉了**，理由成立：

- virtual id 是**设备级分配、按文件记录归属**的事件编号，不是驱动为每次任务生成的令牌；
- 中断处理只是 `set_bit`，**重复事件会合并**（`test_and_clear_bit` 一次就把多次事件吃掉）；
- 未追踪：事件在哪产生、旧事件如何清理、编号如何复用、与具体提交/完成的对应关系；
- `PCIE_EP_POLL_IRQ_USER` 在 `cfg->sync=1` 时是**无超时**等待；`timeout_ms` 被直接传给
  `wait_event_interruptible_timeout`，**不能凭字段名假定单位是毫秒**；该接口本身也不实现 HOLD。

### 修正后的排序

| 候选 | 绑定强度 | 代价 | 结论 |
|---|---|---|---|
| **运行时返回值**（我们自己的 `rknn3_run` 返回成功） | **定义性绑定**——这是我们这次提交的调用返回，不需要追踪 | 零 | **当前最简单且够用**；但它只说明"返回了"，不覆盖返回后仍在排空的 DMA → 必须与 A3 采样观察并用 |
| 虚拟 id MSI | **未知**——需先追踪事件产生/清理/复用与提交的对应关系 | 一次 ioctl，但需一次追踪研究 | 代码最少，但**证明成本最高**；作为后续升级，不作为当前许可依据 |
| 设备完成字 `PC+0x60←1` | 强，但主机侧没有到 NPU 寄存器文件的通路 | 需额外搬设备内存 | 最重，暂不采用 |

**当前采用**：完成信号 = 运行时返回值；排空观察 = A3 采样（仅 observation）。
两者同时为真只构成"这次提交完成了、且之后所选通道出现空闲"的记录，
**仍不等于资源可回收许可**——回收许可还需要资源身份与提交封闭边界。
