# 交接：绕过 RKNN 运行时（RK1828）

> **状态（2026-12-14）：绕过线已暂停。** takeover v2/v3 **未上卡、未验证**；勿当作可用工具直接运行。
> 主线转向“生成”验收（见 goal 草案/台账）。

> 本文是**给下一个接手者**写的，假设你没读过任何先前对话。
> 一页纸状态见 [specs/bypass-rknn-status.md](../../specs/bypass-rknn-status.md)；
> 结论一律以 [CLAIMS.md](../../CLAIMS.md) 的 `C-1811…C-1835` 为准，本文只是导航。
> 设备纪律见 [AGENTS.md](../../AGENTS.md)，冲突时以它为准。

---

## 0. 你在接手什么

**目标**：不经厂商运行时（`librknn3_api` / `rknn3_transfer_proxy`），由我们自己的程序
完成"把容器/消息送到 RK1828 卡上并让它执行"。

**现状（一句话，2026-12-14 更新）**：主机→卡的**帧与 DMA 传输可复现**（帧/载荷/长度/地址/消息序列已解），
但**Gate 1 未达成**——**会话 create 尚未打通**。已定位：BAR0 core0 注册表（`+0x5a000`，7 send/7 recv 的
`used_len`/`ep_phy`/`flag`）、host mailbox（`+0x59000`，`byte0=1,byte1=0` 请求；`byte1==1` 为设备 ACK，**瞬态**）、
doorbell `RAISE_IRQ_USER`（位于**异步线程** `0x44b53b`）。O4：厂商每条消息前写 `send[i].used_len=传输长度`、
`flag` 单调递增。回包信号 = `recv[i].used_len/flag` 推进 + recv 缓冲含 `SEND`/`0x01352891`（**候选回包**，关联未验证）。
**当前唯一关口**：自写 create 的 ACK 从未观测到（run#1 `NO_ACK` 仅 1.5s 窗；离线定量显示原厂 `wait ep create`
循环实际**无限等待**，故严格为“1.5s 内未见 ACK”，不能据此称固件拒绝）。权威状态见
`results/2026-12-14-task-init/README.md`、C-1834/C-1835。

---

## 1. 五分钟上手

```bash
cd <repo>/research/rk1828-program

# 1) 设备健康必须自己确认，不要相信 service 状态
python3 tools/rk1828_device_lock.py --purpose "health" --wait 600 -- \
  /usr/bin/rknn3_model_test \
  <repo>/research/rk182x-re/refs/models/mobilenet_v2_v120.rknn \
  <repo>/research/rk182x-re/refs/models/mobilenet_v2_v120.weight \
  0x1 results/2026-11-20-hw/input-fixed-20261120.npy "" 0 1 0 path none 1 \
  | grep 'baseline checksum'
# 期望 0x15ad8318e64ce586。不是这个值 => 停，冷态复位，见 §6。

# 2) 跑一次"绕过"实验（自带健康闸门与判读）
sudo scripts/rk1828-bypass.sh
```

**Python 环境**：跑测试与工具链请用 `.venv/bin/python` 且 `PYTHONPATH=tmp/rknn120site`
（1.2.0 工具链解包处）。系统 `python3` 缺 `onnx`/`libcudart`，会给出假失败。
回归命令：`python3 -m unittest discover -s tests -p 'test_*.py'`，期望 `1001 tests OK (skipped=15)`。

---

## 2. 已确证的事实（可直接用，别再验证一遍）

| 事实 | 编号 |
|---|---|
| 块 DMA 只有一个方向、一个入口 `rk_pcie_local_dma_frombus_block`；`pcie_dw_wired_dma_*` 是死代码（callers=0） | C-1811 |
| 卡侧地址 = `ep_phy`、主机侧 = `rc_phy`；本机为 `0x5409daac0` / `0x540a1ab40` 与 `0xffdc0000` / `0xffe00000` | C-1812 / C-1824 |
| 上述地址**跨整机冷复位逐字相同** | C-1824 |
| 38 笔传输全部是主机→卡（入口==返回逐字节相同） | C-1816 |
| 一次运行 24 条 `SEND` 消息、两缓冲乒乓；只有两种 ioctl（`POLL_IRQ_USER` 7 次、`DMA_XFER_BLOCK` 38 次） | C-1817 / C-1813 |
| **帧格式**：`SEND` \| 会话号 \| `0x000caffe` \| **总长** \| 0 \| `0xbbb1baac` \| msg_id \| 0 \| **本片长** | C-1820 |
| 传输长度 = 本片长 + 256；大片按 **261888** 分片 | C-1829 |
| **载荷** = 16 字节常量头 `(0x05019d62, 0x01352891, 卡侧目标地址 0x05409a4cb0)` + 数据 | C-1828 / C-1829 |
| 卡在**虚拟 id 0** 上发用户中断，厂商 43 次轮询里 23 次 `POLL_IN` | C-1833 校准 |
| `poll_status`：**6 = NSIGPOLL = 无事件**，**1 = POLL_IN = 有事件**；每次轮询 `test_and_clear` | C-1833 |
| 我们自己分配缓冲、自己 DMA、自己读回，字节精确（不经 `librknn3_api`） | C-1818 |

## 3. 已撤回的结论（**不要重走**）

| 曾经的结论 | 实际 | 编号 |
|---|---|---|
| 环里的 `0x01352891` 是"卡写的独立记录" | 它是**载荷头的第二个字段** | C-1815→C-1828 |
| 发送侧从 `0x416c00` 的 16 字节描述符队列取消息 | 该队列**恒空**，不是消息源 | C-1826→C-1827 |
| 帧 `+0x0c` 是本帧长度 | 是**总长** | C-1817→C-1829 |
| `poll_status=6` 是"有事件、且来自我们自己的 DMA 完成" | 6 = **没有事件**；该位图只由 `OBJ_IRQ_USER` 置位，与 DMA 完成无关 | C-1819→C-1833 |
| 线上帧 `+0x04` 与 proxy 会话号不同源 | 同一个计数器，跨了一次整机复位的假象 | C-1827/1830→C-1831 |
| 环内容跨会话存在 | 按设备实例的 proxy 是**每会话一次性子进程**，环随会话消失 | C-1823 |

## 4. 当前唯一的关口与下一步（2026-12-14 更新）

**Gate 1 未达成：会话 create 尚未打通。** 卡是否接受自写 create 的 ACK 从未观测到（C-1835、task-init README §15/§16）。

- `scripts/rk1828-bypass.sh` 的 12-14 回放阴性（vid0/vid2 = 6/6）**不可信**：未按 O4 写 `send[i].used_len/flag`（C-1834）。
- 已知机制：注册表 `BAR0+0x5a000`；mailbox `BAR0+0x59000`（`byte0=1,byte1=0` 请求 → `byte1==1` 设备 ACK，**瞬态**）；
  doorbell `RAISE_IRQ_USER`（异步线程 `0x44b53b`）；O4：`send[i].used_len=传输长度`、`flag` 单调。
- 原厂 `wait ep create` 循环实测**无限等待**（§16）；自写 run#1 仅 1.5s 窗 ⇒ `NO_ACK` 不能称“固件拒绝”。
- 下一步（审查建议 #1）：**免复位 takeover**（`tools/rk1828_takeover_live.py`；预注册 task-init README §17）：
  在厂商活会话中用自己的 DMA 写厂商 seq#1 消息（DMA 先、`flag` 最后），看 `recv[i]` 推进 + 新鲜候选回包。
  推进 ⇒ 消息层复现，再攻 create；不推进 ⇒ 比对厂商写表顺序（gdb 断点），不改 create。
- 再下一步（需复位）：create 线等待窗单变量（`--ack-timeout`），且先确认 proxy 不碰 mailbox/BAR0、
  并用厂商首客户端验证 16B 采样能抓到 ACK。

## 5. 工具与入口

| 文件 | 作用 |
|---|---|
| `scripts/rk1828-bypass.sh` | **一键**：健康闸门 + 自造帧重放 + 双 id 轮询 + 自判读 |
| `tools/rk1828_selfsend.py` | 核心工具：造帧/推帧/读回/轮询；`--preset msg1|seq8`、`--control`、`--dry-run` |
| `scripts/probe-dma-direction.sh` | 用 kprobe 抓 38 笔传输的 `a2/a3/size` 全序列 |
| `scripts/probe-irq-status.sh` | 用 kprobe 抓 ioctl 层 `POLL_IRQ_USER` 的真实返回 |
| `scripts/probe-send-queue-gdb.sh` | gdb 断点：`site` 看两构造点，`payload` 读载荷对象与字节 |
| `scripts/dump-rings.sh` | 抓 proxy 映射的 4 KiB 到 `.bin`（`--tag` 分相位、`--run` 先跑一轮） |
| `specs/bypass-rknn-status.md` | 一页纸状态 |

## 6. 环境陷阱（每一个都真实浪费过时间）

1. **`fs.protected_regular`**：对 sticky `/tmp` 里**已存在**的文件用 `O_CREAT` 打开会 `EACCES`，**root 也一样**。
   设备锁工具因此被改成"存在就不带 `O_CREAT`"。
2. **BPF 栈只有 512 字节**：`buf(uptr(x), 512)` 直接编译失败；所以 **kprobe 无法录制载荷**。
3. **kretprobe 里没有 `argN`**：必须 kprobe 存 map、kretprobe 从 map 取。
4. **kallsyms 里有符号 ≠ 可探测**：`rkep_ep_dma_xfer`、`rkep_ep_poll_irq_user` 都是内联残迹，
   kprobe attach 直接 `EINVAL`。换到 `pcie_rkep_ioctl` / `pcie_dw_*` 这类"地址被取用"的符号。
5. **bpftrace 的 uprobe 偏移对 strip 过的 PIE 不工作**：`uprobe:bin:0x16c00` 一律
   `Could not resolve address`（带/不带 `-p`、虚拟地址/文件偏移都试过）。用 **gdb 断点**代替。
6. **`/proc/<pid>/mem` 与 `pagemap` 读不到 dma-buf 映射**（`VM_IO|VM_PFNMAP`）；
   **ptrace/gdb 可以**。读这类内存一律走 gdb。
7. **`dd skip=` 不接受十六进制**，会静默失败。
8. **service `active`、`ExecStartPre` 失败、甚至基线 checksum 通过，都不能证明卡侧登记健康**
   （C-1823 里 20:19 那次 checksum 通过但日志已有 `ep_phy = 0` 与 `dma write ep fail`）。

## 7. 设备纪律（硬约束）

- **不刷固件**；实验危险上限是"需要断电上电才能恢复"。
- 每次设备调用**前后**都要跑厂商基线，oracle `0x15ad8318e64ce586`；不命中立即停。
- **冷态复位是唯一恢复手段**：`systemctl restart rknn3.service`、`unbind→SBR→bind`、
  `rknn-smi reset -t hw` 三种都已被证明**无效甚至有害**（C-1810）。
- 所有设备命令都要过 `tools/rk1828_device_lock.py`。
- 单变量、先写预测再上机。

## 8. 证据地图

```
results/2026-12-13-rkep-trace/     kprobe / gdb / 轮询的原始输出
  trace-direction.log              38 笔 DMA 全序列（含 a2/a3/size）
  packet-build.txt                 包构造器断点：载荷对象 + 载荷字节
  send-sites.txt                   两构造点的命中计数
  irq-status.txt                   厂商 43 次 POLL_IRQ_USER 的真实返回
  rings/<tag>/*.bin                proxy 映射的 4 KiB 快照（按相位分目录）
results/2026-12-13-bypass/<ts>/    rk1828-bypass.sh 的每次运行（report/replay/health）
```

## 9. 不要做的事

- 不要再用"环内容有没有变化"作为"卡是否应答"的判据——四次全空，因为**卡不通过改写环应答**。
- 不要在**跨会话/跨 boot** 的两份快照之间做差分（C-1823）。
- 不要把 `0x416c00` 那个队列当消息源（C-1827 已否证）。
- 不要在没跑健康基线的情况下改 `tools/` 里的设备相关代码。


## 2026-12-14 增补（与 task-init README 对齐）
- **Gate 1 未达成**：传输可复现 ≠ 会话建立；create 的 ACK 尚未由自写路径观测到。
- 注册表 `BAR0+0x5a000`（7 send + 7 recv 项，含 `used_len/ep_phy/flag`）；mailbox `BAR0+0x59000`
  （`byte0=1,byte1=0` 请求 → `byte1==1` 设备 ACK，瞬态）；doorbell `RAISE_IRQ_USER`（异步线程）。
- O4：`send[i].used_len=传输长度`、`flag` 单调；回包以 `recv[i].used_len/flag` 推进 + `SEND/0x01352891` 为候选信号。
- 12-14 上卡结果：C-1834（bypass 回放 6/6，混杂变量）、C-1835（own-session `NO_ACK`，1.5s 窗/无限原厂等待）。
- 细节与下一步见 `results/2026-12-14-task-init/README.md` §11–§16。
