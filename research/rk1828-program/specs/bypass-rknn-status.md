> **状态（2026-12-14）：绕过线已暂停。** takeover v2/v3 未上卡、未验证；勿直接运行。

# 绕过 RKNN：当前状态（一页）

<!-- claims-header -->
本页只做索引与状态汇总，结论一律以 [CLAIMS.md](../CLAIMS.md) 的 C 编号为准。
适用范围：RK1828 M.2 `02:00.0 [1d87:182a]`，固件/运行时 1.2.0，模型 `mobilenet_v2_v120`。

---

## 0. 一句话

**主机→卡的帧与 DMA 传输可复现**（不经 `librknn3_api`），但 **Gate 1 未达成：会话 create 尚未打通**。
已定位注册表 `BAR0+0x5a000`、host mailbox `BAR0+0x59000`（`byte1==1` 为设备 ACK，瞬态）、doorbell
`RAISE_IRQ_USER`（异步线程），以及厂商逐条写 `send[i].used_len/flag`（O4）。回包以 `recv[i].used_len/flag`
推进 + `SEND/0x01352891` 为**候选**信号（关联未验证）。run#1 自写 create = `NO_ACK`（1.5s 窗；原厂
`wait ep create` 实测无限等待）⇒ 不能据此称固件拒绝。详见 `results/2026-12-14-task-init/README.md`。

---

## 1. 已确证（可直接用）

| 事实 | 证据 |
|---|---|
| 数据通路只有一种方向、一个入口：`rk_pcie_local_dma_frombus_block`；`pcie_dw_wired_dma_*` 是死代码（callers=0） | C-1811 |
| 卡侧地址 = `ep_phy`、主机侧 = `rc_phy`，由厂商自己打印 | C-1812 |
| 38 笔传输全部是主机→卡（入口==返回，逐字节相同） | C-1816 |
| 一次运行 24 条 `SEND` 消息、两缓冲乒乓 | C-1817 |
| **帧头**：`SEND` | 会话号 | `0x000caffe` | 总长 | 0 | `0xbbb1baac` | msg_id | 0 | 本片长 | C-1820（反汇编权威） |
| `+0x0c` = 消息总长、`+0x24` = 本片长度；传输长度 = 本片长 + 256 | C-1829 |
| **载荷** = 16 字节常量头 `(0x05019d62, 0x01352891, 卡侧目标地址)` + 数据 | C-1828/1829 |
| 卡侧/主机侧目标地址跨整机冷复位**逐字相同** | C-1824 |
| 我们自己分配缓冲、自己 DMA、自己读回，字节精确 | C-1818 |
| 卡侧内存表在**同一会话内**静态；`0x0540_*` 是约 10.7 MB 的固定窗口 | C-1821/1822 |

## 2. 已撤回 / 已更正（避免重走）

| 曾经的结论 | 现在的状态 | 编号 |
|---|---|---|
| 环里的 `0x01352891` 是"卡写的独立记录" | 错：它是**载荷头的第二个字段** | C-1815 → C-1828 |
| 发送侧从 `0x416c00` 的 16 字节描述符队列取消息 | 错：该队列**恒空**，不是消息源 | C-1826 → C-1827 |
| `+0x0c` 是本帧长度 | 错：是**总长**（大片消息按 261888 分片） | C-1817 → C-1829 |
| `poll_status=6` = 有事件、且来自我们自己的 DMA 完成 | 错：**6 = NSIGPOLL = 没有事件**；该位图只由 `OBJ_IRQ_USER` 置位，与 DMA 完成无关 | C-1819 → C-1833 |
| 线上帧 `+0x04` 与 proxy 会话号不同源、可能 api 造帧转发 | 错：是同一个计数器，跨了一次整机复位造成的假象 | C-1827/1830 → C-1831 |
| 环的内容跨会话存在 | 错：按设备实例的 proxy 是**每会话一次性子进程** | C-1823 |

## 3. 当前唯一的关口

**卡是否接受我们自造的帧。** 判据刚刚才修好：

- 卡在**虚拟 id 0** 上发用户中断（厂商 43 次轮询里 23 次 `POLL_IN`，全部 `vid=0`）；
- 我们 `REQUEST_VIRTUAL_ID` 拿到的是 **2**，而 `rkep_ep_poll_irq_user` 按索引取位、不校验归属
  ⇒ **之前四次"卡无反应"全部是等错了信箱**，不构成证据；
- `poll_status`：`6 = NSIGPOLL`（无事件）、`1 = POLL_IN`（有事件），且每次轮询`test_and_clear`。

## 4. 一键入口

```bash
sudo research/rk1828-program/scripts/rk1828-bypass.sh                  # 重放 8 条
sudo research/rk1828-program/scripts/rk1828-bypass.sh --control        # 对照：不写
sudo research/rk1828-program/scripts/rk1828-bypass.sh --preset msg1    # 只重放第 1 条
```

脚本自带健康闸门（跑前跑后各一次厂商基线，oracle `0x15ad8318e64ce586`），
自己判读，并把全部日志落到 `results/2026-12-13-bypass/<时间戳>/`。

判读：
- `IRQ poll[after push vid=0]: poll_status=1` → **卡应答了**，第一个正面证据；
- `=6` → 可信的否定，下一步查"厂商的帧与我们的差在哪"；
- 健康闸门不过 → 立即停，需冷态复位（`systemctl restart` 无效，见 C-1810）。

## 5. 方法学教训（对后续有用）

1. **先证判据，再证结论**：`poll_status` 的语义我们反了两次，代价是四轮白跑。
2. **对照必须同相位**：跨 boot、跨会话的快照不能直接相减（C-1823）。
3. **权限/内核限制要早查**：`fs.protected_regular` 让 root 也 EACCES；BPF 栈 512 B 限制让"录载荷"从设计上不可行。
4. **不可探测 ≠ 不存在**：`rkep_ep_dma_xfer`、`rkep_ep_poll_irq_user` 都在 kallsyms 里但挂不上 kprobe（内联残迹），必须换探测点。

---

## 2026-12-14 增补（与 task-init README 对齐）
- 台账：**C-1834**（12-14 bypass 回放阴性有混杂变量：未写 `send[i].used_len/flag`）、
  **C-1835**（自写 create 初心卡 `NO_ACK`，仅 1.5s 窗；原厂 `wait ep create` 实测无限等待）。
- 新发现：注册表 `BAR0+0x5a000`（7 send + 7 recv 项，`used_len/ep_phy/flag`）；mailbox `BAR0+0x59000`
  （`byte0=1,byte1=0` → `byte1==1` 设备 ACK，瞬态）；`RAISE_IRQ_USER` 在异步线程；O4 每条消息前写
  `send[i].used_len=传输长度`、`flag` 单调。
- 回包信号：`recv[i].used_len/flag` 推进 + `SEND/0x01352891` = **候选回包**（关联未验证，不进 Gate 2）。
- 下一步：免复位 takeover 实验（`tools/rk1828_takeover_live.py`，task-init README §17，待授权）。
- 详见 `results/2026-12-14-task-init/README.md`。
