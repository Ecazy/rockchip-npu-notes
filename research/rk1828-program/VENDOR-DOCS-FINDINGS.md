# 官方文档中与阻塞点直接相关的内容（此前漏读）

来源（本地已有，我此前未通读）：

- `dist/Rockchip_RK1820_RK1828_AI_SDK_Quick_Start_CN.pdf`（2142 KB，1712 行文本）
- `/home/maoyu/rk1828-build/pkg/docs/Rockchip_RK182X_Linux_x86_64_DEB_Deployment_Guide_CN.pdf`（308 KB，494 行文本）
- 另有 `..._AI_SDK_RELEASE_CN.pdf`、`research/rk182x-re/refs/.../Quick_Start_EN.pdf`、`.../01_RKNN3_SDK_QuickStart_V1.1.0.pdf`

## 1. 设备复位命令（此前完全不知道）

DEB 部署指南 §12.4「推理出现 ERROR_PIPE 或 rknn_init fail ret=-10」给出：

```text
先重启 proxy 并重试：
  sudo systemctl restart rknn3-transfer-proxy.service
  sudo env TMPDIR=/run/rknn3 rknn3_transfer_proxy devices

若仍失败，重置 0 号设备：
  sudo env TMPDIR=/run/rknn3 rknn-smi reset -d 0
```

原文明确：**"设备重置会中断当前任务"**，并要求等待 `devices` 重新列出设备后再推理。

本地能力核对：`librknnsmi.so` 中存在 `rknnsmi_reset_device`、`rknnsmi_hw_reset_device`、
`rknnsmi_get_reset_reason`；`rknn-smi` 二进制亦引用 `reset`（需要 root 才能实际执行）。

**意义**：这是我此前判断"不存在可用复位手段"的直接反证。它可能同时解决两件事：
1. **A3 / 回收前提**：文档称 reset 会中断当前任务，这正是我缺的"能停止 DMA 的恢复路径"候选；
   但**尚未由我们实测**，不能据此宣称 DMA 已静止。
2. **固件重刷路径**：我们的演练用 `pcie_upgrade_tool uf -reset` 直接刷写，2/2 失败
   （`check ddr load addr request failed`）。文档给出的是**另一条路线**：
   `rknn-smi reset -d 0` → 设备进入 loader → **udev 自动触发** `rknn3-usb-flash@*` 烧写服务，
   原文还记录了"无需手工执行烧写命令"的验证结果。这条路线我们从未试过。

## 2. 固件/服务结构（此前只知道一部分）

- 固件路径 `/usr/lib/firmware/rknn3_rk1820.img`（与我们在用的 `/lib/firmware/...` 一致）；
- 存在 `rknn3-firmware.service` 与 `rknn3-usb-flash@*.service`（udev 触发）；
- 安装后"Host 端系统会在启动后自动下载固件并启动后台服务"；
- 排查命令：`journalctl -u rknn3-firmware.service -n 100 --no-pager`。

我们的演练脚本走的是 `systemctl restart rknn3.service`（其 `ExecStartPre=rknn3_startup`），
**没有**检查 `rknn3-firmware.service` / `rknn3-usb-flash@*` 这条 documented 路径。

## 3. 对既有结论的影响

| 既有结论 | 是否需要修正 |
|---|---|
| "恢复兜底只有复位，固件重刷 2/2 失败" | **部分修正**：复位是 vendor 支持且有命令的；重刷失败是我们**用错了路线**，documented 路线（reset + udev）未试 |
| "A1/A3 没有可用的 DMA 停止手段" | **待重新评估**：`rknn-smi reset` 是候选，需实测确认 |
| 自写算子相关 | 无变化，Quick Start / DEB 指南不含算子级内部协议 |

## 4. 未验证

- `rknn-smi reset -d 0` 在本机是否可用、耗时多少、复位后基线是否复现——**均未实测**（需要 root）。
- reset 是否真能让 DMA 静止、以及"静止"的持续时间与边界——文档只说"中断当前任务"。
- documented 重刷路线能否解决 `check ddr load addr request failed`——未试。

## 4b. 实测结果（2026-11-23）：文档的复位命令在本机**失败**

```text
[09:26:52] 复位前 checksum: 0x15ad8318e64ce586   （基线正常）
[09:26:52] rknn-smi reset -d 0
           Failed to reset device 0
           退出码 = 249
[09:26:59] 设备仍然可见（可见性不足以判定复位是否发生）
[09:27:00] 复位后 checksum: 0x15ad8318e64ce586   （与复位无关，只是又跑了一次基线）
```

**结论：vendor 文档给出的 `rknn-smi reset -d 0` 在本机 PCIe M.2 配置下三次都报告
`Failed to reset device 0`，即**命令没有成功**；但复位是否实际发生、失败在哪一层仍未知，
退出码 `249` 不能用于归因（见 4b-3d）。**

因此：

1. A3「能停止 DMA 的恢复路径」**仍然没有实测依据**——文档写了命令，但命令不起作用。
2. 上一轮我据此认为"旧判断被推翻"是**过度乐观**，现予撤回。
3. 与固件重刷失败（`check ddr load addr request failed`，2/2）合起来看，
   我们观察到的是 **vendor 封装的 reset 与 flash 两条路径都没有成功**；
   把原因归到 M.2 变体或 IOMMU passthrough 属于**推测，未验证**，
   也不能据此断言 vendor 路线整体失效（见 4b-3d 的撤回）。

脚本已修正：复位命令返回非零时直接 `exit 6`，不再把"设备仍在、基线仍对"误判为复位成功。

### 4b-1 复位失败的根因排查（静态，已做）

驱动源码 `pcie-rkep.c` 里复位有两条分支：

| ioctl | 条件 | 行为 |
|---|---|---|
| `PCIE_EP_RESET_CTRL` | `#ifdef CONFIG_PCIEASPM_EXT` | 调 `rockchip_dw_pcie_pm_ctrl_for_user(... RESET)`，失败则返回其错误 |
| 同上 | `#else` | **打印 `reset controller not support` 并返回 `-EINVAL`** |
| `PCIE_EP_RESET_SLOT` | 无条件 | `__rkep_ep_slot_reset()` → `pcie_rkep_wait_for_link_up()`，失败返回 `-ETIMEDOUT` |

**关键证据**：本机加载的模块 `/lib/modules/7.0.0-43-generic/updates/dkms/pcie-rkep.ko.zst`
里**含有字符串 `reset controller not support`**；而 DKMS 的 `Makefile` 只定义了
`-DCONFIG_NO_GKI`，**没有定义 `CONFIG_PCIEASPM_EXT`**。

即：**本机编译出的驱动走的是"不支持 reset controller"分支**。`CONFIG_PCIEASPM_EXT`
依赖 Rockchip 厂商内核的 `linux/aspm_ext.h` 与 `rockchip_dw_pcie_pm_ctrl_for_user`，
Ubuntu 通用内核 7.0.0-43 没有这些。

### 4b-2 内核日志只能说明"没有复位日志"（**原判定已撤回**）

> **撤回（2026-11-23）**：本节早先写成"复位请求在用户态就被拒绝，从未到达内核驱动"，
> 那是**错的**。本地驱动 `PCIE_EP_RESET_SLOT` 的**成功**路径只做
> `pci_restore_state / pci_set_master / pci_save_state`，本来就不打印任何日志；
> 因此"内核没有 reset 日志"不能证明 ioctl 未到达驱动。下面保留原始日志观察。

用户提供的内核日志（`journalctl -k --since '-2 hour'`，09:24–09:26 区间）：

```text
09:24:22 pcie-rkep 0000:02:00.0: update magic=524b4550, ver=2
09:26:51 pcie-rkep 0000:02:00.0: update magic=524b4550, ver=2
09:26:52 pcie-rkep 0000:02:00.0: update magic=524b4550, ver=2
```

**没有任何一条**与复位相关的日志：既没有 `reset controller not support`（`#else` 分支会打印），
也没有 `reset controller`（ASPM_EXT 分支会打印），也没有 `__rkep_ep_slot_reset failed`。
09:26:52 正是复位命令执行的时刻。

**当前结论：这次调用没有产生任何复位相关日志，失败层级仍然未知。**
`CONFIG_PCIEASPM_EXT` 是否相关同样未定（原"已推翻"的写法一并撤回：它与本观察并无直接关联证据）。

### 4b-3 **已撤回**：曾把"SMI 跨进程锁被占用"当成真实原因

反汇编 `rknn-smi` 的 `handle_reset` 与 `librknnsmi.so` 的 `rknnsmi_reset_device` 后定位到：

```text
rknnsmi_reset_device:
  ... nsmi_lock()
  nsmi_lock 失败分支 → r12d = 0xfffffff9 (-7)
  （这是*该分支*的返回值；进程退出码还要与 deinit 返回值按位或，故 ≠ 249 的直接证据）
```

而 `-7` 对应的错误信息字符串（`librknnsmi.so` @0x2ebd0）是：

```text
cross-process lock timeout (%d ms), another process is occupying hardware
```

**这条推断已撤回，不要当结论用。** 理由三条：

1. 反汇编看到的是"取不到锁 → 返回 `-7`"这条**存在性**路径，不是"本次走的就是这条路径"；
2. `sudo lsof /tmp/rknn-smi.lock` 显示当时**没有任何进程持有该锁**，与"被别人占用"直接冲突；
3. 更关键的是**退出码不能归因**：`rknn-smi` 的进程退出码是
   *操作返回值* 与 *deinit 返回值* 在 `0x3ad9/0x3ae1` 处**按位或**的结果，
   `249` 可以从任一侧来，也可以由两者组合而成。

此前"ELBI capability=0 导致用户态拒绝"的假设同样**已撤回**（无证据）；与内核 config 亦无证据关联。

### 4b-3a 锁的细节（反汇编 `nsmi_lock`）

```text
e93e: getenv("RKNNSMI_LOCK_TIMEOUT_MS")
e950: 未设置 → eae0: movl $0x2710  ; 默认 10000 ms
e956: strtol(...) ; <=0 也走默认
ea40: open("/tmp/rknnsmi.lock", O_RDWR|O_CREAT, 0666) 失败则另一条错误
...  重试 flock 直到超时 → 打印 "cross-process lock timeout (%d ms)" 并返回 -7
```

**注意**：这段反汇编只说明 `nsmi_lock` 存在这样一条路径；它不能证明本次调用走了这条路径。
`sudo lsof /tmp/rknn-smi.lock` 显示当时无进程持锁，与"被占用"冲突。
`RKNNSMI_LOCK_TIMEOUT_MS=20000` 加大超时后行为无变化，也不支持锁超时解释。
**未定论，不臆测。**

### 4b-3d 当前统一结论（2026-11-23 修订）

**已记录的三次 `rknn-smi reset -d 0` 调用都报告 `Failed to reset device 0`；
复位是否发生、失败在哪一层均未确定；未建立任何可为 vendor 路径所用的恢复能力。**

不再保留的旧归因（均已在 `results/2026-11-21-admission/reset-rootcause.json` 标为撤回）：
- ~~用户态拒绝 / 驱动无动作~~ —— 驱动 `RESET_SLOT` 成功路径本就不打印日志，无日志不能证明未到达；
- ~~249 来自 deinit~~ —— 退出码是**操作返回值与 deinit 返回值的按位或**，不能归因；
- ~~`CONFIG_PCIEASPM_EXT` 未启用~~、~~ELBI capability=0~~、~~SMI 锁超时~~ —— 均无证据支撑。

**同时撤回**本文件早先"本机 reset 与 flash 两条 vendor 路径都失效，可能与 M.2 变体或 IOMMU 有关"的推断：
我们只观察到 **vendor 封装的 SMI 复位**不成功，且失败层级未知；不能由此推断 vendor 路线整体失效，
也不能据此推断内核标准路径普遍可靠。

## 5. 复跑

```sh
pdftotext -layout dist/Rockchip_RK1820_RK1828_AI_SDK_Quick_Start_CN.pdf /tmp/qs.txt
pdftotext -layout /home/maoyu/rk1828-build/pkg/docs/Rockchip_RK182X_Linux_x86_64_DEB_Deployment_Guide_CN.pdf /tmp/dg.txt
grep -n "rknn-smi reset" /tmp/dg.txt
```
