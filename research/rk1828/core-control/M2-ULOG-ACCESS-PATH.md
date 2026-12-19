# M2-ULOG-ACCESS-PATH — node2 ulog 只读可达路径审查

日期：2026-11-28。范围：只读代码、配置、设备节点、权限和已有工具；无新设备计算候选、无固件/驱动/Runtime 修改、无权限修改。保留 M2-A PARTIAL、M2-OBS PARTIAL。

## 0. 结论

当前环境没有已确认可访问的 node2 ulog 只读路径。当前用户不是 root、不在 dialout，且：

- /dev/pcie-rkep-0000:02:00.0 是 crw------- 600 root:root，当前用户不可读；
- /var/log/rknn-smi.log 是 -rw-r--r-- 644 root:root，当前用户不可写；
- rknn-console 的 VUART/chipscon 路径打开该 /dev 节点时 permission denied；
- rknn-smi log -t collect 历史结果 exit255/0B、无文件；
- 没有成功读取 node2 ulog 的记录。

因此 ULOG 访问路径当前 **BLOCKED**；不做权限修复、不换未验证接口、不重试。

## 1. 六态判定

| 状态 | 判定 | 依据 |
|---|---|---|
| 静态字符串存在 | CONFIRMED | CORE1-OBSERVATION-SOURCES-R2.md 列出 node2 IRQ/submit/timeout/reset 字符串 |
| 静态 xref 存在 | PARTIAL | rk1828_task_path_static.py:89-103 只有 string/xref anchors，不是完整 call graph |
| 日志生产代码存在 | PARTIAL | 字符串与 ulog/ringbuffer 机制存在；生产函数完整上下文未追踪 |
| 日志通道已初始化 | UNKNOWN | 无成功读取、无日志内容、无当前 log level |
| Host 可访问日志通道 | NO/BLOCKED | /dev 节点 600 root:root；/var/log 文件 644 root；用户无权限 |
| 成功读取真实运行日志 | NO | C-175 255/0B 无文件；console dmesg permission denied；无原始日志 |

## 2. 当前访问方式

### 2.1 rknn-smi log

- 工具：rk1828_log_capture.py → rknn-smi log -t collect -d 0 -s <dir>/logs-lc1。
- 历史结果：exit 255、stdout/stderr 0B、log_dir 无文件、CAPTURE_FAIL；未重试。
- 现有离线 trace：redirect_logs / cli_print / restore_logs；255 具体分支 UNKNOWN。
- 当前权限：/var/log/rknn-smi.log -rw-r--r-- root:root；/var/log 775 root:syslog；当前用户不在 syslog 且文件不可写。
- 结论：该次失败可能包含日志重定向权限因素，但 255 的精确原因仍未证明；不能据此断言 node2 ulog 不存在。

### 2.2 rknn-console dmesg

- 工具：rk1828_console_capture.py → rknn-console rk1820 run dmesg。
- 历史结果：exit 1；console-c1.log:
  Failed to open /dev/pcie-rkep-0000:02:00.0: Permission denied
  No devices found
- 当前权限：/dev/pcie-rkep-0000:02:00.0 crw------- 600 root:root；当前用户 maoyu uid1000，无 root 权限。
- 判定：不是“错误的 dmesg 命令”，而是 host 侧 chipscon 无法打开 PCIe endpoint 字符设备，因而根本未到 node2 shell；不能读取 node2 ulog。
- 当前用户虽在 adm 组，但该节点不是 adm 可读；ttyS0 等为 root:dialout 660，当前用户不在 dialout；且 rknn-console 的现有路径使用 /dev/pcie-rkep，不是 ttyS。

### 2.3 其他现有节点

- 没有 /dev/rknn* 日志节点。
- /sys/bus/pci/devices/0000:02:00.0 存在，但只是 PCI sysfs，不是 node2 ulog 读取端。
- 不尝试修改 udev/权限、不给当前用户加组、不加载模块、不使用 sudo 绕过。
- 不尝试未经验证的 console 设备或新日志工具。

## 3. 为什么没有做新的读取

已有两次独立失败记录：

1. C-175 rknn-smi log 255/0B；
2. C-175 console dmesg 打不开 /dev/pcie-rkep，permission denied。

当前权限复核直接显示节点和日志文件对当前用户不可读写。再次尝试同一路径只会重复失败；换权限/节点违反本轮约束。因此本轮记录当前环境 BLOCKED，不发起新的设备读取。

## 4. 结论

- node2 ulog 的静态生产证据存在；
- 当前 Host 到 node2 ulog 的只读路径没有打通；
- C-175 的 255/0B 原因仍不完整（日志重定向权限是候选，精确分支 UNKNOWN）；
- console dmesg 的 permission denied 是 /dev/pcie-rkep 600 root:root 导致的设备节点权限问题；
- M2-ULOG 访问结论：BLOCKED。
