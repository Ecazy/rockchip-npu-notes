# M2-ULOG-RESULT — node2 ulog 可达性与语义验证

日期：2026-11-28。范围：只读代码/配置/设备节点/权限/历史记录；无新设备计算候选、无固件/驱动/Runtime 修改、无权限修改。保留 M2-A PARTIAL、M2-OBS PARTIAL。

## 0. 结论

**BLOCKED（node2 ulog 当前不可访问）**。

静态生产证据存在，但没有已成功的 node2 ulog 读取记录：

- /dev/pcie-rkep-0000:02:00.0 为 crw------- 600 root:root，当前用户 maoyu 不可读；
- /var/log/rknn-smi.log 为 644 root:root，当前用户不可写；
- C-175 rknn-smi log 返回 255/0B、无文件；
- console dmesg 因打不开 /dev/pcie-rkep 直接 permission denied，未到 node2 shell。

因此不能在本轮证明 node2 ulog 的 Core 参数是物理执行还是软件提交/调度参数。不重试、不修改权限、不换未验证接口。

## 1. 六态判定

| 状态 | 判定 |
|---|---|
| 静态字符串存在 | CONFIRMED |
| 静态 xref 存在 | PARTIAL |
| 日志生产代码存在 | PARTIAL |
| 日志通道已初始化 | UNKNOWN |
| Host 可访问日志通道 | BLOCKED |
| 成功读取真实运行日志 | NO |

## 2. 访问失败事实

### 2.1 rknn-smi log

- C-175：rknn-smi log -t collect -d 0，exit 255，stdout/stderr 0B，log_dir 无文件，CAPTURE_FAIL。
- 当前权限：/var/log/rknn-smi.log 644 root:root、/var/log 775 root:syslog；当前用户不可写。
- 现有静态 trace 指向 redirect_logs/cli_print/restore_logs；255 的精确分支仍 UNKNOWN。
- 结论：可能是日志重定向/环境失败，不能据此断言 node2 ulog 不存在；但当前无可用读取结果。

### 2.2 console dmesg

- rknn-console rk1820 run dmesg，exit 1。
- 原始错误：
  Failed to open /dev/pcie-rkep-0000:02:00.0: Permission denied
  No devices found
- /dev/pcie-rkep-0000:02:00.0 是 600 root:root，当前用户不可读。
- 这是设备节点权限问题，不是 dmesg 命令本身的问题；host 未进入 endpoint shell，更未进入 node2。
- 不修改 udev/权限、不加组、不用 sudo 绕过、不尝试其它 console 节点。

## 3. 日志语义审查

详见 M2-ULOG-SEMANTICS.md。

### submit to core %d

- 静态格式位于任务提交/调度路径；
- core 参数很可能来自软件目标队列/提交参数，而不是硬件状态读取；
- 即使看到该行，也只能证明软件尝试向某个 core 提交，不能证明物理执行。

### IRQ for core %d, task %d

- 静态格式位于 IRQ handler 相关路径；
- 可能比 submit 更接近硬件中断上下文，但 core 变量来源、IRQ 号映射、是否硬件状态读取均未验证；
- 没有实际日志和 IRQ 映射，不能证明物理 Core。

### timeout/reset

- core/pc/raw_status 字段更硬件化，但只在 timeout/reset 出现；
- 不是正常执行观测，且当前无日志。

### profiler 行

- profile_ops 是逐层执行，不能外推到 fused C-174；C-178 当前模型 No-profile；本轮禁止重跑。

## 4. 与 C-174 的关联

没有成功日志，因此没有：

- 时间戳对齐；
- 稳定 run id；
- task id 与 C-174 manifest 的映射；
- submit/执行/IRQ/完成阶段边界；
- 并发隔离；
- 历史 ringbuffer 与新 run 的区分。

仅 core/task 数字不足以关联 C-174。

## 5. 十个问题

1. 生产者/写入位置是什么？  
   node2 固件 ulog；写入 node2 ulog ringbuffer/dmesg backend（字符串/xref PARTIAL，完整 call graph 未追踪）。

2. 当前是否存在可访问的只读读取路径？  
   否。当前环境没有成功的 node2 ulog 读取路径。

3. C-175 255/0B 和 dmesg permission denied 原因？  
   255 精确分支 UNKNOWN，可能涉及日志重定向权限；dmesg 是 /dev/pcie-rkep 600 root:root 导致 Permission denied，未到 node2。

4. submit to core 的 Core 参数来自哪里？  
   软件提交/调度路径的目标 core（INFERRED），不是已证硬件状态读取。

5. IRQ for core 的 Core 参数来自哪里？  
   IRQ handler 路径的 core 变量，可能是 IRQ 源/队列映射；具体赋值和 IRQ 映射 UNKNOWN。

6. 这些参数是软件提交信息还是硬件执行信息？  
   当前不能判定；submit 偏软件，IRQ 有硬件上下文候选但未验证；没有原始日志。

7. 能否关联 C-174 同一次运行？  
   不能。没有时间戳、run id、task-id 映射或实际日志。

8. 能否区分物理 Core0/Core1？  
   不能。没有可读日志，也没有硬件语义证据。

9. 是否存在安全可冻结的下一步观测实验？  
   否。访问路径 BLOCKED；不生成 freeze、不启动 M2-B。

10. 最终结论？  
    **BLOCKED**。静态语义最多 PARTIAL；node2 ulog 不是当前可用的物理 Core 观测器。

## 6. 下一步

- 不重试 rknn-smi log，不换权限/节点。
- 若未来环境提供**明确已授权**的只读 node2 ulog 通道，再按 M2-ULOG-SEMANTICS 重新评估；必须先证明 core 参数来源与 IRQ 映射，不能仅凭文本含 core 判定物理。
- 当前不启动 M2-B，不启动双 Core，不恢复旧 carrier/profile_ops/B2。
