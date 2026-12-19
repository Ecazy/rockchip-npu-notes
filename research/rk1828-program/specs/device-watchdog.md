# 设备看门狗（RK1828）：检测挂死与分级恢复

入口：`tools/rk1828_watchdog.py`　测试：`tests/test_device_watchdog.py`
用户决策：2026-12-13。范围仅限主机侧检测与复位编排，不改 `tools/rknn3_service.cpp`，不刷固件。

## 1. 为什么不需要改 daemon

`rknn3_service.cpp` 的 socket 模式单线程逐行处理（`serve_socket` → `pump_connection` → `Daemon::handle`），
一行命令处理完才读下一行。因此**命令线程陷在一次 SDK 调用里 = STATUS 不回话**，
这正是外部可观测的挂死信号；daemon 自身的 2 s per-task watchdog 与零槽健康门只负责
把 `failed_` 置位并拒绝后续设备调用，它们不能复位设备，也不需要改。

## 2. 触发定义（都可从外部观测）

| 触发 | 判据 | 证据来源 |
|---|---|---|
| `stall` | `--probe-timeout` 内 HELLO/STATUS 无回包 | socket 超时 |
| `dead` | 连接被拒 / socket 不存在，且设备锁可能仍被持有 | `ECONNREFUSED`/`ENOENT` |
| `failed_latched` | STATUS 回 `state=FAILED` / `failed=1`，或任何命令回 `ERR FAILED latched` | daemon 协议 |
| `watchdog_reported` | RUN 回包含 `ERR WATCHDOG` | daemon per-task watchdog |

`--probe-timeout` 必须大于最长合法任务（默认 30 s，远大于整层 ~5 ms 与 2 s per-task 门）。
把超时设得比真实任务短会把正常长任务判成挂死，这是使用者要守的唯一前提。

## 3. 恢复阶梯（用户已定）

| 级 | 动作 | 设备写入 | 权限 | 通过谓词 |
|---|---|---|---|---|
| 1 | 停 daemon（QUIT → SIGTERM → SIGKILL 该 socket 的 pid），取双锁，跑厂商基线 | 只读（基线一次推理） | 无 | 基线 exit 0 **且** checksum == `0x15ad8318e64ce586` |
| 2 | **默认不执行**（`halt / hw_reset_disabled`）；只有显式 `--unsafe-hw-reset` 才执行**一次**复位命令（默认 `rknn-smi reset -t hw -d 0`），再跑基线 | 是（唯一写入） | root | 同上 |
| 3 | 都不通过 ⇒ 记 HALT 并退出 | 无 | — | 不自动重试、不重跑实验 |

第 2 级为什么默认关（2026-12-13 真机证据，`results/2026-12-13-watchdog-reset/`）：

- 驱动直接拒绝：`pcie-rkep 0000:02:00.0: reset controller not support`（PERST 是 GPIO，不归驱动管），
  所以这条命令在这块卡上永远失败；
- 失败前它已经跑过 `deinit`：每设备代理退出、卡侧固件丢失（`Device boot state: 0xffffffff`）；
- 服务重启、`unbind → SBR → bind`、只断卡的辅助供电，三者都救不回来；只有让卡掉到冷态并重新探测
  才恢复，最终判据仍是基线 checksum。

一个必须记住的假失败：`rknn3_startup` 把 `pcie_upgrade_tool … -reset` 的失败也算进退出码，
所以固件其实已下载成功时它同样打印 `Failed to load` / `0 succeeded, 1 failed`；
判定只能用 `Device boot state: … success: 1` + 基线 checksum，不能用它的退出码或计数。

失败即停的细节：

- 复位命令非零退出**不算复位**（`RESET-PATH-STATIC-REVIEW.md` §4：复位是否发生、失败在哪一层，尚未确定）；
- `rknn-smi` 的退出码是返回值按位或，取不到归因时只记录原始 rc 与输出尾部；
- 恢复成功只以基线 checksum 为准，不用"复位后能装载"代替；
- 锁被别的实验进程持有时不动它（`lock_busy`），只报告 holder。

## 4. 预算与权限（用户已定）

- 第 2 级默认关闭，`--unsafe-hw-reset` 才启用（见上）；
- 每个恢复事件最多 1 次硬件复位；看门狗生命周期内最多 `--max-resets`（默认 1）次，**计尝试**，
  持久化在 `<state-dir>/state.json` 的 `resets`，看门狗重启不补充；
- 只有 `--clear-budget`（确认设备已好之后的运维动作）能把预算归零；
- 默认复位命令要求 euid 0：本机 sysfs `/sys/bus/pci/devices/0000:02:00.0/reset` 与
  `/dev/pcie-rkep-0000:02:00.0` 都是 root-only，当前会话 sudo 被 no-new-privileges 挡住。
  非 root 时记 `no_privilege` 并停，不假装成功；显式 `--reset-cmd` 由调用方自行安排权限。

## 5. 锁纪律

设备步骤前取两把锁：`/tmp/rk1828-device.lock`（`specs/load-contract.md` §11 的实验闸门）
与 `<repo>/.rk1828-device.lock`（daemon 的设备归属）。取不到即 `lock_busy`：
本工具**不删锁、不抢锁、不绕过**；杀掉自己监管的 daemon 不算绕过（内核释放 flock，下一步照样老实取锁）。
外来的持锁进程一律只报告、不杀。

## 6. 证据

`<state-dir>/watchdog.jsonl` 一事件一行 JSON（`ts`/`event`/`rung`/`action`/`result`/`verdict`），
`state.json` 记预算与 `last` 判定；基线日志落到 `<state-dir>/health/`。
默认 `--state-dir /tmp/rk1828-watchdog`（可用 `RK1828_WATCHDOG_DIR` 覆盖）。

## 7. 运维命令

    tools/rk1828_watchdog.py --status                  # 一次探测，退出码 0 健康 / 3 异常
    tools/rk1828_watchdog.py --recover                 # 跑一次阶梯
    tools/rk1828_watchdog.py --supervise --interval 5  # 常驻：每隔 N 秒探测，触发即阶梯
    tools/rk1828_watchdog.py --clear-budget            # 设备确认恢复后清预算

常驻形态建议以 root 运行（否则第 2 级永远停在 `no_privilege`）。
`--dry-run` 只走判定与门禁（权限、预算、锁）不执行任何设备步骤，返回的是"会停在哪一级"而不是计划书。

## 8. 不做的事（非目标）

- 不自动重跑失败的实验、不撤销已归档证据；
- 不把 `ERR WATCHDOG`/健康失败 解释成数值结论；
- 不在客户端里偷偷复位：实验进程看到的仍是错误，复位只由看门狗进程执行并经证据落盘；
- 不刷固件、不改 `pcie_upgrade_tool` 路线；
- 不宣称复位/恢复能力已真机验证——见 §9。

## 9. 已验证与未验证

已验证（离线，无设备调用）：探测分类、阶梯顺序、失败即停、预算跨重启持久化、锁纪律、
非 root 的 `no_privilege`、证据格式；集成用例用真 `--offline-test` daemon 完成
"杀进程 → 判 dead → 第 1 级 → 重启 → 健康"全链。

已验证（真机一次，2026-12-13，`results/2026-12-13-watchdog-reset/`）：uid 1000 下
`rknn-smi reset -t hw -d 0` 返回 rc=255、无输出；strace 显示它死在
`open("/dev/pcie-rkep-0000:02:00.0") = EACCES`，**一次 ioctl 都没发出**（其日志 `/var/log/rknn-smi.log`
也是 root-only，所以"无输出"是预期的）。前后厂商基线均 `0x15ad8318e64ce586`，设备状态未改变。
结论：**非 root 没有硬件复位入口**，第 2 级的 `no_privilege` 门是正确且必要的；
这也解释了历史三次 reset 都以非零退出的记录。

已知wart（不在本工具内修，记录在案）：`tools/rknn3_daemon.py` 的 `start()` 不保留 `Popen`，
跑测试时会打出 `ResourceWarning: subprocess ... is still running`。那是**有意分离**的 daemon 进程，
不是泄漏的僵尸；看门狗每次恢复最多多一个被 detach 的句柄，不影响判定，也不改这个共用启动器。
集成用例为了用真 daemon，会短暂占用仓库根 `.rk1828-{daemon,device}.lock`（daemon 自己的约定，
两个文件都在 .gitignore 内）；offline daemon 在零槽阶段不取设备锁，不触达设备。

已验证（root，2026-12-13，同一目录）：`rknn-smi reset -t hw -d 0` **不可用**——
驱动报 `reset controller not support`，命令返回 rc=255 并打印 `Failed to hardware reset device 0`；
而失败前的 `deinit` 已让每设备代理退出、卡侧固件丢失。`RESET-PATH-STATIC-REVIEW.md` §5 的三条未知
因此被收窄为一条可执行结论：**这台机器的硬件复位不是恢复手段，恢复只能靠冷态上电**。

仍未验证：`rknn-smi reset -d 0`（默认路径，历史三次失败）在 root 下是否也落在
`reset controller not support`；sysfs `/sys/…/reset`（`reset_method=bus`）在**故障态**下
能否替代冷态上电（本次 SBR+bind 无效，但那是在固件已丢、且未重新探测的组合下做的）。
