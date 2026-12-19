<!-- claims-header -->
# P2-D-R2 NBUF 最简验证程序：边界与就绪状态修正后的独立离线归档

本目录是 P2-D-R2 纯离线修正归档；未上卡、未加载固件、未修改默认提交路径、地址掩码或 Gate 验收条件。所有记录 `hardware_verified=false`，不代表硬件验证通过，也不计入 Gate 4B。

旧版归档保持原样、不被本目录覆盖：
- `../2026-12-17-p2d-nbuf-validation/`：P2-D v1，历史缺陷记录；
- `../2026-12-17-p2d-r1-nbuf-validation/`：P2-D-R1，保留为历史中间记录，其 NBUF 边界减法下溢与 readiness timeout 恢复资格问题已由本 R2 修正。

## R2 修正摘要

| 修正项 | 实现与证据 |
|---|---|
| R2-1 消除 NBUF 边界减法下溢 | 先检查 `offset <= 0x48000 - 256`（即 `offset <= 0x47F00`），确认减法结果非负后再比较 `size <= (0x47F00 - offset)`。`offset=0x47F80, size=0x100` 现在直接进入 `fatal_no_diag`，不再以 `0xFFFFFF80` 下溢通过。 |
| R2-2 保留区临界值回归 | 新增 `boundary_edge_normal`（`offset=0x47E00, size=0x100`，合法抵达 `0x47F00` 保护边界）与 `param_boundary_underflow`（`offset=0x47F80, size=0x100`，侵入 bank 9～11 保留区，非法）。四项目录均覆盖；非法路径无结果/无诊断写入、NBUF 全量未改。 |
| R2-3 readiness 持续 busy 与既有任务模型 | 入口 readiness gate 移到任何 DDMA/NBUF 初始化和描述符写入之前；模拟器新增 `existing_task_at_exit`，与本次任务 `pending_task_at_exit` 分开。`readiness_timeout_busy` 场景以持续 busy 驱动，`existing_task_at_exit=true`、`pending_task_at_exit=false`、`engine_commits=0`、无 DDMA 路径写、NBUF 全量未改。 |
| R2-4 readiness timeout 恢复资格 | 入口 readiness 持续 busy 时本次任务尚未 kick，但无法确认硬件不存在既有在飞任务；因此禁止恢复 DDMA。诊断记录 `task_state=existing_unknown(3)`、`restore_performed=0`、restore 字段全 0、`TIMEOUT_FINAL_MAGIC("TMOE")`、`ack_performed=0`，退出路径 `readiness_timeout`，独立判据为 `OFFLINE_READINESS_TIMEOUT_UNKNOWN_PASS`。模拟器在既有任务活跃期间对任何 DDMA 路径写触发 `PATH_CHANGE_WHILE_ACTIVE`。 |
| R2-5 超时完成信号与主机资源生命周期契约 | 新增 `host_resource_lifecycle_decision()`：RV32 完成通知/`jr.status==0` 仅表示程序已退出；只有诊断满足 `status=pass`、`task_state=completed`、`restore_performed=1`、`cleanup_magic=CLNP` 才允许判定验证成功并复用相关引擎/缓冲区。`timeout_unknown`/`existing_unknown` 时 `engine_state_known=false`、`may_reuse_resources=false`；`fatal_no_diag` 或无效诊断同样禁止判定成功。 |

## 保留的 R1 修正

CSR `0x7D0` 完成判据与 ACK 对齐、延迟提交与任务在飞保护、正常/启动前异常/post-kick 超时状态分离、地址/对齐/溢出/重叠校验、N0 Gate 1 Copy 序列对齐和诊断 version 2 全部保留，仍然启用。

## 独立归档

| 目录 | 能力 | 证据等级 | 单向依赖 | 本轮场景 |
|---|---|---|---|---|
| `N0/` | DRAM DPU Copy 基线 | `verified_device_existing` | 无 | normal、normal_busy_busy、boundary_edge_normal、abnormal、readiness_timeout_busy、poll_timeout_zero/busy、地址安全负控（含 boundary_underflow） |
| `N1/` | `WR_DPU` 写 NBUF | `vendor_static` | N2 | 同上 |
| `N2/` | LSU path3 读写 NBUF | `vendor_static` | 无 | normal、normal_busy_busy、boundary_edge_normal、abnormal、readiness_timeout_busy、地址安全负控（无 post-kick 轮询路径） |
| `N3/` | `RD_DPU` 读 NBUF | `provisional_assumed` | N2 | 同 N0/N1 |

每个目录包含 `<case>.image.bin`、`<case>.code.bin`、`<case>.asm`、`<case>.disasm.txt`、`metadata.json`、`audit.json`；`manifest.json` 记录独立归档索引与哈希（`format=rk1828-p2d-r2-offline-validation-v2`、`protocol_revision=P2-D-R2`、`diagnostic_version=2`）。

本轮代码大小：N0 `2612 B`、N1 `3140 B`、N2 `2172 B`、N3 `3128 B`。四项 `offline_audit_ok=true`、`bundle_independence_ok=true`；全部 `hardware_verified=false`，N3 始终保持 `provisional_assumed`。

## 固定前提与上层处理契约

- 进入验证程序前调用方必须满足引擎空闲前提：入口 readiness gate 在初始化前检查 `0x7D0`；持续 busy 时不能断言“无既有任务”，只能报告 `existing_unknown` 并禁止恢复/复用。
- 诊断 `task_state`：`0=not_started`、`1=completed`、`2=timeout_unknown`（本次 kick 后未知）、`3=existing_unknown`（入口已有任务未知）。
- 只有正常完成诊断可判定本次验证成功；post-kick 超时、入口就绪超时与 `fatal_no_diag` 都必须由上层拒绝当作成功或复用引擎/缓冲区；`fatal_no_diag` 没有诊断块。
- 本归档不改变 Gate 4A PASS、Gate 4B 原始失败记录、Gate 4C 暂缓及 NBUF 实际读写待实机验证状态。契约详见 `specs/raw-direct-firmware-abi.md` §3.8 与 `CLAIMS.md` C-1901～C-1904。
