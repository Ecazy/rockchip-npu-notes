<!-- claims-header -->
# P2-D-R3 NBUF 最简验证程序：入口异常出口与主机生命周期判定修正后的独立离线归档

本目录是 P2-D-R3 纯离线修正归档；未上卡、未加载固件、未修改默认提交路径、地址掩码或 Gate 验收条件。所有记录 `hardware_verified=false`，不代表硬件验证通过，也不计入 Gate 4B。

旧版归档保持原样、不被本目录覆盖：
- `../2026-12-17-p2d-nbuf-validation/`：P2-D v1，历史缺陷记录；
- `../2026-12-17-p2d-r1-nbuf-validation/`：P2-D-R1，中间历史记录；
- `../2026-12-17-p2d-r2-nbuf-validation/`：P2-D-R2，保留为中间记录，其入口异常出口与生命周期判定缺口已由 R3 修正（R1/R2 归档文件哈希在 R3 生成前后比对不变）。

## R3 修正摘要

| 修正项 | 实现与证据 |
|---|---|
| R3-1 入口 readiness 确认前的失败不得修改 DDMA | `fatal_no_diag` 现在只跳到 `finish_signal_spin`：不写 DDMA 配置、不执行恢复、不写结果/诊断；所有地址/对齐/溢出/重叠校验失败均在此路径。功能参数检查（magic/case/guard/poll_limit）移到入口 readiness 确认之后，因此“错误 magic + 持续 busy”走 `cleanup_readiness_timeout_unknown`（`existing_unknown`、无恢复、无 DDMA 写），而不是 `cleanup_prestart`。代码中 `cleanup_prestart` 仅用于 readiness 已确认后的启动前功能异常。 |
| R3-2 组合负控覆盖非法参数与既有任务 busy | 四项目录均新增 `param_invalid_result_existing_busy` 与 `abnormal_existing_busy`：模拟器设置 `existing_task_active=True` 并以持续 busy 驱动；前者要求 `fatal_no_diag` 无结果/诊断写入且无任何 DDMA 寄存器写，后者要求诊断 `status=readiness_timeout`、`task_state=existing_unknown`、`restore_performed=0`、restore 字段全 0、`TIMEOUT_FINAL_MAGIC`、`ack_performed=0`、无 DDMA 写。两场景均无 `PATH_CHANGE_WHILE_ACTIVE` 故障，既有任务状态保持 `existing_task_at_exit=true`。 |
| R3-3 完整生命周期判定共享正常完成证据 | `host_resource_lifecycle_decision()` 直接调用 `evaluate_diagnostic(..., scenario="normal")` 作为唯一成功判据，并补齐正常完成一致性检查：case/version/status/stage/exit_path、task_state/restore_performed、三个 restore 字段与 `CLNP`、各 case ACK（N0/N1/N3 要求 1，无 DPU kick 的 N2 要求 0）、guard_bytes、size/offset 对齐与 NBUF 边界、poll_limit/poll_iters/last_csr 关系、bounds/guard/shadow/readback、source/readback/shadow 校验和、N0 非适用 guard/shadow 固定值、保留字段与证据/flags。支持外部传入 `expected_seed`/`expected_size`/`expected_offset`/`expected_poll_limit` 与期望校验和；未传入时仍按诊断内 seed/size 重算模式与 shadow 校验和校验内部一致性。 |
| R3-4 引擎状态已知与数据验证成功分离 | 只有完整正常完成判定通过时 `validation_success=true`、`may_reuse_resources=true`。任务完成/异常退出路径与 restore 标记/公共字段一致但数据检查失败（如 guard_ok 被篡改）时，`engine_state_known=true` 但 `validation_success=false` 且保守禁止复用。restore 字段、任务状态或清理标记不一致时 `engine_state_known=false`。post-kick 超时/入口就绪超时/fatal 无诊断仍禁止判定成功与复用。 |
| R3-5 逐字段篡改回归 | 对 N0～N3 正常诊断块逐 32 位字段做“内部不一致/非法值”篡改（含 restore_axi=0、guard_ok=0、ack_performed 错误值），生命周期判定均拒绝 `validation_success` 与 `may_reuse_resources`；语义合法且内部自洽的字段篡改（如 `test_offset += 256`、`poll_limit += 1`）只有在传入外部 `expected_*` 时才被拒绝，见下方证据边界。`evaluate_diagnostic()` 的既有场景判据保持通过。 |

## 保留的 R2/R1 修正

NBUF 边界减法下溢修正与临界回归、合法参数下 readiness busy 保护、post-kick 超时不恢复路径、既有任务与本次任务状态分离、CSR `0x7D0` 完成判据与 ACK 对齐、延迟提交模拟、地址/对齐/溢出/重叠校验、N0 Gate 1 Copy 序列对齐、诊断 version 2 和独立归档机制全部保留。

## 独立归档

| 目录 | 能力 | 证据等级 | 单向依赖 | 本轮场景 |
|---|---|---|---|---|
| `N0/` | DRAM DPU Copy 基线 | `verified_device_existing` | 无 | normal、normal_busy_busy、boundary_edge_normal、abnormal、readiness_timeout_busy、poll_timeout_zero/busy、地址安全负控（含 boundary_underflow）、param_invalid_result_existing_busy、abnormal_existing_busy |
| `N1/` | `WR_DPU` 写 NBUF | `vendor_static` | N2 | 同上 |
| `N2/` | LSU path3 读写 NBUF | `vendor_static` | 无 | normal、normal_busy_busy、boundary_edge_normal、abnormal、readiness_timeout_busy、地址安全负控（无 post-kick 轮询路径）、param_invalid_result_existing_busy、abnormal_existing_busy |
| `N3/` | `RD_DPU` 读 NBUF | `provisional_assumed` | N2 | 同 N0/N1 |

每个目录包含 `<case>.image.bin`、`<case>.code.bin`、`<case>.asm`、`<case>.disasm.txt`、`metadata.json`、`audit.json`；`manifest.json` 记录独立归档索引与哈希（`format=rk1828-p2d-r3-offline-validation-v2`、`protocol_revision=P2-D-R3`、`diagnostic_version=2`）。

本轮代码大小：N0 `2588 B`、N1 `3116 B`、N2 `2148 B`、N3 `3104 B`。四项 `offline_audit_ok=true`、`bundle_independence_ok=true`；全部 `hardware_verified=false`，N3 始终保持 `provisional_assumed`。

## 证据边界（独立复核收窄）

- 内部一致性检查只能证明诊断块“自洽且合法”，**不能证明诊断块属于本次请求**。独立复核确认：对 N0～N3 的正常诊断做 `test_offset += 256` 或 `poll_limit += 1` 的单位置语义合法篡改时：
  - 不提供外部期望值（仅传 `case`）：会被内部一致性检查接受；
  - 提供完整外部 `expected_seed/size/offset/poll_limit/checksums`：被正确拒绝。
- 因此后续主机接入（P2-E）必须从原始提交请求生成并传入完整 `expected_*`，并在提交前清空结果/诊断块，防止误用旧结果。R3 的“逐字段篡改拒绝”结论按此边界解释，不外推到“无外部绑定即可证明请求归属”。
- P2-D-R3 作为离线验证阶段收口版本；NBUF 实机访问与 NBUF RoPE 实机计算仍未验证，Gate 4C 继续暂缓。详见 `CLAIMS.md` C-1908。

## 固定前提与上层处理契约

- 进入验证程序前调用方仍应满足引擎空闲前提；入口 readiness gate 在正常初始化前检查 `0x7D0`，持续 busy 时不得断言无既有任务。
- 只有正常完成诊断通过完整一致性校验时才允许判定验证成功并复用资源；RV32 完成通知或 `jr.status==0` 本身不构成成功。
- `host_resource_lifecycle_decision()` 返回 `validation_success`、`engine_state_known`、`may_reuse_resources` 三个独立结论，当前阶段保守地仅在完整验证成功时允许复用。
- 本归档不改变 Gate 4A PASS、Gate 4B 原始失败记录、Gate 4C 暂缓及 NBUF 实际读写待实机验证状态。契约详见 `specs/raw-direct-firmware-abi.md` §3.9 与 `CLAIMS.md` C-1905～C-1907。
