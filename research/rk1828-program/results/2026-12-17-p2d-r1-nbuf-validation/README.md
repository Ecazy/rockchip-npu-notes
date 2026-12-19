<!-- claims-header -->
# P2-D-R1 NBUF 最简验证程序：离线修正与独立归档

本目录是 P2-D-R1 纯离线修正归档；未上卡、未加载固件、未修改默认提交路径、地址掩码或 Gate 条件。所有记录 `hardware_verified=false`，不代表硬件验证通过，也不计入 Gate 4B。

旧版 P2-D 归档保留在 `../2026-12-17-p2d-nbuf-validation/`（v1，存在已确认的 CSR 完成判据/超时恢复/地址校验缺陷），不被本目录覆盖；本目录为独立的 R1 v2 修正版，不作为旧记录的事后改写。

## R1 修正摘要

- **R1 CSR 完成判据与 ACK**：post-kick 轮询与 Gate 1 L1 `_emit_poll` 一致：`0` 与 busy `(csr & 0x80000300)==0x80000000` 都继续等待；只有非零非 busy（如 `0x80000100`）完成，并执行两笔 ACK：`0xFFF00040=0x007FFFFF`、`0xFFF00804=1`。kick 前 readiness poll 采用 pre-submit 语义（`0` 直接通过，busy 等待，非零非 busy ACK 后通过）。
- **R2 模拟器延迟提交与任务状态**：kick 只登记 pending task，只有轮询确认完成时才执行部署的数据拷贝；busy/0 期间不会提前提交。模拟器在 pending 期间拒绝任何 DDMA 路径/基址寄存器写并记录 `PATH_CHANGE_WHILE_ACTIVE`。
- **R3 三类退出状态**：
  - 正常完成：`task_state=completed (1)`，`restore_performed=1`，执行默认 DDMA 恢复；
  - 启动前参数异常：`task_state=not_started (0)`，`restore_performed=1`，未启动任务，可安全恢复；
  - post-kick 轮询超时（持续 0 或持续 busy）：`task_state=timeout_unknown (2)`，`restore_performed=0`，**不写 DDMA 恢复寄存器、不宣称安全恢复**，诊断使用 `TIMEOUT_FINAL_MAGIC` 而非 `CLEANUP_MAGIC`。
- **R4 地址/对齐/溢出/重叠校验**：在读取 arg 前校验 arg 指针；在任何结果写入前校验结果块地址；对 image/arg/result/src/dst/shadow 六个范围做无溢出对齐/边界/两两重叠检查；NBUF 边界用 `size <= 0x48000 - X - 256` 减法检查避免 32 位加法溢出。地址安全失败进入 `fatal_no_diag`，不通过未验证结果地址写诊断，只安全恢复默认状态并触发完成信号。
- **R5 Gate 1 Copy 对齐**：N0 初始化前缀与 DPU/RDMA 描述符寄存器写序列（含动态 word5/word6、`DPU+0x30` 在前、`DPU_RDMA+0x54` 在后、kick=24、post ACK）逐项对齐 `NPU_INIT_PREFIX_EVENTS` + Gate 1 Copy 模板。
- **R6 独立重生成归档**：四份镜像、反汇编、模拟审计、独立子目录归档全部重新生成。

## 独立归档

| 目录 | 能力 | 证据等级 | 单向依赖 | 本轮场景 |
|---|---|---|---|---|
| `N0/` | DRAM DPU Copy 基线 | `verified_device_existing` | 无 | normal、normal_busy_busy、abnormal、poll_timeout_zero、poll_timeout_busy、地址安全负控 |
| `N1/` | `WR_DPU` 写 NBUF | `vendor_static` | N2 | 同上 |
| `N2/` | LSU path3 读写 NBUF | `vendor_static` | 无 | normal、normal_busy_busy、abnormal、地址安全负控（无轮询路径） |
| `N3/` | `RD_DPU` 读 NBUF | `provisional_assumed` | N2 | normal、normal_busy_busy、abnormal、poll_timeout_zero、poll_timeout_busy、地址安全负控 |

每个目录包含 `<case>.image.bin`、`<case>.code.bin`、`<case>.asm`、`<case>.disasm.txt`、`metadata.json`、`audit.json`；`manifest.json` 记录独立归档索引与哈希（`protocol_revision=P2-D-R1`, `diagnostic_version=2`）。

本轮代码大小：N0 2452 B、N1 2980 B、N2 1912 B、N3 2968 B。四项 `offline_audit_ok=true`、`bundle_independence_ok=true`；全部 `hardware_verified=false`。

`N3` 始终保持 `provisional_assumed` 与 `ASSUMED_CAPABILITY`；本归档不改变 Gate 4A PASS、Gate 4B 原始失败记录、Gate 4C 暂缓及 NBUF 实际读写待验证状态。契约详见 `specs/raw-direct-firmware-abi.md` §3.6 与 §3.7、`CLAIMS.md` C-1896～C-1900。
