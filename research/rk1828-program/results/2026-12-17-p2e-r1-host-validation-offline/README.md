<!-- claims-header -->
# P2-E-R1 独立主机验证入口：离线回归归档

本目录为 P2-E-R1 修正后的纯离线回归归档；未上卡、未加载固件、未修改默认提交路径/地址掩码/Gate 条件。所有记录 `hardware_verified=false`。旧 P2-E 离线归档 `results/2026-12-17-p2e-host-validation-offline/` 保持原样。

## R1 修正摘要

- **诊断块清零实际回读**：提交前写入全零后通过 `dma_read` 实际回读 128 B 结果块并校验全零；读回异常或非零立即禁止提交、释放缓冲区并记录 `RESULT_CLEAR_READBACK_FAILED` / `RESULT_CLEAR_VERIFY_FAILED`。不再用 `getattr(..., all-zero)` 默认值假通过；外部检查使用实际回读确认标志 `result_cleared_verified`。
- **Core/Bank 强匹配**：`_validate_inputs()` 强制 `bank_id == core_id`，不匹配在分配/提交前以 `CORE_BANK_MISMATCH` 拒绝；首轮 N0 默认 Core 0/Bank 0。
- **提交前请求留证与阶段记录**：
  - 构造请求后立即原子写入并 fsync `request.json`；
  - 提交前写入 `phases.jsonl` 阶段 `request.persisted`、`prepare.done`、`submit.enter`，并持久化 `result.json` 提交前快照；
  - 提交后记录 `submit.returned` 或 `submit.error` / `submit.job_not_completed`，最终记录 `result.done`；
  - 若提交期间阻塞，磁盘上仍保留完整请求与提交前阶段。
- **释放错误状态**：所有预检/准备/最终释放路径统一使用 `_release_state()`；`_free_all()` 有错误时记录 `resource_errors` 并置 `resource_state=release_error`（绝不仍标 `released`），最终成功路径释放失败同时置 `ok=false`、`may_reuse_resources=false`。
- **保留原有 HOLD 与隔离策略**：`LiveValidationDevice` 不修改 `RawNpuDevice` 默认 `hold_on_unconfirmed_destroy=True`；提交异常/任务未确认/诊断失败/外部检查失败继续 `quarantined`，不释放不复用。

## 离线回归记录

每项目录含 `request.json`、`phases.jsonl`、`diagnostic.bin`、`result.json`、`README.md`；`manifest.json` 记录文件哈希。N0/N2/N1/N3 四份独立记录均 `ok=true`、`validation_success=true`、`engine_state_known=true`、`may_reuse_resources=true`、`resource_state=released`、`request_persisted_before_submit=true`、`result_cleared_verified=true`、`hardware_verified=false`。

测试 `tests/test_p2e_nbuf_host_validation.py` 覆盖：R3 归档与镜像哈希篡改拒绝、四 case 离线入口/请求绑定/释放、陈旧结果块实际清零与回读失败/非零负控、语义合法 `test_offset+256`/`poll_limit+1` 篡改拒绝并隔离、超时与提交异常隔离、Core/Bank 不匹配拒绝、提交前 request 持久化与阶段顺序、释放失败 `release_error` 前/后路径、预检布局失败不提交并释放、单 case CLI 归档。

## 实机状态

- N0 实机入口问题已按 R1 修正，但按本轮决定继续暂缓执行。
- N1/N2/N3 继续等待 P2-F shadow 解耦与证据边界设计批准；实机布局预检仍对高堆 shadow 地址冲突 fail-closed。
- Gate 4C 继续暂缓；不改 Gate 4A PASS 与 Gate 4B 原始失败记录。

详见 `specs/raw-direct-firmware-abi.md` §3.11、`specs/p2f-shadow-decoupling.md` 与 `CLAIMS.md` C-1909～C-1912。
