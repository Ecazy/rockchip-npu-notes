<!-- claims-header -->

# 2026-12-16 — WO-3 阶段 C2 与 C3 独立主机客户端硬件验收归档

对应结论台账条目：`C-1868`、`C-1869`（定义于 `claims/wo3b.md`）。

## 1. 归档内容

- `stage_c_summary.json`：单次持锁连续完成的跑前健康基线、G2（厂商 MobileNet 基线）、G3（自建 `s0.rknn` 容器 `X1.bin` 与 `X2.bin` 双输入逐字节比对）、C3（20 次连续全新进程全生命周期运行）、残留资源占用审计与跑后厂商健康基线完整机器可读摘要（`status = "STAGE_C_ALL_PASS"`）。
- `health-pre.log`、`health-post.log`：窗口前后厂商 `rknn3_model_test` 健康检查原始日志（均命中 `0x15ad8318e64ce586`）。
- `c2_g2_mobilenet/`、`c2_g3_s0_x1/`、`c2_g3_s0_x2/`：阶段 C2 各关原始输出 `output-0.bin` 与会话元数据 `record.json`。
- `c3_20x/run_00/`～`c3_20x/run_19/`：阶段 C3 连续 20 次独立子进程运行的 `output-0.bin` 与 `record.json`。
- 完整分析与前序诊断记录见 `results/2026-12-15-host-r/analysis_wo3b/stage-c-acceptance.md` 及协议规范 `specs/host-runtime-protocol.md`。

## 2. 离线与在线核验命令

- 离线台账与客户端单元测试：
  ```bash
  cd research/rk1828-program
  make ledger
  make test PATTERN="test_host_client.py"
  ```
- 在线硬件验收复现（自动检查 `yanghuan` 进程并经 `tools/rk1828_device_lock.py` 持锁运行）：
  ```bash
  results/2026-12-15-host-r/scripts_wo3b/run_c2_c3_verify.sh <new-run-id>
  ```
