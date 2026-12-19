<!-- claims-header -->
> 本文件仅记录 2026-12-16 零厂商冷启动阶段 H 验收证据包原始产物索引，不构成项目结论或终验判定。经核实的论断以 `CLAIMS.md` 为准；最终验收判定归属用户。

# WO-3c 阶段 H 冷启动证据包（`2026-12-16-final-acceptance-v3`）

## 1. 冷启动环境与无厂商进程记录（H1、H2）

- 冷启动时间（`uptime -s`）：`2026-12-16 15:54:24`（`rknn3.service` 为 `disabled` 与 `inactive`）。
- 零厂商进程与零 `librknn3_api` 映射快照：`ps_pre_fw_load.txt`、`ps_after_fw_load.txt`、`ps_post_all_runs.txt`（及同次启动首次装载快照 `../2026-12-16-final-acceptance-v2/ps_pre_fw_load.txt`、`../2026-12-16-final-acceptance-v2/ps_after_fw_load.txt`）。
- 自写固件装载器记录：`fw_loader_report_cold_same_boot.json`（冷态 MaskROM 两阶段 RAM 装载，`already_loaded: false`，`stage1_performed: true`，镜像 `SHA256 = fb911b6d9c33f8fbe74600ab66a28a8fb1e34ef924787cb080273b30fb9da7e5`）与 `fw_loader_report.json`（幂等核验，`already_loaded: true`，`BAR0 + 0x58000 == 0x524b4550`，`submode == 0x0020`，`BAR2 + 0x40000` 的 `ulog` 魔数 `0x52424248` 且 `fs_mount_done == true`）。

## 2. 全模型逐字节比对、100 次连续运行与性能对照（H3、H4、H6）

- 汇总报告：`d4_h_summary.json`（状态 `D4_H1_TO_H4_H6_PASS`）。
- H3 输出比对（全部运行于唯一首客户端 `vid = 1`）：
  - MobileNet 基线：`outputs/mobilenet_out0.bin`（checksum `0x15ad8318e64ce586`，`SHA256 = fc474f327f094446e5137e2a603498802e8b9ae8c74436048b3fa241035693e7`）。
  - S0 自建容器双输入：`outputs/s0_x1_out0.bin`（`cecabe2c⋯⋯ea58`）与 `outputs/s0_x2_out0.bin`（`44859b4f⋯⋯13e4`），与厂商运行时逐字节一致。
  - 阶段 E1 全部 5 个异构厂商编译容器（`conv3x3_w8a8_qdq`、`nup_vendor`、`s5_3in_fp16`、`s1qkv_3out_fp16`、`layerfinal_2in_3out_7m4`）：全部输出与厂商运行时逐字节一致。
- H4 连续 100 次独立运行与零残留审计：`h4_100_runs_detail.json`（`100 / 100` 通过，全部 `vid = 1`，总耗时 `17.103 s`；退出后 `pcie-rkep` 打开句柄数为 `0`、`vid = 1` 环头 `init = 0, ack = 0`、`1 MiB` 一致性缓冲探针正常、`BAR0` 的 `err_event` 全 32 字节为 `0x00`）。
- H6 阶段 F 性能对照归档：`stage_ef_reference_summary.json`。
- 本窗口跑后厂商健康检查：`post_health_summary.json`、`health-post.log`（命中 `0x15ad8318e64ce586`）。

## 3. 厂商服务恢复冷启动核验（阶段 D5 与 H5）

- 冷启动时间（`uptime -s`）：`2026-12-16 16:10:08`（第 5 次整机断电重启后）。
- 恢复核验报告：`h5_vendor_recovery.json`、`health-vendor-recovery.log`、`recovery_device_gate.json`。
- 实测状态：`rknn3.service` 的 `is-enabled == enabled`、`is-active == active`；持锁运行厂商 `rknn3_model_test` 返回 `exit_code == 0`（耗时 `1.172 s`），checksum 命中 `0x15ad8318e64ce586`，证明未在板卡或主机留下破坏性状态。
