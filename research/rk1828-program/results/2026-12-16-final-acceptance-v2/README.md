<!-- claims-header -->
> 本文件仅记录 2026-12-16 `15:54:24` 冷启动（Boot #4）首次装载原始数据与 `5.668 s` SD 挂载超时观测，不构成项目结论。经核实的论断以 `CLAIMS.md` 为准。

# 2026-12-16 Boot #4 冷启动固件装载与 `fs_mount_oneshot` 时序记录

- 冷启动时间（`uptime -s`）：`2026-12-16 15:54:24`，`rknn3.service` 处于 `disabled` 与 `inactive`，`ps_pre_fw_load.txt` 与 `ps_after_fw_load.txt` 均确认零厂商主机进程。
- `fw_loader_report.json`：自写 `tools/rk1828_fw_loader.py` 从冷上电 MaskROM 完成两阶段 RAM 装载（`already_loaded: false`，`stage1_performed: true`，`BAR0 + 0x58000 == 0x524b4550`，`submode == 0x0020`），二次幂等调用返回 `already_loaded: true`。
- `runner.log`：装载后 `600 ms` 发起 `OP_CONTEXT_INIT`（卡侧运行约 `1.27 s`～`6.27 s`），早于卡侧 RT-Thread 主线程 `00:05.668` 结束 `5.000 s` SD 挂载等待（`fs_mount_oneshot -116`）并启动 `NNService` 的时刻（单次 `+250 ms` 重绑发生在 `1.52 s`），因此 `seq = 0` 等待 `5.0 s` 超时后经 `type = 2` 硬件销毁屏障安全释放 `vid = 1`（`BAR0` 的 `err_event` 全 32 字节保持 `0x00`，`vid = 1` 环头 `init = 0, ack = 0`）。
- 修复后在同一零厂商冷启动（`2026-12-16 15:54:24`）接续执行 `results/2026-12-16-final-acceptance-v3/`。
