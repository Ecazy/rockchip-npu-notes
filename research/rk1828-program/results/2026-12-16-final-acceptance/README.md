<!-- claims-header -->
> 结论以 `research/rk1828-program/CLAIMS.md`（`C-1877`）为准；本目录保留第 3 次断电冷启动首次运行 `tools/rk1828_fw_loader.py` 的原始证据。

# 2026-12-16-final-acceptance（阶段 D4 自有固件装载器首次冷启动成功与 `APPRDY`/`NNService` 注册时序定位）

- **自有固件装载成功（零厂商主机进程）**：`fw_loader_report.json` 记录 `tools/rk1828_fw_loader.py` 从冷态 MaskROM 独立完成两阶段 RAM 装载与 `MemBoot`（总耗时 `728.11 ms`，`BAR0 + 0x58000 == 0x524b4550`、`submode == 0x0020`、`BAR2 + 0x40000` `ulog` `0x52424248`，`err_event` 32 字节全 `0`），二次幂等调用返回 `already_loaded = true`。
- **冷启动 `APPRDY` 与 `NNService` 注册时序**：`rknnsmi_init_thread_entry` 在卡侧启动约 `0.670 s` 即置位 `APPRDY`（`0x0020`），早于应用层 `NNService` 向 `cc_msg` 注册 `service_id = 2`。在未静置直接 `< 1 ms` 进程内发起 `type = 3 <2, 1, 1>` 时绑定早于注册导致首包等待超时，随后 `vid = 1` 经硬件销毁屏障干净回收。
- **同次零厂商启动下全量 8 负载验证与跑后健康**：在同一冷启动周期（未执行过任何厂商装载器或代理）静置后，MobileNet（`0x15ad8318e64ce586`）、自产 S0（`X1.bin`、`X2.bin`）及阶段 E1 全部 5 个异构模型均在 `vid = 1` 下 `100%` 逐字节等于厂商；最后拉起 `rknn3_transfer_proxy` 跑后厂商健康检查 `health-post.log` 命中 `0x15ad8318e64ce586`。因人工只读诊断误读 `BAR4`（`resource = 3`）使 `err_event[0x19]` 增加 `4`（见 `C-1862`），已在 `rk1828_fw_loader.py` 补入 `600 ms` `NNService` 就绪静置并在 `RkepTransport.send_chunks` 补入 `seq = 0` 自动重绑保护，保留本目录原貌并在 `2026-12-16-final-acceptance-v2` 执行单次无中断终验。
