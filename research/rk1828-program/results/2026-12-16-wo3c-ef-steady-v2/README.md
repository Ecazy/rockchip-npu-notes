<!-- claims-header -->
> 结论以 `research/rk1828-program/CLAIMS.md` 为准；本目录保留第二轮稳态回归尝试原始记录。

# 2026-12-16-wo3c-ef-steady-v2（第二轮稳态回归尝试：`/tmp` 粘滞目录 `O_CREAT` 权限保护退出，0 次设备打开 / 0 次 BAR 写）

- `Pre-Health` 厂商基准健康检查通过（`0x15ad8318e64ce586`）。
- `_acquire_client_mutex()` 对已存在且归属 `maoyu` 的 `/tmp/rk1828-host-client.lock` 使用 `O_CREAT` 打开，触发 Linux `fs.protected_regular` 返回 `PermissionError`，在打开 `/dev/pcie-rkep*` 前安全退出。改为与 `tools/rk1828_device_lock.py` 一致的无 `O_CREAT` 优先打开逻辑后在 `2026-12-16-wo3c-ef-steady-v3` 重跑。
