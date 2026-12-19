<!-- claims-header -->
# P2-E 独立主机验证入口：离线回归归档

本目录为 P2-E 主机验证入口的纯离线回归归档；未上卡、未加载固件、未修改默认提交路径/地址掩码/Gate 条件。所有记录 `hardware_verified=false`，不代表 NBUF 实机访问或 RoPE 实机计算已验证。

入口实现：`tools/rk1828_nbuf_host_validation.py`（单 case 独立归档，`--offline`/`--live` 必须显式二选一）。本目录四份离线记录由 `OfflineValidationDevice` 驱动，复用现有 P2-D-R3 机器码模拟器但不扩展其建模；离线设备按 `N0 -> N2 -> N1 -> N3` 单独执行并各自写入 `request.json`、`result.json`、`diagnostic.bin`、`README.md`。

## 关键契约

- **R3 镜像校验**：加载 `results/2026-12-17-p2d-r3-nbuf-validation/` 的 `manifest.json`，校验该 case 全部文件 SHA256、`protocol_revision=P2-D-R3`、`diagnostic_version=2`、`hardware_verified=false`、`bundle_independence_ok=true`；任一不符在分配/提交前失败。
- **请求与诊断绑定**：`request.json` 记录完整 case/core/seed/size/offset/poll_limit/guard/case 期望校验和、镜像/代码哈希、各缓冲区局部地址、arg block 哈希与 `request_id`；提交前清空 128 B 结果/诊断块；结果只用完整 `expected_seed/size/offset/poll_limit/source_readback_shadow_checksums` 调用 `host_resource_lifecycle_decision()`，不接受仅靠内部自洽诊断的通过。
- **异常资源生命周期**：
  - 预检/分配/写入或提交前失败：不提交，释放已分配缓冲区，`resource_state=released`；
  - 提交异常、Job 未确认完成、读回异常或诊断验证失败：不释放、不复用，`resource_state=quarantined`；
  - 仅完整验证成功且外部源/shadow/destination guard/destination payload/result-cleared 检查全通过时释放缓冲区，`resource_state=released`。
- **外部期望绑定回归**：对 N0～N3 正常诊断做 `test_offset += 256`、`poll_limit += 1` 语义合法篡改时，R3 裸内部一致性判定会接受；P2-E 主机入口因传入完整 `expected_*` 而拒绝，并进入 `quarantined`。提交前用陈旧结果块填充的回归确认入口会先清零结果块。

## 离线回归结果

`manifest.json` 记录四份独立离线记录的文件哈希：N0/N2/N1/N3 全部 `validation_success=true`、`engine_state_known=true`、`may_reuse_resources=true`、`resource_state=released`、`hardware_verified=false`。测试 `tests/test_p2e_nbuf_host_validation.py` 另覆盖 manifest/镜像篡改拒绝、语义合法诊断篡改拒绝并隔离资源、post-kick 超时与提交异常隔离资源、预检布局失败不提交并释放、陈旧结果块清零以及 CLI 单 case 归档。

## 实机布局预检发现（尚未上卡）

- R3 N0 不访问 DRAM shadow，主机入口可为其选择安全的未占用 NBUF offset；在模拟 live 堆基址 `0x80000` 的预检回归中 N0 仍可正常通过。
- R3 N1/N2/N3 程序把 DRAM shadow 地址与 NBUF `test_offset` 绑定为同一参数 `a4`，要求 DRAM shadow 局部地址位于 `0x100..0x47F00-size`。实机 RAW alloc 观察到的堆局部地址约 `0x80000+`（如 Gate 4A 的 `0x80100`），主机入口因此在提交前以 `SHADOW_OFFSET_EXCEEDS_NBUF_WINDOW` 失败关闭并释放缓冲区，而不会用未分配/低地址内存冒险。要在实机执行 N2/N1/N3，需另行批准并实现将 DRAM shadow 地址与 NBUF offset 解耦的最小参数扩展；本轮未改 R3 镜像与程序。
- 因此当前可评估的实机首步只有 N0；N2/N1/N3 需解决上述布局约束后再按独立归档顺序推进。Gate 4C 继续暂缓。

契约与证据边界见 `specs/raw-direct-firmware-abi.md` §3.9.5、§3.11 与 `CLAIMS.md` C-1908～C-1910。
