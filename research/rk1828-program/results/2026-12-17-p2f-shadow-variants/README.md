<!-- claims-header -->
# P2-F shadow 解耦变体：独立离线归档

本目录为 P2-F 独立 DRAM shadow 解耦变体的离线机器码审计归档；不修改 P2-D-R3 原始镜像/归档，不改变 Gate 条件。所有记录 `hardware_verified=false`（本目录为离线归档；实机结果见独立目录 `results/2026-12-17-p2e-live-N2-D/`、`N1-D/`、`N3-D/`）。

## 关键边界

- `N1-D`/`N2-D`/`N3-D` 将 NBUF `test_offset` 与 DRAM shadow 地址解耦：
  - NBUF offset 固定/独立选择（本变体为 `0x10000`）；
  - DRAM shadow 由 arg `+0x28` 传入独立的高地址已分配缓冲区（离线模拟 `0x28000`，live 为 RAW 分配地址）。
- 诊断 flags 增加 `FLAG_SHADOW_INDEPENDENT` 与 `FLAG_ALIAS_ISOLATION_UNVERIFIED`；正常判定码为 `OFFLINE_AUDIT_PASS_ALIAS_UNVERIFIED` / `OFFLINE_AUDIT_PASS_PROVISIONAL_ALIAS_UNVERIFIED`。
- metadata/manifest 显式记录 `shadow_mode=independent_dram`、`same_offset_alias_isolation=unverified`；该变体只验证对已分配 DRAM shadow 的数据路径隔离，**不能证明未发生 DRAM `test_offset` 同偏移别名访问**，也不得替代原始 R3 N1/N2/N3 的同偏移隔离验收标准。
- 保留原始 R3 归档 `results/2026-12-17-p2d-r3-nbuf-validation/` 及其 manifest/镜像哈希不变。

## 内容

- `N2-D/`：LSU path3 NBUF 读写 + 独立 shadow 数据路径；
- `N1-D/`：`WR_DPU` 写 NBUF + LSU 读回观察（单向依赖 `N2-D`）；
- `N3-D/`：`RD_DPU` 读 NBUF → DRAM 输出（单向依赖 `N2-D`，保持 `provisional_assumed` 资产标记）。

每项目录含 `image.bin`、`code.bin`、`asm`、`disasm.txt`、`metadata.json`、`audit.json`；`manifest.json` 记录格式 `rk1828-p2f-shadow-offline-validation-v1`、`protocol_revision=P2-F`、`same_offset_alias_isolation=unverified`。测试见 `tests/test_p2f_shadow_variant.py`；设计见 `specs/p2f-shadow-decoupling.md`；claims 见 `CLAIMS.md` C-1912、C-1913、C-1914。
