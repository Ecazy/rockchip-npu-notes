<!-- claims-header -->
# P2-D NBUF 最简验证程序：离线生成与机器码审计

本目录仅包含 P2-D 纯离线产物；未上卡、未加载固件、未修改默认提交路径或 Gate 验收条件。所有记录均为 `hardware_verified=false`，不代表实机验证通过，也不计入 Gate 4B。

## 独立归档

每个验证项单独归档，避免两个未独立验证的访问路径相互证明：

| 目录 | 能力 | 证据等级 | 前置观察依赖 | 覆盖场景 |
|---|---|---|---|---|
| `N0/` | DRAM DPU Copy 基线 | `verified_device_existing`（既有实机证据；本目录仍为离线审计） | 无 | normal / poll_timeout / abnormal |
| `N1/` | `WR_DPU` 写 NBUF | `vendor_static` | 仅 `N2`（单向；N2 不依赖 N1） | normal / poll_timeout / abnormal |
| `N2/` | LSU path 3 读写 NBUF | `vendor_static` | 无 | normal / abnormal（无轮询路径） |
| `N3/` | `RD_DPU` 读 NBUF | `provisional_assumed`（假设能力，待实机验证） | 仅 `N2`（单向） | normal / poll_timeout / abnormal |

每个目录包含：`<case>.image.bin`（RV32 镜像）、`<case>.code.bin`、`<case>.asm`、`<case>.disasm.txt`、`metadata.json`、`audit.json`。`manifest.json` 记录独立归档索引与哈希。

## 四项约束检查

1. **地址隔离**：NBUF 与 DRAM 影子使用相同本地偏移 `X`，DRAM 影子预置 `SHADOW_SENTINEL`（`0x5A5AA5A5`），NBUF 使用独立存储；模拟审计检查 NBUF 目标校验和匹配源/模式，同时 DRAM 同偏移影子保持哨兵且未被写入；N2/N1/N3 均另用外部存储检查确认。
2. **资源完整性**：测试偏移/大小/guard 参数在异常入口被校验（`X >= 256`、`X+size+256 <= 0x48000`）；NBUF 数据两侧各有 256 B guard 区，程序初始化并回读校验哨兵（`0xA5A55A5A`）；离线外部审计确认 bank 9～11（`0x48000..0x5FFFF`）以及目标/guard 区以外 NBUF 字节保持初始 `0xCC`。
3. **状态恢复**：共享 `cleanup` 路径在 normal、poll timeout、abnormal 三类退出上均写回 DDMA 默认值（`AXI_SEL=0x2AAA4`、`ADDR_SEL=0`、`ADDR7=0`），再写诊断块并触发完成信号；模拟器同时核对最终实际 DDMA 状态；N0/N1/N3 覆盖轮询超时路径，四项均覆盖 abnormal 参数路径。
4. **独立判据**：诊断格式固定 128 B，校验 magic/version/case/evidence/flags/cleanup/restore/checksum/flags；`N2` 不依赖 `N1`/`N3`，`N1`/`N3` 仅以 `N2` 为单向观察者；N3 始终带 `ASSUMED_CAPABILITY` 标志与 `provisional_assumed` 等级，所有 verdict `hardware_verified=false`。

## 离线审计结果

四项目录的静态反汇编/模拟审计均为 `offline_audit_ok=true`；这只是离线契约、机器码解码和模拟数据流通过，硬件状态仍为“待验证”。

- `N0`: 代码 1,548 B；normal、poll_timeout、abnormal 均通过（`hardware_verified=false`）。
- `N1`: 代码 2,024 B；normal、poll_timeout、abnormal 均通过（依赖 N2 单向观察，待硬件验证）。
- `N2`: 代码 1,108 B；normal、abnormal 通过（该程序无轮询路径）。
- `N3`: 代码 2,012 B；normal、poll_timeout、abnormal 均通过（`provisional_assumed`，待硬件验证）。

详细判定见各目录 `audit.json`；契约与用法见 `specs/raw-direct-firmware-abi.md` §3.6 及 `CLAIMS.md` C-1892～C-1895。
