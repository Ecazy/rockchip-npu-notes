# RK1828 控制程序与主机运行时

[返回研究索引](../README.md) · [工作约定](AGENTS.md) · [执行与验收契约](EXECUTION-CONTRACT.md) · [结论台账](CLAIMS.md)

## 选择入口

| 任务 | 先读 | 实现 |
|---|---|---|
| 四核 MoE 下一轮 | [跨语料与跨层复核](docs/moe-corpus-layer-plan.md) | 先复核 layer 0，再验证 layer 1，最后评估调度研究价值 |
| 四核 MoE 基线验收 | [六项底层问题](docs/moe-baseline.md) · [原始 A–G 设计](docs/moe-ep-plan.md) | 现有证据见[台账](CLAIMS.md) C-1930–C-1955 |
| 免容器提交 RV32 与描述符 | [RAW2 固件协议](specs/raw-direct-firmware-abi.md) | [Python 接口](tools/rk1828_raw_device.py) → [主机 C 库](tools/librk1828_raw.c) → [内存态固件补丁](tools/rk1828_raw_fw_patch.py) |
| 使用主机运行时 | [使用说明](docs/host-runtime-usage.md) · [主机协议](specs/host-runtime-protocol.md) | [装载器](tools/rk1828_fw_loader.py) · [客户端](tools/rk1828_host_client.py) |
| 编译与分析容器 | [编译操作手册](docs/ONBOARD.md) · [控制模型](specs/npu-control-model.md) | [程序生成](tools/emit_own_program.py) · [模拟器](tools/rk1828_emulate.py) |
| 检查 NBUF 数据路径 | [隔离判据](specs/p2f-shadow-decoupling.md) | [存储规划](tools/rk1828_storage_planner.py) · [访问契约](tools/rk1828_nbuf_contract.py) · [RoPE 验证](tools/rk1828_rope_nbuf_host.py) |
| 复核结果 | [台账](CLAIMS.md) · [证据索引](CLAIMS-EVIDENCE-INDEX.json) | [Gate 实现](tools/rk1828_raw_verify_gates.py) · [离线测试](tests/) |

## 路线 2 冻结基线

2026-12-17 的 C-1919 记录了可独立交付的计算基线。完整验收仍有缺口。

| 项目 | 证据边界 |
|---|---|
| Gate 1–3、4A | 已通过。覆盖冷启动、数据传输、四核执行、超时恢复、多核异步与 S0 Golden |
| Gate 4B | DRAM 算子通过。原 node2_sram RoPE 数值失败，保留失败记录 |
| Gate 4B-NBUF | 独立替代方案通过。未证明同偏移 DRAM 别名隔离，未替代原 Gate 4B |
| Gate 4C | 发现表全零，在配置探针前停止，带宽统计未完成 |

在有本地证据的工作区，查阅 `results/2026-12-17-route2-compute-baseline/` 和 `results/2026-12-17-route2-final-acceptance/`。复跑前先核对版本、设备授权与验收范围。不要把历史操作手册当作当前执行队列。

## 离线核查

在本目录运行 `python3 -m unittest tests.test_claims_ledger` 检查台账引用。协议与字段定义集中在 [specs](specs/)，历史计划、交接与决策见[归档索引](docs/archive/README.md)。文档中的命令默认以本模块根目录为工作目录。
