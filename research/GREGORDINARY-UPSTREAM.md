# gregordinary 上游补充：2026 年 11 月快照

- 来源：`gregordinary/rockchip-npu-notes` 默认分支；原文、程序与数据保存在本地 `refs/remotes/source-readonly/gregordinary-head`。
- 固定快照：`178cacaccbe4d04b0d97c1c3f1a300b84b0bdd0f`；与本仓库的共同基线：`b4efde2a0a083bbed2f074ffdf3343bcd8a92cb3`（保留于 `source-readonly/main`）。
- 增量：32 个提交，新增 15 个文件、修改 199 个文件。原始历史没有合入当前分支；本文归纳可复用结论，不替换原笔记，也没有执行上游脚本或复跑硬件测试。

## 优先吸收

下表路径均指向**上游快照**；同路径的本地工作区文件不一定是对应版本。按末尾命令查看原文及其证据链接。

| 主题 | 上游新增证据及适用边界 | 上游文件 |
|---|---|---|
| RK3588 时钟与 DDR 读带宽 | Turing RK1 上，未设置 SPLL 的启动链使 NPU DDR 读带宽约减半，而 `clk_summary` 仍报 702 MHz；同一 NPU 频率请求也不等于同一物理频率。比较带宽或 offload 临界点时，应记录 bootloader 并实测读带宽和 NPU 时钟，而不是只记请求频率。 | `perf/boot-loader-read-rate.md`、`perf/clock.md`、`perf/benchmarks.md` |
| BO 大小、同步与所有权 | `rocket` 的 `PREP_BO`/`FINI_BO` 成本跟分配大小走。在一组 resident FP16 K-accumulation 对照里，按活跃 tile 缩小输出 BO 后，跨 worker 的同步总计由 127 ms 降到 15 ms；这不是墙钟节省 112 ms。只读输出可减少同步的结论不适用于 CPU 写哨兵或原地激活的输出，也不是厂商驱动的同步契约。 | `perf/bo-sync-cost.md`、`encodings/k-accumulation.md` |
| 量化 prefill 与 MoE | 上游把流式路径的每微批反量化与 native pack、驻留路径的 RAM/IOVA 预算、MoE 每个专家拿到的行数分开测。`ROCKET_QUANT_RESIDENT=auto` 在八个 `Q4_K_M` 模型的 pp512 上达流式默认路径的 1.33–1.57 倍，但不是所有模型都处于这个区间。MoE 的派发门槛应以这些构建的策略参数理解，不是硬件常数。 | `perf/quant-prefill-microbatch.md`、`perf/moe-placement.md`、`TUNING.md` |
| Attention、解码与端到端口径 | Attention 的 host gather/scatter、QK/PV 提交串链与上下文长度都会移动 crossover；不能只比较 GEMM。驻留权重的 Llama 解码数据对比的是 **NPU 端 GEMV 部分**与 **CPU 整 token**，不是 NPU 端到端 token 加速。 | `perf/attention-offload-crossover.md`、`perf/decode-gemv.md`、`perf/device-vs-host-split.md` |
| DPU 重排与 RK3576 跨提交状态 | RK3588 的 DPU-only transpose 新增单 atom 的逐位验证，未证明多 atom 可套用。RK3576 有另一条独立证据：H96 MAX M9 上，部分输出级写宽于 1 字节的元素可使下一次提交不落输出，即使来自另一进程；完成状态和结果正确应分开验收。 | `encodings/dpu-transpose.md`、`chips/rk3576-hazards.md`、`chips/rk3576-validation.md` |
| 算子与复跑资料 | 上游单列了 RKNN LUT 捕获、RK3576 W8A8 与整图、RK3588 验证记录，也增加了 Whisper decoder 测量等数据。读取时区分寄存器捕获、硬件实测和端到端测量。 | `lut-rknn-capture/README.md`、`perf/rk3576-w8a8-llm.md`、`perf/rk3576-graph.md`、`chips/rk3588-validation.md`、`perf/data/README.md` |

## 对本仓库的用处

1. **RK3588 性能对照**：优先核对时钟、读带宽、BO 分配尺寸和 CPU 是否写输出；报告分别列出 host 打包、同步、提交/等待、设备计算和端到端耗时。
2. **算子验证**：把单 atom transpose 当作限定形状的寄存器对照，不推广到任意布局；把跨提交残留当作可独立检验的假设，逐任务校验输出，而不是以完成中断代替数值验收。若用 CPU 写哨兵，别把这个测试混入“CPU 只读输出”的同步实验。
3. **RK1828 独立运行**：可借鉴对照设计与计时分段，但这些 RK3588/RK3576 资料不是 `pcie-rkep` 的传输 ABI，也不能证明 RK1828 固件支持同样的寄存器、内存同步方式或调试接口。RK1828 仍以[原有证据台账](rk1828-program/CLAIMS.md)为准。

## 离线查原文

```bash
git log --oneline source-readonly/main..source-readonly/gregordinary-head
git diff --name-status source-readonly/main source-readonly/gregordinary-head
git show 178cacaccbe4d04b0d97c1c3f1a300b84b0bdd0f:perf/boot-loader-read-rate.md
git ls-tree -r --name-only source-readonly/gregordinary-head -- perf/data
```
