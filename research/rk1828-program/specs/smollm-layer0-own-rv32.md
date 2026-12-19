# SmolLM2 Layer 0 自写 RV32 复跑入口

结论与范围见 [CLAIMS C-1312](../CLAIMS.md)。冻结对象为 SmolLM2-135M decoder layer 0，FP16 prefill，输入/输出 `[1,280,576]`，9个query heads、3个KV heads、head dim 64、MLP intermediate 1536，core mask `0x1`。

完整层包含两次RMSNorm、Q/K/V投影、RoPE、GQA复制、causal QK/softmax/PV、O投影与残差、SwiGLU/down及最终残差。一个主机调用内由自写RV32提交190次硬件任务，192段共享有界轮询；阶段之间的数据留在设备internal中。

装载载体和packed权重来自已归档厂商容器，配置计划来自离线追踪；RV32控制流由本项目生成，实际入口及执行路径均在自写代码内。该入口针对上述固定模型、形状和权重布局；不登记任意几何生成、其它精度、多层模型或通用固件Task ABI能力。

## 固定产物

从 `research/rk1828-program` 使用以下路径：

| 产物 | 路径 |
|---|---|
| 可执行容器与构建记录 | `results/2026-12-08-layer0-shared-output/model.rknn`、`build.json` |
| 完整配置计划 | `results/2026-12-08-layer0-shared-output/plan.json` |
| Packed权重 | `results/2026-12-01-official-layer/vendor/model_full.weight` |
| 独立CPU图 | `results/2026-12-01-official-layer/layer0.onnx` |
| 新输入、NumPy与ONNX参考 | `results/2026-12-08-layer0-shared-output/acceptance-inputs/` |
| 全量归档复算 | `results/2026-12-08-layer0-shared-output/AUDIT.json` |
| 入口、写流与图结构审计 | 同目录 `control-flow-audit.json`、`busy-done-audit.json`、`graph-contract.json` |
| 冻结清单 | `results/2026-12-08-freeze-L7/smollm-layer0-shared-output.json` |

模型SHA256：`d4ae9893715dadcca3be71a95a602dddcff169fb81dfa90208fb810509489817`。RV32代码及载荷共60016B，entry字段为NNRV相对`0xaa30`，对应sub `0xaa40`、file `0xb370`。

## 离线复核

以下命令不访问设备，重新检查全部五组输入、十次数值输出、重复FP16位模式、独立参考、模型绑定和28份数值/厂商对照健康日志：

```bash
python3 tools/rk1828_layer0_audit.py \
  --root results/2026-12-08-layer0-shared-output \
  --json /tmp/rk1828-layer0-audit.json
```

CPU参考环境的精确依赖在同目录 `reference-environment.txt`。`tools/rk1828_layer0_acceptance_inputs.py` 用原BF16权重执行NumPy参考，并用ONNX CPU交叉核对；不调用设备。

## 重建

输出请使用新的空目录；冻结文件不覆盖。下例仅构建，不访问设备，需LLVM 16：

```bash
python3 tools/rk1828_emit_minconv.py \
  --trace results/2026-12-08-layer0-shared-output/plan.json \
  --model results/2026-12-01-official-layer/vendor/model_full.rknn \
  --out /tmp/rk1828-layer0-rebuilt.rknn --json /tmp/rk1828-layer0-rebuilt.json \
  --vector --code-sub 0xaa40 --scratch-sub 0x1ca40 --replace-code-region \
  --diagnose --shared-diagnose --branch-too --preserve-output
```

`--preserve-output`只在完整轮询成功路径跳过诊断转储；中止路径仍返回诊断块，必须判为数值失败。不能仅根据宿主exit0判断计算成功。

## 真机复跑

按项目设备纪律，先确认设备未掉电、健康基线未失效。以下命令持仓库设备锁；runner每次检查跑前/跑后oracle，并对完整输出进行厂商及CPU严格数值评分：

```bash
flock ../../.rk1828-device.lock python3 tools/rk1828_layer0_replay_run.py \
  --model results/2026-12-08-layer0-shared-output/model.rknn \
  --build-json results/2026-12-08-layer0-shared-output/build.json \
  --out /tmp/rk1828-layer0-recheck-new --strict-fp16
```

新输入必须同时传入对应的`--reference`与`--vendor-output`。严格FP16判据沿用C-1143：误差以整个参考张量的最大绝对值归一化，p99≤0.1%，误差>1%的元素数为0；零参考要求精确零误差。与厂商输出的额外差异上限为0.001。
