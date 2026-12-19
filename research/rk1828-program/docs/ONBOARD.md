# ONBOARD — 一条命令：我们的模型 → 编译 → 上卡 → 独立数值验收

> 结论与证据等级一律见 [`CLAIMS.md`](../CLAIMS.md)（本文件是操作手册，不是结论来源）。

> 当前最终目标以`.reviewer-loop/threads/rk1828-direct-hw/goal.md`为准；固定算子构建及新等待合同见[rv32-e43-admission](../specs/rv32-e43-admission.md)。C-242已撤回原完成声明；下文vendor编译流程仅供支撑／参考，不能代替自主配置与最终多Core、多Task验收。

## 0. 它解决什么

让 **RK1828 上跑的是"配置由我们决定"的任务**：算子、kernel/stride/pad、通道、空间尺寸、精度
（fp16 / w8a8）全部来自我们写的 ONNX，由 vendor 编译器生成对应的 **RV32 命令程序**
（多 task，实测 10 个 task body），再用**独立的 CPU 实现**验收结果。

## 1. 一次性准备（可重复执行）

```sh
bash tools/setup_rknn3_env.sh          # venv + toolkit wheel + 依赖 + torch 桩 + HOME 回落
```

脚本会把三个已知坑一次修好（`~/.local` 不可写导致 RV32 toolchain 解压失败、protobuf 需 ≤6.33.6、
系统 onnxruntime 是 GPU 版缺 `libcudart.so.13`），最后跑一次 `config(target_platform='rk1820')` 冒烟。

## 2. 跑一个模型

```sh
HOME=/tmp/rk3home /tmp/rk3env/bin/python tools/rk1828_onboard.py \
    --onnx my_model.onnx --out results/YYYY-MM-DD-mytag [--quantize w8a8] [--inputs 7]
```

它会：

1. `build` 出 `.rknn` + `.weight`（并把原始 ONNX 归档成 `<out>/source.onnx`）；
2. 向设备发一次零输入探测，**从日志读出真实张量契约**（dtype / scale / zero_point）；
3. 生成多个输入族（域内：uniform / zeros / low_edge / high_edge / random；域外：probe_*），
   逐个上卡运行；
4. 用 **ONNX Runtime CPU** 作独立参考逐元素比对，按模式定标误差预算，写 `record.json`。

判定口径：**域内评分案例**必须全部落在预算内；`probe_*` 是信息性探测，不参与判定；
参考输出超出设备输出可表示域的案例标记 `saturated` 并给出越界量。

## 3. 复核整份证据

```sh
HOME=/tmp/rk3home /tmp/rk3env/bin/python tools/rk1828_audit_records.py --root results
```

从归档产物（`source.onnx` + `case-*/input.npy` + `case-*/device-out.npy`）**重算**指标与判定，
不读记录里的数字。注意：`ok` 只表示"可一致复算"，**不等于**该实验数值通过。

## 4. 已知边界（详见台账）

| 事项 | 台账 |
|---|---|
| w8a8 输出越界后仍有未解释残差 | `U-01b`, `K-03` |
| 手写/修补 RV32 程序主动提交任务（不走编译器） | `U-02`【暂停】 |
| 编译器路线是否替代原"自主生成底层配置"要求 | `U-05`（需用户决定） |
| 权重块互换旧里程碑 | `U-06`【暂停】 |

## 5. 实测覆盖（截至 2026-11-30）

| 模型 | 精度 | 结果 |
|---|---|---|
| Identity / Conv3×3 / Depthwise3×3 | fp16 | 通过，max\|Δ\| 2.4e-4 ~ 5.4e-4 |
| Conv 几何 5 组（k∈{1,3,5,7}×s∈{1,2}×p∈{0..3}） | fp16 | 全部通过 |
| Conv3×3 + ReLU | w8a8 | 通过（量化噪声量级） |
| MobileNetV2 风格 3 算子块（10 task body） | fp16 / w8a8 | 通过 |
| 小分类器（残差 + GAP + FC，9 节点） | fp16 | 7 个评分案例通过 |
| 小分类器 | w8a8 | 域内通过；高电平输出越界后残差未解释（`U-01b`） |

## 6. 主线 A 当前状态（2026-12-02）

自写 RV32 控制程序 + 我们自行序列化的载体（Header/SubModel/NNRV，不读 vendor model/command）已做到：

| 里程碑 | 载体 | 结论 |
|---|---|---|
| 单 Task 单 Core 固定算子（20×14、FP16、8→16、k3s1p1） | 完全自建 | `C-240`/`C-241` |
| **两 Task / 两 Core 各自真实计算 + 换核绑定** | 完全自建 | `C-246`（`results/2026-12-02-own-dualcore/`） |
| **设备侧跨 Core 数据依赖 Root→Peer→Root（Z/Y/F 三段）** | 完全自建 | `C-247`（`results/2026-12-02-own-roundtrip/`） |

复核（离线，不调用设备）：

```bash
python3 results/2026-12-02-own-dualcore/audit.py
python3 results/2026-12-02-own-roundtrip/audit.py
```

边界：固定算子与固定几何；物理 Core 身份、per-core IRQ、barrier 硬件语义（`C-224` 四轮 poll 全 0 未解）、
动态 firmware Task 创建、任意图/其它精度均未主张。设备调用仍一律经 `tools/rk1828_serial_calib.py` 串行门禁 +
每次调用前后厂商基线 `0x15ad8318e64ce586`。

> 本地 CPU-only 参考环境（系统 onnxruntime 是 GPU 构建、`/tmp` 清理会丢失 venv）：
> `/tmp/rk3env-cpu`（`onnxruntime==1.20.0` 仅 CPU provider、`onnx`、`capstone`、`flatbuffers`）；
> 加上 `PYTHONPATH=tools:/tmp/rk3env/lib/python3.12/site-packages`（toolkit 的 `rknn.fbs` 绑定）后
> `python3 -m unittest discover -s tests` 为 562 项全通过。
