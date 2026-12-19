# RK1828 SC-MTC B2 — 单 Core 依赖 Task 实验设计（冻结前版本）

日期：2026-11-28。主功能目标：

\[
X \xrightarrow{f_0,W_0} Z \xrightarrow{f_1,W_1} Y
\]

固定单逻辑 Core0、E43 20×14 FP16 / 8→16 / k3s1p1、B1 已验证 Host API 与 serial/health 门禁。不涉及 M2、Core1、多 Core 同步、profile_ops、marker 或 Runtime 逆向。

## 1. B1 复核

已读取 B1 正式交付物：

- `research/rk1828-program/results/2026-11-28-b1-scmtc/B1-RESULT.md`
- `B1-MANIFEST.json` sha256 `cd03b671e95507e8bc7b752f127522a28c668f105d7ef4ad7e18ab81105ee8b`
- `B1-COMPARISONS.json`、`B1-STATE-TRANSITIONS.json`
- `freeze-b1-dual-r2.json` sha256 `8c33caa902f060a1e08a6cded253b1f173eb6550a496c7e3ff6ca1c5c6203f7c`
- `CLAIMS.md` C-187

B1 可复用：C-160/E43 command 生成与 exact re-emission；同 core0 两 Task FBS；Task1 weight region 绝对偏移 `10752`；Host `rknn3_model_test` 单输入/多输出执行路径；health/serial/freeze 机制。

B1 未提供：每 Task 独立输入/输出地址的 Host 读回、per-Task 硬件 completion。B2 不把 global completed 当 per-Task 状态。

## 2. 最小数据依赖设计

E43 算子输入 8ch、输出 16ch，不能把完整 16ch 输出直接作为下一次 8ch 输入。B2 定义：

- Task0 输出 `Zfull`：16×20×14 FP16，NCHW，对应 E43 已验证输出。
- 中间结果 \(Z\)：`Zfull` 的前 8 个 NCHW channel，等价于 8×20×14。
- Task1 的 RV32 前置 adapter：把 `Zfull` 前 8 个 channel 从 NCHW 逐 halfword 搬运到 Task1 internal scratch 的 NC1HWC2 布局（每像素 16 subchannel，前 8 个为数据，后 8 个清零），然后原样执行 E43 conv body。
- Task1 仍使用 E43 20×14 FP16 / 8→16 算子，不新增算子、不改变卷积几何。

### 2.1 Tensor / Task

| 对象 | 配置 |
|---|---|
| Header 输入 | 仅 `input`：8×20×14 FP16，NC1HWC2，plan_core0 |
| Task0 | input tensor0 → output tensor1（`intermediate0`），command `[0,127488)`，weight `[512,9728]`（variant W0） |
| Task1 | input tensor1（与 Task0 输出同一个 tensor index）→ output tensor3（`output1`），command `[127488,254976)`，weight `[10752,9728]`（original W1） |
| Header 输出 | output0=`intermediate0`（Zfull），output1=`output1`（Y） |
| Allocation | 唯一 core0：cmd 254976 B、internal 83968 B、weight 20480 B |

Task1 的 input tensor index 与 Task0 output tensor index **显式相同**，Host 没有 Z 输入路径。

### 2.2 中间 buffer

- Task0 写入 `intermediate0` 的 host-visible output0 buffer；`rknn3_model_test` 为 output0 单独 `rknn3_create_mem`，并在 `rknn3_run` 后单独同步/保存。
- Task1 的 `io_addr[0]` 预期由 runtime 填为该 tensor 的同一 device buffer；这是本实验必须由实机数字行为验证的关键假设，不由字段同名代替。
- Task1 RV32 adapter 将该 buffer 的前 8 个 NCHW channel 复制到 Task1 internal buffer offset `+37376`，共 9216 B scratch；Task1 的原 E43 body 从该 scratch 读取输入。
- Task1 internal 从 37376 扩为 `37376 + 9216 = 46592` B；SubModel internal 总量 83968 B。scratch 位于原 conv internal 最大使用范围之后，不与 conv 内部区域重叠。
- Scratch 生命周期：仅在一次 Task1 command 执行内；每次 Task1 command 先完整覆盖 20×14×16 个 FP16 subchannel，其中 8..15 写零，因此不读取历史 scratch 残留。
- Adapter 已用离线 RV32 模拟 + 真实 FP16 Zfull 逐字节验证；设备侧仍需由最终 Y 和 A/B 差分验证。

### 2.3 Command provenance

- Task0 command 与 C-160/E43 `0cc09357…` 逐字节相同。
- Task1 command 在已验证 E43 程序的 exec_params prologue 之后加入有限 RV32 adapter loop；其余 body 仍由同一 emitter 按 E43 trace 生成。新 command 的 `program_sha256`、`asm_sha256`、prelude hash、scratch offset 和 emulator termination 全部记录在 `b2-build.json`。
- 不新增 marker/profile_ops，不写未知硬件寄存器；adapter 仅做已验证内存的 halfword loads/stores 和地址算术。

## 3. 独立参考

使用 ONNX Runtime CPU：

1. `Zfull_ref_A/B = variant_onnx(X_A/B)`，shape 16×20×14。
2. `Z_ref` 取 `float16(Zfull_ref)` 的前 8 channel，作为 Task1 输入表示的参考。
3. `Y_ref = original_onnx(Z_ref)`，shape 16×20×14。
4. 同时保存 `Zfull_ref` raw float32、`Zfull-fp16`、`Zslice-fp16` 和 `Y-fp16`。

预算沿用 FP16 参考预算：`max(|ref|)/256`。A/B 的 Zfull 差 `1.5436`、Zslice 差 `1.5135`、Y 差 `0.7993`，远超预算，具备数据来源判别力。

## 4. 实验阶段

1. **Task0 单 Task**：C-160 单 Task 载体 + variant W0 + input-a；两次独立运行；验证 output0 `Zfull` 对 `Zfull_ref_A`。
2. **Task1 单 Task**：同一 C-160 载体 + original W1 + 预先准备的 `Zslice-fp16-A`；两次运行；验证 Y 对 `Y_ref_A`。再用 `Zslice-fp16-B` 跑一次，建立 B 的静态输入基线。
3. **依赖 A**：B2 dual model + input-a；一次 `model_test` 产生 Zfull_A 与 Y_A；两次独立运行；验证两个输出。
4. **依赖 B**：同一 B2 model + input-b；一次运行；验证 Zfull_B/Y_B；Y_B 必须接近 B 参考且显著不同于 Y_A。
5. **失败传播**：Host 控制层预注册「Task0 期望值错误」注入：Task0 实际用 input-a，但期望 buffer 指向 B 的 Z；Task0 验证落为 FAILED 后，supervisor 不得提交 Task1。记录 Task1 调用次数为 0。该注入只改变 Host 判定条件，不写设备寄存器、不制造 wedge。
6. **重复性/隔离**：A 至少两轮，B 一轮；比较 Z/Y 数值、输出 hash、跨运行差异和输出复用。

## 5. 判据

### Task0 单 Task

- exit0、global completed、fresh output、health before/after oracle。
- Zfull shape `(1,16,20,14)`、finite、非零、max_abs_diff ≤ `0.006166328676045`。
- 两次运行输出 hash 仍需在 freeze 阶段决定是否要求完全一致；本轮预登记为**数值均通过且逐位相同**。

### Task1 单 Task

- Y shape `(1,16,20,14)`、finite、非零、max_abs_diff ≤ 预算。
- A 两次逐位相同；B 单独基线通过。

### 依赖 A/B

- Host 只识别 1 个输入、2 个输出。
- output0（Zfull）对各自 Zfull-ref 在预算内。
- output1（Y）对各自 Y-ref 在预算内。
- A 与 B 的 Zfull、Y 均有明确差异；依赖 B 的 Y 匹配 B 参考，而不是 A 参考。
- 依赖输出与对应 Task1 单 Task baseline 在预算内；A 两次运行逐位相同。
- output0/output1 不能互相替代，且跨参考差异超预算。

### 失败传播

- Task0 记录 FAILED，原因字段明确为注入的软件期望值不匹配；
- Task1 child call 次数 0；
- 无 Task1 输出/正常完成报告；
- health after oracle；无 wedge。

### 总判定

- 正常依赖执行 + 数据来源差分 + 隔离 + 重复性均通过，且失败传播子项单独报告；
- 若失败传播未能由控制层证明，主功能可按 PASS 报告，但失败传播子项必须标为未验收，不隐去。
- 若 Task1 无法读取 Task0 本次 Z：PARTIAL/INCONCLUSIVE，按实机记录停止，不扩大逆向。

## 6. Freeze 计划

每个候选在执行前生成独立 freeze：

- `freeze-b2-task0-a.json`
- `freeze-b2-task1-a.json`
- `freeze-b2-task1-b.json`
- `freeze-b2-dependent-a.json`
- `freeze-b2-dependent-b.json`
- `freeze-b2-failure-task0.json`

所有 freeze 绑定模型、权重、输入、参考、health 资产、prediction/audit/build/dataflow hash、core mask `0x2`、单次/重复计划与预算。freeze 后不修改判据。

## 7. 当前实现状态

已完成离线：

- B2 dependent model `b2-dependent.rknn`；
- Task0/Task1 descriptors；
- Task1 RV32 adapter command 与 offline emulation；
- explicit tensor dependency（index1）；
- independent ONNX CPU references；
- B2 audit PASS。

尚未执行任何 B2 设备调用；设备调用将从 Task0 单 Task baseline 开始。
