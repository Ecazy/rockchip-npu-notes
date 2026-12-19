# RK1828 SC-MTC B2 — 单 Core 依赖 Task 实机结果

日期：2026-11-28。结论：**BLOCKED（同次运行的真实 Task0→Task1 数据依赖）**。

主功能在“单 Task 独立执行”和“Task1 adapter 单 Task”部分已实机通过；但同一次 `rknn3_run` 的依赖 A/B 两次运行中，output1 **逐位完全相同**，且均未通过独立依赖参考验收。没有实际 `io_addr` 读回，不能区分地址绑定、执行顺序、跨 Task 可见性或组合载体中的覆盖等原因。停止该失败候选，不扩展逆向。

## 1. 结论分级

| 子项 | 结果 |
|---|---|
| Task0 独立 Descriptor/command/输入/权重/输出 | **PASS（设备）** |
| Task1 标准单 Task 数学 baseline | **PASS（设备）** |
| Task1 实际 adapter command 单 Task | **PASS（设备）** |
| 同次运行 Task0→Task1 数据依赖 A | **FAIL（设备）**：依赖数值未通过，原因未定 |
| 同次运行依赖 B（只改 Task0 输入） | **FAIL（设备）**：output1 与 A 逐位相同 |
| 失败传播（Host 软件控制层） | **PASS（设备 + 软件状态机）** |
| 同次 RV32 运行内 Task0 失败→Task1 不提交 | **BLOCKED**：依赖路径本身未成立 |
| M2 / 双 Core / per-Task HW completion | 未开始/未证明 |

最终 B2 主结论：**BLOCKED**。不是 PASS，也不是 PARTIAL，因为正常同次运行依赖路径没有建立。

## 2. 实验设计摘要

E43 20×14 算子为 8ch→16ch，不能直接把 16ch 输出作为下一次 8ch 输入。因此 B2 采用：

- Task0：`X(8ch) --E43 W0--> Zfull(16ch)`，Host 可见 output0。
- `Z` 定义为 `Zfull` 的前 8 个 NCHW channel。
- Task1 **实际 command** 前置有限 RV32 adapter：把 `Zfull` 前 8ch 从 NCHW 逐 halfword 搬到 Task1 internal scratch 的 NC1HWC2 布局（8 个数据 subchannel + 8 个零 padding），然后执行未改动的 E43 conv body / W1。
- Task1 input tensor index 与 Task0 output tensor index **显式相同（1）**；Host 只有 X 一个外部输入，没有 Z 输入。
- Task1 scratch = internal offset `+37376`，9,216 B；Task1 internal 从 37,376 扩为 46,592 B。

模型：`artifacts/b2-dependent.rknn` sha256 `8f60e38516ff25bb9c48758d5a578be6768990f12d2d4b907e8aa4ac107b1f39`。

Task0/Task1 descriptor、command 和 dataflow 见：

- `artifacts/descriptors/task0-descriptor.json`
- `artifacts/descriptors/task1-descriptor.json`
- `artifacts/b2-dataflow.json`
- `B2-DATAFLOW.json`

## 3. 离线冻结与审计

- B2 build：`artifacts/b2-build.json`
- B2 audit：`artifacts/b2-audit.json`，状态 **PASS**
- 命令：
  - Task0：`0cc09357c2a434977eba42830c796a0122ae6027eda4af5ee6f3776d2fafc87d`，逐字节等于 C-160/E43。
  - Task1 adapter：`f5996e0e843c9396bda52ab97d8830102efe7016cb748c4ec4f18e765fae4447`；adapter program sha `978a119ed5b373cc4f995e30ac63d217919a7bb27e33ad79bef0fae62904a0b1`。
- Adapter 离线执行：从真实 FP16 `Zfull_A` 生成 scratch，逐字节等于期望 NC1HWC2 pack；程序在 `0x15600` 到达预期 self-loop，device write stream 通过 emitter `verify()`。
- 独立参考：ONNX Runtime CPU 复算 A/B 的 `Zfull`、FP16 `Zfull`、`Zslice`、`Y`；`reference-check.json` 对归档 reference 逐位一致。
- 分离度：A/B 的 `Zfull` 差 `1.5435963`、`Y` 差 `0.7993222`，均远大于预算；预算 Z_A `0.00616633`、Z_B `0.00309601`、Y_A `0.00327117`、Y_B `0.00181546`。

## 4. Task0 单 Task 实机

使用冻结 `freeze-b2-task0.json`；C-160 单 Task carrier + variant W0 + input-a；两次独立运行。

| 运行 | verdict | checksum | output sha | max_abs_diff vs Zfull_A | health |
|---|---|---|---:|---:|---|
| run1 | PASS | `0xf599d26075461f71` | `8218edee…` | `0.0006680488586425781` | oracle |
| run2 | PASS | `0xf599d26075461f71` | `8218edee…` | `0.0006680488586425781` | oracle |

两次输出逐位相同。Task0 baseline **PASS**。

## 5. Task1 单 Task 实机

### 5.1 标准单 Task 数学 baseline

- A：输入 `zslice-fp16-A`，original W1；两次运行均 PASS，output sha `e7b92f47770e60a48bc0ef8040248d3f0095c55e3228f1a35a72e3eab38eccfd`，max_abs_diff `0.0003087521` ≤ `0.0032711690`。
- B：输入 `zslice-fp16-B`，original W1；一次运行 PASS，sha `f2292ec7…`，max_abs_diff `0.0001848638` ≤ `0.0018154567`。

### 5.2 Task1 实际 adapter command 单 Task

为验证依赖运行中真正使用的 Task1 adapter/scratch 路径，另建 Task1-only adapter 模型：

- 模型 `artifacts/b2-task1-adapter.rknn` sha `fe4113b8a39830962cbe4f8cf6db5901a2fc3dcefbe4f0928e20c8b17f3fc77a`
- Host 输入为 NCHW 16ch `Zfull_A`，模型内 adapter 取前 8ch 并 pack 到 scratch，随后执行 E43 conv / W1。
- 设备结果 **PASS**：output sha `e7b92f47770e60a48bc0ef8040248d3f0095c55e3228f1a35a72e3eab38eccfd`，与标准 Task1 baseline **逐位相同**，max_abs_diff `0.0003087521` ≤ budget。

⇒ Task1 的 adapter command、internal scratch 和 E43 body 的该单 Task 路径通过；这不能排除它们在组合载体中的顺序、可见性或覆盖问题。

## 6. 同次运行依赖 A/B

模型只有一个外部输入 X，Header 输出两个 tensor：output0=`Zfull`，output1=`Y`；Task1 input tensor index 显式等于 Task0 output tensor index 1。

### 6.1 依赖 A（input-a）

- host 识别 1 个 input、2 个 output；`All 1 loops completed successfully`。
- Task0 output0：sha `8218edee…`，对 `Zfull_A` max_abs_diff `0.0006680488586425781`，**PASS**。
- Task1 output1：sha `56adc028…`，对 `Y_ref_A` max_abs_diff `0.7951219081878662`，**FAIL**。
- output1 对独立 ONNX 零输入参考 `y-zero-input.npy` max_abs_diff **`0.004459938034415245`**、corr **`0.9999826206245447`**。

### 6.2 依赖 B（input-b，只改 Task0 外部输入）

- host 同样 1 input / 2 outputs、global completed。
- Task0 output0：sha `60205db6…`，对 `Zfull_B` max_abs_diff `0.00034499168395996094`，**PASS**。
- Task1 output1：sha `56adc028…`（**与 A 逐位相同**），对 `Y_ref_B` max_abs_diff `0.40005964040756226`，**FAIL**。
- A/B 的 Zfull 差异 `1.5439453125`，但 Y 差异 **`0.0`**。

⇒ 本批 Task1 输出不随 A/B 输入变化，同次依赖验收失败。零输入参考的 FP16 预算为 `0.07827485352754593/256 = 0.0003057611465919763`，实测差 `0.004459938034415245` 约为预算 14.6 倍，**不满足零输入数值匹配**；高相关仅为诊断相似性。没有实际 IO 槽读回，不能确定 Task1 的输入内容或地址关系。地址绑定、执行顺序、跨 Task 可见性、覆盖等仍是未区分候选；单 Task adapter PASS 不能定位组合载体的原因。

保留依赖失败及停止决定，不猜改 FBS、不重试旧失败候选。

## 7. 失败传播（Host 软件控制层）

冻结 `freeze-b2-failure.json`：Task0 实际输入 input-a，但预注册期望值故意指向 B 的 Zfull。Task0 设备运行本身完成（health before/after oracle），但 Host 验收判为 FAILED；supervisor 随后 **不提交 Task1**。

记录：

- Task0 verdict `FAIL`，failure reason `injected_expected_value_mismatch`，max_abs_diff `1.5439453125`。
- Task1 `invoked=false`，invocation count **0**，status `NOT_SUBMITTED`。
- 无 Task1 output、无正常完成报告。
- `B2-FAILURE-INJECTION.json`：`PASS_HOST_SOFTWARE_LAYER`。

**边界**：这是 Host 控制层的软件门控，不是同一次 RV32 运行内的 H/W 失败传播；后者因数据依赖路径已 BLOCKED，无法验证。没有写未知寄存器、没有 wedge。

## 8. 重复性/隔离

- Task0 baseline 2/2 PASS，输出逐位相同。
- Task1 标准 baseline A 2/2 PASS，输出逐位相同；B 1/1 PASS。
- Task1 adapter baseline 1/1 PASS，且与标准 Task1 baseline 逐位相同。
- 依赖 A/B 各 1 次即失败；按 no-retry 规则未重试。
- 依赖 A/B 的 output0 正确且可变，output1 逐位相同；同次依赖失败原因未定。
- A/B 的 Task1 output1 hash 相同只证明本批输出不变，不能排除历史 buffer、执行顺序、可见性或覆盖；零输入参考未通过预算。

## 9. 设备门禁

| 项 | 结果 |
|---|---|
| health oracle | `0x15ad8318e64ce586` |
| B2 device model calls | 9 次（Task0×2、Task1 标准 A×2、Task1 标准 B×1、Task1 adapter×1、依赖 A×1、依赖 B×1、失败注入 Task0×1） |
| health 检查累计 | **200**（此前 181；B2 phase 1 + 18 次 run 前后 + 失败注入 2） |
| wedge / 掉电 / timeout | 无 |
| 重试 | 无；依赖 A/B 是不同输入的两个预冻结候选，不是同一候选 retry |
| 固件闪写 / marker / profile_ops / Q1 / 完整 Runtime 逆向 | 均未做 |

## 10. M3 推进与未证明

**已推进：**

- 两个独立 Task 的 descriptor/command/输入/权重/输出配置可构造并在真机独立执行；
- 16ch Zfull → 8ch NC1HWC2 scratch 的设备侧 RV32 adapter 真机验证通过；
- Task0、Task1 独立数值基线和独立参考通过；
- Host 软件层的 Task0 FAILED→Task1 NOT_SUBMITTED 状态机通过实机验证。

**仍未证明/阻塞：**

- 同一次 RV32 运行中 Task1 消费 Task0 本次 Z；
- runtime 对 producer-task output → consumer-task input 的 buffer binding；
- 同一次运行中 Task0 完成条件对 Task1 提交的实际约束；
- 同一次运行中 Task0 失败→Task1 不提交；
- per-Task 硬件 completion/IRQ；
- M2 双 Core 和多 Core 并发；
- M3 的依赖调度/completion merge 最终验收。

## 11. 十个最终问题

1. **是否实现了两个独立 Task？** 是：FBS 两个 Task、两个 command region、两个 input/output/internal 配置；但同次运行依赖未通过、buffer binding 未确认。
2. **Task1 是否消费 Task0 本次 Z？** **未证明消费了正确的本次 Z**。output1 在 A/B 下逐位相同，均不满足依赖参考；原因未定。
3. **如何证明不是静态输入或历史 buffer？** A/B 的 Z 差异 `1.5439`，但 Y 差异 `0.0`。这不能证明输入来源；零输入参考误差超过预算。Task1 adapter 单独用 host Zfull_A 时正确，仅证明其单 Task 路径。
4. **Task1 是否严格受 Task0 完成条件约束？** 同次运行路径未建立，不能证明。
5. **Task0 失败时 Task1 是否会被阻止提交？** Host 软件控制层：是，invocation count 0；同一 RV32 运行内：BLOCKED。
6. **是否验证了中间结果和最终结果？** 独立 Task0 Zfull 与独立 Task1 Y 均通过；依赖运行 Z 正确但 Y 未通过依赖参考，Y 来源未定。
7. **是否完成多轮独立运行？** Task0 2 轮、Task1 A 2 轮、Task1 B 1 轮、adapter 1 轮；依赖运行 A/B 各 1 轮且失败，按规则未重试。
8. **推进了 M3 哪部分？** 独立 Task 的构造/执行、RV32 adapter、Host 失败门控验证；**没有**推进同次运行数据依赖调度。
9. **哪些能力仍未证明？** 同次运行 producer-consumer buffer 传递、Task0 完成对 Task1 提交的真实约束、同次运行失败传播、per-Task HW completion、M2/M3 最终完成。
10. **下一步是否有必要进入其他研究分支？** 当前失败候选停止。后续需获得能区分绑定、顺序、可见性、覆盖等候选的证据；不得用猜 FBS 或扩大 Runtime 逆向代替。

## 12. 交付物

- `B2-PLAN.md`
- `B2-RESULT.md`
- `B2-MANIFEST.json`
- `B2-COMPARISONS.json`
- `B2-STATE-TRANSITIONS.json`
- `B2-DATAFLOW.json`
- `B2-FAILURE-INJECTION.json`
- `freeze-b2-*.json`（`artifacts/freezes/`）
- 模型/权重/build/audit/descriptors/references：`artifacts/`
- Task0/Task1/adapter/依赖/失败注入运行记录：`artifacts/runs/`
- 代码和测试：`tools/`、`tests/`
- 主台账：`research/rk1828-program/CLAIMS.md` C-188
