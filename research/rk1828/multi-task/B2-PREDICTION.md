# B2 预测与冻结判据（设备运行前）

日期：2026-11-28。本文件在 B2 设备调用前写定。

## 预测

- P1：Task0 单 Task 两次运行均对 `Zfull_ref_A` 在 `0.006166328676045` 内，且两次输出逐位相同。
- P2：Task1 单 Task A 两次运行均对 `Y_ref_A` 在 `0.003271169029176235` 内且逐位相同；Task1 单 Task B 对 `Y_ref_B` 在 `0.001815456664189696` 内。
- P3：B2 dependent model 的 Host 识别 **1 个输入、2 个输出**；output0 = Zfull，output1 = Y。
- P4：依赖 A 两次运行：Zfull 对 A 参考在预算内，Y 对 A 参考在预算内，且两次 output0/output1 逐位相同。
- P5：依赖 B：Zfull 对 B 参考、Y 对 B 参考均在预算内；Y_B 对 Y_A 的差异应可检测且超预算；Task1 不能表现为读取 A/历史输入。
- P6：依赖 A 的 output1 应与 Task1 单 Task A baseline 在预算内；依赖 B 的 output1 应与 Task1 单 Task B baseline 在预算内。
- P7：失败注入：Task0 使用 input-a、期望 buffer 为 B，Task0 记录 FAILED；Task1 child 调用次数为 0；无 Task1 输出/正常完成；health after oracle。

## 判据与失败解释

- 如果 dependent output0 正确而 output1 错误，说明 Task1 没有正确消费 Z 或 adapter/权重路径失败；不得用 global completed 解释为依赖完成。
- 如果 dependent output1 等于 Task1 静态 A 基线而不随 Task0 input B 改变，则 Task1 数据来源是静态/历史 buffer，B2 依赖不成立。
- 如果 Host 只看到 1 个输入 2 个输出且没有 Z 输入，而 Y_B 仍匹配 B 参考，则功能上证明 Task1 消费了 Task0 本次产生的 Z。
- 如果失败注入未能阻止 Task1，只说明 Host/Runtime 不按错误码传播，不能伪称 per-Task 失败传播；该子项单独标为未验收。
- 所有失败不自动重试；任一 wedge/掉电/timeout 立即停止。

## 冻结预算

- Zfull A：`0.006166328676044941`
- Zfull B：`0.0030960128642618656`
- Y A：`0.003271169029176235`
- Y B：`0.0018154566641896963`

参考文件 hash 和源 ONNX/input hash 绑定在 `artifacts/references/references.json`，并由 `reference-check.json` 独立复算逐位验证。
