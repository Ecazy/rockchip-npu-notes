<!-- claims-header -->

# 2026-12-15 — Control window 4（追加窗口：S0 诊断对照 + 厂商 512×576×128 参照）

**状态：离线产物与 `window4_protocol.json` 已生成并冻结；本窗口只跑两条获批对照臂，各 1 次调用。**
本窗口由用户明确批准追加；不跑任何 S2 变体，不跑 S1，不新编译厂商模型。离线准备阶段 0 次设备调用；
设备证据另存 `device/`，不在运行后改写本目录离线文件。

## 1 第一臂：S0 诊断对照（1 次调用）

- 来源：冻结的 S0 主臂 `main/plan.json`、`main/shell.rknn`（`results/2026-12-15-s0-window1/`，
  SHA 在 `S0_EXPECTED` 与本目录 `s0_diag/config_audit.json` 中校验）；复制到 `s0_diag/`，
  字节不变。52 events、4 kicks `24,13,24,24`、5 polls。
- 诊断容器 `s0_diag/s0_diag.rknn` 命令：
  ```
  tools/rk1828_emit_minconv.py --trace s0_diag/plan.json --model s0_diag/shell.rknn \
    --out s0_diag/s0_diag.rknn --code-sub 0xa7a8 --replace-code-region --vector \
    --bounded-poll --runtime-branch --mailbox-sub 0x0 --sub-base 0x898 \
    --diagnose --no-verify
  ```
  5 polls ≤ 6，故用 `--diagnose` 单次诊断；`--gate-closed-record` 与 `--diagnose` 被发射器
  明确拒绝合用，故去掉该报告开关。
- 配置等价审计（`s0_diag/config_audit.json`）：emulator 反解 main/diag；
  `config_filtered_identical=true`（26 条配置过滤写逐项相同，含指针写与 4 kicks），
  差异只在诊断/报告指令；main steps/writes 222/54，diag 405/58。
- 发射器 plancheck `s0_diag/s0_plancheck.rknn`（replay flags）`self_check=pass`，
  且与冻结 `results/2026-12-15-s0-window1/main/s0_replay.rknn` 逐字节相同；
  footprint `ACCEPT`（internal 98,304 / weight 25,088 / tensor 49,152）。
- 设备调用：`s0_diag.rknn` × `inputs/s0_W1.weight` × `inputs/s0_X1.bin`（来自 S0 冻结 W1/X1，
  SHA 已记录），`--core-mask 0x1 --stages 1 --input-fill 0xA5`。
- 输出按现有 `tools/rk1828_decode_scratch.py` 解 SC 块。**注意：`reason=4` 是诊断收尾固定写值，
  只表示到达报告路径，不代表成功/空闲/无挂起**（见 `window3_protocol-erratum.json`）。
  poll1..5 对应 stage1..5，ring slot0..4 分别存 poll1..5（reorder 为 stage4/slot3，
  copyout 为 stage5/slot4）；报告全部 raw/iters，不把 reason=4 当数值成功。

## 2 第二臂：厂商 512×576×128 原样参照（1 次调用）

- 来源：`results/2026-12-10-gemm-envelope/512x576x128/`；复制到 `vendor_512/`，字节不变：
  - `model.rknn` SHA `b2ac5e66e6ef16edd06a46c8c4ff6b5902e1c44bb22d6275bd40e16ce15664e2`
  - `model.weight` SHA `0560cd9bd05e39ab645a2263fe77fb558fa9064028997927c5b72f0932e307fe`
  - 声明：internal 1,441,792 / weight 147,968 / command 127,488；tensor：input
    `[1,512,128]` FP16 layout 0 aligned 131,072；output `[1,512,576]` FP16 layout 0 aligned 589,824。
  - 原 `build.json` `device_execution=false`；此前无设备运行记录；本窗口是首次记录调用。
- 输入：种子 `20261225`，`RandomState(seed).randn(1,512,128)*0.5 → float16`，
  存 `inputs/vendor512_X.npy/.bin`；CPU 参考为 FP16 X 与从 `model.weight` 解包的 FP16 W
  的 float64 矩阵乘，存 `inputs/vendor512_ref.npy`；模拟 FP16 严格档
  p99/scale `0.0001271`、tail 0（`vendor_512/PROVENANCE.json`）。
- 设备调用：`vendor_512/model.rknn` × `vendor_512/model.weight` × `inputs/vendor512_X.bin`，
  `--core-mask 0x1 --stages 1 --input-fill 0xA5`，1 次。
- 评估规则：硬件接受 = rc=0、无超时、`api_run_ret=0`、输入/输出元数据符合、输出非全 0xA5 哨兵、
  输出有限；数值严格档与 CPU 参考比较作为信息性证据记录（不改变硬件接受规则）。目的是确认
  R=36、约 590 KB 单次 reorder 能被硬件接受；数值比较提供额外证据。

## 3 窗口协议（冻结；同一设备锁内）

`window4_protocol.json` + `run_window4.py`：

- 锁命令：`tools/rk1828_device_lock.py --purpose "control window4 s0diag+vendor512" --wait 0 -- ... run_window4.py`；
  脚本检查锁 purpose 和设备节点 `/dev/pcie-rkep-0000:02:00.0`，否则拒绝。
- 健康 oracle：`health_check` pre（窗口开始）→ arm1 S0 诊断（1 次）→ health_check mid →
  arm2 厂商 512 参照（1 次）→ health_check post；全部在同一持锁窗口。
- 停止规则：健康失败停止后续调用并记录；runner 超时/非零停止剩余臂但仍做 health post；
  哈希不匹配/锁或设备节点缺失直接拒绝。
- 判定：`s0_diag_control_parsed`（rc/meta/mark/polls=5/stage=5/reason=4，明确 reason=4 非成功语义）、
  `vendor_512_hardware_accepted`、健康三项、无 runner failure；`window_complete` 为这些检查；
  `vendor_512_numeric_informational` 单独记录。
- 输出/证据写入新目录 `device/`：`window4_result.json`、`window4_lock_run.log`、
  `health-pre/mid/post.log`、`s0_diag/`（runner.log、native.json、output-0.bin/npy、
  scratch.json、decode.log、input-after-0.bin）、`vendor_512/`（runner.log、native.json、
  output-0.bin/npy、input-after-0.bin）、`rt_output0.npy`；设备证据完成后另生成 `device/SHA256SUMS`。

## 4 冻结与复算

离线生成器：`make_control_artifacts.py`（只读冻结 S0 窗口 1 与我们已归档的厂商 512 容器；
本窗口获批取厂商对照；0 次设备调用）。自检：`selfcheck.json`（全部 true）。

```bash
cd research/rk1828-program
sha256sum -c results/2026-12-15-control-window4/SHA256SUMS
```

冻结后不改写本目录离线文件；设备运行结果写入 `device/`。
