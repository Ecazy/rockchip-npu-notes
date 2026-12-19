<!-- claims-header -->

# S2 诊断变体 diag_189（窗口 3，冻结）

**目的：定位 S2 主臂（main_189）在何处挂起；不改变任何配置字。**
本目录是窗口 3 的离线冻结产物；设备证据另存 `../device3/`。

## 1 变体构造（用现有工具，无新代码）

- `plan.json` 与 `shell.rknn` 是 `main_189` 的逐字节副本：
  - plan SHA `faf11fa97d714629d256665f2e2fa9d3f9e2ac413ccbd14b2d797c1845177aca`
    （98 events，10 kicks `24,13,13,13,24,24,24,24,24,24`）
  - shell SHA `9de73708955da1511e977b8fe6b557143871999b61a5131f10269d50d28e6aac`
- 诊断容器 `s2_diag.rknn` 的命令：
  ```
  tools/rk1828_emit_minconv.py --trace plan.json --model shell.rknn \
    --out s2_diag.rknn --code-sub 0xa7a8 --replace-code-region --vector \
    --bounded-poll --runtime-branch --mailbox-sub 0x0 --sub-base 0x898 \
    --diagnose --shared-diagnose --no-verify
  ```
  SHA `0f2a045d3295fd4785c11fbd091956a05fb92eea1e38cea3fd5fa4b809e8b53c`。
  `--diagnose` 与 `--gate-closed-record` 被发射器明确拒绝合用（`--gate-closed-record reads
  the gate word back through the output window, which --diagnose already owns`），因此只去掉
  该报告开关；descriptor/指针/kick 配置字未改。11 个 poll > 6，故使用现有 `--shared-diagnose`
  模式（同属 `--diagnose`，第 2278 行开关）。

## 2 反解最终字节的配置等价审计

`config_audit.json`（`rk1828_emulate.py` 对两份最终容器反解）：

| 项 | main_189 | diag_189 |
|---|---|---|
| plan events / kicks | 98 / 10 | 同一 plan（98 / 10） |
| emulator steps / polls / writes / status | 430 / 11 / 100 / ok | 766 / 11 / 104 / ok |
| 配置过滤写（描述符组 + 指针 + kick） | 66 | 66 |
| 配置过滤写逐项相同 | — | **true** |
| kicks 序列 | `24,13,13,13,24,24,24,24,24,24` | 相同 |
| 额外 4 条 trace | — | 仅诊断/报告代码（非配置地址） |

- 发射器 plancheck 形态 `s2_plancheck.rknn`（同 plan/shell，`--verify-src --no-mailbox-tail`）：
  **self_check=pass**（710 写），SHA `88a427e0bf278939588096f8ed85eb28f9014f7c8f1ac56c72b209ab92c7f371`。
- 诊断设备形态使用 `--no-verify`：现有 `verify()` 的 `expect_extra` 未包含诊断尾部的
  mailbox 对写（0x0c/0x10），直接 `--verify-src` 会报 `713 vs 711`；未改工具。配置等价改由
  上面的 emulator 反解审计 + 同 plan/shell replay self_check + footprint 共同保证。
- `rk1828_footprint_check.py`：**ACCEPT**（internal 1,824,768 / weight 995,840 / tensor 912,384）。

## 3 CSR `0x80200042` 解码（已知布局）

- 置位 bits：`1, 6, 21, 31`（`0x80200042 = 0x80000000 | 0x00200000 | 0x40 | 0x2`）。
- 仓库已知的 CSR `0x7d0` 布局只有：**bit31 busy**（mask `0x80000300`、busy `0x80000000`）、
  **bits 8/9 故障位（mask 0x300）**；`raw=0` 为 idle，非 busy 非零为 fault path。本样本
  `0x80200042 & 0x80000300 == 0x80000000`，即 **busy 且 0x300 故障位为 0**。
- 仓库中 `RKNPU-STATUS.md` 的单元使能位表（bit0=OP_EN、bit2=CNA、bit3=DPU、bit4=DPU_RDMA、
  bit5=PPU、bit6=PPU_RDMA、bit1 未知）是 `PC_OPERATION_ENABLE`/`enable_mask`（RK3588）的位表，
  不是 CSR `0x7d0` 的定义；仓库没有把两者等同的证据 ⇒ **不能据此把 bit21/6/1 归到某个引擎**。
- 结论：只能确认“整体 busy、无 0x300 故障位”，**引擎 busy 归属仍未知**；不据此指定引擎。

## 4 预注册判读（窗口 3，冻结）

`window3_protocol.json` + `run_window3.py`：

- 锁：`tools/rk1828_device_lock.py --purpose "S2 window3 diag" --wait 0 -- python3 run_window3.py`；
  脚本检查锁内容，否则拒绝。
- 先健康 oracle pre；**诊断调用仅 1 次**：`s2_diag.rknn` × `W1.weight` × `X1.bin`，
  `--input-fill 0xA5`；输出用现有 `tools/rk1828_decode_scratch.py` 解 SC 块。
- poll 级映射（plan 的 poll 在 kick 前，故 poll k 等前一个提交）：
  - stage 1/2：poll1（load 前 readiness）或 poll2（等 load）→ **load/readiness**
  - stage 3：等 gemm pass0（第 1 趟 189 行）→ **gemm 第 1 趟**
  - stage 4/5：等 gemm pass1/pass2 → **gemm 第 2/3 趟**
  - stage ≥6：等 reorder/copy0..4 → **拷出阶段**
- 判定与动作：
  | 诊断结果 | 结论 | 下一步 |
  |---|---|---|
  | reason=2, stage∈{1,2} | 与趟大小无关，load/readiness | **不跑 176**；离线核对 load w4/w5/RDMA w8，对照厂商 280 行 load |
  | reason=2, stage=3 | 第 1 趟 189 行或 CNA n=10 嫌疑最大 | **同窗运行 main_176** 正样本 2×2 + 负对照 |
  | reason=2, stage∈{4,5} | 逐趟偏移/地址推进（x_base_add、out_base_add、w11） | **不跑 176**；离线核对逐趟派生字 |
  | reason=2, stage≥6 | gemm 很可能完成，问题在 reorder/5 笔拷出 | **不跑 176**；离线核对拷出 addend/chunk 字 |
  | reason=4 | 全部 poll idle、无挂起 | 报告，停止 |
  | reason=1 | 非 busy 故障样本 | 报告 raw/ring，停止 |
- 若 stage=3：同一锁窗口内先健康 mid，再跑 `main_176/s2.rknn`（已冻结，SHA
  `0f59ac69307d2489fe0426a169b3d01c45157e649684ebd7ebfafe61007c64a6`）正样本 2×2
  （W1×X1/X2 各两次）+ 负对照（W2×X3）；判据与窗口 2 相同；随后健康 post。
- 若未命中 stage=3：不跑 `main_176`；健康 post 后交证据包，等判定。
- 预算：窗口 3；S2 已用 1/6 变体；不自行进入窗口 4。

## 5 文件

`plan.json`、`shell.rknn`、`s2_diag.rknn`、`s2_plancheck.rknn`、`emit_*.log`、
`footprint.json`、`emulate_*.json/.log`、`config_audit.json`、`csr_decode.json`、
`window3_protocol.json`、`run_window3.py`、`SHA256SUMS`。
