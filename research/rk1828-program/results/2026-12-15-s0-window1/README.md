<!-- claims-header -->

# 2026-12-15 — S0（192×128×96）离线生成与窗口 1 冻结

**状态：离线生成完成并冻结；窗口 1（仅 S0 主布局）协议已在 `window1_protocol.json` 冻结。**
本轮生成 0 次设备调用；窗口 1 的设备调用在另一份 `device/` 证据中，由 `run_window1.py` 在设备锁内执行。

## 1 生成器与输入审计

- 生成器：`make_s0_artifacts.py`（只读冻结的 `results/2026-12-14-generate-prereg/prereg.json`
  `a675226744f861bad0a27e91babef6def004a27c0b307d5e7c24d62849df06d9`、`tools/`；权重/输入由固定种子在脚本内生成）。
- 运行命令：
  ```bash
  cd research/rk1828-program
  strace -f -e trace=openat -s 300 -o results/2026-12-15-s0-window1/logs/strace.log \
      .venv/bin/python results/2026-12-15-s0-window1/make_s0_artifacts.py
  .venv/bin/python results/2026-12-15-s0-window1/audit_inputs.py
  ```
- 审计结果：`INPUT_AUDIT.json` → `forbidden_reads: []`。
  - 读取的仓库输入：`prereg.json`（1 个）、生成器自身（1 个）、`tools/`（11 个文件/缓存）、
    生成器自己的中间产物（6 个：plan/shell/container 回读）；`other: 0`。
  - 没有任何厂商 `.rknn`/`.weight`、`results/2026-12-10-operator-lowering`、`tmp/config-sem`、
    `tmp/compiler-probe`、`tmp/oracle-map` 或 `vendor-matmul-inventory.json` 被读取。
  - `.venv/lib/python3.12/site-packages`（numpy/flatbuffers/capstone/rknn.fbs）属运行时与 schema 库，不是厂商模型/容器。
  - 工具源文件 SHA256 在 `INPUT_AUDIT.json.tool_source_hashes`；原始 `openat` 在 `logs/strace.log`。

## 2 冻结的数据与 CPU 参考

- `SEEDS = {W1:20261215, W2:20261216, X1:20261217, X2:20261218, X3:20261219}`；
  `numpy.random.RandomState(seed).randn`，`×0.5`，落为 `float16`；记录在 `generation.json`。
- `W1/W2` 形状 `[128,96]`；`X1/X2/X3` 形状 `[1,192,128]`；均存 `.npy` 与原始 `<f2` `.bin`。
- CPU 参考：对 FP16 舍入后的 X、W 用 **float64** 做矩阵乘，存 `refs/ref_*.npy`：
  `W1_X1`、`W1_X2`、`W2_X3`、`W1_X3`。
- 严格档（C-1143）：`p99(|got-ref|) ≤ 0.001·max|ref|` 且 `count(|diff| > 0.01·max|ref|) == 0`。
- 离线模拟（以 FP16 舍入参考代替设备）：
  - `W1_X1` p99/scale `0.0001640`，tail 0；
  - `W1_X2` `0.0001617`，tail 0；
  - `W2_X3` `0.0001560`，tail 0；
  - `W1_X3` `0.0001587`，tail 0。
- 负对照预检：`p99(|W2_X3 − W1_X3|) / max|W1_X3| = 0.8977`（门槛 0.10），明显不同。
- 权重文件：512 B 前缀（`RKNX-W\0\0`，`+0x10 = payload`）+ `2·K·N = 24,576 B` 的
  `tools/rk1828_weight_pack` 布局；`W1/W2.weight` 各 25,088 B；pack/unpack 回环与 W1/W2 逐位相同。

## 3 两份布局（均已生成并离线自检）

| 布局 | x 起点 | reorder 目标 | internal | plan/容器 | 用途 |
|---|---|---|---|---|---|
| `main` | `A=49,152` | `O=36,864` | `98,304` | `main/plan.json` / `main/s0.rknn` | 窗口 1 首选（厂商相对布局） |
| `compact` | `O=36,864` | `O=36,864` | `86,016` | `compact/plan.json` / `compact/s0.rknn` | 主布局失败且归因布局时再用（本轮不上卡） |

- 两份 plan 均为 52 事件、4 kicks（`24,13,24,24`）、5 polls（`polls = kicks+1`）。
- 描述符向量全部由冻结 `prereg.json` 的几何字段 + 常量 manifest 合成；缺 lane/冲突即 fail-closed
  （本次无缺失）。load/copy RDMA 由 `tools/rk1828_desc_rules` 独立算出并与冻结 derived_words 逐字相同；
  reorder RDMA 由同一规则表按 reorder DPU 生成，常量 lane 与 manifest 一致。
- 每份布局均构建了：
  - 设备形态容器（`--no-verify`，M1 完成对形态）`s0.rknn`；
  - 自检形态容器（`--verify-src --no-mailbox-tail`）`s0_replay.rknn`，发射器自检 **self_check=pass**（290/290 设备写）；
  - `rk1828_footprint_check.py`：**ACCEPT**（main internal 98,304 / compact 86,016，weight 25,088，tensor 49,152）。
- 容器/计划 SHA256 见 `SHA256SUMS`；主容器
  `85b8d81d31688cb2f0935ebc72c7c3096187936b485cded0beac7d3d9a2896fb`，紧凑容器
  `48d91c986541708dd2a2c33f9ca1061020436db9b9f73c8aa928fdf0d260acd2`。

## 4 窗口 1 协议（已冻结；只跑 main）

`window1_protocol.json` + `run_window1.py`：

- **锁**：必须由
  `tools/rk1828_device_lock.py --purpose "S0 window1 main" --wait 0 -- ... run_window1.py`
  启动；脚本检查锁文件内容包含该 purpose，否则拒绝启动。
- **设备路径**：脚本记录并检查 `/dev/pcie-rkep-0000:02:00.0` 存在；记录 `/dev` 下的 `pcie-rkep*`。
- **健康 oracle**：窗口前一次、窗口后一次 `rk1828_onboard.health_check`（同一持锁窗口；
  资产与 SHA 记录在 `window1_result.json.health_assets`）。
- **正样本 2×2**（同 W1）：
  - X1 两次独立进程调用（`pos_X1_r1`, `pos_X1_r2`）；
  - X2 两次独立进程调用（`pos_X2_r1`, `pos_X2_r2`）。
  - 每次都要严格档通过；同输入的两次输出 `output-0.bin` 逐字节相同。
- **负对照**（1 次）：W2 × X3（`neg_X3`）；严格档匹配 `refs/ref_W2_X3.npy`，且
  `p99(|got − ref_W1_X3|) > 0.10·max|ref_W1_X3|`。
- **输出区哨兵**：`bin/rknn3_generic_runner --input-fill 0xA5` 在运行前把输出张量每个字节
  预填 `0xA5`（runner 的 `bind_tensors` 对所有输入/输出 memset）；`native.json.input_fill` 必须为 165，
  并记录输出中残留 `0xA5` 字节数及 `sentinel_not_all`。
- **输出格式断言**：output `dtype=1`（FLOAT16）、`shape=[1,192,96]`、`aligned_size=36,864`；
  input `aligned_size/source_bytes=49,152`；`api_run_ret=0`；输入回读 `input-after-0.bin` 与源文件相同。
- 所有调用都在同一个设备锁窗口内；任何 runner 错误/超时/元数据不匹配都会停止后续调用，
  仍会做窗口后健康检查并交失败证据。

## 5 冻结校验

```bash
cd research/rk1828-program
sha256sum -c results/2026-12-15-s0-window1/SHA256SUMS
# 自检字段见 selfcheck.json（全部 true）与 main/compact/footprint.json（ACCEPT）
```

冻结后不再改写本目录下的离线文件；窗口 1 的原始输出写入新目录 `device/`，不修改这里的文件。


## 6 复审补充（2026-12-15）

- **两次重启的记录**：主机 `journalctl` 显示 2026-12-15 00:33:27 为 `systemd-reboot.service`
  干净重启、09:21:02 为 `systemd-poweroff.service` 干净关机（09:21:37 启动）；两次日志中均无
  内核 panic/oops/PCIe/rkep 硬件错误。09:21 是用户人工复位；00:33 的发起者未在日志中记录
  （当时无 maoyu 登录会话），只能确认是干净主机重启，**不登记为设备掉线**。窗口 1 在
  09:21:37 启动后的 09:34:23 运行（13 分钟后），不在重启瞬间。
- **与 yanghuan 的协调**：用户 2026-12-15 复位后、窗口 1 前检查 `pgrep` 无 yanghuan /
  measurement / compile 相关进程；窗口 1 单次持锁运行，未自行处理对方进程。后续约定：
  共用同一 `/tmp/rk1828-device.lock` 或预约独占时段；执行者不 kill 对方进程。
- **`--command-bytes 126976` 的依据（容量常量）**：`126,976 = 0x1F000` 不是由形状推导；
  它是 22 个归档单算子容器中最小的声明 `command_size`（`Add-128x64` 与 `MatMul-128x64`
  均为 126,976），也是 C-1778 已上卡验证的 96×64×64 从零外壳/容器的同一容量。
  本次主布局发射程序 `code_sub=0xa7a8` + 设备形态 `2616 B` = 文件内终点 `0xB1E0`（45,536 B），
  余量 81,440 B；replay 形态 2,040 B 终点 `0xAFA0`。按容量常量登记，不声称它是最小值。
- **范围措辞**：S0 结果是**单算子、单趟、对齐形状、纯 MatMul（无常量操作数）、简单 1-D io 拷出、
  `core_mask=0x1`、FP16**；规则与常量从厂商观察中归纳，作用于一个厂商未编译过的精确形状。
  不宣称“不依赖厂商”或“能生成任意 GEMM”；“对齐 GEMM”能力项要等 S2 也通过才算完成。
- **耗时（只记录，不下结论）**：设备侧 `native.json.elapsed_us`：
  pos_X1_r1 543、pos_X1_r2 697、pos_X2_r1 554、pos_X2_r2 468、neg_X3 548 μs；
  进程含启动 `wall_s`：0.844 / 0.842 / 0.842 / 0.839 / 0.838 s。
  仅供窗口 3 之后的性能对照使用，本轮不作性能结论。
- **冻结完整性说明**：本节与 `<!-- claims-header -->` 是复审文档更新；`prereg.json`、
  `main/compact` 容器/plan/shell、权重/输入/参考、`run_window1.py`、`window1_protocol.json`
  与设备证据内容均未改变（离线 `SHA256SUMS` 仅更新 README 条目；设备 README 追加同一复审指针）。
