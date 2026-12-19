<!-- claims-header -->

# 2026-12-15 — S2（528×864×576）v2 预注册、离线生成与窗口 2 冻结

**状态：S2 预注册 v2 与离线产物已生成并冻结；窗口 2 只跑主臂 `main_189`（189/189/150）。**
生成阶段 0 次设备调用；设备证据另存 `device/`。

## 1 预注册 v2（在窗口 2 前冻结）

- 形状：`(M,K,N)=(528,864,576)`；FP16；主布局 `x at A=912,384`、`out [0,O=608,256)`、
  reorder 目标 `O`、`internal=1,824,768`；`weight_size=512+2·864·576=995,840`。
- 主臂：`main_189`，切块 **189/189/150**（C-1714；`K=864→M_max=189`）。
- 备选（仅预注册，不在窗口 2 主流程上卡）：
  - `main_176`：176/176/176（只归因到趟大小时用；16 对齐；C-1715 支持非厂商切法）
  - `compact_189`：紧凑布局 `x at O=608,256`、`internal=1,520,640`（仅归因布局时用）
  - `compact_176`：两者备选
- 命令容量：`command_bytes=126,976=0x1F000` 登记为带依据容量常量（最小归档 `command_size`，
  亦为 C-1778 96×64×64 已验证外壳容量）；本次设备程序 `code_sub=0xa7a8` + 5,864 B 终点
  `0xBE90`（48,784 B），余量 78,192 B；非形状推导。
- 失败归因（冻结）：
  - **整段错位或固定行块缺失** → 归因到 **32 B/行（16 列面板）逐趟步长**（只在 85 行趟上验证过，
    未在 189 行趟验证）；
  - **整趟没有输出** → 归因到 **189 行趟能否被硬件接受**。
- **规则表 fail-closed**：`rk1828_desc_rules.generate()` 只允许 3 个几何无关 key：
  - load `40804411:0:440005,800,1,800`
  - reorder `40804411:7:440005,800,1,800`
  - copyout `40802211:0:220005,800,1,800`
  S2 只用这 3 个 key（load 1 + reorder 1 + copyout 5 = 7 条 RDMA，集合恰为 3 key）。
  对 gemm DPU 探测的几何值 key `40802290:bc:...`（M_pass=189）与 `40802290:95:...`（M_pass=150）
  **不在规则表、也不在 allowlist**；构造器不为 gemm 生成 RDMA；任何非 allowlist key 触发
  `FAIL-CLOSED`。`geometry_valued_keys_hit: []`。

## 2 离线生成与自检

- 生成器：`make_s2_artifacts.py`；只读冻结 `prereg.json`（SHA `a6752267…df06d9`）与 `tools/`；
  权重/输入由固定种子生成。strace 审计：`INPUT_AUDIT.json` → `forbidden_reads: []`；
  读取仓库输入只有 prereg、生成器自身、tools（11 个文件/缓存）、生成器自己的 16 个中间产物。
- 四套变体（均 98 events；10 kicks `24,13×3,24×6`；11 polls）：
  | 变体 | layout | passes | internal | container SHA256 | replay self-check | footprint |
  |---|---|---|---|---|---|---|
  | `main_189`（主） | main | 189/189/150 | 1,824,768 | `0c51b562…5b64420f` | pass (710 写) | ACCEPT |
  | `main_176` | main | 176/176/176 | 1,824,768 | `0f59ac69…c07c64a6` | pass | ACCEPT |
  | `compact_189` | compact | 189/189/150 | 1,520,640 | `96f198d7…545bee24` | pass | ACCEPT |
  | `compact_176` | compact | 176/176/176 | 1,520,640 | `0491484c…a9843e6` | pass | ACCEPT |
- 主臂描述符：逐项通过冻结 `prereg.json.derived_words.S2` 校验；load/copy RDMA 与冻结 derived_words
  逐字相同；reorder RDMA 由规则表按几何 free key 生成，常量 lane 与 manifest 一致；无缺失 lane
  （fail-closed）。
- 权重/数据：种子 `W1=20261220, W2=20261221, X1=20261222, X2=20261223, X3=20261224`；
  `RandomState(seed).randn ×0.5 → float16`；W1/W2 `[864,576]`，X1/X2/X3 `[1,528,864]`；
  CPU 参考为 FP16 舍入后的 X、W 的 float64 矩阵乘。
- 离线 FP16 严格模拟：p99/scale = `0.0001314`（W1X1）、`0.0001480`（W1X2）、`0.0001487`（W2X3）、
  `0.0001285`（W1X3），>1% 尾部均为 0。负对照偏差 `p99(|W2X3−W1X3|)/max|W1X3| = 0.67174`
  （门槛 0.10），明显不同。
- 权重文件 `W1.weight/W2.weight` 995,840 B；pack/unpack 回环逐位相同。

## 3 v2 附带：S1 尾块 addend 冻结（留给窗口 3，不执行）

`S1-tail-addend-v2.json` 冻结了从 M=68/100/108 三点得到的闭式（K=N=64 四行装载尾块）：
`src=(M−4)·32`、`dst=2·O−512=4·N·(M−2)`；S1=92 时 `src=2,816`、`dst=23,040`。
范围限 `K=N=64`；E4（M=116/196）暂不跑。

## 4 窗口 2 设备协议（已冻结；只跑 main_189）

`window2_protocol.json` + `run_window2.py`：

- 锁：`tools/rk1828_device_lock.py --purpose "S2 window2 main" --wait 0 -- ... run_window2.py`；
  脚本检查锁内容，否则拒绝。
- 设备节点：`/dev/pcie-rkep-0000:02:00.0`；前后各一次健康 oracle（同一持锁窗口）。
- 正样本 2×2：W1 × X1 与 X2，各两次独立进程调用；每次严格档；同输入两次输出逐字节相同。
- 负对照：W2 × X3 一次；严格档匹配 `refs/ref_W2_X3.npy`，且对 `refs/ref_W1_X3.npy` 的
  `p99/scale > 0.10`。
- 输出哨兵：`--input-fill 0xA5`；输出 `[1,528,576]` FP16、aligned_size 608,256；
  input aligned/source 912,384；记录残留 0xA5 字节数；输入回读与源相同。
- 结果 `device/window2_result.json` 同时携带冻结的失败归因与规则 key fail-closed 记录。

## 5 审计与冻结

```bash
cd research/rk1828-program
python3 -c "import json;print(json.load(open('results/2026-12-15-s2-window2/selfcheck.json'))['rdma_rule_keys_used'])"
sha256sum -c results/2026-12-15-s2-window2/SHA256SUMS
```

生成器输入审计：`INPUT_AUDIT.json`、`logs/strace.log`；容器/计划/权重/输入/参考/协议/运行器哈希见
`SHA256SUMS`。窗口 2 原始输出另存 `device/`，不修改本目录离线文件。
