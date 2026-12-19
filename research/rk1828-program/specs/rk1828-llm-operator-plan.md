# RK1828 LLM 算子计划（SmolLM2-135M 作为实现实例）

目标（用户 2026-12-02 改定）：**在 RK1828 上适配跑起一个 LLM 需要的基本算子，以 SmolLM2-135M 作为实现实例。**
用户同时裁定两条口径：

1. 终点 = **算子级逐项验收 + 一层 SmolLM2 decoder block 端到端**（不承诺整模型多 token 生成）。
2. **执行只能用我们自己的 RV32 控制程序与自己生成的寄存器配置**；vendor 编译器只用于取参考
   （参考 trace / 参考数值），不得让它的产物上卡执行。

## SmolLM2-135M 事实（HF config.json 已取：hf-mirror，revision 记为 prepare 产物）

hidden 576、intermediate 1536、30 层、head 9 / kv-head 3（head_dim 64）、vocab 49152、
eps 1e-5、rope theta 1e5、SiLU(SwiGLU)、无 bias、**tie_word_embeddings=true**、权重 bf16
（我们以 FP16 承载，bf16→fp16 的舍入在参考里显式复现）。

## 算子清单与形状（M = token 数；decode M=1，prefill M=S）

| # | 算子 | 硬件映射候选 | 关键形状 (K,N,M) |
|---|---|---|---|
| O1 | embedding 取行 | RDMA copy（按 token 偏移） | 576 行 × 49152 |
| O2 | RMSNorm | EW 平方 + 行归约 + rsqrt(LUT/表) + EW 乘 | 576 |
| O3 | QKV 投影 | 1×1 conv (=GEMM) | (576,576,1)+(576,192,1)×2 |
| O4 | RoPE（非交错） | EW 乘加（cos/sin 表）或 copy+EW | 64/head |
| O5 | QKᵀ + causal mask + softmax | 1×1 conv + LUT(exp) + 行归约 | (64,S,9) |
| O6 | PV | 1×1 conv | (S,64,9) |
| O7 | O 投影 / residual | 1×1 conv + EW add | (576,576,1) |
| O8 | SwiGLU（gate/up/silu/乘） | 1×1 conv ×2 + LUT + EW mul | (576,1536,1) |
| O9 | down + residual | 1×1 conv + EW add | (1536,576,1) |
| O10 | lm_head（本轮只做形状可行性） | 1×1 conv | (576,49152,1) |

## 方法（沿用已验收的 conv 方法论）

1. **取参考**：用 vendor rknn3 编译器把目标形状编译成最小 ONNX（单算子）→ 得到参考 trace 与参考数值。
   这一步只读、只存档，产物不上卡执行。
2. **解字段**：按 C-51/C-90/C-92 的方法，对每个（几何 × 通道 × 分型）样本做字段映射，规则必须能复现模板原值。
3. **自写执行**：用 `tools/rk1828_gen_config.py` 的规则引擎生成完整写流 → 自写 RV32 程序提交 → 上卡。
4. **盲留出**：新形状先冻结预测与独立 CPU 参考，再跑；数值通过 ≠ 配置逐字正确，需全计划逐写核对。

## 阶段与门禁

| 阶段 | 内容 | 通过判据 |
|---|---|---|
| P0（离线） | SmolLM2-135M 权重/配置取回并固化；逐算子 CPU 参考（FP16 语义）；形状表 | 参考可复算、权重 sha256 固定、CPU 参考自洽 |
| P1 | **1×1 GEMM 泛化**：ic/oc 由 8/16 扩到任意 K/N（先小形状 K=64/N=32/M=8） | 盲留出数值在 ref_max/256 内 + 全计划逐写核对 |
| P2 | DPU 元素级：平方/乘/加 + LUT（SiLU、exp） | 同上；若 DPU 不可达则明确记为"CPU 承担"并降级该算子主张 |
| P3 | 行归约（ones-GEMM 或 PPU）与 rsqrt 表域 | 同上，含值域拒绝条件 |
| P4 | 一层 decoder block 端到端（O2–O9） | 与 CPU 参考逐元素比对在冻结预算内；输入敏感性 |
| P5 | 收口 | CLAIMS 五级分级 + 独立复核 + REPORT |

## 已知风险（写在前面）

- **R1**：RK1828 的 DPU 元素级/LUT 配置**完全未解**（`specs/task-template.md` 只记录 conv 用到的字段）。
  P2 可能整段变成"CPU 承担"，那时一层 block 就不是纯设备执行，主张必须相应降级。
- **R2**：oc 可能受限于硬件（例如每实例通道上限）；K=1536、N=49152 属外推，必须逐级放量而不是一次跳。
- **R3**：M=1（decode）与 M=S（prefill）在分型（A/B）上落在不同分支。
- **R4**：bf16 权重→FP16 承载会引入与预训练数值的固定偏差；参考必须复现同一舍入。

## 纪律（沿用）

设备调用全部经 `tools/rk1828_serial_calib.py` 串行门禁；每次调用前后厂商基线 oracle
`0x15ad8318e64ce586`；掉电/失健康即停并等复位；单变量 + 先写 `PREDICTION.md`；
新结论只进 `CLAIMS.md`；不重跑旧 tag、不改已冻结产物。
