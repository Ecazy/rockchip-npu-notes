<!-- claims-header -->

# Window 2 — S2 main_189 (189/189/150) device evidence — FAIL (no numeric output)

**Result: `window_pass = false`.** S2 main_189 did not produce numeric output; all 5 calls returned
rc=0/`api_run_ret=0` but the output window contains only the sentinel plus the bounded-poll marker.
Fallbacks `main_176` / `compact_189` / `compact_176` were **not** run.

- Container: `main_189/s2.rknn` SHA256 `0c51b562d3bce957dc4fd18116d258d800e040c83e0e4e53789ae4235b64420f`
- Runner: `bin/rknn3_generic_runner` SHA256 `79dd1854bc748689234582920430b1fabbb438d675b9a796259a04453ff7537a`
- Lock: `pid=18155 purpose=S2 window2 main at=2026-12-15T09:42:02` (all device calls inside one lock)
- Device node: `/dev/pcie-rkep-0000:02:00.0` present.
- Health oracle: pre/post **PASS**, checksum `0x15ad8318e64ce586`, exit 0.
- Rule keys: only the 3 geometry-free allowlisted keys used; `geometry_valued_keys_hit: []`;
  geometry-valued gemm probe keys `40802290:bc:...` / `40802290:95:...` were not used.

## Observed output

- Each call output `[1,528,576]`, FLOAT16, aligned_size 608,256.
- Input readback matches source; input_fill=0xA5.
- **Only 8 bytes** of the output differ from 0xA5, at file offsets **512..519**
  (FP16 elements 256..259):
  - u16[256:260] = `0x630c, 0x4000, 0x0042, 0x8020`
  - as FP16: `902.0, 2.0` then raw CSR sample `0x80200042`
  - emitter convention: `(900+reason, reason)` → **reason=2 = poll bound hit**; sample `0x80200042`
- Remaining **608,248 / 608,256** bytes stay `0xA5`; no DPU numeric output.
- All 5 calls (X1, X2, W2×X3; different inputs/weights) have the **same** output SHA256
  `ad3df861e43002dcef200c0e5e7c1ed00a136dae8cf10ffd814f8d97c26bf953` (sentinel + marker only).

## Strict/negative checks (all fail as expected for no numeric output)

| call | elapsed_us (record only) | p99/scale | tail >1% | strict |
|---|---|---|---|---|
| pos_X1_r1 / r2 | 9017 / 9181 | 0.481731 | 291110 | fail |
| pos_X2_r1 / r2 | 9051 / 9045 | 0.537713 | 292411 | fail |
| neg_X3 | 9059 | 0.539775 | 292537 | fail |

- Same-input pairs are bitwise identical only because both are the identical sentinel+marker.
- Negative deviation vs W1·X3 is 0.474295 (not meaningful without numeric output).
- Wall times ~0.864–0.871 s (process-inclusive); recorded only, no performance conclusion.

## Failure attribution (corrected 2026-12-15)

- **判定：整趟无数值输出，挂起位置未定（bounded-poll reason=2，raw CSR `0x80200042`）。**
  不归因到 189 行趟。上一轮预注册的“整趟无输出→189 行趟硬件接受度”二选一过粗：S2 相对
  S0 同时改变了 3 趟提交/10 kick、单次 528×864 load、CNA 桶 n=10、995 KB 权重与 5 笔拷出，
  挂起发生在哪一步，本窗口证据无法区分。
- 32 B/行面板步长归因适用于“有数值输出的整块错位/固定行块缺失”，本次未观察到数字输出，
  也不适用。
- 标记只给出 reason=2 与 raw CSR `0x80200042`，不含 poll/submission 序号；下一步用窗口 3
  的 `--diagnose --shared-diagnose` 变体读取 stage / poll / ring 定位。
- CSR `0x80200042` 按仓库已知布局只确认 **bit31 busy、bits8/9 故障位为 0**；其余置位
  bit21/bit6/bit1 无已认证的引擎映射，不能据此指定某引擎 busy。
- 未运行 `main_176` / compact 备选；等待窗口 3 诊断结果后再决定是否跑 `main_176`。

## Files

`window2_result.json`, `window2_lock_run.log`, `health-pre.log`, `health-post.log`,
`pos_X1_r1/`, `pos_X1_r2/`, `pos_X2_r1/`, `pos_X2_r2/`, `neg_X3/` (runner.log, native.json,
output-0.bin, output.npy, input-after-0.bin), `rt_output0.npy` (health oracle output),
`SHA256SUMS`.
