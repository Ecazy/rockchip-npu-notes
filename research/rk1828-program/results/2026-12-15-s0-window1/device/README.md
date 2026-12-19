# Window 1 — S0 main layout device evidence

**Result: `window_pass = true` (frozen protocol).** Only S0 main was run; no S2/S1 calls were made.

- Container: `main/s0.rknn` SHA256 `85b8d81d31688cb2f0935ebc72c7c3096187936b485cded0beac7d3d9a2896fb`
- Runner: `bin/rknn3_generic_runner` SHA256 `79dd1854bc748689234582920430b1fabbb438d675b9a796259a04453ff7537a`
- Device lock: `pid=12096 purpose=S0 window1 main at=2026-12-15T09:34:23` (captured while held;
  all 7 device calls — health pre, 4 positive, 1 negative, health post — ran inside this one lock)
- Device node: `/dev/pcie-rkep-0000:02:00.0` present; `device_nodes` list in `window1_result.json`
- Health oracle: pre/post **PASS**, checksum `0x15ad8318e64ce586` (exit 0)
- Output sentinel: generic runner `--input-fill 0xA5`; all calls `input_fill=165`, sentinel not all,
  residual `0xA5` bytes 80/80/81/81/76 out of 36,864 (random data; no un-overwritten output).

## Positive 2×2 (W1)

| call | input | rc | shape/dtype/layout | output SHA256 | strict p99/scale | tail >1% | strict |
|---|---|---|---|---|---|---|---|
| pos_X1_r1 | X1 | 0 | [1,192,96] / 1 / 0 | `cecabe2c…eea58` | 0.000164014 | 0 | PASS |
| pos_X1_r2 | X1 | 0 | [1,192,96] / 1 / 0 | `cecabe2c…eea58` | 0.000164014 | 0 | PASS |
| pos_X2_r1 | X2 | 0 | [1,192,96] / 1 / 0 | `44859b4f…f13e4` | 0.000161729 | 0 | PASS |
| pos_X2_r2 | X2 | 0 | [1,192,96] / 1 / 0 | `44859b4f…f13e4` | 0.000161729 | 0 | PASS |

- X1 pair bitwise identical: `true` (`cecabe2cbc7450bc539d5f0a52bee926aabc7bfde56fa31acf26ef3a799eea58`)
- X2 pair bitwise identical: `true` (`44859b4f435a799f96916902331076de86034cf0b8fbc328a08e74a540bf13e4`)
- Every call: `api_run_ret=0`, `api_run_ret`/input readback matched source, finite output.

## Negative control (1 call, W2 × X3)

| call | rc | output SHA256 | strict vs W2·X3 (p99/scale, tail) | deviation vs W1·X3 |
|---|---|---|---|---|
| neg_X3 | 0 | `2bdb2ad00161…` | 0.000156046, tail 0, PASS | p99/max|W1·X3| = **0.897755** (>0.10 threshold), max_abs 16.1126 |

## Files

- `window1_result.json`: full machine-readable result (calls, strict metrics, pairs, health, lock, device node)
- `window1_lock_run.log`: lock runner stdout
- `health-pre.log`, `health-post.log`: vendor oracle baselines
- `pos_X1_r1/`, `pos_X1_r2/`, `pos_X2_r1/`, `pos_X2_r2/`, `neg_X3/`: `runner.log`, `native.json`,
  `output-0.bin`, `output.npy`, `input-after-0.bin`
- `rt_output0.npy`: last health-oracle output (not S0)
- `SHA256SUMS`: hashes of all files above

Waiting for user judgment before window 2 (S2).


## Review note (2026-12-15)

- 00:33 重启为主机 `systemd-reboot.service` 干净重启，09:21 为用户人工复位（`systemd-poweroff.service`）；
  无内核/PCIe/rkep 错误，不登记为设备掉线；窗口 1 在 09:21 启动后 13 分钟运行。
- 运行前无 yanghuan 相关进程；后续共用同一设备锁或预约独占时段（执行者不 kill 对方进程）。
- `--command-bytes=126976=0x1F000` 登记为容量常量（最小归档 `command_size`，亦为 C-1778 96×64×64
  已验证外壳容量）；发射程序终点 0xB1E0，余量 81,440 B；非形状推导。
- 耗时仅记录（见 `../README.md` 复审补充）；范围限单算子/单趟/对齐/纯 MatMul/core_mask 0x1。
