<!-- claims-header -->

# Window 4 — control window device evidence (S0 diagnostic control + vendor 512×576×128 reference)

**Result after offline analysis correction: both approved arms executed once; health pre/mid/post
PASS; `window_complete_corrected = true`.** No S2 variant, no S1, and no new vendor compile was run.
No device call was repeated after the frozen script's parser bug (see Erratum).

- Lock: `pid=36450 purpose=control window4 s0diag+vendor512 at=2026-12-15T10:14:17`
  (both arms and all three health checks ran inside this one lock).
- Device node: `/dev/pcie-rkep-0000:02:00.0` present; `device_nodes` in `window4_result.json`.
- Health oracle: pre/mid/post all **PASS**, checksum `0x15ad8318e64ce586` (exit 0).
- Protocol SHA: `87f98095ccb4274a2b2b481a1dfa13f6d224e51c6781641185e18e6243e25459`.

## Erratum: frozen analysis script bug (raw data intact, no rerun)

The frozen `../run_window4.py:201` looked up `cfg["expected_polls"]` instead of
`protocol["s0_diag_interpretation"]["expected_polls"]`, raising `KeyError('expected_polls')`
while parsing the already-captured S0 diagnostic output. Therefore the original
`window4_result.json` retains `device_failure = "arm1_s0_diag: arm1 parse failed: 'expected_polls'"`
and `window_complete = false`; both raw calls had already completed, and health mid/arm2/post ran.
The frozen script/protocol and all raw files are unchanged; `analyze_window4.py` re-parses only the
captured raw outputs (no device calls) and writes `window4_analysis.json`.
`window4_analysis.json` gives the corrected result and independently re-decodes the scratch words
from `output.npy` and recomputes the vendor strict metric.

## Arm 1 — S0 diagnostic control (1 call; not a numeric test)

- Container: `s0_diag/s0_diag.rknn` SHA256 `198ac0ff28711dcfa443784458b37a64904bf98b22588db5b7e2c94e870f7561`
  (same plan/shell as frozen S0 main; 26/26 config-filtered writes and 4 kicks identical).
- Runner: rc=0, not timed out, `api_run_ret=0`, `elapsed_us=487`, wall 0.847 s;
  input W1/X1 contract `[1,192,128]` FP16 layout 0 aligned 49,152 matched; output
  `[1,192,96]` FP16 layout 0 aligned 36,864; input readback matches source; output sentinel
  not all (18,483 residual 0xA5 bytes; diagnostic block overwrote the beginning).

### Decoded SC block (`device/s0_diag/scratch.json`, re-decoded in analysis)

| field | value |
|---|---|
| stage | **5** |
| polls | **5** |
| reason | **4** (fixed diagnostic epilogue write; NOT success/idle/no-hang) |
| iters | **17** |
| raw_first | `0x80000000` |
| csr_last | `0x80100105` |
| raw_gate / zero | `0x00000005` / `0x00000005` |
| mark | `0xA5A5A5A5` |
| io0 / io1 / const / internal | `0x000e5000` / `0x000f2000` / `0x000c5000` / `0x000cc000` |

| stage | ring slot | meaning | raw | raw & 0x80000300 | iters |
|---|---|---|---|---|---|
| 1 | 0 | readiness before load kick | `0x00000000` | `0x00000000` (idle) | 0 |
| 2 | 1 | waits load | `0x80000100` | `0x80000100` (non-busy) | 14 |
| 3 | 2 | waits gemm | `0x80100104` | `0x80000100` (non-busy) | 1 |
| 4 | 3 | waits reorder | `0x80100105` | `0x80000100` (non-busy) | 1 |
| 5 | 4 | waits copyout | `0x80100105` | `0x80000100` (non-busy) | 1 |
| — | 5 | unused for 5 polls | `0x00000000` | — | 0 |

- `control_parsed = true`: all 5 polls reported (stage=5, polls=5, reason=4, mark valid).
- **`reason=4` is still not a success/idle verdict** (window-3 erratum rule). What this control adds:
  the diagnostic build of the same frozen S0 main config whose numeric window-1 run PASSED reports
  non-busy sampling values `0x80100105` at the reorder and copyout polls with `iters=1` — the same
  class of non-busy `0x801001xx` samples seen in S2 diag (`0x80100101`), not idle zeros. This is a
  raw sample observation; no certified engine-bit attribution is made.

## Arm 2 — vendor 512×576×128 original container (1 call)

- Container: `vendor_512/model.rknn` SHA256 `b2ac5e66e6ef16edd06a46c8c4ff6b5902e1c44bb22d6275bd40e16ce15664e2`
  (copy unchanged from `results/2026-12-10-gemm-envelope/512x576x128/`, whose build.json had
  `device_execution=false`; this is the first recorded device run). Weight SHA256
  `0560cd9bd05e39ab645a2263fe77fb558fa9064028997927c5b72f0932e307fe`.
- Input/ref: `inputs/vendor512_X.bin` seed 20261225; CPU float64 reference of FP16 X and unpacked
  FP16 W. Runner rc=0, not timed out, `api_run_ret=0`, `elapsed_us=960`, wall 0.847 s;
  input `[1,512,128]` FP16 layout 0 aligned 131,072 matched; output `[1,512,576]` FP16 layout 0
  aligned 589,824 matched; input readback matches source.
- Output: 589,824 bytes, SHA256 `492bb89cd12986450abc715abac6a8a82c4614a25583e7685f0d036bc1656b80`,
  3,845 residual 0xA5 sentinel bytes (not all), finite = true.
- Numeric vs CPU reference: `p99/scale = 0.0001271017408`, tail >1% = 0, max_abs = 0.0002441141,
  strict **PASS**.
- **Hardware acceptance = true; numeric informational = true.** The vendor-compiled container
  with R=36 and a single reorder of O=589,824 bytes executes cleanly and produces the expected
  numeric result on this device. This confirms hardware acceptance of that vendor container/size;
  it does not by itself re-validate our generated S2 container (S2 remains unresolved).

## Files

- `window4_result.json` (original frozen-script result, with the parser error retained),
  `window4_lock_run.log`, `health-pre.log`, `health-mid.log`, `health-post.log`, `rt_output0.npy`
- `s0_diag/{runner.log,native.json,output-0.bin,output.npy,scratch.json,decode.log,input-after-0.bin}`
- `vendor_512/{runner.log,native.json,output-0.bin,output.npy,input-after-0.bin}`
- `analyze_window4.py`, `window4_analysis.json` (corrected offline analysis), `README.md`,
  `SHA256SUMS`
