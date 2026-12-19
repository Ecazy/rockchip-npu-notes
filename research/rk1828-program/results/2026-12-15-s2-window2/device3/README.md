<!-- claims-header -->

# Window 3 — S2 diagnostic variant `diag_189` (1 call) — no hang reproduced

**Result: the diagnostic build did not hit a poll bound; it executed all 11 polls and reached the
diagnostic report. Per the frozen decision mapping (`reason=4` → `completed_all_polls`), `main_176`
was NOT run.** Awaiting judgment.

- Container: `diag_189/s2_diag.rknn` SHA256 `0f2a045d3295fd4785c11fbd091956a05fb92eea1e38cea3fd5fa4b809e8b53c`
  (same plan/shell/config words as `main_189`; config audit 66/66 config writes + 10 kicks identical;
  plancheck replay `self_check=pass`; footprint `ACCEPT`).
- Lock: `pid=25254 purpose=S2 window3 diag at=2026-12-15T09:51:21` (single call inside one lock)
- Device node `/dev/pcie-rkep-0000:02:00.0` present; health pre/post **PASS**
  (`0x15ad8318e64ce586`); output sentinel `input_fill=0xA5`.
- Input W1/X1; rc=0, `api_run_ret=0`, `elapsed_us=683`, wall 0.86 s.
- Diagnostic output (executable 2x2? no; output overwritten by SC block; **not a numeric test**).

## SC block decoded by `tools/rk1828_decode_scratch.py`

| field | value |
|---|---|
| stage | **11** |
| polls | **11** |
| reason | **4** (diagnostic epilogue sets this unconditionally at report) |
| iters | **362** total |
| raw_first | `0x80000000` |
| csr_last | `0x80100101` |
| raw_gate | `0x00000005` |
| zero | `0x00000005` |
| mark | `0xA5A5A5A5` |
| dev04 | `0x00030067` |
| io0 / io1 / const / internal | `0x00377000` / `0x00457000` / `0x000c5000` / `0x001b9000` |
| poll_raw0..5 | all `0x80100101` |
| poll_it0..5 | all `1` |

- All 11 poll stages ran; final report was reached. Stage 11 is the final poll (waiting copy4);
  stage/mapping in `diag_189/README.md §4`.
- `reason=4` is not a verdict: the diagnostic epilogue writes 4 at the report path. `csr_last` and
  the last-six ring are `0x80100101`: `0x80100101 & 0x80000300 = 0x80000100`, i.e. **non-busy,
  bit8 fault sample** (not idle); the diagnostic poll continues on a fault sample. `raw_first`
  `0x80000000` is the first non-zero sample. Total iters 362, with the last six polls each 1
  iteration, so the first five polls account for 356 iterations. The ring retains only the last six.
- Per the frozen decision mapping this is **`completed_all_polls`** (reason=4), not `gemm_pass1`
  (stage=3, reason=2). Therefore **no `main_176` fallback was run**, and no numeric result is claimed.
- The normal `main_189` failure (window 2: bounded-poll reason=2, raw `0x80200042`) was **not
  reproduced** by this diagnostic build; its raw CSR sequence differs. We do not attribute a
  specific stage or engine from this observation; it shows code/timing/poll-path sensitivity that
  needs judgment.

## CSR decode note

`0x80100101` bits set: 31, 20, 8, 0; masked `& 0x80000300 = 0x80000100` (non-busy fault bit8).
`0x80200042` (window 2) bits set: 31, 21, 6, 1; masked `& 0x80000300 = 0x80000000` (busy).
Repository-known CSR 0x7d0 layout only certifies bit31 busy and bits8/9 fault mask; there is no
certified per-engine busy bit mapping (the `enable_mask` bit table is a different register).

## Files

`window3_result.json`, `window3_lock_run.log`, `health-pre.log`, `health-post.log`,
`diag_call/{runner.log,native.json,output-0.bin,output.npy,scratch.json,decode.log,input-after-0.bin}`,
`rt_output0.npy` (health oracle output), `SHA256SUMS`.
