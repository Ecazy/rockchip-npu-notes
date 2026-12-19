<!-- claims-header -->

# Erratum for device3/README.md (original frozen at ce7f0c1)

Original files `device3/README.md` and `device3/SHA256SUMS` are restored to their `ce7f0c1`
state and are not rewritten; this append-only erratum records the corrected interpretation.

- **`reason=4` is not a success/idle/no-hang verdict.** The diagnostic epilogue
  (`--diagnose`) writes `SC[reason]=4` unconditionally at the report path. The original README
  title "no hang reproduced" and the original mapping `reason=4 → completed_all_polls` overstate
  this; the raw `window3_result.json.decision_rule` string also carries that old text.
- Corrected reading of the actual SC block: stage=11, polls=11, iters=362; first 5 polls
  consumed 356 iterations (poll1 readiness, poll2 load, poll3-5 three gemm passes); from poll6
  (waiting reorder) through poll11 each poll exited in 1 iteration with CSR `0x80100101`
  (bit8 set, non-busy). `raw_first=0x80000000`; last-six ring is all `0x80100101`/iters=1.
  The build reached the report path and did not hit the 200000 bound, but this is **not**
  a numeric or clean-idle result; no `main_176` was run.
- The 6-bit overflow hypothesis for reorder `w6` is refuted by vendor `R768.rknn` (C-1838);
  the S2 reorder descriptor differs from vendor 512x576x128 only in M-dependent lanes
  (C-1839 / `results/2026-12-15-reorder-compare/`).
