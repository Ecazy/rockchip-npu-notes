<!-- claims-header -->

# Reorder descriptor field scan (offline)

`scan.json` scans every parseable repository `*.rknn` with
`tools/rk1828_compiler_probe::static_table` plus the 22 `schema.json` operator containers.
It collects reorder descriptors (class `0x40804411`, mode `0x18339ce7`) and their `w6` high half.

Findings:

- 173 `.rknn` parsed; 170 reorder groups across 170 distinct containers; no container has more
  than one reorder group.
- `w6` high-half maximum: **95 (`0x5f`)** in `tmp/compiler-probe/containers/R768.rknn`
  (M=768, K=64, N=64; one reorder block; `w6=0x005f0003`; 13 slots).
- Only value >63 is 95. M=512 containers (`R512.rknn`, `512x576x128/model.rknn`,
  `512x192x64/model.rknn`) all have `w6` high=63 and one reorder block.
- `schema.json` 22 operator containers: `w6` high max 35 (Softmax-280 family), MatMul max 34.
- Therefore the hypothesis "w6 high half is a 6-bit field, so M>512 overflows and the vendor must
  split reorder" is **refuted** by existing vendor-compiled R768. M=528's high=65 lies within the
  observed vendor value 95. No new vendor compile was run.
- Scope: only archived parseable vendor containers + schema mirrors; unparsed containers not
  covered; no extrapolation to arbitrary M or hardware field width; does not change S2's unresolved
  hang location.
