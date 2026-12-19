<!-- claims-header -->

# P2-E RoPE NBUF Level (`full`)

- `ok`: `True`
- `hardware_verified`: `True`
- `same_offset_alias_isolation`: `unverified`
- `layout`: `{"cos_nbuf_offset": 35840, "input_nbuf_offset": 0, "nbuf_data_bytes": 107520, "nbuf_end": 107520, "sin_nbuf_offset": 71680, "tolerance": 0.03}`
- `metrics`: `{"output_finite": true, "output_max_abs_vs_fp32": 0.0017113685607910156, "output_sha256": "c8a56c850f92ccff1faaa052f8d8f4bade38b3d46109ae6ee6ca55eee92f97e8", "p_cos_finite": true, "p_cos_max_abs_vs_fp32": 0.0007600784301757812, "p_cos_sha256": "4ed4f1b030e6be2ead5f012397e0a5ab0d49e03f37ee6b37c6b3e87ec2ef885f", "p_sin_finite": true, "p_sin_max_abs_vs_fp32": 0.00048828125, "p_sin_sha256": "e3de9b3659b03d421e22bf76e6459fd71e1ee69b41ab69b3137622c1d30970d2", "reference_formula": "(input*sin)@r_wt + input*cos", "tolerance": 0.03}`

- Live hardware run; health oracle before/after is in this directory. NBUF-path results keep same_offset_alias_isolation=unverified.

Authoritative claims ledger: [`CLAIMS.md`](../../CLAIMS.md).
