<!-- claims-header -->

# S2 reorder vs vendor 512×576×128 — offline comparison

`compare.json` compares S2 main_189 reorder DPU/RDMA words, pointer offsets and layout with the
vendor-compiled `results/2026-12-10-gemm-envelope/512x576x128/model.rknn`
(SHA256 `b2ac5e66…e15664e2`, geometry M=512,K=128,N=576).

## Descriptor words

Only M-dependent lanes differ; all other DPU/RDMA lanes are byte-identical:

| block | lane | vendor (M=512) | S2 (M=528) | expected M dependence |
|---|---|---|---|---|
| DPU 0x40804411/0x18339ce7 | w5 | `0x000701ff` | `0x0007020f` | low half = M−1 (511→527) |
| DPU | w6 | `0x003f0023` | `0x00410023` | high half = ((M+6)//8)−1 (63→65); low R−1=35 same |
| RDMA 0x00440005/0x800 | w6 | `0x000001ff` | `0x0000020f` | M−1 (511→527) |
| RDMA | w7 | `0x000001f8` | `0x00000208` | M−8 (504→520) |
| RDMA | w8 | `0xffffba00` | `0xffffb7d0` | −M·(R−1) (−17920→−18480, R=36) |

- DPU w4/w9/w10/w11 are identical (`0x230007`, `0xfc`, `0x24`, `0`; same N=576/R=36).
- **Unexplained differences: none.**

## Pointer/layout check

- Vendor 512x576x128: internal_size `1,441,792` (0x160000); reorder source internal+`0x40000`
  (262,144), dest internal+`0xD0000` (851,968); `source+O == dest` (O=589,824);
  `dest+O == 1,441,792 == internal_size` (inside; ends at internal end).
- S2 main_189: internal_size `1,824,768`; reorder source internal+`0`; dest internal+`608,256`
  (O); `source+O == dest`; `dest+O == 1,216,512 <= internal_size` (inside, margin 608,256).
- Different absolute offsets follow the different geometry (512x576x128 is wide, z>x; S2 has
  K>N with output at 0); both obey the narrow/reorder convention source→dest=source+O and stay
  inside internal.

## Has 512x576x128 been run on device?

**No archived device run was found.** `512x576x128/build.json` has `"device_execution": false`;
all `results/2026-12-10-gemm-envelope/*/build.json` have `device_execution: false`; the only
`trace.json` is an offline emulator trace with fixed `csr_0x7d0` idle (`returns 0 ... no timing`).
Therefore this vendor container is a **reference to run in the next window**, not an
already-hardware-accepted control.
