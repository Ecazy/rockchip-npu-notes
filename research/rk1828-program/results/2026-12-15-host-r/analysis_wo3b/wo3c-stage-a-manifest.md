# WO-3c 阶段 A：证据落盘与工作区隔离清单（A1—A4）

## 1. 提交与隔离摘要

- **基底提交**：`b420389df15b4b0c1f5c0d1b3f67d4e193de5924`（分支 `feature/rk1828-rv32-migration`）。
- **原 `stash@{0}` 保全核验**：原 `review 20:02: unrelated pre-existing worktree edits (not WO-3a, 16:51-17:00)` 在压入新 stash 后顺延为 `stash@{1}`，对象 SHA1 仍为 `f4a2577dcfab84df3f42babebacca57665a52a8e`，零字节改动。
- **A3 新隔离重构（当前 `stash@{0}`）**：`restructure-2026-12-16 (unreviewed)`，对象 SHA1 为 `c8928d0fd0fda9fb560e25335fa5500ae35ff0a9`，共隔离 **134** 条与 WO-3 无关的文档重构、删除及拆分文件（含 `claims/*.md`、`Makefile`、根目录移动文档等）。
- **A1 / A2 单独提交范围**：仅包含 WO-3 / WO-3b 的客户端、协议说明、单测、`results/2026-12-16-wo3-stage-c*`、`results/2026-12-15-host-r/{t4-*,m1-*,stage-c-*,c3-reboot*,analysis_wo3b,scripts_wo3b}` 证据归档，以及在 `b420389` 版 `CLAIMS.md` 上追加的 `C-1866`—`C-1869` 共 4 行台账记录（明确限定在“厂商 proxy 常驻条件下”）。

## 2. 已提交路径分组（A1）

1. `research/rk1828-program/CLAIMS.md`（仅在 `C-1865` 后追加 `C-1866`、`C-1867`、`C-1868`、`C-1869` 共 4 行）
2. `research/rk1828-program/specs/host-runtime-protocol.md`
3. `research/rk1828-program/tools/rk1828_host_client.py`
4. `research/rk1828-program/tests/test_host_client.py`
5. `research/rk1828-program/results/2026-12-16-wo3-stage-c/`、`2026-12-16-wo3-stage-c-v2/`、`2026-12-16-wo3-stage-c-v3/`、`2026-12-16-wo3-stage-c-v4/`
6. `research/rk1828-program/results/2026-12-15-host-r/` 下的 `t4-2/`、`t4-2-post-health/`、`m1-batch-1/`、`m1-batch-2/`、`m1-batch-2-post-health/`、`stage-c-post-check/`、`stage-c-v2-post-check/`、`c3-reboot6-post-health/`、`c3-reboot7-post-health/`、`analysis_wo3b/`、`scripts_wo3b/`

## 3. 已隔离至 `stash@{0}` 的 134 条路径（A3）

```text
MODEL-NOTES.md
README.md
RKNPU-STATUS.md
SOURCES.md
TUNING.md
chips/rk1828-architecture.md
chips/rk1828-portability.md
chips/rk3588.md
datatypes.md
depthwise-conv.md
docs/CAPABILITIES.md
docs/KNOWLEDGE-BASE-AUDIT-2026-10-14.json
docs/KNOWLEDGE-BASE-AUDIT-2026-10-14.md
docs/MAC-SYNC.md
docs/PROJECT-STRUCTURE.md
docs/README.md
docs/archive/LEGACY-README.md
encodings/cbuf-reuse.md
encodings/conv-transpose.md
encodings/cross-op-chaining.md
encodings/dpu-lut-activation.md
encodings/out-cvt-converter.md
encodings/resize-upsample.md
encodings/tile-layouts.md
guide/README.md
hardware-overview.md
matmul-as-conv.md
nvdla-lineage.md
perf/attention-offload-crossover.md
perf/benchmarks.md
perf/cpu-governor-and-offload.md
perf/ppu-pooling-not-detile.md
perf/quant-prefill-microbatch.md
research/README.md
research/custom-ops/CMakeLists.txt
research/rk1828-program/A1-A3-DESIGN.md
research/rk1828-program/AGENTS.md
research/rk1828-program/C-ADMISSION.md
research/rk1828-program/CLAIMS-EVIDENCE-INDEX.json
research/rk1828-program/CLAIMS.md
research/rk1828-program/DECISION-D3.manifest.json
research/rk1828-program/DECISION-D3.md
research/rk1828-program/EXECUTION-CONTRACT.md
research/rk1828-program/FBS-DECODE-PLAN.md
research/rk1828-program/HANDOFF-BYPASS.md
research/rk1828-program/HANDOFF.md
research/rk1828-program/ONBOARD.md
research/rk1828-program/PLAN.md
research/rk1828-program/RESET-PATH-STATIC-REVIEW.md
research/rk1828-program/VENDOR-DOCS-FINDINGS.md
research/rk1828-program/manifest.json
research/rk1828-program/scripts/a3-poll.sh
research/rk1828-program/scripts/dump-rings.sh
research/rk1828-program/scripts/g-safe-drill.sh
research/rk1828-program/scripts/probe-dma-direction.sh
research/rk1828-program/scripts/probe-irq-status.sh
research/rk1828-program/scripts/probe-send-queue-gdb.sh
research/rk1828-program/scripts/probe-send-queue.sh
research/rk1828-program/scripts/read-proxy-buffers.sh
research/rk1828-program/scripts/reset-drill.sh
research/rk1828-program/scripts/rk1828-bypass.sh
research/rk1828-program/scripts/snapshot-rings.sh
research/rk1828-program/scripts/trace-rkep-baseline.sh
research/rk1828-program/specs/bypass-rknn-status.md
research/rk1828-program/specs/cna-dpu-fields.md
research/rk1828-program/specs/dual-rv32-pipeline.md
research/rk1828-program/specs/load-contract.md
research/rk1828-program/specs/rv32-e43-admission.md
research/rk1828-program/specs/rv32-pipeline.md
research/rk1828-program/specs/rv32-roundtrip-reuse.md
research/rk1828-program/specs/rv32-roundtrip.md
research/rk1828-program/tests/test_claims_ledger.py
research/rk1828-program/tools/q1_alloc_probe/mock/README.md
research/rk1828-program/tools/rk1828_audit_records.py
research/rk1828-program/tools/rk1828_compiler_probe.py
research/rk1828-program/tools/rk1828_contract_build.py
research/rk1828-program/tools/rk1828_graph_pipeline.py
research/rk1828-program/tools/rk1828_layer0_check.py
research/rk1828-program/tools/rk1828_layer0_device.py
research/rk1828-program/tools/rk1828_layer0_onnx.py
research/rk1828-program/tools/rk1828_layer0_vendor.py
research/rk1828-program/tools/rk1828_min_container.py
research/rk1828-program/tools/rk1828_onboard.py
research/rk1828-program/tools/rk1828_repro_milestone.py
research/rk1828-program/tools/rk1828_takeover_live.py
research/rk1828-program/tools/rk1828_vendor_compile.py
research/rk1828-program/tools/rk1828_widen_check.py
research/rk1828-program/tools/rkep_hold.py
research/rk1828-program/tools/rknn3_service.cpp
research/rk1828-program/tools/setup_rknn3_env.sh
research/rknpu-vendor/INTEGRATION.md
scripts/check_docs.py
scripts/export_docs.py
AGENTS.md
docs/reference/MODEL-NOTES.md
docs/reference/README.md
docs/reference/TUNING.md
docs/reference/datatypes.md
docs/reference/depthwise-conv.md
docs/reference/hardware-overview.md
docs/reference/matmul-as-conv.md
docs/reference/nvdla-lineage.md
research/rk1828-program/Makefile
research/rk1828-program/README.md
research/rk1828-program/claims/attention.md
research/rk1828-program/claims/cold.md
research/rk1828-program/claims/container.md
research/rk1828-program/claims/descriptors.md
research/rk1828-program/claims/fields.md
research/rk1828-program/claims/gemm.md
research/rk1828-program/claims/geometry.md
research/rk1828-program/claims/host.md
research/rk1828-program/claims/layer0.md
research/rk1828-program/claims/lowering.md
research/rk1828-program/claims/operators.md
research/rk1828-program/claims/panels.md
research/rk1828-program/claims/program.md
research/rk1828-program/claims/reference.md
research/rk1828-program/claims/replay.md
research/rk1828-program/claims/rv32.md
research/rk1828-program/claims/sequence.md
research/rk1828-program/claims/synthesis.md
research/rk1828-program/claims/transport.md
research/rk1828-program/claims/wo3b.md
research/rk1828-program/claims/writeback.md
research/rk1828-program/specs/A1-A3-DESIGN.md
research/rk1828-program/specs/ONBOARD.md
research/rk1828-program/specs/RESET-PATH-STATIC-REVIEW.md
research/rk1828-program/specs/VENDOR-DOCS-FINDINGS.md
research/rk1828-program/tests/test_workflow.py
research/rk1828-program/tools/claims.py
research/rk1828-program/tools/rk1828_doctor.py
research/rk1828-program/tools/rk1828_paths.py
research/rk1828/README.md
```
