#!/usr/bin/env python3
"""Build summary + manifest for the 2026-12-20 W4A16 archive (offline only)."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARCH_DEFAULT = ROOT / "results/2026-12-20-moe-w4a16"
RUNS = ARCH_DEFAULT / "runs"


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build(arch: Path = ARCH_DEFAULT) -> dict:
    runs = arch / "runs"
    p32 = _load(runs / "projection_g32_tail32/result.json")
    p128 = _load(runs / "projection_g128_tail32/result.json")
    full = _load(runs / "full_ffn_tail32_t60/result.json")
    resid = _load(runs / "residency_parallel/result.json")
    diag = _load(runs / "poll_diag_minimal/result.json")
    quant = _load(ROOT / "results/2026-12-20-moe-quant-offline/runs/quant_compile/result.json")

    def proj_summary(r: dict) -> dict:
        return {
            "ok": bool(r["ok"]),
            "payload_bytes": r["weights"]["pack"]["payload_bytes"],
            "weight_bytes": r["weights"]["pack"]["weight_bytes"],
            "metadata_bytes": r["weights"]["pack"]["metadata_bytes"],
            "op_count": r["descriptor"]["op_count"],
            "samples": {
                k: {
                    "ok": v["ok"],
                    "card_elapsed_us": v["card_elapsed_us"],
                    "max_abs_vs_w4a16_ref": v["max_abs_vs_w4a16_ref"],
                    "max_tolerance_ratio_vs_w4a16_ref": v["max_tolerance_ratio_vs_w4a16_ref"],
                    "max_abs_vs_fp16w_ref": v["max_abs_vs_fp16w_ref"],
                    "descriptor_completion_ok": v["descriptor_completion_ok"],
                } for k, v in r["samples"].items()
            },
            "fp16_control_A": {
                "ok": r["fp16_control_A"]["ok"],
                "max_abs_vs_fp16w_ref": r["fp16_control_A"]["max_abs_vs_fp16w_ref"],
                "card_elapsed_us": r["fp16_control_A"]["card_elapsed_us"],
                "descriptor_completion_ok": r["fp16_control_A"]["descriptor_completion_ok"],
            },
            "determinism_A1_eq_A2_sha256": bool(r["determinism_A1_eq_A2_sha256"]),
            "leak_ok": bool(r["leak_ok"]),
            "err_event_zero": bool(r["err_event_zero"]),
        }

    variants = {}
    for var in ("fp16", "w4a16_g32", "w4a16_g128"):
        variants[var] = {
            "payload_bytes_total": sum(d["bytes"] for d in full["weight_payloads"][var].values()),
            "descriptor_bytes": full["descriptors"][var]["bytes"],
            "descriptor_op_count": full["descriptors"][var]["op_count"],
            "branch_tail_audit": full["descriptors"][var]["branch_tail_audit"],
            "runtime_card_elapsed_us": full["runtime_summary"][var]["card_elapsed_us"],
            "runtime_wall_ms": full["runtime_summary"][var]["wall_ms"],
            "card_speedup_vs_fp16_median": full["runtime_summary"][var]["card_speedup_vs_fp16_median"],
            "wall_speedup_vs_fp16_median": full["runtime_summary"][var]["wall_speedup_vs_fp16_median"],
            "all_completions_ok": full["runtime_summary"][var]["all_completions_ok"],
            "deterministic_F_raw_sha256": full["runtime_summary"][var]["deterministic_F_raw_sha256"],
            "samples": {
                tag: {
                    "ok": rec["ok"],
                    "descriptor_completion_ok": rec["descriptor_completion_ok"],
                    "card_elapsed_us": rec["card_elapsed_us"],
                    "vs_variant_reference": rec["vs_variant_reference"],
                    "vs_fp16_weight_reference_F": rec["vs_fp16_weight_reference"]["F"],
                    "vs_fp16_weight_reference_F_budget": rec["vs_fp16_weight_reference"]["F_frozen_budget"],
                } for tag, rec in full["samples"][var].items()
            },
            "offline_cpu_quantization_error_A_F": full["offline_accuracy"]["A"][var]["cpu_ref_vs_fp16_weight_ref"]["F"],
        }
    failure_runs = []
    for name in sorted(p.name for p in runs.iterdir() if p.is_dir()):
        rp = runs / name / "result.json"
        rec = {"run": name, "result_json_present": rp.exists()}
        if rp.exists():
            r = _load(rp)
            rec.update({
                "ok": r.get("ok"),
                "failure_class": r.get("failure_class"),
                "exception_type": (r.get("exception") or {}).get("type"),
                "exception_message": (r.get("exception") or {}).get("message"),
                "w4_failed_samples": {
                    v: [k for k, x in (r.get("samples") or {}).get(v, {}).items() if not x.get("ok")]
                    for v in ("w4a16_g32", "w4a16_g128")
                },
                "w4_failed_trial_counts": {
                    v: sum(1 for t in (r.get("runtime_trials") or {}).get(v, [])
                           if not t.get("descriptor_completion_ok", True))
                    for v in ("w4a16_g32", "w4a16_g128")
                },
            })
        failure_runs.append(rec)
    min_fail = (diag.get("failure_examples") or [{}])[0] if diag.get("failure_examples") else {}
    summary = {
        "schema": "rk1828-w4a16-summary-v1",
        "claims": ["C-1970", "C-1971"],
        "step1_layout_and_descriptors": {
            "groups_supported": [32, 64, 128],
            "group256_rejected": True,
            "payload_layout": {
                "nibble_bytes": 524288,
                "nibble_order": "[n_tile=n//32][k_tile=k//32][n_in 0..31][16 B k-pairs]",
                "nibble_packing": "low nibble even k, high nibble odd k; signed int4 two's complement",
                "metadata_offset": 524288,
                "metadata_unit_has_zp": 160,
                "metadata_unit_no_zp": 128,
                "dequant_formula": "W = (q_signed + zp_signed) * scale (scale FP16)",
                "up_gate_g32_payload_bytes": 606208,
                "up_gate_g128_payload_bytes": 544768,
                "down_g32_payload_bytes": 606208,
                "down_g128_payload_bytes": 544768,
            },
            "descriptor_fields": {
                "cna_w0": "0x7622",
                "cna_w12": "0xB0001C45 + (group_code<<16) + (0x06000380 if has_zp); group_code 32/64/128=1/2/3",
                "cna_w17": "0x10000000",
                "cna_w23": "((N//2)<<12) | ((K//group)*(40 if has_zp else 32)+2)",
                "cna_w24": "0x1",
                "core_w0": "0x10760200",
                "dpu_plain_m_ge_2": "w0=0x40802790 w1=0x78008421 w10=M w11=M w29=0xffffffff",
                "dpu_fused_mul_m_ge_2": "w0=0x40802790 w1=0x78008421 w10=M w11=M w29=0xffffffff w20=0x325a w21=0x801",
                "dpu_fused_silu_m_ge_2": "w0=0x408027D0 w1=0x78008421 w10=M w11=M w29=0xffffffff w20=0x201e w21=0x1",
                "dpu_plain_m_1_offline_only": "w0=0x40822790 w1=0xF8000000",
                "rdma_silu": "w0=0x77000E w10=M (others same as FP16 fused silu RDMA)",
                "rdma_mul": "w0=0x77000E w2=0x50000008 w10=M (w11=M; others same as FP16 fused mul RDMA)",
                "pointers": "CNA+0x6c input, +0x70 weight base, +0x74 base+256, +0x78 base+524288; DPU+0x30 output",
            },
            "toolkit_trace_boundary": "Toolkit 1.2.0 W4A16 trace used DPU w12/w13/w14 and SiLU LUT/RDMA w25 (0x7100) differing from repo toolkit-1.1.0 LUT constants (w25=0x6984); device S/Z/F matches independent CPU references within frozen budgets for fp16/control and W4A16 g32/g128.",
        },
        "step2_single_projection": {
            "g32": proj_summary(p32), "g128": proj_summary(p128),
        },
        "step3_4_full_expert_ffn": {
            "ok": bool(full["ok"]),
            "verification_ok": bool(full["verification_ok"]),
            "runtime_ok": bool(full["runtime_ok"]),
            "determinism_ok": bool(full["determinism_ok"]),
            "descriptor_tail_bytes": full["descriptors"]["w4a16_g32"]["branch_tail_audit"]["tail_bytes"],
            "variants": variants,
            "expert_3_matrix_bytes": {
                "fp16": 6291456, "w4a16_g32": 1818624, "w4a16_g128": 1634304,
                "w4a16_g32_ratio_of_fp16": round(1818624 / 6291456, 5),
                "w4a16_g128_ratio_of_fp16": round(1634304 / 6291456, 5),
            },
            "trials_per_variant": len(full["runtime_trials"]["fp16"]),
            "leak_ok": bool(full["leak_ok"]),
            "err_event_zero": bool(full["err_event_zero"]),
            "health_timing": full.get("health_timing"),
            "quant_offline_projection": quant.get("projections"),
            "runtime_note": "Timing medians use warmup+60 interleaved trials; first sample may show ~650 us cold/initial outliers (e.g., fp16 sample A) while warm p50 is 295.75 us; W4 descriptors add 43 NOPs for tail-32 branch safety (20416 vs 20160 B), op_count remains 1100.",
        },
        "hardware_alignment_erratum": {
            "observed_timeout_header": min_fail.get("descriptor_header"),
            "diag_record": min_fail.get("polls"),
            "minimal_diag_trial": min_fail.get("trial"),
            "finding": "Taken poll back-edge bltu a1,a4 at image offset 0x46f0 (absolute low8 0xf0; g32 base low9 0x1f0, g128 base low9 0x0f0) intermittently falls through despite a4=25,000,000 and a1=16; C-1925/C-1926 avoided only absolute low9 0xfc/0x1fc.",
            "fix": "rk1828_raw_device.compile_events_to_l1 gained avoid_branch_tail_bytes (default 4 preserves existing bytes); W4A16 uses 32-byte tail avoidance placing every control transfer outside the last 32 bytes of each 256-byte block (43 extra NOPs).",
            "post_fix_failures": "0/60 g32 + 0/60 g128 full-FFN timing trials failed; descriptor completion status=4 for all.",
        },
        "step5_residency_parallel": {
            "ok": bool(resid["ok"]),
            "residency_ok": bool(resid.get("residency_ok")),
            "parallel_ok": bool(resid.get("parallel_ok")),
            "timing_ok": bool(resid.get("timing_ok")),
            "residency": resid.get("residency"),
            "cache": resid.get("cache"),
            "samples_outputs": {
                name: {
                    "job": {k: v["job"][k] for k in ("card_elapsed_us", "wall_ms", "all_completions_ok")},
                    "outputs": v["outputs"],
                } for name, v in resid["samples"].items()
            },
            "determinism": resid.get("determinism"),
            "runtime": resid.get("runtime"),
            "leak_ok": bool(resid.get("leak_ok")),
            "err_event_zero": bool(resid.get("err_event_zero")),
            "health_timing": resid.get("health_timing"),
            "boundaries": "Device residency covers g32 3x256 real experts via allocation+upload+byte readback; 4-core execution validates Layer-1 experts 0..3 M=8 on banks 0..3. Layer0/Layer2 sublayer execution, routing/scheduling, and full Transformer chain are not claimed.",
        },
        "preserved_runs": failure_runs,
    }
    return summary


def build_manifest(arch: Path = ARCH_DEFAULT, *, created_at: str | None = None) -> dict:
    files = {}
    for p in sorted(arch.rglob("*")):
        if not p.is_file() or p.name == "manifest.json":
            continue
        rel = p.relative_to(arch).as_posix()
        files[rel] = {"bytes": p.stat().st_size, "sha256": _sha_file(p)}
    return {
        "created_at": created_at or time.strftime("%Y-%m-%dT%H:%M:%S"),
        "claims": ["C-1970", "C-1971"],
        "file_count": len(files),
        "files": files,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive", type=Path, default=ARCH_DEFAULT)
    a = ap.parse_args()
    arch = a.archive.resolve()
    summary = build(arch)
    out = arch / "analysis/w4a16_summary.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    man = build_manifest(arch)
    (arch / "manifest.json").write_text(
        json.dumps(man, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"ok": True, "summary": str(out), "manifest_files": man["file_count"],
                      "claims": summary["claims"]}, indent=2))


if __name__ == "__main__":
    main()
