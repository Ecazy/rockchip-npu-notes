#!/usr/bin/env python3
"""Full-sublayer ablation for formal default M4/M8 bucket + parameterized chain2.

Arms:
  baseline          : M8 single descriptors, per-round multi-core batched jobs
  m4_bucket         : formal default executor with M4 (valid_rows<=4) / M8 bucket
  chain2_param      : parameterized 2-expert chained descriptors (M8/M8) with two
                      independent per-expert completion markers; generic templates
                      compiled once per core/shape at setup (no per-pair compile)
  m4_bucket_chain2  : parameterized chain2 descriptors with per-task M4/M8 shapes,
                      unpaired fallback tasks using the M4/M8 bucket single path

All arms run the complete sublayer through the same online CPU Router, CPU shared
FFN/gate, frozen references and frozen B2 budget using rk1828_moe_sublayer.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import rk1828_moe_baseline as MB
import rk1828_moe_completion as MC
import rk1828_moe_chain as CH
import rk1828_moe_dispatch as MD
import rk1828_moe_sublayer as SL
import rk1828_raw_device as RD
import rk1828_raw_verify_gates as RVG

DEVICE = "/dev/pcie-rkep-0000:02:00.0"
ORACLE = RVG.EXPECTED_MOBILENET_FNV1A64
ARCH_ROOT = WORKSPACE / "results/2026-12-20-moe-chain-ablation-v3"
B2_ROOT = WORKSPACE / "results/2026-12-19-moe-baseline2"
ROUTES_DEFAULT = "R_T1_sample,R_T8_sample,R_T16_validation,R_T32_calibration,R_T128_seed2026121910"
ARMS_ALL = ["baseline", "m4_bucket", "chain2_param", "m4_bucket_chain2"]
ARM_CONFIG = {
    "baseline": {"m4_bucket": False, "chain_mode": False},
    "m4_bucket": {"m4_bucket": True, "chain_mode": False},
    "chain2_param": {"m4_bucket": False, "chain_mode": True},
    "m4_bucket_chain2": {"m4_bucket": True, "chain_mode": True},
}
COMPARE_ARMS = ["m4_bucket", "chain2_param", "m4_bucket_chain2"]


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def _health(out: Path, stage: str) -> dict:
    t0 = time.monotonic()
    rep = dict(RVG.run_mobilenet_coexistence_oracle(dev_path=DEVICE, live=True))
    rep["wall_monotonic_ms"] = round((time.monotonic() - t0) * 1000.0, 3)
    _write_json(out / f"health_{stage}.json", rep)
    return rep


def _stats(vals):
    a = np.asarray(vals, dtype=np.float64)
    if a.size == 0:
        return {"n": 0}
    return {
        "n": int(a.size), "min": float(a.min()), "p50": float(np.percentile(a, 50)),
        "p95": float(np.percentile(a, 95)), "max": float(a.max()),
        "mean": float(a.mean()),
    }


def prepare(root: Path) -> dict:
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    b2_budget = B2_ROOT / "budget/frozen_budget.json"
    dst_budget = root / "frozen_budget.json"
    shutil.copyfile(b2_budget, dst_budget)
    if _sha_file(dst_budget) != _sha_file(b2_budget):
        raise RuntimeError("budget copy hash mismatch")
    routes = {}
    for rn in SL.CONDITION_ROUTES:
        rp = B2_ROOT / "routes" / rn
        files = {}
        for rel in ("X.npy", "ids.npy", "alpha.npy", "torch_logits.npy", "torch_probs.npy",
                    "torch_ids.npy", "torch_alpha.npy",
                    "reference/slot_F.npy", "reference/fused_fp32.npy",
                    "reference/shared_F_fp32.npy", "reference/gate_logit_fp32.npy",
                    "reference/gate_sigmoid_fp32.npy", "reference/gated_shared_fp32.npy",
                    "reference/Y_full_fp32.npy"):
            p = rp / rel
            if not p.exists():
                raise RuntimeError(f"missing route file {p}")
            files[rel] = {"bytes": p.stat().st_size, "sha256": _sha_file(p)}
        routes[rn] = {
            "T": int(np.load(rp / "X.npy").shape[0]),
            "files": files,
            "X_sha256": files["X.npy"]["sha256"],
            "slot_F_sha256": files["reference/slot_F.npy"]["sha256"],
            "fused_sha256": files["reference/fused_fp32.npy"]["sha256"],
            "Y_full_sha256": files["reference/Y_full_fp32.npy"]["sha256"],
        }
    plan = {
        "schema": "rk1828-moe-chain-ablation-plan-v1",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "frozen_before_device_run": True,
        "budget_file": "frozen_budget.json",
        "budget_sha256": _sha_file(dst_budget),
        "budget_source": "byte-identical copy of results/2026-12-19-moe-baseline2/budget/frozen_budget.json",
        "budget_source_sha256": _sha_file(b2_budget),
        "arms": list(ARMS_ALL),
        "arm_config": ARM_CONFIG,
        "compare_arms": list(COMPARE_ARMS),
        "routes": list(SL.CONDITION_ROUTES),
        "timer_contract": "single host monotonic total_ms per request from before online Router to after final routed + sigmoid(gate)*shared add; verification, paired-diff bookkeeping and JSONL archive writes outside; per-submission reset/param-write/marker-reset/postchecks inside",
        "completion_scope": {
            "baseline_and_bucket": "per-task token header check (status=4, completed_ops==op_count, polls_done, core_id_seen, unique submission token)",
            "chain2_param_and_bucket_chain2": "per-descriptor combined header check plus two independent DRAM stage marker records (one per covered logical task) with magic WATC, cumulative completed_ops (1094 then 2175), cumulative polls_done (8 then 16), unique submission token and core_id_seen; validator checks logical task coverage separately",
        },
        "chain_setup": {
            "descriptor_families": [f"M{a}M{b}" for a, b in CH.CHAIN_SHAPES],
            "generic_templates_per_core": len(CH.CHAIN_SHAPES),
            "total_templates": 4 * len(CH.CHAIN_SHAPES),
            "parameter_table": "dedicated per-core 256 B DRAM parameter buffer at fixed local address; 8 u32 layout [WgA,WuA,WdA,xA,WgB,WuB,WdB,xB] matching compiled event offsets; written per chain pair via plain host eDMA dma_write (probe chain_diag5 verified RV32 scalar-load visibility and repeated updates; ~7.4 us/call vs ~169 us/call inline_write)",
            "parameter_table_revision": "v3 final: dedicated buffer + matching pack order + dma_write_only. v1 header-byte table failed smoke_chain1; v2 dedicated buffer failed smoke/chain_diag1-3 due to pack-order vs event-offset mismatch (non-finite stage B), fixed and chain_diag4 made generic chain bitwise equal to single descriptors; v2 inline_write passed smoke_chain3 but added 4.59 ms param_write at T8, so v3 uses dma_write_only verified by chain_diag5",
            "prior_failures_preserved": [
                "results/2026-12-20-moe-chain-ablation/runs/smoke_chain1",
                "results/2026-12-20-moe-chain-ablation-v2/runs/smoke_chain1",
                "results/2026-12-20-moe-chain-ablation-v2/runs/smoke_chain2_diag",
                "results/2026-12-20-moe-chain-ablation-v2/runs/chain_diag1",
                "results/2026-12-20-moe-chain-ablation-v2/runs/chain_diag2",
                "results/2026-12-20-moe-chain-ablation-v2/runs/chain_diag3",
                "results/2026-12-20-moe-chain-ablation-v2/runs/smoke_chain3_pass",
                "results/2026-12-20-moe-chain-ablation-v2/runs/chain_diag4",
                "results/2026-12-20-moe-chain-ablation-v2/runs/chain_diag5",
            ],
            "pair_cache_precompile": False,
        },
        "directed_runner_tests": "tests/test_moe_chain.py",
        "prepare_route_hashes": {rn: {k: routes[rn]["files"][k]["sha256"] for k in
                                       ("X.npy", "reference/slot_F.npy", "reference/Y_full_fp32.npy")}
                                  for rn in routes},
    }
    prep = {
        "schema": "rk1828-moe-chain-ablation-prepare-v1",
        "created_at": plan["created_at"],
        "plan": plan,
        "routes": routes,
        "source_b2_root": str(B2_ROOT),
        "workspace": str(WORKSPACE),
    }
    _write_json(root / "ablation_plan.json", plan)
    _write_json(root / "ablation_prepare.json", prep)
    return prep


def execute_arm(raw, core_items, sw, W32, route_data, arm, budget, ctx, out, token_source, timeout_ms):
    cfg = ARM_CONFIG[arm]
    rctx = dict(ctx)
    rctx["arm"] = arm
    rec = SL.execute_sublayer_request(
        raw, core_items, sw, W32, route_data, "mixed_cpu_shared", budget, rctx, out,
        timeout_ms=timeout_ms, completion_mode="token", token_source=token_source,
        save_arrays_dir=None, m4_bucket=bool(cfg["m4_bucket"]),
        chain_mode=bool(cfg["chain_mode"]))
    if not rec.get("ok") or not rec.get("verification", {}).get("ok") or \
            not rec.get("router_alignment", {}).get("router_ok"):
        raise RuntimeError(f"arm verification failed {arm} {ctx.get('request_id')}")
    clean = SL._strip_records(rec)
    clean["arm"] = arm
    return clean, rec["records"]


def _aggregate_arm(samples, arm):
    bt_keys = ("router_cpu", "dispatch_cpu", "routed_device", "shared_branch", "final_gate_mul_add_cpu")
    rd_keys = ("duration_ms", "h2d_ms", "h2d_bytes", "baseline_h2d_bytes", "h2d_reuse_skips",
               "h2d_zero_tail_bytes", "compute_wall_ms", "compute_card_us_sum",
               "completion_reset_ms", "param_write_ms", "marker_reset_ms",
               "completion_postcheck_ms", "completion_validate_ms", "d2h_ms", "d2h_bytes",
               "reorder_ms", "combine_ms", "round_count", "job_count", "task_count",
               "task_submission_count", "descriptor_submission_count",
               "chain2_pair_count", "single_count")
    out = {
        "arm": arm,
        "total_ms": _stats([s["total_ms"] for s in samples]),
        "timing_breakdown_ms": {k: _stats([s["timing_breakdown_ms"][k] for s in samples]) for k in bt_keys},
        "routed": {},
        "effective_tokens_per_s": _stats([s["effective_tokens_per_s"] for s in samples]),
        "verification_all_ok": all(s["verification"]["ok"] for s in samples),
        "router_all_ok": all(s["router_alignment"]["router_ok"] for s in samples),
        "max_final_Y_ratio": max(s["verification"]["final_Y"]["max_tolerance_ratio"] for s in samples),
        "Y_sha256_set": sorted({s["Y_sha256"] for s in samples}),
        "completion_all_ok": all(s["completion"]["routed_validation_ok"] for s in samples),
    }
    for k in rd_keys:
        vals = [s["routed"].get(k) for s in samples]
        if all(v is None for v in vals):
            continue
        if isinstance(vals[0], (int, float)):
            out["routed"][k] = _stats([float(v) for v in vals if v is not None])
        else:
            out["routed"][k] = sorted({v for v in vals if v is not None})
    if arm in ("chain2_param", "m4_bucket_chain2"):
        out["marker_validation_all_ok"] = all(
            bool(s["routed"].get("marker_validation_all_ok")) for s in samples)
        out["descriptor_m_histograms"] = sorted({
            json.dumps(s["routed"].get("descriptor_m_histogram", {}), sort_keys=True)
            for s in samples})
    else:
        out["descriptor_m_histograms"] = sorted({
            json.dumps(s["routed"].get("descriptor_m_histogram", {}), sort_keys=True)
            for s in samples})
    return out


def run(args) -> int:
    root = Path(args.root).resolve()
    out = Path(args.out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    plan = json.loads((root / "ablation_plan.json").read_text())
    prep = json.loads((root / "ablation_prepare.json").read_text())
    budget = json.loads((root / "frozen_budget.json").read_text())
    budget_sha = _sha_file(root / "frozen_budget.json")
    if budget_sha != plan["budget_sha256"]:
        raise RuntimeError("frozen budget sha mismatch")
    routes = args.routes.split(",") if args.routes else ROUTES_DEFAULT.split(",")
    compare_arms = args.arms.split(",") if args.arms else list(COMPARE_ARMS)
    for arm in compare_arms:
        if arm not in ARM_CONFIG or arm == "baseline":
            raise ValueError(f"unknown/invalid compare arm: {arm}")
    for rn in routes:
        if rn not in prep["routes"]:
            raise RuntimeError(f"route {rn} not frozen in prepare")
        for rel, meta in prep["routes"][rn]["files"].items():
            p = B2_ROOT / "routes" / rn / rel
            if not p.exists() or _sha_file(p) != meta["sha256"]:
                raise RuntimeError(f"frozen route hash mismatch {rn}/{rel}")
    b2 = B2_ROOT.resolve()
    prep_manifest = json.loads((b2 / "prepare_manifest.json").read_text())
    stage_manifest = json.loads((b2 / "stage_e_prepare_manifest.json").read_text())
    result = {
        "schema": "rk1828-moe-chain-ablation-run-v1",
        "session_id": args.session_id,
        "out_dir": str(out), "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "routes": routes, "compare_arms": compare_arms,
        "arm_config": {a: ARM_CONFIG[a] for a in ["baseline"] + compare_arms},
        "warmup": int(args.warmup), "pairs": int(args.pairs),
        "budget_sha256": budget_sha, "plan_sha256": _sha_file(root / "ablation_plan.json"),
        "timer_contract": plan["timer_contract"], "ok": False,
    }
    raw = None
    allocs = {}
    used0 = None
    hb = ha = None
    completion_fh = None
    core_items = {}
    try:
        hb = _health(out, "before")
        result["health_before"] = hb
        if not hb.get("exact_match") or hb.get("fnv1a64_hex") != ORACLE:
            result["failure_class"] = "health_before"
            return 4
        raw = RD.RawNpuDevice(dev_path=DEVICE, diagnostic_dir=out,
                              phase_prefix=f"moe_chain_ablation_{args.session_id}")
        raw.open()
        ping0 = raw.ping()
        result["raw_ping_before"] = ping0
        if ping0.get("service_magic_hex") != "0x52415732":
            raise RuntimeError(f"unexpected RAW magic {ping0.get('service_magic_hex')}")
        if raw.read_err_event() != b"\x00" * 32:
            raise RuntimeError("non-zero err_event before experiment")
        used0 = {c: int(ping0["dram_banks"][c]["used_bytes"]) for c in range(4)}
        hc = MB.verify_all_weights_hashes(b2, stage_manifest)
        result["routed_weights_hash_check"] = hc
        if not hc["ok"]:
            raise RuntimeError(f"routed weight hash check failed {hc['mismatch_count']}")
        sw = SL.load_shared_weights(b2)
        W32, wmeta = MB._load_router_weight(b2)
        result["router_weight"] = {"sha256": wmeta["sha256"], "shape": wmeta["shape"], "key": wmeta["key"]}
        route_data = {rn: SL._load_sublayer_route(b2, rn) for rn in routes}
        t_setup0 = time.monotonic()
        core_items, allocs, setup = MB.setup_resident_session(
            raw, b2, stage_manifest, do_weight_readback=False, shared_weights=None,
            m4_bucket=True, chain_setup=True)
        result["setup_outer_ms"] = round((time.monotonic() - t_setup0) * 1000.0, 3)
        # Keep setup report complete but move large per-expert descriptor dicts to compact summaries
        setup_summary = {k: v for k, v in setup.items()
                         if k not in ("descriptor_local", "descriptor_sha256", "descriptor_meta",
                                      "m4_descriptor_local", "m4_descriptor_sha256", "m4_descriptor_meta",
                                      "weight_bases", "packed_sha256")}
        setup_summary["compact_hashes"] = {
            "descriptor_count": setup.get("descriptor_count"),
            "descriptor_sha256_aggregate": _sha(json.dumps(setup.get("descriptor_sha256", {}), sort_keys=True).encode()),
            "m4_descriptor_sha256_aggregate": _sha(json.dumps(setup.get("m4_descriptor_sha256", {}), sort_keys=True).encode()),
            "weight_bases_aggregate": _sha(json.dumps(setup.get("weight_bases", {}), sort_keys=True).encode()),
            "packed_sha256_aggregate": _sha(json.dumps(setup.get("packed_sha256", {}), sort_keys=True).encode()),
        }
        result["setup"] = setup_summary
        result["chain_setup"] = setup.get("chain")
        completion_path = out / "completion_records.jsonl"
        completion_fh = open(completion_path, "w", encoding="utf-8")
        token_source = MC.SubmissionTokenSource()
        routes_out = {}
        for rn in routes:
            rd = route_data[rn]
            route_out = {"T": int(rd["X"].shape[0]), "arms": {}}
            # warmup all arms vs baseline interleaved
            for a in compare_arms:
                for w in range(int(args.warmup)):
                    order = ("baseline", a) if w % 2 == 0 else (a, "baseline")
                    for var in order:
                        ctx = {"session_id": args.session_id, "request_id": f"w{w}_{rn}_{var}",
                               "route": rn, "group": f"warmup_{w}"}
                        rec, recs = execute_arm(raw, core_items, sw, W32, rd, var, budget, ctx,
                                                out, token_source, args.timeout_ms)
                        for rr in recs:
                            row = dict(rr)
                            row["session_id"] = args.session_id
                            row["group"] = f"warmup_{w}"
                            row["variant"] = var
                            MB._append_jsonl(completion_fh, row)
            for a in compare_arms:
                pairs = []
                for p in range(int(args.pairs)):
                    order = ("baseline", a) if p % 2 == 0 else (a, "baseline")
                    pair = {"pair": p, "order": list(order)}
                    for var in order:
                        ctx = {"session_id": args.session_id, "request_id": f"p{p:02d}_{rn}_{var}",
                               "route": rn, "group": f"pair_{p:02d}"}
                        rec, recs = execute_arm(raw, core_items, sw, W32, rd, var, budget, ctx,
                                                out, token_source, args.timeout_ms)
                        for rr in recs:
                            row = dict(rr)
                            row["session_id"] = args.session_id
                            row["group"] = f"pair_{p:02d}"
                            row["variant"] = var
                            MB._append_jsonl(completion_fh, row)
                        pair[var] = rec
                    pair["diff_baseline_minus_arm_ms"] = round(
                        pair["baseline"]["total_ms"] - pair[a]["total_ms"], 4)
                    pair["Y_hash_identical"] = pair["baseline"]["Y_sha256"] == pair[a]["Y_sha256"]
                    pairs.append(pair)
                baseline_samples = [p["baseline"] for p in pairs]
                arm_samples = [p[a] for p in pairs]
                diffs = [p["diff_baseline_minus_arm_ms"] for p in pairs]
                base_agg = _aggregate_arm(baseline_samples, "baseline")
                arm_agg = _aggregate_arm(arm_samples, a)
                summ = {
                    "baseline": base_agg, a: arm_agg,
                    "paired_diff_baseline_minus_arm_ms": _stats(diffs),
                    "arm_faster_pairs": int(sum(1 for d in diffs if d > 0)),
                    "pairs": int(len(pairs)),
                    "Y_hash_identical_pairs": int(sum(1 for p in pairs if p["Y_hash_identical"])),
                    "all_checks_ok": bool(base_agg["verification_all_ok"] and arm_agg["verification_all_ok"]
                                          and base_agg["router_all_ok"] and arm_agg["router_all_ok"]
                                          and base_agg["completion_all_ok"] and arm_agg["completion_all_ok"]),
                }
                if not summ["all_checks_ok"]:
                    raise RuntimeError(f"ablation checks failed {rn} {a}")
                route_out["arms"][a] = {"summary": summ, "pairs": pairs}
                print(f"chain_ablation {args.session_id} {rn} {a} "
                      f"baseline_p50={base_agg['total_ms']['p50']:.3f} "
                      f"arm_p50={arm_agg['total_ms']['p50']:.3f} "
                      f"diff_p50={summ['paired_diff_baseline_minus_arm_ms']['p50']:.3f} "
                      f"faster={summ['arm_faster_pairs']}/{len(pairs)} "
                      f"hash_same={summ['Y_hash_identical_pairs']}/{len(pairs)}",
                      flush=True)
            routes_out[rn] = route_out
        completion_fh.close()
        completion_fh = None
        result["routes_out"] = routes_out
        result["completion_records"] = {
            "path": "completion_records.jsonl",
            "bytes": completion_path.stat().st_size,
            "sha256": _sha_file(completion_path),
            "line_count": sum(1 for _ in open(completion_path, "rb")),
        }
        result["chain_setup_after"] = {
            "compile_ms_total": round(sum(core_items[c]["chain"]["compile_ms_total"] for c in range(4)), 3),
            "descriptors_per_core": {str(c): len(core_items[c]["chain"]["descriptors"]) for c in range(4)},
            "cold_pairs_compiled": 0,
        }
        free = MB.free_resident_session(raw, allocs, used0)
        result.update(free)
        if not result.get("leak_ok") or result.get("err_event_hex_after") != "00" * 32:
            raise RuntimeError(f"cleanup/leak/err: {result.get('leak_bytes_banks')} "
                               f"{result.get('err_event_hex_after')}")
        result["ok"] = True
    except BaseException as exc:
        result["exception"] = {"type": type(exc).__name__, "message": str(exc),
                               "traceback": traceback.format_exc()}
        result["failure_class"] = result.get("failure_class") or "exception"
        result["ok"] = False
        if raw is not None and allocs and used0 is not None:
            try:
                result.update(MB.free_resident_session(raw, allocs, used0))
            except Exception as exc2:
                result["cleanup_exception"] = str(exc2)
    finally:
        if completion_fh is not None:
            try:
                completion_fh.close()
            except Exception:
                pass
        if raw is not None:
            try:
                raw.close()
            except BaseException as exc:
                result["close_exception"] = str(exc)
        try:
            ha = _health(out, "after")
            result["health_after"] = ha
            if not ha.get("exact_match") or ha.get("fnv1a64_hex") != ORACLE:
                result["ok"] = False
                result["failure_class"] = result.get("failure_class") or "health_after"
        except BaseException as exc:
            result["health_after_error"] = str(exc)
            result["ok"] = False
            result["failure_class"] = result.get("failure_class") or "health_after_error"
        if isinstance(result.get("health_before"), dict) and isinstance(result.get("health_after"), dict):
            pre = result["health_before"]["wall_monotonic_ms"]
            post = result["health_after"]["wall_monotonic_ms"]
            result["health_timing"] = {"pre_ms": pre, "post_ms": post,
                                       "ratio_post_over_pre": post / pre if pre else None}
            if pre and post >= 2.0 * pre:
                result["ok"] = False
                result["failure_class"] = result.get("failure_class") or "health_degradation"
    result["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    _write_json(out / "result.json", result)
    print(json.dumps({
        "schema": result["schema"], "session_id": result.get("session_id"),
        "ok": result.get("ok"), "failure_class": result.get("failure_class"),
        "exception": (result.get("exception") or {}).get("message"),
    }, indent=2)[:2000])
    return 0 if result.get("ok") else 2


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    pp = sub.add_parser("prepare")
    pp.add_argument("--root", type=Path, default=ARCH_ROOT)
    rp = sub.add_parser("run")
    rp.add_argument("--root", type=Path, default=ARCH_ROOT)
    rp.add_argument("--out-dir", type=Path, required=True)
    rp.add_argument("--session-id", required=True)
    rp.add_argument("--routes", default=",".join(ROUTES_DEFAULT.split(",")))
    rp.add_argument("--arms", default=",".join(COMPARE_ARMS))
    rp.add_argument("--warmup", type=int, default=3)
    rp.add_argument("--pairs", type=int, default=15)
    rp.add_argument("--timeout-ms", type=int, default=4000)
    rp.add_argument("--purpose", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "prepare":
        prep = prepare(a.root)
        print(json.dumps({"ok": True, "schema": prep["schema"],
                          "budget_sha256": prep["plan"]["budget_sha256"],
                          "routes": list(prep["routes"])}, indent=2))
        return 0
    lock = Path("/tmp/rk1828-device.lock").read_text(errors="replace") if Path("/tmp/rk1828-device.lock").exists() else ""
    if f"purpose={a.purpose}" not in lock:
        print(json.dumps({"ok": False, "failure": "device_lock", "lock": lock}))
        return 75
    return run(a)


if __name__ == "__main__":
    raise SystemExit(main())
