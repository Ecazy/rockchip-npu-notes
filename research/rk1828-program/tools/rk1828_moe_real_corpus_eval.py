#!/usr/bin/env python3
"""Real-corpus full-sublayer validation/performance on pinned Qwen4 layer-0 hidden states.

Uses the frozen real-corpus routes prepared by rk1828_real_corpus_prepare.py:
online CPU Router, CPU shared FFN/gate, frozen independent references and the
B2 frozen budget, comparing baseline vs formal M4/M8 bucket vs parameterized
chain2 vs bucket+chain2 on the real hidden-state slices.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from collections import Counter
from pathlib import Path

import numpy as np

import rk1828_moe_chain_ablation as CA
import rk1828_moe_baseline as MB
import rk1828_moe_chain as CH
import rk1828_moe_completion as MC
import rk1828_moe_dispatch as MD
import rk1828_moe_sublayer as SL
import rk1828_raw_device as RD
import rk1828_raw_verify_gates as RVG

DEVICE = "/dev/pcie-rkep-0000:02:00.0"
ORACLE = RVG.EXPECTED_MOBILENET_FNV1A64
ROUTE_NAMES = ["RC_T1", "RC_T8", "RC_T16", "RC_T32", "RC_T128"]
COMPARE_ARMS = ["m4_bucket", "chain2_param", "m4_bucket_chain2"]
DEFAULT_ROOT = Path(__file__).resolve().parents[1] / "results/2026-12-20-moe-real-corpus"
TIMER_CONTRACT = (
    "single host monotonic total_ms per request from before online Router to after "
    "final routed + sigmoid(gate)*shared add; verification and JSONL outside; "
    "completion resets/param writes/marker resets/postchecks inside"
)


def _sha_file(p: Path) -> str:
    return CA._sha_file(p)


def _write_json(p: Path, o) -> None:
    CA._write_json(p, o)


def freeze(root: Path) -> dict:
    root = root.resolve()
    prep_path = root / "prepare_manifest.json"
    if not prep_path.exists():
        raise RuntimeError(f"missing real-corpus prepare manifest {prep_path}")
    prep = json.loads(prep_path.read_text())
    if not prep.get("frozen_before_device_run"):
        raise RuntimeError("real-corpus prepare manifest not frozen")
    budget_path = root / "budget/frozen_budget.json"
    if _sha_file(budget_path) != prep["budget_sha256"]:
        raise RuntimeError("real-corpus budget hash mismatch vs prepare manifest")
    routes = {}
    for rn in ROUTE_NAMES:
        rmeta = json.loads((root / "routes" / rn / "route_meta.json").read_text())
        X_loaded = np.load(root / "routes" / rn / "X.npy")
        X_raw_sha = CA._sha(X_loaded.tobytes())
        if X_raw_sha != rmeta["X_sha256"]:
            raise RuntimeError(f"route X raw hash mismatch {rn}: {X_raw_sha} != {rmeta['X_sha256']}")
        if _sha_file(root / "routes" / rn / "ids.npy") != rmeta["ids_sha256"]:
            raise RuntimeError(f"route ids hash mismatch {rn}")
        if _sha_file(root / "routes" / rn / "alpha.npy") != rmeta["alpha_sha256"]:
            raise RuntimeError(f"route alpha hash mismatch {rn}")
        routes[rn] = {
            "T": int(rmeta["T"]),
            "token_start": int(rmeta["token_start"]),
            "token_end": int(rmeta["token_end"]),
            "X_sha256": X_raw_sha,
            "X_npy_file_sha256": _sha_file(root / "routes" / rn / "X.npy"),
            "ids_sha256": _sha_file(root / "routes" / rn / "ids.npy"),
            "alpha_sha256": _sha_file(root / "routes" / rn / "alpha.npy"),
            "reference_files": rmeta["reference_files"],
            "route_meta_sha256": _sha_file(root / "routes" / rn / "route_meta.json"),
        }
    plan = {
        "schema": "rk1828-real-corpus-eval-plan-v1",
        "frozen_before_device_run": True,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "root": str(root),
        "prepare_manifest_sha256": _sha_file(prep_path),
        "budget_file": "budget/frozen_budget.json",
        "budget_sha256": _sha_file(budget_path),
        "source_model": prep["model"],
        "source_model_revision": prep["revision"],
        "hidden_states_bf16_sha256": prep["hidden_states"]["stats"]["bf16_bits_sha256"],
        "hidden_states_fp16_sha256": prep["hidden_states"]["stats"]["fp16_npy_sha256"],
        "corpus_used_token_ids_sha256": prep["corpus_tokenization"]["used_token_ids_sha256"],
        "corpus_dataset_revision": prep["corpus_tokenization"]["dataset_revision"],
        "routes": routes,
        "arms": [a for a in CA.ARM_CONFIG],
        "compare_arms": list(COMPARE_ARMS),
        "arm_config": CA.ARM_CONFIG,
        "timer_contract": TIMER_CONTRACT,
        "distinction": prep["distinction"],
        "evidence_boundary": "real-corpus hidden states are computed offline by faithful BF16 reimplementation of pinned Qwen4 layer-0 prefix from fetched real weights and pinned WikiText-2 tokens; device input is FP16 conversion; not full-model generation/attention validation",
    }
    _write_json(root / "eval_plan.json", plan)
    return plan


def run(args) -> int:
    root = Path(args.root).resolve()
    out = Path(args.out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    plan = json.loads((root / "eval_plan.json").read_text())
    budget = json.loads((root / plan["budget_file"]).read_text())
    budget_sha = _sha_file(root / plan["budget_file"])
    if budget_sha != plan["budget_sha256"]:
        raise RuntimeError("eval plan budget hash mismatch")
    if _sha_file(root / "prepare_manifest.json") != plan["prepare_manifest_sha256"]:
        raise RuntimeError("prepare manifest changed after eval plan freeze")
    routes = args.routes.split(",") if args.routes else list(ROUTE_NAMES)
    compare_arms = args.arms.split(",") if args.arms else list(COMPARE_ARMS)
    for arm in compare_arms:
        if arm not in CA.ARM_CONFIG or arm == "baseline":
            raise ValueError(f"invalid arm {arm}")
    for rn in routes:
        if rn not in plan["routes"]:
            raise RuntimeError(f"route {rn} not in frozen plan")
        rm = plan["routes"][rn]
        if CA._sha(np.load(root / "routes" / rn / "X.npy").tobytes()) != rm["X_sha256"]:
            raise RuntimeError(f"real route X raw hash mismatch {rn}")
        if _sha_file(root / "routes" / rn / "X.npy") != rm["X_npy_file_sha256"]:
            raise RuntimeError(f"real route X file hash mismatch {rn}")
        for rel, sha in [("ids.npy", rm["ids_sha256"]), ("alpha.npy", rm["alpha_sha256"])]:
            if _sha_file(root / "routes" / rn / rel) != sha:
                raise RuntimeError(f"real route hash mismatch {rn}/{rel}")
        for fn, sha in rm["reference_files"].items():
            if _sha_file(root / "routes" / rn / "reference" / fn) != sha:
                raise RuntimeError(f"real route reference hash mismatch {rn}/{fn}")
    stage_manifest = json.loads((root / "stage_e_prepare_manifest.json").read_text())
    result = {
        "schema": "rk1828-real-corpus-eval-run-v1",
        "session_id": args.session_id,
        "out_dir": str(out), "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "routes": routes, "compare_arms": compare_arms,
        "arm_config": {a: CA.ARM_CONFIG[a] for a in ["baseline"] + compare_arms},
        "warmup": int(args.warmup), "pairs": int(args.pairs),
        "plan_sha256": _sha_file(root / "eval_plan.json"),
        "budget_sha256": budget_sha,
        "distinction": plan["distinction"],
        "source": {
            "hidden_states_bf16_sha256": plan["hidden_states_bf16_sha256"],
            "hidden_states_fp16_sha256": plan["hidden_states_fp16_sha256"],
            "corpus_token_ids_sha256": plan["corpus_used_token_ids_sha256"],
            "dataset_revision": plan["corpus_dataset_revision"],
            "model": plan["source_model"], "revision": plan["source_model_revision"],
        },
        "ok": False,
    }
    raw = None
    allocs = {}
    used0 = None
    completion_fh = None
    core_items = {}
    try:
        hb = CA._health(out, "before")
        result["health_before"] = hb
        if not hb.get("exact_match") or hb.get("fnv1a64_hex") != ORACLE:
            result["failure_class"] = "health_before"
            return 4
        raw = RD.RawNpuDevice(dev_path=DEVICE, diagnostic_dir=out,
                              phase_prefix=f"moe_real_corpus_{args.session_id}")
        raw.open()
        ping0 = raw.ping()
        result["raw_ping_before"] = ping0
        if ping0.get("service_magic_hex") != "0x52415732":
            raise RuntimeError(f"unexpected RAW magic {ping0.get('service_magic_hex')}")
        if raw.read_err_event() != b"\x00" * 32:
            raise RuntimeError("non-zero err_event before experiment")
        used0 = {c: int(ping0["dram_banks"][c]["used_bytes"]) for c in range(4)}
        hc = MB.verify_all_weights_hashes(root, stage_manifest)
        result["routed_weights_hash_check"] = hc
        if not hc["ok"]:
            raise RuntimeError(f"routed weight hash check failed {hc['mismatch_count']}")
        sw = SL.load_shared_weights(root)
        W32, wmeta = MB._load_router_weight(root)
        result["router_weight"] = {"sha256": wmeta["sha256"], "shape": wmeta["shape"], "key": wmeta["key"]}
        route_data = {rn: SL._load_sublayer_route(root, rn) for rn in routes}
        t_setup0 = time.monotonic()
        core_items, allocs, setup = MB.setup_resident_session(
            raw, root, stage_manifest, do_weight_readback=False, shared_weights=None,
            m4_bucket=True, chain_setup=True)
        result["setup_outer_ms"] = round((time.monotonic() - t_setup0) * 1000.0, 3)
        setup_summary = {k: v for k, v in setup.items()
                         if k not in ("descriptor_local", "descriptor_sha256", "descriptor_meta",
                                      "m4_descriptor_local", "m4_descriptor_sha256", "m4_descriptor_meta",
                                      "weight_bases", "packed_sha256")}
        setup_summary["compact_hashes"] = {
            "descriptor_count": setup.get("descriptor_count"),
            "descriptor_sha256_aggregate": CA._sha(json.dumps(setup.get("descriptor_sha256", {}), sort_keys=True).encode()),
            "m4_descriptor_sha256_aggregate": CA._sha(json.dumps(setup.get("m4_descriptor_sha256", {}), sort_keys=True).encode()),
            "weight_bases_aggregate": CA._sha(json.dumps(setup.get("weight_bases", {}), sort_keys=True).encode()),
            "packed_sha256_aggregate": CA._sha(json.dumps(setup.get("packed_sha256", {}), sort_keys=True).encode()),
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
            route_plan = plan["routes"][rn]
            # dispatch stats (real load)
            ind = SL.RT.independent_router_fp32(rd["X"], W32)
            pl = MD.dispatch_plan(rd["X"], ind["ids"], ind["alpha"],
                                  resident_by_core=MB.FULL_RESIDENT_BY_CORE)
            route_out["dispatch_features"] = {
                "tasks": len(pl["tasks"]), "rounds": len(pl["rounds"]),
                "per_core_tasks": dict(sorted(Counter(int(t["core"]) for t in pl["tasks"].values()).items())),
                "valid_rows_hist": {str(k): int(v) for k, v in sorted(Counter(int(t["valid_rows"]) for t in pl["tasks"].values()).items())},
                "N_task_formula_matches": len(pl["tasks"]) == int(sum(-(-int(c) // 8) for c in np.bincount(ind["ids"].reshape(-1), minlength=256))),
            }
            for a in compare_arms:
                for w in range(int(args.warmup)):
                    order = ("baseline", a) if w % 2 == 0 else (a, "baseline")
                    for var in order:
                        ctx = {"session_id": args.session_id, "request_id": f"w{w}_{rn}_{var}",
                               "route": rn, "group": f"warmup_{w}"}
                        rec, recs = CA.execute_arm(raw, core_items, sw, W32, rd, var, budget, ctx,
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
                        rec, recs = CA.execute_arm(raw, core_items, sw, W32, rd, var, budget, ctx,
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
                base_agg = CA._aggregate_arm(baseline_samples, "baseline")
                arm_agg = CA._aggregate_arm(arm_samples, a)
                summ = {
                    "baseline": base_agg, a: arm_agg,
                    "paired_diff_baseline_minus_arm_ms": CA._stats(diffs),
                    "arm_faster_pairs": int(sum(1 for d in diffs if d > 0)),
                    "pairs": int(len(pairs)),
                    "Y_hash_identical_pairs": int(sum(1 for p in pairs if p["Y_hash_identical"])),
                    "all_checks_ok": bool(base_agg["verification_all_ok"] and arm_agg["verification_all_ok"]
                                          and base_agg["router_all_ok"] and arm_agg["router_all_ok"]
                                          and base_agg["completion_all_ok"] and arm_agg["completion_all_ok"]),
                }
                if not summ["all_checks_ok"]:
                    raise RuntimeError(f"real-corpus ablation checks failed {rn} {a}")
                route_out["arms"][a] = {"summary": summ, "pairs": pairs}
                print(f"real_corpus {args.session_id} {rn} {a} "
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
            "path": "completion_records.jsonl", "bytes": completion_path.stat().st_size,
            "sha256": _sha_file(completion_path),
            "line_count": sum(1 for _ in open(completion_path, "rb")),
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
            ha = CA._health(out, "after")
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
    fp = sub.add_parser("freeze")
    fp.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    fp.add_argument("--suite", default="single", choices=["single", "cross-corpus-layer0", "cross-corpus-layer1"])
    rp = sub.add_parser("run")
    rp.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    rp.add_argument("--suite", default="single", choices=["single", "cross-corpus-layer0", "cross-corpus-layer1"])
    rp.add_argument("--session-index", type=int, default=0)
    rp.add_argument("--subset", default="all", choices=["all", "dev", "control"])
    rp.add_argument("--out-dir", type=Path, required=True)
    rp.add_argument("--session-id", required=True)
    rp.add_argument("--routes", default=",".join(ROUTE_NAMES))
    rp.add_argument("--arms", default=",".join(COMPARE_ARMS))
    rp.add_argument("--warmup", type=int, default=3)
    rp.add_argument("--pairs", type=int, default=15)
    rp.add_argument("--timeout-ms", type=int, default=4000)
    rp.add_argument("--purpose", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "freeze":
        if a.suite.startswith("cross-corpus-"):
            import rk1828_cross_corpus as CC
            plan = CC.freeze_matrix(a.root)
            print(json.dumps({"ok": True, "schema": plan["schema"],
                              "budget_sha256": plan["budget_sha256"],
                              "docs": len(plan["docs"])}, indent=2))
            return 0
        plan = freeze(a.root)
        print(json.dumps({"ok": True, "schema": plan["schema"],
                          "budget_sha256": plan["budget_sha256"],
                          "routes": {k: v["T"] for k, v in plan["routes"].items()}}, indent=2))
        return 0
    lock = Path("/tmp/rk1828-device.lock").read_text(errors="replace") if Path("/tmp/rk1828-device.lock").exists() else ""
    if f"purpose={a.purpose}" not in lock:
        print(json.dumps({"ok": False, "failure": "device_lock", "lock": lock}))
        return 75
    if a.suite.startswith("cross-corpus-"):
        import rk1828_cross_corpus as CC
        return CC.run_matrix(a)
    return run(a)


if __name__ == "__main__":
    raise SystemExit(main())
