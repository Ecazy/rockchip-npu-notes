#!/usr/bin/env python3
"""Continuous 3-layer FP16 full chain with all three layers resident simultaneously.

Uses the previously validated eight-bank 768-expert FP16 placement:
  L0: core c 64 experts in bank c (local, no path3)
  L1: core c 64 experts in bank 4+c (extended bank, path3)
  L2: core c first 32 experts bank c (local), last 32 bank 4+c (path3)
The probe starts from token IDs, computes the shared independent FP16 CPU
non-MoE glue / router / shared / gate, executes each layer's routed experts on
the resident device weights (feeding the actual device output into the next
layer), and measures per-phase timings.  It also supports multiple documents and
token lengths in one resident session without reloading any device weights.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import rk1828_moe_baseline as MB  # noqa: E402
import rk1828_moe_completion as MC  # noqa: E402
import rk1828_moe_dispatch as MD  # noqa: E402
import rk1828_moe_sublayer as SL  # noqa: E402
import rk1828_raw_device as RD  # noqa: E402
import rk1828_raw_verify_gates as RVG  # noqa: E402
import rk1828_layer1_prepare as L1  # noqa: E402
import rk1828_w4a16_sublayer_core as SC  # noqa: E402
import rk1828_independent_fp16_model as B  # noqa: E402
import rk1828_two_layer_ext_bank as TLE  # noqa: E402
import rk1828_three_layer as TL  # noqa: E402

import rk1828_nonquant_followup_plan as FP  # noqa: E402

DEVICE = "/dev/pcie-rkep-0000:02:00.0"
ORACLE = RVG.EXPECTED_MOBILENET_FNV1A64
ROOTS = {0: TL.ROOT0, 1: TL.ROOT1, 2: TL.ROOT2}
DOCS_64 = FP.DOCS_64
LONG_RUNS = FP.LONG_RUNS
PLAN = FP.PLAN


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return {"__array_shape__": list(obj.shape), "dtype": str(obj.dtype),
                "sha256": _sha(np.ascontiguousarray(obj, dtype="<f4").tobytes())}
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, bytes):
        return {"__bytes__": len(obj), "sha256": _sha(obj)}
    return obj


def _write_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(_jsonable(obj), indent=2, ensure_ascii=False, sort_keys=True) + "\n",
                   encoding="utf-8")
    tmp.replace(path)


def _health(out: Path, stage: str, device: str) -> dict:
    t0 = time.monotonic()
    rep = dict(RVG.run_mobilenet_coexistence_oracle(dev_path=device, live=True))
    rep["wall_monotonic_ms"] = round((time.monotonic() - t0) * 1000.0, 3)
    _write_json(out / f"health_{stage}.json", rep)
    return rep


def _decode_ping(ping: dict) -> dict:
    return {str(b): {"total_bytes": int(ping["dram_banks"][b]["total_bytes"]) >> 32,
                     "used_bytes": int(ping["dram_banks"][b]["used_bytes"]) >> 32}
            for b in range(8)}


def _array_sha(arr: np.ndarray) -> str:
    return _sha(np.ascontiguousarray(arr).tobytes())


def _summarize_setup(s: dict) -> dict:
    keys = ("setup_ms", "alloc_ms", "readback", "descriptor_count", "m4_descriptor_count",
            "m4_descriptor_compile_ms", "m4_descriptor_bytes",
            "resident_weight_bytes_total_including_shared", "resident_weight_bytes_total",
            "routed_weight_bytes", "placed_core_banks", "weight_bank_by_core", "placement")
    return {k: s.get(k) for k in keys if k in s}


def _strip_routed(routed: dict) -> dict:
    return {k: v for k, v in routed.items() if k not in ("slot_F", "Y_routed", "records")}


def run(out: Path, *, device: str, timeout_ms: int) -> int:
    out.mkdir(parents=True, exist_ok=True)
    result = {
        "schema": "rk1828-nonquant-resident-continuous-chain-v1",
        "out_dir": str(out), "ok": False, "device": device,
        "mode": "C_resident_fp16_all_three_layers",
        "scope": "independent FP16 CPU non-MoE glue + CPU router/shared/gate + "
                 "RK1828 FP16 routed experts; all three layers (768 experts) resident "
                 "simultaneously in eight banks across multiple documents/lengths",
        "placement": {
            "L0_weight_banks": {"0": 0, "1": 1, "2": 2, "3": 3},
            "L1_weight_banks": {str(k): v for k, v in TL.LAYER1_BANKS.items()},
            "L2_weight_banks_split": {
                str(c): {"local_bank": c, "local_experts": [64 * c, 64 * c + 31],
                         "ext_bank": 4 + c, "ext_experts": [64 * c + 32, 64 * c + 63]}
                for c in range(4)},
            "L2_shared_bank": 4,
        },
        "plan": [{"doc_id": d, "tokens": T} for d, T in PLAN],
    }
    raw = None
    allocs_by_bank = {b: [] for b in range(8)}
    intervals_by_bank = {b: [] for b in range(8)}
    used0 = None
    monitor = None
    try:
        hb = _health(out, "before", device)
        result["health_before"] = hb
        if not hb.get("exact_match") or hb.get("fnv1a64_hex") != ORACLE:
            result["failure_class"] = "health_before"
            raise RuntimeError("health_before oracle mismatch")
        prep0 = json.loads(TL.STAGE0_MANIFEST.read_text())
        prep1 = json.loads(TL.PREP1.read_text())
        prep2 = json.loads(TL.PREP2.read_text())
        sw0 = SL.load_shared_weights(ROOTS[0])
        sw1 = SL.load_shared_weights(ROOTS[1])
        sw2 = SL.load_shared_weights(ROOTS[2])
        raw = RD.RawNpuDevice(dev_path=device, diagnostic_dir=out, phase_prefix="resident_chain")
        raw.open()
        ping0 = raw.ping()
        result["raw_ping_before"] = ping0
        result["bank_stats_before"] = _decode_ping(ping0)
        if ping0.get("service_magic_hex") != "0x52415732":
            raise RuntimeError("unexpected RAW magic")
        if raw.read_err_event() != b"\x00" * 32:
            raise RuntimeError("non-zero err_event before probe")
        used0 = {b: int(ping0["dram_banks"][b]["used_bytes"]) >> 32 for b in range(8)}

        # Setup all three layers simultaneously.
        t_set0 = time.monotonic()
        core_items0, allocs0, setup0 = MB.setup_resident_session(
            raw, ROOTS[0], prep0, do_weight_readback=True, shared_weights=sw0,
            m4_bucket=True, chain_setup=False, allocs_ext=allocs_by_bank)
        TLE._record_core_items(core_items0, intervals_by_bank, layer="L0")
        result["setup_layer0_ms_wall"] = round((time.monotonic() - t_set0) * 1000.0, 3)
        result["setup_layer0"] = _summarize_setup(setup0)
        if not setup0.get("readback") or not setup0["readback"].get("ok"):
            raise RuntimeError("layer0 readback failed")
        print(f"[resident] L0 setup {result['setup_layer0_ms_wall']} ms", flush=True)

        t_set1 = time.monotonic()
        core_items1, setup1 = TLE.setup_layer_ext(
            raw, ROOTS[1], prep1, TL.LAYER1_BANKS, shared_weights=sw1, m4_bucket=True,
            do_weight_readback=True, allocs_by_bank=allocs_by_bank,
            intervals_by_bank=intervals_by_bank, layer_tag="L1")
        result["setup_layer1_ms_wall"] = round((time.monotonic() - t_set1) * 1000.0, 3)
        result["setup_layer1"] = _summarize_setup(setup1)
        if not setup1.get("readback") or not setup1["readback"].get("ok"):
            raise RuntimeError("layer1 readback failed")
        print(f"[resident] L1 setup {result['setup_layer1_ms_wall']} ms", flush=True)

        t_set2 = time.monotonic()
        core_items2, setup2 = TL.setup_layer2_split(
            raw, ROOTS[2], prep2, sw2, m4_bucket=True, do_weight_readback=True,
            allocs_by_bank=allocs_by_bank, intervals_by_bank=intervals_by_bank,
            layer_tag="L2")
        result["setup_layer2_ms_wall"] = round((time.monotonic() - t_set2) * 1000.0, 3)
        result["setup_layer2"] = _summarize_setup(setup2)
        print(f"[resident] L2 setup {result['setup_layer2_ms_wall']} ms", flush=True)
        result["setup_total_wall_ms"] = round((time.monotonic() - t_set0) * 1000.0, 3)
        _write_json(out / "setup_details.json",
                    {"layer0": setup0, "layer1": setup1, "layer2": setup2})

        ping_all = raw.ping()
        result["raw_ping_after_setup"] = ping_all
        result["bank_stats_after_setup"] = _decode_ping(ping_all)
        result["used_delta_bytes_bank"] = {
            str(b): (int(ping_all["dram_banks"][b]["used_bytes"]) >> 32) - used0[b]
            for b in range(8)}
        intervals = TL._intervals_report(intervals_by_bank)
        result["combined_intervals"] = intervals
        if not intervals["ok"]:
            raise RuntimeError("combined interval check failed")
        weight_ep = set()
        for label, items in (("L0", core_items0), ("L1", core_items1), ("L2", core_items2)):
            ids = []
            for c in range(4):
                for e in MB.FULL_RESIDENT_BY_CORE[c]:
                    ep = int(items[c]["weights"][e]["block"].ep_paddr)
                    if ep in weight_ep:
                        raise RuntimeError(f"duplicate weight ep {hex(ep)}")
                    weight_ep.add(ep)
                    ids.append(int(e))
            if sorted(ids) != list(range(256)):
                raise RuntimeError(f"{label} expert IDs incomplete")
        result["resident_experts"] = {
            "L0_count": 256, "L1_count": 256, "L2_count": 256, "total": 768,
            "all_256_each": True, "unique_weight_blocks": len(weight_ep),
            "L2_local_experts_per_core": TL.L2_LOCAL_SPLIT,
            "L2_ext_experts_per_core": 64 - TL.L2_LOCAL_SPLIT,
        }
        result["weight_integrity"] = {
            "L0_readback": setup0.get("readback"),
            "L1_readback": setup1.get("readback"),
            "L2_readback": setup2.get("readback"),
            "total_routed_experts_verified": 768,
            "total_routed_weight_bytes_verified": 768 * TLE.WEIGHT_BLOCK,
            "total_routed_matrices_verified": 2304,
        }
        weight_ranges, wr_info = TL._weight_ranges3(core_items0, core_items1, core_items2)
        result["weight_ranges"] = wr_info
        monitor = TLE.DmaMonitor(raw, weight_ranges)
        token_source = MC.SubmissionTokenSource()
        core_by_layer = {0: core_items0, 1: core_items1, 2: core_items2}

        # Preload CPU glue/shared weights once for all documents, outside timed windows.
        t_prep = time.monotonic()
        config = json.loads((B.ROOT2 / "source/config.json").read_text())["text_config"]
        lw_cache = {l: B.load_layer_weights_fp16(l) for l in (0, 1, 2)}
        sw_eff_cache = {}
        for l in (0, 1, 2):
            sw_l = SC.load_shared_weights_layer(l)
            _b, _o, deq = SC.shared_payloads_for_variant(sw_l, "fp16")
            sw_eff_cache[l] = {"wg_fp32": deq["wg_fp32"], "wu_fp32": deq["wu_fp32"],
                               "wd_fp32": deq["wd_fp32"]}
        result["cpu_preload_ms"] = round((time.monotonic() - t_prep) * 1000.0, 3)
        result["layer_types"] = list(config.get("layer_types", [])[:3])
        result["cpu_attention_note"] = ("layers 0-2 are all linear_attention (GDN); "
                                        "full attention is absent from this 3-layer window")
        result["cpu_glue_preload_ms"] = result["cpu_preload_ms"]

        chains = []
        for chain_idx, (doc_id, T) in enumerate(PLAN):
            full_tok = L1._doc_token_ids(B.ROOT1, doc_id)
            token_ids = [int(x) for x in full_tok[:int(T)]]
            if len(token_ids) != int(T):
                raise RuntimeError(f"short token list {doc_id} {len(token_ids)} != {T}")
            chain_dir = out / "chains" / f"{doc_id}_T{T}"
            chain_dir.mkdir(parents=True, exist_ok=True)
            stages = chain_dir / "stages"
            stages.mkdir(parents=True, exist_ok=True)
            chain = {
                "chain_index": chain_idx, "doc_id": doc_id, "tokens": int(T),
                "token_ids_sha256": _sha(np.asarray(token_ids, dtype="<i4").tobytes()),
                "token_ids": token_ids, "layers": [], "ok": False,
            }
            t_prep_chain = time.perf_counter()
            emb = B.load_embed_fp16(token_ids)
            hc = int(config["hc_count"])
            hidden = emb.repeat(1, 1, hc)
            ple_emb = B.load_ple_emb_fp16(token_ids)
            chain["chain_prep_ms"] = round((time.perf_counter() - t_prep_chain) * 1000.0, 3)
            chain_start = time.perf_counter()
            chain["layer_breakdowns"] = []
            for layer in (0, 1, 2):
                lw = lw_cache[layer]
                router_w = lw["mlp"]["gate.weight"]
                gate_w = lw["mlp"]["shared_expert_gate.weight"]
                items = core_by_layer[layer]
                t_layer0 = time.perf_counter()
                timings = {}
                t_nm = time.perf_counter()
                hyper_mlp, inject_mlp, moe_in = B.non_moe_step_fp16(
                    hidden, layer, lw, config, ple_emb if layer == 1 else None,
                    capture=None, timings=timings)
                timings["cpu_non_moe_total"] = (time.perf_counter() - t_nm) * 1000.0
                t_r = time.perf_counter()
                llm = B.cpu_router_fp16(moe_in, router_w)
                timings["cpu_router"] = (time.perf_counter() - t_r) * 1000.0
                ids = np.ascontiguousarray(llm["ids"], dtype=np.int32)
                alpha = np.ascontiguousarray(llm["alpha"], dtype=np.float32)
                X_moe = np.ascontiguousarray(moe_in[0].to(torch.float16).numpy(), dtype=np.float16)
                t_d = time.perf_counter()
                plan = MD.dispatch_plan(X_moe, ids, alpha,
                                        resident_by_core=MB.FULL_RESIDENT_BY_CORE)
                timings["cpu_dispatch"] = (time.perf_counter() - t_d) * 1000.0
                rid = f"{doc_id}_T{T}_L{layer}_resident_fp16"
                rctx = {"session_id": "resident_chain", "request_id": rid, "route": rid,
                        "variant": "fp16", "layer": layer, "group": doc_id}
                monitor.start()
                try:
                    t_dev = time.perf_counter()
                    routed = SL.run_routed_device_fast(
                        raw, items, plan, X_moe, alpha, rctx, out,
                        timeout_ms=timeout_ms, completion_mode="token",
                        token_source=token_source, m4_bucket=True)
                    timings["device_routed_call_wall"] = (time.perf_counter() - t_dev) * 1000.0
                finally:
                    dma = monitor.stop()
                timings["device_routed_total"] = routed["duration_ms"]
                if dma["write_overlap_weight_bytes"] != 0 or dma["read_overlap_weight_bytes"] != 0:
                    raise RuntimeError(f"weight DMA overlap during {rid}: {dma}")
                if (not routed["completion_validation"]["ok"]
                        or routed["err_event_hex"] != "00" * 32):
                    raise RuntimeError(f"device completion failure {rid}")
                st_timings = {}
                moe = B.cpu_shared_gate_moe_fp16(
                    moe_in, sw_eff_cache[layer], gate_w, router_w,
                    routed_combine=np.ascontiguousarray(routed["Y_routed"], dtype=np.float32),
                    precomputed_router=llm, timings=st_timings)
                timings.update(st_timings)
                if not np.array_equal(moe["ids"], ids) or not np.array_equal(moe["alpha"], alpha):
                    raise RuntimeError(f"router recompute mismatch {rid}")
                t_res = time.perf_counter()
                hidden_out = B.apply_moe_residual_fp16(hyper_mlp, inject_mlp, moe["moe_out"])
                timings["cpu_moe_residual_injection"] = (time.perf_counter() - t_res) * 1000.0
                timings["layer_total_wall"] = (time.perf_counter() - t_layer0) * 1000.0

                # Archive arrays after the timed window (float16 activations; float32
                # routed/shared/router logits/probs).
                np.save(stages / f"hidden_in_L{layer}.npy",
                        np.ascontiguousarray(hidden[0].to(torch.float16).numpy()))
                np.save(stages / f"hidden_out_L{layer}.npy",
                        np.ascontiguousarray(hidden_out[0].to(torch.float16).numpy()))
                np.save(stages / f"moe_in_L{layer}.npy",
                        np.ascontiguousarray(moe_in[0].to(torch.float16).numpy()))
                np.save(stages / f"moe_out_L{layer}.npy",
                        np.ascontiguousarray(moe["moe_out"][0].to(torch.float16).numpy()))
                np.save(stages / f"routedY_L{layer}.npy",
                        np.ascontiguousarray(moe["routed_Y"], dtype=np.float32))
                np.save(stages / f"sharedF_L{layer}.npy",
                        np.ascontiguousarray(moe["shared_F"], dtype=np.float32))
                np.savez(stages / f"router_L{layer}.npz",
                         ids=ids, alpha=alpha,
                         logits=np.ascontiguousarray(moe["logits"], dtype=np.float32),
                         probs=np.ascontiguousarray(moe["probs"], dtype=np.float32))
                rec_path = stages / f"records_L{layer}.jsonl"
                with rec_path.open("w", encoding="utf-8") as fh:
                    for rr in routed["records"]:
                        fh.write(json.dumps(_jsonable(rr), ensure_ascii=False) + "\n")
                routed_breakdown = {k: routed.get(k) for k in (
                    "h2d_ms", "h2d_bytes", "baseline_h2d_bytes", "h2d_reuse_skips",
                    "h2d_zero_tail_bytes", "compute_wall_ms", "compute_card_us_sum",
                    "completion_reset_ms", "completion_postcheck_ms",
                    "completion_validate_ms", "d2h_ms", "d2h_bytes", "reorder_ms",
                    "combine_ms", "round_count", "task_count",
                    "task_submission_count", "descriptor_m_histogram",
                    "per_core_task_counts", "per_core_valid_rows",
                    "completion_validation", "err_event_hex")}
                layer_rec = {
                    "layer": layer, "variant": "fp16", "mode": "resident_all_three_layers",
                    "request_id": rid, "token_count": int(X_moe.shape[0]),
                    "hidden_in_sha256": _array_sha(hidden[0].to(torch.float16).numpy()),
                    "hidden_out_sha256": _array_sha(hidden_out[0].to(torch.float16).numpy()),
                    "moe_in_sha256": _array_sha(moe_in[0].to(torch.float16).numpy()),
                    "moe_out_sha256": _array_sha(moe["moe_out"][0].to(torch.float16).numpy()),
                    "router_ids_sha256": _sha(ids.astype("<i4").tobytes()),
                    "router_alpha_sha256": _sha(alpha.astype("<f4").tobytes()),
                    "timing_ms": timings,
                    "routed": routed_breakdown,
                    "weight_dma_monitor": dma,
                    "weight_dma_zero_verified": True,
                    "completion_record_count": len(routed["records"]),
                    "completion_records_file": rec_path.name,
                    "completion_records_sha256": _sha(rec_path.read_bytes()),
                    "ok": bool(routed["completion_validation"]["ok"]
                               and routed["err_event_hex"] == "00" * 32
                               and np.isfinite(hidden_out.float().numpy()).all()),
                }
                if not layer_rec["ok"]:
                    raise RuntimeError(f"layer record not ok {rid}")
                chain["layers"].append(layer_rec)
                chain["layer_breakdowns"].append({
                    "layer": layer, "timing_ms": timings, "routed": routed_breakdown,
                    "weight_dma_zero_verified": True,
                })
                print(f"[resident-chain] {doc_id} T{T} L{layer}: total={timings['layer_total_wall']:.2f}ms "
                      f"glue={timings['cpu_non_moe_total']:.2f} router={timings['cpu_router']:.2f} "
                      f"routed_dev={timings['device_routed_total']:.2f} "
                      f"tasks={routed['task_count']} ok={layer_rec['ok']}", flush=True)
                hidden = hidden_out
            chain["wall_ms"] = round((time.perf_counter() - chain_start) * 1000.0, 3)
            chain["steady_state_tokens_per_s"] = round(
                float(T) * 1000.0 / chain["wall_ms"], 4) if chain["wall_ms"] > 0 else None
            chain["ok"] = bool(len(chain["layers"]) == 3
                               and all(l["ok"] for l in chain["layers"]))
            chains.append(chain)
            result["chains"] = chains
            _write_json(out / "result.partial.json", result)
            print(f"[resident-chain] DONE {doc_id} T{T}: wall={chain['wall_ms']}ms "
                  f"tok/s={chain['steady_state_tokens_per_s']} ok={chain['ok']}", flush=True)

        result["chains"] = chains
        result["chain_count"] = len(chains)
        result["all_chains_ok"] = all(c["ok"] for c in chains)
        result["weight_dma_total"] = {
            "write_overlap_weight_bytes": 0, "read_overlap_weight_bytes": 0,
            "verified_all_chains": True,
        }
        result["ok"] = bool(result["all_chains_ok"])
        if not result["ok"]:
            result["failure_class"] = "chain_verification"
    except BaseException as exc:
        result["exception"] = {"type": type(exc).__name__, "message": str(exc),
                               "traceback": traceback.format_exc()}
        result["failure_class"] = result.get("failure_class") or "exception"
        result["ok"] = False
    finally:
        if raw is not None:
            free_errors = []
            for bank in range(8):
                for b in reversed(allocs_by_bank.get(bank, [])):
                    try:
                        raw.free(int(b.ep_paddr))
                    except BaseException as exc:
                        free_errors.append(f"bank{bank} {hex(int(b.ep_paddr))}: "
                                           f"{type(exc).__name__}: {exc}")
                allocs_by_bank[bank] = []
            result["free_errors"] = free_errors
            try:
                p = raw.ping()
                result["raw_ping_after"] = p
                result["bank_stats_after"] = _decode_ping(p)
                if used0 is not None:
                    result["leak_bytes_banks_decoded"] = {
                        str(b): (int(p["dram_banks"][b]["used_bytes"]) >> 32) - used0[b]
                        for b in range(8)}
                    result["leak_ok"] = all(v == 0 for v in result["leak_bytes_banks_decoded"].values())
                result["err_event_hex_after_final"] = raw.read_err_event().hex()
                result["err_event_zero"] = result["err_event_hex_after_final"] == "00" * 32
            except BaseException as exc:
                result["ping_after_error"] = str(exc)
                result["leak_ok"] = False
                result["err_event_zero"] = False
            try:
                raw.close()
            except BaseException as exc:
                result["close_exception"] = str(exc)
        try:
            ha = _health(out, "after", device)
            result["health_after"] = ha
            if not ha.get("exact_match") or ha.get("fnv1a64_hex") != ORACLE:
                result["ok"] = False
                result["failure_class"] = result.get("failure_class") or "health_after"
        except BaseException as exc:
            result["health_after_error"] = str(exc)
            result["ok"] = False
            result["failure_class"] = result.get("failure_class") or "health_after_error"
        if isinstance(result.get("health_before"), dict) and isinstance(result.get("health_after"), dict):
            pre = result["health_before"].get("wall_monotonic_ms") or 0.0
            post = result["health_after"].get("wall_monotonic_ms") or 0.0
            result["health_timing"] = {"pre_ms": pre, "post_ms": post,
                                       "ratio_post_over_pre": post / pre if pre else None}
            if pre and post >= 2.0 * pre:
                result["ok"] = False
                result["failure_class"] = result.get("failure_class") or "health_degradation"
        if (result.get("leak_ok") is False or result.get("err_event_zero") is False
                or result.get("free_errors")):
            result["ok"] = False
            result["failure_class"] = result.get("failure_class") or "cleanup"
    result["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    if result.get("ok"):
        result.pop("failure_class", None)
    _write_json(out / "result.json", result)
    print(json.dumps({
        "ok": result.get("ok"), "failure_class": result.get("failure_class"),
        "chains": len(result.get("chains") or []),
        "setup_ms": [result.get("setup_layer0_ms_wall"), result.get("setup_layer1_ms_wall"),
                     result.get("setup_layer2_ms_wall")],
        "leak_ok": result.get("leak_ok"), "err_event_zero": result.get("err_event_zero"),
        "health": result.get("health_timing"),
    }, indent=2))
    return 0 if result.get("ok") else 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--device", default=DEVICE)
    ap.add_argument("--timeout-ms", type=int, default=4000)
    ap.add_argument("--purpose", default="MOE nonquant resident full chain")
    a = ap.parse_args()
    lock = Path("/tmp/rk1828-device.lock").read_text(errors="replace") \
        if Path("/tmp/rk1828-device.lock").exists() else ""
    if f"purpose={a.purpose}" not in lock:
        print(json.dumps({"ok": False, "failure": "device_lock", "lock": lock}))
        return 75
    return run(a.out_dir.resolve(), device=a.device, timeout_ms=a.timeout_ms)


if __name__ == "__main__":
    raise SystemExit(main())
