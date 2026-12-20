#!/usr/bin/env python3
"""Device-side local weighted reduction for fixed Top-8 (2 experts/core) on RV32+V."""
from __future__ import annotations
import argparse, hashlib, json, struct, sys, time, traceback
from collections import OrderedDict
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import rk1828_moe_dispatch as MD  # noqa: E402
import rk1828_moe_expert as ME  # noqa: E402
import rk1828_raw_device as RD  # noqa: E402
import rk1828_raw_verify_gates as RVG  # noqa: E402

DEVICE_DEFAULT = "/dev/pcie-rkep-0000:02:00.0"
EXPECTED_ORACLE = RVG.EXPECTED_MOBILENET_FNV1A64
D_ROOT_DEFAULT = WORKSPACE / "results/2026-12-19-moe-stage-d"
M = 8
HIDDEN = 2048

def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()

def _write_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
    tmp.replace(path)

def build_reduce_asm(f0: int, f1: int, p: int, a0: int, a1: int, T: int = 8) -> str:
    lines = ["    li      t4, 64",
             "    vsetvli zero, t4, e16, m8, ta, ma"]
    # One 128-halfword compact16 tile contains 8 rows x 16 lanes.  m8/e16 handles
    # 64 halfwords = 4 rows at once; two chunks cover all 8 rows.
    for chunk in range(2):
        off = chunk * 128
        lines += [
            f"    li t0, {f0 + off}",
            f"    li t1, {f1 + off}",
            f"    li t2, {p + off}",
            f"    li t5, {a0 + off}",
            f"    li t6, {a1 + off}",
            "    li t4, 128",
            f"reduce_c{chunk}:",
            "    vle16.v v8, (t0)",
            "    vle16.v v16, (t5)",
            "    vfmul.vv v8, v8, v16",
            "    vle16.v v24, (t1)",
            "    vle16.v v16, (t6)",
            "    vfmul.vv v24, v24, v16",
            "    vfadd.vv v8, v8, v24",
            "    vse16.v v8, (t2)",
            "    addi t0, t0, 256",
            "    addi t1, t1, 256",
            "    addi t2, t2, 256",
            "    addi t4, t4, -1",
            f"    bnez t4, reduce_c{chunk}",
        ]
    return "\n".join(lines)

def build_alpha_table(ids: np.ndarray, alpha: np.ndarray, core: int, resident_by_core: dict) -> bytes:
    e0, e1 = resident_by_core[core]
    T = int(ids.shape[0])
    out = bytearray()
    for ex in (e0, e1):
        for t in range(T):
            ss = [s for s in range(ids.shape[1]) if int(ids[t, s]) == ex]
            if len(ss) != 1:
                raise ValueError(f"expected one slot for expert {ex} token {t}, got {ss}")
            ah = np.float16(alpha[t, ss[0]])
            out.extend(np.full(16, ah, dtype="<f2").tobytes())
    if len(out) != 512:
        raise ValueError(f"unexpected alpha table bytes {len(out)}")
    return bytes(out)

def compile_core_descriptors(root: Path, core: int, scratch: dict, weights: dict,
                             desc_bufs: dict, resident_by_core: dict) -> dict:
    e0, e1 = resident_by_core[core]
    out = {}
    for slot, ex in enumerate((e0, e1)):
        base = dict(scratch)
        base["Wg"] = weights[slot]["Wg"]; base["Wu"] = weights[slot]["Wu"]; base["Wd"] = weights[slot]["Wd"]
        base["F"] = scratch[f"F{slot}"]
        events, _ = ME.plan_buffers_and_events("full", base, M=M)
        post = None; zvfh = False
        if slot == 1:
            post = build_reduce_asm(scratch["F0"], scratch["F1"], scratch["P"],
                                    scratch["alpha"], scratch["alpha"] + 256, T=8)
            zvfh = True
        img = RD.compile_events_to_l1(events, prepend_init_prefix=True, append_final_poll=False,
                                      poll_limit=25_000_000, avoid_branch_512b_end=True,
                                      post_asm=post, enable_zvfh=zvfh)
        hdr = RD.parse_l1_descriptor_header(img[:0x60])
        if hdr.get("op_count") != 1094:
            raise RuntimeError(f"unexpected op_count {hdr.get('op_count')}")
        code_len = struct.unpack_from("<4I", img, 0x60)[1]
        for off in range(0x100, 0x100 + code_len, 4):
            w = struct.unpack_from("<I", img, off)[0]
            if (w & 0x7F) in (0x63, 0x67, 0x6F) and off % 512 in (0xFC, 0x1FC):
                raise RuntimeError(f"vulnerable branch at {hex(off)} in core {core} slot {slot}")
        out[slot] = img
    return out

def _health(dev_path: str, out: Path, stage: str) -> dict:
    t0 = time.monotonic()
    rep = dict(RVG.run_mobilenet_coexistence_oracle(dev_path=dev_path, live=True))
    rep["wall_monotonic_ms"] = round((time.monotonic() - t0) * 1000.0, 3)
    _write_json(out / f"health_{stage}.json", rep)
    return rep

def run_scenario(args) -> int:
    root = Path(args.root).resolve(); out = Path(args.out_dir).resolve(); out.mkdir(parents=True, exist_ok=True)
    route_name = args.route
    rdir = root / "routes" / route_name
    X = np.load(rdir / "X.npy"); ids = np.load(rdir / "ids.npy"); alpha = np.load(rdir / "alpha.npy")
    ref_slot_F = np.load(rdir / "reference/slot_F.npy")
    ref_fused = np.load(rdir / "reference/fused_fp32.npy")
    budget = json.loads(Path(args.budget_json).read_text())
    loc = budget["local_reduce"]
    fp64_atol = float(budget["fusion"]["fp32_vs_fp64_device_outputs_atol"])
    fp64_rtol = float(budget["fusion"]["fp32_vs_fp64_device_outputs_rtol"])
    result = {"schema": "rk1828-moe-local-reduce-run-v1", "route": route_name,
              "resident_by_core": {str(k): v for k, v in MD.RESIDENT_BY_CORE.items()},
              "warmup": int(args.warmup), "samples": int(args.samples),
              "out_dir": str(out), "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "ok": False}
    raw = None; core_items = {}; allocs = {}; safe = True; hb = ha = None
    try:
        hb = _health(args.device, out, "before"); result["health_before"] = hb
        if not hb.get("exact_match") or hb.get("fnv1a64_hex") != EXPECTED_ORACLE:
            result["failure_class"] = "health_before"; return 4
        raw = RD.RawNpuDevice(dev_path=args.device, diagnostic_dir=out, phase_prefix=f"local_reduce_{route_name}")
        raw.open(); ping0 = raw.ping(); result["raw_ping_before"] = ping0
        used0 = {c: int(ping0["dram_banks"][c]["used_bytes"]) for c in range(4)}
        t_setup0 = time.monotonic()
        for core in range(4):
            allocs[core] = []
            scratch = {}
            bufs = OrderedDict()
            sizes = [("x_row", 32768, True), ("xnative", 32768, False), ("S", 8192, True), ("Z", 8192, True),
                     ("F0", 32768, True), ("F1", 32768, True), ("P", 32768, True), ("alpha", 512, True)]
            for name, size, zero in sizes:
                buf = raw.alloc_dram(size, bank_id=core, align=256, zero=zero, track=False)
                if buf.bank_id != core: raise RuntimeError("wrong bank")
                bufs[name] = buf; allocs[core].append(buf.ep_paddr); scratch[name] = int(buf.local_addr)
            e0, e1 = MD.RESIDENT_BY_CORE[core]
            weights = {}
            for slot, ex in enumerate((e0, e1)):
                block = raw.alloc_dram(6 * 1024 * 1024, bank_id=core, align=256, zero=False, track=False)
                allocs[core].append(block.ep_paddr)
                wdir = root / f"experts/expert{ex}/weights/packed"
                addrs = {}
                for idx, wn in enumerate(("Wg", "Wu", "Wd")):
                    data = (wdir / f"{wn}.packed.bin").read_bytes()
                    raw.dma_write(block.ep_paddr, data, offset=idx * 2097152)
                    addrs[wn] = int(block.local_addr) + idx * 2097152
                weights[slot] = addrs
            imgs = compile_core_descriptors(root, core, scratch, weights, {}, MD.RESIDENT_BY_CORE)
            desc_bufs = {}
            for slot, img in imgs.items():
                dsize = ((len(img) + 255) // 256) * 256
                db = raw.alloc_dram(dsize, bank_id=core, align=256, zero=True, track=False)
                allocs[core].append(db.ep_paddr)
                raw.dma_write(db.ep_paddr, img); raw.backend.dcache_maint(db.ep_paddr, len(img), 2)
                desc_bufs[slot] = db
            core_items[core] = {"scratch": scratch, "bufs": bufs, "weights": weights,
                                "desc_bufs": desc_bufs, "descriptors": {s: _sha(imgs[s]) for s in imgs},
                                "upload_sig": None, "tainted_rows": 0}
        result["setup_ms"] = round((time.monotonic() - t_setup0) * 1000.0, 3)
        if args.preload_alpha:
            for core in range(4):
                tab = build_alpha_table(ids, alpha, core, MD.RESIDENT_BY_CORE)
                raw.dma_write(core_items[core]["bufs"]["alpha"].ep_paddr, tab)
        result["preload_alpha"] = bool(args.preload_alpha)
        result["placement"] = {str(c): {"scratch_local": {k: hex(v) for k, v in core_items[c]["scratch"].items()},
                                        "descriptors_sha256": core_items[c]["descriptors"]}
                               for c in range(4)}
        def execute_request(idx: int) -> dict:
            nonlocal safe
            t_req0 = time.monotonic()
            t0 = time.monotonic()
            plan = MD.dispatch_plan(X, ids, alpha, resident_by_core=MD.RESIDENT_BY_CORE)
            dispatch_ms = (time.monotonic() - t0) * 1000.0
            rounds = plan["rounds"]
            if len(rounds) != 2 or any(r["active_cores"] != [0, 1, 2, 3] for r in rounds):
                raise RuntimeError(f"local-reduce route shape unexpected: {len(rounds)}")
            # validate round0 slot0 / round1 slot1 and token-order rows
            for ri, r in enumerate(rounds):
                for tid in r["tasks"]:
                    task = plan["tasks"][tid]
                    if int(task["local_slot"]) != ri:
                        raise RuntimeError("local reduce expects slot0 then slot1 rounds")
                    if [int(x["token"]) for x in task["rows"]] != list(range(8)):
                        raise RuntimeError("local reduce expects token order 0..7 rows")
            for c in range(4):
                core_items[c]["upload_sig"] = None
            h2d_ms = 0.0; alpha_h2d_ms = 0.0; h2d_bytes = 0; alpha_bytes = 0
            reuse_skips = 0
            round_records = []
            for ri, r in enumerate(rounds):
                t_h0 = time.monotonic()
                for tid in r["tasks"]:
                    task = plan["tasks"][tid]; core = int(task["core"]); tokens = tuple(int(x["token"]) for x in task["rows"])
                    st = core_items[core]; sig = (tuple(ids.flatten().tolist()), tokens)
                    if st["upload_sig"] == sig:
                        reuse_skips += 1
                    else:
                        rows_bytes = np.ascontiguousarray(X[list(tokens)], dtype="<f2").tobytes(order="C")
                        raw.dma_write(st["bufs"]["x_row"].ep_paddr, rows_bytes)
                        h2d_bytes += len(rows_bytes); st["tainted_rows"] = len(tokens); st["upload_sig"] = sig
                h2d_ms += (time.monotonic() - t_h0) * 1000.0
                if ri == 1 and not args.preload_alpha:
                    t_a0 = time.monotonic()
                    for core in range(4):
                        tab = build_alpha_table(ids, alpha, core, MD.RESIDENT_BY_CORE)
                        raw.dma_write(core_items[core]["bufs"]["alpha"].ep_paddr, tab)
                        alpha_bytes += len(tab)
                    alpha_h2d_ms = (time.monotonic() - t_a0) * 1000.0
                pairs = []
                for tid in r["tasks"]:
                    task = plan["tasks"][tid]; core = int(task["core"])
                    pairs.append((core, core_items[core]["desc_bufs"][int(task["local_slot"])]))
                t_c0 = time.monotonic(); safe = False
                jr_s = raw.raw_submit_descriptors_multi(pairs, sync=False, timeout_ms=args.timeout_ms)
                RD.validate_job_result(jr_s, expected_cores=r["active_cores"], allow_running=True)
                jr_d = raw.wait_job(jr_s.job_id, timeout_ms=args.timeout_ms)
                RD.validate_job_result(jr_d, expected_cores=r["active_cores"], expected_status=0)
                safe = True
                cwall = (time.monotonic() - t_c0) * 1000.0
                round_records.append({"round": ri, "active_cores": r["active_cores"], "job_id": jr_s.job_id,
                                      "card_elapsed_us": float(jr_d.card_elapsed_us), "host_wall_ms": round(cwall, 4),
                                      "task_ids": r["tasks"]})
            t_d0 = time.monotonic()
            partials = {}
            for core in range(4):
                raw_p = raw.dma_read(core_items[core]["bufs"]["P"].ep_paddr, M * HIDDEN * 2)
                partials[core] = ME.unpack_compact16(raw_p, M, HIDDEN)
            d2h_ms = (time.monotonic() - t_d0) * 1000.0
            d2h_bytes = 4 * M * HIDDEN * 2
            t_f0 = time.monotonic()
            Y = np.zeros((M, HIDDEN), dtype=np.float32)
            for core in range(4):
                Y = (Y + partials[core].astype(np.float32)).astype(np.float32)
            fusion_ms = (time.monotonic() - t_f0) * 1000.0
            end_to_end_ms = (time.monotonic() - t_req0) * 1000.0
            # Status checks after timed window.
            t_s0 = time.monotonic()
            for rr, r in zip(round_records, rounds):
                hdrs = {}
                for tid in r["tasks"]:
                    task = plan["tasks"][tid]; core = int(task["core"])
                    h = RD.parse_l1_descriptor_header(raw.inline_read(
                        core_items[core]["desc_bufs"][int(task["local_slot"])], 0x60))
                    hdrs[str(core)] = h
                    if not ME._descriptor_completion_ok(h):
                        raise RuntimeError(f"descriptor incomplete core {core}: {h}")
                rr["headers"] = hdrs
            status_check_ms = (time.monotonic() - t_s0) * 1000.0
            # Verify final fused output against frozen local_reduce budget.
            rep = MD.MR.compare_tensors(Y, ref_fused, loc["atol"], loc["rtol"])
            Y64 = sum(partials[c].astype(np.float64) for c in range(4))
            diff64 = np.abs(Y.astype(np.float64) - Y64)
            lim64 = fp64_atol + fp64_rtol * np.abs(Y64)
            fp64_ok = bool((diff64 <= lim64).all())
            # Informational per-core partial error against FP32 expected partial.
            exp_partial = {}
            for core in range(4):
                e0, e1 = MD.RESIDENT_BY_CORE[core]
                exp = np.zeros((M, HIDDEN), dtype=np.float32)
                for t in range(M):
                    s0 = [s for s in range(8) if int(ids[t, s]) == e0][0]
                    s1 = [s for s in range(8) if int(ids[t, s]) == e1][0]
                    exp[t] = (np.float32(alpha[t, s0]) * ref_slot_F[t, s0] +
                              np.float32(alpha[t, s1]) * ref_slot_F[t, s1]).astype(np.float32)
                exp_partial[core] = exp
            part_err = {str(c): {"max_abs": float(np.max(np.abs(partials[c].astype(np.float32) - exp_partial[c]))),
                                 "max_ratio": float(np.max(np.abs(partials[c].astype(np.float32) - exp_partial[c]) /
                                                           np.maximum(loc["atol"] + loc["rtol"] * np.abs(exp_partial[c]), 1e-30)))}
                        for c in range(4)}
            err_hex = raw.read_err_event().hex()
            if err_hex != "00" * 32:
                raise RuntimeError(f"err_event {err_hex}")
            if not rep["ok"] or not fp64_ok:
                raise RuntimeError(f"local reduction numerical fail: fusion={rep} fp64_ok={fp64_ok}")
            return {"ok": True, "sample": idx, "dispatch_ms": round(dispatch_ms, 4),
                    "h2d_ms": round(h2d_ms + alpha_h2d_ms, 4),
                    "input_h2d_ms": round(h2d_ms, 4), "alpha_h2d_ms": round(alpha_h2d_ms, 4),
                    "h2d_bytes": h2d_bytes + alpha_bytes, "input_h2d_bytes": h2d_bytes,
                    "alpha_h2d_bytes": alpha_bytes, "h2d_reuse_skips": reuse_skips,
                    "compute_wall_ms": round(sum(r["host_wall_ms"] for r in round_records), 4),
                    "compute_card_us_sum": round(sum(r["card_elapsed_us"] for r in round_records), 3),
                    "d2h_ms": round(d2h_ms, 4), "d2h_bytes": d2h_bytes,
                    "baseline_d2h_bytes": 8 * M * HIDDEN * 2,
                    "fusion_ms": round(fusion_ms, 4), "end_to_end_ms": round(end_to_end_ms, 4),
                    "status_check_ms": round(status_check_ms, 4),
                    "round_count": len(rounds), "task_count": len(plan["tasks"]),
                    "local_reduce_metrics": {"ok": bool(rep["ok"]), "max_abs_error": rep["max_abs_error"],
                                             "max_tolerance_ratio": rep["max_tolerance_ratio"],
                                             "exceeds_count": rep["exceeds_count"], "finite": rep["finite"]},
                    "fp32_vs_fp64_ok": fp64_ok, "fp32_vs_fp64_max_abs": float(diff64.max()),
                    "partial_info_error": part_err, "rounds": round_records, "err_event_hex": err_hex,
                    "_partials": partials, "_Y": Y}
        samples = []
        total = int(args.warmup) + int(args.samples)
        for i in range(total):
            rec = execute_request(i); partials = rec.pop("_partials"); Y = rec.pop("_Y")
            rec["measured"] = i >= int(args.warmup); samples.append(rec)
            if args.save_arrays and i == total - 1:
                for c in range(4): np.save(out / f"core{c}_partial_final.npy", partials[c])
                np.save(out / "Y_local_final.npy", Y)
        result["samples"] = samples
        measured = [s for s in samples if s["measured"]]
        keys = ("dispatch_ms", "h2d_ms", "input_h2d_ms", "alpha_h2d_ms", "compute_wall_ms",
                "compute_card_us_sum", "d2h_ms", "fusion_ms", "end_to_end_ms", "status_check_ms",
                "h2d_bytes", "d2h_bytes")
        summary = {}
        for k in keys:
            vals = np.asarray([s[k] for s in measured], dtype=np.float64)
            summary[k] = {"n": int(vals.size), "min": float(vals.min()), "p50": float(np.percentile(vals, 50)),
                          "p95": float(np.percentile(vals, 95)), "max": float(vals.max()), "mean": float(vals.mean())}
        result["summary"] = summary
        for core in range(4):
            for ep in reversed(allocs[core]): raw.free(ep)
            allocs[core].clear()
        ping_after = raw.ping()
        used_after = {c: int(ping_after["dram_banks"][c]["used_bytes"]) for c in range(4)}
        result["leak_bytes_banks"] = {str(c): used_after[c] - used0[c] for c in range(4)}
        result["leak_ok"] = all(v == 0 for v in result["leak_bytes_banks"].values())
        if not result["leak_ok"]: raise RuntimeError(f"leak {result['leak_bytes_banks']}")
        result["ok"] = True
    except BaseException as exc:
        result["exception"] = {"type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc()}
        result["failure_class"] = result.get("failure_class") or "exception"; result["ok"] = False
        if raw is not None and safe:
            for core in range(4):
                for ep in reversed(allocs.get(core, [])):
                    try: raw.free(ep)
                    except Exception: pass
                allocs[core] = []
    finally:
        if raw is not None:
            try: raw.close()
            except BaseException as exc: result["close_exception"] = str(exc)
        try:
            ha = _health(args.device, out, "after"); result["health_after"] = ha
            if not ha.get("exact_match") or ha.get("fnv1a64_hex") != EXPECTED_ORACLE:
                result["ok"] = False; result["failure_class"] = result.get("failure_class") or "health_after"
        except BaseException as exc:
            result["health_after_error"] = str(exc); result["ok"] = False
            result["failure_class"] = result.get("failure_class") or "health_after_error"
        if isinstance(result.get("health_before"), dict) and isinstance(result.get("health_after"), dict):
            b1, b2 = result["health_before"], result["health_after"]
            pre = b1.get("wall_monotonic_ms") or b1.get("elapsed_ms") or 0.0
            post = b2.get("wall_monotonic_ms") or b2.get("elapsed_ms") or 0.0
            result["health_timing"] = {"pre_ms": pre, "post_ms": post, "ratio_post_over_pre": post / pre if pre else None}
            if pre and post >= 2.0 * pre:
                result["ok"] = False; result["failure_class"] = result.get("failure_class") or "health_degradation"
    result["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    _write_json(out / "result.json", result)
    print(json.dumps({"schema": result["schema"], "route": route_name, "ok": result.get("ok"),
                      "failure_class": result.get("failure_class"), "summary": result.get("summary")},
                     indent=2, ensure_ascii=False))
    return 0 if result.get("ok") else 2

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sp = ap.add_subparsers(dest="cmd", required=True)
    rp = sp.add_parser("run")
    rp.add_argument("--root", type=Path, default=D_ROOT_DEFAULT)
    rp.add_argument("--out-dir", type=Path, required=True)
    rp.add_argument("--route", default="T8_rotation")
    rp.add_argument("--budget-json", type=Path, required=True)
    rp.add_argument("--warmup", type=int, default=5)
    rp.add_argument("--samples", type=int, default=20)
    rp.add_argument("--timeout-ms", type=int, default=4000)
    rp.add_argument("--device", default=DEVICE_DEFAULT)
    rp.add_argument("--purpose", required=True)
    rp.add_argument("--save-arrays", action="store_true")
    rp.add_argument("--preload-alpha", action="store_true")
    args = ap.parse_args(argv)
    return run_scenario(args)

if __name__ == "__main__":
    raise SystemExit(main())
