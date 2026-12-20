#!/usr/bin/env python3
"""T1 Top-8 MoE compute with token transfer by card-internal cross-core copy vs host relay."""
from __future__ import annotations
import argparse, hashlib, json, struct, sys, time, traceback
from collections import OrderedDict
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path: sys.path.insert(0, str(HERE))
import rk1828_moe_dispatch as MD
import rk1828_moe_exchange as EX
import rk1828_moe_expert as ME
import rk1828_raw_device as RD
import rk1828_raw_verify_gates as RVG

DEVICE_DEFAULT = "/dev/pcie-rkep-0000:02:00.0"
EXPECTED_ORACLE = RVG.EXPECTED_MOBILENET_FNV1A64
D_ROOT_DEFAULT = HERE.parent / "results/2026-12-19-moe-stage-d"
M = 8; HIDDEN = 2048

def _sha(b: bytes) -> str: return hashlib.sha256(b).hexdigest()
def _write_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True); tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, sort_keys=True) + "\n"); tmp.replace(path)

def _health(dev, out, stage):
    t0 = time.monotonic(); rep = dict(RVG.run_mobilenet_coexistence_oracle(dev_path=dev, live=True))
    rep["wall_monotonic_ms"] = round((time.monotonic() - t0) * 1000.0, 3)
    _write_json(out / f"health_{stage}.json", rep); return rep

def compile_desc(scratch: dict, weights: dict, faddr: int):
    base = {"x_row": scratch["x_row"], "xnative": scratch["xnative"], "S": scratch["S"], "Z": scratch["Z"],
            "F": faddr, "Wg": weights["Wg"], "Wu": weights["Wu"], "Wd": weights["Wd"]}
    events, _ = ME.plan_buffers_and_events("full", base, M=M)
    img = ME.compile_plan(events)
    hdr = RD.parse_l1_descriptor_header(img[:0x60])
    if hdr.get("op_count") != 1094: raise RuntimeError("bad op_count")
    code_len = struct.unpack_from("<4I", img, 0x60)[1]
    for off in range(0x100, 0x100 + code_len, 4):
        w = struct.unpack_from("<I", img, off)[0]
        if (w & 0x7F) in (0x63, 0x67, 0x6F) and off % 512 in (0xFC, 0x1FC):
            raise RuntimeError(f"vulnerable branch {hex(off)}")
    return img

def run(args) -> int:
    root = Path(args.root).resolve(); out = Path(args.out_dir).resolve(); out.mkdir(parents=True, exist_ok=True)
    rdir = root / "routes" / args.route
    X = np.load(rdir / "X.npy"); ids = np.load(rdir / "ids.npy"); alpha = np.load(rdir / "alpha.npy")
    ref_slot = np.load(rdir / "reference/slot_F.npy"); ref_fused = np.load(rdir / "reference/fused_fp32.npy")
    budget = json.loads((root / "budget/frozen_budget.json").read_text())
    af, rf = float(budget["expert_F"]["atol"]), float(budget["expert_F"]["rtol"])
    fa, fr = float(budget["fusion"]["fp32_vs_fp64_device_outputs_atol"]), float(budget["fusion"]["fp32_vs_fp64_device_outputs_rtol"])
    plan0 = MD.dispatch_plan(X, ids, alpha, resident_by_core=MD.RESIDENT_BY_CORE)
    if X.shape[0] != 1 or len(plan0["rounds"]) != 2:
        raise ValueError("xcore integration expects T=1 route with two rounds")
    xpad = np.zeros((M, HIDDEN), dtype=np.float16); xpad[0] = X[0]
    block = xpad.astype("<f2").tobytes(order="C")
    result = {"schema": "rk1828-moe-xcore-integration-v1", "route": args.route,
              "warmup": args.warmup, "samples": args.samples, "out_dir": str(out),
              "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "ok": False}
    raw = None; allocs = {c: [] for c in range(4)}; core_items = {}; safe = True; hb = ha = None
    try:
        hb = _health(args.device, out, "before"); result["health_before"] = hb
        if not hb.get("exact_match") or hb.get("fnv1a64_hex") != EXPECTED_ORACLE:
            result["failure_class"] = "health_before"; return 4
        raw = RD.RawNpuDevice(dev_path=args.device, diagnostic_dir=out, phase_prefix="moe_xcore")
        raw.open(); ping0 = raw.ping(); result["raw_ping_before"] = ping0
        used0 = {c: int(ping0["dram_banks"][c]["used_bytes"]) for c in range(4)}
        # Token source buffer on Core0.
        src_tok = raw.alloc_dram(32768, bank_id=0, align=256, zero=True, track=False)
        allocs[0].append(src_tok.ep_paddr); raw.dma_write(src_tok.ep_paddr, block)
        # Per-core x_row, scratch, two expert weights and two descriptors.
        for core in range(4):
            scratch = {}; bufs = OrderedDict()
            for name, size, zero in [("x_row", 32768, True), ("xnative", 32768, False),
                                     ("S", 8192, True), ("Z", 8192, True)]:
                b = raw.alloc_dram(size, bank_id=core, align=256, zero=zero, track=False)
                allocs[core].append(b.ep_paddr); bufs[name] = b; scratch[name] = int(b.local_addr)
            e0, e1 = MD.RESIDENT_BY_CORE[core]
            weights = []; fbufs = []; faddrs = []
            for slot, ex in enumerate((e0, e1)):
                fb = raw.alloc_dram(32768, bank_id=core, align=256, zero=True, track=False)
                allocs[core].append(fb.ep_paddr); fbufs.append(fb); faddrs.append(int(fb.local_addr))
                blockw = raw.alloc_dram(6 * 1024 * 1024, bank_id=core, align=256, zero=False, track=False)
                allocs[core].append(blockw.ep_paddr)
                wdir = root / f"experts/expert{ex}/weights/packed"; addrs = {}
                for idx, wn in enumerate(("Wg", "Wu", "Wd")):
                    data = (wdir / f"{wn}.packed.bin").read_bytes()
                    raw.dma_write(blockw.ep_paddr, data, offset=idx * 2097152)
                    addrs[wn] = int(blockw.local_addr) + idx * 2097152
                weights.append(addrs)
            desc_bufs = {}; desc_shas = {}
            for slot in range(2):
                img = compile_desc(scratch, weights[slot], faddrs[slot])
                dsize = ((len(img) + 255) // 256) * 256
                db = raw.alloc_dram(dsize, bank_id=core, align=256, zero=True, track=False)
                allocs[core].append(db.ep_paddr); raw.dma_write(db.ep_paddr, img)
                raw.backend.dcache_maint(db.ep_paddr, len(img), 2)
                desc_bufs[slot] = db; desc_shas[slot] = _sha(img)
            copy_desc_bufs = {}; copy_desc_shas = {}
            for c in range(4):
                cross = (c != 0)
                # Cross-core pull uses RCCL remote-read mode (RD_DPU=3/ADDR1)
                # writing into exec core's local x_row; the old simultaneous
                # RD+WR extended-path config is an invalid failure control.
                cimg = EX.build_copy_descriptor(
                    src_tok.local_addr, scratch["x_row"], 32768,
                    src_core=0, dst_core=c, cross_core=cross,
                    ext_mode="read" if cross else "local")
                csize = ((len(cimg) + 255) // 256) * 256
                cdb = raw.alloc_dram(csize, bank_id=c, align=256, zero=True, track=False)
                allocs[c].append(cdb.ep_paddr)
                raw.dma_write(cdb.ep_paddr, cimg)
                raw.backend.dcache_maint(cdb.ep_paddr, len(cimg), 2)
                copy_desc_bufs[c] = cdb; copy_desc_shas[c] = _sha(cimg)
            core_items[core] = {"scratch": scratch, "bufs": bufs, "weights": weights,
                                "fbufs": fbufs, "faddrs": faddrs, "desc_bufs": desc_bufs,
                                "desc_shas": desc_shas, "copy_desc_buf": copy_desc_bufs[core],
                                "copy_desc_sha": copy_desc_shas[core]}
        def transfer_host_relay() -> float:
            t0 = time.monotonic()
            data = raw.dma_read(src_tok.ep_paddr, 32768)
            for c in range(4):
                raw.dma_write(core_items[c]["bufs"]["x_row"].ep_paddr, data)
            return (time.monotonic() - t0) * 1000.0
        def transfer_xcore() -> dict:
            # Submit all four per-core copy descriptors as one multi-core job
            # (core0 local control + cores1-3 remote-read from core0).
            pairs = [(c, core_items[c]["copy_desc_buf"]) for c in range(4)]
            t0 = time.monotonic()
            nonlocal safe
            safe = False
            jr_s = raw.raw_submit_descriptors_multi(pairs, sync=False, timeout_ms=4000)
            RD.validate_job_result(jr_s, expected_cores=[0, 1, 2, 3], allow_running=True)
            jr_d = raw.wait_job(jr_s.job_id, timeout_ms=4000)
            RD.validate_job_result(jr_d, expected_cores=[0, 1, 2, 3], expected_status=0)
            safe = True
            host_wall_ms = (time.monotonic() - t0) * 1000.0
            copies = [{"dst_core": c,
                       "kind": "local_control" if c == 0 else "cross_core",
                       "descriptor_sha256": core_items[c]["copy_desc_sha"]}
                      for c in range(4)]
            return {"host_wall_ms": round(host_wall_ms, 4),
                    "job_id": jr_s.job_id,
                    "card_elapsed_us": float(jr_d.card_elapsed_us),
                    "copies": copies}
        def compute_and_fuse() -> dict:
            task_out = {}; round_recs = []; t_comp0 = time.monotonic()
            for ri, r in enumerate(plan0["rounds"]):
                pairs = [(c, core_items[c]["desc_bufs"][int(plan0["tasks"][tid]["local_slot"])])
                         for c in r["active_cores"] for tid in r["tasks"] if int(plan0["tasks"][tid]["core"]) == c]
                safe_flag = False
                t0 = time.monotonic()
                nonlocal safe
                safe = False
                jr_s = raw.raw_submit_descriptors_multi(pairs, sync=False, timeout_ms=4000)
                RD.validate_job_result(jr_s, expected_cores=r["active_cores"], allow_running=True)
                jr_d = raw.wait_job(jr_s.job_id, timeout_ms=4000)
                RD.validate_job_result(jr_d, expected_cores=r["active_cores"], expected_status=0)
                safe = True
                cwall = (time.monotonic() - t0) * 1000.0
                round_recs.append({"round": ri, "active_cores": r["active_cores"], "task_ids": r["tasks"],
                                   "card_elapsed_us": float(jr_d.card_elapsed_us), "host_wall_ms": round(cwall, 4)})
            compute_wall_ms = (time.monotonic() - t_comp0) * 1000.0
            t_d0 = time.monotonic(); slot_F = np.zeros((1, 8, HIDDEN), dtype=np.float32)
            for ri, r in enumerate(plan0["rounds"]):
                for tid in r["tasks"]:
                    task = plan0["tasks"][tid]; core = int(task["core"]); slot = int(task["local_slot"])
                    # T1 route: exactly one valid row at row0; read compact16 F buffer.
                    raw_f = raw.dma_read(core_items[core]["fbufs"][slot].ep_paddr, M * HIDDEN * 2)
                    arr = ME.unpack_compact16(raw_f, M, HIDDEN)
                    s_idx = int(task["rows"][0]["slot"])
                    slot_F[0, s_idx] = arr[0].astype(np.float32)
            d2h_ms = (time.monotonic() - t_d0) * 1000.0
            t_f0 = time.monotonic()
            Y = MD.combine_fp32(slot_F, alpha); fusion_ms = (time.monotonic() - t_f0) * 1000.0
            uverify = MD.verify_unfused_outputs(slot_F, ref_slot, atol=af, rtol=rf)
            if not uverify["ok"]: raise RuntimeError(f"unfused fail {uverify['errors'][:2]}")
            fus = MD.verify_fusion_with_ref_slots(Y, slot_F, alpha, ref_fused, ref_slot,
                                                   fp32_vs_fp64_atol=fa, fp32_vs_fp64_rtol=fr,
                                                   expert_F_atol=af, expert_F_rtol=rf)
            if not fus["ok"]: raise RuntimeError(f"fusion fail {fus}")
            return {"compute_wall_ms": round(compute_wall_ms, 4),
                    "compute_card_us_sum": round(sum(r["card_elapsed_us"] for r in round_recs), 3),
                    "d2h_ms": round(d2h_ms, 4), "fusion_ms": round(fusion_ms, 4),
                    "fusion": fus, "unfused_max_abs": uverify["max_abs_error"],
                    "rounds": round_recs}
        total = args.warmup + args.samples; records = []
        for i in range(total):
            # Verify source/x_row match for both paths after transfer.
            host_t = transfer_host_relay()
            host_rows = [raw.dma_read(core_items[c]["bufs"]["x_row"].ep_paddr, 32768) for c in range(4)]
            if any(r != block for r in host_rows): raise RuntimeError("host relay x_row mismatch")
            host_res = compute_and_fuse()
            # Freshness control: clear x_row before cross-core copies so bytes
            # copied from source core (not prior host-relay content) are verified.
            zeros_block = bytes(32768)
            for c in range(4):
                raw.dma_write(core_items[c]["bufs"]["x_row"].ep_paddr, zeros_block)
            src_after_zero = raw.dma_read(src_tok.ep_paddr, 32768)
            xc = transfer_xcore()
            src_after_copy = raw.dma_read(src_tok.ep_paddr, 32768)
            xc_rows = [raw.dma_read(core_items[c]["bufs"]["x_row"].ep_paddr, 32768) for c in range(4)]
            if any(r != block for r in xc_rows):
                reps = []
                for c in range(4):
                    g = xc_rows[c]
                    fd = next((j for j in range(len(g)) if g[j] != block[j]), None)
                    reps.append({"core": c, "first_diff": fd,
                                 "local_addr": hex(core_items[c]["scratch"]["x_row"]),
                                 "src_local": hex(src_tok.local_addr),
                                 "got_first": g[:16].hex(), "exp_first": block[:16].hex()})
                raise RuntimeError(f"xcore x_row mismatch src0_ok={src_after_zero == block} src1_ok={src_after_copy == block} copies={xc} {reps}")
            xc_res = compute_and_fuse()
            rec = {"sample": i, "measured": i >= args.warmup,
                   "host_relay_transfer_ms": round(host_t, 4),
                   "xcore_transfer": xc, "host_relay": host_res, "xcore": xc_res,
                   "host_relay_e2e_ms": round(host_t + host_res["compute_wall_ms"] + host_res["d2h_ms"] + host_res["fusion_ms"], 4),
                   "xcore_e2e_ms": round(xc["host_wall_ms"] + xc_res["compute_wall_ms"] + xc_res["d2h_ms"] + xc_res["fusion_ms"], 4)}
            records.append(rec)
        result["samples"] = records
        measured = [r for r in records if r["measured"]]
        summary = {}
        for k in ("host_relay_transfer_ms", "xcore_transfer_host_wall", "host_relay_e2e_ms", "xcore_e2e_ms",
                  "host_relay_compute_wall", "xcore_compute_wall", "host_relay_d2h", "xcore_d2h"):
            pass
        def stats(vals):
            arr = np.asarray(vals, dtype=np.float64)
            return {"n": int(arr.size), "min": float(arr.min()), "p50": float(np.percentile(arr, 50)),
                    "p95": float(np.percentile(arr, 95)), "max": float(arr.max()), "mean": float(arr.mean())}
        summary = {
            "host_relay_transfer_ms": stats([r["host_relay_transfer_ms"] for r in measured]),
            "xcore_transfer_ms": stats([r["xcore_transfer"]["host_wall_ms"] for r in measured]),
            "host_relay_compute_wall_ms": stats([r["host_relay"]["compute_wall_ms"] for r in measured]),
            "xcore_compute_wall_ms": stats([r["xcore"]["compute_wall_ms"] for r in measured]),
            "host_relay_e2e_ms": stats([r["host_relay_e2e_ms"] for r in measured]),
            "xcore_e2e_ms": stats([r["xcore_e2e_ms"] for r in measured]),
            "host_relay_d2h_ms": stats([r["host_relay"]["d2h_ms"] for r in measured]),
            "xcore_d2h_ms": stats([r["xcore"]["d2h_ms"] for r in measured]),
        }
        result["summary"] = summary
        for c in range(4):
            for ep in reversed(allocs[c]): raw.free(ep)
            allocs[c].clear()
        ping_after = raw.ping(); used_after = {c: int(ping_after["dram_banks"][c]["used_bytes"]) for c in range(4)}
        result["leak_bytes_banks"] = {str(c): used_after[c] - used0[c] for c in range(4)}
        result["leak_ok"] = all(v == 0 for v in result["leak_bytes_banks"].values())
        if not result["leak_ok"]: raise RuntimeError(f"leak {result['leak_bytes_banks']}")
        result["ok"] = True
    except BaseException as exc:
        result["exception"] = {"type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc()}
        result["failure_class"] = result.get("failure_class") or "exception"; result["ok"] = False
        if raw is not None and safe:
            for c in range(4):
                for ep in reversed(allocs.get(c, [])):
                    try: raw.free(ep)
                    except Exception: pass
                allocs[c] = []
    finally:
        if raw is not None:
            if safe:
                for c in range(4):
                    for ep in reversed(allocs.get(c, [])):
                        try: raw.free(ep)
                        except Exception: pass
                    allocs[c] = []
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
            result["health_timing"] = {"pre_ms": pre, "post_ms": post, "ratio_post_over_pre": post/pre if pre else None}
            if pre and post >= 2.0 * pre:
                result["ok"] = False; result["failure_class"] = result.get("failure_class") or "health_degradation"
    result["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    _write_json(out / "result.json", result)
    print(json.dumps({"schema": result["schema"], "route": args.route, "ok": result.get("ok"),
                      "failure_class": result.get("failure_class"), "summary": result.get("summary")},
                     indent=2, ensure_ascii=False))
    return 0 if result.get("ok") else 2

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    sp = ap.add_subparsers(dest="cmd", required=True)
    rp = sp.add_parser("run"); rp.add_argument("--root", type=Path, default=D_ROOT_DEFAULT)
    rp.add_argument("--out-dir", type=Path, required=True); rp.add_argument("--route", default="T1_basic")
    rp.add_argument("--warmup", type=int, default=1); rp.add_argument("--samples", type=int, default=5)
    rp.add_argument("--timeout-ms", type=int, default=4000); rp.add_argument("--device", default=DEVICE_DEFAULT)
    rp.add_argument("--purpose", required=True); rp.add_argument("--save-arrays", action="store_true")
    return run(ap.parse_args(argv))

if __name__ == "__main__":
    raise SystemExit(main())
