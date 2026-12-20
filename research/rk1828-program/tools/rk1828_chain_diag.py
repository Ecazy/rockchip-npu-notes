#!/usr/bin/env python3
"""Focused single-core diagnostic for parameterized chain descriptor correctness."""
from __future__ import annotations
import argparse, hashlib, json, struct, sys, time, traceback
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import rk1828_moe_baseline as MB
import rk1828_moe_chain as CH
import rk1828_moe_completion as MC
import rk1828_moe_expert as ME
import rk1828_raw_device as RD
import rk1828_raw_verify_gates as RVG
DEVICE = "/dev/pcie-rkep-0000:02:00.0"
ORACLE = RVG.EXPECTED_MOBILENET_FNV1A64
B2 = WORKSPACE / "results/2026-12-19-moe-baseline2"
E_ROOT = WORKSPACE / "results/2026-12-19-moe-stage-e"
HIDDEN = 2048


def _sha(b): return hashlib.sha256(b).hexdigest()


def _write_json(p: Path, o):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(o, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
    tmp.replace(p)


def _health(out: Path, stage: str):
    t0 = time.monotonic()
    rep = dict(RVG.run_mobilenet_coexistence_oracle(dev_path=DEVICE, live=True))
    rep["wall_monotonic_ms"] = round((time.monotonic() - t0) * 1000.0, 3)
    _write_json(out / f"health_{stage}.json", rep)
    return rep


def _alloc(raw, core, name, size, allocs, zero=True):
    b = raw.alloc_dram(size, bank_id=core, align=256, zero=zero, track=False)
    allocs.setdefault(core, []).append(b)
    return b


def _events_abs(scratch, waddrs, x_local, f_local, M=8):
    b = dict(scratch)
    b.update({"Wg": int(waddrs["Wg"]), "Wu": int(waddrs["Wu"]), "Wd": int(waddrs["Wd"]),
              "x_row": int(x_local), "F": int(f_local)})
    ev, _ = ME.plan_buffers_and_events("full", b, M=M)
    return ev


def run(out: Path):
    out.mkdir(parents=True, exist_ok=True)
    result = {"schema": "rk1828-chain-diag-v1", "ok": False}
    raw = None; allocs = {}; used0 = None
    try:
        hb = _health(out, "before"); result["health_before"] = hb
        if not hb.get("exact_match") or hb.get("fnv1a64_hex") != ORACLE:
            result["failure_class"] = "health_before"; return 4
        raw = RD.RawNpuDevice(dev_path=DEVICE, diagnostic_dir=out, phase_prefix="chain_diag")
        raw.open(); ping0 = raw.ping()
        used0 = {c: int(ping0["dram_banks"][c]["used_bytes"]) for c in range(4)}
        if raw.read_err_event() != b"\x00" * 32: raise RuntimeError("err_event before")
        # core0 only
        scratch_bufs = {}
        scratch = {}
        for nm, sz in (("x_row", 32768), ("xnative", 32768), ("S", 8192), ("Z", 8192), ("F", 32768)):
            b = _alloc(raw, 0, nm, sz, allocs, zero=True)
            scratch_bufs[nm] = b; scratch[nm] = int(b.local_addr)
        x0 = _alloc(raw, 0, "x0", 32768, allocs)
        x1 = _alloc(raw, 0, "x1", 32768, allocs)
        f1 = _alloc(raw, 0, "F1", 32768, allocs)
        marker = _alloc(raw, 0, "marker", 256, allocs)
        param = _alloc(raw, 0, "param", 256, allocs)
        # weights experts 0,1
        weights = {}
        for e in (0, 1):
            wb = _alloc(raw, 0, f"w{e}", 6 * 1024 * 1024, allocs, zero=False)
            addrs = {}
            for i, wn in enumerate(("Wg", "Wu", "Wd")):
                data = (E_ROOT / f"experts/expert{e}/weights/packed/{wn}.packed.bin").read_bytes()
                raw.dma_write(wb.ep_paddr, data, offset=i * 2097152)
                addrs[wn] = int(wb.local_addr) + i * 2097152
            weights[e] = addrs
        # inputs from route T32 rows 0..7
        X = np.load(B2 / "routes/R_T32_calibration/X.npy")
        xin0 = np.ascontiguousarray(X[:8].astype("<f2"))
        xin1 = np.ascontiguousarray(X[8:16].astype("<f2"))
        raw.dma_write(x0.ep_paddr, xin0.tobytes())
        raw.dma_write(x1.ep_paddr, xin1.tobytes())
        # compile single descriptors (standard absolute)
        singles = {}
        for e, xbuf in ((0, x0), (1, x1)):
            ev = _events_abs(scratch, weights[e], int(xbuf.local_addr), scratch["F"], M=8)
            img = ME.compile_plan(ev)
            meta = MC.descriptor_meta_from_image(img)
            db = _alloc(raw, 0, f"single_desc_e{e}", ((len(img) + 255)//256)*256, allocs)
            raw.dma_write(db.ep_paddr, img); raw.backend.dcache_maint(db.ep_paddr, len(img), 2)
            singles[e] = (db, meta)
        # compile chain descriptors variants
        variants = {}
        # abs no markers
        ev_abs_nom = _events_abs(scratch, weights[0], int(x0.local_addr), scratch["F"], M=8) + \
                     _events_abs(scratch, weights[1], int(x1.local_addr), int(f1.local_addr), M=8)
        variants["abs_no_markers"] = ME.compile_plan(ev_abs_nom)
        # abs with markers (use generic compiler directly)
        ev_abs_m = (_events_abs(scratch, weights[0], int(x0.local_addr), scratch["F"], M=8) +
                    [{"kind": "marker", "addr": int(marker.local_addr), "offset": 0}] +
                    _events_abs(scratch, weights[1], int(x1.local_addr), int(f1.local_addr), M=8) +
                    [{"kind": "marker", "addr": int(marker.local_addr), "offset": 32}])
        variants["abs_with_markers"] = RD.compile_events_to_l1(
            ev_abs_m, prepend_init_prefix=True, append_final_poll=False,
            poll_limit=25_000_000, avoid_branch_512b_end=True)
        # generic w_table with markers
        img_gen, meta_gen = CH.compile_chain_descriptor(
            scratch, f0_local=scratch["F"], f1_local=int(f1.local_addr),
            marker_local=int(marker.local_addr), param_table_local=int(param.local_addr), M0=8, M1=8)
        variants["generic_with_markers"] = img_gen
        # generic w_table no markers: remove marker events from build_chain_events then compile
        ev_gen_nom = [dict(e) for e in CH.build_chain_events(
            scratch, f0_local=scratch["F"], f1_local=int(f1.local_addr),
            marker_local=int(marker.local_addr), param_table_local=int(param.local_addr), M0=8, M1=8)
            if e.get("kind") != "marker"]
        variants["generic_no_markers"] = RD.compile_events_to_l1(
            ev_gen_nom, prepend_init_prefix=True, append_final_poll=False,
            poll_limit=25_000_000, avoid_branch_512b_end=True)
        desc_bufs = {}
        metas = {}
        for nm, img in variants.items():
            meta = MC.descriptor_meta_from_image(img)
            db = _alloc(raw, 0, f"desc_{nm}", ((len(img) + 255)//256)*256, allocs)
            raw.dma_write(db.ep_paddr, img); raw.backend.dcache_maint(db.ep_paddr, len(img), 2)
            desc_bufs[nm] = db; metas[nm] = meta
        # Run single references
        tok = MC.SubmissionTokenSource()
        def run_one(db, meta, tok_val, extra_before=None):
            MC.reset_descriptor_telemetry_fast(raw, db, meta, verify=False, token=tok_val, dcache_maint=False)
            if extra_before: extra_before()
            js = raw.raw_submit_descriptors_multi([(0, db)], sync=False, timeout_ms=4000)
            RD.validate_job_result(js, expected_cores=[0], allow_running=True)
            jd = raw.wait_job(js.job_id, timeout_ms=4000)
            RD.validate_job_result(jd, expected_cores=[0], expected_status=0)
            hdr, _ = MC.read_descriptor_header_dma(raw, db)
            v = MC.validate_completion_header(hdr, expected_core=0, meta=meta, expected_token=tok_val)
            if not v["ok"]: raise RuntimeError(f"header fail {v}")
            return hdr
        single_outs = {}
        for e, (db, meta) in singles.items():
            run_one(db, meta, tok.next())
            rb = raw.dma_read(scratch_bufs["F"].ep_paddr, 8 * HIDDEN * 2)
            arr = ME.unpack_compact16(rb, 8, HIDDEN)
            single_outs[e] = arr.copy()
        # params values for generic
        vals = [weights[0]["Wg"], weights[0]["Wu"], weights[0]["Wd"],
                int(x0.local_addr),
                weights[1]["Wg"], weights[1]["Wu"], weights[1]["Wd"],
                int(x1.local_addr)]
        blob = struct.pack("<8I", *[v & 0xFFFFFFFF for v in vals])
        # Scalar-load probe: read param table words via RV32 scalar load into marker+64
        asm_lines = []
        RD._emit_li(asm_lines, "t0", int(param.local_addr))
        asm_lines.append("    lw      t1, 0(t0)")
        asm_lines.append("    lw      t2, 28(t0)")
        RD._emit_li(asm_lines, "t0", int(marker.local_addr) + 64)
        asm_lines.append("    sw      t1, 0(t0)")
        asm_lines.append("    sw      t2, 4(t0)")
        probe_img = RD.compile_events_to_l1(
            [{"kind": "poll", "addr": 0x7D0}], prepend_init_prefix=True,
            append_final_poll=False, poll_limit=25_000_000,
            avoid_branch_512b_end=True, post_asm="\n".join(asm_lines),
            tail_core_reg="t2")
        probe_meta = MC.descriptor_meta_from_image(probe_img)
        probe_db = _alloc(raw, 0, "probe_desc", ((len(probe_img) + 255)//256)*256, allocs)
        raw.dma_write(probe_db.ep_paddr, probe_img); raw.backend.dcache_maint(probe_db.ep_paddr, len(probe_img), 2)
        pt = tok.next()
        wr_probe = CH.write_chain_params(raw, param, blob, use_inline_write=True)
        MC.reset_marker_buffer(raw, marker, total_bytes=64, dcache_maint=False)
        # marker reset only clears 64 bytes; zero full 256 explicitly
        raw.dma_write(marker.ep_paddr, bytes(256))
        MC.reset_descriptor_telemetry_fast(raw, probe_db, probe_meta, verify=False, token=pt, dcache_maint=False)
        js = raw.raw_submit_descriptors_multi([(0, probe_db)], sync=False, timeout_ms=4000)
        RD.validate_job_result(js, expected_cores=[0], allow_running=True)
        jd = raw.wait_job(js.job_id, timeout_ms=4000)
        RD.validate_job_result(jd, expected_cores=[0], expected_status=0)
        mraw = raw.dma_read(marker.ep_paddr, 128)
        got_words = struct.unpack_from("<II", mraw, 64)
        probe_rep = {
            "write": wr_probe,
            "expected_words": [vals[0], vals[7]],
            "got_words": list(got_words),
            "got_hex": [hex(x) for x in got_words],
            "match": [got_words[0] == (vals[0] & 0xFFFFFFFF), got_words[1] == (vals[7] & 0xFFFFFFFF)],
        }
        # Second probe: write different values with dma_write only (no dcache_maint), then scalar-read again.
        vals_b = list(vals)
        vals_b[0] = vals[3]
        vals_b[7] = vals[4]
        blob_b = struct.pack("<8I", *[v & 0xFFFFFFFF for v in vals_b])
        tb0 = time.monotonic()
        raw.dma_write(param.ep_paddr, blob_b)
        dma_write_ms = (time.monotonic() - tb0) * 1000.0
        raw.dma_write(marker.ep_paddr, bytes(256))
        pt2 = tok.next()
        MC.reset_descriptor_telemetry_fast(raw, probe_db, probe_meta, verify=False, token=pt2, dcache_maint=False)
        js = raw.raw_submit_descriptors_multi([(0, probe_db)], sync=False, timeout_ms=4000)
        RD.validate_job_result(js, expected_cores=[0], allow_running=True)
        jd = raw.wait_job(js.job_id, timeout_ms=4000)
        RD.validate_job_result(jd, expected_cores=[0], expected_status=0)
        mraw2 = raw.dma_read(marker.ep_paddr, 128)
        got2 = struct.unpack_from("<II", mraw2, 64)
        probe_rep["dma_write_only_probe"] = {
            "expected_words": [vals_b[0] & 0xFFFFFFFF, vals_b[7] & 0xFFFFFFFF],
            "got_words": list(got2), "got_hex": [hex(x) for x in got2],
            "match": [got2[0] == (vals_b[0] & 0xFFFFFFFF), got2[1] == (vals_b[7] & 0xFFFFFFFF)],
            "host_dma_write_ms": round(dma_write_ms, 4),
        }
        # Restore blob A and time 10 dma_write vs 10 inline_write calls.
        raw.dma_write(param.ep_paddr, blob)
        t0 = time.monotonic()
        for _ in range(10): raw.dma_write(param.ep_paddr, blob)
        probe_rep["dma_write10_ms"] = round((time.monotonic() - t0) * 1000.0, 4)
        t0 = time.monotonic()
        for _ in range(10): raw.inline_write(param, blob)
        probe_rep["inline_write10_ms"] = round((time.monotonic() - t0) * 1000.0, 4)
        recs = {"scalar_probe": probe_rep}
        for nm, db in desc_bufs.items():
            t = tok.next()
            def before():
                if nm.startswith("generic"):
                    wr = CH.write_chain_params(raw, param, blob, use_inline_write=True)
                MC.reset_marker_buffer(raw, marker, total_bytes=64, dcache_maint=False)
            hdr = run_one(db, metas[nm], t, extra_before=before)
            rb0 = raw.dma_read(scratch_bufs["F"].ep_paddr, 8 * HIDDEN * 2)
            rb1 = raw.dma_read(f1.ep_paddr, 8 * HIDDEN * 2)
            a0 = ME.unpack_compact16(rb0, 8, HIDDEN)
            a1 = ME.unpack_compact16(rb1, 8, HIDDEN)
            rec = {"header": hdr, "f0_nonfinite": int(np.count_nonzero(~np.isfinite(a0))),
                   "f1_nonfinite": int(np.count_nonzero(~np.isfinite(a1))),
                   "f0_finite_sample": [float(v) for v in a0[0, :4]],
                   "f1_finite_sample": [float(v) for v in a1[0, :4]]}
            for e, arr in ((0, a0), (1, a1)):
                ref = single_outs[e]
                diff = np.abs(arr[:2].astype(np.float64) - ref[:2].astype(np.float64))
                rec[f"e{e}_max_abs_vs_single"] = float(diff.max()) if diff.size else None
                rec[f"e{e}_exact_vs_single"] = bool(np.array_equal(arr[:2], ref[:2]))
            if nm in ("abs_with_markers", "generic_with_markers"):
                mrecs, mblob = MC.read_marker_records(raw, marker, count=2)
                rec["marker_records"] = mrecs
            recs[nm] = rec
        result["variants"] = recs
        result["param_values_hex"] = [hex(v) for v in vals]
        result["single_f0_nonfinite"] = {str(e): int(np.count_nonzero(~np.isfinite(single_outs[e][:2]))) for e in (0, 1)}
        result["err_event_hex"] = raw.read_err_event().hex()
        # free allocations
        for c in range(4):
            for b in reversed(allocs.get(c, [])): raw.free(b.ep_paddr)
        allocs = {}
        p = raw.ping(); ua = {c: int(p["dram_banks"][c]["used_bytes"]) for c in range(4)}
        result["leak_bytes_banks"] = {str(c): ua[c] - used0[c] for c in range(4)}
        result["leak_ok"] = all(v == 0 for v in result["leak_bytes_banks"].values())
        result["ok"] = bool(result["leak_ok"] and result["err_event_hex"] == "00" * 32)
    except BaseException as exc:
        result["exception"] = {"type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc()}
        result["ok"] = False
        if raw is not None:
            try:
                for c in range(4):
                    for b in reversed(allocs.get(c, [])): raw.free(b.ep_paddr)
            except Exception as e2: result["cleanup_exception"] = str(e2)
    finally:
        if raw is not None:
            try: raw.close()
            except BaseException as exc: result["close_exception"] = str(exc)
        ha = _health(out, "after"); result["health_after"] = ha
        if not ha.get("exact_match") or ha.get("fnv1a64_hex") != ORACLE:
            result["ok"] = False; result["failure_class"] = "health_after"
    _write_json(out / "result.json", result)
    print(json.dumps(result, indent=2)[:12000])
    return 0 if result["ok"] else 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--purpose", required=True)
    a = ap.parse_args()
    lock = Path("/tmp/rk1828-device.lock").read_text(errors="replace") if Path("/tmp/rk1828-device.lock").exists() else ""
    if f"purpose={a.purpose}" not in lock:
        print(json.dumps({"ok": False, "failure": "device_lock", "lock": lock})); return 75
    return run(a.out_dir.resolve())


if __name__ == "__main__":
    raise SystemExit(main())
