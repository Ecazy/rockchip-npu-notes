#!/usr/bin/env python3
"""Raw parameter + V cache/bucket/chain probe for W4A16.

Runs:
  1) generic parameterized single descriptors for M4 and M8, for group32 and
     group128, changing expert/x_row through the parameter table (padded rows too).
  2) parameterized chain2 descriptors for all four M pairs (M4M4, M4M8, M8M4,
     M8M8), both group32 and group128, with two independent per-stage markers and
     parameter reuse (expert swap without recompiling).
Inputs are the archived real Layer1 expert0 T8 window and a deterministic second
input; weights are real Layer1 experts 0 and 1.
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

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"
HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import rk1828_moe_baseline as MB  # noqa: E402
import rk1828_moe_completion as MC  # noqa: E402
import rk1828_moe_expert as ME  # noqa: E402
import rk1828_moe_full as MF  # noqa: E402
import rk1828_moe_reference as MR  # noqa: E402
import rk1828_raw_device as RD  # noqa: E402
import rk1828_raw_verify_gates as RVG  # noqa: E402
import rk1828_w4a16 as W4  # noqa: E402
import rk1828_w4a16_param as W4P  # noqa: E402

DEVICE = "/dev/pcie-rkep-0000:02:00.0"
ORACLE = RVG.EXPECTED_MOBILENET_FNV1A64
ROOT1 = WORKSPACE / "results/2026-12-20-moe-layer1-validation"
M8, HIDDEN, INTER = 8, 2048, 512
ATOL, RTOL = 0.01, 0.002
CHAIN_SHAPES = ((4, 4), (4, 8), (8, 4), (8, 8))


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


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


def _decode_ping(ping: dict) -> dict:
    return {str(b): {"total_bytes": int(ping["dram_banks"][b]["total_bytes"]) >> 32,
                     "used_bytes": int(ping["dram_banks"][b]["used_bytes"]) >> 32}
            for b in range(8)}


def _ref(x: np.ndarray, deq: dict) -> np.ndarray:
    rr = MR.routed_expert_forward(x.astype(np.float32), deq["Wg"], deq["Wu"], deq["Wd"])
    return rr["F"].astype(np.float32)


def run(out: Path, device: str = DEVICE, timeout_ms: int = 4000) -> int:
    out.mkdir(parents=True, exist_ok=True)
    result = {"schema": "rk1828-w4a16-chain-bucket-v1", "out_dir": str(out),
              "ok": False, "device": device}
    raw = None; live = []; used0 = None
    try:
        hb = _health(out, "before"); result["health_before"] = hb
        if not hb.get("exact_match") or hb.get("fnv1a64_hex") != ORACLE:
            result["failure_class"] = "health_before"; return 4
        # Real Layer1 experts 0 and 1; deterministic second input.
        expert_fp16 = {}
        for e in (0, 1):
            wg, wu, wd = MF._load_expert_weight_fp16(ROOT1, e, layer=1)
            expert_fp16[e] = {"Wg": np.ascontiguousarray(wg, dtype=np.float32),
                              "Wu": np.ascontiguousarray(wu, dtype=np.float32),
                              "Wd": np.ascontiguousarray(wd, dtype=np.float32)}
        payloads = {}; deqs = {}; pack_info = {}
        for group in (32, 128):
            for e in (0, 1):
                payloads[(group, e)] = {}; deqs[(group, e)] = {}; pack_info[(group, e)] = {}
                for name, shape in (("Wg", (HIDDEN, INTER)), ("Wu", (HIDDEN, INTER)),
                                    ("Wd", (INTER, HIDDEN))):
                    p, info = W4.pack_w4a16(expert_fp16[e][name], group, include_zero_points=True)
                    dec = W4.unpack_w4a16(p, shape[0], shape[1], group)
                    payloads[(group, e)][name] = p
                    deqs[(group, e)][name] = dec["W"].astype(np.float32)
                    pack_info[(group, e)][name] = info
                    (out / f"payload_g{group}_e{e}_{name}.bin").write_bytes(p)
        xA = np.ascontiguousarray(
            np.load(ROOT1 / "p1_validation/single_expert/expert0_T8_input.npy"), dtype=np.float16)
        rs = np.random.RandomState(20261221)
        xB = rs.normal(0.0, 0.05, (M8, HIDDEN)).astype(np.float32).astype(np.float16)
        result["inputs"] = {
            "A_sha256": _sha(np.ascontiguousarray(xA, dtype="<f2").tobytes()),
            "B_sha256": _sha(np.ascontiguousarray(xB, dtype="<f2").tobytes()),
        }
        # CPU references for padded valid-row patterns.
        refs = {}
        for group in (32, 128):
            refs[group] = {}
            for e, k in ((0, 3), (0, 4), (0, 6), (0, 8), (1, 3), (1, 4), (1, 5), (1, 8)):
                refs[group][(e, k, "A")] = _ref(xA[:k], deqs[(group, e)])
                refs[group][(e, k, "B")] = _ref(xB[:k], deqs[(group, e)])

        raw = RD.RawNpuDevice(dev_path=device, diagnostic_dir=out, phase_prefix="w4_chain_bucket")
        raw.open(); ping0 = raw.ping(); result["raw_ping_before"] = ping0
        result["bank_stats_before"] = _decode_ping(ping0)
        if ping0.get("service_magic_hex") != "0x52415732":
            raise RuntimeError("unexpected RAW magic")
        if raw.read_err_event() != b"\x00" * 32:
            raise RuntimeError("non-zero err_event before probe")
        used0 = {b: int(ping0["dram_banks"][b]["used_bytes"]) >> 32 for b in range(8)}
        intervals = []

        def alloc(size: int, *, zero: bool = True, name: str = ""):
            b = raw.alloc_dram(size, bank_id=0, align=256, zero=zero, track=False)
            if int(b.bank_id) != 0:
                raise RuntimeError(f"bank mismatch {name}: {b.bank_id}")
            local = int(b.local_addr)
            for other, lo, hi in intervals:
                if not (local + int(size) <= lo or hi <= local):
                    raise RuntimeError(f"overlap {name} with {other}")
            intervals.append((name, local, local + int(size)))
            live.append(b); return b

        scratch = {}
        for name, size in (("x_row", 32768), ("xnative", 32768), ("S", 8192),
                           ("Z", 8192), ("F", 32768)):
            scratch[name] = alloc(size, zero=(name in ("S", "Z", "F")), name=f"scratch_{name}")
        chain = {
            "x0": alloc(32768, zero=True, name="chain_x0"),
            "x1": alloc(32768, zero=True, name="chain_x1"),
            "F1": alloc(32768, zero=True, name="chain_F1"),
            "marker": alloc(256, zero=True, name="chain_marker"),
            "param": alloc(256, zero=True, name="chain_param"),
        }
        scratch_local = {k: int(v.local_addr) for k, v in scratch.items()}
        base_scratch = dict(scratch_local)
        # Weight buffers per (group, expert, matrix).
        wbufs = {}
        for group in (32, 128):
            for e in (0, 1):
                wbufs[(group, e)] = {}
                for name in ("Wg", "Wu", "Wd"):
                    blob = payloads[(group, e)][name]
                    b = alloc(len(blob), zero=False, name=f"w_g{group}_e{e}_{name}")
                    raw.dma_write(b.ep_paddr, blob)
                    if raw.dma_read(b.ep_paddr, len(blob)) != blob:
                        raise RuntimeError(f"weight readback mismatch g{group} e{e} {name}")
                    wbufs[(group, e)][name] = b

        def addrs_for(group: int, e: int) -> dict[str, int]:
            return {n: int(b.local_addr) for n, b in wbufs[(group, e)].items()}

        # Compile parameterized single descriptors (M4/M8) and chain descriptors (all 4 shapes)
        singles = {}; chains = {}
        for group in (32, 128):
            singles[group] = {}
            for M in (4, 8):
                params_local = int(chain["param"].local_addr)
                t0 = time.monotonic()
                img, meta = W4P.compile_w4_single_descriptor(
                    base_scratch, f_local=scratch_local["F"], param_table_local=params_local,
                    M=M, group=group)
                compile_ms = (time.monotonic() - t0) * 1000.0
                db = alloc(((len(img) + 255) // 256) * 256, zero=True, name=f"single_g{group}_M{M}_desc")
                audit = W4.branch_tail_audit(img, int(db.local_addr), tail_bytes=20)
                if not audit["ok"] or not MB._m4_branch_audit_ok(img, int(db.local_addr)):
                    raise RuntimeError(f"single branch audit failed g{group} M{M}: {audit}")
                raw.dma_write(db.ep_paddr, img)
                raw.backend.dcache_maint(db.ep_paddr, len(img), 2)
                if raw.dma_read(db.ep_paddr, len(img)) != img:
                    raise RuntimeError(f"single descriptor readback mismatch g{group} M{M}")
                (out / f"descriptor_single_g{group}_M{M}.bin").write_bytes(img)
                singles[group][M] = {
                    "buf": db, "meta": meta, "sha256": _sha(img), "bytes": len(img),
                    "local": hex(int(db.local_addr)), "compile_ms": round(compile_ms, 4),
                    "branch_tail_audit": audit,
                }
            chains[group] = {}
            for M0, M1 in CHAIN_SHAPES:
                t0 = time.monotonic()
                img, meta = W4P.compile_w4_chain_descriptor(
                    base_scratch, f0_local=scratch_local["F"],
                    f1_local=int(chain["F1"].local_addr),
                    marker_local=int(chain["marker"].local_addr),
                    param_table_local=int(chain["param"].local_addr),
                    M0=M0, M1=M1, group=group)
                compile_ms = (time.monotonic() - t0) * 1000.0
                db = alloc(((len(img) + 255) // 256) * 256, zero=True,
                           name=f"chain_g{group}_M{M0}{M1}_desc")
                audit = W4.branch_tail_audit(img, int(db.local_addr), tail_bytes=20)
                if not audit["ok"] or not MB._m4_branch_audit_ok(img, int(db.local_addr)):
                    raise RuntimeError(f"chain branch audit failed g{group} M{M0}{M1}: {audit}")
                raw.dma_write(db.ep_paddr, img)
                raw.backend.dcache_maint(db.ep_paddr, len(img), 2)
                if raw.dma_read(db.ep_paddr, len(img)) != img:
                    raise RuntimeError(f"chain descriptor readback mismatch g{group} M{M0}{M1}")
                (out / f"descriptor_chain_g{group}_M{M0}{M1}.bin").write_bytes(img)
                chains[group][(M0, M1)] = {
                    "buf": db, "meta": meta, "sha256": _sha(img), "bytes": len(img),
                    "local": hex(int(db.local_addr)), "compile_ms": round(compile_ms, 4),
                    "branch_tail_audit": audit,
                }
        result["descriptors"] = {
            "single": {str(g): {str(M): {k: v for k, v in d.items() if k != "buf"}
                                for M, d in sm.items()} for g, sm in singles.items()},
            "chain": {str(g): {f"M{a}M{b}": {k: v for k, v in d.items() if k != "buf"}
                               for (a, b), d in cm.items()} for g, cm in chains.items()},
        }
        result["setup"] = {
            "param_local": hex(int(chain["param"].local_addr)),
            "marker_local": hex(int(chain["marker"].local_addr)),
            "F1_local": hex(int(chain["F1"].local_addr)),
            "scratch": {k: hex(v) for k, v in scratch_local.items()},
            "weight_addrs": {f"g{g}_e{e}": {n: hex(v) for n, v in addrs_for(g, e).items()}
                             for g in (32, 128) for e in (0, 1)},
        }

        def upload_rows(buf, rows: np.ndarray, M: int):
            k = int(rows.shape[0])
            raw.dma_write(buf.ep_paddr, np.ascontiguousarray(rows, dtype="<f2").tobytes())
            if k < M:
                raw.dma_write(buf.ep_paddr, bytes((M - k) * HIDDEN * 2), offset=k * HIDDEN * 2)

        def run_single(group: int, M: int, e: int, x: np.ndarray, tag: str,
                       input_tag: str = "A") -> dict:
            k = int(x.shape[0])
            upload_rows(scratch["x_row"], x, M)
            vals, blob = W4P.pack_w4_single_params(addrs_for(group, e), scratch_local["x_row"])
            W4P.write_param_table(raw, chain["param"], blob)
            desc = singles[group][M]
            reset = MC.reset_descriptor_telemetry(raw, desc["buf"], desc["meta"], verify=True)
            t0 = time.monotonic()
            jr_s = raw.raw_submit_descriptors_multi([(0, desc["buf"])], sync=False,
                                                    timeout_ms=timeout_ms)
            RD.validate_job_result(jr_s, expected_cores=[0], allow_running=True)
            jr_d = raw.wait_job(jr_s.job_id, timeout_ms=timeout_ms)
            RD.validate_job_result(jr_d, expected_cores=[0], expected_status=0)
            wall_ms = (time.monotonic() - t0) * 1000.0
            hdr, _ = MC.read_descriptor_header_dma(raw, desc["buf"])
            val = MC.validate_completion_header(hdr, expected_core=0, meta=desc["meta"])
            err = raw.read_err_event().hex()
            raw_bytes = raw.dma_read(scratch["F"].ep_paddr, M * HIDDEN * 2)
            (out / f"single_{tag}_F_raw.bin").write_bytes(raw_bytes)
            arr = ME.unpack_compact16(raw_bytes, M, HIDDEN).astype(np.float32)
            ref = refs[group][(e, k, input_tag)]
            cmp = MR.compare_tensors(arr[:k], ref, ATOL, RTOL)
            rec = {
                "tag": tag, "group": group, "M": M, "expert": e, "valid_rows": k,
                "descriptor_M": M, "descriptor_sha256": desc["sha256"],
                "param_values": vals, "param_write": {"bytes": len(blob), "sha256": _sha(blob)},
                "reset_verified": bool(reset["reset_verified"]),
                "descriptor_completion_ok": bool(val["ok"]), "descriptor_header": hdr,
                "wall_ms": round(wall_ms, 4), "card_elapsed_us": float(jr_d.card_elapsed_us),
                "err_event_hex": err, "raw_sha256": _sha(raw_bytes),
                "max_abs_vs_ref": float(cmp["max_abs_error"]),
                "max_tolerance_ratio_vs_ref": float(cmp["max_tolerance_ratio"]),
                "exceeds_count": int(cmp["exceeds_count"]), "finite": bool(np.isfinite(arr).all()),
            }
            rec["ok"] = bool(cmp["ok"] and rec["descriptor_completion_ok"]
                             and rec["reset_verified"] and err == "00" * 32 and rec["finite"])
            return rec

        single_records = []
        for group in (32, 128):
            cases = [
                ("single_g%d_M4_e0_k4" % group, 4, 0, xA[:4]),
                ("single_g%d_M8_e0_k8" % group, 8, 0, xA[:8]),
                ("single_g%d_M4_e1_k3_pad" % group, 4, 1, xA[:3]),
                ("single_g%d_M8_e1_k5_pad" % group, 8, 1, xA[:5]),
            ]
            for tag, M, e, x in cases:
                rec = run_single(group, M, e, x, tag, "A")
                single_records.append(rec)
                print(f"[w4-chain] {tag}: ok={rec['ok']} M={M} e={e} k={rec['valid_rows']} "
                      f"max_abs={rec['max_abs_vs_ref']:.3g} ratio={rec['max_tolerance_ratio_vs_ref']:.3g}",
                      flush=True)
        result["single_records"] = single_records
        result["single_ok"] = bool(all(r["ok"] for r in single_records))
        # Determinism for one single case.
        d1 = run_single(32, 8, 0, xA[:8], "single_g32_M8_e0_k8_repeat", "A")
        result["single_determinism_repeat_sha_equal"] = bool(
            d1["raw_sha256"] == single_records[1]["raw_sha256"])
        result["single_determinism_repeat_ok"] = bool(d1["ok"])

        token_source = MC.SubmissionTokenSource()

        def run_chain(group: int, M0: int, M1: int, ea: int, xa: np.ndarray,
                      eb: int, xb: np.ndarray, tag: str,
                      input_tag_a: str = "A", input_tag_b: str = "B") -> dict:
            ka, kb = int(xa.shape[0]), int(xb.shape[0])
            upload_rows(chain["x0"], xa, M0)
            upload_rows(chain["x1"], xb, M1)
            vals, blob = W4P.pack_w4_chain_params(
                addrs_for(group, ea), addrs_for(group, eb),
                int(chain["x0"].local_addr), int(chain["x1"].local_addr))
            W4P.write_param_table(raw, chain["param"], blob)
            desc = chains[group][(M0, M1)]
            tok = token_source.next()
            marker_reset = MC.reset_marker_buffer(raw, chain["marker"], total_bytes=64,
                                                  dcache_maint=False)
            MC.reset_descriptor_telemetry_fast(raw, desc["buf"], desc["meta"], verify=False,
                                               token=tok, dcache_maint=False)
            t0 = time.monotonic()
            jr_s = raw.raw_submit_descriptors_multi([(0, desc["buf"])], sync=False,
                                                    timeout_ms=timeout_ms)
            RD.validate_job_result(jr_s, expected_cores=[0], allow_running=True)
            jr_d = raw.wait_job(jr_s.job_id, timeout_ms=timeout_ms)
            RD.validate_job_result(jr_d, expected_cores=[0], expected_status=0)
            wall_ms = (time.monotonic() - t0) * 1000.0
            hdr, _ = MC.read_descriptor_header_dma(raw, desc["buf"])
            val = MC.validate_completion_header(hdr, expected_core=0, meta=desc["meta"],
                                                expected_token=tok)
            mrecs, mblob = MC.read_marker_records(raw, chain["marker"], count=2)
            exp = desc["meta"]["marker_expected"]
            mvs = [MC.validate_marker_record(
                mrecs[i], expected_core=0, expected_token=tok,
                expected_completed_ops=int(exp[i]["completed_ops"]),
                expected_polls_done=int(exp[i]["polls_done"])) for i in range(2)]
            err = raw.read_err_event().hex()
            rb0 = raw.dma_read(scratch["F"].ep_paddr, M0 * HIDDEN * 2)
            rb1 = raw.dma_read(chain["F1"].ep_paddr, M1 * HIDDEN * 2)
            (out / f"chain_{tag}_F0_raw.bin").write_bytes(rb0)
            (out / f"chain_{tag}_F1_raw.bin").write_bytes(rb1)
            (out / f"chain_{tag}_marker.bin").write_bytes(mblob)
            a0 = ME.unpack_compact16(rb0, M0, HIDDEN).astype(np.float32)
            a1 = ME.unpack_compact16(rb1, M1, HIDDEN).astype(np.float32)
            ref0 = refs[group][(ea, ka, input_tag_a)]
            ref1 = refs[group][(eb, kb, input_tag_b)]
            c0 = MR.compare_tensors(a0[:ka], ref0, ATOL, RTOL)
            c1 = MR.compare_tensors(a1[:kb], ref1, ATOL, RTOL)
            rec = {
                "tag": tag, "group": group, "M_pair": [M0, M1],
                "stage_a": {"expert": ea, "valid_rows": ka, "input_tag": input_tag_a},
                "stage_b": {"expert": eb, "valid_rows": kb, "input_tag": input_tag_b},
                "descriptor_sha256": desc["sha256"], "descriptor_bytes": desc["bytes"],
                "param_values": vals, "param_write": {"bytes": len(blob), "sha256": _sha(blob)},
                "submission_token": tok, "marker_reset": marker_reset,
                "descriptor_completion_ok": bool(val["ok"]), "descriptor_header": hdr,
                "marker_records": mrecs, "marker_validations": mvs,
                "marker_all_ok": bool(all(mv["ok"] for mv in mvs)),
                "job": {"job_id": int(jr_s.job_id), "card_elapsed_us": float(jr_d.card_elapsed_us),
                        "wall_ms": round(wall_ms, 4)},
                "err_event_hex": err,
                "F0_raw_sha256": _sha(rb0), "F1_raw_sha256": _sha(rb1),
                "stage_a_max_abs": float(c0["max_abs_error"]),
                "stage_a_max_ratio": float(c0["max_tolerance_ratio"]),
                "stage_b_max_abs": float(c1["max_abs_error"]),
                "stage_b_max_ratio": float(c1["max_tolerance_ratio"]),
                "stage_a_exceeds": int(c0["exceeds_count"]),
                "stage_b_exceeds": int(c1["exceeds_count"]),
                "finite": bool(np.isfinite(a0).all() and np.isfinite(a1).all()),
            }
            rec["ok"] = bool(c0["ok"] and c1["ok"] and rec["descriptor_completion_ok"]
                             and rec["marker_all_ok"] and err == "00" * 32 and rec["finite"])
            return rec

        chain_records = []
        for group in (32, 128):
            for M0, M1 in CHAIN_SHAPES:
                ka = 4 if M0 == 4 else 6
                kb = 4 if M1 == 4 else 8
                # For M0=4 use expert0/xA; M1=4 expert1/xA on rows 4..; simpler use xA/xB per group.
                tag = f"chain_g{group}_M{M0}M{M1}"
                rec = run_chain(group, M0, M1, 0, xA[:ka], 1, xB[:kb], tag, "A", "B")
                chain_records.append(rec)
                print(f"[w4-chain] {tag}: ok={rec['ok']} markers={rec['marker_all_ok']} "
                      f"A_ratio={rec['stage_a_max_ratio']:.3g} B_ratio={rec['stage_b_max_ratio']:.3g} "
                      f"card={rec['job']['card_elapsed_us']}us", flush=True)
            # Parameter reuse: same chain descriptor, swap experts/inputs on (4,8).
            tag = f"chain_g{group}_M4M8_reparam_swap"
            rec = run_chain(group, 4, 8, 1, xB[:4], 0, xA[:8], tag, "B", "A")
            chain_records.append(rec)
            print(f"[w4-chain] {tag}: ok={rec['ok']} markers={rec['marker_all_ok']} "
                  f"A_ratio={rec['stage_a_max_ratio']:.3g} B_ratio={rec['stage_b_max_ratio']:.3g}",
                  flush=True)
        result["chain_records"] = chain_records
        result["chain_ok"] = bool(all(r["ok"] for r in chain_records))
        # Determinism: replay first chain shape with same params/token and compare raw hashes.
        d = run_chain(32, 4, 4, 0, xA[:4], 1, xB[:4], "chain_g32_M4M4_repeat", "A", "B")
        result["chain_repeat_sha_equal"] = bool(
            d["F0_raw_sha256"] == chain_records[0]["F0_raw_sha256"]
            and d["F1_raw_sha256"] == chain_records[0]["F1_raw_sha256"])
        result["chain_repeat_ok"] = bool(d["ok"])
        result["ok"] = bool(result["single_ok"] and result["chain_ok"]
                            and result["single_determinism_repeat_ok"]
                            and result["single_determinism_repeat_sha_equal"]
                            and result["chain_repeat_ok"] and result["chain_repeat_sha_equal"])
        if not result["ok"]:
            result["failure_class"] = "verification"
    except BaseException as exc:
        result["exception"] = {"type": type(exc).__name__, "message": str(exc),
                               "traceback": traceback.format_exc()}
        result["failure_class"] = result.get("failure_class") or "exception"
        result["ok"] = False
    finally:
        if raw is not None:
            free_errors = []
            for b in reversed(live):
                try:
                    raw.free(int(b.ep_paddr))
                except BaseException as exc:
                    free_errors.append(f"{hex(int(b.ep_paddr))}: {type(exc).__name__}: {exc}")
            live.clear(); result["free_errors"] = free_errors
            try:
                p = raw.ping(); result["raw_ping_after"] = p
                result["bank_stats_after_free"] = _decode_ping(p)
                if used0 is not None:
                    result["leak_bytes_banks_decoded"] = {
                        str(b): (int(p["dram_banks"][b]["used_bytes"]) >> 32) - used0[b]
                        for b in range(8)}
                    result["leak_ok"] = all(v == 0 for v in result["leak_bytes_banks_decoded"].values())
                result["err_event_hex_after"] = raw.read_err_event().hex()
                result["err_event_zero"] = result["err_event_hex_after"] == "00" * 32
            except BaseException as exc:
                result["ping_after_error"] = str(exc); result["leak_ok"] = False; result["err_event_zero"] = False
            try:
                raw.close()
            except BaseException as exc:
                result["close_exception"] = str(exc)
        try:
            ha = _health(out, "after"); result["health_after"] = ha
            if not ha.get("exact_match") or ha.get("fnv1a64_hex") != ORACLE:
                result["ok"] = False; result["failure_class"] = result.get("failure_class") or "health_after"
        except BaseException as exc:
            result["health_after_error"] = str(exc); result["ok"] = False
            result["failure_class"] = result.get("failure_class") or "health_after"
        if isinstance(result.get("health_before"), dict) and isinstance(result.get("health_after"), dict):
            pre = result["health_before"].get("wall_monotonic_ms") or 0.0
            post = result["health_after"].get("wall_monotonic_ms") or 0.0
            result["health_timing"] = {"pre_ms": pre, "post_ms": post,
                                       "ratio_post_over_pre": post / pre if pre else None}
            if pre and post >= 2.0 * pre:
                result["ok"] = False; result["failure_class"] = result.get("failure_class") or "health_degradation"
        if result.get("leak_ok") is False or result.get("err_event_zero") is False or result.get("free_errors"):
            result["ok"] = False; result["failure_class"] = result.get("failure_class") or "cleanup"
    result["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    _write_json(out / "result.json", result)
    print(json.dumps({
        "ok": result.get("ok"), "failure_class": result.get("failure_class"),
        "single_ok": result.get("single_ok"), "chain_ok": result.get("chain_ok"),
        "single_determinism": result.get("single_determinism_repeat_ok"),
        "chain_determinism": result.get("chain_repeat_ok"),
        "leak_ok": result.get("leak_ok"), "err_event_zero": result.get("err_event_zero"),
        "health": result.get("health_timing"),
    }, indent=2))
    return 0 if result.get("ok") else 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--device", default=DEVICE)
    ap.add_argument("--purpose", default="MOE-W4A16 chain/bucket")
    a = ap.parse_args()
    lock = Path("/tmp/rk1828-device.lock").read_text(errors="replace") if Path("/tmp/rk1828-device.lock").exists() else ""
    if f"purpose={a.purpose}" not in lock:
        print(json.dumps({"ok": False, "failure": "device_lock", "lock": lock})); return 75
    return run(a.out_dir.resolve(), a.device)


if __name__ == "__main__":
    raise SystemExit(main())
