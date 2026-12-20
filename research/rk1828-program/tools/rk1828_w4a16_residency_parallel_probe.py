#!/usr/bin/env python3
"""W4A16 g32 real three-layer 768-expert residency + 4-core expert parallelism probe.

Part A (multi-layer residency):
  * Load all 768 real routed experts (Layer 0/1/2, 256 each) W4A16 group32 payloads
    (3 matrices: Wg/Wu/Wd = 1,818,624 B/expert) from the prepared cache.
  * Allocate one 3-matrix block per expert across 8 device banks (96 experts/bank;
    bank = (layer*256 + expert) % 8), DMA upload, and read back every byte to prove
    in-device integrity against the offline payload SHA256.
  * Layer-1 experts 0..3 therefore reside in banks 0..3, directly usable by cores 0..3.

Part B (4-core low-precision expert parallelism):
  * For cores 0..3, allocate scratch + compile a W4A16 full-FFN descriptor using the
    resident Layer-1 expert c weight block in bank c.
  * Validate each core's S/Z/F output against independent CPU references on its exact
    dequantized weights (real archived T8 input), for single-core and 4-core jobs.
  * Measure per-core single vs simultaneous 4-core card/host latency and determinism.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import sys
import time
import traceback
from collections import OrderedDict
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
import rk1828_moe_reference as MR  # noqa: E402
import rk1828_raw_device as RD  # noqa: E402
import rk1828_raw_verify_gates as RVG  # noqa: E402
import rk1828_w4a16 as W4  # noqa: E402

DEVICE = "/dev/pcie-rkep-0000:02:00.0"
ORACLE = RVG.EXPECTED_MOBILENET_FNV1A64
ROOT1 = WORKSPACE / "results/2026-12-20-moe-layer1-validation"
CACHE_DIR = Path("/tmp/opencode/w4_residency_cache")
M, HIDDEN, INTER = 8, 2048, 512
GROUP = 32
HEAP_END = 0x28000000
S_ATOL, S_RTOL = 0.005, 0.002
Z_ATOL, Z_RTOL = 0.005, 0.002
F_ATOL, F_RTOL = 0.01, 0.002
MATRIX_ORDER = ("Wg", "Wu", "Wd")


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def _health(out: Path, stage: str, device: str = DEVICE) -> dict:
    t0 = time.monotonic()
    rep = dict(RVG.run_mobilenet_coexistence_oracle(dev_path=device, live=True))
    rep["wall_monotonic_ms"] = round((time.monotonic() - t0) * 1000.0, 3)
    _write_json(out / f"health_{stage}.json", rep)
    return rep


def _decode_ping(ping: dict) -> dict:
    return {str(b): {"total_bytes": int(ping["dram_banks"][b]["total_bytes"]) >> 32,
                     "used_bytes": int(ping["dram_banks"][b]["used_bytes"]) >> 32}
            for b in range(8)}


def _stats(vals: list[float]) -> dict:
    a = np.asarray(vals, dtype=np.float64)
    s = np.sort(a)
    return {"n": int(a.size), "min": float(s[0]), "p50": float(np.median(s)),
            "mean": float(np.mean(a)), "max": float(s[-1])}


def _read_block(fh, entry: dict) -> bytes:
    fh.seek(int(entry["block_offset"]))
    blob = fh.read(int(entry["block_bytes"]))
    if len(blob) != int(entry["block_bytes"]):
        raise RuntimeError(f"short cache block {entry['layer']}/{entry['expert']}")
    if _sha(blob) != entry["block_sha256"]:
        raise RuntimeError(f"cache block hash mismatch {entry['layer']}/{entry['expert']}")
    return blob


def run(out: Path, cache_dir: Path = CACHE_DIR, device: str = DEVICE,
        timeout_ms: int = 5000, trials: int = 10, warmups: int = 2) -> int:
    out.mkdir(parents=True, exist_ok=True)
    result = {
        "schema": "rk1828-w4a16-residency-parallel-v1",
        "out_dir": str(out), "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "ok": False, "device": device, "cache_dir": str(cache_dir),
        "M": M, "K": HIDDEN, "N": INTER, "group": GROUP,
        "trials": int(trials), "warmups": int(warmups),
        "budgets": {"S": [S_ATOL, S_RTOL], "Z": [Z_ATOL, Z_RTOL], "F": [F_ATOL, F_RTOL]},
    }
    raw = None
    live: list = []
    used0 = None
    try:
        hb = _health(out, "before", device)
        result["health_before"] = hb
        if not hb.get("exact_match") or hb.get("fnv1a64_hex") != ORACLE:
            result["failure_class"] = "health_before"
            return 4
        manifest = json.loads((cache_dir / "manifest.json").read_text(encoding="utf-8"))
        entries = manifest["entries"]
        by_key = {(int(e["layer"]), int(e["expert"])): e for e in entries}
        if manifest.get("schema") != "rk1828-w4a16-residency-cache-v1":
            raise RuntimeError("bad cache manifest schema")
        if len(entries) != 768 or manifest.get("layers") != [0, 1, 2] or \
                manifest.get("experts_per_layer") != 256 or manifest.get("group") != GROUP:
            raise RuntimeError("cache manifest does not contain 3x256 real experts")
        result["cache"] = {
            "file_sha256": manifest["file_sha256"],
            "total_bytes": manifest["total_bytes"],
            "entries": len(entries),
            "block_bytes": manifest["block_bytes"],
            "created_at": manifest.get("created_at"),
            "prep_elapsed_s": manifest.get("elapsed_s"),
            "source_roots": manifest.get("source_roots"),
        }
        weights_path = Path(manifest["weights_file"])
        if weights_path.stat().st_size != int(manifest["total_bytes"]):
            raise RuntimeError("cache weights file size mismatch")
        x8 = np.ascontiguousarray(
            np.load(ROOT1 / "p1_validation/single_expert/expert0_T8_input.npy"), dtype=np.float16)
        if x8.shape != (M, HIDDEN):
            raise RuntimeError(f"bad input shape {x8.shape}")
        result["input"] = {"sha256": _sha(np.ascontiguousarray(x8, dtype="<f2").tobytes()),
                           "shape": list(x8.shape)}
        # Independent CPU references for Layer-1 experts 0..3 (core c uses expert c).
        refs = {}
        with weights_path.open("rb") as fh:
            for c in range(4):
                entry = by_key[(1, c)]
                blob = _read_block(fh, entry)
                deqs = {}
                for name, shape in (("Wg", (HIDDEN, INTER)), ("Wu", (HIDDEN, INTER)),
                                    ("Wd", (INTER, HIDDEN))):
                    off = int(entry["matrix_offsets"][name])
                    plen = int(entry["matrices"][name]["bytes"])
                    payload = blob[off:off + plen]
                    if _sha(payload) != entry["matrices"][name]["sha256"]:
                        raise RuntimeError(f"cache matrix hash mismatch L1 e{c} {name}")
                    deqs[name] = W4.unpack_w4a16(payload, shape[0], shape[1], GROUP)["W"]
                ref = MR.routed_expert_forward(x8.astype(np.float32),
                                               deqs["Wg"], deqs["Wu"], deqs["Wd"])
                refs[c] = {"S": MR.silu_fp32(ref["G"]), "Z": ref["Z"], "F": ref["F"]}
                for st in ("S", "Z", "F"):
                    np.save(out / f"ref_parallel_core{c}_{st}.npy",
                            np.ascontiguousarray(refs[c][st], dtype=np.float32))
        result["parallel_reference"] = {
            c: {"layer1_expert": c, "matrix_shas": by_key[(1, c)]["matrices"],
                "ref_shas": {st: _sha(np.ascontiguousarray(refs[c][st], dtype="<f4").tobytes())
                             for st in ("S", "Z", "F")}}
            for c in range(4)
        }

        raw = RD.RawNpuDevice(dev_path=device, diagnostic_dir=out, phase_prefix="w4_resid_par")
        raw.open()
        ping0 = raw.ping()
        result["raw_ping_before"] = ping0
        result["bank_stats_before"] = _decode_ping(ping0)
        if ping0.get("service_magic_hex") != "0x52415732":
            raise RuntimeError("unexpected RAW magic")
        if raw.read_err_event() != b"\x00" * 32:
            raise RuntimeError("non-zero err_event before probe")
        used0 = {b: int(ping0["dram_banks"][b]["used_bytes"]) >> 32 for b in range(8)}
        intervals: dict[int, list[tuple[str, int, int]]] = {b: [] for b in range(8)}
        allocated_bytes_by_bank = {b: 0 for b in range(8)}

        def alloc(size: int, bank: int, *, zero: bool = True, name: str = ""):
            b = raw.alloc_dram(size, bank_id=bank, align=256, zero=zero, track=False)
            if int(b.bank_id) != bank:
                raise RuntimeError(f"bank mismatch {name}: {b.bank_id} != {bank}")
            local = int(b.local_addr)
            if int(b.local_addr) != (int(b.ep_paddr) & 0x3FFFFFFF):
                raise RuntimeError(f"local address mismatch {name}")
            if local < 0 or local + int(size) > HEAP_END:
                raise RuntimeError(f"{name} outside heap window: {hex(local)}")
            for other, lo, hi in intervals[bank]:
                if not (local + int(size) <= lo or hi <= local):
                    raise RuntimeError(f"allocation overlap bank{bank} {name} with {other}")
            intervals[bank].append((name, local, local + int(size)))
            allocated_bytes_by_bank[bank] += int(size)
            live.append(b)
            return b

        # --- Part A: allocate + upload + read back 768 real 3-matrix blocks across 8 banks ---
        t_res0 = time.monotonic()
        blocks: dict[tuple[int, int], dict] = {}
        block_records = []
        verified_blocks = 0
        verified_bytes = 0
        matrices_verified = 0
        readback_mismatches = []
        blocks_by_bank = {b: 0 for b in range(8)}
        with weights_path.open("rb") as fh:
            for entry in entries:
                lay = int(entry["layer"]); e = int(entry["expert"]); bank = int(entry["bank"])
                if bank != (lay * 256 + e) % 8:
                    raise RuntimeError(f"bank mapping mismatch {lay}/{e}/{bank}")
                blob = _read_block(fh, entry)
                b = alloc(len(blob), bank, zero=False, name=f"w_L{lay}_e{e}")
                raw.dma_write(b.ep_paddr, blob)
                back = raw.dma_read(b.ep_paddr, len(blob))
                match = (back == blob)
                if match:
                    verified_blocks += 1
                    verified_bytes += len(blob)
                    matrices_verified += 3
                else:
                    readback_mismatches.append({"layer": lay, "expert": e, "bank": bank,
                                                "expected_sha": entry["block_sha256"],
                                                "actual_sha": _sha(back)})
                mat_addrs = {n: int(b.local_addr) + int(entry["matrix_offsets"][n])
                             for n in MATRIX_ORDER}
                blocks[(lay, e)] = {"buf": b, "base": int(b.local_addr), "bank": bank,
                                    "matrix_addrs": mat_addrs,
                                    "matrix_offsets": entry["matrix_offsets"],
                                    "block_sha256": entry["block_sha256"]}
                blocks_by_bank[bank] += 1
                block_records.append({
                    "layer": lay, "expert": e, "bank": bank,
                    "local_addr": hex(int(b.local_addr)), "ep_paddr": hex(int(b.ep_paddr)),
                    "block_bytes": len(blob), "block_sha256": entry["block_sha256"],
                    "readback_match": bool(match),
                    "matrix_offsets": entry["matrix_offsets"],
                    "matrix_shas": {n: entry["matrices"][n]["sha256"] for n in MATRIX_ORDER},
                })
                if (verified_blocks) % 128 == 0 and match:
                    print(f"[residency] verified {verified_blocks}/768 blocks elapsed={time.monotonic()-t_res0:.1f}s",
                          flush=True)
        _write_json(out / "residency_blocks.json", {
            "schema": "rk1828-w4a16-residency-blocks-v1",
            "cache_file_sha256": manifest["file_sha256"],
            "entries": block_records,
        })
        setup_ms = (time.monotonic() - t_res0) * 1000.0
        peak_alloc = raw.ping()
        peak_decoded = _decode_ping(peak_alloc)
        peak_delta = {str(b): peak_decoded[str(b)]["used_bytes"] - used0[b] for b in range(8)}
        summary_layers = {f"L{lay}": sum(1 for e in entries if int(e["layer"]) == lay)
                          for lay in range(3)}
        max_end = {}
        for b in range(8):
            max_end[str(b)] = max((hi for _n, _lo, hi in intervals[b]), default=0)
        result["residency"] = {
            "layers": 3, "experts_per_layer": 256, "total_experts": 768,
            "block_bytes": int(manifest["block_bytes"]),
            "expected_total_bytes": int(manifest["total_bytes"]),
            "blocks_allocated": len(block_records),
            "blocks_verified": verified_blocks,
            "matrices_verified": matrices_verified,
            "verified_bytes": verified_bytes,
            "readback_mismatches": readback_mismatches[:16],
            "readback_mismatch_count": len(readback_mismatches),
            "unique_block_sha256": len({e["block_sha256"] for e in entries}),
            "blocks_per_bank": {str(b): blocks_by_bank[b] for b in range(8)},
            "blocks_per_layer": summary_layers,
            "allocated_bytes_per_bank": {str(b): allocated_bytes_by_bank[b] for b in range(8)},
            "peak_used_delta_per_bank": peak_delta,
            "max_local_end_per_bank": {k: hex(v) for k, v in max_end.items()},
            "headroom_to_heap_end_per_bank": {k: HEAP_END - v for k, v in max_end.items()},
            "intervals_ok": True,
            "setup_upload_readback_ms_wall": round(setup_ms, 3),
        }
        result["residency_ok"] = bool(
            len(entries) == 768 and verified_blocks == 768 and matrices_verified == 2304
            and verified_bytes == int(manifest["total_bytes"])
            and len(readback_mismatches) == 0
            and all(blocks_by_bank[b] == 96 for b in range(8))
            and len({e["block_sha256"] for e in entries}) == 768)

        # --- Part B: per-core scratch + descriptors for Layer-1 experts 0..3 resident in bank c ---
        scratch_bufs = {}
        descs = {}
        for c in range(4):
            sb = {}
            for name, size in (("x_row", M * HIDDEN * 2), ("xnative", M * HIDDEN * 2),
                               ("S", M * INTER * 2), ("Z", M * INTER * 2), ("F", M * HIDDEN * 2)):
                sb[name] = alloc(size, c, zero=(name in ("S", "Z", "F")), name=f"scratch_c{c}_{name}")
            scratch_bufs[c] = sb
            wb = blocks[(1, c)]
            if wb["bank"] != c:
                raise RuntimeError(f"Layer1 expert {c} not in bank {c}")
            base = {n: int(b.local_addr) for n, b in sb.items()}
            base.update(wb["matrix_addrs"])
            events, outputs = W4.w4a16_plan_full_events(
                base, M, HIDDEN, INTER, GROUP, has_zp=True)
            img = W4.compile_w4a16_l1(events)
            meta = MC.descriptor_meta_from_image(img)
            dsize = ((len(img) + 255) // 256) * 256
            db = alloc(dsize, c, zero=True, name=f"desc_core{c}")
            audit = W4.branch_tail_audit(img, int(db.local_addr))
            if not audit["ok"] or not MB._m4_branch_audit_ok(img, int(db.local_addr)):
                raise RuntimeError(f"branch audit failed core {c}: {audit}")
            raw.dma_write(db.ep_paddr, img)
            raw.backend.dcache_maint(db.ep_paddr, len(img), 2)
            if raw.dma_read(db.ep_paddr, len(img)) != img:
                raise RuntimeError(f"descriptor readback mismatch core {c}")
            (out / f"descriptor_core{c}.bin").write_bytes(img)
            raw.dma_write(sb["x_row"].ep_paddr, np.ascontiguousarray(x8, dtype="<f2").tobytes())
            descs[c] = {
                "buf": db, "meta": meta, "bytes": len(img), "local": hex(int(db.local_addr)),
                "sha256": _sha(img), "op_count": int(meta["op_count"]),
                "expected_polls": int(meta["expected_polls"]),
                "event_count": len(events), "branch_tail_audit": audit,
                "weight_block": {"layer": 1, "expert": c, "bank": wb["bank"],
                                 "base": hex(wb["base"]),
                                 "matrix_addrs": {k: hex(v) for k, v in wb["matrix_addrs"].items()},
                                 "block_sha256": wb["block_sha256"]},
                "outputs": {k: list(v) for k, v in outputs.items()},
            }
        result["descriptors"] = {
            str(c): {k: v for k, v in d.items() if k != "buf"} for c, d in descs.items()
        }
        result["scratch"] = {
            str(c): {n: {"local": hex(int(b.local_addr)), "ep": hex(int(b.ep_paddr)),
                         "bytes": int(b.size)} for n, b in sb.items()}
            for c, sb in scratch_bufs.items()
        }

        def _reset(c: int):
            r = MC.reset_descriptor_telemetry(raw, descs[c]["buf"], descs[c]["meta"], verify=True)
            if not r["reset_verified"]:
                raise RuntimeError(f"telemetry reset failed core {c}: {r.get('reset_error')}")
            return r

        def submit(cores: list[int]) -> dict:
            for c in cores:
                _reset(c)
            t0 = time.monotonic()
            jr_s = raw.raw_submit_descriptors_multi(
                [(c, descs[c]["buf"]) for c in cores], sync=False, timeout_ms=timeout_ms)
            RD.validate_job_result(jr_s, expected_cores=cores, allow_running=True)
            jr_d = raw.wait_job(jr_s.job_id, timeout_ms=timeout_ms)
            RD.validate_job_result(jr_d, expected_cores=cores, expected_status=0)
            wall_ms = (time.monotonic() - t0) * 1000.0
            err_hex = raw.read_err_event().hex()
            comps = {}
            for c in cores:
                hdr, _ = MC.read_descriptor_header_dma(raw, descs[c]["buf"])
                val = MC.validate_completion_header(hdr, expected_core=c, meta=descs[c]["meta"])
                comps[str(c)] = {"header": hdr, "validation": val,
                                 "descriptor_completion_ok": bool(val["ok"])}
            return {
                "cores": list(cores), "job_id": int(jr_s.job_id),
                "card_elapsed_us": float(jr_d.card_elapsed_us),
                "wall_ms": round(wall_ms, 4), "err_event_hex": err_hex,
                "completions": comps,
                "all_completions_ok": bool(all(v["descriptor_completion_ok"] for v in comps.values())
                                          and err_hex == "00" * 32),
            }

        def read_outputs(cores: list[int], states=("S", "Z", "F")) -> dict:
            outs = {}
            for c in cores:
                arrs = {}; raws = {}
                for st in states:
                    cols = INTER if st in ("S", "Z") else HIDDEN
                    rb = raw.dma_read(scratch_bufs[c][st].ep_paddr, M * cols * 2)
                    arr = ME.unpack_compact16(rb, M, cols).astype(np.float32)
                    arrs[st] = arr; raws[st] = _sha(rb)
                outs[c] = {"arrays": arrs, "raw_sha256": raws}
            return outs

        def validate_outputs(cores: list[int], tag: str, save: bool = True) -> dict:
            outs = read_outputs(cores)
            rec = {}
            for c in cores:
                checks = {}
                for st, atol, rtol in (("S", S_ATOL, S_RTOL), ("Z", Z_ATOL, Z_RTOL),
                                       ("F", F_ATOL, F_RTOL)):
                    arr = outs[c]["arrays"][st]
                    cmp = MR.compare_tensors(arr, refs[c][st], atol, rtol)
                    checks[st] = {"ok": bool(cmp["ok"]), "max_abs_error": float(cmp["max_abs_error"]),
                                  "max_tolerance_ratio": float(cmp["max_tolerance_ratio"]),
                                  "exceeds_count": int(cmp["exceeds_count"]),
                                  "atol": atol, "rtol": rtol}
                    if save:
                        rawb = raw.dma_read(scratch_bufs[c][st].ep_paddr,
                                            M * (INTER if st in ("S", "Z") else HIDDEN) * 2)
                        (out / f"raw_{tag}_core{c}_{st}.bin").write_bytes(rawb)
                        np.save(out / f"actual_{tag}_core{c}_{st}.npy", arr)
                rec[str(c)] = {
                    "raw_sha256": outs[c]["raw_sha256"], "checks": checks,
                    "finite": bool(all(np.isfinite(outs[c]["arrays"][st]).all() for st in ("S", "Z", "F"))),
                    "ok": bool(all(x["ok"] for x in checks.values())
                               and all(np.isfinite(outs[c]["arrays"][st]).all() for st in ("S", "Z", "F"))),
                }
            return rec

        # Main validation samples: single core0, then 4-core parallel twice for determinism.
        single0_job = submit([0])
        single0_out = validate_outputs([0], "single_core0", save=True)
        parA_job = submit([0, 1, 2, 3])
        parA_out = validate_outputs([0, 1, 2, 3], "parallel_A", save=True)
        parB_job = submit([0, 1, 2, 3])
        parB_out = validate_outputs([0, 1, 2, 3], "parallel_B", save=True)
        baseline_F = {str(c): parA_out[str(c)]["raw_sha256"]["F"] for c in range(4)}
        determinism = {
            str(c): {
                "parallel_A_eq_parallel_B_F_sha256":
                    parA_out[str(c)]["raw_sha256"]["F"] == parB_out[str(c)]["raw_sha256"]["F"],
                "parallel_A_eq_single_core0_F_sha256":
                    (parA_out["0"]["raw_sha256"]["F"] == single0_out["0"]["raw_sha256"]["F"]
                     if c == 0 else None),
            } for c in range(4)
        }
        result["samples"] = {
            "single_core0": {"job": single0_job, "outputs": single0_out},
            "parallel_A": {"job": parA_job, "outputs": parA_out},
            "parallel_B": {"job": parB_job, "outputs": parB_out},
        }
        result["determinism"] = determinism

        # Warmups then timed single-core vs 4-core parallel trials.
        warmup_records = []
        for wi in range(warmups):
            r = submit([0, 1, 2, 3])
            outF = read_outputs([0, 1, 2, 3], states=("F",))
            warmup_records.append({
                **{k: r[k] for k in ("cores", "job_id", "card_elapsed_us", "wall_ms",
                                     "err_event_hex", "all_completions_ok")},
                "F_matches_baseline": {
                    str(c): outF[c]["raw_sha256"]["F"] == baseline_F[str(c)] for c in range(4)},
            })
        single_trials = {c: [] for c in range(4)}
        parallel_trials = []
        for ti in range(trials):
            for c in range(4):
                r = submit([c])
                outF = read_outputs([c], states=("F",))
                single_trials[c].append({
                    **{k: r[k] for k in ("cores", "job_id", "card_elapsed_us", "wall_ms",
                                         "err_event_hex", "all_completions_ok")},
                    "F_raw_sha256": outF[c]["raw_sha256"]["F"],
                    "F_matches_baseline": outF[c]["raw_sha256"]["F"] == baseline_F[str(c)],
                })
            r = submit([0, 1, 2, 3])
            outF = read_outputs([0, 1, 2, 3], states=("F",))
            parallel_trials.append({
                **{k: r[k] for k in ("cores", "job_id", "card_elapsed_us", "wall_ms",
                                     "err_event_hex", "all_completions_ok")},
                "F_raw_sha256": {str(c): outF[c]["raw_sha256"]["F"] for c in range(4)},
                "F_matches_baseline": {str(c): outF[c]["raw_sha256"]["F"] == baseline_F[str(c)]
                                       for c in range(4)},
            })
        single_summary = {}
        for c in range(4):
            single_summary[str(c)] = {
                "card_elapsed_us": _stats([r["card_elapsed_us"] for r in single_trials[c]]),
                "wall_ms": _stats([r["wall_ms"] for r in single_trials[c]]),
                "all_completions_ok": all(r["all_completions_ok"] for r in single_trials[c]),
                "all_F_match_baseline": all(r["F_matches_baseline"] for r in single_trials[c]),
            }
        par_card = _stats([r["card_elapsed_us"] for r in parallel_trials])
        par_wall = _stats([r["wall_ms"] for r in parallel_trials])
        seq_card_p50 = sum(single_summary[str(c)]["card_elapsed_us"]["p50"] for c in range(4))
        seq_wall_p50 = sum(single_summary[str(c)]["wall_ms"]["p50"] for c in range(4))
        parallel_summary = {
            "card_elapsed_us": par_card, "wall_ms": par_wall,
            "all_completions_ok": all(r["all_completions_ok"] for r in parallel_trials),
            "all_F_match_baseline": all(all(r["F_matches_baseline"].values())
                                        for r in parallel_trials),
        }
        result["runtime"] = {
            "warmups": warmup_records,
            "single_trials": {str(c): single_trials[c] for c in range(4)},
            "parallel_trials": parallel_trials,
            "single_summary": single_summary,
            "parallel_summary": parallel_summary,
            "sequential_single_sum_card_us_p50": seq_card_p50,
            "sequential_single_sum_wall_ms_p50": seq_wall_p50,
            "parallel_card_speedup_vs_sequential_sum": seq_card_p50 / par_card["p50"] if par_card["p50"] else None,
            "parallel_wall_speedup_vs_sequential_sum": seq_wall_p50 / par_wall["p50"] if par_wall["p50"] else None,
            "parallel_efficiency_card_speedup_over_4": (seq_card_p50 / par_card["p50"] / 4.0) if par_card["p50"] else None,
            "parallel_card_p50_over_single_core0_p50":
                par_card["p50"] / single_summary["0"]["card_elapsed_us"]["p50"]
                if single_summary["0"]["card_elapsed_us"]["p50"] else None,
        }

        par_ok = bool(
            all(parA_out[str(c)]["ok"] and parB_out[str(c)]["ok"] for c in range(4))
            and single0_out["0"]["ok"]
            and single0_job["all_completions_ok"] and parA_job["all_completions_ok"]
            and parB_job["all_completions_ok"]
            and all(determinism[str(c)]["parallel_A_eq_parallel_B_F_sha256"] for c in range(4))
            and determinism["0"]["parallel_A_eq_single_core0_F_sha256"]
        )
        timing_ok = bool(
            parallel_summary["all_completions_ok"] and parallel_summary["all_F_match_baseline"]
            and all(single_summary[str(c)]["all_completions_ok"]
                    and single_summary[str(c)]["all_F_match_baseline"] for c in range(4))
            and all(w["all_completions_ok"] and all(w["F_matches_baseline"].values())
                    for w in warmup_records)
        )
        result["parallel_ok"] = par_ok
        result["timing_ok"] = timing_ok
        result["ok"] = bool(result["residency_ok"] and par_ok and timing_ok)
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
            live.clear()
            result["free_errors"] = free_errors
            try:
                p = raw.ping()
                result["raw_ping_after"] = p
                result["bank_stats_after_free"] = _decode_ping(p)
                if used0 is not None:
                    result["leak_bytes_banks_decoded"] = {
                        str(b): (int(p["dram_banks"][b]["used_bytes"]) >> 32) - used0[b]
                        for b in range(8)}
                    result["leak_ok"] = all(v == 0 for v in result["leak_bytes_banks_decoded"].values())
                result["err_event_hex_after"] = raw.read_err_event().hex()
                result["err_event_zero"] = result["err_event_hex_after"] == "00" * 32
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
            result["failure_class"] = result.get("failure_class") or "health_after"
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
    _write_json(out / "result.json", result)
    print(json.dumps({
        "schema": result["schema"], "ok": result.get("ok"),
        "failure_class": result.get("failure_class"),
        "residency": {k: result.get("residency", {}).get(k) for k in (
            "blocks_verified", "matrices_verified", "verified_bytes", "unique_block_sha256",
            "blocks_per_bank", "setup_upload_readback_ms_wall")},
        "residency_ok": result.get("residency_ok"), "parallel_ok": result.get("parallel_ok"),
        "timing_ok": result.get("timing_ok"),
        "runtime": {k: result.get("runtime", {}).get(k) for k in (
            "parallel_summary", "sequential_single_sum_card_us_p50",
            "parallel_card_speedup_vs_sequential_sum", "parallel_efficiency_card_speedup_over_4",
            "parallel_card_p50_over_single_core0_p50")},
        "samples": {k: {"job": {kk: v["job"][kk] for kk in (
            "job_id", "card_elapsed_us", "wall_ms", "all_completions_ok")},
            "outputs_ok": {c: v["outputs"][c]["ok"] for c in v["outputs"]}}
            for k, v in (result.get("samples") or {}).items()},
        "leak_ok": result.get("leak_ok"), "err_event_zero": result.get("err_event_zero"),
        "health": result.get("health_timing"),
    }, indent=2, default=str))
    return 0 if result.get("ok") else 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--cache-dir", type=Path, default=CACHE_DIR)
    ap.add_argument("--device", default=DEVICE)
    ap.add_argument("--purpose", default="MOE-W4A16 residency+parallel")
    ap.add_argument("--trials", type=int, default=10)
    ap.add_argument("--warmups", type=int, default=2)
    a = ap.parse_args()
    lock = Path("/tmp/rk1828-device.lock").read_text(errors="replace") if Path("/tmp/rk1828-device.lock").exists() else ""
    if f"purpose={a.purpose}" not in lock:
        print(json.dumps({"ok": False, "failure": "device_lock", "lock": lock}))
        return 75
    return run(a.out_dir.resolve(), a.cache_dir.resolve(), a.device,
               trials=a.trials, warmups=a.warmups)


if __name__ == "__main__":
    raise SystemExit(main())
