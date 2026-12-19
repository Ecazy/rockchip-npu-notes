#!/usr/bin/env python3
"""Offline S0 (192x128x96) artifact generator for RK1828 window 1.

Reads ONLY:
  * results/2026-12-14-generate-prereg/prereg.json (frozen v1.1, SHA checked below)
  * tools/ (rk1828_desc_rules, rk1828_weight_pack, rk1828_min_container_matmul,
            rk1828_emit_minconv, rk1828_footprint_check; and whatever those tools import)
  * deterministic seeds in this file (weights/inputs are generated here)

It does NOT read any vendor .rknn/.weight, vendor inventory, trace, or results/ evidence file.
The run is wrapped in strace by the caller; logs/ + INPUT_AUDIT.json record every read.
"""
import hashlib
import json
import os
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import rk1828_desc_rules as DR          # noqa: E402
import rk1828_weight_pack as WP         # noqa: E402

PREREG = ROOT / "results/2026-12-14-generate-prereg/prereg.json"
PREREG_SHA = "a675226744f861bad0a27e91babef6def004a27c0b307d5e7c24d62849df06d9"

SHAPE = (192, 128, 96)
M, K, N = SHAPE
SEEDS = {"W1": 20261215, "W2": 20261216, "X1": 20261217, "X2": 20261218, "X3": 20261219}
SCALE = 0.5
WEIGHT_HEADER = 0x200

# Protocol constants (specs/exec-params-and-tables + tools/emit_own_program / rk1828_emulate).
POLL = 0x7D0
KICK = 0xFFF00808
PROLOGUE = [
    ("w", 0xFFF02404, 0x3BAA4), ("w", 0xFFF02408, 0x30030000), ("w", 0xFFF0244C, 0x801C000),
    ("r", 0x4, None), ("w", 0x70, 0x0), ("w", 0xFFF02404, 0x2AAA4), ("w", 0xFFF02408, 0x0),
    ("r", 0x964, None), ("r", 0xA18, None), ("r", 0x9CC, None), ("r", 0x9D0, None),
    ("r", 0xA50, None), ("r", 0xA58, None), ("r", 0x9D8, None),
    ("w", 0xFFF01010, 0x7007), ("w", 0xFFF05010, 0x700), ("w", 0xFFF00018, 0x0),
    ("w", 0xFFF01004, 0x3E), ("w", 0xFFF03004, 0x3E), ("w", 0xFFF04004, 0x3E),
    ("w", 0xFFF05004, 0x3E),
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fail(msg):
    raise SystemExit("FAIL-CLOSED: " + msg)


def load_prereg():
    got = sha256(PREREG)
    if got != PREREG_SHA:
        fail("prereg.json sha256 %s != frozen %s" % (got, PREREG_SHA))
    p = json.load(open(PREREG))
    if tuple(p["shapes"]["S0"][k] for k in ("M", "K", "N")) != SHAPE:
        fail("S0 shape mismatch")
    return p


def manifest_maps(p):
    man = {}
    for key, entries in p["constants"].items():
        cls, mode = [int(x, 16) for x in key.split("/")]
        d = {}
        for e in entries:
            v = e["value"]
            if not (isinstance(v, int) or (isinstance(v, str) and (v.startswith("0x") or v == "0"))):
                fail("non-numeric manifest constant %s %r" % (key, e))
            v = int(v, 16) if isinstance(v, str) else v
            for lane in e["lanes"]:
                if lane in d and d[lane] != v:
                    fail("manifest conflict %s lane %d" % (key, lane))
                d[lane] = v
        man[(cls, mode)] = d
    return man


def words(cls, mode, geom, total, label, man):
    d = dict(man[(cls, mode)])
    for lane, value in geom.items():
        if lane in d and d[lane] != value:
            fail("%s lane %d constant=%#x geometry=%#x" % (label, lane, d[lane], value))
        d[lane] = value
    missing = [i for i in range(total) if i not in d]
    if missing:
        fail("%s missing lanes %s" % (label, missing))
    return [d[i] for i in range(total)]


def hexint(v):
    return int(v, 16) if isinstance(v, str) else int(v)


def build_vectors(p, man):
    der = p["derived_words"]["S0"]
    sh = p["shapes"]["S0"]
    load_dpu = words(0x40804411, 0xF8000000, {
        4: hexint(der["load"]["dma2d_w4"]), 5: hexint(der["load"]["dma2d_w5"]),
        6: hexint(der["load"]["dma2d_w6"]), 10: hexint(der["load"]["dma2d_w10"]),
    }, 32, "load_dpu", man)
    load_rdma = words(0x00440005, 0x800, {
        4: hexint(der["load"]["rdma_w4"]), 6: hexint(der["load"]["rdma_w6"]),
        7: hexint(der["load"]["rdma_w7"]), 8: hexint(der["load"]["rdma_w8"]),
    }, 28, "load_rdma", man)
    cna = words(0x00002222, 0x01010201, {
        3: hexint(der["cna_core"]["CNA_w3"]), 4: hexint(der["cna_core"]["CNA_w4"]),
        5: hexint(der["cna_core"]["CNA_w5"]), 6: hexint(der["cna_core"]["CNA_w6"]),
        8: hexint(der["cna_core"]["CNA_w8"]), 9: hexint(der["cna_core"]["CNA_w9"]),
        15: hexint(der["cna_core"]["CNA_w15"]), 16: hexint(der["cna_core"]["CNA_w16"]),
    }, 32, "cna", man)
    core = words(0x10200200, 0x0, {
        1: hexint(der["cna_core"]["CORE_w1"]), 2: hexint(der["cna_core"]["CORE_w2"]),
    }, 4, "core", man)
    gemm = words(0x40802290, 0xF8000000, {
        4: hexint(der["gemm"]["gemm_w4"]), 5: hexint(der["gemm"]["gemm_w5"]),
        6: hexint(der["gemm"]["gemm_w6"]), 10: hexint(der["gemm"]["gemm_w10"]),
        11: hexint(der["gemm"]["gemm_w11"]),
    }, 32, "gemm", man)
    reorder = words(0x40804411, 0x18339CE7, {
        4: hexint(der["reorder"]["reorder_w4"]), 5: hexint(der["reorder"]["reorder_w5"]),
        6: hexint(der["reorder"]["reorder_w6"]), 9: hexint(der["reorder"]["reorder_w9"]),
        10: hexint(der["reorder"]["reorder_w10"]), 11: hexint(der["reorder"]["reorder_w11"]),
    }, 32, "reorder", man)
    co = der["copyout"][0]
    copy_dpu = words(0x40802211, 0xF8000000, {5: hexint(co["w5_dup"])}, 32, "copy_dpu", man)
    copy_rdma = words(0x00220005, 0x800, {6: hexint(co["rdma_w6"])}, 28, "copy_rdma", man)
    if len(der["copyout"]) != 1:
        fail("S0 expects one copyout chunk, got %d" % len(der["copyout"]))
    table = DR.families()
    load_rdma_gen = DR.generate(load_dpu, [0x440005, 0x800, 0x1, 0x800], table)
    if load_rdma_gen != load_rdma:
        fail("rk1828_desc_rules load RDMA differs from frozen derived_words")
    reorder_rdma = DR.generate(reorder, [0x440005, 0x800, 0x1, 0x800], table)
    for lane, value in man[(0x00440005, 0x800)].items():
        if reorder_rdma[lane] != value:
            fail("reorder RDMA manifest mismatch lane %d" % lane)
    copy_rdma_gen = DR.generate(copy_dpu, [0x220005, 0x800, 0x1, 0x800], table)
    if copy_rdma_gen != copy_rdma:
        fail("rk1828_desc_rules copy RDMA differs from frozen derived_words")
    return {
        "load_dpu": load_dpu, "load_rdma": load_rdma, "cna": cna, "core": core,
        "gemm": gemm, "reorder": reorder, "reorder_rdma": reorder_rdma,
        "copy_dpu": copy_dpu, "copy_rdma": copy_rdma, "flag": [0, 0, 0, 0],
    }


def ev_v(addr, words_):
    return {"kind": "v", "addr": addr, "words": list(words_)}


def ev_w(addr, value):
    return {"kind": "w", "addr": addr, "value": value}


def ev_src(addr, slot, addend):
    return {"kind": "w", "addr": addr, "src": {"slot": slot, "addend": addend}}


def ev_poll():
    return {"kind": "poll", "addr": POLL}


def build_plan(v, staging, zoff, home):
    tr = []
    for kind, addr, value in PROLOGUE:
        tr.append({"kind": kind, "addr": addr, **({"value": value} if kind == "w" else {})})
    # submission 0: load (DPU0, FLAG0, RDMA0)
    tr += [ev_v(0xFFF04010, v["load_dpu"]), ev_v(0xFFF04090, v["flag"]), ev_v(0xFFF05020, v["load_rdma"])]
    tr += [ev_src(0xFFF04030, "internal_addr", staging), ev_src(0xFFF05054, "io_addr0", 0)]
    tr += [ev_poll(), ev_w(KICK, 24)]
    # submission 1: gemm (CNA, CORE, DPU1, FLAG1)
    tr += [ev_v(0xFFF01020, v["cna"]), ev_v(0xFFF03020, v["core"]),
           ev_v(0xFFF04010, v["gemm"]), ev_v(0xFFF04090, v["flag"])]
    tr += [ev_src(0xFFF0106C, "internal_addr", staging), ev_src(0xFFF01070, "const_addr", 0),
           ev_src(0xFFF04030, "internal_addr", zoff)]
    tr += [ev_poll(), ev_w(KICK, 13)]
    # submission 2: reorder (DPU2, FLAG2, RDMA1)
    tr += [ev_v(0xFFF04010, v["reorder"]), ev_v(0xFFF04090, v["flag"]), ev_v(0xFFF05020, v["reorder_rdma"])]
    tr += [ev_src(0xFFF04030, "internal_addr", home), ev_src(0xFFF05054, "internal_addr", zoff)]
    tr += [ev_poll(), ev_w(KICK, 24)]
    # submission 3: copyout (DPU3, FLAG3, RDMA2)
    tr += [ev_v(0xFFF04010, v["copy_dpu"]), ev_v(0xFFF04090, v["flag"]), ev_v(0xFFF05020, v["copy_rdma"])]
    tr += [ev_src(0xFFF04030, "io_addr1", 0), ev_src(0xFFF05054, "internal_addr", home)]
    tr += [ev_poll(), ev_w(KICK, 24), ev_poll()]
    return {"header": {"sub_base": 0x948, "version": 3, "entry": 0xAB48,
                       "exec_type": 1, "exec_params_sub": 0x90}, "trace": tr}


def run(cmd, log_path, check=True):
    res = subprocess.run(cmd, cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    out = res.stdout.decode("utf-8", "replace")
    Path(log_path).write_text("$ " + " ".join(str(x) for x in cmd) + "\n" + out)
    if check and res.returncode != 0:
        fail("command failed rc=%d: %s\n%s" % (res.returncode, " ".join(str(x) for x in cmd), out[-2000:]))
    return out, res.returncode


def rng_fp16(seed, shape):
    a = np.random.RandomState(seed).randn(*shape).astype(np.float32) * SCALE
    return a.astype(np.float16)


def strict_metric(got, ref):
    got = np.asarray(got, dtype=np.float64)
    ref = np.asarray(ref, dtype=np.float64)
    diff = np.abs(got - ref)
    scale = float(np.abs(ref).max())
    p99 = float(np.quantile(diff, 0.99))
    tail = int(np.count_nonzero(diff > scale * 0.01)) if scale else int(np.count_nonzero(diff > 0))
    if scale:
        ok = p99 <= scale * 0.001 and tail == 0
    else:
        ok = p99 == 0.0 and tail == 0
    return {"n": int(ref.size), "reference_absmax": scale, "p99_abs": p99,
            "p99_budget": scale * 0.001, "p99_ratio": (p99 / scale if scale else 0.0),
            "tail_gt_1pct": tail, "ok": bool(ok)}


def main():
    p = load_prereg()
    man = manifest_maps(p)
    v = build_vectors(p, man)
    sh = p["shapes"]["S0"]
    lay = p["layout"]["main"]["S0"]
    compact = p["layout"]["compact_fallback"]
    assert sh["M"] == 192 and sh["K"] == 128 and sh["N"] == 96
    assert sh["A"] == 49152 and sh["O"] == 36864
    assert lay["x"] == [49152, 98304] and sh["internal"] == 98304
    assert compact["S0_internal"] == 86016

    # ---- plans ----
    main_plan = build_plan(v, staging=sh["A"], zoff=0, home=sh["O"])
    compact_plan = build_plan(v, staging=sh["O"], zoff=0, home=sh["O"])
    for name, plan in (("main", main_plan), ("compact", compact_plan)):
        assert len(plan["trace"]) == 52
        kicks = [e["value"] for e in plan["trace"] if e.get("kind") == "w" and e["addr"] == KICK]
        polls = [e for e in plan["trace"] if e.get("kind") == "poll"]
        assert kicks == [24, 13, 24, 24] and len(polls) == 5, (name, kicks, len(polls))
        (HERE / name / "plan.json").write_text(json.dumps(plan, indent=1))
    (HERE / "s0_vectors.json").write_text(json.dumps(
        {k: [hex(x) for x in w] for k, w in v.items()}, indent=1))

    # ---- data / weights / references ----
    W1 = rng_fp16(SEEDS["W1"], (K, N))
    W2 = rng_fp16(SEEDS["W2"], (K, N))
    X1 = rng_fp16(SEEDS["X1"], (1, M, K))
    X2 = rng_fp16(SEEDS["X2"], (1, M, K))
    X3 = rng_fp16(SEEDS["X3"], (1, M, K))
    if np.array_equal(W1, W2) or np.array_equal(X1, X2) or np.array_equal(X1, X3):
        fail("degenerate RNG outputs")
    for nm, arr in (("W1", W1), ("W2", W2), ("X1", X1), ("X2", X2), ("X3", X3)):
        np.save(HERE / "data" / (nm + ".npy"), arr)
    for nm, arr in (("X1", X1), ("X2", X2), ("X3", X3)):
        (HERE / "data" / (nm + ".bin")).write_bytes(arr.astype("<f2").tobytes())

    def ref(X, W):
        return (X.reshape(M, K).astype(np.float64) @ W.astype(np.float64)).reshape(1, M, N)
    refs = {
        "W1_X1": ref(X1, W1), "W1_X2": ref(X2, W1), "W2_X3": ref(X3, W2), "W1_X3": ref(X3, W1),
    }
    for nm, arr in refs.items():
        np.save(HERE / "refs" / ("ref_" + nm + ".npy"), arr)
    sim = {}
    for nm in ("W1_X1", "W1_X2", "W2_X3", "W1_X3"):
        sim[nm] = strict_metric(refs[nm].astype(np.float16).astype(np.float64), refs[nm])
        if not sim[nm]["ok"]:
            fail("simulated FP16 output fails strict for %s: %s" % (nm, sim[nm]))
    neg_diff = np.abs(refs["W2_X3"] - refs["W1_X3"])
    neg_scale = float(np.abs(refs["W1_X3"]).max())
    neg_dev = {"p99_abs": float(np.quantile(neg_diff, 0.99)),
               "max_abs": float(neg_diff.max()),
               "p99_over_ref_scale": float(np.quantile(neg_diff, 0.99) / neg_scale),
               "threshold": 0.10,
               "clearly_different": bool(np.quantile(neg_diff, 0.99) > 0.10 * neg_scale)}
    if not neg_dev["clearly_different"]:
        fail("negative W2*X3 is not clearly different from W1*X3")

    # vendor packed weights + 512-byte header (C-1494/C-1621, tools/rk1828_weight_pack)
    for nm, W in (("W1", W1), ("W2", W2)):
        payload = WP.pack_matrix(W).astype("<f2").tobytes()
        if len(payload) != K * N * 2:
            fail("packed payload size")
        hdr = bytearray(WEIGHT_HEADER)
        hdr[0:8] = b"RKNX-W\x00\x00"
        struct.pack_into("<I", hdr, 0x10, len(payload))
        (HERE / "weights" / (nm + ".weight")).write_bytes(bytes(hdr) + payload)
        back = WP.unpack_matrix(np.frombuffer(payload, dtype="<f2"), K, N)
        if not np.array_equal(back, W):
            fail("weight pack/unpack roundtrip %s" % nm)

    # ---- shells / containers / emitter / footprint ----
    py = sys.executable
    for name, internal in (("main", sh["internal"]), ("compact", sh["internal_compact"])):
        plan = HERE / name / "plan.json"
        shell = HERE / name / "shell.rknn"
        run([py, "tools/rk1828_min_container_matmul.py", "--rows", str(M), "--k", str(K),
             "--n", str(N), "--weight-bytes", str(sh["weight_size"]),
             "--command-bytes", "126976", "--internal", str(internal), "--out", str(shell)],
            HERE / "logs" / ("shell_%s.log" % name))
        run([py, "tools/rk1828_emit_minconv.py", "--trace", str(plan), "--model", str(shell),
             "--out", str(HERE / name / "s0.rknn"), "--code-sub", "0xa7a8",
             "--replace-code-region", "--vector", "--bounded-poll", "--runtime-branch",
             "--mailbox-sub", "0x0", "--gate-closed-record", "--sub-base", "0x898", "--no-verify"],
            HERE / "logs" / ("emit_%s_device.log" % name))
        out, _ = run([py, "tools/rk1828_emit_minconv.py", "--trace", str(plan), "--model", str(shell),
                      "--out", str(HERE / name / "s0_replay.rknn"), "--code-sub", "0xa7a8",
                      "--replace-code-region", "--vector", "--sub-base", "0x898",
                      "--no-mailbox-tail", "--verify-src"],
                     HERE / "logs" / ("emit_%s_replay.log" % name))
        if "self_check=pass" not in out:
            fail("%s emitter replay self-check did not pass" % name)
        out, _ = run([py, "tools/rk1828_footprint_check.py", "--plan", str(plan),
                      "--model", str(HERE / name / "s0.rknn"),
                      "--json", str(HERE / name / "footprint.json")],
                     HERE / "logs" / ("footprint_%s.log" % name))
        if "ACCEPT" not in out:
            fail("%s footprint not accepted" % name)

    # ---- freeze metadata ----
    generation = {
        "shape": {"M": M, "K": K, "N": N},
        "seeds": SEEDS, "rng": "numpy.random.RandomState(seed).randn",
        "scale": SCALE, "dtype": "float16",
        "input_files": {"X1": "data/X1.bin", "X2": "data/X2.bin", "X3": "data/X3.bin"},
        "weights": {"W1": "weights/W1.weight", "W2": "weights/W2.weight"},
        "reference_method": "float64 matmul of FP16-rounded X and W; device output is FP16 readback",
        "strict_metric": "C-1143 strict: p99(|got-ref|) <= 0.001*max|ref| and count(|diff|>0.01*max|ref|)==0",
        "simulated_fp16_strict": sim,
        "negative_deviation_W2X3_vs_W1X3": neg_dev,
    }
    (HERE / "generation.json").write_text(json.dumps(generation, indent=1))
    protocol = {
        "window": 1, "shape": "S0", "layout": "main (frozen; compact is fallback only)",
        "preferred_container": "main/s0.rknn", "fallback_container": "compact/s0.rknn",
        "calls": [
            {"id": "pos_X1_r1", "kind": "positive", "weight": "weights/W1.weight", "input": "data/X1.bin", "reference": "refs/ref_W1_X1.npy"},
            {"id": "pos_X1_r2", "kind": "positive", "weight": "weights/W1.weight", "input": "data/X1.bin", "reference": "refs/ref_W1_X1.npy"},
            {"id": "pos_X2_r1", "kind": "positive", "weight": "weights/W1.weight", "input": "data/X2.bin", "reference": "refs/ref_W1_X2.npy"},
            {"id": "pos_X2_r2", "kind": "positive", "weight": "weights/W1.weight", "input": "data/X2.bin", "reference": "refs/ref_W1_X2.npy"},
            {"id": "neg_X3", "kind": "negative", "weight": "weights/W2.weight", "input": "data/X3.bin", "reference": "refs/ref_W2_X3.npy", "deviate_from": "refs/ref_W1_X3.npy"},
        ],
        "input_fill_hex": "0xA5",
        "output_sentinel": "generic runner pre-fills every output byte with input_fill=0xA5",
        "health": "one health_check pre and one post inside the same device lock",
        "positive_rule": "each of 4 strict; same input two outputs bitwise identical",
        "negative_rule": "strict vs W2*X3 and p99(|W2*X3-W1*X3|) > 0.10*max|W1*X3|",
    }
    (HERE / "window1_protocol.json").write_text(json.dumps(protocol, indent=1))
    selfcheck = {
        "prereg_sha256": PREREG_SHA,
        "shape": SHAPE,
        "manifest_fail_closed": True,
        "load_rdma_rules_match_frozen": True,
        "reorder_rdma_rules_generated": True,
        "copy_rdma_rules_match_frozen": True,
        "plans_events": 52, "kicks": [24, 13, 24, 24], "polls": 5,
        "emitter_replay_self_check": "pass (main+compact)",
        "footprint": "ACCEPT (main+compact)",
        "weight_roundtrip": "W1+W2 exact",
        "simulated_fp16_strict_pass": all(x["ok"] for x in sim.values()),
        "negative_clearly_different": neg_dev["clearly_different"],
        "main_container_sha256": sha256(HERE / "main" / "s0.rknn"),
        "compact_container_sha256": sha256(HERE / "compact" / "s0.rknn"),
    }
    (HERE / "selfcheck.json").write_text(json.dumps(selfcheck, indent=1))
    print(json.dumps(selfcheck, indent=1))


if __name__ == "__main__":
    main()
