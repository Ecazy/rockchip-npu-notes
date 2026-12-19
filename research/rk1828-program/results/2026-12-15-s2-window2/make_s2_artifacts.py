#!/usr/bin/env python3
"""Offline S2 (528x864x576) artifact generator for RK1828 window 2 (pre-registration v2).

Reads ONLY the frozen prereg v1.1 + tools/ + deterministic seeds in this file.
No vendor .rknn/.weight, inventory, trace or results evidence is read (strace audit).
Generates the pre-registered primary main_189 plus fallbacks main_176, compact_189, compact_176.
"""
import hashlib
import json
import math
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
SHAPE = (528, 864, 576)
M, K, N = SHAPE
SEEDS = {"W1": 20261220, "W2": 20261221, "X1": 20261222, "X2": 20261223, "X3": 20261224}
SCALE = 0.5
WEIGHT_HEADER = 0x200
COMMAND_BYTES = 126976  # capacity constant 0x1F000; see README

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
LOAD_SELECTOR = [0x440005, 0x800, 0x1, 0x800]
COPY_SELECTOR = [0x220005, 0x800, 0x1, 0x800]
GEOMETRY_FREE_RDMA_KEYS = {
    "40804411:0:440005,800,1,800",  # load
    "40804411:7:440005,800,1,800",  # reorder
    "40802211:0:220005,800,1,800",  # copyout
}
VARIANTS = [
    ("main_189", "main", [189, 189, 150], 1824768, True),
    ("main_176", "main", [176, 176, 176], 1824768, False),
    ("compact_189", "compact", [189, 189, 150], 1520640, False),
    ("compact_176", "compact", [176, 176, 176], 1520640, False),
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fail(msg):
    raise SystemExit("FAIL-CLOSED: " + msg)


def hexint(v):
    return int(v, 16) if isinstance(v, str) else int(v)


def load_prereg():
    if sha256(PREREG) != PREREG_SHA:
        fail("prereg sha256 mismatch")
    p = json.load(open(PREREG))
    if tuple(p["shapes"]["S2"][k] for k in ("M", "K", "N")) != SHAPE:
        fail("S2 shape mismatch")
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


def vec(cls, mode, geom, total, label, man):
    d = dict(man[(cls, mode)])
    for lane, value in geom.items():
        if lane in d and d[lane] != value:
            fail("%s lane %d constant=%#x geometry=%#x" % (label, lane, d[lane], value))
        d[lane] = value
    missing = [i for i in range(total) if i not in d]
    if missing:
        fail("%s missing lanes %s" % (label, missing))
    return [d[i] for i in range(total)]


def dup(v):
    return ((v & 0xffff) << 16) | (v & 0xffff)


def gen_rdma(dpu, selector, expected_key, table, calls):
    key = DR.family_key(dpu, selector)
    if key not in GEOMETRY_FREE_RDMA_KEYS:
        fail("RDMA rule key %s is not geometry-free allowlisted" % key)
    if key != expected_key:
        fail("RDMA key %s != expected %s" % (key, expected_key))
    calls.append(key)
    try:
        return DR.generate(dpu, selector, table)
    except DR.UnknownField as e:
        fail("RDMA rule missing for %s: %s" % (key, e))


def pass_vectors(Mp, Mfull, man, cna_core=None, gemm=None):
    n = math.ceil(Mp * K / 16384)
    cna_geom = {3: N - 1, 4: (Mp - 1) << 16, 5: ((Mp - 1) << 16) | (K - 1), 6: Mp - 1,
                8: 0x18000000 | (512 * n), 9: (257 * n) << 16,
                15: 16 * Mfull, 16: 4 * Mfull}
    core_geom = {1: Mp - 1, 2: K - 1}
    gemm_geom = {4: Mp - 1, 5: dup(N - 1), 6: Mp - 1, 10: Mfull, 11: Mfull - Mp}
    if cna_core is not None:
        for k, v in [("CNA_w3", 3), ("CNA_w4", 4), ("CNA_w5", 5), ("CNA_w6", 6), ("CNA_w8", 8),
                     ("CNA_w9", 9), ("CNA_w15", 15), ("CNA_w16", 16)]:
            if hexint(cna_core[k]) != cna_geom[v]:
                fail("main pass CNA %s mismatch" % k)
        if hexint(cna_core["CORE_w1"]) != core_geom[1] or hexint(cna_core["CORE_w2"]) != core_geom[2]:
            fail("main pass CORE mismatch")
        if hexint(cna_core["n"]) != n:
            fail("main pass n mismatch")
    if gemm is not None:
        for k, v in [("gemm_w4", 4), ("gemm_w5", 5), ("gemm_w6", 6), ("gemm_w10", 10), ("gemm_w11", 11)]:
            if hexint(gemm[k]) != gemm_geom[v]:
                fail("main pass gemm %s mismatch" % k)
    cna = vec(0x00002222, 0x01010201, cna_geom, 32, "cna(%d)" % Mp, man)
    core = vec(0x10200200, 0x0, core_geom, 4, "core(%d)" % Mp, man)
    g = vec(0x40802290, 0xF8000000, gemm_geom, 32, "gemm(%d)" % Mp, man)
    return {"M_pass": Mp, "n": n, "cna": cna, "core": core, "gemm": g}


def ev_v(addr, words_):
    return {"kind": "v", "addr": addr, "words": list(words_)}


def ev_w(addr, value):
    return {"kind": "w", "addr": addr, "value": value}


def ev_src(addr, slot, addend):
    return {"kind": "w", "addr": addr, "src": {"slot": slot, "addend": addend}}


def ev_poll():
    return {"kind": "poll", "addr": POLL}


def build_plan(v, staging, home, passes, passes_meta):
    tr = []
    for kind, addr, value in PROLOGUE:
        tr.append({"kind": kind, "addr": addr, **({"value": value} if kind == "w" else {})})
    # load
    tr += [ev_v(0xFFF04010, v["load_dpu"]), ev_v(0xFFF04090, v["flag"]), ev_v(0xFFF05020, v["load_rdma"])]
    tr += [ev_src(0xFFF04030, "internal_addr", staging), ev_src(0xFFF05054, "io_addr0", 0)]
    tr += [ev_poll(), ev_w(KICK, 24)]
    # gemm passes
    cum = 0
    for pv in passes:
        x_base = staging + cum * 32
        out_base = cum * 32
        tr += [ev_v(0xFFF01020, pv["cna"]), ev_v(0xFFF03020, pv["core"]),
               ev_v(0xFFF04010, pv["gemm"]), ev_v(0xFFF04090, v["flag"])]
        tr += [ev_src(0xFFF0106C, "internal_addr", x_base),
               ev_src(0xFFF01070, "const_addr", 0),
               ev_src(0xFFF04030, "internal_addr", out_base)]
        tr += [ev_poll(), ev_w(KICK, 13)]
        cum += pv["M_pass"]
    # reorder
    tr += [ev_v(0xFFF04010, v["reorder"]), ev_v(0xFFF04090, v["flag"]),
           ev_v(0xFFF05020, v["reorder_rdma"])]
    tr += [ev_src(0xFFF04030, "internal_addr", home), ev_src(0xFFF05054, "internal_addr", 0)]
    tr += [ev_poll(), ev_w(KICK, 24)]
    # copyout chunks
    for chunk, dpu, rdma in zip(passes_meta["copyout"], v["copy_dpus"], v["copy_rdmas"]):
        tr += [ev_v(0xFFF04010, dpu), ev_v(0xFFF04090, v["flag"]), ev_v(0xFFF05020, rdma)]
        tr += [ev_src(0xFFF04030, "io_addr1", chunk["io_addend"]),
               ev_src(0xFFF05054, "internal_addr", home + chunk["io_addend"])]
        tr += [ev_poll(), ev_w(KICK, 24)]
    tr += [ev_poll()]
    return {"header": {"sub_base": 0x948, "version": 3, "entry": 0xAB48,
                       "exec_type": 1, "exec_params_sub": 0x90}, "trace": tr}


def run(cmd, log_path, check=True):
    res = subprocess.run(cmd, cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    out = res.stdout.decode("utf-8", "replace")
    Path(log_path).write_text("$ " + " ".join(str(x) for x in cmd) + "\n" + out)
    if check and res.returncode != 0:
        fail("command failed rc=%d: %s\n%s" % (res.returncode, " ".join(str(x) for x in cmd), out[-2000:]))
    return out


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
    ok = (p99 <= scale * 0.001 and tail == 0) if scale else (p99 == 0.0 and tail == 0)
    return {"n": int(ref.size), "reference_absmax": scale, "p99_abs": p99,
            "p99_budget": scale * 0.001, "p99_ratio": (p99 / scale if scale else 0.0),
            "tail_gt_1pct": tail, "ok": bool(ok)}


def main():
    p = load_prereg()
    man = manifest_maps(p)
    sh = p["shapes"]["S2"]
    der = p["derived_words"]["S2"]
    layout = p["layout"]
    assert sh["M"] == 528 and sh["K"] == 864 and sh["N"] == 576
    assert sh["A"] == 912384 and sh["O"] == 608256
    assert sh["internal"] == 1824768 and sh["internal_compact"] == 1520640
    assert sh["passes"] == [189, 189, 150] and sh["fallback_passes"] == [176, 176, 176]
    if len(der["copyout"]) != 5:
        fail("S2 expects 5 copyout chunks")

    # ---- common vectors ----
    load_geom = {4: hexint(der["load"]["dma2d_w4"]), 5: hexint(der["load"]["dma2d_w5"]),
                 6: hexint(der["load"]["dma2d_w6"]), 10: hexint(der["load"]["dma2d_w10"])}
    load_dpu = vec(0x40804411, 0xF8000000, load_geom, 32, "load_dpu", man)
    load_rdma_geom = {4: hexint(der["load"]["rdma_w4"]), 6: hexint(der["load"]["rdma_w6"]),
                      7: hexint(der["load"]["rdma_w7"]), 8: hexint(der["load"]["rdma_w8"])}
    load_rdma = vec(0x00440005, 0x800, load_rdma_geom, 28, "load_rdma", man)
    reorder_geom = {4: hexint(der["reorder"]["reorder_w4"]), 5: hexint(der["reorder"]["reorder_w5"]),
                    6: hexint(der["reorder"]["reorder_w6"]), 9: hexint(der["reorder"]["reorder_w9"]),
                    10: hexint(der["reorder"]["reorder_w10"]), 11: hexint(der["reorder"]["reorder_w11"])}
    reorder = vec(0x40804411, 0x18339CE7, reorder_geom, 32, "reorder", man)
    copy_dpus, copy_rdmas = [], []
    for chunk in der["copyout"]:
        dpu = vec(0x40802211, 0xF8000000, {5: hexint(chunk["w5_dup"])}, 32, "copy_dpu", man)
        rdma_geom = {6: hexint(chunk["rdma_w6"])}
        rdma = vec(0x00220005, 0x800, rdma_geom, 28, "copy_rdma", man)
        copy_dpus.append(dpu)
        copy_rdmas.append(rdma)
    table = DR.families()
    rdma_calls = []
    load_gen = gen_rdma(load_dpu, LOAD_SELECTOR, "40804411:0:440005,800,1,800", table, rdma_calls)
    if load_gen != load_rdma:
        fail("load RDMA rules differ from frozen derived_words")
    reorder_rdma = gen_rdma(reorder, LOAD_SELECTOR, "40804411:7:440005,800,1,800", table, rdma_calls)
    for lane, value in man[(0x00440005, 0x800)].items():
        if reorder_rdma[lane] != value:
            fail("reorder RDMA manifest mismatch lane %d" % lane)
    for chunk, dpu, rdma in zip(der["copyout"], copy_dpus, copy_rdmas):
        gen = gen_rdma(dpu, COPY_SELECTOR, "40802211:0:220005,800,1,800", table, rdma_calls)
        if gen != rdma:
            fail("copy RDMA rules differ from frozen copyout chunk")

    common = {"load_dpu": load_dpu, "load_rdma": load_rdma, "reorder": reorder,
              "reorder_rdma": reorder_rdma, "copy_dpus": copy_dpus, "copy_rdmas": copy_rdmas,
              "flag": [0, 0, 0, 0]}

    # ---- pass vectors; verify primary against frozen derived_words ----
    pass_sets = {}
    for name, _, plist, _, primary in VARIANTS:
        ps = []
        cum = 0
        for idx, Mp in enumerate(plist):
            ref_pc = der["passes"][idx]["cna_core"] if (primary and idx < len(der["passes"])) else None
            ref_g = der["passes"][idx]["gemm"] if (primary and idx < len(der["passes"])) else None
            pv = pass_vectors(Mp, M, man, cna_core=ref_pc, gemm=ref_g)
            ps.append(pv)
            cum += Mp
        if cum != M:
            fail("%s passes sum %d != %d" % (name, cum, M))
        pass_sets[name] = ps
    # geometry-valued key probe for gemm RDMA: never called, not allowlisted
    probe = []
    for pv in pass_sets["main_189"]:
        key = DR.family_key(pv["gemm"], [0x22000E, 0x800, 0x40000008, 0x800])
        probe.append({"M_pass": pv["M_pass"], "key": key,
                      "in_rule_table": key in table,
                      "geometry_free_allowlisted": key in GEOMETRY_FREE_RDMA_KEYS})
        if key in GEOMETRY_FREE_RDMA_KEYS:
            fail("gemm geometry-valued key unexpectedly allowlisted: %s" % key)
    if len(rdma_calls) != 7 or set(rdma_calls) != GEOMETRY_FREE_RDMA_KEYS:
        fail("unexpected RDMA key usage: %s" % sorted(set(rdma_calls)))
    if "40802290" in " ".join(rdma_calls):
        fail("geometry-valued gemm key was used")

    # ---- data / weights / refs ----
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
    refs = {"W1_X1": ref(X1, W1), "W1_X2": ref(X2, W1), "W2_X3": ref(X3, W2), "W1_X3": ref(X3, W1)}
    for nm, arr in refs.items():
        np.save(HERE / "refs" / ("ref_" + nm + ".npy"), arr)
    sim = {}
    for nm in ("W1_X1", "W1_X2", "W2_X3", "W1_X3"):
        sim[nm] = strict_metric(refs[nm].astype(np.float16).astype(np.float64), refs[nm])
        if not sim[nm]["ok"]:
            fail("simulated FP16 strict failed for %s: %s" % (nm, sim[nm]))
    neg_diff = np.abs(refs["W2_X3"] - refs["W1_X3"])
    neg_scale = float(np.abs(refs["W1_X3"]).max())
    neg_dev = {"p99_abs": float(np.quantile(neg_diff, 0.99)), "max_abs": float(neg_diff.max()),
               "p99_over_ref_scale": float(np.quantile(neg_diff, 0.99) / neg_scale),
               "threshold": 0.10,
               "clearly_different": bool(np.quantile(neg_diff, 0.99) > 0.10 * neg_scale)}
    if not neg_dev["clearly_different"]:
        fail("negative is not clearly different")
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
            fail("weight roundtrip %s" % nm)

    # ---- build variants ----
    py = sys.executable
    variant_results = {}
    for name, layout_name, plist, internal, primary in VARIANTS:
        vd = HERE / name
        staging = sh["A"] if layout_name == "main" else sh["O"]
        home = sh["O"]
        plan = build_plan({**common, **{}}, staging, home, pass_sets[name], {"copyout": der["copyout"]})
        tr = plan["trace"]
        kicks = [e["value"] for e in tr if e.get("kind") == "w" and e["addr"] == KICK]
        polls = [e for e in tr if e.get("kind") == "poll"]
        if not (len(tr) == 98 and kicks == [24, 13, 13, 13, 24, 24, 24, 24, 24, 24] and len(polls) == 11):
            fail("%s plan shape mismatch: events=%d kicks=%s polls=%d" % (name, len(tr), kicks, len(polls)))
        (vd / "plan.json").write_text(json.dumps(plan, indent=1))
        shell = vd / "shell.rknn"
        run([py, "tools/rk1828_min_container_matmul.py", "--rows", str(M), "--k", str(K),
             "--n", str(N), "--weight-bytes", str(sh["weight_size"]),
             "--command-bytes", str(COMMAND_BYTES), "--internal", str(internal), "--out", str(shell)],
            HERE / "logs" / ("shell_%s.log" % name))
        run([py, "tools/rk1828_emit_minconv.py", "--trace", str(vd / "plan.json"), "--model", str(shell),
             "--out", str(vd / "s2.rknn"), "--code-sub", "0xa7a8",
             "--replace-code-region", "--vector", "--bounded-poll", "--runtime-branch",
             "--mailbox-sub", "0x0", "--gate-closed-record", "--sub-base", "0x898", "--no-verify"],
            HERE / "logs" / ("emit_%s_device.log" % name))
        out = run([py, "tools/rk1828_emit_minconv.py", "--trace", str(vd / "plan.json"), "--model", str(shell),
                   "--out", str(vd / "s2_replay.rknn"), "--code-sub", "0xa7a8",
                   "--replace-code-region", "--vector", "--sub-base", "0x898",
                   "--no-mailbox-tail", "--verify-src"],
                  HERE / "logs" / ("emit_%s_replay.log" % name))
        if "self_check=pass" not in out:
            fail("%s replay self-check did not pass" % name)
        out = run([py, "tools/rk1828_footprint_check.py", "--plan", str(vd / "plan.json"),
                   "--model", str(vd / "s2.rknn"), "--json", str(vd / "footprint.json")],
                  HERE / "logs" / ("footprint_%s.log" % name))
        if "ACCEPT" not in out:
            fail("%s footprint not accepted" % name)
        variant_results[name] = {
            "layout": layout_name, "passes": plist, "internal": internal, "primary": primary,
            "events": len(tr), "kicks": kicks, "polls": len(polls),
            "container_sha256": sha256(vd / "s2.rknn"),
            "replay_sha256": sha256(vd / "s2_replay.rknn"),
            "plan_sha256": sha256(vd / "plan.json"),
            "footprint": "ACCEPT", "emitter_self_check": "pass",
        }

    # ---- v2 freezes S1 tail addend (from frozen prereg candidate; no device) ----
    s1_tail = {
        "status": "FROZEN_IN_V2_FOR_LATER_S1_WINDOW (not executed)",
        "source": "results/2026-12-14-generate-prereg/prereg.json:tail_addend_candidates (3-point fit)",
        "scope": "K=N=64 4-row load tail; S1=92; N=64 only; no extrapolation to other N",
        "src_formula": "(M-4)*32", "dst_formula": "2*O - 512 = 4*N*(M-2)",
        "evidence_M": [68, 100, 108],
        "observations": {"M68": {"src": 2048, "dst": 16896}, "M100": {"src": 3072, "dst": 25088},
                          "M108": {"src": 3328, "dst": 27136}},
        "S1": p["tail_addend_candidates"]["S1"],
        "note": "E4 (M=116/196) not needed unless S1 window shows this 3-point fit is insufficient",
    }
    (HERE / "S1-tail-addend-v2.json").write_text(json.dumps(s1_tail, indent=1))

    generation = {
        "shape": {"M": M, "K": K, "N": N}, "seeds": SEEDS,
        "rng": "numpy.random.RandomState(seed).randn", "scale": SCALE, "dtype": "float16",
        "reference_method": "float64 matmul of FP16-rounded X and W; device output FP16 readback",
        "strict_metric": "C-1143 strict: p99(|got-ref|) <= 0.001*max|ref| and count(|diff|>0.01*max|ref|)==0",
        "simulated_fp16_strict": sim, "negative_deviation_W2X3_vs_W1X3": neg_dev,
        "command_bytes": COMMAND_BYTES, "command_bytes_basis": "capacity constant 0x1F000",
    }
    (HERE / "generation.json").write_text(json.dumps(generation, indent=1))
    protocol = {
        "window": 2, "shape": "S2", "prereg": "v2 (this directory, frozen before device)",
        "primary": "main_189", "primary_container": "main_189/s2.rknn",
        "fallbacks": ["main_176 (pass-size fallback only)", "compact_189 (layout fallback)",
                      "compact_176 (both fallbacks)"],
        "calls": [
            {"id": "pos_X1_r1", "kind": "positive", "weight": "weights/W1.weight", "input": "data/X1.bin", "reference": "refs/ref_W1_X1.npy"},
            {"id": "pos_X1_r2", "kind": "positive", "weight": "weights/W1.weight", "input": "data/X1.bin", "reference": "refs/ref_W1_X1.npy"},
            {"id": "pos_X2_r1", "kind": "positive", "weight": "weights/W1.weight", "input": "data/X2.bin", "reference": "refs/ref_W1_X2.npy"},
            {"id": "pos_X2_r2", "kind": "positive", "weight": "weights/W1.weight", "input": "data/X2.bin", "reference": "refs/ref_W1_X2.npy"},
            {"id": "neg_X3", "kind": "negative", "weight": "weights/W2.weight", "input": "data/X3.bin", "reference": "refs/ref_W2_X3.npy", "deviate_from": "refs/ref_W1_X3.npy"},
        ],
        "input_fill_hex": "0xA5",
        "health": "one health_check pre and one post inside the same device lock",
        "positive_rule": "each of 4 strict; same input two outputs bitwise identical",
        "negative_rule": "strict vs W2*X3 and p99(|W2*X3-W1*X3|) > 0.10*max|W1*X3|",
        "failure_attribution": {
            "whole_block_misalignment_or_missing_fixed_row_block": "blame the 32 B/row (16-col panel) per-pass stride; it was validated only on the 85-row pass, not on the 189-row pass",
            "whole_pass_no_output": "blame whether the 189-row pass is accepted by the hardware",
        },
        "rdma_rule_fail_closed": {
            "allowlist": sorted(GEOMETRY_FREE_RDMA_KEYS),
            "used_keys": sorted(set(rdma_calls)),
            "geometry_valued_keys_hit": [],
            "note": "gemm DPU w4 low half = M_pass-1 would be geometry-valued; no RDMA is generated for gemm; any non-allowlisted key fails closed",
        },
    }
    (HERE / "window2_protocol.json").write_text(json.dumps(protocol, indent=1))
    selfcheck = {
        "prereg_sha256": PREREG_SHA, "shape": SHAPE,
        "manifest_fail_closed": True,
        "rdma_rule_keys_used": sorted(set(rdma_calls)),
        "rdma_geometry_free_allowlist": sorted(GEOMETRY_FREE_RDMA_KEYS),
        "gemm_geometry_valued_key_probe": probe,
        "pass_formula_check": "main_189 matches frozen derived_words; fallback sums 528",
        "variants": variant_results,
        "weight_roundtrip": "W1+W2 exact",
        "simulated_fp16_strict_pass": all(x["ok"] for x in sim.values()),
        "negative_clearly_different": neg_dev["clearly_different"],
    }
    (HERE / "selfcheck.json").write_text(json.dumps(selfcheck, indent=1))
    print(json.dumps(selfcheck, indent=1))


if __name__ == "__main__":
    main()
