#!/usr/bin/env python3
"""Window 3: one S2 diagnostic call; conditionally run frozen main_176 fallback.

Orchestration only: uses existing rknn3_generic_runner, rk1828_onboard.health_check and
tools/rk1828_decode_scratch.py.  Must run under tools/rk1828_device_lock.py with
--purpose "S2 window3 diag".
"""
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
S2 = HERE.parent
ROOT = S2.parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import rk1828_onboard as ONB  # noqa: E402

DEV = S2 / "device3"
RUNNER = S2 / "bin" / "rknn3_generic_runner"
LOCK = os.environ.get("RK1828_DEVICE_LOCK", "/tmp/rk1828-device.lock")
PURPOSE = "S2 window3 diag"
DEVICE_NODE = "/dev/pcie-rkep-0000:02:00.0"
PROTOCOL = HERE / "window3_protocol.json"
SHAPE = (1, 528, 576)
IN_BYTES = 528 * 864 * 2
OUT_BYTES = 528 * 576 * 2


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def verify_frozen():
    for base in (S2, HERE):
        lines = (base / "SHA256SUMS").read_text().splitlines()
        bad = []
        for line in lines:
            if not line.strip():
                continue
            h, rel = line.split(None, 1)
            rel = rel.strip()
            p = ROOT / rel
            if not p.exists() or sha(p) != h:
                bad.append(rel)
        if bad:
            raise SystemExit("frozen hash mismatch in %s: %s" % (base, bad))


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


def run_runner(model, weight, inp, outdir, fill_hex):
    outdir.mkdir(parents=True)
    cmd = [str(RUNNER), "--model", str(model), "--weight", str(weight),
           "--inputs", str(inp), "--out-dir", str(outdir),
           "--core-mask", "0x1", "--stages", "1", "--input-fill", fill_hex]
    t0 = time.time()
    try:
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=120)
        stdout = p.stdout.decode("utf-8", "replace")
        rc, timed_out = p.returncode, False
    except subprocess.TimeoutExpired as e:
        stdout = (e.stdout or b"").decode("utf-8", "replace") if isinstance(e.stdout, bytes) else str(e.stdout or "")
        rc, timed_out = None, True
    (outdir / "runner.log").write_text("$ " + " ".join(cmd) + "\n" + stdout)
    return {"cmd": cmd, "rc": rc, "timed_out": timed_out, "wall_s": round(time.time() - t0, 3),
            "stdout_tail": stdout[-1500:]}


def load_output(outdir):
    native = json.load(open(outdir / "native.json"))
    out = native["outputs"][0]
    raw = (outdir / "output-0.bin").read_bytes()
    shape = [int(x) for x in out["shape"]]
    meta_ok = (native.get("api_run_ret") == 0 and native.get("input_fill") == 165
               and native.get("n_input") == 1 and native.get("n_output") == 1
               and native["inputs"][0].get("aligned_size") == IN_BYTES
               and native["inputs"][0].get("source_bytes") == IN_BYTES
               and out.get("dtype") == 1 and out.get("aligned_size") == OUT_BYTES
               and shape == list(SHAPE))
    return native, raw, shape, meta_ok


def main():
    if DEV.exists() and (DEV / "window3_result.json").exists():
        raise SystemExit("device3/window3_result.json already exists; refusing to overwrite")
    DEV.mkdir(parents=True, exist_ok=True)
    verify_frozen()
    protocol = json.load(open(PROTOCOL))
    lock_text = Path(LOCK).read_text(errors="replace").strip() if os.path.exists(LOCK) else ""
    result = {
        "window": 3, "purpose": PURPOSE,
        "lock_file": LOCK, "lock_text_while_held": lock_text,
        "device_node": DEVICE_NODE, "device_node_exists": os.path.exists(DEVICE_NODE),
        "device_nodes": sorted(str(p) for p in Path("/dev").glob("pcie-rkep*")),
        "protocol_sha256": sha(PROTOCOL),
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "diag_ok": False, "decision": None, "fallback_ran": False,
        "fallback_window_pass": None,
    }
    if ("purpose=" + PURPOSE) not in lock_text:
        result["error"] = "not under expected device lock: %r" % lock_text
        (DEV / "window3_result.json").write_text(json.dumps(result, indent=1))
        return 2
    if not os.path.exists(DEVICE_NODE):
        result["error"] = "device node missing: %s" % DEVICE_NODE
        (DEV / "window3_result.json").write_text(json.dumps(result, indent=1))
        return 2
    result["health_assets"] = {
        "model": ONB.HEALTH_MODEL, "model_sha256": sha(Path(ONB.HEALTH_MODEL)),
        "weight": ONB.HEALTH_WEIGHT, "weight_sha256": sha(Path(ONB.HEALTH_WEIGHT)),
        "input": ONB.HEALTH_INPUT, "input_sha256": sha(Path(ONB.HEALTH_INPUT)),
        "oracle": ONB.HEALTH_ORACLE,
    }
    try:
        result["health_pre"] = ONB.health_check(str(DEV), "pre")
    except SystemExit as e:
        result["error"] = "health pre failed: %s" % e
        (DEV / "window3_result.json").write_text(json.dumps(result, indent=1))
        return 1

    # ---- single diagnostic call ----
    diag_cfg = protocol["diagnostic"]
    diag_dir = DEV / "diag_call"
    diag_rec = {"container": diag_cfg["container"], "container_sha256": sha(S2 / diag_cfg["container"]),
                "weight_sha256": sha(S2 / diag_cfg["weight"]), "input_sha256": sha(S2 / diag_cfg["input"])}
    r = run_runner(S2 / diag_cfg["container"], S2 / diag_cfg["weight"], S2 / diag_cfg["input"], diag_dir,
                   diag_cfg["input_fill_hex"])
    diag_rec["runner"] = r
    device_ok = r["rc"] == 0 and not r["timed_out"]
    if device_ok:
        try:
            native, raw, shape, meta_ok = load_output(diag_dir)
            diag_rec["native"] = {k: native.get(k) for k in ("api_run_ret", "input_fill", "elapsed_us", "n_input", "n_output")}
            diag_rec["meta_ok"] = bool(meta_ok)
            diag_rec["output_sha256"] = hashlib.sha256(raw).hexdigest()
            diag_rec["sentinel_byte_count"] = int(sum(1 for b in raw if b == int(diag_cfg["input_fill_hex"], 16)))
            arr = np.frombuffer(raw, dtype="<f2").reshape(SHAPE)
            np.save(diag_dir / "output.npy", arr)
            dec = subprocess.run([sys.executable, str(ROOT / "tools/rk1828_decode_scratch.py"),
                                  str(diag_dir / "output.npy"), "--json", str(diag_dir / "scratch.json")],
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            (diag_dir / "decode.log").write_bytes(dec.stdout)
            if dec.returncode != 0:
                diag_rec["error"] = "scratch decode failed rc=%d" % dec.returncode
                device_ok = False
            else:
                scratch = json.load(open(diag_dir / "scratch.json"))
                w = scratch["words"]
                reason, stage = w.get("reason"), w.get("stage")
                ring = [{"slot": i, "raw": w.get("poll_raw%d" % i), "iters": w.get("poll_it%d" % i)}
                        for i in range(6)]
                slot = (stage - 1) % 6 if isinstance(stage, int) and stage >= 1 else None
                diag_rec["scratch"] = {"words": w, "words_hex": scratch["words_hex"], "ring": ring,
                                       "failing_poll_ring_slot": slot,
                                       "failing_poll_ring": ring[slot] if slot is not None else None}
                if reason == 2 and stage in (1, 2):
                    decision = "poll1_or_load"
                elif reason == 2 and stage == 3:
                    decision = "gemm_pass1"
                elif reason == 2 and stage in (4, 5):
                    decision = "gemm_pass2_or_3"
                elif reason == 2 and stage is not None and stage >= 6:
                    decision = "reorder_or_copyout"
                elif reason == 4:
                    decision = "completed_all_polls"
                elif reason == 1:
                    decision = "fault_sample"
                else:
                    decision = "unknown"
                result["decision"] = decision
                result["decision_rule"] = protocol["decision_mapping"].get(decision)
                diag_rec["decision"] = decision
                if not meta_ok:
                    diag_rec["error"] = "unexpected tensor metadata"
                    device_ok = False
        except Exception as e:
            diag_rec["error"] = "diagnostic output parse failed: %s" % e
            device_ok = False
    else:
        diag_rec["error"] = "runner timeout" if r["timed_out"] else "runner rc=%s" % r["rc"]
    result["diagnostic"] = diag_rec
    result["diag_ok"] = bool(device_ok and result.get("decision") is not None)
    result["diag_output_contract"] = {
        "shape": list(SHAPE), "dtype": "float16", "aligned_size": OUT_BYTES,
        "note": "diagnostic block overwrites the first 112 bytes of the output window; not a numeric test",
    }

    # ---- conditional fallback main_176 only if gemm_pass1 ----
    if result["diag_ok"] and result["decision"] == "gemm_pass1":
        result["fallback_ran"] = True
        try:
            result["health_mid"] = ONB.health_check(str(DEV), "mid")
        except SystemExit as e:
            result["health_error"] = str(e)
            (DEV / "window3_result.json").write_text(json.dumps(result, indent=1))
            return 1
        fcfg = protocol["fallback_176"]
        fbase = DEV / "main176"
        calls = [
            ("pos_X1_r1", "positive", "data/X1.bin", fcfg["weight"], fcfg["refs"]["X1"], None),
            ("pos_X1_r2", "positive", "data/X1.bin", fcfg["weight"], fcfg["refs"]["X1"], None),
            ("pos_X2_r1", "positive", "data/X2.bin", fcfg["weight"], fcfg["refs"]["X2"], None),
            ("pos_X2_r2", "positive", "data/X2.bin", fcfg["weight"], fcfg["refs"]["X2"], None),
            ("neg_X3", "negative", "data/X3.bin", fcfg["negative_weight"],
             fcfg["refs"]["X3_w2"], fcfg["refs"]["X3_w1"]),
        ]
        fallback = {"container": fcfg["container"], "container_sha256": sha(S2 / fcfg["container"]),
                    "calls": [], "positive_pairs": {}, "window_pass": False}
        failure = None
        for cid, kind, inp_rel, w_rel, ref_rel, dev_ref_rel in calls:
            od = fbase / cid
            r = run_runner(S2 / fcfg["container"], S2 / w_rel, S2 / inp_rel, od, fcfg["input_fill_hex"])
            rec = {"id": cid, "kind": kind, "runner": r,
                   "weight_sha256": sha(S2 / w_rel), "input_sha256": sha(S2 / inp_rel),
                   "reference_sha256": sha(S2 / ref_rel)}
            if r["timed_out"] or r["rc"] != 0:
                rec["error"] = "runner failure"
                fallback["calls"].append(rec); failure = cid; break
            native, raw, shape, meta_ok = load_output(od)
            rec["native"] = {k: native.get(k) for k in ("api_run_ret", "input_fill", "elapsed_us")}
            rec["meta_ok"] = bool(meta_ok)
            rec["output_sha256"] = hashlib.sha256(raw).hexdigest()
            rec["sentinel_not_all"] = any(b != int(fcfg["input_fill_hex"], 16) for b in raw)
            if not meta_ok:
                rec["error"] = "metadata mismatch"
                fallback["calls"].append(rec); failure = cid; break
            got = np.frombuffer(raw, dtype="<f2").astype(np.float64).reshape(SHAPE)
            np.save(od / "output.npy", got.astype(np.float16))
            rec["strict"] = strict_metric(got, np.load(S2 / ref_rel))
            rec["finite"] = bool(np.isfinite(got).all())
            if dev_ref_rel:
                dref = np.load(S2 / dev_ref_rel)
                diff = np.abs(got - dref); scale = float(np.abs(dref).max())
                rec["deviation_vs_W1X3"] = {"p99_over_ref_scale": float(np.quantile(diff, 0.99) / scale),
                                            "threshold": 0.10,
                                            "clearly_different": bool(np.quantile(diff, 0.99) > 0.10 * scale)}
            fallback["calls"].append(rec)
        by = {c["id"]: c for c in fallback["calls"]}
        for x in ("X1", "X2"):
            a, b = by.get("pos_%s_r1" % x), by.get("pos_%s_r2" % x)
            if a and b:
                fallback["positive_pairs"][x] = {
                    "bitwise_identical": a.get("output_sha256") == b.get("output_sha256"),
                    "sha_r1": a.get("output_sha256"), "sha_r2": b.get("output_sha256"),
                }
        pos = [c for c in fallback["calls"] if c["kind"] == "positive"]
        neg = by.get("neg_X3")
        pos_ok = (len(pos) == 4 and all(c.get("strict", {}).get("ok") and c.get("finite") and c.get("meta_ok") and c.get("sentinel_not_all") for c in pos))
        pairs_ok = len(fallback["positive_pairs"]) == 2 and all(v["bitwise_identical"] for v in fallback["positive_pairs"].values())
        neg_ok = bool(neg and neg.get("strict", {}).get("ok") and neg.get("finite") and neg.get("meta_ok") and neg.get("sentinel_not_all") and neg.get("deviation_vs_W1X3", {}).get("clearly_different"))
        fallback["checks"] = {"positive": pos_ok, "pairs": pairs_ok, "negative": neg_ok, "no_failure": failure is None}
        fallback["window_pass"] = bool(all(fallback["checks"].values()))
        result["fallback_176"] = fallback
        result["fallback_window_pass"] = fallback["window_pass"]
    else:
        result["fallback_skipped_reason"] = result.get("decision") or "diag_failed"

    try:
        result["health_post"] = ONB.health_check(str(DEV), "post")
    except SystemExit as e:
        result["health_error"] = str(e)
        result["error"] = "health post failed"
        result["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        (DEV / "window3_result.json").write_text(json.dumps(result, indent=1))
        return 1
    result["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    (DEV / "window3_result.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))
    return 0 if result["diag_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
