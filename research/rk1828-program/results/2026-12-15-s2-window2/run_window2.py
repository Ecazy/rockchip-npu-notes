#!/usr/bin/env python3
"""Window 2 (S2, main layout 189/189/150) device protocol, frozen before execution.

Must be launched under tools/rk1828_device_lock.py --purpose "S2 window2 main".
All device calls (health pre, 4 positive calls, 1 negative call, health post) run inside
that single lock.  The output buffer is pre-filled with 0xA5 by the generic runner.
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
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import rk1828_onboard as ONB  # noqa: E402

DEV = HERE / "device"
RUNNER = HERE / "bin" / "rknn3_generic_runner"
MODEL = HERE / "main_189" / "s2.rknn"
PROTOCOL = HERE / "window2_protocol.json"
LOCK = os.environ.get("RK1828_DEVICE_LOCK", "/tmp/rk1828-device.lock")
PURPOSE = "S2 window2 main"
DEVICE_NODE = "/dev/pcie-rkep-0000:02:00.0"


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def strict_metric(got, ref):
    got = np.asarray(got, dtype=np.float64)
    ref = np.asarray(ref, dtype=np.float64)
    diff = np.abs(got - ref)
    scale = float(np.abs(ref).max())
    p99 = float(np.quantile(diff, 0.99))
    tail = int(np.count_nonzero(diff > scale * 0.01)) if scale else int(np.count_nonzero(diff > 0))
    ok = (p99 <= scale * 0.001 and tail == 0) if scale else (p99 == 0.0 and tail == 0)
    return {"n": int(ref.size), "reference_absmax": scale, "p99_abs": p99,
            "p99_budget": scale * 0.001,
            "p99_ratio": (p99 / scale if scale else 0.0),
            "tail_gt_1pct": tail, "ok": bool(ok)}


def verify_frozen():
    lines = (HERE / "SHA256SUMS").read_text().splitlines()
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
        raise SystemExit("frozen artifact hash mismatch: %s" % bad)


def write_result(result):
    DEV.mkdir(parents=True, exist_ok=True)
    (DEV / "window2_result.json").write_text(json.dumps(result, indent=1))


def main():
    if DEV.exists() and (DEV / "window2_result.json").exists():
        raise SystemExit("device/window2_result.json already exists; refusing to overwrite")
    DEV.mkdir(parents=True, exist_ok=True)
    verify_frozen()
    protocol = json.load(open(PROTOCOL))
    lock_text = Path(LOCK).read_text(errors="replace").strip() if os.path.exists(LOCK) else ""
    device_nodes = sorted(str(p) for p in Path("/dev").glob("pcie-rkep*"))
    result = {
        "window": 2, "shape": "S2", "layout": "main", "primary_variant": "main_189",
        "container": str(MODEL.relative_to(ROOT)),
        "container_sha256": sha(MODEL),
        "runner": str(RUNNER.relative_to(ROOT)), "runner_sha256": sha(RUNNER),
        "lock_file": LOCK, "lock_text_while_held": lock_text,
        "device_node": DEVICE_NODE, "device_node_exists": os.path.exists(DEVICE_NODE),
        "device_nodes": device_nodes,
        "protocol_sha256": sha(PROTOCOL),
        "failure_attribution": protocol.get("failure_attribution"),
        "rdma_rule_fail_closed": protocol.get("rdma_rule_fail_closed"),
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "calls": [], "positive_pairs": {}, "negative": None, "window_pass": False,
    }
    if ("purpose=" + PURPOSE) not in lock_text:
        result["error"] = "not running under the expected device lock: %r" % lock_text
        write_result(result)
        return 2
    if not os.path.exists(DEVICE_NODE):
        result["error"] = "device node missing: %s" % DEVICE_NODE
        write_result(result)
        return 2

    # health assets (recorded)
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
        write_result(result)
        return 1

    device_failure = None
    for call in protocol["calls"]:
        cid = call["id"]
        outdir = DEV / cid
        if outdir.exists():
            device_failure = "call directory exists: %s" % cid
            break
        outdir.mkdir(parents=True)
        weight = HERE / call["weight"]
        inp = HERE / call["input"]
        ref = HERE / call["reference"]
        cmd = [str(RUNNER), "--model", str(MODEL), "--weight", str(weight),
               "--inputs", str(inp), "--out-dir", str(outdir),
               "--core-mask", "0x1", "--stages", "1", "--input-fill", protocol["input_fill_hex"]]
        t0 = time.time()
        try:
            proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=120)
            stdout = proc.stdout.decode("utf-8", "replace")
            rc, timed_out = proc.returncode, False
        except subprocess.TimeoutExpired as e:
            stdout = (e.stdout or b"").decode("utf-8", "replace") if isinstance(e.stdout, bytes) else str(e.stdout or "")
            rc, timed_out = None, True
        wall = time.time() - t0
        (outdir / "runner.log").write_text("$ " + " ".join(cmd) + "\n" + stdout)
        rec = {"id": cid, "kind": call["kind"], "weight": call["weight"],
               "weight_sha256": sha(weight), "input": call["input"], "input_sha256": sha(inp),
               "reference": call["reference"], "reference_sha256": sha(ref),
               "cmd": cmd, "rc": rc, "timed_out": timed_out, "wall_s": round(wall, 3)}
        if timed_out or rc != 0:
            rec["error"] = "runner timeout" if timed_out else "runner rc=%s" % rc
            rec["stdout_tail"] = stdout[-2000:]
            result["calls"].append(rec)
            device_failure = "%s: %s" % (cid, rec["error"])
            break
        native_path = outdir / "native.json"
        out_path = outdir / "output-0.bin"
        if not native_path.exists() or not out_path.exists():
            rec["error"] = "native.json or output-0.bin missing"
            result["calls"].append(rec)
            device_failure = "%s: missing output files" % cid
            break
        native = json.load(open(native_path))
        out = native["outputs"][0]
        inp_meta = native["inputs"][0]
        aligned = int(out["aligned_size"])
        shape = [int(x) for x in out["shape"]]
        raw = out_path.read_bytes()
        rec.update({
            "native": {"api_run_ret": native.get("api_run_ret"),
                       "input_fill": native.get("input_fill"),
                       "elapsed_us": native.get("elapsed_us"),
                       "n_input": native.get("n_input"), "n_output": native.get("n_output"),
                       "input_aligned_size": inp_meta.get("aligned_size"),
                       "input_source_bytes": inp_meta.get("source_bytes"),
                       "output_dtype": out.get("dtype"), "output_layout": out.get("layout"),
                       "output_shape": shape, "output_aligned_size": aligned},
            "output_sha256": hashlib.sha256(raw).hexdigest(),
            "output_bytes": len(raw),
            "sentinel_byte_count": int(sum(1 for b in raw if b == int(protocol["input_fill_hex"], 16))),
            "sentinel_not_all": bool(any(b != int(protocol["input_fill_hex"], 16) for b in raw)),
        })
        input_after = outdir / "input-after-0.bin"
        if input_after.exists():
            rec["input_after_sha256"] = sha(input_after)
            rec["input_after_matches_source"] = bool(input_after.read_bytes() == inp.read_bytes())
        ok_meta = (native.get("api_run_ret") == 0 and native.get("input_fill") == 165
                   and native.get("n_input") == 1 and native.get("n_output") == 1
                   and inp_meta.get("aligned_size") == 528 * 864 * 2
                   and inp_meta.get("source_bytes") == 528 * 864 * 2
                   and aligned == 528 * 576 * 2 and shape == [1, 528, 576]
                   and out.get("dtype") == 1)
        rec["meta_ok"] = bool(ok_meta)
        if not ok_meta:
            rec["error"] = "unexpected tensor metadata"
            result["calls"].append(rec)
            device_failure = "%s: metadata mismatch" % cid
            break
        got = np.frombuffer(raw, dtype="<f2").astype(np.float64).reshape(1, 528, 576)
        np.save(outdir / "output.npy", got.astype(np.float16))
        ref_arr = np.load(ref)
        rec["strict"] = strict_metric(got, ref_arr)
        rec["finite"] = bool(np.isfinite(got).all())
        rec["max_abs"] = float(np.abs(got - ref_arr).max())
        if call["kind"] == "negative" and call.get("deviate_from"):
            dev_ref = np.load(HERE / call["deviate_from"])
            diff = np.abs(got - dev_ref)
            scale = float(np.abs(dev_ref).max())
            rec["deviation_vs_W1X3"] = {
                "reference": call["deviate_from"],
                "max_abs": float(diff.max()),
                "p99_abs": float(np.quantile(diff, 0.99)),
                "p99_over_ref_scale": float(np.quantile(diff, 0.99) / scale),
                "threshold": 0.10,
                "clearly_different": bool(np.quantile(diff, 0.99) > 0.10 * scale),
            }
        result["calls"].append(rec)
        if call["kind"] == "negative":
            result["negative"] = cid

    # health post always runs after any attempted device call
    try:
        result["health_post"] = ONB.health_check(str(DEV), "post")
    except SystemExit as e:
        result["health_error"] = str(e)
        result["error"] = "health post failed"
        write_result(result)
        return 1

    calls = {c["id"]: c for c in result["calls"]}
    pos = [c for c in result["calls"] if c["kind"] == "positive"]
    # positive 2x2: X1 two runs, X2 two runs
    for x in ("X1", "X2"):
        ids = ["pos_%s_r1" % x, "pos_%s_r2" % x]
        if all(i in calls for i in ids):
            a, b = calls[ids[0]], calls[ids[1]]
            same = (a.get("output_sha256") == b.get("output_sha256")
                    and a.get("output_bytes") == b.get("output_bytes"))
            result["positive_pairs"][x] = {
                "r1": ids[0], "r2": ids[1], "bitwise_identical": bool(same),
                "sha_r1": a.get("output_sha256"), "sha_r2": b.get("output_sha256"),
            }
    neg = calls.get("neg_X3")
    result["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    result["device_failure"] = device_failure
    positive_ok = (len(pos) == 4 and all(c.get("strict", {}).get("ok") and c.get("finite")
                                         and c.get("meta_ok") and c.get("sentinel_not_all")
                                         for c in pos))
    pairs_ok = (len(result["positive_pairs"]) == 2 and
                all(v["bitwise_identical"] for v in result["positive_pairs"].values()))
    negative_ok = bool(neg and neg.get("strict", {}).get("ok") and neg.get("finite")
                       and neg.get("meta_ok") and neg.get("sentinel_not_all")
                       and neg.get("deviation_vs_W1X3", {}).get("clearly_different"))
    health_ok = (result.get("health_pre", {}).get("ok") is True
                 and result.get("health_post", {}).get("ok") is True)
    result["checks"] = {"health": health_ok, "positive_strict_and_meta": positive_ok,
                        "positive_pairs_bitwise": pairs_ok, "negative": negative_ok,
                        "no_device_failure": device_failure is None}
    result["window_pass"] = bool(all(result["checks"].values()))
    write_result(result)
    print(json.dumps({"window_pass": result["window_pass"], "checks": result["checks"],
                      "calls": [{k: c.get(k) for k in ("id", "rc", "meta_ok", "sentinel_not_all",
                                                       "strict", "deviation_vs_W1X3")} for c in result["calls"]],
                      "positive_pairs": result["positive_pairs"]}, indent=1))
    return 0 if result["window_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
