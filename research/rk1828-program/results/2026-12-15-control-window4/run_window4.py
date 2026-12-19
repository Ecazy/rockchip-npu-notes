#!/usr/bin/env python3
"""Window 4: approved control window (S0 diagnostic control + vendor 512x576x128 reference).

Orchestration only; uses the frozen generic runner, rk1828_onboard.health_check and
tools/rk1828_decode_scratch.py.  Must run under tools/rk1828_device_lock.py with
--purpose "control window4 s0diag+vendor512".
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
LOCK = os.environ.get("RK1828_DEVICE_LOCK", "/tmp/rk1828-device.lock")
PURPOSE = "control window4 s0diag+vendor512"
DEVICE_NODE = "/dev/pcie-rkep-0000:02:00.0"
PROTOCOL = HERE / "window4_protocol.json"


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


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
        raise SystemExit("frozen hash mismatch: %s" % bad)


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


def load_native(outdir, expected_in, expected_out, in_bytes, out_bytes):
    native = json.load(open(outdir / "native.json"))
    inp = native["inputs"][0]
    out = native["outputs"][0]
    raw = (outdir / "output-0.bin").read_bytes()
    shape = [int(x) for x in out["shape"]]
    meta_ok = (native.get("api_run_ret") == 0 and native.get("input_fill") == 165
               and native.get("n_input") == 1 and native.get("n_output") == 1
               and inp.get("dtype") == 1 and inp.get("layout") == 0
               and inp.get("aligned_size") == in_bytes
               and inp.get("source_bytes") == in_bytes
               and inp.get("shape") == list(expected_in)
               and out.get("dtype") == 1 and out.get("layout") == 0
               and out.get("aligned_size") == out_bytes
               and shape == list(expected_out))
    return native, raw, shape, meta_ok


def main():
    if DEV.exists() and (DEV / "window4_result.json").exists():
        raise SystemExit("device/window4_result.json already exists; refusing to overwrite")
    DEV.mkdir(parents=True, exist_ok=True)
    verify_frozen()
    protocol = json.load(open(PROTOCOL))
    lock_text = Path(LOCK).read_text(errors="replace").strip() if os.path.exists(LOCK) else ""
    result = {
        "window": 4,
        "name": protocol["name"],
        "purpose": PURPOSE,
        "lock_file": LOCK,
        "lock_text_while_held": lock_text,
        "device_node": DEVICE_NODE,
        "device_node_exists": os.path.exists(DEVICE_NODE),
        "device_nodes": sorted(str(p) for p in Path("/dev").glob("pcie-rkep*")),
        "protocol_sha256": sha(PROTOCOL),
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "s0_diag": None,
        "vendor_512": None,
        "window_complete": False,
    }
    if ("purpose=" + PURPOSE) not in lock_text:
        result["error"] = "not under expected device lock: %r" % lock_text
        (DEV / "window4_result.json").write_text(json.dumps(result, indent=1))
        return 2
    if not os.path.exists(DEVICE_NODE):
        result["error"] = "device node missing: %s" % DEVICE_NODE
        (DEV / "window4_result.json").write_text(json.dumps(result, indent=1))
        return 2

    result["health_assets"] = {
        "model": ONB.HEALTH_MODEL, "model_sha256": sha(Path(ONB.HEALTH_MODEL)),
        "weight": ONB.HEALTH_WEIGHT, "weight_sha256": sha(Path(ONB.HEALTH_WEIGHT)),
        "input": ONB.HEALTH_INPUT, "input_sha256": sha(Path(ONB.HEALTH_INPUT)),
        "oracle": ONB.HEALTH_ORACLE,
    }
    os.chdir(str(DEV))

    try:
        result["health_pre"] = ONB.health_check(str(DEV), "pre")
    except SystemExit as e:
        result["error"] = "health pre failed: %s" % e
        (DEV / "window4_result.json").write_text(json.dumps(result, indent=1))
        return 1

    device_failure = None
    arm1_runner_ok = False

    # ---- arm 1: S0 diagnostic control, one call ----
    cfg = protocol["arms"]["s0_diag"]
    arm = {
        "kind": cfg["kind"],
        "container": cfg["container"], "container_sha256": sha(HERE / cfg["container"]),
        "plan_sha256": sha(HERE / cfg["plan"]), "shell_sha256": sha(HERE / cfg["shell"]),
        "weight_sha256": sha(HERE / cfg["weight"]), "input_sha256": sha(HERE / cfg["input"]),
        "numeric_claim": False,
    }
    outdir = DEV / "s0_diag"
    r = run_runner(HERE / cfg["container"], HERE / cfg["weight"], HERE / cfg["input"],
                   outdir, cfg["input_fill_hex"])
    arm["runner"] = r
    if r["timed_out"] or r["rc"] != 0:
        arm["error"] = "runner timeout" if r["timed_out"] else "runner rc=%s" % r["rc"]
        device_failure = "arm1_s0_diag: " + arm["error"]
    elif not (outdir / "native.json").exists() or not (outdir / "output-0.bin").exists():
        arm["error"] = "native.json or output-0.bin missing"
        device_failure = "arm1_s0_diag: missing output files"
    else:
        arm1_runner_ok = True
        try:
            native, raw, shape, meta_ok = load_native(
                outdir, cfg["expected_input_shape"], cfg["expected_output_shape"],
                cfg["expected_input_aligned"], cfg["expected_output_aligned"])
            arm["native"] = {k: native.get(k) for k in ("api_run_ret", "input_fill", "elapsed_us",
                                                        "n_input", "n_output")}
            arm["native_inputs"] = native.get("inputs")
            arm["native_outputs"] = native.get("outputs")
            arm["meta_ok"] = bool(meta_ok)
            arm["output_sha256"] = hashlib.sha256(raw).hexdigest()
            arm["output_bytes"] = len(raw)
            arm["sentinel_byte_count"] = int(sum(1 for b in raw if b == int(cfg["input_fill_hex"], 16)))
            arm["sentinel_not_all"] = bool(any(b != int(cfg["input_fill_hex"], 16) for b in raw))
            input_after = outdir / "input-after-0.bin"
            if input_after.exists():
                arm["input_after_sha256"] = sha(input_after)
                arm["input_after_matches_source"] = bool(input_after.read_bytes() == (HERE / cfg["input"]).read_bytes())
            arr = np.frombuffer(raw, dtype="<f2").reshape(tuple(cfg["expected_output_shape"]))
            np.save(outdir / "output.npy", arr)
            dec = subprocess.run([sys.executable, str(ROOT / "tools/rk1828_decode_scratch.py"),
                                  str(outdir / "output.npy"), "--json", str(outdir / "scratch.json")],
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            (outdir / "decode.log").write_bytes(dec.stdout)
            if dec.returncode != 0:
                arm["decode_error"] = "scratch decode failed rc=%d" % dec.returncode
            else:
                scratch = json.load(open(outdir / "scratch.json"))
                w = scratch["words"]
                level = int(cfg["expected_polls"])
                ring = [{"slot": i, "raw": w.get("poll_raw%d" % i), "iters": w.get("poll_it%d" % i)}
                        for i in range(6)]
                by_stage = {}
                for st in range(1, level + 1):
                    slot = st - 1
                    by_stage[str(st)] = {
                        "ring_slot": slot,
                        "raw": w.get("poll_raw%d" % slot),
                        "raw_hex": "0x%08x" % w.get("poll_raw%d" % slot, 0),
                        "iters": w.get("poll_it%d" % slot),
                        "meaning": protocol["s0_diag_interpretation"]["poll_stage_meaning"][str(st)],
                    }
                mark_ok = w.get("mark") == 0xA5A5A5A5
                control_parsed = bool(meta_ok and mark_ok and w.get("polls") == level
                                      and w.get("stage") == level and w.get("reason") == 4)
                if control_parsed:
                    interpretation = ("report_path_reached_all_%d_polls: reason=4 is the fixed "
                                      "diagnostic epilogue write, NOT numeric success/idle" % level)
                elif w.get("reason") == 2:
                    interpretation = "bounded_poll_limit_hit_at_stage_%s" % w.get("stage")
                elif w.get("reason") == 1:
                    interpretation = "fault_sample_at_stage_%s" % w.get("stage")
                else:
                    interpretation = "incomplete_or_unexpected_reason_%s" % w.get("reason")
                arm["decoded"] = {
                    "words": w, "words_hex": scratch["words_hex"],
                    "ring": ring, "poll_samples_by_stage": by_stage,
                    "mark_ok": mark_ok,
                    "reason4_is_not_success": True,
                    "control_parsed": control_parsed,
                    "interpretation": interpretation,
                }
        except Exception as e:
            arm["error"] = "arm1 parse failed: %s" % e
            device_failure = "arm1_s0_diag: " + arm["error"]
    result["s0_diag"] = arm
    result["s0_diag_control_parsed"] = bool(
        arm.get("decoded", {}).get("control_parsed")
        and arm.get("meta_ok")
        and arm.get("sentinel_not_all")
        and arm.get("input_after_matches_source"))
    result["s0_diag_hardware_runner_ok"] = bool(arm1_runner_ok)

    # ---- health mid and arm 2: vendor 512x576x128 reference, one call ----
    if not arm1_runner_ok:
        result["health_mid"] = None
        result["vendor_512"] = {"skipped": "arm1 runner failure"}
        result["vendor_512_skipped_reason"] = "arm1 runner failure"
    else:
        try:
            result["health_mid"] = ONB.health_check(str(DEV), "mid")
        except SystemExit as e:
            result["health_error"] = str(e)
            result["error"] = "health mid failed"
            result["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
            (DEV / "window4_result.json").write_text(json.dumps(result, indent=1))
            return 1
        cfg = protocol["arms"]["vendor_512"]
        arm = {
            "kind": cfg["kind"],
            "container": cfg["container"], "container_sha256": sha(HERE / cfg["container"]),
            "weight_sha256": sha(HERE / cfg["weight"]), "input_sha256": sha(HERE / cfg["input"]),
            "reference_sha256": sha(HERE / cfg["reference"]),
        }
        outdir = DEV / "vendor_512"
        r = run_runner(HERE / cfg["container"], HERE / cfg["weight"], HERE / cfg["input"],
                       outdir, cfg["input_fill_hex"])
        arm["runner"] = r
        if r["timed_out"] or r["rc"] != 0:
            arm["error"] = "runner timeout" if r["timed_out"] else "runner rc=%s" % r["rc"]
            device_failure = device_failure or ("arm2_vendor_512: " + arm["error"])
        elif not (outdir / "native.json").exists() or not (outdir / "output-0.bin").exists():
            arm["error"] = "native.json or output-0.bin missing"
            device_failure = device_failure or "arm2_vendor_512: missing output files"
        else:
            try:
                native, raw, shape, meta_ok = load_native(
                    outdir, cfg["expected_input_shape"], cfg["expected_output_shape"],
                    cfg["expected_input_aligned"], cfg["expected_output_aligned"])
                arm["native"] = {k: native.get(k) for k in ("api_run_ret", "input_fill", "elapsed_us",
                                                            "n_input", "n_output")}
                arm["native_inputs"] = native.get("inputs")
                arm["native_outputs"] = native.get("outputs")
                arm["meta_ok"] = bool(meta_ok)
                arm["output_sha256"] = hashlib.sha256(raw).hexdigest()
                arm["output_bytes"] = len(raw)
                arm["sentinel_byte_count"] = int(sum(1 for b in raw if b == int(cfg["input_fill_hex"], 16)))
                arm["sentinel_not_all"] = bool(any(b != int(cfg["input_fill_hex"], 16) for b in raw))
                input_after = outdir / "input-after-0.bin"
                if input_after.exists():
                    arm["input_after_sha256"] = sha(input_after)
                    arm["input_after_matches_source"] = bool(input_after.read_bytes() == (HERE / cfg["input"]).read_bytes())
                got = np.frombuffer(raw, dtype="<f2").astype(np.float64).reshape(tuple(cfg["expected_output_shape"]))
                np.save(outdir / "output.npy", got.astype(np.float16))
                arm["finite"] = bool(np.isfinite(got).all())
                ref = np.load(HERE / cfg["reference"])
                if list(ref.shape) != list(cfg["expected_output_shape"]):
                    raise SystemExit("reference shape mismatch: %s" % (list(ref.shape),))
                arm["strict_vs_ref"] = strict_metric(got, ref)
                arm["numeric_informational_ok"] = bool(arm["strict_vs_ref"]["ok"])
                arm["max_abs_vs_ref"] = float(np.abs(got - ref).max())
                arm["hardware_accepted"] = bool(meta_ok and arm["sentinel_not_all"]
                                                and arm["finite"] and len(raw) == cfg["expected_output_aligned"])
            except Exception as e:
                arm["error"] = "arm2 parse failed: %s" % e
                arm["hardware_accepted"] = False
                device_failure = device_failure or ("arm2_vendor_512: " + arm["error"])
        result["vendor_512"] = arm
        result["vendor_512_hardware_accepted"] = bool(arm.get("hardware_accepted"))
        result["vendor_512_numeric_informational_ok"] = bool(arm.get("numeric_informational_ok"))

    # health post always runs after an attempted arm 2 (and after arm1 failure)
    try:
        result["health_post"] = ONB.health_check(str(DEV), "post")
    except SystemExit as e:
        result["health_error"] = str(e)
        result["error"] = "health post failed"
        result["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        (DEV / "window4_result.json").write_text(json.dumps(result, indent=1))
        return 1

    result["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    result["device_failure"] = device_failure
    health_ok = (result.get("health_pre", {}).get("ok") is True
                 and result.get("health_mid", {}).get("ok") is True
                 and result.get("health_post", {}).get("ok") is True)
    result["checks"] = {
        "health_pre_mid_post": health_ok,
        "s0_diag_control_parsed": bool(result.get("s0_diag_control_parsed")),
        "vendor_512_hardware_accepted": bool(result.get("vendor_512_hardware_accepted")),
        "no_device_failure": device_failure is None,
        "vendor_512_numeric_informational": bool(result.get("vendor_512_numeric_informational_ok")),
    }
    result["window_complete"] = bool(all(result["checks"][k] for k in
                                         ("health_pre_mid_post", "s0_diag_control_parsed",
                                          "vendor_512_hardware_accepted", "no_device_failure")))
    (DEV / "window4_result.json").write_text(json.dumps(result, indent=1))
    print(json.dumps({"window_complete": result["window_complete"], "checks": result["checks"],
                      "s0_diag": result.get("s0_diag", {}).get("decoded"),
                      "vendor_512": {k: result.get("vendor_512", {}).get(k) for k in
                                     ("hardware_accepted", "numeric_informational_ok",
                                      "strict_vs_ref", "sentinel_not_all", "meta_ok", "finite")}},
                     indent=1))
    return 0 if result["window_complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
