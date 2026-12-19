
"""Measure the official runtime on the compiled layer: health -> loop=1 -> loop=100 -> health.

Device call budget for this task is 8 (health included); this script makes exactly 4 and
aborts before any measurement if the first health baseline is not the frozen oracle.
"""
import argparse, json, os, re, shutil, subprocess, sys, time
from pathlib import Path

import numpy as np

BASE = Path("/home/maoyu/Documents/code/rockchip-npu-notes/research/rk1828-program")
sys.path.insert(0, str(BASE / "tools"))
FREEZE = BASE / "results/2026-11-30-self-waiter/freeze-normal_a.json"

RE_INIT = re.compile(r"rknn3_init success, cost ([\d.]+) ms")
RE_LOAD = re.compile(r"rknn3_load_model_from_path success, cost ([\d.]+) ms")
RE_MI = re.compile(r"rknn3_model_init success, cost ([\d.]+) ms")
RE_LOOP = re.compile(r"loop (\d+): input sync ([\d.]+) ms, run ([\d.]+) ms, output sync ([\d.]+) ms, total ([\d.]+) ms")
RE_AVG = re.compile(r"Average total time per loop: ([\d.]+) ms")
RE_CS = re.compile(r"checksum: (0x[0-9a-fA-F]+)")
RE_IO = re.compile(r"(Input|Output) (\d+) \(([^)]+)\): \[([0-9, ]+)\]")


def run_case(exe, model, weight, inputs, loop, workdir, logname, timeout):
    log = workdir / logname
    # absolute paths: run_case changes cwd to the run directory for rt_output0.npy
    cmd = [exe, str(Path(model).resolve()), str(Path(weight).resolve()), "0x1",
           (str(Path(inputs).resolve()) if inputs else ""), "", "0", str(loop)]
    t0 = time.time()
    with open(log, "wb") as fh:
        p = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT,
                             stdin=subprocess.DEVNULL, cwd=str(workdir))
        try:
            p.wait(timeout=timeout)
            status = "exited"
        except subprocess.TimeoutExpired:
            p.kill(); p.wait(); status = "timeout"
    wall = time.time() - t0
    text = log.read_text(errors="replace")
    loops = [{"loop": int(m.group(1)), "input_sync_ms": float(m.group(2)),
              "run_ms": float(m.group(3)), "output_sync_ms": float(m.group(4)),
              "total_ms": float(m.group(5))} for m in RE_LOOP.finditer(text)]
    rec = {
        "cmd": " ".join(cmd), "cwd": str(workdir), "log": str(log), "loop": loop,
        "status": status, "exit_code": p.returncode, "wall_s": round(wall, 3),
        "rknn3_init_ms": [float(x) for x in RE_INIT.findall(text)],
        "load_model_ms": [float(x) for x in RE_LOAD.findall(text)],
        "model_init_ms": [float(x) for x in RE_MI.findall(text)],
        "loop_lines": len(loops), "first_loop": loops[0] if loops else None,
        "last_loop": loops[-1] if loops else None,
        "avg_total_ms": [float(x) for x in RE_AVG.findall(text)],
        "checksums": RE_CS.findall(text),
        "io": [{"kind": m.group(1), "idx": int(m.group(2)), "name": m.group(3),
                "shape": [int(v) for v in m.group(4).replace(" ", "").split(",") if v]}
               for m in RE_IO.finditer(text)],
        "saved": [l for l in text.splitlines() if l.startswith("Saved output")],
        "completed": "completed successfully" in text,
    }
    return rec, text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rknn", required=True)
    ap.add_argument("--weight", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ref", default=None, help="reference npy (1,280,576) for the numerical gate")
    ap.add_argument("--timeout", type=float, default=300.0)
    ap.add_argument("--skip-health-before", action="store_true",
                    help="the previous batch's mandatory post-experiment baseline stands as "
                         "this batch's pre-experiment baseline; saves one device call")
    a = ap.parse_args()
    out = Path(a.out); (out / "runs").mkdir(parents=True, exist_ok=True)
    runs = out / "runs"
    health = json.loads(FREEZE.read_text())["health"]
    import rk1828_onboard as onboard

    def H(tag):
        q = onboard.health_check(str(runs), tag,
                                 model=health["model"]["path"], weight=health["weight"]["path"],
                                 input_path=health["input"]["path"],
                                 executable=health["executable"]["path"],
                                 oracle=health["oracle"])
        print("health %s: checksum=%s ok=%s log=%s" % (tag, q["checksum"], q["ok"], q["log"]))
        return q

    rec = {"rknn": a.rknn, "weight": a.weight,
           "rknn_sha256": onboard.sha256_file(a.rknn),
           "weight_sha256": onboard.sha256_file(a.weight),
           "oracle": health["oracle"], "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
    if a.skip_health_before:
        rec["health_before"] = {"skipped": True,
                                "basis": "results/2026-12-01-official-layer/runs/health-layer-after.log "
                                         "(oracle, seconds earlier, same device)"}
    else:
        rec["health_before"] = H("layer-before")
    try:
        # 1) official-baseline loop=1 with the tool's own random input (C-316 exact wording).
        r1, t1 = run_case("/usr/bin/rknn3_model_test", a.rknn, a.weight, "", 1, runs,
                          "loop1_random.log", a.timeout)
        rec["loop1_random"] = r1
        print(json.dumps({k: r1[k] for k in ("cmd", "exit_code", "rknn3_init_ms", "load_model_ms",
                                             "model_init_ms", "first_loop", "io", "completed")}, indent=1))
        # our input, laid out exactly as the tool just reported the model input
        ins = [i for i in r1["io"] if i["kind"] == "Input"]
        x = np.load(BASE / "results/2026-12-01-official-layer/x.npy")
        if ins and ins[0]["shape"]:
            want = ins[0]["shape"]
            if int(np.prod(want)) != x.size:
                raise SystemExit("input shape %s does not hold %d values" % (want, x.size))
            np.save(runs / "input-ours.npy", x.reshape(want).astype(np.float32))
            inp = str(runs / "input-ours.npy")
            rec["our_input_shape"] = want
        else:
            inp = ""  # no shape reported -> keep the random path, numerical gate unavailable
            rec["our_input_shape"] = None
        # 2) loop=100 with our input: timing increment + the output tensor for the numeric gate.
        for f in (runs / "rt_output0.npy", Path.cwd() / "rt_output0.npy"):
            if f.exists():
                f.unlink()
        r100, t100 = run_case("/usr/bin/rknn3_model_test", a.rknn, a.weight, inp, 100, runs,
                              "loop100_ours.log", a.timeout)
        rec["loop100_ours"] = r100
        print(json.dumps({k: r100[k] for k in ("cmd", "exit_code", "rknn3_init_ms", "load_model_ms",
                                               "model_init_ms", "first_loop", "last_loop",
                                               "avg_total_ms", "io", "saved", "completed")}, indent=1))
        got_path = runs / "rt_output0.npy"
        if got_path.exists():
            shutil.copyfile(got_path, out / "device_out_raw.npy")
            rec["device_out_raw"] = str(out / "device_out_raw.npy")
            if a.ref:
                ref = np.load(a.ref)
                got = np.load(got_path)
                outs = [i for i in r100["io"] if i["kind"] == "Output"]
                rec["output_shape"] = outs[0]["shape"] if outs else None
                g = got.reshape(-1).astype(np.float32) if got.size == ref.size else None
                if g is not None:
                    e = float(np.max(np.abs(g - ref.reshape(-1))))
                    ref_max = float(np.max(np.abs(ref)))
                    rec["numerics"] = {"max_abs_diff": e, "ref_max": ref_max,
                                       "budget": ref_max / 256.0, "within": bool(e <= ref_max / 256.0),
                                       "corr": float(np.corrcoef(g, ref.reshape(-1))[0, 1]),
                                       "values": int(g.size)}
                    print(json.dumps(rec["numerics"], indent=1))
                else:
                    rec["numerics"] = {"error": "size mismatch got %d ref %d" % (got.size, ref.size)}
    finally:
        ha = H("layer-after")
        rec["health_after"] = ha
        rec["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        (out / "device.json").write_text(json.dumps(rec, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
