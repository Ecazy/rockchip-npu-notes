#!/usr/bin/env python3
"""ONNX -> vendor container -> our RV32 program -> device acceptance, in one command.

Phases
  1. compile   : tools/rk1828_vendor_compile.py under the toolkit venv (white-box oracle)
  2. plan      : emulate the vendor container, take its write trace as the plan
  3. emit      : tools/rk1828_emit_minconv.py replaces the code region with our own program
  4. accept    : run both containers on the device with the same inputs and compare outputs

The plan still comes from the vendor program (that is the honest part of this script); what is
ours is the control program and the acceptance.  See CLAIMS C-1450/C-1459.
"""
import argparse
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
TOOLKIT_PY = "/tmp/rknnvenv/bin/python"


def sh(cmd, **kw):
    r = subprocess.run(cmd, capture_output=True, text=True, **kw)
    if r.returncode != 0:
        raise SystemExit("failed: %s\n%s\n%s" % (" ".join(cmd), r.stdout[-2000:], r.stderr[-2000:]))
    return r


def phase_compile(onnx_path, rknn_path):
    sh([TOOLKIT_PY, os.path.join(HERE, "rk1828_vendor_compile.py"), "--onnx", onnx_path, "--out", rknn_path])


def phase_plan(rknn_path, workdir):
    sys.path.insert(0, HERE)
    import rk1828_trace_sub as T
    emu = os.path.join(workdir, "emu.json")
    sh([sys.executable, os.path.join(HERE, "rk1828_emulate.py"), "--model", rknn_path,
        "--out", emu, "--budget", "2000000"])
    trace = json.load(open(emu))
    header = T.parse_header(open(rknn_path, "rb").read())
    plan = os.path.join(workdir, "plan.json")
    json.dump({"header": header, "trace": trace["trace"]}, open(plan, "w"))
    return plan, len(trace["trace"])


def phase_plan_assigned(workdir, schedule, library, layout, model):
    """Rebuild the plan from our own description instead of the vendor trace."""
    plan = os.path.join(workdir, "plan.json")
    sh([sys.executable, os.path.join(HERE, "rk1828_schedule_rebuild.py"),
        "--schedule", schedule, "--library", library, "--layout", layout,
        "--model", model, "--out", plan])
    return plan, None


def phase_emit(plan_path, rknn_path, out_path, workdir):
    sh([sys.executable, os.path.join(HERE, "rk1828_emit_minconv.py"),
        "--trace", plan_path, "--model", rknn_path, "--out", out_path,
        "--json", os.path.join(workdir, "build.json"), "--vector",
        "--code-sub", "0xaa40", "--scratch-sub", "0x1ca40", "--replace-code-region",
        "--diagnose", "--shared-diagnose", "--branch-too", "--preserve-output", "--no-verify"])


def phase_accept(model, weight, inputs, workdir, tag):
    sys.path.insert(0, HERE)
    import numpy as np
    import rk1828_onboard as ob
    d = os.path.join(workdir, tag)
    os.makedirs(d, exist_ok=True)
    paths = []
    for i, arr in enumerate(inputs):
        p = os.path.join(d, "i%d.npy" % i)
        np.save(p, arr)
        paths.append(p)
    ins = "#".join(paths)
    ob.health_check(d, tag + "-pre")
    fresh = os.path.join(os.getcwd(), "rt_output0.npy")
    if os.path.exists(fresh):
        os.remove(fresh)
    log = open(os.path.join(d, "device.log"), "wb")
    rc = subprocess.run(["rknn3_model_test", model, weight, "0x1", ins, "", "0", "1", "0",
                         "path", "none", "1"], stdout=log, stderr=subprocess.STDOUT,
                        stdin=subprocess.DEVNULL, timeout=300).returncode
    log.close()
    health = ob.health_check(d, tag + "-post")
    out = None
    if rc == 0 and os.path.exists(fresh):
        out = np.load(fresh)
        np.save(os.path.join(d, "out.npy"), out)
        os.remove(fresh)
    return {"rc": rc, "health": health.get("ok"), "out": out, "dir": d}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--workdir", required=True)
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--plan-source", default="oracle", choices=("oracle", "assigned"))
    ap.add_argument("--base-template", help="build the base container from this header template + zeros instead of compiling")
    ap.add_argument("--weight-from", help="use this .weight file instead of the one produced by compilation")
    ap.add_argument("--schedule")
    ap.add_argument("--library")
    ap.add_argument("--layout")
    a = ap.parse_args()
    import numpy as np
    os.makedirs(a.workdir, exist_ok=True)
    rknn = os.path.join(a.workdir, "vendor.rknn")
    if a.base_template:
        head = open(a.base_template, "rb").read()
        size = len(head) + 0x2f540 - 0xaa40
        open(rknn, "wb").write(head + bytes(size - len(head)))
        print("synthetic base of", size, "bytes from", a.base_template)
    else:
        phase_compile(a.onnx, rknn)
    weight = a.weight_from or (os.path.splitext(rknn)[0] + ".weight")
    if a.plan_source == "assigned":
        plan, n = phase_plan_assigned(a.workdir, a.schedule, a.library, a.layout, rknn)
    else:
        plan, n = phase_plan(rknn, a.workdir)
    ours = os.path.join(a.workdir, "ours.rknn")
    phase_emit(plan, rknn, ours, a.workdir)
    xs = [np.load(p) for p in a.inputs.split(",")]
    va = phase_accept(rknn, weight, xs, a.workdir, "vendor")
    ob_ = phase_accept(ours, weight, xs, a.workdir, "ours")
    same = va["out"] is not None and ob_["out"] is not None and np.array_equal(va["out"], ob_["out"])
    rec = {"events": n, "vendor_rc": va["rc"], "ours_rc": ob_["rc"],
           "health_vendor": va["health"], "health_ours": ob_["health"], "identical": bool(same)}
    if va["out"] is not None and ob_["out"] is not None:
        rec["max_abs"] = float(np.abs(va["out"].astype(np.float64) - ob_["out"].astype(np.float64)).max())
    json.dump(rec, open(os.path.join(a.workdir, "accept.json"), "w"), indent=1)
    print(json.dumps(rec))


if __name__ == "__main__":
    main()
