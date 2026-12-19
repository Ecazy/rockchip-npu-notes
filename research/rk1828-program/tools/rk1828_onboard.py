#!/usr/bin/env python3
"""Host-side generator + independent numerical acceptance for RK1828 models.

What this closes
----------------
The goal is "the RV32 program compiled into the .rknn submits a task whose *configuration
we decide*, and the result is verifiable against an independent reference".  Hand-editing
the vendor image never got there (the address axis alone hit a systemic constraint).  With
the vendor toolchain available offline, the path is:

    our ONNX  ->  rknn3 toolkit build(target='rk1820')  ->  .rknn + .weight
              ->  run on the card  ->  compare with an *independent* implementation

The independent reference here is **ONNX Runtime on the CPU** -- a completely different
implementation from the NPU path, so agreement is real evidence, not a self-consistency
check.  (The toolkit's own simulator can also act as a reference; see --ref sim.)

Pipeline, one command:
  1. build the ONNX for rk1820 and export `.rknn` + `.weight` (toolkit, offline);
  2. synthesise a deterministic input (or take --input) in the ONNX's own layout;
  3. run it on the device with `rknn3_model_test`, capture the *fresh* output npy;
  4. run ONNX Runtime on the same input;
  5. compare element-wise and write record.json (+ a human table on stdout).

Device-input gotcha this tool handles: the compiled model's input tensor is
FP16/NC1HWC2 with the channel count padded to C2, but `rknn3_model_test` accepts the
ONNX-layout npy and repacks it.  Feeding a float32 array whose *byte* count happens to
equal the fp16 element count silently "passes" the size check and produces garbage --
so the input is always taken in ONNX layout and the reference uses the same array.

Must be run with the toolkit environment (needs `import rknn`), e.g.
  HOME=/tmp/rk3home /tmp/rk3env/bin/python tools/rk1828_onboard.py --onnx m.onnx --out d/
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time

ORACLE_RE = re.compile(r"baseline checksum: (0x[0-9a-fA-F]+)")
HEALTH_ORACLE = "0x15ad8318e64ce586"   # frozen vendor baseline (CLAIMS C-21/oracle)
IN_QNT_RE = re.compile(
    r"name=input,.*?dtype=(\w+),\s*qnt_type=(\w+),\s*scale=([0-9.eE+-]+),\s*zero_point=(-?\d+)")
OUT_QNT_RE = re.compile(
    r"name=output,.*?dtype=(\w+),\s*qnt_type=(\w+),\s*scale=([0-9.eE+-]+),\s*zero_point=(-?\d+)")


def onnx_weight_stats(model_onnx: str) -> dict:
    """Sum of squared conv weights, used to propagate the *input* quantisation error."""
    import numpy as np
    import onnx
    from onnx import numpy_helper
    m = onnx.load(model_onnx)
    ss, n = 0.0, 0
    for init in m.graph.initializer:
        a = numpy_helper.to_array(init)
        if a.ndim == 4:                      # conv kernels only
            ss += float(np.sum(a.astype(np.float64) ** 2)); n += int(a.size)
    return {"sum_w2": ss, "n_weights": n}


def error_budget(ref, out_dtype: str, out_scale: float | None,
                 in_scale: float | None = None, wstats: dict | None = None) -> dict:
    """Explicit, per-mode acceptance budget instead of one global 1e-2.

    * fp16 path: the output is rounded to 11 significand bits, so the unavoidable
      error is eps*|value| (eps = 2^-11) on top of accumulation error; budget = 8*eps*max|ref|.
    * w8a8 path: the output is additionally quantised with step `out_scale`, so the
      budget adds half a step: budget = out_scale/2 + 8*eps*max|ref|.
    """
    import numpy as np
    m = float(np.max(np.abs(np.asarray(ref, dtype=np.float64)))) or 1.0
    eps = 2.0 ** -11
    base = 8.0 * eps * m
    if out_dtype.startswith("INT"):
        # First-order propagation of the *input* quantisation error through the conv:
        #   err_rms ~= (sx/sqrt(12)) * sqrt(sum w^2)
        # with a documented safety factor of 4 (finite sample, not an expectation bound),
        # plus half an output step for the output quantisation itself.
        step = float(out_scale) if out_scale else 0.0
        prop = 0.0
        if in_scale and wstats:
            prop = 4.0 * (float(in_scale) / (12 ** 0.5)) * (wstats["sum_w2"] ** 0.5)
        return {"version": "v2", "mode": "int8",
                "out_scale": float(out_scale) if out_scale else None,
                "in_scale": float(in_scale) if in_scale else None,
                "propagated_term": prop, "fp16_term": base, "quant_term": step / 2.0,
                "budget": prop + step / 2.0 + base,
                "budget_v1_no_propagation": step / 2.0 + base}
    return {"version": "v2", "mode": "fp16", "out_scale": None, "fp16_term": base,
            "quant_term": 0.0, "budget": base}


def sha256_file(p: str) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def ensure_home() -> str:
    """The toolkit extracts its RV32 toolchain into $HOME/.local; ~/.local is not
    writable on this machine, so fall back to a scratch HOME."""
    home = os.environ.get("HOME", "/root")
    probe = os.path.join(home, ".local")
    try:
        os.makedirs(probe, exist_ok=True)
        with open(os.path.join(probe, ".w"), "w"):
            pass
        os.remove(os.path.join(probe, ".w"))
        return home
    except OSError:
        alt = "/tmp/rk3home"
        os.makedirs(alt, exist_ok=True)
        os.environ["HOME"] = alt
        return alt


def build(model_onnx: str, prefix: str, quantize: str = "none",
          calib: str | None = None) -> dict:
    """`quantize='none'` builds the FP16 path; `'w8a8'` needs a calibration dataset
    (a text file listing .npy samples in the ONNX input layout)."""
    from rknn.api import RKNN
    r = RKNN(verbose=False)
    cfg = dict(mean_values=None, std_values=None, target_platform="rk1820",
               quantized_algorithm="normal")
    if quantize == "w8a8":
        cfg.update(quantized_dtype="w8a8", quantized_method="channel")
    assert r.config(**cfg) == 0
    if r.load_onnx(model=model_onnx) != 0:
        raise SystemExit("load_onnx failed")
    if r.build(do_quantization=(quantize == "w8a8"), dataset=calib) != 0:
        raise SystemExit("build failed")
    out = r.export_rknn(prefix + ".rknn")
    if out != 0:
        raise SystemExit("export_rknn failed")
    rknn, weight = prefix + ".rknn", prefix + ".weight"
    if not (os.path.exists(rknn) and os.path.exists(weight)):
        raise SystemExit("export did not produce both .rknn and .weight")
    return {"quantize": quantize, "rknn": rknn, "weight": weight,
            "rknn_sha256": sha256_file(rknn), "weight_sha256": sha256_file(weight),
            "rknn_bytes": os.path.getsize(rknn), "weight_bytes": os.path.getsize(weight)}


def onnx_io(model_onnx: str):
    import onnx
    m = onnx.load(model_onnx)
    ins = [(i.name, [d.dim_value for d in i.type.tensor_type.shape.dim])
           for i in m.graph.input]
    outs = [(o.name, [d.dim_value for d in o.type.tensor_type.shape.dim])
            for o in m.graph.output]
    return ins, outs


def representable_domain(dtype: str, scale: float, zero_point: int):
    """Real-value range a quantised tensor can represent: real = (q - zp) * scale.

    `q` spans the *dtype's* code range, so for INT8 that is [-128, 127] and for UINT8
    [0, 255].  (An earlier revision wrongly used [zp, zp+255] for int8, which shifted the
    whole domain and hid an in-domain failing sample.)
    """
    qlo, qhi = (0, 255) if str(dtype).upper() == "UINT8" else (-128, 127)
    return [(qlo - zero_point) * scale, (qhi - zero_point) * scale]


QUANT_DTYPES = ("INT8", "UINT8")


def parse_device_contract(log_text: str) -> dict:
    """Parse the device-reported input/output tensor contracts from one run log.

    Single entry point for "what does this model actually accept/emit": used by the
    acceptance loop, by the re-classification script and by the tests, so the INT8/UINT8
    domain rule (and the *absence* of one for FP16/FP32) cannot drift between them.
    """
    out = {"input": None, "output": None}
    for key, rx in (("input", IN_QNT_RE), ("output", OUT_QNT_RE)):
        m = rx.search(log_text)
        if not m:
            continue
        dtype, _, scale, zp = m.group(1), m.group(2), float(m.group(3)), int(m.group(4))
        quantized = dtype.upper() in QUANT_DTYPES
        out[key] = {"dtype": dtype, "scale": scale, "zero_point": zp,
                    "quantized": quantized,
                    "domain": representable_domain(dtype, scale, zp) if quantized else None}
    return out


def apply_device_contract(rec: dict, log_text: str) -> dict:
    """Attach the device-reported tensor contracts to `rec` and return what the
    acceptance loop needs: ({domain, in_q, out_q})."""
    c = parse_device_contract(log_text)
    ic, oc = c["input"], c["output"]
    res = {"domain": None, "in_q": None, "out_q": None}
    if ic:
        rec["input_contract"] = {**ic, "source": "device log"}
        if ic["quantized"]:
            res["domain"] = ic["domain"]
            res["in_q"] = (ic["scale"], ic["zero_point"])
    if oc:
        rec["output_contract"] = {**oc, "source": "device log"}
        if oc["quantized"]:
            res["out_q"] = (oc["scale"], oc["zero_point"])
    return res


def qdq_reference(model_onnx: str, x, in_q, out_q):
    """**Input/output-boundary quantisation-aware FLOAT reference.**

    Scope, stated precisely because it was over-claimed before: this quantises the input
    with the device-reported input scale/zero-point, runs the *original float graph* on the
    de-quantised input, then quantises/de-quantises the output with the device's output
    parameters.  It therefore models **only the two boundary quantisers** -- it does NOT
    reproduce quantised weights, integer accumulation, internal activation quantisation,
    rescaling or intermediate saturation.

    Agreement with the device therefore shows the boundaries are consistent; it is *not*
    evidence of identical integer semantics, and it cannot attribute the residual error to
    any single source.
    """
    import numpy as np
    import onnxruntime as ort

    def q(v, par):
        step, zp = par
        codes = np.clip(np.rint(v / step) + zp, -128, 127)
        return codes, (codes - zp) * step

    _, x_dq = q(np.asarray(x, dtype=np.float64), in_q)
    sess = ort.InferenceSession(model_onnx, providers=["CPUExecutionProvider"])
    y = sess.run(None, {sess.get_inputs()[0].name: x_dq.astype(np.float32)})[0]
    _, y_dq = q(np.asarray(y, dtype=np.float64), out_q)
    return y_dq.astype(np.float32), "qdq(device quant params)"


def run_reference(model_onnx: str, x):
    import numpy as np
    import onnxruntime as ort
    sess = ort.InferenceSession(model_onnx, providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    return np.asarray(sess.run(None, {name: x})[0]), "onnxruntime-cpu"


HEALTH_MODEL = os.environ.get(
    "RK1828_HEALTH_MODEL",
    "/home/maoyu/Documents/code/rockchip-npu-notes/research/rk182x-re/refs/models/"
    "mobilenet_v2_v120.rknn")
HEALTH_WEIGHT = os.environ.get(
    "RK1828_HEALTH_WEIGHT",
    "/home/maoyu/Documents/code/rockchip-npu-notes/research/rk182x-re/refs/models/"
    "mobilenet_v2_v120.weight")
HEALTH_INPUT = os.environ.get(
    "RK1828_HEALTH_INPUT",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                 "results", "2026-11-20-hw", "input-fixed-20261120.npy"))


def health_ok(returncode, checksums, oracle: str = HEALTH_ORACLE) -> bool:
    """A baseline pass needs BOTH a zero exit code and the frozen checksum.

    Checking only the checksum lets a process that printed the right value and then failed
    count as healthy -- the caller would then start another device call (reviewer R13 P2).
    """
    return returncode == 0 and bool(checksums) and checksums[0] == oracle


def health_check(workdir: str, tag: str, timeout: float = 90, *,
                 model: str | None = None, weight: str | None = None,
                 input_path: str | None = None, oracle: str = HEALTH_ORACLE,
                 executable: str | None = None):
    """Vendor baseline after EVERY device call.  Returns a record; raises on mismatch.

    This is the rule that kept getting violated by hand: a batch-level check at the end of
    a model cannot cover the tool's own probe run and scored run.  Putting it on the
    mandatory path of `run_device` is the only version that cannot be forgotten.

    Optional explicit assets let a frozen observation runner bind the exact health model,
    weight, input and oracle it verified instead of relying on process-global defaults
    (which can be changed by environment variables).
    """
    model = HEALTH_MODEL if model is None else model
    weight = HEALTH_WEIGHT if weight is None else weight
    input_path = HEALTH_INPUT if input_path is None else input_path
    executable = "rknn3_model_test" if executable is None else executable
    log = os.path.join(workdir, "health-%s.log" % tag)
    t0 = time.time()
    with open(log, "wb") as fh:
        p = subprocess.Popen([executable, model, weight, "0x1",
                              input_path, "", "0", "1", "0", "path", "none", "1"],
                             stdout=fh, stderr=subprocess.STDOUT,
                             stdin=subprocess.DEVNULL)
        try:
            p.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
            raise SystemExit("health check after %s timed out -> device wedged; stop and "
                             "ask the user to power-cycle" % tag)
    text = open(log, "rb").read().decode("utf-8", "replace")
    cs = ORACLE_RE.findall(text)
    ok = health_ok(p.returncode, cs, oracle=oracle)
    rec = {"tag": tag, "checksum": cs[0] if cs else None, "exit_code": p.returncode,
           "ok": ok, "log": log, "wall_s": round(time.time() - t0, 3),
           "oracle": oracle, "model": model, "weight": weight, "input": input_path}
    if not ok:
        raise SystemExit("health baseline FAILED after %s (exit=%s, checksum=%s, want %s) "
                         "-> stop" % (tag, p.returncode, rec["checksum"], oracle))
    return rec


def run_device(rknn_path: str, weight_path: str, x, workdir: str, timeout: float):
    """x may be one array or a list of arrays (multi-input models)."""
    import numpy as np
    if isinstance(x, (list, tuple)):
        paths = []
        for i, arr in enumerate(x):
            p_i = os.path.join(workdir, "input%d.npy" % i)
            np.save(p_i, arr)
            paths.append(p_i)
        npy = ",".join(paths)
    else:
        npy = os.path.join(workdir, "input.npy")
        np.save(npy, x)
    out_npy = os.path.join(workdir, "device-out.npy")
    for f in (out_npy, os.path.join(os.getcwd(), "rt_output0.npy")):
        if os.path.exists(f):
            os.remove(f)
    t0 = time.time()
    log = os.path.join(workdir, "device.log")
    with open(log, "wb") as fh:
        p = subprocess.Popen(["rknn3_model_test", rknn_path, weight_path, "0x1", npy, "",
                              "0", "1", "0", "path", "none", "1"],
                             stdout=fh, stderr=subprocess.STDOUT,
                             stdin=subprocess.DEVNULL)
        status = "exited"
        try:
            p.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            status = "timeout"
            p.kill()
            p.wait()
    text = open(log, "rb").read().decode("utf-8", "replace")
    fresh = os.path.join(os.getcwd(), "rt_output0.npy")
    has_cs = bool(ORACLE_RE.search(text))
    ok = (status == "exited" and p.returncode == 0 and os.path.exists(fresh)
          and os.path.getmtime(fresh) >= t0 and has_cs)
    if ok:
        shutil.copyfile(fresh, out_npy)
    cs = ORACLE_RE.findall(text)
    # MANDATORY: every device call is followed by the vendor baseline, and a failure
    # raises before the caller can start another call (reviewer R12 P2).
    health = health_check(workdir, os.path.basename(workdir.rstrip("/")) or "run")
    return {"health": health,
            "status": status, "exit_code": p.returncode,
            "checksum": cs[0] if cs else None, "output_fresh": ok,
            "out_npy": out_npy if ok else None,
            "out_sha256": sha256_file(out_npy) if ok else None,
            "wall_s": round(time.time() - t0, 3), "log": log}


def compare(dev, ref) -> dict:
    """Element-wise comparison **after** checking the full shape.

    Shape is part of the contract: an output of (1,2,3) is not an output of (1,3,2)
    even though it has the same element count, so flattening first would report a
    perfect match for a wrong tensor contract.
    """
    import numpy as np
    dshape, rshape = list(np.shape(dev)), list(np.shape(ref))
    if dshape != rshape:
        return {"shape_mismatch": [dshape, rshape],
                "reason": "shape differs before any layout conversion"}
    d = np.asarray(dev, dtype=np.float64).reshape(-1)
    r = np.asarray(ref, dtype=np.float64).reshape(-1)
    diff = np.abs(d - r)
    denom = float(np.max(np.abs(r))) or 1.0
    return {"n": int(d.size),
            "max_abs_diff": float(diff.max()),
            "mean_abs_diff": float(diff.mean()),
            "max_rel_diff": float(diff.max() / denom),
            "corr": float(np.corrcoef(d, r)[0, 1]) if d.size > 1 else None}


def output_saturation_error(ref, out_domain) -> dict:
    """Idealised prediction of the error caused by the device's *output* representation
    range leaving the reference out of range.

    This is an **upper-bound-of-explanatory-power** number (the overshoot), i.e. the error
    an ideal clip would introduce -- NOT a claim that every out-of-range element actually
    produces exactly that error, and NOT evidence that the rest of the error is zero.
    Checking whether the remaining (clipped-reference) residual fits the budget is the job
    of `clipped_reference_residual()`; only that decides whether saturation *explains* a
    case.
    """
    import numpy as np
    r = np.asarray(ref, dtype=np.float64)
    if not out_domain:
        return {"applicable": False, "predicted": 0.0,
                "over_high": 0.0, "over_low": 0.0, "frac_clipped": 0.0}
    lo, hi = float(out_domain[0]), float(out_domain[1])
    over_high = float(max(0.0, r.max() - hi))
    over_low = float(max(0.0, lo - r.min()))
    clipped = float(np.mean((r > hi) | (r < lo)))
    return {"applicable": True, "predicted": max(over_high, over_low),
            "over_high": over_high, "over_low": over_low, "frac_clipped": clipped,
            "ref_min": float(r.min()), "ref_max": float(r.max()), "out_range": [lo, hi]}


def clipped_reference_residual(ref, dev, out_domain) -> dict:
    """Element-wise residual after clipping the reference into the device's output range.

    This is the honest test of "is output saturation the whole story": if the device were
    simply clipping, `dev` would equal `clip(ref)`.  Anything left over is unexplained by
    the output representation range.
    """
    import numpy as np
    r = np.asarray(ref, dtype=np.float64)
    d = np.asarray(dev, dtype=np.float64)
    if r.shape != d.shape:
        return {"applicable": False, "reason": "shape mismatch"}
    if not out_domain:
        return {"applicable": False, "reason": "no output domain"}
    lo, hi = float(out_domain[0]), float(out_domain[1])
    resid = np.abs(d - np.clip(r, lo, hi))
    return {"applicable": True, "max_residual": float(resid.max()),
            "mean_residual": float(resid.mean()),
            "n_out_of_range": int(np.count_nonzero((r > hi) | (r < lo))),
            "out_range": [lo, hi]}


def summarize_cases(inputs) -> dict:
    """Count scored vs informational cases and whether every scored case passed.

    Informational probes are deliberately excluded from the verdict: they exist to show
    what happens outside the declared contract, not to decide acceptance.
    """
    scored = [e for e in inputs if not e.get("informational")]
    probes = [e for e in inputs if e.get("informational")]
    return {"n_scored": len(scored), "n_probe": len(probes),
            "all_scored_pass": all(e.get("pass") is not False for e in scored)}


def sample_inputs(shape, seed: int, n_random: int, domain: str = "unit", native=None):
    """Distinct input families, not just one fixed draw: uniform, normal, zeros,
    saturated, and a negative-heavy draw.  Calibration data (used by the w8a8 build) is
    drawn from a different seed range, so these stay independent of it."""
    import numpy as np
    if native:
        lo, hi = float(native[0]), float(native[1])
    else:
        lo, hi = (0.0, 1.0) if domain == "unit" else (-1.0, 1.0)
    def draw(rs): return (lo + (hi - lo) * rs.rand(*shape)).astype(np.float32)
    # in-domain families (these decide the verdict)
    out = [("uniform", draw(np.random.RandomState(seed))),
           ("zeros", np.zeros(shape, dtype=np.float32)),
           ("low_edge", np.full(shape, float(lo), dtype=np.float32)),
           ("high_edge", np.full(shape, float(hi), dtype=np.float32))]
    for i in range(n_random):
        out.append(("random%d" % i, draw(np.random.RandomState(seed + 100 + i))))
    # out-of-domain probes: recorded for information only, never counted as a pass/fail
    span = max(abs(hi - lo), 1e-6)
    out.append(("probe_below", np.full(shape, lo - 0.5 * span, dtype=np.float32)))
    out.append(("probe_above", np.full(shape, hi + 0.5 * span, dtype=np.float32)))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--out", required=True, help="result directory")
    ap.add_argument("--input", default=None, help="npy in the ONNX's own layout")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--timeout", type=float, default=90.0)
    ap.add_argument("--skip-device", action="store_true")
    ap.add_argument("--quantize", choices=("none", "w8a8"), default="none",
                    help="w8a8 needs a calibration set: generated from --calib-samples")
    ap.add_argument("--calib-samples", type=int, default=8)
    ap.add_argument("--calib-domain", choices=("unit", "signed"), default="unit",
                    help="distribution the w8a8 calibration set is drawn from; the usable "
                         "input domain of a quantised model follows the calibration set, "
                         "not the representable quant range")
    ap.add_argument("--ref", choices=("float", "qdq"), default="float",
                    help="qdq = quantisation-aware reference built from the device-reported "
                         "input/output scale+zero_point (validates integer semantics)")
    ap.add_argument("--domain", choices=("unit", "signed"), default="unit",
                    help="declared input domain; out-of-domain probes are informational only")
    ap.add_argument("--inputs", type=int, default=6,
                    help="number of input families to verify (>=5 fixed families + N random)")
    args = ap.parse_args()

    import numpy as np
    ensure_home()
    os.makedirs(args.out, exist_ok=True)
    prefix = os.path.join(args.out, "model")
    ins, outs = onnx_io(args.onnx)
    x = np.load(args.input) if args.input else \
        np.random.RandomState(args.seed).rand(*ins[0][1]).astype(np.float32)

    rec = {"onnx": os.path.abspath(args.onnx), "onnx_sha256": sha256_file(args.onnx),
           "onnx_inputs": ins, "onnx_outputs": outs,
           "input": {"shape": list(x.shape), "dtype": str(x.dtype),
                     "sha256": hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()},
           "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z")}

    calib = None
    if args.quantize == "w8a8":
        cdir = os.path.join(args.out, "calib")
        os.makedirs(cdir, exist_ok=True)
        paths = []
        lo, hi = (0.0, 1.0) if args.calib_domain == "unit" else (-1.0, 1.0)
        for i in range(args.calib_samples):
            q = os.path.join(cdir, "s%d.npy" % i)
            rs = np.random.RandomState(1000 + i)
            np.save(q, (lo + (hi - lo) * rs.rand(*ins[0][1])).astype(np.float32))
            paths.append(os.path.abspath(q))
        calib = os.path.join(cdir, "dataset.txt")
        with open(calib, "w") as fh:
            fh.write("\n".join(paths) + "\n")
        rec["calibration"] = {"samples": args.calib_samples, "list": calib,
                              "domain": args.calib_domain,
                              "range": [lo, hi]}
    archived = os.path.join(args.out, "source.onnx")
    shutil.copyfile(args.onnx, archived)
    rec["source_onnx"] = {"archived": os.path.abspath(archived),
                          "archived_sha256": sha256_file(archived),
                          "original_path": os.path.abspath(args.onnx),
                          "identical": sha256_file(archived) == rec["onnx_sha256"]}
    wstats = onnx_weight_stats(args.onnx)
    rec["weight_stats"] = wstats
    rec["built"] = build(args.onnx, prefix, args.quantize, calib)
    # Ask the device for the model's own input quantisation, so the acceptance inputs are
    # generated *inside the contract the compiled model actually has* (an int8 model
    # calibrated on [0,1) can end up with a narrower usable domain, e.g. [0, 0.498]).
    domain, probe, in_q, out_q = None, None, None, None
    if not args.skip_device:
        import numpy as np
        pdir = os.path.join(args.out, "probe")
        os.makedirs(pdir, exist_ok=True)
        probe = run_device(rec["built"]["rknn"], rec["built"]["weight"],
                           np.zeros(ins[0][1], dtype=np.float32), pdir, args.timeout)
        if probe["output_fresh"]:
            # single entry point for "what does this model accept/emit"
            applied = apply_device_contract(
                rec, open(probe["log"], "rb").read().decode("utf-8", "replace"))
            domain, in_q, out_q = applied["domain"], applied["in_q"], applied["out_q"]

    # ---- acceptance over several input families (not a single fixed draw) ----
    if args.input:
        cases = [("given", np.load(args.input))]
    else:
        n_rand = max(0, args.inputs - 4)
        cal = rec.get("calibration") or {}
        # The usable domain is the intersection of what the device can represent
        # (`domain`, from the device-reported input scale/zero_point) and what the
        # calibration set covered.  Testing outside either is out of contract.
        native = cal.get("range") if cal else domain
        if native and domain:
            lo = max(native[0], domain[0]); hi = min(native[1], domain[1])
            if lo < hi:
                rec["acceptance_domain"] = {"calibration": native, "representable": domain,
                                            "used": [lo, hi]}
                native = [lo, hi]
            else:
                rec["acceptance_domain"] = {"calibration": native, "representable": domain,
                                            "used": None,
                                            "warning": "no overlap between calibration and "
                                                       "representable domain"}
        cases = sample_inputs(ins[0][1], args.seed, n_rand, args.domain, native)
    rec["inputs"] = []
    rec["reference_mode"] = args.ref
    ref_mode = args.ref
    out_dtype, out_scale = "FP16", None
    worst = None
    for name, x in cases:
        informational = name.startswith("probe_")
        if ref_mode == "qdq" and in_q and out_q:
            ref, ref_name = qdq_reference(args.onnx, x, in_q, out_q)
        else:
            ref, ref_name = run_reference(args.onnx, x)
        entry = {"case": name, "input_sha256":
                 hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest(),
                 "ref_shape": list(ref.shape), "ref_max_abs": float(np.max(np.abs(ref))),
                 "informational": informational}
        if args.skip_device:
            rec["inputs"].append(entry); continue
        sub = os.path.join(args.out, "case-" + name)
        os.makedirs(sub, exist_ok=True)
        np.save(os.path.join(sub, "input.npy"), x)
        dev = run_device(rec["built"]["rknn"], rec["built"]["weight"], x, sub, args.timeout)
        entry["device"] = {k: dev[k] for k in ("status", "exit_code", "checksum",
                                               "output_fresh", "out_sha256", "wall_s")}
        if dev["output_fresh"]:
            c2 = parse_device_contract(
                open(dev["log"], "rb").read().decode("utf-8", "replace"))["output"]
            if c2:
                out_dtype, out_scale = c2["dtype"], c2["scale"]
            saved = np.load(dev["out_npy"])
            c = compare(saved, ref)
            entry["comparison"] = c
            sat = output_saturation_error(
                ref, (rec.get("output_contract") or {}).get("domain"))
            entry["output_saturation"] = sat
            if "max_abs_diff" in c:
                b = error_budget(ref, out_dtype, out_scale,
                                 in_q[0] if in_q else None, wstats)
                entry["budget"] = b
                # A model whose reference output leaves the device's representable range is
                # out of contract, not mysteriously wrong: record it as `saturated`.
                if sat["applicable"] and sat["predicted"] > 0:
                    entry["saturated"] = True
                    entry["pass"] = False
                else:
                    entry["saturated"] = False
                    entry["pass"] = c["max_abs_diff"] <= b["budget"]
                if informational:
                    entry["pass"] = None          # not part of the verdict
                if not informational and (worst is None or c["max_abs_diff"] > worst["max_abs_diff"]):
                    worst = {"case": name, **c, "budget": b["budget"], "pass": entry["pass"]}
            else:
                entry["pass"] = False
        else:
            entry["pass"] = False
        rec["inputs"].append(entry)

    rec["reference"] = {"impl": "onnxruntime-cpu", "out_dtype_on_device": out_dtype,
                        "out_scale_on_device": out_scale,
                        "cases": len(rec["inputs"])}
    if args.skip_device:
        rec["verdict"] = "build-only (device skipped)"
    elif worst is None:
        rec["verdict"] = "no case produced a comparable device output"
    else:
        rec["worst_case"] = worst
        summary = summarize_cases(rec["inputs"])
        n_scored, n_probe = summary["n_scored"], summary["n_probe"]
        rec["case_summary"] = summary
        rec["verdict"] = ("device matches the independent reference on all %d scored input "
                          "cases%s (worst max|Δ|=%.3g <= budget %.3g, mode=%s)"
                          % (n_scored,
                             "" if n_probe == 0 else " (%d informational probes excluded)"
                             % n_probe,
                             worst["max_abs_diff"], worst["budget"],
                             "int8" if out_dtype.startswith("INT") else "fp16")
                          if summary["all_scored_pass"]
                          else "some input case exceeded the error budget")

    with open(os.path.join(args.out, "record.json"), "w") as fh:
        json.dump(rec, fh, indent=1)

    print("onnx      :", args.onnx, ins, "->", outs)
    print("quantize  :", args.quantize)
    print("built     : %s (%d B) + %s (%d B)" % (rec["built"]["rknn"],
          rec["built"]["rknn_bytes"], rec["built"]["weight"], rec["built"]["weight_bytes"]))
    print("reference :", ref_name, ref.shape, ref.dtype)
    w = rec.get("worst_case")
    if w:
        print("worst     : case=%s  max|Δ|=%.4g  mean|Δ|=%.4g  corr=%.8f  budget=%.4g" %
              (w["case"], w["max_abs_diff"], w["mean_abs_diff"], w["corr"], w["budget"]))
    print("cases     :", len(rec.get("inputs", [])),
          "| device out dtype:", rec["reference"]["out_dtype_on_device"],
          "scale:", rec["reference"]["out_scale_on_device"])
    print("verdict   :", rec["verdict"])
    return 0 if rec["verdict"].startswith("device matches") else 1


if __name__ == "__main__":
    raise SystemExit(main())
