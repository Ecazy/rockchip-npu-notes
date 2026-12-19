#!/usr/bin/env python3
"""Generate the frozen w8a8 A-layout command plan for the current restricted family.

Scope (checked, not extrapolated):
  ic=8, oc=16, k=3, s=1, p=1, input=output, N%32==0, A layout.
  The template must be the same-source-weight 18x16 w8a8 trace; the target model must
  have the same w8a8 weight family.  The vendor target model is used as the container
  shell (int8 quant metadata/weight); only the command plan is generated here.

The plan was fitted on 18/20/22x16 w8a8 traces.  `DPU+0x040` uses the same-weight
fixed-point relation `20813*in_q//out_q+7`; `DPU+0x048` stays template-constant for the
same weight family.  This is NOT a general arbitrary-weight quantizer.
"""
from __future__ import annotations
import argparse, hashlib, json, struct, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import rk1828_cfg_retarget as cr

DEFAULT_TEMPLATE = "results/2026-11-25-w8a8-fit/fit-18x16-w8a8/vendor-trace.json"
# SHA-256 over Conv weight+bias names/dtype/shape/bytes of the source ONNX.  The current
# DPU+0x040 formula is fitted for this weight family only; arbitrary weights must refuse.
ALLOWED_WEIGHT_FINGERPRINT = "9a99f30bc3b6de85157920cb60c4a91de70d03552f5d26ea88989eb58f6fa57c"
# Target-model hash -> source weight/bias fingerprint.  This binds the actual model that
# will be used as the shell; checking a separately supplied ONNX alone is insufficient.
ALLOWED_TARGET_MODELS = {
    "f748c497069fac590b6f97ca161e45f2a05dd2467f97a88b4a36066a55cb7d56":
        ALLOWED_WEIGHT_FINGERPRINT,
    "73291fe0807fec05fd0f481c05304d7888fa5441bc240864061d0b9c69f72e29":
        ALLOWED_WEIGHT_FINGERPRINT,
    "4aecf3b5e764db89eec5b6c735bd591e7406ec2d0249b661dc6fb023ec0bedcc":
        ALLOWED_WEIGHT_FINGERPRINT,
    "6e5311755dcc05d03211d2e704633e004e254f713f47eb5023f93e254344a0f8":
        ALLOWED_WEIGHT_FINGERPRINT,
}


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def weight_fingerprint(source_onnx: str) -> str:
    import onnx, numpy as np
    from onnx import numpy_helper
    m = onnx.load(source_onnx)
    conv = [n for n in m.graph.node if n.op_type == "Conv"][0]
    inits = {i.name: numpy_helper.to_array(i) for i in m.graph.initializer}
    h = hashlib.sha256()
    for name in (conv.input[1], conv.input[2]):
        a = np.ascontiguousarray(inits[name])
        h.update(name.encode())
        h.update(str(a.dtype).encode())
        h.update(str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def target_scales(model: str) -> tuple:
    import rknn.fbs.Header as H
    d = Path(model).read_bytes()
    hs = struct.unpack_from("<Q", d, 0x38)[0]
    desc = 0x50 + hs + struct.unpack_from("<Q", d, 0x48)[0]
    h = H.Header.GetRootAs(d, 0x50)
    io = h.IoConfigs(0)
    return (float(io.Inputs(0).ScaleAsNumpy()[0]),
            int(io.Inputs(0).ZeroPointAsNumpy()[0]),
            float(io.Outputs(0).ScaleAsNumpy()[0]),
            int(io.Outputs(0).ZeroPointAsNumpy()[0]),
            io.Inputs(0).ShapeAsNumpy().tolist(), io.Outputs(0).ShapeAsNumpy().tolist())


def build_spec(g: dict, template: str, template_scales: tuple) -> dict:
    N = "(oh * ow)"; TIN = "((ih * iw + 15) // 16)"
    TOUT = "((oh * ow + 15) // 16)"; N32 = "((" + N + " + 31) // 32)"
    fw = []
    def add(word, expr, occ):
        fw.append({"word": word,
                   "name": "w8_" + word.replace("+", "_").replace("0x", "").lower() + "_" + str(occ[0]) if occ != "all" else "w8_" + word.replace("+", "_").replace("0x", "").lower() + "_all",
                   "expr": expr, "occ": occ})
    add("CNA+0x030", "(iw - 1) << 16 | (ih - 1)", "all")
    add("CNA+0x038", N + " - 1", "all")
    add("CNA+0x060", "4 * (((ih * iw + 3) // 4) * 4)", "all")
    add("CNA+0x098", "(ih - 2) // 4", "all")
    add("CORE+0x024", "(oh - 1) << 16 | (ow - 1)", "all")
    add("DPU+0x020", "(oh - 1) << 16 | (ow - 1)", [0])
    add("DPU+0x028", "(oh - 1) << 16 | (ow - 1)", [0])
    add("DPU+0x038", N, [0])
    add("DPU+0x040", "20813 * in_q // out_q + 7", [0])
    add("DPU_RDMA+0x030", "(oh - 1) << 16 | (ow - 1)", [0])
    add("DPU+0x030", "0x04440000 + 512 * " + TIN, [1])
    add("DPU+0x020", "((" + N32 + " - 1) << 16) | 31", [1])
    add("DPU+0x028", "(fac_a(" + N + " // 32) - 1) << 16 | (fac_b(" + N + " // 32) - 1)", [1])
    add("DPU+0x02c", N, [1])
    add("DPU+0x038", N + " // 32", [1])
    add("DPU+0x03c", N + " - " + N + " // 32", [1])
    add("DPU_RDMA+0x030", "((" + N32 + " - 1) << 16) | 31", [1])
    add("DPU+0x030", "0x04440000 + 512 * (2 * " + TOUT + ")", [3])
    add("DPU_RDMA+0x054", "0x04440000 + 512 * " + TIN, [2])
    add("DPU+0x024", "(" + N + " * 16 - 1) * 0x10001", [2])
    add("DPU_RDMA+0x038", N + " * 16 - 1", [2])
    add("DPU_RDMA+0x054", "0x04440000 + 512 * (2 * " + TOUT + ")", [4])
    in_scale, in_zp, out_scale, out_zp, _, _ = template_scales
    return {"template_trace": str(Path(cr.resolve_path(template)).resolve()),
            "template_geometry": {**g, "ih": 18, "iw": 16, "in_q": round(in_scale * 2 ** 24),
                                   "out_q": round(out_scale * 2 ** 24)},
            "target_geometry": {**g, "in_q": round(g["in_scale"] * 2 ** 24),
                                 "out_q": round(g["out_scale"] * 2 ** 24)},
            "formula_words": fw}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-model", required=True)
    ap.add_argument("--source-onnx", required=True,
                    help="source ONNX; its Conv weight/bias fingerprint must match the frozen family")
    ap.add_argument("--out-trace", required=True)
    ap.add_argument("--template", default=DEFAULT_TEMPLATE)
    ap.add_argument("--ih", type=int, required=True)
    ap.add_argument("--iw", type=int, required=True)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--s", type=int, default=1)
    ap.add_argument("--p", type=int, default=1)
    ap.add_argument("--ic", type=int, default=8)
    ap.add_argument("--oc", type=int, default=16)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    if (a.ic, a.oc, a.k, a.s, a.p) != (8, 16, 3, 1, 1):
        raise SystemExit("w8a8 generator is restricted to ic8/oc16/k3s1p1")
    ih, iw = a.ih, a.iw
    N = ih * iw
    if N % 32 != 0:
        raise SystemExit("w8a8 generator is restricted to A layout N%32==0; got N=%d" % N)
    wf = weight_fingerprint(a.source_onnx)
    target_hash = sha(a.target_model)
    if target_hash not in ALLOWED_TARGET_MODELS:
        raise SystemExit("target model %s is not in the frozen w8a8 target whitelist; "
                         "refuse to generate" % target_hash)
    if wf != ALLOWED_TARGET_MODELS[target_hash] or wf != ALLOWED_WEIGHT_FINGERPRINT:
        raise SystemExit("source ONNX weight/bias fingerprint %s does not match the "
                         "whitelisted target model %s; refuse to generate"
                         % (wf, target_hash))
    iss, izp, oss, ozp, ishape, oshape = target_scales(a.target_model)
    if ishape != [1, 1, ih, iw, 32]:
        raise SystemExit("target input shape %s does not match requested %dx%d w8a8 layout"
                         % (ishape, ih, iw))
    if oshape != [1, a.oc, ih, iw]:
        raise SystemExit("target output shape %s does not match requested oc=%d %dx%d"
                         % (oshape, a.oc, ih, iw))
    g = {"ih": ih, "iw": iw, "ic": a.ic, "oc": a.oc, "k": a.k, "s": a.s, "p": a.p,
         "in_scale": iss, "in_zp": izp, "out_scale": oss, "out_zp": ozp}
    # template model scales are read from the fit target model next to the trace
    template_model = str(Path(cr.resolve_path(a.template)).parent / "target" / "model.rknn")
    tscales = target_scales(template_model)
    spec = build_spec(g, a.template, tscales)
    gen, rec = cr.retarget(json.load(open(cr.resolve_path(spec["template_trace"]))), spec)
    Path(a.out_trace).write_text(json.dumps(gen, indent=1) + "\n")
    out = {"target_model": str(Path(a.target_model).resolve()),
           "source_onnx": str(Path(a.source_onnx).resolve()),
           "weight_fingerprint": wf, "weight_fingerprint_allowed": ALLOWED_WEIGHT_FINGERPRINT,
           "target_model_whitelisted": True,
           "target_model_sha256": sha(a.target_model), "template": spec["template_trace"],
           "template_sha256": sha(spec["template_trace"]), "geometry": g,
           "quant_contract": {"in_scale": iss, "in_zp": izp, "out_scale": oss, "out_zp": ozp,
                              "input_shape": ishape, "output_shape": oshape},
           "out_trace": str(Path(a.out_trace).resolve()), "out_trace_sha256": sha(a.out_trace),
           "writes": len(cr.flatten(gen)), "formula_words": spec["formula_words"],
           "spec_sha256": hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()}
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1)[:4000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
