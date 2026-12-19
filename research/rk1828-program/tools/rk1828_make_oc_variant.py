#!/usr/bin/env python3
"""Make a single-variable oc variant of the supported Conv->Relu ONNX.

The graph, attributes, and spatial dimensions are kept; only the Conv output-channel
axis, bias length, and graph output channel dimension change.  Existing output
channels are retained; if more are needed they are tiled from the existing filters.
"""
from __future__ import annotations

import argparse
import hashlib
import json

import numpy as np
import onnx
from onnx import numpy_helper


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ih", type=int, required=True)
    ap.add_argument("--iw", type=int, required=True)
    ap.add_argument("--oc", type=int, required=True)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()

    m = onnx.load(a.source)
    onnx.checker.check_model(m)
    conv = [n for n in m.graph.node if n.op_type == "Conv"][0]
    inits = {i.name: numpy_helper.to_array(i) for i in m.graph.initializer}
    w = inits[conv.input[1]]
    b = inits[conv.input[2]]
    old_oc, ic, kh, kw = w.shape
    if a.oc <= 0:
        raise SystemExit("oc must be positive")
    reps = (a.oc + old_oc - 1) // old_oc
    w2 = np.concatenate([w] * reps, axis=0)[:a.oc].copy()
    b2 = np.concatenate([b] * reps, axis=0)[:a.oc].copy()
    # Keep all spatial dims exactly as requested; verify the source contract.
    dims_in = [d.dim_value for d in m.graph.input[0].type.tensor_type.shape.dim]
    dims_out = [d.dim_value for d in m.graph.output[0].type.tensor_type.shape.dim]
    if dims_in[1] != ic or dims_out[1] != old_oc:
        raise SystemExit("unexpected source channel dims")
    for d, v in zip(m.graph.input[0].type.tensor_type.shape.dim[2:], (a.ih, a.iw)):
        d.dim_value = v
    for d, v in zip(m.graph.output[0].type.tensor_type.shape.dim[1:], (a.oc, a.ih, a.iw)):
        d.dim_value = v
    for i, init in enumerate(m.graph.initializer):
        arr = numpy_helper.to_array(init)
        if init.name == conv.input[1]:
            m.graph.initializer[i].CopyFrom(numpy_helper.from_array(w2, init.name))
        elif init.name == conv.input[2]:
            m.graph.initializer[i].CopyFrom(numpy_helper.from_array(b2, init.name))
        else:
            raise SystemExit("unexpected initializer %s" % init.name)
    onnx.checker.check_model(m)
    onnx.save(m, a.out)
    rec = {
        "source": a.source, "source_sha256": sha(a.source),
        "out": a.out, "out_sha256": sha(a.out),
        "geometry": {"ih": a.ih, "iw": a.iw, "ic": ic, "oc": a.oc},
        "weight_shape": [int(x) for x in w2.shape],
        "bias_shape": [int(x) for x in b2.shape],
        "weight_values": "source filters retained then tiled to requested oc",
        "graph_ops": [n.op_type for n in m.graph.node],
    }
    if a.json:
        json.dump(rec, open(a.json, "w"), indent=1)
    print(json.dumps(rec, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
