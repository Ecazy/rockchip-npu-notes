
"""Build a vendor-compilable ONNX for SmolLM2-135M decoder layer 0 (prefill, M=280).

The math is a 1:1 transcription of results/2026-12-03-layer/e2e_full_layer.py:261-300
(the reference block that our own control stack was accepted against).  Weights are
read straight out of the BF16 safetensors (bf16 bits -> float32), which is exactly
what that reference does.

Outputs, in the --out directory:
  layer0.onnx     static-shape FP32 graph, input x[1,280,576] -> output y[1,280,576]
  x.npy           the frozen input, x = RandomState(2026).randn(280,576)*0.5
  ref.npy         numpy float32 reference (280,576)   (== e2e ref.T)
  check.json      onnxruntime-vs-numpy elementwise comparison
"""
import argparse, json, struct, sys
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, TensorProto, numpy_helper

BASE = Path("/home/maoyu/Documents/code/rockchip-npu-notes/research/rk1828-program")
SAFETENSORS = BASE / "results/2026-12-02-llm-p0/assets/model.safetensors"

M = 280          # tokens
H = 576          # hidden
NH = 9           # query heads
NKV = 3          # kv heads
D = 64           # head dim
I = 1536         # mlp intermediate
EPS = 1e-5
THETA = 100000.0
SCALE = 8.0      # 1/sqrt(D)
MASK = -1e4


def read_bf16(name):
    """bf16 bit pattern -> float32, same as the accepted reference."""
    with open(SAFETENSORS, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
        off = 8 + n
        a, b = hdr[name]["data_offsets"]
        f.seek(off + a)
        raw = f.read(b - a)
        shape = hdr[name]["shape"]
    u16 = np.frombuffer(raw, dtype=np.uint16)
    return ((u16.astype(np.uint32) << 16).view(np.float32)).reshape(shape)


def weights():
    p = "model.layers.0."
    return dict(
        g1=read_bf16(p + "input_layernorm.weight"),
        g2=read_bf16(p + "post_attention_layernorm.weight"),
        Wq=read_bf16(p + "self_attn.q_proj.weight"),
        Wk=read_bf16(p + "self_attn.k_proj.weight"),
        Wv=read_bf16(p + "self_attn.v_proj.weight"),
        Wo=read_bf16(p + "self_attn.o_proj.weight"),
        Wg=read_bf16(p + "mlp.gate_proj.weight"),
        Wu=read_bf16(p + "mlp.up_proj.weight"),
        Wd=read_bf16(p + "mlp.down_proj.weight"),
    )


def rope_tables():
    half = D // 2
    freq = THETA ** (-2.0 * np.arange(half, dtype=np.float32) / D)
    ang = np.arange(M, dtype=np.float32)[:, None] * freq[None, :]
    cos = np.concatenate([np.cos(ang), np.cos(ang)], axis=1)
    sin = np.concatenate([np.sin(ang), np.sin(ang)], axis=1)
    return cos.astype(np.float32), sin.astype(np.float32)


def rot_matrix():
    """x @ R == rotate_half(x) = concat(-x[32:], x[:32]) on the last axis."""
    R = np.zeros((D, D), dtype=np.float32)
    for j in range(D // 2):
        R[D // 2 + j, j] = -1.0
        R[j, j + D // 2] = 1.0
    return R


def build_graph(w, variant="full"):
    inits = []

    def C(name, arr):
        inits.append(numpy_helper.from_array(np.ascontiguousarray(arr.astype(np.float32)), name))
        return name

    def CI(name, arr):
        inits.append(numpy_helper.from_array(np.ascontiguousarray(arr.astype(np.int64)), name))
        return name

    def node(op, ins, outs, **kw):
        return helper.make_node(op, ins, outs, **kw)

    nodes = []
    nid = [0]

    def uid(base):
        nid[0] += 1
        return "%s_%d" % (base, nid[0])

    # ---- constants
    C("eps", np.array([EPS], np.float32))
    C("inv_scale", np.array([1.0 / SCALE], np.float32))
    C("g1", w["g1"])
    C("g2", w["g2"])
    cos, sin = rope_tables()
    C("cos", cos.reshape(1, 1, M, D))
    C("sin", sin.reshape(1, 1, M, D))
    C("R", rot_matrix())
    kk = np.arange(M)[:, None]
    qq = np.arange(M)[None, :]
    mask = np.where(kk > qq, np.float32(MASK), np.float32(0.0)).reshape(1, 1, M, M)
    C("mask", mask)
    if variant == "full":
        C("WqT", w["Wq"].T)
        C("WkT", w["Wk"].T)
        C("WvT", w["Wv"].T)
        C("WoT", w["Wo"].T)
    C("WgT", w["Wg"].T)
    C("WuT", w["Wu"].T)
    C("WdT", w["Wd"].T)

    # ---- RMSNorm 1
    sq = uid("sq"); nodes.append(node("Mul", ["x", "x"], [sq]))
    mn = uid("mean"); nodes.append(node("ReduceMean", [sq], [mn], axes=[-1], keepdims=1))
    ad = uid("adde"); nodes.append(node("Add", [mn, "eps"], [ad]))
    rt = uid("sqrt"); nodes.append(node("Sqrt", [ad], [rt]))
    nz = uid("norm"); nodes.append(node("Div", ["x", rt], [nz]))
    h1 = uid("h1"); nodes.append(node("Mul", [nz, "g1"], [h1]))

    if variant == "full":
        q = uid("q"); nodes.append(node("MatMul", [h1, "WqT"], [q]))
        k = uid("k"); nodes.append(node("MatMul", [h1, "WkT"], [k]))
        v = uid("v"); nodes.append(node("MatMul", [h1, "WvT"], [v]))

        def split_heads(t, nh, tag):
            r = uid(tag + "_r"); nodes.append(node("Reshape", [t, CI(tag + "_shape", np.array([1, M, nh, D]))], [r]))
            p = uid(tag + "_p"); nodes.append(node("Transpose", [r], [p], perm=[0, 2, 1, 3]))
            return p

        qh = split_heads(q, NH, "qh")
        kh = split_heads(k, NKV, "kh")
        vh = split_heads(v, NKV, "vh")

        def rope(t, tag):
            # rope(t) = t*cos + (t @ R)*sin.  Written as MatMul(t*sin, R) + t*cos so that no Mul
            # consumes a MatMul output: the toolkit's _p_fuse_mul_into_gemm crashes on
            # Mul(MatMul(...), <4-D const>) ("operands could not be broadcast (64,64) (1,1,280,64)").
            a = uid(tag + "_c"); nodes.append(node("Mul", [t, "cos"], [a]))
            s = uid(tag + "_s"); nodes.append(node("Mul", [t, "sin"], [s]))
            rr = uid(tag + "_rot"); nodes.append(node("MatMul", [s, "R"], [rr]))
            o = uid(tag + "_o"); nodes.append(node("Add", [a, rr], [o]))
            return o

        qr = rope(qh, "qr")
        kr = rope(kh, "kr")

        # GQA repeat: e2e maps query head h -> kv head h//3, i.e. [k0,k0,k0,k1,k1,k1,k2,k2,k2].
        # A plain Tile on axis 1 would interleave instead, so split, expand and re-merge.
        def kv_repeat(t, tag):
            a = uid(tag + "_u"); nodes.append(node("Reshape", [t, CI(tag + "_us", np.array([1, NKV, 1, M, D]))], [a]))
            b = uid(tag + "_t"); nodes.append(node("Tile", [a, CI(tag + "_rp", np.array([1, 1, NH // NKV, 1, 1]))], [b]))
            c = uid(tag + "_m"); nodes.append(node("Reshape", [b, CI(tag + "_ms", np.array([1, NH, M, D]))], [c]))
            return c

        kr9 = kv_repeat(kr, "kr9")
        vr9 = kv_repeat(vh, "vr9")

        qT = uid("qT"); nodes.append(node("Transpose", [qr], [qT], perm=[0, 1, 3, 2]))
        s = uid("score"); nodes.append(node("MatMul", [kr9, qT], [s]))
        s2 = uid("scaled"); nodes.append(node("Mul", [s, "inv_scale"], [s2]))
        s3 = uid("masked"); nodes.append(node("Add", [s2, "mask"], [s3]))
        p = uid("prob"); nodes.append(node("Softmax", [s3], [p], axis=2))
        pT = uid("probT"); nodes.append(node("Transpose", [p], [pT], perm=[0, 1, 3, 2]))
        o = uid("ctx"); nodes.append(node("MatMul", [pT, vr9], [o]))
        o3 = uid("ctx_p"); nodes.append(node("Transpose", [o], [o3], perm=[0, 2, 1, 3]))
        o4 = uid("ctx_r"); nodes.append(node("Reshape", [o3, CI("ctx_shape", np.array([1, M, H]))], [o4]))
        olin = uid("olin"); nodes.append(node("MatMul", [o4, "WoT"], [olin]))
        r1 = uid("res1"); nodes.append(node("Add", ["x", olin], [r1]))
    else:
        r1 = "x"

    # ---- RMSNorm 2
    sq2 = uid("sq2"); nodes.append(node("Mul", [r1, r1], [sq2]))
    mn2 = uid("mean2"); nodes.append(node("ReduceMean", [sq2], [mn2], axes=[-1], keepdims=1))
    ad2 = uid("adde2"); nodes.append(node("Add", [mn2, "eps"], [ad2]))
    rt2 = uid("sqrt2"); nodes.append(node("Sqrt", [ad2], [rt2]))
    nz2 = uid("norm2"); nodes.append(node("Div", [r1, rt2], [nz2]))
    h2 = uid("h2"); nodes.append(node("Mul", [nz2, "g2"], [h2]))

    # ---- SwiGLU + down + residual
    g = uid("gate"); nodes.append(node("MatMul", [h2, "WgT"], [g]))
    u = uid("up"); nodes.append(node("MatMul", [h2, "WuT"], [u]))
    sg = uid("sig"); nodes.append(node("Sigmoid", [g], [sg]))
    s1 = uid("silu"); nodes.append(node("Mul", [sg, g], [s1]))
    gu = uid("gu"); nodes.append(node("Mul", [s1, u], [gu]))
    dn = uid("down"); nodes.append(node("MatMul", [gu, "WdT"], [dn]))
    y = uid("y"); nodes.append(node("Add", [r1, dn], [y]))

    graph = helper.make_graph(
        nodes, "smollm2_layer0_" + variant,
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, M, H])],
        [helper.make_tensor_value_info(y, TensorProto.FLOAT, [1, M, H])],
        inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)],
                              producer_name="rk1828-official-layer")
    model.ir_version = 8
    onnx.checker.check_model(model)
    return model


def rope_ref(t, nh):
    half = D // 2
    out = np.zeros_like(t)
    cos, sin = rope_tables()
    for hh in range(nh):
        blk = t[:, hh * D:(hh + 1) * D]
        r = np.concatenate([-blk[:, half:], blk[:, :half]], axis=1)
        out[:, hh * D:(hh + 1) * D] = blk * cos + r * sin
    return out


def numpy_reference(x, w, variant="full"):
    """Transcription of e2e_full_layer.py's verification block (float32 weights)."""
    g1, g2 = w["g1"], w["g2"]
    h1r = x / np.sqrt((x ** 2).mean(axis=1, keepdims=True) + EPS) * g1[None, :]
    if variant == "full":
        qr = rope_ref(h1r @ w["Wq"].T, NH)
        kr = rope_ref(h1r @ w["Wk"].T, NKV)
        vr = h1r @ w["Wv"].T
        kk = np.arange(M)[:, None]
        qq = np.arange(M)[None, :]
        maskv = np.where(kk > qq, np.float32(MASK), np.float32(0.0))
        at = np.zeros((M, H), dtype=np.float32)
        for hh in range(NH):
            j = hh // NKV
            sc = (kr[:, j * D:(j + 1) * D] @ qr[:, hh * D:(hh + 1) * D].T) / SCALE + maskv
            sc = sc - sc.max(axis=0, keepdims=True)
            p_ = np.exp(sc)
            p_ = p_ / p_.sum(axis=0, keepdims=True)
            at[:, hh * D:(hh + 1) * D] = (vr[:, j * D:(j + 1) * D].T @ p_).T
        r1r = x + at @ w["Wo"].T
    else:
        r1r = x
    h2r = r1r / np.sqrt((r1r ** 2).mean(axis=1, keepdims=True) + EPS) * g2[None, :]
    gr = h2r @ w["Wg"].T
    ur = h2r @ w["Wu"].T
    return r1r + (gr / (1.0 + np.exp(-gr)) * ur) @ w["Wd"].T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--variant", choices=("full", "mlp"), default="full")
    ap.add_argument("--skip-ort", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    w = weights()
    x = (np.random.RandomState(2026).randn(M, H).astype(np.float32) * 0.5)
    np.save(out / "x.npy", x[None])
    ref = numpy_reference(x, w, a.variant).astype(np.float32)
    np.save(out / "ref.npy", ref[None])

    model = build_graph(w, a.variant)
    name = "layer0.onnx" if a.variant == "full" else "layer0_mlp_only.onnx"
    onnx.save(model, str(out / name))
    print("wrote %s (%d bytes, %d nodes)" % (out / name, (out / name).stat().st_size, len(model.graph.node)))

    rec = {"variant": a.variant, "onnx": str(out / name), "nodes": len(model.graph.node),
           "weights": {k: {"shape": list(v.shape), "absmax": float(np.abs(v).max())} for k, v in w.items()}}
    if not a.skip_ort:
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        sess = ort.InferenceSession(str(out / name), so, providers=["CPUExecutionProvider"])
        y = sess.run(None, {"x": x[None]})[0]
        got = y[0]
        e = float(np.max(np.abs(got - ref)))
        ref_max = float(np.max(np.abs(ref)))
        rec.update({"ort": ort.__version__, "providers": sess.get_providers(),
                    "out_shape": list(y.shape),
                    "max_abs_diff": e, "ref_max": ref_max,
                    "budget": ref_max / 256.0, "within": bool(e <= ref_max / 256.0),
                    "corr": float(np.corrcoef(got.reshape(-1), ref.reshape(-1))[0, 1]),
                    "finite": bool(np.isfinite(got).all())})
        np.save(out / "ort_out.npy", y)
        print(json.dumps({k: rec[k] for k in ("max_abs_diff", "ref_max", "budget", "within", "corr")}, indent=1))
    (out / ("check.json" if a.variant == "full" else "check_mlp_only.json")).write_text(json.dumps(rec, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
