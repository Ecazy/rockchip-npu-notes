
"""Offline analysis of the device output of the vendor-compiled layer (no device calls)."""
import json, sys
from pathlib import Path
import numpy as np

BASE = Path("/home/maoyu/Documents/code/rockchip-npu-notes/research/rk1828-program")
D = BASE / "results/2026-12-01-official-layer"
sys.path.insert(0, str(BASE / "tools"))
import rk1828_layer0_onnx as L


def f16(a):
    return a.astype(np.float16).astype(np.float32)


def fp16_reference(x, w):
    """Same layer, every tensor carried in FP16 between ops (what the vendor FP16 graph does)."""
    x = f16(x)
    g1, g2 = f16(w["g1"]), f16(w["g2"])
    h1 = f16(x / np.sqrt((x ** 2).mean(axis=1, keepdims=True) + L.EPS) * g1[None, :])
    W = {k: f16(w[k]) for k in ("Wq", "Wk", "Wv", "Wo", "Wg", "Wu", "Wd")}
    q = f16(h1 @ W["Wq"].T); k = f16(h1 @ W["Wk"].T); v = f16(h1 @ W["Wv"].T)

    cos, sin = L.rope_tables()
    cos, sin = f16(cos), f16(sin)

    def rope(t, nh):
        half = L.D // 2
        out = np.zeros_like(t)
        for hh in range(nh):
            blk = t[:, hh * L.D:(hh + 1) * L.D]
            r = np.concatenate([-blk[:, half:], blk[:, :half]], axis=1)
            out[:, hh * L.D:(hh + 1) * L.D] = f16(blk * cos + r * sin)
        return out

    qr, kr = rope(q, L.NH), rope(k, L.NKV)
    kk = np.arange(L.M)[:, None]; qq = np.arange(L.M)[None, :]
    maskv = np.where(kk > qq, np.float32(L.MASK), np.float32(0.0))
    at = np.zeros((L.M, L.H), dtype=np.float32)
    for hh in range(L.NH):
        j = hh // L.NKV
        sc = f16((kr[:, j * L.D:(j + 1) * L.D] @ qr[:, hh * L.D:(hh + 1) * L.D].T) / L.SCALE + maskv)
        sc = sc - sc.max(axis=0, keepdims=True)
        p_ = f16(np.exp(sc))
        p_ = f16(p_ / p_.sum(axis=0, keepdims=True))
        at[:, hh * L.D:(hh + 1) * L.D] = f16((v[:, j * L.D:(j + 1) * L.D].T @ p_).T)
    r1 = f16(x + f16(at @ W["Wo"].T))
    h2 = f16(r1 / np.sqrt((r1 ** 2).mean(axis=1, keepdims=True) + L.EPS) * g2[None, :])
    g = f16(h2 @ W["Wg"].T); u = f16(h2 @ W["Wu"].T)
    sig = f16(1.0 / (1.0 + np.exp(-g)))
    return f16(r1 + f16(f16(f16(sig * g) * u) @ W["Wd"].T))


def stats(name, got, ref):
    d = got - ref
    ad = np.abs(d)
    ref_max = float(np.abs(ref).max())
    r = {"case": name, "max_abs_diff": float(ad.max()), "ref_max": ref_max,
         "budget_256": ref_max / 256.0, "within_budget": bool(ad.max() <= ref_max / 256.0),
         "overshoot_x": float(ad.max() / (ref_max / 256.0)),
         "rmse": float(np.sqrt((d ** 2).mean())), "median_abs": float(np.median(ad)),
         "p99_abs": float(np.percentile(ad, 99)),
         "corr": float(np.corrcoef(got.reshape(-1), ref.reshape(-1))[0, 1])}
    return r


def main():
    raw = np.load(D / "device_out_raw.npy")
    ref = np.load(D / "ref.npy")
    got = raw.reshape(1, L.M, L.H).astype(np.float32)
    assert got.size == ref.size
    w = L.weights()
    x = np.load(D / "x.npy").reshape(L.M, L.H)
    r32 = stats("device vs float32 numpy reference", got[0], ref[0])
    f16ref = fp16_reference(x, w)
    r16 = stats("device vs FP16-tensor numpy reference", got[0], f16ref)
    r16_32 = stats("FP16 reference vs float32 reference", f16ref, ref[0])
    d = np.abs(got[0] - ref[0])
    idx = np.dstack(np.unravel_index(np.argsort(d.ravel())[-5:][::-1], d.shape))[0]
    top = [{"row": int(i), "col": int(j), "device": float(got[0, i, j]),
            "ref_f32": float(ref[0, i, j]), "abs_diff": float(d[i, j])} for i, j in idx]
    per_row = d.max(axis=1)
    out = {"device_out": str(D / "device_out_raw.npy"), "reports": [r32, r16, r16_32],
           "top5_errors": top,
           "worst_row": int(per_row.argmax()), "worst_row_abs_max": float(per_row.max()),
           "rows_over_budget": int((per_row > r32["budget_256"]).sum()),
           "rows_total": int(per_row.size),
           "note": "device output reshaped flat -> (1,280,576); the tool dumps output[0] as a flat npy"}
    (D / "check_device.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
