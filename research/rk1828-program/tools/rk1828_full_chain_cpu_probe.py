#!/usr/bin/env python3
"""CPU A (official BF16) / B (independent FP16) full 3-layer chain runner."""
from __future__ import annotations
import argparse, hashlib, json, sys, time, traceback
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import rk1828_layer1_prepare as L1
import rk1828_official_bf16_runner as A
import rk1828_independent_fp16_model as B

def _sha(b): return hashlib.sha256(b).hexdigest()
def _write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name+".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, sort_keys=True)+"\n", encoding="utf-8")
    tmp.replace(path)

def run(path: str, out: Path, tokens: int, doc: str = "encyclopedia_dev"):
    out.mkdir(parents=True, exist_ok=True); stages = out/"stages"; stages.mkdir(exist_ok=True)
    result = {"schema": "rk1828-full-chain-cpu-v1", "path": path, "out_dir": str(out),
              "doc_id": doc, "tokens": int(tokens), "ok": False,
              "path_definition": {
                  "A": "official pinned Qwen4MoeTextDecoderLayer BF16 (transformers 5.27.1 runtime + archived pinned modeling files)",
                  "A16": "official pinned Qwen4MoeTextDecoderLayer FP16 (same pinned modeling code; BF16 checkpoint values converted to FP16)",
                  "B": "independent CPU FP16 implementation (FP16 weights/activations; routed experts FP32 accumulation from FP16 values)",
              }.get(path, path)}
    t0 = time.monotonic()
    try:
        tok = L1._doc_token_ids(B.ROOT1, doc)[:int(tokens)]
        result["token_ids"] = tok
        result["token_ids_sha256"] = _sha(np.asarray(tok, dtype="<i4").tobytes())
        if path == "A":
            o = A.run_official_bf16_chain(tok, num_tokens=tokens, verbose=True)
        elif path == "A16":
            o = A.run_official_fp16_chain(tok, num_tokens=tokens, verbose=True)
        elif path == "B":
            o = B.run_independent_fp16_chain(tok, num_tokens=tokens, verbose=True)
        else:
            raise ValueError(path)
        result["dtype"] = {"A": "bfloat16", "A16": "float16", "B": "float16"}[path]
        result["wall_ms"] = round((time.monotonic()-t0)*1000.0, 3)
        result["layer_ms"] = o.get("layer_ms")
        result["official_layer_load_ms"] = o.get("layer_load_ms")
        result["official_layer_ms"] = {f"layer{i}": o.get(f"layer{i}_ms") for i in range(3)} if "layer0_ms" in o else None
        arrs = {}
        for l in range(3):
            for key in ("hidden_in", "hidden_out", "moe_in", "moe_out", "router_logits", "router_ids", "router_alpha", "router_probs"):
                arr = np.ascontiguousarray(o[key][l])
                np.save(stages / f"{key}_L{l}.npy", arr)
                arrs[f"{key}_L{l}"] = {"shape": list(arr.shape), "dtype": str(arr.dtype),
                                       "sha256": _sha(np.ascontiguousarray(arr, dtype="<f4").tobytes())}
        emb = None
        for kk in ("initial_embedding_f32", "initial_embedding_bf16_f32", "initial_embedding_fp16_f32"):
            if o.get(kk) is not None:
                emb = o.get(kk); break
        if emb is None:
            raise RuntimeError("missing initial embedding array")
        np.save(stages / "initial_embedding.npy", np.ascontiguousarray(emb))
        arrs["initial_embedding"] = {"shape": list(emb.shape), "sha256": _sha(np.ascontiguousarray(emb, dtype="<f4").tobytes())}
        result["arrays"] = arrs
        result["ok"] = bool(all(np.isfinite(np.asarray(o[key][l])).all()
                                for l in range(3) for key in ("hidden_out", "moe_out")))
        if not result["ok"]:
            result["failure_class"] = "nonfinite"
    except BaseException as exc:
        result["exception"] = {"type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc()}
        result["failure_class"] = "exception"; result["ok"] = False
    result["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    _write(out/"result.json", result)
    print(json.dumps({"ok": result["ok"], "path": path, "wall_ms": result.get("wall_ms"),
                      "failure_class": result.get("failure_class")}, indent=2))
    return 0 if result["ok"] else 2

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--path", choices=["A","A16","B"], required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--tokens", type=int, default=64)
    ap.add_argument("--doc", default="encyclopedia_dev")
    a=ap.parse_args()
    return run(a.path, a.out_dir.resolve(), a.tokens, a.doc)
if __name__=="__main__": raise SystemExit(main())
