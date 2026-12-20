#!/usr/bin/env python3
"""Build variant-specific (FP16 / W4A16 g32 / g128) MoE sublayer CPU references.

Routed slot references for W4 variants are computed from the exact dequantized
W4 payloads in the residency caches (same bytes the device receives).  Shared
references are computed from the exact quantified shared weights used by each
variant.  FP16 references reuse the frozen archived route references.
All CPU references use FP32 BLAS matmul; the runtime host shared path uses the
same BLAS formula, so device verification keeps the frozen budget envelopes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"
HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import rk1828_moe_dispatch as MD  # noqa: E402
import rk1828_moe_reference as MR  # noqa: E402
import rk1828_moe_sublayer as SL  # noqa: E402
import rk1828_w4a16 as W4  # noqa: E402
import rk1828_w4a16_sublayer_core as SC  # noqa: E402

ROOTS = SC.ROOTS
CACHE_DIRS = SC.CACHE_DIRS
VARIANTS = ("fp16", "w4a16_g32", "w4a16_g128")
GROUPS = {"fp16": None, "w4a16_g32": 32, "w4a16_g128": 128}
ROUTE_SETS = {
    0: ["encyclopedia_dev_T1", "encyclopedia_dev_T8", "encyclopedia_dev_T32",
        "code_dev_T8", "dialogue_dev_T8"],
    1: ["encyclopedia_dev_T1", "encyclopedia_dev_T8", "encyclopedia_dev_T32",
        "code_dev_T8", "dialogue_dev_T8", "layer1_coverage_T32"],
    2: ["encyclopedia_dev_T1", "encyclopedia_dev_T8", "encyclopedia_dev_T32",
        "layer2_coverage_T32"],
}
COVERAGE_NAMES = {"layer1_coverage_T32", "layer2_coverage_T32"}


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
                   encoding="utf-8")
    tmp.replace(path)


def _blas(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (np.ascontiguousarray(a, dtype=np.float32) @
            np.ascontiguousarray(b, dtype=np.float32)).astype(np.float32)


def _open_cache(variant: str):
    cache_dir = CACHE_DIRS[variant]
    man = json.loads((cache_dir / "manifest.json").read_text(encoding="utf-8"))
    by_key = {(int(e["layer"]), int(e["expert"])): e for e in man["entries"]}
    return man, by_key, cache_dir / "weights.bin"


def _read_block(fh_path: Path, entry: dict) -> bytes:
    with fh_path.open("rb") as fh:
        fh.seek(int(entry["block_offset"]))
        blob = fh.read(int(entry["block_bytes"]))
    if len(blob) != int(entry["block_bytes"]):
        raise RuntimeError(f"short cache block L{entry['layer']}/e{entry['expert']}")
    if _sha(blob) != entry["block_sha256"]:
        raise RuntimeError(f"cache sha mismatch L{entry['layer']}/e{entry['expert']}")
    return blob


def _dequant_expert(blob: bytes, entry: dict, group: int) -> dict[str, np.ndarray]:
    shapes = {"Wg": (2048, 512), "Wu": (2048, 512), "Wd": (512, 2048)}
    out = {}
    for name in SC.W4_MATRIX_ORDER:
        off = int(entry["matrix_offsets"][name])
        n = int(entry["matrices"][name]["bytes"])
        payload = blob[off:off + n]
        dec = W4.unpack_w4a16(payload, shapes[name][0], shapes[name][1], group)
        out[name] = np.ascontiguousarray(dec["W"], dtype=np.float32)
    return out


def _routed_slot_ref(X: np.ndarray, ids: np.ndarray, variant: str, layer: int,
                     cache_state) -> np.ndarray:
    T, K = ids.shape
    x32 = X.astype(np.float32)
    slot = np.zeros((T, K, x32.shape[1]), dtype=np.float32)
    entries_by_expert: dict[int, list[tuple[int, int, int]]] = {}
    for t in range(T):
        for s in range(K):
            entries_by_expert.setdefault(int(ids[t, s]), []).append((t, s, t))
    if variant == "fp16":
        # Frozen archived references cover FP16 exactly; not called normally.
        raise RuntimeError("fp16 uses archived reference")
    man, by_key, weights_path = cache_state
    group = GROUPS[variant]
    for e in sorted(entries_by_expert):
        ent = by_key[(int(layer), int(e))]
        blob = _read_block(weights_path, ent)
        w = _dequant_expert(blob, ent, group)
        tokens = [t for (t, _s, _x) in entries_by_expert[e]]
        x = x32[tokens]
        g = _blas(x, w["Wg"])
        u = _blas(x, w["Wu"])
        z = (MR.silu_fp32(g) * u).astype(np.float32)
        f = _blas(z, w["Wd"])
        for row_idx, (t, s, _x) in enumerate(entries_by_expert[e]):
            slot[t, s] = f[row_idx]
    return slot


def _shared_ref(X: np.ndarray, variant: str, sw: dict, sw_eff: dict) -> np.ndarray:
    x32 = X.astype(np.float32)
    g = _blas(x32, sw_eff["wg_fp32"])
    u = _blas(x32, sw_eff["wu_fp32"])
    z = (MR.silu_fp32(g) * u).astype(np.float32)
    return _blas(z, sw_eff["wd_fp32"])


def build_layer(layer: int, routes: list[str], variants: list[str], out_root: Path,
                overwrite: bool = False) -> dict:
    root = ROOTS[int(layer)]
    sw = SC.load_shared_weights_layer(layer)
    sw_eff_by_variant = {}
    for v in variants:
        _blobs, _offs, deq = SC.shared_payloads_for_variant(sw, v)
        sw_eff_by_variant[v] = {
            "wg_fp32": deq["wg_fp32"], "wu_fp32": deq["wu_fp32"],
            "wd_fp32": deq["wd_fp32"], "gate_w32": sw["gate_w32"],
        }
    cache_states = {}
    for v in variants:
        if v != "fp16":
            cache_states[v] = _open_cache(v)
    summary = {"layer": int(layer), "routes": {}}
    for name in routes:
        d = root / "routes" / name
        X = np.load(d / "X.npy").astype(np.float16)
        ids = np.load(d / "ids.npy").astype(np.int32)
        alpha = np.load(d / "alpha.npy").astype(np.float32)
        is_cov = name in COVERAGE_NAMES
        route_summary = {"coverage": bool(is_cov), "T": int(X.shape[0]),
                         "variants": {}}
        if not is_cov:
            gate_logit = np.load(d / "reference/gate_logit_fp32.npy").astype(np.float32)
            gate_sig = np.load(d / "reference/gate_sigmoid_fp32.npy").astype(np.float32)
        for v in variants:
            out_dir = out_root / f"layer{layer}"
            out_dir.mkdir(parents=True, exist_ok=True)
            path = out_dir / f"{name}__{v}.npz"
            if path.exists() and not overwrite:
                z = np.load(path)
                rec = {"path": str(path), "sha256": _sha(path.read_bytes()),
                       "keys": sorted(z.files), "cached": True}
                route_summary["variants"][v] = rec
                continue
            t0 = time.monotonic()
            if v == "fp16":
                ref_slot = np.load(d / "reference/slot_F.npy").astype(np.float32)
                if is_cov:
                    arrays = {"slot_F": ref_slot}
                else:
                    arrays = {
                        "slot_F": ref_slot,
                        "routed_Y": np.load(d / "reference/fused_fp32.npy").astype(np.float32),
                        "shared_F": np.load(d / "reference/shared_F_fp32.npy").astype(np.float32),
                        "gate_logit": gate_logit,
                        "gate_sig": gate_sig,
                        "gated": np.load(d / "reference/gated_shared_fp32.npy").astype(np.float32),
                        "Y_full": np.load(d / "reference/Y_full_fp32.npy").astype(np.float32),
                    }
            else:
                ref_slot = _routed_slot_ref(X, ids, v, layer, cache_states[v])
                if is_cov:
                    arrays = {"slot_F": ref_slot}
                else:
                    routed_Y = MD.combine_fp32(ref_slot, alpha)
                    shared_F = _shared_ref(X, v, sw, sw_eff_by_variant[v])
                    gated = (gate_sig * shared_F).astype(np.float32)
                    Y_full = (routed_Y + gated).astype(np.float32)
                    arrays = {
                        "slot_F": ref_slot, "routed_Y": routed_Y,
                        "shared_F": shared_F, "gate_logit": gate_logit,
                        "gate_sig": gate_sig, "gated": gated, "Y_full": Y_full,
                    }
            np.savez(path, **arrays)
            rec = {
                "path": str(path), "sha256": _sha(path.read_bytes()),
                "keys": sorted(arrays), "cached": False,
                "build_ms": round((time.monotonic() - t0) * 1000.0, 3),
                "max_abs_slot": float(np.max(np.abs(arrays["slot_F"]))),
            }
            for k, arr in arrays.items():
                rec[f"{k}_sha256"] = _sha(np.ascontiguousarray(arr, dtype="<f4").tobytes())
            route_summary["variants"][v] = rec
            print(f"[refs] L{layer} {name} {v} built_ms={rec['build_ms']} "
                  f"slot_max={rec['max_abs_slot']:.4g}", flush=True)
        summary["routes"][name] = route_summary
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", type=Path, required=True)
    ap.add_argument("--layers", default="0,1,2")
    ap.add_argument("--routes", default="")
    ap.add_argument("--variants", default="fp16,w4a16_g32,w4a16_g128")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    layers = [int(x) for x in a.layers.split(",") if x != ""]
    variants = [x for x in a.variants.split(",") if x != ""]
    for v in variants:
        if v not in VARIANTS:
            raise SystemExit(f"bad variant {v}")
    out_root = a.out_root.resolve()
    all_summary = {"schema": "rk1828-w4a16-sublayer-refs-v1",
                   "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                   "layers": {}, "variants": variants}
    for layer in layers:
        routes = ROUTE_SETS[int(layer)]
        if a.routes:
            wanted = set(a.routes.split(","))
            routes = [r for r in routes if r in wanted]
        all_summary["layers"][str(layer)] = build_layer(
            layer, routes, variants, out_root, overwrite=a.overwrite)
    _write_json(out_root / "refs_manifest.json", all_summary)
    print(json.dumps({"ok": True, "out_root": str(out_root),
                      "routes_by_layer": {k: list(v["routes"]) for k, v in all_summary["layers"].items()}},
                     indent=2))


if __name__ == "__main__":
    main()
