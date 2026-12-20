#!/usr/bin/env python3
"""Prepare cached W4A16 g32 payloads for real three-layer 768-expert residency.

Runs offline (no device access): loads all 256 routed experts from frozen Layer 0/1/2
raw BF16 archives, quantizes Wg/Wu/Wd with the self-contained W4A16 packer, and writes
one contiguous payload cache plus SHA256 manifest.  The device probe reads this cache,
uploads blocks to the eight device banks, and verifies readback.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import rk1828_moe_full as MF  # noqa: E402
import rk1828_w4a16 as W4  # noqa: E402

ROOTS = {
    0: WORKSPACE / "results/2026-12-20-moe-cross-corpus-layer0",
    1: WORKSPACE / "results/2026-12-20-moe-layer1-validation",
    2: WORKSPACE / "results/2026-12-20-moe-layer2-validation",
}
GROUP = 32
MATRIX_ORDER = ("Wg", "Wu", "Wd")


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def prepare(cache_dir: Path, out: Path, *, layer: int | None = None, experts: int = 256,
            group: int = GROUP) -> dict:
    cache_dir.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    weights_path = cache_dir / "weights.bin"
    entries = []
    t0 = time.monotonic()
    total_bytes = 0
    h_file = hashlib.sha256()
    layers = [0, 1, 2] if layer is None else [int(layer)]
    with weights_path.open("wb") as fh:
        for lay in layers:
            for e in range(experts):
                wg, wu, wd = MF._load_expert_weight_fp16(ROOTS[lay], e, layer=lay)
                blobs = {}
                shas = {}
                sizes = {}
                matrix_hashes = {}
                for name, arr in zip(MATRIX_ORDER, (wg, wu, wd)):
                    payload, info = W4.pack_w4a16(
                        np.ascontiguousarray(arr, dtype=np.float32), int(group), include_zero_points=True)
                    blobs[name] = payload
                    shas[name] = _sha(payload)
                    sizes[name] = len(payload)
                    matrix_hashes[name] = {"sha256": shas[name], "bytes": len(payload),
                                           "weight_bytes": info["weight_bytes"],
                                           "metadata_bytes": info["metadata_bytes"]}
                block = b"".join(blobs[n] for n in MATRIX_ORDER)
                block_sha = _sha(block)
                offsets = {}
                cur = 0
                for n in MATRIX_ORDER:
                    offsets[n] = cur
                    cur += sizes[n]
                bank = (lay * 256 + e) % 8
                entry = {
                    "layer": lay, "expert": e, "bank": bank,
                    "block_offset": total_bytes, "block_bytes": len(block),
                    "block_sha256": block_sha,
                    "matrix_offsets": offsets, "matrices": matrix_hashes,
                    "source_root": str(ROOTS[lay]),
                }
                fh.write(block)
                h_file.update(block)
                entries.append(entry)
                total_bytes += len(block)
                if (e + 1) % 64 == 0:
                    print(f"[prep] layer {lay} experts {e+1}/{experts} elapsed={time.monotonic()-t0:.1f}s",
                          flush=True)
    manifest = {
        "schema": "rk1828-w4a16-residency-cache-v1",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "group": int(group),
        "layers": layers,
        "experts_per_layer": int(experts),
        "matrix_order": list(MATRIX_ORDER),
        "block_bytes": sum(e["block_bytes"] for e in entries[:1]) if entries else 0,
        "total_bytes": total_bytes,
        "file_sha256": h_file.hexdigest(),
        "weights_file": str(weights_path),
        "entries": entries,
        "source_roots": {str(k): str(v) for k, v in ROOTS.items()},
        "elapsed_s": round(time.monotonic() - t0, 3),
    }
    _write_json(cache_dir / "manifest.json", manifest)
    _write_json(out / "prep_manifest.json", manifest)
    print(json.dumps({"ok": True, "entries": len(entries), "total_bytes": total_bytes,
                      "file_sha256": manifest["file_sha256"],
                      "elapsed_s": manifest["elapsed_s"],
                      "cache_dir": str(cache_dir), "out": str(out)}, indent=2))
    return manifest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--layer", type=int, default=None, choices=[0, 1, 2])
    ap.add_argument("--experts", type=int, default=256)
    ap.add_argument("--group", type=int, default=GROUP, choices=[32, 64, 128])
    a = ap.parse_args()
    prepare(a.cache_dir.resolve(), a.out_dir.resolve(), layer=a.layer, experts=a.experts,
            group=a.group)


if __name__ == "__main__":
    main()
