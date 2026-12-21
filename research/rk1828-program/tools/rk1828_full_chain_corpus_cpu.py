#!/usr/bin/env python3
"""Run the expanded corpus/length CPU paths A (BF16 official), A16 (FP16 official), B (independent FP16)."""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import rk1828_nonquant_followup_plan as FP
import rk1828_full_chain_cpu_probe as CP

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--path", choices=["A", "A16", "B"], required=True)
    ap.add_argument("--work-root", type=Path, required=True)
    ap.add_argument("--only", default=None, help="optional doc:T single chain filter")
    a = ap.parse_args()
    root = a.work_root.resolve()
    runs = []
    for doc, T in FP.PLAN:
        if a.only and a.only != f"{doc}:{T}":
            continue
        out = root / a.path / f"{doc}_T{T}"
        t0 = time.monotonic()
        rc = CP.run(a.path, out, T, doc)
        runs.append({"doc_id": doc, "tokens": T, "out": str(out), "rc": int(rc),
                     "wall_s": round(time.monotonic() - t0, 3)})
        print(f"[cpu-corpus] {a.path} {doc} T{T} rc={rc} wall={runs[-1]['wall_s']}s", flush=True)
    manifest = {"schema": "rk1828-nonquant-followup-cpu-corpus-v1",
                "path": a.path, "runs": runs,
                "ok": all(r["rc"] == 0 for r in runs)}
    p = root / a.path / "batch_manifest.json"
    p.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"path": a.path, "runs": len(runs), "ok": manifest["ok"]}, indent=2))
    return 0 if manifest["ok"] else 2

if __name__ == "__main__":
    raise SystemExit(main())
