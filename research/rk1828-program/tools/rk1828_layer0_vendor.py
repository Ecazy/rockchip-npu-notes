
"""Compile the layer ONNX with the vendor rknn3 toolkit (offline) and archive everything."""
import argparse, json, os, sys, time, traceback
from pathlib import Path

BASE = Path("/home/maoyu/Documents/code/rockchip-npu-notes/research/rk1828-program")
sys.path.insert(0, str(BASE / "tools"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default="full")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    import rk1828_onboard as onboard
    home = onboard.ensure_home()
    rec = {"home": home, "onnx": a.onnx, "onnx_sha256": onboard.sha256_file(a.onnx),
           "tag": a.tag, "target_platform": "rk1820", "quantize": "none",
           "python": sys.executable, "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
    t0 = time.time()
    try:
        built = onboard.build(a.onnx, str(out / ("model_" + a.tag)), "none", None)
        rec.update({"ok": True, "built": built})
    except BaseException as e:
        rec.update({"ok": False, "error": "%s: %s" % (type(e).__name__, e),
                    "traceback": traceback.format_exc()})
    rec["wall_s"] = round(time.time() - t0, 1)
    (out / ("build_%s.json" % a.tag)).write_text(json.dumps(rec, indent=1))
    print(json.dumps(rec, indent=1)[:4000])
    return 0 if rec["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
