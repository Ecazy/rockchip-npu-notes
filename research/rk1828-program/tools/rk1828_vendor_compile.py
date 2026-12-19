#!/usr/bin/env python3
"""Compile an ONNX model to an rknn3 container with the vendor toolkit (white-box oracle).

Must run under the toolkit virtualenv (rknn3-toolkit installed), NOT under the repo venv:

    /tmp/rknnvenv/bin/python tools/rk1828_vendor_compile.py --onnx m.onnx --out m.rknn

The produced container is byte-identical to what the vendor compiler ships for the same ONNX
(verified for SmolLM layer 0, see CLAIMS C-1435).
"""
import argparse
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--platform", default="rk1828")
    a = ap.parse_args()
    from rknn.api import RKNN
    r = RKNN()
    r.config(target_platform=a.platform)
    if r.load_onnx(model=a.onnx) != 0:
        print("load_onnx failed", file=sys.stderr)
        return 2
    if r.build(do_quantization=False) != 0:
        print("build failed", file=sys.stderr)
        return 3
    if r.export_rknn(a.out) != 0:
        print("export failed", file=sys.stderr)
        return 4
    print("compiled", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
