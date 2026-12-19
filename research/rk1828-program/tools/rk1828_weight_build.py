#!/usr/bin/env python3
"""Build an RK1828 .weight blob from the ONNX initialisers alone.

Format (measured on the layer-0 archive, CLAIMS C-1621/C-1622/C-1623):

    0x000  b"RKNX-W\0\0" + zeros, u32 payload bytes at 0x10
    0x200  payload:
             0x2200  WdT   pack_matrix (col tile 16, row tile 32, column major)
             0x1b2200 WgT  |  0x362200 WkT  |  0x398200 WoT
             0x43a200 WqT  |  0x4dc200 WuT  |  0x68c200 WvT
             0x6c2200 cos   pack_act (280x64, col tile 16)
             0x6cae00 g1    plain fp16
             0x6cb400 g2    plain fp16
             0x6cba00 mask  pack_act(mask.T padded to 280x288, col tile 16)
             0x6f3000 sin   pack_act (280x64, col tile 16)
    0x200 in the payload holds pack_matrix(R), the ONNX 64x64 rotate-half matrix.
    Its canonical sparse +/-1.0 diagonals produce the four previously observed
    byte groups at stride 66; they are not an opaque table to hardcode.

Usage
  tools/rk1828_weight_build.py --onnx layer0.onnx --out ours.weight \
      --reference vendor/model_full.weight
"""
import argparse
import os
import struct
import sys

import numpy as np
import onnx
from onnx import numpy_helper

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from rk1828_weight_pack import pack_matrix, pack_act

HEADER = 0x200
PAYLOAD_BYTES = 7322624

MATRICES = {
    "WdT": 0x2200, "WgT": 0x1b2200, "WkT": 0x362200, "WoT": 0x398200,
    "WqT": 0x43a200, "WuT": 0x4dc200, "WvT": 0x68c200,
}
COS_AT, SIN_AT = 0x6c2200, 0x6f3000
G1_AT, G2_AT = 0x6cae00, 0x6cb400
MASK_AT = 0x6cba00
MASK_COLS = 288          # 280 rounded up to a multiple of the 16-wide panel
R_AT = 0x200


def build_payload(init):
    if init['R'].shape != (64, 64):
        raise ValueError('rotation matrix R must be 64x64')
    payload = bytearray(PAYLOAD_BYTES)
    rotation = pack_matrix(init['R']).tobytes()
    payload[R_AT:R_AT + len(rotation)] = rotation
    for name, off in MATRICES.items():
        data = pack_matrix(init[name]).tobytes()
        payload[off:off + len(data)] = data
    payload[COS_AT:COS_AT + 35840] = pack_act(init["cos"].reshape(280, 64), 16).tobytes()
    payload[SIN_AT:SIN_AT + 35840] = pack_act(init["sin"].reshape(280, 64), 16).tobytes()
    payload[G1_AT:G1_AT + 1152] = init["g1"].astype(np.float16).tobytes()
    payload[G2_AT:G2_AT + 1152] = init["g2"].astype(np.float16).tobytes()
    mask = init["mask"].reshape(280, 280)
    padded = np.zeros((280, MASK_COLS), dtype=np.float32)
    padded[:, :280] = mask.T
    payload[MASK_AT:MASK_AT + 161280] = pack_act(padded, 16).tobytes()
    return bytes(payload)


def build_header(payload_size):
    hdr = bytearray(HEADER)
    hdr[0:8] = b"RKNX-W\x00\x00"
    struct.pack_into("<I", hdr, 0x10, payload_size)
    return bytes(hdr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--reference", help="diff against this blob and fail on any difference")
    a = ap.parse_args()

    model = onnx.load(a.onnx)
    init = {i.name: numpy_helper.to_array(i) for i in model.graph.initializer}
    payload = build_payload(init)
    blob = build_header(len(payload)) + payload
    open(a.out, "wb").write(blob)
    print("wrote %s (%d bytes)" % (a.out, len(blob)))

    if a.reference:
        ref = open(a.reference, "rb").read()
        if len(ref) != len(blob):
            raise SystemExit("size differs: %d vs %d" % (len(blob), len(ref)))
        diff = [i for i, (x, y) in enumerate(zip(blob, ref)) if x != y]
        print("differing bytes vs reference: %d" % len(diff))
        if diff:
            print("first:", [hex(i) for i in diff[:8]])
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
