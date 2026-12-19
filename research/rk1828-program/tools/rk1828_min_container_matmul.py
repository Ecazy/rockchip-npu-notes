#!/usr/bin/env python3
"""Build a MatMul container shell from (rows, k, n) with no vendor container as a base.

Header and SubModel are constructed field by field from the geometry and serialised with
our own FlatBuffer writers; the sections are then laid out by this tool.  The only inherited
text is the compiler/toolkit identification string, which is protocol metadata rather than
geometry - it is called out here instead of being passed off as computed.

Usage: python3 tools/rk1828_min_container_matmul.py --rows 96 --k 64 --n 64 \
           --weight-bytes 8704 --command-bytes 126976 --out /tmp/shell.rknn
"""
import argparse
import os
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from rknn.fbs.Header import Header  # noqa: E402
from rknn.fbs.SubModel import SubModel  # noqa: E402
from rk1828_shell_build import build_header, build_submodel, parse_header, parse_submodel  # noqa: E402

COMPILER = b"(compiler version: 1.2.0 (47f9394b68@2026-11-02T02:54:21))"
TOOLKIT = b"rknn3-toolkit 1.2.0(dbda2a3f9@2026-11-02T12:10:20)"
PREFIX, DESCRIPTOR = 0x50, 0x58
WEIGHT_HEADER = 0x200


def tensor(name, category, rows, width):
    return {"name": name.encode(), "conn": name.encode(), "type": 10, "layout": 0,
            "category": category, "shape": [1, rows, width], "orig": [1, rows, width],
            "stride": [rows * width, width, 1], "plan_offset": 0,
            "plan_size": rows * width * 2, "plan_core": 0, "qtype": b"float16",
            "qmethod": b"", "scale": [], "zp": [], "max": [], "min": [],
            "surf_align": 1, "stride_align": 1, "memtype": 0}


def shell(rows, k, n, weight_size, command_size, internal_override=None):
    x = tensor("x", 1, rows, k)
    z = tensor("z", 2, rows, n)
    internal = internal_override or (x["plan_size"] + z["plan_size"])
    internal_tensor = {"name": b"task_sub_0_internal", "conn": b"", "type": 0, "layout": 0,
                       "category": 7, "shape": [], "orig": [], "stride": [],
                       "plan_offset": 0, "plan_size": internal, "plan_core": 0,
                       "qtype": b"", "qmethod": b"", "scale": [], "zp": [], "max": [],
                       "min": [], "surf_align": 1, "stride_align": 1, "memtype": 0}
    task = {"id": 0, "name": b"task_sub_0_segment_0", "outputs": [1],
            "weights": [{"offset": WEIGHT_HEADER, "size": k * n * 2}],
            "memory_info": {"cmd_ofs": 0, "cmd_size": command_size,
                            "inputs_size": [x["plan_size"]],
                            "outputs_size": [z["plan_size"]],
                            "internal_size": internal, "weight_size": weight_size,
                            "kvcache_size": 0, "nbuf_size": 0},
            "inputs": [0], "internals": [3],
            "commands": [{"offset": 0, "size": command_size}]}
    header = {"version": 2, "submodels": 1, "shape_id": 0, "compiler": COMPILER,
              "toolkit": TOOLKIT, "desc": b"RKNX model",
              "hw_desc": {"npu_core_number": 1, "target_platform": b"p1", "vrv_number": 1},
              "infer": 0, "framework": 0, "custom": b"",
              "io": {"shape_id": 0, "inputs": [x], "outputs": [z]}}
    submodel = {"command_size": command_size, "internal_size": internal,
                "weight_size": weight_size, "inference_mode": 0, "npu_per_vrv": 1,
                "vrv_id": 0, "kvcache_size": 0, "cg_mode": 0,
                "inputs": [0], "outputs": [1], "input_shapes": [[1, rows, k]],
                "tensors": [x, z, dict(dict(x), category=3), internal_tensor], "task": task,
                "memalloc": {"core": 0, "total": internal + weight_size + command_size,
                             "internal": internal, "weight": weight_size,
                             "command": command_size, "kvcache": 0}}
    return header, submodel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, required=True)
    ap.add_argument("--k", type=int, required=True)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--weight-bytes", type=int, required=True)
    ap.add_argument("--command-bytes", type=int, required=True)
    ap.add_argument("--network-offset", type=lambda x: int(x, 0), default=None,
                    help="pad the shell so the command image starts at this offset")
    ap.add_argument("--internal", type=int, default=None,
                    help="override the internal buffer size (default: input + output tensor bytes)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    header_values, sub_values = shell(args.rows, args.k, args.n,
                                      args.weight_bytes, args.command_bytes,
                                      internal_override=args.internal)
    header = build_header(header_values)
    submodel = build_submodel(sub_values)
    header_pad = (-len(header)) % 8
    sub_pad = (-len(submodel)) % 8
    if args.network_offset is not None:
        fixed = args.network_offset - (DESCRIPTOR + len(submodel))
        extra = fixed - (PREFIX + len(header) + header_pad)
        if extra < 0:
            raise SystemExit("header is too large for the requested network offset")
        header_pad += extra
        network_forced = args.network_offset
    else:
        network_forced = None
    descriptor = PREFIX + len(header) + header_pad
    sub_offset = descriptor + DESCRIPTOR
    network = sub_offset + len(submodel) + sub_pad
    if network_forced is not None:
        sub_pad += network_forced - network
        network = network_forced
    out = bytearray(b"RKNX" + bytes(0x34))
    out += struct.pack("<QQQ", len(header), network, header_pad)
    out += header + bytes(header_pad)
    out += b"RKNX_SUB" + struct.pack("<QQQ", len(submodel), args.command_bytes, sub_pad)
    out += bytes(DESCRIPTOR - 32)
    out += submodel + bytes(sub_pad)
    command = bytearray(args.command_bytes)
    command[0:4] = b"NNRV"
    struct.pack_into("<I", command, 0x04, 3)          # boot version
    struct.pack_into("<I", command, 0x08, 0)          # entry, patched by the emitter
    struct.pack_into("<I", command, 0x14, 1)          # exec type
    struct.pack_into("<I", command, 0x18, 0x80)       # exec_params offset
    command[0x80:0x84] = b"DMXE"                      # exec_params magic
    struct.pack_into("<I", command, 0x100, 1)         # core / configuration words the loader reads
    struct.pack_into("<I", command, 0x104, 1)
    out += bytes(command)
    open(args.out, "wb").write(bytes(out))
    again = parse_header(Header.GetRootAs(bytes(out)[PREFIX:PREFIX + len(header)], 0))
    assert again == header_values, "Header round trip failed"
    again = parse_submodel(SubModel.GetRootAs(
        bytes(out)[sub_offset:sub_offset + len(submodel)], 0))
    assert again == sub_values, "SubModel round trip failed"
    print("wrote %s (%d bytes), network 0x%x, internal %d"
          % (args.out, len(out), network, sub_values["internal_size"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
