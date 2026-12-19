#!/usr/bin/env python3
"""Read and edit the host-visible tensor declarations of an RK1828 container.

Measured behaviour (CLAIMS C-1610..C-1614):

  plan_size (the harness prints it as "aligned_size")
      bytes the host stages.  Raising it is safe; lowering it truncates the result.
  shape
      logical element count.  Inputs are validated against it (fail-closed); outputs are
      materialised to it.
  stride
      declarative only on this path; edits change neither staging nor the result.
  qtype string
      decorative; the enum field decides the dtype.
  Header.IoConfigs[0].Inputs/Outputs
      the list the host walks; the compute-graph Inputs/Outputs vectors are ignored.

Needs the toolkit bindings (run it with the toolkit venv, like rk1828_vendor_compile.py).

Usage
  tools/rk1828_io_contract.py --model in.rknn --show
  tools/rk1828_io_contract.py --model in.rknn --out out.rknn \
      --plan-size y=0x8000 --shape y=1,128,128 --stride y=16384 --in-count 1
"""
import argparse
import importlib.util
import os
import struct

from rknn.fbs.Header import Header
from rknn.fbs.SubModel import SubModel

HERE = os.path.dirname(os.path.abspath(__file__))
HEADER_OFFSET = 0x50


def load_min_container():
    spec = importlib.util.spec_from_file_location("mc", os.path.join(HERE, "rk1828_min_container.py"))
    mc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mc)
    return mc


def fields(buf, pos):
    """field id -> absolute byte offset inside a FlatBuffer table."""
    soff = struct.unpack_from("<i", buf, pos)[0]
    vt = pos - soff
    vlen = struct.unpack_from("<H", buf, vt)[0]
    out = {}
    for i in range((vlen - 4) // 2):
        fo = struct.unpack_from("<H", buf, vt + 4 + 2 * i)[0]
        if fo:
            out[i] = pos + fo
    return out


def deref(buf, pos):
    return pos + struct.unpack_from("<I", buf, pos)[0]


def numeric_vector(buf, pos, width):
    """(data offset, values) if pos points at a numeric vector of the given width."""
    tgt = deref(buf, pos)
    if not (0 <= tgt < len(buf) - 4):
        return None
    n = struct.unpack_from("<I", buf, tgt)[0]
    if not (0 < n < 8) or tgt + 4 + width * n > len(buf):
        return None
    fmt = {4: "<i", 8: "<q"}[width]
    try:
        vals = [struct.unpack_from(fmt, buf, tgt + 4 + width * k)[0] for k in range(n)]
    except struct.error:
        return None
    return tgt + 4, vals


def describe(buf, tensor):
    name = tensor.Name().decode()
    rec = {"name": name, "shape": list(tensor.ShapeAsNumpy()),
           "stride": list(tensor.StrideAsNumpy()), "plan_size": int(tensor.PlanSize()),
           "shape_at": [], "stride_at": [], "plan_size_at": None}
    for _fid, pos in sorted(fields(buf, tensor._tab.Pos).items()):
        got = numeric_vector(buf, pos, 4)
        if got and [int(x) for x in got[1]] == [int(x) for x in rec["shape"]]:
            rec["shape_at"].append(got[0])
            continue
        got = numeric_vector(buf, pos, 8)
        if got and [int(x) for x in got[1]] == [int(x) for x in rec["stride"]]:
            rec["stride_at"].append(got[0])
            continue
        if rec["plan_size_at"] is None and struct.unpack_from("<I", buf, pos)[0] == rec["plan_size"]:
            rec["plan_size_at"] = pos
    return rec


def io_lengths(buf):
    h = Header.GetRootAs(bytes(buf), HEADER_OFFSET)
    cfg = h.IoConfigs(0)
    out = {}
    for fid, pos in sorted(fields(buf, cfg._tab.Pos).items()):
        tgt = deref(buf, pos)
        if 0 < tgt < len(buf) - 4:
            n = struct.unpack_from("<I", buf, tgt)[0]
            if 0 < n < 16:
                out[fid] = (n, tgt)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out")
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--plan-size", action="append", default=[], metavar="NAME=VAL")
    ap.add_argument("--shape", action="append", default=[], metavar="NAME=i,j,k")
    ap.add_argument("--stride", action="append", default=[], metavar="NAME=VAL")
    ap.add_argument("--in-count", type=int)
    ap.add_argument("--out-count", type=int)
    a = ap.parse_args()

    buf = bytearray(open(a.model, "rb").read())
    lay = load_min_container().top_layout_parse(bytes(buf))
    sm = SubModel.GetRootAs(bytes(buf), lay["sub_fbs_offset"])
    cg = sm.ComputeGraphs(0)
    tensors = [describe(bytes(buf), cg.Tensors(i)) for i in range(cg.TensorsLength())]
    counts = io_lengths(buf)
    by_name = {t["name"]: t for t in tensors}

    if a.show or not any([a.plan_size, a.shape, a.stride, a.in_count, a.out_count]):
        for t in tensors:
            print("%-8s shape=%-14s stride=%-14s plan_size=%-7d shape@%s size@%s stride@%s" % (
                t["name"], t["shape"], t["stride"], t["plan_size"],
                ",".join(hex(x) for x in t["shape_at"]) or "-",
                hex(t["plan_size_at"]) if t["plan_size_at"] else "-",
                ",".join(hex(x) for x in t["stride_at"]) or "-"))
        for fid, (n, at) in sorted(counts.items()):
            print("io field %d: %d entries, length word at %#x" % (fid, n, at))
        return 0

    if not a.out:
        raise SystemExit("--out is required when editing")
    for item in a.plan_size:
        name, val = item.split("=")
        struct.pack_into("<I", buf, by_name[name]["plan_size_at"], int(val, 0))
        print("%s plan_size -> %s" % (name, val))
    for item in a.shape:
        name, dims = item.split("=")
        vals = [int(x, 0) for x in dims.split(",")]
        t = by_name[name]
        assert len(vals) == len(t["shape"]), "shape rank must not change"
        for base in t["shape_at"]:
            for k, v in enumerate(vals):
                struct.pack_into("<i", buf, base + 4 * k, v)
        print("%s shape -> %s" % (name, vals))
    for item in a.stride:
        name, val = item.split("=")
        for base in by_name[name]["stride_at"]:
            struct.pack_into("<q", buf, base, int(val, 0))
        print("%s stride[0] -> %s" % (name, val))
    if a.in_count is not None:
        struct.pack_into("<I", buf, counts[1][1], a.in_count)
        print("header Inputs -> %d" % a.in_count)
    if a.out_count is not None:
        struct.pack_into("<I", buf, counts[2][1], a.out_count)
        print("header Outputs -> %d" % a.out_count)
    open(a.out, "wb").write(bytes(buf))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
