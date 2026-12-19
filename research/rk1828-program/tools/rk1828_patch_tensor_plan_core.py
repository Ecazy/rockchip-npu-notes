#!/usr/bin/env python3
"""Rebuild a SubModel with exactly one Tensor.PlanCoreId semantic change.

The previous byte-minimal vtable hack could read plan_core=1 in Python while
placing the scalar outside the table's declared object_size.  This version rebuilds
the SubModel through the valid generated FlatBuffers serializer, preserves the
declared SubModel FBS region size, verifies every tensor field offset lies inside its
declared table object, and checks that the only semantic difference is the target
plan_core.
"""
from __future__ import annotations
import argparse, copy, hashlib, json, struct, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import rk1828_min_container as mc
import rk1828_build_multicore_shell as sh
from rknn.fbs.SubModel import SubModel
from rk1828_multicore_layout import normalize_bytes

FIELD_ID = 18


def sha(b): return hashlib.sha256(bytes(b)).hexdigest()


def semantic_diff(a, b, path=""):
    out = []
    if type(a) is not type(b):
        return [(path, a, b)]
    if isinstance(a, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                out.append((path + "/" + k, a.get(k), b.get(k)))
            else:
                out += semantic_diff(a[k], b[k], path + "/" + k)
    elif isinstance(a, list):
        for i, (x, y) in enumerate(zip(a, b)):
            out += semantic_diff(x, y, path + "/" + str(i))
        if len(a) != len(b):
            out.append((path + "/len", len(a), len(b)))
    elif a != b:
        out.append((path, a, b))
    return out


def table_bounds(data: bytes, submodel_offset: int) -> dict:
    """Check every tensor table's present field offsets against object_size."""
    s = SubModel.GetRootAs(data, submodel_offset)
    rows, errors = [], []
    for ci in range(s.ComputeGraphsLength()):
        cg = s.ComputeGraphs(ci)
        for ti in range(cg.TensorsLength()):
            t = cg.Tensors(ti)
            tab = t._tab
            pos = tab.Pos
            soff = struct.unpack_from("<i", data, pos)[0]
            vt = pos - soff
            vlen, obj_size = struct.unpack_from("<HH", data, vt)
            nslots = (vlen - 4) // 2
            for j in range(nslots):
                off = struct.unpack_from("<H", data, vt + 4 + 2 * j)[0]
                if off == 0:
                    continue
                # Every present field is at least a 4-byte scalar/offset inline.
                if off + 4 > obj_size:
                    errors.append({
                        "compute_graph": ci, "tensor": ti, "field": j,
                        "field_offset": off, "object_size": obj_size,
                        "table_pos": pos, "vtable": vt,
                    })
            rows.append({"compute_graph": ci, "tensor": ti,
                         "table_pos": pos, "vtable": vt,
                         "vtable_len": vlen, "object_size": obj_size})
    return {"ok": not errors, "tables": rows, "errors": errors}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tensor-index", type=int, required=True)
    ap.add_argument("--plan-core", type=int, default=1)
    ap.add_argument("--json", required=True)
    a = ap.parse_args()

    d = bytearray(Path(a.model).read_bytes())
    lay = mc.top_layout_parse(d)
    fs, size = lay["sub_fbs_offset"], lay["sub_fbs_size"]
    fe = fs + size
    before = normalize_bytes(mc.dump_submodel(SubModel.GetRootAs(bytes(d), fs)))
    cg = SubModel.GetRootAs(bytes(d), fs).ComputeGraphs(0)
    if not (0 <= a.tensor_index < cg.TensorsLength()):
        raise SystemExit("tensor index out of range")

    mod = copy.deepcopy(before)
    target = mod["compute_graphs"][0]["tensors"][a.tensor_index]
    if int(target["plan_core"]) == int(a.plan_core):
        raise SystemExit("target already has requested plan_core")
    target["plan_core"] = int(a.plan_core)

    new_fbs = sh.build_submodel(mod)
    if len(new_fbs) > size:
        raise SystemExit("rebuilt SubModel %d bytes exceeds region %d" % (len(new_fbs), size))
    d[fs:fe] = bytes(new_fbs) + bytes(size - len(new_fbs))
    out = bytes(d)
    after = normalize_bytes(mc.dump_submodel(SubModel.GetRootAs(out, fs)))
    diffs = semantic_diff(before, after)
    expected = "/compute_graphs/0/tensors/%d/plan_core" % a.tensor_index
    if len(diffs) != 1 or diffs[0][0] != expected or int(diffs[0][2]) != int(a.plan_core):
        raise SystemExit("unexpected semantic diff: %r" % (diffs,))
    bounds = table_bounds(out, fs)
    if not bounds["ok"]:
        raise SystemExit("table object bounds invalid: %r" % bounds["errors"])
    rec = {
        "out": str(Path(a.out).resolve()), "out_sha256": sha(out),
        "source": str(Path(a.model).resolve()), "source_sha256": sha(Path(a.model).read_bytes()),
        "sub_fbs_offset": fs, "sub_fbs_size": size,
        "rebuilt_fbs_bytes": len(new_fbs), "fbs_size_preserved": True,
        "tensor_index": a.tensor_index,
        "plan_core_before": int(diffs[0][1]), "plan_core_after": int(diffs[0][2]),
        "semantic_diffs": [list(x) for x in diffs],
        "only_target_semantic_field_changed": True,
        "table_object_bounds_valid": True,
        "table_bounds": bounds,
        "fbs_sha256_before": sha(Path(a.model).read_bytes()[fs:fe]),
        "fbs_sha256_after": sha(out[fs:fe]),
        "serialized_layout_changed": True,
        "validation": "rebuilt via generated serializer; semantic diff only target; tensor field offsets inside declared object_size",
    }
    Path(a.out).write_bytes(out)
    Path(a.json).write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps({k: rec[k] for k in (
        "out", "out_sha256", "rebuilt_fbs_bytes", "fbs_size_preserved",
        "plan_core_before", "plan_core_after", "only_target_semantic_field_changed",
        "table_object_bounds_valid")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
