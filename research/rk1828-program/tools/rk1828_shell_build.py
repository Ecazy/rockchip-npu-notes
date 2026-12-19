#!/usr/bin/env python3
"""Re-serialise an RK1828 container shell (Header + SubModel) from parsed values.

Goal of the wider task: own the container shell, not just the program inside it.
This tool is the first half of that - it can *write* the FlatBuffers that the vendor
compiler wrote, starting from values we parsed ourselves.  When the rewritten shell is
accepted by the runtime and the layer still passes, the shell is ours.

Needs the toolkit bindings (run with the toolkit venv).

Usage
  tools/rk1828_shell_build.py --model in.rknn --out out.rknn [--header-from-vendor]
"""
import argparse
import importlib.util
import os
import struct
import sys

import flatbuffers
import numpy as np

from rknn.fbs.Header import Header
from rknn.fbs.SubModel import SubModel

HERE = os.path.dirname(os.path.abspath(__file__))
HEADER_OFFSET = 0x50


def load_min_container():
    spec = importlib.util.spec_from_file_location("mc", os.path.join(HERE, "rk1828_min_container.py"))
    mc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mc)
    return mc


def _vec(b, values, kind):
    b.StartVector(kind[0], len(values), kind[0])
    for v in reversed(values):
        kind[1](b, v)
    return b.EndVector()


def _i32(b, v): b.PrependInt32(int(v))
def _i64(b, v): b.PrependInt64(int(v))
def _u32(b, v): b.PrependUint32(int(v))
def _f32(b, v): b.PrependFloat32(float(v))


VEC_I32 = (4, _i32)
VEC_I64 = (8, _i64)
VEC_U32 = (4, _u32)
VEC_F32 = (4, _f32)


def parse_tensor(t):
    return {
        "name": t.Name(), "conn": t.ConnectTensorName(), "type": t.Type(),
        "layout": t.Layout(), "category": t.Category(),
        "shape": [int(x) for x in t.ShapeAsNumpy()],
        "orig": [int(x) for x in t.OrigShapeAsNumpy()],
        "stride": [int(x) for x in t.StrideAsNumpy()],
        "plan_offset": t.PlanOffset(), "plan_size": t.PlanSize(), "plan_core": t.PlanCoreId(),
        "qtype": t.Qtype(), "qmethod": t.Qmethod(),
        "scale": [float(x) for x in t.ScaleAsNumpy()],
        "zp": [int(x) for x in t.ZeroPointAsNumpy()],
        "max": [float(x) for x in t.MaxAsNumpy()],
        "min": [float(x) for x in t.MinAsNumpy()],
        "surf_align": t.SurfAlignSize(), "stride_align": t.StrideAlignSize(),
        "memtype": t.MemoryType(),
    }


def parse_submodel(sm):
    cg = sm.ComputeGraphs(0)
    tensors = [parse_tensor(cg.Tensors(i)) for i in range(cg.TensorsLength())]
    task = cg.Tasks(0)
    ma = cg.MemoryAllocations(0)
    return {
        "command_size": sm.CommandSize(), "internal_size": sm.InternalSize(),
        "weight_size": sm.WeightSize(), "inference_mode": sm.InferenceMode(),
        "npu_per_vrv": sm.NpuNumberPerVrv(), "vrv_id": sm.VrvId(),
        "kvcache_size": sm.KvcacheSize(),
        "cg_mode": cg.Mode(),
        "inputs": [int(x) for x in cg.InputsAsNumpy()],
        "outputs": [int(x) for x in cg.OutputsAsNumpy()],
        "input_shapes": [[int(x) for x in sm.InputShapeInfos(i).Shapes(0).DimsAsNumpy()]
                          for i in range(sm.InputShapeInfosLength())],
        "tensors": tensors,
        "task": {"id": task.Id(), "name": task.Name(),
                 "outputs": [int(x) for x in task.OutputsAsNumpy()],
                 "weights": [{"offset": task.Weights(i).Offset(),
                             "size": task.Weights(i).Size()}
                            for i in range(task.WeightsLength())],
                 "memory_info": {
                     "cmd_ofs": task.MemoryInfo().CmdOfs(),
                     "cmd_size": task.MemoryInfo().CmdSize(),
                     "inputs_size": [int(x) for x in task.MemoryInfo().InputsSizeAsNumpy()],
                     "outputs_size": [int(x) for x in task.MemoryInfo().OutputsSizeAsNumpy()],
                     "internal_size": task.MemoryInfo().InternalSize(),
                     "weight_size": task.MemoryInfo().WeightSize(),
                     "kvcache_size": task.MemoryInfo().KvcacheSize(),
                     "nbuf_size": task.MemoryInfo().NbufSize()},
                 "inputs": [int(x) for x in task.InputsAsNumpy()],
                 "internals": [int(x) for x in task.InternalsAsNumpy()],
                 "commands": [{"offset": task.Commands(i).Offset(),
                                "size": task.Commands(i).Size()}
                               for i in range(task.CommandsLength())]},
        "memalloc": {"core": ma.CoreIndex(), "total": ma.TotalSize(),
                     "internal": ma.InternalSize(), "weight": ma.WeightSize(),
                     "command": ma.CommandSize(), "kvcache": ma.KvcacheSize()},
    }


def parse_header(h):
    c = h.IoConfigs(0)
    return {
        "version": h.Version(), "submodels": h.SubmodelNumber(),
        "shape_id": h.DefaultShapeId(), "compiler": h.CompilerVersion(),
        "toolkit": h.ToolkitVersion(), "desc": h.Description(),
        "hw_desc": {"npu_core_number": h.HardwareDescription().NpuCoreNumber(),
                     "target_platform": h.HardwareDescription().TargetPlatform(),
                     "vrv_number": h.HardwareDescription().VrvNumber()}, "infer": h.InferenceMode(),
        "framework": h.FrameworkLayout(), "custom": h.CustomString(),
        "io": {"shape_id": c.ShapeId(),
               "inputs": [parse_tensor(c.Inputs(i)) for i in range(c.InputsLength())],
               "outputs": [parse_tensor(c.Outputs(i)) for i in range(c.OutputsLength())]},
    }


def _mk_tensor(b, t):
    from rknn.fbs.Tensor import (TensorStart, TensorEnd, TensorAddName,
                                 TensorAddConnectTensorName, TensorAddType, TensorAddLayout,
                                 TensorAddShape, TensorAddOrigShape, TensorAddStride,
                                 TensorAddPlanOffset, TensorAddPlanSize, TensorAddPlanCoreId,
                                 TensorAddQtype, TensorAddQmethod, TensorAddScale,
                                 TensorAddZeroPoint, TensorAddMax, TensorAddMin,
                                 TensorAddCategory, TensorAddSurfAlignSize,
                                 TensorAddStrideAlignSize, TensorAddMemoryType)
    name = b.CreateString(t["name"])
    conn = b.CreateString(t["conn"])
    qtype = b.CreateString(t["qtype"])
    qmethod = b.CreateString(t["qmethod"])
    shape = _vec(b, t["shape"], VEC_I32)
    orig = _vec(b, t["orig"], VEC_I32)
    stride = _vec(b, t["stride"], VEC_I64)
    scale = _vec(b, t["scale"], VEC_F32)
    zp = _vec(b, t["zp"], VEC_I32)
    mx = _vec(b, t["max"], VEC_F32)
    mn = _vec(b, t["min"], VEC_F32)
    TensorStart(b)
    TensorAddName(b, name)
    TensorAddConnectTensorName(b, conn)
    TensorAddType(b, t["type"])
    TensorAddLayout(b, t["layout"])
    TensorAddShape(b, shape)
    TensorAddOrigShape(b, orig)
    TensorAddStride(b, stride)
    TensorAddPlanOffset(b, t["plan_offset"])
    TensorAddPlanSize(b, t["plan_size"])
    TensorAddPlanCoreId(b, t["plan_core"])
    TensorAddQtype(b, qtype)
    TensorAddQmethod(b, qmethod)
    TensorAddScale(b, scale)
    TensorAddZeroPoint(b, zp)
    TensorAddMax(b, mx)
    TensorAddMin(b, mn)
    TensorAddCategory(b, t["category"])
    TensorAddSurfAlignSize(b, t["surf_align"])
    TensorAddStrideAlignSize(b, t["stride_align"])
    TensorAddMemoryType(b, t["memtype"])
    return TensorEnd(b)


def build_header(d):
    b = flatbuffers.Builder(8192)
    io = d["io"]
    ins = [_mk_tensor(b, t) for t in io["inputs"]]
    b.StartVector(4, len(ins), 4)
    for o in reversed(ins):
        b.PrependUOffsetTRelative(o)
    ins_vec = b.EndVector()
    outs = [_mk_tensor(b, t) for t in io["outputs"]]
    b.StartVector(4, len(outs), 4)
    for o in reversed(outs):
        b.PrependUOffsetTRelative(o)
    outs_vec = b.EndVector()
    from rknn.fbs.InputOutputConfig import (InputOutputConfigStart, InputOutputConfigEnd,
                                           InputOutputConfigAddShapeId,
                                           InputOutputConfigAddInputs,
                                           InputOutputConfigAddOutputs)
    InputOutputConfigStart(b)
    InputOutputConfigAddShapeId(b, io["shape_id"])
    InputOutputConfigAddInputs(b, ins_vec)
    InputOutputConfigAddOutputs(b, outs_vec)
    cfg = InputOutputConfigEnd(b)
    b.StartVector(4, 1, 4)
    b.PrependUOffsetTRelative(cfg)
    cfgs = b.EndVector()
    from rknn.fbs.HardwareDescription import (HardwareDescriptionStart,
                                             HardwareDescriptionEnd,
                                             HardwareDescriptionAddNpuCoreNumber,
                                             HardwareDescriptionAddTargetPlatform,
                                             HardwareDescriptionAddVrvNumber)
    hw = d["hw_desc"]
    platform = b.CreateString(hw["target_platform"])
    HardwareDescriptionStart(b)
    HardwareDescriptionAddNpuCoreNumber(b, hw["npu_core_number"])
    HardwareDescriptionAddTargetPlatform(b, platform)
    HardwareDescriptionAddVrvNumber(b, hw["vrv_number"])
    hw_off = HardwareDescriptionEnd(b)
    compiler = b.CreateString(d["compiler"])
    toolkit = b.CreateString(d["toolkit"])
    desc = b.CreateString(d["desc"])
    custom = b.CreateString(d["custom"])
    from rknn.fbs.Header import (HeaderStart, HeaderEnd, HeaderAddVersion,
                                 HeaderAddSubmodelNumber, HeaderAddDefaultShapeId,
                                 HeaderAddCompilerVersion, HeaderAddToolkitVersion,
                                 HeaderAddDescription, HeaderAddInferenceMode,
                                 HeaderAddFrameworkLayout, HeaderAddIoConfigs,
                                 HeaderAddCustomString)
    HeaderStart(b)
    HeaderAddVersion(b, d["version"])
    HeaderAddSubmodelNumber(b, d["submodels"])
    HeaderAddDefaultShapeId(b, d["shape_id"])
    HeaderAddCompilerVersion(b, compiler)
    HeaderAddToolkitVersion(b, toolkit)
    HeaderAddDescription(b, desc)
    HeaderAddInferenceMode(b, d["infer"])
    HeaderAddFrameworkLayout(b, d["framework"])
    from rknn.fbs.Header import HeaderAddHardwareDescription
    HeaderAddHardwareDescription(b, hw_off)
    HeaderAddIoConfigs(b, cfgs)
    HeaderAddCustomString(b, custom)
    b.Finish(HeaderEnd(b))
    return bytes(b.Output())


def build_submodel(d):
    b = flatbuffers.Builder(65536)
    offs = []
    from rknn.fbs.Tensor import (TensorStart, TensorEnd, TensorAddName,
                                 TensorAddConnectTensorName, TensorAddType, TensorAddLayout,
                                 TensorAddShape, TensorAddOrigShape, TensorAddStride,
                                 TensorAddPlanOffset, TensorAddPlanSize, TensorAddPlanCoreId,
                                 TensorAddQtype, TensorAddQmethod, TensorAddScale,
                                 TensorAddZeroPoint, TensorAddMax, TensorAddMin,
                                 TensorAddCategory, TensorAddSurfAlignSize,
                                 TensorAddStrideAlignSize, TensorAddMemoryType)
    for t in d["tensors"]:
        name = b.CreateString(t["name"])
        conn = b.CreateString(t["conn"])
        qtype = b.CreateString(t["qtype"])
        qmethod = b.CreateString(t["qmethod"])
        shape = _vec(b, t["shape"], VEC_I32)
        orig = _vec(b, t["orig"], VEC_I32)
        stride = _vec(b, t["stride"], VEC_I64)
        scale = _vec(b, t["scale"], VEC_F32)
        zp = _vec(b, t["zp"], VEC_I32)
        mx = _vec(b, t["max"], VEC_F32)
        mn = _vec(b, t["min"], VEC_F32)
        TensorStart(b)
        TensorAddName(b, name)
        TensorAddConnectTensorName(b, conn)
        TensorAddType(b, t["type"])
        TensorAddLayout(b, t["layout"])
        TensorAddShape(b, shape)
        TensorAddOrigShape(b, orig)
        TensorAddStride(b, stride)
        TensorAddPlanOffset(b, t["plan_offset"])
        TensorAddPlanSize(b, t["plan_size"])
        TensorAddPlanCoreId(b, t["plan_core"])
        TensorAddQtype(b, qtype)
        TensorAddQmethod(b, qmethod)
        TensorAddScale(b, scale)
        TensorAddZeroPoint(b, zp)
        TensorAddMax(b, mx)
        TensorAddMin(b, mn)
        TensorAddCategory(b, t["category"])
        TensorAddSurfAlignSize(b, t["surf_align"])
        TensorAddStrideAlignSize(b, t["stride_align"])
        TensorAddMemoryType(b, t["memtype"])
        offs.append(TensorEnd(b))
    b.StartVector(4, len(offs), 4)
    for o in reversed(offs):
        b.PrependUOffsetTRelative(o)
    tensors_vec = b.EndVector()
    inputs_vec = _vec(b, d["inputs"], VEC_I32)
    outputs_vec = _vec(b, d["outputs"], VEC_I32)
    from rknn.fbs.MemoryAllocation import (MemoryAllocationStart, MemoryAllocationEnd,
                                           MemoryAllocationAddCoreIndex, MemoryAllocationAddTotalSize,
                                           MemoryAllocationAddInternalSize, MemoryAllocationAddWeightSize,
                                           MemoryAllocationAddCommandSize, MemoryAllocationAddKvcacheSize)
    m = d["memalloc"]
    MemoryAllocationStart(b)
    MemoryAllocationAddCoreIndex(b, m["core"])
    MemoryAllocationAddTotalSize(b, m["total"])
    MemoryAllocationAddInternalSize(b, m["internal"])
    MemoryAllocationAddWeightSize(b, m["weight"])
    MemoryAllocationAddCommandSize(b, m["command"])
    MemoryAllocationAddKvcacheSize(b, m["kvcache"])
    mem_off = MemoryAllocationEnd(b)
    b.StartVector(4, 1, 4)
    b.PrependUOffsetTRelative(mem_off)
    mem_vec = b.EndVector()
    from rknn.fbs.Task import (TaskStart, TaskEnd, TaskAddId, TaskAddName, TaskAddInputs,
                               TaskAddInternals, TaskAddCommands, TaskAddOutputs, TaskAddWeights, TaskAddMemoryInfo)
    tk = d["task"]
    tname = b.CreateString(tk["name"])
    tin = _vec(b, tk["inputs"], VEC_I32)
    tint = _vec(b, tk["internals"], VEC_I32)
    from rknn.fbs.MemoryRegion import (MemoryRegionStart, MemoryRegionEnd,
                                       MemoryRegionAddOffset, MemoryRegionAddSize)
    cmd_offs = []
    for c in tk["commands"]:
        MemoryRegionStart(b)
        MemoryRegionAddOffset(b, c["offset"])
        MemoryRegionAddSize(b, c["size"])
        cmd_offs.append(MemoryRegionEnd(b))
    if cmd_offs:
        b.StartVector(4, len(cmd_offs), 4)
        for o in reversed(cmd_offs):
            b.PrependUOffsetTRelative(o)
        cmd_vec = b.EndVector()
    else:
        cmd_vec = None
    outs_vec = _vec(b, tk.get("outputs", []), VEC_I32)
    w_offs = []
    for w in tk.get("weights", []):
        MemoryRegionStart(b)
        MemoryRegionAddOffset(b, w["offset"])
        MemoryRegionAddSize(b, w["size"])
        w_offs.append(MemoryRegionEnd(b))
    if w_offs:
        b.StartVector(4, len(w_offs), 4)
        for o in reversed(w_offs):
            b.PrependUOffsetTRelative(o)
        weights_vec = b.EndVector()
    else:
        weights_vec = None
    mi = tk.get("memory_info")
    mi_off = None
    if mi is not None:
        from rknn.fbs.MemoryInfo import (MemoryInfoStart, MemoryInfoEnd,
                                         MemoryInfoAddCmdOfs, MemoryInfoAddCmdSize,
                                         MemoryInfoAddInputsSize, MemoryInfoAddOutputsSize,
                                         MemoryInfoAddInternalSize, MemoryInfoAddWeightSize,
                                         MemoryInfoAddKvcacheSize, MemoryInfoAddNbufSize)
        ins = _vec(b, mi["inputs_size"], VEC_I64)
        outs = _vec(b, mi["outputs_size"], VEC_I64)
        MemoryInfoStart(b)
        MemoryInfoAddCmdOfs(b, mi["cmd_ofs"])
        MemoryInfoAddCmdSize(b, mi["cmd_size"])
        MemoryInfoAddInputsSize(b, ins)
        MemoryInfoAddOutputsSize(b, outs)
        MemoryInfoAddInternalSize(b, mi["internal_size"])
        MemoryInfoAddWeightSize(b, mi["weight_size"])
        MemoryInfoAddKvcacheSize(b, mi["kvcache_size"])
        MemoryInfoAddNbufSize(b, mi["nbuf_size"])
        mi_off = MemoryInfoEnd(b)
    TaskStart(b)
    TaskAddId(b, tk["id"])
    TaskAddName(b, tname)
    TaskAddInputs(b, tin)
    TaskAddInternals(b, tint)
    if cmd_vec is not None:
        TaskAddCommands(b, cmd_vec)
    TaskAddOutputs(b, outs_vec)
    if weights_vec is not None:
        TaskAddWeights(b, weights_vec)
    if mi_off is not None:
        TaskAddMemoryInfo(b, mi_off)
    task_off = TaskEnd(b)
    b.StartVector(4, 1, 4)
    b.PrependUOffsetTRelative(task_off)
    tasks_vec = b.EndVector()
    from rknn.fbs.ComputeGraph import (ComputeGraphStart, ComputeGraphEnd, ComputeGraphAddMode,
                                       ComputeGraphAddTensors, ComputeGraphAddInputs,
                                       ComputeGraphAddOutputs, ComputeGraphAddTasks,
                                       ComputeGraphAddMemoryAllocations)
    ComputeGraphStart(b)
    ComputeGraphAddMode(b, d["cg_mode"])
    ComputeGraphAddTensors(b, tensors_vec)
    ComputeGraphAddInputs(b, inputs_vec)
    ComputeGraphAddOutputs(b, outputs_vec)
    ComputeGraphAddTasks(b, tasks_vec)
    ComputeGraphAddMemoryAllocations(b, mem_vec)
    cg_off = ComputeGraphEnd(b)
    b.StartVector(4, 1, 4)
    b.PrependUOffsetTRelative(cg_off)
    cg_vec = b.EndVector()
    from rknn.fbs.SubModel import (SubModelStart, SubModelEnd, SubModelAddComputeGraphs, SubModelAddInputShapeInfos,
                                   SubModelAddCommandSize, SubModelAddInternalSize,
                                   SubModelAddWeightSize, SubModelAddInferenceMode,
                                   SubModelAddNpuNumberPerVrv, SubModelAddVrvId,
                                   SubModelAddKvcacheSize)
    from rknn.fbs.Shape import ShapeStart, ShapeEnd, ShapeAddDims
    from rknn.fbs.InputShapeInfo import (InputShapeInfoStart, InputShapeInfoEnd,
                                         InputShapeInfoAddShapes)
    isi_offs = []
    for dims in d.get("input_shapes", []):
        dims_vec = _vec(b, dims, VEC_I32)
        ShapeStart(b)
        ShapeAddDims(b, dims_vec)
        sh = ShapeEnd(b)
        b.StartVector(4, 1, 4)
        b.PrependUOffsetTRelative(sh)
        shapes_vec = b.EndVector()
        InputShapeInfoStart(b)
        InputShapeInfoAddShapes(b, shapes_vec)
        isi_offs.append(InputShapeInfoEnd(b))
    if isi_offs:
        b.StartVector(4, len(isi_offs), 4)
        for o in reversed(isi_offs):
            b.PrependUOffsetTRelative(o)
        isi_vec = b.EndVector()
    else:
        isi_vec = None
    SubModelStart(b)
    SubModelAddComputeGraphs(b, cg_vec)
    if isi_vec is not None:
        SubModelAddInputShapeInfos(b, isi_vec)
    SubModelAddCommandSize(b, d["command_size"])
    SubModelAddInternalSize(b, d["internal_size"])
    SubModelAddWeightSize(b, d["weight_size"])
    SubModelAddInferenceMode(b, d["inference_mode"])
    SubModelAddNpuNumberPerVrv(b, d["npu_per_vrv"])
    SubModelAddVrvId(b, d["vrv_id"])
    SubModelAddKvcacheSize(b, d["kvcache_size"])
    b.Finish(SubModelEnd(b))
    return bytes(b.Output())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dump", help="write the parsed structure as JSON")
    a = ap.parse_args()

    raw = open(a.model, "rb").read()
    lay = load_min_container().top_layout_parse(raw)
    sm = SubModel.GetRootAs(raw, lay["sub_fbs_offset"])
    d = parse_submodel(sm)
    hdr = Header.GetRootAs(raw, HEADER_OFFSET)
    hd = parse_header(hdr)
    if a.dump:
        import json
        json.dump(d, open(a.dump, "w"), indent=1, default=str)
    new_sub = build_submodel(d)
    print("sub flatbuffer: ours %d bytes, vendor %d bytes" % (len(new_sub), lay["sub_fbs_size"]))
    # value-level round trip
    ours = SubModel.GetRootAs(new_sub, 0)
    d2 = parse_submodel(ours)
    same = d2 == d
    print("parsed values round-trip:", same)
    if not same:
        for k in d:
            if d[k] != d2.get(k):
                print("  differs:", k, d[k], "vs", d2.get(k))
    new_hdr = build_header(hd)
    print("header: ours %d bytes, vendor %d bytes" % (len(new_hdr), lay["header_size"]))
    hdr_round = parse_header(Header.GetRootAs(new_hdr, 0))
    print("header round-trip:", hdr_round == hd)
    if hdr_round != hd:
        for k in hd:
            if hd[k] != hdr_round.get(k):
                print("  header differs:", k)
    blob = bytearray(raw)
    if len(new_sub) > lay["sub_fbs_size"]:
        print("our submodel is larger than the slot; not splicing")
        return 1
    if len(new_hdr) <= lay["header_size"]:
        h0 = HEADER_OFFSET
        blob[h0:h0 + lay["header_size"]] = new_hdr + bytes(lay["header_size"] - len(new_hdr))
        print("header spliced")
    else:
        print("our header does not fit; keeping the vendor header")
    start = lay["sub_fbs_offset"]
    blob[start:start + lay["sub_fbs_size"]] = new_sub + bytes(lay["sub_fbs_size"] - len(new_sub))
    open(a.out, "wb").write(bytes(blob))
    print("wrote %s with our submodel spliced in" % a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
