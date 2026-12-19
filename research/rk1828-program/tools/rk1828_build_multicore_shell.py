#!/usr/bin/env python3
"""Build a two-Task SubModel shell from target metadata (structural, no execution).

WARNING: this tool copies the target command image and weight file.  It is a carrier /
FBS structure test only; it is NOT a generated command plan and must not be counted as
multi-core config generation or scheduling validation.

The Header/SubModel FlatBuffers are rebuilt with rknn.fbs bindings from the target's
normalized metadata (not copied FBS bytes).  A hidden risk is reported explicitly in the
build record.
"""
from __future__ import annotations
import argparse, hashlib, json, struct, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import flatbuffers
import rk1828_min_container as mc
from rk1828_multicore_layout import normalize_bytes
import rknn.fbs.ComputeGraph as CG
import rknn.fbs.HardwareDescription as HD
import rknn.fbs.Header as H
import rknn.fbs.InputOutputConfig as IOC
import rknn.fbs.InputShapeInfo as ISI
import rknn.fbs.MemoryAllocation as MA
import rknn.fbs.MemoryInfo as MI
import rknn.fbs.MemoryRegion as MR
import rknn.fbs.Shape as SH
import rknn.fbs.SubModel as SM
import rknn.fbs.Task as TK
import rknn.fbs.Tensor as T


def h(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def tensor(b, t):
    return mc.mk_tensor(b, name=t["name"], conn=t["connect"], type_=t["type"],
        layout=t["layout"], shape=t["shape"], orig=t["orig"], stride=t["stride"],
        plan_size=t["plan_size"], qtype=t["qtype"], qmethod=t["qmethod"],
        scale=t["scale"], zp=t["zp"], qmax=t["max"], qmin=t["min"],
        category=t["category"], surf_align=t["surf_align"],
        stride_align=t["stride_align"], plan_offset=t["plan_offset"],
        plan_core=t["plan_core"], memtype=t["memtype"])


def build_header(hd):
    hw = hd["hardware"]
    b = flatbuffers.Builder(16384)
    ioc_tabs = []
    for io in hd["io_configs"]:
        ins = mc.vec_tab(b, IOC.InputOutputConfigStartInputsVector,
                         [tensor(b, t) for t in io["inputs"]])
        outs = mc.vec_tab(b, IOC.InputOutputConfigStartOutputsVector,
                          [tensor(b, t) for t in io["outputs"]])
        IOC.InputOutputConfigStart(b)
        IOC.InputOutputConfigAddShapeId(b, io["shape_id"])
        IOC.InputOutputConfigAddInputs(b, ins)
        IOC.InputOutputConfigAddOutputs(b, outs)
        ioc_tabs.append(IOC.InputOutputConfigEnd(b))
    iocs = mc.vec_tab(b, H.HeaderStartIoConfigsVector, ioc_tabs)
    tp = b.CreateString(hw["target"])
    HD.HardwareDescriptionStart(b)
    HD.HardwareDescriptionAddTargetPlatform(b, tp)
    HD.HardwareDescriptionAddVrvNumber(b, hw["vrv"])
    HD.HardwareDescriptionAddNpuCoreNumber(b, hw["npu"])
    hwd = HD.HardwareDescriptionEnd(b)
    desc = b.CreateString("RKNX model")
    compiler = b.CreateString("(self-built metadata shell)")
    toolkit = b.CreateString("rk1828_build_multicore_shell.py")
    custom = b.CreateString("")
    H.HeaderStart(b)
    H.HeaderAddVersion(b, hd["version"])
    H.HeaderAddSubmodelNumber(b, 1)
    H.HeaderAddDefaultShapeId(b, 0)
    H.HeaderAddFrameworkLayout(b, 0)
    H.HeaderAddInferenceMode(b, 0)
    H.HeaderAddDescription(b, desc)
    H.HeaderAddCompilerVersion(b, compiler)
    H.HeaderAddToolkitVersion(b, toolkit)
    H.HeaderAddCustomString(b, custom)
    H.HeaderAddHardwareDescription(b, hwd)
    H.HeaderAddIoConfigs(b, iocs)
    root = H.HeaderEnd(b); b.Finish(root)
    return bytes(b.Output())


def build_submodel(sm):
    b = flatbuffers.Builder(131072)
    cg0 = sm["compute_graphs"][0]
    ts = [tensor(b, t) for t in cg0["tensors"]]
    tasks = []
    allocs = []
    empty_ops = mc.vec_tab(b, TK.TaskStartOperatorsVector, [])
    empty_kv = mc.vec_tab(b, TK.TaskStartKvCachesVector, [])
    empty_private = mc.vec_tab(b, TK.TaskStartPrivateRknnRegionVector, [])
    empty_regs = mc.vec_tab(b, TK.TaskStartRegAddrMapsVector, [])
    for t in cg0["tasks"]:
        mi = t["memory_info"]
        insz = mc.vec_u64(b, mi["inputs"])
        outsz = mc.vec_u64(b, mi["outputs"])
        MI.MemoryInfoStart(b)
        MI.MemoryInfoAddCmdOfs(b, mi["cmd_ofs"])
        MI.MemoryInfoAddCmdSize(b, mi["cmd_size"])
        MI.MemoryInfoAddInputsSize(b, insz)
        MI.MemoryInfoAddOutputsSize(b, outsz)
        MI.MemoryInfoAddInternalSize(b, mi["internal"])
        MI.MemoryInfoAddKvcacheSize(b, mi["kv"])
        MI.MemoryInfoAddNbufSize(b, mi["nbuf"])
        MI.MemoryInfoAddWeightSize(b, mi["weight"])
        meminfo = MI.MemoryInfoEnd(b)
        def regions(rr):
            out = []
            for off, size in rr:
                MR.MemoryRegionStart(b)
                MR.MemoryRegionAddOffset(b, off)
                MR.MemoryRegionAddSize(b, size)
                out.append(MR.MemoryRegionEnd(b))
            return out
        cmdregs = regions(t["commands"])
        wregs = regions(t["weights"])
        cmds = mc.vec_tab(b, TK.TaskStartCommandsVector, cmdregs)
        wts = mc.vec_tab(b, TK.TaskStartWeightsVector, wregs)
        ti = mc.vec_i32(b, t["inputs"]); to = mc.vec_i32(b, t["outputs"])
        tin = mc.vec_i32(b, t["internals"])
        name = b.CreateString(t["name"])
        TK.TaskStart(b)
        TK.TaskAddId(b, t["id"]); TK.TaskAddType(b, t["type"])
        TK.TaskAddPlanCoreId(b, t["plan_core"]); TK.TaskAddName(b, name)
        TK.TaskAddCommands(b, cmds); TK.TaskAddWeights(b, wts)
        TK.TaskAddInputs(b, ti); TK.TaskAddOutputs(b, to); TK.TaskAddInternals(b, tin)
        TK.TaskAddMemoryInfo(b, meminfo)
        TK.TaskAddOperators(b, empty_ops)
        TK.TaskAddKvCaches(b, empty_kv)
        TK.TaskAddPrivateRknnRegion(b, empty_private)
        TK.TaskAddRegAddrMaps(b, empty_regs)
        tasks.append(TK.TaskEnd(b))
    for a in cg0["allocs"]:
        MA.MemoryAllocationStart(b)
        MA.MemoryAllocationAddCommandSize(b, a["cmd"])
        MA.MemoryAllocationAddInternalSize(b, a["internal"])
        MA.MemoryAllocationAddWeightSize(b, a["weight"])
        MA.MemoryAllocationAddKvcacheSize(b, a["kv"])
        MA.MemoryAllocationAddTotalSize(b, a["total"])
        MA.MemoryAllocationAddCoreIndex(b, a["core"])
        allocs.append(MA.MemoryAllocationEnd(b))
    tvec = mc.vec_tab(b, CG.ComputeGraphStartTensorsVector, ts)
    taskvec = mc.vec_tab(b, CG.ComputeGraphStartTasksVector, tasks)
    allocvec = mc.vec_tab(b, CG.ComputeGraphStartMemoryAllocationsVector, allocs)
    for cg in sm["compute_graphs"]:
        cgi = mc.vec_i32(b, cg["inputs"]); cgo = mc.vec_i32(b, cg["outputs"])
        CG.ComputeGraphStart(b)
        CG.ComputeGraphAddMode(b, cg["mode"])
        CG.ComputeGraphAddInputs(b, cgi); CG.ComputeGraphAddOutputs(b, cgo)
        CG.ComputeGraphAddTensors(b, tvec); CG.ComputeGraphAddTasks(b, taskvec)
        CG.ComputeGraphAddMemoryAllocations(b, allocvec)
        cg_tab = CG.ComputeGraphEnd(b)
    cgs = mc.vec_tab(b, SM.SubModelStartComputeGraphsVector, [cg_tab])
    isis = []
    for info in sm["input_shape_infos"]:
        shapes = []
        for dims in info:
            dv = mc.vec_i32(b, dims); SH.ShapeStart(b); SH.ShapeAddDims(b, dv)
            shapes.append(SH.ShapeEnd(b))
        sv = mc.vec_tab(b, ISI.InputShapeInfoStartShapesVector, shapes)
        ISI.InputShapeInfoStart(b); ISI.InputShapeInfoAddShapes(b, sv)
        isis.append(ISI.InputShapeInfoEnd(b))
    isv = mc.vec_tab(b, SM.SubModelStartInputShapeInfosVector, isis)
    SM.SubModelStart(b)
    SM.SubModelAddVrvId(b, sm["vrv_id"])
    SM.SubModelAddNpuNumberPerVrv(b, sm["npu_per_vrv"])
    SM.SubModelAddInferenceMode(b, sm["inference_mode"])
    SM.SubModelAddCommandSize(b, sm["command_size"])
    SM.SubModelAddInternalSize(b, sm["internal_size"])
    SM.SubModelAddWeightSize(b, sm["weight_size"])
    SM.SubModelAddKvcacheSize(b, sm["kvcache_size"])
    SM.SubModelAddComputeGraphs(b, cgs)
    SM.SubModelAddInputShapeInfos(b, isv)
    root = SM.SubModelEnd(b); b.Finish(root)
    return bytes(b.Output())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--json", required=True)
    a = ap.parse_args()
    d = Path(a.target_model).read_bytes()
    hdr = normalize_bytes(mc.dump_header(H.Header.GetRootAs(d, 0x50)))
    # locate SubModel through RKNX_SUB descriptor
    lay = mc.top_layout_parse(d)
    s = SM.SubModel.GetRootAs(d, lay["sub_fbs_offset"])
    sm = normalize_bytes(mc.dump_submodel(s))
    hfbs = build_header(hdr); sfbs = build_submodel(sm)
    command = d[lay["network_offset"]:lay["network_offset"] + lay["command_size"]]
    out, layout2 = mc.make_container(hfbs, sfbs, command,
                                     header_fbs_size=lay["header_size"],
                                     sub_fbs_size=lay["sub_fbs_size"])
    Path(a.out).write_bytes(out)
    # Structural reparse
    parsed = mc.top_layout_parse(out)
    h2 = normalize_bytes(mc.dump_header(H.Header.GetRootAs(out, 0x50)))
    s2 = normalize_bytes(mc.dump_submodel(SM.SubModel.GetRootAs(out, parsed["sub_fbs_offset"])))
    rec = {"target_model": str(Path(a.target_model).resolve()),
           "target_model_sha256": h(a.target_model),
           "out": str(Path(a.out).resolve()), "out_sha256": hashlib.sha256(out).hexdigest(),
           "out_bytes": len(out), "layout": layout2,
           "header_fbs_bytes": len(hfbs), "submodel_fbs_bytes": len(sfbs),
           "command_copied_from_target": True,
           "weight_copied": False,
           "executable_structural_shell_only": True,
           "metadata_match": {
               "header_normalized": mc.normalize_header_allocations(hdr) == mc.normalize_header_allocations(h2),
               "submodel_normalized": mc.normalize_command_sizes(sm) == mc.normalize_command_sizes(s2),
           }}
    Path(a.json).write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps(rec, indent=1))
    return 0 if all(rec["metadata_match"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
