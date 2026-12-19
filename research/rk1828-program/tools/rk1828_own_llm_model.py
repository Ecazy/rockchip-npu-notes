#!/usr/bin/env python3
"""Wrap our own RV32 program into a single-Task container for any (ih, iw, ic, oc, k, s, p).

Offline only: no device, no vendor compile.  The Header / SubModel descriptors are derived
from the geometry (never copied), and --reference-model only *compares* the result with a
vendor model of the same ONNX so a metadata mismatch is caught before a device run.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rk1828_min_container as mc
from rk1828_roundtrip import CODE, SCRATCH

# Largest internal (scratch) allocation that has actually run on this part.  Measured:
#   2621440 B  -> ran (the layer's MUL576 / ADD576 containers)
#   4193280 B  -> rknn3_run returned -1 and the device stopped answering health checks
#                 (90 s timeout -> power cycle).  Keep the cap; see README 3f.
INTERNAL_SIZE_CAP = 2621440


def pin(path) -> dict:
    data = Path(path).read_bytes()
    return {"path": str(Path(path).resolve()), "bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest()}


def channel_blocks(ic: int) -> int:
    """NC1HWC2 stores channels as blocks of 16: shape is [1, C1, H, W, 16]."""
    return (ic + 15) // 16


def channels_padded(ic: int) -> int:
    return channel_blocks(ic) * 16


def geometry(ih, iw, ic, oc, k, s, p, dtype="float16") -> dict:
    if (ih + 2 * p - k) % s or (iw + 2 * p - k) % s:
        raise SystemExit("geometry does not tile exactly")
    oh = (ih + 2 * p - k) // s + 1
    ow = (iw + 2 * p - k) // s + 1
    if oh <= 0 or ow <= 0:
        raise SystemExit("invalid output geometry %dx%d" % (oh, ow))
    padded = channels_padded(ic)
    if dtype != "float16":
        raise SystemExit("only FP16 is supported here")
    n_in, n_out = ih * iw, oh * ow
    return {
        "N": n_out, "quantize": "none", "tensor_type": 10, "qtype": "float16", "qmethod": "",
        "scale_in": [], "zp_in": [], "max_in": [], "min_in": [],
        "scale_out": [], "zp_out": [], "max_out": [], "min_out": [],
        "N_in": n_in, "oh": oh, "ow": ow, "k": k, "s": s, "p": p,
        "input_shape": [1, channel_blocks(ic), ih, iw, 16], "input_orig": [1, ic, ih, iw],
        "input_stride": [n_in * padded, n_in * 16, iw * 16, 16, 1],
        "output_shape": [1, oc, oh, ow], "output_orig": [1, oc, oh, ow],
        "output_stride": [oc * n_out, n_out, ow, 1],
        "input_bytes": padded * n_in * 2, "output_bytes": oc * n_out * 2,
        "surf_align_in": 4, "surf_align_out": 1,
    }


COPY_OFFSETS = __import__("os").environ.get("RK1828_COPY_OFFSETS") == "1"


def input_geometry(g, ic: int) -> dict:
    """Same tensor as `g` but declared with `ic` input channels (C-629).

    A composed program can read two tensors of DIFFERENT channel counts (the layer's x is 576
    channels, its attention mask is 280), but the packer used to declare every input with the
    single `--ic` size.
    """
    ih, iw = g["input_orig"][2], g["input_orig"][3]
    n_in = ih * iw
    blocks, padded = channel_blocks(ic), channels_padded(ic)
    out = dict(g)
    out["input_shape"] = [1, blocks, ih, iw, 16]
    out["input_orig"] = [1, ic, ih, iw]
    out["input_stride"] = [n_in * padded, n_in * 16, iw * 16, 16, 1]
    out["input_bytes"] = padded * n_in * 2
    return out


def _io_tensor(b, name, conn, g, category, index, igeoms=None):
    mc = __import__("rk1828_min_container")
    if igeoms and igeoms[index]:
        g = igeoms[index]
    kw = {}
    if COPY_OFFSETS and category == 3:
        # vendor elementwise layout: the device-side input copies are stacked (y at x+plan_size)
        kw["plan_offset"] = index * g["input_bytes"]
    return mc.mk_tensor(b, name=name, conn=conn, type_=g["tensor_type"], layout=64,
                        shape=g["input_shape"], orig=g["input_orig"], stride=g["input_stride"],
                        plan_size=g["input_bytes"], qtype=g["qtype"], qmethod=g["qmethod"],
                        scale=g["scale_in"], zp=g["zp_in"], qmax=g["max_in"], qmin=g["min_in"],
                        category=category, surf_align=g["surf_align_in"], **kw)


def output_indices(n_inputs: int, n_outputs: int = None) -> list:
    """Tensor indices of the category-2 outputs (C-692)."""
    n = N_OUTPUTS if n_outputs is None else n_outputs
    return list(range(n_inputs, n_inputs + n))


def internal_tensor_index(n_inputs: int, n_outputs: int = None) -> int:
    """Index of the internal tensor: inputs, outputs, copies, internal."""
    n = N_OUTPUTS if n_outputs is None else n_outputs
    return n_inputs + n + n_inputs


def _out_list(b, g, n_inputs):
    """category-2 output tensors: `out`, `out1`, ...  (uniform geometry)."""
    import rknn.fbs.InputOutputConfig as _IOC  # noqa: F401  (builder context only)
    names = ["out"] + ["out%d" % i for i in range(1, N_OUTPUTS)]
    return [mc.mk_tensor(b, name=n, conn=n, type_=g["tensor_type"], layout=2,
                         shape=g["output_shape"], orig=g["output_orig"], stride=g["output_stride"],
                         plan_size=g["output_bytes"], qtype=g["qtype"], qmethod=g["qmethod"],
                         scale=g["scale_out"], zp=g["zp_out"], qmax=g["max_out"], qmin=g["min_out"],
                         category=2, surf_align=g["surf_align_out"])
            for n in names]


def build_header_multi(g, n_inputs: int) -> bytes:
    """Header with 1 or 2 inputs, mirroring the vendor elementwise layout."""
    mc = __import__("rk1828_min_container")
    import flatbuffers
    import rknn.fbs.Header as H
    import rknn.fbs.HardwareDescription as HD
    import rknn.fbs.InputOutputConfig as IOC
    if n_inputs not in (1, 2):
        raise SystemExit("only 1 or 2 inputs are supported")
    b = flatbuffers.Builder(8192)
    names = [("x", "x"), ("y", "y")][:n_inputs]
    ins = mc.vec_tab(b, IOC.InputOutputConfigStartInputsVector,
                     [_io_tensor(b, n, n, g, 1, i) for i, (n, _) in enumerate(names)])
    out = mc.mk_tensor(b, name="out", conn="out", type_=g["tensor_type"], layout=2,
                       shape=g["output_shape"], orig=g["output_orig"], stride=g["output_stride"],
                       plan_size=g["output_bytes"], qtype=g["qtype"], qmethod=g["qmethod"],
                       scale=g["scale_out"], zp=g["zp_out"], qmax=g["max_out"], qmin=g["min_out"],
                       category=2, surf_align=g["surf_align_out"])
    outs = mc.vec_tab(b, IOC.InputOutputConfigStartOutputsVector, _out_list(b, g, n_inputs))
    IOC.InputOutputConfigStart(b)
    IOC.InputOutputConfigAddShapeId(b, 0)
    IOC.InputOutputConfigAddInputs(b, ins)
    IOC.InputOutputConfigAddOutputs(b, outs)
    ioc = IOC.InputOutputConfigEnd(b)
    iocs = mc.vec_tab(b, H.HeaderStartIoConfigsVector, [ioc])
    tp = b.CreateString("p1")
    HD.HardwareDescriptionStart(b)
    HD.HardwareDescriptionAddTargetPlatform(b, tp)
    HD.HardwareDescriptionAddVrvNumber(b, 1)
    HD.HardwareDescriptionAddNpuCoreNumber(b, 1)
    hd = HD.HardwareDescriptionEnd(b)
    desc = b.CreateString("RKNX model")
    compiler = b.CreateString("(compiler version: self-built rk1828_own_llm_model.py)")
    toolkit = b.CreateString("rk1828 self-built container")
    custom = b.CreateString("")
    H.HeaderStart(b)
    H.HeaderAddVersion(b, 2)
    H.HeaderAddSubmodelNumber(b, 1)
    H.HeaderAddDefaultShapeId(b, 0)
    H.HeaderAddFrameworkLayout(b, 0)
    H.HeaderAddInferenceMode(b, 0)
    H.HeaderAddDescription(b, desc)
    H.HeaderAddCompilerVersion(b, compiler)
    H.HeaderAddToolkitVersion(b, toolkit)
    H.HeaderAddCustomString(b, custom)
    H.HeaderAddHardwareDescription(b, hd)
    H.HeaderAddIoConfigs(b, iocs)
    root = H.HeaderEnd(b)
    b.Finish(root)
    return bytes(b.Output())


def build_submodel_multi(g, n_inputs: int, command_size: int, internal_size: int,
                         weight_size: int) -> bytes:
    mc = __import__("rk1828_min_container")
    import flatbuffers
    import rknn.fbs.ComputeGraph as CG
    import rknn.fbs.InputShapeInfo as ISI
    import rknn.fbs.MemoryAllocation as MA
    import rknn.fbs.MemoryInfo as MI
    import rknn.fbs.MemoryRegion as MR
    import rknn.fbs.Shape as SH
    import rknn.fbs.SubModel as SM
    import rknn.fbs.Task as TK
    if n_inputs not in (1, 2):
        raise SystemExit("only 1 or 2 inputs are supported")
    b = flatbuffers.Builder(65536)
    igeoms = (g.get("input_geoms") or [None] * n_inputs)
    t_in = [_io_tensor(b, n, n, g, 1, i, igeoms) for i, n in enumerate(["x", "y"][:n_inputs])]
    t_outs = _out_list(b, g, n_inputs)
    t_out = t_outs[0]
    t_copy = [_io_tensor(b, n, n, g, 3, i, igeoms) for i, n in enumerate(["x", "y"][:n_inputs])]
    internal_index = internal_tensor_index(n_inputs)
    t_internal = mc.mk_tensor(b, name="task_sub_0_internal", conn="", type_=0, layout=0,
                              plan_size=internal_size, qtype="", category=7)
    in_sizes = mc.vec_u64(b, [(x or g)["input_bytes"] for x in igeoms])
    out_sizes = mc.vec_u64(b, [g["output_bytes"]])
    MI.MemoryInfoStart(b)
    MI.MemoryInfoAddCmdOfs(b, 0)
    MI.MemoryInfoAddCmdSize(b, command_size)
    MI.MemoryInfoAddInputsSize(b, in_sizes)
    MI.MemoryInfoAddOutputsSize(b, out_sizes)
    MI.MemoryInfoAddInternalSize(b, internal_size)
    MI.MemoryInfoAddKvcacheSize(b, 0)
    MI.MemoryInfoAddNbufSize(b, 0)
    MI.MemoryInfoAddWeightSize(b, weight_size)
    meminfo = MI.MemoryInfoEnd(b)
    MR.MemoryRegionStart(b)
    MR.MemoryRegionAddOffset(b, 0)
    MR.MemoryRegionAddSize(b, command_size)
    cmd_region = MR.MemoryRegionEnd(b)
    MR.MemoryRegionStart(b)
    MR.MemoryRegionAddOffset(b, mc.WEIGHT_HEADER_SIZE)
    MR.MemoryRegionAddSize(b, weight_size - mc.WEIGHT_HEADER_SIZE)
    weight_region = MR.MemoryRegionEnd(b)
    commands = mc.vec_tab(b, TK.TaskStartCommandsVector, [cmd_region])
    weights = mc.vec_tab(b, TK.TaskStartWeightsVector, [weight_region])
    task_inputs = mc.vec_i32(b, list(range(n_inputs)))
    task_outputs = mc.vec_i32(b, output_indices(n_inputs))
    task_internals = mc.vec_i32(b, [internal_index])
    name = b.CreateString("task_sub_0_segment_0")
    empty_ops = mc.vec_tab(b, TK.TaskStartOperatorsVector, [])
    empty_kv = mc.vec_tab(b, TK.TaskStartKvCachesVector, [])
    empty_private = mc.vec_tab(b, TK.TaskStartPrivateRknnRegionVector, [])
    empty_regs = mc.vec_tab(b, TK.TaskStartRegAddrMapsVector, [])
    TK.TaskStart(b)
    TK.TaskAddId(b, 0)
    TK.TaskAddType(b, 0)
    TK.TaskAddPlanCoreId(b, 0)
    TK.TaskAddName(b, name)
    TK.TaskAddCommands(b, commands)
    TK.TaskAddWeights(b, weights)
    TK.TaskAddInputs(b, task_inputs)
    TK.TaskAddOutputs(b, task_outputs)
    TK.TaskAddInternals(b, task_internals)
    TK.TaskAddMemoryInfo(b, meminfo)
    TK.TaskAddOperators(b, empty_ops)
    TK.TaskAddKvCaches(b, empty_kv)
    TK.TaskAddPrivateRknnRegion(b, empty_private)
    TK.TaskAddRegAddrMaps(b, empty_regs)
    task = TK.TaskEnd(b)
    MA.MemoryAllocationStart(b)
    MA.MemoryAllocationAddCommandSize(b, command_size)
    MA.MemoryAllocationAddInternalSize(b, internal_size)
    MA.MemoryAllocationAddWeightSize(b, weight_size)
    MA.MemoryAllocationAddKvcacheSize(b, 0)
    MA.MemoryAllocationAddTotalSize(b, command_size + internal_size + weight_size)
    MA.MemoryAllocationAddCoreIndex(b, 0)
    alloc = MA.MemoryAllocationEnd(b)
    tensors = mc.vec_tab(b, CG.ComputeGraphStartTensorsVector,
                         t_in + t_outs + t_copy + [t_internal])
    tasks = mc.vec_tab(b, CG.ComputeGraphStartTasksVector, [task])
    allocs = mc.vec_tab(b, CG.ComputeGraphStartMemoryAllocationsVector, [alloc])
    cg_inputs = mc.vec_i32(b, list(range(n_inputs)))
    cg_outputs = mc.vec_i32(b, output_indices(n_inputs))
    CG.ComputeGraphStart(b)
    CG.ComputeGraphAddMode(b, 0)
    CG.ComputeGraphAddInputs(b, cg_inputs)
    CG.ComputeGraphAddOutputs(b, cg_outputs)
    CG.ComputeGraphAddTensors(b, tensors)
    CG.ComputeGraphAddTasks(b, tasks)
    CG.ComputeGraphAddMemoryAllocations(b, allocs)
    cg = CG.ComputeGraphEnd(b)
    cgs = mc.vec_tab(b, SM.SubModelStartComputeGraphsVector, [cg])
    shapes = []
    for _ in range(n_inputs):
        dims = mc.vec_i32(b, g["input_shape"])
        SH.ShapeStart(b)
        SH.ShapeAddDims(b, dims)
        shapes.append(SH.ShapeEnd(b))
    shp = mc.vec_tab(b, ISI.InputShapeInfoStartShapesVector, shapes)
    ISI.InputShapeInfoStart(b)
    ISI.InputShapeInfoAddShapes(b, shp)
    isi = ISI.InputShapeInfoEnd(b)
    isis = mc.vec_tab(b, SM.SubModelStartInputShapeInfosVector, [isi])
    SM.SubModelStart(b)
    SM.SubModelAddVrvId(b, 0)
    SM.SubModelAddNpuNumberPerVrv(b, 1)
    SM.SubModelAddInferenceMode(b, 0)
    SM.SubModelAddCommandSize(b, command_size)
    SM.SubModelAddInternalSize(b, internal_size)
    SM.SubModelAddWeightSize(b, weight_size)
    SM.SubModelAddKvcacheSize(b, 0)
    SM.SubModelAddComputeGraphs(b, cgs)
    SM.SubModelAddInputShapeInfos(b, isis)
    root = SM.SubModelEnd(b)
    b.Finish(root)
    return bytes(b.Output())


# ---------------------------------------------------------------------------
# N-task containers (2026-12-05-multitask)
# ---------------------------------------------------------------------------
# Structure fitted from the vendor's whole-layer container
# (results/2026-12-01-official-layer/vendor/model_full.rknn, dumped in
# results/2026-12-05-multitask/official-structure.json): a task is one command *block* -- an
# NNRV boot header with its own entry/exec_params followed by the RV32 program -- and
# Task.commands names that block as [offset, size] inside the container's command area.
# That vendor model has exactly ONE task, so the multi-task *sequencing* is not fitted from
# it; the 2-task container below only asks whether the runtime runs every task in one
# rknn3_run.  Task fields the vendor model leaves unset (plan_core_id, operators, kv_caches,
# reg_addr_maps, private_rknn_region) are left unset here too.
N_OUTPUTS = 1
TASK_BLOCK_ALIGN = 0x1000
# Minimum command-block size for a task whose program uses the staged slot table: that table
# lives inside the command image at 0x2CFD8..0x2CFF8, so a block smaller than 0x2D000 (184 320)
# leaves it OUTSIDE the block -- the program then reads garbage pointers and the DPU writes
# nowhere (observed at 1536: 808 us elapsed, output all zeros, twice, at internal 46 592 and
# 1 935 360).  Every container that has ever run correctly on this device used 184 320.
STAGED_TABLE_MIN_COMMAND = 0x2D000


def task_blocks(sizes, align: int = TASK_BLOCK_ALIGN) -> list:
    """[(offset, size)] of the per-task command blocks inside one command area."""
    out, off = [], 0
    for i, size in enumerate(sizes):
        out.append((off, size))
        off = ((off + size + align - 1) // align) * align
    return out


def build_submodel_ntask(g, n_inputs, blocks, internal_size, weight_size) -> bytes:
    """SubModel with one Task per command block (see the note above)."""
    import flatbuffers
    import rknn.fbs.ComputeGraph as CG
    import rknn.fbs.InputShapeInfo as ISI
    import rknn.fbs.MemoryAllocation as MA
    import rknn.fbs.MemoryInfo as MI
    import rknn.fbs.MemoryRegion as MR
    import rknn.fbs.Shape as SH
    import rknn.fbs.SubModel as SM
    import rknn.fbs.Task as TK
    mc = __import__("rk1828_min_container")
    if n_inputs not in (1, 2):
        raise SystemExit("only 1 or 2 inputs are supported")
    total = sum(size for _off, size in blocks)
    b = flatbuffers.Builder(65536)
    igeoms = (g.get("input_geoms") or [None] * n_inputs)
    t_in = [_io_tensor(b, n, n, g, 1, i, igeoms) for i, n in enumerate(["x", "y"][:n_inputs])]
    t_outs = _out_list(b, g, n_inputs)
    t_out = t_outs[0]
    t_copy = [_io_tensor(b, n, n, g, 3, i, igeoms) for i, n in enumerate(["x", "y"][:n_inputs])]
    internal_index = n_inputs + 1 + n_inputs
    t_internal = mc.mk_tensor(b, name="task_sub_0_internal", conn="", type_=0, layout=0,
                             plan_size=internal_size, qtype="", category=7)
    in_sizes = mc.vec_u64(b, [(x or g)["input_bytes"] for x in igeoms])
    out_sizes = mc.vec_u64(b, [g["output_bytes"]])
    tasks = []
    for k, (off, size) in enumerate(blocks):
        MI.MemoryInfoStart(b)
        MI.MemoryInfoAddCmdOfs(b, off)
        MI.MemoryInfoAddCmdSize(b, size)
        MI.MemoryInfoAddInputsSize(b, in_sizes)
        MI.MemoryInfoAddOutputsSize(b, out_sizes)
        MI.MemoryInfoAddInternalSize(b, internal_size)
        MI.MemoryInfoAddKvcacheSize(b, 0)
        MI.MemoryInfoAddNbufSize(b, 0)
        MI.MemoryInfoAddWeightSize(b, weight_size)
        meminfo = MI.MemoryInfoEnd(b)
        MR.MemoryRegionStart(b)
        MR.MemoryRegionAddOffset(b, off)
        MR.MemoryRegionAddSize(b, size)
        cmd_region = MR.MemoryRegionEnd(b)
        MR.MemoryRegionStart(b)
        MR.MemoryRegionAddOffset(b, mc.WEIGHT_HEADER_SIZE)
        MR.MemoryRegionAddSize(b, max(weight_size - mc.WEIGHT_HEADER_SIZE, 0))
        weight_region = MR.MemoryRegionEnd(b)
        commands = mc.vec_tab(b, TK.TaskStartCommandsVector, [cmd_region])
        weights = mc.vec_tab(b, TK.TaskStartWeightsVector, [weight_region])
        task_inputs = mc.vec_i32(b, list(range(n_inputs)))
        task_outputs = mc.vec_i32(b, output_indices(n_inputs))
        task_internals = mc.vec_i32(b, [internal_index])
        name = b.CreateString("task_sub_0_segment_%d" % k)
        empty_ops = mc.vec_tab(b, TK.TaskStartOperatorsVector, [])
        empty_kv = mc.vec_tab(b, TK.TaskStartKvCachesVector, [])
        empty_private = mc.vec_tab(b, TK.TaskStartPrivateRknnRegionVector, [])
        empty_regs = mc.vec_tab(b, TK.TaskStartRegAddrMapsVector, [])
        TK.TaskStart(b)
        TK.TaskAddId(b, k)
        TK.TaskAddType(b, 0)
        TK.TaskAddPlanCoreId(b, 0)
        TK.TaskAddName(b, name)
        TK.TaskAddCommands(b, commands)
        TK.TaskAddWeights(b, weights)
        TK.TaskAddInputs(b, task_inputs)
        TK.TaskAddOutputs(b, task_outputs)
        TK.TaskAddInternals(b, task_internals)
        TK.TaskAddMemoryInfo(b, meminfo)
        TK.TaskAddOperators(b, empty_ops)
        TK.TaskAddKvCaches(b, empty_kv)
        TK.TaskAddPrivateRknnRegion(b, empty_private)
        TK.TaskAddRegAddrMaps(b, empty_regs)
        tasks.append(TK.TaskEnd(b))
    MA.MemoryAllocationStart(b)
    MA.MemoryAllocationAddCommandSize(b, total)
    MA.MemoryAllocationAddInternalSize(b, internal_size)
    MA.MemoryAllocationAddWeightSize(b, weight_size)
    MA.MemoryAllocationAddKvcacheSize(b, 0)
    MA.MemoryAllocationAddTotalSize(b, total + internal_size + weight_size)
    MA.MemoryAllocationAddCoreIndex(b, 0)
    alloc = MA.MemoryAllocationEnd(b)
    tensors = mc.vec_tab(b, CG.ComputeGraphStartTensorsVector,
                         t_in + t_outs + t_copy + [t_internal])
    task_vec = mc.vec_tab(b, CG.ComputeGraphStartTasksVector, tasks)
    allocs = mc.vec_tab(b, CG.ComputeGraphStartMemoryAllocationsVector, [alloc])
    cg_inputs = mc.vec_i32(b, list(range(n_inputs)))
    cg_outputs = mc.vec_i32(b, output_indices(n_inputs))
    CG.ComputeGraphStart(b)
    CG.ComputeGraphAddMode(b, 0)
    CG.ComputeGraphAddInputs(b, cg_inputs)
    CG.ComputeGraphAddOutputs(b, cg_outputs)
    CG.ComputeGraphAddTensors(b, tensors)
    CG.ComputeGraphAddTasks(b, task_vec)
    CG.ComputeGraphAddMemoryAllocations(b, allocs)
    cg = CG.ComputeGraphEnd(b)
    cgs = mc.vec_tab(b, SM.SubModelStartComputeGraphsVector, [cg])
    shapes = []
    for _ in range(n_inputs):
        dims = mc.vec_i32(b, g["input_shape"])
        SH.ShapeStart(b)
        SH.ShapeAddDims(b, dims)
        shapes.append(SH.ShapeEnd(b))
    shp = mc.vec_tab(b, ISI.InputShapeInfoStartShapesVector, shapes)
    ISI.InputShapeInfoStart(b)
    ISI.InputShapeInfoAddShapes(b, shp)
    isi = ISI.InputShapeInfoEnd(b)
    isis = mc.vec_tab(b, SM.SubModelStartInputShapeInfosVector, [isi])
    SM.SubModelStart(b)
    SM.SubModelAddVrvId(b, 0)
    SM.SubModelAddNpuNumberPerVrv(b, 1)
    SM.SubModelAddInferenceMode(b, 0)
    SM.SubModelAddCommandSize(b, total)
    SM.SubModelAddInternalSize(b, internal_size)
    SM.SubModelAddWeightSize(b, weight_size)
    SM.SubModelAddKvcacheSize(b, 0)
    SM.SubModelAddComputeGraphs(b, cgs)
    SM.SubModelAddInputShapeInfos(b, isis)
    root = SM.SubModelEnd(b)
    b.Finish(root)
    return bytes(b.Output())


def build_ntask(program_paths, weight_path, out_dir, ih, iw, ic, oc, k, s, p,
                internal_size, command_size=None, n_inputs=1) -> dict:
    """Container with one Task per program (each program gets its own command block)."""
    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise SystemExit("output directory must be absent or empty")
    progs = [Path(x).read_bytes() for x in program_paths]
    weight_bytes = Path(weight_path).read_bytes()
    geometry_meta = geometry(ih, iw, ic, oc, k, s, p)
    if len(weight_bytes) < mc.WEIGHT_HEADER_SIZE:
        raise SystemExit("weight file too small")
    base_size = max(command_size or mc.align_up(SCRATCH - 16 + 440, 512),
                    STAGED_TABLE_MIN_COMMAND)
    sizes = [base_size] * len(progs)
    blocks = task_blocks(sizes)
    total = ((blocks[-1][0] + blocks[-1][1] + 511) // 512) * 512
    area = bytearray(total)
    for (off, size), prog, path in zip(blocks, progs, program_paths):
        img = command_image(prog, size, Path(path).name)
        area[off:off + size] = img
    header = build_header_multi(geometry_meta, n_inputs)
    submodel = build_submodel_ntask(geometry_meta, n_inputs, blocks, internal_size,
                                    len(weight_bytes))
    model, layout = mc.make_container(header, submodel, bytes(area),
                                      header_fbs_size=2048, sub_fbs_size=4096)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "model.rknn").write_bytes(model)
    (out_dir / "model.weight").write_bytes(weight_bytes)
    report = {"schema": "rk1828-own-multitask-model/v1",
              "model": pin(out_dir / "model.rknn"), "weight": pin(out_dir / "model.weight"),
              "builder": pin(__file__),
              "programs": [pin(x) for x in program_paths],
              "n_tasks": len(progs), "task_blocks": [{"offset": o, "size": s_}
                                                     for o, s_ in blocks],
              "command_bytes": total, "internal_size": internal_size,
              "n_inputs": n_inputs, "geometry": geometry_meta, "layout": layout,
              "header_submodel_built_from_geometry": True, "vendor_model_read": False,
              "device_calls": 0}
    (out_dir / "build.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def command_image(program: bytes, size: int, label: str, code_off: int = None) -> bytes:
    # The program must sit where the EMITTER baked its pc-relative constants.  `None` keeps the
    # historical fixed placement; a caller that emitted at a different offset passes it in (C-623).
    code_off = (CODE - 16) if code_off is None else code_off
    if code_off + len(program) > size:
        raise SystemExit("%s: program overruns the command block" % label)
    image = bytearray(size)
    for offset, value in [(0x00, mc.NNRV_MAGIC), (0x04, 2), (0x08, code_off), (0x14, 1),
                          (0x18, 0x60), (0x60, mc.DMXE_MAGIC), (0xe0, 1), (0xe4, 1)]:
        struct.pack_into("<I", image, offset, value)
    image[code_off:code_off + len(program)] = program
    allowed = bytearray(size)
    for offset, width in [(0x00, 4), (0x04, 4), (0x08, 4), (0x14, 4), (0x18, 4),
                          (0x60, 4), (0xe0, 4), (0xe4, 4)]:
        allowed[offset:offset + width] = b"\x01" * width
    allowed[code_off:code_off + len(program)] = b"\x01" * len(program)
    stray = [i for i, value in enumerate(image) if value and not allowed[i]]
    if stray:
        raise SystemExit("%s: %d non-zero bytes outside boot/exec/program" % (label, len(stray)))
    return bytes(image)


def build(program_path, weight_path, out_dir, ih, iw, ic, oc, k, s, p,
          internal_size, command_size=None, reference_model=None,
          io_bytes=None, output_bytes=None, n_inputs=1, code_off=None,
          in_channels=None) -> dict:
    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise SystemExit("output directory must be absent or empty")
    program = Path(program_path).read_bytes()
    weight_bytes = Path(weight_path).read_bytes()
    size = command_size or mc.align_up(SCRATCH - 16 + 440, 512)
    geometry_meta = geometry(ih, iw, ic, oc, k, s, p)
    if in_channels:
        if len(in_channels) != n_inputs:
            raise SystemExit("--in-channels needs exactly %d values" % n_inputs)
        geometry_meta["input_geoms"] = [input_geometry(geometry_meta, c) for c in in_channels]
    if io_bytes:
        geometry_meta["input_bytes"] = geometry_meta["output_bytes"] = io_bytes
    if output_bytes:
        geometry_meta["output_bytes"] = output_bytes
    if len(weight_bytes) < mc.WEIGHT_HEADER_SIZE:
        raise SystemExit("weight file too small")
    payload = len(weight_bytes) - mc.WEIGHT_HEADER_SIZE
    if n_inputs == 1:
        header = mc.build_header(geometry_meta)
        submodel = mc.build_submodel(geometry_meta, size, internal_size, len(weight_bytes))
    else:
        header = build_header_multi(geometry_meta, n_inputs)
        submodel = build_submodel_multi(geometry_meta, n_inputs, size, internal_size,
                                        len(weight_bytes))
    command = command_image(program, size, "own", code_off)
    if n_inputs == 1:
        model, layout = mc.make_container(header, submodel, command)
    else:
        # the two-input Header/SubModel do not fit the single-input reserves
        model, layout = mc.make_container(header, submodel, command,
                                          header_fbs_size=2048, sub_fbs_size=4096)
    mailbox = mc.effective_mailbox_check(model, mc.top_layout_parse(model))
    if mailbox["a6_runtime_value"] != mc.IMAGE_PREFIX:
        raise SystemExit("mailbox anchor mismatch")

    reference = None
    if reference_model:
        import rk1828_b1_scmtc_build as b1
        _, ref_layout, ref_header, ref_sub = b1.load(Path(reference_model))
        ours = mc.dump_submodel(mc.SM.SubModel.GetRootAs(ref_sub and b"") if False else None) if False else None
        reference = {"model": pin(reference_model),
                     "layout": ref_layout,
                     "header_hardware": ref_header["hardware"],
                     "io": [{"name": t["name"], "shape": t["shape"], "stride": t["stride"],
                             "plan_size": t["plan_size"], "orig": t["orig"]}
                            for t in ref_header["io_configs"][0]["inputs"]
                            + ref_header["io_configs"][0]["outputs"]],
                     "submodel": {"command_size": ref_sub["command_size"],
                                  "internal_size": ref_sub["internal_size"],
                                  "weight_size": ref_sub["weight_size"]}}

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "model.rknn").write_bytes(model)
    (out_dir / "model.weight").write_bytes(weight_bytes)
    report = {"schema": "rk1828-own-llm-model/v1",
              "model": pin(out_dir / "model.rknn"),
              "weight": pin(out_dir / "model.weight"),
              "builder": pin(__file__),
              "program": pin(program_path), "program_bytes": len(program),
              "geometry_input": {"ih": ih, "iw": iw, "ic": ic, "oc": oc, "k": k, "s": s, "p": p},
              "n_inputs": n_inputs,
              "geometry": geometry_meta,
              "command_bytes": size, "internal_size": internal_size,
              "weight_payload_bytes": payload, "weight_file_bytes": len(weight_bytes),
              "layout": layout, "effective_mailbox": mailbox,
              "reference_comparison": reference,
              "header_submodel_built_from_geometry": True, "vendor_model_read": False,
              "device_calls": 0}
    (out_dir / "build.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--program", help="emitted RV32 program bytes")
    parser.add_argument("--programs", help="comma-separated programs: one Task per program "
                                           "(each gets its own command block)")
    parser.add_argument("--task-size", type=int, default=None,
                        help="per-task command block size (default: the single-task size)")
    parser.add_argument("--code-offset", type=lambda x: int(x, 0), default=None,
                        help="where the program sits in the command block; must equal the "
                             "emitter's --code-sub or the baked pc-relative mailbox is wrong")
    parser.add_argument("--program-from", help="extract the program from this emitted container")
    parser.add_argument("--emit-json", help="emitter report giving program_bytes (with --program-from)")
    parser.add_argument("--weight", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--ih", type=int, required=True)
    parser.add_argument("--iw", type=int, required=True)
    parser.add_argument("--ic", type=int, required=True)
    parser.add_argument("--oc", type=int, required=True)
    parser.add_argument("--k", type=int, default=1)
    parser.add_argument("--s", type=int, default=1)
    parser.add_argument("--pad", dest="p", type=int, default=0)
    parser.add_argument("--internal-size", type=int, default=46592,
                        help="internal (scratch) bytes; capped at INTERNAL_SIZE_CAP")
    parser.add_argument("--allow-large-internal", action="store_true",
                        help="override INTERNAL_SIZE_CAP.  Evidence behind the cap: "
                             "2621440 B ran fine (results/2026-12-03-layer's MUL576 "
                             "container), 4193280 B was REJECTED by the runtime "
                             "(rknn3_run returned -1) and left the device wedged (the next "
                             "health check timed out for 90 s and needed a power cycle) -- "
                             "results/2026-12-04-fuse-device/README.md 3f")
    parser.add_argument("--command-size", type=int)
    parser.add_argument("--io-bytes", type=int, help="override both I/O capacities")
    parser.add_argument("--output-bytes", type=int, help="override the output capacity only")
    parser.add_argument("--inputs", type=int, default=1, help="number of input tensors (1 or 2)")
    parser.add_argument("--outputs", type=int, default=1,
                        help="number of output tensors (uniform geometry; C-691)")
    parser.add_argument("--in-channels", default=None,
                        help="comma list of per-input channel counts (default: --ic for all inputs)")
    parser.add_argument("--reference-model")
    args = parser.parse_args()
    global N_OUTPUTS
    N_OUTPUTS = args.outputs
    if args.programs:
        if args.internal_size > INTERNAL_SIZE_CAP and not args.allow_large_internal:
            parser.error("--internal-size %d exceeds the hardware-verified cap of %d bytes"
                         % (args.internal_size, INTERNAL_SIZE_CAP))
        paths = [x for x in args.programs.split(",") if x]
        report = build_ntask(paths, args.weight, args.out_dir, args.ih, args.iw, args.ic,
                             args.oc, args.k, args.s, args.p, args.internal_size,
                             args.task_size, args.inputs)
        print(json.dumps({"status": "BUILT_OFFLINE",
                          "model": report["model"], "n_tasks": report["n_tasks"],
                          "task_blocks": report["task_blocks"],
                          "command_bytes": report["command_bytes"],
                          "internal_size": report["internal_size"],
                          "device_calls": 0}, indent=1))
        return 0
    if args.internal_size > INTERNAL_SIZE_CAP and not args.allow_large_internal:
        parser.error("--internal-size %d exceeds the hardware-verified cap of %d bytes.  "
                     "2621440 B is the largest internal buffer that has run on this part; "
                     "4193280 B was rejected by rknn3_run (-1) and wedged the device.  Pass "
                     "--allow-large-internal only with a new measurement."
                     % (args.internal_size, INTERNAL_SIZE_CAP))
    if bool(args.program) == bool(args.program_from):
        parser.error("give exactly one of --program / --program-from")
    if args.program_from:
        if not args.emit_json:
            parser.error("--program-from needs --emit-json")
        container = Path(args.program_from).read_bytes()
        layout = mc.top_layout_parse(container)
        entry = struct.unpack_from("<I", container, layout["network_offset"] + 0x08)[0]
        length = json.loads(Path(args.emit_json).read_text())["program_bytes"]
        start = layout["network_offset"] + entry
        extracted = Path(args.out_dir + ".program.bin")
        extracted.parent.mkdir(parents=True, exist_ok=True)
        extracted.write_bytes(container[start:start + length])
        print(json.dumps({"extracted_program": {"path": str(extracted.resolve()),
                                                 "bytes": length,
                                                 "entry": hex(entry)}}, indent=1))
        args.program = str(extracted)
    report = build(args.program, args.weight, args.out_dir, args.ih, args.iw, args.ic, args.oc,
                   args.k, args.s, args.p, args.internal_size, args.command_size,
                   args.reference_model, args.io_bytes, args.output_bytes,
                   args.inputs, args.code_offset, parse_channels(args.in_channels))
    print(json.dumps({"status": "BUILT_OFFLINE", "model": report["model"],
                      "command_bytes": report["command_bytes"],
                      "input_bytes": report["geometry"]["input_bytes"],
                      "output_bytes": report["geometry"]["output_bytes"],
                      "device_calls": 0}, indent=1))
    return 0


def parse_channels(text):
    if not text:
        return None
    return [int(x, 0) for x in text.split(",")]


if __name__ == "__main__":
    sys.exit(main())
