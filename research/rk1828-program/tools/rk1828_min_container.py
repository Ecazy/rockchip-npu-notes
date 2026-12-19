#!/usr/bin/env python3
"""Build a minimal RKNN3 `.rknn` container from our own program + metadata.

This tool does **not** patch a vendor-compiled command image.  It synthesizes:
  * the 0x50-byte RKNX prefix;
  * the top-level `Header` FlatBuffer (through the toolkit's generated
    `rknn.fbs` bindings, serialized here from values derived from the geometry);
  * the `RKNX_SUB` descriptor;
  * the one-submodel `SubModel` FlatBuffer (one core, one task, one compute graph);
  * the command image: NNRV boot header + exec_params + our RV32 program.

The command image starts with `NNRV` at offset 0.  Entry and exec_params are relative
to that magic (C-42/C-34).  The config write trace is produced by our rule engine and
the code by `rk1828_emit_minconv.py`; the weight file is the already-known `.weight`
of the same ONNX (the tool only reuses its payload/header, never a vendor command).

Offline self-checks performed before writing:
  1. emitter `verify()` replays the generated program and compares every write with
     the supplied expanded trace;
  2. the complete container is re-parsed and all redundant size fields are checked;
  3. optionally, all non-command metadata is compared with a reference same-geometry
     vendor model (command-size fields normalized).

Usage:
  python3 tools/rk1828_min_container.py \
      --trace trace-24x14.json --weight model.weight \
      --ih 24 --iw 14 --ic 8 --oc 16 \
      --out self-built.rknn --json build.json \
      --reference-model target/model.rknn --compare-trace vendor-trace.json
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import struct
import sys
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

# The toolkit wheel's rknn.fbs modules live in the known local toolkit venv.  Allow an
# explicit override; this is only a serializer import, no vendor code is executed.
try:
    import rknn.fbs  # noqa: F401
except Exception:
    _site = os.environ.get("RK1828_FBS_SITE",
                           "/tmp/rk3env/lib/python3.12/site-packages")
    if os.path.isdir(_site):
        sys.path.insert(0, _site)
    import rknn.fbs  # noqa: F401

import flatbuffers  # noqa: E402
import rknn.fbs.ComputeGraph as CG  # noqa: E402
import rknn.fbs.HardwareDescription as HD  # noqa: E402
import rknn.fbs.Header as H  # noqa: E402
import rknn.fbs.InputOutputConfig as IOC  # noqa: E402
import rknn.fbs.InputShapeInfo as ISI  # noqa: E402
import rknn.fbs.MemoryAllocation as MA  # noqa: E402
import rknn.fbs.MemoryInfo as MI  # noqa: E402
import rknn.fbs.MemoryRegion as MR  # noqa: E402
import rknn.fbs.Shape as SH  # noqa: E402
import rknn.fbs.SubModel as SM  # noqa: E402
import rknn.fbs.Task as TK  # noqa: E402
import rknn.fbs.Tensor as T  # noqa: E402
import rk1828_cfg_retarget as cr  # noqa: E402
import rk1828_emit_minconv as em  # noqa: E402

MAGIC = "RKNX"
SUB_MAGIC = b"RKNX_SUB"
NNRV_MAGIC = 0x56524E4E
DMXE_MAGIC = 0x45584D44
HEADER_FBS_SIZE = 0x320
SUBMODEL_FBS_SIZE = 0x608
HEADER_PAD = 0x10
SUBMODEL_PAD = 0x10
PREFIX_SIZE = 0x50
SUB_DESC_SIZE = 0x58
EXEC_PARAMS_SUB = 0x60          # exec_params field in boot_params, relative to NNRV
IMAGE_PREFIX = 0x10             # runtime image_base precedes NNRV by 16 bytes
EXEC_PARAMS_RUNTIME_SUB = IMAGE_PREFIX + EXEC_PARAMS_SUB  # image_base-relative = 0x70
MAILBOX_RUNTIME_SUB = 0x10      # emitter contract: image_base+0x10 == NNRV
INTERNAL_SIZE = 32768
WEIGHT_HEADER_SIZE = 512
CODE_SUB_DEFAULT = 0x1000
ALIGN_DEFAULT = 0x100


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def json_default(o):
    if isinstance(o, bytes):
        return o.decode("utf-8", "replace")
    if hasattr(o, "tolist"):
        return o.tolist()
    raise TypeError("not JSON serializable: %r" % (o,))


def align_up(x: int, a: int) -> int:
    return (x + a - 1) // a * a


def vec_i32(b: flatbuffers.Builder, vals) -> int:
    b.StartVector(4, len(vals), 4)
    for v in reversed(list(vals)):
        b.PrependInt32(int(v))
    return b.EndVector()


def vec_u64(b: flatbuffers.Builder, vals) -> int:
    b.StartVector(8, len(vals), 8)
    for v in reversed(list(vals)):
        b.PrependUint64(int(v))
    return b.EndVector()


def vec_i64(b: flatbuffers.Builder, vals) -> int:
    b.StartVector(8, len(vals), 8)
    for v in reversed(list(vals)):
        b.PrependInt64(int(v))
    return b.EndVector()


def vec_f32(b: flatbuffers.Builder, vals) -> int:
    b.StartVector(4, len(vals), 4)
    for v in reversed(list(vals)):
        b.PrependFloat32(float(v))
    return b.EndVector()


def vec_tab(b: flatbuffers.Builder, startfn, tabs) -> int:
    tabs = list(tabs)
    startfn(b, len(tabs))
    for t in reversed(tabs):
        b.PrependUOffsetTRelative(t)
    return b.EndVector()


def mk_tensor(b, *, name, conn, type_=10, layout=0, shape=(), orig=(), stride=(),
              plan_size=0, qtype="", qmethod="", scale=(), zp=(), qmax=(), qmin=(),
              category=0, surf_align=1, stride_align=1,
              plan_offset=0, plan_core=0, memtype=0) -> int:
    n = b.CreateString(name)
    c = b.CreateString(conn)
    q = b.CreateString(qtype)
    qm = b.CreateString(qmethod)
    sv = vec_i32(b, shape)
    ov = vec_i32(b, orig)
    stv = vec_i64(b, stride)
    scv = vec_f32(b, scale)
    zv = vec_i32(b, zp)
    mxv = vec_f32(b, qmax)
    mnv = vec_f32(b, qmin)
    T.TensorStart(b)
    T.TensorAddName(b, n)
    T.TensorAddConnectTensorName(b, c)
    T.TensorAddType(b, type_)
    T.TensorAddLayout(b, layout)
    T.TensorAddShape(b, sv)
    T.TensorAddOrigShape(b, ov)
    T.TensorAddStride(b, stv)
    T.TensorAddPlanOffset(b, plan_offset)
    T.TensorAddPlanSize(b, plan_size)
    T.TensorAddPlanCoreId(b, plan_core)
    T.TensorAddQtype(b, q)
    T.TensorAddQmethod(b, qm)
    T.TensorAddScale(b, scv)
    T.TensorAddZeroPoint(b, zv)
    T.TensorAddMax(b, mxv)
    T.TensorAddMin(b, mnv)
    T.TensorAddCategory(b, category)
    T.TensorAddSurfAlignSize(b, surf_align)
    T.TensorAddStrideAlignSize(b, stride_align)
    T.TensorAddMemoryType(b, memtype)
    return T.TensorEnd(b)


def geometry_metadata(ih: int, iw: int, ic: int, oc: int,
                      k: int = 3, s: int = 1, p: int = 1,
                      quantize: str = "none", in_scale: float = 0.0,
                      in_zp: int = 0, out_scale: float = 0.0,
                      out_zp: int = 0, in_max: float | None = None,
                      in_min: float | None = None, out_max: float | None = None,
                      out_min: float | None = None) -> dict:
    """Values used by the small-conv tensor descriptors (C-106 contract)."""
    if ic != 8 or oc not in (8, 16, 32):
        raise SystemExit("this minimal-container builder supports ic=8, oc in {8,16,32}")
    oh = (ih + 2 * p - k) // s + 1
    ow = (iw + 2 * p - k) // s + 1
    if oh <= 0 or ow <= 0:
        raise SystemExit("invalid output geometry %dx%d" % (oh, ow))
    n_in = ih * iw
    n_out = oh * ow
    if quantize == "w8a8":
        padded_c, elem = 32, 1
        ttype, qtype, qmethod = 3, "int8", "layer"
        scale_in, zp_in = [float(in_scale)], [int(in_zp)]
        scale_out, zp_out = [float(out_scale)], [int(out_zp)]
        max_in = [float(in_max if in_max is not None else (127 - in_zp) * in_scale)]
        min_in = [float(in_min if in_min is not None else (-128 - in_zp) * in_scale)]
        max_out = [float(out_max if out_max is not None else (127 - out_zp) * out_scale)]
        min_out = [float(out_min if out_min is not None else (-128 - out_zp) * out_scale)]
    else:
        padded_c, elem = 16, 2
        ttype, qtype, qmethod = 10, "float16", ""
        scale_in = zp_in = scale_out = zp_out = []
        max_in = min_in = max_out = min_out = []
    in_bytes = padded_c * n_in * elem
    out_bytes = oc * n_out * elem
    return {
        "N": n_out,
        "quantize": quantize, "tensor_type": ttype, "qtype": qtype,
        "qmethod": qmethod,
        "scale_in": scale_in, "zp_in": zp_in, "max_in": max_in, "min_in": min_in,
        "scale_out": scale_out, "zp_out": zp_out, "max_out": max_out, "min_out": min_out,
        "N_in": n_in,
        "oh": oh,
        "ow": ow,
        "k": k,
        "s": s,
        "p": p,
        "input_shape": [1, 1, ih, iw, padded_c],
        "input_orig": [1, ic, ih, iw],
        "input_stride": [n_in * padded_c, n_in * padded_c, iw * padded_c, padded_c, 1],
        "output_shape": [1, oc, oh, ow],
        "output_orig": [1, oc, oh, ow],
        "output_stride": [oc * n_out, n_out, ow, 1],
        "input_bytes": in_bytes,
        "output_bytes": out_bytes,
        "surf_align_in": 4,
        "surf_align_out": 1,
    }


def build_header(g: dict) -> bytes:
    b = flatbuffers.Builder(8192)
    ti = mk_tensor(b, name="input", conn="input", type_=g["tensor_type"], layout=64,
                   shape=g["input_shape"], orig=g["input_orig"],
                   stride=g["input_stride"], plan_size=g["input_bytes"],
                   qtype=g["qtype"], qmethod=g["qmethod"], scale=g["scale_in"],
                   zp=g["zp_in"], qmax=g["max_in"], qmin=g["min_in"],
                   category=1, surf_align=g["surf_align_in"])
    to = mk_tensor(b, name="output", conn="output", type_=g["tensor_type"], layout=2,
                   shape=g["output_shape"], orig=g["output_orig"],
                   stride=g["output_stride"], plan_size=g["output_bytes"],
                   qtype=g["qtype"], qmethod=g["qmethod"], scale=g["scale_out"],
                   zp=g["zp_out"], qmax=g["max_out"], qmin=g["min_out"],
                   category=2, surf_align=g["surf_align_out"])
    ins = vec_tab(b, IOC.InputOutputConfigStartInputsVector, [ti])
    outs = vec_tab(b, IOC.InputOutputConfigStartOutputsVector, [to])
    IOC.InputOutputConfigStart(b)
    IOC.InputOutputConfigAddShapeId(b, 0)
    IOC.InputOutputConfigAddInputs(b, ins)
    IOC.InputOutputConfigAddOutputs(b, outs)
    ioc = IOC.InputOutputConfigEnd(b)
    iocs = vec_tab(b, H.HeaderStartIoConfigsVector, [ioc])

    tp = b.CreateString("p1")
    HD.HardwareDescriptionStart(b)
    HD.HardwareDescriptionAddTargetPlatform(b, tp)
    HD.HardwareDescriptionAddVrvNumber(b, 1)
    HD.HardwareDescriptionAddNpuCoreNumber(b, 1)
    hd = HD.HardwareDescriptionEnd(b)

    desc = b.CreateString("RKNX model")
    compiler = b.CreateString("(compiler version: self-built rk1828_min_container.py)")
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


def build_submodel(g: dict, command_size: int, internal_size: int,
                   weight_size: int) -> bytes:
    b = flatbuffers.Builder(32768)
    ti = mk_tensor(b, name="input", conn="input", type_=g["tensor_type"], layout=64,
                   shape=g["input_shape"], orig=g["input_orig"],
                   stride=g["input_stride"], plan_size=g["input_bytes"],
                   qtype=g["qtype"], qmethod=g["qmethod"], scale=g["scale_in"],
                   zp=g["zp_in"], qmax=g["max_in"], qmin=g["min_in"],
                   category=1, surf_align=g["surf_align_in"])
    to = mk_tensor(b, name="output", conn="output", type_=g["tensor_type"], layout=2,
                   shape=g["output_shape"], orig=g["output_orig"],
                   stride=g["output_stride"], plan_size=g["output_bytes"],
                   qtype=g["qtype"], qmethod=g["qmethod"], scale=g["scale_out"],
                   zp=g["zp_out"], qmax=g["max_out"], qmin=g["min_out"],
                   category=2, surf_align=g["surf_align_out"])
    tint = mk_tensor(b, name="input", conn="input", type_=g["tensor_type"], layout=64,
                     shape=g["input_shape"], orig=g["input_orig"],
                     stride=g["input_stride"], plan_size=g["input_bytes"],
                     qtype=g["qtype"], qmethod=g["qmethod"], scale=g["scale_in"],
                     zp=g["zp_in"], qmax=g["max_in"], qmin=g["min_in"],
                     category=3, surf_align=g["surf_align_in"])
    tbuf = mk_tensor(b, name="task_sub_0_internal", conn="", type_=0, layout=0,
                     plan_size=internal_size, qtype="", category=7)

    insz = vec_u64(b, [g["input_bytes"]])
    outsz = vec_u64(b, [g["output_bytes"]])
    MI.MemoryInfoStart(b)
    MI.MemoryInfoAddCmdOfs(b, 0)
    MI.MemoryInfoAddCmdSize(b, command_size)
    MI.MemoryInfoAddInputsSize(b, insz)
    MI.MemoryInfoAddOutputsSize(b, outsz)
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
    MR.MemoryRegionAddOffset(b, WEIGHT_HEADER_SIZE)
    MR.MemoryRegionAddSize(b, weight_size - WEIGHT_HEADER_SIZE)
    weight_region = MR.MemoryRegionEnd(b)
    commands = vec_tab(b, TK.TaskStartCommandsVector, [cmd_region])
    weights = vec_tab(b, TK.TaskStartWeightsVector, [weight_region])
    task_inputs = vec_i32(b, [0])
    task_outputs = vec_i32(b, [1])
    task_internals = vec_i32(b, [3])
    task_name = b.CreateString("task_sub_0_segment_0")
    empty_ops = vec_tab(b, TK.TaskStartOperatorsVector, [])
    empty_kv = vec_tab(b, TK.TaskStartKvCachesVector, [])
    empty_private = vec_tab(b, TK.TaskStartPrivateRknnRegionVector, [])
    empty_regs = vec_tab(b, TK.TaskStartRegAddrMapsVector, [])
    TK.TaskStart(b)
    TK.TaskAddId(b, 0)
    TK.TaskAddType(b, 0)
    TK.TaskAddPlanCoreId(b, 0)
    TK.TaskAddName(b, task_name)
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

    tensors = vec_tab(b, CG.ComputeGraphStartTensorsVector, [ti, to, tint, tbuf])
    tasks = vec_tab(b, CG.ComputeGraphStartTasksVector, [task])
    allocs = vec_tab(b, CG.ComputeGraphStartMemoryAllocationsVector, [alloc])
    cg_inputs = vec_i32(b, [0])
    cg_outputs = vec_i32(b, [1])
    CG.ComputeGraphStart(b)
    CG.ComputeGraphAddMode(b, 0)
    CG.ComputeGraphAddInputs(b, cg_inputs)
    CG.ComputeGraphAddOutputs(b, cg_outputs)
    CG.ComputeGraphAddTensors(b, tensors)
    CG.ComputeGraphAddTasks(b, tasks)
    CG.ComputeGraphAddMemoryAllocations(b, allocs)
    cg = CG.ComputeGraphEnd(b)
    cgs = vec_tab(b, SM.SubModelStartComputeGraphsVector, [cg])

    dims = vec_i32(b, g["input_shape"])
    SH.ShapeStart(b)
    SH.ShapeAddDims(b, dims)
    shape = SH.ShapeEnd(b)
    shapes = vec_tab(b, ISI.InputShapeInfoStartShapesVector, [shape])
    ISI.InputShapeInfoStart(b)
    ISI.InputShapeInfoAddShapes(b, shapes)
    isi = ISI.InputShapeInfoEnd(b)
    isis = vec_tab(b, SM.SubModelStartInputShapeInfosVector, [isi])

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


def mailbox_tail_ops(prog: bytes, code_runtime_sub: int, code_end: int) -> list:
    """Return memory ops whose base register is a6, decoded word-by-word.

    The emitter uses a6 as the mailbox pointer only in the epilogue; this scan is
    independent of the old trace coordinates and catches exactly the 0x10 shift bug:
    old layout produced sw 0x1c / sw 0x20 / lw 0x2c, correct layout must produce
    sw 0x0c / sw 0x10 / lw 0x1c (boot_params error_code/exit_status/flags).
    """
    import capstone
    md = capstone.Cs(capstone.CS_ARCH_RISCV, capstone.CS_MODE_RISCV32)
    md.detail = True
    out = []
    for pc in range(code_runtime_sub, code_end, 4):
        off = pc - code_runtime_sub
        ins = next(md.disasm(prog[off:off + 4], pc), None)
        if not ins or ins.size != 4 or ins.mnemonic not in ("lw", "sw", "ld", "sd"):
            continue
        if len(ins.operands) < 2 or ins.operands[-1].type != 3:
            continue
        mem = ins.operands[-1].mem
        if md.reg_name(mem.base) == "a6":
            out.append((ins.mnemonic, int(mem.disp), hex(pc), ins.bytes.hex()))
    return out


def build_command(trace: dict, code_file_sub: int, internal_size: int,
                  diagnose: bool = False, no_gate: bool = False,
                  scratch_offset: int = 0x3000) -> tuple[bytes, dict]:
    """Return (command image starting at NNRV, build record).

    Coordinate convention (C-42/C-73/C-79):
      * the runtime image_base is 16 bytes **before** the NNRV magic;
      * boot_params.entry is relative to NNRV;
      * exec_params is at image_base+0x70 == NNRV+0x60;
      * mailbox atomics are image_base+0x10 == NNRV, then +0x1c/+0x20/+0x2c.

    `code_file_sub` is the code offset relative to NNRV (the command image put on
    disk).  The emitter is built with the runtime-relative offset
    `code_runtime_sub = code_file_sub + IMAGE_PREFIX`.
    """
    code_runtime_sub = code_file_sub + IMAGE_PREFIX
    gate = not no_gate
    scratch_runtime_sub = (code_runtime_sub + scratch_offset) if diagnose else 0
    t = copy.deepcopy(trace)
    t["header"]["sub_base"] = 0              # verify image begins at runtime image_base
    t["header"]["exec_params_sub"] = EXEC_PARAMS_RUNTIME_SUB
    t["header"]["version"] = 2
    t["header"]["exec_type"] = 1

    asm1, _, _, _ = em.build(t, code_runtime_sub, gate=gate, vector=True,
                             emit_payload=False, scratch_sub=scratch_runtime_sub,
                             diagnose=diagnose, runtime_branch=True)
    prog1 = em.assemble(asm1, code_runtime_sub)
    payload_runtime_sub = align_up(code_runtime_sub + len(prog1), 8)
    asm, nwrites, payload_len, _ = em.build(
        t, code_runtime_sub, gate=gate, vector=True,
        payload_sub=payload_runtime_sub, scratch_sub=scratch_runtime_sub,
        diagnose=diagnose, runtime_branch=True)
    prog = em.assemble(asm, code_runtime_sub)
    tail_ops = mailbox_tail_ops(prog, code_runtime_sub, payload_runtime_sub)
    got = [(m, d) for m, d, _, _ in tail_ops[-3:]]
    if got != [("sw", 0x0C), ("sw", 0x10), ("lw", 0x1C)]:
        raise SystemExit("mailbox coordinate check failed: last a6 mem ops %r "
                         "(expected sw 0xc, sw 0x10, lw 0x1c)" % (tail_ops,))
    payload_file_sub = payload_runtime_sub - IMAGE_PREFIX
    if diagnose:
        scratch_file_sub = scratch_runtime_sub - IMAGE_PREFIX
        data_end = scratch_file_sub + 4 * em.SC_NWORDS_TOTAL
    else:
        scratch_file_sub = None
        data_end = code_file_sub + len(prog)
    command_size = align_up(data_end, ALIGN_DEFAULT)
    image = bytearray(command_size)

    # Command image on disk starts at NNRV.  boot_params.h version 2 layout.
    struct.pack_into("<I", image, 0x00, NNRV_MAGIC)
    struct.pack_into("<I", image, 0x04, 2)                  # version
    struct.pack_into("<I", image, 0x08, code_file_sub)      # entry, relative to NNRV
    struct.pack_into("<I", image, 0x14, 1)                  # exec_type = MODEL
    struct.pack_into("<I", image, 0x18, EXEC_PARAMS_SUB)    # NNRV-relative
    # exec_params_model.h: one input, one output, all runtime addresses zero.
    struct.pack_into("<I", image, EXEC_PARAMS_SUB + 0x00, DMXE_MAGIC)
    struct.pack_into("<I", image, EXEC_PARAMS_SUB + 0x80, 1)
    struct.pack_into("<I", image, EXEC_PARAMS_SUB + 0x84, 1)
    image[code_file_sub:code_file_sub + len(prog)] = prog

    # The verifier emulates at runtime image_base, so prepend the 16-byte implicit
    # prefix that the runtime places before NNRV (see C-79).
    runtime_image = bytearray(IMAGE_PREFIX + len(image))
    runtime_image[IMAGE_PREFIX:] = image
    info = {}
    problems = em.verify(
        prog, bytes(runtime_image), t, code_runtime_sub,
        code_end=payload_runtime_sub, expect_tail=payload_runtime_sub - 4,
        expect_extra=[(0xFFF00060, 1)] if (diagnose or no_gate) else None,
        info=info)
    if problems:
        raise SystemExit("program self-check failed:\n  " + "\n  ".join(problems))
    rec = {
        "code_file_sub": code_file_sub,
        "entry_nnrv_relative": code_file_sub,
        "code_runtime_sub": code_runtime_sub,
        "exec_params_runtime_sub": EXEC_PARAMS_RUNTIME_SUB,
        "mailbox_runtime_sub": MAILBOX_RUNTIME_SUB,
        "program_bytes": len(prog),
        "image_prefix_bytes": IMAGE_PREFIX,
        "mailbox_tail_ops": [
            {"mnemonic": m, "disp": d, "pc": pc, "bytes": b}
            for m, d, pc, b in tail_ops[-3:]
        ],
        "boot_params_fields_reached": {
            "error_code": "NNRV+0x0c (mailbox a6+0x0c)",
            "exit_status": "NNRV+0x10 (mailbox a6+0x10)",
            "flags": "NNRV+0x1c (mailbox a6+0x1c)",
        },
        "payload_file_sub": payload_file_sub,
        "payload_runtime_sub": payload_runtime_sub,
        "payload_bytes": payload_len,
        "scratch_file_sub": scratch_file_sub,
        "scratch_runtime_sub": scratch_runtime_sub if diagnose else None,
        "mode": ("diagnostic (unconditional report)" if diagnose
                 else "normal numeric"),
        "command_size": command_size,
        "device_writes": nwrites,
        "self_check": "pass",
        "self_check_exit": info,
    }
    return bytes(image), rec

def make_container(header_fbs: bytes, sub_fbs: bytes, command: bytes,
                   header_fbs_size: int = HEADER_FBS_SIZE,
                   sub_fbs_size: int = SUBMODEL_FBS_SIZE) -> tuple[bytes, dict]:
    if len(header_fbs) > header_fbs_size:
        raise SystemExit("header FBS %d > reserved %d" % (len(header_fbs), header_fbs_size))
    if len(sub_fbs) > sub_fbs_size:
        raise SystemExit("submodel FBS %d > reserved %d" % (len(sub_fbs), sub_fbs_size))
    header_fbs = header_fbs + b"\0" * (header_fbs_size - len(header_fbs))
    sub_fbs = sub_fbs + b"\0" * (sub_fbs_size - len(sub_fbs))

    desc_off = PREFIX_SIZE + header_fbs_size + HEADER_PAD
    sub_fbs_off = desc_off + SUB_DESC_SIZE
    network_off = sub_fbs_off + sub_fbs_size + SUBMODEL_PAD
    data = bytearray(network_off + len(command))
    data[0:4] = MAGIC.encode()
    struct.pack_into("<Q", data, 0x38, header_fbs_size)
    struct.pack_into("<Q", data, 0x40, network_off)
    struct.pack_into("<Q", data, 0x48, HEADER_PAD)
    data[PREFIX_SIZE:PREFIX_SIZE + len(header_fbs)] = header_fbs

    data[desc_off:desc_off + 8] = SUB_MAGIC
    struct.pack_into("<Q", data, desc_off + 0x08, sub_fbs_size)
    struct.pack_into("<Q", data, desc_off + 0x10, len(command))
    struct.pack_into("<Q", data, desc_off + 0x18, SUBMODEL_PAD)
    data[sub_fbs_off:sub_fbs_off + len(sub_fbs)] = sub_fbs
    data[network_off:network_off + len(command)] = command
    return bytes(data), {"header_fbs_size": header_fbs_size,
                         "submodel_fbs_size": sub_fbs_size,
                         "descriptor_offset": desc_off,
                         "submodel_fbs_offset": sub_fbs_off,
                         "network_offset": network_off}


def dump_header(h) -> dict:
    hd = h.HardwareDescription()
    return {
        "version": h.Version(), "submodel_number": h.SubmodelNumber(),
        "default_shape_id": h.DefaultShapeId(), "framework_layout": h.FrameworkLayout(),
        "inference_mode": h.InferenceMode(), "description": h.Description(),
        "hardware": {"target": hd.TargetPlatform(), "vrv": hd.VrvNumber(),
                     "npu": hd.NpuCoreNumber()} if hd else None,
        "io_configs": [{
            "shape_id": h.IoConfigs(i).ShapeId(),
            "inputs": [dump_tensor(h.IoConfigs(i).Inputs(j))
                       for j in range(h.IoConfigs(i).InputsLength())],
            "outputs": [dump_tensor(h.IoConfigs(i).Outputs(j))
                        for j in range(h.IoConfigs(i).OutputsLength())],
        } for i in range(h.IoConfigsLength())],
    }


def dump_tensor(t) -> dict:
    return {
        "name": t.Name(), "connect": t.ConnectTensorName(), "type": t.Type(),
        "layout": t.Layout(), "shape": t.ShapeAsNumpy().tolist(),
        "orig": t.OrigShapeAsNumpy().tolist(), "stride": t.StrideAsNumpy().tolist(),
        "plan_offset": t.PlanOffset(), "plan_size": t.PlanSize(),
        "plan_core": t.PlanCoreId(), "qtype": t.Qtype(), "qmethod": t.Qmethod(),
        "scale": t.ScaleAsNumpy().tolist(), "zp": t.ZeroPointAsNumpy().tolist(),
        "max": t.MaxAsNumpy().tolist(), "min": t.MinAsNumpy().tolist(),
        "category": t.Category(), "surf_align": t.SurfAlignSize(),
        "stride_align": t.StrideAlignSize(), "memtype": t.MemoryType(),
    }


def dump_submodel(s) -> dict:
    cgs = []
    for i in range(s.ComputeGraphsLength()):
        cg = s.ComputeGraphs(i)
        tasks = []
        for j in range(cg.TasksLength()):
            t = cg.Tasks(j)
            mi = t.MemoryInfo()
            tasks.append({
                "id": t.Id(), "type": t.Type(), "plan_core": t.PlanCoreId(),
                "name": t.Name(), "inputs": t.InputsAsNumpy().tolist(),
                "outputs": t.OutputsAsNumpy().tolist(),
                "internals": t.InternalsAsNumpy().tolist(),
                "commands": [(t.Commands(k).Offset(), t.Commands(k).Size())
                             for k in range(t.CommandsLength())],
                "weights": [(t.Weights(k).Offset(), t.Weights(k).Size())
                            for k in range(t.WeightsLength())],
                "memory_info": {"cmd_ofs": mi.CmdOfs(), "cmd_size": mi.CmdSize(),
                                "inputs": mi.InputsSizeAsNumpy().tolist(),
                                "outputs": mi.OutputsSizeAsNumpy().tolist(),
                                "internal": mi.InternalSize(),
                                "kv": mi.KvcacheSize(), "nbuf": mi.NbufSize(),
                                "weight": mi.WeightSize()},
            })
        allocs = [{"cmd": cg.MemoryAllocations(k).CommandSize(),
                   "internal": cg.MemoryAllocations(k).InternalSize(),
                   "weight": cg.MemoryAllocations(k).WeightSize(),
                   "kv": cg.MemoryAllocations(k).KvcacheSize(),
                   "total": cg.MemoryAllocations(k).TotalSize(),
                   "core": cg.MemoryAllocations(k).CoreIndex()}
                  for k in range(cg.MemoryAllocationsLength())]
        cgs.append({"mode": cg.Mode(), "inputs": cg.InputsAsNumpy().tolist(),
                    "outputs": cg.OutputsAsNumpy().tolist(),
                    "tensors": [dump_tensor(cg.Tensors(k)) for k in range(cg.TensorsLength())],
                    "tasks": tasks, "allocs": allocs})
    return {
        "vrv_id": s.VrvId(), "npu_per_vrv": s.NpuNumberPerVrv(),
        "inference_mode": s.InferenceMode(), "command_size": s.CommandSize(),
        "internal_size": s.InternalSize(), "weight_size": s.WeightSize(),
        "kvcache_size": s.KvcacheSize(), "compute_graphs": cgs,
        "input_shape_infos": [[s.InputShapeInfos(i).Shapes(j).DimsAsNumpy().tolist()
                               for j in range(s.InputShapeInfos(i).ShapesLength())]
                              for i in range(s.InputShapeInfosLength())],
    }


def normalize_header_allocations(d: dict) -> dict:
    """Normalize output-plan capacity (the logical shape is compared exactly)."""
    d = copy.deepcopy(d)
    for io in d.get("io_configs", []):
        for t in io.get("inputs", []):
            t["plan_size"] = "__INPUT_PLAN__"
        for t in io.get("outputs", []):
            t["plan_size"] = "__OUTPUT_PLAN__"
    return d


def normalize_command_sizes(d: dict) -> dict:
    """Fields that are allocation/capacity choices, not configuration semantics."""
    d = copy.deepcopy(d)
    for cg in d["compute_graphs"]:
        for t in cg["tasks"]:
            t["commands"] = [(o, "__CMD__") for o, _ in t["commands"]]
            t["memory_info"]["cmd_size"] = "__CMD__"
            t["memory_info"]["internal"] = "__INTERNAL__"
            t["memory_info"]["inputs"] = ["__INPUT_PLAN__"] * len(
                t["memory_info"].get("inputs", []))
            t["memory_info"]["outputs"] = ["__OUTPUT_PLAN__"] * len(
                t["memory_info"].get("outputs", []))
        for a in cg["allocs"]:
            a["cmd"] = "__CMD__"
            a["internal"] = "__INTERNAL__"
            a["total"] = "__TOTAL__"
        for t in cg["tensors"]:
            if t.get("category") == 7:
                t["plan_size"] = "__INTERNAL__"
            elif t.get("category") in (1, 3):
                t["plan_size"] = "__INPUT_PLAN__"
            elif t.get("category") == 2:
                t["plan_size"] = "__OUTPUT_PLAN__"
    d["command_size"] = "__CMD__"
    d["internal_size"] = "__INTERNAL__"
    return d


def top_layout_parse(data: bytes) -> dict:
    if data[:4] != b"RKNX":
        raise SystemExit("container magic missing")
    header_size = struct.unpack_from("<Q", data, 0x38)[0]
    network_off = struct.unpack_from("<Q", data, 0x40)[0]
    header_pad = struct.unpack_from("<Q", data, 0x48)[0]
    desc_off = PREFIX_SIZE + header_size + header_pad
    if data[desc_off:desc_off + 8] != SUB_MAGIC:
        raise SystemExit("RKNX_SUB missing at 0x%x" % desc_off)
    sub_fbs_size = struct.unpack_from("<Q", data, desc_off + 0x08)[0]
    const_size = struct.unpack_from("<Q", data, desc_off + 0x10)[0]
    sub_pad = struct.unpack_from("<Q", data, desc_off + 0x18)[0]
    sub_fbs_off = desc_off + SUB_DESC_SIZE
    if sub_fbs_off + sub_fbs_size + sub_pad != network_off:
        raise SystemExit("layout size mismatch: fbs end != network offset")
    if network_off + const_size != len(data):
        raise SystemExit("network offset + command size != file size")
    return {"header_size": header_size, "network_offset": network_off,
            "header_pad": header_pad, "descriptor_offset": desc_off,
            "sub_fbs_size": sub_fbs_size, "command_size": const_size,
            "sub_pad": sub_pad, "sub_fbs_offset": sub_fbs_off}


def effective_mailbox_check(container: bytes, layout: dict) -> dict:
    """Resolve a6 from the FINAL container bytes and reject a +0x10 layout shift.

    The old failed container was internally self-consistent under an assumed code
    base, but the runtime put its code 0x10 higher (NNRV follows the 16-byte image
    prefix).  This check deliberately derives the actual runtime PC from the final
    boot entry and the actual NNRV file offset, then evaluates the a6 anchor there.
    """
    import capstone
    nnrv_file = layout["network_offset"]
    command_size = layout["command_size"]
    image_base_file = nnrv_file - IMAGE_PREFIX
    if image_base_file < 0:
        raise SystemExit("no room for the 16-byte image prefix before NNRV")
    if container[nnrv_file:nnrv_file + 4] != b"NNRV":
        raise SystemExit("effective-mailbox check: NNRV not at network offset")
    entry = struct.unpack_from("<I", container, nnrv_file + 0x08)[0]
    code_file = nnrv_file + entry
    code_runtime = IMAGE_PREFIX + entry
    if code_file < nnrv_file or code_file >= nnrv_file + command_size:
        raise SystemExit("effective-mailbox check: entry outside command image")
    prog = container[code_file:nnrv_file + command_size]
    end = code_runtime + len(prog)
    anchor = em.find_pcrel_anchor(prog, code_runtime, end, "a6")
    if not anchor:
        # A payload word can share the `auipc a6,0` encoding, so a large image may hold several
        # matches and the uniqueness rule above gives up.  The mailbox anchor is defined by the
        # PROLOGUE -- `auipc a5,0` then `auipc a6,0` -- so certify that pair explicitly (C-623).
        import capstone as _cs
        _md = _cs.Cs(_cs.CS_ARCH_RISCV, _cs.CS_MODE_RISCV32)
        _first = next(_md.disasm(prog[0:4], code_runtime), None)
        _second = next(_md.disasm(prog[4:8], code_runtime + 4), None)
        if (_first is not None and _second is not None
                and _first.mnemonic == "auipc" and _md.reg_name(_first.operands[0].reg) == "a5"
                and _first.operands[1].imm == 0
                and _second.mnemonic == "auipc" and _md.reg_name(_second.operands[0].reg) == "a6"
                and _second.operands[1].imm == 0):
            anchor = code_runtime + 4
    if not anchor:
        raise SystemExit("effective-mailbox check: no unique `auipc a6,0` anchor")
    md = capstone.Cs(capstone.CS_ARCH_RISCV, capstone.CS_MODE_RISCV32)
    md.detail = True
    off = anchor - code_runtime
    seq = []
    for k in range(4):
        ins = next(md.disasm(prog[off + 4 * k:off + 4 * k + 4],
                             anchor + 4 * k), None)
        if not ins or ins.size != 4:
            raise SystemExit("effective-mailbox check: cannot decode anchor sequence")
        seq.append(ins)
    if seq[0].mnemonic != "auipc" or md.reg_name(seq[0].operands[0].reg) != "a6"             or seq[0].operands[1].imm != 0:
        raise SystemExit("effective-mailbox check: first instruction is not auipc a6,0")
    if seq[1].mnemonic != "lui":
        raise SystemExit("effective-mailbox check: expected lui after anchor")
    if seq[2].mnemonic not in ("addi", "addiw"):
        raise SystemExit("effective-mailbox check: expected addi after lui")
    if seq[3].mnemonic != "add":
        raise SystemExit("effective-mailbox check: expected add a6,a6,t0")
    hi_reg = md.reg_name(seq[1].operands[0].reg)
    t_reg = md.reg_name(seq[2].operands[0].reg)
    if md.reg_name(seq[2].operands[1].reg) != hi_reg:
        raise SystemExit("effective-mailbox check: addi does not consume lui result")
    if not (md.reg_name(seq[3].operands[0].reg) == "a6"
            and md.reg_name(seq[3].operands[1].reg) == "a6"
            and md.reg_name(seq[3].operands[2].reg) == t_reg):
        raise SystemExit("effective-mailbox check: add is not a6=a6+t0")
    delta = ((seq[1].operands[1].imm << 12) + seq[2].operands[2].imm) & 0xFFFFFFFF
    a6 = (anchor + delta) & 0xFFFFFFFF
    if a6 != IMAGE_PREFIX:
        raise SystemExit(
            "effective-mailbox check failed: a6=0x%x, expected image_base+0x%x "
            "(NNRV); old-layout +0x10 shift detected" % (a6, IMAGE_PREFIX))
    fields = {
        "image_base_file": image_base_file,
        "nnrv_file": nnrv_file,
        "error_code": image_base_file + a6 + 0x0C,
        "exit_status": image_base_file + a6 + 0x10,
        "flags": image_base_file + a6 + 0x1C,
    }
    if fields["flags"] >= len(container):
        raise SystemExit("effective-mailbox check: resolved flags address outside container")
    return {
        "entry_nnrv_relative": entry,
        "code_file": code_file,
        "code_runtime": code_runtime,
        "anchor_runtime_pc": anchor,
        "delta": delta,
        "a6_runtime_value": a6,
        "fields": fields,
        "sequence": [{"mnemonic": x.mnemonic, "op_str": x.op_str,
                      "bytes": x.bytes.hex()} for x in seq],
    }


def parse_weight(path: Path) -> dict:
    data = path.read_bytes()
    if data[:6] != b"RKNX-W":
        raise SystemExit("weight file magic is not RKNX-W")
    payload_len = struct.unpack_from("<Q", data, 0x10)[0]
    if len(data) < WEIGHT_HEADER_SIZE:
        raise SystemExit("weight file shorter than header")
    if payload_len + WEIGHT_HEADER_SIZE != len(data):
        raise SystemExit("weight payload length field does not match file size")
    return {"path": str(path), "bytes": len(data), "payload_len": payload_len,
            "payload_offset": WEIGHT_HEADER_SIZE, "sha256": sha(data)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", required=True)
    ap.add_argument("--weight", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--json", required=True)
    ap.add_argument("--ih", type=int, required=True)
    ap.add_argument("--iw", type=int, required=True)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--s", type=int, default=1)
    ap.add_argument("--p", type=int, default=1)
    ap.add_argument("--ic", type=int, default=8)
    ap.add_argument("--oc", type=int, default=16)
    ap.add_argument("--quantize", choices=("none", "w8a8"), default="none")
    ap.add_argument("--in-scale", type=float, default=0.0)
    ap.add_argument("--in-zp", type=int, default=0)
    ap.add_argument("--out-scale", type=float, default=0.0)
    ap.add_argument("--out-zp", type=int, default=0)
    ap.add_argument("--in-max", type=float, default=None)
    ap.add_argument("--in-min", type=float, default=None)
    ap.add_argument("--out-max", type=float, default=None)
    ap.add_argument("--out-min", type=float, default=None)
    ap.add_argument("--allow-experimental-w8a8", action="store_true",
                    help="required for the restricted w8a8 carrier (vendor-shell family only)")
    ap.add_argument("--code-sub", type=lambda s: int(s, 0), default=CODE_SUB_DEFAULT)
    ap.add_argument("--internal-size", type=lambda s: int(s, 0), default=0,
                    help="0 = conservative size derived from the trace's internal addends")
    ap.add_argument("--allow-experimental-oc", action="store_true",
                    help="required for oc=8/32 until the hold-out device/plan gates pass")
    ap.add_argument("--allow-experimental-ksp", action="store_true",
                    help="required for k/s/p other than the default 3/1/1")
    ap.add_argument("--diagnose", action="store_true",
                    help="bounded poll + 28-word scratch dump + unconditional report "
                         "(NOT a numeric run)")
    ap.add_argument("--no-gate", action="store_true",
                    help="diagnostic only: report completion without waiting on 0x2c bit0")
    ap.add_argument("--scratch-offset", type=lambda s: int(s, 0), default=0x3000,
                    help="diagnostic scratch offset relative to code runtime pc")
    ap.add_argument("--compare-trace", default=None)
    ap.add_argument("--reference-model", default=None)
    a = ap.parse_args()

    trace = json.load(open(a.trace))
    if a.oc not in (16,) and not a.allow_experimental_oc:
        raise SystemExit("oc=%d is experimental; pass --allow-experimental-oc" % a.oc)
    if (a.k, a.s, a.p) != (3, 1, 1) and not a.allow_experimental_ksp:
        raise SystemExit("k/s/p=%s is experimental; pass --allow-experimental-ksp"
                         % ((a.k, a.s, a.p),))
    if a.oc != 16 and (a.k, a.s, a.p) != (3, 1, 1):
        raise SystemExit("oc=%d with k/s/p=%s is not yet validated"
                         % (a.oc, (a.k, a.s, a.p)))
    if a.quantize == "w8a8":
        if not a.allow_experimental_w8a8:
            raise SystemExit("w8a8 carrier is experimental; pass --allow-experimental-w8a8")
        if not (a.in_scale > 0 and a.out_scale > 0):
            raise SystemExit("w8a8 requires positive --in-scale/--out-scale")
    g = geometry_metadata(a.ih, a.iw, a.ic, a.oc, a.k, a.s, a.p,
                          a.quantize, a.in_scale, a.in_zp, a.out_scale, a.out_zp,
                          a.in_max, a.in_min, a.out_max, a.out_min)
    weight = parse_weight(Path(a.weight))

    if a.internal_size:
        internal_size = a.internal_size
    else:
        adds = [x.get("src", {}).get("addend", 0) for x in trace.get("trace", [])
                if x.get("kind") == "w" and x.get("src", {}).get("slot") == "internal_addr"]
        internal_size = align_up(max([0x8000] + [int(x) + 0x8000 for x in adds]), 0x1000)
    command, code_rec = build_command(
        trace, a.code_sub, internal_size, diagnose=a.diagnose,
        no_gate=a.no_gate, scratch_offset=a.scratch_offset)
    command_size = len(command)
    header_fbs = build_header(g)
    sub_fbs = build_submodel(g, command_size, internal_size, weight["bytes"])
    header_fbs_size = 0x380 if a.quantize == "w8a8" else HEADER_FBS_SIZE
    sub_fbs_size = 0x680 if a.quantize == "w8a8" else SUBMODEL_FBS_SIZE
    container, layout = make_container(header_fbs, sub_fbs, command,
                                       header_fbs_size=header_fbs_size,
                                       sub_fbs_size=sub_fbs_size)

    # ---- structural re-parse and redundancy checks ----
    parsed = top_layout_parse(container)
    if parsed["header_size"] < 0xc:
        raise SystemExit("header size implausible")
    header = H.Header.GetRootAs(container, PREFIX_SIZE)
    sub = SM.SubModel.GetRootAs(container, parsed["sub_fbs_offset"])
    hdump = dump_header(header)
    sdump = dump_submodel(sub)
    boot_file = parsed["network_offset"]
    boot = container[boot_file:boot_file + command_size]
    if boot[:4] != b"NNRV":
        raise SystemExit("command image does not start with NNRV")
    if parsed["sub_pad"] != IMAGE_PREFIX:
        raise SystemExit("submodel padding must be the 0x10 image-base prefix")
    image_base_file = boot_file - IMAGE_PREFIX
    if image_base_file < 0 or any(container[image_base_file:boot_file]):
        raise SystemExit("the 16 bytes before NNRV are not the expected zero image prefix")
    boot_words = struct.unpack_from("<8I", boot, 0)
    if (boot_words[1], boot_words[2], boot_words[5], boot_words[6]) != (
            2, code_rec["entry_nnrv_relative"], 1, EXEC_PARAMS_SUB):
        raise SystemExit("boot header fields mismatch: %r" % (boot_words,))
    if struct.unpack_from("<I", boot, EXEC_PARAMS_SUB)[0] != DMXE_MAGIC:
        raise SystemExit("exec_params magic missing")
    if code_rec["code_runtime_sub"] != a.code_sub + IMAGE_PREFIX:
        raise SystemExit("code file/runtime coordinates are inconsistent")
    effective_mailbox = effective_mailbox_check(container, parsed)
    boot_field_offsets = effective_mailbox["fields"]
    if code_rec["code_file_sub"] != effective_mailbox["entry_nnrv_relative"]:
        raise SystemExit("build record entry differs from final boot entry")
    if code_rec["code_runtime_sub"] != effective_mailbox["code_runtime"]:
        raise SystemExit("build record runtime code pc differs from final boot entry")
    if header.SubmodelNumber() != 1 or parsed["command_size"] != command_size:
        raise SystemExit("top-level/submodel count or command size mismatch")
    if sub.CommandSize() != command_size:
        raise SystemExit("SubModel.CommandSize mismatch")
    cg = sub.ComputeGraphs(0)
    task = cg.Tasks(0)
    if task.CommandsLength() != 1 or task.Commands(0).Size() != command_size:
        raise SystemExit("Task command region size mismatch")
    if task.MemoryInfo().CmdSize() != command_size:
        raise SystemExit("Task MemoryInfo command size mismatch")
    if cg.MemoryAllocations(0).CommandSize() != command_size:
        raise SystemExit("MemoryAllocation command size mismatch")
    if cg.MemoryAllocations(0).TotalSize() != command_size + internal_size + weight["bytes"]:
        raise SystemExit("MemoryAllocation total size mismatch")
    # compare the embedded program bytes to a fresh deterministic assembly
    t = copy.deepcopy(trace)
    t["header"]["sub_base"] = 0
    t["header"]["exec_params_sub"] = EXEC_PARAMS_RUNTIME_SUB
    asm, _, _, _ = em.build(
        t, code_rec["code_runtime_sub"], gate=not a.no_gate, vector=True,
        payload_sub=code_rec["payload_runtime_sub"],
        scratch_sub=code_rec["scratch_runtime_sub"] or 0,
        diagnose=a.diagnose, runtime_branch=True)
    prog = em.assemble(asm, code_rec["code_runtime_sub"])
    embedded = boot[code_rec["code_file_sub"]:
                    code_rec["code_file_sub"] + len(prog)]
    if embedded != prog:
        raise SystemExit("embedded program bytes differ from a fresh assembly")

    # ---- trace comparison, if requested ----
    cmp = None
    if a.compare_trace:
        ref = json.load(open(a.compare_trace))
        diffs = cr.compare_plans(trace, ref)
        cmp = {"path": os.path.abspath(a.compare_trace),
               "differences": len(diffs), "first": diffs[:10],
               "reference_sha256": sha(open(a.compare_trace, "rb").read())}
        if diffs:
            raise SystemExit("full-plan comparison failed: %d difference(s)" % len(diffs))

    # ---- optional metadata comparison with a same-geometry reference model ----
    meta_cmp = None
    if a.reference_model:
        ref_data = open(a.reference_model, "rb").read()
        ref_layout = top_layout_parse(ref_data)
        ref_h = H.Header.GetRootAs(ref_data, PREFIX_SIZE)
        ref_s = SM.SubModel.GetRootAs(ref_data, ref_layout["sub_fbs_offset"])
        ref_hd = dump_header(ref_h)
        # Compiler/toolkit strings are intentionally not compared.
        ref_hd.pop("compiler_version", None)
        hdump.pop("compiler_version", None)
        ref_hd.pop("toolkit_version", None)
        hdump.pop("toolkit_version", None)
        ref_sd = dump_submodel(ref_s)
        meta_cmp = {
            "reference_model": os.path.abspath(a.reference_model),
            "header_match": (normalize_header_allocations(ref_hd)
                             == normalize_header_allocations(hdump)),
            "submodel_match_except_command_sizes":
                normalize_command_sizes(ref_sd) == normalize_command_sizes(sdump),
        }
        if a.reference_model and not (meta_cmp["header_match"]
                                      and meta_cmp["submodel_match_except_command_sizes"]):
            raise SystemExit("metadata does not match the reference model")

    record = {
        "tool": "rk1828_min_container.py",
        "geometry": {"ih": a.ih, "iw": a.iw, "ic": a.ic, "oc": a.oc, **g},
        "trace": {"path": os.path.abspath(a.trace), "sha256": sha(open(a.trace, "rb").read()),
                  "writes": len(cr.flatten(trace))},
        "weight": weight,
        "code": code_rec,
        "layout": layout,
        "boot_field_file_offsets": boot_field_offsets,
        "effective_mailbox": effective_mailbox,
        "container": {"path": os.path.abspath(a.out), "bytes": len(container),
                      "sha256": sha(container)},
        "header": hdump,
        "submodel": sdump,
        "checks": {
            "layout_reparse": "pass",
            "boot_header": "pass",
            "redundant_sizes": "pass",
            "embedded_program_reexample": "pass",
            "trace_compare": cmp,
            "reference_metadata": meta_cmp,
        },
    }
    Path(a.out).write_bytes(container)
    Path(a.json).write_text(json.dumps(record, indent=1, ensure_ascii=False, default=json_default) + "\n")
    print(json.dumps({
        "out": os.path.abspath(a.out), "bytes": len(container),
        "sha256": record["container"]["sha256"],
        "command_size": command_size, "program_bytes": code_rec["program_bytes"],
        "device_writes": code_rec["device_writes"],
        "network_offset": layout["network_offset"],
        "trace_compare": cmp and cmp["differences"],
        "metadata_match": meta_cmp,
    }, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
