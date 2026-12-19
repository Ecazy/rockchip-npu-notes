#!/usr/bin/env python3
"""Build a two-Task, two-Core, fully self-synthesized own-control model.

Offline only.  The Header / SubModel flatbuffers are serialized from geometry plus our
own assembly; no vendor model, vendor command image or vendor compiler output is read.
The command image holds one own RV32 block per Core (Core-major concatenation); the
weight file holds one own packed weight block per Core.  That is the verified C-200 /
C-212 layout: per-Task local I/O index domain, global internal tensors, one allocation
per Core.

Self-checks run before anything is written:
  1. assembler symbols put the program exactly at CODE and below SCRATCH;
  2. every non-zero command byte is an own boot/exec header field or an own program byte;
  3. the written container is re-parsed and the two-Task structure is asserted;
  4. the effective mailbox anchor resolves to image_base independently per Core.

Usage:
  python3 tools/rk1828_build_dual_own.py \
      --assembly0 a0.S --assembly1 a1.S --weight0 w.weight --weight1 w.weight \
      --out-dir /tmp/out [--reference-model dual-local.rknn]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rk1828_min_container as mc  # noqa: E402  (also seeds the rknn.fbs import path)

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

from rk1828_roundtrip import CODE, SCRATCH, assemble  # noqa: E402

HEADER_FBS_SIZE = 2048
SUBMODEL_FBS_SIZE = 4096

BOOT_FIELDS = [(0x00, 4), (0x04, 4), (0x08, 4), (0x14, 4), (0x18, 4),
               (0x60, 4), (0xe0, 4), (0xe4, 4)]


def pin(path) -> dict:
    data = Path(path).read_bytes()
    return {"path": str(Path(path).resolve()), "bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest()}


def core_tensor(b, *, name, conn, g, category, plan_core, override=None):
    inp = category == 1
    override = override or {}
    return mc.mk_tensor(
        b, name=name, conn=conn, type_=g["tensor_type"],
        layout=64 if inp else 2,
        shape=override.get("shape", g["input_shape"] if inp else g["output_shape"]),
        orig=override.get("orig", g["input_orig"] if inp else g["output_orig"]),
        stride=override.get("stride", g["input_stride"] if inp else g["output_stride"]),
        plan_size=override.get("plan_size", g["input_bytes"] if inp else g["output_bytes"]),
        qtype=g["qtype"], qmethod=g["qmethod"],
        scale=g["scale_in"] if inp else g["scale_out"],
        zp=g["zp_in"] if inp else g["zp_out"],
        qmax=g["max_in"] if inp else g["max_out"],
        qmin=g["min_in"] if inp else g["min_out"],
        category=category, plan_core=plan_core,
        surf_align=g["surf_align_in"] if inp else g["surf_align_out"])


def internal_tensor(b, name, size, plan_core):
    return mc.mk_tensor(b, name=name, conn="", type_=0, layout=0,
                        plan_size=size, qtype="", category=7, plan_core=plan_core)


def build_header(g, outputs=None) -> bytes:
    outputs = outputs or [None, None]
    b = flatbuffers.Builder(8192)
    ins = mc.vec_tab(b, IOC.InputOutputConfigStartInputsVector,
                     [core_tensor(b, name="input0", conn="input0", g=g, category=1, plan_core=0),
                      core_tensor(b, name="input1", conn="input1", g=g, category=1, plan_core=1)])
    outs = mc.vec_tab(b, IOC.InputOutputConfigStartOutputsVector,
                      [core_tensor(b, name="output0", conn="output0", g=g, category=2,
                                   plan_core=0, override=outputs[0]),
                       core_tensor(b, name="output1", conn="output1", g=g, category=2,
                                   plan_core=1, override=outputs[1])])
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
    HD.HardwareDescriptionAddNpuCoreNumber(b, 2)
    hd = HD.HardwareDescriptionEnd(b)

    desc = b.CreateString("RKNX model")
    compiler = b.CreateString("(compiler version: self-built rk1828_build_dual_own.py)")
    toolkit = b.CreateString("rk1828 self-built two-task container")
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


def build_submodel(g, per_core_command: int, internal_size: int, weight_block: int,
                  outputs=None) -> bytes:
    outputs = outputs or [None, None]
    b = flatbuffers.Builder(65536)
    t_in0 = core_tensor(b, name="input0", conn="input0", g=g, category=1, plan_core=0)
    t_out0 = core_tensor(b, name="output0", conn="output0", g=g, category=2,
                         plan_core=0, override=outputs[0])
    t_int0 = internal_tensor(b, "task_sub_0_internal", internal_size, 0)
    t_in1 = core_tensor(b, name="input1", conn="input1", g=g, category=1, plan_core=1)
    t_out1 = core_tensor(b, name="output1", conn="output1", g=g, category=2,
                         plan_core=1, override=outputs[1])
    t_int1 = internal_tensor(b, "task_sub_1_internal", internal_size, 1)

    tasks = []
    for core, internals in ((0, 2), (1, 5)):
        insz = mc.vec_u64(b, [g["input_bytes"]])
        outsz = mc.vec_u64(b, [(outputs[core] or {}).get("plan_size", g["output_bytes"])])
        MI.MemoryInfoStart(b)
        MI.MemoryInfoAddCmdOfs(b, 0)
        MI.MemoryInfoAddCmdSize(b, per_core_command)
        MI.MemoryInfoAddInputsSize(b, insz)
        MI.MemoryInfoAddOutputsSize(b, outsz)
        MI.MemoryInfoAddInternalSize(b, internal_size)
        MI.MemoryInfoAddKvcacheSize(b, 0)
        MI.MemoryInfoAddNbufSize(b, 0)
        MI.MemoryInfoAddWeightSize(b, weight_block)
        meminfo = MI.MemoryInfoEnd(b)

        MR.MemoryRegionStart(b)
        MR.MemoryRegionAddOffset(b, 0)
        MR.MemoryRegionAddSize(b, per_core_command)
        cmd_region = MR.MemoryRegionEnd(b)
        MR.MemoryRegionStart(b)
        MR.MemoryRegionAddOffset(b, mc.WEIGHT_HEADER_SIZE)
        MR.MemoryRegionAddSize(b, weight_block - mc.WEIGHT_HEADER_SIZE)
        weight_region = MR.MemoryRegionEnd(b)

        commands = mc.vec_tab(b, TK.TaskStartCommandsVector, [cmd_region])
        weights = mc.vec_tab(b, TK.TaskStartWeightsVector, [weight_region])
        name = b.CreateString("task_sub_%d_segment_0" % core)
        empty_ops = mc.vec_tab(b, TK.TaskStartOperatorsVector, [])
        empty_kv = mc.vec_tab(b, TK.TaskStartKvCachesVector, [])
        empty_private = mc.vec_tab(b, TK.TaskStartPrivateRknnRegionVector, [])
        empty_regs = mc.vec_tab(b, TK.TaskStartRegAddrMapsVector, [])
        task_inputs = mc.vec_i32(b, [0])
        task_outputs = mc.vec_i32(b, [1])
        task_internals = mc.vec_i32(b, [internals])
        TK.TaskStart(b)
        TK.TaskAddId(b, 0)
        TK.TaskAddType(b, 0)
        TK.TaskAddPlanCoreId(b, core)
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

    allocs = []
    for core in (0, 1):
        MA.MemoryAllocationStart(b)
        MA.MemoryAllocationAddCommandSize(b, per_core_command)
        MA.MemoryAllocationAddInternalSize(b, internal_size)
        MA.MemoryAllocationAddWeightSize(b, weight_block)
        MA.MemoryAllocationAddKvcacheSize(b, 0)
        MA.MemoryAllocationAddTotalSize(b, per_core_command + internal_size + weight_block)
        MA.MemoryAllocationAddCoreIndex(b, core)
        allocs.append(MA.MemoryAllocationEnd(b))

    tensors = mc.vec_tab(b, CG.ComputeGraphStartTensorsVector,
                         [t_in0, t_out0, t_int0, t_in1, t_out1, t_int1])
    task_vec = mc.vec_tab(b, CG.ComputeGraphStartTasksVector, tasks)
    alloc_vec = mc.vec_tab(b, CG.ComputeGraphStartMemoryAllocationsVector, allocs)
    cg_inputs = mc.vec_i32(b, [0, 3])
    cg_outputs = mc.vec_i32(b, [1, 4])
    CG.ComputeGraphStart(b)
    CG.ComputeGraphAddMode(b, 0)
    CG.ComputeGraphAddInputs(b, cg_inputs)
    CG.ComputeGraphAddOutputs(b, cg_outputs)
    CG.ComputeGraphAddTensors(b, tensors)
    CG.ComputeGraphAddTasks(b, task_vec)
    CG.ComputeGraphAddMemoryAllocations(b, alloc_vec)
    cg = CG.ComputeGraphEnd(b)
    cgs = mc.vec_tab(b, SM.SubModelStartComputeGraphsVector, [cg])

    shape = []
    for _ in (0, 1):
        dims = mc.vec_i32(b, g["input_shape"])
        SH.ShapeStart(b)
        SH.ShapeAddDims(b, dims)
        shape.append(SH.ShapeEnd(b))
    shapes = mc.vec_tab(b, ISI.InputShapeInfoStartShapesVector, shape)
    ISI.InputShapeInfoStart(b)
    ISI.InputShapeInfoAddShapes(b, shapes)
    isi = ISI.InputShapeInfoEnd(b)
    isis = mc.vec_tab(b, SM.SubModelStartInputShapeInfosVector, [isi])

    SM.SubModelStart(b)
    SM.SubModelAddVrvId(b, 0)
    SM.SubModelAddNpuNumberPerVrv(b, 2)
    SM.SubModelAddInferenceMode(b, 0)
    SM.SubModelAddCommandSize(b, 2 * per_core_command)
    SM.SubModelAddInternalSize(b, 2 * internal_size)
    SM.SubModelAddWeightSize(b, 2 * weight_block)
    SM.SubModelAddKvcacheSize(b, 0)
    SM.SubModelAddComputeGraphs(b, cgs)
    SM.SubModelAddInputShapeInfos(b, isis)
    root = SM.SubModelEnd(b)
    b.Finish(root)
    return bytes(b.Output())


def make_dual_container(g, per_core_command: int, internal_size: int, weight_block: int,
                        command: bytes, weight: bytes, outputs=None) -> tuple:
    """Serialize the two-Task container from geometry only; no template is read."""
    if len(command) != 2 * per_core_command:
        raise SystemExit("command bytes do not cover two cores")
    if len(weight) != 2 * weight_block:
        raise SystemExit("weight bytes do not cover two cores")
    header = build_header(g, outputs)
    submodel = build_submodel(g, per_core_command, internal_size, weight_block, outputs)
    return mc.make_container(header, submodel, command,
                             header_fbs_size=HEADER_FBS_SIZE,
                             sub_fbs_size=SUBMODEL_FBS_SIZE)


def core_command_block(program: bytes, size: int, label: str) -> tuple:
    if len(program) == 0 or CODE - 16 + len(program) > size:
        raise SystemExit("%s: program does not fit the command block" % label)
    block = bytearray(size)
    for offset, value in [(0x00, mc.NNRV_MAGIC), (0x04, 2), (0x08, CODE - 16),
                          (0x14, 1), (0x18, 0x60), (0x60, mc.DMXE_MAGIC),
                          (0xe0, 1), (0xe4, 1)]:
        struct.pack_into("<I", block, offset, value)
    block[CODE - 16:CODE - 16 + len(program)] = program

    allowed = bytearray(size)
    for offset, width in BOOT_FIELDS:
        allowed[offset:offset + width] = b"\x01" * width
    allowed[CODE - 16:CODE - 16 + len(program)] = b"\x01" * len(program)
    stray = [i for i, value in enumerate(block) if value and not allowed[i]]
    if stray:
        raise SystemExit("%s: %d non-zero bytes outside own boot/exec/program"
                         % (label, len(stray)))
    return bytes(block)


def structural_dump(model: bytes, layout: dict) -> dict:
    import tempfile
    import rk1828_b1_scmtc_build as b1
    loader = getattr(b1, "load_bytes", None)
    if loader is not None:
        _, lay, header, submodel = loader(model)
    else:
        with tempfile.TemporaryDirectory() as directory:
            tmp = Path(directory) / "dump.rknn"
            tmp.write_bytes(model)
            _, lay, header, submodel = b1.load(tmp)
    graph = submodel["compute_graphs"][0]
    return {"header": {"hardware": header["hardware"],
                       "inputs": [[t["name"], t["plan_core"], t["plan_size"]]
                                  for t in header["io_configs"][0]["inputs"]],
                       "outputs": [[t["name"], t["plan_core"], t["plan_size"]]
                                   for t in header["io_configs"][0]["outputs"]]},
            "submodel": {"npu_per_vrv": submodel["npu_per_vrv"],
                         "command_size": submodel["command_size"],
                         "internal_size": submodel["internal_size"],
                         "weight_size": submodel["weight_size"],
                         "inputs": graph["inputs"], "outputs": graph["outputs"]},
            "tensors": [{"name": t["name"], "category": t["category"],
                         "plan_core": t["plan_core"], "plan_size": t["plan_size"]}
                        for t in graph["tensors"]],
            "tasks": [{"plan_core": t["plan_core"], "inputs": t["inputs"],
                       "outputs": t["outputs"], "internals": t["internals"],
                       "commands": t["commands"], "weights": t["weights"],
                       "cmd_size": t["memory_info"]["cmd_size"],
                       "internal": t["memory_info"]["internal"],
                       "weight": t["memory_info"]["weight"]} for t in graph["tasks"]],
            "allocs": graph["allocs"], "layout": lay}


def build(assembly0, assembly1, weight0, weight1, out_dir, ih=20, iw=14, ic=8, oc=16,
          k=3, s=1, p_=1, internal_size=46592, io_bytes=9216, weight_block=10240,
          per_core_command=None, reference_model=None) -> dict:
    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise SystemExit("output directory must be absent or empty")
    paths = [Path(assembly0), Path(assembly1), Path(weight0), Path(weight1)]
    for path in paths:
        if not path.is_file():
            raise SystemExit("missing input: %s" % path)
    for weight in (Path(weight0), Path(weight1)):
        if weight.stat().st_size != weight_block:
            raise SystemExit("weight block %s is %d bytes, expected %d"
                             % (weight, weight.stat().st_size, weight_block))

    blocks = []
    programs = {}
    for label, assembly in (("core0", paths[0]), ("core1", paths[1])):
        program, symbols = assemble(assembly.read_text())
        if symbols.get("_prog") != CODE:
            raise SystemExit("%s: _prog is %s, expected %d" % (label, symbols.get("_prog"), CODE))
        if CODE + len(program) >= SCRATCH:
            raise SystemExit("%s: program overruns SCRATCH" % label)
        programs[label] = {"assembly": pin(assembly), "program_bytes": len(program),
                           "sha256": hashlib.sha256(program).hexdigest()}
        blocks.append(program)

    size = per_core_command or mc.align_up(SCRATCH - 16 + 440, 512)
    command = b"".join(core_command_block(program, size, label)
                       for label, program in zip(("core0", "core1"), blocks))
    weight_bytes = paths[2].read_bytes() + paths[3].read_bytes()

    g = mc.geometry_metadata(ih, iw, ic, oc, k=k, s=s, p=p_)
    g["input_bytes"] = g["output_bytes"] = io_bytes
    header = build_header(g)
    submodel = build_submodel(g, size, internal_size, weight_block)
    model, layout = mc.make_container(header, submodel, command,
                                     header_fbs_size=HEADER_FBS_SIZE,
                                     sub_fbs_size=SUBMODEL_FBS_SIZE)

    mailbox = {}
    for core, start in (("core0", 0), ("core1", size)):
        single = mc.make_container(b"", b"", command[start:start + size])[0]
        mailbox[core] = mc.effective_mailbox_check(single, mc.top_layout_parse(single))
        if mailbox[core]["a6_runtime_value"] != mc.IMAGE_PREFIX:
            raise SystemExit("%s: mailbox anchor mismatch" % core)

    dump = structural_dump(model, layout)
    expected_tasks = [{"plan_core": 0, "inputs": [0], "outputs": [1], "internals": [2]},
                      {"plan_core": 1, "inputs": [0], "outputs": [1], "internals": [5]}]
    for got, want in zip(dump["tasks"], expected_tasks):
        for key, value in want.items():
            if got[key] != value:
                raise SystemExit("task structure mismatch: %s=%r expected %r"
                                 % (key, got[key], value))
    if [a["core"] for a in dump["allocs"]] != [0, 1]:
        raise SystemExit("allocation cores are not [0, 1]")
    if dump["submodel"]["command_size"] != 2 * size:
        raise SystemExit("submodel command size does not cover both cores")
    if dump["submodel"]["npu_per_vrv"] != 2:
        raise SystemExit("submodel does not declare two cores")

    reference = None
    if reference_model:
        ref_model = Path(reference_model).read_bytes()
        reference = {"model": pin(reference_model),
                     "structure": structural_dump(ref_model, mc.top_layout_parse(ref_model))}

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "model.rknn").write_bytes(model)
    (out_dir / "model.weight").write_bytes(weight_bytes)
    report = {"schema": "rk1828-dual-own-build/v1",
              "model": pin(out_dir / "model.rknn"),
              "weight": pin(out_dir / "model.weight"),
              "builder": pin(__file__),
              "programs": programs,
              "weight_sources": [pin(paths[2]), pin(paths[3])],
              "per_core_command_bytes": size,
              "command_bytes": len(command),
              "internal_size": internal_size,
              "io_bytes": io_bytes,
              "weight_block": weight_block,
              "geometry": g,
              "layout": layout,
              "effective_mailbox": mailbox,
              "structure": dump,
              "reference_comparison": reference,
              "vendor_model_read": False,
              "vendor_command_bytes_copied": False,
              "header_submodel_built_from_geometry": True,
              "device_calls": 0}
    (out_dir / "build.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assembly0", required=True)
    parser.add_argument("--assembly1", required=True)
    parser.add_argument("--weight0", required=True)
    parser.add_argument("--weight1", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--ih", type=int, default=20)
    parser.add_argument("--iw", type=int, default=14)
    parser.add_argument("--ic", type=int, default=8)
    parser.add_argument("--oc", type=int, default=16)
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--s", type=int, default=1)
    parser.add_argument("--pad", dest="p_", type=int, default=1)
    parser.add_argument("--internal-size", type=int, default=46592)
    parser.add_argument("--io-bytes", type=int, default=9216)
    parser.add_argument("--weight-block", type=int, default=10240)
    parser.add_argument("--per-core-command-bytes", type=int)
    parser.add_argument("--reference-model")
    args = parser.parse_args()
    report = build(args.assembly0, args.assembly1, args.weight0, args.weight1,
                   args.out_dir, ih=args.ih, iw=args.iw, ic=args.ic, oc=args.oc,
                   k=args.k, s=args.s, p_=args.p_, internal_size=args.internal_size,
                   io_bytes=args.io_bytes, weight_block=args.weight_block,
                   per_core_command=args.per_core_command_bytes,
                   reference_model=args.reference_model)
    print(json.dumps({"status": "BUILT_OFFLINE", "model": report["model"],
                      "per_core_command_bytes": report["per_core_command_bytes"],
                      "command_bytes": report["command_bytes"],
                      "device_calls": 0}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
