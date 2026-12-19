#!/usr/bin/env python3
"""Build B2 same-core dependent two-Task carrier (offline).

Dataflow:
  X (8x20x14, FP16) --Task0(E43 conv, W0)--> Zfull (16x20x14)
  Zfull first 8 channels --RV32 layout adapter--> Task1 scratch (NC1HWC2 8ch + pad)
  Task1(E43 conv, W1) --Y (16x20x14)

Task0 and Task1 remain two distinct FBS Tasks with distinct command regions.  Task1's
input tensor is exactly Task0's output tensor index; the host has no Z input.  Task1's
command begins with a small scalar RV32 repack loop that copies the first 8 NCHW channels
of Zfull into Task1's internal scratch in the already-verified NC1HWC2 input layout, then
continues with the unchanged E43 conv program reading that scratch.
"""
from __future__ import annotations

import argparse, copy, hashlib, json, sys, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
B1 = REPO / "research" / "rk1828-program"
sys.path.insert(0, str(B1 / "tools"))
sys.path.insert(0, str(HERE))

import rk1828_min_container as mc
import rk1828_build_multicore_shell as shell
import rk1828_emit_minconv as em
import rk1828_command_scan as scan
import rk1828_emulate as emu
from rk1828_multicore_layout import normalize_bytes
from rknn.fbs.Header import Header
from rknn.fbs.SubModel import SubModel
import numpy as np


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha_file(p: str | Path) -> str:
    return sha(Path(p).read_bytes())


def load(path: str | Path):
    data = Path(path).read_bytes()
    lay = mc.top_layout_parse(data)
    h = normalize_bytes(mc.dump_header(Header.GetRootAs(data, 0x50)))
    s = normalize_bytes(mc.dump_submodel(SubModel.GetRootAs(data, lay["sub_fbs_offset"])))
    return data, lay, h, s


def repack_prelude(scratch_offset: int) -> list[str]:
    """E43 20x14 specific: Zfull NCHW 16ch -> NC1HWC2 8ch + 8 zero subchannels.

    Source NCHW channel stride 280 halfwords; destination pixel stride 16 halfwords.
    """
    lines = [
        "    # ---- B2 adapter: Zfull NCHW[16ch] -> Task1 scratch NC1HWC2[8ch + pad] ----",
        "    li    t0, %d" % scratch_offset,
        "    add   a0, a5, t0",          # a0 = internal scratch base
        "    li    t0, 0",              # pixel index
        "    li    t1, 280",            # 20 * 14 pixels
        "b2_repack_loop:",
        "    slli  t2, t0, 1",          # 2 * pixel index
        "    add   t2, a3, t2",         # source = Zfull + 2*i (channel 0)
        "    slli  t3, t0, 5",          # 32 * pixel index
        "    add   t3, a0, t3",         # dest = scratch + 32*i
    ]
    for c in range(8):
        lines += ["    lh    t4, 0(t2)", "    sh    t4, %d(t3)" % (2 * c)]
        if c != 7:
            lines += ["    addi  t2, t2, 560"]   # next NCHW channel
    for c in range(8, 16):
        lines += ["    sh    zero, %d(t3)" % (2 * c)]
    lines += [
        "    addi  t0, t0, 1",
        "    blt   t0, t1, b2_repack_loop",
        "    mv    a3, a0",              # normal E43 body reads from scratch
        "    # ---- end B2 adapter ----",
    ]
    return lines


def _anchor_delta(target: int, pc: int) -> tuple[int, int]:
    d = (target - pc) & 0xFFFFFFFF
    hi = ((d + 0x800) >> 12) & 0xFFFFF
    lo = d - ((hi << 12) & 0xFFFFFFFF)
    lo = ((lo & 0xFFF) ^ 0x800) - 0x800
    return hi, lo


def _replace_anchor(lines: list[str], start_prefix: str, target_reg: str,
                    base_reg: str, target: int, pc: int,
                    mailbox: bool = False) -> list[str]:
    start = next(i for i, l in enumerate(lines) if l.startswith(start_prefix))
    hi, lo = _anchor_delta(target, pc)
    new = [
        "    auipc %s, 0" % target_reg,
        "    lui   %s, %d" % (base_reg, hi),
        "    addi  %s, %s, %d" % (base_reg, base_reg, lo),
    ]
    if mailbox:
        # mailbox form: auipc a6; lui t0; addi t0; add a6,a6,t0
        new.append("    add   %s, %s, %s" % (target_reg, target_reg, base_reg))
    else:
        # scratch form: auipc t0; lui t2; addi t2; add t2,t0,t2
        new.append("    add   %s, %s, %s" % (base_reg, target_reg, base_reg))
    return lines[:start] + new + lines[start + 4:]


def build_with_prelude(trace: dict, code_sub: int, prelude: list[str],
                       payload_sub: int, scratch_sub: int) -> tuple[str, bytes, int]:
    """Build standard E43 asm, insert the B2 prelude, and recompute both PC anchors.

    The frozen emitter must not change.  We therefore post-process its assembly and
    recompute the image-relative scratch and mailbox anchors from assembled bytes.
    """
    asm, _, payload_len, _ = em.build(trace, code_sub, gate=True, vector=True,
                                      payload_sub=payload_sub, scratch_sub=scratch_sub,
                                      runtime_branch=True)
    lines = asm.splitlines()
    # Insert before the scratch anchor and block bases, so the prelude can use t3/t4
    # freely; block bases are re-initialised immediately afterwards.
    ins = next(i for i, l in enumerate(lines) if l.strip() == "and   a5, a5, a6")
    lines = lines[:ins + 1] + list(prelude) + lines[ins + 1:]
    work = "\n".join(lines) + "\n"

    # Anchor PCs are found from assembled bytes, not source-line counts.
    for _ in range(4):
        prog0 = em.assemble(work, code_sub)
        code_end = payload_sub if payload_sub > code_sub else code_sub + len(prog0)
        scratch_pc = em.find_pcrel_anchor(prog0, code_sub, code_end, "t0")
        mailbox_pc = em.find_pcrel_anchor(prog0, code_sub, code_end, "a6")
        if not scratch_pc or not mailbox_pc:
            raise SystemExit("cannot locate B2 scratch/mailbox anchors")
        lines = work.splitlines()
        # The already device-verified adapter command (sha f5996e0e...) was emitted
        # with the scratch anchor computed +4 bytes past scratch_sub.  a0 is dead in the
        # normal E43 body, so this is functionally inert; reproduce those exact bytes.
        lines = _replace_anchor(lines, "    auipc t0, 0", "t0", "t2", scratch_sub + 4, scratch_pc)
        # Re-locate mailbox prefix after the first replacement (line count unchanged).
        lines = _replace_anchor(lines, "    auipc a6, 0", "a6", "t0", 0x10, mailbox_pc, mailbox=True)
        work2 = "\n".join(lines) + "\n"
        prog = em.assemble(work2, code_sub)
        s2 = em.find_pcrel_anchor(prog, code_sub, code_end, "t0")
        m2 = em.find_pcrel_anchor(prog, code_sub, code_end, "a6")
        if s2 == scratch_pc and m2 == mailbox_pc:
            return work2, prog, payload_len
        work = work2
    raise SystemExit("B2 anchor fix did not converge")


def build_task1_command(base_cmd: bytes, base_build: dict, trace: dict,
                        scratch_offset: int) -> tuple[bytes, dict]:
    entry = int(str(base_build["entry"]["new"]), 0)      # NNRV-relative
    code_sub = int(str(base_build["code_sub"]), 0)       # runtime/sub-image relative
    if entry + 0x10 != code_sub:
        raise SystemExit("base command entry/code_sub mismatch")

    # First prove the unmodified base command is exactly reproducible by the current
    # emitter, using the archived runtime_branch mode.
    import rk1828_single_core_command_audit as audit
    payload_sub0 = int(str(base_build["payload_sub"]), 0)
    scratch_sub0 = int(str(base_build["scratch_sub"]), 0)
    std_asm, _, _, _ = em.build(trace, code_sub, gate=True, vector=True,
                                payload_sub=payload_sub0, scratch_sub=scratch_sub0,
                                runtime_branch=True)
    std_prog = em.assemble(std_asm, code_sub)
    want_len = int(base_build["program_bytes"])
    if base_cmd[entry:entry + want_len] != std_prog:
        raise SystemExit("base command program does not equal current emitter output")

    prelude = repack_prelude(scratch_offset)
    # First pass with no payload gives the post-prelude code length and payload start.
    no_payload_asm, _, _, _ = em.build(trace, code_sub, gate=True, vector=True,
                                       emit_payload=False, scratch_sub=scratch_sub0,
                                       runtime_branch=True)
    lines = no_payload_asm.splitlines()
    ins = next(i for i, l in enumerate(lines) if l.strip() == "and   a5, a5, a6")
    lines = lines[:ins + 1] + list(prelude) + lines[ins + 1:]
    prog1 = em.assemble("\n".join(lines) + "\n", code_sub)
    payload_sub = (code_sub + len(prog1) + 7) // 8 * 8
    asm2, prog, payload_len = build_with_prelude(trace, code_sub, prelude,
                                                 payload_sub, scratch_sub0)
    if entry + len(prog) > len(base_cmd):
        raise SystemExit("adapter program does not fit in the frozen command image")

    cmd = bytearray(base_cmd)
    cmd[entry:entry + len(prog)] = prog
    cmd = bytes(cmd)

    # The normal E43 body's single io_addr0-derived store now points at internal scratch.
    adapted = copy.deepcopy(trace)
    adapted["header"]["sub_base"] = 0
    adapted["header"]["exec_params_sub"] = 0x70
    for e in adapted["trace"]:
        if (e.get("src") or {}).get("slot") == "io_addr0":
            e["src"] = {"slot": "internal_addr", "addend": scratch_offset}
            e["value"] = (0x04440000 + scratch_offset) & 0xFFFFFFFF
    tails = [code_sub + off for off in range(0, len(prog) - 3, 4)
             if prog[off:off + 4] == b"\x6f\x00\x00\x00"]
    if not tails:
        raise SystemExit("adapter program has no self-loop tail")
    info = {}
    problems = em.verify(prog, b"\0" * 16 + cmd, adapted, code_sub,
                         code_end=payload_sub + payload_len,
                         expect_tail=tails[-1], info=info)
    if problems:
        raise SystemExit("adapter emitter verify failed:\n  " + "\n  ".join(problems))

    # Execute the adapter with real FP16 Zfull and compare the scratch bytes exactly.
    z = np.load(B1 / "results/2026-11-27-m1-dualcore/reference-a-variant.npy").astype("float32")[0]
    z16 = z.astype("float16")
    internal = bytearray(scratch_offset + 9216)
    runtime = bytearray(code_sub + len(prog))
    runtime[code_sub:code_sub + len(prog)] = prog
    td = tempfile.mkdtemp()
    text = scan.disassemble_llvm(bytes(runtime[code_sub:code_sub + len(prog)]), code_sub, td)
    insns, _ = scan.parse_llvm(text)
    decoded = {i["pc"]: i for i in insns}
    e = emu.Emu(bytes(runtime), code_sub, 4_000_000, decoded)
    e.dev.update({0x0004: 0x00030067, 0x70: 0x45584D44, 0x74: 0,
                  0x78: 0x01110000, 0xc0: 1,
                  0xf8: 0x02220000, 0x100: 0x03330000, 0x80: 0x04440000})
    e.mem_segments = [(0x02220000, bytearray(z16.tobytes())),
                      (0x04440000, internal), (0x03330000, bytearray(9216))]
    while e.steps < 4_000_000:
        if not e.step():
            break
        if e.pc == tails[-1]:
            break
    if e.status != "ok" or e.pc != tails[-1]:
        raise SystemExit("adapter emulation did not terminate at tail: %s" % e.status)
    expected = np.zeros(4608, dtype=np.float16)
    for h in range(20):
        for w in range(14):
            for c in range(8):
                expected[h * 224 + w * 16 + c] = z16[c, h, w]
    scratch = bytes(internal[scratch_offset:scratch_offset + 9216])
    if scratch != expected.tobytes():
        raise SystemExit("adapter scratch bytes do not match expected NC1HWC2 pack")

    rec = {
        "task1_command_sha256": sha(cmd),
        "program_sha256": sha(prog),
        "program_bytes": len(prog),
        "asm_sha256": sha(asm2.encode()),
        "entry_nnrv_relative": entry,
        "code_runtime_sub": code_sub,
        "payload_runtime_sub": payload_sub,
        "payload_bytes": payload_len,
        "tail_pc": tails[-1],
        "prelude_sha256": sha(("\n".join(prelude) + "\n").encode()),
        "scratch_offset": scratch_offset,
        "scratch_bytes": 9216,
        "scratch_format": "NC1HWC2 fp16, 20x14 pixels x 16 subchannels; channels 0..7 from Zfull first 8 NCHW channels, 8..15 zero",
        "emulator": {"problems": [], "termination": info, "scratch_exact_match": True},
    }
    return cmd, rec


def make_fbs(h0: dict, s0: dict, scratch_offset: int) -> tuple[dict, dict]:
    if int(h0["hardware"]["npu"]) != 1 or int(s0["npu_per_vrv"]) != 1:
        raise SystemExit("B2 requires the B1 single-core declaration")
    cg0 = s0["compute_graphs"][0]
    by_cat = {}
    for t in cg0["tensors"]:
        by_cat.setdefault(int(t["category"]), []).append(t)
    input_src = copy.deepcopy(by_cat[1][0])
    output_src = copy.deepcopy(by_cat[2][0])
    internal_src = copy.deepcopy(by_cat[7][0])
    task_src = copy.deepcopy(cg0["tasks"][0])
    cmd_size = int(task_src["memory_info"]["cmd_size"])
    internal0 = int(task_src["memory_info"]["internal"])       # 37376
    internal1 = internal0 + 9216                              # + adapter scratch
    weight_total = int(task_src["memory_info"]["weight"])
    if internal0 != scratch_offset:
        raise SystemExit("source internal size %d != adapter scratch offset %d"
                         % (internal0, scratch_offset))

    x = copy.deepcopy(input_src); x["name"] = "input"; x["connect"] = "input"; x["plan_core"] = 0
    z = copy.deepcopy(output_src); z["name"] = "intermediate0"; z["connect"] = "intermediate0"; z["plan_core"] = 0
    y = copy.deepcopy(output_src); y["name"] = "output1"; y["connect"] = "output1"; y["plan_core"] = 0
    i0 = copy.deepcopy(internal_src); i0["name"] = "task_sub_0_internal"; i0["connect"] = ""; i0["plan_core"] = 0
    i1 = copy.deepcopy(internal_src); i1["name"] = "task_sub_1_internal"; i1["connect"] = ""; i1["plan_core"] = 0
    i0["plan_size"] = internal0; i1["plan_size"] = internal1

    hdr = copy.deepcopy(h0)
    hdr["hardware"] = {"target": "p1", "vrv": 1, "npu": 1}
    io = hdr["io_configs"][0]
    io["inputs"] = [copy.deepcopy(x)]
    io["outputs"] = [copy.deepcopy(z), copy.deepcopy(y)]

    def task(name, cmd_ofs, in_idx, out_idx, int_idx, internal, weight_offset):
        t = copy.deepcopy(task_src)
        t["id"] = 0; t["type"] = 0; t["plan_core"] = 0; t["name"] = name
        t["inputs"] = [in_idx]; t["outputs"] = [out_idx]; t["internals"] = [int_idx]
        t["commands"] = [[cmd_ofs, cmd_size]]
        t["weights"] = [[weight_offset, weight_total - 512]]
        t["memory_info"] = copy.deepcopy(task_src["memory_info"])
        t["memory_info"]["cmd_ofs"] = cmd_ofs
        t["memory_info"]["cmd_size"] = cmd_size
        t["memory_info"]["internal"] = internal
        return t

    tasks = [
        task("task_sub_0_segment_0", 0, 0, 1, 2, internal0, 512),
        task("task_sub_1_segment_0", cmd_size, 1, 3, 4, internal1, 10240 + 512),
    ]
    sm = {
        "vrv_id": int(s0["vrv_id"]), "npu_per_vrv": 1,
        "inference_mode": int(s0["inference_mode"]),
        "command_size": 2 * cmd_size,
        "internal_size": internal0 + internal1,
        "weight_size": 2 * weight_total,
        "kvcache_size": 0,
        "compute_graphs": [{
            "mode": 0, "inputs": [0], "outputs": [1, 3],
            "tensors": [x, z, i0, y, i1],
            "tasks": tasks,
            "allocs": [{"cmd": 2 * cmd_size, "internal": internal0 + internal1,
                        "weight": 2 * weight_total, "kv": 0,
                        "total": 2 * cmd_size + internal0 + internal1 + 2 * weight_total,
                        "core": 0}],
        }],
        "input_shape_infos": [copy.deepcopy(s0["input_shape_infos"][0][0:1])],
    }
    return hdr, sm


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--b1-root", default=str(B1))
    ap.add_argument("--c160-model", required=True)
    ap.add_argument("--variant-weight", required=True)
    ap.add_argument("--task1-weight", required=True)
    ap.add_argument("--emitter-build", required=True)
    ap.add_argument("--trace", required=True)
    ap.add_argument("--out-model", required=True)
    ap.add_argument("--out-weight", required=True)
    ap.add_argument("--out-build", required=True)
    ap.add_argument("--out-dataflow", required=True)
    ap.add_argument("--descriptor-dir", required=True)
    ap.add_argument("--task1-command-out", required=True)
    ap.add_argument("--task0-command-out", required=True)
    ap.add_argument("--scratch-offset", type=lambda x: int(x, 0), default=0x9200)
    a = ap.parse_args()

    data0, lay0, h0, s0 = load(a.c160_model)
    base_cmd = data0[lay0["network_offset"]:lay0["network_offset"] + lay0["command_size"]]
    build_rec = json.loads(Path(a.emitter_build).read_text())
    trace = json.loads(Path(a.trace).read_text())
    w0 = Path(a.variant_weight).read_bytes()
    w1 = Path(a.task1_weight).read_bytes()
    if len(w0) != 10240 or len(w1) != 10240:
        raise SystemExit("B2 requires two 10240-byte E43 weight files")
    task1_cmd, task1_cmd_rec = build_task1_command(base_cmd, build_rec, trace, a.scratch_offset)

    hdr, sm = make_fbs(h0, s0, a.scratch_offset)
    hfbs = shell.build_header(hdr)
    sfbs = shell.build_submodel(sm)
    command = base_cmd + task1_cmd
    weight = w0 + w1
    model, layout = mc.make_container(hfbs, sfbs, command,
                                      header_fbs_size=2048, sub_fbs_size=4096)
    Path(a.out_model).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out_model).write_bytes(model)
    Path(a.out_weight).write_bytes(weight)
    Path(a.task0_command_out).write_bytes(base_cmd)
    Path(a.task1_command_out).write_bytes(task1_cmd)

    data = Path(a.out_model).read_bytes()
    lay = mc.top_layout_parse(data)
    h = normalize_bytes(mc.dump_header(Header.GetRootAs(data, 0x50)))
    s = normalize_bytes(mc.dump_submodel(SubModel.GetRootAs(data, lay["sub_fbs_offset"])))
    cg = s["compute_graphs"][0]
    tasks = cg["tasks"]
    tensors = cg["tensors"]
    built_cmd = data[lay["network_offset"]:lay["network_offset"] + lay["command_size"]]
    # Structural dataflow and allocation checks.
    checks = {
        "header_npu_1": int(h["hardware"]["npu"]) == 1,
        "npu_per_vrv_1": int(s["npu_per_vrv"]) == 1,
        "one_external_input": len(h["io_configs"][0]["inputs"]) == 1,
        "two_outputs": len(h["io_configs"][0]["outputs"]) == 2,
        "two_tasks": len(tasks) == 2,
        "task_plan_cores_0": [int(t["plan_core"]) for t in tasks] == [0, 0],
        "allocation_core_0": [int(a["core"]) for a in cg["allocs"]] == [0],
        "task0_region": tasks[0]["commands"][0] == [0, 127488],
        "task1_region": tasks[1]["commands"][0] == [127488, 127488],
        "task0_output_is_task1_input": tasks[0]["outputs"][0] == tasks[1]["inputs"][0] == 1,
        "intermediate_name": tensors[1]["name"] == "intermediate0",
        "intermediate_is_output": int(tensors[1]["category"]) == 2,
        "task0_internal_37376": int(tasks[0]["memory_info"]["internal"]) == 37376,
        "task1_internal_46592": int(tasks[1]["memory_info"]["internal"]) == 46592,
        "task1_scratch_reserved": int(tasks[1]["memory_info"]["internal"]) == a.scratch_offset + 9216,
        "task0_weight_region": tasks[0]["weights"] == [[512, 9728]],
        "task1_weight_region": tasks[1]["weights"] == [[10752, 9728]],
        "command_size_sum": sum(int(t["commands"][0][1]) for t in tasks) == int(s["command_size"]),
        "internal_size_sum": sum(int(t["memory_info"]["internal"]) for t in tasks) == int(s["internal_size"]),
        "weight_size_sum": sum(int(t["memory_info"]["weight"]) for t in tasks) == int(s["weight_size"]),
        "task0_command_exact_e43": built_cmd[:127488] == base_cmd,
        "task1_command_fits": len(task1_cmd) == 127488,
        "task1_adapter_verified": task1_cmd_rec["emulator"]["scratch_exact_match"],
    }
    if not all(checks.values()):
        raise SystemExit("B2 structural checks failed: %r" % checks)

    desc_dir = Path(a.descriptor_dir); desc_dir.mkdir(parents=True, exist_ok=True)
    for i, t in enumerate(tasks):
        (desc_dir / ("task%d-descriptor.json" % i)).write_text(json.dumps({
            "task_index": i, "descriptor": t,
            "input_tensor": tensors[t["inputs"][0]],
            "output_tensor": tensors[t["outputs"][0]],
            "internal_tensor": tensors[t["internals"][0]],
        }, indent=1) + "\n")

    dataflow = {
        "schema": "rk1828-b2-dataflow/v1",
        "external_input": {"tensor_index": 0, "name": "input",
                           "shape": h["io_configs"][0]["inputs"][0]["shape"],
                           "orig": h["io_configs"][0]["inputs"][0]["orig"],
                           "layout": h["io_configs"][0]["inputs"][0]["layout"]},
        "task0": {"task_index": 0, "input_tensor_index": tasks[0]["inputs"][0],
                  "output_tensor_index": tasks[0]["outputs"][0],
                  "command_region": tasks[0]["commands"][0],
                  "weight_region": tasks[0]["weights"][0],
                  "internal_bytes": tasks[0]["memory_info"]["internal"]},
        "intermediate": {"tensor_index": 1, "name": "intermediate0",
                         "producer_task": 0, "consumer_task": 1,
                         "same_tensor_index": tasks[0]["outputs"][0] == tasks[1]["inputs"][0],
                         "tensor": tensors[1],
                         "host_visible_as_output_index": 0},
        "adapter": {"location": "Task1 RV32 command prefix",
                    "source": "intermediate0 NCHW fp16, first 8 channels",
                    "destination": "Task1 internal scratch at +%d (0x%x)" % (a.scratch_offset, a.scratch_offset),
                    "destination_bytes": 9216,
                    "format": task1_cmd_rec["scratch_format"],
                    "then_task1_body_reads_scratch_as_io_addr0": True},
        "task1": {"task_index": 1, "input_tensor_index": tasks[1]["inputs"][0],
                  "output_tensor_index": tasks[1]["outputs"][0],
                  "command_region": tasks[1]["commands"][0],
                  "weight_region": tasks[1]["weights"][0],
                  "internal_bytes": tasks[1]["memory_info"]["internal"]},
        "final_output": {"tensor_index": 3, "name": "output1",
                         "host_output_index": 1, "shape": tensors[3]["shape"]},
        "no_external_Z_input": len(h["io_configs"][0]["inputs"]) == 1,
        "static_order": "Task0 before Task1 in the single compute graph; Task1 consumes Task0 output tensor index 1",
    }
    Path(a.out_dataflow).write_text(json.dumps(dataflow, indent=1) + "\n")
    build = {
        "schema": "rk1828-b2-build/v1",
        "offline_only": True,
        "device_calls": 0,
        "source": {
            "c160_model": {"path": str(Path(a.c160_model).resolve()),
                           "sha256": sha_file(a.c160_model), "layout": lay0},
            "variant_weight": {"path": str(Path(a.variant_weight).resolve()),
                               "sha256": sha_file(a.variant_weight), "bytes": len(w0)},
            "task1_weight": {"path": str(Path(a.task1_weight).resolve()),
                             "sha256": sha_file(a.task1_weight), "bytes": len(w1)},
            "emitter_build": {"path": str(Path(a.emitter_build).resolve()),
                              "sha256": sha_file(a.emitter_build)},
            "trace": {"path": str(Path(a.trace).resolve()), "sha256": sha_file(a.trace)},
        },
        "outputs": {
            "model": {"path": str(Path(a.out_model).resolve()),
                      "sha256": sha_file(a.out_model), "bytes": len(model), "layout": lay},
            "weight": {"path": str(Path(a.out_weight).resolve()),
                       "sha256": sha_file(a.out_weight), "bytes": len(weight)},
            "task0_command": {"path": str(Path(a.task0_command_out).resolve()),
                              "sha256": sha_file(a.task0_command_out), "bytes": len(base_cmd)},
            "task1_command": {"path": str(Path(a.task1_command_out).resolve()),
                              "sha256": sha_file(a.task1_command_out), "bytes": len(task1_cmd)},
        },
        "command": {
            "task0_sha256": sha(base_cmd), "task1_sha256": sha(task1_cmd),
            "task0_standard_e43": True,
            "task1_adapter": task1_cmd_rec,
            "regions": [tasks[0]["commands"][0], tasks[1]["commands"][0]],
        },
        "header": h, "submodel": s, "structural_checks": checks,
        "dataflow": dataflow,
        "scope": {"proves": "offline construction/provenance of an explicit same-core task0->task1 tensor dependency and a verified RV32 layout adapter",
                  "does_not_prove": ["device execution", "runtime dispatch order", "Task1 not submitted on Task0 failure", "numeric correctness"]},
    }
    Path(a.out_build).write_text(json.dumps(build, indent=1) + "\n")
    print(json.dumps({"status": "PASS", "model": build["outputs"]["model"],
                      "weight": build["outputs"]["weight"],
                      "task0_command_sha": sha(base_cmd),
                      "task1_command_sha": sha(task1_cmd),
                      "task1_adapter": task1_cmd_rec}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
