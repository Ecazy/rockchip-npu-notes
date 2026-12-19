#!/usr/bin/env python3
"""Offline builder for a single RV32 E43 pipeline, without result-directory imports.

Fixed kernel: FP16 8->16 channels, 20x14, using a byte-reproducible own-emitter
source command. Each next phase consumes the previous output's first 8 channels.
The diagnostic completion mode reports software failure separately from transport.
No firmware Task-submit ABI, hardware IRQ or cross-Core supervision is implied.
"""
from __future__ import annotations

import argparse
import copy
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import struct
import tempfile

import numpy as np
import rk1828_b1_scmtc_build as carrier
import rk1828_build_multicore_shell as shell
import rk1828_command_scan as scan
import rk1828_emit_minconv as emitter
import rk1828_emulate as emulator
import rk1828_min_container as container

STAGE_BYTES = 8960
WEIGHT_BYTES = 10240
INPUT_CAPACITY = 9216
INTERNAL_BYTES = 46592
PACK_OFFSET = 37376
TAG = 0x50495045
DIAGNOSTIC_BYTES = 64


@dataclass(frozen=True)
class PipelinePlan:
    stages: int
    completion: str

    def __post_init__(self):
        if type(self.stages) is not int or not 1 <= self.stages <= 8:
            raise ValueError("stages must be an integer in 1..8")
        if self.completion not in ("gated", "diagnostic"):
            raise ValueError("completion must explicitly be gated or diagnostic")

    @property
    def logical_bytes(self):
        return STAGE_BYTES * self.stages

    @property
    def capacity(self):
        return (self.logical_bytes + DIAGNOSTIC_BYTES + 511) // 512 * 512


def pin(path):
    path = Path(path).resolve()
    data = path.read_bytes()
    return dict(path=str(path), bytes=len(data), sha256=hashlib.sha256(data).hexdigest())


def repack_lines():
    """Scalar NCHW first8 -> NC1HWC2 8+8 zero channels (B2 adapter layout)."""
    lines = ["    li t0, 37376", "    add a0, a5, t0", "    li t0, 0",
             "    li t1, 280", "pipeline_pack:", "    slli t2, t0, 1",
             "    add t2, a3, t2", "    slli t3, t0, 5", "    add t3, a0, t3"]
    for channel in range(8):
        lines += ["    lh t4, 0(t2)", f"    sh t4, {channel * 2}(t3)"]
        if channel != 7:
            lines += ["    addi t2, t2, 560"]
    lines += [f"    sh zero, {channel * 2}(t3)" for channel in range(8, 16)]
    return lines + ["    addi t0, t0, 1", "    blt t0, t1, pipeline_pack", "    mv a3, a0"]


def _transform(assembly, plan):
    lines = assembly.splitlines()
    position = next(i for i, line in enumerate(lines) if line.strip() == "mv    a0, t2") + 1
    init = ["    sw zero, 256(a0)", "    sw a7, 260(a0)", "    sw a3, 264(a0)",
            "    sw a4, 268(a0)", "    sw a2, 272(a0)"]
    init += [f"    sw zero, {offset}(a0)" for offset in (280, 284, 288, 292, 300)]
    init += ["    sw a5, 296(a0)", "    li t0, 8968", "    add t0, a3, t0",
             "    lw t0, 0(t0)", "    sw t0, 276(a0)", f"    li t1, {plan.stages + 1}",
             "    bgeu t0, t1, pipeline_bad_injection", "pipeline_phase:",
             "    lw t0, 256(a0)", "    lw t1, 276(a0)", "    addi t2, t0, 1",
             "    beq t1, t2, pipeline_failed", "    li t1, 1", "    sll t1, t1, t0",
             "    lw t2, 284(a0)", "    or t1, t1, t2", "    sw t1, 284(a0)",
             "    lw a7, 260(a0)"]
    lines[position:position] = init
    position = next(i for i, line in enumerate(lines) if "# ---- mailbox base, image-relative:" in line)
    transition = ["    lw t0, 256(a0)", "    li t1, 1", "    sll t1, t1, t0",
                  "    lw t2, 288(a0)", "    or t1, t1, t2", "    sw t1, 288(a0)",
                  "    addi t0, t0, 1", "    sw t0, 256(a0)", "    sw t0, 292(a0)",
                  f"    li t1, {plan.stages}", "    bge t0, t1, pipeline_success",
                  "    lw t1, 276(a0)", "    addi t2, t0, 1", "    beq t1, t2, pipeline_failed",
                  "    mv t6, a0", "    mv a3, a4", "    fence rw, rw"]
    transition += repack_lines()
    transition += ["    mv a0, t6", "    sw a3, 300(a0)", "    li t0, 8960",
                   "    add a4, a4, t0", "    li t0, 10240", "    add a2, a2, t0",
                   "    fence rw, rw", "    j pipeline_phase", "pipeline_success:",
                   "    li t1, 4", "    j pipeline_status", "pipeline_failed:",
                   "    li t1, 2", "    j pipeline_status", "pipeline_bad_injection:",
                   "    li t1, 5", "pipeline_status:", "    sw t1, 280(a0)"]
    lines[position:position] = transition
    position = next(i for i, line in enumerate(lines) if "# ---- mailbox epilogue:" in line)
    post = ["    li t3, 0xfff00000", "    lw t0, 268(a0)", f"    li t1, {plan.logical_bytes}",
            "    add t0, t0, t1", f"    li t1, {TAG}", "    sw t1, 0(t0)",
            "    li t1, 1", "    sw t1, 4(t0)", f"    li t1, {plan.stages}", "    sw t1, 8(t0)"]
    for destination, source in [(12, 280), (16, 256), (20, 292), (24, 284), (28, 288),
                                (32, 264), (36, 268), (40, 272), (44, 296), (48, 300), (60, 276)]:
        post += [f"    lw t1, {source}(a0)", f"    sw t1, {destination}(t0)"]
    lines[position:position] = post + ["    fence rw, rw"]
    position = next(i for i, line in enumerate(lines) if line.strip() == "lw    t1, 28(a6)") + 1
    lines[position:position] = ["    sw t1, 52(t0)", "    sw a6, 56(t0)"]
    if plan.completion == "diagnostic":
        lines.remove("    andi  t1, t1, 1")
        lines.remove("    beqz  t1, 3f")
    return "\n".join(lines) + "\n"


def _anchor(lines, prefix, register, temporary, target, pc, mailbox=False):
    start = next(i for i, line in enumerate(lines) if line.startswith(prefix))
    delta = (target - pc) & 0xffffffff
    high = ((delta + 0x800) >> 12) & 0xfffff
    low = (((delta & 0xfff) ^ 0x800) - 0x800)
    tail = (f"    add {register}, {register}, {temporary}" if mailbox else
            f"    add {temporary}, {register}, {temporary}")
    replacement = [f"    auipc {register}, 0", f"    lui {temporary}, {high}",
                   f"    addi {temporary}, {temporary}, {low}", tail]
    return lines[:start] + replacement + lines[start + 4:]


class SequentialEmu(emulator.Emu):
    """Exact FENCE RW,RW is a sequential no-op; no cache/NPU arithmetic model."""
    def step(self):
        decoded = self.dec.get(self.pc)
        if decoded and decoded["mnemonic"] == "fence":
            if int.from_bytes(self.mem[self.pc:self.pc + 4], "little") != 0x0330000f:
                raise ValueError("unmodelled FENCE encoding")
            self.steps += 1
            self.pc += 4
            self.last_transfer = None
            return True
        return super().step()


def build_command(original, source_trace, base_build, plan):
    trace = copy.deepcopy(source_trace)
    trace["header"].update(sub_base=0, exec_params_sub=0x70)
    code = int(base_build["code_sub"], 0)
    scratch = int(base_build["scratch_sub"], 0)
    entry = int(base_build["entry"]["new"], 0)
    if code != entry + 16 or scratch + 304 > len(original):
        raise ValueError("unsupported command coordinates")
    standard = emitter.build(trace, code, gate=True, vector=True, runtime_branch=True,
                             payload_sub=int(base_build["payload_sub"], 0), scratch_sub=scratch)[0]
    standard_bytes = emitter.assemble(standard, code)
    if original[entry:entry + len(standard_bytes)] != standard_bytes:
        raise ValueError("source command is not exact own-emitter output")
    partial = emitter.build(trace, code, gate=True, vector=True, runtime_branch=True,
                            emit_payload=False, scratch_sub=scratch)[0]
    payload = (code + len(emitter.assemble(_transform(partial, plan), code)) + 7) // 8 * 8
    assembly = emitter.build(trace, code, gate=True, vector=True, runtime_branch=True,
                             payload_sub=payload, scratch_sub=scratch)[0]
    assembly = _transform(assembly, plan)
    for _ in range(4):
        program = emitter.assemble(assembly, code)
        spc, mpc = [emitter.find_pcrel_anchor(program, code, payload, reg) for reg in ("t0", "a6")]
        if not spc or not mpc:
            raise ValueError("missing scratch/mailbox anchor")
        lines = _anchor(assembly.splitlines(), "    auipc t0, 0", "t0", "t2", scratch, spc)
        lines = _anchor(lines, "    auipc a6, 0", "a6", "t0", 0x10, mpc, mailbox=True)
        assembly = "\n".join(lines) + "\n"
        program = emitter.assemble(assembly, code)
        if [emitter.find_pcrel_anchor(program, code, payload, reg) for reg in ("t0", "a6")] == [spc, mpc]:
            break
    else:
        raise ValueError("PC anchors did not converge")
    if code + len(program) >= scratch or entry + len(program) > len(original):
        raise ValueError("pipeline does not fit command before scratch")
    command = bytearray(original)
    command[entry:entry + len(program)] = program
    tails = [code + i for i in range(0, payload - code, 4) if program[i:i + 4] == b"\x6f\x00\x00\x00"]
    if len(tails) != 1:
        raise ValueError("pipeline must have exactly one terminal self-loop")
    info = dict(code_sub=code, scratch_sub=scratch, entry_sub=entry, payload_sub=payload,
                tail_pc=tails[0], program_bytes=len(program), original_emitter_exact=True)
    return bytes(command), assembly, info


def _phase_trace(trace, stage):
    events = copy.deepcopy(trace["trace"][:-3])
    for event in events:
        source = event.get("src") or {}
        slot, addend = source.get("slot"), source.get("addend", 0)
        if slot == "io_addr0" and stage:
            event.update(src=dict(slot="internal_addr", addend=PACK_OFFSET), value=0x04440000 + PACK_OFFSET)
        elif slot == "io_addr1":
            event.update(src=dict(slot=slot, addend=addend + STAGE_BYTES * stage),
                         value=event["value"] + STAGE_BYTES * stage)
        elif slot == "const_addr":
            event.update(src=dict(slot=slot, addend=addend + WEIGHT_BYTES * stage),
                         value=event["value"] + WEIGHT_BYTES * stage)
    return events


def verify_command(command, assembly, info, source_trace, plan):
    """Check normal, every software-failure boundary, invalid injection, and gate 0/1."""
    trace = copy.deepcopy(source_trace)
    trace["header"].update(sub_base=0, exec_params_sub=0x70)
    if trace["trace"][-3:] != [dict(kind="w", addr=28, value=0),
                                 dict(kind="w", addr=32, value=3405766656), dict(kind="r", addr=44)]:
        raise ValueError("unexpected source completion trace")
    code, scratch = info["code_sub"], info["scratch_sub"]
    program = emitter.assemble(assembly, code)
    if command[info["entry_sub"]:info["entry_sub"] + len(program)] != program:
        raise ValueError("assembly does not equal final command bytes")
    with tempfile.TemporaryDirectory() as directory:
        disassembly = scan.disassemble_llvm(program, code, directory)
    instructions, _ = scan.parse_llvm(disassembly)
    decoded = {ins["pc"]: ins for ins in instructions}
    phases = [_phase_trace(trace, i) for i in range(plan.stages)]
    seed = [(np.arange(4480, dtype=np.uint16) % 251 + 1024 * (i + 1)).reshape(16, 20, 14)
            for i in range(plan.stages)]
    results = {}
    for injection in range(plan.stages + 2):
        completed = plan.stages if injection == 0 else injection - 1 if injection <= plan.stages else 0
        status = 4 if injection == 0 else 2 if injection <= plan.stages else 5
        for gate in (0, 1):
            class Checked(SequentialEmu):
                def __init__(self, *args):
                    super().__init__(*args)
                    self.dev[0x2c] = gate
                    self.xram = bytearray(INPUT_CAPACITY)
                    struct.pack_into("<I", self.xram, 8968, injection)
                    self.yram = bytearray(b"\x00\x7e" * (plan.capacity // 2))
                    self.iram = bytearray(INTERNAL_BYTES)
                    for i in range(completed):
                        self.yram[i * STAGE_BYTES:(i + 1) * STAGE_BYTES] = seed[i].astype("<u2").tobytes()
                    self.mem_segments = [(0x02220000, self.xram), (0x03330000, self.yram), (0x04440000, self.iram)]

                def store(self, address, value, size=4, taint=None):
                    address &= 0xffffffff
                    if 0x1000 <= address < 0xfff00000:
                        allowed = (scratch + 256 <= address and address + size <= scratch + 304 or
                                   0x03330000 + plan.logical_bytes <= address and address + size <= 0x03330000 + plan.logical_bytes + DIAGNOSTIC_BYTES or
                                   0x04440000 + PACK_OFFSET <= address and address + size <= 0x04440000 + PACK_OFFSET + STAGE_BYTES)
                        if not allowed:
                            raise ValueError(f"CPU store outside declared areas: {address:#x}")
                    super().store(address, value, size, taint)

            expected = copy.deepcopy(trace)
            expected["trace"] = [event for phase in phases[:completed] for event in phase] + trace["trace"][-3:]
            finalizes = plan.completion == "diagnostic" or bool(gate & 1)
            termination = {}
            previous = emitter.emu.Emu
            emitter.emu.Emu = Checked
            try:
                errors = emitter.verify(program, b"\0" * 16 + command, expected, code,
                                        code_end=code + len(program), expect_tail=info["tail_pc"],
                                        expect_extra=[(0xfff00060, 1)] if finalizes else None, info=termination)
            finally:
                emitter.emu.Emu = previous
            if errors:
                raise ValueError("pipeline trace mismatch: " + "; ".join(errors[:8]))
            machine = Checked(b"\0" * 16 + command, code, 4_000_000, decoded)
            machine.dev.update({4: 0x30067, 0x70: 0x45584d44, 0x74: 0, 0x78: 0x01110000,
                                0xc0: 1, 0xf8: 0x02220000, 0x100: 0x03330000, 0x80: 0x04440000})
            before_x, before_y = bytes(machine.xram), bytes(machine.yram[:plan.logical_bytes])
            while machine.pc != info["tail_pc"] and machine.steps < machine.budget:
                if not machine.step():
                    raise ValueError(f"unmodelled instruction or execution: {machine.status}")
            if machine.pc != info["tail_pc"] or machine.status != "ok":
                raise ValueError("execution did not reach the certified tail")
            mask = (1 << completed) - 1
            expected_context = [TAG, 1, plan.stages, status, completed, completed, mask, mask,
                                0x02220000, 0x03330000, 0x01110000, 0x04440000,
                                0x04449200 if completed >= 2 else 0, gate, 0x10, injection]
            context = list(struct.unpack_from("<16I", machine.yram, plan.logical_bytes))
            if context != expected_context or machine.xram != before_x or machine.yram[:plan.logical_bytes] != before_y:
                raise ValueError("state or logical RAM preservation mismatch")
            if completed >= 2:
                packed = np.zeros((20, 14, 16), dtype="<u2")
                packed[:, :, :8] = seed[completed - 2][:8].transpose(1, 2, 0)
                if machine.iram[PACK_OFFSET:PACK_OFFSET + STAGE_BYTES] != packed.tobytes():
                    raise ValueError("layout adapter read the wrong prior phase")
            elif any(machine.iram):
                raise ValueError("unexpected workspace write without adapter")
            if machine.yram[plan.logical_bytes + DIAGNOSTIC_BYTES:] != b"\x00\x7e" * ((plan.capacity - plan.logical_bytes - DIAGNOSTIC_BYTES) // 2):
                raise ValueError("unused output padding changed")
            results[f"inject{injection}_gate{gate}"] = dict(passed=True, completed=completed, status=status,
                context=context, transport_completion_writes=int(finalizes), termination=termination)
    return dict(paths=results, MMIO_exact=True, prior_phase_pack_exact=True, CPU_write_bounds=True,
                approximations=["CSR completion simplified", "FENCE RW,RW sequential no-op, no cache model",
                                "no NPU arithmetic; completed output RAM seeded only for adapter verification"]), disassembly


def make_metadata(header, submodel, plan):
    header, submodel = copy.deepcopy(header), copy.deepcopy(submodel)
    graphs = submodel.get("compute_graphs", [])
    if header["hardware"]["npu"] != 1 or submodel["npu_per_vrv"] != 1 or len(graphs) != 1:
        raise ValueError("pipeline source must be one Core and one graph")
    graph = graphs[0]
    if len(graph["tasks"]) != 1 or len(graph["inputs"]) != 1 or len(graph["outputs"]) != 1:
        raise ValueError("pipeline source must have one Task, input and output")
    source_input = graph["tensors"][graph["inputs"][0]]
    source_output = graph["tensors"][graph["outputs"][0]]
    if source_input["orig"] != [1, 8, 20, 14] or source_output["orig"] != [1, 16, 20, 14]:
        raise ValueError("only the fixed E43 20x14 8->16 geometry is supported")
    io = header["io_configs"][0]
    if len(io["inputs"]) != 1 or len(io["outputs"]) != 1:
        raise ValueError("header I/O count differs from graph")
    for tensor, published, shape, layout in [
        (source_input, io["inputs"][0], [1, 1, 20, 14, 16], 64),
        (source_output, io["outputs"][0], [1, 16, 20, 14], 2),
    ]:
        for description in (tensor, published):
            if (description["shape"] != shape or description["layout"] != layout or
                    description["type"] != 10 or description["plan_size"] != INPUT_CAPACITY):
                raise ValueError("source native FP16 shape/layout/capacity is not certified")
        if tensor["orig"] != published["orig"]:
            raise ValueError("header and graph original shapes differ")
    if graph["tasks"][0]["plan_core"] != 0 or any(a["core"] != 0 for a in graph["allocs"]):
        raise ValueError("source resource declarations must use logical Core0")
    internal_indices = graph["tasks"][0]["internals"]
    if len(internal_indices) != 1:
        raise ValueError("pipeline source must have one internal workspace")
    for output in (header["io_configs"][0]["outputs"][0], source_output):
        output.update(shape=[1, 16 * plan.stages, 20, 14], orig=[1, 16 * plan.stages, 20, 14],
                      stride=[4480 * plan.stages, 280, 14, 1], plan_size=plan.capacity)
    graph["tensors"][internal_indices[0]]["plan_size"] = INTERNAL_BYTES
    weight = WEIGHT_BYTES * plan.stages
    task = graph["tasks"][0]
    if task["memory_info"]["internal"] != PACK_OFFSET or task["memory_info"]["weight"] != WEIGHT_BYTES:
        raise ValueError("source workspace/weight layout is not the certified E43 layout")
    task["weights"] = [[512, weight - 512]]
    task["memory_info"].update(outputs=[plan.capacity], internal=INTERNAL_BYTES, weight=weight)
    submodel.update(internal_size=INTERNAL_BYTES, weight_size=weight)
    if len(graph["allocs"]) != 1:
        raise ValueError("pipeline source must have one allocation")
    allocation = graph["allocs"][0]
    allocation.update(internal=INTERNAL_BYTES, weight=weight,
                      total=allocation["cmd"] + INTERNAL_BYTES + weight + allocation.get("kv", 0))
    return header, submodel


def build_pipeline(source_model, source_trace, base_build, weights, plan):
    if len(weights) != plan.stages or any(len(weight) != WEIGHT_BYTES for weight in weights):
        raise ValueError("one exact 10240-byte packed E43 weight block is required per stage")
    raw, layout, header, submodel = carrier.load(source_model)
    header, submodel = make_metadata(header, submodel, plan)
    original = raw[layout["network_offset"]:]
    task = submodel["compute_graphs"][0]["tasks"][0]
    if task["commands"] != [[0, len(original)]] or task["memory_info"]["cmd_size"] != len(original):
        raise ValueError("source command region is not a complete single command")
    command, assembly, command_info = build_command(original, source_trace, base_build, plan)
    verification, disassembly = verify_command(command, assembly, command_info, source_trace, plan)
    model, _ = container.make_container(shell.build_header(header), shell.build_submodel(submodel), command,
                                        header_fbs_size=2048, sub_fbs_size=4096)
    report = dict(schema="rk1828-pipeline-build/v1", offline_only=True, device_calls=0,
                  stages=plan.stages, completion=plan.completion, logical_bytes=plan.logical_bytes,
                  capacity=plan.capacity, internal_bytes=INTERNAL_BYTES, command=command_info,
                  verification=verification, scope="fixed E43 own RV32 NPU phases, not firmware multiTask or cross-Core ABI")
    return dict(model=model, weight=b"".join(weights), command=command, assembly=assembly,
                disassembly=disassembly, report=report)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-model", required=True)
    parser.add_argument("--trace", required=True)
    parser.add_argument("--emitter-build", required=True)
    parser.add_argument("--weights", nargs="+", required=True)
    parser.add_argument("--completion", choices=("gated", "diagnostic"), required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        parser.error("output directory must be absent or empty; preserve existing experiment artifacts")
    plan = PipelinePlan(len(args.weights), args.completion)
    result = build_pipeline(args.source_model, json.loads(Path(args.trace).read_text()),
                            json.loads(Path(args.emitter_build).read_text()),
                            [Path(path).read_bytes() for path in args.weights], plan)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for key, filename in [("model", "model.rknn"), ("weight", "model.weight"), ("command", "command.bin")]:
        (args.out_dir / filename).write_bytes(result[key])
    for key, filename in [("assembly", "program.S"), ("disassembly", "program.dis.txt")]:
        (args.out_dir / filename).write_text(result[key])
    result["report"].update(source=pin(args.source_model), trace=pin(args.trace), emitter_build=pin(args.emitter_build),
        source_weights=[pin(path) for path in args.weights], builder=pin(__file__),
        emitter=pin(emitter.__file__), emulator=pin(emulator.__file__),
        outputs={name: pin(args.out_dir / name) for name in ("model.rknn", "model.weight", "command.bin", "program.S", "program.dis.txt")})
    (args.out_dir / "build.json").write_text(json.dumps(result["report"], indent=2) + "\n")
    print(json.dumps(dict(status="OFFLINE_PASS", stages=plan.stages, completion=plan.completion,
                         paths_verified=len(result["report"]["verification"]["paths"]), out_dir=str(args.out_dir.resolve()))))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
