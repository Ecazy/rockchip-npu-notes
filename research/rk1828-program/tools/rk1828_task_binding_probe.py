#!/usr/bin/env python3
"""Patch a self-built single-Task command image to dump its runtime exec_params view.

The patched program runs at the normal completion block and writes a compact probe
record to the output pointer it reads from exec_params:

    word 0: ep+0x88        (runtime input/io slot 0)
    word 1: ep+0x90        (runtime output/io slot 1)
    word 2: task marker    (1 for task0, 2 for task1)
    word 3: ep+0x04        (local_core_id)
    word 4: ep+0x54        (runtime task_id field)
    word 5: ep+0x50        (core_mask)
    word 6: unique tag     (0xfeed0000 | task marker)

The tag lets the runner locate the record anywhere in the saved tensor instead of
assuming offset zero.  This is a diagnostic carrier: it does not prove scheduling,
completion, isolated output ranges, or numerical correctness.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import emit_own_program as eop
import rk1828_readout_base as rb
import rk1828_min_container as mc

REPORT = 0xa1fc
CAVE = 0xbe20
EP = 0x70
IO0 = 0x88
IO1 = 0x90
LOCAL_CORE = 0x04
CORE_MASK = 0x50
TASK_ID_FIELD = 0x54
TAG_BASE = 0x3C003C00


def jal(rd, target, pc):
    imm = (target - pc) & 0x1FFFFF
    return (((imm >> 20) & 1) << 31 | ((imm >> 1) & 0x3FF) << 21
            | ((imm >> 11) & 1) << 20 | ((imm >> 12) & 0xFF) << 12
            | ((rd & 31) << 7) | 0x6F)


def verify_patched(model: str, task_id: int, record_internal: bool = False) -> dict:
    """Decode the final bytes and verify the hook/cave address arithmetic.

    This intentionally re-derives every PC-relative and ep-relative access from the
    emitted bytes.  The earlier +0x10 AUIPC/placed-code mistakes looked plausible in
    source form and were only caught by final-byte inspection.
    """
    import capstone
    d = Path(model).read_bytes()
    lay = mc.top_layout_parse(d)
    nnrv = lay["network_offset"]
    img = nnrv - 0x10
    cave_file = img + CAVE
    hook_file = img + REPORT
    cave_pc = CAVE - 0x10              # actual NNRV-relative PC of the placed cave
    expected_ep = EP - 0x10            # actual NNRV-relative exec_params base
    md = capstone.Cs(capstone.CS_ARCH_RISCV, capstone.CS_MODE_RISCV32)
    md.detail = True
    ins = list(md.disasm(d[cave_file:cave_file + 160], cave_pc))
    if len(ins) < 26:
        raise SystemExit("cave disassembly too short")
    names = [i.mnemonic for i in ins]
    reg = md.reg_name
    checks = {
        "hook_at_nnrv_a1ec": hook_file == nnrv + 0xa1ec,
        "hook_is_jal": (d[hook_file] & 0x7F) == 0x6F,
    }
    # Decode the JAL at its actual PC.
    h = next(md.disasm(d[hook_file:hook_file + 4], 0xa1ec), None)
    if h is None or h.mnemonic not in ("jal", "j"):
        raise SystemExit("hook is not a decoded JAL")
    target = 0xa1ec + int(h.operands[0].imm)
    checks["hook_target_is_placed_cave"] = target == cave_pc
    checks["first_is_auipc_t0"] = names[0] == "auipc" and reg(ins[0].operands[0].reg) == "t0"
    # lui/addi t3, EP-CAVE; add a1,t0,t3
    checks["ep_formula_instructions"] = (
        names[1] == "lui" and names[2] == "addi" and names[3] == "add"
        and reg(ins[1].operands[0].reg) == "t3"
        and reg(ins[2].operands[0].reg) == "t3"
        and reg(ins[2].operands[1].reg) == "t3"
        and reg(ins[3].operands[0].reg) == "a1"
        and reg(ins[3].operands[1].reg) == "t0"
        and reg(ins[3].operands[2].reg) == "t3"
    )
    a1 = (cave_pc + (int(ins[1].operands[1].imm) << 12) + int(ins[2].operands[2].imm)) & 0xFFFFFFFF
    checks["a1_is_nnrv_exec_params"] = a1 == expected_ep
    def disp(idx: int) -> int:
        return int(ins[idx].operands[1].mem.disp)

    checks["reads_io1_before_mask"] = names[4] == "lw" and disp(4) == IO1
    checks["maps_to_32bit_window"] = names[5:8] == ["lui", "addi", "and"]
    checks["reads_io0_io1"] = (
        names[8] == "lw" and disp(8) == IO0
        and names[10] == "lw" and disp(10) == IO1
    )
    checks["writes_marker_and_fields"] = (
        names[9] == "sw" and disp(9) == 0
        and names[11] == "sw" and disp(11) == 4
        and names[12] == "addi" and int(ins[12].operands[2].imm) == int(task_id)
        and names[13] == "sw" and disp(13) == 8
        and names[14] == "lw" and disp(14) == LOCAL_CORE
        and names[15] == "sw" and disp(15) == 12
        and names[16] == "lw" and disp(16) == TASK_ID_FIELD
        and names[17] == "sw" and disp(17) == 16
        and names[18] == "lw" and disp(18) == CORE_MASK
        and names[19] == "sw" and disp(19) == 20
    )
    tag = (int(ins[20].operands[1].imm) << 12) + int(ins[21].operands[2].imm)
    checks["tag_constant"] = tag == (TAG_BASE + int(task_id))
    checks["tag_store"] = names[22] == "sw" and disp(22) == 24
    completion_at = 23
    end_tag = tag ^ 0xFFFFFFFF
    if record_internal:
        checks["internal_field_writes"] = (
            names[23] == "lw" and disp(23) == 8 and names[24] == "sw" and disp(24) == 28
            and names[25] == "lw" and disp(25) == 16 and names[26] == "sw" and disp(26) == 32
            and names[27] == "lw" and disp(27) == 24 and names[28] == "sw" and disp(28) == 36
        )
        end_tag_seen = (int(ins[29].operands[1].imm) << 12) + int(ins[30].operands[2].imm)
        checks["end_tag_constant"] = end_tag_seen == end_tag
        checks["end_tag_store"] = names[31] == "sw" and disp(31) == 40
        completion_at = 32
    checks["completion_store"] = (
        names[completion_at] == "lui" and reg(ins[completion_at].operands[0].reg) == "t3"
        and names[completion_at + 1] == "addi" and int(ins[completion_at + 1].operands[2].imm) == 1
        and names[completion_at + 2] == "sw" and disp(completion_at + 2) == 0x60
    )
    checks["all"] = all(checks.values())
    return {"cave_pc_nnrv": f"0x{cave_pc:08x}", "a1_computed": f"0x{a1:08x}",
            "hook_target_nnrv": f"0x{target:08x}", "tag_computed": f"0x{tag:08x}",
            "end_tag_computed": f"0x{end_tag:08x}" if record_internal else None,
            "record_words": 11 if record_internal else 7,
            "checks": checks}


def build(model: str, out: str, task_id: int = 0, record_internal: bool = False):
    d = bytearray(Path(model).read_bytes())
    lay = mc.top_layout_parse(d)
    img = lay["network_offset"] - 0x10

    if any(d[img + CAVE:img + CAVE + 320]):
        raise SystemExit("cave not zero")

    tag = TAG_BASE + int(task_id)
    end_tag = tag ^ 0xFFFFFFFF
    L = ["    auipc t0, 0"]
    # The nominal REPORT/CAVE constants are image-relative; the assembled cave is
    # placed at NNRV-relative CAVE-0x10.  The resulting a1 is the NNRV-relative
    # exec_params base (0x60), which is exactly what the command program reads.
    L += rb._lui_addi("t3", EP - CAVE)
    L += [
        "    add a1,t0,t3",
        "    lw a0,144(a1)",
        "    lui a5,262144",
        "    addi a5,a5,-1",
        "    and a0,a0,a5",
        "    lw t1,136(a1)",
        "    sw t1,0(a0)",
        "    lw t1,144(a1)",
        "    sw t1,4(a0)",
        "    addi t1,zero,%d" % int(task_id),
        "    sw t1,8(a0)",
        "    lw t1,4(a1)",
        "    sw t1,12(a0)",
        "    lw t1,84(a1)",
        "    sw t1,16(a0)",
        "    lw t1,80(a1)",
        "    sw t1,20(a0)",
    ]
    L += rb._lui_addi("t1", tag)
    L += ["    sw t1,24(a0)"]
    if record_internal:
        # Diagnostic-only internal-address view.  Keep the same tag at word 6 and
        # add an end tag at word 10 so a truncated record cannot pass.
        L += [
            "    lw t1,8(a1)",
            "    sw t1,28(a0)",
            "    lw t1,16(a1)",
            "    sw t1,32(a0)",
            "    lw t1,24(a1)",
            "    sw t1,36(a0)",
        ]
        L += rb._lui_addi("t1", end_tag)
        L += ["    sw t1,40(a0)"]
    L += [
        "    lui t3,1048320",
        "    addi t2,zero,1",
        "    sw t2,96(t3)",
        "1:  j 1b",
    ]
    asm = eop.HEADER.format(code=hex(CAVE)) + "\n".join(L) + "\n"
    prog = eop._assemble(asm, CAVE)
    hook = eop._assemble(eop.HEADER.format(code=hex(REPORT))
                         + "    .word %#010x\n" % jal(0, CAVE, REPORT), REPORT)
    d[img + CAVE:img + CAVE + len(prog)] = prog
    d[img + REPORT:img + REPORT + 4] = hook[:4]
    Path(out).write_bytes(d)
    ver = verify_patched(out, task_id, record_internal)
    if not ver["checks"]["all"]:
        raise SystemExit("final-byte probe verification failed: %r" % ver)
    return {
        "source": str(Path(model).resolve()),
        "source_sha256": hashlib.sha256(Path(model).read_bytes()).hexdigest(),
        "out": str(Path(out).resolve()),
        "out_sha256": hashlib.sha256(d).hexdigest(),
        "task_id": int(task_id),
        "marker": int(task_id),
        "tag": f"0x{tag:08x}",
        "end_tag": f"0x{end_tag:08x}" if record_internal else None,
        "report": hex(REPORT),
        "cave": hex(CAVE),
        "probe_bytes": len(prog),
        "hook_bytes": hook[:4].hex(),
        "writes_words": 11 if record_internal else 7,
        "verification": ver,
        "diagnostic_only": True,
        "executable": False,
        "scope": "path/exec_params observation only; not completion or numerical proof",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--task-id", type=int, default=0)
    ap.add_argument("--record-internal", action="store_true")
    ap.add_argument("--json", required=True)
    a = ap.parse_args()
    r = build(a.model, a.out, a.task_id, a.record_internal)
    Path(a.json).write_text(json.dumps(r, indent=1) + "\n")
    print(json.dumps(r, indent=1))


if __name__ == "__main__":
    raise SystemExit(main())
