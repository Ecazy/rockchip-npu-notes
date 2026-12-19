#!/usr/bin/env python3
"""Insert a jump hook into a vendor program and build our payload at a chosen sub offset.

Coordinate rules (the bug this tool exists to avoid):
  * file offset  = sub offset + SUB_OFF (0x9e0)
  * branch/jump targets inside the program are **sub offsets** (runtime addressing)
  * a `jal`/`j` written at file F must encode (target_sub - (F - SUB_OFF))
"""
from __future__ import annotations
import argparse, struct, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from emit_own_program import _assemble, SUB_OFF  # noqa: E402
import rk1828_retarget as rt                        # noqa: E402


def enc_jal(rd: int, delta: int) -> bytes:
    imm = delta & 0x1FFFFF
    w = (((imm >> 20) & 1) << 31 | ((imm >> 1) & 0x3FF) << 21 | ((imm >> 11) & 1) << 20 |
         ((imm >> 12) & 0xFF) << 12 | (rd << 7) | 0x6F)
    return w.to_bytes(4, "little")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--hook-file", required=True, help="file offset of the instruction to replace")
    ap.add_argument("--code-sub", default="0x10000")
    ap.add_argument("--asm", required=True, help="assembly body (uses %BACK% for the return label)")
    args = ap.parse_args()
    code_sub = int(args.code_sub, 0)
    hook_file = int(args.hook_file, 0)
    back_sub = (hook_file - SUB_OFF) + 4
    body = args.asm.replace("%BACK%", "0")     # placeholder, patched after assembly
    asm = f"""
    .option norvc
    .section .text,"ax",@progbits
    .org {hex(code_sub)}
_prog:
{body}
"""
    prog = bytearray(_assemble(asm, code_sub))
    # re-encode the trailing `j 0` with the true delta: sub coords, pc-relative
    for off in range(len(prog) - 4, -1, -4):
        w = int.from_bytes(prog[off:off + 4], "little")
        if (w & 0x7F) == 0x6F and ((w >> 7) & 0x1F) == 0:      # j (jal x0)
            pc_sub = code_sub + off
            delta = back_sub - pc_sub
            imm = delta & 0x1FFFFF
            enc = (((imm >> 20) & 1) << 31 | ((imm >> 1) & 0x3FF) << 21 |
                   ((imm >> 11) & 1) << 20 | ((imm >> 12) & 0xFF) << 12 | 0x6F)
            prog[off:off + 4] = enc.to_bytes(4, "little")
            last_j_off = off
            break
    prog = bytes(prog)
    data = bytearray(open(args.model, "rb").read())
    data[SUB_OFF + code_sub:SUB_OFF + code_sub + len(prog)] = prog
    delta = code_sub - (hook_file - SUB_OFF)
    data[hook_file:hook_file + 4] = enc_jal(0, delta)
    open(args.out, "wb").write(bytes(data))
    # verify: the jump must decode to the payload, and the payload's return to `back_sub`
    # verify in *sub* coordinates (runtime addressing): decode the raw immediates
    def jmp_target(file_off, insn_pc_file):
        w = int.from_bytes(bytes(data[file_off:file_off + 4]), "little")
        imm = (((w >> 31) & 1) << 20 | ((w >> 21) & 0x3FF) << 1 | ((w >> 20) & 1) << 11 |
               ((w >> 12) & 0xFF) << 12)
        if imm & (1 << 20):
            imm -= (1 << 21)
        sub_pc = insn_pc_file - SUB_OFF
        return sub_pc + imm
    t_hook = jmp_target(hook_file, hook_file)
    t_back = jmp_target(last_j_file, last_j_file) if (last_j_file := SUB_OFF + code_sub + last_j_off) else None
    ok_hook = (t_hook == code_sub)
    ok_back = (t_back == back_sub)
    print("hook -> 0x%x (want 0x%x) ; return -> 0x%x (want 0x%x) ; prog=%d bytes"
          % (t_hook, code_sub, t_back, back_sub, len(prog)))
    return 0 if (ok_hook and ok_back) else 1


if __name__ == "__main__":
    raise SystemExit(main())
