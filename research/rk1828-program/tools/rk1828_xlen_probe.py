#!/usr/bin/env python3
"""One bounded, read-only probe of the task engine's XLEN (RV32 vs RV64).  Claim `U-25`.

Why this exists: everything in this project calls the engine "RV32", but the only support is
the vendor toolkit's makefile template (`-march=rv32imfv_zicsr_zvfh -mabi=ilp32f`).  The
`.rknn` payload is `objcopy -O binary`, so ELF class and `.riscv.attributes` never reach the
device, and the firmware images contain neither an ELF header nor an arch string
(`results/2026-11-24-minconv/e26-xlen/`).  A byte-level scan of the vendor command code finds
no hard RV64-only encoding -- which is consistent with RV32 but proves nothing, because an
RV64 program that never needs 64-bit arithmetic encodes identically.

XLEN decides pointer width and sign extension, and three earlier main-line conclusions in this
project already died on a wrong coordinate/width premise, so it must be measured.

How the tests discriminate (only base-ISA + M instructions, so nothing traps on either XLEN)
--------------------------------------------------------------------------------------------
  `-1` is 0xFFFFFFFF on RV32 and 0xFFFF_FFFF_FFFF_FFFF on RV64 (`lui` signs-extend).

  w1 = srli(-1, 31) & 0xFF     RV32: 0x01      RV64: 0xFF
       (32-31 = 1 significant bit vs 64-31 = 33 of them)
  w2 = mulh(-1, -1) & 0xFF     RV32: 0x00      RV64: 0x00   <- NOT a discriminator
       `mulh` is the SIGNED multiply-high: (-1)*(-1) = 1, whose upper half is zero in both
       widths.  0xFE would be `mulhu` (unsigned).  An earlier revision of this tool used the
       unsigned value here and its "mixed result" produced a phantom M-extension anomaly
       (U-26, retracted after reviewer R42 P2-3); the word is kept only as a fixed control.

Both results are masked to 8 bits so that every dumped word is a small integer: the readback
channel is an FP16 tensor, and raw 0xFFFF/0xFFFF halves are NaN and would not round-trip.

Why no shift by >= 32: `srli rd, rs, 32` is RV64-only -- on RV32 it is an illegal encoding.
A trap might wedge the device, which this project forbids spending on a diagnostic.

Self-check (before anything is written): every emitted instruction is compared byte-for-byte
against the assembly of its own plan line, the decode must cover all bytes, every dump word
must go through the tensor pointer at 4-byte stride, and the completion write must be
`1 -> 0xFFF00060`.

Usage:
  python3 rk1828_xlen_probe.py --model m.rknn --out o.rknn --json b.json
  python3 rk1828_xlen_probe.py --selfcheck-only
  python3 rk1828_xlen_probe.py --analyze out.npy --build-json b.json [--json a.json]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import emit_own_program as eop          # noqa: E402

BOOT_MAGIC = b"NNRV"
MASK30 = 0x3FFFFFFF
WORD = 4
ALIVE = 0x5A5A5A5A
CONTROL = 0x12345678                    # fp16-safe halves (0x5678, 0x1234): if this is wrong,
                                        # the readback path itself is broken and nothing else
                                        # in this run may be interpreted
PC_BLOCK = 0xFFF00000

R_ANCHOR, R_TMP, R_EP, R_OUT = "t2", "t3", "a1", "a0"
R_VAL, R_MASK, R_PC = "t1", "a5", "t4"
R_T0, R_T1 = "t0", "a2"                 # t0 = the -1 operand, a2 = the test result


class SelfCheckError(RuntimeError):
    pass


def _lui_addi(rd: str, value: int) -> list:
    d = value & 0xFFFFFFFF
    hi = ((d + 0x800) >> 12) & 0xFFFFF
    lo = d - ((hi << 12) & 0xFFFFFFFF)
    lo = ((lo & 0xFFF) ^ 0x800) - 0x800
    return ["    lui   %s, %d" % (rd, hi), "    addi  %s, %s, %d" % (rd, rd, lo)]


def plan(code_sub: int, ep_sub: int, io_off: int, variant: str = "mul") -> list:
    """(instruction line, (word name, word index) | None); indices follow emission order."""
    p = []
    state = {"n": 0}

    def emit_word(src: str, name: str) -> None:
        off = 4 * state["n"]
        p.append(("    sw    %s, %d(%s)" % (src, off, R_OUT), (name, state["n"])))
        state["n"] += 1

    # ---- one anchor, first instruction: a1 = image_base + ep_sub (validated form, C-43) ----
    p.append(("    auipc %s, 0" % R_ANCHOR, None))
    p += [(l, None) for l in _lui_addi(R_TMP, ep_sub - code_sub)]
    p.append(("    add   %s, %s, %s" % (R_EP, R_ANCHOR, R_TMP), None))
    p += [("    lui   %s, 262144" % R_MASK, None),
          ("    addi  %s, %s, -1" % (R_MASK, R_MASK), None),
          ("    lw    %s, %d(%s)" % (R_OUT, io_off, R_EP), None),
          ("    and   %s, %s, %s" % (R_OUT, R_OUT, R_MASK), None),
          ("    lui   %s, 1048320" % R_PC, None)]
    # ---- control word: proves the dump path works in this run ----
    p += [(l, None) for l in _lui_addi(R_VAL, CONTROL)]
    emit_word(R_VAL, "control")
    # ---- t0 = -1 (0xFFFFFFFF on RV32, 0xFFFF_FFFF_FFFF_FFFF on RV64) ----
    p += [(l, None) for l in _lui_addi(R_T0, -1)]
    # ---- shift discriminator: srli(-1, 31) & 0xFF ----
    p += [("    srli  %s, %s, 31" % (R_T1, R_T0), None),
          ("    andi  %s, %s, 255" % (R_T1, R_T1), None)]
    emit_word(R_T1, "srli31")
    if variant == "mfree":
        # M-free width test: 0x10000000 doubled four times is 0x1_00000000 on RV64 and
        # 0x00000000 on RV32, so comparisons against small constants expose the width.
        # Only lui/add/sltu/sltiu are used: no M extension, no shift >= 32, nothing traps.
        p += [(l, None) for l in _lui_addi(R_T0, 0x10000000)]
        for _ in range(4):
            p.append(("    add   %s, %s, %s" % (R_T0, R_T0, R_T0), None))
        p += [("    sltu  %s, zero, %s" % (R_T1, R_T0), None)]
        emit_word(R_T1, "sltu")
        p += [("    sltiu %s, %s, 1" % (R_T1, R_T0), None)]
        emit_word(R_T1, "sltiu")
    else:
        # ---- multiply-high discriminator: mulh(-1, -1) & 0xFF ----
        p += [("    mulh  %s, %s, %s" % (R_T1, R_T0, R_T0), None),
              ("    andi  %s, %s, 255" % (R_T1, R_T1), None)]
        emit_word(R_T1, "mulh")
    # ---- informational: raw anchor pc (low 32), then image base ----
    p += [("    and   %s, %s, %s" % (R_T1, R_ANCHOR, R_MASK), None)]
    emit_word(R_T1, "anchor_pc")
    p += [(l, None) for l in _lui_addi(R_T1, code_sub)]
    p += [("    sub   %s, %s, %s" % (R_T1, R_ANCHOR, R_T1), None)]
    emit_word(R_T1, "base")
    # ---- aliveness ----
    p += [(l, None) for l in _lui_addi(R_VAL, ALIVE)]
    emit_word(R_VAL, "alive")
    # ---- padding ----
    for k in range(3):
        p += [("    addi  %s, zero, 0" % R_VAL, None)]
        emit_word(R_VAL, "pad%d" % k)
    # ---- report completion, then spin ----
    p += [(l, None) for l in _lui_addi(R_VAL, 1)]
    p += [("    sw    %s, 96(%s)" % (R_VAL, R_PC), None),
          ("1:  j     1b", None)]
    return p


def build(code_sub: int, ep_sub: int, io_off: int, variant: str = "mul") -> tuple:
    pl = plan(code_sub, ep_sub, io_off, variant)
    asm = eop.HEADER.format(code=hex(code_sub)) + "".join(l + "\n" for l, _ in pl)
    return eop._assemble(asm, code_sub), pl, asm


def check(prog: bytes, code_sub: int, pl: list, variant: str = "mul") -> dict:
    """Byte-exact self-check of the emitted program against the plan lines."""
    import capstone
    md = capstone.Cs(capstone.CS_ARCH_RISCV, capstone.CS_MODE_RISCV32)
    md.detail = True
    decoded = list(md.disasm(prog, code_sub))
    sizes = [i.size for i in decoded]
    if any(s != WORD for s in sizes) or sum(sizes) != len(prog):
        raise SelfCheckError("decode does not cover the program in 4-byte steps "
                             "(%d bytes, %d insns, sizes %s)"
                             % (len(prog), len(decoded), sorted(set(sizes))))
    real = [(l, t) for l, t in pl if not l.strip().startswith("#")]
    if len(real) != len(decoded):
        raise SelfCheckError("plan has %d instructions, bytes decode to %d"
                             % (len(real), len(decoded)))
    # every instruction must equal the assembly of its own plan line
    for k, (line, _) in enumerate(real):
        one = eop._assemble(eop.HEADER.format(code=hex(code_sub)) + line + "\n    j .\n",
                            code_sub)
        if prog[WORD * k:WORD * k + WORD] != one[:WORD]:
            raise SelfCheckError("instruction %d at %#x is %s, but the plan line %r "
                                 "assembles to %s"
                                 % (k, code_sub + WORD * k,
                                    prog[WORD * k:WORD * k + WORD].hex(), line.strip(),
                                    one[:WORD].hex()))
    # structure: exactly one anchor, first instruction, imm 0
    anchors = [i for i in decoded if i.mnemonic == "auipc"]
    if len(anchors) != 1 or anchors[0].address != code_sub or anchors[0].operands[1].imm != 0:
        raise SelfCheckError("need exactly one `auipc 0` as the first instruction, got %s"
                             % [(hex(a.address), a.op_str) for a in anchors])
    # every dump word must be stored through the tensor pointer, at 4-byte stride
    words = [(k, t) for k, (_, t) in enumerate(real) if t is not None]
    offsets = [decode_rows(decoded, k) for k, _ in words]
    want = [4 * t[1] for _, t in words]
    for (k, t), off in zip(words, offsets):
        name, idx = t
        insn = decoded[k]
        if insn.mnemonic != "sw" or insn.operands[1].mem.base != _reg_id(md, R_OUT) \
                or insn.operands[1].mem.disp != 4 * idx:
            raise SelfCheckError("word %d (%s) must be `sw ...,%d(%s)`, got %r"
                                 % (idx, name, 4 * idx, R_OUT, insn.op_str))
    if want != sorted(want) or len(set(want)) != len(want):
        raise SelfCheckError("dump words are not at increasing unique offsets: %s" % want)
    last = decoded[-2]
    if last.mnemonic != "sw" or last.operands[1].mem.disp != 96:
        raise SelfCheckError("completion write missing: %r" % last.op_str)
    if decoded[-1].mnemonic != "j":
        raise SelfCheckError("program must end in a self-jump, got %r" % decoded[-1].op_str)
    # the two discriminators must be present exactly as planned
    def _c(mn, op=None, imm=None):
        n = 0
        for i in decoded:
            if i.mnemonic != mn:
                continue
            if op is not None and (op >= len(i.operands) or i.operands[op].imm != imm):
                continue
            n += 1
        return n
    if _c("srli", 2, 31) != 1:
        raise SelfCheckError("exactly one `srli rd, rs, 31` expected (the bit-width test)")
    if variant == "mul":
        if _c("mulh") != 1:
            raise SelfCheckError("exactly one `mulh` expected (the multiply-high test)")
    else:
        # count by ENCODING: capstone renders sltu/sltiu with zero/small immediates as the
        # `snez`/`seqz` pseudo-instructions, so mnemonic matching would be wrong here
        def _fields(addr):
            w = int.from_bytes(prog[addr - code_sub:addr - code_sub + 4], "little")
            return w & 0x7F, (w >> 12) & 0x7, (w >> 25) & 0x7F
        enc = [_fields(i.address) for i in decoded]
        if enc.count((0x33, 0b011, 0x00)) != 1:
            raise SelfCheckError("the M-free variant needs exactly one sltu (opcode 0x33/"
                                 "funct3 011/funct7 0)")
        if enc.count((0x13, 0b011, 0x00)) != 1:
            raise SelfCheckError("the M-free variant needs exactly one sltiu (opcode 0x13/"
                                 "funct3 011)")
    n_mask = 1 if variant == "mfree" else 2
    if _c("andi", 2, 255) != n_mask:
        raise SelfCheckError("expected %d `andi rd, rs, 255` mask(s)" % n_mask)
    return {"instructions": len(decoded), "bytes": len(prog),
            "words": len(words), "store_offsets": offsets,
            "word_names": [t[0] for _, t in words]}


def decode_rows(decoded: list, k: int) -> int:
    return decoded[k].operands[1].mem.disp


def _reg_id(md, name: str) -> int:
    for r in range(32):
        if md.reg_name(r) == name:
            return r
    raise SelfCheckError("unknown register %r" % name)


def locate(data: bytes) -> dict:
    magic = data.find(BOOT_MAGIC)
    if magic < 0:
        raise SystemExit("no NNRV magic in the container")
    return {"magic_file": magic, "sub_base": magic - 0x10,
            "entry_base": magic - (magic - 0x10), "entry_file": magic + 0x08}


WORD_SPEC = {
    "control": (CONTROL, CONTROL,
                "the readback path works; a mismatch invalidates the whole run"),
    "srli31": (0x01, 0xFF, "significant-bit count of the all-ones constant"),
    "mulh": (0x00, 0x00,
             "signed multiply-high of (-1)*(-1) is 0 on BOTH widths: a control, not a "
             "discriminator (U-26 retracted)"),
    "sltu": (0x00, 0x01,
             "did 0x10000000 doubled four times wrap at 32 bits? (no M, no shift>=32)"),
    "sltiu": (0x01, 0x00, "complement of the same construction"),
    "anchor_pc": (None, None,
                  "informational only: absolute runtime address of our first instruction"),
    "base": (None, None, "informational only: anchor - code_sub"),
    "alive": (ALIVE, ALIVE, "the dump ran to the end"),
    "pad0": (0, 0, "padding"),
    "pad1": (0, 0, "padding"),
    "pad2": (0, 0, "padding"),
}


def expected(code_sub: int, pl: list) -> list:
    """What each dump word must be under each XLEN hypothesis, in emission order."""
    out = []
    for line, tag in pl:
        if not tag:
            continue
        name, idx = tag
        rv32, rv64, proves = WORD_SPEC[name]
        out.append({"i": idx, "name": name, "rv32": rv32, "rv64": rv64, "proves": proves})
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--out")
    ap.add_argument("--json")
    ap.add_argument("--code-sub", default="0x1502c")
    ap.add_argument("--ep-sub", default="0x70")
    ap.add_argument("--io-off", default="0x90")
    ap.add_argument("--selfcheck-only", action="store_true")
    ap.add_argument("--variant", choices=("mul", "mfree"), default="mul",
                    help="mul: srli+mulh discriminator; mfree: lui+doubling+sltu (no M, no "
                         "shift>=32)")
    ap.add_argument("--analyze", default=None)
    ap.add_argument("--build-json", default=None)
    a = ap.parse_args()
    if a.analyze:
        return analyze(a.analyze, a.build_json, a.json)

    code_sub, ep_sub, io_off = int(a.code_sub, 0), int(a.ep_sub, 0), int(a.io_off, 0)
    prog, pl, asm = build(code_sub, ep_sub, io_off, a.variant)
    v = check(prog, code_sub, pl, a.variant)
    words = expected(code_sub, pl)
    rec = {"code_sub": hex(code_sub), "ep_sub": hex(ep_sub), "io_off": hex(io_off),
           "program_bytes": len(prog), "instructions": v["instructions"],
           "variant": a.variant, "self_check": "pass", "dump_words": words,
           "store_offsets": v["store_offsets"],
           "tensor_layout": "FP16 tensor: one u32 word = 2 fp16 elements; reassemble "
                            "h[2i] | (h[2i+1] << 16)"}
    print("self-check pass: %d instructions, %d bytes, %d dump words"
          % (v["instructions"], len(prog), len(words)))
    for w in words:
        print("  w%d %-18s rv32=%-10s rv64=%-10s %s"
              % (w["i"], w["name"],
                 "-" if w["rv32"] is None else hex(w["rv32"]),
                 "-" if w["rv64"] is None else hex(w["rv64"]), w["proves"]))
    if a.selfcheck_only:
        return 0
    if not (a.model and a.out):
        raise SystemExit("--model and --out are required (or --selfcheck-only)")
    src = open(a.model, "rb").read()
    loc = locate(src)
    data = bytearray(src)
    off = loc["sub_base"] + code_sub
    if any(data[off:off + len(prog)]):
        raise SystemExit("target region is not zero-filled")
    data[off:off + len(prog)] = prog
    old = struct.unpack_from("<I", data, loc["entry_file"])[0]
    new_entry = (code_sub - loc["entry_base"]) & 0xFFFFFFFF
    struct.pack_into("<I", data, loc["entry_file"], new_entry)
    open(a.out, "wb").write(bytes(data))
    rec.update({"model": os.path.abspath(a.model), "out": os.path.abspath(a.out),
                "sub_base": hex(loc["sub_base"]), "code_file": hex(off),
                "program_sha256": hashlib.sha256(prog).hexdigest(),
                "source_sha256": hashlib.sha256(src).hexdigest(),
                "patched_sha256": hashlib.sha256(bytes(data)).hexdigest(),
                "entry": {"old": hex(old), "new": hex(new_entry)}})
    if a.json:
        json.dump(rec, open(a.json, "w"), indent=1)
    print("wrote %s (%#x bytes at file %#x, entry %#x -> %#x)"
          % (a.out, len(prog), off, old, new_entry))
    return 0


def analyze(npy: str, build_json: str, json_out: str) -> int:
    import numpy as np
    rec = json.load(open(build_json))
    words = rec["dump_words"]
    by = {w["name"]: w["i"] for w in words}
    a = np.load(npy).ravel()
    h = a.astype(np.float16).view(np.uint16)
    got, reliable = {}, {}
    for w in words:
        i = w["i"]
        lo, hi = int(h[2 * i]), int(h[2 * i + 1])
        got[i] = lo | (hi << 16)
        reliable[i] = not (0x7C00 <= lo <= 0x7FFF or 0x7C00 <= hi <= 0x7FFF)

    def v(name):
        return got[by[name]]

    def r(name):
        return reliable[by[name]]

    ok_control = r("control") and v("control") == CONTROL
    ok_alive = r("alive") and v("alive") == ALIVE
    shift32 = v("srli31") == 0x01          # the all-ones constant was 32 bits wide
    shift64 = v("srli31") == 0xFF
    if "mulh" in by:
        # `mulh` cannot discriminate: signed (-1)*(-1) = 1 has a zero upper half in both
        # widths.  This variant therefore reports the shift hint only and certifies nothing.
        rv32 = rv64 = False
        detail = {"srli31": hex(v("srli31")), "mulh": hex(v("mulh")),
                  "note": "mulh is signed multiply-high: 0 on both widths (not a "
                          "discriminator); use --variant mfree"}
        why_extra = "; this variant cannot certify XLEN"
    else:
        wrap32 = v("sltu") == 0x00 and v("sltiu") == 0x01
        wrap64 = v("sltu") == 0x01 and v("sltiu") == 0x00
        rv32 = shift32 and wrap32
        rv64 = shift64 and wrap64
        detail = {"srli31": hex(v("srli31")), "sltu": hex(v("sltu")),
                  "sltiu": hex(v("sltiu"))}
        why_extra = "" if (wrap32 or wrap64) else \
            "; the 32-bit doubling did not behave like either hypothesis"
    verdict = {
        "variant": rec.get("variant", "mul"),
        "words": {str(w["i"]): {"name": w["name"], "value": hex(got[w["i"]]),
                                "reliable": reliable[w["i"]],
                                "rv32": None if w["rv32"] is None else hex(w["rv32"]),
                                "rv64": None if w["rv64"] is None else hex(w["rv64"])}
                  for w in words},
        "control_ok": ok_control, "alive_ok": ok_alive,
        "discriminators": detail,
        "matches_rv32": rv32, "matches_rv64": rv64,
        "xl_certified": ("RV32" if rv32 and not rv64 else "RV64" if rv64 and not rv32 else None),
        "anchor_pc_low32": hex(v("anchor_pc")) if r("anchor_pc") else "unreliable",
        "image_base_low32": hex(v("base")) if r("base") else "unreliable",
    }
    if not (ok_control and ok_alive):
        verdict["xl_certified"] = None
        verdict["why"] = "control/aliveness word wrong: the run itself is invalid"
    elif verdict["xl_certified"] is None:
        verdict["why"] = "no hypothesis fits every discriminator" + why_extra
    else:
        verdict["why"] = "all discriminator(s) agree" + why_extra
    print(json.dumps(verdict, indent=1))
    if json_out:
        json.dump({"npy": npy, "build": build_json, "verdict": verdict,
                   "dump": {str(i): hex(got[i]) for i in got}}, open(json_out, "w"), indent=1)
    return 0 if verdict["xl_certified"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
