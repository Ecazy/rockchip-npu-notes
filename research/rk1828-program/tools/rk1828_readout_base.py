#!/usr/bin/env python3
"""Certify the runtime image base and compare the two mailbox address forms (R26 / U-23).

Why (reviewer R26 P2): the vendor command program reaches the mailbox epilogue
(`0x1C`/`0x20`/`0x2C`) through `auipc` + constant, i.e. **image_base + 0x10**, while our
faithful rebuild used plain ABSOLUTE `0x1C`/`0x20`/`0x2C`.  The two coincide only if the
runtime loads the sub-image at base 0 -- an unverified premise.  This program measures it
instead of assuming it.

Design (rewritten after U-23, where a mis-anchored `auipc` made every readout land on
address 0 and produced ten zeros that *looked* like evidence):

  * there is exactly ONE `auipc`, and it is the FIRST instruction, so its pc is `code_sub`
    by construction (no source-line counting, which `li` expansion breaks);
  * every other address is derived from that one anchor, so the program never hardcodes an
    absolute image address;
  * the program is straight-line (no branches), so a symbolic replay of the decoded bytes
    can compute, for every pointer, `coef*image_base + constant` exactly.  `check()` does
    that from the EMITTED BYTES with capstone and refuses to produce a model unless every
    pointer lands where the plan says.  The plan states semantics only; the encodings are
    recomputed from bytes, which is what catches an anchor/delta mistake.

What the 20 dump words prove (tensor is FP16, so one u32 word = two fp16 elements; the
analysis reassembles `h[2i] | h[2i+1]<<16`):

  w0..w3     absolute reads of our OWN code words at sub offsets 0, 4, 16 and the last word.
             If the image sits at base 0 these must equal the patched bytes; if it sits
             elsewhere they read unrelated DDR (the file there is zero-filled).
  w4..w9     absolute reads at 0x10, 0x1C, 0x20, 0x2C, 0x04, 0x70.
  w10..w13   image-relative reads: image_base + 0x10/0x1C/0x20/0x2C.
  w14        echo of a sentinel written through image_base + scratch_sub.
  w15        absolute read at scratch_sub: equals the sentinel iff the image base is 0.
  w16        aliveness marker.
  w17..w19   zeros (padding so a short dump cannot alias the marker).

Usage:
  python3 rk1828_readout_base.py --model m.rknn --out o.rknn --json b.json \
      [--code-sub 0x1502c] [--ep-sub 0x70] [--io-off 0x90] [--scratch-sub 0x1802c]
  python3 rk1828_readout_base.py --selfcheck-only [same selection flags]
  python3 rk1828_readout_base.py --analyze out.npy --build-json b.json [--json a.json]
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
SENTINEL = 0xC0DEF00D
ALIVE = 0x5A5A5A5A
PC_BLOCK = 0xFFF00000
MB_BASE = 0x10

# register plan (4-byte instructions only; no `li`, so no assembler expansion)
R_ANCHOR, R_TMP, R_EP, R_MB = "t2", "t3", "a1", "a6"
R_OUT, R_VAL, R_ADDR, R_MASK, R_PC = "a0", "t1", "t0", "a5", "t4"


class SelfCheckError(RuntimeError):
    """The emitted bytes do not implement the declared readout plan."""


# ----------------------------------------------------------------------------- encodings
def _lui_addi(rd: str, value: int) -> list[str]:
    """`lui`+`addi` pair whose 32-bit sum is `value` (mod 2**32)."""
    d = value & 0xFFFFFFFF
    hi = ((d + 0x800) >> 12) & 0xFFFFF
    lo = d - ((hi << 12) & 0xFFFFFFFF)
    lo = ((lo & 0xFFF) ^ 0x800) - 0x800
    return ["    lui   %s, %d" % (rd, hi), "    addi  %s, %s, %d" % (rd, rd, lo)]


def _fit(disp: int) -> bool:
    return -2048 <= disp <= 2047


def plan_words(prog_len_is_known: bool = True) -> list[tuple]:
    """Semantics of the dump, in tensor-word order.  No encodings here on purpose."""
    return [
        ("base", None),              # w0 = auipc_pc - code_sub  == image base, MEASURED
        ("code", 0), ("code", 4), ("code", 16), ("code", "last"),
        ("abs", 0x10), ("abs", 0x1C), ("abs", 0x20), ("abs", 0x2C),
        ("abs", 0x04), ("abs", 0x70),
        ("rel", 0x10), ("rel", 0x1C), ("rel", 0x20), ("rel", 0x2C),
        ("sentinel", None),          # store through image_base + scratch_sub (no word)
        ("rel", "scratch"), ("abs", "scratch"),
        ("const", ALIVE),
        ("pad", 0), ("pad", 0), ("pad", 0),
    ]


def emit(code_sub: int, ep_sub: int, io_off: int, scratch_sub: int,
         last_word_addr: int, first_nop: bool = False) -> tuple[list[str], list[tuple]]:
    plan = plan_words()
    L = ["    addi  t5, zero, 0                 # U-23 regression fixture: anchor is NOT first"
         ] if first_nop else []
    L += [
        "    # ---- anchor: pc == code_sub, so the value is image_base + code_sub ----",
        "    auipc %s, 0" % R_ANCHOR,
    ]
    L += _lui_addi(R_TMP, ep_sub - code_sub)
    L.append("    add   %s, %s, %s                 # a1 = image_base + %#x (exec_params)"
             % (R_EP, R_ANCHOR, R_TMP, ep_sub))
    L += _lui_addi(R_TMP, MB_BASE - code_sub)
    L.append("    add   %s, %s, %s                 # a6 = image_base + %#x (vendor mailbox)"
             % (R_MB, R_ANCHOR, R_TMP, MB_BASE))
    L += ["    lui   %s, 262144" % R_MASK,
          "    addi  %s, %s, -1                 # mask 0x3fffffff" % (R_MASK, R_MASK),
          "    lw    %s, %d(%s)                 # output tensor pointer (exec_params)" % (R_OUT, io_off, R_EP),
          "    and   %s, %s, %s" % (R_OUT, R_OUT, R_MASK),
          "    lui   %s, 1048320                # 0xfff00000 completion block" % R_PC]

    def load_abs(addr: int) -> None:
        L.extend(_lui_addi(R_ADDR, addr))
        L.append("    lw    %s, 0(%s)                 # absolute %#x" % (R_VAL, R_ADDR, addr & 0xFFFFFFFF))

    def load_rel(rel: int) -> None:
        """Read image_base + rel, using the mailbox register when the offset fits."""
        if _fit(rel - MB_BASE):
            L.append("    lw    %s, %d(%s)                 # image_base + %#x"
                     % (R_VAL, rel - MB_BASE, R_MB, rel))
            return
        L.extend(_lui_addi(R_ADDR, rel - code_sub))
        L.append("    add   %s, %s, %s" % (R_ADDR, R_ANCHOR, R_ADDR))
        L.append("    lw    %s, 0(%s)                 # image_base + %#x" % (R_VAL, R_ADDR, rel))

    off = 0
    for item in plan:
        kind, arg = item
        if kind == "sentinel":
            L.extend(_lui_addi(R_ADDR, scratch_sub - code_sub))
            L.append("    add   %s, %s, %s                 # image_base + %#x"
                     % (R_ADDR, R_ANCHOR, R_ADDR, scratch_sub))
            L.extend(_lui_addi(R_VAL, SENTINEL))
            L.append("    sw    %s, 0(%s)                 # sentinel, image-relative only"
                     % (R_VAL, R_ADDR))
            continue
        if kind == "base":
            # the anchor's value is image_base + code_sub by definition of the anchor pc, so
            # subtracting code_sub yields image_base exactly -- unlike "the magic appears at
            # image_base+0x10", which holds at EVERY base and therefore proves nothing
            # (reviewer R41 P2-1).
            L.extend(_lui_addi(R_ADDR, code_sub))
            L.append("    sub   %s, %s, %s                 # image base, MEASURED"
                     % (R_VAL, R_ANCHOR, R_ADDR))
        elif kind == "code":
            load_abs(last_word_addr if arg == "last" else code_sub + arg)
        elif kind == "abs":
            load_abs(scratch_sub if arg == "scratch" else arg)
        elif kind == "rel":
            load_rel(scratch_sub if arg == "scratch" else arg)
        elif kind == "const":
            L.extend(_lui_addi(R_VAL, arg))
        elif kind == "pad":
            L.append("    addi  %s, zero, 0" % R_VAL)
        else:
            raise SystemExit("unknown plan item %r" % (item,))
        L.append("    sw    %s, %d(%s)                 # w%d" % (R_VAL, off, R_OUT, off // WORD))
        off += WORD
    L += ["    # ---- report completion UNCONDITIONALLY: this run is a diagnostic carrier ----"]
    L += _lui_addi(R_VAL, 1)
    L.append("    sw    %s, 96(%s)                 # PC+0x60 = 1" % (R_VAL, R_PC))
    L.append("1:  j     1b")
    return L, plan


def build(code_sub: int, ep_sub: int, io_off: int, scratch_sub: int,
          first_nop: bool = False) -> tuple[bytes, dict]:
    """Assemble twice: the last code word's address depends on the program length."""
    asm1 = eop.HEADER.format(code=hex(code_sub)) + \
        "\n".join(emit(code_sub, ep_sub, io_off, scratch_sub, code_sub, first_nop)[0]) + "\n"
    prog1 = eop._assemble(asm1, code_sub)
    last = code_sub + len(prog1) - WORD
    lines, plan = emit(code_sub, ep_sub, io_off, scratch_sub, last, first_nop)
    asm = eop.HEADER.format(code=hex(code_sub)) + "\n".join(lines) + "\n"
    prog = eop._assemble(asm, code_sub)
    if len(prog) != len(prog1):
        raise SelfCheckError("program length changed between passes (%d -> %d)"
                             % (len(prog1), len(prog)))
    return prog, {"plan": plan, "asm": asm, "last_word_addr": last}


# ----------------------------------------------------------------------------- self-check
def _eff(base, disp: int):
    """Effective address of a load/store as ('rel', off) | ('abs', addr) | ('dyn', tag, d)."""
    if base is None:
        return ("dyn", ("opaque",), disp)
    if base[0] == "aff":
        kind = "rel" if base[1] == 1 else "abs"
        return (kind, (base[2] + disp) & 0xFFFFFFFF)
    return ("dyn", base[1], disp)


def _const_of(v):
    if v is not None and v[0] == "aff" and v[1] == 0:
        return v[2]
    return None


def decode(prog: bytes, code_sub: int) -> dict:
    """Symbolically replay the emitted bytes: every register becomes coef*base + const."""
    import capstone
    md = capstone.Cs(capstone.CS_ARCH_RISCV, capstone.CS_MODE_RISCV32)
    md.detail = True
    rn = md.reg_name
    regs = {"zero": ("aff", 0, 0)}
    out = {"anchors": [], "loads": [], "stores": [], "jumps": [], "sizes": []}
    for insn in md.disasm(prog, code_sub):
        mn, ops = insn.mnemonic, insn.operands
        out["sizes"].append(insn.size)
        if mn == "auipc":
            rd, imm = rn(ops[0].reg), ops[1].imm
            regs[rd] = ("aff", 1, (insn.address + imm) & 0xFFFFFFFF)
            out["anchors"].append({"pc": insn.address, "reg": rd, "imm": imm})
        elif mn == "lui":
            regs[rn(ops[0].reg)] = ("aff", 0, (ops[1].imm << 12) & 0xFFFFFFFF)
        elif mn == "addi":
            rd, rs, imm = rn(ops[0].reg), rn(ops[1].reg), ops[2].imm
            v = regs.get(rs)
            regs[rd] = ("aff", v[1], (v[2] + imm) & 0xFFFFFFFF) if v and v[0] == "aff" \
                else ("val", ("bump", None if v is None else v[1], imm))
        elif mn in ("add", "sub"):
            rd = rn(ops[0].reg)
            v1, v2 = regs.get(rn(ops[1].reg)), regs.get(rn(ops[2].reg))
            if v1 and v2 and v1[0] == "aff" and v2[0] == "aff":
                coef = v1[1] + v2[1] if mn == "add" else v1[1] - v2[1]
                const = v1[2] + v2[2] if mn == "add" else v1[2] - v2[2]
                if coef not in (0, 1):
                    raise SelfCheckError("register %s carries %d image-base terms "
                                         "(offsets cancel or vanish; cannot certify)" % (rd, coef))
                regs[rd] = ("aff", coef, const & 0xFFFFFFFF)
            else:
                regs[rd] = ("val", ("arith", mn, None if v1 is None else v1[1],
                                    None if v2 is None else v2[1]))
        elif mn == "mv":                      # capstone renders `addi rd, rs, 0` as `mv`
            regs[rn(ops[0].reg)] = regs.get(rn(ops[1].reg))
        elif mn == "nop":
            pass
        elif mn == "and":
            rd = rn(ops[0].reg)
            regs[rd] = ("val", ("masked", regs.get(rn(ops[1].reg)) or ("val", ("opaque",))))
        elif mn in ("lw", "lb", "lh", "lbu", "lhu"):
            base = regs.get(rn(ops[1].mem.base))
            eff = _eff(base, ops[1].mem.disp)
            out["loads"].append(eff)
            regs[rn(ops[0].reg)] = ("val", ("load", eff))
        elif mn in ("sw", "sb", "sh"):
            base = regs.get(rn(ops[1].mem.base))
            out["stores"].append({"eff": _eff(base, ops[1].mem.disp),
                                  "src": regs.get(rn(ops[0].reg))})
        elif mn == "j":
            out["jumps"].append(insn.address + ops[0].imm)
        else:
            raise SelfCheckError("unexpected instruction %r at %#x" % (insn.mnemonic, insn.address))
    out["n_insn"] = len(out["sizes"])
    out["end"] = code_sub + len(prog)
    return out


def check(prog: bytes, code_sub: int, ep_sub: int, io_off: int, scratch_sub: int,
          plan: list[tuple], last_word_addr: int) -> dict:
    """Compare the bytes' semantics against the plan.  Raises on the first disagreement."""
    d = decode(prog, code_sub)
    if len(d["sizes"]) != len(prog) // WORD or any(s != WORD for s in d["sizes"]):
        raise SelfCheckError("not a pure 4-byte program: %d bytes, %d instructions, sizes %s"
                             % (len(prog), len(d["sizes"]), sorted(set(d["sizes"]))))
    if len(d["anchors"]) != 1:
        raise SelfCheckError("expected exactly one auipc anchor, found %d" % len(d["anchors"]))
    a = d["anchors"][0]
    if a["pc"] != code_sub or a["imm"] != 0:
        raise SelfCheckError("anchor is at %#x (want %#x) with imm %d (want 0)"
                             % (a["pc"], code_sub, a["imm"]))
    if d["jumps"] != [d["end"] - WORD]:
        raise SelfCheckError("program must end in a self-jump at %#x, got %s"
                             % (d["end"] - WORD, [hex(j) for j in d["jumps"]]))

    # ---- expectation, derived from the plan's semantics (never from the encodings) ----
    ptr_tag = ("masked", ("val", ("load", ("rel", (ep_sub + io_off) & 0xFFFFFFFF))))
    want_loads = [("rel", (ep_sub + io_off) & 0xFFFFFFFF)]
    want_stores = []          # ("tensor", off) | ("sentinel",) | ("done",)
    base_offsets = set()      # tensor offsets whose stored value must be (1*image_base + 0)
    n_words = 0
    for kind, arg in plan:
        if kind == "code":
            want_loads.append(("abs", (last_word_addr if arg == "last" else code_sub + arg) & 0xFFFFFFFF))
        elif kind == "abs":
            want_loads.append(("abs", (scratch_sub if arg == "scratch" else arg) & 0xFFFFFFFF))
        elif kind == "rel":
            want_loads.append(("rel", (scratch_sub if arg == "scratch" else arg) & 0xFFFFFFFF))
        elif kind == "sentinel":
            want_stores.append(("sentinel",))
        elif kind in ("base", "const", "pad"):
            pass
        else:
            raise SelfCheckError("unknown plan item %r" % ((kind, arg),))
        if kind != "sentinel":
            if kind == "base":
                base_offsets.add(n_words * WORD)
            want_stores.append(("tensor", n_words * WORD))
            n_words += 1
    want_stores.append(("done",))

    if d["loads"] != want_loads:
        diff = [(i, want_loads[i], d["loads"][i] if i < len(d["loads"]) else None)
                for i in range(max(len(want_loads), len(d["loads"])))
                if (want_loads[i] if i < len(want_loads) else None)
                != (d["loads"][i] if i < len(d["loads"]) else None)]
        raise SelfCheckError("load addresses disagree with the plan (%d want / %d got): %s"
                             % (len(want_loads), len(d["loads"]), diff[:4]))

    stores = d["stores"]
    if len(stores) != len(want_stores):
        raise SelfCheckError("expected %d stores, decoded %d" % (len(want_stores), len(stores)))
    for k, (want, got) in enumerate(zip(want_stores, stores)):
        eff, src = got["eff"], _const_of(got["src"])
        if want[0] == "tensor":
            if eff != ("dyn", ptr_tag, want[1]):
                raise SelfCheckError("store #%d must be word %d through the tensor pointer, got %r"
                                     % (k, want[1] // WORD, eff))
            if want[1] in base_offsets and got["src"] != ("aff", 1, 0):
                raise SelfCheckError("word %d must carry the MEASURED image base "
                                     "(1*image_base + 0), got %r"
                                     % (want[1] // WORD, got["src"]))
        elif want[0] == "sentinel":
            if eff != ("rel", scratch_sub & 0xFFFFFFFF) or src != SENTINEL:
                raise SelfCheckError("sentinel store must be %#x through image_base+%#x, got %r / %s"
                                     % (SENTINEL, scratch_sub, eff,
                                        None if src is None else hex(src)))
        else:
            if eff != ("abs", (PC_BLOCK + 96) & 0xFFFFFFFF) or src != 1:
                raise SelfCheckError("completion write must be 1 -> %#x, got %r / %s"
                                     % (PC_BLOCK + 96, eff, None if src is None else hex(src)))
    return {"anchors": d["anchors"], "loads": d["loads"], "n_insn": d["n_insn"],
            "n_words": n_words, "tensor_store_offsets": list(range(0, n_words * WORD, WORD)),
            "stores": [{"eff": got["eff"], "src_const": (None if _const_of(got["src"]) is None
                                                         else hex(_const_of(got["src"])))}
                       for got in stores]}


# ----------------------------------------------------------------------------- container
def locate(data: bytes) -> dict:
    magic = data.find(BOOT_MAGIC)
    if magic < 0:
        raise SystemExit("no NNRV magic in the container")
    sub = magic - 0x10
    return {"magic_file": magic, "sub_base": sub, "entry_base": magic - sub,
            "entry_file": magic + 0x08}


def expected_words(plan, code_sub, scratch_sub, last_word_addr, prog) -> list[dict]:
    """Offline expectation for each dump word (the plan, annotated with what proves what)."""
    words, i = [], 0
    for kind, arg in plan:
        if kind == "sentinel":
            words.append({"i": None, "kind": "store", "note": "sentinel sw through image_base+%#x"
                          % scratch_sub})
            continue
        w = {"i": i, "kind": kind, "tag": None}
        if kind == "base":
            w.update(note="image base = auipc_pc - code_sub (measured, not inferred)",
                     expect="0x0", prove="0 => image loaded at sub 0; else the runtime base")
            w["tag"] = "base"
        elif kind == "code":
            addr = last_word_addr if arg == "last" else code_sub + arg
            off = addr - code_sub
            w["tag"] = "code%d" % (i - 1)
            w.update(note="absolute read of our own code word at sub %#x" % addr,
                     expect=hex(struct.unpack_from("<I", prog, off)[0]),
                     prove="image_base == 0")
        elif kind == "abs":
            w["tag"] = ("abs_scratch" if arg == "scratch" else "abs_%#x" % arg)
            w.update(note="absolute read at %#x" % (scratch_sub if arg == "scratch" else arg),
                     expect=None)
        elif kind == "rel":
            rel = scratch_sub if arg == "scratch" else arg
            w["tag"] = ("sentinel_echo" if arg == "scratch" else "rel_%#x" % arg)
            w.update(note="image-relative read at image_base+%#x" % rel, expect=None)
        elif kind == "const":
            w["tag"] = "alive"
            w.update(note="aliveness marker", expect=hex(arg), prove="dump ran")
        elif kind == "pad":
            w["tag"] = "pad"
            w.update(note="zero padding", expect="0x0")
        if kind == "rel" and arg == "scratch":
            w.update(expect=hex(SENTINEL), prove="image-relative write visible at image_base+%#x" % scratch_sub)
        if kind == "abs" and arg == "scratch":
            w.update(expect=hex(SENTINEL), prove="absolute twin aliases the image-relative write "
                                                 "=> image_base == 0")
        words.append(w)
        i += 1
    return words


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--out")
    ap.add_argument("--json")
    ap.add_argument("--code-sub", default="0x1502c")
    ap.add_argument("--ep-sub", default="0x70")
    ap.add_argument("--io-off", default="0x90")
    ap.add_argument("--scratch-sub", default="0x1802c")
    ap.add_argument("--selfcheck-only", action="store_true")
    ap.add_argument("--analyze", default=None)
    ap.add_argument("--build-json", default=None)
    ap.add_argument("--first-nop", action="store_true",
                    help="regression fixture ONLY: emit a nop before the anchor to reproduce U-23")
    a = ap.parse_args()

    if a.analyze:
        return analyze(a.analyze, a.build_json, a.json)

    code_sub = int(a.code_sub, 0)
    ep_sub = int(a.ep_sub, 0)
    io_off = int(a.io_off, 0)
    scratch_sub = int(a.scratch_sub, 0)
    prog, meta = build(code_sub, ep_sub, io_off, scratch_sub, a.first_nop)
    v = check(prog, code_sub, ep_sub, io_off, scratch_sub, meta["plan"], meta["last_word_addr"])
    words = expected_words(meta["plan"], code_sub, scratch_sub, meta["last_word_addr"], prog)
    rec = {"code_sub": hex(code_sub), "ep_sub": hex(ep_sub), "io_off": hex(io_off),
           "scratch_sub": hex(scratch_sub), "program_bytes": len(prog),
           "instructions": v["n_insn"], "words": len(words) - 1,
           "self_check": "pass", "anchor": {"pc": hex(v["anchors"][0]["pc"]),
                                            "reg": v["anchors"][0]["reg"]},
           "loads": [[e[0]] + [hex(x) for x in e[1:]] for e in v["loads"]],
           "dump_words": words,
           "code_words": [hex(struct.unpack_from("<I", prog, 4 * i)[0])
                          for i in range(len(prog) // 4)],
           "tensor_layout": "FP16 tensor: one u32 word = 2 fp16 elements; reassemble "
                            "h[2i] | (h[2i+1] << 16)"}
    print("self-check pass: %d instructions, %d bytes, anchor at %#x, %d dump words"
          % (v["n_insn"], len(prog), v["anchors"][0]["pc"], len(words) - 1))
    for w in words:
        if w["i"] is None:
            print("      - %s" % w["note"])
        else:
            print("  w%-2d %#04x -> %s" % (w["i"], 4 * w["i"], w["note"]))
    if a.selfcheck_only:
        return 0
    if not (a.model and a.out):
        raise SystemExit("--model and --out are required (or use --selfcheck-only)")
    src = open(a.model, "rb").read()
    loc = locate(src)
    data = bytearray(src)
    off = loc["sub_base"] + code_sub
    if off + len(prog) > len(data):
        raise SystemExit("program does not fit in the container")
    if any(data[off:off + len(prog)]):
        raise SystemExit("target region is not zero-filled")
    data[off:off + len(prog)] = prog
    old = struct.unpack_from("<I", data, loc["entry_file"])[0]
    new_entry = (code_sub - loc["entry_base"]) & 0xFFFFFFFF
    struct.pack_into("<I", data, loc["entry_file"], new_entry)
    open(a.out, "wb").write(bytes(data))
    rec.update({"model": os.path.abspath(a.model), "out": os.path.abspath(a.out),
                "sub_base": hex(loc["sub_base"]), "magic_file": hex(loc["magic_file"]),
                "code_file": hex(off), "program_sha256": hashlib.sha256(prog).hexdigest(),
                "source_sha256": hashlib.sha256(src).hexdigest(),
                "patched_sha256": hashlib.sha256(bytes(data)).hexdigest(),
                "entry": {"old": hex(old), "new": hex(new_entry),
                          "entry_base": hex(loc["entry_base"])}})
    if a.json:
        json.dump(rec, open(a.json, "w"), indent=1)
    print("wrote %s (%#x bytes program at file %#x, entry %#x -> %#x)"
          % (a.out, len(prog), off, old, new_entry))
    return 0


# ----------------------------------------------------------------------------- analysis
def analyze(npy: str, build_json: str, json_out: str) -> int:
    """Decode the FP16-packed dump and state what the *measured* image base implies.

    The base is word 0 -- `auipc_pc - code_sub` -- so it needs no assumption.  The remaining
    words are cross-checks of that number, not evidence for it: the code-word reads must
    match the patched bytes exactly when the base is 0 and fail to when it is not, and the
    absolute twin of the image-relative sentinel must alias it only when the base is 0.
    """
    import numpy as np
    rec = json.load(open(build_json))
    words = [w for w in rec["dump_words"] if w["i"] is not None]
    by = {w.get("tag"): w for w in words if w.get("tag")}
    a = np.load(npy).ravel()
    h = a.astype(np.float16).view(np.uint16)          # FP16 tensor: 2 elements per u32
    got, reliable = {}, {}
    for w in words:
        i = w["i"]
        lo, hi = int(h[2 * i]), int(h[2 * i + 1])
        got[i] = lo | (hi << 16)
        # fp16 denormals round-trip exactly; NaN/Inf halves destroy the word
        reliable[i] = not (0x7C00 <= lo <= 0x7FFF or 0x7C00 <= hi <= 0x7FFF)

    def val(tag):
        return got[by[tag]["i"]]

    base = val("base")
    code_ok = 0
    for t in ("code0", "code1", "code2", "code3"):
        w = by[t]
        if w.get("expect") is not None and reliable[w["i"]] and got[w["i"]] == int(w["expect"], 16):
            code_ok += 1
    alias = (val("sentinel_echo") == SENTINEL) and (val("abs_scratch") == SENTINEL)
    zero = base == 0
    consistent = (code_ok == 4 and alias) if zero else (code_ok == 0 and not alias)
    pairs = {}
    for off in ("0x10", "0x1c", "0x20", "0x2c"):
        if "abs_" + off in by and "rel_" + off in by:
            pairs["%s" % off] = {"abs": hex(val("abs_" + off)),
                                 "rel": hex(val("rel_" + off)),
                                 "equal": val("abs_" + off) == val("rel_" + off)}
    verdict = {
        "image_base_measured": hex(base),
        "image_base_is_zero": zero,
        "vendor_mailbox_absolute": {k: hex(base + v) for k, v in
                                    (("0x1c", 0x1C), ("0x20", 0x20), ("0x2c", 0x2C))},
        "code_words_matching": code_ok,
        "sentinel_echo": hex(val("sentinel_echo")),
        "abs_scratch": hex(val("abs_scratch")),
        "absolute_twin_aliases_image": alias,
        "consistent_with_no_assumption": consistent,
        "abs_vs_rel_mailbox": pairs,
        "values": {t: hex(val(t)) for t in sorted(by) if t not in ("pad",)},
        "unreliable": [i for i, r in reliable.items() if not r],
        "alive": hex(val("alive")) == hex(ALIVE),
    }
    print(json.dumps(verdict, indent=1))
    if json_out:
        json.dump({"npy": npy, "build": build_json, "verdict": verdict,
                   "dump": {str(i): hex(got[i]) for i in got}}, open(json_out, "w"), indent=1)
    return 0 if consistent else 1


if __name__ == "__main__":
    raise SystemExit(main())
