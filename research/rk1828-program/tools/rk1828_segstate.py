#!/usr/bin/env python3
"""Cross-segment register state at wait boundaries (read-only, linear).

Segments are delimited by `csrr ..., 0x7D0` occurrences. For each segment this
reports which registers are read before being written (carried in) — i.e. the
state that must survive the previous segment. These are *linear-order candidates*:
the boundaries are not control-flow certified, and carried-in registers may be set
by code outside the analysed range.
"""
from __future__ import annotations
import argparse, json, re, sys
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import rk1828_command_scan as base  # noqa: E402

REGS = {"zero","ra","sp","gp","tp","fp","t0","t1","t2","t3","t4","t5","t6",
        "s0","s1","s2","s3","s4","s5","s6","s7","s8","s9","s10","s11",
        "a0","a1","a2","a3","a4","a5","a6","a7"} | {"x%d" % i for i in range(32)}
W = r"\b([a-z][a-z0-9]*)\b"
READ_OPS = ("add", "addi", "addiw", "sub", "and", "andi", "or", "ori", "xor", "xori",
            "sll", "slli", "srl", "srli", "sra", "srai", "mul", "slt", "slti", "sltu",
            "lw", "sw", "sh", "sb", "beq", "bne", "beqz", "bnez", "blt", "bge", "bgt",
            "ble", "jalr", "csrr", "vsetvli", "vsetivli")

BRANCH = {"beq","bne","beqz","bnez","blt","bge","bgt","ble","bltu","bgeu","beqz"}
STORE = {"sw","sh","sb","vse32.v","vse16.v","vse8.v"}
NO_DEST = BRANCH | STORE | {"bnez","j","jr","ret","nop","wfi","fence"}


def _regs(text):
    return {g for g in re.findall(W, text) if g in REGS and g != "zero"}


def _split(ins):
    """Return (dest, sources, implicit_reads) per instruction semantics."""
    m, ops = ins["mnemonic"], ins["ops"]
    parts = [p.strip() for p in ops.split(",")] if ops else []
    dest, srcs, implicit = None, set(), set()

    if m == "ret":
        implicit.add("ra")                # ret == jalr x0, 0(ra)
    elif m == "jr":
        srcs = _regs(ops)                 # jr rs -> reads rs, writes x0 (no link)
        dest = None
    elif m in ("jal", "call", "tail"):
        # direct jump: writes the link register (ra when implicit), reads no link value
        dest = parts[0] if (len(parts) > 1 and parts[0] in REGS) else "ra"
        srcs = _regs(",".join(parts[1:])) if len(parts) > 1 and parts[0] in REGS else set()
    elif m == "jalr":
        # jalr rd, imm(rs1) | jalr rs1 (== jr rs1)
        if len(parts) >= 2 and parts[0] in REGS:
            dest = parts[0]
            srcs = _regs(",".join(parts[1:]))     # base read BEFORE the link write
        else:
            # single-operand `jalr imm(rs1)` == jalr ra, imm(rs1): implicit link write
            # to ra, base read first.  (`jr rs1` is a *different* mnemonic.)
            dest = "ra"
            srcs = _regs(ops)
    elif m in BRANCH:
        srcs = _regs(ops)                 # every register operand is read
    elif m in STORE:
        srcs = _regs(ops)                 # no register destination
    elif m == "csrr":
        dest = parts[0] if parts and parts[0] in REGS else None
        srcs = _regs(",".join(parts[1:]))     # destination position is not a read
    elif m == "lw":
        dest = parts[0] if parts and parts[0] in REGS else None
        srcs = _regs(",".join(parts[1:]))     # base register (may equal dest: read first)
    elif m in ("vsetvli", "vsetivli", "vse32.v", "vle32.v"):
        dest = None if m in STORE else (parts[0] if parts and parts[0] in REGS else None)
        srcs = _regs(ops)
    else:
        dest = parts[0] if parts and parts[0] in REGS else None
        # sources are the operands after the destination position; a register that
        # also appears as a source (e.g. `addi a0,a0,16`) IS read
        srcs = _regs(",".join(parts[1:]))
    return dest, srcs, implicit


def analyse(insns):
    segs = [{"index": 0, "start": insns[0]["pc"] if insns else 0,
             "written": set(), "carried": set()}]
    boundaries = 0
    undecoded = 0
    for ins in insns:
        if ins["unknown"]:
            undecoded += 1
            continue
        m, ops = ins["mnemonic"], ins["ops"]
        parts = [p.strip() for p in ops.split(",")] if ops else []
        is_boundary = (m == "csrr" and len(parts) == 2
                       and base._imm(parts[1]) == base.POLL_CSR)
        if is_boundary:
            # the boundary instruction belongs to the NEW segment
            boundaries += 1
            segs.append({"index": len(segs), "start": ins["pc"],
                         "written": set(), "carried": set()})
        cur = segs[-1]
        dest, srcs, implicit = _split(ins)
        for r in srcs | implicit:
            if r not in cur["written"]:
                cur["carried"].add(r)
        if dest:
            cur["written"].add(dest)
    out = [{"index": sg["index"], "start": hex(sg["start"]),
            "carried_in": sorted(sg["carried"]), "written": sorted(sg["written"])}
           for sg in segs]
    return out, boundaries, undecoded


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True); ap.add_argument("--json", default=None)
    a = ap.parse_args()
    s, e = int(a.start, 0), int(a.end, 0)
    data = open(a.model, "rb").read()
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        text = base.disassemble_llvm(data[s:e], s, td)
    insns, _ = base.parse_llvm(text)
    segs, boundaries, undecoded = analyse(insns)
    inter = None
    for sg in segs[1:]:
        c = set(sg["carried_in"])
        inter = c if inter is None else (inter & c)
    out = {"model": a.model, "code": [hex(s), hex(e)],
           "poll_boundaries": boundaries, "intervals": len(segs),
           "undecoded_instructions": undecoded,
           "live_in_intersection_over_post_boundary_intervals": sorted(inter or []),
           "note": ("linear-order candidates only. The intersection is over intervals "
                    "after the first boundary; it does NOT prove a register is written "
                    "once, nor that its value is unchanged across boundaries. Boundaries "
                    "are wait points, not control-flow certified task boundaries."),
           "per_segment": segs}
    print(json.dumps({k: out[k] for k in ("poll_boundaries", "intervals",
           "live_in_intersection_over_post_boundary_intervals", "note")}, indent=1))
    if a.json:
        open(a.json, "w").write(json.dumps(out, indent=1) + "\n")

if __name__ == "__main__":
    main()
