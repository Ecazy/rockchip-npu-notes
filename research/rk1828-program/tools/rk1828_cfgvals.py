#!/usr/bin/env python3
"""Forward constant propagation over the RKNN3 command program's CFG.

Why: the per-task register groups are emitted inline, one body per task, and the
compiler *carries* table-pointer registers (`s7`, `s10`, `s11`, `ra`) across
bodies that share an identical table slot.  A linear scan clears those registers
at every branch and then reports the group's source as unresolvable -- or worse,
attributes a stale value to it.  This module resolves them properly:

  * successors come from the decoded branch/jump targets (fallthrough for
    conditional branches and for calls, so post-call code stays reachable);
  * merge is meet-style: a register keeps a value only if *every* predecessor
    agrees on it, otherwise it becomes unknown;
  * a call clobbers the caller-saved set, so nothing leaks across it;
  * `ret` / `jr` end the path.

Privacy of provenance: every known value carries the pc and the expression that
established it, so a "carried" value is visible as such instead of looking like
a local definition.

Static only: nothing is executed.
"""

from __future__ import annotations

import re
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
import rk1828_command_scan as base  # noqa: E402

CALLER_SAVED = ("ra", "a0", "a1", "a2", "a3", "a4", "a5",
                "t0", "t1", "t2", "t3", "t4", "t5", "t6")
BRANCHES = ("beq", "bne", "beqz", "bnez", "blt", "bge", "bltu", "bgeu",
            "bgt", "ble", "bgtu", "bleu")
JUMPS = ("j", "jal")
BRANCH_TARGET_RE = re.compile(r"^(?:0x)?([0-9a-f]+)(?:\s*<|\s*$)")
TWO_OPERAND_CONST = ("slli", "srli", "srai")


class Value:
    """A statically known integer plus the pc/expression that established it."""

    __slots__ = ("value", "expr", "pc")

    def __init__(self, value: int, expr: str, pc: int):
        self.value = value & 0xFFFFFFFF
        self.expr = expr
        self.pc = pc

    def __eq__(self, other) -> bool:
        return isinstance(other, Value) and self.value == other.value

    def __hash__(self) -> int:
        return hash(self.value)

    def __repr__(self) -> str:
        return "0x%x@0x%x(%s)" % (self.value, self.pc, self.expr)


def _target(ops: str) -> int | None:
    """Branch/jump targets are the *last* operand (`beqz t1, 0x10c`)."""
    if not ops:
        return None
    m = BRANCH_TARGET_RE.match(ops.split(",")[-1].strip())
    return int(m.group(1), 16) if m else None


def _parse_ops(ops: str) -> list[str]:
    return [p.strip() for p in ops.split(",")] if ops else []


def _reg_first(ops: str) -> str:
    parts = _parse_ops(ops)
    return parts[0] if parts and re.fullmatch(r"\w+", parts[0]) else ""


ZERO = "zero"


def _lookup(state: dict, reg: str) -> Value | None:
    """Register read.  `zero` is a hardwired constant, never a tracked value."""
    if reg == ZERO:
        return Value(0, "zero", -1)
    return state.get(reg)


class Program:
    """Decoded instruction stream indexed by pc, with CFG edges."""

    def __init__(self, insns: list[dict]):
        self.by_pc = {i["pc"]: i for i in insns if not i["unknown"]}
        self.pcs = sorted(self.by_pc)
        self.next_pc = {p: (self.pcs[k + 1] if k + 1 < len(self.pcs) else None)
                        for k, p in enumerate(self.pcs)}
        self.unknown_pcs = [i["pc"] for i in insns if i["unknown"]]
        self.succ: dict[int, list[int]] = {}
        for pc in self.pcs:
            self.succ[pc] = self._successors(pc)

    def _successors(self, pc: int) -> list[int]:
        ins = self.by_pc[pc]
        mnem, ops = ins["mnemonic"], ins["ops"]
        nxt = self.next_pc[pc]
        if mnem in ("ret", "jr", "wfi"):
            return []
        if mnem in BRANCHES:
            t = _target(ops)
            out = [x for x in (t, nxt) if x is not None]
            return [x for x in out if x in self.by_pc]
        if mnem == "jal":
            parts = _parse_ops(ops)
            t = _target(ops)
            # A `jal` with a link register is a call: the callee returns, so the
            # fallthrough stays reachable.  A `jal x0` is a plain jump.
            # `jal target` has one operand and links into ra, so it is a call.
            is_call = len(parts) == 1 or parts[0] != "zero"
            out = []
            if t is not None and t in self.by_pc:
                out.append(t)
            if is_call and nxt is not None:
                out.append(nxt)
            if not is_call:
                out = out[:1]
            return out
        if mnem == "j":
            t = _target(ops)
            return [t] if t is not None and t in self.by_pc else []
        if mnem == "jalr":
            return []
        return [nxt] if nxt is not None else []


def _transfer(ins: dict, state: dict[str, Value]) -> tuple[dict[str, Value], dict]:
    """Apply one instruction to the register state.  Returns (state, extras)."""
    pc, mnem, ops = ins["pc"], ins["mnemonic"], ins["ops"]
    out = dict(state)
    extras: dict = {}
    parts = _parse_ops(ops)
    dest = _reg_first(ops)

    if mnem == "nop" or mnem == "wfi":
        return out, extras

    if mnem in ("csrr", "csrw", "csrwi"):
        if dest and mnem == "csrr":
            out.pop(dest, None)
        return out, extras

    if mnem == "lui" and len(parts) == 2:
        try:
            v = (base._imm(parts[1]) << 12) & 0xFFFFFFFF
        except ValueError:
            out.pop(dest, None)
            return out, extras
        out[dest] = Value(v, "lui %s" % parts[1], pc)
        return out, extras

    if mnem == "auipc" and len(parts) == 2:
        try:
            v = (pc + base._imm(parts[1]) * 4096) & 0xFFFFFFFF
        except ValueError:
            out.pop(dest, None)
            return out, extras
        out[dest] = Value(v, "auipc %s" % parts[1], pc)
        return out, extras

    if mnem == "li" and len(parts) == 2:
        try:
            out[dest] = Value(base._imm(parts[1]), "li %s" % parts[1], pc)
        except ValueError:
            out.pop(dest, None)
        return out, extras

    if mnem in ("mv",) and len(parts) == 2:
        v = _lookup(state, parts[1])
        if v is None:
            out.pop(dest, None)
        else:
            out[dest] = Value(v.value, "(mv %s)" % parts[1], pc)
        return out, extras

    if mnem == "addi" and len(parts) == 3:
        v = _lookup(state, parts[1])
        if v is None:
            out.pop(dest, None)
            return out, extras
        try:
            imm = base._imm(parts[2])
        except ValueError:
            out.pop(dest, None)
            return out, extras
        out[dest] = Value(v.value + imm, "(%s)%+d" % (v.expr, imm), pc)
        return out, extras

    if mnem == "ori" and len(parts) == 3:
        # `ori` is a BITWISE or.  `ori a0,a0,1` with a0=1 must give 1, not 2.
        v = _lookup(state, parts[1])
        if v is None:
            out.pop(dest, None)
            return out, extras
        try:
            imm = base._imm(parts[2]) & 0xFFFFFFFF
        except ValueError:
            out.pop(dest, None)
            return out, extras
        out[dest] = Value(v.value | imm, "(%s)|0x%x" % (v.expr, imm), pc)
        return out, extras

    if mnem in TWO_OPERAND_CONST and len(parts) == 3:
        v_src = _lookup(state, parts[1])
        if v_src is None:
            out.pop(dest, None)
            return out, extras
        try:
            sh = base._imm(parts[2])
        except ValueError:
            out.pop(dest, None)
            return out, extras
        if mnem == "slli":
            v = (v_src.value << sh) & 0xFFFFFFFF
        elif mnem == "srli":
            v = (v_src.value & 0xFFFFFFFF) >> sh
        else:  # srai: sign-extend, then shift, then truncate to 32 bits
            signed = v_src.value - (1 << 32) if v_src.value & 0x80000000 else v_src.value
            v = (signed >> sh) & 0xFFFFFFFF
        out[dest] = Value(v, "%s(%s,%d)" % (mnem, v_src.expr, sh), pc)
        return out, extras

    if mnem == "add" and len(parts) == 3:
        # Both operands must be known.  Keeping a single known operand would
        # silently treat the unknown one as zero and invent an address.
        va, vb = _lookup(state, parts[1]), _lookup(state, parts[2])
        if va is None or vb is None:
            out.pop(dest, None)
        else:
            out[dest] = Value(va.value + vb.value,
                              "(%s)+(%s)" % (va.expr, vb.expr), pc)
        return out, extras

    # ---- vector length -----------------------------------------------------
    m = base.VL_RE.match((mnem + " " + ops).strip())
    if m:
        src = m.group(2)
        if src.isdigit():
            out["$vl"] = Value(int(src), "vsetivli %s" % src, pc)
        else:
            v = _lookup(state, src)
            if v is None:
                out.pop("$vl", None)
            else:
                out["$vl"] = Value(v.value, v.expr, v.pc)
        # `vsetvli` writes its first operand (here `zero`, i.e. discarded).
        if dest and dest != "zero":
            out.pop(dest, None)
        return out, extras

    # ---- vector memory -----------------------------------------------------
    if mnem == "vle32.v" and len(parts) == 2:
        mm = base.MEM_RE.match(parts[1])
        key = "$v" + parts[0]
        v = _lookup(state, mm.group(2)) if mm else None
        if v is None:
            out.pop(key, None)
        else:
            off = base._imm(mm.group(1)) if mm.group(1) else 0
            out[key] = Value(v.value + off, "(%s)%+d" % (v.expr, off), pc)
        return out, extras

    if mnem in base.VECTOR_STORES and len(parts) == 2:
        mm = base.MEM_RE.match(parts[1])
        v = _lookup(state, mm.group(2)) if mm else None
        if v is not None:
            off = base._imm(mm.group(1)) if mm.group(1) else 0
            load = state.get("$v" + parts[0])
            extras["store"] = {"dst": (v.value + off) & 0xFFFFFFFF,
                               "dst_expr": "(%s)%+d" % (v.expr, off),
                               "dst_pc": v.pc, "vreg": parts[0],
                               "src": load.value if load else None,
                               "src_expr": load.expr if load else "no-live-load",
                               "src_pc": load.pc if load else None}
        else:
            extras["store"] = {"dst": None, "vreg": parts[0],
                               "dst_expr": "unresolved:%s" % (mm.group(2) if mm else parts[1]),
                               "src": None, "src_expr": "unresolved-dst"}
        return out, extras

    if mnem in ("lw", "lh", "lb", "lbu", "lhu"):
        out.pop(dest, None)
        return out, extras

    if dest:
        out.pop(dest, None)
    return out, extras


def _merge(a: dict[str, Value], b: dict[str, Value]) -> dict[str, Value]:
    out = {}
    for k, v in a.items():
        if k in b and b[k] == v:
            out[k] = v
    return out


def analyse(insns: list[dict], entry: int) -> dict:
    """Worklist constant propagation.  Returns per-pc in-states and events."""
    prog = Program(insns)
    if entry not in prog.by_pc:
        raise SystemExit("entry 0x%x is not a decoded instruction" % entry)

    states: dict[int, dict[str, Value]] = {entry: {}}
    work = [entry]
    events: dict[int, dict] = {}
    iterations = 0

    while work:
        iterations += 1
        if iterations > 200000:
            raise SystemExit("propagation did not converge (200k steps)")
        pc = work.pop()
        ins = prog.by_pc[pc]
        state = states[pc]
        out, extras = _transfer(ins, state)

        if "store" in extras and not ins["unknown"]:
            events[pc] = {"pc": pc, "kind": "vector-store", **extras["store"],
                          "vl": out.get("$vl")}

        if ins["mnemonic"] in base.CONTROL_TRANSFER:  # branch/jump/call boundary
            # A call clobbers the caller-saved set before the fallthrough path.
            if ins["mnemonic"] == "jal" and parts_is_call(ins["ops"]):
                out = {k: v for k, v in out.items()
                       if k not in CALLER_SAVED and not k.startswith("$v")}

        for nx in prog.succ[pc]:
            old = states.get(nx)
            if old is None:
                states[nx] = dict(out)
                work.append(nx)
            else:
                merged = _merge(old, out)
                if merged.keys() != old.keys():
                    states[nx] = merged
                    work.append(nx)

    return {"program": prog, "states": states,
            "events": [events[k] for k in sorted(events)],
            "iterations": iterations}


def parts_is_call(ops: str) -> bool:
    """`jal target` and `jal ra, target` are calls; `jal zero, target` is not."""
    parts = _parse_ops(ops)
    return len(parts) == 1 or parts[0] != "zero"
