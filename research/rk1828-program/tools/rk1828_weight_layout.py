#!/usr/bin/env python3
"""Recover the per-layer weight-buffer layout of an RKNN3 model from its command program.

Why
---
`<model>.weight` turned out to be a plain concatenation of per-layer weight arrays
behind a 512-byte `RKNX-W` header, but nothing in the file says where one layer ends
and the next begins.  The command program *does*: every task body stores

    CNA+0x70 <- const_addr + X            # weight base of this layer/tile
    CNA+0x74 <- const_addr + X + 0x100    # second pointer 256 B into the same array
    CNA+0x78 <- const_addr + X + W        # end of the weight array (pointwise tasks only)
    DPU_RDMA+0x58 <- const_addr + X + W + 0x200

where `const_addr` is `exec_params+8` (the weight blob, see `specs/exec_params-and-tables.md`
§3d — the program's own init caches it in image slot `0x2cfe4`).  So `W = CNA+0x78 - CNA+0x70`
is the *exact* byte size of a pointwise layer's weight array, without any guesswork.

This tool
---------
1. runs a symbolic forward propagation over the command program's CFG that keeps, per
   register, either a plain constant or `*(image slot) + const` (so a pointer built from
   a cached exec_params field stays distinguishable from a compile-time constant);
2. splits the program into task bodies at the `csrr ..., 2000` completion-poll boundary;
3. for each task reports the decoded CNA geometry (`w3.lo` = oc-1, `w3.hi`, `w4`
   spatial pair, `w5` pair, stride from `w1`) plus the four weight-buffer pointers;
4. in `--fit` mode checks `W` against `k^2 * ic_pad * oc` for k in {1,3,7}, with
   `ic_pad = round_up(ic, 32)` — the layout rule the data actually shows.

Evidence discipline: a store whose destination or value cannot be resolved symbolically
is reported as unresolved and is *not* used for any conclusion.  Nothing is executed.

Usage
-----
  python3 rk1828_weight_layout.py --model ../rk182x-re/refs/models/mobilenet_v2_v120.rknn \
      --start 0xabe0 --end 0xfabc --entry 0xaee0 --out results/<dir>/layout.json --fit
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import re
import struct
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
import rk1828_command_scan as base  # noqa: E402
import rk1828_cfgvals as cv  # noqa: E402
import rk1828_groupdump as gd  # noqa: E402

MMIO_LO, MMIO_HI = base.MMIO_LO, base.MMIO_HI
POLL_CSR = base.POLL_CSR
CALLER_SAVED = cv.CALLER_SAVED

# `exec_params` sits at image offset 0xa60 in this container version; the fields the
# init prologue reads are therefore plain image addresses.  Established by the
# `init` analysis below (entry 0xade0), not assumed.
EXEC_PARAMS = 0xA60
EP_FIELDS = {EXEC_PARAMS + 0: "magic",
             EXEC_PARAMS + 4: "local_core_id",
             EXEC_PARAMS + 8: "const_addr(weights)",
             EXEC_PARAMS + 16: "internal_addr[core]",
             EXEC_PARAMS + 80: "core_mask",
             EXEC_PARAMS + 136: "io_addr[0]",
             EXEC_PARAMS + 144: "io_addr[1]"}

WEIGHT_REGS = ("CNA+0x70", "CNA+0x74", "CNA+0x78", "DPU_RDMA+0x58")


class SV:
    """`off` if `mem` is None; otherwise `*mem + off` (a cached exec_params pointer)."""

    __slots__ = ("off", "mem", "expr")

    def __init__(self, off: int, mem: int | None = None, expr: str = ""):
        self.off = off & 0xFFFFFFFF
        self.mem = mem
        self.expr = expr

    def __eq__(self, other):
        return isinstance(other, SV) and self.off == other.off and self.mem == other.mem

    def __hash__(self):
        return hash((self.off, self.mem))

    def __repr__(self):
        return "0x%x" % self.off if self.mem is None else "*0x%x+0x%x" % (self.mem, self.off)

    def as_dict(self):
        return {"mem": ("0x%x" % self.mem) if self.mem is not None else None,
                "off": "0x%x" % self.off}


def _lookup(state, reg):
    if reg == "zero":
        return SV(0, None, "zero")
    return state.get(reg)


def _parts(ops):
    return [p.strip() for p in ops.split(",")] if ops else []


def transfer(ins: dict, state: dict):
    """One symbolic step.  Returns (new state, extras).  Unknown => register killed."""
    pc, mn, ops = ins["pc"], ins["mnemonic"], ins["ops"]
    out = dict(state)
    extras: dict = {}
    parts = _parts(ops)
    dest = parts[0] if parts and re.fullmatch(r"\w+", parts[0]) else ""

    def kill(*regs):
        for r in regs:
            out.pop(r, None)

    if mn in ("nop", "wfi"):
        return out, extras

    if mn in ("lui", "auipc", "li"):
        try:
            v = base._imm(parts[-1])
        except (ValueError, IndexError):
            kill(dest)
            return out, extras
        if mn == "lui":
            v = (v << 12) & 0xFFFFFFFF
        elif mn == "auipc":
            v = (pc + v * 4096) & 0xFFFFFFFF
        else:
            v = v & 0xFFFFFFFF
        out[dest] = SV(v, None, "%s %s" % (mn, parts[-1]))
        return out, extras

    if mn == "addi" and len(parts) == 3:
        a = _lookup(state, parts[1])
        try:
            imm = base._imm(parts[2])
        except ValueError:
            kill(dest)
            return out, extras
        if a is None:
            kill(dest)
        else:
            out[dest] = SV(a.off + imm, a.mem, "(%s)%+d" % (a.expr, imm))
        return out, extras

    if mn == "add" and len(parts) == 3:
        a, b = _lookup(state, parts[1]), _lookup(state, parts[2])
        if a is None or b is None or (a.mem is not None and b.mem is not None):
            kill(dest)
        else:
            out[dest] = SV(a.off + b.off, a.mem if a.mem is not None else b.mem,
                          "(%s)+(%s)" % (a.expr, b.expr))
        return out, extras

    if mn in ("andi", "ori", "xori") and len(parts) == 3:
        a = _lookup(state, parts[1])
        try:
            imm = base._imm(parts[2]) & 0xFFFFFFFF
        except ValueError:
            kill(dest)
            return out, extras
        if a is None:
            kill(dest)
            return out, extras
        if a.mem is not None:
            # `addr & 0x3fffffff` (the address-space mask the init prologue applies to
            # every exec_params address).  Field identity survives the mask, which is
            # all this tool uses it for, so the symbol is kept and the mask recorded.
            if mn == "andi":
                out[dest] = SV(a.off, a.mem, "(%s)&0x%x" % (a.expr, imm))
            else:
                kill(dest)
            return out, extras
        v = {"andi": a.off & imm, "ori": a.off | imm, "xori": a.off ^ imm}[mn]
        out[dest] = SV(v, None, "%s(%s,0x%x)" % (mn, a.expr, imm))
        return out, extras

    if mn == "and" and len(parts) == 3:
        # `and a4, a4, a1` with the constant mask in a1 — same rule as `andi`.
        a, b = _lookup(state, parts[1]), _lookup(state, parts[2])
        if a is None or b is None:
            kill(dest)
            return out, extras
        ptr, cst = (a, b) if b.mem is None else (b, a)
        if ptr.mem is not None and cst.mem is None:
            out[dest] = SV(ptr.off, ptr.mem, "(%s)&0x%x" % (ptr.expr, cst.off))
        elif a.mem is None and b.mem is None:
            out[dest] = SV(a.off & b.off, None, "(%s)&(%s)" % (a.expr, b.expr))
        else:
            kill(dest)
        return out, extras

    if mn in ("slli", "srli", "srai") and len(parts) == 3:
        a = _lookup(state, parts[1])
        try:
            sh = base._imm(parts[2])
        except ValueError:
            kill(dest)
            return out, extras
        if a is None or a.mem is not None:
            kill(dest)
            return out, extras
        if mn == "slli":
            v = a.off << sh
        elif mn == "srli":
            v = a.off >> sh
        else:
            s = a.off - (1 << 32) if a.off & 0x80000000 else a.off
            v = s >> sh
        out[dest] = SV(v, None, "%s(%s,%d)" % (mn, a.expr, sh))
        return out, extras

    if mn == "mv" and len(parts) == 2:
        a = _lookup(state, parts[1])
        if a is None:
            kill(dest)
        else:
            out[dest] = a
        return out, extras

    if mn in ("lw", "lh", "lb", "lbu", "lhu") and len(parts) == 2:
        m = base.MEM_RE.match(parts[1])
        a = _lookup(state, m.group(2)) if m else None
        off = base._imm(m.group(1)) if (m and m.group(1)) else 0
        if a is None or a.mem is not None:
            kill(dest)                      # double indirection is not tracked
        else:
            addr = (a.off + off) & 0xFFFFFFFF
            out[dest] = SV(0, addr, "*(0x%x)" % addr)
        return out, extras

    if mn in ("csrr", "csrw", "csrwi", "csrrw"):
        kill(dest if mn == "csrr" else "")
        return out, extras

    if mn in base.SCALAR_STORES and len(parts) == 2:
        m = base.MEM_RE.match(parts[1])
        b = _lookup(state, m.group(2)) if m else None
        off = base._imm(m.group(1)) if (m and m.group(1)) else 0
        addr = (b.off + off) & 0xFFFFFFFF if (b is not None and b.mem is None) else None
        extras["store"] = {"pc": pc, "kind": "scalar", "dst_addr": addr,
                           "dst_expr": ("0x%x" % addr) if addr is not None else "unresolved",
                           "val": _lookup(state, parts[0])}
        return out, extras

    m = base.VL_RE.match((mn + " " + ops).strip())
    if m:
        src = m.group(2)
        if src.isdigit():
            out["$vl"] = SV(int(src), None, "vsetivli %s" % src)
        else:
            v = _lookup(state, src)
            if v is None or v.mem is not None:
                out.pop("$vl", None)
            else:
                out["$vl"] = v
        if dest and dest != "zero":
            kill(dest)
        return out, extras

    if mn == "vle32.v" and len(parts) == 2:
        m = base.MEM_RE.match(parts[1])
        a = _lookup(state, m.group(2)) if m else None
        off = base._imm(m.group(1)) if (m and m.group(1)) else 0
        if a is None or a.mem is not None:
            out.pop("$v" + parts[0], None)
        else:
            out["$v" + parts[0]] = SV((a.off + off) & 0xFFFFFFFF, None, "load")
        return out, extras

    if mn in base.VECTOR_STORES and len(parts) == 2:
        m = base.MEM_RE.match(parts[1])
        b = _lookup(state, m.group(2)) if m else None
        off = base._imm(m.group(1)) if (m and m.group(1)) else 0
        addr = (b.off + off) & 0xFFFFFFFF if (b is not None and b.mem is None) else None
        extras["store"] = {"pc": pc, "kind": "vector", "dst_addr": addr,
                           "dst_expr": ("0x%x" % addr) if addr is not None else "unresolved",
                           "vl": state.get("$vl"),
                           "src": state.get("$v" + parts[0])}
        return out, extras

    if dest:
        kill(dest)
    return out, extras


def analyse(insns: list[dict], entry: int):
    """Worklist propagation.  Also returns the vector-store events with table words."""
    prog = cv.Program(insns)
    if entry not in prog.by_pc:
        raise SystemExit("entry 0x%x is not a decoded instruction" % entry)
    states = {entry: {}}
    work = [entry]
    events: dict[int, dict] = {}
    steps = 0
    while work:
        steps += 1
        if steps > 400000:
            raise SystemExit("propagation did not converge")
        pc = work.pop()
        ins = prog.by_pc[pc]
        out, extras = transfer(ins, states[pc])
        if "store" in extras:
            events[pc] = extras["store"]
        if ins["mnemonic"] == "jal" and cv.parts_is_call(ins["ops"]):
            out = {k: v for k, v in out.items()
                   if k not in CALLER_SAVED and not k.startswith("$v")}
        for nx in prog.succ[pc]:
            old = states.get(nx)
            if old is None:
                states[nx] = dict(out)
                work.append(nx)
            else:
                merged = {k: v for k, v in old.items() if k in out and out[k] == v}
                if merged.keys() != old.keys():
                    states[nx] = merged
                    work.append(nx)
    return prog, [events[k] for k in sorted(events)], steps


def identify_slots(blob: bytes, insns: list[dict], init_entry: int) -> dict:
    """Map image slot address -> exec_params field, from the init prologue's own stores.

    Returns {"0x2cfe0": "internal_addr[core]", ...}.  Only slots whose stored value is
    provably `*(exec_params+field)` are reported; anything else is omitted.
    """
    _, events, _ = analyse(insns, init_entry)
    slots = {}
    for ev in events:
        if ev["kind"] != "scalar" or ev["dst_addr"] is None:
            continue
        if not (base.MMIO_LO <= ev["dst_addr"] < base.MMIO_HI):
            v = ev["val"]
            if v is not None and v.mem is not None and v.off == 0 and v.mem in EP_FIELDS:
                slots["0x%x" % ev["dst_addr"]] = EP_FIELDS[v.mem]
    return slots


def decode_cna(words: list[int]) -> dict:
    """Geometry fields, axis-neutral halfword naming (see specs/cna-dpu-fields.md §5b)."""
    if not words or len(words) < 8:
        return {}
    geo = gd.decode(words)
    geo["w0"] = "0x%08x" % words[0]
    geo["w1"] = "0x%08x" % words[1]
    geo["w3"] = "0x%08x" % words[3]
    geo["w3_hi_v"] = (words[3] >> 16) & 0xFFFF
    geo["stride"] = ((words[1] >> 9) & 0x7F) or None
    geo["depthwise_bit18"] = bool(words[0] & 0x00040000)
    return geo


def split_tasks(events: list[dict], insns: list[dict]) -> list[list[dict]]:
    """A task body ends at the `csrr ..., 2000` completion poll."""
    order = [i["pc"] for i in insns if not i["unknown"]]
    poll_pcs = [i["pc"] for i in insns
                if i["mnemonic"] == "csrr" and ("%d" % POLL_CSR) in i["ops"]]
    if not poll_pcs:
        return [events]
    idx = {pc: n for n, pc in enumerate(order)}
    poll_idx = [idx[p] for p in poll_pcs if p in idx]
    tasks: list[list[dict]] = [[] for _ in range(len(poll_idx) + 1)]
    for ev in events:
        k = 0
        while k < len(poll_idx) and idx.get(ev["pc"], -1) > poll_idx[k]:
            k += 1
        tasks[k].append(ev)
    return tasks


def collect(blob: bytes, insns: list[dict], entry: int) -> dict:
    _, events, steps = analyse(insns, entry)
    tasks = split_tasks(events, insns)
    rows = []
    for k, evs in enumerate(tasks):
        geo, ptrs, groups = {}, {}, {}
        for ev in evs:
            addr = ev["dst_addr"]
            if addr is None or not (MMIO_LO <= addr < MMIO_HI):
                continue
            name = base.block_name(addr)
            if ev["kind"] == "vector":
                src, vl = ev.get("src"), ev.get("vl")
                words = None
                if src is not None and vl is not None and 0 <= src.off and \
                        src.off + 4 * vl.off <= len(blob):
                    words = list(struct.unpack("<%dI" % vl.off, blob[src.off:src.off + 4 * vl.off]))
                groups[name] = {"vl": vl.off if vl else None, "table": "0x%x" % src.off if src else None,
                                "words": words}
                if name == "CNA+0x20" and words:
                    geo = decode_cna(words)
            else:
                v = ev["val"]
                if v is not None and v.mem is not None:
                    ptrs[name] = {"slot": "0x%x" % v.mem, "off": v.off}
        rows.append({"index": k, "pcs": [e["pc"] for e in evs],
                     "geometry": geo, "weight_pointers": ptrs,
                     "groups": sorted(groups)})
    return {"tasks": rows, "steps": steps}


def round_up(n: int, m: int) -> int:
    return ((n + m - 1) // m) * m


def fit(rows: list[dict], weight_slot: str) -> dict:
    """Group tasks by weight base, then compare W = CNA+0x78 - CNA+0x70 with k^2*ic*oc."""
    layers = collections.OrderedDict()
    for r in rows:
        ptrs = r["weight_pointers"]
        base = ptrs.get("CNA+0x70")
        if base is None or base["slot"] != weight_slot:
            continue
        key = base["off"]
        L = layers.setdefault(key, {"base": key, "tasks": [], "end": None, "rdma58": None,
                                    "geometry": r["geometry"]})
        L["tasks"].append(r["index"])
        if "CNA+0x78" in ptrs and ptrs["CNA+0x78"]["slot"] == weight_slot:
            L["end"] = ptrs["CNA+0x78"]["off"]
        if "DPU_RDMA+0x58" in ptrs and ptrs["DPU_RDMA+0x58"]["slot"] == weight_slot:
            L["rdma58"] = ptrs["DPU_RDMA+0x58"]["off"]

    out = []
    for base, L in layers.items():
        geo = L["geometry"]
        oc, ic = geo.get("w3_lo_v"), geo.get("w5_lo_v")
        W = (L["end"] - base) if L["end"] is not None else None
        rec = {"base": base, "tasks": L["tasks"], "oc": oc, "ic": ic,
               "w3_hi_v": geo.get("w3_hi_v"), "depthwise": geo.get("depthwise_bit18"),
               # `W` is a *pointer difference* (CNA+0x78 - CNA+0x70): the only size that
               # the program states about a layer's weight array.  It is None whenever
               # the task does not emit an end pointer (all depthwise tasks).
               "W": W,
               # `span_to_next` is just "next layer base - this base".  It also contains
               # the pointer region at +W..+W+0x200 and whatever else the packer put
               # after the weights, so it is NOT "the weight array size".
               "span_to_next": None,
               # offset of the `DPU_RDMA+0x58` pointer, which sits at W+0x200
               "rdma58_minus_base": (L["rdma58"] - base) if L["rdma58"] is not None else None,
               # bytes between the last known pointer and the next layer base
               "tail_after_rdma58": None,
               "k_from_W": None, "k2_ratio": None,
               # heuristic only: closest candidate kernel, never used as a finding
               "closest_k_candidate": None,
               "ic_pad32": round_up(ic, 32) if ic else None}
        if W is not None and ic and oc:
            unit = rec["ic_pad32"] * oc
            rec["k2_ratio"] = round(W / unit, 4)
            # EXACT equality only.  A ratio of 1.111 is not "k=1 with padding" until
            # that padding rule is proven, so it must stay unknown.
            rec["k_from_W"] = {1: 1, 9: 3, 49: 7}.get(round(rec["k2_ratio"])) \
                if W == unit or W == 9 * unit or W == 49 * unit else None
            if rec["k_from_W"] is None:
                best = min((1, 3, 7), key=lambda k: abs(W - k * k * unit))
                rec["closest_k_candidate"] = {"k": best, "delta": W - best * best * unit}
        out.append(rec)
    for a, b in zip(out, out[1:]):
        a["span_to_next"] = b["base"] - a["base"]
        if a["rdma58_minus_base"] is not None:
            a["tail_after_rdma58"] = a["span_to_next"] - a["rdma58_minus_base"]
    accounting = {
        "allocations": len(out),
        "with_W": sum(1 for L in out if L["W"] is not None),
        "without_W": sum(1 for L in out if L["W"] is None),
        "sum_known_W": sum(L["W"] for L in out if L["W"] is not None),
        "last_base_plus_W": (out[-1]["base"] + out[-1]["W"]) if out and out[-1]["W"] else None,
        # Directional consistency check for `W`: DPU_RDMA+0x58 is never *below* the
        # weight end.  It is exactly W+0x200 for most layers and later for 7 of them
        # (extra packer data).  A pointer below W would falsify "w78 = weight end".
        "rdma58_not_below_weight_end": {
            "known": sum(1 for L in out if L["W"] is not None
                         and L["rdma58_minus_base"] is not None),
            "exactly_W_plus_0x200": sum(1 for L in out if L["W"] is not None
                                        and L["rdma58_minus_base"] == L["W"] + 0x200),
            # layers where extra packer data sits between the weight end and rdma58
            "extra_bytes_between": {"0x%x" % k: v for k, v in sorted(
                collections.Counter(
                    L["rdma58_minus_base"] - L["W"] - 0x200
                    for L in out
                    if L["W"] is not None and L["rdma58_minus_base"] is not None
                    and L["rdma58_minus_base"] > L["W"] + 0x200).items())},
            "below_weight_end": [L["base"] for L in out if L["W"] is not None
                                 and L["rdma58_minus_base"] is not None
                                 and L["rdma58_minus_base"] < L["W"] + 0x200]},
        "note": ("`span_to_next` is a base-to-base distance; it contains the +0x200 "
                 "pointer region and any unexplained packer data, so it is not a "
                 "weight-array size and the spans do not prove a gapless weight layout."),
    }
    return {"weight_slot": weight_slot, "layers": out, "accounting": accounting}


def out_size(n: int, k: int, s: int, pad: int) -> int:
    """Standard floor pooling/conv output size."""
    return (n + 2 * pad - k) // s + 1


def kernel_candidates(n: int, out: int, s: int, pad: int = 0) -> list[int]:
    """Every kernel that reproduces `n -> out` at stride `s` with padding `pad`.

    Used to keep the *negative* result explicit: a geometry that admits several
    kernels must not be quoted as a verification of one of them.
    """
    return [k for k in range(1, n + 1) if out_size(n, k, s, pad) == out]


def pad_given_kernel(n: int, out: int, s: int, k: int) -> list[int]:
    """Paddings that reproduce `n -> out` for a *given* kernel."""
    return [p for p in range(0, n) if out_size(n, k, s, p) == out]


def kernel_test(layers: list[dict]) -> dict:
    """Test "W = k^2 * ic_pad * oc" for each candidate kernel against the observed W.

    Only layers whose end pointer is present are testable.  A candidate kernel is
    scored by *exact* byte equality; near-misses are reported with their delta rather
    than being rounded into a hit (the packer's padding rule is not fully known, and
    rounding would make every kernel fit).
    """
    testable = [L for L in layers if L["W"] is not None and L["ic"] and L["oc"]]
    table = []
    for k in (1, 3, 7):
        hits, misses = [], []
        for L in testable:
            pred = k * k * L["ic_pad32"] * L["oc"]
            (hits if pred == L["W"] else misses).append((L["base"], L["W"], pred))
        table.append({"k": k, "hits": len(hits), "misses": len(misses),
                      "hit_bases": [b for b, _, _ in hits],
                      "miss_details": [{"base": b, "W": w, "predicted": p,
                                        "delta": w - p} for b, w, p in misses]})
    # cross-tab: what the size says vs what CNA w3.hi says
    cross = collections.defaultdict(collections.Counter)
    for L in testable:
        label = "exact k=%d" % L["k_from_W"] if L["k_from_W"] else "no exact match"
        cross["0x%04x" % (L["w3_hi_v"] or 0)][label] += 1
    return {"testable_layers": len(testable),
            "geometry_checks": {
                # The 7x7 -> 1x1 pool task cannot pin its kernel: every k <= 7 works.
                "pool_7x7_to_1x1_stride7_kernel_candidates": kernel_candidates(7, 1, 7),
                # First layer: kernel=3 is established by the weight size; the spatial
                # relation then forces pad=1 (so `w3.hi` cannot be `pad-1`).
                "conv1_224_to_112_stride2_pad_if_k3": pad_given_kernel(224, 112, 2, 3),
                "conv1_224_to_112_stride2_pad_if_k1": pad_given_kernel(224, 112, 2, 1),
            },
            "candidates": table,
            "w3_hi_vs_k_from_W": {k: {str(kk): v for kk, v in c.items()}
                                  for k, c in sorted(cross.items())}}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    ap.add_argument("--entry", required=True)
    ap.add_argument("--init-entry", default="0xade0",
                    help="entry of the prologue that caches exec_params fields into image slots")
    ap.add_argument("--weight-file", default=None,
                    help="optional .weight file: checks the container header and coverage")
    ap.add_argument("--out", required=True)
    ap.add_argument("--dump-disasm", default=None,
                    help="write the freshly produced disassembly here (reproducibility)")
    ap.add_argument("--fit", action="store_true")
    ap.add_argument("--kernel-test", action="store_true",
                    help="score k in {1,3,7} by exact weight-size equality")
    args = ap.parse_args()

    start, end, entry = int(args.start, 0), int(args.end, 0), int(args.entry, 0)
    init_entry = int(args.init_entry, 0)
    blob = open(args.model, "rb").read()
    with tempfile.TemporaryDirectory() as td:
        text = base.disassemble_llvm(blob[start:end], start, td)
    insns, unknown = base.parse_llvm(text)
    # The disassembly text embeds the temp work directory in `llvm-objcopy`'s symbol
    # names, so normalise it before hashing/dumping: the hash must identify the
    # *instructions*, not the scratch path.
    stable_text = re.sub(r"/tmp/[^/\s]+/command\.o", "<tmp>/command.o", text)
    stable_text = re.sub(r"_binary__tmp_[A-Za-z0-9]+_command_bin_start",
                         "_binary_command_bin_start", stable_text)
    if args.dump_disasm:
        with open(args.dump_disasm, "w") as fh:
            fh.write(stable_text)

    slots = identify_slots(blob, insns, init_entry)
    weight_slot = next((a for a, n in slots.items() if n.startswith("const_addr")), None)

    res = collect(blob, insns, entry)
    doc = {"model": os.path.abspath(args.model),
           "sha256": base.sha256_file(args.model),
           "code": ["0x%x" % start, "0x%x" % end],
           "instructions": len(insns), "undecodable": unknown,
           "disasm_sha256": hashlib.sha256(stable_text.encode()).hexdigest(),
           "disassembly": ("regenerated from the .rknn on every run; the tool's only "
                           "inputs are --model and --weight-file"),
           "propagation_steps": res["steps"],
           "slots": slots, "weight_slot": weight_slot,
           "tasks": res["tasks"]}

    if weight_slot:
        doc["fit"] = fit(res["tasks"], weight_slot)
        doc["kernel_test"] = kernel_test(doc["fit"]["layers"])

    if args.weight_file:
        w = open(args.weight_file, "rb").read()
        magic, payload = w[:8], struct.unpack("<I", w[16:20])[0]
        doc["weight_file"] = {"path": os.path.abspath(args.weight_file),
                              "sha256": base.sha256_file(args.weight_file),
                              "bytes": len(w), "magic": magic.rstrip(b"\0").decode("ascii", "replace"),
                              "header_bytes": len(w) - payload,
                              "payload_bytes": payload,
                              "payload_matches_field0x10": payload == len(w) - 0x200,
                              "tail_covered_by_last_layer": None}
        layers = doc.get("fit", {}).get("layers") or []
        if layers:
            last = layers[-1]
            doc["weight_file"]["last_layer_base"] = last["base"]
            if last["W"]:
                end_off = last["base"] + last["W"]
                doc["weight_file"]["last_layer_end"] = end_off
                doc["weight_file"]["tail_covered_by_last_layer"] = end_off == payload

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(doc, fh, indent=1)

    print("instructions %d (undecodable %d) | propagation steps %d | disasm sha256 %s" %
          (len(insns), unknown, res["steps"], doc["disasm_sha256"][:16]))
    print("slots: " + ", ".join("%s=%s" % kv for kv in sorted(slots.items())))
    print("weight slot: %s" % weight_slot)
    print("tasks: %d" % len(doc["tasks"]))
    if args.fit and weight_slot:
        acc = doc["fit"]["accounting"]
        print("\nallocations %d | W known %d | W unknown %d | sum(known W) %d B" %
              (acc["allocations"], acc["with_W"], acc["without_W"], acc["sum_known_W"]))
        print("%3s %-9s %5s %5s %6s %7s %9s %9s %9s %s" %
              ("#", "base", "oc", "ic", "w3.hi", "k(W)exact", "W", "span",
               "rdma58-base", "ratio W/(icp*oc)"))
        for n, L in enumerate(doc["fit"]["layers"]):
            print("%3d 0x%07x %5s %5s 0x%04x %9s %9s %9s %9s %s" %
                  (n, L["base"], L["oc"], L["ic"], L["w3_hi_v"] or 0,
                   L["k_from_W"] if L["k_from_W"] else "unknown",
                   ("0x%x" % L["W"]) if L["W"] else "-",
                   ("0x%x" % L["span_to_next"]) if L["span_to_next"] else "-",
                   ("0x%x" % L["rdma58_minus_base"]) if L["rdma58_minus_base"] is not None else "-",
                   ("%.4f" % L["k2_ratio"]) if L["k2_ratio"] else "-"))
    if args.kernel_test and "kernel_test" in doc:
        kt = doc["kernel_test"]
        print("\nkernel candidates (exact byte equality on W = k^2 * ic_pad * oc, "
              "%d testable layers)" % kt["testable_layers"])
        for c in kt["candidates"]:
            print("  k=%d : %2d hit / %2d miss%s" % (c["k"], c["hits"], c["misses"],
                  "" if not c["misses"] else "   deltas " +
                  ", ".join("%+d" % m["delta"] for m in c["miss_details"])))
        print("  w3.hi vs EXACT weight-size match: %s" % kt["w3_hi_vs_k_from_W"])
    if "weight_file" in doc:
        print("\nweight file: %s %d bytes, payload %d, last layer ends at %s (covers tail: %s)" %
              (doc["weight_file"]["magic"], doc["weight_file"]["bytes"],
               doc["weight_file"]["payload_bytes"],
               ("0x%x" % doc["weight_file"].get("last_layer_end", 0)),
               doc["weight_file"]["tail_covered_by_last_layer"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
