#!/usr/bin/env python3
"""Submission grammar: a declarative schedule -> a plan trace.

A plan is a list of *submissions*.  This module turns a declaration of what each
submission computes and which named buffers it consumes/produces into the event
trace that the emitter (tools/rk1828_emit_minconv.py) consumes.  Four things that
tmp/fix96/make_plan_fix96.py used to carry as per-plan literals live here instead:

  1. descriptor vectors   <- the engine template + the submission's geometry params
  2. RDMA payload words   <- rk1828_desc_rules over the vector just composed
  3. in-segment address writes (which MMIO register, in which order, what value)
                          <- the engine's address-write template + buffer resolution
  4. buffer offsets inside the internal arena
                          <- the declared allocation policy (Allocation.place)

Vocabulary
----------
buffer     a named region.  kind = "internal" (allocated from the internal arena by
           the policy) | "const" (the weight/const slot) | "io_addrN" (a host-visible
           tensor, addressed from exec_params).  Internal buffers carry a size in bytes.
reference  (buffer name, byte addend).  The addend is added to the buffer's own offset
           at run time, so a submission can address a *slice* of a buffer.
engine     a descriptor class plus the facts measured for it once: emit (the descriptor
           groups it uploads, in latch order), addr (the role/MMIO-address pairs its
           address registers take, in the order the hardware latches them), rdma (the
           4 selector words of its payload, or None), kick (its engine mask), slot (the
           row of the 13 x 0x80 table it was measured in, used only to read its
           class-level constants: word 1 and words 12..).
submission name, engine, params (geometry words), reads, writes, dep.
           The grammar derives everything else.  What a submission does *not* declare:
           the descriptor words, the RDMA words, the address-write order, poll, kick.

Segment sequence rules (the same for every plan this module emits):
  per submission   descriptor groups -> RDMA payload (if any) -> address writes ->
                   poll(0x7D0) -> kick(0xFFF00808, engine mask)
  plan tail        one more poll, so the last submission is known complete.

Class-level constants are *read out of* the geometry table (geo_table) at one reference
geometry and verified geometry-invariant by tmp/grammar/selftest.py; nothing here
transcribes a descriptor word by hand.  The only words this module can produce that no
measured container has seen are the DPU vectors of a submission whose params differ from
the reference schedule -- and those come from rk1828_desc_compose, the composer that
reproduces all 20 measured DPU vectors (same selftest).
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for path in (HERE, os.path.join(ROOT, "results/2026-12-12-lane-formulas"),
             os.path.join(ROOT, "results/2026-12-11-generator-gap")):
    if path not in sys.path:
        sys.path.insert(0, path)

import rk1828_desc_compose as DC  # noqa: E402
import rk1828_desc_rules as R  # noqa: E402
import geo_table  # noqa: E402
from make_mm_plan import PROLOGUE  # noqa: E402  the measured bring-up preamble, one source

FIT = (96, 64, 64)          # reference geometry for the class-level constants
POLL = 0x7D0
KICK = 0xFFF00808
MMIO = {"DPU": 0xFFF04010, "FLAG": 0xFFF04090, "RDMA": 0xFFF05020,
        "CNA": 0xFFF01020, "CORE": 0xFFF03020}
CONTEXT_SLOT = {"CNA": 3, "CORE": 4, "FLAG": 1}

SELECTOR_2D = [0x440005, 0x800, 0x1, 0x800]
SELECTOR_1D = [0x220005, 0x800, 0x1, 0x800]

ENGINES = {
    "dma2d_read": {"cls": 0x40804411, "slot": 0, "emit": ("DPU", "FLAG"), "rdma": SELECTOR_2D,
                   "kick": 24, "addr": (("dst", 0xFFF04030), ("src", 0xFFF05054))},
    "gemm": {"cls": 0x40802290, "slot": 5, "emit": ("CNA", "CORE", "DPU", "FLAG"), "rdma": None,
             "kick": 13, "addr": (("src", 0xFFF0106C), ("weight", 0xFFF01070),
                                  ("dst", 0xFFF04030))},
    "dma2d_panel": {"cls": 0x40804411, "slot": 7, "emit": ("DPU", "FLAG"), "rdma": SELECTOR_2D,
                    "kick": 24, "addr": (("dst", 0xFFF04030), ("src", 0xFFF05054)),
                    "variant": "b"},
    "copy1d": {"cls": 0x40802211, "slot": 10, "emit": ("DPU", "FLAG"), "rdma": SELECTOR_1D,
               "kick": 24, "addr": (("dst", 0xFFF04030), ("src", 0xFFF05054))},
}

_GEOM_CACHE = {}

class Buffer(object):
    """A named region.  size is bytes and is only meaningful for internal buffers."""

    def __init__(self, name, kind, size=0):
        self.name, self.kind, self.size = name, kind, size

    def __repr__(self):
        return "Buffer(%s, %s, %d)" % (self.name, self.kind, self.size)


class Ref(object):
    """A slice of a buffer: the buffer's offset plus a byte addend."""

    def __init__(self, buffer, addend=0):
        self.buffer, self.addend = buffer, addend

    def __repr__(self):
        return "Ref(%s+%d)" % (self.buffer, self.addend)


class Submission(object):
    """One kick: what it computes, what it consumes, what it produces, what it waits for."""

    def __init__(self, name, engine, params, reads, writes, dep=None):
        self.name, self.engine, self.params = name, engine, params
        self.reads, self.writes, self.dep = list(reads), list(writes), dep

    def __repr__(self):
        return "Submission(%s, %s, dep=%s)" % (self.name, self.engine, self.dep)


def buffers(rows, k, n):
    """The three internal regions a MatMul needs, plus the two io tensors and the weight."""
    x_bytes, z_bytes = rows * k * 2, rows * n * 2
    return [Buffer("in", "internal", x_bytes),        # input landing = relayout source
            Buffer("gemm", "internal", z_bytes),      # GEMM result, DPU panel layout
            Buffer("relayout", "internal", z_bytes),  # GEMM result in row layout
            Buffer("weight", "const"),
            Buffer("io_in", "io_addr0"),
            Buffer("io_out", "io_addr1")]


def schedule(rows, k, n):
    """The vendor's own 4-submission schedule, declared instead of copied."""
    return [Submission("read", "dma2d_read", {"R": rows, "S": k // 2, "padded": True},
                       reads=[Ref("io_in")], writes=[Ref("in")]),
            Submission("gemm", "gemm", {"R": rows, "S": n, "rows": rows},
                       reads=[Ref("in"), Ref("weight")], writes=[Ref("gemm")], dep="read"),
            Submission("relayout", "dma2d_panel", {"R": n // 16, "S": rows},
                       reads=[Ref("gemm")], writes=[Ref("relayout")], dep="gemm"),
            Submission("copyout", "copy1d", {"R": 1, "S": rows * n},
                       reads=[Ref("relayout")], writes=[Ref("io_out")], dep="relayout")]


def split_read(rows, k, n, parts=2):
    """Schedule transform: the input load becomes `parts` contiguous row bands.

    Row band b covers rows [b*rows/parts, (b+1)*rows/parts) of both the io tensor and the
    landing buffer.  The row stride is S words of 4 bytes (x_bytes == rows*S*4 confirms the
    landing region is exactly the R x S transfer), so band b shifts both ends by
    b*(rows/parts)*S*4 bytes and R becomes rows/parts.
    """
    if rows % parts:
        raise SystemExit("split_read: rows %d is not divisible by %d" % (rows, parts))
    band, shift = rows // parts, (rows // parts) * (k // 2) * 4
    out = []
    for index in range(parts):
        out.append(Submission("read_%d" % index, "dma2d_read",
                              {"R": band, "S": k // 2, "padded": True},
                              reads=[Ref("io_in", index * shift)],
                              writes=[Ref("in", index * shift)],
                              dep=None if index == 0 else "read_%d" % (index - 1)))
    rest = schedule(rows, k, n)[1:]
    rest[0].dep = "read_%d" % (parts - 1)
    return out + rest


def split_copyout(rows, k, n, parts=2):
    """Schedule transform: the 1-D copy out becomes `parts` contiguous bands.

    The copy moves S 16-bit elements (S == rows*n, and S*2 == the relayout region the vendor
    allocates, so the unit is pinned by the region size, not assumed); keeping R == 1 makes a
    band a plain byte range, so band b shifts both ends by b*(S/parts)*2 bytes.  Unlike
    split_read this transform needs no new descriptor word: at parts=2 the band's S is
    rows*n/2, and for every geometry whose rows*n/2 is a measured S (96x64x64 -> 3072 ==
    96x96x32's S) the composed vector *is* the vendor's own measured submission.
    """
    if (rows * n) % parts:
        raise SystemExit("split_copyout: rows*n = %d is not divisible by %d"
                         % (rows * n, parts))
    count = rows * n // parts
    shift = count * 2
    head = schedule(rows, k, n)[:-1]
    out = []
    for index in range(parts):
        out.append(Submission("copyout_%d" % index, "copy1d", {"R": 1, "S": count},
                              reads=[Ref("relayout", index * shift)],
                              writes=[Ref("io_out", index * shift)],
                              dep=(head[-1].name if index == 0
                                   else "copyout_%d" % (index - 1))))
    return head + out


class HalfArena(object):
    """The vendor's placement: a 2*x arena of two x-sized halves, "in" pinned in the top one.

    Declared as a policy, not as three offsets:
      * "in" (the input landing buffer) owns the second half, offset x.  It is the buffer
        every load writes and the first consumer (the GEMM) reads, so pinning it keeps the
        load addressing independent of the output sizes.
      * "gemm" takes the lowest offset whose [off, off+z) lies entirely below "in", i.e. 0
        when z <= x, otherwise a third region appended after the arena at 2x.  It may never
        alias "in": the GEMM reads "in" while it writes its own result.
      * "relayout" takes the lowest offset whose [off, off+z) does not intersect "gemm".  It
        *may* alias "in", because "in"'s last consumer is the GEMM, which has been polled
        out before the relayout is kicked -- that is what lets z == x fit in a 2x arena.
      * internal = max(off + size) over the three regions.
    """

    name = "half-arena"

    def place(self, sizes):
        x, z = sizes["in"], sizes["gemm"]
        off = {"in": x}
        off["gemm"] = 0 if z <= x else 2 * x
        off["relayout"] = self._lowest(z, [(off["gemm"], off["gemm"] + z)])
        return off, max(off[name] + sizes[name] for name in off)

    @staticmethod
    def _lowest(size, taken):
        for candidate in [0] + [end for _, end in taken]:
            if not any(candidate < end and start < candidate + size for start, end in taken):
                return candidate
        raise SystemExit("no placement")

    def __repr__(self):
        return "HalfArena()"


class PackedAfterInput(object):
    """No aliasing at all: [in][gemm][relayout], arena = x + 2z.

    Pack the buffers in dataflow order and never overlap them.  Legal because all three are
    pairwise disjoint -- the strongest form of the constraint HalfArena relaxes.  It is a
    different allocation, not a different schedule: same 4 submissions, different offsets
    and a larger arena.
    """

    name = "packed-after-input"

    def place(self, sizes):
        x, z = sizes["in"], sizes["gemm"]
        return {"in": 0, "gemm": x, "relayout": x + z}, x + 2 * z

    def __repr__(self):
        return "PackedAfterInput()"


POLICIES = {"half-arena": HalfArena, "packed-after-input": PackedAfterInput}


def geometry_slots(rows, k, n):
    """The 13 x 0x80 table rows for this geometry (the only geometry-dependent words)."""
    key = (rows, k, n)
    if key not in _GEOM_CACHE:
        _GEOM_CACHE[key] = geo_table.words(rows, k, n)
    return _GEOM_CACHE[key]


def class_constants(engine):
    """Word 1 and words 12.. of the engine's row: geometry-invariant by measurement."""
    words = geometry_slots(*FIT)[engine["slot"]]
    return words[1], words[12:]


def params_of(sub):
    params = dict(sub.params)
    variant = ENGINES[sub.engine].get("variant")
    if variant:
        params["variant"] = variant
    return params


def descriptor(sub):
    """The 32-word DPU vector of a submission, composed from the engine + its params."""
    engine = ENGINES[sub.engine]
    lane1, tail = class_constants(engine)
    words = DC.compose(engine["cls"], params_of(sub), lane1, tail)
    if words is None:
        raise SystemExit("compose returned None for %s" % sub.name)
    return words


def group_words(kind, sub, rows, k, n):
    if kind == "DPU":
        return descriptor(sub)
    return list(geometry_slots(rows, k, n)[CONTEXT_SLOT[kind]])


def _resolve(ref, buffers_by_name, offsets):
    buf = buffers_by_name[ref.buffer]
    if buf.kind == "internal":
        return "internal_addr", offsets[buf.name] + ref.addend
    if buf.kind == "const":
        return "const_addr", ref.addend
    if buf.kind.startswith("io_addr"):
        return buf.kind, ref.addend
    raise SystemExit("buffer %s has no address slot" % buf.name)


def _ref_for(role, sub):
    if role == "dst":
        return sub.writes[0]
    if role == "src":
        return sub.reads[0]
    if role == "weight":
        return sub.reads[1]
    raise SystemExit("unknown address role %r" % role)


def preamble():
    """The plan-level bring-up: engine release/reset, the seven exec_params words the program
    latches, engine config.  No geometry and no submission owns it, so it is plan-scoped and
    comes from the one measured declaration (make_mm_plan.PROLOGUE)."""
    return [{"kind": kind, "addr": addr, **({"value": value} if kind == "w" else {})}
            for kind, addr, value in PROLOGUE]


def compile(schedule, rows, k, n, alloc=None, table=None):
    """Declarations -> (trace, layout).  layout = {offsets, internal, alloc, submissions}."""
    alloc = alloc or HalfArena()
    table = table if table is not None else R.families()
    bufs = buffers(rows, k, n)
    by_name = {buf.name: buf for buf in bufs}
    offsets, internal = alloc.place({b.name: b.size for b in bufs if b.kind == "internal"})
    names = set()
    trace = preamble()
    for sub in schedule:
        engine = ENGINES[sub.engine]
        if sub.dep is not None and sub.dep not in names:
            raise SystemExit("%s depends on %r, which is not submitted earlier"
                             % (sub.name, sub.dep))
        if sub.name in names:
            raise SystemExit("duplicate submission name %r" % sub.name)
        names.add(sub.name)
        for kind in engine["emit"]:
            trace.append({"kind": "v", "addr": MMIO[kind],
                          "words": list(group_words(kind, sub, rows, k, n))})
        if engine["rdma"]:
            trace.append({"kind": "v", "addr": MMIO["RDMA"],
                          "words": R.generate(descriptor(sub), engine["rdma"], table)})
        for role, addr in engine["addr"]:
            slot, addend = _resolve(_ref_for(role, sub), by_name, offsets)
            trace.append({"kind": "w", "addr": addr, "src": {"slot": slot, "addend": addend}})
        trace.append({"kind": "poll", "addr": POLL})
        trace.append({"kind": "w", "addr": KICK, "value": engine["kick"]})
    trace.append({"kind": "poll", "addr": POLL})
    layout = {"alloc": alloc.name, "offsets": dict(offsets), "internal": internal,
              "submissions": [sub.name for sub in schedule]}
    return trace, layout
