#!/usr/bin/env python3
"""Rewrite an expanded conv plan into an elementwise (relu / mul / add) plan.

Why this exists: RK1828's DPU element-level / LUT configuration was undocumented; the conv
field map that rk1828_gen_config.py carries stops at the conv instance.  The vendor compiler,
given a graph with no Conv at all, emits the *same* per-instance descriptor loop with a
different DPU descriptor and without the conv front-end.  This tool takes a conv plan
(gen_config's plan.json layout), rewrites only what the element-level operator changes, and
records every decision.

Fitted field table (10 vendor samples: 20x14/C16, 20x16/C16, 14x14/C16, 20x14/C8 x
{relu, mul, add} -- missing combination(s) are listed in UNFITTED)
-----------------------------------------------------------------------------------
n   = number of operands: 1 for relu, 2 for mul(x,x) and add(x,y)
oh/ow/N = the spatial extent of the tensor the config describes (N = ih*iw = oh*ow for k3s1p1)

  abs0x70           0x3 (conv)              -> 0x0                        constant, 10 samples
  DPU+0x010 [w0]    0x40802290 (conv)       -> 0x40802211 | 4*(n-1)      bit2 = "second
                                                                            operand present"
  DPU+0x050 [w16]   0x0090020c (conv)       -> 0x0090000e | relu           constant / op
                                               0x0090001a | mul, mul2       class, 3-4
                                               0x0090021c | add             samples each
  DPU+0x054 [w17]   0x0000001f (conv)       -> 0x1f | relu, 0x1a | mul+mul2, 0x21c | add
  DPU+0x058 [w18]   0x00000010 (conv)       -> 0x0                        constant, 10 samples
  DPU+0x064 [w21]   0x00000001 (conv)       -> 0x00000001 | 0x800*(n-1)
  DPU+0x070 [w24]   0x00000000 (conv)       -> 0x80000000 * (n-1)
  DPU+0x078 [w26]   0x00000000 (conv)       -> 0x80000000 * (n-1)
  DPU+0x084 [w29]   0xffffffff (conv)       -> 0x0                        constant, 10 samples
  DPU+0x024 [w5]    0x00070007 | 0x000f000f -> 0x000f000f                 channel form: the
                                                                            elementwise descriptor
                                                                            always uses the
                                                                            16-channel layout
  DPU_RDMA+0x020 [w0] 0x0022000e (conv)     -> 0x00220005 | 0x800*(n-1)
  DPU_RDMA+0x024 [w1] 0x00000121 (conv)     -> 0x800 | relu, 0x202 | mul+mul2, 0x101 | add
  DPU_RDMA+0x028 [w2] 0x00000001 (conv)     -> 0x1 + 0x40000007*(n-1)
  DPU_RDMA+0x02c [w3] 0x00000800 (conv)     -> 0x800 | relu, 0x202 | mul+mul2, 0x101 | add
  DPU_RDMA+0x034 [w5] 0x00000000 (conv)     -> ((oh-1)<<16)|(ow-1) if n>1 else 0
  DPU_RDMA+0x038 [w6] 0x0f | 0x07 (conv)    -> 0x0f | (0x000f0000 if n>1 else 0)
  DPU_RDMA+0x04c [w11] 0x00000000 (conv)    -> N if n>1 else 0
  PC+0x808          0x1d (conv instance)    -> 0x18                       constant, 10 samples

  per-instance buffer chain, stored as src{internal_addr, addend} so the emitter recomputes
  slot + addend at run time (C >= 16 only; S = 32*C*T bytes = one 16-spatial x C-channel FP16
  tile buffer, 512 = one sector):
    DPU+0x030 (write pointer), 4-stage (B-type) / truncated to [0,3] for the 3-instance A-type:
        relu [0, 3S+512, 0, 2S+512]   mul [S, 3S+512, S, 2S+512]
        add  [2S, S, 2S, 3S]         mul2 [2S, S, 2S, 3S]   (two distinct operands = two
                                                            staging buffers, like add)
    DPU_RDMA+0x054 (read pointer) = DPU+0x030 of the previous instance (the plan's own chain)
    the last DPU+0x030 is the flush pointer: io_addr1 + 0 for relu/mul (the second-input
    buffer, which those ops do not use), io_addr2 + 0 for add/mul2 (the two-input container's
    output slot)
  10 cells at C>=16 (relu 20x14/20x16/14x14, mul 20x14/20x16, add 20x14/20x16,
  mul2 20x14/20x16, mul 20x14/C8).

Per-instance discipline of the operator descriptor (this is why a global replacement fails)
------------------------------------------------------------------------------------------
  DPU+0x050 / DPU+0x054 / DPU_RDMA+0x024 / DPU_RDMA+0x02c depend on the INSTANCE:
    * instance 0 carries the operator descriptor (the four columns above);
    * instances 1..n-1 carry a fixed continuation descriptor
      0x0090001f / 0x0000001f / 0x00000800 / 0x00000800, identical for relu, mul, add and
      mul2 and for every sampled geometry (13 traces).
  The rules therefore fire on occurrence 0 only; the continuation form is inherited from the
  source plan, never rewritten.  Replacing all occurrences (what a first attempt did) turns
  0x0090001f into 0x0090001a and leaves 17 ordered differences plus Inf on the device.
  Samples: relu 4, mul 4, add 3, mul2 3 (20x14/C16, 20x16/C16, 20x14/C8 + the archived
  20x14/C16 set); the continuation form is confirmed on all 13 traces in the same run.

Every rule is guarded on the *source* (conv) value at the same (word, occurrence), exactly
like rk1828_plan_any_channels.py: an occurrence is rewritten only if its current value equals
one of the rule's source alternatives.  A plan that is already in elementwise form therefore
matches nothing and stays byte-identical (the relu-idempotence regression pins that).

Structural rules (fitted on all 13 samples, recorded one by one in rewrite["skeleton"])
----------------------------------------------------------------------------------------
  S1 "no_conv_front-end": every write to the CNA or CORE block is removed EXCEPT
     CNA+0x004 / CNA+0x010 / CORE+0x004.  A graph without a Conv configures no conv
     front-end; every elementwise sample writes exactly those three header words and no
     CNA/CORE geometry at all (the conv program writes 40 more).
  S2 "no_tail_guard": the trailing low-window writes abs0x1c (0x0) and abs0x20 (0xcaffe000)
     are removed; no elementwise sample writes them.
  S3 "elementwise_pointer_group": the conv instance's single const_addr write at
     DPU_RDMA+0x058 (0x01110000) becomes the elementwise operand group, written in the
     vendor's order.  These are POINTERS, so every word stays slot-relative
     (src{slot, addend}); the emitter turns that into exec_params[slot] + addend and the
     runtime supplies the buffer address:
         relu : +0x054                     = io_addr0 + 0
         mul  : +0x054/+0x058/+0x05c/+0x050 = io_addr0 + 0   (B is the same tensor)
         add  : +0x054 = io_addr0 + 0, +0x058/+0x05c/+0x050 = io_addr1 + 0  (B is a second one)
     io_addr0 / io_addr1 are the emitter's names for exec_params +0x88 / +0x90, i.e. the input
     tensor buffer and the second input buffer (0x04440000 / 0x05550000 in the reference
     device model).  Writing them as literals is a real defect -- round 3 ran on device exactly
     that way and read all-zero output, because a compile-time constant has no mapping in a
     container whose tensors live wherever the runtime put them.

Why 0x70 is NOT in this table (correction to the first round)
-------------------------------------------------------------
The vendor writes 0x3 at the low-window word 0x70 for a conv and appears to write 0x0 for an
elementwise graph -- but that is the *emulator's device model*, not the vendor program: both
graphs run the same DDMA handshake (`lw 0x04 >> 16 -> sw 0x70`).  rk1828_emulate.Emu models
register 0x04 as 0, so 0x70 receives 0; rk1828_emit_minconv's own self-check models 0x04 as
0x00030067, and the 2026-11-24 conv traces were taken with that value.  Re-emulating the ten
elementwise models with 0x04 = 0x00030067 makes every one of them write 0x3, so the word is a
device-register function and is left alone (the emitter derives it).  Comparing traces taken
with dev[0x04] = 0 against a build that models 0x04 = 0x00030067 therefore differs at exactly
one word, #3; the fix is a common device model, not a plan field.

NOT fitted (the tool never guesses these; they keep the source plan's value and are listed)
-------------------------------------------------------------------------------------------
  * the buffer chain BELOW 16 channels: at C=8 the vendor packs one extra staging buffer
    (relu 20x14/C8 addends [0, 18944, 0, 14336] = [0, 4S+512, 0, 3S+512] with S = 4608, mul/C8
    [2S, 5S, S, 4S]); see UNFITTED below for the samples that would settle it.
  * which exec_params slot each operand base binds to (build-time fact, not a field).  The plan
    stores the operand bases as literals (0x04440000 / 0x05550000) and every src word stays
    slot-relative, so a device-space comparison needs --slots (see below).

Usage:
  python3 rk1828_plan_elementwise.py --plan conv.json --op relu --ih 20 --iw 14 \
      --channels 16 --out ew.json [--compare-trace vendor-trace.json] [--json rec.json] \
      [--slots internal_addr=0x6660000,io_addr0=0x04440000,io_addr1=0x05550000]

  --slots names the runtime slot table, so a plan whose pointer words are slot-relative can be
  compared in device space: the values above are rk1828_emulate.EXEC_PARAMS_SENTINELS.
  python3 rk1828_plan_elementwise.py ... --strict      # exit 4 if any position is unfitted
  python3 rk1828_plan_elementwise.py ... --no-skeleton # field rewrite only, structure kept
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rk1828_cfg_retarget as cr        # noqa: E402  (block naming, int-only evaluator)

MAX32 = 0xFFFFFFFF

OPS = ("relu", "mul", "add", "mul2")
N_OPERANDS = {"relu": 1, "mul": 2, "add": 2, "mul2": 2}
SECOND_OPERAND = {"relu": "none", "mul": "same tensor", "add": "second input tensor",
                  "mul2": "second input tensor"}

# ---------------------------------------------------------------------------
# rule table: word -> list of (occurrence, [source alternatives], {op: target expr or None})
# occurrence 0 of a burst word is the first instance, i.e. the conv instance of a conv plan.
# ---------------------------------------------------------------------------
RULES = [
    ("DPU+0x010",      0, ["0x40802290"],
     {o: "0x40802211 | (4 * (n - 1))" for o in OPS}),
    ("DPU+0x024",      0, ["0x000f000f", "0x00070007"], {o: "0x000f000f" for o in OPS}),
    # instance 0 carries the OPERATOR descriptor; instances 1..n-1 keep the continuation form
    # (0x0090001f / 0x1f / 0x800 / 0x800, identical for every op and every sampled geometry),
    # which is why these rules are occurrence 0 only -- see the module docstring.
    ("DPU+0x050",      0, ["0x0090020c", "0x0090000e"],
     {"relu": "0x00900000 | 0x0e", "mul": "0x00900000 | 0x1a", "add": "0x00900000 | 0x21c",
      "mul2": "0x00900000 | 0x1a"}),
    ("DPU+0x054",      0, ["0x0000001f", "0x0000001a", "0x0000021c"],
     {"relu": "0x1f", "mul": "0x1a", "add": "0x21c", "mul2": "0x1a"}),
    ("DPU+0x058",      0, ["0x00000010", "0x00000000"], {o: "0x0" for o in OPS}),
    ("DPU+0x064",      0, ["0x00000001"],
     {o: "0x00000001 | (0x800 * (n - 1))" for o in OPS}),
    ("DPU+0x070",      0, ["0x00000000", "0x80000000"],
     {o: "0x80000000 * (n - 1)" for o in OPS}),
    ("DPU+0x078",      0, ["0x00000000", "0x80000000"],
     {o: "0x80000000 * (n - 1)" for o in OPS}),
    ("DPU+0x084",      0, ["0xffffffff", "0x00000000"], {o: "0x0" for o in OPS}),
    ("DPU_RDMA+0x020", 0, ["0x0022000e", "0x00220005"],
     {o: "0x00220005 | (0x800 * (n - 1))" for o in OPS}),
    ("DPU_RDMA+0x024", 0, ["0x00000121", "0x00000800", "0x00000202", "0x00000101"],
     {"relu": "0x800", "mul": "0x202", "add": "0x101", "mul2": "0x202"}),
    ("DPU_RDMA+0x028", 0, ["0x00000001"],
     {o: "0x00000001 + 0x40000007 * (n - 1)" for o in OPS}),
    ("DPU_RDMA+0x02c", 0, ["0x00000800", "0x00000202", "0x00000101"],
     {"relu": "0x800", "mul": "0x202", "add": "0x101", "mul2": "0x202"}),
    ("DPU_RDMA+0x034", 0, ["0x00000000", "0x00010001"],
     {o: "(((oh - 1) << 16) | (ow - 1)) if n > 1 else 0" for o in OPS}),
    ("DPU_RDMA+0x038", 0, ["0x0000000f", "0x000f000f", "0x00000007"],
     {o: "0x0000000f | (0x000f0000 if n > 1 else 0)" for o in OPS}),
    ("DPU_RDMA+0x04c", 0, ["0x00000000"], {o: "N if n > 1 else 0" for o in OPS}),
    ("PC+0x808",       0, ["0x1d", "0x18"], {o: "0x18" for o in OPS}),
]

# The elementwise operand group (S3), in the vendor's write order.  These are POINTERS, so
# they must stay slot-relative: the emitted program writes exec_params[slot] + addend, and a
# literal would be a compile-time constant with no meaning in a container whose tensors live
# wherever the runtime put them (that was the all-zero-output defect of round 3).  The slot
# names are the emitter's: io_addr0 = the input tensor buffer, io_addr1 = the second input
# buffer (rk1828_emulate.EXEC_PARAMS_SENTINELS: +0x88 -> 0x04440000, +0x90 -> 0x05550000).
OPERAND_SLOT_A = "io_addr0"
OPERAND_SLOT_B = "io_addr1"
OPERAND_BASE_A = 0x04440000       # what those slots hold in the reference device model
OPERAND_BASE_B = 0x05550000
POINTER_GROUP = {
    "relu": [("DPU_RDMA+0x054", OPERAND_SLOT_A)],
    "mul":  [("DPU_RDMA+0x054", OPERAND_SLOT_A), ("DPU_RDMA+0x058", OPERAND_SLOT_A),
             ("DPU_RDMA+0x05c", OPERAND_SLOT_A), ("DPU_RDMA+0x050", OPERAND_SLOT_A)],
    "add":  [("DPU_RDMA+0x054", OPERAND_SLOT_A), ("DPU_RDMA+0x058", OPERAND_SLOT_B),
             ("DPU_RDMA+0x05c", OPERAND_SLOT_B), ("DPU_RDMA+0x050", OPERAND_SLOT_B)],
}
# a two-input multiply walks exactly the add operand layout: x from io_addr0, y from io_addr1
POINTER_GROUP["mul2"] = list(POINTER_GROUP["add"])
# what each slot holds in the reference device model (rk1828_emulate.EXEC_PARAMS_SENTINELS).
# Only used for the plan's documentation value: the src binding is what the device resolves.
# The output tensor is the LAST io slot of the container: io_addr1 for a single-input
# container ([input, output]) and io_addr2 for a two-input one ([x, y, out]).  The reference
# two-input model (the vendor's own add) leaves that slot at 0, which is why 0 is also the
# value the add trace shows for its flush pointer.
SLOT_BASE = {OPERAND_SLOT_A: OPERAND_BASE_A, OPERAND_SLOT_B: OPERAND_BASE_B,
             "internal_addr": 0x06660000, "const_addr": 0x02220000, "io_addr2": 0x0}
# which io slot carries the output for this operator: relu/mul run on a one-input container,
# add needs x and y so its output is the third slot
OUT_SLOT = {"relu": 1, "mul": 1, "add": 2, "mul2": 2}
_GROUP_SOURCE = (0x01110000, None)      # (value, src slot) of the conv instance's write

# ---- per-instance buffer chain (DPU+0x030 / DPU_RDMA+0x054) -------------------------------
# These words are NOT plain values: the plan stores them as src{internal_addr, addend} and the
# emitter recomputes slot + addend at run time, so what the device writes depends on the
# container's slot table.  The addends are what the operator decides, and they are closed form
# in S = 32 * C * T bytes (one 16-spatial x C-channel FP16 tile buffer) plus one 512-byte
# sector.  Fit on 7 cells at C>=16 (relu 20x14 / 20x16 / 14x14, mul 20x14 / 20x16, add 20x14 /
# 20x16); the C=8 cells do NOT follow it and are listed in UNFITTED.
CHAIN_SEQ = {
    "relu": ["0", "3 * S + 512", "0", "2 * S + 512"],
    "mul": ["S", "3 * S + 512", "S", "2 * S + 512"],
    "add": ["2 * S", "S", "2 * S", "3 * S"],
    # two distinct operands need two staging buffers, so a two-input multiply allocates like
    # add does (3 samples: 20x14/C16, 20x16/C16, 20x14/C8)
    "mul2": ["2 * S", "S", "2 * S", "3 * S"],
}
# the 5th write pointer is not a buffer at all but the "flush" pointer the last instance gets:
# the operand-B base for a unary/square op, 0 when a real second tensor feeds that slot
# slot name (with addend 0) or None for an absolute value
# slot name (with addend 0) or None for an absolute value.  relu/mul write their last stage
# straight into the single-input container's output (io_addr1); add must not write y, so its
# last stage goes to io_addr2 -- the two-input container's output.
CHAIN_FLUSH = {"relu": OPERAND_SLOT_B, "mul": OPERAND_SLOT_B, "add": "io_addr2",
               "mul2": "io_addr2"}
CHAIN_FLUSH_VALUE = 0x0
# a 4-entry sequence covers a 4-stage chain (B-type, 5 instances); the 3-instance (A-type)
# layout keeps the first and last entries only -- verified on the A-type conv plan, whose own
# addends follow the same truncation
CHAIN_INDEX = {4: [0, 1, 2, 3], 2: [0, 3]}
CHAIN_MIN_CHANNELS = 16        # C=8 pads to one 16-channel block and packs differently

# CNA/CORE words the vendor's elementwise program DOES write
CNA_CORE_KEEP = {"CNA+0x004", "CNA+0x010", "CORE+0x004"}
TAIL_GUARD = {"abs0x1c", "abs0x20"}

UNFITTED = {
    "DPU+0x030": {
        "why": "per-instance buffer chain: fitted for C>=16 as CHAIN_SEQ (S = 32*C*T, plus one "
               "512-byte sector), NOT fitted below 16 channels.  At C=8 the vendor packs "
               "differently: relu 20x14/C8 addends are [0, 18944, 0, 14336] = [0, 4S+512, 0, "
               "3S+512] with S = 4608, i.e. one buffer more than the C=16 map, and mul/C8 keeps "
               "[2S, 5S, S, 4S]",
        "needs": "a C=32 cell (does the map scale with the channel-block count or with an "
                 "extra staging copy?) and a second N at C=8, both as vendor elementwise builds; "
                 "the C=16 map itself needs no more samples",
    },
    "DPU_RDMA+0x054": {
        "why": "the read pointer of instance i+1, which repeats DPU+0x030 of instance i; filed "
               "with the same C<16 restriction",
        "needs": "same samples as DPU+0x030",
    },
}


class RuleError(SystemExit):
    pass


# ---------------------------------------------------------------------------
# plan plumbing
# ---------------------------------------------------------------------------
def flatten(plan: dict) -> list:
    """All words of a plan in write order: {i, addr, value, kind, entry, sub, src}."""
    out = []
    for ei, e in enumerate(plan["trace"]):
        if e["kind"] == "w":
            out.append({"i": len(out), "addr": e["addr"], "value": e["value"], "kind": "w",
                        "entry": ei, "sub": None, "src": e.get("src")})
        elif e["kind"] == "v":
            for si, v in enumerate(e["words"]):
                out.append({"i": len(out), "addr": e["addr"] + 4 * si, "value": v,
                            "kind": "v", "entry": ei, "sub": si, "src": None})
    return out


def occurrences(flat: list) -> dict:
    occ = {}
    for w in flat:
        occ.setdefault(cr.name_of(w["addr"]), []).append(w)
    return occ


def shape_env(shape: dict) -> dict:
    """The names the rule expressions may use."""
    ih, iw, c = int(shape["ih"]), int(shape["iw"]), int(shape["channels"])
    k, s, p = int(shape["k"]), int(shape["s"]), int(shape["p"])
    oh = (ih + 2 * p - k) // s + 1
    ow = (iw + 2 * p - k) // s + 1
    N = oh * ow
    tiles = -(-N // 16)
    return {"ih": ih, "iw": iw, "ic": shape["ic"], "oc": c, "oh": oh, "ow": ow, "N": N,
            "T": tiles, "tile_bytes": 32 * c, "S": 32 * c * tiles,
            "n": shape["n_operands"], "op": shape["op"]}


def eval_rule(expr: str, env: dict) -> int:
    return cr.evaluate(expr, env) & MAX32


def infer_geometry(plan: dict) -> dict:
    """Read back what the plan says about itself (CNA+0x02c / +0x030 / +0x034 / +0x038)."""
    occ = occurrences(flatten(plan))
    g = {}
    if "CNA+0x02c" in occ:
        v = occ["CNA+0x02c"][0]["value"]
        g["oc"] = (v & 0xFFFF) + 1
        g["oc_tag"] = v >> 16
    if "CNA+0x034" in occ:
        v = occ["CNA+0x034"][0]["value"]
        g["ic"] = (v & 0xFFFF) + 1
        g["ow"] = (v >> 16) + 1
    if "CNA+0x030" in occ:
        v = occ["CNA+0x030"][0]["value"]
        g["ih"] = (v & 0xFFFF) + 1
        g["iw"] = (v >> 16) + 1
    if "CNA+0x038" in occ:
        g["N"] = occ["CNA+0x038"][0]["value"] + 1
    return g


def check_geometry(plan: dict, shape: dict) -> dict:
    """The stated shape and the plan's own declaration must agree, or nothing is rewritten."""
    declared = infer_geometry(plan)
    env = shape_env(shape)
    problems = []
    for key, want in (("ih", env["ih"]), ("iw", env["iw"]), ("ow", env["ow"]),
                      ("oc", env["oc"]), ("N", env["N"])):
        if key in declared and declared[key] != want:
            problems.append("plan declares %s=%d, the requested shape gives %d"
                            % (key, declared[key], want))
    if problems:
        raise RuleError("shape/plan mismatch, refusing to rewrite: %s" % "; ".join(problems))
    return declared


def _set_word(plan: dict, w: dict, value: int) -> dict:
    """Write one flattened word back into the plan; keep a src sentinel consistent."""
    ev = plan["trace"][w["entry"]]
    delta = (value - w["value"]) & MAX32
    info = {}
    if w["kind"] == "v":
        ev["words"][w["sub"]] = value
    else:
        ev["value"] = value
        if isinstance(ev.get("src"), dict):
            old = ev["src"].get("addend", 0)
            ev["src"]["addend"] = (old + delta) & MAX32
            info = {"slot": ev["src"].get("slot"), "addend_before": "%#010x" % old,
                    "addend_after": "%#010x" % ev["src"]["addend"]}
    return info


# ---------------------------------------------------------------------------
# the rewrite
# ---------------------------------------------------------------------------
def rewrite(plan: dict, op: str, shape: dict, skeleton: bool = True,
            keep_mailbox: bool = False) -> tuple:
    if op not in OPS:
        raise RuleError("unknown operator %r (known: %s)" % (op, list(OPS)))
    shape = dict(shape, op=op, n_operands=N_OPERANDS[op])
    declared = check_geometry(plan, shape)
    src_occ = occurrences(flatten(plan))          # occurrence map of the INPUT
    env_src = shape_env(dict(shape, n_operands=1))   # conv instance == unary descriptor
    env = shape_env(shape)

    out = json.loads(json.dumps(plan))
    record = {"op": op, "second_operand": SECOND_OPERAND[op],
              "shape": {k: shape[k] for k in ("ih", "iw", "channels", "k", "s", "p", "ic")},
              "declared_by_plan": declared, "env": {k: env[k] for k in
                                                   ("oh", "ow", "N", "T", "S", "n")},
              "out_slot": OUT_SLOT[op],
              "second_operand_slot": (OPERAND_SLOT_B if N_OPERANDS[op] > 1 else None),
              "rewritten": [], "skipped": [], "skeleton": [], "unfitted": [],
              "n_rewritten": 0, "n_writes_in": len(flatten(plan)), "n_dropped": 0,
              "n_inserted": 0, "status": "complete", "notes": []}

    # --- field rules -------------------------------------------------------
    for word, occ_i, src_alts, targets in RULES:
        expr = targets[op]
        if expr is None:
            continue
        if word not in src_occ:
            record["skipped"].append({"word": word, "reason": "address absent from the plan"})
            continue
        if occ_i >= len(src_occ[word]):
            record["skipped"].append({"word": word, "occurrence": occ_i,
                                      "reason": "occurrence index out of range (%d present)"
                                                % len(src_occ[word])})
            continue
        w = src_occ[word][occ_i]
        want = eval_rule(expr, env)
        alts = [eval_rule(a, env_src) for a in src_alts]
        if w["value"] not in alts and w["value"] != want:
            record["skipped"].append(
                {"word": word, "occurrence": occ_i, "current": "%#010x" % w["value"],
                 "source_expect": ["%#010x" % a for a in alts],
                 "reason": "the current value is neither the fitted source value nor the "
                           "target: this occurrence is a different field"})
            continue
        if w["value"] == want:
            continue
        info = _set_word(out, w, want)
        entry = {"word": word, "occurrence": occ_i, "write_index": w["i"],
                 "old": "%#010x" % w["value"], "new": "%#010x" % want, "expr": expr}
        if info:
            entry["src"] = info
        record["rewritten"].append(entry)

    # --- the buffer chain (before the skeleton: the plan is still conv-shaped) ------
    chain_done = _chain(out, op, env, record)

    # --- structural rules --------------------------------------------------
    group_written = _skeleton(out, op, record, keep_mailbox) if skeleton else False

    record["n_rewritten"] = len(record["rewritten"])
    record["out_slot"] = OUT_SLOT[op]
    record["emitter_hint"] = (("--out-slot %d " % OUT_SLOT[op] if OUT_SLOT[op] != 1 else "")
                              + "--verify-slots " + ",".join(
        "%#x=%#010x" % (off, SLOT_BASE[name]) for off, name in
        ((0x10, "internal_addr"), (0x88, OPERAND_SLOT_A), (0x90, OPERAND_SLOT_B))).replace(
            " ", ""))
    record["n_writes_out"] = len(flatten(out))
    _collect_unfitted(out, record, group_written, chain_done)
    if record["unfitted"] or record["status"] != "complete":
        record["status"] = "partial"
    return out, record


def _set_src(plan: dict, w: dict, slot: str, addend: int = 0) -> dict:
    """Write a slot-relative word: value = slot sentinel + addend, src = {slot, addend}."""
    ev = plan["trace"][w["entry"]]
    before = ev.get("src") or {}
    value = (SLOT_BASE.get(slot, 0) + addend) & MAX32
    ev["value"] = value
    ev["src"] = {"slot": slot, "addend": addend}
    return {"slot_before": before.get("slot"),
            "addend_before": "%#010x" % before.get("addend", 0) if before else None,
            "slot_after": slot, "addend_after": "%#010x" % addend}


def _set_literal(plan: dict, w: dict, value: int) -> dict:
    """Write an absolute value and drop the src binding (the emitter then uses a literal)."""
    ev = plan["trace"][w["entry"]]
    before = ev.pop("src", None)
    ev["value"] = value
    if w["kind"] == "v":
        ev["words"][w["sub"]] = value
    return {"slot_before": (before or {}).get("slot"),
            "addend_before": "%#010x" % (before or {}).get("addend", 0) if before else None}


def _chain(out: dict, op: str, env: dict, record: dict) -> bool:
    """Rewrite the per-instance buffer chain (F = write pointer, R = read pointer).

    R(i) repeats F(i-1) -- that chaining is the source plan's own structure and only needs to
    follow the new F values.  The last F is the flush pointer, an absolute value, so its src
    binding is dropped.
    """
    src_occ = occurrences(flatten(out))
    F = [w for w in src_occ.get("DPU+0x030", []) if w["kind"] == "w"]
    # the chain words are slot-relative (src present); the pointer group's operand-A base is a
    # literal and must not be mistaken for the first read pointer on a second pass
    R = [w for w in src_occ.get("DPU_RDMA+0x054", [])
         if w["kind"] == "w" and (w.get("src") or {}).get("slot") == "internal_addr"]
    n_chain = len(F) - 1
    if n_chain not in CHAIN_INDEX or len(R) < n_chain:
        record["skipped"].append({"word": "DPU+0x030", "reason":
                                  "chain length %d is not a fitted layout (fit: 4 or 2)"
                                  % n_chain})
        return False
    flush = F[-1]
    slot = CHAIN_FLUSH[op]
    want_val = SLOT_BASE[slot] if slot else CHAIN_FLUSH_VALUE
    have_slot = (flush.get("src") or {}).get("slot")
    if not (flush["value"] == want_val and have_slot == slot):
        # the flush pointer does not depend on the channel count (10 samples), so it is fitted
        # even where the addend sequence below is not
        info = (_set_src(out, flush, slot, 0) if slot
                else _set_literal(out, flush, CHAIN_FLUSH_VALUE))
        record["rewritten"].append({"word": "DPU+0x030", "occurrence": n_chain,
                                    "write_index": flush["i"],
                                    "old": "%#010x" % flush["value"],
                                    "new": "%#010x" % want_val,
                                    "expr": "flush pointer: %s" % (slot or "%#010x"
                                                                   % CHAIN_FLUSH_VALUE),
                                    "binding": info})
    if env["oc"] < CHAIN_MIN_CHANNELS:
        return False                     # reported by _collect_unfitted
    seq = CHAIN_SEQ[op]
    want = [eval_rule(seq[i], env) for i in CHAIN_INDEX[n_chain]]
    def chain_word(w, addend, expr, occ, word):
        want_val = (SLOT_BASE["internal_addr"] + addend) & MAX32
        src = w.get("src") or {}
        if (src.get("slot") == "internal_addr" and src.get("addend") == addend
                and w["value"] == want_val):
            return
        old = w["value"]
        info = _set_src(out, w, "internal_addr", addend)
        record["rewritten"].append({"word": word, "occurrence": occ, "write_index": w["i"],
                                    "old": "%#010x" % old, "new": "%#010x" % want_val,
                                    "expr": expr, "binding": info})

    for k, (w, addend) in enumerate(zip(F, want)):
        chain_word(w, addend, "internal_addr + (%s)" % seq[CHAIN_INDEX[n_chain][k]], k,
                   "DPU+0x030")
    for k, w in enumerate(R[:n_chain]):
        chain_word(w, want[k], "= DPU+0x030 of instance %d" % k, k + 1, "DPU_RDMA+0x054")
    return True


def _skeleton(out: dict, op: str, record: dict, keep_mailbox: bool = False) -> bool:
    """S1/S2/S3: remove the conv front-end and the tail guard, emit the operand group.

    keep_mailbox=True leaves S2 out: the 0x1c/0x20 completion pair stays in the plan, which is
    what the emitter's default epilogue writes and therefore what a build that must report
    completion (the on-device path) needs.  It costs the two words the vendor's elementwise
    program does not write.
    """
    def note(rule, detail):
        record["skeleton"].append(dict(rule=rule, **detail))

    # S1: no conv front-end.  Remove whole events only (never half a burst).
    drop_entries = []
    for ei, e in enumerate(out["trace"]):
        if e["kind"] == "w":
            names = [cr.name_of(e["addr"])]
        elif e["kind"] == "v":
            names = [cr.name_of(e["addr"] + 4 * i) for i in range(len(e["words"]))]
        else:
            continue
        if all(n.startswith(("CNA+", "CORE+")) and n not in CNA_CORE_KEEP for n in names):
            drop_entries.append((ei, names[0], len(names)))
        elif all(n in TAIL_GUARD for n in names) and not keep_mailbox:     # S2
            drop_entries.append((ei, names[0], len(names)))
    for ei, first, nwords in sorted(drop_entries, reverse=True):
        e = out["trace"].pop(ei)
        record["n_dropped"] += nwords
        note("no_conv_front-end" if first.startswith(("CNA+", "CORE+")) else "no_tail_guard",
             {"event": ei, "first_word": first, "words": nwords,
              "addr": "%#010x" % e["addr"],
              "values": [("%#010x" % e["value"])] if e["kind"] == "w"
                        else ["%#010x" % v for v in e["words"]]})

    # S3: the elementwise operand group replaces the conv instance's const_addr write.
    cand = [ei for ei, e in enumerate(out["trace"])
            if e["kind"] == "w" and cr.name_of(e["addr"]) == "DPU_RDMA+0x058"
            and e["value"] == _GROUP_SOURCE[0]
            and (e.get("src") or {}).get("slot") == "const_addr"]
    if not cand:
        return False                # already in elementwise form (or a layout we do not know)
    if len(cand) > 1:
        raise RuleError("the plan writes the conv pointer word DPU_RDMA+0x058 = %#x %d times; "
                        "the elementwise operand group is ambiguous"
                        % (_GROUP_SOURCE[0], len(cand)))
    ei = cand[0]
    ev = out["trace"][ei]
    group = POINTER_GROUP[op]
    old = {"addr": cr.name_of(ev["addr"]), "value": "%#010x" % ev["value"],
           "src": "const_addr+0"}
    ev["addr"] = cr.addr_of(group[0][0])
    ev["value"] = SLOT_BASE[group[0][1]]
    ev["src"] = {"slot": group[0][1], "addend": 0}
    inserted = []
    for j, (name, slot) in enumerate(group[1:], start=1):
        out["trace"].insert(ei + j, {"kind": "w", "addr": cr.addr_of(name),
                                    "value": SLOT_BASE[slot],
                                    "src": {"slot": slot, "addend": 0}})
        inserted.append({"word": name, "slot": slot, "addend": "0x0",
                         "value": "%#010x" % SLOT_BASE[slot]})
    record["n_inserted"] += len(inserted)
    note("elementwise_pointer_group",
         {"event": ei, "words": len(group), "replaced": old,
          "wrote": [{"word": n, "slot": s, "addend": "0x0",
                     "value": "%#010x" % SLOT_BASE[s]} for n, s in group],
          "inserted": inserted,
          "slot_binding": "operand pointers stay slot-relative (src{slot, addend}); the "
                          "emitter writes exec_params[slot] + addend, so the runtime supplies "
                          "the buffer address.  A literal here reads back as 0 on hardware"})
    return True


def _collect_unfitted(out: dict, record: dict, group_written: bool,
                      chain_done: bool) -> None:
    """Name every position the fitted rules do not cover, so nothing is silently guessed.

    Only the *scalar* chain writes count: DPU+0x030 also appears as word 8 of every
    DPU+0x010 burst (always 0, identical in every sample) and DPU_RDMA+0x054 as word 13 of
    every RDMA burst; neither is a chain word.  The instance-0 DPU_RDMA+0x054 is the operand-A
    base written by the fitted pointer group.
    """
    if chain_done:
        return                      # the buffer chain is closed form for this geometry
    occ = occurrences(flatten(out))
    for word, why in UNFITTED.items():
        if word not in occ:
            continue
        scalars = [w for w in occ[word] if w["kind"] == "w"]
        for pos, w in enumerate(occ[word]):
            if w["kind"] != "w":
                continue                    # a burst word, not the chain
            if word == "DPU+0x030" and w is scalars[-1]:
                continue                    # the flush pointer is fitted for every channel count
            if word == "DPU_RDMA+0x054" and group_written and pos == min(
                    i for i, x in enumerate(occ[word]) if x["kind"] == "w"):
                continue                    # instance-0 operand-A base: part of the group
            record["unfitted"].append({"word": word, "occurrence": pos,
                                       "write_index": w["i"],
                                       "kept": "%#010x" % w["value"],
                                       "why": why["why"], "needs": why["needs"]})
    if record["unfitted"]:
        record["notes"].append(
            "the read pointer of instance i+1 repeats the write pointer of instance i, so a "
            "5-instance plan has 5 free chain numbers, not 9")


# ---------------------------------------------------------------------------
# ordered comparison against a vendor trace
# ---------------------------------------------------------------------------
def parse_slots(text) -> dict:
    """'internal_addr=0x6660000,io_addr1=0x3330000' -> {name: value} for the emission-time slots."""
    if not text:
        return {}
    out = {}
    for item in str(text).split(","):
        name, val = item.split("=", 1)
        out[name.strip()] = int(val, 0)
    return out


def stream(plan_or_trace, slots: dict = None) -> list:
    """The write stream in order, with src{slot, addend} words optionally resolved.

    A plan word carrying src is NOT a literal: the emitter recomputes slot + addend, so the
    device sees slots[slot] + addend, not the value the plan file happens to store.  Pass the
    container's slot table to compare in device space; without it the plan's own literals are
    compared, which is only meaningful when the plan's slots are the template's.
    """
    if isinstance(plan_or_trace, dict):
        obj = plan_or_trace
    else:
        with open(plan_or_trace) as f:
            obj = json.load(f)
    out = []
    for w in flatten(obj):
        src = w.get("src")
        if slots and isinstance(src, dict) and src.get("slot") in slots:
            out.append((w["addr"], (slots[src["slot"]] + src.get("addend", 0)) & MAX32))
        else:
            out.append((w["addr"], w["value"]))
    return out


def _normalize(stream: list, image_base: int) -> list:
    """Make image-relative addresses comparable across the two coordinate systems.

    rk1828_emulate maps the image at file offsets (pc == file offset), so a program built
    for pc == code_sub writes its mailbox pair at sub_base + 0x1c, while the plan and the
    vendor traces name that word 0x1c.  Subtracting the container's sub_base from every
    low-window address puts both on the image-relative axis; MMIO addresses are untouched.
    """
    if not image_base:
        return list(stream)
    out = []
    for addr, value in stream:
        if image_base <= addr < image_base + 0x1000:
            addr -= image_base
        out.append((addr, value))
    return out


def compare_ordered(got: list, ref: list, image_base: int = 0, drop_addrs=()) -> list:
    """Word-for-word, in write order.  Repeated writes to one address are NOT collapsed:
    an address-keyed comparison reports 0 differences for streams that differ (README,
    elementwise probe section 6)."""
    drop = set(drop_addrs or ())
    got = [w for w in _normalize(got, image_base) if w[0] not in drop]
    ref = [w for w in _normalize(ref, image_base) if w[0] not in drop]
    out = []
    for i in range(min(len(got), len(ref))):
        if got[i][0] != ref[i][0]:
            out.append({"i": i, "kind": "addr", "got_word": cr.name_of(got[i][0]),
                        "ref_word": cr.name_of(ref[i][0]),
                        "got": "%#010x" % got[i][0], "ref": "%#010x" % ref[i][0]})
        if got[i][1] != ref[i][1]:
            out.append({"i": i, "kind": "value", "word": cr.name_of(ref[i][0]),
                        "got": "%#010x" % got[i][1], "ref": "%#010x" % ref[i][1]})
    if len(got) != len(ref):
        out.append({"i": min(len(got), len(ref)), "kind": "length",
                    "got": len(got), "ref": len(ref)})
    return out



# =====================================================================================
# N-instance fusion plans (round 2026-12-04-fuse-exp)
# =====================================================================================
# A whole elementwise *chain* (t2=R*R ... E=a4*Kt) is ONE vendor task: the compiler emits
# one descriptor instance per ONNX node plus a fixed 6-instance epilogue.  Everything below
# is fitted from nine vendor builds at 576 channels / 20x14 FP16 (evidence and per-word
# tables: results/2026-12-04-fuse-exp/).  Nothing is invented: each table names its samples.
#
# Fitted instance-chain rules
# ---------------------------
#  R1 prologue = 13 fixed write words, identical on all 9 samples; the only per-model
#     events are 'r' reads of the model's own table, which write nothing.
#  R2 one DPU instance per ONNX node, in graph order [22 node instances, 9 samples].
#  R3 internal buffer = slot k at internal_addr + k*S, S = C*ih*iw*2 bytes (one tensor),
#     6 slots (internal_size = 6*S = 1_935_360 on the 2-input build) [9 samples]; slots
#     0..n_inputs-1 hold the device-side input copies, while a graph input is READ from
#     io_addr<i>.
#  R4 a value goes to the LOWEST-index free slot; a slot is free once the last consumer
#     instance of its value has run (an input-copy slot becomes reusable the same way)
#     [25 allocations, 9 samples].
#  R5 operand pointers: graph input -> io_addr<i> + 0; internal value -> internal_addr +
#     k*S; a constant has NO pointer.  A two-operand instance writes 0x054 (operand A) and
#     0x058/0x05c/0x050 (operand B); a constant instance writes 0x054 only [14 samples].
#  R6 a constant second operand is a DESCRIPTOR IMMEDIATE, never a buffer:
#       mul by constant -> DPU_RDMA+0x074 and +0x084 = FP16 bits
#                          [8 samples: 0.5->0x3800, 0.75->0x3a00, 1/6->0x3155, 1/24->0x2955]
#       add by constant -> DPU_RDMA+0x070 and +0x080 = FP32 bits
#                          [4 samples: 1.0->0x3f800000, 0.125->0x3e000000]
#     No const region, no internal buffer and no third graph input is involved -- which is
#     what makes the whole chain one task.
#  R7 the epilogue is 6 fixed instances (per-class descriptors constant on all 9 samples);
#     their three scratch cells are chosen by the last node's class, and on every sample
#     also by the final value's slot (the two conditions are not separated yet, so
#     fuse_plan refuses a chain where they disagree):
#       last node two-tensor  -> slot4+BLK, slot1+0, slot3+0        [2 samples]
#       last node constant op -> slot3+BLK+512, slot4+2*BLK+512, slot2+512 [6 samples]
#     (BLK = NP*16*2 = one padded channel block; 512 = one sector).  The last three
#     instances copy output_slot + {0, 0x20000, 0x40000}, where output_slot = io_addr1 for
#     a 1-input container and io_addr2 for a 2-input one [8 samples].
#  R8 instance grouping: [v DPU+0x010 n=32][v DPU+0x090 n=4][v DPU_RDMA+0x020 n=28]
#     [w DPU+0x030][w operand pointers][poll][w PC+0x808=0x18]; one trailing poll after
#     the last instance [9 samples].  The burst words at the pointer offsets are 0 -- the
#     scalar writes after each burst fill them.
FUSE_SHAPES = {(576, 20, 14), (1536, 20, 14)}   # geometries with vendor-backed fits
FUSE_SLOTS = 6
FUSE_MAX_INPUTS = 2
SECTOR = 512

PROLOGUE_W = [
    ("DDMA+0x004", 0x3baa4), ("DDMA+0x008", 0x30030000), ("DDMA+0x04c", 0x0801c000),
    # device-register function: the vendor writes (dev[0x04] >> 16) here and this
    # emulator models dev[0x04] as 0 (see the "Why 0x70 is NOT in this table" note above).
    # A device build must derive it, not copy this literal.
    ("abs0x70", 0x0),
    ("DDMA+0x004", 0x2aaa4), ("DDMA+0x008", 0x0),
    ("CNA+0x010", 0x00007007), ("DPU_RDMA+0x010", 0x00000700), ("PC+0x018", 0x0),
    ("CNA+0x004", 0x3e), ("CORE+0x004", 0x3e), ("DPU+0x004", 0x3e), ("DPU_RDMA+0x004", 0x3e),
]

_DPU_BASE = 0xFFF04000 + 0x010
_RDMA_BASE = 0xFFF05000 + 0x020
_DPU_PTR_BASE = 0xFFF04090

# 32-word DPU burst, common to every node class [22 samples]; x/y are filled per class.
_NODE_DPU = {
    0x010: 0x40802215, 0x014: 0xf8000000, 0x024: "CC", 0x038: "N", 0x040: 0x00000001,
    0x060: 0x0000301f, 0x068: 0x00000001, 0x070: 0x80000000, 0x074: 0x7fffffff,
    0x078: 0x80000000, 0x07c: 0x7fffffff, 0x080: 0x000f0500,
    # DPU+0x020 and +0x028 carry the same "one row" pair as DPU_RDMA+0x030 [+0x034]
    0x020: "HW", 0x028: "HW",
}
_NODE_DPU_OP = {"mul": (0x0090001a, 0x0000001a), "add": (0x0090021c, 0x0000021c)}
_NODE_DPU_064 = {"tt": 0x00000801, "tc": 0x00000001}

# 28-word DPU_RDMA burst per class [mul_tt 11, add_tt 6, mul_tc 8, add_tc 4 samples]
_NODE_RDMA = {
    "mul_tt": {0x020: 0x00220805, 0x024: 0x00000202, 0x028: 0x40000008, 0x02c: 0x00000202,
               0x030: "HW", 0x034: "HW", 0x038: "CC", 0x04c: "N"},
    "add_tt": {0x020: 0x00220805, 0x024: 0x00000101, 0x028: 0x40000008, 0x02c: 0x00000101,
               0x030: "HW", 0x034: "HW", 0x038: "CC", 0x04c: "N"},
    "mul_tc": {0x020: 0x00220805, 0x024: 0x00000002, 0x028: 0x00000001, 0x02c: 0x00000002,
               0x030: "HW", 0x038: "C1", 0x074: "F16", 0x084: "F16"},
    "add_tc": {0x020: 0x00220805, 0x024: 0x00000001, 0x028: 0x00000001, 0x02c: 0x00000001,
               0x030: "HW", 0x038: "C1", 0x070: "F32", 0x080: "F32"},
}

# The six epilogue instances in order [7 samples per class].  Only non-zero words listed;
# a string is a geometry expression, everything else is a fitted literal.
_TAIL = [
    {"DPU+0x010": 0x40802211, "DPU+0x014": 0xf8000000, "DPU+0x020": "N-1",
     "DPU+0x024": "CC", "DPU+0x028": "N-1", "DPU+0x038": "NP", "DPU+0x03c": "NP-N",
     "DPU+0x040": 1, "DPU+0x050": 0x0090001f, "DPU+0x054": 0x0000001f,
     "DPU+0x060": 0x0000301f, "DPU+0x064": 1, "DPU+0x068": 1,
     "DPU+0x070": 0x80000000, "DPU+0x074": 0x7fffffff, "DPU+0x078": 0x80000000,
     "DPU+0x07c": 0x7fffffff, "DPU+0x080": 0x000f0500,
     "DPU_RDMA+0x020": 0x00220005, "DPU_RDMA+0x024": 0x00000800,
     "DPU_RDMA+0x028": 1, "DPU_RDMA+0x02c": 0x00000800, "DPU_RDMA+0x030": "N-1",
     "DPU_RDMA+0x038": "C1"},
    {"DPU+0x010": 0x40804411, "DPU+0x014": 0x0927bdef, "DPU+0x020": 0x0011000f,
     "DPU+0x024": "NP-1 twice", "DPU+0x028": 0x00020005, "DPU+0x02c": "C18",
     "DPU+0x038": 0x00000012, "DPU+0x03c": 0x0000010e, "DPU+0x040": 1,
     "DPU+0x050": 0x0090001f, "DPU+0x054": 0x0000001f, "DPU+0x060": 0x0000301f,
     "DPU+0x064": 1, "DPU+0x068": 1, "DPU+0x070": 0x80000000, "DPU+0x074": 0x7fffffff,
     "DPU+0x078": 0x80000000, "DPU+0x07c": 0x7fffffff, "DPU+0x080": 0x00070500,
     "DPU_RDMA+0x020": 0x00440005, "DPU_RDMA+0x024": 0x00000800, "DPU_RDMA+0x028": 1,
     "DPU_RDMA+0x02c": 0x00000800, "DPU_RDMA+0x030": 0x0011000f,
     "DPU_RDMA+0x038": "HALF-C1"},
    {"DPU+0x010": 0x40822211, "DPU+0x014": 0xf8000000, "DPU+0x020": 0x00020005,
     "DPU+0x024": "C16-1", "DPU+0x028": "C175", "DPU+0x040": 1,
     "DPU+0x050": 0x0090001f, "DPU+0x054": 0x0000001f, "DPU+0x058": 0x00000910,
     "DPU+0x060": 0x0000301f, "DPU+0x064": 1, "DPU+0x068": 1,
     "DPU+0x070": 0x80000000, "DPU+0x074": 0x7fffffff, "DPU+0x078": 0x80000000,
     "DPU+0x07c": 0x7fffffff, "DPU+0x080": 0x000f0500,
     "DPU_RDMA+0x020": 0x00220005, "DPU_RDMA+0x024": 0x00000800, "DPU_RDMA+0x028": 1,
     "DPU_RDMA+0x02c": 0x00000800, "DPU_RDMA+0x030": 0x00020005,
     "DPU_RDMA+0x038": "C16-1"},
    {"DPU+0x010": 0x40802211, "DPU+0x014": 0xf8000000, "DPU+0x024": 0xffffffff,
     "DPU+0x038": 1, "DPU+0x040": 1, "DPU+0x050": 0x0090001f, "DPU+0x054": 0x0000001f,
     "DPU+0x060": 0x0000301f, "DPU+0x064": 1, "DPU+0x068": 1,
     "DPU+0x070": 0x80000000, "DPU+0x074": 0x7fffffff, "DPU+0x078": 0x80000000,
     "DPU+0x07c": 0x7fffffff, "DPU+0x080": 0x000f0500,
     "DPU_RDMA+0x020": 0x00220005, "DPU_RDMA+0x024": 0x00000800, "DPU_RDMA+0x028": 1,
     "DPU_RDMA+0x02c": 0x00000800, "DPU_RDMA+0x038": 0x0000ffff},
    {"DPU+0x010": 0x40802211, "DPU+0x014": 0xf8000000, "DPU+0x024": 0xffffffff,
     "DPU+0x038": 1, "DPU+0x040": 1, "DPU+0x050": 0x0090001f, "DPU+0x054": 0x0000001f,
     "DPU+0x060": 0x0000301f, "DPU+0x064": 1, "DPU+0x068": 1,
     "DPU+0x070": 0x80000000, "DPU+0x074": 0x7fffffff, "DPU+0x078": 0x80000000,
     "DPU+0x07c": 0x7fffffff, "DPU+0x080": 0x000f0500,
     "DPU_RDMA+0x020": 0x00220005, "DPU_RDMA+0x024": 0x00000800, "DPU_RDMA+0x028": 1,
     "DPU_RDMA+0x02c": 0x00000800, "DPU_RDMA+0x038": 0x0000ffff},
    {"DPU+0x010": 0x40802211, "DPU+0x014": 0xf8000000, "DPU+0x024": 0x75ff75ff,
     "DPU+0x038": 1, "DPU+0x040": 1, "DPU+0x050": 0x0090001f, "DPU+0x054": 0x0000001f,
     "DPU+0x060": 0x0000301f, "DPU+0x064": 1, "DPU+0x068": 1,
     "DPU+0x070": 0x80000000, "DPU+0x074": 0x7fffffff, "DPU+0x078": 0x80000000,
     "DPU+0x07c": 0x7fffffff, "DPU+0x080": 0x000f0500,
     "DPU_RDMA+0x020": 0x00220005, "DPU_RDMA+0x024": 0x00000800, "DPU_RDMA+0x028": 1,
     "DPU_RDMA+0x02c": 0x00000800, "DPU_RDMA+0x038": 0x000075ff},
]

# epilogue scratch cells: (addend expression, slot) for the three staging buffers
FUSE_OUT_CHUNK = 0x10000     # output-copy chunk, elements (fitted: 65 536)
TAIL_STAGE = {
    "tt_last":    [("BLK", 4), ("0", 1), ("0", 3)],
    "const_last": [("BLK + SECTOR", 3), ("2 * BLK + SECTOR", 4), ("SECTOR", 2)],
}
OUT_COPY_STRIDE = 0x20000
CONTINUATION = "PC+0x808"
CONTINUATION_VALUE = 0x18


def fuse_env(shape: dict) -> dict:
    c, ih, iw = int(shape["channels"]), int(shape["ih"]), int(shape["iw"])
    if (c, ih, iw) not in FUSE_SHAPES:
        raise RuleError("the fused instance chain is fitted only at channels/ih/iw in %s, "
                        "not %s -- no vendor sample exists for that geometry, and the tool "
                        "does not extrapolate" % (sorted(FUSE_SHAPES), (c, ih, iw)))
    N, NP = ih * iw, -(-ih * iw // 16) * 16
    return {"C": c, "IH": ih, "IW": iw, "N": N, "NP": NP, "SECTOR": SECTOR,
            "HW": ((ih - 1) << 16) | (iw - 1), "CC": ((c - 1) << 16) | (c - 1),
            # BLK: the epilogue's staging stride.  Fitted as C*16 from the 1536 samples
            # (0x6000); NP*16*2 happens to agree at C=576 but is wrong at 1536.
            "C1": c - 1, "C16": 16 * c, "S": c * N * 2, "BLK": c * 16,
            "NP-1": NP - 1,
            # the tail's channel word is C/2-1 duplicated -- fitted from the 1536 samples
            # (0x02FF02FF); NP-1 happens to equal it at C=576 and is wrong at 1536
            "NP-1 twice": (((c // 2) - 1) << 16) | ((c // 2) - 1),
            "C16-1": 16 * c - 1, "N-1": N - 1, "NP-N": NP - N,
            # fitted from the 1536 samples (each of these coincides with a NP-shaped
            # expression at C=576, which is why the 576-only fit looked complete):
            "HALF-C1": c // 2 - 1, "C18": 18 * c, "C175": (35 * c) // 2 - 1,
            "JOIN": c * N, "CHUNK": FUSE_OUT_CHUNK}


def _fp16_bits(x: float) -> int:
    import struct as _s
    return _s.unpack("<H", _s.pack("<e", float(x)))[0]


def _fp32_bits(x: float) -> int:
    import struct as _s
    return _s.unpack("<I", _s.pack("<f", float(x)))[0]


def _is_const(ref) -> bool:
    return isinstance(ref, (int, float)) or (isinstance(ref, str) and ref.startswith("const:"))


def _const_value(ref) -> float:
    return float(ref[6:]) if isinstance(ref, str) else float(ref)


def _node_class(op: str, a, b) -> str:
    if op not in ("mul", "add"):
        raise RuleError("a fused chain carries only mul/add here; got %r" % op)
    if _is_const(a) and _is_const(b):
        raise RuleError("both operands constant: that node is folded by the compiler")
    if _is_const(a):
        raise RuleError("every sample puts the constant in the SECOND operand slot; "
                        "refusing to invent the mirror case")
    return op + ("_tc" if _is_const(b) else "_tt")


def _burst(base: int, words: dict, size: int, env: dict) -> dict:
    out = []
    for i in range(size):
        v = words.get(_off_of(base) + 4 * i, 0)
        if isinstance(v, str):
            v = env[v]
        out.append(int(v) & MAX32)
    return {"kind": "v", "addr": base, "words": out}


def _off_of(burst_base: int) -> int:
    return burst_base & 0xFFF


def _w(name: str, slot: str = None, addend: int = 0, value: int = None) -> dict:
    if slot is None:
        return {"kind": "w", "addr": cr.addr_of(name), "value": int(value) & MAX32}
    return {"kind": "w", "addr": cr.addr_of(name),
            "value": (SLOT_BASE[slot] + addend) & MAX32,
            "src": {"slot": slot, "addend": int(addend) & MAX32}}


def fuse_plan(spec: dict, no_reuse: bool = False, no_epilogue: bool = False,
              slots: int = None) -> tuple:
    """Emit the plan for a whole elementwise chain: one instance per node + the epilogue.

    no_reuse=True gives every value its own internal slot (slot = n_inputs + node index)
    instead of the vendor's lowest-free-slot reuse.  It costs internal memory (n_inputs +
    n_nodes slots) and stops matching the vendor stream, but it removes the
    write-after-read hazard between an instance that overwrites a slot and the instance that
    still reads it -- the remaining suspect for chains longer than two nodes on hardware.
    no_epilogue=True drops the six fitted tail instances: the delivery form then writes the
    DPU's blocked layout straight into the output and the host does the transpose.
    """
    env = fuse_env(spec["geometry"])
    inputs, nodes = list(spec["inputs"]), list(spec["nodes"])
    # A const-operand instance writes only RDMA+0x054 and inherits +0x058/+0x05c/+0x050 from
    # the previous instance (fitted: every vendor elementwise program does this).  As the FIRST
    # instance those registers still hold the previous task's leftovers, and the DPU then reads
    # garbage operands: the task completes but the output stays all zeros.  Measured on device
    # with a 576-channel two-instance task whose first node was "x * -1" (0 output, 766 us)
    # against a passing one whose first node was "R * R" (0/161 280 bit error, 527 us).
    if nodes and _node_class(nodes[0]["op"], nodes[0].get("a"), nodes[0].get("b")).endswith("_tc"):
        raise RuleError("the first instance of a task must not be a const-operand op (%s): it "
                        "would leave the second-operand registers uninitialised; start the "
                        "task with a two-tensor instance"
                        % _node_class(nodes[0]["op"], nodes[0].get("a"), nodes[0].get("b")))
    n_in = len(inputs)
    if n_in < 1 or n_in > FUSE_MAX_INPUTS:
        raise RuleError("1..%d graph inputs are fitted; got %d" % (FUSE_MAX_INPUTS, n_in))
    n_slots = (n_in + len(nodes)) if no_reuse else (slots or FUSE_SLOTS)
    if not nodes:
        raise RuleError("empty chain")
    ev = {k: env[k] for k in ("N", "NP", "HW", "CC", "C1", "C16", "S", "BLK", "SECTOR",
                              "NP-1", "NP-1 twice", "C16-1", "N-1", "NP-N", "C",
                              "HALF-C1", "C18", "C175", "JOIN", "CHUNK")}
    rec = {"schema": "rk1828-fused-elementwise/v1", "shape": spec["geometry"],
           "n_inputs": n_in, "n_nodes": len(nodes), "env": ev, "allocation": [],
           "instances": [], "rules": [], "notes": [], "unfitted": []}

    # ---- liveness: last consumer instance of every named value -------------------------
    last_use = {}
    for i, nd in enumerate(nodes):
        for ref in (nd["a"], nd["b"]):
            if not _is_const(ref):
                last_use[ref] = i
    for name in inputs:
        if name not in last_use:
            rec["notes"].append("graph input %r is never read" % name)
    # ---- R3/R4 slot allocation --------------------------------------------------------
    holder = {i: inputs[i] for i in range(n_in)}
    place = {inputs[i]: i for i in range(n_in)}
    for i, nd in enumerate(nodes):
        if nd["out"] in place:
            raise RuleError("value %r is defined twice" % nd["out"])
        if no_reuse:
            slot = n_in + i
        else:
            free = [k for k in range(n_slots) if k not in holder]
            if not free:
                raise RuleError("instance %d (%s) needs one more internal buffer than the "
                                "%d slots this plan was given (the vendor allocation at this "
                                "geometry is 5-6); raise it explicitly with --slots"
                                % (i, nd["out"], n_slots))
            slot = min(free)
        place[nd["out"]] = slot
        holder[slot] = nd["out"]
        rec["allocation"].append({"instance": i, "out": nd["out"], "slot": slot,
                                  "free_at_entry": ([] if no_reuse else free),
                                  "addend": slot * env["S"]})
        for k, name in list(holder.items()):
            if last_use.get(name, -1) == i:
                del holder[k]
    out_slot = "io_addr1" if n_in == 1 else "io_addr2"
    final, last = nodes[-1]["out"], nodes[-1]
    last_cls = _node_class(last["op"], last["a"], last["b"])
    # ---- R7: the two staging conditions must agree, else the placement is unfitted -----
    by_class, by_slot = last_cls.endswith("_tt"), place[final] == 2
    # R7 resolution (2026-12-03): the two candidate rules ARE separable from the code.  The
    # staging READ pointer is symbolic -- read = internal_addr + place[final]*S -- so it follows
    # whatever slot our allocator chose; only the staging WRITE cells (TAIL_STAGE[form]) are
    # fitted, and they encode the operand shape of the last node, i.e. its CLASS.  The 8 samples
    # agreed on both conditions only because the vendor's own allocator happens to leave the
    # final value in slot 2.  We therefore select the form by class and require the caller to
    # validate the result against a vendor trace (--compare-events), which caught every real
    # mistake so far.
    form = "tt_last" if (by_class or no_epilogue) else "const_last"
    if by_class != by_slot:
        rec["rules"].append({"rule": "R7 epilogue staging", "resolved": "by class",
                             "why": "read pointer is symbolic (place[final]); only the staging "
                                    "write cells are fitted and they follow the last node's "
                                    "operand shape",
                             "last_node": last_cls, "final_slot": place[final],
                             "require": "validate with --compare-events against the vendor trace"})
    if no_epilogue:
        rec["rules"].append({"rule": "delivery form", "epilogue": "removed",
                             "why": "node-only plan + host-side blocked->planar transpose; "
                                    "the epilogue's 6 instances are the part that does not "
                                    "produce on hardware (README 3d)"})
    rec["rules"].append({"rule": "R7 epilogue staging", "form": form, "last_node": last_cls,
                         "final_slot": place[final], "samples": "2 tt_last, 6 const_last"})

    def ptr(ref):
        if ref in inputs:
            return ("io_addr%d" % inputs.index(ref), 0)
        if ref not in place:
            raise RuleError("operand %r is used before it is defined" % ref)
        return ("internal_addr", place[ref] * env["S"])

    trace = [_w(n, value=v) for n, v in PROLOGUE_W]

    # ---- R2/R5/R6/R8: one instance per node -------------------------------------------
    for i, nd in enumerate(nodes):
        cls = _node_class(nd["op"], nd["a"], nd["b"])
        dpu = dict(_NODE_DPU)
        dpu[0x050], dpu[0x054] = _NODE_DPU_OP[nd["op"]]
        dpu[0x064] = _NODE_DPU_064["tt" if cls.endswith("_tt") else "tc"]
        rdma = dict(_NODE_RDMA[cls])
        if cls.endswith("_tc"):
            c = _const_value(nd["b"])
            bits = _fp16_bits(c) if cls.startswith("mul") else _fp32_bits(c)
            for k, v in list(rdma.items()):
                if v in ("F16", "F32"):
                    rdma[k] = bits
        trace += [_burst(_DPU_BASE, dpu, 32, ev),
                  {"kind": "v", "addr": _DPU_PTR_BASE, "words": [0, 0, 0, 0]},
                  _burst(_RDMA_BASE, rdma, 28, ev)]
        slot, addend = ptr(nd["out"])
        trace.append(_w("DPU+0x030", slot, addend))
        sa, aa = ptr(nd["a"])
        trace.append(_w("DPU_RDMA+0x054", sa, aa))
        if not cls.endswith("_tc"):
            sb, ab = ptr(nd["b"])
            for nm in ("DPU_RDMA+0x058", "DPU_RDMA+0x05c", "DPU_RDMA+0x050"):
                trace.append(_w(nm, sb, ab))
        trace += [{"kind": "poll"}, _w(CONTINUATION, value=CONTINUATION_VALUE)]
        rec["instances"].append({"index": i, "class": cls, "out": nd["out"],
                                 "out_slot": place[nd["out"]],
                                 "operand_a": nd["a"],
                                 "operand_b": (("%r" % _const_value(nd["b"]))
                                               if cls.endswith("_tc") else nd["b"]),
                                 "immediate": (("%#010x" % (_fp16_bits(_const_value(
                                     nd["b"])) if cls.startswith("mul") else
                                     _fp32_bits(_const_value(nd["b"]))))
                                     if cls.endswith("_tc") else None)})

    # ---- R7: the six epilogue instances -----------------------------------------------
    if no_epilogue:
        trace[-1] = {"kind": "poll"}      # keep the trailing completion poll
        rec["n_instances"] = len(nodes)
        rec["n_events"] = len(trace)
        rec["out_slot"] = out_slot
        rec["n_internal_slots"] = n_slots
        return {"trace": trace, "fuse": rec}, rec
    stage = [(slot, eval_rule(expr, ev)) for expr, slot in TAIL_STAGE[form]]
    read = ("internal_addr", place[final] * env["S"])
    # The vendor's epilogue is 3 staging instances plus ceil(C*N / 65536) output copies.
    # Fitted: copies 0 and 1 carry the full "0xffffffff / 0xffff" descriptor, the copies in
    # between write ONLY their two pointers (the descriptor is inherited), and the last copy
    # carries the residual length L = C*N - (K-1)*65536 - 1.  At C=576 K=3, so no middle copy
    # exists and the old six-instance table was a special case of this rule.
    ncopy = -(-env["JOIN"] // FUSE_OUT_CHUNK)
    resid = env["JOIN"] - (ncopy - 1) * FUSE_OUT_CHUNK - 1
    seq = []
    for j in range(ncopy):
        if j < 2:
            seq.append((_TAIL[4], j, True))
        elif j == ncopy - 1:
            seq.append((_TAIL[5], j, True))
        else:
            # C-394 tested giving the middle copies their own burst (they are burst-less by the
            # fitted rule, which only ever saw 576-wide chains where no middle copy exists).  A
            # 1536-wide one-node chain stays all-zeros either way, so the change is NOT the fix
            # and is reverted here; the 1536 delivery defect is still open.
            seq.append((None, j, False))
    _TAIL_RUN = [(t, 0, True) for t in _TAIL[:3]] + seq
    rec["out_copies"] = {"K": ncopy, "last_residual_elements": resid + 1,
                         "middle_copies_without_burst": max(ncopy - 3, 0)}
    for k, (tmpl, j, has_burst) in enumerate(_TAIL_RUN):
        if has_burst:
            d = dict(tmpl)
            if j == ncopy - 1 and k >= 3:
                d["DPU+0x024"] = (resid << 16) | resid
                d["DPU_RDMA+0x038"] = resid
            dpu = {int(nm.split("+")[1], 16): v for nm, v in d.items()
                   if nm.startswith("DPU+")}
            rdma = {int(nm.split("+")[1], 16): v for nm, v in d.items()
                    if nm.startswith("DPU_RDMA+")}
            trace += [_burst(_DPU_BASE, dpu, 32, ev),
                      {"kind": "v", "addr": _DPU_PTR_BASE, "words": [0, 0, 0, 0]},
                      _burst(_RDMA_BASE, rdma, 28, ev)]
        if k < 3:
            slot, addend = stage[k]
            write = ("internal_addr", slot * env["S"] + addend)
        else:
            off = j * OUT_COPY_STRIDE
            read = ("internal_addr", stage[2][0] * env["S"] + stage[2][1] + off)
            write = (out_slot, off)
        trace.append(_w("DPU+0x030", write[0], write[1]))
        trace.append(_w("DPU_RDMA+0x054", read[0], read[1]))
        trace += [{"kind": "poll"}, _w(CONTINUATION, value=CONTINUATION_VALUE)]
        rec["instances"].append({"index": len(nodes) + k, "epilogue": k,
                                 "write": "%s+%#x" % (write[0], write[1]),
                                 "read": "%s+%#x" % (read[0], read[1])})
        read = write
    trace.append({"kind": "poll"})           # the vendor's trailing idle poll
    rec["n_instances"] = len(nodes) + len(_TAIL_RUN)
    rec["n_events"] = len(trace)
    rec["out_slot"] = out_slot
    rec["n_internal_slots"] = n_slots
    return {"trace": trace, "fuse": rec}, rec


# ---------------------------------------------------------------------------
# ordered comparison of whole EVENTS (grouping + poll alignment, reads excluded)
# ---------------------------------------------------------------------------
def events_of(obj) -> list:
    """[(kind, addr, words)] with kind in w/v/poll; 'r' is dropped (a read writes nothing)."""
    if isinstance(obj, dict):
        plan = obj
    else:
        with open(obj) as f:
            plan = json.load(f)
    out = []
    for e in plan.get("trace", []):
        k = e.get("kind")
        if k == "poll":
            out.append(("poll", 0, ()))
        elif k == "w":
            out.append(("w", e["addr"], (e["value"] & MAX32,)))
        elif k in ("v", "v16", "v8"):
            out.append(("v", e["addr"], tuple(x & MAX32 for x in e["words"])))
    return out


def compare_events(got: list, ref: list, limit: int = 5) -> list:
    """Word order AND event grouping AND poll alignment, in one pass.

    rk1828_plan_diff.py keys on the address, so it cannot see a re-ordered or re-grouped
    stream; stream() flattens the bursts, so it cannot see grouping either.  This compares
    the event list itself.
    """
    diffs = []
    for i in range(min(len(got), len(ref))):
        g, r = got[i], ref[i]
        if g == r:
            continue
        if g[0] != r[0]:
            diffs.append({"i": i, "kind": "event", "got": g[0], "ref": r[0]})
        elif g[1] != r[1]:
            diffs.append({"i": i, "kind": "addr", "got": cr.name_of(g[1]),
                          "ref": cr.name_of(r[1])})
        elif len(g[2]) != len(r[2]):
            diffs.append({"i": i, "kind": "grouping", "addr": cr.name_of(g[1]),
                          "got": len(g[2]), "ref": len(r[2])})
        else:
            for j, (gw, rw) in enumerate(zip(g[2], r[2])):
                if gw != rw:
                    diffs.append({"i": i, "kind": "value", "addr": cr.name_of(g[1]),
                                  "word": j, "got": "%#010x" % gw, "ref": "%#010x" % rw})
                    break
        if len(diffs) >= limit:
            break
    if len(got) != len(ref):
        diffs.append({"i": min(len(got), len(ref)), "kind": "length",
                      "got": len(got), "ref": len(ref)})
    return diffs



# ---------------------------------------------------------------------------
def main_chain(a) -> int:
    """--chain mode: generate the fused plan for a whole elementwise chain."""
    raw = open(a.chain, "rb").read()
    spec = json.loads(raw)
    plan, rec = fuse_plan(spec, no_reuse=a.no_reuse, no_epilogue=a.no_epilogue,
                          slots=a.fuse_slots)
    rec["spec"] = os.path.abspath(a.chain)
    rec["spec_sha256"] = hashlib.sha256(raw).hexdigest()
    rec["out_slot"] = rec.get("out_slot")
    print("fused chain %r: %d node(s) + %d epilogue instances -> %d instance(s), %d event(s)"
          % (spec.get("name", ""), rec["n_nodes"], 6, rec["n_instances"], rec["n_events"]))
    for al in rec["allocation"]:
        print("   node %-2d -> %-6s slot %d  (free at entry %s)"
              % (al["instance"], al["out"], al["slot"], al["free_at_entry"]))
    for ins in rec["instances"]:
        if "epilogue" in ins:
            print("   ep %-2d write %-22s read %-22s"
                  % (ins["epilogue"], ins["write"], ins["read"]))
        elif ins["immediate"]:
            print("   node %-2d %-7s const operand %-10s immediate %s"
                  % (ins["index"], ins["class"], ins["operand_b"], ins["immediate"]))
        else:
            print("   node %-2d %-7s %s %s" % (ins["index"], ins["class"],
                                               ins["operand_a"], ins["operand_b"]))
    rc = 0
    ref = a.compare_events or a.compare_trace
    if ref:
        got, want = events_of(plan), events_of(ref)
        diffs = compare_events(got, want)
        rec["compare"] = {"trace": os.path.abspath(ref), "n_diff": len(diffs),
                          "n_events_got": len(got), "n_events_ref": len(want),
                          "first": diffs}
        print("   event comparison vs %s: %d difference(s) on %d/%d events "
              "(address, value, grouping and poll alignment; reads excluded)"
              % (os.path.basename(ref), len(diffs), len(got), len(want)))
        for d in diffs:
            print("     #%-4d %-8s %s" % (d["i"], d["kind"],
                                          {k: v for k, v in d.items()
                                           if k not in ("i", "kind")}))
        rc = 0 if not diffs else 3
    rec["status"] = "complete" if not rec.get("compare", {}).get("n_diff") else "partial"
    if a.out is not None:
        with open(a.out, "w") as f:
            f.write(json.dumps(plan, indent=1))
    if a.json:
        with open(a.json, "w") as f:
            f.write(json.dumps(rec, indent=1) + "\n")
    return rc


# ---------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--plan", default=None, help="input plan.json (gen_config trace layout)")
    ap.add_argument("--op", default=None, choices=OPS)
    ap.add_argument("--out", default=None)
    ap.add_argument("--ih", type=int, default=None)
    ap.add_argument("--iw", type=int, default=None)
    ap.add_argument("--channels", type=int, default=None,
                    help="channel count of the tensor the elementwise op runs on (= the conv "
                         "plan's oc)")
    ap.add_argument("--ic", type=int, default=None,
                    help="input channels declared by the source plan (informational)")
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--s", type=int, default=1)
    ap.add_argument("--p", type=int, default=1)
    ap.add_argument("--no-skeleton", dest="skeleton", action="store_false",
                    help="rewrite the descriptor fields only; keep the conv front-end and "
                         "the tail guard (the plan then does NOT match vendor's write stream)")
    ap.add_argument("--keep-mailbox-tail", action="store_true",
                    help="keep the 0x1c/0x20 completion pair (S2 off): the plan then matches "
                         "the emitter's default epilogue, so a build can report completion as "
                         "the conv path does, at the cost of the two words the vendor's "
                         "elementwise program does not write")
    ap.add_argument("--strict", action="store_true",
                    help="refuse to write output when any position is unfitted (exit 4)")
    ap.add_argument("--slots", default=None,
                    help="slot table used to resolve src{slot,addend} words when comparing, "
                         "e.g. internal_addr=0x6660000,io_addr0=0x2220000.  A plan's "
                         "pointer words are slot-relative, so a device-space comparison "
                         "needs this")
    ap.add_argument("--image-base", type=lambda s: int(s, 0), default=0,
                    help="container sub_base, so image-relative low-window addresses compare "
                         "across the file-offset mapping rk1828_emulate uses")
    ap.add_argument("--drop-addr", default=None,
                    help="comma list of addresses the comparison ignores (e.g. the vendor "
                         "fault writes a --post-submit-wait build owns itself)")
    ap.add_argument("--prefix-words", type=int, default=None,
                    help="compare only this many words: a build with its own epilogue writes "
                         "more than the plan (diagnostic block, completion report)")
    ap.add_argument("--compare-trace", default=None,
                    help="vendor trace to compare the output's write stream against, in order")
    ap.add_argument("--json", default=None, help="also write the rewrite record here")
    ap.add_argument("--fuse-slots", type=int, default=None,
                    help="internal slots the allocator may use (default: the fitted 6).  A "
                         "chain the vendor never compiled may need more; the resulting "
                         "internal_size is then our own layout choice and must be reported")
    ap.add_argument("--no-reuse", action="store_true",
                    help="give every value its own internal slot (no vendor-style reuse)")
    ap.add_argument("--no-epilogue", action="store_true",
                    help="drop the six fitted tail instances (node-only delivery form; the "
                         "host transposes the DPU's blocked layout)")
    ap.add_argument("--chain", default=None,
                    help="fused-chain spec (JSON): generate one instance per node plus the "
                         "6-instance epilogue instead of rewriting a conv plan")
    ap.add_argument("--compare-events", default=None,
                    help="chain mode: vendor trace to compare against event by event "
                         "(grouping and poll alignment included)")
    a = ap.parse_args()
    if a.chain:
        return main_chain(a)
    for name in ("plan", "op", "ih", "iw", "channels"):
        if getattr(a, name) is None:
            ap.error("--%s is required (or use --chain)" % name)

    raw = open(a.plan, "rb").read()
    plan = json.loads(raw)
    if "trace" not in plan:
        raise RuleError("%s is not a plan: no 'trace' key" % a.plan)
    shape = {"ih": a.ih, "iw": a.iw, "channels": a.channels, "k": a.k, "s": a.s, "p": a.p,
             "ic": a.ic}
    out, record = rewrite(plan, a.op, shape, skeleton=a.skeleton,
                          keep_mailbox=a.keep_mailbox_tail)
    record["plan"] = os.path.abspath(a.plan)
    record["plan_sha256"] = hashlib.sha256(raw).hexdigest()
    record["input_roundtrips_byte_identical"] = raw == json.dumps(plan, indent=1).encode()

    rc = 0
    print("%s on %dx%d/C%d: %d field word(s) rewritten, %d word(s) dropped, %d inserted, "
          "%d unfitted -> %d writes (input %d)"
          % (a.op, a.ih, a.iw, a.channels, record["n_rewritten"], record["n_dropped"],
             record["n_inserted"], len(record["unfitted"]), record["n_writes_out"],
             record["n_writes_in"]))
    for r in record["rewritten"]:
        print("   %-16s occ%d %10s -> %-10s   %s"
              % (r["word"], r["occurrence"], r["old"], r["new"], r["expr"]))
    by_rule = {}
    for s in record["skeleton"]:
        by_rule.setdefault(s["rule"], []).append(s)
    for rule, items in by_rule.items():
        print("   skeleton %-26s %d event(s), %d word(s)"
              % (rule, len(items), sum(i.get("words", 0) for i in items)))
    for s in record["skipped"]:
        print("   skipped  %-16s occ%s %s : %s"
              % (s["word"], s.get("occurrence"), s.get("current", ""), s["reason"]))
    if record["unfitted"]:
        words = sorted({u["word"] for u in record["unfitted"]})
        print("   WARNING: NOT fitted, kept the source plan's value: %s (%d occurrence(s))"
              % (words, len(record["unfitted"])))
        for u in record["unfitted"][:3]:
            print("     %-16s occ%-2d %s" % (u["word"], u["occurrence"], u["kept"]))
        print("     status: partial -- the plan does not reproduce the vendor write stream "
              "at these positions")

    if a.compare_trace:
        slots = parse_slots(a.slots)
        got, ref = stream(out, slots), stream(a.compare_trace, slots)
        drop = [int(x, 0) for x in a.drop_addr.split(",")] if a.drop_addr else ()
        if a.prefix_words is not None:
            got, ref = got[:a.prefix_words], ref[:a.prefix_words]
        diffs = compare_ordered(got, ref, a.image_base, drop)
        record["compare"] = {"trace": os.path.abspath(a.compare_trace), "n_diff": len(diffs),
                             "n_got": len(got), "n_ref": len(ref),
                             "first": diffs[:5]}
        print("   ordered comparison vs %s: %d difference(s) on %d/%d words"
              % (os.path.basename(a.compare_trace), len(diffs), len(got), len(ref)))
        for d in diffs[:5]:
            print("     #%-4d %-8s %s" % (d["i"], d["kind"],
                                          {k: v for k, v in d.items()
                                           if k not in ("i", "kind")}))

    record["status"] = "partial" if (record["unfitted"] or record.get("compare", {}).get(
        "n_diff")) else "complete"
    if a.strict and record["status"] != "complete":
        print("STRICT: %d unfitted position(s) -- refusing to rewrite; no plan was written"
              % len(record["unfitted"]))
        for u in sorted({u["word"] for u in record["unfitted"]}):
            print("   unfitted %s : %s" % (u, UNFITTED[u]["needs"]))
        if a.json:
            record["status"] = "refused"
            json.dump(record, open(a.json, "w"), indent=1)
        return 4
    if a.out is not None:
        out["rewrite"] = record
        with open(a.out, "w") as f:
            f.write(json.dumps(out, indent=1))
    if a.json:
        json.dump(record, open(a.json, "w"), indent=1)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
