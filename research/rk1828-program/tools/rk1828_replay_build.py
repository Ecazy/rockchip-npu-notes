#!/usr/bin/env python3
"""Build an *unrolled* replay program from an emulator trace (route A, milestone 4).

Why unrolled: a table-driven loop over the same writes hangs on the device while the
straight-line version completes (C-31/U-12), so the working form is one emitted instruction
sequence per configuration write.

What the program does, in order:
  1. fill the six runtime slots from `exec_params` (the vendor's init does this; without it
     the vendor program itself hangs -- C-29);
  2. emit every configuration write from the trace in order (constant / slot+addend /
     masked-slot / vector-group copy);
  3. poll `csrr 0x7D0` after each task with a bounded spin;
  4. write `PC+0x60 = 1` and spin.

The tool self-checks by **emulating the generated program** and printing the MMIO writes it
would perform, so a coordinate or encoding mistake is caught before it reaches hardware.

Usage:
  python3 rk1828_replay_build.py --model m.rknn --trace trace.json --out replay.rknn \
      [--max-entries N] [--json record.json]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rk1828_replay_engine as R      # noqa: E402
from emit_own_program import SUB_OFF, BOOT_ENTRY, _pcrel  # noqa: E402
from emit_own_program import exec_params_sub as _ep_from_image  # noqa: E402

CODE_SUB = 0x10000
PAY_SUB = 0x22800        # group payloads: second zero region, ALWAYS after the code
POLL_LIMIT = 200000
# Deterministic completion handshake.  The measured failure this replaces
# (results/2026-12-04-fuse-device/README.md 3h): on hardware the 4th instance ran with the
# PREVIOUS instance's descriptor class and its own pointers (output == t3*R, 0/161280 raw
# bit-difference), i.e. the descriptor burst of instance i was not adopted by the DPU while
# its trailing pointer stores were.  A poll that accepts the first non-busy sample returns
# before the DPU ever asserts busy, so the DPU still holds descriptor i-1 when it starts.
# Fix: wait for BUSY to appear first, then for it to clear -- both bounded, no timing
# constants.  --poll-mode nop exists only to reproduce the vendor's nop padding, and
# --poll-mode legacy reproduces the old (broken) shape for archived artifacts.
# Kind-6 (atomic burst) assembles a whole burst in this RAM scratch and then writes it with
# ONE vector store, so a descriptor that a later burst-less instance inherits is never left
# half-updated (the 1536-wide failure, README 35.3).  Scratch is a5-relative at 0x2D000,
# 4 KB = 1024 words = 32x the largest burst the vendor emits.
SCRATCH_SUB = 0x2D000
POLL_BUSY_ITERS = 1024          # bounded wait for the busy bit to appear
POLL_IDLE_ITERS = 200000        # bounded wait for it to clear
POLL_IDLE_SAMPLES = 4           # --poll-mode samples: consecutive idle samples needed

# The prologue copies the runtime's slot values into this frozen low-RAM table, so a plan's
# src{slot, addend} word becomes "staged value + addend" at run time.  The four addresses are
# the ones earlier rounds proved on device; io_addr2 (the output slot of a two-input
# container, exec_params+0x98) sits just before them.
STAGED_SLOTS = {"internal_addr": 0x2CFE0, "const_addr": 0x2CFE4, "io_addr0": 0x2CFE8,
                "io_addr1": 0x2CFEC, "io_addr2": 0x2CFD8}
STAGED_AUX = {"core_mask": 0x2CFF0, "core_id": 0x2CFF4}
SLOT_MASK = 0x3FFFFFFF   # the mask the device-proven own-8 program uses
EXEC_PARAMS_SUB = 0x80   # sub-image offset the program assumes for exec_params
IMAGE_PREFIX = 0x10      # rk1828_min_container.IMAGE_PREFIX: the mailbox anchor's target


def split_src_bursts(trace):
    """Expand bursts that carry srcs into per-word stores (C-738).

    A burst becomes one static payload, so `apply_staged` never rewrites the slot words
    inside it and they keep the payload value (0).  Splitting them out routes each word
    through the verified kind-1 path (staged table + addend).
    """
    out = []
    for ev in trace:
        kind = ev.get("kind")
        if kind in ("v", "v16", "v8") and ev.get("srcs"):
            step = 4 if kind == "v" else (2 if kind == "v16" else 1)
            words = ev.get("words") or []
            srcs = ev.get("srcs") or []
            for i, w in enumerate(words):
                src = srcs[i] if i < len(srcs) else None
                if isinstance(src, dict) and isinstance(src.get("slot"), str):
                    out.append({"kind": "w", "addr": ev["addr"] + step * i,
                                "value": w, "src": src})
                else:
                    out.append({"kind": "w", "addr": ev["addr"] + step * i, "value": w})
        else:
            out.append(ev)
    return out


def resolve_slot_names(trace):
    """Split a plan's src{slot: NAME, addend} into (engine-ready trace, staged addresses).

    Plans (rk1828_plan_elementwise / plan_from_trace) name the slot.  The staged addresses are
    returned in the order the slot entries appear, so apply_staged can put the ABSOLUTE staged
    address into the entry payload -- which is what the emitted code loads from (the
    device-proven own-8 program does the same with literal absolute addresses).  'mask' is
    filled in as None so the entry stays a plain slot+addend store.
    """
    out, staged = [], []
    for ev in trace:
        src = ev.get("src")
        if isinstance(src, dict) and isinstance(src.get("slot"), str):
            name = src["slot"]
            if name not in STAGED_SLOTS:
                raise SystemExit("unknown slot name %r (known: %s)"
                                 % (name, sorted(STAGED_SLOTS)))
            staged.append(STAGED_SLOTS[name])
            ev = dict(ev, src={"slot": 0, "addend": src.get("addend", 0), "mask": None})
        elif isinstance(src, dict):
            staged.append(None)
            ev = dict(ev, src=dict(src, mask=src.get("mask")))
        out.append(ev)
    return out, staged


def apply_staged(entries, staged):
    """Replace the engine's code-relative slot payload with the absolute staged address."""
    out, k = [], 0
    for dst, kind, pay, extra in entries:
        if kind in (1, 5):
            while k < len(staged) and staged[k] is None:
                k += 1
            if k >= len(staged):
                raise SystemExit("slot entry without a staged address (mixed src kinds)")
            out.append((dst, kind, staged[k], extra))
            k += 1
        else:
            out.append((dst, kind, pay, extra))
    return out


def sx(v: int, bits: int = 12) -> int:
    return v - (1 << bits) if v & (1 << (bits - 1)) else v


def slot_prologue(code_sub: int, exec_params_sub: int = EXEC_PARAMS_SUB,
                  staged: str = "absolute") -> str:
    """Fill the six runtime slots from exec_params and stage their values in low RAM.

    staged="absolute" (default) writes the table at the frozen low-RAM addresses as literal
    absolutes -- the form the device-proven own-8 container uses
    (/tmp/ew576/mul/own-8: "li t1, 0x2cfe4" style).  staged="image" addresses it as
    a5 + (addr - code_sub); that keeps the emulator's a5-relative world consistent but on
    hardware it lands at image_base + addr, which is NOT the page the earlier rounds proved
    (see results/2026-12-04-fuse-device/README.md, probe P_SLOTS).
    """
    hi, lo = _pcrel(code_sub, exec_params_sub)
    # the anchor's target is NNRV, which rk1828_min_container places at runtime
    # IMAGE_PREFIX = 0x10 while the code runs at IMAGE_PREFIX + entry: a6 = a5 - code_sub.
    # It is therefore position-dependent, so the program must be assembled for the code_sub
    # it will occupy in the final container (min_container: CODE - 16).
    ah, al = _pcrel(code_sub + 4, 0)     # the anchor is the instruction after auipc a5
    if staged == "absolute":
        D = dict(STAGED_SLOTS, **STAGED_AUX)
    else:
        D = {k: ((v - code_sub) & 0xFFFFFFFF) for k, v in dict(STAGED_SLOTS,
                                                              **STAGED_AUX).items()}
        D = {k: v - 0x100000000 if v & 0x80000000 else v for k, v in D.items()}
    out = [f"""
    auipc a5, 0                 # a5 must stay the FIRST instruction: every payload delta
                                # and every a5-relative address is computed from it
    auipc a6, 0                 # a6 = image base (rk1828_min_container.IMAGE_PREFIX):
    lui   t0, {ah}              # the container resolves its mailbox fields through this
    addi  t0, t0, {al}          # anchor, so an own program has to carry it
    add   a6, a6, t0
    lui   a0, {hi}
    addi  a0, a0, {lo}
    add   a0, a5, a0            # a0 = exec_params
    li    t0, {SLOT_MASK:#x}"""]

    def stage(slot, ep_off, comment, masked=True, note=""):
        out.append("    li    t4, %#x" % D[slot])
        if staged != "absolute":
            out.append("    add   t4, a5, t4            # IMAGE-relative (not proven on hw)")
        out.append("    lw    t1, %d(a0)" % ep_off)
        if masked:
            out.append("    and   t1, t1, t0")
        out.append("    sw    t1, 0(t4)             # %s%s" % (comment, note))

    stage("core_mask", 80, "core_mask", masked=False)
    stage("const_addr", 8, "const_addr")
    stage("io_addr0", 136, "io_addr[0]")
    stage("io_addr1", 144, "io_addr[1]")
    stage("io_addr2", 152, "io_addr[2]", note=" (output slot of a two-input container)")
    # internal_addr is a per-core table indexed by the core id, so it is last
    out.append("    li    t4, %#x" % D["internal_addr"])
    if staged != "absolute":
        out.append("    add   t4, a5, t4")
    out += ["    lw    t1, 4(a0)",
            "    slli  t3, t1, 3",
            "    add   t3, a0, t3",
            "    lw    t3, 16(t3)",
            "    and   t3, t3, t0",
            "    sw    t3, 0(t4)             # internal_addr[core]",
            "    li    t4, %#x" % D["core_id"]]
    if staged != "absolute":
        out.append("    add   t4, a5, t4")
    out += ["    sw    t1, 0(t4)             # core id"]
    return "\n".join(out) + "\n"


def emit(entries, code_sub: int, burst: str = "scalar", poll_mode: str = "busy_idle",
         busy_iters: int = POLL_BUSY_ITERS, idle_samples: int = POLL_IDLE_SAMPLES,
         nops: int = 5, srcs_map: dict = None) -> str:
    """Unrolled straight-line program.

    burst="scalar" (default) writes a group payload one word at a time with lw/sw pairs --
    the form the device-proven own-8 container uses (721 scalar sw, ZERO vector
    instructions), and the form with which our fused node instances were proved bit-exact on
    hardware (results/2026-12-04-fuse-device: node-only variant, 161280/161280 after the
    blocked->row reinterpretation).
    burst="vector" uses vsetvli/vle32/vse32.

    Observation, not a rule: every container of ours that used vector descriptor stores
    (own-a, own-b, own-c) produced an output bit-identical regardless of the program, while
    the scalar variants executed.  Do NOT generalise that into "vector MMIO stores are
    dropped": the accepted layer chain itself runs two vector-based containers that do 17
    vector MMIO stores each and work (/tmp/rkrs2/A/own, /tmp/rkrs2/B/own -- see
    results/2026-12-04-fuse-device/vector-audit-own.json).  The reason our vector form dies
    is still unexplained; scalar is the default because it is the form we have proved.
    """
    # Guard (2026-12-05): a plan that carries vector bursts but is emitted with --burst scalar
    # silently becomes lw/sw pairs, and the resulting program is NOT the form the vendor uses.
    # That mismatch cost two full rounds on the 1536-wide GEMMs, so say it out loud.
    n_vec = sum(1 for e in entries if e[1] == 2)
    if n_vec and burst == "scalar":
        import sys as _sys
        print("WARNING: %d burst(s) in this plan will be emitted as SCALAR lw/sw pairs "
              "(\u2014burst scalar).  The vendor writes descriptor blocks with vector bursts; "
              "pass --burst vector unless you have device evidence for scalar here."
              % n_vec, file=_sys.stderr)
    body = []
    for dst, kind, pay, extra in entries[:-1]:
        if kind == 0:
            body += [f"    li a0, {dst}", f"    li a1, {pay}", "    sw a1, 0(a0)"]
        elif kind in (1, 5):
            # pay is the ABSOLUTE address of the staged slot word (see apply_staged);
            # the device-proven own-8 program loads it the same way
            h = ((pay + 0x800) >> 12) & 0xFFFFF
            l = sx((pay - (h << 12)) & 0xFFF)
            body += [f"    li a0, {dst}", f"    lui t0, {h}", f"    addi t0, t0, {l}",
                     "    lw a2, 0(t0)"]
            body += ([f"    addi a2, a2, {extra}"] if -2048 <= extra < 2048
                     else [f"    li a3, {extra}", "    add a2, a2, a3"])
            if kind == 5:
                body += ["    li t0, 0x0FFFFFFF", "    and a2, a2, t0"]
            body += ["    sw a2, 0(a0)"]
        elif kind == 2:
            h = ((pay + 0x800) >> 12) & 0xFFFFF
            l = sx((pay - (h << 12)) & 0xFFF)
            body += [f"    li a0, {dst}", f"    lui t0, {h}", f"    addi t0, t0, {l}",
                     "    add a2, a5, t0"]
            if burst == "vector":
                body += [f"    li t1, {extra}",
                         "    vsetvli zero, t1, e32, m8, ta, ma",
                         "    vle32.v v8, (a2)", "    vse32.v v8, (a0)"]
            else:
                for w in range(int(extra)):
                    body += [f"    lw a1, {4 * w}(a2)", f"    sw a1, {4 * w}(a0)"]
        elif kind == 6:
            # atomic burst: assemble the whole burst in the RAM scratch (literal words from the
            # payload, pointer words from the staged slots), then one vector store
            srcs = (srcs_map or {}).get(pay)
            if srcs is None:
                raise SystemExit("emit: kind 6 entry without srcs (payload %#x)" % pay)
            h = ((pay + 0x800) >> 12) & 0xFFFFF
            l = sx((pay - (h << 12)) & 0xFFF)
            body += [f"    li a0, {dst}", f"    lui t0, {h}", f"    addi t0, t0, {l}",
                     "    add a2, a5, t0"]
            for i, src in enumerate(srcs):
                if src is None:
                    body += [f"    lw a1, {4 * i}(a2)"]
                else:
                    st = STAGED_SLOTS[src["slot"]]
                    sh = ((st + 0x800) >> 12) & 0xFFFFF
                    sl = sx((st - (sh << 12)) & 0xFFF)
                    body += [f"    lui t0, {sh}", f"    addi t0, t0, {sl}", "    lw a1, 0(t0)"]
                    ad = src.get("addend", 0)
                    if ad:
                        body += ([f"    addi a1, a1, {ad}"] if -2048 <= ad < 2048
                                 else [f"    li t3, {ad}", "    add a1, a1, t3"])
                # ABSOLUTE low RAM, the same address form the staged slot table uses (that
                # form is device-proven; an a5-relative store is not modelled by the emulator
                # and would have shipped untested).
                body += [f"    li t0, {SCRATCH_SUB + 4 * i}", "    sw a1, 0(t0)"]
            body += [f"    li t0, {SCRATCH_SUB}", f"    li t1, {extra}",
                     "    vsetvli zero, t1, e32, m8, ta, ma",
                     "    vle32.v v8, (t0)", "    vse32.v v8, (a0)"]
        elif kind == 3 and poll_mode == "busy_idle":
            # RESTORED to the C-326 device-validated shape, byte for byte, with ONE addition:
            # when the phase-2 loop is exhausted the program jumps to the fail tail instead of
            # falling through to the completion write.  Phase 1 tolerates everything except
            # "BUSY seen"; phase 2 treats "not pure BUSY" as done (that is what the device was
            # proven with; the stricter clean-word test never completed on real hardware).
            body += ["    li t6, 0", "1:", "    csrr t0, 2000",
                     "    li t1, 0x80000300", "    and t0, t0, t1",
                     "    li t1, 0x80000000", "    beq t0, t1, 3f",
                     "    addi t6, t6, 1", f"    li t1, {busy_iters}",
                     "    blt t6, t1, 1b",
                     "3:  li t6, 0", "4:", "    csrr t0, 2000", "    beqz t0, 5f",
                     "    li t1, 0x80000300", "    and t0, t0, t1",
                     "    li t1, 0x80000000", "    bne t0, t1, 5f",
                     "    addi t6, t6, 1", f"    li t1, {POLL_IDLE_ITERS}",
                     "    blt t6, t1, 4b",
                     "    mv a3, t0                 # exhausted (the only addition)",
                     "    j 8f",
                     "5:"]
        elif kind == 3 and poll_mode == "samples":
            # accept idle only after N consecutive idle samples (bounded)
            body += ["    li t6, 0", "    li t5, 0", "1:", "    csrr t0, 2000",
                     "    beqz t0, 2f", "    li t5, 0", "    j     3f",
                     "2:  addi t5, t5, 1", f"    li t1, {idle_samples}",
                     "    bge t5, t1, 5f",
                     "3:  addi t6, t6, 1", f"    li t1, {POLL_IDLE_ITERS}",
                     "    blt t6, t1, 1b",
                     "    mv a3, t0",          # first sighting (samples mode)
                     "    j 8f",
                     "5:"]
        elif kind == 3 and poll_mode == "nop":
            # the vendor's shape: one csrr, a few nops, then the mask/compare decision
            body += ["    li t6, 0", "1:", "    csrr t0, 2000"]
            body += ["    nop"] * nops
            body += ["    beqz t0, 2f", "    li t1, 0x80000300", "    and t0, t0, t1",
                     "    li t1, 0x80000000", "    bne t0, t1, 2f", "    addi t6, t6, 1",
                     f"    li t1, {POLL_LIMIT}", "    blt t6, t1, 1b",
                     "    mv a3, t0",          # first sighting (nop mode)
                     "    j 8f",
                     "2:"]
        elif kind == 3:                         # legacy: first non-busy sample wins
            body += ["    li t6, 0", "1:", "    csrr t0, 2000", "    beqz t0, 2f",
                     "    li t1, 0x80000300", "    and t0, t0, t1", "    li t1, 0x80000000",
                     "    bne t0, t1, 2f", "    addi t6, t6, 1", f"    li t1, {POLL_LIMIT}",
                     "    blt t6, t1, 1b",
                     "    mv a3, t0",          # first sighting (legacy mode)
                     "    j 8f",
                     "2:"]
        else:
            # Fast fail.  An unrecognised kind used to fall through into the poll branch and
            # emit a poll where a burst belonged -- a silent, expensive bug.  Refuse instead.
            raise SystemExit("emit: unknown entry kind %r at addr %#x "
                             "(0 literal, 1/5 staged word, 2 burst, 3 poll, 6 atomic burst)"
                             % (kind, dst))
    # Failure exit.  On a poll timeout: record a diagnostic word and spin forever WITHOUT writing
    # the completion bit, so the host sees an SDK timeout (loud) instead of a bogus success.
    # Diagnostic address = the kind-6 RAM scratch (0x2D000, inside the command block).  It is the
    # only non-MMIO location our programs provably write; writing 0xDEAD0001 to PC+0x60 would be
    # device-proven writable too, but a driver that accepts any non-zero value there would report
    # SUCCESS -- which is exactly the failure mode we are eliminating.
    body += ["    j 9f                       # success: skip the fail tail",
             "8:  li t0, %d" % SCRATCH_SUB,
             "    sw a3, 0(t0)             # diagnostic = FIRST status word that went bad",
             "    sw a3, 4(t0)             # twice, so a torn write shows up",
             "7:  j 7b                     # spin: no completion bit, no further MMIO",
             "9:"]
    return "\n".join(body)


def build(model, trace_path, out, max_entries=None, code_sub=CODE_SUB, pay_sub=PAY_SUB,
          exec_params_sub=EXEC_PARAMS_SUB, payload_after_code=False, staged="absolute",
          burst="scalar", poll_mode="busy_idle", busy_iters=POLL_BUSY_ITERS,
          idle_samples=POLL_IDLE_SAMPLES, nops=5, literal_from_image=False,
          layout_base=None):
    tr = json.load(open(trace_path))["trace"]
    if max_entries is not None:
        tr = tr[:max_entries]
    import os as _os
    if _os.environ.get("RK1828_NO_SPLIT"):
        tr, staged_addrs = resolve_slot_names(tr)
    else:
        tr, staged_addrs = resolve_slot_names(split_src_bursts(tr))

    def assemble(pay):
        srcs_map = {}
        entries, payload = R.build_entries_from_trace(tr, code_sub, pay, srcs_out=srcs_map,
                                                 literal_from_image=literal_from_image)
        entries = apply_staged(entries, staged_addrs)
        asm = (f"""
    .option norvc
    .section .text,"ax",@progbits
    .org {hex(code_sub)}
_prog:
""" + slot_prologue(code_sub if layout_base is None else layout_base, exec_params_sub, staged)
             + emit(entries, code_sub, burst, poll_mode, busy_iters, idle_samples, nops,
                    srcs_map) + f"""
    lui   t0, 1048320
    li    t1, 1
    sw    t1, 96(t0)            # PC+0x60 = 1
3:  j     3b
""")
        with tempfile.TemporaryDirectory() as td:
            s, o, b = (os.path.join(td, n) for n in ("p.s", "p.o", "p.bin"))
            open(s, "w").write(asm)
            subprocess.run(["llvm-mc-16", "-triple=riscv32", "-mattr=+m,+a,+f,+v",
                            "-filetype=obj", s, "-o", o], check=True, capture_output=True)
            subprocess.run(["llvm-objcopy-16", "-O", "binary", "--only-section=.text", o, b],
                           check=True, capture_output=True)
            blob = open(b, "rb").read()
        assert all(x == 0 for x in blob[:code_sub]), "unexpected non-zero .org padding"
        return blob[code_sub:], entries, payload

    prog, entries, payload = assemble(pay_sub)
    if payload_after_code:
        # One contiguous blob (code then payload).  The payload's own offsets are
        # code-relative, so the pair relocates as a unit -- but the payload start depends on
        # the program length, and the deltas decide whether an addend fits in an addi, so
        # iterate to a fixed point.
        for _ in range(6):
            want = (code_sub + len(prog) + 511) & ~511
            prog, entries, payload = assemble(want)
            if (code_sub + len(prog) + 511) & ~511 == want:
                pay_sub = want
                break
        else:
            raise SystemExit("payload placement did not converge")
    data = bytearray(open(model, "rb").read())
    # bidirectional overlap check: neither region may touch the other, in either order
    code_lo, code_hi = code_sub, code_sub + len(prog)
    pay_lo, pay_hi = pay_sub, pay_sub + len(payload) if payload else pay_sub
    if payload and not (code_hi <= pay_lo or pay_hi <= code_lo):
        raise SystemExit("code [0x%x,0x%x) overlaps payload [0x%x,0x%x)"
                         % (code_lo, code_hi, pay_lo, pay_hi))
    for lo, hi, what in ((code_lo, code_hi, "code"), (pay_lo, pay_hi, "payload")):
        if hi > len(data) - SUB_OFF:
            raise SystemExit("%s runs past the image end" % what)
        if any(data[SUB_OFF + lo:SUB_OFF + hi]):
            raise SystemExit("%s region is not zero-filled (0x%x..0x%x)" % (what, lo, hi))
    data[SUB_OFF + code_sub:SUB_OFF + code_sub + len(prog)] = prog
    if payload:
        data[SUB_OFF + pay_sub:SUB_OFF + pay_sub + len(payload)] = payload
    # post-write verification: both regions must still hold exactly what we wrote
    if bytes(data[SUB_OFF + code_sub:SUB_OFF + code_sub + len(prog)]) != prog:
        raise SystemExit("code region was modified after placement")
    if payload and bytes(data[SUB_OFF + pay_sub:SUB_OFF + pay_sub + len(payload)]) != payload:
        raise SystemExit("payload region was modified after placement")
    struct.pack_into("<I", data, SUB_OFF + BOOT_ENTRY, code_sub)
    open(out, "wb").write(bytes(data))
    contiguous = pay_sub == ((code_sub + len(prog) + 511) & ~511)
    return {"code_sub": hex(code_sub), "payload_sub": hex(pay_sub),
            "exec_params_sub": hex(exec_params_sub),
            "prog_bytes": len(prog), "payload_bytes": len(payload),
            "contiguous_payload": contiguous,
            # own_llm_model --program-from copies program_bytes from the entry point, so a
            # contiguous blob must be counted to the END of the payload -- including the
            # 512-byte alignment pad between code and payload, which the emitted deltas
            # already account for
            "program_bytes": ((pay_sub - code_sub) + len(payload)) if contiguous else len(prog),
            "entries": len(entries),
            "kinds": {str(k): sum(1 for e in entries if e[1] == k) for k in range(6)},
            "out_sha256": hashlib.sha256(bytes(data)).hexdigest()}


def _emulated_events(trace):
    """('w'|'v'|'poll', addr, words) for an emulator trace, reads excluded."""
    out = []
    for ev in trace:
        if ev["kind"] == "poll":
            out.append(("poll", 0, ()))
        elif ev["kind"] == "w":
            out.append(("w", ev["addr"], (ev["value"] & 0xFFFFFFFF,)))
        elif ev["kind"] in ("v", "v16", "v8"):
            out.append(("v", ev["addr"], tuple(w & 0xFFFFFFFF for w in ev["words"])))
    return out


def self_check(out, code_sub=CODE_SUB, limit=400000, exec_params_sub=EXEC_PARAMS_SUB,
               plan=None, staged="absolute"):
    """Emulate the generated program, then compare its write stream with the plan's.

    The slot table is injected at the address the PROGRAM assumes (SUB_OFF +
    exec_params_sub), not at the donor container's own exec_params, so the check stays
    meaningful whatever image the program was grafted onto.
    """
    import rk1828_emulate as emu
    import rk1828_retarget as rt
    _, insns = rt.disassemble(out, SUB_OFF + code_sub, len(open(out,"rb").read()))
    e = emu.Emu(open(out, "rb").read(), SUB_OFF + code_sub, limit,
                {i["pc"]: i for i in insns})
    ep = SUB_OFF + exec_params_sub
    # Emu ships a default slot table for the FROZEN legacy exec_params block (0xa60).  A
    # program that uses a different exec_params offset would read that block's entries by
    # accident (exec_params+0x98 lands on the legacy io_addr[0]), so drop everything above
    # the device-register window and install the sentinel table where THIS program looks.
    e.dev = {k: v for k, v in e.dev.items() if k < 0x100}
    e.dev.update({ep + off: val for off, val in emu.EXEC_PARAMS_SENTINELS})
    if staged == "absolute":
        # the staged table is written to fixed low-RAM absolutes; make sure those words exist
        # in the emulated image and hold the same sentinels, so "staged value + addend"
        # resolves identically to the device
        need = max(STAGED_SLOTS.values()) + 4
        if len(e.mem) < need:
            e.mem = bytearray(e.mem) + bytearray(need - len(e.mem))
        for name, off in dict(STAGED_SLOTS, **STAGED_AUX).items():
            raw = dict(emu.EXEC_PARAMS_SENTINELS).get(
                {"internal_addr": 0x10, "const_addr": 0x08, "io_addr0": 0x88,
                 "io_addr1": 0x90, "io_addr2": 0x98, "core_mask": 0x50,
                 "core_id": 0x04}[name], 0)
            e.mem[off:off + 4] = struct.pack("<I", raw & 0xFFFFFFFF)
    prev, same = None, 0
    while e.steps < limit:
        if not e.step():
            break
        if e.pc == prev:
            same += 1
            if same > 3:
                break
        else:
            same = 0
        prev = e.pc
    w = [x for x in e.trace if x["kind"] == "w"]
    completion = any(x["addr"] == 0xFFF00060 and x["value"] == 1 for x in w)
    rec = {"steps": e.steps, "status": e.status, "writes": len(w),
           "completion_seen": completion,
           "first_writes": [(hex(x["addr"]), hex(x["value"])) for x in w[:6]],
           "last_writes": [(hex(x["addr"]), hex(x["value"])) for x in w[-4:]]}
    if plan:
        import rk1828_plan_elementwise as ew
        got, ref = _emulated_events(e.trace), ew.events_of(plan)
        prefix, trailing = got[:len(ref)], got[len(ref):]
        diffs = ew.compare_events(prefix, ref)
        # the emitter's own epilogue writes PC+0x60 = 1 and spins: that is ours, not the plan
        ours = [t for t in trailing if t[:2] != ("w", 0xFFF00060)]
        # word-stream comparison: a scalar program writes the same words as the plan's
        # bursts, one at a time, so grouping differs while the device-visible stream does not
        def flat(evs):
            """Every (addr, value) the stream writes, bursts expanded, polls dropped."""
            out = []
            for k, addr, words in evs:
                if k == "poll":
                    continue
                for i, w in enumerate(words):
                    out.append((addr + 4 * i, w))
            return out
        # the emitter's own epilogue writes PC+0x60 = 1 after the plan's last word
        gw, rw = flat(got), flat(ref)
        while gw and gw[-1] == (0xFFF00060, 1):
            gw.pop()
        wdiff = [(i, a, b) for i, (a, b) in enumerate(zip(gw, rw)) if a != b]
        if len(gw) != len(rw):
            wdiff.append((min(len(gw), len(rw)), ("len", len(gw)), ("len", len(rw))))
        rec.update({"n_diff_words": len(wdiff), "first_word_diffs": wdiff[:5],
                    "same_word_stream": not wdiff,
                    "n_words_emulated": len(gw), "n_words_plan": len(rw)})
        rec.update({"plan": os.path.abspath(plan), "n_diff": len(diffs),
                    "n_events_emulated": len(prefix), "n_events_plan": len(ref),
                    "first_diffs": diffs[:5],
                    "trailing_events": [[k, hex(a)] for k, a, _ in trailing],
                    "trailing_is_completion_only": not ours,
                    "same_stream": not diffs and not ours})
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--trace", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-entries", type=int, default=None)
    ap.add_argument("--json", default=None)
    ap.add_argument("--no-self-check", action="store_true")
    ap.add_argument("--code-sub", default=hex(CODE_SUB))
    ap.add_argument("--layout-base", default=None,
                    help="base used for the auipc-relative constants; defaults to --code-sub (C-763)")
    ap.add_argument("--pay-sub", default=hex(PAY_SUB))
    ap.add_argument("--payload-after-code", action="store_true",
                    help="place the group payloads right after the code so program and "
                         "payload travel as one relocatable blob")
    ap.add_argument("--exec-params-sub", default="auto",
                    help="sub-image offset of exec_params this program will use")
    ap.add_argument("--literal-from-image", action="store_true",
                    help="emit plain constants as lw from an image word + sw (C-644)")
    ap.add_argument("--poll-mode", choices=("busy_idle", "samples", "nop", "legacy"),
                    default="busy_idle",
                    help="completion handshake after each kick.  busy_idle (default) waits "
                         "for the busy bit to APPEAR and then to clear, so it cannot return "
                         "before the DPU has picked the descriptor up; samples accepts idle "
                         "only after N consecutive idle reads; nop reproduces the vendor's "
                         "nop-padded loop; legacy is the old first-non-busy shape, which "
                         "loses an instance descriptor on hardware (README 3h)")
    ap.add_argument("--poll-busy-iters", type=int, default=POLL_BUSY_ITERS)
    ap.add_argument("--poll-idle-samples", type=int, default=POLL_IDLE_SAMPLES)
    ap.add_argument("--poll-nops", type=int, default=5)
    ap.add_argument("--burst", choices=("scalar", "vector"), default="scalar",
                    help="descriptor-group copy form; scalar is what every device-proven "
                         "container uses")
    ap.add_argument("--staged", choices=("absolute", "image"), default="absolute",
                    help="where the slot table is staged: absolute low RAM (the form the "
                         "own-8 container proved on device) or a5-relative (emulator-only "
                         "convenience, NOT proven on hardware)")
    args = ap.parse_args()
    code_sub = int(args.code_sub, 0)
    if args.exec_params_sub == "auto":
        # Read it out of the image: 0x60 for the 2026-12-05 m46a/own3 family; a wrong
        # constant silently turns every slot read into garbage (C-786).
        eps = _ep_from_image(open(args.model, "rb").read())
    else:
        eps = int(args.exec_params_sub, 0)
    layout_base = int(args.layout_base, 0) if args.layout_base else None
    rec = build(args.model, args.trace, args.out, args.max_entries, code_sub=code_sub,
                layout_base=layout_base,
                pay_sub=int(args.pay_sub, 0), exec_params_sub=eps,
                payload_after_code=args.payload_after_code, staged=args.staged,
                burst=args.burst, poll_mode=args.poll_mode,
                busy_iters=args.poll_busy_iters, idle_samples=args.poll_idle_samples,
                nops=args.poll_nops, literal_from_image=args.literal_from_image)
    if not args.no_self_check:
        rec["self_check"] = self_check(args.out, code_sub=code_sub,
                                       exec_params_sub=eps, plan=args.trace,
                                       staged=args.staged)
    text = json.dumps(rec, indent=1)
    print(text)
    if args.json:
        open(args.json, "w").write(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
