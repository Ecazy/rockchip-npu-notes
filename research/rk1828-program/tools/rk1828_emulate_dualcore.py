#!/usr/bin/env python3
"""Offline candidate dual-core command-trace probe (NOT a certified plan).

The two core command segments are executed with their own local image bases and local
exec_params views.  Low window 0/4 is a shared inter-core semaphore candidate:
  * write to addr 0: set bit (value & 31);
  * write to addr 4: clear bits in the written mask.
This candidate is derived from the barrier code (core0 writes 3, core1 writes 4 and
core0 waits for 0x18), but has NOT been validated against a complete hardware trace.
No device is touched.
"""
from __future__ import annotations
import argparse, json, sys, tempfile
from collections import Counter
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import rk1828_command_scan as base
import rk1828_emulate as emu
from rk1828_trace_sub import parse_header
from rk1828_multicore_layout import normalize_bytes


class SemEmu(emu.Emu):
    def store(self, addr, value, size=4, taint=None):
        if addr < 0x1000 and self.shared_dev is not None:
            if addr == 0:
                self.trace.append({"kind": "w", "addr": addr, "value": value})
                self.shared_dev[0] = self.shared_dev.get(0, 0) | (1 << (value & 31))
                return
            if addr == 4:
                self.trace.append({"kind": "w", "addr": addr, "value": value})
                self.shared_dev[0] = self.shared_dev.get(0, 0) & ~value
                return
        return super().store(addr, value, size, taint)


def segments(blob: bytes):
    pos, p = [], 0
    while True:
        p = blob.find(b"NNRV", p)
        if p < 0:
            break
        pos.append(p); p += 1
    return [(pos[i] - 16, pos[i + 1] if i + 1 < len(pos) else len(blob))
            for i in range(len(pos))], pos


def run(model: str, weight: str, budget: int = 2_000_000):
    m = Path(model).read_bytes(); w = Path(weight).read_bytes()
    segs, pos = segments(m)
    if len(segs) != 2:
        raise SystemExit("expected exactly two core command segments; got %d" % len(segs))
    # per-core weight payloads: two 512-byte headers plus payloads, task order
    # derive from weight file length and segment metadata is left to layout/bindings;
    # for this fixture use the known task payload sizes from bindings if available.
    bindings = None
    bp = Path(model).parent.parent / ".." / "core2-3op" / "bindings.json"
    # Caller can pass an explicit bindings path via env; this tool only needs the
    # total weight file.  Use a simple split for the checked core2 fixture.
    if len(w) == 16896:
        weights = [(512, 10752), (11264, 16896)]
    else:
        raise SystemExit("weight payload split unknown for this file; pass a matching binder")
    shared = {0: 0, 4: 0x00030067}
    emus = []
    for cid, (start, end) in enumerate(segs):
        local = m[start:end] + bytearray(0x60000)
        hdr = parse_header(local)
        ep = hdr["exec_params_sub"]
        text = base.disassemble_llvm(local[0xa100:min(len(local), 0x60000)], 0xa100,
                                     tempfile.mkdtemp())
        insns, unknown = base.parse_llvm(text)
        dec = {x["pc"]: x for x in insns}
        e = SemEmu(local, 0xa110, budget, dec)
        e.persist_low = True
        e.shared_dev = shared
        internal = (0x04440000, 806912) if cid == 0 else (0x05550000, 606208)
        e.mem_segments = [(0x01110000, bytearray(w[weights[cid][0]:weights[cid][1]])),
                          (internal[0], bytearray(internal[1]))]
        e.dev.update({0x4: 0x00030067, ep: 0x45584D44, ep + 4: cid, ep + 8: 0x01110000,
                      ep + 0x50: 3, ep + 0x88: 0x02220000, ep + 0x90: 0x03330000,
                      ep + 0x10: internal[0], ep + 0x18: 0x05550000})
        emus.append(e)
    # interleave until both are terminal/self-loop/budget
    prev = [None, None]; same = [0, 0]
    for _ in range(budget):
        for i, e in enumerate(emus):
            if e.status == "ok" and e.pc != 0:
                e.step()
                if e.pc == prev[i]:
                    same[i] += 1
                else:
                    same[i] = 0; prev[i] = e.pc
        if all(e.status != "ok" or e.pc == 0 or same[i] > 8 for i, e in enumerate(emus)):
            break
    out = {"model": str(Path(model).resolve()), "model_sha256": __import__("hashlib").sha256(m).hexdigest(),
           "weight": str(Path(weight).resolve()), "weight_sha256": __import__("hashlib").sha256(w).hexdigest(),
           "segments": [{"core": i, "nnrv_file_offset": pos[i],
                         "segment_file_range": [pos[i], b],
                         "segment_size": b - pos[i],
                         "local_image_range": [a, b]} for i, (a, b) in enumerate(segs)],
           "sync_semantics_candidate": "same-core set-bit/clear-mask REFUTED by C-119 local assignment diagnostic; cross-core visibility unresolved",
           "shared0_final": shared.get(0, 0),
           "cores": []}
    for i, e in enumerate(emus):
        out["cores"].append({"core": i, "steps": e.steps, "status": e.status, "pc": hex(e.pc),
                             "polls": e.polls,
                             "counts": dict(Counter(x["kind"] for x in e.trace)),
                             "trace": e.trace})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--weight", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--budget", type=int, default=2_000_000)
    a = ap.parse_args()
    r = run(a.model, a.weight, a.budget)
    Path(a.out).write_text(json.dumps(r, indent=1) + "\n")
    print(json.dumps({k: r[k] for k in ("segments", "sync_semantics_candidate", "shared0_final")}, indent=1))
    print(json.dumps([{k: c[k] for k in ("core", "steps", "status", "pc", "polls", "counts")}
                      for c in r["cores"]], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
