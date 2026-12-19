#!/usr/bin/env python3
"""Verify a widened producer container against its narrow twin: the delivery contract.

The contract (C-452) is "same program, same write stream, wider declared output".  Widening is
just an `rk1828_own_llm_model --oc N --output-bytes M` rebuild -- this checker certifies the
three invariants that make it safe, so the capability is a reusable rule, not a per-model patch:

  1. the RV32 program region is byte-identical between the two containers;
  2. the emulated MMIO write streams are event-for-event identical;
  3. every output-side write target stays inside the NARROW length, i.e. the widened tail is
     never touched by the producer (so it must be zeroed by the allocator, which is the one
     invariant that still needs device evidence).

Only these four descriptor fields may differ (each appears twice in the fbs):
  plan_size, stride[0], output_shape[1], output_orig[1]   -- align-desc DESC-TABLE.md
"""
import argparse, json, subprocess, sys, tempfile
from pathlib import Path

BASE = Path("/home/maoyu/Documents/code/rockchip-npu-notes/research/rk1828-program")
PY = str(BASE / ".venv/bin/python")


def program_region(model: Path) -> bytes:
    """The RV32 program: the container's code block, located by the NNRV entry."""
    b = model.read_bytes()
    i = b.find(b"NNRV")
    if i < 0:
        raise SystemExit("%s: no NNRV marker" % model)
    return b[i:]


def emulate(model: Path, out: Path) -> list:
    """Emulate `model` and return its MMIO write stream.

    `out` is a scratch path owned by the caller: the emulator dump is a recomputable by-product,
    so it must never land next to the archived container it was derived from."""
    r = subprocess.run([PY, str(BASE / "tools/rk1828_emulate.py"), "--model", str(model),
                        "--out", str(out)], capture_output=True, text=True)
    if r.returncode:
        raise SystemExit("emulate failed for %s: %s" % (model, (r.stderr or r.stdout)[-400:]))
    d = json.loads(out.read_text())
    tr = d.get("trace") or []
    w = []
    for e in tr:
        if not isinstance(e, dict):
            continue
        if e.get("kind") == "w":
            w.append((e["addr"], e.get("value")))
        elif e.get("kind") in ("v", "v16", "v8"):
            st = 4 if e["kind"] == "v" else (2 if e["kind"] == "v16" else 1)
            for k, x in enumerate(e.get("words") or []):
                w.append((e["addr"] + st * k, x))
    return w


def byte_diff(a: bytes, b: bytes) -> list:
    """Contiguous differing runs, as (start, length) pairs."""
    runs, i, n = [], 0, min(len(a), len(b))
    while i < n:
        if a[i] != b[i]:
            j = i
            while j < n and a[j] != b[j]:
                j += 1
            runs.append((i, j - i))
            i = j
        else:
            i += 1
    return runs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--narrow", required=True)
    ap.add_argument("--wide", required=True)
    ap.add_argument("--narrow-bytes", type=int, required=True, help="declared output bytes of the narrow container")
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    n, w = Path(a.narrow), Path(a.wide)
    rec = {"narrow": str(n), "wide": str(w), "narrow_bytes": a.narrow_bytes}

    # 1. program region identical
    pn, pw = program_region(n / "model.rknn"), program_region(w / "model.rknn")
    rec["program_bytes"] = [len(pn), len(pw)]
    rec["program_identical"] = pn == pw

    # 2. write streams identical -- both dumps go to a scratch dir, so checking the archived pair
    #    reads the archive and never writes into it
    with tempfile.TemporaryDirectory(prefix="rk1828-widen-check-") as scratch:
        wn = emulate(n / "model.rknn", Path(scratch) / "emu-narrow.json")
        ww = emulate(w / "model.rknn", Path(scratch) / "emu-wide.json")
    rec["writes"] = [len(wn), len(ww)]
    rec["streams_identical"] = wn == ww

    # 3. the widened tail is never written
    tail_start = a.narrow_bytes
    touched = []
    for addr, _v in ww:
        if isinstance(addr, int) and 0x4000000 <= addr <= 0x9000000:
            if addr >= tail_start:
                touched.append(hex(addr))
    rec["tail_writes"] = touched[:8]
    rec["tail_untouched"] = not touched

    # what changed at all
    rn = byte_diff((n / "model.rknn").read_bytes(), (w / "model.rknn").read_bytes())
    rec["container_diff_runs"] = [[hex(s), ln] for s, ln in rn]
    rec["container_diff_bytes"] = sum(ln for _s, ln in rn)

    ok = rec["program_identical"] and rec["streams_identical"] and rec["tail_untouched"]
    rec["verdict"] = "PASS" if ok else "FAIL"
    print("program identical : %s  (%d vs %d bytes)" % (rec["program_identical"], *rec["program_bytes"]))
    print("streams identical : %s  (%d vs %d writes)" % (rec["streams_identical"], *rec["writes"]))
    print("tail untouched    : %s  (narrow bytes %d, writes >= that: %d)"
          % (rec["tail_untouched"], a.narrow_bytes, len(touched)))
    print("container diff    : %d bytes in %d runs" % (rec["container_diff_bytes"], len(rn)))
    print("WIDEN CONTRACT:", rec["verdict"])
    if a.json:
        Path(a.json).write_text(json.dumps(rec, indent=1))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
