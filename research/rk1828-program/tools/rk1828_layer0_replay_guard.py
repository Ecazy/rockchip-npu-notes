#!/usr/bin/env python3
"""Layer-0 replay guard: the official container's program consumes image data.

Measured fact (2026-12-08): the vendor program of
results/2026-12-01-official-layer/vendor/model_full.rknn derives 361 of its 3246
writes (182 of 288 register-group vector bursts + 179 scalar writes) from the image
bytes in [0x20b40, 0x2545a).  Zeroing that range leaves the event count and control
flow unchanged but changes those values, so any replay program written over the
container must keep the range intact.

That range is the whole reason a replay program may not simply grow from the code
base (0xaa40) into the tail: the largest safe program is
0x20b40 - 0xaa40 = 90368 bytes.

Subcommands
  probe --out X.json   re-derive the dependency: emulate the vendor program twice
                       (pristine vs table zeroed) and diff the write stream.
  check MODEL          audit one built container: how many bytes of the data range
                       it changes / how many vendor-nonzero bytes it destroys.
                       Exit 1 when any vendor byte in the range is destroyed.

Offline only: the emulator never opens the device.
"""
import argparse, json, os, struct, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
sys.path.insert(0, HERE)

VENDOR = os.path.join(BASE, "results/2026-12-01-official-layer/vendor/model_full.rknn")
TABLE = (0x20b40, 0x2545a)          # measured for this container (see module docstring)
CODE = (0xaa40, 0x2f540)            # emulator window used for every trace below
EMU = [sys.executable, os.path.join(HERE, "rk1828_emulate.py"),
       "--geometry", "explicit", "--entry", "0x%x" % CODE[0],
       "--code-start", "0x%x" % CODE[0], "--code-end", "0x%x" % CODE[1],
       "--dev-0x04", "0x00030067"]


def _emulate(blob: bytes, tag: str) -> dict:
    tmp = "/tmp/rk1828-l0guard-%s" % tag
    open(tmp + ".rknn", "wb").write(blob)
    r = subprocess.run(EMU + ["--model", tmp + ".rknn", "--out", tmp + ".json"],
                       capture_output=True, text=True)
    if r.returncode not in (0, 1) or not os.path.exists(tmp + ".json"):
        raise SystemExit("emulation failed for %s:\n%s%s" % (tag, r.stdout, r.stderr))
    return json.load(open(tmp + ".json"))


def _writes(rec: dict):
    return [(e.get("kind"), e.get("addr"), e.get("value"), tuple(e.get("words") or ()))
            for e in rec["trace"] if e.get("kind") in ("w", "v")]


def probe(out: str) -> int:
    blob = open(VENDOR, "rb").read()
    base = _emulate(blob, "base")
    lo, hi = TABLE
    z = bytearray(blob); z[lo:hi] = bytes(hi - lo)
    zero = _emulate(bytes(z), "table0")
    gap_lo, gap_hi = 0x16b02, lo
    g = bytearray(blob); g[gap_lo:gap_hi] = bytes(gap_hi - gap_lo)
    gap = _emulate(bytes(g), "gap0")
    a, b, c = _writes(base), _writes(zero), _writes(gap)
    rec = {"vendor": os.path.relpath(VENDOR, BASE),
           "table_range": [hex(lo), hex(hi)], "code_range": [hex(CODE[0]), hex(CODE[1])],
           "max_safe_program_bytes": lo - CODE[0],
           "vehicle": {"status": base["status"], "steps": base["steps"],
                       "writes": base["writes"], "events": len(a)},
           "table_zeroed": {"status": zero["status"], "events": len(b),
                            "same_stream": b == a,
                            "differing": sum(1 for x, y in zip(a, b) if x != y),
                            "differing_by_kind": {
                                k: sum(1 for x, y in zip(a, b) if x != y and x[0] == k)
                                for k in ("w", "v")}},
           "gap_zeroed": {"status": gap["status"], "events": len(c),
                          "same_stream": c == a,
                          "differing": sum(1 for x, y in zip(a, c) if x != y)},
           "conclusion": ("the vendor program reads [%s,%s); a replay program must keep "
                          "those bytes" % (hex(lo), hex(hi)))}
    if out:
        json.dump(rec, open(out, "w"), indent=1)
    print(json.dumps(rec, indent=1))
    return 0 if (not rec["table_zeroed"]["same_stream"]
                 and rec["gap_zeroed"]["same_stream"]) else 1


def check(model: str) -> int:
    vendor = open(VENDOR, "rb").read()
    cand = open(model, "rb").read()
    lo, hi = TABLE
    if len(cand) != len(vendor):
        print("FAIL length %d != vendor %d" % (len(cand), len(vendor)))
        return 1
    changed = [i for i in range(lo, hi) if cand[i] != vendor[i]]
    destroyed = [i for i in changed if vendor[i]]
    last = max((i for i in range(CODE[0], len(cand)) if cand[i] != vendor[i]), default=None)
    rec = {"model": os.path.relpath(model, BASE), "sha256": os.popen("sha256sum %s" % model).read().split()[0],
           "table_range": [hex(lo), hex(hi)],
           "bytes_changed_in_table": len(changed),
           "vendor_nonzero_destroyed": len(destroyed),
           "last_changed": hex(last) if last is not None else None,
           "table_intact": not destroyed,
           "verdict": "OK" if not destroyed else "FAIL table damaged -> replay values cannot be trusted"}
    print(json.dumps(rec, indent=1))
    return 0 if not destroyed else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("probe", "check"))
    ap.add_argument("model", nargs="?")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.cmd == "probe":
        return probe(a.out)
    if not a.model:
        raise SystemExit("check needs MODEL")
    return check(a.model)


if __name__ == "__main__":
    raise SystemExit(main())
