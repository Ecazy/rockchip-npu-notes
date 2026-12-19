#!/usr/bin/env python3
"""Read the container's data table back from the device at run time.

Why: a replay program bakes the descriptor words it captured offline.  If the runtime
rewrites parts of the image data region at load (the table the vendor program copies into
its register groups), the baked words are stale and the DPU gets descriptors that point at
template addresses.  This tool copies 16 words of that region into the output tensor from a
program running on the card, so file content and runtime content can be compared directly.

Usage: python3 tools/rk1828_table_readback.py [--container ...] [--weight ...] [--input ...]
The program is written at CODE (NNRV-relative 0xa100) and the entry is pointed at it.  The
last output word is a sentinel, so "no sentinel" always means "the program did not run".
"""
import argparse, json, os, struct, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import emit_own_program as E
import rk1828_onboard as ob

CODE = 0xa100            # entry field value (NNRV-relative)
NNRV_FILE = 0x940        # measured for the official layer-0 container
TABLE_SUB = 0x20200      # file 0x20b40 relative to the NNRV header
NWORDS = 16


def build(nwords=NWORDS):
    body = [
        "    auipc  t0, 0",
        "    li     t1, %d" % CODE,
        "    sub    t2, t0, t1                 # t2 = image base (NNRV header address)",
        "    addi   a0, t2, 0x60               # exec_params",
        "    lw     a1, 144(a0)                # io_addr1 = output tensor",
        "    li     t6, 0x3fffffff",
        "    and    a1, a1, t6",
        "    li     t3, %d" % TABLE_SUB,
        "    add    t3, t2, t3                 # table address",
        "    li     t4, %d" % nwords,
        "1:  lw     t5, 0(t3)",
        "    sw     t5, 0(a1)",
        "    addi   t3, t3, 4",
        "    addi   a1, a1, 4",
        "    addi   t4, t4, -1",
        "    bnez   t4, 1b",
        "    li     t5, 0x5a5a5a5a",
        "    sw     t5, 0(a1)                  # sentinel: proves the program ran",
    ]
    asm = E.HEADER.format(code=hex(CODE)) + "\n".join(body) + """
    lui   t0, 1048320
    li    t1, 1
    sw    t1, 96(t0)
1:  j      1b
"""
    return E._assemble(asm, CODE)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--container", default="results/2026-12-01-official-layer/vendor/model_full.rknn")
    ap.add_argument("--weight", default="results/2026-12-01-official-layer/vendor/model_full.weight")
    ap.add_argument("--input", default="results/2026-12-01-official-layer/x.npy")
    ap.add_argument("--out", default="results/2026-12-08-layer0-replay/table-readback")
    ap.add_argument("--nwords", type=int, default=NWORDS)
    ap.add_argument("--skip-device", action="store_true")
    a = ap.parse_args()
    out = os.path.join(BASE, a.out)
    os.makedirs(out, exist_ok=True)
    model_path = os.path.join(BASE, a.container)
    prog = build(a.nwords)
    d = bytearray(open(model_path, "rb").read())
    i = d.find(b"NNRV")
    struct.pack_into("<I", d, i + 8, CODE)
    d[NNRV_FILE + CODE:NNRV_FILE + CODE + len(prog)] = prog
    ck = os.path.join(out, "TABLE_READ.rknn")
    open(ck, "wb").write(bytes(d))
    rec = {"container": a.container, "program_bytes": len(prog), "entry": hex(CODE),
           "table_sub": hex(TABLE_SUB), "nwords": a.nwords,
           "file_words": [hex(w) for w in struct.unpack_from("<%dI" % a.nwords, open(model_path, "rb").read(), NNRV_FILE + TABLE_SUB)],
           "sha256": ob.sha256_file(ck)}
    if a.skip_device:
        json.dump(rec, open(os.path.join(out, "readback.json"), "w"), indent=1)
        print(json.dumps(rec, indent=1))
        return 0
    x = np.load(os.path.join(BASE, a.input))
    ob.health_check(out, "readback-pre")
    run = ob.run_device(ck, os.path.join(BASE, a.weight), x, out, 240)
    rec["run"] = run
    dev = np.load(run["out_npy"]).astype(np.float32).reshape(-1) if run["out_npy"] else None
    if dev is None:
        rec["verdict"] = "FAIL no output"
    else:
        lanes = dev.astype(np.float16).view(np.uint16)
        words = [int(lanes[2 * k]) | (int(lanes[2 * k + 1]) << 16) for k in range(a.nwords)]
        sentinel = int(lanes[2 * a.nwords]) | (int(lanes[2 * a.nwords + 1]) << 16)
        rec["device_words"] = [hex(w) for w in words]
        rec["sentinel"] = hex(sentinel)
        rec["sentinel_ok"] = sentinel == 0x5A5A5A5A
        rec["runtime_differs_from_file"] = [hex(w) for w in words] != rec["file_words"]
        rec["verdict"] = "RAN" if rec["sentinel_ok"] else "FAIL sentinel"
    json.dump(rec, open(os.path.join(out, "readback.json"), "w"), indent=1)
    same = sum(1 for x, y in zip(rec["file_words"], rec.get("device_words", [])) if x == y)
    rec["n_same"] = same
    json.dump(rec, open(os.path.join(out, "readback.json"), "w"), indent=1)
    print(json.dumps({k: rec[k] for k in ("sentinel", "sentinel_ok", "runtime_differs_from_file", "verdict")}, indent=1))
    print("words identical to file: %d / %d" % (same, len(rec["file_words"])))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
