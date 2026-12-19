#!/usr/bin/env python3
"""Make a command-only diagnostic variant: task1 writes a known FP16 constant to io1.

The FBS, weights, task/output/internal/allocation bindings and task0 command are kept
byte-identical.  Only the second NNRV segment's code/entry is replaced by a self-written
RV32 program that:
  * reads exec_params.io_addr[1] (offset 0x90);
  * writes 2304 copies of a chosen 32-bit pattern (two FP16 values each);
  * writes PC+0x60=1 and spins.

This is a diagnostic for the task1 io1/host-export path, not a marker and not a final
multi-core candidate.  Build only; no device execution in this tool.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import emit_own_program as eop  # noqa: E402
import rk1828_single_core_command_audit as audit  # noqa: E402


def build_constant_fill(code_sub: int, pattern: int, words: int = 2304) -> bytes:
    hi, lo = eop._pcrel(code_sub, 0x60)  # exec_params is NNRV-relative 0x60 in this carrier
    asm = eop.HEADER.format(code=hex(code_sub)) + f"""
    auipc  a0, 0
    lui    t3, {hi}
    addi   t3, t3, {lo}
    add    a0, a0, t3               # a0 = exec_params
    lw     a1, 0x90(a0)             # a1 = io_addr[1] low 32 bits
    li     t2, {hex(pattern)}
    li     t0, {words}
1:  sw     t2, 0(a1)
    addi   a1, a1, 4
    addi   t0, t0, -1
    bnez   t0, 1b
    lui    t0, 0xfff00
    li     t1, 1
    sw     t1, 96(t0)               # PC+0x60 = 1
2:  j      2b
"""
    return eop._assemble(asm, code_sub)


def make_probe(model: str, out: str, pattern: int, words: int = 2304,
               segment_index: int = 1, code_sub: int = 0x1502c) -> dict:
    data = bytearray(Path(model).read_bytes())
    src = audit._load_container(Path(model))
    cmd_off = int(src["layout"]["network_offset"])
    cmd = src["command_image"]
    offs = audit._nnrv_offsets(cmd)
    if len(offs) <= segment_index:
        raise SystemExit("segment_index out of range")
    seg_off = offs[segment_index]
    seg = cmd[seg_off:]
    if seg[:4] != b"NNRV":
        raise SystemExit("target segment is not NNRV")
    old_entry = struct.unpack_from("<I", seg, 8)[0]
    prog = build_constant_fill(code_sub, pattern, words)
    if code_sub + len(prog) > len(seg):
        raise SystemExit("program does not fit target segment")
    # Patch code and segment boot entry.  FBS and all non-command bytes remain untouched.
    start = cmd_off + seg_off
    data[start + code_sub:start + code_sub + len(prog)] = prog
    struct.pack_into("<I", data, start + 8, code_sub)
    Path(out).write_bytes(bytes(data))
    rec = {
        "source": {"path": str(Path(model).resolve()),
                   "sha256": hashlib.sha256(Path(model).read_bytes()).hexdigest()},
        "out": {"path": str(Path(out).resolve()),
                "sha256": hashlib.sha256(Path(out).read_bytes()).hexdigest()},
        "segment_index": segment_index,
        "segment_nnrv_offset": "0x%x" % seg_off,
        "command_image_file_offset": "0x%x" % cmd_off,
        "code_sub": "0x%x" % code_sub,
        "old_entry": "0x%x" % old_entry,
        "new_entry": "0x%x" % code_sub,
        "program_bytes": len(prog),
        "program_sha256": hashlib.sha256(prog).hexdigest(),
        "pattern": "0x%08x" % pattern,
        "words": words,
        "bytes_written_to_io1": words * 4,
        "expected": "output1 should be all %.6f (FP16 0x%04x repeated)" % (
            1.0 if (pattern & 0xffff) == 0x3c00 else float("nan"), pattern & 0xffff),
        "scope": "command-only diagnostic; FBS/weights/task0 unchanged; no device run by this tool",
    }
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pattern", default="0x3c003c00")
    ap.add_argument("--words", type=int, default=2304)
    ap.add_argument("--json-out", required=True)
    a = ap.parse_args()
    rec = make_probe(a.model, a.out, int(a.pattern, 0), a.words)
    Path(a.json_out).write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps(rec, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
