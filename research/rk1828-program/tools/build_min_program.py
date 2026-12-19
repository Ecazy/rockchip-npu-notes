#!/usr/bin/env python3
"""Build a minimal RKNN3 command sub-image with the upstream LLVM RISC-V toolchain.

Purpose (PLAN W5): prove that a command sub-image with the boot-params v3 shape can be
produced without the vendor `rknrv_toolchain`, and that its header fields are byte-wise
comparable with a vendor-compiled model.

This does NOT run anything and does NOT claim the image is loadable by the firmware.
It only builds the artifact and diffs the header fields against a reference model.

Layout produced (sub-image offsets, matching specs/container-v3.md):
    0x000  boot params, magic "NNRV", version 3, entry 0xa200, exec_params 0x80
    0x080  exec params, magic 0x45584d44, core_mask / task_id / io_addr placeholders
    0xa200 program: write PC+0x60 = 1 (vendor completion signal) then spin

Usage:
  python3 build_min_program.py --out build/min_sub.bin [--reference <model.rknn>]
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import subprocess
import sys
import tempfile

SUB_OFF_IN_CONTAINER = 0x9E0
ENTRY = 0xA200
EXEC_PARAMS = 0x80
BOOT_MAGIC = 0x56524E4E   # "NNRV"
EXEC_MAGIC = 0x45584D44

ASM = r"""
    .section .text,"ax",@progbits
    .globl  _start

# ---- boot params (rknrv_boot_params_t, version 3) ----
    .org    0x0
    .word   0x56524e4e          # magic  "NNRV"
    .word   0x00000003          # version = 3
    .word   0x0000a200          # entry_point
    .word   0x00000000          # error_code
    .word   0x00000000          # exit_status
    .word   0x00000001          # exec_type = RKNRV_EXEC_TYPE_MODEL
    .word   0x00000080          # exec_params offset
    .word   0x00000000          # flags
    .word   0x00000000          # kernel_lib_addr
    .word   0x00000000          # next_entry_point
    .word   0x00000000          # stack_addr
    .word   0x00000000          # stack_size
    .word   0x00000000          # cache_params
    .word   0x00000000          # lora_params
    .word   0x00000000          # profile_params
    .org    0x80
    .word   0x45584d44          # exec params magic (RKNRV_EXEC_MODEL_MAGIC)
    .word   0x00000000          # local_core_id
    .word   0x00000000          # const_addr.lo
    .word   0x00000000          # const_addr.hi
    .zero   64                  # internal_addr[8]
    .word   0x00000001          # core_mask
    .word   0x00000000          # task_id

# ---- program ----
    .org    0xa200
_start:
    lui     t0, 0xfff00         # PC block base
    li      t1, 1
    sw      t1, 96(t0)          # PC+0x60 = 1: vendor-reported completion signal
1:  j       1b
"""


def build(out_path: str, workdir: str) -> dict:
    asm = os.path.join(workdir, "min_sub.s")
    obj = os.path.join(workdir, "min_sub.o")
    with open(asm, "w") as f:
        f.write(ASM)
    subprocess.run(["llvm-mc-16", "-triple=riscv32",
                    "-mattr=+m,+a,+f,+c,+v", "-filetype=obj", asm, "-o", obj],
                   check=True, capture_output=True, text=True)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    subprocess.run(["llvm-objcopy-16", "-O", "binary", "--only-section=.text",
                    obj, out_path], check=True, capture_output=True, text=True)
    blob = open(out_path, "rb").read()
    return {"path": out_path, "bytes": len(blob)}


def read_boot(blob: bytes) -> dict:
    f = struct.unpack_from("<15I", blob, 0)
    return {"magic": hex(f[0]), "version": f[1], "entry_point": hex(f[2]),
            "exec_type": f[5], "exec_params": hex(f[6])}


def reference_boot(model_path: str) -> dict:
    data = open(model_path, "rb").read()
    sub = data[SUB_OFF_IN_CONTAINER:]
    f = struct.unpack_from("<15I", sub, 0)
    return {"magic": hex(f[0]), "version": f[1], "entry_point": hex(f[2]),
            "exec_type": f[5], "exec_params": hex(f[6]),
            "exec_magic": hex(struct.unpack_from("<I", sub, f[6])[0])}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="build/min_sub.bin")
    ap.add_argument("--reference", default=None)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    with tempfile.TemporaryDirectory() as td:
        info = build(args.out, td)

    blob = open(args.out, "rb").read()
    mine = read_boot(blob)
    mine["exec_magic"] = hex(struct.unpack_from("<I", blob, EXEC_PARAMS)[0])
    result = {"built": info, "boot": mine}

    ok = True
    if args.reference:
        ref = reference_boot(args.reference)
        diffs = {k: {"ours": mine.get(k), "ref": ref.get(k)}
                 for k in ("magic", "version", "entry_point", "exec_type",
                           "exec_params", "exec_magic")
                 if mine.get(k) != ref.get(k)}
        result["reference"] = ref
        result["field_diffs"] = diffs
        ok = not diffs

    text = json.dumps(result, indent=1)
    print(text)
    if args.json:
        open(args.json, "w").write(text + "\n")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
