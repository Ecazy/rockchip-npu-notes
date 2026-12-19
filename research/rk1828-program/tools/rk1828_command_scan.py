#!/usr/bin/env python3
"""Candidate scan of the RV32 control program inside an .rknn container.

Static only: the model is never executed, no vendor library is loaded.

This tool produces a **linear candidate listing**, not a proof of control flow.
It deliberately keeps everything that could invalidate a register-constant
inference visible in the output:

  * undecodable words are kept as events and clear all tracked constants;
  * every control transfer (branch/jump/call/ret) clears tracked constants and
    is recorded as a boundary, because a join point can invalidate the linear
    order;
  * memory operands without an explicit offset -- `(reg)`, the form vector
    stores use -- are resolved through the same constant tracker;
  * vector stores record their target and the VL setting in force.

Segments are delimited by the completion-poll read (`csrr ..., 2000`) that this
compiler emits once per task.  Each segment is reported with its own vector-store
count instead of assuming a single uniform template.

Usage:
  python3 rk1828_command_scan.py --model ../../rk182x-re/refs/models/mobilenet_v2.rknn \
      --start 0xaae0 --decoder llvm --out ../../rk1828-program/results/<date>
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile

MMIO_LO = 0xFFF00000
MMIO_HI = 0xFFF20000
POLL_CSR = 2000  # csrr ..., 2000 observed once per task in the vendor program

BLOCKS = {0x0000: "PC", 0x1000: "CNA", 0x2400: "DDMA",
          0x3000: "CORE", 0x4000: "DPU", 0x5000: "DPU_RDMA"}

SCALAR_STORES = ("sw", "sh", "sb")
VECTOR_STORES = ("vse32.v", "vse16.v", "vse8.v")
CONTROL_TRANSFER = ("beq", "bne", "beqz", "bnez", "blt", "bge", "bltu", "bgeu",
                    "bgt", "ble", "jal", "jalr", "j", "jr", "ret", "call", "tail")
VL_RE = re.compile(r"vset(i)?vli\s+\w+,\s*(\w+)")
MEM_RE = re.compile(r"^(-?0x[0-9a-f]+|-?\d+)?\((\w+)\)$")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run(cmd: list[str]) -> str:
    return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout


def disassemble_llvm(blob: bytes, vma: int, workdir: str) -> str:
    raw = os.path.join(workdir, "command.bin")
    obj = os.path.join(workdir, "command.o")
    with open(raw, "wb") as f:
        f.write(blob)
    run(["llvm-objcopy-16", "-I", "binary", "-O", "elf32-littleriscv",
         "--rename-section", ".data=.text,alloc,load,readonly,code", raw, obj])
    # Built for rv32imfv_zicsr_zvfh (evidence/model-build.mk.txt).
    return run(["llvm-objdump-16", "-d", "--triple=riscv32",
                "--mattr=+m,+a,+f,+c,+v,+zicsr", "--no-show-raw-insn",
                "--adjust-vma=0x%x" % vma, obj])


def parse_llvm(text: str) -> tuple[list[dict], int]:
    """Parse `llvm-objdump -d --no-show-raw-insn` output into insn records.

    Immediates arrive decimal-or-0x.  `<unknown>` words are emitted as records
    with `unknown: True` so the scanner can invalidate state at that point.
    """
    insns, unknown = [], 0
    for line in text.splitlines():
        m = re.match(r"^\s*([0-9a-f]+):\s*(.*)$", line)
        if not m:
            continue
        addr = int(m.group(1), 16)
        body = m.group(2).split("#")[0].strip()
        if not body:
            continue
        fields = [f for f in re.split(r"\s{2,}|\t", body) if f.strip()]
        mnem = fields[0].strip()
        ops = fields[1].strip() if len(fields) > 1 else ""
        if mnem.startswith("<"):
            unknown += 1
            insns.append({"pc": addr, "mnemonic": mnem, "ops": ops,
                          "unknown": True})
            continue
        insns.append({"pc": addr, "mnemonic": mnem, "ops": ops,
                      "unknown": False})
    return insns, unknown


def disassemble_capstone(blob: bytes, vma: int, compressed: bool) -> dict:
    """Run capstone as a *comparison* decoder and report exactly where it stops."""
    import capstone

    mode = capstone.CS_MODE_RISCV32
    if compressed:
        mode |= capstone.CS_MODE_RISCVC
    md = capstone.Cs(capstone.CS_ARCH_RISCV, mode)
    last, count, n = None, 0, 0
    for insn in md.disasm(blob, vma):
        last, count = insn, count + 1
    stop = None
    if last is not None:
        size = last.size or 4
        stop = last.address + size
    raw = None
    if stop is not None:
        off = stop - vma
        raw = blob[off:off + 4].hex() if 0 <= off < len(blob) else None
    return {"mode": "rv32+c" if compressed else "rv32",
            "instructions": count,
            "last_pc": last.address if last else None,
            "last_insn": ("%s %s" % (last.mnemonic, last.op_str)).strip() if last else None,
            "first_undecoded_offset": stop,
            "bytes_at_stop": raw}


def _imm(text: str) -> int:
    t = text.strip()
    try:
        return int(t, 0)
    except ValueError:
        return int(t, 16)


def block_name(addr: int) -> str:
    off = addr - MMIO_LO
    base = max((b for b in BLOCKS if off >= b), default=0)
    return "%s+0x%x" % (BLOCKS[base], off - base)


def _dest(ops: str) -> str:
    if not ops:
        return ""
    first = ops.split(",")[0].strip()
    return first if re.fullmatch(r"\w+", first) else ""


def scan(insns: list[dict]) -> dict:
    """Track constants with conservative invalidation; build per-task segments."""
    regs: dict[str, int] = {}
    vl: str = "unknown"
    scalars: list[dict] = []
    vectors: list[dict] = []
    unresolved: list[dict] = []
    boundaries: list[dict] = []
    segment_starts: list[int] = [insns[0]["pc"]] if insns else []
    segment_unknowns: list[int] = [0]

    def invalidate() -> None:
        regs.clear()

    for insn in insns:
        pc, mnem, ops = insn["pc"], insn["mnemonic"], insn["ops"]
        if insn["unknown"]:
            invalidate()
            segment_unknowns[-1] += 1
            boundaries.append({"pc": pc, "kind": "undecodable"})
            continue
        parts = [p.strip() for p in ops.split(",")] if ops else []
        dest = _dest(ops)

        if mnem == "csrr" and len(parts) == 2 and _imm(parts[1]) == POLL_CSR:
            boundaries.append({"pc": pc, "kind": "poll-csr"})
            segment_starts.append(pc)
            segment_unknowns.append(0)

        if mnem in CONTROL_TRANSFER:
            boundaries.append({"pc": pc, "kind": "control-transfer",
                               "insn": "%s %s" % (mnem, ops)})
            invalidate()
            continue

        if VL_RE.match(mnem + " " + ops):
            m2 = VL_RE.match(mnem + " " + ops)
            vl = m2.group(2) if m2.group(2).isdigit() else "dynamic:%s" % m2.group(2)

        if mnem == "lui" and len(parts) == 2:
            try:
                regs[dest] = (_imm(parts[1]) << 12) & 0xFFFFFFFF
            except ValueError:
                regs.pop(dest, None)
            continue
        if mnem in ("addi", "ori", "slli", "add") and len(parts) == 3:
            src, imm = parts[1], parts[2]
            if src in regs and (mnem != "add" or imm in regs):
                try:
                    if mnem == "addi":
                        regs[dest] = (regs[src] + _imm(imm)) & 0xFFFFFFFF
                    elif mnem == "ori":
                        regs[dest] = regs[src] | _imm(imm)
                    elif mnem == "slli":
                        regs[dest] = (regs[src] << _imm(imm)) & 0xFFFFFFFF
                    else:
                        regs[dest] = (regs[src] + regs[imm]) & 0xFFFFFFFF
                except ValueError:
                    regs.pop(dest, None)
            else:
                regs.pop(dest, None)
            continue

        if mnem in SCALAR_STORES + VECTOR_STORES and len(parts) == 2:
            m = MEM_RE.match(parts[1])
            if not m:
                continue
            off = _imm(m.group(1)) if m.group(1) else 0
            base = m.group(2)
            if base in regs:
                target = (regs[base] + off) & 0xFFFFFFFF
                if MMIO_LO <= target < MMIO_HI:
                    rec = {"pc": pc, "target": target, "block": block_name(target),
                           "src": parts[0]}
                    if mnem in VECTOR_STORES:
                        rec["vl"] = vl
                        vectors.append(rec)
                    else:
                        scalars.append(rec)
                    continue
            unresolved.append({"pc": pc, "mnemonic": mnem, "operand": parts[1]})
            continue

        if dest:
            regs.pop(dest, None)

    hist = collections.Counter(r["block"] for r in scalars)
    vhist = collections.Counter(r["block"] for r in vectors)

    segments = []
    bounds = [b["pc"] for b in boundaries if b["kind"] == "poll-csr"]
    edges = segment_starts + [insns[-1]["pc"] + 4 if insns else 0]
    for i in range(len(edges) - 1):
        lo, hi = edges[i], edges[i + 1]
        vseg = [v for v in vectors if lo <= v["pc"] < hi]
        sseg = [s for s in scalars if lo <= s["pc"] < hi]
        segments.append({
            "index": i,
            "start": lo,
            "end": hi,
            "basis": "linear-order; opens at previous poll-csr" if i else "entry",
            "unknown_insns": segment_unknowns[i] if i < len(segment_unknowns) else None,
            "vector_stores": len(vseg),
            "vector_targets": collections.Counter(v["block"] for v in vseg).most_common(),
            "scalar_mmio_stores": len(sseg),
        })
    vcounts = collections.Counter(s["vector_stores"] for s in segments)

    return {
        "scalars": scalars,
        "vectors": vectors,
        "unresolved": len(unresolved),
        "unresolved_sample": unresolved[:20],
        "boundaries": boundaries,
        "histogram_scalar": dict(sorted(hist.items(), key=lambda kv: -kv[1])),
        "histogram_vector": dict(sorted(vhist.items(), key=lambda kv: -kv[1])),
        "segments": segments,
        "segment_vector_store_counts": dict(sorted(vcounts.items())),
        "poll_csr_count": len(bounds),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--start", default="0xaae0")
    ap.add_argument("--end", default=None,
                    help="exclusive file offset of the code region; without it the "
                         "linear sweep runs to EOF and decodes data tables as code")
    ap.add_argument("--decoder", choices=("llvm", "capstone"), default="llvm")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    start = int(args.start, 0)
    data = open(args.model, "rb").read()
    end = int(args.end, 0) if args.end else len(data)
    blob = data[start:end]
    os.makedirs(args.out, exist_ok=True)

    result: dict = {"input": {"model": os.path.abspath(args.model),
                              "sha256": sha256_file(args.model),
                              "size": len(data),
                              "command_start": hex(start),
                              "command_end": hex(end),
                              "command_bytes": len(blob),
                              "note": "code region must be bounded explicitly; "
                                      "an unbounded sweep decodes data tables as code"}}

    if args.decoder == "llvm":
        with tempfile.TemporaryDirectory() as td:
            text = disassemble_llvm(blob, start, td)
        insns, unknown = parse_llvm(text)
        with open(os.path.join(args.out, "command-llvm.dis.txt"), "w") as f:
            f.write(text)
        result["decoder"] = {"name": "llvm-objdump-16",
                            "mattr": "+m,+a,+f,+c,+v,+zicsr",
                            "instructions": len(insns),
                            "undecodable_words": unknown,
                            "first_pc": insns[0]["pc"] if insns else None,
                            "last_pc": insns[-1]["pc"] if insns else None}
        result.update(scan(insns))
        out = os.path.join(args.out, "scan-llvm.json")
    else:
        cmp = {"rv32": disassemble_capstone(blob, start, compressed=False),
               "rv32c": disassemble_capstone(blob, start, compressed=True)}
        result["decoder"] = {"name": "capstone", "comparison": cmp}
        out = os.path.join(args.out, "scan-capstone.json")

    with open(out, "w") as f:
        json.dump(result, f, indent=1)

    if args.decoder == "llvm":
        print("instructions:", result["decoder"]["instructions"],
              "undecodable words:", result["decoder"]["undecodable_words"])
        print("scalar MMIO stores:", len(result["scalars"]),
              "vector MMIO stores:", len(result["vectors"]),
              "unresolved memory ops:", result["unresolved"])
        print("poll-csr (csrr 2000) count:", result["poll_csr_count"])
        print("segments:", len(result["segments"]),
              "vector-store counts per segment:", result["segment_vector_store_counts"])
    else:
        for k, v in result["decoder"]["comparison"].items():
            print(k, v)
    print("wrote", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
