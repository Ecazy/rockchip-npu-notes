#!/usr/bin/env python3
"""Locate exact PC-relative references to complete NUL-terminated firmware strings.

Only `auipc rd, hi` immediately followed by `addi/addiw rd, rd, lo` is accepted as an
address-forming sequence.  Any register overwrite or control transfer in between stops the
candidate; the result must equal the string's first byte exactly.  This is a conservative
string-location tool, not a call-graph or relocation proof.
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import rk1828_exec_type_audit as ea
from capstone import Cs, CS_ARCH_RISCV, CS_MODE_RISCV64, CS_MODE_RISCVC

NEEDLES = {
    "load_command": b"Loading command for core %d, src=%p, dst=%p, size=%ld",
    "relocation": b"Processing relocation section: %s",
}


def full_string(payload: bytes, needle: bytes):
    off = payload.find(needle)
    if off < 0:
        return None
    start = payload.rfind(b"\0", 0, off) + 1
    end = payload.find(b"\0", off)
    if end < 0:
        return None
    return {"start": start, "end": end, "text": payload[start:end].decode("latin1")}


def scan(payload: bytes, base: int, target: int):
    md = Cs(CS_ARCH_RISCV, CS_MODE_RISCV64 | CS_MODE_RISCVC)
    md.detail = True
    hits = []
    # 32-bit RV instructions are 4-byte aligned; compressed successors are handled below.
    for off in range(0, len(payload) - 8, 2):
        ins = next(md.disasm(payload[off:off + 4], base + off), None)
        if not ins or ins.mnemonic != "auipc":
            continue
        rd = ins.operands[0].reg
        acc = ins.address + (ins.operands[1].imm << 12)
        pos = off + ins.size
        # only one address-forming instruction is accepted; no intervening overwrite.
        nxt = next(md.disasm(payload[pos:pos + 4], base + pos), None)
        if not nxt or nxt.mnemonic not in ("addi", "addiw"):
            continue
        if len(nxt.operands) != 3 or nxt.operands[0].reg != rd or nxt.operands[1].reg != rd:
            continue
        # addi/addiw is not a control transfer and forms exactly acc + imm.
        val = acc + nxt.operands[2].imm
        if val == target:
            hits.append({"pc": hex(ins.address), "auipc": ins.op_str,
                         "add": "%s %s" % (nxt.mnemonic, nxt.op_str),
                         "target": hex(val & 0xffffffffffffffff)})
    # stable unique
    seen, out = set(), []
    for h in hits:
        k = (h["pc"], h["target"])
        if k not in seen:
            seen.add(k); out.append(h)
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--image", required=True); ap.add_argument("--json", required=True)
    a = ap.parse_args(); image = Path(a.image).read_bytes(); parts = ea.parse_rkaf(image)
    p = parts["payloads"]["subsoc_os"]; base = parts["partitions"]["subsoc_os"]["load_address_field"]
    out = {"image": str(Path(a.image).resolve()), "image_sha256": ea.sha(image),
           "subsoc_payload_sha256": ea.sha(p), "subsoc_base": hex(base), "strings": {}}
    for name, needle in NEEDLES.items():
        fs = full_string(p, needle)
        if fs is None:
            out["strings"][name] = {"found": False}; continue
        target = base + fs["start"]
        out["strings"][name] = {"found": True, "payload_offset": hex(fs["start"]),
                                "va": hex(target), "text": fs["text"],
                                "hits": scan(p, base, target)}
    Path(a.json).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1)); return 0


if __name__ == "__main__":
    raise SystemExit(main())
