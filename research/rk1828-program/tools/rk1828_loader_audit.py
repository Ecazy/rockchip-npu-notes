#!/usr/bin/env python3
"""Audit the vendor firmware for per-core command loading / relocation strings.

This is a string-level audit only.  It records loader-path strings and any explicit
relocation/fixup/patch names; absence of such strings is not proof that the loader never
patches bytes.
"""
from __future__ import annotations
import argparse, hashlib, json, re, subprocess, sys
from pathlib import Path

PATTERNS = {
    "command_load": re.compile(r"loadCommand|Loading command for core|command for core|command size|command_addr", re.I),
    "relocation": re.compile(r"\breloc|\bfixup|\bpatch|\brewrite", re.I),
}


def audit(firmware: str) -> dict:
    raw = Path(firmware).read_bytes()
    text = subprocess.run(["strings", "-a", firmware], capture_output=True, text=True,
                          check=True).stdout.splitlines()
    hits = {k: [s for s in text if p.search(s)] for k, p in PATTERNS.items()}
    elf = [s for s in hits["relocation"]
           if ("R_RISCV" in s or "ELF" in s or "relocat" in s.lower()
               or "Relocating symbol" in s or "relocate symbol" in s)]
    patch_cfg = [s for s in hits["relocation"]
                 if ("patch_size" in s or "spatial_merge_size" in s)]
    return {"firmware": str(Path(firmware).resolve()),
            "firmware_sha256": hashlib.sha256(raw).hexdigest(),
            "bytes": len(raw), "strings": hits,
            "counts": {"command_load": len(hits["command_load"]),
                       "relocation_wide": len(hits["relocation"]),
                       "relocation_elf": len(elf),
                       "patch_config_false_positive": len(patch_cfg)},
            "relocation_elf_strings": elf,
            "patch_config_strings": patch_cfg,
            "note": "string-level evidence only; relocation strings do not prove they act on NNRV model commands; patch_size is unrelated"}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--firmware", required=True); ap.add_argument("--json", required=True)
    a = ap.parse_args(); r = audit(a.firmware); Path(a.json).write_text(json.dumps(r, indent=1) + "\n")
    print(json.dumps({"firmware_sha256": r["firmware_sha256"], "counts": r["counts"],
                      "command_load": r["strings"]["command_load"],
                      "relocation_elf": r["relocation_elf_strings"],
                      "patch_config": r["patch_config_strings"]}, indent=1)); return 0

if __name__ == "__main__": raise SystemExit(main())
