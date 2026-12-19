#!/usr/bin/env python3
"""D0.2: static location of the subsoc ulog ringbuffer and BAR mapping.

Offline only.  Reuses the RKAF parser in tools/rk1828_exec_type_audit.py and
records literal-pool values plus the exact BAR window arithmetic.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WIN = HERE.parent
ROOT = WIN.parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import rk1828_exec_type_audit as ea  # noqa: E402

IMAGE = Path("/lib/firmware/rknn3_rk1820.img")
FIRMWARE_BASE = 0x540080000
SUBSOC_FILE = "subsoc_rtt.img"


def sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def qword(blob: bytes, off: int) -> int:
    return struct.unpack_from("<Q", blob, off)[0]


def cstring(blob: bytes, off: int) -> str | None:
    if not (0 <= off < len(blob)) or blob[off] == 0:
        return None
    end = blob.find(b"\0", off)
    if end <= off:
        return None
    raw = blob[off:end]
    if all(32 <= b < 127 or b in (9, 10, 13) for b in raw):
        return raw.decode("latin1")
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default=str(IMAGE))
    ap.add_argument("--out", required=True)
    ap.add_argument("--bar-log", default=str(WIN / "d0" / "bar_map_evidence.txt"))
    args = ap.parse_args()

    image = Path(args.image).read_bytes()
    parts = ea.parse_rkaf(image)
    blob = parts["payloads"]["subsoc_os"]
    B = FIRMWARE_BASE

    # Confirm the link base against literal pools that hold known strings and
    # known function targets.  Under B=0x540080000 these map to exact file
    # offsets; with the old ad-hoc 0x540000000 guess they would be +0x80000 off.
    base_checks = []
    for label, pool_file_off, target_file_off, kind in [
        ("rk_ulog_backend_init name pointer", 0x907B8, 0x1E12D8, "string"),
        ("cc_kernel_api_probe name pointer", 0x12298, 0x1DBEC0, "string"),
        ("dmesg command name pointer", 0x286C8, 0x1DD0D8, "string"),
        ("ulog.init_ok shell variable name pointer", 0x88D48, 0x1A6888, "string"),
        ("literal call target used by function at 0x17df0", 0x17DC0, 0x1568D0, "code"),
        ("ulog backend context global pointer in 0x289b0 literal pool", 0x28988, 0x22EE40, "data"),
        ("ringbuffer_init function literal in 0x289b0", 0x28990, 0xC0F50, "code"),
    ]:
        val = qword(blob, pool_file_off)
        expected = B + target_file_off
        detail = None
        if 0 <= target_file_off < len(blob):
            if kind == "string":
                detail = cstring(blob, target_file_off)
            elif kind == "code":
                detail = blob[target_file_off:target_file_off + 8].hex()
            else:
                detail = "file_offset=%#x" % target_file_off
        base_checks.append({
            "label": label, "kind": kind,
            "literal_pool_file_offset": hex(pool_file_off),
            "literal_value": hex(val),
            "expected_value_with_base_0x540080000": hex(expected),
            "target_file_offset_at_that_base": hex(target_file_off),
            "match": val == expected,
            "target_detail": detail,
        })

    # Locate the ulog initialization function via its __func__ string literal.
    rk_ulog_name_file = blob.find(b"rk_ulog_backend_init\0")
    rk_ulog_name_va = B + rk_ulog_name_file
    name_ptr_pool = None
    pat = struct.pack("<Q", rk_ulog_name_va)
    p = blob.find(pat)
    while p >= 0:
        # literal pool reference used by code at 0x908d0
        if p == 0x907B8:
            name_ptr_pool = p
        p = blob.find(pat, p + 1)

    def literal_from_auipc(auipc_off: int, ld_off: int, hi_imm: int, disp: int) -> dict:
        pool = auipc_off + (hi_imm << 12) + disp
        val = qword(blob, pool)
        return {
            "auipc_file_offset": hex(auipc_off),
            "ld_file_offset": hex(ld_off),
            "literal_pool_file_offset": hex(pool),
            "literal_value": hex(val),
            "literal_value_offset": hex(val - B) if B <= val < B + (1 << 32) else None,
        }

    # Facts read directly from the linear disassembly of rk_ulog_backend_init
    # (file offsets; VMA = FIRMWARE_BASE + file offset).
    ulog_init = {
        "entry_va": hex(B + 0x907F0),
        "entry_file_offset": "0x907f0",
        "name_string_va": hex(rk_ulog_name_va),
        "name_string_file_offset": hex(rk_ulog_name_file),
        "name_pointer_literal_pool": hex(name_ptr_pool) if name_ptr_pool is not None else None,
        "region_constants": {
            "a_base": literal_from_auipc(0x90804, 0x90808, 0, -0x8C),
            "b_base": literal_from_auipc(0x9080C, 0x90810, 0, -0x8C),
            "b_again": literal_from_auipc(0x90886, 0x9088A, 0, -0xB6),
        },
        "slot_size_derivation": {
            "span": "0x120004c000 - 0x1200040000 = 0x0000c000 (49152)",
            "magic_multiplier": "0x0aaaaaab-style reciprocal + srli 0x21",
            "result_before_align": "0x4000",
            "after_andi_minus4": "0x4000",
            "conclusion": "three cores, 0x4000 bytes per core slot; bank A [0x1200040000,0x120004c000), bank B [0x120004c000,0x1200058000)",
        },
        "core_id_probe": {
            "function_va": hex(B + 0x95890),
            "file_offset": "0x95890",
            "code": "li a0,1; ret  (bytes 0545 8280)",
            "used_for": "rk_ulog_backend_init saves a0 into s1, subtracts 1 for slot index; this subsoc image therefore takes index 0 (subsoc) at slot offset 0x0",
        },
        "call_sequence_file_offsets": [
            {"call_file_offset": "0x907f4", "target_va": hex(B + 0x95890), "target_file_offset": "0x95890", "role": "get core id -> 1"},
            {"call_file_offset": "0x90830", "target_va": hex(B + 0x3d200), "target_file_offset": "0x3d200", "role": "time sample for init log"},
            {"call_file_offset": "0x9086e", "target_va": hex(B + 0xdb480), "target_file_offset": "0xdb480", "role": "log print 'cpu%d: ulog backend init...'"},
            {"call_file_offset": "0x90892", "target_va": hex(B + 0x28c20), "target_file_offset": "0x28c20", "role": "validate magic, copy bank A header/content to bank B"},
            {"call_file_offset": "0x908ae", "target_va": hex(B + 0x289b0), "target_file_offset": "0x289b0", "role": "clear/initialize bank A slot and register 'rbpercore' backend"},
            {"call_file_offset": "0x908b8", "target_va": hex(B + 0x28e80), "target_file_offset": "0x28e80", "role": "write 0 to global at 0x54029bed8"},
        ],
        "addresses_in_slot_builder": {
            "function_va": hex(B + 0x289B0),
            "function_file_offset": "0x289b0",
            "memset_helper_va": hex(B + 0xdae90),
            "memcpy_helper_va": hex(B + 0xdb270),
            "context_literal_pool_file_offset": "0x28988",
            "context_va": hex(B + 0x22EE40),
            "context_file_offset": "0x22ee40",
            "ringbuffer_init_call": {
                "call_file_offset": "0x28a30",
                "target_va": hex(B + 0xc0f50),
                "target_file_offset": "0xc0f50",
                "target_name_evidence": {
                    "string": cstring(blob, 0x1E73D0),
                    "string_va": hex(B + 0x1E73D0),
                    "literal_pool_file_offset": "0xc0f30",
                    "literal_value": hex(qword(blob, 0xC0F30)),
                    "target_va": hex(B + 0xC0F50),
                },
                "arg0_ringbuffer_struct_va": hex(B + 0x22EE80),
                "arg1_buffer_va": "0x1200040014",
                "arg2_requested_size": "0x00003fec",
                "arg2_aligned_size_stored": "0x00003fe8",
                "struct_stores": {
                    "rb+0x00": "buffer_ptr = 0x1200040014 (sd s2,0(s0))",
                    "rb+0x08": "read/write mirror bytes = 0 (sd zero,8(s0))",
                    "rb+0x10": "buffer_size = size & ~7 = 0x3fe8 (sw s1,0x10(s0))",
                },
            },
            "context_fields_written": {
                "context+0x40": "rt_ringbuffer struct at 0x5402aee80",
                "context+0x58": "core/backend name pointer (s3, from init arg)",
                "context+0x60": "bank A slot base 0x1200040000",
                "context+0x68": "slot size 0x4000",
                "context+0x6c": "1",
            },
            "backend_register_call": {
                "call_file_offset": "0x28a50",
                "target_va": hex(B + 0x88d70),
                "target_file_offset": "0x88d70",
                "target_name": "ulog_backend_register",
                "name_arg": "rbpercore",
                "name_string_va": hex(B + 0x1994D8),
            },
        },
    }

    ring_slots = []
    for i, name in enumerate(("subsoc", "node2", "node4")):
        a_base = 0x1200040000 + i * 0x4000
        b_base = 0x120004C000 + i * 0x4000
        ring_slots.append({
            "index": i, "core_name": name, "core_id": i + 1,
            "bank_a_header_va": hex(a_base),
            "bank_a_data_va": hex(a_base + 0x14),
            "bank_a_size": "0x4000",
            "bank_b_header_va": hex(b_base),
            "bank_b_data_va": hex(b_base + 0x14),
            "bank_b_size": "0x4000",
        })

    # BAR windows reported by the vendor proxy for V1.2.0 app firmware.
    # bar sizes come from cc_core_pcie_dev_i logs, phy addresses from
    # cc_core_pcie_dma_i logs (steady-1/service-state.txt and current boot).
    bar_windows = [
        {"name": "BAR0", "base": 0x1200058000, "size": 0x400000, "source": "bar0_phy_addr / bar0 size"},
        {"name": "BAR1", "base": 0x1200068000, "size": 0x100000, "source": "bar1_phy_addr / bar1 size"},
        {"name": "BAR2", "base": 0x1200000000, "size": 0x4000000, "source": "bar2_phy_addr / bar2 size"},
        {"name": "BAR5", "base": 0x1200070000, "size": 0x100000, "source": "bar5_phy_addr / bar5 size"},
    ]
    for w in bar_windows:
        w["range_start"] = hex(w["base"])
        w["range_end_exclusive"] = hex(w["base"] + w["size"])

    def map_range(va: int, length: int) -> list[dict]:
        out = []
        for w in bar_windows:
            lo, hi = w["base"], w["base"] + w["size"]
            if lo <= va and va + length <= hi:
                out.append({"bar": w["name"], "offset": hex(va - w["base"]),
                            "offset_end_exclusive": hex(va - w["base"] + length)})
        return out

    active_header = 0x1200040000
    active_data = 0x1200040014
    active_len = 0x3FEC
    mirror_header = 0x120004C000
    whole_region = (0x1200040000, 0x18000)  # 3*0x4000 A + 3*0x4000 B
    meta_struct = B + 0x22EE80
    mapping = {
        "active_header": {"va": hex(active_header), "length": 0x14,
                          "matches": map_range(active_header, 0x14)},
        "active_data": {"va": hex(active_data), "requested_length": hex(active_len),
                        "aligned_length": "0x3fe8",
                        "matches": map_range(active_data, 0x3FE8)},
        "mirror_header": {"va": hex(mirror_header), "length": 0x14,
                          "matches": map_range(mirror_header, 0x14)},
        "entire_ulog_slot_region": {
            "va_start": hex(whole_region[0]), "length": hex(whole_region[1]),
            "matches": map_range(whole_region[0], whole_region[1]),
        },
        "metadata_ringbuffer_struct": {
            "va": hex(meta_struct), "length": "0x18",
            "matches": map_range(meta_struct, 0x18),
            "observable_via_bar": bool(map_range(meta_struct, 0x18)),
        },
        "interpretation": (
            "Ringbuffer data buffer is at card VA 0x1200040014, inside BAR2 "
            "(bar2_phy_addr=0x1200000000, size 0x4000000) at BAR2 offset 0x40014; "
            "the full per-core A/B slot region [0x1200040000,0x1200058000) maps to "
            "BAR2 offsets [0x40000,0x58000).  Under the firmware-reported BAR0/1/5 "
            "windows (which overlap one another), 0x1200040000 is not in BAR0/1/5.  "
            "The rt_ringbuffer control struct at 0x5402aee80 and backend context "
            "0x5402aee40 are in the 0x54... firmware/DDR range, outside every BAR "
            "window, so ring read/write indices are NOT directly observable via BAR; "
            "only the raw BAR2 slot bytes (header + circular data buffer) are."
        ),
    }

    out = {
        "tool": "analyze_ulog.py",
        "image": str(Path(args.image).resolve()),
        "image_sha256": sha256(image),
        "subsoc_payload_sha256": sha256(blob),
        "subsoc_payload_len": len(blob),
        "firmware_base": hex(B),
        "base_evidence": base_checks,
        "note_on_old_base": (
            "Old CORE1 notes used 0x2a00400 only as a convenient constant for "
            "PC-relative xrefs; all links there are PC-relative and base-agnostic. "
            "Absolute literal-pool pointers (strings, functions, data) only resolve "
            "inside the payload and point at code/string/data under base 0x540080000."
        ),
        "stream_evidence": {
            "dmesg_help_string": {"va": hex(B + 0x1993A8), "text": cstring(blob, 0x1993A8)},
            "ulog_init_log_format": {"va": hex(B + 0x1A8BB0), "text": cstring(blob, 0x1A8BB0)},
            "dmesg_command_words": [
                {"pool_file_offset": "0x28670", "value": hex(qword(blob, 0x28670)),
                 "meaning": "ulog context global pointer loaded by dmesg handler code around 0x2877a"},
                {"pool_file_offset": "0x286f0", "value": hex(qword(blob, 0x286F0)),
                 "meaning": "rt_ringbuffer struct address loaded by dmesg handler code around 0x2873a"},
            ],
        },
        "rk_ulog_backend_init": ulog_init,
        "ringbuffer_layout": {
            "header_magic": "0x52424248",
            "header_fields_used_by_helpers": [
                "+0x00 magic 0x52424248",
                "+0x04 8-byte core/backend name copied to bank B by 0x28c20 (destination bank A header in 0x289b0 uses 0xdb270 copy with 8 bytes)",
                "+0x0c / +0x10 fields touched by 0x28b10 copy helper",
                "+0x14 data buffer start",
            ],
            "active_slot": {
                "core_name": "subsoc",
                "header_va": hex(active_header),
                "data_va": hex(active_data),
                "requested_data_len": hex(active_len),
                "aligned_data_len": "0x3fe8",
                "data_end_va_exclusive": hex(active_data + 0x3FE8),
            },
            "mirror_slot": {
                "header_va": hex(mirror_header),
                "data_va": hex(mirror_header + 0x14),
            },
            "all_slots": ring_slots,
        },
        "bar_windows": {
            "evidence_file": str(args.bar_log),
            "evidence_text": Path(args.bar_log).read_text(errors="replace")
            if Path(args.bar_log).exists() else None,
            "windows_as_reported": bar_windows,
            "overlap_note": (
                "BAR0/BAR1/BAR5 reported addresses overlap each other (they also "
                "equate to 0x1200000000 + barX_reserved).  This report records them "
                "as printed by the vendor proxy and does not guess their alias "
                "geometry; BAR2 starts at 0x1200000000 with 64MiB size and covers "
                "the ulog region unambiguously."
            ),
            "ulog_mapping": mapping,
        },
    }
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({
        "base_checks_ok": all(x["match"] for x in base_checks),
        "active_data_va": mapping["active_data"]["va"],
        "active_data_matches": mapping["active_data"]["matches"],
        "metadata_observable_via_bar": mapping["metadata_ringbuffer_struct"]["observable_via_bar"],
        "out": args.out,
    }, indent=1))


if __name__ == "__main__":
    main()
