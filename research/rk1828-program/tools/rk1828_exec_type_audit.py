#!/usr/bin/env python3
"""Offline static audit of the `exec_type` dispatch in the RK1828 V1.2.0 runtime.

The image is an RKFW wrapper.  This tool:
  1. parses RKAF, extracts the node2_os payload (VRV runtime), and records its hashes;
  2. reads the `RKNRV_EXEC_TYPE_*` enum values from the toolkit's extracted
     `boot_params.h` (default: research/rk182x-re/evidence/boot_params.h.txt);
  3. locates the runtime error strings and their PC-relative xrefs;
  4. verifies the five `exec_type` decision sites at exact PA/bytes and records the
     compared constants, error branch and `return -1` action;
  5. optionally verifies that the same code ranges are byte-identical in other V1.2.0
     image variants.

This is a static, non-executing tool: it never loads a driver or touches a device.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
from pathlib import Path

try:
    from capstone import Cs, CS_ARCH_RISCV, CS_MODE_RISCV64, CS_MODE_RISCVC
except Exception as exc:  # pragma: no cover - environment guard
    raise SystemExit("capstone is required: %s" % exc)

BASE = 0x2400400
MAGIC_NNRV = 0x56524E4E
MAGIC_DMXE = 0x45584D44

# The five decision sites in the V1.2.0 node2 VRV runtime.  `guard` is a nearby
# instruction that establishes the expected constant where it is not reloaded next to
# the load.  All targets are virtual addresses at BASE + payload-relative offset.
SITES = [
    {
        "name": "model_guard",
        "load": 0x2447EE6,
        "load_bytes": "5c48",
        "guard": None,
        "compare": 0x2447EEC,
        "compare_bytes": "6396e734",
        "expected": 1,
        "target": 0x2448238,
        "error_xref": 0x24482A0,
        "error_string": "Error: Invalid boot params, exec_type is not RKNRV_EXEC_TYPE_MODEL!",
        "return_pc": 0x2448242,
        "return_bytes": "7d55",
    },
    {
        "name": "task_type_model_path_a",
        "load": 0x244C9C8,
        "load_bytes": "5c48",
        "guard": 0x244C96A,
        "guard_bytes": "0547",
        "compare": 0x244C9CC,
        "compare_bytes": "6395e758",
        "expected": 1,
        "target": 0x244CF56,
        "error_xref": 0x244CF62,
        "error_string": "NPU task %d exec_type is not MODEL, type: %d",
        "return_pc": 0x244CB2A,
        "return_bytes": "7d55",
    },
    {
        "name": "task_type_kernel_path_a",
        "load": 0x244CB40,
        "load_bytes": "5848",
        "guard": None,
        "compare": 0x244CB44,
        "compare_bytes": "6316f742",
        "expected": 2,
        "target": 0x244CF70,
        "error_xref": 0x244CF7A,
        "error_string": "MPI task %d exec_type is not KERNEL",
        "return_pc": 0x244CB2A,
        "return_bytes": "7d55",
    },
    {
        "name": "task_type_model_path_b",
        "load": 0x244D0B0,
        "load_bytes": "83a74a01",
        "guard": 0x244D060,
        "guard_bytes": "0547",
        "compare": 0x244D0B8,
        "compare_bytes": "639be752",
        "expected": 1,
        "target": 0x244D5EE,
        "error_xref": 0x244D5F8,
        "error_string": "NPU task %d exec_type is not MODEL",
        "return_pc": 0x244D616,
        "return_bytes": "7d55",
    },
    {
        "name": "task_type_kernel_path_b",
        "load": 0x244D248,
        "load_bytes": "03a74a01",
        "guard": None,
        "compare": 0x244D250,
        "compare_bytes": "6315d73c",
        "expected": 2,
        "target": 0x244D61A,
        "error_xref": 0x244D624,
        "error_string": "MPI task %d exec_type is not KERNEL",
        "return_pc": 0x244D22A,
        "return_bytes": "7d55",
    },
]

ERROR_STRINGS = sorted({s["error_string"] for s in SITES})

# Byte-identical code ranges shared by the M.2 / 2242 / root V1.2.0 image variants.
COMPARE_RANGES = [(0x2447E90, 0x2448300), (0x244C900, 0x244D700)]


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def parse_rkaf(image: bytes) -> dict:
    if image[:4] != b"RKFW":
        raise SystemExit("not an RKFW image")
    af = image.index(b"RKAF")
    count = struct.unpack_from("<I", image, af + 136)[0]
    if not (0 < count < 32):
        raise SystemExit("implausible RKAF partition count %d" % count)
    parts = {}
    for i in range(count):
        pos = af + 140 + 112 * i
        name = image[pos:pos + 32].split(b"\0")[0].decode("ascii", "replace")
        filename = image[pos + 32:pos + 96].split(b"\0")[0].decode("ascii", "replace")
        off, flash_sector, blocks, size = struct.unpack_from("<IIII", image, pos + 96)
        blob = image[af + off:af + off + size]
        info = {"name": name, "filename": filename, "partition_offset": af + off,
                "partition_size": size, "sha256": sha(blob)}
        if blob[:4] == b"RESC":
            payload, length, address = struct.unpack_from("<III", blob, 0x50)
            if payload + length > len(blob):
                raise SystemExit("RESC payload outside partition")
            payload_blob = blob[payload:payload + length]
            info.update({"payload_offset": payload, "payload_length": length,
                         "load_address_field": address,
                         "payload_sha256": sha(payload_blob)})
            parts[name] = {**info, "payload": payload_blob}
        else:
            parts[name] = info
    return {"partition_table_offset": af, "partitions": {
        k: {kk: vv for kk, vv in v.items() if kk != "payload"} for k, v in parts.items()
    }, "payloads": {k: v.get("payload") for k, v in parts.items()}}


def string_start(data: bytes, needle: bytes) -> int:
    """Start of the exact printable string ending with `needle`.

    The short NPU message is a prefix of the longer `..., type: %d` message, so a
    plain find() is ambiguous; require the needle to end at the NUL-terminated string
    boundary (a newline is part of the logged literal before the NUL).
    """
    pos = 0
    candidates = []
    while True:
        i = data.find(needle, pos)
        if i < 0:
            break
        end = data.find(b"\0", i)
        tail = data[i + len(needle):end]
        if tail in (b"", b"\n"):
            candidates.append(data.rfind(b"\0", 0, i) + 1)
        pos = i + 1
    if len(candidates) != 1:
        raise SystemExit("string %r: %d exact candidates" % (needle, len(candidates)))
    return candidates[0]


def find_xrefs(data: bytes, base: int, target: int) -> list[dict]:
    """Find `auipc rd, hi` + {addi,addiw} rd,rd,lo pairs resolving to target."""
    md = Cs(CS_ARCH_RISCV, CS_MODE_RISCV64 | CS_MODE_RISCVC)
    md.detail = True
    out = []
    for off in range(0, len(data) - 8, 2):
        ins = next(md.disasm(data[off:off + 4], base + off), None)
        if not ins or ins.mnemonic != "auipc":
            continue
        rd = ins.operands[0].reg
        o2 = off + ins.size
        ins2 = next(md.disasm(data[o2:o2 + 4], base + o2), None)
        if not ins2 or ins2.mnemonic not in ("addi", "addiw"):
            continue
        if ins2.operands[0].reg != rd or ins2.operands[1].reg != rd:
            continue
        pc = base + off
        value = pc + (ins.operands[1].imm << 12) + ins2.operands[2].imm
        if value == target:
            out.append({"pc": pc, "auipc": ins.op_str, "add": "%s %s" % (ins2.mnemonic, ins2.op_str),
                        "bytes": (ins.bytes + ins2.bytes).hex()})
    return out


def disasm_ranges(data: bytes, base: int, ranges: list[tuple[int, int]]) -> str:
    md = Cs(CS_ARCH_RISCV, CS_MODE_RISCV64 | CS_MODE_RISCVC)
    md.detail = True
    md.skipdata = True
    out = []
    for lo, hi in ranges:
        out.append("\n# ----------------------------------------------------------------")
        out.append("# 0x%08x .. 0x%08x (node2 payload base 0x%08x)" % (lo, hi, base))
        out.append("# ----------------------------------------------------------------")
        off = lo - base
        end = hi - base
        while off < end:
            ins = next(md.disasm(data[off:min(off + 4, end)], base + off), None)
            if ins is not None:
                out.append("%08x: %-10s %-8s %s" % (
                    ins.address, ins.bytes.hex(), ins.mnemonic, ins.op_str))
                off += ins.size
            else:
                # skipdata mode normally yields a .byte instruction; retain the
                # 4-byte stride fallback so nothing is silently dropped.
                out.append("%08x: %-10s .byte" % (base + off, data[off:off + 4].hex()))
                off += 4
    return "\n".join(out) + "\n"


def check_enum(header_path: Path) -> dict:
    text = header_path.read_text(errors="replace")
    vals = {}
    for key in ("UNDEFINED", "MODEL", "KERNEL"):
        import re
        m = re.search(r"#define\s+RKNRV_EXEC_TYPE_%s\s+(\d+)" % key, text)
        if not m:
            raise SystemExit("enum %s not found in %s" % (key, header_path))
        vals[key] = int(m.group(1))
    if vals != {"UNDEFINED": 0, "MODEL": 1, "KERNEL": 2}:
        raise SystemExit("unexpected enum values: %r" % vals)
    return {"values": vals, "source": str(header_path),
            "source_sha256": sha(header_path.read_bytes())}


def scan_artifact(path: Path, needles: list[bytes]) -> dict:
    if not path.exists():
        return {"path": str(path), "missing": True}
    data = path.read_bytes()
    return {"path": str(path), "bytes": len(data), "sha256": sha(data),
            "needle_hits": {n.decode("latin1"): data.count(n) for n in needles}}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True, help="V1.2.0 RKFW image (M.2 build)")
    ap.add_argument("--boot-header", default="research/rk182x-re/evidence/boot_params.h.txt")
    ap.add_argument("--compare-image", action="append", default=[])
    ap.add_argument("--host-rkcp", default="research/rk182x-re/refs/rk182x-board-v1.1.0/x86/usr/lib/librknn3_api_rkcp.so")
    ap.add_argument("--host-dis", default="research/rk182x-re/evidence/host-rknn3_run.dis.txt")
    ap.add_argument("--proxy", default="research/rk182x-re/refs/rk182x-board-v1.1.0/x86/usr/bin/rknn3_transfer_proxy")
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-dis", required=True)
    a = ap.parse_args()

    image = Path(a.image).read_bytes()
    parsed = parse_rkaf(image)
    node2 = parsed["payloads"].get("node2_os")
    if node2 is None:
        raise SystemExit("node2_os payload not found")
    base = parsed["partitions"]["node2_os"]["load_address_field"]
    if base != BASE:
        raise SystemExit("unexpected node2 load address 0x%x" % base)

    enum = check_enum(Path(a.boot_header))
    import re
    text = node2.decode("latin1")
    versions = re.findall(r"librknn3rt_[a-z_]+ version: [^\x00\n]+", text)

    strings = {}
    for s in ERROR_STRINGS:
        off = string_start(node2, s.encode())
        strings[s] = {"offset": off, "va": base + off,
                      "xrefs": find_xrefs(node2, base, base + off)}
        if not strings[s]["xrefs"]:
            raise SystemExit("no xref for %r" % s)

    sites = []
    for spec in SITES:
        off = spec["load"] - base
        check = bytearray(node2[off:off + 0x20])
        got = bytes(node2[off:off + len(bytes.fromhex(spec["load_bytes"]))]).hex()
        if got != spec["load_bytes"]:
            raise SystemExit("%s load bytes 0x%x: %s != %s"
                             % (spec["name"], spec["load"], got, spec["load_bytes"]))
        if spec["guard"] is not None:
            goff = spec["guard"] - base
            ggot = node2[goff:goff + len(bytes.fromhex(spec["guard_bytes"]))].hex()
            if ggot != spec["guard_bytes"]:
                raise SystemExit("%s guard bytes mismatch" % spec["name"])
        coff = spec["compare"] - base
        cgot = node2[coff:coff + len(bytes.fromhex(spec["compare_bytes"]))].hex()
        if cgot != spec["compare_bytes"]:
            raise SystemExit("%s compare bytes mismatch" % spec["name"])
        roff = spec["return_pc"] - base
        rgot = node2[roff:roff + len(bytes.fromhex(spec["return_bytes"]))].hex()
        if rgot != spec["return_bytes"]:
            raise SystemExit("%s return bytes mismatch" % spec["name"])
        wanted = [x for x in strings[spec["error_string"]]["xrefs"]
                  if x["pc"] == spec["error_xref"]]
        if len(wanted) != 1:
            raise SystemExit("%s: expected xref at 0x%x, got %r"
                             % (spec["name"], spec["error_xref"],
                                [hex(x["pc"]) for x in strings[spec["error_string"]]["xrefs"]]))
        xref = wanted[0]
        sites.append({
            "name": spec["name"],
            "exec_type_load_pc": hex(spec["load"]),
            "exec_type_load_bytes": spec["load_bytes"],
            "expected_value": spec["expected"],
            "guard_constant_pc": hex(spec["guard"]) if spec["guard"] else None,
            "compare_pc": hex(spec["compare"]),
            "compare_bytes": spec["compare_bytes"],
            "mismatch_target": hex(spec["target"]),
            "error_log_xref": hex(xref["pc"]),
            "error_string_va": hex(base + string_start(node2, spec["error_string"].encode())),
            "error_string": spec["error_string"],
            "return_minus_one_pc": hex(spec["return_pc"]),
            "return_minus_one_bytes": spec["return_bytes"],
            "default_action": "log error and return -1",
        })

    accepted = sorted({s["expected_value"] for s in sites})
    if accepted != [1, 2]:
        raise SystemExit("unexpected accepted values: %r" % accepted)

    # Cross-variant byte identity of the relevant code windows.
    comparisons = []
    for p in a.compare_image:
        other = parse_rkaf(Path(p).read_bytes())["payloads"].get("node2_os")
        if other is None:
            raise SystemExit("no node2_os in %s" % p)
        ranges = []
        for lo, hi in COMPARE_RANGES:
            ob = other[lo - base:hi - base]
            mb = node2[lo - base:hi - base]
            ranges.append({"lo": hex(lo), "hi": hex(hi), "bytes": len(mb),
                           "equal": ob == mb, "sha256": sha(mb)})
        comparisons.append({"image": str(p), "node2_payload_sha256": sha(other),
                            "ranges": ranges})
    if comparisons and not all(r["equal"] for c in comparisons for r in c["ranges"]):
        raise SystemExit("V1.2.0 variants differ in the audited code windows")

    # Negative/positive literal scans: the host transfer layer does not parse NNRV/DMXE.
    host_needles = [b"exec_type", struct.pack("<I", MAGIC_NNRV), struct.pack("<I", MAGIC_DMXE),
                    b"RKNV_EXEC_TYPE"]
    host = {
        "rkcp_so": scan_artifact(Path(a.host_rkcp), host_needles),
        "rknn3_run_disassembly_text": scan_artifact(Path(a.host_dis), [b"exec_type", b"NNRV", b"DMXE"]),
        "transfer_proxy": scan_artifact(Path(a.proxy), host_needles),
    }

    result = {
        "schema": 1,
        "tool": "rk1828_exec_type_audit.py",
        "image": {"path": str(a.image), "bytes": len(image), "sha256": sha(image)},
        "partition_table_offset": hex(parsed["partition_table_offset"]),
        "node2_os": parsed["partitions"]["node2_os"],
        "runtime_versions": versions,
        "enum": enum,
        "decision_sites": sites,
        "accepted_exec_type_values": accepted,
        "undefined_value_0_accepted": False,
        "other_integer_values_accepted": False,
        "default_behavior": "explicit reject (error log + return -1), no fallback/guess",
        "dispatch_scope": "node2_os VRV runtime; all audited reads of boot_params+0x14",
        "host_transfer_layer_literal_hits": host,
        "variant_checks": comparisons,
        "limitations": [
            "Static audit of the V1.2.0 runtime build b4806e01; no device execution.",
            "The host rkcp/proxy literals are a negative scan, not a proof that an obfuscated parser cannot exist.",
            "The enum values are taken from the toolkit boot_params.h template; the firmware branch constants independently agree with 1 and 2.",
        ],
    }

    dis_ranges = [
        (0x2447E90, 0x2447F28),
        (0x2448238, 0x24482B0),
        (0x244C900, 0x244CB50),
        (0x244CF50, 0x244CF90),
        (0x244D000, 0x244D260),
        (0x244D5E0, 0x244D640),
    ]
    Path(a.out_dis).write_text(
        "# RK1828 V1.2.0 node2 VRV runtime: exec_type decision sites\n"
        + disasm_ranges(node2, base, dis_ranges))
    Path(a.out_json).write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps({
        "image_sha256": result["image"]["sha256"],
        "node2_payload_sha256": result["node2_os"]["payload_sha256"],
        "accepted": accepted,
        "sites": len(sites),
        "runtime_versions": versions,
        "host_rkcp_literal_hits": host["rkcp_so"].get("needle_hits"),
    }, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
