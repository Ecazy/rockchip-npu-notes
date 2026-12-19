"""Shared snapshot file + metadata writer for D1/D2 (same schema as runner v5)."""
from __future__ import annotations
import hashlib, json, os, struct
from pathlib import Path

FIXED_NAMES = [
    "bar0_0x58000", "bar0_0x59000", "bar0_0x5a000",
    "bar2_0x40000_0x58000", "bar4_0x2000",
]
DEVICE_CONFIG_PATH = "/sys/bus/pci/devices/0000:02:00.0/config"

# Three ulog slots observed in BAR2 [0x40000, 0x58000): header magic "HBBR" at
# slot+0, core name at slot+4, u32 used length at slot+0xc, log text/data at
# slot+0x14.  D1 showed live runtime logs in the node2 slot, not the first slot.
ULOG_SLOTS = [("subsoc", 0x0000), ("node2", 0x4000), ("node4", 0x8000)]
ULOG_SLOT_SIZE = 0x4000
ULOG_HEADER_SIZE = 0x14
ULOG_DATA_MAX = ULOG_SLOT_SIZE - ULOG_HEADER_SIZE


def ulog_slot_summary(ulog: bytes):
    """Extract per-slot metadata and printable runs from the BAR2 snapshot dump."""
    slots = {}
    for name, rel in ULOG_SLOTS:
        slot = ulog[rel:rel + ULOG_SLOT_SIZE]
        if len(slot) < ULOG_HEADER_SIZE:
            continue
        hdr = slot[:ULOG_HEADER_SIZE]
        magic = struct.unpack_from("<I", hdr, 0)[0]
        name_field = hdr[4:12].split(b"\0", 1)[0].decode("latin1", "replace")
        length = struct.unpack_from("<I", hdr, 0xc)[0]
        used = min(length, ULOG_DATA_MAX)
        data = slot[ULOG_HEADER_SIZE:ULOG_HEADER_SIZE + used]
        slots[name] = {
            "bar2_offset": hex(0x40000 + rel),
            "magic_le_u32": hex(magic),
            "name_field": name_field,
            "length_field_u32": length,
            "data_bytes_hashed": used,
            "data_sha256": hashlib.sha256(data).hexdigest(),
            "data_first_32_hex": data[:32].hex(),
        }
    return slots


def ulog_strings_file_content(snap_label: str, ulog: bytes):
    """Printable-run report covering all three ulog slots (including live node2)."""
    lines = ["# ulog slots from %s (BAR2 0x40000..0x58000)" % snap_label]
    for name, rel in ULOG_SLOTS:
        slot = ulog[rel:rel + ULOG_SLOT_SIZE]
        if len(slot) < ULOG_HEADER_SIZE:
            continue
        hdr = slot[:ULOG_HEADER_SIZE]
        length = struct.unpack_from("<I", hdr, 0xc)[0]
        used = min(length, ULOG_DATA_MAX)
        data = slot[ULOG_HEADER_SIZE:ULOG_HEADER_SIZE + used]
        lines.append("# slot %s BAR2[%s..%s) header=%r length=%d" %
                     (name, hex(0x40000 + rel), hex(0x40000 + rel + ULOG_SLOT_SIZE),
                      hdr, length))
        # Keep full printable runs (no 300-char preview truncation): the live
        # node2 log is one long run containing repeated warning lines.
        i = 0
        n = len(data)
        base_off = 0x40000 + rel + ULOG_HEADER_SIZE
        while i < n:
            if 32 <= data[i] < 127 or data[i] in (9, 10, 13):
                j = i
                while j < n and (32 <= data[j] < 127 or data[j] in (9, 10, 13)):
                    j += 1
                if j - i >= 4:
                    lines.append("%s len=%d %r" %
                                 (hex(base_off + i), j - i,
                                  data[i:j].decode("latin1", "replace")))
                i = j
            else:
                i += 1
    return "\n".join(lines) + "\n"


def _write_fsync(path: Path, data: bytes):
    with open(path, "wb") as f:
        f.write(data); f.flush(); os.fsync(f.fileno())


def _extract(data: bytes, base: int, min_len=4, max_items=400):
    out = []; i = 0; n = len(data)
    while i < n and len(out) < max_items:
        if 32 <= data[i] < 127 or data[i] in (9, 10, 13):
            j = i
            while j < n and (32 <= data[j] < 127 or data[j] in (9, 10, 13)):
                j += 1
            if j - i >= min_len:
                out.append({"offset": hex(base + i), "length": j - i,
                            "text": data[i:j].decode("latin1", "replace")[:300]})
            i = j
        else:
            i += 1
    return out


def write_snapshot(outdir: Path, label: str, reason: str, contents: dict,
                   config: bytes, t_req_ns: int, t_resp_ns: int,
                   t_raise_anchor_ns: int | None = None, helper_pid=None,
                   extra: dict | None = None):
    snap_dir = Path(outdir) / "snapshots"
    snap_dir.mkdir(parents=True, exist_ok=True)
    files = {}
    for name in FIXED_NAMES:
        fn = "snap_%s_%s.bin" % (label, name)
        p = snap_dir / fn
        _write_fsync(p, contents[name])
        files[name] = {"path": str(p.relative_to(outdir)), "bytes": len(contents[name]),
                       "sha256": hashlib.sha256(contents[name]).hexdigest()}
    if len(config) < 4096:
        config = config + b"\x00" * (4096 - len(config))
    config = config[:4096]
    cp = snap_dir / ("snap_%s_config.bin" % label)
    _write_fsync(cp, config)
    files["config"] = {"path": str(cp.relative_to(outdir)), "bytes": len(config),
                       "sha256": hashlib.sha256(config).hexdigest()}
    elbi = [{"offset": hex(off), "value": hex(struct.unpack_from("<I", config, off)[0])}
            for off in range(0xE00, 0xE40, 4)]
    ulog = contents["bar2_0x40000_0x58000"]
    magic = struct.unpack_from("<I", ulog, 0)[0]
    active = ulog[0x14:0x14 + 0x3FE8]
    mirror = ulog[0x4C014 - 0x40000:0x4C014 - 0x40000 + 0x3FE8]
    str_active = _extract(active, 0x40014)
    str_mirror = _extract(mirror, 0x4C014)
    slots = ulog_slot_summary(ulog)
    sp = snap_dir / ("snap_%s_ulog_strings.txt" % label)
    with open(sp, "w") as f:
        f.write(ulog_strings_file_content("snap_%s" % label, ulog))
        f.flush(); os.fsync(f.fileno())
    bar4 = contents["bar4_0x2000"]
    meta = {
        "label": label, "reason": reason,
        "t_request_ns": t_req_ns, "t_response_ns": t_resp_ns,
        "t_raise_anchor_ns": t_raise_anchor_ns,
        "delta_from_anchor_ms": (round((t_req_ns - t_raise_anchor_ns) / 1e6, 6)
                                 if t_raise_anchor_ns is not None else None),
        "helper_pid": helper_pid,
        "files": files,
        "elbi_config_dwords_0xe00_0xe3f": elbi,
        "bar4_0x2104_hex": hex(struct.unpack_from("<I", bar4, 0x104)[0]),
        "ulog": {
            "bar2_offset_start": "0x40000", "bar2_offset_end_exclusive": "0x58000",
            "bar2_phy_base_assumed": "0x1200000000",
            "active_header_magic_le_u32": hex(magic),
            "active_header_first_32_hex": ulog[:32].hex(),
            "active_data_sha256": hashlib.sha256(active).hexdigest(),
            "mirror_data_sha256": hashlib.sha256(mirror).hexdigest(),
            "active_printable_runs": len(str_active),
            "mirror_printable_runs": len(str_mirror),
            "slots": slots,
            "live_node2_length": slots.get("node2", {}).get("length_field_u32"),
            "strings_file": str(sp.relative_to(outdir)),
            "strings_file_sha256": hashlib.sha256(sp.read_bytes()).hexdigest(),
        },
    }
    if extra:
        meta.update(extra)
    mp = snap_dir / ("snap_%s.json" % label)
    with open(mp, "w") as f:
        json.dump(meta, f, indent=1); f.flush(); os.fsync(f.fileno())
    try:
        dfd = os.open(str(snap_dir), os.O_DIRECTORY); os.fsync(dfd); os.close(dfd)
    except Exception:
        pass
    return {"label": label, "reason": reason, "json": str(mp.relative_to(outdir)),
            "t_request_ns": t_req_ns, "t_response_ns": t_resp_ns,
            "delta_from_anchor_ms": meta["delta_from_anchor_ms"],
            "files": {k: v["sha256"] for k, v in files.items()},
            "ulog_active_header_magic": meta["ulog"]["active_header_magic_le_u32"],
            "ulog_strings_file": meta["ulog"]["strings_file"]}
