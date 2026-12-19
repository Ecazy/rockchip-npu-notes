#!/usr/bin/env python3
"""D0.4: normalize and compare two R/WO-3a traces.

Primary outputs:
  * BAR event sequence diff, keyed by (offset, direction, width, value, thread)
  * reconstructed/snapshot page byte diff
  * optional ioctl command sequence and DMA payload diff

R3-variable fields are masked/categorized:
  * raw pid/tid -> canonical thread role by first occurrence (T0, T1, ...)
  * host VA values in BAR0 send/recv table entries
  * host VA fields and session/msg_id fields in SEND DMA frames
  * single-byte polling/status reads (repeat count and cross-thread interleaving
    are timing-dependent; their counts are reported separately)
  * cross-thread interleaving order when per-thread sequences are identical
"""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
from collections import Counter, defaultdict
from pathlib import Path

# BAR0 table host-VA fields (8-byte aligned).  7 send entries + 7 recv entries.
VA_RANGES = []
for base in (0x5A020, 0x5A1E0):
    for i in range(7):
        start = base + i * 0x40
        VA_RANGES.append((start, start + 8))
VA_OFFSETS = set()
for lo, hi in VA_RANGES:
    VA_OFFSETS.update(range(lo, hi))

# Single-byte status/flag registers read in polling loops.
POLL_READ_OFFSETS = {
    0x5A001,  # create ACK / mailbox status
    0x58314,  # proxy status/ready byte read by IO poll threads
    0x5A058,  # send0 flag
}
for i in range(7):
    POLL_READ_OFFSETS.add(0x5A218 + i * 0x40)  # recv[i].flag


def sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def mask_bar_value(offset: int, width: int, value: int) -> str:
    if any((offset + i) in VA_OFFSETS for i in range(width)):
        return "<HOST_VA>"
    return hex(value)


def normalize_bar(bar_path: Path) -> dict:
    rows = [json.loads(l) for l in bar_path.read_text().splitlines() if l.strip()]
    tid2role = {}
    raw_tid_samples = {}
    per_thread = defaultdict(list)
    poll_counts = Counter()
    raw_events = []
    for r in rows:
        tid = r["tid"]
        if tid not in tid2role:
            role = "T%d" % len(tid2role)
            tid2role[tid] = role
        role = tid2role[tid]
        raw_tid_samples.setdefault(role, tid)
        off = int(r["offset"])
        width = int(r["width"])
        direction = r["direction"]
        value = int(r["value"])
        if direction == "R" and width == 1 and off in POLL_READ_OFFSETS:
            poll_counts[(role, hex(off), direction, width, hex(value))] += 1
            continue
        ev = (hex(off), direction, width, mask_bar_value(off, width, value), role)
        raw_events.append(ev)
        per_thread[role].append(ev[:4])
    return {
        "total_raw_events": len(rows),
        "non_poll_events": len(raw_events),
        "tid_map": {str(k): v for k, v in tid2role.items()},
        "role_first_tid": raw_tid_samples,
        "per_thread": {k: [list(x) for x in v] for k, v in per_thread.items()},
        "global_sequence": [list(x) for x in raw_events],
        "poll_read_counts": {"|".join(map(str, k)): v for k, v in poll_counts.items()},
        "poll_offsets": [hex(x) for x in sorted(POLL_READ_OFFSETS)],
    }


def compare_bar(a: dict, b: dict, max_examples: int = 50) -> dict:
    roles = sorted(set(a["per_thread"]) | set(b["per_thread"]))
    per_thread_diffs = []
    per_thread_equal = {}
    for role in roles:
        sa = a["per_thread"].get(role, [])
        sb = b["per_thread"].get(role, [])
        eq = sa == sb
        per_thread_equal[role] = eq
        if not eq:
            first = None
            for i in range(max(len(sa), len(sb))):
                ea = sa[i] if i < len(sa) else None
                eb = sb[i] if i < len(sb) else None
                if ea != eb:
                    first = {"index": i, "a": ea, "b": eb}
                    break
            per_thread_diffs.append({"role": role, "len_a": len(sa), "len_b": len(sb),
                                     "first_diff": first})
    ga, gb = a["global_sequence"], b["global_sequence"]
    global_equal = ga == gb
    global_diffs = []
    if not global_equal:
        n = min(len(ga), len(gb))
        for i in range(max(len(ga), len(gb))):
            ea = ga[i] if i < n or i < len(ga) else None
            eb = gb[i] if i < n or i < len(gb) else None
            if ea != eb:
                if len(global_diffs) < max_examples:
                    global_diffs.append({"index": i, "a": ea, "b": eb})
                if len(global_diffs) >= max_examples:
                    # count still
                    pass
    global_diff_count = sum(
        1 for i in range(max(len(ga), len(gb)))
        if (ga[i] if i < len(ga) else None) != (gb[i] if i < len(gb) else None)
    )
    # classify global differences: if all per-thread sequences are equal, they
    # are cross-thread scheduling/interleaving differences (R3 variable).
    cross_thread_only = bool(global_equal is False and all(per_thread_equal.values()))
    poll_a, poll_b = a["poll_read_counts"], b["poll_read_counts"]
    poll_keys = sorted(set(poll_a) | set(poll_b))
    poll_diffs = [{"key": k, "a": poll_a.get(k, 0), "b": poll_b.get(k, 0)}
                  for k in poll_keys if poll_a.get(k, 0) != poll_b.get(k, 0)]
    return {
        "per_thread_equal": per_thread_equal,
        "per_thread_diffs": per_thread_diffs,
        "global_sequence_equal": global_equal,
        "global_sequence_diff_count": global_diff_count,
        "global_sequence_diffs_first": global_diffs,
        "global_diffs_are_cross_thread_interleaving_only": cross_thread_only,
        "poll_read_count_diffs": poll_diffs,
        "poll_read_counts": {"a": poll_a, "b": poll_b},
    }


def compare_pages(pages_a: dict, pages_b: dict, max_ranges: int = 100) -> dict:
    out = {}
    for page in sorted(set(pages_a) | set(pages_b)):
        pa = pages_a.get(page)
        pb = pages_b.get(page)
        if not pa or not pb:
            out[page] = {"error": "missing page on one side", "a": pa, "b": pb}
            continue
        a = Path(pa).read_bytes()
        b = Path(pb).read_bytes()
        if len(a) != 4096 or len(b) != 4096:
            out[page] = {"error": "page size not 4096", "len_a": len(a), "len_b": len(b)}
            continue
        base = int(page, 16)
        raw_diffs = [i for i in range(4096) if a[i] != b[i]]
        masked_diffs = []
        for i in raw_diffs:
            if (base + i) not in VA_OFFSETS:
                masked_diffs.append(i)
        ranges = []
        if raw_diffs:
            s = e = raw_diffs[0]
            for x in raw_diffs[1:]:
                if x == e + 1:
                    e = x
                else:
                    ranges.append((s, e))
                    s = e = x
            ranges.append((s, e))
        range_rows = []
        for s, e in ranges[:max_ranges]:
            abs_lo = base + s
            abs_hi = base + e
            is_va = all((base + i) in VA_OFFSETS for i in range(s, e + 1))
            range_rows.append({
                "offset_start": hex(abs_lo), "offset_end": hex(abs_hi),
                "length": e - s + 1,
                "bytes_a": a[s:e + 1].hex(), "bytes_b": b[s:e + 1].hex(),
                "inside_r3_va_slots": is_va,
            })
        out[page] = {
            "sha256_a": sha256(a), "sha256_b": sha256(b),
            "raw_diff_bytes": len(raw_diffs),
            "masked_diff_bytes_outside_va_slots": len(masked_diffs),
            "masked_diff_offsets_sample": [hex(base + i) for i in masked_diffs[:50]],
            "raw_diff_ranges": range_rows,
            "all_raw_diffs_inside_r3_va_slots": len(masked_diffs) == 0,
        }
    return out


def mask_payload(data: bytes, cmd: int | None = None) -> tuple[bytes, list[dict]]:
    """Mask R3-variable DMA payload fields.  Returns (masked_bytes, applied_rules)."""
    buf = bytearray(data)
    rules = []

    def mask(off: int, n: int, label: str):
        if 0 <= off and off + n <= len(buf):
            buf[off:off + n] = b"\x00" * n
            rules.append({"offset": hex(off), "length": n, "rule": label})

    if len(data) >= 0x40 and data[:4] == b"SEND":
        mask(0x04, 4, "SEND header session")
        mask(0x18, 4, "SEND header msg_id")
        if len(data) >= 0x128:
            bi = struct.unpack_from("<I", data, 0x124)[0]
            if bi in (16, 17):
                mask(0x188, 8, "SEND host-VA pointer (body_index=%d)" % bi)
            elif bi == 20:
                mask(0x180, 8, "SEND host-VA pointer (body_index=%d)" % bi)
        # Embedded 0xe0090044 header (session at +4, msg at +0x18), if present.
        p = data.find(b"\xe0\x09\x00\x44")
        if p >= 0:
            mask(p + 4, 4, "embedded 0xe0090044 session")
            mask(p + 0x18, 4, "embedded 0xe0090044 msg")
    return bytes(buf), rules


def load_payloads(run_dir: Path | None) -> list[dict]:
    if run_dir is None:
        return []
    ioctl_path = run_dir / "gdb_ioctl.jsonl"
    if not ioctl_path.exists():
        return []
    out = []
    for line in ioctl_path.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        cmd = int(r["cmd"], 16) if isinstance(r["cmd"], str) else int(r["cmd"])
        if cmd != 0x40205020 or "payload" not in r:
            continue
        p = r["payload"]
        if "path" not in p:
            out.append({"seq": r["seq"], "error": p, "data": None})
            continue
        fp = run_dir / p["path"]
        if not fp.exists():
            out.append({"seq": r["seq"], "error": "missing " + str(fp), "data": None})
            continue
        out.append({"seq": r["seq"], "path": p["path"], "data": fp.read_bytes()})
    return out


def load_ioctl_sequence(run_dir: Path | None) -> list[str] | None:
    if run_dir is None:
        return None
    p = run_dir / "gdb_ioctl.jsonl"
    if not p.exists():
        return None
    seq = []
    for line in p.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        cmd = int(r["cmd"], 16) if isinstance(r["cmd"], str) else int(r["cmd"])
        seq.append("0x%08x" % cmd)
    return seq


def compare_payloads(run_a: Path | None, run_b: Path | None, max_examples: int = 50) -> dict:
    pa = load_payloads(run_a)
    pb = load_payloads(run_b)
    res = {"count_a": len(pa), "count_b": len(pb)}
    if not pa and not pb:
        res["note"] = "no run dirs/payloads supplied"
        return res
    if len(pa) != len(pb):
        res["length_mismatch"] = True
    n = min(len(pa), len(pb))
    raw_diffs = 0
    masked_diffs = 0
    diffs = []
    for i in range(n):
        da = pa[i].get("data")
        db = pb[i].get("data")
        if da is None or db is None:
            diffs.append({"index": i, "error": "missing payload",
                          "a": pa[i].get("error"), "b": pb[i].get("error")})
            continue
        if len(da) != len(db):
            masked_diffs += 1
            diffs.append({"index": i, "error": "length mismatch",
                          "len_a": len(da), "len_b": len(db)})
            continue
        ma, ra = mask_payload(da)
        mb, rb = mask_payload(db)
        if ma != mb:
            masked_diffs += 1
            offs = [j for j in range(len(ma)) if ma[j] != mb[j]]
            if len(diffs) < max_examples:
                diffs.append({"index": i, "masked_diff_offsets": offs[:100],
                              "masked_diff_count": len(offs)})
        if da != db:
            raw_diffs += 1
            raw_offs = [j for j in range(len(da)) if da[j] != db[j]]
            if len(diffs) < max_examples:
                diffs.append({
                    "index": i, "raw_diff_offsets": raw_offs[:100],
                    "raw_diff_count": len(raw_offs),
                    "frame_a": (da[:4].decode("latin1", "replace") if da[:4] == b"SEND" else "continuation"),
                    "len": len(da),
                    "masked_equal": ma == mb,
                    "applied_rules_a": ra,
                })
    res.update({
        "raw_diff_payloads": raw_diffs,
        "masked_diff_payloads": masked_diffs,
        "diffs_sample": diffs[:max_examples],
    })
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a-bar", required=True)
    ap.add_argument("--b-bar", required=True)
    ap.add_argument("--a-live-surface", default=None,
                    help="comma-separated offset=image path pairs for a")
    ap.add_argument("--b-live-surface", default=None,
                    help="comma-separated offset=image path pairs for b")
    ap.add_argument("--a-glob-prefix", default=None,
                    help="e.g. d0/raise_pre_cold-2_ : find <prefix><page>.bin")
    ap.add_argument("--b-glob-prefix", default=None)
    ap.add_argument("--a-run-dir", default=None)
    ap.add_argument("--b-run-dir", default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    def pages_from_args(surface, prefix):
        out = {}
        if surface:
            for item in surface.split(","):
                k, v = item.split("=", 1)
                out[hex(int(k, 16))] = v
        if prefix:
            for p in sorted(Path(prefix).parent.glob(Path(prefix).name + "*.bin")):
                name = p.name[len(Path(prefix).name):]
                if name.endswith(".bin"):
                    name = name[:-4]
                    try:
                        out[hex(int(name, 16))] = str(p)
                    except ValueError:
                        pass
        return out

    pages_a = pages_from_args(args.a_live_surface, args.a_glob_prefix)
    pages_b = pages_from_args(args.b_live_surface, args.b_glob_prefix)

    na = normalize_bar(Path(args.a_bar))
    nb = normalize_bar(Path(args.b_bar))
    bar_cmp = compare_bar(na, nb)
    pages = compare_pages(pages_a, pages_b) if pages_a or pages_b else {}
    payloads = compare_payloads(Path(args.a_run_dir) if args.a_run_dir else None,
                                Path(args.b_run_dir) if args.b_run_dir else None)
    ioctl_a = load_ioctl_sequence(Path(args.a_run_dir) if args.a_run_dir else None)
    ioctl_b = load_ioctl_sequence(Path(args.b_run_dir) if args.b_run_dir else None)
    ioctl_cmp = None
    if ioctl_a is not None or ioctl_b is not None:
        ia, ib = ioctl_a or [], ioctl_b or []
        first = None
        for i in range(max(len(ia), len(ib))):
            x = ia[i] if i < len(ia) else None
            y = ib[i] if i < len(ib) else None
            if x != y:
                first = {"index": i, "a": x, "b": y}
                break
        ioctl_cmp = {"count_a": len(ia), "count_b": len(ib),
                     "equal": ia == ib, "first_diff": first}

    unexpected = []
    if bar_cmp["per_thread_diffs"]:
        unexpected.append({"kind": "bar_per_thread_event_sequence",
                           "details": bar_cmp["per_thread_diffs"]})
    # If global sequence differs while per-thread sequences are equal, classify
    # it as R3 cross-thread scheduling interleaving rather than unexpected.
    if (not bar_cmp["global_sequence_equal"]
            and not bar_cmp["global_diffs_are_cross_thread_interleaving_only"]):
        unexpected.append({"kind": "bar_global_sequence",
                           "details": bar_cmp["global_sequence_diffs_first"]})
    for page, info in pages.items():
        if info.get("error") or info.get("masked_diff_bytes_outside_va_slots", 0) != 0:
            unexpected.append({"kind": "page_bytes", "page": page, "details": info})
    if payloads.get("masked_diff_payloads", 0) != 0 or payloads.get("length_mismatch"):
        unexpected.append({"kind": "dma_payloads", "details": payloads})
    if ioctl_cmp and not ioctl_cmp["equal"]:
        unexpected.append({"kind": "ioctl_sequence", "details": ioctl_cmp})

    report = {
        "tool": "compare_traces.py",
        "inputs": {
            "a_bar": args.a_bar, "b_bar": args.b_bar,
            "a_pages": pages_a, "b_pages": pages_b,
            "a_run_dir": args.a_run_dir, "b_run_dir": args.b_run_dir,
        },
        "r3_normalization": {
            "thread_ids": "raw tids mapped to T0.. by first occurrence order",
            "bar_va_slots_masked": [[hex(lo), hex(hi)] for lo, hi in VA_RANGES],
            "send_header_fields_masked": ["offset +0x04 session (4B)",
                                          "offset +0x18 msg_id (4B)",
                                          "embedded 0xe0090044 +4/+0x18 if present"],
            "send_host_va_fields_masked": ["body_index 16/17: payload offset 0x188 (8B)",
                                          "body_index 20: payload offset 0x180 (8B)"],
            "poll_read_offsets_removed_from_sequence_and_counted_separately":
                [hex(x) for x in sorted(POLL_READ_OFFSETS)],
            "cross_thread_interleaving": "ignored only if every per-thread sequence is equal",
        },
        "bar_trace": {
            "a": {k: v for k, v in na.items() if k not in ("per_thread", "global_sequence")},
            "b": {k: v for k, v in nb.items() if k not in ("per_thread", "global_sequence")},
            "comparison": bar_cmp,
        },
        "page_bytes": pages,
        "dma_payloads": payloads,
        "ioctl_sequence": ioctl_cmp,
        "r3_variable_differences": {
            "thread_id_maps": {"a": na["tid_map"], "b": nb["tid_map"]},
            "poll_read_count_diffs": bar_cmp["poll_read_count_diffs"],
            "global_cross_thread_interleaving_diff_count":
                bar_cmp["global_sequence_diff_count"]
                if bar_cmp["global_diffs_are_cross_thread_interleaving_only"] else 0,
            "raw_page_byte_diffs_inside_va_slots": {
                p: info.get("raw_diff_bytes", 0) for p, info in pages.items()
            },
            "raw_dma_payload_diffs_inside_masked_fields": payloads.get("raw_diff_payloads", 0),
        },
        "unexpected_differences": unexpected,
        "only_r3_variable_differences": len(unexpected) == 0,
    }
    Path(args.out).write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({
        "out": args.out,
        "only_r3_variable_differences": report["only_r3_variable_differences"],
        "unexpected_kinds": [u["kind"] for u in unexpected],
        "per_thread_equal": bar_cmp["per_thread_equal"],
        "global_sequence_equal": bar_cmp["global_sequence_equal"],
        "page_summary": {p: {"raw": info.get("raw_diff_bytes"),
                             "masked": info.get("masked_diff_bytes_outside_va_slots")}
                         for p, info in pages.items()},
        "payload_summary": {k: payloads.get(k) for k in
                            ("count_a", "count_b", "raw_diff_payloads", "masked_diff_payloads")},
    }, indent=1))


if __name__ == "__main__":
    main()
