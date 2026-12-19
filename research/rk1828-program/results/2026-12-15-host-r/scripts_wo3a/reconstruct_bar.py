#!/usr/bin/env python3
"""D0.1: reconstruct RAISE-before BAR0 page images from cold-2/cold-3 traces.

Inputs are the R-stage decoded traces:
  analysis/<run>/bar.jsonl
  <run>/gdb_ioctl.jsonl

Only BAR accesses strictly before the first RAISE_IRQ_USER ioctl (cmd 0x40045012)
are applied.  Host writes establish host_write bytes; only actual memory reads
(mov/movzx/movsx/movsxd, and add/sub where the decoder recovered the operand)
establish firmware_read bytes.  cmp/test are recorded as non-value reads and never
treated as the memory value.  Bytes with no evidence remain unknown (encoded 0x00
in the raw .bin, marked unknown in the annotation).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

RAISE_CMD = 0x40045012
PAGES = (0x58000, 0x5A000)
ACTUAL_READ_MNEMONICS = {"mov", "movzx", "movsx", "movsxd", "add", "sub"}


def sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def load_raise_cutoff(ioctl_path: Path) -> dict:
    for line in ioctl_path.read_text().splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        cmd = int(rec["cmd"], 16) if isinstance(rec["cmd"], str) else int(rec["cmd"])
        if cmd == RAISE_CMD:
            return {
                "seq": rec["seq"],
                "t_ns": rec["t_ns"],
                "tid": rec.get("tid"),
                "cmd": "0x%08x" % cmd,
                "arg": rec.get("arg"),
            }
    raise SystemExit("no RAISE ioctl in %s" % ioctl_path)


def reconstruct(run: str, bar_path: Path, ioctl_path: Path) -> dict:
    cutoff = load_raise_cutoff(ioctl_path)
    cutoff_t = cutoff["t_ns"]
    events = [json.loads(l) for l in bar_path.read_text().splitlines() if l.strip()]
    pre = [e for e in events if e["t_ns"] < cutoff_t]
    pages = {}
    for page in PAGES:
        buf = bytearray(4096)
        prov = []
        for off in range(4096):
            prov.append({
                "offset": hex(page + off),
                "value": "0x00",
                "source": "unknown",
                "last_seq": None,
                "last_event": None,
                "verified_by_read_seq": None,
                "prior_sources": [],
            })
        pages[page] = {"data": buf, "prov": prov}

    stats = {hex(p): {"host_write": 0, "firmware_read": 0, "unknown": 0} for p in PAGES}
    conflicts = []
    non_value_reads = []
    unknown_page_events = []
    applied = 0

    for ev in pre:
        off = int(ev["offset"])
        page = (off // 4096) * 4096
        if page not in pages:
            unknown_page_events.append({"seq": ev["seq"], "offset": ev["bar_offset"],
                                        "direction": ev["direction"]})
            continue
        applied += 1
        width = int(ev["width"])
        val = int(ev["value"])
        direction = ev["direction"]
        mnemonic = ev.get("mnemonic")
        pgo = off - page
        if pgo < 0 or pgo + width > 4096:
            raise SystemExit("event outside page: %r" % ev)
        raw = [(val >> (8 * i)) & 0xFF for i in range(width)]
        ev_summary = {
            "seq": ev["seq"],
            "pc": ev["pc"],
            "direction": direction,
            "width": width,
            "value_hex": ev["value_hex"],
            "mnemonic": mnemonic,
            "tid": ev["tid"],
        }
        if direction == "W":
            for i, b in enumerate(raw):
                idx = pgo + i
                pr = pages[page]["prov"][idx]
                if pr["source"] != "unknown":
                    pr["prior_sources"].append({
                        "source": pr["source"], "value": pr["value"],
                        "seq": pr["last_seq"], "event": pr["last_event"],
                    })
                pages[page]["data"][idx] = b
                pr.update({
                    "value": "0x%02x" % b,
                    "source": "host_write",
                    "last_seq": ev["seq"],
                    "last_event": ev_summary,
                    "verified_by_read_seq": None,
                })
        elif direction in ("R", "RW"):
            value_usable = (
                direction == "R"
                and mnemonic in ACTUAL_READ_MNEMONICS
                and val is not None
            )
            # cmp/test/etc are not memory value evidence.  `add/sub` in the
            # decoder has direction R and a recovered memory value; the explicit
            # membership above keeps that case while excluding cmp/test.
            if not value_usable:
                non_value_reads.append({
                    "seq": ev["seq"], "offset": ev["bar_offset"],
                    "width": width, "mnemonic": mnemonic,
                    "decoded_value_hex": ev.get("value_hex"),
                    "op_str": ev.get("op_str"),
                })
                continue
            for i, b in enumerate(raw):
                idx = pgo + i
                pr = pages[page]["prov"][idx]
                if pr["source"] == "unknown":
                    pages[page]["data"][idx] = b
                    pr.update({
                        "value": "0x%02x" % b,
                        "source": "firmware_read",
                        "last_seq": ev["seq"],
                        "last_event": ev_summary,
                        "verified_by_read_seq": None,
                    })
                else:
                    known = int(pr["value"], 16)
                    if known == b:
                        pr["verified_by_read_seq"] = ev["seq"]
                    else:
                        conflicts.append({
                            "page": hex(page), "offset": hex(page + idx),
                            "seq": ev["seq"],
                            "previous": {"source": pr["source"], "value": pr["value"],
                                         "seq": pr["last_seq"]},
                            "read_value": "0x%02x" % b,
                            "mnemonic": mnemonic,
                        })
                        pr["prior_sources"].append({
                            "source": pr["source"], "value": pr["value"],
                            "seq": pr["last_seq"], "event": pr["last_event"],
                        })
                        pages[page]["data"][idx] = b
                        pr.update({
                            "value": "0x%02x" % b,
                            "source": "firmware_read",
                            "last_seq": ev["seq"],
                            "last_event": ev_summary,
                            "verified_by_read_seq": None,
                        })
        else:
            raise SystemExit("unexpected direction %r" % direction)

    out_pages = {}
    for page in PAGES:
        buf = bytes(pages[page]["data"])
        prov = pages[page]["prov"]
        counts = {"host_write": 0, "firmware_read": 0, "unknown": 0}
        for pr in prov:
            counts[pr["source"]] += 1
        stats[hex(page)] = counts
        # Compact runs help human review; per_byte remains authoritative.
        runs = []
        i = 0
        while i < 4096:
            s = prov[i]["source"]
            j = i + 1
            while j < 4096 and prov[j]["source"] == s:
                j += 1
            runs.append({"page_offset": hex(page + i),
                         "length": j - i, "source": s})
            i = j
        out_pages[hex(page)] = {
            "page": hex(page),
            "size": 4096,
            "sha256_raw_bin": sha256(buf),
            "counts": counts,
            "runs": runs,
            "per_byte": prov,
        }
        out_pages[hex(page)]["_bin"] = buf

    return {
        "tool": "reconstruct_bar.py",
        "run": run,
        "bar_input": str(bar_path),
        "bar_input_sha256": sha256(bar_path.read_bytes()),
        "ioctl_input": str(ioctl_path),
        "raise_cutoff": cutoff,
        "event_count_before_raise": len(pre),
        "events_applied": applied,
        "events_on_other_pages": unknown_page_events,
        "non_value_reads": non_value_reads,
        "conflicts": conflicts,
        "pages": out_pages,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--bar", required=True)
    ap.add_argument("--ioctl", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()
    tag = args.tag or args.run
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    res = reconstruct(args.run, Path(args.bar), Path(args.ioctl))
    manifest_pages = {}
    for page_hex, pinfo in res["pages"].items():
        binp = outdir / ("raise_pre_%s_%s.bin" % (tag, page_hex))
        binp.write_bytes(pinfo.pop("_bin"))
        pinfo["image_path"] = binp.name
        pinfo["image_sha256"] = sha256(binp.read_bytes())
        manifest_pages[page_hex] = {
            "image_path": pinfo["image_path"],
            "image_sha256": pinfo["image_sha256"],
            "counts": pinfo["counts"],
        }
    ann_path = outdir / ("raise_pre_%s_annot.json" % tag)
    with open(ann_path, "w") as f:
        json.dump(res, f, separators=(",", ":"))
        f.write("\n")
    manifest = {
        "tool": "reconstruct_bar.py",
        "run": args.run,
        "tag": tag,
        "cutoff": res["raise_cutoff"],
        "event_count_before_raise": res["event_count_before_raise"],
        "events_applied": res["events_applied"],
        "non_value_reads": res["non_value_reads"],
        "conflicts": res["conflicts"],
        "pages": manifest_pages,
        "annotation_file": ann_path.name,
        "annotation_sha256": sha256(ann_path.read_bytes()),
    }
    (outdir / ("raise_pre_%s_manifest.json" % tag)).write_text(json.dumps(manifest, indent=1) + "\n")
    print(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
