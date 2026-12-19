#!/usr/bin/env python3
"""Per-segment command provenance for a two-Task / two-Core NNRV carrier.

Offline only.  For each NNRV segment it:
  * extracts the segment's program bytes;
  * re-emits the program from the frozen plan/build with the current emitter;
  * compares the candidate segment command and program byte-for-byte;
  * compares against the source model's command segment and optional vendor model;
  * rejects known probe markers and unresolved JAL caves.

It does not prove task execution, completion, numeric correctness, or physical
core assignment.  Those belong to the execution-observation and numeric-
attribution work packages.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rk1828_single_core_command_audit as a  # noqa: E402


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _programs(src: dict, build_rec: dict | None) -> tuple[dict, list[dict]]:
    parsed = a._parse_command_from_source(src, build_rec)
    out = []
    for s in parsed.get("segments", []):
        off = int(s["offset"], 0)
        seg = src["command_image"][off:]
        entry = s.get("entry")
        n = s.get("program_bytes")
        prog = (seg[entry:entry + n] if entry is not None and n is not None else b"")
        out.append({"offset": off, "segment": seg, "parsed": s,
                    "program": prog, "program_sha256": sha(prog) if prog else None})
    return parsed, out


def audit(model: str, plan: str, emitter_build: str, source_model: str | None = None,
          vendor_model: str | None = None, target_vendor_read: bool = False,
          plan_origin: str = "UNKNOWN") -> dict:
    src = a._load_container(Path(model))
    plan_data = json.loads(Path(plan).read_text())
    build = json.loads(Path(emitter_build).read_text())
    source = a._load_container(Path(source_model)) if source_model else None
    vendor = a._load_container(Path(vendor_model)) if vendor_model else None

    parsed, cand_progs = _programs(src, build)
    _, source_progs = _programs(source, build) if source else (None, [])
    _, vendor_progs = _programs(vendor, build) if vendor else (None, [])

    vendor_hashes = {p["program_sha256"] for p in vendor_progs
                     if p["program_sha256"]}
    source_hashes = {p["program_sha256"] for p in source_progs
                     if p["program_sha256"]}
    rows = []
    problems = []
    for i, cp in enumerate(cand_progs):
        # Re-emission is evaluated on a one-segment view so the emitter's
        # segment-local entry/offset rules are not accidentally applied to the
        # whole two-segment command image.
        one_src = copy.deepcopy(src)
        one_src["command_image"] = cp["segment"]
        one_src["sha256"] = sha(cp["segment"])
        one_parsed = a._parse_command_from_source(one_src, build)
        exact = a.exact_reemission(plan_data, build, one_src, one_parsed)
        probe = a.check_probe_free(one_src, one_parsed)
        cave = a.check_cave_free(one_src, one_parsed)
        vendor_copy = cp["program_sha256"] in vendor_hashes if vendor_hashes else None
        source_match = cp["program_sha256"] in source_hashes if source_hashes else None
        row = {
            "segment_index": i,
            "nnrv_offset": "0x%x" % cp["offset"],
            "entry": cp["parsed"].get("entry"),
            "entry_runtime": cp["parsed"].get("entry_runtime"),
            "program_bytes": cp["parsed"].get("program_bytes"),
            "program_sha256": cp["program_sha256"],
            "exact_reemission": exact,
            "source_program_match": source_match,
            "vendor_program_copy": vendor_copy,
            "probe_free": probe,
            "cave_free": cave,
        }
        rows.append(row)
        if exact.get("status") != "pass":
            problems.append("segment %d exact re-emission=%s" % (i, exact.get("status")))
        if source is not None and source_match is not True:
            problems.append("segment %d does not match source model program" % i)
        if vendor_copy is True:
            problems.append("segment %d is byte-identical to a vendor program" % i)
        if probe.get("status") != "pass":
            problems.append("segment %d probe_free=%s" % (i, probe.get("status")))
        if cave.get("status") != "pass":
            problems.append("segment %d cave_free=%s" % (i, cave.get("status")))
    if target_vendor_read:
        problems.append("target vendor command was read before command generation")
    if plan_origin == "vendor_trace_direct":
        problems.append("plan origin is direct vendor trace")
    status = "FAIL" if problems else ("PASS" if len(rows) == 2 else "INCONCLUSIVE")
    if len(rows) != 2 and not problems:
        problems.append("expected exactly 2 NNRV segments, got %d" % len(rows))
    return {
        "schema": "rk1828-dual-command-provenance/v1",
        "status": status,
        "model": {"path": str(Path(model).resolve()), "sha256": sha(Path(model).read_bytes())},
        "plan": {"path": str(Path(plan).resolve()), "sha256": sha(Path(plan).read_bytes()),
                 "origin": plan_origin},
        "emitter_build": {"path": str(Path(emitter_build).resolve()),
                          "sha256": sha(Path(emitter_build).read_bytes())},
        "source_model": None if source is None else {
            "path": str(Path(source_model).resolve()), "sha256": source["sha256"]},
        "vendor_model": None if vendor is None else {
            "path": str(Path(vendor_model).resolve()), "sha256": vendor["sha256"]},
        "target_vendor_read": target_vendor_read,
        "segments": rows,
        "problems": problems,
        "scope": {
            "proves": "each NNRV segment program is re-emitted from the frozen plan/build and matches the candidate; no vendor program copy/probe/cave",
            "does_not_prove": ["task execution", "completion", "physical core assignment",
                               "output storage isolation", "numeric correctness", "M1-M3"],
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--plan", required=True)
    ap.add_argument("--emitter-build", required=True)
    ap.add_argument("--source-model")
    ap.add_argument("--vendor-model")
    ap.add_argument("--target-vendor-read", action="store_true")
    ap.add_argument("--plan-origin", default="UNKNOWN")
    ap.add_argument("--json-out", required=True)
    a = ap.parse_args()
    rec = audit(a.model, a.plan, a.emitter_build, a.source_model, a.vendor_model,
                a.target_vendor_read, a.plan_origin)
    Path(a.json_out).write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps({"status": rec["status"], "problems": rec["problems"],
                      "segments": [{k: s[k] for k in
                                    ("segment_index", "program_sha256",
                                     "exact_reemission", "source_program_match",
                                     "vendor_program_copy")}
                                   for s in rec["segments"]]}, indent=1))
    return 0 if rec["status"] == "PASS" else (2 if rec["status"] == "FAIL" else 3)


if __name__ == "__main__":
    raise SystemExit(main())
