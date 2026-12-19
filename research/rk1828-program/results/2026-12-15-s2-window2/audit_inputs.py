#!/usr/bin/env python3
"""Summarize generator read inputs from the strace log (offline audit, no device)."""
import hashlib, json, os, re, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
STRACE = HERE / "logs" / "strace.log"
LINE = re.compile(r'openat\([^,]+, "([^"]+)"(?:, ([^)]*))?\)')
ALLOWED_PREREG = str(ROOT / "results/2026-12-14-generate-prereg/prereg.json")

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

def main():
    seen = {}
    for line in STRACE.read_text(errors="ignore").splitlines():
        m = LINE.search(line)
        if not m:
            continue
        p, flags = m.group(1), (m.group(2) or "")
        if "O_WRONLY" in flags:
            continue
        if not p.startswith("/"):
            p = os.path.normpath(os.path.join(str(ROOT), p))
        if not (p == str(ROOT) or p.startswith(str(ROOT) + "/")):
            continue
        if "/.venv/" in p:
            continue
        seen[p] = seen.get(p, 0) + 1
    groups = {"prereg": [], "generator": [], "tools": [], "generated_artifacts": [], "other": []}
    forbidden = []
    for p, n in sorted(seen.items()):
        rel = os.path.relpath(p, ROOT)
        if not os.path.isfile(p):
            continue
        rec = {"path": rel, "opens": n, "bytes": os.path.getsize(p), "sha256": sha(p)}
        if p == ALLOWED_PREREG:
            groups["prereg"].append(rec)
        elif p == str(HERE / "make_s2_artifacts.py"):
            groups["generator"].append(rec)
        elif rel.startswith("tools/"):
            groups["tools"].append(rec)
        elif rel.startswith("results/2026-12-15-s2-window2/"):
            groups["generated_artifacts"].append(rec)
        else:
            groups["other"].append(rec)
        # forbid any vendor product/evidence and any results file outside prereg/artifact dir
        if rel.startswith("tmp/"):
            forbidden.append(rel)
        if rel.startswith("results/") and not (p == ALLOWED_PREREG or rel.startswith("results/2026-12-15-s2-window2/")):
            forbidden.append(rel)
        if (rel.endswith(".rknn") or rel.endswith(".weight")) and not rel.startswith("results/2026-12-15-s2-window2/"):
            forbidden.append(rel)
    tool_sources = []
    for name in ["rk1828_desc_rules.py", "rk1828_desc_rules.json", "rk1828_weight_pack.py",
                 "rk1828_min_container_matmul.py", "rk1828_shell_build.py", "rk1828_emit_minconv.py",
                 "rk1828_footprint_check.py", "rk1828_emulate.py", "rk1828_command_scan.py",
                 "rk1828_io_slots.py", "rk1828_container_assemble.py"]:
        fp = ROOT / "tools" / name
        if fp.exists():
            tool_sources.append({"path": "tools/" + name, "bytes": fp.stat().st_size, "sha256": sha(fp)})
    out = {
        "command": "strace -f -e trace=openat -s 300 -o logs/strace.log .venv/bin/python make_s2_artifacts.py",
        "tool_source_hashes": tool_sources,
        "venv_note": "Python runtime, numpy, capstone, flatbuffers and rknn.fbs schema extensions are loaded from .venv/lib/python3.12/site-packages; they are toolchain libraries, not vendor model/container data.",
        "strace_log": {"path": "logs/strace.log", "bytes": STRACE.stat().st_size, "sha256": sha(STRACE)},
        "policy": "allowed reads: frozen prereg.json, generator script, tools/, generated artifacts; venv/runtime excluded; no vendor .rknn/.weight or results evidence",
        "forbidden_reads": sorted(set(forbidden)),
        "groups": groups,
        "summary": {k: len(v) for k, v in groups.items()},
    }
    (HERE / "INPUT_AUDIT.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({"summary": out["summary"], "forbidden_reads": out["forbidden_reads"]}, indent=1))
    return 1 if forbidden else 0

if __name__ == "__main__":
    raise SystemExit(main())
