#!/usr/bin/env python3
"""Build / verify manifest for the non-quant four-path full-chain archive."""
from __future__ import annotations
import argparse, hashlib, json, time
from pathlib import Path
HERE=Path(__file__).resolve().parent; WORKSPACE=HERE.parent
ARCHIVE=WORKSPACE/"results/2026-12-21-moe-nonquant-full-chain"
CLAIMS=["C-1979"]
def _sha_file(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for c in iter(lambda:f.read(1<<20),b""): h.update(c)
    return h.hexdigest()
def build(archive=ARCHIVE):
    files={}
    for p in sorted(archive.rglob("*")):
        if not p.is_file(): continue
        rel=p.relative_to(archive).as_posix()
        if rel=="manifest.json" or "__pycache__" in rel or rel.endswith(".tmp"): continue
        files[rel]={"bytes":p.stat().st_size,"sha256":_sha_file(p)}
    return {"archive":str(archive.relative_to(WORKSPACE)),"created_at":time.strftime("%Y-%m-%dT%H:%M:%S"),
            "claims":CLAIMS,"file_count":len(files),"total_bytes":sum(v["bytes"] for v in files.values()),"files":files}
def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--archive",type=Path,default=ARCHIVE); ap.add_argument("--check",action="store_true"); a=ap.parse_args()
    archive=a.archive.resolve(); man=build(archive); mp=archive/"manifest.json"
    if a.check:
        old=json.loads(mp.read_text(encoding="utf-8")); diffs=[k for k in sorted(set(old.get("files",{}))|set(man["files"])) if old.get("files",{}).get(k)!=man["files"].get(k)]
        print(json.dumps({"ok":not diffs,"file_count":man["file_count"],"total_bytes":man["total_bytes"],"diff_count":len(diffs),"diffs":diffs[:20]},indent=2))
        raise SystemExit(0 if not diffs else 2)
    mp.write_text(json.dumps(man,indent=2,ensure_ascii=False,sort_keys=True)+"\n",encoding="utf-8")
    print(json.dumps({"manifest":str(mp),"file_count":man["file_count"],"total_bytes":man["total_bytes"],"sha256":_sha_file(mp)},indent=2))
if __name__=="__main__": main()
