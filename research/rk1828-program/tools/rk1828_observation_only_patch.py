#!/usr/bin/env python3
"""Replace only the command segments of a two-Task template with new probes.

Used to isolate an observation-protocol change from FBS changes: the Header/SubModel
and every non-command byte of the template are preserved; the final file must have the
same FBS hash, and the only changed byte ranges are the two command segments.
"""
from __future__ import annotations
import argparse, hashlib, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import rk1828_min_container as mc


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def command_image(model: str) -> bytes:
    d = Path(model).read_bytes()
    lay = mc.top_layout_parse(d)
    return d[lay["network_offset"]:lay["network_offset"] + lay["command_size"]]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--template-rknn", required=True)
    ap.add_argument("--cmd0-model", required=True)
    ap.add_argument("--cmd1-model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--json", required=True)
    a = ap.parse_args()
    tmpl = bytearray(Path(a.template_rknn).read_bytes())
    lay = mc.top_layout_parse(tmpl)
    c0 = command_image(a.cmd0_model)
    c1 = command_image(a.cmd1_model)
    if len(c0) + len(c1) != lay["command_size"]:
        raise SystemExit("command image sizes %d+%d != template command_size %d"
                         % (len(c0), len(c1), lay["command_size"]))
    start = lay["network_offset"]
    fbs_start = lay["sub_fbs_offset"]
    fbs_end = fbs_start + lay["sub_fbs_size"]
    fbs_before = sha(tmpl[fbs_start:fbs_end])
    prefix_before = sha(tmpl[:start])
    old = bytes(tmpl[start:start + len(c0) + len(c1)])
    tmpl[start:start + len(c0)] = c0
    tmpl[start + len(c0):start + len(c0) + len(c1)] = c1
    out = bytes(tmpl)
    fbs_after = sha(out[fbs_start:fbs_end])
    prefix_after = sha(out[:start])
    if fbs_before != fbs_after or prefix_before != prefix_after:
        raise SystemExit("non-command bytes changed")
    rec = {
        "schema": "rk1828-observation-only-patch-v1",
        "template": str(Path(a.template_rknn).resolve()),
        "template_sha256": sha(Path(a.template_rknn).read_bytes()),
        "out": str(Path(a.out).resolve()),
        "out_sha256": sha(out),
        "command_image0": str(Path(a.cmd0_model).resolve()),
        "command_image0_sha256": sha(c0),
        "command_image1": str(Path(a.cmd1_model).resolve()),
        "command_image1_sha256": sha(c1),
        "layout": lay,
        "command_file_ranges": [[start, start + len(c0)], [start + len(c0), start + len(c0) + len(c1)]],
        "non_command_prefix_sha256": prefix_before,
        "fbs_sha256": fbs_before,
        "old_command_sha256": sha(old),
        "new_command_sha256": sha(c0 + c1),
        "changed_only_command_segments": True,
        "fbs_unchanged": fbs_before == fbs_after,
        "scope": "observation-only command replacement; FBS/Header/SubModel unchanged",
    }
    Path(a.out).write_bytes(out)
    Path(a.json).write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps({k: rec[k] for k in ("out", "out_sha256", "fbs_sha256",
                                          "new_command_sha256", "fbs_unchanged")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
