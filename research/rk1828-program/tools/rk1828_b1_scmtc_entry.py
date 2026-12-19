#!/usr/bin/env python3
"""Frozen single-attempt entry for B1 same-core two-Task runs.

All device calls remain inside rk1828_b1_scmtc_runner.py, which performs the mandatory
pre/post health checks around exactly one rknn3_model_test invocation.  This entry adds
the serial gate: it accepts only a fresh PASS record whose health records are both ok.
"""
from __future__ import annotations
import argparse, json, os, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rk1828_serial_calib as sc


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--freeze", required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--tag", default="b1")
    ap.add_argument("--core-mask", default=None)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    f = json.loads(Path(a.freeze).read_text())
    c = f["candidate"]
    inputs = c["inputs"]
    model = c["model"]["path"]
    weight = c["weight"]["path"]
    core_mask = a.core_mask or c.get("core_mask", "0x2")
    if a.dry_run:
        cmd = [sys.executable, str(HERE / "rk1828_b1_scmtc_runner.py"),
               "--freeze", str(Path(a.freeze).resolve()),
               "--out-dir", os.path.join(a.out_root, a.tag),
               "--tag", a.tag, "--core-mask", core_mask,
               "--rknn", model, "--weight", weight,
               "--input", inputs[0]["path"], "--dry-run"]
        rc = subprocess.run(cmd, check=False).returncode
        print(json.dumps({"dry_run": True, "preflight_rc": rc,
                          "freeze": str(Path(a.freeze).resolve())}, indent=1))
        return rc
    outd = os.path.join(a.out_root, a.tag)
    rc, rec, fresh = sc.run_one(model, weight, inputs[0]["path"], outd, a.tag,
                                runner=str(HERE / "rk1828_b1_scmtc_runner.py"),
                                core_mask=core_mask,
                                runner_args=["--freeze", str(Path(a.freeze).resolve())])
    ok = bool(rc == 0 and fresh and sc.is_ok(rec) and rec.get("verdict") == "PASS")
    summary = {
        "freeze": str(Path(a.freeze).resolve()),
        "tag": a.tag,
        "core_mask": core_mask,
        "child_exit_code": rc,
        "record_fresh": fresh,
        "record": rec,
        "ok": ok,
        "verdict": "PASS" if ok else "FAIL",
    }
    Path(a.out_root).mkdir(parents=True, exist_ok=True)
    Path(a.out_root, "b1-serial-%s.json" % a.tag).write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps({k: summary[k] for k in
                      ("tag", "child_exit_code", "record_fresh", "ok", "verdict")}, indent=1))
    return 0 if ok else 3


if __name__ == "__main__":
    raise SystemExit(main())
