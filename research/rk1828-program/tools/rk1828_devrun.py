#!/usr/bin/env python3
"""Run one byte-patched RKNN3 image on the device and record the observation.

This is the device-experiment harness the static work was missing.  It exists so that
every device experiment is (a) one variable at a time, (b) built through
`rk1828_patch.py` (so the expected old bytes must match), (c) logged with the *fresh*
run's own output, and (d) followed by a health check.

Risk envelope (agreed with the user, 2026-11-23): experiments up to "worst case needs a
power cycle of the card" are allowed; **firmware flashing is not** -- this tool never
touches `pcie_upgrade_tool`, `rknn3_startup` or `/lib/firmware`.

What it does, in order:
  1. build the patched image from a patch spec and record sha256 + differing ranges;
  2. run `rknn3_model_test` **once** on the patched image with a hard wall-clock timeout,
     into a fresh log file, and extract the output checksum and the loop timings;
  3. run the *vendor* image on the same input as a health/oracle check;
  4. write `record.json` with: patch, diff ranges, both runs, verdict, and wall clock.

A patched run whose checksum equals the vendor oracle still proves the patched bytes
were executed (the image differs and the device accepted it); a different checksum
proves the patched field reaches execution.

Usage:
  python3 rk1828_devrun.py --model M --weight W --input X.npy \
      --label pc40-value-3fffff \
      --patch '{"offset":45084,"expect":"37078000","new":"37074000"}' \
      --out results/<date>/<label>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
import rk1828_patch as patch  # noqa: E402

ORACLE = "0x15ad8318e64ce586"
CHECKSUM_RE = re.compile(r"baseline checksum: (0x[0-9a-fA-F]+)")
TIMING_RE = re.compile(r"loop (\d+): input sync ([\d.]+) ms, run ([\d.]+) ms")


def sha256_file(p: str) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def accept_output(npy_path: str, started_at: float, log_text: str,
                  status: str = "exited", rc: int | None = 0) -> bool:
    """A saved output is only *this* run's, and only counts as an accepted observation,
    when the run finished normally (`status == "exited"`, `rc == 0`), the file appeared
    after the run started, and the run logged a checksum.  A stale file, a non-zero exit
    or a timed-out run must never yield an accepted snapshot."""
    if status != "exited" or rc != 0:
        return False
    if not os.path.exists(npy_path):
        return False
    if os.path.getmtime(npy_path) < started_at:
        return False
    return bool(CHECKSUM_RE.search(log_text))


def run_model(model: str, weight: str, inp: str, core_mask: str, log_path: str,
              timeout: float, out_npy: str | None = None) -> dict:
    """Run rknn3_model_test once, into a fresh log.  Never kills the child silently."""
    cmd = ["rknn3_model_test", model, weight, core_mask, inp, "", "0", "1", "0",
           "path", "none", "1"]
    t0 = time.time()
    # Freshness: a previous run in the same directory must not be mistaken for this one.
    npy = os.path.join(os.getcwd(), "rt_output0.npy")
    if os.path.exists(npy):
        os.remove(npy)
    with open(log_path, "wb") as fh:
        p = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT,
                             stdin=subprocess.DEVNULL)
        status = "exited"
        try:
            p.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            status = "timeout"
            p.kill()
            p.wait()
    wall = time.time() - t0
    # The demo writes `rt_output0.npy` into the *current directory*.  Two hazards:
    # (a) a later run (the health check) overwrites it -> copy immediately;
    # (b) a failed/timed-out run may leave a *stale* file -> only accept a file that
    #     appeared after this run started, and only from a run that produced a checksum.
    rc = p.returncode
    text = open(log_path, "rb").read().decode("utf-8", "replace")
    npy_ok = accept_output(npy, t0, text, status, rc)
    if not npy_ok:
        pass
    else:
        npy_ok = True
        if out_npy:
            shutil.copyfile(npy, out_npy)
    cs = CHECKSUM_RE.findall(text)
    timing = TIMING_RE.findall(text)
    return {"cmd": cmd, "status": status, "wall_s": round(wall, 3),
            "checksum": cs[0] if cs else None,
            # A checksum is only an *observation*; "matches the oracle" additionally
            # requires that the run finished normally, otherwise a failing or killed
            # run that happened to log the oracle line would be reported as a pass.
            "oracle_checksum_seen": bool(cs) and cs[0].lower() == ORACLE.lower(),
            "matches_oracle": (status == "exited" and rc == 0 and bool(cs)
                               and cs[0].lower() == ORACLE.lower()),
            "run_ms": float(timing[0][2]) if timing else None,
            "log": log_path, "log_bytes": os.path.getsize(log_path),
            "exit_code": rc, "output_fresh": npy_ok,
            "out_npy": out_npy if npy_ok else None,
            "out_npy_sha256": (sha256_file(out_npy)
                               if npy_ok and out_npy and os.path.exists(out_npy) else None),
            "log_tail": text.strip().splitlines()[-6:]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--weight", required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--core-mask", default="0x1")
    ap.add_argument("--label", required=True)
    ap.add_argument("--patch", action="append", default=[],
                    help="JSON patch spec (offset/expect/new), repeatable")
    ap.add_argument("--out", required=True, help="result directory")
    ap.add_argument("--timeout", type=float, default=60.0,
                    help="wall-clock limit for the patched run (the runtime has no watchdog)")
    ap.add_argument("--skip-health", action="store_true")
    ap.add_argument("--weight-patch", default=None,
                    help="JSON list of {copy_from, copy_to, len} byte-range copies applied to "
                         "the .weight file; the copy source is kept so the record stays auditable")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    patches = [json.loads(s) for s in args.patch]
    patched = os.path.join(args.out, "patched.rknn")
    info = patch.apply(args.model, patches, patched) if patches else None
    model_to_run = patched if patches else args.model

    weight_to_run = args.weight
    wcopy = None
    if args.weight_patch:
        spec = json.loads(args.weight_patch)
        orig = bytes(open(args.weight, "rb").read())
        # Copies always read from the ORIGINAL file, so several copies compose and a
        # swap (two overlapping-in-role copies) does not corrupt itself.
        src = bytearray(orig)
        wcopy = {"patches": [], "source_sha256": sha256_file(args.weight)}
        for p in spec:
            a, b, n = int(p["copy_from"]), int(p["copy_to"]), int(p["len"])
            if b + n > len(src):
                raise SystemExit("weight patch copies past the end of the file")
            chunk = orig[a:a + n]
            src[b:b + n] = chunk
            wcopy["patches"].append({"copy_from": a, "copy_to": b, "len": n,
                                     "sha256": hashlib.sha256(chunk).hexdigest(),
                                     "note": p.get("note", "")})
        weight_to_run = os.path.join(args.out, "patched.weight")
        with open(weight_to_run, "wb") as fh:
            fh.write(src)
        wcopy["patched_sha256"] = sha256_file(weight_to_run)
        wcopy["patched_bytes"] = len(src)

    rec = {"label": args.label, "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
           "model": os.path.abspath(args.model), "model_sha256": sha256_file(args.model),
           "weight": os.path.abspath(args.weight), "weight_sha256": sha256_file(args.weight),
           "input": os.path.abspath(args.input), "core_mask": args.core_mask,
           "patches": patches, "patch_info": info,
           "patched_sha256": sha256_file(model_to_run),
           "weight_run": os.path.abspath(weight_to_run),
           "weight_run_sha256": sha256_file(weight_to_run),
           "weight_patch": wcopy,
           "oracle": ORACLE}

    rec["run"] = run_model(model_to_run, weight_to_run, args.input, args.core_mask,
                           os.path.join(args.out, "run.log"), args.timeout,
                           os.path.join(args.out, "run-out.npy"))
    if not args.skip_health:
        rec["health"] = run_model(args.model, args.weight, args.input, args.core_mask,
                                  os.path.join(args.out, "health-vendor.log"), args.timeout,
                                  os.path.join(args.out, "health-out.npy"))
    else:
        rec["health"] = None

    run, health = rec["run"], rec["health"] or {}
    if patches:
        if run["status"] == "timeout":
            rec["verdict"] = "patched run did not finish within %.0f s" % args.timeout
        elif run["checksum"] is None:
            rec["verdict"] = "patched run produced no checksum (runtime error)"
        elif run["status"] != "exited" or run.get("exit_code") not in (0, None):
            # A run that printed a checksum but did not finish normally is a *failure*,
            # not a result: it must never be classified as "the field changed the output".
            rec["verdict"] = ("patched run did not finish normally (status=%s, exit=%s) -> "
                              "no conclusion about the field" %
                              (run["status"], run.get("exit_code")))
        elif run["matches_oracle"] and health.get("matches_oracle"):
            rec["verdict"] = ("patched run reproduced the vendor oracle -> the patched "
                              "field does not change the computed result")
        elif health.get("matches_oracle"):
            rec["verdict"] = ("patched run changed the result (oracle still reproduces on "
                              "the vendor image) -> the patched field reaches execution")
        else:
            rec["verdict"] = "device unhealthy after the run (vendor oracle did not reproduce)"
    else:
        rec["verdict"] = ("control run: oracle reproduced" if run["matches_oracle"]
                          else "control run: oracle MISMATCH")

    with open(os.path.join(args.out, "record.json"), "w") as fh:
        json.dump(rec, fh, indent=1)
    print(json.dumps({k: rec[k] for k in ("label", "verdict")}, ensure_ascii=False))
    print("  patched : status=%s checksum=%s run=%s ms wall=%s s" %
          (run["status"], run["checksum"], run["run_ms"], run["wall_s"]))
    if rec["health"]:
        print("  health  : status=%s checksum=%s" %
              (health["status"], health["checksum"]))
    return 0 if (rec["health"] or {}).get("matches_oracle") in (True, None) else 3


if __name__ == "__main__":
    raise SystemExit(main())
