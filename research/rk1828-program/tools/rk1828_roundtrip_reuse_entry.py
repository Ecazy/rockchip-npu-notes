#!/usr/bin/env python3
"""Single frozen persistent context session through the existing serial short-circuit gate."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import rk1828_serial_calib as serial
from rk1828_pipeline_run import verify_pins


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", type=Path, required=True)
    parser.add_argument("--out-root", type=Path, required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    frozen = json.loads(args.freeze.read_text())
    verify_pins(frozen)
    candidate = frozen["candidate"]
    runner = Path(__file__).with_name("rk1828_roundtrip_reuse.py")
    directory = args.out_root / args.tag
    if directory.exists() and not args.dry_run:
        raise ValueError("refuse to reuse an experiment directory")
    if args.dry_run:
        return subprocess.run([sys.executable, str(runner), "--freeze", str(args.freeze),
            "--out-dir", str(directory), "--tag", args.tag, "--dry-run"], check=False).returncode
    code, record, fresh = serial.run_one(candidate["model"]["path"], candidate["weight"]["path"],
        candidate["input"]["path"], str(directory), args.tag, runner=str(runner),
        core_mask=candidate["core_mask"], runner_args=["--freeze", str(args.freeze.resolve())])
    if code == 86:
        print("DEVICE_HEALTH_LOST_STOP; no further analysis or calls", flush=True)
        return 86
    ok = code == 0 and fresh and serial.is_ok(record)
    args.out_root.mkdir(parents=True, exist_ok=True)
    (args.out_root / f"serial-{args.tag}.json").write_text(json.dumps(dict(freeze=str(args.freeze.resolve()),
        child_exit_code=code, record_fresh=fresh, verdict="PASS" if ok else "FAIL", record=record), indent=2) + "\n")
    print("PASS" if ok else "FAIL")
    return 0 if ok else 3


if __name__ == "__main__":
    raise SystemExit(main())
