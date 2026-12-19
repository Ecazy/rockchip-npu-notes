#!/usr/bin/env python3
"""WO-3c Stage D5 + Stage H (item 5) vendor service cold-boot recovery verification."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
WIN = HERE.parent
PROG = WIN.parents[1]
sys.path.insert(0, str(PROG / "tools"))

import rk1828_onboard as ONB  # noqa: E402

LOCK = "/tmp/rk1828-device.lock"
ORACLE_HEX = "0x15ad8318e64ce586"


def write_json_fsync(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--purpose", required=True)
    args = ap.parse_args()

    outdir = Path(args.outdir).resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    lock_text = Path(LOCK).read_text(errors="replace").strip() if os.path.exists(LOCK) else ""
    if ("purpose=" + args.purpose) not in lock_text:
        raise SystemExit(f"not under expected device lock: {lock_text!r}")

    uptime_since = subprocess.check_output(["uptime", "-s"], text=True).strip()
    is_enabled = (
        subprocess.run(
            ["systemctl", "is-enabled", "rknn3.service"], capture_output=True, text=True
        ).stdout.strip()
    )
    is_active = (
        subprocess.run(
            ["systemctl", "is-active", "rknn3.service"], capture_output=True, text=True
        ).stdout.strip()
    )
    health = ONB.health_check(str(outdir), "vendor-recovery", oracle=ORACLE_HEX)
    ok = is_enabled == "enabled" and is_active == "active" and bool(health.get("ok"))
    rec = {
        "tool": "WO-3c Stage D5 + Stage H5 vendor service cold-boot recovery",
        "purpose": args.purpose,
        "lock_text": lock_text,
        "uptime_since": uptime_since,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "rknn3_service_is_enabled": is_enabled,
        "rknn3_service_is_active": is_active,
        "vendor_oracle_health": health,
        "ok": ok,
    }
    write_json_fsync(outdir / "h5_vendor_recovery.json", rec)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
