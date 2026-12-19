#!/usr/bin/env python3
"""WO-3b T0 post-reboot vendor oracle health check (under rk1828_device_lock.py)."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
WIN = HERE.parent
ROOT = WIN.parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import rk1828_onboard as ONB  # noqa: E402

DEVICE = "/dev/pcie-rkep-0000:02:00.0"
LOCK = "/tmp/rk1828-device.lock"
ORACLE = "0x15ad8318e64ce586"


def write_json(path: Path, obj: dict) -> None:
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1)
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
    os.chdir(str(outdir))

    lock_text = Path(LOCK).read_text(errors="replace").strip() if os.path.exists(LOCK) else ""
    if ("purpose=" + args.purpose) not in lock_text:
        raise SystemExit("not running under expected lock: %r" % (lock_text,))
    if not os.path.exists(DEVICE):
        raise SystemExit("device node missing: %s" % DEVICE)

    rec = ONB.health_check(str(outdir), "post", oracle=ORACLE)
    rec["purpose"] = args.purpose
    rec["lock_text"] = lock_text
    rec["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    write_json(outdir / "result.json", rec)
    print(json.dumps(rec, indent=1))
    return 0 if rec.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
