#!/usr/bin/env python3
"""Serialize device access through one advisory lock.

Why: more than one agent/session can work in this repo, and the RK1828 is a single PCIe
card that wedges on a bad submission.  Every device command should run under this lock so
that a second worker either waits or is told who holds it.

Conventions
  * lock file: /tmp/rk1828-device.lock (flock, exclusive, non-blocking by default)
  * the file body names the holder: pid, purpose, ISO timestamp (rewritten while held)
  * every device command is prefixed:  tools/rk1828_device_lock.py --purpose "..." -- cmd ...

Usage
  tools/rk1828_device_lock.py --status
  tools/rk1828_device_lock.py --purpose "baseline" --wait 600 -- /usr/bin/rknn3_model_test ...
  tools/rk1828_device_lock.py --purpose "baseline" --wait 600 -- bash -c "python3 tools/rk1828_accept_run.py ..."

Exit codes: 0 command ran (its own status is forwarded), 75 lock busy, 64 usage error.
"""
import argparse
import datetime
import fcntl
import os
import subprocess
import sys

LOCK_PATH = os.environ.get("RK1828_DEVICE_LOCK", "/tmp/rk1828-device.lock")
BUSY = 75


def _read_holder():
    try:
        return open(LOCK_PATH, encoding="utf-8", errors="replace").read().strip()
    except OSError:
        return ""


def _open_lock():
    """Open the lock file WITHOUT O_CREAT when it already exists.

    O_CREAT on an existing file inside a sticky /tmp trips fs.protected_regular, which
    returns EACCES even for root (observed: running the whole tool under sudo made it
    refuse every device command with exit 75).  Opening an existing file needs no O_CREAT.
    """
    try:
        return os.open(LOCK_PATH, os.O_RDWR | os.O_APPEND)
    except FileNotFoundError:
        return os.open(LOCK_PATH, os.O_RDWR | os.O_APPEND | os.O_CREAT, 0o666)


def _probe():
    """True when nobody holds the lock (we take and drop it)."""
    if not os.path.exists(LOCK_PATH):
        return True
    with os.fdopen(_open_lock(), "a+", encoding="utf-8") as fh:
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            return False
        fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--purpose", default="")
    ap.add_argument("--wait", type=float, default=0.0, help="seconds to wait; 0 = fail fast")
    ap.add_argument("--status", action="store_true")
    args, rest = ap.parse_known_args()

    if args.status:
        free = _probe()
        print("lock: %s" % LOCK_PATH)
        print("state: %s" % ("free" if free else "HELD"))
        holder = _read_holder()
        if holder:
            print("holder: %s" % holder)
        return 0

    cmd = rest[1:] if rest and rest[0] == "--" else rest
    if not cmd:
        print("nothing to run: pass -- <command>", file=sys.stderr)
        return 64

    try:
        fh = os.fdopen(_open_lock(), "a+", encoding="utf-8")
    except PermissionError:
        print("cannot open %s; refusing to run without the device lock" % LOCK_PATH, file=sys.stderr)
        return BUSY
    deadline = None if args.wait <= 0 else datetime.datetime.now() + datetime.timedelta(seconds=args.wait)
    while True:
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            break
        except OSError:
            if deadline is None or datetime.datetime.now() >= deadline:
                print("device lock busy; holder: %s" % (_read_holder() or "unknown"), file=sys.stderr)
                return BUSY
            import time
            time.sleep(2.0)

    stamp = datetime.datetime.now().isoformat(timespec="seconds")
    fh.seek(0)
    fh.truncate()
    fh.write("pid=%d purpose=%s at=%s\n" % (os.getpid(), args.purpose or "-", stamp))
    fh.flush()
    try:
        rc = subprocess.call(cmd)
    finally:
        fh.seek(0)
        fh.truncate()
        fh.flush()
        fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        fh.close()
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
