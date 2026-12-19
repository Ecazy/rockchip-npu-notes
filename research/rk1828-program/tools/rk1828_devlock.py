"""Serialise device access with the repository device lock.

The repository already keeps `<repo>/.rk1828-device.lock` (`tools/rknn3_daemon.py`,
`tools/rk1828_dual_host_runner.py`).  The internal-memory probes initially called the
device WITHOUT taking it, so a second session could interleave device calls -- that is
how the 2026-12-08 wedge happened.  Every probe now runs inside this lock.
"""
import contextlib
import errno
import fcntl
import os
import pathlib
import time

ROOT = pathlib.Path(__file__).resolve().parents[3]
LOCK_PATH = ROOT / '.rk1828-device.lock'


@contextlib.contextmanager
def device_lock(timeout_s: float = 600.0, poll_s: float = 0.25):
    """Exclusive, non-blocking-with-deadline device lock (raises SystemExit on timeout)."""
    LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    fh = open(LOCK_PATH, 'a+')
    deadline = time.time() + timeout_s
    try:
        while True:
            try:
                fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError as exc:
                if exc.errno not in (errno.EAGAIN, errno.EACCES):
                    raise
                if time.time() > deadline:
                    raise SystemExit('device lock busy after %.0fs (%s); refusing to touch the '
                                     'device' % (timeout_s, LOCK_PATH))
                time.sleep(poll_s)
        yield LOCK_PATH
    finally:
        try:
            fcntl.flock(fh, fcntl.LOCK_UN)
        finally:
            fh.close()
