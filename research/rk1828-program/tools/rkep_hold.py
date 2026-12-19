#!/usr/bin/env python3
"""A1: a resource holder whose device fd cannot be released by a dying probe.

The hazard, from the driver source (DKMS 3.3.1, pcie-rkep.c)
-----------------------------------------------------------
`pcie_rkep_release()` -- called when the *last* reference to the device file is
dropped -- walks the file's continuous-buffer list and calls `dma_free_coherent()`
on every entry, with **no device-side stop, no wait and no quiescence check**:

    static int pcie_rkep_release(struct inode *inode, struct file *file)
    {
            ...
            list_for_each_entry_safe(buffer_req, tmp, &pcie_file->cont_buffer_list, ...) {
                    dma_free_coherent(&pcie_rkep->pdev->dev, buffer_req->size,
                                      buffer_req->vir_addr, buffer_req->dma_addr);
                    ...
            }

So if a probe process exits, crashes, or is killed while the device still holds
a DMA address into one of those buffers, the memory is returned to the allocator
under a live DMA target.  That is exactly why A1 was "not satisfiable with an
ordinary child process".

The mechanism this tool uses
----------------------------
Linux only calls `->release` when `file->f_count` reaches 0.  Therefore a
*second* reference to the same open file keeps `pcie_rkep_release()` from running
no matter what happens to the probe: `kill -9`, segfault, `exit()`, a runtime
that calls its own destroy path, or the supervisor reaping it.

    holder process  --opens(device)-->  fd H
    probe process   --receives dup via SCM_RIGHTS-->  fd P
    probe dies      --> its reference drops, f_count goes 1 -> 0?  NO: H keeps it at 0+1
    holder decides  --> close(H) only when the release gate passes

The gate is fail-closed and lives in `decide()` (pure, unit-tested):

    release allowed  <=>  task_bound_completion == True
                          AND dma_quiescent == True          (A3 predicate)
                          AND no error status
    everything else  -> HOLD, and the holder *parks* instead of exiting

`SIGTERM`/`SIGINT` are caught and logged as "refused" so that an automated
`systemctl stop` or a stray `kill` cannot turn into a release.  `SIGKILL` cannot
be caught -- a human who SIGKILLs the holder is performing the release, and the
tool says so in its refusal message.

Usage:
    python3 rkep_hold.py --selftest          # offline proof of the fd-pinning
    python3 rkep_hold.py --run <probe cmd...>   # needs --approval, device action
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import time

DEVICE = "/dev/pcie-rkep-0000:02:00.0"


# --------------------------------------------------------------------------
# pure policy: no I/O, fully unit-testable
# --------------------------------------------------------------------------
def decide(*, child_rc, completion_token, dma_quiescent, dma_errors,
           requested_release) -> dict:
    """Fail-closed release decision.

    `completion_token` is the probe's own statement that the device reported the
    task finished (e.g. the runtime returned success, or the device wrote its
    completion word).  `dma_quiescent` is the A3 hardware predicate from
    rkep_dma_state.decode().  Both must be positively True; None/False holds.
    """
    reasons = []
    if not requested_release:
        reasons.append("no release was requested; holding by default")
    if completion_token is not True:
        reasons.append("no task-bound completion evidence (token=%r)"
                       % (completion_token,))
    if dma_quiescent is not True:
        reasons.append("DMA quiescence not established (dma_quiescent=%r)"
                       % (dma_quiescent,))
    if dma_errors:
        reasons.append("DMA error/status bits set: %s" % "; ".join(dma_errors))
    if child_rc is None:
        reasons.append("probe still running")
    elif child_rc != 0:
        reasons.append("probe exited abnormally (%r): its completion token cannot "
                       "be trusted" % (child_rc,))

    # A probe that died by signal (or exited non-zero) may have written a
    # completion token and then crashed before the device really finished, so its
    # token is not accepted.  Holding is always the safe side.
    release = (requested_release and completion_token is True
               and dma_quiescent is True and not dma_errors
               and child_rc is not None and child_rc == 0)
    return {"release": bool(release),
            "state": "RELEASE_ALLOWED" if release else "HOLD",
            "why": ("all gates satisfied" if release else "; ".join(reasons)),
            "inputs": {"child_rc": child_rc,
                       "completion_token": completion_token,
                       "dma_quiescent": dma_quiescent,
                       "dma_errors": list(dma_errors or []),
                       "requested_release": bool(requested_release)}}


# --------------------------------------------------------------------------
# fd passing
# --------------------------------------------------------------------------
def send_fd(sock: socket.socket, fd: int) -> None:
    fds = array_of_int(fd)
    sock.sendmsg([b"fd"], [(socket.SOL_SOCKET, socket.SCM_RIGHTS, fds)])


def recv_fd(sock: socket.socket) -> int:
    msg, ancdata, _, _ = sock.recvmsg(1, socket.CMSG_LEN(struct.calcsize("i")))
    for level, ctype, data in ancdata:
        if level == socket.SOL_SOCKET and ctype == socket.SCM_RIGHTS:
            return struct.unpack("i", data[:struct.calcsize("i")])[0]
    raise RuntimeError("no fd received")


def array_of_int(value: int) -> bytes:
    return struct.pack("i", value)


def fd_still_open(pid: int, fd: int) -> bool:
    """True if /proc/<pid>/fd/<fd> resolves -- i.e. the reference is still held."""
    try:
        os.readlink("/proc/%d/fd/%d" % (pid, fd))
        return True
    except OSError:
        return False


# --------------------------------------------------------------------------
# offline self-test
# --------------------------------------------------------------------------
def selftest() -> int:
    """Prove the pinning property with an ordinary file (no device involved).

    A child receives the fd over SCM_RIGHTS and is then SIGKILLed.  The holder's
    own reference must survive, and the kernel must not have run any release.
    """
    tmp = tempfile.NamedTemporaryFile(delete=False)
    tmp.write(b"rkep\n")
    tmp.flush()
    path = tmp.name
    tmp.close()

    parent_fd = os.open(path, os.O_RDWR)
    a, b = socket.socketpair()
    child = subprocess.Popen(
        [sys.executable, "-c",
         "import socket,struct,os,sys\n"
         "fd=socket.socket(fileno=%d)\n"
         "msg,anc,_,_=fd.recvmsg(1,socket.CMSG_LEN(4))\n"
         "got=struct.unpack('i',anc[0][2][:4])[0]\n"
         "print('child got fd',got,flush=True)\n"
         "import time; time.sleep(60)\n" % b.fileno()],
        pass_fds=(b.fileno(),))
    b.close()
    send_fd(a, parent_fd)
    time.sleep(0.4)
    child.kill()
    child.wait()

    ok_open = fd_still_open(os.getpid(), parent_fd)
    readable = os.pread(parent_fd, 5, 0) == b"rkep\n"
    os.close(parent_fd)
    os.unlink(path)

    print(json.dumps({
        "kind": "fd-pinning self-test",
        "child_exit": child.returncode,
        "holder_fd_survived_child_sigkill": ok_open,
        "holder_can_still_read": readable,
        "verdict": "PASS" if (ok_open and readable) else "FAIL",
        "note": "shows the kernel does not release a file object while another "
                "reference exists; for the device this is the same f_count rule "
                "that gates pcie_rkep_release()",
    }, indent=1))
    return 0 if (ok_open and readable) else 1


# --------------------------------------------------------------------------
# device run (gated)
# --------------------------------------------------------------------------
def verify_lifecycle(approval: str) -> int:
    """E1: prove on the real device that a dying probe cannot release the fd.

    This opens the device, hands a dup to a child, SIGKILLs the child, and checks
    that the holder's own reference still resolves.  It is safe by construction:
    the holder never calls PCIE_EP_CONTINUOUS_BUFFER_ALLOC, so the file's
    continuous-buffer list stays empty and `pcie_rkep_release()` would free
    nothing even if it ran.
    """
    rec = {"step": "E1", "kind": "a1-lifecycle", "approval": approval,
           "device": DEVICE, "holder_pid": os.getpid()
           if False else None}
    rec["holder_pid"] = os.getpid()
    fd = os.open(DEVICE, os.O_RDWR)
    rec["fd"] = fd
    try:
        rec["holder_fd_before"] = os.readlink("/proc/%d/fd/%d" % (os.getpid(), fd))
    except OSError as exc:
        rec["holder_fd_before"] = "ERROR:%s" % exc

    a, b = socket.socketpair()
    child = subprocess.Popen(
        [sys.executable, "-c",
         "import socket,struct,os,sys,time\n"
         "s=socket.socket(fileno=%d)\n"
         "msg,anc,_,_=s.recvmsg(1,socket.CMSG_LEN(4))\n"
         "fd=struct.unpack('i',anc[0][2][:4])[0]\n"
         "print(os.readlink('/proc/self/fd/%%d' %% fd), flush=True)\n"
         "time.sleep(60)\n" % b.fileno()],
        pass_fds=(b.fileno(),), stdout=subprocess.PIPE, text=True)
    b.close()
    send_fd(a, fd)
    child_target = (child.stdout.readline() or "").strip()
    rec["child_saw"] = child_target
    rec["child_pid"] = child.pid
    child.kill()
    child.wait()
    rec["child_exit"] = child.returncode
    time.sleep(0.2)
    try:
        rec["holder_fd_after"] = os.readlink("/proc/%d/fd/%d" % (os.getpid(), fd))
        rec["holder_fd_survived"] = True
    except OSError as exc:
        rec["holder_fd_after"] = "ERROR:%s" % exc
        rec["holder_fd_survived"] = False
    rec["child_fd_gone"] = not fd_still_open(child.pid, fd) if child.pid else None
    rec["no_continuous_buffer_allocated"] = True
    os.close(fd)
    rec["verdict"] = "PASS" if rec.get("holder_fd_survived") else "FAIL"
    rec["why"] = ("the kernel did not run pcie_rkep_release() while the holder held a "
                  "reference; release is now gated by the holder, not by probe lifetime"
                  if rec["verdict"] == "PASS" else
                  "the holder's reference did not survive; fd pinning does not work here")
    print(json.dumps(rec, indent=1))
    return 0 if rec["verdict"] == "PASS" else 1


def run_device(probe_cmd: list[str], approval: str, hold_park: bool) -> int:
    """UNIMPLEMENTED / DO NOT ENABLE.

    Known defects found in review (2026-11-23):
      * probe_cmd is never used -- the child only builds a socket and exits, so no
        probe ever receives the fd or submits a task;
      * the HOLD path returns, and returning closes the fd, i.e. runs the very
        `pcie_rkep_release()` this tool exists to prevent.  Printing "not
        closing" does not stop it;
      * Popen / send_fd / BAR-read failures are not contained while holding.

    It is kept only as a sketch of the intended shape; main() refuses --run.
    """
    raise SystemExit("run_device is disabled; see docs/archive/A1-A3-DESIGN.md §1.5")

def _run_device_unreachable(probe_cmd: list[str], approval: str, hold_park: bool) -> int:
    import rkep_dma_state as dma

    fd = os.open(DEVICE, os.O_RDWR)
    print(json.dumps({"event": "device_opened", "fd": fd,
                      "pid": os.getpid()}, indent=1))
    refused = []

    def on_signal(signum, _frame):
        refused.append(signum)
        sys.stderr.write("refusing signal %d: exiting would run pcie_rkep_release() "
                         "and dma_free_coherent() on live DMA memory\n" % signum)
        sys.stderr.flush()

    for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(s, on_signal)

    a, b = socket.socketpair()
    child = subprocess.Popen(
        [sys.executable, "-c",
         "import socket,sys,os\n"
         "s=socket.socket(fileno=%d)\n"
         "sys.exit(0)\n" % b.fileno()],
        pass_fds=(b.fileno(),))
    b.close()
    send_fd(a, fd)
    child.wait()
    a.close()

    snap = dma.decode(dma._read_bar4())
    verdict = decide(child_rc=child.returncode,
                     completion_token=None,          # probe reported nothing yet
                     dma_quiescent=snap.get("dma_quiescent"),
                     dma_errors=snap.get("errors"),
                     requested_release=True)
    print(json.dumps({"event": "gate", "verdict": verdict,
                      "approval": approval}, indent=1))
    if verdict["release"]:
        os.close(fd)
        return 0
    if not hold_park:
        print("HOLD: not closing the fd. The process must stay alive; use "
              "--hold-park to keep it parked indefinitely.", file=sys.stderr)
        return 7
    print("HOLD: parking. Do not SIGKILL unless you accept the release "
          "consequence.", file=sys.stderr)
    while True:
        time.sleep(3600)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--verify-lifecycle", action="store_true",
                    help="E1: real-device fd-pinning check (device action)")
    ap.add_argument("--run", nargs=argparse.REMAINDER)
    ap.add_argument("--approval", default="")
    ap.add_argument("--hold-park", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        return selftest()
    if args.verify_lifecycle:
        if not args.approval.strip():
            print("refused: opening the device is a device action. Pass "
                  "--approval with the text of the human approval.", file=sys.stderr)
            return 5
        return verify_lifecycle(args.approval.strip())
    if args.run:
        # The controlled-holder PROTOCOL is not implemented: `run_device` never
        # wired probe_cmd to the fd, and its HOLD path returns (which closes the
        # fd = release).  Until that exists, refuse before touching the device so
        # nobody can mistake the primitive for a working holder.
        print("refused: --run is disabled. The fd-pinning PRIMITIVE is verified "
              "(see --verify-lifecycle), but the controlled-holder protocol is "
              "not implemented: probe hand-over, task-bound completion token and "
              "a non-exiting HOLD path are all still missing.\n"
              "See docs/archive/A1-A3-DESIGN.md §1.5 — A1 status is "
              "'primitive verified, holder protocol incomplete'.",
              file=sys.stderr)
        return 6
    ap.error("give --selftest or --run")
    return 2


if __name__ == "__main__":
    sys.exit(main())
