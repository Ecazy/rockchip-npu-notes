<!-- claims-header -->

# WO-3 R steady-1 attempt — STOPPED: device became unavailable after tracer setup failure

**Result: health/oracle stop condition triggered. No recorded model_test run occurred.**
The vendor proxy child `rknn3_transfer_proxy_e8b2b4e1` (pid 1928) died during tracer setup; the
subsequent management health check returned rc=255 with `ERROR_NO_DEVICE` and no baseline checksum.
All device work is stopped pending a whole-machine power cycle by the user.

## Timeline

1. Lock acquired (`pid=55922 purpose=WO-3 R steady-1 at=2026-12-15T11:04:26`), device node present.
2. Untraced health pre PASS: checksum `0x15ad8318e64ce586`, exit 0 (`health-pre.log`).
3. `bpftrace` attached 13 probes and `gdb` attached to proxy 1928. During gdb Python setup, after the
   first BAR0 page was set `PROT_NONE`, another proxy thread (`recv process`) accessed a protected page
   while gdb was still executing the next `call mprotect`; gdb aborted the call with
   `The program received a signal in another thread while making a function call from GDB`.
4. The gdb Python setup loop was outside its `try/finally`, so the page protection was not restored;
   gdb detached leaving the mapping protected. Proxy child 1928 subsequently exited (parent 1785
   remains under systemd; no per-device proxy child remains).
5. `capture_runner.py` saw gdb not ready and returned before any recorded `rknn3_model_test` call.
   Its post-check was not performed because of the early return.
6. Management health check after the abort (under the device lock, purpose
   `WO-3 R health after tracer abort`) returned rc=255, `server connect fail! ret = -4(ERROR_NO_DEVICE)`,
   no baseline checksum. Log: `health-after-tracer-abort.log`.

## Root cause (tool, not a protocol decision)

- `scripts/gdb_capture.py` called `mprotect` through gdb while other proxy threads could run
  (`set scheduler-locking step` does not stop them during a gdb function call), and the setup section
  was outside the `try/finally` that restores protections.
- `scripts/trace_kernel.bt` attached, but inside the chroot `/sys/kernel/tracing/kprobe_events` was not
  visible to bpftrace at detach (`No such file or directory`); this did not cause the proxy death but
  must be fixed (bind/require tracefs inside the root namespace).
- bpftrace warnings said `pcie_rkep_open/release/mmap/ioctl` and `rk_pcie_local_dma_*` were "not
  traceable" in this chroot, although ioctl events were still observed; probe resolution must be
  verified before retry.

## Current state

- No bpftrace/gdb/model_test process is running; device lock is free.
- systemd `rknn3.service` is active with parent pid 1785 only; no per-device proxy child.
- The vendor runtime cannot connect (`ERROR_NO_DEVICE`); device health is unverified/unavailable.
- No firmware/driver/container changes were made. S0/S2 evidence and C-1836–C-1840 are untouched.

## Required recovery / next action

- **User must power off and power on the whole machine** (host + RK1828 card) to restore a clean
  device/proxy state. Do not start another device/tracer attempt before that; no further device calls
  were made after the failed health check.
- Before a retry, fix the tracer:
  * wrap setup in try/finally and restore all BAR0 pages on every exception;
  * use `set scheduler-locking on` around every `mprotect` call (and ideally stop/avoid concurrent proxy
    threads during setup), or abandon page trapping if it cannot be made crash-safe;
  * make tracefs writable/visible inside the chroot (or run bpftrace outside chroot) and confirm probe
    attach/detach with zero warnings;
  * add an independent watchdog/cleanup path that restores protections if the gdb controller dies.
