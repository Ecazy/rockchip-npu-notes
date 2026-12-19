<!-- claims-header -->

# R2 erratum — steady-1 tracer failure and v2 fixes (append-only; R2.md/protocol_steady.json untouched)

`steady-1` failed before any recorded run because `scripts/gdb_capture.py` (v1) had three defects:
1. it called gdb `call mprotect` with `scheduler-locking step` (not `on`), so another proxy thread
   accessed a newly protected BAR0 page while gdb was in the next mprotect call;
2. setup was outside the `try/finally` that restores page protections, so gdb detached leaving a
   page protected and proxy child 1928 died;
3. `capture_runner.py` did not attempt emergency restore when gdb was not ready.

Additional v1 issue: the chroot tracefs mount was read-only/missing, so bpftrace detached with
`/sys/kernel/tracing/kprobe_events: No such file or directory` and warned about probe resolution.

## v2 changes (files in `scripts_v2/`, protocol in `protocol_cold.json`)

- `gdb_capture.py` v2: entire setup+loop inside `try/finally`; `scheduler-locking on` for every
  `mprotect` / single-step; restore all pages and write `gdb_cleanup.json` on every exit path;
  dynamic BAR0 discovery for cold start at `mmap@plt` return addresses `0x41edaa` and `0x4211fa`
  (with `scheduler-locking on` while protecting); writes `gdb_bar_state.json` when pages are protected.
- `capture_runner.py` v2: cold mode skips pre-health (first client must be the recorded run), verifies
  no pre-existing pcie mapping, records cold sanity, runs post-health only after tracer cleanup; steady
  mode keeps pre-health; emergency restore uses known pages even if gdb was not ready.
- `container_entry.sh` v2: mounts a fresh rw tracefs inside the chroot before bpftrace starts.
