"""Client for the long-lived, multi-slot rknn3 service / daemon (tools/rknn3_service.cpp).

One process; one rknn3_init per distinct model ("slot"), reused for every task
that needs it.  Measured: LOAD (init+load+model_init+bind) ~0.84 s once per
slot; a task on an already-loaded slot ~5 ms wall, ~0.5-1 ms device.  The
one-shot runner paid 877 ms per submission, 820 ms of it rknn3_init (C-316).

Two constructors:

  Service()            one private service process on stdin/stdout -- unchanged behaviour,
                       kept forever because the archived smoke scripts use it that way
                       (results/2026-12-03-layer/svc_smoke.py).
  Service.connect()    the resident daemon over AF_UNIX (tools/rknn3_daemon.py spawns it
                       on demand); slots survive between experiments in one process.

Slot identity is the CONTENT key sha256(model.rknn)[:16] + sha256(model.weight)[:16] +
hex(core_mask), computed here and confirmed by the daemon (it answers KEY_MISMATCH if the
two disagree).  A path is never a slot name: a resident process that keyed on paths would
silently hand back the previous context after a model is rebuilt in place (DESIGN.md D3).

Health is not part of this path: it is a diagnostic, run when the execution path
changes or when a task reports an anomaly.  Task-level checks stay here: API
return (inside the service), tensor count, output shape and finiteness.

The numerical path is unchanged: callers pass input file paths, outputs land in
<outdir>/<tag>-output-<i>.bin and are read back as fp16 (DESIGN.md D2).

RESIDENCY POLICY (P3, 2026-12-05) -- OFF by default, opt in per run:

  RKNN3_PHASE_RESIDENCY=1     phase-scoped residency is enabled
  RKNN3_RESIDENCY_CAP=<n>     also cap resident slots at n (0/absent = no cap)

With it on, `Service.phase(name, keep=[...])` is the unit of residency: a submission may
only run while its slot is resident, so a phase loads exactly the containers it uses, and
on exit every slot it loaded is UNLOADed except the ones listed in `keep` (the ones a
later phase still needs).  Why: the whole layer needs 21 distinct (model, weight) pairs and
each pair costs one ~0.84 s load -- but only 9 of them are ever needed at the same instant,
and holding all 21 resident is what exhausted system memory in C-399.  Loads are unchanged
(21), peak residency 21 -> 9, i.e. ~18.96 MB -> ~8.1 MB.  Pair it with the daemon's
`--destroy-gap-ms 0`: the service sleeps `--destroy-gap-ms` (default 40 ms) after EVERY
destroy_mem, so one UNLOAD of a 3-tensor slot otherwise costs ~165 ms instead of ~5 ms.
Phase bookkeeping (loads / reuses / resident peak, per phase) lands in
`Service.phase_stats` and `Service.residency_snapshot()`; on the default path nothing
changes and `phase()` is a no-op scope.
"""
import contextlib
import hashlib
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

PROTOCOL_VERSION = '1'
DEFAULT_BINARY = os.environ.get('RKNN3_SERVICE_BIN', '/tmp/rknn3_service')
CONNECT_TIMEOUT_S = float(os.environ.get('RKNN3_CONNECT_TIMEOUT', '60'))
SOCKET_TIMEOUT_S = float(os.environ.get('RKNN3_SOCKET_TIMEOUT', '300'))


class ServiceError(RuntimeError):
    # A reply that was not OK.  code = first token after ERR, when present.
    def __init__(self, line, code=None):
        super().__init__('service error: ' + line)
        self.line = line
        self.code = code


def default_socket_path():
    return os.environ.get('RKNN3_DAEMON_SOCK') or os.path.join(
        os.environ.get('XDG_RUNTIME_DIR') or '/tmp', 'rknn3-daemon.sock')


def sha16(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 16), b''):
            h.update(chunk)
    return h.hexdigest()[:16]


def content_key(model, weight, core_mask):
    # The daemon's slot key, computed independently (it echoes it back to confirm).
    return sha16(model) + sha16(weight) + format(int(str(core_mask), 0), 'x')


def residency_from_env():
    """The opt-in residency policy: {'enabled': bool, 'cap': int}.  Default OFF."""
    raw = os.environ.get('RKNN3_PHASE_RESIDENCY', '0').strip().lower()
    cap = os.environ.get('RKNN3_RESIDENCY_CAP', '0').strip() or '0'
    return {'enabled': raw not in ('', '0', 'false', 'no', 'off'), 'cap': int(cap)}


class Service:
    def __init__(self, binary=DEFAULT_BINARY, core_mask='0x1', free_after_run=False,
                 destroy_on_quit=True):
        self._transport = 'stdio'
        # OPERATING RULE (2026-12-05): a SMALL session (1-2 containers) must destroy its contexts
        # on QUIT; only a big session (the whole layer, 21 contexts) leaves them to the runtime.
        # Reason: the service's default is now --no-destroy-on-quit, and every measurement probe
        # that abandoned its 1-2 contexts seemed to leave the device degraded -- by the end a
        # session degraded after a SINGLE submission (28 349 us, README 50 / C-325).  Destroying
        # at K<=2 was device-proven safe (QUIT exit 0, 0.16 s), so destroy_on_quit=True is the
        # default here and the layer passes destroy_on_quit=False explicitly.
        argv = [binary, '--stdio', '--core-mask', str(core_mask)]
        if free_after_run:
            argv.append('--free-after-run')
        if destroy_on_quit:
            argv.append('--destroy-on-quit')
        self.free_after_run = bool(free_after_run)
        self.destroy_on_quit = bool(destroy_on_quit)
        self.proc = subprocess.Popen(argv, stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, text=True, bufsize=1)
        self.banner = self.proc.stdout.readline().strip()
        self._init_state(core_mask)

    # ---------------------------------------------------------------- construction
    @classmethod
    def connect(cls, core_mask='0x1', sock=None, autostart=True, binary=None,
                timeout=CONNECT_TIMEOUT_S):
        # Attach to the resident daemon, starting it (and its binary/containers) if needed.
        obj = cls.__new__(cls)
        obj._transport = 'socket'
        obj.sock_path = sock or default_socket_path()
        obj.binary = binary or DEFAULT_BINARY
        obj._init_state(core_mask)
        obj._connect(autostart, timeout)
        return obj

    def _init_state(self, core_mask):
        self.core_mask = str(core_mask)
        self.slots = {}
        self.loaded = set()
        self.loads = 0
        self.tasks = 0
        self.last_elapsed_us = 0
        self.last_total_us = 0
        self.last_out_mtime = 0.0
        self.last_out_bytes = 0
        self._key_memo = {}
        self._fh = None
        self.sock = None
        policy = residency_from_env()
        self.residency_enabled = policy['enabled']
        self.residency_cap = policy['cap']
        self.evictions = 0
        self.peak_resident = 0
        self.unloads = 0
        self.phase_stats = []
        self._key_to_dir = {}
        self._last_use = {}
        self._use_counter = 0
        self._phase = None

    def _connect(self, autostart, timeout):
        started = False
        deadline = None
        while True:
            try:
                self._open_socket()
                break
            except OSError as exc:
                if not autostart:
                    raise
                if not started:
                    self._spawn_daemon()
                    started = True
                    deadline = time.time() + timeout
                if deadline is not None and time.time() > deadline:
                    raise RuntimeError('daemon did not come up on %s: %s' % (self.sock_path, exc))
                time.sleep(0.05)
        rep = self._send('HELLO\t%s\t0' % PROTOCOL_VERSION)
        self.banner = ' '.join(rep)

    def _open_socket(self):
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(SOCKET_TIMEOUT_S)
        try:
            sock.connect(self.sock_path)
        except OSError:
            sock.close()
            raise
        self.sock = sock
        self._fh = sock.makefile('rwb')

    def _spawn_daemon(self):
        tools_dir = os.path.dirname(os.path.abspath(__file__))
        if tools_dir not in sys.path:
            sys.path.insert(0, tools_dir)
        import rknn3_daemon
        rknn3_daemon.ensure_daemon(binary=self.binary, sock=self.sock_path,
                                   core_mask=self.core_mask)

    # ---------------------------------------------------------------- transport
    def _write(self, text):
        if self._transport == 'stdio':
            self.proc.stdin.write(text)
            self.proc.stdin.flush()
        else:
            if self._fh is None:
                raise OSError('not connected to the daemon')
            self._fh.write(text.encode())
            self._fh.flush()

    def _readline(self):
        if self._transport == 'stdio':
            line = self.proc.stdout.readline()
        else:
            line = self._fh.readline().decode()
        if not line:
            raise RuntimeError('service closed the connection')
        return line.strip()

    def _reconnect(self):
        # The peer is gone (daemon stopped/restarted).  All its slots died with it.
        try:
            if self._fh is not None:
                self._fh.close()
            if self.sock is not None:
                self.sock.close()
        except OSError:
            pass
        self._fh = None
        self.sock = None
        self.loaded.clear()
        self._key_to_dir.clear()
        self._last_use.clear()
        self._open_socket()
        self._send('HELLO\t%s\t0' % PROTOCOL_VERSION, retry=False)

    def _send(self, cmd, retry=True):
        try:
            self._write(cmd + '\n')
        except OSError:
            # A broken pipe at write time means the daemon is dead, so the command was not
            # executed: reconnecting and re-sending once is safe.  A lost reply (timeout on
            # read) is NOT retried -- the task may be running and the caller must decide.
            if self._transport == 'socket' and retry:
                self._reconnect()
                return self._send(cmd, retry=False)
            raise
        line = self._readline()
        if not line.startswith('OK'):
            parts = line.split()
            code = parts[1] if len(parts) > 1 else None
            raise ServiceError(line, code)
        return line.split()

    # ---------------------------------------------------------------- slots
    def _key(self, model, weight):
        model, weight = Path(model), Path(weight)
        stamp = (model.stat().st_mtime_ns, model.stat().st_size,
                 weight.stat().st_mtime_ns, weight.stat().st_size)
        memo = self._key_memo.get((str(model), str(weight)))
        if memo is not None and memo[0] == stamp:
            return memo[1]
        key = content_key(model, weight, self.core_mask)
        self._key_memo[(str(model), str(weight))] = (stamp, key)
        return key

    def slot_key(self, model_dir):
        """The content key a model directory maps to -- computed, never loaded."""
        d = Path(model_dir)
        return self._key(d / 'model.rknn', d / 'model.weight')

    def _slot(self, model_dir):
        d = Path(model_dir)
        key = self._key(d / 'model.rknn', d / 'model.weight')
        if key not in self.loaded:
            rep = self._send('LOAD\t%s\t%s\t%s' % (d / 'model.rknn', d / 'model.weight', key))
            echo = rep[-2] if len(rep) > 1 else key
            if echo != key:
                raise RuntimeError('daemon slot key %s != client key %s' % (echo, key))
            if rep[-1] != 'cached':
                self.loads += 1
            self.loaded.add(key)
            self.slots[str(d)] = key
            self._key_to_dir[key] = str(d)
        self._touch(key)
        self._enforce_cap(keep=key)
        return key

    # ---------------------------------------------------------------- residency
    def _touch(self, key):
        self._use_counter += 1
        self._last_use[key] = self._use_counter
        self.peak_resident = max(self.peak_resident, len(self.loaded))
        if self._phase is not None:
            self._phase['peak'] = max(self._phase['peak'], len(self.loaded))

    def _enforce_cap(self, keep=None):
        """Evict least-recently-used slots until `residency_cap` holds.  No-op when off."""
        if not self.residency_enabled or self.residency_cap <= 0:
            return
        protected = set(self._phase['_keep']) if self._phase is not None else set()
        if keep:
            protected.add(keep)
        while len(self.loaded) > self.residency_cap:
            victims = sorted((k for k in self.loaded if k not in protected),
                             key=lambda k: self._last_use.get(k, 0))
            if not victims:
                break                    # every resident slot is protected for this phase
            self.evictions += 1
            self.unload(victims[0])

    def _keep_keys(self, dirs):
        """Content keys of the directories a later phase still needs.

        Resolved through `slot_key` rather than `self.slots` because a keep list is
        declared BEFORE the phase loads anything: a lookup in the loaded-slot map would
        come back empty and protect nothing.
        """
        keys = set()
        for d in dirs or ():
            try:
                keys.add(self.slot_key(d))
            except OSError:
                k = self.slots.get(str(d))
                if k is not None:
                    keys.add(k)
        return keys

    @contextlib.contextmanager
    def phase(self, name, keep=()):
        """Residency scope for one stage/head -- inert unless RKNN3_PHASE_RESIDENCY=1.

        `keep` lists the model directories a LATER phase still needs; their slots stay
        resident across the exit, everything else this phase loaded is UNLOADed.  Yields the
        phase record (loads / reuses / unloaded / peak); the record is closed on exit and
        appended to `phase_stats` either way, so an aborted stage still reports.
        """
        rec = {'name': name, 'loads': 0, 'tasks': 0, 'reuses': 0, 'unloaded': [],
               'resident_after': 0, 'peak': len(self.loaded),
               '_keep_dirs': tuple(keep or ()), '_keep': self._keep_keys(keep)}
        outer = self._phase
        self._phase = rec
        loads0, tasks0 = self.loads, self.tasks
        try:
            yield rec
        finally:
            rec['loads'] = self.loads - loads0
            rec['tasks'] = self.tasks - tasks0
            rec['reuses'] = rec['tasks'] - rec['loads']
            self._phase = outer
            rec['_keep'] = self._keep_keys(rec['_keep_dirs'])
            if self.residency_enabled:
                for k in [k for k in self.loaded if k not in rec['_keep']]:
                    try:
                        self.unload(k)
                        rec['unloaded'].append(k)
                    except (ServiceError, OSError):
                        # An unload that the daemon refuses/quarantines must not mask the
                        # stage result: the slot stays, the record says it was not dropped.
                        pass
            rec['resident_after'] = len(self.loaded)
            self.phase_stats.append(rec)

    def residency_snapshot(self):
        """What the residency policy did: resident slots, load/unload/evict counts, phases."""
        return {'enabled': self.residency_enabled,
                'cap': self.residency_cap,
                'resident': len(self.loaded),
                'peak_resident': self.peak_resident,
                'loads': self.loads,
                'unloads': self.unloads,
                'evictions': self.evictions,
                'tasks': self.tasks,
                'hit_rate': (1.0 - self.loads / self.tasks) if self.tasks else 0.0,
                'phases': [dict((k, v) for k, v in p.items() if not k.startswith('_'))
                           for p in self.phase_stats]}

    @staticmethod
    def _run_cmd(key, tag, outdir, inputs, const_inputs=None, src_inputs=None,
                 readback=True):
        line = 'RUN\t%s\t%s\t%s\t%s' % (key, tag, outdir, '#'.join(str(p) for p in inputs))
        if const_inputs:
            # Host-declared constant inputs (P1-3): the service skips read+copy+sync while the
            # file's (size, mtime) is unchanged, so there is no content hashing to pay for.
            line += '\tCONST=' + ','.join(str(int(i)) for i in const_inputs)
        if src_inputs:
            # Device-resident inputs (P4, default off): input i is taken from the DEVICE buffer of
            # <slot>'s output <out>, so that input's path is ignored and no host read, copy or
            # TO_DEVICE sync happens for it.  CONST stays first so a pre-P4 daemon still sees it.
            line += '\tSRC=' + ','.join('%d:%s#%d' % (int(i), src_inputs[i][0], int(src_inputs[i][1]))
                                         for i in sorted(src_inputs))
        if not readback:
            # P1: the caller consumes this output straight from the device (a downstream SRC=), so
            # the FROM_DEVICE sync and the file write are pure waste.  Opt-in; no output file.
            line += '\tNORD=1'
        return line

    def _src_fields(self, src_inputs):
        """{in_idx: (producer, out_idx)} -> the same, with a known model dir replaced by its key.

        `producer` may be a slot key or a model directory this client has LOADed.  Anything else
        is passed through unchanged: the daemon also resolves the path it was LOADed with, so
        guessing here could only turn a clear daemon-side ERR into a wrong binding.
        """
        if not src_inputs:
            return None
        return dict((int(i), (self.slots.get(str(v[0])) or str(v[0]), int(v[1])))
                    for i, v in sorted(src_inputs.items()))

    # ---------------------------------------------------------------- task path
    def run(self, tag, model_dir, inputs, outdir, oc, const_inputs=None, src_inputs=None,
            readback=True):
        # Staleness guard (2026-12-05 audit): both this client and the thin driver used to read
        # <outdir>/<tag>-output-0.bin without checking that THIS run wrote it, so a tag reused
        # across runs could silently return an older file.  Remove it first and require the
        # result to be fresh and the right size.
        stale = Path(outdir) / (tag + '-output-0.bin')
        t0 = time.time()
        try:
            if stale.exists():
                stale.unlink()
        except OSError:
            pass
        src = self._src_fields(src_inputs)
        key = self._slot(model_dir)
        try:
            rep = self._run_with_quarantine_retry(key, model_dir, tag, outdir, inputs, const_inputs,
                                                 src, readback)
        except ServiceError as exc:
            if exc.code != 'UNKNOWN_SLOT':
                raise
            # The daemon was restarted (its slots are gone): re-send LOAD, then the task once
            # (DESIGN.md D5; the idempotent OK cached semantics are kept).
            self.loaded.discard(key)
            key = self._slot(model_dir)
            rep = self._send(self._run_cmd(key, tag, outdir, inputs, const_inputs, src, readback))
        self.tasks += 1
        self.last_elapsed_us = int(rep[2]) if len(rep) > 2 else 0
        self.last_total_us = int(rep[3]) if len(rep) > 3 else 0
        if not readback:
            # Nothing was synced back by design; the caller must not touch an output file.
            self.last_out_mtime = 0.0
            self.last_out_bytes = 0
            return None
        p = Path(outdir) / (tag + '-output-0.bin')
        if not p.exists():
            raise RuntimeError('run %s: no output file written (%s)' % (tag, p))
        st = p.stat()
        if st.st_mtime < t0 - 1.0:
            raise RuntimeError('run %s: output file is STALE (mtime %.3f < run start %.3f)'
                               % (tag, st.st_mtime, t0))
        if st.st_size < oc * 280 * 2:
            raise RuntimeError('run %s: output file short (%d < %d)'
                               % (tag, st.st_size, oc * 280 * 2))
        self.last_out_mtime = st.st_mtime
        self.last_out_bytes = st.st_size
        return np.frombuffer(p.read_bytes()[:oc * 280 * 2], '<f2').astype(np.float32).reshape(oc, 280)

    def _run_with_quarantine_retry(self, key, model_dir, tag, outdir, inputs, const_inputs=None,
                                   src_inputs=None, readback=True):
        """RUN, and if the slot is QUARANTINED clear it and retry exactly once.

        A quarantined slot answers every later RUN with the uninformative "run failed with code
        -1" (README 63), which cost a whole round of misdiagnosis: the container was fine.  The
        retry is safe -- UNLOAD is idempotent and a fresh LOAD follows -- and if the second
        attempt fails too we raise with QUARANTINED spelled out.
        """
        try:
            return self._send(self._run_cmd(key, tag, outdir, inputs, const_inputs, src_inputs,
                                            readback))
        except ServiceError as exc:
            # C-430 F4: only THIS slot's quarantine is retryable.  'SRC_PRODUCER_QUARANTINED'
            # is the producer's problem; retrying here would UNLOAD+LOAD a healthy consumer.
            if exc.code.startswith('SRC_') or 'QUARANTINED' not in str(exc):
                raise
            self.unload(key)
            self.loaded.discard(key)
            self.slots.pop(key, None)
            # ... and LOAD again: after UNLOAD the slot is gone from the daemon, so the retry needs
            # the explicit LOAD that the comment always promised (a bare re-RUN would answer
            # ERR UNKNOWN_SLOT and be retried forever).  _slot() re-sends LOAD because the key was
            # dropped from both caches above; a LOAD failure propagates to the caller.
            key2 = self._slot(model_dir)
            try:
                # SRC survives the retry: it is resolved by slot KEY on the daemon, and a stale
                # producer key answers ERR SRC_UNKNOWN_SLOT instead of binding something wrong.
                # CONST deliberately does not (a fresh LOAD re-creates the buffers, and the dedup
                # signature is keyed by their addresses -- a reused address would skip a copy).
                return self._send(self._run_cmd(key2, tag, outdir, inputs, None, src_inputs,
                                                readback))
            except ServiceError as exc2:
                raise ServiceError('%s (slot QUARANTINED; UNLOAD+retry also failed: %s)'
                                   % (exc2, exc2.code), exc2.code)

    def unload(self, slot):
        """Destroy one slot's memory and context now (idempotent for an absent slot).

        `slot` is a slot KEY or a model directory; both are accepted because the residency
        policy works in keys while callers know paths.  Every alias of the key is dropped
        from the client bookkeeping so the next `_slot()` re-sends LOAD instead of guessing
        that a destroyed slot is still resident.
        """
        rep = self._send('UNLOAD\t%s' % slot)
        key = self.slots.get(str(slot)) or str(slot)
        for path in [k for k, v in self.slots.items() if v == key]:
            self.slots.pop(path, None)
        self._key_to_dir.pop(key, None)
        self._last_use.pop(key, None)
        self.loaded.discard(key)
        self.unloads += 1
        return rep

    def status(self):
        rep = self._send('STATUS')
        return dict(kv.split('=', 1) for kv in rep[1:] if '=' in kv)

    def quiesce(self):
        return self._send('QUIESCE')

    def close(self):
        if self._transport == 'socket' and self.sock is None:
            return                      # already closed / never connected
        try:
            # A resident daemon is shared: leaving must not stop it.  QUIT stays the explicit
            # operator stop (tools/rknn3_daemon.py --stop) and the legacy stdio terminator.
            self._send('DETACH' if self._transport == 'socket' else 'QUIT')
        finally:
            if self._transport == 'stdio':
                self.proc.wait(timeout=60)
            else:
                try:
                    if self._fh is not None:
                        self._fh.close()
                finally:
                    if self.sock is not None:
                        self.sock.close()
                    self._fh = None
                    self.sock = None
