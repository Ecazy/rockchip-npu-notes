#!/usr/bin/env python3
"""Device watchdog for the RK1828 (RKNN3 over PCIe): detect a wedged NPU, then recover.

Why this exists
---------------
A bad submission wedges the card, and until now the only recovery was "stop everything and ask
the user to power-cycle" (AGENTS.md, device discipline).  That rule stays the default for the
*device*, but it left the host with no way to tell "still working" from "gone", and no bounded
recovery when the wedge is host-side (a daemon whose command thread is stuck in one SDK call).

Detection needs no change to tools/rknn3_service.cpp.  The daemon handles one protocol line to
completion on a single thread (serve_socket -> pump_connection -> Daemon::handle), so a wedged
SDK call is exactly "HELLO/STATUS does not answer".  Four triggers, all observable from outside:

  stall             no STATUS reply within --probe-timeout (the command thread is inside a call)
  dead              socket refused / missing while the device lock is still held
  failed_latched    the daemon answered state=FAILED (its own per-task watchdog expired, or two
                    slots were quarantined); every further device call is refused
  watchdog_reported a RUN reply carried "ERR WATCHDOG" (the daemon's 2 s per-task deadline)

Recovery ladder (user decision, 2026-12-13): unprivileged restart -> HALT by default; the
hardware-reset rung exists only behind --unsafe-hw-reset (also 2026-12-13, after the drill).
Rung 1 costs no privilege and no device write: stop the daemon (QUIT, then SIGTERM/SIGKILL on the
pids that own the socket), take the device locks, run the frozen vendor health baseline.  Rung 2
is the only device write: one explicit reset command (default "rknn-smi reset -t hw -d 0"), then
the same health baseline again.  It is DISABLED by default because a real drill on this card
showed it is a one-way teardown, not a recovery path:
  * the driver declines it outright -- dmesg: "pcie-rkep 0000:02:00.0: reset controller not
    support" (PERST is a GPIO here, not a driver-controlled reset);
  * before declining, the vendor path already ran deinit: the per-device transfer proxy exited,
    the device-side firmware was gone, and rknn3_startup could not reload it
    ("Device boot state: 0xffffffff");
  * neither a service restart, nor unbind -> SBR -> bind, nor cutting the card's aux power alone
    restored it; only a full host/device power cycle did (results/2026-12-13-watchdog-reset/).
So the default ladder converts a hang into an actionable HALT instead of turning a recoverable
wedged NPU into a card that needs someone to power-cycle the machine.
Both rungs are fail-closed: a non-zero reset exit is not a reset, and only a matching health
checksum (0x15ad8318e64ce586) counts as recovery.  When the ladder cannot reach a healthy device
the watchdog records HALT and stops -- it never loops, and it never re-submits an experiment.

Budgets and privilege (both are user decisions, not defaults of convenience)
--------------------------------------------------------------------------
  * at most 1 hardware reset per recovery event, at most --max-resets over the watchdog's own
    lifetime, persisted in <state-dir>/state.json so a restarted watchdog does not replenish it.
    Only --clear-budget (an operator action after a confirmed-good device) zeroes it.
  * the default reset command runs only as root (euid 0): the sysfs PCI reset node and
    /dev/pcie-rkep-<bdf> are root-only, and this repo already recorded that the default rknn-smi
    reset path failed three times.  A non-root watchdog records HALT reason=no_privilege instead
    of pretending.  An explicit --reset-cmd is the operator's own privilege arrangement.

Device discipline this tool obeys
---------------------------------
  * both lock conventions are taken before any device write: /tmp/rk1828-device.lock (the
    experiment gate of specs/load-contract.md 11) and <repo>/.rk1828-device.lock (the daemon's
    device ownership).  A busy lock is a HALT, never a bypass: nothing here unlinks or steals a
    lock file, and a foreign holder is reported, not killed.
  * no firmware write, no register poke, no automatic retry of a failed run.
  * every attempt lands in <state-dir>/watchdog.jsonl, one JSON object per line.

Usage
-----
  tools/rk1828_watchdog.py --status                     one probe, JSON verdict (exit 0/3)
  tools/rk1828_watchdog.py --recover [--reason stall]    run the ladder once
  tools/rk1828_watchdog.py --supervise                  probe every --interval, recover on trigger
  tools/rk1828_watchdog.py --clear-budget               operator reset of the reset budget

Exit codes: 0 healthy or recovered, 3 not healthy (HALT / still hung), 2 usage (argparse).
"""
import argparse
import contextlib
import fcntl
import json
import os
import shlex
import signal
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parents[2]

PROTOCOL_VERSION = '1'
VENDOR_ORACLE = '0x15ad8318e64ce586'
DEFAULT_RESET_CMD = ['rknn-smi', 'reset', '-t', 'hw', '-d', '0']
EXPERIMENT_LOCK = Path(os.environ.get('RK1828_DEVICE_LOCK', '/tmp/rk1828-device.lock'))
DAEMON_LOCK = Path(os.environ.get('RK1828_DAEMON_DEVICE_LOCK', str(ROOT / '.rk1828-device.lock')))
STATE_DIR = Path(os.environ.get('RK1828_WATCHDOG_DIR', '/tmp/rk1828-watchdog'))

EXIT_OK, EXIT_HUNG = 0, 3


def _now():
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


class Evidence:
    """Append-only JSONL.  The echo mirrors the same line to stderr for an operator tailing it."""

    def __init__(self, state_dir, echo=True):
        self.path = Path(state_dir) / 'watchdog.jsonl'
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.echo = echo

    def write(self, event, **detail):
        rec = {'ts': _now(), 'event': event}
        rec.update(detail)
        line = json.dumps(rec, sort_keys=True)
        with open(self.path, 'a', encoding='utf-8') as fh:
            fh.write(line + '\n')
            fh.flush()
        if self.echo:
            print(line, file=sys.stderr)
        return rec


class LockBusy(RuntimeError):
    """Both lock conventions are advisory flocks; a busy one is a HALT, never a bypass."""

    def __init__(self, path, holder):
        super().__init__('device lock busy: %s (holder: %s)' % (path, holder or 'unknown'))
        self.path, self.holder = str(path), holder


def _holder_text(path):
    try:
        return Path(path).read_text(encoding='utf-8', errors='replace').strip()
    except OSError:
        return ''


@contextlib.contextmanager
def device_locks(paths=None, timeout=60.0, purpose='watchdog', poll=0.25):
    """Take every device lock or raise LockBusy.  Never unlinks, never steals.

    The first lock carries the holder body (pid/purpose/timestamp) exactly like
    tools/rk1828_device_lock.py, so an operator sees the watchdog by name.
    """
    paths = [Path(p) for p in (paths if paths is not None else (EXPERIMENT_LOCK, DAEMON_LOCK))]
    held = []
    try:
        for path in paths:
            fh = open(path, 'a+')
            deadline = time.time() + max(0.0, timeout)
            while True:
                try:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except OSError:
                    if time.time() >= deadline:
                        fh.close()
                        raise LockBusy(path, _holder_text(path))
                    time.sleep(poll)
            if not held:
                fh.seek(0)
                fh.truncate()
                fh.write('pid=%d purpose=%s at=%s\n' % (os.getpid(), purpose, _now()))
                fh.flush()
            held.append(fh)
        yield [str(p) for p in paths]
    finally:
        for fh in reversed(held):
            try:
                fh.seek(0)
                fh.truncate()
                fh.flush()
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass
            fh.close()


def _talk(sock, cmd, timeout=5.0, hello=True):
    """One HELLO (+cmd) exchange.  Returns the reply line; raises OSError/socket.timeout."""
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(timeout)
    try:
        s.connect(str(sock))
        f = s.makefile('rwb')
        first = ''
        if hello:
            f.write(('HELLO\t%s\t0\n' % PROTOCOL_VERSION).encode())
            f.flush()
            first = f.readline().decode().strip()
            if not first.startswith('OK'):
                return first
        if cmd is None:
            return first
        f.write((cmd + '\n').encode())
        f.flush()
        return f.readline().decode().strip()
    finally:
        s.close()


def probe(sock, timeout=30.0):
    """Classify the daemon.  A stall IS the hang signal.

    The timeout must exceed the longest legitimate task on the device: --probe-timeout is that
    knob, and the 30 s default is already far above the ~5 ms layer run and above the daemon's
    own 2 s per-task watchdog.
    """
    out = {'sock': str(sock), 'healthy': False, 'trigger': None, 'status': None, 'error': None,
           'offline': None}
    try:
        reply = _talk(sock, 'STATUS', timeout=timeout)
    except socket.timeout:
        out['trigger'] = 'stall'
        out['error'] = 'no STATUS reply within %.1fs' % timeout
        return out
    except (FileNotFoundError, ConnectionRefusedError, NotADirectoryError) as e:
        out['trigger'] = 'dead'
        out['error'] = '%s: %s' % (type(e).__name__, e)
        return out
    except OSError as e:
        out['trigger'] = 'dead'
        out['error'] = 'OSError: %s' % e
        return out
    out['reply'] = reply
    if not reply.startswith('OK'):
        out['trigger'] = 'failed_latched' if 'FAILED' in reply else 'error'
        out['error'] = reply
        return out
    status = dict(kv.split('=', 1) for kv in reply.split()[1:] if '=' in kv)
    out['status'] = status
    out['offline'] = status.get('offline') == '1'
    if status.get('state') == 'FAILED' or status.get('failed') == '1':
        out['trigger'] = 'failed_latched'
        return out
    out['healthy'] = True
    return out


def trigger_from_run_reply(reply):
    """Map a RUN reply to a trigger, so a client can feed the watchdog what it just saw."""
    if reply.startswith('OK'):
        return None
    if 'WATCHDOG' in reply:
        return 'watchdog_reported'
    if 'FAILED latched' in reply:
        return 'failed_latched'
    return None


def _cmdline(pid):
    try:
        raw = Path('/proc/%d/cmdline' % pid).read_bytes()
    except OSError:
        return []
    return [t.decode('utf-8', 'replace') for t in raw.split(b'\0') if t]


def find_daemon_pids(sock):
    """Pids whose command line carries this socket -- a wedged daemon cannot answer QUIT."""
    sock = str(sock)
    pids = []
    for entry in os.listdir('/proc'):
        if not entry.isdigit():
            continue
        pid = int(entry)
        if pid == os.getpid():
            continue
        argv = _cmdline(pid)
        if not argv:
            continue
        if sock in argv and '--socket' in argv:
            pids.append(pid)
    return sorted(pids)


def _alive(pid):
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def stop_daemon(sock, grace=8.0, term_grace=5.0):
    """QUIT first (clean: destroys contexts, releases locks), then SIGTERM, then SIGKILL.

    A daemon wedged inside an SDK call cannot handle QUIT at all, which is why the pid path
    exists.  Killing it is not a lock bypass: the kernel drops the flock, and the next step takes
    the lock honestly -- or reports who still holds it.
    """
    out = {'quit': False, 'quit_reply': None, 'pids': find_daemon_pids(sock), 'sigterm': [],
           'sigkill': [], 'gone': False}
    try:
        out['quit_reply'] = _talk(sock, 'QUIT', timeout=min(grace, 10.0))
        out['quit'] = str(out['quit_reply']).startswith('OK')
    except OSError as e:
        out['quit_reply'] = '%s: %s' % (type(e).__name__, e)
    deadline = time.time() + grace
    while time.time() < deadline and any(_alive(p) for p in out['pids']):
        time.sleep(0.05)
    for sig, bucket, window in ((signal.SIGTERM, 'sigterm', term_grace),
                                (signal.SIGKILL, 'sigkill', 3.0)):
        live = [p for p in out['pids'] if _alive(p)]
        if not live:
            break
        for pid in live:
            try:
                os.kill(pid, sig)
                out[bucket].append(pid)
            except OSError as e:
                out.setdefault('errors', []).append('pid %d: %s' % (pid, e))
        deadline = time.time() + window
        while time.time() < deadline and any(_alive(p) for p in live):
            time.sleep(0.05)
    out['gone'] = not any(_alive(p) for p in out['pids'])
    return out


def start_daemon(sock, offline=False, binary=None, max_slots=32, core_mask='0x1'):
    """Re-create the daemon through tools/rknn3_daemon.py (it owns the preflight rules)."""
    sys.path.insert(0, str(TOOLS))
    import rknn3_daemon as dm
    return dm.start(binary=binary, sock=str(sock), core_mask=core_mask, max_slots=max_slots,
                    offline=offline)


def _checksum_from(text):
    """Pull the baseline checksum token out of the vendor log, without trusting the line shape."""
    words = text.replace(':', ' ').split()
    for i, w in enumerate(words):
        if w == 'checksum' and i + 1 < len(words):
            return words[i + 1]
    return None


def health_baseline(workdir=None, timeout=120.0, oracle=VENDOR_ORACLE, lock_timeout=60.0):
    """Frozen vendor baseline under both locks.  Healthy = exit 0 AND the exact oracle checksum.

    Both halves are required: tests/test_health_gate.py pins why (a process that printed the
    right checksum and then failed was once accepted as healthy).
    """
    sys.path.insert(0, str(TOOLS))
    import rknn3_daemon as dm
    workdir = Path(workdir or (Path(os.environ.get('RK1828_WATCHDOG_DIR', '/tmp/rk1828-watchdog'))
                               / 'health'))
    workdir.mkdir(parents=True, exist_ok=True)
    assets = dm.health_assets()
    log = workdir / ('health-%s.log' % datetime.now().strftime('%Y%m%dT%H%M%S'))
    t0 = time.time()
    rc = None
    with device_locks(timeout=lock_timeout, purpose='watchdog health baseline'):
        with open(log, 'wb') as fh:
            try:
                p = subprocess.run([assets['exe'], assets['model'], assets['weight'], '0x1',
                                    assets['input'], '', '0', '1', '0', 'path', 'none', '1'],
                                   stdout=fh, stderr=subprocess.STDOUT,
                                   stdin=subprocess.DEVNULL, timeout=timeout)
                rc = p.returncode
            except subprocess.TimeoutExpired:
                rc = None
    text = log.read_text(encoding='utf-8', errors='replace')
    checksum = _checksum_from(text)
    ok = rc == 0 and checksum is not None and checksum.lower() == oracle.lower()
    return {'ok': ok, 'exit_code': rc, 'checksum': checksum, 'oracle': oracle,
            'log': str(log), 'wall_s': round(time.time() - t0, 3),
            'timeout': rc is None}


def run_reset(cmd=None, timeout=90.0, lock_timeout=60.0):
    """Run the ONE reset command under both locks.  A non-zero exit is not a reset."""
    cmd = list(cmd if cmd is not None else DEFAULT_RESET_CMD)
    out = {'cmd': cmd, 'rc': None, 'ok': False, 'output_tail': [], 'wall_s': None, 'error': None}
    t0 = time.time()
    try:
        with device_locks(timeout=lock_timeout, purpose='watchdog hardware reset'):
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                               stdin=subprocess.DEVNULL)
        out['rc'] = p.returncode
        tail = (p.stdout or '') + (p.stderr or '')
        out['output_tail'] = [ln for ln in tail.splitlines() if ln.strip()][-8:]
        out['ok'] = p.returncode == 0
        if not out['ok'] and not out['output_tail']:
            # rknn-smi logs to /var/log/rknn-smi.log, which is root-only: an unprivileged run
            # prints nothing at all, so silence must not be read as "nothing was attempted".
            out['hint'] = ('vendor tool wrote no output; it logs to /var/log/rknn-smi.log '
                           '(root-only), so a silent non-zero exit is expected unprivileged')
    except LockBusy as e:
        out['error'] = str(e)
        out['locked_by'] = e.holder
    except subprocess.TimeoutExpired:
        out['error'] = 'reset command exceeded %.0fs' % timeout
    except FileNotFoundError as e:
        out['error'] = 'reset command not found: %s' % e
    out['wall_s'] = round(time.time() - t0, 3)
    return out


def load_state(state_dir):
    path = Path(state_dir) / 'state.json'
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return {'resets': 0, 'events': 0, 'last': None}


def save_state(state_dir, state):
    path = Path(state_dir) / 'state.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, indent=1, sort_keys=True), encoding='utf-8')
    return state


def _step(ev, rec, **detail):
    ev.write('rung', **detail)
    rec['steps'].append(detail)
    return detail


def _finish(ev, state_dir, state, rec, start_fn, restart, offline, dry_run, euid):
    """Restart the daemon for a recovered device; record the verdict exactly once."""
    if rec['verdict'] == 'recovered' and restart and not dry_run:
        detail = {'action': 'start_daemon', 'offline': bool(offline)}
        try:
            detail['result'] = start_fn()
        except Exception as e:                                    # noqa: BLE001 - reported
            detail['error'] = '%s: %s' % (type(e).__name__, e)
            rec['restart_error'] = detail['error']
        ev.write('restart', **detail)
        rec['steps'].append(detail)
    state['last'] = {'ts': _now(), 'verdict': rec['verdict'], 'reason': rec['reason'],
                     'trigger': rec['trigger'], 'euid': euid}
    save_state(state_dir, state)
    ev.write('recover_end', verdict=rec['verdict'], reason=rec['reason'],
             resets_used=rec['resets_used'], restarted=bool(restart and not dry_run))
    return rec


def recover(trigger, sock, state_dir=STATE_DIR, max_resets=1, reset_cmd=None,
            reset_timeout=90.0, health_timeout=120.0, lock_timeout=60.0, restart=True,
            offline=None, evidence=None, euid=None, health_fn=None, reset_fn=None,
            stop_fn=None, start_fn=None, dry_run=False, unsafe_hw_reset=False):
    """Unprivileged restart -> one hardware reset -> HALT.  Returns the verdict record.

    Every device step is injectable so the whole ladder runs offline in
    tests/test_device_watchdog.py; the defaults are the real vendor commands.
    """
    ev = evidence if evidence is not None else Evidence(state_dir)
    health_fn = health_fn or (lambda: health_baseline(timeout=health_timeout,
                                                      lock_timeout=lock_timeout))
    reset_fn = reset_fn or (lambda: run_reset(reset_cmd, timeout=reset_timeout,
                                              lock_timeout=lock_timeout))
    stop_fn = stop_fn or (lambda: stop_daemon(sock))
    start_fn = start_fn or (lambda: start_daemon(sock, offline=bool(offline)))
    euid = os.geteuid() if euid is None else euid
    state = load_state(state_dir)
    state['events'] = int(state.get('events', 0)) + 1
    rec = {'trigger': trigger, 'verdict': 'halt', 'reason': None, 'steps': [],
           'resets_used': int(state.get('resets', 0))}
    ev.write('recover_start', trigger=trigger, sock=str(sock), dry_run=dry_run,
             budget_used=rec['resets_used'], budget_max=max_resets)

    # ---- rung 1: no privilege, no device write
    detail = {'rung': 1, 'action': 'stop_daemon', 'dry_run': dry_run}
    try:
        if not dry_run:
            detail['result'] = stop_fn()
    except Exception as e:                                        # noqa: BLE001 - reported
        detail['error'] = '%s: %s' % (type(e).__name__, e)
    _step(ev, rec, **detail)

    detail = {'rung': 1, 'action': 'health_baseline', 'dry_run': dry_run}
    try:
        detail['result'] = {'ok': None, 'dry_run': True} if dry_run else health_fn()
        detail['ok'] = bool((detail['result'] or {}).get('ok'))
    except LockBusy as e:
        detail['error'] = str(e)
        detail['locked_by'] = e.holder
    except Exception as e:                                        # noqa: BLE001 - reported
        detail['error'] = '%s: %s' % (type(e).__name__, e)
    _step(ev, rec, **detail)

    if detail.get('ok'):
        rec['verdict'], rec['reason'] = 'recovered', 'rung1_unprivileged_restart'
        return _finish(ev, state_dir, state, rec, start_fn, restart, offline, dry_run, euid)
    if 'locked_by' in detail or (detail.get('error') or '').startswith('device lock'):
        rec['reason'] = 'lock_busy'
        rec['locked_by'] = detail.get('locked_by')
        return _finish(ev, state_dir, state, rec, start_fn, restart, offline, dry_run, euid)

    # ---- rung 2: the one device write, and only if the operator asked for the unsafe path
    if not unsafe_hw_reset:
        rec['reason'] = 'hw_reset_disabled'
        rec['note'] = ('the hardware-reset rung is off by default: on this card it is a one-way '
                       'teardown (driver: "reset controller not support") that ends in a manual '
                       'power cycle.  Pass --unsafe-hw-reset to allow it anyway')
        _step(ev, rec, rung=2, action='reset', skipped='hw_reset_disabled', dry_run=dry_run)
        return _finish(ev, state_dir, state, rec, start_fn, restart, offline, dry_run, euid)
    if int(state.get('resets', 0)) >= max_resets:
        rec['reason'] = 'reset_budget_exhausted'
        return _finish(ev, state_dir, state, rec, start_fn, restart, offline, dry_run, euid)
    if reset_cmd is None and euid != 0:
        rec['reason'] = 'no_privilege'
        rec['note'] = ('the default reset command needs root (the sysfs PCI reset node and '
                       '/dev/pcie-rkep-* are root-only); pass an explicit --reset-cmd if the '
                       'operator arranges privilege another way')
        _step(ev, rec, rung=2, action='reset', skipped='no_privilege', euid=euid)
        return _finish(ev, state_dir, state, rec, start_fn, restart, offline, dry_run, euid)

    # An ATTEMPT counts, not just a success: an attempted reset moves device state too.
    if not dry_run:
        state['resets'] = int(state.get('resets', 0)) + 1
        save_state(state_dir, state)
    rec['resets_used'] = int(state.get('resets', 0))
    detail = {'rung': 2, 'action': 'reset', 'dry_run': dry_run}
    try:
        detail['result'] = {'ok': None, 'dry_run': True} if dry_run else reset_fn()
        detail['ok'] = bool((detail['result'] or {}).get('ok'))
    except LockBusy as e:
        detail['error'] = str(e)
        detail['locked_by'] = e.holder
    except Exception as e:                                        # noqa: BLE001 - reported
        detail['error'] = '%s: %s' % (type(e).__name__, e)
    _step(ev, rec, **detail)
    if not detail.get('ok'):
        rec['reason'] = 'reset_failed'
        rec['reset_error'] = detail.get('error') or (detail.get('result') or {}).get('error')
        return _finish(ev, state_dir, state, rec, start_fn, restart, offline, dry_run, euid)

    detail = {'rung': 2, 'action': 'health_baseline', 'dry_run': dry_run}
    try:
        detail['result'] = {'ok': None, 'dry_run': True} if dry_run else health_fn()
        detail['ok'] = bool((detail['result'] or {}).get('ok'))
    except Exception as e:                                        # noqa: BLE001 - reported
        detail['error'] = '%s: %s' % (type(e).__name__, e)
    _step(ev, rec, **detail)
    if detail.get('ok'):
        rec['verdict'], rec['reason'] = 'recovered', 'rung2_hardware_reset'
    else:
        rec['reason'] = 'unrecovered_after_reset'
    return _finish(ev, state_dir, state, rec, start_fn, restart, offline, dry_run, euid)


def supervise(sock, interval=5.0, probe_timeout=30.0, max_cycles=0, **recover_kw):
    """Probe on an interval; recover on the first trigger; HALT when recovery fails."""
    cycles = 0
    while max_cycles <= 0 or cycles < max_cycles:
        cycles += 1
        p = probe(sock, timeout=probe_timeout)
        if p['healthy']:
            if max_cycles > 0:
                return {'healthy': True, 'cycles': cycles, 'probe': p}
            time.sleep(interval)
            continue
        rec = recover(p['trigger'], sock, **recover_kw)
        if rec['verdict'] != 'recovered':
            return {'healthy': False, 'cycles': cycles, 'probe': p, 'recover': rec}
        if max_cycles > 0:
            return {'healthy': True, 'cycles': cycles, 'probe': p, 'recover': rec}
        time.sleep(interval)
    return {'healthy': True, 'cycles': cycles}


def main(argv=None):
    ap = argparse.ArgumentParser(description='RK1828 device watchdog: detect a wedged NPU and '
                                             'recover in bounded rungs')
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--status', action='store_true', help='one probe (exit 0 healthy / 3 hung)')
    g.add_argument('--recover', action='store_true', help='run the recovery ladder once')
    g.add_argument('--supervise', action='store_true',
                   help='probe on an interval, recover on a trigger')
    g.add_argument('--clear-budget', action='store_true',
                   help='operator: zero the reset budget after a confirmed-good device')
    ap.add_argument('--sock', default=None)
    ap.add_argument('--reason', default=None, help='force a trigger label with --recover')
    ap.add_argument('--state-dir', default=str(STATE_DIR))
    ap.add_argument('--probe-timeout', type=float, default=30.0,
                    help='a STATUS silence longer than this is a stall; must exceed the longest '
                         'legitimate task')
    ap.add_argument('--interval', type=float, default=5.0)
    ap.add_argument('--max-resets', type=int, default=1,
                    help='lifetime budget of hardware resets (persisted)')
    ap.add_argument('--unsafe-hw-reset', action='store_true',
                    help='allow the hardware-reset rung at all (off by default: on this card it '
                         'is a one-way teardown that ends in a manual power cycle)')
    ap.add_argument('--reset-cmd', default=None,
                    help='explicit reset command (default "rknn-smi reset -t hw -d 0", root-only)')
    ap.add_argument('--reset-timeout', type=float, default=90.0)
    ap.add_argument('--health-timeout', type=float, default=120.0)
    ap.add_argument('--lock-timeout', type=float, default=60.0)
    ap.add_argument('--no-restart', action='store_true',
                    help='do not restart the daemon after recovery')
    ap.add_argument('--offline', action='store_true',
                    help='restart the daemon with --offline-test')
    ap.add_argument('--max-cycles', type=int, default=0, help='supervise: 0 = forever')
    ap.add_argument('--dry-run', action='store_true', help='plan the ladder, touch nothing')
    ap.add_argument('--json', action='store_true')
    a = ap.parse_args(argv)

    sys.path.insert(0, str(TOOLS))
    import rknn3_daemon as dm
    sock = a.sock or dm.DEFAULT_SOCK
    state_dir = Path(a.state_dir)

    if a.clear_budget:
        state = load_state(state_dir)
        state['resets'] = 0
        save_state(state_dir, state)
        print(json.dumps({'cleared': True, 'state': state}))
        return EXIT_OK

    if a.status:
        p = probe(sock, timeout=a.probe_timeout)
        print(json.dumps(p, indent=1) if a.json else
              ('%s %s %s' % ('HEALTHY' if p['healthy'] else 'HUNG',
                             p.get('trigger') or '', p.get('error') or '')))
        return EXIT_OK if p['healthy'] else EXIT_HUNG

    reset_cmd = shlex.split(a.reset_cmd) if a.reset_cmd else None
    kw = dict(state_dir=state_dir, max_resets=a.max_resets, reset_cmd=reset_cmd,
              reset_timeout=a.reset_timeout, health_timeout=a.health_timeout,
              lock_timeout=a.lock_timeout, restart=not a.no_restart, offline=a.offline,
              dry_run=a.dry_run, unsafe_hw_reset=a.unsafe_hw_reset)
    if a.recover:
        trigger = a.reason or probe(sock, timeout=a.probe_timeout)['trigger'] or 'operator'
        rec = recover(trigger, sock, **kw)
        print(json.dumps(rec, indent=1) if a.json else
              ('%s (%s)' % (rec['verdict'], rec['reason'])))
        return EXIT_OK if rec['verdict'] == 'recovered' else EXIT_HUNG

    out = supervise(sock, interval=a.interval, probe_timeout=a.probe_timeout,
                    max_cycles=a.max_cycles, **kw)
    print(json.dumps(out, indent=1) if a.json else
          ('%s cycles=%d' % ('HEALTHY' if out['healthy'] else 'HALT', out['cycles'])))
    return EXIT_OK if out['healthy'] else EXIT_HUNG


if __name__ == '__main__':
    sys.exit(main())
