#!/usr/bin/env python3
"""Start/stop/status for the resident rknn3 daemon, plus the lazy-spawn helper.

The daemon itself is tools/rknn3_service.cpp built with --socket (DESIGN.md D1).  This
module only decides where it lives and what it may touch:

  socket        $${RKNN3_DAEMON_SOCK} or $${XDG_RUNTIME_DIR}/rknn3-daemon.sock
  binary        /tmp/rknn3_service (RKNN3_SERVICE_BIN overrides), rebuilt from source here
  containers    research/rk1828-program/containers/ (stable copies; /tmp is volatile)
  logs          /tmp/rknn3-daemon/daemon.log + health-<stage>.log
  process lock  <repo>/.rk1828-daemon.lock           (one daemon, whole lifetime)
  device lock   <repo>/.rk1828-device.lock           (daemon-side, only while slots exist)

Only two of those actions ever talk to the device: the daemon's own health checks at the
two zero-slot boundaries.  Rebuilding the binary or restoring a container does not
(DESIGN.md R3: a missing binary/container is repaired, not charged to the device budget).

    tools/rknn3_daemon.py --start | --stop | --status [--json]
    tools/rknn3_daemon.py --rebuild | --verify-containers | --restore-containers DIR
    tools/rknn3_daemon.py --quiesce            (destroy every resident context, keep the daemon)

RESIDENCY (P3, 2026-12-05).  A daemon that holds every container of a layer run is the
reason a later service sees `model_init -3` (C-399: 21 contexts, 18.96 MB).  Two levers
live on this side, both opt-in:

  --max-slots N       the service's own cap: at N slots the next LOAD evicts the LRU one.
                      A layer run touches 21 containers but needs at most 9 at one instant,
                      so 9..12 is enough; 32 (the default) means "never evict".
  --destroy-gap-ms N  the sleep the service puts after EVERY destroy_mem (default 40 ms).
                      One UNLOAD of a 3-tensor slot therefore costs ~165 ms instead of ~5 ms,
                      which is the whole price of an unload-on-phase-exit policy: 12 unloads
                      cost ~2.0 s at 40 ms and ~0.06 s at 0.

`--quiesce` is the C-399 recovery move without a daemon restart: QUIESCE destroys all
resident contexts and releases the device lock, so a health check or another service can
run against a zero-slot daemon.
"""
import argparse
import fcntl
import hashlib
import json
import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]          # research/rk1828-program
ROOT = Path(__file__).resolve().parents[3]          # repo root (device lock convention)
TOOLS = BASE / 'tools'
CONTAINERS = BASE / 'containers'
DEFAULT_SOCK = os.environ.get('RKNN3_DAEMON_SOCK') or str(
    Path(os.environ.get('XDG_RUNTIME_DIR') or '/tmp') / 'rknn3-daemon.sock')
DEFAULT_BINARY = os.environ.get('RKNN3_SERVICE_BIN', '/tmp/rknn3_service')
RUN_DIR = Path(os.environ.get('RKNN3_DAEMON_DIR', '/tmp/rknn3-daemon'))
HEADER = (ROOT / 'research' / 'rk182x-re' / 'refs' / 'rknn3-toolkit' / 'rknn3-runtime' /
          'rknn3-api' / 'include')
PROTOCOL_VERSION = '1'


# ---------------------------------------------------------------- preflight (no device)
def build_command(binary=None):
    return ['g++', '-O2', '-std=c++17', '-pthread', '-Wall', '-Wextra',
            '-I%s' % HEADER, '-o', str(binary or DEFAULT_BINARY),
            str(TOOLS / 'rknn3_service.cpp'), '-lrknn3_api_rkcp']


def ensure_binary(binary=None, force=False):
    """Rebuild the daemon when it is missing or older than its source.  Offline."""
    binary = Path(binary or DEFAULT_BINARY)
    source = TOOLS / 'rknn3_service.cpp'
    if not force and binary.exists() and binary.stat().st_mtime >= source.stat().st_mtime:
        return {'rebuilt': False, 'binary': str(binary)}
    if not (HEADER / 'rknn3_api.h').exists():
        raise SystemExit('missing %s/rknn3_api.h; cannot build the daemon' % HEADER)
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    build_log = RUN_DIR / 'build.log'
    with open(build_log, 'wb') as fh:
        p = subprocess.run(build_command(binary), stdout=fh, stderr=subprocess.STDOUT)
    if p.returncode != 0:
        raise SystemExit('daemon build failed, see %s' % build_log)
    return {'rebuilt': True, 'binary': str(binary), 'log': str(build_log)}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 16), b''):
            h.update(chunk)
    return h.hexdigest()


def verify_containers(quiet=False):
    """Check containers/ against SHA256SUMS; report what is missing or altered."""
    sums = CONTAINERS / 'SHA256SUMS'
    if not sums.exists():
        raise SystemExit('missing %s (stable container archive)' % sums)
    bad, ok = [], 0
    for line in sums.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        want, name = line.split(None, 1)
        name = name.lstrip('*').strip()
        p = CONTAINERS / name
        if not p.exists():
            bad.append({'path': name, 'why': 'missing'})
        elif sha256_file(p) != want:
            bad.append({'path': name, 'why': 'sha256 mismatch'})
        else:
            ok += 1
    if bad and not quiet:
        for b in bad:
            print('CONTAINER %s: %s' % (b['path'], b['why']), file=sys.stderr)
    return {'ok': ok, 'bad': bad}


def restore_containers(target):
    """Copy the stable containers into a working tree (e.g. /tmp/ew576).  Offline."""
    report = verify_containers()
    if report['bad']:
        raise SystemExit('container archive is damaged: %s' % report['bad'])
    target = Path(target)
    copied = []
    for d in sorted(CONTAINERS.iterdir()):
        if not d.is_dir() or not (d / 'build.json').exists():
            continue
        dst = target / d.name
        dst.mkdir(parents=True, exist_ok=True)
        for f in ('model.rknn', 'model.weight', 'build.json'):
            if (d / f).exists():
                shutil.copyfile(d / f, dst / f)
                copied.append(str(dst / f))
    return {'target': str(target), 'copied': copied}


def health_assets():
    """The frozen vendor baseline assets (tools/rk1828_onboard.py) -- the ONLY oracle."""
    sys.path.insert(0, str(TOOLS))
    import rk1828_onboard as ob
    return {'exe': shutil.which('rknn3_model_test') or 'rknn3_model_test',
            'model': ob.HEALTH_MODEL, 'weight': ob.HEALTH_WEIGHT,
            'input': ob.HEALTH_INPUT, 'oracle': ob.HEALTH_ORACLE}


# ---------------------------------------------------------------- process control
def daemon_args(binary=None, sock=None, core_mask='0x1', max_slots=32, offline=False,
                destroy_gap_ms=None):
    a = health_assets()
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    args = [str(binary or DEFAULT_BINARY), '--socket', str(sock or DEFAULT_SOCK),
            '--core-mask', str(core_mask), '--max-slots', str(max_slots),
            '--log', str(RUN_DIR / 'daemon.log'), '--logdir', str(RUN_DIR),
            '--daemon-lock', str(ROOT / '.rk1828-daemon.lock'),
            '--device-lock', str(ROOT / '.rk1828-device.lock'),
            '--health-exe', a['exe'], '--health-model', a['model'],
            '--health-weight', a['weight'], '--health-input', a['input'],
            '--oracle', a['oracle']]
    if destroy_gap_ms is not None:
        args += ['--destroy-gap-ms', str(int(destroy_gap_ms))]
    if offline:
        args.append('--offline-test')
    return args


def _talk(sock, cmd, hello=True, timeout=5):
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(timeout)
    try:
        s.connect(sock)
        f = s.makefile('rwb')
        if hello:
            f.write(('HELLO\t%s\t0\n' % PROTOCOL_VERSION).encode())
            f.flush()
            first = f.readline().decode().strip()
            if not first.startswith('OK'):
                return [first]
        f.write((cmd + '\n').encode())
        f.flush()
        return [f.readline().decode().strip()]
    finally:
        s.close()


def is_running(sock=None):
    sock = str(sock or DEFAULT_SOCK)
    try:
        lines = _talk(sock, 'STATUS')
    except OSError:
        return None
    out = {'reply': lines[0]}
    if lines[0].startswith('OK '):
        out.update(dict(kv.split('=', 1) for kv in lines[0].split()[1:] if '=' in kv))
    return out


def start(binary=None, sock=None, core_mask='0x1', max_slots=32, offline=False,
          rebuild=True, destroy_gap_ms=None):
    sock = str(sock or DEFAULT_SOCK)
    running = is_running(sock)
    if running and running.get('state'):
        return {'started': False, 'already_running': True, 'status': running}
    built = ensure_binary(binary, force=False) if rebuild else {'rebuilt': False}
    # Container + binary preflight: a missing/damaged asset is repaired before any device
    # call is spent (DESIGN.md R3), never charged to the device budget.
    cons = verify_containers()
    if cons['bad']:
        raise SystemExit('container archive damaged (%d bad: %s); restore with '
                         'tools/rknn3_daemon.py --restore-containers <dir>'
                         % (len(cons['bad']), cons['bad'][:3]))
    Path(sock).parent.mkdir(parents=True, exist_ok=True)
    args = daemon_args(binary, sock, core_mask, max_slots, offline, destroy_gap_ms)
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    lock = open(str(ROOT / '.rk1828-daemon.spawn.lock'), 'w')
    fcntl.flock(lock, fcntl.LOCK_EX)          # serialise concurrent autostarts only
    try:
        if Path(sock).exists():
            Path(sock).unlink()               # only reached when nothing answers
        log = open(str(RUN_DIR / 'daemon.stdout'), 'ab')
        proc = subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                                start_new_session=True, close_fds=True)
        deadline = time.time() + 30
        while time.time() < deadline:
            st = is_running(sock)
            if st and st.get('state'):
                return {'started': True, 'pid': proc.pid, 'status': st, 'built': built,
                        'containers': {'ok': cons['ok']}}
            if proc.poll() is not None:
                raise SystemExit('daemon exited early (code %s); see %s/daemon.stdout'
                                 % (proc.returncode, RUN_DIR))
            time.sleep(0.05)
        raise SystemExit('daemon did not answer on %s within 30 s' % sock)
    finally:
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()


def ensure_daemon(binary=None, sock=None, core_mask='0x1', max_slots=32, destroy_gap_ms=None):
    """Client entry point: attach if alive, otherwise preflight + start."""
    st = is_running(sock)
    if st and st.get('state'):
        return st
    return start(binary=binary, sock=sock, core_mask=core_mask, max_slots=max_slots,
                 destroy_gap_ms=destroy_gap_ms)


def quiesce(sock=None, timeout=180):
    """Destroy every resident context but keep the daemon (C-399 recovery, no restart).

    QUIESCE returns the device lock to "free", so a health check or another service can run
    against a zero-slot daemon.  It destroys contexts, so it DOES touch the device -- an
    offline-test daemon answers with slots_destroyed=0 and no device call.
    """
    sock = str(sock or DEFAULT_SOCK)
    st = is_running(sock)
    if not st or not st.get('state'):
        return {'quiesced': False, 'why': 'not running'}
    reply = _talk(sock, 'QUIESCE', timeout=timeout)[0]
    after = is_running(sock) or {}
    return {'quiesced': reply.startswith('OK'), 'reply': reply,
            'slots_before': st.get('slots'), 'slots_after': after.get('slots')}


def stop(sock=None, timeout=120):
    sock = str(sock or DEFAULT_SOCK)
    st = is_running(sock)
    if not st:
        return {'stopped': False, 'why': 'not running'}
    reply = _talk(sock, 'QUIT', timeout=timeout)[0]
    deadline = time.time() + timeout
    while time.time() < deadline and Path(sock).exists():
        time.sleep(0.05)
    return {'stopped': True, 'reply': reply, 'socket_gone': not Path(sock).exists()}


def main(argv=None):
    ap = argparse.ArgumentParser(description='rknn3 resident daemon control')
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--start', action='store_true')
    g.add_argument('--stop', action='store_true')
    g.add_argument('--status', action='store_true')
    g.add_argument('--rebuild', action='store_true')
    g.add_argument('--verify-containers', action='store_true')
    g.add_argument('--restore-containers', metavar='DIR')
    g.add_argument('--quiesce', action='store_true')
    ap.add_argument('--sock', default=None)
    ap.add_argument('--binary', default=None)
    ap.add_argument('--core-mask', default='0x1')
    ap.add_argument('--max-slots', type=int, default=32)
    ap.add_argument('--destroy-gap-ms', type=int, default=None,
                    help='sleep after every destroy_mem; the service default is 40 ms, which '
                         'makes one unload-on-phase-exit cost ~165 ms instead of ~5 ms')
    ap.add_argument('--offline-test', action='store_true')
    ap.add_argument('--json', action='store_true')
    a = ap.parse_args(argv)

    if a.rebuild:
        out = ensure_binary(a.binary, force=True)
    elif a.verify_containers:
        out = verify_containers()
    elif a.restore_containers:
        out = restore_containers(a.restore_containers)
    elif a.quiesce:
        out = quiesce(a.sock)
    elif a.start:
        out = start(a.binary, a.sock, a.core_mask, a.max_slots, a.offline_test,
                    destroy_gap_ms=a.destroy_gap_ms)
    elif a.stop:
        out = stop(a.sock)
    else:
        out = is_running(a.sock) or {'state': 'STOPPED', 'socket': str(a.sock or DEFAULT_SOCK)}
    print(json.dumps(out, indent=1) if a.json else json.dumps(out))
    return 0


if __name__ == '__main__':
    sys.exit(main())
