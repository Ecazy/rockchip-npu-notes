"""Offline protocol tests for the resident rknn3 daemon (tools/rknn3_service.cpp).

Nothing here touches the device: the daemon is started with --offline-test, which keeps the
line protocol, the slot table, LRU/capacity, the device-lock bookkeeping and the client
plumbing real while fabricating the model session (DESIGN.md A7 asks for exactly these
negatives without spending device budget).

Covered (DESIGN.md D2/D3/D5 + A7):
  * HELLO version mismatch and the mandatory handshake on a socket
  * second instance refused by flock, and by bind() when the process lock is bypassed
  * content-hash slot keys (a rebuilt model is a different slot, never a stale context)
  * ERR UNKNOWN_SLOT then a re-sent LOAD succeeding (daemon restart / lost slot)
  * ERR CAPACITY when the table is full and every slot is pinned; LRU eviction otherwise
  * the device lock is released the moment the slot table returns to zero
  * the pre-daemon --stdio forms still work (3-token LOAD, 4-token RUN)
"""
import hashlib
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / 'tools'))

import rknn3_daemon as dm                   # noqa: E402
import rknn3_service_client as client_mod   # noqa: E402

HEADER_OK = (dm.HEADER / 'rknn3_api.h').exists()
HAVE_GXX = shutil.which('g++') is not None
PROTO = client_mod.PROTOCOL_VERSION
TAB = '\t'
NL = '\n'
PROBE_LOCK = ("import fcntl,sys;f=open(sys.argv[1],'a');"
              "fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)")


def cmd(*fields):
    """One protocol line: fields joined by TAB (paths may contain anything but TAB)."""
    return TAB.join(str(f) for f in fields)


class Daemon:
    """One --offline-test daemon in a throwaway directory."""

    def __init__(self, tmp, sock=None, max_slots=4, daemon_lock=None, device_lock=None,
                 core_mask='0x1'):
        self.tmp = Path(tmp)
        self.sock = str(sock or (self.tmp / 'd.sock'))
        self.device_lock = str(device_lock or (self.tmp / 'device.lock'))
        self.binary = daemon_binary()
        self.args = [self.binary, '--socket', self.sock, '--core-mask', core_mask,
                     '--max-slots', str(max_slots), '--offline-test',
                     '--log', str(self.tmp / 'daemon.log'), '--logdir', str(self.tmp),
                     '--daemon-lock', str(daemon_lock or (self.tmp / 'daemon.lock')),
                     '--device-lock', self.device_lock]
        self.proc = None

    def start(self, wait=20.0):
        self.proc = subprocess.Popen(self.args, stdin=subprocess.DEVNULL,
                                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        deadline = time.time() + wait
        while time.time() < deadline:
            try:
                if self.status():
                    return self
            except OSError:
                pass
            if self.proc.poll() is not None:
                out = self.proc.stdout.read().decode(errors='replace')
                raise AssertionError('daemon exited %s: %s' % (self.proc.returncode, out))
            time.sleep(0.02)
        raise AssertionError('daemon did not answer on %s' % self.sock)

    def _open(self, hello=True):
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.settimeout(20)
        s.connect(self.sock)
        f = s.makefile('rwb')
        if hello:
            first = self.raw(f, cmd('HELLO', PROTO, 0))
            assert first.startswith('OK'), 'handshake failed: %s' % first
        return s, f

    @staticmethod
    def raw(f, line):
        f.write((line + NL).encode())
        f.flush()
        reply = f.readline().decode().strip()
        if not reply:
            raise AssertionError('daemon closed the connection without a reply')
        return reply

    def send(self, *fields, hello=True):
        s, f = self._open(hello=hello)
        try:
            return self.raw(f, cmd(*fields))
        finally:
            s.close()

    def status(self):
        line = self.send('STATUS')
        return dict(kv.split('=', 1) for kv in line.split()[1:] if '=' in kv)

    def quit(self, timeout=30):
        if self.proc is None or self.proc.poll() is not None:
            self._cleanup()
            return
        try:
            self.send('QUIT')
        except (OSError, AssertionError):
            pass          # already gone (a client QUIT or a crash); the wait below decides
        finally:
            try:
                self.proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        self._cleanup()

    def _cleanup(self):
        if self.proc is not None and self.proc.stdout:
            self.proc.stdout.close()
            self.proc.stdout = None


def daemon_binary():
    return str(dm.ensure_binary(binary=Path(tempfile.gettempdir()) / 'rknn3_service_test')['binary'])


class ClientGuard:
    """tearDown helper: close a client without failing when the daemon is already gone."""

    def __init__(self, svc):
        self.svc = svc

    def quit(self, timeout=30):
        try:
            self.svc.close()
        except (OSError, RuntimeError, AssertionError):
            pass


class ProtocolTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not (HEADER_OK and HAVE_GXX):
            raise unittest.SkipTest('needs g++ and rknn3_api.h to build the daemon')
        cls.binary = daemon_binary()

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix='rknn3d')
        self.tmp = Path(self._tmp.name)
        self.models = self.make_model_set(3)
        self.daemons = []

    def tearDown(self):
        for d in self.daemons:
            d.quit()
        self._tmp.cleanup()

    # ------------------------------------------------------------------ helpers
    def make_model_set(self, n, size=4096):
        out = []
        for i in range(n):
            d = self.tmp / ('m%d' % i)
            d.mkdir()
            (d / 'model.rknn').write_bytes(bytes([i]) * size)
            (d / 'model.weight').write_bytes(b'W%d' % i + b'w' * 128)
            out.append(d)
        return out

    def spawn(self, **kw):
        d = Daemon(self.tmp, **kw).start()
        self.daemons.append(d)
        return d

    def load(self, d, model_dir, expect=None):
        m = Path(model_dir)
        fields = [m / 'model.rknn', m / 'model.weight']
        if expect is not None:
            fields.append(expect)
        return d.send('LOAD', *fields)

    @staticmethod
    def key_of(model_dir, core_mask='0x1'):
        m = Path(model_dir)
        return client_mod.content_key(m / 'model.rknn', m / 'model.weight', core_mask)

    def run_cmd(self, token, tag, outdir):
        return cmd('RUN', token, tag, outdir, Path(self.tmp) / 'in.bin')

    # ------------------------------------------------------------------ handshake
    def test_hello_version_mismatch_is_rejected(self):
        d = self.spawn()
        self.assertEqual(d.send('HELLO', 9, 0), 'ERR BAD_VERSION %s' % PROTO)

    def test_socket_requires_hello(self):
        d = self.spawn()
        self.assertEqual(d.send('STATUS', hello=False), 'ERR NO_HELLO protocol v%s' % PROTO)
        self.assertTrue(d.send('STATUS').startswith('OK'), 'daemon must survive a bad client')

    def test_status_reports_state_and_zero_slots(self):
        d = self.spawn()
        st = d.status()
        self.assertEqual(st['state'], 'SERVING')
        self.assertEqual(st['slots'], '0')
        self.assertEqual(st['lock'], 'free')
        self.assertEqual(st['offline'], '1')
        self.assertEqual(st['health'], '0')

    # ------------------------------------------------------------------ single instance
    def test_second_instance_refused_by_flock(self):
        first = self.spawn()
        lock = first.args[first.args.index('--daemon-lock') + 1]
        other = Path(self.tmp / 'other.sock')
        p = subprocess.run([first.binary, '--socket', str(other), '--offline-test',
                            '--daemon-lock', lock,
                            '--device-lock', str(self.tmp / 'dev2.lock')],
                           capture_output=True, text=True, timeout=60)
        self.assertEqual(p.returncode, 2, p.stderr + p.stdout)
        self.assertIn('ALREADY_RUNNING', p.stderr + p.stdout)
        self.assertFalse(other.exists(), 'second instance must not create its socket')
        self.assertEqual(first.status()['state'], 'SERVING', 'first instance must survive')

    def test_second_instance_refused_by_bind(self):
        first = self.spawn()
        args = list(first.args)
        args[args.index('--daemon-lock') + 1] = str(self.tmp / 'other.lock')
        args[args.index('--device-lock') + 1] = str(self.tmp / 'dev2.lock')
        p = subprocess.run(args, capture_output=True, text=True, timeout=60)
        self.assertEqual(p.returncode, 2, p.stderr + p.stdout)
        self.assertIn('ALREADY_RUNNING', p.stderr + p.stdout)
        self.assertEqual(first.status()['state'], 'SERVING')

    # ------------------------------------------------------------------ slot keys
    def test_slot_key_is_content_hash(self):
        d = self.spawn()
        rep = self.load(d, self.models[0]).split()
        self.assertEqual(rep[0], 'OK', rep)
        self.assertEqual(rep[-2], self.key_of(self.models[0]))
        self.assertEqual(rep[-1], 'loaded')
        self.assertEqual(self.load(d, self.models[0]).split()[-1], 'cached')

    def test_rebuilt_model_is_a_new_slot(self):
        d = self.spawn()
        self.load(d, self.models[0])
        before = int(d.status()['slots'])
        # Same path, different bytes: a path-keyed daemon would answer "cached" and hand the
        # caller the old context (DESIGN.md D3, C-317 ACK_FAIL).
        (self.models[0] / 'model.rknn').write_bytes(b'R' * 4096)
        rep = self.load(d, self.models[0]).split()
        self.assertEqual(rep[-1], 'loaded')
        self.assertEqual(rep[-2], self.key_of(self.models[0]))
        self.assertEqual(int(d.status()['slots']), before + 1)

    def test_key_mismatch_is_reported(self):
        d = self.spawn()
        rep = self.load(d, self.models[0], expect='0' * 33)
        self.assertTrue(rep.startswith('ERR KEY_MISMATCH'), rep)
        self.assertEqual(d.status()['slots'], '0')

    def test_unknown_slot_then_reload(self):
        d = self.spawn()
        key = self.load(d, self.models[0]).split()[-2]
        stale = 'f' * 33
        self.assertTrue(d.send(*self.run_cmd(stale, 't1', self.tmp).split(TAB)).startswith('ERR UNKNOWN_SLOT'))
        # Re-sending LOAD is what the client does on UNKNOWN_SLOT; RUN then succeeds.
        self.assertEqual(self.load(d, self.models[0]).split()[-1], 'cached')
        self.assertTrue(d.send(*self.run_cmd(key, 't2', self.tmp).split(TAB)).startswith('OK t2 '))

    def test_capacity_error_and_lru_eviction(self):
        d = self.spawn(max_slots=2)
        for m in self.models[:2]:
            self.load(d, m)
            self.assertTrue(d.send('PIN', self.key_of(m)).startswith('OK pinned'))
        self.assertTrue(self.load(d, self.models[2]).startswith('ERR CAPACITY'))
        self.assertEqual(d.status()['slots'], '2')
        # Unpinned slots are evicted instead (LRU), never reused for another model.
        self.assertTrue(d.send('DROP', self.key_of(self.models[1])).startswith('OK unpinned'))
        self.assertEqual(self.load(d, self.models[2]).split()[-1], 'loaded')
        self.assertEqual(d.status()['slots'], '2')

    # ------------------------------------------------------------------ device lock
    def test_device_lock_held_only_while_slots_exist(self):
        d = self.spawn()
        self.assertEqual(d.status()['lock'], 'free')
        self.load(d, self.models[0])
        self.assertEqual(d.status()['lock'], 'held')
        busy = subprocess.run([sys.executable, '-c', PROBE_LOCK, d.device_lock],
                              capture_output=True)
        self.assertNotEqual(busy.returncode, 0, 'device lock must be held while a context lives')
        self.assertTrue(d.send('QUIESCE').startswith('OK quiesced'))
        self.assertEqual(d.status()['slots'], '0')
        self.assertEqual(d.status()['lock'], 'free')
        free = subprocess.run([sys.executable, '-c', PROBE_LOCK, d.device_lock],
                              capture_output=True)
        self.assertEqual(free.returncode, 0, 'device lock must be free at zero slots')

    def test_quit_releases_lock_and_unlinks_socket(self):
        d = self.spawn()
        self.load(d, self.models[0])
        self.assertTrue(Path(d.sock).exists())
        self.assertTrue(d.send('QUIT').startswith('OK'))
        d.proc.wait(timeout=30)
        self.assertFalse(Path(d.sock).exists(), 'socket must be unlinked on QUIT')
        probe = subprocess.run([sys.executable, '-c', PROBE_LOCK, d.device_lock],
                               capture_output=True)
        self.assertEqual(probe.returncode, 0, 'device lock must be released on QUIT')

    # ------------------------------------------------------------------ legacy stdio
    def test_stdio_legacy_three_and_four_token_forms(self):
        # Exactly the lines results/2026-12-03-layer/svc_smoke.py sends.
        m = self.models[0]
        inp = self.tmp / 'in.bin'
        inp.write_bytes(b'x' * 64)
        script = cmd('LOAD', m / 'model.rknn', m / 'model.weight') + NL
        script += cmd('RUN', 'legacy', self.tmp / 'out', inp) + NL
        script += 'QUIT' + NL
        p = subprocess.run([self.binary, '--stdio', '--offline-test'],
                           input=script.encode(), capture_output=True, timeout=60)
        out = p.stdout.decode()
        self.assertEqual(p.returncode, 0, out + p.stderr.decode())
        lines = out.strip().splitlines()
        self.assertTrue(lines[0].startswith('READY '), out)
        self.assertTrue(any(l.startswith('OK ') and l.endswith('loaded') for l in lines), out)
        self.assertTrue(any(l.startswith('OK legacy ') for l in lines), out)
        self.assertEqual(lines[-1], 'OK')
        self.assertTrue((self.tmp / 'out' / 'legacy-output-0.bin').exists())

    # ------------------------------------------------------------------ client
    def test_client_connect_run_and_status(self):
        d = self.spawn()
        svc = client_mod.Service.connect(sock=d.sock, autostart=False)
        self.daemons.append(ClientGuard(svc))
        out = svc.run('c1', self.models[0], [self.tmp / 'in.bin'], self.tmp / 'cout', 576)
        self.assertEqual(out.shape, (576, 280))
        self.assertEqual(svc.tasks, 1)
        self.assertEqual(svc.loads, 1)
        self.assertEqual(svc.last_elapsed_us, 1)
        self.assertGreater(svc.last_total_us, 0)
        self.assertEqual(svc.status()['slots'], '1')
        svc.close()

    def test_client_reloads_after_daemon_restart(self):
        d = self.spawn()
        svc = client_mod.Service.connect(sock=d.sock, autostart=False)
        self.daemons.append(ClientGuard(svc))
        svc.run('r1', self.models[0], [self.tmp / 'in.bin'], self.tmp / 'rout', 576)
        self.assertEqual(svc.loads, 1)
        d.quit()
        restarted = self.spawn(sock=d.sock)
        self.assertEqual(restarted.status()['slots'], '0')
        # The client's cached slot is gone: it must re-LOAD and only then RUN (never silently
        # return the previous result).
        svc.run('r2', self.models[0], [self.tmp / 'in.bin'], self.tmp / 'rout', 576)
        self.assertEqual(svc.loads, 2)
        self.assertEqual(svc.tasks, 2)
        self.assertEqual(restarted.status()['slots'], '1')


if __name__ == '__main__':
    unittest.main()
