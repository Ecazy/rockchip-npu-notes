"""Offline regression tests for the device watchdog (tools/rk1828_watchdog.py).

Nothing here may reach the device.  The rule this file enforces is the same one the watchdog
enforces on itself, only stricter:

  * rung 1 / rung 2 run with every device step injected (health_fn / reset_fn / stop_fn /
    start_fn), so no rknn-smi, no rknn3_model_test, no /dev/pcie-rkep-*, no /sys write;
  * lock files and state directories live in a throwaway tmp dir, never in
    /tmp/rk1828-device.lock or the repo .rk1828-device.lock;
  * the one integration test uses a real daemon only through --offline-test (dm.start), which
    keeps the line protocol real and fabricates the model session;
  * test_ladder_never_spawns_a_subprocess pins the claim: with wd.subprocess.run replaced by a
    stub that raises on any call, the whole ladder still completes.

Covered behaviours:
  probe (stall / dead / failed_latched / healthy offline), trigger_from_run_reply, rung 1, rung 2
  with call ORDER, the persisted reset budget, fail-closed privilege and reset failures, lock
  discipline, dry_run, the JSONL evidence contract, SIGKILL -> recover -> restart, the CLI
  --status / --clear-budget exits.
"""
import atexit
import fcntl
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from datetime import datetime
from pathlib import Path
from unittest import mock

BASE = Path(__file__).resolve().parents[1]
TOOLS = BASE / 'tools'
sys.path.insert(0, str(TOOLS))

# Both lock conventions and the default state dir are module constants read at import time, so
# they are redirected before the module is imported: a default path can never point at the real
# device lock or the repo tree.
_ENV = Path(tempfile.mkdtemp(prefix='rk1828-watchdog-env-'))
os.environ['RK1828_DEVICE_LOCK'] = str(_ENV / 'device.lock')
os.environ['RK1828_DAEMON_DEVICE_LOCK'] = str(_ENV / 'daemon-device.lock')
os.environ['RK1828_WATCHDOG_DIR'] = str(_ENV / 'state')
atexit.register(shutil.rmtree, str(_ENV), True)

import rk1828_watchdog as wd          # noqa: E402
import rknn3_daemon as dm            # noqa: E402

HEADER_OK = (dm.HEADER / 'rknn3_api.h').exists()
HAVE_GXX = shutil.which('g++') is not None
WATCHDOG_PY = TOOLS / 'rk1828_watchdog.py'


class FakeDaemon:
    """An AF_UNIX server that answers -- or stays silent -- one line at a time.

    replies[i] is written back after the i-th received line; an empty replies list is a socket
    that accepts and never answers, which is exactly what a daemon wedged inside one SDK call
    looks like from the outside.
    """

    def __init__(self, path, replies=()):
        self.path = str(path)
        self.replies = list(replies)
        self.srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.srv.bind(self.path)
        self.srv.listen(8)
        self.srv.settimeout(0.1)
        self._stop = threading.Event()
        self._conns = []
        self.thread = threading.Thread(target=self._serve, daemon=True)
        self.thread.start()

    def _serve(self):
        while not self._stop.is_set():
            try:
                conn, _ = self.srv.accept()
            except OSError:
                continue
            conn.settimeout(0.1)
            self._conns.append(conn)
            buf, sent = b'', 0
            while not self._stop.is_set():
                try:
                    chunk = conn.recv(4096)
                except socket.timeout:
                    continue
                except OSError:
                    break
                if not chunk:
                    break
                buf += chunk
                while b'\n' in buf:
                    buf = buf.split(b'\n', 1)[1]
                    if sent >= len(self.replies):
                        continue          # silent from here on: the client must time out
                    try:
                        conn.sendall((self.replies[sent] + '\n').encode())
                    except OSError:
                        break
                    sent += 1

    def close(self):
        self._stop.set()
        self.thread.join(timeout=2)
        for conn in self._conns:
            try:
                conn.close()
            except OSError:
                pass
        try:
            self.srv.close()
        except OSError:
            pass


class WatchdogTest(unittest.TestCase):
    """Base: one tmp state dir per test, and a recover() that never leaves this process."""

    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory(prefix='rk1828-wd')
        self.tmp = Path(self._tmpdir.name)
        self.state_dir = self.tmp / 'state'
        self.state_dir.mkdir()
        self.sock = str(self.tmp / 'd.sock')
        self._cleanup = []

    def tearDown(self):
        for fn in reversed(self._cleanup):
            try:
                fn()
            except Exception:                                     # noqa: BLE001 - teardown
                pass
        self._tmpdir.cleanup()

    def fake_daemon(self, replies=()):
        d = FakeDaemon(self.tmp / ('fake%d.sock' % len(self._cleanup)), replies)
        self._cleanup.append(d.close)
        return d

    def recover(self, **kw):
        """recover() with evidence echoed to a file only, state dir in tmp, uid 0 by default."""
        kw.setdefault('sock', self.sock)
        kw.setdefault('state_dir', self.state_dir)
        kw.setdefault('evidence', wd.Evidence(self.state_dir, echo=False))
        kw.setdefault('euid', 0)
        return wd.recover(**kw)

    def state(self):
        return wd.load_state(self.state_dir)

    def events(self):
        path = self.state_dir / 'watchdog.jsonl'
        return [json.loads(ln) for ln in path.read_text(encoding='utf-8').splitlines() if ln.strip()]

    # ------------------------------------------------------------------ 1 probe
    def test_probe_silent_socket_is_a_stall(self):
        self.fake_daemon()                       # accepts, never answers
        p = wd.probe(self.tmp / 'fake0.sock', timeout=0.3)
        self.assertFalse(p['healthy'])
        self.assertEqual(p['trigger'], 'stall')
        self.assertIn('0.3s', p['error'])

    def test_probe_missing_socket_is_dead(self):
        p = wd.probe(self.tmp / 'absent.sock', timeout=0.3)
        self.assertFalse(p['healthy'])
        self.assertEqual(p['trigger'], 'dead')
        self.assertIn('FileNotFoundError', p['error'])

    def test_probe_status_state_failed_is_failed_latched(self):
        d = self.fake_daemon(['OK state=SERVING slots=0 offline=1',
                              'OK state=FAILED slots=0 failed=1 offline=1'])
        p = wd.probe(d.path, timeout=1.0)
        self.assertEqual(p['trigger'], 'failed_latched')
        self.assertFalse(p['healthy'])
        self.assertEqual(p['status']['state'], 'FAILED')
        # The same class of answer in the daemon's terse ERR form must classify identically.
        self.assertEqual(wd.probe(self.fake_daemon(['ERR FAILED latched; two slots quarantined']).path,
                                  timeout=1.0)['trigger'], 'failed_latched')

    def test_probe_healthy_requires_an_answering_status(self):
        d = self.fake_daemon(['OK state=SERVING slots=0 offline=1', 'OK state=SERVING slots=2'])
        p = wd.probe(d.path, timeout=1.0)
        self.assertTrue(p['healthy'])
        self.assertIsNone(p['trigger'])
        self.assertEqual(p['status']['slots'], '2')

    # ------------------------------------------------------------------ 2 run reply -> trigger
    def test_trigger_from_run_reply(self):
        self.assertEqual(wd.trigger_from_run_reply('ERR WATCHDOG deadline 2000ms exceeded'),
                         'watchdog_reported')
        self.assertEqual(wd.trigger_from_run_reply('ERR FAILED latched; quarantined 2'),
                         'failed_latched')
        self.assertIsNone(wd.trigger_from_run_reply('OK tag 1 2'))
        self.assertIsNone(wd.trigger_from_run_reply('ERR UNKNOWN_SLOT abc'))

    # ------------------------------------------------------------------ 3 rung 1
    def test_rung1_healthy_restart_recovers_without_touching_the_budget(self):
        calls = []
        started = []
        rec = self.recover(trigger='stall', restart=True,
                           stop_fn=lambda: calls.append('stop') or {'gone': True},
                           health_fn=lambda: calls.append('health') or {'ok': True},
                           reset_fn=lambda: calls.append('reset') or {'ok': True},
                           start_fn=lambda: started.append('start') or {'started': True})
        self.assertEqual(rec['verdict'], 'recovered')
        self.assertEqual(rec['reason'], 'rung1_unprivileged_restart')
        self.assertEqual(calls, ['stop', 'health'], 'rung 1 must never reach the reset')
        self.assertEqual(len(started), 1, 'a recovered device gets exactly one restart')
        self.assertEqual(self.state()['resets'], 0)
        self.assertEqual(self.state()['last']['reason'], 'rung1_unprivileged_restart')

    # ------------------------------------------------------------------ 4 rung 2
    def test_rung2_reset_then_second_health_recovers_in_that_order(self):
        seq = []
        answers = [{'ok': False, 'checksum': '0xdead'}, {'ok': True, 'checksum': wd.VENDOR_ORACLE}]

        def health():
            seq.append('health')
            return answers.pop(0)

        rec = self.recover(trigger='failed_latched', restart=False, reset_cmd=['true'],
                           unsafe_hw_reset=True, stop_fn=lambda: seq.append('stop'),
                           health_fn=health,
                           reset_fn=lambda: seq.append('reset') or {'ok': True, 'rc': 0})
        self.assertEqual(rec['verdict'], 'recovered')
        self.assertEqual(rec['reason'], 'rung2_hardware_reset')
        self.assertEqual(seq, ['stop', 'health', 'reset', 'health'],
                         'the ladder is stop -> health -> reset -> health')
        self.assertEqual(self.state()['resets'], 1)
        self.assertEqual(rec['resets_used'], 1)

    # ------------------------------------------------------------------ 5 budget
    def test_reset_budget_is_one_per_lifetime_and_persists_across_calls(self):
        resets = []

        def reset():
            resets.append('reset')
            return {'ok': True, 'rc': 0}

        kw = dict(trigger='stall', reset_cmd=['true'], max_resets=1, restart=False,
                  unsafe_hw_reset=True,
                  stop_fn=lambda: None, health_fn=lambda: {'ok': False}, reset_fn=reset)
        first = self.recover(**kw)
        self.assertEqual(first['verdict'], 'halt')
        self.assertEqual(first['reason'], 'unrecovered_after_reset')
        self.assertEqual(len(resets), 1, 'one reset per recovery event')
        self.assertEqual(self.state()['resets'], 1)

        second = self.recover(**kw)                        # a fresh call, same state dir
        self.assertEqual(second['verdict'], 'halt')
        self.assertEqual(second['reason'], 'reset_budget_exhausted')
        self.assertEqual(len(resets), 1, 'the budget must not replenish between calls')
        self.assertEqual(second['resets_used'], 1)
        self.assertEqual(self.state()['resets'], 1)

    # ------------------------------------------------------------------ 6 privilege fail-closed
    def test_non_root_without_explicit_reset_cmd_halts_no_privilege(self):
        resets = []
        rec = self.recover(trigger='stall', euid=1000, reset_cmd=None, restart=False,
                           unsafe_hw_reset=True,
                           stop_fn=lambda: None,
                           health_fn=lambda: {'ok': False},
                           reset_fn=lambda: resets.append('reset') or {'ok': True})
        self.assertEqual(rec['verdict'], 'halt')
        self.assertEqual(rec['reason'], 'no_privilege')
        self.assertEqual(resets, [], 'an unprivileged watchdog never pretends to reset')
        self.assertIn('root', rec['note'])
        rung2 = [s for s in rec['steps'] if s.get('rung') == 2]
        self.assertEqual(rung2[0]['skipped'], 'no_privilege', 'the skip must be recorded')

    def test_non_root_with_explicit_reset_cmd_enters_rung2(self):
        resets = []
        answers = [{'ok': False}, {'ok': True}]

        def health():
            return answers.pop(0)

        rec = self.recover(trigger='stall', euid=1000, reset_cmd=['true'], restart=False,
                           unsafe_hw_reset=True,
                           stop_fn=lambda: None, health_fn=health,
                           reset_fn=lambda: resets.append('reset') or {'ok': True})
        self.assertEqual(len(resets), 1, 'an explicit reset-cmd is the operator privilege')
        self.assertEqual(rec['verdict'], 'recovered')
        self.assertEqual(rec['reason'], 'rung2_hardware_reset')

    # ------------------------------------------------------------------ 7 reset failure
    def test_failed_reset_halts_and_never_rechecks_health(self):
        calls = []

        def health():
            calls.append('health')
            return {'ok': len(calls) > 1}    # rung 1 fails; a second check would pass

        rec = self.recover(trigger='stall', reset_cmd=['true'], restart=True,
                           unsafe_hw_reset=True, stop_fn=lambda: None,
                           health_fn=health,
                           reset_fn=lambda: {'ok': False, 'rc': 7, 'error': 'rknn-smi: no device'},
                           start_fn=lambda: calls.append('start') or {'started': True})
        self.assertEqual(rec['verdict'], 'halt')
        self.assertEqual(rec['reason'], 'reset_failed')
        self.assertEqual(calls, ['health'], 'a non-zero reset is not a reset: no second health')
        self.assertEqual(self.state()['resets'], 1, 'the attempt itself spends the budget')
        self.assertIn('no device', rec['reset_error'])

    # ------------------------------------------------------------------ 8 locks
    def test_busy_lock_halts_without_resetting_and_is_never_unlinked(self):
        lock_path = self.tmp / 'held.lock'
        lock_path.write_text('pid=999 purpose=experiment\n', encoding='utf-8')
        holder = open(lock_path, 'a+')
        self._cleanup.append(holder.close)
        fcntl.flock(holder.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)

        resets = []

        def health():
            raise wd.LockBusy(lock_path, 'pid=999')

        rec = self.recover(trigger='stall', restart=False, stop_fn=lambda: None,
                           health_fn=health,
                           reset_fn=lambda: resets.append('reset') or {'ok': True})
        self.assertEqual(rec['verdict'], 'halt')
        self.assertEqual(rec['reason'], 'lock_busy')
        self.assertEqual(rec['locked_by'], 'pid=999', 'a foreign holder is reported, not killed')
        self.assertEqual(resets, [])

        with self.assertRaises(wd.LockBusy) as ctx:
            with wd.device_locks(paths=[lock_path], timeout=0.0, poll=0.01, purpose='test'):
                self.fail('a busy lock must not be acquired')
        self.assertEqual(ctx.exception.path, str(lock_path))
        self.assertIn('pid=999', ctx.exception.holder)
        self.assertTrue(lock_path.exists(), 'a busy lock file must never be removed')
        self.assertIn('pid=999', lock_path.read_text(encoding='utf-8'))

    # ------------------------------------------------------------------ 9 dry_run
    def test_dry_run_calls_no_device_step_but_still_writes_evidence(self):
        called = []

        def fake(name):
            return lambda: called.append(name) or {'ok': True}

        rec = self.recover(trigger='stall', dry_run=True, restart=True,
                           stop_fn=fake('stop'), health_fn=fake('health'),
                           reset_fn=fake('reset'), start_fn=fake('start'))
        self.assertEqual(called, [], 'dry-run must not call any injected device step')
        self.assertEqual(rec['verdict'], 'halt')
        self.assertEqual(self.state()['resets'], 0, 'a planned reset spends no budget')
        self.assertEqual(self.state()['last']['verdict'], 'halt')
        events = self.events()
        self.assertEqual(events[0]['event'], 'recover_start')
        self.assertTrue(events[0]['dry_run'])
        steps = [e for e in events if e['event'] == 'rung']
        self.assertTrue(steps)
        self.assertTrue(all(e['dry_run'] for e in steps), steps)

    # ------------------------------------------------------------------ 10 evidence contract
    def test_evidence_jsonl_is_complete_and_agrees_with_state(self):
        self.recover(trigger='stall', restart=False, stop_fn=lambda: None,
                     health_fn=lambda: {'ok': True})
        path = self.state_dir / 'watchdog.jsonl'
        lines = path.read_text(encoding='utf-8').splitlines()
        self.assertTrue(lines)
        recs = [json.loads(ln) for ln in lines]          # raises on any non-JSON line
        for rec in recs:
            self.assertIn('ts', rec)
            self.assertIn('event', rec)
            datetime.fromisoformat(rec['ts'])             # a real UTC timestamp
        names = [r['event'] for r in recs]
        self.assertEqual(names[0], 'recover_start')
        self.assertEqual(names[-1], 'recover_end')
        self.assertIn('rung', names)
        end = recs[-1]
        self.assertEqual(end['verdict'], 'recovered')
        self.assertEqual(end['verdict'], self.state()['last']['verdict'])
        self.assertEqual(end['reason'], self.state()['last']['reason'])

    # ------------------------------------------------------------------ 11 no device call
    def test_ladder_never_spawns_a_subprocess(self):
        """The guard test: wd.subprocess.run raising on any call must not disturb the ladder."""
        seq = []
        boom = AssertionError('the watchdog spawned a process in a ladder that must not')

        def health():
            seq.append('health')
            return {'ok': seq.count('health') > 1}

        with mock.patch.object(wd.subprocess, 'run', side_effect=boom) as run:
            rec = self.recover(trigger='stall', reset_cmd=['true'], restart=True,
                               unsafe_hw_reset=True, stop_fn=lambda: seq.append('stop'),
                               health_fn=health,
                               reset_fn=lambda: seq.append('reset') or {'ok': True},
                               start_fn=lambda: seq.append('start') or {'started': True})
        self.assertEqual(run.call_count, 0, 'no subprocess.run during detection or recovery')
        self.assertEqual(rec['verdict'], 'recovered')
        self.assertEqual(rec['reason'], 'rung2_hardware_reset')
        self.assertEqual(seq, ['stop', 'health', 'reset', 'health', 'start'])

    # ------------------------------------------------------------------ 12 CLI
    def test_cli_status_exits_3_and_clear_budget_zeroes_resets(self):
        hung = subprocess.run([sys.executable, str(WATCHDOG_PY), '--status',
                               '--sock', str(self.tmp / 'absent.sock')],
                              capture_output=True, text=True, timeout=120)
        self.assertEqual(hung.returncode, 3, hung.stdout + hung.stderr)
        self.assertIn('HUNG', hung.stdout)
        self.assertIn('dead', hung.stdout)

        wd.save_state(self.state_dir, {'resets': 3, 'events': 9, 'last': None})
        cleared = subprocess.run([sys.executable, str(WATCHDOG_PY), '--clear-budget',
                                  '--state-dir', str(self.state_dir)],
                                 capture_output=True, text=True, timeout=120)
        self.assertEqual(cleared.returncode, 0, cleared.stdout + cleared.stderr)
        self.assertEqual(json.loads(cleared.stdout)['cleared'], True)
        self.assertEqual(wd.load_state(self.state_dir)['resets'], 0)


@unittest.skipUnless(HEADER_OK and HAVE_GXX, 'needs g++ and rknn3_api.h to build the daemon')
class OfflineDaemonIntegrationTest(unittest.TestCase):
    """The real daemon, but only through --offline-test: protocol real, device untouched."""

    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory(prefix='rk1828-wd-int')
        self.tmp = Path(self._tmpdir.name)
        self.state_dir = self.tmp / 'state'
        self.state_dir.mkdir()
        self.sock = str(self.tmp / 'd.sock')
        self.started = []

    def tearDown(self):
        for sock in self.started:
            try:
                dm.stop(sock=sock, timeout=10)
            except Exception:                                     # noqa: BLE001 - teardown
                pass
        self._tmpdir.cleanup()

    def spawn(self):
        out = dm.start(sock=self.sock, offline=True)
        self.started.append(self.sock)
        return out

    def test_probe_real_offline_daemon_is_healthy_and_flags_offline(self):
        self.spawn()
        p = wd.probe(self.sock, timeout=10.0)
        self.assertTrue(p['healthy'], p)
        self.assertIsNone(p['trigger'])
        self.assertEqual(p['status']['offline'], '1')
        self.assertTrue(p['offline'])

    def test_sigkilled_daemon_reads_dead_then_recovers_and_restarts(self):
        self.spawn()
        self.assertTrue(wd.probe(self.sock, timeout=10.0)['healthy'])

        pids = wd.find_daemon_pids(self.sock)
        self.assertTrue(pids, 'the daemon must be findable by its own --socket argument')
        for pid in pids:
            os.kill(pid, signal.SIGKILL)

        deadline = time.time() + 15
        p = wd.probe(self.sock, timeout=1.0)
        while time.time() < deadline and p['trigger'] != 'dead':
            time.sleep(0.05)
            p = wd.probe(self.sock, timeout=1.0)
        self.assertEqual(p['trigger'], 'dead', p)
        self.assertFalse(p['healthy'])

        rec = wd.recover('dead', self.sock, state_dir=self.state_dir, restart=True, offline=True,
                         euid=0, health_fn=lambda: {'ok': True},
                         evidence=wd.Evidence(self.state_dir, echo=False))
        self.assertEqual(rec['verdict'], 'recovered', rec)
        self.assertEqual(rec['reason'], 'rung1_unprivileged_restart')
        restarted = [s for s in rec['steps'] if s.get('action') == 'start_daemon']
        self.assertTrue(restarted and restarted[0]['result']['started'])

        after = wd.probe(self.sock, timeout=15.0)
        self.assertTrue(after['healthy'], after)
        self.assertEqual(after['status']['offline'], '1', 'the restart must stay offline')


class LeadAcceptanceAdditions(unittest.TestCase):
    """Added at R6 acceptance: the two paths the generated suite left uncovered.

    run_reset() is the only real subprocess in this file, so it is exercised with harmless
    interpreters rather than the device tool, and the lock it must refuse is the tmp lock the
    module was imported with -- never /tmp/rk1828-device.lock.
    """

    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory(prefix='rk1828-wd-lead')
        self.tmp = Path(self._tmpdir.name)
        self.state_dir = self.tmp / 'state'
        self.state_dir.mkdir()

    def tearDown(self):
        self._tmpdir.cleanup()

    def test_default_ladder_stops_before_any_hardware_reset(self):
        """Rung 2 is off by default: a real drill showed it is a one-way teardown on this card."""
        resets = []
        rec = wd.recover('failed_latched', str(self.tmp / 'd.sock'), state_dir=self.state_dir,
                         restart=False, euid=0,
                         evidence=wd.Evidence(self.state_dir, echo=False),
                         stop_fn=lambda: None,
                         health_fn=lambda: {'ok': False},
                         reset_fn=lambda: resets.append('reset') or {'ok': True})
        self.assertEqual(rec['verdict'], 'halt')
        self.assertEqual(rec['reason'], 'hw_reset_disabled')
        self.assertEqual(resets, [], 'the unsafe rung must not run without the flag')
        self.assertIn('power cycle', rec['note'])
        skipped = [s for s in rec['steps'] if s.get('skipped') == 'hw_reset_disabled']
        self.assertEqual(len(skipped), 1, 'the skip must be recorded, not silent')
        self.assertEqual(wd.load_state(self.state_dir)['resets'], 0,
                         'a skipped rung spends no budget')

    def test_cli_exposes_the_unsafe_flag(self):
        out = subprocess.run([sys.executable, str(WATCHDOG_PY), '--help'],
                             capture_output=True, text=True, timeout=120)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertIn('--unsafe-hw-reset', out.stdout)
        self.assertIn('one-way teardown', out.stdout)

    def test_run_reset_records_the_exit_code_and_fails_closed(self):
        good = wd.run_reset([sys.executable, '-c', 'print("reset ok")'], lock_timeout=5)
        self.assertTrue(good['ok'], good)
        self.assertEqual(good['rc'], 0)
        self.assertIn('reset ok', ' '.join(good['output_tail']))
        bad = wd.run_reset([sys.executable, '-c', 'import sys; sys.exit(7)'], lock_timeout=5)
        self.assertFalse(bad['ok'], 'a non-zero exit is not a reset')
        self.assertEqual(bad['rc'], 7)
        self.assertIn('root-only', bad['hint'],
                      'a silent non-zero exit must say where the vendor log went')
        missing = wd.run_reset([str(self.tmp / 'no-such-reset-tool')], lock_timeout=5)
        self.assertFalse(missing['ok'])
        self.assertIn('not found', missing['error'])

    def test_run_reset_refuses_a_busy_device_lock(self):
        holder = open(wd.EXPERIMENT_LOCK, 'a+')
        try:
            fcntl.flock(holder.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            out = wd.run_reset([sys.executable, '-c', 'print("must not run")'], lock_timeout=0.3)
            self.assertFalse(out['ok'], 'a busy lock must stop the reset before it runs')
            self.assertIn('device lock busy', out['error'])
        finally:
            fcntl.flock(holder.fileno(), fcntl.LOCK_UN)
            holder.close()

    def test_supervise_stops_when_the_ladder_halts(self):
        calls = []
        with mock.patch.object(wd, 'probe', return_value={'healthy': False,
                                                          'trigger': 'stall'}), \
             mock.patch.object(wd, 'recover',
                               side_effect=lambda *a, **k: calls.append('recover') or
                               {'verdict': 'halt', 'reason': 'no_privilege'}):
            out = wd.supervise(str(self.tmp / 'none.sock'), interval=0.0, probe_timeout=0.1,
                               max_cycles=4, state_dir=self.state_dir)
        self.assertFalse(out['healthy'])
        self.assertEqual(out['recover']['reason'], 'no_privilege')
        self.assertEqual(calls, ['recover'], 'a halted ladder must stop the loop')


if __name__ == '__main__':
    unittest.main()
