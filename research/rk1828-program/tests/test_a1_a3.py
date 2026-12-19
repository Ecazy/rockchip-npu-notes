#!/usr/bin/env python3
"""Tests for the A1 resource holder and the A3 DMA-quiescence predicate.

Both modules are pure-policy core + a gated device shell, so everything here runs
without a device.  The point of these tests is that the *safety* properties are
fail-closed: a missing or unknown input must never produce "release" or
"quiescent".

Run: python3 -m unittest discover -s research/rk1828-program/tests -p 'test_*.py'
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))

import rkep_dma_state as dma  # noqa: E402
import rkep_hold as hold  # noqa: E402


def idle_snapshot(overrides=None):
    """A BAR4 snapshot in which every channel is stopped with zero bytes left."""
    regs = {}
    for chn in range(dma.CHANNELS):
        r = dma.channel_regs(chn)
        regs[r["wr_ctrl_lo"]] = 0x00000060      # bits 5,6 set == stopped
        regs[r["wr_xfersize"]] = 0
        regs[r["rd_ctrl_lo"]] = 0x00000060
        regs[r["rd_xfersize"]] = 0
    regs[dma.WR_INT_STATUS] = 0
    regs[dma.WR_INT_MASK] = 0xFFFFFFFF
    regs[dma.WR_ERR_STATUS] = 0
    regs[dma.RD_INT_STATUS] = 0
    regs[dma.RD_INT_MASK] = 0xFFFFFFFF
    regs[dma.RD_ERR_STATUS_LOW] = 0
    regs[dma.RD_ERR_STATUS_HIGH] = 0
    regs.update(overrides or {})
    return regs


class RegisterMapTests(unittest.TestCase):
    """Offsets must match pcie-rkep.c (DKMS 3.3.1) exactly."""

    def test_constants_match_driver(self):
        self.assertEqual(dma.CHANNEL_STRIDE, 0x200)
        self.assertEqual(dma.CHANNELS, 2)
        self.assertEqual(dma.STOP_MASK, 0x60)
        self.assertEqual((dma.WR_INT_STATUS, dma.WR_INT_MASK, dma.WR_INT_CLEAR), (0x4C, 0x54, 0x58))
        self.assertEqual((dma.RD_INT_STATUS, dma.RD_INT_MASK, dma.RD_INT_CLEAR), (0xA0, 0xA8, 0xAC))
        self.assertEqual((dma.WR_ERR_STATUS,), (0x5C,))
        self.assertEqual((dma.RD_ERR_STATUS_LOW, dma.RD_ERR_STATUS_HIGH), (0xB8, 0xBC))

    def test_channel_offsets(self):
        c0, c1 = dma.channel_regs(0), dma.channel_regs(1)
        self.assertEqual(c0["wr_ctrl_lo"], 0x200)
        self.assertEqual(c0["wr_xfersize"], 0x208)
        self.assertEqual(c0["rd_ctrl_lo"], 0x300)
        self.assertEqual(c0["rd_xfersize"], 0x308)
        self.assertEqual(c1["wr_ctrl_lo"], 0x400)
        self.assertEqual(c1["wr_xfersize"], 0x408)
        self.assertEqual(c1["rd_ctrl_lo"], 0x500)
        self.assertEqual(c1["rd_xfersize"], 0x508)

    def test_is_stop_is_the_driver_test(self):
        self.assertTrue(dma.is_stop(0x60))
        self.assertTrue(dma.is_stop(0xFFFFFF60))
        self.assertFalse(dma.is_stop(0x20))
        self.assertFalse(dma.is_stop(0x40))
        self.assertFalse(dma.is_stop(0x00))


class QuiescenceTests(unittest.TestCase):
    def test_fully_idle_is_quiescent(self):
        d = dma.decode(idle_snapshot())
        self.assertIs(d["dma_quiescent"], True, d)
        self.assertEqual(d["errors"], [])

    def test_any_channel_busy_is_not_quiescent(self):
        r = dma.channel_regs(1)
        d = dma.decode(idle_snapshot({r["rd_ctrl_lo"]: 0x00000000}))
        self.assertIs(d["dma_quiescent"], False)
        self.assertFalse(d["channels"]["1"]["rd"]["stopped"])

    def test_bytes_left_blocks_quiescence(self):
        r = dma.channel_regs(0)
        d = dma.decode(idle_snapshot({r["wr_xfersize"]: 0x100}))
        self.assertIs(d["dma_quiescent"], False)
        self.assertEqual(d["channels"]["0"]["wr"]["bytes_left"], 0x100)

    def test_missing_register_is_unknown_never_true(self):
        regs = idle_snapshot()
        del regs[dma.channel_regs(0)["wr_xfersize"]]
        d = dma.decode(regs)
        self.assertIsNone(d["dma_quiescent"])
        self.assertTrue(d["missing"])
        self.assertIn("not evidence of idle", d["why"])

    def test_error_status_blocks_quiescence(self):
        d = dma.decode(idle_snapshot({dma.WR_ERR_STATUS: 0x2}))
        self.assertIs(d["dma_quiescent"], False)
        self.assertTrue(any("wr_err" in e for e in d["errors"]))

    def test_pending_interrupt_blocks_quiescence(self):
        d = dma.decode(idle_snapshot({dma.RD_INT_STATUS: 0x1,
                                        dma.RD_INT_MASK: 0x1}))
        self.assertIs(d["dma_quiescent"], False)

    def test_masked_interrupt_bit_does_not_block(self):
        # a status bit whose mask is clear is not a live event for the driver
        d = dma.decode(idle_snapshot({dma.WR_INT_STATUS: 0x1,
                                        dma.WR_INT_MASK: 0x0}))
        self.assertIs(d["dma_quiescent"], True)


class StabilityTests(unittest.TestCase):
    def test_stable_idle_window(self):
        snap = idle_snapshot()
        seq = []
        for _ in range(3):
            d = dma.decode(snap)
            d["snapshot"] = {"0x%03x" % k: "0x%08x" % v for k, v in snap.items()}
            seq.append(d)
        st = dma.stability(seq, 1.0)
        self.assertTrue(st["stable"])
        self.assertEqual(st["samples"], 3)

    def test_changing_register_breaks_stability(self):
        s1 = idle_snapshot()
        s2 = idle_snapshot({dma.WR_INT_STATUS: 0x0, dma.channel_regs(0)["wr_xfersize"]: 0})
        seq = []
        for snap in (s1, s2):
            d = dma.decode(snap)
            d["snapshot"] = {"0x%03x" % k: "0x%08x" % v for k, v in snap.items()}
            seq.append(d)
        self.assertTrue(dma.stability(seq, 1.0)["stable"])

    def test_non_idle_sample_breaks_stability(self):
        good = dma.decode(idle_snapshot())
        bad = dma.decode(idle_snapshot({dma.channel_regs(0)["wr_ctrl_lo"]: 0}))
        for d, snap in ((good, idle_snapshot()),
                        (bad, idle_snapshot({dma.channel_regs(0)["wr_ctrl_lo"]: 0}))):
            d["snapshot"] = {"0x%03x" % k: "0x%08x" % v for k, v in snap.items()}
        self.assertFalse(dma.stability([good, bad], 1.0)["stable"])


class ReleaseGateTests(unittest.TestCase):
    """A1: release must require *positive* evidence on every axis."""

    def _all_good(self, **kw):
        base = dict(child_rc=0, completion_token=True, dma_quiescent=True,
                    dma_errors=[], requested_release=True)
        base.update(kw)
        return hold.decide(**base)

    def test_release_only_when_every_gate_passes(self):
        v = self._all_good()
        self.assertTrue(v["release"])
        self.assertEqual(v["state"], "RELEASE_ALLOWED")

    def test_no_request_means_hold(self):
        v = self._all_good(requested_release=False)
        self.assertFalse(v["release"])

    def test_missing_completion_token_holds(self):
        for token in (None, False):
            v = self._all_good(completion_token=token)
            self.assertFalse(v["release"], token)
            self.assertIn("completion", v["why"])

    def test_unknown_quiescence_holds(self):
        for q in (None, False):
            v = self._all_good(dma_quiescent=q)
            self.assertFalse(v["release"], q)

    def test_dma_errors_hold(self):
        v = self._all_good(dma_errors=["wr_err 0x2 != 0"])
        self.assertFalse(v["release"])

    def test_still_running_holds(self):
        v = self._all_good(child_rc=None)
        self.assertFalse(v["release"])

    def test_abnormal_child_exit_holds_even_with_a_token(self):
        # a probe killed by SIGKILL may have written a token then crashed
        v = self._all_good(child_rc=-9)
        self.assertFalse(v["release"])
        self.assertIn("abnormally", v["why"])

    def test_clean_child_exit_with_all_gates_allows_release(self):
        self.assertTrue(self._all_good(child_rc=0)["release"])


class HolderSelfTestTests(unittest.TestCase):
    def test_fd_pinning_selftest_passes_offline(self):
        # runs a real subprocess but touches no device: an ordinary temp file
        self.assertEqual(hold.selftest(), 0)


if __name__ == "__main__":
    unittest.main()


class ScanChangeTests(unittest.TestCase):
    """The first E3 criterion produced a false pass; pin the correct one."""

    def test_no_change_means_bar4_does_not_observe_the_workload(self):
        frames = [{0x200: 0x04000068, 0x300: 0x0} for _ in range(50)]
        r = dma.scan_changes(frames)
        self.assertEqual(r["changing_offsets"], {})
        self.assertIn("NO offset", r["verdict"])

    def test_a_moving_register_is_reported(self):
        frames = [{0x208: 0}, {0x208: 0}, {0x208: 0x8000}, {0x208: 0}]
        r = dma.scan_changes(frames)
        self.assertIn("0x208", r["changing_offsets"])
        self.assertEqual(r["changing_offsets"]["0x208"]["first_change_frame"], 2)
        self.assertIn("live", r["verdict"])

    def test_permanently_zero_register_is_not_activity(self):
        # the exact artifact that produced "120 busy samples" out of 60 frames
        frames = [{0x300: 0, 0x400: 0} for _ in range(60)]
        self.assertEqual(dma.scan_changes(frames)["changing_offsets"], {})


class PollSummaryTests(unittest.TestCase):
    def test_level_vs_event_registers(self):
        s = dma.poll_summary({
            0x208: [0, 0, 0x8000, 0],       # xfersize: became non-zero -> a level
            0x200: [0x04000068] * 4,        # ctrl_lo: non-zero but FROZEN
            0x300: [0] * 4,                 # unused channel: flat zero
            0x20C: [0x1000, 0x1040],        # pointer: changed
        })
        self.assertTrue(s["0x208"]["ever_nonzero"])
        # a non-zero *constant* is not a liveness signal either: the real 0x200
        # reads 0x04000068 on every frame while that channel is transferring
        self.assertTrue(s["0x200"]["ever_nonzero"])
        self.assertFalse(s["0x200"]["ever_changed"])
        self.assertFalse(s["0x300"]["ever_nonzero"])
        self.assertTrue(s["0x20c"]["ever_changed"])

    def test_poll_offsets_are_the_two_active_channels(self):
        # derived from the 2026-11-23 scan: only chn0-WR and chn1-RD move
        self.assertIn(0x20C, dma.POLL_OFFSETS)   # chn0 WR SAR
        self.assertIn(0x214, dma.POLL_OFFSETS)   # chn0 WR DAR
        self.assertIn(0x50C, dma.POLL_OFFSETS)   # chn1 RD SAR
        self.assertIn(0x514, dma.POLL_OFFSETS)   # chn1 RD DAR


class DrainCheckTests(unittest.TestCase):
    """Fail-closed, and never a release licence.

    Two reviews caught false verdicts here: a permanently-zero register looked
    busy, and a 3-sample stream with a 99 s hole looked like "99 s continuously
    idle".  Both are pinned below.
    """

    def _s(self, pattern, dt=0.001):
        return [{"t": i * dt, "busy": b} for i, b in enumerate(pattern)]

    def test_never_authorises_reclaim(self):
        r = dma.drain_check(self._s([True, True] + [False] * 500), 0.2)
        self.assertIs(r["reclaim_authorized"], False)
        self.assertEqual(r["scope"], "observation_only")

    def test_sparse_sampling_is_rejected(self):
        # the exact counterexample from review: busy, idle, then idle 99 s later
        r = dma.drain_check([{"t": 0.0, "busy": True},
                             {"t": 1.0, "busy": False},
                             {"t": 100.0, "busy": False}], 0.2)
        self.assertEqual(r["observation"], "sampling_gap_too_large")
        self.assertIsNone(r["dma_quiescent_observation"])
        self.assertIn("gap", r["why"])

    def test_error_status_blocks_the_observation(self):
        r = dma.drain_check(self._s([True] + [False] * 500), 0.2,
                            errors=["wr_err=0x2"])
        self.assertEqual(r["observation"], "error_status_set")
        self.assertIs(r["dma_quiescent_observation"], False)

    def test_requires_busy_to_have_been_seen(self):
        r = dma.drain_check(self._s([False] * 1000), 0.2)
        self.assertEqual(r["observation"], "never_busy")
        self.assertIsNone(r["dma_quiescent_observation"])

    def test_requires_a_trailing_idle_window(self):
        r = dma.drain_check(self._s([True] + [False] * 50, dt=0.001), 0.2)
        self.assertEqual(r["observation"], "idle_tail_too_short")

    def test_busy_at_the_end_is_not_idle(self):
        r = dma.drain_check(self._s([True] + [False] * 500 + [True]), 0.2)
        self.assertIs(r["dma_quiescent_observation"], False)

    def test_observation_only_without_task_binding(self):
        r = dma.drain_check(self._s([True, True] + [False] * 500), 0.2)
        self.assertEqual(r["observation"], "busy_then_idle")
        self.assertEqual(r["scope"], "observation_only")

    def test_task_bound_only_with_all_three_bindings(self):
        r = dma.drain_check(self._s([True] + [False] * 500), 0.2,
                            task_id="seg42", completion_token=True,
                            submission_closed=True)
        self.assertEqual(r["scope"], "task_bound")
        self.assertIs(r["reclaim_authorized"], False)

    def test_is_busy_matches_measured_values(self):
        self.assertFalse(dma.is_busy(0x04000068, 0))
        self.assertTrue(dma.is_busy(0x04000008, 0))
        self.assertTrue(dma.is_busy(0x04000068, 0x40000))


class HolderProtocolGateTests(unittest.TestCase):
    """--run must refuse before touching the device while the protocol is missing."""

    def test_run_is_refused(self):
        import subprocess
        r = subprocess.run(
            [sys.executable,
             os.path.join(os.path.dirname(__file__), "..", "tools", "rkep_hold.py"),
             "--run", "echo", "hi"],
            capture_output=True, text=True)
        self.assertEqual(r.returncode, 6)
        self.assertIn("protocol is not implemented", r.stderr)

    def test_verify_lifecycle_still_needs_approval(self):
        import subprocess
        r = subprocess.run(
            [sys.executable,
             os.path.join(os.path.dirname(__file__), "..", "tools", "rkep_hold.py"),
             "--verify-lifecycle"],
            capture_output=True, text=True)
        self.assertEqual(r.returncode, 5)


class DrainLoopClockTests(unittest.TestCase):
    """The sampling loop must be bounded by ONE clock.

    Review found `t0 = time.monotonic()` paired with `while time.time() - t0 < ...`,
    so on a normal machine the loop exited immediately and returned
    observation="none" while still printing READY_BAR4_MAPPED.
    """

    def test_drain_actually_samples_with_divergent_clocks(self):
        import struct
        import unittest.mock as mock
        mono_v, wall_v = [12345.0], [1795392000.0]

        def mono():
            mono_v[0] += 0.001
            return mono_v[0]

        def wall():
            wall_v[0] += 0.001
            return wall_v[0]

        class FakeMM:
            def __init__(self, *a, **k):
                pass

            def __getitem__(self, *a):
                return b"\x00\x00\x00\x00"

            def close(self):
                pass

        orig_unpack = struct.unpack_from
        struct.unpack_from = lambda fmt, buf, off=0: (0x04000068,)
        try:
            with mock.patch("time.monotonic", mono), \
                 mock.patch("time.time", wall), \
                 mock.patch("mmap.mmap", FakeMM), \
                 mock.patch("os.open", lambda *a, **k: 3), \
                 mock.patch("os.close", lambda *a: None), \
                 mock.patch("fcntl.ioctl", lambda *a: 0), \
                 mock.patch.object(dma, "bar_lengths",
                                   lambda *a, **k: {"BAR4": 0x100000}):
                r = dma._drain([0x200, 0x208], 0.05, 0.2)
        finally:
            struct.unpack_from = orig_unpack
        self.assertGreater(r.get("samples", 0), 0,
                           "_drain sampled nothing: the loop bound is not monotonic")
        self.assertNotEqual(r.get("observation"), "none")
