"""Offline guards for the whole-program replacement path of rk1828_emit_minconv.

The layer-0 rebuild (CLAIMS C-1289/C-1291) needs three things the 18x16 conv never used:
the DPU+0x100 register group, an explicit scratch block past a long payload, and permission
to write over the vendor code while refusing to touch the image data the program reads.
These checks exercise all three on a two-event trace; no device is involved.
"""
import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))

import rk1828_layer0_replay_guard as guard
import rk1828_emit_minconv as M

VENDOR = guard.VENDOR
EMIT = os.path.join(ROOT, "tools/rk1828_emit_minconv.py")


def mini_trace():
    return {"header": {"exec_params_sub": 0x70, "sub_base": 0x930, "entry": 0xA100,
                       "version": 2, "exec_type": 1, "magic_file": 0x940},
            "trace": [{"kind": "w", "addr": 0xFFF02404, "value": 0x1000},
                      {"kind": "v", "addr": 0xFFF04100, "words": [1, 2, 3, 4]},
                      {"kind": "w", "addr": 0xFFF00808, "value": 0x18},
                      {"kind": "poll", "addr": 0x7D0}]}


class Window(unittest.TestCase):
    def test_forty_word_burst_is_refused(self):
        trace = mini_trace()
        trace["trace"] = [{"kind": "v", "addr": 0xfff04100, "words": list(range(40))}]
        with self.assertRaisesRegex(SystemExit, "exceeds measured e32,m8 VLMAX 32"):
            M.emit_body(trace, vector=True)

    def test_lut_tail_keeps_both_bursts(self):
        trace = mini_trace()
        trace["trace"] = [{"kind": "v", "addr": 0xfff04100, "words": list(range(32))},
                          {"kind": "v", "addr": 0xfff04180, "words": list(range(32, 40))}]
        body, writes, payload = M.emit_body(trace, vector=True)
        self.assertEqual(writes, 40)
        self.assertEqual(payload, list(range(40)))
        self.assertEqual(sum("vse32.v" in line for line in body), 2)
        self.assertTrue(any("384" in line for line in body))

    def test_short_payload_does_not_misalign_next_group(self):
        trace = mini_trace()
        trace["trace"] = [{"kind": "v", "addr": 0xfff04100, "words": [123]},
                          {"kind": "v", "addr": 0xfff04180, "words": list(range(8))}]
        body, writes, payload = M.emit_body(trace, vector=True)
        self.assertEqual(writes, 9)
        self.assertEqual(payload, [123, 0, 0, 0] + list(range(8)))
        self.assertTrue(any("addi  a7, a7, 12" in line for line in body))

    def test_window_is_the_measured_budget(self):
        self.assertEqual(M.CODE_REPLACE_WINDOW, (0xA110, 0x20210))
        self.assertEqual(M.CODE_REPLACE_WINDOW[1] - M.CODE_REPLACE_WINDOW[0], 90368)
        # the guard tool works in FILE coordinates, the emitter in SUB coordinates
        self.assertEqual(M.CODE_REPLACE_WINDOW[0] + 0x930, 0xAA40)
        self.assertEqual(M.CODE_REPLACE_WINDOW[1] + 0x930, guard.TABLE[0])


@unittest.skipUnless(os.path.exists(VENDOR), "reference container not present")
class ReplacementBuild(unittest.TestCase):
    def _run(self, code_sub, skip_verify, extra=None):
        d = tempfile.mkdtemp()
        tr = os.path.join(d, "trace.json")
        json.dump(mini_trace(), open(tr, "w"))
        out = os.path.join(d, "model.rknn")
        cmd = [sys.executable, EMIT, "--trace", tr, "--model", VENDOR, "--out", out,
               "--vector", "--code-sub", code_sub, "--scratch-sub", hex(int(code_sub, 0) + 0x12000),
               "--replace-code-region"]
        if skip_verify:
            cmd.append("--no-verify")
        cmd += list(extra or [])
        return subprocess.run(cmd, capture_output=True, text=True), out

    def test_group_and_placement_inside_the_window(self):
        r, out = self._run("0xaa40", True)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("code_sub=0xaa40", r.stdout)
        b = open(out, "rb").read()
        self.assertEqual(len(b), os.path.getsize(VENDOR))
        # data range untouched, program present at the entry target
        self.assertTrue(all(b[i] == open(VENDOR, "rb").read()[i]
                            for i in range(guard.TABLE[0], guard.TABLE[1])))

    def test_program_past_the_window_is_refused(self):
        r, _ = self._run("0x20100", True)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("leaves the replaceable window", r.stdout + r.stderr)

    def test_kick_delay_grows_the_program(self):
        sizes = {}
        for delay in ("0", "10"):
            r, _ = self._run("0xaa40", True,
                             extra=["--kick-delay", delay, "--poll-simple"])
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            trace = mini_trace()
            assembly, _, _, tail = M.build(trace, 0xaa40, vector=True, emit_payload=False,
                                           scratch_sub=0x1ca40, poll_simple=True,
                                           kick_delay=int(delay))
            self.assertTrue(assembly)
            sizes[delay] = tail
        self.assertLess(sizes["0"], sizes["10"])

    def test_ack_choice_changes_the_emitted_bytes(self):
        # the acknowledgement words are what hangs the device when written together
        # (C-1294), so the three choices must be genuinely different programs
        import re
        sizes = {}
        for ack in ("none", "pc40", "pc804", "both"):
            r, out = self._run("0xaa40", True, extra=["--runtime-branch", "--ack", ack])
            self.assertEqual(r.returncode, 0, ack + ": " + r.stdout + r.stderr)
            m = re.search(r"bytes=(\d+)", r.stdout)
            self.assertIsNotNone(m, ack + ": " + r.stdout)
            sizes[ack] = int(m.group(1))
        self.assertLess(sizes["none"], sizes["pc40"])
        self.assertLess(sizes["none"], sizes["pc804"])
        self.assertLess(sizes["pc804"], sizes["both"])


    def test_keep_entry_leaves_the_header_field(self):
        # C-1604/C-1608: some containers boot through their own stub, so the entry
        # must stay the vendor's; only the whole-program path may rewrite it.
        r, out = self._run("0xaa40", True, extra=["--keep-entry"])
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        b = open(out, "rb").read()
        magic = b.find(b"NNRV")
        self.assertEqual(struct.unpack_from("<I", b, magic + 0x08)[0], 0xA100)

    def test_default_still_rewrites_the_entry(self):
        r, out = self._run("0xaa40", True)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        b = open(out, "rb").read()
        magic = b.find(b"NNRV")
        self.assertEqual(struct.unpack_from("<I", b, magic + 0x08)[0], 0xAA30)


if __name__ == "__main__":
    unittest.main()
