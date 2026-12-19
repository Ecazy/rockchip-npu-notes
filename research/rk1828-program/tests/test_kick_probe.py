#!/usr/bin/env python3
"""Regressions for the kick-probe emitter (emit_own_program.build_kick_probe).

Two properties kept breaking during rounds 19-26 and are pinned here:

1. the artifact must decode completely (no unknown instruction) and must end with the
   completion store (`sw ... 96(t0)` = PC+0x60) followed by a spin -- an artifact that
   cannot be decoded end-to-end silently swallows the rest of the program;
2. the scalar and the block-burst forms must produce the SAME write stream for the same
   plan.  That equality is the basis of C-836 ("form is not the differentiator") and was
   only ever checked by hand.
"""
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import emit_own_program as E
import rk1828_emulate as emu
import rk1828_retarget as rt

SUB_OFF = 0x9E0
CODE_SUB = 0x10000

PLAN = [
    {"kind": "w", "addr": 0xFFF01010, "value": 0x7007},
    {"kind": "v", "addr": 0xFFF01020, "words": [1, 2, 3, 4, 5, 6, 7, 8]},
    {"kind": "w", "addr": 0xFFF0106C, "src": {"slot": "io_addr0", "addend": 0}, "value": 0},
    {"kind": "w", "addr": 0xFFF04030, "value": 0x1234},
    {"kind": "w", "addr": 0xFFF00808, "value": 0x18},
]


class KickProbeArtifactTest(unittest.TestCase):
    def _artifact(self, **kw):
        """Build the probe into a zero-filled donor image and return its path."""
        dst = bytearray(0x40000)
        prog = E.build_kick_probe(CODE_SUB, 0x60, 0x90, PLAN, **kw)
        off = SUB_OFF + CODE_SUB
        dst[off:off + len(prog)] = prog
        fd, path = tempfile.mkstemp(suffix=".rknn")
        with os.fdopen(fd, "wb") as fh:
            fh.write(bytes(dst))
        self.addCleanup(os.unlink, path)
        return path

    def test_decodes_completely_and_ends_with_completion_and_spin(self):
        path = self._artifact(samples=4, summary=True)
        data = open(path, "rb").read()
        asm, insns = rt.disassemble(path, SUB_OFF + CODE_SUB, len(data))
        unknown = [i for i in insns if i.get("unknown")]
        self.assertEqual(unknown, [], "artifact contains undecodable instructions")
        tail = [(i["mnemonic"], i["ops"]) for i in insns[-2:]]
        self.assertEqual(tail[0][0], "sw", "last but one instruction must be the completion store: %r" % (tail,))
        self.assertIn("96", tail[0][1].replace(" ", ""), "completion store must target PC+0x60: %r" % (tail,))
        self.assertEqual(tail[1][0], "j", "the program must spin, not fall through: %r" % (tail,))

    def test_scalar_and_block_forms_emit_the_same_write_stream(self):
        def stream(**kw):
            path = self._artifact(samples=4, summary=True, **kw)
            data = open(path, "rb").read()
            _, insns = rt.disassemble(path, SUB_OFF + CODE_SUB, len(data))
            e = emu.Emu(data, SUB_OFF + CODE_SUB, 200000, {i["pc"]: i for i in insns})
            ep = SUB_OFF + 0x60
            e.dev = {k: v for k, v in e.dev.items() if k < 0x100}
            e.dev.update({ep + o: v for o, v in emu.EXEC_PARAMS_SENTINELS})
            while e.steps < 200000:
                if not e.step():
                    break
            out = []
            for x in e.trace:
                if x.get("kind") == "v":
                    for i, w in enumerate(x.get("words") or ()):
                        out.append((x["addr"] + 4 * i, w))
                elif x.get("kind") == "w":
                    out.append((x["addr"], x.get("value")))
            return out

        scalar = stream()
        block = stream(block_bursts=True)
        self.assertTrue(scalar, "scalar form produced no writes")
        self.assertEqual(len(scalar), len(block),
                         "form changed the number of writes: %d vs %d" % (len(scalar), len(block)))
        diffs = [(i, a, b) for i, (a, b) in enumerate(zip(scalar, block)) if a != b]
        self.assertEqual(diffs[:5], [], "scalar and block forms disagree: %r" % (diffs[:5],))


if __name__ == "__main__":
    unittest.main()