#!/usr/bin/env python3
"""Regression for the image-base / mailbox readout (reviewer R26 P2, claim U-23).

U-23 happened because the probe's `auipc` was the *fifth* instruction while its delta was
computed as if the anchor sat at `code_sub`: every pointer came out 16 bytes high, the
exec_params load hit address 0, and ten zeros were written into an unrelated tensor.  Zeros
look like a result, so nothing failed loudly.

The rewrite therefore has exactly one `auipc`, as the FIRST instruction, and a build-time
self-check that replays the *emitted bytes* (capstone) symbolically -- each register becomes
`coef*image_base + constant` -- and refuses to produce a model unless every pointer lands
where the plan says:

  * the anchor is at `code_sub` with imm 0 and is the first instruction;
  * the output-pointer load is read at `exec_params + io_off`;
  * the code-word reads are plain ABSOLUTE addresses at sub offsets 0/4/16/last;
  * the mailbox is reached image-relative at `image_base + 0x10/0x1C/0x20/0x2C` while the
    twin words are read at absolute `0x10/0x1C/0x20/0x2C`;
  * the sentinel is stored through `image_base + scratch_sub` and read back twice (relative
    echo + absolute alias probe);
  * every dump word goes through the tensor pointer at 4-byte stride, then `PC+0x60 = 1`.
"""
import json
import os
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))

import rk1828_readout_base as rb      # noqa: E402

CODE = 0x1502C
EP = 0x70
IO = 0x90
SCRATCH = 0x1802C


class ReadoutBaseTests(unittest.TestCase):
    def _built(self, code=CODE, ep=EP, io=IO, scratch=SCRATCH, first_nop=False):
        prog, meta = rb.build(code, ep, io, scratch, first_nop)
        v = rb.check(prog, code, ep, io, scratch, meta["plan"], meta["last_word_addr"])
        return prog, meta, v

    def test_selfcheck_passes_and_shape(self):
        prog, meta, v = self._built()
        self.assertEqual(len(prog) % 4, 0)
        self.assertEqual(v["n_insn"], len(prog) // 4)
        self.assertEqual(v["n_words"], 21)
        self.assertEqual(v["anchors"][0]["pc"], CODE)
        self.assertEqual(v["anchors"][0]["imm"], 0)
        self.assertEqual(v["tensor_store_offsets"], list(range(0, 84, 4)))

    def test_alternate_geometry_also_passes(self):
        code, ep, io, scratch = 0x16000, 0x80, 0x88, 0x19000
        prog, meta, v = self._built(code, ep, io, scratch)
        self.assertEqual(v["anchors"][0]["pc"], code)
        self.assertEqual(v["loads"][0], ("rel", ep + io))

    def test_anchor_not_first_is_rejected(self):
        """The exact U-23 shape (a nop before the anchor) must never reach a model."""
        prog, meta = rb.build(CODE, EP, IO, SCRATCH, True)
        with self.assertRaises(rb.SelfCheckError) as cm:
            rb.check(prog, CODE, EP, IO, SCRATCH, meta["plan"], meta["last_word_addr"])
        self.assertIn("anchor", str(cm.exception))

    def test_wrong_code_sub_is_rejected(self):
        """A delta computed for one placement but emitted at another is caught from bytes."""
        prog, meta = rb.build(CODE, EP, IO, SCRATCH)
        with self.assertRaises(rb.SelfCheckError):
            rb.check(prog, CODE + 4, EP, IO, SCRATCH, meta["plan"], meta["last_word_addr"])

    def test_relative_mailbox_not_absolute(self):
        """The mailbox words must be reached through the anchor, not as absolute literals."""
        prog, meta, v = self._built()
        rel = [e for e in v["loads"] if e[0] == "rel"]
        self.assertIn(("rel", (EP + IO) & 0xFFFFFFFF), rel)          # tensor pointer
        for off in (0x10, 0x1C, 0x20, 0x2C):
            self.assertIn(("rel", off), rel)
        abses = {e[1] for e in v["loads"] if e[0] == "abs"}
        for off in (0x10, 0x1C, 0x20, 0x2C, 0x04, 0x70, SCRATCH):
            self.assertIn(off, abses)
        for i, off in enumerate((0, 4, 16)):
            self.assertIn(CODE + off, abses)
        self.assertIn(CODE + len(prog) - 4, abses)                  # last code word

    def test_sentinel_written_relative_and_probed_absolute(self):
        prog, meta, v = self._built()
        sent = [s for s in v["stores"] if s["src_const"] == hex(rb.SENTINEL)]
        self.assertEqual(len(sent), 1)
        self.assertEqual(sent[0]["eff"], ("rel", SCRATCH))

    def test_offline_expectations_cover_code_words(self):
        prog, meta, _ = self._built()
        words = [w for w in rb.expected_words(meta["plan"], CODE, SCRATCH,
                                             meta["last_word_addr"], prog) if w["i"] is not None]
        by = {w["tag"]: w for w in words if w["tag"]}
        self.assertEqual(len(words), 21)
        self.assertEqual(by["base"]["i"], 0)                        # measured base comes first
        for k, off in enumerate((0, 4, 16, len(prog) - 4)):
            self.assertEqual(by["code%d" % k]["expect"],
                             hex(int.from_bytes(prog[off:off + 4], "little")))
        self.assertEqual(by["sentinel_echo"]["expect"], hex(rb.SENTINEL))
        self.assertEqual(by["abs_scratch"]["expect"], hex(rb.SENTINEL))
        self.assertEqual(by["alive"]["expect"], hex(rb.ALIVE))
        self.assertEqual(by["pad"]["expect"], "0x0")

    def test_analyze_recovers_fp16_packed_words(self):
        """The tensor is FP16, so one u32 word lands in two elements; the analysis must undo
        that packing, and it must flag NaN/Inf halves instead of trusting them."""
        import numpy as np
        prog, meta, _ = self._built()
        words = [w for w in rb.expected_words(meta["plan"], CODE, SCRATCH,
                                             meta["last_word_addr"], prog) if w["i"] is not None]
        by = {w["tag"]: w["i"] for w in words if w["tag"]}
        vals = [0] * 21
        vals[by["code0"]], vals[by["code1"]] = 0x80100005, 0x00030067   # denormal halves
        vals[by["base"]] = 0x10000000                                   # a NON-zero base
        vals[by["sentinel_echo"]] = rb.SENTINEL                         # the write itself worked
        vals[by["abs_scratch"]] = 0                                     # ... and did not alias
        vals[by["alive"]] = rb.ALIVE
        vals[by["pad"]] = 0x7C007C00                        # inf halves: flagged, not trusted
        arr = np.zeros(42, dtype=np.uint16)
        for w, val in zip(words, vals):
            arr[2 * w["i"]] = val & 0xFFFF
            arr[2 * w["i"] + 1] = (val >> 16) & 0xFFFF
        d = tempfile.mkdtemp()
        npy = os.path.join(d, "o.npy")
        np.save(npy, arr.view(np.float16).astype(np.float32).reshape(1, 42))
        bj = os.path.join(d, "b.json")
        json.dump({"dump_words": words}, open(bj, "w"))
        aj = os.path.join(d, "a.json")
        self.assertEqual(rb.analyze(npy, bj, aj), 0)
        rep = json.load(open(aj))
        self.assertEqual(rep["dump"][str(by["code0"])], hex(0x80100005))
        self.assertEqual(rep["dump"][str(by["code1"])], hex(0x00030067))
        self.assertEqual(rep["dump"][str(by["sentinel_echo"])], hex(rb.SENTINEL))
        self.assertEqual(rep["dump"][str(by["alive"])], hex(rb.ALIVE))
        self.assertIn(by["pad"], rep["verdict"]["unreliable"])
        self.assertNotIn(by["code0"], rep["verdict"]["unreliable"])
        self.assertIn("image_base_measured", rep["verdict"])


class ReadoutPatchTests(unittest.TestCase):
    """End-to-end offline patch: magic-relative entry, zero-run refusal, hash record."""

    def _fake_container(self, magic=0x9F0, size=0x20000):
        data = bytearray(size)
        data[magic:magic + 4] = b"NNRV"
        return data

    def _run(self, model, out, rec, extra=()):
        return subprocess.run([sys.executable, os.path.join(ROOT, "tools", "rk1828_readout_base.py"),
                               "--model", model, "--out", out, "--json", rec] + list(extra),
                              capture_output=True, text=True)

    def test_patch_writes_magic_relative_entry(self):
        d = tempfile.mkdtemp()
        model, out, rec = (os.path.join(d, n) for n in ("m.rknn", "p.rknn", "b.json"))
        data = self._fake_container()
        open(model, "wb").write(bytes(data))
        r = self._run(model, out, rec)
        self.assertEqual(r.returncode, 0, r.stderr[-800:])
        j = json.load(open(rec))
        self.assertEqual(j["self_check"], "pass")
        self.assertEqual(j["entry"]["entry_base"], "0x10")
        self.assertEqual(j["entry"]["new"], hex(CODE - 0x10))
        patched = open(out, "rb").read()
        prog_off = j["sub_base"] and int(j["code_file"], 16)
        self.assertEqual(patched[prog_off:prog_off + 4],
                         int(j["code_words"][0], 16).to_bytes(4, "little"))

    def test_nonzero_target_region_is_refused(self):
        d = tempfile.mkdtemp()
        model, out, rec = (os.path.join(d, n) for n in ("m.rknn", "p.rknn", "b.json"))
        data = self._fake_container()
        data[0x9E0 + CODE] = 0x7F
        open(model, "wb").write(bytes(data))
        r = self._run(model, out, rec)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("zero-filled", r.stderr)
        self.assertFalse(os.path.exists(out))


if __name__ == "__main__":
    unittest.main()
