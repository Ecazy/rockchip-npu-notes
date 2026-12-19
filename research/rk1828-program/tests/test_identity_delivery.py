"""The identity-delivery contract, as a regression test (C-455/C-456).

These cases pin the properties that make the transform reusable instead of a per-model hack:
the result must not depend on the node count, the op, the output width or the copy count, and the
tool must REFUSE plans whose compute count it cannot know rather than guessing.
"""
import json
import subprocess
import sys
import unittest
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "tools"))
import rk1828_identity_delivery as ident  # noqa: E402

WORK = BASE / "results/2026-12-05-layer-restore/work"
ALIGN = BASE / "results/2026-12-05-numeric-convention/align-pad/wider"


def load(name):
    p = WORK / name / "plan.json"
    if not p.exists():
        raise unittest.SkipTest("archived plan missing: %s" % p)
    return json.loads(p.read_text())


class IdentityDelivery(unittest.TestCase):
    def test_one_node(self):
        trace, rep = ident.transform(load("mul576"))
        self.assertEqual(rep["nodes_kept"], 1)
        self.assertEqual(rep["staging_dropped"], 3)
        self.assertEqual(rep["copies"], 3)
        self.assertEqual(rep["chunk"], 131072)
        self.assertEqual(rep["write_offsets"], [0, 131072, 262144])
        self.assertEqual(rep["instances_after"], 5)
        self.assertEqual(len(ident.instances(trace)), 5)

    def test_eleven_nodes(self):
        p = BASE / "results/2026-12-04-fuse-exp/plan-b.json"
        if not p.exists():
            self.skipTest("plan-b missing")
        trace, rep = ident.transform(json.loads(p.read_text()))
        self.assertEqual(rep["nodes_kept"], 11)
        self.assertEqual(rep["staging_dropped"], 3)
        self.assertEqual(rep["instances_after"], 15)
        # the delivery parameters are identical to the one-node case
        one = ident.transform(load("mul576"))[1]
        self.assertEqual(rep["chunk"], one["chunk"])
        self.assertEqual(rep["write_offsets"], one["write_offsets"])

    def test_seven_copies(self):
        trace, rep = ident.transform(load("mul1536"))
        self.assertEqual(rep["copies"], 7)
        self.assertEqual(rep["chunk"], 131072)
        self.assertEqual(rep["write_offsets"][-1], 6 * 131072)

    def test_conv_producer_with_explicit_nodes(self):
        plan = load("nk0")
        self.assertNotIn("n_nodes", plan.get("fuse") or {})
        trace, rep = ident.transform(plan, 1)
        self.assertEqual(rep["copies"], 2)
        self.assertEqual(rep["producer_addend"], 322560)

    def test_refuses_without_a_compute_count(self):
        with self.assertRaises(SystemExit):
            ident.transform(load("nk0"), 0)

    def test_refuses_an_implausible_count(self):
        plan = load("nk0")
        with self.assertRaises(SystemExit):
            ident.transform(plan, 11)


class WidenContract(unittest.TestCase):
    """The widening contract: same program, same write stream, tail never written."""

    def test_archived_pair_passes(self):
        narrow, wide = ALIGN / "narrow", ALIGN / "wide"
        if not (narrow / "model.rknn").exists() or not (wide / "model.rknn").exists():
            self.skipTest("archived widen pair missing")
        r = subprocess.run([sys.executable, str(BASE / "tools/rk1828_widen_check.py"),
                            "--narrow", str(narrow), "--wide", str(wide),
                            "--narrow-bytes", "156800"],
                           capture_output=True, text=True, timeout=900)
        self.assertEqual(r.returncode, 0, msg=(r.stdout or "") + (r.stderr or ""))
        self.assertIn("WIDEN CONTRACT: PASS", r.stdout)


class TransformIsSurgical(unittest.TestCase):
    """The transform must not touch a single compute instance or the tail: it only drops staging
    and retargets the io copies' read pointers.  Any other change would make the contract unsafe."""

    @staticmethod
    def _flat(inst):
        w = []
        for e in inst:
            if e.get("kind") == "w":
                w.append((e["addr"], e.get("value"), (e.get("src") or {}).get("addend")))
            elif e.get("kind") in ("v", "v16", "v8"):
                st = 4 if e["kind"] == "v" else (2 if e["kind"] == "v16" else 1)
                for i, x in enumerate(e.get("words") or []):
                    w.append((e["addr"] + st * i, x, None))
        return w

    def _check(self, plan, nodes=None):
        orig = ident.instances(plan["trace"])
        trace, rep = ident.transform(plan, nodes or 0)
        new = ident.instances(trace)
        n = rep["nodes_kept"]
        for i in range(n):
            self.assertEqual(self._flat(orig[i]), self._flat(new[i]),
                             "compute instance %d changed" % i)
        # the tail instance is preserved verbatim
        self.assertEqual(self._flat(orig[-1]), self._flat(new[-1]))
        # only the io copies' read pointer differs
        for k in range(rep["copies"]):
            o = self._flat(orig[n + rep["staging_dropped"] + k])
            t = self._flat(new[n + k])
            diff = [(x, y) for x, y in zip(o, t) if x != y]
            self.assertLessEqual(len(diff), 1, "copy %d changed more than its read pointer" % k)

    def test_mul576(self):
        self._check(load("mul576"))

    def test_plan_b(self):
        p = BASE / "results/2026-12-04-fuse-exp/plan-b.json"
        if not p.exists():
            self.skipTest("plan-b missing")
        self._check(json.loads(p.read_text()))

    def test_nk0(self):
        self._check(load("nk0"), 1)


class SourceSpanInvariant(unittest.TestCase):
    """Every delivery copy's source range must lie inside the producer's own span (C-466/C-467).

    The broken build grafted a wider plan's 3-copy stage onto a producer that wrote only
    156800 B, so copies 2 and 3 read past it -- that is the 14.88 numeric failure.  The fixed
    build makes the producer write the full 322560 B (rows 280 -> 576 with zero-padded weights),
    so all three copies stay inside by construction."""

    WIDEN = BASE / "results/2026-12-05-numeric-convention/align-widen"

    def _load(self, name):
        p = self.WIDEN / name
        if not p.exists():
            self.skipTest("missing %s" % p)
        d = json.loads(p.read_text())
        return d, (d.get("rewrite") or {}).get("widen") or {}

    def test_narrow_producer_violates(self):
        d, rep = self._load("plan-widen.json")
        chk = ident.check_source_spans(d["trace"], rep["producer_addend"], 280 * 280 * 2)
        self.assertFalse(chk["ok"])
        self.assertEqual(chk["violations"], [2, 3])

    def test_full_width_producer_is_inside(self):
        d, rep = self._load("plan-widen-c.json")
        chk = ident.check_source_spans(d["trace"], rep["producer_addend"], 576 * 280 * 2)
        self.assertTrue(chk["ok"], msg=json.dumps(chk)[:300])
        self.assertEqual(len(chk["copies"]), 3)
        total = sum(length for _i, _s, length, _e in chk["copies"])
        self.assertEqual(total, 576 * 280 * 2)


if __name__ == "__main__":
    unittest.main()

class WeightHeader(unittest.TestCase):
    """`.weight` = 512 B header (magic + payload size at +0x10) + bare payload (C-469).

    Ace 13 archived weight files declare exactly their payload size, which is what makes the field
    readable; whether the runtime *enforces* it is not established, so this is a consistency check.
    """

    def test_archived_weights_are_consistent(self):
        import rk1828_weight_check as wc
        files = sorted((BASE / "containers").glob("*/model.weight"))
        if not files:
            self.skipTest("no archived weights")
        for f in files:
            rec = wc.check(f)
            self.assertTrue(rec["ok"], msg="%s: %s" % (f, rec["problems"]))

    def test_mismatched_header_is_rejected(self):
        import rk1828_weight_check as wc
        import tempfile
        with tempfile.NamedTemporaryFile(suffix=".weight", delete=False) as fh:
            hdr = bytearray(512)
            hdr[:6] = b"RKNX-W"
            hdr[0x10:0x14] = (16).to_bytes(4, "little")      # declares 16 B, file carries 32 B
            fh.write(bytes(hdr) + bytes(32))
            path = Path(fh.name)
        try:
            rec = wc.check(path)
            self.assertFalse(rec["ok"])
            self.assertTrue(any("declared payload" in p for p in rec["problems"]))
        finally:
            path.unlink()


if __name__ == "__main__":
    unittest.main()
