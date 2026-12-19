#!/usr/bin/env python3
"""Process regressions: one claims ledger, and no unlabelled conclusion prose in results.

The project keeps every "verified / retracted / candidate" statement in CLAIMS.md so that
narrowing a claim happens in exactly one place.  These tests keep that invariant honest:
each result README must point at the ledger, and every `C-xx`/`U-xx`/`K-xx`/`R-xx`
reference must resolve to a defined entry.
"""

import os
import re
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
LEDGER = os.path.join(ROOT, "CLAIMS.md")
ID_RE = re.compile(r"\b([CUKR]-\d{2})\b")
HEADER = "<!-- claims-header -->"


@unittest.skipUnless(os.path.exists(LEDGER), "CLAIMS.md missing")
class ClaimsLedgerTests(unittest.TestCase):
    def setUp(self):
        self.text = open(LEDGER, encoding="utf-8").read()
        self.defined = set(re.findall(r"\|\s*([CUKR]-\d+)\s*\|", self.text))

    def test_ledger_defines_entries(self):
        self.assertGreater(len(self.defined), 20)

    def test_every_result_readme_points_at_the_ledger(self):
        missing = []
        for name in sorted(os.listdir(os.path.join(ROOT, "results"))):
            p = os.path.join(ROOT, "results", name, "README.md")
            if os.path.exists(p) and HEADER not in open(p, encoding="utf-8").read():
                missing.append(name)
        self.assertEqual(missing, [], "result READMEs without a ledger pointer: %s" % missing)

    def test_no_dangling_claim_references(self):
        dangling = []
        for base, _, files in os.walk(os.path.join(ROOT, "results")):
            for f in files:
                if not f.endswith(".md"):
                    continue
                p = os.path.join(base, f)
                for ref in ID_RE.findall(open(p, encoding="utf-8").read()):
                    if ref not in self.defined:
                        dangling.append((p, ref))
        for ref in ID_RE.findall(open(os.path.join(ROOT, "HANDOFF.md"), encoding="utf-8").read()):
            if ref not in self.defined:
                dangling.append(("HANDOFF.md", ref))
        self.assertEqual(dangling, [], "dangling claim references: %s" % dangling)


if __name__ == "__main__":
    unittest.main()
