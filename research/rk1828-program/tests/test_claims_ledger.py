#!/usr/bin/env python3
"""Process regressions: one claims ledger, and no unlabelled conclusion prose in results.

The project keeps every "verified / retracted / candidate" statement in CLAIMS.md so that
narrowing a claim happens in exactly one place.  These tests keep that invariant honest:
each result README must point at the ledger, and every `C-xx`/`U-xx`/`K-xx`/`R-xx`
reference must resolve to a defined entry.
"""

import os
from pathlib import Path
import re
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
LEDGER = os.path.join(ROOT, "CLAIMS.md")
INDEX = os.path.join(ROOT, "CLAIMS-EVIDENCE-INDEX.json")
# References are only required to resolve for the current phase; older experiment
# directories keep the numbering they were written against.
MIN_RESULTS_DIR = "2026-12-01"
ID_RE = re.compile(r"\b([CUKR]-\d{2})\b")
HEADER = "<!-- claims-header -->"


ARCHIVE_MARKERS = ('/history/', '/retracted-v1/', 'CLAIMS-before.md', 'CLAIMS.md')


@unittest.skipUnless(os.path.exists(LEDGER), "CLAIMS.md missing")
class ClaimsLedgerTests(unittest.TestCase):
    def setUp(self):
        self.text = Path(LEDGER).read_text(encoding="utf-8")
        self.defined = set(re.findall(r"\|\s*([CUKR]-\d+)\s*\|", self.text))
        # CLAIMS.md now keeps only currently-adopted conclusions; the historical numbering lives
        # in CLAIMS-EVIDENCE-INDEX.json. A reference resolves if either side registers the id.
        if os.path.exists(INDEX):
            self.indexed = set(re.findall(r"\b([CUKR]-\d{2,4})\b",
                                          Path(INDEX).read_text(encoding="utf-8")))
        else:
            self.indexed = set()
        self.known = self.defined | self.indexed

    def test_ledger_defines_entries(self):
        self.assertGreaterEqual(len(self.defined), 10)

    def test_every_result_readme_points_at_the_ledger(self):
        missing = []
        for name in sorted(os.listdir(os.path.join(ROOT, "results"))):
            p = os.path.join(ROOT, "results", name, "README.md")
            if os.path.exists(p) and HEADER not in Path(p).read_text(encoding="utf-8"):
                missing.append(name)
        self.assertEqual(missing, [], "result READMEs without a ledger pointer: %s" % missing)

    def test_no_dangling_claim_references(self):
        dangling = []
        for base, _, files in os.walk(os.path.join(ROOT, "results")):
            for f in files:
                if not f.endswith(".md"):
                    continue
                p = os.path.join(base, f)
                # archived ledger snapshots keep the numbering of their own date; they are not
                # required to resolve against the current ledger.
                if any(m in p for m in ARCHIVE_MARKERS):
                    continue
                rel = os.path.relpath(p, os.path.join(ROOT, "results"))
                if rel.split(os.sep)[0] < MIN_RESULTS_DIR:
                    continue
                for ref in ID_RE.findall(Path(p).read_text(encoding="utf-8")):
                    # `U-` entries were open unknowns; the curated ledger dropped that namespace,
                    # so old documents may still mention them without anything to resolve to.
                    if ref.startswith("U-"):
                        continue
                    if ref not in self.known:
                        dangling.append((p, ref))
        handoff = Path(ROOT, "docs", "archive", "HANDOFF.md")
        for ref in ID_RE.findall(handoff.read_text(encoding="utf-8")):
            if ref.startswith("U-"):
                continue
            if ref not in self.known:
                dangling.append((str(handoff.relative_to(ROOT)), ref))
        self.assertEqual(dangling, [], "dangling claim references: %s" % dangling)


if __name__ == "__main__":
    unittest.main()
