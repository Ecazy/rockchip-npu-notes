#!/usr/bin/env python3
"""Host-side CNA configuration generator prototype (static, no device).

Scope discipline: only fields with an *established* decode are generated.  Every other
word of the group is reported as `unknown` and the generator refuses to emit a complete
group, rather than copying or guessing values.

Fields handled (see specs/cna-dpu-fields.md §9 for the evidence grades):
  w3.lo = oc-1                  (correlation; a device patch did NOT change output)
  w4    = (out_hi-1)<<16 | (out_lo-1)     <- halfwords named NEUTRALLY
  w5    = (in_hi-1)<<16  | (in_lo-1)

**Axis naming is unresolved.**  The container is a single 224x224 model, so no
sample can tell which halfword is height and which is width.  This generator used
to write `w4 = (ow-1)<<16 | (oh-1)` while `rk1828_groupdump.py` read it back as
`oh = hi, ow = lo`; the two contracts were inconsistent and seg42 (square) hid it.
Both tools now speak `*_hi` / `*_lo` only.  The old `--oh/--ow/--ih` flags are
accepted but only as aliases for the *old convention* and are marked deprecated.

Usage:
  python3 rk1828_cfg_gen.py --model m.rknn --tasktable t.json --seg 42 --json out.json
  python3 rk1828_cfg_gen.py --oh 28 --ow 28 --ih 28 --ic 32 --oc 192   # generate only
"""
from __future__ import annotations
import argparse, json, struct, sys

# NOTE: w3's HIGH half is a separate, undecoded field (observed values 0/514/1542).
# Only w3.lo is handled; emitting w3 as a whole word would silently zero it.
FIELDS = {"w3.lo": "(oc-1)",
          "w4": "(out_hi-1)<<16 | (out_lo-1)",
          "w5": "(in_hi-1)<<16 | (in_lo-1)"}
AXIS_MAPPING = "unresolved: which of {out_hi,out_lo} is height vs width is not established"


def generate(out_hi: int, out_lo: int, in_hi: int, in_lo: int,
             oc: int, ic: int) -> dict:
    """Return only the fields we can justify.

    The four spatial arguments are *halfword slots*, not "H" and "W":
    `out_hi` is the value stored in `w4`'s high half minus one, etc.  Callers that
    do know the axis must keep that knowledge themselves and label it as their own
    convention, not as a decode.
    """
    return {
        "w3.lo": (oc - 1) & 0xFFFF,
        "w4": (((out_hi - 1) & 0xFFFF) << 16) | ((out_lo - 1) & 0xFFFF),
        "w5": (((in_hi - 1) & 0xFFFF) << 16) | ((in_lo - 1) & 0xFFFF),
    }


def verify_against_word(w, word_index: int, vendor_word: int) -> bool | None:
    """Compare a generated field with a vendor word; None if not comparable."""
    if word_index == 3:
        return (vendor_word & 0xFFFF) == w.get("w3.lo")
    key = "w%d" % word_index
    return None if key not in w else w[key] == vendor_word


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model"); ap.add_argument("--tasktable")
    ap.add_argument("--seg", type=int, default=42)
    ap.add_argument("--out-hi", type=int, help="value stored in w4 high half, +1")
    ap.add_argument("--out-lo", type=int, help="value stored in w4 low half, +1")
    ap.add_argument("--in-hi", type=int, help="value stored in w5 high half, +1")
    ap.add_argument("--ic", type=int); ap.add_argument("--oc", type=int)
    # deprecated aliases for the OLD w4=(ow-1)<<16|(oh-1) convention
    ap.add_argument("--oh", type=int); ap.add_argument("--ow", type=int)
    ap.add_argument("--ih", type=int)
    ap.add_argument("--json")
    a = ap.parse_args()

    if any(v is not None for v in (a.oh, a.ow, a.ih)):
        if any(v is not None for v in (a.out_hi, a.out_lo, a.in_hi)):
            ap.error("give either the neutral --out-hi/--out-lo/--in-hi or the "
                     "deprecated --oh/--ow/--ih, not both")
        print("warning: --oh/--ow/--ih are the DEPRECATED convention "
              "(w4=(ow-1)<<16|(oh-1)); axis naming is not established",
              file=sys.stderr)
        a.out_hi, a.out_lo, a.in_hi = a.ow, a.oh, a.ih

    out: dict = {"established_fields": {str(k): v for k, v in FIELDS.items()}}

    if a.model and a.tasktable:
        d = open(a.model, "rb").read()
        tt = json.load(open(a.tasktable))
        pair = [p for p in tt["pairs"] if p["seg"] == a.seg and p["dst"] == "CNA+0x20"]
        if not pair:
            raise SystemExit("segment %d has no CNA+0x20 group in the task table" % a.seg)
        src = pair[0]["src"]
        vendor = [struct.unpack_from("<I", d, src + 4 * i)[0] for i in range(8)]
        # decode the vendor sample's own geometry, then regenerate from it
        oc = (vendor[3] & 0xFFFF) + 1
        out_hi = ((vendor[4] >> 16) & 0xFFFF) + 1
        out_lo = (vendor[4] & 0xFFFF) + 1
        in_hi = ((vendor[5] >> 16) & 0xFFFF) + 1
        in_lo = (vendor[5] & 0xFFFF) + 1
        gen = generate(out_hi, out_lo, in_hi, in_lo, oc=oc, ic=in_lo)
        cmp = []
        for i in (3, 4, 5):
            g = ("0x%04x" % gen["w3.lo"]) if i == 3 else ("0x%08x" % gen["w%d" % i])
            done = verify_against_word(gen, i, vendor[i])
            cmp.append({"word": i, "field": "w3.lo" if i == 3 else "w%d" % i,
                        "generated": g, "vendor": "0x%08x" % vendor[i], "match": done})
        out.update({
            "seg": a.seg, "vendor_src": hex(src),
            "decoded_fields": {"w3_lo_v": oc, "w4_hi_v": out_hi, "w4_lo_v": out_lo,
                               "w5_hi_v": in_hi, "w5_lo_v": in_lo},
            "axis_mapping": AXIS_MAPPING,
            "regenerated": cmp,
            "all_generated_fields_match": all(c["match"] for c in cmp),
            "unknown_fields": ["w3.hi", "w0", "w1", "w2", "w6", "w7"],
            "refusal": "group NOT emitted whole: w3.hi and w0/w1/w2/w6/w7 are "
                       "undecoded and are withheld, never zeroed",
        })
    elif all(v is not None for v in (a.out_hi, a.out_lo, a.in_hi, a.oc, a.ic)):
        gen = generate(a.out_hi, a.out_lo, a.in_hi, a.ic, a.oc, a.ic)
        out.update({"generated": {"w3.lo": "0x%04x" % gen["w3.lo"],
                                  "w4": "0x%08x" % gen["w4"],
                                  "w5": "0x%08x" % gen["w5"]},
                    "axis_mapping": AXIS_MAPPING,
                    "refusal": "partial group only; unknown words withheld"})
    else:
        ap.error("give either --model/--tasktable or the five geometry values")

    text = json.dumps(out, indent=1)
    print(text)
    if a.json:
        open(a.json, "w").write(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
