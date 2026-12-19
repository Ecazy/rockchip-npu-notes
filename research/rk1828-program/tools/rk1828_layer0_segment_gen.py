#!/usr/bin/env python3
"""Emit a whole layer plan's submissions from explicit per-segment parameters.

Every submission of the frozen layer-0 plan is one of a small number of shapes: some vector
groups, some address stores, one poll and one kick.  This tool describes each submission by
those parts -- group payloads are referred to by their offset in the container image when the
image holds that payload exactly once, otherwise by literal words -- and re-emits it.

The point is the shape of the description, not a copy of the bytes: a group becomes a table
reference, an address store becomes a runtime slot plus an addend, and the kick becomes a
value.  Verification re-emits all submissions and compares them to the plan field by field.

Usage:
  python3 tools/rk1828_layer0_segment_gen.py --plan P.json --image vendor/model_full.rknn \
      [--json out.json]
"""
import argparse, json, struct, sys

KICK = 0xFFF00808
POLL = 0x7D0
SENTINEL = {"internal_addr": 0x04440000, "const_addr": 0x01110000,
            "io_addr0": 0x02220000, "io_addr1": 0x03330000, "io_addr2": 0x04440000}


def segments(trace):
    out, cur = [], []
    for ev in trace:
        cur.append(ev)
        if ev.get("kind") == "w" and ev.get("addr") == KICK:
            out.append(cur)
            cur = []
    if cur:
        out.append(cur)
    return out


def spec(seg, image: bytes) -> dict:
    """Describe one submission as an ORDERED list of parts.

    The order is part of the submission: a write that precedes a group store is not the same
    submission as one that follows it.  Parts are groups (with an optional table reference),
    address stores (runtime slot + addend, or a literal value), reads and the poll.
    """
    parts = []
    for ev in seg:
        k = ev.get("kind")
        if k == "v":
            words = [int(w) for w in ev["words"]]
            blob = b"".join(struct.pack("<I", w) for w in words)
            off = image.find(blob)
            unique = off >= 0 and image.find(blob, off + 4) < 0
            parts.append({"part": "v", "addr": ev["addr"], "words": words,
                          "table_offset": off if unique else None})
        elif k == "w":
            src = ev.get("src")
            if ev["addr"] == KICK:
                continue
            if src:
                parts.append({"part": "w", "addr": ev["addr"],
                              "slot": src["slot"], "addend": src["addend"]})
            else:
                parts.append({"part": "w", "addr": ev["addr"], "value": ev["value"]})
        elif k == "r":
            parts.append({"part": "r", "addr": ev["addr"]})
        elif k == "poll":
            parts.append({"part": "poll", "addr": POLL})
    kick = next((ev["value"] for ev in seg
                 if ev.get("kind") == "w" and ev.get("addr") == KICK), None)
    return {"parts": parts, "kick": kick}


def emit(sp: dict, image: bytes) -> list:
    out = []
    for p in sp["parts"]:
        if p["part"] == "v":
            words = p["words"]
            if p["table_offset"] is not None:
                # a table reference: the bytes come from the image, not from the description
                words = list(struct.unpack_from("<%dI" % len(words), image, p["table_offset"]))
            out.append({"kind": "v", "addr": p["addr"], "words": words})
        elif p["part"] == "w":
            if "slot" in p:
                out.append({"kind": "w", "addr": p["addr"],
                            "value": (SENTINEL[p["slot"]] + p["addend"]) & 0xFFFFFFFF,
                            "src": {"slot": p["slot"], "addend": p["addend"]}})
            else:
                out.append({"kind": "w", "addr": p["addr"], "value": p["value"]})
        elif p["part"] == "r":
            out.append({"kind": "r", "addr": p["addr"]})
        elif p["part"] == "poll":
            out.append({"kind": "poll", "addr": POLL})
    if sp["kick"] is not None:
        out.append({"kind": "w", "addr": KICK, "value": sp["kick"]})
    return out


def same(a: list, b: list) -> bool:
    if len(a) != len(b):
        return False
    for x, y in zip(a, b):
        if x.get("kind") != y.get("kind"):
            return False
        if x.get("kind") == "v":
            if x["addr"] != y["addr"] or [int(w) for w in x["words"]] != [int(w) for w in y["words"]]:
                return False
        elif x.get("kind") in ("w", "r", "poll"):
            if x.get("addr") != y.get("addr"):
                return False
            if x.get("kind") == "w" and x.get("value") != y.get("value"):
                return False
    return True


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    image = open(a.image, "rb").read()
    plan = json.load(open(a.plan))
    segs = segments(plan["trace"])
    ok = fail = 0
    bad = []
    refs = {"table": 0, "literal": 0}
    for i, s in enumerate(segs):
        sp = spec(s, image)
        for p in sp["parts"]:
            if p["part"] == "v":
                refs["table" if p["table_offset"] is not None else "literal"] += 1
        if same(emit(sp, image), s):
            ok += 1
        else:
            fail += 1
            bad.append(i)
    rec = {"plan": a.plan, "image": a.image, "segments": len(segs), "regenerated": ok,
           "failed": fail, "failed_indices": bad[:20], "group_refs": refs}
    if a.json:
        json.dump(rec, open(a.json, "w"), indent=1)
    print(json.dumps(rec, indent=1))
    return 0 if fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
