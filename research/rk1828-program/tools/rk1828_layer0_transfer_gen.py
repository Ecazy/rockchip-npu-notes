#!/usr/bin/env python3
"""Regenerate a layer plan's pure-transfer submissions from their schedule parameters.

A transfer submission in the frozen layer plan is a small, closed shape: a fixed sequence of
address stores into 0xFFF04030/0xFFF05050/0xFFF05054/0xFFF05058/0xFFF0505C (optionally with
0xFFF0106C/0xFFF01070), each value being one runtime slot plus an addend, then one CSR poll
and one kick 0x18.  Nothing in it depends on a vendor listing: the shape is the schema, and
the numbers are the schedule.

This tool emits such a submission from (schema, {role: (slot, addend)}) and verifies itself
against the frozen plan, field by field.  The point is not to re-copy the plan but to show
that the same bytes follow from our own emitter given the schedule parameters.

Usage:
  python3 tools/rk1828_layer0_transfer_gen.py --plan P.json [--json out.json]
"""
import argparse, json, sys

KICK = 0xFFF00808
POLL = 0x7D0
# capture-time sentinels of the trace this plan came from (trace_sub)
SENTINEL = {"internal_addr": 0x04440000, "const_addr": 0x01110000,
            "io_addr0": 0x02220000, "io_addr1": 0x03330000}

# schema = ordered (address, slot, role) triples; a role is filled from the schedule
SCHEMAS = {
    "A": [(0xFFF04030, "internal_addr", "dst"), (0xFFF05054, "internal_addr", "src")],
    "B": [(0xFFF04030, "internal_addr", "dst"), (0xFFF05054, "internal_addr", "src"),
          (0xFFF05050, "internal_addr", "aux")],
    "C": [(0xFFF04030, "internal_addr", "dst"), (0xFFF05054, "internal_addr", "src"),
          (0xFFF05058, "const_addr", "c0"), (0xFFF0505C, "const_addr", "c1"),
          (0xFFF05050, "const_addr", "c2")],
    "D": [(0xFFF0106C, "internal_addr", "aux0"), (0xFFF01070, "const_addr", "c0"),
          (0xFFF04030, "internal_addr", "dst"), (0xFFF05050, "internal_addr", "aux")],
    "E": [(0xFFF0106C, "internal_addr", "aux0"), (0xFFF01070, "internal_addr", "aux1"),
          (0xFFF04030, "internal_addr", "dst"), (0xFFF05050, "const_addr", "c0")],
    "F": [(0xFFF0106C, "internal_addr", "aux0"), (0xFFF04030, "internal_addr", "dst")],
    "G": [(0xFFF0106C, "internal_addr", "aux0"), (0xFFF04030, "internal_addr", "dst"),
          (0xFFF05050, "internal_addr", "aux")],
    "H": [(0xFFF0106C, "internal_addr", "aux0"), (0xFFF01070, "internal_addr", "aux1"),
          (0xFFF04030, "internal_addr", "dst")],
}
# the mailbox tail is not a transfer: one poll, the 0x1c/0x20 pair with literal values, one
# 0x2c read.  Kept separate so the transfer table stays a transfer table.
TAIL = {"writes": [(0x1C, 0), (0x20, 0xCAFFE000)], "read": 0x2C, "poll": True}


def emit(schema: str, params: dict, kick: int = 0x18) -> list:
    """Emit one transfer submission from its schema and role parameters."""
    out = []
    for addr, slot, role in SCHEMAS[schema]:
        s_addend = params[role]
        out.append({"kind": "w", "addr": addr,
                    "value": (SENTINEL[slot] + s_addend) & 0xFFFFFFFF,
                    "src": {"slot": slot, "addend": s_addend}})
    out.append({"kind": "poll", "addr": POLL})
    out.append({"kind": "w", "addr": KICK, "value": kick})
    return out


def emit_tail(params: dict) -> list:
    out = [{"kind": "poll", "addr": POLL}]
    for addr, value in TAIL["writes"]:
        out.append({"kind": "w", "addr": addr, "value": value})
    out.append({"kind": "r", "addr": TAIL["read"]})
    return out


def classify_tail(sub) -> bool:
    return (not any(e.get("kind") == "v" for e in sub)
            and [(e.get("kind"), e.get("addr")) for e in sub]
            == [("poll", POLL), ("w", 0x1C), ("w", 0x20), ("r", 0x2C)])


def classify(sub) -> tuple:
    """Return (schema, params) when the submission is a pure transfer, else (None, None)."""
    writes = [e for e in sub if e.get("kind") == "w" and e.get("addr") != KICK]
    if any(e.get("kind") == "v" for e in sub) or not writes:
        return None, None
    shape = tuple((e["addr"], (e.get("src") or {}).get("slot")) for e in writes)
    kick = next((e.get("value") for e in sub
                 if e.get("kind") == "w" and e.get("addr") == KICK), None)
    for name, spec in SCHEMAS.items():
        if shape == tuple((a, s) for a, s, _ in spec):
            params = {"kick": kick}
            for (_, _, role), ev in zip(spec, writes):
                params[role] = ev["src"]["addend"]
            return name, params
    return None, None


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


def same(a: list, b: list) -> bool:
    if len(a) != len(b):
        return False
    for x, y in zip(a, b):
        if x.get("kind") != y.get("kind"):
            return False
        if x.get("kind") == "w":
            if x["addr"] != y["addr"] or x["value"] != y["value"]:
                return False
            if (x.get("src") or {}) != (y.get("src") or {}):
                return False
        elif x.get("kind") == "poll" and x.get("addr") != y.get("addr"):
            return False
    return True


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    subs = segments(json.load(open(a.plan))["trace"])
    per_schema, bad = {}, []
    tail = {"seen": 0, "match": 0}
    for i, s in enumerate(subs):
        if classify_tail(s):
            tail["seen"] += 1
            tail["match"] += int(same(emit_tail({}), s))
            continue
        name, params = classify(s)
        if name is None:
            continue
        regen = emit(name, params, params.pop("kick", 0x18))
        ok = same(regen, s)
        per_schema.setdefault(name, {"seen": 0, "match": 0})
        per_schema[name]["seen"] += 1
        per_schema[name]["match"] += int(ok)
        if not ok:
            bad.append(i)
    total_seen = sum(v["seen"] for v in per_schema.values())
    total_match = sum(v["match"] for v in per_schema.values())
    rec = {"plan": a.plan, "transfer_segments": total_seen + tail["seen"],
           "regenerated_equal": total_match + tail["match"],
           "per_schema": dict(per_schema, TAIL=tail), "mismatched_segments": bad[:20]}
    if a.json:
        json.dump(rec, open(a.json, "w"), indent=1)
    print(json.dumps(rec, indent=1))
    return 0 if (total_seen == total_match and tail["seen"] == tail["match"]
                 and total_seen + tail["seen"] == 96) else 1


if __name__ == "__main__":
    raise SystemExit(main())
