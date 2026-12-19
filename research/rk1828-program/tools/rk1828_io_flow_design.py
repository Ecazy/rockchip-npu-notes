#!/usr/bin/env python3
"""Generate an io-only execution flow from the experimentally established rules.

Rules used (all measured on the device, see CLAIMS C-1556..C-1572 and
specs/run-design-model.md section 9; nothing here is copied from the vendor or read out of
a compiled artifact):

  read  : one submission moves one 16-column panel = 4,480 halves = 8,960 bytes;
          source/descriptor offsets are in bytes; lane5's N must be 16.
  write : one submission moves 65,536 elements (the last one may be shorter).

The flow is the container's handshake and whole-buffer read, followed by three writes.

Usage
  tools/rk1828_io_flow_design.py --plan layer-plan.json --model base.rknn --out plan.json
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rk1828_desc_compose as DC

PANEL_ELEMS = 4480          # 280 rows x 16 columns (kept for the record; one submission moves the buffer)
PANEL_BYTES = PANEL_ELEMS * 2
READ_N = 16                 # the only density the read path accepts
WRITE_N = 65536
TOTAL = 161280              # the layer's tensor, in elements


def _desc(rules, run_at, addr):
    for e in rules["runs"]:
        if e["at"] != run_at:
            continue
        for a, s in e["groups"]:
            if a != addr:
                continue
            if s.get("rule") == "rdma":
                return rules["rdma_table"][s["sig"]]
            if s.get("rule") == "f4090":
                return DC.compose_4090(s["flag"])
            if "rule" in s and "tail" in s:
                t = rules["templates"][s["tail"]]
                params = {k: v for k, v in s.items() if k not in ("rule", "tail")}
                return DC.compose(int(s["rule"], 16), params, t["lane1"], t["tail"])
    raise SystemExit("run %d has no descriptor at %#x" % (run_at, addr))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True, help="the validated layer plan")
    ap.add_argument("--rules", required=True, help="schedule-rules.json (class templates)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--scratch", type=lambda x: int(x, 0), default=0x500000,
                    help="destination buffer for the staged input (must be inside the arena)")
    a = ap.parse_args()

    plan = json.load(open(a.plan))
    rules = json.load(open(a.rules))
    tr = plan["trace"]
    kicks = [i for i, e in enumerate(tr) if e.get("kind") == "w" and e.get("addr") == 0xFFF00808]
    cut = kicks[0]
    i = cut + 1
    while i < len(tr) and tr[i].get("kind") != "poll":
        i += 1
    out = []
    for e in tr[:i + 1]:                                  # the container's own handshake + first panel
        e = dict(e)
        if (e.get("kind") == "w" and e.get("addr") == 0xFFF04030
                and isinstance(e.get("src"), dict) and e["src"].get("slot") == "internal_addr"):
            e["src"] = {"slot": "internal_addr", "addend": a.scratch}
        out.append(e)

    read_w = _desc(rules, 0, 0xFFF04010)
    read_r = _desc(rules, 0, 0xFFF05020)
    g90 = [int(x) for x in DC.compose_4090(0)]
    for k in range(1, 1):   # one submission moves the whole buffer (C-1570, C-1574)
        out += [{"kind": "v", "addr": 0xFFF04010, "words": list(read_w)},
                {"kind": "v", "addr": 0xFFF04090, "words": list(g90)},
                {"kind": "v", "addr": 0xFFF05020, "words": list(read_r)},
                {"kind": "w", "addr": 0xFFF04030, "value": 0,
                 "src": {"slot": "internal_addr", "addend": a.scratch + k * PANEL_BYTES}},
                {"kind": "w", "addr": 0xFFF05054, "value": 0,
                 "src": {"slot": "io_addr0", "addend": k * PANEL_BYTES}},
                {"kind": "w", "addr": 0xFFF00808, "value": 24},
                {"kind": "poll", "addr": 2000}]

    write_w = _desc(rules, 187, 0xFFF04010)
    write_r = _desc(rules, 187, 0xFFF05020)
    off = 0
    while off < TOTAL:
        n = min(WRITE_N, TOTAL - off)
        w = [int(x) for x in write_w]
        w[5] = (((n - 1) & 0xFFFF) << 16) | ((n - 1) & 0xFFFF)
        read_words = list(write_r)
        read_words[6] = n - 1
        out += [{"kind": "v", "addr": 0xFFF04010, "words": w},
                {"kind": "v", "addr": 0xFFF04090, "words": list(g90)},
                {"kind": "v", "addr": 0xFFF05020, "words": read_words},
                {"kind": "w", "addr": 0xFFF04030, "value": 0,
                 "src": {"slot": "io_addr1", "addend": off * 2}},
                {"kind": "w", "addr": 0xFFF05054, "value": 0,
                 "src": {"slot": "internal_addr", "addend": a.scratch + off * 2}},
                {"kind": "w", "addr": 0xFFF00808, "value": 24},
                {"kind": "poll", "addr": 2000}]
        off += n

    out += tr[kicks[-1]:kicks[-1] + 6]
    json.dump({"header": plan["header"], "trace": out}, open(a.out, "w"))
    subs = sum(1 for e in out if e.get("kind") == "w" and e.get("addr") == 0xFFF00808)
    print("io flow: %d events, %d submissions" % (len(out), subs))


if __name__ == "__main__":
    main()
