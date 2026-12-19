#!/usr/bin/env python3
"""Rebuild a plan trace from our own schedule description (no vendor trace involved).

Inputs
  --schedule  results/.../schedule-full.json   (65 runs + explicit tail split)
  --library   results/.../config-library.json  (per-class config payloads, 32/4/28 words)
  --layout    results/.../symbolic-layout.json (symbolic buffer bases)
  --model     the vendor container (only used for vector payloads referenced by table offset)
  --out       plan.json with {"header", "trace"}

Verified against the frozen plan for SmolLM layer 0 (CLAIMS C-1450).
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rk1828_layer0_segment_gen as S
import rk1828_desc_compose as DC
import rk1828_trace_sub as T


def load(path):
    with open(path) as fh:
        return json.load(fh)


def _payload(schedule, library, spec):
    if spec.get("rule") == "rdma":
        return list(schedule["rdma_table"][spec["sig"]])
    if spec.get("rule") == "const_payload":
        return [int(x) for x in library[spec["lib"]]]
    if spec.get("rule") == "core":
        return DC.compose_core(spec["M"], spec["N"], spec["K"], spec["w0"], spec["x"])
    if spec.get("rule") == "f4090":
        return DC.compose_4090(spec["flag"])
    if spec.get("rule") == "cna":
        t = schedule["cna"]["tails"][spec["tail"]]
        return DC.compose_cna(spec["M"], spec["N"], spec["K"], spec["R"],
                              schedule["cna"]["const_vals"], t["vals"])
    """spec is either {"lib": id} (recorded payload) or {"rule": cls, "tail": id, ...}."""
    if "lib" in spec:
        return [int(x) for x in library[spec["lib"]]]
    t = schedule["templates"][spec["tail"]]
    cls = int(spec["rule"], 16)
    params = {k: v for k, v in spec.items() if k not in ("rule", "tail")}
    words = DC.compose(cls, params, t["lane1"], t["tail"])
    if words is None:
        raise SystemExit("no rule for class %s" % spec["rule"])
    return words


def build_trace(schedule, library, bases, image):
    runs = []
    for e in schedule["runs"][:-1]:
        sched = {}
        for a, s in e["slots"].items():
            if s["kind"] == "internal_addr":
                vals = []
                for g in s["segments"]:
                    b = bases[g["buf"]] + g["off"]
                    vals += [b + i * g["step"] for i in range(g["count"])]
                sched[a] = {"slot": "internal_addr", "values": vals, "repeat": list(s["repeat"])}
            else:
                sched[a] = {"slot": None if s["kind"] == "lit" else s["kind"],
                            "values": list(s["values"]), "repeat": list(s["repeat"])}
        runs.append({"length": e["length"],
                     "kick": int(e["kick"], 16) if isinstance(e["kick"], str) else e["kick"],
                     "config_members": e["config_members"],
                     "groups": [(a, _payload(schedule, library, k)) for a, k in e["groups"]],
                     "schedule": sched,
                     "order": [{"k": k, "addr": a} for k, a in e["order"]]})
    trace = __import__("rk1828_layer0_assemble").build({"runs": runs}, image)["trace"]
    for key in ("transfer", "epilogue"):
        t = schedule["tail_split"][key]
        parts = []
        for p in t["parts"]:
            if p[0] == "v":
                parts.append({"part": "v", "addr": p[1], "words": list(p[4]), "table_offset": None})
            elif p[0] == "w":
                item = {"part": "w", "addr": p[1]}
                if p[2]:
                    item["slot"] = p[2]
                    item["addend"] = p[3]
                else:
                    item["value"] = p[3]
                parts.append(item)
            elif p[0] == "r":
                parts.append({"part": "r", "addr": p[1]})
            else:
                parts.append({"part": "poll", "addr": S.POLL})
        trace += S.emit({"parts": parts, "kick": t["kick"]}, image)
    return trace


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--schedule", required=True)
    ap.add_argument("--library", required=True)
    ap.add_argument("--layout", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    image = open(a.model, "rb").read()
    schedule = load(a.schedule)
    library = load(a.library)["library"]
    bases = load(a.layout)["bases"]
    trace = build_trace(schedule, library, bases, image)
    json.dump({"header": T.parse_header(image), "trace": trace}, open(a.out, "w"))
    print("events", len(trace))


if __name__ == "__main__":
    main()
