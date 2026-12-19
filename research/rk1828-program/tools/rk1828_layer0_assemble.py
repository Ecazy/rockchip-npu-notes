#!/usr/bin/env python3
"""Assemble a layer plan from a run-grammar spec, or extract that spec from a plan.

The plan is a sequence of *runs*: maximal sequences of submissions that share one group
configuration.  Inside a run only the address writes change, following a per-slot schedule
(a short list of values and how many heads each value is held for).  A run re-writes the
group payloads only for its first `config_first` submissions (C-1380/C-1381).

  python3 tools/rk1828_layer0_assemble.py extract --plan P.json --out spec.json
  python3 tools/rk1828_layer0_assemble.py build   --spec spec.json --image IMG --out P.json
"""
import argparse, hashlib, json, sys

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import rk1828_layer0_segment_gen as S

POLL = 0x7D0
KICK = 0xFFF00808


def extract(plan, image):
    subs = S.segments(plan["trace"])
    runs = []
    cur = None
    for i, seg in enumerate(subs):
        sp = S.spec(seg, image)
        groups = [p for p in sp["parts"] if p["part"] == "v"]
        sig = hashlib.sha1(str(tuple(sorted((p["addr"], tuple(int(w) for w in p["words"])) for p in groups))).encode()).hexdigest()[:12] if groups else None
        if groups:
            if cur and cur["sig"] == sig:
                cur["members"].append(i)
            else:
                if cur:
                    runs.append(cur)
                cur = {"sig": sig, "members": [i], "config_first": 1,
                       "groups": [(p["addr"], [int(w) for w in p["words"]]) for p in groups],
                       "kick": sp["kick"]}
        else:
            if cur:
                cur["members"].append(i)
            else:
                raise SystemExit("segment %d has no groups and no predecessor" % i)
    if cur:
        runs.append(cur)
    # config_first: how many leading members carry group writes
    for run in runs:
        run["length"] = len(run["members"])
        run["config_members"] = [k for k, i in enumerate(run["members"])
                                 if any(p["part"] == "v" for p in S.spec(subs[i], image)["parts"])]
        run["kicks"] = [S.spec(subs[i], image)["kick"] for i in run["members"]]
        run["config_first"] = 1
        for k, i in enumerate(run["members"][1:], start=1):
            if any(p["part"] == "v" for p in S.spec(subs[i], image)["parts"]):
                run["config_first"] = k + 1
            else:
                break
        # the address schedule of every slot inside the run
        schedule = {}
        for i in run["members"]:
            for p in S.spec(subs[i], image)["parts"]:
                if p["part"] != "w":
                    continue
                if "slot" in p:
                    schedule.setdefault(hex(p["addr"]), {"slot": p["slot"], "values": [], "repeat": []})
                    schedule[hex(p["addr"])]["values"].append(p["addend"])
                else:
                    # literal writes carry no slot; a repeated address is kept as a value list
                    item = schedule.setdefault(hex(p["addr"]) + ":lit", {"slot": None, "values": [], "repeat": []})
                    item["values"].append(p["value"])
        for addr, item in schedule.items():
            if item["slot"] is None:
                # slotless writes are a fixed sequence: keep every occurrence (C-1391)
                item["repeat"] = [1] * len(item["values"])
                continue
            vals, rep = [], []
            for v in item["values"]:
                if vals and vals[-1] == v:
                    rep[-1] += 1
                else:
                    vals.append(v)
                    rep.append(1)
            item["values"], item["repeat"] = vals, rep
        run["schedule"] = schedule
        # the in-segment order of parts, taken from the first member (C-1388)
        order = []
        for p in S.spec(subs[run["members"][0]], image)["parts"]:
            if p["part"] == "v":
                order.append({"k": "v", "addr": p["addr"]})
            elif p["part"] == "w":
                order.append({"k": "w", "addr": p["addr"]})
            elif p["part"] == "r":
                order.append({"k": "r", "addr": p["addr"]})
            elif p["part"] == "poll":
                order.append({"k": "poll", "addr": POLL})
        run["order"] = order
        # members may differ in order: keep one template for the configuring members and one
        # for the re-pointing members (C-1389)
        def order_of(i):
            seq = []
            for p in S.spec(subs[i], image)["parts"]:
                seq.append("v" if p["part"] == "v" else ("poll" if p["part"] == "poll" else p["part"]))
            return tuple(seq)
        cf = run["config_first"]
        head = order_of(run["members"][0])
        rest = order_of(run["members"][cf]) if len(run["members"]) > cf else head
        if rest != head:
            def full(i):
                out = []
                for p in S.spec(subs[i], image)["parts"]:
                    if p["part"] == "v":
                        out.append({"k": "v", "addr": p["addr"]})
                    elif p["part"] == "w":
                        out.append({"k": "w", "addr": p["addr"]})
                    elif p["part"] == "r":
                        out.append({"k": "r", "addr": p["addr"]})
                    elif p["part"] == "poll":
                        out.append({"k": "poll", "addr": POLL})
                return out
            run["order_rest"] = full(run["members"][cf])
    return {"runs": runs}


def build(spec, image):
    trace = []
    for run in spec["runs"]:
        n = run["length"]
        groups_by_addr = {addr: words for addr, words in run["groups"]}
        lit_occ = {}
        for h in range(n):
            parts = []
            cfg_set = set(run.get("config_members", [0]))
            kick = run["kicks"][h] if run.get("kicks") else run["kick"]
            use_order = run.get("order_rest") if (h not in cfg_set and run.get("order_rest")) else run.get("order")
            if use_order:
                for entry in use_order:
                    if entry["k"] == "v":
                        if h in cfg_set:
                            words = groups_by_addr.get(entry["addr"])
                            if words is None:
                                continue
                            parts.append({"part": "v", "addr": entry["addr"],
                                          "words": list(words), "table_offset": None})
                        continue
                    key = hex(entry["addr"]) + (":lit" if entry["k"] == "w" and
                                                 hex(entry["addr"]) + ":lit" in run["schedule"] else "")
                    item = run["schedule"].get(key)
                    if entry["k"] == "poll":
                        parts.append({"part": "poll", "addr": POLL})
                    elif entry["k"] == "r":
                        parts.append({"part": "r", "addr": entry["addr"]})
                    elif item is None:
                        continue
                    elif item["slot"] is None:
                        # a slotless address may appear several times in one segment: the k-th
                        # appearance carries the k-th recorded value (LUT blocks carry one each)
                        occ = lit_occ.get(entry["addr"], 0)
                        lit_occ[entry["addr"]] = occ + 1
                        if occ < len(item["values"]):
                            parts.append({"part": "w", "addr": entry["addr"],
                                          "value": item["values"][occ]})
                    else:
                        k = 0
                        acc = 0
                        for value, rep in zip(item["values"], item["repeat"]):
                            acc += rep
                            if h < acc:
                                k = value
                                break
                        parts.append({"part": "w", "addr": entry["addr"],
                                      "slot": item["slot"], "addend": k})
                trace += S.emit({"parts": parts, "kick": kick}, image)
                continue
            for addr, item in run["schedule"].items():
                k = 0
                acc = 0
                for value, rep in zip(item["values"], item["repeat"]):
                    acc += rep
                    if h < acc:
                        k = value
                        break
                real = int(addr.split(":")[0], 16)
                if item["slot"] is None:
                    # literal writes are a fixed sequence, not a per-head schedule
                    if h == 0:
                        for value in item["values"]:
                            parts.append({"part": "w", "addr": real, "value": value})
                else:
                    parts.append({"part": "w", "addr": real, "slot": item["slot"], "addend": k})
            parts.append({"part": "poll", "addr": POLL})
            trace += S.emit({"parts": parts, "kick": run["kick"]}, image)
    return {"trace": trace}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("extract", "build"))
    ap.add_argument("--plan")
    ap.add_argument("--spec")
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    image = open(a.image, "rb").read()
    if a.mode == "extract":
        spec = extract(json.load(open(a.plan)), image)
        json.dump(spec, open(a.out, "w"))
        print(json.dumps({"runs": len(spec["runs"])}))
    else:
        plan = build(json.load(open(a.spec)), image)
        json.dump(plan, open(a.out, "w"))
        print(json.dumps({"events": len(plan["trace"])}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
