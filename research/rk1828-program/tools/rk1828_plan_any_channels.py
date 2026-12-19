#!/usr/bin/env python3
"""Rewrite the (ic, oc)-dependent configuration words of an expanded write plan, in place.

Why this exists: rk1828_gen_config.py builds the complete expanded write stream by
retargeting a *template trace*, and its contract only admits ic = 8, oc in {8,16,32}.  The
channel fields, however, are closed-form in (ic, oc).  This tool applies those formulas to a
plan that was produced for another (ic, oc) without touching the generator: the skeleton
(event order, burst layout, pointer words) is kept byte for byte, only the words that carry a
channel dimension are rewritten.

Fitted field table (24 vendor points at 18x16 / k3s1p1, plus the 22-point ladder of
results/2026-12-02-llm-ic-oc-ladder):
    CNA+0x02c          0x02020000 | (oc - 1)
    CNA+0x034          ((ow - 1) << 16) | (ic - 1)
    CNA+0x040          0x18000000 | 512 * n
    CNA+0x044          n * 0x1010000                      n = 1 + (ic + 8) // 64
    CNA+0x084          wcount                             weight blocks, see below
    CNA+0x090/0x094    max(8, round_up(ic,16) // 2)
    CORE+0x028         oc - 1
    DPU+0x024          instance 0: (oc - 1) * 0x10001
                       instance 1: (round_up(oc,16)//2 - 1) * 0x10001
                       instance 2: (k*k*32*oc - 1) * 0x10001
    DPU+0x02c          k*k * 2 * round_up(oc,16)          (instance 1; the other two are 0)
    DPU+0x030          instance 1: 0x6660000 + k*k*1024*ceil(ic/16)
    DPU_RDMA+0x038     instance 0: round_up(oc,16)//2 - 1 ; instance 1: k*k*32*oc - 1
    DPU_RDMA+0x054     same as DPU+0x030 (the two carry the same addend per instance)

weight payload model (wcount; validated on 32 points against BOTH the exported .weight file
size and CNA+0x084):
    ic_eff = ic      if ic >= 32 and ic % 32 == 16 and oc % 32 == 0   else max(32, rup(ic,32))
    oc_eff = oc // 2 if ic <= 16 and oc % 32 == 0                     else oc
    payload = k*k*ic_eff*oc_eff*2                     bytes, always a multiple of 512
    wcount  = ceil(payload / 1024) * 32               32-byte blocks, 1024-byte rounded up
The 1024-byte rounding is what the 22-point ladder could not see: every one of its payloads
was already a multiple of 1024, while (24,72) is not (41472 = 40.5 KiB) and reads 0x520
instead of 0x510.

NOT fitted (the tool never guesses these): the *second* internal-buffer addend, i.e. the
non-zero, non-filler occurrence of DPU+0x030 and of DPU_RDMA+0x054 that is not the instance-1
addend.  Both addresses carry both addends (the instance-1 one is fitted, above; the
instance-2 one is unfitted: 21 vendor points give no closed form -- 9728 / 18944 / 27648 /
37376 / 64512 / 69152 ... for oc=16 alone, non-monotonic in ic).  Such occurrences are
skipped, listed in rewrite["unfitted"] and reported as a warning; --strict-unfitted turns that
warning into exit code 4.  The plan keeps the template's value for them.

Occurrence discipline (why a plan is not rewritten everywhere)
--------------------------------------------------------------
DPU+0x024 appears three times in an A-type plan and each instance carries a different
expression, so a rule is a list of *alternatives*: an occurrence is rewritten only if its
value equals one alternative evaluated at the **source** geometry, which is read back from the
plan itself (CNA+0x02c -> oc, CNA+0x034 -> ic and ow).  This is the verify_template guard of
rk1828_cfg_retarget.  Occurrences that match nothing are skipped and listed -- never rewritten
by guesswork (that is also why a plan already at the target geometry stays byte-identical,
which the regression pins).

w events may carry src{slot, addend} provenance: the emitter recomputes
exec_params[slot] + addend and ignores the literal value, so rewriting such a word must move
the addend and keep value = sentinel + addend intact (the E30c trap).  --const-addr-addend
forces the const_addr addend (the k=1 fact: 0 instead of the k=3 templates' 512).

Usage:
  python3 rk1828_plan_any_channels.py --plan IN.json --out OUT.json \
      --ih 20 --iw 14 --ic 64 --oc 128 --k 1 --s 1 --p 0 [--const-addr-addend 0]
      [--src-k 3]     # --src-* describe the plan's own k/s/p when they differ from the target
  python3 rk1828_plan_any_channels.py --plan OUT.json --ic 64 --oc 128 --ih 20 --iw 14 \
      --k 1 --s 1 --p 0 --self-check            # no --out: validate a plan as-is
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rk1828_cfg_retarget as cr        # noqa: E402  (block naming, flatten, evaluator)

MAX32 = 0xFFFFFFFF

# ---------------------------------------------------------------------------
# rule sets: address name -> expression or list of alternative expressions.  An occurrence is
# rewritten when it equals one alternative evaluated at the source geometry.
# ---------------------------------------------------------------------------
RULES = {
    "CNA+0x02c": "0x02020000 | (oc - 1)",
    "CNA+0x034": "((ow - 1) << 16) | (ic - 1)",
    "CNA+0x040": "0x18000000 | (512 * (1 + (ic + 8) // 64))",
    "CNA+0x044": "(1 + (ic + 8) // 64) * 0x1010000",
    "CNA+0x084": "wcount",
    "CNA+0x090": "ic16 // 2 if ic16 // 2 > 8 else 8",
    "CNA+0x094": "ic16 // 2 if ic16 // 2 > 8 else 8",
    "CORE+0x028": "oc - 1",
    "DPU+0x024": ["(oc - 1) * 0x10001",
                  "(oc16 // 2 - 1) * 0x10001",
                  "(k * k * 32 * oc - 1) * 0x10001"],
    "DPU+0x02c": "k * k * 2 * oc16",
    "DPU+0x030": "0x6660000 + k * k * 1024 * ((ic + 15) // 16)",
    "DPU_RDMA+0x038": ["oc16 // 2 - 1", "k * k * 32 * oc - 1"],
    "DPU_RDMA+0x054": "0x6660000 + k * k * 1024 * ((ic + 15) // 16)",
}

# the first-round (22-point) table: kept so both rule sets can be compared on one plan.  It is
# NOT the default -- it misses ic not a multiple of 16 and the 1024-byte payload rounding.
CONTRACT_RULES_V1 = {
    "CNA+0x02c": "0x02020000 | (oc - 1)",
    "CNA+0x034": "((ow - 1) << 16) | (ic - 1)",
    "CNA+0x084": "k * k * ic_raw_eff * oc_raw_eff // 16",
    "CNA+0x090": "ic // 2 if ic // 2 > 8 else 8",
    "CNA+0x094": "ic // 2 if ic // 2 > 8 else 8",
    "DPU+0x024": "(k * k * 32 * oc - 1) * 0x10001",
    "DPU_RDMA+0x038": "k * k * 32 * oc - 1",
}

RULE_SETS = {"v2": RULES, "contract": CONTRACT_RULES_V1}

# addresses with an occurrence the formulas do not cover: the tool refuses to touch those
UNFITTED = {
    "DPU+0x030": "the instance-2 internal addend is NOT fitted: 21 vendor points give no "
                 "closed form in (ic, oc).  The instance-1 addend IS fitted",
    "DPU_RDMA+0x054": "the instance-2 internal addend is NOT fitted; the instance-1 addend "
                      "IS fitted (same value as DPU+0x030)",
}
# the filler values the vendor uses in the unused slots of those addresses
_POINTER_FILLERS = (0, 0x05550000)


class RuleError(SystemExit):
    pass


def round_up(value: int, multiple: int) -> int:
    return -(-int(value) // multiple) * multiple


def geometry_env(g: dict) -> dict:
    """Target-side environment: geometry names plus the fitted derived dimensions."""
    env = cr.geometry_env({k: g[k] for k in ("ih", "iw", "ic", "oc", "k", "s", "p")})
    ic, oc, k = int(g["ic"]), int(g["oc"]), int(g["k"])
    ic_eff = ic if (ic >= 32 and ic % 32 == 16 and oc % 32 == 0) \
        else max(32, round_up(ic, 32))
    oc_eff = oc // 2 if (ic <= 16 and oc % 32 == 0) else oc
    payload = k * k * ic_eff * oc_eff * 2
    env.update({"ic": ic, "oc": oc,
                "ic16": round_up(ic, 16), "oc16": round_up(oc, 16),
                "ic_eff": ic_eff, "oc_eff": oc_eff, "payload": payload,
                "wcount": -(-payload // 1024) * 32,
                # first-round names, so --rules contract still evaluates on this env
                "ic_raw_eff": max(32, round_up(ic, 32)),
                "oc_raw_eff": oc // 2 if (ic < 32 and oc >= 32) else oc})
    return env


def infer_source_geometry(plan: dict, ksp: dict) -> dict:
    """The plan states its own (ic, oc, ow) in two of the ruled words; read them back."""
    flat = cr.flatten(plan)
    by_name = {}
    for w in flat:
        by_name.setdefault(cr.name_of(w["addr"]), []).append(w)
    try:
        w02c = by_name["CNA+0x02c"][0]["value"]
        w034 = by_name["CNA+0x034"][0]["value"]
    except (KeyError, IndexError):
        raise RuleError("plan has no CNA+0x02c/CNA+0x034 word: cannot infer the source "
                        "geometry (pass --src-ic/--src-oc/--src-ow)")
    if (w02c >> 16) != 0x0202:
        raise RuleError("CNA+0x02c = %#010x is not 0x0202xxxx: the plan is not in the fitted "
                        "domain, the source geometry cannot be inferred" % w02c)
    return {"ic": (w034 & 0xFFFF) + 1, "oc": (w02c & 0xFFFF) + 1, "ow": (w034 >> 16) + 1,
            "ih": ksp["ih"], "iw": ksp["iw"], "k": ksp["k"], "s": ksp["s"], "p": ksp["p"]}


def _src_env(src: dict) -> dict:
    """Expressions only need (ic, oc, k, ow) for the source-side check, but the evaluator
    rejects unknown names, so build the full environment from the stated geometry."""
    p = dict(src)
    p.setdefault("ih", (src["ow"] - 1) * src.get("s", 1) + src["k"] - 2 * src.get("p", 0))
    env = geometry_env(p)
    env["ow"] = src["ow"]        # the plan states its own ow; never re-derive it from ih/iw
    return env


def _alternatives(exprs) -> list:
    return [exprs] if isinstance(exprs, str) else list(exprs)


def rewrite(plan: dict, target: dict, rules: dict, const_addr_addend=None,
            src_override: dict | None = None) -> tuple:
    """Rewrite the ruled words of plan onto target (all values 32-bit)."""
    flat = cr.flatten(plan)
    src = infer_source_geometry(plan, target)
    src.update({k: v for k, v in (src_override or {}).items() if v is not None})
    src_env = _src_env(src)
    dst_env = geometry_env(target)

    occ = {}
    for w in flat:
        occ.setdefault(cr.name_of(w["addr"]), []).append(w["i"])

    out = json.loads(json.dumps(plan))
    record = {"target_geometry": {k: target[k] for k in ("ih", "iw", "ic", "oc", "k", "s", "p")},
              "source_geometry": dict(src),
              "rule_set": dict(rules),
              "const_addr_addend": const_addr_addend,
              "rewritten": [], "skipped": [], "unfitted": [],
              "n_rewritten": 0, "n_writes": len(flat)}

    def patch(w: dict, value: int, rule: str) -> None:
        ev = out["trace"][w["entry"]]
        delta = (value - w["value"]) & MAX32
        entry = {"addr": "%#010x" % w["addr"], "word": cr.name_of(w["addr"]),
                 "event": w["entry"], "kind": w["kind"], "sub": w["sub"],
                 "write_index": w["i"], "old": "%#010x" % w["value"],
                 "new": "%#010x" % value, "rule": rule}
        if w["kind"] == "v":
            ev["words"][w["sub"]] = value
        else:
            ev["value"] = value
            if isinstance(ev.get("src"), dict):
                # the emitter uses exec_params[slot] + addend, never the literal: keep the
                # sentinel (value - addend) intact and move both by the same delta.
                old_add = ev["src"].get("addend", 0)
                new_add = (old_add + delta) & MAX32
                ev["src"]["addend"] = new_add
                entry["src"] = {"slot": ev["src"].get("slot"),
                                "addend_before": "%#010x" % old_add,
                                "addend_after": "%#010x" % new_add}
        record["rewritten"].append(entry)

    claimed = []
    for name, exprs in rules.items():
        if name not in occ:
            record["skipped"].append({"word": name, "reason": "address absent from the plan"})
            continue
        alts = _alternatives(exprs)
        for pos, gi in enumerate(occ[name]):
            w = flat[gi]
            hits = []
            for expr in alts:
                want_src = cr.evaluate(expr, src_env) & MAX32
                if w["value"] == want_src:
                    hits.append((expr, cr.evaluate(expr, dst_env) & MAX32))
            if not hits:
                skip = {"word": name, "occurrence": pos, "write_index": gi,
                        "current": "%#010x" % w["value"],
                        "source_expect": ["%#010x" % (cr.evaluate(e, src_env) & MAX32)
                                          for e in alts],
                        "reason": "no alternative reproduces this occurrence at the source "
                                  "geometry: it is a different field of the same address"}
                record["skipped"].append(skip)
                if name in UNFITTED and w["value"] not in _POINTER_FILLERS:
                    record["unfitted"].append(dict(skip, why=UNFITTED[name]))
                continue
            if len({want for _expr, want in hits}) > 1:
                raise RuleError("%s occurrence %d matches several alternatives with different "
                                "target values (%s): the rule set is ambiguous"
                                % (name, pos, sorted({hex(x) for _e, x in hits})))
            expr, want = hits[0]
            claimed.append({"word": name, "occurrence": pos, "write_index": gi,
                            "expected": want, "expr": expr})
            if want != w["value"]:
                patch(w, want, expr)

    if const_addr_addend is not None:
        flat_by_event = {w["entry"]: w["i"] for w in flat if w["kind"] == "w"}
        for ei, e in enumerate(out["trace"]):
            if e["kind"] != "w" or not isinstance(e.get("src"), dict):
                continue
            if e["src"].get("slot") != "const_addr":
                continue
            old_add = e["src"].get("addend", 0)
            if old_add == const_addr_addend:
                continue
            delta = (const_addr_addend - old_add) & MAX32
            value = (e["value"] + delta) & MAX32
            record["rewritten"].append(
                {"addr": "%#010x" % e["addr"], "word": cr.name_of(e["addr"]), "event": ei,
                 "kind": "w", "sub": None, "write_index": flat_by_event.get(ei),
                 "old": "%#010x" % e["value"], "new": "%#010x" % value,
                 "rule": "const_addr addend",
                 "src": {"slot": "const_addr", "addend_before": "%#010x" % old_add,
                         "addend_after": "%#010x" % const_addr_addend}})
            e["value"] = value
            e["src"]["addend"] = const_addr_addend

    record["n_rewritten"] = len(record["rewritten"])
    record["claimed"] = [{"word": c["word"], "occurrence": c["occurrence"],
                          "write_index": c["write_index"],
                          "expected": "%#010x" % c["expected"],
                          "expr": c["expr"]} for c in claimed]
    return out, record


def self_check(plan_before: dict, plan_after: dict, record: dict, target: dict,
               rules: dict) -> list:
    """Recompute every claimed word from the formulas and compare with the output plan.

    Three independent assertions:
      1. the plan now states the requested (ic, oc, ow) in CNA+0x02c / CNA+0x034;
      2. every ruled address still has at least one occurrence equal to a formula value, and
         every claimed occurrence equals its expected value exactly;
      3. nothing outside the record's rewritten words changed, and every src word kept its
         sentinel (value - addend), so the emitter recomputes what the plan claims.
    """
    problems = []
    dst_env = geometry_env(target)
    flat_after = cr.flatten(plan_after)
    flat_before = cr.flatten(plan_before)
    if len(flat_after) != len(flat_before):
        return ["write count changed: %d -> %d" % (len(flat_before), len(flat_after))]

    occ = {}
    for w in flat_after:
        occ.setdefault(cr.name_of(w["addr"]), []).append(w)

    # 1. the plan must now declare the target channels
    try:
        src = infer_source_geometry(plan_after, target)
    except RuleError as e:
        return problems + ["cannot read the plan's channel declaration: %s" % e]
    for field in ("ic", "oc"):
        if src[field] != target[field]:
            problems.append("plan declares %s=%d, target is %d"
                            % (field, src[field], target[field]))
    if src["ow"] != dst_env["ow"]:
        problems.append("plan declares ow=%d, the target geometry gives %d"
                        % (src["ow"], dst_env["ow"]))

    # 2. each ruled word, recomputed independently of how the rewrite selected it
    for name, exprs in rules.items():
        if name not in occ:
            problems.append("ruled address %s is absent from the output plan" % name)
            continue
        wanted = [cr.evaluate(e, dst_env) & MAX32 for e in _alternatives(exprs)]
        if not [w for w in occ[name] if w["value"] in wanted]:
            problems.append("%s: no occurrence equals any formula value (%s); plan has %s"
                            % (name, ["%#010x" % v for v in wanted],
                               ["%#010x" % w["value"] for w in occ[name]]))
        for c in record.get("claimed", []):
            if c["word"] != name:
                continue
            w = occ[name][c["occurrence"]]
            if w["value"] != int(c["expected"], 16):
                problems.append("%s occurrence %d: rewritten word is %#010x, the formula gives "
                                "%s" % (name, c["occurrence"], w["value"], c["expected"]))

    # 3. no collateral damage, and the src sentinel survives
    touched = {r["write_index"] for r in record["rewritten"] if r["write_index"] is not None}
    for i, (b, a) in enumerate(zip(flat_before, flat_after)):
        if b["addr"] != a["addr"]:
            problems.append("write %d moved: %#010x -> %#010x" % (i, b["addr"], a["addr"]))
            continue
        if b["value"] != a["value"] and i not in touched:
            problems.append("write %d (%s) changed without being recorded: %#010x -> %#010x"
                            % (i, cr.name_of(a["addr"]), b["value"], a["value"]))
    for ei, ev in enumerate(plan_after["trace"]):
        if ev["kind"] != "w" or not isinstance(ev.get("src"), dict):
            continue
        before = plan_before["trace"][ei]
        if (ev["value"] - ev["src"].get("addend", 0)) & MAX32 != \
                (before["value"] - before["src"].get("addend", 0)) & MAX32:
            problems.append("event %d (%s): the src sentinel value-addend changed"
                            % (ei, cr.name_of(ev["addr"])))
    return problems


def _roundtrip_identical(raw: bytes, plan: dict) -> bool:
    return raw == json.dumps(plan, indent=1).encode()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--plan", required=True, help="input plan.json (gen_config trace layout)")
    ap.add_argument("--out", default=None,
                    help="output plan.json; omit with --self-check to validate --plan as-is")
    for name, default in (("ih", None), ("iw", None), ("ic", None), ("oc", None),
                          ("k", 1), ("s", 1), ("p", 0)):
        ap.add_argument("--" + name, type=int, default=default, required=default is None)
    ap.add_argument("--const-addr-addend", type=int, default=None,
                    help="force this addend on every src.slot == 'const_addr' write "
                         "(the k=1 fact: 0 instead of the k=3 template's 512)")
    ap.add_argument("--rules", default="v2", choices=sorted(RULE_SETS),
                    help="v2 = the fitted table (default); contract = the first-round table, "
                         "kept for comparison")
    ap.add_argument("--src-ic", type=int, default=None)
    ap.add_argument("--src-oc", type=int, default=None)
    ap.add_argument("--src-ow", type=int, default=None)
    ap.add_argument("--src-k", type=int, default=None)
    ap.add_argument("--src-s", type=int, default=None)
    ap.add_argument("--src-p", type=int, default=None)
    ap.add_argument("--self-check", action="store_true",
                    help="recompute every ruled word from the formulas and assert the output "
                         "agrees; non-zero exit on any inconsistency")
    ap.add_argument("--strict-unfitted", action="store_true",
                    help="treat the unfitted words (see UNFITTED) as an error: exit 4")
    ap.add_argument("--json", default=None, help="also write the rewrite record here")
    a = ap.parse_args()

    raw = open(a.plan, "rb").read()
    plan = json.loads(raw)
    if "trace" not in plan:
        raise RuleError("%s is not a plan: no 'trace' key" % a.plan)
    target = {"ih": a.ih, "iw": a.iw, "ic": a.ic, "oc": a.oc, "k": a.k, "s": a.s, "p": a.p}
    rules = RULE_SETS[a.rules]
    src_override = {"ic": a.src_ic, "oc": a.src_oc, "ow": a.src_ow,
                    "k": a.src_k, "s": a.src_s, "p": a.src_p}
    if a.out is None and not a.self_check:
        raise RuleError("--out is required unless --self-check validates a plan in place")

    out, record = rewrite(plan, target, rules, a.const_addr_addend, src_override)
    record["rule_set_name"] = a.rules
    record["plan"] = os.path.abspath(a.plan)
    record["plan_sha256"] = hashlib.sha256(raw).hexdigest()
    record["byte_preservation"] = {
        "input_roundtrips_byte_identical": _roundtrip_identical(raw, plan),
        "note": "the output is written with the same json.dump(indent=1) style, so every "
                "field outside 'rewrite' and the recorded words keeps its original bytes"}
    if a.out is not None:
        out["rewrite"] = record
        with open(a.out, "w") as f:
            f.write(json.dumps(out, indent=1))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(record, f, indent=1)

    print("geometry %s -> ic=%d oc=%d : %d of %d writes rewritten (%d skipped occurrence(s), "
          "%d unfitted)" % (record["source_geometry"], a.ic, a.oc, record["n_rewritten"],
                            record["n_writes"],
                            len([s for s in record["skipped"] if "occurrence" in s]),
                            len(record["unfitted"])))
    for r in record["rewritten"]:
        print("  %-14s %10s -> %-10s  %s" % (r["word"], r["old"], r["new"], r["rule"]))
    for s in record["skipped"]:
        if s.get("current") == "%#010x" % 0:
            continue            # the placeholder zeros of an unused instance slot
        print("  skipped %-14s occ%s = %s : %s"
              % (s["word"], s.get("occurrence"), s.get("current"), s["reason"]))
    if record["unfitted"]:
        print("  WARNING: %d occurrence(s) belong to a field that is NOT fitted and keep the "
              "plan's value:" % len(record["unfitted"]))
        for u in record["unfitted"]:
            print("    unfitted %-14s occurrence %d = %s  (%s)"
                  % (u["word"], u["occurrence"], u["current"], u["why"]))
    if not record["rewritten"] and record["skipped"]:
        print("  hint: no word was rewritten -- if the plan was built for a different k/s/p than "
              "the target, pass --src-k/--src-s/--src-p so the source-side guard can verify it")

    if a.self_check:
        # check-only mode (no --out) verifies the plan AS IT IS: rewriting it in memory first
        # would make the check pass by construction and hide exactly the disagreement it is
        # there to find.
        checked = plan if a.out is None else out
        problems = self_check(plan, checked, record, target, rules)
        if problems:
            print("SELF-CHECK FAILED: %d problem(s)" % len(problems))
            for p in problems:
                print("   ", p)
            return 2
        print("self-check: %d claimed word(s) recomputed, %s agrees"
              % (len(record["claimed"]),
                 "the plan" if a.out is None else "the output"))
    if a.strict_unfitted and record["unfitted"]:
        print("STRICT: %d unfitted occurrence(s) -- refusing to certify the plan"
              % len(record["unfitted"]))
        return 4
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
