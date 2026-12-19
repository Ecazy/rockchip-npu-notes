#!/usr/bin/env python3
"""Retarget a recovered command trace to another geometry, from a FROZEN machine-readable spec.

Why this shape: the main line must eventually stop replaying a vendor trace and start
*generating* the configuration.  A full prior-less generator is not possible yet -- one field
(the per-instance factor pair) was taken from target feedback in C-59 and its rule is still
unknown (U-05).  What IS established is the *spatial* part of the field map: 11 words that
follow closed-form expressions in (ih, iw, oh, ow, ic).  This tool applies exactly those
expressions, from a frozen JSON spec, and does nothing else:

  * every retargeted word must be named in the spec with an expression, its block/offset and
    which occurrences of that address it applies to;
  * words whose geometry dependence is NOT established are copied unchanged and listed in
    the spec's `frozen_values` with a reason, so a reader can see what is still a replay;
  * the tool refuses to run if a spec expression touches a name outside the geometry dict, if
    an address does not exist in the template, or if an occurrence index is out of range;
  * the emitted trace is byte-for-byte the template except for the listed words, and the
    record carries the full diff, the template hash and the spec hash.

Usage:
  python3 rk1828_cfg_retarget.py --spec s.json --out-trace t.json --json rec.json
  python3 rk1828_cfg_retarget.py --spec s.json --check-self        # target == template => no diff
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import sys

# (name, base, size).  DDMA is a 0x400 window: with a 0x1000 window it swallowed the CORE
# block at 0xFFF03000, so 0xFFF03024 was named "DDMA+0xc24" instead of "CORE+0x024" --
# reviewer R44 P2-3.  The legacy tuple is kept so the already-frozen v1..v3 specs replay
# bit-for-bit with their original names (see --legacy-blocks).
_HERE = os.path.dirname(os.path.abspath(__file__))
PROGRAM_ROOT = os.path.dirname(_HERE)


def resolve_path(p: str) -> str:
    """Resolve a spec/trace path relative to the program root when it is not CWD-relative.

    Specs store repo-relative paths (e.g. `results/.../vendor-trace.json`); running the tools
    from the repository root instead of `research/rk1828-program` used to break them.
    """
    if not p or os.path.isabs(p) or os.path.exists(p):
        return p
    cand = os.path.join(PROGRAM_ROOT, p)
    return cand if os.path.exists(cand) else p


BLOCKS = (("PC", 0xFFF00000, 0x1000), ("CNA", 0xFFF01000, 0x1000), ("DDMA", 0xFFF02400, 0x400),
          ("CORE", 0xFFF03000, 0x1000), ("DPU", 0xFFF04000, 0x1000),
          ("DPU_RDMA", 0xFFF05000, 0x1000))
BLOCKS_LEGACY = (("PC", 0xFFF00000), ("CNA", 0xFFF01000), ("DDMA", 0xFFF02400),
                 ("CORE", 0xFFF03000), ("DPU", 0xFFF04000), ("DPU_RDMA", 0xFFF05000))
_LEGACY = {"on": False}

_ALLOWED_OPS = (ast.Add, ast.Sub, ast.Mult, ast.FloorDiv, ast.Mod, ast.LShift,
                ast.RShift, ast.BitOr, ast.BitAnd, ast.BitXor, ast.USub)


class SpecError(SystemExit):
    pass


def name_of(addr: int) -> str:
    if _LEGACY["on"]:
        for name, base in BLOCKS_LEGACY:
            if base <= addr < base + 0x1000:
                return "%s+%#05x" % (name, addr - base)
        return "abs%#x" % addr
    for name, base, size in BLOCKS:
        if base <= addr < base + size:
            return "%s+%#05x" % (name, addr - base)
    return "abs%#x" % addr


def addr_of(name: str) -> int:
    """Inverse of name_of for spec keys ('CORE+0x024' -> 0xFFF03024)."""
    if name.startswith("abs"):
        return int(name[3:], 16)
    blk, off = name.split("+")
    for nm, base, _size in BLOCKS:
        if nm == blk:
            return base + int(off, 16)
    raise SpecError("unknown block %r in %r" % (blk, name))


def _balanced_factors(m: int) -> tuple:
    """Most balanced factor pair of m (a <= b, smallest b).  Four vendor traces agree that
    this is how the compiler picks the per-instance tile factor pair (see CLAIMS C-82)."""
    best = None
    for a in range(1, int(m ** 0.5) + 1):
        if m % a == 0:
            b = m // a
            if best is None or b < best[1]:
                best = (a, b)
    if best is None:
        raise SpecError("no factor pair for %d" % m)
    return best


BUILTINS = {"fac_a": lambda m: _balanced_factors(int(m))[0],
            "fac_b": lambda m: _balanced_factors(int(m))[1]}


def evaluate(expr: str, env: dict) -> int:
    """Integer-only evaluator: no names beyond `env`, no calls, no attributes."""
    tree = ast.parse(expr, mode="eval")

    def walk(node):
        if isinstance(node, ast.Expression):
            return walk(node.body)
        if isinstance(node, ast.Constant):
            if not isinstance(node.value, int):
                raise SpecError("non-integer constant in %r" % expr)
            return node.value
        if isinstance(node, ast.IfExp):
            return walk(node.body) if walk(node.test) else walk(node.orelse)
        if isinstance(node, ast.Compare):
            left = walk(node.left)
            for op, right_node in zip(node.ops, node.comparators):
                right = walk(right_node)
                ok = (isinstance(op, ast.Eq) and left == right) or \
                     (isinstance(op, ast.NotEq) and left != right) or \
                     (isinstance(op, ast.Lt) and left < right) or \
                     (isinstance(op, ast.LtE) and left <= right) or \
                     (isinstance(op, ast.Gt) and left > right) or \
                     (isinstance(op, ast.GtE) and left >= right)
                if not ok:
                    return 0
                left = right
            return 1
        if isinstance(node, ast.BoolOp):
            vals = [walk(v) for v in node.values]
            return int(all(vals)) if isinstance(node.op, ast.And) else int(any(vals))
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in BUILTINS:
                raise SpecError("only %s may be called (%r)" % (sorted(BUILTINS), expr))
            if node.keywords:
                raise SpecError("keyword arguments not allowed in %r" % expr)
            return BUILTINS[node.func.id](*[walk(a) for a in node.args])
        if isinstance(node, ast.Name):
            if node.id not in env:
                raise SpecError("unknown name %r in %r (allowed: %s)"
                                % (node.id, expr, sorted(env)))
            return int(env[node.id])
        if isinstance(node, ast.BinOp):
            if not isinstance(node.op, _ALLOWED_OPS):
                raise SpecError("operator %s not allowed in %r"
                                % (type(node.op).__name__, expr))
            a, b = walk(node.left), walk(node.right)
            op = node.op
            if isinstance(op, ast.Add):
                return a + b
            if isinstance(op, ast.Sub):
                return a - b
            if isinstance(op, ast.Mult):
                return a * b
            if isinstance(op, ast.FloorDiv):
                return a // b
            if isinstance(op, ast.Mod):
                return a % b
            if isinstance(op, ast.LShift):
                return a << b
            if isinstance(op, ast.RShift):
                return a >> b
            if isinstance(op, ast.BitOr):
                return a | b
            if isinstance(op, ast.BitAnd):
                return a & b
            if isinstance(op, ast.BitXor):
                return a ^ b
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -walk(node.operand)
        raise SpecError("unsupported expression %r" % expr)

    return walk(tree)


def geometry_env(g: dict) -> dict:
    """Expand the declared geometry into the names the expressions may use."""
    need = ("ih", "iw", "ic", "oc", "k", "s", "p")
    missing = [n for n in need if n not in g]
    if missing:
        raise SpecError("geometry is missing %s" % missing)
    ih, iw, k, s, p = g["ih"], g["iw"], g["k"], g["s"], g["p"]
    oh = (ih + 2 * p - k) // s + 1
    ow = (iw + 2 * p - k) // s + 1
    env = dict(g)
    N = oh * ow
    # Column width of the plane split (DPU/RDMA instance-1 `w4`): 32 (= 2*oc) when the plane
    # both fits in >= 10 rows of 32 AND divides evenly by 32, else 16 (= oc).  The
    # divisibility term is NOT optional (reviewer R60 P2): every 32-wide sample so far also
    # happened to be divisible by 32, so size and divisibility were confounded; N=336
    # (N%32 == 16) cannot be written as an integer a*32 at all.
    env.update({"oh": oh, "ow": ow, "N": N, "HW": N, "L": 16 * N - 1})
    env["cols"] = 32 if (N % 32 == 0 and N >= 320) else 16
    env["rows"] = N // env["cols"]
    return env


def flatten(trace: dict) -> list:
    """All writes in order as dicts: {global index, addr, value, kind, entry, sub}."""
    out = []
    for ei, e in enumerate(trace["trace"]):
        if e["kind"] == "w":
            out.append({"i": len(out), "addr": e["addr"], "value": e["value"],
                        "kind": "w", "entry": ei, "sub": None, "src": e.get("src")})
        elif e["kind"] == "v":
            for si, v in enumerate(e["words"]):
                out.append({"i": len(out), "addr": e["addr"] + 4 * si, "value": v,
                            "kind": "v", "entry": ei, "sub": si, "src": None})
    return out


def occurrences(writes: list) -> dict:
    occ = {}
    for w in writes:
        occ.setdefault(name_of(w["addr"]), []).append(w["i"])
    return occ


def retarget(trace: dict, spec: dict) -> tuple:
    src_env = geometry_env(spec["template_geometry"])
    dst_env = geometry_env(spec["target_geometry"])
    writes = flatten(trace)
    occ = occurrences(writes)
    diff = []
    for entry in spec["formula_words"]:
        key = entry["word"]
        if key not in occ:
            raise SpecError("spec word %r does not appear in the template trace" % key)
        sel = entry.get("occ", "all")
        idxs = occ[key] if sel == "all" else [occ[key][k] for k in sel]
        want = evaluate(entry["expr"], dst_env) & 0xFFFFFFFF
        # sanity: the same expression must reproduce the template's own value
        expect_src = evaluate(entry["expr"], src_env) & 0xFFFFFFFF
        for k, gi in enumerate(idxs):
            if entry.get("verify_template", True) and writes[gi]["value"] != expect_src:
                raise SpecError(
                    "formula for %r does not reproduce the template: occurrence %s is %#x, "
                    "the expression gives %#x -- the field map is not trusted for this word"
                    % (key, k, writes[gi]["value"], expect_src))
            if writes[gi]["value"] != want:
                diff.append({"write_index": gi, "word": key, "occurrence": k,
                             "before": hex(writes[gi]["value"]), "after": hex(want),
                             "expr": entry["expr"]})
    frozen = set(spec.get("frozen_values", {}))
    touched = {d["word"] for d in diff}
    clash = frozen & touched
    if clash:
        raise SpecError("words listed as frozen but also retargeted: %s" % sorted(clash))
    for entry in spec["formula_words"]:
        if entry["word"] in frozen:
            raise SpecError("%r is both frozen and retargeted" % entry["word"])

    out = json.loads(json.dumps(trace))          # deep copy
    for d in diff:
        w = writes[d["write_index"]]
        value = int(d["after"], 16)
        if w["kind"] == "w":
            ev = out["trace"][w["entry"]]
            delta = (value - w["value"]) & 0xFFFFFFFF
            ev["value"] = value
            if isinstance(ev.get("src"), dict):
                # The emitter does NOT use `value` for runtime-derived words: it recomputes
                # `exec_params[slot] + addend` and ignores the literal.  Only the addend
                # carries the geometry, so the retarget must move the addend too -- changing
                # `value` alone silently produces the template's number (E30c's first build).
                old_add = ev["src"].get("addend", 0)
                ev["src"]["addend"] = (old_add + delta) & 0xFFFFFFFF
                d["src_addend"] = {"slot": ev["src"].get("slot"),
                                   "before": hex(old_add),
                                   "after": hex(ev["src"]["addend"])}
        else:
            out["trace"][w["entry"]]["words"][w["sub"]] = value
    return out, {"template_geometry": spec["template_geometry"],
                 "target_geometry": spec["target_geometry"],
                 "template_env": src_env, "target_env": dst_env,
                 "diff": diff, "n_diff": len(diff),
                 "n_writes": len(writes),
                 "frozen_values": spec.get("frozen_values", {})}


def compare_plans(generated: dict, reference: dict) -> list:
    """Full-plan comparison: every write's address, value AND src {slot, addend}.

    Reviewer R55 P2-2: validating only the formulas a spec *chooses* cannot certify the
    expanded plan, because uncovered positions silently inherit the template's values.
    This walks both flattened write lists and reports every difference.
    """
    G, R = flatten(generated), flatten(reference)
    out = []
    if len(G) != len(R):
        out.append({"kind": "shape", "generated": len(G), "reference": len(R)})
    ge = [e for e in generated["trace"] if e["kind"] in ("w", "v")]
    re_ = [e for e in reference["trace"] if e["kind"] in ("w", "v")]
    for i, (g, r) in enumerate(zip(G, R)):
        if g["addr"] != r["addr"]:
            out.append({"kind": "addr", "i": i, "generated": hex(g["addr"]),
                        "reference": hex(r["addr"])})
        if g["value"] != r["value"]:
            out.append({"kind": "value", "i": i, "word": name_of(r["addr"]),
                        "generated": hex(g["value"]), "reference": hex(r["value"])})
    # src provenance must be compared per FLATTENED write, not per raw event: a 2-word
    # vector burst and two scalar writes expand to the same addresses/values, so pairing by
    # event would silently drop the runtime-address binding of the second word
    # (reviewer R56 P2).
    for i, (g, r) in enumerate(zip(G, R)):
        if (g.get("src") or None) != (r.get("src") or None):
            out.append({"kind": "src", "i": i, "word": name_of(r["addr"]),
                        "generated": g.get("src"), "reference": r.get("src")})
    # an event kind/grouping mismatch means the layouts differ even when the expansion
    # matches; refuse to certify such a pair instead of reporting "no difference"
    gk = [e["kind"] for e in generated["trace"] if e["kind"] in ("w", "v")]
    rk = [e["kind"] for e in reference["trace"] if e["kind"] in ("w", "v")]
    if gk != rk:
        out.append({"kind": "grouping", "generated_events": len(gk), "reference_events": len(rk),
                    "note": "event kind sequence differs (burst vs scalar layout)"})
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True)
    ap.add_argument("--out-trace", default=None)
    ap.add_argument("--json", default=None)
    ap.add_argument("--legacy-blocks", action="store_true",
                    help="use the pre-R44 block windows so a frozen v1..v3 spec replays "
                         "with its original word names")
    ap.add_argument("--compare-trace", default=None,
                    help="compare the generated plan against this reference trace: every "
                         "address, value and src {slot, addend} must match")
    ap.add_argument("--check-self", action="store_true",
                    help="retarget the template onto its own geometry: the diff must be empty")
    a = ap.parse_args()
    _LEGACY["on"] = bool(a.legacy_blocks)
    spec = json.load(open(a.spec))
    spec["template_trace"] = resolve_path(spec["template_trace"])
    trace = json.load(open(spec["template_trace"]))
    if a.check_self:
        spec = json.loads(json.dumps(spec))
        spec["target_geometry"] = spec["template_geometry"]
    out, rec = retarget(trace, spec)
    rec["spec"] = os.path.abspath(a.spec)
    rec["spec_sha256"] = hashlib.sha256(open(a.spec, "rb").read()).hexdigest()
    rec["template_trace"] = os.path.abspath(spec["template_trace"])
    rec["template_sha256"] = hashlib.sha256(open(spec["template_trace"], "rb").read()).hexdigest()
    print("geometry %s -> %s : %d of %d writes change"
          % (rec["template_geometry"], rec["target_geometry"], rec["n_diff"], rec["n_writes"]))
    for d in rec["diff"]:
        print("  #%-3d %-14s occ%d  %-12s -> %-12s   (%s)"
              % (d["write_index"], d["word"], d["occurrence"],
                 d["before"], d["after"], d["expr"]))
    if a.check_self and rec["n_diff"]:
        print("SELF-CHECK FAILED: retargeting onto the template's own geometry changed %d words"
              % rec["n_diff"])
        return 2
    if a.compare_trace:
        ref = json.load(open(a.compare_trace))
        diffs = compare_plans(out, ref)
        rec["compare_trace"] = os.path.abspath(a.compare_trace)
        rec["compare_differences"] = diffs
        print("full-plan comparison vs %s: %d difference(s)" % (a.compare_trace, len(diffs)))
        for d in diffs[:20]:
            print("   ", d)
        if diffs:
            if a.json:
                json.dump(rec, open(a.json, "w"), indent=1)
            return 3
    if a.out_trace:
        open(a.out_trace, "w").write(json.dumps(out, indent=1))
        rec["out_trace"] = os.path.abspath(a.out_trace)
        rec["out_sha256"] = hashlib.sha256(open(a.out_trace, "rb").read()).hexdigest()
        print("wrote %s" % a.out_trace)
    if a.json:
        json.dump(rec, open(a.json, "w"), indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
