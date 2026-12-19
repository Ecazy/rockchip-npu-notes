#!/usr/bin/env python3
"""Per-node operand pointers for a chain plan (C-518).

The chain emitter rewrites only operand A (DPU_RDMA+0x054) per node; operand B is written once
for the whole task and stays bound to io_addr1.  A node whose second operand comes from a previous
node's INTERNAL buffer therefore reads the io slot and produces wrong numbers (C-514/C-515).

This transform reads the plan's own spec (fuse.spec points at the spec file) and rewrites, for every
node instance, the operand words that belong to a previous node's output:

    DPU_RDMA+0x054        <- node.a
    DPU_RDMA+0x058/05c/050 <- node.b

Names that are container inputs keep their io slot; `const:` operands are left to the const path.
"""
import argparse, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rk1828_lifetimes as lt

OUTW, KICK = 0xFFF04030, 0xFFF00808
WORD_A = [0xFFF05054]
WORD_B = [0xFFF05058, 0xFFF0505C, 0xFFF05050]


def _ref(seq, addr):
    for e in seq:
        if e.get("kind") == "w" and e.get("addr") == addr:
            return e, "value"
        if e.get("kind") in ("v", "v16", "v8"):
            st = 4 if e["kind"] == "v" else (2 if e["kind"] == "v16" else 1)
            for i in range(len(e.get("words") or [])):
                if e["addr"] + st * i == addr:
                    return e["words"], i
    return None


def patch(plan):
    spec_path = (plan.get("fuse") or {}).get("spec")
    if not spec_path or not Path(spec_path).exists():
        raise SystemExit("plan has no readable fuse.spec")
    spec = json.loads(Path(spec_path).read_text())
    nodes = spec["nodes"]
    inst = lt.instances(plan["trace"])
    if len(inst) < len(nodes):
        raise SystemExit("plan has %d instances for %d nodes" % (len(inst), len(nodes)))
    buffers = {}
    for k, node in enumerate(nodes):
        ref = _ref(inst[k], OUTW)
        if ref is None:
            raise SystemExit("node %d has no output pointer" % k)
        holder, key = ref
        if not isinstance(holder, dict):
            raise SystemExit("node %d output pointer lives in a burst; unsupported" % k)
        buffers[node["out"]] = int((holder.get("src") or {}).get("addend") or 0)
    changed = []
    for k, node in enumerate(nodes):
        for words, name in ((WORD_A, node.get("a")), (WORD_B, node.get("b"))):
            if name in buffers:
                for addr in words:
                    ref = _ref(inst[k], addr)
                    if ref is None:
                        continue
                    holder, key = ref
                    old = holder[key] if isinstance(holder, dict) else holder[key]
                    if isinstance(holder, dict):
                        holder["src"] = {"slot": "internal_addr", "addend": buffers[name]}
                    else:
                        raise SystemExit("operand word 0x%x of node %d lives in a burst" % (addr, k))
                    changed.append({"node": k, "word": "0x%x" % addr, "operand": name,
                                    "addend": "0x%x" % buffers[name]})
    return changed, buffers


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    plan = json.loads(Path(a.plan).read_text())
    changed, buffers = patch(plan)
    Path(a.out).write_text(json.dumps(plan, indent=1))
    print("node buffers:", {k: hex(v) for k, v in buffers.items()})
    print("rewritten operand words:", len(changed))
    for c in changed[:8]:
        print("   node %d %s <- %s + 0x%x" % (c["node"], c["word"], c["operand"], int(c["addend"], 16)))
    if a.json:
        Path(a.json).write_text(json.dumps({"changed": changed, "buffers": buffers}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
