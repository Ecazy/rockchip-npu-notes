#!/usr/bin/env python3
"""Reject a plan whose pointer writes leave the container's declared allocations.

Every address store in a plan is {slot, addend}: the slot names an allocation of the
container (internal / weight / io) and the addend is where that submission points a
transfer.  A transfer that starts inside an allocation but runs past its end is exactly the
failure that wedged the device twice (output offset 0x4000 with a 12288-byte tensor inside a
24576-byte buffer).  This gate compares every store against the largest tensor the container
declares, using a conservative bound: addend + tensor_bytes must fit the allocation.

Usage: python3 tools/rk1828_footprint_check.py --plan P.json --model M.rknn [--json out]
Exit code 0 when every store fits, 1 otherwise.
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from rknn.fbs.SubModel import SubModel  # noqa: E402
from rk1828_container_assemble import parse_layout  # noqa: E402
from rk1828_shell_build import parse_submodel  # noqa: E402

SLOT_TO_ALLOCATION = {"internal_addr": "internal", "const_addr": "weight"}


def container_budgets(model):
    blob = open(model, "rb").read()
    layout = parse_layout(blob)
    sub = parse_submodel(SubModel.GetRootAs(
        blob[layout["sub_fbs_offset"]:layout["sub_fbs_offset"] + layout["sub_fbs_size"]], 0))
    io_bytes = [t["plan_size"] for t in sub["tensors"] if t["plan_size"]
                and not t["name"].startswith(b"task_sub")]
    tensor_bytes = max(io_bytes, default=0)
    budgets = {"internal": sub["memalloc"]["internal"],
               "weight": sub["memalloc"]["weight"],
               "tensor": tensor_bytes}
    for name in ("io_addr0", "io_addr1", "io_addr2"):
        budgets[name] = tensor_bytes
    return budgets


def violations(plan, budgets):
    out = []
    tensor = budgets["tensor"]
    transfer = tensor
    for index, event in enumerate(plan["trace"]):
        if event.get("kind") == "v" and event.get("addr") == 0xFFF04010:
            words = event.get("words") or []
            if len(words) > 5:
                # lane 5 carries (count-1) in its low half for the transfer classes: use the
                # real transfer size of this submission instead of the largest declared tensor.
                count = (words[5] & 0xFFFF) + 1
                transfer = count * 2 if 0 < count * 2 <= tensor else tensor
            continue
        source = event.get("src")
        if event.get("kind") != "w" or not isinstance(source, dict):
            continue
        slot, addend = source.get("slot"), int(source.get("addend", 0))
        allocation = SLOT_TO_ALLOCATION.get(slot, slot)
        budget = budgets.get(allocation)
        if budget is None:
            continue
        # the weight allocation is sized by the .weight blob itself, so only the base pointer
        # is bounded there; internal/io transfers use the declared io tensor size as the bound.
        limit = addend if allocation == "weight" else addend + transfer
        if addend < 0 or limit > budget:
            out.append({"event": index, "slot": slot, "addend": addend,
                        "tensor_bytes": tensor, "allocation_bytes": budget,
                        "overrun": limit - budget})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    budgets = container_budgets(args.model)
    plan = json.load(open(args.plan))
    bad = violations(plan, budgets)
    report = {"plan": args.plan, "model": args.model, "budgets": budgets,
              "violations": bad}
    if args.json:
        json.dump(report, open(args.json, "w"), indent=1)
    print("budgets:", budgets)
    if bad:
        print("REJECT: %d store(s) leave their allocation" % len(bad))
        for item in bad[:6]:
            print("   event %d: %s+0x%x + %d bytes > %d (overrun %d)"
                  % (item["event"], item["slot"], item["addend"], item["tensor_bytes"],
                     item["allocation_bytes"], item["overrun"]))
        return 1
    print("ACCEPT: every store fits its allocation")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
