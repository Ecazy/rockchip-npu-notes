#!/usr/bin/env python3
"""Generate all B2 freeze manifests from the frozen offline artifacts."""
from __future__ import annotations
import argparse, hashlib, json, shutil, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
B1 = REPO / "research" / "rk1828-program"
sys.path.insert(0, str(B1 / "tools"))
import rk1828_onboard as ob


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def pin(p): return {"path": str(Path(p).resolve()), "sha256": sha(p), "bytes": Path(p).stat().st_size}


def health_block():
    exe = shutil.which("rknn3_model_test") or "rknn3_model_test"
    return {"oracle": ob.HEALTH_ORACLE, "executable": pin(exe),
            "model": pin(ob.HEALTH_MODEL), "weight": pin(ob.HEALTH_WEIGHT),
            "input": pin(ob.HEALTH_INPUT)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", required=True)
    ap.add_argument("--audit", required=True)
    ap.add_argument("--dataflow", required=True)
    ap.add_argument("--references", required=True)
    ap.add_argument("--reference-check", required=True)
    ap.add_argument("--prediction", required=True)
    ap.add_argument("--c160-model", required=True)
    ap.add_argument("--variant-weight", required=True)
    ap.add_argument("--task1-weight", required=True)
    ap.add_argument("--input-a", required=True)
    ap.add_argument("--input-b", required=True)
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    build = json.loads(Path(a.build).read_text())
    refs = json.loads(Path(a.references).read_text())
    health = health_block()
    prov = {
        "build": pin(a.build), "audit": pin(a.audit), "dataflow": pin(a.dataflow),
        "references": pin(a.references), "reference_check": pin(a.reference_check),
        "prediction": pin(a.prediction),
        "b1_runner": pin(B1 / "tools" / "rk1828_b1_scmtc_runner.py"),
        "b1_entry": pin(B1 / "tools" / "rk1828_b1_scmtc_entry.py"),
        "task0_command": pin(build["outputs"]["task0_command"]["path"]),
        "task1_command": pin(build["outputs"]["task1_command"]["path"]),
    }
    def expected(task_index, name, key, budget):
        return {"task_index": task_index, "name": name, **pin(refs[key]["path"]), "budget": float(budget)}

    def freeze(experiment, model, weight, inputs, expecteds, single, distinct, acceptance,
               injected_failure=None):
        rec = {"schema": "rk1828-b2-freeze/v1", "experiment": experiment,
               "frozen_at_local": "2026-11-28", "status": "frozen_for_single_attempt",
               "candidate": {"model": pin(model), "weight": pin(weight), "inputs": inputs,
                             "expected": expecteds, "expected_shape": [1, 16, 20, 14],
                             "single_output": single,
                             "require_distinct_outputs": distinct,
                             "core_mask": "0x2", "loops": 1, "timeout_s": 60},
               "health": health, "provenance": prov,
               "run": {"no_retry": True, "device_calls_per_invocation": 1},
               "acceptance": acceptance, "scope": "B2 single-core dependency; M3 only"}
        if injected_failure is not None:
            rec["injected_failure"] = injected_failure
        return rec

    task0_expected = [expected(0, "Zfull", "zfull_A", refs["zfull_A"]["budget_refmax_over_256"])]
    task1a_expected = [expected(0, "Y", "y-fp16_A", refs["y-fp16_A"]["budget_refmax_over_256"])]
    task1b_expected = [expected(0, "Y", "y-fp16_B", refs["y-fp16_B"]["budget_refmax_over_256"])]
    depa_expected = [
        expected(0, "Zfull", "zfull_A", refs["zfull_A"]["budget_refmax_over_256"]),
        expected(1, "Y", "y-fp16_A", refs["y-fp16_A"]["budget_refmax_over_256"]),
    ]
    depb_expected = [
        expected(0, "Zfull", "zfull_B", refs["zfull_B"]["budget_refmax_over_256"]),
        expected(1, "Y", "y-fp16_B", refs["y-fp16_B"]["budget_refmax_over_256"]),
    ]
    inputs_a = [{"name": "input", **pin(a.input_a)}]
    inputs_zslice_a = [{"name": "input", **pin(refs["zslice-fp16_A"]["path"])}]
    inputs_zslice_b = [{"name": "input", **pin(refs["zslice-fp16_B"]["path"])}]
    common_acc = ["exit0/global completed/fresh outputs", "health before/after oracle"]
    task0 = freeze("B2 Task0 single-Task baseline A", a.c160_model, a.variant_weight,
                   inputs_a, task0_expected, True, False,
                   common_acc + ["Zfull max_abs_diff vs raw reference <= budget",
                                 "two planned runs must both pass; each run is one device call"])
    task1a = freeze("B2 Task1 single-Task baseline A (prepared Zslice_A)", a.c160_model,
                    a.task1_weight, inputs_zslice_a, task1a_expected, True, False,
                    common_acc + ["Y max_abs_diff vs Y_ref_A <= budget",
                                  "two planned runs must both pass; each run is one device call"])
    task1b = freeze("B2 Task1 single-Task baseline B (prepared Zslice_B)", a.c160_model,
                    a.task1_weight, inputs_zslice_b, task1b_expected, True, False,
                    common_acc + ["Y max_abs_diff vs Y_ref_B <= budget", "one planned run"])
    depa = freeze("B2 dependent A: X_A -> Task0 Z_A -> Task1 Y_A", build["outputs"]["model"]["path"],
                  build["outputs"]["weight"]["path"], inputs_a, depa_expected, False, True,
                  common_acc + ["host sees 1 input and 2 outputs",
                                "Zfull_A and Y_A each within own budget",
                                "outputs are distinct and each is closer to its own reference",
                                "two planned runs pass bitwise identically"])
    depb = freeze("B2 dependent B: X_B -> Task0 Z_B -> Task1 Y_B", build["outputs"]["model"]["path"],
                  build["outputs"]["weight"]["path"], [{"name": "input", **pin(a.input_b)}],
                  depb_expected, False, True,
                  common_acc + ["host sees 1 input and 2 outputs",
                                "Zfull_B and Y_B each within own budget",
                                "Y_B must not equal Y_A/static A baseline",
                                "one planned run"])
    # Failure injection: Task0 is given input-a but deliberately verifies against B's Z.
    fail_expected = [expected(0, "Zfull", "zfull_B", refs["zfull_B"]["budget_refmax_over_256"])]
    fail = freeze("B2 failure propagation: Task0 expected-value injection", a.c160_model,
                  a.variant_weight, inputs_a, fail_expected, True, False,
                  ["Task0 device run completes but verdict must be FAIL due injected expectation mismatch",
                   "Task1 child invocation count must be 0",
                   "no Task1 output and no normal completion report",
                   "health before/after oracle; one Task0 device call only"],
                  injected_failure={"kind": "software_expected_value_mismatch",
                                    "task0_input": "input-a.npy",
                                    "task0_expected_override": "zfull_B.npy (B reference)",
                                    "expected_result": "Task0 FAILED -> Task1 NOT_SUBMITTED",
                                    "safe": "No hardware register writes; only the host acceptance predicate is changed."})
    names = {"task0": task0, "task1a": task1a, "task1b": task1b,
             "dependent_a": depa, "dependent_b": depb, "failure": fail}
    hashes = {}
    for name, rec in names.items():
        p = out / ("freeze-b2-%s.json" % name)
        p.write_text(json.dumps(rec, indent=1) + "\n")
        hashes[name] = {"path": str(p.resolve()), "sha256": sha(p)}
    print(json.dumps({"freezes": hashes}, indent=1))


if __name__ == "__main__":
    raise SystemExit(main())
