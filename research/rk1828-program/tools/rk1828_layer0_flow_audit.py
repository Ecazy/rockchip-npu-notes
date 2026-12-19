#!/usr/bin/env python3
"""Recompute terminal-forward correctness and paired performance from bound artifacts."""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np

import rk1828_onboard as onboard
import rk1828_layer0_replay_run as replay
import rk1828_command_scan as command_scan
import rk1828_emulate as emulate
from rk1828_layer0_output_forward import PLAN_SHA256, forward_terminal_copies, require
from rk1828_plan_tasks import trace_digest
from rk1828_schedule_timing import analyse_pairs, parse_timings
from rk1828_trace_sub import parse_header

BASE = Path(__file__).resolve().parents[1]
FROZEN = BASE / "results/2026-12-08-layer0-shared-output"
ORIGINAL = BASE / "results/2026-12-01-official-layer"


def health_log(path):
    text = Path(path).read_text()
    require(onboard.ORACLE_RE.findall(text) == [onboard.HEALTH_ORACLE]
            and "All 1 loops completed successfully" in text and "rknn3_destroy success" in text,
            "health log does not prove the complete frozen baseline: " + str(path))


def score_output(output_path, vendor_path, reference_path):
    actual, vendor, reference = (np.load(path) for path in (output_path, vendor_path, reference_path))
    gates = replay.compare_outputs(actual, vendor, reference)
    require(all(gate["ok"] for gate in gates), "full numerical acceptance failed: " + str(output_path))
    require(np.array_equal(actual.astype(np.float16).view(np.uint16), vendor.astype(np.float16).view(np.uint16)),
            "full FP16 bit equivalence failed: " + str(output_path))
    return {"d3": gates[0], "d4": gates[1], "d5": gates[2]}


def audit_program(model, build, plan):
    blob = Path(model).read_bytes()
    header = parse_header(blob)
    entry = header["entry"] + 0x10
    code_start = int(build["code_sub"], 0)
    code_end = int(build["self_check_exit"]["code_hi"], 0)
    require(entry == code_start, "actual entry does not address our first instruction")
    sub = header["sub_base"]
    with tempfile.TemporaryDirectory() as directory:
        assembly = command_scan.disassemble_llvm(blob[sub + code_start:sub + code_end], code_start, directory)
        instructions, _ = command_scan.parse_llvm(assembly)
    decoded = {instruction["pc"]: instruction for instruction in instructions}
    output_base = 0x03330000

    class ObservedMachine(emulate.Emu):
        def store(self, address, value, size=4, taint=None):
            if address < output_base + 322560 and address + size > output_base:
                self.numeric_stores.append({"pc": self.pc, "address": address, "bytes": size})
            return super().store(address, value, size=size, taint=taint)

        def store16(self, address, value):
            if address < output_base + 322560 and address + 2 > output_base:
                self.numeric_stores.append({"pc": self.pc, "address": address, "bytes": 2})
            return super().store16(address, value)

    machine = ObservedMachine(blob[sub:] + bytes(0x40000), entry, 200000, decoded)
    machine.numeric_stores = []
    ep = header["exec_params_sub"]
    machine.dev.update({4: 0x00030067, ep: 0x45584D44, ep + 4: 0, ep + 8: 0x01110000,
                        ep + 0x50: 1, ep + 0x88: 0x02220000, ep + 0x90: output_base,
                        ep + 0x10: 0x04440000})
    machine.csr_done_seq = [0, 0x80000000, 0x80000100]
    executed = set()
    while machine.steps < machine.budget:
        position = machine.pc
        executed.add(position)
        require(code_start <= position < code_end, "execution escaped own code")
        if not machine.step():
            break
        if machine.pc == position:
            break
    require(machine.status == "ok" and machine.steps < machine.budget
            and blob[sub + machine.pc:sub + machine.pc + 4] == b"\x6f\x00\x00\x00",
            "busy/done program did not reach its intended bounded tail")
    require(not machine.numeric_stores, "CPU writes numeric output on the successful path")

    def writes(events):
        expanded = []
        for event in events:
            kind = event["kind"]
            if kind == "w":
                expanded.append((event["addr"], event["value"] & 0xFFFFFFFF))
            elif kind in ("v", "v16", "v8"):
                width = {"v": 4, "v16": 2, "v8": 1}[kind]
                expanded.extend((event["addr"] + width * index, value & ((1 << (width * 8)) - 1))
                                for index, value in enumerate(event["words"]))
        return expanded

    expected_events, polls = [], 0
    for event in plan["trace"]:
        expected_events.append(event)
        if event["kind"] == "poll":
            if polls:
                expected_events += [{"kind": "w", "addr": 0xFFF00040, "value": 0x007FFFFF},
                                    {"kind": "w", "addr": 0xFFF00804, "value": 1}]
            polls += 1
    expected_events.append({"kind": "w", "addr": 0xFFF00060, "value": 1})
    require(writes(machine.trace) == writes(expected_events), "full busy/done ordered writes differ from transformed plan")
    kicks = sum(event["kind"] == "w" and event.get("addr") == 0xFFF00808 for event in machine.trace)
    require(kicks == 187 and polls == 189, "actual generated kick/poll contract differs")
    return {"entry_sub": hex(entry), "executed_pc_bounds": [hex(min(executed)), hex(max(executed))],
            "all_instructions_in_own_code": True, "cpu_stores_to_numeric_output": 0,
            "dpu_kicks": kicks, "logical_polls": polls, "csr_samples": machine.polls,
            "ordered_busy_done_write_match": True, "tail_pc": hex(machine.pc),
            "scope": "offline path audit only; hardware arithmetic and timing are not emulated"}


def audit(root):
    root = Path(root).resolve()
    baseline_plan_path = FROZEN / "plan.json"
    require(onboard.sha256_file(baseline_plan_path) == PLAN_SHA256, "baseline plan/header changed")
    source = json.loads(baseline_plan_path.read_text())
    variant = json.loads((root / "plan.json").read_text())
    expected, transformation = forward_terminal_copies(source, 187, 322560)
    require(variant["trace"] == expected["trace"] and variant["header"] == source["header"],
            "variant is not the single certified flow decision")
    require(trace_digest(variant["trace"]) == transformation["transformed_trace_sha256"], "trace binding failed")
    model_hash, baseline_hash = onboard.sha256_file(root / "model.rknn"), onboard.sha256_file(FROZEN / "model.rknn")
    weight_hash = onboard.sha256_file(replay.WEIGHT)
    build = json.loads((root / "build.json").read_text())
    require(build["self_check"] == "pass" and build["patched_sha256"] == model_hash
            and build["preserve_output"] and replay.check_container(str(root / "model.rknn"), str(root / "build.json"))["d1"],
            "candidate build/container binding failed")
    require((root / "rebuilt.rknn").read_bytes() == (root / "model.rknn").read_bytes(),
            "fresh rebuilt container differs")
    program = audit_program(root / "model.rknn", build, variant)
    manifest = json.loads((FROZEN / "acceptance-inputs/inputs.json").read_text())
    require([case["name"] for case in manifest["cases"]] == ["random-half", "random-wide", "random-small", "zero"],
            "complete frozen seeded cases required")
    cases = [("original", Path(replay.INPUT), Path(replay.REF), Path(replay.VENDOR_OUT))]
    for case in manifest["cases"]:
        directory = FROZEN / "acceptance-inputs" / case["name"]
        for name, key in (("input.npy", "input_sha256"), ("reference.npy", "reference_sha256"),
                          ("onnx-reference.npy", "onnx_reference_sha256")):
            require(onboard.sha256_file(directory / name) == case[key], "frozen CPU/input binding failed")
        reference, crosscheck = np.load(directory / "reference.npy"), np.load(directory / "onnx-reference.npy")
        require(reference.shape == crosscheck.shape == replay.SHAPE and np.isfinite(crosscheck).all()
                and np.isfinite(reference).all() and float(np.max(np.abs(reference - crosscheck))) <= 1e-4,
                "independent CPU cross-check failed")
        vendor = FROZEN / "acceptance" / case["name"] / "vendor/device-out.npy"
        vendor_record = json.loads((vendor.parent / "run.json").read_text())
        require(vendor_record["run"]["out_sha256"] == onboard.sha256_file(vendor)
                and vendor_record["input"]["input_sha256"] == case["input_sha256"]
                and vendor_record["model_sha256"] == onboard.sha256_file(replay.VENDOR)
                and vendor_record["weight_sha256"] == weight_hash, "vendor control binding failed")
        require(np.array_equal(np.load(vendor.parent / "input.npy"), np.load(directory / "input.npy")),
                "archived vendor input differs")
        cases.append((case["name"], directory / "input.npy", directory / "reference.npy", vendor))
    numeric = []
    for case, input_path, reference_path, vendor in cases:
        outputs, reports = [], []
        repeats = ("baseline", "ours", "repeat") if case == "original" else ("ours", "repeat")
        for repeat in repeats:
            directory = root / "acceptance" / case / repeat
            record = json.loads((directory / "run.json").read_text())
            output = directory / "device-out.npy"
            require(record["model_sha256"] == (baseline_hash if repeat == "baseline" else model_hash)
                    and record["weight_sha256"] == weight_hash
                    and record["input_sha256"] == onboard.sha256_file(input_path)
                    and record["reference_sha256"] == onboard.sha256_file(reference_path)
                    and record["vendor_output_sha256"] == onboard.sha256_file(vendor)
                    and record["run"]["exit_code"] == 0 and record["run"]["output_fresh"]
                    and record["run"]["out_sha256"] == onboard.sha256_file(output), "numeric invocation binding failed")
            require(np.array_equal(np.load(directory / "input.npy"), np.load(input_path)), "actual input differs")
            reports.append({"repeat": repeat, **score_output(output, vendor, reference_path)})
            if repeat != "baseline":
                outputs.append(np.load(output).astype(np.float16).view(np.uint16))
        require(np.array_equal(*outputs), "complete repeatability failed")
        numeric.append({"case": case, "fp16_bits_identical": True, "runs": reports})
    pairs, run_records = [], []
    for index in range(12):
        order = ["baseline", "candidate"] if index % 2 == 0 else ["candidate", "baseline"]
        pair = {"pair": index, "order": order}
        for arm in order:
            directory = root / "benchmark" / ("pair%02d-%s" % (index, arm))
            record = json.loads((directory / "run.json").read_text())
            expected_model = FROZEN / "model.rknn" if arm == "baseline" else root / "model.rknn"
            require(record["arm"] == arm and record["exit_code"] == 0
                    and record["model_sha256"] == onboard.sha256_file(expected_model)
                    and record["weight_sha256"] == weight_hash
                    and record["input_sha256"] == onboard.sha256_file(replay.INPUT)
                    and record["runner_sha256"] == onboard.sha256_file(record["command"][0])
                    and record["output_sha256"] == onboard.sha256_file(directory / "rt_output0.npy")
                    and record["log_sha256"] == onboard.sha256_file(directory / "device.log"),
                    "benchmark invocation binding failed")
            command = record["command"]
            require(command[1:] == [str(expected_model), replay.WEIGHT, "0x1", replay.INPUT, "", "0", "23", "0", "path", "none", "1"],
                    "benchmark execution conditions differ")
            for key in ("health_before", "health_after"):
                health = record[key]
                require(health["ok"] and health["exit_code"] == 0 and health["checksum"] == onboard.HEALTH_ORACLE,
                        "benchmark health record failed")
            score_output(directory / "rt_output0.npy", replay.VENDOR_OUT, replay.REF)
            pair[arm] = parse_timings((directory / "device.log").read_text(), 23)
            require(pair[arm] == record["timings"], "timing records differ from full raw logs")
            run_records.append(record)
        pairs.append(pair)
    require(len({record["runner_sha256"] for record in run_records}) == 1, "runner changed across comparison")
    for pair in pairs:
        for arm in ("baseline", "candidate"):
            require(max(row["run_ms"] for row in pair[arm]) < 2 * 5.198, "observed runtime degradation")
    timing = analyse_pairs(pairs)
    require(timing["verdict"] == "PASS", "no preregistered performance benefit")
    health_logs = sorted(root.rglob("health-*.log"))
    require(len(health_logs) == 70, "all 70 pre/post health logs required")
    for path in health_logs:
        health_log(path)
    return {"verdict": "PASS", "scope": "fixed Layer 0 terminal-output forwarding; not complete control-capability migration",
            "candidate_model_sha256": model_hash, "baseline_model_sha256": baseline_hash,
            "weight_sha256": weight_hash, "transformation": transformation, "program": program,
            "numeric_cases": numeric, "candidate_numeric_calls": 10, "baseline_numeric_calls": 1,
            "benchmark_invocations": 24, "health_logs": len(health_logs), "timing": timing}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--json", required=True)
    args = parser.parse_args()
    result = audit(args.root)
    Path(args.json).write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({key: result[key] for key in ("verdict", "candidate_numeric_calls",
                                                  "benchmark_invocations", "health_logs")}, indent=1))


if __name__ == "__main__":
    main()
