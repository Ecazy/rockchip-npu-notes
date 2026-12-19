#!/usr/bin/env python3
"""Build SmolLM layer 0 from our own pieces in one command.

Inputs are our own descriptions, not vendor command images:
  * the schedule description (schedule-rules.json) - our rule set, no emulator trace
  * the ONNX model - for the weight blob

Steps: rules -> plan -> our RV32 program -> container; ONNX -> .weight; then assemble.
See CLAIMS C-1630/C-1631/C-1639/C-1640 and specs/run-design-model.md section 17.

Usage
  tools/rk1828_selfbuild.py --onnx layer0.onnx --rules schedule-rules.json \
      --library config-library.json --layout symbolic-layout.json \
      --base vendor/model_full.rknn --out layer0.rknn --weight layer0.weight
"""
import argparse
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        sys.stderr.write(r.stdout + r.stderr)
        raise SystemExit("step failed: %s" % cmd[1])
    return r.stdout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--rules", required=True)
    ap.add_argument("--library", required=True)
    ap.add_argument("--layout", required=True)
    ap.add_argument("--base", required=True, help="container whose layout we reuse")
    ap.add_argument("--out", required=True)
    ap.add_argument("--weight", required=True)
    ap.add_argument("--plan", default=None)
    ap.add_argument("--rebuild-shell", action="store_true", help="serialize typed Header/SubModel sections")
    a = ap.parse_args()

    py = sys.executable
    plan = a.plan or (a.out + ".plan.json")

    run([py, os.path.join(HERE, "rk1828_schedule_rebuild.py"),
         "--schedule", a.rules, "--library", a.library, "--layout", a.layout,
         "--model", a.base, "--out", plan])
    print("plan: %s (from our schedule description)" % plan)

    run([py, os.path.join(HERE, "rk1828_emit_minconv.py"),
         "--trace", plan, "--model", a.base, "--out", a.out, "--vector",
         "--code-sub", "0xaa40", "--scratch-sub", "0x1ca40",
         "--replace-code-region", "--diagnose", "--shared-diagnose",
         "--branch-too", "--preserve-output", "--own-boot-trampoline", "--no-verify"])
    print("container: %s (our program, our boot trampoline)" % a.out)

    run([py, os.path.join(HERE, "rk1828_weight_build.py"),
         "--onnx", a.onnx, "--out", a.weight])
    print("weight: %s (from the ONNX initialisers)" % a.weight)

    assembly = [py, os.path.join(HERE, "rk1828_container_assemble.py"),
                "--model", a.out, "--out", a.out + ".assembled"]
    assembly.append("--rebuild-shell" if a.rebuild_shell else "--check")
    run(assembly)
    os.replace(a.out + ".assembled", a.out)
    print("assembled: %s" % a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
