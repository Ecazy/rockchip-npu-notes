#!/usr/bin/env python3
"""Build the E43 two-Actor roundtrip on a carrier whose metadata is synthesized from geometry.

Offline only.  This is the own-carrier variant of `rk1828_roundtrip.build`: the two actor
programs come from the same generator, but the Header / SubModel / NNRV descriptors and the
command blocks are produced by `rk1828_build_dual_own` from geometry plus our own assembly.
No template model is read, so `rk1828_roundtrip.py` keeps the exact bytes its archived
freezes pin.

Usage:
  python3 tools/rk1828_roundtrip_own.py --trace trace.json --prefix-plan full-plan.json \
      --weight model.weight --out-dir /tmp/rt-own
"""
import argparse
import json
import struct
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rk1828_build_dual_own as dual  # noqa: E402
import rk1828_roundtrip as rt  # noqa: E402

p = rt.p
CODE, SCRATCH, CAPACITY = rt.CODE, rt.SCRATCH, rt.CAPACITY
SIZE = 127488
INTERNAL = 46592
WEIGHT_BLOCK = 30720
OUTPUTS = [dict(shape=[1, 32, 20, 14], orig=[1, 32, 20, 14], stride=[8960, 280, 14, 1],
                plan_size=CAPACITY[0]),
           dict(shape=[1, 16, 20, 14], orig=[1, 16, 20, 14], stride=[4480, 280, 14, 1],
                plan_size=CAPACITY[1])]


def boot_fields(block):
    for offset, value in [(0x00, dual.mc.NNRV_MAGIC), (0x04, 2), (0x08, CODE - 16), (0x14, 1),
                          (0x18, 0x60), (0x60, dual.mc.DMXE_MAGIC), (0xe0, 1), (0xe4, 1)]:
        struct.pack_into("<I", block, offset, value)


def stray_bytes(block, program_size):
    """Non-zero bytes that are neither our boot/exec fields nor our program."""
    allowed = set()
    for offset, width in [(0x00, 4), (0x04, 4), (0x08, 4), (0x14, 4), (0x18, 4),
                          (0x60, 4), (0xe0, 4), (0xe4, 4)]:
        allowed.update(range(offset, offset + width))
    entry = CODE - 16
    return [i for i, value in enumerate(block)
            if value and i not in allowed and not entry <= i < entry + program_size]


def build(trace_path, prefix_plan, weight, out_dir):
    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise SystemExit("output directory must be absent or empty")
    source_trace = json.loads(Path(trace_path).read_text())
    trace = source_trace["trace"][:-3]
    if source_trace["trace"][-3:] != [dict(kind="w", addr=28, value=0),
                                      dict(kind="w", addr=32, value=0xcaffe000),
                                      dict(kind="r", addr=44)]:
        raise SystemExit("unexpected trace tail")
    full = json.loads(Path(prefix_plan).read_text())
    prefix = full["trace"][:next(i for i, e in enumerate(full["trace"]) if e["kind"] == "v")]
    weight_bytes = Path(weight).read_bytes()
    if len(weight_bytes) != 2 * WEIGHT_BLOCK:
        raise SystemExit("own carrier needs a two-block 61440 B weight file")

    out_dir.mkdir(parents=True, exist_ok=True)
    g = dual.mc.geometry_metadata(20, 14, 8, 16)
    g["input_bytes"] = g["output_bytes"] = 9216
    commands, reports = [], {}
    for role in (0, 1):
        program, asm, info = rt.generate(role, prefix, trace)
        if CODE + len(program) >= SCRATCH:
            raise SystemExit("role%d program overruns SCRATCH" % role)
        command = bytearray(SIZE)
        boot_fields(command)
        command[CODE - 16:CODE - 16 + len(program)] = program
        stray = stray_bytes(command, len(program))
        if stray:
            raise SystemExit("role%d has %d non-zero bytes outside boot/program"
                             % (role, len(stray)))
        commands.append(bytes(command))
        reports[str(role)] = info
        (out_dir / ("role%d.S" % role)).write_text(asm)
        (out_dir / ("role%d-command.bin" % role)).write_bytes(command)
        with tempfile.TemporaryDirectory() as directory:
            dis = p.scan.disassemble_llvm(program, CODE, directory)
        (out_dir / ("role%d.dis.txt" % role)).write_text(dis)

    model, layout = dual.make_dual_container(g, SIZE, INTERNAL, WEIGHT_BLOCK,
                                            b"".join(commands), weight_bytes, OUTPUTS)
    (out_dir / "model.rknn").write_bytes(model)
    dump = json.loads(json.dumps(dual.structural_dump(model, layout)))
    if [t["plan_core"] for t in dump["tasks"]] != [0, 1]:
        raise SystemExit("task cores")
    if [t["internal"] for t in dump["tasks"]] != [INTERNAL, INTERNAL]:
        raise SystemExit("task internals")
    if [[a["cmd"], a["weight"], a["core"]] for a in dump["allocs"]] !=             [[SIZE, WEIGHT_BLOCK, 0], [SIZE, WEIGHT_BLOCK, 1]]:
        raise SystemExit("allocations")
    if [(t["plan_size"], t["plan_core"]) for t in dump["tensors"] if t["category"] == 2] !=             [(CAPACITY[0], 0), (CAPACITY[1], 1)]:
        raise SystemExit("output tensors")
    mailbox = {}
    for core in (0, 1):
        single = dual.mc.make_container(b"", b"", commands[core])[0]
        mailbox[str(core)] = dual.mc.effective_mailbox_check(
            single, dual.mc.top_layout_parse(single))
        if mailbox[str(core)]["a6_runtime_value"] != dual.mc.IMAGE_PREFIX:
            raise SystemExit("core%d mailbox anchor" % core)

    report = dict(schema="rk1828-roundtrip-own-build/v1",
                  programs=reports, model=p.pin(out_dir / "model.rknn"),
                  weight=p.pin(weight), source_trace=p.pin(trace_path),
                  source_prefix=p.pin(prefix_plan), own_builder=p.pin(__file__),
                  own_controller=p.pin(Path(rt.__file__)), device_calls=0,
                  own_carrier=dict(per_core_command=SIZE, internal=INTERNAL,
                                   weight_block=WEIGHT_BLOCK, outputs=OUTPUTS,
                                   header_submodel_built_from_geometry=True,
                                   vendor_model_read=False, effective_mailbox=mailbox),
                  scope="fixed E43 three Conv stages, two runtime-prelaunched actors, "
                        "device current-nonce ACK and final status; no dynamic firmware Task ABI")
    (out_dir / "build.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("trace", "prefix-plan", "weight", "out-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    report = build(args.trace, args.prefix_plan, args.weight, args.out_dir)
    print(json.dumps({"status": "BUILT_OFFLINE", "model": report["model"],
                      "per_core_command": report["own_carrier"]["per_core_command"],
                      "device_calls": 0}, indent=1))


if __name__ == "__main__":
    main()
