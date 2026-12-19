#!/usr/bin/env python3
"""Offline preparation for control window 4 (approved additional window).

Arms (both frozen before the device run):
  1. S0 diagnostic control: one call with the diagnostic build of the frozen S0 main
     plan/shell (same 5 polls, same config writes; only the diagnostic epilogue differs).
  2. Vendor 512x576x128 reference: one call with the original vendor-compiled container and
     weight, copied unchanged from results/2026-12-10-gemm-envelope/512x576x128/.

Reads frozen S0 window-1 artifacts (our own) and the approved vendor 512x576x128 container;
does not compile or modify any vendor model and makes no device calls.
"""
import hashlib
import json
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import rk1828_weight_pack as WP  # noqa: E402
from rk1828_container_assemble import parse_layout  # noqa: E402
from rk1828_shell_build import parse_header, parse_submodel  # noqa: E402
from rknn.fbs.Header import Header  # noqa: E402
from rknn.fbs.SubModel import SubModel  # noqa: E402

S0 = ROOT / "results/2026-12-15-s0-window1"
VENDOR_SRC = ROOT / "results/2026-12-10-gemm-envelope/512x576x128"
RUNNER_SRC = S0 / "bin/rknn3_generic_runner"
S0_MAIN = S0 / "main"

S0_EXPECTED = {
    "main/plan.json": "5bead10b3be0f66e9502bec447735643a29670d3dce5899c33b75aabb6decc64",
    "main/shell.rknn": "4730473032addcccf998d3266bfee8d8a9692d3687ac1bbea22abbe629b37f77",
    "main/s0.rknn": "85b8d81d31688cb2f0935ebc72c7c3096187936b485cded0beac7d3d9a2896fb",
    "main/s0_replay.rknn": "247aa9ac760fcd557723182c35457ba2ce4d31c1483d317988265fbc59ced2fe",
    "weights/W1.weight": "fadea2d64c2b585f88f28cfef35b5171bbed57d7cfe535e2bbaa1b5b0d2e785e",
    "data/X1.bin": "aa4c4fe13d28c214f9e5755c44568c74276404af9df68aee8a1395fbe0a88064",
}
VENDOR_EXPECTED = {
    "model.rknn": "b2ac5e66e6ef16edd06a46c8c4ff6b5902e1c44bb22d6275bd40e16ce15664e2",
    "model.weight": "0560cd9bd05e39ab645a2263fe77fb558fa9064028997927c5b72f0932e307fe",
}
RUNNER_SHA = "79dd1854bc748689234582920430b1fabbb438d675b9a796259a04453ff7537a"

CONFIG_ADDRESSES = [
    0xFFF00808, 0xFFF01020, 0xFFF0106C, 0xFFF01070, 0xFFF03020,
    0xFFF04010, 0xFFF04030, 0xFFF04090, 0xFFF05020, 0xFFF05054,
]
EMIT_FLAGS = [
    "--code-sub", "0xa7a8", "--replace-code-region", "--vector",
    "--bounded-poll", "--runtime-branch", "--mailbox-sub", "0x0",
    "--sub-base", "0x898",
]
DIAG_FLAGS = EMIT_FLAGS + ["--diagnose", "--no-verify"]
PLANCHECK_FLAGS = [
    "--code-sub", "0xa7a8", "--replace-code-region", "--vector",
    "--sub-base", "0x898", "--no-mailbox-tail", "--verify-src",
]


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def rel(p: Path) -> str:
    return str(p.relative_to(ROOT))


def fail(msg):
    raise SystemExit("FAIL-CLOSED: " + msg)


def run(cmd, log_path: Path):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    res = subprocess.run(cmd, cwd=str(ROOT), stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT)
    out = res.stdout.decode("utf-8", "replace")
    log_path.write_text("$ " + " ".join(str(x) for x in cmd) + "\n" + out)
    if res.returncode != 0:
        fail("command failed rc=%d: %s\n%s" % (res.returncode, " ".join(str(x) for x in cmd),
                                               out[-2000:]))
    return out


def check_hashes(base: Path, expected: dict, prefix: str):
    for relp, want in expected.items():
        p = base / relp
        if not p.exists():
            fail("missing frozen input %s" % p)
        got = sha(p)
        if got != want:
            fail("%s sha256 %s != frozen %s" % (prefix + "/" + relp, got, want))


def config_writes(path: Path):
    model = json.load(open(path))
    adds = set(CONFIG_ADDRESSES)
    writes = [e for e in model["trace"]
              if e.get("kind") in ("w", "v") and e.get("addr") in adds]
    return model, writes


def strict_metric(got, ref):
    got = np.asarray(got, dtype=np.float64)
    ref = np.asarray(ref, dtype=np.float64)
    diff = np.abs(got - ref)
    scale = float(np.abs(ref).max())
    p99 = float(np.quantile(diff, 0.99))
    tail = int(np.count_nonzero(diff > scale * 0.01)) if scale else int(np.count_nonzero(diff > 0))
    ok = (p99 <= scale * 0.001 and tail == 0) if scale else (p99 == 0.0 and tail == 0)
    return {"n": int(ref.size), "reference_absmax": scale, "p99_abs": p99,
            "p99_budget": scale * 0.001, "p99_ratio": (p99 / scale if scale else 0.0),
            "tail_gt_1pct": tail, "ok": bool(ok)}


def main():
    check_hashes(S0, S0_EXPECTED, "S0")
    check_hashes(VENDOR_SRC, VENDOR_EXPECTED, "vendor512")
    if sha(RUNNER_SRC) != RUNNER_SHA:
        fail("runner sha mismatch")

    s0_diag = HERE / "s0_diag"
    vendor = HERE / "vendor_512"
    inputs = HERE / "inputs"
    bin_dir = HERE / "bin"
    for d in (s0_diag, vendor, inputs, bin_dir):
        d.mkdir(parents=True, exist_ok=True)

    # ---- copy frozen inputs / runner ----
    shutil.copyfile(S0_MAIN / "plan.json", s0_diag / "plan.json")
    shutil.copyfile(S0_MAIN / "shell.rknn", s0_diag / "shell.rknn")
    shutil.copyfile(S0 / "weights/W1.weight", inputs / "s0_W1.weight")
    shutil.copyfile(S0 / "data/X1.bin", inputs / "s0_X1.bin")
    shutil.copyfile(VENDOR_SRC / "model.rknn", vendor / "model.rknn")
    shutil.copyfile(VENDOR_SRC / "model.weight", vendor / "model.weight")
    shutil.copyfile(VENDOR_SRC / "build.json", vendor / "build.json")
    shutil.copyfile(RUNNER_SRC, bin_dir / "rknn3_generic_runner")
    bin_dir.joinpath("rknn3_generic_runner").chmod(0o755)

    # ---- S0 diagnostic build (same plan/shell as frozen S0 main) ----
    py = sys.executable
    plan = s0_diag / "plan.json"
    shell = s0_diag / "shell.rknn"
    diag_container = s0_diag / "s0_diag.rknn"
    plancheck = s0_diag / "s0_plancheck.rknn"
    out = run([py, "tools/rk1828_emit_minconv.py", "--trace", rel(plan), "--model", rel(shell),
               "--out", rel(diag_container)] + DIAG_FLAGS,
              s0_diag / "emit_diag.log")
    if "self_check=skipped" not in out:
        fail("unexpected diag emitter log")
    out = run([py, "tools/rk1828_emit_minconv.py", "--trace", rel(plan), "--model", rel(shell),
               "--out", rel(plancheck)] + PLANCHECK_FLAGS,
              s0_diag / "emit_plancheck.log")
    if "self_check=pass" not in out:
        fail("S0 plancheck self_check did not pass")
    if sha(plancheck) != S0_EXPECTED["main/s0_replay.rknn"]:
        fail("S0 plancheck is not byte-identical to frozen S0 main replay")
    out = run([py, "tools/rk1828_footprint_check.py", "--plan", rel(plan),
               "--model", rel(diag_container), "--json", rel(s0_diag / "footprint.json")],
              s0_diag / "footprint.log")
    if "ACCEPT" not in out:
        fail("S0 diag footprint not accepted")

    # ---- emulator config equivalence audit ----
    main_emu = s0_diag / "emulate_main.json"
    diag_emu = s0_diag / "emulate_diag.json"
    run([py, "tools/rk1828_emulate.py", "--model", rel(S0_MAIN / "s0.rknn"),
         "--out", rel(main_emu)], s0_diag / "emulate_main.log")
    run([py, "tools/rk1828_emulate.py", "--model", rel(diag_container),
         "--out", rel(diag_emu)], s0_diag / "emulate_diag.log")
    em_main, cfg_main = config_writes(main_emu)
    em_diag, cfg_diag = config_writes(diag_emu)
    if em_main.get("status") != "ok" or em_diag.get("status") != "ok":
        fail("emulator status not ok")
    plan_obj = json.load(open(plan))
    kicks = [e["value"] for e in plan_obj["trace"]
             if e.get("kind") == "w" and e.get("addr") == 0xFFF00808]
    polls = sum(1 for e in plan_obj["trace"] if e.get("kind") == "poll")
    if not (len(plan_obj["trace"]) == 52 and kicks == [24, 13, 24, 24] and polls == 5):
        fail("unexpected S0 plan shape")
    audit = {
        "plan_sha256": sha(plan),
        "plan_events": len(plan_obj["trace"]),
        "plan_kicks": kicks,
        "plan_kick_count": len(kicks),
        "plan_polls": polls,
        "shell_sha256": sha(shell),
        "main_container_sha256": sha(S0_MAIN / "s0.rknn"),
        "diag_container_sha256": sha(diag_container),
        "plancheck_container_sha256": sha(plancheck),
        "emulator_main": {k: em_main.get(k) for k in ("steps", "polls", "writes", "status")},
        "emulator_diag": {k: em_diag.get(k) for k in ("steps", "polls", "writes", "status")},
        "config_addresses": ["0x%08x" % a for a in CONFIG_ADDRESSES],
        "config_filtered_main_len": len(cfg_main),
        "config_filtered_diag_len": len(cfg_diag),
        "config_filtered_identical": cfg_main == cfg_diag,
        "kicks_main": [e["value"] for e in em_main["trace"]
                       if e.get("kind") == "w" and e.get("addr") == 0xFFF00808],
        "kicks_diag": [e["value"] for e in em_diag["trace"]
                       if e.get("kind") == "w" and e.get("addr") == 0xFFF00808],
        "emitter_plancheck_self_check": "pass (byte-identical to frozen S0 main replay)",
        "emitter_diag_self_check": "skipped (--no-verify; --gate-closed-record is refused with --diagnose)",
        "footprint": "ACCEPT",
        "note": "plan.json/shell.rknn are byte-identical to frozen S0 main; all config-filtered writes, pointer writes and 4 kicks are identical; differences are diagnostic/report code only",
    }
    if not audit["config_filtered_identical"] or audit["kicks_main"] != audit["kicks_diag"]:
        fail("S0 diag config audit mismatch")
    (s0_diag / "config_audit.json").write_text(json.dumps(audit, indent=1))

    # ---- vendor 512x576x128 provenance / input / CPU reference ----
    build = json.load(open(VENDOR_SRC / "build.json"))
    if build.get("device_execution") is not False:
        fail("vendor build.json device_execution not false")
    blob = (vendor / "model.rknn").read_bytes()
    layout = parse_layout(blob)
    hdr = parse_header(Header.GetRootAs(blob, 0x50))
    sub = SubModel.GetRootAs(
        blob[layout["sub_fbs_offset"]:layout["sub_fbs_offset"] + layout["sub_fbs_size"]], 0)
    sm = parse_submodel(sub)
    in_attrs = hdr["io"]["inputs"]
    out_attrs = hdr["io"]["outputs"]
    if (len(in_attrs) != 1 or len(out_attrs) != 1
            or in_attrs[0]["shape"] != [1, 512, 128] or out_attrs[0]["shape"] != [1, 512, 576]
            or in_attrs[0]["layout"] != 0 or out_attrs[0]["layout"] != 0
            or in_attrs[0]["qtype"] != b"float16" or out_attrs[0]["qtype"] != b"float16"):
        fail("unexpected vendor tensor contract")
    if (sm["internal_size"], sm["weight_size"], sm["command_size"]) != (1441792, 147968, 127488):
        fail("unexpected vendor declaration sizes")

    seed = 20261225
    X = (np.random.RandomState(seed).randn(1, 512, 128).astype(np.float32) * 0.5).astype(np.float16)
    np.save(inputs / "vendor512_X.npy", X)
    inputs.joinpath("vendor512_X.bin").write_bytes(X.astype("<f2").tobytes())
    wblob = (vendor / "model.weight").read_bytes()
    if wblob[:8] != b"RKNX-W\x00\x00" or struct.unpack_from("<I", wblob, 0x10)[0] != 128 * 576 * 2:
        fail("unexpected vendor weight header")
    W = WP.unpack_matrix(np.frombuffer(wblob[0x200:], dtype="<f2"), 128, 576)
    ref = (X.reshape(512, 128).astype(np.float64) @ W.astype(np.float64)).reshape(1, 512, 576)
    if not np.isfinite(ref).all():
        fail("nonfinite CPU reference")
    np.save(inputs / "vendor512_ref.npy", ref)
    sim = strict_metric(ref.astype(np.float16).astype(np.float64), ref)
    if not sim["ok"]:
        fail("simulated FP16 vendor input fails strict: %s" % sim)
    provenance = {
        "source_dir": str(VENDOR_SRC.relative_to(ROOT)),
        "copied_files": {
            "model.rknn": sha(vendor / "model.rknn"),
            "model.weight": sha(vendor / "model.weight"),
            "build.json": sha(vendor / "build.json"),
        },
        "source_build": {k: build[k] for k in ("rows", "columns", "inner", "residual",
                                               "quantize", "device_execution",
                                               "rknn_sha256", "weight_sha256")},
        "source_rknn_sha256": sha(VENDOR_SRC / "model.rknn"),
        "source_weight_sha256": sha(VENDOR_SRC / "model.weight"),
        "declaration": {"internal_size": sm["internal_size"],
                        "weight_size": sm["weight_size"],
                        "command_size": sm["command_size"]},
        "tensor_contract": {
            "input": {"name": in_attrs[0]["name"].decode(), "shape": in_attrs[0]["shape"],
                      "layout": in_attrs[0]["layout"], "qtype": in_attrs[0]["qtype"].decode(),
                      "plan_size": in_attrs[0]["plan_size"]},
            "output": {"name": out_attrs[0]["name"].decode(), "shape": out_attrs[0]["shape"],
                       "layout": out_attrs[0]["layout"], "qtype": out_attrs[0]["qtype"].decode(),
                       "plan_size": out_attrs[0]["plan_size"]},
        },
        "input": {
            "seed": seed, "rng": "numpy.random.RandomState(seed).randn(1,512,128)*0.5",
            "dtype": "float16", "shape": [1, 512, 128],
            "npy": "inputs/vendor512_X.npy", "bin": "inputs/vendor512_X.bin",
            "npy_sha256": sha(inputs / "vendor512_X.npy"),
            "bin_sha256": sha(inputs / "vendor512_X.bin"),
        },
        "reference": {
            "method": "float64 matmul of FP16-rounded X and unpacked FP16 W from model.weight",
            "path": "inputs/vendor512_ref.npy", "sha256": sha(inputs / "vendor512_ref.npy"),
            "simulated_fp16_strict": sim,
        },
        "note": "original vendor build.json device_execution=false; this copy is unchanged; no device execution has been recorded for this container before this window",
    }
    (vendor / "PROVENANCE.json").write_text(json.dumps(provenance, indent=1))

    protocol = {
        "window": 4,
        "name": "control window: S0 diagnostic control + vendor 512x576x128 reference",
        "purpose": "control window4 s0diag+vendor512",
        "approved_by_user": True,
        "status": "frozen before the two device calls",
        "device_node": "/dev/pcie-rkep-0000:02:00.0",
        "lock_purpose": "control window4 s0diag+vendor512",
        "runner": "bin/rknn3_generic_runner",
        "runner_sha256": sha(bin_dir / "rknn3_generic_runner"),
        "arms": {
            "s0_diag": {
                "kind": "diagnostic control (1 call; not numeric)",
                "container": "s0_diag/s0_diag.rknn",
                "container_sha256": sha(diag_container),
                "plan": "s0_diag/plan.json",
                "plan_sha256": sha(plan),
                "shell": "s0_diag/shell.rknn",
                "shell_sha256": sha(shell),
                "weight": "inputs/s0_W1.weight",
                "weight_sha256": sha(inputs / "s0_W1.weight"),
                "input": "inputs/s0_X1.bin",
                "input_sha256": sha(inputs / "s0_X1.bin"),
                "expected_input_shape": [1, 192, 128],
                "expected_output_shape": [1, 192, 96],
                "expected_input_aligned": 49152,
                "expected_output_aligned": 36864,
                "input_fill_hex": "0xA5",
                "calls": 1,
                "emitter_flags": " ".join(DIAG_FLAGS),
                "note": "same plan/shell as frozen S0 main; all 26 config-filtered writes, pointer writes and 4 kicks are identical (config_audit.json); diagnostic epilogue overwrites the output with the SC block. reason=4 is a fixed diagnostic epilogue write, not a success/idle verdict.",
            },
            "vendor_512": {
                "kind": "vendor reference (1 call; original container unmodified)",
                "container": "vendor_512/model.rknn",
                "container_sha256": sha(vendor / "model.rknn"),
                "weight": "vendor_512/model.weight",
                "weight_sha256": sha(vendor / "model.weight"),
                "input": "inputs/vendor512_X.bin",
                "input_sha256": sha(inputs / "vendor512_X.bin"),
                "reference": "inputs/vendor512_ref.npy",
                "reference_sha256": sha(inputs / "vendor512_ref.npy"),
                "expected_input_shape": [1, 512, 128],
                "expected_output_shape": [1, 512, 576],
                "expected_input_aligned": 131072,
                "expected_output_aligned": 589824,
                "input_fill_hex": "0xA5",
                "calls": 1,
                "note": "original vendor build copied unchanged; source build.json device_execution=false; this is the first recorded device call of this container.",
            },
        },
        "health": "health_check pre; health_check mid after arm 1; health_check post after arm 2; all in the same device lock; any health failure stops further calls",
        "s0_diag_interpretation": {
            "decode_tool": "tools/rk1828_decode_scratch.py",
            "expected_polls": 5,
            "poll_stage_meaning": {
                "1": "readiness poll before load kick",
                "2": "waits load",
                "3": "waits gemm",
                "4": "waits reorder",
                "5": "waits copyout",
            },
            "ring_slots": "poll1..poll5 store into poll_raw0..poll_raw4 / poll_it0..poll_it4; slot5 is expected 0 for 5 polls",
            "reason_meaning": {
                "4": "diagnostic epilogue fixed write; report path reached, NOT success/idle/no-hang",
                "2": "bounded-poll limit hit",
                "1": "fault sample (non-busy nonzero)",
            },
            "control_parsed_rule": "rc=0, api_run_ret=0, expected metadata, scratch mark=0xA5A5A5A5, polls=5, stage=5, reason=4; report all raw/ring values and do not interpret reason=4 as numeric success",
            "non_report_rule": "reason=2/1 or parse failure: report fields; do not claim success",
        },
        "vendor_512_evaluation": {
            "hardware_acceptance_rule": "rc=0, not timed out, api_run_ret=0, input/output metadata expected, output not all 0xA5 sentinel, finite FP16 output",
            "numeric_informational_rule": "strict C-1143 vs CPU float64 reference of FP16 X and unpacked FP16 W: p99<=0.001*max|ref| and tail>1%==0; record but do not change hardware_acceptance_rule",
            "why": "purpose is to confirm the vendor-compiled R=36 ~590KB single reorder is accepted by hardware; numeric match is additional evidence",
        },
        "stop_rules": [
            "wrong lock purpose, missing device node, or frozen hash mismatch -> refuse",
            "health failure -> stop further calls and record",
            "runner timeout/rc!=0 -> stop remaining arm, still run health post",
        ],
        "not_in_this_window": ["S2 variants", "S1", "new vendor compilation"],
    }
    (HERE / "window4_protocol.json").write_text(json.dumps(protocol, indent=1))

    selfcheck = {
        "s0_config_audit_identical": audit["config_filtered_identical"],
        "s0_plancheck_self_check": "pass",
        "s0_plancheck_matches_frozen_s0_replay": True,
        "s0_footprint": "ACCEPT",
        "s0_emulator_status": "ok",
        "vendor_512_source_device_execution": False,
        "vendor_512_declaration": provenance["declaration"],
        "vendor_512_tensor_contract": provenance["tensor_contract"],
        "vendor_512_simulated_fp16_strict": sim,
        "no_device_calls": True,
    }
    (HERE / "selfcheck.json").write_text(json.dumps(selfcheck, indent=1))
    print(json.dumps(selfcheck, indent=1))


if __name__ == "__main__":
    main()
