#!/usr/bin/env python3
"""WO-3c Stage B4 mandatory pre-hardware offline gate (`tools/rk1828_device_gate.py`).

Every new or modified hardware-touching script MUST pass this gate before touching
`/dev/pcie-rkep-*`, and the gate result JSON MUST be archived.
"""
from __future__ import annotations

import argparse
import ast
import builtins
import hashlib
import json
import os
import subprocess
import symtable
import sys
import time
import unittest
from pathlib import Path

PROG_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PROG_ROOT.parents[1]
sys.path.insert(0, str(PROG_ROOT / "tools"))
sys.path.insert(0, str(PROG_ROOT / "tests"))

import test_device_gate as TDG  # noqa: E402

DEFAULT_PY_TARGETS = [
    "tools/rk1828_host_client.py",
    "tools/rk1828_fw_loader.py",
    "tools/rk1828_raw_fw_patch.py",
    "tools/rk1828_raw_device.py",
    "tools/rk1828_raw_verify_gates.py",
    "tools/rk1828_host_regression.py",
    "tools/rk1828_device_gate.py",
    "tests/test_host_client.py",
    "tests/test_raw_direct.py",
    "tests/test_device_gate.py",
    "results/2026-12-15-host-r/scripts_wo3b/m1_verify.py",
    "results/2026-12-15-host-r/scripts_wo3b/c2_c3_verify.py",
    "results/2026-12-15-host-r/scripts_wo3b/d2_c_cold_verify.py",
    "results/2026-12-15-host-r/scripts_wo3b/gdb_d2_startup.py",
    "results/2026-12-15-host-r/scripts_wo3b/ef_steady_verify.py",
    "results/2026-12-15-host-r/scripts_wo3b/d4_h_cold_verify.py",
    "results/2026-12-15-host-r/scripts_wo3b/d5_h5_recovery_verify.py",
]

DEFAULT_SH_TARGETS = [
    "results/2026-12-15-host-r/scripts_wo3b/run_m1_verify.sh",
    "results/2026-12-15-host-r/scripts_wo3b/inner_m1_verify.sh",
    "results/2026-12-15-host-r/scripts_wo3b/run_c2_c3_verify.sh",
    "results/2026-12-15-host-r/scripts_wo3b/inner_c2_c3_verify.sh",
    "results/2026-12-15-host-r/scripts_wo3b/run_d2_c_cold.sh",
    "results/2026-12-15-host-r/scripts_wo3b/inner_d2_c_cold.sh",
    "results/2026-12-15-host-r/scripts_wo3b/run_ef_steady.sh",
    "results/2026-12-15-host-r/scripts_wo3b/inner_ef_steady.sh",
    "results/2026-12-15-host-r/scripts_wo3b/run_d4_h_cold.sh",
    "results/2026-12-15-host-r/scripts_wo3b/inner_d4_h_cold.sh",
    "results/2026-12-15-host-r/scripts_wo3b/run_d5_h5_recovery.sh",
    "results/2026-12-15-host-r/scripts_wo3b/inner_d5_h5_recovery.sh",
]


def check_symtable(py_path: Path) -> list[str]:
    builtin_names = set(dir(builtins)) | {"__annotations__", "__file__"}
    src = py_path.read_text(encoding="utf-8")
    st = symtable.symtable(src, str(py_path), "exec")
    issues: list[str] = []

    def walk(tbl, inherited=frozenset()):
        local_defs = {
            s.get_name()
            for s in tbl.get_symbols()
            if s.is_local() or s.is_imported() or s.is_parameter()
        }
        known = inherited | local_defs | builtin_names
        for s in tbl.get_symbols():
            name = s.get_name()
            if s.is_global() and name not in known:
                issues.append(f"{py_path.name}:{tbl.get_lineno()} ({tbl.get_name()}): undefined {name!r}")
        next_inh = inherited if tbl.get_type() == "class" else known
        for child in tbl.get_children():
            walk(child, next_inh)

    walk(st)
    return issues


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run WO-3c Stage B offline pre-hardware gate")
    ap.add_argument("--archive", required=True, help="Path to write JSON gate report")
    ap.add_argument(
        "--extra-script",
        action="append",
        default=[],
        help="Additional Python/shell script path(s) to validate before hardware execution",
    )
    args = ap.parse_args(argv)

    t0 = time.time_ns()
    py_targets = [PROG_ROOT / rel for rel in DEFAULT_PY_TARGETS]
    sh_targets = [PROG_ROOT / rel for rel in DEFAULT_SH_TARGETS]
    for extra in args.extra_script:
        ep = Path(extra).resolve()
        if ep.suffix == ".py" and ep not in py_targets:
            py_targets.append(ep)
        elif ep.suffix == ".sh" and ep not in sh_targets:
            sh_targets.append(ep)

    sym_issues: list[str] = []
    file_hashes: dict[str, str] = {}
    kh = TDG.probe_kernel_header()
    ioctl_mismatches: list[str] = []

    for pt in py_targets:
        rel = str(pt.relative_to(PROG_ROOT)) if pt.is_relative_to(PROG_ROOT) else str(pt)
        file_hashes[rel] = sha256_file(pt)
        sym_issues.extend(check_symtable(pt))
        if pt.name not in ("rk1828_device_gate.py", "test_host_client.py", "test_raw_direct.py", "test_device_gate.py"):
            # Only enforce ioctl audit on scripts defining ioctl constants
            tree = ast.parse(pt.read_text(encoding="utf-8"), filename=str(pt))
            defined_names = {
                t.id
                for node in tree.body
                if isinstance(node, ast.Assign)
                for t in node.targets
                if isinstance(t, ast.Name)
            }
            if defined_names & set(TDG.SCRIPT_IOCTL_ALIASES):
                ioctl_mismatches.extend(TDG.audit_script_ioctl_constants(pt, kh["ioctls"]))

    sh_issues: list[str] = []
    for st in sh_targets:
        if not st.exists():
            continue
        rel = str(st.relative_to(PROG_ROOT)) if st.is_relative_to(PROG_ROOT) else str(st)
        file_hashes[rel] = sha256_file(st)
        proc = subprocess.run(["bash", "-n", str(st)], capture_output=True, text=True)
        if proc.returncode != 0:
            sh_issues.append(f"{rel}: {proc.stderr.strip()}")

    suite = unittest.TestSuite()
    loader = unittest.TestLoader()
    for pat in ("test_host_client.py", "test_raw_direct.py", "test_device_gate.py", "test_claims_ledger.py"):
        suite.addTests(loader.discover(str(PROG_ROOT / "tests"), pattern=pat))
    runner = unittest.TextTestRunner(verbosity=2)
    ut_res = runner.run(suite)

    git_head = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True
    ).strip()

    ok = (
        not sym_issues
        and not ioctl_mismatches
        and not sh_issues
        and ut_res.wasSuccessful()
    )
    report = {
        "gate": "WO-3c Stage B pre-hardware offline gate",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "git_head": git_head,
        "kernel_header": str(TDG.KERNEL_HDR),
        "kernel_header_sha256": sha256_file(TDG.KERNEL_HDR),
        "elapsed_ms": round((time.time_ns() - t0) / 1e6, 2),
        "symtable_issues": sym_issues,
        "ioctl_mismatches": ioctl_mismatches,
        "shell_syntax_issues": sh_issues,
        "unit_tests_ran": ut_res.testsRun,
        "unit_test_failures": len(ut_res.failures),
        "unit_test_errors": len(ut_res.errors),
        "checked_files_sha256": file_hashes,
        "status": "GATE_PASS" if ok else "GATE_FAIL",
    }

    arch_path = Path(args.archive).resolve()
    arch_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(arch_path) + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, arch_path)

    print(f"=== [device-gate] {report['status']} ({ut_res.testsRun} tests, {report['elapsed_ms']} ms) -> {arch_path} ===")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
