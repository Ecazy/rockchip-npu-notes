#!/usr/bin/env bash
# Reproducible host-side toolkit environment for the RK1828 onboard pipeline.
#
# Why a script: the acceptance path depends on `rknn3_toolkit`, which is not pip-installable
# from a public index here and needs three non-obvious fixes (unwritable $HOME for the RV32
# toolchain, protobuf pinned below 7, and a torch stub because only the simulator/import path
# is used).  Every one of them was discovered the hard way; this script pins them.
#
#   bash tools/setup_rknn3_env.sh [--venv /tmp/rk3env] [--verify]
#
# Idempotent: re-running only fills in what is missing.
set -euo pipefail

VENV="${RK3_VENV:-/tmp/rk3env}"
HOME_DIR="${RK3_HOME:-/tmp/rk3home}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
WHEEL_DIR="$REPO/rk182x-re/refs/rknn3-toolkit/rknn3-toolkit/packages"
PY_BIN="$(command -v python3)"

say() { printf '\033[1m==> %s\033[0m\n' "$*"; }

say "toolkit venv: $VENV (python: $PY_BIN)"
if [ ! -x "$VENV/bin/python" ]; then
  "$PY_BIN" -m venv --system-site-packages "$VENV"
fi

say "installing rknn3_toolkit wheel (no deps resolved by pip)"
PYTAG="$("$VENV/bin/python" -c 'import sys; print("cp%d%d" % sys.version_info[:2])')"
WHEEL="$(ls "$WHEEL_DIR"/rknn3_toolkit-*-"$PYTAG"-"$PYTAG"-manylinux*x86_64.whl | head -1)"
[ -n "$WHEEL" ] || { echo "no wheel for $PYTAG in $WHEEL_DIR" >&2; exit 1; }
"$VENV/bin/pip" install -q --no-deps --force-reinstall "$WHEEL" 2>/dev/null || \
  "$VENV/bin/pip" install -q --no-deps "$WHEEL"

say "runtime deps (imports the toolkit actually performs)"
# NOTE: torch is NOT installed -- importing it is enough for the toolkit's import chain, and
# the simulator/compiler paths do not use it.  A lazily-raising stub keeps failures loud.
"$VENV/bin/pip" install -q onnx onnxruntime pandas tabulate safetensors prettytable \
    tqdm opencv-python-headless easydict ml_dtypes flatbuffers numpy

say "pinning protobuf <= 6.33.6 (the toolkit rejects 7.x; onnx.helper.descriptor.label fails)"
"$VENV/bin/pip" install -q --ignore-installed --no-deps "protobuf==6.33.6"

say "forcing CPU onnxruntime into the venv (a GPU build in ~/.local needs libcudart.so.13)"
"$VENV/bin/pip" install -q --ignore-installed --no-deps onnxruntime
"$VENV/bin/pip" install -q --ignore-installed --no-deps numpy

say "torch stub"
STUB_PY="$("$VENV/bin/python" - <<'PY'
import site, sys
print(site.getsitepackages()[0])
PY
)"
"$VENV/bin/python" - "$STUB_PY" <<'PY'
import os, sys
sp = sys.argv[1]
COMMON = '''
def _dummy(name):
    class _D:
        def __init__(self, *a, **k):
            raise RuntimeError("torch stub: %s is not available (real torch required)" % name)
        def __call__(self, *a, **k):
            raise RuntimeError("torch stub: %s is not available (real torch required)" % name)
    _D.__name__ = name.rsplit(".", 1)[-1]
    return _D
def __getattr__(name):
    return _dummy(name)
'''
mods = ["", "nn", "nn/functional", "nn/modules", "nn/init", "nn/utils", "utils",
        "utils/data", "onnx", "jit", "fft", "linalg", "quantization", "distributed",
        "autograd", "cuda", "backends", "types"]
marker = os.path.join(sp, "torch", "__init__.py")
if not os.path.exists(marker):
    for m in mods:
        d = os.path.join(sp, "torch", m)
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "__init__.py"), "w") as f:
            f.write('__version__ = "2.15.0"\n' + COMMON)
    print("torch stub written to", os.path.join(sp, "torch"))
else:
    print("torch stub already present")
PY

say "writable HOME for the RV32 toolchain ($HOME_DIR)"
mkdir -p "$HOME_DIR/.local"
if ! touch "$HOME_DIR/.local/.w" 2>/dev/null; then
  echo "ERROR: $HOME_DIR is not writable; set RK3_HOME to a writable directory" >&2
  exit 1
fi
rm -f "$HOME_DIR/.local/.w"

say "smoke test: import + config(target_platform='rk1820')"
HOME="$HOME_DIR" "$VENV/bin/python" - <<'PY'
from rknn.api import RKNN
r = RKNN(verbose=False)
assert r.config(mean_values=None, std_values=None, target_platform="rk1820",
                quantized_algorithm="normal") == 0
print("ok: rknn3 toolkit usable; use HOME=$HOME when running tools/rk1828_onboard.py")
PY

cat <<EOF

Done.  Use it as:

  HOME=$HOME_DIR $VENV/bin/python tools/rk1828_onboard.py --onnx m.onnx --out d/

Re-verify the whole recorded evidence base:

  HOME=$HOME_DIR $VENV/bin/python tools/rk1828_audit_records.py --root results
EOF
