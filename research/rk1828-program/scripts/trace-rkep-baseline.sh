#!/usr/bin/env bash
# Trace one vendor baseline run at the rkep driver boundary.
#
# READ-ONLY: kprobes only count. Nothing is written to the card, no firmware is touched,
# no driver state is changed. The only device action is one normal rknn3_model_test run.
#
# Usage:
#   research/rk1828-program/scripts/trace-rkep-baseline.sh [ioctl|dma]
#     ioctl (default) - control-plane inventory: which rkep ioctls the vendor proxy issues
#     dma             - address-level: every block-DMA {chn, bus, local, size}
#
# Run as your normal user; sudo is used only for bpftrace, after priming.
set -uo pipefail

PROBE="${1:-ioctl}"
case "$PROBE" in
  ioctl) BPF_NAME="rk1828_trace_rkep_ioctl.bt" ;;
  dma)   BPF_NAME="rk1828_trace_rkep_dma.bt" ;;
  local) BPF_NAME="rk1828_trace_rkep_local.bt" ;;
  msg)   BPF_NAME="rk1828_trace_rkep_msg.bt" ;;
  *) echo "usage: $0 [ioctl|dma|local|msg]" >&2; exit 64 ;;
esac

HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/.." && pwd)
OUT="$REPO/results/2026-12-13-rkep-trace"
MODEL="/home/maoyu/Documents/code/rockchip-npu-notes/research/rk182x-re/refs/models/mobilenet_v2_v120.rknn"
WEIGHT="/home/maoyu/Documents/code/rockchip-npu-notes/research/rk182x-re/refs/models/mobilenet_v2_v120.weight"
INPUT="$REPO/results/2026-11-20-hw/input-fixed-20261120.npy"
ORACLE="0x15ad8318e64ce586"
BPF="$REPO/tools/$BPF_NAME"
LOCK="$REPO/tools/rk1828_device_lock.py"
TLOG="$OUT/trace-$PROBE.log"
RLOG="$OUT/run-traced-$PROBE.log"
HLOG="$OUT/run-health-$PROBE.log"
SLOG="$OUT/summary-$PROBE.txt"

mkdir -p "$OUT"
for f in "$MODEL" "$WEIGHT" "$INPUT" "$BPF" "$LOCK"; do
  [ -f "$f" ] || { echo "missing: $f" >&2; exit 2; }
done

run_baseline() {  # $1 = log path
  # via python3: the tool is not +x in this checkout, and a bare invocation once cost a
  # whole run with rc=126 before any device call happened.
  python3 "$LOCK" --purpose "rkep-trace $PROBE baseline" --wait 600 -- \
    /usr/bin/rknn3_model_test "$MODEL" "$WEIGHT" 0x1 "$INPUT" "" 0 1 0 path none 1 \
    > "$1" 2>&1
}

echo "== 1/4 priming sudo (password may be asked once)"
sudo -v || { echo "sudo refused" >&2; exit 2; }

echo "== 2/4 starting kprobe trace [$PROBE] (background)"
sudo timeout 300 bpftrace -B none "$BPF" > "$TLOG" 2>&1 &
BP=$!
sleep 6
if ! kill -0 "$BP" 2>/dev/null; then
  echo "-- bpftrace exited before the run; see $TLOG" >&2
  sed -n '1,15p' "$TLOG" >&2
  exit 3
fi

echo "== 3/4 running vendor baseline under the device lock"
run_baseline "$RLOG"
RC=$?
echo "   traced run rc=$RC"
sudo pkill -f "bpftrace -B none" >/dev/null 2>&1
sleep 1
wait "$BP" 2>/dev/null

echo "== 4/4 post-run health baseline (untraced)"
run_baseline "$HLOG"
RC2=$?
echo "   health run rc=$RC2"

python3 - "$OUT" "$ORACLE" "$RC" "$RC2" "$TLOG" "$RLOG" "$HLOG" <<'PY' | tee "$SLOG"
import re, sys, os, collections
out, oracle, rc1, rc2, tlog, rlog, hlog = sys.argv[1:8]

def cs(path):
    try:
        t = open(path, encoding="utf-8", errors="replace").read()
    except OSError:
        return None
    m = re.findall(r"baseline checksum: (0x[0-9a-fA-F]+)", t)
    return m[0] if m else None

c1, c2 = cs(rlog), cs(hlog)
print("checksum traced = %s  (rc=%s)" % (c1, rc1))
print("checksum health = %s  (rc=%s)" % (c2, rc2))
print("oracle          = %s" % oracle)
print("VERDICT         = %s" % ("PASS" if (c1 == oracle and c2 == oracle
                                           and rc1 == "0" and rc2 == "0") else "FAIL"))

try:
    text = open(tlog, encoding="utf-8", errors="replace").read()
except OSError:
    text = ""
lines = text.splitlines()
recs = []
for ln in lines:
    if "size=" not in ln:
        continue
    f = {k: int(v, 16) for k, v in re.findall(r"([a-z][a-z0-9]*)=0x([0-9a-f]+)", ln)}
    for k, v in re.findall(r"(chn|size)=(\d+)", ln):
        f[k] = int(v)
    f["kind"] = ln.split()[0]
    recs.append(f)

if any(ln.startswith("MSG-") for ln in lines):
    # payload-dump mode: the bytes are the result, statistics are noise
    print("")
    print("== full message dump (%d lines) ==" % len(lines))
    for ln in lines:
        print("  " + ln)
    raise SystemExit(0)

if not recs:
    # inventory mode (or a silent address-level run): the trace is short, show it all
    print("")
    print("== no size= records; raw trace follows ==")
    for ln in lines:
        print("  " + ln)
    raise SystemExit(0)

print("")
print("== trace: %d block-DMA records" % len(recs))
print("  by entry point: %s" % dict(collections.Counter(r["kind"] for r in recs)))
print("  channels: %s" % dict(collections.Counter(r.get("chn", -1) for r in recs)))

# address fields by POSITION (probe names are inverted; decide by the 0x4_ window)
for key in ("a2", "a3", "bus", "local"):
    vals = sorted({r[key] for r in recs if key in r})
    if not vals:
        continue
    win = len([a for a in vals if 0x400000000 <= a < 0x500000000])
    low = len([a for a in vals if a < 0x10000000])
    print("")
    print("  %-5s distinct=%d  min=0x%x  max=0x%x" % (key, len(vals), vals[0], vals[-1]))
    print("        in 0x4_00000000..0x4_ffffffff : %d" % win)
    print("        below 0x10000000              : %d" % low)
    print("        first 8: %s" % ", ".join("0x%x" % a for a in vals[:8]))

print("")
print("== size histogram (top 12)")
for size, n in collections.Counter(r["size"] for r in recs).most_common(12):
    print("  %8d B x %d" % (size, n))
print("")
print("== first 15 records")
for ln in lines[:15]:
    print("  " + ln)
PY

echo ""
echo "artifacts in $OUT"
