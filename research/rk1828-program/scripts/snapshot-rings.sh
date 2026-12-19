#!/usr/bin/env bash
# READ-ONLY snapshot of every dma-buf ring the vendor proxy has mapped.
# No device call: it only reads memory of a live process (ptrace, root) and the journal.
#
# Why: round 5 recovered only 56 bytes per ring and only the LAST message of each.
# Before designing a per-message capture we need (a) the full ring inventory and
# (b) the full 256-byte head of each ring.  Both are free -- the rings still hold
# the last state of the previous run.
#
#   research/rk1828-program/scripts/snapshot-rings.sh
set -uo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/.." && pwd)
OUT="$REPO/results/2026-12-13-rkep-trace/rings.txt"
TMP=$(mktemp -d)

mkdir -p "$(dirname "$OUT")"
exec > >(tee -a "$OUT") 2>&1

echo "== priming sudo"; sudo -v || { echo "sudo refused"; exit 2; }
PID=$(pgrep -f 'rknn3_transfer_proxy_e8b2b4e1' | head -1)
[ -n "${PID:-}" ] || { echo "vendor proxy not running"; exit 2; }
if [ "${1:-}" = "--run" ]; then
  echo "== running one vendor baseline so the rings hold a known run's state"
  python3 "$REPO/tools/rk1828_device_lock.py" --purpose "fresh run for snapshot" --wait 600 -- \
    /usr/bin/rknn3_model_test \
    /home/maoyu/Documents/code/rockchip-npu-notes/research/rk182x-re/refs/models/mobilenet_v2_v120.rknn \
    /home/maoyu/Documents/code/rockchip-npu-notes/research/rk182x-re/refs/models/mobilenet_v2_v120.weight \
    0x1 "$REPO/results/2026-11-20-hw/input-fixed-20261120.npy" "" 0 1 0 path none 1 \
    > "$REPO/results/2026-12-13-rkep-trace/run-fresh.log" 2>&1
  echo "   baseline rc=$?"
fi
echo "== proxy pid = $PID"

echo "== vir->phy table the proxy printed at task create (last session)"
journalctl -u rknn3.service --no-pager 2>/dev/null \
  | grep -o 'vir:0x[0-9a-f]* phy:0x[0-9a-f]* size:[0-9]*' | tail -14 | sed 's/^/   /'

echo "== shared (rw-s) mappings of this process, >= 128 KiB"
sudo grep 'rw-s' "/proc/$PID/maps" > "$TMP/maps.txt" || true
# python only: mawk has no strtonum(), and a silently-wrong awk would look like "no regions"
python3 - "$TMP/maps.txt" "$TMP/list.txt" <<'PY'
import sys
src, dst = sys.argv[1], sys.argv[2]
out = []
for ln in open(src):
    f = ln.split()
    if len(f) < 2: continue
    lo, hi = (int(x, 16) for x in f[0].split("-"))
    if hi - lo >= 131072:
        out.append("%x %x %d" % (lo, hi, hi - lo))
open(dst, "w").write("\n".join(out))
PY
echo "   found $(wc -l < "$TMP/list.txt") regions"

while read -r lo hi sz; do
  echo ""
  echo "===== [0x$lo, 0x$hi)  size=$sz"
  bin="$TMP/b_$lo.bin"; : > "$bin"
  # stderr kept: hiding it is what made the previous two rounds undiagnosable
  sudo gdb -p "$PID" -batch -nx \
    -ex "dump memory $bin 0x$lo 0x$((16#$lo + 1024))" >"$TMP/g.out" 2>"$TMP/g.err"
  if [ -s "$bin" ]; then
    xxd -g 4 "$bin" | head -16
    if [ "$(xxd -p "$bin" | tr -d '\n' | tr -d '0')" = "" ]; then echo "   (all zero)"; fi
  else
    echo "   dump memory failed: $(head -2 "$TMP/g.err" | tr '\n' ' ' | cut -c1-160)"
    echo "   -- fallback x/256bx"
    sudo gdb -p "$PID" -batch -nx -ex "x/256bx 0x$lo" 2>/dev/null \
      | grep -E '^0x[0-9a-f]+:' | head -32
  fi
done < "$TMP/list.txt"

sudo rm -rf "$TMP"
echo ""
echo "== done"
