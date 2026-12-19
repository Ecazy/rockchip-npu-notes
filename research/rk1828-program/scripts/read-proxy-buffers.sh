#!/usr/bin/env bash
# Read the vendor proxy's DMA buffers: two independent methods, errors NOT hidden.
#
# Why v2: v1 read 0 bytes for all 14 buffers with stderr suppressed, which is ambiguous.
# The likely cause is that these are dma-buf mappings (VM_IO|VM_PFNMAP), and
# /proc/<pid>/mem cannot read PFNMAP pages at all -- the same reason pagemap reported
# "not present" earlier.  So v2 also tries ptrace (gdb), which walks page tables and can
# read PFNMAP pages, and it prints each method's real error.
#
#   research/rk1828-program/scripts/read-proxy-buffers.sh
set -uo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/.." && pwd)
OUT="$REPO/results/2026-12-13-rkep-trace/buffers2.txt"
MODEL="/home/maoyu/Documents/code/rockchip-npu-notes/research/rk182x-re/refs/models/mobilenet_v2_v120.rknn"
WEIGHT="/home/maoyu/Documents/code/rockchip-npu-notes/research/rk182x-re/refs/models/mobilenet_v2_v120.weight"
INPUT="$REPO/results/2026-11-20-hw/input-fixed-20261120.npy"
LOCK="$REPO/tools/rk1828_device_lock.py"

mkdir -p "$(dirname "$OUT")"
exec > >(tee -a "$OUT") 2>&1

echo "== priming sudo"; sudo -v || { echo "sudo refused"; exit 2; }

PID=$(pgrep -f 'rknn3_transfer_proxy_e8b2b4e1' | head -1)
[ -n "${PID:-}" ] || { echo "vendor proxy not running" >&2; exit 2; }
echo "proxy pid = $PID  (started $(ps -o lstart= -p "$PID"))"

MAP=$(journalctl -u rknn3.service --no-pager 2>/dev/null       | grep -o 'vir:0x[0-9a-f]* phy:0x[0-9a-f]* size:[0-9]*' | tail -14)
[ -n "$MAP" ] || { echo "no vir/phy table in the journal" >&2; exit 3; }
echo "== vir/phy table entries: $(printf '%s\n' "$MAP" | wc -l)"

dump() {  # $1 = tag
  echo "########## $1"
  while read -r vir phy size; do
    va=${vir#vir:}; ph=${phy#phy:}
    echo "== $va  (phy $ph, $size)"
    # is it even mapped in this process?
    sudo python3 - "$PID" "$va" <<'PY'
import sys
pid, va = sys.argv[1], int(sys.argv[2], 16)
for ln in open("/proc/%s/maps" % pid):
    rng, perms = ln.split()[0], ln.split()[1]
    lo, hi = (int(x, 16) for x in rng.split("-"))
    if lo <= va < hi:
        print("   mapped: %s %s" % (rng, perms))
        break
else:
    print("   NOT MAPPED in this process")
PY
    # A) /proc/pid/mem, byte-exact skip, stderr shown
    tmp=$(mktemp); err=$(mktemp); : > "$tmp"
    sudo dd if="/proc/$PID/mem" of="$tmp" bs=4096 iflag=skip_bytes,count_bytes \
         skip="$va" count=128 2>"$err"; rcd=$?
    if [ -s "$tmp" ]; then echo "   [mem] ok"; xxd -g 4 "$tmp" | head -8
    else echo "   [mem] 0 bytes rc=$rcd: $(tr -d '\n' < "$err" | cut -c1-110)"; fi
    rm -f "$tmp" "$err"
    # B) ptrace via gdb (reads PFNMAP pages that /proc/pid/mem cannot)
    sudo gdb -p "$PID" -batch -nx -ex "x/128xb $va" 2>&1 \
      | grep -E '^0x[0-9a-f]+' | head -8 | sed 's/^/   [gdb] /'
  done <<< "$MAP"
}

dump BEFORE
echo "== running one baseline under the device lock"
python3 "$LOCK" --purpose "proxy-buffer read v2" --wait 600 -- \
  /usr/bin/rknn3_model_test "$MODEL" "$WEIGHT" 0x1 "$INPUT" "" 0 1 0 path none 1 \
  > "$REPO/results/2026-12-13-rkep-trace/run-buffers2.log" 2>&1
echo "   rc=$?"
dump AFTER
echo done
