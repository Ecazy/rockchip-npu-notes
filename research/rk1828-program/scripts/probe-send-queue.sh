#!/usr/bin/env bash
# Read the proxy's send queue AT RUNTIME instead of chasing its writer in the disassembly.
#
# Why: C-1826 located the dequeue function at 0x416c00 -- it locks obj+0xb8, computes
# (*(obj+0x30) - *(obj+0x28)) / 16 and returns the next element.  That function is the only
# place the queue is read, so a uprobe on it sees every descriptor just before it becomes a
# SEND packet.  No mapping, no guessing: arguments are live user pointers, read with uptr().
#
#   sudo research/rk1828-program/scripts/probe-send-queue.sh
set -uo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/.." && pwd)
OUT="$REPO/results/2026-12-13-rkep-trace/send-queue.txt"
BPF=/tmp/rk1828_send_queue.bt
BIN=/usr/bin/rknn3_transfer_proxy

mkdir -p "$(dirname "$OUT")"
exec > >(tee -a "$OUT") 2>&1

cat > "$BPF" <<'BT'
/* uprobe on the dequeue function: obj is arg1 (rsi).  Queue = [*(obj+0x28), *(obj+0x30)). */
uprobe:BINPATH:0x416c00
{
  $o   = (uint64)arg1;
  $beg = *(uint64*)uptr($o + 0x28);
  $end = *(uint64*)uptr($o + 0x30);
  $n   = ($end - $beg) / 16;
  @seq = @seq + 1;
  printf("DEQ#%d obj=0x%llx count=%llu beg=0x%llx\n", @seq, $o, $n, $beg);
  if ($n > 0 && $n < 64) {
    $a = *(uint64*)uptr($beg);
    $b = *(uint64*)uptr($beg + 8);
    printf("   e0: 0x%llx 0x%llx\n", $a, $b);
    if ($n > 1) {
      $c = *(uint64*)uptr($beg + 16);
      $d = *(uint64*)uptr($beg + 24);
      printf("   e1: 0x%llx 0x%llx\n", $c, $d);
    }
  }
}
BT
sed -i "s#BINPATH#$BIN#" "$BPF"

# bpftrace's uprobe offset is an ELF FILE offset, not a .text virtual address
# (0x416c00 tried first -> "Could not resolve address").  Translate it properly.
FOFF=$(python3 - "$BIN" 0x416c00 <<'PY'
import sys, subprocess, re
b, va = sys.argv[1], int(sys.argv[2], 16)
out = subprocess.run(["readelf","-lW",b],capture_output=True,text=True).stdout
for ln in out.splitlines():
    m = re.match(r"\s*LOAD\s+(0x[0-9a-f]+)\s+(0x[0-9a-f]+)\s+0x[0-9a-f]+\s+(0x[0-9a-f]+)", ln)
    if not m:
        continue
    off, sva, fs = int(m.group(1),16), int(m.group(2),16), int(m.group(3),16)
    if sva <= va < sva + fs:
        print("0x%x" % (off + (va - sva))); break
PY
)
[ -n "${FOFF:-}" ] || { echo "cannot translate 0x416c00 to a file offset"; exit 4; }
echo "== vaddr 0x416c00 -> file offset $FOFF"
sed -i "s#:0x416c00#:${FOFF}#" "$BPF"

sudo -v || { echo "sudo refused"; exit 2; }

# A PIE binary has no fixed address: without -p, bpftrace cannot turn a file offset into a
# runtime address and fails with "Could not resolve address" (tried both vaddr and foffset).
PID=$(pgrep -f 'rknn3_transfer_proxy_e8b2b4e1' | head -1)
[ -n "${PID:-}" ] || { echo "vendor proxy not running"; exit 2; }
echo "== proxy pid = $PID"
echo "== probe"; head -6 "$BPF"
echo "== starting uprobe"
sudo timeout 300 bpftrace -p "$PID" -B none "$BPF" > /tmp/rk1828_sq.log 2>&1 &
BP=$!
sleep 5
if ! kill -0 "$BP" 2>/dev/null; then
  echo "-- bpftrace exited before the run:"; head -20 /tmp/rk1828_sq.log; exit 3
fi

echo "== running one baseline under the device lock"
python3 "$REPO/tools/rk1828_device_lock.py" --purpose "send-queue uprobe" --wait 600 -- \
  /usr/bin/rknn3_model_test \
  /home/maoyu/Documents/code/rockchip-npu-notes/research/rk182x-re/refs/models/mobilenet_v2_v120.rknn \
  /home/maoyu/Documents/code/rockchip-npu-notes/research/rk182x-re/refs/models/mobilenet_v2_v120.weight \
  0x1 "$REPO/results/2026-11-20-hw/input-fixed-20261120.npy" "" 0 1 0 path none 1 \
  > "$REPO/results/2026-12-13-rkep-trace/run-send-queue.log" 2>&1
echo "   baseline rc=$?"
sleep 1
sudo pkill -f "bpftrace -B none" >/dev/null 2>&1
sleep 1
wait "$BP" 2>/dev/null

echo "== trace"
grep -E '^(DEQ#|   e[01]:)' /tmp/rk1828_sq.log | head -40
echo "== counts"
grep -c '^DEQ#' /tmp/rk1828_sq.log | sed 's/^/   DEQ events: /'
grep -E 'baseline checksum' "$REPO/results/2026-12-13-rkep-trace/run-send-queue.log" | head -1
cp /tmp/rk1828_sq.log "$REPO/results/2026-12-13-rkep-trace/trace-send-queue.log"
echo done
