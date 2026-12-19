#!/usr/bin/env bash
# Settle the DMA direction empirically: dump the host buffer at DMA ENTRY and at DMA RETURN.
#   IN == OUT  -> the host buffer is the SOURCE (host -> card)
#   IN  zero, OUT filled -> the host buffer is the DESTINATION (card -> host)
# This does not depend on the driver's inverted naming, and it does not read kernel memory:
# the kprobe runs in the proxy's context, so the buffer is addressed with uptr().
#
#   research/rk1828-program/scripts/probe-dma-direction.sh
set -uo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/.." && pwd)
OUT="$REPO/results/2026-12-13-rkep-trace/dma-direction.txt"
MODEL="/home/maoyu/Documents/code/rockchip-npu-notes/research/rk182x-re/refs/models/mobilenet_v2_v120.rknn"
WEIGHT="/home/maoyu/Documents/code/rockchip-npu-notes/research/rk182x-re/refs/models/mobilenet_v2_v120.weight"
INPUT="$REPO/results/2026-11-20-hw/input-fixed-20261120.npy"
LOCK="$REPO/tools/rk1828_device_lock.py"
BPF=/tmp/rk1828_dma_direction.bt

mkdir -p "$(dirname "$OUT")"
exec > >(tee -a "$OUT") 2>&1

sudo -v || { echo "sudo refused"; exit 2; }
PID=$(pgrep -f 'rknn3_transfer_proxy_e8b2b4e1' | head -1)
[ -n "${PID:-}" ] || { echo "vendor proxy not running"; exit 2; }
echo "proxy pid = $PID"

sudo cat "/proc/$PID/maps" > /tmp/rk1828_maps.txt
journalctl -u rknn3.service --no-pager 2>/dev/null \
  | grep -o 'vir:0x[0-9a-f]* phy:0x[0-9a-f]* size:[0-9]*' | tail -14 > /tmp/rk1828_pairs.txt

python3 - /tmp/rk1828_maps.txt /tmp/rk1828_pairs.txt "$BPF" <<'PY'
import re, sys
maps, pairs, out = sys.argv[1], sys.argv[2], sys.argv[3]
ranges = []
for ln in open(maps):
    f = ln.split()
    if len(f) < 2: continue
    lo, hi = (int(x, 16) for x in f[0].split("-"))
    ranges.append((lo, hi))
def mapped(a):
    return any(lo <= a < hi for lo, hi in ranges)
keep = []
for ln in open(pairs):
    m = re.match(r"vir:(0x[0-9a-f]+) phy:(0x[0-9a-f]+) size:(\d+)", ln)
    if not m: continue
    vir, phy, size = int(m.group(1),16), int(m.group(2),16), int(m.group(3))
    if mapped(vir):
        keep.append((vir, phy, size))
print("verified pairs (vir currently mapped): %d" % len(keep), file=sys.stderr)
for v,p,s in keep: print("   vir=0x%x phy=0x%x size=%d" % (v,p,s), file=sys.stderr)
if not keep:
    sys.exit("no verified pair: proxy likely re-created its buffers; re-run after a fresh task create")

chain = []
for i,(v,p,s) in enumerate(keep):
    kw = "if" if i == 0 else "else if"
    chain.append("  %s (arg3 >= 0x%x && arg3 < 0x%x) { $va = 0x%x + (arg3 - 0x%x); }" % (kw, p, p+s, v, p))
body = "\n".join(chain)
src = '''/* generated: %d phy->vir pairs, verified against /proc/pid/maps */
kprobe:rk_pcie_local_dma_frombus_block
{
  $s = (uint32)arg4;
  $va = 0;
%s
  @va[tid] = $va;
  @seq = @seq + 1;
  printf("SEQ#%%d size=%%u a3=0x%%llx a2=0x%%llx va=0x%%llx\\n", @seq, $s, arg3, arg2, $va);
  if ($va != 0) { printf("%%r\\n", buf(uptr((uint8*)$va), 64)); }
}
kretprobe:rk_pcie_local_dma_frombus_block
{
  $va = @va[tid];
  if ($va != 0) { printf("RET va=0x%%llx\\n", $va); printf("%%r\\n", buf(uptr((uint8*)$va), 64)); }
  delete(@va[tid]);
}
''' % (len(keep), body)
open(out, "w").write(src)
print("wrote %s" % out, file=sys.stderr)
PY
[ -s "$BPF" ] || { echo "probe generation failed"; exit 3; }
echo "--- generated probe (head)"; head -12 "$BPF"

echo ""
echo "== running baseline under the trace"
sudo timeout 300 bpftrace -B none "$BPF" > /tmp/rk1828_dir.log 2>&1 &
BP=$!
sleep 6
if ! kill -0 "$BP" 2>/dev/null; then
  echo "-- bpftrace exited before the run:"; head -20 /tmp/rk1828_dir.log
  exit 3
fi
python3 "$LOCK" --purpose "dma direction" --wait 600 -- \
  /usr/bin/rknn3_model_test "$MODEL" "$WEIGHT" 0x1 "$INPUT" "" 0 1 0 path none 1 \
  > "$REPO/results/2026-12-13-rkep-trace/run-direction.log" 2>&1
echo "   baseline rc=$?"
sudo pkill -f "bpftrace -B none" >/dev/null 2>&1
sleep 1
wait "$BP" 2>/dev/null

echo ""
echo "== trace head"
head -40 /tmp/rk1828_dir.log
echo ""
echo "== IN/OUT comparison"
grep -c '^IN ' /tmp/rk1828_dir.log | sed 's/^/  IN records:  /'
grep -c '^OUT ' /tmp/rk1828_dir.log | sed 's/^/  OUT records: /'
grep -E 'baseline checksum' "$REPO/results/2026-12-13-rkep-trace/run-direction.log" | head -1
cp /tmp/rk1828_dir.log "$REPO/results/2026-12-13-rkep-trace/trace-direction.log"
echo "done"
