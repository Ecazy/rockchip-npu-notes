#!/usr/bin/env bash
# Two modes, both via gdb (bpftrace refuses the file-offset uprobe form on this binary).
#
#   site    -- break at BOTH packet-builder call sites and print the id each passes, so we
#              can tell which site produces the frames that actually reach PCIe
#              (PCIe frames carried +0x04 = 0x45/0x46/0x47; this site path read 7/8)
#   payload -- break at the builder itself and dump the payload object + its data bytes
#
# Runtime address = load base (first mapping in /proc/PID/maps) + file offset, where
# file offset = vaddr - 0x400000 for this ELF.
#
#   sudo research/rk1828-program/scripts/probe-send-queue-gdb.sh site
#   sudo research/rk1828-program/scripts/probe-send-queue-gdb.sh payload
set -uo pipefail

MODE="${1:-site}"
case "$MODE" in
  site)    OUTNAME=send-sites.txt;    FOFF=0x19810 ;;
  payload) OUTNAME=packet-build.txt;  FOFF=0x19810 ;;
  *) echo "usage: $0 [site|payload]" >&2; exit 64 ;;
esac

HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/.." && pwd)
OUT="$REPO/results/2026-12-13-rkep-trace/$OUTNAME"
BIN=/usr/bin/rknn3_transfer_proxy

mkdir -p "$(dirname "$OUT")"
exec > >(tee -a "$OUT") 2>&1

sudo -v || { echo "sudo refused"; exit 2; }
PID=$(pgrep -f 'rknn3_transfer_proxy_e8b2b4e1' | head -1)
[ -n "${PID:-}" ] || { echo "vendor proxy not running"; exit 2; }
BASE=$(sudo awk -v b="$BIN" '$6==b {split($1,a,"-"); print a[1]; exit}' "/proc/$PID/maps")
[ -n "${BASE:-}" ] || { echo "cannot find base mapping"; exit 3; }
ADDR=$(python3 -c "print(hex(int('$BASE',16)+$FOFF))")
SITE_A=$(python3 -c "print(hex(int('$BASE',16)+0x1dd9b))")   # 0x41dd9b
SITE_B=$(python3 -c "print(hex(int('$BASE',16)+0x1e116))")   # 0x41e116
echo "== pid=$PID base=0x$BASE  builder=$ADDR  siteA=$SITE_A  siteB=$SITE_B  mode=$MODE"

GDB=$(mktemp)
if [ "$MODE" = site ]; then
cat > "$GDB" <<GEOF
set pagination off
set confirm off
set \$a = 0
set \$b = 0
break *$SITE_A
commands
silent
set \$a = \$a + 1
printf "A#%d id=%u rsi=0x%lx\n", \$a, *(unsigned int*)\$rsi, \$rsi
continue
end
break *$SITE_B
commands
silent
set \$b = \$b + 1
printf "B#%d id=%u rsi=0x%lx\n", \$b, *(unsigned int*)\$rsi, \$rsi
continue
end
continue
GEOF
else
cat > "$GDB" <<GEOF
set pagination off
set confirm off
set \$n = 0
break *$ADDR
commands
silent
set \$n = \$n + 1
set \$po = *(unsigned long*)(\$rsi+8)
printf "PKT#%d id=%u payload_obj=0x%lx len=%u\n", \$n, *(unsigned int*)\$rsi, \$po, *(unsigned int*)(\$po+0x20)
if \$po > 0x100000
  set \$dp = *(unsigned long*)(\$po+0x10)
  if \$dp > 0x100000
    x/32bx \$dp
  end
end
continue
end
continue
GEOF
fi
echo "== gdb script"; sed 's/^/   /' "$GDB" | head -12

echo "== running one baseline under the device lock"
( sleep 3
  python3 "$REPO/tools/rk1828_device_lock.py" --purpose "probe $MODE" --wait 600 -- \
    /usr/bin/rknn3_model_test \
    /home/maoyu/Documents/code/rockchip-npu-notes/research/rk182x-re/refs/models/mobilenet_v2_v120.rknn \
    /home/maoyu/Documents/code/rockchip-npu-notes/research/rk182x-re/refs/models/mobilenet_v2_v120.weight \
    0x1 "$REPO/results/2026-11-20-hw/input-fixed-20261120.npy" "" 0 1 0 path none 1 \
    > "$REPO/results/2026-12-13-rkep-trace/run-probe-$MODE.log" 2>&1
  echo "   baseline rc=$?" ) &
RUNNER=$!

sudo timeout 180 gdb -p "$PID" -batch -nx -x "$GDB" 2>&1 | grep -E '^(A#|B#|PKT#|0x[0-9a-f]+:)' | head -60
wait $RUNNER 2>/dev/null
rm -f "$GDB"
echo "== baseline checksum"
grep -E 'baseline checksum' "$REPO/results/2026-12-13-rkep-trace/run-probe-$MODE.log" | head -1
echo done
