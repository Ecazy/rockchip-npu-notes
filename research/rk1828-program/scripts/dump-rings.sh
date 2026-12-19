#!/usr/bin/env bash
# READ-ONLY dump of 4 KiB from every shared (rw-s) mapping of the vendor proxy, to .bin files.
#
# Why this shape:
#   * 'dump memory' keeps failing here, so only 'x/Nbx' is used, and gdb's hex goes to a
#     file that python parses into bytes -- nothing is truncated by 'head'.
#   * journal vir->phy tables go stale when the proxy rebuilds its buffers, so the mapping
#     list is re-read from /proc/<pid>/maps every time.
#   * snapshots are per-tag, so two different PHASES of the same session can be diffed
#     offline.  That is the only way to tell "changed by a run" from "constant".
#
#   sudo research/rk1828-program/scripts/dump-rings.sh --tag idle
#   sudo research/rk1828-program/scripts/dump-rings.sh --tag postrun --run
set -uo pipefail

TAG=snap
RUN=0
while [ $# -gt 0 ]; do
  case "$1" in
    --tag) TAG="${2:?--tag needs a name}"; shift 2 ;;
    --run) RUN=1; shift ;;
    *) echo "usage: $0 [--tag NAME] [--run]" >&2; exit 64 ;;
  esac
done

HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/.." && pwd)
OUT="$REPO/results/2026-12-13-rkep-trace/rings/$TAG"
NBYTES=4096
TMP=$(mktemp -d)

mkdir -p "$OUT"
exec > >(tee -a "$OUT/console.txt") 2>&1      # archive the console: a run we cannot read is not evidence
sudo -v || { echo "sudo refused"; exit 2; }

if [ "$RUN" = 1 ]; then
  echo "== running one vendor baseline so the rings hold a known run's state"
  python3 "$REPO/tools/rk1828_device_lock.py" --purpose "dump-rings $TAG" --wait 600 -- \
    /usr/bin/rknn3_model_test \
    /home/maoyu/Documents/code/rockchip-npu-notes/research/rk182x-re/refs/models/mobilenet_v2_v120.rknn \
    /home/maoyu/Documents/code/rockchip-npu-notes/research/rk182x-re/refs/models/mobilenet_v2_v120.weight \
    0x1 "$REPO/results/2026-11-20-hw/input-fixed-20261120.npy" "" 0 1 0 path none 1 \
    > "$REPO/results/2026-12-13-rkep-trace/run-$TAG.log" 2>&1
  echo "   baseline rc=$?"
fi

PID=$(pgrep -f 'rknn3_transfer_proxy_e8b2b4e1' | head -1)
[ -n "${PID:-}" ] || { echo "vendor proxy not running"; exit 2; }
echo "== proxy pid = $PID"
sudo cat "/proc/$PID/maps" > "$TMP/maps.txt" || { echo "cannot read maps"; exit 3; }

python3 - "$TMP/maps.txt" "$TMP/list.txt" <<'PY'
import sys
out = []
for ln in open(sys.argv[1]):
    f = ln.split()
    if len(f) < 2 or "s" not in f[1]:
        continue
    lo, hi = (int(x, 16) for x in f[0].split("-"))
    if hi - lo >= 262144:
        out.append("%x %x %d" % (lo, hi, hi - lo))
open(sys.argv[2], "w").write("\n".join(out))
PY
echo "regions >= 256 KiB: $(wc -l < "$TMP/list.txt")   tag=$TAG   out=$OUT"
echo ""

: > "$OUT/strings.txt"
echo "# printable runs >= 8 chars, per region, tag=$TAG" >> "$OUT/strings.txt"

while read -r lo hi sz; do
  raw="$TMP/raw_$lo.txt"
  sudo gdb -p "$PID" -batch -nx -ex "x/${NBYTES}bx 0x$lo" \
    > "$raw" 2>"$TMP/err_$lo.txt" || true
  python3 - "$raw" "$OUT/$lo.bin" "$lo" "$NBYTES" "$OUT/strings.txt" "$sz" <<'PY'
import re, sys
raw, binp, lo_s, n_s, strp, sz = sys.argv[1:7]
lo, n, sz = int(lo_s, 16), int(n_s), int(sz)
buf = bytearray(n); got = 0
for ln in open(raw, encoding="utf-8", errors="replace"):
    m = re.match(r"^(0x[0-9a-f]+):\s+(.*)$", ln.strip())
    if not m:
        continue
    base = int(m.group(1), 16) - lo
    for i, tok in enumerate(m.group(2).split()):
        t = tok.strip()
        if not t.startswith("0x"):
            continue
        off = base + i          # per-token offset (a line-address-only version collapsed 8 bytes)
        if 0 <= off < n:
            buf[off] = int(t, 16) & 0xFF
            got += 1
open(binp, "wb").write(bytes(buf))
nonzero = sum(1 for b in buf if b)
tagc = "SEND" if buf[:4] == b"SEND" else ("0xa5" if buf[:4] == b"\xa5" * 4 else "")
print("[0x%012x] size=%-9d got=%-6d nonzero=%-6d %-5s %s"
      % (lo, sz, got, nonzero, tagc, " ".join("%02x" % b for b in buf[:16])))
if got == 0:
    print("   !! gdb produced no readable lines for this region")
runs, cur, start = [], "", 0
for i, b in enumerate(buf):
    if 32 <= b < 127:
        if not cur: start = i
        cur += chr(b)
    else:
        if len(cur) >= 8: runs.append((start, cur))
        cur = ""
if len(cur) >= 8: runs.append((start, cur))
if runs:
    with open(strp, "a", encoding="utf-8") as fh:
        fh.write("\n== 0x%012x\n" % lo)
        for off, s in runs:
            fh.write("   +0x%04x  %s\n" % (off, s.replace("\n", "\\n")))
PY
done < "$TMP/list.txt"

echo ""
echo "== gdb stderr per region (why a dump failed)"
for f in "$TMP"/err_*.txt; do
  [ -s "$f" ] || continue
  echo "  $(basename "$f"): $(head -1 "$f" | cut -c1-140)"
done | head -6

sudo rm -rf "$TMP"
echo ""
echo "bins + strings.txt in $OUT"
