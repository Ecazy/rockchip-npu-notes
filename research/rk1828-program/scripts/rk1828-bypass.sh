#!/usr/bin/env bash
# ============================================================================
# RK1828 "bypass RKNN" one-shot runner.
#
#   sudo research/rk1828-program/scripts/rk1828-bypass.sh                 # replay 8 vendor messages
#   sudo research/rk1828-program/scripts/rk1828-bypass.sh --control       # same, but no write
#   sudo research/rk1828-program/scripts/rk1828-bypass.sh --preset msg1   # replay only message #1
#
# It does everything end to end and interprets the result itself:
#   1. sanity: root, device node, vendor proxy alive
#   2. health baseline          -> abort if the frozen oracle does not come back
#   3. self-authored DMA replay  -> polls BOTH virtual id 0 (the card's) and our own
#   4. health baseline again     -> abort-and-report if the card degraded
#   5. verdict + artifact paths
#
# Everything is logged to results/2026-12-13-bypass/<timestamp>/ so a failure is
# diagnosable from the log alone -- no back-and-forth.
#
# Exit codes: 0 ok / 2 not root / 3 no proxy / 4 unhealthy before / 5 run failed / 6 unhealthy after
# ============================================================================
set -uo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/.." && pwd)
TOOL="$REPO/tools/rk1828_selfsend.py"
LOCK="$REPO/tools/rk1828_device_lock.py"
MODEL="/home/maoyu/Documents/code/rockchip-npu-notes/research/rk182x-re/refs/models/mobilenet_v2_v120.rknn"
WEIGHT="/home/maoyu/Documents/code/rockchip-npu-notes/research/rk182x-re/refs/models/mobilenet_v2_v120.weight"
INPUT="$REPO/results/2026-11-20-hw/input-fixed-20261120.npy"
ORACLE="0x15ad8318e64ce586"
DEV=/dev/pcie-rkep-0000:02:00.0

PRESET=seq8
CONTROL=0
POLL=2.0
while [ $# -gt 0 ]; do
  case "$1" in
    --control) CONTROL=1; shift ;;
    --preset)  PRESET="${2:?--preset needs a value}"; shift 2 ;;
    --poll)    POLL="${2:?--poll needs a value}"; shift 2 ;;
    -h|--help) sed -n '2,26p' "$0" | sed 's/^# {0,1}//'; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 64 ;;
  esac
done

STAMP=$(date +%Y%m%d-%H%M%S)
OUT="$REPO/results/2026-12-13-bypass/$STAMP"
mkdir -p "$OUT"
exec > >(tee -a "$OUT/report.txt") 2>&1

say() { printf '%s\n' "$*"; }
hr()  { say "------------------------------------------------------------"; }

say "== run $STAMP"
say "   preset=$PRESET  control=$CONTROL  poll=${POLL}s"

# ---------------------------------------------------------------- 1. sanity
[ "$(id -u)" -eq 0 ] || { say "!! needs root: sudo $0"; exit 2; }
[ -c "$DEV" ] || { say "!! device node $DEV missing"; exit 3; }
PID=$(pgrep -f 'rknn3_transfer_proxy_e8b2b4e1' | head -1)
[ -n "${PID:-}" ] || { say "!! vendor proxy not running (rknn3.service down?)"; exit 3; }
say "   proxy pid=$PID"

baseline() {   # $1 = tag ; prints the checksum or nothing
  python3 "$LOCK" --purpose "bypass $1" --wait 900 -- \
    /usr/bin/rknn3_model_test "$MODEL" "$WEIGHT" 0x1 "$INPUT" "" 0 1 0 path none 1 \
    > "$OUT/health-$1.log" 2>&1
  local rc=$?
  local cs
  cs=$(grep -o 'baseline checksum: 0x[0-9a-f]*' "$OUT/health-$1.log" | head -1 | awk '{print $3}')
  say "   baseline[$1] rc=$rc checksum=${cs:-none}" >&2
  printf '%s' "${cs:-}"
}

# ---------------------------------------------------------------- 2. health before
hr; say "== 1/3 health baseline before"
CS1=$(baseline before)
if [ "$CS1" != "$ORACLE" ]; then
  say "!! device is NOT healthy (want $ORACLE). Stop here."
  say "!! recovery: full power cycle (systemctl restart does not help -- C-1810)."
  say "   log: $OUT/health-before.log"
  exit 4
fi

# ---------------------------------------------------------------- 3. the actual run
hr; say "== 2/3 self-authored DMA replay"
ARGS=(--preset "$PRESET" --irq --poll "$POLL")
[ "$CONTROL" = 1 ] && ARGS+=(--no-push)
say "   python3 $TOOL ${ARGS[*]}"
python3 "$TOOL" "${ARGS[@]}" > "$OUT/replay.log" 2>&1
RC=$?
say "   replay rc=$RC"
grep -E '^(virtual id|MSI detect|IRQ poll|pushed|ring 0x|using session)' "$OUT/replay.log" | sed 's/^/   /'

# ---------------------------------------------------------------- 4. health after
hr; say "== 3/3 health baseline after"
CS2=$(baseline after)
if [ "$CS2" != "$ORACLE" ]; then
  say "!! device degraded after the run (want $ORACLE)."
  say "!! recovery: full power cycle. log: $OUT/health-after.log"
  exit 6
fi

# ---------------------------------------------------------------- 5. verdict
hr; say "== verdict"
V0=$(grep 'IRQ poll\[after push vid=0\]:' "$OUT/replay.log" | tail -1 | sed -n 's/.*poll_status=\([0-9][0-9]*\).*/\1/p')
V2=$(grep 'IRQ poll\[after push vid=[0-9][0-9]*\]:' "$OUT/replay.log" | tail -1 | sed -n 's/.*poll_status=\([0-9][0-9]*\).*/\1/p')
DIFF=$(grep -o 'diff=[0-9]*' "$OUT/replay.log" | sort -t= -k2 -n | tail -1 | awk -F= '{print $2}')

say "   card IRQ on vid 0 : ${V0:-not measured}"
say "   our  IRQ on vid N : ${V2:-not measured}"
say ""
if [ "${V0:-}" = "1" ]; then
  say "   RESULT: *** CARD RESPONDED *** (POLL_IN on the card's own virtual id)"
  say "           first positive evidence that a self-authored frame was accepted."
elif [ "${V0:-}" = "6" ]; then
  say "   RESULT: no card response -- but the detector is trustworthy this time:"
  say "           vendor run shows 23/43 POLL_IN on vid 0, ours shows none."
  say "           Next question: what makes the vendor's frames different."
else
  say "   RESULT: IRQ status not readable from this run -- see $OUT/replay.log"
fi
say ""
say "   artifacts: $OUT"
say "     report.txt   this log"
say "     replay.log   full tool output (frames, IRQ, ring diffs)"
say "     health-*.log vendor baseline before/after"
exit 0
