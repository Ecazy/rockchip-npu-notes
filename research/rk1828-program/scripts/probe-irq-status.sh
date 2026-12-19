#!/usr/bin/env bash
# Calibrate the user-IRQ channel: what does the VENDOR's own POLL_IRQ_USER see?
#
# C-1833 established: poll_status 6 = NSIGPOLL (no event), 1 = POLL_IN (event), and the
# bitmap behind it is set only by the OBJ_IRQ_USER branch -- never by DMA completion.
# Our own 8-message replay got "no event".  Before concluding anything, we need to know
# whether a NORMAL vendor run ever gets POLL_IN at all.  kretprobe on the driver's poll
# function reads cfg->{timeout_ms, sync, virtual_id, poll_status} after the wait.
#
#   sudo research/rk1828-program/scripts/probe-irq-status.sh
set -uo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/.." && pwd)
OUT="$REPO/results/2026-12-13-rkep-trace/irq-status.txt"
BPF=/tmp/rk1828_irq_status.bt

mkdir -p "$(dirname "$OUT")"
exec > >(tee -a "$OUT") 2>&1

cat > "$BPF" <<'BT'
/* struct pcie_ep_obj_poll_virtual_id_cfg { u32 timeout_ms; u32 sync; u32 virtual_id; u32 poll_status; } */
/* rkep_ep_poll_irq_user is NOT traceable (inlined remnant), so hook the ioctl dispatcher
 * instead and filter on the POLL_IRQ_USER command word:
 *   _IOW('P',0x13,16) = (1<<30)|(16<<16)|(0x50<<8)|0x13 = 0x40105013
 * cfg is a USER pointer (arg2); the probe runs in the proxy's context, so uptr() reads it. */
kprobe:pcie_rkep_ioctl
{
  if (arg1 == 0x40105013) { @cfg[tid] = (uint64)arg2; }
}

kretprobe:pcie_rkep_ioctl
{
  $c = @cfg[tid];
  if ($c != 0) {
    printf("POLL tmo=%u sync=%u vid=%u status=%u\n",
           *(uint32*)uptr($c), *(uint32*)uptr($c+4), *(uint32*)uptr($c+8), *(uint32*)uptr($c+12));
    delete(@cfg[tid]);
  }
}
BT
echo "== probe"; sed 's/^/   /' "$BPF" | head -8

sudo -v || { echo "sudo refused"; exit 2; }
sudo timeout 300 bpftrace -B none "$BPF" > /tmp/rk1828_irq.log 2>&1 &
BP=$!
sleep 5
if ! kill -0 "$BP" 2>/dev/null; then
  echo "-- bpftrace exited before the run:"; head -12 /tmp/rk1828_irq.log; exit 3
fi

echo "== running one baseline under the device lock"
python3 "$REPO/tools/rk1828_device_lock.py" --purpose "irq status" --wait 600 -- \
  /usr/bin/rknn3_model_test \
  /home/maoyu/Documents/code/rockchip-npu-notes/research/rk182x-re/refs/models/mobilenet_v2_v120.rknn \
  /home/maoyu/Documents/code/rockchip-npu-notes/research/rk182x-re/refs/models/mobilenet_v2_v120.weight \
  0x1 "$REPO/results/2026-11-20-hw/input-fixed-20261120.npy" "" 0 1 0 path none 1 \
  > "$REPO/results/2026-12-13-rkep-trace/run-irq-status.log" 2>&1
echo "   baseline rc=$?"
sleep 1
sudo pkill -f "bpftrace -B none" >/dev/null 2>&1
sleep 1
wait "$BP" 2>/dev/null

echo "== poll statuses seen"
grep '^POLL' /tmp/rk1828_irq.log | head -40
echo "== summary"
echo "   total   : $(grep -c '^POLL' /tmp/rk1828_irq.log)"
echo "   status=1: $(grep -c 'status=1$' /tmp/rk1828_irq.log)"
echo "   status=6: $(grep -c 'status=6$' /tmp/rk1828_irq.log)"
grep -E 'baseline checksum' "$REPO/results/2026-12-13-rkep-trace/run-irq-status.log" | head -1
cp /tmp/rk1828_irq.log "$REPO/results/2026-12-13-rkep-trace/trace-irq-status.log"
echo done
