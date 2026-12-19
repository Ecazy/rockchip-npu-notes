#!/bin/sh
set -e
REPO="/home/maoyu/Documents/code/rockchip-npu-notes/research/rk1828-program"
mount --bind /dev /host/dev
mount --bind /proc /host/proc
mount --bind /sys /host/sys
mount -t tracefs tracefs /host/sys/kernel/tracing
mount --bind /repo "/host$REPO"
mount --bind /hosttmp /host/tmp
exec chroot /host /bin/bash "$REPO/results/2026-12-15-host-r/scripts_v6/inner_runner.sh"
