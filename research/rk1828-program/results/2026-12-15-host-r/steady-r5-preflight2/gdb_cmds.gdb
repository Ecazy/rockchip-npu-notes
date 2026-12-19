set pagination off
set confirm off
set debuginfod enabled off
handle SIGSEGV stop print nopass
python
import os
exec(compile(open('/home/maoyu/Documents/code/rockchip-npu-notes/research/rk1828-program/results/2026-12-15-host-r/scripts_r5/gdb_capture.py').read(), '/home/maoyu/Documents/code/rockchip-npu-notes/research/rk1828-program/results/2026-12-15-host-r/scripts_r5/gdb_capture.py', 'exec'))
end
