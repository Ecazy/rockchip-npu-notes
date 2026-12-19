set pagination off
set confirm off
set debuginfod enabled off
handle SIGSEGV stop print nopass
handle SIGUSR1 stop print nopass
set follow-fork-mode parent
set detach-on-fork on
python
import os
exec(compile(open('/home/maoyu/Documents/code/rockchip-npu-notes/research/rk1828-program/results/2026-12-15-host-r/scripts_wo3a/gdb_trace_runner.py').read(), '/home/maoyu/Documents/code/rockchip-npu-notes/research/rk1828-program/results/2026-12-15-host-r/scripts_wo3a/gdb_trace_runner.py', 'exec'))
end
