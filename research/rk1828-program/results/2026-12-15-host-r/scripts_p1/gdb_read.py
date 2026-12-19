import gdb, os
va = int(os.environ['P1_GDB_VA'], 0)
size = int(os.environ['P1_GDB_SIZE'])
out = os.environ['P1_GDB_OUT']
inf = gdb.selected_inferior()
data = bytes(inf.read_memory(va, size))
with open(out, 'wb') as f:
    f.write(data)
    f.flush(); os.fsync(f.fileno())
try:
    gdb.execute('detach')
except Exception:
    pass
