# Q1 hook mock test (no device)

Build and run:

```bash
INC=/home/maoyu/Documents/code/rockchip-npu-notes/research/rk182x-re/refs/rknn3-toolkit/rknn3-runtime/rknn3-api/include
gcc -shared -fPIC -I "$INC" -o /tmp/libmockq.so mockq.c
gcc -I "$INC" -o /tmp/mockmain mockmain.c -L/tmp -lmockq -Wl,-rpath,/tmp
Q1_ALLOC_LOG=/tmp/q1-mock.json \
  LD_PRELOAD=$PWD/../q1_alloc_log.so /tmp/mockmain
diff -u expected-q1-alloc.json /tmp/q1-mock.json
```

`mockq.c` synthesizes two cores' `internal_mem`; the hook must preserve the query return code and emit exactly the expected JSON. This test does not load `librknn3_api_rkcp.so` and does not touch a device.
