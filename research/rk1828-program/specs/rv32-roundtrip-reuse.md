# 固定E43管线的持久context复用

证据与边界见 [CLAIMS C-230/C-231](../CLAIMS.md)。RV32三阶段模型/权重与 [roundtrip工具](rv32-roundtrip.md) 相同；新增Host worker一次初始化并保留公开context和四个tensor对象，逐job更新输入、poison输出、执行同一个模型。每个job内部仍是Root→Peer→Root，无Host中间搬运。

| 生命周期 | 操作 |
|---|---|
| session启动前 | Python vendor health |
| worker启动 | init/load/model_init各一次；两个input、两个output各分配一次；发READY |
| 每个job | Python prehealth；RUN index；native覆盖输入/poison全部输出/sync/run/readback；发DONE；Python posthealth；完整数值/消息/identity验收；serial.is_ok放行 |
| 正常或已完成job的验收失败 | Python仅在posthealth成功且收到DONE后发CLOSE；worker显式destroy；Python close后health |
| 真实health失败 | 立即86，不分析/汇总，不再RUN或CLOSE |
| stdin EOF/协议错误/run异常 | worker只_Exit，不主动调用device cleanup；不能据此推断DMA停止 |

共N个job，health为2N+2次，oracle0x15ad8318e64ce586。health使用另一个vendor context，worker保持自己的context/tensor，这个间隔是当前设备证据条件；没有无间隔高压吞吐结论。RUN严格index0..N-1，不允许重复/跳号。worker在启动前把TSV指定的每份9216B输入读入Host内存，等待Python放行后才写入既有tensor并执行。

原生stdout中的RK1828_REUSE_EVENT为独立JSON行，READY/DONE包含pid、context handle、init/load/alloc软件报告及4个mem_object/virt/phys/buffer_id/fd/size/core_id；DONE还有job_index/run_call_count。native.json保存同样identity和实际输出信息。Python按整个READY identity逐字段检查每个DONE/native，并检查输出文件新鲜度；各job状态/CPU参考/原始single-Core字节/当前消息/canary仍由原roundtrip验收器处理。预期软件失败的gate可PASS，完整推理仍为FAIL_EXPECTED_APPLICATION_FAILURE，之后才能执行恢复job。

当前SDK实际报告phys=0、buffer_id=0、fd=-1；可认证同公开API context/tensor对象/Host虚拟地址及稳定的RV32 masked地址，不能据此认证物理页身份或runtime内部没有重分配。软件计数也不是HW IRQ，四轮barrier poll全0仍为C-224未解观察。复用测试只覆盖当前E43和声明的软件故障类型，不代表真实硬件故障恢复或通用动态图ABI。

从research/rk1828-program执行（构建/prepare/dry-run均不调用NPU）：

```bash
bash tools/build_roundtrip_reuse_worker.sh \
  ../rk182x-re/refs/rknn3-toolkit/rknn3-runtime/rknn3-api/include/rknn3_api.h \
  /tmp/rknn3_roundtrip_reuse_worker

# 先按rv32-roundtrip.md，用prepare为每个尝试生成独立UUID/nonce、CPU参考、
# 对应的single-Core基线。A1、软件失败、B1等job使用相同模型/权重/health。
/tmp/rk3env/bin/python tools/rk1828_roundtrip_reuse_prepare.py \
  --jobs /tmp/job-A1/freeze.json /tmp/job-fail/freeze.json /tmp/job-B1/freeze.json \
  --worker /tmp/rknn3_roundtrip_reuse_worker \
  --prediction /tmp/my-preregistered-cases.md \
  --out-dir /tmp/rk1828-reuse-freeze

/tmp/rk3env/bin/python tools/rk1828_roundtrip_reuse_entry.py \
  --freeze /tmp/rk1828-reuse-freeze/freeze.json \
  --out-root /tmp/rk1828-reuse-runs --tag new-session --dry-run
```

prepare拒绝重复job名字/nonce、不同model/weight/mask/health、非两input、含tab/newline路径；输出必须空目录，设备尝试目录不得存在。一次session工具上限64job，设备已验收11job，不将上限当覆盖范围。prepare把全部实际输入路径写TSV并冻结各job配置、worker二进制、Host源码及设备前判据。真实设备执行使用预声明freeze，去掉dry-run；不要复用已经实际执行过的job nonce。

外层entry仍用rk1828_serial_calib.run_one/is_ok；session内每个job独立health/记录并用相同is_ok短路。batch PASS表示全部job符合各自预声明判据，包含已明确区分的预期应用失败；不能把它读成全部job推理成功。任何意外gate失败立即停止后续job。模拟health失败测试没有操作实际设备；原生协议测试静态链接fake API，不加载vendor API实现。
