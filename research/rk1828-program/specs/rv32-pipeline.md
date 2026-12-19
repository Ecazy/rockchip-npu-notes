# 单 RV32 E43 多阶段管线工具

当前证据状态以 [CLAIMS C-210/C-211](../CLAIMS.md) 为准；本页说明工具接口和资源契约。工具不从 `results/` 导入执行代码。构建与准备阶段只读已有模型/权重及 CPU ONNX，不枚举 NPU。

固定范围：E43 FP16 8→16 通道、20×14。阶段数可构建为1..8；设备验收仅覆盖本批N2/N3，N1及N4..N8仅有离线证据。每个后继阶段读取前一输出的前8通道，RV32把NCHW FP16转换为NC1HWC2（8数据通道+8零通道），再写完整NPU配置并轮询原CSR。一个FBS Task、一个RV32 command、一次Host run，阶段间不经过Host。

| 资源 | 布局 |
|---|---|
| 输入 | NCHW逻辑 `(1,8,20,14)`；native `(1,1,20,14,16)` FP16，逻辑8960B、容量9216B |
| 输出 | native NCHW `(1,16*N,20,14)`，阶段i占 `[8960*i,8960*(i+1))` |
| 输出尾部 | 64B PIPE v1软件状态；总容量 `align(8960*N+64,512)` |
| workspace | 46592B：原NPU阶段工作区37376B顺序复用，尾部9216B供adapter |
| 权重 | 每阶段一个10240B E43 packed块；单region `[512,10240*N-512]`；const每阶段增10240 |
| command RAM | 原scratch+256..303保存当前阶段、原地址、table、软件计数/位图 |

`--completion` 必须显式选择。`diagnostic` 记录原邮箱gate并无条件发送已知诊断完成信号，最终成功仍要求独立数值和软件状态通过；`gated` 保留bit0门控。当前设备批次只运行diagnostic。C-208旧ACK_FAIL候选未重试，根因未定；不能把选用diagnostic说成已定位/修复旧故障。

PIPE尾部按little-endian uint32读取：

| word | 字段 |
|---:|---|
| 0..2 | tag=`0x50495045`、version=1、planned stages |
| 3..5 | status、current index、completed count |
| 6..7 | entered mask、completed mask |
| 8..12 | 原X、输出base、const0、internal、pack scratch（未转换时为0） |
| 13..15 | mailbox gate原值、image-relative mailbox指针、注入selector |

正常完成status4、index=count=N、两个mask均 `(1<<N)-1`。输入padding+8968为0时正常；selector j∈1..N表示第j阶段配置前的软件失败，status2、index=count=j-1、两个mask均为前缀，剩余输出必须完整保持FP16 qNaN poison。无效selector由设备软件status5拒绝；准备CLI不生成无效selector。所有计数与位图都是软件字段，不是HW IRQ。

构建器先确认原command中的程序段与既有own emitter逐字相同，再生成阶段循环并从最终字节重算scratch/mailbox PC anchors。离线校验覆盖正常、每个失败边界、无效selector和gate0/1，核对完整分阶段MMIO流、adapter前驱选择和CPU写界。解释器简化CSR、把精确FENCE RW,RW作顺序no-op，不模拟NPU算术，不能替代板端数值。

从 `research/rk1828-program` 执行以下示例。示例使用本机已有归档资产；缺少源资产时需先恢复对应证据文件。

```bash
bash tools/build_pipeline_runner.sh /tmp/rknn3_pipeline_runner

/tmp/rk3env/bin/python tools/rk1828_pipeline.py \
  --source-model results/2026-11-27-m1-dualcore/m1-single-core0-mask1.rknn \
  --trace results/2026-11-24-minconv/e43-blind20x14/trace-20x14-predicted.json \
  --emitter-build results/2026-11-24-minconv/e43-blind20x14/ours-20x14-build.json \
  --weights results/2026-11-29-pipeline-tool/w0.weight \
            results/2026-11-29-pipeline-tool/w1.weight \
            results/2026-11-29-pipeline-tool/w0.weight \
  --completion diagnostic --out-dir /tmp/rk1828-pipeline-model

/tmp/rk3env/bin/python tools/rk1828_pipeline_prepare.py \
  --build /tmp/rk1828-pipeline-model/build.json \
  --input results/2026-11-24-minconv/e43-blind20x14/input-a.npy \
  --onnx-models results/2026-11-27-m1-dualcore/variant/source-variant.onnx \
                results/2026-11-24-minconv/e43-blind20x14/spec/source.onnx \
                results/2026-11-27-m1-dualcore/variant/source-variant.onnx \
  --native-executable /tmp/rknn3_pipeline_runner \
  --health-freeze results/2026-11-29-rv32-chain/freeze-chain_a.json \
  --out-dir /tmp/rk1828-pipeline-input

/tmp/rk3env/bin/python tools/rk1828_pipeline_entry.py \
  --freeze /tmp/rk1828-pipeline-input/freeze.json \
  --out-root /tmp/rk1828-pipeline-runs --tag A1 --dry-run
```

构建/准备的输出目录必须为空，设备尝试目录不得复用。`--dry-run`不调用RKNN；实际设备执行使用已预声明实验的冻结文件，通过同一entry去掉该选项。entry递归检查SHA、经过既有serial gate，各次pre/posthealth固定oracle `0x15ad8318e64ce586`；真实health失败立即退出86，不解析输出，不继续任何工作。测试中的health失败仅为mock。

准备器要求CPU ONNX模型与packed权重块逐阶段对应，强制CPUExecutionProvider、native FP16输入舍入和阶段间FP16舍入。各阶段预算独立取refmax/256，不按实测调整；零参考尚不由该准备器评分。运行器完整比较每个计算阶段，未执行后缀必须全poison，输入与未用padding不变。可选旧baseline只有提供时才参与；本批第三阶段由独立CPU参考和A重复逐字比较验收，未声称已有旧设备baseline。

应用失败门控可以PASS，但 `complete_pipeline_inference_PASS` 必须为false，`numerical_verdict=FAIL_EXPECTED_APPLICATION_FAILURE`。API transport成功本身不算计算通过。

本工具不提供固件多Task submit/wait ABI、跨Core supervisor或硬件故障恢复；当前两Core非顺序证据另见C-206，不由这个单Core管线替代。
