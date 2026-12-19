# 两个RV32 Actor的E43跨Core回传管线

证据与限制以 [CLAIMS C-227/C-228/C-229](../CLAIMS.md) 为准；零barrier poll观测见C-224。执行代码位于tools/，不从实验目录导入程序。当前固定FP16、20×14、8→16通道，阶段权重W0/W1/W0，两Actor由runtime静态预启动；没有动态firmware Task创建、精确物理Core、HW IRQ计数或硬件故障恢复接口。

```mermaid
sequenceDiagram
    participant H as Host
    participant R as Root RV32
    participant P as Peer RV32
    H->>R: 单次run，X和当前nonce
    H->>P: dummy和同一nonce
    R->>R: W0(X)→Z，repack并NPU发布
    R->>P: Ready；Peer remote-read Z pack
    P->>P: W1→Y，repack并NPU发布
    P->>R: 当前ACK；Root remote-read Y pack
    R->>R: W0→F
    R->>P: 当前FinalOK/FAIL
    P->>P: 验Final并汇总软件状态
    R->>H: Z/F及诊断
    P->>H: Y及诊断
```

消息与数据由自写RV32下发NPU copy传输；CPU只repack本地首8输出通道并补8个零通道。Host只在run前初始化、run后回读。四轮barrier依次用于Ready、ACK/Y可读、Final可读、释放。离线模型采用合成伙伴到达/释放、CSR及FENCE顺序no-op，并注入CPU卷积结果；不能证明硬件等待/coherence/IRQ。

| 资源 | Root | Peer |
|---|---|---|
| input | NC1HWC2 FP16，8960B logical/9216B capacity | 同左；dummy不参与正常依赖 |
| output | NCHW Z@0、F@8960；17920B logical/18432B capacity | NCHW Y@0；8960B logical/9216B capacity |
| output tail | 192B诊断+320B poison | 192B诊断+64B poison |
| internal | 46592B | 46592B |
| working/published data | `[0,37376)`工作区；Conv后`[0,8960)`发布Z pack | 同工作区；Conv后发布Y pack |
| pack/received predecessor | `[37376,46336)` | 同左 |
| Ready/ACK/Final | 三个32B区@46336/46368/46400 | 同左 |
| weights | 30720B，W0/W1/W0各10240B；阶段0/2用+0/+20480 | 同布局；阶段1用+10240 |
| command | 127488B；code@0x1502c，context@0x1802c+256..371 | 同左 |

Root收到当前ACK之前不复用原Z发布区；Peer发布Y后保持至最后释放。CPU禁止写逻辑Z/Y/F、发布/接收的消息和跨域数据区。pack区是显式CPU adapter区，发布区只由NPU写。

输入padding：ReadyOK/FAIL@8960/8992，AckOK/FAIL@9024/9056，软件flag@9088（Root阶段0或Peer阶段1），保留0@9092，Root finalflag@9096，FinalOK/FAIL@9120/9152。所有32B消息均为finite-normal FP16位型，类型和24B job nonce逐字比较。Root只有已有Z、实际收到当前ACK_OK、finalflag0才回读Y并计算F。Peer读回当前Final后设置整体软件status，已有Y不能代表整个管线成功。

诊断为48×little-endian u32，位于各自logical尾部：

| word | 内容 |
|---|---|
| 0..9 | RTP1 tag、role、global status、local DATA、Ready class、ACK class、jobs、rounds、local id、mask |
| 10..14 | input/output/self/root/peer masked地址 |
| 15..17 | barrier0..2软件poll计数（实际全0，原因未解） |
| 18..25 | Root实际ACK或Peer实际Ready32 |
| 26..31 | ABI guard、mailbox gate、mailbox地址、logical bytes、error、version2 |
| 32..35 | Root final DATA（Peer为0）、Final class、barrier3 poll、完成stage mask |
| 36..43 | 实际Final32（Root自读发布区，Peer远端读回） |
| 44..47 | 本Actor完成stage count、last copy source/dest、保留0 |

成功status4，Root mask5/count2、Peer mask2/count1，jobs7/6，rounds4；应用失败status2，保留已计算数值，未计算阶段全qNaN poison。Root拒绝旧ACK为class3/error7；Peer拒绝旧Ready为class3/error7。计数、mask和状态均为软件字段。

从research/rk1828-program执行以下离线命令（依赖本机已归档资产），使用全新目录：

```bash
bash tools/build_roundtrip_runner.sh \
  ../rk182x-re/refs/rknn3-toolkit/rknn3-runtime/rknn3-api/include/rknn3_api.h \
  /tmp/rknn3_roundtrip_runner

/tmp/rk3env/bin/python tools/rk1828_roundtrip.py \
  --template results/2026-11-29-dual-pipeline/model/model.rknn \
  --trace results/2026-11-24-minconv/e43-blind20x14/trace-20x14-predicted.json \
  --prefix-plan results/2026-11-29-copy-control/full-plan.json \
  --weight results/2026-11-29-dual-pipeline/model/model.weight \
  --out-dir /tmp/rk1828-roundtrip-model

/tmp/rk3env/bin/python tools/rk1828_roundtrip_prepare.py \
  --build /tmp/rk1828-roundtrip-model/build.json \
  --input results/2026-11-24-minconv/e43-blind20x14/input-a.npy \
  --dummy results/2026-11-24-minconv/e43-blind20x14/input-b.npy \
  --onnx-models results/2026-11-27-m1-dualcore/variant/source-variant.onnx \
                results/2026-11-24-minconv/e43-blind20x14/spec/source.onnx \
                results/2026-11-27-m1-dualcore/variant/source-variant.onnx \
  --single-core-output results/2026-11-29-pipeline-tool/runs/three_a1/native/output-0.bin \
  --native-executable /tmp/rknn3_roundtrip_runner \
  --health-freeze results/2026-11-30-cross-conv/freeze-conv_a1.json \
  --out-dir /tmp/rk1828-roundtrip-input

/tmp/rk3env/bin/python tools/rk1828_roundtrip_entry.py \
  --freeze /tmp/rk1828-roundtrip-input/freeze.json \
  --out-root /tmp/rk1828-roundtrip-runs --tag new-A --dry-run
```

prepare默认用UUID生成job/nonce，`--job`供可控离线复算，真实不同尝试不得复用同job。`--fail-stage 1/2/3`表示生产者/消费者/最终阶段软件失败；`--stale-ready`或`--stale-ack`表示旧nonce，一次最多一个故障。prepare重跑ORT CPU参考，native输入和每阶段首8输出都按FP16舍入，各段预算refmax/256；要求同输入single-Core三段原始输出先满足CPU预算，再保存为逐字baseline。因此新输入需先取得对应单Core基线；零参考和通用新几何不由本工具处理，CPU模型必须与packed权重对应。

准备目录必须空，设备尝试目录不得存在；不要修改已freeze钉住的源码，后续实现使用新版本。dry-run不调用RKNN；设备调用须预声明判据，使用冻结文件并去掉dry-run，经过serial gate及pre/posthealth oracle0x15ad8318e64ce586。真实失去健康立即86并停止一切工作。run递归校验SHA、完整比较每个8960B阶段/消息/状态/input/余padding；应用失败gate可PASS，但complete_roundtrip_inference_PASS=false、numerical_verdict=FAIL_EXPECTED_APPLICATION_FAILURE。
