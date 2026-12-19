# 自建E43固定算子与新等待合同证据

权威结论见 [CLAIMS C-240/C-241/C-242](../CLAIMS.md)。C-242已撤回“原五项／最终目标完成”声明；原第3项仍未满足。最终目标由`.reviewer-loop/threads/rk1828-direct-hw/goal.md`定义，successor要求仅为阶段验收。当前证据的固定范围：RK1828当前V1.2.0环境，FP16 Conv+Relu、8→16通道、k3s1p1、20×14；自身RV32控制流、完整配置、可自行序列化的Header/SubModel/NNRV、独立CPU参考。不是任意图编译器或动态firmware Task创建ABI。

## 构建

下面的构建不调用NPU，不读取厂商model/command镜像。使用已有自写汇编和对应packed权重数据；输出目录须为空。

```bash
cd research/rk1828-program
/tmp/rk3env/bin/python tools/rk1828_build_e43_waiter.py \
  --assembly results/2026-11-30-post-submit-device/normal.S \
  --weight results/2026-11-29-pipeline-tool/model1/model.weight \
  --out-dir /tmp/rk1828-e43-own
```

输出model.rknn的SHA应为`89bb3ea04b9a17a1d96b03919ebc809eaab83718ef0aca6af218bd4894aa7e42`，与实际执行的完全自建normal.rknn逐字相同。command为98816B，除自身boot/exec字段和自身程序/向量表外全零；不保留旧command未执行区。geometry_metadata构造I/O形状，计划cap各9216B、internal46592B、weight10240B。Header/SubModel由本工具序列化，不调用vendor编译器生成控制流。

## 完成等待合同

poll0用于提交前空闲就绪，可以接受zero；poll1..5对应已经提交的阶段，等待非零且非busy样本。正常模型与省写第一PC+808=29模型只有一条4B sw→NOP，使用完全相同的新等待谓词和全部9216B输入。第一提交的数值必要性/恢复另由C-237同输入C对照支持，不把寄存器bit直接命名为物理MAC或IRQ。

这是新正常程序的完成协议。旧C-219/C-236/C-237的zero→exit程序在省提交后仍返回，原始记录与结论保持；不声称旧硬件预测因此被证明，也没有改变原requirements文字或默认接受异步选项。

input控制padding：9000 idle预算（0不设预算）、9004首postpoll前CPU delay、9008一次快照阈值。有限预算和协作取消只在全部样本迄今全0时诊断退出，不自动中止busy/曾见nonzero的任务。正常使用budget0；非零预算仅用于冻结的缺提交诊断，不能将其当通用硬件故障恢复。

输出logical8960B，后208B诊断和48B poison。原PIPE16word，WAIT头/六段first-last-count-exit，以及abort poll/budget/strict mask3e/protocol3/commit kind/snapshot seen/captured count/current wait poll。kind1/status7表示仍等待；kind2/status4表示正常完成，kind2/status6为明确idle诊断终止。normal_exit标记只有原正常退出路径才能置1。

## 已执行对照

| 条件 | 实机结果 |
|---|---|
| 正常A/C | finite，原CPU预算内，raw8960B逐字等旧基线 |
| 晚轮询A | 首post第一样本已非busy，iteration1仍正确接受；数据不变 |
| 有限缺提交 | 200000零样本，normal_exit0，下游未进入，status6；不是推理PASS |
| 同输入、仅缺sw29、无预算 | 初始API−1/ACK_FAIL约10秒；拥有的padding回读直接捕获status7/kind1/200000零样本/normal_exit0 |
| 观察后显式idle取消 | 最终记录累计约1517万零样本、normal_exit仍0，kind2/status6，说明是外部诊断终止而非正常完成 |
| 新短预算调用 | 同context成功API0、全新32零样本/seen0/poison；通过后显式关闭两个mem及context并再health |

API失败时native保留context/对象，先posthealth，再只请求FROM padding range[8960,9216)；不读取失败logical输出。确认全idle进度后才TO input budget32，确认最终报告后再做独立pre/posthealth的新短预算调用；所有动作/源码/输入先冻结。失败/EOF不擅自free，保留PID，不把退出当DMA停止。

父载体6个entry共7次run/18次health；完全自建载体4个entry共5次run/14次health。合计12次候选run、32次原始health均oracle0x15ad8318e64ce586，全部worker已关闭。562项模块测试、20条最终字节模型、3项fake-native协议和8项消费者测试通过；模型假设不替代实机。

## 证据复核

从仓库根目录运行，无设备调用：

```bash
/tmp/rk3env/bin/python research/rk1828-program/results/2026-11-30-post-submit-device/audit.py
/tmp/rk3env/bin/python research/rk1828-program/results/2026-11-30-self-waiter/audit.py
/tmp/rk3env/bin/python research/rk1828-program/results/2026-11-30-final-admission/audit.py
```

不要原样重跑已执行freeze/tag；新设备尝试需新目录、实际输入/工具/模型SHA及预写判据。每次真实run前后health固定oracle，实际失健康立即停止全部工作等待用户断电上电，不刷固件/驱动/服务重启。

更早的能力：单Core多阶段见rv32-pipeline.md；跨Core三阶段回传见rv32-roundtrip.md；同公开context/tensor对象复用见rv32-roundtrip-reuse.md。SDK phys/buffer_id为0、barrier计数全0等未解观察仍保留，不升级为物理页、精确Core或IRQ证明。

## 最终目标与未验收项

权威结论见CLAIMS C-242及U-02。新post-submit等待合同不能替代原第3项“不返回”判据。最终目标还要求至少两个Core真实计算、至少两个独立Task、独立执行及设备侧数据依赖执行，结合完整配置逐写地址／值／src{slot,addend}和事件分组核对、独立逐元素数值、完成／依赖状态与多次健康运行验收。当前固定算子记录不能证明这些要求已全部满足；host顺序或搬运、两个core_mask、同Task多阶段均不能替代。历史错误声明逐字保存在final-admission/retracted-v1；requirements文件未修改。
