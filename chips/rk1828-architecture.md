# RK1828 NPU 与系统逻辑架构

> 本文保留当时的架构分析与迁移判断。当前实现和硬件验收请查 [RK1828 模块首页](../research/rk1828-program/README.md)。

![RK1828 NPU architecture](../research/figures/rk1828-architecture.svg)

核验日期：2026-12-11。按照 Task front end / Execution units / Memory 三层组织，结合厂商规格与 RKNN3 SDK、模型指令和实机记录绘制。实线与虚线分别表示功能数据流、控制与程序流，并非片内物理总线。主图不包含尚未证实的缓存和搬运拓扑。

## 资料来源

| 来源 | 校验范围 |
|---|---|
| [瑞芯微 RK182X 产品页](https://www.rock-chips.com/a/cn/product/RK18xilie/2025/1114/2113.html) | 厂商官网直接核验：多核 RISC-V、多核 NPU、2.5/5 GB 内置 DRAM、PCIe 2.0 / USB 3.0。 |
| Rockchip RK1820/RK1828 Datasheet, Rev 1.5, 2026-04-15，§1.2.1–1.2.5、Fig. 1-1（p.12） | 从互联网第三方文档镜像取回的厂商编制 PDF，带保密水印，非官网直链；仅交叉核对规格，不在仓库转载原件。SHA-256 `090812f2e9ead7ce06bcb230cec5ca75324b01c4b8972195e9f987aa7112ad14`。 |
| [RKNN3 Toolkit 官方仓库](https://github.com/airockchip/rknn3-toolkit)，本地冻结 `2136cc54fa79ad289c43e56ed9cf7e63ef56439b`，v1.1.0 | 官方 SDK、模型、固件及 Quick Start；见 [已归档下载来源](../research/rk182x-re/evidence/source-manifest.json)。 |
| [RK1828 命令生成分析](../research/rk182x-re/README.md)、[NPU 控制模型](../research/rk1828-program/specs/npu-control-model.md)、[版本域实机记录](../research/rk1828-program/docs/archive/DECISION-D3.md) | NPU 控制程序、寄存器模块、提交路径与设备报告核数；不是厂商公布的 NPU 微架构图。 |

## 已核验模块

| 模块 | 角色与证据 |
|---|---|
| SRV / VRV0 / VRV1 | Datasheet §1.2.1：三颗 RV64 应用处理器，各有 32 KB L1 I-cache、32 KB L1 D-cache、128 KB L2；两颗 VRV 支持 128-bit 向量单元。RV64 不等于下方 NPU 模型的 RV32 控制程序。 |
| Runtime / task scheduler | 设备端固件负责程序装载、地址绑定、任务排队与提交；Host 经 PCIe 传输。见 [命令生成分析](../research/rk182x-re/README.md)。图中的任务调度器是软件功能块，不是第四颗 CPU。 |
| NPU ×8 | Datasheet Fig. 1-1 明列 RKNN ×8，和 M.2 实机报告吻合。§1.2.5 规定整芯片 INT8 最高 20 TOPS，支持 INT4/INT8/INT16/FP8/FP16/BF16。 |
| RV32 / PC | 模型实际包含 RV32 控制程序，并对计算模块进行配置、提交和等待。见 [控制模型](../research/rk1828-program/specs/npu-control-model.md)。图展开的是一个逻辑执行上下文，不证明 RV32 处理器与物理 NPU 的具体复制粒度。 |
| CNA → CORE → DPU | SDK 寄存器块及 GEMM/卷积功能路径证据；CNA 处理输入与权重，CORE 承担主计算，DPU 处理输出。见 [能力迁移盘点](rk1828-portability.md)、[字段分析](../research/rk1828-program/specs/cna-dpu-fields.md)。 |
| DPU_RDMA | 独立读操作数供 DPU 使用，功能关系由 DPU/RDMA 配置组合及逐元素等算子证据支持。见 [控制模型](../research/rk1828-program/specs/npu-control-model.md)。 |
| Embedded DRAM | 厂商官网与 Datasheet §1.2.2 对照确认 RK1828 为 5 GB 内置动态存储。图中的程序、权重、工作区和 I/O 是逻辑存储对象，不表示固定物理分区。 |
| System SRAM | Datasheet §1.2.2 / Fig. 1-1 标明系统 SRAM 512 KB；不等同于 NPU CBUF 或共享 L2。未赋予其未经证实的 NPU 专用数据连线。 |

## 证据边界与修订

- 移除上版 CBUF/local storage 示意：现有 Datasheet 不展开 NPU 内部缓存，不能借用 RK3588 的 CBUF 容量、bank 或拓扑。
- DDMA 寄存器块确实存在（SDK 模板和模型配置序列均出现），但具体搬运对象、物理位置与数据连接未证实，因此从主图移除，不将其等同于 SoC DMAC 或 PCIe DMA。
- 厂商图不公开 NPU 内部连线，因而保留的是已有算子研究支持的功能数据流，不绘制猜测性的物理总线、共享 L2、SLC、KMEM 或跨核缓存关系。
- 图中 DRAM→RV32 表示程序逻辑装载，不声称 RV32 必然直接从 DRAM 取指；NPU 与系统 SRAM 的可访问性亦不由本图推定。
