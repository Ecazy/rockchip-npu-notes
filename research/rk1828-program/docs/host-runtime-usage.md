# RK1828 自研主机运行时使用说明

本文说明如何使用自研固件装载器 `tools/rk1828_fw_loader.py`、主机推理客户端 `tools/rk1828_host_client.py` 及一键回归脚本 `tools/rk1828_host_regression.py` 直接驱动 RK1828 PCIe 加速卡。底层协议细节见 `specs/host-runtime-protocol.md`，各项实测结论与当前已验证适用边界以 `CLAIMS.md` 台账登记为准。

## 1. 运行依赖与环境要求

### 1.1 最小运行依赖

自研主机软件在运行时不依赖 `rknn3_startup`、`pcie_upgrade_tool`、`rknn3_transfer_proxy` 或 `librknn3_api.so`，仅需以下三项主机基础环境：

1. **内核驱动**：原厂 `pcie-rkep` 3.3.1 内核模块已加载，且字符设备 `/dev/pcie-rkep-0000:02:00.0` 可读写。
2. **卡上固件镜像**：未修改的原厂固件文件 `/lib/firmware/rknn3_rk1820.img`（长度 `3,205,649 B`，`SHA256 = fb911b6d9c33f8fbe74600ab66a28a8fb1e34ef924787cb080273b30fb9da7e5`）。
3. **Python 标准库**：Python 3.10 及以上版本标准库（`ctypes`、`fcntl`、`mmap`、`struct`、`hashlib`），加载 `.npy`、`raw`、`.bin` 输入与导出输出均无需第三方扩展包。

### 1.2 设备访问权限与互斥锁

直接访问 `/dev/pcie-rkep-0000:02:00.0` 需要对该设备节点具备读写权限。所有触卡命令均须通过 `tools/rk1828_device_lock.py` 串行化执行，避免与同机其他任务并发访问硬件：

```bash
.venv/bin/python tools/rk1828_device_lock.py \
  --purpose "manual host runtime run" --wait 60 -- \
  <触卡命令>
```

## 2. 命令行使用方法

### 2.1 固件装载命令行

`tools/rk1828_fw_loader.py` 以只读方式校验 `/lib/firmware/rknn3_rk1820.img`，将未修改的固件镜像经 RAM 启动协议装载至卡侧 DDR，并等待 `BAR0 + 0x58000` 进入 `RKEP_SMODE_APPRDY`（`submode == 0x20`）且 `BAR2 + 0x40000` 出现非空 `ulog` 启动日志：

```bash
# 离线校验镜像 SHA256、IDB 明文头与 GPT 分区表（不触卡）
.venv/bin/python tools/rk1828_fw_loader.py --check-only

# 在模拟后端上执行阶段一与阶段二全流程演练（不触卡）
.venv/bin/python tools/rk1828_fw_loader.py --dry-run

# 上卡装载固件并归档 JSON 报告（若固件已就绪则零写入幂等返回）
.venv/bin/python tools/rk1828_device_lock.py --purpose "fw load" --wait 60 -- \
  .venv/bin/python tools/rk1828_fw_loader.py --out /tmp/fw_load_report.json
```

### 2.2 模型推理命令行

`tools/rk1828_host_client.py` 接收现成的 `.rknn` 与 `.weight` 容器及一个或多个输入文件（`.npy` 或原始字节 `.bin`），支持可选前置 `--fw-load`、`--core-mask`、`--session-cycles` 与输出落盘：

```bash
# 运行 MobileNet 基线并校验输出 FNV-1a 指纹（预期 0x15ad8318e64ce586）
.venv/bin/python tools/rk1828_device_lock.py --purpose "mobilenet run" --wait 60 -- \
  .venv/bin/python tools/rk1828_host_client.py \
  --rknn containers/mobilenet-v1/model.rknn \
  --weight containers/mobilenet-v1/model.weight \
  --inputs containers/mobilenet-v1/dog_224x224.npy \
  --npy-layout nchw \
  --expect-oracle 0x15ad8318e64ce586 \
  --out-dir /tmp/mobilenet_out

# 冷启动场景下先装载固件再执行多输入容器推理
.venv/bin/python tools/rk1828_device_lock.py --purpose "cold fw+run" --wait 60 -- \
  .venv/bin/python tools/rk1828_host_client.py \
  --fw-load \
  --rknn results/2026-12-07-layer0-rv32/compose/s5/vendor/model_s5.rknn \
  --weight results/2026-12-07-layer0-rv32/compose/s5/vendor/model_s5.weight \
  --inputs "/tmp/in0.bin#/tmp/in1.bin#/tmp/in2.bin" \
  --out-dir /tmp/s5_out \
  --core-mask 0x1
```

### 2.3 一键门禁与硬件回归

`tools/rk1828_host_regression.py` 将阶段 B 离线门禁与阶段 E、阶段 F 硬件回归整合为单条命令，并自动归档测试报告：

```bash
# 仅运行阶段 B 离线门禁（常量核对、协议不变量、参考回放与装载器逐字节核验）
.venv/bin/python tools/rk1828_host_regression.py --offline-only

# 一条命令依次运行阶段 B 离线门禁及阶段 E/F 硬件回归并自动归档至 results/
.venv/bin/python tools/rk1828_host_regression.py
```

## 3. Python 库接口使用方法

`tools/rk1828_host_client.py` 提供 `fw_load` 函数以及面向会话生命周期的 `Rk1828HostClient` 类，包含 `open`、`load`、`set_input`、`run`、`get_output`、`close` 六个方法，支持 `with` 上下文自动执行硬件同步销毁屏障：

```python
from pathlib import Path
import rk1828_host_client as hc

# 1. 确保卡上固件已就绪（已装载时零写入幂等返回）
fw_status = hc.fw_load("/lib/firmware/rknn3_rk1820.img")
assert fw_status["ok"]

# 2. 建连、装载容器、绑定输入、执行推理、读取输出并经销毁屏障释放
client = hc.Rk1828HostClient(core_mask=0x1)
client.open()
try:
    in_attrs, out_attrs = client.load(
        "results/2026-12-15-s0-window1/main/s0.rknn",
        "results/2026-12-15-s0-window1/weights/W1.weight",
    )
    client.set_input(0, Path("results/2026-12-15-s0-window1/data/X1.bin").read_bytes())
    client.run(timeout_s=15.0)
    out0 = client.get_output(0)
finally:
    client.close()
```

其中 `set_input` 与 `get_output` 均支持按整数下标（`0, 1, ⋯⋯`）或按容器张量名称索引；`set_input` 会严格校验输入字节长度与张量逻辑字节数或 `aligned_size` 一致，不符时立即抛出 `ValueError`。

## 4. 已知限制与安全边界

### 4.1 功能边界与并发限制

1. **单活跃客户端约束与未初始化 BAR0 页判定**：固件 `NNService` 的接收线程 `recvThread`（`0x5401c8186`）为全局单例，同一时刻只能轮询一个任务通道 `vid`；且固件 `subsoc_os` 启动时不会清零未使用的 `BAR0 + 0x59000..0x60fff` 页。客户端通过 `/tmp/rk1828-host-client.lock` 非阻塞文件锁与结构化环头校验 `is_initialized_ring_header`（校验 `n_send`、`n_recv` 均在 `1..7` 且槽位大小为 `0x40000`）判定活跃通道，建连时先以 32 位写清零当前通道头、描述符与控制消息区，检测到已初始化且 `init == 1` 的并发客户端通道则立即抛出 `RuntimeError`。
2. **核心掩码 `core_mask` 连续位与核数匹配约束**：与厂商 `librknn3_api.so`（`rknn3_model_init`）一致，`core_mask` 必须位于 `0x01..0xff`，置位比特必须连续（如 1 核取 `0x1`、`0x2`、`0x4`、`0x8`，2 核取 `0x3`、`0x6`、`0xc`），且置位总数必须等于容器 `RKNX` 头部记录的 `npu_core_number`；不满足时在主机侧直接抛出 `ValueError`。
3. **容器输入范围**：客户端消费现成 `.rknn`（`RKNX` 头 + `NNRV` 指令流）与 `.weight`（`RKNX-W`）容器文件，不包含图编译器或指令生成器。
4. **禁止破坏性控制命令**：固件中 `service_id = 2, cmd = 2`（`MSG_DEINIT_SRV_SERVER`）会关闭整卡 PCIe 子系统。`validate_ctrl_msg` 已在主机发送端硬编码拦截该命令。
5. **不触碰非易失存储**：固件装载器仅向卡侧 DDR 执行 RAM 启动，绝不刷写卡上闪存或一次性可编程存储，也不修改 `/lib/firmware/rknn3_rk1820.img` 的任何字节。

### 4.2 故障处理与恢复规程

1. **输入或容器格式错误**：当容器魔数损坏、文件截断或输入字节数不匹配时，客户端在主机内存中直接报错，随后经正常 `MSG_DEINIT` 与 `type = 2` 销毁屏障回收通道，无需重启服务或整机断电。
2. **RPC 超时排空**：若单次 `run` 或 RPC 调用触发主机侧等待超时，客户端在 `close()` 阶段会先排空可能延迟到达的回包，再销毁卡侧张量句柄并执行 `type = 2` 硬件销毁屏障，防止卡侧仍在写回时释放缓冲。
3. **销毁屏障超时与 `HOLD` 保活**：若 `type = 2` 控制消息发出后，`BAR0` 的 `ring_base + 0x01` 未在超时时间内由固件清零为 `0`，说明卡侧尚未确认释放已登记的主机 DMA 物理地址。此时严禁通过 `kill -9` 强杀进程或提前调用 `CONTINUOUS_BUFFER_FREE`，必须保留进程持有缓冲并停止后续触卡操作，待整机物理断电冷启动后再恢复。
4. **整卡掉线或健康检查失败**：若 `lspci -s 02:00.0` 不可见、`BAR0` 读出全 `0xffffffff` 或厂商健康基线未命中 `0x15ad8318e64ce586`，须立即停止全部上卡操作，通过整机物理断电将板卡复位至 MaskROM 状态后重新装载固件。
